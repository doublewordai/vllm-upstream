# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests and Blackwell microbenchmark for DeepSeek-V3.2 / GLM-5 MXFP4 indexer cache."""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

_E2M1_LUT = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def _ref_mxfp4_quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference software MXFP4 quantizer matching DeepGEMM / DSv4 format.

    Args:
        x: [..., D] tensor with D % 32 == 0.

    Returns:
        packed: [..., D // 2] uint8 (low nibble = even elem, high = odd elem)
        ue8m0:  [..., D // 32] uint8 (scale = 2**(ue8m0 - 127))

    """
    orig_shape = x.shape
    d = orig_shape[-1]
    assert d % 32 == 0
    x_f = x.to(torch.bfloat16).to(torch.float32).reshape(-1, d // 32, 32)
    amax = x_f.abs().amax(dim=-1).clamp(min=6.0 * (2.0**-126))
    log2_ratio = torch.ceil(torch.log2(amax / 6.0)).clamp(-127.0, 127.0)
    scale = torch.exp2(log2_ratio)
    ue8m0 = (log2_ratio + 127.0).to(torch.uint8)

    scaled = x_f / scale.unsqueeze(-1)
    # Round-to-nearest-even to E2M1 positive grid [0, 0.5, 1, 1.5, 2, 3, 4, 6]
    sign = (scaled < 0).to(torch.uint8)
    mag = scaled.abs().clamp(max=6.0)
    grid = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=x.device, dtype=torch.float32
    )
    diffs = (mag.unsqueeze(-1) - grid).abs()
    # Tie-breaking to nearest even index matches cvt.rn.satfinite.e2m1x2.f32
    # (tie midpoints: 0.25->0, 0.75->1.0(2), 1.25->1.0(2), 1.75->2.0(4),
    # 2.5->2.0(4), 3.5->4.0(6), 5.0->4.0(6)).
    min_diff = diffs.amin(dim=-1, keepdim=True)
    is_min = diffs == min_diff
    # Prefer even code index when tied.
    even_bonus = torch.tensor(
        [0, 1, 0, 1, 0, 1, 0, 1], device=x.device, dtype=torch.int32
    )
    score = (~is_min).to(torch.int32) * 16 + even_bonus
    code = score.argmin(dim=-1).to(torch.uint8) | (sign << 3)

    code_pairs = code.reshape(-1, d // 2, 2)
    packed = (code_pairs[..., 0] & 0x0F) | ((code_pairs[..., 1] & 0x0F) << 4)
    return packed.reshape(*orig_shape[:-1], d // 2), ue8m0.reshape(
        *orig_shape[:-1], d // 32
    )


def _ref_mxfp4_dequantize(packed: torch.Tensor, ue8m0: torch.Tensor) -> torch.Tensor:
    """Dequantize MXFP4 `(packed, ue8m0)` back to float32."""
    lut = torch.tensor(_E2M1_LUT, device=packed.device, dtype=torch.float32)
    lo = lut[(packed & 0x0F).to(torch.int64)]
    hi = lut[((packed >> 4) & 0x0F).to(torch.int64)]
    vals = torch.stack([lo, hi], dim=-1).reshape(*packed.shape[:-1], -1, 32)
    scales = torch.exp2(ue8m0.to(torch.float32) - 127.0).unsqueeze(-1)
    return (vals * scales).reshape(*packed.shape[:-1], packed.shape[-1] * 2)


def _apply_rope_ref(
    x: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    interleave: bool,
) -> torch.Tensor:
    """Reference RoPE on leading `rope_dim` dims matching kernels.py."""
    half = cos_sin_cache.shape[-1] // 2
    rope_dim = 2 * half
    cs = cos_sin_cache[positions].to(torch.float32)
    cos = cs[:, :half]
    sin = cs[:, half:]
    while cos.ndim < x.ndim:
        cos = cos.unsqueeze(-2)
        sin = sin.unsqueeze(-2)
    x_f = x.to(torch.float32)
    x_rot = x_f[..., :rope_dim]
    x_pass = x_f[..., rope_dim:]
    if interleave:
        x_e = x_rot[..., 0::2]
        x_o = x_rot[..., 1::2]
        r_e = x_e * cos - x_o * sin
        r_o = x_o * cos + x_e * sin
        rot_out = torch.stack([r_e, r_o], dim=-1).flatten(-2)
    else:
        x1 = x_rot[..., :half]
        x2 = x_rot[..., half:]
        rot_out = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    return torch.cat([rot_out, x_pass], dim=-1)


def test_deepseek_v32_indexer_cache_head_dim_wiring():
    """Verify DeepseekV32Indexer allocates 68 B/tok for MXFP4 vs 132 B/tok for FP8."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.models.deepseek_v32 import attention as v32_attn

    captured: list[tuple[int, bool]] = []

    class FakeCache(torch.nn.Module):
        def __init__(self, head_dim, dtype, prefix, cache_config):
            super().__init__()
            self.head_dim = head_dim
            self.prefix = prefix
            self.kv_cache = torch.empty(0, dtype=dtype)
            self.uses_shuffled_layout = False

    class FakeOp:
        def __init__(self, *args, use_fp4_cache=False, **kwargs):
            captured.append((args[0].head_dim, use_fp4_cache))
            self.topk_backend = "auto"
            self.logits_dtype = torch.float32

    cfg = SimpleNamespace(
        index_topk=2048,
        index_n_heads=64,
        index_head_dim=128,
        qk_rope_head_dim=64,
    )
    vllm_cfg = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=131072),
        attention_config=SimpleNamespace(sparse_mla_prefill_workspace_factor=5),
    )

    with set_current_vllm_config(VllmConfig()):
        for use_fp4, expected_bytes in [(False, 132), (True, 68)]:
            captured.clear()
            with (
                patch.object(
                    v32_attn.DeepseekV32Indexer, "indexer_cache_cls", FakeCache
                ),
                patch.object(
                    v32_attn, "ReplicatedLinear", lambda *a, **k: torch.nn.Identity()
                ),
                patch.object(
                    v32_attn, "init_indexer_wk_weights_proj", lambda *a, **k: None
                ),
                patch.object(v32_attn, "SparseAttnIndexer", FakeOp),
                patch(
                    "vllm.v1.attention.backends.mla.indexer.dsa_indexer_uses_fp4",
                    return_value=use_fp4,
                ),
            ):
                idx = v32_attn.DeepseekV32Indexer(
                    vllm_cfg,
                    cfg,
                    hidden_size=6144,
                    q_lora_rank=1536,
                    quant_config=None,
                    cache_config=SimpleNamespace(block_size=64),
                    topk_indices_buffer=None,
                    prefix="model.layers.0.self_attn.indexer",
                )
                assert idx.use_fp4_cache is use_fp4
                assert idx.k_cache.head_dim == expected_bytes
                assert captured == [(expected_bytes, use_fp4)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("interleave", [False, True])
def test_fused_norm_rope_and_fused_q_mxfp4_parity(interleave: bool):
    """Verify fused_norm_rope + fused_q + indexer_k_mxfp4_quant_and_cache parity."""
    from vllm.models.deepseek_v32.common.kernels import (
        fused_norm_rope,
        fused_q,
        indexer_k_mxfp4_quant_and_cache,
    )

    major, _ = torch.cuda.get_device_capability()
    if major < 10:
        pytest.skip("MXFP4 e2m1x2 PTX requires Blackwell (SM100+)")

    torch.manual_seed(42)
    device = torch.device("cuda")
    num_tokens = 37
    block_size = 64
    num_blocks = 4
    q_dim, kv_dim, rope_dim, idx_dim, n_idx_heads = 1536, 512, 64, 128, 64
    n_q_heads = 16

    positions = torch.randint(0, 512, (num_tokens,), device=device, dtype=torch.int64)
    q_c = torch.randn((num_tokens, q_dim), device=device, dtype=torch.bfloat16)
    kv_c = torch.randn((num_tokens, kv_dim), device=device, dtype=torch.bfloat16)
    k_pe = torch.randn((num_tokens, rope_dim), device=device, dtype=torch.bfloat16)
    index_k = torch.randn((num_tokens, idx_dim), device=device, dtype=torch.bfloat16)
    q_w = torch.ones(q_dim, device=device, dtype=torch.bfloat16)
    kv_w = torch.ones(kv_dim, device=device, dtype=torch.bfloat16)
    ik_w = torch.randn(idx_dim, device=device, dtype=torch.float32)
    ik_b = torch.randn(idx_dim, device=device, dtype=torch.float32)
    cos_sin = torch.randn((1024, rope_dim), device=device, dtype=torch.float32)
    topk_buf = torch.zeros((num_tokens, 2048), device=device, dtype=torch.int32)
    slots = torch.randperm(num_blocks * block_size, device=device)[:num_tokens].to(
        torch.int64
    )
    kv_cache_mxfp4 = torch.zeros(
        (num_blocks, block_size, idx_dim // 2 + idx_dim // 32),
        device=device,
        dtype=torch.uint8,
    )
    index_k_out = torch.empty_like(index_k)

    fused_norm_rope(
        positions,
        q_c,
        q_w,
        1e-6,
        kv_c,
        kv_w,
        1e-6,
        k_pe,
        cos_sin,
        index_k,
        ik_w,
        ik_b,
        1e-6,
        cos_sin,
        topk_buf,
        slot_mapping=slots,
        indexer_slot_mapping=slots,
        indexer_k_cache=kv_cache_mxfp4,
        indexer_cache_fp4=True,
        has_indexer=True,
        index_rope_interleave=interleave,
        index_k_out=index_k_out,
    )

    # Compare segregated MXFP4 block layout against standalone helper & reference.
    kv_cache_standalone = torch.zeros_like(kv_cache_mxfp4)
    indexer_k_mxfp4_quant_and_cache(index_k_out, kv_cache_standalone, slots)
    assert torch.equal(kv_cache_mxfp4, kv_cache_standalone)

    ref_k_packed, ref_k_scale = _ref_mxfp4_quantize(index_k_out)
    flat_cache = kv_cache_mxfp4.view(num_blocks, -1)
    for t in range(num_tokens):
        s = int(slots[t].item())
        blk, off = divmod(s, block_size)
        got_packed = flat_cache[blk, off * 64 : (off + 1) * 64]
        got_scale = flat_cache[
            blk, block_size * 64 + off * 4 : block_size * 64 + (off + 1) * 4
        ]
        assert torch.equal(got_packed, ref_k_packed[t])
        assert torch.equal(got_scale, ref_k_scale[t])

    # Verify fused_q MXFP4 output + unscaled index_weights.
    q_pe = torch.randn(
        (num_tokens, n_q_heads, rope_dim), device=device, dtype=torch.bfloat16
    )
    ql_nope = torch.randn(
        (num_tokens, n_q_heads, kv_dim), device=device, dtype=torch.bfloat16
    )
    index_q = torch.randn(
        (num_tokens, n_idx_heads, idx_dim), device=device, dtype=torch.bfloat16
    )
    index_w = torch.randn(
        (num_tokens, n_idx_heads), device=device, dtype=torch.bfloat16
    )
    q_scale = torch.ones(1, device=device, dtype=torch.float32)
    q_mxfp4_scale = torch.empty(
        (num_tokens, n_idx_heads, idx_dim // 32), device=device, dtype=torch.uint8
    )
    softmax_scale = idx_dim**-0.5
    head_scale = n_idx_heads**-0.5

    iq_packed, iw_out, _ = fused_q(
        positions,
        q_pe,
        cos_sin,
        index_q,
        cos_sin,
        ql_nope,
        q_scale,
        index_w,
        softmax_scale,
        head_scale,
        has_indexer=True,
        index_rope_interleave=interleave,
        quantize_mqa=False,
        index_q_scale_out=q_mxfp4_scale,
    )

    roped_q_ref = _apply_rope_ref(index_q, positions, cos_sin, interleave=interleave)
    ref_q_packed, ref_q_scale = _ref_mxfp4_quantize(roped_q_ref)
    assert torch.equal(iq_packed, ref_q_packed)
    assert torch.equal(q_mxfp4_scale, ref_q_scale)
    ref_w = index_w.to(torch.float32) * softmax_scale * head_scale
    torch.testing.assert_close(iw_out, ref_w, rtol=1e-5, atol=1e-5)


def benchmark_mxfp4_vs_fp8_indexer(
    ctx_lens: tuple[int, ...] = (32768, 131072),
    batch_size: int = 16,
    n_heads: int = 64,
    head_dim: int = 128,
    topk: int = 2048,
    block_size: int = 64,
    iters: int = 50,
) -> None:
    """Blackwell (SM100+) accuracy (recall, cosine sim) + VRAM + latency benchmark."""
    from vllm.model_executor.layers.sparse_attn_indexer import (
        kv_cache_as_quant_view,
        mqa_logits_mx_inputs,
    )
    from vllm.models.deepseek_v32.common.kernels import (
        indexer_k_mxfp4_quant_and_cache,
    )
    from vllm.utils.deep_gemm import (
        fp8_fp4_paged_mqa_logits,
        get_paged_mqa_logits_metadata,
        mqa_logits_use_mx_scales,
    )

    device = torch.device("cuda")
    num_sms = torch.cuda.get_device_properties(device).multi_processor_count
    print(
        f"Benchmarking MXFP4 vs FP8 DeepGEMM paged MQA logits on "
        f"{torch.cuda.get_device_name(device)} (SMs={num_sms}, B={batch_size}, "
        f"H={n_heads}, D={head_dim}, topk={topk})"
    )

    for ctx_len in ctx_lens:
        torch.manual_seed(0)
        blocks_per_req = math.ceil(ctx_len / block_size)
        num_blocks = batch_size * blocks_per_req

        # Realistic indexer K/Q activations (normalized ~ unit variance)
        k_bf16 = torch.randn((ctx_len, head_dim), device=device, dtype=torch.bfloat16)
        q_bf16 = torch.randn(
            (batch_size, 1, n_heads, head_dim), device=device, dtype=torch.bfloat16
        )
        weights = (
            torch.randn((batch_size, n_heads), device=device, dtype=torch.float32)
            * (head_dim**-0.5)
            * (n_heads**-0.5)
        )

        # Build shared K across requests to bound benchmark setup time at 128K
        block_table = (
            torch.arange(blocks_per_req, device=device, dtype=torch.int32)
            .unsqueeze(0)
            .expand(batch_size, -1)
            .contiguous()
        )
        seq_lens = torch.full(
            (batch_size, 1), ctx_len, device=device, dtype=torch.int32
        )
        # SM100+ DeepGEMM paged MQA logits requires the varlen form
        # (`indices` with next_n == 1).
        indices = torch.arange(batch_size, device=device, dtype=torch.int32)
        schedule = get_paged_mqa_logits_metadata(
            seq_lens, block_size, num_sms, indices=indices
        )

        # --- FP8 cache (132 B/tok) ---
        fp8_cache = torch.zeros(
            (blocks_per_req, block_size, 132), device=device, dtype=torch.uint8
        )
        from vllm import _custom_ops as ops

        slots = torch.arange(ctx_len, device=device, dtype=torch.int64)
        fp8_scale_fmt = "mxfp8" if mqa_logits_use_mx_scales() else "ue8m0"
        ops.indexer_k_quant_and_cache(k_bf16, fp8_cache, slots, 128, fp8_scale_fmt)
        q_amax = q_bf16.abs().amax(dim=-1).clamp(min=1e-4)
        q_s = torch.exp2(torch.ceil(torch.log2(q_amax / 448.0)))
        q_fp8 = (q_bf16.float() / q_s.unsqueeze(-1)).to(torch.float8_e4m3fn)
        w_fp8 = weights * q_s.squeeze(1)
        fp8_view = kv_cache_as_quant_view(fp8_cache, head_dim, use_fp4_cache=False)
        q_fp8_s, w_fp8_mx = mqa_logits_mx_inputs(q_fp8, None, w_fp8, torch.bfloat16)

        # --- MXFP4 cache (68 B/tok) ---
        fp4_cache = torch.zeros(
            (blocks_per_req, block_size, 68), device=device, dtype=torch.uint8
        )
        indexer_k_mxfp4_quant_and_cache(k_bf16, fp4_cache, slots)
        q_fp4_u8, q_fp4_scale_u8 = _ref_mxfp4_quantize(q_bf16)
        # DeepGEMM tags MXFP4 values as torch.int8 (kPackedFP4) and scales as int32.
        q_fp4_i8 = q_fp4_u8.view(torch.int8)
        q_fp4_scale_i32 = q_fp4_scale_u8.contiguous().view(torch.int32).squeeze(-1)
        fp4_view = kv_cache_as_quant_view(fp4_cache, head_dim, use_fp4_cache=True)
        q_fp4_s, w_fp4_mx = mqa_logits_mx_inputs(
            q_fp4_i8, q_fp4_scale_i32, weights, torch.bfloat16
        )

        # Accuracy check: FP8 vs MXFP4 vs BF16 reference logits
        logits_fp8 = fp8_fp4_paged_mqa_logits(
            (q_fp8, q_fp8_s),
            fp8_view,
            w_fp8_mx,
            seq_lens,
            block_table,
            schedule,
            max_model_len=ctx_len,
            logits_dtype=torch.bfloat16,
            indices=indices,
        ).float()
        logits_fp4 = fp8_fp4_paged_mqa_logits(
            (q_fp4_i8, q_fp4_s),
            fp4_view,
            w_fp4_mx,
            seq_lens,
            block_table,
            schedule,
            max_model_len=ctx_len,
            logits_dtype=torch.bfloat16,
            indices=indices,
        ).float()

        cos = (
            torch.nn.functional.cosine_similarity(logits_fp8, logits_fp4, dim=-1)
            .mean()
            .item()
        )
        # Verify BOTH FP8 and MXFP4 independently against exact FP32 reference.
        ref_n = min(ctx_len, 4096)
        q_f32 = q_bf16.squeeze(1).float()  # [B, H, D]
        k_f32 = k_bf16[:ref_n].float()  # [ref_n, D]
        scores_ref = torch.relu(torch.einsum("bhd,kd->bhk", q_f32, k_f32))
        logits_ref = (scores_ref * weights.unsqueeze(-1)).sum(dim=1)  # [B, ref_n]
        cos_fp8_ref = (
            torch.nn.functional.cosine_similarity(
                logits_fp8[:, :ref_n], logits_ref, dim=-1
            )
            .mean()
            .item()
        )
        cos_fp4_ref = (
            torch.nn.functional.cosine_similarity(
                logits_fp4[:, :ref_n], logits_ref, dim=-1
            )
            .mean()
            .item()
        )
        top_fp8 = logits_fp8.topk(topk, dim=-1).indices.cpu().tolist()
        top_fp4 = logits_fp4.topk(topk, dim=-1).indices.cpu().tolist()
        recall = sum(
            len(set(a) & set(b)) / topk for a, b in zip(top_fp8, top_fp4)
        ) / len(top_fp8)

        # Latency benchmark
        for _ in range(10):
            fp8_fp4_paged_mqa_logits(
                (q_fp8, q_fp8_s),
                fp8_view,
                w_fp8_mx,
                seq_lens,
                block_table,
                schedule,
                max_model_len=ctx_len,
                logits_dtype=torch.bfloat16,
                indices=indices,
            )
            fp8_fp4_paged_mqa_logits(
                (q_fp4_i8, q_fp4_s),
                fp4_view,
                w_fp4_mx,
                seq_lens,
                block_table,
                schedule,
                max_model_len=ctx_len,
                logits_dtype=torch.bfloat16,
                indices=indices,
            )
        torch.cuda.synchronize()

        def _time(fn):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(iters):
                fn()
            e.record()
            torch.cuda.synchronize()
            return s.elapsed_time(e) / iters

        def _run_fp8(
            _q=q_fp8,
            _qs=q_fp8_s,
            _kv=fp8_view,
            _w=w_fp8_mx,
            _sl=seq_lens,
            _bt=block_table,
            _sc=schedule,
            _ml=ctx_len,
            _idx=indices,
        ):
            fp8_fp4_paged_mqa_logits(
                (_q, _qs),
                _kv,
                _w,
                _sl,
                _bt,
                _sc,
                max_model_len=_ml,
                logits_dtype=torch.bfloat16,
                indices=_idx,
            )

        def _run_fp4(
            _q=q_fp4_i8,
            _qs=q_fp4_s,
            _kv=fp4_view,
            _w=w_fp4_mx,
            _sl=seq_lens,
            _bt=block_table,
            _sc=schedule,
            _ml=ctx_len,
            _idx=indices,
        ):
            fp8_fp4_paged_mqa_logits(
                (_q, _qs),
                _kv,
                _w,
                _sl,
                _bt,
                _sc,
                max_model_len=_ml,
                logits_dtype=torch.bfloat16,
                indices=_idx,
            )

        t_fp8_ms = _time(_run_fp8)
        t_fp4_ms = _time(_run_fp4)
        fp8_mb = num_blocks * block_size * 132 / (1024**2)
        fp4_mb = num_blocks * block_size * 68 / (1024**2)
        vram_pct = (1 - fp4_mb / fp8_mb) * 100
        print(
            f"  ctx={ctx_len:6d}: FP8={t_fp8_ms:.3f}ms ({fp8_mb:.1f} MiB) | "
            f"MXFP4={t_fp4_ms:.3f}ms ({fp4_mb:.1f} MiB, -{vram_pct:.1f}% VRAM) | "
            f"speedup={t_fp8_ms / t_fp4_ms:.2f}x | "
            f"cos(fp8,ref)={cos_fp8_ref:.4f} cos(fp4,ref)={cos_fp4_ref:.4f} "
            f"cos(fp4,fp8)={cos:.4f} | top-{topk} recall={recall:.4f}"
        )


if __name__ == "__main__":
    benchmark_mxfp4_vs_fp8_indexer()
