# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for DSA indexer varlen decode expansion kernels and metadata slices."""

import ast
import inspect

import pytest
import torch

from vllm.v1.attention.backends.mla.indexer import (
    DeepseekV32IndexerMetadataBuilder,
    _prepare_global_decode_seq_lens_kernel,
    _prepare_varlen_decode_kernel,
)


@pytest.mark.cpu_test
def test_indexer_builder_passes_num_decodes_plus_one_query_start_loc():
    """DeepseekV32IndexerMetadataBuilder must slice query_start_loc to
    [: num_decodes + 1] (inclusive end offset) when launching varlen decode
    expansion kernels so the final decode request's length is never OOB."""
    src = inspect.getsource(DeepseekV32IndexerMetadataBuilder)
    tree = ast.parse(src)
    qsl_slices: list[str] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == "query_start_loc"
            and isinstance(node.slice, ast.Slice)
            and node.slice.upper is not None
        ):
            upper_src = ast.unparse(node.slice.upper)
            if "num_decodes" in upper_src:
                qsl_slices.append(upper_src)
    assert qsl_slices, "Expected query_start_loc[:num_decodes + 1] slices"
    assert all(s == "num_decodes + 1" for s in qsl_slices), (
        f"Found off-by-one query_start_loc slice(s): {qsl_slices}"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
@pytest.mark.parametrize("num_decodes", [4, 16, 64])
def test_prepare_varlen_decode_kernel_no_aliasing_and_padding_clamped(
    num_decodes: int,
):
    """_prepare_varlen_decode_kernel reads per-request lengths from
    query_start_loc (zero aliasing with decode_lens_ptr_out), clamps padded
    seq_len == 0 rows to 0, and zeroes tail tokens past GPU actual_expanded."""
    device = torch.device("cuda")
    lens_list = [
        8 if i % 3 == 0 else (1 if i % 3 == 1 else 0) for i in range(num_decodes)
    ]
    lens = torch.tensor(lens_list, dtype=torch.int32, device=device)
    qsl = torch.zeros(num_decodes + 1, dtype=torch.int32, device=device)
    qsl[1:] = torch.cumsum(lens, dim=0)
    actual = int(qsl[-1].item())
    num_decode_tokens = actual + 32

    seq_lens = torch.arange(1000, 1000 + num_decodes, dtype=torch.int32, device=device)
    seq_lens[0] = 0
    bt = torch.arange(num_decodes * 32, dtype=torch.int32, device=device).view(
        num_decodes, 32
    )

    out_seq = torch.full((num_decode_tokens,), -777, dtype=torch.int32, device=device)
    out_bt = torch.full((num_decode_tokens, 32), -777, dtype=torch.int32, device=device)
    out_dlens = torch.zeros(num_decode_tokens, dtype=torch.int32, device=device)
    out_dlens[:num_decodes].copy_(lens)

    _prepare_varlen_decode_kernel[(num_decodes + 1,)](
        seq_lens,
        qsl,
        out_seq,
        bt,
        bt.stride(0),
        out_bt,
        out_bt.stride(0),
        out_dlens,
        num_decodes,
        num_decode_tokens,
        BLOCK_BT=1024,
        num_warps=4,
    )
    torch.cuda.synchronize()

    gt_seq = torch.zeros(num_decode_tokens, dtype=torch.int32, device=device)
    gt_bt = torch.zeros((actual, 32), dtype=torch.int32, device=device)
    for r in range(num_decodes):
        qs, dl, sl = int(qsl[r]), int(lens[r]), int(seq_lens[r])
        for j in range(dl):
            gt_seq[qs + j] = max(sl - dl + j + 1, 0) if sl > 0 else 0
            gt_bt[qs + j] = bt[r]

    assert torch.equal(out_seq, gt_seq)
    assert torch.equal(out_bt[:actual], gt_bt)
    assert torch.all(out_bt[actual:num_decode_tokens, 0] == 0)
    assert torch.all(out_dlens == 1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_prepare_global_decode_seq_lens_kernel_adaptive_and_padded():
    """_prepare_global_decode_seq_lens_kernel uses GPU query_start_loc for both
    per-request lengths and tail zeroing and clamps seq_len == 0 rows."""
    device = torch.device("cuda")
    lens = torch.tensor([4, 1, 8, 2], dtype=torch.int32, device=device)
    qsl = torch.zeros(5, dtype=torch.int32, device=device)
    qsl[1:] = torch.cumsum(lens, dim=0)
    num_decode_tokens = 32
    g_seq = torch.tensor([0, 2049, 4096, 120], dtype=torch.int32, device=device)
    out = torch.full((num_decode_tokens,), -555, dtype=torch.int32, device=device)

    _prepare_global_decode_seq_lens_kernel[(5,)](
        g_seq,
        qsl,
        out,
        4,
        num_decode_tokens,
        num_warps=1,
    )
    torch.cuda.synchronize()

    expected = (
        [0, 0, 0, 0]
        + [2049]
        + list(range(4089, 4097))
        + [119, 120]
        + [0] * (num_decode_tokens - 15)
    )
    assert out.tolist() == expected
