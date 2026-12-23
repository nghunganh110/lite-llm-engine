"""Tests for GQA folding, INT8 quantization, and Triton PagedAttention / INT8 kernels."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from lite_llm_engine.kernels.paged_attention import (
    HAVE_TRITON,
    paged_attention,
    paged_attention_blockwise,
    paged_attention_reference,
)
from lite_llm_engine.model.quant import dequantize, qlinear, quantize_weight
from lite_llm_engine.model.qwen import gqa_attention


def test_gqa_attention_fold_matches_expand() -> None:
    torch.manual_seed(0)
    B, H, n_kv, T, L, hd = 3, 8, 2, 1, 15, 32
    q = torch.randn(B, H, T, hd)
    k = torch.randn(B, n_kv, L, hd)
    v = torch.randn(B, n_kv, L, hd)
    mask = torch.ones(B, 1, T, L, dtype=torch.bool)
    mask[1, :, :, 10:] = False

    out_expand = gqa_attention(q, k, v, mask, n_rep=H // n_kv, fold=False)
    out_fold = gqa_attention(q, k, v, mask, n_rep=H // n_kv, fold=True)
    torch.testing.assert_close(out_fold, out_expand, atol=1e-5, rtol=1e-5)


def test_weight_only_int8_quantize_and_qlinear() -> None:
    torch.manual_seed(0)
    w = torch.randn(64, 128, dtype=torch.float32)
    qw = quantize_weight(w)
    assert qw.q.dtype == torch.int8
    w_hat = dequantize(qw)
    rel_err = (w - w_hat).norm() / w.norm()
    assert rel_err < 0.02

    x = torch.randn(4, 128, dtype=torch.float32)
    y_ref = F.linear(x, w_hat)
    y_q = qlinear(x, qw)
    torch.testing.assert_close(y_q, y_ref, atol=1e-4, rtol=1e-4)


def test_paged_attention_blockwise_matches_reference_cpu() -> None:
    torch.manual_seed(0)
    B, H, n_kv, hd, bs, num_blocks = 4, 8, 2, 32, 8, 24
    q = torch.randn(B, H, hd)
    k_pool = torch.randn(num_blocks, n_kv, bs, hd)
    v_pool = torch.randn(num_blocks, n_kv, bs, hd)
    tables = torch.tensor([[1, 2, 0], [3, 4, 5], [6, 0, 0], [7, 8, 0]], dtype=torch.int32)
    lens = torch.tensor([11, 20, 5, 16], dtype=torch.int32)

    ref = paged_attention_reference(q, k_pool, v_pool, tables, lens)
    # Poison unused padding block 0 with NaN to ensure blockwise never touches padding blocks
    k_pool_poisoned = k_pool.clone()
    v_pool_poisoned = v_pool.clone()
    k_pool_poisoned[0] = float("nan")
    v_pool_poisoned[0] = float("nan")
    blk = paged_attention_blockwise(q, k_pool_poisoned, v_pool_poisoned, tables, lens)
    torch.testing.assert_close(blk, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.cuda
@pytest.mark.skipif(not (torch.cuda.is_available() and HAVE_TRITON), reason="Requires CUDA + Triton")
def test_triton_paged_attention_and_int8_matmul_gpu() -> None:
    from lite_llm_engine.kernels.int8_matmul import int8_matmul

    torch.manual_seed(0)
    device = "cuda"
    B, H, n_kv, hd, bs, num_blocks = 6, 12, 2, 64, 16, 48
    q = torch.randn(B, H, hd, device=device, dtype=torch.float16)
    k_pool = torch.randn(num_blocks, n_kv, bs, hd, device=device, dtype=torch.float16)
    v_pool = torch.randn(num_blocks, n_kv, bs, hd, device=device, dtype=torch.float16)
    tables = torch.randint(1, num_blocks, (B, 4), device=device, dtype=torch.int32)
    lens = torch.tensor([17, 45, 60, 5, 32, 28], device=device, dtype=torch.int32)

    ref = paged_attention_reference(q, k_pool, v_pool, tables, lens)
    for kernel in ("simple", "grouped"):
        out = paged_attention(q, k_pool, v_pool, tables, lens, kernel=kernel)
        assert (out - ref).abs().max().item() < 5e-3

    w = torch.randn(256, 256, device=device, dtype=torch.float16)
    qw = quantize_weight(w)
    x = torch.randn(1, 256, device=device, dtype=torch.float16)
    y_ref = F.linear(x, dequantize(qw))
    y_triton = int8_matmul(x, qw.q, qw.scale)
    assert (y_triton - y_ref).abs().max().item() < 0.1
