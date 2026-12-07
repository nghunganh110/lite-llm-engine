"""Tests for BlockAllocator, KVCache, SlotCache, and PagedCache."""

from __future__ import annotations

import pytest
import torch

from lite_llm_engine.cache import BlockAllocator, KVCache, PagedCache, SlotCache


def test_block_allocator_fifo_and_double_free() -> None:
    alloc = BlockAllocator(num_blocks=4)
    assert alloc.num_free == 4
    b1 = alloc.allocate(2)
    b2 = alloc.allocate(2)
    assert b1 == [0, 1] and b2 == [2, 3]
    assert alloc.num_free == 0

    with pytest.raises(MemoryError):
        alloc.allocate(1)

    alloc.free(b1)
    assert alloc.num_free == 2
    with pytest.raises(ValueError):
        alloc.free([0])

    assert alloc.allocate(2) == [0, 1]


def test_kv_cache_update_advance_truncate() -> None:
    cache = KVCache(
        n_layers=2, batch=1, n_kv_heads=2, max_len=16, head_dim=8, device="cpu", dtype=torch.float32
    )
    k = torch.randn(1, 2, 4, 8)
    v = torch.randn(1, 2, 4, 8)
    k_all, v_all = cache.update(0, k, v)
    assert k_all.shape == (1, 2, 4, 8)
    cache.advance(4)
    assert cache.length == 4

    cache.truncate(2)
    assert cache.length == 2


def test_slot_cache_lifecycle() -> None:
    pool = SlotCache(
        n_layers=1, slots=2, n_kv_heads=2, max_len=16, head_dim=8, device="cpu", dtype=torch.float32
    )
    k = torch.randn(1, 2, 3, 8)
    v = torch.randn(1, 2, 3, 8)
    pv = pool.prefill_view(0)
    k_out, _ = pv.update(0, k, v)
    pv.advance(3)
    assert k_out.shape == (1, 2, 3, 8)
    assert pool.lens[0] == 3
    assert pool.used_tokens == 3

    pool.free(0)
    assert pool.used_tokens == 0


def test_paged_cache_prefill_decode_and_free() -> None:
    cache = PagedCache(
        n_layers=1, num_blocks=8, block_size=4, n_kv_heads=2, head_dim=8, device="cpu", dtype=torch.float32
    )
    assert cache.can_admit(6)
    cache.add("req-a", tokens=6)
    assert len(cache.tables["req-a"]) == 2
    assert cache.allocator.num_free == 6

    k_prefill = torch.randn(1, 2, 5, 8)
    v_prefill = torch.randn(1, 2, 5, 8)
    pv = cache.prefill_view("req-a")
    k_out, v_out = pv.update(0, k_prefill, v_prefill)
    pv.advance(5)
    assert torch.allclose(k_out, k_prefill)
    assert torch.allclose(v_out, v_prefill)
    assert cache.lens["req-a"] == 5

    k_dec = torch.randn(1, 2, 1, 8)
    v_dec = torch.randn(1, 2, 1, 8)
    dv = cache.decode_view(["req-a"])
    k_all, v_all = dv.update(0, k_dec, v_dec)
    assert k_all.shape == (1, 2, 6, 8)
    assert torch.allclose(k_all[:, :, :5], k_prefill)
    assert torch.allclose(k_all[:, :, 5:6], k_dec)

    cache.free("req-a")
    assert cache.allocator.num_free == 8
