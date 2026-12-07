"""Tests for sampling parameters, filtering, deterministic seeds, and stop reasons."""

from __future__ import annotations

import pytest
import torch

from lite_llm_engine.engine.sampling import SamplingParams, filter_logits, finish_reason, sample_rows


def test_sampling_params_validation() -> None:
    assert SamplingParams(temperature=0.0).greedy is True
    assert SamplingParams(temperature=0.7).greedy is False
    with pytest.raises((AssertionError, ValueError)):
        SamplingParams(max_new=0)
    with pytest.raises((AssertionError, ValueError)):
        SamplingParams(temperature=-1.0)
    with pytest.raises((AssertionError, ValueError)):
        SamplingParams(top_p=0.0)


def test_filter_logits_top_k_and_top_p() -> None:
    logits = torch.tensor([1.0, 4.0, 2.0, 3.0])
    filtered = filter_logits(logits, top_k=2, top_p=1.0)
    assert torch.isfinite(filtered[1]) and torch.isfinite(filtered[3])
    assert torch.isneginf(filtered[0]) and torch.isneginf(filtered[2])
    assert torch.isfinite(logits).all()


def test_sample_rows_greedy_and_seeded_reproducibility() -> None:
    logits = torch.tensor([[0.1, 2.5, 1.0, -0.5], [1.2, 1.1, 1.3, 0.9]])
    p_greedy = SamplingParams(temperature=0.0)
    p_sample = SamplingParams(temperature=0.8, top_p=0.95, seed=123)

    g1 = torch.Generator().manual_seed(123)
    g2 = torch.Generator().manual_seed(123)
    out1 = sample_rows(logits, [p_greedy, p_sample], [None, g1])
    out2 = sample_rows(logits, [p_greedy, p_sample], [None, g2])
    assert out1[0] == 1
    assert out1 == out2


def test_finish_reason_stop_precedes_length() -> None:
    params = SamplingParams(max_new=3, stop_ids=(99,))
    assert finish_reason(99, n_generated=3, params=params) == "stop"
    assert finish_reason(5, n_generated=3, params=params) == "length"
    assert finish_reason(5, n_generated=2, params=params) is None
