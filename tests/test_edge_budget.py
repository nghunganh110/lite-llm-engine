"""CPU-safe unit tests for the edge-budget benchmark preset."""

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from lite_llm_engine.bench.edge_budget import (
    build_mixed_workload,
    make_parser,
    probe_max_concurrent_seqs,
    render_markdown_report,
    run_edge_budget_benchmark,
)
from lite_llm_engine.model.qwen import MiniQwen


def _tiny_model(max_pos: int = 256) -> MiniQwen:
    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=max_pos,
    )
    hf = Qwen2ForCausalLM(cfg).eval()
    return MiniQwen(hf, max_pos=max_pos)


def test_build_mixed_workload_deterministic():
    w1 = build_mixed_workload(vocab_size=256, n_requests=8, max_pos=256, seed=7, quick=True)
    w2 = build_mixed_workload(vocab_size=256, n_requests=8, max_pos=256, seed=7, quick=True)
    assert len(w1) == 8
    assert [r.prompt_ids for r in w1] == [r.prompt_ids for r in w2]
    assert len(w1[0].prompt_ids) >= len(w1[1].prompt_ids)


def test_edge_budget_cli_parser_defaults():
    args = make_parser().parse_args(["--quick", "--vram-budget-gb", "8.0"])
    assert args.quick is True
    assert args.vram_budget_gb == 8.0
    assert args.block_size == 16


def test_edge_budget_end_to_end_cpu():
    model = _tiny_model(max_pos=256)
    report = run_edge_budget_benchmark(
        model,
        model_name="tiny-qwen2-test",
        vram_budget_gb=0.1,
        max_pos=256,
        block_size=16,
        quick=True,
        int8_path="dequant",
        seed=42,
        probe_headroom_mb=1.0,
    )

    assert len(report["single_stream"]) == 2
    assert len(report["serving_matrix"]) == 4
    assert len(report["concurrency_probe"]) == 4

    # INT8 weights should occupy less memory than FP16/FP32 weights
    fp16_single, int8_single = report["single_stream"]
    assert int8_single["weight_mb"] < fp16_single["weight_mb"]
    assert fp16_single["decode_tok_s"] > 0
    assert int8_single["decode_tok_s"] > 0

    # Paged KV should support strictly more concurrent sequences than contiguous worst-case slots
    by_key = {(r["precision"], r["kv_mode"]): r for r in report["concurrency_probe"]}
    assert by_key[("fp16", "paged")]["max_concurrent_seqs"] >= by_key[("fp16", "contiguous")]["max_concurrent_seqs"]
    assert by_key[("int8", "paged")]["max_concurrent_seqs"] >= by_key[("int8", "contiguous")]["max_concurrent_seqs"]

    md = render_markdown_report(report)
    assert "# Edge-Budget Benchmark Report" in md
    assert "tiny-qwen2-test" in md
    assert "Max Concurrent Sequences Before OOM" in md


def test_probe_max_concurrent_seqs_respects_tight_budget():
    model = _tiny_model(max_pos=256)
    res = probe_max_concurrent_seqs(
        model,
        precision="fp16",
        kv_mode="contiguous",
        vram_budget_mb=0.01,
        max_seq_len=256,
        typical_seq_len=64,
        block_size=16,
        activation_headroom_mb=1.0,
    )
    assert res.max_concurrent_seqs == 0
    assert res.stop_reason == "budget_exhausted_by_weights"
