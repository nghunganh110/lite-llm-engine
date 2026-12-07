"""End-to-end tests for LLMEngine invariants, speculation, and HTTP MiniServer."""

from __future__ import annotations

import json
import urllib.request

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from lite_llm_engine import EngineConfig, LLMEngine, MiniQwen, MiniServer, SamplingParams


@pytest.fixture(scope="module")
def tiny_qwen() -> MiniQwen:
    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    hf = Qwen2ForCausalLM(cfg).eval()
    return MiniQwen(hf, max_pos=256)


def test_engine_modes_exact_greedy_parity(tiny_qwen: MiniQwen) -> None:
    prompt = [5, 12, 23, 34, 5, 12, 23, 34]
    params = SamplingParams(max_new=12, temperature=0.0)

    baseline = LLMEngine(
        tiny_qwen, EngineConfig(num_blocks=32, block_size=8, max_seqs=4, graph_decode=False)
    ).generate([prompt], params)[0].tokens

    for cfg in (
        EngineConfig(num_blocks=32, block_size=8, max_seqs=4, gqa="fold"),
        EngineConfig(num_blocks=32, block_size=8, max_seqs=4, attention="paged_torch"),
        EngineConfig(num_blocks=32, block_size=8, max_seqs=4, graph_decode=True, graph_capture=False, gqa="fold"),
        EngineConfig(num_blocks=32, block_size=8, max_seqs=4, graph_decode=True, graph_capture=False, speculate_k=3),
    ):
        tokens = LLMEngine(tiny_qwen, cfg).generate([prompt], params)[0].tokens
        assert tokens == baseline


def test_continuous_batching_is_batch_independent_and_frees_blocks(tiny_qwen: MiniQwen) -> None:
    prompts = [[1, 2, 3, 4], [7, 8, 9, 10, 11, 12], [20, 21]]
    params_list = [
        SamplingParams(max_new=8, temperature=0.0),
        SamplingParams(max_new=4, temperature=0.0),
        SamplingParams(max_new=6, temperature=0.0),
    ]

    solo_tokens = [
        LLMEngine(tiny_qwen, EngineConfig(num_blocks=32, block_size=4, max_seqs=4))
        .generate([p], sp)[0]
        .tokens
        for p, sp in zip(prompts, params_list)
    ]

    eng = LLMEngine(tiny_qwen, EngineConfig(num_blocks=32, block_size=4, max_seqs=4))
    batched = eng.generate(prompts, params_list)
    assert [out.tokens for out in batched] == solo_tokens
    # Only the reserved NULL block remains allocated
    assert eng.cache.allocator.num_free == 32


def test_abort_releases_blocks(tiny_qwen: MiniQwen) -> None:
    eng = LLMEngine(tiny_qwen, EngineConfig(num_blocks=16, block_size=4, max_seqs=4))
    rid = eng.add_request([1, 2, 3], SamplingParams(max_new=10, temperature=0.0))
    eng.step()
    assert eng.cache.allocator.num_free < 16
    assert eng.abort(rid) is True
    assert eng.cache.allocator.num_free == 16
    assert eng.pop_output(rid).finish_reason == "abort"


def test_http_server_health_stats_and_completions(tiny_qwen: MiniQwen) -> None:
    eng = LLMEngine(tiny_qwen, EngineConfig(num_blocks=32, block_size=8, max_seqs=4))
    srv = MiniServer(eng, tokenizer=None, host="127.0.0.1", port=0)
    srv.start()
    try:
        with urllib.request.urlopen(f"{srv.url}/health") as r:
            health = json.loads(r.read().decode())
        assert health["status"] == "ok"

        body = json.dumps({"prompt_token_ids": [1, 2, 3, 4], "max_tokens": 5, "temperature": 0.0}).encode()
        req = urllib.request.Request(
            f"{srv.url}/v1/completions", data=body, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req) as r:
            reply = json.loads(r.read().decode())
        assert len(reply["choices"][0]["tokens"]) == 5
        assert reply["choices"][0]["finish_reason"] == "length"

        with urllib.request.urlopen(f"{srv.url}/v1/stats") as r:
            stats = json.loads(r.read().decode())
        assert stats["counters"]["tokens"] >= 5
    finally:
        srv.shutdown()
