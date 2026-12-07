# lite-llm-engine

A compact, readable **LLM inference and serving engine** built from scratch in PyTorch and Triton — covering the full serving stack from KV caching and continuous batching to PagedAttention, CUDA graphs, speculative decoding, weight-only INT8 quantization, custom Triton kernels, and an OpenAI-compatible HTTP streaming server.

## Project Structure

```text
lite-llm-engine/
├── src/lite_llm_engine/
│   ├── model/
│   │   ├── qwen.py                # MiniQwen (RMSNorm, RoPE, GQA expand/fold, SwiGLU)
│   │   └── quant.py               # Weight-only INT8 quantization & QWeight linear path
│   ├── cache/
│   │   ├── block_allocator.py     # FIFO physical block pool allocator
│   │   └── kv_cache.py            # KVCache, SlotCache, and PagedCache
│   ├── kernels/
│   │   ├── paged_attention.py     # In-place Triton PagedAttention kernels (simple & grouped)
│   │   └── int8_matmul.py         # Fused Triton weight-only INT8 matmul kernels
│   ├── engine/
│   │   ├── llm_engine.py          # LLMEngine (continuous batching, paged KV, graph decode, speculation)
│   │   ├── paged_graph.py         # Bucketed static paged decode step & CUDA graph manager
│   │   ├── graph_decode.py        # Single-stream CUDA-graph decoder (plain & speculative)
│   │   ├── sampling.py            # Greedy, temperature, top-k, top-p, per-request seeds
│   │   ├── speculative.py         # PromptLookup (n-gram) speculative decoding
│   │   ├── draft.py               # Small draft-model proposer & StaticForward
│   │   ├── batching.py            # Left padding & batch attention layout
│   │   ├── scheduler.py           # Static, online static, continuous, and paged schedulers
│   │   └── naive.py               # Baseline naive & cached generation loops
│   ├── serving/
│   │   └── server.py              # Thread-safe EngineThread & HTTP SSE `/v1/completions` server
│   ├── bench/                     # Roofline model, workloads, open/closed-loop load runners, plots
│   └── utils.py
├── docs/                          # Stage-by-stage write-ups & lessons learned (`docs/learned.md`)
├── results/                       # Recorded benchmark JSON reports & plots
└── tests/                         # Unit & GPU kernel test suite
```

## Quick Start

### Python API

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from lite_llm_engine import EngineConfig, LLMEngine, MiniQwen, SamplingParams

model_id = "Qwen/Qwen2.5-1.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id)
hf_model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16).cuda().eval()

engine = LLMEngine(
    MiniQwen(hf_model, max_pos=1024),
    EngineConfig(
        num_blocks=128,
        block_size=16,
        max_seqs=8,
        graph_decode=True,
        gqa="fold",
        attention="paged_grouped",
        speculate_k=4,
    ),
)
prompt_ids = tokenizer.encode("Explain PagedAttention in two sentences:")
outputs = engine.generate([prompt_ids], SamplingParams(max_new=64, temperature=0.0))
print(tokenizer.decode(outputs[0].tokens))
```

### HTTP Server

```bash
python -m lite_llm_engine.serving.server \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --graph --gqa fold --attention paged_grouped --speculate-k 4 --port 8000
```

```bash
curl -N localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Hello", "max_tokens": 32, "stream": true}'
```

### Run Tests

```bash
pytest -v
```

## Documentation

- [`docs/learned.md`](docs/learned.md): Concise synthesis of inference-engineering takeaways and negative results.
- [`REPORT.md`](REPORT.md) & [`RESULTS.md`](RESULTS.md): Detailed 14-stage narrative and benchmark tables.
