# lite-llm-engine

A compact, readable **LLM inference and serving engine** built from scratch in PyTorch and Triton — spanning the full 14-stage serving stack from KV caching and continuous batching to in-place Triton PagedAttention, fused weight-only INT8 matmul kernels, bucketed CUDA graphs, speculative decoding, Roofline profiling, and an OpenAI-compatible HTTP SSE server.

## Architecture

```mermaid
flowchart LR
    Client["Client / OpenAI SSE"] --> Server["HTTP SSE Server & EngineThread (serving/server.py)"]
    Server --> Scheduler["Continuous / Paged Scheduler (engine/llm_engine.py)"]
    Scheduler --> Allocator["BlockAllocator & PagedCache (cache/kv_cache.py)"]
    Scheduler --> Spec["Speculative Decoding: PromptLookup & DraftModel (engine/speculative.py)"]
    Scheduler --> Graph["Bucketed CUDA Graph Decode (engine/paged_graph.py, graph_decode.py)"]
    Allocator --> Model["MiniQwen: RMSNorm, RoPE, Folded GQA (model/qwen.py)"]
    Graph --> Model
    Spec --> Model
    Model --> TritonPA["In-Place Triton PagedAttention (kernels/paged_attention.py)"]
    Model --> TritonINT8["Weight-Only INT8 QWeight + Triton GEMV/GEMM (model/quant.py, kernels/int8_matmul.py)"]
    TritonPA --> Sampler["Sampling & Detokenizer Stream (engine/sampling.py)"]
    TritonINT8 --> Sampler
    Sampler --> Server
```

## Headline Results

### 1. 14-Stage Engine Progression (Tesla T4 16 GB — Qwen2.5-0.5B / 1.5B / 3B)

Measured on **NVIDIA Tesla T4** (`torch 2.10.0+cu128`, `Qwen/Qwen2.5-0.5B`, `1.5B`, `3B`); full tables and methodology live in [`RESULTS.md`](RESULTS.md) and [`REPORT.md`](REPORT.md).

| Optimization | Bottleneck Removed | Headline Measured Result | Stage & Evidence |
| --- | --- | --- | --- |
| Continuous batching | Padding & head-of-line blocking | **1.7x–2.2x** higher goodput than static batching at equal concurrency | [Stage 4](docs/stage4.md) · [numbers](RESULTS.md#stage4-closed) |
| Paged KV cache | Contiguous KV fragmentation | **1.1x–1.7x** higher goodput in identical tight KV memory | [Stage 5](docs/stage5.md) · [numbers](RESULTS.md#stage5-memory) |
| Weight-only INT8 + Triton kernel | Dequantize copy; 2x weight bandwidth | **50%** weight bytes read/step (-0.04% PPL on 1.5B); **1.4x–1.7x** faster decode step vs FP16 in CUDA graph (0.5B–3B) | [Stages 8–9](docs/stage9.md) · [numbers](RESULTS.md#stage9-step) |
| CUDA-graph decode + speculation | Launch overhead & 1 tok/read limit | Up to **3.7x** faster plain decode (INT8 graph vs eager FP16); **6.3x** copy / **2.0x** code (3B, FP16 graph + lookup) | [Stages 10–11](docs/stage11.md) · [numbers](RESULTS.md#stage11-speculation) |
| Folded GQA + fine buckets | KV head copy & gather padding | 1.5B at 8 req/s: TPOT **160 ms → 72 ms**; capacity **2 → 8 req/s**; moves **29%** of attention bytes | [Stage 13](docs/stage13.md) · [numbers](RESULTS.md#stage13-levers) |
| In-place Triton PagedAttention | Per-step block gather copy | 1.5B at 8 req/s: TPOT **139 ms → 38 ms** (43 ms over HTTP vs vLLM 18 ms) | [Stage 14](docs/stage14.md) · [numbers](RESULTS.md#stage14-load) |

| End-to-End Serving Goodput (1.5B, Tesla T4) | Decode TPOT Under Load (1.5B, Tesla T4) | Fused Triton INT8 vs FP16 Step Time (0.5B–3B, Tesla T4) |
| :---: | :---: | :---: |
| ![Stage 14 Goodput (Qwen2.5-1.5B)](results/stage14_goodput_1p5b.png) | ![Stage 14 TPOT (Qwen2.5-1.5B)](results/stage14_tpot_1p5b.png) | ![Stage 9 Fused INT8 Step Time](results/stage9_step_time.png) |

### 2. Edge-Budget Benchmark (8 GB Consumer GPU — Qwen2.5-1.5B-Instruct)

Measured on **NVIDIA GeForce RTX 4060 Laptop GPU** (`7815.6 MiB` VRAM, PyTorch `2.6.0+cu124`, Triton `3.2.0`, `max_pos=1024`, `block_size=16`). Full JSON/Markdown artifacts: [`results/edge_budget.json`](results/edge_budget.json) and [`results/edge_budget.md`](results/edge_budget.md).

**Single-Stream Decode (Batch = 1):**

| Precision | Execution Mode | Weights (MB) | Read / Step (MB) | Peak VRAM (MB) | Decode (tok/s) | TPOT p50 (ms) | TPOT p99 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP16 | `eager` | 2944.4 | 2944.4 | 2958.4 | 66.2 | 15.07 | 15.70 |
| FP16 | `cuda_graph` | 2944.4 | 2944.4 | 2980.3 | 70.5 | 14.16 | 14.36 |
| INT8 (`triton`) | `eager` | 1919.0 | 1473.9 | 1949.8 | 67.2 | 14.79 | 15.76 |
| **INT8 (`triton`)** | **`cuda_graph`** | **1919.0** | **1473.9** | **1980.4** | **122.9** | **8.14** | **8.15** |

**Batched Serving (Shared 29.7 MiB KV Pool) & Max Concurrent Sequences Before OOM (`8.0 GB` Budget):**

| Precision | KV Cache | Peak VRAM (MB) | Decode (tok/s) | Total Goodput (tok/s) | TPOT p50 / p99 (ms) | Max Active (29.7 MiB Pool) | Max Concurrent Seqs (8 GB OOM Probe) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP16 | Contiguous (`SlotCache`) | 3033.1 | 113.8 | 108.9 | 17.46 / 19.45 | 2 | 159 |
| FP16 | Paged (`PagedCache`) | 3033.2 | **267.7** | **230.2** | 23.85 / 29.33 | **10** | 1,456 |
| INT8 (`triton`) | Contiguous (`SlotCache`) | **2028.7** | 76.8 | 72.6 | 25.88 / 29.11 | 2 | 173 |
| INT8 (`triton`) | Paged (`PagedCache`) | 2423.9 | 175.6 | 147.9 | 39.29 / 43.64 | **10** | **1,583** |

> **Reproduce on any CUDA GPU (8 GB+):**
> ```bash
> python -m lite_llm_engine.bench.edge_budget \
>   --model Qwen/Qwen2.5-1.5B-Instruct \
>   --vram-budget-gb 8.0 --max-pos 1024 --block-size 16 --quick
> ```
> Or via the installed console entry point: `lite-llm-edge-bench --quick`.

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
│   ├── bench/
│   │   ├── edge_budget.py         # Consumer/edge GPU preset (FP16 vs INT8, Contiguous vs Paged)
│   │   └── ...                    # Roofline model, workloads, open/closed-loop load runners, plots
│   └── utils.py
├── docs/                          # Stage-by-stage write-ups & lessons learned (`docs/learned.md`)
├── results/                       # Recorded benchmark JSON/Markdown reports & plots
└── tests/                         # Unit & GPU kernel test suite
```

## Quick Start

### Install

```bash
pip install -e ".[dev]"
# Optional: Triton kernels & plotting extras
pip install -e ".[triton,bench]"
```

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

### Tests & Linting

```bash
# CPU-safe test suite (runs in CI without a GPU)
pytest -v -m "not cuda"

# Full test suite including Triton PagedAttention & INT8 CUDA kernel tests
pytest -v

# Lint
ruff check src tests
```

## Documentation

- [`docs/learned.md`](docs/learned.md): Concise synthesis of inference-engineering takeaways and negative results.
- [`REPORT.md`](REPORT.md) & [`RESULTS.md`](RESULTS.md): Detailed 14-stage narrative and benchmark tables.
- [`results/edge_budget.md`](results/edge_budget.md): Full 8 GB GPU edge-budget benchmark report.
