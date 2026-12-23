# Edge-Budget Benchmark Report

- **Hardware:** `NVIDIA GeForce RTX 4060 Laptop GPU` (7815.6 MiB total VRAM, target budget `8.0 GB`)
- **Model:** `Qwen/Qwen2.5-1.5B-Instruct` (`max_pos=1024`, `block_size=16`)
- **Runtime:** PyTorch `2.6.0+cu124` / Triton `3.2.0` / Python `3.13.12`
- **Workload:** `quick` preset, `12` mixed-length requests, shared KV pool `29.7 MiB`, INT8 path `triton`
- **Reproduce:** `python -m lite_llm_engine.bench.edge_budget --model Qwen/Qwen2.5-1.5B-Instruct --vram-budget-gb 8.0 --max-pos 1024 --block-size 16 --quick`

## 1. Single-Stream Decode (Batch = 1): FP16 vs Weight-Only INT8

| Precision | Mode | Kernel Path | Weights (MB) | Read / Step (MB) | Peak VRAM (MB) | Decode (tok/s) | TPOT p50 (ms) | TPOT p99 (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP16 | `eager` | `fp16` | 2944.4 | 2944.4 | 2958.4 | 66.2 | 15.07 | 15.70 |
| FP16 | `cuda_graph` | `fp16` | 2944.4 | 2944.4 | 2980.3 | 70.5 | 14.16 | 14.36 |
| INT8 | `eager` | `triton` | 1919.0 | 1473.9 | 1949.8 | 67.2 | 14.79 | 15.76 |
| INT8 | `cuda_graph` | `triton` | 1919.0 | 1473.9 | 1980.4 | 122.9 | 8.14 | 8.15 |

## 2. Batched Serving Under Fixed KV Pool: FP16 vs INT8 × Contiguous vs Paged

| Precision | KV Cache | Weights (MB) | KV Pool (MB) | Peak VRAM (MB) | Decode (tok/s) | Total Goodput (tok/s) | TPOT p50 (ms) | TPOT p99 (ms) | Max Active Seqs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP16 | contiguous | 2944.4 | 29.7 | 3033.1 | 113.8 | 108.9 | 17.46 | 19.45 | 2 |
| FP16 | paged | 2944.4 | 29.3 | 3033.2 | 267.7 | 230.2 | 23.85 | 29.33 | 10 |
| INT8 | contiguous | 1919.0 | 29.7 | 2028.7 | 76.8 | 72.6 | 25.88 | 29.11 | 2 |
| INT8 | paged | 1919.0 | 29.3 | 2423.9 | 175.6 | 147.9 | 39.29 | 43.64 | 10 |

## 3. Max Concurrent Sequences Before OOM (`8.0 GB` Budget)

Contiguous (`SlotCache`) reserves worst-case `max_pos=1024` tokens per slot; Paged (`PagedCache`) reserves blocks for the workload's typical length (`105` tokens).

| Precision | KV Cache | Weights (MB) | Max Concurrent Seqs | KV Allocated (MB) | Peak VRAM (MB) | Stop Reason |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| FP16 | contiguous | 2944.4 | **159** | 4452.0 | 7422.2 | `cuda_oom` |
| FP16 | paged | 2944.4 | **1456** | 4459.0 | 7431.0 | `cuda_oom` |
| INT8 | contiguous | 1919.0 | **173** | 4844.0 | 6789.4 | `cuda_oom` |
| INT8 | paged | 1919.0 | **1583** | 4847.9 | 6794.2 | `cuda_oom` |
