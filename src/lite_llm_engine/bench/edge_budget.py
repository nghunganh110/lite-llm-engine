"""Resource-constrained / edge-budget benchmark preset.

Compares FP16 vs Weight-only INT8 (Triton fused kernel) and Contiguous (SlotCache)
vs Paged (PagedCache) KV caches under a consumer/edge GPU memory budget (default 8 GB).

Reports:
  - Model weight footprint (MB) and peak VRAM (MB)
  - Decode throughput (tok/s) and TPOT p50 / p99 (ms)
  - Max concurrent sequences before OOM within the configured VRAM budget

Usage:
  python -m lite_llm_engine.bench.edge_budget --quick
  python -m lite_llm_engine.bench.edge_budget --model Qwen/Qwen2.5-1.5B-Instruct --vram-budget-gb 8.0 --quick
"""

from __future__ import annotations

import argparse
import gc
import math
import os
import platform
import random
import statistics
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from lite_llm_engine.bench.io import save_results
from lite_llm_engine.bench.metrics import pct, summarize_online
from lite_llm_engine.cache.kv_cache import KVCache, PagedCache, SlotCache
from lite_llm_engine.engine.graph_decode import GraphDecoder
from lite_llm_engine.engine.scheduler import Request, run_continuous, run_paged
from lite_llm_engine.kernels.int8_matmul import HAVE_TRITON
from lite_llm_engine.model.quant import quantize_model, weight_bytes_read, weight_bytes_stored
from lite_llm_engine.model.qwen import MiniQwen

MB = 1024 * 1024
GB = 1024 * 1024 * 1024


@dataclass
class ServingCellResult:
    precision: str
    kv_mode: str
    quant_path: str
    weight_mb: float
    kv_pool_mb: float
    peak_vram_mb: float
    decode_tok_s: float
    total_tok_s: float
    tpot_p50_ms: float
    tpot_p99_ms: float
    ttft_p50_ms: float
    ttft_p99_ms: float
    max_active_seqs: int
    n_requests: int
    makespan_s: float


@dataclass
class SingleDecodeResult:
    precision: str
    execution_mode: str
    quant_path: str
    weight_mb: float
    bytes_read_mb: float
    peak_vram_mb: float
    decode_tok_s: float
    tpot_p50_ms: float
    tpot_p99_ms: float


@dataclass
class ConcurrencyProbeResult:
    precision: str
    kv_mode: str
    vram_budget_mb: float
    weight_mb: float
    max_seq_len: int
    typical_seq_len: int
    max_concurrent_seqs: int
    kv_allocated_mb: float
    peak_vram_mb: float
    stop_reason: str


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _clear_memory(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def _peak_vram_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / MB
    return 0.0


def build_mixed_workload(
    vocab_size: int,
    n_requests: int,
    max_pos: int,
    seed: int = 42,
    quick: bool = True,
) -> list[Request]:
    """Build a reproducible mixed-length request stream (short + one anchor long prompt).

    The mix reflects realistic edge serving where most prompts are short/medium while
    occasional longer requests force a contiguous SlotCache to reserve worst-case
    slot width across every active slot.
    """
    rng = random.Random(seed)
    long_prompt = min(max_pos - 64, 512 if quick else 768)
    long_prompt = max(long_prompt, 64)
    long_new = min(max_pos - long_prompt, 32 if quick else 64)

    short_prompt_lo, short_prompt_hi = (24, 96) if quick else (32, 160)
    short_new_lo, short_new_hi = (16, 48) if quick else (24, 96)

    requests: list[Request] = []
    lo_tok = min(100, max(1, vocab_size - 1))
    hi_tok = max(lo_tok, vocab_size - 1)

    for i in range(n_requests):
        if i == 0:
            p_len, m_new = long_prompt, max(8, long_new)
        else:
            p_len = rng.randint(short_prompt_lo, min(short_prompt_hi, max_pos - 32))
            m_new = rng.randint(short_new_lo, min(short_new_hi, max_pos - p_len))
        prompt_ids = [rng.randint(lo_tok, hi_tok) for _ in range(p_len)]
        # Burst arrival so scheduler concurrency & KV pool pressure are exercised immediately
        arrival_s = 0.0 if i < max(4, n_requests // 2) else round((i - n_requests // 2) * 0.02, 4)
        requests.append(Request(id=i, prompt_ids=prompt_ids, max_new=m_new, arrival_s=arrival_s))
    return requests


@torch.no_grad()
def benchmark_single_stream(
    model: MiniQwen,
    precision: str,
    quant_path: str,
    prompt_len: int = 64,
    gen_tokens: int = 48,
    warmup_tokens: int = 6,
    seed: int = 42,
) -> SingleDecodeResult:
    """Measure single-stream (batch=1) autoregressive decode speed and TPOT."""
    device = model.device
    vocab = model.lm_head.shape[0]
    rng = random.Random(seed)
    prompt_ids = [rng.randint(1, max(1, vocab - 1)) for _ in range(prompt_len)]
    max_len = prompt_len + gen_tokens + warmup_tokens + 2

    _clear_memory(device)
    cache = KVCache(model.n_layers, 1, model.n_kv, max_len, model.hd, device, model.dtype)
    ids = torch.tensor([prompt_ids], device=device)

    # Prefill
    tok = int(model.forward(ids, cache).argmax(-1))
    _sync(device)

    # Warmup decode steps (compiles Triton kernels if active)
    for _ in range(warmup_tokens):
        tok = int(model.forward(torch.tensor([[tok]], device=device), cache).argmax(-1))
    _sync(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    step_ms: list[float] = []
    t_total0 = time.perf_counter()
    for _ in range(gen_tokens):
        t0 = time.perf_counter()
        tok = int(model.forward(torch.tensor([[tok]], device=device), cache).argmax(-1))
        _sync(device)
        step_ms.append((time.perf_counter() - t0) * 1000.0)
    total_s = time.perf_counter() - t_total0
    peak_mb = _peak_vram_mb(device)

    del cache
    _clear_memory(device)

    return SingleDecodeResult(
        precision=precision,
        execution_mode="eager",
        quant_path=quant_path,
        weight_mb=round(weight_bytes_stored(model) / MB, 2),
        bytes_read_mb=round(weight_bytes_read(model) / MB, 2),
        peak_vram_mb=round(peak_mb, 2),
        decode_tok_s=round(gen_tokens / max(total_s, 1e-9), 2),
        tpot_p50_ms=round(pct(step_ms, 50), 3),
        tpot_p99_ms=round(pct(step_ms, 99), 3),
    )


@torch.no_grad()
def benchmark_single_stream_graph(
    model: MiniQwen,
    precision: str,
    quant_path: str,
    prompt_len: int = 64,
    gen_tokens: int = 48,
    seed: int = 42,
) -> SingleDecodeResult:
    """Measure single-stream decode inside a captured CUDA graph (removes Python/Triton launch overhead)."""
    device = model.device
    vocab = model.lm_head.shape[0]
    rng = random.Random(seed)
    prompt_ids = [rng.randint(1, max(1, vocab - 1)) for _ in range(prompt_len)]
    max_len = prompt_len + gen_tokens + 8

    _clear_memory(device)
    decoder = GraphDecoder(model, max_len=max_len, capture=(device.type == "cuda"), pad_head=(precision == "fp16"))

    # Warmup call so graph replay & allocator settle
    decoder.plain(prompt_ids, min(8, gen_tokens))
    _sync(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # Measure per-step replay latency directly for exact p50/p99 TPOT, plus full replay throughput
    step = decoder.step
    tok = decoder._prefill(prompt_ids).argmax(-1, keepdim=True)
    step.ids.copy_(tok)
    step.pos.fill_(len(prompt_ids))
    _sync(device)

    step_ms: list[float] = []
    t_total0 = time.perf_counter()
    for _ in range(gen_tokens):
        t0 = time.perf_counter()
        nxt = step.replay().argmax(-1, keepdim=True)
        step.ids.copy_(nxt)
        step.pos.add_(1)
        _sync(device)
        step_ms.append((time.perf_counter() - t0) * 1000.0)
    total_s = time.perf_counter() - t_total0
    peak_mb = _peak_vram_mb(device)
    mode = "cuda_graph" if decoder.mode == "graph" else "static"

    decoder = None
    _clear_memory(device)

    return SingleDecodeResult(
        precision=precision,
        execution_mode=mode,
        quant_path=quant_path,
        weight_mb=round(weight_bytes_stored(model) / MB, 2),
        bytes_read_mb=round(weight_bytes_read(model) / MB, 2),
        peak_vram_mb=round(peak_mb, 2),
        decode_tok_s=round(gen_tokens / max(total_s, 1e-9), 2),
        tpot_p50_ms=round(pct(step_ms, 50), 3),
        tpot_p99_ms=round(pct(step_ms, 99), 3),
    )


@torch.no_grad()
def benchmark_serving_cell(
    model: MiniQwen,
    requests: list[Request],
    precision: str,
    kv_mode: str,
    quant_path: str,
    kv_budget_bytes: int,
    block_size: int = 16,
    max_seqs_cap: int = 32,
) -> ServingCellResult:
    """Run one (precision, kv_mode) cell on the shared request workload and KV budget."""
    device = model.device
    bpt = KVCache.bytes_per_token(model.n_layers, model.n_kv, model.hd, model.dtype.itemsize)
    max_req_len = max(len(r.prompt_ids) + r.max_new - 1 for r in requests)

    _clear_memory(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    if kv_mode == "contiguous":
        slot_bytes = max_req_len * bpt
        slots = max(1, int(kv_budget_bytes // slot_bytes))
        kv_pool_bytes = slots * slot_bytes
        run = run_continuous(model, requests, slots=slots)
    elif kv_mode == "paged":
        block_bytes = block_size * bpt
        min_blocks = math.ceil(max_req_len / block_size)
        num_blocks = max(min_blocks, int(kv_budget_bytes // block_bytes))
        kv_pool_bytes = num_blocks * block_bytes
        run = run_paged(model, requests, num_blocks=num_blocks, block_size=block_size, max_seqs=max_seqs_cap)
    else:
        raise ValueError(f"Unsupported kv_mode: {kv_mode!r}")

    _sync(device)
    peak_mb = _peak_vram_mb(device)
    summary = summarize_online(run)

    step_times_ms = [s["step_s"] * 1000.0 for s in run.steps]
    total_gen_tokens = sum(r.max_new for r in run.results)
    decode_only_s = sum(s["step_s"] for s in run.steps)
    decode_tokens = sum(s["active"] for s in run.steps)
    decode_tok_s = decode_tokens / max(decode_only_s, 1e-9) if decode_tokens > 0 else summary["out_tok_s"]

    tpot_p50_ms = summary["tpot_p50_s"] * 1000.0 if not math.isnan(summary["tpot_p50_s"]) else pct(step_times_ms, 50)
    tpot_p99_ms = summary["tpot_p99_s"] * 1000.0 if not math.isnan(summary["tpot_p99_s"]) else pct(step_times_ms, 99)
    max_active = max((s["active"] for s in run.steps), default=1)

    _clear_memory(device)

    return ServingCellResult(
        precision=precision,
        kv_mode=kv_mode,
        quant_path=quant_path,
        weight_mb=round(weight_bytes_stored(model) / MB, 2),
        kv_pool_mb=round(kv_pool_bytes / MB, 2),
        peak_vram_mb=round(peak_mb, 2),
        decode_tok_s=round(decode_tok_s, 2),
        total_tok_s=round(total_gen_tokens / max(run.makespan_s, 1e-9), 2),
        tpot_p50_ms=round(tpot_p50_ms, 3),
        tpot_p99_ms=round(tpot_p99_ms, 3),
        ttft_p50_ms=round(summary["ttft_p50_s"] * 1000.0, 3),
        ttft_p99_ms=round(summary["ttft_p99_s"] * 1000.0, 3),
        max_active_seqs=max_active,
        n_requests=len(run.results),
        makespan_s=round(run.makespan_s, 4),
    )


@torch.no_grad()
def probe_max_concurrent_seqs(
    model: MiniQwen,
    precision: str,
    kv_mode: str,
    vram_budget_mb: float,
    max_seq_len: int = 1024,
    typical_seq_len: int = 256,
    block_size: int = 16,
    activation_headroom_mb: float = 512.0,
    max_probe_cap: int = 4096,
) -> ConcurrencyProbeResult:
    """Find max concurrent sequences that fit and execute within `vram_budget_mb` without OOM.

    - Contiguous (`SlotCache`): reserves `max_seq_len` per concurrent sequence.
    - Paged (`PagedCache`): reserves `ceil(typical_seq_len / block_size)` blocks per sequence.

    Performs live tensor allocation + a 1-step attention/KV write verification on the
    active device (with binary search) and catches OOM cleanly.
    """
    device = model.device
    weight_mb = weight_bytes_stored(model) / MB
    bpt = KVCache.bytes_per_token(model.n_layers, model.n_kv, model.hd, model.dtype.itemsize)
    usable_kv_mb = max(0.0, vram_budget_mb - weight_mb - activation_headroom_mb)

    if kv_mode == "contiguous":
        per_seq_bytes = max_seq_len * bpt
    elif kv_mode == "paged":
        blocks_per_seq = math.ceil(typical_seq_len / block_size)
        per_seq_bytes = blocks_per_seq * block_size * bpt
    else:
        raise ValueError(f"Unsupported kv_mode: {kv_mode!r}")

    analytical_max = min(max_probe_cap, int((usable_kv_mb * MB) // max(per_seq_bytes, 1)))
    if analytical_max <= 0:
        return ConcurrencyProbeResult(
            precision=precision,
            kv_mode=kv_mode,
            vram_budget_mb=round(vram_budget_mb, 1),
            weight_mb=round(weight_mb, 2),
            max_seq_len=max_seq_len,
            typical_seq_len=typical_seq_len,
            max_concurrent_seqs=0,
            kv_allocated_mb=0.0,
            peak_vram_mb=round(weight_mb, 2),
            stop_reason="budget_exhausted_by_weights",
        )

    def _try_n(n_seqs: int) -> tuple[bool, float, float, str]:
        _clear_memory(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        cache = None
        try:
            if kv_mode == "contiguous":
                cache = SlotCache(model.n_layers, n_seqs, model.n_kv, max_seq_len, model.hd, device, model.dtype)
                kv_mb = cache.nbytes / MB
                # Touch one decode write step at position 0 to confirm memory is live & usable
                for i in range(n_seqs):
                    cache.lens[i] = min(typical_seq_len - 1, max_seq_len - 2)
                view = cache.decode_view()
                dummy_k = torch.zeros((n_seqs, model.n_kv, 1, model.hd), device=device, dtype=model.dtype)
                view.update(0, dummy_k, dummy_k)
                del view, dummy_k
            else:
                blocks_per_seq = math.ceil(typical_seq_len / block_size)
                num_blocks = n_seqs * blocks_per_seq
                cache = PagedCache(model.n_layers, num_blocks, block_size, model.n_kv, model.hd, device, model.dtype)
                kv_mb = cache.nbytes / MB
                for i in range(n_seqs):
                    cache.add(i, typical_seq_len)
                    cache.lens[i] = typical_seq_len - 1
                view = cache.decode_view(list(range(n_seqs)))
                dummy_k = torch.zeros((n_seqs, model.n_kv, 1, model.hd), device=device, dtype=model.dtype)
                view.write(0, dummy_k, dummy_k)
                del view, dummy_k

            _sync(device)
            peak_mb = _peak_vram_mb(device) if device.type == "cuda" else (weight_mb + kv_mb)
            within_budget = peak_mb <= vram_budget_mb
            cache = None
            _clear_memory(device)
            return within_budget, kv_mb, peak_mb, "ok" if within_budget else "vram_budget_cap"
        except (torch.cuda.OutOfMemoryError, RuntimeError, MemoryError) as exc:
            cache = None
            _clear_memory(device)
            msg = str(exc).lower()
            if "out of memory" in msg or isinstance(exc, (torch.cuda.OutOfMemoryError, MemoryError)):
                return False, 0.0, vram_budget_mb, "cuda_oom"
            raise

    # Binary search in [1, analytical_max]
    lo, hi = 1, analytical_max
    best = 0
    best_kv_mb = 0.0
    best_peak_mb = weight_mb
    last_reason = "vram_budget_cap"

    # Fast check at analytical_max first to avoid redundant allocations when it fits cleanly
    ok, kv_mb, peak_mb, reason = _try_n(hi)
    if ok:
        best, best_kv_mb, best_peak_mb = hi, kv_mb, peak_mb
        last_reason = "vram_budget_cap" if hi < max_probe_cap else "probe_cap_reached"
    else:
        last_reason = reason
        hi -= 1
        while lo <= hi:
            mid = (lo + hi) // 2
            ok, kv_mb, peak_mb, reason = _try_n(mid)
            if ok:
                best, best_kv_mb, best_peak_mb = mid, kv_mb, peak_mb
                lo = mid + 1
            else:
                last_reason = reason
                hi = mid - 1

    return ConcurrencyProbeResult(
        precision=precision,
        kv_mode=kv_mode,
        vram_budget_mb=round(vram_budget_mb, 1),
        weight_mb=round(weight_mb, 2),
        max_seq_len=max_seq_len,
        typical_seq_len=typical_seq_len,
        max_concurrent_seqs=best,
        kv_allocated_mb=round(best_kv_mb, 2),
        peak_vram_mb=round(best_peak_mb, 2),
        stop_reason=last_reason,
    )


def run_edge_budget_benchmark(
    fp16_model: MiniQwen,
    model_name: str,
    vram_budget_gb: float = 8.0,
    max_pos: int = 1024,
    block_size: int = 16,
    kv_budget_mb: float | None = None,
    quick: bool = True,
    int8_path: str = "auto",
    seed: int = 42,
    probe_headroom_mb: float | None = None,
) -> dict[str, Any]:
    """Execute the full edge-budget comparison on an already-loaded MiniQwen model."""
    device = fp16_model.device
    if int8_path == "auto":
        resolved_int8_path = "triton" if (device.type == "cuda" and HAVE_TRITON) else "dequant"
    else:
        resolved_int8_path = int8_path

    n_requests = 12 if quick else 24
    requests = build_mixed_workload(
        vocab_size=fp16_model.lm_head.shape[0],
        n_requests=n_requests,
        max_pos=max_pos,
        seed=seed,
        quick=quick,
    )

    bpt = KVCache.bytes_per_token(fp16_model.n_layers, fp16_model.n_kv, fp16_model.hd, fp16_model.dtype.itemsize)
    max_req_len = max(len(r.prompt_ids) + r.max_new - 1 for r in requests)
    if kv_budget_mb is None:
        # Tight edge KV pool: fits exactly 2 worst-case contiguous slots, letting Paged KV
        # pack far more short/medium requests into the exact same memory footprint.
        kv_budget_bytes = max(2 * max_req_len * bpt, 4 * block_size * bpt)
    else:
        kv_budget_bytes = max(int(kv_budget_mb * MB), max_req_len * bpt)

    vram_budget_mb = vram_budget_gb * 1024.0
    headroom_mb = (512.0 if device.type == "cuda" else 64.0) if probe_headroom_mb is None else probe_headroom_mb
    typical_seq_len = int(statistics.median(len(r.prompt_ids) + r.max_new for r in requests))

    single_results: list[SingleDecodeResult] = []
    serving_results: list[ServingCellResult] = []
    concurrency_results: list[ConcurrencyProbeResult] = []

    gen_tokens = 48 if quick else 96
    prompt_len = min(64, max_pos - gen_tokens - 16)

    # 1) FP16 benchmarks
    single_results.append(
        benchmark_single_stream(
            fp16_model,
            precision="fp16",
            quant_path="fp16",
            prompt_len=prompt_len,
            gen_tokens=gen_tokens,
            seed=seed,
        )
    )
    if device.type == "cuda":
        single_results.append(
            benchmark_single_stream_graph(
                fp16_model,
                precision="fp16",
                quant_path="fp16",
                prompt_len=prompt_len,
                gen_tokens=gen_tokens,
                seed=seed,
            )
        )
    for kv_mode in ("contiguous", "paged"):
        serving_results.append(
            benchmark_serving_cell(
                fp16_model,
                requests,
                precision="fp16",
                kv_mode=kv_mode,
                quant_path="fp16",
                kv_budget_bytes=kv_budget_bytes,
                block_size=block_size,
            )
        )
        concurrency_results.append(
            probe_max_concurrent_seqs(
                fp16_model,
                precision="fp16",
                kv_mode=kv_mode,
                vram_budget_mb=vram_budget_mb,
                max_seq_len=max_pos,
                typical_seq_len=typical_seq_len,
                block_size=block_size,
                activation_headroom_mb=headroom_mb,
            )
        )

    # 2) Quantize to weight-only INT8 in-place so FP16 weights don't double-occupy VRAM on 8 GB GPUs
    quantize_model(
        fp16_model,
        per_channel=True,
        path=resolved_int8_path,
        quantize_lm_head=True,
        inplace=True,
    )
    _clear_memory(device)

    single_results.append(
        benchmark_single_stream(
            fp16_model,
            precision="int8",
            quant_path=resolved_int8_path,
            prompt_len=prompt_len,
            gen_tokens=gen_tokens,
            seed=seed,
        )
    )
    if device.type == "cuda":
        single_results.append(
            benchmark_single_stream_graph(
                fp16_model,
                precision="int8",
                quant_path=resolved_int8_path,
                prompt_len=prompt_len,
                gen_tokens=gen_tokens,
                seed=seed,
            )
        )
    for kv_mode in ("contiguous", "paged"):
        serving_results.append(
            benchmark_serving_cell(
                fp16_model,
                requests,
                precision="int8",
                kv_mode=kv_mode,
                quant_path=resolved_int8_path,
                kv_budget_bytes=kv_budget_bytes,
                block_size=block_size,
            )
        )
        concurrency_results.append(
            probe_max_concurrent_seqs(
                fp16_model,
                precision="int8",
                kv_mode=kv_mode,
                vram_budget_mb=vram_budget_mb,
                max_seq_len=max_pos,
                typical_seq_len=typical_seq_len,
                block_size=block_size,
                activation_headroom_mb=headroom_mb,
            )
        )

    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    total_vram_mb = (
        round(torch.cuda.get_device_properties(device).total_memory / MB, 1) if device.type == "cuda" else 0.0
    )

    triton_ver = None
    if HAVE_TRITON:
        import triton

        triton_ver = getattr(triton, "__version__", "unknown")

    return {
        "meta": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "model": model_name,
            "preset": "quick" if quick else "full",
            "device": str(device),
            "gpu_name": gpu_name,
            "gpu_total_vram_mb": total_vram_mb,
            "vram_budget_gb": vram_budget_gb,
            "max_pos": max_pos,
            "block_size": block_size,
            "kv_pool_budget_mb": round(kv_budget_bytes / MB, 2),
            "typical_seq_len": typical_seq_len,
            "n_requests": n_requests,
            "int8_path": resolved_int8_path,
            "torch_version": torch.__version__,
            "triton_version": triton_ver,
            "python_version": platform.python_version(),
            "command": (
                f"python -m lite_llm_engine.bench.edge_budget --model {model_name} "
                f"--vram-budget-gb {vram_budget_gb} --max-pos {max_pos} --block-size {block_size}"
                + (" --quick" if quick else "")
            ),
        },
        "single_stream": [asdict(r) for r in single_results],
        "serving_matrix": [asdict(r) for r in serving_results],
        "concurrency_probe": [asdict(r) for r in concurrency_results],
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    """Format the benchmark JSON payload into a clean Markdown report."""
    meta = report["meta"]
    lines = [
        "# Edge-Budget Benchmark Report",
        "",
        f"- **Hardware:** `{meta['gpu_name']}` ({meta['gpu_total_vram_mb']} MiB total VRAM, target budget `{meta['vram_budget_gb']} GB`)",
        f"- **Model:** `{meta['model']}` (`max_pos={meta['max_pos']}`, `block_size={meta['block_size']}`)",
        f"- **Runtime:** PyTorch `{meta['torch_version']}` / Triton `{meta['triton_version']}` / Python `{meta['python_version']}`",
        f"- **Workload:** `{meta['preset']}` preset, `{meta['n_requests']}` mixed-length requests, shared KV pool `{meta['kv_pool_budget_mb']} MiB`, INT8 path `{meta['int8_path']}`",
        f"- **Reproduce:** `{meta['command']}`",
        "",
        "## 1. Single-Stream Decode (Batch = 1): FP16 vs Weight-Only INT8",
        "",
        "| Precision | Mode | Kernel Path | Weights (MB) | Read / Step (MB) | Peak VRAM (MB) | Decode (tok/s) | TPOT p50 (ms) | TPOT p99 (ms) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in report["single_stream"]:
        lines.append(
            f"| {r['precision'].upper()} | `{r['execution_mode']}` | `{r['quant_path']}` | {r['weight_mb']:.1f} | {r['bytes_read_mb']:.1f} | "
            f"{r['peak_vram_mb']:.1f} | {r['decode_tok_s']:.1f} | {r['tpot_p50_ms']:.2f} | {r['tpot_p99_ms']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Batched Serving Under Fixed KV Pool: FP16 vs INT8 × Contiguous vs Paged",
            "",
            "| Precision | KV Cache | Weights (MB) | KV Pool (MB) | Peak VRAM (MB) | Decode (tok/s) | Total Goodput (tok/s) | TPOT p50 (ms) | TPOT p99 (ms) | Max Active Seqs |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in report["serving_matrix"]:
        lines.append(
            f"| {r['precision'].upper()} | {r['kv_mode']} | {r['weight_mb']:.1f} | {r['kv_pool_mb']:.1f} | "
            f"{r['peak_vram_mb']:.1f} | {r['decode_tok_s']:.1f} | {r['total_tok_s']:.1f} | "
            f"{r['tpot_p50_ms']:.2f} | {r['tpot_p99_ms']:.2f} | {r['max_active_seqs']} |"
        )

    lines.extend(
        [
            "",
            f"## 3. Max Concurrent Sequences Before OOM (`{meta['vram_budget_gb']} GB` Budget)",
            "",
            f"Contiguous (`SlotCache`) reserves worst-case `max_pos={meta['max_pos']}` tokens per slot; "
            f"Paged (`PagedCache`) reserves blocks for the workload's typical length (`{meta['typical_seq_len']}` tokens).",
            "",
            "| Precision | KV Cache | Weights (MB) | Max Concurrent Seqs | KV Allocated (MB) | Peak VRAM (MB) | Stop Reason |",
            "| --- | --- | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for r in report["concurrency_probe"]:
        lines.append(
            f"| {r['precision'].upper()} | {r['kv_mode']} | {r['weight_mb']:.1f} | **{r['max_concurrent_seqs']}** | "
            f"{r['kv_allocated_mb']:.1f} | {r['peak_vram_mb']:.1f} | `{r['stop_reason']}` |"
        )

    lines.append("")
    return "\n".join(lines)


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Edge-budget benchmark: FP16 vs INT8 (Triton) and Contiguous vs Paged KV cache."
    )
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct", help="Hugging Face model ID or local path")
    p.add_argument("--quick", action="store_true", help="Run compact preset (~30-60s on a single 8 GB GPU)")
    p.add_argument("--vram-budget-gb", type=float, default=8.0, help="Target GPU VRAM budget in GB (default: 8.0)")
    p.add_argument("--max-pos", type=int, default=1024, help="Maximum sequence length / RoPE table length")
    p.add_argument("--block-size", type=int, default=16, help="Paged KV cache block size in tokens")
    p.add_argument("--kv-budget-mb", type=float, default=None, help="Optional explicit shared KV pool size in MB")
    p.add_argument("--int8-path", choices=("auto", "triton", "dequant"), default="auto", help="INT8 matmul backend")
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto", help="Execution device")
    p.add_argument("--seed", type=int, default=42, help="Random seed for deterministic workload generation")
    p.add_argument("--out-dir", default="results", help="Output directory for edge_budget.json and edge_budget.md")
    return p


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = make_parser().parse_args(argv)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    dtype = torch.float16 if device.type == "cuda" else torch.float32
    from transformers import AutoModelForCausalLM

    hf_model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()
    mini = MiniQwen(hf_model, max_pos=args.max_pos)
    del hf_model
    _clear_memory(device)

    report = run_edge_budget_benchmark(
        mini,
        model_name=args.model,
        vram_budget_gb=args.vram_budget_gb,
        max_pos=args.max_pos,
        block_size=args.block_size,
        kv_budget_mb=args.kv_budget_mb,
        quick=args.quick,
        int8_path=args.int8_path,
        seed=args.seed,
    )

    out_dir = Path(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    json_path = out_dir / "edge_budget.json"
    md_path = out_dir / "edge_budget.md"
    save_results(str(json_path), report)
    md_path.write_text(render_markdown_report(report), encoding="utf-8")

    print(render_markdown_report(report))
    print(f"Saved JSON report to {json_path}")
    print(f"Saved Markdown report to {md_path}")
    return report


if __name__ == "__main__":
    main()
