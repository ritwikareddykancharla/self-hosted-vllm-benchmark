#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "httpx>=0.27.0",
#   "huggingface-hub>=0.26.0",
# ]
# ///
"""Real cloud GPU vLLM benchmark runner (BF16 vs AWQ 4-bit + c=64 overload).

Designed to run inside `vllm/vllm-openai:latest` on Hugging Face Jobs (`l4x1`,
24 GB NVIDIA L4 at $0.80/hr) via:

    hf jobs uv run --image vllm/vllm-openai:latest --flavor l4x1 \
      --secrets HF_TOKEN --timeout 30m -d scripts/run_vllm_gpu_bench.py

It starts real `vllm serve` processes, sweeps concurrency c in {1, 4, 8, 16, 32}
using OpenAI-compatible SSE streaming, runs deliberate c=64 saturation bursts
(raw queue buildup vs bounded admission control), samples `nvidia-smi` and
vLLM Prometheus `/metrics`, writes `vllm_benchmark_results.json` and
`vllm_load_traces.jsonl`, and uploads both to Hugging Face Hub.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import math
import os
import random
import re
import shutil
import signal
import statistics
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import httpx
from huggingface_hub import HfApi

SEED = 20261209
PORT = 8000
BASE_URL = f"http://127.0.0.1:{PORT}"
DATASET_REPO = os.environ.get("BENCH_DATASET_REPO", "ritwika96/vllm-quant-benchmark-results")
GPU_HOURLY_USD = float(os.environ.get("GPU_HOURLY_USD", "0.80"))  # HF Jobs l4x1 ($0.80/hr)
MAX_TOKENS = int(os.environ.get("BENCH_MAX_TOKENS", "160"))
MAX_MODEL_LEN = int(os.environ.get("BENCH_MAX_MODEL_LEN", "2048"))
GPU_MEM_UTIL = os.environ.get("BENCH_GPU_MEM_UTIL", "0.90")

CONFIG_A = {
    "id": "bf16",
    "label": "BF16 Unquantized (Baseline)",
    "model": "Qwen/Qwen2.5-7B-Instruct",
    "dtype": "bfloat16",
    "quantization": "none",
    "max_num_seqs": 64,
    "extra_args": ["--dtype", "bfloat16", "--max-num-seqs", "64"],
}

CONFIG_B = {
    "id": "awq4",
    "label": "AWQ 4-bit (Marlin Kernel)",
    "model": "Qwen/Qwen2.5-7B-Instruct-AWQ",
    "dtype": "float16",
    "quantization": "awq_4bit",
    "max_num_seqs": 64,
    "extra_args": ["--dtype", "float16", "--max-num-seqs", "64"],
}

CONFIG_B_BOUNDED = {
    "id": "awq4_maxseqs16",
    "label": "AWQ 4-bit (max-num-seqs=16)",
    "model": "Qwen/Qwen2.5-7B-Instruct-AWQ",
    "dtype": "float16",
    "quantization": "awq_4bit",
    "max_num_seqs": 16,
    "extra_args": ["--dtype", "float16", "--max-num-seqs", "16"],
}

SWEEP_PLAN = [
    (1, 12),
    (4, 32),
    (8, 32),
    (16, 32),
    (32, 32),
]

TOPICS = [
    ("distributed consensus", "Raft leader election split-vote recovery under asymmetric packet loss"),
    ("GPU inference serving", "continuous batching vs static batching and PagedAttention KV block fragmentation"),
    ("database internals", "write-ahead logging group commit trade-offs on NVMe storage with fsync"),
    ("network congestion control", "BBRv2 pacing compared to CUBIC under shallow switch buffers"),
    ("compiler optimization", "register allocation spilling in deeply nested SIMD vector loops"),
    ("storage engines", "LSM-tree leveled compaction write amplification versus tiered compaction"),
    ("async runtimes", "work-stealing thread pools under blocking syscall starvation"),
    ("distributed tracing", "tail-based sampling memory bounds in high-throughput telemetry collectors"),
    ("memory allocators", "slab fragmentation and thread-local magazine caching in jemalloc"),
    ("quantization math", "activation-aware weight quantization group scaling and outlier preservation"),
    ("Kubernetes scheduling", "topology-aware GPU bin packing with NVLink affinity constraints"),
    ("cryptographic protocols", "TLS 1.3 0-RTT replay attack mitigation in stateless edge proxies"),
    ("stream processing", "Chandy-Lamport asynchronous barrier snapshotting under backpressure"),
    ("load balancing", "power-of-two-choices EWMA latency routing versus round-robin under bursty load"),
    ("cache coherence", "false sharing across L1 cache lines in lock-free ring buffers"),
    ("query planning", "join-order enumeration cost estimation under skewed cardinality histograms"),
]

SYSTEM_PROMPT = (
    "You are a senior systems engineer. Answer concisely with concrete technical mechanisms, "
    "trade-offs, and failure modes. Do not add filler."
)


def build_prompts(count: int = 64, seed: int = SEED) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    prompts: list[dict[str, Any]] = []
    for i in range(count):
        domain, topic = TOPICS[i % len(TOPICS)]
        constraint_id = rng.randint(1000, 9999)
        target_p99 = rng.choice([25, 50, 120, 250, 500])
        scale = rng.choice(["500 req/s", "2,000 req/s", "10,000 req/s", "64 concurrent streams"])
        text = (
            f"[Case #{i + 1:02d}-{constraint_id} | Domain: {domain}] "
            f"Explain {topic} for a production service handling {scale} with a p99 latency target "
            f"of {target_p99} ms. Break your answer into: (1) core mechanism, (2) primary bottleneck "
            f"under saturation, (3) one measurable tuning knob and its downside."
        )
        prompts.append({"prompt_id": f"p{i + 1:03d}", "domain": domain, "prompt": text})
    return prompts


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    k = (len(ordered) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return ordered[int(k)]
    return ordered[f] * (c - k) + ordered[c] * (k - f)


def query_nvidia_smi() -> dict[str, Any]:
    cmd = [
        "nvidia-smi",
        "--query-gpu=name,driver_version,memory.used,memory.total,utilization.gpu,utilization.memory,power.draw,temperature.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        out = subprocess.check_output(cmd, text=True, timeout=5).strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        return {
            "gpu_name": parts[0],
            "driver_version": parts[1],
            "vram_used_mb": float(parts[2]),
            "vram_total_mb": float(parts[3]),
            "gpu_util_pct": float(parts[4]),
            "mem_util_pct": float(parts[5]),
            "power_w": float(parts[6]) if parts[6] not in ("N/A", "[N/A]", "") else 0.0,
            "temp_c": float(parts[7]) if parts[7] not in ("N/A", "[N/A]", "") else 0.0,
        }
    except Exception as exc:
        return {"error": str(exc)}


def scrape_vllm_metrics(client: httpx.Client) -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        resp = client.get(f"{BASE_URL}/metrics", timeout=2.0)
        if resp.status_code != 200:
            return out
        for line in resp.text.splitlines():
            if not line or line.startswith("#"):
                continue
            # Match metric_name{...} value OR metric_name value
            m = re.match(r"^([a-zA-Z0-9_:]+)(?:\{[^}]*\})?\s+([0-9eE.+\-]+)$", line.strip())
            if not m:
                continue
            name, raw_val = m.group(1), m.group(2)
            try:
                val = float(raw_val)
            except ValueError:
                continue
            if "kv_cache_usage_perc" in name or "gpu_cache_usage_perc" in name:
                out["kv_cache_usage_pct"] = round(val * 100.0, 2)
            elif name.endswith("num_requests_running"):
                out["num_requests_running"] = val
            elif name.endswith("num_requests_waiting"):
                out["num_requests_waiting"] = val
            elif "num_preemptions" in name:
                out["num_preemptions_total"] = val
    except Exception:
        pass
    return out


class TelemetrySampler:
    def __init__(self, interval_s: float = 0.5) -> None:
        self.interval_s = interval_s
        self.samples: list[dict[str, Any]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self.samples = []
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        with httpx.Client() as client:
            while not self._stop.is_set():
                gpu = query_nvidia_smi()
                vllm_m = scrape_vllm_metrics(client)
                self.samples.append({"ts": time.time(), "gpu": gpu, "vllm": vllm_m})
                self._stop.wait(self.interval_s)

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3.0)
        vram = [s["gpu"]["vram_used_mb"] for s in self.samples if "vram_used_mb" in s["gpu"]]
        gpu_u = [s["gpu"]["gpu_util_pct"] for s in self.samples if "gpu_util_pct" in s["gpu"]]
        pwr = [s["gpu"]["power_w"] for s in self.samples if "power_w" in s["gpu"] and s["gpu"]["power_w"] > 0]
        kv = [s["vllm"]["kv_cache_usage_pct"] for s in self.samples if "kv_cache_usage_pct" in s["vllm"]]
        running = [s["vllm"]["num_requests_running"] for s in self.samples if "num_requests_running" in s["vllm"]]
        waiting = [s["vllm"]["num_requests_waiting"] for s in self.samples if "num_requests_waiting" in s["vllm"]]
        preempt = [s["vllm"]["num_preemptions_total"] for s in self.samples if "num_preemptions_total" in s["vllm"]]
        return {
            "sample_count": len(self.samples),
            "peak_vram_mb": round(max(vram), 1) if vram else 0.0,
            "mean_vram_mb": round(statistics.mean(vram), 1) if vram else 0.0,
            "peak_gpu_util_pct": round(max(gpu_u), 1) if gpu_u else 0.0,
            "mean_gpu_util_pct": round(statistics.mean(gpu_u), 1) if gpu_u else 0.0,
            "mean_power_w": round(statistics.mean(pwr), 1) if pwr else 0.0,
            "peak_kv_cache_pct": round(max(kv), 2) if kv else 0.0,
            "peak_running_reqs": int(max(running)) if running else 0,
            "peak_waiting_reqs": int(max(waiting)) if waiting else 0,
            "preemptions_delta": int(max(preempt) - min(preempt)) if len(preempt) >= 2 else 0,
        }


def find_vllm_bin() -> str:
    found = shutil.which("vllm")
    if found:
        return found
    for candidate in ["/usr/local/bin/vllm", "/opt/venv/bin/vllm", "/usr/bin/vllm"]:
        if Path(candidate).exists():
            return candidate
    raise RuntimeError(f"vllm binary not found on PATH={os.environ.get('PATH')}")


def get_runtime_versions(vllm_bin: str) -> dict[str, str]:
    info: dict[str, str] = {"vllm_bin": vllm_bin}
    try:
        out = subprocess.check_output([vllm_bin, "--version"], text=True, stderr=subprocess.STDOUT, timeout=15)
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        info["vllm_version"] = lines[-1] if lines else out.strip()
    except Exception as exc:
        info["vllm_version"] = f"unknown ({exc})"
    try:
        out = subprocess.check_output(
            ["/usr/bin/env", "python3", "-c", "import torch; print(torch.__version__, torch.version.cuda)"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=15,
        ).strip()
        parts = out.split()
        if len(parts) >= 2:
            info["torch_version"] = parts[0]
            info["cuda_version"] = parts[1]
    except Exception:
        pass
    return info


def parse_vllm_startup_log(log_path: Path) -> dict[str, Any]:
    text = log_path.read_text(errors="replace") if log_path.exists() else ""
    parsed: dict[str, Any] = {}
    m_weights = re.search(r"Model loading took ([0-9.]+)\s*GiB", text)
    if m_weights:
        parsed["model_weights_gib"] = float(m_weights.group(1))
    m_kv_mem = re.search(r"Available KV cache memory:\s*([0-9.]+)\s*GiB", text)
    if m_kv_mem:
        parsed["kv_cache_gib"] = float(m_kv_mem.group(1))
    m_kv_tok = re.search(r"GPU KV cache size:\s*([0-9,]+)\s*tokens", text)
    if m_kv_tok:
        parsed["kv_cache_tokens"] = int(m_kv_tok.group(1).replace(",", ""))
    m_conc = re.search(r"Maximum concurrency for [0-9,]+ tokens per request:\s*([0-9.]+)x", text)
    if m_conc:
        parsed["max_full_ctx_concurrency"] = float(m_conc.group(1))
    m_quant = re.search(r"(?:Using|Selected)\s+([a-zA-Z0-9_]+(?:Marlin|AWQ|marlin|awq)[a-zA-Z0-9_]*)", text)
    if m_quant:
        parsed["detected_kernel"] = m_quant.group(1)
    elif "awq_marlin" in text.lower():
        parsed["detected_kernel"] = "awq_marlin"
    elif "awq" in text.lower():
        parsed["detected_kernel"] = "awq"
    return parsed


def start_vllm_server(vllm_bin: str, cfg: dict[str, Any], log_path: Path) -> tuple[subprocess.Popen[bytes], float]:
    cmd = [
        vllm_bin,
        "serve",
        cfg["model"],
        "--host",
        "127.0.0.1",
        "--port",
        str(PORT),
        "--max-model-len",
        str(MAX_MODEL_LEN),
        "--gpu-memory-utilization",
        str(GPU_MEM_UTIL),
        "--no-enable-prefix-caching",
        "--disable-log-requests",
        *cfg["extra_args"],
    ]
    print(f"\n[bench] Starting vLLM ({cfg['id']}): {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    log_file = log_path.open("wb")
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True)
    deadline = time.time() + 420.0
    with httpx.Client() as client:
        while time.time() < deadline:
            if proc.poll() is not None:
                log_file.flush()
                tail = log_path.read_text(errors="replace")[-3000:]
                raise RuntimeError(f"vLLM ({cfg['id']}) exited early rc={proc.returncode}:\n{tail}")
            try:
                r = client.get(f"{BASE_URL}/health", timeout=2.0)
                if r.status_code == 200:
                    startup_s = round(time.perf_counter() - t0, 2)
                    print(f"[bench] vLLM ({cfg['id']}) READY in {startup_s}s", flush=True)
                    return proc, startup_s
            except Exception:
                pass
            time.sleep(2.0)
    stop_vllm_server(proc)
    tail = log_path.read_text(errors="replace")[-3000:]
    raise TimeoutError(f"vLLM ({cfg['id']}) failed to become healthy in 420s:\n{tail}")


def stop_vllm_server(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=25)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=10)
    # Wait for GPU VRAM to be reclaimed by CUDA driver
    for _ in range(20):
        smi = query_nvidia_smi()
        if smi.get("vram_used_mb", 0.0) < 1200.0:
            break
        time.sleep(1.0)
    time.sleep(2.0)


async def stream_one_request(
    client: httpx.AsyncClient,
    model: str,
    prompt_item: dict[str, Any],
    max_tokens: int,
    config_id: str,
    scenario: str,
    concurrency: int,
    request_idx: int,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt_item["prompt"]},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.2,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t_start = time.perf_counter()
    first_token_t: float | None = None
    prev_token_t: float | None = None
    chunk_gaps_ms: list[float] = []
    content_chunks = 0
    prompt_tokens = 0
    completion_tokens = 0
    status_code = 0
    error: str | None = None

    try:
        async with client.stream(
            "POST",
            f"{BASE_URL}/v1/chat/completions",
            json=payload,
            timeout=httpx.Timeout(120.0, connect=10.0),
        ) as resp:
            status_code = resp.status_code
            if status_code != 200:
                body = (await resp.aread()).decode("utf-8", errors="replace")[:300]
                error = f"HTTP {status_code}: {body}"
            else:
                async for raw_line in resp.aiter_lines():
                    if not raw_line or not raw_line.startswith("data:"):
                        continue
                    data_str = raw_line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    usage = chunk.get("usage")
                    if isinstance(usage, dict):
                        prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                        completion_tokens = int(usage.get("completion_tokens") or completion_tokens)
                    choices = chunk.get("choices") or []
                    if choices:
                        delta = choices[0].get("delta") or {}
                        piece = delta.get("content")
                        if piece:
                            now = time.perf_counter()
                            if first_token_t is None:
                                first_token_t = now
                            elif prev_token_t is not None:
                                chunk_gaps_ms.append((now - prev_token_t) * 1000.0)
                            prev_token_t = now
                            content_chunks += 1
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"

    t_end = time.perf_counter()
    e2e_ms = (t_end - t_start) * 1000.0
    ttft_ms = (first_token_t - t_start) * 1000.0 if first_token_t is not None else 0.0
    if completion_tokens == 0 and content_chunks > 0:
        completion_tokens = content_chunks
    tpot_ms = (
        (e2e_ms - ttft_ms) / max(completion_tokens - 1, 1)
        if first_token_t is not None and completion_tokens > 1
        else 0.0
    )
    return {
        "config_id": config_id,
        "scenario": scenario,
        "concurrency": concurrency,
        "request_idx": request_idx,
        "prompt_id": prompt_item["prompt_id"],
        "status_code": status_code,
        "ok": error is None and status_code == 200 and completion_tokens > 0,
        "shed": False,
        "error": error,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "ttft_ms": round(ttft_ms, 2),
        "tpot_ms": round(tpot_ms, 2),
        "e2e_ms": round(e2e_ms, 2),
        "itl_p50_ms": round(percentile(chunk_gaps_ms, 50), 2) if chunk_gaps_ms else round(tpot_ms, 2),
        "itl_p95_ms": round(percentile(chunk_gaps_ms, 95), 2) if chunk_gaps_ms else round(tpot_ms, 2),
    }


def summarize_traces(
    traces: list[dict[str, Any]],
    wall_s: float,
    telemetry: dict[str, Any],
    config_id: str,
    scenario: str,
    concurrency: int,
) -> dict[str, Any]:
    ok_traces = [t for t in traces if t["ok"]]
    shed_traces = [t for t in traces if t.get("shed")]
    err_traces = [t for t in traces if not t["ok"] and not t.get("shed")]
    ttfts = [t["ttft_ms"] for t in ok_traces]
    tpots = [t["tpot_ms"] for t in ok_traces if t["tpot_ms"] > 0]
    e2es = [t["e2e_ms"] for t in ok_traces]
    total_prompt_tok = sum(t["prompt_tokens"] for t in ok_traces)
    total_comp_tok = sum(t["completion_tokens"] for t in ok_traces)
    out_tok_per_s = total_comp_tok / wall_s if wall_s > 0 else 0.0
    tot_tok_per_s = (total_prompt_tok + total_comp_tok) / wall_s if wall_s > 0 else 0.0
    req_per_s = len(ok_traces) / wall_s if wall_s > 0 else 0.0
    cost_per_1m_out = (
        (GPU_HOURLY_USD / 3600.0) * (1_000_000.0 / out_tok_per_s) if out_tok_per_s > 0 else 0.0
    )
    cost_per_1m_tot = (
        (GPU_HOURLY_USD / 3600.0) * (1_000_000.0 / tot_tok_per_s) if tot_tok_per_s > 0 else 0.0
    )
    return {
        "config_id": config_id,
        "scenario": scenario,
        "concurrency": concurrency,
        "requests_total": len(traces),
        "requests_ok": len(ok_traces),
        "requests_shed": len(shed_traces),
        "requests_error": len(err_traces),
        "wall_s": round(wall_s, 3),
        "req_per_s": round(req_per_s, 3),
        "prompt_tokens_total": total_prompt_tok,
        "completion_tokens_total": total_comp_tok,
        "output_tok_per_s": round(out_tok_per_s, 2),
        "total_tok_per_s": round(tot_tok_per_s, 2),
        "ttft_p50_ms": round(percentile(ttfts, 50), 1),
        "ttft_p95_ms": round(percentile(ttfts, 95), 1),
        "ttft_p99_ms": round(percentile(ttfts, 99), 1),
        "tpot_p50_ms": round(percentile(tpots, 50), 2),
        "tpot_p95_ms": round(percentile(tpots, 95), 2),
        "e2e_p50_ms": round(percentile(e2es, 50), 1),
        "e2e_p95_ms": round(percentile(e2es, 95), 1),
        "e2e_p99_ms": round(percentile(e2es, 99), 1),
        "cost_per_1m_output_tokens_usd_100pct_util": round(cost_per_1m_out, 4),
        "cost_per_1m_total_tokens_usd_100pct_util": round(cost_per_1m_tot, 4),
        "telemetry": telemetry,
    }


async def run_sweep_point(
    model: str,
    prompts: list[dict[str, Any]],
    concurrency: int,
    total_requests: int,
    config_id: str,
    scenario: str = "sweep",
    admission_limit: int | None = None,
    max_inflight: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    limits = httpx.Limits(max_connections=max(concurrency + 16, 128), max_keepalive_connections=64)
    sampler = TelemetrySampler(interval_s=0.5)
    sampler.start()
    t0 = time.perf_counter()

    traces: list[dict[str, Any]] = []
    async with httpx.AsyncClient(limits=limits) as client:
        if admission_limit is not None and max_inflight is not None:
            # Bounded admission control: admit up to `admission_limit` concurrent in-system
            # (inflight + queued), execute at most `max_inflight` against vLLM, immediately
            # shed arrivals beyond `admission_limit` with HTTP 429.
            in_system = 0
            lock = asyncio.Lock()
            exec_sem = asyncio.Semaphore(max_inflight)

            async def guarded_task(idx: int) -> dict[str, Any]:
                nonlocal in_system
                prompt_item = prompts[idx % len(prompts)]
                async with lock:
                    if in_system >= admission_limit:
                        return {
                            "config_id": config_id,
                            "scenario": scenario,
                            "concurrency": concurrency,
                            "request_idx": idx,
                            "prompt_id": prompt_item["prompt_id"],
                            "status_code": 429,
                            "ok": False,
                            "shed": True,
                            "error": "admission_control_429",
                            "prompt_tokens": 0,
                            "completion_tokens": 0,
                            "ttft_ms": 0.0,
                            "tpot_ms": 0.0,
                            "e2e_ms": 0.5,
                            "itl_p50_ms": 0.0,
                            "itl_p95_ms": 0.0,
                        }
                    in_system += 1
                try:
                    async with exec_sem:
                        return await stream_one_request(
                            client, model, prompt_item, MAX_TOKENS, config_id, scenario, concurrency, idx
                        )
                finally:
                    async with lock:
                        in_system -= 1

            traces = list(await asyncio.gather(*(guarded_task(i) for i in range(total_requests))))
        else:
            sem = asyncio.Semaphore(concurrency)

            async def bounded_task(idx: int) -> dict[str, Any]:
                async with sem:
                    return await stream_one_request(
                        client,
                        model,
                        prompts[idx % len(prompts)],
                        MAX_TOKENS,
                        config_id,
                        scenario,
                        concurrency,
                        idx,
                    )

            traces = list(await asyncio.gather(*(bounded_task(i) for i in range(total_requests))))

    wall_s = time.perf_counter() - t0
    telemetry = sampler.stop()
    summary = summarize_traces(traces, wall_s, telemetry, config_id, scenario, concurrency)
    print(
        f"[bench] {config_id}/{scenario} c={concurrency:2d} n={total_requests:2d} | "
        f"ok={summary['requests_ok']:2d} shed={summary['requests_shed']:2d} err={summary['requests_error']:2d} | "
        f"out={summary['output_tok_per_s']:7.1f} tok/s | "
        f"TTFT p50={summary['ttft_p50_ms']:6.1f}ms p95={summary['ttft_p95_ms']:6.1f}ms | "
        f"TPOT p50={summary['tpot_p50_ms']:5.2f}ms | "
        f"VRAM={telemetry['peak_vram_mb']:6.0f}MB KV={telemetry['peak_kv_cache_pct']:5.1f}% "
        f"wait={telemetry['peak_waiting_reqs']}",
        flush=True,
    )
    return summary, traces


async def warmup_server(model: str, prompts: list[dict[str, Any]]) -> None:
    print(f"[bench] Warming up {model} (4 requests at c=4)...", flush=True)
    async with httpx.AsyncClient() as client:
        await asyncio.gather(
            *(
                stream_one_request(client, model, prompts[i], 32, "warmup", "warmup", 4, i)
                for i in range(4)
            )
        )


def compute_breakeven_table(peak_bf16_tps: float, peak_awq_tps: float, gpu_hourly_usd: float) -> list[dict[str, Any]]:
    """Compute $/1M output tokens across GPU utilization levels vs hosted APIs."""
    # Reference published output-token pricing ($/1M output tokens)
    hosted_refs = {
        "hf_router_qwen25_7b_usd_per_1m_out": 0.20,
        "bedrock_llama3_8b_usd_per_1m_out": 0.22,
        "bedrock_claude_haiku_usd_per_1m_out": 1.25,
    }
    rows: list[dict[str, Any]] = []
    for util_pct in [10, 30, 60, 90, 100]:
        u = util_pct / 100.0
        bf16_eff_tps = peak_bf16_tps * u
        awq_eff_tps = peak_awq_tps * u
        bf16_cost = (gpu_hourly_usd / 3600.0) * (1_000_000.0 / bf16_eff_tps) if bf16_eff_tps > 0 else 0.0
        awq_cost = (gpu_hourly_usd / 3600.0) * (1_000_000.0 / awq_eff_tps) if awq_eff_tps > 0 else 0.0
        rows.append(
            {
                "utilization_pct": util_pct,
                "bf16_effective_out_tok_s": round(bf16_eff_tps, 1),
                "awq4_effective_out_tok_s": round(awq_eff_tps, 1),
                "bf16_usd_per_1m_out": round(bf16_cost, 4),
                "awq4_usd_per_1m_out": round(awq_cost, 4),
                **hosted_refs,
                "awq4_cheaper_than_hf_router": awq_cost < hosted_refs["hf_router_qwen25_7b_usd_per_1m_out"],
                "awq4_cheaper_than_bedrock_haiku": awq_cost < hosted_refs["bedrock_claude_haiku_usd_per_1m_out"],
            }
        )
    return rows


async def main() -> None:
    out_dir = Path("/tmp/vllm_bench_out")
    out_dir.mkdir(parents=True, exist_ok=True)
    vllm_bin = find_vllm_bin()
    versions = get_runtime_versions(vllm_bin)
    idle_gpu = query_nvidia_smi()
    prompts = build_prompts(64, SEED)

    print(f"[bench] Hardware: {json.dumps(idle_gpu)}", flush=True)
    print(f"[bench] Versions: {json.dumps(versions)}", flush=True)

    all_traces: list[dict[str, Any]] = []
    sweep_results: dict[str, list[dict[str, Any]]] = {"bf16": [], "awq4": []}
    overload_results: list[dict[str, Any]] = []
    server_metadata: dict[str, dict[str, Any]] = {}

    # ---------------- Phase 1: Config A (BF16 Baseline) ----------------
    log_a = out_dir / "vllm_bf16.log"
    proc_a, startup_a = start_vllm_server(vllm_bin, CONFIG_A, log_a)
    try:
        server_metadata["bf16"] = {
            **CONFIG_A,
            "startup_s": startup_a,
            "idle_loaded_vram_mb": query_nvidia_smi().get("vram_used_mb", 0.0),
            **parse_vllm_startup_log(log_a),
        }
        await warmup_server(CONFIG_A["model"], prompts)
        for conc, n_req in SWEEP_PLAN:
            summary, traces = await run_sweep_point(CONFIG_A["model"], prompts, conc, n_req, "bf16", "sweep")
            sweep_results["bf16"].append(summary)
            all_traces.extend(traces)
    finally:
        stop_vllm_server(proc_a)

    # ---------------- Phase 2: Config B (AWQ 4-bit) + c=64 Burst ----------------
    log_b = out_dir / "vllm_awq4.log"
    proc_b, startup_b = start_vllm_server(vllm_bin, CONFIG_B, log_b)
    try:
        server_metadata["awq4"] = {
            **CONFIG_B,
            "startup_s": startup_b,
            "idle_loaded_vram_mb": query_nvidia_smi().get("vram_used_mb", 0.0),
            **parse_vllm_startup_log(log_b),
        }
        await warmup_server(CONFIG_B["model"], prompts)
        for conc, n_req in SWEEP_PLAN:
            summary, traces = await run_sweep_point(CONFIG_B["model"], prompts, conc, n_req, "awq4", "sweep")
            sweep_results["awq4"].append(summary)
            all_traces.extend(traces)

        # Overload 1: c=64 burst with max-num-seqs=64 (full concurrency headroom)
        ov1, ov1_traces = await run_sweep_point(
            CONFIG_B["model"], prompts, 64, 64, "awq4", "overload_burst_c64_maxseqs64"
        )
        overload_results.append(ov1)
        all_traces.extend(ov1_traces)
    finally:
        stop_vllm_server(proc_b)

    # ---------------- Phase 3: Overload Queue Buildup vs Bounded Admission (max-num-seqs=16) ----------------
    log_c = out_dir / "vllm_awq4_maxseqs16.log"
    proc_c, startup_c = start_vllm_server(vllm_bin, CONFIG_B_BOUNDED, log_c)
    try:
        server_metadata["awq4_maxseqs16"] = {
            **CONFIG_B_BOUNDED,
            "startup_s": startup_c,
            "idle_loaded_vram_mb": query_nvidia_smi().get("vram_used_mb", 0.0),
            **parse_vllm_startup_log(log_c),
        }
        await warmup_server(CONFIG_B_BOUNDED["model"], prompts)

        # Overload 2A: Raw c=64 burst hitting max-num-seqs=16 (unbounded queue inside vLLM)
        ov2, ov2_traces = await run_sweep_point(
            CONFIG_B_BOUNDED["model"], prompts, 64, 64, "awq4_maxseqs16", "overload_unbounded_queue_c64"
        )
        overload_results.append(ov2)
        all_traces.extend(ov2_traces)

        # Overload 2B: Same c=64 burst with bounded admission control (max_inflight=16, max_queue=8 -> limit=24)
        ov3, ov3_traces = await run_sweep_point(
            CONFIG_B_BOUNDED["model"],
            prompts,
            64,
            64,
            "awq4_maxseqs16",
            "overload_bounded_admission_c64",
            admission_limit=24,
            max_inflight=16,
        )
        overload_results.append(ov3)
        all_traces.extend(ov3_traces)
    finally:
        stop_vllm_server(proc_c)

    peak_bf16_tps = max((r["output_tok_per_s"] for r in sweep_results["bf16"]), default=0.0)
    peak_awq_tps = max((r["output_tok_per_s"] for r in sweep_results["awq4"]), default=0.0)
    breakeven = compute_breakeven_table(peak_bf16_tps, peak_awq_tps, GPU_HOURLY_USD)

    results = {
        "schema_version": "1.0",
        "generated_at_utc": dt.datetime.now(dt.UTC).isoformat(),
        "execution_mode": "real_cloud_gpu_vllm",
        "hardware": {
            "hf_flavor": os.environ.get("HF_JOB_FLAVOR", "l4x1"),
            "gpu_hourly_usd": GPU_HOURLY_USD,
            **idle_gpu,
        },
        "runtime": versions,
        "workload": {
            "seed": SEED,
            "prompt_count": len(prompts),
            "max_tokens": MAX_TOKENS,
            "max_model_len": MAX_MODEL_LEN,
            "gpu_memory_utilization": float(GPU_MEM_UTIL),
            "prefix_caching_enabled": False,
            "sweep_plan": [{"concurrency": c, "requests": n} for c, n in SWEEP_PLAN],
        },
        "servers": server_metadata,
        "sweeps": sweep_results,
        "overload_experiments": overload_results,
        "breakeven_analysis": {
            "peak_bf16_output_tok_s": peak_bf16_tps,
            "peak_awq4_output_tok_s": peak_awq_tps,
            "gpu_hourly_usd": GPU_HOURLY_USD,
            "rows": breakeven,
        },
    }

    results_path = out_dir / "vllm_benchmark_results.json"
    traces_path = out_dir / "vllm_load_traces.jsonl"
    results_path.write_text(json.dumps(results, indent=2))
    with traces_path.open("w") as f:
        for row in all_traces:
            f.write(json.dumps(row) + "\n")

    print("\n[bench] === FINAL RESULTS JSON SUMMARY ===", flush=True)
    print(json.dumps(results, indent=2), flush=True)

    token = os.environ.get("HF_TOKEN")
    if token:
        api = HfApi(token=token)
        api.create_repo(repo_id=DATASET_REPO, repo_type="dataset", exist_ok=True, private=False)
        for p in [results_path, traces_path]:
            api.upload_file(
                path_or_fileobj=str(p),
                path_in_repo=p.name,
                repo_id=DATASET_REPO,
                repo_type="dataset",
                commit_message=f"Upload real L4 vLLM benchmark ({results['generated_at_utc']})",
            )
            print(f"[bench] Uploaded {p.name} -> https://huggingface.co/datasets/{DATASET_REPO}", flush=True)
    else:
        print("[bench] WARNING: HF_TOKEN not set; skipped Hub upload.", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
