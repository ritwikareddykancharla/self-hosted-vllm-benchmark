# System Design: Self-Hosted vLLM Inference Stack & Quantization Benchmark

## 1. Purpose and Scope

This repository implements an end-to-end self-hosted open-model inference stack built on **vLLM**, paired with:

1. An asynchronous OpenAI-compatible SSE load generator (`src/vllm_bench/loadgen.py`) that measures TTFT, TPOT/ITL, end-to-end latency, aggregate output token throughput, and per-request traces.
2. A bounded admission-control FastAPI streaming gateway (`src/vllm_bench/gateway.py` + `src/vllm_bench/admission.py`) compared against a naive unbounded pass-through proxy (`src/vllm_bench/baseline/naive_proxy.py`).
3. A real cloud GPU benchmark runner (`scripts/run_vllm_gpu_bench.py`) executed on Hugging Face Jobs (`vllm/vllm-openai:latest`) comparing **unquantized BF16** (`Qwen/Qwen2.5-7B-Instruct`) against **quantized AWQ 4-bit** (`Qwen/Qwen2.5-7B-Instruct-AWQ`, Marlin kernel) across concurrency `c ∈ {1, 4, 8, 16, 32}` plus a deliberate `c = 64` saturation burst.
4. A unit-economics and break-even engine (`src/vllm_bench/cost.py`) converting measured GPU throughput and hourly hardware cost into exact `$/1M output tokens` curves across 10%–100% sustained GPU utilization against hosted API pricing.

## 2. Architecture

See [`doc/architecture.svg`](architecture.svg) (editable source: [`doc/architecture.excalidraw`](architecture.excalidraw)).

### Request Path (Normal Operation)

```mermaid
sequenceDiagram
    participant C as SSE Loadgen / Client
    participant G as FastAPI Gateway (:8080)
    participant A as AdmissionController
    participant V as vLLM OpenAI Server (:8000)

    C->>G: POST /v1/chat/completions (stream=true)
    G->>A: acquire() [max_inflight=16, max_queue=8]
    alt in_system >= 24
        A-->>G: AdmissionRejectedError
        G-->>C: HTTP 429 + Retry-After: 1
    else admitted
        A-->>G: slot acquired (queue_wait_ms)
        G->>V: POST /v1/chat/completions (SSE)
        loop decode iterations
            V-->>G: data: {"choices":[{"delta":{"content":...}}]}
            G-->>C: SSE frame forwarded immediately
        end
        V-->>G: usage chunk + data: [DONE]
        G-->>C: stream closed, slot released
    end
```

## 3. Core Components

### 3.1 vLLM Engine & Memory Partitioning (BF16 vs AWQ 4-bit)

On a 24 GB single GPU (NVIDIA A10G or L4) running with `--gpu-memory-utilization 0.90` (~21.6 GiB allocated):

- **Config A (Baseline BF16 — `Qwen/Qwen2.5-7B-Instruct`):**
  - 7.62B parameters × 2 bytes ≈ **14.2 GiB** weight footprint.
  - After CUDA runtime overhead, activations, and CUDA graphs, only ~4–5 GiB remains for PagedAttention KV cache blocks.
  - Autoregressive decode is memory-bandwidth bound: each decode step streams all ~14.2 GiB of weights from HBM/GDDR into SMs. At `c = 1`, theoretical ceiling on 600 GB/s A10G bandwidth is ~40 tok/s (and ~20 tok/s on 300 GB/s L4).
- **Config B (Quantized AWQ 4-bit — `Qwen/Qwen2.5-7B-Instruct-AWQ`):**
  - INT4 group-quantized weights (`group_size=128`) occupy ~**5.2–5.5 GiB**, executed with vLLM's fused **Marlin** kernel (`awq_marlin`).
  - Weight transfer per decode step drops ~2.6×, directly cutting low-concurrency TPOT/ITL.
  - Reclaimed ~9 GiB VRAM goes straight into PagedAttention KV blocks, increasing maximum concurrent sequence capacity by >2.5× before KV eviction/preemption occurs.

### 3.2 Bounded Admission Gateway (`src/vllm_bench/admission.py`)

vLLM's continuous batching scheduler maximizes GPU utilization up to `max-num-seqs`, but accepts an unbounded HTTP waiting queue by default. When traffic spikes far above `max-num-seqs` (for example, `c = 64` hitting `--max-num-seqs 16`), excess requests sit in vLLM's `waiting` queue for seconds, inflating TTFT p95/p99 across every late arrival and risking client-side timeouts after the GPU has already begun prefill work.

`AdmissionController` sits ahead of vLLM with three parameters:
- `max_inflight` (aligned with vLLM `--max-num-seqs`, e.g., `16`)
- `max_queue` (small burst absorber, e.g., `8`)
- `queue_timeout_s` (hard TTFT queue budget, e.g., `10.0s`)

Behavior:
- If `in_system >= max_inflight + max_queue`, reject immediately (`< 1 ms`) with `HTTP 429` and `Retry-After: 1` **before** opening an SSE stream.
- If a queued request does not obtain an execution slot within `queue_timeout_s`, fail with `HTTP 503` instead of letting stale requests waste prefill compute.
- On stream completion or client disconnect, release the slot deterministically in `finally`.

### 3.3 Telemetry & Observability

- **During GPU runs (`scripts/run_vllm_gpu_bench.py`):** A 500 ms background thread polls `nvidia-smi` (VRAM MB, GPU compute %, memory util %, power W, temp °C) and scrapes vLLM's `/metrics` endpoint (`vllm:kv_cache_usage_perc` / `vllm:gpu_cache_usage_perc`, `num_requests_running`, `num_requests_waiting`, `num_preemptions_total`).
- **In the Gateway (`GET /metrics`):** Exposes Prometheus text gauges/counters for inflight, queued, admitted, shed (429), queue-timeout (503), completed, and upstream errors.

### 3.4 Unit Economics & Utilization Break-Even (`src/vllm_bench/cost.py`)

Self-hosted GPU cost is fixed per hour (`H`, e.g., `$1.00/hr` for `a10g-small` or `$0.80/hr` for `l4x1`), whereas hosted APIs charge per token. At sustained utilization fraction `u ∈ (0, 1]` and measured peak steady-state output throughput `T_peak` (output tokens/sec):

$$\text{Cost per 1M output tokens} = \frac{H}{3600} \times \frac{1{,}000{,}000}{T_{\text{peak}} \cdot u}$$

The exact break-even utilization `u*` against a hosted output-token price `P_hosted` ($/1M output tokens) is:

$$u^* = \frac{H \cdot 1{,}000{,}000}{3600 \cdot T_{\text{peak}} \cdot P_{\text{hosted}}}$$

If `u* > 100%`, a single GPU cannot beat the hosted price even at 100% sustained saturation.

## 4. Failure Modes and Mitigations

| Failure Mode | Trigger | Naive Baseline Behavior | Bounded Gateway Behavior |
| --- | --- | --- | --- |
| Saturation burst (`c = 64` vs `max-num-seqs = 16`) | Sudden traffic spike exceeding scheduler slots | All 64 requests forwarded; 48 sit in vLLM waiting queue; TTFT p95/p99 spikes sharply | Admits 24 (`16 inflight + 8 queue`), sheds 40 immediately with HTTP 429 (`< 1 ms`); admitted TTFT p95 remains bounded |
| Queue deadline breach | Upstream stalls or long generations hold slots | Clients hang until client read timeout | Queued requests fail cleanly with HTTP 503 after `queue_timeout_s` |
| KV cache pressure under BF16 | Long contexts + high concurrency on 24 GB GPU | Tight KV headroom causes request preemption/recomputation | AWQ 4-bit frees ~9 GiB VRAM for KV blocks, eliminating preemptions at target concurrency |
| Prefix caching masking prefill cost | Identical benchmark prompts | Artificial sub-10 ms TTFT hides true prefill cost | `--no-enable-prefix-caching` + 64 unique seeded prompts force real prefill on every request |

## 5. Dataset Reproducibility

`bench/dataset/prompts.jsonl` is generated deterministically with seed `20261209` via `uv run python scripts/gen_dataset.py` (64 systems-engineering prompts across 16 technical domains with unique case IDs). Both BF16 and AWQ 4-bit sweeps replay the exact same prompt list and `max_tokens = 160`.
