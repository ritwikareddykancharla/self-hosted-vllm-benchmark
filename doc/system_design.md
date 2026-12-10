# System Design: Self-Hosted vLLM Inference Stack & Quantization Benchmark

## 1. Purpose and Scope

This repository implements a self-hosted open-model inference stack built on **vLLM**, paired with:

1. An asynchronous OpenAI-compatible SSE load generator (`src/vllm_bench/loadgen.py`) that measures TTFT, TPOT/ITL, end-to-end latency, aggregate output token throughput, and per-request traces.
2. A bounded admission-control FastAPI streaming gateway (`src/vllm_bench/gateway.py` + `src/vllm_bench/admission.py`) compared against a naive unbounded pass-through proxy (`src/vllm_bench/baseline/naive_proxy.py`).
3. A cloud GPU benchmark runner (`scripts/run_vllm_gpu_bench.py`) executed on Hugging Face Jobs (`vllm/vllm-openai:latest`, `vllm 0.35.0`) comparing **unquantized BF16** (`Qwen/Qwen2.5-7B-Instruct`) against **quantized AWQ 4-bit** (`Qwen/Qwen2.5-7B-Instruct-AWQ`, vLLM AWQ kernel) across concurrency `c ∈ {1, 4, 8, 16, 32}` plus a deliberate `c = 64` saturation burst.
4. A unit-economics and break-even engine (`src/vllm_bench/cost.py`) converting measured GPU throughput and hourly hardware cost into exact `$/1M` token curves across sustained GPU utilization against hosted API pricing.

> **Evaluation Scope Note:** This benchmark evaluates serving systems performance (VRAM partitioning, KV-cache capacity ceiling, TTFT/TPOT/E2E latency, throughput, overload shedding, and GPU unit economics). **Model quality / perplexity / task accuracy was NOT evaluated** on `Qwen2.5-7B-Instruct-AWQ` in this run.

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
        G-->>C: HTTP 429 + Retry-After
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

## 3. Core Components & Serving Physics

### 3.1 vLLM Memory Partitioning & Roofline Math (NVIDIA A10G, 23,028 MB VRAM)

On the benchmarked NVIDIA A10G (`23,028 MiB = 22.49 GiB` usable VRAM, `600 GB/s` GDDR6 bandwidth) running with `--gpu-memory-utilization 0.90`, vLLM's total GPU memory budget is:

$$0.90 \times 23{,}028\text{ MiB} = 20{,}725\text{ MiB} = \mathbf{20.24\text{ GiB}}$$

Idle `nvidia-smi` VRAM (`19,774 MB` BF16 / `19,814 MB` AWQ4) reflects **static model weights + pre-allocated PagedAttention KV-cache pool + ~1.3 GiB CUDA context, activations, and CUDA graphs**:

- **Config A — Unquantized BF16 (`Qwen/Qwen2.5-7B-Instruct`):**
  - **Weights:** `14.28 GiB` (`7.62B` params × 2 bytes)
  - **Available PagedAttention KV Cache:** `4.69 GiB` (`82,944` tokens -> `⌊82,944 / 2,048⌋ = 40` full-2k-context concurrent sequences; note that `--max-num-seqs 64` would oversubscribe KV memory at full context).
  - **Overhead (CUDA runtime + activations + CUDA graphs):** `20.24 - (14.28 + 4.69) ≈ 1.27 GiB`.
  - **Decode Roofline (`c = 1`):** Subtracting the indexed FP16 input embedding table (`152,064 × 3,584 × 2 B ≈ 1.09 GB`, looked up by token ID rather than streamed across all rows) leaves `~14.24 GB` of streamed weights over `600 GB/s` (theoretical `~42.1 tok/s`; measured `30.5 tok/s` = `~72%` effective GDDR6 bandwidth efficiency).
- **Config B — Quantized AWQ 4-bit (`Qwen/Qwen2.5-7B-Instruct-AWQ`):**
  - **Weights:** `5.28 GiB` (`-9.00 GiB`, `-63.0%` vs. BF16). *(Kernel logging note: `run_vllm_gpu_bench.py:301-304` checks `awq_marlin` before `awq` and captured `detected_kernel: "awq"` via substring fallback, so `awq_marlin` did not appear in the captured log.)*
  - **Available PagedAttention KV Cache:** `13.61 GiB` (`250,880` tokens -> `⌊250,880 / 2,048⌋ = 122` full-2k-context concurrent sequences — **`3.02×`** BF16 capacity).
  - **Overhead:** `20.24 - (5.28 + 13.61) ≈ 1.35 GiB`.
  - **Decode Roofline (`c = 1`):** Subtracting the `~1.09 GB` indexed embedding table from `5.67 GB` total leaves `~4.58 GB` of streamed weights (`14.24 / 4.58 = 3.11×` streamed-byte reduction), predicting `~131 tok/s` theoretical (`~72%` effective BW efficiency at measured `93.6 tok/s`, directly matching BF16's `~72%` efficiency and explaining why the `3.07×` decode speedup exceeds the `2.70×` total-weight ratio).

#### Qwen2.5-7B GQA KV-Cache Bytes per Token
Qwen2.5-7B uses Grouped-Query Attention (28 layers, 4 KV heads, 128 head dim, FP16/BF16 KV):

$$\text{Theoretical KV bytes/token} = 2\text{ (K,V)} \times 28 \times 4 \times 128 \times 2\text{ B} = 57{,}344\text{ B} = \mathbf{56.0\text{ KiB/tok}}$$

vLLM's logged allocator ratios (`4.69 GiB / 82,944 tok = 59.3 KiB/tok` [`60.7 kB/tok`] for BF16; `13.61 GiB / 250,880 tok = 56.9 KiB/tok` [`58.2 kB/tok`] for AWQ4) include `~0.20–0.26 GiB` of block-size alignment and allocator rounding overhead.

### 3.2 Continuous Batching, Prefill/Decode Physics, & Observed Trace Artifacts

1. **Prefill is compute-bound and quantization-invariant:** Inspecting `bench/results/traces.jsonl`, both BF16 and AWQ 4-bit process a `~126`-token prompt in `~27 ms` (`~4.6k prompt tok/s`).
2. **Scheduler step-boundary cohort splitting (`c = 16`):** At `c = 16`, AWQ4 `TTFT p50` (`455.4 ms`) appears higher than BF16 (`389.0 ms`). Per-request traces show this is a cohort-split artifact across vLLM scheduler steps (BF16 split `1 / 9 / 6` across steps at `~121 / 389 / 590 ms` so the median landed in step 2; AWQ4 split `1 / 5 / 10` at `~124 / 266 / 541 ms` so the median landed in step 3), not an AWQ prefill regression (`TTFT p95` was faster on AWQ4: `544.2` vs `590.5 ms`).
3. **Prefill-decode interference:** In `traces.jsonl`, the lone early request admitted in step 1 experiences mean TPOT inflation (`11.7 ms` -> `14.2 ms`) while subsequent cohorts prefill on the same GPU. Note that summary `tpot_p95_ms` reports the p95 of per-request mean TPOT (individual `itl_p95_ms` is stored per trace in `traces.jsonl`, not aggregated globally).
4. **Transient waiting at `c = 32` (`peak_waiting_reqs = 5` BF16 / `7` AWQ4):** Even with `--max-num-seqs 64`, simultaneous arrival of 32 prompts momentarily queues requests across prefill token-budget / scheduler step boundaries. Because telemetry polled every `500 ms` (`6` samples during the `3.06 s` AWQ4 `c = 32` wave), true instantaneous peak wait could be higher; production instrumentation should scrape vLLM's `time_in_queue_seconds` histogram and log `max_num_batched_tokens`.

### 3.3 Two-Knob Overload Control & Bounded Admission (`src/vllm_bench/admission.py`)

Serving systems have **two distinct saturation knobs**:

1. **vLLM `--max-num-seqs` (the TPOT / decode-latency knob):** In `overload_burst_c64_maxseqs64`, allowing all 64 concurrent sequences served `64/64` requests (`0` shed) at `1,890.5` output tok/s and `TTFT p95 = 1,945.9 ms`, **but inflated TPOT p50 `2.27×`** (`11.75` -> `26.72 ms`, dropping per-user reading speed from `85` to `37 tok/s`).
2. **Admission Controller (`max_inflight`, `max_queue`, `queue_timeout_s` — the TTFT / queue-depth knob):** When `--max-num-seqs 16` is fixed to preserve `< 15 ms` TPOT, an unbounded proxy lets `48` excess requests pile into vLLM's `waiting` queue (`TTFT p95 = 7,469.1 ms`, `E2E p95 = 9,333.8 ms`).

`AdmissionController` sits ahead of vLLM in `src/vllm_bench/gateway.py`:
- Rejects arrivals immediately (`< 1 ms`) with `HTTP 429` + `Retry-After` once `in_system >= max_inflight + max_queue`, **before** opening an SSE stream.
- Fails queued requests with `HTTP 503` if waiting exceeds `queue_timeout_s`.
- Releases slots deterministically in `finally` on completion or client disconnect, and attaches `X-Queue-Wait-Ms` to admitted responses.
- **Production `Retry-After` sizing:** Because a `160`-token wave at `c = 16` takes `~2.35 s`, production deployments should configure `retry_after_s >= 3` (not the default `1 s`) so retrying clients do not immediately hit `429` again.

#### Measurement Integrity Note for `overload_bounded_admission_c64`
In the recorded HF Jobs script (`scripts/run_vllm_gpu_bench.py:546-585`):
- The bounded admission cap (`max_inflight=16, admission_limit=24`) ran **in-process inside the load generator** (recording 40 synthetic `429` dicts with `e2e_ms = 0.5`) rather than traversing the FastAPI gateway HTTP socket (the real FastAPI gateway is verified offline in `tests/integration/test_gateway_api.py`).
- `t_start` was captured inside `stream_one_request()` **after** `async with exec_sem:`. Therefore, `482.6 ms` (`15.5×` below `7,469.1 ms`) measures **in-vLLM service TTFT p95** (`peak_waiting_reqs = 0`). The 8 queued Wave-2 requests (idx `16–23`) waited `~2,350 ms` behind Wave 1 (`wall_s = 4.349 s ≈ 2.354 s + 1.976 s`), yielding a **reconstructed client-observed TTFT p95 of `~2.6 s` (`~2.9×` improvement)** and `E2E p95 ≈ 4.3 s`, while `40/64` (`62.5%`) excess requests were shed. Setting `max_queue = 0` would bound even client-observed TTFT to Wave 1 (`≤ 483 ms`). Note that `max-num-seqs = 64` beats the `16+8` gate on client TTFT (`1.95 s` vs `~2.6 s`) and throughput (`1,890.5` vs `882.9` tok/s); the gate wins on TPOT (`11.75` vs `26.72 ms`) and client E2E (`~4.3` vs `5.37 s`) under an assumed `< 15 ms` TPOT SLO.

### 3.4 Telemetry & Observability

- **During GPU runs (`scripts/run_vllm_gpu_bench.py`):** A `500 ms` background thread polls `nvidia-smi` (VRAM MB, GPU compute %, memory util %, power W, temp °C) and scrapes vLLM's `/metrics` endpoint (`vllm:kv_cache_usage_perc` / `vllm:gpu_cache_usage_perc`, `num_requests_running`, `num_requests_waiting`, `num_preemptions_total`).
- **In the Gateway (`GET /metrics`):** Exposes Prometheus text gauges/counters for inflight, queued, admitted, shed (`429`), queue-timeout (`503`), completed, and upstream errors.

### 3.5 Unit Economics & Utilization Break-Even (`src/vllm_bench/cost.py`)

Self-hosted GPU cost is fixed per hour (`H`, e.g., `$1.00/hr` for `a10g-small`, multiplied by replica count `R` for HA), whereas hosted APIs charge per token. At sustained utilization fraction `u ∈ (0, 1]` and SLO-qualified steady-state throughput `T_peak` (output tok/s or blended total tok/s):

$$\text{Cost per 1M tokens} = \frac{H \cdot R}{3600} \times \frac{1{,}000{,}000}{T_{\text{peak}} \cdot u}$$

The exact break-even utilization `u*` against hosted token price `P_hosted` ($/1M tokens) is:

$$u^* = \frac{H \cdot R \cdot 1{,}000{,}000}{3600 \cdot T_{\text{peak}} \cdot P_{\text{hosted}}}$$

- **Output-only vs. blended pricing:** Output-only (`T_peak = 1,675.3` out tok/s -> `$0.1658/1M out`, `u* = 82.9%` vs `$0.20`, `75.4%` vs `$0.22`) is conservative because hosted APIs also charge for input tokens. Amortizing over blended total tokens (`2,996.8` total tok/s -> `$0.0927/1M total` at this `126:160` prompt:output mix) lowers single-GPU AWQ4 break-even to **`46.3%`** vs. `$0.20/1M` and **`42.1%`** vs. `$0.22/1M`.
- **Production TCO factors:** Adding an N+1 HA replica on an `N = 1` service (`R = (N+1)/N = 2×`, shrinking as fleet size `N` grows) doubles `u*` (`165.8%` output-only vs `$0.20`; `84.3%` blended vs `$0.22`). Diurnal traffic patterns rarely sustain `> 60%` average utilization, and cold-start scaling takes `64.0 s` (warm disk cache) to `90.1–186.1 s` (cold Hub download). Conversely, Spot/Reserved GPU pricing (`$0.55–$0.70/hr`) lowers `u*` proportionally.

## 4. Failure Modes and Mitigations

| Failure Mode | Trigger | Naive Baseline Behavior | Bounded Gateway / System Mitigation |
| --- | --- | --- | --- |
| Saturation burst (`c = 64` vs `max-num-seqs = 16`) | Traffic spike exceeding decode slots | All 64 forwarded; 48 sit in vLLM waiting queue; TTFT p95 hits `7,469.1 ms` | Admits 24 (`16` inflight + `8` queue), sheds 40 (`62.5%`) with `HTTP 429`; vLLM wait queue stays `0`, in-vLLM TTFT p95 = `482.6 ms` (`~2.6 s` client-observed incl. Wave-2 wait; `max_queue = 0` caps client TTFT at `≤ 483 ms`) |
| Decode slowdown under high concurrency | Raising `max-num-seqs` to `64` | TPOT p50 degrades `2.27×` (`11.75` -> `26.72 ms`) | Keep `max-num-seqs` aligned with per-user TPOT SLO (`16–32`) and shed excess concurrency at the gateway |
| Queue deadline breach | Upstream stalls or long generations hold slots | Clients hang until read timeout | Queued requests fail cleanly with `HTTP 503` after `queue_timeout_s` |
| Long-context KV cache pressure *(predicted headroom)* | Full-2k-context workloads at `c > 40` on 24 GB GPU | BF16 caps at `40` full-2k-ctx sequences (`4.69 GiB` KV); oversubscribing triggers preemption/recomputation | AWQ 4-bit frees `9.00 GiB` for `13.61 GiB` KV (`122` full-2k-ctx sequences, `3.02×` headroom). *(Not directly triggered in this short-prompt run; `peak_kv ≤ 12.4%`, `preemptions = 0`.)* |
| Prefix caching masking prefill cost | Identical benchmark prompts | Artificial sub-10 ms TTFT hides true prefill compute | `--no-enable-prefix-caching` + 64 unique seeded prompts force real prefill (`~4.6k prompt tok/s`) on every request |

## 5. Reproducibility & Pinning

- `bench/dataset/prompts.jsonl` is generated deterministically with seed `20261209` via `uv run python scripts/gen_dataset.py` (64 systems-engineering prompts across 16 technical domains with unique case IDs). Both BF16 and AWQ 4-bit sweeps replay the exact same prompt list and `max_tokens = 160`.
- **Container pinning caveat:** The recorded HF Jobs run used `vllm/vllm-openai:latest` (which printed `vllm 0.35.0`). Production and future reproducible runs should pin an immutable image digest (`vllm/vllm-openai@sha256:...`), log `max_num_batched_tokens`, and add open-loop Poisson arrival sweeps (`≥ 60 s`) with variable output lengths and paired AWQ quality evals.
