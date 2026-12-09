# API Specification

Base URL (local gateway): `http://127.0.0.1:8080`
Naive baseline proxy: `http://127.0.0.1:8081`

All JSON error responses use the envelope:
```json
{
  "error": {
    "type": "rate_limit_shed | queue_timeout | upstream_error",
    "message": "human-readable detail"
  }
}
```

---

## 1. `GET /health`

Returns gateway mode, upstream vLLM URL, and live admission controller counters.

**Response `200 OK`:**
```json
{
  "status": "ok",
  "mode": "bounded_admission_gateway",
  "upstream_url": "http://127.0.0.1:8000",
  "admission": {
    "max_inflight": 16,
    "max_queue": 8,
    "inflight": 0,
    "queued": 0,
    "admitted_total": 120,
    "shed_total": 40,
    "queue_timeout_total": 0,
    "completed_total": 120
  }
}
```

---

## 2. `POST /v1/chat/completions`

OpenAI-compatible chat completions proxy guarded by bounded admission control (`max_inflight`, `max_queue`, `queue_timeout_s`). Supports both SSE streaming (`"stream": true`) and non-streaming JSON responses.

**Request Body:** Standard OpenAI `/v1/chat/completions` payload:
```json
{
  "model": "Qwen/Qwen2.5-7B-Instruct-AWQ",
  "messages": [
    {"role": "system", "content": "You are a senior systems engineer."},
    {"role": "user", "content": "Explain PagedAttention KV block allocation."}
  ],
  "max_tokens": 160,
  "temperature": 0.2,
  "stream": true,
  "stream_options": {"include_usage": true}
}
```

**Responses:**
- `200 OK` (`text/event-stream` when `stream=true`, `application/json` otherwise). Includes response header `X-Queue-Wait-Ms: <float>`.
- `429 Too Many Requests` (header `Retry-After: 1`): Returned immediately before streaming when `inflight + queued >= max_inflight + max_queue`.
- `503 Service Unavailable` (header `Retry-After: 1`): Returned when a queued request exceeds `queue_timeout_s`.
- `502 Bad Gateway`: Upstream transport error (non-streaming).

---

## 3. `GET /metrics`

Exposes Prometheus text exposition format (`text/plain; charset=utf-8`):
- `vllm_gateway_inflight_requests` (gauge)
- `vllm_gateway_queued_requests` (gauge)
- `vllm_gateway_admitted_total` (counter)
- `vllm_gateway_shed_total` (counter)
- `vllm_gateway_queue_timeout_total` (counter)
- `vllm_gateway_completed_total` (counter)
- `vllm_gateway_upstream_errors_total` (counter)

---

## 4. `GET /api/results`

Returns the checked-in real cloud GPU benchmark summary (`bench/results/results.json`), including hardware specs, vLLM version, server VRAM/KV cache metadata, concurrency sweep metrics (`bf16` and `awq4`), `c = 64` overload experiments, and utilization break-even rows.

- `200 OK`: JSON object (`schema_version: "1.0"`, `execution_mode: "real_cloud_gpu_vllm"`).
- `404 Not Found`: If results file is absent.

---

## 5. `GET /api/traces`

Returns request-level SSE traces from `bench/results/traces.jsonl`.

**Query Parameters:**
| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `config_id` | string | `null` | Filter by `bf16`, `awq4`, or `awq4_maxseqs16` |
| `scenario` | string | `null` | Filter by `sweep`, `overload_burst_c64_maxseqs64`, `overload_unbounded_queue_c64`, or `overload_bounded_admission_c64` |
| `concurrency` | int (`>= 1`) | `null` | Filter by concurrency level (`1, 4, 8, 16, 32, 64`) |
| `limit` | int (`1..1000`) | `100` | Maximum traces returned |

**Response `200 OK`:**
```json
{
  "count": 2,
  "traces": [
    {
      "config_id": "awq4",
      "scenario": "sweep",
      "concurrency": 16,
      "request_idx": 0,
      "prompt_id": "p001",
      "status_code": 200,
      "ok": true,
      "shed": false,
      "error": null,
      "prompt_tokens": 89,
      "completion_tokens": 160,
      "ttft_ms": 92.4,
      "tpot_ms": 22.1,
      "e2e_ms": 3606.3,
      "itl_p50_ms": 21.8,
      "itl_p95_ms": 28.4
    }
  ]
}
```

---

## 6. `GET /api/breakeven`

Computes self-hosted `$/1M output tokens` and minimum break-even GPU utilization (`%`) for custom hardware pricing and throughput inputs.

**Query Parameters:**
| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `gpu_hourly_usd` | float (`> 0, <= 100`) | `0.80` | Hourly cloud GPU price |
| `peak_bf16_tps` | float (`> 0`) | `350.0` | Peak BF16 output tok/s |
| `peak_awq4_tps` | float (`> 0`) | `550.0` | Peak AWQ 4-bit output tok/s |
| `hosted_usd_per_1m_out` | float (`> 0`) | `0.20` | Hosted API output token price ($/1M) |

**Response `200 OK`:** JSON containing `monthly_gpu_cost_usd`, `bf16_breakeven_utilization_pct`, `awq4_breakeven_utilization_pct`, `gpu_profiles`, `hosted_references`, and `rows` (10%, 30%, 60%, 90%, 100% utilization).

---

## 7. `GET /`

Serves the static Benchmark Explorer UI (`ui/index.html`, `ui/styles.css`, `ui/app.js`, `ui/data/`). Works both via FastAPI and as a standalone static site.
