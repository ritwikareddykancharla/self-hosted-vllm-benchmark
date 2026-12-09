"""Production FastAPI inference gateway (bounded admission control) + benchmark explorer."""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from vllm_bench.admission import AdmissionController, AdmissionRejectedError, QueueTimeoutError
from vllm_bench.config import GPU_PROFILES, HOSTED_API_REFERENCES
from vllm_bench.cost import breakeven_utilization_pct, compute_breakeven_table, monthly_gpu_cost_usd


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def create_app(
    upstream_url: str | None = None,
    max_inflight: int | None = None,
    max_queue: int | None = None,
    queue_timeout_s: float | None = None,
    results_path: Path | None = None,
    traces_path: Path | None = None,
    ui_dir: Path | None = None,
    upstream_transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    repo_root = _default_repo_root()
    resolved_upstream = upstream_url or os.environ.get("VLLM_UPSTREAM_URL", "http://127.0.0.1:8000")
    resolved_results = results_path or Path(
        os.environ.get("BENCH_RESULTS_PATH", str(repo_root / "bench" / "results" / "results.json"))
    )
    resolved_traces = traces_path or Path(
        os.environ.get("BENCH_TRACES_PATH", str(repo_root / "bench" / "results" / "traces.jsonl"))
    )
    resolved_ui = ui_dir or (repo_root / "ui")

    controller = AdmissionController(
        max_inflight=max_inflight if max_inflight is not None else int(os.environ.get("MAX_INFLIGHT", "16")),
        max_queue=max_queue if max_queue is not None else int(os.environ.get("MAX_QUEUE", "8")),
        queue_timeout_s=(
            queue_timeout_s
            if queue_timeout_s is not None
            else float(os.environ.get("QUEUE_TIMEOUT_S", "10.0"))
        ),
    )

    app = FastAPI(
        title="Self-Hosted vLLM Inference Gateway & Benchmark Explorer",
        version="0.1.0",
        description="Bounded admission streaming gateway for vLLM plus real cloud GPU benchmark explorer.",
    )
    app.state.admission = controller
    app.state.upstream_errors = 0

    @app.get("/health")
    async def health() -> dict[str, Any]:
        snap = controller.snapshot()
        return {
            "status": "ok",
            "mode": "bounded_admission_gateway",
            "upstream_url": resolved_upstream,
            "admission": {
                "max_inflight": snap.max_inflight,
                "max_queue": snap.max_queue,
                "inflight": snap.inflight,
                "queued": snap.queued,
                "admitted_total": snap.admitted_total,
                "shed_total": snap.shed_total,
                "queue_timeout_total": snap.queue_timeout_total,
                "completed_total": snap.completed_total,
            },
        }

    @app.get("/metrics", response_class=PlainTextResponse)
    async def prometheus_metrics() -> str:
        snap = controller.snapshot()
        lines = [
            "# HELP vllm_gateway_inflight_requests Current in-flight upstream vLLM requests",
            "# TYPE vllm_gateway_inflight_requests gauge",
            f"vllm_gateway_inflight_requests {snap.inflight}",
            "# HELP vllm_gateway_queued_requests Current requests waiting for an upstream slot",
            "# TYPE vllm_gateway_queued_requests gauge",
            f"vllm_gateway_queued_requests {snap.queued}",
            "# HELP vllm_gateway_admitted_total Total admitted chat completion requests",
            "# TYPE vllm_gateway_admitted_total counter",
            f"vllm_gateway_admitted_total {snap.admitted_total}",
            "# HELP vllm_gateway_shed_total Total requests shed with HTTP 429 due to bounded queue",
            "# TYPE vllm_gateway_shed_total counter",
            f"vllm_gateway_shed_total {snap.shed_total}",
            "# HELP vllm_gateway_queue_timeout_total Total requests timed out in admission queue (503)",
            "# TYPE vllm_gateway_queue_timeout_total counter",
            f"vllm_gateway_queue_timeout_total {snap.queue_timeout_total}",
            "# HELP vllm_gateway_completed_total Total completed upstream requests",
            "# TYPE vllm_gateway_completed_total counter",
            f"vllm_gateway_completed_total {snap.completed_total}",
            "# HELP vllm_gateway_upstream_errors_total Total upstream transport errors",
            "# TYPE vllm_gateway_upstream_errors_total counter",
            f"vllm_gateway_upstream_errors_total {app.state.upstream_errors}",
        ]
        return "\n".join(lines) + "\n"

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Any:
        body = await request.json()
        target = f"{resolved_upstream.rstrip('/')}/v1/chat/completions"
        is_stream = bool(body.get("stream", False))

        client_kwargs: dict[str, Any] = {"timeout": httpx.Timeout(120.0, connect=10.0)}
        if upstream_transport is not None:
            client_kwargs["transport"] = upstream_transport

        if is_stream:
            # Acquire admission slot BEFORE returning StreamingResponse so 429/503 is returned immediately.
            ctx = controller.acquire()
            try:
                queue_wait_ms = await ctx.__aenter__()
            except AdmissionRejectedError as exc:
                return JSONResponse(
                    status_code=429,
                    headers={"Retry-After": str(exc.retry_after_s)},
                    content={"error": {"type": "rate_limit_shed", "message": exc.reason}},
                )
            except QueueTimeoutError as exc:
                return JSONResponse(
                    status_code=503,
                    headers={"Retry-After": "1"},
                    content={"error": {"type": "queue_timeout", "message": str(exc)}},
                )

            async def _sse_body() -> AsyncIterator[bytes]:
                try:
                    async with httpx.AsyncClient(**client_kwargs) as client:
                        async with client.stream("POST", target, json=body) as resp:
                            async for chunk in resp.aiter_bytes():
                                yield chunk
                except Exception as exc:
                    app.state.upstream_errors += 1
                    err_frame = json.dumps({"error": str(exc)}).encode("utf-8")
                    yield b"data: " + err_frame + b"\n\n"
                finally:
                    await ctx.__aexit__(None, None, None)

            return StreamingResponse(
                _sse_body(),
                media_type="text/event-stream",
                headers={"X-Queue-Wait-Ms": f"{queue_wait_ms:.2f}"},
            )

        try:
            async with controller.acquire() as queue_wait_ms:
                async with httpx.AsyncClient(**client_kwargs) as client:
                    resp = await client.post(target, json=body)
                return JSONResponse(
                    status_code=resp.status_code,
                    headers={"X-Queue-Wait-Ms": f"{queue_wait_ms:.2f}"},
                    content=resp.json(),
                )
        except AdmissionRejectedError as exc:
            return JSONResponse(
                status_code=429,
                headers={"Retry-After": str(exc.retry_after_s)},
                content={"error": {"type": "rate_limit_shed", "message": exc.reason}},
            )
        except QueueTimeoutError as exc:
            return JSONResponse(
                status_code=503,
                headers={"Retry-After": "1"},
                content={"error": {"type": "queue_timeout", "message": str(exc)}},
            )
        except Exception as exc:
            app.state.upstream_errors += 1
            return JSONResponse(status_code=502, content={"error": {"type": "upstream_error", "message": str(exc)}})

    @app.get("/api/results")
    async def get_results() -> dict[str, Any]:
        if not resolved_results.exists():
            raise HTTPException(status_code=404, detail=f"Benchmark results not found at {resolved_results}")
        return json.loads(resolved_results.read_text(encoding="utf-8"))

    @app.get("/api/traces")
    async def get_traces(
        config_id: str | None = Query(default=None),
        scenario: str | None = Query(default=None),
        concurrency: int | None = Query(default=None, ge=1),
        limit: int = Query(default=100, ge=1, le=1000),
    ) -> dict[str, Any]:
        if not resolved_traces.exists():
            raise HTTPException(status_code=404, detail=f"Trace file not found at {resolved_traces}")
        rows: list[dict[str, Any]] = []
        with resolved_traces.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if config_id and row.get("config_id") != config_id:
                    continue
                if scenario and row.get("scenario") != scenario:
                    continue
                if concurrency is not None and row.get("concurrency") != concurrency:
                    continue
                rows.append(row)
                if len(rows) >= limit:
                    break
        return {"count": len(rows), "traces": rows}

    @app.get("/api/breakeven")
    async def get_breakeven(
        gpu_hourly_usd: float = Query(default=0.80, gt=0.0, le=100.0),
        peak_bf16_tps: float = Query(default=350.0, gt=0.0),
        peak_awq4_tps: float = Query(default=550.0, gt=0.0),
        hosted_usd_per_1m_out: float = Query(default=0.20, gt=0.0),
    ) -> dict[str, Any]:
        rows = compute_breakeven_table(
            peak_bf16_tps=peak_bf16_tps,
            peak_awq4_tps=peak_awq4_tps,
            gpu_hourly_usd=gpu_hourly_usd,
            hf_router_usd_per_1m_out=hosted_usd_per_1m_out,
        )
        return {
            "gpu_hourly_usd": gpu_hourly_usd,
            "monthly_gpu_cost_usd": monthly_gpu_cost_usd(gpu_hourly_usd),
            "peak_bf16_tps": peak_bf16_tps,
            "peak_awq4_tps": peak_awq4_tps,
            "hosted_usd_per_1m_out": hosted_usd_per_1m_out,
            "bf16_breakeven_utilization_pct": breakeven_utilization_pct(
                gpu_hourly_usd, peak_bf16_tps, hosted_usd_per_1m_out
            ),
            "awq4_breakeven_utilization_pct": breakeven_utilization_pct(
                gpu_hourly_usd, peak_awq4_tps, hosted_usd_per_1m_out
            ),
            "gpu_profiles": {k: vars(v) if hasattr(v, "__dict__") else {
                "flavor": v.flavor,
                "gpu_name": v.gpu_name,
                "vram_gb": v.vram_gb,
                "bandwidth_gb_s": v.bandwidth_gb_s,
                "hourly_usd": v.hourly_usd,
            } for k, v in GPU_PROFILES.items()},
            "hosted_references": [
                {
                    "id": h.id,
                    "label": h.label,
                    "input_usd_per_1m": h.input_usd_per_1m,
                    "output_usd_per_1m": h.output_usd_per_1m,
                    "notes": h.notes,
                }
                for h in HOSTED_API_REFERENCES
            ],
            "rows": [r.to_dict() for r in rows],
        }

    if resolved_ui.exists() and resolved_ui.is_dir():
        app.mount("/", StaticFiles(directory=str(resolved_ui), html=True), name="ui")

    return app
