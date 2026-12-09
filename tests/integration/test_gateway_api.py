from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

from vllm_bench.baseline.naive_proxy import create_naive_proxy_app
from vllm_bench.gateway import create_app
from vllm_bench.loadgen import run_concurrency_sweep
from vllm_bench.prompts import generate_prompts


def _make_slow_upstream() -> tuple[FastAPI, dict[str, int]]:
    upstream = FastAPI()
    tracker = {"active": 0, "peak_active": 0}

    @upstream.post("/v1/chat/completions")
    async def completions(request: Request) -> Any:
        _ = await request.json()
        tracker["active"] += 1
        tracker["peak_active"] = max(tracker["peak_active"], tracker["active"])

        async def _stream() -> AsyncIterator[bytes]:
            try:
                await asyncio.sleep(0.05)
                for idx in range(4):
                    frame = {"choices": [{"index": 0, "delta": {"content": f"w{idx} "}}]}
                    yield f"data: {json.dumps(frame)}\n\n".encode()
                    await asyncio.sleep(0.005)
                usage = {"choices": [], "usage": {"prompt_tokens": 20, "completion_tokens": 4}}
                yield f"data: {json.dumps(usage)}\n\n".encode()
                yield b"data: [DONE]\n\n"
            finally:
                tracker["active"] -= 1

        return StreamingResponse(_stream(), media_type="text/event-stream")

    return upstream, tracker


async def test_gateway_bounds_upstream_concurrency_vs_naive_baseline() -> None:
    prompts = generate_prompts(count=12)

    # 1. Production gateway: max_inflight=2, max_queue=2 -> max 4 in-system, rest shed 429
    up_gw, tracker_gw = _make_slow_upstream()
    gw_app = create_app(
        upstream_url="http://upstream",
        max_inflight=2,
        max_queue=2,
        queue_timeout_s=5.0,
        upstream_transport=httpx.ASGITransport(app=up_gw),
    )
    gw_summary, _ = await run_concurrency_sweep(
        base_url="http://gateway",
        model="Qwen/Qwen2.5-7B-Instruct-AWQ",
        prompts=prompts,
        concurrency=12,
        total_requests=12,
        max_tokens=4,
        config_id="awq4",
        scenario="bounded_gateway",
        transport=httpx.ASGITransport(app=gw_app),
    )

    assert tracker_gw["peak_active"] <= 2
    assert gw_summary.requests_ok >= 4
    assert gw_summary.requests_shed >= 1
    assert gw_summary.requests_ok + gw_summary.requests_shed == 12

    # 2. Naive baseline: forwards all 12 concurrently with zero shedding
    up_base, tracker_base = _make_slow_upstream()
    base_app = create_naive_proxy_app(
        upstream_url="http://upstream",
        upstream_transport=httpx.ASGITransport(app=up_base),
    )
    base_summary, _ = await run_concurrency_sweep(
        base_url="http://baseline",
        model="Qwen/Qwen2.5-7B-Instruct-AWQ",
        prompts=prompts,
        concurrency=12,
        total_requests=12,
        max_tokens=4,
        config_id="awq4",
        scenario="naive_baseline",
        transport=httpx.ASGITransport(app=base_app),
    )

    assert tracker_base["peak_active"] > 2
    assert base_summary.requests_shed == 0
    assert base_summary.requests_ok == 12


async def test_gateway_explorer_and_metrics_endpoints(tmp_path: Path) -> None:
    results_file = tmp_path / "results.json"
    traces_file = tmp_path / "traces.jsonl"
    results_file.write_text(json.dumps({"execution_mode": "real_cloud_gpu_vllm", "sweeps": {}}), encoding="utf-8")
    traces_file.write_text(
        json.dumps({"config_id": "awq4", "scenario": "sweep", "concurrency": 8, "ttft_ms": 42.0}) + "\n"
        + json.dumps({"config_id": "bf16", "scenario": "sweep", "concurrency": 8, "ttft_ms": 95.0}) + "\n",
        encoding="utf-8",
    )

    app = create_app(results_path=results_file, traces_path=traces_file, ui_dir=tmp_path / "no_ui")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        r_health = await client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["mode"] == "bounded_admission_gateway"

        r_metrics = await client.get("/metrics")
        assert r_metrics.status_code == 200
        assert "vllm_gateway_inflight_requests" in r_metrics.text

        r_results = await client.get("/api/results")
        assert r_results.status_code == 200
        assert r_results.json()["execution_mode"] == "real_cloud_gpu_vllm"

        r_traces = await client.get("/api/traces", params={"config_id": "awq4", "concurrency": 8})
        assert r_traces.status_code == 200
        data = r_traces.json()
        assert data["count"] == 1
        assert data["traces"][0]["ttft_ms"] == 42.0

        r_be = await client.get(
            "/api/breakeven",
            params={"gpu_hourly_usd": 0.80, "peak_bf16_tps": 400.0, "peak_awq4_tps": 800.0, "hosted_usd_per_1m_out": 0.20},
        )
        assert r_be.status_code == 200
        be = r_be.json()
        assert be["monthly_gpu_cost_usd"] == 584.0
        assert len(be["rows"]) == 5
        assert be["awq4_breakeven_utilization_pct"] < be["bf16_breakeven_utilization_pct"]


async def test_checked_in_real_gpu_artifacts_served_cleanly() -> None:
    app = create_app()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        r_res = await client.get("/api/results")
        assert r_res.status_code == 200
        res = r_res.json()
        assert res["execution_mode"] == "real_cloud_gpu_vllm"
        assert [row["concurrency"] for row in res["sweeps"]["bf16"]] == [1, 4, 8, 16, 32]
        assert [row["concurrency"] for row in res["sweeps"]["awq4"]] == [1, 4, 8, 16, 32]
        assert res["breakeven_analysis"]["peak_awq4_output_tok_s"] > res["breakeven_analysis"]["peak_bf16_output_tok_s"]

        ov = {x["scenario"]: x for x in res["overload_experiments"]}
        assert ov["overload_bounded_admission_c64"]["ttft_p95_ms"] < ov["overload_unbounded_queue_c64"]["ttft_p95_ms"]
        assert ov["overload_bounded_admission_c64"]["requests_shed"] > 0

        r_tr = await client.get("/api/traces", params={"limit": 500})
        assert r_tr.status_code == 200
        assert r_tr.json()["count"] >= 400

        r_ui = await client.get("/")
        assert r_ui.status_code == 200
        assert "Self-Hosted vLLM Inference Benchmark" in r_ui.text
