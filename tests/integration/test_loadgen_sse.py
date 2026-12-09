from __future__ import annotations

import asyncio
import json
import socket
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from vllm_bench.loadgen import run_concurrency_sweep
from vllm_bench.prompts import generate_prompts


def build_mock_vllm_server(
    prefill_delay_s: float = 0.015,
    token_delay_s: float = 0.004,
    tokens_per_req: int = 10,
    fail_with_429_above: int | None = None,
) -> FastAPI:
    app = FastAPI()
    state = {"active": 0, "peak_active": 0}

    @app.post("/v1/chat/completions")
    async def completions(request: Request) -> Any:
        body = await request.json()
        state["active"] += 1
        state["peak_active"] = max(state["peak_active"], state["active"])
        if fail_with_429_above is not None and state["active"] > fail_with_429_above:
            state["active"] -= 1
            return JSONResponse(status_code=429, content={"error": "overloaded"})

        max_tokens = min(int(body.get("max_tokens", tokens_per_req)), tokens_per_req)

        async def _stream() -> AsyncIterator[bytes]:
            try:
                await asyncio.sleep(prefill_delay_s)
                for idx in range(max_tokens):
                    chunk = {
                        "id": "chatcmpl-mock",
                        "object": "chat.completion.chunk",
                        "choices": [{"index": 0, "delta": {"content": f"tok{idx} "}, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n".encode()
                    if idx < max_tokens - 1:
                        await asyncio.sleep(token_delay_s)
                usage_chunk = {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion.chunk",
                    "choices": [],
                    "usage": {"prompt_tokens": 42, "completion_tokens": max_tokens, "total_tokens": 42 + max_tokens},
                }
                yield f"data: {json.dumps(usage_chunk)}\n\n".encode()
                yield b"data: [DONE]\n\n"
            finally:
                state["active"] -= 1

        return StreamingResponse(_stream(), media_type="text/event-stream")

    app.state.mock_stats = state
    return app


@asynccontextmanager
async def run_local_uvicorn(app: FastAPI) -> AsyncIterator[str]:
    """Start a real TCP uvicorn server on an ephemeral port to verify incremental SSE streaming."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen(128)
    port = sock.getsockname()[1]

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    task = asyncio.create_task(server.serve(sockets=[sock]))
    while not server.started:
        await asyncio.sleep(0.01)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        await task
        sock.close()


async def test_loadgen_streaming_sweep_records_ttft_tpot_and_usage() -> None:
    mock_app = build_mock_vllm_server(prefill_delay_s=0.02, token_delay_s=0.005, tokens_per_req=10)
    prompts = generate_prompts(count=8)

    async with run_local_uvicorn(mock_app) as base_url:
        summary, traces = await run_concurrency_sweep(
            base_url=base_url,
            model="Qwen/Qwen2.5-7B-Instruct-AWQ",
            prompts=prompts,
            concurrency=4,
            total_requests=8,
            max_tokens=10,
            config_id="awq4",
            scenario="sweep",
            gpu_hourly_usd=0.80,
        )

    assert summary.requests_total == 8
    assert summary.requests_ok == 8
    assert summary.requests_shed == 0
    assert summary.requests_error == 0
    assert summary.prompt_tokens_total == 8 * 42
    assert summary.completion_tokens_total == 8 * 10
    assert summary.output_tok_per_s > 0.0
    assert summary.ttft_p50_ms >= 15.0
    assert summary.tpot_p50_ms >= 3.0
    assert summary.e2e_p50_ms > summary.ttft_p50_ms + 20.0
    assert all(t.ok and t.completion_tokens == 10 for t in traces)


async def test_loadgen_tracks_429_shed_requests() -> None:
    mock_app = build_mock_vllm_server(prefill_delay_s=0.04, token_delay_s=0.005, tokens_per_req=6, fail_with_429_above=2)
    transport = httpx.ASGITransport(app=mock_app)
    prompts = generate_prompts(count=8)

    summary, traces = await run_concurrency_sweep(
        base_url="http://mock-vllm",
        model="Qwen/Qwen2.5-7B-Instruct-AWQ",
        prompts=prompts,
        concurrency=8,
        total_requests=8,
        max_tokens=6,
        config_id="awq4",
        scenario="overload",
        transport=transport,
    )

    assert summary.requests_total == 8
    assert summary.requests_ok >= 2
    assert summary.requests_shed >= 1
    assert summary.requests_ok + summary.requests_shed == 8
    assert any(t.shed and t.status_code == 429 for t in traces)
