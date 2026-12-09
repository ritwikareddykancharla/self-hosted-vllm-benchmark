"""Naive unbounded OpenAI streaming pass-through proxy (baseline).

This baseline intentionally omits concurrency limits, queue bounds, and 429 load
shedding. Under saturation bursts (e.g. c=64 against a GPU configured with
`--max-num-seqs 16`), every request is forwarded straight into vLLM's internal
waiting queue, demonstrating unbounded TTFT tail inflation.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse


def create_naive_proxy_app(
    upstream_url: str = "http://127.0.0.1:8000",
    upstream_transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    app = FastAPI(title="Naive Unbounded vLLM Proxy (Baseline)", version="0.1.0")
    stats = {"forwarded_total": 0, "errors_total": 0}

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "mode": "naive_baseline", "upstream": upstream_url, **stats}

    @app.post("/v1/chat/completions")
    async def proxy_chat_completions(request: Request) -> Any:
        body = await request.json()
        stats["forwarded_total"] += 1
        target = f"{upstream_url.rstrip('/')}/v1/chat/completions"

        client_kwargs: dict[str, Any] = {"timeout": httpx.Timeout(120.0, connect=10.0)}
        if upstream_transport is not None:
            client_kwargs["transport"] = upstream_transport

        if body.get("stream", False):

            async def _stream() -> AsyncIterator[bytes]:
                async with httpx.AsyncClient(**client_kwargs) as client:
                    async with client.stream("POST", target, json=body) as resp:
                        async for chunk in resp.aiter_bytes():
                            yield chunk

            return StreamingResponse(_stream(), media_type="text/event-stream")

        try:
            async with httpx.AsyncClient(**client_kwargs) as client:
                resp = await client.post(target, json=body)
            return JSONResponse(status_code=resp.status_code, content=resp.json())
        except Exception as exc:
            stats["errors_total"] += 1
            return JSONResponse(status_code=502, content={"error": str(exc)})

    return app
