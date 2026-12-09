"""Async OpenAI-compatible SSE streaming load generator and concurrency sweep harness."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import httpx

from vllm_bench.config import DEFAULT_GPU_HOURLY_USD
from vllm_bench.metrics import RequestTrace, SweepSummary, percentile, summarize_traces
from vllm_bench.prompts import SYSTEM_PROMPT, BenchmarkPrompt


async def stream_chat_completion(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    prompt_item: BenchmarkPrompt,
    max_tokens: int,
    config_id: str,
    scenario: str,
    concurrency: int,
    request_idx: int,
    timeout_s: float = 120.0,
) -> RequestTrace:
    """Send one streaming `/v1/chat/completions` request and record TTFT, TPOT, ITL, and E2E."""
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt_item.prompt},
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
    shed = False

    try:
        async with client.stream(
            "POST",
            url,
            json=payload,
            timeout=httpx.Timeout(timeout_s, connect=10.0),
        ) as resp:
            status_code = resp.status_code
            if status_code == 429:
                shed = True
                body = (await resp.aread()).decode("utf-8", errors="replace")[:200]
                error = f"HTTP 429: {body}"
            elif status_code != 200:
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

    return RequestTrace(
        config_id=config_id,
        scenario=scenario,
        concurrency=concurrency,
        request_idx=request_idx,
        prompt_id=prompt_item.prompt_id,
        status_code=status_code,
        ok=error is None and status_code == 200 and completion_tokens > 0,
        shed=shed,
        error=error,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        ttft_ms=round(ttft_ms, 2),
        tpot_ms=round(tpot_ms, 2),
        e2e_ms=round(e2e_ms, 2),
        itl_p50_ms=round(percentile(chunk_gaps_ms, 50), 2) if chunk_gaps_ms else round(tpot_ms, 2),
        itl_p95_ms=round(percentile(chunk_gaps_ms, 95), 2) if chunk_gaps_ms else round(tpot_ms, 2),
    )


async def run_concurrency_sweep(
    base_url: str,
    model: str,
    prompts: list[BenchmarkPrompt],
    concurrency: int,
    total_requests: int,
    max_tokens: int = 160,
    config_id: str = "custom",
    scenario: str = "sweep",
    gpu_hourly_usd: float = DEFAULT_GPU_HOURLY_USD,
    transport: httpx.AsyncBaseTransport | None = None,
    telemetry: dict[str, Any] | None = None,
) -> tuple[SweepSummary, list[RequestTrace]]:
    """Run `total_requests` streaming chat completions at bounded client concurrency."""
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    if total_requests < 1:
        raise ValueError("total_requests must be >= 1")
    if not prompts:
        raise ValueError("prompts must not be empty")

    sem = asyncio.Semaphore(concurrency)
    limits = httpx.Limits(max_connections=max(concurrency + 16, 128), max_keepalive_connections=64)
    client_kwargs: dict[str, Any] = {"limits": limits}
    if transport is not None:
        client_kwargs = {"transport": transport}

    t0 = time.perf_counter()
    async with httpx.AsyncClient(**client_kwargs) as client:

        async def _worker(idx: int) -> RequestTrace:
            async with sem:
                return await stream_chat_completion(
                    client=client,
                    base_url=base_url,
                    model=model,
                    prompt_item=prompts[idx % len(prompts)],
                    max_tokens=max_tokens,
                    config_id=config_id,
                    scenario=scenario,
                    concurrency=concurrency,
                    request_idx=idx,
                )

        traces = list(await asyncio.gather(*(_worker(i) for i in range(total_requests))))

    wall_s = time.perf_counter() - t0
    summary = summarize_traces(
        traces=traces,
        wall_s=wall_s,
        gpu_hourly_usd=gpu_hourly_usd,
        config_id=config_id,
        scenario=scenario,
        concurrency=concurrency,
        telemetry=telemetry,
    )
    return summary, traces
