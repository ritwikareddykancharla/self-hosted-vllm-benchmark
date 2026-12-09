"""CLI entrypoints for running the gateway, naive baseline, load sweeps, and cost tables."""

from __future__ import annotations

import argparse
import asyncio
import json

import uvicorn

from vllm_bench.baseline.naive_proxy import create_naive_proxy_app
from vllm_bench.cost import breakeven_utilization_pct, compute_breakeven_table
from vllm_bench.gateway import create_app
from vllm_bench.loadgen import run_concurrency_sweep
from vllm_bench.prompts import generate_prompts


def main() -> None:
    parser = argparse.ArgumentParser(prog="vllm-bench", description="Self-hosted vLLM benchmark & gateway CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_serve = sub.add_parser("serve", help="Run the FastAPI bounded admission gateway + dashboard UI")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8080)
    p_serve.add_argument("--mode", choices=["gateway", "baseline"], default="gateway")
    p_serve.add_argument("--upstream", default="http://127.0.0.1:8000")
    p_serve.add_argument("--max-inflight", type=int, default=16)
    p_serve.add_argument("--max-queue", type=int, default=8)

    p_sweep = sub.add_parser("sweep", help="Run an async SSE concurrency sweep against an OpenAI endpoint")
    p_sweep.add_argument("--base-url", default="http://127.0.0.1:8000")
    p_sweep.add_argument("--model", required=True)
    p_sweep.add_argument("--concurrency", type=int, default=8)
    p_sweep.add_argument("--requests", type=int, default=32)
    p_sweep.add_argument("--max-tokens", type=int, default=160)
    p_sweep.add_argument("--gpu-hourly-usd", type=float, default=0.80)

    p_cost = sub.add_parser("breakeven", help="Print self-hosted vs hosted API break-even table")
    p_cost.add_argument("--gpu-hourly-usd", type=float, default=0.80)
    p_cost.add_argument("--peak-bf16-tps", type=float, required=True)
    p_cost.add_argument("--peak-awq4-tps", type=float, required=True)
    p_cost.add_argument("--hosted-usd-per-1m-out", type=float, default=0.20)

    args = parser.parse_args()
    if args.cmd == "serve":
        if args.mode == "baseline":
            app = create_naive_proxy_app(upstream_url=args.upstream)
        else:
            app = create_app(
                upstream_url=args.upstream,
                max_inflight=args.max_inflight,
                max_queue=args.max_queue,
            )
        uvicorn.run(app, host=args.host, port=args.port)
    elif args.cmd == "sweep":
        prompts = generate_prompts(64)
        summary, _ = asyncio.run(
            run_concurrency_sweep(
                base_url=args.base_url,
                model=args.model,
                prompts=prompts,
                concurrency=args.concurrency,
                total_requests=args.requests,
                max_tokens=args.max_tokens,
                gpu_hourly_usd=args.gpu_hourly_usd,
            )
        )
        print(json.dumps(summary.to_dict(), indent=2))
    elif args.cmd == "breakeven":
        rows = compute_breakeven_table(
            peak_bf16_tps=args.peak_bf16_tps,
            peak_awq4_tps=args.peak_awq4_tps,
            gpu_hourly_usd=args.gpu_hourly_usd,
            hf_router_usd_per_1m_out=args.hosted_usd_per_1m_out,
        )
        payload = {
            "bf16_breakeven_util_pct": breakeven_utilization_pct(
                args.gpu_hourly_usd, args.peak_bf16_tps, args.hosted_usd_per_1m_out
            ),
            "awq4_breakeven_util_pct": breakeven_utilization_pct(
                args.gpu_hourly_usd, args.peak_awq4_tps, args.hosted_usd_per_1m_out
            ),
            "rows": [r.to_dict() for r in rows],
        }
        print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
