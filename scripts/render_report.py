#!/usr/bin/env python3
"""Render markdown benchmark tables from bench/results/results.json (zero hand-typed numbers)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def format_markdown_report(results: dict[str, Any]) -> str:
    hw = results["hardware"]
    rt = results["runtime"]
    srv_bf = results["servers"]["bf16"]
    srv_awq = results["servers"]["awq4"]
    bf_rows = results["sweeps"]["bf16"]
    awq_rows = results["sweeps"]["awq4"]
    ov_rows = results["overload_experiments"]
    be = results["breakeven_analysis"]

    lines: list[str] = []
    lines.append(
        f"**Execution:** Real cloud GPU (`{hw['hf_flavor']}`, **{hw['gpu_name']}**, "
        f"{int(hw['vram_total_mb']):,} MB VRAM, driver `{hw['driver_version']}`, "
        f"vLLM `{rt.get('vllm_version', 'unknown')}`, `${hw['gpu_hourly_usd']:.2f}/hr`). "
        f"Recorded `{results['generated_at_utc']}`."
    )
    lines.append("")
    lines.append("### Model Footprint & PagedAttention KV-Cache Headroom")
    lines.append("")
    lines.append(
        "| Config | Model | Precision / Kernel | Startup (s) | Model Weights (GiB) | "
        "Available KV Cache (GiB) | Max KV Tokens | Idle Loaded VRAM (MB) |"
    )
    lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for key, s in [("bf16", srv_bf), ("awq4", srv_awq)]:
        kernel = s.get("detected_kernel") or s.get("quantization")
        lines.append(
            f"| `{key}` | `{s['model']}` | `{s['dtype']}` / `{kernel}` | {s.get('startup_s', 0):.1f} | "
            f"{s.get('model_weights_gib', 0):.2f} | {s.get('kv_cache_gib', 0):.2f} | "
            f"{int(s.get('kv_cache_tokens', 0)):,} | {s.get('idle_loaded_vram_mb', 0):.0f} |"
        )
    lines.append("")
    lines.append("### Concurrency Sweep (`c = 1, 4, 8, 16, 32` — Real vLLM SSE Streaming)")
    lines.append("")
    lines.append(
        "| Config | c | Reqs OK | Output tok/s | Total tok/s | TTFT p50 / p95 (ms) | "
        "TPOT p50 / p95 (ms) | E2E p50 / p95 (ms) | Peak VRAM (MB) | Peak KV % | $/1M Out (100% util) |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    merged = sorted(bf_rows + awq_rows, key=lambda r: (r["concurrency"], r["config_id"]))
    for r in merged:
        tel = r.get("telemetry", {})
        lines.append(
            f"| `{r['config_id']}` | {r['concurrency']} | {r['requests_ok']}/{r['requests_total']} | "
            f"**{r['output_tok_per_s']:.1f}** | {r['total_tok_per_s']:.1f} | "
            f"{r['ttft_p50_ms']:.1f} / {r['ttft_p95_ms']:.1f} | "
            f"{r['tpot_p50_ms']:.2f} / {r['tpot_p95_ms']:.2f} | "
            f"{r['e2e_p50_ms']:.1f} / {r['e2e_p95_ms']:.1f} | "
            f"{tel.get('peak_vram_mb', 0):.0f} | {tel.get('peak_kv_cache_pct', 0):.1f}% | "
            f"${r['cost_per_1m_output_tokens_usd_100pct_util']:.4f} |"
        )
    lines.append("")
    lines.append("### Deliberately Injected Overload (`c = 64` Saturation Burst)")
    lines.append("")
    lines.append(
        "| Scenario | Server `max-num-seqs` | OK / Shed (429) / Err | Output tok/s | "
        "TTFT p50 / p95 / p99 (ms) | E2E p95 (ms) | Peak vLLM Wait Queue | Peak KV % |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for o in ov_rows:
        tel = o.get("telemetry", {})
        max_seqs = 64 if "maxseqs64" in o["scenario"] else 16
        lines.append(
            f"| `{o['scenario']}` | {max_seqs} | "
            f"{o['requests_ok']} / {o['requests_shed']} / {o['requests_error']} | "
            f"{o['output_tok_per_s']:.1f} | "
            f"{o['ttft_p50_ms']:.1f} / **{o['ttft_p95_ms']:.1f}** / {o['ttft_p99_ms']:.1f} | "
            f"{o['e2e_p95_ms']:.1f} | {tel.get('peak_waiting_reqs', 0)} | "
            f"{tel.get('peak_kv_cache_pct', 0):.1f}% |"
        )
    lines.append("")
    lines.append(
        f"### Self-Hosted vLLM vs. Hosted API Break-Even (`${be['gpu_hourly_usd']:.2f}/hr` GPU, "
        f"Peak BF16 `{be['peak_bf16_output_tok_s']:.1f}` tok/s vs. Peak AWQ4 `{be['peak_awq4_output_tok_s']:.1f}` tok/s)"
    )
    lines.append("")
    lines.append(
        "| Sustained GPU Util | BF16 Eff. tok/s | AWQ4 Eff. tok/s | BF16 $/1M Out | AWQ4 $/1M Out | "
        "HF Router 7B ($/1M Out) | Bedrock Llama 8B ($/1M Out) | Bedrock Claude 3 Haiku ($/1M Out) |"
    )
    lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in be["rows"]:
        lines.append(
            f"| {row['utilization_pct']}% | {row['bf16_effective_out_tok_s']:.1f} | "
            f"{row['awq4_effective_out_tok_s']:.1f} | ${row['bf16_usd_per_1m_out']:.4f} | "
            f"**${row['awq4_usd_per_1m_out']:.4f}** | ${row['hf_router_qwen25_7b_usd_per_1m_out']:.2f} | "
            f"${row['bedrock_llama3_8b_usd_per_1m_out']:.2f} | ${row['bedrock_claude_haiku_usd_per_1m_out']:.2f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    res_path = repo_root / "bench" / "results" / "results.json"
    results = json.loads(res_path.read_text(encoding="utf-8"))
    print(format_markdown_report(results))


if __name__ == "__main__":
    main()
