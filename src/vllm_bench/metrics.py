"""Streaming inference metrics, percentile calculation, and vLLM Prometheus parsing."""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any


def percentile(values: list[float], p: float) -> float:
    """Linearly interpolated percentile (matches NumPy default method='linear')."""
    if not values:
        return 0.0
    if not 0.0 <= p <= 100.0:
        raise ValueError(f"Percentile must be in [0, 100], got {p}")
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    k = (len(ordered) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(ordered[int(k)])
    return float(ordered[f] * (c - k) + ordered[c] * (k - f))


@dataclass(slots=True)
class RequestTrace:
    config_id: str
    scenario: str
    concurrency: int
    request_idx: int
    prompt_id: str
    status_code: int
    ok: bool
    shed: bool
    error: str | None
    prompt_tokens: int
    completion_tokens: int
    ttft_ms: float
    tpot_ms: float
    e2e_ms: float
    itl_p50_ms: float
    itl_p95_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SweepSummary:
    config_id: str
    scenario: str
    concurrency: int
    requests_total: int
    requests_ok: int
    requests_shed: int
    requests_error: int
    wall_s: float
    req_per_s: float
    prompt_tokens_total: int
    completion_tokens_total: int
    output_tok_per_s: float
    total_tok_per_s: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    ttft_p99_ms: float
    tpot_p50_ms: float
    tpot_p95_ms: float
    e2e_p50_ms: float
    e2e_p95_ms: float
    e2e_p99_ms: float
    cost_per_1m_output_tokens_usd_100pct_util: float
    cost_per_1m_total_tokens_usd_100pct_util: float
    telemetry: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def summarize_traces(
    traces: list[RequestTrace],
    wall_s: float,
    gpu_hourly_usd: float,
    config_id: str,
    scenario: str,
    concurrency: int,
    telemetry: dict[str, Any] | None = None,
) -> SweepSummary:
    ok_traces = [t for t in traces if t.ok]
    shed_traces = [t for t in traces if t.shed]
    err_traces = [t for t in traces if not t.ok and not t.shed]

    ttfts = [t.ttft_ms for t in ok_traces]
    tpots = [t.tpot_ms for t in ok_traces if t.tpot_ms > 0.0]
    e2es = [t.e2e_ms for t in ok_traces]

    prompt_total = sum(t.prompt_tokens for t in ok_traces)
    comp_total = sum(t.completion_tokens for t in ok_traces)

    out_tps = comp_total / wall_s if wall_s > 0 else 0.0
    tot_tps = (prompt_total + comp_total) / wall_s if wall_s > 0 else 0.0
    req_s = len(ok_traces) / wall_s if wall_s > 0 else 0.0

    cost_out = (gpu_hourly_usd / 3600.0) * (1_000_000.0 / out_tps) if out_tps > 0 else 0.0
    cost_tot = (gpu_hourly_usd / 3600.0) * (1_000_000.0 / tot_tps) if tot_tps > 0 else 0.0

    return SweepSummary(
        config_id=config_id,
        scenario=scenario,
        concurrency=concurrency,
        requests_total=len(traces),
        requests_ok=len(ok_traces),
        requests_shed=len(shed_traces),
        requests_error=len(err_traces),
        wall_s=round(wall_s, 3),
        req_per_s=round(req_s, 3),
        prompt_tokens_total=prompt_total,
        completion_tokens_total=comp_total,
        output_tok_per_s=round(out_tps, 2),
        total_tok_per_s=round(tot_tps, 2),
        ttft_p50_ms=round(percentile(ttfts, 50), 1),
        ttft_p95_ms=round(percentile(ttfts, 95), 1),
        ttft_p99_ms=round(percentile(ttfts, 99), 1),
        tpot_p50_ms=round(percentile(tpots, 50), 2),
        tpot_p95_ms=round(percentile(tpots, 95), 2),
        e2e_p50_ms=round(percentile(e2es, 50), 1),
        e2e_p95_ms=round(percentile(e2es, 95), 1),
        e2e_p99_ms=round(percentile(e2es, 99), 1),
        cost_per_1m_output_tokens_usd_100pct_util=round(cost_out, 4),
        cost_per_1m_total_tokens_usd_100pct_util=round(cost_tot, 4),
        telemetry=telemetry or {},
    )


_PROM_LINE_RE = re.compile(r"^([a-zA-Z0-9_:]+)(?:\{[^}]*\})?\s+([0-9eE.+\-]+)$")


def parse_vllm_prometheus_metrics(text: str) -> dict[str, float]:
    """Parse key vLLM engine gauges/counters across v0 and v1 Prometheus names."""
    parsed: dict[str, float] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _PROM_LINE_RE.match(line)
        if not match:
            continue
        name, val_str = match.group(1), match.group(2)
        try:
            val = float(val_str)
        except ValueError:
            continue
        if "kv_cache_usage_perc" in name or "gpu_cache_usage_perc" in name:
            parsed["kv_cache_usage_pct"] = round(val * 100.0, 2)
        elif name.endswith("num_requests_running"):
            parsed["num_requests_running"] = val
        elif name.endswith("num_requests_waiting"):
            parsed["num_requests_waiting"] = val
        elif "num_preemptions" in name:
            parsed["num_preemptions_total"] = val
    return parsed
