from __future__ import annotations

import pytest

from vllm_bench.metrics import (
    RequestTrace,
    parse_vllm_prometheus_metrics,
    percentile,
    summarize_traces,
)


def test_percentile_empty_and_single() -> None:
    assert percentile([], 50) == 0.0
    assert percentile([42.5], 95) == 42.5


def test_percentile_linear_interpolation() -> None:
    vals = [10.0, 20.0, 30.0, 40.0]
    assert percentile(vals, 0) == 10.0
    assert percentile(vals, 50) == 25.0
    assert percentile(vals, 100) == 40.0
    assert pytest.approx(percentile(vals, 95), rel=1e-6) == 38.5


def test_percentile_invalid_bounds() -> None:
    with pytest.raises(ValueError):
        percentile([1.0, 2.0], -1.0)
    with pytest.raises(ValueError):
        percentile([1.0, 2.0], 101.0)


def test_summarize_traces_counts_and_cost() -> None:
    traces = [
        RequestTrace("awq4", "sweep", 4, 0, "p001", 200, True, False, None, 100, 200, 40.0, 10.0, 2030.0, 10.0, 12.0),
        RequestTrace("awq4", "sweep", 4, 1, "p002", 200, True, False, None, 100, 200, 60.0, 12.0, 2448.0, 12.0, 14.0),
        RequestTrace("awq4", "sweep", 4, 2, "p003", 429, False, True, "shed", 0, 0, 0.0, 0.0, 1.0, 0.0, 0.0),
        RequestTrace("awq4", "sweep", 4, 3, "p004", 500, False, False, "err", 0, 0, 0.0, 0.0, 5.0, 0.0, 0.0),
    ]
    summary = summarize_traces(
        traces=traces,
        wall_s=2.0,
        gpu_hourly_usd=0.80,
        config_id="awq4",
        scenario="sweep",
        concurrency=4,
        telemetry={"peak_vram_mb": 18200.0},
    )
    assert summary.requests_total == 4
    assert summary.requests_ok == 2
    assert summary.requests_shed == 1
    assert summary.requests_error == 1
    assert summary.completion_tokens_total == 400
    assert summary.output_tok_per_s == 200.0
    assert summary.total_tok_per_s == 300.0
    assert summary.ttft_p50_ms == 50.0
    # ($0.80 / 3600) * (1_000_000 / 200) = 1.1111
    assert pytest.approx(summary.cost_per_1m_output_tokens_usd_100pct_util, abs=1e-4) == 1.1111
    assert summary.telemetry["peak_vram_mb"] == 18200.0


def test_parse_vllm_prometheus_metrics_v0_and_v1() -> None:
    sample_v1 = """
# HELP vllm:kv_cache_usage_perc KV-cache usage.
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{engine="0",model_name="Qwen/Qwen2.5-7B-Instruct-AWQ"} 0.245
vllm:num_requests_running{engine="0"} 16.0
vllm:num_requests_waiting{engine="0"} 48.0
vllm:num_preemptions_total{engine="0"} 2.0
"""
    parsed = parse_vllm_prometheus_metrics(sample_v1)
    assert parsed["kv_cache_usage_pct"] == 24.5
    assert parsed["num_requests_running"] == 16.0
    assert parsed["num_requests_waiting"] == 48.0
    assert parsed["num_preemptions_total"] == 2.0

    sample_v0 = 'vllm:gpu_cache_usage_perc{model_name="Qwen"} 0.512\n'
    assert parse_vllm_prometheus_metrics(sample_v0)["kv_cache_usage_pct"] == 51.2
