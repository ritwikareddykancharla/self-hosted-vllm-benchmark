from __future__ import annotations

import pytest

from vllm_bench.cost import (
    breakeven_utilization_pct,
    compute_breakeven_table,
    monthly_gpu_cost_usd,
    usd_per_1m_tokens,
)


def test_usd_per_1m_tokens_exact() -> None:
    # At $0.80/hr and 1000 tok/s => ($0.80/3600)*1000 = $0.222222.../1M tokens
    val = usd_per_1m_tokens(0.80, 1000.0)
    assert pytest.approx(val, rel=1e-6) == 0.80 / 3.6


def test_breakeven_utilization_identity() -> None:
    hourly = 0.80
    peak_tps = 1600.0
    hosted_price = 0.20
    u_pct = breakeven_utilization_pct(hourly, peak_tps, hosted_price)
    eff_tps = peak_tps * (u_pct / 100.0)
    assert pytest.approx(usd_per_1m_tokens(hourly, eff_tps), abs=1e-3) == hosted_price


def test_compute_breakeven_table_monotonic_cost() -> None:
    rows = compute_breakeven_table(peak_bf16_tps=600.0, peak_awq4_tps=1200.0, gpu_hourly_usd=0.80)
    assert [r.utilization_pct for r in rows] == [10, 30, 60, 90, 100]
    for prev, curr in zip(rows, rows[1:], strict=False):
        assert curr.awq4_usd_per_1m_out < prev.awq4_usd_per_1m_out
        assert curr.bf16_usd_per_1m_out < prev.bf16_usd_per_1m_out
    # AWQ 2x faster -> half the cost of BF16 at every utilization level
    for row in rows:
        assert pytest.approx(row.awq4_usd_per_1m_out * 2.0, abs=1e-3) == row.bf16_usd_per_1m_out


def test_monthly_gpu_cost() -> None:
    assert monthly_gpu_cost_usd(0.80) == 584.0


def test_cost_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        usd_per_1m_tokens(-0.1, 100.0)
    with pytest.raises(ValueError):
        usd_per_1m_tokens(0.80, 0.0)
    with pytest.raises(ValueError):
        breakeven_utilization_pct(0.80, 0.0, 0.20)
    with pytest.raises(ValueError):
        compute_breakeven_table(0.0, 500.0)
