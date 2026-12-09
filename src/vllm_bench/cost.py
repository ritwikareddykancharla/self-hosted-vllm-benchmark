"""Unit economics and self-hosted vs hosted API break-even calculations."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class BreakevenRow:
    utilization_pct: int
    bf16_effective_out_tok_s: float
    awq4_effective_out_tok_s: float
    bf16_usd_per_1m_out: float
    awq4_usd_per_1m_out: float
    hf_router_qwen25_7b_usd_per_1m_out: float
    bedrock_llama3_8b_usd_per_1m_out: float
    bedrock_claude_haiku_usd_per_1m_out: float
    awq4_cheaper_than_hf_router: bool
    awq4_cheaper_than_bedrock_haiku: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def usd_per_1m_tokens(gpu_hourly_usd: float, effective_tok_per_s: float) -> float:
    """Exact USD per 1,000,000 tokens at a given GPU hourly rate and effective throughput."""
    if gpu_hourly_usd < 0:
        raise ValueError("gpu_hourly_usd must be non-negative")
    if effective_tok_per_s <= 0:
        raise ValueError("effective_tok_per_s must be positive")
    return (gpu_hourly_usd / 3600.0) * (1_000_000.0 / effective_tok_per_s)


def breakeven_utilization_pct(
    gpu_hourly_usd: float,
    peak_tok_per_s: float,
    hosted_usd_per_1m_tokens: float,
) -> float:
    """Minimum sustained GPU utilization (%) required for self-hosting to beat a hosted API price.

    Derivation:
        self_hosted_cost = (gpu_hourly_usd / 3600) * (1e6 / (peak_tok_per_s * u))
        Setting self_hosted_cost = hosted_usd_per_1m_tokens:
        u = (gpu_hourly_usd * 1e6) / (3600 * peak_tok_per_s * hosted_usd_per_1m_tokens)
    """
    if gpu_hourly_usd <= 0 or peak_tok_per_s <= 0 or hosted_usd_per_1m_tokens <= 0:
        raise ValueError("All inputs must be strictly positive")
    u_fraction = (gpu_hourly_usd * 1_000_000.0) / (3600.0 * peak_tok_per_s * hosted_usd_per_1m_tokens)
    return round(u_fraction * 100.0, 2)


def compute_breakeven_table(
    peak_bf16_tps: float,
    peak_awq4_tps: float,
    gpu_hourly_usd: float = 0.80,
    hf_router_usd_per_1m_out: float = 0.20,
    bedrock_llama3_usd_per_1m_out: float = 0.22,
    bedrock_haiku_usd_per_1m_out: float = 1.25,
    utilization_levels: tuple[int, ...] = (10, 30, 60, 90, 100),
) -> list[BreakevenRow]:
    if peak_bf16_tps <= 0 or peak_awq4_tps <= 0:
        raise ValueError("Peak throughput values must be positive")
    rows: list[BreakevenRow] = []
    for util_pct in utilization_levels:
        if not 1 <= util_pct <= 100:
            raise ValueError(f"utilization_pct must be in [1, 100], got {util_pct}")
        u = util_pct / 100.0
        bf16_eff = peak_bf16_tps * u
        awq4_eff = peak_awq4_tps * u
        bf16_cost = usd_per_1m_tokens(gpu_hourly_usd, bf16_eff)
        awq4_cost = usd_per_1m_tokens(gpu_hourly_usd, awq4_eff)
        rows.append(
            BreakevenRow(
                utilization_pct=util_pct,
                bf16_effective_out_tok_s=round(bf16_eff, 1),
                awq4_effective_out_tok_s=round(awq4_eff, 1),
                bf16_usd_per_1m_out=round(bf16_cost, 4),
                awq4_usd_per_1m_out=round(awq4_cost, 4),
                hf_router_qwen25_7b_usd_per_1m_out=hf_router_usd_per_1m_out,
                bedrock_llama3_8b_usd_per_1m_out=bedrock_llama3_usd_per_1m_out,
                bedrock_claude_haiku_usd_per_1m_out=bedrock_haiku_usd_per_1m_out,
                awq4_cheaper_than_hf_router=awq4_cost < hf_router_usd_per_1m_out,
                awq4_cheaper_than_bedrock_haiku=awq4_cost < bedrock_haiku_usd_per_1m_out,
            )
        )
    return rows


def monthly_gpu_cost_usd(gpu_hourly_usd: float, hours_per_month: float = 730.0) -> float:
    return round(gpu_hourly_usd * hours_per_month, 2)
