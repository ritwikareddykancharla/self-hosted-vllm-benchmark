"""Hardware pricing profiles, hosted API benchmarks, and vLLM serving configurations."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class GPUProfile:
    flavor: str
    gpu_name: str
    vram_gb: int
    bandwidth_gb_s: int
    hourly_usd: float
    provider: str = "Hugging Face Jobs"


@dataclass(frozen=True, slots=True)
class HostedAPIPrice:
    id: str
    label: str
    input_usd_per_1m: float
    output_usd_per_1m: float
    notes: str


GPU_PROFILES: dict[str, GPUProfile] = {
    "l4x1": GPUProfile(
        flavor="l4x1",
        gpu_name="NVIDIA L4",
        vram_gb=24,
        bandwidth_gb_s=300,
        hourly_usd=0.80,
    ),
    "a10g-small": GPUProfile(
        flavor="a10g-small",
        gpu_name="NVIDIA A10G",
        vram_gb=24,
        bandwidth_gb_s=600,
        hourly_usd=1.00,
    ),
    "l40sx1": GPUProfile(
        flavor="l40sx1",
        gpu_name="NVIDIA L40S",
        vram_gb=48,
        bandwidth_gb_s=864,
        hourly_usd=1.80,
    ),
    "a100-large": GPUProfile(
        flavor="a100-large",
        gpu_name="NVIDIA A100 80GB",
        vram_gb=80,
        bandwidth_gb_s=2039,
        hourly_usd=2.50,
    ),
}

HOSTED_API_REFERENCES: list[HostedAPIPrice] = [
    HostedAPIPrice(
        id="hf_router_qwen25_7b",
        label="HF Inference Router (Qwen2.5-7B-Instruct)",
        input_usd_per_1m=0.08,
        output_usd_per_1m=0.20,
        notes="Serverless pay-per-token open-model tier",
    ),
    HostedAPIPrice(
        id="bedrock_llama3_8b",
        label="Amazon Bedrock (Llama 3.1 8B Instruct)",
        input_usd_per_1m=0.22,
        output_usd_per_1m=0.22,
        notes="AWS Bedrock on-demand small open model",
    ),
    HostedAPIPrice(
        id="bedrock_claude_haiku",
        label="Amazon Bedrock (Claude 3.5 Haiku)",
        input_usd_per_1m=0.80,
        output_usd_per_1m=4.00,
        notes="Managed frontier-lite API tier",
    ),
    HostedAPIPrice(
        id="bedrock_claude_haiku_3",
        label="Amazon Bedrock (Claude 3 Haiku)",
        input_usd_per_1m=0.25,
        output_usd_per_1m=1.25,
        notes="Managed low-cost proprietary tier",
    ),
]

DEFAULT_SEED = 20261209
DEFAULT_GPU_HOURLY_USD = 0.80
DEFAULT_SWEEP_PLAN: tuple[tuple[int, int], ...] = (
    (1, 12),
    (4, 32),
    (8, 32),
    (16, 32),
    (32, 32),
)
