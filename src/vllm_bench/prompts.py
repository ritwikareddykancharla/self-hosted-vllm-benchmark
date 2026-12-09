"""Deterministic, seeded systems-engineering prompt dataset generator."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from vllm_bench.config import DEFAULT_SEED

SYSTEM_PROMPT = (
    "You are a senior systems engineer. Answer concisely with concrete technical mechanisms, "
    "trade-offs, and failure modes. Do not add filler."
)

TOPICS: tuple[tuple[str, str], ...] = (
    ("distributed consensus", "Raft leader election split-vote recovery under asymmetric packet loss"),
    ("GPU inference serving", "continuous batching vs static batching and PagedAttention KV block fragmentation"),
    ("database internals", "write-ahead logging group commit trade-offs on NVMe storage with fsync"),
    ("network congestion control", "BBRv2 pacing compared to CUBIC under shallow switch buffers"),
    ("compiler optimization", "register allocation spilling in deeply nested SIMD vector loops"),
    ("storage engines", "LSM-tree leveled compaction write amplification versus tiered compaction"),
    ("async runtimes", "work-stealing thread pools under blocking syscall starvation"),
    ("distributed tracing", "tail-based sampling memory bounds in high-throughput telemetry collectors"),
    ("memory allocators", "slab fragmentation and thread-local magazine caching in jemalloc"),
    ("quantization math", "activation-aware weight quantization group scaling and outlier preservation"),
    ("Kubernetes scheduling", "topology-aware GPU bin packing with NVLink affinity constraints"),
    ("cryptographic protocols", "TLS 1.3 0-RTT replay attack mitigation in stateless edge proxies"),
    ("stream processing", "Chandy-Lamport asynchronous barrier snapshotting under backpressure"),
    ("load balancing", "power-of-two-choices EWMA latency routing versus round-robin under bursty load"),
    ("cache coherence", "false sharing across L1 cache lines in lock-free ring buffers"),
    ("query planning", "join-order enumeration cost estimation under skewed cardinality histograms"),
)


@dataclass(frozen=True, slots=True)
class BenchmarkPrompt:
    prompt_id: str
    domain: str
    prompt: str


def generate_prompts(count: int = 64, seed: int = DEFAULT_SEED) -> list[BenchmarkPrompt]:
    """Generate deterministic technical prompts with distinct prefixes to prevent trivial caching."""
    if count <= 0:
        raise ValueError("count must be positive")
    rng = random.Random(seed)
    prompts: list[BenchmarkPrompt] = []
    for i in range(count):
        domain, topic = TOPICS[i % len(TOPICS)]
        constraint_id = rng.randint(1000, 9999)
        target_p99 = rng.choice([25, 50, 120, 250, 500])
        scale = rng.choice(["500 req/s", "2,000 req/s", "10,000 req/s", "64 concurrent streams"])
        text = (
            f"[Case #{i + 1:02d}-{constraint_id} | Domain: {domain}] "
            f"Explain {topic} for a production service handling {scale} with a p99 latency target "
            f"of {target_p99} ms. Break your answer into: (1) core mechanism, (2) primary bottleneck "
            f"under saturation, (3) one measurable tuning knob and its downside."
        )
        prompts.append(BenchmarkPrompt(prompt_id=f"p{i + 1:03d}", domain=domain, prompt=text))
    return prompts


def write_prompts_jsonl(path: Path, count: int = 64, seed: int = DEFAULT_SEED) -> list[BenchmarkPrompt]:
    prompts = generate_prompts(count=count, seed=seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for item in prompts:
            fh.write(json.dumps(asdict(item)) + "\n")
    return prompts


def load_prompts_jsonl(path: Path) -> list[BenchmarkPrompt]:
    prompts: list[BenchmarkPrompt] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            prompts.append(
                BenchmarkPrompt(
                    prompt_id=str(raw["prompt_id"]),
                    domain=str(raw["domain"]),
                    prompt=str(raw["prompt"]),
                )
            )
    return prompts
