#!/usr/bin/env python3
"""Deterministically generate bench/dataset/prompts.jsonl (fixed seed 20261209)."""

from __future__ import annotations

from pathlib import Path

from vllm_bench.config import DEFAULT_SEED
from vllm_bench.prompts import write_prompts_jsonl


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    out_path = repo_root / "bench" / "dataset" / "prompts.jsonl"
    prompts = write_prompts_jsonl(out_path, count=64, seed=DEFAULT_SEED)
    print(f"Wrote {len(prompts)} prompts (seed={DEFAULT_SEED}) to {out_path}")


if __name__ == "__main__":
    main()
