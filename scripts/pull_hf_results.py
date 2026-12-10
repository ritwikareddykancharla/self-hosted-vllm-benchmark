#!/usr/bin/env python3
"""Download real cloud GPU benchmark artifacts from Hugging Face Hub into bench/results/ and ui/data/."""

from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path

DATASET_REPO = os.environ.get("BENCH_DATASET_REPO", "ritwika96/vllm-quant-benchmark-results")


def download_file(url: str, dest: Path, token: str | None) -> None:
    req = urllib.request.Request(url)
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    print(f"Downloaded {len(data):,} bytes -> {dest}")


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    token = os.environ.get("HF_TOKEN")
    base = f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/main"

    results_dest = repo_root / "bench" / "results" / "results.json"
    traces_dest = repo_root / "bench" / "results" / "traces.jsonl"
    ui_results_dest = repo_root / "ui" / "data" / "results.json"
    ui_traces_dest = repo_root / "ui" / "data" / "traces.json"
    ui_traces_sample = repo_root / "ui" / "data" / "traces_sample.json"

    download_file(f"{base}/vllm_benchmark_results.json", results_dest, token)
    download_file(f"{base}/vllm_load_traces.jsonl", traces_dest, token)

    # Mirror results.json into ui/data/ for static-site hosting
    ui_results_dest.parent.mkdir(parents=True, exist_ok=True)
    ui_results_dest.write_bytes(results_dest.read_bytes())

    # Build a compact trace ledger for static UI inspection
    all_traces = [json.loads(line) for line in traces_dest.read_text(encoding="utf-8").splitlines() if line.strip()]
    serialized = json.dumps(all_traces, indent=2)
    ui_traces_dest.write_text(serialized, encoding="utf-8")
    ui_traces_sample.write_text(serialized, encoding="utf-8")
    print(f"Synced {len(all_traces)} traces -> {ui_traces_dest} & {ui_traces_sample}")


if __name__ == "__main__":
    main()
