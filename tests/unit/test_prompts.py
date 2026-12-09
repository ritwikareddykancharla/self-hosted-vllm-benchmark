from __future__ import annotations

from pathlib import Path

import pytest

from vllm_bench.prompts import generate_prompts, load_prompts_jsonl, write_prompts_jsonl


def test_prompts_deterministic_and_unique() -> None:
    a = generate_prompts(count=32, seed=20261209)
    b = generate_prompts(count=32, seed=20261209)
    assert a == b
    assert len({p.prompt for p in a}) == 32
    assert len({p.prompt_id for p in a}) == 32


def test_prompts_jsonl_roundtrip(tmp_path: Path) -> None:
    out = tmp_path / "prompts.jsonl"
    written = write_prompts_jsonl(out, count=12, seed=42)
    loaded = load_prompts_jsonl(out)
    assert loaded == written


def test_prompts_invalid_count() -> None:
    with pytest.raises(ValueError):
        generate_prompts(count=0)
