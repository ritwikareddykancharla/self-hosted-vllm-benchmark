"""Generates doc/architecture.excalidraw. Run from the repository root:

    python3 doc/make_architecture.py
    node ../scripts/excalidraw-render/render.mjs doc/architecture.excalidraw doc/architecture.svg
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from excal import (  # noqa: E402
    BG_BLUE,
    BG_GRAY,
    BG_GREEN,
    BG_RED,
    BG_VIOLET,
    BG_YELLOW,
    RED,
    STROKE_BLUE,
    STROKE_GREEN,
    STROKE_VIOLET,
    STROKE_YELLOW,
    Diagram,
)

d = Diagram()
d.title(
    "Self-hosted vLLM inference stack & cloud GPU benchmark",
    "Black arrows: streaming SSE & telemetry path.   "
    "Red dashed arrows: c=64 overload fault -> 429 shedding vs naive queue spike.",
)

# Top row: deliberately injected overload fault & recovery comparison (y=118..222)
d.box(
    "burst",
    40,
    118,
    255,
    104,
    "Overload Fault: c = 64 Burst\n64 simultaneous SSE streams\nvs max-num-seqs = 16 GPU",
    bg=BG_RED,
    stroke=RED,
    size=14,
)
d.box(
    "shed",
    350,
    118,
    280,
    104,
    "Fast-Fail Load Shedding\nExcess -> HTTP 429 + Retry-After\nAdmitted TTFT p95 stays bounded",
    bg=BG_RED,
    stroke=RED,
    size=14,
)
d.box(
    "naive",
    745,
    118,
    315,
    104,
    "Naive Baseline (No Admission Gate)\n48 reqs pile in vLLM waiting queue\nTTFT tail spikes while waiting",
    bg=BG_RED,
    stroke=RED,
    size=14,
)

# Column 1: Workload & UI clients (x=40..255)
d.box(
    "loadgen",
    40,
    345,
    215,
    130,
    "Async SSE Loadgen\n64 seeded prompts\nc = 1, 4, 8, 16, 32\nburst c = 64",
    bg=BG_GRAY,
    size=14,
)
d.box(
    "browser",
    40,
    635,
    215,
    105,
    "Benchmark Explorer UI\nLatency, throughput,\nVRAM & break-even",
    bg=BG_GRAY,
    size=14,
)

# Column 2: FastAPI Gateway & Explorer (x=330..650)
d.group(330, 285, 320, 480, "FastAPI Gateway (:8080)")
d.box(
    "admit",
    350,
    345,
    280,
    130,
    "Bounded Admission Gate\nmax_inflight = 16, max_queue = 8\nqueue_timeout = 10s",
    bg=BG_BLUE,
    stroke=STROKE_BLUE,
    size=14,
)
d.box(
    "proxy",
    350,
    510,
    280,
    90,
    "OpenAI SSE Proxy\nPOST /v1/chat/completions\nPrometheus /metrics",
    bg=BG_GRAY,
    size=14,
)
d.box(
    "explorer",
    350,
    635,
    280,
    105,
    "Benchmark Explorer API\n/api/results  |  /api/traces\n/api/breakeven",
    bg=BG_GRAY,
    size=14,
)

# Column 3: Cloud GPU Inference Engine (x=725..1285)
d.group(725, 285, 560, 480, "Cloud GPU Runtime (vLLM :8000)")
d.box(
    "sched",
    745,
    345,
    235,
    130,
    "vLLM Scheduler\nContinuous batching\nPagedAttention KV\nmax-num-seqs 64 / 16",
    bg=BG_YELLOW,
    stroke=STROKE_YELLOW,
    size=14,
)
d.box(
    "bf16",
    1020,
    335,
    245,
    105,
    "Config A: BF16 Baseline\nQwen2.5-7B-Instruct\n16-bit weights (~14 GiB)",
    bg=BG_VIOLET,
    stroke=STROKE_VIOLET,
    size=14,
)
d.box(
    "awq4",
    1020,
    475,
    245,
    105,
    "Config B: AWQ 4-bit\nQwen2.5-7B-Instruct-AWQ\nMarlin kernel (~5.5 GiB)",
    bg=BG_GREEN,
    stroke=STROKE_GREEN,
    size=14,
)
d.box(
    "telem",
    745,
    625,
    520,
    115,
    "Telemetry Sampler (500 ms polling)\nnvidia-smi VRAM, GPU util, power  +  vLLM /metrics\nKV cache %, running reqs, waiting queue, preemptions",
    bg=BG_GRAY,
    size=14,
)

# Column 4: Artifacts & Unit Economics (x=1360..1690)
d.group(1360, 285, 330, 480, "Artifacts & Unit Economics")
d.box(
    "hub",
    1380,
    345,
    290,
    105,
    "HF Hub Dataset\nvllm_benchmark_results.json\nvllm_load_traces.jsonl",
    bg=BG_BLUE,
    stroke=STROKE_BLUE,
    size=14,
)
d.box(
    "local",
    1380,
    485,
    290,
    105,
    "Checked-in Artifacts\nbench/results/results.json\nbench/results/traces.jsonl",
    bg=BG_GRAY,
    size=14,
)
d.box(
    "cost",
    1380,
    630,
    290,
    110,
    "Break-Even Cost Engine\n$/1M output tokens\n10%-90% GPU util curve\nvs HF Router & Bedrock",
    bg=BG_GREEN,
    stroke=STROKE_GREEN,
    size=14,
)

# Normal request & telemetry arrows (black)
d.arrow([(255, 410), (350, 410)], start="loadgen", end="admit", label="POST SSE", label_at=(264, 384))
d.arrow([(490, 475), (490, 510)], start="admit", end="proxy")
d.arrow(
    [(630, 555), (688, 555), (688, 410), (745, 410)],
    start="proxy",
    end="sched",
    label="<= 16",
    label_at=(665, 566),
)
d.arrow([(980, 388), (1020, 388)], start="sched", end="bf16")
d.arrow([(980, 440), (1000, 440), (1000, 527), (1020, 527)], start="sched", end="awq4")
d.arrow([(862, 475), (862, 625)], start="sched", end="telem", label="queue & KV", label_at=(768, 540))
d.arrow([(1142, 580), (1142, 625)], start="awq4", end="telem", label="VRAM", label_at=(1154, 592))
d.arrow(
    [(1265, 682), (1322, 682), (1322, 398), (1380, 398)],
    start="telem",
    end="hub",
    label="upload",
    label_at=(1294, 694),
)
d.arrow([(1525, 450), (1525, 485)], start="hub", end="local", label="pull", label_at=(1538, 456))
d.arrow([(1525, 590), (1525, 630)], start="local", end="cost")
d.arrow(
    [(1525, 740), (1525, 812), (490, 812), (490, 740)],
    start="cost",
    end="explorer",
    label="results.json + traces.jsonl + break-even tables",
    label_at=(840, 786),
)
d.arrow([(255, 688), (350, 688)], start="browser", end="explorer", label="GET /api", label_at=(264, 662))

# Overload & failure paths (red dashed) — positioned right of group titles so zero overlap
d.arrow(
    [(148, 222), (148, 345)],
    start="burst",
    end="loadgen",
    color=RED,
    dashed=True,
    label="inject burst",
    label_at=(158, 260),
)
d.arrow(
    [(595, 345), (595, 222)],
    start="admit",
    end="shed",
    color=RED,
    dashed=True,
    label="in_system >= 24",
    label_at=(606, 240),
)
d.arrow(
    [(630, 170), (745, 170)],
    start="shed",
    end="naive",
    color=RED,
    dashed=True,
    label="vs baseline",
    label_at=(644, 144),
)
d.arrow(
    [(955, 222), (955, 345)],
    start="naive",
    end="sched",
    color=RED,
    dashed=True,
    label="unbounded wait",
    label_at=(966, 240),
)

d.save(str(pathlib.Path(__file__).resolve().parent / "architecture.excalidraw"))
