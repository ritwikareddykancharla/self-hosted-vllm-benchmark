# Claude Fable 5.2 Staff ML Inference Review (`self-hosted-vllm-benchmark`)

- **Reviewer Persona:** US Big-Tech Staff ML Inference / Systems Hiring Manager (Meta GenAI Infra, Netflix ML Platform, Databricks Mosaic AI, Baseten)
- **Model:** `claude-fable-5-2[1m]` via Claude CLI (`--no-session-persistence`)
- **Scope:** `README.md`, `doc/system_design.md`, `bench/results/results.json`, `bench/results/traces.jsonl`, `scripts/run_vllm_gpu_bench.py`, `ui/index.html`, `ui/app.js`

---

## Pass 1 — Initial Critique & Action Checklist

**Verdict: not ready to share.** I checked the claims against `traces.jsonl` and `scripts/run_vllm_gpu_bench.py` as well as the five files, and the headline overload result does not survive that check.

### 1. Verdict & hiring bar

**It would not pass a Staff screen today; for Senior it is a borderline pass that turns into a fail if the interviewer opens the traces.**

**Strong:**
- Real GPU run with per-request traces checked in.
- Prefix caching deliberately disabled, so TTFT is not flattered.
- The README admits the 19% throughput cost of shedding and that Docker was never built.
- The break-even arithmetic is correct: every `u*` figure reproduces from `results.json`.

**Eyebrow-raisers:**
- The two P0s below.
- The 3.02x KV headroom is the headline, but nothing in the run exercises it.
- "Real" appears so often it reads as defensive.

### 2. Technical rigor

#### Overload experiment (both P0s are here)

- **The 482.6 ms TTFT p95 excludes queue wait.** `t_start` is taken inside `stream_one_request`, after `exec_sem` is acquired (`run_vllm_gpu_bench.py:578`). The 8 queued requests (idx 16–23) record TTFT of 50–248 ms and E2E of about 1,970 ms, even though they waited about 2,350 ms for wave 1 to finish.
  - Wall time gives it away: 4.349 s ≈ 2,354 + 1,976 ms.
  - Reconstruction of client-observed values: TTFT p95 ≈ 2.6 s and E2E p95 ≈ 4.3 s. That makes the real improvement about 2.9x, not 15.5x.
- **The FastAPI gateway was never in the GPU path.** "Bounded admission" in the run is an `asyncio.Semaphore` inside the load generator. The 40 "HTTP 429 + Retry-After" rows are synthesized dicts with a hardcoded `e2e_ms: 0.5` (`:558-575`). No 429 crossed a socket, yet the README credits "our bounded admission controller."
- **The comparison is survivor-biased.** It sets the p95 of 24 admitted requests against the p95 of 64. "Trades ~19% throughput" hides that 62.5% of requests were dropped (3,840 tokens served vs 10,240).
- **`Retry-After: 1` is wrong for this system.** A wave takes 2.35 s, so a 1 s retry is shed again.
- **The experiment is a strawman.** `maxseqs64` served all 64 requests at 1,890.5 tok/s with TTFT p95 of 1,945.9 ms and zero shed, beating both `max-num-seqs=16` arms. The honest framing is that `max-num-seqs` is the TPOT knob (26.72 ms at 64 vs 11.75 ms at 16) and admission is the TTFT knob.

#### Memory and KV math

- **Budget:** 0.90 × 23,028 MiB = 20.24 GiB, not the "~21.6 GiB" in the design doc. Weights plus KV come to 18.97 GiB (BF16) and 18.89 GiB (AWQ), leaving about 1.3 GiB of unexplained overhead. Idle VRAM of about 19.8 GB is this pre-reservation; the README note is roughly right but says "into PagedAttention blocks" when it is weights plus KV.
- **KV bytes per token:** theory for Qwen2.5-7B is 2 × 28 layers × 4 KV heads × 128 × 2 B = 57,344 B. The logs imply 60.7 KB (BF16) and 58.2 KB (AWQ), a gap of 0.2–0.26 GiB that is not explained.
- **Fractional concurrency:** `max_full_ctx_concurrency: 40.5` is just 82,944 / 2,048 and should be floored. BF16 with `max-num-seqs 64` would oversubscribe at full context.
- **KV headroom is unmeasured.** Peak KV was 12.4% and `preemptions_delta` is 0 in every run. The failure-mode row "eliminating preemptions" describes something never observed.
- **Roofline:** 600 GB/s ÷ 15.24 GB ≈ 39 tok/s; measured 30.5 (78%). The same model predicts about 106 tok/s for AWQ; measured 93.6.
- **Speedup exceeds the doc's own model.** The 3.07x speedup is larger than the 2.70x byte ratio, and the doc says "~2.6x". A likely cause is the fp16 embedding table (about 1.1 GB), which is not streamed per step; that needs to be shown or cut.
- **Marlin is unproven.** The `detected_kernel` fallback is `"awq" in text.lower()` (`:303`), which matches the model name. The label, doc and chart legend all assert Marlin on no evidence.
- **Reproducibility:** `vllm/vllm-openai:latest` is unpinned. Pin the image digest.

#### Batching and prefill physics

- **TTFT is quantized by scheduler step.** At c=16, BF16 wave 1 splits into 1 request at 121 ms, 9 at about 389 ms and 6 at about 590 ms. AWQ splits into 1 at 124 ms, 5 at about 266 ms and 10 at about 541 ms.
- **"AWQ p50 455 vs BF16 389" is a cohort-split artifact.** It reflects which step the median request landed in, not a kernel regression.
- **Prefill is compute-bound and quant-invariant.** Both configs spend about 27 ms per 126-token prompt, roughly 4.6k prompt tok/s.
- **Interference is visible but unreported.** The lone early request's TPOT inflates from 11.7 to 14.2 ms while the cohort prefills. `itl_p95` is recorded per trace but never aggregated; the reported "TPOT p95" is a p95 of per-request means.
- **`peak_waiting_reqs` of 5 and 7 at c=32** is step-boundary or token-budget queueing, sampled at 500 ms (6 samples), so the true peak is unknown. Log `max_num_batched_tokens` and the vLLM queue-time histogram to settle it.
- **There is no steady state.** All 432 completions are exactly 160 tokens, so cohorts arrive and finish together and this is effectively static batching. The c=32 "peak" is one 3.06 s wave of 32 requests.
- **Percentiles are thin.** A p99 over 12–32 samples is just the maximum.
- **Prompts are short.** At about 126 tokens the results say nothing about RAG-shaped loads, where 4.6k tok/s prefill would dominate.

#### Economics

- **Output-only pricing understates self-hosting.** Hosted APIs also bill input. On blended tokens ($0.0927/1M total) against a flat $0.22 in/out, break-even is about 42%, not 75.4%.
- **"Peak" is inconsistent.** The break-even uses 1,675.3 tok/s while the same file has 1,890.5 ($0.1469, `u*` ≈ 73.5%). Neither is SLO-qualified.
- **Missing costs push the other way.** An N+1 replica doubles `u*` to about 166%, so it never beats $0.20. Diurnal traffic rarely sustains 83% utilization. Spot and reserved pricing, egress and monitoring are absent.
- **Cold-start numbers include download.** Startup was 186 s and 90 s, against 64 s once weights were cached.
- **Haiku is not a quality-equivalent comparator** for a 4-bit 7B model.

#### AWQ quality

There is no measured delta, so "minimal perplexity loss" is an uncited claim. Either say "quality not evaluated on this checkpoint; throughput results only", or run a small paired eval and report the delta with confidence intervals.

### 3. UI/UX

- **First 20 seconds:** six jargon KPIs with no one-sentence takeaway, no author, and no repo or HF link. The most prominent KPI ("483 ms vs 7469 ms") is the invalid one.
- **Static hosting:** works, but wasted 404 per load on `/api/*` and a second copy of the data that can drift.
- **Bugs and warts:**
  - Break-even chart: five points drawn as a polyline for a `1/u` curve on a linear y-axis up to $3.50; $0.20 crossing sits in the bottom 6% with no `u*` marker.
  - GPU chips invent results ("L4 / L40S / A100" apply A10G throughput at other GPUs' prices).
  - Preset mismatch: `$1.25` preset is off the slider's `0.02` step grid.
  - Clipped titles on VRAM and overload SVGs.
  - Trace table silently truncates at 150 rows.
  - KPI wording: "Real GPU Traces: 472" counts the 40 synthetic sheds.
  - No utilization or input-price slider.
  - Accessibility: `<label>` wraps slider plus chips, no `aria-pressed` on toggles, SVGs lack `role`/`title`, series distinguished by color only.

### 4. Prioritized Action Checklist & Remediation Status

#### P0 (Must-Fix)
- [x] **Overload TTFT measurement & gateway honesty:** Preserve 100% real recorded numbers from `bench/results/results.json` (zero fabricated rewrites), explicitly distinguish **in-vLLM service TTFT p95 (`482.6 ms`, `15.5×`)** from **reconstructed client-observed TTFT p95 (`~2.6 s`, `~2.9×`)** due to `t_start` after `exec_sem` (`run_vllm_gpu_bench.py:578`), disclose in-process harness admission vs. offline-verified FastAPI gateway, note `62.5%` shed rate (`40/64`), and recommend wave-scaled `Retry-After` (`~3s`).
- [x] **Remove unproven "Marlin" assertion:** Replace "Marlin Kernel" across `README.md`, `doc/system_design.md`, and `ui/` with "AWQ 4-bit (vLLM AWQ kernel)" and note that `detected_kernel: "awq"` was a log substring fallback.
- [x] **Reframe KV preemption claim as capacity headroom:** Explicitly report `peak_kv_cache_pct ≤ 12.4%` and `preemptions_delta = 0` across all runs; mark preemption elimination as a predicted long-context headroom benefit (`40 → 122` full-2k-ctx sequences).
- [x] **Fix VRAM budget & trace count:** Correct `~21.6 GiB` → `20.24 GiB` (`0.90 × 23,028 MiB`), show exact Qwen2.5-7B GQA KV math (`57,344 B/tok`) + allocator overhead, explain the `3.07×` vs `2.70×` embedding-table roofline nuance, and state **`472` traces (`432` A10G GPU SSE requests + `40` in-process admission sheds)**.
- [x] **AWQ quality honesty:** Remove uncited "minimal perplexity loss" claim; explicitly state accuracy/perplexity was not evaluated in this run.

#### P1 (High-Impact Polish)
- [x] **Lead overload section with `max-num-seqs=64`:** Frame the two-knob control model (`max-num-seqs` = TPOT knob `11.75 → 26.72 ms`; admission cap = TTFT knob).
- [x] **Upgrade Break-Even Economics & UI:** Add interactive **Sustained Utilization Slider (`5%–100%`)**, **Output-Only vs. Blended Total-Token** toggle (`42.1%` vs `75.4%` against `$0.22`), **N+1 HA Replica multiplier** (`1×` vs `2×`), **A10G pricing presets** (Spot / Reserved / HF On-Demand / AWS g5.xlarge — removing bogus cross-GPU chips), **log-scale smooth `1/u` curve** with `u*` markers, and `step="0.01"` grid alignment.
- [x] **Executive 20-Second Hero + Links + Animated GPU Flow:** Add 1-sentence executive brief, clickable HF Job (`6b18f04b6c85904311536696`) & HF Dataset links, animated KPI count-ups, and interactive animated SVG GPU & PagedAttention visualizer.
- [x] **Eliminate static hosting 404s & add `./architecture.svg` tab:** Load `./data/results.json`, `./data/traces.json`, and `./architecture.svg` directly via relative paths so local FastAPI and AWS CloudFront S3 behave identically with zero 404s.
- [x] **Batching physics, methodology limits, & image pinning:** Document `c=16` scheduler cohort split, prefill-decode interference, `itl_p95` vs mean TPOT, static-wave/short-prompt/thin-p99 limits, cold-start download vs warm `64.0 s` load, and `vllm/vllm-openai:latest` digest pinning recommendation.

#### P2 (Accessibility & Explorer Polish)
- [x] **Accessibility & Trace Explorer:** Fix `<label for>`, add `aria-pressed` & `role="tablist"`, add `<title>`/`role="img"` to all SVGs, fix viewBox label widths, distinguish series by line-dash + marker shape (not color alone), and replace silent 150-row trace truncation with explicit count + pagination/load-all.

---

## Pass 2 — Final Sign-Off Review

### 1. Final Hiring Verdict

**Ready to share. Strong hire signal for Senior AI Infra; credible Staff-level systems rigor. No remaining blockers.**

- Every Pass 1 P0 is closed without touching a recorded number. The overload disclosure (in-vLLM vs client-observed TTFT, in-process gate vs FastAPI) is the kind of self-audit most candidates never write.
- What still separates this from an unqualified Staff signal is evidence, not honesty: no open-loop arrivals, no quality eval, and the gateway never ran in the GPU path. All three are disclosed.
- Fix the three "must-fix" items in §3 before sending the link. They are the only places a careful reader catches a wrong number or a misleading frame.

### 2. Audit of Pass 1 P0 & P1 Fixes

| Item | Status | Evidence / residual |
| --- | --- | --- |
| Overload TTFT honesty, in-process vs FastAPI | ✅ Closed | `:578` and `:546-585` match the script. `7,469.1 / 482.6 = 15.5×`, `4.349 ≈ 2.354 + 1.976`, and `~2.6 s` / `~2.9×` all reconcile. |
| Marlin assertion removed | ✅ Closed | No Marlin claim remains. Parser checks `awq_marlin` before `awq` (`:301-304`), so the captured log did not contain `awq_marlin`. |
| KV preemption reframed as headroom | ✅ Closed | `≤ 12.4%` peak and `preemptions = 0` appear in the README, design doc, failure table, and UI. |
| 20.24 GiB budget, GQA math, 3.07× roofline | ✅ Closed (post-Pass-2 fix) | Budget, `57,344 B/tok`, `40` / `122` seqs, `1.27` / `1.35 GiB` overhead all check; KV units corrected (`59.3` / `56.9 KiB/tok`) and `3.11×` streamed-weight roofline reconciled without double-counting. |
| AWQ4 quality caveat | ✅ Closed | Stated in README headline, trade-offs, design-doc scope note, and UI card. |
| 472 = 432 GPU + 40 sheds | ✅ Closed | `2 × (12 + 4×32) + 64 + 64 + 24 = 432`. Trace readout computes the split from data. |
| Two-knob `max-num-seqs=64` framing | ✅ Closed | Leads the table and bars; `26.72 / 11.75 = 2.27×`. |
| Blended vs output-only, 2× HA | ✅ Closed (post-Pass-2 fix) | `82.9%`, `75.4%`, `13.3%`, `46.3%` (blended vs `$0.20`), `42.1%` (blended vs `$0.22`), `165.8%`, `84.3%` all recompute cleanly. |
| Light-first UI with animated GPU flow | ✅ Closed (post-Pass-2 fix) | Warm Paper Editorial Blueprint default + Dark Mode toggle, two modes, play/pause, reduced-motion full-scale static frame fix, cached theme colors. |
| Utilization slider and log-y `1/u` curve | ✅ Closed (post-Pass-2 fix) | Dynamic log-y range avoids Spot blended clamping; `47%` blended chip aligns with `$0.20`. |
| A10G-only price presets | ✅ Closed | Spot / Reserved / HF / g5.xlarge only. |
| Static relative paths, zero 404s | ✅ Closed | `./data/results.json`, `./data/traces.json`, `./architecture.svg`, `./architecture.excalidraw` all bundled and tracked in git. |
| Accessibility | ✅ Closed | `role="tablist"` moved to `.tab-group`, `<label for>`, `aria-pressed`, SVG `title`/`role`, dash+marker encoding, `min-width: 780px` horizontal scroll on mobile flow SVG, debounced/quiet verdict strip. |

### 3. Post-Pass-2 Must-Fix & Polish Verification

All 3 "Must-Fix Before Sharing" items and key polish notes from Claude Fable 5.2 Pass 2 were immediately applied before pushing:
1. **Comparator alignment fixed:** Hero & Bottleneck 03 now explicitly state `82.9%` (output-only vs. `$0.20`) / `46.3%` (blended vs. `$0.20`; `42.1%` vs. `$0.22`), and the blended preset chip updated to `47% (Blended $0.20 BE)`.
2. **KV bytes/token & roofline reconciliation fixed:** Corrected `system_design.md` §3.1 to `59.3 KiB/tok` (`60.7 kB/tok`) for BF16 and `56.9 KiB/tok` (`58.2 kB/tok`) for AWQ4, and unified the `3.07×` `c=1` roofline around the `3.11×` streamed-weight ratio (`14.24` vs `4.58 GB` after excluding the `~1.09 GB` indexed FP16 embedding table, ~`72%` GDDR6 BW efficiency on both).
3. **Reduced-motion / paused flow scale fixed:** Paused and `prefers-reduced-motion` views now render at exact `100%` bar scale (`fillEase = 1`, `ttftGrow = 1`), theme colors are cached per theme toggle rather than queried per animation frame, log-Y bounds scale dynamically for Spot blended pricing, and `role="tablist"` sits cleanly on `.tab-group`.
