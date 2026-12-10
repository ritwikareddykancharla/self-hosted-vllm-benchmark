(() => {
  "use strict";

  const state = {
    results: null,
    traces: [],
    latMetric: "ttft_p95_ms",
    utilPct: 60,
    gpuRate: 1.0,
    hostedRate: 0.2,
    blendedTokens: false,
    haReplicas: 1,
    activeArchTab: "flow",
    flowMode: "quant",
    flowPlaying: !window.matchMedia("(prefers-reduced-motion: reduce)").matches,
    flowTime: 0,
    flowRafId: null,
    flowLastTs: null,
    excalZoom: 1.0,
    showAllTraces: false,
  };

  const LAT_LABELS = {
    ttft_p95_ms: "TTFT p95 Latency (ms · lower is better)",
    ttft_p50_ms: "TTFT p50 Latency (ms · lower is better)",
    tpot_p50_ms: "TPOT / Inter-Token Latency p50 (ms · lower is better)",
    e2e_p95_ms: "End-to-End Request Latency p95 (ms · lower is better)",
  };

  let themeCache = null;

  function refreshThemeCache() {
    const cs = getComputedStyle(document.documentElement);
    const g = (k) => cs.getPropertyValue(k).trim();
    themeCache = {
      ink: g("--ink"),
      muted: g("--ink-muted"),
      card: g("--bg-card"),
      subtle: g("--bg-subtle"),
      border: g("--border"),
      indigo: g("--indigo"),
      indigoSoft: g("--indigo-soft"),
      pass: g("--pass"),
      passSoft: g("--pass-soft"),
      amber: g("--amber"),
      amberSoft: g("--amber-soft"),
      fail: g("--fail"),
      failSoft: g("--fail-soft"),
    };
  }

  function theme() {
    if (!themeCache) refreshThemeCache();
    return themeCache;
  }

  function fmt(num, digits = 1) {
    if (num === null || num === undefined || Number.isNaN(Number(num))) return "—";
    return Number(num).toFixed(digits);
  }

  async function loadJsonStaticFirst(staticPath, apiFallback) {
    try {
      const r = await fetch(staticPath);
      if (r.ok) return await r.json();
    } catch (_) {
      // Fall through to optional API fallback
    }
    if (apiFallback) {
      const r2 = await fetch(apiFallback);
      if (r2.ok) return await r2.json();
    }
    throw new Error(`Unable to load ${staticPath}`);
  }

  /* =========================================================
     1. ANIMATED KPI COUNT-UP
     ========================================================= */
  function animateKpis() {
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const nodes = document.querySelectorAll("[data-count-target]");
    if (reduced) return;

    const duration = 820;
    const start = performance.now();
    const specs = Array.from(nodes).map((el) => ({
      el,
      target: Number(el.dataset.countTarget),
      prefix: el.dataset.prefix || "",
      suffix: el.dataset.suffix || "",
      decimals: Number(el.dataset.decimals || 1),
    }));

    function tick(now) {
      const p = Math.min((now - start) / duration, 1);
      const eased = 1 - Math.pow(1 - p, 3);
      for (const s of specs) {
        const val = s.target * eased;
        s.el.textContent = `${s.prefix}${val.toFixed(s.decimals)}${s.suffix}`;
      }
      if (p < 1) requestAnimationFrame(tick);
    }
    requestAnimationFrame(tick);
  }

  /* =========================================================
     2. INTERACTIVE ANIMATED SVG: INSIDE THE NVIDIA A10G
     ========================================================= */
  function buildFlowQuantSvg(t) {
    const { ink, muted, card, subtle, border, indigo, indigoSoft, pass, passSoft, amber } = theme();

    const bf = state.results?.servers?.bf16 || { model_weights_gib: 14.28, kv_cache_gib: 4.69, kv_cache_tokens: 82944 };
    const awq = state.results?.servers?.awq4 || { model_weights_gib: 5.28, kv_cache_gib: 13.61, kv_cache_tokens: 250880 };
    const budgetGib = 20.24; // 0.90 * 23,028 MiB

    // Skip entry easing when paused / reduced-motion so static frames render at exact 100% scale
    const fillEase = state.flowPlaying ? Math.min(1, 0.35 + 0.65 * Math.min(t / 1.0, 1)) : 1;
    const barX = 338;
    const barW = 430;
    const scale = (gib) => Math.max(4, (gib / budgetGib) * barW * fillEase);

    const bfWtW = scale(bf.model_weights_gib);
    const bfKvW = scale(bf.kv_cache_gib);
    const bfOvW = scale(budgetGib - bf.model_weights_gib - bf.kv_cache_gib);

    const awqWtW = scale(awq.model_weights_gib);
    const awqKvW = scale(awq.kv_cache_gib);
    const awqOvW = scale(budgetGib - awq.model_weights_gib - awq.kv_cache_gib);

    // Animated incoming request packets (left -> scheduler)
    let reqPackets = "";
    for (let i = 0; i < 4; i++) {
      const phase = ((t * 0.65) + i * 0.25) % 1;
      const px = 148 + phase * 165;
      reqPackets += `<rect x="${px.toFixed(1)}" y="114" width="12" height="10" fill="${indigo}" stroke="${border}" stroke-width="1.5" />`;
      reqPackets += `<circle cx="${(px + 6).toFixed(1)}" cy="285" r="5.5" fill="${pass}" stroke="${border}" stroke-width="1.5" />`;
    }

    // Animated PagedAttention KV block tiles inside KV segment
    const renderKvBlocks = (startX, widthPx, y, activeFrac, fillColor, isAwq) => {
      const tileW = 11;
      const gap = 3;
      const count = Math.max(2, Math.floor((widthPx - 10) / (tileW + gap)));
      const activeCount = Math.max(1, Math.round(count * activeFrac));
      let blocks = "";
      for (let i = 0; i < count; i++) {
        const bx = startX + 6 + i * (tileW + gap);
        const isActive = i < activeCount;
        const pulse = isActive ? 0.72 + 0.28 * Math.sin(t * (isAwq ? 6.0 : 2.8) + i * 0.9) : 0.22;
        blocks += `<rect x="${bx.toFixed(1)}" y="${y}" width="${tileW}" height="14" fill="${fillColor}" opacity="${pulse.toFixed(2)}" stroke="${border}" stroke-width="1" />`;
      }
      return blocks;
    };

    // Animated token output streams: AWQ4 moves 2.11x faster than BF16!
    const streamX0 = 804;
    const streamLen = 280;
    let bfTokens = "";
    for (let i = 0; i < 5; i++) {
      const ph = ((t * 0.42) + i * 0.2) % 1;
      const x = streamX0 + ph * streamLen;
      bfTokens += `<rect x="${x.toFixed(1)}" y="114" width="11" height="11" fill="${indigo}" stroke="${border}" stroke-width="1.5" />`;
    }
    let awqTokens = "";
    for (let i = 0; i < 9; i++) {
      const ph = ((t * 0.42 * 2.113) + i * (1 / 9)) % 1;
      const x = streamX0 + ph * streamLen;
      awqTokens += `<circle cx="${(x + 5).toFixed(1)}" cy="285" r="5.5" fill="${pass}" stroke="${border}" stroke-width="1.5" />`;
    }

    // Live ticking simulated token counters scaled to real tok/s (mod 12s window)
    const simSec = state.flowPlaying ? (t % 12) : 6;
    const bfCount = Math.floor(simSec * 792.9);
    const awqCount = Math.floor(simSec * 1675.3);

    return `
      <svg viewBox="0 0 1120 420" role="img" aria-labelledby="flow-quant-title">
        <title id="flow-quant-title">Animated NVIDIA A10G BF16 versus AWQ 4-bit VRAM partitioning and c=32 decode speed comparison</title>

        <!-- Header Ribbon -->
        <rect x="14" y="12" width="1092" height="36" fill="${subtle}" stroke="${border}" stroke-width="2" />
        <text x="28" y="35" fill="${ink}" font-family="Martian Mono, monospace" font-size="12" font-weight="700">INSIDE NVIDIA A10G (23,028 MB · 600 GB/s GDDR6) · c = 32 CONCURRENT SSE STREAMS</text>
        <text x="1092" y="35" text-anchor="end" fill="${indigo}" font-family="Martian Mono, monospace" font-size="11.5" font-weight="700">0.90 BUDGET = 20.24 GiB · ZERO PREFIX CACHING</text>

        <!-- LEFT: Incoming SSE Loadgen Box -->
        <rect x="18" y="76" width="128" height="278" fill="${card}" stroke="${border}" stroke-width="2" />
        <rect x="18" y="76" width="128" height="26" fill="${ink}" />
        <text x="82" y="93" text-anchor="middle" fill="${card}" font-family="Martian Mono, monospace" font-size="10.5" font-weight="700">SSE CLIENTS</text>
        <text x="82" y="138" text-anchor="middle" fill="${ink}" font-family="Martian Mono, monospace" font-size="18" font-weight="700">c = 32</text>
        <text x="82" y="158" text-anchor="middle" fill="${muted}" font-family="Martian Mono, monospace" font-size="10">parallel streams</text>
        <line x1="34" y1="178" x2="130" y2="178" stroke="${border}" stroke-dasharray="4,3" />
        <text x="82" y="204" text-anchor="middle" fill="${ink}" font-family="Martian Mono, monospace" font-size="10.5" font-weight="700">~126 in tok</text>
        <text x="82" y="222" text-anchor="middle" fill="${ink}" font-family="Martian Mono, monospace" font-size="10.5" font-weight="700">160 out tok</text>
        <text x="82" y="246" text-anchor="middle" fill="${muted}" font-family="Martian Mono, monospace" font-size="9.5">seed 20261209</text>
        <text x="82" y="264" text-anchor="middle" fill="${muted}" font-family="Martian Mono, monospace" font-size="9.5">prefill ~4.6k/s</text>
        <rect x="30" y="294" width="104" height="44" fill="${subtle}" stroke="${border}" stroke-width="1.5" />
        <text x="82" y="313" text-anchor="middle" fill="${ink}" font-family="Martian Mono, monospace" font-size="9.5" font-weight="700">Continuous</text>
        <text x="82" y="328" text-anchor="middle" fill="${ink}" font-family="Martian Mono, monospace" font-size="9.5" font-weight="700">Batching vLLM</text>

        <!-- Pipes from clients to GPU lanes -->
        <line x1="146" y1="119" x2="322" y2="119" stroke="${border}" stroke-width="2" stroke-dasharray="5,4" />
        <line x1="146" y1="285" x2="322" y2="285" stroke="${border}" stroke-width="2" />
        ${reqPackets}

        <!-- TOP GPU LANE: BF16 BASELINE -->
        <rect x="322" y="66" width="462" height="148" fill="${card}" stroke="${border}" stroke-width="2" />
        <rect x="322" y="66" width="462" height="28" fill="${indigoSoft}" stroke="${border}" stroke-width="2" />
        <text x="336" y="85" fill="${indigo}" font-family="Martian Mono, monospace" font-size="11.5" font-weight="700">CONFIG A · BF16 UNQUANTIZED (Qwen2.5-7B-Instruct)</text>
        <text x="772" y="85" text-anchor="end" fill="${ink}" font-family="Martian Mono, monospace" font-size="10.5" font-weight="700">78% BW @ c=1</text>

        <!-- BF16 VRAM Bar -->
        <text x="338" y="112" fill="${muted}" font-family="Martian Mono, monospace" font-size="10">VRAM Partition (20.24 GiB budget · 19,774 MB idle nvidia-smi):</text>
        <rect x="${barX}" y="119" width="${barW}" height="38" fill="${subtle}" stroke="${border}" stroke-width="2" />
        <rect x="${barX}" y="119" width="${bfWtW.toFixed(1)}" height="38" fill="${indigo}" stroke="${border}" stroke-width="1.5" />
        <rect x="${(barX + bfWtW).toFixed(1)}" y="119" width="${bfKvW.toFixed(1)}" height="38" fill="${indigoSoft}" stroke="${border}" stroke-width="1.5" />
        <rect x="${(barX + bfWtW + bfKvW).toFixed(1)}" y="119" width="${bfOvW.toFixed(1)}" height="38" fill="${amber}" opacity="0.55" stroke="${border}" stroke-width="1" />
        <text x="${barX + 10}" y="142" fill="#FFFFFF" font-family="Martian Mono, monospace" font-size="11" font-weight="700">14.28 GiB Weights (70.6%)</text>
        <text x="${(barX + bfWtW + 6).toFixed(1)}" y="135" fill="${indigo}" font-family="Martian Mono, monospace" font-size="9.5" font-weight="700">4.69 GiB</text>
        <text x="${(barX + bfWtW + 6).toFixed(1)}" y="149" fill="${indigo}" font-family="Martian Mono, monospace" font-size="9">KV Pool</text>

        <!-- BF16 PagedAttention KV Block Grid -->
        <text x="338" y="176" fill="${ink}" font-family="Martian Mono, monospace" font-size="10" font-weight="700">PagedAttention KV Blocks: 82,944 tok (40 full-2k seqs) · Peak used: 12.4%</text>
        ${renderKvBlocks(barX, bfKvW, 184, 0.16, indigo, false)}
        <text x="${(barX + bfKvW + 14).toFixed(1)}" y="195" fill="${muted}" font-family="Martian Mono, monospace" font-size="9.5">CUDA/graphs: ~1.27 GiB</text>

        <!-- BOTTOM GPU LANE: AWQ 4-BIT -->
        <rect x="322" y="226" width="462" height="148" fill="${card}" stroke="${border}" stroke-width="2" />
        <rect x="322" y="226" width="462" height="28" fill="${passSoft}" stroke="${border}" stroke-width="2" />
        <text x="336" y="245" fill="${pass}" font-family="Martian Mono, monospace" font-size="11.5" font-weight="700">CONFIG B · AWQ 4-BIT (Qwen2.5-7B-Instruct-AWQ)</text>
        <text x="772" y="245" text-anchor="end" fill="${pass}" font-family="Martian Mono, monospace" font-size="10.5" font-weight="700">-63.0% WTS · 3.02× KV</text>

        <!-- AWQ VRAM Bar -->
        <text x="338" y="272" fill="${muted}" font-family="Martian Mono, monospace" font-size="10">Reclaims 9.00 GiB from weights directly into PagedAttention KV pool:</text>
        <rect x="${barX}" y="279" width="${barW}" height="38" fill="${subtle}" stroke="${border}" stroke-width="2" />
        <rect x="${barX}" y="279" width="${awqWtW.toFixed(1)}" height="38" fill="${pass}" stroke="${border}" stroke-width="1.5" />
        <rect x="${(barX + awqWtW).toFixed(1)}" y="279" width="${awqKvW.toFixed(1)}" height="38" fill="${passSoft}" stroke="${border}" stroke-width="1.5" />
        <rect x="${(barX + awqWtW + awqKvW).toFixed(1)}" y="279" width="${awqOvW.toFixed(1)}" height="38" fill="${amber}" opacity="0.55" stroke="${border}" stroke-width="1" />
        <text x="${barX + 8}" y="302" fill="#FFFFFF" font-family="Martian Mono, monospace" font-size="10.5" font-weight="700">5.28 GiB</text>
        <text x="${(barX + awqWtW + 10).toFixed(1)}" y="302" fill="${pass}" font-family="Martian Mono, monospace" font-size="11" font-weight="700">13.61 GiB PagedAttention KV (250,880 tok)</text>

        <!-- AWQ PagedAttention KV Block Grid -->
        <text x="338" y="336" fill="${ink}" font-family="Martian Mono, monospace" font-size="10" font-weight="700">PagedAttention KV Blocks: 122 full-2k seqs (3.02× BF16) · Peak used: 4.1%</text>
        ${renderKvBlocks(barX, awqKvW, 344, 0.08, pass, true)}

        <!-- RIGHT: Live Token Output Streams -->
        <rect x="798" y="66" width="308" height="148" fill="${card}" stroke="${border}" stroke-width="2" />
        <text x="812" y="88" fill="${indigo}" font-family="Martian Mono, monospace" font-size="11" font-weight="700">BF16 DECODE STREAM (1.0×)</text>
        <line x1="804" y1="119" x2="1090" y2="119" stroke="${border}" stroke-width="2" stroke-dasharray="4,4" />
        ${bfTokens}
        <text x="812" y="154" fill="${ink}" font-family="Martian Mono, monospace" font-size="17" font-weight="700">792.9 tok/s</text>
        <text x="1092" y="154" text-anchor="end" fill="${muted}" font-family="Martian Mono, monospace" font-size="10.5">TPOT 35.09 ms</text>
        <text x="812" y="176" fill="${muted}" font-family="Martian Mono, monospace" font-size="10">Cost @ 100% util: $0.3503 / 1M out</text>
        <text x="812" y="198" fill="${indigo}" font-family="Martian Mono, monospace" font-size="10.5" font-weight="700">Live window: ${bfCount.toLocaleString()} tok emitted</text>

        <rect x="798" y="226" width="308" height="148" fill="${card}" stroke="${border}" stroke-width="2" />
        <text x="812" y="248" fill="${pass}" font-family="Martian Mono, monospace" font-size="11" font-weight="700">AWQ 4-BIT STREAM (2.11× FASTER)</text>
        <line x1="804" y1="285" x2="1090" y2="285" stroke="${pass}" stroke-width="2.5" />
        ${awqTokens}
        <text x="812" y="316" fill="${pass}" font-family="Martian Mono, monospace" font-size="17" font-weight="700">1,675.3 tok/s</text>
        <text x="1092" y="316" text-anchor="end" fill="${muted}" font-family="Martian Mono, monospace" font-size="10.5">TPOT 14.43 ms</text>
        <text x="812" y="338" fill="${ink}" font-family="Martian Mono, monospace" font-size="10" font-weight="700">Cost @ 100% util: $0.1658 / 1M out (-52.7%)</text>
        <text x="812" y="360" fill="${pass}" font-family="Martian Mono, monospace" font-size="10.5" font-weight="700">Live window: ${awqCount.toLocaleString()} tok emitted</text>

        <!-- Bottom Legend Footnote -->
        <rect x="18" y="384" width="1088" height="26" fill="${subtle}" stroke="${border}" stroke-width="1.5" />
        <text x="30" y="401" fill="${muted}" font-family="Martian Mono, monospace" font-size="10">
          c=1 decode speedup is 3.07× (30.5 → 93.6 tok/s, memory-bound); at c=32 weight reads amortize across 32 seqs, compressing speedup to 2.11×. Preemptions = 0 in all runs.
        </text>
      </svg>`;
  }

  function buildFlowOverloadSvg(t) {
    const { ink, muted, card, subtle, border, pass, passSoft, amber, amberSoft, fail, failSoft, indigo } = theme();

    // Pulsing 48 queued blocks in top lane (naive unbounded)
    let waitBlocks = "";
    for (let i = 0; i < 48; i++) {
      const col = i % 12;
      const row = Math.floor(i / 12);
      const bx = 368 + col * 14;
      const by = 114 + row * 14;
      const alpha = 0.55 + 0.45 * Math.sin(t * 4.2 + i * 0.3);
      waitBlocks += `<rect x="${bx}" y="${by}" width="10" height="10" fill="${fail}" opacity="${alpha.toFixed(2)}" stroke="${border}" stroke-width="0.9" />`;
    }

    // 16 active GPU blocks (top and bottom)
    const renderActive16 = (x0, y0, color) => {
      let s = "";
      for (let i = 0; i < 16; i++) {
        const col = i % 4;
        const row = Math.floor(i / 4);
        const bx = x0 + col * 16;
        const by = y0 + row * 14;
        const a = 0.72 + 0.28 * Math.sin(t * 5.0 + i * 0.5);
        s += `<rect x="${bx}" y="${by}" width="12" height="10" fill="${color}" opacity="${a.toFixed(2)}" stroke="${border}" stroke-width="1" />`;
      }
      return s;
    };

    // 8 bounded queue blocks (bottom lane)
    let boundedQ = "";
    for (let i = 0; i < 8; i++) {
      const col = i % 4;
      const row = Math.floor(i / 4);
      const bx = 432 + col * 15;
      const by = 278 + row * 15;
      const a = 0.65 + 0.35 * Math.sin(t * 3.5 + i * 0.6);
      boundedQ += `<rect x="${bx}" y="${by}" width="11" height="11" fill="${amber}" opacity="${a.toFixed(2)}" stroke="${border}" stroke-width="1" />`;
    }

    // Animated burst packets on top lane (all 64 slammed into vLLM)
    let topPackets = "";
    for (let i = 0; i < 6; i++) {
      const ph = ((t * 0.75) + i / 6) % 1;
      const x = 148 + ph * 195;
      topPackets += `<rect x="${x.toFixed(1)}" y="128" width="10" height="10" fill="${fail}" stroke="${border}" stroke-width="1.3" />`;
    }

    // Animated burst packets on bottom lane: admitted (green) vs deflected 429 (red)
    let botAdmit = "";
    for (let i = 0; i < 4; i++) {
      const ph = ((t * 0.85) + i / 4) % 1;
      const x = 148 + ph * 135;
      botAdmit += `<circle cx="${x.toFixed(1)}" cy="285" r="5" fill="${pass}" stroke="${border}" stroke-width="1.3" />`;
    }
    let botShed = "";
    for (let i = 0; i < 5; i++) {
      const ph = ((t * 1.1) + i / 5) % 1;
      const x = 352 + ph * 170;
      const y = 324 + ph * 44;
      botShed += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="10" height="10" fill="${fail}" stroke="${border}" stroke-width="1.3" />`;
    }

    // Animated TTFT meter fill (full scale when paused / reduced-motion)
    const ttftGrow = state.flowPlaying ? Math.min(1, 0.4 + 0.6 * Math.min(t / 1.0, 1)) : 1;
    const badBarW = (242 * ttftGrow).toFixed(1);
    const goodBarW = Math.max(14, (242 * (482.6 / 7469.1) * ttftGrow)).toFixed(1);

    return `
      <svg viewBox="0 0 1120 445" role="img" aria-labelledby="flow-overload-title">
        <title id="flow-overload-title">Animated c=64 overload saturation comparison between naive unbounded queue and bounded admission shedding</title>

        <!-- Header Ribbon -->
        <rect x="14" y="12" width="1092" height="36" fill="${subtle}" stroke="${border}" stroke-width="2" />
        <text x="28" y="35" fill="${ink}" font-family="Martian Mono, monospace" font-size="12" font-weight="700">c = 64 SIMULTANEOUS BURST AGAINST vLLM --max-num-seqs 16 (AWQ 4-BIT ON A10G)</text>
        <text x="1092" y="35" text-anchor="end" fill="${fail}" font-family="Martian Mono, monospace" font-size="11" font-weight="700">TPOT PROTECTED AT ~11.8 ms/tok</text>

        <!-- LEFT: 64-req Burst Source -->
        <rect x="18" y="68" width="128" height="316" fill="${card}" stroke="${border}" stroke-width="2" />
        <rect x="18" y="68" width="128" height="26" fill="${fail}" />
        <text x="82" y="85" text-anchor="middle" fill="#FFFFFF" font-family="Martian Mono, monospace" font-size="10.5" font-weight="700">TRAFFIC SPIKE</text>
        <text x="82" y="138" text-anchor="middle" fill="${fail}" font-family="Martian Mono, monospace" font-size="22" font-weight="700">c = 64</text>
        <text x="82" y="158" text-anchor="middle" fill="${muted}" font-family="Martian Mono, monospace" font-size="10">simultaneous</text>
        <text x="82" y="173" text-anchor="middle" fill="${muted}" font-family="Martian Mono, monospace" font-size="10">SSE requests</text>
        <line x1="34" y1="198" x2="130" y2="198" stroke="${border}" stroke-dasharray="4,3" />
        <text x="82" y="226" text-anchor="middle" fill="${ink}" font-family="Martian Mono, monospace" font-size="10" font-weight="700">4× GPU slot</text>
        <text x="82" y="242" text-anchor="middle" fill="${ink}" font-family="Martian Mono, monospace" font-size="10" font-weight="700">capacity (16)</text>
        <text x="82" y="274" text-anchor="middle" fill="${muted}" font-family="Martian Mono, monospace" font-size="9.5">1 wave = 2.35s</text>
        <text x="82" y="290" text-anchor="middle" fill="${muted}" font-family="Martian Mono, monospace" font-size="9.5">4 waves = 9.39s</text>

        <!-- TOP LANE: NAIVE UNBOUNDED PROXY -->
        <rect x="164" y="68" width="942" height="134" fill="${card}" stroke="${border}" stroke-width="2" />
        <rect x="164" y="68" width="942" height="26" fill="${failSoft}" stroke="${border}" stroke-width="2" />
        <text x="178" y="85" fill="${fail}" font-family="Martian Mono, monospace" font-size="11" font-weight="700">BASELINE · NAIVE UNBOUNDED PROXY (0 shed · 64/64 forwarded to vLLM)</text>
        <text x="1094" y="85" text-anchor="end" fill="${fail}" font-family="Martian Mono, monospace" font-size="10.5" font-weight="700">TTFT p95 = 7,469.1 ms</text>

        <line x1="146" y1="133" x2="354" y2="133" stroke="${fail}" stroke-width="2.5" />
        ${topPackets}

        <!-- Naive pass-through box -->
        <rect x="206" y="108" width="128" height="54" fill="${subtle}" stroke="${border}" stroke-width="1.5" />
        <text x="270" y="131" text-anchor="middle" fill="${ink}" font-family="Martian Mono, monospace" font-size="10" font-weight="700">Naive Proxy</text>
        <text x="270" y="147" text-anchor="middle" fill="${fail}" font-family="Martian Mono, monospace" font-size="9.5">forwards all 64</text>

        <!-- vLLM Internal Wait Queue (48 red pulsing blocks) -->
        <rect x="358" y="102" width="186" height="88" fill="${failSoft}" stroke="${fail}" stroke-width="2" />
        <text x="451" y="182" text-anchor="middle" fill="${fail}" font-family="Martian Mono, monospace" font-size="9.5" font-weight="700">vLLM Wait Q: 48 stuck</text>
        ${waitBlocks}

        <!-- Active 16 slots -->
        <rect x="562" y="102" width="96" height="88" fill="${subtle}" stroke="${border}" stroke-width="2" />
        <text x="610" y="182" text-anchor="middle" fill="${ink}" font-family="Martian Mono, monospace" font-size="9.5" font-weight="700">16 Active</text>
        ${renderActive16(578, 114, indigo)}

        <!-- Top TTFT Meter -->
        <text x="680" y="118" fill="${ink}" font-family="Martian Mono, monospace" font-size="10.5" font-weight="700">TTFT p95: 7,469.1 ms (E2E p95: 9,333.8 ms)</text>
        <rect x="680" y="126" width="242" height="22" fill="${subtle}" stroke="${border}" stroke-width="2" />
        <rect x="680" y="126" width="${badBarW}" height="22" fill="${fail}" />
        <text x="932" y="141" fill="${fail}" font-family="Martian Mono, monospace" font-size="10.5" font-weight="700">4 waves · 1,090 tok/s</text>
        <text x="680" y="170" fill="${muted}" font-family="Martian Mono, monospace" font-size="9.5">All 64 finish eventually, but interactive clients time out waiting 7.5 s.</text>

        <!-- BOTTOM LANE: BOUNDED ADMISSION GATE -->
        <rect x="164" y="216" width="942" height="176" fill="${card}" stroke="${border}" stroke-width="2" />
        <rect x="164" y="216" width="942" height="26" fill="${passSoft}" stroke="${border}" stroke-width="2" />
        <text x="178" y="233" fill="${pass}" font-family="Martian Mono, monospace" font-size="11" font-weight="700">MITIGATED · BOUNDED ADMISSION GATE (max_inflight=16, max_queue=8 · 40 shed 429)</text>
        <text x="1094" y="233" text-anchor="end" fill="${pass}" font-family="Martian Mono, monospace" font-size="10.5" font-weight="700">in-vLLM TTFT = 482.6 ms (15.5×)</text>

        <line x1="146" y1="285" x2="292" y2="285" stroke="${pass}" stroke-width="2.5" />
        ${botAdmit}

        <!-- Admission Gate Box -->
        <rect x="292" y="256" width="118" height="68" fill="${amberSoft}" stroke="${border}" stroke-width="2" />
        <text x="351" y="279" text-anchor="middle" fill="${ink}" font-family="Martian Mono, monospace" font-size="10" font-weight="700">Admission Gate</text>
        <text x="351" y="295" text-anchor="middle" fill="${ink}" font-family="Martian Mono, monospace" font-size="9.5">cap = 16 + 8</text>
        <text x="351" y="311" text-anchor="middle" fill="${pass}" font-family="Martian Mono, monospace" font-size="9.5" font-weight="700">24 OK / 40 shed</text>

        <!-- Bounded Queue (8) -->
        <rect x="424" y="256" width="84" height="68" fill="${subtle}" stroke="${amber}" stroke-width="2" />
        <text x="466" y="271" text-anchor="middle" fill="${amber}" font-family="Martian Mono, monospace" font-size="9" font-weight="700">8 Queue*</text>
        ${boundedQ}

        <!-- Active 16 slots (vLLM wait Q = 0!) -->
        <rect x="524" y="256" width="134" height="68" fill="${passSoft}" stroke="${pass}" stroke-width="2" />
        <text x="591" y="269" text-anchor="middle" fill="${pass}" font-family="Martian Mono, monospace" font-size="9" font-weight="700">16 Active · Wait Q = 0</text>
        ${renderActive16(558, 275, pass)}

        <!-- Deflected 40 HTTP 429 Shed Path -->
        <path d="M 351 324 L 351 368 L 535 368" fill="none" stroke="${fail}" stroke-width="2" stroke-dasharray="5,4" />
        ${botShed}
        <rect x="536" y="346" width="232" height="36" fill="${failSoft}" stroke="${fail}" stroke-width="2" />
        <text x="652" y="363" text-anchor="middle" fill="${fail}" font-family="Martian Mono, monospace" font-size="10" font-weight="700">40 SHED → HTTP 429 (&lt;1 ms)</text>
        <text x="652" y="376" text-anchor="middle" fill="${muted}" font-family="Martian Mono, monospace" font-size="8.8">62.5% fast-failed · prod Retry-After: 3s</text>

        <!-- Bottom TTFT Meter + Honest Disclosure -->
        <text x="680" y="271" fill="${pass}" font-family="Martian Mono, monospace" font-size="10.5" font-weight="700">In-vLLM TTFT p95: 482.6 ms (15.5× cut)</text>
        <rect x="680" y="279" width="242" height="22" fill="${subtle}" stroke="${border}" stroke-width="2" />
        <rect x="680" y="279" width="${goodBarW}" height="22" fill="${pass}" />
        <text x="932" y="294" fill="${ink}" font-family="Martian Mono, monospace" font-size="10.5" font-weight="700">882.9 tok/s</text>
        <text x="680" y="320" fill="${muted}" font-family="Martian Mono, monospace" font-size="9.3">*Honesty: 8 queued reqs waited ~2.35s behind Wave 1</text>
        <text x="680" y="335" fill="${muted}" font-family="Martian Mono, monospace" font-size="9.3">(~2.6s client-obs. TTFT p95; max_queue=0 would cap ≤483ms).</text>
        <text x="782" y="369" fill="${muted}" font-family="Martian Mono, monospace" font-size="9.2">GPU run used in-process gate; FastAPI verified in pytest.</text>

        <!-- Bottom Comparison Ribbon (max-num-seqs=64) -->
        <rect x="18" y="406" width="1088" height="28" fill="${subtle}" stroke="${border}" stroke-width="1.5" />
        <text x="30" y="424" fill="${ink}" font-family="Martian Mono, monospace" font-size="9.6" font-weight="700">
          3rd Arm (max-num-seqs=64): 64/64 OK, 1,890.5 tok/s, TTFT 1,945.9 ms — but TPOT slows 2.27× (11.75→26.72 ms). seqs=TPOT knob; gate=TTFT knob.
        </text>
      </svg>`;
  }

  function renderGpuFlowFrame() {
    const host = document.getElementById("gpu-flow-svg");
    if (!host) return;
    host.innerHTML = state.flowMode === "quant"
      ? buildFlowQuantSvg(state.flowTime)
      : buildFlowOverloadSvg(state.flowTime);
  }

  function flowTick(ts) {
    if (state.flowLastTs !== null && state.flowPlaying && state.activeArchTab === "flow") {
      const dt = Math.min((ts - state.flowLastTs) / 1000, 0.1);
      state.flowTime += dt;
      renderGpuFlowFrame();
    }
    state.flowLastTs = ts;
    if (state.flowPlaying && state.activeArchTab === "flow") {
      state.flowRafId = requestAnimationFrame(flowTick);
    } else {
      state.flowRafId = null;
    }
  }

  function ensureFlowLoop() {
    renderGpuFlowFrame();
    if (state.flowPlaying && state.activeArchTab === "flow" && !state.flowRafId) {
      state.flowLastTs = null;
      state.flowRafId = requestAnimationFrame(flowTick);
    }
  }

  /* =========================================================
     3. UTILIZATION BREAK-EVEN WORKBENCH (LOG-Y SMOOTH 1/u)
     ========================================================= */
  function renderBreakeven() {
    if (!state.results) return;
    const bfSweep32 = (state.results.sweeps?.bf16 || []).find((r) => r.concurrency === 32) || {};
    const awqSweep32 = (state.results.sweeps?.awq4 || []).find((r) => r.concurrency === 32) || {};

    const peakBf = state.blendedTokens
      ? Number(bfSweep32.total_tok_per_s || 1418.44)
      : Number(state.results.breakeven_analysis?.peak_bf16_output_tok_s || 792.93);
    const peakAwq = state.blendedTokens
      ? Number(awqSweep32.total_tok_per_s || 2996.82)
      : Number(state.results.breakeven_analysis?.peak_awq4_output_tok_s || 1675.26);

    const effHourly = state.gpuRate * state.haReplicas;
    const hosted = state.hostedRate;
    const util = state.utilPct;

    document.getElementById("val-util").textContent = `${util}%`;
    document.getElementById("val-gpu-rate").textContent = `$${state.gpuRate.toFixed(2)}/hr`;
    document.getElementById("val-hosted-rate").textContent = `$${hosted.toFixed(2)}/1M`;
    document.getElementById("be-chart-title").textContent = state.blendedTokens
      ? "$/1M Blended In+Out Tokens vs. Sustained Utilization (Log Y-Axis)"
      : "$/1M Output Tokens vs. Sustained Utilization (Log Y-Axis)";
    document.getElementById("be-monthly-cost").textContent =
      `$${Math.round(effHourly * 730).toLocaleString()}/mo (${state.haReplicas}× A10G @ $${state.gpuRate.toFixed(2)}/hr)`;

    const costAt = (peak, uPct) => (effHourly / 3600.0) * (1_000_000.0 / (peak * (uPct / 100.0)));
    const beUtil = (peak, refPrice) => ((effHourly * 1_000_000.0) / (3600.0 * peak * refPrice)) * 100.0;

    const awqNow = costAt(peakAwq, util);
    const bfNow = costAt(peakBf, util);

    // 3 Live Comparator Cards
    const comps = [
      { name: "HF Router (7B)", price: 0.2, note: "Serverless open-weight API" },
      { name: "Bedrock Llama 3.1 8B", price: 0.22, note: "Managed serverless open-weight" },
      { name: "Bedrock Claude 3 Haiku*", price: 1.25, note: "Proprietary-tier cost ref*" },
    ];
    document.getElementById("verdict-strip").innerHTML = comps
      .map((c) => {
        const uStar = beUtil(peakAwq, c.price);
        const wins = awqNow < c.price;
        const deltaPct = ((awqNow - c.price) / c.price) * 100;
        return `
          <div class="verdict-card ${wins ? "wins" : "loses"}">
            <div class="verdict-head">
              <strong style="font-size:0.84rem;">vs. ${c.name} ($${c.price.toFixed(2)})</strong>
              <span class="tag ${wins ? "tag-pass" : "tag-fail"}">${wins ? "AWQ4 WINS" : "HOSTED CHEAPER"}</span>
            </div>
            <div class="verdict-price">AWQ4 $${awqNow.toFixed(4)} <span style="font-size:0.74rem;font-weight:600;color:var(--ink-muted);">(${deltaPct >= 0 ? "+" : ""}${deltaPct.toFixed(0)}%)</span></div>
            <div class="verdict-sub">Break-even u*: <strong>${uStar > 100 ? `${uStar.toFixed(1)}% (>100%, impossible)` : `${uStar.toFixed(1)}% util`}</strong> · ${c.note}</div>
          </div>`;
      })
      .join("");

    // Sensitivity table
    const tableUtils = [10, 30, 60, 83, 90, 100];
    if (!tableUtils.includes(util)) {
      tableUtils.push(util);
      tableUtils.sort((a, b) => a - b);
    }
    document.querySelector("#breakeven-table tbody").innerHTML = tableUtils
      .map((u) => {
        const bfC = costAt(peakBf, u);
        const awqC = costAt(peakAwq, u);
        const wins = awqC < hosted;
        const isCurrent = u === util;
        return `
          <tr style="${isCurrent ? "background:var(--indigo-soft);font-weight:700;" : ""}">
            <td class="num">${u}%${isCurrent ? " ◀" : ""}</td>
            <td class="num">$${bfC.toFixed(4)}</td>
            <td class="num"><strong>$${awqC.toFixed(4)}</strong></td>
            <td class="num">$${hosted.toFixed(2)}</td>
            <td><span class="tag ${wins ? "tag-pass" : "tag-fail"}">${wins ? "AWQ4" : "Hosted"}</span></td>
          </tr>`;
      })
      .join("");

    // Smooth 48-point Log-Y 1/u SVG Chart
    const W = 620;
    const H = 290;
    const pad = { top: 28, right: 24, bottom: 40, left: 64 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    const awq100 = costAt(peakAwq, 100);
    const bf10 = costAt(peakBf, 10);
    const minY = Math.min(0.05, Math.max(0.02, awq100 * 0.72));
    const maxY = Math.max(6.0, Math.min(40.0, bf10 * 1.4));
    const logMin = Math.log10(minY);
    const logMax = Math.log10(maxY);

    const xP = (u) => pad.left + ((u - 5) / 95) * plotW;
    const yP = (c) => {
      const clamped = Math.max(minY, Math.min(maxY, c));
      return pad.top + plotH - ((Math.log10(clamped) - logMin) / (logMax - logMin)) * plotH;
    };

    const { ink, muted, border, indigo, pass, amber } = theme();

    const yTicks = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0].filter((v) => v >= minY * 0.99 && v <= maxY * 1.01);
    let grid = "";
    for (const v of yTicks) {
      const y = yP(v);
      grid += `<line x1="${pad.left}" y1="${y.toFixed(1)}" x2="${W - pad.right}" y2="${y.toFixed(1)}" stroke="${border}" opacity="0.22" stroke-dasharray="3,3" />`;
      grid += `<text x="${pad.left - 8}" y="${(y + 4).toFixed(1)}" text-anchor="end" fill="${muted}" font-family="Martian Mono, monospace" font-size="10">$${v >= 1 ? v.toFixed(0) : v.toFixed(2)}</text>`;
    }

    let xAxis = "";
    for (const u of [10, 25, 50, 75, 100]) {
      const x = xP(u);
      xAxis += `<line x1="${x.toFixed(1)}" y1="${pad.top}" x2="${x.toFixed(1)}" y2="${pad.top + plotH}" stroke="${border}" opacity="0.14" />`;
      xAxis += `<text x="${x.toFixed(1)}" y="${H - 12}" text-anchor="middle" fill="${muted}" font-family="Martian Mono, monospace" font-size="10">${u}%</text>`;
    }

    // Smooth curves (5% -> 100% step 2%)
    const bfPts = [];
    const awqPts = [];
    for (let u = 5; u <= 100; u += 2) {
      bfPts.push(`${xP(u).toFixed(1)},${yP(costAt(peakBf, u)).toFixed(1)}`);
      awqPts.push(`${xP(u).toFixed(1)},${yP(costAt(peakAwq, u)).toFixed(1)}`);
    }
    bfPts.push(`${xP(100).toFixed(1)},${yP(costAt(peakBf, 100)).toFixed(1)}`);
    awqPts.push(`${xP(100).toFixed(1)},${yP(costAt(peakAwq, 100)).toFixed(1)}`);

    // Reference lines: HF $0.20, Haiku $1.25, and selected hosted comparator
    const refLine = (price, label, color, labelSide = "left") => {
      const y = yP(price);
      const tx = labelSide === "left" ? pad.left + 6 : W - pad.right - 4;
      const anchor = labelSide === "left" ? "start" : "end";
      return `
        <line x1="${pad.left}" y1="${y.toFixed(1)}" x2="${W - pad.right}" y2="${y.toFixed(1)}" stroke="${color}" stroke-width="1.6" stroke-dasharray="6,4" />
        <text x="${tx}" y="${(y - 5).toFixed(1)}" text-anchor="${anchor}" fill="${color}" font-family="Martian Mono, monospace" font-size="9.5" font-weight="700">${label}</text>`;
    };

    let refs = refLine(1.25, "Bedrock Haiku $1.25*", muted, "right");
    refs += refLine(hosted, `Selected Hosted $${hosted.toFixed(2)}/1M`, amber, "left");

    // Break-even u* dot on AWQ4 curve
    const uStarSel = beUtil(peakAwq, hosted);
    let beMarker = "";
    if (uStarSel >= 5 && uStarSel <= 100) {
      const bx = xP(uStarSel);
      const by = yP(hosted);
      beMarker = `
        <line x1="${bx.toFixed(1)}" y1="${by.toFixed(1)}" x2="${bx.toFixed(1)}" y2="${pad.top + plotH}" stroke="${pass}" stroke-width="1.4" stroke-dasharray="3,3" />
        <circle cx="${bx.toFixed(1)}" cy="${by.toFixed(1)}" r="5.5" fill="${pass}" stroke="${ink}" stroke-width="2" />
        <text x="${Math.min(bx + 7, W - 115).toFixed(1)}" y="${(by + 16).toFixed(1)}" fill="${pass}" font-family="Martian Mono, monospace" font-size="9.5" font-weight="700">u* = ${uStarSel.toFixed(1)}%</text>`;
    }

    // Live utilization vertical cursor
    const cx = xP(util);
    const cyAwq = yP(awqNow);
    const cyBf = yP(bfNow);
    const cursor = `
      <line x1="${cx.toFixed(1)}" y1="${pad.top}" x2="${cx.toFixed(1)}" y2="${pad.top + plotH}" stroke="${ink}" stroke-width="1.8" />
      <circle cx="${cx.toFixed(1)}" cy="${cyAwq.toFixed(1)}" r="5" fill="${pass}" stroke="${ink}" stroke-width="2" />
      <rect x="${(cx - 4).toFixed(1)}" y="${(cyBf - 4).toFixed(1)}" width="8" height="8" fill="${indigo}" stroke="${ink}" stroke-width="1.8" />
      <text x="${Math.min(Math.max(cx, pad.left + 44), W - pad.right - 44).toFixed(1)}" y="${pad.top - 9}" text-anchor="middle" fill="${ink}" font-family="Martian Mono, monospace" font-size="10" font-weight="700">u=${util}% · AWQ4 $${awqNow.toFixed(3)}</text>`;

    document.getElementById("chart-breakeven").innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" role="img" aria-labelledby="be-svg-title">
        <title id="be-svg-title">Log-scale cost per million tokens versus sustained GPU utilization for BF16 and AWQ 4-bit</title>
        <rect x="${pad.left}" y="${pad.top}" width="${plotW}" height="${plotH}" fill="none" stroke="${border}" stroke-width="1.8" />
        ${grid}${xAxis}${refs}
        <polyline fill="none" stroke="${indigo}" stroke-width="2.4" stroke-dasharray="7,4" points="${bfPts.join(" ")}" />
        <polyline fill="none" stroke="${pass}" stroke-width="3" points="${awqPts.join(" ")}" />
        ${beMarker}${cursor}
        <g transform="translate(${pad.left + 8}, ${pad.top + 16})">
          <line x1="0" y1="-3" x2="18" y2="-3" stroke="${pass}" stroke-width="3" />
          <text x="24" y="0" fill="${ink}" font-family="Martian Mono, monospace" font-size="9.5" font-weight="700">AWQ 4-bit</text>
          <line x1="100" y1="-3" x2="118" y2="-3" stroke="${indigo}" stroke-width="2.4" stroke-dasharray="5,3" />
          <text x="124" y="0" fill="${ink}" font-family="Martian Mono, monospace" font-size="9.5" font-weight="700">BF16</text>
        </g>
        <text x="${pad.left + plotW / 2}" y="${H - 2}" text-anchor="middle" fill="${muted}" font-family="Martian Mono, monospace" font-size="9.5">Sustained GPU Utilization (%)</text>
      </svg>`;
  }

  /* =========================================================
     4. OVERLOAD COMPARISON BARS & TABLE (LEAD WITH MAXSEQS=64)
     ========================================================= */
  function renderOverload(results) {
    const exps = results.overload_experiments || [];
    const meta = {
      overload_burst_c64_maxseqs64: {
        name: "1. Full Headroom (max-num-seqs=64 · TPOT trade-off)",
        seqs: 64,
        ttftCls: "bar-indigo",
        tpotCls: "bar-fail",
      },
      overload_unbounded_queue_c64: {
        name: "2. Naive Unbounded Queue (max-num-seqs=16)",
        seqs: 16,
        ttftCls: "bar-fail",
        tpotCls: "bar-pass",
      },
      overload_bounded_admission_c64: {
        name: "3. Bounded Admission Cap 24* (in-vLLM TTFT)",
        seqs: 16,
        ttftCls: "bar-pass",
        tpotCls: "bar-pass",
      },
    };

    const maxTtft = Math.max(...exps.map((e) => Number(e.ttft_p95_ms || 0)), 1);
    const maxTpot = Math.max(...exps.map((e) => Number(e.tpot_p50_ms || 0)), 1);

    document.getElementById("overload-bars-ttft").innerHTML = exps
      .map((e) => {
        const m = meta[e.scenario] || { name: e.scenario, ttftCls: "bar-indigo" };
        const pct = Math.max(8, (Number(e.ttft_p95_ms) / maxTtft) * 100);
        return `
          <div class="bar-row">
            <div class="bar-meta">
              <span>${m.name}</span>
              <span class="mono">${fmt(e.ttft_p95_ms, 1)} ms</span>
            </div>
            <div class="bar-track">
              <div class="bar-fill ${m.ttftCls}" style="width:${pct.toFixed(1)}%">${fmt(e.ttft_p95_ms, 0)} ms</div>
            </div>
          </div>`;
      })
      .join("");

    document.getElementById("overload-bars-tpot").innerHTML = exps
      .map((e) => {
        const m = meta[e.scenario] || { name: e.scenario, tpotCls: "bar-pass" };
        const pct = Math.max(15, (Number(e.tpot_p50_ms) / maxTpot) * 100);
        return `
          <div class="bar-row">
            <div class="bar-meta">
              <span>${m.name}</span>
              <span class="mono">${fmt(e.tpot_p50_ms, 2)} ms/tok (${fmt(1000 / Number(e.tpot_p50_ms), 0)} tok/s/user)</span>
            </div>
            <div class="bar-track">
              <div class="bar-fill ${m.tpotCls}" style="width:${pct.toFixed(1)}%">${fmt(e.tpot_p50_ms, 2)} ms</div>
            </div>
          </div>`;
      })
      .join("");

    document.querySelector("#overload-table tbody").innerHTML = exps
      .map((e) => {
        const m = meta[e.scenario] || { name: e.scenario, seqs: 16 };
        return `
          <tr>
            <td><strong>${m.name}</strong></td>
            <td class="num">${m.seqs}</td>
            <td class="num">${e.requests_ok} / <span class="${e.requests_shed > 0 ? "tag tag-fail" : ""}">${e.requests_shed}</span></td>
            <td class="num"><strong>${fmt(e.output_tok_per_s, 1)}</strong></td>
            <td class="num">${fmt(e.tpot_p50_ms, 2)} ms</td>
            <td class="num">${fmt(e.ttft_p50_ms, 1)} / <strong>${fmt(e.ttft_p95_ms, 1)} ms</strong></td>
            <td class="num">${fmt(e.e2e_p95_ms, 1)} ms</td>
            <td class="num">${e.telemetry?.peak_waiting_reqs ?? 0}</td>
          </tr>`;
      })
      .join("");
  }

  /* =========================================================
     5. CONCURRENCY SWEEP DUAL CHARTS & VRAM BARS
     ========================================================= */
  function renderDualLineChart(containerId, bf16Rows, awqRows, yField, yUnit, titleText) {
    const el = document.getElementById(containerId);
    const W = 560;
    const H = 265;
    const pad = { top: 28, right: 26, bottom: 40, left: 62 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    const concList = Array.from(
      new Set([...bf16Rows.map((r) => r.concurrency), ...awqRows.map((r) => r.concurrency)])
    ).sort((a, b) => a - b);

    const allVals = [...bf16Rows, ...awqRows].map((r) => Number(r[yField] || 0));
    const maxY = Math.max(...allVals, 1) * 1.18;

    const xPos = (c) => {
      const idx = concList.indexOf(c);
      if (concList.length <= 1) return pad.left + plotW / 2;
      return pad.left + (idx / (concList.length - 1)) * plotW;
    };
    const yPos = (v) => pad.top + plotH - (v / maxY) * plotH;

    const { ink, muted, border, indigo, pass } = theme();

    let grid = "";
    for (let i = 0; i <= 4; i++) {
      const val = (maxY * i) / 4;
      const y = yPos(val);
      grid += `<line x1="${pad.left}" y1="${y.toFixed(1)}" x2="${W - pad.right}" y2="${y.toFixed(1)}" stroke="${border}" opacity="0.2" stroke-dasharray="3,3" />`;
      grid += `<text x="${pad.left - 8}" y="${(y + 4).toFixed(1)}" text-anchor="end" fill="${muted}" font-family="Martian Mono, monospace" font-size="10">${fmt(val, val >= 100 ? 0 : 1)}</text>`;
    }

    let xTicks = "";
    for (const c of concList) {
      const x = xPos(c);
      xTicks += `<text x="${x.toFixed(1)}" y="${H - 14}" text-anchor="middle" fill="${muted}" font-family="Martian Mono, monospace" font-size="10.5">c=${c}</text>`;
    }

    const drawSeries = (rows, color, isAwq) => {
      if (!rows.length) return "";
      const pts = rows.map((r) => `${xPos(r.concurrency).toFixed(1)},${yPos(Number(r[yField] || 0)).toFixed(1)}`).join(" ");
      let out = `<polyline fill="none" stroke="${color}" stroke-width="${isAwq ? 3 : 2.4}" ${isAwq ? "" : 'stroke-dasharray="7,4"'} points="${pts}" />`;
      for (const r of rows) {
        const x = xPos(r.concurrency);
        const v = Number(r[yField] || 0);
        const y = yPos(v);
        if (isAwq) {
          out += `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="4.6" fill="${color}" stroke="${ink}" stroke-width="1.5" />`;
        } else {
          out += `<rect x="${(x - 4).toFixed(1)}" y="${(y - 4).toFixed(1)}" width="8" height="8" fill="${color}" stroke="${ink}" stroke-width="1.5" />`;
        }
        const dy = isAwq ? -10 : 17;
        out += `<text x="${x.toFixed(1)}" y="${(y + dy).toFixed(1)}" text-anchor="middle" fill="${color}" font-family="Martian Mono, monospace" font-size="9.8" font-weight="700">${fmt(v, v >= 100 ? 0 : 1)}</text>`;
      }
      return out;
    };

    el.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${titleText}">
        <title>${titleText}</title>
        <rect x="${pad.left}" y="${pad.top}" width="${plotW}" height="${plotH}" fill="none" stroke="${border}" stroke-width="1.8" />
        <g transform="translate(${pad.left}, 15)">
          <circle cx="4" cy="-3" r="4" fill="${pass}" stroke="${ink}" stroke-width="1.2" />
          <text x="13" y="0" fill="${ink}" font-family="Martian Mono, monospace" font-size="10" font-weight="700">AWQ 4-bit</text>
          <rect x="96" y="-7" width="8" height="8" fill="${indigo}" stroke="${ink}" stroke-width="1.2" />
          <text x="109" y="0" fill="${ink}" font-family="Martian Mono, monospace" font-size="10" font-weight="700">BF16</text>
          <text x="${plotW}" y="0" text-anchor="end" fill="${muted}" font-family="Martian Mono, monospace" font-size="10">${yUnit}</text>
        </g>
        ${grid}${xTicks}${drawSeries(bf16Rows, indigo, false)}${drawSeries(awqRows, pass, true)}
      </svg>`;
  }

  function renderVramBars(results) {
    const bf = results.servers?.bf16 || {};
    const awq = results.servers?.awq4 || {};
    const budget = 20.24;

    const makeRow = (label, wt, kv, kvTok, seqs, wtCls, kvCls) => {
      const wtPct = (wt / budget) * 100;
      const kvPct = (kv / budget) * 100;
      const ovGib = Math.max(0, budget - wt - kv);
      return `
        <div class="bar-row">
          <div class="bar-meta">
            <span>${label}</span>
            <span class="mono">${fmt(wt, 2)} GiB weights + ${fmt(kv, 2)} GiB KV (${kvTok.toLocaleString()} tok · ${seqs} full-2k seqs) + ~${fmt(ovGib, 2)} GiB CUDA</span>
          </div>
          <div class="bar-track">
            <div class="bar-fill ${wtCls}" style="width:${wtPct.toFixed(1)}%">${fmt(wt, 2)} GiB Wts</div>
            <div class="bar-fill ${kvCls}" style="width:${kvPct.toFixed(1)}%">+${fmt(kv, 2)} GiB KV</div>
          </div>
        </div>`;
    };

    document.getElementById("vram-bars").innerHTML =
      makeRow("BF16 Baseline (Qwen2.5-7B-Instruct)", Number(bf.model_weights_gib || 14.28), Number(bf.kv_cache_gib || 4.69), Number(bf.kv_cache_tokens || 82944), Math.floor(Number(bf.kv_cache_tokens || 82944) / 2048), "bar-indigo", "bar-kv-bf16") +
      makeRow("AWQ 4-bit (Qwen2.5-7B-Instruct-AWQ)", Number(awq.model_weights_gib || 5.28), Number(awq.kv_cache_gib || 13.61), Number(awq.kv_cache_tokens || 250880), Math.floor(Number(awq.kv_cache_tokens || 250880) / 2048), "bar-pass", "bar-kv-awq4");
  }

  function renderSweep(results) {
    const bfRows = results.sweeps?.bf16 || [];
    const awqRows = results.sweeps?.awq4 || [];

    renderDualLineChart("chart-throughput", bfRows, awqRows, "output_tok_per_s", "output tok/s", "Aggregate output throughput across concurrency 1 to 32");
    document.getElementById("latency-chart-title").textContent = LAT_LABELS[state.latMetric];
    renderDualLineChart("chart-latency", bfRows, awqRows, state.latMetric, "ms (lower is better)", LAT_LABELS[state.latMetric]);
    renderVramBars(results);

    const combined = [...bfRows, ...awqRows].sort((a, b) => a.concurrency - b.concurrency || a.config_id.localeCompare(b.config_id));
    document.querySelector("#sweep-table tbody").innerHTML = combined
      .map((row) => `
        <tr>
          <td><span class="tag ${row.config_id === "bf16" ? "tag-indigo" : "tag-pass"}">${row.config_id}</span></td>
          <td class="num">${row.concurrency}</td>
          <td class="num">${row.requests_ok}/${row.requests_total}</td>
          <td class="num"><strong>${fmt(row.output_tok_per_s, 1)}</strong></td>
          <td class="num">${fmt(row.total_tok_per_s, 1)}</td>
          <td class="num">${fmt(row.ttft_p50_ms, 1)} / ${fmt(row.ttft_p95_ms, 1)}</td>
          <td class="num">${fmt(row.tpot_p50_ms, 2)} / ${fmt(row.tpot_p95_ms, 2)}</td>
          <td class="num">${fmt(row.e2e_p95_ms, 1)}</td>
          <td class="num">${fmt(row.telemetry?.peak_vram_mb, 0)} MB</td>
          <td class="num">${fmt(row.telemetry?.peak_kv_cache_pct, 1)}%</td>
          <td class="num">$${Number(row.cost_per_1m_output_tokens_usd_100pct_util || 0).toFixed(4)}</td>
        </tr>`)
      .join("");
  }

  /* =========================================================
     6. 472-TRACE INSPECTOR (EXPLICIT COUNT, NO SILENT CAP)
     ========================================================= */
  function populateTraceFilters() {
    const cfgs = Array.from(new Set(state.traces.map((t) => t.config_id))).sort();
    const scens = Array.from(new Set(state.traces.map((t) => t.scenario))).sort();
    const concs = Array.from(new Set(state.traces.map((t) => t.concurrency))).sort((a, b) => a - b);

    const fill = (id, vals) => {
      const sel = document.getElementById(id);
      for (const v of vals) {
        const opt = document.createElement("option");
        opt.value = String(v);
        opt.textContent = String(v);
        sel.appendChild(opt);
      }
    };
    fill("filter-config", cfgs);
    fill("filter-scenario", scens);
    fill("filter-conc", concs);
  }

  function renderTraces() {
    const fCfg = document.getElementById("filter-config").value;
    const fScen = document.getElementById("filter-scenario").value;
    const fConc = document.getElementById("filter-conc").value;

    const filtered = state.traces.filter((t) => {
      if (fCfg && t.config_id !== fCfg) return false;
      if (fScen && t.scenario !== fScen) return false;
      if (fConc && String(t.concurrency) !== fConc) return false;
      return true;
    });

    const gpuTotal = state.traces.filter((t) => !t.shed).length;
    const shedTotal = state.traces.filter((t) => t.shed).length;
    const slice = state.showAllTraces ? filtered : filtered.slice(0, 60);

    document.getElementById("trace-count-readout").textContent =
      `Showing ${slice.length} of ${filtered.length} matching traces (${state.traces.length} total: ${gpuTotal} A10G GPU requests + ${shedTotal} in-process 429 sheds)`;

    const showBtn = document.getElementById("trace-show-all");
    showBtn.textContent = state.showAllTraces ? "Show First 60" : `Show All ${filtered.length}`;
    showBtn.setAttribute("aria-pressed", String(state.showAllTraces));

    document.querySelector("#traces-table tbody").innerHTML = slice
      .map((t) => `
        <tr>
          <td><span class="tag ${t.config_id === "bf16" ? "tag-indigo" : "tag-pass"}">${t.config_id}</span></td>
          <td class="mono">${t.scenario}</td>
          <td class="num">${t.concurrency}</td>
          <td class="mono">${t.prompt_id}</td>
          <td class="num">${t.shed ? '<span class="tag tag-fail">429 shed</span>' : t.status_code}</td>
          <td class="num">${t.prompt_tokens}</td>
          <td class="num">${t.completion_tokens}</td>
          <td class="num">${fmt(t.ttft_ms, 1)}</td>
          <td class="num">${fmt(t.tpot_ms, 2)}</td>
          <td class="num">${fmt(t.itl_p95_ms, 2)}</td>
          <td class="num">${fmt(t.e2e_ms, 1)}</td>
        </tr>`)
      .join("");
  }

  function renderAll() {
    if (!state.results) return;
    renderGpuFlowFrame();
    renderBreakeven();
    renderOverload(state.results);
    renderSweep(state.results);
    renderTraces();
  }

  /* =========================================================
     7. WIRE INTERACTIONS & INIT
     ========================================================= */
  function wireControls() {
    // Theme toggle (Light-first Warm Paper default)
    document.getElementById("theme-toggle").addEventListener("click", (ev) => {
      const root = document.documentElement;
      const isDark = root.getAttribute("data-theme") === "dark";
      const next = isDark ? "light" : "dark";
      root.setAttribute("data-theme", next);
      ev.currentTarget.textContent = next === "dark" ? "Light Mode" : "Dark Mode";
      ev.currentTarget.setAttribute("aria-pressed", String(next === "dark"));
      refreshThemeCache();
      renderAll();
    });

    // §02 Tabs (Animated Flow vs Excalidraw)
    const tabFlow = document.getElementById("tab-flow");
    const tabExcal = document.getElementById("tab-excal");
    const panelFlow = document.getElementById("panel-flow");
    const panelExcal = document.getElementById("panel-excal");
    const flowPlayCtrls = document.getElementById("flow-play-controls");
    const excalCtrls = document.getElementById("excal-controls");

    const switchArchTab = (tab) => {
      state.activeArchTab = tab;
      const isFlow = tab === "flow";
      tabFlow.classList.toggle("active", isFlow);
      tabFlow.setAttribute("aria-selected", String(isFlow));
      tabExcal.classList.toggle("active", !isFlow);
      tabExcal.setAttribute("aria-selected", String(!isFlow));
      panelFlow.classList.toggle("hidden", !isFlow);
      panelExcal.classList.toggle("hidden", isFlow);
      flowPlayCtrls.classList.toggle("hidden", !isFlow);
      excalCtrls.classList.toggle("hidden", isFlow);
      if (isFlow) ensureFlowLoop();
    };
    tabFlow.addEventListener("click", () => switchArchTab("flow"));
    tabExcal.addEventListener("click", () => switchArchTab("excal"));

    // Flow Play / Pause & Mode Switcher
    const playBtn = document.getElementById("flow-toggle-play");
    playBtn.textContent = state.flowPlaying ? "Pause Flow" : "Play Flow";
    playBtn.setAttribute("aria-pressed", String(state.flowPlaying));
    playBtn.addEventListener("click", () => {
      state.flowPlaying = !state.flowPlaying;
      playBtn.textContent = state.flowPlaying ? "Pause Flow" : "Play Flow";
      playBtn.setAttribute("aria-pressed", String(state.flowPlaying));
      ensureFlowLoop();
    });

    const btnQuant = document.getElementById("mode-quant");
    const btnOverload = document.getElementById("mode-overload");
    const setFlowMode = (mode) => {
      state.flowMode = mode;
      state.flowTime = 0;
      const isQuant = mode === "quant";
      btnQuant.classList.toggle("active", isQuant);
      btnQuant.setAttribute("aria-pressed", String(isQuant));
      btnOverload.classList.toggle("active", !isQuant);
      btnOverload.setAttribute("aria-pressed", String(!isQuant));
      document.getElementById("flow-status-readout").textContent = isQuant
        ? "A10G Budget: 0.90 × 23,028 MiB = 20.24 GiB · 600 GB/s GDDR6"
        : "c=64 Saturation vs max-num-seqs=16 · 1 wave ≈ 2.35 s";
      ensureFlowLoop();
    };
    btnQuant.addEventListener("click", () => setFlowMode("quant"));
    btnOverload.addEventListener("click", () => setFlowMode("overload"));

    // Excalidraw Zoom
    const img = document.getElementById("diagram-img");
    const zoomReset = document.getElementById("zoom-reset");
    const applyZoom = (val) => {
      state.excalZoom = Math.min(2.2, Math.max(0.6, val));
      img.style.transform = `scale(${state.excalZoom.toFixed(2)})`;
      zoomReset.textContent = `${Math.round(state.excalZoom * 100)}%`;
    };
    document.getElementById("zoom-out").addEventListener("click", () => applyZoom(state.excalZoom - 0.15));
    document.getElementById("zoom-in").addEventListener("click", () => applyZoom(state.excalZoom + 0.15));
    zoomReset.addEventListener("click", () => applyZoom(1.0));

    // Break-even sliders & presets
    const utilSlider = document.getElementById("input-util");
    const gpuSlider = document.getElementById("input-gpu-rate");
    const hostSlider = document.getElementById("input-hosted-rate");

    utilSlider.addEventListener("input", () => {
      state.utilPct = Number(utilSlider.value);
      renderBreakeven();
    });
    gpuSlider.addEventListener("input", () => {
      state.gpuRate = Number(gpuSlider.value);
      renderBreakeven();
    });
    hostSlider.addEventListener("input", () => {
      state.hostedRate = Number(hostSlider.value);
      renderBreakeven();
    });

    document.querySelectorAll("[data-util]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.utilPct = Number(btn.dataset.util);
        utilSlider.value = String(state.utilPct);
        renderBreakeven();
      });
    });
    document.querySelectorAll("[data-gpu-rate]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.gpuRate = Number(btn.dataset.gpuRate);
        gpuSlider.value = String(state.gpuRate);
        renderBreakeven();
      });
    });
    document.querySelectorAll("[data-hosted-rate]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.hostedRate = Number(btn.dataset.hostedRate);
        hostSlider.value = String(state.hostedRate);
        renderBreakeven();
      });
    });

    document.getElementById("toggle-basis").addEventListener("click", (ev) => {
      state.blendedTokens = !state.blendedTokens;
      ev.currentTarget.textContent = state.blendedTokens ? "Basis: Blended In+Out" : "Basis: Output-Only";
      ev.currentTarget.setAttribute("aria-pressed", String(state.blendedTokens));
      renderBreakeven();
    });

    document.getElementById("toggle-ha").addEventListener("click", (ev) => {
      state.haReplicas = state.haReplicas === 1 ? 2 : 1;
      ev.currentTarget.textContent = state.haReplicas === 2 ? "Replicas: 2× N+1 HA" : "Replicas: 1× Single GPU";
      ev.currentTarget.setAttribute("aria-pressed", String(state.haReplicas === 2));
      renderBreakeven();
    });

    // Latency metric toggle
    document.querySelectorAll("[data-lat-metric]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-lat-metric]").forEach((b) => {
          b.classList.remove("active");
          b.setAttribute("aria-pressed", "false");
        });
        btn.classList.add("active");
        btn.setAttribute("aria-pressed", "true");
        state.latMetric = btn.dataset.latMetric;
        if (state.results) renderSweep(state.results);
      });
    });

    // Trace filters & show all
    ["filter-config", "filter-scenario", "filter-conc"].forEach((id) => {
      document.getElementById(id).addEventListener("change", renderTraces);
    });
    document.getElementById("trace-show-all").addEventListener("click", () => {
      state.showAllTraces = !state.showAllTraces;
      renderTraces();
    });
  }

  async function init() {
    refreshThemeCache();
    wireControls();
    animateKpis();
    ensureFlowLoop();
    try {
      state.results = await loadJsonStaticFirst("./data/results.json", "/api/results");
      const rawTraces = await loadJsonStaticFirst("./data/traces.json", "/api/traces?limit=1000");
      state.traces = Array.isArray(rawTraces) ? rawTraces : rawTraces.traces || [];
      populateTraceFilters();
      renderAll();
      ensureFlowLoop();
    } catch (err) {
      const pill = document.getElementById("runtime-pill");
      if (pill) pill.textContent = `Data load error: ${err.message}`;
    }
  }

  init();
})();
