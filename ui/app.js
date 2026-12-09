(() => {
  const state = {
    results: null,
    traces: [],
    latMetric: "ttft_p95_ms",
    gpuRate: 1.0,
    hostedRate: 0.2,
  };

  const LAT_LABELS = {
    ttft_p95_ms: "TTFT p95 Latency (ms)",
    ttft_p50_ms: "TTFT p50 Latency (ms)",
    tpot_p50_ms: "TPOT / Inter-Token Latency p50 (ms)",
    e2e_p95_ms: "End-to-End Request Latency p95 (ms)",
  };

  async function fetchJsonWithFallback(primaryUrl, fallbackUrl) {
    try {
      const r = await fetch(primaryUrl);
      if (r.ok) return await r.json();
    } catch (_) {
      // Static file mode fallback
    }
    const r2 = await fetch(fallbackUrl);
    if (!r2.ok) throw new Error(`Failed loading ${fallbackUrl}: ${r2.status}`);
    return await r2.json();
  }

  function cssVar(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  function fmt(num, digits = 1) {
    if (num === null || num === undefined || Number.isNaN(Number(num))) return "—";
    return Number(num).toFixed(digits);
  }

  function renderDualLineChart(containerId, bf16Rows, awqRows, yField, yUnit) {
    const el = document.getElementById(containerId);
    const W = 580;
    const H = 250;
    const pad = { top: 26, right: 26, bottom: 38, left: 60 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    const concList = Array.from(
      new Set([...bf16Rows.map((r) => r.concurrency), ...awqRows.map((r) => r.concurrency)])
    ).sort((a, b) => a - b);

    const allVals = [...bf16Rows, ...awqRows].map((r) => Number(r[yField] || 0));
    const maxY = Math.max(...allVals, 1) * 1.15;

    const xPos = (c) => {
      const idx = concList.indexOf(c);
      if (concList.length <= 1) return pad.left + plotW / 2;
      return pad.left + (idx / (concList.length - 1)) * plotW;
    };
    const yPos = (v) => pad.top + plotH - (v / maxY) * plotH;

    const gridColor = cssVar("--border");
    const muted = cssVar("--muted");
    const cBf16 = cssVar("--bf16");
    const cAwq = cssVar("--awq4");

    let grid = "";
    for (let i = 0; i <= 4; i++) {
      const val = (maxY * i) / 4;
      const y = yPos(val);
      grid += `<line x1="${pad.left}" y1="${y}" x2="${W - pad.right}" y2="${y}" stroke="${gridColor}" stroke-dasharray="3,3" />`;
      grid += `<text x="${pad.left - 8}" y="${y + 4}" text-anchor="end" fill="${muted}" font-size="11" font-family="monospace">${fmt(val, val >= 100 ? 0 : 1)}</text>`;
    }

    let xTicks = "";
    for (const c of concList) {
      const x = xPos(c);
      xTicks += `<text x="${x}" y="${H - 12}" text-anchor="middle" fill="${muted}" font-size="11" font-family="monospace">c=${c}</text>`;
    }

    const makeSeries = (rows, color, dyLabel) => {
      if (!rows.length) return "";
      const pts = rows.map((r) => `${xPos(r.concurrency)},${yPos(Number(r[yField] || 0))}`).join(" ");
      let out = `<polyline fill="none" stroke="${color}" stroke-width="2.5" points="${pts}" />`;
      for (const r of rows) {
        const x = xPos(r.concurrency);
        const v = Number(r[yField] || 0);
        const y = yPos(v);
        out += `<circle cx="${x}" cy="${y}" r="4.2" fill="${color}" />`;
        out += `<text x="${x}" y="${y + dyLabel}" text-anchor="middle" fill="${color}" font-size="10.5" font-family="monospace">${fmt(v, v >= 100 ? 0 : 1)}</text>`;
      }
      return out;
    };

    const legend = `
      <g transform="translate(${pad.left}, 14)">
        <circle cx="0" cy="-3" r="4" fill="${cBf16}" />
        <text x="8" y="0" fill="${muted}" font-size="11" font-family="monospace">BF16 Baseline</text>
        <circle cx="122" cy="-3" r="4" fill="${cAwq}" />
        <text x="130" y="0" fill="${muted}" font-size="11" font-family="monospace">AWQ 4-bit (Marlin)</text>
        <text x="${plotW}" y="0" text-anchor="end" fill="${muted}" font-size="11" font-family="monospace">${yUnit}</text>
      </g>`;

    el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${yUnit} chart">${legend}${grid}${xTicks}${makeSeries(bf16Rows, cBf16, -9)}${makeSeries(awqRows, cAwq, 16)}</svg>`;
  }

  function renderVramChart(results) {
    const el = document.getElementById("chart-vram");
    const bf = results.servers?.bf16 || {};
    const awq = results.servers?.awq4 || {};
    const totalGb = (results.hardware?.vram_total_mb || 24576) / 1024.0;

    const bfW = Number(bf.model_weights_gib || 0);
    const awqW = Number(awq.model_weights_gib || 0);
    const bfKv = Number(bf.kv_cache_gib || 0);
    const awqKv = Number(awq.kv_cache_gib || 0);

    const W = 560;
    const H = 180;
    const barW = 360;
    const left = 135;
    const muted = cssVar("--muted");
    const cBf16 = cssVar("--bf16");
    const cAwq = cssVar("--awq4");
    const border = cssVar("--border");

    const row = (label, y, weights, kv, color) => {
      const wPx = Math.max(0, (weights / totalGb) * barW);
      const kvPx = Math.max(0, (kv / totalGb) * barW);
      return `
        <text x="${left - 12}" y="${y + 20}" text-anchor="end" fill="${muted}" font-size="12" font-family="monospace">${label}</text>
        <rect x="${left}" y="${y}" width="${barW}" height="30" rx="5" fill="none" stroke="${border}" />
        <rect x="${left}" y="${y}" width="${wPx}" height="30" rx="5" fill="${color}" opacity="0.9" />
        <rect x="${left + wPx}" y="${y}" width="${kvPx}" height="30" rx="3" fill="${color}" opacity="0.32" />
        <text x="${left + 8}" y="${y + 19}" fill="#fff" font-size="11" font-family="monospace">${fmt(weights, 2)} GiB wts</text>
        <text x="${left + wPx + kvPx + 8}" y="${y + 19}" fill="${muted}" font-size="11" font-family="monospace">+${fmt(kv, 2)} GiB KV</text>
      `;
    };

    el.innerHTML = `<svg viewBox="0 0 ${W} ${H}">
      <text x="${left}" y="20" fill="${muted}" font-size="11" font-family="monospace">Solid = Model Weights (GiB) · Shaded = Available PagedAttention KV Cache (out of ${fmt(totalGb, 0)} GiB GPU)</text>
      ${row("BF16 7B", 42, bfW, bfKv, cBf16)}
      ${row("AWQ 4-bit 7B", 104, awqW, awqKv, cAwq)}
    </svg>`;

    const kvGrid = document.getElementById("kv-compare-grid");
    const bfTok = bf.kv_cache_tokens || 0;
    const awqTok = awq.kv_cache_tokens || 0;
    const kvRatio = bfTok > 0 ? awqTok / bfTok : 0;
    const wtSaved = bfW > 0 ? ((bfW - awqW) / bfW) * 100 : 0;
    kvGrid.innerHTML = `
      <div class="kv-stat">
        <div class="kpi-label">Model Weight Savings (BF16 → AWQ4)</div>
        <div class="mono" style="font-size:18px;font-weight:700;color:var(--awq4)">-${fmt(bfW - awqW, 2)} GiB (${fmt(wtSaved, 1)}%)</div>
        <div class="kpi-sub">${fmt(bfW, 2)} GiB → ${fmt(awqW, 2)} GiB</div>
      </div>
      <div class="kv-stat">
        <div class="kpi-label">PagedAttention KV Token Capacity</div>
        <div class="mono" style="font-size:18px;font-weight:700;color:var(--awq4)">${fmt(kvRatio, 2)}× headroom</div>
        <div class="kpi-sub">${bfTok.toLocaleString()} → ${awqTok.toLocaleString()} tokens</div>
      </div>
    `;
  }

  function renderOverload(results) {
    const exps = results.overload_experiments || [];
    const tbody = document.querySelector("#overload-table tbody");
    const labels = {
      overload_burst_c64_maxseqs64: "AWQ4 burst (max-num-seqs=64)",
      overload_unbounded_queue_c64: "Baseline: Unbounded queue (seqs=16)",
      overload_bounded_admission_c64: "Bounded Admission Gate (24 cap, 429)",
    };

    tbody.innerHTML = exps
      .map(
        (e) => `
      <tr>
        <td>${labels[e.scenario] || e.scenario}</td>
        <td class="num">${e.requests_ok} / <span class="${e.requests_shed > 0 ? "pill pill-shed" : ""}">${e.requests_shed}</span></td>
        <td class="num">${fmt(e.ttft_p50_ms, 1)} ms</td>
        <td class="num"><strong>${fmt(e.ttft_p95_ms, 1)} ms</strong></td>
        <td class="num">${fmt(e.e2e_p95_ms, 1)} ms</td>
        <td class="num">${e.telemetry?.peak_waiting_reqs ?? 0}</td>
      </tr>`
      )
      .join("");

    const el = document.getElementById("chart-overload");
    const W = 540;
    const H = 165;
    const left = 195;
    const maxW = 280;
    const maxTtft = Math.max(...exps.map((e) => Number(e.ttft_p95_ms || 0)), 1);
    const muted = cssVar("--muted");

    const colors = [cssVar("--accent"), cssVar("--danger"), cssVar("--awq4")];
    const bars = exps
      .map((e, i) => {
        const y = 32 + i * 42;
        const w = Math.max(4, (Number(e.ttft_p95_ms || 0) / maxTtft) * maxW);
        const shortName =
          e.scenario === "overload_unbounded_queue_c64"
            ? "Unbounded Queue (seqs=16)"
            : e.scenario === "overload_bounded_admission_c64"
            ? "Bounded Gate (429 shed)"
            : "Full Headroom (seqs=64)";
        return `
          <text x="${left - 10}" y="${y + 18}" text-anchor="end" fill="${muted}" font-size="11.5" font-family="monospace">${shortName}</text>
          <rect x="${left}" y="${y}" width="${w}" height="26" rx="5" fill="${colors[i % colors.length]}" />
          <text x="${left + w + 8}" y="${y + 17}" fill="${cssVar("--text")}" font-size="11.5" font-family="monospace">${fmt(e.ttft_p95_ms, 0)} ms</text>
        `;
      })
      .join("");

    el.innerHTML = `<svg viewBox="0 0 ${W} ${H}">
      <text x="${left}" y="18" fill="${muted}" font-size="11" font-family="monospace">Admitted TTFT p95 (ms) under c = 64 simultaneous burst (lower is better)</text>
      ${bars}
    </svg>`;
  }

  function renderBreakeven() {
    if (!state.results) return;
    const peakBf = Number(state.results.breakeven_analysis?.peak_bf16_output_tok_s || 1);
    const peakAwq = Number(state.results.breakeven_analysis?.peak_awq4_output_tok_s || 1);
    const gpuHr = state.gpuRate;
    const hosted = state.hostedRate;

    document.getElementById("val-gpu-rate").textContent = `$${gpuHr.toFixed(2)}/hr`;
    document.getElementById("val-hosted-rate").textContent = `$${hosted.toFixed(2)}/1M`;

    const calcCost = (peak, utilPct) => (gpuHr / 3600.0) * (1_000_000.0 / (peak * (utilPct / 100.0)));
    const calcBeUtil = (peak) => ((gpuHr * 1_000_000.0) / (3600.0 * peak * hosted)) * 100.0;

    const beBf = calcBeUtil(peakBf);
    const beAwq = calcBeUtil(peakAwq);

    document.getElementById("breakeven-callout").innerHTML = `
      <div class="kpi-label">Minimum Sustained Utilization to Beat $${hosted.toFixed(2)}/1M Hosted API</div>
      <div class="mono" style="font-size:15px;">
        <span style="color:var(--awq4);font-weight:700;">AWQ 4-bit: ${beAwq > 100 ? ">100% (hosted cheaper)" : fmt(beAwq, 1) + "% util"}</span>
      </div>
      <div class="mono" style="font-size:13px;color:var(--bf16);">
        BF16 Baseline: ${beBf > 100 ? ">100% (hosted cheaper)" : fmt(beBf, 1) + "% util"}
      </div>
      <div class="kpi-sub">Monthly 24/7 GPU cost: $${fmt(gpuHr * 730, 0)}/mo</div>
    `;

    const utils = [10, 30, 60, 90, 100];
    const tbody = document.querySelector("#breakeven-table tbody");
    tbody.innerHTML = utils
      .map((u) => {
        const bfCost = calcCost(peakBf, u);
        const awqCost = calcCost(peakAwq, u);
        const winner = awqCost < hosted ? '<span class="pill pill-awq4">Self-hosted AWQ4</span>' : '<span class="pill pill-bf16">Hosted API</span>';
        return `
          <tr>
            <td class="num">${u}%</td>
            <td class="num">${fmt(peakBf * (u / 100), 1)}</td>
            <td class="num">${fmt(peakAwq * (u / 100), 1)}</td>
            <td class="num">$${bfCost.toFixed(4)}</td>
            <td class="num"><strong>$${awqCost.toFixed(4)}</strong></td>
            <td class="num">$${hosted.toFixed(4)}</td>
            <td>${winner}</td>
          </tr>`;
      })
      .join("");

    // SVG cost curve
    const el = document.getElementById("chart-breakeven");
    const W = 540;
    const H = 250;
    const pad = { top: 24, right: 24, bottom: 38, left: 62 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    const bfPts = utils.map((u) => ({ u, c: calcCost(peakBf, u) }));
    const awqPts = utils.map((u) => ({ u, c: calcCost(peakAwq, u) }));
    const maxC = Math.min(Math.max(...bfPts.map((p) => p.c), hosted * 1.4, 0.5), 10.0);

    const xP = (u) => pad.left + ((u - 10) / 90) * plotW;
    const yP = (c) => pad.top + plotH - (Math.min(c, maxC) / maxC) * plotH;

    const gridColor = cssVar("--border");
    const muted = cssVar("--muted");
    const cBf = cssVar("--bf16");
    const cAwq = cssVar("--awq4");
    const cHost = cssVar("--warn");

    let grid = "";
    for (let i = 0; i <= 4; i++) {
      const v = (maxC * i) / 4;
      const y = yP(v);
      grid += `<line x1="${pad.left}" y1="${y}" x2="${W - pad.right}" y2="${y}" stroke="${gridColor}" stroke-dasharray="3,3" />`;
      grid += `<text x="${pad.left - 8}" y="${y + 4}" text-anchor="end" fill="${muted}" font-size="11" font-family="monospace">$${v.toFixed(2)}</text>`;
    }
    const xTicks = utils
      .map((u) => `<text x="${xP(u)}" y="${H - 12}" text-anchor="middle" fill="${muted}" font-size="11" font-family="monospace">${u}%</text>`)
      .join("");

    const yHost = yP(hosted);
    const hostLine = `
      <line x1="${pad.left}" y1="${yHost}" x2="${W - pad.right}" y2="${yHost}" stroke="${cHost}" stroke-width="2" stroke-dasharray="6,4" />
      <text x="${W - pad.right}" y="${yHost - 6}" text-anchor="end" fill="${cHost}" font-size="11" font-family="monospace">Hosted API ($${hosted.toFixed(2)}/1M)</text>
    `;

    const poly = (pts, color) =>
      `<polyline fill="none" stroke="${color}" stroke-width="2.5" points="${pts.map((p) => `${xP(p.u)},${yP(p.c)}`).join(" ")}" />` +
      pts.map((p) => `<circle cx="${xP(p.u)}" cy="${yP(p.c)}" r="4" fill="${color}" />`).join("");

    el.innerHTML = `<svg viewBox="0 0 ${W} ${H}">
      <g transform="translate(${pad.left}, 14)">
        <circle cx="0" cy="-3" r="4" fill="${cBf}" /><text x="8" y="0" fill="${muted}" font-size="11" font-family="monospace">BF16</text>
        <circle cx="66" cy="-3" r="4" fill="${cAwq}" /><text x="74" y="0" fill="${muted}" font-size="11" font-family="monospace">AWQ 4-bit</text>
      </g>
      ${grid}${xTicks}${hostLine}${poly(bfPts, cBf)}${poly(awqPts, cAwq)}
    </svg>`;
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

    const tbody = document.querySelector("#traces-table tbody");
    tbody.innerHTML = filtered
      .slice(0, 150)
      .map(
        (t) => `
      <tr>
        <td><span class="pill ${t.config_id === "bf16" ? "pill-bf16" : "pill-awq4"}">${t.config_id}</span></td>
        <td class="mono">${t.scenario}</td>
        <td class="num">${t.concurrency}</td>
        <td class="mono">${t.prompt_id}</td>
        <td class="num">${t.shed ? '<span class="pill pill-shed">429</span>' : t.status_code}</td>
        <td class="num">${t.prompt_tokens}</td>
        <td class="num">${t.completion_tokens}</td>
        <td class="num">${fmt(t.ttft_ms, 1)}</td>
        <td class="num">${fmt(t.tpot_ms, 2)}</td>
        <td class="num">${fmt(t.e2e_ms, 1)}</td>
      </tr>`
      )
      .join("");
  }

  function renderAll() {
    const r = state.results;
    if (!r) return;

    const hw = r.hardware || {};
    const rt = r.runtime || {};
    document.getElementById("hw-eyebrow").textContent = `REAL CLOUD GPU · ${(hw.gpu_name || "NVIDIA GPU").toUpperCase()} (${hw.hf_flavor || ""}) · vLLM ${rt.vllm_version || ""}`;
    document.getElementById("run-subtitle").textContent =
      `Recorded ${r.generated_at_utc} · Driver ${hw.driver_version || "n/a"} · ${Math.round(Number(hw.vram_total_mb || 0)).toLocaleString()} MB VRAM · $${Number(hw.gpu_hourly_usd || 1).toFixed(2)}/hr`;

    const bfRows = r.sweeps?.bf16 || [];
    const awqRows = r.sweeps?.awq4 || [];
    const peakBf = Number(r.breakeven_analysis?.peak_bf16_output_tok_s || 0);
    const peakAwq = Number(r.breakeven_analysis?.peak_awq4_output_tok_s || 0);
    const speedup = peakBf > 0 ? peakAwq / peakBf : 0;

    const bfW = Number(r.servers?.bf16?.model_weights_gib || 0);
    const awqW = Number(r.servers?.awq4?.model_weights_gib || 0);
    const bfKv = Number(r.servers?.bf16?.kv_cache_tokens || 0);
    const awqKv = Number(r.servers?.awq4?.kv_cache_tokens || 0);

    const bestCost100 = peakAwq > 0 ? (Number(hw.gpu_hourly_usd || 1) / 3600.0) * (1_000_000.0 / peakAwq) : 0;
    const ovUnbounded = (r.overload_experiments || []).find((x) => x.scenario === "overload_unbounded_queue_c64");
    const ovBounded = (r.overload_experiments || []).find((x) => x.scenario === "overload_bounded_admission_c64");

    const kpiData = [
      {
        label: "Peak Output Throughput (AWQ4)",
        value: `${fmt(peakAwq, 1)} tok/s`,
        sub: `${fmt(speedup, 2)}× vs BF16 (${fmt(peakBf, 1)} tok/s)`,
      },
      {
        label: "Model Weight VRAM Saved",
        value: `-${fmt(bfW - awqW, 2)} GiB`,
        sub: `BF16 ${fmt(bfW, 2)} GiB → AWQ4 ${fmt(awqW, 2)} GiB`,
      },
      {
        label: "KV-Cache Token Headroom",
        value: `${bfKv > 0 ? fmt(awqKv / bfKv, 2) : "—"}×`,
        sub: `${bfKv.toLocaleString()} → ${awqKv.toLocaleString()} tokens`,
      },
      {
        label: "Best Self-Hosted $/1M Out",
        value: `$${bestCost100.toFixed(4)}`,
        sub: `AWQ4 at 100% util ($${Number(hw.gpu_hourly_usd || 1).toFixed(2)}/hr GPU)`,
      },
      {
        label: "c=64 Overload TTFT p95",
        value: ovBounded ? `${fmt(ovBounded.ttft_p95_ms, 0)} ms` : "—",
        sub: ovUnbounded ? `vs ${fmt(ovUnbounded.ttft_p95_ms, 0)} ms unbounded queue` : "Bounded admission",
      },
      {
        label: "Real GPU Traces Recorded",
        value: `${state.traces.length}`,
        sub: "c=1..32 sweeps + c=64 bursts",
      },
    ];

    document.getElementById("kpi-grid").innerHTML = kpiData
      .map(
        (k) => `
      <div class="kpi">
        <div class="kpi-label">${k.label}</div>
        <div class="kpi-value">${k.value}</div>
        <div class="kpi-sub">${k.sub}</div>
      </div>`
      )
      .join("");

    // Sweep table
    const combined = [...bfRows, ...awqRows].sort((a, b) => a.concurrency - b.concurrency || a.config_id.localeCompare(b.config_id));
    document.querySelector("#sweep-table tbody").innerHTML = combined
      .map(
        (row) => `
      <tr>
        <td><span class="pill ${row.config_id === "bf16" ? "pill-bf16" : "pill-awq4"}">${row.config_id}</span></td>
        <td class="num">${row.concurrency}</td>
        <td class="num">${row.requests_ok}/${row.requests_total}</td>
        <td class="num"><strong>${fmt(row.output_tok_per_s, 1)}</strong></td>
        <td class="num">${fmt(row.ttft_p50_ms, 1)}</td>
        <td class="num">${fmt(row.ttft_p95_ms, 1)}</td>
        <td class="num">${fmt(row.tpot_p50_ms, 2)}</td>
        <td class="num">${fmt(row.e2e_p95_ms, 1)}</td>
        <td class="num">${fmt(row.telemetry?.peak_vram_mb, 0)}</td>
        <td class="num">${fmt(row.telemetry?.peak_kv_cache_pct, 1)}%</td>
        <td class="num">$${Number(row.cost_per_1m_output_tokens_usd_100pct_util || 0).toFixed(4)}</td>
      </tr>`
      )
      .join("");

    renderDualLineChart("chart-throughput", bfRows, awqRows, "output_tok_per_s", "output tok/s");
    document.getElementById("latency-chart-title").textContent = LAT_LABELS[state.latMetric];
    renderDualLineChart("chart-latency", bfRows, awqRows, state.latMetric, "ms (lower is better)");
    renderVramChart(r);
    renderOverload(r);
    renderBreakeven();
    renderTraces();
  }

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

  async function init() {
    // Theme toggle
    document.getElementById("theme-toggle").addEventListener("click", (ev) => {
      const root = document.documentElement;
      const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
      root.setAttribute("data-theme", next);
      ev.target.textContent = next === "dark" ? "Light mode" : "Dark mode";
      renderAll();
    });

    // Latency metric toggle
    document.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.latMetric = btn.dataset.latMetric;
        renderAll();
      });
    });

    // Break-even sliders & presets
    const gpuSlider = document.getElementById("input-gpu-rate");
    const hostSlider = document.getElementById("input-hosted-rate");
    gpuSlider.addEventListener("input", () => {
      state.gpuRate = Number(gpuSlider.value);
      renderBreakeven();
    });
    hostSlider.addEventListener("input", () => {
      state.hostedRate = Number(hostSlider.value);
      renderBreakeven();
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

    ["filter-config", "filter-scenario", "filter-conc"].forEach((id) => {
      document.getElementById(id).addEventListener("change", renderTraces);
    });

    try {
      state.results = await fetchJsonWithFallback("/api/results", "data/results.json");
      const rawTraces = await fetchJsonWithFallback("/api/traces?limit=1000", "data/traces_sample.json");
      state.traces = Array.isArray(rawTraces) ? rawTraces : rawTraces.traces || [];
      if (state.results.hardware?.gpu_hourly_usd) {
        state.gpuRate = Number(state.results.hardware.gpu_hourly_usd);
        gpuSlider.value = String(state.gpuRate);
      }
      populateTraceFilters();
      renderAll();
    } catch (err) {
      document.getElementById("run-subtitle").textContent = `Error loading benchmark data: ${err.message}`;
    }
  }

  init();
})();
