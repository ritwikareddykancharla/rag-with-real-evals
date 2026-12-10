/* RAG With Real Evals — Warm Paper Editorial Blueprint Interactive App (Static CloudFront-Safe) */
(function () {
  "use strict";

  const REDUCED_MOTION =
    typeof window !== "undefined" &&
    window.matchMedia &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const state = {
    results: null,
    flow: null,
    traces: [],
    tracesLoaded: false,
    tracesLoading: false,
    // §02 Architecture 2-tab viewer
    archTab: "flow",
    archZoom: 1.0,
    flowMode: "stale_attack",
    flowBeat: 0,
    flowPlaying: false,
    flowTimer: null,
    flowAutoPlayed: false,
    // §03 Trace Workbench
    categoryFilter: "delta",
    searchQuery: "",
    selectedQid: "q002",
    // §04 Benchmark controls
    chartMetric: "section_recall_at_1",
    pollutionScope: "targeted_22_questions",
    chunkerFilter: "all",
    showSaturatedCols: false,
  };

  /* -------------------- Utilities -------------------- */

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function pct(val) {
    return `${(Number(val || 0) * 100).toFixed(1)}%`;
  }

  function pctCnt(val, n) {
    const cnt = Math.round(Number(val || 0) * n);
    return `${pct(val)} <span style="color:var(--ink-muted);font-size:0.7rem;">(${cnt}/${n})</span>`;
  }

  async function fetchStaticJson(relativePath) {
    const res = await fetch(relativePath, { headers: { Accept: "application/json" } });
    if (!res.ok) {
      throw new Error(`${relativePath} returned HTTP ${res.status}`);
    }
    const ct = (res.headers.get("content-type") || "").toLowerCase();
    if (ct && !ct.includes("json") && !ct.includes("text/plain") && !ct.includes("octet-stream")) {
      throw new Error(`${relativePath} returned unexpected content-type (${ct})`);
    }
    return await res.json();
  }

  function stripBreadcrumb(text) {
    const lines = String(text || "").split("\n");
    if (lines.length > 1 && lines[0].startsWith("[") && lines[0].endsWith("]")) {
      return lines.slice(1).join(" ").replace(/\s+/g, " ").trim();
    }
    return String(text || "").replace(/\s+/g, " ").trim();
  }

  function highlightValues(escapedText) {
    return escapedText.replace(
      /((?:--[a-z0-9-]+=[a-z0-9_.-]+|\/v[12]\/[a-z0-9/_-]+)|\b(?:ERR_[A-Z0-9_]+|8441|9443|1000\s*ms|250\s*ms)\b)/g,
      '<span class="hl-val">$1</span>'
    );
  }

  /* -------------------- Theme Toggle (Light-First Default) -------------------- */

  function initTheme() {
    const btn = document.getElementById("theme-toggle");
    if (!btn) return;
    let initial = "light";
    try {
      const saved = localStorage.getItem("rag-evals-theme");
      if (saved === "dark" || saved === "light") initial = saved;
    } catch (_e) {
      initial = "light";
    }
    document.documentElement.setAttribute("data-theme", initial);
    const syncLabel = (theme) => {
      btn.textContent = theme === "dark" ? "Light Mode" : "Dark Mode";
    };
    syncLabel(initial);

    btn.addEventListener("click", () => {
      const cur = document.documentElement.getAttribute("data-theme") || "light";
      const next = cur === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      try {
        localStorage.setItem("rag-evals-theme", next);
      } catch (_e) {
        // ignore storage errors
      }
      syncLabel(next);
    });
  }

  /* -------------------- Hero KPIs & Provenance -------------------- */

  function renderKPIs(results) {
    const live = results.live_ragas_eval || {};
    const poll = results.corpus_pollution_experiment || {};
    const meta = results.meta || {};
    const mf = meta.dataset_manifest || {};

    const pill = document.getElementById("runtime-pill");
    if (pill && mf.corpus_docs) {
      pill.innerHTML = `<span class="pulse-dot"></span> Static CloudFront · ${mf.corpus_docs + (mf.distractor_docs || 0)} Docs (${mf.distractor_docs || 0} Stale) · ${mf.golden_questions || 50} Live-Evaluated Queries`;
    }

    if (!live.executed) return;

    const base = live.baseline;
    const sys = live.system;
    const targeted = poll.targeted_22_questions || [];
    const targBase = targeted.find((r) => r.chunker === "fixed-256" && r.pipeline === "vector") || targeted[0];
    const targUnguarded = targeted.find(
      (r) => r.chunker === "section-aware-semantic" && r.pipeline === "hybrid_rerank" && r.penalize_deprecated === false
    );
    const targSys = targeted.find((r) => r.penalize_deprecated === true) || targeted[targeted.length - 1];

    const nAll = sys.n_questions || 50;
    const nTarg = (targSys && targSys.n_questions) || 22;
    const baseStaleTarg = targBase ? Math.round(targBase.distractor_at_1 * nTarg) : 3;
    const sysStaleTarg = targSys ? Math.round(targSys.distractor_at_1 * nTarg) : 0;
    const tokenReductionPct =
      ((base.gen_prompt_tokens - sys.gen_prompt_tokens) / Math.max(1, base.gen_prompt_tokens)) * 100;

    const elStale = document.getElementById("kpi-stale");
    const elStaleSub = document.getElementById("kpi-stale-sub");
    if (elStale) elStale.textContent = `${sysStaleTarg} / ${nTarg}`;
    if (elStaleSub && targBase && targSys) {
      elStaleSub.textContent = `Down from ${baseStaleTarg}/${nTarg} (${pct(targBase.distractor_at_1)}) targeted · top-5 stale ${pct(targBase.distractor_at_5)} / ${targUnguarded ? pct(targUnguarded.distractor_at_5) : "18.2%"} → ${pct(targSys.distractor_at_5)}`;
    }

    const elSec = document.getElementById("kpi-sec");
    const elSecSub = document.getElementById("kpi-sec-sub");
    if (elSec) elSec.textContent = pct(sys.section_recall_at_1);
    if (elSecSub) {
      elSecSub.textContent = `${Math.round(base.section_recall_at_1 * nAll)}/${nAll} → ${Math.round(sys.section_recall_at_1 * nAll)}/${nAll} overall · ${targSys ? pct(targSys.section_recall_at_1) : "90.9%"} targeted · CP ${pct(base.context_precision)} → ${pct(sys.context_precision)}`;
    }

    const elTok = document.getElementById("kpi-tok");
    const elTokSub = document.getElementById("kpi-tok-sub");
    if (elTok) elTok.textContent = `−${tokenReductionPct.toFixed(1)}%`;
    if (elTokSub) {
      elTokSub.textContent = `${base.gen_prompt_tokens.toLocaleString()} → ${sys.gen_prompt_tokens.toLocaleString()} tok · Polluted R@1 ${pct(base.recall_at_1)} → ${pct(sys.recall_at_1)} (${Math.round(sys.recall_at_1 * nAll)}/${nAll})`;
    }

    const elFaith = document.getElementById("kpi-faith");
    const elFaithSub = document.getElementById("kpi-faith-sub");
    if (elFaith) elFaith.textContent = pct(sys.faithfulness);
    if (elFaithSub) {
      elFaithSub.textContent = `vs ${pct(base.faithfulness)} baseline · Micro ${base.supported_claims}/${base.total_claims} → ${sys.supported_claims}/${sys.total_claims} claims`;
    }
  }

  function renderProvenance(results) {
    const meta = results.meta || {};
    const live = results.live_ragas_eval || {};
    const mf = meta.dataset_manifest || {};
    const el = document.getElementById("provenance-bar");
    if (!el) return;
    el.innerHTML =
      `<strong>Benchmark Provenance &amp; Manifest:</strong> ` +
      `Run UTC <strong>${esc(meta.finished_utc || "n/a")}</strong> (single run, no CIs) · ` +
      `Corpus <strong>${mf.corpus_docs || 28} active + ${mf.distractor_docs || 10} stale</strong> (seed <code>${esc(mf.seed || "")}</code>) · ` +
      `Embedder <code>${esc(meta.embedder_model || "")}</code> · Reranker <code>${esc(meta.reranker_model || "")}</code>` +
      (live.executed
        ? ` · Live Gen <code>${esc(live.generator_model)}</code> / Judge <code>${esc(live.evaluator_model)}</code> (${esc(live.provider)}).`
        : ".");
  }

  /* -------------------- §02 2-Tab Viewer (Animated Flow + Excalidraw) -------------------- */

  function switchArchTab(tabName) {
    state.archTab = tabName;
    document.querySelectorAll("[data-arch-tab]").forEach((btn) => {
      const active = btn.getAttribute("data-arch-tab") === tabName;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    });

    const paneFlow = document.getElementById("arch-pane-flow");
    const paneExcal = document.getElementById("arch-pane-excal");
    const tbFlow = document.getElementById("flow-toolbar-right");
    const tbExcal = document.getElementById("excal-toolbar-right");

    if (tabName === "flow") {
      paneFlow.style.display = "block";
      paneExcal.style.display = "none";
      tbFlow.style.display = "flex";
      tbExcal.style.display = "none";
    } else {
      stopFlowPlayback();
      paneFlow.style.display = "none";
      paneExcal.style.display = "block";
      tbFlow.style.display = "none";
      tbExcal.style.display = "flex";
    }
  }

  function applyExcalZoom(delta, reset) {
    state.archZoom = reset ? 1.0 : Math.min(2.2, Math.max(0.6, +(state.archZoom + delta).toFixed(2)));
    const img = document.getElementById("arch-img");
    const readout = document.getElementById("arch-zoom-reset");
    if (img) img.style.transform = `scale(${state.archZoom})`;
    if (readout) readout.textContent = `${Math.round(state.archZoom * 100)}%`;
  }

  function getFlowCaptions(sc, mode) {
    const isAttack = mode === "stale_attack";
    const naiveTop = sc.naive_top5[0];
    const naiveSecond = sc.naive_top5[1];
    const bmTop = sc.bm25_top6[0];
    const vecTop = sc.vector_top6[0];
    const sortedPost = [...sc.pool_12].sort((a, b) => a.post_guard_rank - b.post_guard_rank);
    const top1 = sortedPost[0];
    const top2 = sortedPost[1];
    const sysLive = sc.system_live;
    const baseLive = sc.baseline_live;

    if (isAttack) {
      return [
        `<strong>Beat 1 / 6 — Query arrives:</strong> "${esc(sc.question)}" Gold target: <code>${esc(sc.gold_doc_ids.join(","))} · ${esc(sc.gold_section)}</code>. Both lanes search the same 38-doc polluted corpus (28 active + 10 stale RFCs).`,
        `<strong>Beat 2 / 6 — Parallel Lexical + Dense Recall:</strong> On the naive lane, <code>fixed-256 + vector</code> ranks deprecated <code>${esc(naiveTop.doc_id)}</code> (<strong>${naiveTop.score.toFixed(3)}</strong>) above active <code>${esc(naiveSecond.doc_id)}</code> (${naiveSecond.score.toFixed(3)}). On our guarded lane, BM25 scores deprecated <code>${esc(bmTop.doc_id)}</code> highest (<strong>${bmTop.score}</strong>), while BGE-small surfaces active <code>${esc(vecTop.doc_id)}</code> (${vecTop.score.toFixed(3)}).`,
        `<strong>Beat 3 / 6 — Reciprocal Rank Fusion (k=60):</strong> Merges BM25 top-12 and BGE-small top-12 into a 12-candidate pool. Chunks appearing in both lanes (<code>2x</code>) float to the top: active <code>${esc(top1.doc_id)}</code> (${top1.rrf_score.toFixed(4)}) and stale <code>${esc(top2.doc_id)}</code> (${top2.rrf_score.toFixed(4)}) are nearly tied.`,
        `<strong>Beat 4 / 6 — MiniLM Cross-Encoder Rescoring:</strong> Jointly attends to <code>(query, chunk)</code> across all 12 candidates. Pre-guard, active <code>${esc(top1.doc_id)}</code> scores <strong>${top1.ce_pre_guard.toFixed(4)}</strong> vs. stale <code>${esc(top2.doc_id)}</code> at <strong>${top2.ce_pre_guard.toFixed(4)}</strong> — a razor-thin <strong>0.0001</strong> margin.`,
        `<strong>Beat 5 / 6 — Deprecation Guard (&times;0.35):</strong> Attenuates <code>status == "deprecated"</code> scores by 0.35&times;. Stale <code>${esc(top2.doc_id)}</code> drops from <strong>${top2.ce_pre_guard.toFixed(3)} &rarr; ${top2.ce_post_guard.toFixed(3)}</strong> and stays dimmed at rank #2 (demoted, not deleted), leaving active <code>${esc(top1.doc_id)}</code> cleanly at #1 (<strong>${top1.ce_post_guard.toFixed(3)}</strong>).`,
        `<strong>Beat 6 / 6 — Grounded Answer &amp; Offline Ragas Verifier:</strong> System cites <code>250 ms</code> and port <code>9443</code> with <strong>${sysLive.supported_claims}/${sysLive.total_claims}</strong> verified claims and <strong>${pct(sysLive.context_precision)}</strong> Context Precision. Honest note: Naive ranked stale #1 (Context Precision fell to <strong>${pct(baseLive.context_precision)}</strong>), yet still emitted 250 / 9443 only because <code>generator.py</code> passes <code>status</code> headers to both arms.`,
      ];
    }

    return [
      `<strong>Beat 1 / 6 — Clean Query (No Distractor):</strong> "${esc(sc.question)}" Gold target: <code>${esc(sc.gold_doc_ids.join(","))} · ${esc(sc.gold_section)}</code>. Tests whether section-aware chunking and reranking isolate the exact error-code section.`,
      `<strong>Beat 2 / 6 — Parallel Lexical + Dense Recall:</strong> Naive <code>fixed-256 + vector</code> lands the wrong section (<code>${esc(naiveTop.section)}</code>, <strong>${naiveTop.score.toFixed(3)}</strong>) at rank #1. Our system's BM25 (<strong>${bmTop.score}</strong>) and BGE-small vector (<strong>${vecTop.score.toFixed(3)}</strong>) both hit <code>${esc(sc.gold_section)}</code> at #1.`,
      `<strong>Beat 3 / 6 — Reciprocal Rank Fusion (k=60):</strong> Fuses BM25 and Vector top-12 lists. <code>${esc(top1.doc_id)} · ${esc(top1.section)}</code> appears #1 in both lanes (<code>2x</code>) and leads the 12-candidate pool at RRF <strong>${top1.rrf_score.toFixed(4)}</strong>.`,
      `<strong>Beat 4 / 6 — MiniLM Cross-Encoder Rescoring:</strong> Cross-encoder sharply separates the exact answer section (<strong>${top1.ce_pre_guard.toFixed(3)}</strong>) from the next-best section (<strong>${top2.ce_pre_guard.toFixed(3)}</strong>) — a 14&times; confidence gap.`,
      `<strong>Beat 5 / 6 — Deprecation Guard (&times;0.35):</strong> All top-5 candidates have <code>status == "active"</code> — clean pass-through with zero attenuation needed.`,
      `<strong>Beat 6 / 6 — Grounded Answer &amp; Offline Ragas Verifier:</strong> System achieves <strong>${sysLive.supported_claims}/${sysLive.total_claims}</strong> verified claims (<strong>${pct(sysLive.faithfulness)}</strong> Faithfulness, <strong>${pct(sysLive.context_precision)}</strong> Context Precision). Naive baseline missed the exact section at #1 and dropped to <strong>${baseLive.supported_claims}/${baseLive.total_claims}</strong> claims (<strong>${pct(baseLive.faithfulness)}</strong> Faithfulness, <strong>${pct(baseLive.context_precision)}</strong> Context Precision).`,
    ];
  }

  function svgChip(x, y, w, h, opts) {
    const isStale = opts.status === "deprecated";
    const isGold = opts.isGold;
    const fill = isStale ? "url(#stale-hatch)" : isGold ? "#CCFBF1" : "#FFFFFF";
    const stroke = isStale ? "#DC2626" : isGold ? "#0F766E" : "#0F172A";
    const barFill = isStale ? "#DC2626" : isGold ? "#0F766E" : "#64748B";
    const barW = Math.max(4, Math.min(w - 16, Math.round((opts.barFrac || 0) * (w - 16))));
    const opacity = opts.dimmed ? 0.65 : 1;

    const maxTitle = opts.maxTitle || Math.max(10, Math.floor((w - (opts.tag ? (opts.tagW || 34) + 18 : 16)) / 6.3));
    const maxSub = opts.maxSub || Math.max(8, Math.floor((w - 66) / 5.7));
    const title = opts.title.length > maxTitle ? `${opts.title.slice(0, maxTitle - 1)}…` : opts.title;
    const subRaw = opts.sub || "";
    const sub = subRaw.length > maxSub ? `${subRaw.slice(0, maxSub - 1)}…` : subRaw;

    const tagHtml = opts.tag
      ? `<rect x="${x + w - opts.tagW - 6}" y="${y + 3.5}" width="${opts.tagW}" height="12.5" fill="${opts.tagBg}" stroke="#0F172A" stroke-width="1" />
         <text x="${x + w - opts.tagW / 2 - 6}" y="${y + 12.2}" text-anchor="middle" font-family="Martian Mono, monospace" font-size="7.6" font-weight="700" fill="${opts.tagFg}">${esc(opts.tag)}</text>`
      : "";

    const subY = y + h - 10;
    const barY = y + h - 5.5;
    return `
      <g opacity="${opacity}">
        <rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${fill}" stroke="${stroke}" stroke-width="${isGold || isStale ? 1.8 : 1.3}" />
        <text x="${x + 8}" y="${y + 14.5}" class="svg-chip-text">${esc(title)}</text>
        ${tagHtml}
        <text x="${x + 8}" y="${subY}" class="svg-chip-sub">${esc(sub)}</text>
        <text x="${x + w - 8}" y="${subY}" text-anchor="end" class="svg-score">${esc(opts.scoreText)}</text>
        <rect x="${x + 8}" y="${barY}" width="${w - 16}" height="3.5" fill="#E2E8F0" />
        <rect x="${x + 8}" y="${barY}" width="${barW}" height="3.5" fill="${barFill}" />
      </g>`;
  }

  function svgStageBox(x, y, w, h, fill, stroke, sw) {
    return `
      <rect x="${x + 3}" y="${y + 3}" width="${w}" height="${h}" fill="#0F172A" opacity="0.92" />
      <rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${fill}" stroke="${stroke}" stroke-width="${sw}" />`;
  }

  function svgPacket(pathD, color, durSec, active) {
    if (!active || REDUCED_MOTION) return "";
    return `
      <g>
        <circle r="7.5" fill="${color}" opacity="0.34" filter="url(#packet-glow)">
          <animateMotion dur="${durSec}s" repeatCount="indefinite" path="${pathD}" />
        </circle>
        <circle r="4.2" fill="${color}" stroke="#0F172A" stroke-width="1.3">
          <animateMotion dur="${durSec}s" repeatCount="indefinite" path="${pathD}" />
        </circle>
      </g>`;
  }

  function renderFlowSvg() {
    const svg = document.getElementById("flow-svg");
    if (!svg || !state.flow) return;
    const sc = state.flow.scenarios[state.flowMode];
    if (!sc) return;

    const beat = state.flowBeat;
    const isAttack = state.flowMode === "stale_attack";

    const runDate = (state.flow.generated_from_run_utc || "2026-12-09").slice(0, 10);
    const provEl = document.getElementById("flow-provenance");
    if (provEl) {
      provEl.textContent = `Deterministic ONNX pool + live verdicts (${sc.question_id}, run ${runDate}) · pool=${state.flow.candidate_pool} · guard ×${state.flow.deprecation_multiplier}`;
    }
    const qEl = document.getElementById("flow-query-text");
    if (qEl) qEl.textContent = sc.question;
    const gEl = document.getElementById("flow-gold-chip");
    if (gEl) gEl.textContent = `Gold: ${sc.gold_doc_ids.join(", ")} · ${sc.gold_section}`;

    const captions = getFlowCaptions(sc, state.flowMode);
    const capEl = document.getElementById("flow-caption");
    if (capEl) capEl.innerHTML = captions[beat] || "";

    document.querySelectorAll("#beat-scrubber .beat-pill").forEach((pill) => {
      const b = Number(pill.getAttribute("data-beat"));
      pill.classList.toggle("active", b === beat);
      pill.classList.toggle("done", b < beat);
    });

    const defsEl = svg.querySelector("defs");
    const defsMarkup = defsEl ? defsEl.outerHTML : "";

    const stageOp = (minBeat) => (beat >= minBeat ? 1 : 0.48);
    const stageStroke = (targetBeat, isBad = false) =>
      beat === targetBeat ? (isBad ? "#DC2626" : "#0F766E") : "#0F172A";
    const stageSw = (targetBeat) => (beat === targetBeat ? 2.6 : 2);

    /* ---------- TOP LANE: NAIVE BASELINE (y = 10..172) ---------- */
    const naiveTop3 = sc.naive_top5.slice(0, 3);
    const naiveHasStaleRank1 = naiveTop3[0] && naiveTop3[0].status === "deprecated";
    const naiveEdge1 = "M 178 94 H 254";
    const naiveEdge2 = "M 426 94 H 502";
    const naiveEdge3 = "M 862 94 H 942";

    const naiveChipsHtml = naiveTop3
      .map((h, i) => {
        const y = 41 + i * 40;
        return svgChip(514, y, 338, 36, {
          title: `#${h.rank} ${h.doc_id}`,
          sub: h.section,
          status: h.status,
          isGold: h.is_gold_section,
          scoreText: `cos ${h.score.toFixed(3)}`,
          barFrac: h.score,
          tag: h.status === "deprecated" ? "STALE #1" : h.is_gold_doc ? "ACTIVE" : "",
          tagW: 54,
          tagBg: h.status === "deprecated" ? "#DC2626" : "#D1FAE5",
          tagFg: h.status === "deprecated" ? "#FFFFFF" : "#059669",
        });
      })
      .join("");

    const baseLive = sc.baseline_live;
    const naiveOutcomeColor = naiveHasStaleRank1 || baseLive.faithfulness < 0.9 ? "#DC2626" : "#D97706";
    const naiveOutcomeFill = naiveHasStaleRank1 || baseLive.faithfulness < 0.9 ? "#FEE2E2" : "#FEF3C7";
    const naiveOutcomeHeadline = naiveHasStaleRank1
      ? `Rank #1 STALE · CP ${pct(baseLive.context_precision)}`
      : `Wrong Section #1 · F ${pct(baseLive.faithfulness)}`;
    const naiveOutcomeSub1 = naiveHasStaleRank1
      ? "Answer survived via status header"
      : "Missed Error Codes section";
    const naiveOutcomeSub2 = `${baseLive.supported_claims}/${baseLive.total_claims} claims · ${baseLive.gen_prompt_tokens.toLocaleString()} prompt tok`;

    /* ---------- BOTTOM LANE: GUARDED SYSTEM (y = 186..562) ---------- */
    // Crisp orthogonal right-angle paths
    const eQtoBm = "M 178 374 H 204 V 280 H 230";
    const eQtoVec = "M 178 374 H 204 V 464 H 230";
    const eBmToRrf = "M 426 280 H 448 V 360 H 470";
    const eVecToRrf = "M 426 464 H 448 V 382 H 470";
    const eRrfToCe = "M 656 371 H 690";
    const eCeToGuard = "M 876 371 H 910";
    const eGuardToAns = "M 1096 371 H 1108";

    const maxBm = Math.max(1, ...sc.bm25_top6.map((x) => x.score));
    const bm25Chips = sc.bm25_top6
      .slice(0, 3)
      .map((h, i) =>
        svgChip(240, 236 + i * 40, 178, 36, {
          title: `#${h.rank} ${h.doc_id}`,
          sub: h.section,
          status: h.status,
          isGold: h.is_gold_section,
          scoreText: h.score.toFixed(1),
          barFrac: h.score / maxBm,
          tag: h.status === "deprecated" ? "STALE" : "",
          tagW: 36,
          tagBg: "#DC2626",
          tagFg: "#FFFFFF",
        })
      )
      .join("");

    const vecChips = sc.vector_top6
      .slice(0, 3)
      .map((h, i) =>
        svgChip(240, 418 + i * 40, 178, 36, {
          title: `#${h.rank} ${h.doc_id}`,
          sub: h.section,
          status: h.status,
          isGold: h.is_gold_section,
          scoreText: h.score.toFixed(3),
          barFrac: h.score,
          tag: h.status === "deprecated" ? "STALE" : "",
          tagW: 36,
          tagBg: "#DC2626",
          tagFg: "#FFFFFF",
        })
      )
      .join("");

    const rrfTop4 = [...sc.pool_12].sort((a, b) => a.rrf_rank - b.rrf_rank).slice(0, 4);
    const maxRrf = Math.max(0.001, ...rrfTop4.map((x) => x.rrf_score || 0));
    const rrfChips = rrfTop4
      .map((c, i) =>
        svgChip(480, 252 + i * 54, 168, 48, {
          title: `#${c.rrf_rank} ${c.doc_id}`,
          sub: c.section,
          status: c.status,
          isGold: c.is_gold_section,
          scoreText: (c.rrf_score || 0).toFixed(4),
          barFrac: (c.rrf_score || 0) / maxRrf,
          tag: c.in_both_lanes ? "2x" : "1x",
          tagW: 24,
          tagBg: c.in_both_lanes ? "#0F766E" : "#F1EDE4",
          tagFg: c.in_both_lanes ? "#FFFFFF" : "#0F172A",
        })
      )
      .join("");

    const ceTop4 = [...sc.pool_12].sort((a, b) => a.pre_guard_rank - b.pre_guard_rank).slice(0, 4);
    const ceChips = ceTop4
      .map((c, i) =>
        svgChip(700, 252 + i * 54, 168, 48, {
          title: `#${c.pre_guard_rank} ${c.doc_id}`,
          sub: c.section,
          status: c.status,
          isGold: c.is_gold_section,
          scoreText: c.ce_pre_guard.toFixed(4),
          barFrac: c.ce_pre_guard,
          tag: c.status === "deprecated" ? "TIE" : "",
          tagW: 28,
          tagBg: "#D97706",
          tagFg: "#0F172A",
        })
      )
      .join("");

    const guardTop4 = [...sc.pool_12].sort((a, b) => a.post_guard_rank - b.post_guard_rank).slice(0, 4);
    const guardChips = guardTop4
      .map((c, i) =>
        svgChip(920, 252 + i * 54, 168, 48, {
          title: `#${c.post_guard_rank} ${c.doc_id}`,
          sub: c.attenuated ? `${c.ce_pre_guard.toFixed(3)} → ${c.ce_post_guard.toFixed(3)}` : c.section,
          status: c.status,
          isGold: c.is_gold_section,
          scoreText: c.ce_post_guard.toFixed(3),
          barFrac: c.ce_post_guard,
          dimmed: c.attenuated,
          tag: c.attenuated ? "×0.35" : c.post_guard_rank === 1 ? "TOP 1" : "",
          tagW: 36,
          tagBg: c.attenuated ? "#DC2626" : "#059669",
          tagFg: "#FFFFFF",
        })
      )
      .join("");

    const sysLive = sc.system_live;
    const ansLines = isAttack
      ? ["250 ms WAL", "port 9443 mTLS", `${sysLive.supported_claims}/${sysLive.total_claims} claims`, `CP ${pct(sysLive.context_precision)}`]
      : ["1-bit denied", "Tier-1 code/ID", `${sysLive.supported_claims}/${sysLive.total_claims} claims`, `F ${pct(sysLive.faithfulness)}`];

    svg.innerHTML = `
      ${defsMarkup}

      <!-- TOP LANE: NAIVE BASELINE -->
      <rect x="8" y="10" width="1224" height="162" fill="#FFF5F5" stroke="#0F172A" stroke-width="2" />
      <rect x="8" y="10" width="1224" height="5" fill="#DC2626" />
      <text x="20" y="30" class="svg-lane-title" fill="#DC2626">NAIVE LANE · fixed-256 + dense vector only (no BM25, no cross-encoder, no deprecation guard)</text>

      <!-- Naive Query -->
      <g class="svg-stage-group" opacity="${stageOp(0)}">
        ${svgStageBox(20, 55, 156, 78, "#FFFFFF", stageStroke(0), stageSw(0))}
        <text x="30" y="77" class="svg-stage-title">Query (${esc(sc.question_id)})</text>
        <text x="30" y="96" class="svg-stage-sub">${esc(sc.category)}</text>
        <text x="30" y="116" class="svg-stage-sub">38 docs · 100 chunks</text>
      </g>

      <path d="${naiveEdge1}" class="svg-edge ${beat === 1 ? "bad-active" : ""}" marker-end="${beat === 1 ? "url(#arrow-fail)" : "url(#arrow-muted)"}" />
      ${svgPacket(naiveEdge1, "#DC2626", 1.25, beat === 1)}

      <!-- Naive Dense Vector -->
      <g class="svg-stage-group" opacity="${stageOp(1)}">
        ${svgStageBox(256, 55, 168, 78, "#FFFFFF", stageStroke(1, naiveHasStaleRank1), stageSw(1))}
        <text x="268" y="77" class="svg-stage-title">BGE-small Vector</text>
        <text x="268" y="96" class="svg-stage-sub">fixed-256 sliding win</text>
        <text x="268" y="116" class="svg-stage-sub">headers sliced on 2–4</text>
      </g>

      <path d="${naiveEdge2}" class="svg-edge ${beat >= 1 && beat <= 4 ? "bad-active" : ""}" marker-end="${beat >= 1 ? "url(#arrow-fail)" : "url(#arrow-muted)"}" />
      ${svgPacket(naiveEdge2, "#DC2626", 1.4, beat === 1 || beat === 2)}

      <!-- Naive Top-3 Retrieved -->
      <g class="svg-stage-group" opacity="${stageOp(1)}">
        ${svgStageBox(504, 36, 356, 128, "#FFFFFF", stageStroke(1, naiveHasStaleRank1), stageSw(1))}
        ${naiveChipsHtml}
      </g>

      <path d="${naiveEdge3}" class="svg-edge ${beat === 5 ? "bad-active" : ""}" marker-end="${beat === 5 ? "url(#arrow-fail)" : "url(#arrow-muted)"}" />
      ${svgPacket(naiveEdge3, "#DC2626", 1.25, beat === 5)}

      <!-- Naive Outcome -->
      <g class="svg-stage-group" opacity="${stageOp(5)}">
        ${svgStageBox(944, 44, 276, 106, naiveOutcomeFill, naiveOutcomeColor, beat === 5 ? 2.6 : 2)}
        <text x="958" y="67" class="svg-stage-title" fill="${naiveOutcomeColor}">${esc(naiveOutcomeHeadline)}</text>
        <text x="958" y="88" class="svg-chip-sub">${esc(naiveOutcomeSub1)}</text>
        <text x="958" y="108" class="svg-stage-sub">${esc(naiveOutcomeSub2)}</text>
        <text x="958" y="130" class="svg-stage-sub">Prompt: ${baseLive.gen_prompt_tokens.toLocaleString()} vs ${sysLive.gen_prompt_tokens.toLocaleString()} sys</text>
      </g>

      <!-- BOTTOM LANE: GUARDED SYSTEM -->
      <rect x="8" y="186" width="1224" height="378" fill="#F0FDFA" stroke="#0F172A" stroke-width="2" />
      <rect x="8" y="186" width="1224" height="5" fill="#0F766E" />
      <text x="20" y="206" class="svg-lane-title" fill="#0F766E">GUARDED LANE · section-aware-semantic + Hybrid RRF (k=60) + MiniLM Cross-Encoder + 0.35× Deprecation Guard</text>

      <!-- Col 1: Query -->
      <g class="svg-stage-group" opacity="${stageOp(0)}">
        ${svgStageBox(20, 326, 156, 96, "#CCFBF1", stageStroke(0), stageSw(0))}
        <text x="30" y="350" class="svg-stage-title">1. Query Input</text>
        <text x="30" y="368" class="svg-stage-sub">${esc(sc.question_id)} · section-aware</text>
        <text x="30" y="386" class="svg-stage-sub">203 chunks (112.7 tok)</text>
        <text x="30" y="404" class="svg-stage-sub">status header intact</text>
      </g>

      <!-- Orthogonal Edges Q -> BM25 & Vector -->
      <path d="${eQtoBm}" class="svg-edge ${beat === 1 ? "active" : ""}" marker-end="${beat >= 1 ? "url(#arrow-teal)" : "url(#arrow-muted)"}" />
      <path d="${eQtoVec}" class="svg-edge ${beat === 1 ? "active" : ""}" marker-end="${beat >= 1 ? "url(#arrow-teal)" : "url(#arrow-muted)"}" />
      ${svgPacket(eQtoBm, "#0F766E", 1.25, beat === 1)}
      ${svgPacket(eQtoVec, "#D97706", 1.25, beat === 1)}

      <!-- Col 2A: BM25 Lane -->
      <g class="svg-stage-group" opacity="${stageOp(1)}">
        ${svgStageBox(232, 214, 192, 168, "#FFFFFF", stageStroke(1), stageSw(1))}
        <text x="242" y="230" class="svg-stage-title">2a. Okapi BM25</text>
        ${bm25Chips}
        <text x="242" y="372" class="svg-stage-sub">+9 in top-12 · 0.4 ms</text>
      </g>

      <!-- Col 2B: Vector Lane -->
      <g class="svg-stage-group" opacity="${stageOp(1)}">
        ${svgStageBox(232, 394, 192, 158, "#FFFFFF", stageStroke(1), stageSw(1))}
        <text x="242" y="410" class="svg-stage-title">2b. BGE-small ONNX</text>
        ${vecChips}
        <text x="242" y="544" class="svg-stage-sub">+9 in top-12 · ~18 ms</text>
      </g>

      <!-- Orthogonal Edges BM25/Vector -> RRF -->
      <path d="${eBmToRrf}" class="svg-edge ${beat === 2 ? "active" : ""}" marker-end="${beat >= 2 ? "url(#arrow-teal)" : "url(#arrow-muted)"}" />
      <path d="${eVecToRrf}" class="svg-edge ${beat === 2 ? "active" : ""}" marker-end="${beat >= 2 ? "url(#arrow-teal)" : "url(#arrow-muted)"}" />
      ${svgPacket(eBmToRrf, "#0F766E", 1.2, beat === 2)}
      ${svgPacket(eVecToRrf, "#D97706", 1.2, beat === 2)}

      <!-- Col 3: RRF Fusion -->
      <g class="svg-stage-group" opacity="${stageOp(2)}">
        ${svgStageBox(472, 224, 182, 286, "#FFFFFF", stageStroke(2), stageSw(2))}
        <text x="482" y="242" class="svg-stage-title">3. RRF Fusion (k=60)</text>
        ${rrfChips}
        <text x="482" y="494" class="svg-stage-sub">+8 in pool=12 · &lt;1 ms</text>
      </g>

      <!-- Edge RRF -> Cross-Encoder -->
      <path d="${eRrfToCe}" class="svg-edge ${beat === 3 ? "active" : ""}" marker-end="${beat >= 3 ? "url(#arrow-teal)" : "url(#arrow-muted)"}" />
      ${svgPacket(eRrfToCe, "#0F766E", 1.0, beat === 3)}

      <!-- Col 4: MiniLM Cross-Encoder -->
      <g class="svg-stage-group" opacity="${stageOp(3)}">
        ${svgStageBox(692, 224, 182, 286, "#FFFFFF", stageStroke(3), stageSw(3))}
        <text x="702" y="242" class="svg-stage-title">4. MiniLM Rerank</text>
        ${ceChips}
        <text x="702" y="494" class="svg-stage-sub">${isAttack ? "0.9972 vs 0.9971 tie!" : "0.994 vs 0.071 gap"}</text>
      </g>

      <!-- Edge CE -> Guard -->
      <path d="${eCeToGuard}" class="svg-edge ${beat === 4 ? (isAttack ? "bad-active" : "active") : ""}" marker-end="${beat >= 4 ? (isAttack ? "url(#arrow-fail)" : "url(#arrow-teal)") : "url(#arrow-muted)"}" />
      ${svgPacket(eCeToGuard, isAttack ? "#DC2626" : "#059669", 1.0, beat === 4)}

      <!-- Col 5: Deprecation Guard -->
      <g class="svg-stage-group" opacity="${stageOp(4)}">
        ${svgStageBox(912, 224, 182, 286, "#FFFFFF", stageStroke(4, isAttack), stageSw(4))}
        <text x="922" y="242" class="svg-stage-title">5. Guard (&times;0.35)</text>
        ${guardChips}
        <text x="922" y="494" class="svg-stage-sub">${isAttack ? "stale demoted to #2" : "all active pass-through"}</text>
      </g>

      <!-- Edge Guard -> Verified Answer -->
      <path d="${eGuardToAns}" class="svg-edge ${beat === 5 ? "active" : ""}" />
      ${svgPacket(eGuardToAns, "#059669", 0.85, beat === 5)}

      <!-- Col 6: Verified Answer & Ragas Judge -->
      <g class="svg-stage-group" opacity="${stageOp(5)}">
        ${svgStageBox(1108, 246, 114, 244, "#D1FAE5", "#059669", beat === 5 ? 2.6 : 2)}
        <text x="1116" y="268" class="svg-stage-title" fill="#059669">6. Verified</text>
        <text x="1116" y="286" class="svg-stage-sub">Llama-3.1-8B</text>
        <line x1="1116" y1="297" x2="1214" y2="297" stroke="#0F172A" stroke-width="1" />
        <text x="1116" y="319" class="svg-chip-text">${esc(ansLines[0])}</text>
        <text x="1116" y="339" class="svg-chip-text">${esc(ansLines[1])}</text>
        <line x1="1116" y1="356" x2="1214" y2="356" stroke="#0F172A" stroke-width="1" />
        <text x="1116" y="378" class="svg-stage-title" fill="#059669">Ragas Judge</text>
        <text x="1116" y="398" class="svg-chip-text">${esc(ansLines[2])}</text>
        <text x="1116" y="418" class="svg-chip-text">${esc(ansLines[3])}</text>
        <text x="1116" y="448" class="svg-stage-sub">${sysLive.gen_prompt_tokens.toLocaleString()} tok</text>
        <text x="1116" y="466" class="svg-stage-sub">(offline judge)</text>
      </g>
    `;
  }

  function updatePlayButtonUI() {
    const icon = document.getElementById("flow-play-icon");
    const label = document.getElementById("flow-play-label");
    if (!icon || !label) return;
    icon.innerHTML = state.flowPlaying ? "&#9646;&#9646;" : "&#9654;";
    label.textContent = state.flowPlaying ? "Pause" : "Play";
  }

  function stopFlowPlayback() {
    state.flowPlaying = false;
    if (state.flowTimer) {
      clearInterval(state.flowTimer);
      state.flowTimer = null;
    }
    updatePlayButtonUI();
  }

  function startFlowPlayback() {
    if (state.flowPlaying) return;
    if (state.flowBeat >= 5) state.flowBeat = 0;
    state.flowPlaying = true;
    updatePlayButtonUI();
    renderFlowSvg();
    state.flowTimer = setInterval(() => {
      if (state.flowBeat >= 5) {
        stopFlowPlayback();
        return;
      }
      state.flowBeat += 1;
      renderFlowSvg();
      if (state.flowBeat >= 5) {
        stopFlowPlayback();
      }
    }, 1850);
  }

  function initArchitectureControls() {
    // 2-tab switch
    document.querySelectorAll("[data-arch-tab]").forEach((btn) => {
      btn.addEventListener("click", () => switchArchTab(btn.getAttribute("data-arch-tab")));
    });

    // Excalidraw zoom controls
    document.getElementById("arch-zoom-out").addEventListener("click", () => applyExcalZoom(-0.15, false));
    document.getElementById("arch-zoom-reset").addEventListener("click", () => applyExcalZoom(0, true));
    document.getElementById("arch-zoom-in").addEventListener("click", () => applyExcalZoom(0.15, false));

    // Flow mode toggle
    document.querySelectorAll("[data-flow-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-flow-mode]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        stopFlowPlayback();
        state.flowMode = btn.getAttribute("data-flow-mode");
        state.flowBeat = REDUCED_MOTION ? 5 : 0;
        renderFlowSvg();
        if (!REDUCED_MOTION) startFlowPlayback();
      });
    });

    // Playback controls
    document.getElementById("flow-play-btn").addEventListener("click", () => {
      if (state.flowPlaying) stopFlowPlayback();
      else startFlowPlayback();
    });
    document.getElementById("flow-prev-btn").addEventListener("click", () => {
      stopFlowPlayback();
      state.flowBeat = Math.max(0, state.flowBeat - 1);
      renderFlowSvg();
    });
    document.getElementById("flow-next-btn").addEventListener("click", () => {
      stopFlowPlayback();
      state.flowBeat = (state.flowBeat + 1) % 6;
      renderFlowSvg();
    });
    document.getElementById("flow-reset-btn").addEventListener("click", () => {
      stopFlowPlayback();
      state.flowBeat = 0;
      renderFlowSvg();
    });

    document.querySelectorAll("#beat-scrubber .beat-pill").forEach((pill) => {
      pill.addEventListener("click", () => {
        stopFlowPlayback();
        state.flowBeat = Number(pill.getAttribute("data-beat"));
        renderFlowSvg();
      });
    });

    document.getElementById("flow-inspect-btn").addEventListener("click", () => {
      const qid =
        state.flow && state.flow.scenarios[state.flowMode]
          ? state.flow.scenarios[state.flowMode].question_id
          : "q002";
      openTraceById(qid);
    });

    const wrap = document.getElementById("flow-svg-wrap");
    if (wrap) {
      wrap.addEventListener("keydown", (e) => {
        if (e.code === "Space") {
          e.preventDefault();
          if (state.flowPlaying) stopFlowPlayback();
          else startFlowPlayback();
        } else if (e.code === "ArrowRight") {
          e.preventDefault();
          stopFlowPlayback();
          state.flowBeat = Math.min(5, state.flowBeat + 1);
          renderFlowSvg();
        } else if (e.code === "ArrowLeft") {
          e.preventDefault();
          stopFlowPlayback();
          state.flowBeat = Math.max(0, state.flowBeat - 1);
          renderFlowSvg();
        }
      });
    }

    if (typeof IntersectionObserver !== "undefined") {
      const section = document.getElementById("architecture");
      if (section) {
        const obs = new IntersectionObserver(
          (entries) => {
            entries.forEach((entry) => {
              if (
                entry.isIntersecting &&
                state.archTab === "flow" &&
                !state.flowAutoPlayed &&
                !REDUCED_MOTION &&
                state.flow
              ) {
                state.flowAutoPlayed = true;
                state.flowBeat = 0;
                startFlowPlayback();
              } else if (!entry.isIntersecting && state.flowPlaying) {
                stopFlowPlayback();
              }
            });
          },
          { threshold: 0.25 }
        );
        obs.observe(section);
      }
    }
  }

  /* -------------------- §03 Interactive 50-Query Trace Workbench -------------------- */

  async function ensureTracesLoaded() {
    if (state.tracesLoaded || state.tracesLoading) return;
    state.tracesLoading = true;
    try {
      const payload = await fetchStaticJson("./data/traces.json");
      state.traces = Array.isArray(payload) ? payload : payload.traces || [];
      state.tracesLoaded = true;
      renderTraceSelectorAndDetail();
    } catch (err) {
      const grid = document.getElementById("trace-compare-grid");
      if (grid) {
        grid.innerHTML = `<div class="kv-box">Failed to load ./data/traces.json: ${esc(err.message)}</div>`;
      }
    } finally {
      state.tracesLoading = false;
    }
  }

  function filteredTraces() {
    const q = state.searchQuery.trim().toLowerCase();
    return state.traces.filter((t) => {
      if (state.categoryFilter === "delta") {
        const diff =
          t.baseline.distractor_at_1 > 0 ||
          Math.abs(t.system.ragas.faithfulness - t.baseline.ragas.faithfulness) > 0.01 ||
          Math.abs(t.system.ragas.context_precision - t.baseline.ragas.context_precision) > 0.05 ||
          t.system.recall_at_1 !== t.baseline.recall_at_1 ||
          t.system.section_recall_at_1 !== t.baseline.section_recall_at_1;
        if (!diff) return false;
      } else if (state.categoryFilter !== "all" && t.category !== state.categoryFilter) {
        return false;
      }
      if (!q) return true;
      const hay = `${t.question_id} ${t.question} ${t.category} ${t.relevant_doc_ids.join(" ")} ${t.relevant_section} ${t.reference_answer}`.toLowerCase();
      return hay.includes(q);
    });
  }

  function renderSideColumn(title, side, isSystem) {
    const r = side.ragas;
    const scoreScale = isSystem ? "sigmoid (×0.35 if stale)" : "cosine";

    const claimsHtml = (r.claim_verdicts || []).length
      ? r.claim_verdicts
          .map(
            (cv) => `
            <div class="claim-item ${cv.supported ? "" : "is-unsupported"}">
              <div>
                <span class="tag ${cv.supported ? "tag-pass" : "tag-fail"}" style="margin-right:0.35rem;">${cv.supported ? "SUPPORTED" : "UNSUPPORTED"}</span>
                <span>${esc(cv.claim)}</span>
              </div>
              ${cv.reason ? `<div class="mono" style="font-size:0.68rem;color:var(--ink-muted);margin-top:0.25rem;">${esc(cv.reason)}</div>` : ""}
            </div>`
          )
          .join("")
      : '<div class="claim-item mono" style="color:var(--ink-muted);">No atomic factual claims extracted.</div>';

    const chunksHtml = (side.retrieved_hits || [])
      .map((h, idx) => {
        const verdict = (r.chunk_verdicts || [])[idx];
        const relTag = verdict
          ? verdict.relevant
            ? '<span class="tag tag-pass">relevant</span>'
            : '<span class="tag tag-slate">irrelevant</span>'
          : "";
        const isStale = h.status === "deprecated";
        const statusTag = isStale
          ? '<span class="tag tag-fail">DEPRECATED</span>'
          : '<span class="tag tag-teal">active</span>';
        const cleanBody = stripBreadcrumb(h.text);
        const clipped = cleanBody.length > 210 ? `${cleanBody.slice(0, 210)}…` : cleanBody;
        const snippetHtml = highlightValues(esc(clipped));
        return `
          <div class="trace-item ${isStale ? "is-stale" : ""}">
            <div class="trace-head">
              <div style="display:flex;gap:0.3rem;align-items:center;flex-wrap:wrap;">
                <strong class="mono" style="font-size:0.74rem;">#${h.rank} ${esc(h.doc_id)}</strong>
                <span class="mono" style="font-size:0.68rem;color:var(--ink-muted);">(${esc(h.section)})</span>
                ${statusTag} ${relTag}
              </div>
              <span class="mono" style="font-size:0.67rem;color:var(--ink-muted);">${scoreScale}: <strong>${Number(h.score).toFixed(3)}</strong></span>
            </div>
            <div class="chunk-snippet">${snippetHtml}</div>
          </div>`;
      })
      .join("");

    return `
      <div class="trace-col-card ${isSystem ? "is-system" : "is-baseline"}">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:0.45rem;flex-wrap:wrap;margin-bottom:0.35rem;">
          <span class="tag ${isSystem ? "tag-teal" : "tag-fail"}">${esc(title)}</span>
          <span class="mono" style="font-size:0.71rem;font-weight:700;">F ${pct(r.faithfulness)} · CP ${pct(r.context_precision)}</span>
        </div>
        <div class="mono" style="font-size:0.67rem;color:var(--ink-muted);">
          R@1=${pct(side.recall_at_1)} · SecR@1=${pct(side.section_recall_at_1)} · Dist@1=${pct(side.distractor_at_1)} · ${side.gen_prompt_tokens} prompt tok · ${Number(side.gen_latency_ms).toFixed(0)}ms
        </div>

        <div class="trace-answer-box">
          <div class="kv-k" style="margin-bottom:0.2rem;">Generated Answer (Llama-3.1-8B)</div>
          <div>${esc(side.answer)}</div>
        </div>

        <div class="kv-k" style="margin-bottom:0.38rem;">Ragas-Style Atomic Claim Breakdown (${r.supported_claims}/${r.total_claims} Supported)</div>
        <div class="trace-list" style="margin-bottom:0.85rem;">${claimsHtml}</div>

        <div class="kv-k" style="margin-bottom:0.35rem;">Retrieved Top-5 Chunks (Scale: ${scoreScale})</div>
        <div class="trace-list">${chunksHtml}</div>
      </div>`;
  }

  function renderTraceSelectorAndDetail() {
    const sel = document.getElementById("trace-select");
    const countEl = document.getElementById("trace-match-count");
    if (!sel || !state.tracesLoaded) return;

    const items = filteredTraces();
    if (countEl) {
      countEl.textContent = `Showing ${items.length} of ${state.traces.length} traces`;
    }

    if (!items.length) {
      sel.innerHTML = `<option value="">No traces match the current filter</option>`;
      document.getElementById("trace-question").textContent = "No matching queries.";
      document.getElementById("trace-compare-grid").innerHTML =
        `<div class="kv-box">Clear the search or switch to All (50) to inspect traces.</div>`;
      return;
    }

    if (!items.some((t) => t.question_id === state.selectedQid)) {
      state.selectedQid = items.some((t) => t.question_id === "q002") ? "q002" : items[0].question_id;
    }

    sel.innerHTML = items
      .map((t) => {
        const flags = [];
        if (t.baseline.distractor_at_1 > 0) flags.push("STALE #1");
        if (t.system.section_recall_at_1 > t.baseline.section_recall_at_1) flags.push("+SecR@1");
        if (Math.abs(t.system.ragas.faithfulness - t.baseline.ragas.faithfulness) > 0.01) {
          flags.push(`F ${pct(t.baseline.ragas.faithfulness)}→${pct(t.system.ragas.faithfulness)}`);
        }
        const badgeStr = flags.length ? ` · ${flags.join(", ")}` : "";
        const qShort = t.question.length > 86 ? `${t.question.slice(0, 86)}…` : t.question;
        return `<option value="${esc(t.question_id)}" ${t.question_id === state.selectedQid ? "selected" : ""}>${esc(t.question_id)} [${esc(t.category)}${badgeStr}] ${esc(qShort)}</option>`;
      })
      .join("");

    renderSelectedTrace();
  }

  function renderSelectedTrace() {
    const trace = state.traces.find((t) => t.question_id === state.selectedQid);
    if (!trace) return;

    const tagsEl = document.getElementById("trace-tags");
    if (tagsEl) {
      tagsEl.innerHTML = `
        <span class="tag tag-teal">${esc(trace.question_id)}</span>
        <span class="tag tag-slate">${esc(trace.category)}</span>
        ${trace.has_distractor ? '<span class="tag tag-amber">Stale Distractor Present</span>' : '<span class="tag tag-pass">Clean Query</span>'}
        ${trace.baseline.distractor_at_1 > 0 ? '<span class="tag tag-fail">Baseline Ranked Stale #1</span>' : ""}
      `;
    }

    document.getElementById("trace-question").textContent = trace.question;
    document.getElementById("kv-gold").textContent = `${trace.relevant_doc_ids.join(", ")} · ${trace.relevant_section}`;

    const bTop = (trace.baseline.retrieved_hits || [])[0];
    const sTop = (trace.system.retrieved_hits || [])[0];
    document.getElementById("kv-rank1").textContent = `${bTop ? `${bTop.doc_id} (${bTop.status})` : "—"} → ${sTop ? `${sTop.doc_id} (${sTop.status})` : "—"}`;
    document.getElementById("kv-cp").textContent = `${pct(trace.baseline.ragas.context_precision)} → ${pct(trace.system.ragas.context_precision)}`;

    const tokDeltaPct = (
      ((trace.system.gen_prompt_tokens - trace.baseline.gen_prompt_tokens) /
        Math.max(1, trace.baseline.gen_prompt_tokens)) *
      100
    ).toFixed(1);
    document.getElementById("kv-tokens").textContent = `${trace.baseline.gen_prompt_tokens} → ${trace.system.gen_prompt_tokens} (${tokDeltaPct}%)`;
    document.getElementById("trace-ref-answer").textContent = trace.reference_answer;

    document.getElementById("trace-compare-grid").innerHTML =
      renderSideColumn("Naive Baseline · fixed-256 + vector", trace.baseline, false) +
      renderSideColumn("Guarded System · section-aware + hybrid_rerank + 0.35×", trace.system, true);

    document.getElementById("trace-json-qid").textContent = trace.question_id;
    document.getElementById("trace-raw-json").textContent = JSON.stringify(trace, null, 2);
  }

  async function openTraceById(qid) {
    await ensureTracesLoaded();
    if (!filteredTraces().some((t) => t.question_id === qid)) {
      state.categoryFilter = "all";
      state.searchQuery = "";
      const searchEl = document.getElementById("trace-search");
      if (searchEl) searchEl.value = "";
      document.querySelectorAll("#category-filters button").forEach((b) => {
        b.classList.toggle("active", b.getAttribute("data-cat") === "all");
      });
    }
    state.selectedQid = qid;
    try {
      history.replaceState(null, "", `#q=${encodeURIComponent(qid)}`);
    } catch (_e) {
      // ignore history errors
    }
    renderTraceSelectorAndDetail();
    const wb = document.getElementById("workbench");
    if (wb) wb.scrollIntoView({ behavior: REDUCED_MOTION ? "auto" : "smooth" });
  }

  function initWorkbenchControls() {
    const sel = document.getElementById("trace-select");
    if (sel) {
      sel.addEventListener("change", () => {
        state.selectedQid = sel.value;
        try {
          history.replaceState(null, "", `#q=${encodeURIComponent(state.selectedQid)}`);
        } catch (_e) {
          // ignore
        }
        renderSelectedTrace();
      });
    }

    document.getElementById("trace-prev-btn").addEventListener("click", () => {
      const items = filteredTraces();
      if (!items.length) return;
      const idx = items.findIndex((t) => t.question_id === state.selectedQid);
      const nextIdx = idx <= 0 ? items.length - 1 : idx - 1;
      state.selectedQid = items[nextIdx].question_id;
      renderTraceSelectorAndDetail();
    });

    document.getElementById("trace-next-btn").addEventListener("click", () => {
      const items = filteredTraces();
      if (!items.length) return;
      const idx = items.findIndex((t) => t.question_id === state.selectedQid);
      const nextIdx = idx < 0 || idx + 1 >= items.length ? 0 : idx + 1;
      state.selectedQid = items[nextIdx].question_id;
      renderTraceSelectorAndDetail();
    });

    document.querySelectorAll("#category-filters button").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#category-filters button").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.categoryFilter = btn.getAttribute("data-cat");
        renderTraceSelectorAndDetail();
      });
    });

    document.getElementById("trace-search").addEventListener("input", (e) => {
      state.searchQuery = e.target.value;
      renderTraceSelectorAndDetail();
    });
  }

  /* -------------------- §04 Live 50-Query Benchmark -------------------- */

  function renderHeadlineBars() {
    const el = document.getElementById("headline-bars");
    if (!el || !state.results) return;
    const live = state.results.live_ragas_eval || {};
    const poll = state.results.corpus_pollution_experiment || {};
    if (!live.executed) return;

    const b = live.baseline;
    const s = live.system;
    const targeted = poll.targeted_22_questions || [];
    const tBase = targeted.find((r) => r.chunker === "fixed-256" && r.pipeline === "vector") || targeted[0];
    const tUnguarded = targeted.find(
      (r) => r.chunker === "section-aware-semantic" && r.pipeline === "hybrid_rerank" && r.penalize_deprecated === false
    );
    const tSys = targeted.find((r) => r.penalize_deprecated === true) || targeted[targeted.length - 1];

    const tokPctSys = (s.gen_prompt_tokens / Math.max(1, b.gen_prompt_tokens)) * 100;
    const tokRed = 100 - tokPctSys;

    el.innerHTML = `
      <div class="bar-row">
        <div class="bar-meta"><span>Section Recall@1 (All 50 Polluted Queries)</span><span class="mono">${pct(b.section_recall_at_1)} → ${pct(s.section_recall_at_1)} (+${((s.section_recall_at_1 - b.section_recall_at_1) * 100).toFixed(1)} pp)</span></div>
        <div class="bar-track" style="margin-bottom:4px;"><div class="bar-fill bar-base" style="width:${(b.section_recall_at_1 * 100).toFixed(1)}%;">${pct(b.section_recall_at_1)}</div></div>
        <div class="bar-track"><div class="bar-fill bar-up" style="width:${(s.section_recall_at_1 * 100).toFixed(1)}%;">Guarded System ${pct(s.section_recall_at_1)} (41/50)</div></div>
      </div>

      <div class="bar-row">
        <div class="bar-meta"><span>Section Recall@1 (22 Distractor-Targeted)</span><span class="mono">${pct(tBase.section_recall_at_1)} → ${pct(tSys.section_recall_at_1)} (+${((tSys.section_recall_at_1 - tBase.section_recall_at_1) * 100).toFixed(1)} pp)</span></div>
        <div class="bar-track" style="margin-bottom:4px;"><div class="bar-fill bar-base" style="width:${(tBase.section_recall_at_1 * 100).toFixed(1)}%;">${pct(tBase.section_recall_at_1)}</div></div>
        <div class="bar-track"><div class="bar-fill bar-teal" style="width:${(tSys.section_recall_at_1 * 100).toFixed(1)}%;">Guarded System ${pct(tSys.section_recall_at_1)} (20/22)</div></div>
      </div>

      <div class="bar-row">
        <div class="bar-meta"><span>Targeted Top-5 Stale Share (Lower Is Better)</span><span class="mono" style="color:var(--pass);">${pct(tBase.distractor_at_5)} / ${tUnguarded ? pct(tUnguarded.distractor_at_5) : "18.2%"} → ${pct(tSys.distractor_at_5)}</span></div>
        <div class="bar-track" style="margin-bottom:4px;"><div class="bar-fill bar-fail" style="width:${Math.min(100, tBase.distractor_at_5 * 300).toFixed(1)}%;">Naive ${pct(tBase.distractor_at_5)}</div></div>
        <div class="bar-track" style="margin-bottom:4px;"><div class="bar-fill bar-amber" style="width:${Math.min(100, (tUnguarded ? tUnguarded.distractor_at_5 : 0.1818) * 300).toFixed(1)}%;">Unguarded Rerank ${tUnguarded ? pct(tUnguarded.distractor_at_5) : "18.2%"}</div></div>
        <div class="bar-track"><div class="bar-fill bar-up" style="width:${Math.min(100, tSys.distractor_at_5 * 300).toFixed(1)}%;">0.35× Guard ${pct(tSys.distractor_at_5)}</div></div>
      </div>

      <div class="bar-row">
        <div class="bar-meta"><span>Context Precision@5 (Ragas-Style)</span><span class="mono">${pct(b.context_precision)} → ${pct(s.context_precision)} (+${((s.context_precision - b.context_precision) * 100).toFixed(1)} pp)</span></div>
        <div class="bar-track" style="margin-bottom:4px;"><div class="bar-fill bar-base" style="width:${(b.context_precision * 100).toFixed(1)}%;">Naive ${pct(b.context_precision)}</div></div>
        <div class="bar-track"><div class="bar-fill bar-up" style="width:${(s.context_precision * 100).toFixed(1)}%;">Guarded ${pct(s.context_precision)}</div></div>
      </div>

      <div class="bar-row" style="margin-bottom:0;">
        <div class="bar-meta"><span>Generator Prompt Tokens (50 Queries)</span><span class="mono" style="color:var(--pass);">&minus;${tokRed.toFixed(1)}% (${b.gen_prompt_tokens.toLocaleString()} → ${s.gen_prompt_tokens.toLocaleString()})</span></div>
        <div class="bar-track" style="margin-bottom:4px;"><div class="bar-fill bar-base" style="width:100%;">Naive ${b.gen_prompt_tokens.toLocaleString()} tok</div></div>
        <div class="bar-track"><div class="bar-fill bar-amber" style="width:${tokPctSys.toFixed(1)}%;">Section-Aware ${s.gen_prompt_tokens.toLocaleString()} tok</div></div>
      </div>
    `;
  }

  function renderChunkerBars() {
    const el = document.getElementById("chunker-bars");
    const caveatEl = document.getElementById("chart-caveat");
    if (!state.results || !el) return;

    const rows = state.results.retrieval_matrix_clean || [];
    const metric = state.chartMetric;
    const chunkers = ["fixed-256", "recursive-512", "section-aware-semantic"];
    const pipelines = ["bm25", "vector", "hybrid", "hybrid_rerank"];

    const isPct = metric === "section_recall_at_1" || metric === "section_recall_at_5";
    const maxVal = isPct ? 1.0 : Math.max(1, ...rows.map((r) => Number(r[metric] || 0)));

    const caveats = {
      section_recall_at_1:
        "Caveat: Fixed-window Section R@1 is partly a midpoint-labeling artifact (_infer_section_for_slice). On section-aware chunks, BM25 alone (72.0%) beats hybrid RRF (64.0%), while MiniLM reranking lifts Section R@1 to 82.0% (41/50).",
      section_recall_at_5:
        "Section R@5 hits 100.0% for section-aware hybrid/rerank vs. 20–22% for fixed-256 and 34% for recursive-512.",
      latency_p50_ms:
        "Measured on Apple Silicon CPU ONNX Runtime (single run). Compact section-aware chunks (120 avg tok clean) make MiniLM reranking 3.6× faster than recursive-512 (389.8 ms vs 1,389.4 ms).",
      avg_tokens_per_chunk:
        "Compact section-aware chunks (120.0 avg tok clean; 112.7 polluted) cut generator prompt tokens by 34.9% vs. fixed-256.",
    };
    if (caveatEl) caveatEl.textContent = caveats[metric] || "";

    el.innerHTML = chunkers
      .map((ch) => {
        const chRows = rows.filter((r) => r.chunker === ch);
        const sample = chRows[0] || {};
        const featured = ch === "section-aware-semantic" ? "featured" : "";

        const barsHtml = pipelines
          .map((p) => {
            const row = chRows.find((r) => r.pipeline === p);
            if (!row) return "";
            const val = Number(row[metric] || 0);
            const widthPct = Math.max(4, Math.min(100, (val / maxVal) * 100));
            const labelVal = isPct
              ? `${pct(val)} (${Math.round(val * row.n_questions)}/${row.n_questions})`
              : metric === "latency_p50_ms"
                ? `${val.toFixed(1)} ms`
                : `${val.toFixed(1)} tok`;
            const isSys = ch === "section-aware-semantic" && p === "hybrid_rerank";
            const isBase = ch === "fixed-256" && p === "vector";
            const fillCls = isSys ? "bar-up" : isBase ? "bar-amber" : "bar-base";
            const tag = isSys
              ? ' <span class="tag tag-teal">system</span>'
              : isBase
                ? ' <span class="tag tag-amber">baseline</span>'
                : "";
            return `
              <div style="margin-bottom:0.42rem;">
                <div class="bar-meta" style="font-size:0.74rem;margin-bottom:0.16rem;">
                  <span class="mono">${esc(p)}${tag}</span>
                  <span class="mono">${labelVal}</span>
                </div>
                <div class="bar-track" style="height:17px;">
                  <div class="bar-fill ${fillCls}" style="width:${widthPct.toFixed(1)}%;font-size:0.62rem;"></div>
                </div>
              </div>`;
          })
          .join("");

        return `
          <div class="chunker-group-block ${featured}">
            <div class="chunker-group-head">
              <strong class="mono" style="font-size:0.76rem;">${esc(ch)}</strong>
              <span class="mono" style="font-size:0.67rem;color:var(--ink-muted);">${sample.chunk_count || 0} chunks · ${(sample.avg_tokens_per_chunk || 0).toFixed(0)} avg tok</span>
            </div>
            ${barsHtml}
          </div>`;
      })
      .join("");
  }

  function renderLiveRagas() {
    const live = (state.results && state.results.live_ragas_eval) || {};
    const subtitle = document.getElementById("ragas-subtitle");
    const barsEl = document.getElementById("ragas-bars");
    const ledgerEl = document.getElementById("ragas-ledger");
    if (!barsEl || !ledgerEl) return;

    if (!live.executed) {
      barsEl.innerHTML = "<p>Live evaluation not present in ./data/results.json.</p>";
      return;
    }

    if (subtitle) {
      subtitle.textContent = `${live.provider} · Gen: ${live.generator_model} · Judge: ${live.evaluator_model} (polluted n=${live.system.n_questions}, single run)`;
    }

    const b = live.baseline;
    const s = live.system;
    const metrics = [
      {
        name: "Context Precision@5",
        base: b.context_precision,
        sys: s.context_precision,
        note: `${pct(b.context_precision)} → ${pct(s.context_precision)}`,
        sysClass: "bar-teal",
      },
      {
        name: "Micro Claim Faithfulness",
        base: b.micro_claim_faithfulness,
        sys: s.micro_claim_faithfulness,
        note: `${b.supported_claims}/${b.total_claims} (${pct(b.micro_claim_faithfulness)}) → ${s.supported_claims}/${s.total_claims} (${pct(s.micro_claim_faithfulness)})`,
        sysClass: "bar-teal",
      },
      {
        name: "Faithfulness (Macro Mean)",
        base: b.faithfulness,
        sys: s.faithfulness,
        note: `${pct(b.faithfulness)} → ${pct(s.faithfulness)}`,
        sysClass: "bar-teal",
      },
      {
        name: "Answer Relevancy (Embedding)",
        base: b.answer_relevancy,
        sys: s.answer_relevancy,
        note: `${pct(b.answer_relevancy)} → ${pct(s.answer_relevancy)}`,
        sysClass: "bar-amber",
      },
      {
        name: "Answer Relevancy (LLM Judge)",
        base: b.answer_relevancy_llm,
        sys: s.answer_relevancy_llm,
        note: `${pct(b.answer_relevancy_llm)} → ${pct(s.answer_relevancy_llm)}`,
        sysClass: "bar-amber",
      },
    ];

    barsEl.innerHTML = metrics
      .map(
        (m) => `
        <div class="bar-row">
          <div class="bar-meta"><span>${esc(m.name)}</span><span class="mono">${esc(m.note)}</span></div>
          <div class="bar-track" style="height:17px;margin-bottom:3px;"><div class="bar-fill bar-base" style="width:${(m.base * 100).toFixed(1)}%;font-size:0.62rem;">Baseline ${pct(m.base)}</div></div>
          <div class="bar-track" style="height:17px;"><div class="bar-fill ${m.sysClass}" style="width:${(m.sys * 100).toFixed(1)}%;font-size:0.62rem;">Guarded ${pct(m.sys)}</div></div>
        </div>`
      )
      .join("");

    const promptTokDelta = (((s.gen_prompt_tokens - b.gen_prompt_tokens) / b.gen_prompt_tokens) * 100).toFixed(1);
    ledgerEl.innerHTML = `
      <div class="table-wrap" style="box-shadow:none;">
        <table>
          <thead>
            <tr>
              <th>Operational Metric</th>
              <th class="num">Naive Baseline</th>
              <th class="num">Guarded System</th>
            </tr>
          </thead>
          <tbody>
            <tr><td>Verified atomic claims</td><td class="num">${b.supported_claims} / ${b.total_claims}</td><td class="num"><strong>${s.supported_claims} / ${s.total_claims}</strong></td></tr>
            <tr class="highlight-row"><td>Generator prompt tokens</td><td class="num">${b.gen_prompt_tokens.toLocaleString()}</td><td class="num"><strong>${s.gen_prompt_tokens.toLocaleString()} (${promptTokDelta}%)</strong></td></tr>
            <tr><td>Generator completion tokens</td><td class="num">${b.gen_completion_tokens.toLocaleString()}</td><td class="num">${s.gen_completion_tokens.toLocaleString()}</td></tr>
            <tr><td>Judge tokens (prompt + comp)</td><td class="num">${(b.eval_prompt_tokens + b.eval_completion_tokens).toLocaleString()}</td><td class="num">${(s.eval_prompt_tokens + s.eval_completion_tokens).toLocaleString()}</td></tr>
            <tr><td>Generator p50 / p95*</td><td class="num">${b.gen_latency_p50_ms.toFixed(0)} / ${b.gen_latency_p95_ms.toFixed(0)} ms</td><td class="num">${s.gen_latency_p50_ms.toFixed(0)} / ${s.gen_latency_p95_ms.toFixed(0)} ms</td></tr>
            <tr><td>Offline judge latency p50</td><td class="num">${(b.eval_latency_p50_ms / 1000).toFixed(1)} s</td><td class="num">${(s.eval_latency_p50_ms / 1000).toFixed(1)} s</td></tr>
            <tr><td>Upstream HF Router cost</td><td class="num">$${Number(b.total_cost_usd).toFixed(4)}</td><td class="num"><strong>$${Number(s.total_cost_usd).toFixed(4)}</strong></td></tr>
          </tbody>
        </table>
      </div>
      <div class="footnote" style="margin-top:0.7rem;">
        *Generator p95 at <code>n=50</code> on a shared external inference router reflects tail jitter/retries rather than prompt length alone.
      </div>`;
  }

  function metricBarCell(val, kind, n) {
    const w = Math.max(0, Math.min(100, Number(val || 0) * 100));
    const fillClass = kind === "good" ? "good" : kind === "bad" ? "bad" : "";
    const text = n ? pctCnt(val, n) : pct(val);
    return `
      <div class="mini-bar-wrap">
        <span>${text}</span>
        <div class="mini-bar-track"><div class="mini-bar-fill ${fillClass}" style="width:${w.toFixed(1)}%"></div></div>
      </div>`;
  }

  function renderPollutionTable() {
    const exp = (state.results && state.results.corpus_pollution_experiment) || {};
    const rows = exp[state.pollutionScope] || [];
    const tbody = document.getElementById("pollution-tbody");
    if (!tbody) return;

    tbody.innerHTML = rows
      .map((r) => {
        const isBaseline = r.chunker === "fixed-256" && r.pipeline === "vector";
        const isGuarded = r.penalize_deprecated === true;
        const cls = isGuarded ? "highlight-row" : isBaseline ? "baseline-row" : "";
        const badge = isGuarded
          ? ' <span class="tag tag-teal">system</span>'
          : isBaseline
            ? ' <span class="tag tag-amber">baseline</span>'
            : "";
        const n = r.n_questions;
        return `
          <tr class="${cls}">
            <td><strong>${esc(r.label)}</strong>${badge}</td>
            <td class="num">${pctCnt(r.recall_at_1, n)}</td>
            <td class="num">${metricBarCell(r.section_recall_at_1, "good", n)}</td>
            <td class="num">${pct(r.mrr_at_5)}</td>
            <td class="num">${metricBarCell(r.distractor_at_1, "bad", n)}</td>
            <td class="num">${metricBarCell(r.distractor_at_5, "bad")}</td>
            <td class="num">${Number(r.latency_p50_ms).toFixed(1)}</td>
          </tr>`;
      })
      .join("");
  }

  function renderRetrievalMatrix() {
    const rows = ((state.results && state.results.retrieval_matrix_clean) || []).filter(
      (r) => state.chunkerFilter === "all" || r.chunker === state.chunkerFilter
    );
    const showSat = state.showSaturatedCols;
    document.querySelectorAll("#matrix-table .sat-col").forEach((th) => {
      th.hidden = !showSat;
    });

    const tbody = document.getElementById("matrix-tbody");
    if (!tbody) return;
    tbody.innerHTML = rows
      .map((r) => {
        const isBest = r.chunker === "section-aware-semantic" && r.pipeline === "hybrid_rerank";
        const isBase = r.chunker === "fixed-256" && r.pipeline === "vector";
        const cls = isBest ? "highlight-row" : isBase ? "baseline-row" : "";
        const n = r.n_questions;
        return `
          <tr class="${cls}">
            <td class="mono">${esc(r.chunker)}</td>
            <td class="mono">${esc(r.pipeline)}${isBest ? ' <span class="tag tag-teal">system</span>' : isBase ? ' <span class="tag tag-amber">baseline</span>' : ""}</td>
            <td class="num">${r.chunk_count}</td>
            <td class="num">${Number(r.avg_tokens_per_chunk).toFixed(1)}</td>
            <td class="num">${pctCnt(r.recall_at_1, n)}</td>
            <td class="num sat-col" ${showSat ? "" : "hidden"}>${pct(r.recall_at_3)}</td>
            <td class="num sat-col" ${showSat ? "" : "hidden"}>${pct(r.recall_at_5)}</td>
            <td class="num">${metricBarCell(r.section_recall_at_1, "good", n)}</td>
            <td class="num">${pct(r.section_recall_at_5)}</td>
            <td class="num sat-col" ${showSat ? "" : "hidden"}>${pct(r.mrr_at_5)}</td>
            <td class="num sat-col" ${showSat ? "" : "hidden"}>${pct(r.ndcg_at_5)}</td>
            <td class="num">${Number(r.latency_p50_ms).toFixed(1)} / ${Number(r.latency_p95_ms).toFixed(1)}</td>
          </tr>`;
      })
      .join("");
  }

  function initBenchmarkControls() {
    document.querySelectorAll("#chart-metric-toggle button").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#chart-metric-toggle button").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.chartMetric = btn.getAttribute("data-metric");
        renderChunkerBars();
      });
    });

    document.querySelectorAll("#pollution-toggle button").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#pollution-toggle button").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.pollutionScope = btn.getAttribute("data-scope");
        renderPollutionTable();
      });
    });

    document.querySelectorAll("#chunker-filters button").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#chunker-filters button").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.chunkerFilter = btn.getAttribute("data-chunker");
        renderRetrievalMatrix();
      });
    });

    const satCheckbox = document.getElementById("show-saturated-cols");
    if (satCheckbox) {
      satCheckbox.addEventListener("change", (e) => {
        state.showSaturatedCols = Boolean(e.target.checked);
        renderRetrievalMatrix();
      });
    }
  }

  /* -------------------- Boot -------------------- */

  async function boot() {
    initTheme();
    initArchitectureControls();
    initWorkbenchControls();
    initBenchmarkControls();

    try {
      const [results, flow] = await Promise.all([
        fetchStaticJson("./data/results.json"),
        fetchStaticJson("./data/flow.json").catch(() => null),
      ]);
      state.results = results;
      state.flow = flow;

      renderKPIs(results);
      renderProvenance(results);
      renderHeadlineBars();
      renderChunkerBars();
      renderLiveRagas();
      renderPollutionTable();
      renderRetrievalMatrix();

      if (flow) {
        state.flowBeat = 5;
        renderFlowSvg();
      }

      const hashMatch = window.location.hash.match(/^#q=([A-Za-z0-9_-]+)$/);
      if (hashMatch) {
        openTraceById(decodeURIComponent(hashMatch[1]));
      } else {
        // Hydrate 50-query Trace Workbench right after first paint
        const loadIdle = window.requestIdleCallback || ((fn) => setTimeout(fn, 250));
        loadIdle(() => ensureTracesLoaded());
      }
    } catch (err) {
      const box = document.getElementById("error-box");
      if (box) {
        box.hidden = false;
        box.textContent = `Could not load static benchmark artifacts: ${err.message}`;
      }
    }
  }

  boot();
})();
