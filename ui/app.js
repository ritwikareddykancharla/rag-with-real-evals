/* RAG With Real Evals — CloudFront-Ready Interactive Inspector & Flow Replay */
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
    activeTab: "benchmarks",
    chartMetric: "section_recall_at_1",
    chunkerFilter: "all",
    showSaturatedCols: false,
    pollutionScope: "targeted_22_questions",
    categoryFilter: "delta",
    searchQuery: "",
    selectedQid: null,
    // Flow replay state
    flowMode: "stale_attack",
    flowBeat: 5, // start on final beat if reduced motion, else animated from 0 when in view
    flowPlaying: false,
    flowTimer: null,
    flowAutoPlayed: false,
    // Architecture zoom
    archZoom: 0, // 0 means Fit (100% container width)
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
    return `${pct(val)} <span style="color:var(--text-subtle);font-size:11px">(${cnt}/${n})</span>`;
  }

  function isLocalHost() {
    const h = window.location.hostname;
    return h === "localhost" || h === "127.0.0.1" || h === "::1";
  }

  async function fetchJsonSafe(staticUrl, localApiFallback) {
    const urls = [staticUrl];
    if (localApiFallback && isLocalHost()) {
      urls.push(localApiFallback);
    }
    let lastErr = null;
    for (const url of urls) {
      try {
        const res = await fetch(url, { headers: { Accept: "application/json" } });
        if (!res.ok) {
          lastErr = new Error(`${url} returned HTTP ${res.status}`);
          continue;
        }
        const ct = (res.headers.get("content-type") || "").toLowerCase();
        if (ct && !ct.includes("json") && !ct.includes("text/plain") && !ct.includes("octet-stream")) {
          lastErr = new Error(`${url} returned non-JSON content-type (${ct})`);
          continue;
        }
        return await res.json();
      } catch (err) {
        lastErr = err;
      }
    }
    throw lastErr || new Error(`Failed to load ${staticUrl}`);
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

  function animateNumber(el, from, to, suffix, decimals, durationMs) {
    if (!el) return;
    if (REDUCED_MOTION) {
      el.textContent = `${to.toFixed(decimals)}${suffix}`;
      return;
    }
    const start = performance.now();
    function tick(now) {
      const t = Math.min(1, (now - start) / durationMs);
      const eased = 1 - Math.pow(1 - t, 3);
      const cur = from + (to - from) * eased;
      el.textContent = `${cur.toFixed(decimals)}${suffix}`;
      if (t < 1) requestAnimationFrame(tick);
    }
    requestAnimationFrame(tick);
  }

  /* -------------------- Theme -------------------- */

  function initTheme() {
    const btn = document.getElementById("theme-toggle");
    const syncLabel = (theme) => {
      btn.textContent = theme === "dark" ? "Light mode" : "Dark mode";
    };
    const current = document.documentElement.getAttribute("data-theme") || "light";
    syncLabel(current);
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

  /* -------------------- Provenance & Hero KPIs -------------------- */

  function renderProvenance(results) {
    const meta = results.meta || {};
    const live = results.live_ragas_eval || {};
    const mf = meta.dataset_manifest || {};
    const el = document.getElementById("provenance-bar");
    el.innerHTML = [
      `<span>Run UTC: <strong>${esc(meta.finished_utc || "n/a")}</strong> (single run, no CIs)</span>`,
      `<span>Corpus: <strong>${mf.corpus_docs || 0} active + ${mf.distractor_docs || 0} stale</strong> (seed ${mf.seed || ""})</span>`,
      `<span>Models: <strong>${esc(meta.embedder_model)}</strong> · <strong>${esc(meta.reranker_model)}</strong></span>`,
      live.executed
        ? `<span>Live Gen/Judge: <strong>${esc(live.generator_model)}</strong> / <strong>${esc(live.evaluator_model)}</strong></span>`
        : "",
    ]
      .filter(Boolean)
      .join("");
  }

  function renderKPIs(results) {
    const live = results.live_ragas_eval || {};
    const poll = results.corpus_pollution_experiment || {};
    const el = document.getElementById("kpi-grid");
    if (!live.executed) {
      el.innerHTML = `<div class="kpi-card"><div class="kpi-label">Benchmark Status</div><div class="kpi-value">Pending</div></div>`;
      return;
    }

    const base = live.baseline;
    const sys = live.system;
    const targeted = poll.targeted_22_questions || [];
    const targBase = targeted.find((r) => r.chunker === "fixed-256" && r.pipeline === "vector") || targeted[0];
    const targUnguarded = targeted.find(
      (r) => r.chunker === "section-aware-semantic" && r.pipeline === "hybrid_rerank" && r.penalize_deprecated === false
    );
    const targSys = targeted.find((r) => r.penalize_deprecated === true) || targeted[targeted.length - 1];
    const tokenReductionPct =
      ((base.gen_prompt_tokens - sys.gen_prompt_tokens) / Math.max(1, base.gen_prompt_tokens)) * 100;

    const nAll = sys.n_questions || 50;
    const nTarg = (targSys && targSys.n_questions) || 22;
    const baseStaleTarg = targBase ? Math.round(targBase.distractor_at_1 * nTarg) : 0;
    const sysStaleTarg = targSys ? Math.round(targSys.distractor_at_1 * nTarg) : 0;
    const baseUnsup = (base.total_claims || 0) - (base.supported_claims || 0);
    const sysUnsup = (sys.total_claims || 0) - (sys.supported_claims || 0);

    el.innerHTML = `
      <div class="kpi-card">
        <div class="kpi-label">Section Recall@1 (n=${nAll})</div>
        <div class="kpi-main">
          <div>
            <span class="kpi-from">${pct(base.section_recall_at_1)}</span>
            <span class="kpi-arrow">&rarr;</span>
            <span class="kpi-value" id="kpi-sec-r1">${pct(sys.section_recall_at_1)}</span>
          </div>
          <span class="kpi-delta good">+${((sys.section_recall_at_1 - base.section_recall_at_1) * 100).toFixed(1)} pp</span>
        </div>
        <div class="kpi-sub">
          ${Math.round(base.section_recall_at_1 * nAll)}/${nAll} &rarr; ${Math.round(sys.section_recall_at_1 * nAll)}/${nAll} queries · Context Precision ${pct(base.context_precision)} &rarr; ${pct(sys.context_precision)}
        </div>
      </div>

      <div class="kpi-card">
        <div class="kpi-label">Stale Docs at Rank #1</div>
        <div class="kpi-main">
          <div>
            <span class="kpi-from">${pct(base.distractor_at_1)}</span>
            <span class="kpi-arrow">&rarr;</span>
            <span class="kpi-value" id="kpi-dist-r1">${pct(sys.distractor_at_1)}</span>
          </div>
          <span class="kpi-delta good">${baseStaleTarg}/${nTarg} &rarr; ${sysStaleTarg}/${nTarg} targeted</span>
        </div>
        <div class="kpi-sub">
          Targeted top-5 stale: ${targBase ? pct(targBase.distractor_at_5) : "n/a"} (naive) / ${targUnguarded ? pct(targUnguarded.distractor_at_5) : "n/a"} (unguarded) &rarr; ${targSys ? pct(targSys.distractor_at_5) : "n/a"} (guard)
        </div>
      </div>

      <div class="kpi-card">
        <div class="kpi-label">Polluted Recall@1 &amp; Tokens</div>
        <div class="kpi-main">
          <div>
            <span class="kpi-from">${pct(base.recall_at_1)}</span>
            <span class="kpi-arrow">&rarr;</span>
            <span class="kpi-value" id="kpi-poll-r1">${pct(sys.recall_at_1)}</span>
          </div>
          <span class="kpi-delta good">&minus;${tokenReductionPct.toFixed(1)}% prompt tokens</span>
        </div>
        <div class="kpi-sub">
          ${Math.round(base.recall_at_1 * nAll)}/${nAll} &rarr; ${Math.round(sys.recall_at_1 * nAll)}/${nAll} docs · ${base.gen_prompt_tokens.toLocaleString()} &rarr; ${sys.gen_prompt_tokens.toLocaleString()} gen prompt tok
        </div>
      </div>

      <div class="kpi-card">
        <div class="kpi-label">Ragas-Style Faithfulness</div>
        <div class="kpi-main">
          <div>
            <span class="kpi-from">${pct(base.faithfulness)}</span>
            <span class="kpi-arrow">&rarr;</span>
            <span class="kpi-value" id="kpi-faith">${pct(sys.faithfulness)}</span>
          </div>
          <span class="kpi-delta neutral">macro mean</span>
        </div>
        <div class="kpi-sub">
          Micro claims: ${pct(base.micro_claim_faithfulness)} (${base.supported_claims}/${base.total_claims}) &rarr; ${pct(sys.micro_claim_faithfulness)} (${sys.supported_claims}/${sys.total_claims}) · ${baseUnsup} vs ${sysUnsup} unsupported
        </div>
      </div>
    `;

    animateNumber(document.getElementById("kpi-sec-r1"), base.section_recall_at_1 * 100, sys.section_recall_at_1 * 100, "%", 1, 750);
    animateNumber(document.getElementById("kpi-dist-r1"), base.distractor_at_1 * 100, sys.distractor_at_1 * 100, "%", 1, 650);
    animateNumber(document.getElementById("kpi-poll-r1"), base.recall_at_1 * 100, sys.recall_at_1 * 100, "%", 1, 700);
    animateNumber(document.getElementById("kpi-faith"), base.faithfulness * 100, sys.faithfulness * 100, "%", 1, 750);
  }

  /* -------------------- Interactive Animated SVG Flow Diagram -------------------- */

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
        `<strong>Beat 1 / 6 — Query arrives:</strong> "${esc(sc.question)}" Gold target: <code>${esc(sc.gold_doc_ids.join(","))} · ${esc(sc.gold_section)}</code>. Both pipelines search the same 38-doc polluted corpus (28 active + 10 stale RFCs).`,
        `<strong>Beat 2 / 6 — Parallel Lexical + Dense Recall:</strong> On the naive lane, <code>fixed-256 + vector</code> ranks deprecated <code>${esc(naiveTop.doc_id)}</code> (<strong>${naiveTop.score.toFixed(3)}</strong>) above active <code>${esc(naiveSecond.doc_id)}</code> (${naiveSecond.score.toFixed(3)}). On our system, BM25 scores deprecated <code>${esc(bmTop.doc_id)}</code> highest (<strong>${bmTop.score}</strong>), while BGE-small vector surfaces active <code>${esc(vecTop.doc_id)}</code> (${vecTop.score.toFixed(3)}).`,
        `<strong>Beat 3 / 6 — Reciprocal Rank Fusion (k=60):</strong> Merges BM25 top-12 and BGE-small top-12 into a 12-candidate pool. Chips found in both lanes (marked <code>2x</code>) float to the top: active <code>${esc(top1.doc_id)}</code> (${top1.rrf_score.toFixed(4)}) and stale <code>${esc(top2.doc_id)}</code> (${top2.rrf_score.toFixed(4)}) are nearly dead even.`,
        `<strong>Beat 4 / 6 — MiniLM Cross-Encoder Rescoring:</strong> Jointly attends to <code>(query, chunk)</code> across all 12 candidates. Before the guard, active <code>${esc(top1.doc_id)}</code> scores <strong>${top1.ce_pre_guard.toFixed(4)}</strong> vs stale <code>${esc(top2.doc_id)}</code> at <strong>${top2.ce_pre_guard.toFixed(4)}</strong> — a razor-thin <strong>0.0001</strong> margin.`,
        `<strong>Beat 5 / 6 — Deprecation Guard (&times;0.35):</strong> Attenuates <code>status == "deprecated"</code> scores by 0.35&times;. Stale <code>${esc(top2.doc_id)}</code> drops from <strong>${top2.ce_pre_guard.toFixed(3)} &rarr; ${top2.ce_post_guard.toFixed(3)}</strong> and stays dimmed at rank #2 (demoted, not deleted), leaving active <code>${esc(top1.doc_id)}</code> cleanly at rank #1 (<strong>${top1.ce_post_guard.toFixed(3)}</strong>).`,
        `<strong>Beat 6 / 6 — Grounded Answer &amp; Offline Ragas Verifier:</strong> System cites <code>250 ms</code> and port <code>9443</code> with <strong>${sysLive.supported_claims}/${sysLive.total_claims}</strong> claims verified and <strong>${pct(sysLive.context_precision)}</strong> Context Precision. Honest note: Naive ranked stale #1 (Context Precision fell to <strong>${pct(baseLive.context_precision)}</strong>), yet still emitted 250 / 9443 only because <code>generator.py</code> passes <code>status</code> headers in both arms.`,
      ];
    }

    return [
      `<strong>Beat 1 / 6 — Clean Query (No Distractor):</strong> "${esc(sc.question)}" Gold target: <code>${esc(sc.gold_doc_ids.join(","))} · ${esc(sc.gold_section)}</code>. Tests whether chunking and reranking isolate the exact error-code section.`,
      `<strong>Beat 2 / 6 — Parallel Lexical + Dense Recall:</strong> Naive <code>fixed-256 + vector</code> lands the wrong section (<code>${esc(naiveTop.section)}</code>, <strong>${naiveTop.score.toFixed(3)}</strong>) at rank #1. Our system's BM25 (<strong>${bmTop.score}</strong>) and BGE-small vector (<strong>${vecTop.score.toFixed(3)}</strong>) both hit <code>${esc(sc.gold_section)}</code> at #1.`,
      `<strong>Beat 3 / 6 — Reciprocal Rank Fusion (k=60):</strong> Fuses BM25 and Vector top-12 lists. <code>${esc(top1.doc_id)} · ${esc(top1.section)}</code> appears #1 in both lanes (<code>2x</code>) and leads the 12-candidate pool at RRF <strong>${top1.rrf_score.toFixed(4)}</strong>.`,
      `<strong>Beat 4 / 6 — MiniLM Cross-Encoder Rescoring:</strong> Cross-encoder sharply separates the exact answer section (<strong>${top1.ce_pre_guard.toFixed(3)}</strong>) from the next-best section (<strong>${top2.ce_pre_guard.toFixed(3)}</strong>) — a 14&times; confidence gap.`,
      `<strong>Beat 5 / 6 — Deprecation Guard (&times;0.35):</strong> All top-5 candidates have <code>status == "active"</code> — pass-through with zero attenuation needed.`,
      `<strong>Beat 6 / 6 — Grounded Answer &amp; Offline Ragas Verifier:</strong> System achieves <strong>${sysLive.supported_claims}/${sysLive.total_claims}</strong> verified claims (<strong>${pct(sysLive.faithfulness)}</strong> Faithfulness, <strong>${pct(sysLive.context_precision)}</strong> Context Precision). Naive baseline missed the exact section at #1 and dropped to <strong>${baseLive.supported_claims}/${baseLive.total_claims}</strong> claims (<strong>${pct(baseLive.faithfulness)}</strong> Faithfulness, <strong>${pct(baseLive.context_precision)}</strong> Context Precision).`,
    ];
  }

  function svgChip(x, y, w, h, opts) {
    const isStale = opts.status === "deprecated";
    const isGold = opts.isGold;
    const fill = isStale
      ? "url(#stale-hatch)"
      : isGold
        ? "var(--accent-soft)"
        : "var(--surface)";
    const stroke = isStale
      ? "var(--bad)"
      : isGold
        ? "var(--accent)"
        : "var(--border-strong)";
    const barFill = isStale
      ? "var(--bad)"
      : isGold
        ? "var(--accent)"
        : "var(--neutral-bar)";
    const barW = Math.max(4, Math.min(w - 16, Math.round((opts.barFrac || 0) * (w - 16))));
    const opacity = opts.dimmed ? 0.65 : 1;

    const maxTitle = opts.maxTitle || Math.max(10, Math.floor((w - (opts.tag ? (opts.tagW || 34) + 18 : 16)) / 6.3));
    const maxSub = opts.maxSub || Math.max(8, Math.floor((w - 66) / 5.7));
    const title = opts.title.length > maxTitle ? opts.title.slice(0, maxTitle - 1) + "…" : opts.title;
    const subRaw = opts.sub || "";
    const sub = subRaw.length > maxSub ? subRaw.slice(0, maxSub - 1) + "…" : subRaw;
    const tagHtml = opts.tag
      ? `<rect x="${x + w - opts.tagW - 6}" y="${y + 3.5}" width="${opts.tagW}" height="12.5" rx="3" fill="${opts.tagBg}" />
         <text x="${x + w - opts.tagW / 2 - 6}" y="${y + 12.2}" text-anchor="middle" font-family="var(--mono)" font-size="8" font-weight="700" fill="${opts.tagFg}">${esc(opts.tag)}</text>`
      : "";

    const subY = y + h - 10;
    const barY = y + h - 5.5;
    return `
      <g class="svg-chip-group" opacity="${opacity}">
        <rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="${fill}" stroke="${stroke}" stroke-width="${isGold || isStale ? 1.5 : 1}" />
        <text x="${x + 8}" y="${y + 14.5}" class="svg-chip-text">${esc(title)}</text>
        ${tagHtml}
        <text x="${x + 8}" y="${subY}" class="svg-chip-sub">${esc(sub)}</text>
        <text x="${x + w - 8}" y="${subY}" text-anchor="end" class="svg-score">${esc(opts.scoreText)}</text>
        <rect x="${x + 8}" y="${barY}" width="${w - 16}" height="3.5" rx="2" fill="var(--surface-alt)" />
        <rect class="svg-bar-rect" x="${x + 8}" y="${barY}" width="${barW}" height="3.5" rx="2" fill="${barFill}" />
      </g>`;
  }

  function svgMovingPacket(pathD, color, durSec, active) {
    if (!active || REDUCED_MOTION) return "";
    return `
      <circle r="4.5" fill="${color}" class="svg-packet">
        <animateMotion dur="${durSec}s" repeatCount="indefinite" path="${pathD}" />
      </circle>`;
  }

  function renderFlowSvg() {
    const svg = document.getElementById("flow-svg");
    if (!svg || !state.flow) return;
    const sc = state.flow.scenarios[state.flowMode];
    if (!sc) return;

    const beat = state.flowBeat;
    const isAttack = state.flowMode === "stale_attack";

    // Update header/query/caption/scrubber
    const runDate = (state.flow.generated_from_run_utc || "2026-12-09").slice(0, 10);
    document.getElementById("flow-provenance").textContent =
      `Deterministic ONNX pool + recorded live verdicts (${sc.question_id}, run ${runDate}) · pool=${state.flow.candidate_pool} · guard ×${state.flow.deprecation_multiplier}`;
    document.getElementById("flow-query-text").textContent = sc.question;
    document.getElementById("flow-gold-chip").textContent = `Gold: ${sc.gold_doc_ids.join(", ")} · ${sc.gold_section}`;

    const captions = getFlowCaptions(sc, state.flowMode);
    document.getElementById("flow-caption").innerHTML = captions[beat] || "";

    document.querySelectorAll("#beat-scrubber .beat-pill").forEach((pill) => {
      const b = Number(pill.getAttribute("data-beat"));
      pill.classList.toggle("active", b === beat);
      pill.classList.toggle("done", b < beat);
    });

    const defsEl = svg.querySelector("defs");
    const defsMarkup = defsEl ? defsEl.outerHTML : "";

    // Keep future stages legible (0.50) rather than washed out
    const stageOp = (minBeat) => (beat >= minBeat ? 1 : 0.48);
    const stageStroke = (targetBeat, isBad = false) =>
      beat === targetBeat
        ? (isBad ? "var(--bad)" : "var(--accent)")
        : beat > targetBeat
          ? "var(--border-strong)"
          : "var(--border)";
    const stageSw = (targetBeat) => (beat === targetBeat ? 2.2 : 1.1);

    /* ---------- TOP LANE: NAIVE BASELINE (y = 10..168) ---------- */
    const naiveTop3 = sc.naive_top5.slice(0, 3);
    const naiveHasStaleRank1 = naiveTop3[0] && naiveTop3[0].status === "deprecated";
    const naiveEdge1 = "M 176 92 C 216 92, 224 92, 256 92";
    const naiveEdge2 = "M 426 92 C 462 92, 472 92, 504 92";
    const naiveEdge3 = "M 862 92 C 896 92, 908 92, 944 92";

    const naiveChipsHtml = naiveTop3
      .map((h, i) => {
        const y = 39 + i * 40;
        return svgChip(514, y, 338, 36, {
          title: `#${h.rank} ${h.doc_id}`,
          sub: h.section,
          status: h.status,
          isGold: h.is_gold_section,
          scoreText: `cos ${h.score.toFixed(3)}`,
          barFrac: h.score,
          tag: h.status === "deprecated" ? "STALE #1" : h.is_gold_doc ? "ACTIVE" : "",
          tagW: 54,
          tagBg: h.status === "deprecated" ? "var(--bad)" : "var(--good-soft)",
          tagFg: h.status === "deprecated" ? "#ffffff" : "var(--good)",
        });
      })
      .join("");

    const baseLive = sc.baseline_live;
    const naiveOutcomeColor = naiveHasStaleRank1 || baseLive.faithfulness < 0.9 ? "var(--bad)" : "var(--warn)";
    const naiveOutcomeHeadline = naiveHasStaleRank1
      ? `Rank #1 STALE · CP ${pct(baseLive.context_precision)}`
      : `Wrong Section #1 · F ${pct(baseLive.faithfulness)}`;
    const naiveOutcomeSub1 = naiveHasStaleRank1
      ? "Answer survived via status header"
      : "Missed Error Codes section";
    const naiveOutcomeSub2 = `${baseLive.supported_claims}/${baseLive.total_claims} claims · ${baseLive.gen_prompt_tokens.toLocaleString()} prompt tok`;

    /* ---------- BOTTOM LANE: THIS SYSTEM (y = 182..558) ---------- */
    const eQtoBm = "M 176 372 C 204 372, 206 278, 232 278";
    const eQtoVec = "M 176 372 C 204 372, 206 462, 232 462";
    const eBmToRrf = "M 426 278 C 450 278, 452 358, 472 358";
    const eVecToRrf = "M 426 462 C 450 462, 452 378, 472 378";
    const eRrfToCe = "M 656 368 C 674 368, 676 368, 692 368";
    const eCeToGuard = "M 876 368 C 894 368, 896 368, 912 368";
    const eGuardToAns = "M 1096 368 C 1104 368, 1106 368, 1112 368";

    // BM25 top 3
    const maxBm = Math.max(1, ...sc.bm25_top6.map((x) => x.score));
    const bm25Chips = sc.bm25_top6
      .slice(0, 3)
      .map((h, i) =>
        svgChip(240, 234 + i * 40, 178, 36, {
          title: `#${h.rank} ${h.doc_id}`,
          sub: h.section,
          status: h.status,
          isGold: h.is_gold_section,
          scoreText: h.score.toFixed(1),
          barFrac: h.score / maxBm,
          tag: h.status === "deprecated" ? "STALE" : "",
          tagW: 36,
          tagBg: "var(--bad)",
          tagFg: "#ffffff",
        })
      )
      .join("");

    // Vector top 3
    const vecChips = sc.vector_top6
      .slice(0, 3)
      .map((h, i) =>
        svgChip(240, 416 + i * 40, 178, 36, {
          title: `#${h.rank} ${h.doc_id}`,
          sub: h.section,
          status: h.status,
          isGold: h.is_gold_section,
          scoreText: h.score.toFixed(3),
          barFrac: h.score,
          tag: h.status === "deprecated" ? "STALE" : "",
          tagW: 36,
          tagBg: "var(--bad)",
          tagFg: "#ffffff",
        })
      )
      .join("");

    // RRF top 4
    const rrfTop4 = [...sc.pool_12].sort((a, b) => a.rrf_rank - b.rrf_rank).slice(0, 4);
    const maxRrf = Math.max(0.001, ...rrfTop4.map((x) => x.rrf_score || 0));
    const rrfChips = rrfTop4
      .map((c, i) =>
        svgChip(480, 250 + i * 54, 168, 48, {
          title: `#${c.rrf_rank} ${c.doc_id}`,
          sub: c.section,
          status: c.status,
          isGold: c.is_gold_section,
          scoreText: (c.rrf_score || 0).toFixed(4),
          barFrac: (c.rrf_score || 0) / maxRrf,
          tag: c.in_both_lanes ? "2x" : "1x",
          tagW: 24,
          tagBg: c.in_both_lanes ? "var(--accent)" : "var(--surface-alt)",
          tagFg: c.in_both_lanes ? "#ffffff" : "var(--text-muted)",
        })
      )
      .join("");

    // Cross-encoder pre-guard top 4
    const ceTop4 = [...sc.pool_12].sort((a, b) => a.pre_guard_rank - b.pre_guard_rank).slice(0, 4);
    const ceChips = ceTop4
      .map((c, i) =>
        svgChip(700, 250 + i * 54, 168, 48, {
          title: `#${c.pre_guard_rank} ${c.doc_id}`,
          sub: c.section,
          status: c.status,
          isGold: c.is_gold_section,
          scoreText: c.ce_pre_guard.toFixed(4),
          barFrac: c.ce_pre_guard,
          tag: c.status === "deprecated" ? "TIE" : "",
          tagW: 28,
          tagBg: "var(--bad)",
          tagFg: "#ffffff",
        })
      )
      .join("");

    // Deprecation guard post-guard top 4
    const guardTop4 = [...sc.pool_12].sort((a, b) => a.post_guard_rank - b.post_guard_rank).slice(0, 4);
    const guardChips = guardTop4
      .map((c, i) =>
        svgChip(920, 250 + i * 54, 168, 48, {
          title: `#${c.post_guard_rank} ${c.doc_id}`,
          sub: c.attenuated ? `${c.ce_pre_guard.toFixed(3)} → ${c.ce_post_guard.toFixed(3)}` : c.section,
          status: c.status,
          isGold: c.is_gold_section,
          scoreText: c.ce_post_guard.toFixed(3),
          barFrac: c.ce_post_guard,
          dimmed: c.attenuated,
          tag: c.attenuated ? "×0.35" : c.post_guard_rank === 1 ? "TOP 1" : "",
          tagW: 36,
          tagBg: c.attenuated ? "var(--bad)" : "var(--good)",
          tagFg: "#ffffff",
        })
      )
      .join("");

    const sysLive = sc.system_live;
    const ansLines = isAttack
      ? ["250 ms WAL sync", "port 9443 (mTLS)", `${sysLive.supported_claims}/${sysLive.total_claims} claims OK`, `CP ${pct(sysLive.context_precision)}`]
      : ["1-bit quant denied", "Tier-1 code/ID", `${sysLive.supported_claims}/${sysLive.total_claims} claims OK`, `F ${pct(sysLive.faithfulness)} · CP ${pct(sysLive.context_precision)}`];

    svg.innerHTML = `
      ${defsMarkup}

      <!-- TOP LANE: NAIVE BASELINE -->
      <rect x="8" y="10" width="1224" height="160" rx="10" fill="var(--flow-lane-naive)" stroke="var(--bad-border)" stroke-width="1" />
      <text x="20" y="29" class="svg-lane-title" fill="var(--bad)">NAIVE BASELINE · fixed-256 + dense vector only (no BM25, no cross-encoder, no deprecation guard)</text>

      <!-- Naive Query -->
      <g class="svg-stage-group" opacity="${stageOp(0)}">
        <rect x="20" y="54" width="156" height="78" rx="8" fill="var(--flow-node)" stroke="${stageStroke(0)}" stroke-width="${stageSw(0)}" />
        <text x="30" y="76" class="svg-stage-title">Query (${esc(sc.question_id)})</text>
        <text x="30" y="94" class="svg-stage-sub">${esc(sc.category)}</text>
        <text x="30" y="114" class="svg-stage-sub">38 docs · 100 chunks</text>
      </g>

      <path d="${naiveEdge1}" class="svg-edge ${beat === 1 ? "bad-active" : ""}" marker-end="${beat === 1 ? "url(#arrow-bad)" : "url(#arrow-muted)"}" />
      ${svgMovingPacket(naiveEdge1, "var(--bad)", 1.3, beat === 1)}

      <!-- Naive Dense Vector -->
      <g class="svg-stage-group" opacity="${stageOp(1)}">
        <rect x="256" y="54" width="170" height="78" rx="8" fill="var(--flow-node)" stroke="${stageStroke(1, naiveHasStaleRank1)}" stroke-width="${stageSw(1)}" />
        <text x="268" y="76" class="svg-stage-title">BGE-small Vector</text>
        <text x="268" y="94" class="svg-stage-sub">fixed-256 sliding window</text>
        <text x="268" y="114" class="svg-stage-sub">headers lost on chunks 2–4</text>
      </g>

      <path d="${naiveEdge2}" class="svg-edge ${beat >= 1 && beat <= 4 ? "bad-active" : ""}" marker-end="${beat >= 1 ? "url(#arrow-bad)" : "url(#arrow-muted)"}" />
      ${svgMovingPacket(naiveEdge2, "var(--bad)", 1.5, beat === 1 || beat === 2)}

      <!-- Naive Top-3 Retrieved -->
      <g class="svg-stage-group" opacity="${stageOp(1)}">
        <rect x="504" y="34" width="358" height="128" rx="8" fill="var(--flow-node)" stroke="${stageStroke(1, naiveHasStaleRank1)}" stroke-width="${stageSw(1)}" />
        ${naiveChipsHtml}
      </g>

      <path d="${naiveEdge3}" class="svg-edge ${beat === 5 ? "bad-active" : ""}" marker-end="${beat === 5 ? "url(#arrow-bad)" : "url(#arrow-muted)"}" />
      ${svgMovingPacket(naiveEdge3, "var(--bad)", 1.3, beat === 5)}

      <!-- Naive Outcome -->
      <g class="svg-stage-group" opacity="${stageOp(5)}">
        <rect x="944" y="42" width="276" height="104" rx="8" fill="var(--surface)" stroke="${naiveOutcomeColor}" stroke-width="${beat === 5 ? 2.2 : 1.2}" />
        <text x="958" y="65" class="svg-stage-title" fill="${naiveOutcomeColor}">${esc(naiveOutcomeHeadline)}</text>
        <text x="958" y="86" class="svg-chip-sub">${esc(naiveOutcomeSub1)}</text>
        <text x="958" y="106" class="svg-stage-sub">${esc(naiveOutcomeSub2)}</text>
        <text x="958" y="128" class="svg-stage-sub">Prompt: ${baseLive.gen_prompt_tokens.toLocaleString()} tok vs ${sysLive.gen_prompt_tokens.toLocaleString()} sys</text>
      </g>

      <!-- BOTTOM LANE: THIS SYSTEM -->
      <rect x="8" y="182" width="1224" height="378" rx="10" fill="var(--flow-lane)" stroke="var(--accent-border)" stroke-width="1.2" />
      <text x="20" y="202" class="svg-lane-title" fill="var(--accent)">THIS SYSTEM · section-aware-semantic + Hybrid RRF (k=60) + MiniLM Cross-Encoder + 0.35× Deprecation Guard</text>

      <!-- Col 1: Query -->
      <g class="svg-stage-group" opacity="${stageOp(0)}">
        <rect x="20" y="324" width="156" height="96" rx="8" fill="var(--flow-node-active)" stroke="${stageStroke(0)}" stroke-width="${stageSw(0)}" />
        <text x="30" y="348" class="svg-stage-title">1. Query Input</text>
        <text x="30" y="366" class="svg-stage-sub">${esc(sc.question_id)} · section-aware</text>
        <text x="30" y="384" class="svg-stage-sub">203 chunks (112.7 avg tok)</text>
        <text x="30" y="402" class="svg-stage-sub">status breadcrumb intact</text>
      </g>

      <!-- Edges Q -> BM25 & Vector -->
      <path d="${eQtoBm}" class="svg-edge ${beat === 1 ? "active" : ""}" marker-end="${beat >= 1 ? "url(#arrow-accent)" : "url(#arrow-muted)"}" />
      <path d="${eQtoVec}" class="svg-edge ${beat === 1 ? "active" : ""}" marker-end="${beat >= 1 ? "url(#arrow-accent)" : "url(#arrow-muted)"}" />
      ${svgMovingPacket(eQtoBm, "var(--accent)", 1.2, beat === 1)}
      ${svgMovingPacket(eQtoVec, "var(--accent-2)", 1.2, beat === 1)}

      <!-- Col 2A: BM25 Lane -->
      <g class="svg-stage-group" opacity="${stageOp(1)}">
        <rect x="232" y="212" width="194" height="168" rx="8" fill="var(--flow-node)" stroke="${stageStroke(1)}" stroke-width="${stageSw(1)}" />
        <text x="242" y="228" class="svg-stage-title">2a. Okapi BM25 Lexical</text>
        ${bm25Chips}
        <text x="242" y="370" class="svg-stage-sub">+9 others in top-12 · 0.4 ms</text>
      </g>

      <!-- Col 2B: Vector Lane -->
      <g class="svg-stage-group" opacity="${stageOp(1)}">
        <rect x="232" y="392" width="194" height="158" rx="8" fill="var(--flow-node)" stroke="${stageStroke(1)}" stroke-width="${stageSw(1)}" />
        <text x="242" y="408" class="svg-stage-title">2b. BGE-small Vector</text>
        ${vecChips}
        <text x="242" y="542" class="svg-stage-sub">+9 others in top-12 · ~18 ms</text>
      </g>

      <!-- Edges BM25/Vector -> RRF -->
      <path d="${eBmToRrf}" class="svg-edge ${beat === 2 ? "active" : ""}" marker-end="${beat >= 2 ? "url(#arrow-accent)" : "url(#arrow-muted)"}" />
      <path d="${eVecToRrf}" class="svg-edge ${beat === 2 ? "active" : ""}" marker-end="${beat >= 2 ? "url(#arrow-accent)" : "url(#arrow-muted)"}" />
      ${svgMovingPacket(eBmToRrf, "var(--accent)", 1.15, beat === 2)}
      ${svgMovingPacket(eVecToRrf, "var(--accent-2)", 1.15, beat === 2)}

      <!-- Col 3: RRF Fusion -->
      <g class="svg-stage-group" opacity="${stageOp(2)}">
        <rect x="472" y="222" width="184" height="286" rx="8" fill="var(--flow-node)" stroke="${stageStroke(2)}" stroke-width="${stageSw(2)}" />
        <text x="482" y="240" class="svg-stage-title">3. RRF Fusion (k=60)</text>
        ${rrfChips}
        <text x="482" y="492" class="svg-stage-sub">+8 others (pool=12) · &lt;1 ms</text>
      </g>

      <!-- Edge RRF -> Cross-Encoder -->
      <path d="${eRrfToCe}" class="svg-edge ${beat === 3 ? "active" : ""}" marker-end="${beat >= 3 ? "url(#arrow-accent)" : "url(#arrow-muted)"}" />
      ${svgMovingPacket(eRrfToCe, "var(--accent)", 1.0, beat === 3)}

      <!-- Col 4: MiniLM Cross-Encoder -->
      <g class="svg-stage-group" opacity="${stageOp(3)}">
        <rect x="692" y="222" width="184" height="286" rx="8" fill="var(--flow-node)" stroke="${stageStroke(3)}" stroke-width="${stageSw(3)}" />
        <text x="702" y="240" class="svg-stage-title">4. MiniLM Rerank</text>
        ${ceChips}
        <text x="702" y="492" class="svg-stage-sub">${isAttack ? "0.9972 vs 0.9971 tie!" : "0.994 vs 0.071 gap"}</text>
      </g>

      <!-- Edge CE -> Guard -->
      <path d="${eCeToGuard}" class="svg-edge ${beat === 4 ? (isAttack ? "bad-active" : "active") : ""}" marker-end="${beat >= 4 ? (isAttack ? "url(#arrow-bad)" : "url(#arrow-accent)") : "url(#arrow-muted)"}" />
      ${svgMovingPacket(eCeToGuard, isAttack ? "var(--bad)" : "var(--good)", 1.0, beat === 4)}

      <!-- Col 5: Deprecation Guard -->
      <g class="svg-stage-group" opacity="${stageOp(4)}">
        <rect x="912" y="222" width="184" height="286" rx="8" fill="var(--flow-node)" stroke="${stageStroke(4, isAttack)}" stroke-width="${stageSw(4)}" />
        <text x="922" y="240" class="svg-stage-title">5. Guard (&times;0.35)</text>
        ${guardChips}
        <text x="922" y="492" class="svg-stage-sub">${isAttack ? "stale demoted to #2" : "all active pass-through"}</text>
      </g>

      <!-- Edge Guard -> Answer -->
      <path d="${eGuardToAns}" class="svg-edge ${beat === 5 ? "active" : ""}" />

      <!-- Col 6: Grounded Answer & Verifier -->
      <g class="svg-stage-group" opacity="${stageOp(5)}">
        <rect x="1112" y="244" width="110" height="242" rx="8" fill="var(--good-soft)" stroke="var(--good)" stroke-width="${beat === 5 ? 2.2 : 1.2}" />
        <text x="1122" y="266" class="svg-stage-title" fill="var(--good)">6. Verified</text>
        <text x="1122" y="284" class="svg-stage-sub">Llama-3.1-8B</text>
        <line x1="1122" y1="295" x2="1212" y2="295" stroke="var(--good-border)" />
        <text x="1122" y="317" class="svg-chip-text">${esc(ansLines[0])}</text>
        <text x="1122" y="337" class="svg-chip-text">${esc(ansLines[1])}</text>
        <line x1="1122" y1="354" x2="1212" y2="354" stroke="var(--good-border)" />
        <text x="1122" y="376" class="svg-stage-title" fill="var(--good)">Ragas Judge</text>
        <text x="1122" y="396" class="svg-chip-text">${esc(ansLines[2])}</text>
        <text x="1122" y="416" class="svg-chip-text">${esc(ansLines[3])}</text>
        <text x="1122" y="446" class="svg-stage-sub">${sysLive.gen_prompt_tokens.toLocaleString()} tok</text>
        <text x="1122" y="464" class="svg-stage-sub">(offline judge)</text>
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

  function initFlowControls() {
    document.querySelectorAll("#flow-mode-toggle .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#flow-mode-toggle .seg-btn").forEach((b) => {
          b.classList.remove("active");
          b.setAttribute("aria-selected", "false");
        });
        btn.classList.add("active");
        btn.setAttribute("aria-selected", "true");
        stopFlowPlayback();
        state.flowMode = btn.getAttribute("data-mode");
        state.flowBeat = REDUCED_MOTION ? 5 : 0;
        renderFlowSvg();
        if (!REDUCED_MOTION) startFlowPlayback();
      });
    });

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
      const qid = state.flow && state.flow.scenarios[state.flowMode]
        ? state.flow.scenarios[state.flowMode].question_id
        : "q002";
      openTraceById(qid);
    });

    const wrap = document.getElementById("flow-svg-wrap");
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

    // Autoplay once when scrolled into view; pause when off-screen
    if (typeof IntersectionObserver !== "undefined") {
      const panel = document.getElementById("watch-it-flow");
      const obs = new IntersectionObserver(
        (entries) => {
          entries.forEach((entry) => {
            if (entry.isIntersecting && !state.flowAutoPlayed && !REDUCED_MOTION && state.flow) {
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
      obs.observe(panel);
    }
  }

  /* -------------------- Animated Chunker Comparison Bars -------------------- */

  function renderChunkerBars() {
    const el = document.getElementById("chunker-bars");
    const caveatEl = document.getElementById("chart-caveat");
    if (!state.results || !el) return;

    const rows = state.results.retrieval_matrix_clean || [];
    const metric = state.chartMetric;
    const chunkers = ["fixed-256", "recursive-512", "section-aware-semantic"];
    const pipelines = ["bm25", "vector", "hybrid", "hybrid_rerank"];

    const isPct = metric === "section_recall_at_1" || metric === "section_recall_at_5";
    const maxVal = isPct
      ? 1.0
      : Math.max(1, ...rows.map((r) => Number(r[metric] || 0)));

    const caveats = {
      section_recall_at_1:
        "Note: Section R@1 on fixed-256/recursive-512 is partly a midpoint-labeling artifact (_infer_section_for_slice). On section-aware chunks, BM25 alone (72.0%) beats hybrid RRF (64.0%), while MiniLM cross-encoder reranking lifts Section R@1 to 82.0% (41/50).",
      section_recall_at_5:
        "Section R@5 reaches 100.0% for section-aware hybrid/rerank vs 20–22% for fixed-256 and 34% for recursive-512.",
      latency_p50_ms:
        "Measured on Apple Silicon CPU ONNX Runtime (single run). Compact section-aware chunks (120 avg tok clean) make MiniLM cross-encoder reranking 3.6× faster than recursive-512 (389.8 ms vs 1,389.4 ms).",
      avg_tokens_per_chunk:
        "Shorter section-aware chunks (120.0 avg tokens clean; 112.7 polluted) reduce generator prompt tokens by 34.9% compared to fixed-256.",
    };
    caveatEl.textContent = caveats[metric] || "";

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
            const widthPct = Math.max(2, Math.min(100, (val / maxVal) * 100));
            const labelVal = isPct
              ? `${pct(val)} (${Math.round(val * row.n_questions)}/${row.n_questions})`
              : metric === "latency_p50_ms"
                ? `${val.toFixed(1)} ms`
                : `${val.toFixed(1)} tok`;
            const isSys = ch === "section-aware-semantic" && p === "hybrid_rerank";
            const isBase = ch === "fixed-256" && p === "vector";
            const fillCls = isSys ? "is-system" : isBase ? "is-baseline" : "";
            const tag = isSys
              ? ' <span class="badge badge-accent">system</span>'
              : isBase
                ? ' <span class="badge badge-warn">baseline</span>'
                : "";
            return `
              <div class="pipe-bar-item">
                <div class="pipe-bar-head">
                  <span class="mono">${esc(p)}${tag}</span>
                  <span class="mono" style="font-weight:600">${labelVal}</span>
                </div>
                <div class="pipe-bar-track">
                  <div class="pipe-bar-fill ${fillCls}" data-target-w="${widthPct.toFixed(1)}%" style="width:0%"></div>
                </div>
              </div>`;
          })
          .join("");

        return `
          <div class="chunker-card ${featured}">
            <div class="chunker-card-head">
              <span class="chunker-name">${esc(ch)}</span>
              <span class="chunker-meta">${sample.chunk_count || 0} chunks · ${(sample.avg_tokens_per_chunk || 0).toFixed(0)} tok</span>
            </div>
            ${barsHtml}
          </div>`;
      })
      .join("");

    // Trigger smooth bar width transition on next frame
    requestAnimationFrame(() => {
      el.querySelectorAll(".pipe-bar-fill").forEach((bar) => {
        bar.style.width = bar.getAttribute("data-target-w");
      });
    });
  }

  /* -------------------- Tables & Live Ragas -------------------- */

  function metricBarCell(val, kind, n) {
    const w = Math.max(0, Math.min(100, Number(val || 0) * 100));
    const fillClass = kind === "good" ? "good" : kind === "bad" ? "bad" : "";
    const text = n ? pctCnt(val, n) : pct(val);
    return `
      <div class="metric-cell">
        <span>${text}</span>
        <div class="mini-bar-track"><div class="mini-bar-fill ${fillClass}" style="width:${w.toFixed(1)}%"></div></div>
      </div>`;
  }

  function renderPollutionTable() {
    const exp = state.results.corpus_pollution_experiment || {};
    const rows = exp[state.pollutionScope] || [];
    const tbody = document.getElementById("pollution-tbody");
    tbody.innerHTML = rows
      .map((r) => {
        const isBaseline = r.chunker === "fixed-256" && r.pipeline === "vector";
        const isGuarded = r.penalize_deprecated === true;
        const cls = isGuarded ? "highlight-row" : isBaseline ? "baseline-row" : "";
        const badge = isGuarded
          ? ' <span class="badge badge-accent">system</span>'
          : isBaseline
            ? ' <span class="badge badge-deprecated">baseline</span>'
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

  function renderLiveRagas() {
    const live = state.results.live_ragas_eval || {};
    const subtitle = document.getElementById("ragas-subtitle");
    const barsEl = document.getElementById("ragas-bars");
    const ledgerEl = document.getElementById("ragas-ledger");
    if (!live.executed) {
      barsEl.innerHTML = "<p>Live evaluation not present in results.json.</p>";
      return;
    }
    subtitle.textContent = `Evaluated on ${live.provider} — Generator: ${live.generator_model}, Judge: ${live.evaluator_model} (polluted corpus, n=${live.system.n_questions}, single run).`;

    const b = live.baseline;
    const s = live.system;
    const metrics = [
      {
        name: "Context Precision@5",
        base: b.context_precision,
        sys: s.context_precision,
        note: `${pct(b.context_precision)} → ${pct(s.context_precision)}`,
      },
      {
        name: "Micro Claim Faithfulness",
        base: b.micro_claim_faithfulness,
        sys: s.micro_claim_faithfulness,
        note: `${b.supported_claims}/${b.total_claims} (${pct(b.micro_claim_faithfulness)}) → ${s.supported_claims}/${s.total_claims} (${pct(s.micro_claim_faithfulness)})`,
      },
      {
        name: "Faithfulness (macro mean)",
        base: b.faithfulness,
        sys: s.faithfulness,
        note: `${pct(b.faithfulness)} → ${pct(s.faithfulness)}`,
      },
      {
        name: "Answer Relevancy (embedding)",
        base: b.answer_relevancy,
        sys: s.answer_relevancy,
        note: `${pct(b.answer_relevancy)} → ${pct(s.answer_relevancy)}`,
      },
      {
        name: "Answer Relevancy (LLM judge)",
        base: b.answer_relevancy_llm,
        sys: s.answer_relevancy_llm,
        note: `${pct(b.answer_relevancy_llm)} → ${pct(s.answer_relevancy_llm)}`,
      },
    ];

    barsEl.innerHTML = `
      <div style="display:flex;gap:14px;font-size:11.5px;color:var(--text-subtle);margin-bottom:10px">
        <span><span style="display:inline-block;width:10px;height:10px;border-radius:2px;background:var(--neutral-bar);opacity:0.72;margin-right:4px"></span>Naive Baseline</span>
        <span><span style="display:inline-block;width:10px;height:10px;border-radius:2px;background:var(--accent);margin-right:4px"></span>Guarded Hybrid Rerank</span>
      </div>
      ${metrics
        .map(
          (m) => `
          <div class="bar-row">
            <div class="bar-row-head">
              <span><strong>${esc(m.name)}</strong></span>
              <span class="mono">${esc(m.note)}</span>
            </div>
            <div class="bar-pair">
              <div class="bar-track"><div class="bar-fill base" style="width:${(m.base * 100).toFixed(1)}%"></div></div>
              <div class="bar-track"><div class="bar-fill sys" style="width:${(m.sys * 100).toFixed(1)}%"></div></div>
            </div>
          </div>`
        )
        .join("")}
    `;

    const promptTokDelta = (((s.gen_prompt_tokens - b.gen_prompt_tokens) / b.gen_prompt_tokens) * 100).toFixed(1);
    ledgerEl.innerHTML = `
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Operational Metric (Live API)</th>
              <th class="num">Naive Baseline</th>
              <th class="num">Guarded System</th>
            </tr>
          </thead>
          <tbody>
            <tr><td>Verified atomic claims</td><td class="num">${b.supported_claims} / ${b.total_claims}</td><td class="num">${s.supported_claims} / ${s.total_claims}</td></tr>
            <tr><td>Generator prompt tokens</td><td class="num">${b.gen_prompt_tokens.toLocaleString()}</td><td class="num">${s.gen_prompt_tokens.toLocaleString()} (${promptTokDelta}%)</td></tr>
            <tr><td>Generator completion tokens</td><td class="num">${b.gen_completion_tokens.toLocaleString()}</td><td class="num">${s.gen_completion_tokens.toLocaleString()}</td></tr>
            <tr><td>Judge tokens (prompt + comp)</td><td class="num">${(b.eval_prompt_tokens + b.eval_completion_tokens).toLocaleString()}</td><td class="num">${(s.eval_prompt_tokens + s.eval_completion_tokens).toLocaleString()}</td></tr>
            <tr><td>Generator latency p50 / p95*</td><td class="num">${b.gen_latency_p50_ms.toFixed(0)} / ${b.gen_latency_p95_ms.toFixed(0)} ms</td><td class="num">${s.gen_latency_p50_ms.toFixed(0)} / ${s.gen_latency_p95_ms.toFixed(0)} ms</td></tr>
            <tr><td>Offline judge latency p50</td><td class="num">${(b.eval_latency_p50_ms / 1000).toFixed(1)} s</td><td class="num">${(s.eval_latency_p50_ms / 1000).toFixed(1)} s</td></tr>
            <tr><td>Upstream HF Router cost</td><td class="num">$${Number(b.total_cost_usd).toFixed(4)}</td><td class="num">$${Number(s.total_cost_usd).toFixed(4)}</td></tr>
          </tbody>
        </table>
      </div>
      <p class="inline-caveat">*Generator p95 at n=50 on a shared external inference router reflects tail jitter/retries rather than prompt length alone.</p>`;
  }

  function renderRetrievalMatrix() {
    const rows = (state.results.retrieval_matrix_clean || []).filter(
      (r) => state.chunkerFilter === "all" || r.chunker === state.chunkerFilter
    );
    const showSat = state.showSaturatedCols;
    document.querySelectorAll("#matrix-table .sat-col").forEach((th) => {
      th.hidden = !showSat;
    });

    const tbody = document.getElementById("matrix-tbody");
    tbody.innerHTML = rows
      .map((r) => {
        const isBest = r.chunker === "section-aware-semantic" && r.pipeline === "hybrid_rerank";
        const isBase = r.chunker === "fixed-256" && r.pipeline === "vector";
        const cls = isBest ? "highlight-row" : isBase ? "baseline-row" : "";
        const n = r.n_questions;
        return `
          <tr class="${cls}">
            <td class="mono">${esc(r.chunker)}</td>
            <td class="mono">${esc(r.pipeline)}${isBest ? ' <span class="badge badge-accent">system</span>' : isBase ? ' <span class="badge badge-deprecated">baseline</span>' : ""}</td>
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

  /* -------------------- Lazy-Loaded Trace Inspector -------------------- */

  async function ensureTracesLoaded() {
    if (state.tracesLoaded || state.tracesLoading) return;
    state.tracesLoading = true;
    try {
      const payload = await fetchJsonSafe("./data/traces.json", "/v1/traces");
      state.traces = Array.isArray(payload) ? payload : payload.traces || [];
      state.tracesLoaded = true;
      const pill = document.getElementById("trace-count-pill");
      if (pill) pill.textContent = String(state.traces.length);
      renderTraceList();
    } catch (err) {
      const listEl = document.getElementById("query-list");
      if (listEl) listEl.innerHTML = `<div class="loading-box">Failed to load traces: ${esc(err.message)}</div>`;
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

  function renderSidePanel(title, side, isSystem) {
    const r = side.ragas;
    const scoreScale = isSystem ? "sigmoid (×0.35 if stale)" : "cosine";

    const chunksHtml = (side.retrieved_hits || [])
      .map((h, idx) => {
        const verdict = (r.chunk_verdicts || [])[idx];
        const relBadge = verdict
          ? verdict.relevant
            ? '<span class="badge badge-active">relevant</span>'
            : '<span class="badge badge-neutral">irrelevant</span>'
          : "";
        const isStale = h.status === "deprecated";
        const statusBadge = isStale
          ? '<span class="badge badge-deprecated">DEPRECATED</span>'
          : '<span class="badge badge-active">active</span>';
        const cleanBody = stripBreadcrumb(h.text);
        const clipped = cleanBody.length > 220 ? `${cleanBody.slice(0, 220)}…` : cleanBody;
        const snippetHtml = highlightValues(esc(clipped));
        return `
          <div class="chunk-row ${isStale ? "is-stale" : ""}">
            <div class="chunk-head">
              <div>
                <strong class="mono">#${h.rank} ${esc(h.doc_id)}</strong>
                <span class="mono" style="color:var(--text-subtle)">(${esc(h.section)})</span>
                ${statusBadge} ${relBadge}
              </div>
              <span class="mono" style="color:var(--text-subtle);font-size:11px">${scoreScale}: <strong>${Number(h.score).toFixed(3)}</strong></span>
            </div>
            <div class="chunk-snippet">${snippetHtml}</div>
          </div>`;
      })
      .join("");

    const claimsHtml = (r.claim_verdicts || []).length
      ? r.claim_verdicts
          .map(
            (cv) => `
            <div class="claim-row">
              <div>
                ${cv.supported ? '<span class="badge badge-active">SUPPORTED</span>' : '<span class="badge badge-deprecated">UNSUPPORTED</span>'}
                <span>${esc(cv.claim)}</span>
              </div>
              ${cv.reason ? `<div style="color:var(--text-subtle);margin-top:3px">${esc(cv.reason)}</div>` : ""}
            </div>`
          )
          .join("")
      : '<div class="claim-row" style="color:var(--text-subtle)">No atomic factual claims extracted.</div>';

    return `
      <div class="side-panel">
        <h4>
          <span>${esc(title)}</span>
          <span class="badge ${isSystem ? "badge-accent" : "badge-neutral"}">
            F ${pct(r.faithfulness)} · CP ${pct(r.context_precision)}
          </span>
        </h4>
        <div style="margin-bottom:8px;font-size:11px;color:var(--text-subtle)" class="mono">
          R@1=${pct(side.recall_at_1)} · SecR@1=${pct(side.section_recall_at_1)} · Dist@1=${pct(side.distractor_at_1)} · ${side.gen_prompt_tokens} prompt tok · ${Number(side.gen_latency_ms).toFixed(0)}ms
        </div>
        <div class="answer-box">${esc(side.answer)}</div>
        <div style="font-weight:650;font-size:12px;margin-bottom:6px">Faithfulness Claim Verdicts (${r.supported_claims}/${r.total_claims})</div>
        ${claimsHtml}
        <div style="font-weight:650;font-size:12px;margin:10px 0 6px">Retrieved Top-5 Chunks <span style="font-weight:400;color:var(--text-subtle)">(scale: ${scoreScale})</span></div>
        ${chunksHtml}
      </div>`;
  }

  function renderTraceDetail() {
    const detailEl = document.getElementById("trace-detail");
    const trace = state.traces.find((t) => t.question_id === state.selectedQid);
    if (!trace) {
      detailEl.innerHTML = '<div class="loading-box">Select a query from the list to inspect its live evaluation trace.</div>';
      return;
    }
    detailEl.innerHTML = `
      <div style="margin-bottom:10px;display:flex;flex-wrap:wrap;gap:6px;align-items:center">
        <span class="badge badge-accent">${esc(trace.question_id)}</span>
        <span class="badge badge-neutral">${esc(trace.category)}</span>
        <span class="badge badge-active">Gold: ${esc(trace.relevant_doc_ids.join(", "))} · ${esc(trace.relevant_section)}</span>
        ${trace.has_distractor ? '<span class="badge badge-deprecated">Stale Distractor Present</span>' : ""}
      </div>
      <h3 style="margin:0 0 10px;font-size:15px">${esc(trace.question)}</h3>
      <div class="ref-box">
        <strong>Reference Ground Truth:</strong> ${esc(trace.reference_answer)}
      </div>
      <div class="compare-cols">
        ${renderSidePanel("Naive Baseline (fixed-256 + vector)", trace.baseline, false)}
        ${renderSidePanel("System (section-aware + hybrid_rerank + guard)", trace.system, true)}
      </div>`;
  }

  function renderTraceList() {
    const listEl = document.getElementById("query-list");
    if (!state.tracesLoaded) {
      listEl.innerHTML = '<div class="loading-box">Loading 50 recorded traces...</div>';
      return;
    }
    const items = filteredTraces();
    if (!items.length) {
      listEl.innerHTML = '<div class="loading-box">No queries match the current filter.</div>';
      return;
    }
    if (!items.some((t) => t.question_id === state.selectedQid)) {
      state.selectedQid = items[0].question_id;
    }

    listEl.innerHTML = items
      .map((t) => {
        const sel = t.question_id === state.selectedQid;
        const bD = t.baseline.distractor_at_1 > 0;
        const secDelta = t.system.section_recall_at_1 > t.baseline.section_recall_at_1;
        const fDelta = Math.abs(t.system.ragas.faithfulness - t.baseline.ragas.faithfulness) > 0.01;
        return `
          <button type="button" role="option" aria-selected="${sel}" class="query-item ${sel ? "selected" : ""}" data-qid="${esc(t.question_id)}">
            <div class="query-item-top">
              <span class="mono" style="font-weight:700">${esc(t.question_id)}</span>
              <span style="display:flex;gap:4px;flex-wrap:wrap">
                ${bD ? '<span class="badge badge-deprecated">stale #1</span>' : ""}
                ${secDelta ? '<span class="badge badge-active">+SecR@1</span>' : ""}
                ${fDelta ? `<span class="badge badge-accent">F ${pct(t.baseline.ragas.faithfulness)}→${pct(t.system.ragas.faithfulness)}</span>` : ""}
              </span>
            </div>
            <div class="query-item-text">${esc(t.question)}</div>
          </button>`;
      })
      .join("");

    const buttons = Array.from(listEl.querySelectorAll(".query-item"));
    buttons.forEach((btn, idx) => {
      btn.addEventListener("click", () => {
        selectTrace(btn.getAttribute("data-qid"), true);
      });
      btn.addEventListener("keydown", (e) => {
        if (e.code === "ArrowDown" && idx + 1 < buttons.length) {
          e.preventDefault();
          buttons[idx + 1].focus();
          selectTrace(buttons[idx + 1].getAttribute("data-qid"), true);
        } else if (e.code === "ArrowUp" && idx > 0) {
          e.preventDefault();
          buttons[idx - 1].focus();
          selectTrace(buttons[idx - 1].getAttribute("data-qid"), true);
        }
      });
    });

    renderTraceDetail();
  }

  function selectTrace(qid, updateHash) {
    state.selectedQid = qid;
    if (updateHash) {
      try {
        history.replaceState(null, "", `#q=${encodeURIComponent(qid)}`);
      } catch (_e) {
        // ignore history error
      }
    }
    document.querySelectorAll("#query-list .query-item").forEach((el) => {
      const active = el.getAttribute("data-qid") === qid;
      el.classList.toggle("selected", active);
      el.setAttribute("aria-selected", String(active));
    });
    renderTraceDetail();
  }

  async function openTraceById(qid) {
    switchTab("traces");
    await ensureTracesLoaded();
    // Ensure filter includes requested qid
    if (!filteredTraces().some((t) => t.question_id === qid)) {
      state.categoryFilter = "all";
      state.searchQuery = "";
      document.getElementById("trace-search").value = "";
      document.querySelectorAll("#category-filters button").forEach((b) => {
        b.classList.toggle("active", b.getAttribute("data-cat") === "all");
      });
    }
    state.selectedQid = qid;
    renderTraceList();
    selectTrace(qid, true);
    document.getElementById("workspace").scrollIntoView({ behavior: REDUCED_MOTION ? "auto" : "smooth" });
  }

  /* -------------------- Tabs & Architecture Zoom -------------------- */

  function switchTab(tabName) {
    state.activeTab = tabName;
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      const active = btn.getAttribute("data-tab") === tabName;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    });
    document.querySelectorAll(".tab-pane").forEach((pane) => {
      const active = pane.id === `tab-${tabName}`;
      pane.classList.toggle("active", active);
      pane.hidden = !active;
    });
    if (tabName === "traces") {
      ensureTracesLoaded();
    }
  }

  function applyArchZoom() {
    const canvas = document.getElementById("arch-canvas");
    const label = document.getElementById("arch-zoom-label");
    if (!canvas || !label) return;
    if (state.archZoom === 0) {
      canvas.style.width = "100%";
      label.textContent = "Fit";
    } else {
      canvas.style.width = `${state.archZoom}%`;
      label.textContent = `${state.archZoom}%`;
    }
  }

  function wireControls() {
    // Tabs
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.getAttribute("data-tab")));
    });

    // Topbar jump links
    document.querySelectorAll("[data-jump-tab]").forEach((link) => {
      link.addEventListener("click", () => switchTab(link.getAttribute("data-jump-tab")));
    });

    // Chunker bar metric toggle
    document.querySelectorAll("#chart-metric-toggle .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#chart-metric-toggle .seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.chartMetric = btn.getAttribute("data-metric");
        renderChunkerBars();
      });
    });

    // Pollution scope toggle
    document.querySelectorAll("#pollution-toggle .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#pollution-toggle .seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.pollutionScope = btn.getAttribute("data-scope");
        renderPollutionTable();
      });
    });

    // Full matrix chunker filter + saturated columns
    document.querySelectorAll("#chunker-filters button").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#chunker-filters button").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.chunkerFilter = btn.getAttribute("data-chunker");
        renderRetrievalMatrix();
      });
    });

    document.getElementById("show-saturated-cols").addEventListener("change", (e) => {
      state.showSaturatedCols = Boolean(e.target.checked);
      renderRetrievalMatrix();
    });

    // Trace inspector filters
    document.querySelectorAll("#category-filters button").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#category-filters button").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.categoryFilter = btn.getAttribute("data-cat");
        renderTraceList();
      });
    });

    document.getElementById("trace-search").addEventListener("input", (e) => {
      state.searchQuery = e.target.value;
      renderTraceList();
    });

    // Architecture zoom controls
    document.getElementById("arch-zoom-in").addEventListener("click", () => {
      state.archZoom = state.archZoom === 0 ? 125 : Math.min(250, state.archZoom + 25);
      applyArchZoom();
    });
    document.getElementById("arch-zoom-out").addEventListener("click", () => {
      state.archZoom = state.archZoom === 0 ? 75 : Math.max(50, state.archZoom - 25);
      applyArchZoom();
    });
    document.getElementById("arch-zoom-fit").addEventListener("click", () => {
      state.archZoom = 0;
      applyArchZoom();
    });
    document.getElementById("arch-zoom-100").addEventListener("click", () => {
      state.archZoom = 100;
      applyArchZoom();
    });
  }

  /* -------------------- Boot -------------------- */

  async function boot() {
    initTheme();
    wireControls();
    initFlowControls();

    try {
      // Fast first paint: load lightweight results.json (34 KB) + flow.json (40 KB) first
      const [results, flow] = await Promise.all([
        fetchJsonSafe("./data/results.json", "/v1/results"),
        fetchJsonSafe("./data/flow.json", null).catch(() => null),
      ]);
      state.results = results;
      state.flow = flow;

      renderProvenance(results);
      renderKPIs(results);
      renderChunkerBars();
      renderPollutionTable();
      renderLiveRagas();
      renderRetrievalMatrix();

      if (flow) {
        state.flowBeat = REDUCED_MOTION ? 5 : 0;
        renderFlowSvg();
      }

      // Check URL hash deep-link (e.g. #q=q002)
      const hashMatch = window.location.hash.match(/^#q=([A-Za-z0-9_-]+)$/);
      if (hashMatch) {
        openTraceById(decodeURIComponent(hashMatch[1]));
      } else {
        // Lazy-load 1.16 MB traces.json after first paint during idle time
        const loadIdle = window.requestIdleCallback || ((fn) => setTimeout(fn, 600));
        loadIdle(() => ensureTracesLoaded());
      }
    } catch (err) {
      const box = document.getElementById("error-box");
      box.hidden = false;
      box.textContent = `Could not load benchmark artifacts: ${err.message}`;
    }
  }

  boot();
})();
