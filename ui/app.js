/* RAG With Real Evals — Interactive Pipeline Walkthrough, Trace Workbench & Benchmark Explorer */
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
    // §02 2-tab viewer
    archTab: "flow",
    archZoom: 1.0,
    flowMode: "stale_attack",
    flowBeat: 0,
    flowPlaying: false,
    flowTimer: null,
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

  function renderScaledBar(widthPct, fillCls, labelText, heightPx = 22, marginBottom = 0) {
    const w = Math.max(0, Math.min(100, Number(widthPct || 0)));
    const inside = w >= 30;
    const styleH = `height:${heightPx}px;${marginBottom ? `margin-bottom:${marginBottom}px;` : ""}`;
    const fontSz = heightPx <= 18 ? "font-size:0.62rem;" : "";
    return `
      <div class="bar-track" style="${styleH}">
        <div class="bar-fill ${fillCls}" style="width:${w.toFixed(1)}%;${fontSz}">${inside ? esc(labelText) : ""}</div>
        ${inside ? "" : `<span class="bar-out-label" style="left:calc(${w.toFixed(1)}% + 6px);${fontSz}">${esc(labelText)}</span>`}
      </div>`;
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

  function getPollutedRow(scope, matcher) {
    const rows = (state.results && state.results.corpus_pollution_experiment && state.results.corpus_pollution_experiment[scope]) || [];
    return rows.find(matcher) || null;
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

  /* -------------------- Hero KPIs & Run Metadata -------------------- */

  function renderKPIs(results) {
    const live = results.live_ragas_eval || {};
    const meta = results.meta || {};
    const mf = meta.dataset_manifest || {};

    const pill = document.getElementById("runtime-pill");
    if (pill && mf.corpus_docs) {
      pill.textContent = `${mf.corpus_docs + (mf.distractor_docs || 0)} Docs (${mf.distractor_docs || 0} Deprecated) · ${mf.golden_questions || 50} Recorded Queries`;
    }

    if (!live.executed) return;

    const base = live.baseline;
    const sys = live.system;
    const targBase = getPollutedRow("targeted_22_questions", (r) => r.chunker === "fixed-256" && r.pipeline === "vector");
    const targUnguarded = getPollutedRow(
      "targeted_22_questions",
      (r) => r.chunker === "section-aware-semantic" && r.pipeline === "hybrid_rerank" && r.penalize_deprecated === false
    );
    const targSys = getPollutedRow("targeted_22_questions", (r) => r.penalize_deprecated === true);
    const allBase = getPollutedRow("all_50_questions", (r) => r.chunker === "fixed-256" && r.pipeline === "vector");
    const allSys = getPollutedRow("all_50_questions", (r) => r.penalize_deprecated === true);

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
      elStaleSub.textContent = `Down from ${baseStaleTarg}/${nTarg} (${pct(targBase.distractor_at_1)}) · top-5 stale ${pct(targBase.distractor_at_5)} / ${targUnguarded ? pct(targUnguarded.distractor_at_5) : "18.2%"} → ${pct(targSys.distractor_at_5)}`;
    }

    const elRec = document.getElementById("kpi-rec");
    const elRecSub = document.getElementById("kpi-rec-sub");
    const baseRecCnt = Math.round(base.recall_at_1 * nAll);
    const sysRecCnt = Math.round(sys.recall_at_1 * nAll);
    if (elRec) elRec.textContent = `${pct(sys.recall_at_1)}`;
    if (elRecSub) {
      elRecSub.textContent = `Up from ${pct(base.recall_at_1)} (${baseRecCnt}/${nAll} → ${sysRecCnt}/${nAll}) · Context Precision@5: ${pct(base.context_precision)} → ${pct(sys.context_precision)}`;
    }

    const elTok = document.getElementById("kpi-tok");
    const elTokSub = document.getElementById("kpi-tok-sub");
    if (elTok) elTok.textContent = `−${tokenReductionPct.toFixed(1)}%`;
    if (elTokSub) {
      const avgBaseTok = allBase ? allBase.avg_tokens_per_chunk.toFixed(1) : "214.1";
      const avgSysTok = allSys ? allSys.avg_tokens_per_chunk.toFixed(1) : "112.7";
      elTokSub.textContent = `${base.gen_prompt_tokens.toLocaleString()} → ${sys.gen_prompt_tokens.toLocaleString()} API tok · ${avgSysTok} vs ${avgBaseTok} est. tok/chunk`;
    }

    const elLat = document.getElementById("kpi-lat");
    const elLatSub = document.getElementById("kpi-lat-sub");
    if (allBase && allSys) {
      const deltaMs = allSys.latency_p50_ms - allBase.latency_p50_ms;
      if (elLat) elLat.textContent = `+${Math.round(deltaMs)} ms`;
      if (elLatSub) {
        elLatSub.textContent = `${allBase.latency_p50_ms.toFixed(1)} ms (naive) → ${allSys.latency_p50_ms.toFixed(1)} ms (guarded, all ${nAll} polluted)`;
      }
    }
  }

  function renderProvenance(results) {
    const meta = results.meta || {};
    const live = results.live_ragas_eval || {};
    const mf = meta.dataset_manifest || {};
    const el = document.getElementById("provenance-bar");
    if (!el) return;
    el.innerHTML =
      `<strong>Run Metadata:</strong> ` +
      `Recorded UTC <strong>${esc(meta.finished_utc || "n/a")}</strong> (single run, no confidence intervals) · ` +
      `Corpus <strong>${mf.corpus_docs || 28} active + ${mf.distractor_docs || 10} deprecated</strong> (seed <code>${esc(mf.seed || "")}</code>) · ` +
      `Embedder <code>${esc(meta.embedder_model || "")}</code> · Reranker <code>${esc(meta.reranker_model || "")}</code>` +
      (live.executed
        ? ` · Generator <code>${esc(live.generator_model)}</code> / Judge <code>${esc(live.evaluator_model)}</code>.`
        : ".");
  }

  /* -------------------- §02 2-Tab Viewer (Interactive Flow + Architecture Diagram) -------------------- */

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
    const sortedRrf = [...sc.pool_12].sort((a, b) => a.rrf_rank - b.rrf_rank);
    const sortedCe = [...sc.pool_12].sort((a, b) => a.pre_guard_rank - b.pre_guard_rank);
    const sortedPost = [...sc.pool_12].sort((a, b) => a.post_guard_rank - b.post_guard_rank);
    const top1 = sortedPost[0];
    const top2 = sortedPost[1];
    const maxOtherCe = Math.max(...sortedCe.slice(2).map((c) => c.ce_pre_guard));
    const sysLive = sc.system_live;
    const baseLive = sc.baseline_live;

    if (isAttack) {
      const naiveMargin = (naiveTop.score - naiveSecond.score).toFixed(4);
      const ceMargin = Math.abs(top1.ce_pre_guard - top2.ce_pre_guard).toFixed(4);
      return [
        `<strong>Stage 1 / 6 — Chunking &amp; Query:</strong> "${esc(sc.question)}" Gold target: <code>${esc(sc.gold_doc_ids.join(", "))} · ${esc(sc.gold_section)}</code>. Both lanes search the 38-doc polluted index: <code>fixed-256</code> builds windows of up to 180 words that straddle headings, while <code>section-aware-semantic</code> splits on headings and prepends a provenance breadcrumb to every chunk.`,
        `<strong>Stage 2 / 6 — Parallel BM25 + BGE-Small Recall:</strong> Naive <code>fixed-256 + vector</code> puts deprecated <code>${esc(naiveTop.doc_id)}</code> (<strong>${naiveTop.score.toFixed(4)}</strong>) ahead of active <code>${esc(naiveSecond.doc_id)}</code> (${naiveSecond.score.toFixed(4)}) by <strong>${naiveMargin}</strong> cosine. On the guarded lane, BM25 ranks deprecated <code>${esc(bmTop.doc_id)}</code> #1 (<strong>${bmTop.score}</strong> vs <strong>${sc.bm25_top6[1].score}</strong>) because both share identical matching term counts and length normalization boosts the shorter legacy chunk (68 vs 86 tokens), while BGE-small surfaces active <code>${esc(vecTop.doc_id)}</code> #1 (<strong>${vecTop.score.toFixed(4)}</strong>) in the wrong section (<code>${esc(vecTop.section)}</code>).`,
        `<strong>Stage 3 / 6 — Reciprocal Rank Fusion (k=60):</strong> Computes <code>1/(60+r_bm25) + 1/(60+r_vec)</code> over top-12 lists and keeps the top 12. Dual-lane chunks (<code>2x</code>) always beat single-lane chunks (<code>2/72 = 0.0278 &gt; 1/61 = 0.0164</code>): active <code>${esc(sortedRrf[0].doc_id)}</code> (<strong>${sortedRrf[0].rrf_score.toFixed(4)}</strong>) and deprecated <code>${esc(sortedRrf[1].doc_id)}</code> (<strong>${sortedRrf[1].rrf_score.toFixed(4)}</strong>) float to #1 and #2.`,
        `<strong>Stage 4 / 6 — MiniLM Cross-Encoder Rescoring:</strong> Scores all 12 <code>(query, chunk)</code> pairs independently in one batched forward pass and applies a sigmoid. The other 10 candidates drop to <code>&le;${maxOtherCe.toFixed(4)}</code>, while active <code>${esc(top1.doc_id)}</code> (<strong>${top1.ce_pre_guard.toFixed(4)}</strong>) leads deprecated <code>${esc(top2.doc_id)}</code> (<strong>${top2.ce_pre_guard.toFixed(4)}</strong>) by just <strong>${ceMargin}</strong> due to sigmoid saturation—MiniLM ignores the <code>status: deprecated</code> header.`,
        `<strong>Stage 5 / 6 — Multiplicative Deprecation Guard (&times;0.35):</strong> Scales <code>status == "deprecated"</code> scores by <code>0.35&times;</code>. Deprecated <code>${esc(top2.doc_id)}</code> drops from <strong>${top2.ce_pre_guard.toFixed(4)} &rarr; ${top2.ce_post_guard.toFixed(4)}</strong> (staying at #2), widening the margin below active <code>${esc(top1.doc_id)}</code> (<strong>${top1.ce_post_guard.toFixed(4)}</strong>) from 0.0001 to <strong>${(top1.ce_post_guard - top2.ce_post_guard).toFixed(3)}</strong> while remaining above irrelevant active chunks so historical context is demoted rather than deleted.`,
        `<strong>Stage 6 / 6 — Generation &amp; Two-Call Judge:</strong> Guarded system cites <code>250 ms</code> and port <code>9443</code> with <strong>${sysLive.supported_claims}/${sysLive.total_claims}</strong> verified claims and <strong>${pct(sysLive.context_precision)}</strong> Context Precision@5. Naive baseline dropped to <strong>${pct(baseLive.context_precision)}</strong> Context Precision@5 (rank #1 stale), yet still generated <code>250 ms</code> / <code>9443</code> because <code>generator.py</code> passes <code>status</code> headers to both arms.`,
      ];
    }

    return [
      `<strong>Stage 1 / 6 — No-Distractor Query:</strong> "${esc(sc.question)}" Gold target: <code>${esc(sc.gold_doc_ids.join(", "))} · ${esc(sc.gold_section)}</code>. Tests how section boundaries and cross-encoder rescoring isolate an exact error-code section without any deprecated twin.`,
      `<strong>Stage 2 / 6 — Parallel BM25 + BGE-Small Recall:</strong> Naive <code>fixed-256 + vector</code> retrieves a window straddling four sections (labeled <code>${esc(naiveTop.section)}</code>, cosine <strong>${naiveTop.score.toFixed(4)}</strong>). On section-aware chunks, BM25 (<strong>${bmTop.score}</strong>) and BGE-small (<strong>${vecTop.score.toFixed(4)}</strong>) both rank <code>${esc(sc.gold_section)}</code> at #1.`,
      `<strong>Stage 3 / 6 — Reciprocal Rank Fusion (k=60):</strong> Sums <code>1/(60+r_bm25) + 1/(60+r_vec)</code>. Because <code>${esc(sortedRrf[0].doc_id)} · ${esc(sortedRrf[0].section)}</code> ranks #1 in both lanes (<code>1/61 + 1/61</code>), it leads the 12-candidate pool at <strong>${sortedRrf[0].rrf_score.toFixed(4)}</strong>.`,
      `<strong>Stage 4 / 6 — MiniLM Cross-Encoder Rescoring:</strong> Joint <code>(query, chunk)</code> scoring separates the exact error-code section (<strong>${top1.ce_pre_guard.toFixed(4)}</strong>) from the runner-up section (<strong>${top2.ce_pre_guard.toFixed(4)}</strong>), suppressing nearby sections of the same RFC.`,
      `<strong>Stage 5 / 6 — Multiplicative Deprecation Guard (&times;0.35):</strong> Every candidate in the top-5 pool has <code>status == "active"</code>, so the guard passes all scores through untouched.`,
      `<strong>Stage 6 / 6 — Generation &amp; Two-Call Judge:</strong> Guarded system verifies <strong>${sysLive.supported_claims}/${sysLive.total_claims}</strong> atomic claims (<strong>${pct(sysLive.faithfulness)}</strong> Faithfulness, <strong>${pct(sysLive.context_precision)}</strong> Context Precision@5). Baseline answered accurately too (<strong>${pct(baseLive.context_precision)}</strong> CP@5); its one unsupported claim (<strong>${baseLive.supported_claims}/${baseLive.total_claims}</strong>) was a chunk-ID citation meta-claim that the judge graded inconsistently.`,
    ];
  }

  function renderWalkthroughCards(sc, mode) {
    const grid = document.getElementById("walkthrough-grid");
    const activeLbl = document.getElementById("walkthrough-active-label");
    if (!grid || !sc) return;

    if (activeLbl) {
      activeLbl.textContent = `Active stage: ${state.flowBeat + 1} / 6 (${sc.question_id})`;
    }

    const isAttack = mode === "stale_attack";
    const naiveTop = sc.naive_top5[0];
    const naiveSecond = sc.naive_top5[1];
    const bmTop = sc.bm25_top6[0];
    const bmSecond = sc.bm25_top6[1];
    const vecTop = sc.vector_top6[0];
    const vecSecond = sc.vector_top6[1];
    const sortedRrf = [...sc.pool_12].sort((a, b) => a.rrf_rank - b.rrf_rank);
    const sortedCe = [...sc.pool_12].sort((a, b) => a.pre_guard_rank - b.pre_guard_rank);
    const sortedPost = [...sc.pool_12].sort((a, b) => a.post_guard_rank - b.post_guard_rank);
    const rrf1 = sortedRrf[0];
    const rrf2 = sortedRrf[1];
    const ce1 = sortedCe[0];
    const ce2 = sortedCe[1];
    const post1 = sortedPost[0];
    const post2 = sortedPost[1];
    const post3 = sortedPost[2];
    const maxOtherCe = Math.max(...sortedCe.slice(2).map((c) => c.ce_pre_guard));
    const baseLive = sc.baseline_live;
    const sysLive = sc.system_live;

    const allBase = getPollutedRow("all_50_questions", (r) => r.chunker === "fixed-256" && r.pipeline === "vector");
    const allSys = getPollutedRow("all_50_questions", (r) => r.penalize_deprecated === true);
    const naiveChunkCnt = allBase ? allBase.chunk_count : 100;
    const sysChunkCnt = allSys ? allSys.chunk_count : 203;
    const naiveAvgTok = allBase ? allBase.avg_tokens_per_chunk.toFixed(1) : "214.1";
    const sysAvgTok = allSys ? allSys.avg_tokens_per_chunk.toFixed(1) : "112.7";

    const stages = [
      {
        beat: 0,
        badge: "Stage 01 · chunking.py",
        title: "Section-Aware Chunking vs. Fixed-256 Windows",
        body:
          "<code>fixed-256</code> slices documents into sliding windows of up to 180 words (~239 est. tokens when full; 214.1 average across the 38-doc corpus including shorter tail chunks) with 24-word overlap, ignoring Markdown headings. A single window often straddles two to four sections, and later windows lose the document title and status. <code>section-aware-semantic</code> splits on <code>#</code>/<code>##</code>/<code>###</code> headings, breaks sections over 240 words on sentence boundaries, and prepends a provenance breadcrumb to every chunk.",
        formula:
          `[doc_id | title | service: <svc> | status: <active|deprecated> | version: <ver> | section: <heading>]\n<section body>`,
        workedLabel: `Worked on ${sc.question_id} (38-doc polluted index)`,
        worked: isAttack
          ? `<code>fixed-256</code> creates <strong>${naiveChunkCnt} chunks</strong> (${naiveAvgTok} est. tok/chunk). On <code>RFC-001</code>, chunk <code>00</code> holds both values, buried after the title, metadata, and Overview; the 24-word overlap repeats the <code>port 9443</code> sentence in chunk <code>01</code> (labeled <code>"Error Codes and Fencing"</code> by the midpoint rule). Both top-2 naive hits fall back to section label <code>"Document"</code> because whitespace-joined probes miss raw Markdown newlines. <code>section-aware-semantic</code> creates <strong>${sysChunkCnt} chunks</strong> (${sysAvgTok} est. tok/chunk) and keeps <code>Configuration and Limits</code> intact in one chunk.`
          : `<code>fixed-256</code> creates <strong>${naiveChunkCnt} chunks</strong> (${naiveAvgTok} est. tok/chunk). On <code>q013</code>, its rank #1 chunk (<code>RFC-027::fixed-256::01</code>) straddles four sections—including the full <code>## Error Codes and Limits</code> section—so midpoint labeling tags it <code>"${esc(naiveTop.section)}"</code>. <code>section-aware-semantic</code> (${sysChunkCnt} chunks, ${sysAvgTok} est. tok/chunk) isolates <code>${esc(sc.gold_section)}</code> cleanly.`,
        limit:
          "<strong>Why Section Recall@1 is 16% vs. 82%:</strong> The metric requires an exact match on the chunk's <code>section</code> field. Fixed windows lose for three reasons: boundary splitting, multi-section midpoint labeling, and <strong>21/50 rank-1 baseline chunks (90/250 top-5 hits) falling back to <code>\"Document\"</code></strong>, which cannot match any heading by construction.",
      },
      {
        beat: 1,
        badge: "Stage 02 · bm25.py + embeddings.py",
        title: "Parallel Recall: Dual-Granularity BM25 + BGE-Small Dense",
        body:
          "Standard lexical analyzers shred CLI flags and error codes on hyphens or underscores. <code>bm25.py</code> emits <strong>three token layers</strong> for compound identifiers: the full token (<code>--wal-sync-interval-ms=250</code>), the flag name left of <code>=</code> (<code>--wal-sync-interval-ms</code>), and alphanumeric sub-tokens (<code>wal</code>, <code>sync</code>, <code>interval</code>, <code>ms</code>). Rare flags carry high IDF under Okapi BM25 (<code>k1=1.5, b=0.75</code>). In parallel, <code>BAAI/bge-small-en-v1.5</code> computes cosine similarity over L2-normalized 384-dim embeddings to catch paraphrases.",
        formula:
          `BM25(q,d) = Σ IDF(t) · [tf·(k1+1)] / [tf + k1·(1 − b + b·|d|/avgdl)]\nDense(q,d) = cos(e_q, e_d) = e_q · e_d   (384-dim L2-normalized)`,
        workedLabel: `Worked on ${sc.question_id}`,
        worked: isAttack
          ? `<strong>BM25:</strong> ranks deprecated <code>${esc(bmTop.doc_id)}</code> #1 (<strong>${bmTop.score}</strong>) over active <code>${esc(bmSecond.doc_id)}</code> (<strong>${bmSecond.score}</strong>). Both chunks have identical counts for every matching query token, so BM25 length normalization (<code>b=0.75</code>) boosts the shorter legacy chunk (<strong>68</strong> BM25 tokens vs <strong>86</strong>).<br /><strong>BGE-small:</strong> ranks active <code>${esc(vecTop.doc_id)}</code> #1 (<strong>${vecTop.score.toFixed(4)}</strong>), but hits <code>${esc(vecTop.section)}</code> ahead of <code>${esc(vecSecond.section)}</code> (#2, <strong>${vecSecond.score.toFixed(4)}</strong>). Meanwhile naive <code>fixed-256 + vector</code> puts stale #1 by <strong>${(naiveTop.score - naiveSecond.score).toFixed(4)}</strong> cosine (<code>${naiveTop.score.toFixed(4)}</code> vs <code>${naiveSecond.score.toFixed(4)}</code>).`
          : `<strong>BM25:</strong> rare error code <code>ERR_VECTOR_QUANT_POLICY_DENIED</code> drives <code>${esc(bmTop.doc_id)} · ${esc(bmTop.section)}</code> to #1 (<strong>${bmTop.score}</strong> vs #2 <strong>${bmSecond.score}</strong>).<br /><strong>BGE-small:</strong> also puts <code>${esc(vecTop.doc_id)} · ${esc(vecTop.section)}</code> at #1 (<strong>${vecTop.score.toFixed(4)}</strong> vs #2 <strong>${vecSecond.score.toFixed(4)}</strong>).`,
        limit:
          "<strong>What Stage 2 cannot solve:</strong> BM25 has no concept of document recency and can favor a shorter deprecated chunk via length normalization; dense embeddings match broad topic well but blur exact parameter sections.",
      },
      {
        beat: 2,
        badge: "Stage 03 · retrieval.py",
        title: "Reciprocal Rank Fusion (RRF, k = 60)",
        body:
          "BM25 scores (unbounded, e.g. <code>40.15</code>) and cosine similarities (<code>0..1</code>) live on incompatible scales. RRF discards raw scores and sums reciprocal ranks across the BM25 and BGE-small lists—top-12 per lane in <code>hybrid_rerank</code> (up to 24 unique candidates truncated to 12), or top-15 per lane in plain <code>hybrid</code>. With <code>k=60</code>, the best possible single-lane score is <code>1/61 = 0.01639</code>, while the worst possible dual-lane score inside top-12 is <code>2/72 = 0.02778</code>—so <strong>every chunk found by both lanes outranks every single-lane hit</strong>.",
        formula:
          `RRF(d) = 1 / (60 + rank_bm25(d)) + 1 / (60 + rank_vec(d))\nDual-lane floor (top-12): 2/72 = 0.0278  >  Single-lane ceiling: 1/61 = 0.0164`,
        workedLabel: `Worked arithmetic on ${sc.question_id}`,
        worked: isAttack
          ? `<code>${esc(rrf1.doc_id)}</code> (BM25 #${rrf1.bm25_rank}, Vec #${rrf1.vector_rank}): <code>1/${60 + rrf1.bm25_rank} + 1/${60 + rrf1.vector_rank} = <strong>${rrf1.rrf_score.toFixed(5)}</strong></code> (#1).<br /><code>${esc(rrf2.doc_id)}</code> (BM25 #${rrf2.bm25_rank}, Vec #${rrf2.vector_rank}): <code>1/${60 + rrf2.bm25_rank} + 1/${60 + rrf2.vector_rank} = <strong>${rrf2.rrf_score.toFixed(5)}</strong></code> (#2).<br />Vector's #1 wrong section (<code>Architecture Context</code>) missed BM25 top-12, so it drops to <code>1/61 = 0.01639</code> (RRF rank #8).`
          : `<code>${esc(rrf1.doc_id)} · ${esc(rrf1.section)}</code> ranks #1 in both lanes (BM25 #${rrf1.bm25_rank}, Vec #${rrf1.vector_rank}): <code>1/61 + 1/61 = <strong>${rrf1.rrf_score.toFixed(5)}</strong></code> (#1). Runner-up <code>${esc(rrf2.section)}</code> (BM25 #${rrf2.bm25_rank}, Vec #${rrf2.vector_rank}) scores <code>1/${60 + rrf2.bm25_rank} + 1/${60 + rrf2.vector_rank} = <strong>${rrf2.rrf_score.toFixed(5)}</strong></code>.`,
        limit:
          "<strong>Why plain RRF trails BM25 on clean Section R@1 (64% vs 72%):</strong> Equal-weight rank averaging (top-15 fusion in plain <code>hybrid</code>) lets a weak dense rank pull down an exact-identifier BM25 match. RRF is a high-recall funnel (100% Section R@5), not a final ranker.",
      },
      {
        beat: 3,
        badge: "Stage 04 · reranker.py",
        title: "Cross-Encoder Rescoring (MiniLM-L-6-v2)",
        body:
          "Bi-encoders compress query and chunk into separate vectors before comparing them. <code>Xenova/ms-marco-MiniLM-L-6-v2</code> scores all <strong>12 <code>(query, chunk)</code> pairs independently in one batched forward pass</strong>—concatenating <code>[CLS] query [SEP] chunk [SEP]</code> so every query token attends directly to every chunk token—producing one relevance logit per candidate, mapped to <code>(0, 1)</code> via sigmoid.",
        formula:
          `logit_i = MiniLM([CLS] query [SEP] chunk_i [SEP])   (batched, i = 1..12)\nscore_i = σ(logit_i) = 1 / (1 + exp(−logit_i))`,
        workedLabel: `Worked scores on ${sc.question_id}`,
        worked: isAttack
          ? `MiniLM suppresses the other 10 candidates to <code>&le;${maxOtherCe.toFixed(4)}</code>, leaving active <code>${esc(ce1.doc_id)}</code> at <strong>${ce1.ce_pre_guard.toFixed(4)}</strong> and deprecated <code>${esc(ce2.doc_id)}</code> at <strong>${ce2.ce_pre_guard.toFixed(4)}</strong>—a <strong>${Math.abs(ce1.ce_pre_guard - ce2.ce_pre_guard).toFixed(4)}</strong> margin caused by sigmoid saturation (a logit difference of ~0.04).`
          : `MiniLM isolates <code>${esc(ce1.doc_id)} · ${esc(ce1.section)}</code> at <strong>${ce1.ce_pre_guard.toFixed(4)}</strong> and pushes the next-closest section (<code>${esc(ce2.section)}</code>) down to <strong>${ce2.ce_pre_guard.toFixed(4)}</strong>.`,
        limit:
          "<strong>Why cross-encoders still miss staleness:</strong> Even though the deprecated chunk starts with <code>status: deprecated</code>, MS MARCO cross-encoders are trained for topical passage relevance, not document lifecycle precedence.",
      },
      {
        beat: 4,
        badge: "Stage 05 · reranker.py",
        title: "Multiplicative Deprecation Guard (×0.35)",
        body:
          "After computing <code>σ(logit)</code>, any chunk with <code>status == \"deprecated\"</code> is multiplied by <code>0.35</code>; active chunks keep their raw score. (Plain un-reranked <code>hybrid</code> applies a separate <code>0.45×</code> factor in <code>retrieval.py</code>, which is disabled during <code>hybrid_rerank</code> so MiniLM sees unmodified candidates first.)",
        formula:
          `adjusted = σ(logit) × 0.35   if status == "deprecated" else σ(logit)`,
        workedLabel: `Why 0.35× instead of hard deletion (${sc.question_id})`,
        worked: isAttack
          ? `<code>${esc(post2.doc_id)}</code> drops from <strong>${post2.ce_pre_guard.toFixed(4)} &rarr; ${post2.ce_post_guard.toFixed(4)}</strong> (staying at #2), widening the margin below active <code>${esc(post1.doc_id)}</code> (<strong>${post1.ce_post_guard.toFixed(4)}</strong>) from 0.0001 to <strong>${(post1.ce_post_guard - post2.ce_post_guard).toFixed(3)}</strong> while staying above irrelevant active chunks (next highest: <strong>${post3.ce_post_guard.toFixed(4)}</strong>). Rank-1 stale hits were already <strong>0/22</strong> after reranking alone; the guard's measured effect is cutting targeted top-5 stale share from <strong>18.2% &rarr; 10.0%</strong> (<code>8.0% &rarr; 4.4%</code> overall) while keeping deprecated specs reachable when no active match exists.
          <div class="guard-scale" aria-label="Post-guard score shift number line">
            <div class="guard-scale-bar">
              <div class="guard-shift-bar" style="left:${(post2.ce_post_guard * 100).toFixed(1)}%;width:${Math.max(2, (post2.ce_pre_guard - post2.ce_post_guard) * 100).toFixed(1)}%;"></div>
              <div class="guard-marker" style="left:${Math.max(2, post3.ce_post_guard * 100).toFixed(1)}%;background:#64748B;" title="Next active chunk ${post3.ce_post_guard.toFixed(4)}"></div>
              <div class="guard-marker" style="left:${(post2.ce_post_guard * 100).toFixed(1)}%;background:#DC2626;" title="Deprecated post-guard ${post2.ce_post_guard.toFixed(4)}"></div>
              <div class="guard-marker is-ghost" style="left:${(post2.ce_pre_guard * 100).toFixed(1)}%;" title="Deprecated pre-guard ${post2.ce_pre_guard.toFixed(4)}"></div>
              <div class="guard-marker" style="left:${(post1.ce_post_guard * 100).toFixed(1)}%;background:#059669;" title="Active gold ${post1.ce_post_guard.toFixed(4)}"></div>
            </div>
            <div class="guard-scale-labels">
              <span>Next active: ${post3.ce_post_guard.toFixed(4)}</span>
              <span style="color:var(--fail);font-weight:700;">Stale: ${post2.ce_pre_guard.toFixed(4)} &rarr; ${post2.ce_post_guard.toFixed(4)}</span>
              <span style="color:var(--pass);font-weight:700;">Active gold: ${post1.ce_post_guard.toFixed(4)}</span>
            </div>
          </div>`
          : `All top-5 candidates on <code>${sc.question_id}</code> have <code>status == "active"</code> (top score <strong>${post1.ce_post_guard.toFixed(4)}</strong>, #2 <strong>${post2.ce_post_guard.toFixed(4)}</strong>), so the guard is a zero-cost pass-through with no false demotions.`,
        limit:
          "<strong>Trade-off:</strong> <code>0.35</code> is a fixed constant, not a tuned threshold. A soft multiplier makes the active-over-deprecated margin robust (an active match still needs &gt;0.35× its stale twin's score to win) without blinding queries about legacy migrations.",
      },
      {
        beat: 5,
        badge: "Stage 06 · generator.py + metrics.py",
        title: "Grounded Generation & Two-Call Judge Verification",
        body:
          "<code>Llama-3.1-8B-Instruct</code> receives the top-5 chunks wrapped with <code>id</code>, <code>doc</code>, and <code>status</code> headers. Offline evaluation uses <code>Qwen2.5-72B-Instruct</code> in two calls: <strong>Call 1</strong> sees only the question and answer, decomposing 1&ndash;6 atomic claims, 2 reverse-engineered questions, and a 0&ndash;1 relevancy score. <strong>Call 2</strong> sees the top-5 chunks, grading every claim <code>supported: true/false</code> (zero-claim refusals score <code>1.0</code>) and marking each chunk useful <code>v_i ∈ {0,1}</code>.",
        formula:
          `Faithfulness = supported_claims / total_claims   (macro = mean across 50 queries; micro = Σsup / Σtot)\nContext Precision@5 = [ Σ_{i=1..5} (Precision@i · v_i) ] / Σ v_i`,
        workedLabel: `Worked verification on ${sc.question_id}`,
        worked: isAttack
          ? `<strong>Baseline:</strong> rank #1 is deprecated (<code>v_1=0</code>), rank #2 is active (<code>v_2=1, P@2=1/2</code>), ranks #3&ndash;5 judged irrelevant (even though rank #5 repeats the port sentence) &rarr; <code>CP@5 = 0.5/1 = <strong>${pct(baseLive.context_precision)}</strong></code> (${baseLive.gen_prompt_tokens.toLocaleString()} prompt tok).<br /><strong>Guarded:</strong> rank #1 is active <code>RFC-001</code> (<code>v_1=1, P@1=1/1</code>) &rarr; <code>CP@5 = <strong>${pct(sysLive.context_precision)}</strong></code>, <strong>${sysLive.supported_claims}/${sysLive.total_claims}</strong> claims verified (${sysLive.gen_prompt_tokens.toLocaleString()} prompt tok, <code>&minus;32.7%</code>).`
          : `<strong>Baseline:</strong> answered accurately (<code>CP@5 = ${pct(baseLive.context_precision)}</code>, ${baseLive.gen_prompt_tokens.toLocaleString()} prompt tok); its one unsupported claim (<strong>${baseLive.supported_claims}/${baseLive.total_claims}</strong>, <code>F = ${pct(baseLive.faithfulness)}</code>) is a chunk-ID citation meta-claim (<em>"The policy is defined in RFC-027::fixed-256::01"</em>).<br /><strong>Guarded:</strong> <strong>${sysLive.supported_claims}/${sysLive.total_claims}</strong> claims supported (<code>F = ${pct(sysLive.faithfulness)}</code>, with its parallel citation claim marked supported), <code>CP@5 = ${pct(sysLive.context_precision)}</code>, ${sysLive.gen_prompt_tokens.toLocaleString()} prompt tok.`,
        limit:
          "<strong>Judge scope:</strong> Call 2 grades chunk relevance without a reference answer (differing from upstream Ragas). Because both arms received <code>status</code> headers in <code>generator.py</code>, baseline still extracted active values from lower ranks on <code>q001</code>, <code>q002</code>, and <code>q004</code> (on <code>q004</code>, its citation names <code>RFC-003::section-aware-semantic::01</code>, a section-aware ID not in its <code>fixed-256</code> context; cause undetermined).",
      },
    ];

    grid.innerHTML = stages
      .map((st) => {
        const isActive = st.beat === state.flowBeat;
        return `
          <div class="stage-card ${isActive ? "is-active" : ""}" data-stage-beat="${st.beat}" role="button" tabindex="0" aria-pressed="${isActive}">
            <div class="stage-card-head">
              <span class="tag ${isActive ? "tag-teal" : "tag-slate"}">${esc(st.badge)}</span>
              ${isActive ? '<span class="tag tag-pass">Viewing in Diagram</span>' : '<span class="mono" style="font-size:0.65rem;color:var(--ink-muted);">Click to focus</span>'}
            </div>
            <div class="stage-card-title">${esc(st.title)}</div>
            <p class="stage-card-body">${st.body}</p>
            <div class="stage-formula">${esc(st.formula)}</div>
            <div class="stage-worked">
              <span class="stage-worked-k">${esc(st.workedLabel)}</span>
              ${st.worked}
            </div>
            <div class="stage-limit">${st.limit}</div>
          </div>`;
      })
      .join("");

    grid.querySelectorAll(".stage-card[data-stage-beat]").forEach((card) => {
      const activate = () => {
        stopFlowPlayback();
        state.flowBeat = Number(card.getAttribute("data-stage-beat"));
        renderFlowSvg();
      };
      card.addEventListener("click", activate);
      card.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          activate();
        }
      });
    });
  }

  function svgChip(x, y, w, h, opts) {
    const isStale = opts.status === "deprecated";
    const isGold = opts.isGold;
    const fill = isStale ? "url(#stale-hatch)" : isGold ? "#CCFBF1" : "#FFFFFF";
    const stroke = isStale ? "#DC2626" : isGold ? "#0F766E" : "#0F172A";
    const barFill = isStale ? "#DC2626" : isGold ? "#0F766E" : "#64748B";
    const barW = Math.max(4, Math.min(w - 16, Math.round((opts.barFrac || 0) * (w - 16))));
    const opacity = opts.dimmed ? 0.68 : 1;

    const maxTitle = opts.maxTitle || Math.max(10, Math.floor((w - (opts.tag ? (opts.tagW || 34) + 18 : 16)) / 6.3));
    const maxSub = opts.maxSub || Math.max(8, Math.floor((w - 68) / 5.6));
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

  function syncFlowNavButtons() {
    const prevBtn = document.getElementById("flow-prev-btn");
    const nextBtn = document.getElementById("flow-next-btn");
    if (prevBtn) prevBtn.disabled = state.flowBeat <= 0;
    if (nextBtn) nextBtn.disabled = state.flowBeat >= 5;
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
      provEl.textContent = `Recorded pool + verdicts (${sc.question_id}, ${runDate}) · pool=${state.flow.candidate_pool} · guard ×${state.flow.deprecation_multiplier}`;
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
    syncFlowNavButtons();
    renderWalkthroughCards(sc, state.flowMode);

    const defsEl = svg.querySelector("defs");
    const defsMarkup = defsEl ? defsEl.outerHTML : "";

    const stageOp = (minBeat) => (beat >= minBeat ? 1 : 0.68);
    const stageStroke = (targetBeat, isBad = false) =>
      beat === targetBeat ? (isBad ? "#DC2626" : "#0F766E") : "#0F172A";
    const stageSw = (targetBeat) => (beat === targetBeat ? 2.6 : 2);

    const allBase = getPollutedRow("all_50_questions", (r) => r.chunker === "fixed-256" && r.pipeline === "vector");
    const allSys = getPollutedRow("all_50_questions", (r) => r.penalize_deprecated === true);
    const naiveChunkCount = allBase ? allBase.chunk_count : 100;
    const sysChunkCount = allSys ? allSys.chunk_count : 203;
    const sysAvgTok = allSys ? allSys.avg_tokens_per_chunk.toFixed(1) : "112.7";

    /* ---------- TOP LANE: NAIVE BASELINE (y = 10..172) ---------- */
    const naiveTop3 = sc.naive_top5.slice(0, 3);
    const naiveHasStaleRank1 = naiveTop3[0] && naiveTop3[0].status === "deprecated";
    const naiveEdge1 = "M 178 94 H 254";
    const naiveEdge2 = "M 426 94 H 502";
    const naiveEdge3 = "M 862 94 H 942";

    const naiveChipsHtml = naiveTop3
      .map((h, i) => {
        const y = 41 + i * 40;
        const staleTag = h.status === "deprecated" ? (h.rank === 1 ? "STALE #1" : "STALE") : "";
        return svgChip(514, y, 338, 36, {
          title: `#${h.rank} ${h.doc_id}`,
          sub: h.section,
          status: h.status,
          isGold: h.is_gold_section,
          scoreText: `cos ${h.score.toFixed(3)}`,
          barFrac: h.score,
          tag: staleTag || (h.is_gold_doc ? "ACTIVE" : ""),
          tagW: staleTag === "STALE #1" ? 54 : 44,
          tagBg: h.status === "deprecated" ? "#DC2626" : "#D1FAE5",
          tagFg: h.status === "deprecated" ? "#FFFFFF" : "#059669",
        });
      })
      .join("");

    const baseLive = sc.baseline_live;
    const naiveOutcomeColor = naiveHasStaleRank1 ? "#DC2626" : "#D97706";
    const naiveOutcomeFill = naiveHasStaleRank1 ? "#FEE2E2" : "#FEF3C7";
    const naiveOutcomeHeadline = naiveHasStaleRank1
      ? `Rank #1 STALE · CP ${pct(baseLive.context_precision)}`
      : `4-section chunk · CP ${pct(baseLive.context_precision)}`;
    const topSecLabel = naiveTop3[0].section.length > 22 ? `${naiveTop3[0].section.slice(0, 22)}…` : naiveTop3[0].section;
    const naiveOutcomeSub1 = naiveHasStaleRank1
      ? "Recovered active doc via status hdr"
      : `Labeled "${topSecLabel}"`;
    const naiveOutcomeSub2 = `${baseLive.supported_claims}/${baseLive.total_claims} claims · ${baseLive.gen_prompt_tokens.toLocaleString()} prompt tok`;

    /* ---------- BOTTOM LANE: GUARDED SYSTEM (y = 186..562) ---------- */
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
      .map((c, i) => {
        const bRank = c.bm25_rank ? `B#${c.bm25_rank}` : "B—";
        const vRank = c.vector_rank ? `V#${c.vector_rank}` : "V—";
        return svgChip(480, 252 + i * 54, 168, 48, {
          title: `#${c.rrf_rank} ${c.doc_id}`,
          sub: `${bRank} ${vRank} · ${c.section}`,
          status: c.status,
          isGold: c.is_gold_section,
          scoreText: (c.rrf_score || 0).toFixed(4),
          barFrac: (c.rrf_score || 0) / maxRrf,
          tag: c.in_both_lanes ? "2x" : "1x",
          tagW: 24,
          tagBg: c.in_both_lanes ? "#0F766E" : "#F1EDE4",
          tagFg: c.in_both_lanes ? "#FFFFFF" : "#0F172A",
        });
      })
      .join("");

    const ceTop4 = [...sc.pool_12].sort((a, b) => a.pre_guard_rank - b.pre_guard_rank).slice(0, 4);
    const isTop2Tie = ceTop4.length >= 2 && Math.abs(ceTop4[0].ce_pre_guard - ceTop4[1].ce_pre_guard) < 0.01;
    const ceChips = ceTop4
      .map((c, i) =>
        svgChip(700, 252 + i * 54, 168, 48, {
          title: `#${c.pre_guard_rank} ${c.doc_id}`,
          sub: c.section,
          status: c.status,
          isGold: c.is_gold_section,
          scoreText: c.ce_pre_guard.toFixed(4),
          barFrac: c.ce_pre_guard,
          tag: isTop2Tie && i < 2 ? "TIE" : "",
          tagW: 28,
          tagBg: "#D97706",
          tagFg: "#0F172A",
        })
      )
      .join("");
    const ceFooterText = isTop2Tie
      ? `${ceTop4[0].ce_pre_guard.toFixed(4)} vs ${ceTop4[1].ce_pre_guard.toFixed(4)} tie`
      : `${ceTop4[0].ce_pre_guard.toFixed(3)} vs ${ceTop4[1].ce_pre_guard.toFixed(3)} gap`;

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
      : ["1-bit quant off", "Tier-1 blocked", `${sysLive.supported_claims}/${sysLive.total_claims} claims`, `F ${pct(sysLive.faithfulness)}`];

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
        <text x="30" y="116" class="svg-stage-sub">38 docs · ${naiveChunkCount} chunks</text>
      </g>

      <path d="${naiveEdge1}" class="svg-edge ${beat === 1 ? "bad-active" : ""}" marker-end="${beat === 1 ? "url(#arrow-fail)" : "url(#arrow-muted)"}" />
      ${svgPacket(naiveEdge1, "#DC2626", 1.25, beat === 1)}

      <!-- Naive Dense Vector -->
      <g class="svg-stage-group" opacity="${stageOp(1)}">
        ${svgStageBox(256, 55, 168, 78, "#FFFFFF", stageStroke(1, naiveHasStaleRank1), stageSw(1))}
        <text x="268" y="77" class="svg-stage-title">BGE-small Vector</text>
        <text x="268" y="96" class="svg-stage-sub">180-word sliding win</text>
        <text x="268" y="116" class="svg-stage-sub">crosses ## headings</text>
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
        <text x="30" y="350" class="svg-stage-title">1. Chunk &amp; Query</text>
        <text x="30" y="368" class="svg-stage-sub">${esc(sc.question_id)} · section-aware</text>
        <text x="30" y="386" class="svg-stage-sub">${sysChunkCount} chunks (${sysAvgTok} tok)</text>
        <text x="30" y="404" class="svg-stage-sub">breadcrumb header</text>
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
        <text x="242" y="410" class="svg-stage-title">2b. BGE-small Vector</text>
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
        <text x="702" y="494" class="svg-stage-sub">${esc(ceFooterText)}</text>
      </g>

      <!-- Edge CE -> Guard -->
      <path d="${eCeToGuard}" class="svg-edge ${beat === 4 ? (isAttack ? "bad-active" : "active") : ""}" marker-end="${beat >= 4 ? (isAttack ? "url(#arrow-fail)" : "url(#arrow-teal)") : "url(#arrow-muted)"}" />
      ${svgPacket(eCeToGuard, isAttack ? "#DC2626" : "#059669", 1.0, beat === 4)}

      <!-- Col 5: Deprecation Guard -->
      <g class="svg-stage-group" opacity="${stageOp(4)}">
        ${svgStageBox(912, 224, 182, 286, "#FFFFFF", stageStroke(4, isAttack), stageSw(4))}
        <text x="922" y="242" class="svg-stage-title">5. Guard (&times;0.35)</text>
        ${guardChips}
        <text x="922" y="494" class="svg-stage-sub">${isAttack ? `${guardTop4[1].ce_pre_guard.toFixed(3)} → ${guardTop4[1].ce_post_guard.toFixed(3)} (stays #2)` : "all active pass-through"}</text>
      </g>

      <!-- Edge Guard -> Verified Answer -->
      <path d="${eGuardToAns}" class="svg-edge ${beat === 5 ? "active" : ""}" />
      ${svgPacket(eGuardToAns, "#059669", 0.85, beat === 5)}

      <!-- Col 6: Verified Answer & Judge -->
      <g class="svg-stage-group" opacity="${stageOp(5)}">
        ${svgStageBox(1108, 246, 114, 244, "#D1FAE5", "#059669", beat === 5 ? 2.6 : 2)}
        <text x="1116" y="268" class="svg-stage-title" fill="#059669">6. Answer</text>
        <text x="1116" y="286" class="svg-stage-sub">Llama-3.1-8B</text>
        <line x1="1116" y1="297" x2="1214" y2="297" stroke="#0F172A" stroke-width="1" />
        <text x="1116" y="319" class="svg-chip-text">${esc(ansLines[0])}</text>
        <text x="1116" y="339" class="svg-chip-text">${esc(ansLines[1])}</text>
        <line x1="1116" y1="356" x2="1214" y2="356" stroke="#0F172A" stroke-width="1" />
        <text x="1116" y="378" class="svg-stage-title" fill="#059669">2-Call Judge</text>
        <text x="1116" y="398" class="svg-chip-text">${esc(ansLines[2])}</text>
        <text x="1116" y="418" class="svg-chip-text">${esc(ansLines[3])}</text>
        <text x="1116" y="448" class="svg-stage-sub">${sysLive.gen_prompt_tokens.toLocaleString()} tok</text>
        <text x="1116" y="466" class="svg-stage-sub">Qwen2.5-72B</text>
      </g>
    `;
  }

  function updatePlayButtonUI() {
    const icon = document.getElementById("flow-play-icon");
    const label = document.getElementById("flow-play-label");
    if (!icon || !label) return;
    icon.innerHTML = state.flowPlaying ? "&#9646;&#9646;" : "&#9654;";
    label.textContent = state.flowPlaying ? "Pause" : "Auto-Step";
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
    }, 3800);
  }

  function initArchitectureControls() {
    // 2-tab switch
    document.querySelectorAll("[data-arch-tab]").forEach((btn) => {
      btn.addEventListener("click", () => switchArchTab(btn.getAttribute("data-arch-tab")));
    });

    // Diagram zoom controls
    document.getElementById("arch-zoom-out").addEventListener("click", () => applyExcalZoom(-0.15, false));
    document.getElementById("arch-zoom-reset").addEventListener("click", () => applyExcalZoom(0, true));
    document.getElementById("arch-zoom-in").addEventListener("click", () => applyExcalZoom(0.15, false));

    // Flow mode toggle: switch query and reset to Stage 1 so stepping starts cleanly
    document.querySelectorAll("[data-flow-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-flow-mode]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        stopFlowPlayback();
        state.flowMode = btn.getAttribute("data-flow-mode");
        state.flowBeat = 0;
        renderFlowSvg();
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
      state.flowBeat = Math.min(5, state.flowBeat + 1);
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
    const scoreScale = isSystem ? "sigmoid ×0.35 if stale" : "cosine";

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

        <div class="kv-k" style="margin-bottom:0.38rem;">Atomic Claim Breakdown (${r.supported_claims}/${r.total_claims} Supported)</div>
        <div class="trace-list" style="margin-bottom:0.85rem;">${claimsHtml}</div>

        <div class="kv-k" style="margin-bottom:0.35rem;">Retrieved Top-5 Chunks (${scoreScale})</div>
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
        ${trace.has_distractor ? '<span class="tag tag-amber">Deprecated Twin Present</span>' : '<span class="tag tag-pass">No Deprecated Twin</span>'}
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

  /* -------------------- §04 50-Query Benchmark -------------------- */

  function renderHeadlineBars() {
    const el = document.getElementById("headline-bars");
    if (!el || !state.results) return;
    const live = state.results.live_ragas_eval || {};
    if (!live.executed) return;

    const b = live.baseline;
    const s = live.system;
    const tBase = getPollutedRow("targeted_22_questions", (r) => r.chunker === "fixed-256" && r.pipeline === "vector");
    const tUnguarded = getPollutedRow(
      "targeted_22_questions",
      (r) => r.chunker === "section-aware-semantic" && r.pipeline === "hybrid_rerank" && r.penalize_deprecated === false
    );
    const tSys = getPollutedRow("targeted_22_questions", (r) => r.penalize_deprecated === true);
    if (!tBase || !tSys) return;

    const nAll = s.n_questions || 50;
    const nTarg = tSys.n_questions || 22;
    const sRecCnt = Math.round(s.recall_at_1 * nAll);
    const bRecCnt = Math.round(b.recall_at_1 * nAll);
    const sSecCnt = Math.round(s.section_recall_at_1 * nAll);
    const tSecCnt = Math.round(tSys.section_recall_at_1 * nTarg);
    const tokPctSys = (s.gen_prompt_tokens / Math.max(1, b.gen_prompt_tokens)) * 100;
    const tokRed = 100 - tokPctSys;

    el.innerHTML = `
      <div class="bar-row">
        <div class="bar-meta"><span>Polluted Doc Recall@1 (All ${nAll} Queries)</span><span class="mono">${pct(b.recall_at_1)} (${bRecCnt}/${nAll}) → ${pct(s.recall_at_1)} (${sRecCnt}/${nAll})</span></div>
        ${renderScaledBar(b.recall_at_1 * 100, "bar-base", `Naive ${pct(b.recall_at_1)}`, 22, 4)}
        ${renderScaledBar(s.recall_at_1 * 100, "bar-up", `Guarded ${pct(s.recall_at_1)} (${sRecCnt}/${nAll})`, 22, 0)}
      </div>

      <div class="bar-row">
        <div class="bar-meta"><span>Targeted Top-5 Stale Share (0–100% Scale, Lower Is Better)</span><span class="mono" style="color:var(--pass);">${pct(tBase.distractor_at_5)} / ${tUnguarded ? pct(tUnguarded.distractor_at_5) : "18.2%"} → ${pct(tSys.distractor_at_5)}</span></div>
        ${renderScaledBar(tBase.distractor_at_5 * 100, "bar-fail", `Naive ${pct(tBase.distractor_at_5)}`, 20, 4)}
        ${renderScaledBar((tUnguarded ? tUnguarded.distractor_at_5 : 0.1818) * 100, "bar-amber", `Unguarded Rerank ${tUnguarded ? pct(tUnguarded.distractor_at_5) : "18.2%"}`, 20, 4)}
        ${renderScaledBar(tSys.distractor_at_5 * 100, "bar-up", `0.35× Guard ${pct(tSys.distractor_at_5)}`, 20, 0)}
      </div>

      <div class="bar-row">
        <div class="bar-meta"><span>Section Recall@1 (All ${nAll} / ${nTarg} Targeted)*</span><span class="mono">${pct(b.section_recall_at_1)} → ${pct(s.section_recall_at_1)} (${sSecCnt}/${nAll}) · ${pct(tSys.section_recall_at_1)} (${tSecCnt}/${nTarg})</span></div>
        ${renderScaledBar(b.section_recall_at_1 * 100, "bar-base", `Naive ${pct(b.section_recall_at_1)}`, 20, 4)}
        ${renderScaledBar(s.section_recall_at_1 * 100, "bar-teal", `Guarded All ${pct(s.section_recall_at_1)} (${sSecCnt}/${nAll})`, 20, 4)}
        ${renderScaledBar(tSys.section_recall_at_1 * 100, "bar-up", `Guarded Targeted ${pct(tSys.section_recall_at_1)} (${tSecCnt}/${nTarg})`, 20, 0)}
      </div>

      <div class="bar-row">
        <div class="bar-meta"><span>Context Precision@5 (Judge-Verified)</span><span class="mono">${pct(b.context_precision)} → ${pct(s.context_precision)} (+${((s.context_precision - b.context_precision) * 100).toFixed(1)} pp)</span></div>
        ${renderScaledBar(b.context_precision * 100, "bar-base", `Naive ${pct(b.context_precision)}`, 20, 4)}
        ${renderScaledBar(s.context_precision * 100, "bar-up", `Guarded ${pct(s.context_precision)}`, 20, 0)}
      </div>

      <div class="bar-row" style="margin-bottom:0;">
        <div class="bar-meta"><span>Generator API Prompt Tokens (${nAll} Queries)</span><span class="mono" style="color:var(--pass);">&minus;${tokRed.toFixed(1)}% (${b.gen_prompt_tokens.toLocaleString()} → ${s.gen_prompt_tokens.toLocaleString()})</span></div>
        ${renderScaledBar(100, "bar-base", `Naive ${b.gen_prompt_tokens.toLocaleString()} tok`, 20, 4)}
        ${renderScaledBar(tokPctSys, "bar-amber", `Section-Aware ${s.gen_prompt_tokens.toLocaleString()} tok`, 20, 0)}
      </div>
      <div class="footnote" style="margin-top:0.65rem;">
        *Fixed-256 Section R@1 reflects boundary splitting, midpoint labeling, and 21/50 rank-1 chunks (90/250 top-5 hits) falling back to <code>"Document"</code>; see Stage 1 above and §05.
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

    const notes = {
      section_recall_at_1:
        "Fixed-window Section R@1 mixes boundary splitting with section-label assignment on multi-section slices. On section-aware chunks, standalone BM25 (72.0%) beats un-reranked RRF (64.0%), while MiniLM reranking reaches 82.0% (41/50).",
      section_recall_at_5:
        "Section R@5 reaches 100.0% for section-aware hybrid and rerank vs. 20–22% for fixed-256 and 34% for recursive-512.",
      latency_p50_ms:
        "Apple Silicon CPU p50 (single run, 28-doc clean corpus). Compact section chunks (120.0 est. tok) make MiniLM reranking 3.6× faster than recursive-512 (389.8 ms vs 1,389.4 ms).",
      avg_tokens_per_chunk:
        "Estimated chunk size (words × 1.33): 120.0 est. tok clean (112.7 polluted) vs. 216.6 clean (214.1 polluted) for fixed-256, cutting generator API prompt tokens by 34.9%.",
    };
    if (caveatEl) caveatEl.textContent = notes[metric] || "";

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
                : `${val.toFixed(1)} est. tok`;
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
              <span class="mono" style="font-size:0.67rem;color:var(--ink-muted);">${sample.chunk_count || 0} chunks · ${(sample.avg_tokens_per_chunk || 0).toFixed(0)} est. tok</span>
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
      barsEl.innerHTML = "<p>Evaluation results not present in ./data/results.json.</p>";
      return;
    }

    if (subtitle) {
      subtitle.textContent = `Gen: ${live.generator_model} · Judge: ${live.evaluator_model} (polluted n=${live.system.n_questions}, single run)`;
    }

    const b = live.baseline;
    const s = live.system;
    const metrics = [
      {
        name: "Context Precision@5",
        base: b.context_precision,
        sys: s.context_precision,
        note: `${pct(b.context_precision)} → ${pct(s.context_precision)} (+${((s.context_precision - b.context_precision) * 100).toFixed(1)} pp)`,
        sysClass: "bar-teal",
      },
      {
        name: "Micro Claim Faithfulness (Pooled Claims)",
        base: b.micro_claim_faithfulness,
        sys: s.micro_claim_faithfulness,
        note: `${b.supported_claims}/${b.total_claims} (${pct(b.micro_claim_faithfulness)}) → ${s.supported_claims}/${s.total_claims} (${pct(s.micro_claim_faithfulness)})`,
        sysClass: "bar-teal",
      },
      {
        name: "Macro Faithfulness (Mean of 50 Queries)",
        base: b.faithfulness,
        sys: s.faithfulness,
        note: `${pct(b.faithfulness)} → ${pct(s.faithfulness)}`,
        sysClass: "bar-teal",
      },
    ];

    barsEl.innerHTML = metrics
      .map(
        (m) => `
        <div class="bar-row">
          <div class="bar-meta"><span>${esc(m.name)}</span><span class="mono">${esc(m.note)}</span></div>
          ${renderScaledBar(m.base * 100, "bar-base", `Baseline ${pct(m.base)}`, 18, 3)}
          ${renderScaledBar(m.sys * 100, m.sysClass, `Guarded ${pct(m.sys)}`, 18, 0)}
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
            <tr><td>Answer relevancy (embed / LLM)</td><td class="num">${pct(b.answer_relevancy)} / ${pct(b.answer_relevancy_llm)}</td><td class="num">${pct(s.answer_relevancy)} / ${pct(s.answer_relevancy_llm)}</td></tr>
            <tr class="highlight-row"><td>Generator API prompt tokens</td><td class="num">${b.gen_prompt_tokens.toLocaleString()}</td><td class="num"><strong>${s.gen_prompt_tokens.toLocaleString()} (${promptTokDelta}%)</strong></td></tr>
            <tr><td>Generator completion tokens</td><td class="num">${b.gen_completion_tokens.toLocaleString()}</td><td class="num">${s.gen_completion_tokens.toLocaleString()}</td></tr>
            <tr><td>Judge tokens (prompt + comp)</td><td class="num">${(b.eval_prompt_tokens + b.eval_completion_tokens).toLocaleString()}</td><td class="num">${(s.eval_prompt_tokens + s.eval_completion_tokens).toLocaleString()}</td></tr>
            <tr><td>Generator p50 / p95*</td><td class="num">${b.gen_latency_p50_ms.toFixed(0)} / ${b.gen_latency_p95_ms.toFixed(0)} ms</td><td class="num">${s.gen_latency_p50_ms.toFixed(0)} / ${s.gen_latency_p95_ms.toFixed(0)} ms</td></tr>
            <tr><td>Offline judge latency p50</td><td class="num">${(b.eval_latency_p50_ms / 1000).toFixed(1)} s</td><td class="num">${(s.eval_latency_p50_ms / 1000).toFixed(1)} s</td></tr>
            <tr><td>Upstream HF Router cost</td><td class="num">$${Number(b.total_cost_usd).toFixed(4)}</td><td class="num"><strong>$${Number(s.total_cost_usd).toFixed(4)}</strong></td></tr>
          </tbody>
        </table>
      </div>
      <div class="footnote" style="margin-top:0.7rem;">
        *Baseline generator p95 (6,169 ms) comes solely from <code>q001&ndash;q005</code> (6.1&ndash;6.3 s each), pointing to external-router warm-up or backoff at the start of the run rather than prompt length.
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
        state.flowBeat = 0;
        renderFlowSvg();
      }

      const hashMatch = window.location.hash.match(/^#q=([A-Za-z0-9_-]+)$/);
      if (hashMatch) {
        openTraceById(decodeURIComponent(hashMatch[1]));
      } else {
        const loadIdle = window.requestIdleCallback || ((fn) => setTimeout(fn, 250));
        loadIdle(() => ensureTracesLoaded());
      }
    } catch (err) {
      const box = document.getElementById("error-box");
      if (box) {
        box.hidden = false;
        box.textContent = `Could not load benchmark data: ${err.message}`;
      }
    }
  }

  boot();
})();
