/* RAG With Real Evals — Interactive Static Inspector */
(function () {
  "use strict";

  const state = {
    results: null,
    traces: [],
    chunkerFilter: "all",
    pollutionScope: "all_50_questions",
    categoryFilter: "all",
    searchQuery: "",
    selectedQid: null,
  };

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

  function deltaBadge(delta, invertGood = false) {
    const d = Number(delta || 0);
    const pp = (d * 100).toFixed(1);
    const sign = d > 0 ? "+" : "";
    let cls = "neutral";
    if (Math.abs(d) >= 0.0005) {
      const positiveIsGood = !invertGood;
      cls = (d > 0) === positiveIsGood ? "good" : "bad";
    }
    return `<span class="kpi-delta ${cls}">${sign}${pp} pp</span>`;
  }

  function metricBarCell(val, kind = "accent") {
    const w = Math.max(0, Math.min(100, Number(val || 0) * 100));
    const fillClass = kind === "good" ? "good" : kind === "bad" ? "bad" : "";
    return `
      <div class="metric-cell">
        <span>${pct(val)}</span>
        <div class="mini-bar-track"><div class="mini-bar-fill ${fillClass}" style="width:${w.toFixed(1)}%"></div></div>
      </div>`;
  }

  async function fetchJsonWithFallback(primaryUrl, fallbackUrl) {
    for (const url of [primaryUrl, fallbackUrl]) {
      try {
        const res = await fetch(url);
        if (res.ok) return await res.json();
      } catch (_err) {
        // try next
      }
    }
    throw new Error(`Failed to load ${primaryUrl} or ${fallbackUrl}`);
  }

  function initTheme() {
    const btn = document.getElementById("theme-toggle");
    const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
    const apply = (theme) => {
      document.documentElement.setAttribute("data-theme", theme);
      btn.textContent = theme === "dark" ? "Light theme" : "Dark theme";
    };
    apply(prefersDark ? "dark" : "light");
    btn.addEventListener("click", () => {
      const current = document.documentElement.getAttribute("data-theme");
      apply(current === "dark" ? "light" : "dark");
    });
  }

  function renderProvenance(results) {
    const meta = results.meta || {};
    const live = results.live_ragas_eval || {};
    const mf = meta.dataset_manifest || {};
    const el = document.getElementById("provenance-bar");
    el.innerHTML = [
      `<span class="prov-item">Run UTC: <strong>${esc(meta.finished_utc || "n/a")}</strong></span>`,
      `<span class="prov-item">Corpus: <strong>${mf.corpus_docs || 0} active + ${mf.distractor_docs || 0} stale docs</strong></span>`,
      `<span class="prov-item">Golden QA: <strong>${mf.golden_questions || 0} questions (seed ${mf.seed || ""})</strong></span>`,
      `<span class="prov-item">Embedder: <strong>${esc(meta.embedder_model)}</strong></span>`,
      `<span class="prov-item">Reranker: <strong>${esc(meta.reranker_model)}</strong></span>`,
      live.executed
        ? `<span class="prov-item">Live Gen / Judge: <strong>${esc(live.generator_model)}</strong> / <strong>${esc(live.evaluator_model)}</strong></span>`
        : `<span class="prov-item">Live Eval: <strong>not executed</strong></span>`,
    ].join("");
  }

  function renderKPIs(results) {
    const live = results.live_ragas_eval || {};
    const el = document.getElementById("kpi-grid");
    if (!live.executed) {
      el.innerHTML = `<div class="kpi-card"><div class="kpi-label">Live Ragas Eval</div><div class="kpi-value">Pending</div></div>`;
      return;
    }
    const base = live.baseline;
    const sys = live.system;
    const cards = [
      {
        label: "Recall@1 (Polluted Corpus)",
        val: pct(sys.recall_at_1),
        delta: deltaBadge(sys.recall_at_1 - base.recall_at_1),
        sub: `Baseline: ${pct(base.recall_at_1)}`,
      },
      {
        label: "Section Recall@1",
        val: pct(sys.section_recall_at_1),
        delta: deltaBadge(sys.section_recall_at_1 - base.section_recall_at_1),
        sub: `Baseline: ${pct(base.section_recall_at_1)}`,
      },
      {
        label: "Distractor@1 Pollution",
        val: pct(sys.distractor_at_1),
        delta: deltaBadge(sys.distractor_at_1 - base.distractor_at_1, true),
        sub: `Baseline: ${pct(base.distractor_at_1)} (lower is better)`,
      },
      {
        label: "Live Faithfulness (Ragas)",
        val: pct(sys.faithfulness),
        delta: deltaBadge(sys.faithfulness - base.faithfulness),
        sub: `Baseline: ${pct(base.faithfulness)} (${sys.supported_claims}/${sys.total_claims} claims)`,
      },
      {
        label: "Live Context Precision",
        val: pct(sys.context_precision),
        delta: deltaBadge(sys.context_precision - base.context_precision),
        sub: `Baseline: ${pct(base.context_precision)}`,
      },
      {
        label: "Live Answer Relevancy",
        val: pct(sys.answer_relevancy),
        delta: deltaBadge(sys.answer_relevancy - base.answer_relevancy),
        sub: `Baseline: ${pct(base.answer_relevancy)}`,
      },
    ];
    el.innerHTML = cards
      .map(
        (c) => `
        <div class="kpi-card">
          <div class="kpi-label">${esc(c.label)}</div>
          <div class="kpi-main">
            <span class="kpi-value">${c.val}</span>
            ${c.delta}
          </div>
          <div class="kpi-sub">${esc(c.sub)}</div>
        </div>`
      )
      .join("");
  }

  function renderRetrievalMatrix() {
    const rows = (state.results.retrieval_matrix_clean || []).filter(
      (r) => state.chunkerFilter === "all" || r.chunker === state.chunkerFilter
    );
    const tbody = document.getElementById("matrix-tbody");
    tbody.innerHTML = rows
      .map((r) => {
        const isBest = r.chunker === "section-aware-semantic" && r.pipeline === "hybrid_rerank";
        const isBase = r.chunker === "fixed-256" && r.pipeline === "vector";
        const cls = isBest ? "highlight-row" : isBase ? "baseline-row" : "";
        return `
          <tr class="${cls}">
            <td class="mono">${esc(r.chunker)}</td>
            <td class="mono">${esc(r.pipeline)}${isBest ? ' <span class="badge badge-accent">system</span>' : isBase ? ' <span class="badge badge-deprecated">baseline</span>' : ""}</td>
            <td class="num">${r.chunk_count}</td>
            <td class="num">${metricBarCell(r.recall_at_1)}</td>
            <td class="num">${metricBarCell(r.recall_at_3)}</td>
            <td class="num">${metricBarCell(r.recall_at_5)}</td>
            <td class="num">${metricBarCell(r.section_recall_at_1, "good")}</td>
            <td class="num">${metricBarCell(r.mrr_at_5)}</td>
            <td class="num">${metricBarCell(r.ndcg_at_5)}</td>
            <td class="num">${Number(r.latency_p50_ms).toFixed(1)}</td>
          </tr>`;
      })
      .join("");
  }

  function renderPollutionTable() {
    const exp = state.results.corpus_pollution_experiment || {};
    const rows = exp[state.pollutionScope] || [];
    const tbody = document.getElementById("pollution-tbody");
    tbody.innerHTML = rows
      .map((r, idx) => {
        const isFirst = idx === 0;
        const isLast = idx === rows.length - 1;
        const cls = isLast ? "highlight-row" : isFirst ? "baseline-row" : "";
        return `
          <tr class="${cls}">
            <td><strong>${esc(r.label)}</strong></td>
            <td class="num">${metricBarCell(r.recall_at_1)}</td>
            <td class="num">${metricBarCell(r.recall_at_5)}</td>
            <td class="num">${metricBarCell(r.section_recall_at_1, "good")}</td>
            <td class="num">${metricBarCell(r.mrr_at_5)}</td>
            <td class="num">${metricBarCell(r.ndcg_at_5)}</td>
            <td class="num">${metricBarCell(r.distractor_at_1, "bad")}</td>
            <td class="num">${metricBarCell(r.distractor_at_5, "bad")}</td>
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
    subtitle.textContent = `Evaluated live on ${live.provider} — Generator: ${live.generator_model}, Judge: ${live.evaluator_model} (corpus mode: ${live.corpus_mode}, n=${live.system.n_questions}).`;

    const metrics = [
      { name: "Faithfulness (macro mean)", base: live.baseline.faithfulness, sys: live.system.faithfulness },
      { name: "Micro Claim Faithfulness", base: live.baseline.micro_claim_faithfulness, sys: live.system.micro_claim_faithfulness },
      { name: "Answer Relevancy (embedding)", base: live.baseline.answer_relevancy, sys: live.system.answer_relevancy },
      { name: "Answer Relevancy (LLM judge)", base: live.baseline.answer_relevancy_llm, sys: live.system.answer_relevancy_llm },
      { name: "Context Precision@5", base: live.baseline.context_precision, sys: live.system.context_precision },
    ];

    barsEl.innerHTML = metrics
      .map(
        (m) => `
        <div class="bar-row">
          <div class="bar-row-head">
            <span><strong>${esc(m.name)}</strong></span>
            <span class="mono">Base ${pct(m.base)} &rarr; Sys ${pct(m.sys)}</span>
          </div>
          <div class="bar-track" style="margin-bottom:4px">
            <div class="bar-fill" style="width:${(m.base * 100).toFixed(1)}%;background:var(--bad)"></div>
          </div>
          <div class="bar-track">
            <div class="bar-fill" style="width:${(m.sys * 100).toFixed(1)}%;background:var(--good)"></div>
          </div>
        </div>`
      )
      .join("");

    const b = live.baseline;
    const s = live.system;
    ledgerEl.innerHTML = `
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Operational Metric (Live API)</th>
              <th class="num">Naive Baseline</th>
              <th class="num">Hybrid + Rerank</th>
            </tr>
          </thead>
          <tbody>
            <tr><td>Verified claims (supported / total)</td><td class="num">${b.supported_claims} / ${b.total_claims}</td><td class="num">${s.supported_claims} / ${s.total_claims}</td></tr>
            <tr><td>Generator latency p50 / p95</td><td class="num">${b.gen_latency_p50_ms.toFixed(0)} / ${b.gen_latency_p95_ms.toFixed(0)} ms</td><td class="num">${s.gen_latency_p50_ms.toFixed(0)} / ${s.gen_latency_p95_ms.toFixed(0)} ms</td></tr>
            <tr><td>Judge latency p50</td><td class="num">${b.eval_latency_p50_ms.toFixed(0)} ms</td><td class="num">${s.eval_latency_p50_ms.toFixed(0)} ms</td></tr>
            <tr><td>Generator tokens (prompt + completion)</td><td class="num">${(b.gen_prompt_tokens + b.gen_completion_tokens).toLocaleString()}</td><td class="num">${(s.gen_prompt_tokens + s.gen_completion_tokens).toLocaleString()}</td></tr>
            <tr><td>Judge tokens (prompt + completion)</td><td class="num">${(b.eval_prompt_tokens + b.eval_completion_tokens).toLocaleString()}</td><td class="num">${(s.eval_prompt_tokens + s.eval_completion_tokens).toLocaleString()}</td></tr>
            <tr><td>Upstream inference cost (USD)</td><td class="num">$${Number(b.total_cost_usd).toFixed(4)}</td><td class="num">$${Number(s.total_cost_usd).toFixed(4)}</td></tr>
          </tbody>
        </table>
      </div>`;
  }

  function filteredTraces() {
    const q = state.searchQuery.trim().toLowerCase();
    return state.traces.filter((t) => {
      if (state.categoryFilter === "delta") {
        const diff =
          Math.abs(t.system.ragas.faithfulness - t.baseline.ragas.faithfulness) > 0.01 ||
          Math.abs(t.system.ragas.context_precision - t.baseline.ragas.context_precision) > 0.05 ||
          t.system.recall_at_1 !== t.baseline.recall_at_1 ||
          t.system.section_recall_at_1 !== t.baseline.section_recall_at_1;
        if (!diff) return false;
      } else if (state.categoryFilter !== "all" && t.category !== state.categoryFilter) {
        return false;
      }
      if (!q) return true;
      const hay = `${t.question_id} ${t.question} ${t.category} ${t.relevant_doc_ids.join(" ")} ${t.relevant_section}`.toLowerCase();
      return hay.includes(q);
    });
  }

  function renderSidePanel(title, side, isSystem) {
    const r = side.ragas;
    const chunksHtml = (side.retrieved_hits || [])
      .map((h, idx) => {
        const verdict = (r.chunk_verdicts || [])[idx];
        const relBadge = verdict
          ? verdict.relevant
            ? '<span class="badge badge-active">relevant</span>'
            : '<span class="badge badge-neutral">irrelevant</span>'
          : "";
        const statusBadge =
          h.status === "deprecated"
            ? '<span class="badge badge-deprecated">DEPRECATED</span>'
            : '<span class="badge badge-active">active</span>';
        const snippet = h.text.length > 210 ? `${h.text.slice(0, 210)}...` : h.text;
        return `
          <div class="chunk-row">
            <div>
              <strong class="mono">#${h.rank} ${esc(h.doc_id)}</strong>
              <span class="mono" style="color:var(--text-subtle)">(${esc(h.section)})</span>
              ${statusBadge} ${relBadge}
              <span class="mono" style="float:right;color:var(--text-subtle)">score ${Number(h.score).toFixed(3)}</span>
            </div>
            <div class="chunk-snippet">${esc(snippet)}</div>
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
              <div style="color:var(--text-subtle);margin-top:3px">${esc(cv.reason)}</div>
            </div>`
          )
          .join("")
      : '<div class="claim-row" style="color:var(--text-subtle)">No atomic factual claims extracted.</div>';

    return `
      <div class="side-panel">
        <h4>
          <span>${esc(title)}</span>
          <span class="badge ${isSystem ? "badge-accent" : "badge-neutral"}">
            F ${pct(r.faithfulness)} | CP ${pct(r.context_precision)} | Rel ${pct(r.answer_relevancy)}
          </span>
        </h4>
        <div style="margin-bottom:8px;font-size:11.5px;color:var(--text-subtle)" class="mono">
          R@1=${pct(side.recall_at_1)} | SecR@1=${pct(side.section_recall_at_1)} | MRR@5=${pct(side.mrr_at_5)} | Dist@1=${pct(side.distractor_at_1)} | Gen ${Number(side.gen_latency_ms).toFixed(0)}ms
        </div>
        <div class="answer-box">${esc(side.answer)}</div>
        <div style="font-weight:600;font-size:12px;margin-bottom:6px">Faithfulness Claim Verdicts (${r.supported_claims}/${r.total_claims})</div>
        ${claimsHtml}
        <div style="font-weight:600;font-size:12px;margin:10px 0 6px">Retrieved Top-5 Chunks</div>
        ${chunksHtml}
      </div>`;
  }

  function renderTraceDetail() {
    const detailEl = document.getElementById("trace-detail");
    const trace = state.traces.find((t) => t.question_id === state.selectedQid);
    if (!trace) {
      detailEl.innerHTML = "<p>Select a query on the left to inspect its live evaluation trace.</p>";
      return;
    }
    detailEl.innerHTML = `
      <div style="margin-bottom:10px">
        <span class="badge badge-accent">${esc(trace.question_id)}</span>
        <span class="badge badge-neutral">${esc(trace.category)}</span>
        <span class="badge badge-active">Gold: ${esc(trace.relevant_doc_ids.join(", "))} &middot; ${esc(trace.relevant_section)}</span>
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
    const items = filteredTraces();
    if (!items.length) {
      listEl.innerHTML = `<div style="padding:14px;color:var(--text-subtle)">No queries match the current filter.</div>`;
      return;
    }
    if (!items.some((t) => t.question_id === state.selectedQid)) {
      state.selectedQid = items[0].question_id;
    }
    listEl.innerHTML = items
      .map((t) => {
        const sel = t.question_id === state.selectedQid ? "selected" : "";
        const bF = t.baseline.ragas.faithfulness;
        const sF = t.system.ragas.faithfulness;
        const bD = t.baseline.distractor_at_1 > 0;
        return `
          <div class="query-item ${sel}" data-qid="${esc(t.question_id)}">
            <div class="query-item-top">
              <span class="mono" style="font-weight:700">${esc(t.question_id)}</span>
              <span>
                ${bD ? '<span class="badge badge-deprecated">base polluted</span> ' : ""}
                <span class="badge badge-neutral">F ${pct(bF)}&rarr;${pct(sF)}</span>
              </span>
            </div>
            <div class="query-item-text">${esc(t.question)}</div>
          </div>`;
      })
      .join("");

    listEl.querySelectorAll(".query-item").forEach((el) => {
      el.addEventListener("click", () => {
        state.selectedQid = el.getAttribute("data-qid");
        renderTraceList();
        renderTraceDetail();
      });
    });
    renderTraceDetail();
  }

  function wireControls() {
    document.querySelectorAll("#chunker-filters button").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#chunker-filters button").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.chunkerFilter = btn.getAttribute("data-chunker");
        renderRetrievalMatrix();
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
  }

  async function boot() {
    initTheme();
    wireControls();
    try {
      const [results, tracesPayload] = await Promise.all([
        fetchJsonWithFallback("data/results.json", "/v1/results"),
        fetchJsonWithFallback("data/traces.json", "/v1/traces"),
      ]);
      state.results = results;
      state.traces = Array.isArray(tracesPayload) ? tracesPayload : (tracesPayload.traces || []);
      renderProvenance(results);
      renderKPIs(results);
      renderRetrievalMatrix();
      renderPollutionTable();
      renderLiveRagas();
      renderTraceList();
    } catch (err) {
      const box = document.getElementById("error-box");
      box.hidden = false;
      box.textContent = `Could not load benchmark data: ${err.message}`;
    }
  }

  boot();
})();
