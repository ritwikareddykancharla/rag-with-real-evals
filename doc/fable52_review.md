# Claude Fable 5.2 Staff SWE / AI Hiring Manager Review

Reviewer model: `claude-fable-5-2[1m]` via Claude CLI (`--no-session-persistence`)  
Rubric: Staff SWE / AI Hiring Manager (Stripe / Anthropic / Databricks bar) for Senior SWE – AI roles.

---

## Pass 1 Review (Pre-Upgrade Baseline Audit)

### Executive Verdict (Pass 1)
- **Strengths:** Generated tables from `results.json`, persisted per-query traces, deterministic seeds/SHA-256 hashes, and an explicit "Not verified" section.
- **Core Gaps Identified:**
  1. **Stale attack did not yield wrong generated answers in the live run:** Naive baseline ranked a deprecated doc first on 3/22 targeted queries (`q001`, `q002`, `q004`), yet all three baseline answers still gave active values because `generator.py` passes `status={hit.status}` and instructs "prefer active documentation" in both arms.
  2. **Faithfulness delta (`98.3%` -> `99.7%`, macro; `194/196` vs `189/190`, micro) is unrelated to pollution:** The 2 baseline unsupported claims (`q013`, `q032`) vs 1 system unsupported claim (`q047`) occur on non-polluted rank-1 queries; `q013` and `q047` have no distractor.
  3. **Factual discrepancies in prose & UI:**
     - README attributed `10.4% -> 4.4%` overall Distractor@5 to the deprecation guard (`10.4%` is naive baseline; the guard's own incremental delta is `8.0% -> 4.4%` overall and `18.2% -> 10.0%` targeted).
     - Macro faithfulness (`98.3% -> 99.7%`) was paired with micro claim counts (`189/190` = `99.5%`) in both README prose and UI `renderKPIs`.
     - `doc/system_design.md` omitted `version` in the breadcrumb format and pointed `Embed reverse_questions` at SQLite in the Mermaid sequence diagram instead of the embedder.
  4. **Misleading framings & methodological disclosures needed:**
     - Percentages without raw counts hide small denominators (`n=50`, `n=22` targeted; `13.6% -> 0.0%` is `3/22 -> 0/22`).
     - `Section Recall@1` (`16.0% -> 82.0%`) is partly a midpoint-labeling artifact on fixed-window slices and should be disclosed honestly.
     - Hybrid RRF alone (`64.0%` Sec R@1 clean; `25.4%` Distractor@5 targeted) underperforms BM25 alone on this corpus — the ONNX cross-encoder + deprecation guard drive the gains, especially on `q002` where pre-guard cross-encoder scores were nearly tied (`0.9972` active vs `0.9971` stale before `* 0.35` -> `0.3490`).
     - Latency caveats: generator p95 (`6,169 -> 1,168 ms`) at `n=50` on a shared router is dominated by tail jitter/retries and cannot be attributed solely to prompt length; retrieval ordering warm-up effects and the 133 s cold ingest time (ONNX model load/cache) should be disclosed.
     - Citation hallucination bug in `generator.py` (`q004` baseline cited `[RFC-003::section-aware-semantic::01]` copied from the system prompt example) and overly broad `"not" in answer.lower()` zero-claim fallback in `metrics.py`.
     - Defensive marketing adjectives ("real", "authentic", "unbiased", "zero simulated calls") should be toned down and the judge clearly labeled "Ragas-style (reimplemented)".
  5. **UI/UX & CloudFront Static Readiness:**
     - Original UI opened with jargon + provenance wall + 6 cards (several saturated), blocking first paint on the 1.16 MB `traces.json` via `Promise.all`.
     - Needed a 20-second scannable hero with exact counts, an interactive animated SVG pipeline replaying real recorded traces (`q002` stale attack and `q013` clean query from exported `ui/data/flow.json`) with two lanes (Naive vs. System), Play/Pause/Step + keyboard controls + `prefers-reduced-motion`, progressive disclosure for the 12-row matrix, neutral Ragas comparison bars, improved Trace Inspector (`#q=...` deep linking, stripped breadcrumb snippets, keyboard navigation, score scale labels), CloudFront-safe relative `./data/...` fetching (no broken root-absolute fallback on static hosts), and zoom/fit on the Excalidraw Architecture tab.

### Resolution Checklist (Addressed in Upgrade)

| Priority | Action Item | Status | Where Addressed |
|---|---|---|---|
| P0 | Fix `10.4% -> 4.4%` guard attribution & macro/micro faithfulness mix | Done | `README.md`, `ui/app.js` |
| P0 | Disclose `status={hit.status}` in both generation arms & that stale attack caused 0 wrong answers in this run | Done | `README.md`, `doc/system_design.md`, `ui/app.js` |
| P0 | Lead README with honest evidence-backed summary + "What this does not show" + raw counts alongside percentages | Done | `README.md`, `bench/render_readme.py` |
| P0 | Fix `system_design.md` breadcrumb format, Mermaid embedder participant, add Requirements/Non-goals, Alternatives, Status Lifecycle, Schema notes, Failure Modes, CI Gate | Done | `doc/system_design.md` |
| P0 | Fix `generator.py` prompt placeholder (`[<chunk_id>]`) and `metrics.py` word-boundary abstention check + unit test | Done | `src/rag_evals/generator.py`, `src/rag_evals/metrics.py`, `tests/unit/test_metrics_and_ragas.py` |
| P1 | Export real 12-candidate ONNX pools + pre/post-guard scores for `q002` and `q013` to `ui/data/flow.json` | Done | `bench/export_flow.py`, `ui/data/flow.json` |
| P1 | Build bespoke animated SVG two-lane flow diagram (`Watch It Flow`) with Play/Pause/Step/Scrub, Mode Toggle, real p50 latency strip, and reduced-motion support | Done | `ui/index.html`, `ui/styles.css`, `ui/app.js` |
| P1 | Redesign UI for 20-second scannability: concise hero + animated KPIs, lazy-load `traces.json` after `results.json` first paint, CloudFront-safe `./data/...` & `./architecture.svg`, zoom/fit Architecture tab, accessible Trace Inspector with `#q=` deep links | Done | `ui/index.html`, `ui/styles.css`, `ui/app.js` |
| P2 | Explicitly document future/unrun ablations (BM25/recursive-512 pollution rows, breadcrumb vs boundary split, guard sweep, answer-span & citation-validity metrics, human-judge agreement) without fabricating numbers | Done | `README.md`, `doc/system_design.md` |

---

## Pass 2 Sign-Off Review (Post-Upgrade Verification)

**Verdict: Hire** (Senior SWE – AI portfolio signal; zero fabricated numbers found across README tables, `results.json`, `ui/data/results.json`, and `ui/data/flow.json`).

### Verified Fixes (Pass 2)
- **P0 credibility fixes:** Guard attribution (`8.0% -> 4.4%` overall, `18.2% -> 10.0%` targeted, distinct from naive `10.4% / 20.9%`), macro vs micro faithfulness separation (`98.3% -> 99.7%` macro; `194/196 -> 189/190` micro), disclosure of shared `status` headers in `generator.py` and `0` wrong stale-value answers in this run, raw counts beside percentages, honest "What this does not show" section, RRF vs cross-encoder attribution, expanded `doc/system_design.md`, `generator.py` `[<chunk_id>]` placeholder, and `metrics.py` word-boundary abstention regex + unit test.
- **Static CloudFront UI:** Passes 30-second Hiring Manager scannability test; honest two-lane SVG flow replay (`q002` + `q013`) from `ui/data/flow.json` with Play/Pause/Step/Reset, keyboard controls, and `prefers-reduced-motion`; fast first paint with lazy-loaded `traces.json`; relative `./data/*` and `./architecture.svg` paths with localhost-gated `/v1/*` fallback and JSON content-type guard.

### Post-Pass-2 Polish Applied Before Push
1. Fixed GitHub links in `ui/index.html` to point at `https://github.com/ritwikareddykancharla/rag-with-real-evals`.
2. Fixed hero denominator alignment (`13.6% -> 90.9%` targeted / `16.0% -> 82.0%` overall Section R@1) and toned headline from "fix both" to "cut rank-1 stale hits to 0/22".
3. Updated flow provenance text to explicitly note `"Deterministic ONNX pool + recorded live verdicts"`, replaced raw `6,141 ms` tail latency in the Naive outcome card with prompt-token comparison, derived unguarded Distractor@5 and unsupported claim counts dynamically from `results.json`, and fixed `highlightValues` regex for `--flag=val` and `/v2/...` tokens.
4. Labeled §8 release-gate thresholds in `doc/system_design.md` as proposed policy, fixed the shifted Judge JSON row in §7, and clarified `q004` format-mimicking in `README.md`.
5. **Remaining path to Strong Hire (future live run):** Re-run the live benchmark with `status` stripped from the baseline generation prompt and add automated stale-value (`8441` / `1000`) & citation-validity scoring.
