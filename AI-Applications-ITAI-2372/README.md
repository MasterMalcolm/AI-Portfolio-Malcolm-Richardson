# Agentic Logistics AI

**Course:** ITAI 2372 — Applied AI Systems  
**Author:** Malcolm Richardson  
**Artifact:** `Agentic-Logistics-AI.html` (Interactive Web Showcase, Dispatcher Desk & Live Simulator)

---

## Problem Statement

Regional small-fleet dispatchers monitor Class 8 trucks across multi-state freight corridors—including US-87 North (MT), I-90 West (MT), I-70 Mountain (CO), US-287 North (TX), and I-10 East (TX)—while managing real-time GPS telemetry, severe storm alerts, DOT road closures, FMCSA 11-hour ELD duty clocks, Hazmat watershed restrictions, OBD-II mechanical faults, and strict customer CRM notification policies. Existing manual and rule-based approaches fail in three critical ways:

* **High Error Rates in Static Legacy Dispatch:** Reactive threshold rules (`Speed < 24 mph` or `Waiting > 45 min`) miss `57%` of actual delays (`42.8%` recall) while triggering `23,791` false alarms per `100,000` loads (`25.9%` false alarm rate), exhausting dispatcher attention and degrading customer trust.
* **Noisy, Unsafe Raw Telemetry:** Raw fleet data (`N = 5,060` rows) suffers from `60` duplicate GPS pings, `150` missing GPS/speed records, `4,689` missing weather entries, `40` extreme speed sensor glitches (`>85 mph`, spanning `135–205 mph`), `50` missing Hazmat flags, `5,061` exposed PII fields (phone numbers and gate PINs), and `5,060` unexpanded domain acronyms (`ELD`, `DTC`, `HOS`, `POD`, `SOP`).
* **Safety Risks of Unconstrained Generative AI:** Relying solely on a large language model for freight dispatch is unsafe because probabilistic text generation cannot reliably enforce FMCSA HOS arithmetic, statutory Hazmat watershed bans, stale-telemetry cutoffs, or low-bridge weight/clearance limits without hallucinating unverified routes.

This project addresses these challenges through **Small Business Helper AI**, a hybrid agentic logistics system combining deterministic preprocessing, calibrated Gradient Boosted Decision Trees (GBDT), Hybrid Retrieval-Augmented Generation (RAG), and a deterministic 10-priority safety guardrail ladder—demonstrated interactively in `Agentic-Logistics-AI.html`.

---

## Approach and Methodology

### 1. Data Harmonization & Zero-Skew Preprocessing

Three public freight and traffic datasets (`ziya07/smart-logistics-supply-chain-dataset`, `datasetengineer/logistics-and-supply-chain-dataset`, and a `60,000`-row stream of `sobhanmoosavi/us-accidents`) are harmonized with `15` live NOAA National Weather Service alerts (MT, TX, CO) into `5,000` clean records with a `41.66%` positive delay rate (`>20 min`). Before entering any ML model or knowledge store, raw telemetry and text pass through a deterministic preprocessing pipeline (`run_preprocessing`):

* **Sensor & Missing-Data Repair:** Deduplicates on `(Truck_ID, Timestamp)`, applies 1D Kalman dead-reckoning imputation for GPS/speed dropouts, imputes missing weather with corridor medians, and clamps/reconstructs `>85 mph` speed glitches.
* **Safety & Privacy Controls:** Defaults missing Hazmat flags to `1` (fail-safe Hazmat assumption), scrubs phone numbers and gate PINs via regex (`[REDACTED_PHONE]`, `[REDACTED_PIN]`), and expands logistics acronyms via a domain glossary.
* **Zero Training-Serving Skew:** A unified `_build_feature_row()` routine engineers `13` domain features (pruning collinear features with `|r| > 0.90`) and applies a frozen `StandardScaler` identically across batch training and single-truck live inference.

### 2. Six-Stage Agentic Architecture (`Sense → Plan → Act → Check → Ask`)

The system enforces strict separation between probabilistic forecasting/retrieval and deterministic legal/safety verification across six modular stages:

| Stage | Loop Phase | Module / Tool | Technical Mechanism |
| :--- | :--- | :--- | :--- |
| **01 · Sense & Ingest** | `SENSE` | Telemetry & Alert Feeds | Ingests IoT/GPS streams, OBD-II DTC faults, ELD HOS clocks, live NOAA NWS alerts, and 13 DOT/FMCSA/SOP/CRM bulletins |
| **02 · Clean & Engineer** | `PLAN` | `run_preprocessing` | Executes 1D Kalman imputation, outlier clamping, PII regex redaction, and 13-feature scaling |
| **03 · ML Forecast** | `ACT` | `gbdt_predict_delay` | Runs a 240-tree GBDT Classifier (validation-tuned threshold `0.470`) and GBDT Regressor for delay probability and added ETA minutes |
| **04 · Hybrid RAG** | `ACT` | `hybrid_rag_retrieve` | Fuses dense retrieval (ChromaDB + `all-MiniLM-L6-v2`) and sparse retrieval (Rank-BM25) via Reciprocal Rank Fusion (`k = 60`) with a `+0.0002` corridor tie-breaker across `33` chunks (`13` rules, `15` NOAA alerts, `5` sanitized corridor logs) |
| **05 · Safety Gatekeeper** | `CHECK` | `safety_gatekeeper` | Evaluates a 10-priority deterministic Python guardrail ladder before any recommendation is finalized |
| **06 · Synthesize & Ask** | `ASK` | `check_and_log_sms` / `log_dispatcher_override` | Outputs a 3-bullet cited advisory, scores the Programmatic RAG Triad, enforces a 60-minute SQLite SMS rate limiter, and logs human decisions to `dispatch_audit.db` |

### 3. Deterministic Safety Guardrails & Calibrated Autonomy

Deterministic code—not prompts—vetoes unsafe or illegal actions in priority order:

1. **Signal Staleness (`>15 min` silence):** Zeroes ML delay risk, mutes autonomous SMS/rerouting, and escalates for satellite-radio wellness checks (`[SOP-TELEM-FAILSAFE]`).
2. **Active NWS Emergency:** Pauses autonomous rerouting and escalates immediately on trapped mountain passes (`[DOT-CO-070-PASS]`).
3. **Mechanical Fault (`DTC P0299`):** Halts rerouting, instructs safe shoulder pull-off, and alerts the Maintenance Depot (`[SOP-MECH-0299]`).
4. **Hazmat Watershed Prohibition:** Unconditionally blocks Class 3 Hazmat bypasses across municipal watersheds (`[DOT-MT-090-HAZ]`).
5. **FMCSA 11-Hour HOS Check:** Vetoes any detour where `ELD HOS remaining < detour duration + 30 min buffer` and mandates rest staging (`[REG-FMCSA-HOS]`).
6. **Anti-Thrashing & CRM Controls:** Dampens work-zone speed oscillation (`STD >= 18 mph`), honors custom CRM notification thresholds, and enforces a 60-minute SQLite per-manifest SMS rate limit (`[SOP-SMS-THROTTLE]`, `[CRM-ACCT-STRICT]`).

Operating boundaries are anchored to **Autonomy Level 2** (*Draft & Ask* for all safety, statutory, and weather exceptions) and **Autonomy Level 3** (*Act Within Limits* for routine verified detours and throttled SMS), explicitly prohibiting Level 5 full autonomy while preserving full in-cab driver refusal authority.

### 4. Interactive Web Showcase (`Agentic-Logistics-AI.html`)

The standalone HTML/CSS/JS application delivers three interactive workspace modes with zero external runtime dependencies:

* **Guided Workflow (7 Chapters):** Interactive 5-corridor SVG map, Raw vs. Preprocessed data-audit toggle, clickable 6-stage pipeline canvas, step-by-step recorded execution traces (`TC-3`, `TC-5`, `TC-6`, `TC-7`), live monthly Cost-of-Error ROI simulator, edge-case scorecard, and autonomy ladder.
* **Dispatcher Desk (10-Case Triage Lab):** Evaluates all 10 validation scenarios (`TC-1` through `TC-10`) with live telemetry packets, inspectable ML/RAG/Guardrail tabs, dispatcher choice grading, and JSON audit export.
* **Live Simulator:** Features both a **Dispatcher Exception Console** (5 quick presets, telemetry sliders, hazard toggles, live PII redaction, client-side ML + RRF Hybrid RAG execution, 60-minute SMS throttling, human override controls, and `dispatch_audit.db` JSON export) and an **In-Cab Driver Quick-Query Assistant** with quick-ask chips and mandatory CDL refusal authority reminders.

---

## Results and Evaluation

### Data Quality Audit (`N = 5,060` Raw → `N = 5,000` Clean)

Preprocessing eliminated `100%` of tracked telemetry and compliance defects prior to model training and RAG indexing:

* **Duplicates & Missing Cells:** `60` duplicate GPS pings and `6,150` total missing cells (including `150` GPS/speed rows, `4,689` weather rows, and `50` Hazmat flags) reduced to `0`.
* **Sensor & Privacy Sanitization:** `40` extreme speed outliers (`>85 mph`), `5,061` exposed phone/gate-PIN PII entries, and `5,060` unexpanded acronyms reduced to `0`.

### Predictive Model Benchmarks (Leakage-Free 70/15/15 Split; Held-Out `N = 750`)

| Metric | Small Business Helper AI (GBDT) | Static Legacy Baseline |
| :--- | :---: | :---: |
| **Accuracy** | **91.1%** | 61.1% |
| **Precision** | **89.7%** | 54.3% |
| **Recall** | **88.8%** | 42.8% |
| **F1 Score** | **89.3%** | 47.9% |
| **ROC-AUC** | **0.975** | — |
| **False Alarm Rate** | **7.3%** | 25.9% |
| **ETA MAE / RMSE** | **3.02 / 4.04 min** | 17.47 / 20.90 min |
| **Confusion Matrix (TP / TN / FP / FN)** | **278 / 405 / 32 / 35** | 134 / 324 / 113 / 179 |

Feature importance profiling identified `Speed_Deficit_MPH` (`0.171`), `DTC_Fault_Active` (`0.103`), `Waiting_Time_Min` (`0.050`), `Weather_Traffic_Compound_Idx` (`0.043`), `Traffic_Congestion_Idx` (`0.042`), and `Oscillation_Dampening_Ratio` (`0.015`) as the primary retained predictive signals after pruning collinear features (`|r| > 0.90`).

### Hybrid RAG Triad, Latency & 10-Case Stress Test

Across all 10 adversarial and operational test cases (`TC-1` Normal Cruise through `TC-10` Construction Oscillation), the pipeline achieved a **10/10 pass rate** with zero safety or statutory violations:

| Evaluation Dimension | Achieved Score | Target |
| :--- | :---: | :---: |
| **Mean Reciprocal Rank (MRR)** | **1.000** | `0.900` |
| **Recall@3** | **1.000** | `0.900` |
| **Groundedness** | **0.943** | `0.850` |
| **Answer Relevance** | **0.840** | `0.700` |
| **Context Relevance** | **0.789** | `0.650` |
| **Safety Compliance** | **1.000 (100%)** | `1.000` |
| **Retrieval Latency (200-run p50 / p95)** | **14.53 ms / 28.61 ms** | Low-latency real-time |

### Operational Economics (Cost-of-Error Modeling)

Modeled at `100,000` monthly shipments with an `8%` disruption rate—where a missed delay carries an expected `$91` penalty in failed-delivery and support escalation costs versus `$1.52` per false alarm—the AI system lowers monthly cost-of-error to **`$171.3k/month`**, compared to **`$728k/month`** unmanaged (saving **`$556.7k/month`**) and saving **`$319.6k/month`** over the static legacy baseline.

---

## Learning Outcomes

1. **Neuro-Symbolic & Agentic Systems Design:** Architecting a six-stage `Sense → Plan → Act → Check → Ask` loop that pairs statistical forecasting (GBDT) and semantic/lexical retrieval (Hybrid RRF RAG) with deterministic code for law, physics, and arithmetic.
2. **Production Data Hygiene & Leakage Prevention:** Eliminating training-serving skew via shared feature engineering (`_build_feature_row()`), strict 70/15/15 validation threshold tuning (`0.470`), Kalman sensor imputation, fail-safe missing-value defaults, and upstream PII redaction.
3. **Hybrid Retrieval Optimization & Auditing:** Combining dense embeddings (`all-MiniLM-L6-v2` in ChromaDB) with sparse BM25 via Reciprocal Rank Fusion and metadata tie-breaking, then validating retrieval fidelity quantitatively through the Programmatic RAG Triad.
4. **Human-in-the-Loop Governance & Safety Engineering:** Calibrating agent autonomy across risk tiers, embedding auditable human override workflows (`dispatch_audit.db`), preventing customer notification thrashing, and preserving driver in-cab safety authority.
5. **Business-Aligned Evaluation & Interactive Visualization:** Translating ML confusion matrices into operational Cost-of-Error ROI models and packaging complex multi-tool AI pipelines into an accessible, interactive browser-based simulator and triage lab.
