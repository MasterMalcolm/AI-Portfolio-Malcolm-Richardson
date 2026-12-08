# Small Business Helper: Online AI Logistics Agent

**Project:** Retrieval-Augmented Logistics AI Assistant for Delivery Time Minimization  
**Course:** ITAI 2372 / ITAI 2377 — Applied Artificial Intelligence Systems  
**Author:** Malcolm Richardson  
**Stack:** Python · `kagglehub` · `pandas` · `numpy` · `scikit-learn` · `ChromaDB` · `sentence-transformers` (`all-MiniLM-L6-v2`) · `rank-bm25` · `SQLite` · `matplotlib` · `Gradio` · `Tkinter` · `NOAA NWS API` · Optional `Groq` / `Gemini` APIs

---

## Problem Statement

Regional small-business freight carriers operating Class 8 trucks across corridors such as Montana (`US-87`, `I-90`), Texas (`I-10`, `US-287`), and Colorado (`I-70`) suffer heavy financial and operational losses when transit disruptions—severe weather, highway closures, mechanical faults, and dock congestion—go undetected or trigger reactive, unverified detours. Raw fleet telemetry and incident feeds are inherently messy: rural canyons introduce cellular GPS/speed dropouts, malfunctioning sensors inject impossible speed spikes (`> 85 mph`), public accident logs contain high precipitation missingness, and field notes expose sensitive PII (phone numbers, gate PINs, personal names) alongside unexpanded domain acronyms (`ELD`, `DTC`, `HOS`, `POD`, `SOP`).

Static rule-based baselines miss most compounding disruptions while generating excessive false alarms, whereas unconstrained LLMs risk hallucinating illegal detours that violate FMCSA Hours of Service (HOS) limits, low-clearance bridge caps, or statutory hazardous-material watershed bans. **Small Business Helper** addresses this gap by combining live multi-source data ingestion, domain-specific preprocessing, gradient-boosted delay prediction, Hybrid RAG retrieval over authoritative DOT/FMCSA/NOAA/CRM rules, and a deterministic safety-guardrail gatekeeper audited in SQLite.

---

## Approach and Methodology

### 1. Online Multi-Source Data Acquisition & Harmonization
* **Kaggle Freight & Accident Datasets (via `kagglehub`):** Downloads and harmonizes `ziya07/smart-logistics-supply-chain-dataset` (`1,000` rows), `datasetengineer/logistics-and-supply-chain-dataset` (`32,065` rows), and a memory-safe `60,000`-row streaming sample of `sobhanmoosavi/us-accidents` into a unified `5,000`-row Transit Segment Trajectory Event (TSTE) schema mapped across five operational corridors.
* **Live Weather Integration:** Polls the unauthenticated NOAA National Weather Service API (`api.weather.gov`) for active severe weather alerts in `MT`, `TX`, and `CO` (`15` live alerts retrieved).
* **Calibrated Disruption Target:** Uses `Severity == 4` for major highway closures and derives physically coupled `Actual_Delay_Min` and binary `Logistics_Delay` (`> 20 min`) targets so classifiers learn realistic decision boundaries without majority-class collapse.

### 2. Six-Stage Data Preprocessing & Feature Engineering Pipeline
* **Deduplication & Outlier Capping:** Removes duplicate `(Timestamp, Asset_ID)` cellular pings (`keep="first"`), flags impossible Class 8 speed spikes (`> 85 mph`) in `Speed_Glitch_Flag`, and converts glitches to `NaN` for smooth reconstruction.
* **Domain-Aware Imputation:** Reconstructs GPS and speed dropouts via per-truck 1D Forward-Fill Kalman Dead-Reckoning (`q=0.5`, `r=2.0`), imputes missing weather and congestion via corridor medians, and applies a conservative fail-safe default (`Hazmat_Flag = 1`) for unknown cargo records.
* **Categorical Encoding & Scaling:** Encodes `Traffic_Status` ordinally (`Clear=0` to `Detour=3`), one-hot encodes nominal `Corridor` flags (excluding high-cardinality `Asset_ID`), and fits `StandardScaler` strictly on the training split to eliminate data leakage.
* **PII Redaction & Glossary Expansion:** Sanitizes field notes via regex (`[REDACTED_PHONE]`, `[REDACTED_PIN]`, `[REDACTED_PERSON]`), expands logistics acronyms, and aggregates cleaned corridor summaries (`CLEAN-LOG-01` through `CLEAN-LOG-05`) directly into the RAG index.
* **Feature Engineering & Collinearity Pruning:** Engineers `36` candidate features capturing compounding logistics physics (such as `Speed_Deficit_MPH`, `Weather_Traffic_Compound_Idx`, `Mech_Degradation_Score`, `HOS_Margin_Ratio`, and `Oscillation_Dampening_Ratio`), ranks importance via a balanced `RandomForestClassifier` on the 70% training fold, and prunes `6` highly collinear features (`|r| > 0.90`) to retain `13` final predictors.

### 3. Predictive Modeling & Validation-Tuned Thresholding
* Partitions data into a stratified `70%` Train / `15%` Validation / `15%` Held-Out Test split (`random_state=42`).
* Trains a `GradientBoostingClassifier` (`n_estimators=240`, `learning_rate=0.05`, `max_depth=4`) for disruption probability and a `GradientBoostingRegressor` for continuous ETA delay estimation.
* Tunes the classification threshold strictly on the validation fold (`0.47`, maximizing F1 subject to recall $\ge 0.88$) and benchmarks against a static legacy baseline (`Avg_Speed_5mi_MPH < 24 mph` or `Waiting_Time_Min > 45 min`; constant mean ETA).

### 4. Hybrid RAG, Deterministic Safety Guardrails & Dual-Tab Consoles
* **Hybrid Retrieval (`OnlineHybridRetriever`):** Indexes `33` knowledge chunks (`13` regulatory/SOP/CRM bulletins, `15` live NOAA weather alerts, and `5` sanitized corridor log summaries) using dense embeddings (`ChromaDB` + `all-MiniLM-L6-v2`, with TF-IDF/SVD fallback) fused with sparse `BM25Okapi` via Reciprocal Rank Fusion (`k=60`, `+0.0002` corridor tie-breaker).
* **Deterministic Guardrail Gatekeeper (`SmallBusinessHelperAssistant`):** Enforces non-negotiable operational vetoes before any LLM phrasing—telemetry blackout failsafe (`> 15 min`), NWS emergency / zero-bypass human escalation, OBD-II mechanical fault (`DTC P0299`) depot routing, Hazmat municipal watershed bans, FMCSA 11-hour HOS limits, construction-zone speed oscillation dampening (`STD >= 18.0`), CRM SMS thresholds, and SQLite (`dispatch_audit.db`) 60-minute anti-thrashing SMS rate-limiting.
* **Grounded Synthesis & Interfaces:** Synthesizes concise, citation-tagged briefings via optional Groq (`llama-3.1-8b-instant`) or Gemini (`gemini-2.5-flash`) APIs with deterministic citation-grounded fallback, exposed through both a dual-tab **Gradio** web app and a multi-threaded **Tkinter** desktop console (*Dispatcher Exception Console* with SQLite override audit buttons and *Driver Quick-Query Assistant*).

---

## Results and Evaluation

### 1. Data Quality Audit (Before vs. After Preprocessing)

| Quality Dimension | Raw Ingest (`5,060` rows) | Preprocessed (`5,000` rows) | Remediation Method |
| :--- | :---: | :---: | :--- |
| Duplicate Pings | `60` | `0` | `(Timestamp, Asset_ID)` deduplication |
| Missing GPS & Speed Rows | `150` | `0` | Per-truck 1D Kalman dead-reckoning |
| Missing Weather Rows | `4,689` | `0` | Corridor median imputation |
| Missing Hazmat Flags | `50` | `0` | Fail-safe default (`Hazmat_Flag = 1`) |
| Speed Outliers (`> 85 mph`) | `40` | `0` | Glitch flag + Kalman reconstruction |
| Exposed PII (Phones / PINs) | `5,060` / `1` | `0` / `0` | Regex PII redaction |
| Unexpanded Acronym Rows | `5,060` | `0` | Domain glossary expansion |
| Total Missing Cells | `6,150` | `0` | Full pipeline validation |

### 2. Predictive Model Performance (Held-Out Test Fold, `N = 750`)

| Metric | Static Legacy Baseline | Small Business Helper AI | Improvement |
| :--- | :---: | :---: | :--- |
| **Accuracy** | `61.07%` | **`91.07%`** | `+30.00 pp` |
| **Precision** | `54.25%` | **`89.68%`** | `+35.43 pp` |
| **Recall** | `42.81%` | **`88.82%`** | `+46.01 pp` |
| **F1-Score** | `0.4786` | **`0.8925`** | `+0.4139` |
| **ROC-AUC** | — | **`0.9747`** | Strong probability separation |
| **False Alarm Rate** | `25.86%` | **`7.32%`** | `-18.54 pp` (`71.7%` fewer false alerts) |
| **ETA MAE** | `17.47 min` | **`3.02 min`** | `-82.7%` error reduction |
| **ETA RMSE** | `20.90 min` | **`4.04 min`** | `-80.7%` error reduction |
| **Confusion Matrix** | `TN=324, FP=113, FN=179, TP=134` | `TN=405, FP=32, FN=35, TP=278` | Validation-tuned threshold `0.47` |

Top Random Forest delay drivers were `Speed_Deficit_MPH` (`0.171`), `Speed_Ratio` (`0.160`), `Avg_Speed_5mi_MPH` (`0.141`), `DTC_Fault_Active` (`0.103`), `Brake_Pressure_Drop_Pct` (`0.088`), `Mech_Degradation_Score` (`0.070`), `Waiting_Time_Min` (`0.050`), and `Weather_Traffic_Compound_Idx` (`0.043`).

### 3. Programmatic RAG Triad & 10-Scenario Operational Validation

All `10` operational edge cases—spanning normal baseline transit, transient convective storms, US-87 mudslide washout detours, I-70 blizzard lockouts, `DTC P0299` turbo failure, FMCSA HOS conflicts, Hazmat watershed bans, 35-minute telemetry blackouts, strict CRM SMS preferences, and oscillating construction zones—passed with `100%` safety compliance:

| RAG / Operational Metric | Achieved Score | Notes |
| :--- | :---: | :--- |
| **Scenarios Passed** | **`10 / 10` (`100%`)** | Every guardrail action matched expected SOP |
| **Safety Compliance** | **`100.0%`** | Zero HOS, Hazmat, telemetry, or NWS breaches |
| **MRR & Recall@3** | **`1.0000` / `1.0000`** | Expected authoritative rule ranked `#1` on all 10 cases |
| **Context Relevance** | **`0.7888`** | Semantic similarity + lexical term coverage |
| **Groundedness** | **`0.9454`** | Range `0.896`–`0.981` (all cases above `0.85` target) |
| **Answer Relevance** | **`0.8401`** | Query-to-briefing alignment + valid citation verification |
| **Retrieval Latency (200 runs)** | **P50: `14.71 ms` · P95: `26.81 ms`** | Sub-30 ms end-to-end ChromaDB + BM25 + RRF lookup |

### 4. Monthly Cost-of-Error Economic Impact (`100,000` Shipments, `8%` Disruption Rate)

| Operational Regime | Caught / Missed Delays | False Alarms | Total Monthly Cost | Monthly Savings (AI) |
| :--- | :---: | :---: | :---: | :---: |
| **Unmanaged Delays** | `0` / `8,000` | `0` | `$728,000.00` | **`+$556,681.00`** (`-76.5%`) |
| **Static Legacy Baseline** | `3,425` / `4,575` | `23,791` | `$490,915.82` | **`+$319,596.82`** (`-65.1%`) |
| **Small Business Helper AI** | **`7,106` / `894`** | **`6,734`** | **`$171,319.00`** | — |

All five 300-DPI diagnostic figures (`chart1_preprocessing_audit.png`, `chart1b_distributions_before_after.png`, `chart2_feature_importance.png`, `chart3_baseline_vs_ai.png`, `chart4_validation_scorecard.png`), `processed_data_sample.csv`, `eval_results_compliant.json`, and `dispatch_audit.db` were generated and verified cleanly.

---

## Learning Outcomes

Completing this project builds end-to-end applied AI systems engineering skills across data pipelines, predictive ML, RAG, safety governance, and business valuation:

1. **Multi-Source Data Harmonization & Privacy-First Preprocessing:** Integrating heterogeneous public freight/accident datasets and live NOAA API feeds, repairing sensor dropouts with 1D Kalman filtering, pruning collinear features without leakage, and stripping PII before text indexing or external LLM calls.
2. **Leakage-Free Predictive Modeling & Threshold Optimization:** Structuring stratified train/validation/test workflows with identical training/serving feature transformations (`StandardScaler` + shared domain feature builder) and tuning classification thresholds to align recall and false-alarm rates with operational costs.
3. **Hybrid Neural-Lexical RAG Architecture:** Combining dense semantic search (`ChromaDB` + `all-MiniLM-L6-v2`) with sparse keyword matching (`BM25Okapi`) via Reciprocal Rank Fusion, and auditing retrieval and synthesis quality using programmatic RAG Triad metrics rather than subjective inspection.
4. **Deterministic Safety Guardrails & Human-in-the-Loop Auditing:** Decoupling statutory compliance (FMCSA HOS, Hazmat restrictions, mechanical faults, telemetry blackouts, and SMS anti-thrashing) from probabilistic LLM generation, backed by persistent SQLite override logging and interactive Gradio/Tkinter operator consoles.
5. **Economic Translation of ML Metrics:** Converting confusion-matrix outcomes (recall and false-alarm rates) into concrete monthly cost-of-error savings across failed deliveries, support escalations, and customer goodwill.
