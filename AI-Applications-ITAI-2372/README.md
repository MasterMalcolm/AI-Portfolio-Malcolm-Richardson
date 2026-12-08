# Agentic Logistics AI

**ITAI 2372 · Applied AI Systems**  
**Author:** Malcolm Richardson

An interactive, self-contained web application and operational showcase for **Small Business Helper AI**—an agentic logistics dispatch system designed for regional Class 8 freight fleets. The system predicts $>20$-minute freight delays, verifies legal detours against DOT/FMCSA/CRM regulations using Hybrid RAG, enforces deterministic safety guardrails, suppresses customer SMS spam, and escalates high-risk exceptions to human dispatchers.

---

## Key Features & Workspace Modes

The application (`agentic_logistics_ai.html`) runs entirely in the browser with zero external dependencies and is organized into three interactive modes:

### 1. Guided Workflow (7-Step Walkthrough)
A structured tour of the system's design, data engineering, and governance:
1. **The Job:** Interactive SVG map of 5 regional freight corridors (**US-87 North MT**, **I-90 West MT**, **I-70 Mountain CO**, **US-287 North TX**, **I-10 East TX**) plus a Before vs. After Preprocessing Audit ($N=5,060 \rightarrow 5,000$ clean records).
2. **The Canvas:** Interactive 6-stage Agentic Architecture Pipeline and Agent Design Canvas.
3. **The Tools:** Breakdown of the 6 modular tools (`run_preprocessing`, `gbdt_predict_delay`, `hybrid_rag_retrieve`, `safety_gatekeeper`, `check_and_log_sms`, `log_dispatcher_override`).
4. **Watch a Run:** Step-by-step recorded execution traces (`TC-3` US-87 Mudslide, `TC-6` FMCSA HOS Conflict, `TC-7` Hazmat Watershed Ban, `TC-5` Mechanical DTC P0299) illustrating the **Sense → Plan → Act → Check → Ask** loop.
5. **Model & ROI:** Performance comparison against a static legacy baseline, Random Forest feature importances, and an interactive **Monthly Cost-of-Error Simulator**.
6. **Break It:** 6 stress-tested edge cases, the 10-Case Validation Scorecard (10/10 PASS), and Programmatic RAG Triad benchmarks.
7. **Who Decides:** Autonomy Ladder, allowed vs. prohibited agent actions, and human-in-the-loop chain of responsibility.

### 2. Dispatcher Desk (10-Case Triage Lab)
An interactive evaluation desk covering all 10 validation scenarios (`TC-1` through `TC-10`):
- Inspect live truck telemetry, ML feature signals, Hybrid RAG citations, and deterministic guardrail checks.
- Practice making dispatcher triage calls (*Approve Detour & SMS*, *Hold Route / Suppress SMS*, *Escalate / Stage / Veto*, or *Flag Maintenance Depot*).
- Reveal policy-verified outcomes and export your session as `dispatcher_desk_audit.json`.

### 3. Live Simulator
A client-side simulation engine with two sub-modes:
- **Dispatcher Exception Console:** Adjust live telemetry sliders (speed, NOAA precipitation, ELD HOS remaining, detour time, signal silence, speed oscillation, CRM threshold) and hazard flags (Hazmat Class 3, Road Blocked, Watershed, NWS Emergency, OBD-II DTC P0299). Includes live regex PII redaction (phone numbers & gate PINs), client-side Hybrid RAG (BM25 + dense overlap via RRF), a 60-minute SMS rate limiter, a Human Dispatcher Override bar, and an exportable SQLite-style audit log (`dispatch_audit.db`).
- **Driver Quick-Query Assistant (Cab Mode):** A streamlined, voice-friendly interface for Class 8 operators featuring quick-ask corridor chips, HOS/signal-stale alerts, and mandatory in-cab driver refusal authority.

---

## System Architecture

```text
[01 Sense & Ingest] → [02 Clean & Engineer] → [03 ML Forecast (GBDT)]
         ↓                                              ↓
[06 Synthesize & Ask] ← [05 Safety Gatekeeper] ← [04 Hybrid RAG (RRF)]
```

- **Data Provenance & Preprocessing:** Harmonizes three public freight/traffic datasets (`smart-logistics-supply-chain-dataset`, `logistics-and-supply-chain-dataset`, `us-accidents`) and 15 live NOAA NWS alerts (MT, TX, CO) into 5,000 clean records using 1D Kalman dead-reckoning imputation, $>85\text{ mph}$ sensor glitch clamping, regex PII redaction, and domain acronym expansion.
- **ML Forecasting:** 240-tree Gradient Boosted Decision Tree (GBDT) Classifier (validation-tuned threshold $= 0.470$) and Regressor trained on 13 scaled domain features via a shared `_build_feature_row()` pipeline to eliminate training-serving skew.
- **Hybrid RAG:** Fuses Dense retrieval (`ChromaDB` + `all-MiniLM-L6-v2`) and Sparse retrieval (`Rank-BM25`) using Reciprocal Rank Fusion ($k=60$) with a $+0.0002$ corridor tie-breaker across 33 knowledge chunks (13 DOT/FMCSA/SOP/CRM rules, 15 live NOAA alerts, 5 redacted corridor logs).
- **Deterministic Safety Gatekeeper:** A 10-priority Python guardrail ladder that unconditionally vetoes illegal or unsafe actions before LLM synthesis (e.g., $>15\text{ min}$ signal blackouts, active NWS emergencies, DTC P0299 mechanical faults, Class 3 Hazmat watershed bans, and FMCSA 11-hour HOS arithmetic violations).

---

## Validation & Benchmarks

### Predictive Performance (Held-Out Test Split, $N=750$)
| Metric | Small Business Helper AI (GBDT) | Static Legacy Baseline |
| :--- | :---: | :---: |
| **Accuracy** | **91.1%** | 61.1% |
| **Precision** | **89.7%** | 54.3% |
| **Recall** | **88.8%** | 42.8% |
| **F1 Score** | **89.3%** | 47.9% |
| **ROC-AUC** | **0.975** | — |
| **False Alarm Rate** | **7.3%** | 25.9% |
| **ETA MAE / RMSE** | **3.02 / 4.04 min** | 17.47 / 20.90 min |

### RAG Triad & Operational Metrics
- **MRR / Recall@3:** `1.000` / `1.000`
- **Groundedness:** `0.943` (Target $\ge 0.85$)
- **Answer Relevance:** `0.840` (Target $\ge 0.70$)
- **Context Relevance:** `0.789` (Target $\ge 0.65$)
- **Safety Compliance:** `100%` (10/10 validation cases passed)
- **Retrieval Latency (200-run benchmark):** `14.53 ms` (p50) / `28.61 ms` (p95)
- **Economic Impact:** Reduces monthly cost-of-error to **$171.3k** (vs. **$728.0k** unmanaged), saving **$319.6k/month** over the static legacy baseline at 100,000 monthly shipments and an 8% disruption rate.

---

## Quick Start

Because the entire interactive workspace is packaged as a single standalone HTML file, no build step or server is required:

1. **Clone the repository:**
   ```bash
   git clone https://github.com/<your-username>/<your-repo-name>.git
   cd <your-repo-name>
   ```
2. **Open the application:**
   Double-click `agentic_logistics_ai.html` or open it directly in any modern web browser (Chrome, Edge, Firefox, Safari).

---

## Repository Structure

```text
.
├── agentic_logistics_ai.html   # Self-contained interactive web application (HTML/CSS/JS)
└── README.md                   # Project documentation
```

---

## License

This project was developed for academic and demonstration purposes as part of **ITAI 2372 (Applied AI Systems)**.
