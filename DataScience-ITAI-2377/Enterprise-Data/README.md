# Lab 10: Designing an Enterprise Data Pipeline

**Course:** ITAI 2377 — Data Science for AI and Robotics | Houston City College  
**Module:** Module 10: Enterprise Data Pipelines for AI (Bonus Lab) | Instructor: Patricia McManus  
**Scenario:** FreshMart Nightly Demand Forecasting ("2 A.M. Retrain")  
**Stack:** Python · `pandas 2.2.3` · `SQLite 3.45.1` · `scikit-learn` (`LinearRegression`, `mean_absolute_error`) · `graphlib` (`TopologicalSorter`) · `hashlib` · `json`

---

## Problem Statement

Moving an AI system from an exploratory notebook into daily production depends less on model complexity than on dependable, automated data engineering. In an unattended nightly workflow—such as a grocery chain retraining daily demand forecasts at 2 A.M.—upstream operational tables grow continuously, external APIs experience transient timeouts, and raw feeds frequently contain missing values, duplicates, or invalid negative quantities. Without automated safeguards, bad records silently corrupt model weights, unshifted rolling aggregations or random time-series splits leak future information into training, missing task dependencies trigger race conditions, and unverified retrains can overwrite a healthy production model with a worse one.

This lab constructs a self-contained, local enterprise data pipeline for **FreshMart** using `pandas` and SQLite to practice end-to-end production architecture—covering incremental ingestion, raw data lake storage, warehouse ELT transformations, fail-fast data contracts, point-in-time feature engineering, temporal train/test evaluation with model registry lineage, and DAG orchestration with retries and deployment gates—followed by a custom enterprise architecture design for real-time banking fraud detection.

---

## Approach and Methodology

All pipeline stages run deterministically (`np.random.seed(42)`, `random.seed(42)`) inside a lightweight local environment mirroring cloud production components:

### 1. Synthetic Multi-Source Data Generation
* Generated `60` days of transactional order lines (`2026-09-01` through `2026-10-30`) across `3` stores (`S1`, `S2`, `S3`) and `4` products (`milk`, `bread`, `ice_cream`, `soup`) incorporating weekend demand lifts (`1.3×`) and cooling autumn temperature trends, alongside a `60`-row partner weather feed (`temp_c`, `rain_mm`).
* Deliberately injected realistic upstream defects into `orders`: `4` missing `unit_price` values, `4` negative `quantity` records, and `6` duplicate rows (`726` total rows).

### 2. Batch vs. Incremental Ingestion & Raw Data Lake Landing
* Implemented both `full_load(source)` and watermark-driven `incremental_load(source, watermark)` filtering strictly on `updated_at > watermark` (change-data-capture pattern).
* Landed unmodified source CSVs into a partitioned local data lake directory structure (`lake/raw/<source>/load_date=2026-10-31/<source>.csv`).

### 3. Warehouse Storage & SQL-Based ELT Transformation
* Loaded raw files directly into a SQLite warehouse (`warehouse.db` tables `raw_orders` and `raw_weather`) to follow an **ELT** architecture that preserves raw history for future reprocessing.
* Executed an in-warehouse SQL transformation (`clean_orders`) combining `SELECT DISTINCT` deduplication with `WHERE quantity >= 0 AND unit_price IS NOT NULL`.

### 4. Fail-Fast Data Contract Enforcement
* Defined a formal `CONTRACT` specifying required schema columns, non-null columns, primary-key uniqueness (`order_id`), minimum valid quantity (`>= 0`), and maximum data age (`3` days relative to `2026-10-31`).
* Implemented `check_contract()` and `validate_or_stop()` to raise a custom `ContractError` and halt execution immediately whenever upstream data fails validation.

### 5. Point-in-Time Feature Pipeline & Temporal Model Training
* Aggregated `clean_orders` to daily `(store, product, date)` unit totals, joined `raw_weather`, added `is_weekend`, and computed `avg_units_prev_7d` via `s.shift(1).rolling(7).mean()` so day `D` uses only days `D-7` through `D-1` (strict point-in-time correctness). Included an intentionally `leaky_same_day` feature solely as a diagnostic baseline.
* Trained `LinearRegression` models on `8` features (`avg_units_prev_7d`, `temp_c`, `rain_mm`, `is_weekend`, and one-hot encoded `product`) using a strict chronological split (`CUTOFF = 2026-10-15`) rather than random sampling.
* Fingerprinted `feature_table.csv` with a truncated SHA-256 hash (`data_snapshot`) and emitted a JSON model registry record capturing version, timestamp, feature list, split metadata, and test MAE.

### 6. DAG Orchestration, Targeted Retries & Deploy Gate
* Modeled a 6-task workflow (`ingest_orders`, `ingest_weather`, `validate`, `transform`, `train`, `deploy_if_better`) using Python's `graphlib.TopologicalSorter`, enforcing that `transform` waits for both `validate` and `ingest_weather`.
* Built `run_dag()` with differentiated fault handling: transient errors (simulated via a `ConnectionError` timeout on the first `ingest_weather` call) retry up to `2` times, whereas `ContractError` halts immediately without retrying.
* Enforced a promotion gate in `deploy_if_better()` that deploys the newly trained model only when `new_mae < prod_mae`.

### 7. Enterprise Architecture Design (Real-Time Bank Fraud Detection)
* Designed an end-to-end architecture for flagging fraudulent card swipes within seconds: Kafka streaming + Debezium CDC ingestion, Delta Lake lakehouse + Redis online store, Apache Flink real-time window features (`swipe_count_last_10m`, `distance_from_prev_swipe_km`) paired with nightly Spark batch retraining, a `< 100 ms` gRPC/REST serving endpoint, Apache Airflow orchestration, strict freshness/schema contracts (`< 2s` lag, `amount > 0`), and PagerDuty/fraud-ops alerting on P99 latency or decline-rate anomalies.

---

## Results and Evaluation

Every stage of the FreshMart pipeline executed cleanly end-to-end, confirming data volume reductions, fail-fast contract enforcement, leakage prevention, and resilient DAG orchestration:

| Pipeline Stage | Component / Artifact | Verified Outcome |
| :--- | :--- | :--- |
| **Ingestion** | Full vs. Incremental (`watermark = 2026-10-28T23:00:00`) | Full load moved `726` rows; incremental load moved **`24` rows** (`96.7%` reduction) |
| **Data Lake** | Partitioned raw CSVs (`load_date=2026-10-31`) | Landed `orders.csv` (`37 KB`) and `weather.csv` (`1 KB`) unmodified |
| **Warehouse ELT** | `raw_orders` -> `clean_orders` (SQLite) | Reduced `726` raw rows to **`712` clean rows** (removed `6` duplicates, `4` null prices, `4` negative quantities) |
| **Data Contract** | `validate_or_stop()` on raw vs. clean | **`raw_orders` STOPPED** (`4` null prices, `6` duplicate IDs, `4` negative quantities); **`clean_orders` passed** (`712` rows) |
| **Feature Table** | `feature_table.csv` (point-in-time `shift(1).rolling(7)`) | Produced **`628` rows × `9` columns** (`2026-09-08` to `2026-10-30`) |
| **Model Evaluation** | `LinearRegression` (`437` train / `191` test rows) | Time-based split MAE: **`5.60` units** (vs. `5.49` random split; `0.00` with `leaky_same_day`) |
| **Model Registry** | `freshmart_daily_demand` `v1` | Logged SHA-256 snapshot `664bcf2fe417`, `8` features, `2026-10-15` cutoff, `test_mae: 5.6` |
| **DAG Orchestrator** | `TopologicalSorter` + retry/gate runner | Executed `['ingest_orders', 'ingest_weather', 'validate', 'transform', 'train', 'deploy_if_better']`; retried weather timeout on attempt 2; deployed `v1` (`5.6 < 9.0` prod MAE) |

### Analytical Findings
* **Temporal Honesty vs. Subtle & Severe Leakage:** Random splitting produced an artificially lower test MAE (`5.49` vs. `5.60` units) because future dates leaked seasonal cooling trends into training, while adding `leaky_same_day` collapsed MAE to `0.00` units—demonstrating why strict `.shift(1)` windows, chronological cutoffs, and skepticism of unrealistically low errors are essential in forecasting pipelines.
* **Targeted Failure Policies:** Retrying `ingest_weather` recovered automatically from a simulated transient API timeout on attempt 2, while failing fast without retrying on `ContractError` prevented deterministic data corruption from reaching model training or overwriting the live production model.
* **Freshness vs. Cost/Complexity Trade-Offs:** In the Part 9 bank fraud architecture, sub-second serving freshness justifies streaming infrastructure (Kafka, Flink, Redis, `< 100 ms` endpoint) on the inference path, while keeping model retraining on a nightly Airflow/Spark batch cadence controls operational cost and avoids instability from delayed chargeback labels.

---

## Learning Outcomes

Completing this lab develops practical production ML and data-engineering competencies:

1. **Scalable Ingestion & Lake/Warehouse Design:** Choosing between full batch loads and watermark-based incremental ingestion, understanding watermark-loss failure modes (duplicates vs. silent data gaps), and applying **ELT** so immutable raw files remain available for reprocessing when business logic changes.
2. **Fail-Fast Data Governance:** Authoring enforceable data contracts across schema, nullability, uniqueness, value ranges, and freshness to stop corrupted feeds before they poison downstream models.
3. **Leakage-Free Feature & Training Pipelines:** Implementing point-in-time rolling aggregations (`.shift(1).rolling(...)`), chronological train/test splits, SHA-256 dataset snapshot hashing, and reproducible model registry entries—and recognizing how feature stores prevent training-serving skew.
4. **Resilient Workflow Orchestration:** Structuring task dependencies with a DAG (`TopologicalSorter` / Airflow concepts), separating retryable transient infrastructure failures from non-retryable data-quality errors, and protecting production with metric-based deployment gates.
5. **End-to-End Systems Architecture:** Translating latency SLAs and domain constraints into concrete choices across ingestion, storage, stream/batch processing, serving, contracts, and alerting.
