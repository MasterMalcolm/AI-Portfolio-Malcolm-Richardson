# Lab 11: Deploying a Data Workflow on a Cloud Platform

**Course:** ITAI 2377 — Data Science for AI and Robotics | Houston City College  
**Module:** Module 11: Cloud Platforms for AI Implementation (Bonus Lab) | Instructor: Patricia McManus  
**Scenario:** FreshMart Event-Driven Cloud Sales Pipeline  
**Stack:** Python · `pandas 2.2.3` · `numpy` · `matplotlib` · `sqlite3` · `fnmatch` · `hashlib`

---

## Problem Statement

Deploying an AI data workflow to the cloud requires balancing architecture, economics, reliability, and security before a single line of production infrastructure is provisioned. Teams must select the right service abstraction (`IaaS`, `PaaS`, `SaaS`, or `Serverless`), understand what security duties remain theirs under the shared responsibility model, and decide when to buy dedicated hardware (CapEx) versus rent on-demand or interruptible spot compute (OpEx). Once deployed, an automated cloud pipeline faces operational hazards: corrupt daily exports can poison downstream warehouse tables, misconfigured object-storage triggers can spark infinite serverless recursion loops, unpartitioned full-table scans can inflate query bills quietly, and overly permissive IAM roles can widen the blast radius of software bugs or compromised credentials.

This lab simulates a complete cloud-style data workflow locally—using a folder as an object storage bucket, a Python listener as a serverless function, and SQLite as a cloud data warehouse—to practice cloud decision-making, event-driven processing, automated data quarantine, cost metering with budget alerts, least-privilege IAM policies, and cross-cloud platform architecture without requiring a paid cloud account.

---

## Approach and Methodology

All simulations run reproducibly (`np.random.seed(11)`) inside the notebook across seven structured modules:

### 1. Cloud Service Models & Shared Responsibility Analysis
* Classified six real-world AI and analytics scenarios into `IaaS`, `PaaS`, `SaaS`, or `Serverless`, verified against an MD5 hash-based answer checker.
* Analyzed the shared responsibility boundary for SaaS analytics dashboards, identifying customer-owned controls (access governance, MFA, data classification, and link-sharing policies) versus provider-managed layers.

### 2. Cloud Economics Modeling (CapEx vs. OpEx & Spot Pricing)
* Implemented `cloud_monthly_cost(hours, rate)` (`hours * rate`) and `spot_monthly_cost(hours, rate)` (`hours * 1.2 * rate * 0.3`, accounting for a `70%` spot discount paired with `20%` rework overhead from interruptions).
* Plotted 36-month cumulative spend comparing an owned GPU server (`$30,000` upfront + `$400/month` upkeep) against on-demand (`$3.00/hr`) and spot cloud GPUs across steady (`600 hrs/month`) and spiky (`100 hrs/month`) utilization profiles.

### 3. Event-Driven Object Storage, Serverless Processing & Warehouse Loading
* Built `LocalBucket("freshmart-datalake")` supporting `put()`, `get()`, `list()`, and an `on_object_created()` event hook across three lake zones: `raw/`, `curated/`, and `quarantine/`.
* Simulated seven nightly `200`-row retail sales exports (`2026-10-01` to `2026-10-07`) across `3` stores (`S1`, `S2`, `S3`) and `4` products (`milk`, `bread`, `ice_cream`, `soup`), injecting a broken export on Day 5 (`30%` missing `store` IDs and negative transaction amounts).
* Implemented `transform(df)` to drop missing `store` rows, filter `amount > 0`, and aggregate revenue (`total_amount`) and transaction count (`n_sales`) per `(sale_date, store, product)`.
* Implemented `quality_check(df)` to fail files exceeding `5%` missing `store` IDs or containing fewer than `100` rows.
* Subscribed serverless function `handle_new_file(event)` strictly to `raw/` prefixes (ignoring writes to `curated/` and `quarantine/` to prevent recursive triggers): failing files route to `quarantine/`, while passing files write curated CSVs and append into the SQLite `cloud_warehouse.db` (`daily_sales` table).

### 4. Usage Metering & Automated Budget Alerting
* Instrumented a `meter` dictionary tracking `function_runs`, `gb_stored`, and `gb_scanned` (including analyst SQL query scans against `cloud_warehouse.db`) at synthetic unit rates (`$0.0004/run`, `$0.023/GB-month`, `$5.00/GB scanned`).
* Scaled the 7-day run to a production monthly projection (`monthly_forecast`) and implemented `budget_alert(forecast_total, budget, threshold=0.8)` to fire at or above `80%` of the monthly budget.

### 5. Least-Privilege IAM Policy Verification
* Built a wildcard policy evaluator (`is_allowed` via `fnmatch`) and authored a least-privilege `function_policy` granting only `read` on `raw/*` and `write` on `curated/*` and `quarantine/*`, explicitly denying deletes, writes to `raw/*`, and reads to sensitive paths like `hr/*`.

### 6. Multi-Cloud Service Mapping & Production Stack Design
* Mapped seven core workflow jobs across AWS, Microsoft, Google Cloud (noting Gemini Enterprise Agent Platform), and Snowflake.
* Designed an end-to-end AWS production deployment for a startup whose engineers already know AWS (`Amazon S3`, `S3 Event Notifications + AWS Lambda`, `AWS Lambda / AWS Glue`, `Amazon Athena / Redshift Serverless`, `Amazon EventBridge Scheduler`, `AWS Glue Data Quality`, and `AWS Budgets + SNS`), alongside architectural trade-off analyses on hybrid buy/rent mixes, serverless limits, and avoiding vendor lock-in.

---

## Results and Evaluation

All six interactive tasks, automated checks, and simulated workflow runs executed cleanly with verified outputs:

| Lab Component | Test / Scenario | Verified Result | Key Takeaway |
| :--- | :--- | :--- | :--- |
| **Service Models** | 6 scenario classifications (A–F) | **`6 of 6 correct`** | Distinguished IaaS (VMs), PaaS (managed ML), SaaS (browser BI), and Serverless (event functions & pay-per-request APIs) |
| **GPU Economics (36 mo)** | `100` GPU hrs/month | On-demand `$300/mo` (`$10,800`), Spot `$108/mo` (`$3,888`), Own `$44,400` | Renting beats owning overwhelmingly for intermittent/spiky training |
| **GPU Economics (36 mo)** | `600` GPU hrs/month | On-demand `$1,800/mo` (`$64,800`), Spot `$648/mo` (`$23,328`), Own `$44,400` | Owning crosses on-demand near month `22`, while fault-tolerant Spot remains lowest overall |
| **Event-Driven Pipeline** | 7 nightly exports (`Oct 1–7`) | **`6` loaded (`12` rows/day -> `72` rows)**; Day 5 **`QUARANTINED`** (`30%` missing `store`) | Bucket stored `14` objects (`7` raw, `6` curated, `1` quarantine); bad data never polluted `daily_sales` |
| **Warehouse Analytics** | Revenue & sales by store (6 clean days) | `S1`: `$3,378.34` (`411`), `S3`: `$3,276.82` (`402`), `S2`: `$3,007.41` (`387`) | Verified `1,200` clean transactions queried directly from SQLite warehouse |
| **Cost Meter & Budget** | Scaled monthly forecast (`$600` vs. `$5,000`) | Functions `$140.00`, Storage `$2.43`, Queries **`$409.60`** · **Total `$552.03`** | `$600` budget (`80% = $480`): **`alert = True`**; `$5,000` budget: **`alert = False`** |
| **IAM Policy Check** | 6 least-privilege access assertions | **`6/6 access tests passed`** | Allowed `raw/*` reads and `curated/*` + `quarantine/*` writes; blocked deletes, `raw/*` writes, and `hr/salaries.csv` reads |

### Diagnostic & Architectural Findings
* **Query Spend Dominance:** At `$409.60` out of `$552.03` (`~74%` of the projected bill), warehouse data scanning dwarfed both serverless compute (`$140.00`) and object storage (`$2.43`). Date partitioning/clustering, columnar Apache Parquet storage, regional co-location of compute and storage, and shutting down idle resources are the highest-leverage FinOps controls.
* **Recursion & Blast-Radius Safeguards:** Prefix filtering (`if not key.startswith("raw/"): return`) prevents self-triggering serverless loops on `curated/` writes, while least-privilege IAM prevents code bugs or compromised dependencies from deleting immutable `raw/` history or accessing unrelated sensitive prefixes (`hr/`).
* **Portability vs. Native Speed:** Building on a single provider (AWS) accelerates integration and billing governance, whereas adopting open table/file formats (Apache Parquet, Apache Iceberg), standard SQL, containerized Python (Docker), and cloud-agnostic IaC (Terraform) mitigates long-term vendor lock-in.

---

## Learning Outcomes

Completing this lab builds foundational cloud engineering and FinOps judgment for production AI workflows:

1. **Cloud Abstraction & Shared Security Ownership:** Selecting appropriately among `IaaS`, `PaaS`, `SaaS`, and `Serverless`, and recognizing that customer data governance and access controls remain the team's responsibility at every tier.
2. **Cloud Cost Modeling & Hybrid Strategy:** Evaluating CapEx vs. OpEx break-even horizons, matching spot compute to checkpointed batch workloads rather than strict-SLA or live-inference services, and accounting for hidden costs such as data egress, idle GPUs, and engineering maintenance.
3. **Event-Driven Serverless Pipeline Architecture:** Designing prefix-zoned object storage (`raw/`, `curated/`, `quarantine/`) paired with automated quality gates and non-recursive event triggers that isolate corrupt files before warehouse ingestion.
4. **FinOps Metering & Least-Privilege Security:** Implementing usage metering, proactive `80%` budget alerts, and deny-by-default IAM policies complemented by encryption (KMS/TLS) and centralized audit logging (CloudTrail).
5. **Cross-Cloud Translation & Lock-In Mitigation:** Mapping identical pipeline responsibilities across AWS, Microsoft, Google Cloud, and Snowflake while balancing native cloud convenience against open-format portability (Parquet, Iceberg, Docker, Terraform).
