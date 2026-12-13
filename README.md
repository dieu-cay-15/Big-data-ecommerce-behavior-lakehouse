# Multi-Category E-Commerce Behavior Lakehouse & Leakage-Free ML System

A production-grade **Hybrid Medallion Lakehouse** (`DuckDB + Polars` local out-of-core + `PySpark 3.5` cloud notebooks) and **Leakage-Free Applied ML System** built for the **7-month REES46 / Kaggle Multi-Category Store dataset (`Oct 2019 – Apr 2020`, ~411M user interaction events, 16.46 GB compressed `.csv.gz`)**.

Designed to run smoothly on an **8 GB RAM laptop** (via memory-bounded DuckDB out-of-core streaming) while sharing an identical **ZSTD Parquet Silver/Gold contract** with **1-click Google Colab / Kaggle PySpark notebooks** for full 411M-row cloud execution.

---

## Architecture

```mermaid
flowchart LR
    subgraph Sources["1. Data Sources (7 Months, ~411M Events)"]
        R1["REES46 Open CDP Mirror (.csv.gz, 16.46 GB)"]
        R2["Deterministic 7M Synthetic Generator (CI/Smoke)"]
    end

    subgraph Bronze["2. Bronze Layer (Never Decompressed)"]
        B1["Monthly .csv.gz Partitions (2019-Oct -> 2020-Apr)"]
    end

    subgraph Silver["3. Silver Layer (Partitioned ZSTD Parquet)"]
        E1["Local Engine: DuckDB Out-of-Core (<= 4GB RAM)"]
        E2["Cloud Engine: PySpark 3.5 AQE (Google Colab / Kaggle)"]
        DQ["Automated Data Quality Gate (JSON + Parquet Audit)"]
    end

    subgraph Gold["4. Gold Layer & Point-in-Time Feature Store"]
        G1["Analytics Marts (Daily KPI, Calendar-Normalized DOW, Cohort, COVID Shift)"]
        G2["User-Level RFM Snapshots (1 Row = 1 Unique User)"]
        G3["Temporal ML Tables (Strict Cutoff T -> Label T+1)"]
        G4["Time-Decayed Implicit Interaction Matrix"]
    end

    subgraph ML["5. Core ML Systems"]
        M1["Segmentation: User RFM K-Means + Migration Matrix"]
        M2["Purchase Propensity: LightGBM + Isotonic Calibration + SHAP + PSI Drift"]
        M3["Hybrid Recommender: Item-Item BM25 + SVD / PySpark ALS + Cold-Start Router"]
    end

    subgraph Serve["6. Serving & Verification"]
        S1["5-Page Streamlit Interactive Dashboard"]
        S2["Pytest Suite (11 Automated Tests + Leakage Invariants)"]
    end

    Sources --> Bronze --> E1 & E2 --> DQ
    DQ --> G1 & G2 & G3 & G4
    G2 --> M1
    G3 --> M2
    G4 --> M3
    G1 & M1 & M2 & M3 --> S1
    ML --> S2
```

---

## Engineering Case Study: 5 Critical Flaws Fixed from Legacy Prototype

This project is a ground-up rebuild of an earlier university Big Data report. Auditing the legacy codebase uncovered 5 classic production data science pitfalls—each now eliminated and protected by automated `pytest` invariants:

| # | Legacy Flaw | Impact in Legacy Prototype | Production Fix in This Lakehouse |
| :-: | :--- | :--- | :--- |
| **1** | **Scope & Metric Mismatch** | Report claimed 42.3M events / 7 months (`$48.75` avg price), while code actually ran `.limit(10_000_000)` (8 days). | Partitioned 7-month pipeline (`year_month=YYYY-MM`); every KPI and table dynamically computed from `gold/dq_summary.parquet`. |
| **2** | **Global IQR Price Truncation** | Capped prices globally at `Q3 + 1.5*IQR = $803.28`, artificially squashing **789,726 luxury electronics rows**. | Zero global price capping; repairs `price <= 0` via `product_id -> cat_l2` median lookup with explicit `is_price_imputed` flag. |
| **3** | **Double-Counted Tuesday & Blind Denoising** | Oct 1–8 contained **2 Tuesdays**, doubling Tuesday's raw event sum; K-Means Z-score deleted 11.93% of data (risking VIP loss). | Calendar-normalized `AVG(daily_events)` per `(day_of_week, hour)`; transparent rule-based `is_bot_user` flag preserving human VIPs. |
| **4** | **Event-Level Clustering** | Clustered **8.8M individual event rows** and mislabeled row count as `total_users` (actual unique users: 1.04M). | Strict **`1 row = 1 unique user_id`** 90-day RFM snapshots asserted in code and `tests/test_segmentation.py`, plus Month-over-Month Migration Matrix. |
| **5** | **Target & Temporal Leakage (`R² = 0.982`)** | Predicted `price_clean` using `price_engagement_ratio` (derived from `price`!) and split rows randomly across time & users. | Retired leaky price regression; built strict **Out-of-Time Temporal Purchase Propensity** (`max_feature_ts < cutoff_ts <= min_label_ts` enforced in `tests/test_leakage_invariants.py`) and added the missing **Hybrid Implicit Recommender**. |

---

## Verified Local Smoke Benchmark (7-Month Deterministic Dataset)

Verified end-to-end via `uv run ecom smoke` and `uv run pytest -v` (**11/11 tests passing, 0 ruff lint errors**):

### 1. User-Level RFM Segmentation (`2019-12 -> 2020-02 -> 2020-04`)
- **Granularity**: Strictly 1 row per unique non-bot `user_id` (`2,630` unique users in `2020-04` snapshot).
- **Model**: `log1p` + `RobustScaler` + `MiniBatchKMeans` (`k=4`, Silhouette = `0.3251`, Davies-Bouldin = `1.2878`).
- **Deliverables**: Automated business segment naming (*Champions / VIP Buyers*, *High-Intent Shoppers*, *Active Window Shoppers*, *Casual / One-Time Browsers*) + Month-over-Month **Segment Migration Matrix**.

### 2. Next-30-Day Repeat-Purchase Propensity (Out-of-Time `Apr 2020` Holdout)
- **Temporal Split**: Train (`Jan + Feb 2020` targets) → Validation (`Mar 2020`) → Out-of-Time Test (`Apr 2020`).
- **Leakage Guard**: `assert_no_temporal_leakage()` passed on all 4 windows.

| Model (OOT Apr 2020) | PR-AUC | ROC-AUC | Brier Score | Top-10% Lift | Buyers Captured (Top 10%) | GMV Captured (Top 10%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | `0.7684` | `0.8936` | `0.1244` | `3.17x` | `31.7%` | `46.4%` |
| LightGBM (Raw) | `0.7911` | `0.9001` | `0.1114` | `3.34x` | `33.4%` | `53.1%` |
| **LightGBM + Isotonic Calibration** | **`0.7711`** | **`0.8985`** | **`0.1038`** | **`3.36x`** | **`33.6%`** | **`52.6%`** |

### 3. Hybrid Implicit Recommender (Out-of-Time `Apr 2020` Purchase Holdout)

| Recommender Strategy (Warm Users, Top-10) | Recall@10 | NDCG@10 | MAP@10 | HitRate@10 | Catalog Coverage@10 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Global Popularity (Baseline 1) | `0.0635` | `0.0448` | `0.0249` | `0.1689` | `2.0%` |
| Category Popularity (Baseline 2) | `0.0899` | `0.0553` | `0.0302` | `0.1971` | `14.0%` |
| Implicit TruncatedSVD (Latent Factors) | `0.3812` | `0.2921` | `0.1966` | `0.6555` | `80.2%` |
| Item-Item BM25 Cosine Co-occurrence | `0.5865` | `0.4084` | `0.2833` | `0.8056` | `100.0%` |
| **Hybrid (Item-Item BM25 + SVD + Cold-Start Router)** | **`0.5362`** | **`0.3817`** | **`0.2633`** | **`0.7641`** | **`99.8%`** |

*(Full 411M-row PySpark Implicit ALS + GBT benchmarks are generated directly via the 1-click Google Colab notebooks below.)*

---

## Hybrid Execution: Local (DuckDB) + Cloud (Google Colab PySpark)

### Option A — Local Quickstart (8 GB RAM Laptop, Windows / Linux / macOS)

```powershell
# 1. Install dependencies with uv (Python 3.12)
uv sync --python 3.12 --extra dev

# 2. Run automated lint + unit & leakage invariant tests
uv run ruff check src tests app
uv run pytest -v

# 3. Run full 7-month synthetic smoke pipeline (Bronze -> Silver -> Gold -> 3 Models)
uv run ecom smoke

# 4. Launch the 5-page interactive Streamlit portfolio dashboard
uv run streamlit run app/dashboard.py
```

To run locally on real REES46 monthly files (stored outside Git at `DATA_ROOT=D:/ecommerce_lakehouse_data`):

```powershell
uv run ecom download --months 2019-10          # Single month (1.62 GB .csv.gz)
uv run ecom download --months all              # All 7 months (16.46 GB .csv.gz)
uv run ecom build-silver --months all          # Out-of-core DuckDB -> ZSTD Parquet + DQ
uv run ecom build-gold                         # 8 Gold Analytics Marts
uv run ecom train-all --rebuild-features       # Segmentation + Purchase + Recommender
```

### Option B — Full-Scale 411M-Row Execution on Google Colab (PySpark 3.5)

All 4 PySpark notebooks are validated with `nbformat` and support 3 modes (`SAMPLE_DRIVE`, `SINGLE_MONTH`, `FULL_7M_STREAMING`):
- `notebooks/pyspark/00_colab_end_to_end_runner.ipynb` — **1-Click Master Runner** (streams `.csv.gz` from REES46 mirror at 100–300 MB/s, deletes raw temp files after each month, persists Parquet & Gold Marts to Google Drive).
- `notebooks/pyspark/01_pyspark_bronze_to_silver.ipynb` — Modular Bronze → Silver PySpark ETL + DQ Gate.
- `notebooks/pyspark/02_pyspark_gold_and_rfm.ipynb` — Spark SQL Gold Marts + PySpark MLlib User-Level KMeans.
- `notebooks/pyspark/03_pyspark_als_and_gbt.ipynb` — PySpark MLlib Implicit ALS Recommender + Temporal GBT.

After running on Colab, copy `MyDrive/ecommerce_lakehouse_colab/gold/` and `artifacts/` into `DATA_ROOT` to explore real 411M-row insights instantly in the local Streamlit Dashboard.

---

## Repository Layout

```text
ecommerce-behavior-lakehouse/
├── configs/pipeline.yaml               # 7-month catalog, DuckDB limits, bot rules, temporal windows
├── src/ecom_lakehouse/
│   ├── config.py                       # Pydantic runtime settings & memory-bounded DuckDB factory
│   ├── ingestion/
│   │   ├── download.py                 # Resumable REES46 streaming downloader + 7M synthetic generator
│   │   └── bronze_to_silver.py         # Idempotent DuckDB out-of-core Bronze -> Silver ZSTD Parquet
│   ├── quality/validator.py            # Per-month Data Quality Gate -> JSON & Parquet summary
│   ├── analytics/gold_marts.py         # 8 Gold Marts (KPI, Normalized DOW, Cohort, COVID Shift)
│   ├── features/                       # Strict point-in-time RFM, Purchase, & Implicit Rec builders
│   ├── models/                         # Segmentation, Purchase Propensity, Hybrid Recommender, Evaluation
│   ├── colab_sync.py                   # Programmatic PySpark/EDA notebook generator & Colab bundler
│   └── cli.py                          # Typer CLI entrypoint (`ecom`)
├── notebooks/
│   ├── pyspark/                        # 4 validated Colab/Kaggle PySpark notebooks
│   └── local_eda/                      # Local Gold Mart EDA notebook
├── app/dashboard.py                    # 5-page Streamlit portfolio dashboard
├── tests/                              # 11 pytest tests (DQ, Leakage Invariants, Models, Notebooks)
├── pyproject.toml
└── run.ps1
```
