# Hệ Thống Lambda Medallion Lakehouse & Machine Learning Hành Vi Thương Mại Điện Tử (411.7 Triệu Sự Kiện)

[![Lakehouse CI](https://github.com/dieu-cay-15/Big-data-ecommerce-behavior-lakehouse/actions/workflows/ci.yml/badge.svg)](https://github.com/dieu-cay-15/Big-data-ecommerce-behavior-lakehouse/actions/workflows/ci.yml)
[![Streamlit Live App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://bigdata-ecommerce-lakehouse.streamlit.app/)

Nền tảng **Lambda Medallion Lakehouse** kết hợp **Xử lý Lô (Batch Layer: `DuckDB + Polars` out-of-core cục bộ & `PySpark 3.5+` AQE trên Google Colab)**, **Xử lý Luồng Thời Gian Thực (Speed Layer: `PySpark Structured Streaming` với Watermark & Cửa sổ trượt 5 phút)** và **Hệ sinh thái 6 Mô hình Machine Learning / Dự báo chống rò rỉ dữ liệu (Leakage-Free ML & Quantile Forecasting)** trên toàn bộ **7 tháng dữ liệu thực REES46 Multi-Category Store (`10/2019 – 04/2020`, `411,709,736` dòng thô → `410,325,299` dòng sạch, `$2.01B` GMV)**.

Hệ thống được thiết kế để vừa chạy mượt trên **laptop 8 GB RAM** (nhờ cơ chế tràn đĩa của DuckDB giới hạn `4 GB` và bộ mô phỏng Micro-Batch Zero-Ops không cần cài Kafka/Docker), vừa chia sẻ **cùng hợp đồng dữ liệu ZSTD Parquet** với bộ **4 Notebook PySpark trên Google Colab** để xử lý trọn vẹn quy mô 411.7 triệu dòng và trình diễn trực tiếp trên **FastAPI Microservice (`:8000`) & Streamlit Dashboard 11 trang (`:8501`)**.

---

## Kiến Trúc Lambda Medallion Lakehouse

```mermaid
flowchart LR
    subgraph Sources["1. Nguồn Dữ Liệu (7 Tháng, 411.7M Dòng)"]
        R1["REES46 Open CDP (.csv.gz, 16.46 GB)"]
        R2["Bộ Sinh Mô Phỏng 7 Tháng (CI / Smoke Test)"]
    end

    subgraph Silver["2. Tầng Bronze -> Silver (ZSTD Parquet)"]
        E1["Batch Cục Bộ: DuckDB Out-of-Core (<= 4GB RAM)"]
        E2["Batch Đám Mây: PySpark AQE + pigz + BroadcastJoin"]
        DQ["Cổng Kiểm Định DQ & Khử 640 Bot Toàn Cục"]
    end

    subgraph Speed["3. Speed Layer (Structured Streaming)"]
        ST["PySpark readStream + Watermark 10m + Window 5m"]
        AL["Cảnh Báo Sập Thanh Toán / Flash-Sale (>3σ) / Bot Burst"]
    end

    subgraph Gold["4. Tầng Gold & Feature Store Chống Rò Rỉ"]
        G1["31 Bảng Gold Parquet + 7 DQ JSON (KPI, Cohort, COVID-19, Độ Co Giãn Giá)"]
        G2["Đặc Trưng Cấp User (7d/30d/90d) & Cấp Phiên (<= first_cart_ts)"]
        G3["Panel Chuỗi Thời Gian Ngày × 13 Ngành Hàng (213 Ngày)"]
    end

    subgraph ML["5. Hệ Sinh Thái 6 Mô Hình ML & Phân Tích (100% Toàn Dân)"]
        M1["RFM K-Means 3 Mốc (9.26M Users) & Migration Matrix Toàn Dân"]
        M2["Purchase Propensity & Two-Stage Expected LTV (8.96M Users OOT)"]
        M3["In-Session Cart Abandonment (1.83M Phiên OOT)"]
        M4["Hệ Gợi Ý Lai (PySpark ALS + Item-Item BM25 + SVD)"]
        M5["Cross-Sell Market Basket (5.44M Phiên Mua)"]
        M6["Dự Báo Nhu Cầu & GMV Đa Ngành (LightGBM Quantile P10/P50/P90)"]
    end

    subgraph Serve["6. Serving API, Cloud Deploy & CI/CD"]
        S0["FastAPI Real-Time Decisioning Microservice (:8000/docs)"]
        S1["Streamlit Lakehouse ML Studio (11 Trang + Live API Playground)"]
        S2["Pytest Suite (20/20 Test) + Docker Compose + GitHub Actions CI"]
    end

    Sources --> E1 & E2 --> DQ
    DQ --> ST --> AL
    DQ --> G1 & G2 & G3
    G1 & G2 --> M1 & M2 & M3 & M4 & M5
    G3 --> M6
    AL & G1 & M1 & M2 & M3 & M4 & M5 & M6 --> S0 & S1
    ML & Speed & S0 --> S2
```

---

## Phân Tích Kỹ Thuật: 5 Lỗi Nghiêm Trọng Đã Khắc Phục Từ Báo Cáo Cũ

| # | Lỗi Ở Phiên Bản Cũ | Hậu Quả Thực Tế | Giải Pháp Chuẩn Hóa Trong Dự Án Mới |
| :-: | :--- | :--- | :--- |
| **1** | **Lệch phạm vi dữ liệu & số liệu** | Báo cáo ghi 42.3M dòng / 7 tháng, nhưng code thực tế chỉ `.limit(10_000_000)` (~8 ngày đầu T10/2019). | Xử lý phân vùng đủ **7 tháng thực (`411.7M` dòng)**; mọi KPI trích xuất động từ `gold/dq_summary.parquet` & `gold/daily_kpis.parquet`. |
| **2** | **Cắt ngọn giá toàn cục bằng IQR** | Áp dụng `Q3 + 1.5*IQR = \$803.28` chung toàn sàn, làm méo hàng triệu bản ghi điện tử cao cấp. | **Bỏ cắt ngọn giá toàn cục** (bảo toàn **`35.59 triệu`** sự kiện cao cấp `>\$803`); nội suy `price <= 0` đa tầng kèm cờ `is_price_imputed`. |
| **3** | **Đếm gấp đôi Thứ 3 & lọc nhiễu mù** | Cộng tổng thô trên lát cắt có 2 ngày Thứ 3; xóa mù 11.93% dữ liệu bằng Z-score làm mất khách VIP. | Chuẩn hóa `AVG(daily_events)` theo **số ngày lịch thực tế** cho từng `(thứ, giờ)`; khử `640` bot toàn cục minh bạch bằng `BroadcastAntiJoin`. |
| **4** | **Phân cụm sai đơn vị (Event-Level)** | Chạy K-Means trên dòng sự kiện rồi gắn nhãn nhầm là số lượng người dùng. | Bắt buộc **1 dòng = 1 `user_id` duy nhất** (`9,258,191` khách hàng trên cửa sổ 90 ngày, kiểm chứng bởi `tests/test_segmentation.py`). |
| **5** | **Rò rỉ mục tiêu & thời gian (`R² = 0.982`)** | Dự đoán giá bằng biến chứa chính `price` và chia train/test ngẫu nhiên. | Thiết lập chốt chặn `assert_no_temporal_leakage()` & `assert_no_session_leakage()` nghiêm ngặt cho toàn bộ bài toán ML & Chuỗi thời gian. |

---

## Kết Quả Thực Nghiệm Trên 7 Tháng Dữ Liệu Thực (`411,709,736` Dòng — Google Colab PySpark + LightGBM)

### 1. Quy Mô Tầng Silver & Kiểm Định Chất Lượng Dữ Liệu (`7/7` Tháng Đạt Chuẩn)
- **Tổng dòng thô → Silver sạch**: `411,709,736` → **`410,325,299` dòng** (`408.35M` sự kiện người thật, `1.98M` sự kiện bot gắn cờ `0.5%`).
- **Quy mô kinh doanh người thật**: **`6.70 triệu` đơn mua** | **`\$2.01 tỷ` tổng GMV** | `AOV = \$300` | `CVR = 1.75%` | **`385,082` sản phẩm** (`apple` dẫn đầu doanh thu `\$907.04M`, `samsung` dẫn đầu sản lượng `1.53M` đơn).

### 2. Speed Layer — PySpark Structured Streaming (`5-Min Window` + `10-Min Watermark`)
Phát lại luồng `32,337,488` sự kiện thực (`\$124.39M` GMV, `2,304` cửa sổ 5 phút; đỉnh `41,365` sự kiện/5m & `\$530,011` GMV/5m) qua các giai đoạn biến động lớn nhất:
- **Phát hiện `565` cảnh báo vận hành tự động**:
  - `CRITICAL_CHECKOUT_OUTAGE` (**`452` cửa sổ**): Bắt chính xác **sự cố sập thanh toán có thật ngày `15/11/2019`** (`6,188,952` sự kiện truy cập nhưng **`0` đơn mua** ngay trước thềm Mega-Sale!).
  - `FLASH_SALE_GMV_SURGE` (**`76` cửa sổ**, Z-score `>= 3σ`): Bắt đợt bùng nổ Mega-Sale ngày `16–17/11/2019` (`185,163` đơn, `\$57.77M` GMV/ngày).
  - `BOT_TRAFFIC_BURST` (**`37` cửa sổ**): Phát hiện các đợt bot cào dữ liệu tốc độ cao theo thời gian thực.

### 3. Phân Khúc Khách Hàng RFM K-Means 3 Mốc Thực & Ma Trận Chuyển Dịch 100% Toàn Dân (`9,258,191` Khách Hàng)
- Chọn `k = 4` (`Silhouette = 0.39754`, `Davies-Bouldin = 1.44285`) và chấm điểm **100% toàn dân (0 lấy mẫu)** trên cả 3 mốc chụp 90 ngày thực:
  - **`2019-12`**: `7,856,339` khách hàng (`\$846.90M` GMV) | **`2020-02`**: `9,240,377` khách hàng (`\$936.62M` GMV) | **`2020-04`**: **`9,258,191` khách hàng** (`\$899.24M` GMV; nhóm `1_Champions_VIP` chiếm `11.66%` người dùng tạo ra `99.77%` GMV trên mô hình K-Means toàn dân).
- **Ma trận chuyển dịch phân khúc toàn dân (`segment_migration.parquet`, gồm cả `5_Churned_Inactive`)**:
  - Giai đoạn `2019-12 -> 2020-02` (`7,856,339` users): tỷ lệ giữ chân `1_Champions_VIP` đạt **`55.78%`** (`22.19%` sang `5_Churned_Inactive`).
  - Giai đoạn giãn cách COVID-19 `2020-02 -> 2020-04` (`9,240,377` users): tỷ lệ giữ chân `1_Champions_VIP` giảm còn **`47.64%`** (`28.20%` sang `5_Churned_Inactive`).

### 4. Dự Báo Mua Hàng 30 Ngày Tới, Two-Stage Expected LTV & Bỏ Giỏ Hàng Trong Phiên (100% Toàn Dân OOT `04/2020`)

| Bài Toán & Mô Hình (Kiểm Định Out-of-Time Tháng 04/2020 — 0 Lấy Mẫu) | Quy Mô OOT Test | PR-AUC | ROC-AUC | Brier Score | Điểm Nhấn Kinh Doanh |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Purchase Propensity** — Logistic Regression (Baseline) | **`8,961,807` users (100%)** | `0.1681` | `0.7864` | `0.0307` | Mô hình tuyến tính đối chiếu trên toàn bộ dân số OOT |
| **Purchase Propensity** — PySpark MLlib GBTClassifier | `500,000` users | `0.2058` | `0.8189` | — | Huấn luyện phân tán trên 3 cửa sổ 90 ngày |
| **Purchase Propensity — Calibrated LightGBM** | **`8,961,807` users (100%)** | **`0.1991`** | **`0.8229`** | **`0.0297`** | **Lift Top-10% = `4.93x`** (bắt `49.27%` người mua, `\$94.82M` = `59.37%` GMV) |
| **Two-Stage Expected LTV (`P(mua) × E[GMV \| mua]`)** | **`8,961,807` users (100%)** | — | — | — | Huấn luyện Stage-2 trên `527,126` người mua thật; **Top-10% bắt `\$95.84M` (`60.01%` GMV, `+\$1.02M` so với xếp theo `P(mua)`)** |
| **Cart Abandonment** — Logistic Regression (Baseline) | **`1,825,591` phiên (100%)** | `0.5982` | `0.5325` | `0.2513` | Dự báo ngay tại thời điểm `first_cart_ts` (0 rò rỉ tương lai) |
| **Cart Abandonment — Calibrated LightGBM** | **`1,825,591` phiên (100%)** | **`0.6434`** | **`0.5904`** | **`0.2450`** | Ngưỡng `0.60` đạt `Precision = 65.7%` (`\$26.69M` GMV giỏ rủi ro); ngưỡng `0.70` đạt **`Precision = 88.4%`** (`\$6.32M` GMV) |

### 5. Hệ Gợi Ý Sản Phẩm & Phân Tích Giỏ Hàng Mua Kèm (`Cross-Sell Market Basket`)
- **PySpark MLlib Implicit ALS** (`6,468,096` cặp tương tác log-decay, `593,085` users, `232,491` sản phẩm): `Warm Recall@10 = 0.0817` | `Warm HitRate@10 = 0.1032` (kết hợp bộ định tuyến Cold-Start & Item-Item BM25 cục bộ).
- **Cross-Sell Market Basket** trên **`5,443,071` phiên mua hàng thật**: trích xuất **`500` cặp sản phẩm mua kèm** (cặp số 1 có `2,935` phiên mua chung, `Lift` cực đại `2,861.5x`) và **`100` cặp ngành hàng `cat_l2`**.

### 6. Dự Báo Chuỗi Thời Gian Nhu Cầu & GMV Đa Ngành Hàng (`LightGBM Quantile P10 / P50 / P90`)
Huấn luyện đồng thời trên **`14` chuỗi thời gian** (`ALL_STORE` + `13` ngành hàng `cat_l1` sạch × `213` ngày = `2,982` quan sát), kiểm định OOT trên `30` ngày tháng `04/2020` (`420` điểm dự báo) và phóng chiếu 14 ngày đầu tháng `05/2020`:

| Chỉ Tiêu Dự Báo (14 Chuỗi × 30 Ngày OOT T04/2020) | LightGBM Quantile (P50) WAPE | Seasonal Naive (t-7) WAPE | Mức Giảm Sai Số WAPE | WAPE Toàn Sàn (`ALL_STORE`) |
| :--- | :---: | :---: | :---: | :---: |
| **Số Đơn Mua Hàng Theo Ngày (`purchases`)** | **`20.05%`** | `30.20%` | **`-10.15` điểm %** (giảm `33.6%` lỗi) | **`19.96%`** |
| **Doanh Thu Theo Ngày (`gmv`)** | **`24.84%`** | `28.13%` | **`-3.29` điểm %** | **`25.74%`** |

---

## Hệ Thống Streamlit Dashboard 11 Trang (`app/dashboard.py`) & FastAPI Microservice (`src/ecom_lakehouse/api/serving.py`)

1. **Tổng Quan & Dịch Chuyển COVID-19**: KPI toàn sàn (`\$2.01B` GMV), xu hướng ngày, dịch chuyển 13 ngành hàng COVID-19, Heatmap Giờ × Thứ chuẩn hóa, Ma trận Cohort Retention.
2. **Kiểm Định Dữ Liệu & Khắc Phục Rò Rỉ**: Bảng kiểm toán DQ 7 tháng và phân tích đối chứng 5 lỗi kỹ thuật bản cũ.
3. **Phân Khúc Khách Hàng & Chuyển Dịch**: Biểu đồ Pareto 3 mốc chụp thực (`2019-12`, `2020-02`, `2020-04`), chọn số cụm Silhouette vs. Davies-Bouldin, hồ sơ cụm & Ma trận chuyển dịch 100% toàn dân (`7.86M` & `9.24M` users).
4. **Dự Báo Mua Hàng & Giám Sát Drift**: Đánh giá 100% toàn dân OOT `04/2020` (`8,961,807` users), SHAP Top 12, đường cong hiệu chỉnh xác suất, mô phỏng ROI chuyển đổi trực tiếp giữa `P(mua)` và `Two-Stage Expected LTV` (`+\$1.02M` GMV ở Top-10%) cùng kiểm toán PSI Drift COVID-19 (`Max PSI = 5.993` trên `top_cat_l1_cvr_prior`).
5. **Demo Hệ Thống Gợi Ý Sản Phẩm**: Tab **PySpark ALS 7 Tháng Thực**, kiểm tra khách hàng Warm và mô phỏng giỏ hàng Cold-Start trực tiếp.
6. **Độ Co Giãn Giá & Chiến Lược Thương Hiệu**: Ma trận hiệu suất thương hiệu, phễu chuyển đổi qua 5 phân khúc giá trên `385,082` sản phẩm và danh sách cơ hội Flash Sale.
7. **Dự Báo Bỏ Giỏ Hàng Trong Phiên**: Yếu tố SHAP gây bỏ giỏ và thanh trượt đánh đổi ngưỡng kích hoạt popup voucher giữ chân trên `1,825,591` phiên giỏ hàng OOT thực.
8. **Combo Mua Kèm (`Cross-Sell Market Basket`)**: Top cặp ngành hàng `cat_l2` và công cụ tra cứu *Khách mua A → Gợi ý mua kèm B* từ `5.44M` phiên mua.
9. **Speed Layer Streaming & Cảnh Báo Thời Gian Thực**: Trình tua lại (Micro-Batch Replay) 2,304 cửa sổ 5 phút, biểu đồ luồng kép Traffic/GMV và nhật ký 565 cảnh báo sự cố.
10. **Dự Báo Chuỗi Thời Gian Nhu Cầu & GMV (`P10–P90`)**: Biểu đồ quạt phân vị khoảng tin cậy 80% (`[P10, P90]`), dự báo 14 ngày tới, tính đệm tồn kho an toàn (`P90 − P50`) và bảng xếp hạng WAPE theo ngành hàng.
11. **Production API & Live Inference Playground**: Giao diện thử nghiệm trực tiếp **6 nhóm REST API** (kết nối tự động tới `FastAPI :8000` khi chạy Local/Docker và tự fallback sang `Serverless In-Process ServingEngine` trên Streamlit Community Cloud), kèm độ trễ `ms`, JSON response và lệnh `curl`.

---

## Hướng Dẫn Chạy Nhanh (Cục Bộ, Docker, Cloud & Google Colab)

### 1. Chạy Cục Bộ (FastAPI Serving `:8000` + Streamlit Studio `:8501`)

Nhờ gói `deploy_snapshot/` gọn nhẹ (`8.4 MB` chứa trọn bộ 31 bảng Gold Parquet + 7 báo cáo DQ + 6 Metrics JSON + 4 mô hình `.joblib` huấn luyện từ 411.7M dòng thực), bất kỳ máy nào clone repo về đều chạy được ngay **1-click** mà không cần tải `16.46 GB` dữ liệu thô:

```powershell
# Cài đặt môi trường Python 3.12 bằng uv
uv sync --python 3.12 --extra dev

# Kiểm tra mã nguồn & chạy trọn bộ 20 bài test tự động (gồm chống rò rỉ + FastAPI TestClient + 11 trang Streamlit)
uv run ruff check --target-version py311 src tests app
uv run pytest -v

# Khởi chạy FastAPI Real-Time Decisioning Microservice (Swagger UI tại http://127.0.0.1:8000/docs)
uv run ecom serve-api --host 127.0.0.1 --port 8000

# Khởi chạy Streamlit Lakehouse ML Studio (11 trang tại http://localhost:8501)
uv run streamlit run app/dashboard.py
```

### 2. Chạy Song Song Bằng Docker Compose (`API :8000` + `Dashboard :8501`)

```bash
docker compose up --build -d
# FastAPI Swagger OpenAPI: http://localhost:8000/docs
# Streamlit 11-Page Studio: http://localhost:8501
```

### 3. Deploy 1-Click Lên Streamlit Community Cloud
- **Link Live Public**: [https://bigdata-ecommerce-lakehouse.streamlit.app/](https://bigdata-ecommerce-lakehouse.streamlit.app/) *(nếu mạng nội bộ chặn tên miền `*.streamlit.app`, hãy mở qua 4G/VPN hoặc chạy cục bộ bằng Docker Compose)*
- Repo đã cấu hình sẵn `requirements.txt`, `runtime.txt` (`python-3.12`), `packages.txt` (`libgomp1`), `.streamlit/config.toml` và `deploy_snapshot/` (`8.4 MB`). Chỉ cần chọn repo `dieu-cay-15/Big-data-ecommerce-behavior-lakehouse`, nhánh `main`, Main file path `app/dashboard.py` là toàn bộ 11 trang chạy live trực tuyến ngay lập tức!

### 4. Chạy Quy Mô Đầy Đủ 411.7 Triệu Dòng Trên Google Colab (`notebooks/pyspark/`)

- `00_colab_end_to_end_runner.ipynb`: **Notebook 1-Click Master** chạy trọn luồng từ tải streaming REES46 → Silver ZSTD Parquet → Gold Marts → RFM K-Means → ALS & GBT/LightGBM → Cross-Sell & Cart Abandonment → PySpark Structured Streaming & Quantile Forecasting.
- `01_pyspark_bronze_to_silver.ipynb`: ETL Bronze → Silver (`pigz` + `BroadcastHashJoin`) & cổng DQ.
- `02_pyspark_gold_and_rfm.ipynb`: Spark SQL Gold Marts, RFM K-Means trực giao & Segment Migration.
- `03_pyspark_als_and_gbt.ipynb`: Implicit ALS, Purchase Propensity + Expected LTV, Cross-Sell, Cart Abandonment, Structured Streaming & Quantile Forecasting.

---

## Cấu Trúc Mã Nguồn

```text
ecommerce-behavior-lakehouse/
├── configs/pipeline.yaml               # Cấu hình 7 tháng, giới hạn RAM DuckDB, ngưỡng DQ & cửa sổ thời gian
├── src/ecom_lakehouse/
│   ├── config.py                       # Quản lý cấu hình & đường dẫn Lakehouse
│   ├── ingestion/                      # Tải streaming REES46, sinh dữ liệu mô phỏng & ETL Bronze -> Silver
│   ├── quality/validator.py            # Cổng kiểm định chất lượng dữ liệu tự động
│   ├── analytics/
│   │   ├── gold_marts.py               # Tổng hợp các bảng Gold Analytics Marts cốt lõi
│   │   └── cross_sell.py               # Phân tích giỏ hàng mua kèm (Sản phẩm & cat_l2 Co-occurrence + Lift)
│   ├── streaming/
│   │   └── speed_layer.py              # Speed Layer 5-min Window & bộ phát hiện sự cố sập thanh toán / Flash-Sale / Bot
│   ├── features/                       # Đặc trưng chuẩn thời gian (RFM, Purchase, Recommender, Session Abandonment)
│   ├── models/                         # RFM K-Means, Purchase + Expected LTV, Hybrid RecSys, Cart Abandonment, Quantile Forecasting
│   ├── colab_sync.py                   # Trình sinh & kiểm định tự động 4 notebook PySpark Colab + 1 notebook EDA
│   └── cli.py                          # Giao diện dòng lệnh Typer (`ecom`)
├── deploy_snapshot/                    # Snapshot gọn nhẹ 8.4 MB (31 Gold Parquets + 7 DQ JSONs + 4 .joblib Models từ 411.7M dòng)
├── notebooks/                          # 4 notebook PySpark Colab + 1 notebook Local EDA
├── app/dashboard.py                    # Ứng dụng Streamlit Lakehouse ML Studio (11 trang tiếng Việt)
├── tests/                              # 20 bài kiểm thử pytest (DQ, chống rò rỉ, FastAPI TestClient, 11 trang Streamlit, streaming)
└── pyproject.toml                      # Cấu hình phụ thuộc, ruff & pytest
```
