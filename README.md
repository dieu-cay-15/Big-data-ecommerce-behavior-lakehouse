# Hệ Thống Lakehouse & Machine Learning Phân Tích Hành Vi Thương Mại Điện Tử Đa Danh Mục

Dự án **Hybrid Medallion Lakehouse** (`DuckDB + Polars` chạy cục bộ out-of-core kết hợp `PySpark 3.5` trên Google Colab / Kaggle) và **Hệ thống Machine Learning chống rò rỉ dữ liệu (Leakage-Free ML)** cho bộ dữ liệu **REES46 / Kaggle Multi-Category Store kéo dài 7 tháng (`10/2019 – 04/2020`, ~411 triệu sự kiện tương tác, `16.46 GB` file nén `.csv.gz`)**.

Hệ thống được thiết kế để chạy mượt ngay trên **laptop 8 GB RAM** (nhờ cơ chế xử lý luồng tràn đĩa của DuckDB giới hạn bộ nhớ `4 GB`), đồng thời dùng chung **cùng một hợp đồng dữ liệu ZSTD Parquet (Silver/Gold)** với bộ **notebook PySpark 1-click trên Google Colab** để xử lý trọn vẹn quy mô 411 triệu dòng trên đám mây.

---

## Kiến Trúc Hệ Thống

```mermaid
flowchart LR
    subgraph Sources["1. Nguồn Dữ Liệu (7 Tháng, ~411 Triệu Sự Kiện)"]
        R1["Mirror REES46 Open CDP (.csv.gz, 16.46 GB)"]
        R2["Bộ Sinh Dữ Liệu Mô Phỏng 7 Tháng (CI / Smoke Test)"]
    end

    subgraph Bronze["2. Tầng Bronze (Không Giải Nén CSV)"]
        B1["Phân Vùng Tháng .csv.gz (2019-Oct -> 2020-Apr)"]
    end

    subgraph Silver["3. Tầng Silver (ZSTD Parquet Theo Tháng)"]
        E1["Động Cơ Cục Bộ: DuckDB Out-of-Core (<= 4GB RAM)"]
        E2["Động Cơ Đám Mây: PySpark 3.5 AQE (Colab / Kaggle)"]
        DQ["Cổng Kiểm Định Chất Lượng Dữ Liệu (JSON + Parquet)"]
    end

    subgraph Gold["4. Tầng Gold & Feature Store Chuẩn Thời Gian"]
        G1["Bảng Phân Tích Gold (KPI, Ngày/Giờ Chuẩn Hóa, Cohort, Dịch Chuyển COVID-19)"]
        G2["Ảnh Chụp RFM Cấp Người Dùng (1 Dòng = 1 User Duy Nhất)"]
        G3["Dữ Liệu ML Theo Mốc Cắt (Cutoff T -> Nhãn T+1)"]
        G4["Ma Trận Tương Tác Ngầm Suy Giảm Theo Thời Gian"]
    end

    subgraph ML["5. Bộ 3 Mô Hình ML Cốt Lõi"]
        M1["Phân Khúc Khách Hàng: RFM K-Means + Ma Trận Chuyển Dịch"]
        M2["Dự Báo Mua Hàng: LightGBM + Hiệu Chỉnh Isotonic + SHAP + PSI Drift"]
        M3["Hệ Thống Gợi Ý Lai: Item-Item BM25 + SVD / PySpark ALS + Cold-Start"]
    end

    subgraph Serve["6. Trình Diễn & Kiểm Thử Tự Động"]
        S1["Dashboard Tương Tác Streamlit (5 Trang)"]
        S2["Bộ Kiểm Thử Pytest (11 Test + Chặn Rò Rỉ Thời Gian)"]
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

## Phân Tích Kỹ Thuật: 5 Lỗi Nghiêm Trọng Đã Được Khắc Phục Từ Bản Cũ

Dự án này được xây dựng lại hoàn toàn từ đầu sau khi kiểm toán phiên bản báo cáo môn học ban đầu. Quá trình rà soát mã nguồn và biểu đồ cũ đã chỉ ra **5 lỗi kinh điển trong Khoa học Dữ liệu thực tế** — toàn bộ nay đã được xử lý triệt để và bảo vệ bằng kiểm thử tự động `pytest`:

| # | Lỗi Ở Phiên Bản Cũ | Hậu Quả Thực Tế | Giải Pháp Chuẩn Hóa Trong Dự Án Mới |
| :-: | :--- | :--- | :--- |
| **1** | **Lệch phạm vi dữ liệu & số liệu** | Báo cáo ghi 42.3M dòng / 7 tháng (giá TB `\$48.75`), nhưng code thực tế chỉ `.limit(10_000_000)` (~8 ngày đầu T10/2019). | Xử lý phân vùng đủ **7 tháng (`year_month=YYYY-MM`)**; mọi số liệu KPI và báo cáo được trích xuất tự động từ `gold/dq_summary.parquet`. |
| **2** | **Cắt ngọn giá toàn cục bằng IQR** | Áp dụng `Q3 + 1.5*IQR = \$803.28` chung cho cả cửa hàng đa danh mục, làm méo **789,726 bản ghi** hàng điện tử cao cấp. | **Bỏ hoàn toàn cắt ngọn giá toàn cục**; chỉ sửa lỗi `price <= 0` bằng median cùng `product_id → cat_l2` kèm cờ `is_price_imputed`. |
| **3** | **Đếm gấp đôi Thứ 3 & lọc nhiễu mù** | Lát cắt 01/10–08/10 có **2 ngày Thứ 3**, cộng tổng thô làm Thứ 3 cao gấp đôi; K-Means Z-score xóa 11.93% dữ liệu (dễ mất khách VIP). | Chuẩn hóa `AVG(daily_events)` theo **số ngày lịch thực tế** cho từng `(thứ, giờ)`; gắn cờ bot minh bạch `is_bot_user` dựa trên quy tắc tốc độ truy cập. |
| **4** | **Phân cụm sai đơn vị (Event-Level)** | Chạy K-Means trên **8.8 triệu dòng sự kiện** rồi gắn nhãn nhầm là `total_users` (trong khi số user thật chỉ là 1.04 triệu). | Bắt buộc **1 dòng = 1 `user_id` duy nhất** cho mỗi ảnh chụp RFM 90 ngày (kiểm chứng cứng trong `tests/test_segmentation.py`), bổ sung **Ma trận chuyển dịch phân khúc**. |
| **5** | **Rò rỉ mục tiêu & rò rỉ thời gian (`R² = 0.982`)** | Dự đoán giá sản phẩm bằng feature `price_engagement_ratio` (chứa chính biến `price`!) và chia train/test ngẫu nhiên theo dòng. | Loại bỏ bài toán đoán giá lỗi; xây dựng **Dự báo khả năng mua hàng 30 ngày tới** với mốc cắt thời gian nghiêm ngặt (`max_feature_ts < cutoff_ts <= min_label_ts`, bảo vệ bởi `tests/test_leakage_invariants.py`) và bổ sung trọn vẹn **Hệ thống gợi ý lai**. |

---

## Kết Quả Kiểm Chứng Cục Bộ (Bộ Dữ Liệu Mô Phỏng 7 Tháng)

Đã chạy xác minh đầu-cuối qua `uv run ecom smoke`, `uv run ruff check src tests app` (**0 lỗi**) và `uv run pytest -v` (**11/11 test đạt**):

### 1. Phân Khúc Khách Hàng Cấp Người Dùng (`2019-12 → 2020-02 → 2020-04`)
- **Đơn vị phân tích**: Chuẩn 1 dòng / `user_id` không phải bot (`2,630` người dùng duy nhất tại mốc `2020-04`).
- **Thuật toán**: Biến đổi `log1p` + `RobustScaler` + `MiniBatchKMeans` (`k=4`, Silhouette = `0.3251`, Davies-Bouldin = `1.2878`).
- **Đầu ra**: Tự động đặt tên 4 nhóm kinh doanh (*Champions / VIP Buyers*, *High-Intent Shoppers*, *Active Window Shoppers*, *Casual / One-Time Browsers*) và tính **Ma trận chuyển dịch phân khúc (Migration Matrix)** qua các mốc thời gian.

### 2. Dự Báo Khả Năng Mua Hàng 30 Ngày Tới (Kiểm Thử Ngoài Thời Gian `Tháng 04/2020`)
- **Phân chia theo trục thời gian**: Huấn luyện (`T01 + T02/2020`) → Thẩm định (`T03/2020`, đầu dịch COVID-19) → Kiểm thử Out-of-Time (`T04/2020`, đỉnh giãn cách).
- **Kiểm định chống rò rỉ**: Hàm `assert_no_temporal_leakage()` đạt 100% trên cả 4 cửa sổ thời gian.

| Mô Hình (Kiểm Thử OOT Tháng 04/2020) | PR-AUC | ROC-AUC | Brier Score | Lift Top 10% | % Người Mua Bắt Được (Top 10%) | % GMV Bắt Được (Top 10%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Mô hình nền) | `0.7684` | `0.8936` | `0.1244` | `3.17x` | `31.7%` | `46.4%` |
| LightGBM (Gốc) | `0.7911` | `0.9001` | `0.1114` | `3.34x` | `33.4%` | `53.1%` |
| **LightGBM + Hiệu Chỉnh Isotonic** | **`0.7711`** | **`0.8985`** | **`0.1038`** | **`3.36x`** | **`33.6%`** | **`52.6%`** |

### 3. Hệ Thống Gợi Ý Sản Phẩm Lai (Đánh Giá Trên Đơn Mua Thật `Tháng 04/2020`)

| Chiến Lược Gợi Ý (Warm Users, Top-10) | Recall@10 | NDCG@10 | MAP@10 | HitRate@10 | Độ Phủ Danh Mục (Coverage@10) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Phổ Biến Toàn Sàn (Baseline 1) | `0.0635` | `0.0448` | `0.0249` | `0.1689` | `2.0%` |
| Phổ Biến Theo Danh Mục (Baseline 2) | `0.0899` | `0.0553` | `0.0302` | `0.1971` | `14.0%` |
| Implicit TruncatedSVD (Nhân Tố Ẩn) | `0.3812` | `0.2921` | `0.1966` | `0.6555` | `80.2%` |
| Item-Item BM25 Cosine Co-occurrence | `0.5865` | `0.4084` | `0.2833` | `0.8056` | `100.0%` |
| **Hệ Thống Lai (Item-Item BM25 + SVD + Cold-Start Router)** | **`0.5362`** | **`0.3817`** | **`0.2633`** | **`0.7641`** | **`99.8%`** |

*(Các chỉ số quy mô đầy đủ 411 triệu dòng của PySpark MLlib Implicit ALS & GBT được sinh trực tiếp khi chạy bộ Notebook Colab bên dưới.)*

---

## Hướng Dẫn Chạy Nhanh (Cục Bộ + Google Colab)

### Cách 1 — Chạy Cục Bộ Trên Laptop 8 GB RAM (Windows / Linux / macOS)

```powershell
# 1. Cài đặt môi trường Python 3.12 bằng uv
uv sync --python 3.12 --extra dev

# 2. Chạy kiểm tra chất lượng mã nguồn & bộ 11 test tự động (gồm test chống rò rỉ)
uv run ruff check src tests app
uv run pytest -v

# 3. Chạy trọn luồng smoke test 7 tháng (Bronze -> Silver -> Gold -> 3 Mô Hình ML)
uv run ecom smoke

# 4. Mở Dashboard tương tác Streamlit (5 trang)
uv run streamlit run app/dashboard.py
```

Hoặc dùng nhanh script PowerShell dựng sẵn: `.\run.ps1 setup`, `.\run.ps1 smoke`, `.\run.ps1 test`, `.\run.ps1 dashboard`.

Để tải và xử lý trực tiếp các file dữ liệu thật từ mirror REES46 (lưu ngoài Git tại `DATA_ROOT=D:/ecommerce_lakehouse_data`):

```powershell
uv run ecom download --months 2019-10          # Tải riêng 1 tháng (1.62 GB .csv.gz)
uv run ecom download --months all              # Tải đủ 7 tháng (16.46 GB .csv.gz)
uv run ecom build-silver --months all          # ETL DuckDB Out-of-Core -> ZSTD Parquet + DQ
uv run ecom build-gold                         # Tổng hợp 8 bảng Gold Analytics Marts
uv run ecom train-all --rebuild-features       # Huấn luyện trọn bộ 3 hệ thống ML
```

### Cách 2 — Chạy Quy Mô Đầy Đủ 411 Triệu Dòng Trên Google Colab (PySpark 3.5)

Bộ 4 notebook PySpark trong `notebooks/pyspark/` đã được kiểm định cú pháp tự động và hỗ trợ 3 chế độ (`SAMPLE_DRIVE`, `SINGLE_MONTH`, `FULL_7M_STREAMING`):
- `notebooks/pyspark/00_colab_end_to_end_runner.ipynb` — **Notebook Chạy Tổng Hợp 1-Click** (tự tải streaming từng tháng `.csv.gz` từ REES46 với băng thông 100–300 MB/s, xóa file thô tạm sau khi chuyển sang ZSTD Parquet, lưu bảng Gold & kết quả ML về Google Drive).
- `notebooks/pyspark/01_pyspark_bronze_to_silver.ipynb` — ETL PySpark Bronze → Silver & Kiểm định chất lượng dữ liệu.
- `notebooks/pyspark/02_pyspark_gold_and_rfm.ipynb` — Spark SQL Gold Marts & Phân khúc người dùng PySpark MLlib K-Means.
- `notebooks/pyspark/03_pyspark_als_and_gbt.ipynb` — Hệ thống gợi ý PySpark MLlib Implicit ALS & Dự báo mua hàng Temporal GBT.

Sau khi chạy xong trên Colab, chỉ cần đồng bộ thư mục `MyDrive/ecommerce_lakehouse_colab/gold/` và `artifacts/` về `DATA_ROOT` cục bộ để trình diễn toàn bộ số liệu thực 411 triệu dòng ngay trên **Streamlit Dashboard**.

---

## Cấu Trúc Thư Mục Dự Án

```text
ecommerce-behavior-lakehouse/
├── configs/pipeline.yaml               # Danh mục 7 tháng, giới hạn RAM DuckDB, quy tắc bot, mốc thời gian
├── src/ecom_lakehouse/
│   ├── config.py                       # Cấu hình Pydantic & khởi tạo kết nối DuckDB giới hạn bộ nhớ
│   ├── ingestion/
│   │   ├── download.py                 # Bộ tải streaming hỗ trợ resume từ REES46 + bộ sinh dữ liệu mô phỏng 7 tháng
│   │   └── bronze_to_silver.py         # ETL out-of-core DuckDB Bronze -> Silver ZSTD Parquet theo tháng
│   ├── quality/validator.py            # Cổng kiểm định dữ liệu tự động từng tháng -> JSON & Parquet
│   ├── analytics/gold_marts.py         # 8 bảng Gold (KPI ngày, giờ/thứ chuẩn hóa, Cohort, dịch chuyển COVID-19)
│   ├── features/                       # Bộ tạo đặc trưng chuẩn thời gian (RFM, Purchase Propensity, Recommender)
│   ├── models/                         # Phân khúc RFM, Dự báo mua hàng, Gợi ý sản phẩm lai, Hàm đánh giá & PSI
│   ├── colab_sync.py                   # Trình sinh & kiểm định 5 notebook + đóng gói bundle đẩy lên Colab
│   └── cli.py                          # Giao diện dòng lệnh Typer (`ecom`)
├── notebooks/
│   ├── pyspark/                        # 4 notebook PySpark chuẩn cho Google Colab / Kaggle
│   └── local_eda/                      # Notebook phân tích EDA cục bộ trên bảng Gold Parquet
├── app/dashboard.py                    # Ứng dụng Dashboard Portfolio Streamlit 5 trang
├── tests/                              # 11 bài kiểm thử tự động pytest (DQ, chống rò rỉ, mô hình, notebook)
├── pyproject.toml                      # Khai báo gói phụ thuộc và cấu hình ruff/pytest
└── run.ps1                             # Script PowerShell chạy nhanh trên Windows
```
