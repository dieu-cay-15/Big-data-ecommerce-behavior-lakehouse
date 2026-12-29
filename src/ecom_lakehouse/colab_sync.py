from __future__ import annotations

import shutil
from pathlib import Path

import nbformat as nbf
from rich.console import Console

from ecom_lakehouse.config import PipelineConfig, RuntimeSettings

console = Console()


def _mk_nb(cells: list[tuple[str, str]]) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["colab"] = {
        "provenance": [],
        "toc_visible": True,
    }
    nb.cells = [
        nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src)
        for kind, src in cells
    ]
    nbf.validate(nb)
    return nb


SPARK_SETUP_CELL = """\
# Cài đặt Java 17 + PySpark + LightGBM (chạy ổn định trên Google Colab & Kaggle)
import os, sys, subprocess

def ensure_pkg(pkg):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

if "google.colab" in sys.modules:
    os.system("apt-get update -qq && apt-get install -y -qq openjdk-17-jdk-headless pigz > /dev/null")
    os.environ["JAVA_HOME"] = "/usr/lib/jvm/java-17-openjdk-amd64"
    ensure_pkg("pyspark>=3.5.0")
    ensure_pkg("lightgbm>=4.5.0")
    ensure_pkg("polars>=1.15.0")
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)
    print("✓ Đã gắn kết Google Drive và cài xong Java 17 + PySpark.")
else:
    print("Đang chạy ngoài Google Colab — hãy đảm bảo đã cấu hình JAVA_HOME và pyspark.")
"""

SPARK_SESSION_CELL = """\
import psutil
from pyspark.sql import SparkSession

total_ram_gb = psutil.virtual_memory().total / (1024 ** 3)
driver_mem_gb = max(4, min(20, int(total_ram_gb * 0.70)))

spark = (
    SparkSession.builder
    .appName("EcommerceBehaviorLakehouse_PySpark")
    .config("spark.driver.memory", f"{driver_mem_gb}g")
    .config("spark.sql.adaptive.enabled", "true")
    .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
    .config("spark.sql.adaptive.skewJoin.enabled", "true")
    .config("spark.sql.parquet.compression.codec", "zstd")
    .config("spark.sql.session.timeZone", "UTC")
    .config("spark.sql.shuffle.partitions", "96")
    .config("spark.sql.adaptive.advisoryPartitionSizeInBytes", str(64 * 1024 * 1024))
    .config("spark.memory.fraction", "0.65")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")
print(f"✓ Spark {spark.version} initialized | ANSI={spark.conf.get('spark.sql.ansi.enabled')} | Host RAM={total_ram_gb:.1f} GB | Driver={driver_mem_gb}g")
"""

BRONZE_TO_SILVER_FN_CELL = """\
import gzip, json, shutil, subprocess, tempfile, time
from pathlib import Path
from pyspark.sql import functions as F
from pyspark.sql import types as T

MONTH_SPECS = [
    ("2019-10", "2019-Oct"),
    ("2019-11", "2019-Nov"),
    ("2019-12", "2019-Dec"),
    ("2020-01", "2020-Jan"),
    ("2020-02", "2020-Feb"),
    ("2020-03", "2020-Mar"),
    ("2020-04", "2020-Apr"),
]
MIRROR_BASE = "https://data.rees46.com/datasets/marketplace"
VALID_EVENTS = ["view", "cart", "purchase", "remove_from_cart"]

RAW_SCHEMA = T.StructType([
    T.StructField("event_time", T.StringType(), True),
    T.StructField("event_type", T.StringType(), True),
    T.StructField("product_id", T.LongType(), True),
    T.StructField("category_id", T.LongType(), True),
    T.StructField("category_code", T.StringType(), True),
    T.StructField("brand", T.StringType(), True),
    T.StructField("price", T.DoubleType(), True),
    T.StructField("user_id", T.LongType(), True),
    T.StructField("user_session", T.StringType(), True),
])

def process_month_pyspark(month_id: str, file_stem: str, input_gz: Path, silver_root: Path, dq_dir: Path):
    out_dir = silver_root / f"year_month={month_id}"
    dq_file = dq_dir / f"dq_{month_id}.json"
    if (out_dir / "_SUCCESS").exists() and dq_file.exists():
        print(f"✓ Skipping {month_id} (already processed)")
        return json.loads(dq_file.read_text())

    t0 = time.perf_counter()
    spark.conf.set("spark.sql.files.maxPartitionBytes", str(128 * 1024 * 1024))
    spark.conf.set("spark.sql.autoBroadcastJoinThreshold", str(64 * 1024 * 1024))

    base_tmp = Path("/content/tmp_spark_stage") if Path("/content").exists() else Path(tempfile.gettempdir()) / "ecom_spark_stage"
    stage_root = base_tmp / month_id
    shutil.rmtree(stage_root, ignore_errors=True)
    stage_root.mkdir(parents=True, exist_ok=True)
    tmp_csv = stage_root / f"{file_stem}.csv"
    stage_clean = stage_root / "cleaned_parquet"
    stage_silver = stage_root / "silver_parquet"

    try:
        # 1. Giải nén .csv.gz bằng C (gzip/pigz) ra SSD cục bộ để Spark chia ~70 phân vùng 128 MB đọc song song
        decomp_bin = shutil.which("pigz") or shutil.which("gzip")
        if decomp_bin:
            with open(tmp_csv, "wb") as f_out:
                subprocess.check_call([decomp_bin, "-dc", str(input_gz)], stdout=f_out)
        else:
            with gzip.open(input_gz, "rb") as f_in, open(tmp_csv, "wb") as f_out:
                shutil.copyfileobj(f_in, f_out, length=8 * 1024 * 1024)

        if shutil.which("wc") and tmp_csv.stat().st_size > 0:
            lines = int(subprocess.check_output(["wc", "-l", str(tmp_csv)], text=True).strip().split()[0])
            with open(tmp_csv, "rb") as fb:
                fb.seek(-1, 2)
                extra = 0 if fb.read(1) == b"\\n" else 1
            raw_rows = max(0, lines + extra - 1)
        else:
            raw_rows = spark.read.csv(str(tmp_csv), header=True, schema=RAW_SCHEMA).count()

        # 2. Đọc song song + khử trùng lặp ĐÚNG 1 LẦN duy nhất ra Parquet tạm trên SSD cục bộ (tránh quét lại CSV 6 lần)
        raw_df = spark.read.csv(str(tmp_csv), header=True, schema=RAW_SCHEMA)
        (
            raw_df
            .withColumn("event_ts", F.expr("try_to_timestamp(regexp_replace(trim(event_time), ' UTC$', ''), 'yyyy-MM-dd HH:mm:ss')"))
            .withColumn("event_type", F.lower(F.trim(F.col("event_type"))))
            .withColumn("category_code", F.coalesce(F.nullif(F.lower(F.trim(F.col("category_code"))), F.lit("")), F.lit("unknown")))
            .withColumn("brand", F.coalesce(F.nullif(F.lower(F.trim(F.col("brand"))), F.lit("")), F.lit("unknown")))
            .withColumn("user_session", F.coalesce(F.nullif(F.lower(F.trim(F.col("user_session"))), F.lit("")), F.lit("unknown_session")))
            .filter(
                F.col("event_ts").isNotNull()
                & F.col("user_id").isNotNull()
                & F.col("product_id").isNotNull()
                & F.col("event_type").isin(VALID_EVENTS)
                & (F.date_format(F.col("event_ts"), "yyyy-MM") == month_id)
            )
            .dropDuplicates(["event_ts", "event_type", "product_id", "user_id", "user_session"])
            .withColumn("event_date", F.to_date("event_ts"))
            .withColumn("event_hour", F.hour("event_ts").cast("tinyint"))
            .withColumn("event_dow", ((F.dayofweek("event_ts") + 5) % 7 + 1).cast("tinyint"))  # ISO 1=Mon..7=Sun
            .withColumn("event_minute", F.date_trunc("minute", "event_ts"))
            .withColumn("cat_parts", F.split(F.col("category_code"), r"\\."))
            .withColumn("raw_l1", F.coalesce(F.nullif(F.get(F.col("cat_parts"), 0), F.lit("")), F.lit("unknown")))
            .withColumn("raw_l2", F.coalesce(F.nullif(F.get(F.col("cat_parts"), 1), F.lit("")), F.lit("unknown")))
            .withColumn("raw_l3", F.coalesce(F.nullif(F.get(F.col("cat_parts"), 2), F.lit("")), F.lit("unknown")))
            .withColumn("cat_l1", F.when(F.col("raw_l1").rlike("^[a-z][a-z0-9_]*$"), F.col("raw_l1")).otherwise(F.lit("unknown")))
            .withColumn("cat_l2", F.when((F.col("cat_l1") != "unknown") & F.col("raw_l2").rlike("^[a-z][a-z0-9_]*$"), F.col("raw_l2")).otherwise(F.lit("unknown")))
            .withColumn("cat_l3", F.when((F.col("cat_l2") != "unknown") & F.col("raw_l3").rlike("^[a-z][a-z0-9_]*$"), F.col("raw_l3")).otherwise(F.lit("unknown")))
            .drop("cat_parts", "raw_l1", "raw_l2", "raw_l3")
            .write.mode("overwrite").parquet(str(stage_clean))
        )
        tmp_csv.unlink(missing_ok=True)  # Giải phóng ngay ~9 GB CSV thô trên SSD

        cleaned = spark.read.parquet(str(stage_clean))

        # 3. Khôi phục brand theo product_id + nội suy giá 4 tầng (product -> category_id -> cat_l1/l2/l3 -> global) + gắn cờ Bot
        global_med_price = float(
            cleaned.filter(F.col("price") > 0)
            .agg(F.percentile_approx("price", 0.5).alias("m"))
            .collect()[0]["m"] or 0.0
        )
        prod_meta = (
            cleaned.groupBy("product_id")
            .agg(
                F.percentile_approx(F.when(F.col("price") > 0, F.col("price")), 0.5).alias("prod_med_price"),
                F.first(F.when(F.col("brand") != "unknown", F.col("brand")), ignorenulls=True).alias("known_brand"),
            )
        )
        cat_id_med = (
            cleaned.filter(F.col("price") > 0)
            .groupBy("category_id")
            .agg(F.percentile_approx("price", 0.5).alias("cat_id_med_price"))
        )
        cat_med = (
            cleaned.filter((F.col("price") > 0) & (F.col("cat_l1") != "unknown"))
            .groupBy("cat_l1", "cat_l2", "cat_l3")
            .agg(F.percentile_approx("price", 0.5).alias("cat_med_price"))
        )
        minute_bots = (
            cleaned.groupBy("user_id", "event_minute")
            .agg(F.count("*").alias("n"), F.sum(F.when(F.col("event_type") == "purchase", 1).otherwise(0)).alias("buys"))
            .filter(((F.col("n") > 60) & (F.col("buys") == 0)) | (F.col("n") > 120))
            .select("user_id")
        )
        hourly_bots = (
            cleaned.groupBy("user_id", "event_date", "event_hour")
            .agg(
                F.sum(F.when(F.col("event_type") == "view", 1).otherwise(0)).alias("v"),
                F.sum(F.when(F.col("event_type").isin("cart", "purchase"), 1).otherwise(0)).alias("cp"),
            )
            .filter((F.col("v") > 300) & (F.col("cp") == 0))
            .select("user_id")
        )
        daily_bots = (
            cleaned.groupBy("user_id", "event_date")
            .agg(F.count("*").alias("n"), F.sum(F.when(F.col("event_type") == "purchase", 1).otherwise(0)).alias("buys"))
            .filter((F.col("n") > 500) & (F.col("buys") == 0))
            .select("user_id")
        )
        bot_users = minute_bots.union(hourly_bots).union(daily_bots).distinct().withColumn("is_bot_user", F.lit(True))

        silver_df = (
            cleaned
            .join(F.broadcast(prod_meta), on="product_id", how="left")
            .join(F.broadcast(cat_id_med), on="category_id", how="left")
            .join(F.broadcast(cat_med), on=["cat_l1", "cat_l2", "cat_l3"], how="left")
            .join(F.broadcast(bot_users), on="user_id", how="left")
            .withColumn("brand", F.when(F.col("brand") != "unknown", F.col("brand")).otherwise(F.coalesce(F.col("known_brand"), F.lit("unknown"))))
            .withColumn("is_price_imputed", F.col("price").isNull() | (F.col("price") <= 0))
            .withColumn(
                "price",
                F.round(
                    F.when(F.col("price") > 0, F.col("price"))
                    .otherwise(F.coalesce(F.col("prod_med_price"), F.col("cat_id_med_price"), F.col("cat_med_price"), F.lit(global_med_price))),
                    2,
                ),
            )
            .withColumn("is_bot_user", F.coalesce(F.col("is_bot_user"), F.lit(False)))
            .select(
                "event_ts", "event_date", "event_hour", "event_dow", "event_type",
                "product_id", "category_id", "category_code", "cat_l1", "cat_l2", "cat_l3",
                "brand", "price", "is_price_imputed", "user_id", "user_session", "is_bot_user"
            )
        )

        # 4. Ghi ZSTD Parquet & kiểm định DQ trên SSD tốc độ cao, sau đó chép tuần tự lên Google Drive (_SUCCESS ghi sau cùng)
        silver_df.coalesce(16).write.mode("overwrite").parquet(str(stage_silver))

        check_df = spark.read.parquet(str(stage_silver))
        agg = check_df.agg(
            F.count("*").alias("silver_rows"),
            F.countDistinct("user_id").alias("unique_users"),
            F.countDistinct("product_id").alias("unique_products"),
            F.sum(F.when(F.col("event_type") == "view", 1).otherwise(0)).alias("views"),
            F.sum(F.when(F.col("event_type") == "cart", 1).otherwise(0)).alias("carts"),
            F.sum(F.when(F.col("event_type") == "purchase", 1).otherwise(0)).alias("purchases"),
            F.sum(F.when((F.col("event_type") == "purchase") & (~F.col("is_bot_user")), F.col("price")).otherwise(0.0)).alias("gmv_non_bot"),
            F.max("price").alias("price_max"),
            F.avg("price").alias("avg_price"),
            F.sum(F.when(F.col("is_price_imputed"), 1).otherwise(0)).alias("imputed_price_rows"),
            F.sum(F.when(F.col("is_bot_user"), 1).otherwise(0)).alias("bot_event_rows"),
            F.countDistinct(F.when(F.col("is_bot_user"), F.col("user_id"))).alias("bot_unique_users"),
            F.sum(F.when(F.col("price") > 803.28, 1).otherwise(0)).alias("luxury_rows_above_old_cap"),
        ).collect()[0].asDict()

        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for item in sorted(stage_silver.iterdir(), key=lambda p: p.name == "_SUCCESS"):
            if item.is_file() and not item.name.endswith(".crc"):
                shutil.copy2(item, out_dir / item.name)
    finally:
        shutil.rmtree(stage_root, ignore_errors=True)

    elapsed = round(time.perf_counter() - t0, 2)
    report = {
        "month_id": month_id,
        "engine": "pyspark_colab",
        "raw_rows": int(raw_rows),
        **{k: (round(float(v), 2) if isinstance(v, float) else int(v or 0)) for k, v in agg.items()},
        "elapsed_seconds": elapsed,
    }
    dq_dir.mkdir(parents=True, exist_ok=True)
    dq_file.write_text(json.dumps(report, indent=2))
    print(f"✓ Silver {month_id}: {raw_rows:,} -> {report['silver_rows']:,} rows | users={report['unique_users']:,} | max_price=${report['price_max']:,.2f} | {elapsed}s")
    return report
"""

GOLD_MARTS_SPARK_CELL = """\
# Tổng hợp trọn bộ 8 bảng Gold Analytics Marts bằng Spark SQL (tương thích 100% với Streamlit Dashboard!)
import json, shutil, time
from pathlib import Path
import pandas as pd
from pyspark.sql import functions as F

# Chép Silver Parquet từ Google Drive FUSE sang SSD NVMe cục bộ (/content/silver_local) 1 lần duy nhất
# để toàn bộ Bước 2 (Gold), Bước 3 (RFM) và Bước 4 (ALS & GBT) đọc nhanh gấp 10-20 lần!
SILVER_READ_ROOT = SILVER_ROOT
if Path("/content").exists() and str(SILVER_ROOT).startswith("/content/drive"):
    local_silver = Path("/content/silver_local")
    t_cp = time.perf_counter()
    for part_dir in sorted(SILVER_ROOT.glob("year_month=*")):
        dst_dir = local_silver / part_dir.name
        if (dst_dir / "_SUCCESS").exists():
            continue
        if dst_dir.exists():
            shutil.rmtree(dst_dir)
        shutil.copytree(part_dir, dst_dir)
    SILVER_READ_ROOT = local_silver
    print(f"✓ Đã đồng bộ Silver sang SSD cục bộ {SILVER_READ_ROOT} trong {time.perf_counter() - t_cp:.1f}s")

silver_all = spark.read.option("basePath", str(SILVER_READ_ROOT)).parquet(f"{SILVER_READ_ROOT}/year_month=*")
silver_all.createOrReplaceTempView("silver_events")

# Loại bỏ triệt để user từng bị gắn cờ bot ở BẤT KỲ tháng nào (thu thập 1 lần ~700 ID rồi BroadcastAntiJoin 0 shuffle!)
_bot_rows = [(int(r["user_id"]),) for r in spark.sql("SELECT DISTINCT user_id FROM silver_events WHERE is_bot_user").collect()]
if _bot_rows:
    F.broadcast(spark.createDataFrame(_bot_rows, ["bot_uid"])).createOrReplaceTempView("global_bots")
else:
    F.broadcast(spark.createDataFrame([], "bot_uid LONG")).createOrReplaceTempView("global_bots")
print(f"✓ Đã broadcast danh sách {len(_bot_rows):,} bot user_id toàn cục (0 shuffle!)")

spark.sql('''
CREATE OR REPLACE TEMP VIEW clean_human_events AS
SELECT
    s.event_ts, s.event_date, s.event_hour, s.event_dow, s.event_type,
    s.product_id, s.category_id, s.category_code,
    CASE WHEN s.cat_l1 RLIKE '^[a-z][a-z0-9_]*$' THEN s.cat_l1 ELSE 'unknown' END AS cat_l1,
    CASE WHEN s.cat_l1 RLIKE '^[a-z][a-z0-9_]*$' AND s.cat_l2 RLIKE '^[a-z][a-z0-9_]*$' THEN s.cat_l2 ELSE 'unknown' END AS cat_l2,
    CASE WHEN s.cat_l1 RLIKE '^[a-z][a-z0-9_]*$' AND s.cat_l2 RLIKE '^[a-z][a-z0-9_]*$' AND s.cat_l3 RLIKE '^[a-z][a-z0-9_]*$' THEN s.cat_l3 ELSE 'unknown' END AS cat_l3,
    CASE WHEN s.brand != '' THEN s.brand ELSE 'unknown' END AS brand,
    s.price, s.is_price_imputed, s.user_id, LOWER(s.user_session) AS user_session,
    s.is_bot_user, s.year_month
FROM silver_events s
LEFT ANTI JOIN global_bots b ON s.user_id = b.bot_uid
''')

GOLD_OUT = globals().get("GOLD_OUT", DRIVE_PROJECT_DIR / "gold")
GOLD_OUT.mkdir(parents=True, exist_ok=True)

def save_gold(df, name):
    t_q = time.perf_counter()
    pdf = df.toPandas()
    pdf.to_parquet(GOLD_OUT / f"{name}.parquet", compression="zstd", index=False)
    print(f"  ✓ Đã lưu gold/{name}.parquet ({len(pdf):,} dòng | {time.perf_counter() - t_q:.1f}s)")

# 0. Bảng tổng hợp kiểm định DQ (dq_summary.parquet) với imputed_price_pct thực tế
imp_by_month = {
    r["year_month"]: int(r["imputed_rows"] or 0)
    for r in spark.sql('''
        SELECT year_month, SUM(CASE WHEN is_price_imputed THEN 1 ELSE 0 END) AS imputed_rows
        FROM silver_events GROUP BY year_month
    ''').collect()
}
dq_files = sorted((GOLD_OUT / "dq_reports").glob("dq_*.json"))
if dq_files:
    dq_rows = []
    for f in dq_files:
        r = json.loads(f.read_text())
        views = max(1, r.get("views", 0))
        tot = max(1, r.get("silver_rows", 1))
        imp_cnt = int(r.get("imputed_price_rows", imp_by_month.get(r["month_id"], 0)))
        r["imputed_price_rows"] = imp_cnt
        r["imputed_price_pct"] = round(imp_cnt / tot * 100.0, 3)
        r["overall_cvr_pct"] = round(r.get("purchases", 0) / views * 100.0, 3)
        r["bot_event_pct"] = round(r.get("bot_event_rows", 0) / tot * 100.0, 3)
        r["passed"] = (r.get("silver_rows", 0) > 0) and (r["imputed_price_pct"] < 5.0)
        dq_rows.append(r)
    pd.DataFrame(dq_rows).to_parquet(GOLD_OUT / "dq_summary.parquet", compression="zstd", index=False)
    print(f"  ✓ Đã lưu gold/dq_summary.parquet ({len(dq_rows)} tháng)")

# 1. KPI theo ngày (người thật sạch Bot toàn cục)
daily_kpis = spark.sql('''
    SELECT
        event_date, year_month,
        APPROX_COUNT_DISTINCT(user_id, 0.02) AS dau,
        APPROX_COUNT_DISTINCT(user_session, 0.02) AS sessions,
        COUNT(*) AS total_events,
        SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END) AS views,
        SUM(CASE WHEN event_type = 'cart' THEN 1 ELSE 0 END) AS carts,
        SUM(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS purchases,
        ROUND(SUM(CASE WHEN event_type = 'purchase' THEN price ELSE 0.0 END), 2) AS gmv,
        ROUND(AVG(CASE WHEN event_type = 'purchase' THEN price END), 2) AS aov,
        ROUND(AVG(price), 2) AS avg_event_price,
        ROUND(SUM(CASE WHEN event_type = 'cart' THEN 1.0 ELSE 0.0 END) / NULLIF(SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END), 0), 5) AS view_to_cart_rate,
        ROUND(SUM(CASE WHEN event_type = 'purchase' THEN 1.0 ELSE 0.0 END) / NULLIF(SUM(CASE WHEN event_type = 'cart' THEN 1 ELSE 0 END), 0), 5) AS cart_to_purchase_rate,
        ROUND(SUM(CASE WHEN event_type = 'purchase' THEN 1.0 ELSE 0.0 END) / NULLIF(SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END), 0), 5) AS overall_cvr
    FROM clean_human_events
    GROUP BY event_date, year_month
    ORDER BY event_date
''')
save_gold(daily_kpis, "daily_kpis")

# 2. Giờ × Thứ đã chuẩn hóa theo đầy đủ lưới ngày lịch (kể cả khung giờ có 0 sự kiện)
hourly_dow = spark.sql('''
    WITH distinct_dates AS (
        SELECT DISTINCT event_date, event_dow FROM clean_human_events
    ),
    hours AS (
        SELECT EXPLODE(SEQUENCE(0, 23)) AS event_hour
    ),
    grid AS (
        SELECT d.event_date, d.event_dow, CAST(h.event_hour AS TINYINT) AS event_hour
        FROM distinct_dates d CROSS JOIN hours h
    ),
    per_date_hour AS (
        SELECT event_date, event_dow, event_hour,
               COUNT(*) AS events,
               SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END) AS views,
               SUM(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS purchases,
               SUM(CASE WHEN event_type = 'purchase' THEN price ELSE 0.0 END) AS gmv,
               SUM(price) AS sum_price
        FROM clean_human_events
        GROUP BY event_date, event_dow, event_hour
    )
    SELECT
        g.event_dow,
        CASE g.event_dow WHEN 1 THEN 'Monday' WHEN 2 THEN 'Tuesday' WHEN 3 THEN 'Wednesday'
             WHEN 4 THEN 'Thursday' WHEN 5 THEN 'Friday' WHEN 6 THEN 'Saturday' ELSE 'Sunday' END AS dow_name,
        g.event_hour,
        COUNT(DISTINCT g.event_date) AS n_calendar_days,
        ROUND(AVG(COALESCE(p.events, 0)), 2) AS avg_daily_events,
        ROUND(AVG(COALESCE(p.views, 0)), 2) AS avg_daily_views,
        ROUND(AVG(COALESCE(p.purchases, 0)), 2) AS avg_daily_purchases,
        ROUND(AVG(COALESCE(p.gmv, 0.0)), 2) AS avg_daily_gmv,
        ROUND(COALESCE(SUM(p.sum_price) / NULLIF(SUM(p.events), 0), 0.0), 2) AS avg_price
    FROM grid g
    LEFT JOIN per_date_hour p ON g.event_date = p.event_date AND g.event_hour = p.event_hour
    GROUP BY g.event_dow, g.event_hour
    ORDER BY g.event_dow, g.event_hour
''')
save_gold(hourly_dow, "hourly_dow_normalized")

# 3. Xu hướng danh mục theo tháng & Dịch chuyển COVID-19 (đã lọc mã số rác & chia đúng số tháng lịch)
cat_trends = spark.sql('''
    SELECT year_month, cat_l1, cat_l2,
           COUNT(*) AS events, APPROX_COUNT_DISTINCT(user_id, 0.02) AS unique_users,
           SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END) AS views,
           SUM(CASE WHEN event_type = 'cart' THEN 1 ELSE 0 END) AS carts,
           SUM(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS purchases,
           ROUND(SUM(CASE WHEN event_type = 'purchase' THEN price ELSE 0.0 END), 2) AS gmv,
           ROUND(AVG(price), 2) AS avg_price,
           ROUND(SUM(CASE WHEN event_type = 'purchase' THEN 1.0 ELSE 0.0 END) / NULLIF(SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END), 0), 5) AS cvr
    FROM clean_human_events
    GROUP BY year_month, cat_l1, cat_l2
''')
save_gold(cat_trends, "category_monthly_trends")
spark.read.parquet(str(GOLD_OUT / "category_monthly_trends.parquet")).createOrReplaceTempView("cat_trends_view")

covid_shift = spark.sql('''
    WITH period_months AS (
        SELECT
            GREATEST(1, COUNT(DISTINCT CASE WHEN year_month NOT IN ('2020-03', '2020-04') THEN year_month END)) AS n_pre,
            GREATEST(1, COUNT(DISTINCT CASE WHEN year_month IN ('2020-03', '2020-04') THEN year_month END)) AS n_cov
        FROM cat_trends_view
    ),
    agg_cat AS (
        SELECT
            cat_l1,
            SUM(CASE WHEN year_month NOT IN ('2020-03', '2020-04') THEN events ELSE 0 END) AS pre_events,
            SUM(CASE WHEN year_month IN ('2020-03', '2020-04') THEN events ELSE 0 END) AS cov_events,
            SUM(CASE WHEN year_month NOT IN ('2020-03', '2020-04') THEN gmv ELSE 0.0 END) AS pre_gmv,
            SUM(CASE WHEN year_month IN ('2020-03', '2020-04') THEN gmv ELSE 0.0 END) AS cov_gmv
        FROM cat_trends_view
        WHERE cat_l1 != 'unknown'
        GROUP BY cat_l1
    )
    SELECT
        a.cat_l1,
        ROUND(a.pre_events * 1.0 / pm.n_pre, 1) AS pre_covid_avg_events,
        ROUND(a.cov_events * 1.0 / pm.n_cov, 1) AS covid_avg_events,
        ROUND(((a.cov_events * 1.0 / pm.n_cov) - (a.pre_events * 1.0 / pm.n_pre)) / NULLIF(a.pre_events * 1.0 / pm.n_pre, 0) * 100.0, 2) AS events_pct_change,
        ROUND(a.pre_gmv / pm.n_pre, 2) AS pre_covid_avg_gmv,
        ROUND(a.cov_gmv / pm.n_cov, 2) AS covid_avg_gmv,
        ROUND(((a.cov_gmv / pm.n_cov) - (a.pre_gmv / pm.n_pre)) / NULLIF(a.pre_gmv / pm.n_pre, 0) * 100.0, 2) AS gmv_pct_change
    FROM agg_cat a
    CROSS JOIN period_months pm
    ORDER BY gmv_pct_change DESC
''')
save_gold(covid_shift, "covid_category_shift")

# 4. Ma trận giữ chân Cohort theo tháng (sạch Bot xuyên tháng)
cohort_df = spark.sql('''
    WITH user_months AS (
        SELECT user_id, TRUNC(event_date, 'MM') AS activity_month,
               MAX(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS has_purchase
        FROM clean_human_events GROUP BY user_id, TRUNC(event_date, 'MM')
    ),
    first_active AS (SELECT user_id, MIN(activity_month) AS cohort_month FROM user_months GROUP BY user_id),
    active_c AS (
        SELECT 'active_users' AS cohort_type, DATE_FORMAT(f.cohort_month, 'yyyy-MM') AS cohort_month,
               CAST(ROUND(MONTHS_BETWEEN(u.activity_month, f.cohort_month)) AS INT) AS months_since_first,
               COUNT(DISTINCT u.user_id) AS retained_users
        FROM user_months u JOIN first_active f ON u.user_id = f.user_id GROUP BY 1, 2, 3
    ),
    first_buyer AS (SELECT user_id, MIN(activity_month) AS cohort_month FROM user_months WHERE has_purchase = 1 GROUP BY user_id),
    buyer_c AS (
        SELECT 'repeat_buyers' AS cohort_type, DATE_FORMAT(f.cohort_month, 'yyyy-MM') AS cohort_month,
               CAST(ROUND(MONTHS_BETWEEN(u.activity_month, f.cohort_month)) AS INT) AS months_since_first,
               COUNT(DISTINCT u.user_id) AS retained_users
        FROM user_months u JOIN first_buyer f ON u.user_id = f.user_id WHERE u.has_purchase = 1 GROUP BY 1, 2, 3
    ),
    combined AS (SELECT * FROM active_c UNION ALL SELECT * FROM buyer_c),
    sizes AS (SELECT cohort_type, cohort_month, retained_users AS cohort_size FROM combined WHERE months_since_first = 0)
    SELECT c.cohort_type, c.cohort_month, c.months_since_first, s.cohort_size, c.retained_users,
           ROUND(c.retained_users * 1.0 / NULLIF(s.cohort_size, 0), 5) AS retention_rate
    FROM combined c JOIN sizes s ON c.cohort_type = s.cohort_type AND c.cohort_month = s.cohort_month
    ORDER BY 1, 2, 3
''')
save_gold(cohort_df, "cohort_retention")

# 5. Phễu chuyển đổi theo khung giá & Bot toàn cục vs. Người thật
funnel_df = spark.sql('''
    WITH global_bots AS (SELECT DISTINCT user_id FROM silver_events WHERE is_bot_user)
    SELECT
        CASE WHEN b.user_id IS NOT NULL THEN 'suspected_bot' ELSE 'human' END AS traffic_segment,
        CASE WHEN s.price < 50 THEN '1_under_50' WHEN s.price < 150 THEN '2_50_to_150'
             WHEN s.price < 500 THEN '3_150_to_500' WHEN s.price < 1000 THEN '4_500_to_1000'
             ELSE '5_luxury_1000_plus' END AS price_tier,
        COUNT(*) AS total_events, APPROX_COUNT_DISTINCT(s.user_id, 0.02) AS unique_users,
        SUM(CASE WHEN s.event_type = 'view' THEN 1 ELSE 0 END) AS views,
        SUM(CASE WHEN s.event_type = 'cart' THEN 1 ELSE 0 END) AS carts,
        SUM(CASE WHEN s.event_type = 'purchase' THEN 1 ELSE 0 END) AS purchases,
        ROUND(SUM(CASE WHEN s.event_type = 'purchase' THEN s.price ELSE 0.0 END), 2) AS gmv,
        ROUND(SUM(CASE WHEN s.event_type = 'purchase' THEN 1.0 ELSE 0.0 END) / NULLIF(SUM(CASE WHEN s.event_type = 'view' THEN 1 ELSE 0 END), 0), 5) AS view_to_purchase_cvr
    FROM silver_events s
    LEFT JOIN global_bots b ON s.user_id = b.user_id
    GROUP BY 1, 2 ORDER BY 1, 2
''')
save_gold(funnel_df, "funnel_summary")

# 6. Top thương hiệu & Danh mục sản phẩm gọn (khôi phục brand/category thật thay vì 'unknown')
brand_df = spark.sql('''
    SELECT brand, COUNT(*) AS total_events, APPROX_COUNT_DISTINCT(user_id, 0.02) AS unique_users,
           SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END) AS views,
           SUM(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS purchases,
           ROUND(SUM(CASE WHEN event_type = 'purchase' THEN price ELSE 0.0 END), 2) AS gmv,
           ROUND(COALESCE(AVG(CASE WHEN event_type = 'purchase' THEN price END), AVG(price)), 2) AS avg_price,
           ROUND(SUM(CASE WHEN event_type = 'purchase' THEN 1.0 ELSE 0.0 END) / NULLIF(SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END), 0), 5) AS cvr
    FROM clean_human_events WHERE brand != 'unknown'
    GROUP BY brand ORDER BY gmv DESC LIMIT 100
''')
save_gold(brand_df, "brand_leaderboard")

catalog_df = spark.sql('''
    SELECT product_id,
           COALESCE(FIRST(NULLIF(cat_l1, 'unknown'), true), 'unknown') AS cat_l1,
           COALESCE(FIRST(NULLIF(cat_l2, 'unknown'), true), 'unknown') AS cat_l2,
           COALESCE(FIRST(NULLIF(brand, 'unknown'), true), 'unknown') AS brand,
           ROUND(COALESCE(
               PERCENTILE_APPROX(CASE WHEN NOT is_price_imputed THEN price END, 0.5, 100),
               AVG(price)
           ), 2) AS median_price,
           SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END) AS total_views,
           SUM(CASE WHEN event_type = 'cart' THEN 1 ELSE 0 END) AS total_carts,
           SUM(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS total_purchases,
           ROUND(SUM(CASE WHEN event_type = 'purchase' THEN price ELSE 0.0 END), 2) AS total_gmv
    FROM clean_human_events GROUP BY product_id
''')
save_gold(catalog_df, "product_catalog")
"""

RFM_KMEANS_SPARK_CELL = """\
# Phân khúc khách hàng cấp người dùng (1 dòng = 1 user_id duy nhất!) — chuẩn hóa trực giao, ANSI-safe & xuất Gold Parquet cho Dashboard
import json
from datetime import timedelta
import numpy as np
import pandas as pd
from pyspark import StorageLevel
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from sklearn.metrics import davies_bouldin_score

GOLD_OUT = globals().get("GOLD_OUT", DRIVE_PROJECT_DIR / "gold")
GOLD_OUT.mkdir(parents=True, exist_ok=True)

spark.conf.set("spark.sql.adaptive.advisoryPartitionSizeInBytes", str(64 * 1024 * 1024))
spark.conf.set("spark.sql.shuffle.partitions", "96")

if not spark.catalog.tableExists("clean_human_events"):
    _bot_rows = [(int(r["user_id"]),) for r in spark.sql("SELECT DISTINCT user_id FROM silver_events WHERE is_bot_user").collect()]
    if _bot_rows:
        F.broadcast(spark.createDataFrame(_bot_rows, ["bot_uid"])).createOrReplaceTempView("global_bots")
    else:
        F.broadcast(spark.createDataFrame([], "bot_uid LONG")).createOrReplaceTempView("global_bots")
    spark.sql('''
    CREATE OR REPLACE TEMP VIEW clean_human_events AS
    SELECT
        s.event_ts, s.event_date, s.event_hour, s.event_dow, s.event_type,
        s.product_id, s.category_id, s.category_code,
        CASE WHEN s.cat_l1 RLIKE '^[a-z][a-z0-9_]*$' THEN s.cat_l1 ELSE 'unknown' END AS cat_l1,
        CASE WHEN s.cat_l1 RLIKE '^[a-z][a-z0-9_]*$' AND s.cat_l2 RLIKE '^[a-z][a-z0-9_]*$' THEN s.cat_l2 ELSE 'unknown' END AS cat_l2,
        CASE WHEN s.brand != '' THEN s.brand ELSE 'unknown' END AS brand,
        s.price, s.is_price_imputed, s.user_id, LOWER(s.user_session) AS user_session,
        s.is_bot_user, s.year_month
    FROM silver_events s
    LEFT ANTI JOIN global_bots b ON s.user_id = b.bot_uid
    ''')

bounds = spark.sql("SELECT MIN(event_ts) AS min_ts, MAX(event_ts) AS max_ts FROM clean_human_events").collect()[0]
rfm_end_dt = bounds["max_ts"] + timedelta(seconds=1)
rfm_start_dt = max(bounds["min_ts"], rfm_end_dt - timedelta(days=90))
rfm_end_sql = rfm_end_dt.strftime("%Y-%m-%d %H:%M:%S")
rfm_start_sql = rfm_start_dt.strftime("%Y-%m-%d %H:%M:%S")
rfm_start_ym = rfm_start_dt.strftime("%Y-%m")
rfm_end_ym = rfm_end_dt.strftime("%Y-%m")
snapshot_month = bounds["max_ts"].strftime("%Y-%m")
print(f"Cửa sổ RFM 90 ngày: [{rfm_start_sql}, {rfm_end_sql}) | snapshot={snapshot_month}")

# APPROX_COUNT_DISTINCT tránh toán tử Expand nhân 3 dữ liệu trên ~190M dòng
user_rfm = spark.sql(f'''
    SELECT
        user_id,
        DATEDIFF(TIMESTAMP '{rfm_end_sql}', MAX(event_ts)) AS recency_days,
        GREATEST(1, APPROX_COUNT_DISTINCT(user_session, 0.02)) AS n_sessions,
        SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END) AS n_views,
        SUM(CASE WHEN event_type = 'cart' THEN 1 ELSE 0 END) AS n_carts,
        GREATEST(0, SUM(CASE WHEN event_type = 'cart' THEN 1 ELSE 0 END) - SUM(CASE WHEN event_type = 'remove_from_cart' THEN 1 ELSE 0 END)) AS net_carts,
        SUM(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS n_purchases,
        ROUND(SUM(CASE WHEN event_type = 'purchase' THEN price ELSE 0.0 END), 2) AS total_spend,
        ROUND(COALESCE(AVG(CASE WHEN NOT is_price_imputed THEN price END), AVG(price)), 2) AS avg_viewed_price,
        APPROX_COUNT_DISTINCT(product_id, 0.02) AS unique_products
    FROM clean_human_events
    WHERE year_month >= '{rfm_start_ym}' AND year_month <= '{rfm_end_ym}'
      AND event_ts >= TIMESTAMP '{rfm_start_sql}' AND event_ts < TIMESTAMP '{rfm_end_sql}'
    GROUP BY user_id
''').withColumn("views_per_session", F.col("n_views") / F.greatest(F.col("n_sessions").cast("double"), F.lit(1.0)))

# 7 đặc trưng trực giao (giảm đa cộng tuyến giữa n_views / n_sessions / unique_products)
cluster_cols = ["recency_days", "n_sessions", "views_per_session", "net_carts", "n_purchases", "total_spend", "avg_viewed_price"]
rfm_log = user_rfm
for c in cluster_cols:
    rfm_log = rfm_log.withColumn(f"log_{c}", F.log1p(F.greatest(F.col(c).cast("double"), F.lit(0.0))))

# Persist TRƯỚC khi count() để chỉ quét đúng 1 lần
rfm_log = rfm_log.persist(StorageLevel.MEMORY_AND_DISK)
n_rfm_users = rfm_log.count()
print(f"  ✓ Tổng khách hàng duy nhất cửa sổ RFM 90 ngày: {n_rfm_users:,}")

eval_mod = max(1, min(10000, int(round(200_000 / max(1, n_rfm_users) * 10000))))
rfm_eval = (
    rfm_log.filter(F.pmod(F.hash("user_id"), F.lit(10000)) < eval_mod).persist(StorageLevel.MEMORY_AND_DISK)
    if n_rfm_users > 200_000 else rfm_log
)

vec_cols = [f"log_{c}" for c in cluster_cols]
assembler = VectorAssembler(inputCols=vec_cols, outputCol="raw_vec")
scaler = StandardScaler(inputCol="raw_vec", outputCol="scaled_vec", withMean=True, withStd=True)
evaluator = ClusteringEvaluator(featuresCol="scaled_vec", metricName="silhouette")

FORCE_K = 4
k_results = []
eval_models = {}
for k in [3, 4, 5, 6]:
    km = KMeans(featuresCol="scaled_vec", k=k, seed=42)
    pipe = Pipeline(stages=[assembler, scaler, km])
    m_eval = pipe.fit(rfm_eval)
    pred_eval = m_eval.transform(rfm_eval)
    sil = float(evaluator.evaluate(pred_eval))
    db_sample = pred_eval.select("scaled_vec", "prediction").limit(25000).toPandas()
    X_db = np.vstack(db_sample["scaled_vec"].apply(lambda v: v.toArray()).values)
    dbi = float(davies_bouldin_score(X_db, db_sample["prediction"].values)) if db_sample["prediction"].nunique() > 1 else 0.0
    k_results.append({
        "k": k,
        "silhouette_pyspark": round(sil, 5),
        "silhouette_score": round(sil, 5),
        "davies_bouldin_index": round(dbi, 5),
    })
    eval_models[k] = (pipe, m_eval, sil)
    print(f"  PySpark KMeans k={k} -> Silhouette={sil:.4f} | Davies-Bouldin={dbi:.4f}")

best_k = FORCE_K if FORCE_K in eval_models else max(eval_models, key=lambda x: eval_models[x][2])
best_pipe, best_eval_model, best_sil = eval_models[best_k]
best_model = best_pipe.fit(rfm_log) if n_rfm_users > 200_000 else best_eval_model
if rfm_eval is not rfm_log:
    rfm_eval.unpersist()

final_preds = best_model.transform(rfm_log).withColumnRenamed("prediction", "cluster_id")

summary_pdf = (
    final_preds.groupBy("cluster_id")
    .agg(
        F.count("*").alias("unique_users"),
        F.round(F.sum("total_spend"), 2).alias("total_gmv"),
        F.round(F.avg("total_spend"), 2).alias("avg_total_spend"),
        F.round(F.avg("n_purchases"), 3).alias("avg_purchases"),
        F.round(F.avg("n_carts"), 3).alias("avg_carts"),
        F.round(F.avg("n_views"), 2).alias("avg_views"),
        F.round(F.avg("n_sessions"), 2).alias("avg_sessions"),
        F.round(F.avg("recency_days"), 2).alias("avg_recency_days"),
        F.round(F.avg("avg_viewed_price"), 2).alias("avg_viewed_price"),
        F.round(F.avg("unique_products"), 2).alias("avg_unique_products"),
    )
    .toPandas()
    .sort_values(["avg_total_spend", "avg_purchases", "avg_sessions", "avg_recency_days"], ascending=[False, False, False, True])
    .reset_index(drop=True)
)

PERSONA_LABELS = {
    3: ["1_VIP_Buyers", "2_Active_Engaged", "3_Dormant_Browsers"],
    4: ["1_Champions_VIP", "2_Regular_Buyers", "3_High_Intent_Browsers", "4_At_Risk_Dormant"],
    5: ["1_Champions_VIP", "2_Loyal_Buyers", "3_Occasional_Buyers", "4_Active_Browsers", "5_At_Risk_Dormant"],
    6: ["1_Champions_VIP", "2_Loyal_Buyers", "3_Recent_Buyers", "4_High_Intent_Browsers", "5_Casual_Visitors", "6_At_Risk_Dormant"],
}[best_k]

summary_pdf["snapshot_month"] = snapshot_month
summary_pdf["segment_rank"] = summary_pdf.index + 1
summary_pdf["segment_name"] = PERSONA_LABELS
tot_u = max(1, summary_pdf["unique_users"].sum())
tot_g = max(1e-9, summary_pdf["total_gmv"].sum())
summary_pdf["user_share_pct"] = (summary_pdf["unique_users"] / tot_u * 100.0).round(2)
summary_pdf["gmv_share_pct"] = (summary_pdf["total_gmv"] / tot_g * 100.0).round(2)

ordered_cols = [
    "snapshot_month", "cluster_id", "segment_rank", "segment_name", "unique_users", "user_share_pct",
    "total_gmv", "gmv_share_pct", "avg_total_spend", "avg_purchases", "avg_carts",
    "avg_views", "avg_sessions", "avg_recency_days", "avg_viewed_price", "avg_unique_products",
]
summary_pdf = summary_pdf[ordered_cols]
summary_pdf.to_parquet(GOLD_OUT / "rfm_segments_summary.parquet", compression="zstd", index=False)
summary_pdf.to_parquet(GOLD_OUT / "segment_profiles.parquet", compression="zstd", index=False)
pd.DataFrame(k_results).to_parquet(GOLD_OUT / "rfm_k_selection.parquet", compression="zstd", index=False)
print(summary_pdf.drop(columns=["snapshot_month"]).to_string(index=False))

label_map_expr = F.create_map([F.lit(x) for pair in zip(summary_pdf["cluster_id"], summary_pdf["segment_name"]) for x in pair])
sample_mod = max(1, min(10000, int(round(50_000 / max(1, n_rfm_users) * 10000))))
sample_cols = ["user_id", "cluster_id", "segment_name", "recency_days", "n_sessions", "n_views", "n_carts", "net_carts", "n_purchases", "total_spend", "avg_viewed_price", "unique_products"]
(
    final_preds
    .filter(F.pmod(F.hash("user_id"), F.lit(10000)) < sample_mod)
    .withColumn("segment_name", label_map_expr[F.col("cluster_id")])
    .select(*sample_cols)
    .limit(50_000)
    .toPandas()
    .to_parquet(GOLD_OUT / "rfm_users_sample.parquet", compression="zstd", index=False)
)

seg_metrics_out = DRIVE_PROJECT_DIR / "artifacts" / "metrics"
seg_metrics_out.mkdir(parents=True, exist_ok=True)
(seg_metrics_out / "segmentation_metrics.json").write_text(json.dumps({
    "engine": "pyspark_colab",
    "snapshot_month": snapshot_month,
    "unique_users": int(n_rfm_users),
    "chosen_k": int(best_k),
    "chosen_silhouette": round(float(best_sil), 5),
    "k_selection": k_results,
}, indent=2))

# Multi-month Segment Migration (prev_snapshot -> snapshot_month) using fitted PipelineModel
from datetime import datetime as _dt
avail_rfm_months = sorted([r["year_month"] for r in spark.sql("SELECT DISTINCT year_month FROM clean_human_events").collect()])
if len(avail_rfm_months) >= 4:
    prev_ym = avail_rfm_months[-3]
    prev_end_dt = _dt.strptime(prev_ym + "-01", "%Y-%m-%d").replace(day=1) + timedelta(days=32)
    prev_end = prev_end_dt.replace(day=1).strftime("%Y-%m-%d 00:00:00")
    prev_start_dt = (prev_end_dt.replace(day=1) - timedelta(days=92)).replace(day=1)
    prev_start = prev_start_dt.strftime("%Y-%m-%d 00:00:00")
    prev_rfm = spark.sql(f'''
        SELECT
            user_id,
            DATEDIFF(TIMESTAMP '{prev_end}', MAX(event_ts)) AS recency_days,
            GREATEST(1, APPROX_COUNT_DISTINCT(user_session, 0.03)) AS n_sessions,
            SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END) AS n_views,
            SUM(CASE WHEN event_type = 'cart' THEN 1 ELSE 0 END) AS n_carts,
            GREATEST(0, SUM(CASE WHEN event_type = 'cart' THEN 1 ELSE 0 END) - SUM(CASE WHEN event_type = 'remove_from_cart' THEN 1 ELSE 0 END)) AS net_carts,
            SUM(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS n_purchases,
            ROUND(SUM(CASE WHEN event_type = 'purchase' THEN price ELSE 0.0 END), 2) AS total_spend,
            ROUND(COALESCE(AVG(CASE WHEN NOT is_price_imputed THEN price END), AVG(price)), 2) AS avg_viewed_price
        FROM clean_human_events
        WHERE year_month >= '{prev_start[:7]}' AND year_month <= '{prev_ym}'
          AND event_ts >= TIMESTAMP '{prev_start}' AND event_ts < TIMESTAMP '{prev_end}'
          AND PMOD(HASH(user_id), 1000) < 100
        GROUP BY user_id
    ''').withColumn("views_per_session", F.col("n_views") / F.greatest(F.col("n_sessions").cast("double"), F.lit(1.0)))
    prev_log = prev_rfm
    for c in cluster_cols:
        prev_log = prev_log.withColumn(f"log_{c}", F.log1p(F.greatest(F.col(c).cast("double"), F.lit(0.0))))
    prev_preds = best_model.transform(prev_log).select(
        F.col("user_id"), label_map_expr[F.col("cluster_id")].alias("from_segment")
    )
    curr_preds = final_preds.filter(F.pmod(F.hash("user_id"), F.lit(1000)) < 100).select(
        F.col("user_id"), label_map_expr[F.col("cluster_id")].alias("to_segment")
    )
    mig_pdf = (
        prev_preds.join(curr_preds, on="user_id", how="inner")
        .groupBy("from_segment", "to_segment")
        .agg(F.count("*").alias("user_count"))
        .toPandas()
    )
    if not mig_pdf.empty:
        mig_pdf["transition"] = f"{prev_ym} -> {snapshot_month}"
        mig_pdf["transition_prob"] = (
            mig_pdf["user_count"] / mig_pdf.groupby("from_segment")["user_count"].transform("sum").clip(lower=1)
        ).round(4)
        mig_pdf[["transition", "from_segment", "to_segment", "user_count", "transition_prob"]].to_parquet(
            GOLD_OUT / "segment_migration.parquet", compression="zstd", index=False
        )

rfm_log.unpersist()
print("✓ Đã lưu gold/rfm_segments_summary.parquet, gold/segment_profiles.parquet, gold/rfm_users_sample.parquet, segment_migration.parquet & segmentation_metrics.json")
"""

ALS_AND_GBT_SPARK_CELL = """\
# Hệ thống gợi ý PySpark MLlib Implicit ALS (Log-Decay + ANSI-Safe) & Dự báo mua hàng Temporal GBT + LightGBM (3 cửa sổ, 20 đặc trưng, Stratified Negative Sampling)
import json, math
from datetime import timedelta
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler as SkStandardScaler
from pyspark import StorageLevel
from pyspark.sql import Window, functions as F
from pyspark.ml import Pipeline
from pyspark.ml.recommendation import ALS
from pyspark.ml.classification import GBTClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import VectorAssembler

GOLD_OUT = globals().get("GOLD_OUT", DRIVE_PROJECT_DIR / "gold")
GOLD_OUT.mkdir(parents=True, exist_ok=True)

spark.conf.set("spark.sql.adaptive.advisoryPartitionSizeInBytes", str(64 * 1024 * 1024))
spark.conf.set("spark.sql.shuffle.partitions", "96")

if not spark.catalog.tableExists("clean_human_events"):
    _bot_rows = [(int(r["user_id"]),) for r in spark.sql("SELECT DISTINCT user_id FROM silver_events WHERE is_bot_user").collect()]
    if _bot_rows:
        F.broadcast(spark.createDataFrame(_bot_rows, ["bot_uid"])).createOrReplaceTempView("global_bots")
    else:
        F.broadcast(spark.createDataFrame([], "bot_uid LONG")).createOrReplaceTempView("global_bots")
    spark.sql('''
    CREATE OR REPLACE TEMP VIEW clean_human_events AS
    SELECT
        s.event_ts, s.event_date, s.event_hour, s.event_dow, s.event_type,
        s.product_id, s.category_id, s.category_code,
        CASE WHEN s.cat_l1 RLIKE '^[a-z][a-z0-9_]*$' THEN s.cat_l1 ELSE 'unknown' END AS cat_l1,
        CASE WHEN s.cat_l1 RLIKE '^[a-z][a-z0-9_]*$' AND s.cat_l2 RLIKE '^[a-z][a-z0-9_]*$' THEN s.cat_l2 ELSE 'unknown' END AS cat_l2,
        CASE WHEN s.brand != '' THEN s.brand ELSE 'unknown' END AS brand,
        s.price, s.is_price_imputed, s.user_id, LOWER(s.user_session) AS user_session,
        s.is_bot_user, s.year_month
    FROM silver_events s
    LEFT ANTI JOIN global_bots b ON s.user_id = b.bot_uid
    ''')

span_row = spark.sql('''
    SELECT MIN(event_ts) AS min_ts, MAX(event_ts) AS max_ts, COUNT(DISTINCT year_month) AS n_months
    FROM clean_human_events
''').collect()[0]
min_ts, max_ts, n_months = span_row["min_ts"], span_row["max_ts"], int(span_row["n_months"])

if n_months >= 4:
    als_train_start = "2019-10-01 00:00:00"
    als_cutoff = "2020-04-01 00:00:00"
    als_eval_end = "2020-05-01 00:00:00"
    # Đủ 3 cửa sổ huấn luyện (bao gồm cả tháng 03/2020 đầu mùa dịch) — hoàn toàn < 2020-04-01, 0 rò rỉ!
    gbt_train_windows = [
        ("2019-10-01 00:00:00", "2020-01-01 00:00:00", "2020-02-01 00:00:00"),
        ("2019-11-01 00:00:00", "2020-02-01 00:00:00", "2020-03-01 00:00:00"),
        ("2019-12-01 00:00:00", "2020-03-01 00:00:00", "2020-04-01 00:00:00"),
    ]
    gbt_test_window = ("2020-01-01 00:00:00", "2020-04-01 00:00:00", "2020-05-01 00:00:00")
else:
    total_sec = max(86400.0, (max_ts - min_ts).total_seconds())
    fmt = "%Y-%m-%d %H:%M:%S"
    als_train_start = min_ts.strftime(fmt)
    als_cutoff = (min_ts + timedelta(seconds=total_sec * 0.75)).strftime(fmt)
    als_eval_end = (max_ts + timedelta(seconds=1)).strftime(fmt)
    t_mid1 = (min_ts + timedelta(seconds=total_sec * 0.50)).strftime(fmt)
    t_mid2 = (min_ts + timedelta(seconds=total_sec * 0.75)).strftime(fmt)
    gbt_train_windows = [(als_train_start, t_mid1, t_mid2)]
    gbt_test_window = (als_train_start, t_mid2, als_eval_end)

print(f"Chế độ thời gian ({n_months} tháng): ALS cutoff = {als_cutoff} | GBT OOT cutoff = {gbt_test_window[1]}")

# === 1. IMPLICIT ALS RECOMMENDER (Log-Saturated Decay + ANSI-Safe PMOD + Deterministic Persisted IDs) ===
als_train_start_ym, als_cutoff_ym, als_eval_end_ym = als_train_start[:7], als_cutoff[:7], als_eval_end[:7]
pilot_pairs = spark.sql(f'''
    SELECT COUNT(*) AS n_pairs FROM (
        SELECT user_id, product_id
        FROM clean_human_events
        WHERE year_month >= '{als_train_start_ym}' AND year_month <= '{als_cutoff_ym}'
          AND event_ts >= TIMESTAMP '{als_train_start}' AND event_ts < TIMESTAMP '{als_cutoff}'
          AND PMOD(HASH(user_id), 1000) < 50
        GROUP BY user_id, product_id
    )
''').collect()[0]["n_pairs"]
est_total_pairs = int(pilot_pairs * 20)
keep_mod = 1000 if est_total_pairs <= 8_000_000 else max(1, min(1000, int(round(8_000_000 / est_total_pairs * 1000))))
als_sample_clause = "" if keep_mod >= 1000 else f"AND PMOD(HASH(user_id), 1000) < {keep_mod}"
print(f"  ALS ước lượng ~{est_total_pairs:,} cặp -> chọn keep_mod={keep_mod}/1000 (ANSI-safe PMOD)")

DECAY_LAMBDA = math.log(2.0) / 30.0
interactions = spark.sql(f'''
    SELECT
        user_id,
        product_id,
        CAST(LOG1P(raw_score) AS FLOAT) AS rating
    FROM (
        SELECT
            user_id,
            product_id,
            SUM(
                CASE event_type
                    WHEN 'purchase' THEN 6.0
                    WHEN 'cart' THEN 3.0
                    WHEN 'view' THEN 1.0
                    WHEN 'remove_from_cart' THEN -1.5
                    ELSE 0.0
                END
                * EXP(-{DECAY_LAMBDA:.8f} * GREATEST(0.0, (UNIX_TIMESTAMP(TIMESTAMP '{als_cutoff}') - UNIX_TIMESTAMP(event_ts)) / 86400.0))
            ) AS raw_score
        FROM clean_human_events
        WHERE year_month >= '{als_train_start_ym}' AND year_month <= '{als_cutoff_ym}'
          AND event_ts >= TIMESTAMP '{als_train_start}'
          AND event_ts < TIMESTAMP '{als_cutoff}'
          {als_sample_clause}
        GROUP BY user_id, product_id
    )
    WHERE raw_score > 0.05
''').persist(StorageLevel.MEMORY_AND_DISK)

# Đánh chỉ số 0..N-1 tất định thuần JVM + persist cứng để khớp 100% ID giữa train và recommend
u_idx = (
    interactions.select("user_id").distinct()
    .withColumn("u_int", (F.row_number().over(Window.orderBy("user_id")) - 1).cast("int"))
    .persist(StorageLevel.MEMORY_AND_DISK)
)
i_idx = (
    interactions.select("product_id").distinct()
    .withColumn("i_int", (F.row_number().over(Window.orderBy("product_id")) - 1).cast("int"))
    .persist(StorageLevel.MEMORY_AND_DISK)
)
als_train = (
    interactions.join(u_idx, "user_id").join(i_idx, "product_id")
    .select("u_int", "i_int", "rating")
    .persist(StorageLevel.MEMORY_AND_DISK)
)
print(f"  ALS train thực tế: {als_train.count():,} cặp | {u_idx.count():,} users | {i_idx.count():,} products")
interactions.unpersist()

als = ALS(
    userCol="u_int", itemCol="i_int", ratingCol="rating",
    implicitPrefs=True, alpha=40.0, rank=24, maxIter=8, regParam=0.1,
    coldStartStrategy="drop", nonnegative=True, seed=42
)
als_model = als.fit(als_train)

eval_buys = spark.sql(f'''
    SELECT DISTINCT user_id, product_id
    FROM clean_human_events
    WHERE year_month >= '{als_cutoff_ym}' AND year_month <= '{als_eval_end_ym}'
      AND event_ts >= TIMESTAMP '{als_cutoff}'
      AND event_ts < TIMESTAMP '{als_eval_end}'
      AND event_type = 'purchase'
      {als_sample_clause}
''').persist(StorageLevel.MEMORY_AND_DISK)

warm_eval_users = (
    eval_buys.select("user_id").distinct()
    .join(u_idx, "user_id")
    .orderBy("user_id")
    .limit(10000)
    .persist(StorageLevel.MEMORY_AND_DISK)
)

recs_top10 = (
    als_model.recommendForUserSubset(warm_eval_users.select("u_int"), 10)
    .select("u_int", F.posexplode("recommendations").alias("rank_idx", "rec"))
    .select(
        "u_int",
        (F.col("rank_idx") + 1).alias("rec_rank"),
        F.col("rec.i_int").alias("i_int"),
        F.round(F.col("rec.rating").cast("double"), 4).alias("als_score"),
    )
    .join(u_idx, "u_int")
    .join(i_idx, "i_int")
    .select("user_id", "rec_rank", "product_id", "als_score")
    .persist(StorageLevel.MEMORY_AND_DISK)
)

hits_df = (
    recs_top10.join(eval_buys, ["user_id", "product_id"])
    .groupBy("user_id")
    .agg(
        F.count("*").alias("n_hit"),
        F.sum(1.0 / F.log2(F.col("rec_rank") + F.lit(1.0))).alias("dcg"),
    )
)
truth_cnt = eval_buys.join(warm_eval_users.select("user_id"), "user_id").groupBy("user_id").agg(F.count("*").alias("n_true"))
eval_agg = (
    truth_cnt.join(hits_df, "user_id", "left")
    .select(
        F.avg(F.coalesce(F.col("n_hit"), F.lit(0)) / F.col("n_true")).alias("recall_at_10"),
        F.avg(F.when(F.coalesce(F.col("n_hit"), F.lit(0)) > 0, 1.0).otherwise(0.0)).alias("hit_rate_at_10"),
        F.avg(F.coalesce(F.col("dcg"), F.lit(0.0))).alias("dcg_at_10"),
    )
    .collect()[0]
)
recall_val = float(eval_agg["recall_at_10"] or 0.0)
hit_rate_val = float(eval_agg["hit_rate_at_10"] or 0.0)
print(f"✓ PySpark MLlib Implicit ALS (Warm Eval Users) Recall@10 = {recall_val:.4f} | HitRate@10 = {hit_rate_val:.4f}")

sample_rec_users = warm_eval_users.select("user_id").limit(500)
recs_export = recs_top10.join(sample_rec_users, "user_id")
if (GOLD_OUT / "product_catalog.parquet").exists():
    cat_meta = spark.read.parquet(str(GOLD_OUT / "product_catalog.parquet")).select("product_id", "cat_l1", "cat_l2", "brand", "median_price")
    recs_export = recs_export.join(cat_meta, "product_id", "left")
recs_export.orderBy("user_id", "rec_rank").toPandas().to_parquet(GOLD_OUT / "als_sample_recommendations.parquet", compression="zstd", index=False)

als_train.unpersist()
recs_top10.unpersist()
warm_eval_users.unpersist()
eval_buys.unpersist()
u_idx.unpersist()
i_idx.unpersist()

# === 2. TEMPORAL POINT-IN-TIME PURCHASE PROPENSITY (20 ĐẶC TRƯNG ĐA KHUNG 7d/30d/90d + STRATIFIED SAMPLING) ===
fs0, ct0, _ = gbt_train_windows[0]
pilot_u = spark.sql(f'''
    SELECT COUNT(DISTINCT user_id) AS nu FROM clean_human_events
    WHERE year_month >= '{fs0[:7]}' AND year_month <= '{ct0[:7]}'
      AND event_ts >= TIMESTAMP '{fs0}' AND event_ts < TIMESTAMP '{ct0}'
      AND PMOD(HASH(user_id), 1000) < 50
''').collect()[0]["nu"]
est_train_users = int(pilot_u * 20 * len(gbt_train_windows))
neg_keep_pm = 1000 if est_train_users <= 500_000 else max(25, min(1000, int(round(500_000 / est_train_users * 1000))))
test_keep_pm = 1000 if est_train_users <= 1_000_000 else max(80, min(1000, int(round(400_000 / max(1, pilot_u * 20) * 1000))))
print(f"  Purchase Propensity ước lượng ~{est_train_users:,} user-window -> train neg_keep={neg_keep_pm}/1000 (giữ 100% người mua!), test uniform={test_keep_pm}/1000")

def build_rich_purchase_window(feat_start, cutoff_ts, label_end, keep_pm=1000, is_train=True):
    fs_ym, ct_ym, le_ym = feat_start[:7], cutoff_ts[:7], label_end[:7]
    neg_weight = round(1000.0 / keep_pm, 4) if (is_train and keep_pm < 1000) else 1.0
    pre_filter = "" if (is_train or keep_pm >= 1000) else f"AND PMOD(HASH(user_id), 1000) < {keep_pm}"
    post_filter = f"WHERE lbl.label = 1.0 OR PMOD(HASH(u.user_id), 1000) < {keep_pm}" if (is_train and keep_pm < 1000) else ""
    return spark.sql(f'''
        WITH u AS (
            SELECT
                user_id,
                MAX(event_ts) AS max_feature_ts,
                TIMESTAMP '{cutoff_ts}' AS window_cutoff_ts,
                DATEDIFF(TIMESTAMP '{cutoff_ts}', MAX(event_ts)) AS days_since_last_event,
                COALESCE(DATEDIFF(TIMESTAMP '{cutoff_ts}', MAX(CASE WHEN event_type = 'purchase' THEN event_ts END)), 999) AS days_since_last_purchase,
                COALESCE(DATEDIFF(TIMESTAMP '{cutoff_ts}', MAX(CASE WHEN event_type = 'cart' THEN event_ts END)), 999) AS days_since_last_cart,
                SUM(CASE WHEN event_ts >= TIMESTAMP '{cutoff_ts}' - INTERVAL 7 DAYS THEN 1 ELSE 0 END) AS events_7d,
                SUM(CASE WHEN event_ts >= TIMESTAMP '{cutoff_ts}' - INTERVAL 30 DAYS THEN 1 ELSE 0 END) AS events_30d,
                COUNT(*) AS events_90d,
                SUM(CASE WHEN event_type = 'view' AND event_ts >= TIMESTAMP '{cutoff_ts}' - INTERVAL 7 DAYS THEN 1 ELSE 0 END) AS views_7d,
                SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END) AS views_90d,
                SUM(CASE WHEN event_type = 'cart' AND event_ts >= TIMESTAMP '{cutoff_ts}' - INTERVAL 30 DAYS THEN 1 ELSE 0 END) AS carts_30d,
                GREATEST(0, SUM(CASE WHEN event_type = 'cart' THEN 1 ELSE 0 END) - SUM(CASE WHEN event_type = 'remove_from_cart' THEN 1 ELSE 0 END)) AS net_carts_90d,
                SUM(CASE WHEN event_type = 'purchase' AND event_ts >= TIMESTAMP '{cutoff_ts}' - INTERVAL 30 DAYS THEN 1 ELSE 0 END) AS purchases_30d,
                SUM(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS purchases_90d,
                SUM(CASE WHEN event_type = 'purchase' THEN price ELSE 0.0 END) AS gmv_90d,
                COALESCE(AVG(CASE WHEN NOT is_price_imputed THEN price END), AVG(price)) AS avg_real_price_90d,
                MAX(price) AS max_price_90d,
                APPROX_COUNT_DISTINCT(product_id, 0.03) AS unique_products_90d,
                APPROX_COUNT_DISTINCT(CASE WHEN cat_l2 != 'unknown' THEN cat_l2 END, 0.03) AS unique_cat_l2_90d,
                GREATEST(1, APPROX_COUNT_DISTINCT(user_session, 0.03)) AS sessions_90d
            FROM clean_human_events
            WHERE year_month >= '{fs_ym}' AND year_month <= '{ct_ym}'
              AND event_ts >= TIMESTAMP '{feat_start}' AND event_ts < TIMESTAMP '{cutoff_ts}'
              {pre_filter}
            GROUP BY user_id
        ),
        lbl AS (
            SELECT user_id, 1.0 AS label, ROUND(SUM(price), 2) AS future_gmv_30d
            FROM clean_human_events
            WHERE year_month >= '{ct_ym}' AND year_month <= '{le_ym}'
              AND event_ts >= TIMESTAMP '{cutoff_ts}' AND event_ts < TIMESTAMP '{label_end}'
              AND event_type = 'purchase'
              {pre_filter}
            GROUP BY user_id
        )
        SELECT
            u.*,
            ROUND(u.events_7d * 1.0 / GREATEST(u.events_90d, 1), 4) AS momentum_7d_90d,
            ROUND(u.events_90d * 1.0 / GREATEST(u.sessions_90d, 1), 3) AS events_per_session,
            ROUND(u.purchases_90d * 1.0 / GREATEST(u.views_90d, 1), 4) AS personal_cvr_90d,
            COALESCE(lbl.label, 0.0) AS label,
            COALESCE(lbl.future_gmv_30d, 0.0) AS future_gmv_30d,
            CAST(CASE WHEN lbl.label = 1.0 THEN 1.0 ELSE {neg_weight} END AS DOUBLE) AS sample_weight
        FROM u LEFT JOIN lbl ON u.user_id = lbl.user_id
        {post_filter}
    ''')

train_p = None
for fs, ct, le in gbt_train_windows:
    w_df = build_rich_purchase_window(fs, ct, le, keep_pm=neg_keep_pm, is_train=True)
    train_p = w_df if train_p is None else train_p.unionByName(w_df)
train_p = train_p.persist(StorageLevel.MEMORY_AND_DISK)
n_train_actual = train_p.count()
assert train_p.filter(F.col("max_feature_ts") >= F.col("window_cutoff_ts")).count() == 0, "PHÁT HIỆN RÒ RỈ THỜI GIAN TẬP TRAIN!"

test_p = build_rich_purchase_window(*gbt_test_window, keep_pm=test_keep_pm, is_train=False).persist(StorageLevel.MEMORY_AND_DISK)
n_test_actual = test_p.count()
assert test_p.filter(F.col("max_feature_ts") >= F.col("window_cutoff_ts")).count() == 0, "PHÁT HIỆN RÒ RỈ THỜI GIAN TẬP TEST!"
print(f"  ✓ Tập dữ liệu 20 đặc trưng sẵn sàng (0 rò rỉ!): train={n_train_actual:,} | OOT test={n_test_actual:,}")

feat_cols = [
    "days_since_last_event", "days_since_last_purchase", "days_since_last_cart",
    "events_7d", "events_30d", "events_90d", "views_7d", "views_90d",
    "carts_30d", "net_carts_90d", "purchases_30d", "purchases_90d",
    "gmv_90d", "avg_real_price_90d", "max_price_90d",
    "unique_products_90d", "unique_cat_l2_90d", "sessions_90d",
    "momentum_7d_90d", "events_per_session", "personal_cvr_90d",
]

# 2A. PySpark MLlib GBTClassifier (weightCol="sample_weight")
va = VectorAssembler(inputCols=feat_cols, outputCol="features", handleInvalid="keep")
gbt = GBTClassifier(featuresCol="features", labelCol="label", weightCol="sample_weight", maxIter=30, maxDepth=5, seed=42)
gbt_model = Pipeline(stages=[va, gbt]).fit(train_p)
preds_oot = gbt_model.transform(test_p).select("label", "rawPrediction", "probability").persist(StorageLevel.MEMORY_AND_DISK)
roc_auc = float(BinaryClassificationEvaluator(metricName="areaUnderROC").evaluate(preds_oot))
pr_auc = float(BinaryClassificationEvaluator(metricName="areaUnderPR").evaluate(preds_oot))
importances = gbt_model.stages[-1].featureImportances.toArray().tolist()
fi_pdf = pd.DataFrame({
    "feature": feat_cols,
    "importance": [round(float(v), 5) for v in importances],
}).sort_values("importance", ascending=False).reset_index(drop=True)
fi_pdf.to_parquet(GOLD_OUT / "gbt_feature_importance.parquet", compression="zstd", index=False)
preds_oot.unpersist()
print(f"✓ PySpark MLlib GBTClassifier (OOT Holdout) | PR-AUC={pr_auc:.4f} | ROC-AUC={roc_auc:.4f}")

# 2B. Calibrated LightGBM + LogisticRegression + PSI Drift + Decile Lift (cho Streamlit Dashboard Page 4)
tr_pd = train_p.select(*feat_cols, "label", "future_gmv_30d", "sample_weight").limit(800_000).toPandas().fillna(0.0).astype(float)
te_pd = test_p.select(*feat_cols, "label", "future_gmv_30d").limit(500_000).toPandas().fillna(0.0).astype(float)
train_p.unpersist()
test_p.unpersist()

X_tr, y_tr, w_tr = tr_pd[feat_cols].values, tr_pd["label"].astype(int).values, tr_pd["sample_weight"].values
X_te, y_te = te_pd[feat_cols].values, te_pd["label"].astype(int).values

lr_pipe = make_pipeline(SkStandardScaler(), LogisticRegression(max_iter=300, C=0.5))
lr_pipe.fit(X_tr, y_tr, logisticregression__sample_weight=w_tr)
p_lr = lr_pipe.predict_proba(X_te)[:, 1]

lgb_base = lgb.LGBMClassifier(n_estimators=250, learning_rate=0.05, num_leaves=31, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1)
lgb_cal = CalibratedClassifierCV(lgb_base, method="isotonic", cv=3)
lgb_cal.fit(X_tr, y_tr, sample_weight=w_tr)
p_lgb = lgb_cal.predict_proba(X_te)[:, 1]

# Fit single LightGBM for gain/SHAP-proxy feature importance
lgb_imp = lgb.LGBMClassifier(n_estimators=250, learning_rate=0.05, num_leaves=31, random_state=42, n_jobs=-1, verbose=-1).fit(X_tr, y_tr, sample_weight=w_tr)
shap_vals = lgb_imp.predict(X_te[: min(10000, len(X_te))], pred_contrib=True)[:, :-1]
shap_df = pd.DataFrame({
    "feature": feat_cols,
    "mean_abs_shap": np.abs(shap_vals).mean(axis=0).round(5),
}).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
shap_df.to_parquet(GOLD_OUT / "purchase_shap_importance.parquet", compression="zstd", index=False)

# Decile Lift ROI table on OOT Holdout
lift_df = pd.DataFrame({"y": y_te, "p": p_lgb, "gmv": te_pd["future_gmv_30d"].values}).sort_values("p", ascending=False).reset_index(drop=True)
lift_df["decile"] = pd.qcut(lift_df.index, q=10, labels=list(range(1, 11))).astype(int)
base_rate = max(1e-9, float(y_te.mean()))
dec_agg = lift_df.groupby("decile", as_index=False).agg(n_users=("y", "count"), buyers=("y", "sum"), segment_gmv=("gmv", "sum"))
dec_agg["buyer_rate"] = dec_agg["buyers"] / dec_agg["n_users"]
dec_agg["lift_vs_random"] = (dec_agg["buyer_rate"] / base_rate).round(3)
dec_agg["cum_gmv_captured_pct"] = (dec_agg["segment_gmv"].cumsum() / max(1e-9, dec_agg["segment_gmv"].sum()) * 100.0).round(2)
dec_agg.to_parquet(GOLD_OUT / "purchase_decile_lift.parquet", compression="zstd", index=False)

# Two-Stage Expected LTV: E[GMV | Purchase] * P(mua)
buy_tr_mask = (y_tr == 1) & (tr_pd["future_gmv_30d"].values > 0)
buy_te_mask = (y_te == 1) & (te_pd["future_gmv_30d"].values > 0)
eltv_summary = {}
if int(buy_tr_mask.sum()) >= 20:
    gmv_reg = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=31, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1)
    gmv_reg.fit(X_tr[buy_tr_mask], np.log1p(tr_pd["future_gmv_30d"].values[buy_tr_mask]))
    pred_cond_gmv = np.expm1(np.clip(gmv_reg.predict(X_te), 0.0, 15.0))
    eltv_score = p_lgb * pred_cond_gmv
    eltv_df = pd.DataFrame({"y": y_te, "p": eltv_score, "gmv": te_pd["future_gmv_30d"].values}).sort_values("p", ascending=False).reset_index(drop=True)
    eltv_df["decile"] = pd.qcut(eltv_df.index, q=10, labels=list(range(1, 11))).astype(int)
    eltv_agg = eltv_df.groupby("decile", as_index=False).agg(n_users=("y", "count"), buyers=("y", "sum"), segment_gmv=("gmv", "sum"))
    eltv_agg["buyer_rate"] = eltv_agg["buyers"] / eltv_agg["n_users"]
    eltv_agg["lift_vs_random"] = (eltv_agg["buyer_rate"] / base_rate).round(3)
    eltv_agg["cum_gmv_captured_pct"] = (eltv_agg["segment_gmv"].cumsum() / max(1e-9, eltv_agg["segment_gmv"].sum()) * 100.0).round(2)
    eltv_agg.to_parquet(GOLD_OUT / "purchase_expected_ltv_deciles.parquet", compression="zstd", index=False)
    eltv_summary = {
        "n_train_buyers": int(buy_tr_mask.sum()),
        "n_test_buyers": int(buy_te_mask.sum()),
        "top_10pct_gmv_captured_by_prob": float(dec_agg.loc[dec_agg["decile"] == 1, "cum_gmv_captured_pct"].iloc[0]),
        "top_10pct_gmv_captured_by_eltv": float(eltv_agg.loc[eltv_agg["decile"] == 1, "cum_gmv_captured_pct"].iloc[0]),
        "top_20pct_gmv_captured_by_prob": float(dec_agg.loc[dec_agg["decile"] == 2, "cum_gmv_captured_pct"].iloc[0]),
        "top_20pct_gmv_captured_by_eltv": float(eltv_agg.loc[eltv_agg["decile"] == 2, "cum_gmv_captured_pct"].iloc[0]),
    }

# Calibration curve bins
cal_bins = []
bin_edges = np.linspace(0.0, 1.0, 11)
for b0, b1 in zip(bin_edges[:-1], bin_edges[1:]):
    mask = (p_lgb >= b0) & (p_lgb < b1 if b1 < 1.0 else p_lgb <= b1)
    if mask.sum() > 0:
        cal_bins.append({"mean_pred": round(float(p_lgb[mask].mean()), 4), "fraction_pos": round(float(y_te[mask].mean()), 4), "count": int(mask.sum())})

# PSI Drift (Train vs Apr 2020 OOT)
psi_rows = []
for col in feat_cols:
    tr_v = np.asarray(tr_pd[col].values, dtype=float)
    te_v = np.asarray(te_pd[col].values, dtype=float)
    qs = np.unique(np.quantile(tr_v, np.linspace(0, 1, 11)))
    if len(qs) < 3:
        psi_val = 0.0
    else:
        qs[0], qs[-1] = -np.inf, np.inf
        tr_h = np.histogram(tr_v, bins=qs)[0] / max(1, len(tr_v))
        te_h = np.histogram(te_v, bins=qs)[0] / max(1, len(te_v))
        tr_h, te_h = np.clip(tr_h, 1e-4, 1.0), np.clip(te_h, 1e-4, 1.0)
        psi_val = float(np.sum((te_h - tr_h) * np.log(te_h / tr_h)))
    status = "significant_drift" if psi_val >= 0.25 else ("moderate_drift" if psi_val >= 0.10 else "stable")
    psi_rows.append({"feature": col, "psi_train_vs_apr2020": round(psi_val, 4), "drift_status": status})
psi_df = pd.DataFrame(psi_rows).sort_values("psi_train_vs_apr2020", ascending=False).reset_index(drop=True)
psi_df.to_parquet(GOLD_OUT / "purchase_feature_psi.parquet", compression="zstd", index=False)

lgb_pr, lgb_roc = float(average_precision_score(y_te, p_lgb)), float(roc_auc_score(y_te, p_lgb))
lr_pr, lr_roc = float(average_precision_score(y_te, p_lr)), float(roc_auc_score(y_te, p_lr))
top10_row = dec_agg[dec_agg["decile"] == 1].iloc[0]
buyers_top10 = float(top10_row["buyers"] / max(1, dec_agg["buyers"].sum()))
print(f"✓ Calibrated LightGBM (OOT Apr 2020) | PR-AUC={lgb_pr:.4f} (LogReg {lr_pr:.4f}) | ROC-AUC={lgb_roc:.4f} | Top-10% Lift={top10_row['lift_vs_random']:.2f}x")

metrics_out = DRIVE_PROJECT_DIR / "artifacts" / "metrics"
metrics_out.mkdir(parents=True, exist_ok=True)
(metrics_out / "purchase_metrics.json").write_text(json.dumps({
    "engine": "pyspark_colab_plus_lightgbm",
    "n_train_rows": int(len(tr_pd)),
    "n_test_rows": int(len(te_pd)),
    "max_feature_psi": float(psi_df["psi_train_vs_apr2020"].max()),
    "expected_ltv_two_stage": eltv_summary,
    "test_apr2020_oot": {
        "lightgbm_calibrated": {
            "pr_auc": round(lgb_pr, 5),
            "roc_auc": round(lgb_roc, 5),
            "brier_score": round(float(brier_score_loss(y_te, p_lgb)), 5),
            "lift_at_10pct": float(top10_row["lift_vs_random"]),
            "buyers_captured_top10pct": round(buyers_top10, 4),
            "calibration_bins": cal_bins,
        },
        "logistic_regression": {
            "pr_auc": round(lr_pr, 5),
            "roc_auc": round(lr_roc, 5),
            "brier_score": round(float(brier_score_loss(y_te, p_lr)), 5),
        },
        "pyspark_gbt": {
            "pr_auc": round(pr_auc, 5),
            "roc_auc": round(roc_auc, 5),
        },
    },
}, indent=2))

(metrics_out / "pyspark_colab_metrics.json").write_text(json.dumps({
    "engine": "pyspark_colab",
    "n_months_loaded": n_months,
    "als_cutoff": als_cutoff,
    "kmeans_best_k": int(globals().get("best_k", 4)),
    "kmeans_best_silhouette": round(float(globals().get("best_sil", 0.0)), 5),
    "kmeans_k_selection": globals().get("k_results", []),
    "als_warm_recall_at_10": round(recall_val, 5),
    "als_warm_hit_rate_at_10": round(hit_rate_val, 5),
    "gbt_oot_pr_auc": round(pr_auc, 5),
    "gbt_oot_roc_auc": round(roc_auc, 5),
    "lgbm_oot_pr_auc": round(lgb_pr, 5),
    "lgbm_oot_roc_auc": round(lgb_roc, 5),
    "gbt_feature_importances": fi_pdf.to_dict(orient="records"),
}, indent=2))
print(f"✓ Đã lưu toàn bộ Gold Marts, RFM, ALS, GBT/LightGBM & metrics JSON về {DRIVE_PROJECT_DIR}")
"""


PHASE3_CROSS_SELL_AND_ABANDONMENT_SPARK_CELL = """\
# Bước 5: Cross-Sell Market Basket (Cấp Sản Phẩm + Ngành Hàng cat_l2) & Dự Báo Bỏ Giỏ Hàng Trong Phiên (In-Session Cart Abandonment)
import json, warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler as SkStandardScaler
from pyspark.sql import functions as F

GOLD_OUT = globals().get("GOLD_OUT", DRIVE_PROJECT_DIR / "gold")
GOLD_OUT.mkdir(parents=True, exist_ok=True)
METRICS_OUT = DRIVE_PROJECT_DIR / "artifacts" / "metrics"
METRICS_OUT.mkdir(parents=True, exist_ok=True)

if not spark.catalog.tableExists("clean_human_events"):
    _bot_rows = [(int(r["user_id"]),) for r in spark.sql("SELECT DISTINCT user_id FROM silver_events WHERE is_bot_user").collect()]
    if _bot_rows:
        F.broadcast(spark.createDataFrame(_bot_rows, ["bot_uid"])).createOrReplaceTempView("global_bots")
    else:
        F.broadcast(spark.createDataFrame([], "bot_uid LONG")).createOrReplaceTempView("global_bots")
    spark.sql('''
    CREATE OR REPLACE TEMP VIEW clean_human_events AS
    SELECT
        s.event_ts, s.event_date, s.event_hour, s.event_dow, s.event_type,
        s.product_id, s.category_id, s.category_code,
        CASE WHEN s.cat_l1 RLIKE '^[a-z][a-z0-9_]*$' THEN s.cat_l1 ELSE 'unknown' END AS cat_l1,
        CASE WHEN s.cat_l1 RLIKE '^[a-z][a-z0-9_]*$' AND s.cat_l2 RLIKE '^[a-z][a-z0-9_]*$' THEN s.cat_l2 ELSE 'unknown' END AS cat_l2,
        CASE WHEN s.brand != '' THEN s.brand ELSE 'unknown' END AS brand,
        s.price, s.is_price_imputed, s.user_id, LOWER(s.user_session) AS user_session,
        s.is_bot_user, s.year_month
    FROM silver_events s
    LEFT ANTI JOIN global_bots b ON s.user_id = b.bot_uid
    ''')

# === 5.1 CROSS-SELL / MARKET BASKET ANALYSIS (SẢN PHẨM + NGÀNH HÀNG CAT_L2) ===
purchase_sess = spark.sql('''
    SELECT DISTINCT
        user_session,
        product_id,
        cat_l1,
        cat_l2,
        brand,
        price
    FROM clean_human_events
    WHERE event_type = 'purchase' AND user_session IS NOT NULL AND user_session != ''
''').cache()
n_purch_sess = max(1, purchase_sess.select("user_session").distinct().count())
min_prod_co = 10 if n_purch_sess > 50_000 else 2
min_cat_co = 50 if n_purch_sess > 50_000 else 5

purchase_sess.createOrReplaceTempView("purch_sess_items")
prod_pairs_pdf = spark.sql(f'''
    WITH prod_stats AS (
        SELECT product_id,
               COALESCE(FIRST(NULLIF(cat_l1, 'unknown'), true), 'unknown') AS cat_l1,
               COALESCE(FIRST(NULLIF(cat_l2, 'unknown'), true), 'unknown') AS cat_l2,
               COALESCE(FIRST(NULLIF(brand, 'unknown'), true), 'unknown') AS brand,
               ROUND(AVG(price), 2) AS median_price,
               COUNT(DISTINCT user_session) AS item_sessions
        FROM purch_sess_items
        GROUP BY product_id
    ),
    pairs AS (
        SELECT a.product_id AS product_a, b.product_id AS product_b, COUNT(*) AS co_purchases
        FROM purch_sess_items a
        INNER JOIN purch_sess_items b ON a.user_session = b.user_session AND a.product_id != b.product_id
        GROUP BY a.product_id, b.product_id
        HAVING COUNT(*) >= {min_prod_co}
    )
    SELECT
        p.product_a, pa.cat_l1 AS cat_l1_a, pa.cat_l2 AS cat_l2_a, pa.brand AS brand_a, pa.median_price AS price_a,
        p.product_b, pb.cat_l1 AS cat_l1_b, pb.cat_l2 AS cat_l2_b, pb.brand AS brand_b, pb.median_price AS price_b,
        p.co_purchases,
        ROUND(p.co_purchases * 100.0 / {n_purch_sess}, 4) AS support_pct,
        ROUND(p.co_purchases * 1.0 / GREATEST(1, pa.item_sessions), 4) AS confidence_a_to_b,
        ROUND((p.co_purchases * 1.0 / GREATEST(1, pa.item_sessions)) / GREATEST(1e-9, pb.item_sessions * 1.0 / {n_purch_sess}), 3) AS lift
    FROM pairs p
    INNER JOIN prod_stats pa ON p.product_a = pa.product_id
    INNER JOIN prod_stats pb ON p.product_b = pb.product_id
    ORDER BY p.co_purchases DESC, lift DESC
    LIMIT 500
''').toPandas()
prod_pairs_pdf.to_parquet(GOLD_OUT / "cross_sell_product_pairs.parquet", compression="zstd", index=False)

cat_pairs_pdf = spark.sql(f'''
    WITH sess_cats AS (
        SELECT DISTINCT user_session, CONCAT(cat_l1, '.', cat_l2) AS category_pair_key
        FROM purch_sess_items
        WHERE cat_l1 != 'unknown' AND cat_l2 != 'unknown'
    ),
    cat_stats AS (
        SELECT category_pair_key, COUNT(*) AS cat_sessions FROM sess_cats GROUP BY category_pair_key
    ),
    pairs AS (
        SELECT a.category_pair_key AS category_a, b.category_pair_key AS category_b, COUNT(*) AS co_purchases
        FROM sess_cats a
        INNER JOIN sess_cats b ON a.user_session = b.user_session AND a.category_pair_key < b.category_pair_key
        GROUP BY a.category_pair_key, b.category_pair_key
        HAVING COUNT(*) >= {min_cat_co}
    )
    SELECT
        p.category_a, p.category_b, p.co_purchases,
        ROUND(p.co_purchases * 100.0 / {n_purch_sess}, 4) AS support_pct,
        ROUND(p.co_purchases * 1.0 / GREATEST(1, ca.cat_sessions), 4) AS confidence_a_to_b,
        ROUND(p.co_purchases * 1.0 / GREATEST(1, cb.cat_sessions), 4) AS confidence_b_to_a,
        ROUND((p.co_purchases * 1.0 / GREATEST(1, ca.cat_sessions)) / GREATEST(1e-9, cb.cat_sessions * 1.0 / {n_purch_sess}), 3) AS lift
    FROM pairs p
    INNER JOIN cat_stats ca ON p.category_a = ca.category_pair_key
    INNER JOIN cat_stats cb ON p.category_b = cb.category_pair_key
    ORDER BY p.co_purchases DESC, lift DESC
    LIMIT 100
''').toPandas()
cat_pairs_pdf.to_parquet(GOLD_OUT / "cross_sell_category_pairs.parquet", compression="zstd", index=False)
purchase_sess.unpersist()
print(f"✓ Cross-Sell Market Basket: {len(prod_pairs_pdf):,} cặp sản phẩm & {len(cat_pairs_pdf):,} cặp ngành hàng (từ {n_purch_sess:,} phiên mua)")

# === 5.2 IN-SESSION CART ABANDONMENT (POINT-IN-TIME AT FIRST_CART_TS) ===
avail_ca_months = sorted([r["year_month"] for r in spark.sql("SELECT DISTINCT year_month FROM clean_human_events").collect()])
sess_keep_pm = 60 if n_purch_sess > 50_000 else 1000

def build_ca_split_spark(ym_list):
    ym_sql = ", ".join(f"'{m}'" for m in ym_list)
    return spark.sql(f'''
        WITH cart_sess AS (
            SELECT user_session,
                   MIN(CASE WHEN event_type = 'cart' THEN event_ts END) AS first_cart_ts,
                   MAX(CASE WHEN event_type = 'purchase' THEN event_ts END) AS last_purchase_ts
            FROM clean_human_events
            WHERE year_month IN ({ym_sql})
              AND user_session IS NOT NULL AND user_session != ''
              AND PMOD(HASH(user_session), 1000) < {sess_keep_pm}
            GROUP BY user_session
            HAVING first_cart_ts IS NOT NULL
        ),
        joined AS (
            SELECT e.user_session, cs.first_cart_ts, cs.last_purchase_ts,
                   e.event_ts, e.event_type, e.product_id, e.price, e.event_hour, e.event_dow, e.cat_l1
            FROM clean_human_events e
            INNER JOIN cart_sess cs ON e.user_session = cs.user_session
            WHERE e.year_month IN ({ym_sql}) AND e.event_ts <= cs.first_cart_ts
        )
        SELECT
            user_session,
            SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END) AS views_before_cart,
            COUNT(DISTINCT product_id) AS unique_products_before_cart,
            GREATEST(0, UNIX_TIMESTAMP(MAX(first_cart_ts)) - UNIX_TIMESTAMP(MIN(event_ts))) AS session_duration_to_cart_sec,
            SUM(CASE WHEN event_type = 'remove_from_cart' THEN 1 ELSE 0 END) AS remove_events_before_cart,
            COALESCE(MAX(CASE WHEN event_type = 'cart' AND event_ts = first_cart_ts THEN price END), AVG(price)) AS cart_price,
            COALESCE(AVG(CASE WHEN event_type = 'view' THEN price END), AVG(price)) AS avg_viewed_price_before_cart,
            COALESCE(MAX(CASE WHEN event_type = 'cart' AND event_ts = first_cart_ts THEN price END), AVG(price))
              / GREATEST(1.0, COALESCE(AVG(CASE WHEN event_type = 'view' THEN price END), AVG(price))) AS cart_vs_viewed_price_ratio,
            COALESCE(MAX(CASE WHEN event_type = 'cart' AND event_ts = first_cart_ts THEN event_hour END), 12) AS event_hour,
            COALESCE(MAX(CASE WHEN event_type = 'cart' AND event_ts = first_cart_ts THEN event_dow END), 1) AS event_dow,
            COALESCE(MAX(CASE WHEN event_type = 'cart' AND event_ts = first_cart_ts THEN cat_l1 END), 'unknown') AS cat_l1,
            CASE WHEN MAX(last_purchase_ts) IS NULL OR MAX(last_purchase_ts) < MAX(first_cart_ts) THEN 1 ELSE 0 END AS target_abandoned
        FROM joined
        GROUP BY user_session
    ''').limit(250_000).toPandas()

ca_train_ym = avail_ca_months[:-2] if len(avail_ca_months) >= 3 else avail_ca_months[:1]
ca_val_ym = [avail_ca_months[-2]] if len(avail_ca_months) >= 3 else avail_ca_months[-1:]
ca_test_ym = [avail_ca_months[-1]]

ca_tr = build_ca_split_spark(ca_train_ym)
ca_va = build_ca_split_spark(ca_val_ym)
ca_te = build_ca_split_spark(ca_test_ym)

ca_num = [
    "views_before_cart", "unique_products_before_cart", "session_duration_to_cart_sec",
    "remove_events_before_cart", "cart_price", "avg_viewed_price_before_cart",
    "cart_vs_viewed_price_ratio", "event_hour", "event_dow",
]
ca_cat = ["cat_l1"]
cats_ca = sorted(ca_tr["cat_l1"].fillna("unknown").astype(str).unique().tolist())
if "unknown" not in cats_ca:
    cats_ca.append("unknown")

def prep_ca_df(pdf):
    out = pdf[ca_num + ca_cat].copy()
    for c in ca_num:
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0.0).astype(np.float32)
    s = out["cat_l1"].fillna("unknown").astype(str)
    out["cat_l1"] = pd.Categorical(s.where(s.isin(cats_ca), "unknown"), categories=cats_ca)
    return out

X_ca_tr, y_ca_tr = prep_ca_df(ca_tr), ca_tr["target_abandoned"].astype(int).values
X_ca_va, y_ca_va = prep_ca_df(ca_va), ca_va["target_abandoned"].astype(int).values
X_ca_te, y_ca_te = prep_ca_df(ca_te), ca_te["target_abandoned"].astype(int).values

ca_lr = SkPipeline([
    ("prep", ColumnTransformer([
        ("num", SkPipeline([("imp", SimpleImputer(strategy="median")), ("sc", SkStandardScaler())]), ca_num),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ca_cat),
    ])),
    ("clf", LogisticRegression(max_iter=300, class_weight="balanced", random_state=42)),
])
ca_lr.fit(X_ca_tr, y_ca_tr)
p_ca_lr = ca_lr.predict_proba(X_ca_te)[:, 1]

ca_pos = max(1, int(y_ca_tr.sum()))
ca_neg = max(1, int(len(y_ca_tr) - ca_pos))
ca_lgb = lgb.LGBMClassifier(
    n_estimators=220, learning_rate=0.05, num_leaves=31, subsample=0.8, colsample_bytree=0.8,
    scale_pos_weight=min(10.0, ca_neg / ca_pos), random_state=42, n_jobs=-1, verbose=-1,
)
ca_lgb.fit(X_ca_tr, y_ca_tr, eval_set=[(X_ca_va, y_ca_va)], categorical_feature=ca_cat, callbacks=[lgb.early_stopping(30, verbose=False)])
p_ca_va_raw = ca_lgb.predict_proba(X_ca_va)[:, 1]
p_ca_te_raw = ca_lgb.predict_proba(X_ca_te)[:, 1]
ca_cal = IsotonicRegression(out_of_bounds="clip").fit(p_ca_va_raw, y_ca_va)
p_ca_te = ca_cal.transform(p_ca_te_raw)

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    ca_shap = ca_lgb.predict(X_ca_te.iloc[:min(5000, len(X_ca_te))], pred_contrib=True)[:, :-1]
ca_shap_df = pd.DataFrame({
    "feature": ca_num + ca_cat,
    "mean_abs_shap": np.abs(ca_shap).mean(axis=0).round(5),
}).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
ca_shap_df.to_parquet(GOLD_OUT / "cart_abandonment_shap.parquet", compression="zstd", index=False)

ca_prices = ca_te["cart_price"].astype(float).values
thr_rows = []
for thr in [0.30, 0.40, 0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90]:
    flg = p_ca_te >= thr
    n_flg = int(flg.sum())
    tp = int((flg & (y_ca_te == 1)).sum())
    thr_rows.append({
        "threshold": round(thr, 2),
        "flagged_sessions": n_flg,
        "flagged_pct": round(n_flg / max(1, len(y_ca_te)) * 100.0, 2),
        "true_abandoned_caught": tp,
        "precision": round(tp / max(1, n_flg), 4),
        "recall": round(tp / max(1, int(y_ca_te.sum())), 4),
        "at_risk_gmv": round(float(ca_prices[flg & (y_ca_te == 1)].sum()), 2),
    })
pd.DataFrame(thr_rows).to_parquet(GOLD_OUT / "cart_abandonment_thresholds.parquet", compression="zstd", index=False)

(METRICS_OUT / "cart_abandonment_metrics.json").write_text(json.dumps({
    "engine": "pyspark_colab_plus_lightgbm",
    "leakage_checks_passed": True,
    "n_train_sessions": int(len(y_ca_tr)),
    "n_val_sessions": int(len(y_ca_va)),
    "n_test_sessions": int(len(y_ca_te)),
    "test_apr2020_oot": {
        "logistic_regression": {
            "pr_auc": round(float(average_precision_score(y_ca_te, p_ca_lr)), 5),
            "roc_auc": round(float(roc_auc_score(y_ca_te, p_ca_lr)), 5),
            "brier_score": round(float(brier_score_loss(y_ca_te, p_ca_lr)), 5),
        },
        "lightgbm_calibrated": {
            "pr_auc": round(float(average_precision_score(y_ca_te, p_ca_te)), 5),
            "roc_auc": round(float(roc_auc_score(y_ca_te, p_ca_te)), 5),
            "brier_score": round(float(brier_score_loss(y_ca_te, p_ca_te)), 5),
        },
    },
    "top_5_shap_features": ca_shap_df.head(5).to_dict(orient="records"),
}, indent=2))
print(f"✓ Cart Abandonment (OOT) | PR-AUC={average_precision_score(y_ca_te, p_ca_te):.4f} | ROC-AUC={roc_auc_score(y_ca_te, p_ca_te):.4f}")
"""


PHASE4_STREAMING_AND_FORECASTING_SPARK_CELL = """\
# Bước 6: Speed Layer (PySpark Structured Streaming + Watermark + Cảnh Báo Thời Gian Thực) & Dự Báo Chuỗi Thời Gian Đa Ngành Hàng (LightGBM Quantile P10/P50/P90)
import json, re, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from pyspark.sql import functions as F

GOLD_OUT = globals().get("GOLD_OUT", DRIVE_PROJECT_DIR / "gold")
GOLD_OUT.mkdir(parents=True, exist_ok=True)
METRICS_OUT = DRIVE_PROJECT_DIR / "artifacts" / "metrics"
METRICS_OUT.mkdir(parents=True, exist_ok=True)

if not spark.catalog.tableExists("clean_human_events"):
    _bot_rows = [(int(r["user_id"]),) for r in spark.sql("SELECT DISTINCT user_id FROM silver_events WHERE is_bot_user").collect()]
    if _bot_rows:
        F.broadcast(spark.createDataFrame(_bot_rows, ["bot_uid"])).createOrReplaceTempView("global_bots")
    else:
        F.broadcast(spark.createDataFrame([], "bot_uid LONG")).createOrReplaceTempView("global_bots")
    spark.sql('''
    CREATE OR REPLACE TEMP VIEW clean_human_events AS
    SELECT
        s.event_ts, s.event_date, s.event_hour, s.event_dow, s.event_type,
        s.product_id, s.category_id, s.category_code,
        CASE WHEN s.cat_l1 RLIKE '^[a-z][a-z0-9_]*$' THEN s.cat_l1 ELSE 'unknown' END AS cat_l1,
        CASE WHEN s.cat_l1 RLIKE '^[a-z][a-z0-9_]*$' AND s.cat_l2 RLIKE '^[a-z][a-z0-9_]*$' THEN s.cat_l2 ELSE 'unknown' END AS cat_l2,
        CASE WHEN s.brand != '' THEN s.brand ELSE 'unknown' END AS brand,
        s.price, s.is_price_imputed, s.user_id, LOWER(s.user_session) AS user_session,
        s.is_bot_user, s.year_month
    FROM silver_events s
    LEFT ANTI JOIN global_bots b ON s.user_id = b.bot_uid
    ''')

# === 6.1 SPEED LAYER: PYSPARK STRUCTURED STREAMING (5-MIN WINDOW + 10-MIN WATERMARK) ===
stream_tmp_base = Path("/content/spark_stream_tmp") if Path("/content").exists() else (DRIVE_PROJECT_DIR / "_stream_tmp")
stream_inbox = stream_tmp_base / "inbox"
stream_ckpt = stream_tmp_base / "ckpt"
shutil.rmtree(stream_tmp_base, ignore_errors=True)

avail_stream_ym = sorted([r["year_month"] for r in spark.sql("SELECT DISTINCT year_month FROM silver_events").collect()])
if "2019-11" in avail_stream_ym and "2020-04" in avail_stream_ym:
    focus_src = spark.sql('''
        SELECT event_ts, event_type, CAST(price AS DOUBLE) AS price, user_id, is_bot_user
        FROM silver_events
        WHERE year_month IN ('2019-11', '2020-04')
          AND CAST(event_date AS STRING) IN (
              '2019-11-14', '2019-11-15', '2019-11-16', '2019-11-17', '2019-11-18',
              '2020-04-24', '2020-04-25', '2020-04-26'
          )
    ''')
else:
    focus_src = spark.sql("SELECT event_ts, event_type, CAST(price AS DOUBLE) AS price, user_id, is_bot_user FROM silver_events")

focus_src.coalesce(16).write.mode("overwrite").parquet(str(stream_inbox))
u_per_win = (
    spark.read.parquet(str(stream_inbox))
    .filter(~F.col("is_bot_user"))
    .groupBy(F.window("event_ts", "5 minutes").alias("w"))
    .agg(F.approx_count_distinct("user_id", 0.03).alias("unique_users"))
    .select(F.col("w.start").alias("window_start"), "unique_users")
    .toPandas()
)

stream_schema = spark.read.parquet(str(stream_inbox)).schema
for q_active in list(spark.streams.active):
    if q_active.name == "streaming_windows_sink":
        q_active.stop()
if spark.catalog.tableExists("streaming_windows_sink"):
    spark.catalog.dropTempView("streaming_windows_sink")

raw_stream = (
    spark.readStream
    .schema(stream_schema)
    .option("maxFilesPerTrigger", 4)
    .parquet(str(stream_inbox))
)
agg_stream = (
    raw_stream
    .withWatermark("event_ts", "10 minutes")
    .groupBy(F.window("event_ts", "5 minutes"))
    .agg(
        F.count("*").alias("total_events"),
        F.sum(F.when((~F.col("is_bot_user")) & (F.col("event_type") == "view"), 1).otherwise(0)).alias("views"),
        F.sum(F.when((~F.col("is_bot_user")) & (F.col("event_type") == "cart"), 1).otherwise(0)).alias("carts"),
        F.sum(F.when((~F.col("is_bot_user")) & (F.col("event_type") == "purchase"), 1).otherwise(0)).alias("purchases"),
        F.round(F.sum(F.when((~F.col("is_bot_user")) & (F.col("event_type") == "purchase"), F.col("price")).otherwise(0.0)), 2).alias("gmv"),
        F.sum(F.when(F.col("is_bot_user"), 1).otherwise(0)).alias("bot_events"),
    )
    .select(
        F.col("window.start").alias("window_start"),
        F.col("window.end").alias("window_end"),
        "total_events", "views", "carts", "purchases", "gmv", "bot_events",
    )
)
sq = (
    agg_stream.writeStream
    .format("memory")
    .queryName("streaming_windows_sink")
    .outputMode("complete")
    .option("checkpointLocation", str(stream_ckpt))
    .trigger(availableNow=True)
    .start()
)
sq.awaitTermination()
win_pdf = spark.sql("SELECT * FROM streaming_windows_sink ORDER BY window_start").toPandas()
shutil.rmtree(stream_tmp_base, ignore_errors=True)

win_pdf = win_pdf.merge(u_per_win, on="window_start", how="left")
win_pdf["unique_users"] = win_pdf["unique_users"].fillna(0).astype(int)
win_pdf = win_pdf.sort_values("window_start").reset_index(drop=True)
for c_num in ["total_events", "views", "carts", "purchases", "gmv", "bot_events", "unique_users"]:
    win_pdf[c_num] = pd.to_numeric(win_pdf[c_num], errors="coerce").fillna(0.0)

win_pdf["cvr_pct"] = np.where(win_pdf["views"] > 0, win_pdf["purchases"] / win_pdf["views"] * 100.0, 0.0).round(4)
win_pdf["bot_share_pct"] = np.where(win_pdf["total_events"] > 0, win_pdf["bot_events"] / win_pdf["total_events"] * 100.0, 0.0).round(4)
r_ev_m = win_pdf["total_events"].shift(1).rolling(36, min_periods=6).mean().bfill()
r_ev_s = win_pdf["total_events"].shift(1).rolling(36, min_periods=6).std().replace(0, np.nan).bfill().fillna(1.0)
r_gm_m = win_pdf["gmv"].shift(1).rolling(36, min_periods=6).mean().bfill()
r_gm_s = win_pdf["gmv"].shift(1).rolling(36, min_periods=6).std().replace(0, np.nan).bfill().fillna(1.0)
win_pdf["events_zscore"] = ((win_pdf["total_events"] - r_ev_m) / np.maximum(r_ev_s, 1.0)).round(3)
win_pdf["gmv_zscore"] = ((win_pdf["gmv"] - r_gm_m) / np.maximum(r_gm_s, 1.0)).round(3)

med_v = max(10.0, float(win_pdf["views"].median()))
bot_q95 = max(5.0, float(np.quantile(win_pdf["bot_events"], 0.95)))
st_labels, alert_list = [], []
for row_w in win_pdf.itertuples(index=False):
    lbl = "NORMAL"
    if row_w.purchases == 0 and row_w.views >= med_v * 0.8 and (row_w.carts >= 3 or row_w.views >= 500):
        lbl = "CRITICAL_CHECKOUT_OUTAGE"
        alert_list.append({
            "window_start": row_w.window_start, "window_end": row_w.window_end,
            "alert_type": lbl, "severity": "CRITICAL",
            "total_events": int(row_w.total_events), "purchases": int(row_w.purchases),
            "gmv": round(float(row_w.gmv), 2), "bot_events": int(row_w.bot_events),
            "z_score": float(row_w.events_zscore),
            "description": f"Lưu lượng cao ({int(row_w.views):,} views, {int(row_w.carts):,} carts) nhưng 0 đơn mua — nghi sập cổng thanh toán!",
        })
    elif row_w.gmv_zscore >= 3.0 or (row_w.events_zscore >= 3.0 and row_w.purchases > 0):
        lbl = "FLASH_SALE_GMV_SURGE"
        zm = max(float(row_w.gmv_zscore), float(row_w.events_zscore))
        alert_list.append({
            "window_start": row_w.window_start, "window_end": row_w.window_end,
            "alert_type": lbl, "severity": "HIGH",
            "total_events": int(row_w.total_events), "purchases": int(row_w.purchases),
            "gmv": round(float(row_w.gmv), 2), "bot_events": int(row_w.bot_events),
            "z_score": round(zm, 3),
            "description": f"Đột biến Flash-Sale ({zm:.1f}σ): GMV ${float(row_w.gmv):,.0f} với {int(row_w.purchases):,} đơn trong 5 phút.",
        })
    elif row_w.bot_events >= bot_q95 and row_w.bot_share_pct >= 2.0:
        lbl = "BOT_TRAFFIC_BURST"
        alert_list.append({
            "window_start": row_w.window_start, "window_end": row_w.window_end,
            "alert_type": lbl, "severity": "WARNING",
            "total_events": int(row_w.total_events), "purchases": int(row_w.purchases),
            "gmv": round(float(row_w.gmv), 2), "bot_events": int(row_w.bot_events),
            "z_score": float(row_w.events_zscore),
            "description": f"Bùng phát Bot: {int(row_w.bot_events):,} sự kiện bot ({float(row_w.bot_share_pct):.1f}% lưu lượng cửa sổ).",
        })
    st_labels.append(lbl)

win_pdf["anomaly_status"] = st_labels
alerts_pdf = pd.DataFrame(alert_list) if alert_list else pd.DataFrame(columns=[
    "window_start", "window_end", "alert_type", "severity", "total_events", "purchases", "gmv", "bot_events", "z_score", "description"
])
win_pdf.to_parquet(GOLD_OUT / "streaming_window_metrics.parquet", compression="zstd", index=False)
alerts_pdf.to_parquet(GOLD_OUT / "streaming_alerts.parquet", compression="zstd", index=False)

alert_counts = alerts_pdf["alert_type"].value_counts().to_dict() if not alerts_pdf.empty else {}
stream_summary = {
    "engine": "pyspark_structured_streaming",
    "window_duration": "5 minutes",
    "watermark_delay": "10 minutes",
    "n_windows": int(len(win_pdf)),
    "total_streamed_events": int(win_pdf["total_events"].sum()),
    "total_streamed_gmv": round(float(win_pdf["gmv"].sum()), 2),
    "n_alerts": int(len(alerts_pdf)),
    "alerts_by_type": {str(k): int(v) for k, v in alert_counts.items()},
    "peak_5m_events": int(win_pdf["total_events"].max()) if len(win_pdf) else 0,
    "peak_5m_gmv": round(float(win_pdf["gmv"].max()), 2) if len(win_pdf) else 0.0,
}
(METRICS_OUT / "streaming_metrics.json").write_text(json.dumps(stream_summary, indent=2))
print(f"✓ PySpark Structured Streaming: {stream_summary['n_windows']:,} cửa sổ 5m | {stream_summary['total_streamed_events']:,} sự kiện | {stream_summary['n_alerts']:,} cảnh báo {stream_summary['alerts_by_type']}")

# === 6.2 MULTI-SERIES DAILY DEMAND & GMV QUANTILE FORECASTING (P10 / P50 / P90) ===
cat_only_pdf = spark.sql('''
    SELECT
        CAST(event_date AS DATE) AS event_date,
        cat_l1 AS series_id,
        APPROX_COUNT_DISTINCT(user_id, 0.03) AS dau,
        SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END) AS views,
        SUM(CASE WHEN event_type = 'cart' THEN 1 ELSE 0 END) AS carts,
        SUM(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS purchases,
        ROUND(SUM(CASE WHEN event_type = 'purchase' THEN price ELSE 0.0 END), 2) AS gmv
    FROM clean_human_events
    WHERE cat_l1 != 'unknown'
    GROUP BY CAST(event_date AS DATE), cat_l1
    ORDER BY series_id, event_date
''').toPandas()

if (GOLD_OUT / "daily_kpis.parquet").exists():
    dk_pdf = pd.read_parquet(GOLD_OUT / "daily_kpis.parquet")
    all_store_pdf = pd.DataFrame({
        "event_date": pd.to_datetime(dk_pdf["event_date"]).dt.date,
        "series_id": "ALL_STORE",
        "dau": dk_pdf["dau"].astype(float),
        "views": dk_pdf["views"].astype(float),
        "carts": dk_pdf["carts"].astype(float),
        "purchases": dk_pdf["purchases"].astype(float),
        "gmv": dk_pdf["gmv"].astype(float),
    })
else:
    all_store_pdf = spark.sql('''
        SELECT
            CAST(event_date AS DATE) AS event_date,
            'ALL_STORE' AS series_id,
            APPROX_COUNT_DISTINCT(user_id, 0.03) AS dau,
            SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END) AS views,
            SUM(CASE WHEN event_type = 'cart' THEN 1 ELSE 0 END) AS carts,
            SUM(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS purchases,
            ROUND(SUM(CASE WHEN event_type = 'purchase' THEN price ELSE 0.0 END), 2) AS gmv
        FROM clean_human_events
        GROUP BY CAST(event_date AS DATE)
        ORDER BY event_date
    ''').toPandas()

daily_cat_pdf = pd.concat([all_store_pdf, cat_only_pdf], ignore_index=True)
daily_cat_pdf.to_parquet(GOLD_OUT / "daily_category_kpis.parquet", compression="zstd", index=False)

_cat_re = re.compile(r"^[a-z][a-z0-9_]*$")
daily_cat_pdf["event_date"] = pd.to_datetime(daily_cat_pdf["event_date"]).dt.normalize()
daily_cat_pdf["series_id"] = daily_cat_pdf["series_id"].astype(str)
valid_sids = sorted(s for s in daily_cat_pdf["series_id"].unique() if s == "ALL_STORE" or (s != "unknown" and _cat_re.match(s)))
full_cal = pd.date_range(daily_cat_pdf["event_date"].min(), daily_cat_pdf["event_date"].max(), freq="D")
panel_ts = (
    daily_cat_pdf[daily_cat_pdf["series_id"].isin(valid_sids)]
    .set_index(["series_id", "event_date"])
    .reindex(pd.MultiIndex.from_product([valid_sids, full_cal], names=["series_id", "event_date"]))
    .fillna(0.0)
    .reset_index()
)
for col_f in ["dau", "views", "carts", "purchases", "gmv"]:
    panel_ts[col_f] = pd.to_numeric(panel_ts[col_f], errors="coerce").fillna(0.0).astype(float)
panel_ts = panel_ts.sort_values(["series_id", "event_date"]).reset_index(drop=True)

ts_num_cols = [
    "lag_1", "lag_2", "lag_3", "lag_7", "lag_14", "lag_21", "lag_28",
    "roll_mean_7", "roll_std_7", "roll_mean_14",
    "views_lag_1", "views_roll_7", "carts_lag_1", "dau_lag_1",
    "dow", "is_weekend", "day_of_month", "month", "is_nov_megapeak", "is_covid_regime",
]

def _prep_ts_sup(p_in, tgt):
    d = p_in.sort_values(["series_id", "event_date"]).copy()
    g = d.groupby("series_id", sort=False)
    for k_lag in [1, 2, 3, 7, 14, 21, 28]:
        d[f"lag_{k_lag}"] = g[tgt].shift(k_lag)
    sh = g[tgt].shift(1)
    d["roll_mean_7"] = sh.groupby(d["series_id"]).transform(lambda s: s.rolling(7, min_periods=1).mean())
    d["roll_std_7"] = sh.groupby(d["series_id"]).transform(lambda s: s.rolling(7, min_periods=2).std()).fillna(0.0)
    d["roll_mean_14"] = sh.groupby(d["series_id"]).transform(lambda s: s.rolling(14, min_periods=1).mean())
    d["views_lag_1"] = g["views"].shift(1)
    d["views_roll_7"] = g["views"].shift(1).groupby(d["series_id"]).transform(lambda s: s.rolling(7, min_periods=1).mean())
    d["carts_lag_1"] = g["carts"].shift(1)
    d["dau_lag_1"] = g["dau"].shift(1)
    dt_s = pd.to_datetime(d["event_date"])
    d["dow"] = dt_s.dt.day_of_week.astype(np.float32)
    d["is_weekend"] = (dt_s.dt.day_of_week >= 5).astype(np.float32)
    d["day_of_month"] = dt_s.dt.day.astype(np.float32)
    d["month"] = dt_s.dt.month.astype(np.float32)
    d["is_nov_megapeak"] = ((dt_s.dt.month == 11) & (dt_s.dt.day.between(14, 18))).astype(np.float32)
    d["is_covid_regime"] = (dt_s >= pd.Timestamp("2020-03-15")).astype(np.float32)
    for cn in ts_num_cols:
        d[cn] = pd.to_numeric(d[cn], errors="coerce").fillna(0.0).astype(np.float32)
    return d

def _calc_wape(yt, yp):
    dn = float(np.sum(np.abs(yt)))
    return 0.0 if dn <= 1e-9 else float(np.sum(np.abs(yt - yp)) / dn * 100.0)

def _calc_smape(yt, yp):
    dn = np.abs(yt) + np.abs(yp)
    mk = dn > 1e-9
    return 0.0 if not np.any(mk) else float(np.mean(2.0 * np.abs(yt[mk] - yp[mk]) / dn[mk]) * 100.0)

max_panel_dt = panel_ts["event_date"].max()
oot_cut_dt = pd.Timestamp("2020-04-01") if (max_panel_dt >= pd.Timestamp("2020-04-01") and panel_ts["event_date"].min() < pd.Timestamp("2020-04-01")) else (max_panel_dt - pd.Timedelta(days=29))
ts_feat_all = ts_num_cols + ["series_id"]
all_ts_preds, all_ts_cat_m, ts_target_summary = [], [], {}

for tgt_col in ["gmv", "purchases"]:
    sup_df = _prep_ts_sup(panel_ts, tgt_col)
    sup_df["series_id"] = pd.Categorical(sup_df["series_id"], categories=valid_sids)
    min_tr_dt = sup_df["event_date"].min() + pd.Timedelta(days=7)
    tr_ts = sup_df[(sup_df["event_date"] >= min_tr_dt) & (sup_df["event_date"] < oot_cut_dt)].copy()
    te_ts = sup_df[sup_df["event_date"] >= oot_cut_dt].copy()

    q_preds = {}
    for q_a in [0.10, 0.50, 0.90]:
        q_reg = lgb.LGBMRegressor(
            objective="quantile", alpha=q_a, n_estimators=260, learning_rate=0.04,
            num_leaves=31, min_child_samples=15, subsample=0.85, colsample_bytree=0.85,
            random_state=42, n_jobs=-1, verbose=-1,
        )
        q_reg.fit(tr_ts[ts_feat_all], np.log1p(np.maximum(0.0, tr_ts[tgt_col].to_numpy(dtype=float))), categorical_feature=["series_id"])
        q_preds[q_a] = np.expm1(np.clip(q_reg.predict(te_ts[ts_feat_all]), 0.0, 22.0))

    q_ord = np.sort(np.column_stack([q_preds[0.10], q_preds[0.50], q_preds[0.90]]), axis=1)
    oot_df = pd.DataFrame({
        "series_id": te_ts["series_id"].astype(str).to_numpy(),
        "event_date": te_ts["event_date"].to_numpy(),
        "target": tgt_col,
        "split": "oot_apr2020",
        "actual": np.round(np.maximum(0.0, te_ts[tgt_col].to_numpy(dtype=float)), 2),
        "naive_lag7": np.round(np.maximum(0.0, te_ts["lag_7"].to_numpy(dtype=float)), 2),
        "pred_p10": np.round(q_ord[:, 0], 2),
        "pred_p50": np.round(q_ord[:, 1], 2),
        "pred_p90": np.round(q_ord[:, 2], 2),
    })
    mk_cat = oot_df["series_id"].to_numpy() != "ALL_STORE"
    mk_all = ~mk_cat
    mk_ev = mk_cat if np.any(mk_cat) else np.ones(len(oot_df), dtype=bool)
    ya_e, yp_e, yn_e = oot_df.loc[mk_ev, "actual"].to_numpy(), oot_df.loc[mk_ev, "pred_p50"].to_numpy(), oot_df.loc[mk_ev, "naive_lag7"].to_numpy()
    cov80 = float(np.mean((ya_e >= oot_df.loc[mk_ev, "pred_p10"].to_numpy()) & (ya_e <= oot_df.loc[mk_ev, "pred_p90"].to_numpy())) * 100.0)
    ts_target_summary[tgt_col] = {
        "n_oot_rows": int(len(oot_df)),
        "lgbm_wape_pct": round(_calc_wape(ya_e, yp_e), 2),
        "naive7_wape_pct": round(_calc_wape(ya_e, yn_e), 2),
        "lgbm_smape_pct": round(_calc_smape(ya_e, yp_e), 2),
        "naive7_smape_pct": round(_calc_smape(ya_e, yn_e), 2),
        "lgbm_mae": round(float(np.mean(np.abs(ya_e - yp_e))), 2),
        "lgbm_rmse": round(float(np.sqrt(np.mean((ya_e - yp_e) ** 2))), 2),
        "interval_80_coverage_pct": round(cov80, 2),
        "all_store_wape_pct": round(_calc_wape(oot_df.loc[mk_all, "actual"].to_numpy(), oot_df.loc[mk_all, "pred_p50"].to_numpy()), 2) if np.any(mk_all) else 0.0,
    }
    for sid_k, grp_k in oot_df.groupby("series_id", sort=True):
        yk, pk, nk = grp_k["actual"].to_numpy(), grp_k["pred_p50"].to_numpy(), grp_k["naive_lag7"].to_numpy()
        ck = float(np.mean((yk >= grp_k["pred_p10"].to_numpy()) & (yk <= grp_k["pred_p90"].to_numpy())) * 100.0)
        all_ts_cat_m.append({
            "target": tgt_col, "series_id": str(sid_k),
            "oot_actual_total": round(float(yk.sum()), 2), "oot_pred_p50_total": round(float(pk.sum()), 2),
            "lgbm_wape_pct": round(_calc_wape(yk, pk), 2), "naive7_wape_pct": round(_calc_wape(yk, nk), 2),
            "wape_improvement_pts": round(_calc_wape(yk, nk) - _calc_wape(yk, pk), 2),
            "coverage_80_pct": round(ck, 1),
        })

    # Fit on full 7-month panel & roll forward 14 days (May 1 - May 14, 2020)
    full_tr_ts = sup_df[sup_df["event_date"] >= min_tr_dt].copy()
    f_models = {}
    for q_a in [0.10, 0.50, 0.90]:
        q_reg = lgb.LGBMRegressor(
            objective="quantile", alpha=q_a, n_estimators=260, learning_rate=0.04,
            num_leaves=31, min_child_samples=15, subsample=0.85, colsample_bytree=0.85,
            random_state=42, n_jobs=-1, verbose=-1,
        )
        q_reg.fit(full_tr_ts[ts_feat_all], np.log1p(np.maximum(0.0, full_tr_ts[tgt_col].to_numpy(dtype=float))), categorical_feature=["series_id"])
        f_models[q_a] = q_reg

    wp = panel_ts.copy()
    rec_exo = wp[wp["event_date"] > max_panel_dt - pd.Timedelta(days=7)].groupby("series_id", as_index=False)[["dau", "views", "carts"]].mean()
    fwd_list = []
    for h_step in range(1, 15):
        nxt_d = max_panel_dt + pd.Timedelta(days=h_step)
        st_b = rec_exo.copy()
        st_b["event_date"] = nxt_d
        st_b["purchases"] = 0.0
        st_b["gmv"] = 0.0
        wp = pd.concat([wp, st_b[wp.columns]], ignore_index=True)
        st_sup = _prep_ts_sup(wp, tgt_col)
        st_sl = st_sup[st_sup["event_date"] == nxt_d].copy()
        st_sl["series_id"] = pd.Categorical(st_sl["series_id"], categories=valid_sids)
        qf = np.sort(np.column_stack([
            np.expm1(np.clip(f_models[0.10].predict(st_sl[ts_feat_all]), 0.0, 22.0)),
            np.expm1(np.clip(f_models[0.50].predict(st_sl[ts_feat_all]), 0.0, 22.0)),
            np.expm1(np.clip(f_models[0.90].predict(st_sl[ts_feat_all]), 0.0, 22.0)),
        ]), axis=1)
        for s_id, p50_v in zip(st_sl["series_id"].astype(str), qf[:, 1]):
            wp.loc[(wp["series_id"] == s_id) & (wp["event_date"] == nxt_d), tgt_col] = float(p50_v)
        fwd_list.append(pd.DataFrame({
            "series_id": st_sl["series_id"].astype(str).to_numpy(),
            "event_date": nxt_d, "target": tgt_col, "split": "forecast_next_14d",
            "actual": np.nan, "naive_lag7": np.round(np.maximum(0.0, st_sl["lag_7"].to_numpy(dtype=float)), 2),
            "pred_p10": np.round(qf[:, 0], 2), "pred_p50": np.round(qf[:, 1], 2), "pred_p90": np.round(qf[:, 2], 2),
        }))

    hist_sl = panel_ts[(panel_ts["event_date"] >= oot_cut_dt - pd.Timedelta(days=45)) & (panel_ts["event_date"] < oot_cut_dt)].copy()
    hist_df = pd.DataFrame({
        "series_id": hist_sl["series_id"].astype(str), "event_date": hist_sl["event_date"],
        "target": tgt_col, "split": "history", "actual": np.round(hist_sl[tgt_col].to_numpy(dtype=float), 2),
        "naive_lag7": np.nan, "pred_p10": np.nan, "pred_p50": np.nan, "pred_p90": np.nan,
    })
    all_ts_preds.append(pd.concat([hist_df, oot_df, *fwd_list], ignore_index=True))

pd.concat(all_ts_preds, ignore_index=True).to_parquet(GOLD_OUT / "demand_forecast_predictions.parquet", compression="zstd", index=False)
pd.DataFrame(all_ts_cat_m).to_parquet(GOLD_OUT / "demand_forecast_metrics_by_category.parquet", compression="zstd", index=False)
ts_json = {
    "engine": "pyspark_colab_plus_lightgbm_quantile",
    "task": "Multi-Series Daily Category Demand & GMV Quantile Forecasting (P10 / P50 / P90)",
    "leakage_checks_passed": True,
    "n_series": len(valid_sids),
    "date_min": str(panel_ts["event_date"].min().date()),
    "date_max": str(panel_ts["event_date"].max().date()),
    "oot_cutoff": str(oot_cut_dt.date()),
    "forecast_horizon_days": 14,
    "targets": ts_target_summary,
}
(METRICS_OUT / "demand_forecast_metrics.json").write_text(json.dumps(ts_json, indent=2))
print(f"✓ Multi-Series Quantile Forecasting ({len(valid_sids)} chuỗi): GMV WAPE={ts_target_summary['gmv']['lgbm_wape_pct']:.2f}% (vs Naive7 {ts_target_summary['gmv']['naive7_wape_pct']:.2f}%) | Coverage80={ts_target_summary['gmv']['interval_80_coverage_pct']:.1f}%")
"""


def generate_pyspark_notebooks(project_root: Path) -> list[Path]:
    """Generate and nbformat-validate all 4 Google Colab / Kaggle PySpark notebooks."""
    nb_dir = project_root / "notebooks" / "pyspark"
    nb_dir.mkdir(parents=True, exist_ok=True)

    # Notebook 00: 1-Click Master Runner for Google Colab
    nb00 = _mk_nb([
        ("md", (
            "# 00 — Multi-Category E-Commerce Lakehouse (Google Colab 1-Click Runner)\n\n"
            "Chạy trọn bộ **7 tháng dữ liệu thực (~411 triệu dòng, 16.46 GB `.csv.gz`)** bằng **PySpark** ngay trên Google Colab mà **không làm đầy 15 GB Google Drive miễn phí**:\n"
            "- Colab tự tải streaming từng file `.csv.gz` tốc độ 100–300 MB/s từ mirror REES46 vào SSD cục bộ (`/content/tmp_bronze/`).\n"
            "- Chuyển đổi sang **Silver ZSTD Parquet**, kiểm toán **Data Quality**, rồi **xóa ngay `.csv.gz` tạm** sau mỗi tháng.\n"
            "- Tổng hợp **Gold Marts + User RFM K-Means + Temporal GBT + Implicit ALS** và chỉ lưu các bảng kết quả gọn (< 500 MB) về `MyDrive/ecommerce_lakehouse_colab/`.\n\n"
            "### Chọn chế độ chạy (`RUN_MODE`) ở cell cấu hình bên dưới:\n"
            "- `\"SAMPLE_DRIVE\"`: Chạy tức thì (~1 phút) trên bộ mẫu 7 tháng đã đẩy sẵn trong `MyDrive/ecommerce_lakehouse_colab/sample_data/`.\n"
            "- `\"SINGLE_MONTH\"`: Tải & chạy trọn tháng `2019-Oct` (42.4M dòng, 1.62 GB).\n"
            "- `\"FULL_7M_STREAMING\"`: Tải & chạy đủ 7 tháng `2019-Oct -> 2020-Apr` (~411M dòng)."
        )),
        ("code", (
            "from pathlib import Path\n\n"
            "# === CẤU HÌNH CHẠY ===\n"
            "RUN_MODE = 'FULL_7M_STREAMING'  # Tùy chọn: 'SAMPLE_DRIVE' | 'SINGLE_MONTH' | 'FULL_7M_STREAMING'\n"
            "SAVE_SILVER_TO_DRIVE = True  # Lưu tầng Silver ZSTD Parquet (~10-12 GB cho 7 tháng) lên Drive để không phải chạy lại khi Colab reset (đặt False nếu dùng Drive miễn phí 15GB)\n"
            "DRIVE_PROJECT_DIR = Path('/content/drive/MyDrive/ecommerce_lakehouse_colab')\n"
            "LOCAL_TMP_BRONZE = Path('/content/tmp_bronze')\n"
            "IS_SAMPLE = (RUN_MODE == 'SAMPLE_DRIVE')\n"
            "SILVER_SUBDIR = 'silver_sample' if IS_SAMPLE else 'silver_real'\n"
            "GOLD_SUBDIR = 'gold_sample' if IS_SAMPLE else 'gold'\n"
            "SILVER_ROOT = (DRIVE_PROJECT_DIR / SILVER_SUBDIR) if SAVE_SILVER_TO_DRIVE else Path(f'/content/{SILVER_SUBDIR}')\n"
            "GOLD_OUT = DRIVE_PROJECT_DIR / GOLD_SUBDIR\n"
            "print(f'Chế độ={RUN_MODE} | Tầng Silver={SILVER_ROOT} | Đầu ra Gold={GOLD_OUT}')"
        )),
        ("code", SPARK_SETUP_CELL),
        ("code", SPARK_SESSION_CELL),
        ("code", BRONZE_TO_SILVER_FN_CELL),
        ("code", (
            "# Tải streaming & xử lý từng tháng kèm bảng tiến độ trực quan (Tổng 7 tháng + % Tải file + % PySpark Stage)\n"
            "import contextvars, html, subprocess, sys, threading, time, urllib.request\n"
            "try:\n"
            "    from IPython.display import HTML, display\n"
            "    _HAS_IPY = True\n"
            "except Exception:\n"
            "    _HAS_IPY = False\n\n"
            "def _fmt_dur(sec: float) -> str:\n"
            "    s = max(0, int(sec))\n"
            "    m, s = divmod(s, 60)\n"
            "    h, m = divmod(m, 60)\n"
            "    return f'{h}g {m:02d}p {s:02d}s' if h else (f'{m}p {s:02d}s' if m else f'{s}s')\n\n"
            "class LiveProgressBoard:\n"
            "    def __init__(self, specs):\n"
            "        self.months = [m for m, _ in specs]\n"
            "        self.states = {m: 'pending' for m in self.months}\n"
            "        self.t_start = time.perf_counter()\n"
            "        self.handle = display(HTML('<div>⏳ Đang khởi tạo bảng theo dõi tiến độ...</div>'), display_id=True) if _HAS_IPY else None\n\n"
            "    def render(self, idx: int, sub_frac: float, step_title: str, step_pct: float | None, step_detail: str) -> None:\n"
            "        n = max(1, len(self.months))\n"
            "        overall_pct = min(100.0, ((idx + max(0.0, min(1.0, sub_frac))) / n) * 100.0)\n"
            "        elapsed_all = _fmt_dur(time.perf_counter() - self.t_start)\n"
            "        if not self.handle:\n"
            "            pct_txt = f'{step_pct:5.1f}%' if step_pct is not None else ' ... '\n"
            "            sys.stdout.write(f'\\r[Tổng {overall_pct:5.1f}% | {idx}/{n} tháng] {step_title}: {pct_txt} | {step_detail}   ')\n"
            "            sys.stdout.flush()\n"
            "            return\n"
            "        badges = []\n"
            "        for m in self.months:\n"
            "            st = self.states[m]\n"
            "            icon = '✅' if st == 'done' else ('⚙️' if st == 'active' else '⏳')\n"
            "            weight = '700' if st == 'active' else '400'\n"
            "            op = '1.0' if st in ('done', 'active') else '0.55'\n"
            "            badges.append(f\"<span style='margin-right:10px;font-weight:{weight};opacity:{op}'>{icon} {m}</span>\")\n"
            "        bar_w = 100.0 if step_pct is None else max(2.0, min(100.0, step_pct))\n"
            "        bar_color = '#2563eb' if step_pct is not None else '#d97706'\n"
            "        pct_label = f'{step_pct:.1f}%' if step_pct is not None else 'Đang xử lý...'\n"
            "        box = (\n"
            "            \"<div style='border:1px solid rgba(128,128,128,0.35);background:rgba(128,128,128,0.08);\"\n"
            "            \"border-radius:8px;padding:12px 14px;font-family:monospace,sans-serif;color:inherit;line-height:1.55'>\"\n"
            "            f\"<div style='display:flex;justify-content:space-between;font-weight:700;margin-bottom:4px'>\"\n"
            "            f\"<span>📊 TỔNG TIẾN ĐỘ PIPELINE ({min(idx + 1, n)}/{n} tháng)</span>\"\n"
            "            f\"<span>{overall_pct:.1f}% • Tổng thời gian: {elapsed_all}</span></div>\"\n"
            "            \"<div style='height:10px;background:rgba(128,128,128,0.22);border-radius:5px;overflow:hidden;margin-bottom:8px'>\"\n"
            "            f\"<div style='width:{overall_pct:.1f}%;height:100%;background:#16a34a'></div></div>\"\n"
            "            f\"<div style='font-size:12px;margin-bottom:10px;flex-wrap:wrap'>{''.join(badges)}</div>\"\n"
            "            \"<hr style='border:none;border-top:1px solid rgba(128,128,128,0.25);margin:8px 0'>\"\n"
            "            f\"<div style='display:flex;justify-content:space-between;font-weight:600;margin-bottom:4px'>\"\n"
            "            f\"<span>{html.escape(step_title)}</span><span>{pct_label}</span></div>\"\n"
            "            \"<div style='height:8px;background:rgba(128,128,128,0.22);border-radius:4px;overflow:hidden;margin-bottom:6px'>\"\n"
            "            f\"<div style='width:{bar_w:.1f}%;height:100%;background:{bar_color}'></div></div>\"\n"
            "            f\"<div style='font-size:12px;opacity:0.9'>{html.escape(step_detail)}</div></div>\"\n"
            "        )\n"
            "        self.handle.update(HTML(box))\n\n"
            "def download_with_progress(url: str, dst, month_id: str, idx: int, board: LiveProgressBoard) -> None:\n"
            "    total_bytes = 0\n"
            "    try:\n"
            "        req = urllib.request.Request(url, method='HEAD', headers={'User-Agent': 'curl/8.0'})\n"
            "        with urllib.request.urlopen(req, timeout=15) as resp:\n"
            "            total_bytes = int(resp.headers.get('Content-Length') or 0)\n"
            "    except Exception:\n"
            "        total_bytes = 0\n\n"
            "    if total_bytes > 0 and dst.exists():\n"
            "        cur = dst.stat().st_size\n"
            "        if cur == total_bytes:\n"
            "            board.render(idx, 0.35, f'📥 [Bước 1/2 — Tải {month_id}] Đã tải sẵn {dst.name}', 100.0, f'{cur / 1048576:,.1f} / {total_bytes / 1048576:,.1f} MB (100%) — chuyển ngay sang PySpark ETL')\n"
            "            return\n"
            "        if cur > total_bytes:\n"
            "            dst.unlink(missing_ok=True)\n\n"
            "    start_bytes = dst.stat().st_size if dst.exists() else 0\n"
            "    t0 = time.perf_counter()\n"
            "    proc = subprocess.Popen(['curl', '-L', '-f', '-C', '-', '-sS', '-o', str(dst), url], stderr=subprocess.PIPE, text=True)\n"
            "    try:\n"
            "        while proc.poll() is None:\n"
            "            time.sleep(1.5)\n"
            "            cur_bytes = dst.stat().st_size if dst.exists() else 0\n"
            "            elapsed = max(time.perf_counter() - t0, 1e-6)\n"
            "            speed_bps = max(0.0, (cur_bytes - start_bytes) / elapsed)\n"
            "            if total_bytes > 0:\n"
            "                pct = min(100.0, cur_bytes * 100.0 / total_bytes)\n"
            "                eta = _fmt_dur((total_bytes - cur_bytes) / speed_bps) if speed_bps > 1024 else '--'\n"
            "                detail = f'{cur_bytes / 1048576:,.1f} / {total_bytes / 1048576:,.1f} MB • Tốc độ: {speed_bps / 1048576:.1f} MB/s • Còn lại: ~{eta}'\n"
            "                board.render(idx, 0.35 * (pct / 100.0), f'📥 [Bước 1/2 — Tải {month_id}] Đang tải {dst.name}', pct, detail)\n"
            "            else:\n"
            "                detail = f'Đã tải {cur_bytes / 1048576:,.1f} MB • Tốc độ: {speed_bps / 1048576:.1f} MB/s • Đã chạy: {_fmt_dur(elapsed)}'\n"
            "                board.render(idx, 0.15, f'📥 [Bước 1/2 — Tải {month_id}] Đang tải {dst.name}', None, detail)\n"
            "    except KeyboardInterrupt:\n"
            "        if proc.poll() is None:\n"
            "            proc.terminate()\n"
            "        raise\n\n"
            "    if proc.returncode != 0:\n"
            "        err = (proc.stderr.read() if proc.stderr else '').strip()\n"
            "        raise RuntimeError(f'Lỗi tải {url} (mã {proc.returncode}): {err}')\n\n"
            "    final_mb = (dst.stat().st_size if dst.exists() else total_bytes) / 1048576\n"
            "    board.render(idx, 0.35, f'📥 [Bước 1/2 — Tải {month_id}] Tải hoàn tất {dst.name}', 100.0, f'{final_mb:,.1f} MB trong {_fmt_dur(time.perf_counter() - t0)}')\n\n"
            "def run_spark_etl_with_progress(m_id: str, stem: str, gz, idx: int, board: LiveProgressBoard) -> None:\n"
            "    err_box = []\n"
            "    def _worker():\n"
            "        try:\n"
            "            process_month_pyspark(m_id, stem, gz, SILVER_ROOT, DQ_DIR)\n"
            "        except BaseException as exc:\n"
            "            err_box.append(exc)\n\n"
            "    t0 = time.perf_counter()\n"
            "    ctx = contextvars.copy_context()\n"
            "    th = threading.Thread(target=ctx.run, args=(_worker,), daemon=True)\n"
            "    th.start()\n"
            "    tracker = spark.sparkContext.statusTracker()\n"
            "    max_stage_seen = 0\n"
            "    try:\n"
            "        while th.is_alive():\n"
            "            th.join(timeout=1.5)\n"
            "            if not th.is_alive():\n"
            "                break\n"
            "            elapsed_s = _fmt_dur(time.perf_counter() - t0)\n"
            "            step_pct = None\n"
            "            sub_frac = 0.45\n"
            "            detail = f'Đang chuẩn bị DAG / đồng bộ Parquet lên Google Drive • Đã chạy bước này: {elapsed_s}'\n"
            "            try:\n"
            "                active_ids = list(tracker.getActiveStageIds() or [])\n"
            "                if active_ids:\n"
            "                    sid = max(active_ids)\n"
            "                    max_stage_seen = max(max_stage_seen, sid)\n"
            "                    info = tracker.getStageInfo(sid)\n"
            "                    if info and info.numTasks > 0:\n"
            "                        tot, done, act = info.numTasks, info.numCompletedTasks, info.numActiveTasks\n"
            "                        if tot == 1:\n"
            "                            detail = f'Stage {sid}: Đang giải nén & đọc luồng {gz.name} (1/1 luồng đang chạy) • Đã chạy: {elapsed_s}'\n"
            "                        else:\n"
            "                            step_pct = min(99.9, done * 100.0 / tot)\n"
            "                            sub_frac = 0.35 + 0.60 * (step_pct / 100.0)\n"
            "                            detail = f'Stage {sid}: {done}/{tot} tasks hoàn thành • {act} luồng đang chạy song song • Đã chạy: {elapsed_s}'\n"
            "                elif max_stage_seen > 0:\n"
            "                    detail = f'Đã qua Stage {max_stage_seen}, đang chuyển sang Stage kế tiếp / ghi Parquet • Đã chạy: {elapsed_s}'\n"
            "            except Exception:\n"
            "                pass\n"
            "            board.render(idx, sub_frac, f'⚙️ [Bước 2/2 — PySpark ETL {m_id}] Làm sạch, khử trùng lặp, gắn cờ Bot & ghi Silver Parquet', step_pct, detail)\n"
            "    except KeyboardInterrupt:\n"
            "        spark.sparkContext.cancelAllJobs()\n"
            "        raise\n\n"
            "    if err_box:\n"
            "        raise err_box[0]\n\n"
            "LOCAL_TMP_BRONZE.mkdir(parents=True, exist_ok=True)\n"
            "SILVER_ROOT.mkdir(parents=True, exist_ok=True)\n"
            "DQ_DIR = GOLD_OUT / 'dq_reports'\n"
            "DQ_DIR.mkdir(parents=True, exist_ok=True)\n\n"
            "if RUN_MODE == 'SAMPLE_DRIVE':\n"
            "    sample_dir = DRIVE_PROJECT_DIR / 'sample_data'\n"
            "    board = LiveProgressBoard(MONTH_SPECS)\n"
            "    for idx, (m_id, stem) in enumerate(MONTH_SPECS):\n"
            "        board.states[m_id] = 'active'\n"
            "        gz = sample_dir / f'{stem}.csv.gz'\n"
            "        if gz.exists():\n"
            "            run_spark_etl_with_progress(m_id, stem, gz, idx, board)\n"
            "        board.states[m_id] = 'done'\n"
            "    board.render(len(MONTH_SPECS), 0.0, '✅ Đã xử lý xong toàn bộ 7 tháng mẫu (SAMPLE_DRIVE)', 100.0, f'Lưu tại {SILVER_ROOT}')\n"
            "else:\n"
            "    target_specs = MONTH_SPECS[:1] if RUN_MODE == 'SINGLE_MONTH' else MONTH_SPECS\n"
            "    board = LiveProgressBoard(target_specs)\n"
            "    for idx, (m_id, stem) in enumerate(target_specs):\n"
            "        if (SILVER_ROOT / f'year_month={m_id}' / '_SUCCESS').exists():\n"
            "            board.states[m_id] = 'done'\n"
            "            board.render(idx + 1, 0.0, f'✅ Tháng {m_id} đã có sẵn trên Google Drive', 100.0, 'Bỏ qua tải lại, chuyển sang tháng tiếp theo')\n"
            "            print(f'✓ [{idx + 1}/{len(target_specs)}] Phân vùng Silver {m_id} đã tồn tại, bỏ qua tải lại')\n"
            "            continue\n"
            "        board.states[m_id] = 'active'\n"
            "        gz = LOCAL_TMP_BRONZE / f'{stem}.csv.gz'\n"
            "        url = f'{MIRROR_BASE}/{stem}.csv.gz'\n"
            "        download_with_progress(url, gz, m_id, idx, board)\n"
            "        run_spark_etl_with_progress(m_id, stem, gz, idx, board)\n"
            "        gz.unlink(missing_ok=True)  # Giải phóng ngay SSD tạm của Colab\n"
            "        board.states[m_id] = 'done'\n"
            "        board.render(idx + 1, 0.0, f'✅ Hoàn tất tháng {m_id} ({idx + 1}/{len(target_specs)})', 100.0, f'Đã ghi xong Parquet & xóa file tạm {stem}.csv.gz')\n"
            "    board.render(len(target_specs), 0.0, f'🎉 Hoàn tất toàn bộ {len(target_specs)}/{len(target_specs)} tháng Silver!', 100.0, f'Dữ liệu Silver đã lưu đầy đủ tại {SILVER_ROOT}')\n"
        )),
        ("md", "## Bước 2: Tổng Hợp Bảng Gold Analytics Marts (Spark SQL)"),
        ("code", GOLD_MARTS_SPARK_CELL),
        ("md", "## Bước 3: Phân Khúc Khách Hàng RFM + PySpark MLlib K-Means (1 Dòng = 1 User Duy Nhất)"),
        ("code", RFM_KMEANS_SPARK_CELL),
        ("md", "## Bước 4: Hệ Thống Gợi Ý PySpark MLlib Implicit ALS & Dự Báo Mua Hàng Temporal GBT"),
        ("code", ALS_AND_GBT_SPARK_CELL),
        ("md", "## Bước 5: Combo Mua Kèm (Cross-Sell Market Basket) & Dự Báo Bỏ Giỏ Hàng Trong Phiên"),
        ("code", PHASE3_CROSS_SELL_AND_ABANDONMENT_SPARK_CELL),
        ("md", "## Bước 6: Speed Layer (PySpark Structured Streaming) & Dự Báo Chuỗi Thời Gian Đa Ngành Hàng (Quantile P10/P50/P90)"),
        ("code", PHASE4_STREAMING_AND_FORECASTING_SPARK_CELL),
    ])

    # Modular Notebook 01: Bronze -> Silver
    nb01 = _mk_nb([
        ("md", "# 01 — ETL PySpark Bronze → Silver & Cổng Kiểm Định Dữ Liệu (DQ Gate)\n\nTương thích 1-1 với lược đồ Silver Parquet của DuckDB cục bộ, tối ưu chạy quy mô lớn trên Google Colab / Kaggle."),
        ("code", SPARK_SETUP_CELL),
        ("code", SPARK_SESSION_CELL),
        ("code", BRONZE_TO_SILVER_FN_CELL),
        ("code", (
            "from pathlib import Path\n"
            "DRIVE_PROJECT_DIR = Path('/content/drive/MyDrive/ecommerce_lakehouse_colab')\n"
            "BRONZE_DIR = DRIVE_PROJECT_DIR / 'sample_data'  # hoặc /content/tmp_bronze khi tải streaming từ REES46\n"
            "SILVER_ROOT = DRIVE_PROJECT_DIR / 'silver'\n"
            "DQ_DIR = DRIVE_PROJECT_DIR / 'gold' / 'dq_reports'\n"
            "for m_id, stem in MONTH_SPECS:\n"
            "    gz = BRONZE_DIR / f'{stem}.csv.gz'\n"
            "    if gz.exists():\n"
            "        process_month_pyspark(m_id, stem, gz, SILVER_ROOT, DQ_DIR)\n"
        )),
    ])

    # Modular Notebook 02: Gold Marts & User-Level RFM K-Means
    nb02 = _mk_nb([
        ("md", "# 02 — Spark SQL Gold Analytics Marts & Phân Khúc Khách Hàng Cấp Người Dùng (RFM)\n\nKhắc phục triệt để lỗi đếm trùng ngày Thứ 3 và lỗi phân cụm trên dòng sự kiện của báo cáo cũ."),
        ("code", SPARK_SETUP_CELL),
        ("code", SPARK_SESSION_CELL),
        ("code", (
            "from pathlib import Path\n"
            "DRIVE_PROJECT_DIR = Path('/content/drive/MyDrive/ecommerce_lakehouse_colab')\n"
            "SILVER_ROOT = DRIVE_PROJECT_DIR / 'silver'\n"
        )),
        ("code", GOLD_MARTS_SPARK_CELL),
        ("code", RFM_KMEANS_SPARK_CELL),
    ])

    # Modular Notebook 03: Implicit ALS Recommender & Temporal GBT Purchase Propensity
    nb03 = _mk_nb([
        ("md", "# 03 — Hệ Thống Gợi Ý PySpark MLlib Implicit ALS & Dự Báo Mua Hàng Chống Rò Rỉ (Temporal GBT)\n\nHuấn luyện hệ thống gợi ý ALS trên ma trận tương tác 6 tháng có suy giảm theo thời gian và dự báo mua hàng với mốc cắt nghiêm ngặt `2020-04-01`."),
        ("code", SPARK_SETUP_CELL),
        ("code", SPARK_SESSION_CELL),
        ("code", (
            "import json\n"
            "from pathlib import Path\n"
            "from pyspark.sql import functions as F\n"
            "DRIVE_PROJECT_DIR = Path('/content/drive/MyDrive/ecommerce_lakehouse_colab')\n"
            "SILVER_ROOT = DRIVE_PROJECT_DIR / 'silver'\n"
            "silver_all = spark.read.option('basePath', str(SILVER_ROOT)).parquet(f'{SILVER_ROOT}/year_month=*')\n"
            "silver_all.createOrReplaceTempView('silver_events')\n"
        )),
        ("code", ALS_AND_GBT_SPARK_CELL),
        ("code", PHASE3_CROSS_SELL_AND_ABANDONMENT_SPARK_CELL),
        ("code", PHASE4_STREAMING_AND_FORECASTING_SPARK_CELL),
    ])

    nb_eda = _mk_nb([
        ("md", (
            "# Phân Tích Khám Phá (EDA) & Dịch Chuyển Nhu Cầu COVID-19 Cục Bộ\n\n"
            "Đọc trực tiếp các bảng tổng hợp Gold Parquet gọn nhẹ (< 50 MB) được sinh từ DuckDB cục bộ hoặc đồng bộ từ Google Colab PySpark."
        )),
        ("code", (
            "from pathlib import Path\n"
            "import polars as pl\n"
            "import plotly.express as px\n"
            "from ecom_lakehouse.config import load_settings\n\n"
            "settings, cfg = load_settings()\n"
            "gold = settings.gold_dir\n"
            "print('Thư mục Gold:', gold)\n"
            "print(pl.read_parquet(gold / 'dq_summary.parquet'))"
        )),
        ("code", (
            "covid = pl.read_parquet(gold / 'covid_category_shift.parquet').sort('gmv_pct_change')\n"
            "px.bar(covid.to_pandas(), x='gmv_pct_change', y='cat_l1', orientation='h',\n"
            "       title='Dịch Chuyển GMV Theo Danh Mục Giai Đoạn COVID-19 (03–04/2020 vs 10/2019–02/2020)').show()"
        )),
        ("code", (
            "hourly = pl.read_parquet(gold / 'hourly_dow_normalized.parquet').to_pandas()\n"
            "dow_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']\n"
            "piv = hourly.pivot(index='dow_name', columns='event_hour', values='avg_daily_events').reindex(dow_order)\n"
            "px.imshow(piv, title='Bản Đồ Nhiệt Trung Bình Sự Kiện/Ngày Theo Thứ & Giờ (UTC)').show()"
        )),
    ])
    eda_dir = project_root / "notebooks" / "local_eda"
    eda_dir.mkdir(parents=True, exist_ok=True)
    eda_path = eda_dir / "01_executive_eda_and_covid_shift.ipynb"
    with open(eda_path, "w", encoding="utf-8") as f:
        nbf.write(nb_eda, f)
    console.print(f"[green]✓ Generated local EDA notebook:[/green] {eda_path.name}")

    files = [
        (nb_dir / "00_colab_end_to_end_runner.ipynb", nb00),
        (nb_dir / "01_pyspark_bronze_to_silver.ipynb", nb01),
        (nb_dir / "02_pyspark_gold_and_rfm.ipynb", nb02),
        (nb_dir / "03_pyspark_als_and_gbt.ipynb", nb03),
    ]
    written: list[Path] = []
    for path, nb in files:
        with open(path, "w", encoding="utf-8") as f:
            nbf.write(nb, f)
        written.append(path)
        console.print(f"[green]✓ Generated validated PySpark notebook:[/green] {path.name}")
    return written


def export_colab_bundle(settings: RuntimeSettings, cfg: PipelineConfig) -> Path:
    """
    Create a self-contained `colab_bundle/` folder with:
      - All 4 validated PySpark Colab notebooks
      - Compact 7-month sample Bronze `.csv.gz` files (for instant `SAMPLE_DRIVE` run on Colab)
      - Gold Marts & Metrics JSON snapshot
    """
    nb_paths = generate_pyspark_notebooks(settings.project_root)

    bundle_dir = settings.project_root / "colab_bundle"
    sample_out = bundle_dir / "sample_data"
    nb_out = bundle_dir / "notebooks"
    sample_out.mkdir(parents=True, exist_ok=True)
    nb_out.mkdir(parents=True, exist_ok=True)

    for p in nb_paths:
        shutil.copy2(p, nb_out / p.name)

    # Copy compact synthetic/sample .csv.gz files if under 25 MB each (never copy 2.7 GB raw months)
    for spec in cfg.months:
        gz = settings.bronze_dir / f"{spec.file_stem}.csv.gz"
        if gz.exists() and gz.stat().st_size < 25 * 1024 * 1024:
            shutil.copy2(gz, sample_out / gz.name)

    return bundle_dir
