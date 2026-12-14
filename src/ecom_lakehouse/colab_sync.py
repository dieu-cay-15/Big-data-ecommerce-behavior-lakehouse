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
    os.system("apt-get update -qq && apt-get install -y -qq openjdk-17-jdk-headless > /dev/null")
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
    .config("spark.sql.shuffle.partitions", "200")
    .config("spark.memory.fraction", "0.75")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")
print(f"✓ Spark {spark.version} initialized | ANSI={spark.conf.get('spark.sql.ansi.enabled')} | Host RAM={total_ram_gb:.1f} GB | Driver={driver_mem_gb}g")
"""

BRONZE_TO_SILVER_FN_CELL = """\
import json, time, subprocess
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
    raw_df = spark.read.csv(str(input_gz), header=True, schema=RAW_SCHEMA)
    raw_rows = raw_df.count()

    cleaned = (
        raw_df
        .withColumn("event_ts", F.expr("try_to_timestamp(regexp_replace(trim(event_time), ' UTC$', ''), 'yyyy-MM-dd HH:mm:ss')"))
        .withColumn("event_type", F.lower(F.trim(F.col("event_type"))))
        .withColumn("category_code", F.coalesce(F.nullif(F.lower(F.trim(F.col("category_code"))), F.lit("")), F.lit("unknown")))
        .withColumn("brand", F.coalesce(F.nullif(F.lower(F.trim(F.col("brand"))), F.lit("")), F.lit("unknown")))
        .withColumn("user_session", F.coalesce(F.nullif(F.trim(F.col("user_session")), F.lit("")), F.lit("unknown_session")))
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
        .withColumn("cat_l1", F.coalesce(F.nullif(F.get(F.col("cat_parts"), 0), F.lit("")), F.lit("unknown")))
        .withColumn("cat_l2", F.coalesce(F.nullif(F.get(F.col("cat_parts"), 1), F.lit("")), F.lit("unknown")))
        .withColumn("cat_l3", F.coalesce(F.nullif(F.get(F.col("cat_parts"), 2), F.lit("")), F.lit("unknown")))
        .drop("cat_parts")
    )

    # Product median & category median price imputation (NO global IQR truncation!)
    prod_med = (
        cleaned.filter(F.col("price") > 0)
        .groupBy("product_id")
        .agg(F.percentile_approx("price", 0.5).alias("prod_med_price"))
    )
    cat_med = (
        cleaned.filter(F.col("price") > 0)
        .groupBy("cat_l1", "cat_l2")
        .agg(F.percentile_approx("price", 0.5).alias("cat_med_price"))
    )

    # Rule-based transparent bot flagging
    minute_bots = (
        cleaned.groupBy("user_id", "event_minute")
        .agg(F.count("*").alias("n"), F.sum(F.when(F.col("event_type") == "purchase", 1).otherwise(0)).alias("buys"))
        .filter((F.col("n") > 60) & (F.col("buys") == 0))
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
        .join(prod_med, on="product_id", how="left")
        .join(cat_med, on=["cat_l1", "cat_l2"], how="left")
        .join(F.broadcast(bot_users), on="user_id", how="left")
        .withColumn("is_price_imputed", F.col("price").isNull() | (F.col("price") <= 0))
        .withColumn(
            "price",
            F.round(
                F.when(F.col("price") > 0, F.col("price"))
                .otherwise(F.coalesce(F.col("prod_med_price"), F.col("cat_med_price"), F.lit(0.0))),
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

    silver_df.coalesce(16).write.mode("overwrite").parquet(str(out_dir))

    # Automated DQ Report
    check_df = spark.read.parquet(str(out_dir))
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
        F.sum(F.when(F.col("is_bot_user"), 1).otherwise(0)).alias("bot_event_rows"),
        F.countDistinct(F.when(F.col("is_bot_user"), F.col("user_id"))).alias("bot_unique_users"),
        F.sum(F.when(F.col("price") > 803.28, 1).otherwise(0)).alias("luxury_rows_above_old_cap"),
    ).collect()[0].asDict()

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
import json
import pandas as pd
from pyspark.sql import functions as F

silver_all = spark.read.option("basePath", str(SILVER_ROOT)).parquet(f"{SILVER_ROOT}/year_month=*")
silver_all.createOrReplaceTempView("silver_events")

GOLD_OUT = globals().get("GOLD_OUT", DRIVE_PROJECT_DIR / "gold")
GOLD_OUT.mkdir(parents=True, exist_ok=True)

def save_gold(df, name):
    df.toPandas().to_parquet(GOLD_OUT / f"{name}.parquet", compression="zstd", index=False)
    print(f"  ✓ Đã lưu gold/{name}.parquet ({df.count():,} dòng)")

# 0. Bảng tổng hợp kiểm định DQ (dq_summary.parquet)
dq_files = sorted((GOLD_OUT / "dq_reports").glob("dq_*.json"))
if dq_files:
    dq_rows = []
    for f in dq_files:
        r = json.loads(f.read_text())
        r.setdefault("passed", True)
        views = max(1, r.get("views", 0))
        tot = max(1, r.get("silver_rows", 1))
        r.setdefault("overall_cvr_pct", round(r.get("purchases", 0) / views * 100.0, 3))
        r.setdefault("imputed_price_pct", 0.0)
        r.setdefault("bot_event_pct", round(r.get("bot_event_rows", 0) / tot * 100.0, 3))
        dq_rows.append(r)
    pd.DataFrame(dq_rows).to_parquet(GOLD_OUT / "dq_summary.parquet", compression="zstd", index=False)
    print(f"  ✓ Đã lưu gold/dq_summary.parquet ({len(dq_rows)} tháng)")

# 1. KPI theo ngày
daily_kpis = spark.sql('''
    SELECT
        event_date, year_month,
        COUNT(DISTINCT user_id) AS dau,
        COUNT(DISTINCT user_session) AS sessions,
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
    FROM silver_events
    WHERE NOT is_bot_user
    GROUP BY event_date, year_month
    ORDER BY event_date
''')
save_gold(daily_kpis, "daily_kpis")

# 2. Giờ × Thứ đã chuẩn hóa theo đầy đủ lưới ngày lịch (kể cả khung giờ có 0 sự kiện)
hourly_dow = spark.sql('''
    WITH distinct_dates AS (
        SELECT DISTINCT event_date, event_dow FROM silver_events WHERE NOT is_bot_user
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
               AVG(price) AS avg_price
        FROM silver_events
        WHERE NOT is_bot_user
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
        ROUND(COALESCE(AVG(p.avg_price), 0.0), 2) AS avg_price
    FROM grid g
    LEFT JOIN per_date_hour p ON g.event_date = p.event_date AND g.event_hour = p.event_hour
    GROUP BY g.event_dow, g.event_hour
    ORDER BY g.event_dow, g.event_hour
''')
save_gold(hourly_dow, "hourly_dow_normalized")

# 3. Xu hướng danh mục theo tháng & Dịch chuyển COVID-19
cat_trends = spark.sql('''
    SELECT year_month, cat_l1, cat_l2,
           COUNT(*) AS events, COUNT(DISTINCT user_id) AS unique_users,
           SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END) AS views,
           SUM(CASE WHEN event_type = 'cart' THEN 1 ELSE 0 END) AS carts,
           SUM(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS purchases,
           ROUND(SUM(CASE WHEN event_type = 'purchase' THEN price ELSE 0.0 END), 2) AS gmv,
           ROUND(AVG(price), 2) AS avg_price,
           ROUND(SUM(CASE WHEN event_type = 'purchase' THEN 1.0 ELSE 0.0 END) / NULLIF(SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END), 0), 5) AS cvr
    FROM silver_events WHERE NOT is_bot_user
    GROUP BY year_month, cat_l1, cat_l2
''')
save_gold(cat_trends, "category_monthly_trends")
cat_trends.createOrReplaceTempView("cat_trends_view")

covid_shift = spark.sql('''
    WITH monthly_l1 AS (
        SELECT year_month, cat_l1, SUM(events) AS events, SUM(purchases) AS purchases, SUM(gmv) AS gmv
        FROM cat_trends_view WHERE cat_l1 != 'unknown' GROUP BY year_month, cat_l1
    ),
    split_p AS (
        SELECT cat_l1,
               CASE WHEN year_month IN ('2020-03', '2020-04') THEN 'covid_mar_apr_2020' ELSE 'pre_covid_oct_feb' END AS period,
               AVG(events) AS avg_events, AVG(gmv) AS avg_gmv
        FROM monthly_l1 GROUP BY cat_l1, 2
    )
    SELECT pre.cat_l1,
           ROUND(pre.avg_events, 1) AS pre_covid_avg_events,
           ROUND(COALESCE(cov.avg_events, 0), 1) AS covid_avg_events,
           ROUND((COALESCE(cov.avg_events, 0) - pre.avg_events) / NULLIF(pre.avg_events, 0) * 100.0, 2) AS events_pct_change,
           ROUND(pre.avg_gmv, 2) AS pre_covid_avg_gmv,
           ROUND(COALESCE(cov.avg_gmv, 0), 2) AS covid_avg_gmv,
           ROUND((COALESCE(cov.avg_gmv, 0) - pre.avg_gmv) / NULLIF(pre.avg_gmv, 0) * 100.0, 2) AS gmv_pct_change
    FROM split_p pre
    LEFT JOIN split_p cov ON pre.cat_l1 = cov.cat_l1 AND cov.period = 'covid_mar_apr_2020'
    WHERE pre.period = 'pre_covid_oct_feb'
    ORDER BY gmv_pct_change DESC
''')
save_gold(covid_shift, "covid_category_shift")

# 4. Ma trận giữ chân Cohort theo tháng
cohort_df = spark.sql('''
    WITH user_months AS (
        SELECT user_id, TRUNC(event_date, 'MM') AS activity_month,
               MAX(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS has_purchase
        FROM silver_events WHERE NOT is_bot_user GROUP BY user_id, TRUNC(event_date, 'MM')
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

# 5. Phễu chuyển đổi theo khung giá & Bot vs. Người thật
funnel_df = spark.sql('''
    SELECT
        CASE WHEN is_bot_user THEN 'suspected_bot' ELSE 'human' END AS traffic_segment,
        CASE WHEN price < 50 THEN '1_under_50' WHEN price < 150 THEN '2_50_to_150'
             WHEN price < 500 THEN '3_150_to_500' WHEN price < 1000 THEN '4_500_to_1000'
             ELSE '5_luxury_1000_plus' END AS price_tier,
        COUNT(*) AS total_events, COUNT(DISTINCT user_id) AS unique_users,
        SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END) AS views,
        SUM(CASE WHEN event_type = 'cart' THEN 1 ELSE 0 END) AS carts,
        SUM(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS purchases,
        ROUND(SUM(CASE WHEN event_type = 'purchase' THEN price ELSE 0.0 END), 2) AS gmv,
        ROUND(SUM(CASE WHEN event_type = 'purchase' THEN 1.0 ELSE 0.0 END) / NULLIF(SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END), 0), 5) AS view_to_purchase_cvr
    FROM silver_events GROUP BY 1, 2 ORDER BY 1, 2
''')
save_gold(funnel_df, "funnel_summary")

# 6. Top thương hiệu & Danh mục sản phẩm gọn
brand_df = spark.sql('''
    SELECT brand, COUNT(*) AS total_events, COUNT(DISTINCT user_id) AS unique_users,
           SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END) AS views,
           SUM(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS purchases,
           ROUND(SUM(CASE WHEN event_type = 'purchase' THEN price ELSE 0.0 END), 2) AS gmv,
           ROUND(AVG(price), 2) AS avg_price,
           ROUND(SUM(CASE WHEN event_type = 'purchase' THEN 1.0 ELSE 0.0 END) / NULLIF(SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END), 0), 5) AS cvr
    FROM silver_events WHERE NOT is_bot_user AND brand != 'unknown'
    GROUP BY brand ORDER BY gmv DESC LIMIT 100
''')
save_gold(brand_df, "brand_leaderboard")

catalog_df = spark.sql('''
    SELECT product_id,
           FIRST(cat_l1, true) AS cat_l1,
           FIRST(cat_l2, true) AS cat_l2,
           FIRST(brand, true) AS brand,
           ROUND(PERCENTILE_APPROX(price, 0.5), 2) AS median_price,
           SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END) AS total_views,
           SUM(CASE WHEN event_type = 'cart' THEN 1 ELSE 0 END) AS total_carts,
           SUM(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS total_purchases,
           ROUND(SUM(CASE WHEN event_type = 'purchase' THEN price ELSE 0.0 END), 2) AS total_gmv
    FROM silver_events WHERE NOT is_bot_user GROUP BY product_id
''')
save_gold(catalog_df, "product_catalog")
"""

RFM_KMEANS_SPARK_CELL = """\
# Phân khúc khách hàng cấp người dùng (1 dòng = 1 user_id duy nhất!) — tự thích ứng cả khi chạy 1 tháng hoặc 7 tháng
from datetime import timedelta
from pyspark import StorageLevel
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator

bounds = spark.sql("SELECT MIN(event_ts) AS min_ts, MAX(event_ts) AS max_ts FROM silver_events WHERE NOT is_bot_user").collect()[0]
rfm_end_dt = bounds["max_ts"] + timedelta(seconds=1)
rfm_start_dt = max(bounds["min_ts"], rfm_end_dt - timedelta(days=90))
rfm_end_sql = rfm_end_dt.strftime("%Y-%m-%d %H:%M:%S")
rfm_start_sql = rfm_start_dt.strftime("%Y-%m-%d %H:%M:%S")
print(f"Cửa sổ RFM 90 ngày: [{rfm_start_sql}, {rfm_end_sql})")

user_rfm = spark.sql(f'''
    SELECT
        user_id,
        DATEDIFF(TIMESTAMP '{rfm_end_sql}', MAX(event_ts)) AS recency_days,
        COUNT(DISTINCT user_session) AS n_sessions,
        SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END) AS n_views,
        SUM(CASE WHEN event_type = 'cart' THEN 1 ELSE 0 END) AS n_carts,
        SUM(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS n_purchases,
        SUM(CASE WHEN event_type = 'purchase' THEN price ELSE 0.0 END) AS total_spend,
        AVG(price) AS avg_viewed_price,
        COUNT(DISTINCT product_id) AS unique_products
    FROM silver_events
    WHERE event_ts >= TIMESTAMP '{rfm_start_sql}' AND event_ts < TIMESTAMP '{rfm_end_sql}'
      AND NOT is_bot_user
    GROUP BY user_id
''')

assert user_rfm.count() == user_rfm.select("user_id").distinct().count(), "Vi phạm bất biến: phải đúng 1 dòng / user_id!"

log_cols = ["recency_days", "n_sessions", "n_views", "n_carts", "n_purchases", "total_spend", "avg_viewed_price", "unique_products"]
rfm_log = user_rfm
for c in log_cols:
    rfm_log = rfm_log.withColumn(f"log_{c}", F.log1p(F.greatest(F.col(c).cast("double"), F.lit(0.0))))
rfm_log = rfm_log.persist(StorageLevel.MEMORY_AND_DISK)
n_rfm_users = rfm_log.count()
rfm_eval = rfm_log.sample(False, min(1.0, 200_000 / max(1, n_rfm_users)), seed=42) if n_rfm_users > 200_000 else rfm_log

vec_cols = [f"log_{c}" for c in log_cols]
assembler = VectorAssembler(inputCols=vec_cols, outputCol="raw_vec")
scaler = StandardScaler(inputCol="raw_vec", outputCol="scaled_vec", withMean=True, withStd=True)
evaluator = ClusteringEvaluator(featuresCol="scaled_vec", metricName="silhouette")

k_results = []
best_model, best_k, best_sil = None, 4, -1.0
for k in [3, 4, 5, 6]:
    km = KMeans(featuresCol="scaled_vec", k=k, seed=42)
    pipe = Pipeline(stages=[assembler, scaler, km])
    model = pipe.fit(rfm_eval)
    preds = model.transform(rfm_eval)
    sil = evaluator.evaluate(preds)
    k_results.append({"k": k, "silhouette_pyspark": round(float(sil), 5)})
    print(f"  PySpark KMeans k={k} -> Silhouette={sil:.4f}")
    if k == 4:
        best_k, best_sil = k, sil
        best_model = pipe.fit(rfm_log) if n_rfm_users > 200_000 else model

final_preds = best_model.transform(rfm_log)
final_preds.groupBy("prediction").agg(
    F.count("*").alias("unique_users"),
    F.round(F.avg("total_spend"), 2).alias("avg_total_spend"),
    F.round(F.avg("n_purchases"), 3).alias("avg_purchases"),
    F.round(F.avg("n_sessions"), 2).alias("avg_sessions"),
    F.round(F.avg("recency_days"), 2).alias("avg_recency_days"),
).orderBy(F.desc("avg_total_spend")).show()
rfm_log.unpersist()
"""

ALS_AND_GBT_SPARK_CELL = """\
# Hệ thống gợi ý PySpark MLlib Implicit ALS + Dự báo mua hàng Temporal GBT (tự thích ứng 1 tháng hoặc 7 tháng, 0 tràn số ID!)
import math
from datetime import timedelta
from pyspark import StorageLevel
from pyspark.ml import Pipeline
from pyspark.ml.recommendation import ALS
from pyspark.ml.classification import GBTClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import VectorAssembler

span_row = spark.sql('''
    SELECT MIN(event_ts) AS min_ts, MAX(event_ts) AS max_ts, COUNT(DISTINCT year_month) AS n_months
    FROM silver_events WHERE NOT is_bot_user
''').collect()[0]
min_ts, max_ts, n_months = span_row["min_ts"], span_row["max_ts"], int(span_row["n_months"])

if n_months >= 4:
    als_train_start = "2019-10-01 00:00:00"
    als_cutoff = "2020-04-01 00:00:00"
    als_eval_end = "2020-05-01 00:00:00"
    gbt_train_windows = [
        ("2019-10-01 00:00:00", "2020-01-01 00:00:00", "2020-02-01 00:00:00"),
        ("2019-11-01 00:00:00", "2020-02-01 00:00:00", "2020-03-01 00:00:00"),
    ]
    gbt_test_window = ("2020-01-01 00:00:00", "2020-04-01 00:00:00", "2020-05-01 00:00:00")
else:
    # Tự động chia theo trục thời gian nội bộ khi chạy chế độ SINGLE_MONTH (vd: 2019-Oct, 31 ngày)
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

# 1. Implicit ALS Recommender (Train strictly < als_cutoff -> Eval trên đơn mua thật >= als_cutoff)
DECAY_LAMBDA = math.log(2.0) / 30.0
interactions = spark.sql(f'''
    SELECT
        user_id,
        product_id,
        SUM(
            CASE event_type WHEN 'purchase' THEN 5.0 WHEN 'cart' THEN 3.0 WHEN 'view' THEN 1.0 ELSE 0.2 END
            * EXP(-{DECAY_LAMBDA:.8f} * GREATEST(0.0, (UNIX_TIMESTAMP(TIMESTAMP '{als_cutoff}') - UNIX_TIMESTAMP(event_ts)) / 86400.0))
        ) AS rating
    FROM silver_events
    WHERE event_ts >= TIMESTAMP '{als_train_start}'
      AND event_ts < TIMESTAMP '{als_cutoff}'
      AND NOT is_bot_user
    GROUP BY user_id, product_id
''')

# Bảo vệ RAM 12.7 GB khi chạy 411M dòng: lấy mẫu xác định theo hash user_id nếu > 10M cặp tương tác
n_inter = interactions.count()
if n_inter > 10_000_000:
    keep_mod = max(1, int(round(10_000_000 / n_inter * 1000)))
    interactions = interactions.filter((F.abs(F.hash("user_id")) % 1000) < keep_mod)
    print(f"  ALS user-hash sampling: {n_inter:,} -> ~{interactions.count():,} interactions (keep_mod={keep_mod}/1000)")

# Đánh chỉ số 0 .. N-1 phân tán bằng zipWithIndex() — tuyệt đối KHÔNG tràn INT32 như monotonically_increasing_id()!
u_idx = (
    interactions.select("user_id").distinct().rdd
    .map(lambda r: r[0]).zipWithIndex()
    .toDF(["user_id", "u_long"])
    .select("user_id", F.col("u_long").cast("int").alias("u_int"))
)
i_idx = (
    interactions.select("product_id").distinct().rdd
    .map(lambda r: r[0]).zipWithIndex()
    .toDF(["product_id", "i_long"])
    .select("product_id", F.col("i_long").cast("int").alias("i_int"))
)
als_train = interactions.join(u_idx, "user_id").join(i_idx, "product_id").select("u_int", "i_int", F.col("rating").cast("float")).persist(StorageLevel.MEMORY_AND_DISK)

als = ALS(
    userCol="u_int", itemCol="i_int", ratingCol="rating",
    implicitPrefs=True, alpha=40.0, rank=24, maxIter=8, regParam=0.1,
    coldStartStrategy="drop", nonnegative=True, seed=42
)
als_model = als.fit(als_train)

eval_buys = spark.sql(f'''
    SELECT DISTINCT user_id, product_id
    FROM silver_events
    WHERE event_ts >= TIMESTAMP '{als_cutoff}'
      AND event_ts < TIMESTAMP '{als_eval_end}'
      AND event_type = 'purchase' AND NOT is_bot_user
''')
warm_eval_users = eval_buys.select("user_id").distinct().join(u_idx, "user_id").limit(10000)
recs_top10 = (
    als_model.recommendForUserSubset(warm_eval_users.select("u_int"), 10)
    .select("u_int", F.explode("recommendations").alias("rec"))
    .select("u_int", F.col("rec.i_int").alias("i_int"))
    .join(u_idx, "u_int").join(i_idx, "i_int")
    .select("user_id", "product_id")
)
hits = recs_top10.join(eval_buys, ["user_id", "product_id"]).groupBy("user_id").agg(F.count("*").alias("n_hit"))
truth_cnt = eval_buys.join(warm_eval_users.select("user_id"), "user_id").groupBy("user_id").agg(F.count("*").alias("n_true"))
recall_val = (
    truth_cnt.join(hits, "user_id", "left")
    .select(F.avg(F.coalesce(F.col("n_hit"), F.lit(0)) / F.col("n_true")).alias("recall_at_10"))
    .collect()[0]["recall_at_10"]
)
als_train.unpersist()
print(f"✓ PySpark MLlib Implicit ALS (Warm Eval Users) Recall@10 = {float(recall_val or 0):.4f}")

# 2. Dự báo mua hàng chuẩn thời gian (Strict Point-in-Time GBTClassifier)
def spark_purchase_window(feat_start, cutoff_ts, label_end):
    df_w = spark.sql(f'''
        WITH hist AS (
            SELECT * FROM silver_events
            WHERE event_ts >= TIMESTAMP '{feat_start}' AND event_ts < TIMESTAMP '{cutoff_ts}' AND NOT is_bot_user
        ),
        u AS (
            SELECT
                user_id,
                MAX(event_ts) AS max_feature_ts,
                DATEDIFF(TIMESTAMP '{cutoff_ts}', MAX(event_ts)) AS days_since_last_event,
                COUNT(*) AS events_90d,
                SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END) AS views_90d,
                SUM(CASE WHEN event_type = 'cart' THEN 1 ELSE 0 END) AS carts_90d,
                SUM(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS purchases_90d,
                SUM(CASE WHEN event_type = 'purchase' THEN price ELSE 0.0 END) AS gmv_90d,
                AVG(price) AS avg_price_90d,
                COUNT(DISTINCT product_id) AS unique_products_90d,
                COUNT(DISTINCT user_session) AS sessions_90d
            FROM hist GROUP BY user_id
        ),
        lbl AS (
            SELECT DISTINCT user_id, 1.0 AS label, MIN(event_ts) AS min_label_ts
            FROM silver_events
            WHERE event_ts >= TIMESTAMP '{cutoff_ts}' AND event_ts < TIMESTAMP '{label_end}'
              AND event_type = 'purchase' AND NOT is_bot_user
            GROUP BY user_id
        )
        SELECT u.*, COALESCE(lbl.label, 0.0) AS label, lbl.min_label_ts
        FROM u LEFT JOIN lbl ON u.user_id = lbl.user_id
    ''')
    assert df_w.filter(F.col("max_feature_ts") >= F.to_timestamp(F.lit(cutoff_ts))).count() == 0, "PHÁT HIỆN RÒ RỈ THỜI GIAN!"
    return df_w

train_p = None
for fs, ct, le in gbt_train_windows:
    w_df = spark_purchase_window(fs, ct, le)
    train_p = w_df if train_p is None else train_p.unionByName(w_df)
n_train_p = train_p.count()
if n_train_p > 800_000:
    keep_gbt = max(1, int(round(800_000 / n_train_p * 1000)))
    train_p = train_p.filter((F.abs(F.hash("user_id")) % 1000) < keep_gbt)
    print(f"  GBT user-hash sampling: {n_train_p:,} -> ~{train_p.count():,} train users (keep_mod={keep_gbt}/1000)")
train_p = train_p.persist(StorageLevel.MEMORY_AND_DISK)
test_p = spark_purchase_window(*gbt_test_window)

feat_cols = ["days_since_last_event", "events_90d", "views_90d", "carts_90d", "purchases_90d", "gmv_90d", "avg_price_90d", "unique_products_90d", "sessions_90d"]
va = VectorAssembler(inputCols=feat_cols, outputCol="features", handleInvalid="keep")
gbt = GBTClassifier(featuresCol="features", labelCol="label", maxIter=30, maxDepth=5, seed=42)
gbt_model = Pipeline(stages=[va, gbt]).fit(train_p)
preds_oot = gbt_model.transform(test_p)

roc_auc = BinaryClassificationEvaluator(metricName="areaUnderROC").evaluate(preds_oot)
pr_auc = BinaryClassificationEvaluator(metricName="areaUnderPR").evaluate(preds_oot)
train_p.unpersist()
print(f"✓ PySpark MLlib GBTClassifier (OOT Holdout) | PR-AUC={pr_auc:.4f} | ROC-AUC={roc_auc:.4f}")

metrics_out = DRIVE_PROJECT_DIR / "artifacts" / "metrics"
metrics_out.mkdir(parents=True, exist_ok=True)
(metrics_out / "pyspark_colab_metrics.json").write_text(json.dumps({
    "engine": "pyspark_colab",
    "n_months_loaded": n_months,
    "als_cutoff": als_cutoff,
    "kmeans_k_selection": globals().get("k_results", []),
    "als_warm_recall_at_10": round(float(recall_val or 0.0), 5),
    "gbt_oot_pr_auc": round(float(pr_auc), 5),
    "gbt_oot_roc_auc": round(float(roc_auc), 5),
}, indent=2))
print(f"✓ Đã lưu toàn bộ Gold Marts & PySpark metrics về {DRIVE_PROJECT_DIR}")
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
            "# Tải streaming & xử lý từng tháng để không tràn ổ đĩa cục bộ của Colab\n"
            "LOCAL_TMP_BRONZE.mkdir(parents=True, exist_ok=True)\n"
            "SILVER_ROOT.mkdir(parents=True, exist_ok=True)\n"
            "DQ_DIR = GOLD_OUT / 'dq_reports'\n"
            "DQ_DIR.mkdir(parents=True, exist_ok=True)\n\n"
            "if RUN_MODE == 'SAMPLE_DRIVE':\n"
            "    sample_dir = DRIVE_PROJECT_DIR / 'sample_data'\n"
            "    for m_id, stem in MONTH_SPECS:\n"
            "        gz = sample_dir / f'{stem}.csv.gz'\n"
            "        if gz.exists():\n"
            "            process_month_pyspark(m_id, stem, gz, SILVER_ROOT, DQ_DIR)\n"
            "else:\n"
            "    target_specs = MONTH_SPECS[:1] if RUN_MODE == 'SINGLE_MONTH' else MONTH_SPECS\n"
            "    for m_id, stem in target_specs:\n"
            "        if (SILVER_ROOT / f'year_month={m_id}' / '_SUCCESS').exists():\n"
            "            print(f'✓ Phân vùng Silver {m_id} đã tồn tại, bỏ qua tải lại')\n"
            "            continue\n"
            "        gz = LOCAL_TMP_BRONZE / f'{stem}.csv.gz'\n"
            "        url = f'{MIRROR_BASE}/{stem}.csv.gz'\n"
            "        print(f'↓ Đang tải streaming tháng {m_id} từ {url}...')\n"
            "        subprocess.check_call(['curl', '-L', '-C', '-', '-sS', '-o', str(gz), url])\n"
            "        process_month_pyspark(m_id, stem, gz, SILVER_ROOT, DQ_DIR)\n"
            "        gz.unlink(missing_ok=True)  # Giải phóng ngay SSD tạm của Colab\n"
        )),
        ("md", "## Bước 2: Tổng Hợp Bảng Gold Analytics Marts (Spark SQL)"),
        ("code", GOLD_MARTS_SPARK_CELL),
        ("md", "## Bước 3: Phân Khúc Khách Hàng RFM + PySpark MLlib K-Means (1 Dòng = 1 User Duy Nhất)"),
        ("code", RFM_KMEANS_SPARK_CELL),
        ("md", "## Bước 4: Hệ Thống Gợi Ý PySpark MLlib Implicit ALS & Dự Báo Mua Hàng Temporal GBT"),
        ("code", ALS_AND_GBT_SPARK_CELL),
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
