from __future__ import annotations

from pathlib import Path

from rich.console import Console

from ecom_lakehouse.config import PipelineConfig, RuntimeSettings, create_duckdb_connection

console = Console()


def silver_glob(settings: RuntimeSettings) -> str:
    return (settings.silver_dir / "year_month=*" / "*.parquet").as_posix()


def build_gold_marts(settings: RuntimeSettings, cfg: PipelineConfig) -> dict[str, Path]:
    """
    Aggregate partitioned Silver Parquet across all available months into compact
    Gold Analytics Marts (< 50 MB) for EDA, Portfolio README, and Streamlit Dashboard.
    """
    settings.ensure_dirs()
    silver_sql = silver_glob(settings)
    gold = settings.gold_dir
    outputs: dict[str, Path] = {}

    con = create_duckdb_connection(settings, cfg)
    try:
        # 1. Daily KPIs (non-bot human traffic)
        daily_path = gold / "daily_kpis.parquet"
        con.execute(
            f"""
            COPY (
                SELECT
                    event_date,
                    year_month,
                    COUNT(DISTINCT user_id) AS dau,
                    COUNT(DISTINCT user_session) AS sessions,
                    COUNT(*) AS total_events,
                    SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END) AS views,
                    SUM(CASE WHEN event_type = 'cart' THEN 1 ELSE 0 END) AS carts,
                    SUM(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS purchases,
                    ROUND(SUM(CASE WHEN event_type = 'purchase' THEN price ELSE 0.0 END), 2) AS gmv,
                    ROUND(AVG(CASE WHEN event_type = 'purchase' THEN price END), 2) AS aov,
                    ROUND(AVG(price), 2) AS avg_event_price,
                    ROUND(
                        SUM(CASE WHEN event_type = 'cart' THEN 1.0 ELSE 0.0 END)
                        / NULLIF(SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END), 0), 5
                    ) AS view_to_cart_rate,
                    ROUND(
                        SUM(CASE WHEN event_type = 'purchase' THEN 1.0 ELSE 0.0 END)
                        / NULLIF(SUM(CASE WHEN event_type = 'cart' THEN 1 ELSE 0 END), 0), 5
                    ) AS cart_to_purchase_rate,
                    ROUND(
                        SUM(CASE WHEN event_type = 'purchase' THEN 1.0 ELSE 0.0 END)
                        / NULLIF(SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END), 0), 5
                    ) AS overall_cvr
                FROM read_parquet('{silver_sql}', hive_partitioning=true)
                WHERE NOT is_bot_user
                GROUP BY event_date, year_month
                ORDER BY event_date
            ) TO '{daily_path.as_posix()}' (FORMAT PARQUET, COMPRESSION 'ZSTD');
            """
        )
        outputs["daily_kpis"] = daily_path

        # 2. Hourly & Day-of-Week NORMALIZED by exact number of calendar days
        # Fixes legacy bug where 8-day Oct 1-8 slice double-counted Tuesday!
        hourly_dow_path = gold / "hourly_dow_normalized.parquet"
        con.execute(
            f"""
            COPY (
                WITH distinct_dates AS (
                    SELECT DISTINCT event_date, event_dow
                    FROM read_parquet('{silver_sql}', hive_partitioning=true)
                    WHERE NOT is_bot_user
                ),
                date_hour_grid AS (
                    SELECT d.event_date, d.event_dow, CAST(h.event_hour AS TINYINT) AS event_hour
                    FROM distinct_dates d
                    CROSS JOIN (SELECT UNNEST(RANGE(0, 24)) AS event_hour) h
                ),
                per_date_hour AS (
                    SELECT
                        event_date,
                        event_dow,
                        event_hour,
                        COUNT(*) AS events,
                        SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END) AS views,
                        SUM(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS purchases,
                        SUM(CASE WHEN event_type = 'purchase' THEN price ELSE 0.0 END) AS gmv,
                        AVG(price) AS avg_price
                    FROM read_parquet('{silver_sql}', hive_partitioning=true)
                    WHERE NOT is_bot_user
                    GROUP BY event_date, event_dow, event_hour
                )
                SELECT
                    g.event_dow,
                    CASE g.event_dow
                        WHEN 1 THEN 'Monday'
                        WHEN 2 THEN 'Tuesday'
                        WHEN 3 THEN 'Wednesday'
                        WHEN 4 THEN 'Thursday'
                        WHEN 5 THEN 'Friday'
                        WHEN 6 THEN 'Saturday'
                        WHEN 7 THEN 'Sunday'
                    END AS dow_name,
                    g.event_hour,
                    COUNT(DISTINCT g.event_date) AS n_calendar_days,
                    ROUND(AVG(COALESCE(p.events, 0)), 2) AS avg_daily_events,
                    ROUND(AVG(COALESCE(p.views, 0)), 2) AS avg_daily_views,
                    ROUND(AVG(COALESCE(p.purchases, 0)), 2) AS avg_daily_purchases,
                    ROUND(AVG(COALESCE(p.gmv, 0.0)), 2) AS avg_daily_gmv,
                    ROUND(COALESCE(AVG(p.avg_price), 0.0), 2) AS avg_price
                FROM date_hour_grid g
                LEFT JOIN per_date_hour p
                  ON g.event_date = p.event_date AND g.event_hour = p.event_hour
                GROUP BY g.event_dow, g.event_hour
                ORDER BY g.event_dow, g.event_hour
            ) TO '{hourly_dow_path.as_posix()}' (FORMAT PARQUET, COMPRESSION 'ZSTD');
            """
        )
        outputs["hourly_dow_normalized"] = hourly_dow_path

        # 3. Category Monthly Trends & COVID-19 Demand Shift (Mar-Apr 2020 vs Oct-Feb baseline)
        cat_trends_path = gold / "category_monthly_trends.parquet"
        con.execute(
            f"""
            COPY (
                SELECT
                    year_month,
                    cat_l1,
                    cat_l2,
                    COUNT(*) AS events,
                    COUNT(DISTINCT user_id) AS unique_users,
                    SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END) AS views,
                    SUM(CASE WHEN event_type = 'cart' THEN 1 ELSE 0 END) AS carts,
                    SUM(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS purchases,
                    ROUND(SUM(CASE WHEN event_type = 'purchase' THEN price ELSE 0.0 END), 2) AS gmv,
                    ROUND(AVG(price), 2) AS avg_price,
                    ROUND(
                        SUM(CASE WHEN event_type = 'purchase' THEN 1.0 ELSE 0.0 END)
                        / NULLIF(SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END), 0), 5
                    ) AS cvr
                FROM read_parquet('{silver_sql}', hive_partitioning=true)
                WHERE NOT is_bot_user
                GROUP BY year_month, cat_l1, cat_l2
                ORDER BY year_month, gmv DESC
            ) TO '{cat_trends_path.as_posix()}' (FORMAT PARQUET, COMPRESSION 'ZSTD');
            """
        )
        outputs["category_monthly_trends"] = cat_trends_path

        covid_shift_path = gold / "covid_category_shift.parquet"
        con.execute(
            f"""
            COPY (
                WITH monthly_l1 AS (
                    SELECT
                        year_month,
                        cat_l1,
                        SUM(events) AS events,
                        SUM(purchases) AS purchases,
                        SUM(gmv) AS gmv
                    FROM read_parquet('{cat_trends_path.as_posix()}')
                    WHERE cat_l1 != 'unknown'
                    GROUP BY year_month, cat_l1
                ),
                split_periods AS (
                    SELECT
                        cat_l1,
                        CASE
                            WHEN year_month IN ('2020-03', '2020-04') THEN 'covid_mar_apr_2020'
                            ELSE 'pre_covid_oct_feb'
                        END AS period,
                        AVG(events) AS avg_monthly_events,
                        AVG(purchases) AS avg_monthly_purchases,
                        AVG(gmv) AS avg_monthly_gmv
                    FROM monthly_l1
                    GROUP BY cat_l1, period
                )
                SELECT
                    pre.cat_l1,
                    ROUND(pre.avg_monthly_events, 1) AS pre_covid_avg_events,
                    ROUND(COALESCE(cov.avg_monthly_events, 0), 1) AS covid_avg_events,
                    ROUND(
                        (COALESCE(cov.avg_monthly_events, 0) - pre.avg_monthly_events)
                        / NULLIF(pre.avg_monthly_events, 0) * 100.0, 2
                    ) AS events_pct_change,
                    ROUND(pre.avg_monthly_gmv, 2) AS pre_covid_avg_gmv,
                    ROUND(COALESCE(cov.avg_monthly_gmv, 0), 2) AS covid_avg_gmv,
                    ROUND(
                        (COALESCE(cov.avg_monthly_gmv, 0) - pre.avg_monthly_gmv)
                        / NULLIF(pre.avg_monthly_gmv, 0) * 100.0, 2
                    ) AS gmv_pct_change
                FROM split_periods pre
                LEFT JOIN split_periods cov
                  ON pre.cat_l1 = cov.cat_l1 AND cov.period = 'covid_mar_apr_2020'
                WHERE pre.period = 'pre_covid_oct_feb'
                ORDER BY gmv_pct_change DESC
            ) TO '{covid_shift_path.as_posix()}' (FORMAT PARQUET, COMPRESSION 'ZSTD');
            """
        )
        outputs["covid_category_shift"] = covid_shift_path

        # 4. Monthly Cohort Retention (Active Users & Repeat Buyers)
        cohort_path = gold / "cohort_retention.parquet"
        con.execute(
            f"""
            COPY (
                WITH user_months AS (
                    SELECT DISTINCT
                        user_id,
                        DATE_TRUNC('month', event_date) AS activity_month,
                        MAX(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS has_purchase
                    FROM read_parquet('{silver_sql}', hive_partitioning=true)
                    WHERE NOT is_bot_user
                    GROUP BY user_id, DATE_TRUNC('month', event_date)
                ),
                first_active AS (
                    SELECT user_id, MIN(activity_month) AS cohort_month
                    FROM user_months
                    GROUP BY user_id
                ),
                active_cohort AS (
                    SELECT
                        'active_users' AS cohort_type,
                        STRFTIME(f.cohort_month, '%Y-%m') AS cohort_month,
                        CAST(DATEDIFF('month', f.cohort_month, u.activity_month) AS INT) AS months_since_first,
                        COUNT(DISTINCT u.user_id) AS retained_users
                    FROM user_months u
                    JOIN first_active f ON u.user_id = f.user_id
                    GROUP BY 1, 2, 3
                ),
                first_buyer AS (
                    SELECT user_id, MIN(activity_month) AS cohort_month
                    FROM user_months
                    WHERE has_purchase = 1
                    GROUP BY user_id
                ),
                buyer_cohort AS (
                    SELECT
                        'repeat_buyers' AS cohort_type,
                        STRFTIME(f.cohort_month, '%Y-%m') AS cohort_month,
                        CAST(DATEDIFF('month', f.cohort_month, u.activity_month) AS INT) AS months_since_first,
                        COUNT(DISTINCT u.user_id) AS retained_users
                    FROM user_months u
                    JOIN first_buyer f ON u.user_id = f.user_id
                    WHERE u.has_purchase = 1
                    GROUP BY 1, 2, 3
                ),
                combined AS (
                    SELECT * FROM active_cohort
                    UNION ALL
                    SELECT * FROM buyer_cohort
                ),
                sizes AS (
                    SELECT cohort_type, cohort_month, retained_users AS cohort_size
                    FROM combined
                    WHERE months_since_first = 0
                )
                SELECT
                    c.cohort_type,
                    c.cohort_month,
                    c.months_since_first,
                    s.cohort_size,
                    c.retained_users,
                    ROUND(c.retained_users * 1.0 / NULLIF(s.cohort_size, 0), 5) AS retention_rate
                FROM combined c
                JOIN sizes s
                  ON c.cohort_type = s.cohort_type AND c.cohort_month = s.cohort_month
                ORDER BY c.cohort_type, c.cohort_month, c.months_since_first
            ) TO '{cohort_path.as_posix()}' (FORMAT PARQUET, COMPRESSION 'ZSTD');
            """
        )
        outputs["cohort_retention"] = cohort_path

        # 5. Funnel Summary (by Price Tier preserving luxury > $1000 & Human vs Bot)
        funnel_path = gold / "funnel_summary.parquet"
        con.execute(
            f"""
            COPY (
                SELECT
                    CASE WHEN is_bot_user THEN 'suspected_bot' ELSE 'human' END AS traffic_segment,
                    CASE
                        WHEN price < 50 THEN '1_under_50'
                        WHEN price < 150 THEN '2_50_to_150'
                        WHEN price < 500 THEN '3_150_to_500'
                        WHEN price < 1000 THEN '4_500_to_1000'
                        ELSE '5_luxury_1000_plus'
                    END AS price_tier,
                    COUNT(*) AS total_events,
                    COUNT(DISTINCT user_id) AS unique_users,
                    SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END) AS views,
                    SUM(CASE WHEN event_type = 'cart' THEN 1 ELSE 0 END) AS carts,
                    SUM(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS purchases,
                    ROUND(SUM(CASE WHEN event_type = 'purchase' THEN price ELSE 0.0 END), 2) AS gmv,
                    ROUND(
                        SUM(CASE WHEN event_type = 'purchase' THEN 1.0 ELSE 0.0 END)
                        / NULLIF(SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END), 0), 5
                    ) AS view_to_purchase_cvr
                FROM read_parquet('{silver_sql}', hive_partitioning=true)
                GROUP BY 1, 2
                ORDER BY 1, 2
            ) TO '{funnel_path.as_posix()}' (FORMAT PARQUET, COMPRESSION 'ZSTD');
            """
        )
        outputs["funnel_summary"] = funnel_path

        # 6. Brand Leaderboard & Compact Product Catalog (for Recommender + Streamlit)
        brand_path = gold / "brand_leaderboard.parquet"
        con.execute(
            f"""
            COPY (
                SELECT
                    brand,
                    COUNT(*) AS total_events,
                    COUNT(DISTINCT user_id) AS unique_users,
                    SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END) AS views,
                    SUM(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS purchases,
                    ROUND(SUM(CASE WHEN event_type = 'purchase' THEN price ELSE 0.0 END), 2) AS gmv,
                    ROUND(AVG(price), 2) AS avg_price,
                    ROUND(
                        SUM(CASE WHEN event_type = 'purchase' THEN 1.0 ELSE 0.0 END)
                        / NULLIF(SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END), 0), 5
                    ) AS cvr
                FROM read_parquet('{silver_sql}', hive_partitioning=true)
                WHERE NOT is_bot_user AND brand != 'unknown'
                GROUP BY brand
                ORDER BY gmv DESC
                LIMIT 100
            ) TO '{brand_path.as_posix()}' (FORMAT PARQUET, COMPRESSION 'ZSTD');
            """
        )
        outputs["brand_leaderboard"] = brand_path

        catalog_path = gold / "product_catalog.parquet"
        con.execute(
            f"""
            COPY (
                SELECT
                    product_id,
                    MODE(cat_l1) AS cat_l1,
                    MODE(cat_l2) AS cat_l2,
                    MODE(brand) AS brand,
                    ROUND(MEDIAN(price), 2) AS median_price,
                    SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END) AS total_views,
                    SUM(CASE WHEN event_type = 'cart' THEN 1 ELSE 0 END) AS total_carts,
                    SUM(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS total_purchases,
                    ROUND(SUM(CASE WHEN event_type = 'purchase' THEN price ELSE 0.0 END), 2) AS total_gmv
                FROM read_parquet('{silver_sql}', hive_partitioning=true)
                WHERE NOT is_bot_user
                GROUP BY product_id
            ) TO '{catalog_path.as_posix()}' (FORMAT PARQUET, COMPRESSION 'ZSTD');
            """
        )
        outputs["product_catalog"] = catalog_path
    finally:
        con.close()

    console.print(f"[green]✓ Built {len(outputs)} Gold Analytics Marts[/green] in {gold}")
    return outputs
