from __future__ import annotations

import calendar
from datetime import datetime, timedelta
from pathlib import Path

from rich.console import Console

from ecom_lakehouse.analytics.gold_marts import silver_glob
from ecom_lakehouse.config import PipelineConfig, RuntimeSettings, create_duckdb_connection

console = Console()


def month_end_cutoff(month_id: str) -> tuple[str, str]:
    """Return (lookback_90d_start, exclusive_month_end_ts) for a YYYY-MM snapshot."""
    year, month = map(int, month_id.split("-"))
    n_days = calendar.monthrange(year, month)[1]
    end_dt = datetime(year, month, n_days, 23, 59, 59) + timedelta(seconds=1)
    start_dt = end_dt - timedelta(days=90)
    return start_dt.strftime("%Y-%m-%d %H:%M:%S"), end_dt.strftime("%Y-%m-%d %H:%M:%S")


def build_user_rfm_snapshot(
    snapshot_month: str,
    settings: RuntimeSettings,
    cfg: PipelineConfig,
) -> Path:
    """
    Build strictly USER-LEVEL RFM + Behavioral features (1 row = 1 unique non-bot user_id)
    over a 90-day lookback ending at snapshot_month.
    Fixes the legacy report bug that ran K-Means on 8.8M event rows and labeled it total_users.
    """
    settings.ensure_dirs()
    start_sql, end_sql = month_end_cutoff(snapshot_month)
    silver_sql = silver_glob(settings)
    out_path = settings.features_dir / f"user_rfm_{snapshot_month}.parquet"

    con = create_duckdb_connection(settings, cfg)
    try:
        con.execute(
            f"""
            COPY (
                WITH window_events AS (
                    SELECT *
                    FROM read_parquet('{silver_sql}', hive_partitioning=true)
                    WHERE event_ts >= TIMESTAMP '{start_sql}'
                      AND event_ts < TIMESTAMP '{end_sql}'
                      AND NOT is_bot_user
                ),
                user_top_cat AS (
                    SELECT
                        user_id,
                        cat_l1 AS top_cat_l1,
                        ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY COUNT(*) DESC, cat_l1 ASC) AS rn
                    FROM window_events
                    GROUP BY user_id, cat_l1
                )
                SELECT
                    e.user_id,
                    '{snapshot_month}' AS snapshot_month,
                    CAST(DATEDIFF('day', MAX(e.event_ts), TIMESTAMP '{end_sql}') AS DOUBLE) AS recency_days,
                    COUNT(*) AS total_events,
                    COUNT(DISTINCT e.user_session) AS n_sessions,
                    COUNT(DISTINCT e.event_date) AS active_days,
                    SUM(CASE WHEN e.event_type = 'view' THEN 1 ELSE 0 END) AS n_views,
                    SUM(CASE WHEN e.event_type = 'cart' THEN 1 ELSE 0 END) AS n_carts,
                    SUM(CASE WHEN e.event_type = 'purchase' THEN 1 ELSE 0 END) AS n_purchases,
                    ROUND(SUM(CASE WHEN e.event_type = 'purchase' THEN e.price ELSE 0.0 END), 2) AS total_spend,
                    ROUND(COALESCE(AVG(CASE WHEN e.event_type = 'purchase' THEN e.price END), 0.0), 2) AS avg_purchase_price,
                    ROUND(AVG(e.price), 2) AS avg_viewed_price,
                    ROUND(MAX(e.price), 2) AS max_price_viewed,
                    COUNT(DISTINCT e.product_id) AS unique_products,
                    COUNT(DISTINCT e.cat_l1) AS unique_cat_l1,
                    COUNT(DISTINCT e.brand) AS unique_brands,
                    ROUND(
                        SUM(CASE WHEN e.event_type = 'cart' THEN 1.0 ELSE 0.0 END)
                        / NULLIF(SUM(CASE WHEN e.event_type = 'view' THEN 1 ELSE 0 END), 0), 5
                    ) AS cart_to_view_ratio,
                    ROUND(
                        SUM(CASE WHEN e.event_type = 'purchase' THEN 1.0 ELSE 0.0 END)
                        / NULLIF(SUM(CASE WHEN e.event_type = 'view' THEN 1 ELSE 0 END), 0), 5
                    ) AS purchase_to_view_ratio,
                    ROUND(AVG(CASE WHEN e.event_dow IN (6, 7) THEN 1.0 ELSE 0.0 END), 4) AS weekend_share,
                    ROUND(AVG(CASE WHEN e.event_hour >= 18 OR e.event_hour < 6 THEN 1.0 ELSE 0.0 END), 4) AS evening_share,
                    COALESCE(tc.top_cat_l1, 'unknown') AS top_cat_l1
                FROM window_events e
                LEFT JOIN user_top_cat tc ON e.user_id = tc.user_id AND tc.rn = 1
                GROUP BY e.user_id, tc.top_cat_l1
            ) TO '{str(out_path).replace("\\", "/")}' (FORMAT PARQUET, COMPRESSION 'ZSTD');
            """
        )
        n_users = int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{str(out_path).replace('\\', '/')}')").fetchone()[0])
    finally:
        con.close()

    console.print(f"[green]✓ Built User RFM snapshot {snapshot_month}[/green]: {n_users:,} unique users -> {out_path.name}")
    return out_path
