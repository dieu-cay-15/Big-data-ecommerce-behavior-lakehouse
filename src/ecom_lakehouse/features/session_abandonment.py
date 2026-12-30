from __future__ import annotations

from pathlib import Path

import duckdb
import polars as pl

from ecom_lakehouse.config import PipelineConfig, RuntimeSettings

SESSION_NUMERIC_FEATURES = [
    "views_before_cart",
    "unique_products_before_cart",
    "session_duration_to_cart_sec",
    "remove_events_before_cart",
    "cart_price",
    "avg_viewed_price_before_cart",
    "cart_vs_viewed_price_ratio",
    "event_hour",
    "event_dow",
]
SESSION_CATEGORICAL_FEATURES = ["cat_l1"]


def build_cart_abandonment_dataset(
    year_months: list[str],
    split_name: str,
    settings: RuntimeSettings,
    cfg: PipelineConfig,
    max_sessions: int = 200_000,
) -> Path:
    """
    Build strictly point-in-time In-Session Cart Abandonment features at `first_cart_ts`.
    Every feature aggregates ONLY events with `event_ts <= first_cart_ts` inside `user_session`.
    """
    settings.ensure_dirs()
    silver_glob = (settings.silver_dir / "year_month=*" / "*.parquet").as_posix()
    months_sql = ", ".join(f"'{m}'" for m in year_months)

    con = duckdb.connect()
    threads = settings.duckdb_threads or int(cfg.duckdb.get("threads", 4))
    mem_limit = settings.duckdb_memory_limit or str(cfg.duckdb.get("memory_limit", "4GB"))
    con.execute(f"SET threads = {threads};")
    con.execute(f"SET memory_limit = '{mem_limit}';")

    query = f"""
    WITH cart_sessions AS (
        SELECT
            user_session,
            ANY_VALUE(user_id) AS user_id,
            MIN(CASE WHEN event_type = 'cart' THEN event_ts END) AS first_cart_ts,
            MAX(CASE WHEN event_type = 'purchase' THEN event_ts END) AS last_purchase_ts
        FROM read_parquet('{silver_glob}', hive_partitioning=true)
        WHERE year_month IN ({months_sql})
          AND NOT is_bot_user
          AND user_session IS NOT NULL
          AND user_session != ''
        GROUP BY user_session
        HAVING first_cart_ts IS NOT NULL
        USING SAMPLE {int(max_sessions)} ROWS (reservoir, 42)
    ),
    joined AS (
        SELECT
            e.user_session,
            cs.user_id,
            cs.first_cart_ts,
            cs.last_purchase_ts,
            e.event_ts,
            e.event_type,
            e.product_id,
            e.price,
            e.event_hour,
            e.event_dow,
            e.cat_l1
        FROM read_parquet('{silver_glob}', hive_partitioning=true) e
        INNER JOIN cart_sessions cs ON e.user_session = cs.user_session
        WHERE e.year_month IN ({months_sql})
          AND NOT e.is_bot_user
          AND e.event_ts <= cs.first_cart_ts
    )
    SELECT
        user_session,
        ANY_VALUE(user_id) AS user_id,
        ANY_VALUE(first_cart_ts) AS first_cart_ts,
        MAX(event_ts) AS max_feature_ts,
        SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END) AS views_before_cart,
        COUNT(DISTINCT product_id) AS unique_products_before_cart,
        GREATEST(0, EPOCH(ANY_VALUE(first_cart_ts)) - EPOCH(MIN(event_ts))) AS session_duration_to_cart_sec,
        SUM(CASE WHEN event_type = 'remove_from_cart' THEN 1 ELSE 0 END) AS remove_events_before_cart,
        COALESCE(
            MAX(CASE WHEN event_type = 'cart' AND event_ts = first_cart_ts THEN price END),
            AVG(price)
        ) AS cart_price,
        COALESCE(AVG(CASE WHEN event_type = 'view' THEN price END), AVG(price)) AS avg_viewed_price_before_cart,
        COALESCE(
            MAX(CASE WHEN event_type = 'cart' AND event_ts = first_cart_ts THEN price END),
            AVG(price)
        ) / GREATEST(1.0, COALESCE(AVG(CASE WHEN event_type = 'view' THEN price END), AVG(price))) AS cart_vs_viewed_price_ratio,
        COALESCE(MAX(CASE WHEN event_type = 'cart' AND event_ts = first_cart_ts THEN event_hour END), 12) AS event_hour,
        COALESCE(MAX(CASE WHEN event_type = 'cart' AND event_ts = first_cart_ts THEN event_dow END), 1) AS event_dow,
        COALESCE(MAX(CASE WHEN event_type = 'cart' AND event_ts = first_cart_ts THEN cat_l1 END), 'unknown') AS cat_l1,
        CASE
            WHEN ANY_VALUE(last_purchase_ts) IS NULL OR ANY_VALUE(last_purchase_ts) < ANY_VALUE(first_cart_ts)
            THEN 1 ELSE 0
        END AS target_abandoned
    FROM joined
    GROUP BY user_session
    """
    df = pl.from_arrow(con.execute(query).to_arrow_table())
    con.close()

    out_path = settings.features_dir / f"cart_abandonment_{split_name}.parquet"
    df.write_parquet(out_path, compression="zstd")
    return out_path


def assert_no_session_leakage(df: pl.DataFrame, split_name: str) -> None:
    """Fail fast if any session feature includes an event strictly after first_cart_ts."""
    if df.is_empty():
        return
    leaks = df.filter(pl.col("max_feature_ts") > pl.col("first_cart_ts"))
    if leaks.height > 0:
        raise AssertionError(
            f"Session leakage detected in '{split_name}': {leaks.height} rows have max_feature_ts > first_cart_ts!"
        )
