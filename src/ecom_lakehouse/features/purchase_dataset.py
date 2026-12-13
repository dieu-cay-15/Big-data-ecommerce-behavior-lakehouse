from __future__ import annotations

from pathlib import Path

from rich.console import Console

from ecom_lakehouse.analytics.gold_marts import silver_glob
from ecom_lakehouse.config import PipelineConfig, RuntimeSettings, create_duckdb_connection
from ecom_lakehouse.features.temporal_windows import TemporalWindow

console = Console()

# Explicit feature list used by Purchase Propensity models (strictly pre-cutoff!)
PURCHASE_NUMERIC_FEATURES: list[str] = [
    "days_since_last_event",
    "days_since_last_cart",
    "days_since_last_purchase",
    "events_7d",
    "events_30d",
    "events_90d",
    "momentum_7d_30d",
    "views_30d",
    "carts_30d",
    "purchases_30d",
    "purchases_90d",
    "sessions_30d",
    "active_days_30d",
    "active_days_90d",
    "abandoned_carts_14d",
    "gmv_90d",
    "avg_price_viewed_30d",
    "std_price_viewed_30d",
    "max_price_viewed_90d",
    "unique_products_30d",
    "unique_brands_30d",
    "unique_cat_l1_90d",
    "cart_to_view_90d",
    "purchase_to_view_90d",
    "top_cat_l1_cvr_prior",
]

PURCHASE_CATEGORICAL_FEATURES: list[str] = ["top_cat_l1"]


def build_purchase_window_dataset(
    window: TemporalWindow,
    settings: RuntimeSettings,
    cfg: PipelineConfig,
    max_users: int | None = None,
) -> Path:
    """
    Build a strictly point-in-time feature + label dataset for Next-30-Day Purchase Propensity.
    All features (including category CVR priors) are computed strictly on event_ts < cutoff_ts.
    Labels are computed independently on cutoff_ts <= event_ts < label_end.
    Includes `max_feature_ts` and `min_label_ts` audit columns for automated leakage testing.
    """
    settings.ensure_dirs()
    silver_sql = silver_glob(settings)
    out_path = settings.features_dir / f"purchase_{window.name}.parquet"

    con = create_duckdb_connection(settings, cfg)
    try:
        # Optional deterministic user-hash sampling for large multi-million-user local runs
        user_count = int(
            con.execute(
                f"""
                SELECT COUNT(DISTINCT user_id)
                FROM read_parquet('{silver_sql}', hive_partitioning=true)
                WHERE event_ts >= TIMESTAMP '{window.feature_start_sql}'
                  AND event_ts < TIMESTAMP '{window.cutoff_sql}'
                  AND NOT is_bot_user
                """
            ).fetchone()[0]
        )
        sample_clause = ""
        if max_users is not None and user_count > max_users:
            mod_keep = max(1, int(round((max_users / user_count) * 10000)))
            sample_clause = f"AND (ABS(HASH(user_id)) % 10000) < {mod_keep}"

        con.execute(
            f"""
            COPY (
                WITH hist AS (
                    SELECT *
                    FROM read_parquet('{silver_sql}', hive_partitioning=true)
                    WHERE event_ts >= TIMESTAMP '{window.feature_start_sql}'
                      AND event_ts < TIMESTAMP '{window.cutoff_sql}'
                      AND NOT is_bot_user
                      {sample_clause}
                ),
                -- Historical category conversion rate prior (strictly < cutoff_ts)
                cat_priors AS (
                    SELECT
                        cat_l1,
                        SUM(CASE WHEN event_type = 'purchase' THEN 1.0 ELSE 0.0 END)
                        / NULLIF(SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END), 0) AS cat_cvr_prior
                    FROM hist
                    GROUP BY cat_l1
                ),
                user_top_cat AS (
                    SELECT
                        user_id,
                        cat_l1 AS top_cat_l1,
                        ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY COUNT(*) DESC, cat_l1 ASC) AS rn
                    FROM hist
                    GROUP BY user_id, cat_l1
                ),
                -- Abandoned carts in the last 14 days prior to cutoff
                recent_cart_products AS (
                    SELECT DISTINCT user_id, product_id
                    FROM hist
                    WHERE event_type = 'cart'
                      AND event_ts >= TIMESTAMP '{window.cutoff_sql}' - INTERVAL 14 DAY
                ),
                recent_bought_products AS (
                    SELECT DISTINCT user_id, product_id
                    FROM hist
                    WHERE event_type = 'purchase'
                      AND event_ts >= TIMESTAMP '{window.cutoff_sql}' - INTERVAL 14 DAY
                ),
                abandoned_14d AS (
                    SELECT c.user_id, COUNT(*) AS abandoned_carts_14d
                    FROM recent_cart_products c
                    LEFT JOIN recent_bought_products p
                      ON c.user_id = p.user_id AND c.product_id = p.product_id
                    WHERE p.product_id IS NULL
                    GROUP BY c.user_id
                ),
                user_agg AS (
                    SELECT
                        h.user_id,
                        '{window.name}' AS window_name,
                        TIMESTAMP '{window.cutoff_sql}' AS cutoff_ts,
                        MAX(h.event_ts) AS max_feature_ts,

                        CAST(DATEDIFF('hour', MAX(h.event_ts), TIMESTAMP '{window.cutoff_sql}') / 24.0 AS DOUBLE)
                            AS days_since_last_event,
                        COALESCE(
                            CAST(DATEDIFF('hour', MAX(CASE WHEN h.event_type = 'cart' THEN h.event_ts END), TIMESTAMP '{window.cutoff_sql}') / 24.0 AS DOUBLE),
                            999.0
                        ) AS days_since_last_cart,
                        COALESCE(
                            CAST(DATEDIFF('hour', MAX(CASE WHEN h.event_type = 'purchase' THEN h.event_ts END), TIMESTAMP '{window.cutoff_sql}') / 24.0 AS DOUBLE),
                            999.0
                        ) AS days_since_last_purchase,

                        SUM(CASE WHEN h.event_ts >= TIMESTAMP '{window.cutoff_sql}' - INTERVAL 7 DAY THEN 1 ELSE 0 END) AS events_7d,
                        SUM(CASE WHEN h.event_ts >= TIMESTAMP '{window.cutoff_sql}' - INTERVAL 30 DAY THEN 1 ELSE 0 END) AS events_30d,
                        COUNT(*) AS events_90d,
                        CAST(
                            SUM(CASE WHEN h.event_ts >= TIMESTAMP '{window.cutoff_sql}' - INTERVAL 7 DAY THEN 1.0 ELSE 0.0 END)
                            / (SUM(CASE WHEN h.event_ts >= TIMESTAMP '{window.cutoff_sql}' - INTERVAL 30 DAY THEN 1.0 ELSE 0.0 END) + 1.0)
                            AS DOUBLE
                        ) AS momentum_7d_30d,

                        SUM(CASE WHEN h.event_ts >= TIMESTAMP '{window.cutoff_sql}' - INTERVAL 30 DAY AND h.event_type = 'view' THEN 1 ELSE 0 END) AS views_30d,
                        SUM(CASE WHEN h.event_ts >= TIMESTAMP '{window.cutoff_sql}' - INTERVAL 30 DAY AND h.event_type = 'cart' THEN 1 ELSE 0 END) AS carts_30d,
                        SUM(CASE WHEN h.event_ts >= TIMESTAMP '{window.cutoff_sql}' - INTERVAL 30 DAY AND h.event_type = 'purchase' THEN 1 ELSE 0 END) AS purchases_30d,
                        SUM(CASE WHEN h.event_type = 'purchase' THEN 1 ELSE 0 END) AS purchases_90d,

                        COUNT(DISTINCT CASE WHEN h.event_ts >= TIMESTAMP '{window.cutoff_sql}' - INTERVAL 30 DAY THEN h.user_session END) AS sessions_30d,
                        COUNT(DISTINCT CASE WHEN h.event_ts >= TIMESTAMP '{window.cutoff_sql}' - INTERVAL 30 DAY THEN h.event_date END) AS active_days_30d,
                        COUNT(DISTINCT h.event_date) AS active_days_90d,

                        ROUND(SUM(CASE WHEN h.event_type = 'purchase' THEN h.price ELSE 0.0 END), 2) AS gmv_90d,
                        ROUND(COALESCE(AVG(CASE WHEN h.event_ts >= TIMESTAMP '{window.cutoff_sql}' - INTERVAL 30 DAY THEN h.price END), AVG(h.price)), 2) AS avg_price_viewed_30d,
                        ROUND(COALESCE(STDDEV_POP(CASE WHEN h.event_ts >= TIMESTAMP '{window.cutoff_sql}' - INTERVAL 30 DAY THEN h.price END), 0.0), 2) AS std_price_viewed_30d,
                        ROUND(MAX(h.price), 2) AS max_price_viewed_90d,

                        COUNT(DISTINCT CASE WHEN h.event_ts >= TIMESTAMP '{window.cutoff_sql}' - INTERVAL 30 DAY THEN h.product_id END) AS unique_products_30d,
                        COUNT(DISTINCT CASE WHEN h.event_ts >= TIMESTAMP '{window.cutoff_sql}' - INTERVAL 30 DAY THEN h.brand END) AS unique_brands_30d,
                        COUNT(DISTINCT h.cat_l1) AS unique_cat_l1_90d,

                        COALESCE(
                            SUM(CASE WHEN h.event_type = 'cart' THEN 1.0 ELSE 0.0 END)
                            / NULLIF(SUM(CASE WHEN h.event_type = 'view' THEN 1 ELSE 0 END), 0),
                            0.0
                        ) AS cart_to_view_90d,
                        COALESCE(
                            SUM(CASE WHEN h.event_type = 'purchase' THEN 1.0 ELSE 0.0 END)
                            / NULLIF(SUM(CASE WHEN h.event_type = 'view' THEN 1 ELSE 0 END), 0),
                            0.0
                        ) AS purchase_to_view_90d
                    FROM hist h
                    GROUP BY h.user_id
                ),
                future_labels AS (
                    SELECT
                        user_id,
                        1 AS target_purchase_next_30d,
                        COUNT(*) AS future_purchase_count,
                        ROUND(SUM(price), 2) AS future_gmv_30d,
                        MIN(event_ts) AS min_label_ts
                    FROM read_parquet('{silver_sql}', hive_partitioning=true)
                    WHERE event_ts >= TIMESTAMP '{window.cutoff_sql}'
                      AND event_ts < TIMESTAMP '{window.label_end_sql}'
                      AND event_type = 'purchase'
                      AND NOT is_bot_user
                    GROUP BY user_id
                )
                SELECT
                    u.*,
                    COALESCE(a.abandoned_carts_14d, 0) AS abandoned_carts_14d,
                    COALESCE(tc.top_cat_l1, 'unknown') AS top_cat_l1,
                    COALESCE(cp.cat_cvr_prior, 0.0) AS top_cat_l1_cvr_prior,
                    COALESCE(l.target_purchase_next_30d, 0) AS target_purchase_next_30d,
                    COALESCE(l.future_purchase_count, 0) AS future_purchase_count,
                    COALESCE(l.future_gmv_30d, 0.0) AS future_gmv_30d,
                    l.min_label_ts
                FROM user_agg u
                LEFT JOIN abandoned_14d a ON u.user_id = a.user_id
                LEFT JOIN user_top_cat tc ON u.user_id = tc.user_id AND tc.rn = 1
                LEFT JOIN cat_priors cp ON COALESCE(tc.top_cat_l1, 'unknown') = cp.cat_l1
                LEFT JOIN future_labels l ON u.user_id = l.user_id
            ) TO '{str(out_path).replace("\\", "/")}' (FORMAT PARQUET, COMPRESSION 'ZSTD');
            """
        )

        stats = con.execute(
            f"""
            SELECT COUNT(*), AVG(target_purchase_next_30d)
            FROM read_parquet('{str(out_path).replace("\\", "/")}')
            """
        ).fetchone()
    finally:
        con.close()

    n_rows, pos_rate = int(stats[0]), float(stats[1] or 0.0)
    console.print(
        f"[green]✓ Built Purchase Dataset {window.name}[/green]: "
        f"{n_rows:,} users | positive rate = {pos_rate * 100:.2f}% | cutoff = {window.cutoff_sql}"
    )
    return out_path
