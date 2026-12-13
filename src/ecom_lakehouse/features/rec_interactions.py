from __future__ import annotations

import math
from pathlib import Path

from rich.console import Console

from ecom_lakehouse.analytics.gold_marts import silver_glob
from ecom_lakehouse.config import PipelineConfig, RuntimeSettings, create_duckdb_connection

console = Console()


def build_recommender_datasets(settings: RuntimeSettings, cfg: PipelineConfig) -> dict[str, Path]:
    """
    Build leakage-free time-decayed implicit interaction datasets for Recommender training
    and out-of-time purchase holdout evaluation:
      - Train interactions strictly in [train_start, cutoff_ts)
      - Eval ground truth actual purchases strictly in [cutoff_ts, eval_end)
      - User recent category affinity strictly < cutoff_ts (for cold/warm fallback & explainability)
    """
    settings.ensure_dirs()
    rec_cfg = cfg.models["recommender"]
    train_start = str(rec_cfg["train_start"])
    cutoff_ts = str(rec_cfg["cutoff_ts"])
    eval_end = str(rec_cfg["eval_end"])
    weights = rec_cfg["weights"]
    half_life = float(rec_cfg.get("half_life_days", 30.0))
    decay_lambda = math.log(2.0) / half_life

    silver_sql = silver_glob(settings)
    train_path = settings.features_dir / "rec_train_interactions.parquet"
    eval_path = settings.features_dir / "rec_eval_ground_truth.parquet"
    user_pref_path = settings.features_dir / "rec_user_preferences.parquet"
    item_pop_path = settings.features_dir / "rec_item_popularity.parquet"

    con = create_duckdb_connection(settings, cfg)
    try:
        # 1. Weighted, time-decayed implicit user-item scores strictly < cutoff_ts
        con.execute(
            f"""
            COPY (
                SELECT
                    user_id,
                    product_id,
                    SUM(
                        CASE event_type
                            WHEN 'purchase' THEN {float(weights.get('purchase', 5.0))}
                            WHEN 'cart' THEN {float(weights.get('cart', 3.0))}
                            WHEN 'view' THEN {float(weights.get('view', 1.0))}
                            ELSE {float(weights.get('remove_from_cart', 0.2))}
                        END
                        * EXP(-{decay_lambda:.8f} * GREATEST(0.0, DATEDIFF('hour', event_ts, TIMESTAMP '{cutoff_ts}') / 24.0))
                    ) AS weight,
                    COUNT(*) AS interaction_count,
                    MAX(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS bought_before,
                    MAX(event_ts) AS max_train_ts
                FROM read_parquet('{silver_sql}', hive_partitioning=true)
                WHERE event_ts >= TIMESTAMP '{train_start}'
                  AND event_ts < TIMESTAMP '{cutoff_ts}'
                  AND NOT is_bot_user
                GROUP BY user_id, product_id
            ) TO '{str(train_path).replace("\\", "/")}' (FORMAT PARQUET, COMPRESSION 'ZSTD');
            """
        )

        # 2. Item popularity strictly in the 30 days BEFORE cutoff_ts (Global & Per-Category Baselines)
        con.execute(
            f"""
            COPY (
                SELECT
                    product_id,
                    MODE(cat_l1) AS cat_l1,
                    MODE(cat_l2) AS cat_l2,
                    MODE(brand) AS brand,
                    ROUND(MEDIAN(price), 2) AS median_price,
                    SUM(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS purchases_30d,
                    SUM(CASE WHEN event_type = 'cart' THEN 1 ELSE 0 END) AS carts_30d,
                    SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END) AS views_30d,
                    SUM(
                        CASE event_type
                            WHEN 'purchase' THEN 5.0
                            WHEN 'cart' THEN 2.0
                            ELSE 0.2
                        END
                    ) AS popularity_score
                FROM read_parquet('{silver_sql}', hive_partitioning=true)
                WHERE event_ts >= TIMESTAMP '{cutoff_ts}' - INTERVAL 30 DAY
                  AND event_ts < TIMESTAMP '{cutoff_ts}'
                  AND NOT is_bot_user
                GROUP BY product_id
                ORDER BY popularity_score DESC
            ) TO '{str(item_pop_path).replace("\\", "/")}' (FORMAT PARQUET, COMPRESSION 'ZSTD');
            """
        )

        # 3. User preferred category strictly < cutoff_ts (for category-popularity fallback)
        con.execute(
            f"""
            COPY (
                WITH user_cat_scores AS (
                    SELECT
                        user_id,
                        cat_l1,
                        SUM(CASE event_type WHEN 'purchase' THEN 5.0 WHEN 'cart' THEN 3.0 ELSE 1.0 END) AS cat_score
                    FROM read_parquet('{silver_sql}', hive_partitioning=true)
                    WHERE event_ts >= TIMESTAMP '{train_start}'
                      AND event_ts < TIMESTAMP '{cutoff_ts}'
                      AND NOT is_bot_user
                      AND cat_l1 != 'unknown'
                    GROUP BY user_id, cat_l1
                ),
                ranked AS (
                    SELECT
                        user_id,
                        cat_l1 AS preferred_cat_l1,
                        ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY cat_score DESC, cat_l1 ASC) AS rn
                    FROM user_cat_scores
                )
                SELECT user_id, preferred_cat_l1 FROM ranked WHERE rn = 1
            ) TO '{str(user_pref_path).replace("\\", "/")}' (FORMAT PARQUET, COMPRESSION 'ZSTD');
            """
        )

        # 4. Out-of-time evaluation ground truth: actual purchases in [cutoff_ts, eval_end)
        con.execute(
            f"""
            COPY (
                WITH warm_users AS (
                    SELECT DISTINCT user_id
                    FROM read_parquet('{str(train_path).replace("\\", "/")}')
                )
                SELECT
                    e.user_id,
                    e.product_id,
                    MIN(e.event_ts) AS min_eval_purchase_ts,
                    (w.user_id IS NOT NULL) AS is_warm_user
                FROM read_parquet('{silver_sql}', hive_partitioning=true) e
                LEFT JOIN warm_users w ON e.user_id = w.user_id
                WHERE e.event_ts >= TIMESTAMP '{cutoff_ts}'
                  AND e.event_ts < TIMESTAMP '{eval_end}'
                  AND e.event_type = 'purchase'
                  AND NOT e.is_bot_user
                GROUP BY e.user_id, e.product_id, (w.user_id IS NOT NULL)
            ) TO '{str(eval_path).replace("\\", "/")}' (FORMAT PARQUET, COMPRESSION 'ZSTD');
            """
        )

        n_train = int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{str(train_path).replace('\\', '/')}')").fetchone()[0])
        n_eval_users = int(con.execute(f"SELECT COUNT(DISTINCT user_id) FROM read_parquet('{str(eval_path).replace('\\', '/')}')").fetchone()[0])
    finally:
        con.close()

    console.print(
        f"[green]✓ Built Recommender Datasets[/green]: {n_train:,} train interactions (< {cutoff_ts}) "
        f"| {n_eval_users:,} eval purchasing users ([{cutoff_ts}, {eval_end}))"
    )
    return {
        "train_interactions": train_path,
        "eval_ground_truth": eval_path,
        "user_preferences": user_pref_path,
        "item_popularity": item_pop_path,
    }
