from __future__ import annotations

import duckdb
import polars as pl
from rich.console import Console

from ecom_lakehouse.config import PipelineConfig, RuntimeSettings

console = Console()


def build_cross_sell_marts(
    settings: RuntimeSettings,
    cfg: PipelineConfig,
    min_product_co_purchases: int = 3,
    min_category_co_purchases: int = 10,
    top_product_pairs: int = 500,
    top_category_pairs: int = 100,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """
    Build in-session Cross-Sell / Market Basket association tables at two granularities:
      1. Product-level pairs (`cross_sell_product_pairs.parquet`)
      2. Category L2 pairs (`cross_sell_category_pairs.parquet`)
    Metrics: `co_purchases`, `support_pct`, `confidence_a_to_b`, `lift`.
    """
    settings.ensure_dirs()
    silver_glob = (settings.silver_dir / "year_month=*" / "*.parquet").as_posix()

    con = duckdb.connect()
    threads = settings.duckdb_threads or int(cfg.duckdb.get("threads", 4))
    mem_limit = settings.duckdb_memory_limit or str(cfg.duckdb.get("memory_limit", "4GB"))
    con.execute(f"SET threads = {threads};")
    con.execute(f"SET memory_limit = '{mem_limit}';")

    product_query = f"""
    WITH session_items AS (
        SELECT DISTINCT
            user_session,
            product_id,
            COALESCE(NULLIF(cat_l1, ''), 'unknown') AS cat_l1,
            COALESCE(NULLIF(cat_l2, ''), 'unknown') AS cat_l2,
            COALESCE(NULLIF(brand, ''), 'unknown') AS brand,
            price
        FROM read_parquet('{silver_glob}', hive_partitioning=true)
        WHERE NOT is_bot_user
          AND event_type = 'purchase'
          AND user_session IS NOT NULL
          AND user_session != ''
    ),
    total_sess AS (
        SELECT COUNT(DISTINCT user_session) AS n_sessions FROM session_items
    ),
    prod_counts AS (
        SELECT
            product_id,
            ANY_VALUE(cat_l1) AS cat_l1,
            ANY_VALUE(cat_l2) AS cat_l2,
            ANY_VALUE(brand) AS brand,
            ROUND(MEDIAN(price), 2) AS median_price,
            COUNT(*) AS item_sessions
        FROM session_items
        GROUP BY product_id
    ),
    pairs AS (
        SELECT
            a.product_id AS product_a,
            b.product_id AS product_b,
            COUNT(*) AS co_purchases
        FROM session_items a
        INNER JOIN session_items b
            ON a.user_session = b.user_session
           AND a.product_id != b.product_id
        GROUP BY a.product_id, b.product_id
        HAVING COUNT(*) >= {int(min_product_co_purchases)}
    )
    SELECT
        p.product_a,
        pa.cat_l1 AS cat_l1_a,
        pa.cat_l2 AS cat_l2_a,
        pa.brand AS brand_a,
        pa.median_price AS price_a,
        p.product_b,
        pb.cat_l1 AS cat_l1_b,
        pb.cat_l2 AS cat_l2_b,
        pb.brand AS brand_b,
        pb.median_price AS price_b,
        p.co_purchases,
        ROUND(p.co_purchases * 100.0 / GREATEST(1, t.n_sessions), 4) AS support_pct,
        ROUND(p.co_purchases * 1.0 / GREATEST(1, pa.item_sessions), 4) AS confidence_a_to_b,
        ROUND(
            (p.co_purchases * 1.0 / GREATEST(1, pa.item_sessions))
            / GREATEST(1e-9, pb.item_sessions * 1.0 / GREATEST(1, t.n_sessions)),
            3
        ) AS lift
    FROM pairs p
    CROSS JOIN total_sess t
    INNER JOIN prod_counts pa ON p.product_a = pa.product_id
    INNER JOIN prod_counts pb ON p.product_b = pb.product_id
    ORDER BY p.co_purchases DESC, lift DESC
    LIMIT {int(top_product_pairs)}
    """

    category_query = f"""
    WITH session_cats AS (
        SELECT DISTINCT
            user_session,
            cat_l1 || '.' || cat_l2 AS category_pair_key
        FROM read_parquet('{silver_glob}', hive_partitioning=true)
        WHERE NOT is_bot_user
          AND event_type = 'purchase'
          AND user_session IS NOT NULL
          AND user_session != ''
          AND cat_l1 IS NOT NULL AND cat_l1 != '' AND cat_l1 != 'unknown'
          AND cat_l2 IS NOT NULL AND cat_l2 != '' AND cat_l2 != 'unknown'
    ),
    total_sess AS (
        SELECT COUNT(DISTINCT user_session) AS n_sessions FROM session_cats
    ),
    cat_counts AS (
        SELECT category_pair_key, COUNT(*) AS cat_sessions
        FROM session_cats
        GROUP BY category_pair_key
    ),
    pairs AS (
        SELECT
            a.category_pair_key AS category_a,
            b.category_pair_key AS category_b,
            COUNT(*) AS co_purchases
        FROM session_cats a
        INNER JOIN session_cats b
            ON a.user_session = b.user_session
           AND a.category_pair_key < b.category_pair_key
        GROUP BY a.category_pair_key, b.category_pair_key
        HAVING COUNT(*) >= {int(min_category_co_purchases)}
    )
    SELECT
        p.category_a,
        p.category_b,
        p.co_purchases,
        ROUND(p.co_purchases * 100.0 / GREATEST(1, t.n_sessions), 4) AS support_pct,
        ROUND(p.co_purchases * 1.0 / GREATEST(1, ca.cat_sessions), 4) AS confidence_a_to_b,
        ROUND(p.co_purchases * 1.0 / GREATEST(1, cb.cat_sessions), 4) AS confidence_b_to_a,
        ROUND(
            (p.co_purchases * 1.0 / GREATEST(1, ca.cat_sessions))
            / GREATEST(1e-9, cb.cat_sessions * 1.0 / GREATEST(1, t.n_sessions)),
            3
        ) AS lift
    FROM pairs p
    CROSS JOIN total_sess t
    INNER JOIN cat_counts ca ON p.category_a = ca.category_pair_key
    INNER JOIN cat_counts cb ON p.category_b = cb.category_pair_key
    ORDER BY p.co_purchases DESC, lift DESC
    LIMIT {int(top_category_pairs)}
    """

    prod_df = pl.from_arrow(con.sql(product_query).to_arrow_table())
    cat_df = pl.from_arrow(con.sql(category_query).to_arrow_table())
    con.close()

    prod_df.write_parquet(settings.gold_dir / "cross_sell_product_pairs.parquet", compression="zstd")
    cat_df.write_parquet(settings.gold_dir / "cross_sell_category_pairs.parquet", compression="zstd")
    console.print(
        f"[green]✓ Đã tạo bảng Cross-Sell Market Basket[/green]: "
        f"{prod_df.height} cặp sản phẩm & {cat_df.height} cặp ngành hàng (cat_l2)"
    )
    return prod_df, cat_df
