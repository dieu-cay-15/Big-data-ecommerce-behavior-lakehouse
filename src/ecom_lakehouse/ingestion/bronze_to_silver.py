from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from rich.console import Console

from ecom_lakehouse.config import (
    MonthSpec,
    PipelineConfig,
    RuntimeSettings,
    create_duckdb_connection,
)

console = Console()


def silver_partition_path(settings: RuntimeSettings, month_id: str) -> Path:
    return settings.silver_dir / f"year_month={month_id}" / "events.parquet"


def process_month_bronze_to_silver(
    spec: MonthSpec,
    settings: RuntimeSettings,
    cfg: PipelineConfig,
    force: bool = False,
) -> dict[str, Any]:
    """
    Out-of-core DuckDB ETL: Bronze (.csv.gz) -> Silver (ZSTD Parquet) for one month.
    Fixes all preprocessing defects from the legacy report:
      - Streams directly from .csv.gz without decompressing to disk.
      - Deduplicates exact clickstream rows.
      - Retains category_code (parsed into cat_l1/cat_l2/cat_l3) and brand.
      - Never applies global IQR price capping (preserves high-ticket electronics).
      - Repairs price <= 0 using product_id median -> cat_l2 median with `is_price_imputed`.
      - Flags suspected scraper bots transparently via `is_bot_user` instead of blind Z-score deletion.
    """
    bronze_path = settings.bronze_dir / f"{spec.file_stem}.csv.gz"
    if not bronze_path.exists():
        raise FileNotFoundError(f"Bronze file not found for {spec.id}: {bronze_path}")

    out_path = silver_partition_path(settings, spec.id)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path = out_path.parent / "_etl_stats.json"

    if out_path.exists() and meta_path.exists() and not force:
        console.print(f"[green]✓ Skipping Silver {spec.id}[/green] (idempotent partition exists)")
        return json.loads(meta_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    con = create_duckdb_connection(settings, cfg)
    try:
        in_sql = str(bronze_path).replace("\\", "/")
        out_sql = str(out_path).replace("\\", "/")
        compression = str(cfg.duckdb.get("parquet_compression", "ZSTD"))
        row_group_size = int(cfg.duckdb.get("parquet_row_group_size", 250000))

        rules = cfg.bot_rules
        valid_events_sql = ", ".join(f"'{e}'" for e in cfg.valid_event_types)

        # Count raw input rows first for exact auditability
        raw_rows = int(
            con.execute(
                f"""
                SELECT COUNT(*) FROM read_csv(
                    '{in_sql}',
                    header=true,
                    columns={{
                        'event_time': 'VARCHAR',
                        'event_type': 'VARCHAR',
                        'product_id': 'VARCHAR',
                        'category_id': 'VARCHAR',
                        'category_code': 'VARCHAR',
                        'brand': 'VARCHAR',
                        'price': 'VARCHAR',
                        'user_id': 'VARCHAR',
                        'user_session': 'VARCHAR'
                    }},
                    ignore_errors=true
                )
                """
            ).fetchone()[0]
        )

        etl_sql = f"""
        COPY (
            WITH raw_cast AS (
                SELECT
                    TRY_CAST(REPLACE(TRIM(event_time), ' UTC', '') AS TIMESTAMP) AS event_ts,
                    LOWER(TRIM(event_type)) AS event_type,
                    TRY_CAST(product_id AS BIGINT) AS product_id,
                    TRY_CAST(category_id AS BIGINT) AS category_id,
                    COALESCE(NULLIF(LOWER(TRIM(category_code)), ''), 'unknown') AS category_code,
                    COALESCE(NULLIF(LOWER(TRIM(brand)), ''), 'unknown') AS brand,
                    TRY_CAST(price AS DOUBLE) AS raw_price,
                    TRY_CAST(user_id AS BIGINT) AS user_id,
                    COALESCE(NULLIF(TRIM(user_session), ''), 'unknown_session') AS user_session
                FROM read_csv(
                    '{in_sql}',
                    header=true,
                    columns={{
                        'event_time': 'VARCHAR',
                        'event_type': 'VARCHAR',
                        'product_id': 'VARCHAR',
                        'category_id': 'VARCHAR',
                        'category_code': 'VARCHAR',
                        'brand': 'VARCHAR',
                        'price': 'VARCHAR',
                        'user_id': 'VARCHAR',
                        'user_session': 'VARCHAR'
                    }},
                    ignore_errors=true
                )
            ),
            filtered AS (
                SELECT *
                FROM raw_cast
                WHERE event_ts IS NOT NULL
                  AND user_id IS NOT NULL
                  AND product_id IS NOT NULL
                  AND event_type IN ({valid_events_sql})
                  AND STRFTIME(event_ts, '%Y-%m') = '{spec.id}'
            ),
            dedup AS (
                SELECT DISTINCT
                    event_ts,
                    event_type,
                    product_id,
                    category_id,
                    category_code,
                    brand,
                    raw_price,
                    user_id,
                    user_session
                FROM filtered
            ),
            with_taxonomy AS (
                SELECT
                    *,
                    CAST(event_ts AS DATE) AS event_date,
                    CAST(EXTRACT(HOUR FROM event_ts) AS TINYINT) AS event_hour,
                    CAST(EXTRACT(ISODOW FROM event_ts) AS TINYINT) AS event_dow,
                    DATE_TRUNC('minute', event_ts) AS event_minute,
                    SPLIT_PART(category_code, '.', 1) AS cat_l1,
                    COALESCE(NULLIF(SPLIT_PART(category_code, '.', 2), ''), 'unknown') AS cat_l2,
                    COALESCE(NULLIF(SPLIT_PART(category_code, '.', 3), ''), 'unknown') AS cat_l3
                FROM dedup
            ),
            product_medians AS (
                SELECT product_id, MEDIAN(raw_price) AS prod_med_price
                FROM with_taxonomy
                WHERE raw_price > 0
                GROUP BY product_id
            ),
            cat_medians AS (
                SELECT cat_l1, cat_l2, MEDIAN(raw_price) AS cat_med_price
                FROM with_taxonomy
                WHERE raw_price > 0
                GROUP BY cat_l1, cat_l2
            ),
            -- Rule-based transparent bot detection (zero purchases + extreme burst rate)
            minute_burst AS (
                SELECT user_id
                FROM with_taxonomy
                GROUP BY user_id, event_minute
                HAVING COUNT(*) > {rules.max_events_per_minute}
                   AND SUM(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) = 0
            ),
            hourly_scraper AS (
                SELECT user_id
                FROM with_taxonomy
                GROUP BY user_id, event_date, event_hour
                HAVING SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END) > {rules.max_hourly_views_zero_cart}
                   AND SUM(CASE WHEN event_type IN ('cart', 'purchase') THEN 1 ELSE 0 END) = 0
            ),
            daily_scraper AS (
                SELECT user_id
                FROM with_taxonomy
                GROUP BY user_id, event_date
                HAVING COUNT(*) > {rules.max_daily_events_zero_purchase}
                   AND SUM(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) = 0
            ),
            bot_users AS (
                SELECT DISTINCT user_id FROM (
                    SELECT user_id FROM minute_burst
                    UNION ALL
                    SELECT user_id FROM hourly_scraper
                    UNION ALL
                    SELECT user_id FROM daily_scraper
                )
            )
            SELECT
                t.event_ts,
                t.event_date,
                t.event_hour,
                t.event_dow,
                t.event_type,
                t.product_id,
                t.category_id,
                t.category_code,
                t.cat_l1,
                t.cat_l2,
                t.cat_l3,
                t.brand,
                ROUND(
                    CASE
                        WHEN t.raw_price IS NOT NULL AND t.raw_price > 0 THEN t.raw_price
                        ELSE COALESCE(pm.prod_med_price, cm.cat_med_price, 0.0)
                    END,
                    2
                ) AS price,
                (t.raw_price IS NULL OR t.raw_price <= 0) AS is_price_imputed,
                t.user_id,
                t.user_session,
                (b.user_id IS NOT NULL) AS is_bot_user
            FROM with_taxonomy t
            LEFT JOIN product_medians pm ON t.product_id = pm.product_id
            LEFT JOIN cat_medians cm ON t.cat_l1 = cm.cat_l1 AND t.cat_l2 = cm.cat_l2
            LEFT JOIN bot_users b ON t.user_id = b.user_id
        ) TO '{out_sql}' (
            FORMAT PARQUET,
            COMPRESSION '{compression}',
            ROW_GROUP_SIZE {row_group_size}
        );
        """
        con.execute(etl_sql)

        silver_rows = int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{out_sql}')").fetchone()[0])
    finally:
        con.close()

    elapsed = round(time.perf_counter() - t0, 2)
    stats = {
        "month_id": spec.id,
        "engine": "duckdb_local",
        "bronze_file": bronze_path.name,
        "bronze_size_mb": round(bronze_path.stat().st_size / (1024**2), 2),
        "silver_size_mb": round(out_path.stat().st_size / (1024**2), 2),
        "raw_rows": raw_rows,
        "silver_rows": silver_rows,
        "rows_removed_invalid_or_dup": raw_rows - silver_rows,
        "retention_pct": round((silver_rows / raw_rows * 100.0) if raw_rows else 0.0, 3),
        "elapsed_seconds": elapsed,
    }
    meta_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    console.print(
        f"[green]✓ Silver {spec.id}[/green]: {raw_rows:,} -> {silver_rows:,} rows "
        f"({stats['silver_size_mb']:.1f} MB ZSTD Parquet) in {elapsed:.1f}s"
    )
    return stats


def build_all_silver(
    settings: RuntimeSettings,
    cfg: PipelineConfig,
    month_ids: list[str] | None = None,
    force: bool = False,
) -> list[dict[str, Any]]:
    selected = [m for m in cfg.months if month_ids is None or m.id in month_ids]
    results: list[dict[str, Any]] = []
    for spec in selected:
        bronze_path = settings.bronze_dir / f"{spec.file_stem}.csv.gz"
        if not bronze_path.exists():
            console.print(f"[yellow]! Skipping {spec.id} (missing {bronze_path.name})[/yellow]")
            continue
        results.append(process_month_bronze_to_silver(spec, settings, cfg, force=force))
    return results
