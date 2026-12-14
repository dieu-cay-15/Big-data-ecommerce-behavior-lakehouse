from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl
from rich.console import Console

from ecom_lakehouse.config import PipelineConfig, RuntimeSettings, create_duckdb_connection
from ecom_lakehouse.ingestion.bronze_to_silver import silver_month_dir, silver_month_has_parquet

console = Console()


def validate_silver_month(
    month_id: str,
    settings: RuntimeSettings,
    cfg: PipelineConfig,
) -> dict[str, Any]:
    """Run automated Data Quality Gate checks on a Silver month partition (DuckDB or PySpark)."""
    part_dir = silver_month_dir(settings, month_id)
    if not silver_month_has_parquet(settings, month_id):
        raise FileNotFoundError(f"Silver partition missing Parquet files: {part_dir}")

    pq_sql = (part_dir / "*.parquet").as_posix()
    con = create_duckdb_connection(settings, cfg)
    try:
        row = con.execute(
            f"""
            SELECT
                COUNT(*) AS total_rows,
                COUNT(DISTINCT user_id) AS unique_users,
                COUNT(DISTINCT product_id) AS unique_products,
                COUNT(DISTINCT user_session) AS unique_sessions,
                SUM(CASE WHEN event_ts IS NULL THEN 1 ELSE 0 END) AS null_ts,
                SUM(CASE WHEN user_id IS NULL THEN 1 ELSE 0 END) AS null_user_id,
                SUM(CASE WHEN product_id IS NULL THEN 1 ELSE 0 END) AS null_product_id,
                SUM(CASE WHEN price < 0 THEN 1 ELSE 0 END) AS negative_prices,
                SUM(CASE WHEN is_price_imputed THEN 1 ELSE 0 END) AS imputed_price_rows,
                SUM(CASE WHEN is_bot_user THEN 1 ELSE 0 END) AS bot_event_rows,
                COUNT(DISTINCT CASE WHEN is_bot_user THEN user_id END) AS bot_unique_users,
                SUM(CASE WHEN price > 803.28 THEN 1 ELSE 0 END) AS luxury_rows_above_old_cap,
                SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END) AS views,
                SUM(CASE WHEN event_type = 'cart' THEN 1 ELSE 0 END) AS carts,
                SUM(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS purchases,
                SUM(CASE WHEN event_type = 'purchase' AND NOT is_bot_user THEN price ELSE 0.0 END) AS gmv_non_bot,
                AVG(price) AS avg_price,
                QUANTILE_CONT(price, 0.50) AS price_p50,
                QUANTILE_CONT(price, 0.95) AS price_p95,
                QUANTILE_CONT(price, 0.99) AS price_p99,
                MAX(price) AS price_max,
                MIN(event_ts) AS min_ts,
                MAX(event_ts) AS max_ts,
                COUNT(DISTINCT event_date) AS active_days
            FROM read_parquet('{pq_sql}')
            """
        ).fetchone()
    finally:
        con.close()

    (
        total_rows,
        unique_users,
        unique_products,
        unique_sessions,
        null_ts,
        null_user_id,
        null_product_id,
        negative_prices,
        imputed_price_rows,
        bot_event_rows,
        bot_unique_users,
        luxury_rows,
        views,
        carts,
        purchases,
        gmv_non_bot,
        avg_price,
        price_p50,
        price_p95,
        price_p99,
        price_max,
        min_ts,
        max_ts,
        active_days,
    ) = row

    meta_path = part_dir / "_etl_stats.json"
    etl_stats = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    computed_size_mb = round(sum(f.stat().st_size for f in part_dir.glob("*.parquet")) / (1024**2), 2)

    checks = {
        "has_rows": int(total_rows) > 0,
        "zero_null_keys": int(null_ts + null_user_id + null_product_id) == 0,
        "zero_negative_prices": int(negative_prices) == 0,
        "timestamps_within_month": str(min_ts)[:7] == month_id and str(max_ts)[:7] == month_id,
        "no_legacy_803_truncation": float(price_max or 0.0) > 803.28,
    }
    passed = all(checks.values())

    report: dict[str, Any] = {
        "month_id": month_id,
        "passed": passed,
        "checks": checks,
        "raw_rows": int(etl_stats.get("raw_rows", total_rows)),
        "silver_rows": int(total_rows),
        "unique_users": int(unique_users),
        "unique_products": int(unique_products),
        "unique_sessions": int(unique_sessions),
        "active_days": int(active_days),
        "views": int(views),
        "carts": int(carts),
        "purchases": int(purchases),
        "overall_cvr_pct": round((purchases / views * 100.0) if views else 0.0, 3),
        "gmv_non_bot": round(float(gmv_non_bot or 0.0), 2),
        "avg_price": round(float(avg_price or 0.0), 2),
        "price_p50": round(float(price_p50 or 0.0), 2),
        "price_p95": round(float(price_p95 or 0.0), 2),
        "price_p99": round(float(price_p99 or 0.0), 2),
        "price_max": round(float(price_max or 0.0), 2),
        "luxury_rows_above_old_cap": int(luxury_rows),
        "imputed_price_rows": int(imputed_price_rows),
        "imputed_price_pct": round((imputed_price_rows / total_rows * 100.0) if total_rows else 0.0, 3),
        "bot_event_rows": int(bot_event_rows),
        "bot_event_pct": round((bot_event_rows / total_rows * 100.0) if total_rows else 0.0, 3),
        "bot_unique_users": int(bot_unique_users),
        "silver_size_mb": float(etl_stats.get("silver_size_mb", computed_size_mb)),
        "elapsed_seconds": float(etl_stats.get("elapsed_seconds", 0.0)),
        "min_ts": str(min_ts),
        "max_ts": str(max_ts),
    }

    report_path = settings.gold_dir / "dq_reports" / f"dq_{month_id}.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    status_tag = "[green]PASS[/green]" if passed else "[red]FAIL[/red]"
    console.print(
        f"  DQ {month_id}: {status_tag} | rows={total_rows:,} | users={unique_users:,} "
        f"| bots={bot_unique_users:,} ({report['bot_event_pct']:.2f}% events) | max_price=${report['price_max']:,.2f}"
    )
    return report


def compile_dq_summary(settings: RuntimeSettings, cfg: PipelineConfig) -> Path:
    """Validate all available Silver months and compile a unified Gold DQ summary Parquet."""
    reports: list[dict[str, Any]] = []
    for spec in cfg.months:
        if silver_month_has_parquet(settings, spec.id):
            reports.append(validate_silver_month(spec.id, settings, cfg))

    if not reports:
        raise RuntimeError("No Silver partitions found to validate.")

    flat_rows = [{k: v for k, v in r.items() if k != "checks"} for r in reports]
    df = pl.DataFrame(flat_rows)
    out_path = settings.gold_dir / "dq_summary.parquet"
    df.write_parquet(out_path, compression="zstd")
    return out_path
