from __future__ import annotations

import json
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import polars as pl
from rich.console import Console

from ecom_lakehouse.config import PipelineConfig, RuntimeSettings

console = Console()


def classify_streaming_anomalies(win_pdf: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Apply causal rolling anomaly detection across ordered 5-minute streaming windows:
      1. CRITICAL_CHECKOUT_OUTAGE: High traffic/cart activity while purchases collapse to 0
      2. FLASH_SALE_GMV_SURGE: Rolling Z-score >= 3.0 on 5-min GMV or traffic
      3. BOT_TRAFFIC_BURST: Elevated bot event share or burst volume in window
    """
    if win_pdf.empty:
        empty_alerts = pd.DataFrame(
            columns=[
                "window_start",
                "window_end",
                "alert_type",
                "severity",
                "total_events",
                "purchases",
                "gmv",
                "bot_events",
                "z_score",
                "description",
            ]
        )
        return win_pdf, empty_alerts, {"n_windows": 0, "n_alerts": 0}

    df = win_pdf.sort_values("window_start").reset_index(drop=True).copy()
    for col in ["total_events", "views", "carts", "purchases", "gmv", "bot_events", "unique_users"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    df["cvr_pct"] = np.where(df["views"] > 0, df["purchases"] / df["views"] * 100.0, 0.0).round(4)
    df["bot_share_pct"] = np.where(df["total_events"] > 0, df["bot_events"] / df["total_events"] * 100.0, 0.0).round(4)

    # Causal rolling baseline (past 36 windows = 3 hours, shifted by 1 window to prevent self-contamination)
    roll_ev_mean = df["total_events"].shift(1).rolling(36, min_periods=6).mean().bfill()
    roll_ev_std = df["total_events"].shift(1).rolling(36, min_periods=6).std().replace(0, np.nan).bfill().fillna(1.0)
    roll_gmv_mean = df["gmv"].shift(1).rolling(36, min_periods=6).mean().bfill()
    roll_gmv_std = df["gmv"].shift(1).rolling(36, min_periods=6).std().replace(0, np.nan).bfill().fillna(1.0)

    df["events_zscore"] = ((df["total_events"] - roll_ev_mean) / np.maximum(roll_ev_std, 1.0)).round(3)
    df["gmv_zscore"] = ((df["gmv"] - roll_gmv_mean) / np.maximum(roll_gmv_std, 1.0)).round(3)

    med_views = max(10.0, float(df["views"].median()))
    bot_p95 = max(5.0, float(np.quantile(df["bot_events"], 0.95)))

    alert_types: list[str] = []
    alert_rows: list[dict[str, Any]] = []

    for r in df.itertuples(index=False):
        w_alert = "NORMAL"
        # 1. Checkout outage: substantial browsing + carting, zero purchases
        if r.purchases == 0 and r.views >= med_views * 0.8 and (r.carts >= 3 or r.views >= 500):
            w_alert = "CRITICAL_CHECKOUT_OUTAGE"
            alert_rows.append(
                {
                    "window_start": r.window_start,
                    "window_end": r.window_end,
                    "alert_type": w_alert,
                    "severity": "CRITICAL",
                    "total_events": int(r.total_events),
                    "purchases": int(r.purchases),
                    "gmv": round(float(r.gmv), 2),
                    "bot_events": int(r.bot_events),
                    "z_score": float(r.events_zscore),
                    "description": f"Lưu lượng cao ({int(r.views):,} views, {int(r.carts):,} carts) nhưng 0 đơn mua — nghi sập cổng thanh toán!",
                }
            )
        # 2. Flash-sale GMV / Traffic surge
        elif r.gmv_zscore >= 3.0 or (r.events_zscore >= 3.0 and r.purchases > 0):
            w_alert = "FLASH_SALE_GMV_SURGE"
            z_max = max(float(r.gmv_zscore), float(r.events_zscore))
            alert_rows.append(
                {
                    "window_start": r.window_start,
                    "window_end": r.window_end,
                    "alert_type": w_alert,
                    "severity": "HIGH",
                    "total_events": int(r.total_events),
                    "purchases": int(r.purchases),
                    "gmv": round(float(r.gmv), 2),
                    "bot_events": int(r.bot_events),
                    "z_score": round(z_max, 3),
                    "description": f"Đột biến Flash-Sale ({z_max:.1f}σ): GMV ${float(r.gmv):,.0f} với {int(r.purchases):,} đơn trong 5 phút.",
                }
            )
        # 3. High-velocity bot burst
        elif r.bot_events >= bot_p95 and r.bot_share_pct >= 2.0:
            w_alert = "BOT_TRAFFIC_BURST"
            alert_rows.append(
                {
                    "window_start": r.window_start,
                    "window_end": r.window_end,
                    "alert_type": w_alert,
                    "severity": "WARNING",
                    "total_events": int(r.total_events),
                    "purchases": int(r.purchases),
                    "gmv": round(float(r.gmv), 2),
                    "bot_events": int(r.bot_events),
                    "z_score": float(r.events_zscore),
                    "description": f"Bùng phát Bot: {int(r.bot_events):,} sự kiện bot ({float(r.bot_share_pct):.1f}% lưu lượng cửa sổ).",
                }
            )
        alert_types.append(w_alert)

    df["anomaly_status"] = alert_types
    alerts_df = pd.DataFrame(alert_rows)
    if alerts_df.empty:
        alerts_df = pd.DataFrame(
            columns=[
                "window_start",
                "window_end",
                "alert_type",
                "severity",
                "total_events",
                "purchases",
                "gmv",
                "bot_events",
                "z_score",
                "description",
            ]
        )

    counts_by_type = alerts_df["alert_type"].value_counts().to_dict() if not alerts_df.empty else {}
    summary = {
        "engine": "duckdb_microbatch_local",
        "window_duration": "5 minutes",
        "watermark_delay": "10 minutes",
        "n_windows": int(len(df)),
        "total_streamed_events": int(df["total_events"].sum()),
        "total_streamed_gmv": round(float(df["gmv"].sum()), 2),
        "n_alerts": int(len(alerts_df)),
        "alerts_by_type": {str(k): int(v) for k, v in counts_by_type.items()},
        "peak_5m_events": int(df["total_events"].max()),
        "peak_5m_gmv": round(float(df["gmv"].max()), 2),
    }
    return df, alerts_df, summary


def run_speed_layer_streaming(
    settings: RuntimeSettings,
    cfg: PipelineConfig,
    focus_dates: list[str] | None = None,
) -> dict[str, Any]:
    """
    Local Zero-Ops Micro-Batch Speed Layer Streaming simulator over Silver Parquet.
    Produces identical 5-minute window schema & operational alerts as PySpark Structured Streaming.
    """
    settings.ensure_dirs()
    silver_glob = (settings.silver_dir / "year_month=*" / "*.parquet").as_posix()

    con = duckdb.connect()
    threads = settings.duckdb_threads or int(cfg.duckdb.get("threads", 4))
    mem_limit = settings.duckdb_memory_limit or str(cfg.duckdb.get("memory_limit", "4GB"))
    con.execute(f"SET threads = {threads};")
    con.execute(f"SET memory_limit = '{mem_limit}';")

    where_clause = ""
    if focus_dates:
        dates_sql = ", ".join(f"DATE '{d}'" for d in focus_dates)
        where_clause = f"WHERE CAST(event_date AS DATE) IN ({dates_sql})"

    query = f"""
    WITH bucketed AS (
        SELECT
            TIME_BUCKET(INTERVAL '5 minutes', event_ts) AS window_start,
            TIME_BUCKET(INTERVAL '5 minutes', event_ts) + INTERVAL '5 minutes' AS window_end,
            event_type,
            price,
            user_id,
            is_bot_user
        FROM read_parquet('{silver_glob}', hive_partitioning=true)
        {where_clause}
    )
    SELECT
        window_start,
        window_end,
        COUNT(*) AS total_events,
        COUNT(DISTINCT CASE WHEN NOT is_bot_user THEN user_id END) AS unique_users,
        SUM(CASE WHEN NOT is_bot_user AND event_type = 'view' THEN 1 ELSE 0 END) AS views,
        SUM(CASE WHEN NOT is_bot_user AND event_type = 'cart' THEN 1 ELSE 0 END) AS carts,
        SUM(CASE WHEN NOT is_bot_user AND event_type = 'purchase' THEN 1 ELSE 0 END) AS purchases,
        ROUND(SUM(CASE WHEN NOT is_bot_user AND event_type = 'purchase' THEN price ELSE 0.0 END), 2) AS gmv,
        SUM(CASE WHEN is_bot_user THEN 1 ELSE 0 END) AS bot_events
    FROM bucketed
    GROUP BY window_start, window_end
    ORDER BY window_start
    """
    win_pdf = con.sql(query).df()
    con.close()

    enriched_df, alerts_df, summary = classify_streaming_anomalies(win_pdf)

    pl.from_pandas(enriched_df).write_parquet(
        settings.gold_dir / "streaming_window_metrics.parquet", compression="zstd"
    )
    pl.from_pandas(alerts_df).write_parquet(
        settings.gold_dir / "streaming_alerts.parquet", compression="zstd"
    )
    (settings.artifacts_dir / "metrics" / "streaming_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    console.print(
        f"[green]✓ Speed Layer Streaming[/green]: {summary['n_windows']:,} cửa sổ 5 phút | "
        f"{summary['n_alerts']:,} cảnh báo ({summary['alerts_by_type']})"
    )
    return summary
