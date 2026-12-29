from __future__ import annotations

import pandas as pd
import polars as pl

from ecom_lakehouse.config import load_settings
from ecom_lakehouse.ingestion.bronze_to_silver import build_all_silver
from ecom_lakehouse.ingestion.download import generate_synthetic_lakehouse
from ecom_lakehouse.models.demand_forecasting import train_demand_forecasting
from ecom_lakehouse.streaming.speed_layer import (
    classify_streaming_anomalies,
    run_speed_layer_streaming,
)


def test_streaming_checkout_outage_and_surge_detection() -> None:
    times = pd.date_range("2019-11-15 00:00:00", periods=40, freq="5min", tz="UTC")
    rows = []
    for i, ts in enumerate(times):
        if i == 38:
            # Simulate checkout outage: high views & carts, 0 purchases
            rows.append(
                {
                    "window_start": ts,
                    "window_end": ts + pd.Timedelta(minutes=5),
                    "total_events": 1500,
                    "unique_users": 400,
                    "views": 1400,
                    "carts": 80,
                    "purchases": 0,
                    "gmv": 0.0,
                    "bot_events": 5,
                }
            )
        elif i == 39:
            # Simulate Flash-Sale GMV surge (> 3 sigma)
            rows.append(
                {
                    "window_start": ts,
                    "window_end": ts + pd.Timedelta(minutes=5),
                    "total_events": 5000,
                    "unique_users": 1200,
                    "views": 4200,
                    "carts": 500,
                    "purchases": 300,
                    "gmv": 95000.0,
                    "bot_events": 10,
                }
            )
        else:
            rows.append(
                {
                    "window_start": ts,
                    "window_end": ts + pd.Timedelta(minutes=5),
                    "total_events": 600 + (i % 5) * 10,
                    "unique_users": 200,
                    "views": 550,
                    "carts": 30,
                    "purchases": 12,
                    "gmv": 3500.0 + (i % 4) * 100.0,
                    "bot_events": 2,
                }
            )
    enriched, alerts, summary = classify_streaming_anomalies(pd.DataFrame(rows))
    assert summary["n_windows"] == 40
    detected_types = set(alerts["alert_type"].tolist())
    assert "CRITICAL_CHECKOUT_OUTAGE" in detected_types
    assert "FLASH_SALE_GMV_SURGE" in detected_types
    assert "anomaly_status" in enriched.columns


def test_speed_layer_and_quantile_demand_forecasting_end_to_end(tmp_path) -> None:
    settings, cfg = load_settings(data_root=tmp_path)
    generate_synthetic_lakehouse(settings, cfg, n_users=500, n_products=60, force=True)
    build_all_silver(settings, cfg, force=True)

    s_summary = run_speed_layer_streaming(settings, cfg)
    assert s_summary["n_windows"] > 0
    assert (settings.gold_dir / "streaming_window_metrics.parquet").exists()
    assert (settings.gold_dir / "streaming_alerts.parquet").exists()
    assert (settings.artifacts_dir / "metrics" / "streaming_metrics.json").exists()

    f_summary = train_demand_forecasting(settings, cfg, rebuild_features=True, horizon_days=14)
    assert f_summary["leakage_checks_passed"] is True
    assert f_summary["n_series"] >= 2
    assert "gmv" in f_summary["targets"]
    assert "purchases" in f_summary["targets"]

    preds = pl.read_parquet(settings.gold_dir / "demand_forecast_predictions.parquet")
    non_hist = preds.filter(pl.col("split") != "history")
    # Non-crossing quantile invariant: P10 <= P50 <= P90 everywhere
    assert ((non_hist["pred_p10"] <= non_hist["pred_p50"]) & (non_hist["pred_p50"] <= non_hist["pred_p90"])).all()
    assert preds.filter(pl.col("split") == "forecast_next_14d").height == f_summary["n_series"] * 14 * 2
