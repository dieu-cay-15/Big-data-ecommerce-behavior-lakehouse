from __future__ import annotations

import polars as pl

from ecom_lakehouse.ingestion.bronze_to_silver import silver_partition_path


def test_silver_schema_dedup_and_no_803_price_truncation(lakehouse_env):
    settings, cfg = lakehouse_env
    dq = pl.read_parquet(settings.gold_dir / "dq_summary.parquet")

    assert dq.height == 7, "All 7 months must be processed and validated"
    assert dq["passed"].all(), "Every month must pass the Data Quality Gate"
    # Verify legacy bug ($803.28 global IQR truncation) is permanently gone
    assert dq["price_max"].max() > 1000.0
    assert dq["luxury_rows_above_old_cap"].sum() > 0

    oct_df = pl.read_parquet(silver_partition_path(settings, "2019-10"))
    required_cols = {
        "event_ts",
        "event_date",
        "event_hour",
        "event_dow",
        "event_type",
        "product_id",
        "category_code",
        "cat_l1",
        "cat_l2",
        "brand",
        "price",
        "is_price_imputed",
        "user_id",
        "user_session",
        "is_bot_user",
    }
    assert required_cols.issubset(set(oct_df.columns))
    assert oct_df["user_id"].null_count() == 0
    assert oct_df["event_ts"].null_count() == 0
    assert (oct_df["price"] < 0).sum() == 0

    # Verify bots were flagged transparently without wiping human buyers
    assert oct_df.filter(pl.col("is_bot_user")).height > 0
    assert oct_df.filter((~pl.col("is_bot_user")) & (pl.col("event_type") == "purchase")).height > 0


def test_hourly_dow_calendar_day_normalization(lakehouse_env):
    settings, _ = lakehouse_env
    hourly = pl.read_parquet(settings.gold_dir / "hourly_dow_normalized.parquet")
    assert hourly["event_dow"].n_unique() == 7
    assert hourly["event_hour"].n_unique() == 24
    # No single day-of-week should have artificially doubled avg daily events
    dow_avgs = hourly.group_by("event_dow").agg(pl.col("avg_daily_events").sum().alias("daily_total"))
    ratio = float(dow_avgs["daily_total"].max() / dow_avgs["daily_total"].min())
    assert ratio < 1.5, f"Unexpected DOW imbalance ratio: {ratio:.2f}"
