from __future__ import annotations

from datetime import datetime

import polars as pl
import pytest

from ecom_lakehouse.features.purchase_dataset import (
    PURCHASE_NUMERIC_FEATURES,
    build_purchase_window_dataset,
)
from ecom_lakehouse.features.rec_interactions import build_recommender_datasets
from ecom_lakehouse.features.temporal_windows import TemporalWindow
from ecom_lakehouse.models.evaluation import assert_no_temporal_leakage


def test_temporal_window_rejects_invalid_order():
    with pytest.raises(ValueError):
        TemporalWindow(
            name="bad",
            feature_start=datetime(2020, 2, 1),
            cutoff_ts=datetime(2020, 1, 1),
            label_end=datetime(2020, 3, 1),
        )


def test_purchase_dataset_strict_point_in_time_invariants(lakehouse_env):
    settings, cfg = lakehouse_env
    all_specs = [*cfg.train_windows, cfg.val_window, cfg.test_window]

    for spec in all_specs:
        w = TemporalWindow.from_spec(spec)
        pq_path = build_purchase_window_dataset(w, settings, cfg)
        df = pl.read_parquet(pq_path)

        assert df.height > 0
        # 1. Hard guard: max(feature_ts) < cutoff_ts <= min(label_ts)
        assert_no_temporal_leakage(df, split_name=w.name)

        # 2. Strictly 1 row per unique user_id per window
        assert df.height == df["user_id"].n_unique()

        # 3. Verify no target/future columns accidentally entered model numeric feature list
        forbidden = {"target_purchase_next_30d", "future_purchase_count", "future_gmv_30d", "min_label_ts", "price_engagement_ratio"}
        assert forbidden.isdisjoint(set(PURCHASE_NUMERIC_FEATURES))


def test_leakage_guard_catches_injected_future_event():
    bad_df = pl.DataFrame(
        {
            "user_id": [1],
            "cutoff_ts": [datetime(2020, 4, 1, 0, 0, 0)],
            "max_feature_ts": [datetime(2020, 4, 1, 0, 0, 5)],  # 5s AFTER cutoff!
            "min_label_ts": [datetime(2020, 4, 5, 12, 0, 0)],
        }
    )
    with pytest.raises(AssertionError, match="TEMPORAL LEAKAGE DETECTED"):
        assert_no_temporal_leakage(bad_df, split_name="injected_leak")


def test_recommender_strict_temporal_cutoff(lakehouse_env):
    settings, cfg = lakehouse_env
    paths = build_recommender_datasets(settings, cfg)
    train_df = pl.read_parquet(paths["train_interactions"])
    eval_df = pl.read_parquet(paths["eval_ground_truth"])

    cutoff = datetime(2020, 4, 1, 0, 0, 0)
    assert train_df["max_train_ts"].max() < cutoff
    assert eval_df["min_eval_purchase_ts"].min() >= cutoff
