from __future__ import annotations

import polars as pl
import pytest

from ecom_lakehouse.models.segmentation import train_user_segmentation


def test_user_level_segmentation_invariants(lakehouse_env):
    settings, cfg = lakehouse_env
    metrics = train_user_segmentation(settings, cfg)

    assert metrics["chosen_k"] >= 3
    assert metrics["chosen_silhouette"] is not None

    assignments = pl.read_parquet(settings.gold_dir / "user_segments.parquet")
    profiles = pl.read_parquet(settings.gold_dir / "segment_profiles.parquet")
    migration = pl.read_parquet(settings.gold_dir / "segment_migration.parquet")

    # Verify strictly 1 row per unique user per snapshot month (never event-level!)
    for m in metrics["snapshot_months"]:
        sub = assignments.filter(pl.col("snapshot_month") == m)
        assert sub.height == sub["user_id"].n_unique()
        prof_sum = int(profiles.filter(pl.col("snapshot_month") == m)["unique_users"].sum())
        assert prof_sum == sub.height

    # Every row in Migration Matrix must sum to probability 1.0
    row_sums = migration.group_by(["transition", "from_segment"]).agg(
        pl.col("transition_prob").sum().alias("prob_sum")
    )
    for p_sum in row_sums["prob_sum"].to_list():
        assert p_sum == pytest.approx(1.0, abs=1e-3)
