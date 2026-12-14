from __future__ import annotations

import shutil
from pathlib import Path

import polars as pl
import pytest

from ecom_lakehouse.config import load_settings
from ecom_lakehouse.ingestion.bronze_to_silver import silver_partition_path
from ecom_lakehouse.models.segmentation import train_user_segmentation
from ecom_lakehouse.quality.validator import compile_dq_summary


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


def test_single_month_and_pyspark_part_file_interoperability(lakehouse_env, tmp_path: Path):
    """Verify DuckDB DQ + Gold + Segmentation work seamlessly on a single PySpark-style part-*.parquet month."""
    src_settings, _ = lakehouse_env
    single_root = tmp_path / "single_month_pyspark_style"
    s_settings, s_cfg = load_settings(data_root=single_root)

    part_dir = s_settings.silver_dir / "year_month=2019-10"
    part_dir.mkdir(parents=True, exist_ok=True)
    # Copy as PySpark part file name (not events.parquet!)
    shutil.copy2(
        silver_partition_path(src_settings, "2019-10"),
        part_dir / "part-00000-spark-zstd.parquet",
    )

    dq_out = compile_dq_summary(s_settings, s_cfg)
    dq_df = pl.read_parquet(dq_out)
    assert dq_df.height == 1
    assert bool(dq_df["passed"][0]) is True

    seg_metrics = train_user_segmentation(s_settings, s_cfg)
    assert seg_metrics["snapshot_months"] == ["2019-10"]
    assert seg_metrics["reference_unique_users"] > 0
