from __future__ import annotations

from datetime import UTC, datetime

import polars as pl
import pytest

from ecom_lakehouse.config import load_settings
from ecom_lakehouse.features.session_abandonment import assert_no_session_leakage
from ecom_lakehouse.ingestion.bronze_to_silver import build_all_silver
from ecom_lakehouse.ingestion.download import generate_synthetic_lakehouse
from ecom_lakehouse.models.cart_abandonment import train_cart_abandonment


def test_session_leakage_guard_catches_future_event() -> None:
    df_bad = pl.DataFrame(
        {
            "user_session": ["s1"],
            "first_cart_ts": [datetime(2020, 4, 1, 10, 0, tzinfo=UTC)],
            "max_feature_ts": [datetime(2020, 4, 1, 10, 5, tzinfo=UTC)],
        }
    )
    with pytest.raises(AssertionError, match="Session leakage detected"):
        assert_no_session_leakage(df_bad, "test_split")


def test_cart_abandonment_end_to_end_and_artifacts(tmp_path) -> None:
    settings, cfg = load_settings(data_root=tmp_path)
    generate_synthetic_lakehouse(settings, cfg, n_users=600, n_products=80, force=True)
    build_all_silver(settings, cfg, force=True)

    metrics = train_cart_abandonment(settings, cfg, rebuild_features=True, max_sessions_per_split=5000)
    assert metrics["leakage_checks_passed"] is True
    assert "lightgbm_calibrated" in metrics["test_apr2020_oot"]
    assert (settings.gold_dir / "cart_abandonment_shap.parquet").exists()
    assert (settings.gold_dir / "cart_abandonment_thresholds.parquet").exists()
    assert (settings.artifacts_dir / "metrics" / "cart_abandonment_metrics.json").exists()
