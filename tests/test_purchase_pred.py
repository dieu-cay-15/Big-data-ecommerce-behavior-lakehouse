from __future__ import annotations

import polars as pl

from ecom_lakehouse.models.purchase_pred import train_purchase_propensity


def test_purchase_propensity_temporal_training_and_artifacts(lakehouse_env):
    settings, cfg = lakehouse_env
    metrics = train_purchase_propensity(settings, cfg, rebuild_features=True)

    assert metrics["leakage_checks_passed"] is True
    oot = metrics["test_apr2020_oot"]
    lgb_cal = oot["lightgbm_calibrated"]

    # Non-trivial temporal predictive power on structured synthetic personas
    assert 0.55 < lgb_cal["roc_auc"] <= 1.0
    assert lgb_cal["pr_auc"] > lgb_cal["positive_rate"]
    assert lgb_cal["lift_at_10pct"] > 1.2
    assert 0.0 <= lgb_cal["brier_score"] <= 0.5

    shap_df = pl.read_parquet(settings.gold_dir / "purchase_shap_importance.parquet")
    psi_df = pl.read_parquet(settings.gold_dir / "purchase_feature_psi.parquet")
    decile_df = pl.read_parquet(settings.gold_dir / "purchase_decile_lift.parquet")

    assert shap_df.height > 10
    assert psi_df.height > 10
    # Verify discrete priors (e.g. top_cat_l1_cvr_prior) do not produce artificial PSI > 1.0 spikes
    assert float(psi_df["psi_train_vs_apr2020"].max()) < 1.0
    assert decile_df.height == 10
    eltv_df = pl.read_parquet(settings.gold_dir / "purchase_expected_ltv_deciles.parquet")
    assert eltv_df.height == 10
    assert "expected_ltv_two_stage" in metrics
