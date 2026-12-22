from __future__ import annotations

import inspect
import json
import warnings
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
import shap
from rich.console import Console
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ecom_lakehouse.config import PipelineConfig, RuntimeSettings
from ecom_lakehouse.features.purchase_dataset import (
    PURCHASE_CATEGORICAL_FEATURES,
    PURCHASE_NUMERIC_FEATURES,
    build_purchase_window_dataset,
)
from ecom_lakehouse.features.temporal_windows import TemporalWindow
from ecom_lakehouse.models.evaluation import (
    assert_no_temporal_leakage,
    compute_binary_metrics,
    compute_psi,
)

console = Console()


def _to_lgbm_frame(df: pl.DataFrame, categories: list[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    pdf = df.select(PURCHASE_NUMERIC_FEATURES + PURCHASE_CATEGORICAL_FEATURES).to_pandas()
    for c in PURCHASE_NUMERIC_FEATURES:
        pdf[c] = pd.to_numeric(pdf[c], errors="coerce").fillna(0.0).astype(np.float32)

    if categories is None:
        cats = sorted(pdf["top_cat_l1"].fillna("unknown").astype(str).unique().tolist())
        if "unknown" not in cats:
            cats.append("unknown")
    else:
        cats = categories

    cat_series = pdf["top_cat_l1"].fillna("unknown").astype(str)
    cat_series = cat_series.where(cat_series.isin(cats), "unknown")
    pdf["top_cat_l1"] = pd.Categorical(cat_series, categories=cats)
    return pdf, cats


def _build_decile_lift_table(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    future_gmv: np.ndarray,
) -> pl.DataFrame:
    order = np.argsort(-y_prob)
    n = len(y_true)
    y_sorted = y_true[order]
    p_sorted = y_prob[order]
    gmv_sorted = future_gmv[order]

    total_buyers = max(1, int(y_sorted.sum()))
    total_gmv = max(1.0, float(gmv_sorted.sum()))
    base_rate = float(y_sorted.mean()) or 1e-6

    rows = []
    cum_buyers = 0
    cum_gmv = 0.0
    for d in range(1, 11):
        start = int((d - 1) * n / 10)
        end = int(d * n / 10)
        seg_y = y_sorted[start:end]
        seg_p = p_sorted[start:end]
        seg_gmv = gmv_sorted[start:end]
        buyers = int(seg_y.sum())
        gmv = float(seg_gmv.sum())
        cum_buyers += buyers
        cum_gmv += gmv
        rate = float(seg_y.mean()) if len(seg_y) > 0 else 0.0
        rows.append(
            {
                "decile": d,
                "n_users": len(seg_y),
                "min_score": round(float(seg_p.min()), 4) if len(seg_p) else 0.0,
                "avg_score": round(float(seg_p.mean()), 4) if len(seg_p) else 0.0,
                "actual_buyers": buyers,
                "actual_conversion_rate": round(rate, 4),
                "lift_vs_random": round(rate / base_rate, 3),
                "cum_buyers_captured_pct": round(cum_buyers / total_buyers * 100.0, 2),
                "segment_gmv": round(gmv, 2),
                "cum_gmv_captured_pct": round(cum_gmv / total_gmv * 100.0, 2),
            }
        )
    return pl.DataFrame(rows)


def train_purchase_propensity(
    settings: RuntimeSettings,
    cfg: PipelineConfig,
    rebuild_features: bool = False,
) -> dict[str, Any]:
    """
    Train & evaluate strictly leakage-free Next-30-Day Repeat-Purchase Propensity models:
      - Stacked Temporal Train Windows (Jan + Feb 2020 targets)
      - Temporal Validation Window (Mar 2020 — early COVID-19)
      - Temporal Out-of-Time Test Window (Apr 2020 — peak COVID-19 lockdown)
    Models: LogisticRegression baseline vs. LightGBM + Isotonic Calibration + SHAP + PSI Drift.
    """
    settings.ensure_dirs()
    p_cfg = cfg.models["purchase_pred"]
    max_users = int(p_cfg.get("max_train_users_per_window", 300000))
    seed = int(p_cfg.get("random_state", 42))

    train_dfs: list[pl.DataFrame] = []
    for w_spec in cfg.train_windows:
        w = TemporalWindow.from_spec(w_spec)
        path = settings.features_dir / f"purchase_{w.name}.parquet"
        if rebuild_features or not path.exists():
            path = build_purchase_window_dataset(w, settings, cfg, max_users=max_users)
        df_w = pl.read_parquet(path)
        assert_no_temporal_leakage(df_w, split_name=w.name)
        train_dfs.append(df_w)

    val_w = TemporalWindow.from_spec(cfg.val_window)
    val_path = settings.features_dir / f"purchase_{val_w.name}.parquet"
    if rebuild_features or not val_path.exists():
        val_path = build_purchase_window_dataset(val_w, settings, cfg, max_users=max_users)
    val_df = pl.read_parquet(val_path)
    assert_no_temporal_leakage(val_df, split_name=val_w.name)

    test_w = TemporalWindow.from_spec(cfg.test_window)
    test_path = settings.features_dir / f"purchase_{test_w.name}.parquet"
    if rebuild_features or not test_path.exists():
        test_path = build_purchase_window_dataset(test_w, settings, cfg, max_users=max_users)
    test_df = pl.read_parquet(test_path)
    assert_no_temporal_leakage(test_df, split_name=test_w.name)

    train_df = pl.concat(train_dfs, how="vertical")

    X_train, cats = _to_lgbm_frame(train_df)
    y_train = train_df["target_purchase_next_30d"].to_numpy().astype(int)
    gmv_train = train_df["future_gmv_30d"].to_numpy().astype(float)

    X_val, _ = _to_lgbm_frame(val_df, categories=cats)
    y_val = val_df["target_purchase_next_30d"].to_numpy().astype(int)
    gmv_val = val_df["future_gmv_30d"].to_numpy().astype(float)

    X_test, _ = _to_lgbm_frame(test_df, categories=cats)
    y_test = test_df["target_purchase_next_30d"].to_numpy().astype(int)
    gmv_test = test_df["future_gmv_30d"].to_numpy().astype(float)

    # 1. Baseline: Logistic Regression
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
                PURCHASE_NUMERIC_FEATURES,
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                PURCHASE_CATEGORICAL_FEATURES,
            ),
        ]
    )
    logreg = Pipeline(
        [
            ("prep", preprocessor),
            ("clf", LogisticRegression(max_iter=500, class_weight="balanced", random_state=seed)),
        ]
    )
    logreg.fit(X_train, y_train)
    val_prob_lr = logreg.predict_proba(X_val)[:, 1]
    test_prob_lr = logreg.predict_proba(X_test)[:, 1]

    # 2. Primary Model: LightGBM with early stopping on Temporal Validation (Mar 2020)
    lgbm_params = dict(p_cfg.get("lgbm_params", {}))
    pos_count = max(1, int(y_train.sum()))
    neg_count = max(1, int(len(y_train) - pos_count))
    lgbm_params.setdefault("scale_pos_weight", min(20.0, neg_count / pos_count))

    lgbm_model = lgb.LGBMClassifier(**lgbm_params)
    fit_params = inspect.signature(lgbm_model.fit).parameters
    fit_kwargs: dict[str, Any] = {
        "categorical_feature": PURCHASE_CATEGORICAL_FEATURES,
        "callbacks": [lgb.early_stopping(stopping_rounds=40, verbose=False)],
    }
    if "eval_X" in fit_params and "eval_y" in fit_params:
        fit_kwargs["eval_X"] = (X_val,)
        fit_kwargs["eval_y"] = (y_val,)
    else:
        fit_kwargs["eval_set"] = [(X_val, y_val)]

    lgbm_model.fit(X_train, y_train, **fit_kwargs)

    val_prob_lgb_raw = lgbm_model.predict_proba(X_val)[:, 1]
    test_prob_lgb_raw = lgbm_model.predict_proba(X_test)[:, 1]

    # 3. Post-hoc Isotonic Probability Calibration fitted on Validation (Mar 2020)
    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(val_prob_lgb_raw, y_val)
    test_prob_lgb_cal = calibrator.transform(test_prob_lgb_raw)

    # 4. SHAP Global Feature Importance on a sample of Out-of-Time Test users
    shap_sample_n = min(1500, len(X_test))
    X_shap = X_test.sample(n=shap_sample_n, random_state=seed)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="LightGBM binary classifier with TreeExplainer")
        explainer = shap.TreeExplainer(lgbm_model)
        shap_vals = explainer.shap_values(X_shap)
    if isinstance(shap_vals, list):
        shap_arr = np.asarray(shap_vals[1])
    elif shap_vals.ndim == 3:
        shap_arr = shap_vals[:, :, 1]
    else:
        shap_arr = np.asarray(shap_vals)

    mean_abs_shap = np.abs(shap_arr).mean(axis=0)
    shap_df = (
        pl.DataFrame(
            {
                "feature": list(X_test.columns),
                "mean_abs_shap": [round(float(v), 5) for v in mean_abs_shap],
                "lgbm_gain_importance": [
                    round(float(v), 2) for v in lgbm_model.booster_.feature_importance(importance_type="gain")
                ],
            }
        )
        .sort("mean_abs_shap", descending=True)
    )
    shap_df.write_parquet(settings.gold_dir / "purchase_shap_importance.parquet", compression="zstd")

    # 5. COVID-19 Distribution Drift Audit (PSI: Train Oct-Feb vs Test Apr 2020)
    psi_rows = []
    for feat in PURCHASE_NUMERIC_FEATURES:
        psi_val = compute_psi(X_train[feat].to_numpy(), X_test[feat].to_numpy())
        status = "stable" if psi_val < 0.10 else ("moderate_drift" if psi_val < 0.25 else "significant_drift")
        psi_rows.append(
            {
                "feature": feat,
                "psi_train_vs_apr2020": round(psi_val, 5),
                "drift_status": status,
                "train_mean": round(float(X_train[feat].mean()), 3),
                "test_apr_mean": round(float(X_test[feat].mean()), 3),
            }
        )
    psi_df = pl.DataFrame(psi_rows).sort("psi_train_vs_apr2020", descending=True)
    psi_df.write_parquet(settings.gold_dir / "purchase_feature_psi.parquet", compression="zstd")

    # 6. Top-Decile Business Lift table (using calibrated probabilities)
    decile_df = _build_decile_lift_table(y_test, test_prob_lgb_cal, gmv_test)
    decile_df.write_parquet(settings.gold_dir / "purchase_decile_lift.parquet", compression="zstd")

    # 7. Two-Stage Expected LTV (Stage 2: E[GMV | Purchase]) -> P(mua) * E[GMV | mua]
    buy_tr = (y_train == 1) & (gmv_train > 0)
    buy_te = (y_test == 1) & (gmv_test > 0)
    gmv_reg = None
    expected_ltv_summary: dict[str, Any] = {}
    if int(buy_tr.sum()) >= 20:
        gmv_reg = lgb.LGBMRegressor(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
        gmv_reg.fit(
            X_train.loc[buy_tr],
            np.log1p(gmv_train[buy_tr]),
            categorical_feature=PURCHASE_CATEGORICAL_FEATURES,
        )
        pred_cond_gmv = np.expm1(np.clip(gmv_reg.predict(X_test), 0.0, 15.0))
        expected_ltv_test = test_prob_lgb_cal * pred_cond_gmv
        eltv_decile_df = _build_decile_lift_table(y_test, expected_ltv_test, gmv_test)
        eltv_decile_df.write_parquet(settings.gold_dir / "purchase_expected_ltv_deciles.parquet", compression="zstd")

        if int(buy_te.sum()) >= 5:
            cond_rmse = float(root_mean_squared_error(gmv_test[buy_te], pred_cond_gmv[buy_te]))
            cond_mae = float(mean_absolute_error(gmv_test[buy_te], pred_cond_gmv[buy_te]))
            cond_r2 = float(r2_score(gmv_test[buy_te], pred_cond_gmv[buy_te]))
        else:
            cond_rmse, cond_mae, cond_r2 = 0.0, 0.0, 0.0

        expected_ltv_summary = {
            "n_train_buyers": int(buy_tr.sum()),
            "n_test_buyers": int(buy_te.sum()),
            "cond_gmv_rmse": round(cond_rmse, 2),
            "cond_gmv_mae": round(cond_mae, 2),
            "cond_gmv_r2": round(cond_r2, 4),
            "top_10pct_gmv_captured_by_prob": float(decile_df.filter(pl.col("decile") == 1)["cum_gmv_captured_pct"][0]),
            "top_10pct_gmv_captured_by_eltv": float(eltv_decile_df.filter(pl.col("decile") == 1)["cum_gmv_captured_pct"][0]),
            "top_20pct_gmv_captured_by_prob": float(decile_df.filter(pl.col("decile") == 2)["cum_gmv_captured_pct"][0]),
            "top_20pct_gmv_captured_by_eltv": float(eltv_decile_df.filter(pl.col("decile") == 2)["cum_gmv_captured_pct"][0]),
        }

    # Persist artifacts
    model_path = settings.artifacts_dir / "models" / "purchase_propensity_lgbm.joblib"
    joblib.dump(
        {
            "lgbm_model": lgbm_model,
            "calibrator": calibrator,
            "gmv_regressor": gmv_reg,
            "logreg_baseline": logreg,
            "numeric_features": PURCHASE_NUMERIC_FEATURES,
            "categorical_features": PURCHASE_CATEGORICAL_FEATURES,
            "categories": cats,
        },
        model_path,
    )

    metrics = {
        "task": "Next-30-Day Repeat-Purchase Propensity (Binary Classification)",
        "leakage_checks_passed": True,
        "splits": {
            "train": [w.name for w in cfg.train_windows],
            "val": val_w.name,
            "test": test_w.name,
        },
        "validation_mar2020": {
            "logistic_regression": compute_binary_metrics(y_val, val_prob_lr, gmv_val),
            "lightgbm_raw": compute_binary_metrics(y_val, val_prob_lgb_raw, gmv_val),
        },
        "test_apr2020_oot": {
            "logistic_regression": compute_binary_metrics(y_test, test_prob_lr, gmv_test),
            "lightgbm_raw": compute_binary_metrics(y_test, test_prob_lgb_raw, gmv_test),
            "lightgbm_calibrated": compute_binary_metrics(y_test, test_prob_lgb_cal, gmv_test),
        },
        "top_5_shap_features": shap_df.head(5).to_dicts(),
        "max_feature_psi": float(psi_df["psi_train_vs_apr2020"].max()) if psi_df.height else 0.0,
        "expected_ltv_two_stage": expected_ltv_summary,
    }
    metrics_path = settings.artifacts_dir / "metrics" / "purchase_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    oot_lgb = metrics["test_apr2020_oot"]["lightgbm_calibrated"]
    oot_lr = metrics["test_apr2020_oot"]["logistic_regression"]
    console.print(
        f"[green]✓ Trained Purchase Propensity (OOT Apr 2020)[/green]: "
        f"LightGBM PR-AUC={oot_lgb['pr_auc']:.4f} / ROC-AUC={oot_lgb['roc_auc']:.4f} / Lift@10%={oot_lgb['lift_at_10pct']:.2f}x "
        f"(vs LogReg PR-AUC={oot_lr['pr_auc']:.4f})"
    )
    return metrics
