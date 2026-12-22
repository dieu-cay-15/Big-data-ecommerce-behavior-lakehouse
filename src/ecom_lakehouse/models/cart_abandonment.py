from __future__ import annotations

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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ecom_lakehouse.config import PipelineConfig, RuntimeSettings
from ecom_lakehouse.features.session_abandonment import (
    SESSION_CATEGORICAL_FEATURES,
    SESSION_NUMERIC_FEATURES,
    assert_no_session_leakage,
    build_cart_abandonment_dataset,
)
from ecom_lakehouse.models.evaluation import compute_binary_metrics

console = Console()


def _to_session_frame(df: pl.DataFrame, categories: list[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    pdf = df.select(SESSION_NUMERIC_FEATURES + SESSION_CATEGORICAL_FEATURES).to_pandas()
    for col in SESSION_NUMERIC_FEATURES:
        pdf[col] = pd.to_numeric(pdf[col], errors="coerce").fillna(0.0).astype(np.float32)

    if categories is None:
        cats = sorted(pdf["cat_l1"].fillna("unknown").astype(str).unique().tolist())
        if "unknown" not in cats:
            cats.append("unknown")
    else:
        cats = categories

    cat_series = pdf["cat_l1"].fillna("unknown").astype(str)
    cat_series = cat_series.where(cat_series.isin(cats), "unknown")
    pdf["cat_l1"] = pd.Categorical(cat_series, categories=cats)
    return pdf, cats


def _build_threshold_table(y_true: np.ndarray, y_prob: np.ndarray, cart_prices: np.ndarray) -> pl.DataFrame:
    rows: list[dict[str, Any]] = []
    n_total = max(1, len(y_true))
    n_abandoned_total = max(1, int(y_true.sum()))
    for thr in [0.30, 0.40, 0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90]:
        flagged = y_prob >= thr
        n_flagged = int(flagged.sum())
        tp = int(((flagged) & (y_true == 1)).sum())
        precision = tp / max(1, n_flagged)
        recall = tp / n_abandoned_total
        at_risk_gmv = float(cart_prices[(flagged) & (y_true == 1)].sum())
        rows.append(
            {
                "threshold": round(thr, 2),
                "flagged_sessions": n_flagged,
                "flagged_pct": round(n_flagged / n_total * 100.0, 2),
                "true_abandoned_caught": tp,
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "at_risk_gmv": round(at_risk_gmv, 2),
            }
        )
    return pl.DataFrame(rows)


def train_cart_abandonment(
    settings: RuntimeSettings,
    cfg: PipelineConfig,
    rebuild_features: bool = False,
    max_sessions_per_split: int = 120_000,
) -> dict[str, Any]:
    """
    Train & evaluate strictly point-in-time In-Session Cart Abandonment prediction:
      - Train: 2019-10 .. 2020-02
      - Val (Calibration): 2020-03
      - OOT Test: 2020-04
    """
    settings.ensure_dirs()
    seed = int(cfg.models.get("purchase_pred", {}).get("random_state", 42))

    splits = {
        "train": ["2019-10", "2019-11", "2019-12", "2020-01", "2020-02"],
        "val_mar2020": ["2020-03"],
        "test_apr2020": ["2020-04"],
    }
    loaded: dict[str, pl.DataFrame] = {}
    for split_name, months in splits.items():
        path = settings.features_dir / f"cart_abandonment_{split_name}.parquet"
        if rebuild_features or not path.exists():
            path = build_cart_abandonment_dataset(
                months, split_name, settings, cfg, max_sessions=max_sessions_per_split
            )
        df_s = pl.read_parquet(path)
        assert_no_session_leakage(df_s, split_name=split_name)
        loaded[split_name] = df_s

    train_df = loaded["train"]
    val_df = loaded["val_mar2020"]
    test_df = loaded["test_apr2020"]

    X_train, cats = _to_session_frame(train_df)
    y_train = train_df["target_abandoned"].to_numpy().astype(int)

    X_val, _ = _to_session_frame(val_df, categories=cats)
    y_val = val_df["target_abandoned"].to_numpy().astype(int)
    price_val = val_df["cart_price"].to_numpy().astype(float)

    X_test, _ = _to_session_frame(test_df, categories=cats)
    y_test = test_df["target_abandoned"].to_numpy().astype(int)
    price_test = test_df["cart_price"].to_numpy().astype(float)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), SESSION_NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), SESSION_CATEGORICAL_FEATURES),
        ]
    )
    logreg = Pipeline(
        [("prep", preprocessor), ("clf", LogisticRegression(max_iter=400, class_weight="balanced", random_state=seed))]
    )
    logreg.fit(X_train, y_train)
    val_prob_lr = logreg.predict_proba(X_val)[:, 1]
    test_prob_lr = logreg.predict_proba(X_test)[:, 1]

    pos_count = max(1, int(y_train.sum()))
    neg_count = max(1, int(len(y_train) - pos_count))
    lgbm_model = lgb.LGBMClassifier(
        n_estimators=220,
        learning_rate=0.05,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=min(10.0, neg_count / pos_count),
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    lgbm_model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        categorical_feature=SESSION_CATEGORICAL_FEATURES,
        callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
    )
    val_prob_lgb_raw = lgbm_model.predict_proba(X_val)[:, 1]
    test_prob_lgb_raw = lgbm_model.predict_proba(X_test)[:, 1]

    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(val_prob_lgb_raw, y_val)
    test_prob_lgb_cal = calibrator.transform(test_prob_lgb_raw)

    # SHAP feature importance on OOT test sample
    X_shap = X_test.sample(n=min(1500, len(X_test)), random_state=seed)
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

    shap_df = (
        pl.DataFrame(
            {
                "feature": list(X_test.columns),
                "mean_abs_shap": [round(float(v), 5) for v in np.abs(shap_arr).mean(axis=0)],
                "lgbm_gain_importance": [
                    round(float(v), 2) for v in lgbm_model.booster_.feature_importance(importance_type="gain")
                ],
            }
        )
        .sort("mean_abs_shap", descending=True)
    )
    shap_df.write_parquet(settings.gold_dir / "cart_abandonment_shap.parquet", compression="zstd")

    thr_df = _build_threshold_table(y_test, test_prob_lgb_cal, price_test)
    thr_df.write_parquet(settings.gold_dir / "cart_abandonment_thresholds.parquet", compression="zstd")

    joblib.dump(
        {
            "lgbm_model": lgbm_model,
            "calibrator": calibrator,
            "logreg_baseline": logreg,
            "numeric_features": SESSION_NUMERIC_FEATURES,
            "categorical_features": SESSION_CATEGORICAL_FEATURES,
            "categories": cats,
        },
        settings.artifacts_dir / "models" / "cart_abandonment_lgbm.joblib",
    )

    metrics = {
        "task": "In-Session Cart Abandonment Prediction (Point-in-Time at first_cart_ts)",
        "leakage_checks_passed": True,
        "n_train_sessions": int(len(y_train)),
        "n_val_sessions": int(len(y_val)),
        "n_test_sessions": int(len(y_test)),
        "validation_mar2020": {
            "logistic_regression": compute_binary_metrics(y_val, val_prob_lr, price_val),
            "lightgbm_raw": compute_binary_metrics(y_val, val_prob_lgb_raw, price_val),
        },
        "test_apr2020_oot": {
            "logistic_regression": compute_binary_metrics(y_test, test_prob_lr, price_test),
            "lightgbm_raw": compute_binary_metrics(y_test, test_prob_lgb_raw, price_test),
            "lightgbm_calibrated": compute_binary_metrics(y_test, test_prob_lgb_cal, price_test),
        },
        "top_5_shap_features": shap_df.head(5).to_dicts(),
    }
    (settings.artifacts_dir / "metrics" / "cart_abandonment_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    oot_lgb = metrics["test_apr2020_oot"]["lightgbm_calibrated"]
    console.print(
        f"[green]✓ Trained Cart Abandonment (OOT Apr 2020)[/green]: "
        f"PR-AUC={oot_lgb['pr_auc']:.4f} | ROC-AUC={oot_lgb['roc_auc']:.4f} | Brier={oot_lgb['brier_score']:.4f}"
    )
    return metrics
