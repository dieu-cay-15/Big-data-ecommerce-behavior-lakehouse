from __future__ import annotations

import json
import re
from typing import Any

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from rich.console import Console

from ecom_lakehouse.config import PipelineConfig, RuntimeSettings

console = Console()

VALID_CAT_RE = re.compile(r"^[a-z][a-z0-9_]*$")

FORECAST_NUMERIC_FEATURES = [
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_7",
    "lag_14",
    "lag_21",
    "lag_28",
    "roll_mean_7",
    "roll_std_7",
    "roll_mean_14",
    "views_lag_1",
    "views_roll_7",
    "carts_lag_1",
    "dau_lag_1",
    "dow",
    "is_weekend",
    "day_of_month",
    "month",
    "is_nov_megapeak",
    "is_covid_regime",
]
FORECAST_CAT_FEATURES = ["series_id"]


def build_daily_category_kpis(settings: RuntimeSettings) -> pd.DataFrame:
    """Aggregate daily KPIs per clean cat_l1 (+ ALL_STORE) from local Silver Parquet via DuckDB."""
    settings.ensure_dirs()
    silver_glob = (settings.silver_dir / "year_month=*" / "*.parquet").as_posix()
    con = duckdb.connect()
    threads = settings.duckdb_threads or 4
    mem_limit = settings.duckdb_memory_limit or "4GB"
    con.execute(f"SET threads = {threads};")
    con.execute(f"SET memory_limit = '{mem_limit}';")

    query = f"""
    WITH clean AS (
        SELECT
            CAST(event_date AS DATE) AS event_date,
            CASE
                WHEN regexp_matches(COALESCE(cat_l1, ''), '^[a-z][a-z0-9_]*$') AND cat_l1 != 'unknown'
                THEN cat_l1 ELSE 'unknown'
            END AS cat_l1,
            event_type,
            price,
            user_id
        FROM read_parquet('{silver_glob}', hive_partitioning=true)
        WHERE NOT is_bot_user
    ),
    by_cat AS (
        SELECT
            event_date,
            cat_l1 AS series_id,
            COUNT(DISTINCT user_id) AS dau,
            SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END) AS views,
            SUM(CASE WHEN event_type = 'cart' THEN 1 ELSE 0 END) AS carts,
            SUM(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS purchases,
            ROUND(SUM(CASE WHEN event_type = 'purchase' THEN price ELSE 0.0 END), 2) AS gmv
        FROM clean
        WHERE cat_l1 != 'unknown'
        GROUP BY event_date, cat_l1
    ),
    all_store AS (
        SELECT
            event_date,
            'ALL_STORE' AS series_id,
            COUNT(DISTINCT user_id) AS dau,
            SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END) AS views,
            SUM(CASE WHEN event_type = 'cart' THEN 1 ELSE 0 END) AS carts,
            SUM(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS purchases,
            ROUND(SUM(CASE WHEN event_type = 'purchase' THEN price ELSE 0.0 END), 2) AS gmv
        FROM clean
        GROUP BY event_date
    )
    SELECT * FROM all_store
    UNION ALL
    SELECT * FROM by_cat
    ORDER BY series_id, event_date
    """
    pdf = con.sql(query).df()
    con.close()
    pl.from_pandas(pdf).write_parquet(settings.gold_dir / "daily_category_kpis.parquet", compression="zstd")
    return pdf


def _complete_daily_panel(raw_pdf: pd.DataFrame) -> pd.DataFrame:
    df = raw_pdf.copy()
    df["event_date"] = pd.to_datetime(df["event_date"]).dt.normalize()
    df["series_id"] = df["series_id"].astype(str)
    valid_series = sorted(
        s for s in df["series_id"].unique() if s == "ALL_STORE" or (s != "unknown" and VALID_CAT_RE.match(s))
    )
    df = df[df["series_id"].isin(valid_series)].copy()

    full_dates = pd.date_range(df["event_date"].min(), df["event_date"].max(), freq="D")
    idx = pd.MultiIndex.from_product([valid_series, full_dates], names=["series_id", "event_date"])
    panel = (
        df.set_index(["series_id", "event_date"])
        .reindex(idx)
        .fillna({"dau": 0.0, "views": 0.0, "carts": 0.0, "purchases": 0.0, "gmv": 0.0})
        .reset_index()
    )
    for col in ["dau", "views", "carts", "purchases", "gmv"]:
        panel[col] = pd.to_numeric(panel[col], errors="coerce").fillna(0.0).astype(float)
    return panel.sort_values(["series_id", "event_date"]).reset_index(drop=True)


def _add_calendar_cols(df: pd.DataFrame) -> pd.DataFrame:
    dt = pd.to_datetime(df["event_date"])
    df["dow"] = dt.dt.day_of_week.astype(np.float32)
    df["is_weekend"] = (dt.dt.day_of_week >= 5).astype(np.float32)
    df["day_of_month"] = dt.dt.day.astype(np.float32)
    df["month"] = dt.dt.month.astype(np.float32)
    df["is_nov_megapeak"] = ((dt.dt.month == 11) & (dt.dt.day.between(14, 18))).astype(np.float32)
    df["is_covid_regime"] = (dt >= pd.Timestamp("2020-03-15")).astype(np.float32)
    return df


def _build_supervised_panel(panel: pd.DataFrame, target_col: str) -> pd.DataFrame:
    """Strictly causal lag & rolling feature engineering (every lag >= 1 day)."""
    df = panel.sort_values(["series_id", "event_date"]).copy()
    g = df.groupby("series_id", sort=False)

    for k in [1, 2, 3, 7, 14, 21, 28]:
        df[f"lag_{k}"] = g[target_col].shift(k)

    shifted = g[target_col].shift(1)
    df["roll_mean_7"] = shifted.groupby(df["series_id"]).transform(lambda s: s.rolling(7, min_periods=1).mean())
    df["roll_std_7"] = (
        shifted.groupby(df["series_id"]).transform(lambda s: s.rolling(7, min_periods=2).std()).fillna(0.0)
    )
    df["roll_mean_14"] = shifted.groupby(df["series_id"]).transform(lambda s: s.rolling(14, min_periods=1).mean())

    df["views_lag_1"] = g["views"].shift(1)
    df["views_roll_7"] = (
        g["views"].shift(1).groupby(df["series_id"]).transform(lambda s: s.rolling(7, min_periods=1).mean())
    )
    df["carts_lag_1"] = g["carts"].shift(1)
    df["dau_lag_1"] = g["dau"].shift(1)

    df = _add_calendar_cols(df)
    for c in FORECAST_NUMERIC_FEATURES:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0).astype(np.float32)
    return df


def _wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = float(np.sum(np.abs(y_true)))
    if denom <= 1e-9:
        return 0.0
    return float(np.sum(np.abs(y_true - y_pred)) / denom * 100.0)


def _smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.abs(y_true) + np.abs(y_pred)
    mask = denom > 1e-9
    if not np.any(mask):
        return 0.0
    return float(np.mean(2.0 * np.abs(y_true[mask] - y_pred[mask]) / denom[mask]) * 100.0)


def train_and_forecast_target(
    panel: pd.DataFrame,
    target_col: str,
    oot_cutoff: pd.Timestamp,
    horizon_days: int = 14,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    sup = _build_supervised_panel(panel, target_col=target_col)
    categories = sorted(sup["series_id"].unique().tolist())
    sup["series_id"] = pd.Categorical(sup["series_id"], categories=categories)

    # Drop cold burn-in first 7 days per series for training stability
    min_train_date = sup["event_date"].min() + pd.Timedelta(days=7)
    train_df = sup[(sup["event_date"] >= min_train_date) & (sup["event_date"] < oot_cutoff)].copy()
    test_df = sup[sup["event_date"] >= oot_cutoff].copy()

    assert (train_df["event_date"] < oot_cutoff).all(), "Temporal leakage in time-series train split!"
    assert (test_df["event_date"] >= oot_cutoff).all(), "Temporal leakage in time-series test split!"

    feat_cols = FORECAST_NUMERIC_FEATURES + FORECAST_CAT_FEATURES
    X_tr = train_df[feat_cols]
    y_tr_log = np.log1p(np.maximum(0.0, train_df[target_col].to_numpy(dtype=float)))
    X_te = test_df[feat_cols]
    y_te = np.maximum(0.0, test_df[target_col].to_numpy(dtype=float))

    models: dict[float, lgb.LGBMRegressor] = {}
    oot_preds_raw: dict[float, np.ndarray] = {}
    for alpha in [0.10, 0.50, 0.90]:
        reg = lgb.LGBMRegressor(
            objective="quantile",
            alpha=alpha,
            n_estimators=260,
            learning_rate=0.04,
            num_leaves=31,
            min_child_samples=15,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
        reg.fit(X_tr, y_tr_log, categorical_feature=FORECAST_CAT_FEATURES)
        models[alpha] = reg
        oot_preds_raw[alpha] = np.expm1(np.clip(reg.predict(X_te), 0.0, 22.0))

    # Enforce non-crossing quantiles: P10 <= P50 <= P90
    q_stack = np.sort(
        np.column_stack([oot_preds_raw[0.10], oot_preds_raw[0.50], oot_preds_raw[0.90]]),
        axis=1,
    )
    oot_out = test_df[["series_id", "event_date"]].copy()
    oot_out["series_id"] = oot_out["series_id"].astype(str)
    oot_out["target"] = target_col
    oot_out["split"] = "oot_apr2020"
    oot_out["actual"] = np.round(y_te, 2)
    oot_out["naive_lag7"] = np.round(np.maximum(0.0, test_df["lag_7"].to_numpy(dtype=float)), 2)
    oot_out["pred_p10"] = np.round(q_stack[:, 0], 2)
    oot_out["pred_p50"] = np.round(q_stack[:, 1], 2)
    oot_out["pred_p90"] = np.round(q_stack[:, 2], 2)

    # Evaluate on ALL_STORE vs Macro Category average
    all_mask = oot_out["series_id"].to_numpy() == "ALL_STORE"
    cat_mask = ~all_mask
    eval_mask = cat_mask if np.any(cat_mask) else np.ones(len(oot_out), dtype=bool)

    y_eval = oot_out.loc[eval_mask, "actual"].to_numpy()
    p50_eval = oot_out.loc[eval_mask, "pred_p50"].to_numpy()
    p10_eval = oot_out.loc[eval_mask, "pred_p10"].to_numpy()
    p90_eval = oot_out.loc[eval_mask, "pred_p90"].to_numpy()
    naive_eval = oot_out.loc[eval_mask, "naive_lag7"].to_numpy()

    coverage_80 = float(np.mean((y_eval >= p10_eval) & (y_eval <= p90_eval)) * 100.0)
    target_metrics = {
        "n_oot_rows": int(len(oot_out)),
        "lgbm_wape_pct": round(_wape(y_eval, p50_eval), 2),
        "naive7_wape_pct": round(_wape(y_eval, naive_eval), 2),
        "lgbm_smape_pct": round(_smape(y_eval, p50_eval), 2),
        "naive7_smape_pct": round(_smape(y_eval, naive_eval), 2),
        "lgbm_mae": round(float(np.mean(np.abs(y_eval - p50_eval))), 2),
        "lgbm_rmse": round(float(np.sqrt(np.mean((y_eval - p50_eval) ** 2))), 2),
        "interval_80_coverage_pct": round(coverage_80, 2),
        "all_store_wape_pct": round(
            _wape(oot_out.loc[all_mask, "actual"].to_numpy(), oot_out.loc[all_mask, "pred_p50"].to_numpy()), 2
        )
        if np.any(all_mask)
        else 0.0,
    }

    # Per-category OOT leaderboard
    cat_rows: list[dict[str, Any]] = []
    for sid, grp in oot_out.groupby("series_id", sort=True):
        ya = grp["actual"].to_numpy()
        yp = grp["pred_p50"].to_numpy()
        yn = grp["naive_lag7"].to_numpy()
        cov = float(np.mean((ya >= grp["pred_p10"].to_numpy()) & (ya <= grp["pred_p90"].to_numpy())) * 100.0)
        cat_rows.append(
            {
                "target": target_col,
                "series_id": str(sid),
                "oot_actual_total": round(float(ya.sum()), 2),
                "oot_pred_p50_total": round(float(yp.sum()), 2),
                "lgbm_wape_pct": round(_wape(ya, yp), 2),
                "naive7_wape_pct": round(_wape(ya, yn), 2),
                "wape_improvement_pts": round(_wape(ya, yn) - _wape(ya, yp), 2),
                "coverage_80_pct": round(cov, 1),
            }
        )
    cat_metrics_df = pd.DataFrame(cat_rows)

    # Re-fit on FULL 7-month history to generate 14-day forward forecast (e.g., 2020-05-01 .. 2020-05-14)
    full_train = sup[sup["event_date"] >= min_train_date].copy()
    full_models: dict[float, lgb.LGBMRegressor] = {}
    for alpha in [0.10, 0.50, 0.90]:
        reg = lgb.LGBMRegressor(
            objective="quantile",
            alpha=alpha,
            n_estimators=260,
            learning_rate=0.04,
            num_leaves=31,
            min_child_samples=15,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
        reg.fit(
            full_train[feat_cols],
            np.log1p(np.maximum(0.0, full_train[target_col].to_numpy(dtype=float))),
            categorical_feature=FORECAST_CAT_FEATURES,
        )
        full_models[alpha] = reg

    # Autoregressive 14-day roll-forward
    work_panel = panel.copy()
    last_date = work_panel["event_date"].max()
    fwd_rows: list[pd.DataFrame] = []
    # Carry recent 7-day average views/carts/dau forward for exogenous lags
    recent_exo = (
        work_panel[work_panel["event_date"] > last_date - pd.Timedelta(days=7)]
        .groupby("series_id", as_index=False)[["dau", "views", "carts"]]
        .mean()
    )

    for step in range(1, horizon_days + 1):
        next_dt = last_date + pd.Timedelta(days=step)
        stub = recent_exo.copy()
        stub["event_date"] = next_dt
        stub["purchases"] = 0.0
        stub["gmv"] = 0.0
        work_panel = pd.concat([work_panel, stub[work_panel.columns]], ignore_index=True)

        step_sup = _build_supervised_panel(work_panel, target_col=target_col)
        step_slice = step_sup[step_sup["event_date"] == next_dt].copy()
        step_slice["series_id"] = pd.Categorical(step_slice["series_id"], categories=categories)
        X_fwd = step_slice[feat_cols]

        q_fwd = np.sort(
            np.column_stack(
                [
                    np.expm1(np.clip(full_models[0.10].predict(X_fwd), 0.0, 22.0)),
                    np.expm1(np.clip(full_models[0.50].predict(X_fwd), 0.0, 22.0)),
                    np.expm1(np.clip(full_models[0.90].predict(X_fwd), 0.0, 22.0)),
                ]
            ),
            axis=1,
        )
        # Feed P50 back into work_panel for subsequent autoregressive steps
        for sid, p50_val in zip(step_slice["series_id"].astype(str), q_fwd[:, 1], strict=False):
            mask = (work_panel["series_id"] == sid) & (work_panel["event_date"] == next_dt)
            work_panel.loc[mask, target_col] = float(p50_val)

        fwd_step_out = pd.DataFrame(
            {
                "series_id": step_slice["series_id"].astype(str).to_numpy(),
                "event_date": next_dt,
                "target": target_col,
                "split": "forecast_next_14d",
                "actual": np.nan,
                "naive_lag7": np.round(np.maximum(0.0, step_slice["lag_7"].to_numpy(dtype=float)), 2),
                "pred_p10": np.round(q_fwd[:, 0], 2),
                "pred_p50": np.round(q_fwd[:, 1], 2),
                "pred_p90": np.round(q_fwd[:, 2], 2),
            }
        )
        fwd_rows.append(fwd_step_out)

    # Also include last 45 days of historical actuals prior to OOT for context charting
    hist_start = oot_cutoff - pd.Timedelta(days=45)
    hist_slice = panel[(panel["event_date"] >= hist_start) & (panel["event_date"] < oot_cutoff)].copy()
    hist_out = pd.DataFrame(
        {
            "series_id": hist_slice["series_id"].astype(str),
            "event_date": hist_slice["event_date"],
            "target": target_col,
            "split": "history",
            "actual": np.round(hist_slice[target_col].to_numpy(dtype=float), 2),
            "naive_lag7": np.nan,
            "pred_p10": np.nan,
            "pred_p50": np.nan,
            "pred_p90": np.nan,
        }
    )

    combined_preds = pd.concat([hist_out, oot_out, *fwd_rows], ignore_index=True)
    return combined_preds, target_metrics, cat_metrics_df


def train_demand_forecasting(
    settings: RuntimeSettings,
    cfg: PipelineConfig,
    rebuild_features: bool = False,
    horizon_days: int = 14,
) -> dict[str, Any]:
    """
    Train Global Multi-Series LightGBM Quantile (P10 / P50 / P90) forecasters
    for daily `gmv` and `purchases` across ALL_STORE + 13 clean cat_l1 categories.
    """
    settings.ensure_dirs()
    daily_cat_path = settings.gold_dir / "daily_category_kpis.parquet"
    if rebuild_features or not daily_cat_path.exists():
        raw_pdf = build_daily_category_kpis(settings)
    else:
        raw_pdf = pl.read_parquet(daily_cat_path).to_pandas()

    panel = _complete_daily_panel(raw_pdf)
    max_dt = panel["event_date"].max()
    # Default OOT cutoff: April 1, 2020 (30 days holdout) or last 30 days
    apr_cutoff = pd.Timestamp("2020-04-01")
    oot_cutoff = apr_cutoff if (max_dt >= apr_cutoff and panel["event_date"].min() < apr_cutoff) else (max_dt - pd.Timedelta(days=29))

    seed = int(cfg.models.get("purchase_pred", {}).get("random_state", 42))
    all_preds: list[pd.DataFrame] = []
    all_cat_metrics: list[pd.DataFrame] = []
    metrics_by_target: dict[str, Any] = {}

    for target_col in ["gmv", "purchases"]:
        preds_df, t_metrics, cat_m_df = train_and_forecast_target(
            panel, target_col=target_col, oot_cutoff=oot_cutoff, horizon_days=horizon_days, seed=seed
        )
        all_preds.append(preds_df)
        all_cat_metrics.append(cat_m_df)
        metrics_by_target[target_col] = t_metrics

    final_preds_df = pd.concat(all_preds, ignore_index=True)
    final_cat_df = pd.concat(all_cat_metrics, ignore_index=True)

    pl.from_pandas(final_preds_df).write_parquet(
        settings.gold_dir / "demand_forecast_predictions.parquet", compression="zstd"
    )
    pl.from_pandas(final_cat_df).write_parquet(
        settings.gold_dir / "demand_forecast_metrics_by_category.parquet", compression="zstd"
    )

    summary = {
        "task": "Multi-Series Daily Category Demand & GMV Quantile Forecasting (P10 / P50 / P90)",
        "leakage_checks_passed": True,
        "n_series": int(panel["series_id"].nunique()),
        "date_min": str(panel["event_date"].min().date()),
        "date_max": str(panel["event_date"].max().date()),
        "oot_cutoff": str(oot_cutoff.date()),
        "forecast_horizon_days": horizon_days,
        "targets": metrics_by_target,
    }
    (settings.artifacts_dir / "metrics" / "demand_forecast_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    g_m = metrics_by_target["gmv"]
    p_m = metrics_by_target["purchases"]
    console.print(
        f"[green]✓ Multi-Series Quantile Forecasting ({summary['n_series']} chuỗi)[/green]: "
        f"GMV WAPE={g_m['lgbm_wape_pct']:.2f}% (vs Naive7 {g_m['naive7_wape_pct']:.2f}%) | "
        f"Purchases WAPE={p_m['lgbm_wape_pct']:.2f}% | Coverage80={g_m['interval_80_coverage_pct']:.1f}%"
    )
    return summary
