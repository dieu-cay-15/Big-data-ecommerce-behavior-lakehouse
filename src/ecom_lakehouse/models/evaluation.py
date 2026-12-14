from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import polars as pl
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)


def assert_no_temporal_leakage(df: pl.DataFrame, split_name: str = "") -> None:
    """
    Hard invariant guard verifying strict point-in-time separation:
      1. Every feature event timestamp < cutoff_ts
      2. Every label purchase timestamp >= cutoff_ts
    Raises AssertionError immediately if any leakage is detected.
    """
    if "max_feature_ts" not in df.columns or "cutoff_ts" not in df.columns:
        raise AssertionError(f"[{split_name}] Missing audit columns max_feature_ts / cutoff_ts")

    bad_features = df.filter(pl.col("max_feature_ts") >= pl.col("cutoff_ts")).height
    if bad_features > 0:
        raise AssertionError(
            f"[{split_name}] TEMPORAL LEAKAGE DETECTED: {bad_features} rows have max_feature_ts >= cutoff_ts"
        )

    if "min_label_ts" in df.columns:
        bad_labels = df.filter(
            pl.col("min_label_ts").is_not_null() & (pl.col("min_label_ts") < pl.col("cutoff_ts"))
        ).height
        if bad_labels > 0:
            raise AssertionError(
                f"[{split_name}] LABEL WINDOW LEAKAGE DETECTED: {bad_labels} rows have min_label_ts < cutoff_ts"
            )


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    future_gmv: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute imbalanced classification, calibration, and top-decile business lift metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)

    pos_rate = float(y_true.mean())
    roc_auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.5
    pr_auc = float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else pos_rate
    brier = float(brier_score_loss(y_true, y_prob))
    ll = float(log_loss(y_true, y_prob, labels=[0, 1]))

    # Top-10% lift
    n = len(y_true)
    top_k = max(1, int(math.ceil(0.10 * n)))
    order = np.argsort(-y_prob)
    top_idx = order[:top_k]
    top_decile_rate = float(y_true[top_idx].mean())
    lift_at_10pct = float(top_decile_rate / pos_rate) if pos_rate > 0 else 1.0
    buyers_captured_top10 = float(y_true[top_idx].sum() / max(1, y_true.sum()))

    gmv_captured_top10 = None
    if future_gmv is not None and float(np.sum(future_gmv)) > 0:
        gmv_arr = np.asarray(future_gmv, dtype=float)
        gmv_captured_top10 = round(float(gmv_arr[top_idx].sum() / gmv_arr.sum()), 4)

    # Calibration curve (10 quantile bins)
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=min(10, max(2, n // 50)), strategy="quantile")

    return {
        "n_samples": int(n),
        "positive_rate": round(pos_rate, 5),
        "pr_auc": round(pr_auc, 5),
        "roc_auc": round(roc_auc, 5),
        "brier_score": round(brier, 5),
        "log_loss": round(ll, 5),
        "lift_at_10pct": round(lift_at_10pct, 3),
        "buyers_captured_top10pct": round(buyers_captured_top10, 4),
        "gmv_captured_top10pct": gmv_captured_top10,
        "calibration_bins": [
            {"mean_pred": round(float(p), 4), "fraction_pos": round(float(t), 4)}
            for p, t in zip(prob_pred, prob_true, strict=False)
        ],
    }


def compute_psi(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10) -> float:
    """
    Compute Laplace-smoothed Population Stability Index (PSI) between baseline (expected)
    and target (actual). Handles low-cardinality / discrete numeric features cleanly
    without artificial empty-bin spikes.
      PSI < 0.10 : No significant drift
      0.10 - 0.25: Moderate drift (monitor)
      >= 0.25    : Significant drift (retrain / investigate)
    """
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)
    exp = exp[np.isfinite(exp)]
    act = act[np.isfinite(act)]
    if len(exp) == 0 or len(act) == 0:
        return 0.0

    lo = float(min(exp.min(), act.min()))
    hi = float(max(exp.max(), act.max()))
    if hi - lo <= 1e-12:
        return 0.0

    n_unique_exp = len(np.unique(np.round(exp, 6)))
    med = float(np.median(exp))
    q05, q95 = np.quantile(exp, [0.05, 0.95])
    rel_spread = (q95 - q05) / (abs(med) + 1e-6)

    # Discrete / target-prior features (<= 50 distinct levels or tight prior band):
    # use padded uniform bins so tiny 0.002 prior shifts don't hop razor-thin boundaries.
    if n_unique_exp <= 50 or rel_spread < 0.25:
        pad = max(0.02 * abs(med), 0.15 * (hi - lo), 1e-3)
        k_target = min(n_bins, max(4, min(8, n_unique_exp)))
        edges = np.linspace(lo - pad, hi + pad, k_target + 1)
    else:
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.unique(np.quantile(exp, quantiles))
        if len(edges) < 2:
            return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp, bins=edges)
    act_counts, _ = np.histogram(act, bins=edges)

    k_bins = len(exp_counts)
    # 0.5%-equivalent prior mass floor prevents single-bin artificial spikes
    alpha = max(1.0, 0.005 * len(exp))
    alpha_act = max(1.0, 0.005 * len(act))
    exp_pct = (exp_counts + alpha) / (len(exp) + k_bins * alpha)
    act_pct = (act_counts + alpha_act) / (len(act) + k_bins * alpha_act)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def evaluate_ranking(
    recommendations: dict[int, Sequence[int]],
    ground_truth: dict[int, set[int]],
    catalog_size: int,
    k: int = 10,
) -> dict[str, float]:
    """Compute standard Top-K offline ranking metrics: Recall@K, NDCG@K, MAP@K, HitRate@K, Coverage."""
    recalls: list[float] = []
    ndcgs: list[float] = []
    aps: list[float] = []
    hits: list[float] = []
    recommended_items: set[int] = set()

    for uid, truth_items in ground_truth.items():
        if not truth_items:
            continue
        preds = list(recommendations.get(uid, []))[:k]
        recommended_items.update(preds)

        n_hit = 0
        dcg = 0.0
        ap_sum = 0.0
        for rank_idx, item in enumerate(preds, start=1):
            if item in truth_items:
                n_hit += 1
                dcg += 1.0 / math.log2(rank_idx + 1)
                ap_sum += n_hit / rank_idx

        ideal_hits = min(k, len(truth_items))
        idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_hits + 1))

        recalls.append(n_hit / len(truth_items))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)
        aps.append(ap_sum / ideal_hits if ideal_hits > 0 else 0.0)
        hits.append(1.0 if n_hit > 0 else 0.0)

    return {
        "n_eval_users": len(recalls),
        f"recall@{k}": round(float(np.mean(recalls)) if recalls else 0.0, 5),
        f"ndcg@{k}": round(float(np.mean(ndcgs)) if ndcgs else 0.0, 5),
        f"map@{k}": round(float(np.mean(aps)) if aps else 0.0, 5),
        f"hit_rate@{k}": round(float(np.mean(hits)) if hits else 0.0, 5),
        f"coverage@{k}": round(len(recommended_items) / max(1, catalog_size), 5),
        "n_unique_recommended_items": len(recommended_items),
    }
