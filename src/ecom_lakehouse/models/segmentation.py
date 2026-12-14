from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import polars as pl
from rich.console import Console
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import RobustScaler

from ecom_lakehouse.config import PipelineConfig, RuntimeSettings
from ecom_lakehouse.features.user_rfm import build_user_rfm_snapshot
from ecom_lakehouse.ingestion.bronze_to_silver import silver_month_has_parquet

console = Console()

RFM_CLUSTER_FEATURES: list[str] = [
    "recency_days",
    "n_sessions",
    "n_views",
    "n_carts",
    "n_purchases",
    "total_spend",
    "avg_viewed_price",
    "unique_products",
    "cart_to_view_ratio",
    "purchase_to_view_ratio",
]

LOG1P_FEATURES: set[str] = {
    "recency_days",
    "n_sessions",
    "n_views",
    "n_carts",
    "n_purchases",
    "total_spend",
    "avg_viewed_price",
    "unique_products",
}


def _prepare_matrix(df: pl.DataFrame) -> np.ndarray:
    cols = []
    for c in RFM_CLUSTER_FEATURES:
        arr = df[c].fill_null(0.0).to_numpy().astype(float)
        arr = np.clip(arr, 0.0, None)
        if c in LOG1P_FEATURES:
            arr = np.log1p(arr)
        cols.append(arr)
    return np.column_stack(cols)


def _assign_business_names(profile_df: pl.DataFrame) -> dict[int, str]:
    """Deterministically name clusters by economic value and engagement intensity."""
    rows = profile_df.sort("avg_total_spend", descending=True).to_dicts()
    n = len(rows)
    names: dict[int, str] = {}

    if n == 0:
        return names

    # Highest spend cluster = Champions / VIP Buyers
    names[int(rows[0]["cluster_id"])] = "Champions / VIP Buyers"

    remaining = rows[1:]
    if remaining:
        # Lowest engagement / highest recency among remaining = Dormant / One-Time Browsers
        dormant = sorted(remaining, key=lambda r: (r["avg_total_spend"], r["avg_n_sessions"], -r["avg_recency_days"]))[0]
        names[int(dormant["cluster_id"])] = "Casual / One-Time Browsers"
        remaining = [r for r in remaining if int(r["cluster_id"]) != int(dormant["cluster_id"])]

    if remaining:
        # Highest purchase or cart ratio among middle = High-Intent Shoppers
        high_intent = sorted(
            remaining,
            key=lambda r: (r["avg_purchase_to_view"], r["avg_cart_to_view"], r["avg_total_spend"]),
            reverse=True,
        )[0]
        names[int(high_intent["cluster_id"])] = "High-Intent Shoppers"
        remaining = [r for r in remaining if int(r["cluster_id"]) != int(high_intent["cluster_id"])]

    fallback_labels = [
        "Active Window Shoppers",
        "Price-Conscious Explorers",
        "Emerging Loyalists",
    ]
    for idx, r in enumerate(remaining):
        names[int(r["cluster_id"])] = fallback_labels[idx % len(fallback_labels)]

    return names


def train_user_segmentation(
    settings: RuntimeSettings,
    cfg: PipelineConfig,
    snapshot_months: list[str] | None = None,
) -> dict[str, Any]:
    """
    Train strictly USER-LEVEL RFM + Behavioral K-Means segmentation across multiple
    monthly snapshots, validate k with Silhouette & Davies-Bouldin, and compute the
    User Segment Migration Matrix over time.
    """
    settings.ensure_dirs()
    seg_cfg = cfg.models["segmentation"]
    months = snapshot_months or list(seg_cfg["snapshot_months"])
    k_candidates = [int(k) for k in seg_cfg["k_candidates"]]
    default_k = int(seg_cfg.get("default_k", 4))
    sample_n = int(seg_cfg.get("sample_size_for_selection", 50000))
    seed = int(seg_cfg.get("random_state", 42))

    # Build/load user-level RFM snapshots (gracefully skipping months outside available Silver range)
    snapshot_dfs: dict[str, pl.DataFrame] = {}
    candidate_months = list(months)
    available_silver = [m.id for m in cfg.months if silver_month_has_parquet(settings, m.id)]
    if available_silver and not any(m in available_silver for m in candidate_months):
        candidate_months = available_silver

    for m in candidate_months:
        rfm_path = settings.features_dir / f"user_rfm_{m}.parquet"
        if not rfm_path.exists():
            rfm_path = build_user_rfm_snapshot(m, settings, cfg)
        df_m = pl.read_parquet(rfm_path)
        if df_m.height == 0:
            continue
        # Hard invariant: strictly 1 row per unique user_id (never event-level!)
        assert df_m.height == df_m["user_id"].n_unique(), (
            f"RFM snapshot {m} violated 1-row-per-user invariant: "
            f"{df_m.height} rows vs {df_m['user_id'].n_unique()} unique users"
        )
        snapshot_dfs[m] = df_m

    if not snapshot_dfs:
        raise RuntimeError("No non-empty User RFM snapshots could be built from available Silver data.")
    months = list(snapshot_dfs.keys())

    # Fit scaler + KMeans on the latest reference snapshot (or largest snapshot)
    ref_month = months[-1]
    ref_df = snapshot_dfs[ref_month]
    X_ref = _prepare_matrix(ref_df)

    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X_ref)

    # Subsample for fast Silhouette / Davies-Bouldin selection
    rng = np.random.default_rng(seed)
    if len(X_scaled) > sample_n:
        idx = rng.choice(len(X_scaled), size=sample_n, replace=False)
        X_sel = X_scaled[idx]
    else:
        X_sel = X_scaled

    k_eval: list[dict[str, Any]] = []
    for k in k_candidates:
        if k >= len(X_sel):
            continue
        km_try = MiniBatchKMeans(n_clusters=k, random_state=seed, batch_size=4096, n_init=10)
        labels = km_try.fit_predict(X_sel)
        if len(np.unique(labels)) < 2:
            continue
        sil = float(silhouette_score(X_sel, labels, sample_size=min(10000, len(X_sel)), random_state=seed))
        dbi = float(davies_bouldin_score(X_sel, labels))
        k_eval.append(
            {
                "k": k,
                "inertia": round(float(km_try.inertia_), 2),
                "silhouette_score": round(sil, 5),
                "davies_bouldin_index": round(dbi, 5),
            }
        )

    # Choose default_k if competitive, otherwise pick best Silhouette within [3..5]
    chosen_k = default_k if any(r["k"] == default_k for r in k_eval) else k_eval[0]["k"]
    final_km = MiniBatchKMeans(n_clusters=chosen_k, random_state=seed, batch_size=4096, n_init=15)
    final_km.fit(X_scaled)

    # Assign clusters to reference month first to derive canonical business names
    ref_labels = final_km.predict(X_scaled)
    ref_assigned = ref_df.with_columns(pl.Series("cluster_id", ref_labels.astype(int)))

    ref_profile = (
        ref_assigned.group_by("cluster_id")
        .agg(
            pl.len().alias("unique_users"),
            pl.col("total_spend").mean().round(2).alias("avg_total_spend"),
            pl.col("total_spend").sum().round(2).alias("segment_gmv"),
            pl.col("n_purchases").mean().round(3).alias("avg_purchases"),
            pl.col("n_sessions").mean().round(2).alias("avg_n_sessions"),
            pl.col("n_views").mean().round(2).alias("avg_n_views"),
            pl.col("recency_days").mean().round(2).alias("avg_recency_days"),
            pl.col("avg_viewed_price").mean().round(2).alias("avg_viewed_price"),
            pl.col("cart_to_view_ratio").mean().round(4).alias("avg_cart_to_view"),
            pl.col("purchase_to_view_ratio").mean().round(4).alias("avg_purchase_to_view"),
        )
    )
    name_map = _assign_business_names(ref_profile)

    # Transform all snapshot months using the SAME fitted scaler & K-Means for consistent tracking
    all_assignments: list[pl.DataFrame] = []
    all_profiles: list[pl.DataFrame] = []
    for m in months:
        df_m = snapshot_dfs[m]
        X_m = scaler.transform(_prepare_matrix(df_m))
        c_ids = final_km.predict(X_m).astype(int)
        c_names = [name_map[int(c)] for c in c_ids]
        assigned_m = df_m.with_columns(
            pl.Series("cluster_id", c_ids),
            pl.Series("segment_name", c_names),
        )
        all_assignments.append(
            assigned_m.select(
                "user_id",
                "snapshot_month",
                "cluster_id",
                "segment_name",
                "recency_days",
                "n_sessions",
                "n_views",
                "n_carts",
                "n_purchases",
                "total_spend",
                "avg_viewed_price",
                "top_cat_l1",
            )
        )
        total_u = assigned_m.height
        total_gmv = float(assigned_m["total_spend"].sum()) or 1.0
        prof_m = (
            assigned_m.group_by(["snapshot_month", "cluster_id", "segment_name"])
            .agg(
                pl.len().alias("unique_users"),
                (pl.len() / total_u * 100.0).round(2).alias("user_share_pct"),
                pl.col("total_spend").sum().round(2).alias("segment_gmv"),
                (pl.col("total_spend").sum() / total_gmv * 100.0).round(2).alias("gmv_share_pct"),
                pl.col("total_spend").mean().round(2).alias("avg_total_spend"),
                pl.col("n_purchases").mean().round(3).alias("avg_purchases"),
                pl.col("n_sessions").mean().round(2).alias("avg_n_sessions"),
                pl.col("n_views").mean().round(2).alias("avg_n_views"),
                pl.col("recency_days").mean().round(2).alias("avg_recency_days"),
                pl.col("avg_viewed_price").mean().round(2).alias("avg_viewed_price"),
                pl.col("cart_to_view_ratio").mean().round(4).alias("avg_cart_to_view"),
                pl.col("purchase_to_view_ratio").mean().round(4).alias("avg_purchase_to_view"),
            )
            .sort(["snapshot_month", "avg_total_spend"], descending=[False, True])
        )
        all_profiles.append(prof_m)

    assignments_df = pl.concat(all_assignments, how="vertical")
    profiles_df = pl.concat(all_profiles, how="vertical")

    # Compute Month-over-Month Segment Migration Matrix for consecutive snapshots
    migration_frames: list[pl.DataFrame] = []
    for m_from, m_to in zip(months[:-1], months[1:], strict=False):
        df_from = assignments_df.filter(pl.col("snapshot_month") == m_from).select(
            "user_id", pl.col("segment_name").alias("from_segment")
        )
        df_to = assignments_df.filter(pl.col("snapshot_month") == m_to).select(
            "user_id", pl.col("segment_name").alias("to_segment")
        )
        joined = df_from.join(df_to, on="user_id", how="left").with_columns(
            pl.col("to_segment").fill_null("Churned / Inactive")
        )
        counts = joined.group_by(["from_segment", "to_segment"]).agg(pl.len().alias("user_count"))
        totals = counts.group_by("from_segment").agg(pl.col("user_count").sum().alias("from_total"))
        mig = (
            counts.join(totals, on="from_segment")
            .with_columns(
                pl.lit(f"{m_from} -> {m_to}").alias("transition"),
                (pl.col("user_count") / pl.col("from_total")).round(5).alias("transition_prob"),
            )
            .select("transition", "from_segment", "to_segment", "user_count", "from_total", "transition_prob")
            .sort(["from_segment", "transition_prob"], descending=[False, True])
        )
        migration_frames.append(mig)

    migration_df = pl.concat(migration_frames, how="vertical") if migration_frames else pl.DataFrame()

    # Persist Gold tables + model artifacts
    assignments_path = settings.gold_dir / "user_segments.parquet"
    profiles_path = settings.gold_dir / "segment_profiles.parquet"
    migration_path = settings.gold_dir / "segment_migration.parquet"
    assignments_df.write_parquet(assignments_path, compression="zstd")
    profiles_df.write_parquet(profiles_path, compression="zstd")
    if migration_df.height > 0:
        migration_df.write_parquet(migration_path, compression="zstd")

    model_path = settings.artifacts_dir / "models" / "segmentation_kmeans.joblib"
    joblib.dump(
        {
            "scaler": scaler,
            "kmeans": final_km,
            "features": RFM_CLUSTER_FEATURES,
            "name_map": name_map,
            "reference_month": ref_month,
        },
        model_path,
    )

    chosen_eval = next((r for r in k_eval if r["k"] == chosen_k), k_eval[0] if k_eval else {})
    metrics = {
        "model": "User-Level RFM + Behavioral MiniBatchKMeans",
        "reference_month": ref_month,
        "snapshot_months": months,
        "chosen_k": chosen_k,
        "reference_unique_users": int(ref_df.height),
        "k_selection": k_eval,
        "chosen_silhouette": chosen_eval.get("silhouette_score"),
        "chosen_davies_bouldin": chosen_eval.get("davies_bouldin_index"),
        "segment_names": name_map,
    }
    metrics_path = settings.artifacts_dir / "metrics" / "segmentation_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    console.print(
        f"[green]✓ Trained User-Level Segmentation[/green]: k={chosen_k} | "
        f"{ref_df.height:,} unique users ({ref_month}) | Silhouette={metrics['chosen_silhouette']}"
    )
    return metrics
