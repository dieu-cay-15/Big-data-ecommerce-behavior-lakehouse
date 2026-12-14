from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import polars as pl
from rich.console import Console
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

from ecom_lakehouse.config import PipelineConfig, RuntimeSettings
from ecom_lakehouse.features.rec_interactions import build_recommender_datasets
from ecom_lakehouse.models.evaluation import evaluate_ranking

console = Console()


def _bm25_weight(mat: sparse.csr_matrix, k1: float = 1.2, b: float = 0.75) -> sparse.csr_matrix:
    """Apply BM25 weighting to a sparse user x item interaction matrix."""
    mat = mat.tocsr().astype(np.float32)
    n_users, n_items = mat.shape
    item_df = np.diff(mat.tocsc().indptr).astype(np.float32)
    idf = np.log((n_users - item_df + 0.5) / (item_df + 0.5) + 1.0).astype(np.float32)

    user_lengths = np.asarray(mat.sum(axis=1)).ravel().astype(np.float32)
    avg_len = float(user_lengths.mean()) if len(user_lengths) else 1.0
    len_norm = (1.0 - b) + b * (user_lengths / max(avg_len, 1e-6))

    coo = mat.tocoo()
    tf = coo.data
    denom = tf + k1 * len_norm[coo.row]
    weights = idf[coo.col] * (tf * (k1 + 1.0)) / np.maximum(denom, 1e-6)
    return sparse.csr_matrix((weights.astype(np.float32), (coo.row, coo.col)), shape=mat.shape)


def _prune_top_k_per_row(sim_mat: sparse.csr_matrix, top_n: int = 50) -> sparse.csr_matrix:
    """Keep only top_n neighbors per item row to keep memory compact on 8 GB laptops."""
    sim_mat = sim_mat.tocsr()
    sim_mat.setdiag(0.0)
    sim_mat.eliminate_zeros()
    rows, cols, data = [], [], []
    for i in range(sim_mat.shape[0]):
        start, end = sim_mat.indptr[i], sim_mat.indptr[i + 1]
        if start == end:
            continue
        row_cols = sim_mat.indices[start:end]
        row_vals = sim_mat.data[start:end]
        if len(row_vals) > top_n:
            top_idx = np.argpartition(row_vals, -top_n)[-top_n:]
            row_cols = row_cols[top_idx]
            row_vals = row_vals[top_idx]
        rows.append(np.full(len(row_vals), i, dtype=np.int32))
        cols.append(row_cols.astype(np.int32))
        data.append(row_vals.astype(np.float32))
    if not rows:
        return sparse.csr_matrix(sim_mat.shape, dtype=np.float32)
    return sparse.csr_matrix(
        (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
        shape=sim_mat.shape,
        dtype=np.float32,
    )


class HybridEcommerceRecommender:
    """
    Production Hybrid Recommender:
      1. Item-Item BM25 Cosine Co-occurrence (strong short-term session/category precision)
      2. Implicit TruncatedSVD Latent Factors (captures broader cross-item affinity)
      3. Category-Popularity & Global-Popularity Cold-Start Router (guarantees 100% coverage)
    """

    def __init__(
        self,
        user_to_idx: dict[int, int],
        item_to_idx: dict[int, int],
        idx_to_item: np.ndarray,
        user_item_bm25: sparse.csr_matrix,
        item_sim: sparse.csr_matrix,
        user_factors: np.ndarray,
        item_factors: np.ndarray,
        global_popular_items: list[int],
        cat_popular_items: dict[str, list[int]],
        user_pref_cat: dict[int, str],
    ) -> None:
        self.user_to_idx = user_to_idx
        self.item_to_idx = item_to_idx
        self.idx_to_item = idx_to_item
        self.user_item_bm25 = user_item_bm25
        self.item_sim = item_sim
        self.user_factors = user_factors
        self.item_factors = item_factors
        self.global_popular_items = global_popular_items
        self.cat_popular_items = cat_popular_items
        self.user_pref_cat = user_pref_cat

    def recommend_for_user(
        self,
        user_id: int,
        k: int = 10,
        strategy: str = "hybrid",
        preferred_cat_override: str | None = None,
    ) -> tuple[list[int], str]:
        """Return (top_k_product_ids, route_reason)."""
        if strategy == "global_pop":
            return self.global_popular_items[:k], "global_popularity"

        if strategy == "cat_pop":
            cat = preferred_cat_override or self.user_pref_cat.get(user_id)
            if cat and cat in self.cat_popular_items:
                items = list(self.cat_popular_items[cat][:k])
                if len(items) < k:
                    seen = set(items)
                    items.extend([p for p in self.global_popular_items if p not in seen][: k - len(items)])
                return items, f"category_popularity:{cat}"
            return self.global_popular_items[:k], "global_popularity_fallback"

        u_idx = self.user_to_idx.get(user_id)
        if u_idx is None:
            cat = preferred_cat_override or self.user_pref_cat.get(user_id)
            if cat and cat in self.cat_popular_items:
                items = list(self.cat_popular_items[cat][:k])
                if len(items) < k:
                    seen = set(items)
                    items.extend([p for p in self.global_popular_items if p not in seen][: k - len(items)])
                return items, f"cold_start_category:{cat}"
            return self.global_popular_items[:k], "cold_start_global_popularity"

        u_vec = self.user_item_bm25[u_idx]
        if strategy == "svd":
            scores = self.user_factors[u_idx] @ self.item_factors.T
            route = "implicit_svd"
        elif strategy == "item_bm25":
            scores = np.asarray((u_vec @ self.item_sim).todense()).ravel()
            # Include slight repeat-intent boost for recently viewed/carted items
            scores = scores + 0.35 * np.asarray(u_vec.todense()).ravel()
            route = "item_item_bm25"
        else:
            # Hybrid blend: Item-Item BM25 + Implicit SVD + mild repeat-intent boost
            ii_scores = np.asarray((u_vec @ self.item_sim).todense()).ravel()
            svd_scores = self.user_factors[u_idx] @ self.item_factors.T
            hist_scores = np.asarray(u_vec.todense()).ravel()

            ii_norm = ii_scores / (np.max(np.abs(ii_scores)) + 1e-6)
            svd_norm = svd_scores / (np.max(np.abs(svd_scores)) + 1e-6)
            hist_norm = hist_scores / (np.max(np.abs(hist_scores)) + 1e-6)
            scores = 0.50 * ii_norm + 0.30 * svd_norm + 0.20 * hist_norm
            route = "hybrid_bm25_svd"

        n_items = len(scores)
        top_k = min(k, n_items)
        top_idx = np.argpartition(scores, -top_k)[-top_k:]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        recs = [int(self.idx_to_item[i]) for i in top_idx if scores[i] > 0]

        if len(recs) < k:
            seen = set(recs)
            cat = preferred_cat_override or self.user_pref_cat.get(user_id)
            fallback = self.cat_popular_items.get(cat, []) if cat else []
            for p in list(fallback) + self.global_popular_items:
                if p not in seen:
                    recs.append(int(p))
                    seen.add(int(p))
                if len(recs) >= k:
                    break
            route = f"{route}+fallback"

        return recs[:k], route

    def recommend_for_basket(self, seed_product_ids: list[int], k: int = 10) -> tuple[list[int], str]:
        """Real-time session cold-start recommendation given a list of viewed/carted products."""
        valid_idxs = [self.item_to_idx[p] for p in seed_product_ids if p in self.item_to_idx]
        if not valid_idxs:
            return self.global_popular_items[:k], "cold_start_global_popularity"

        scores = np.asarray(self.item_sim[valid_idxs].sum(axis=0)).ravel()
        for idx in valid_idxs:
            scores[idx] = -1.0  # exclude already-in-basket seed items
        top_k = min(k, len(scores))
        top_idx = np.argpartition(scores, -top_k)[-top_k:]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        recs = [int(self.idx_to_item[i]) for i in top_idx if scores[i] > 0]
        if len(recs) < k:
            seen = set(recs) | set(seed_product_ids)
            for p in self.global_popular_items:
                if p not in seen:
                    recs.append(int(p))
                    seen.add(int(p))
                if len(recs) >= k:
                    break
        return recs[:k], "session_item_to_item_bm25"


def train_and_evaluate_recommender(
    settings: RuntimeSettings,
    cfg: PipelineConfig,
    rebuild_features: bool = False,
) -> dict[str, Any]:
    """
    Build, train, and evaluate the Hybrid Recommender against Global & Category Popularity
    baselines on strict out-of-time Apr 2020 purchases (segmented by Warm vs Cold users).
    """
    settings.ensure_dirs()
    rec_cfg = cfg.models["recommender"]
    k = int(rec_cfg.get("top_k", 10))
    max_items = int(rec_cfg.get("max_items_local_matrix", 25000))
    max_eval_users = int(rec_cfg.get("max_eval_users", 20000))
    n_comp = int(rec_cfg.get("svd_components", 32))
    bm25_k1 = float(rec_cfg.get("bm25_k1", 1.2))
    bm25_b = float(rec_cfg.get("bm25_b", 0.75))

    train_path = settings.features_dir / "rec_train_interactions.parquet"
    eval_path = settings.features_dir / "rec_eval_ground_truth.parquet"
    pref_path = settings.features_dir / "rec_user_preferences.parquet"
    pop_path = settings.features_dir / "rec_item_popularity.parquet"

    if rebuild_features or not all(p.exists() for p in (train_path, eval_path, pref_path, pop_path)):
        build_recommender_datasets(settings, cfg)

    train_df = pl.read_parquet(train_path)
    eval_df = pl.read_parquet(eval_path)
    pref_df = pl.read_parquet(pref_path)
    pop_df = pl.read_parquet(pop_path)

    # Leakage assertion: all train interaction timestamps strictly < cutoff_ts <= eval purchase timestamps
    cutoff_str = str(rec_cfg["cutoff_ts"])
    max_train_ts = str(train_df["max_train_ts"].max())
    assert max_train_ts < cutoff_str, f"Recommender train leakage: {max_train_ts} >= {cutoff_str}"
    if eval_df.height > 0:
        min_eval_ts = str(eval_df["min_eval_purchase_ts"].min())
        assert min_eval_ts >= cutoff_str, f"Recommender eval leakage: {min_eval_ts} < {cutoff_str}"

    # Popularity tables (strictly computed from pre-cutoff 30d)
    pop_sorted = pop_df.sort("popularity_score", descending=True)
    global_popular = [int(p) for p in pop_sorted["product_id"].head(max(k * 5, 100)).to_list()]
    cat_popular: dict[str, list[int]] = {}
    for cat_val, grp in pop_sorted.filter(pl.col("cat_l1") != "unknown").group_by("cat_l1"):
        cat_name = str(cat_val[0])
        cat_popular[cat_name] = [int(p) for p in grp.sort("popularity_score", descending=True)["product_id"].head(k * 3).to_list()]

    user_pref_cat = {
        int(r["user_id"]): str(r["preferred_cat_l1"])
        for r in pref_df.to_dicts()
    }

    # Restrict matrix items to top max_items by interaction support to fit 8 GB RAM cleanly
    top_items_df = (
        train_df.group_by("product_id")
        .agg(pl.col("weight").sum().alias("item_w"))
        .sort("item_w", descending=True)
        .head(max_items)
    )
    allowed_items = top_items_df["product_id"].to_list()
    train_filt = train_df.filter(pl.col("product_id").is_in(allowed_items))

    unique_users = train_filt["user_id"].unique().sort().to_numpy()
    unique_items = np.asarray(sorted(allowed_items), dtype=np.int64)
    user_to_idx = {int(u): i for i, u in enumerate(unique_users)}
    item_to_idx = {int(p): i for i, p in enumerate(unique_items)}

    row_idx = np.fromiter((user_to_idx[int(u)] for u in train_filt["user_id"].to_numpy()), dtype=np.int32)
    col_idx = np.fromiter((item_to_idx[int(p)] for p in train_filt["product_id"].to_numpy()), dtype=np.int32)
    vals = train_filt["weight"].to_numpy().astype(np.float32)

    raw_mat = sparse.csr_matrix((vals, (row_idx, col_idx)), shape=(len(unique_users), len(unique_items)))
    bm25_mat = _bm25_weight(raw_mat, k1=bm25_k1, b=bm25_b)

    # Item-Item Cosine Similarity on BM25-weighted columns (pruned to top-50 neighbors/item)
    col_norm = normalize(bm25_mat, norm="l2", axis=0)
    item_sim = _prune_top_k_per_row((col_norm.T @ col_norm).tocsr(), top_n=50)

    # Implicit TruncatedSVD
    actual_comp = max(2, min(n_comp, min(bm25_mat.shape) - 1))
    svd = TruncatedSVD(n_components=actual_comp, random_state=42)
    user_factors = svd.fit_transform(bm25_mat).astype(np.float32)
    item_factors = svd.components_.T.astype(np.float32)

    rec_engine = HybridEcommerceRecommender(
        user_to_idx=user_to_idx,
        item_to_idx=item_to_idx,
        idx_to_item=unique_items,
        user_item_bm25=bm25_mat,
        item_sim=item_sim,
        user_factors=user_factors,
        item_factors=item_factors,
        global_popular_items=global_popular,
        cat_popular_items=cat_popular,
        user_pref_cat=user_pref_cat,
    )

    # Build ground truth dicts segmented by all / warm / cold users
    gt_all: dict[int, set[int]] = {}
    gt_warm: dict[int, set[int]] = {}
    gt_cold: dict[int, set[int]] = {}
    for row in eval_df.to_dicts():
        u = int(row["user_id"])
        p = int(row["product_id"])
        gt_all.setdefault(u, set()).add(p)
        if bool(row["is_warm_user"]) and u in user_to_idx:
            gt_warm.setdefault(u, set()).add(p)
        else:
            gt_cold.setdefault(u, set()).add(p)

    # Cap eval user count deterministically if very large
    eval_uids = sorted(gt_all.keys())
    if len(eval_uids) > max_eval_users:
        rng = np.random.default_rng(42)
        eval_uids = sorted(rng.choice(eval_uids, size=max_eval_users, replace=False).tolist())
        eval_set = set(eval_uids)
        gt_all = {u: gt_all[u] for u in eval_uids}
        gt_warm = {u: v for u, v in gt_warm.items() if u in eval_set}
        gt_cold = {u: v for u, v in gt_cold.items() if u in eval_set}

    catalog_size = int(pop_df.height) or len(unique_items)
    strategies = {
        "global_popularity": "global_pop",
        "category_popularity": "cat_pop",
        "implicit_svd": "svd",
        "item_item_bm25": "item_bm25",
        "hybrid_bm25_svd_router": "hybrid",
    }

    benchmarks: dict[str, Any] = {}
    for label, strat in strategies.items():
        preds_all = {u: rec_engine.recommend_for_user(u, k=k, strategy=strat)[0] for u in eval_uids}
        benchmarks[label] = {
            "all_users": evaluate_ranking(preds_all, gt_all, catalog_size=catalog_size, k=k),
            "warm_users": evaluate_ranking(preds_all, gt_warm, catalog_size=catalog_size, k=k),
            "cold_users": evaluate_ranking(preds_all, gt_cold, catalog_size=catalog_size, k=k),
        }

    # Save compact demo user table (top 100 active warm users) for Streamlit live demo
    demo_users = (
        train_filt.group_by("user_id")
        .agg(
            pl.len().alias("n_items_interacted"),
            pl.col("weight").sum().round(2).alias("total_score"),
            pl.col("product_id").sort_by("weight", descending=True).head(5).alias("top_history_products"),
        )
        .sort("total_score", descending=True)
        .head(100)
    )
    demo_rows = []
    for r in demo_users.to_dicts():
        u = int(r["user_id"])
        rec_items, route = rec_engine.recommend_for_user(u, k=k, strategy="hybrid")
        demo_rows.append(
            {
                "user_id": u,
                "preferred_cat_l1": user_pref_cat.get(u, "unknown"),
                "n_items_interacted": int(r["n_items_interacted"]),
                "top_history_products": [int(x) for x in r["top_history_products"]],
                "recommended_products": rec_items,
                "route": route,
                "actual_apr_purchases": sorted(gt_all.get(u, set())),
            }
        )
    pl.DataFrame(
        demo_rows,
        schema_overrides={
            "user_id": pl.Int64,
            "preferred_cat_l1": pl.String,
            "n_items_interacted": pl.Int64,
            "top_history_products": pl.List(pl.Int64),
            "recommended_products": pl.List(pl.Int64),
            "route": pl.String,
            "actual_apr_purchases": pl.List(pl.Int64),
        },
    ).write_parquet(
        settings.gold_dir / "recommender_demo_users.parquet", compression="zstd"
    )

    # Save model bundle for interactive session/basket recommendations in Streamlit
    model_path = settings.artifacts_dir / "models" / "recommender_hybrid.joblib"
    joblib.dump(rec_engine, model_path)

    metrics = {
        "task": "Top-10 Next-Month Product Recommendation (Apr 2020 Holdout)",
        "cutoff_ts": cutoff_str,
        "top_k": k,
        "matrix_shape": {"users": int(bm25_mat.shape[0]), "items": int(bm25_mat.shape[1])},
        "eval_split": {
            "total_eval_users": len(gt_all),
            "warm_eval_users": len(gt_warm),
            "cold_eval_users": len(gt_cold),
        },
        "benchmarks": benchmarks,
    }
    metrics_path = settings.artifacts_dir / "metrics" / "recommender_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    hyb = benchmarks["hybrid_bm25_svd_router"]["warm_users"]
    pop = benchmarks["global_popularity"]["warm_users"]
    console.print(
        f"[green]✓ Evaluated Hybrid Recommender (Warm Users, Apr 2020)[/green]: "
        f"Recall@{k}={hyb[f'recall@{k}']:.4f}, NDCG@{k}={hyb[f'ndcg@{k}']:.4f}, Coverage={hyb[f'coverage@{k}']:.3f} "
        f"(vs Global Pop Recall@{k}={pop[f'recall@{k}']:.4f}, NDCG@{k}={pop[f'ndcg@{k}']:.4f})"
    )
    return metrics
