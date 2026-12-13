from __future__ import annotations

import joblib

from ecom_lakehouse.models.evaluation import evaluate_ranking
from ecom_lakehouse.models.recommender import train_and_evaluate_recommender


def test_evaluate_ranking_known_ground_truth():
    recs = {1: [10, 20, 30], 2: [99, 10, 88]}
    truth = {1: {10, 30}, 2: {10}}
    res = evaluate_ranking(recs, truth, catalog_size=100, k=3)
    assert res["recall@3"] == 1.0
    assert res["hit_rate@3"] == 1.0
    assert res["ndcg@3"] > 0.7
    assert res["coverage@3"] == 0.05


def test_hybrid_recommender_and_cold_start_router(lakehouse_env):
    settings, cfg = lakehouse_env
    metrics = train_and_evaluate_recommender(settings, cfg, rebuild_features=True)

    k = metrics["top_k"]
    hyb_warm = metrics["benchmarks"]["hybrid_bm25_svd_router"]["warm_users"]
    pop_warm = metrics["benchmarks"]["global_popularity"]["warm_users"]

    assert hyb_warm[f"recall@{k}"] >= pop_warm[f"recall@{k}"]
    assert hyb_warm[f"coverage@{k}"] > pop_warm[f"coverage@{k}"]

    # Verify cold-start user & session basket fallback never return empty or duplicate items
    rec_model = joblib.load(settings.artifacts_dir / "models" / "recommender_hybrid.joblib")
    cold_recs, cold_route = rec_model.recommend_for_user(user_id=999999999, k=k, strategy="hybrid")
    assert len(cold_recs) == k
    assert len(set(cold_recs)) == k
    assert "cold_start" in cold_route

    basket_recs, basket_route = rec_model.recommend_for_basket(seed_product_ids=[cold_recs[0]], k=k)
    assert len(basket_recs) == k
    assert cold_recs[0] not in basket_recs
    assert basket_route == "session_item_to_item_bm25"
