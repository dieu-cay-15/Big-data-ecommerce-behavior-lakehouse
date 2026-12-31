from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from ecom_lakehouse.api.serving import create_api_app
from ecom_lakehouse.config import load_settings


def test_deploy_snapshot_auto_fallback(monkeypatch) -> None:
    monkeypatch.setenv("DATA_ROOT", "/nonexistent_cloud_path/lakehouse_missing")
    settings, _ = load_settings(data_root=None)
    assert settings.data_root.name == "deploy_snapshot"
    assert (settings.gold_dir / "daily_kpis.parquet").exists()


def test_fastapi_decisioning_endpoints_on_deploy_snapshot() -> None:
    snapshot_dir = Path(__file__).resolve().parents[1] / "deploy_snapshot"
    assert (snapshot_dir / "gold" / "daily_kpis.parquet").exists()

    client = TestClient(create_api_app(data_root=snapshot_dir))

    # 1. Health & Executive KPIs
    r_health = client.get("/health")
    assert r_health.status_code == 200
    h = r_health.json()
    assert h["status"] == "ok"
    assert h["gold_tables_available"] >= 20
    assert len(h["loaded_models"]) == 3

    r_kpi = client.get("/v1/kpis/summary")
    assert r_kpi.status_code == 200
    kpis = r_kpi.json()
    assert kpis["n_months"] == 7
    assert kpis["total_gmv_usd"] > 1_000_000_000

    # 2. Cart Abandonment & Voucher Decisioning
    r_ca = client.post(
        "/v1/cart-abandonment/score",
        json={
            "views_before_cart": 8,
            "unique_products_before_cart": 4,
            "session_duration_to_cart_sec": 240.0,
            "remove_events_before_cart": 2,
            "cart_price": 399.0,
            "avg_viewed_price_before_cart": 210.0,
            "event_hour": 21,
            "event_dow": 5,
            "cat_l1": "electronics",
        },
    )
    assert r_ca.status_code == 200
    ca = r_ca.json()
    assert 0.0 <= ca["abandonment_probability"] <= 1.0
    assert ca["model_engine"] == "lightgbm_isotonic_joblib"
    assert ca["recommended_action"] in {
        "POPUP_VOUCHER_10PCT",
        "POPUP_FREE_SHIPPING_5PCT",
        "SOFT_EXIT_INTENT_REMINDER",
        "NO_INTERVENTION_SAVE_MARGIN",
    }

    # 3. Purchase Propensity & Expected LTV
    r_pp = client.post(
        "/v1/purchase-propensity/score",
        json={
            "days_since_last_purchase": 12.0,
            "purchases_90d": 4,
            "gmv_90d": 1200.0,
            "carts_30d": 6,
            "views_30d": 40,
            "top_cat_l1": "electronics",
        },
    )
    assert r_pp.status_code == 200
    pp = r_pp.json()
    assert 0.0 <= pp["purchase_probability_30d"] <= 1.0
    assert pp["expected_ltv_30d_usd"] >= 0.0
    assert pp["ltv_estimator"] == "two_stage_lgbm_regressor"

    # 4. Basket Recommender + Cross-Sell 5.44M & ALS Lookup
    r_rec = client.post("/v1/recommend/basket", json={"seed_product_ids": [1005212], "top_k": 5})
    assert r_rec.status_code == 200
    rec = r_rec.json()
    assert len(rec["cross_sell_bundles"]) > 0
    assert len(rec["hybrid_recommendations"]) == 5

    r_als = client.get("/v1/recommend/als/449629841?top_k=5")
    assert r_als.status_code == 200
    assert len(r_als.json()["recommendations"]) == 5

    # 5. Quantile Forecast P10-P50-P90
    r_fc = client.get("/v1/forecast/ALL_STORE?target=gmv")
    assert r_fc.status_code == 200
    fc = r_fc.json()
    assert fc["horizon_days"] == 14
    assert fc["total_p50_forecast"] > 0

    # 6. Speed Layer Streaming Alerts
    r_st = client.get("/v1/streaming/alerts?alert_type=CRITICAL_CHECKOUT_OUTAGE&limit=5")
    assert r_st.status_code == 200
    st_data = r_st.json()
    assert st_data["returned_alerts"] == 5


def test_all_11_streamlit_pages_render_on_deploy_snapshot() -> None:
    from streamlit.testing.v1 import AppTest

    repo_root = Path(__file__).resolve().parents[1]
    snapshot_dir = repo_root / "deploy_snapshot"
    app_path = repo_root / "app" / "dashboard.py"

    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert len(at.exception) == 0

    at.sidebar.text_input[0].set_value(str(snapshot_dir)).run()
    assert len(at.exception) == 0

    pages = list(at.sidebar.radio[0].options)
    assert len(pages) == 11
    for p_label in pages:
        at.sidebar.radio[0].set_value(p_label).run()
        assert len(at.exception) == 0, f"Streamlit exception on {p_label}: {at.exception}"
        if p_label.startswith("4."):
            metric_vals = [m.value for m in at.metric]
            assert "0.1991" in metric_vals
            assert "0.8229" in metric_vals
        elif p_label.startswith("7."):
            metric_vals = [m.value for m in at.metric]
            assert "1,825,591" in metric_vals
        elif p_label.startswith("11."):
            captions = " ".join(c.value for c in at.caption)
            assert "two_stage_lgbm_regressor" in captions
