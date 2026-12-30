from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from ecom_lakehouse.config import load_settings


class CartSessionRequest(BaseModel):
    views_before_cart: int = Field(default=6, ge=0, le=500)
    unique_products_before_cart: int = Field(default=3, ge=1, le=200)
    session_duration_to_cart_sec: float = Field(default=180.0, ge=0.0, le=86400.0)
    remove_events_before_cart: int = Field(default=1, ge=0, le=100)
    cart_price: float = Field(default=299.0, gt=0.0, le=50000.0)
    avg_viewed_price_before_cart: float = Field(default=220.0, gt=0.0, le=50000.0)
    event_hour: int = Field(default=21, ge=0, le=23)
    event_dow: int = Field(default=5, ge=0, le=6)
    cat_l1: str = Field(default="electronics")


class PurchasePropensityRequest(BaseModel):
    days_since_last_event: float = Field(default=3.0, ge=0.0, le=365.0)
    days_since_last_cart: float = Field(default=5.0, ge=0.0, le=365.0)
    days_since_last_purchase: float = Field(default=18.0, ge=0.0, le=999.0)
    events_7d: int = Field(default=14, ge=0)
    events_30d: int = Field(default=42, ge=0)
    events_90d: int = Field(default=95, ge=0)
    views_30d: int = Field(default=34, ge=0)
    carts_30d: int = Field(default=5, ge=0)
    purchases_30d: int = Field(default=1, ge=0)
    purchases_90d: int = Field(default=3, ge=0)
    sessions_30d: int = Field(default=8, ge=0)
    active_days_30d: int = Field(default=6, ge=0)
    active_days_90d: int = Field(default=15, ge=0)
    abandoned_carts_14d: int = Field(default=1, ge=0)
    gmv_90d: float = Field(default=840.0, ge=0.0)
    avg_price_viewed_30d: float = Field(default=310.0, ge=0.0)
    std_price_viewed_30d: float = Field(default=95.0, ge=0.0)
    max_price_viewed_90d: float = Field(default=650.0, ge=0.0)
    unique_products_30d: int = Field(default=12, ge=0)
    unique_brands_30d: int = Field(default=4, ge=0)
    unique_cat_l1_90d: int = Field(default=2, ge=0)
    top_cat_l1: str = Field(default="electronics")


class BasketRecommendRequest(BaseModel):
    seed_product_ids: list[int] = Field(default_factory=lambda: [1005212, 1005100])
    top_k: int = Field(default=8, ge=1, le=30)


class ServingEngine:
    """
    Unified Low-Latency Serving Engine powering both:
      1. FastAPI Production REST Microservice (`ecom serve-api` / Docker `:8000`)
      2. Serverless In-Process Fallback on Streamlit Community Cloud
    """

    def __init__(self, data_root: Path | None = None) -> None:
        self.started_at = time.time()
        self.settings, self.cfg = load_settings(data_root=data_root)
        self.gold_dir = self.settings.gold_dir
        self.metrics_dir = self.settings.artifacts_dir / "metrics"
        self.models_dir = self.settings.artifacts_dir / "models"

        self.cart_bundle = self._load_joblib("cart_abandonment_lgbm.joblib")
        self.purchase_bundle = self._load_joblib("purchase_propensity_lgbm.joblib")
        self.rec_model = self._load_joblib("recommender_hybrid.joblib")

        self.daily_df = self._load_parquet("daily_kpis.parquet")
        self.catalog_df = self._load_parquet("product_catalog.parquet")
        self.cross_prod_df = self._load_parquet("cross_sell_product_pairs.parquet")
        self.als_df = self._load_parquet("als_sample_recommendations.parquet")
        self.forecast_df = self._load_parquet("demand_forecast_predictions.parquet")
        self.stream_alerts_df = self._load_parquet("streaming_alerts.parquet")

        self.seg_metrics = self._load_json("segmentation_metrics.json")
        self.forecast_metrics = self._load_json("demand_forecast_metrics.json")
        self.stream_metrics = self._load_json("streaming_metrics.json")

        self.cat_lookup: dict[int, dict[str, Any]] = {}
        self.cat_l1_aov: dict[str, float] = {}
        if self.catalog_df is not None and not self.catalog_df.empty:
            cdf = self.catalog_df.copy()
            cdf["product_id"] = cdf["product_id"].astype(int)
            cdf["median_price"] = pd.to_numeric(cdf["median_price"], errors="coerce").fillna(0.0).astype(float)
            self.cat_lookup = cdf.set_index("product_id")[
                ["cat_l1", "cat_l2", "brand", "median_price", "total_purchases"]
            ].to_dict(orient="index")
            self.cat_l1_aov = (
                cdf[cdf["median_price"] > 0]
                .groupby("cat_l1")["median_price"]
                .median()
                .astype(float)
                .to_dict()
            )

    def _load_joblib(self, name: str) -> Any | None:
        p = self.models_dir / name
        return joblib.load(p) if p.exists() else None

    def _load_parquet(self, name: str) -> pd.DataFrame | None:
        p = self.gold_dir / name
        return pd.read_parquet(p) if p.exists() else None

    def _load_json(self, name: str) -> dict[str, Any] | None:
        p = self.metrics_dir / name
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def health(self) -> dict[str, Any]:
        loaded_models = [
            name
            for name, obj in [
                ("cart_abandonment_lgbm", self.cart_bundle),
                ("purchase_propensity_lgbm", self.purchase_bundle),
                ("recommender_hybrid", self.rec_model),
            ]
            if obj is not None
        ]
        n_gold = len(list(self.gold_dir.glob("*.parquet"))) if self.gold_dir.exists() else 0
        return {
            "status": "ok",
            "service": "ecommerce-behavior-lakehouse-api",
            "version": "1.0.0",
            "data_root": str(self.settings.data_root),
            "loaded_models": loaded_models,
            "gold_tables_available": n_gold,
            "uptime_sec": round(time.time() - self.started_at, 2),
        }

    def kpis_summary(self) -> dict[str, Any]:
        if self.daily_df is None or self.daily_df.empty:
            raise ValueError("daily_kpis.parquet not found in gold directory.")
        d = self.daily_df
        tot_ev = int(d["total_events"].sum())
        tot_p = int(d["purchases"].sum())
        tot_v = int(d["views"].sum())
        tot_gmv = float(d["gmv"].sum())
        return {
            "n_months": int(d["year_month"].nunique()),
            "n_days": int(len(d)),
            "human_events": tot_ev,
            "total_purchases": tot_p,
            "total_gmv_usd": round(tot_gmv, 2),
            "aov_usd": round(tot_gmv / max(1, tot_p), 2),
            "view_to_purchase_cvr_pct": round(tot_p / max(1, tot_v) * 100.0, 4),
            "catalog_products": int(len(self.catalog_df)) if self.catalog_df is not None else 0,
            "unique_rfm_users_90d": int(self.seg_metrics.get("unique_users", 0)) if self.seg_metrics else 0,
        }

    def score_cart_abandonment(self, req: CartSessionRequest) -> dict[str, Any]:
        t0 = time.perf_counter()
        ratio = req.cart_price / max(1.0, req.avg_viewed_price_before_cart)

        if self.cart_bundle is not None:
            num_cols: list[str] = self.cart_bundle["numeric_features"]
            cat_cols: list[str] = self.cart_bundle["categorical_features"]
            cats: list[str] = self.cart_bundle["categories"]
            row_map: dict[str, Any] = {
                "views_before_cart": float(req.views_before_cart),
                "unique_products_before_cart": float(req.unique_products_before_cart),
                "session_duration_to_cart_sec": float(req.session_duration_to_cart_sec),
                "remove_events_before_cart": float(req.remove_events_before_cart),
                "cart_price": float(req.cart_price),
                "avg_viewed_price_before_cart": float(req.avg_viewed_price_before_cart),
                "cart_vs_viewed_price_ratio": float(ratio),
                "event_hour": float(req.event_hour),
                "event_dow": float(req.event_dow),
                "cat_l1": req.cat_l1 if req.cat_l1 in cats else "unknown",
            }
            pdf = pd.DataFrame([row_map])[num_cols + cat_cols]
            for c in num_cols:
                pdf[c] = pdf[c].astype(np.float32)
            for c in cat_cols:
                pdf[c] = pd.Categorical(pdf[c], categories=cats)
            raw_p = float(self.cart_bundle["lgbm_model"].predict_proba(pdf)[0, 1])
            cal_p = float(self.cart_bundle["calibrator"].transform([raw_p])[0])
            engine_used = "lightgbm_isotonic_joblib"
        else:
            logit = -0.35 + 0.30 * req.remove_events_before_cart + 0.25 * max(0.0, ratio - 1.0) - 0.03 * req.views_before_cart
            cal_p = float(1.0 / (1.0 + np.exp(-logit)))
            engine_used = "heuristic_fallback"

        gross_margin = req.cart_price * 0.22
        if cal_p >= 0.72 and req.cart_price >= 150.0:
            action = "POPUP_VOUCHER_10PCT"
            voucher_cost = round(req.cart_price * 0.10, 2)
            uplift_assumed = 0.18
        elif cal_p >= 0.60 and req.cart_price >= 50.0:
            action = "POPUP_FREE_SHIPPING_5PCT"
            voucher_cost = round(min(15.0, req.cart_price * 0.05), 2)
            uplift_assumed = 0.12
        elif cal_p >= 0.45:
            action = "SOFT_EXIT_INTENT_REMINDER"
            voucher_cost = 0.0
            uplift_assumed = 0.05
        else:
            action = "NO_INTERVENTION_SAVE_MARGIN"
            voucher_cost = 0.0
            uplift_assumed = 0.0

        expected_rescued_profit = round(max(0.0, cal_p * uplift_assumed * (gross_margin - voucher_cost)), 2)
        return {
            "abandonment_probability": round(cal_p, 4),
            "risk_tier": "HIGH" if cal_p >= 0.60 else ("MEDIUM" if cal_p >= 0.45 else "LOW"),
            "recommended_action": action,
            "voucher_budget_usd": voucher_cost,
            "expected_rescued_net_profit_usd": expected_rescued_profit,
            "cart_vs_viewed_price_ratio": round(ratio, 3),
            "model_engine": engine_used,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def score_purchase_propensity(self, req: PurchasePropensityRequest) -> dict[str, Any]:
        t0 = time.perf_counter()
        momentum = req.events_7d / max(1.0, float(req.events_30d))
        views_90 = max(1.0, float(req.views_30d) * 2.4)
        c2v = req.carts_30d / max(1.0, float(req.views_30d))
        p2v = req.purchases_90d / views_90

        if self.purchase_bundle is not None:
            num_cols: list[str] = self.purchase_bundle["numeric_features"]
            cat_cols: list[str] = self.purchase_bundle["categorical_features"]
            cats: list[str] = self.purchase_bundle["categories"]
            feat_map: dict[str, Any] = {
                "days_since_last_event": float(req.days_since_last_event),
                "days_since_last_cart": float(req.days_since_last_cart),
                "days_since_last_purchase": float(req.days_since_last_purchase),
                "events_7d": float(req.events_7d),
                "events_30d": float(req.events_30d),
                "events_90d": float(req.events_90d),
                "momentum_7d_30d": float(momentum),
                "views_30d": float(req.views_30d),
                "carts_30d": float(req.carts_30d),
                "purchases_30d": float(req.purchases_30d),
                "purchases_90d": float(req.purchases_90d),
                "sessions_30d": float(req.sessions_30d),
                "active_days_30d": float(req.active_days_30d),
                "active_days_90d": float(req.active_days_90d),
                "abandoned_carts_14d": float(req.abandoned_carts_14d),
                "gmv_90d": float(req.gmv_90d),
                "avg_price_viewed_30d": float(req.avg_price_viewed_30d),
                "std_price_viewed_30d": float(req.std_price_viewed_30d),
                "max_price_viewed_90d": float(req.max_price_viewed_90d),
                "unique_products_30d": float(req.unique_products_30d),
                "unique_brands_30d": float(req.unique_brands_30d),
                "unique_cat_l1_90d": float(req.unique_cat_l1_90d),
                "cart_to_view_90d": float(c2v),
                "purchase_to_view_90d": float(p2v),
                "top_cat_l1_cvr_prior": 0.0175,
                "top_cat_l1": req.top_cat_l1 if req.top_cat_l1 in cats else "unknown",
            }
            pdf = pd.DataFrame([feat_map])[num_cols + cat_cols]
            for c in num_cols:
                pdf[c] = pd.to_numeric(pdf[c], errors="coerce").fillna(0.0).astype(np.float32)
            for c in cat_cols:
                pdf[c] = pd.Categorical(pdf[c], categories=cats)

            raw_p = float(self.purchase_bundle["lgbm_model"].predict_proba(pdf)[0, 1])
            cal_p = float(self.purchase_bundle["calibrator"].transform([raw_p])[0])
            gmv_reg = self.purchase_bundle.get("gmv_regressor")
            if gmv_reg is not None:
                cond_gmv = float(np.expm1(np.clip(gmv_reg.predict(pdf)[0], 0.0, 15.0)))
                ltv_mode = "two_stage_lgbm_regressor"
            else:
                prior_aov = self.cat_l1_aov.get(req.top_cat_l1, max(120.0, req.avg_price_viewed_30d))
                cond_gmv = float((req.gmv_90d + prior_aov) / (req.purchases_90d + 1.0))
                ltv_mode = "empirical_bayes_aov_blend"
        else:
            cal_p = float(min(0.95, max(0.01, 0.08 + 0.12 * req.purchases_30d + 0.04 * req.carts_30d)))
            cond_gmv = max(100.0, req.avg_price_viewed_30d)
            ltv_mode = "heuristic_fallback"

        expected_ltv = cal_p * cond_gmv
        max_cac = expected_ltv * 0.20
        if expected_ltv >= 250.0:
            campaign = "VIP_CONCIERGE_RETENTION"
        elif expected_ltv >= 60.0:
            campaign = "HIGH_ROI_PAID_RETARGETING"
        elif cal_p >= 0.12:
            campaign = "AUTOMATED_CRM_EMAIL_PUSH"
        else:
            campaign = "SUPPRESS_PAID_AD_SPEND"

        return {
            "purchase_probability_30d": round(cal_p, 4),
            "conditional_gmv_if_buy_usd": round(cond_gmv, 2),
            "expected_ltv_30d_usd": round(expected_ltv, 2),
            "max_profitable_cac_usd": round(max_cac, 2),
            "recommended_campaign": campaign,
            "ltv_estimator": ltv_mode,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def _enrich_pid(self, pid: int, rank: int, source: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        info = self.cat_lookup.get(int(pid), {})
        item = {
            "rank": rank,
            "product_id": int(pid),
            "category": f"{info.get('cat_l1', 'unknown')}.{info.get('cat_l2', 'unknown')}",
            "brand": str(info.get("brand", "unknown")),
            "median_price_usd": round(float(info.get("median_price", 0.0)), 2),
            "source": source,
        }
        if extra:
            item.update(extra)
        return item

    def recommend_for_basket(self, req: BasketRecommendRequest) -> dict[str, Any]:
        t0 = time.perf_counter()
        seeds = [int(x) for x in req.seed_product_ids]
        seed_set = set(seeds)

        cross_sell_items: list[dict[str, Any]] = []
        if self.cross_prod_df is not None and not self.cross_prod_df.empty and seeds:
            sub = self.cross_prod_df[self.cross_prod_df["product_a"].isin(seeds)].copy()
            sub = sub[~sub["product_b"].isin(seed_set)].sort_values(["co_purchases", "lift"], ascending=False)
            seen_b: set[int] = set()
            for r in sub.itertuples(index=False):
                pb = int(r.product_b)
                if pb in seen_b:
                    continue
                seen_b.add(pb)
                cross_sell_items.append(
                    {
                        "rank": len(cross_sell_items) + 1,
                        "product_id": pb,
                        "category": f"{r.cat_l1_b}.{r.cat_l2_b}",
                        "brand": str(r.brand_b),
                        "median_price_usd": round(float(r.price_b), 2),
                        "co_purchases": int(r.co_purchases),
                        "confidence": round(float(r.confidence_a_to_b), 4),
                        "lift": round(float(r.lift), 3),
                        "source": "5.44M_session_cross_sell",
                    }
                )
                if len(cross_sell_items) >= req.top_k:
                    break

        hybrid_items: list[dict[str, Any]] = []
        route = "cross_sell_only"
        if self.rec_model is not None:
            recs, route = self.rec_model.recommend_for_basket(seeds, k=req.top_k)
            for idx, pid in enumerate(recs, start=1):
                hybrid_items.append(self._enrich_pid(int(pid), rank=idx, source=route))

        return {
            "seed_product_ids": seeds,
            "hybrid_route": route,
            "cross_sell_bundles": cross_sell_items,
            "hybrid_recommendations": hybrid_items,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def recommend_als_user(self, user_id: int, top_k: int = 10) -> dict[str, Any]:
        t0 = time.perf_counter()
        if self.als_df is not None and not self.als_df.empty:
            sub = self.als_df[self.als_df["user_id"] == int(user_id)].sort_values("rec_rank").head(top_k)
            if not sub.empty:
                items = [
                    {
                        "rank": int(r.rec_rank),
                        "product_id": int(r.product_id),
                        "category": f"{r.cat_l1}.{r.cat_l2}",
                        "brand": str(r.brand),
                        "median_price_usd": round(float(r.median_price), 2),
                        "als_score": round(float(r.als_score), 4),
                        "source": "pyspark_als_7m",
                    }
                    for r in sub.itertuples(index=False)
                ]
                return {
                    "user_id": int(user_id),
                    "engine": "pyspark_mllib_implicit_als_7m",
                    "recommendations": items,
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }

        if self.rec_model is not None:
            pids, route = self.rec_model.recommend_for_user(int(user_id), k=top_k)
            items = [self._enrich_pid(int(p), rank=i, source=route) for i, p in enumerate(pids, start=1)]
            return {
                "user_id": int(user_id),
                "engine": f"hybrid_fallback:{route}",
                "recommendations": items,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        raise KeyError(f"User {user_id} not found and fallback recommender unavailable.")

    def get_forecast(self, series_id: str = "ALL_STORE", target: str = "gmv") -> dict[str, Any]:
        if self.forecast_df is None or self.forecast_df.empty:
            raise ValueError("demand_forecast_predictions.parquet not available.")
        if target not in ("gmv", "purchases"):
            raise ValueError("target must be 'gmv' or 'purchases'.")
        sub = self.forecast_df[
            (self.forecast_df["series_id"] == series_id)
            & (self.forecast_df["target"] == target)
            & (self.forecast_df["split"] == "forecast_next_14d")
        ].sort_values("event_date")
        if sub.empty:
            avail = sorted(self.forecast_df["series_id"].unique().tolist())
            raise KeyError(f"Unknown series_id '{series_id}'. Available: {avail}")

        p50_sum = float(sub["pred_p50"].sum())
        p90_sum = float(sub["pred_p90"].sum())
        t_meta = (self.forecast_metrics or {}).get("targets", {}).get(target, {})
        rows = [
            {
                "event_date": str(pd.to_datetime(r.event_date).date()),
                "pred_p10": round(float(r.pred_p10), 2),
                "pred_p50": round(float(r.pred_p50), 2),
                "pred_p90": round(float(r.pred_p90), 2),
            }
            for r in sub.itertuples(index=False)
        ]
        return {
            "series_id": series_id,
            "target": target,
            "horizon_days": len(rows),
            "oot_lgbm_wape_pct": t_meta.get("lgbm_wape_pct"),
            "oot_naive7_wape_pct": t_meta.get("naive7_wape_pct"),
            "total_p50_forecast": round(p50_sum, 2),
            "safety_buffer_p90_minus_p50": round(max(0.0, p90_sum - p50_sum), 2),
            "forecast": rows,
        }

    def get_streaming_alerts(self, alert_type: str | None = None, limit: int = 25) -> dict[str, Any]:
        if self.stream_alerts_df is None:
            raise ValueError("streaming_alerts.parquet not available.")
        adf = self.stream_alerts_df.copy()
        if alert_type:
            adf = adf[adf["alert_type"] == alert_type]
        adf = adf.sort_values("z_score", ascending=False).head(limit)
        records = []
        for r in adf.itertuples(index=False):
            records.append(
                {
                    "window_start": str(r.window_start),
                    "window_end": str(r.window_end),
                    "alert_type": str(r.alert_type),
                    "severity": str(r.severity),
                    "total_events": int(r.total_events),
                    "purchases": int(r.purchases),
                    "gmv": round(float(r.gmv), 2),
                    "bot_events": int(r.bot_events),
                    "z_score": round(float(r.z_score), 3),
                    "description": str(r.description),
                }
            )
        return {
            "summary": self.stream_metrics or {},
            "returned_alerts": len(records),
            "alerts": records,
        }


def create_api_app(data_root: Path | None = None) -> FastAPI:
    engine = ServingEngine(data_root=data_root)
    api = FastAPI(
        title="E-Commerce Behavior Lakehouse & Real-Time Decisioning API",
        description=(
            "Production REST Microservice serving 411.7M-row Lambda Medallion Lakehouse KPIs, "
            "In-Session Cart Abandonment Voucher Decisioning, Two-Stage Expected LTV, "
            "5.44M-Session Cross-Sell + Hybrid Recommender, Quantile P10–P90 Demand Forecasts & Streaming Alerts."
        ),
        version="1.0.0",
    )
    api.state.engine = engine

    @api.get("/health", tags=["System"])
    def health_check() -> dict[str, Any]:
        return engine.health()

    @api.get("/v1/kpis/summary", tags=["Lakehouse Gold"])
    def kpis_summary() -> dict[str, Any]:
        try:
            return engine.kpis_summary()
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @api.post("/v1/cart-abandonment/score", tags=["Real-Time ML Decisioning"])
    def score_cart_abandonment(req: CartSessionRequest) -> dict[str, Any]:
        return engine.score_cart_abandonment(req)

    @api.post("/v1/purchase-propensity/score", tags=["Real-Time ML Decisioning"])
    def score_purchase_propensity(req: PurchasePropensityRequest) -> dict[str, Any]:
        return engine.score_purchase_propensity(req)

    @api.post("/v1/recommend/basket", tags=["Recommender & Cross-Sell"])
    def recommend_basket(req: BasketRecommendRequest) -> dict[str, Any]:
        return engine.recommend_for_basket(req)

    @api.get("/v1/recommend/als/{user_id}", tags=["Recommender & Cross-Sell"])
    def recommend_als(user_id: int, top_k: int = Query(default=10, ge=1, le=20)) -> dict[str, Any]:
        try:
            return engine.recommend_als_user(user_id=user_id, top_k=top_k)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @api.get("/v1/forecast/{series_id}", tags=["Quantile Time-Series"])
    def get_series_forecast(
        series_id: str,
        target: str = Query(default="gmv", pattern="^(gmv|purchases)$"),
    ) -> dict[str, Any]:
        try:
            return engine.get_forecast(series_id=series_id, target=target)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.get("/v1/streaming/alerts", tags=["Speed Layer Streaming"])
    def get_streaming_alerts(
        alert_type: str | None = Query(default=None),
        limit: int = Query(default=25, ge=1, le=200),
    ) -> dict[str, Any]:
        try:
            return engine.get_streaming_alerts(alert_type=alert_type, limit=limit)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    return api


app = create_api_app()
