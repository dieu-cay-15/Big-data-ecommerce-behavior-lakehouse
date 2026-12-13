from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import polars as pl
import streamlit as st

from ecom_lakehouse.config import load_settings

st.set_page_config(
    page_title="E-Commerce Behavior Lakehouse & ML Portfolio",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle clean executive CSS
st.markdown(
    """
    <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
        div[data-testid="stMetric"] {
            background: rgba(240, 244, 248, 0.55);
            border: 1px solid rgba(120, 140, 160, 0.25);
            border-radius: 10px;
            padding: 10px 14px;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.45rem !important;
        }
        .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_settings_cached(data_root_override: str | None = None):
    override = Path(data_root_override) if data_root_override else None
    return load_settings(data_root=override)


@st.cache_data
def load_parquet_df(path_str: str) -> pd.DataFrame | None:
    p = Path(path_str)
    if not p.exists():
        return None
    return pl.read_parquet(p).to_pandas()


@st.cache_data
def load_json_file(path_str: str) -> dict[str, Any] | None:
    p = Path(path_str)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


@st.cache_resource
def load_recommender_model(path_str: str):
    p = Path(path_str)
    if not p.exists():
        return None
    return joblib.load(p)


def main() -> None:
    st.sidebar.title("🛒 Lakehouse ML Studio")
    st.sidebar.caption("7-Month Multi-Category E-Commerce Analytics & Applied ML")

    default_settings, _ = get_settings_cached()
    data_root_input = st.sidebar.text_input(
        "Lakehouse DATA_ROOT",
        value=str(default_settings.data_root),
        help="Folder containing gold/ and artifacts/ (local DuckDB or synced from Google Colab).",
    )
    settings, cfg = get_settings_cached(data_root_input)

    page = st.sidebar.radio(
        "Navigation",
        [
            "1. Executive Overview & COVID Shift",
            "2. Data Quality & Leakage Audit",
            "3. Customer Segmentation & Migration",
            "4. Purchase Propensity & Drift Monitor",
            "5. Live Product Recommender Demo",
        ],
    )

    st.sidebar.divider()
    st.sidebar.markdown(
        "**Architecture**: Hybrid Medallion Lakehouse  \n"
        "- Local: DuckDB + Polars + LightGBM  \n"
        "- Cloud: PySpark 3.5 (Colab / Kaggle)  \n"
        "- Zero Temporal / Target Leakage"
    )

    gold = settings.gold_dir
    metrics_dir = settings.artifacts_dir / "metrics"
    models_dir = settings.artifacts_dir / "models"

    daily_df = load_parquet_df(str(gold / "daily_kpis.parquet"))
    if daily_df is None:
        st.warning(
            f"No Gold Marts found at `{gold}`. Run `uv run ecom smoke` (or sync Gold tables from Google Colab) first."
        )
        return

    if page.startswith("1."):
        render_executive_page(gold, daily_df)
    elif page.startswith("2."):
        render_dq_audit_page(gold)
    elif page.startswith("3."):
        render_segmentation_page(gold, metrics_dir)
    elif page.startswith("4."):
        render_purchase_page(gold, metrics_dir)
    else:
        render_recommender_page(gold, metrics_dir, models_dir)


def _fmt_compact(value: float, prefix: str = "") -> str:
    abs_v = abs(value)
    if abs_v >= 1_000_000_000:
        return f"{prefix}{value / 1_000_000_000:.2f}B"
    if abs_v >= 1_000_000:
        return f"{prefix}{value / 1_000_000:.2f}M"
    if abs_v >= 10_000:
        return f"{prefix}{value / 1_000:.1f}K"
    return f"{prefix}{value:,.0f}"


def render_executive_page(gold: Path, daily_df: pd.DataFrame) -> None:
    st.title("Executive Overview & COVID-19 Demand Shift")
    st.caption("Human (non-bot) traffic KPIs across all available months (UTC). All metrics computed dynamically from Gold Parquet marts.")

    total_events = int(daily_df["total_events"].sum())
    total_purchases = int(daily_df["purchases"].sum())
    total_views = int(daily_df["views"].sum())
    total_gmv = float(daily_df["gmv"].sum())
    avg_aov = total_gmv / max(1, total_purchases)
    overall_cvr = (total_purchases / max(1, total_views)) * 100.0
    n_months = daily_df["year_month"].nunique()

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Months Covered", f"{n_months}")
    c2.metric("Human Events", _fmt_compact(total_events))
    c3.metric("Total Purchases", _fmt_compact(total_purchases))
    c4.metric("Total GMV", _fmt_compact(total_gmv, prefix="$"))
    c5.metric("AOV / View-Buy CVR", f"${avg_aov:,.0f} · {overall_cvr:.2f}%")

    # Daily GMV & DAU chart
    daily_df = daily_df.sort_values("event_date")
    fig_daily = go.Figure()
    fig_daily.add_trace(
        go.Scatter(
            x=daily_df["event_date"],
            y=daily_df["gmv"],
            name="Daily GMV ($)",
            line={"color": "#2563EB", "width": 2},
            fill="tozeroy",
            fillcolor="rgba(37, 99, 235, 0.12)",
        )
    )
    fig_daily.add_trace(
        go.Scatter(
            x=daily_df["event_date"],
            y=daily_df["dau"],
            name="Daily Active Users (DAU)",
            yaxis="y2",
            line={"color": "#F59E0B", "width": 2, "dash": "dot"},
        )
    )
    fig_daily.update_layout(
        title="Daily GMV & Active Users Trajectory (Oct 2019 – Apr 2020)",
        yaxis={"title": "GMV ($)"},
        yaxis2={"title": "DAU", "overlaying": "y", "side": "right"},
        hovermode="x unified",
        height=380,
        margin={"l": 20, "r": 20, "t": 45, "b": 20},
    )
    st.plotly_chart(fig_daily, use_container_width=True)

    col_a, col_b = st.columns(2)
    covid_df = load_parquet_df(str(gold / "covid_category_shift.parquet"))
    with col_a:
        st.subheader("COVID-19 Category Demand Shift (Mar–Apr 2020 vs Oct–Feb)")
        if covid_df is not None and not covid_df.empty:
            covid_df = covid_df.sort_values("gmv_pct_change", ascending=True)
            fig_cov = px.bar(
                covid_df,
                x="gmv_pct_change",
                y="cat_l1",
                orientation="h",
                color="gmv_pct_change",
                color_continuous_scale="RdYlGn",
                color_continuous_midpoint=0,
                labels={"gmv_pct_change": "Monthly Avg GMV Change (%)", "cat_l1": "Category L1"},
                text_auto=".1f",
            )
            fig_cov.update_layout(height=360, margin={"l": 10, "r": 10, "t": 20, "b": 20}, coloraxis_showscale=False)
            st.plotly_chart(fig_cov, use_container_width=True)
        else:
            st.info("COVID shift table requires both pre-COVID and Mar–Apr 2020 partitions.")

    hourly_df = load_parquet_df(str(gold / "hourly_dow_normalized.parquet"))
    with col_b:
        st.subheader("Calendar-Normalized Activity Heatmap (Avg Events / Day)")
        if hourly_df is not None and not hourly_df.empty:
            dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            piv = hourly_df.pivot(index="dow_name", columns="event_hour", values="avg_daily_events").reindex(dow_order)
            fig_hm = px.imshow(
                piv,
                color_continuous_scale="YlOrRd",
                labels={"x": "Hour of Day (UTC)", "y": "Day of Week", "color": "Avg Events/Day"},
                aspect="auto",
            )
            fig_hm.update_layout(height=360, margin={"l": 10, "r": 10, "t": 20, "b": 20})
            st.plotly_chart(fig_hm, use_container_width=True)

    # Cohort Retention
    cohort_df = load_parquet_df(str(gold / "cohort_retention.parquet"))
    if cohort_df is not None and not cohort_df.empty:
        st.subheader("Monthly Cohort Retention Matrix")
        ctype = st.segmented_control(
            "Cohort Definition",
            options=["active_users", "repeat_buyers"],
            default="active_users",
            format_func=lambda x: "Active Users (Any Event)" if x == "active_users" else "Repeat Buyers (Purchase)",
        )
        sub = cohort_df[cohort_df["cohort_type"] == (ctype or "active_users")]
        piv_coh = sub.pivot(index="cohort_month", columns="months_since_first", values="retention_rate") * 100.0
        fig_coh = px.imshow(
            piv_coh.round(1),
            text_auto=".1f",
            color_continuous_scale="Blues",
            labels={"x": "Months Since First Activity (+M)", "y": "Cohort Month", "color": "Retention (%)"},
            aspect="auto",
        )
        fig_coh.update_layout(height=320, margin={"l": 10, "r": 10, "t": 20, "b": 20})
        st.plotly_chart(fig_coh, use_container_width=True)


def render_dq_audit_page(gold: Path) -> None:
    st.title("Data Quality Gate & Legacy Leakage Post-Mortem")
    st.caption("Transparent monthly audit proving zero key nulls, preserved luxury prices (> $803.28), and rule-based bot isolation.")

    dq_df = load_parquet_df(str(gold / "dq_summary.parquet"))
    if dq_df is not None and not dq_df.empty:
        all_passed = bool(dq_df["passed"].all())
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("DQ Gate Status", "ALL PASSED" if all_passed else "CHECK NEEDED")
        c2.metric("Total Silver Rows", f"{int(dq_df['silver_rows'].sum()):,}")
        c3.metric("Luxury Rows Preserved (>$803)", f"{int(dq_df['luxury_rows_above_old_cap'].sum()):,}")
        c4.metric("Bot Events Flagged", f"{int(dq_df['bot_event_rows'].sum()):,} ({dq_df['bot_event_pct'].mean():.2f}%)")

        st.dataframe(
            dq_df[
                [
                    "month_id",
                    "passed",
                    "raw_rows",
                    "silver_rows",
                    "unique_users",
                    "overall_cvr_pct",
                    "avg_price",
                    "price_max",
                    "luxury_rows_above_old_cap",
                    "imputed_price_pct",
                    "bot_unique_users",
                    "bot_event_pct",
                    "elapsed_seconds",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

    funnel_df = load_parquet_df(str(gold / "funnel_summary.parquet"))
    if funnel_df is not None and not funnel_df.empty:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Human Funnel by Real Price Tier (Luxury >$1,000 Intact)")
            human_f = funnel_df[funnel_df["traffic_segment"] == "human"]
            fig_pt = px.bar(
                human_f,
                x="price_tier",
                y="gmv",
                color="view_to_purchase_cvr",
                color_continuous_scale="Teal",
                labels={"gmv": "GMV ($)", "price_tier": "Price Tier", "view_to_purchase_cvr": "CVR"},
                text_auto=".2s",
            )
            fig_pt.update_layout(height=340)
            st.plotly_chart(fig_pt, use_container_width=True)
        with col2:
            st.subheader("Traffic Integrity: Human vs. Flagged Scraper Bots")
            seg_agg = (
                funnel_df.groupby("traffic_segment", as_index=False)[["total_events", "views", "carts", "purchases"]]
                .sum()
            )
            st.dataframe(seg_agg, use_container_width=True, hide_index=True)

    st.subheader("Engineering Case Study: 5 Critical Defects Fixed From Legacy Report")
    audit_table = pd.DataFrame(
        [
            ("1. Scope Mismatch", "Claimed 42.3M rows / 7 months, actually ran `.limit(10_000_000)` (8 days)", "Partitioned 7-month Lakehouse; all metrics auto-generated from Gold DQ"),
            ("2. Price Truncation", "Global IQR capped 789,726 electronics rows at $803.28", "Product/Category median repair for `price <= 0`; zero capping on high-ticket items"),
            ("3. Double-Counted Tuesday", "Oct 1–8 had 2 Tuesdays; summed raw counts → Tuesday appeared 2× higher", "Calendar-day normalized `AVG(daily_events)` per `(day_of_week, hour)`"),
            ("4. Event-Level Clustering", "Clustered 8.8M event rows and mislabeled row count as `total_users`", "Strict `1 row = 1 unique user_id` RFM snapshots verified by unit tests"),
            ("5. Severe Target/Future Leakage", "`R² = 0.982` from `price_engagement_ratio` leaking `price`; random split", "Point-in-time `event_ts < cutoff_ts` contract enforced by `test_leakage_invariants.py`"),
        ],
        columns=["Defect", "Legacy Project Flaw", "Redesigned Lakehouse Solution"],
    )
    st.dataframe(audit_table, use_container_width=True, hide_index=True)


def render_segmentation_page(gold: Path, metrics_dir: Path) -> None:
    st.title("User-Level RFM Segmentation & Monthly Migration")
    prof_df = load_parquet_df(str(gold / "segment_profiles.parquet"))
    mig_df = load_parquet_df(str(gold / "segment_migration.parquet"))
    seg_metrics = load_json_file(str(metrics_dir / "segmentation_metrics.json"))

    if prof_df is None or prof_df.empty:
        st.info("Run `ecom train-segmentation` to populate segmentation artifacts.")
        return

    months = sorted(prof_df["snapshot_month"].unique().tolist())
    sel_month = st.selectbox("Snapshot Month (90-Day Lookback)", months, index=len(months) - 1)
    m_prof = prof_df[prof_df["snapshot_month"] == sel_month]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Unique Non-Bot Users", f"{int(m_prof['unique_users'].sum()):,}")
    c2.metric("Clusters (k)", f"{seg_metrics['chosen_k'] if seg_metrics else m_prof.shape[0]}")
    c3.metric("Silhouette Score", f"{seg_metrics.get('chosen_silhouette', 0):.4f}" if seg_metrics else "N/A")
    top_seg = m_prof.sort_values("gmv_share_pct", ascending=False).iloc[0]
    c4.metric(f"Top GMV Driver ({top_seg['segment_name'][:16]}…)", f"{top_seg['gmv_share_pct']:.1f}% GMV")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Pareto Value Split: User Share vs. GMV Share (%)")
        melted = m_prof.melt(
            id_vars=["segment_name"],
            value_vars=["user_share_pct", "gmv_share_pct"],
            var_name="Metric",
            value_name="Share (%)",
        )
        melted["Metric"] = melted["Metric"].replace({"user_share_pct": "User Share (%)", "gmv_share_pct": "GMV Share (%)"})
        fig_par = px.bar(melted, x="segment_name", y="Share (%)", color="Metric", barmode="group", text_auto=".1f")
        fig_par.update_layout(height=360, xaxis_title="")
        st.plotly_chart(fig_par, use_container_width=True)

    with col2:
        st.subheader("Cluster Count Selection (Silhouette vs. Davies-Bouldin)")
        if seg_metrics and seg_metrics.get("k_selection"):
            k_df = pd.DataFrame(seg_metrics["k_selection"])
            fig_k = go.Figure()
            fig_k.add_trace(go.Scatter(x=k_df["k"], y=k_df["silhouette_score"], mode="lines+markers", name="Silhouette (Higher Better)"))
            fig_k.add_trace(go.Scatter(x=k_df["k"], y=k_df["davies_bouldin_index"], mode="lines+markers", name="Davies-Bouldin (Lower Better)", yaxis="y2"))
            fig_k.update_layout(
                height=360,
                xaxis_title="Number of Clusters (k)",
                yaxis={"title": "Silhouette"},
                yaxis2={"title": "Davies-Bouldin", "overlaying": "y", "side": "right"},
            )
            st.plotly_chart(fig_k, use_container_width=True)

    st.subheader(f"Segment Centroid Profiles ({sel_month})")
    st.dataframe(m_prof, use_container_width=True, hide_index=True)

    if mig_df is not None and not mig_df.empty:
        st.subheader("Month-over-Month Segment Migration Matrix")
        transitions = sorted(mig_df["transition"].unique().tolist())
        sel_tr = st.selectbox("Select Transition Window", transitions, index=len(transitions) - 1)
        tr_sub = mig_df[mig_df["transition"] == sel_tr]
        piv_mig = tr_sub.pivot(index="from_segment", columns="to_segment", values="transition_prob").fillna(0.0) * 100.0
        fig_mig = px.imshow(
            piv_mig.round(1),
            text_auto=".1f",
            color_continuous_scale="Purples",
            labels={"x": "Destination Segment", "y": "Origin Segment", "color": "Transition (%)"},
            aspect="auto",
        )
        fig_mig.update_layout(height=350)
        st.plotly_chart(fig_mig, use_container_width=True)


def render_purchase_page(gold: Path, metrics_dir: Path) -> None:
    st.title("Next-30-Day Purchase Propensity & COVID-19 Drift Monitor")
    p_metrics = load_json_file(str(metrics_dir / "purchase_metrics.json"))
    shap_df = load_parquet_df(str(gold / "purchase_shap_importance.parquet"))
    psi_df = load_parquet_df(str(gold / "purchase_feature_psi.parquet"))
    decile_df = load_parquet_df(str(gold / "purchase_decile_lift.parquet"))

    if p_metrics is None:
        st.info("Run `ecom train-purchase` to generate purchase propensity artifacts.")
        return

    oot = p_metrics["test_apr2020_oot"]
    lgb_cal = oot["lightgbm_calibrated"]
    lr = oot["logistic_regression"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("OOT Apr 2020 PR-AUC", f"{lgb_cal['pr_auc']:.4f}", delta=f"{lgb_cal['pr_auc'] - lr['pr_auc']:+.4f} vs LogReg")
    c2.metric("OOT Apr 2020 ROC-AUC", f"{lgb_cal['roc_auc']:.4f}", delta=f"{lgb_cal['roc_auc'] - lr['roc_auc']:+.4f} vs LogReg")
    c3.metric("Top-10% Lift", f"{lgb_cal['lift_at_10pct']:.2f}x", delta=f"{lgb_cal['buyers_captured_top10pct']*100:.1f}% buyers captured")
    c4.metric("Calibrated Brier Score", f"{lgb_cal['brier_score']:.4f}", delta=f"Max PSI: {p_metrics.get('max_feature_psi', 0):.3f}")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("SHAP Global Feature Importance (Top 12)")
        if shap_df is not None and not shap_df.empty:
            top_s = shap_df.head(12).sort_values("mean_abs_shap", ascending=True)
            fig_sh = px.bar(top_s, x="mean_abs_shap", y="feature", orientation="h", color="mean_abs_shap", color_continuous_scale="Blues")
            fig_sh.update_layout(height=370, coloraxis_showscale=False, yaxis_title="")
            st.plotly_chart(fig_sh, use_container_width=True)

    with col2:
        st.subheader("Probability Calibration Curve (OOT Apr 2020)")
        cal_bins = pd.DataFrame(lgb_cal.get("calibration_bins", []))
        if not cal_bins.empty:
            fig_cal = go.Figure()
            fig_cal.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect Calibration", line={"dash": "dash", "color": "gray"}))
            fig_cal.add_trace(go.Scatter(x=cal_bins["mean_pred"], y=cal_bins["fraction_pos"], mode="lines+markers", name="LightGBM (Isotonic)", line={"color": "#10B981", "width": 3}))
            fig_cal.update_layout(height=370, xaxis_title="Mean Predicted Probability", yaxis_title="Observed Purchase Fraction")
            st.plotly_chart(fig_cal, use_container_width=True)

    # Interactive Marketing ROI Simulator
    if decile_df is not None and not decile_df.empty:
        st.subheader("Interactive Targeting & Marketing ROI Simulator (Apr 2020 Holdout)")
        s1, s2, s3 = st.columns(3)
        top_deciles = s1.slider("Target Top N Deciles", min_value=1, max_value=10, value=2)
        margin_pct = s2.slider("Gross Margin (%)", min_value=5, max_value=50, value=20)
        contact_cost = s3.slider("Campaign Cost / Targeted User ($)", min_value=0.5, max_value=20.0, value=2.0, step=0.5)

        targeted = decile_df[decile_df["decile"] <= top_deciles]
        n_targeted = int(targeted["n_users"].sum())
        captured_gmv = float(targeted["segment_gmv"].sum())
        total_gmv = float(decile_df["segment_gmv"].sum())
        cost = n_targeted * contact_cost
        gross_profit = captured_gmv * (margin_pct / 100.0)
        net_profit = gross_profit - cost
        roi_pct = (net_profit / max(1.0, cost)) * 100.0

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Users Targeted", f"{n_targeted:,} ({top_deciles * 10}%)")
        m2.metric("GMV Captured", f"${captured_gmv:,.0f} ({captured_gmv / max(1.0, total_gmv) * 100:.1f}%)")
        m3.metric("Campaign Cost", f"${cost:,.0f}")
        m4.metric("Est. Net Contribution", f"${net_profit:,.0f}", delta=f"ROI {roi_pct:,.0f}%")

        fig_lift = px.bar(
            decile_df,
            x="decile",
            y="lift_vs_random",
            color="cum_gmv_captured_pct",
            text_auto=".2f",
            labels={"decile": "Propensity Score Decile (1 = Highest)", "lift_vs_random": "Lift vs. Random"},
        )
        fig_lift.update_layout(height=300)
        st.plotly_chart(fig_lift, use_container_width=True)

    if psi_df is not None and not psi_df.empty:
        st.subheader("COVID-19 Feature Drift Audit (PSI: Oct–Feb Train vs. Apr 2020 Test)")
        fig_psi = px.bar(
            psi_df.head(15),
            x="feature",
            y="psi_train_vs_apr2020",
            color="drift_status",
            color_discrete_map={"stable": "#10B981", "moderate_drift": "#F59E0B", "significant_drift": "#EF4444"},
            labels={"psi_train_vs_apr2020": "Population Stability Index (PSI)"},
        )
        fig_psi.add_hline(y=0.10, line_dash="dot", line_color="#F59E0B", annotation_text="Moderate (0.10)", annotation_position="bottom right")
        fig_psi.add_hline(y=0.25, line_dash="dash", line_color="#EF4444", annotation_text="Significant (0.25)", annotation_position="top right")
        fig_psi.update_layout(height=330)
        st.plotly_chart(fig_psi, use_container_width=True)


def render_recommender_page(gold: Path, metrics_dir: Path, models_dir: Path) -> None:
    st.title("Hybrid Implicit Recommender & Live Cold-Start Demo")
    rec_metrics = load_json_file(str(metrics_dir / "recommender_metrics.json"))
    catalog_df = load_parquet_df(str(gold / "product_catalog.parquet"))
    demo_users_df = load_parquet_df(str(gold / "recommender_demo_users.parquet"))
    rec_model = load_recommender_model(str(models_dir / "recommender_hybrid.joblib"))

    if rec_metrics is None:
        st.info("Run `ecom train-recommender` to generate recommender benchmarks and model bundle.")
        return

    k = rec_metrics.get("top_k", 10)
    st.subheader(f"Offline Top-{k} Ranking Benchmarks (Strict Apr 2020 Purchase Holdout)")
    eval_segment = st.segmented_control(
        "Evaluation Cohort",
        options=["warm_users", "all_users", "cold_users"],
        default="warm_users",
        format_func=lambda x: {"warm_users": "Warm Users", "all_users": "All Users", "cold_users": "Cold-Start Users"}[x],
    )
    seg_key = eval_segment or "warm_users"

    bench_rows = []
    for name, segs in rec_metrics["benchmarks"].items():
        m = segs[seg_key]
        bench_rows.append(
            {
                "Model": name,
                f"Recall@{k}": m[f"recall@{k}"],
                f"NDCG@{k}": m[f"ndcg@{k}"],
                f"MAP@{k}": m[f"map@{k}"],
                f"HitRate@{k}": m[f"hit_rate@{k}"],
                f"Coverage@{k}": m[f"coverage@{k}"],
            }
        )
    bench_df = pd.DataFrame(bench_rows)
    col1, col2 = st.columns([1.2, 1.3])
    with col1:
        st.dataframe(bench_df, use_container_width=True, hide_index=True)
    with col2:
        melted = bench_df.melt(id_vars=["Model"], value_vars=[f"Recall@{k}", f"NDCG@{k}", f"HitRate@{k}"], var_name="Metric", value_name="Score")
        fig_b = px.bar(melted, x="Model", y="Score", color="Metric", barmode="group", text_auto=".3f")
        fig_b.update_layout(height=320, xaxis_title="")
        st.plotly_chart(fig_b, use_container_width=True)

    st.divider()
    tab_warm, tab_cold = st.tabs(["Warm User Inspector", "Live Session / Cold-Start Basket Simulator"])

    cat_lookup = {}
    if catalog_df is not None:
        cat_lookup = catalog_df.set_index("product_id").to_dict(orient="index")

    def enrich_products(pids: list[int], hits: set[int] | None = None) -> pd.DataFrame:
        rows = []
        for rank, pid in enumerate(pids, start=1):
            info = cat_lookup.get(pid, {})
            row = {
                "Rank": rank,
                "product_id": pid,
                "Category": f"{info.get('cat_l1', 'unknown')}.{info.get('cat_l2', 'unknown')}",
                "Brand": info.get("brand", "unknown"),
                "Price ($)": info.get("median_price", 0.0),
                "Historical Purchases": info.get("total_purchases", 0),
            }
            if hits is not None:
                row["Bought in Apr 2020?"] = "HIT" if pid in hits else ""
            rows.append(row)
        return pd.DataFrame(rows)

    with tab_warm:
        if demo_users_df is not None and not demo_users_df.empty:
            selected_uid = st.selectbox("Select Warm User ID", demo_users_df["user_id"].tolist())
            u_row = demo_users_df[demo_users_df["user_id"] == selected_uid].iloc[0]
            st.caption(
                f"Preferred Category: **{u_row['preferred_cat_l1']}** | "
                f"Historical Items Interacted: **{u_row['n_items_interacted']}** | "
                f"Routing Strategy: `{u_row['route']}`"
            )
            c_left, c_right = st.columns(2)
            with c_left:
                st.markdown("**Top Pre-Cutoff History (< 2020-04-01)**")
                st.dataframe(enrich_products(list(u_row["top_history_products"])), use_container_width=True, hide_index=True)
            with c_right:
                st.markdown(f"**Top-{k} Hybrid Recommendations**")
                actual_hits = set(u_row["actual_apr_purchases"])
                st.dataframe(
                    enrich_products(list(u_row["recommended_products"]), hits=actual_hits),
                    use_container_width=True,
                    hide_index=True,
                )

    with tab_cold:
        if rec_model is not None and catalog_df is not None:
            top_cat_opts = catalog_df.sort_values("total_purchases", ascending=False).head(60)
            label_map = {
                f"{int(r.product_id)} | {r.cat_l1}.{r.cat_l2} | {r.brand} (${r.median_price:.0f})": int(r.product_id)
                for r in top_cat_opts.itertuples()
            }
            picked = st.multiselect(
                "Pick 1–3 Products Viewed in Current Session (leave empty to test pure Cold-Start):",
                options=list(label_map.keys()),
                default=list(label_map.keys())[:2],
            )
            seed_pids = [label_map[k_lbl] for k_lbl in picked]
            recs, route = rec_model.recommend_for_basket(seed_pids, k=k)
            st.caption(f"Live Engine Route: `{route}`")
            st.dataframe(enrich_products(recs), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
