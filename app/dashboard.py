from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import httpx
import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import polars as pl
import streamlit as st

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from ecom_lakehouse.api.serving import (  # noqa: E402
    BasketRecommendRequest,
    CartSessionRequest,
    PurchasePropensityRequest,
    ServingEngine,
)
from ecom_lakehouse.config import load_settings  # noqa: E402

st.set_page_config(
    page_title="Lakehouse & ML Hành Vi Thương Mại Điện Tử",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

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


@st.cache_resource
def get_serving_engine_cached(data_root_str: str) -> ServingEngine:
    return ServingEngine(data_root=Path(data_root_str))


def _fmt_compact(value: float, prefix: str = "") -> str:
    abs_v = abs(value)
    if abs_v >= 1_000_000_000:
        return f"{prefix}{value / 1_000_000_000:.2f}B"
    if abs_v >= 1_000_000:
        return f"{prefix}{value / 1_000_000:.2f}M"
    if abs_v >= 10_000:
        return f"{prefix}{value / 1_000:.1f}K"
    return f"{prefix}{value:,.0f}"


def main() -> None:
    st.sidebar.title("🛒 Lakehouse ML Studio")
    st.sidebar.caption("Phân Tích Hành Vi & ML Thương Mại Điện Tử 7 Tháng")

    default_settings, _ = get_settings_cached()
    data_root_input = st.sidebar.text_input(
        "Thư mục dữ liệu (DATA_ROOT)",
        value=str(default_settings.data_root),
        help="Thư mục chứa gold/ và artifacts/ (chạy DuckDB cục bộ hoặc đồng bộ từ Google Colab).",
    )
    settings, _ = get_settings_cached(data_root_input)

    page = st.sidebar.radio(
        "Điều hướng",
        [
            "1. Tổng Quan & Dịch Chuyển COVID-19",
            "2. Kiểm Định Dữ Liệu & Khắc Phục Rò Rỉ",
            "3. Phân Khúc Khách Hàng & Chuyển Dịch",
            "4. Dự Báo Mua Hàng & Giám Sát Drift",
            "5. Demo Hệ Thống Gợi Ý Sản Phẩm",
            "6. Độ Co Giãn Giá & Chiến Lược Thương Hiệu",
            "7. Dự Báo Bỏ Giỏ Hàng Trong Phiên",
            "8. Combo Mua Kèm (Cross-Sell Market Basket)",
            "9. Speed Layer Streaming & Cảnh Báo Thời Gian Thực",
            "10. Dự Báo Chuỗi Thời Gian Nhu Cầu & GMV (P10–P90)",
            "11. Production API & Live Inference Playground",
        ],
    )

    st.sidebar.divider()
    st.sidebar.markdown(
        "**Kiến trúc**: Lambda Medallion Lakehouse  \n"
        "- Batch & ML: DuckDB + Polars + LightGBM  \n"
        "- Cloud & Stream: PySpark 3.5 Structured Streaming  \n"
        "- Serving: FastAPI + Docker + Cloud Ready"
    )

    gold = settings.gold_dir
    metrics_dir = settings.artifacts_dir / "metrics"
    models_dir = settings.artifacts_dir / "models"

    daily_df = load_parquet_df(str(gold / "daily_kpis.parquet"))
    if daily_df is None:
        st.warning(
            f"Chưa tìm thấy bảng Gold Marts tại `{gold}`. Hãy chạy `uv run ecom smoke` (hoặc đồng bộ thư mục Gold từ Google Colab) trước."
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
    elif page.startswith("5."):
        render_recommender_page(gold, metrics_dir, models_dir)
    elif page.startswith("6."):
        render_pricing_brand_page(gold)
    elif page.startswith("7."):
        render_cart_abandonment_page(gold, metrics_dir)
    elif page.startswith("8."):
        render_cross_sell_page(gold)
    elif page.startswith("9."):
        render_streaming_page(gold, metrics_dir)
    elif page.startswith("10."):
        render_forecasting_page(gold, metrics_dir)
    else:
        render_api_playground_page(settings.data_root)


def render_executive_page(gold: Path, daily_df: pd.DataFrame) -> None:
    st.title("Tổng Quan Kinh Doanh & Dịch Chuyển Nhu Cầu COVID-19")
    st.caption("Các chỉ số KPI của người dùng thật (đã tách bot) theo múi giờ UTC. Toàn bộ số liệu được tổng hợp động từ tầng Gold Parquet.")

    total_events = int(daily_df["total_events"].sum())
    total_purchases = int(daily_df["purchases"].sum())
    total_views = int(daily_df["views"].sum())
    total_gmv = float(daily_df["gmv"].sum())
    avg_aov = total_gmv / max(1, total_purchases)
    overall_cvr = (total_purchases / max(1, total_views)) * 100.0
    n_months = daily_df["year_month"].nunique()

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Số Tháng Dữ Liệu", f"{n_months}")
    c2.metric("Sự Kiện Người Thật", _fmt_compact(total_events))
    c3.metric("Tổng Đơn Mua", _fmt_compact(total_purchases))
    c4.metric("Tổng Doanh Thu (GMV)", _fmt_compact(total_gmv, prefix="$"))
    c5.metric("AOV · Tỷ Lệ Chuyển Đổi", f"${avg_aov:,.0f} · {overall_cvr:.2f}%")

    daily_df = daily_df.sort_values("event_date")
    fig_daily = go.Figure()
    fig_daily.add_trace(
        go.Scatter(
            x=daily_df["event_date"],
            y=daily_df["gmv"],
            name="Doanh Thu Ngày (GMV $)",
            line={"color": "#2563EB", "width": 2},
            fill="tozeroy",
            fillcolor="rgba(37, 99, 235, 0.12)",
        )
    )
    fig_daily.add_trace(
        go.Scatter(
            x=daily_df["event_date"],
            y=daily_df["dau"],
            name="Người Dùng Hoạt Động Ngày (DAU)",
            yaxis="y2",
            line={"color": "#F59E0B", "width": 2, "dash": "dot"},
        )
    )
    fig_daily.update_layout(
        title="Diễn Biến Doanh Thu (GMV) & Người Dùng Hoạt Động Theo Ngày (10/2019 – 04/2020)",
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
        st.subheader("Dịch Chuyển Nhu Cầu Danh Mục Giai Đoạn COVID-19 (03–04/2020 vs 10/2019–02/2020)")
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
                labels={"gmv_pct_change": "Thay Đổi GMV TB Tháng (%)", "cat_l1": "Danh Mục Cấp 1"},
                text_auto=".1f",
            )
            fig_cov.update_layout(height=360, margin={"l": 10, "r": 10, "t": 20, "b": 20}, coloraxis_showscale=False)
            st.plotly_chart(fig_cov, use_container_width=True)
        else:
            st.info("Cần đủ cả dữ liệu trước dịch và tháng 03–04/2020 để tính dịch chuyển COVID-19.")

    hourly_df = load_parquet_df(str(gold / "hourly_dow_normalized.parquet"))
    with col_b:
        st.subheader("Bản Đồ Nhiệt Giờ × Thứ (Đã Chuẩn Hóa Trung Bình/Ngày)")
        if hourly_df is not None and not hourly_df.empty:
            dow_map = {
                "Monday": "Thứ 2",
                "Tuesday": "Thứ 3",
                "Wednesday": "Thứ 4",
                "Thursday": "Thứ 5",
                "Friday": "Thứ 6",
                "Saturday": "Thứ 7",
                "Sunday": "Chủ Nhật",
            }
            hourly_df = hourly_df.copy()
            hourly_df["dow_vi"] = hourly_df["dow_name"].map(dow_map)
            dow_order_vi = ["Thứ 2", "Thứ 3", "Thứ 4", "Thứ 5", "Thứ 6", "Thứ 7", "Chủ Nhật"]
            piv = hourly_df.pivot(index="dow_vi", columns="event_hour", values="avg_daily_events").reindex(dow_order_vi)
            fig_hm = px.imshow(
                piv,
                color_continuous_scale="YlOrRd",
                labels={"x": "Giờ Trong Ngày (UTC)", "y": "Ngày Trong Tuần", "color": "Sự Kiện TB/Ngày"},
                aspect="auto",
            )
            fig_hm.update_layout(height=360, margin={"l": 10, "r": 10, "t": 20, "b": 20})
            st.plotly_chart(fig_hm, use_container_width=True)

    cohort_df = load_parquet_df(str(gold / "cohort_retention.parquet"))
    if cohort_df is not None and not cohort_df.empty:
        st.subheader("Ma Trận Giữ Chân Khách Hàng Theo Tháng (Cohort Retention)")
        ctype = st.segmented_control(
            "Định nghĩa nhóm Cohort",
            options=["active_users", "repeat_buyers"],
            default="active_users",
            format_func=lambda x: "Người Dùng Hoạt Động (Mọi Sự Kiện)" if x == "active_users" else "Khách Mua Lặp Lại (Đơn Mua)",
        )
        sub = cohort_df[cohort_df["cohort_type"] == (ctype or "active_users")]
        piv_coh = sub.pivot(index="cohort_month", columns="months_since_first", values="retention_rate").astype(float) * 100.0
        fig_coh = px.imshow(
            piv_coh.round(1),
            text_auto=".1f",
            color_continuous_scale="Blues",
            labels={"x": "Số Tháng Sau Lần Đầu (+M)", "y": "Tháng Gia Nhập", "color": "Tỷ Lệ Quay Lại (%)"},
            aspect="auto",
        )
        fig_coh.update_layout(height=320, margin={"l": 10, "r": 10, "t": 20, "b": 20})
        st.plotly_chart(fig_coh, use_container_width=True)


def render_dq_audit_page(gold: Path) -> None:
    st.title("Cổng Kiểm Định Chất Lượng Dữ Liệu & Khắc Phục Lỗi Bản Cũ")
    st.caption("Báo cáo kiểm toán minh bạch từng tháng: 0 giá trị null ở cột khóa, bảo toàn sản phẩm cao cấp (> $803.28) và tách biệt lưu lượng bot.")

    dq_df = load_parquet_df(str(gold / "dq_summary.parquet"))
    if dq_df is not None and not dq_df.empty:
        all_passed = bool(dq_df["passed"].all())
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Trạng Thái Cổng DQ", "ĐẠT TẤT CẢ" if all_passed else "CẦN KIỂM TRA")
        c2.metric("Tổng Dòng Silver", _fmt_compact(float(dq_df["silver_rows"].sum())))
        c3.metric("Dòng Cao Cấp Bảo Toàn (>$803)", _fmt_compact(float(dq_df["luxury_rows_above_old_cap"].sum())))
        c4.metric("Sự Kiện Bot Gắn Cờ", f"{_fmt_compact(float(dq_df['bot_event_rows'].sum()))} ({dq_df['bot_event_pct'].mean():.1f}%)")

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
            st.subheader("Phễu Doanh Thu Theo Khung Giá Thực (Bảo Toàn Nhóm >$1,000)")
            human_f = funnel_df[funnel_df["traffic_segment"] == "human"]
            fig_pt = px.bar(
                human_f,
                x="price_tier",
                y="gmv",
                color="view_to_purchase_cvr",
                color_continuous_scale="Teal",
                labels={"gmv": "GMV ($)", "price_tier": "Phân Khúc Giá", "view_to_purchase_cvr": "Tỷ Lệ Chuyển Đổi"},
                text_auto=".2s",
            )
            fig_pt.update_layout(height=340)
            st.plotly_chart(fig_pt, use_container_width=True)
        with col2:
            st.subheader("Độ Sạch Lưu Lượng: Người Dùng Thật vs. Bot Bị Gắn Cờ")
            seg_agg = (
                funnel_df.groupby("traffic_segment", as_index=False)[["total_events", "views", "carts", "purchases"]]
                .sum()
            )
            st.dataframe(seg_agg, use_container_width=True, hide_index=True)

    st.subheader("Case Study Kỹ Thuật: 5 Lỗi Nghiêm Trọng Đã Sửa Từ Phiên Bản Cũ")
    audit_table = pd.DataFrame(
        [
            ("1. Lệch phạm vi dữ liệu", "Báo cáo ghi 42.3M dòng / 7 tháng, nhưng code thực tế `.limit(10_000_000)` (8 ngày)", "Lakehouse phân vùng đủ 7 tháng; toàn bộ số liệu sinh tự động từ Gold DQ"),
            ("2. Cắt ngọn giá toàn cục", "IQR toàn cục ép 789,726 dòng hàng điện tử cao cấp về mức trần $803.28", "Nội suy giá `<= 0` bằng median theo sản phẩm/danh mục; giữ nguyên giá cao cấp"),
            ("3. Đếm gấp đôi ngày Thứ 3", "Chuỗi 01/10–08/10 có 2 ngày Thứ 3; cộng dồn thô khiến Thứ 3 cao vọt gấp đôi", "Chuẩn hóa trung bình theo số ngày lịch `AVG(daily_events)` cho mỗi `(thứ, giờ)`"),
            ("4. Phân cụm cấp sự kiện", "Chạy K-Means trên 8.8M dòng sự kiện nhưng gắn nhãn là `total_users`", "Bắt buộc 1 dòng = 1 `user_id` duy nhất, kiểm chứng cứng bằng pytest"),
            ("5. Rò rỉ mục tiêu & thời gian", "`R² = 0.982` do feature `price_engagement_ratio` chứa `price`; chia train/test ngẫu nhiên", "Cửa sổ thời gian nghiêm ngặt `event_ts < cutoff_ts` bảo vệ bởi `test_leakage_invariants.py`"),
        ],
        columns=["Hạng Mục Lỗi", "Vấn Đề Ở Bản Cũ", "Giải Pháp Trong Kiến Trúc Mới"],
    )
    st.dataframe(audit_table, use_container_width=True, hide_index=True)


def render_segmentation_page(gold: Path, metrics_dir: Path) -> None:
    st.title("Phân Khúc Khách Hàng Cấp Người Dùng (RFM) & Chuyển Dịch Phân Khúc")
    prof_df = load_parquet_df(str(gold / "segment_profiles.parquet"))
    mig_df = load_parquet_df(str(gold / "segment_migration.parquet"))
    seg_metrics = load_json_file(str(metrics_dir / "segmentation_metrics.json"))

    if prof_df is None or prof_df.empty:
        st.info("Hãy chạy `ecom train-segmentation` để tạo dữ liệu phân khúc.")
        return

    months = sorted(prof_df["snapshot_month"].unique().tolist())
    sel_month = st.selectbox("Tháng Chụp Dữ Liệu (Cửa Sổ 90 Ngày)", months, index=len(months) - 1)
    m_prof = prof_df[prof_df["snapshot_month"] == sel_month]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Người Dùng Duy Nhất", f"{int(m_prof['unique_users'].sum()):,}")
    c2.metric("Số Cụm (k)", f"{seg_metrics['chosen_k'] if seg_metrics else m_prof.shape[0]}")
    c3.metric("Chỉ Số Silhouette", f"{seg_metrics.get('chosen_silhouette', 0):.4f}" if seg_metrics else "N/A")
    top_seg = m_prof.sort_values("gmv_share_pct", ascending=False).iloc[0]
    c4.metric(f"Nhóm Dẫn Đầu ({top_seg['segment_name'][:16]}…)", f"{top_seg['gmv_share_pct']:.1f}% GMV")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Phân Bổ Giá Trị Pareto: Tỷ Trọng Người Dùng vs. Tỷ Trọng GMV (%)")
        melted = m_prof.melt(
            id_vars=["segment_name"],
            value_vars=["user_share_pct", "gmv_share_pct"],
            var_name="Chỉ Số",
            value_name="Tỷ Trọng (%)",
        )
        melted["Chỉ Số"] = melted["Chỉ Số"].replace({"user_share_pct": "Tỷ Trọng Người Dùng (%)", "gmv_share_pct": "Tỷ Trọng GMV (%)"})
        fig_par = px.bar(melted, x="segment_name", y="Tỷ Trọng (%)", color="Chỉ Số", barmode="group", text_auto=".1f")
        fig_par.update_layout(height=360, xaxis_title="")
        st.plotly_chart(fig_par, use_container_width=True)

    with col2:
        st.subheader("Chọn Số Cụm Khoa Học (Silhouette vs. Davies-Bouldin)")
        if seg_metrics and seg_metrics.get("k_selection"):
            k_df = pd.DataFrame(seg_metrics["k_selection"])
            fig_k = go.Figure()
            fig_k.add_trace(go.Scatter(x=k_df["k"], y=k_df["silhouette_score"], mode="lines+markers", name="Silhouette (Cao Hơn Tốt Hơn)"))
            fig_k.add_trace(go.Scatter(x=k_df["k"], y=k_df["davies_bouldin_index"], mode="lines+markers", name="Davies-Bouldin (Thấp Hơn Tốt Hơn)", yaxis="y2"))
            fig_k.update_layout(
                height=360,
                xaxis_title="Số Cụm (k)",
                yaxis={"title": "Silhouette"},
                yaxis2={"title": "Davies-Bouldin", "overlaying": "y", "side": "right"},
            )
            st.plotly_chart(fig_k, use_container_width=True)

    st.subheader(f"Hồ Sơ Trung Tâm Các Phân Khúc ({sel_month})")
    st.dataframe(m_prof, use_container_width=True, hide_index=True)

    if mig_df is not None and not mig_df.empty:
        st.subheader("Ma Trận Chuyển Dịch Phân Khúc Qua Các Tháng (Migration Matrix)")
        transitions = sorted(mig_df["transition"].unique().tolist())
        sel_tr = st.selectbox("Chọn Giai Đoạn Chuyển Dịch", transitions, index=len(transitions) - 1)
        tr_sub = mig_df[mig_df["transition"] == sel_tr]
        piv_mig = tr_sub.pivot(index="from_segment", columns="to_segment", values="transition_prob").fillna(0.0) * 100.0
        fig_mig = px.imshow(
            piv_mig.round(1),
            text_auto=".1f",
            color_continuous_scale="Purples",
            labels={"x": "Phân Khúc Đích", "y": "Phân Khúc Ban Đầu", "color": "Tỷ Lệ Chuyển (%)"},
            aspect="auto",
        )
        fig_mig.update_layout(height=350)
        st.plotly_chart(fig_mig, use_container_width=True)


def render_purchase_page(gold: Path, metrics_dir: Path) -> None:
    st.title("Dự Báo Mua Hàng 30 Ngày Tới & Giám Sát Drift Giai Đoạn COVID-19")
    p_metrics = load_json_file(str(metrics_dir / "purchase_metrics.json"))
    shap_df = load_parquet_df(str(gold / "purchase_shap_importance.parquet"))
    psi_df = load_parquet_df(str(gold / "purchase_feature_psi.parquet"))
    decile_df = load_parquet_df(str(gold / "purchase_decile_lift.parquet"))

    if p_metrics is None:
        st.info("Hãy chạy `ecom train-purchase` để tạo dữ liệu đánh giá mô hình dự báo mua hàng.")
        return

    oot = p_metrics["test_apr2020_oot"]
    lgb_cal = oot["lightgbm_calibrated"]
    lr = oot["logistic_regression"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("OOT T04/2020 PR-AUC", f"{lgb_cal['pr_auc']:.4f}", delta=f"{lgb_cal['pr_auc'] - lr['pr_auc']:+.4f} vs LogReg")
    c2.metric("OOT T04/2020 ROC-AUC", f"{lgb_cal['roc_auc']:.4f}", delta=f"{lgb_cal['roc_auc'] - lr['roc_auc']:+.4f} vs LogReg")
    c3.metric("Độ Bẩy Top-10% (Lift)", f"{lgb_cal['lift_at_10pct']:.2f}x", delta=f"Bắt {lgb_cal['buyers_captured_top10pct']*100:.1f}% người mua")
    c4.metric("Brier Score Hiệu Chỉnh", f"{lgb_cal['brier_score']:.4f}", delta=f"Max PSI: {p_metrics.get('max_feature_psi', 0):.3f}")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Mức Độ Quan Trọng Đặc Trưng SHAP (Top 12)")
        if shap_df is not None and not shap_df.empty:
            top_s = shap_df.head(12).sort_values("mean_abs_shap", ascending=True)
            fig_sh = px.bar(
                top_s,
                x="mean_abs_shap",
                y="feature",
                orientation="h",
                color="mean_abs_shap",
                color_continuous_scale="Blues",
                labels={"mean_abs_shap": "Giá Trị |SHAP| Trung Bình", "feature": "Đặc Trưng"},
            )
            fig_sh.update_layout(height=370, coloraxis_showscale=False, yaxis_title="")
            st.plotly_chart(fig_sh, use_container_width=True)

    with col2:
        st.subheader("Đường Cong Hiệu Chỉnh Xác Suất (Calibration — OOT T04/2020)")
        cal_bins = pd.DataFrame(lgb_cal.get("calibration_bins", []))
        if not cal_bins.empty:
            fig_cal = go.Figure()
            fig_cal.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Hiệu Chỉnh Lý Tưởng", line={"dash": "dash", "color": "gray"}))
            fig_cal.add_trace(go.Scatter(x=cal_bins["mean_pred"], y=cal_bins["fraction_pos"], mode="lines+markers", name="LightGBM (Isotonic)", line={"color": "#10B981", "width": 3}))
            fig_cal.update_layout(height=370, xaxis_title="Xác Suất Dự Báo Trung Bình", yaxis_title="Tỷ Lệ Mua Thực Tế")
            st.plotly_chart(fig_cal, use_container_width=True)

    if decile_df is not None and not decile_df.empty:
        st.subheader("Mô Phỏng Nhắm Mục Tiêu & ROI Chiến Dịch Marketing (Holdout T04/2020)")
        eltv_df = load_parquet_df(str(gold / "purchase_expected_ltv_deciles.parquet"))
        active_decile_df = decile_df
        if eltv_df is not None and not eltv_df.empty:
            rank_mode = st.segmented_control(
                "Chiến Lược Xếp Hạng Khách Hàng",
                options=["prob", "eltv"],
                default="eltv",
                format_func=lambda x: "Theo Xác Suất P(mua)" if x == "prob" else "Two-Stage Expected LTV: P(mua) × E[GMV | mua]",
            )
            if rank_mode != "prob":
                active_decile_df = eltv_df

        s1, s2, s3 = st.columns(3)
        top_deciles = s1.slider("Nhắm Top N Phân Vị (Decile)", min_value=1, max_value=10, value=2)
        margin_pct = s2.slider("Biên Lợi Nhuận Gộp (%)", min_value=5, max_value=50, value=20)
        contact_cost = s3.slider("Chi Phí Tiếp Cận / Khách Hàng ($)", min_value=0.5, max_value=20.0, value=2.0, step=0.5)

        targeted = active_decile_df[active_decile_df["decile"] <= top_deciles]
        n_targeted = int(targeted["n_users"].sum())
        captured_gmv = float(targeted["segment_gmv"].sum())
        total_gmv = float(active_decile_df["segment_gmv"].sum())
        cost = n_targeted * contact_cost
        gross_profit = captured_gmv * (margin_pct / 100.0)
        net_profit = gross_profit - cost
        roi_pct = (net_profit / max(1.0, cost)) * 100.0

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Khách Hàng Nhắm Tới", f"{n_targeted:,} ({top_deciles * 10}%)")
        m2.metric("Doanh Thu Bắt Được", f"${captured_gmv:,.0f} ({captured_gmv / max(1.0, total_gmv) * 100:.1f}%)")
        m3.metric("Chi Phí Chiến Dịch", f"${cost:,.0f}")
        m4.metric("Lợi Nhuận Ròng Ước Tính", f"${net_profit:,.0f}", delta=f"ROI {roi_pct:,.0f}%")

        fig_lift = px.bar(
            active_decile_df,
            x="decile",
            y="lift_vs_random",
            color="cum_gmv_captured_pct",
            text_auto=".2f",
            labels={"decile": "Phân Vị Điểm Dự Báo (1 = Cao Nhất)", "lift_vs_random": "Lift So Với Ngẫu Nhiên", "cum_gmv_captured_pct": "% GMV Tích Lũy"},
        )
        fig_lift.update_layout(height=300)
        st.plotly_chart(fig_lift, use_container_width=True)

    if psi_df is not None and not psi_df.empty:
        st.subheader("Kiểm Toán Dịch Chuyển Phân Phối COVID-19 (PSI: Tập Train T10–T02 vs. Test T04/2020)")
        fig_psi = px.bar(
            psi_df.head(15),
            x="feature",
            y="psi_train_vs_apr2020",
            color="drift_status",
            color_discrete_map={"stable": "#10B981", "moderate_drift": "#F59E0B", "significant_drift": "#EF4444"},
            labels={"psi_train_vs_apr2020": "Chỉ Số Ổn Định Phân Phối (PSI)", "feature": "Đặc Trưng", "drift_status": "Trạng Thái"},
        )
        fig_psi.add_hline(y=0.10, line_dash="dot", line_color="#F59E0B", annotation_text="Trung Bình (0.10)", annotation_position="bottom right")
        fig_psi.add_hline(y=0.25, line_dash="dash", line_color="#EF4444", annotation_text="Mạnh (0.25)", annotation_position="top right")
        fig_psi.update_layout(height=330)
        st.plotly_chart(fig_psi, use_container_width=True)


def render_recommender_page(gold: Path, metrics_dir: Path, models_dir: Path) -> None:
    st.title("Hệ Thống Gợi Ý Sản Phẩm Lai & Demo Cold-Start Trực Tiếp")
    rec_metrics = load_json_file(str(metrics_dir / "recommender_metrics.json"))
    colab_metrics = load_json_file(str(metrics_dir / "pyspark_colab_metrics.json"))
    als_df = load_parquet_df(str(gold / "als_sample_recommendations.parquet"))
    catalog_df = load_parquet_df(str(gold / "product_catalog.parquet"))
    demo_users_df = load_parquet_df(str(gold / "recommender_demo_users.parquet"))
    rec_model = load_recommender_model(str(models_dir / "recommender_hybrid.joblib"))

    if rec_metrics is None and als_df is None:
        st.info("Hãy chạy `ecom train-recommender` hoặc đồng bộ `als_sample_recommendations.parquet` để xem kết quả gợi ý.")
        return

    if rec_metrics is not None:
        k = rec_metrics.get("top_k", 10)
        st.subheader(f"Bảng Xếp Hạng Offline Top-{k} (Đánh Giá Trên Đơn Mua Thật Tháng 04/2020)")
        eval_segment = st.segmented_control(
            "Nhóm Đối Tượng Đánh Giá",
            options=["warm_users", "all_users", "cold_users"],
            default="warm_users",
            format_func=lambda x: {"warm_users": "Khách Có Lịch Sử (Warm)", "all_users": "Toàn Bộ Khách Hàng", "cold_users": "Khách Mới (Cold-Start)"}[x],
        )
        seg_key = eval_segment or "warm_users"

        bench_rows = []
        for name, segs in rec_metrics["benchmarks"].items():
            m = segs[seg_key]
            bench_rows.append(
                {
                    "Mô Hình": name,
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
            melted = bench_df.melt(id_vars=["Mô Hình"], value_vars=[f"Recall@{k}", f"NDCG@{k}", f"HitRate@{k}"], var_name="Chỉ Số", value_name="Điểm")
            fig_b = px.bar(melted, x="Mô Hình", y="Điểm", color="Chỉ Số", barmode="group", text_auto=".3f")
            fig_b.update_layout(height=320, xaxis_title="")
            st.plotly_chart(fig_b, use_container_width=True)
    else:
        k = 10

    st.divider()
    tab_als, tab_warm, tab_cold = st.tabs([
        "PySpark ALS 7 Tháng Thực (Colab)",
        "Kiểm Tra Khách Hàng Có Lịch Sử (Warm)",
        "Mô Phỏng Phiên / Giỏ Hàng Trực Tiếp (Cold-Start)",
    ])

    cat_lookup = {}
    if catalog_df is not None:
        cat_lookup = catalog_df.set_index("product_id").to_dict(orient="index")

    def enrich_products(pids: list[int], hits: set[int] | None = None) -> pd.DataFrame:
        rows = []
        for rank, pid in enumerate(pids, start=1):
            info = cat_lookup.get(pid, {})
            row = {
                "Hạng": rank,
                "Mã SP": pid,
                "Danh Mục": f"{info.get('cat_l1', 'unknown')}.{info.get('cat_l2', 'unknown')}",
                "Thương Hiệu": info.get("brand", "unknown"),
                "Giá ($)": info.get("median_price", 0.0),
                "Lượt Mua Lịch Sử": info.get("total_purchases", 0),
            }
            if hits is not None:
                row["Mua Thật T04/2020?"] = "TRÚNG" if pid in hits else ""
            rows.append(row)
        return pd.DataFrame(rows)

    with tab_als:
        if als_df is not None and not als_df.empty:
            if colab_metrics:
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Số Tháng Dữ Liệu (Colab)", f"{colab_metrics.get('n_months_loaded', 7)}")
                m2.metric("ALS Warm Recall@10", f"{colab_metrics.get('als_warm_recall_at_10', 0.0):.4f}")
                m3.metric("ALS Warm HitRate@10", f"{colab_metrics.get('als_warm_hit_rate_at_10', 0.0):.4f}")
                m4.metric("Mốc Cắt Huấn Luyện", str(colab_metrics.get("als_cutoff", "2020-04-01"))[:10])
            als_users = sorted(als_df["user_id"].unique().tolist())
            sel_als_uid = st.selectbox("Chọn Mã Khách Hàng Từ Tập Mẫu PySpark ALS 7 Tháng", als_users)
            u_als = als_df[als_df["user_id"] == sel_als_uid].sort_values("rec_rank").copy()
            u_als = u_als.assign(
                **{
                    "Hạng": u_als["rec_rank"],
                    "Mã SP": u_als["product_id"],
                    "Danh Mục": u_als["cat_l1"].astype(str) + "." + u_als["cat_l2"].astype(str),
                    "Thương Hiệu": u_als["brand"],
                    "Giá ($)": u_als["median_price"].astype(float),
                    "Điểm ALS": u_als["als_score"].astype(float).round(4),
                }
            )[["Hạng", "Mã SP", "Danh Mục", "Thương Hiệu", "Giá ($)", "Điểm ALS"]]
            st.dataframe(u_als, use_container_width=True, hide_index=True)
        else:
            st.info("Chưa có `als_sample_recommendations.parquet` từ Colab.")

    with tab_warm:
        if demo_users_df is not None and not demo_users_df.empty:
            selected_uid = st.selectbox("Chọn Mã Khách Hàng (user_id)", demo_users_df["user_id"].tolist())
            u_row = demo_users_df[demo_users_df["user_id"] == selected_uid].iloc[0]
            st.caption(
                f"Danh mục ưa thích: **{u_row['preferred_cat_l1']}** | "
                f"Số sản phẩm đã tương tác: **{u_row['n_items_interacted']}** | "
                f"Luồng định tuyến: `{u_row['route']}`"
            )
            c_left, c_right = st.columns(2)
            with c_left:
                st.markdown("**Lịch Sử Tương Tác Nổi Bật Trước Mốc Cắt (< 2020-04-01)**")
                st.dataframe(enrich_products(list(u_row["top_history_products"])), use_container_width=True, hide_index=True)
            with c_right:
                st.markdown(f"**Top-{k} Sản Phẩm Gợi Ý Từ Hệ Thống Lai**")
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
                "Chọn 1–3 sản phẩm đang xem trong phiên hiện tại (để trống để thử nghiệm Cold-Start hoàn toàn):",
                options=list(label_map.keys()),
                default=list(label_map.keys())[:2],
            )
            seed_pids = [label_map[k_lbl] for k_lbl in picked]
            recs, route = rec_model.recommend_for_basket(seed_pids, k=k)
            st.caption(f"Luồng gợi ý trực tiếp: `{route}`")
            st.dataframe(enrich_products(recs), use_container_width=True, hide_index=True)


def render_pricing_brand_page(gold: Path) -> None:
    st.title("Phân Tích Độ Co Giãn Giá & Ma Trận Chiến Lược Thương Hiệu")
    st.caption("Khai thác trực tiếp bảng danh mục sản phẩm & bảng xếp hạng thương hiệu thực tế trên toàn bộ 7 tháng (411.7M sự kiện).")

    brand_df = load_parquet_df(str(gold / "brand_leaderboard.parquet"))
    cat_df = load_parquet_df(str(gold / "product_catalog.parquet"))

    if (brand_df is None or brand_df.empty) and (cat_df is None or cat_df.empty):
        st.info("Chưa tìm thấy `brand_leaderboard.parquet` hoặc `product_catalog.parquet` trong thư mục Gold.")
        return

    c1, c2, c3, c4 = st.columns(4)
    if cat_df is not None and not cat_df.empty:
        c1.metric("Tổng Sản Phẩm Danh Mục", f"{len(cat_df):,}")
    if brand_df is not None and not brand_df.empty:
        b_clean = brand_df.copy()
        for col in ["gmv", "avg_price", "cvr"]:
            b_clean[col] = b_clean[col].astype(float)
        top_gmv = b_clean.sort_values("gmv", ascending=False).iloc[0]
        top_vol = b_clean.sort_values("purchases", ascending=False).iloc[0]
        top10_share = b_clean.sort_values("gmv", ascending=False).head(10)["gmv"].sum() / max(1.0, b_clean["gmv"].sum()) * 100.0
        c2.metric(f"Dẫn Đầu Doanh Thu ({top_gmv['brand']})", _fmt_compact(float(top_gmv["gmv"]), "$"))
        c3.metric(f"Dẫn Đầu Số Đơn ({top_vol['brand']})", _fmt_compact(float(top_vol["purchases"])))
        c4.metric("Tập Trung GMV (Top 10 / Top 100)", f"{top10_share:.1f}%")

        st.subheader("Ma Trận Hiệu Suất Thương Hiệu (Số Đơn Mua vs. Tỷ Lệ Chuyển Đổi)")
        b_plot = b_clean[b_clean["brand"] != "unknown"].head(40).copy()
        b_plot["cvr_pct"] = b_plot["cvr"] * 100.0
        fig_bcg = px.scatter(
            b_plot,
            x="purchases",
            y="cvr_pct",
            size="gmv",
            color="avg_price",
            hover_name="brand",
            log_x=True,
            size_max=55,
            color_continuous_scale="Viridis",
            labels={
                "purchases": "Tổng Đơn Mua (Thang Log)",
                "cvr_pct": "Tỷ Lệ Chuyển Đổi View→Mua (%)",
                "gmv": "GMV ($)",
                "avg_price": "Giá Trung Bình ($)",
            },
        )
        fig_bcg.update_layout(height=400)
        st.plotly_chart(fig_bcg, use_container_width=True)

    if cat_df is not None and not cat_df.empty:
        st.divider()
        st.subheader("Độ Co Giãn Giá & Phễu Chuyển Đổi Theo Phân Khúc Giá")
        cats = ["Tất cả ngành hàng"] + sorted([c for c in cat_df["cat_l1"].dropna().unique().tolist() if c != "unknown"])
        sel_cat = st.selectbox("Lọc Theo Ngành Hàng Cấp 1 (cat_l1)", cats)
        sub = cat_df if sel_cat == "Tất cả ngành hàng" else cat_df[cat_df["cat_l1"] == sel_cat]
        sub = sub.copy()
        for col in ["median_price", "total_views", "total_carts", "total_purchases", "total_gmv"]:
            sub[col] = sub[col].astype(float)

        bins = [-0.01, 25.0, 100.0, 300.0, 800.0, float("inf")]
        labels = ["<$25", "$25–$100", "$100–$300", "$300–$800", ">$800 (Cao cấp)"]
        sub["price_tier"] = pd.cut(sub["median_price"], bins=bins, labels=labels)
        tier_agg = sub.groupby("price_tier", observed=False, as_index=False).agg(
            n_products=("product_id", "count"),
            views=("total_views", "sum"),
            carts=("total_carts", "sum"),
            purchases=("total_purchases", "sum"),
            gmv=("total_gmv", "sum"),
        )
        tier_agg["view_to_cart_pct"] = (tier_agg["carts"] / tier_agg["views"].clip(lower=1.0) * 100.0).round(2)
        tier_agg["view_to_purchase_pct"] = (tier_agg["purchases"] / tier_agg["views"].clip(lower=1.0) * 100.0).round(2)

        col_l, col_r = st.columns(2)
        with col_l:
            fig_tier = px.bar(
                tier_agg,
                x="price_tier",
                y="view_to_purchase_pct",
                color="gmv",
                text_auto=".2f",
                color_continuous_scale="Teal",
                labels={"price_tier": "Phân Khúc Giá", "view_to_purchase_pct": "CVR View→Mua (%)", "gmv": "GMV ($)"},
            )
            fig_tier.update_layout(height=340)
            st.plotly_chart(fig_tier, use_container_width=True)
        with col_r:
            st.dataframe(
                tier_agg.rename(
                    columns={
                        "price_tier": "Phân Khúc Giá",
                        "n_products": "Số Sản Phẩm",
                        "views": "Lượt Xem",
                        "carts": "Thêm Giỏ",
                        "purchases": "Đơn Mua",
                        "gmv": "GMV ($)",
                        "view_to_cart_pct": "View→Cart (%)",
                        "view_to_purchase_pct": "CVR (%)",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

        st.subheader("Cơ Hội Tối Ưu Giá & Flash Sale (Xem Nhiều Nhưng Chốt Đơn Thấp)")
        valid_sub = sub[sub["total_views"] >= 1000].copy()
        if not valid_sub.empty:
            valid_sub["cvr_pct"] = valid_sub["total_purchases"] / valid_sub["total_views"] * 100.0
            med_cvr = float(valid_sub["cvr_pct"].median())
            opp = valid_sub[valid_sub["cvr_pct"] < med_cvr * 0.5].copy()
            opp["missed_orders_est"] = ((med_cvr - opp["cvr_pct"]) / 100.0 * opp["total_views"]).round(0).astype(int)
            opp_top = opp.sort_values("missed_orders_est", ascending=False).head(15)[
                ["product_id", "cat_l1", "cat_l2", "brand", "median_price", "total_views", "total_purchases", "cvr_pct", "missed_orders_est"]
            ].rename(
                columns={
                    "product_id": "Mã SP",
                    "cat_l1": "Ngành L1",
                    "cat_l2": "Ngành L2",
                    "brand": "Thương Hiệu",
                    "median_price": "Giá Trung Vị ($)",
                    "total_views": "Lượt Xem",
                    "total_purchases": "Đơn Mua",
                    "cvr_pct": "CVR (%)",
                    "missed_orders_est": "Đơn Bỏ Lỡ Ước Tính",
                }
            )
            st.caption(f"Trung vị CVR nhóm sản phẩm ≥1,000 lượt xem: **{med_cvr:.2f}%**. Các sản phẩm dưới đây có lượng xem lớn nhưng CVR < 50% trung vị:")
            st.dataframe(opp_top, use_container_width=True, hide_index=True)


def render_cart_abandonment_page(gold: Path, metrics_dir: Path) -> None:
    st.title("Dự Báo Bỏ Giỏ Hàng Trong Phiên (In-Session Cart Abandonment)")
    st.caption("Dự báo ngay tại thời điểm khách bấm `cart` đầu tiên trong phiên (0 rò rỉ tương lai) để kích hoạt popup voucher giữ chân.")

    ca_metrics = load_json_file(str(metrics_dir / "cart_abandonment_metrics.json"))
    shap_df = load_parquet_df(str(gold / "cart_abandonment_shap.parquet"))
    thr_df = load_parquet_df(str(gold / "cart_abandonment_thresholds.parquet"))

    if ca_metrics is None:
        st.info("Hãy chạy `uv run ecom train-cart-abandonment` để huấn luyện mô hình dự báo bỏ giỏ hàng trong phiên.")
        return

    oot = ca_metrics["test_apr2020_oot"]
    lgb_cal = oot["lightgbm_calibrated"]
    lr = oot["logistic_regression"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("OOT T04/2020 PR-AUC", f"{lgb_cal['pr_auc']:.4f}", delta=f"{lgb_cal['pr_auc'] - lr['pr_auc']:+.4f} vs LogReg")
    c2.metric("OOT T04/2020 ROC-AUC", f"{lgb_cal['roc_auc']:.4f}", delta=f"{lgb_cal['roc_auc'] - lr['roc_auc']:+.4f} vs LogReg")
    c3.metric("Brier Score Hiệu Chỉnh", f"{lgb_cal['brier_score']:.4f}")
    c4.metric("Số Phiên Kiểm Định OOT", f"{ca_metrics.get('n_test_sessions', 0):,}")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Yếu Tố Ảnh Hưởng Đến Bỏ Giỏ Hàng (SHAP)")
        if shap_df is not None and not shap_df.empty:
            top_s = shap_df.sort_values("mean_abs_shap", ascending=True)
            fig_s = px.bar(
                top_s,
                x="mean_abs_shap",
                y="feature",
                orientation="h",
                color="mean_abs_shap",
                color_continuous_scale="Oranges",
                labels={"mean_abs_shap": "Giá Trị |SHAP| Trung Bình", "feature": "Đặc Trưng Phiên"},
            )
            fig_s.update_layout(height=360, coloraxis_showscale=False, yaxis_title="")
            st.plotly_chart(fig_s, use_container_width=True)

    with col2:
        st.subheader("Đánh Đổi Ngưỡng Kích Hoạt Popup Giữ Chân")
        if thr_df is not None and not thr_df.empty:
            sel_thr = st.select_slider(
                "Chọn Ngưỡng Xác Suất Bỏ Giỏ Để Bật Popup Voucher",
                options=thr_df["threshold"].tolist(),
                value=0.60 if 0.60 in thr_df["threshold"].tolist() else thr_df["threshold"].iloc[len(thr_df) // 2],
            )
            row = thr_df[thr_df["threshold"] == sel_thr].iloc[0]
            k1, k2, k3 = st.columns(3)
            k1.metric("Phiên Bật Popup", f"{int(row['flagged_sessions']):,} ({row['flagged_pct']:.1f}%)")
            k2.metric("Precision / Recall", f"{row['precision']*100:.1f}% / {row['recall']*100:.1f}%")
            k3.metric("GMV Giỏ Hàng Rủi Ro", _fmt_compact(float(row["at_risk_gmv"]), "$"))
            st.dataframe(thr_df, use_container_width=True, hide_index=True)


def render_cross_sell_page(gold: Path) -> None:
    st.title("Combo Mua Kèm Trong Phiên (Cross-Sell Market Basket)")
    st.caption("Phân tích đồng xuất hiện trong cùng phiên mua (Co-occurrence + Support + Confidence + Lift) ở cả cấp Ngành hàng (cat_l2) và Sản phẩm.")

    prod_df = load_parquet_df(str(gold / "cross_sell_product_pairs.parquet"))
    cat_df = load_parquet_df(str(gold / "cross_sell_category_pairs.parquet"))

    if (prod_df is None or prod_df.empty) and (cat_df is None or cat_df.empty):
        st.info("Hãy chạy `uv run ecom build-cross-sell` hoặc đồng bộ từ Colab để tạo bảng Cross-Sell Market Basket.")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cặp Sản Phẩm Mua Kèm", f"{len(prod_df):,}" if prod_df is not None else "0")
    c2.metric("Cặp Ngành Hàng (cat_l2)", f"{len(cat_df):,}" if cat_df is not None else "0")
    if prod_df is not None and not prod_df.empty:
        top_p = prod_df.sort_values("co_purchases", ascending=False).iloc[0]
        max_lift = float(prod_df["lift"].astype(float).max())
        c3.metric("Số Lượt Mua Kèm Top 1", f"{int(top_p['co_purchases']):,}")
        c4.metric("Lift Sản Phẩm Cao Nhất", f"{max_lift:.1f}x")

    if cat_df is not None and not cat_df.empty:
        st.subheader("Combo Ngành Hàng (cat_l2) Mua Kèm Phổ Biến Nhất")
        c_plot = cat_df.head(20).copy()
        for col in ["support_pct", "confidence_a_to_b", "confidence_b_to_a", "lift"]:
            c_plot[col] = c_plot[col].astype(float)
        c_plot["pair_label"] = c_plot["category_a"] + "  +  " + c_plot["category_b"]
        col_l, col_r = st.columns([1.2, 1.3])
        with col_l:
            fig_c = px.bar(
                c_plot.head(12).sort_values("co_purchases", ascending=True),
                x="co_purchases",
                y="pair_label",
                color="lift",
                orientation="h",
                color_continuous_scale="Teal",
                labels={"co_purchases": "Số Phiên Mua Kèm", "pair_label": "Cặp Ngành Hàng", "lift": "Lift"},
            )
            fig_c.update_layout(height=360, yaxis_title="")
            st.plotly_chart(fig_c, use_container_width=True)
        with col_r:
            st.dataframe(
                c_plot[["category_a", "category_b", "co_purchases", "support_pct", "confidence_a_to_b", "lift"]].rename(
                    columns={
                        "category_a": "Ngành A",
                        "category_b": "Ngành B",
                        "co_purchases": "Phiên Mua Kèm",
                        "support_pct": "Support (%)",
                        "confidence_a_to_b": "Confidence A→B",
                        "lift": "Lift",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

    if prod_df is not None and not prod_df.empty:
        st.divider()
        st.subheader("Tra Cứu Gợi Ý Mua Kèm Theo Sản Phẩm (Khách Mua A → Gợi Ý B)")
        p_clean = prod_df.copy()
        for col in ["price_a", "price_b", "support_pct", "confidence_a_to_b", "lift"]:
            p_clean[col] = p_clean[col].astype(float)
        opts_df = p_clean[["product_a", "cat_l1_a", "cat_l2_a", "brand_a", "price_a"]].drop_duplicates("product_a")
        label_map = {
            f"{int(r.product_a)} | {r.cat_l1_a}.{r.cat_l2_a} | {r.brand_a} (${r.price_a:.0f})": int(r.product_a)
            for r in opts_df.head(100).itertuples()
        }
        sel_lbl = st.selectbox("Chọn Sản Phẩm Gốc (A)", list(label_map.keys()))
        sel_pid = label_map[sel_lbl]
        recs_b = p_clean[p_clean["product_a"] == sel_pid].sort_values(["co_purchases", "lift"], ascending=False)
        st.dataframe(
            recs_b[["product_b", "cat_l1_b", "cat_l2_b", "brand_b", "price_b", "co_purchases", "confidence_a_to_b", "lift"]].rename(
                columns={
                    "product_b": "Mã SP Mua Kèm (B)",
                    "cat_l1_b": "Ngành L1",
                    "cat_l2_b": "Ngành L2",
                    "brand_b": "Thương Hiệu",
                    "price_b": "Giá ($)",
                    "co_purchases": "Phiên Mua Kèm",
                    "confidence_a_to_b": "Confidence A→B",
                    "lift": "Lift",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )


def render_streaming_page(gold: Path, metrics_dir: Path) -> None:
    st.title("Speed Layer: Spark Structured Streaming & Cảnh Báo Vận Hành Thời Gian Thực")
    st.caption(
        "Giám sát luồng clickstream theo cửa sổ trượt 5 phút (Watermark 10 phút) để bắt tức thời sự cố sập cổng thanh toán, "
        "đột biến Flash-Sale (>3σ) và cơn bão Bot tốc độ cao."
    )

    win_df = load_parquet_df(str(gold / "streaming_window_metrics.parquet"))
    alerts_df = load_parquet_df(str(gold / "streaming_alerts.parquet"))
    s_metrics = load_json_file(str(metrics_dir / "streaming_metrics.json"))

    if win_df is None or win_df.empty:
        st.info("Hãy chạy `uv run ecom run-streaming` hoặc đồng bộ từ Colab để tạo dữ liệu Speed Layer Streaming.")
        return

    wdf = win_df.copy()
    wdf["window_start"] = pd.to_datetime(wdf["window_start"])
    for col in ["total_events", "views", "carts", "purchases", "gmv", "bot_events"]:
        wdf[col] = pd.to_numeric(wdf[col], errors="coerce").fillna(0.0)
    wdf["stream_date"] = wdf["window_start"].dt.strftime("%Y-%m-%d")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Cửa Sổ Luồng (5 Phút)", f"{len(wdf):,}")
    c2.metric("Sự Kiện Qua Luồng", _fmt_compact(float(wdf["total_events"].sum())))
    c3.metric("Đỉnh Traffic / 5 Phút", f"{int(wdf['total_events'].max()):,}")
    c4.metric("Đỉnh GMV / 5 Phút", _fmt_compact(float(wdf["gmv"].max()), "$"))
    n_al = int(s_metrics["n_alerts"]) if s_metrics and "n_alerts" in s_metrics else (len(alerts_df) if alerts_df is not None else 0)
    c5.metric("Cảnh Báo Phát Hiện", f"{n_al:,}")

    avail_days = ["Tất cả ngày phát lại"] + sorted(wdf["stream_date"].unique().tolist())
    col_f1, col_f2 = st.columns([1.3, 1.7])
    with col_f1:
        sel_day = st.selectbox("Chọn Ngày Phát Lại Luồng Sự Kiện (Micro-Batch Replay)", avail_days)
    sub_w = wdf if sel_day == "Tất cả ngày phát lại" else wdf[wdf["stream_date"] == sel_day].copy()
    with col_f2:
        max_idx = max(1, len(sub_w))
        step_n = st.slider(" Tua Dòng Thời Gian (Số Cửa Sổ 5 Phút Đã Phát)", min_value=min(12, max_idx), max_value=max_idx, value=max_idx)
    replay_w = sub_w.iloc[:step_n].copy()

    fig_st = go.Figure()
    fig_st.add_trace(
        go.Scatter(
            x=replay_w["window_start"],
            y=replay_w["total_events"],
            mode="lines",
            name="Lưu Lượng (Sự Kiện / 5m)",
            line={"color": "#3B82F6", "width": 2},
        )
    )
    fig_st.add_trace(
        go.Scatter(
            x=replay_w["window_start"],
            y=replay_w["gmv"],
            mode="lines",
            name="Doanh Thu GMV ($ / 5m)",
            yaxis="y2",
            line={"color": "#10B981", "width": 2},
        )
    )
    anom_pts = replay_w[replay_w["anomaly_status"] != "NORMAL"]
    if not anom_pts.empty:
        color_map = {
            "CRITICAL_CHECKOUT_OUTAGE": "#EF4444",
            "FLASH_SALE_GMV_SURGE": "#F59E0B",
            "BOT_TRAFFIC_BURST": "#8B5CF6",
        }
        for a_type, grp in anom_pts.groupby("anomaly_status"):
            fig_st.add_trace(
                go.Scatter(
                    x=grp["window_start"],
                    y=grp["total_events"],
                    mode="markers",
                    name=f"Cảnh báo: {a_type}",
                    marker={"color": color_map.get(str(a_type), "#EF4444"), "size": 8, "symbol": "diamond"},
                )
            )
    fig_st.update_layout(
        height=390,
        xaxis_title="Thời Gian Cửa Sổ (UTC)",
        yaxis={"title": "Sự Kiện / 5 Phút"},
        yaxis2={"title": "GMV ($ / 5 Phút)", "overlaying": "y", "side": "right"},
        legend={"orientation": "h", "y": 1.12},
    )
    st.plotly_chart(fig_st, use_container_width=True)

    if alerts_df is not None and not alerts_df.empty:
        adf = alerts_df.copy()
        adf["window_start"] = pd.to_datetime(adf["window_start"])
        if sel_day != "Tất cả ngày phát lại":
            adf = adf[adf["window_start"].dt.strftime("%Y-%m-%d") == sel_day]
        col_a1, col_a2 = st.columns([1.0, 1.8])
        with col_a1:
            st.subheader("Phân Bổ Cảnh Báo Theo Loại")
            cnt_df = adf["alert_type"].value_counts().reset_index()
            cnt_df.columns = ["Loại Cảnh Báo", "Số Cửa Sổ"]
            fig_ac = px.bar(cnt_df, x="Loại Cảnh Báo", y="Số Cửa Sổ", color="Loại Cảnh Báo", text_auto=True)
            fig_ac.update_layout(height=320, showlegend=False, xaxis_title="")
            st.plotly_chart(fig_ac, use_container_width=True)
        with col_a2:
            st.subheader("Nhật Ký Sự Cố Thời Gian Thực (Incident Feed)")
            st.dataframe(adf.sort_values("z_score", ascending=False).head(50), use_container_width=True, hide_index=True)


def render_forecasting_page(gold: Path, metrics_dir: Path) -> None:
    st.title("Dự Báo Chuỗi Thời Gian Nhu Cầu & GMV Đa Ngành Hàng (Quantile P10–P50–P90)")
    st.caption(
        "Mô hình Global Multi-Series LightGBM Quantile Regressor dự báo đồng thời phân vị P10 / P50 / P90 (khoảng tin cậy 80%) "
        "cho Toàn sàn & 13 ngành hàng cấp 1, kiểm định Out-of-Time tháng 04/2020 và phóng chiếu 14 ngày tiếp theo."
    )

    preds_df = load_parquet_df(str(gold / "demand_forecast_predictions.parquet"))
    cat_m_df = load_parquet_df(str(gold / "demand_forecast_metrics_by_category.parquet"))
    f_metrics = load_json_file(str(metrics_dir / "demand_forecast_metrics.json"))

    if preds_df is None or preds_df.empty or f_metrics is None:
        st.info("Hãy chạy `uv run ecom train-forecasting` hoặc đồng bộ từ Colab để tạo dữ liệu dự báo chuỗi thời gian.")
        return

    pdf = preds_df.copy()
    pdf["event_date"] = pd.to_datetime(pdf["event_date"])

    ctl1, ctl2 = st.columns([1.2, 1.5])
    with ctl1:
        tgt = st.segmented_control(
            "Chỉ Tiêu Dự Báo",
            options=["gmv", "purchases"],
            default="gmv",
            format_func=lambda x: "Doanh Thu GMV ($)" if x == "gmv" else "Số Đơn Mua Hàng",
        ) or "gmv"
    series_opts = sorted(pdf["series_id"].unique().tolist(), key=lambda s: (0 if s == "ALL_STORE" else 1, s))
    with ctl2:
        sel_sid = st.selectbox("Chọn Chuỗi Thời Gian (Toàn Sàn hoặc Ngành Hàng cat_l1)", series_opts)

    tm = f_metrics["targets"][tgt]
    sub_p = pdf[(pdf["target"] == tgt) & (pdf["series_id"] == sel_sid)].sort_values("event_date").copy()
    fwd_p = sub_p[sub_p["split"] == "forecast_next_14d"]
    fwd_p50_sum = float(fwd_p["pred_p50"].sum()) if not fwd_p.empty else 0.0
    fwd_safety_buf = float((fwd_p["pred_p90"] - fwd_p["pred_p50"]).clip(lower=0.0).sum()) if not fwd_p.empty else 0.0
    unit_pfx = "$" if tgt == "gmv" else ""

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Sai Số WAPE (OOT T04/2020)",
        f"{tm['lgbm_wape_pct']:.2f}%",
        delta=f"{tm['lgbm_wape_pct'] - tm['naive7_wape_pct']:+.2f} đ.% vs Naive-7d",
        delta_color="inverse",
    )
    k2.metric("Độ Phủ Khoảng Tin Cậy 80% (P10–P90)", f"{tm['interval_80_coverage_pct']:.1f}%")
    k3.metric("Tổng Dự Báo P50 (14 Ngày Tới)", _fmt_compact(fwd_p50_sum, unit_pfx))
    k4.metric("Đệm An Toàn P90 − P50 (14 Ngày)", _fmt_compact(fwd_safety_buf, unit_pfx))

    st.subheader(f"Biểu Đồ Quạt Phân Vị P10–P50–P90: `{sel_sid}`")
    fc_part = sub_p[sub_p["split"].isin(["oot_apr2020", "forecast_next_14d"])].copy()
    act_part = sub_p[sub_p["actual"].notna()].copy()

    fig_f = go.Figure()
    if not fc_part.empty:
        fig_f.add_trace(
            go.Scatter(
                x=pd.concat([fc_part["event_date"], fc_part["event_date"].iloc[::-1]]),
                y=pd.concat([fc_part["pred_p90"], fc_part["pred_p10"].iloc[::-1]]),
                fill="toself",
                fillcolor="rgba(16, 185, 129, 0.20)",
                line={"color": "rgba(255,255,255,0)"},
                name="Khoảng Tin Cậy 80% [P10, P90]",
            )
        )
        fig_f.add_trace(
            go.Scatter(
                x=fc_part["event_date"],
                y=fc_part["naive_lag7"],
                mode="lines",
                name="Seasonal Naive (t-7)",
                line={"color": "#9CA3AF", "width": 1.5, "dash": "dot"},
            )
        )
        fig_f.add_trace(
            go.Scatter(
                x=fc_part["event_date"],
                y=fc_part["pred_p50"],
                mode="lines+markers",
                name="Dự Báo Trung Vị LightGBM (P50)",
                line={"color": "#10B981", "width": 2.5},
            )
        )
    if not act_part.empty:
        fig_f.add_trace(
            go.Scatter(
                x=act_part["event_date"],
                y=act_part["actual"],
                mode="lines+markers",
                name="Thực Tế (Actual)",
                line={"color": "#1D4ED8", "width": 2},
            )
        )
    fig_f.update_layout(
        height=410,
        xaxis_title="Ngày",
        yaxis_title="GMV ($)" if tgt == "gmv" else "Số Đơn Mua",
        legend={"orientation": "h", "y": 1.12},
    )
    st.plotly_chart(fig_f, use_container_width=True)

    if cat_m_df is not None and not cat_m_df.empty:
        st.subheader("Bảng Xếp Hạng Độ Chính Xác Theo Ngành Hàng (OOT Tháng 04/2020: LightGBM vs. Seasonal Naive-7d)")
        cm = cat_m_df[cat_m_df["target"] == tgt].sort_values("oot_actual_total", ascending=False).copy()
        col_c1, col_c2 = st.columns([1.1, 1.4])
        with col_c1:
            cm_melt = cm.melt(
                id_vars=["series_id"],
                value_vars=["lgbm_wape_pct", "naive7_wape_pct"],
                var_name="Mô Hình",
                value_name="WAPE (%)",
            )
            cm_melt["Mô Hình"] = cm_melt["Mô Hình"].replace(
                {"lgbm_wape_pct": "LightGBM Quantile (P50)", "naive7_wape_pct": "Seasonal Naive (t-7)"}
            )
            fig_cm = px.bar(cm_melt, x="WAPE (%)", y="series_id", color="Mô Hình", barmode="group", orientation="h")
            fig_cm.update_layout(height=380, yaxis_title="")
            st.plotly_chart(fig_cm, use_container_width=True)
        with col_c2:
            st.dataframe(cm, use_container_width=True, hide_index=True)


def _call_api_or_local(
    endpoint: str,
    method: str,
    payload: dict[str, Any] | None,
    api_base: str,
    use_http: bool,
    local_engine: ServingEngine,
) -> tuple[dict[str, Any], str]:
    if use_http:
        try:
            url = f"{api_base}{endpoint}"
            resp = httpx.post(url, json=payload, timeout=2.0) if method == "POST" else httpx.get(url, timeout=2.0)
            resp.raise_for_status()
            return resp.json(), f"HTTP {method} {url}"
        except Exception:
            pass

    if endpoint == "/v1/cart-abandonment/score" and payload is not None:
        return local_engine.score_cart_abandonment(CartSessionRequest(**payload)), "Serverless In-Process ServingEngine"
    if endpoint == "/v1/purchase-propensity/score" and payload is not None:
        return local_engine.score_purchase_propensity(PurchasePropensityRequest(**payload)), "Serverless In-Process ServingEngine"
    if endpoint == "/v1/recommend/basket" and payload is not None:
        return local_engine.recommend_for_basket(BasketRecommendRequest(**payload)), "Serverless In-Process ServingEngine"
    return local_engine.health(), "Serverless In-Process ServingEngine"


def render_api_playground_page(data_root: Path) -> None:
    st.title("Production FastAPI Microservice & Live Inference Playground")
    st.caption(
        "Kiểm thử trực tiếp tầng Serving API thời gian thực: tự động kết nối tới `FastAPI (:8000)` khi chạy Local/Docker "
        "và tự động chuyển sang `Serverless In-Process ServingEngine` khi triển khai trên Streamlit Community Cloud."
    )

    api_base = os.environ.get("FASTAPI_URL", "http://127.0.0.1:8000").rstrip("/")
    local_engine = get_serving_engine_cached(str(data_root))

    http_alive = False
    health_data: dict[str, Any] = {}
    try:
        r_h = httpx.get(f"{api_base}/health", timeout=0.6)
        if r_h.status_code == 200:
            http_alive = True
            health_data = r_h.json()
    except Exception:
        http_alive = False
    if not health_data:
        health_data = local_engine.health()

    h1, h2, h3, h4 = st.columns(4)
    h1.metric("Trạng Thái Serving", "🟢 FastAPI Live" if http_alive else "⚡ Serverless Engine")
    h2.metric("Mô Hình .joblib Đã Nạp", f"{len(health_data.get('loaded_models', []))}/3")
    h3.metric("Bảng Gold Sẵn Sàng", f"{health_data.get('gold_tables_available', 0)}")
    h4.metric("Swagger OpenAPI", f"{api_base}/docs" if http_alive else "In-Process Mode")

    tab_ca, tab_pp, tab_rec = st.tabs([
        "1. Cart Abandonment & Voucher Decision",
        "2. Purchase Propensity & Expected LTV",
        "3. Basket Recommender & Cross-Sell 5.44M",
    ])

    with tab_ca:
        c_in1, c_in2, c_in3 = st.columns(3)
        cart_p = c_in1.number_input("Giá Trị Giỏ Hàng ($)", min_value=5.0, max_value=10000.0, value=349.0, step=10.0)
        avg_vp = c_in1.number_input("Giá Trung Bình Đã Xem ($)", min_value=5.0, max_value=10000.0, value=210.0, step=10.0)
        v_cnt = c_in2.slider("Số Lượt Xem Trước Khi Thêm Giỏ", 0, 50, 7)
        rm_cnt = c_in2.slider("Số Lần Xóa Giỏ (remove_from_cart)", 0, 15, 2)
        dur_s = c_in3.slider("Thời Lượng Phiên Tới Lúc Cart (giây)", 5, 1800, 240)
        cat_s = c_in3.selectbox("Ngành Hàng Giỏ (cat_l1)", ["electronics", "appliances", "computers", "apparel", "construction", "sport"])

        ca_payload = {
            "views_before_cart": v_cnt,
            "unique_products_before_cart": max(1, min(v_cnt, 4)),
            "session_duration_to_cart_sec": float(dur_s),
            "remove_events_before_cart": rm_cnt,
            "cart_price": float(cart_p),
            "avg_viewed_price_before_cart": float(avg_vp),
            "event_hour": 21,
            "event_dow": 5,
            "cat_l1": cat_s,
        }
        ca_res, ca_transport = _call_api_or_local(
            "/v1/cart-abandonment/score", "POST", ca_payload, api_base, http_alive, local_engine
        )
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Xác Suất Bỏ Giỏ", f"{ca_res['abandonment_probability']*100:.1f}%", delta=ca_res["risk_tier"])
        m2.metric("Quyết Định Tự Động", ca_res["recommended_action"])
        m3.metric("Ngân Sách Voucher ($)", f"${ca_res['voucher_budget_usd']:.2f}")
        m4.metric("Độ Trễ Suy Luận", f"{ca_res['latency_ms']:.2f} ms")
        st.caption(f"Luồng thực thi: `{ca_transport}` | Lợi nhuận ròng kỳ vọng cứu được: **${ca_res['expected_rescued_net_profit_usd']:.2f}**")

        col_j1, col_j2 = st.columns(2)
        with col_j1:
            st.markdown("**cURL Request**")
            st.code(
                f"curl -X POST {api_base}/v1/cart-abandonment/score \\\n"
                f"  -H 'Content-Type: application/json' \\\n"
                f"  -d '{json.dumps(ca_payload)}'",
                language="bash",
            )
        with col_j2:
            st.markdown("**JSON Response**")
            st.json(ca_res)

    with tab_pp:
        p1, p2, p3 = st.columns(3)
        rec_buy = p1.slider("Số Ngày Từ Đơn Mua Cuối", 1, 180, 14)
        p_90 = p1.slider("Số Đơn Mua 90 Ngày Qua", 0, 30, 3)
        gmv_90 = p2.number_input("Tổng Chi Tiêu 90 Ngày ($)", min_value=0.0, max_value=50000.0, value=960.0, step=50.0)
        c_30 = p2.slider("Số Lần Thêm Giỏ 30 Ngày", 0, 40, 6)
        v_30 = p3.slider("Số Lượt Xem 30 Ngày", 1, 200, 38)
        p_cat = p3.selectbox("Danh Mục Ưa Thích", ["electronics", "computers", "appliances", "apparel", "construction"])

        pp_payload = {
            "days_since_last_event": float(min(rec_buy, 3)),
            "days_since_last_cart": float(min(rec_buy, 5)),
            "days_since_last_purchase": float(rec_buy),
            "events_7d": max(2, v_30 // 3),
            "events_30d": v_30 + c_30 + max(1, p_90 // 2),
            "events_90d": (v_30 + c_30) * 2 + p_90,
            "views_30d": v_30,
            "carts_30d": c_30,
            "purchases_30d": max(0, p_90 // 2),
            "purchases_90d": p_90,
            "gmv_90d": float(gmv_90),
            "avg_price_viewed_30d": round(float(gmv_90 / max(1, p_90)) if p_90 > 0 else 250.0, 2),
            "top_cat_l1": p_cat,
        }
        pp_res, pp_transport = _call_api_or_local(
            "/v1/purchase-propensity/score", "POST", pp_payload, api_base, http_alive, local_engine
        )
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Xác Suất Mua 30 Ngày", f"{pp_res['purchase_probability_30d']*100:.1f}%")
        r2.metric("Expected LTV 30 Ngày", f"${pp_res['expected_ltv_30d_usd']:.2f}")
        r3.metric("Trần Chi Phí CAC (20%)", f"${pp_res['max_profitable_cac_usd']:.2f}")
        r4.metric("Chiến Dịch Đề Xuất", pp_res["recommended_campaign"])
        st.caption(f"Luồng thực thi: `{pp_transport}` | Độ trễ: `{pp_res['latency_ms']:.2f} ms` | Bộ ước lượng LTV: `{pp_res['ltv_estimator']}`")
        st.json(pp_res)

    with tab_rec:
        seed_choices: dict[str, int] = {}
        if local_engine.cross_prod_df is not None and not local_engine.cross_prod_df.empty:
            top_seeds = local_engine.cross_prod_df[["product_a", "cat_l1_a", "cat_l2_a", "brand_a", "price_a"]].drop_duplicates("product_a").head(40)
            for r in top_seeds.itertuples(index=False):
                seed_choices[f"{int(r.product_a)} | {r.cat_l1_a}.{r.cat_l2_a} | {r.brand_a} (${float(r.price_a):.0f})"] = int(r.product_a)
        if not seed_choices:
            seed_choices = {"1005212 | construction.tools | samsung ($171)": 1005212, "1005100 | electronics.smartphone | samsung ($142)": 1005100}

        picked_lbls = st.multiselect(
            "Chọn Sản Phẩm Đang Có Trong Giỏ Hàng (Seed Basket)",
            options=list(seed_choices.keys()),
            default=list(seed_choices.keys())[:2],
        )
        rec_payload = {"seed_product_ids": [seed_choices[k] for k in picked_lbls], "top_k": 6}
        rec_res, rec_transport = _call_api_or_local(
            "/v1/recommend/basket", "POST", rec_payload, api_base, http_alive, local_engine
        )
        st.caption(f"Luồng thực thi: `{rec_transport}` | Route: `{rec_res['hybrid_route']}` | Độ trễ: `{rec_res['latency_ms']:.2f} ms`")
        rc1, rc2 = st.columns(2)
        with rc1:
            st.markdown("**Combo Mua Kèm Thực Tế (Từ 5.44M Phiên Mua)**")
            if rec_res["cross_sell_bundles"]:
                st.dataframe(pd.DataFrame(rec_res["cross_sell_bundles"]), use_container_width=True, hide_index=True)
            else:
                st.info("Chưa có cặp mua kèm trực tiếp cho giỏ này — chuyển sang Hybrid Cold-Start bên phải.")
        with rc2:
            st.markdown("**Gợi Ý Hybrid Item-Item BM25 / Cold-Start Router**")
            if rec_res["hybrid_recommendations"]:
                st.dataframe(pd.DataFrame(rec_res["hybrid_recommendations"]), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
