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
        ],
    )

    st.sidebar.divider()
    st.sidebar.markdown(
        "**Kiến trúc**: Hybrid Medallion Lakehouse  \n"
        "- Cục bộ: DuckDB + Polars + LightGBM  \n"
        "- Đám mây: PySpark 3.5 (Colab / Kaggle)  \n"
        "- Không rò rỉ mục tiêu & thời gian"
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
    else:
        render_cross_sell_page(gold)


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


if __name__ == "__main__":
    main()
