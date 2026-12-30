from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console

from ecom_lakehouse.analytics.cross_sell import build_cross_sell_marts
from ecom_lakehouse.analytics.gold_marts import build_gold_marts
from ecom_lakehouse.config import load_settings
from ecom_lakehouse.ingestion.bronze_to_silver import build_all_silver
from ecom_lakehouse.ingestion.download import download_month, generate_synthetic_lakehouse
from ecom_lakehouse.models.cart_abandonment import train_cart_abandonment
from ecom_lakehouse.models.demand_forecasting import train_demand_forecasting
from ecom_lakehouse.models.purchase_pred import train_purchase_propensity
from ecom_lakehouse.models.recommender import train_and_evaluate_recommender
from ecom_lakehouse.models.segmentation import train_user_segmentation
from ecom_lakehouse.quality.validator import compile_dq_summary
from ecom_lakehouse.streaming.speed_layer import run_speed_layer_streaming

app = typer.Typer(
    name="ecom",
    help="Công cụ dòng lệnh cho Hệ thống Lakehouse & ML Hành Vi Thương Mại Điện Tử Đa Danh Mục",
    no_args_is_help=True,
)
console = Console()


def _parse_months(months_arg: str, available_ids: list[str]) -> list[str]:
    if months_arg.strip().lower() == "all":
        return available_ids
    requested = [m.strip() for m in months_arg.split(",") if m.strip()]
    invalid = [m for m in requested if m not in available_ids]
    if invalid:
        raise typer.BadParameter(f"Tháng không hợp lệ: {invalid}. Danh sách hỗ trợ: {available_ids}")
    return requested


@app.command()
def download(
    months: str = typer.Option("2019-10", help="Danh sách tháng YYYY-MM cách nhau bởi dấu phẩy hoặc 'all'."),
    source: str = typer.Option("rees46", help="'rees46' (mirror trực tiếp 16.46 GB) hoặc 'synthetic' (dữ liệu mô phỏng 7 tháng)."),
    n_users: int = typer.Option(3500, help="Số người dùng mô phỏng khi source='synthetic'."),
    n_products: int = typer.Option(500, help="Số sản phẩm mô phỏng khi source='synthetic'."),
    force: bool = typer.Option(False, help="Ghi đè các file Bronze đã tồn tại."),
    data_root: Path | None = typer.Option(None, help="Ghi đè thư mục DATA_ROOT."),
) -> None:
    """Tải file nén .csv.gz từng tháng từ REES46 hoặc sinh bộ dữ liệu mô phỏng 7 tháng."""
    settings, cfg = load_settings(data_root=data_root)
    if source.lower() == "synthetic":
        generate_synthetic_lakehouse(settings, cfg, n_users=n_users, n_products=n_products, force=force)
        return

    selected_ids = _parse_months(months, [m.id for m in cfg.months])
    for spec in cfg.months:
        if spec.id in selected_ids:
            download_month(spec, settings, cfg, force=force)


@app.command("build-silver")
def build_silver_cmd(
    months: str = typer.Option("all", help="Danh sách tháng YYYY-MM cách nhau bởi dấu phẩy hoặc 'all'."),
    force: bool = typer.Option(False, help="Chạy lại các phân vùng Silver đã tồn tại."),
    data_root: Path | None = typer.Option(None, help="Ghi đè thư mục DATA_ROOT."),
) -> None:
    """Chạy ETL out-of-core DuckDB Bronze -> Silver Parquet và Cổng kiểm định dữ liệu (DQ)."""
    settings, cfg = load_settings(data_root=data_root)
    selected_ids = _parse_months(months, [m.id for m in cfg.months])
    build_all_silver(settings, cfg, month_ids=selected_ids, force=force)
    compile_dq_summary(settings, cfg)


@app.command("build-gold")
def build_gold_cmd(
    data_root: Path | None = typer.Option(None, help="Ghi đè thư mục DATA_ROOT."),
) -> None:
    """Tổng hợp các phân vùng Silver Parquet thành 8 bảng Gold Analytics Marts."""
    settings, cfg = load_settings(data_root=data_root)
    compile_dq_summary(settings, cfg)
    build_gold_marts(settings, cfg)


@app.command("train-segmentation")
def train_seg_cmd(
    data_root: Path | None = typer.Option(None, help="Ghi đè thư mục DATA_ROOT."),
) -> None:
    """Huấn luyện phân khúc khách hàng cấp người dùng (RFM + K-Means) và Ma trận chuyển dịch."""
    settings, cfg = load_settings(data_root=data_root)
    train_user_segmentation(settings, cfg)


@app.command("train-purchase")
def train_purchase_cmd(
    rebuild_features: bool = typer.Option(False, help="Tạo lại toàn bộ bảng đặc trưng theo cửa sổ thời gian."),
    data_root: Path | None = typer.Option(None, help="Ghi đè thư mục DATA_ROOT."),
) -> None:
    """Huấn luyện mô hình dự báo mua hàng 30 ngày tới chống rò rỉ (LightGBM + LogReg + SHAP + PSI)."""
    settings, cfg = load_settings(data_root=data_root)
    train_purchase_propensity(settings, cfg, rebuild_features=rebuild_features)


@app.command("train-recommender")
def train_rec_cmd(
    rebuild_features: bool = typer.Option(False, help="Tạo lại ma trận tương tác cho hệ thống gợi ý."),
    data_root: Path | None = typer.Option(None, help="Ghi đè thư mục DATA_ROOT."),
) -> None:
    """Huấn luyện và đánh giá hệ thống gợi ý lai (Item-Item BM25 + SVD + Cold-Start Router)."""
    settings, cfg = load_settings(data_root=data_root)
    train_and_evaluate_recommender(settings, cfg, rebuild_features=rebuild_features)


@app.command("train-cart-abandonment")
def train_cart_abandonment_cmd(
    rebuild_features: bool = typer.Option(False, help="Tạo lại toàn bộ bảng đặc trưng phiên."),
    data_root: Path | None = typer.Option(None, help="Ghi đè thư mục DATA_ROOT."),
) -> None:
    """Huấn luyện mô hình dự báo bỏ giỏ hàng trong phiên (tại thời điểm cart đầu tiên)."""
    settings, cfg = load_settings(data_root=data_root)
    train_cart_abandonment(settings, cfg, rebuild_features=rebuild_features)


@app.command("build-cross-sell")
def build_cross_sell_cmd(
    data_root: Path | None = typer.Option(None, help="Ghi đè thư mục DATA_ROOT."),
) -> None:
    """Phân tích combo mua kèm trong phiên (Cross-Sell Market Basket) cấp sản phẩm & ngành hàng."""
    settings, cfg = load_settings(data_root=data_root)
    build_cross_sell_marts(settings, cfg)


@app.command("run-streaming")
def run_streaming_cmd(
    data_root: Path | None = typer.Option(None, help="Ghi đè thư mục DATA_ROOT."),
) -> None:
    """Chạy Speed Layer Micro-Batch Streaming (5-min Window + Cảnh báo sập thanh toán / Flash-Sale / Bot)."""
    settings, cfg = load_settings(data_root=data_root)
    run_speed_layer_streaming(settings, cfg)


@app.command("train-forecasting")
def train_forecasting_cmd(
    rebuild_features: bool = typer.Option(False, help="Tổng hợp lại bảng daily_category_kpis từ Silver."),
    data_root: Path | None = typer.Option(None, help="Ghi đè thư mục DATA_ROOT."),
) -> None:
    """Huấn luyện mô hình dự báo chuỗi thời gian Nhu cầu & GMV đa ngành hàng (Quantile P10/P50/P90)."""
    settings, cfg = load_settings(data_root=data_root)
    train_demand_forecasting(settings, cfg, rebuild_features=rebuild_features)


@app.command("serve-api")
def serve_api_cmd(
    host: str = typer.Option("127.0.0.1", help="Địa chỉ host lắng nghe của FastAPI."),
    port: int = typer.Option(8000, help="Cổng lắng nghe của FastAPI."),
    data_root: Path | None = typer.Option(None, help="Ghi đè thư mục DATA_ROOT."),
) -> None:
    """Khởi chạy FastAPI Real-Time Decisioning & Lakehouse Serving Microservice (/docs)."""
    import uvicorn

    from ecom_lakehouse.api.serving import create_api_app

    api_app = create_api_app(data_root=data_root)
    console.print(f"[bold green]🚀 FastAPI Serving Microservice đang chạy tại http://{host}:{port}/docs[/bold green]")
    uvicorn.run(api_app, host=host, port=port)


@app.command("train-all")
def train_all_cmd(
    rebuild_features: bool = typer.Option(False, help="Tạo lại toàn bộ bảng đặc trưng trước khi huấn luyện."),
    data_root: Path | None = typer.Option(None, help="Ghi đè thư mục DATA_ROOT."),
) -> None:
    """Chạy tuần tự các đường ống huấn luyện ML cốt lõi."""
    settings, cfg = load_settings(data_root=data_root)
    train_user_segmentation(settings, cfg)
    train_purchase_propensity(settings, cfg, rebuild_features=rebuild_features)
    train_and_evaluate_recommender(settings, cfg, rebuild_features=rebuild_features)
    train_cart_abandonment(settings, cfg, rebuild_features=rebuild_features)


@app.command("export-colab-bundle")
def export_colab_cmd(
    data_root: Path | None = typer.Option(None, help="Ghi đè thư mục DATA_ROOT."),
) -> None:
    """Sinh bộ 5 notebook (4 PySpark Colab + 1 Local EDA) và đóng gói dữ liệu mẫu lên Colab."""
    from ecom_lakehouse.colab_sync import export_colab_bundle

    settings, cfg = load_settings(data_root=data_root)
    bundle_dir = export_colab_bundle(settings, cfg)
    console.print(f"[bold green]✓ Đã xuất gói Google Colab tại:[/bold green] {bundle_dir}")


@app.command()
def smoke(
    n_users: int = typer.Option(3500, help="Số người dùng mô phỏng qua 7 tháng."),
    n_products: int = typer.Option(500, help="Số sản phẩm trong danh mục mô phỏng."),
    data_root: Path | None = typer.Option(None, help="Ghi đè thư mục DATA_ROOT."),
) -> None:
    """Chạy trọn luồng kiểm thử 7 tháng mô phỏng (Bronze -> Silver -> Gold -> 3 Mô Hình ML)."""
    settings, cfg = load_settings(data_root=data_root)
    console.rule("[bold cyan]1/5 Sinh Bộ Dữ Liệu Bronze Mô Phỏng 7 Tháng[/bold cyan]")
    generate_synthetic_lakehouse(settings, cfg, n_users=n_users, n_products=n_products, force=True)

    console.rule("[bold cyan]2/5 Chạy ETL DuckDB Out-of-Core Bronze -> Silver & Kiểm Định DQ[/bold cyan]")
    build_all_silver(settings, cfg, force=True)
    compile_dq_summary(settings, cfg)

    console.rule("[bold cyan]3/5 Tổng Hợp 8 Bảng Gold Analytics Marts[/bold cyan]")
    build_gold_marts(settings, cfg)

    console.rule("[bold cyan]4/5 Huấn Luyện Bộ 3 Mô Hình ML Chống Rò Rỉ Dữ Liệu[/bold cyan]")
    train_user_segmentation(settings, cfg)
    train_purchase_propensity(settings, cfg, rebuild_features=True)
    train_and_evaluate_recommender(settings, cfg, rebuild_features=True)

    console.rule("[bold green]5/5 Hoàn Tất Trọn Luồng Smoke Pipeline![/bold green]")
    console.print(f"Dữ liệu và mô hình đã được lưu tại: [bold]{settings.data_root}[/bold]")


if __name__ == "__main__":
    app()
