from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console

from ecom_lakehouse.analytics.gold_marts import build_gold_marts
from ecom_lakehouse.config import load_settings
from ecom_lakehouse.ingestion.bronze_to_silver import build_all_silver
from ecom_lakehouse.ingestion.download import download_month, generate_synthetic_lakehouse
from ecom_lakehouse.models.purchase_pred import train_purchase_propensity
from ecom_lakehouse.models.recommender import train_and_evaluate_recommender
from ecom_lakehouse.models.segmentation import train_user_segmentation
from ecom_lakehouse.quality.validator import compile_dq_summary

app = typer.Typer(
    name="ecom",
    help="Multi-Category E-Commerce Behavior Lakehouse & Leakage-Free ML CLI",
    no_args_is_help=True,
)
console = Console()


def _parse_months(months_arg: str, available_ids: list[str]) -> list[str]:
    if months_arg.strip().lower() == "all":
        return available_ids
    requested = [m.strip() for m in months_arg.split(",") if m.strip()]
    invalid = [m for m in requested if m not in available_ids]
    if invalid:
        raise typer.BadParameter(f"Unknown months: {invalid}. Valid options: {available_ids}")
    return requested


@app.command()
def download(
    months: str = typer.Option("2019-10", help="Comma-separated YYYY-MM list or 'all'."),
    source: str = typer.Option("rees46", help="'rees46' (live 16.46 GB mirror) or 'synthetic' (fast 7-month dev data)."),
    n_users: int = typer.Option(3500, help="Number of users when source='synthetic'."),
    n_products: int = typer.Option(500, help="Number of products when source='synthetic'."),
    force: bool = typer.Option(False, help="Overwrite existing bronze files."),
    data_root: Path | None = typer.Option(None, help="Override DATA_ROOT directory."),
) -> None:
    """Download compressed monthly .csv.gz files or generate synthetic 7-month Bronze data."""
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
    months: str = typer.Option("all", help="Comma-separated YYYY-MM list or 'all'."),
    force: bool = typer.Option(False, help="Rebuild existing Silver partitions."),
    data_root: Path | None = typer.Option(None, help="Override DATA_ROOT directory."),
) -> None:
    """Run out-of-core DuckDB Bronze -> Silver Parquet ETL + Data Quality Gate."""
    settings, cfg = load_settings(data_root=data_root)
    selected_ids = _parse_months(months, [m.id for m in cfg.months])
    build_all_silver(settings, cfg, month_ids=selected_ids, force=force)
    compile_dq_summary(settings, cfg)


@app.command("build-gold")
def build_gold_cmd(
    data_root: Path | None = typer.Option(None, help="Override DATA_ROOT directory."),
) -> None:
    """Aggregate Silver Parquet partitions into Gold Analytics Marts."""
    settings, cfg = load_settings(data_root=data_root)
    compile_dq_summary(settings, cfg)
    build_gold_marts(settings, cfg)


@app.command("train-segmentation")
def train_seg_cmd(
    data_root: Path | None = typer.Option(None, help="Override DATA_ROOT directory."),
) -> None:
    """Train user-level RFM + Behavioral K-Means and compute Segment Migration Matrix."""
    settings, cfg = load_settings(data_root=data_root)
    train_user_segmentation(settings, cfg)


@app.command("train-purchase")
def train_purchase_cmd(
    rebuild_features: bool = typer.Option(False, help="Force rebuild temporal purchase datasets."),
    data_root: Path | None = typer.Option(None, help="Override DATA_ROOT directory."),
) -> None:
    """Train leakage-free Next-30-Day Purchase Propensity (LightGBM + LogReg + SHAP + PSI)."""
    settings, cfg = load_settings(data_root=data_root)
    train_purchase_propensity(settings, cfg, rebuild_features=rebuild_features)


@app.command("train-recommender")
def train_rec_cmd(
    rebuild_features: bool = typer.Option(False, help="Force rebuild recommender interaction tables."),
    data_root: Path | None = typer.Option(None, help="Override DATA_ROOT directory."),
) -> None:
    """Train & evaluate Hybrid Recommender (Item-Item BM25 + SVD + Cold-Start Router)."""
    settings, cfg = load_settings(data_root=data_root)
    train_and_evaluate_recommender(settings, cfg, rebuild_features=rebuild_features)


@app.command("train-all")
def train_all_cmd(
    rebuild_features: bool = typer.Option(False, help="Force rebuild all feature tables."),
    data_root: Path | None = typer.Option(None, help="Override DATA_ROOT directory."),
) -> None:
    """Run all 3 core ML pipelines sequentially."""
    settings, cfg = load_settings(data_root=data_root)
    train_user_segmentation(settings, cfg)
    train_purchase_propensity(settings, cfg, rebuild_features=rebuild_features)
    train_and_evaluate_recommender(settings, cfg, rebuild_features=rebuild_features)


@app.command("export-colab-bundle")
def export_colab_cmd(
    data_root: Path | None = typer.Option(None, help="Override DATA_ROOT directory."),
) -> None:
    """Generate all 4 PySpark Colab notebooks and package sample data bundle for Google Colab."""
    from ecom_lakehouse.colab_sync import export_colab_bundle

    settings, cfg = load_settings(data_root=data_root)
    bundle_dir = export_colab_bundle(settings, cfg)
    console.print(f"[bold green]✓ Colab bundle exported to:[/bold green] {bundle_dir}")


@app.command()
def smoke(
    n_users: int = typer.Option(3500, help="Synthetic users across 7 months."),
    n_products: int = typer.Option(500, help="Synthetic catalog products."),
    data_root: Path | None = typer.Option(None, help="Override DATA_ROOT directory."),
) -> None:
    """Run a complete 7-month synthetic end-to-end pipeline smoke test (Bronze -> Silver -> Gold -> 3 Models)."""
    settings, cfg = load_settings(data_root=data_root)
    console.rule("[bold cyan]1/5 Generating 7-Month Synthetic Bronze Dataset[/bold cyan]")
    generate_synthetic_lakehouse(settings, cfg, n_users=n_users, n_products=n_products, force=True)

    console.rule("[bold cyan]2/5 Running DuckDB Out-of-Core Bronze -> Silver ETL + DQ Gate[/bold cyan]")
    build_all_silver(settings, cfg, force=True)
    compile_dq_summary(settings, cfg)

    console.rule("[bold cyan]3/5 Building Gold Analytics Marts[/bold cyan]")
    build_gold_marts(settings, cfg)

    console.rule("[bold cyan]4/5 Training 3 Leakage-Free Core ML Systems[/bold cyan]")
    train_user_segmentation(settings, cfg)
    train_purchase_propensity(settings, cfg, rebuild_features=True)
    train_and_evaluate_recommender(settings, cfg, rebuild_features=True)

    console.rule("[bold green]5/5 Smoke Pipeline Completed Successfully![/bold green]")
    console.print(f"Data & artifacts saved under: [bold]{settings.data_root}[/bold]")


if __name__ == "__main__":
    app()
