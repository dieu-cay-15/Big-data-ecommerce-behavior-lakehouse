from __future__ import annotations

import polars as pl

from ecom_lakehouse.analytics.cross_sell import build_cross_sell_marts
from ecom_lakehouse.config import load_settings
from ecom_lakehouse.ingestion.bronze_to_silver import build_all_silver
from ecom_lakehouse.ingestion.download import generate_synthetic_lakehouse


def test_cross_sell_product_and_category_pairs(tmp_path) -> None:
    settings, cfg = load_settings(data_root=tmp_path)
    generate_synthetic_lakehouse(settings, cfg, n_users=500, n_products=60, force=True)
    build_all_silver(settings, cfg, force=True)

    prod_df, cat_df = build_cross_sell_marts(
        settings,
        cfg,
        min_product_co_purchases=1,
        min_category_co_purchases=1,
        top_product_pairs=100,
        top_category_pairs=50,
    )
    assert (settings.gold_dir / "cross_sell_product_pairs.parquet").exists()
    assert (settings.gold_dir / "cross_sell_category_pairs.parquet").exists()
    assert isinstance(prod_df, pl.DataFrame)
    assert isinstance(cat_df, pl.DataFrame)
    if prod_df.height > 0:
        assert "lift" in prod_df.columns
        assert (prod_df["product_a"] != prod_df["product_b"]).all()
    if cat_df.height > 0:
        assert (cat_df["category_a"] < cat_df["category_b"]).all()
