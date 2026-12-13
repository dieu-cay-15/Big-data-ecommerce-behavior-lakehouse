from __future__ import annotations

from pathlib import Path

import pytest

from ecom_lakehouse.analytics.gold_marts import build_gold_marts
from ecom_lakehouse.config import PipelineConfig, RuntimeSettings, load_settings
from ecom_lakehouse.ingestion.bronze_to_silver import build_all_silver
from ecom_lakehouse.ingestion.download import generate_synthetic_lakehouse
from ecom_lakehouse.quality.validator import compile_dq_summary


@pytest.fixture(scope="session")
def lakehouse_env(tmp_path_factory: pytest.TempPathFactory) -> tuple[RuntimeSettings, PipelineConfig]:
    """Build a deterministic 7-month synthetic Lakehouse once per test session."""
    root: Path = tmp_path_factory.mktemp("ecom_lakehouse_test")
    settings, cfg = load_settings(data_root=root)
    generate_synthetic_lakehouse(settings, cfg, n_users=500, n_products=120, seed=123, force=True)
    build_all_silver(settings, cfg, force=True)
    compile_dq_summary(settings, cfg)
    build_gold_marts(settings, cfg)
    return settings, cfg
