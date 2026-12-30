from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class MonthSpec(BaseModel):
    id: str
    file_stem: str
    approx_gz_gb: float = 0.0

    def mirror_url(self, base_url: str) -> str:
        return f"{base_url.rstrip('/')}/{self.file_stem}.csv.gz"


class TemporalWindowSpec(BaseModel):
    name: str
    feature_start: str
    cutoff_ts: str
    label_end: str


class BotRulesConfig(BaseModel):
    max_events_per_minute: int = 60
    max_daily_events_zero_purchase: int = 500
    max_hourly_views_zero_cart: int = 300


class PipelineConfig(BaseModel):
    project: dict[str, Any]
    dataset: dict[str, Any]
    duckdb: dict[str, Any]
    quality: dict[str, Any]
    temporal_splits: dict[str, Any]
    models: dict[str, Any]

    @property
    def months(self) -> list[MonthSpec]:
        return [MonthSpec(**m) for m in self.dataset["months"]]

    @property
    def mirror_base_url(self) -> str:
        return str(self.dataset["mirror_base_url"])

    @property
    def bot_rules(self) -> BotRulesConfig:
        return BotRulesConfig(**self.quality["bot_rules"])

    @property
    def valid_event_types(self) -> list[str]:
        return list(self.quality["valid_event_types"])

    @property
    def train_windows(self) -> list[TemporalWindowSpec]:
        return [TemporalWindowSpec(**w) for w in self.temporal_splits["train_windows"]]

    @property
    def val_window(self) -> TemporalWindowSpec:
        return TemporalWindowSpec(**self.temporal_splits["val_window"])

    @property
    def test_window(self) -> TemporalWindowSpec:
        return TemporalWindowSpec(**self.temporal_splits["test_window"])


def _default_data_root() -> Path:
    project_root = Path(__file__).resolve().parents[2]
    win_root = Path("D:/ecommerce_lakehouse_data")
    snapshot_root = project_root / "deploy_snapshot"
    if (win_root / "gold" / "daily_kpis.parquet").exists():
        return win_root
    if (snapshot_root / "gold" / "daily_kpis.parquet").exists():
        return snapshot_root
    if win_root.exists():
        return win_root
    return snapshot_root if snapshot_root.exists() else (project_root / "data")


class RuntimeSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    data_root: Path = Field(default_factory=_default_data_root, alias="DATA_ROOT")
    duckdb_memory_limit: str | None = Field(default=None, alias="DUCKDB_MEMORY_LIMIT")
    duckdb_threads: int | None = Field(default=None, alias="DUCKDB_THREADS")
    config_path: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parents[2] / "configs" / "pipeline.yaml"
    )

    @property
    def project_root(self) -> Path:
        return Path(__file__).resolve().parents[2]

    @property
    def bronze_dir(self) -> Path:
        return self.data_root / "bronze"

    @property
    def silver_dir(self) -> Path:
        return self.data_root / "silver"

    @property
    def gold_dir(self) -> Path:
        return self.data_root / "gold"

    @property
    def features_dir(self) -> Path:
        return self.data_root / "features"

    @property
    def artifacts_dir(self) -> Path:
        return self.data_root / "artifacts"

    @property
    def duckdb_tmp_dir(self) -> Path:
        return self.data_root / "duckdb_tmp"

    def ensure_dirs(self) -> None:
        for d in (
            self.bronze_dir,
            self.silver_dir,
            self.gold_dir,
            self.gold_dir / "dq_reports",
            self.features_dir,
            self.artifacts_dir,
            self.artifacts_dir / "metrics",
            self.artifacts_dir / "models",
            self.duckdb_tmp_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)


def load_pipeline_config(config_path: Path | None = None) -> PipelineConfig:
    path = config_path or RuntimeSettings().config_path
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return PipelineConfig(**raw)


def load_settings(data_root: Path | None = None, config_path: Path | None = None) -> tuple[RuntimeSettings, PipelineConfig]:
    kwargs: dict[str, Any] = {}
    if data_root is not None:
        kwargs["DATA_ROOT"] = Path(data_root)
    if config_path is not None:
        kwargs["config_path"] = Path(config_path)
    settings = RuntimeSettings(**kwargs)
    snapshot_root = settings.project_root / "deploy_snapshot"
    if (
        data_root is None
        and not (settings.data_root / "gold" / "daily_kpis.parquet").exists()
        and (snapshot_root / "gold" / "daily_kpis.parquet").exists()
    ):
        settings.data_root = snapshot_root
    cfg = load_pipeline_config(settings.config_path)
    if settings.data_root.resolve() != snapshot_root.resolve():
        settings.ensure_dirs()
    return settings, cfg


def create_duckdb_connection(
    settings: RuntimeSettings,
    cfg: PipelineConfig,
    database: str = ":memory:",
) -> duckdb.DuckDBPyConnection:
    """Create a memory-bounded out-of-core DuckDB connection safe for 8 GB RAM hosts."""
    settings.ensure_dirs()
    con = duckdb.connect(database=database)
    mem_limit = settings.duckdb_memory_limit or str(cfg.duckdb.get("memory_limit", "4GB"))
    threads = settings.duckdb_threads or int(cfg.duckdb.get("threads", 4))
    preserve_order = bool(cfg.duckdb.get("preserve_insertion_order", False))
    tmp_dir = settings.duckdb_tmp_dir.as_posix()

    con.execute(f"SET memory_limit = '{mem_limit}';")
    con.execute(f"SET threads = {threads};")
    con.execute(f"SET temp_directory = '{tmp_dir}';")
    con.execute(f"SET preserve_insertion_order = {'true' if preserve_order else 'false'};")
    return con
