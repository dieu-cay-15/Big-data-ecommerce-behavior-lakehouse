from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from ecom_lakehouse.config import TemporalWindowSpec


@dataclass(frozen=True)
class TemporalWindow:
    """Immutable strict point-in-time feature/label boundary contract."""

    name: str
    feature_start: datetime
    cutoff_ts: datetime
    label_end: datetime

    def __post_init__(self) -> None:
        if not (self.feature_start < self.cutoff_ts < self.label_end):
            raise ValueError(
                f"Invalid TemporalWindow '{self.name}': requires "
                f"feature_start ({self.feature_start}) < cutoff_ts ({self.cutoff_ts}) < label_end ({self.label_end})"
            )

    @classmethod
    def from_spec(cls, spec: TemporalWindowSpec) -> TemporalWindow:
        fmt = "%Y-%m-%d %H:%M:%S"
        return cls(
            name=spec.name,
            feature_start=datetime.strptime(spec.feature_start, fmt),
            cutoff_ts=datetime.strptime(spec.cutoff_ts, fmt),
            label_end=datetime.strptime(spec.label_end, fmt),
        )

    @property
    def feature_start_sql(self) -> str:
        return self.feature_start.strftime("%Y-%m-%d %H:%M:%S")

    @property
    def cutoff_sql(self) -> str:
        return self.cutoff_ts.strftime("%Y-%m-%d %H:%M:%S")

    @property
    def label_end_sql(self) -> str:
        return self.label_end.strftime("%Y-%m-%d %H:%M:%S")
