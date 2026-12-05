"""Schema, range, missing-value, duplicate and label validation."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import pandas as pd

from . import config as C


class DataValidationError(ValueError):
    """Raised when data or an input record violates the schema."""


@dataclass
class ValidationReport:
    n_rows: int
    n_duplicates: int = 0
    missing_by_column: dict = field(default_factory=dict)
    class_counts: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def _ranges() -> dict:
    r = {s: (C.SKILL_MIN, C.SKILL_MAX) for s in C.SKILLS}
    r.update(C.NUMERIC_EXTRAS)
    return r


def validate_training_frame(df: pd.DataFrame, require_target: bool = True) -> ValidationReport:
    """Validate a training/evaluation frame. Raises DataValidationError on hard failures."""
    required = C.INPUT_FEATURES + ([C.TARGET] if require_target else [])
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise DataValidationError(f"Missing required columns: {missing_cols}")
    if len(df) == 0:
        raise DataValidationError("Dataset is empty.")

    report = ValidationReport(n_rows=len(df))
    report.n_duplicates = int(df.duplicated().sum())
    if report.n_duplicates:
        report.warnings.append(f"{report.n_duplicates} duplicate rows found.")
    report.missing_by_column = {c: int(v) for c, v in df[required].isna().sum().items() if v}

    for col, (lo, hi) in _ranges().items():
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise DataValidationError(f"Column '{col}' must be numeric.")
        bad = df[col].dropna()
        bad = bad[(bad < lo) | (bad > hi)]
        if len(bad):
            raise DataValidationError(f"Column '{col}' has {len(bad)} values outside [{lo}, {hi}].")
    allowed = set(C.CATEGORICAL["learning_mode"])
    unknown = set(df["learning_mode"].dropna().unique()) - allowed
    if unknown:
        raise DataValidationError(f"Unknown learning_mode values: {sorted(unknown)}")

    if require_target:
        if df[C.TARGET].isna().any():
            raise DataValidationError("Target column contains missing values.")
        bad_labels = set(df[C.TARGET].unique()) - set(C.CLASSES)
        if bad_labels:
            raise DataValidationError(f"Unknown target labels: {sorted(bad_labels)}")
        report.class_counts = df[C.TARGET].value_counts().to_dict()
        if min(report.class_counts.values()) < 0.05 * len(df):
            report.warnings.append("A class has fewer than 5% of the rows (imbalance).")
    return report


def clean_training_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicates and rows with a missing target. Feature NaNs are imputed in the pipeline."""
    out = df.drop_duplicates()
    if C.TARGET in out.columns:
        out = out.dropna(subset=[C.TARGET])
    return out.reset_index(drop=True)


def validate_input_record(record: Mapping[str, Any]) -> dict:
    """Validate one inference record; fills optional extras with neutral defaults.

    Skills are required. Optional fields fall back to defaults. Raises DataValidationError.
    """
    if not isinstance(record, Mapping):
        raise DataValidationError("Input must be a mapping of feature names to values.")
    unknown = set(record) - set(C.INPUT_FEATURES)
    if unknown:
        raise DataValidationError(f"Unknown fields: {sorted(unknown)}")
    missing = [s for s in C.SKILLS if s not in record]
    if missing:
        raise DataValidationError(f"Missing skill levels: {missing}")
    defaults = {"weekly_study_hours": 10.0, "projects_completed": 1,
                "practice_problems_solved": 50, "learning_mode": "self_paced"}
    out = {**defaults, **record}
    for col, (lo, hi) in _ranges().items():
        v = out[col]
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise DataValidationError(f"'{col}' must be a number.")
        if v != v or not (lo <= v <= hi):
            raise DataValidationError(f"'{col}' must be within [{lo}, {hi}].")
    if out["learning_mode"] not in C.CATEGORICAL["learning_mode"]:
        raise DataValidationError(f"'learning_mode' must be one of {C.CATEGORICAL['learning_mode']}.")
    return out
