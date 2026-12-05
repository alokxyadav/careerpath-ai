"""Feature engineering and the sklearn preprocessing pipeline.

All transformations are fit inside the sklearn Pipeline on training folds only,
so no information from validation/test rows leaks into scaling or encoding.
"""
from __future__ import annotations

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C

GROUPS = {
    "programming_avg": ["python", "java", "cpp"],
    "cs_core_avg": ["dsa", "dbms", "operating_systems", "computer_networks"],
    "applied_ai_avg": ["machine_learning", "deep_learning"],
    "professional_avg": ["communication", "problem_solving", "project_development"],
}
ENGINEERED = ["overall_skill_mean", "skill_spread"] + list(GROUPS)
NUMERIC_COLS = C.SKILLS + list(C.NUMERIC_EXTRAS) + ENGINEERED
CATEGORICAL_COLS = list(C.CATEGORICAL)


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless row-wise aggregates of skill scores (no fitting, so no leakage)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        X["overall_skill_mean"] = X[C.SKILLS].mean(axis=1)
        X["skill_spread"] = X[C.SKILLS].std(axis=1)
        for name, cols in GROUPS.items():
            X[name] = X[cols].mean(axis=1)
        return X


def build_preprocessor() -> Pipeline:
    column_tf = ColumnTransformer(
        [
            ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                              ("scale", StandardScaler())]), NUMERIC_COLS),
            ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                              ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL_COLS),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline([("features", FeatureEngineer()), ("columns", column_tf)])


def build_pipeline(estimator) -> Pipeline:
    return Pipeline([("preprocess", build_preprocessor()), ("model", estimator)])


def split_data(df: pd.DataFrame, test_size: float = 0.2, seed: int = C.RANDOM_SEED):
    """Stratified train/test split. Test rows are never used for fitting or model selection."""
    X, y = df[C.INPUT_FEATURES], df[C.TARGET]
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)
