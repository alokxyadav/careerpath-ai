import numpy as np
import pandas as pd

from careerpath_ai import config as C
from careerpath_ai.preprocessing import (ENGINEERED, FeatureEngineer, build_preprocessor,
                                         split_data)


def test_feature_engineering(small_df):
    out = FeatureEngineer().transform(small_df[C.INPUT_FEATURES])
    assert set(ENGINEERED) <= set(out.columns)
    assert np.allclose(out["programming_avg"], small_df[["python", "java", "cpp"]].mean(axis=1))


def test_split_is_stratified_and_disjoint(small_df):
    Xtr, Xte, ytr, yte = split_data(small_df, seed=1)
    assert set(Xtr.index).isdisjoint(Xte.index)
    assert abs(len(Xte) / len(small_df) - 0.2) < 0.01
    for c in C.CLASSES:
        assert abs((ytr == c).mean() - (yte == c).mean()) < 0.03


def test_scaler_fit_on_train_only(small_df):
    Xtr, Xte, ytr, _ = split_data(small_df, seed=1)
    pre = build_preprocessor().fit(Xtr)
    scaler = pre.named_steps["columns"].named_transformers_["num"].named_steps["scale"]
    assert np.isclose(scaler.mean_[0], Xtr["python"].mean())          # train statistics
    assert not np.isclose(scaler.mean_[0], small_df["python"].mean())  # not full-data statistics


def test_handles_missing_and_unseen_category(small_df):
    Xtr, Xte, ytr, _ = split_data(small_df, seed=1)
    pre = build_preprocessor().fit(Xtr)
    X = Xte.head(5).copy(); X.loc[X.index[0], "dsa"] = np.nan; X["learning_mode"] = "unseen"
    Z = pre.transform(X)
    assert not np.isnan(np.asarray(Z)).any()
