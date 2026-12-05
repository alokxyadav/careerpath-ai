import numpy as np
import pytest

from careerpath_ai import config as C
from careerpath_ai.data_validation import (DataValidationError, clean_training_frame,
                                           validate_input_record, validate_training_frame)


def test_valid_frame_passes(small_df):
    rep = validate_training_frame(small_df)
    assert rep.n_rows == len(small_df)
    assert set(rep.class_counts) == set(C.CLASSES)


def test_missing_column_fails(small_df):
    with pytest.raises(DataValidationError, match="Missing required columns"):
        validate_training_frame(small_df.drop(columns=["python"]))


def test_out_of_range_fails(small_df):
    bad = small_df.copy(); bad.loc[0, "python"] = 11
    with pytest.raises(DataValidationError, match="outside"):
        validate_training_frame(bad)


def test_unknown_label_fails(small_df):
    bad = small_df.copy(); bad.loc[0, C.TARGET] = "genius"
    with pytest.raises(DataValidationError, match="Unknown target"):
        validate_training_frame(bad)


def test_empty_fails(small_df):
    with pytest.raises(DataValidationError, match="empty"):
        validate_training_frame(small_df.iloc[0:0])


def test_duplicates_reported_and_removed(small_df):
    dup = small_df.iloc[:5].copy()
    df = small_df.__class__(np.concatenate([small_df.values, dup.values]), columns=small_df.columns)
    for c in list(C.SKILLS) + ["weekly_study_hours", "projects_completed", "practice_problems_solved"]:
        df[c] = df[c].astype(float)
    assert validate_training_frame(df).n_duplicates >= 5
    assert len(clean_training_frame(df)) <= len(df) - 5


def test_missing_values_reported(small_df):
    df = small_df.copy(); df.loc[0, "dsa"] = np.nan
    assert validate_training_frame(df).missing_by_column == {"dsa": 1}


def test_input_record_defaults(valid_record):
    for k in ("weekly_study_hours", "projects_completed", "practice_problems_solved", "learning_mode"):
        valid_record.pop(k)
    out = validate_input_record(valid_record)
    assert out["learning_mode"] == "self_paced"


@pytest.mark.parametrize("mutation", [
    {"python": -1}, {"python": 10.5}, {"python": "high"}, {"python": True},
    {"python": float("nan")}, {"learning_mode": "osmosis"}, {"surprise": 1},
])
def test_invalid_input_records(valid_record, mutation):
    with pytest.raises(DataValidationError):
        validate_input_record({**valid_record, **mutation})


def test_missing_skill_rejected(valid_record):
    valid_record.pop("java")
    with pytest.raises(DataValidationError, match="Missing skill"):
        validate_input_record(valid_record)
