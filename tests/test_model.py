import json

import joblib
import pandas as pd
import pytest

from careerpath_ai import config as C
from careerpath_ai.data_validation import DataValidationError
from careerpath_ai.explainability import explain_prediction, global_importance
from careerpath_ai.predict import ModelNotFoundError, load_model, predict_record


def test_training_outputs(trained):
    root = trained["root"]
    for f in ("models/careerpath_model.joblib", "models/model_metadata.json",
              "artifacts/metrics.json", "artifacts/confusion_matrix.png", "artifacts/cv_results.csv",
              "artifacts/classification_report.txt", "artifacts/feature_importance.csv"):
        assert (root / f).exists(), f
    meta = json.loads((root / "models/model_metadata.json").read_text())
    assert meta["version"] == C.MODEL_VERSION and meta["framework"]["name"] == "scikit-learn"
    assert "SYNTHETIC" in meta["training"]["data_source"]
    assert len(meta["metrics"]["cv_selection_table"]) == 4


def test_selection_uses_macro_f1(trained):
    table = trained["meta"]["metrics"]["cv_selection_table"]
    best = max(table, key=lambda r: r["cv_f1_macro_mean"])["model"]
    assert trained["meta"]["selected_model"] == best


def test_better_than_chance(trained):
    assert trained["meta"]["metrics"]["test_set_selected_model"]["f1_macro"] > 0.5


def test_inference(trained, valid_record):
    model = load_model(trained["model_path"])
    out = predict_record(valid_record, model)
    assert out["predicted_stage"] in C.CLASSES
    assert sum(out["class_probabilities"].values()) == pytest.approx(1.0, abs=1e-3)
    assert out["disclaimer"] and any("calibrated" in n for n in out["notes"])


def test_monotonic_sanity(trained, valid_record):
    model = load_model(trained["model_path"])
    low = predict_record({**valid_record, **{s: 1.0 for s in C.SKILLS}}, model)
    high = predict_record({**valid_record, **{s: 9.5 for s in C.SKILLS}}, model)
    assert low["class_probabilities"]["foundation"] > high["class_probabilities"]["foundation"]
    assert high["class_probabilities"]["advanced"] > low["class_probabilities"]["advanced"]


def test_invalid_inference_input(trained, valid_record):
    with pytest.raises(DataValidationError):
        predict_record({**valid_record, "python": 99}, load_model(trained["model_path"]))


def test_missing_model_file(tmp_path):
    with pytest.raises(ModelNotFoundError):
        load_model(str(tmp_path / "nope.joblib"))


def test_reproducible_training(tmp_path, small_df):
    from careerpath_ai.train import train
    small_df.to_csv(tmp_path / "d.csv", index=False)
    a = train(tmp_path / "d.csv", tmp_path / "m1", tmp_path / "a1", seed=3, cv_folds=3)
    b = train(tmp_path / "d.csv", tmp_path / "m2", tmp_path / "a2", seed=3, cv_folds=3)
    assert a["metrics"]["test_set_selected_model"] == b["metrics"]["test_set_selected_model"]


def test_explainability(trained, small_df, valid_record):
    model = load_model(trained["model_path"])
    out = explain_prediction(model, valid_record, small_df[C.INPUT_FEATURES], top_k=3)
    assert len(out["top_contributions"]) == 3 and out["caveat"]
    imp = global_importance(model, small_df[C.INPUT_FEATURES].head(200), small_df[C.TARGET].head(200),
                            n_repeats=2)
    assert set(imp["feature"]) == set(C.INPUT_FEATURES)


def test_committed_artifact_loads_if_present(valid_record):
    if not C.MODEL_PATH.exists():
        pytest.skip("No committed model; run careerpath-train")
    assert predict_record(valid_record, joblib.load(C.MODEL_PATH))["predicted_stage"] in C.CLASSES
