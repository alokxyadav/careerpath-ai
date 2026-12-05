"""Inference: load the packaged pipeline and predict with uncertainty notes."""
from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import config as C
from .data_validation import validate_input_record

LOW_CONFIDENCE_THRESHOLD = 0.60


class ModelNotFoundError(FileNotFoundError):
    pass


@lru_cache(maxsize=4)
def load_model(path: str = str(C.MODEL_PATH)):
    if not Path(path).exists():
        raise ModelNotFoundError(f"Model file not found: {path}. Run `careerpath-train` first.")
    return joblib.load(path)


def load_metadata(path=C.METADATA_PATH) -> dict:
    if not Path(path).exists():
        raise ModelNotFoundError(f"Metadata file not found: {path}")
    return json.loads(Path(path).read_text())


def predict_record(record: dict, model=None) -> dict:
    """Predict the learning stage for one (already-validated or raw) record."""
    rec = validate_input_record(record)
    model = model or load_model()
    X = pd.DataFrame([rec])[C.INPUT_FEATURES]
    proba = model.predict_proba(X)[0]
    classes = list(model.classes_)
    order = np.argsort(proba)[::-1]
    top, second = classes[order[0]], classes[order[1]]
    margin = float(proba[order[0]] - proba[order[1]])
    low = bool(proba[order[0]] < LOW_CONFIDENCE_THRESHOLD)
    notes = ["Probabilities are the model's internal scores on synthetic training data; they are "
             "not calibrated real-world likelihoods.", "Inputs are self-assessed and unverified."]
    if low:
        notes.append(f"Low confidence: '{top}' and '{second}' are close (margin {margin:.2f}); "
                     "treat this as borderline.")
    return {
        "predicted_stage": top,
        "stage_description": C.STAGE_DESCRIPTIONS[top],
        "class_probabilities": {c: round(float(p), 4) for c, p in zip(classes, proba)},
        "low_confidence": low,
        "margin_to_runner_up": round(margin, 4),
        "notes": notes,
        "disclaimer": C.DISCLAIMER,
    }


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Predict a learning stage from a JSON record.")
    p.add_argument("--input", required=True, help="Path to a JSON file, or an inline JSON string.")
    p.add_argument("--model", default=str(C.MODEL_PATH))
    a = p.parse_args(argv)
    raw = Path(a.input).read_text() if Path(a.input).exists() else a.input
    print(json.dumps(predict_record(json.loads(raw), load_model(a.model)), indent=2))


if __name__ == "__main__":
    main()
