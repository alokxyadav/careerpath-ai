"""Standalone inference for the CareerPath AI model (SYNTHETIC-data prototype).

Usage:  python inference.py            # runs a demo record
        python inference.py '{"python": 6, ...}'
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # vendored careerpath_ai package (needed to unpickle the pipeline)

import joblib  # noqa: E402
from careerpath_ai.predict import predict_record  # noqa: E402

model = joblib.load(HERE / "careerpath_model.joblib")
DEMO = {"python": 6, "java": 5, "cpp": 4, "dsa": 5, "dbms": 5, "operating_systems": 4,
        "computer_networks": 4, "machine_learning": 4, "deep_learning": 2, "communication": 6,
        "problem_solving": 5, "project_development": 5, "weekly_study_hours": 12,
        "projects_completed": 2, "practice_problems_solved": 120, "learning_mode": "self_paced"}

if __name__ == "__main__":
    record = json.loads(sys.argv[1]) if len(sys.argv) > 1 else DEMO
    print(json.dumps(predict_record(record, model), indent=2))
