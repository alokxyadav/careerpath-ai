"""Central configuration: paths, schema, constants."""
from __future__ import annotations

import os
from pathlib import Path

MODEL_VERSION = "0.1.0"
RANDOM_SEED = 42

PROJECT_ROOT = Path(os.environ.get("CAREERPATH_ROOT", Path(__file__).resolve().parents[2]))
DATA_DIR = PROJECT_ROOT / "data" / "synthetic"
DATA_PATH = DATA_DIR / "synthetic_student_skills.csv"
MODELS_DIR = PROJECT_ROOT / "models"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_PATH = MODELS_DIR / "careerpath_model.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

# Self-assessed skill levels on a 0-10 scale.
SKILLS = [
    "python", "java", "cpp", "dsa", "dbms", "operating_systems",
    "computer_networks", "machine_learning", "deep_learning",
    "communication", "problem_solving", "project_development",
]
SKILL_LABELS = {
    "python": "Python", "java": "Java", "cpp": "C++", "dsa": "DSA",
    "dbms": "DBMS", "operating_systems": "Operating Systems",
    "computer_networks": "Computer Networks", "machine_learning": "Machine Learning",
    "deep_learning": "Deep Learning", "communication": "Communication",
    "problem_solving": "Problem Solving", "project_development": "Project Development",
}
SKILL_MIN, SKILL_MAX = 0.0, 10.0

# Other numeric inputs: name -> (min, max)
NUMERIC_EXTRAS = {
    "weekly_study_hours": (0.0, 80.0),
    "projects_completed": (0, 50),
    "practice_problems_solved": (0, 5000),
}
CATEGORICAL = {"learning_mode": ["self_paced", "instructor_led", "project_based"]}

INPUT_FEATURES = SKILLS + list(NUMERIC_EXTRAS) + list(CATEGORICAL)
TARGET = "learning_stage"
CLASSES = ["foundation", "developing", "advanced"]  # ordered

STAGE_DESCRIPTIONS = {
    "foundation": "Early stage: focus on core fundamentals and building regular practice habits.",
    "developing": "Intermediate stage: fundamentals are forming; focus on depth, projects and gaps.",
    "advanced": "Advanced stage: strong self-assessed profile; focus on specialisation and breadth.",
}

DISCLAIMER = (
    "Educational decision-support only. This is not an employment, placement, hiring or salary "
    "predictor. Inputs are self-assessed and unverified; the model was trained on SYNTHETIC data."
)
