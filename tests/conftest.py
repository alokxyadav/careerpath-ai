import pytest

from careerpath_ai import config as C
from careerpath_ai.data_generation import generate
from careerpath_ai.train import train


@pytest.fixture(scope="session")
def small_df():
    return generate(n=600, seed=7)


@pytest.fixture(scope="session")
def trained(tmp_path_factory, small_df):
    root = tmp_path_factory.mktemp("run")
    data = root / "data.csv"
    small_df.to_csv(data, index=False)
    meta = train(data, root / "models", root / "artifacts", seed=7, cv_folds=3)
    return {"root": root, "meta": meta, "model_path": str(root / "models" / "careerpath_model.joblib")}


@pytest.fixture()
def valid_record():
    r = {s: 5.0 for s in C.SKILLS}
    r.update(weekly_study_hours=12, projects_completed=2, practice_problems_solved=100,
             learning_mode="self_paced")
    return r
