import pytest
from fastapi.testclient import TestClient

from careerpath_ai import config as C
from careerpath_ai.api import create_app


@pytest.fixture()
def client(trained):
    return TestClient(create_app(trained["model_path"]))


@pytest.fixture()
def no_model_client(tmp_path):
    return TestClient(create_app(str(tmp_path / "missing.joblib")))


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["model_available"] is True


def test_model_info(client):
    r = client.get("/model-info")
    assert r.status_code == 200
    body = r.json()
    assert body["framework"]["name"] == "scikit-learn" and "SYNTHETIC" in body["training"]["data_source"]


def test_predict_ok(client, valid_record):
    r = client.post("/predict", json=valid_record)
    assert r.status_code == 200 and r.json()["predicted_stage"] in C.CLASSES


def test_predict_uses_defaults_for_optional(client):
    r = client.post("/predict", json={s: 5 for s in C.SKILLS})
    assert r.status_code == 200


@pytest.mark.parametrize("patch", [{"python": 11}, {"python": -1}, {"learning_mode": "x"},
                                   {"unknown": 1}, {"python": "a"}])
def test_predict_validation(client, valid_record, patch):
    assert client.post("/predict", json={**valid_record, **patch}).status_code == 422


def test_predict_missing_skill(client, valid_record):
    valid_record.pop("dsa")
    assert client.post("/predict", json=valid_record).status_code == 422


def test_analyze_ok(client):
    r = client.post("/analyze-skills", json={"objective": "ml_foundations",
                                             "skills": {"python": 3, "machine_learning": 2}})
    assert r.status_code == 200 and r.json()["roadmap"][0]["skill"] == "python"


def test_analyze_errors(client):
    assert client.post("/analyze-skills", json={"objective": "nope", "skills": {"python": 3}}).status_code == 422
    assert client.post("/analyze-skills", json={"objective": "ml_foundations", "skills": {"python": 30}}).status_code == 422
    assert client.post("/analyze-skills", json={"objective": "ml_foundations"}).status_code == 422


def test_missing_model_returns_503(no_model_client, valid_record):
    assert no_model_client.get("/health").json()["model_available"] is False
    assert no_model_client.post("/predict", json=valid_record).status_code == 503
    assert no_model_client.get("/model-info").status_code == 503
    # recommendations do not need the model
    r = no_model_client.post("/analyze-skills", json={"objective": "ml_foundations", "skills": {"python": 3}})
    assert r.status_code == 200


def test_docs_available(client):
    assert client.get("/docs").status_code == 200 and client.get("/openapi.json").status_code == 200
