import pytest

from careerpath_ai import config as C
from careerpath_ai.recommendations import (OBJECTIVES, RecommendationError, analyze_skill_gaps,
                                           track_progress)


def test_all_objectives_use_known_skills():
    for o in OBJECTIVES.values():
        assert set(o.targets) <= set(C.SKILLS) and set(o.weights) == set(o.targets)


def test_gap_math_and_priority():
    r = analyze_skill_gaps({"dsa": 5, "problem_solving": 9}, "dsa_problem_solving")
    g = {x["skill"]: x for x in r["gaps"]}
    assert g["dsa"]["gap"] == 4.0
    assert g["dsa"]["priority_score"] == pytest.approx(4.0)  # prerequisite (problem solving) is met: no boost
    assert g["problem_solving"]["gap"] == 0.0
    assert "Problem Solving" in r["strengths_at_or_above_target"]


def test_prerequisite_ordering():
    r = analyze_skill_gaps({"python": 2, "machine_learning": 2, "deep_learning": 1}, "ml_foundations")
    order = [s["skill"] for s in r["roadmap"]]
    assert order.index("python") < order.index("machine_learning") < order.index("deep_learning")


def test_no_gaps_gives_empty_roadmap():
    full = {s: 10 for s in C.SKILLS}
    r = analyze_skill_gaps(full, "software_development")
    assert r["roadmap"] == [] and r["estimated_total_hours"] == 0


def test_roadmap_is_explainable():
    r = analyze_skill_gaps({"python": 3}, "ml_foundations")
    assert r["method"] and r["notes"]
    assert all(step["rationale"] and step["activities"] for step in r["roadmap"])
    assert any("self-assessed" in n for n in r["notes"])


def test_invalid_objective_and_skill():
    with pytest.raises(RecommendationError):
        analyze_skill_gaps({"python": 3}, "astrology")
    with pytest.raises(RecommendationError):
        analyze_skill_gaps({"cooking": 3}, "ml_foundations")
    with pytest.raises(RecommendationError):
        analyze_skill_gaps({"python": 11}, "ml_foundations")


def test_track_progress():
    p = track_progress({"python": 4, "dsa": 5}, {"python": 6, "dsa": 4})
    assert p["improved"] == ["python"] and p["declined"] == ["dsa"]
