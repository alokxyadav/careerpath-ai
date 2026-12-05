"""Transparent, rule-based skill-gap analysis and learning roadmap.

Everything here is a documented heuristic, not a learned model:
  gap       = max(0, target_level - self_assessed_level)
  priority  = gap * importance_weight  (+ prerequisite boost, see below)
Target levels and weights are editorial choices per learning objective (see docs/methodology.md).
Self-assessed levels are NOT objectively verified.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from . import config as C

PREREQ_THRESHOLD = 5.0     # a prerequisite below this blocks / boosts dependent topics
PREREQ_BOOST = 1.25
HOURS_PER_GAP_POINT = 8.0  # rough planning heuristic, not an empirical estimate

# skill -> prerequisites
PREREQUISITES = {
    "machine_learning": ["python"],
    "deep_learning": ["machine_learning", "python"],
    "dsa": ["problem_solving"],
    "project_development": ["python"],
}


@dataclass(frozen=True)
class Objective:
    key: str
    label: str
    description: str
    targets: Mapping[str, float]   # skill -> target level (0-10)
    weights: Mapping[str, float]   # skill -> importance (0-1)


def _o(key, label, desc, spec):
    return Objective(key, label, desc, {k: v[0] for k, v in spec.items()},
                     {k: v[1] for k, v in spec.items()})


OBJECTIVES = {o.key: o for o in [
    _o("ml_foundations", "Machine Learning Foundations",
       "Build the mathematical-coding base for applied ML.",
       {"python": (8, 1.0), "machine_learning": (7, 1.0), "deep_learning": (5, 0.6),
        "dsa": (5, 0.4), "dbms": (5, 0.4), "problem_solving": (7, 0.7),
        "project_development": (6, 0.7), "communication": (5, 0.4)}),
    _o("software_development", "Software Development Fundamentals",
       "Strengthen general programming, databases and project skills.",
       {"python": (7, 0.7), "java": (7, 0.7), "dsa": (7, 0.9), "dbms": (7, 0.8),
        "operating_systems": (6, 0.5), "computer_networks": (5, 0.4),
        "problem_solving": (7, 0.8), "project_development": (8, 1.0), "communication": (6, 0.5)}),
    _o("dsa_problem_solving", "DSA & Problem Solving",
       "Improve algorithmic thinking and implementation fluency.",
       {"dsa": (9, 1.0), "problem_solving": (9, 1.0), "cpp": (7, 0.6), "python": (7, 0.5),
        "java": (6, 0.4), "communication": (5, 0.2)}),
    _o("systems_fundamentals", "Systems & Networking Fundamentals",
       "Understand operating systems, networks and low-level programming.",
       {"operating_systems": (8, 1.0), "computer_networks": (8, 1.0), "cpp": (7, 0.7),
        "dbms": (6, 0.5), "dsa": (6, 0.5), "problem_solving": (6, 0.4)}),
]}

# Activity templates per skill (generic, no external links; learners choose their own resources).
ACTIVITIES = {
    "python": ["Work through core Python: data structures, functions, OOP, file I/O",
               "Write 3 small scripts/CLI tools and review them against PEP 8"],
    "java": ["Study Java OOP, collections and exception handling",
             "Implement a small console application with unit tests"],
    "cpp": ["Practise C++ basics, pointers/references and the STL",
            "Re-implement common data structures in C++"],
    "dsa": ["Study arrays, hashing, recursion, trees, graphs and complexity analysis",
            "Solve a few problems per topic, then revisit the ones you missed"],
    "dbms": ["Learn relational modelling, normalisation and SQL joins/aggregation",
             "Design a schema for a small project and write queries against it"],
    "operating_systems": ["Study processes, threads, scheduling, memory management and synchronisation",
                          "Write small programs that demonstrate threads and locks"],
    "computer_networks": ["Study the TCP/IP stack, HTTP, DNS and sockets",
                          "Build a simple client/server and inspect traffic with a packet tool"],
    "machine_learning": ["Study supervised learning, evaluation metrics and cross-validation",
                         "Complete an end-to-end scikit-learn project with a held-out test set"],
    "deep_learning": ["Study neural-network basics, backpropagation and regularisation",
                      "Train a small network and compare it against a simple baseline"],
    "communication": ["Write a one-page technical explanation of a project you built",
                      "Give a short walkthrough of your work and collect feedback"],
    "problem_solving": ["Practise breaking problems into steps and writing pseudocode first",
                        "Do timed practice and write a short post-mortem on mistakes"],
    "project_development": ["Plan, build and document one project using Git and a README",
                            "Add tests and a simple deployment or run script"],
}


class RecommendationError(ValueError):
    pass


def list_objectives() -> list[dict]:
    return [{"key": o.key, "label": o.label, "description": o.description} for o in OBJECTIVES.values()]


def _validate(levels: Mapping[str, float], objective: str):
    if objective not in OBJECTIVES:
        raise RecommendationError(f"Unknown objective '{objective}'. Choose from {sorted(OBJECTIVES)}.")
    unknown = set(levels) - set(C.SKILLS)
    if unknown:
        raise RecommendationError(f"Unknown skills: {sorted(unknown)}")
    for k, v in levels.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not (C.SKILL_MIN <= v <= C.SKILL_MAX):
            raise RecommendationError(f"Skill '{k}' must be a number in [{C.SKILL_MIN}, {C.SKILL_MAX}].")
    return OBJECTIVES[objective]


def analyze_skill_gaps(levels: Mapping[str, float], objective: str) -> dict:
    """Return gaps, transparent priority scores and an ordered roadmap."""
    obj = _validate(levels, objective)
    gaps = []
    for skill, target in obj.targets.items():
        level = float(levels.get(skill, 0.0))  # unreported skills treated as 0 (stated in output)
        gap = max(0.0, target - level)
        weight = obj.weights[skill]
        blocking = [p for p in PREREQUISITES.get(skill, []) if float(levels.get(p, 0.0)) < PREREQ_THRESHOLD]
        priority = gap * weight
        gaps.append({"skill": skill, "label": C.SKILL_LABELS[skill], "current_level": level,
                     "target_level": float(target), "gap": round(gap, 2), "importance": weight,
                     "base_priority": round(priority, 3), "unmet_prerequisites": blocking,
                     "reported": skill in levels})
    by_skill = {g["skill"]: g for g in gaps}
    # Prerequisite boost: a weak prerequisite of a gap skill is raised in priority.
    for g in gaps:
        for p in g["unmet_prerequisites"]:
            if p in by_skill and g["gap"] > 0:
                by_skill[p]["_boost"] = PREREQ_BOOST
    for g in gaps:
        g["priority_score"] = round(g["base_priority"] * g.pop("_boost", 1.0), 3)
        g["prerequisite_boosted"] = g["priority_score"] > g["base_priority"]

    active = [g for g in gaps if g["gap"] > 0]
    roadmap = _order(active, by_skill)
    strengths = [g["label"] for g in gaps if g["gap"] == 0]
    total_hours = sum(r["estimated_hours"] for r in roadmap)
    return {
        "objective": {"key": obj.key, "label": obj.label, "description": obj.description},
        "gaps": sorted(gaps, key=lambda g: -g["priority_score"]),
        "strengths_at_or_above_target": strengths,
        "roadmap": roadmap,
        "estimated_total_hours": round(total_hours, 1),
        "method": ("gap = max(0, target - level); priority = gap x importance, x1.25 when the skill is a "
                   "weak prerequisite (<5) of another gap skill. Roadmap lists prerequisites first, "
                   "then higher priority. Hours = gap x 8 (planning heuristic)."),
        "notes": ["Skill levels are self-assessed and not verified.",
                  "Skills missing from the input are treated as level 0.",
                  "Targets/weights are editorial heuristics, not labour-market data.",
                  C.DISCLAIMER],
    }


def _order(active: list[dict], by_skill: dict) -> list[dict]:
    """Topological order over prerequisites that are also gap skills; ties by priority."""
    remaining = {g["skill"]: g for g in active}
    ordered, done = [], set()
    while remaining:
        ready = [g for s, g in remaining.items()
                 if all((p not in remaining) or (p in done) for p in PREREQUISITES.get(s, []))]
        if not ready:  # defensive (graph is acyclic by construction)
            ready = list(remaining.values())
        nxt = max(ready, key=lambda g: g["priority_score"])
        ordered.append(nxt); done.add(nxt["skill"]); remaining.pop(nxt["skill"])
    roadmap = []
    for i, g in enumerate(ordered, 1):
        why = f"Gap of {g['gap']} points x importance {g['importance']}."
        if g["prerequisite_boosted"]:
            why += " Boosted: it is a weak prerequisite for other target skills."
        if g["unmet_prerequisites"]:
            why += f" Depends on: {', '.join(C.SKILL_LABELS[p] for p in g['unmet_prerequisites'])}."
        roadmap.append({"step": i, "skill": g["skill"], "label": g["label"],
                        "from_level": g["current_level"], "to_level": g["target_level"],
                        "priority_score": g["priority_score"],
                        "estimated_hours": round(g["gap"] * HOURS_PER_GAP_POINT, 1),
                        "activities": ACTIVITIES[g["skill"]], "rationale": why})
    return roadmap


def track_progress(previous: Mapping[str, float], current: Mapping[str, float]) -> dict:
    """Compare two self-assessments (e.g. monthly) to monitor progress."""
    for d in (previous, current):
        _validate(d, next(iter(OBJECTIVES)))
    skills = sorted(set(previous) | set(current))
    delta = {s: round(float(current.get(s, 0)) - float(previous.get(s, 0)), 2) for s in skills}
    return {"changes": delta,
            "improved": [s for s, d in delta.items() if d > 0],
            "declined": [s for s, d in delta.items() if d < 0],
            "note": "Self-assessed changes; not verified."}
