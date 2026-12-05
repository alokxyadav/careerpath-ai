"""Synthetic educational dataset generator.

The data is entirely SYNTHETIC. It is produced from a documented latent-ability process
and contains no real students. Because labels come from the generator, model metrics on
this data measure recovery of the synthetic process, NOT real-world validity.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import config as C

# How strongly each skill reflects latent ability, and its mean offset.
_LOADING = {
    "python": 1.5, "java": 1.2, "cpp": 1.2, "dsa": 1.6, "dbms": 1.3,
    "operating_systems": 1.2, "computer_networks": 1.1, "machine_learning": 1.5,
    "deep_learning": 1.4, "communication": 0.8, "problem_solving": 1.6,
    "project_development": 1.4,
}
_OFFSET = {
    "python": 5.5, "java": 4.8, "cpp": 4.5, "dsa": 4.6, "dbms": 5.0,
    "operating_systems": 4.4, "computer_networks": 4.3, "machine_learning": 3.8,
    "deep_learning": 3.0, "communication": 5.5, "problem_solving": 5.0,
    "project_development": 4.6,
}


def generate(n: int = 3000, seed: int = C.RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    latent = rng.normal(0, 1, n)
    data = {}
    for s in C.SKILLS:
        raw = _OFFSET[s] + _LOADING[s] * latent + rng.normal(0, 1.4, n)
        data[s] = np.clip(np.round(raw * 2) / 2, C.SKILL_MIN, C.SKILL_MAX)
    data["weekly_study_hours"] = np.clip(np.round(10 + 4 * latent + rng.gamma(2, 2, n), 1), 0, 80)
    data["projects_completed"] = np.clip(rng.poisson(np.exp(0.6 + 0.35 * latent)), 0, 50)
    data["practice_problems_solved"] = np.clip(
        rng.poisson(np.exp(4.0 + 0.8 * latent + rng.normal(0, 0.3, n))), 0, 5000
    )
    data["learning_mode"] = rng.choice(C.CATEGORICAL["learning_mode"], n, p=[0.45, 0.25, 0.30])
    df = pd.DataFrame(data)
    # Label: noisy function of latent ability (not an exact function of observed columns).
    score = latent + rng.normal(0, 0.45, n)
    df[C.TARGET] = pd.cut(score, [-np.inf, -0.5, 0.6, np.inf], labels=C.CLASSES).astype(str)
    return df[C.INPUT_FEATURES + [C.TARGET]]


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Generate the synthetic CareerPath dataset.")
    p.add_argument("--n", type=int, default=3000)
    p.add_argument("--seed", type=int, default=C.RANDOM_SEED)
    p.add_argument("--out", default=str(C.DATA_PATH))
    a = p.parse_args(argv)
    df = generate(a.n, a.seed)
    from pathlib import Path
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"Wrote {len(df)} synthetic rows to {a.out}")
    print(df[C.TARGET].value_counts().to_string())


if __name__ == "__main__":
    main()
