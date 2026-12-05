"""Explainability: permutation importance, native importance, SHAP.

SHAP/permutation values explain what the *model* uses, not causal drivers of skill
development or career outcomes.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from . import config as C


def feature_names(pipe) -> list:
    """Names of the transformed features fed to the final estimator."""
    return list(pipe.named_steps["preprocess"].named_steps["columns"].get_feature_names_out())


def global_importance(pipe, X, y, seed: int = C.RANDOM_SEED, n_repeats: int = 5) -> pd.DataFrame:
    """Permutation importance on *original* input columns (macro-F1 drop), model-agnostic."""
    res = permutation_importance(pipe, X, y, scoring="f1_macro", n_repeats=n_repeats,
                                 random_state=seed, n_jobs=1)
    df = pd.DataFrame({"feature": list(X.columns), "importance_mean": res.importances_mean,
                       "importance_std": res.importances_std})
    return df.sort_values("importance_mean", ascending=False).reset_index(drop=True)


def native_importance(pipe) -> pd.DataFrame | None:
    """Model-native importance on transformed features (tree feature_importances_ / |coef|)."""
    model = pipe.named_steps["model"]
    names = feature_names(pipe)
    if hasattr(model, "feature_importances_"):
        vals = model.feature_importances_
    elif hasattr(model, "coef_"):
        vals = np.abs(model.coef_).mean(axis=0)
    else:
        return None
    return pd.DataFrame({"feature": names, "importance": vals}).sort_values(
        "importance", ascending=False).reset_index(drop=True)


def plot_importance(df: pd.DataFrame, path, top: int = 15) -> None:
    d = df.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.barh(d["feature"], d["importance_mean"], xerr=d["importance_std"])
    ax.set_xlabel("Drop in macro-F1 when permuted"); ax.set_title("Permutation importance (test set)")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def _make_explainer(pipe, X_background: pd.DataFrame, seed: int):
    model = pipe.named_steps["model"]
    pre = pipe.named_steps["preprocess"]
    names = feature_names(pipe)
    bg = pre.transform(X_background.sample(min(100, len(X_background)), random_state=seed))
    import shap
    if hasattr(model, "feature_importances_") and type(model).__name__ != "GradientBoostingClassifier":
        explainer = shap.TreeExplainer(model)
    elif hasattr(model, "coef_"):
        explainer = shap.LinearExplainer(model, bg)
    else:  # e.g. gradient boosting multiclass: model-agnostic fallback
        explainer = shap.Explainer(model.predict_proba, bg, algorithm="permutation")
    return explainer, pre, names


def _class_values(sv, n_classes: int) -> np.ndarray:
    """Normalise SHAP output to shape (n_samples, n_features, n_classes)."""
    if isinstance(sv, list):
        return np.stack(sv, axis=-1)
    sv = np.asarray(sv)
    return sv if sv.ndim == 3 else sv[..., None]


def shap_values(pipe, X_background, X_explain, seed: int = C.RANDOM_SEED):
    explainer, pre, names = _make_explainer(pipe, X_background, seed)
    Z = pre.transform(X_explain)
    out = explainer(Z) if not hasattr(explainer, "shap_values") else explainer.shap_values(Z)
    vals = out.values if hasattr(out, "values") else out
    return _class_values(vals, len(C.CLASSES)), Z, names


def shap_summary_plot(pipe, X_train, X_test, path, seed: int = C.RANDOM_SEED, n: int = 150) -> None:
    import shap
    sub = X_test.sample(min(n, len(X_test)), random_state=seed)
    vals, Z, names = shap_values(pipe, X_train, sub, seed)
    cls = list(pipe.classes_).index("advanced")
    plt.figure()
    shap.summary_plot(vals[:, :, cls], Z, feature_names=names, show=False, max_display=15)
    plt.title("SHAP summary: contribution toward 'advanced'")
    plt.tight_layout(); plt.savefig(path, dpi=130); plt.close()


def explain_prediction(pipe, record: dict, X_background: pd.DataFrame, top_k: int = 5,
                       seed: int = C.RANDOM_SEED) -> dict:
    """Top SHAP contributions toward the predicted class for a single record."""
    X = pd.DataFrame([record])[C.INPUT_FEATURES]
    vals, Z, names = shap_values(pipe, X_background, X, seed)
    pred = pipe.predict(X)[0]
    ci = list(pipe.classes_).index(pred)
    contrib = vals[0, :, ci]
    idx = np.argsort(np.abs(contrib))[::-1][:top_k]
    return {"predicted_stage": pred,
            "top_contributions": [{"feature": names[i], "shap_value": round(float(contrib[i]), 4),
                                   "direction": "toward" if contrib[i] > 0 else "away from"}
                                  for i in idx],
            "caveat": "Attributions describe the model's behaviour on synthetic data, not causes."}
