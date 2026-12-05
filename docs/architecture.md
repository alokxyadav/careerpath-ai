# Architecture

```
data_generation -> data_validation -> preprocessing (FeatureEngineer + ColumnTransformer)
      -> train (4 candidates, 5-fold CV, macro-F1 selection) -> evaluate -> models/ + artifacts/
predict  <- models/careerpath_model.joblib          explainability (permutation, SHAP)
recommendations (rule-based, model-independent)
api (FastAPI): /health /model-info /predict /analyze-skills (+ /objectives)
```

| Module | Responsibility |
|---|---|
| `config.py` | Paths, schema (12 skills + extras), classes, disclaimer |
| `data_generation.py` | Synthetic dataset generator |
| `data_validation.py` | Schema/range/missing/duplicate/label checks; per-record input validation |
| `preprocessing.py` | Stateless feature engineering; impute, scale, one-hot inside a Pipeline (no leakage) |
| `train.py` | CV comparison, selection, packaging, metadata, plots |
| `evaluate.py` | Accuracy, macro/weighted P/R/F1, confusion matrix, report |
| `predict.py` | Cached model loading, inference, low-confidence flagging |
| `explainability.py` | Permutation importance, native importance, SHAP per-prediction contributions |
| `recommendations.py` | Gap, priority, prerequisite ordering and roadmap (heuristic, explainable) |
| `api.py` | FastAPI app factory (`create_app`) with Pydantic validation, 422/503 handling |

Design choices: the recommendation engine is deliberately independent of the ML model, so
`/analyze-skills` works without a model file and every recommendation is traceable to a formula.
