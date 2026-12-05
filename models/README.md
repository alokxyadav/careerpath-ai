# models/

- `careerpath_model.joblib`: fitted scikit-learn Pipeline (feature engineering, imputation, scaling,
  one-hot encoding, estimator). Created by `careerpath-train` (joblib, compress=3).
- `model_metadata.json`: version, framework versions, features, classes, CV table, test metrics,
  training provenance and limitations.

Load with `careerpath_ai.predict.load_model()`. Joblib/pickle files are Python- and
scikit-learn-version-sensitive and can execute code on load: only load files you trust. Retrain with
`careerpath-train` if your scikit-learn version differs.
