# Methodology

## Task
Classify a self-assessed profile into a *learning stage* (foundation / developing / advanced).
This is a descriptive educational label, not a prediction of employability.

## Data
Synthetic (see `data/README.md`). 3,000 rows; 80/20 stratified split (2,400 train / 600 test), seed 42.

## Pipeline
1. Validation (schema, ranges, labels, duplicates, missing values); duplicates dropped.
2. Feature engineering: overall mean, spread, and group means (programming, CS core, applied AI, professional).
3. Median/most-frequent imputation, standard scaling, one-hot encoding, all fit on training folds only.
4. Candidates: Logistic Regression, Decision Tree (depth 5), Random Forest (200 trees),
   Gradient Boosting (150 trees). Fixed hyper-parameters; no extensive tuning.
5. Selection: 5-fold stratified CV **macro-F1** on the training split. The test set is not used for selection.
6. Final: refit selected model on the full training split; evaluate once on the test set.

## Recommendation engine
`gap = max(0, target - level)`; `priority = gap x importance`; x1.25 if the skill is a weak
(<5) prerequisite of another gap skill. Roadmap = topological order over prerequisites, ties by
priority; hours = gap x 8 (planning heuristic). Targets/weights per objective are editorial choices
documented in `recommendations.py`, not derived from labour-market data.

## Explainability
Permutation importance (macro-F1 drop, test set), native importance, and SHAP (TreeExplainer /
LinearExplainer / permutation fallback). Importances are spread across strongly correlated features, so
individual values are small and noisy; read them as rough guidance.
