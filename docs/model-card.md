# Model Card: CareerPath AI Learning-Stage Classifier v0.1.0

- **Type:** scikit-learn Pipeline, selected estimator **Random Forest** (by CV macro-F1).
- **Task:** 3-class learning-stage classification. **Intended use:** educational demo / decision support for study planning.
- **Out of scope:** hiring, admissions, placement, salary, any decision about a person's prospects.
- **Training data:** 3,000 SYNTHETIC rows (2,400 train / 600 test). No real students.
- **Inputs:** 12 self-assessed skills (0-10), weekly study hours, projects, practice problems, learning mode.

## Results (actual run, seed 42, synthetic held-out test set, n=600)
| Metric | Value |
|---|---|
| Accuracy | 0.7333 |
| Macro precision / recall / F1 | 0.7429 / 0.7365 / 0.7393 |
| Weighted F1 | 0.7343 |

5-fold CV macro-F1 (train split): Random Forest 0.751 (+/-0.017), Logistic Regression 0.744, Gradient
Boosting 0.736, Decision Tree 0.724. Differences among the top three are within one standard deviation.
For transparency: on the test set Logistic Regression scored higher (macro-F1 0.759) than the CV-selected
Random Forest (0.739); the model was not switched after seeing test results, and the gap is within
sampling noise at n=600. Confusion matrix (rows true, cols predicted; foundation/developing/advanced):
`[[154,40,1],[38,158,35],[1,45,128]]`.

## Caveats
Metrics reflect a synthetic generator with deliberate label noise and may differ greatly on real data.
See `limitations.md`. Probabilities are uncalibrated. Retrain and re-evaluate before any real-world use.
