# Limitations and responsible use

- **Synthetic data.** Labels come from the generator. Reported metrics show recovery of a synthetic
  process; they say nothing about real students or real outcomes.
- **Not an employment predictor.** No placement, hiring, admission or salary claims are made. Do not use
  for high-impact decisions.
- **Self-assessment.** Skill levels are unverified and subject to over/under-estimation (e.g. Dunning-Kruger effects).
- **Uncalibrated probabilities.** Model probabilities are not real-world likelihoods; borderline cases
  (margin < ~0.2 or top probability < 0.60) are flagged. Observed errors are mostly between adjacent stages.
- **Heuristic recommendations.** Targets, weights and hour estimates are editorial choices.
- **Bias.** No demographic features are used, and no fairness evaluation was possible on synthetic data.
  Real deployment would require subgroup analysis, e.g. by institution, course and language.
- **Explanations are not causal.** SHAP/permutation values describe model behaviour only.
- **Scope.** Skill taxonomy is CS-centric and omits many fields and learning styles.
- **Serialization.** The joblib model is sklearn-version sensitive; retrain if versions differ.
