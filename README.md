# MLCB Assignment 2 — Heart Disease Classification

Repeated nested cross-validation pipeline for binary CAD classification on
the UCI Cleveland Heart Disease dataset. LDA + mRMR feature selection,
Optuna hyperparameter tuning, SHAP interpretation.

## Structure

- `notebooks/` — five Jupyter notebooks (01_eda → 05_error_analysis_bonus)
- `src/` — shared modules (rnCV, estimators, preprocessing, feature selection, metrics)
- `data/students_dataset.csv` — Cleveland subset of UCI Heart Disease
- `figures/` — generated plots
- `models/final_pipeline.pkl` — final fitted LDA pipeline (8 features)
- `results/*.pkl` — rnCV checkpoints (for reproducibility without re-running 4.5h pipeline)

## Final model

The deployed pipeline (`models/final_pipeline.pkl`) is a Linear Discriminant
Analysis classifier with `solver='eigen'`, `shrinkage=0.254`, operating on
8 mRMR-selected features: thal, ca, exang, cp, sex, thalach, oldpeak, slope.

Honest rnCV estimate: MCC = 0.675 [95% CI: 0.623, 0.713].
Held-out validation: MCC = 0.711.

## Loading the final model

\`\`\`python
import pickle
with open('models/final_pipeline.pkl', 'rb') as f:
    bundle = pickle.load(f)
pipeline = bundle['pipeline']
features = bundle['feature_names']
# predictions = pipeline.predict(X[features])
\`\`\`

## Reproducing

Run notebooks 01 → 05 in order. Intermediate results are loaded from
`results/*.pkl` when available, so re-runs are fast.
