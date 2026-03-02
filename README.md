# ECN 372 – Homework 2 (Prediction)

This repository builds a predictive model for `shares` using `train.csv` and evaluates on a held-out `test.csv` (provided by the grader at evaluation time). The goal is to minimize test MSE and ensure the project is fully reproducible via `make evaluate`.

## Project Structure
- `data/raw/train.csv` is included in the repo.
- `data/raw/test.csv` is **not** included. The grader will add it at: `data/raw/test.csv`.
- `src/`
  - `config.R`: global settings (paths, CV folds, tuning grid parameters).
  - `setup.R`: loads config, packages, and creates output directories (no global seeding).
  - `data.R`: helper functions for reading train/test data.
- `scripts/`
  - `run_nested_cv.R`: model comparison using the same outer folds across models + robustness across seeds.
  - `fit_final_model.R`: fits the final chosen model on the full training data and saves it as an `.rds`.
  - `evaluate.R`: loads the saved model, predicts on `data/raw/test.csv`, and prints only the test MSE.
- `output/`
  - `output/assessment/`: stores CV comparison results and documentation artifacts.
  - `output/fits/`: stores the final fitted model and metadata.

## How to run
From the terminal (zsh)
"make evaluate"

-------------------------------------------------------------------------------
## Modeling Approach and Rationale

*Goal and evaluation metric*
- Target: shares (numeric).
- Metric: Mean Squared Error (MSE) on held-out data.
- Rationale: the assignment is scored on test MSE; MSE penalizes large errors more heavily and is standard for continuous prediction.

*Preprocessing*
All preprocessing is performed inside tidymodels recipes so that transformations are applied consistently during training and evaluation.
Steps used:
- Drop non-predictive ID field: url is removed because it is effectively an identifier and does not generalize.
- Standardization (when using regularization): step_normalize(all_numeric_predictors())
Rationale: ridge/lasso penalties depend on coefficient scale. Standardization prevents features with larger scales from dominating the penalty.
- Remove zero-variance predictors:
step_zv(all_predictors())
Rationale: some folds can produce constant predictors; removing them prevents numerical issues and improves stability.

I did not log-transform shares in the final pipeline. I evaluated models directly on the original scale because grading is based on test MSE in the original units.

*Candidate models considered*
I compared several regression-based models using the same outer folds for fair comparison:
1. Intercept-only baseline (shares ~ 1)
Purpose: sanity-check baseline error.
2. Full OLS (shares ~ .)
Result: performed substantially worse than regularized models, consistent with multicollinearity/high-dimensional instability.
3. Ridge regression
Regularization improves stability under correlated predictors.
4. Lasso regression
Adds automatic feature selection (sparse coefficients).
5. Poly2 + Ridge after Lasso screening (final model)
Lasso selects a manageable set of predictors.
Quadratic terms allow mild nonlinearity.
Ridge stabilizes the polynomial-expanded feature set.
6. Poly3 + Ridge
Tested higher-order curvature; worsened performance.
7. Interactions + Ridge
Tested pairwise interactions among selected predictors; worsened performance.

*Cross-validation strategy and model selection*
- Shared-fold outer CV for model comparison
To compare models fairly, I used the same vfold_cv outer splits across models for each run. For each model, I computed outer-fold MSEs and summarized with mean and standard deviation.
- Hyperparameter tuning
Both lasso and ridge were tuned over a grid of penalty values on a log10 scale:
penalty = 10^seq(LOG10_LAMBDA_MIN, LOG10_LAMBDA_MAX, length.out = N_LAMBDA)
Rationale:
penalty values typically span multiple orders of magnitude, so log-scale grids are standard and more efficient than linear spacing.
- Final model selection (why Poly2 + Ridge after Lasso screening)
Across multiple seeds (different fold realizations), the model that consistently achieved the lowest mean outer-fold MSE was: poly2_ridge_lasso_subset
- Interpretation:
Full OLS overfit due to high dimensionality and correlated predictors.
Regularization (ridge/lasso) improved generalization substantially.
Allowing quadratic nonlinearity on a screened set of predictors provided a small but consistent improvement.
Degree 3 and interactions added complexity without improving performance.
The robustness check across multiple random seeds is saved to:
output/assessment/seed_robustness.csv

*Final training pipeline*
The final pipeline (trained on the full train.csv) is:
- Tune lasso via CV to select predictors on the full training set.
- Identify nonzero-coefficient predictors at the chosen lasso penalty.
- Apply degree-2 polynomial expansion to the selected numeric predictors.
- Tune ridge via CV on the expanded feature set.
- Fit the final ridge model on the full training data using the selected ridge penalty.
- Save the final fitted workflow to: output/fits/final_model.rds

Documentation artifacts (for transparency):
output/assessment/lasso_selected_coefs.csv (which predictors lasso kept and their coefficients)
output/assessment/ridge_final_coefs.csv (final ridge coefficients)
output/assessment/final_hyperparams.csv (chosen penalties and CV RMSE)


