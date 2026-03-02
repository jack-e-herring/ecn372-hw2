source(file.path("src", "setup.R"))
source(file.path("src", "data.R"))
set.seed(SEED)

# ------------------------------------------------------------------------------
# Fit final model: poly2_ridge_lasso_subset
# - Lasso screening on full training data to select predictors
# - Quadratic polynomial expansion (degree 2) on selected numeric predictors
# - Ridge regression on expanded feature set with tuned penalty
# - Final fit on all training data
# ------------------------------------------------------------------------------

# Load data --------------------------------------------------------------------
train_data <- load_train_data()
stopifnot("shares" %in% names(train_data))

# Lambda grid from config ------------------------------------------------------
lambda_grid <- tibble::tibble(
  penalty = 10^seq(
    LOG10_LAMBDA_MIN,
    LOG10_LAMBDA_MAX,
    length.out = N_LAMBDA
  )
)

# Lasso screening on FULL train_data ------------------------------------------
message("Running lasso feature selection on full training data...")

lasso_spec <- parsnip::linear_reg(
  penalty = tune::tune(),
  mixture = 1
) %>%
  parsnip::set_engine("glmnet")

recipe_lasso <- recipes::recipe(shares ~ ., data = train_data) %>%
  recipes::step_normalize(recipes::all_numeric_predictors()) %>%
  recipes::step_zv(recipes::all_predictors())

folds_lasso <- rsample::vfold_cv(train_data, v = N_FOLDS_INNER)

wf_lasso <- workflows::workflow() %>%
  workflows::add_recipe(recipe_lasso) %>%
  workflows::add_model(lasso_spec)

tuned_lasso <- tune::tune_grid(
  wf_lasso,
  resamples = folds_lasso,
  grid = lambda_grid,
  metrics = yardstick::metric_set(yardstick::rmse),
  control = tune::control_grid(
    save_workflow = TRUE,
    save_pred = FALSE
  )
)

best_lasso <- tune::select_best(tuned_lasso, metric = "rmse")

lasso_best_rmse <- tuned_lasso %>%
  tune::show_best(metric = "rmse", n = 1) %>%
  dplyr::pull(mean) %>%
  dplyr::first()

final_lasso_wf <- tune::finalize_workflow(wf_lasso, best_lasso)
final_lasso_fit <- workflows::fit(final_lasso_wf, data = train_data)

# Extract lasso coefficients and write CSV -------------------------------------
lasso_parsnip <- workflows::extract_fit_parsnip(final_lasso_fit)
lasso_fit <- lasso_parsnip$fit

coef_mat <- stats::coef(lasso_fit, s = best_lasso$penalty)
coef_tibble <- tibble::tibble(
  term = rownames(coef_mat),
  estimate = as.numeric(coef_mat[, 1])
) %>%
  dplyr::filter(term != "(Intercept)")

selected_all <- coef_tibble %>%
  dplyr::filter(abs(estimate) > 0) %>%
  dplyr::pull(term)

numeric_vars <- train_data %>%
  dplyr::select(where(is.numeric)) %>%
  names()

selected_numeric <- intersect(selected_all, numeric_vars)

coef_table <- coef_tibble %>%
  dplyr::filter(term %in% selected_all)

readr::write_csv(
  coef_table,
  file.path(DIR_ASSESSMENT, "lasso_selected_coefs.csv")
)

message("Saved lasso selected coefficients to ",
        file.path(DIR_ASSESSMENT, "lasso_selected_coefs.csv"))

# Ridge + polynomial model on FULL train_data ---------------------------------
message("Fitting final ridge + polynomial model on full training data...")

ridge_spec <- parsnip::linear_reg(
  penalty = tune::tune(),
  mixture = 0
) %>%
  parsnip::set_engine("glmnet")

# Build recipe using only lasso-selected predictors
selected_all_vars <- intersect(selected_all, names(train_data))

if (length(selected_all_vars) > 0L) {
  recipe_ridge <- recipes::recipe(
    stats::reformulate(selected_all_vars, response = "shares"),
    data = train_data
  )

  # Apply polynomial expansion only to selected numeric predictors
  if (length(selected_numeric) > 0L) {
    # Filter to vars with enough unique values for degree 2
    vars_for_poly <- selected_numeric[
      vapply(
        selected_numeric,
        function(v) dplyr::n_distinct(train_data[[v]]) > 2L,
        logical(1L)
      )
    ]

    if (length(vars_for_poly) > 0L) {
      recipe_ridge <- recipe_ridge %>%
        recipes::step_poly(dplyr::all_of(vars_for_poly), degree = 2)
    }
  }
} else {
  recipe_ridge <- recipes::recipe(shares ~ 1, data = train_data)
}

recipe_ridge <- recipe_ridge %>%
  recipes::step_normalize(recipes::all_numeric_predictors()) %>%
  recipes::step_zv(recipes::all_predictors())

folds_ridge <- rsample::vfold_cv(train_data, v = N_FOLDS_INNER)

wf_ridge <- workflows::workflow() %>%
  workflows::add_recipe(recipe_ridge) %>%
  workflows::add_model(ridge_spec)

tuned_ridge <- tune::tune_grid(
  wf_ridge,
  resamples = folds_ridge,
  grid = lambda_grid,
  metrics = yardstick::metric_set(yardstick::rmse),
  control = tune::control_grid(
    save_workflow = TRUE,
    save_pred = FALSE
  )
)

best_ridge <- tune::select_best(tuned_ridge, metric = "rmse")

ridge_best_rmse <- tuned_ridge %>%
  tune::show_best(metric = "rmse", n = 1) %>%
  dplyr::pull(mean) %>%
  dplyr::first()

final_ridge_wf <- tune::finalize_workflow(wf_ridge, best_ridge)
final_model_fit <- workflows::fit(final_ridge_wf, data = train_data)

# Save final fitted model workflow ---------------------------------------------
saveRDS(
  final_model_fit,
  file.path(DIR_FITS, "final_model.rds")
)

message("Saved final model to ", file.path(DIR_FITS, "final_model.rds"))

# Extract and save ridge coefficients -----------------------------------------
ridge_parsnip <- workflows::extract_fit_parsnip(final_model_fit)
ridge_fit <- ridge_parsnip$fit

ridge_coef <- stats::coef(ridge_fit, s = best_ridge$penalty)

ridge_coef_table <- tibble::tibble(
  term = rownames(ridge_coef),
  estimate = as.numeric(ridge_coef[, 1])
)

readr::write_csv(
  ridge_coef_table,
  file.path(DIR_ASSESSMENT, "ridge_final_coefs.csv")
)

message("Saved ridge final coefficients to ",
        file.path(DIR_ASSESSMENT, "ridge_final_coefs.csv"))

# Save metadata and hyperparameters -------------------------------------------
meta <- list(
  best_lasso_penalty = best_lasso$penalty,
  best_ridge_penalty = best_ridge$penalty,
  n_selected_all = length(selected_all),
  n_selected_numeric = length(selected_numeric),
  selected_all = selected_all,
  selected_numeric = selected_numeric
)

saveRDS(
  meta,
  file.path(DIR_FITS, "final_model_meta.rds")
)

message("Saved metadata to ", file.path(DIR_FITS, "final_model_meta.rds"))

# Write hyperparameters CSV ---------------------------------------------------
hyperparams_table <- tibble::tibble(
  best_lasso_penalty = best_lasso$penalty,
  best_ridge_penalty = best_ridge$penalty,
  lasso_best_rmse = lasso_best_rmse,
  ridge_best_rmse = ridge_best_rmse
)

readr::write_csv(
  hyperparams_table,
  file.path(DIR_ASSESSMENT, "final_hyperparams.csv")
)

message("Saved hyperparameters to ",
        file.path(DIR_ASSESSMENT, "final_hyperparams.csv"))

message("Final model fitting complete.")
