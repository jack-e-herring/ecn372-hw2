source(file.path("src", "setup.R"))
source(file.path("src", "data.R"))

# ------------------------------------------------------------------------------
# Baseline model comparison via outer cross-validation
# - Model 1: Intercept-only (shares ~ 1)
# - Model 2: Full OLS (shares ~ .)
# - Model 3: Ridge regression (nested CV on same outer folds)
# - Model 4: Lasso regression (nested CV on same outer folds)
# - Model 5: Poly-2 ridge on lasso-selected subset (nested CV on same outer folds)
# - Model 6: Poly-3 ridge on lasso-selected subset (nested CV on same outer folds)
# - Model 7: Interaction ridge on lasso-selected subset (nested CV on same outer folds)
# Uses a single set of outer folds reused across models for fair comparison.
# ------------------------------------------------------------------------------

# Load training data -----------------------------------------------------------
train_data <- load_train_data()

# Seeds for robustness evaluation ---------------------------------------------
SEEDS <- c(372, 111, 372372, 2025)

# Common model specification: OLS via lm ---------------------------------------
lm_spec <- parsnip::linear_reg() %>%
  parsnip::set_engine("lm")

# Ridge specification (penalty tuned via nested CV) ----------------------------
ridge_spec <- parsnip::linear_reg(
  penalty = tune::tune(),
  mixture = 0
) %>%
  parsnip::set_engine("glmnet")

# Lasso specification (penalty tuned via nested CV) ---------------------------
lasso_spec <- parsnip::linear_reg(
  penalty = tune::tune(),
  mixture = 1
) %>%
  parsnip::set_engine("glmnet")

# Poly-2 ridge specification (nested CV; uses lasso-selected subset) ----------
poly_ridge_spec <- parsnip::linear_reg(
  penalty = tune::tune(),
  mixture = 0
) %>%
  parsnip::set_engine("glmnet")

# Lambda grid based on config --------------------------------------------------
lambda_grid <- tibble::tibble(
  penalty = 10^seq(
    LOG10_LAMBDA_MIN,
    LOG10_LAMBDA_MAX,
    length.out = N_LAMBDA
  )
)

run_model_comparison <- function(seed_value) {
  set.seed(seed_value)

  # Outer folds for this seed
  outer_folds <- rsample::vfold_cv(train_data, v = N_FOLDS_OUTER)

  # Global lasso on full train data to select predictors -----------------------
  message("Running lasso feature selection on full training data for poly2_ridge_lasso_subset (seed = ", seed_value, ")...")

  lasso_select_spec <- parsnip::linear_reg(
    penalty = tune::tune(),
    mixture = 1
  ) %>%
    parsnip::set_engine("glmnet")

  lasso_select_recipe <- recipes::recipe(shares ~ ., data = train_data) %>%
    recipes::step_normalize(recipes::all_numeric_predictors())

  lasso_select_wf <- workflows::workflow() %>%
    workflows::add_model(lasso_select_spec) %>%
    workflows::add_recipe(lasso_select_recipe)

  lasso_select_resamples <- rsample::vfold_cv(train_data, v = N_FOLDS_INNER)

  lasso_select_tuned <- tune::tune_grid(
    lasso_select_wf,
    resamples = lasso_select_resamples,
    grid = lambda_grid,
    metrics = yardstick::metric_set(yardstick::rmse),
    control = tune::control_grid(
      save_pred = FALSE,
      verbose = FALSE
    )
  )

  lasso_select_best <- tune::select_best(lasso_select_tuned, metric = "rmse")

  lasso_select_final_wf <- tune::finalize_workflow(lasso_select_wf, lasso_select_best)

  lasso_select_fit <- workflows::fit(lasso_select_final_wf, data = train_data)

  lasso_parsnip_fit <- workflows::extract_fit_parsnip(lasso_select_fit)
  glmnet_fit <- lasso_parsnip_fit$fit

  beta <- stats::coef(glmnet_fit, s = lasso_select_best$penalty)
  beta_mat <- as.matrix(beta)

  non_zero_coefs <- rownames(beta_mat)[
    abs(beta_mat[, 1]) > 0 & rownames(beta_mat) != "(Intercept)"
  ]

  numeric_vars <- train_data %>%
    dplyr::select(where(is.numeric)) %>%
    names()

  poly_vars <- intersect(non_zero_coefs, numeric_vars)

  if (length(poly_vars) == 0L) {
    poly_vars <- character(0)
  }

  # Helper to fit a workflow and summarize outer-fold MSE ----------------------
  compute_outer_mse <- function(recipe_obj, model_spec, resamples, model_label) {
    wf <- workflows::workflow() %>%
      workflows::add_model(model_spec) %>%
      workflows::add_recipe(recipe_obj)

    res <- tune::fit_resamples(
      wf,
      resamples = resamples,
      # Use RMSE from yardstick and convert to MSE manually
      metrics = yardstick::metric_set(yardstick::rmse),
      control = tune::control_resamples(
        save_pred = FALSE,
        save_workflow = FALSE,
        verbose = FALSE
      )
    )

    rmse_values <- res %>%
      tune::collect_metrics(summarize = FALSE) %>%
      dplyr::filter(.metric == "rmse") %>%
      dplyr::pull(.estimate)

    mse_values <- rmse_values^2

    tibble::tibble(
      model = model_label,
      mean_outer_mse = mean(mse_values),
      sd_outer_mse = stats::sd(mse_values)
    )
  }

  message("Running ", N_FOLDS_OUTER, "-fold outer CV for baseline linear models (intercept, full OLS)...")

  # Intercept-only model: shares ~ 1 -------------------------------------------
  intercept_recipe <- recipes::recipe(shares ~ 1, data = train_data)

  intercept_results <- compute_outer_mse(
    recipe_obj = intercept_recipe,
    model_spec = lm_spec,
    resamples = outer_folds,
    model_label = "intercept"
  )

  # Full OLS model: shares ~ . -------------------------------------------------
  full_ols_recipe <- recipes::recipe(shares ~ ., data = train_data)

  full_ols_results <- compute_outer_mse(
    recipe_obj = full_ols_recipe,
    model_spec = lm_spec,
    resamples = outer_folds,
    model_label = "full_ols"
  )

  # Ridge regression via nested CV --------------------------------------------
  message("Running nested CV for ridge regression on same outer folds...")

  compute_ridge_outer_mse <- function(split) {
    outer_train <- rsample::analysis(split)
    outer_valid <- rsample::assessment(split)

    # Inner folds on outer training data
    inner_folds <- rsample::vfold_cv(outer_train, v = N_FOLDS_INNER)

    # Ridge recipe with standardized predictors (outcome not normalized)
    ridge_recipe <- recipes::recipe(shares ~ ., data = outer_train) %>%
      recipes::step_normalize(recipes::all_numeric_predictors())

    ridge_wf <- workflows::workflow() %>%
      workflows::add_model(ridge_spec) %>%
      workflows::add_recipe(ridge_recipe)

    ridge_tuned <- tune::tune_grid(
      ridge_wf,
      resamples = inner_folds,
      grid = lambda_grid,
      # Use RMSE for tuning; argmin is identical to MSE
      metrics = yardstick::metric_set(yardstick::rmse),
      control = tune::control_grid(
        save_pred = FALSE,
        verbose = FALSE
      )
    )

    best_params <- tune::select_best(ridge_tuned, metric = "rmse")

    final_ridge_wf <- tune::finalize_workflow(ridge_wf, best_params)

    final_fit <- workflows::fit(final_ridge_wf, data = outer_train)

    preds <- predict(final_fit, new_data = outer_valid)

    # Compute outer-fold MSE directly
    mean((outer_valid$shares - preds$.pred)^2, na.rm = TRUE)
  }

  ridge_outer_mse_values <- purrr::map_dbl(outer_folds$splits, compute_ridge_outer_mse)

  ridge_results <- tibble::tibble(
    model = "ridge",
    mean_outer_mse = mean(ridge_outer_mse_values),
    sd_outer_mse = stats::sd(ridge_outer_mse_values)
  )

  # Lasso regression via nested CV --------------------------------------------
  message("Running nested CV for lasso regression on same outer folds...")

  compute_lasso_outer_mse <- function(split) {
    outer_train <- rsample::analysis(split)
    outer_valid <- rsample::assessment(split)

    # Inner folds on outer training data
    inner_folds <- rsample::vfold_cv(outer_train, v = N_FOLDS_INNER)

    # Lasso recipe with standardized predictors (outcome not normalized)
    lasso_recipe <- recipes::recipe(shares ~ ., data = outer_train) %>%
      recipes::step_normalize(recipes::all_numeric_predictors())

    lasso_wf <- workflows::workflow() %>%
      workflows::add_model(lasso_spec) %>%
      workflows::add_recipe(lasso_recipe)

    lasso_tuned <- tune::tune_grid(
      lasso_wf,
      resamples = inner_folds,
      grid = lambda_grid,
      # Use RMSE for tuning; argmin is identical to MSE
      metrics = yardstick::metric_set(yardstick::rmse),
      control = tune::control_grid(
        save_pred = FALSE,
        verbose = FALSE
      )
    )

    best_params <- tune::select_best(lasso_tuned, metric = "rmse")

    final_lasso_wf <- tune::finalize_workflow(lasso_wf, best_params)

    final_fit <- workflows::fit(final_lasso_wf, data = outer_train)

    preds <- predict(final_fit, new_data = outer_valid)

    # Compute outer-fold MSE directly
    mean((outer_valid$shares - preds$.pred)^2, na.rm = TRUE)
  }

  lasso_outer_mse_values <- purrr::map_dbl(outer_folds$splits, compute_lasso_outer_mse)

  lasso_results <- tibble::tibble(
    model = "lasso",
    mean_outer_mse = mean(lasso_outer_mse_values),
    sd_outer_mse = stats::sd(lasso_outer_mse_values)
  )

  # Poly-2 ridge on lasso-selected subset via nested CV ------------------------
  message("Running nested CV for poly2 ridge on lasso-selected subset...")

  compute_poly2_ridge_outer_mse <- function(split) {
    outer_train <- rsample::analysis(split)
    outer_valid <- rsample::assessment(split)

    inner_folds <- rsample::vfold_cv(outer_train, v = N_FOLDS_INNER)

    # Base recipe:
    # - If lasso selected any predictors, use them in the formula.
    # - If none selected, fall back to an intercept-only recipe.
    if (length(poly_vars) > 0L) {
      poly_recipe <- recipes::recipe(
        stats::reformulate(poly_vars, response = "shares"),
        data = outer_train
      )

      # Only build polynomial terms for predictors with enough unique values
      vars_with_enough_unique <- poly_vars[
        vapply(
          poly_vars,
          function(v) dplyr::n_distinct(outer_train[[v]]) > 2L,
          logical(1L)
        )
      ]

      if (length(vars_with_enough_unique) > 0L) {
        poly_recipe <- poly_recipe %>%
          recipes::step_poly(dplyr::all_of(vars_with_enough_unique), degree = 2)
      }
    } else {
      poly_recipe <- recipes::recipe(shares ~ 1, data = outer_train)
    }

    poly_recipe <- poly_recipe %>%
      recipes::step_normalize(recipes::all_numeric_predictors())

    poly_wf <- workflows::workflow() %>%
      workflows::add_model(poly_ridge_spec) %>%
      workflows::add_recipe(poly_recipe)

    poly_tuned <- tune::tune_grid(
      poly_wf,
      resamples = inner_folds,
      grid = lambda_grid,
      metrics = yardstick::metric_set(yardstick::rmse),
      control = tune::control_grid(
        save_pred = FALSE,
        verbose = FALSE
      )
    )

    best_params <- tune::select_best(poly_tuned, metric = "rmse")

    final_poly_wf <- tune::finalize_workflow(poly_wf, best_params)

    final_fit <- workflows::fit(final_poly_wf, data = outer_train)

    preds <- predict(final_fit, new_data = outer_valid)

    mean((outer_valid$shares - preds$.pred)^2, na.rm = TRUE)
  }

  poly2_outer_mse_values <- purrr::map_dbl(outer_folds$splits, compute_poly2_ridge_outer_mse)

  poly2_results <- tibble::tibble(
    model = "poly2_ridge_lasso_subset",
    mean_outer_mse = mean(poly2_outer_mse_values),
    sd_outer_mse = stats::sd(poly2_outer_mse_values)
  )

  # Poly-3 ridge on lasso-selected subset via nested CV ------------------------
  message("Running nested CV for poly3 ridge on lasso-selected subset...")

  compute_poly3_ridge_outer_mse <- function(split) {
    outer_train <- rsample::analysis(split)
    outer_valid <- rsample::assessment(split)

    inner_folds <- rsample::vfold_cv(outer_train, v = N_FOLDS_INNER)

    # Base recipe:
    # - If lasso selected any predictors, use them in the formula.
    # - If none selected, fall back to an intercept-only recipe.
    if (length(poly_vars) > 0L) {
      poly3_recipe <- recipes::recipe(
        stats::reformulate(poly_vars, response = "shares"),
        data = outer_train
      )

      # Only build polynomial terms for predictors with enough unique values
      vars_with_enough_unique3 <- poly_vars[
        vapply(
          poly_vars,
          function(v) dplyr::n_distinct(outer_train[[v]]) > 3L,
          logical(1L)
        )
      ]

      if (length(vars_with_enough_unique3) > 0L) {
        poly3_recipe <- poly3_recipe %>%
          recipes::step_poly(dplyr::all_of(vars_with_enough_unique3), degree = 3)
      }
    } else {
      poly3_recipe <- recipes::recipe(shares ~ 1, data = outer_train)
    }

    poly3_recipe <- poly3_recipe %>%
      recipes::step_normalize(recipes::all_numeric_predictors())

    poly3_wf <- workflows::workflow() %>%
      workflows::add_model(poly_ridge_spec) %>%
      workflows::add_recipe(poly3_recipe)

    poly3_tuned <- tune::tune_grid(
      poly3_wf,
      resamples = inner_folds,
      grid = lambda_grid,
      metrics = yardstick::metric_set(yardstick::rmse),
      control = tune::control_grid(
        save_pred = FALSE,
        verbose = FALSE
      )
    )

    best_params3 <- tune::select_best(poly3_tuned, metric = "rmse")

    final_poly3_wf <- tune::finalize_workflow(poly3_wf, best_params3)

    final_fit3 <- workflows::fit(final_poly3_wf, data = outer_train)

    preds3 <- predict(final_fit3, new_data = outer_valid)

    mean((outer_valid$shares - preds3$.pred)^2, na.rm = TRUE)
  }

  poly3_outer_mse_values <- purrr::map_dbl(outer_folds$splits, compute_poly3_ridge_outer_mse)

  poly3_results <- tibble::tibble(
    model = "poly3_ridge_lasso_subset",
    mean_outer_mse = mean(poly3_outer_mse_values),
    sd_outer_mse = stats::sd(poly3_outer_mse_values)
  )

  # Interaction ridge on lasso-selected subset via nested CV -------------------
  message("Running nested CV for interaction ridge on lasso-selected subset...")

  compute_interaction_ridge_outer_mse <- function(split) {
    outer_train <- rsample::analysis(split)
    outer_valid <- rsample::assessment(split)

    inner_folds <- rsample::vfold_cv(outer_train, v = N_FOLDS_INNER)

    # Base recipe:
    # - If lasso selected any predictors, use them in the formula.
    # - If none selected, fall back to an intercept-only recipe.
    if (length(poly_vars) > 0L) {
      inter_recipe <- recipes::recipe(
        stats::reformulate(poly_vars, response = "shares"),
        data = outer_train
      )

      # Add pairwise interactions only if at least two predictors
      if (length(poly_vars) >= 2L) {
        inter_recipe <- inter_recipe %>%
          recipes::step_interact(~ dplyr::all_of(poly_vars):dplyr::all_of(poly_vars))
      }
    } else {
      inter_recipe <- recipes::recipe(shares ~ 1, data = outer_train)
    }

    inter_recipe <- inter_recipe %>%
      recipes::step_normalize(recipes::all_numeric_predictors())

    inter_wf <- workflows::workflow() %>%
      workflows::add_model(poly_ridge_spec) %>%
      workflows::add_recipe(inter_recipe)

    inter_tuned <- tune::tune_grid(
      inter_wf,
      resamples = inner_folds,
      grid = lambda_grid,
      metrics = yardstick::metric_set(yardstick::rmse),
      control = tune::control_grid(
        save_pred = FALSE,
        verbose = FALSE
      )
    )

    best_params_int <- tune::select_best(inter_tuned, metric = "rmse")

    final_inter_wf <- tune::finalize_workflow(inter_wf, best_params_int)

    final_fit_int <- workflows::fit(final_inter_wf, data = outer_train)

    preds_int <- predict(final_fit_int, new_data = outer_valid)

    mean((outer_valid$shares - preds_int$.pred)^2, na.rm = TRUE)
  }

  interaction_outer_mse_values <- purrr::map_dbl(outer_folds$splits, compute_interaction_ridge_outer_mse)

  interaction_results <- tibble::tibble(
    model = "interaction_ridge_lasso_subset",
    mean_outer_mse = mean(interaction_outer_mse_values),
    sd_outer_mse = stats::sd(interaction_outer_mse_values)
  )

  # Combine and save per-seed results ------------------------------------------
  model_comparison <- dplyr::bind_rows(
    intercept_results,
    full_ols_results,
    ridge_results,
    lasso_results,
    poly2_results,
    poly3_results,
    interaction_results
  )

  output_path <- file.path(DIR_ASSESSMENT, "model_comparison.csv")
  readr::write_csv(model_comparison, output_path)

  message("Saved model comparison results to ", output_path, " for seed = ", seed_value)

  model_comparison %>%
    dplyr::mutate(seed = seed_value)
}

robustness_results <- purrr::map_dfr(
  SEEDS,
  run_model_comparison
)

readr::write_csv(
  robustness_results,
  file.path(DIR_ASSESSMENT, "seed_robustness.csv")
)

message("Saved robustness results (across seeds) to ", file.path(DIR_ASSESSMENT, "seed_robustness.csv"))

