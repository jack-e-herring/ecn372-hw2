## AI Usage Log

### YYYY-MM-DD — Figure X: [short description]
- Tool: [Cursor Chat / Agent / inline edit / etc.]
- Prompt: "[paste your prompt]"
- Output summary: [what the AI suggested]
- What I used: [what you actually implemented, with file names]
- Verification: [how you verified it worked]

### 2026-02-26 — src/config.R
- Tool: ChatGPT
- Prompt: Tailor this config.R code to my projects
- Output summary: It kept most of the same code you had (I pasted from lecture-10), but it added some small details like Polynomial / interaction feature settings.
- What I used: See src/config.R
- Verification: ran it in terminal

### 2026-03-01 — Baseline models (intercept and full OLS)
- Tool: Cursor Chat
- Prompt: 
"We are working inside an R prediction project with the following structure:

data/raw/train.csv exists
src/config.R defines SEED and N_FOLDS_OUTER
src/setup.R loads config, sets set.seed(SEED), loads packages, and creates output directories
src/data.R defines load_train_data()

Goal:
Create scripts/run_nested_cv.R that evaluates TWO baseline models using the SAME cross-validation folds:

1) Intercept-only model (shares ~ 1)
2) Full OLS model (shares ~ .)

Requirements:

- Begin the script with:
    source(file.path("src","setup.R"))
    source(file.path("src","data.R"))

- Load training data using load_train_data()

- Create ONE set of outer folds using:
    rsample::vfold_cv(train_data, v = N_FOLDS_OUTER)

These folds must be reused for both models so comparison is fair.

- Use tidymodels workflows.

Intercept-only model:
    recipe(shares ~ 1)

Full OLS model:
    recipe(shares ~ .)

- Use linear_reg() with engine = "lm"

- Evaluate models using fit_resamples()
- Metric must be MSE (yardstick::mse), NOT RMSE

After CV:
    • compute mean MSE across folds
    • compute standard deviation of fold MSE

Create a tibble with columns:
    model
    mean_outer_mse
    sd_outer_mse

with rows:
    intercept
    full_ols

Save results to:
    output/assessment/model_comparison.csv

Guidelines:
- Keep console output minimal (messages OK, do not print large tibbles)
- Write clean, readable code
- Structure so additional models (ridge, lasso, polynomial) can easily be added later" 
- Output summary: see run_nested_CV.R (lines 1-8)
- What I used: I used all the code it added
- Verification: I ran Rscript scripts/run_nested_cv.R and made sure it ran.

### 2026-03-01 — Added Ridge
- Tool: Cursor Chat
- Prompt: 
"We already have scripts/run_nested_cv.R that:
- sources src/setup.R and src/data.R
- loads train_data using load_train_data()
- creates one outer fold object: outer_folds <- vfold_cv(train_data, v = N_FOLDS_OUTER)
- evaluates intercept-only and full OLS using fit_resamples() with metric_set(mse)
- writes output/assessment/model_comparison.csv with model, mean_outer_mse, sd_outer_mse

Task:
Modify scripts/run_nested_cv.R to ADD Ridge regression evaluated via NESTED cross-validation using the SAME outer_folds object.

Requirements for Ridge nested CV:

1) Ridge model spec:
    ridge_spec <- linear_reg(penalty = tune(), mixture = 0) %>% set_engine("glmnet")

2) Recipe:
    recipe(shares ~ ., data = train_data) plus standardization:
    step_normalize(all_numeric_predictors())

(Do not normalize outcome.)

3) Lambda grid:
Use config parameters:
    lambda_grid <- tibble(penalty = 10^seq(LOG10_LAMBDA_MIN, LOG10_LAMBDA_MAX, length.out = N_LAMBDA))
(or use tidymodels penalty() grid if you prefer, but must be equivalent and based on config.)

4) Nested CV logic:
For each outer split in outer_folds:
   - outer_train <- analysis(split)
   - inner_folds <- vfold_cv(outer_train, v = N_FOLDS_INNER)
   - Tune ridge_spec over lambda_grid via tune_grid() using inner_folds, metric = mse
   - Select best lambda (lowest mean inner mse)
   - Fit ridge on full outer_train with best lambda
   - Predict on outer_valid <- assessment(split)
   - Compute outer MSE (yardstick::mse_vec)
Store each outer-fold MSE, then compute:
   ridge_mean_outer_mse = mean(outer_mse_values)
   ridge_sd_outer_mse   = sd(outer_mse_values)

5) Add Ridge as a new row in the same results tibble:
    model = "ridge"
    mean_outer_mse = ridge_mean_outer_mse
    sd_outer_mse = ridge_sd_outer_mse

6) Keep intercept/full_ols evaluation unchanged and keep using the SAME outer_folds for all models.

7) Keep output minimal (messages ok, no printing tibbles).

8) Continue writing output/assessment/model_comparison.csv at the end with all models included.

Please implement cleanly (you can define helper functions inside run_nested_cv.R if that reduces repetition)."
- Output summary: Added # Ridge regression via nested CV within run_nested_CV
- What I used: See # Ridge regression via nested CV section. I used the code cursor added.
- Verification: I ran Rscript scripts/run_nested_cv.R

### 2026-03-01 Added Lasso
- Tool: Cursor Chat
- Prompt: 
"Update scripts/run_nested_cv.R to add Lasso regression evaluated via nested cross-validation using the SAME outer_folds already defined.

Current script already evaluates:
- intercept-only model
- full OLS
- ridge regression via nested CV

Task:
Add Lasso regression using the same nested CV structure as ridge.

Requirements:

1) Define lasso_spec:
   linear_reg(penalty = tune(), mixture = 1) %>%
   set_engine("glmnet")

2) Use the existing lambda_grid already defined.

3) For each outer split:
   - outer_train <- analysis(split)
   - outer_valid <- assessment(split)
   - inner_folds <- vfold_cv(outer_train, v = N_FOLDS_INNER)

4) Recipe:
   shares ~ .
   with step_normalize(all_numeric_predictors())

5) Workflow:
   recipe + lasso_spec

6) Tune penalty using tune_grid() over lambda_grid on inner_folds
   (use same metric approach as ridge).

7) Select best lambda, finalize workflow, fit on outer_train.

8) Predict on outer_valid and compute outer-fold MSE manually:
   mean((outer_valid$shares - preds$.pred)^2, na.rm = TRUE)

9) Aggregate outer-fold MSE values into:
   mean_outer_mse
   sd_outer_mse

10) Add row:
    model = "lasso"

11) Bind with existing results and continue writing
    output/assessment/model_comparison.csv

Keep console output minimal and follow the same coding style used for ridge."
- Output summary: added code to run_nested_CV
- What I used: See Lasso code 
- Verification: ran Rscript scripts/run_nested_cv.R

### 2026-03-01 — New model: poly2_ridge_lasso_subset 
- Tool: Cursor Chat
- Prompt: 
"Update scripts/run_nested_cv.R to add one new model to the existing comparison:

Model name: "poly2_ridge_lasso_subset"

Current script already:
- loads train_data
- creates outer_folds <- vfold_cv(train_data, v = N_FOLDS_OUTER)
- evaluates intercept and full_ols via fit_resamples (using RMSE then squaring to MSE)
- evaluates ridge and lasso via nested CV on the same outer_folds
- writes output/assessment/model_comparison.csv with model, mean_outer_mse, sd_outer_mse

Task:
Add a polynomial degree-2 ridge model using a controlled subset of predictors selected by Lasso (on FULL train_data).

Part A: Select subset predictors from Lasso on full train_data
1) Fit a lasso model on FULL train_data using inner CV (not nested):
   - lasso_select_spec <- linear_reg(penalty = tune(), mixture = 1) %>% set_engine("glmnet")
   - recipe: shares ~ . with step_normalize(all_numeric_predictors())
   - resamples: vfold_cv(train_data, v = N_FOLDS_INNER)
   - grid: existing lambda_grid
   - tune_grid + select_best(metric = "rmse") (consistent with rest of script)
   - finalize_workflow and fit on full train_data
2) Extract nonzero coefficient predictor names (exclude intercept) from the fitted glmnet object.
   - Keep only predictors present in train_data and numeric.
   - Store them as character vector poly_vars.
   - If poly_vars is empty, set poly_vars <- character(0) and continue.

Part B: Define the polynomial ridge model (nested CV on shared outer_folds)
For each outer split in outer_folds:
1) outer_train <- analysis(split), outer_valid <- assessment(split)
2) inner_folds <- vfold_cv(outer_train, v = N_FOLDS_INNER)
3) Create a recipe on outer_train that:
   - uses only the selected predictors:
        recipe(shares ~ ., data = outer_train) %>% step_select(all_of(c("shares", poly_vars))) is acceptable
     OR build a formula shares ~ <poly_vars> programmatically (preferred if cleaner)
   - adds degree-2 polynomial terms for poly_vars:
        step_poly(all_of(poly_vars), degree = 2)
   - normalizes all numeric predictors (important for ridge):
        step_normalize(all_numeric_predictors())
4) model spec for this model is ridge:
   poly_ridge_spec <- linear_reg(penalty = tune(), mixture = 0) %>% set_engine("glmnet")
5) workflow: recipe + poly_ridge_spec
6) tune_grid on inner_folds over lambda_grid using rmse metric
7) select_best penalty, finalize_workflow, fit on outer_train
8) predict on outer_valid
9) compute outer-fold MSE manually:
     mean((outer_valid$shares - preds$.pred)^2, na.rm = TRUE)

Aggregate outer-fold MSE values -> mean and sd.

Part C: Add results row
Add a row to model_comparison:
  model = "poly2_ridge_lasso_subset"
  mean_outer_mse = ...
  sd_outer_mse = ...

Keep all existing model code unchanged except to append this row and re-write model_comparison.csv.
Keep console output minimal (messages ok, no printing large tibbles)."
- Output summary: see # Global lasso on full train data to select predictors and # Poly-2 ridge on lasso-selected subset via nested CV
- What I used: see code in run_nested_CV
- Verification: ran Rscript scripts/run_nested_cv.R

### 2026-03-01 — New model - poly3_ridge_lasso_subset
- Tool: Cursor Chat
- Prompt: 
"In scripts/run_nested_cv.R, add one additional model that mirrors the existing
"poly2_ridge_lasso_subset" pipeline exactly, but with polynomial degree 3.

- Name the new model: "poly3_ridge_lasso_subset"
- Keep the same lasso-selected predictor subset (global selection step).
- In the polynomial recipe, change step_poly(..., degree = 2) to degree = 3.
- Keep ridge tuning via nested CV exactly the same (same outer_folds, inner tuning, lambda_grid).
- Compute outer-fold MSE manually like the other nested models.
- Append this model’s mean_outer_mse and sd_outer_mse to model_comparison.csv without changing existing model code."
- Output summary: Cursor added poly3_ridge_lasso_subset code within the run_nested_CV
- What I used: see code in the respective section 
- Verification: ran Rscript scripts/run_nested_cv.R

### 2026-03-01 — New model - interaction_ridge_lasso_subset
- Tool: Cursor Chat
- Prompt: 
"Add a new model to scripts/run_nested_cv.R named
"interaction_ridge_lasso_subset".

This model should mirror the existing
"poly2_ridge_lasso_subset" pipeline except:

1. Use the same lasso-selected predictor subset.
2. Do NOT include polynomial terms.
3. Instead add pairwise interaction terms among the selected predictors:
      step_interact(~ all_of(poly_vars):all_of(poly_vars))
   or an equivalent safe interaction construction.
4. Normalize numeric predictors after interactions.
5. Use ridge regression (mixture = 0) with nested CV tuning
   over lambda_grid using the same outer_folds.
6. Compute outer-fold MSE manually exactly like the other nested models.
7. Append results to model_comparison.csv with model name
   "interaction_ridge_lasso_subset".

Keep all existing models unchanged."
- Output summary: Cursor added interaction_ridge_lasso_subset code within the run_nested_CV
- What I used: see code in the respective section 
- Verification: ran Rscript scripts/run_nested_cv.R

### 2026-03-01 — robustness - comparing models across multiple seeds. 
- Tool: Cursor Chat
- Prompt: 
Update the project to properly control randomness for cross-validation robustness testing.

We want randomness controlled ONLY inside execution scripts, not globally in src/setup.R.

---------------------------------------
PART 1 — Update src/setup.R
---------------------------------------

Locate any line that sets a global seed, such as:

    set.seed(SEED)

REMOVE this line.

Replace it with a comment:

    # NOTE:
    # Random seeds are intentionally NOT set in setup.R.
    # Individual scripts control randomness explicitly
    # to allow robustness testing across fold realizations.

Do not modify anything else in setup.R.


---------------------------------------
PART 2 — Keep config.R unchanged
---------------------------------------

Do NOT remove:

    SEED <- 372L

from src/config.R.

This remains available for scripts that want a default seed.


---------------------------------------
PART 3 — Update scripts/run_nested_cv.R
---------------------------------------

Add robustness evaluation across multiple seeds.

1) Near the top of the script define:

    SEEDS <- c(372, 111, 999, 372372, 2025)

2) Wrap the EXISTING model comparison pipeline into:

    run_model_comparison <- function(seed_value) {

        set.seed(seed_value)

        outer_folds <- rsample::vfold_cv(
            train_data,
            v = N_FOLDS_OUTER
        )

        # run ALL existing model evaluation code exactly as written
        # intercept
        # full_ols
        # ridge
        # lasso
        # poly2_ridge_lasso_subset
        # poly3_ridge_lasso_subset
        # interaction_ridge_lasso_subset

        model_comparison %>%
            dplyr::mutate(seed = seed_value)
    }

3) Run across seeds:

    robustness_results <- purrr::map_dfr(
        SEEDS,
        run_model_comparison
    )

4) Save results:

    readr::write_csv(
        robustness_results,
        file.path(DIR_ASSESSMENT, "seed_robustness.csv")
    )

5) Keep console output minimal.
6) Do NOT change model definitions or MSE logic.


---------------------------------------
EXPECTED RESULT
---------------------------------------

Running:

    Rscript scripts/run_nested_cv.R

should now create:

    output/assessment/seed_robustness.csv

containing model performance across seeds."
- Output summary: Cursor removed setting seed in setup.R and added code within the run_nested_CV directory. 
- What I used: see code in the respective sections 
- Verification: ran Rscript scripts/run_nested_cv.R

### 2026-03-01 — evaluate.R
- Tool: Cursor Chat
- Prompt: 
"Create scripts/evaluate.R that will be used by the grader.

Requirements:
- It must read test data from: data/raw/test.csv
- It must load the trained model from: output/fits/final_model.rds
  If the model file does not exist, it should run: Rscript scripts/fit_final_model.R (via system call) OR simply stop with a clear error (prefer auto-train).
- It must compute predictions on test data and compute test MSE:
    mean((truth - pred)^2)
- It must print ONLY ONE line to stdout in exactly this format:
    MSE: <number>
  where <number> is rounded to MSE_DIGITS decimals using round().
- No other printing, no tibble output, no messages.

Implementation details:
- Start with: source("src/setup.R"); source("src/data.R")
- Load test data with load_test_data() (from src/data.R); if you didn't create it, implement a small read_csv using PATH_TEST.
- Ensure the outcome column exists in test.csv ("shares") and use it as truth.
- Use predict(model, new_data = test_data)$ .pred for predictions." 
- Output summary: see evaluate.R
- What I used: see evaluate.R
- Verification: Tested using fake test data called test.csv

### 2026-03-01 — Makefile
- Tool: Cursor Chat
- Prompt: 
"Create a Makefile in the project root with a target named evaluate.

Behavior:
- Running `make evaluate` should:
  1) run `Rscript scripts/fit_final_model.R` (to ensure output/fits/final_model.rds exists)
  2) then run `Rscript scripts/evaluate.R`
- The output of `make evaluate` should be ONLY what evaluate.R prints (MSE line).
  So suppress Make's command echoing with @ prefixes.
- Include a default target help or all is optional, but evaluate is required."
- Output summary: see Makefile
- What I used: See Makefile
- Verification: tested "make evaluate" in zsh using fake test data 
