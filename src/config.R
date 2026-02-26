# src/config.R
# ------------------------------------------------------------------------------
# Project configuration: paths, seeds, CV settings, tuning grids
# Sourced by src/setup.R so all scripts share the same settings.
# ------------------------------------------------------------------------------

# Reproducibility
SEED <- 372L

# Required input paths (relative to project root)
PATH_TRAIN <- file.path("data", "raw", "train.csv")
PATH_TEST  <- file.path("data", "raw", "test.csv")  # grader will add this at eval time

# Output directories
DIR_OUTPUT     <- "output"
DIR_FITS       <- file.path(DIR_OUTPUT, "fits")        # saved model objects, recipes, etc.
DIR_ASSESSMENT <- file.path(DIR_OUTPUT, "assessment")  # CV results, tables
DIR_PRED       <- file.path(DIR_OUTPUT, "pred")        # optional: test predictions

# Target / ID columns (edit if your dataset uses different names)
TARGET_COL <- "shares"

# Cross-validation (for model comparison/tuning on train.csv)
N_FOLDS_OUTER <- 5L
N_FOLDS_INNER <- 5L

# Penalized regression tuning grid for lambda (glmnet uses lambda; we tune over a grid)
# We'll generate lambda values on a log10 scale: 10^seq(LOG10_LAMBDA_MIN, LOG10_LAMBDA_MAX, length.out = N_LAMBDA)
LOG10_LAMBDA_MIN <- -5
LOG10_LAMBDA_MAX <-  2
N_LAMBDA <- 25L

# Polynomial / interaction feature settings (keep search space small & documented)
POLY_DEGREES <- c(1L, 2L)        # try linear vs quadratic (add 3 only if needed)
TOPK_INTERACT <- c(0L, 8L)       # 0 = no interactions; 8 = interactions among top 8 vars (optional strategy)
MAX_INTERACTIONS <- 50L          # safety cap if you generate pairwise interactions

# Preprocessing
STANDARDIZE <- TRUE              # important for ridge/lasso; do within-fold
LOG1P_TARGET <- FALSE            # set TRUE only if you decide to model log(1+shares)

# Printing / evaluation
MSE_DIGITS <- 2L                 # formatting for final MSE output