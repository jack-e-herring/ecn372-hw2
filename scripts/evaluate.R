suppressPackageStartupMessages({
  source(file.path("src", "setup.R"))
  source(file.path("src", "data.R"))
})

# Check if model exists, auto-train if needed -----------------------------------
model_path <- file.path(DIR_FITS, "final_model.rds")

if (!file.exists(model_path)) {
  suppressMessages({
    system("Rscript scripts/fit_final_model.R", ignore.stdout = TRUE, ignore.stderr = TRUE)
  })
  
  if (!file.exists(model_path)) {
    stop("Failed to train model. Please run: Rscript scripts/fit_final_model.R")
  }
}

# Load test data ---------------------------------------------------------------
test_data <- suppressMessages(load_test_data())

if (!"shares" %in% names(test_data)) {
  stop("Test data must contain 'shares' column")
}

# Load trained model -----------------------------------------------------------
final_model <- readRDS(model_path)

# Compute predictions ----------------------------------------------------------
preds <- suppressMessages(
  predict(final_model, new_data = test_data)
)

# Compute test MSE -------------------------------------------------------------
test_mse <- mean((test_data$shares - preds$.pred)^2, na.rm = TRUE)

# Print ONLY ONE line in required format ---------------------------------------
cat("MSE:", round(test_mse, MSE_DIGITS), "\n")
