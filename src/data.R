# src/data.R
# ------------------------------------------------------------------------------
# Data helpers: load train/test
# Source after setup.R (and thus config).
# ------------------------------------------------------------------------------

load_train_data <- function() {
  readr::read_csv(PATH_TRAIN, show_col_types = FALSE) %>%
    dplyr::select(-url)
}

load_test_data <- function() {
  readr::read_csv(PATH_TEST, show_col_types = FALSE) %>%
    dplyr::select(-url)
}