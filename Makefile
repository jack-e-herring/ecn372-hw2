.PHONY: evaluate help

evaluate:
	@Rscript scripts/fit_final_model.R
	@Rscript scripts/evaluate.R

help:
	@echo "Available targets:"
	@echo "  evaluate  - Train final model and evaluate on test data"
