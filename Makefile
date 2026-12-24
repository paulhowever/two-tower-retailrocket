.DEFAULT_GOAL := help
SHELL := /bin/bash
RUN := uv run --no-sync

.PHONY: help setup data baselines train index eval error-analysis serve test lint format smoke docker-build clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-16s\033[0m %s\n", $$1, $$2}'

setup: ## Install package (editable) + dev deps + pre-commit hooks
	uv sync --extra dev --extra data
	$(RUN) pre-commit install

data: ## Download RetailRocket + sessionize + build unified temporal splits
	$(RUN) python scripts/prepare_data.py

baselines: ## Fit popularity + co-visitation baselines and cache predictions
	$(RUN) python scripts/run_baselines.py

train: ## Train the two-tower model (Hydra; override with model=... training=...)
	$(RUN) python scripts/train.py

index: ## Build the FAISS retrieval index from the trained item tower
	$(RUN) python scripts/build_index.py

eval: ## Run the unified evaluation protocol over all models -> comparison table
	$(RUN) python scripts/evaluate.py

error-analysis: ## Execute the error-analysis notebook (cold start / skew / diversity)
	$(RUN) papermill notebooks/02_error_analysis.ipynb artifacts/reports/02_error_analysis.out.ipynb

serve: ## Export the query tower and launch the FastAPI retrieval service
	$(RUN) python scripts/export_serving.py
	$(RUN) uvicorn twotower.serving.app:app --host 127.0.0.1 --port 8000

smoke: ## End-to-end pipeline on tiny synthetic data (no Kaggle needed) — used by CI
	$(RUN) python scripts/prepare_data.py data=synthetic device=cpu
	$(RUN) python scripts/run_baselines.py data=synthetic device=cpu
	$(RUN) python scripts/train.py data=synthetic training=cpu_smoke device=cpu
	$(RUN) python scripts/build_index.py data=synthetic device=cpu
	$(RUN) python scripts/evaluate.py data=synthetic device=cpu

test: ## Run the test suite with coverage
	$(RUN) pytest

lint: ## Lint + format check
	$(RUN) ruff check .
	$(RUN) ruff format --check .

format: ## Auto-format the codebase
	$(RUN) ruff check --fix .
	$(RUN) ruff format .

docker-build: ## Build the CPU serving image
	docker build -f docker/Dockerfile -t twotower:latest .

clean: ## Remove caches and generated artifacts (keeps raw data)
	rm -rf .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage coverage.xml
	find . -type d -name __pycache__ -exec rm -rf {} +
