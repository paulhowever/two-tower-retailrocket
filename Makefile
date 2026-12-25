.DEFAULT_GOAL := help
SHELL := /bin/bash
RUN := uv run --no-sync

.PHONY: help setup data baselines tune train index eval v2 v2-eval docs notebooks serve test lint format smoke docker-build clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-16s\033[0m %s\n", $$1, $$2}'

setup: ## Install package (editable) + dev deps + pre-commit hooks
	uv sync --extra dev --extra data
	$(RUN) pre-commit install

data: ## Download RetailRocket, cut sessions, build the tuning and final folds
	$(RUN) python scripts/prepare_data.py

baselines: ## Choose the parameters of popularity, co-visitation and ALS on the tuning fold
	$(RUN) python scripts/run_baselines.py

tune: ## Choose the two-tower configuration on the tuning fold
	$(RUN) python scripts/tune.py

train: tune ## Tune, then refit the chosen two-tower configuration on train + val (3 seeds)
	$(RUN) python scripts/train.py

index: ## Build a FAISS index from each trained item tower
	$(RUN) python scripts/build_index.py

eval: ## Score every model once on the test period, write the report tables, refresh the docs
	$(RUN) python scripts/evaluate.py
	$(RUN) python scripts/compare_slices.py
	$(RUN) python scripts/render_docs.py

v2: ## Version 2: search on the tuning fold, choice, refit with 3 seeds (needs baselines)
	$(RUN) python scripts/v2_diagnose.py
	$(RUN) python scripts/search.py
	$(RUN) python scripts/v2_choose.py
	$(RUN) python scripts/v2_train.py
	$(RUN) python scripts/v2_index.py

v2-eval: ## Second reading of the test period (needs the first one and `make v2`), refresh the docs
	$(RUN) python scripts/v2_evaluate.py
	$(RUN) python scripts/render_docs.py

docs: ## Rewrite the generated blocks of README.md and docs/results.md from the report tables
	$(RUN) python scripts/render_docs.py

notebooks: ## Execute both notebooks into artifacts/ (needs `make eval`)
	$(RUN) papermill --cwd notebooks notebooks/01_eda.ipynb artifacts/01_eda.out.ipynb
	$(RUN) papermill --cwd notebooks notebooks/02_error_analysis.ipynb artifacts/02_error_analysis.out.ipynb

serve: ## Export the query tower and launch the FastAPI retrieval service
	$(RUN) python scripts/export_serving.py
	$(RUN) uvicorn twotower.serving.app:app --host 127.0.0.1 --port 8000

SMOKE := data=synthetic tuning=smoke search=smoke training=cpu_smoke device=cpu mlflow.enabled=false
smoke: ## Every stage on a small synthetic set (no Kaggle account needed), used by CI
	$(RUN) python scripts/prepare_data.py $(SMOKE)
	$(RUN) python scripts/run_baselines.py $(SMOKE)
	$(RUN) python scripts/tune.py $(SMOKE)
	$(RUN) python scripts/v2_diagnose.py $(SMOKE)
	$(RUN) python scripts/search.py $(SMOKE)
	$(RUN) python scripts/train.py $(SMOKE)
	$(RUN) python scripts/build_index.py $(SMOKE)
	$(RUN) python scripts/evaluate.py $(SMOKE)
	$(RUN) python scripts/compare_slices.py $(SMOKE)
	$(RUN) python scripts/v2_choose.py $(SMOKE)
	$(RUN) python scripts/v2_train.py $(SMOKE)
	$(RUN) python scripts/v2_index.py $(SMOKE)
	$(RUN) python scripts/v2_evaluate.py $(SMOKE)

test: ## Run the test suite with coverage
	$(RUN) pytest

lint: ## Lint + format check
	$(RUN) ruff check .
	$(RUN) ruff format --check .

format: ## Auto-format the codebase
	$(RUN) ruff check --fix .
	$(RUN) ruff format .

docker-build: ## Build the CPU serving image
	docker build -f docker/Dockerfile -t two-tower-retailrocket:latest .

clean: ## Remove caches and generated artifacts (keeps raw data)
	rm -rf .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage coverage.xml
	find . -type d -name __pycache__ -exec rm -rf {} +
