.DEFAULT_GOAL := help
.PHONY: help install lock lock-check lint format typecheck test demo benchmark market-benchmark benchmark-fast performance performance-fast performance-market demo-data monitoring-report serve docs-build docs-serve clean run-precommit

# Pick the interpreter automatically, but honor an explicit override.
# On Windows the virtualenv lives at .venv/Scripts/python.exe; on POSIX it is
# .venv/bin/python. When neither exists (e.g. a system install) we fall back to
# `python` so the targets still work. Hardcoding a version such as python3.12
# broke `make` on machines where that exact interpreter is not on PATH.
ifeq ($(OS),Windows_NT)
    VENV_PYTHON := .venv/Scripts/python.exe
else
    VENV_PYTHON := .venv/bin/python
endif

ifneq (,$(wildcard $(VENV_PYTHON)))
    PYTHON ?= $(VENV_PYTHON)
else
    PYTHON ?= python
endif
PIP ?= $(PYTHON) -m pip

help: ## Show this help message.
	@echo "ForecastForge developer commands:"
	@echo ""
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

install: ## Install the package with development dependencies (editable).
	$(PIP) install --upgrade pip
	$(PIP) install -e ".[dev,docs]"
	pre-commit install

lock: ## Refresh uv.lock after changing dependencies (needs uv).
	uv lock

lock-check: ## Fail if uv.lock is out of date with pyproject.toml (needs uv).
	uv lock --check

lint: ## Run Ruff lint checks (no changes applied).
	$(PYTHON) -m ruff check .

format: ## Auto-format code with Ruff (rewrites files).
	$(PYTHON) -m ruff format .
	$(PYTHON) -m ruff check . --fix

typecheck: ## Run MyPy static type checks in strict mode.
	$(PYTHON) -m mypy src

test: ## Run the pytest suite with coverage.
	$(PYTHON) -m pytest

demo: ## Run the end-to-end offline demo through the CLI (writes data/demo/).
	@set -e; mkdir -p data/demo; \
	$(PYTHON) -m forecastforge.cli info; \
	$(PYTHON) -m forecastforge.cli generate --symbol SPY --seed 2024 --length 504 \
		--output data/demo/spy.csv; \
	$(PYTHON) -m forecastforge.cli validate data/demo/spy.csv; \
	$(PYTHON) -m forecastforge.cli features data/demo/spy.csv; \
	$(PYTHON) -m forecastforge.cli backtest data/demo/spy.csv --horizon 5 --initial-train 252 \
		--step 5 --gap 1 --models naive,seasonal_naive,drift; \
	$(PYTHON) -m forecastforge.cli forecast data/demo/spy.csv --horizon 5 --models naive,drift \
		--output data/demo/forecast.csv; \
	echo "demo artifacts are in data/demo/"

benchmark: ## Run the offline model benchmark and refresh docs/assets (needs [models,viz]).
	$(PYTHON) -m forecastforge.evaluation.benchmark

market-benchmark: ## Run the real-market benchmark on Yahoo Finance closes (needs [data,models,viz] and network).
	$(PYTHON) -m forecastforge.evaluation.market_benchmark --symbols SPY QQQ GLD

benchmark-fast: ## Reduced benchmark for CI smoke checks (1 seed, short series, no plot).
	$(PYTHON) -m forecastforge.evaluation.benchmark --fast --no-plot

performance: ## Run the scaling measurements and refresh docs/performance.md (needs [viz]).
	$(PYTHON) -m forecastforge.evaluation.scaling

performance-fast: ## Reduced scaling run for CI smoke checks (small sizes, no plot).
	$(PYTHON) -m forecastforge.evaluation.scaling --fast --no-plot --output-dir docs

demo-data: ## Regenerate the interactive demo snapshot and page (docs/demo.md).
	$(PYTHON) -m forecastforge.evaluation.demo

performance-market: ## Run the scaling measurements over real market closes (needs [data,models,viz] and network).
	$(PYTHON) -m forecastforge.evaluation.market_scaling

monitoring-report: ## Run the ADR 0003 batch drift + performance reports (writes reports/monitoring/).
	$(PYTHON) -m pipelines.monitoring_report --out reports/monitoring

serve: ## Run the stateless HTTP serving API locally (needs [serving]).
	$(PYTHON) -m uvicorn forecastforge.serving.app:app --host 127.0.0.1 --port 8000

docs-build: ## Build the documentation site into site/ (needs .[docs]).
	$(PYTHON) -m mkdocs build --strict --site-dir site

docs-serve: ## Serve the documentation site locally at 127.0.0.1:8000.
	$(PYTHON) -m mkdocs serve

clean: ## Remove caches, build artifacts, and coverage output.
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage coverage.xml htmlcov
	rm -rf build dist *.egg-info
	find . -type d -name "__pycache__" -not -path "./.venv/*" -exec rm -rf {} +

run-precommit: ## Run all pre-commit hooks against the entire repository.
	pre-commit run --all-files
