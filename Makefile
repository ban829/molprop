.PHONY: help install test lint fetch prepare train prioritise all clean lock

PYTHON ?= python
CONFIG ?= config/default.yaml

help:
	@echo "make install     Install the package and dev dependencies"
	@echo "make test        Run the test suite with coverage"
	@echo "make all         Run the full pipeline (fetch -> prioritise)"
	@echo "make fetch       Download raw ChEMBL data"
	@echo "make prepare     Standardise and featurise"
	@echo "make train       Train and evaluate models"
	@echo "make prioritise  Rank compounds"
	@echo "make lock        Freeze exact dependency versions"
	@echo "make clean       Remove generated data, models and results"

install:
	$(PYTHON) -m pip install -e ".[dev]"

test:
	$(PYTHON) -m pytest --cov=molprop --cov-report=term-missing

lint:
	$(PYTHON) -m ruff check src tests || true

fetch:
	$(PYTHON) -m molprop.cli --config $(CONFIG) fetch

prepare:
	$(PYTHON) -m molprop.cli --config $(CONFIG) prepare

train:
	$(PYTHON) -m molprop.cli --config $(CONFIG) train

prioritise:
	$(PYTHON) -m molprop.cli --config $(CONFIG) prioritise

all:
	$(PYTHON) -m molprop.cli --config $(CONFIG) all

lock:
	$(PYTHON) -m pip freeze > requirements.lock.txt
	@echo "Wrote requirements.lock.txt"

clean:
	rm -rf data/raw/* data/processed/* results/* models/*
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type d -name .pytest_cache -exec rm -rf {} +
	@echo "Cleaned generated artefacts (sample data kept)"
