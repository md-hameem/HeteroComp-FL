PYTHON ?= python3

.PHONY: install lint test check step0 clean

install:
	$(PYTHON) -m pip install -e ".[dev]"

lint:
	ruff check src tests scripts

test:
	PYTHONPATH=src $(PYTHON) -m unittest discover -s tests -v

check: lint test

step0:
	PYTHONPATH=src $(PYTHON) scripts/run_step0.py --config configs/step0_sanity.yaml

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache build dist src/*.egg-info
	find . -type d -name "__pycache__" -exec rm -rf {} +
