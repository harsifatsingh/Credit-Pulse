PYTHON ?= python3

.PHONY: install install-all demo test lint clean

install:
	$(PYTHON) -m pip install -e .

install-all:
	$(PYTHON) -m pip install -e ".[all]"

demo:
	$(PYTHON) -m creditpulse.cli demo --rows 6000 --artifact-dir artifacts --report-dir reports/generated

test:
	$(PYTHON) -m pytest -q

lint:
	$(PYTHON) -m ruff check src tests
	$(PYTHON) -m mypy src

clean:
	rm -rf artifacts/*.pkl artifacts/*.json artifacts/*.md data/raw/*.csv reports/generated

