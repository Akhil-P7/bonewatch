.PHONY: setup test lint audit
setup:
	pip install -r requirements.txt && pip install -e . && pre-commit install
test:
	pytest -q
lint:
	ruff check src tests
# Usage: make audit D=D-01   (after the data is in data/raw/D-01)
audit:
	python -m bonewatch.data.inventory $(D)
	python -m bonewatch.data.duplicates $(D)
