.PHONY: install lint test run

install:
	pip install -r requirements.txt -r requirements-dev.txt

lint:
	ruff check .

test:
	python -m pytest -q

run:
	python -m fraudlab.run --out results
