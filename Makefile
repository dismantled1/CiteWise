.PHONY: install test lint run-ui run-api eval format typecheck

install:
	pip install -e ".[dev,eval]"
	pre-commit install

test:
	python -m pytest

lint:
	ruff check src/ tests/

format:
	ruff format src/ tests/
	ruff check --fix src/ tests/

typecheck:
	mypy src/citewise/

run-ui:
	streamlit run app/streamlit_app.py

run-api:
	uvicorn citewise.api.main:app --reload

eval:
	python -m citewise.evaluation.run_eval
