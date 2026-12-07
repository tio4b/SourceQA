.PHONY: install install-ui lint test run-api run-ui ingest reindex chat-demo eval

PYTHON ?= python3
PIP ?= $(PYTHON) -m pip

install:
	$(PIP) install -e ".[dev]"

install-ui:
	$(PIP) install -e ".[dev,ui]"

lint:
	ruff check src tests

test:
	pytest tests

run-api:
	uvicorn sourceqa.api.app:app --reload

run-ui:
	$(PYTHON) -m streamlit run src/sourceqa/ui/streamlit_app.py

ingest:
	sourceqa ingest

reindex:
	sourceqa reindex

chat-demo:
	sourceqa chat-demo --question "$${QUESTION:-How do I enable multi-factor authentication?}"

eval:
	sourceqa eval
