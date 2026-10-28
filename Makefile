.PHONY: ingest search eval serve test lint report type-check

PYTHON ?= uv run python

ingest:
	$(PYTHON) -m docspilot.ingest.cli --source $(SOURCE) --strategy $(STRATEGY)

search:
	$(PYTHON) -m docspilot.cli search "$(QUERY)"

eval:
	@echo "Not implemented until M4 (evaluation suite)."

serve:
	$(PYTHON) -m uvicorn docspilot.api.app:app --host 0.0.0.0 --port 8000

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

type-check:
	$(PYTHON) -m mypy src/

report:
	@echo "Not implemented until M4 (evaluation reports)."

