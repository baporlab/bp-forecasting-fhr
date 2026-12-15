# Reproduce the external validation of the FHR model on VitalDB.
#   make setup   create the environment (uv)
#   make test    unit tests (no data needed, < 1 min)
#   make smoke   whole pipeline on the first 30 candidate cases (a few minutes)
#   make all     whole pipeline on the full cohort

PY = uv run python -m fhr
JOBS ?= 8
DEVICE ?= auto

.PHONY: setup test smoke all cohort preprocess score evaluate compare clean

setup:
	uv sync

test:
	uv run pytest -q

smoke:
	$(PY) cohort
	$(PY) preprocess --limit 30 --jobs $(JOBS)
	$(PY) score --device $(DEVICE)
	$(PY) evaluate --jobs $(JOBS)

all: cohort preprocess score evaluate compare

cohort:
	$(PY) cohort
preprocess:
	$(PY) preprocess --jobs $(JOBS)
score:
	$(PY) score --device $(DEVICE)
evaluate:
	$(PY) evaluate --jobs $(JOBS)
compare:
	$(PY) compare

clean:
	rm -rf data outputs
