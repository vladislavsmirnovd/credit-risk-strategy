PY := .venv/bin/python
.DEFAULT_GOAL := all

.PHONY: all venv data sample test clean sample_analysis vintages roll_rates scorecard challenger stability npv adverse_selection dashboard

VENV_STAMP := .venv/.installed

venv: $(VENV_STAMP)
# create the venv only if missing; reinstall pinned requirements whenever requirements.txt changes
$(VENV_STAMP): requirements.txt
	test -x $(PY) || python3.11 -m venv .venv || uv venv --python 3.11 .venv
	$(PY) -m pip install -r requirements.txt 2>/dev/null || VIRTUAL_ENV=.venv uv pip install -r requirements.txt
	touch $@

data: venv
	$(PY) data/download.py

sample: data
	$(PY) -m src.pipeline sample

# single stages (each needs the ones before it to have run once)
sample_analysis vintages roll_rates scorecard challenger stability npv adverse_selection dashboard: venv
	$(PY) -m src.pipeline $@

test: venv
	$(PY) -m pytest -q

all: data test
	$(PY) -m src.pipeline

clean:
	rm -rf data/processed/* report/figures/* report/tables/*
