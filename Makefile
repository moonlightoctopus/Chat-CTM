.PHONY: help install check-dev check-torch test coverage lint format ruff clean

# Plain GNU make (3.81 on macOS, any on Windows).  Every recipe is one command; logic lives in devtool.py.
# PYTHON is the venv interpreter when .venv exists, else the system one; override with: make test PYTHON=...
ifeq ($(OS),Windows_NT)
SYS_PYTHON ?= python
VENV_PYTHON := .venv/Scripts/python.exe
else
SYS_PYTHON ?= python3
VENV_PYTHON := .venv/bin/python
endif
ifneq ($(wildcard $(VENV_PYTHON)),)
PYTHON ?= "$(VENV_PYTHON)"
else
PYTHON ?= $(SYS_PYTHON)
endif

# line-coverage floor of make coverage: the repo-wide figure with torch 2.14.1 was 25.3%, so it can only go up (make coverage COV_MIN=0 to just see the report)
COV_MIN ?= 25

help:
	@$(SYS_PYTHON) devtool.py help

install:
	@$(SYS_PYTHON) devtool.py install

check-dev:
	@$(PYTHON) devtool.py check dev

check-torch:
	@$(PYTHON) devtool.py check torch

test: check-dev check-torch
	$(PYTHON) -m pytest

coverage: check-dev check-torch
	$(PYTHON) -m pytest --cov --cov-report=term-missing --cov-report=html --cov-fail-under=$(COV_MIN)

lint: check-dev
	$(PYTHON) -m ruff check .

format: check-dev
	$(PYTHON) -m ruff format .

ruff: check-dev
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

clean:
	@$(SYS_PYTHON) devtool.py clean
