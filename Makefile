SOURCES = src

PYTHON = python3

CACHE = __pycache__ */__pycache__ .mypy_cache */.mypy_cache

PDB = PDB

RM = rm -rf

LINT = --group lint

install:
	@uv sync

run: install
	@uv run $(PYTHON) -m $(SOURCES)

debug: install
	@uv run $(PYTHON) -m $(PDB)

clean:
	@find . -path "*__pycache__" -exec rm -rf {} \;
	@find . -path ".mypy_cache" -exec rm -rf {} \;

lint:
	@uv run $(LINT) flake8 $(SOURCES)
	@uv run $(LINT) mypy $(SOURCES) --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	@uv run $(LINT) flake8 $(SOURCES)
	@uv run $(LINT) mypy $(SOURCES) --strict

.PHONY: install run debug clean lint lint-strict