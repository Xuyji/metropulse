# All targets go through uv so the locked environment is always used.
# PROFILE selects configs/profiles/<PROFILE>.yaml (small | pilot | study).
PROFILE ?= $(or $(METROPULSE_PROFILE),small)
export METROPULSE_PROFILE := $(PROFILE)

.PHONY: help install lock lint format typecheck test test-offline check scan bench up-dev config sources ingest warehouse reliability pipeline serving api app openapi up down clean

help:
	@echo "install    sync locked env (core + dev)"
	@echo "lock       re-resolve uv.lock for all extras"
	@echo "lint       ruff lint + format check"
	@echo "format     ruff autofix + format"
	@echo "typecheck  mypy --strict"
	@echo "test       pytest (includes network smoke tests)"
	@echo "test-offline  pytest without network tests"
	@echo "check      lint + typecheck + test-offline"
	@echo "scan       dependency vulnerabilities (pip-audit) + secrets (detect-secrets)"
	@echo "bench      local benchmarks -> reports/generated/benchmarks/<timestamp>/"
	@echo "config     print resolved config for PROFILE=$(PROFILE)"
	@echo "sources    list planned TLC files for PROFILE=$(PROFILE)"
	@echo "pipeline   ingest + warehouse + reliability for PROFILE=$(PROFILE)"
	@echo "serving    build app artifacts (data/serving/$(PROFILE))"
	@echo "api / app  run the API (:8000) / Streamlit app (:8501) locally"
	@echo "up / down  docker compose up / down (needs built artifacts)"

install:
	uv sync --extra ml --extra tracking --extra opt --extra api --extra app --extra geo

lock:
	uv lock

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

typecheck:
	uv run mypy

test:
	uv run pytest

test-offline:
	uv run pytest -m "not network"

check: lint typecheck test-offline

scan:
	uv export --locked --all-extras --no-dev --no-emit-project --no-hashes -q > .requirements-audit.txt
	uvx pip-audit==2.9.0 -r .requirements-audit.txt --disable-pip --no-deps --progress-spinner off
	git ls-files -z | xargs -0 uvx detect-secrets==1.5.0 scan --disable-plugin HexHighEntropyString

bench:
	uv run python benchmarks/run.py

config:
	uv run metropulse config

sources:
	uv run metropulse sources

ingest:
	uv run metropulse ingest

warehouse:
	uv run metropulse warehouse

reliability:
	uv run metropulse reliability

pipeline: ingest warehouse reliability

serving:
	uv run metropulse serving

api:
	uv run uvicorn metropulse.api.main:app --port 8000

app:
	uv run streamlit run app/main.py --server.port 8501

openapi:
	uv run python -c "import json; from metropulse.api.main import app; open('docs/openapi.json','w',encoding='utf-8').write(json.dumps(app.openapi(), indent=2))"

up:
	docker compose up --build

up-dev:
	docker compose -f docker-compose.yml -f docker-compose.dev.yml up --build

down:
	docker compose down

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov build dist
