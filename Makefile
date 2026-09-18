# DocRAG — GNU Make targets. Windows users without make: use .\make.ps1 <target>.
UV ?= uv
RUN := $(UV) run
ARM ?=
LIMIT ?=
ARMFLAG := $(if $(ARM),--arm $(ARM),)
LIMITFLAG := $(if $(LIMIT),--limit $(LIMIT),)

.PHONY: setup acquire ingest index eval-candidates eval-review ablate report serve test lint docker-up docker-down env spend

setup:            ## Create venv, install pinned deps, playwright chromium, write env.json
	$(UV) sync --all-groups
	$(RUN) playwright install chromium
	$(RUN) docrag env

env:
	$(RUN) docrag env

acquire:          ## Download 10-K filings from EDGAR (LIMIT=n for smoke runs)
	$(RUN) docrag acquire $(LIMITFLAG)

ingest:           ## Parse corpus into typed elements (ARM=..., LIMIT=n)
	$(RUN) docrag ingest $(ARMFLAG) $(LIMITFLAG)

index:            ## Chunk + embed + store (ARM=..., LIMIT=n)
	$(RUN) docrag index $(ARMFLAG) $(LIMITFLAG)

eval-candidates:  ## Generate candidate Q/A pairs for human review
	$(RUN) docrag eval-candidates $(LIMITFLAG)

eval-review:      ## Human review TUI for candidates -> goldset
	$(RUN) docrag eval-review

ablate:           ## Run all ablation arms
	$(RUN) docrag ablate $(LIMITFLAG)

report:           ## Regenerate results/tables and results/figures
	$(RUN) docrag report

serve:            ## Start the API + demo on :8000
	$(RUN) docrag serve

test:             ## Run unit + integration tests with coverage
	$(RUN) pytest --cov=docrag --cov-report=term-missing

lint:             ## ruff + mypy
	$(RUN) ruff check src tests scripts
	$(RUN) ruff format --check src tests scripts
	$(RUN) mypy

fmt:
	$(RUN) ruff format src tests scripts
	$(RUN) ruff check --fix src tests scripts

spend:
	$(RUN) docrag spend

docker-up:
	docker compose up --build -d

docker-down:
	docker compose down
