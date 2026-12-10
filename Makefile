# DocRAG — GNU Make targets. Windows users without make: use .\make.ps1 <target>.
UV ?= uv
RUN := $(UV) run
ARM ?=
LIMIT ?=
# STUB=1: key-free pass (stub LLM/VLM, offline hash embedder). FORCE=1: redo cached work
# (CAUTION: ingest FORCE=1 re-runs the ~10 h layout parse).
STUB ?=
FORCE ?=
ARMFLAG := $(if $(ARM),--arm $(ARM),)
LIMITFLAG := $(if $(LIMIT),--limit $(LIMIT),)
STUBFLAG := $(if $(STUB),--stub,)
FORCEFLAG := $(if $(FORCE),--force,)

.PHONY: setup acquire ingest index index-all eval-candidates eval-review ablate report serve test lint docker-up docker-down env spend status next reparse

setup:            ## Create venv, install pinned deps, playwright chromium, write env.json
	$(UV) sync --all-groups
	$(RUN) playwright install chromium
	$(RUN) docrag env

env:
	$(RUN) docrag env

acquire:          ## Download 10-K filings from EDGAR (LIMIT=n for smoke runs, FORCE=1)
	$(RUN) docrag acquire $(LIMITFLAG) $(FORCEFLAG)

ingest:           ## Parse corpus into typed elements (ARM=..., LIMIT=n, STUB=1 = key-free layout pass, FORCE=1)
	$(RUN) docrag ingest $(ARMFLAG) $(LIMITFLAG) $(STUBFLAG) $(FORCEFLAG)

index:            ## Chunk + embed + store (ARM=..., LIMIT=n, STUB=1, FORCE=1)
	$(RUN) docrag index $(ARMFLAG) $(LIMITFLAG) $(STUBFLAG) $(FORCEFLAG)

eval-candidates:  ## Generate candidate Q/A pairs for human review (STUB=1)
	$(RUN) docrag eval-candidates $(LIMITFLAG) $(STUBFLAG)

eval-review:      ## Human review TUI for candidates -> goldset
	$(RUN) docrag eval-review

ablate:           ## Run all ablation arms (STUB=1)
	$(RUN) docrag ablate $(LIMITFLAG) $(STUBFLAG)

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

status:           ## Read-only overview: parse, enrichment, indexes, eval set, runs, API quota
	$(RUN) docrag status

next:             ## Read-only: print the single next step (command, who, expected time)
	$(RUN) docrag next

reparse:          ## Retired: the layout parse runs on Kaggle (docrag kaggle push 0, docs/KAGGLE.md)
	@echo "the layout parse runs on Kaggle: uv run docrag kaggle push 0 (docs/KAGGLE.md)"; exit 1

index-all:        ## Every text and vision index the 25-run sweep needs (CPU; resumable)
	$(RUN) docrag index --all-arms

docker-up:
	docker compose up --build -d

docker-down:
	docker compose down
