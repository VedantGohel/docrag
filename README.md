# DocRAG — Multimodal RAG over documents with tables and charts

DocRAG answers questions over SEC 10-K filings whose answers live in prose, tables, or charts,
and ships with an ablation harness that measures which design choices actually matter.
Two retrieval pipelines are built and compared head to head, plus their fusion:

| Pipeline | What it does |
|---|---|
| **A. Parse-and-index** | Docling layout parsing → typed elements; tables as Markdown + HTML + LLM summary; charts read by a VLM into structured data tables; text chunking (4 strategies); BGE-M3 dense + BM25 hybrid with RRF; cross-encoder reranking; query transforms |
| **B. Vision-native** | Page images embedded with a late-interaction retriever (ColSmol-256M on CPU, ColQwen2.5 on GPU) stored as Qdrant multivectors; pages passed as images to the VLM answerer |
| **C. Fusion** | A's and B's candidate lists fused with RRF before reranking |

Every answer cites element ids that are programmatically verified against the retrieved set;
ungrounded citations are reported as a metric, never dropped.

![demo](docs/img/demo.png)
*(screenshot placeholder — captured once the real index is built)*

## Status

| Phase | State |
|---|---|
| 0 Scaffold + environment | done |
| 1 Corpus (60 filings, 6,521 pages) | done, manifest committed |
| 2 Naive baseline + harness | code done; real run pending API keys |
| 3 Eval set | candidate generator + review CLI done; generation pending API keys; review pending human |
| 4 Parse-and-index | layout parse running on CPU (~10 h); enrichment pending API keys |
| 5 Vision-native | code done; index build pending layout parse |
| 6 Retrieval / fusion / generation | code done |
| 7 Metrics, judge, ablations | code done; runs pending keys + goldset |
| 8 Deployment | API + frontend done; Docker files written but untested (no Docker on this host) |

See `PROGRESS.md` for the decision log.

## Quickstart

```powershell
git clone <repo> docrag; cd docrag
powershell -ExecutionPolicy Bypass -File scripts\bootstrap.ps1   # uv, python, deps, chromium, env.json, tests
Copy-Item .env.example .env           # fill in MISTRAL_API_KEY and GEMINI_API_KEY (free tiers)
.\make.ps1 acquire -Limit 3           # smoke: 3 filings from EDGAR
.\make.ps1 ingest  -Limit 3 -Stub     # key-free layout pass (CPU only, no API calls)
.\make.ps1 ingest  -Limit 3           # enrichment (API): reuses the cached layout
.\make.ps1 index   -Limit 3           # chunk + embed + store
.\make.ps1 serve                      # http://localhost:8000  (demo UI at /)
```

Linux/macOS: `make setup`, `make acquire LIMIT=3`, `make ingest STUB=1`, etc. Docker:
`docker compose up --build` starts the app and Qdrant (`QDRANT_URL` is set automatically);
without Docker, Qdrant runs in embedded local mode under `data/processed/qdrant`.

### The key-free layout pass

Ingestion has two stages. `.\make.ps1 ingest -Stub` (= `uv run docrag ingest --stub`) runs
the first one without any API key: page rendering, Docling layout parsing and figure crops
for every filing, written to `data/processed/layout/<layout_signature>/`. This is the
expensive part (about 5.5 s/page, roughly 10 h for the 6,521-page corpus on a 4-core CPU).

* **Resumable.** Each filing is saved as soon as it is parsed; re-running the same command
  skips filings that are already on disk, so the pass can be stopped and restarted freely.
* **Reused by real enrichment.** `.\make.ps1 ingest` (no `-Stub`) loads the cached layout and
  only makes the API calls (figure readings, table summaries), each of which is
  content-cached. Stub-enriched output lives in a separate `parsed/<signature>-stub/`
  directory and is never mistaken for real enrichment.
* `-Force` re-does cached work, **including the layout parse**; do not pass it to `ingest`
  unless you intend to spend the CPU hours again.

Every `docrag` command also writes a plain-text UTF-8 log to
`results/logs/<command>_<YYYYmmdd-HHMMSS>.log` (same content as the console, without colour
codes), so there is no need to pipe output through `Tee-Object`.

Offline smoke of the whole pipeline (no keys, no model downloads): `uv run pytest -q`
runs a 3-document synthetic corpus through pipelines A, B and C with stub models.

## Configuration

`configs/base.yaml` defines the full pipeline. Every model name, chunk size and top-k lives
there; nothing is hardcoded in `src/`. Each `configs/ablations/*.yaml` overrides exactly one
factor and the harness refuses arms that vary more than one. A run is identified by the hash
of its resolved config (`docrag config show --arm chunking_fixed`).

Runtime settings (keys, spend ceiling, paths) come from `.env`; every key is listed in
`.env.example`. The spend ceiling (`DOCRAG_SPEND_CEILING_USD`, default 25) is enforced
across processes: the run aborts the moment it is crossed, and `docrag ablate` projects the
sweep's cost before starting.

## Commands

| Command | Purpose |
|---|---|
| `docrag env` | detect hardware/software profile → `results/env.json` |
| `docrag status [--json]` | read-only overview: manifest, layout parse (s/page, ETA), enrichment (real vs stub), indexes, eval set, runs, today's API usage and remaining quota per model, which API keys are set |
| `docrag check-models` | verify the configured model ids against each provider's model list and probe one text + one image call per model (at most 10 API calls) |
| `docrag acquire [--limit N]` | download 10-K filings, convert to PDF, write manifest |
| `docrag ingest [--arm A] [--limit N] [--stub]` | render, layout-parse, enrich (figures via VLM, table summaries); `--stub` = key-free layout pass |
| `docrag index [--arm A]` | chunk, embed, store (text and/or vision index) |
| `docrag corpus-stats` | real corpus statistics from the cached layout parse → `results/tables/corpus_stats.{csv,md}` |
| `docrag quota-plan` | calls, tokens and quota days per stage under the configured free-tier limits → `results/tables/quota_plan.md` |
| `docrag eval-candidates` | propose ~260 Q/A candidates with the different-family generator |
| `docrag eval-review` | human verification TUI → `data/eval/goldset.jsonl` |
| `docrag run [--arm A]` | one evaluation run → row in `results/runs.duckdb` |
| `docrag ablate [--dry-run]` | all arms, one factor at a time, with spend projection |
| `docrag judge-validate` | human labels vs LLM judge → Cohen's kappa |
| `docrag chart-label` | chart ground truth → VLM hallucination rate by chart type |
| `docrag report` | regenerate `results/tables` and `results/figures` deterministically |
| `docrag serve` | FastAPI service + demo |

## Headline results

**[TBD]** — produced by `make report` after the ablation sweep. Tables are broken out by
question category (text_lookup, table_lookup, chart_reading, multi_hop, numeric_computation,
unanswerable). Judge-based numbers are reported together with the judge-validation kappa.

## Environment profile used for the committed results

Profile `cpu_api` (`results/env.json`): Windows 11, Intel i5-1035G1 (4 cores), 7.8 GB RAM,
GeForce MX330 2 GB (driver 511.69; unusable for these models, torch CPU wheels), no Docker.
Local models (BGE-M3, bge-reranker-v2-m3, ColSmol-256M) run on CPU; VLM/LLM calls go to
APIs (Claude Haiku 4.5 as the default answerer, Claude Sonnet 5 as judge/chart VLM and as the
generator ablation arm, `gpt-5-mini` as the question generator).

## Limitations (honest list, updated as results come in)

* CPU-only profile: Docling uses TableFormer FAST mode; pipeline B uses ColSmol-256M rather
  than ColQwen2.x and may be restricted to a document subset (`vision.max_docs`).
* 10-K filings are chart-light; the chart-reading category depends on the ~100-200 real
  charts in the corpus, mostly stock-performance graphs and segment charts.
* Two companies (WMT, META) have only two of three fiscal years because EDGAR's `recent`
  submissions window is capped; the corpus still has 60 filings.
* Single reviewer for the goldset and the chart labels.
* 54 of the 60 filings were printed to PDF with a wrong character encoding, so apostrophes, quotes and
  dashes appear garbled in their page images (pipeline B, question generation, review). The parsed text is
  repaired on load (`ingest.repair_mojibake`); the images are fixed only by re-acquiring the filings and
  re-running the ~10 h layout parse (PROGRESS.md D24).
* Cross-document reasoning is out of scope (future work).
* Docker image not built/tested on the development host (no Docker Desktop).

## Layout

```
configs/            base.yaml + ablations/ (one factor each) + corpus.yaml
src/docrag/         config, schemas, ingest/, index/, retrieve/, generate/, eval/, api/, utils/
frontend/index.html single-page demo
scripts/            bootstrap.ps1, run_ablations.py
tests/              unit + integration (stub models, synthetic corpus)
docs/               METHODOLOGY.md, FINDINGS.md, DATASHEET.md
results/            env.json, runs.duckdb, tables/, figures/, logs/
data/eval/          candidates.jsonl (generated), goldset.jsonl (committed after review)
```
