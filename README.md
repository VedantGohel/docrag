# DocRAG — Multimodal RAG over documents with tables and charts

[![ci](https://github.com/VedantGohel/docrag/actions/workflows/ci.yml/badge.svg)](https://github.com/VedantGohel/docrag/actions/workflows/ci.yml)

DocRAG answers questions over SEC 10-K filings whose answers live in prose, tables, or charts,
and ships with an ablation harness that measures which design choices actually matter.
Two retrieval pipelines are built and compared head to head, plus their fusion:

| Pipeline | What it does |
|---|---|
| **A. Parse-and-index** | Docling layout parsing → typed elements; tables as Markdown + HTML + LLM summary; charts read by a VLM into structured data tables; text chunking (4 strategies); BGE-M3 dense + BM25 hybrid with RRF; cross-encoder reranking; query transforms |
| **B. Vision-native** | Page images embedded with a late-interaction retriever (ColSmol-256M; ColQwen2.5 in the vision_colqwen arm), stored as float32 page files and searched with exact MaxSim (PROGRESS.md D63); pages passed as images to the answerer |
| **C. Fusion** | A's and B's candidate lists fused with RRF before reranking |

Every answer cites element ids that are programmatically verified against the retrieved set;
ungrounded citations are reported as a metric, never dropped.

![demo](docs/img/demo.png)
*(screenshot placeholder — captured once the real index is built)*

## Status

| Phase | State |
|---|---|
| 0 Scaffold + environment | done |
| 1 Corpus | done: 60 filings, 21 companies, 6,521 pages; manifest committed |
| 2 Naive baseline + harness | code done; real run pending API keys and the goldset |
| 3 Eval set | 259 candidates generated (Session E); review by the author in progress (`eval-review --target 150 --assist`: a pre-screen suggests, the author decides) |
| 4 Parse-and-index | layout parse of the first PDFs done (Docling, 66,352 elements), kept as the fallback; the 60 filings are re-rendered with UTF-8 (6,447 pages) and their layout v3 parse runs on a Kaggle GPU (Session 0, docs/KAGGLE.md); real enrichment next (Session E) |
| 5 Vision-native | code done; index build pending (ColSmol on CPU, document subset) |
| 6 Retrieval / fusion / generation | code done; pipeline A smoke-tested on 3 real filings with stub models |
| 7 Metrics, judge, ablations | code done; report pipeline tested on a synthetic results DB; runs pending keys + goldset |
| 8 Deployment | API + demo page done; the API serves `configs/serve.yaml` (the top_k_12 arm) by default; the Docker image is built and smoke-tested in CI (no key: stub models and the offline sample) |

Corpus numbers: `results/tables/corpus_stats.md` (`docrag corpus-stats`). API workload and
calendar: `results/tables/quota_plan.md` (`docrag quota-plan`). CPU time and disk for the
indexes: `results/tables/index_plan.md` (`docrag index-plan`). Live state of this checkout:
`docrag status`; the single next step towards the final report: `docrag next`. Decision log:
`PROGRESS.md`.

## Models and API cost

**API cost: metered on both providers, capped at $19 in total, $11 for Gemini and $8 for
Mistral.** Both providers are paid. Gemini runs on the paid tier with prepaid credit
(PROGRESS.md D38), so its roles carry Google's published prices, including a dated price
change for `gemini-3.8-flash` on 2027-01-01. Mistral bills pay-as-you-go from a $10 credit with
auto recharge off (D40); its free mode "doesn't include API access" ([usage and
limits](https://docs.mistral.ai/admin/billing-usage/usage-limits)). Its roles carry its list
prices. One spend ledger meters every call, per model family, and is merged across this laptop
and the Kaggle sessions, so `DOCRAG_SPEND_CEILING_USD` (total) and
`DOCRAG_SPEND_CEILING_BY_FAMILY_USD` (`{"google": 11, "mistral": 8}`: each provider's credit,
minus room for tax) are global. A provider's "payment required" (HTTP 402: an empty prepaid
balance, used-up credits or a spending limit) stops the run cleanly; it is never retried.
`results/tables/quota_plan.md` projects the cost per provider against these ceilings. Spend the
meter missed is added by hand as a labelled estimate (`docrag spend-estimate`): the ceilings count
it, and every spend total (`docrag status`, `docrag spend`, the quota plan, the gate, the session
summaries) marks it as an estimate. The ledger holds one: **estimated uncounted Gemini thinking
tokens, Session E: $0.34 (not console-verified)** (PROGRESS.md D46, D47). The providers' prepaid
balances remain the hard limit.

Every LLM/VLM role goes through one OpenAI-compatible client; the provider, model id,
endpoint and request details are config fields in `configs/base.yaml`.

| Role | Model | Provider | Family |
|---|---|---|---|
| answerer, table summaries, query transforms | Mistral Small (`mistral-small-2603`) | Mistral | mistral |
| generator ablation arm (`generator_alt`) | Mistral Large 4 (`mistral-large-4-0`, reasoning `low`) | Mistral | mistral |
| chart VLM | Gemini 3.8 Flash (`gemini-3.8-flash`, paid tier) | Google | google |
| question generator, judge | Gemini Flash-Lite (`gemini-3.5-flash-lite`, paid tier) | Google | google |
| embeddings, reranking, page retrieval | BGE-M3, bge-reranker-v2-m3, ColSmol-256M | local (CPU) | - |

The model ids were taken from the providers' public docs without API access and are marked
as unverified in the config; `docrag check-models` checks them against the providers' model
lists and sends one text and one image call per model. The question generator and the judge
are a different model family from the answerer, and both rules are enforced at runtime.

**Quotas.** Providers limit requests and tokens per minute, per day or per month, per model.
The limits are config fields (`models.<role>.limits`), enforced client-side across processes;
a per-minute `429` is retried after `Retry-After`, and when a model's daily quota is used up
the command stops with the reset time in IST ("rerun the same command to continue").
Finished calls are content-cached, so a rerun never repeats them, and a half-finished
evaluation run is never recorded. Google does not publish Gemini's paid Tier 1 limits (AI
Studio shows them), so the values in the config are placeholders marked `confirmed: false`
until they are checked there; see `results/tables/quota_plan.md`.

The original paid stack (Claude Haiku/Sonnet + `gpt-5-mini`) is kept unchanged in
`configs/base_paid.yaml` (`--base configs/base_paid.yaml`). The spend ceiling applies to both
stacks.

## Quickstart

```powershell
git clone https://github.com/VedantGohel/docrag.git; cd docrag
powershell -ExecutionPolicy Bypass -File scripts\bootstrap.ps1   # uv, python, deps, chromium, env.json, tests
Copy-Item .env.example .env           # fill in DOCRAG_EDGAR_USER_AGENT (your contact), MISTRAL_API_KEY, GEMINI_API_KEY
.\make.ps1 acquire -Limit 3           # smoke: 3 filings from EDGAR
.\make.ps1 ingest  -Limit 3 -Stub     # key-free layout pass (CPU only, no API calls)
.\make.ps1 ingest  -Limit 3           # enrichment (API): reuses the cached layout
.\make.ps1 index   -Limit 3           # chunk + embed + store
.\make.ps1 serve                      # http://localhost:8000  (demo UI at /)
.\make.ps1 next                       # on the full corpus: what to do next, by whom, how long
```

Linux/macOS: `make setup`, `make acquire LIMIT=3`, `make ingest STUB=1`, etc. Docker:
`docker compose up --build` starts the app and Qdrant (`QDRANT_URL` is set automatically);
without Docker, Qdrant runs in embedded local mode under `data/processed/qdrant`.

To try the API with no key and no data, `docrag sample` writes, parses and indexes three
synthetic filings with the stub models; then serve them with
`DOCRAG_STUB=1 DOCRAG_CONFIG=configs/sample.yaml docrag serve`. CI does the same inside the
Docker image on every push (`scripts/docker_smoke.sh`): the container starts, `/ready`
turns ready, Docker's healthcheck (on `/ready`) passes, and a query returns an answer with a
grounded, drawn citation. With no data or no key the API answers with the reason (503)
instead of hanging; `/health` is liveness and always answers.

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

### Re-parse with the encoding fix (on Kaggle)

The first PDFs of 54 filings were printed with the wrong character encoding (PROGRESS.md D24).
All 60 have been printed again with UTF-8 declared (`docrag acquire --rerender --redownload`;
the old PDFs are in `data/raw/_old_pdfs/`, page counts in the manifest). The layout parse of
the new PDFs (`ingest.layout_version: v3`, a new layout directory; the v2 parse
`a1c9e0bb00324b78` stays as the fallback) runs on a Kaggle GPU as **Session 0**, not on this
laptop: see [docs/KAGGLE.md](docs/KAGGLE.md). After it, `corpus-stats` should report
near-zero repaired elements (39,783 before); then `ingest.repair_mojibake` is switched off in
both base configs.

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
`.env.example`. `MISTRAL_API_KEY` and `GEMINI_API_KEY` are required for the default config;
`ANTHROPIC_API_KEY` and `OPENAI_API_KEY` only for `configs/base_paid.yaml`. The spend ceiling
(`DOCRAG_SPEND_CEILING_USD`; `.env.example` sets 19, the default without it is 25) and the
per-family ceilings (`DOCRAG_SPEND_CEILING_BY_FAMILY_USD`) are enforced across processes and
machines: the run aborts the moment one is crossed, and `docrag ablate` projects the sweep's
cost before starting. `docrag status` shows the spend per family against its ceiling. Tokens
per query are reported next to cost per query (`results/tables/systems.md`).

`DOCRAG_INDEX_DIR` moves the indexes and the embedded Qdrant store. On this machine `data/`
is on a hard disk where embedded Qdrant needs 377 ms per point against 4.5 ms on the C: SSD;
for the sweep's 13 text indexes (349,822 points) that is ~37 h of writes against ~26 min.
Point it at an SSD folder with ~8 GB free (`.env.example`; PROGRESS.md D26, D35).

Indexing is CPU-bound on a laptop: BGE-M3 embeds ~55 tokens/s on this 4-core CPU, so the
13 text indexes need ~147 h of embedding even though every chunk shared between arms is
embedded once (the content cache cuts the BGE-M3 work ~4x), plus ~20 h for the vision index.
`docrag index-plan` projects this from the parsed corpus; `results/tables/index_plan.md` has
the breakdown.

### What the API serves

`configs/serve.yaml` is the serving default: the `top_k_12` arm (pipeline A with 12 chunks
to the answerer), the best measured configuration that needs no GPU page index. Its run
hash is the `top_k_12` run's and it uses base's text index. It was chosen on the same 150 questions it was measured on (there is no held-out
set), so its measured accuracy is an optimistic estimate.
`base.yaml` and the arms are unchanged (`tests/test_serving.py` pins all 26 run ids).
`docrag serve --arm <arm>` (or `DOCRAG_ARM`; `base` for base.yaml) serves an arm and
`DOCRAG_CONFIG` an overlay file; `/config` reports which one is served. A request the
model side cannot serve gets a status and the reason: 503 (a missing key, named; a quota,
billing or spend stop), 502 (a failed call) or 504 (no answer within
`DOCRAG_ANSWER_TIMEOUT_S`, default 120 s); the demo page shows it.

## Commands

| Command | Purpose |
|---|---|
| `docrag env` | detect hardware/software profile → `results/env.json` |
| `docrag status [--json]` | read-only overview: manifest, layout parse (s/page, ETA), enrichment (real vs stub), indexes, eval set, runs, today's API usage and remaining quota per model, which API keys are set |
| `docrag next [--json]` | read-only: the single next step towards the final report (command, what it does, who does it, expected time); stops at your review and labeling steps |
| `docrag check-models` | verify the configured model ids against each provider's model list and probe one text + one image call per model (at most 10 API calls, no retries); for each model it says "usable (paid plan)", "usable on free mode", "billing required (402/403)" or "model id not found" and what to change |
| `docrag clear-stops [--model M]` | forget recorded quota stops, e.g. after enabling billing |
| `docrag spend-estimate --family F --usd X --label L` | add spend the meter missed as a labelled estimate: counted by every ceiling, marked "estimated" in every spend total; raised, never lowered |
| `docrag acquire [--limit N]` | download 10-K filings, convert to PDF, write manifest |
| `docrag acquire --rerender [--redownload]` | print the manifest's filings to PDF again with UTF-8 declared (old PDFs and page images moved aside; resumable) |
| `docrag ingest [--arm A] [--limit N] [--stub]` | render, layout-parse, enrich (figures via VLM, table summaries); `--stub` = key-free layout pass |
| `docrag index [--arm A]` | chunk, embed, store (text and/or vision index) |
| `docrag index --all-arms` | every text and vision index the 25-run sweep needs, each built once (resumable) |
| `docrag index-plan [--measure]` | CPU time and disk for all indexes from the parsed corpus; `--measure` times each embedder on this CPU → `results/tables/index_plan.{json,md}` |
| `docrag corpus-stats` | real corpus statistics from the cached layout parse → `results/tables/corpus_stats.{csv,md}` |
| `docrag quota-plan` | calls, tokens and quota days per stage under the configured free-tier limits → `results/tables/quota_plan.md` |
| `docrag eval-candidates` | propose ~260 Q/A candidates with the different-family generator |
| `docrag eval-review [--target N] [--assist]` | the author's verification TUI → `data/eval/goldset.jsonl`; `--target` verifies N questions in the planned category mix, then stops; `--assist` shows the pre-screen's recommendation, evidence and proposed edit (`data/eval/prescreen.jsonl`), and every decision is typed by the author |
| `docrag run [--arm A]` | one evaluation run → row in `results/runs.duckdb` |
| `docrag ablate [--dry-run]` | all arms, one factor at a time, with spend projection |
| `docrag judge-validate` | the author's labels vs the LLM judge → Cohen's kappa |
| `docrag chart-label` | chart ground truth → VLM hallucination rate by chart type |
| `docrag report` | regenerate `results/tables` and `results/figures` deterministically |
| `docrag serve` | FastAPI service + demo (serves `configs/serve.yaml` by default) |
| `docrag sample` | Offline sample: three synthetic filings, stub models, no key |

## Headline results

**[TBD]** — produced by `make report` after the ablation sweep. Tables are broken out by
question category (text_lookup, table_lookup, chart_reading, multi_hop, numeric_computation,
unanswerable). Judge-based numbers are reported together with the judge-validation kappa.

## Environment profile used for the committed results

Profile `cpu_api` (`results/env.json`): Windows 11, Intel i5-1035G1 (4 cores), 7.8 GB RAM,
GeForce MX330 2 GB (driver 511.69; unusable for these models, torch CPU wheels), no Docker.
Local models (BGE-M3, bge-reranker-v2-m3, ColSmol-256M) run on CPU; VLM/LLM calls go to
APIs (Mistral Small as the answerer, Mistral Large as the generator ablation arm, Gemini 3.8
Flash as chart VLM and Gemini Flash-Lite as question generator and judge, both on the paid
tier; see "Models and API cost"). The heavy CPU/GPU work runs on Kaggle (docs/KAGGLE.md).

## Limitations (honest list, updated as results come in)

* CPU-only profile: Docling uses TableFormer FAST mode; pipeline B uses ColSmol-256M rather
  than ColQwen2.x and may be restricted to a document subset (`vision.max_docs`).
* 10-K filings are chart-light: of 512 detected figures only 184 are large enough to be read
  by the chart VLM (the rest are logos and signatures), 0-12 per filing, and 9 filings have
  none. The chart-reading category rests on at most those 184 figures.
* Three companies contribute two fiscal years instead of three: WMT and META (EDGAR's `recent`
  submissions window is capped) and MCD, which filled the gap. The corpus has 60 filings from
  21 companies.
* Free tiers: the model ids and rate limits are unverified until `docrag check-models` runs
  with keys and the limits are checked in the provider consoles; free-tier prompts may be used
  by the providers for training (only public SEC filing content is sent, see the datasheet).
* Single reviewer: the goldset, the chart labels and the judge-validation labels are verified by the
  author alone. A pre-screening tool suggested decisions with evidence (`data/eval/prescreen.jsonl`);
  every final decision is the author's (PROGRESS.md D53).
* 54 of the 60 filings were first printed to PDF with a wrong character encoding, so apostrophes, quotes
  and dashes appeared garbled in their page images. The parsed text is repaired on load
  (`ingest.repair_mojibake`); the images are fixed by the re-parse above (PROGRESS.md D24, D34). Until it
  has run, pipeline B, question generation and review see the garbled images.
* Cross-document reasoning is out of scope (future work).
* The Docker image is built and smoke-tested in CI with the stub models and the offline
  sample. A container with real models, keys and the full index has not been run (no
  Docker on the development host; the real pipeline runs on Kaggle).

## Layout

```
configs/            base.yaml (Gemini paid tier + Mistral), base_paid.yaml, ablations/ (one factor each), corpus.yaml
src/docrag/         config, schemas, status, ingest/, index/, retrieve/, generate/, eval/, api/, utils/
frontend/index.html single-page demo
scripts/            bootstrap.ps1, run_ablations.py, smoke_pipeline_a.py
tests/              unit + integration (stub models, synthetic corpus)
docs/               METHODOLOGY.md, FINDINGS.md, DATASHEET.md
results/            env.json, runs.duckdb, tables/, figures/, logs/
data/eval/          candidates.jsonl (generated), goldset.jsonl (committed after review)
```
