# DocRAG progress log

## Environment profile (detected 2026-09-18)

| Item | Value |
|---|---|
| OS | Windows 11 Home 10.0.26200, PowerShell + Git Bash |
| Python | 3.12.0 (system), uv 0.12.7 |
| CPU | Intel i5-1035G1, 4 cores / 8 threads, ~1.0 GHz base |
| RAM | 7.8 GB |
| GPU | GeForce MX330, 2 GB VRAM, driver 511.69 (CUDA 11.6). Not usable for ColQwen; torch CPU wheels used. |
| Docker | not installed -> Qdrant embedded local mode |
| make | not installed -> `make.ps1` mirrors the Makefile |
| Disk | 554 GB free |
| API keys | none present at start (ANTHROPIC / OPENAI / GEMINI all unset) |

Profile name: `cpu_api` (see `results/env.json`).

## Decisions

- **D1 (Phase 0)** CPU-only profile. Local models (BGE-M3, bge-reranker-v2-m3, ColSmol-256M) run on CPU;
  all VLM/LLM calls go through APIs. Pipeline B uses `vidore/colSmol-256M` (a real late-interaction
  multi-vector retriever small enough for CPU) on a reduced document subset controlled by `vision.max_docs`,
  per the spec's CPU fallback. `colqwen2.5` remains selectable in config for GPU hosts.
- **D2 (Phase 0) — SUPERSEDED by D14** (the paid stack survives unchanged as `configs/base_paid.yaml`).
  Default answerer is `claude-haiku-4-5`; the generator ablation arm uses `claude-sonnet-5`.
  Reason: the $25 ceiling with ~35 arms x 150 questions (~5k generations) rules out Opus-tier pricing.
  Every model is a config key; flipping to `claude-opus-5` is a one-line change in `configs/base.yaml`.
- **D3 (Phase 0) — SUPERSEDED by D14/D15** (question generator is now Gemini Flash-Lite; the family rule
  also covers the judge). Question generator is an OpenAI-family model via the `openai` SDK (`gpt-5-mini`
  by default; any OpenAI-compatible endpoint incl. Gemini's works via `base_url_env`).
  `assert_generator_differs_from_answerer` enforces the family split at runtime.
- **D4 (Phase 0)** EDGAR 10-K filings are HTML (iXBRL), not PDF. They are converted to PDF locally with
  Playwright/Chromium after all referenced images are downloaded (rate-limited) and rewritten to local paths,
  so Chromium never hits sec.gov. This preserves tables and the embedded chart images.
- **D5 (Phase 0)** Sectors: Technology, Healthcare, Consumer. Financials avoided because their 10-Ks run 300+ pages,
  which would make CPU-only Docling parsing infeasible in the time budget.
- **D6 (Phase 0)** Run hash = sha256 of canonical JSON of the functional config, excluding `run.name/notes/arm_kind`.
  `ablation_factor()` enforces the one-factor rule against `FACTOR_GROUPS`; tests cover every arm file.
- **D7 (Phase 0)** Bash heredocs for large files failed in this transport; large files are written with the editor
  tool instead. No effect on the repo.
- **D8 (Phase 2)** Hugging Face Hub symlinks are disabled process-wide (`HF_HUB_DISABLE_SYMLINKS=1`, set in
  `docrag/__init__.py`) and `HF_HOME` defaults to `models/hf`. Windows without Developer Mode cannot create
  symlinks and Docling's model download failed hard instead of falling back to copies.
- **D9 (Phase 2)** Docling TableFormer runs in `fast` mode for the full corpus: measured 35 s for 12 warm pages
  (~3 s/page) versus roughly double for `accurate`, i.e. ~6-8 h vs ~14 h for 6,521 pages on this CPU.
  `ingest.docling_table_mode` stays configurable; it is deliberately NOT an ablation factor.
- **D10 (Phase 2)** Ingestion is split into a cached layout stage (`data/processed/layout/<layout_signature>/`,
  CPU only, no API calls) and an enrichment stage (`data/processed/parsed/<parse_signature>/`, VLM figure
  readings + table summaries, every call content-cached). The layout parse therefore runs before any API key
  exists and is shared by every enrichment variant. Stub-enriched output goes to a `-stub` suffixed directory so
  it can never be mistaken for real enrichment.
- **D12 (Phase 5)** ColSmol-256M measured on this CPU: model load 268 s, then ~60 s/page while sharing the CPU
  with the Docling parse (expect ~30 s/page alone; 1,139 patches x 128 dims per page). The full corpus would take
  2-4 days, so pipeline B indexes an explicit document subset (`vision.doc_ids`, else the first `vision.max_docs`
  documents). Runs for pipelines B and C evaluate only questions whose gold document is in that subset, and the
  report compares A, B and C on that common question subset. The subset will be chosen after the goldset exists
  as the documents with the most verified questions, so that evaluation power is maximised; retrieval still
  runs over every page of those documents.
- **D11 (Phase 3)** Question generator = `gpt-5-mini` through the `openai` SDK (family `openai`), answerer =
  Claude (family `anthropic`); `assert_generator_differs_from_answerer()` runs at the start of candidate
  generation and every eval run. Candidates are proposed 2 per sampled page from a seeded, document-balanced,
  stratified page sample (figure / table / text pages).

- **D13 (free-tier pass, Task 1)** Every `docrag` command writes its own plain-text UTF-8 log,
  `results/logs/<command>_<YYYYmmdd-HHMMSS>.log`: log records through a plain formatter plus a mirror of
  everything printed on the shared rich console (`docrag.utils.logging.get_console()`), without colour or
  markup. Reason: PowerShell 5.1 `Tee-Object` writes UTF-16 and left `ingest_layout_full.log` with mixed
  encodings. The console output is unchanged. `make.ps1` gained `-Stub`, `-Force` and `-DryRun`
  (Makefile: `STUB=1`, `FORCE=1`, and `make -n`), passed to every command that accepts them.
- **D14 (free-tier pass, Task 2)** The project must run at $0, so `configs/base.yaml` is now a free-tier
  stack and the original paid stack moved, byte-for-byte, to `configs/base_paid.yaml` (`--base`). Roles, all
  through the `openai_compatible` provider: answerer / table_llm / transform_llm = Mistral Small; generator
  ablation arm (`generator_alt`, arm file renamed from `generator_sonnet.yaml` to `generator_alt.yaml` because
  it now resolves against both bases) = Mistral Large; chart_vlm / question_generator / judge = Gemini
  Flash-Lite. Provider differences are config fields on the model entry, not branches on provider names:
  `base_url`, `max_tokens_param`, `temperature_supported`, `structured_output` (json_schema | json_object |
  prompt, always validated locally with pydantic), `reasoning_effort`, `image_max_side`, `max_images`,
  `max_image_bytes`. Limits that are exceeded raise; nothing is silently dropped or downscaled away.
  **Model IDs are unverified placeholders** (`mistral-small-2603`, `mistral-large-latest`,
  `gemini-3.5-flash-lite`, from the public docs on 2026-11-11; no keys were available). `docrag check-models`
  verifies them against the model-list endpoints and probes one text and one image call per model
  (hard cap 10 calls). Both bases share the layout signature, so the 10 h parse serves either.
- **D15 (free-tier pass, Task 2)** New rule: the **judge** family must differ from the answerer family
  (`assert_judge_differs_from_answerer`), next to the existing generator rule; `assert_eval_families()` runs at
  the start of eval-candidates, run, ablate (every arm, before the goldset is loaded) and judge-validate.
  Consequence, left deliberately visible: `base_paid.yaml` is unchanged and its judge (Claude Sonnet) shares a
  family with its answerer (Claude Haiku), so eval stages on the paid base now stop with "Self-judging eval"
  until its judge is pointed at another family (`--set eval.judge=question_generator` passes the rule).
  Ingest, index and config commands work on both bases.
- **D16 (free-tier pass, Task 2)** Bug fix: `get_llm` cached clients per (provider, model), so roles sharing a
  model id silently shared the first role's settings (e.g. table summaries would run with the answerer's
  `max_tokens`, and in the paid stack the judge with the generator arm's thinking settings). Clients are now
  keyed by the full model config. Also fixed the question-generation prompt, which asked for
  `gold_element_hint` while the schema field is `gold_element_ids`.
- **D17 (free-tier pass, Task 3)** Per-model rate limits live in config (`models.<role>.limits`: rps, rpm, rpd,
  tpm, tpd, tpmo, daily reset time + time zone, 429 retry policy, regexes that recognise a daily / monthly
  quota error body). They are excluded from the run hash (they pace calls, they cannot change results) and
  must be identical for roles that share a model, because the quota bucket is per model (`family/model`).
  Enforcement is client-side and cross-process: one SQLite file, `data/cache/usage/usage.sqlite3`, updated in
  `BEGIN IMMEDIATE` transactions (same idea as the spend ledger). The SDK's own retries are switched off
  (`max_retries=0`) so one place decides: per-minute 429 -> wait `Retry-After` (header, else the body's hint,
  else exponential backoff), at most `max_retries` times; daily / monthly quota used up (local counter, or the
  provider's 429 body) -> stop with `<model> daily quota used; resets at <time in IST>; rerun the same command
  to continue`, exit code 3, and remember the stop until the reset so no process asks again. A `Retry-After`
  longer than `max_wait_s` is also a stop. There is no fallback: a stage uses exactly its configured model or
  it stops. The free-tier numbers in `base.yaml` are the commonly reported ones, since neither provider
  publishes them any more; every value is marked CONFIRM.
- **D18 (free-tier pass, Task 3)** Resumability relies on what already existed: every finished call is in the
  content cache, documents are saved one by one, `candidates.jsonl` and a run's DuckDB row are written only
  when the stage is complete. Tests drive each stage into a daily-quota error partway with a fake provider and
  check that nothing partial is recorded and that no provider call is made twice. Two things had to change so
  a resumed run reports honest numbers: (a) a cache hit now replays the original call's tokens, cost and
  provider latency (it used to report zeros, so the part of a run finished before a stop looked free and
  instant); actual spend and actual requests are still counted only for real calls; (b) per-question latency
  excludes time slept for rate limits and 429 backoff. So latency = pipeline time + provider time, independent
  of throttling and of how often the run was resumed.
- **D19 (free-tier pass, Task 3)** A reply that is not valid JSON for its schema is an error and is not cached
  (before, it was cached first and then failed on every rerun). A paid reply is cached before the spend
  ceiling is checked, so the call that crosses the ceiling is not lost. `judge-validate` and `chart-label`
  make no API calls (human labeling over stored results); they resume from their label files.
- **D20 (free-tier pass, Task 4)** `docrag status` is strictly read-only: it creates no directory, opens
  `results/runs.duckdb` and the usage ledger read-only, reads index state from the `meta.json` files instead
  of opening Qdrant, reads the spend total straight from the ledger's SQLite file, and is the one command that
  writes no log file (an exception to D13, because a status command that leaves files behind is not
  read-only). Layout speed is the median over filings of (gap to the previous filing's file) / pages, which
  ignores the gaps left by stopping and resuming; the ETA is shown as "if the pass is running" with the age
  of the last file, since a stopped pass and a slow one cannot be told apart from disk. API keys are reported
  as yes/no only.
- **D21 (free-tier pass, Task 4)** With every price at 0, tokens are the resource number. Each question
  records the system's own tokens (query transform + answer) and, separately, the judge's tokens (evaluation
  overhead). Runs get `input_tokens_per_query`, `output_tokens_per_query`, `tokens_per_query` and
  `judge_tokens_per_query`; `docrag report` writes `results/tables/systems.{md,csv}` with tokens per query
  next to cost per query (cost keeps its old scope: it includes the judge call). Existing result databases
  get the four new `question_results` columns through `ALTER TABLE ... ADD COLUMN IF NOT EXISTS` on connect.
  The spend ceiling is unchanged and still stops `base_paid.yaml` runs (tested with a priced model).
- **D22 (free-tier pass, Task 5)** `docrag corpus-stats` computes corpus statistics from the cached layout
  JSONs (read-only) and writes `results/tables/corpus_stats.{csv,md}`; output is deterministic. It uses the
  pipeline's own predicates (`wants_summary`, crop area vs `ingest.min_figure_area_px`), now shared helpers,
  so the statistics and the enrichment stage cannot drift apart. Totals match the layout run exactly: 66,352
  elements (text 38,623; heading 16,367; list_item 5,861; table 4,786; figure 512; footnote 72; caption 49;
  other 82). **The 3,158-call stub count was not the corpus total**: it is exactly the enrichment calls of
  the last 38 filings (128 figures + 3,030 tables), i.e. the ingest session that started after the first 22
  filings were already cached. The whole corpus needs 184 figure readings + 4,745 table summaries = 4,929
  calls, 4,865 distinct after content-cache dedup. Also corrected: the corpus has 21 companies, not 20
  (MCD joined when META and WMT each lacked one fiscal year).
- **D23 (free-tier pass, Task 6)** The quota plan is generated (`docrag quota-plan` ->
  `results/tables/quota_plan.md`), not written by hand, because it depends on limits that are still
  unconfirmed. Inputs: real corpus statistics, the arm files, `models.<role>.limits`, and a `planning:` config
  section (goldset size, judged share, vision-subset share, expected output tokens per call) that only this
  command reads and that is excluded from the run hash. `limits.confirmed: false` marks limits not yet checked
  in a console; status and the plan flag them. At the assumed limits: 3 quota days (1 for enrichment +
  question generation, 2 for the 25-run sweep). The binding constraint is the judge on Gemini (up to 1,412
  requests against 1,000/day); Mistral's monthly token quota is used to about 2.5%. The plan includes a table
  of what happens if Gemini's daily limit is lower (500/day: 4 days; 100/day: 19; 20/day: 87, i.e. change the
  judge model). Calls are upper bounds; calendar time is dominated by goldset review and CPU indexing.

## Phase log

### Phase 0 — Scaffold and environment
- [x] Environment detected and recorded (`results/env.json`)
- [x] `uv` project, 183 pinned packages, `uv.lock` committed; torch CPU index
- [x] Directory structure, `.gitignore`, `.dockerignore`, `.env.example`
- [x] `config.py` (strict pydantic, overlays, hashing, one-factor check), `schemas.py`, utils (cache/cost/logging/env)
- [x] `configs/base.yaml` + 24 ablation arm files
- [x] Makefile / make.ps1 / bootstrap.ps1 / Dockerfile / docker-compose.yml
- [x] Tests: config resolution & hash stability, spend ceiling, content cache

### Phase 1 — Corpus acquisition (done 2026-09-18)
- [x] `docrag acquire`: EDGAR ticker map -> submissions JSON -> primary 10-K document + all images,
  rate-limited to 8 req/s with a descriptive User-Agent; HTML printed to PDF by headless Chromium
- [x] 60 filings / 6,521 pages / 0.51 GB raw; manifest committed with cik, ticker, year, form, url, page count
- Sector balance: technology 20 (2,048 p), healthcare 21 (2,498 p), consumer 19 (1,975 p); years 19/21/20
- Known gap: WMT and META have only 2 of 3 fiscal years because EDGAR's `recent` block is capped at ~1,000
  filings and heavy Form-4 filers push the FY2023 10-K into the paginated archive. The round-robin filled
  the slots with the next companies (ORCL/INTC/AMD... were not needed; MCD/HD/SBUX partially). Future work:
  read `filings.files[]`.
- Full acquisition wall-clock: ~9 minutes (network + Chromium), 397 EDGAR requests.

### Layout parse of the full corpus (running in background, started 2026-09-18 21:39 local)
- `docrag ingest --stub` -> `data/processed/layout/<layout_signature>/` (Docling FAST, 200 DPI renders, figure crops)
- Measured on full filings: AAPL_2023 61 pages in 5.5 min, AAPL_2024 60 pages in 5.6 min = **~5.5 s/page**
  (front-matter-only estimate was 3 s/page; financial-statement pages are table-dense). Projected ~10 h for 6,521 pages.
- Log: `results/logs/ingest_layout_full.log`. Resumable: already-parsed documents are skipped.

### Phase 2 — Naive baseline + eval harness skeleton (code done; real run blocked on API keys)
- [x] `configs/ablations/naive_baseline.yaml`: pymupdf text dump, fixed 512-token chunks, bge-m3 dense-only top-5, no rerank
- [x] Metrics module (hand-computed fixtures), DuckDB results store, runner, ablation sweep with one-factor validation
- [x] Integration test: 3 synthetic PDFs -> ingest -> index -> pipelines A/B/C with stub LLM -> DuckDB rows
- [ ] Real baseline run over the goldset (needs goldset from Phase 3 and API keys)
- Docling smoke test: blocked by a Windows symlink privilege error in the HF hub cache (see D8)

## Open questions
- API keys are required from Phase 3 onward (and for the non-stub Phase 2 run). See the stop notice.
