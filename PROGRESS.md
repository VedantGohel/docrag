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
- **D24 (free-tier pass, Task 7)** **Mojibake in 54 of 60 filings.** EDGAR iXBRL files are ASCII with numeric
  entities and often an `<?xml ... encoding='ASCII'?>` prolog. `localise_html` turned the entities into
  characters and saved UTF-8, but kept the prolog (or no declaration), so Chromium printed the PDFs as
  Windows-1252: every apostrophe, quote, dash, bullet and non-breaking space became 2-3 garbage characters in
  the PDF text layer, the Docling parse and the page images. 39,783 of 66,352 elements were affected (e.g.
  ABBV_2023 had 19 identical "headings" made only of garbled spaces). Two fixes, neither touching the layout
  cache: (a) `acquire.declare_utf8` removes the prolog and old charset metas and puts `<meta charset="utf-8">`
  first in `<head>`, so future acquisitions are correct; (b) `ingest/textrepair.py` undoes the damage when the
  cached layout is loaded for enrichment (`ingest.repair_mojibake: true`, part of the parse signature, not the
  layout signature): a strict pass decodes every Windows-1252 run that forms valid UTF-8, then a short table
  handles sequences the PDF text extraction altered afterwards (it turned some curly quotes into ASCII quotes
  and dropped C1 characters; each entry was matched against the source filings' character entities). After
  repair, 206 lead characters remain corpus-wide and all are legitimate accents (Nestle, Mexico, naive,
  Agencia); the 196 garbled-space-only headings become empty and drop out of chunking and section paths.
  Element ids and counts are unchanged. **Not fixed: the page images** (pipeline B pages, page images shown to
  the question generator and in `eval-review`) still show the garbled characters. Fixing them needs
  `docrag acquire --force` + a new layout parse (~10 h CPU); your call, see the README limitations.
- **D25 (free-tier pass, Task 7)** Three smaller bugs from the smoke test, each with a regression test:
  semantic chunks exceeded `chunk_tokens` by the length of the `Section: ...` prefix (21 chunks up to 554 tokens
  in 3 filings) and never split an over-long sentence: the prefix now comes out of the budget and long
  sentences are windowed. Token windows that cut through a multi-byte character left U+FFFD in 5 chunks:
  `Tokenizer.decode` now drops the partial bytes. The usage ledger fsynced every commit, which costs ~170 ms
  on this machine's D: drive (a 5400 rpm hard disk) and added 1.3 s to every API call: it now uses
  `synchronous=OFF` with an integrity check at start-up that sets a damaged ledger aside and starts a fresh one
  (the providers still enforce their quotas). Known and left as is: `fixed` windows can re-tokenize to 1-2
  tokens over the limit (12 of 8,373 chunks), which the existing tests already tolerate.
- **D26 (free-tier pass, Task 7)** `DOCRAG_INDEX_DIR` (default: `data/processed`) chooses where `index/`,
  `vision/` and the embedded `qdrant/` store live. The smoke test points it at a directory named `_smoke`
  with a marker file, which is the only thing it ever deletes, so a throwaway hash-embedder index can never be
  read as a real one. It also makes the next finding actionable: `qdrant_client`'s embedded mode commits SQLite
  once per point (`qdrant_client/local/persistence.py`), measured at 655 ms/point on D: and 5 ms/point on the
  C: SSD. One layout index for the corpus has ~30k points (~5.5 h of writes on D:), semantic ~62k (~11 h),
  and the sweep needs 13 distinct text indexes. Recommendation, not applied: set `DOCRAG_INDEX_DIR` to a
  folder on C: (27 GB free; roughly 10 KB per point) or run the Qdrant server.
- **D27 (free-tier pass, Task 8)** `docrag report` is checked end to end against a synthetic results database
  built in a temp directory (every arm file, all six categories, 12 hand-labeled charts over 6 chart types,
  judge-validation labels, the systems columns). `tests/test_report.py` reads the table and figure paths that
  `docs/FINDINGS.md` cites and asserts that each one is produced; it also pins the full file inventory, the
  category columns, the base-first order of each factor block and byte-identical output on a second run.
  Found and fixed: (a) the chart-hallucination table and figure and the judge-validation report were written
  only by `chart-label` and `judge-validate`, never by `docrag report`, and the judge labels were not stored
  in the results database at all; both now live in `results/runs.duckdb` (`chart_hallucination` gains a
  `tolerance` column, new `judge_validation` table) and `docrag report` regenerates `chart_hallucination.
  {md,csv,json}`, its figure and `judge_validation.{md,json}` from them; (b) `judge-validate` crashed with a
  KeyError when fewer than two answers had been labeled; (c) FINDINGS' Systems section did not point at
  `results/tables/systems.md` and lacked the token columns.
- **D28 (free-tier pass, Task 9)** Documentation follows the free stack: README has a models table, a
  "Models and API cost" section ($0, quotas instead of dollars, ~3 quota days at the assumed limits, unverified
  ids and limits), the real corpus numbers in the status table and corrected limitations (184 readable figures,
  21 companies, mojibake in page images). METHODOLOGY gains a models section with the reason for each choice,
  the judge-family rule next to the generator rule, and a reproduction sequence that starts with the key-free
  layout pass and `check-models`; it states that free-stack and paid-stack results are different experiments
  and must not be mixed. The DATASHEET says what is sent to the free tiers (only public 10-K content) and that
  free tiers may use it for training. `.env.example` lists MISTRAL_API_KEY and GEMINI_API_KEY as required and
  the Anthropic/OpenAI keys as optional for `base_paid.yaml`.
- **D29 (free-tier pass, branch review)** A multi-agent review of the whole branch was started on 2026-11-17
  but hit the account's usage limit: only the provider-compatibility reviewer finished. Its six findings were
  checked against the providers' documentation (one by an independent verifier agent, five through a separate
  documentation fetch), and two code leads were reproduced with failing tests before being fixed. **Not
  independently reviewed** (those agents never ran): the rate-limiter math, config/statistics/text repair, and
  docs/CLI hygiene beyond my own checks. Fixed, each with tests (`test_provider_fixes.py`,
  `test_artifact_isolation.py`):
  1. **Mistral is not free.** Its docs say free mode "doesn't include API access" and that API keys need
     billing activation (pay-as-you-go); the docs here claimed $0. The Mistral roles now carry list prices
     (Small 4 $0.15/$0.60, Large 4 $0.70/$2.10 per M tokens), so the spend ledger, the ceiling and the quota plan
     meter them: $5.71 upper bound for the planned workload. **Open decision for the owner**: keep Mistral and
     enable billing, or replace it with a provider whose free tier includes API access (the answerer must stay
     non-Google so the generator and judge family rules hold).
  2. Mistral reports exhausted credits, monthly budget or spending limit as HTTP 402: that was a traceback; it is
     now a clean `BillingStop` (`limits.billing_stop_status_codes`, exit code 3, never retried). A crossed spend
     ceiling now also exits cleanly (code 2, as `scripts/run_ablations.py` already did).
  3. Reasoning: Mistral Large 4 reasons at `high` when `reasoning_effort` is omitted and rejects `none`; under
     the 1,024-token answer budget the generator arm would have been cut off on every long answer and stopped the
     sweep. It now runs at `low` with `reasoning_reserve_tokens: 2048`, added to each request's cap (part of the
     cache key). Small 4 accepts only `none` or `high` and is sent `none`. Gemini's `low` raised thinking above
     `gemini-3.5-flash-lite`'s default `minimal`: the field is no longer sent, with a 1,024-token reserve. The
     generator arm is pinned to `mistral-large-4-0`; it now changes reasoning as well as size (METHODOLOGY).
  4. Structured-output schemas are inlined (`$defs`/`$ref`) and default-free: Gemini's docs list neither.
  5. `check-models` probes each model with its most demanding role's real call (the question generator's nested
     schema; the answer prompt under `generation.max_output_tokens`) and flags replies cut off at the cap.
  6. **Stale artifacts.** `index_signature` contained neither the enrichment (parse signature) nor the stub flag,
     so an index built by `docrag index --stub` would have been reused by real runs, with hash vectors behind
     real query embeddings, and an index would outlive a change of the enrichment models. Stub indexes now live in
     `-stub` directories and collections, and the parse signature is part of the index signature (the vision
     signature gains the text-repair flag). Stub runs were stored under the bare run hash: `docrag run --stub`
     deleted the real run's rows and made `ablate` skip the real arm. They are now keyed `<hash>-stub` and left
     out of `docrag report` unless `--include-stub`.
  Design-level, not changed: a reply that is not valid JSON for its schema (e.g. cut off) is not cached and
  aborts the run or sweep; at temperature 0 the rerun repeats it, so one persistently bad reply blocks a sweep
  until a token limit is raised. The alternative is to score such replies as failed answers.
- **D30 (free-tier pass, Task 10: publication audit, 2026-11-22)** No secrets in any commit on any branch
  (scanned the full `git log -p --all` for Google/OpenAI/Anthropic/HF/GitHub key formats, private keys and
  non-empty `*_API_KEY=`/`*_TOKEN=` assignments: 0 matches). Largest tracked files: `results/runs.duckdb`
  (1.3 MB, generated; it holds the full layout-parse ingest record and has uncommitted stub-ingest rows) and
  `uv.lock` (0.36 MB); nothing else over 200 KB. `.gitignore` covers raw filings (except the manifest),
  processed data, page images, all caches (content, spend, usage ledger and its corrupt-backups), models,
  `.env` and logs; `results/tables`, `results/figures` and `results/runs/*.json` are committed results by
  design. README has the CI badge with an `OWNER/REPO` placeholder, filled in once the repository name is
  known; no remote is configured. Note for a public repository: the commit author email and the default EDGAR
  User-Agent (`config.py`, `.env.example`) contain the author's email addresses. Minor, not changed:
  `docrag <command> --help` writes an empty command log, because the logging callback runs before Typer
  handles `--help`. Final checks: ruff check + format clean, 222 tests pass, and `mypy` (first complete run on
  this branch) found 4 errors, all in new code (unchecked `fetchone()` results and an untyped dict value in
  `status.py`, a non-narrowed `Optional` in the CLI log callback); fixed, now "no issues found in 54 source
  files".
- **D31 (publication, 2026-12-09)** AI attribution removed from all 18 commit messages on `main` and
  `free-tier-stack` (message-only rewrite: authors, dates and every commit's tree unchanged; backup bundle
  outside the repo); a local, uncommitted `commit-msg` hook strips such lines from future commits. The EDGAR
  User-Agent no longer has a default containing a personal address: `DOCRAG_EDGAR_USER_AGENT` is a required
  `.env` setting, `.env.example` ships a placeholder, and `Settings.require_edgar_user_agent()` refuses a
  missing value, the unchanged placeholder or a value without a contact email, with a message that says
  what to set. Note: the earlier default is still present in the files of older commits (first added in
  the Phase 0 commit); only rewriting file contents removes it from history.
- **D32 (publication)** `results/runs.duckdb` is no longer tracked (ignored; the local file with the full layout-
  parse ingest record is kept). It is committed deliberately once the real runs are final. CI badge and clone URL
  point at `VedantGohel/docrag`.
- **D33 (Mistral free mode)** Mistral stays the answerer; you test a free-mode key with `check-models`. For every
  model on a billable provider (config: `limits.billing_stop_status_codes` set, i.e. Mistral) it reports one of
  "usable on free mode" (a probe was served: set that model's prices to 0.0, exact roles named), "billing
  required (402/403)" (refused with 402/403, or a 429 that does not clear, as Mistral documents for Free mode's
  limit of 0: enable billing and keep the list prices, or replace the provider) or "model id not found" (with
  similar listed ids). Checks never retry (`max_retries` 0), so the 10-call cap counts real requests; after a
  refusal the image probe is skipped. The verdicts are saved to `data/cache/check_models.json` for `docrag next`.
  `docrag clear-stops` forgets recorded quota stops: a free-mode 429 records a monthly stop that would otherwise
  keep blocking calls after billing is enabled. `.env.example` sets `DOCRAG_SPEND_CEILING_USD=1`.
- **D34 (re-parse with the encoding fix, 2026-12-09)** Goldset element ids come from the layout parse, so the
  page images are fixed now, before any question is reviewed (completes D24). `ingest.layout_version` is `v3`
  in both base configs and the code default, so the new parse writes a new layout directory; the `v2` parse
  `a1c9e0bb00324b78` is never modified and stays reachable with `--set ingest.layout_version=v2` (a test pins
  its signature). `docrag acquire --rerender --redownload` re-prints the manifest's 60 filings: no
  re-selection from EDGAR, so doc ids, accessions and URLs are stable and only `n_pages` may change; per
  filing, once, the old PDF moves to `data/raw/_old_pdfs/` and the page images to `data/page_images/_old/`,
  then the HTML is fetched again (via a `.part` file), localised with `declare_utf8` and printed; a
  `rerender.json` marker (page counts before/after) makes it resumable. `ingest` refuses to start while a
  started re-render is unfinished (some filings lack the marker while `_old_pdfs/` exists), so no old PDF can
  be parsed under the new signature; a freshly acquired corpus is never blocked. `.\make.ps1 reparse` runs both
  steps (re-render, then `ingest --stub`); each command logs to `results/logs/`. **Not started here**: you run
  it overnight. **Follow-up for the next session:** `docrag corpus-stats` on the new parse should report
  near-zero repaired elements (39,783 before); at or below `planning.repair_off_max_elements` (100), set
  `ingest.repair_mojibake: false` in `configs/base.yaml` and `configs/base_paid.yaml` (now explicit in both),
  run `docrag ingest --stub` again (stub enrichment only, minutes), regenerate `corpus-stats`, `quota-plan`
  and `index-plan`, and commit the updated manifest page counts. `docrag next` checks all of this.
- **D35 (index workload, measured 2026-12-09)** Embedding speed on this CPU (i5-1035G1, 4 cores / 8 threads,
  fp32, batch 8, no index written), timed on 300 random chunks of the stub-parsed corpus (`docrag index-plan
  --measure --set ingest.layout_version=v2`; 8 warm-up texts excluded): **BGE-M3 55.2 tokens/s on chunks**
  (292 chunks, mean 221 tokens, 0.25 chunks/s, 1,170 s) and 78.3 tokens/s on sentences (mean 33 tokens);
  bge-small 882 tokens/s (4.6 chunks/s); e5-base 275 tokens/s (1.4 chunks/s). The machine was not idle
  (Windows Update servicing, VS Code), so an idle laptop should be somewhat faster. The 25 runs need 13
  distinct text indexes (12 runs share the base index) with 349,822 points. Embeddings are content-cached by
  (model, text), so each distinct text is embedded once across all arms: BGE-M3 has 68,785 distinct chunks
  (26.0M tokens) behind 289,772 BGE-M3 index points (4.2x fewer) plus 65,330 distinct sentences (2.6M tokens)
  for semantic chunking; bge-small and e5-base 22,243 chunks each. **Projected embedding CPU time: 147.4 h**
  (BGE-M3 140.0 h, e5-base 5.6 h, bge-small 1.8 h), plus 20.4 h for the vision index (1,630 pages at
  45 s/page, D12) and Qdrant writes: 36.7 h with the indexes on D: (377 ms/point) vs 26 min on C: (4.5
  ms/point). Disk: 5.1 GB text + 2.2 GB vision. Sweep texts are longer on average than the sample (parent,
  fixed, HTML tables), so the projection is more likely low than high. About a week of continuous CPU, all
  resumable (every embedding is cached as it is computed). Options that leave the study unchanged, your call:
  run it as is with `DOCRAG_INDEX_DIR` on C:, or compute the embeddings on a free GPU notebook and bring the
  content cache back (not built). Found on the way: the bge-small and e5-base arms inherited
  `embedder.max_length: 1024` and crashed on any text over 512 tokens ("size of tensor a (1024) must match
  ... (512)", reproduced here); the embedder now caps at the model's own maximum (BGE-M3's 8192 leaves 1024
  unchanged). The measuring run timed all three embedders and then failed while deleting its throwaway
  cache (a Windows file lock; fixed, and timings are now saved per embedder); its numbers were copied from
  `results/logs/index-plan_20261209-125816.log` into `index_plan.json` (field `source`) and the plan was
  recomputed from them without re-measuring. Details: `results/tables/index_plan.md`, `quota_plan.md`.
- **D36 (`docrag next`)** One read-only command prints the single next step from the current state to the final
  report: command, what it does, who does it (you / laptop / API) and the expected time, with the reason it is
  next. It reads the manifest, re-render markers, layout and parse directories, `corpus_stats.md`, the saved
  `check-models` verdicts, the limits' `confirmed` flags, the eval files, index `meta.json` files of all 25
  configs and `runs.duckdb` (read-only); it creates nothing. It stops at human steps (`.env`, model-check
  actions, confirming limits, `eval-review`, `chart-label`, choosing `vision.doc_ids` with a suggestion from
  the goldset, `judge-validate`) until they are done. Durations come from `planning.*` (measured rates where
  available, e.g. the layout pass's own s/page) and from `results/tables/quota_plan.md` / `index_plan.md`.
- **D37 (laptop as a thin client, 2026-12-10)** The overnight layout pass on the laptop never parsed a filing:
  Docling was ready after 20 min of model loading from the hard disk, then the process was paged out (7.8 GB RAM,
  ~0.7 GB free, page file on the HDD) and made no progress for 8 h until the laptop restarted. The re-render
  (step 1) had finished: 60 filings, 6,447 pages, old PDFs in `data/raw/_old_pdfs/`. Decision: the laptop
  only edits, tests narrowly, commits and drives Kaggle; every heavy step runs in Kaggle sessions (layout parse,
  enrichment, embeddings, indexes, the sweep). The GPU-offload building blocks stay: `docrag embed-export` (every
  distinct text the 13 indexes embed, keyed exactly as the content cache, semantic chunks in a second pass once
  their sentence vectors exist) and `kaggle/embed.py` / `embed.ipynb` (fp32, pinned versions and revisions,
  resumable within a time budget). Adapted: instead of importing vectors into the laptop's cache, the embedding
  session writes them into the content cache it passes on to the indexing session (chained Kaggle outputs), and
  the GPU-vs-CPU check (200 texts per model, cosine >= 0.9999) runs inside Kaggle. The text embedder now caches
  every 256 texts, so an interrupted run keeps its work, and counts cache hits vs embedded texts.
- **D38 (Gemini on the paid tier, 2026-12-10, before any real run)** Gemini billing is enabled with prepaid
  credit (about $11-12, auto top-up off). Prices from the official pricing page (read 2026-12-10, Standard tier,
  USD per 1M tokens, output incl. thinking): `gemini-3.8-flash` 0.75 in / 3.75 out through 2026-12-31, then
  1.50 / 7.50 (a dated `price_changes` entry, so the ledger uses the price of the day); `gemini-3.5-flash-lite`
  0.30 / 2.50. **chart_vlm = `gemini-3.8-flash`**, the strongest stable Flash ("our most intelligent Flash
  model"; newer than the 3.5/3.6 Flash the plan named). Reason: figure readings feed the table/chart answers and
  the chart-hallucination study, and there are only ~180 of them, so the stronger model costs little (~$0.02
  per reading at "medium" thinking, its default; "minimal" is not supported). The question generator and the
  judge stay on `gemini-3.5-flash-lite` (thousands of calls; family rule unchanged: both differ from the
  Mistral answerer). If `judge-validate` shows low agreement (kappa), re-judge with a stronger Gemini model:
  the answers are content-cached, so only judge calls are repeated. Limits: Google does not publish paid Tier 1
  per-model limits (AI Studio shows them), so rpm/tpm/rpd are placeholders with `confirmed: false`; Tier 1
  also has a $10 per 10 minutes spend limit (429, retried) and a $250/month cap. An exhausted prepaid balance
  returns HTTP 402 Payment Required: `billing_stop_status_codes: [402]` makes it a clean stop like Mistral's,
  never retried; `limits.paid: true` makes check-models report "usable (paid plan)". Spend: global ceiling
  `DOCRAG_SPEND_CEILING_USD=15` plus `DOCRAG_SPEND_CEILING_BY_FAMILY_USD={"google": 11}` inside it. The ledger now
  keeps per-origin, per-family counters (each machine or Kaggle session run increments only its own), so
  ledgers merge by maximum and both ceilings are global; `docrag status` shows the spend per family.
- **D39 (Kaggle sessions, 2026-12-10)** Every heavy step runs in private Kaggle sessions defined in
  `configs/kaggle.yaml` (docs/KAGGLE.md). The pushed notebook (`kaggle/session.py`) clones the repo at the pinned
  commit (HEAD, which must be on GitHub), runs `uv sync --frozen` (CUDA builds of the same torch/torchvision on GPU
  sessions), reads the API keys only through `kaggle_secrets.UserSecretsClient` into the process environment
  (names printed, values never), and runs `docrag.remote.runner`. Inputs: dataset `docrag-raw` (the 60 re-rendered
  PDFs and the manifest, 86 MB; a dataset that does not match the manifest at the commit is refused), dataset
  `docrag-state` (the laptop's ledgers and spend ceilings, re-versioned on every push), and earlier sessions'
  outputs via `kernel_sources` (copied in, except their ledgers). Output: `summary.json` / `summary.md` (steps,
  counts, corpus statistics, spend in total, per family and for this session) and `ledgers.json`. Ledgers: both
  the spend and the usage ledger keep counters per origin (`DOCRAG_LEDGER_ORIGIN`: `local` here, one per session
  run) and merge by maximum (`usage_imported` table for other origins' usage), so imports are idempotent, nothing
  is counted twice and both ceilings are global. `docrag kaggle push` saves without running unless `--run` (the
  secrets are attached once per notebook first); `fetch` lists sizes and downloads the summary files only
  unless `--large`, then merges the ledgers. `docrag next` now routes the layout parse to Session 0; the laptop's
  `.\make.ps1 reparse` refuses. The runner reports a spend-ceiling stop only when docrag printed it, since click
  also exits 2 on a usage error. Also fixed on the way (CI on Linux): the HTML parser there keeps
  `<?xml ... encoding='ASCII'?>` as a bogus comment, which `declare_utf8` now removes too.
- **D40 (Mistral billing on, generator arm, spend caps; 2026-12-10, before any real run)** The owner enabled
  Mistral billing: pay-as-you-go, a $10 credit, auto recharge off. `docrag check-models` (2026-12-10, 10 calls):
  `mistral-small-2603` and `mistral-large-4-0` now serve text and image probes; both Gemini models usable (paid
  plan). The Mistral roles get `limits.paid: true`; their list prices are unchanged and were re-read on
  2026-12-10 (docs.mistral.ai/inference/pricing: Small 4 0.15 in / 0.60 out, Large 4 0.70 / 2.10 per 1M tokens).
  Used-up credit, an exhausted API budget or a spending limit answers HTTP 402 (codes 2308, 2303, 2300,
  2309-2313 in Mistral's error glossary): `billing_stop_status_codes: [402]` makes it a clean stop, never retried,
  as for Gemini. **Generator arm = `mistral-large-4-0`** (Mistral Large 4, v26.10, pinned). The owner's rule:
  a Mistral Large model if the key lists one, otherwise `mistral-medium-3-5`, never `magistral` (it would also
  change the reasoning). The key now lists `mistral-large-4-0` (also `-4`, `-latest`, `-2512`) and the probes
  passed. Reason: the arm isolates the generator's size and quality. The provider, family, prompts and API are
  the same as the Small answerer's, and the reasoning effort stays `low` as configured. Medium 3.5 is deprecated
  by Mistral since 2026-10-31 anyway. **Caps:** `DOCRAG_SPEND_CEILING_USD=19` and
  `DOCRAG_SPEND_CEILING_BY_FAMILY_USD={"google": 11, "mistral": 8}` (Mistral $8 leaves room for tax on the $10
  credit; Gemini $11 is the ₹1,000 prepaid credit). The quota plan now has a cost-per-provider table against
  these ceilings. Upper bounds, with figure and table counts from the v2 layout until Session 0's v3 parse is
  fetched: google $12.56 (figure readings $6.87, questions $0.91, judge $4.79), mistral $5.71 (table summaries
  $0.60, answers $3.70 Small + $1.37 Large, transforms $0.04), total $18.27. The Gemini bound is above its $11
  ceiling. It assumes every call spends the full reasoning reserve (4,000 + 6,144 output tokens per figure
  reading); D38 estimated ~$0.02 per real reading. The ceiling stops the run cleanly in any case. Session E
  measures the real enrichment spend, and the dry-run gate (`docrag ablate --dry-run`) re-projects the sweep
  against what is left. Gemini limits stay unconfirmed placeholders until the owner reads them in AI Studio.
- **D41 (Session A design; pipeline B on all 60 filings; 2026-12-10, before any run)** Session A (Kaggle T4 x2)
  computes every embedding the sweep needs straight into the content cache, under the cache keys `embed-export`
  uses: `docrag embed-all --texts` collects the texts of the 13 text indexes exactly as the indexer chunks them,
  embeds the missing ones and repeats, because two-pass semantic chunking needs its sentence vectors before its
  chunk boundaries exist (two rounds). `embed-all --pages <embedder>` embeds every page image of the pipeline B/C
  documents. Nothing is indexed in A: Session B mounts A's output and `docrag index --all-arms` finds every vector
  cached, so it only writes the indexes (on Kaggle's SSD). That keeps A's output (cache + inherited page images)
  well under Kaggle's 20 GB. **GPU in float32 everywhere** (text and pages): a T4 has no bfloat16 (the earlier
  GPU default) and float16 can overflow. GPU vectors therefore match the CPU's, and
  `docrag embed-validate` recomputes 200 sampled texts per text model and 5 pages per page model on the CPU
  (cosine >= 0.9999, `offload.min_cosine`). Non-finite vectors are never cached. Page vectors of another dtype
  live in their own cache namespace. **Change from D12:** pipeline B/C now index all 60 filings
  (`planning.vision_subset_share: 1.0`, `vision.doc_ids`/`max_docs` unset; `docrag next` no longer asks for a
  subset). D12's subset existed only because a CPU needs ~45 s per page; on a T4, ColSmol takes well under a
  second. B and C are then evaluated on every question, not only on the subset's. **ColSmol vs ColQwen2.5:**
  `docrag vision-bench` times ColSmol-256M (fp32), ColQwen2.5-v0.2 in fp32 spread over both T4s
  (`device_map: auto`, ~15 GB of weights) and ColQwen2.5 in fp16 on one T4, on 24 pages. It records seconds
  per page, the projected full-corpus hours, NaN/inf pages, peak GPU memory and the fp16-vs-fp32 agreement.
  Session A then embeds all pages with ColSmol (the configured default), validates, and embeds all pages with
  ColQwen2.5 last. The choice for the sweep (`vision.embedder`) is made from the benchmark before Session B;
  both caches are kept, so either choice needs no new GPU run. A session time budget (`time_budget_hours: 11`,
  `DOCRAG_DEADLINE_TS`) stops steps cleanly between blocks (exit 4, "stopped: time budget") before Kaggle's
  12-hour limit, which would lose the output; a rerun continues from the cache.
- **D42 (Gate 2 rule, reference arms, optional vision arm; 2026-12-10, before any sweep)** `docrag gate`
  decides whether Session B may start without asking the owner again. It passes only if all hold: goldset
  >= 150 verified questions, 40 chart labels, Sessions 0/E/A complete, Session A's GPU-vs-CPU check passed for
  every model the sweep uses (cosine >= 0.9999, no NaN/inf), no quota or billing stop recorded, the model check
  usable, and the sweep's worst-case cost fits each provider with 15% headroom
  (`planning.gate_headroom`): for each family, cost <= 0.85 x (min(real balance, family ceiling) - spent), and
  in total <= 0.85 x (global ceiling - spent). The real balances are `planning.provider_credit_usd` (Gemini
  ~$10 prepaid after GST, Mistral $8.47 credit); the owner tops up rather than the scope shrinking. The result
  is written to `data/kaggle/gate.json`. **Reference arms:** an arm may name `run.reference`; its factor is then
  computed against that arm and the report compares it with that arm instead of base. The optional vision arm
  `configs/ablations_optional/vision_colqwen.yaml` (pipeline B with ColQwen2.5, reference `pipeline_B`, factor
  `vision_embedder`) joins the sweep only if the owner agrees and its extra cost also passes the rule above
  (`docrag gate --vision-arm`); it then moves to `configs/ablations/` (26 runs).
- **D43 (Session B design; 2026-12-10, before any run)** Session B (`docrag-sb-sweep`, T4) mounts Session A's
  output (which carries E's and Session 0's data) and the eval dataset (`docrag-eval`: the verified goldset and
  the chart labels, `docrag kaggle upload eval`). It is a *scratch* session: data, the content cache and every
  index live in `/tmp/docrag-work`, because the 13 text indexes and the page-multivector index next to A's
  ~10 GB of cache would not fit in Kaggle's 20 GB output; the output is results/ (runs.duckdb, per-run files,
  tables, figures, logs, the demo screenshot), the summary (with disk use) and the ledgers. The copy checks free
  space first. Steps: `index --all-arms` (vectors come from A's cache), `ablate` (base, baseline and every arm,
  judge included), `report`, `demo-screenshot --install` (serves the demo, asks one question in headless
  Chromium, saves results/demo/demo.png; one generator call). The time budget (10.5 h) is checked between index
  builds and between runs, never inside a run. A rerun restores the earlier runs from the optional resume
  dataset (`fetch B --large`, `upload resume`, `push B --resume` (started from the editor)), so `ablate` skips them.
- **D44 (parallel API calls; 2026-12-11, before Session B)** Session E's sequential calls took ~5.5 s each, so B's
  ~5,400 calls alone would take 8-10 h. `eval.workers` (or `run`/`ablate --workers N`) evaluates N questions
  at once; 1 stays strictly sequential. Per question: the query transform (API), the local retrieval (indexes,
  embedders, reranker, GPU) under a lock, one question at a time, then the answer and the judge (API). Results
  are the same for any N and N is not in the run hash: scores come back in goldset order, every call is
  temperature 0 and content-cached, and identical requests in flight are sent once (the others replay the reply
  like a sequential run's cache hit). Latency excludes waits for rate limits, provider slots and the retrieval
  lock. **Provider gates:** at most `limits.max_concurrency` requests in flight per provider account
  (`limits.concurrency_group`, default the family; all models of a group must agree). A per-minute 429 halves
  the group's current limit and pauses the whole group for the Retry-After; successes raise it again (+1 per
  window of successes) up to the maximum. rps / rpm / tpm and the daily quotas stay with the existing
  process-safe sliding-window limiter. A 402 closes the gate: nothing more of that account is sent, and the run
  stops cleanly (exit 3). **Spend:** before a request is sent its worst-case cost (UTF-8 bytes of the text as
  input tokens, `limits.image_tokens_max` per image, the full output cap) is reserved against the global and
  family ceilings; the real cost is recorded after the reply and the reservation dropped. A request that would
  not fit waits for the requests in flight to settle and is otherwise refused unsent, so spend never crosses a
  ceiling (before, the crossing call was made, cached and then the run stopped). Retries keep their one
  reservation and only a served reply is recorded, so nothing is charged twice. The time budget is now also
  checked before each question: a stop inside a run loses only local work, every paid call is cached.
- **D45 (Session E rerun; 2026-12-11)** Session E's first run made its ~4,866 enrichment calls one at a time and
  ran into Kaggle's 12-hour limit: its time budget was never enforced (only the index, sweep and embedding steps
  checked it). Now (1) the runner stops a step still running at the deadline (interrupt, then terminate, then
  kill) and skips the rest, so the summary and output are always written; (2) `ingest.workers` (or
  `ingest --workers N`) enriches the tables and figures of a filing N calls at a time, within each provider's
  `limits.max_concurrency`; results are assigned in element order, so the parsed filings, cache keys and
  requests are the same for any N, which is in no signature; each call checks the time budget; (3) a stopped
  or cancelled E can be rerun from what it left: `docrag kaggle fetch E --partial` downloads its content cache,
  parsed filings and logs and merges its spend into the laptop's ledger even without a `ledgers.json`;
  `docrag kaggle upload e_resume` stages the cache and the complete filings (dataset docrag-e-resume);
  `docrag kaggle push E --resume` attaches it, and the runner puts them back before the steps, so every paid
  reply is replayed, not bought again.
- **D46 (why Session E's first run hit the 12-hour limit; 2026-12-11)** Its saved output (notebook version 4,
  kept by Kaggle at the cancel) shows check-models, the enrichment (60/60 filings, 4,708 table summaries,
  177 figure readings, 2.1 h, 4,801 paid calls: 1.6 s each, not the ~5.5 s estimated in D44) and the
  naive-baseline parse (60/60, 27 s) all finished by
  22:55 UTC. The candidate step never started: the notebook stopped reading the runner's stdout 14 minutes
  in, the 64 KiB pipe filled 16 s into step 3, and the runner hung inside `print()` for 9.6 h (the step
  logs hold 63,758 bytes; Kaggle's traceback ends in `print(line, flush=True)`). Session 0 printed 1.6 MB the
  same way without trouble, so the cause of the stalled reader is unknown; the runner no longer depends on
  it: step output goes to the step logs (flushed per line) and to the console through a bounded queue whose
  lines are dropped when nobody reads, steps run unbuffered, and the deadline stop works with a dead console.
  **Billing:** Gemini's OpenAI-compatible endpoint leaves thinking tokens out of `completion_tokens` but
  counts them in `total_tokens` and bills them as output; E's ledger had $0.36 for Gemini against ~$0.70 in
  the console. Output tokens are now recorded as max(completion, total - prompt) (unchanged for Mistral).
- **D47 (spend the meter missed; Kaggle datasets with folders; 2026-12-11)** The ~$0.34 of Gemini thinking
  tokens that E's first run did not record (D46) is in the ledger as a labelled estimate, not as a corrected
  meter reading: `docrag spend-estimate --family google --usd 0.34 --label "uncounted Gemini thinking tokens,
  Session E"` adds a spend counter under the origin `estimate:<label>` (no call counted). Every ceiling counts
  it, it merges across the laptop and the sessions like any counter (raised, never lowered), and every spend
  total marks it: "incl. $0.34 estimated" in `docrag status`, `docrag spend` and `kaggle fetch`, "incl. $0.34
  est." plus the label in the quota plan, `estimated_usd` per family in the gate, a line in each session
  summary. The amount is the owner's console reading (~$0.70) minus the ledger ($0.36), not checked against
  the console; the prepaid balance stays the hard limit. Session E's rerun (commit cf07815) predates this, so
  its state dataset was sent without the estimate. **Uploads:** the Kaggle CLI skips sub-folders by default
  (`--dir-mode skip`) without a word, so docrag-e-resume (folders only) was never created; datasets now go up
  with `-r zip -t` (Kaggle unpacks the archives into the same paths, as docrag-e-resume shows:
  `cache/content/cache.db`, `processed/parsed/<sig>/<doc>.json`), and the test fake refuses folders without it.
- **D48 (goldset review quotas; 2026-12-11)** `eval-candidates` wrote 259 candidates grouped by
  category (text 52, table 64, chart 65, multi-hop 39, numeric 26, unanswerable 13), so a review in
  file order stopped at 150 would have no multi-hop, numeric or unanswerable questions, and Gate 2's
  budget rule passes only up to ~164 verified questions (Mistral binds: $6.21 worst case vs $6.17
  allowed at 165). `docrag eval-review --target 150` therefore fills quotas of **30 text lookup, 37
  table lookup, 38 chart reading, 22 multi-hop, 15 numeric computation, 8 unanswerable**
  (`plan_counts(150)`): categories are drawn at random, **seeded by `run.seed` = 42** and the number of
  decisions so far, weighted by the slots each still needs; within a category the order is a seeded
  shuffle (sha256 of seed and qid); a category at its quota is not offered again; the review stops at
  150 verified, never more; an edit counts for the category it was edited to; per-category progress
  is printed after every decision. **Shortfall rule:** a category with no undecided candidate left
  below its quota keeps what it has verified, and its unfilled slots go to the categories that still
  have candidates, in proportion to their targets (largest remainder, ties in the planned order),
  announced in the review.
- **D49 (axis-read charts scored against the filing's table; 2026-12-11)** Of the 123 charts the VLM
  read, 70 print their values and 53 do not (the VLM marks values it read off the axis with `~`; 50 are
  cumulative-return graphs). The 40-chart hand check had 6 such line charts, whose "truth" holds the
  VLM's own estimates: they are marked `"verification": "not hand-verified (axis-read)"` in
  `data/eval/chart_labels.json` (backup `chart_labels.backup-2026-12-11.json`) and every chart-label
  metric leaves them out; the gate still counts 40 labeled entries. `docrag chart-axis-score` ($0, no
  API calls) scores the `~` values against the return table the filing prints beside the graph: a
  table within 2 pages that starts at the chart's base period (so a five-year graph never takes the
  ten-year table), periods matched by year and month, series by name or, where the crop has no legend
  and the VLM named lines by style, by the legend printed on the page (`LEGEND_MAPS`: J&J x6, Cisco
  x2, UnitedHealth 2023); base points (100) left out. `compare_tables` keyed rows by label alone, so a
  repeated label (one "2024" row per stacked bar) kept only its last row: 60 of the 372 hand-checked
  values went uncounted (none wrong); rows are now keyed by label and occurrence.
- **D50 (filing-scoped goldset questions; 2026-12-11)** Retrieval searches all 60 filings (no
  filter by document), and retrieval metrics count only chunks from the question's gold filing;
  but the question generator was told the company and year without being asked to name them, so
  only 48 of the 259 candidates name the company (21 name both company and fiscal year; 88 name
  neither, e.g. "the corporation"), which leaves them ambiguous across 21 companies and three
  overlapping years. Every goldset question is therefore written as `In <Company>'s fiscal <year>
  Form 10-K: <question>` (`docrag.eval.scope`): one fixed prefix for every question and pipeline,
  added when `goldset.jsonl` is written (never twice) and shown in the review; `candidates.jsonl`
  is unchanged. The year is the fiscal year in the document id, which matches the period end on
  the cover page of all 60 filings (e.g. WMT_2025 = year ended January 31, 2025). A fact printed
  in two filings (a 2023 figure in the 2023 and the 2024 10-K) counts for retrieval only when
  retrieved from the gold filing; the answer is judged on its value, wherever it came from; a
  citation of the other filing counts as grounded but not as a gold hit. The review also shows,
  for unanswerable candidates, the filing's PDF path and the elements with the most keyword hits
  (D49 is on results-draft).
- **D51 (ColQwen2.5 runs as vision-bench selected it; Session A2; 2026-12-13)** Session A (2026-12-11,
  2 x T4, d70683a, 6.5 h) finished 4 of its 5 steps: the text embeddings of all 13 indexes, the
  benchmark, ColSmol for all 6,447 pages (6,344 distinct images; byte-identical pages share a vector)
  and the GPU-vs-CPU check (text min cosine 0.9999999, ColSmol pages 1.0). Its ColQwen2.5 page step
  failed after 44 s: it ran the configured float32 spread over both T4s, the candidate the benchmark
  had already seen fail ("Expected all tensors to be on the same device"), while float16 on one T4
  worked (0.876 s/page, 1.57 h for the corpus, no NaN/inf). Now every GPU use of a page embedder
  (its page embeddings, the vision index, the queries) runs with the candidate vision-bench selected
  (`docrag.index.vision_runtime`: float32 first, as it matches the CPU reference, then the fastest
  working one); an embedder the benchmark ran with no working candidate is refused before any model
  loads; one it never ran keeps its configured values; on the CPU everything stays float32. float16
  vectors are cached apart (`vemb:<model>@float16`), so they never mix with float32 ones. Their check
  recomputes the 5 sampled pages on the CPU in float32: no NaN/inf, and the lowest per-page mean patch
  cosine at least `offload.min_cosine_half` = **0.995** (proposed; float32 vectors keep 0.9999); the
  worst single patch is reported too. **Session A2** (docrag-sa2-colqwen) mounts A's output and runs
  only A's two unfinished steps (ColQwen2.5 pages, their check); pages already cached are skipped, so
  a rerun resumes. **Session B** mounts A and A2; A's data comes with A2's output (A2 started from a
  copy of it and kept it), so it is not copied twice; the runner never reads a source's `complete`
  flag. The gate counts A complete once A2 (`completes: A`) ran every step A left undone, reads the
  checks from A2's output, and fails a page embedder only if the benchmark found no working GPU
  configuration for it.
- **D52 (the owner's review protocol; 2026-12-13)** In `docrag eval-review` the owner **rejects**
  candidates that ask for page numbers or that cannot be made specific; **edits** "the page / the
  table / the chart" wording into a specific reference when the fix is obvious; **rejects**
  "unanswerable" candidates whose answer is in the filing (no reclassification into another
  category); and **accepts** only after checking the answer against the evidence shown.
- **D53 (pre-screen; every final decision is the author's; 2026-12-13)** A pre-screening tool
  (an AI model, named in D86)
  checked every candidate with the protocol of D52 (answer against the evidence digit by digit with
  units and the year column; one clear answer; right category; page-number and unspecific questions
  flagged; "the page/table/chart" reworded; unanswerable candidates searched in the PDF for the key
  term and synonyms; near-duplicates flagged; the crop looked at for every chart and table question)
  and suggested a decision with evidence (quote or number and page) in `data/eval/prescreen.jsonl`,
  never in the goldset. `docrag eval-review --assist` shows the suggestion; the author types every
  decision (Enter alone does nothing; `p` takes a proposed edit as shown), and the goldset records
  the author as `verified_by`. The judge validation follows the same pattern after Session B:
  pre-labels with evidence in a separate file, made without the judge's verdict, each label
  confirmed by the author. Every final decision, in the goldset and in the judge validation, is the
  author's. The repository stays public (the session notebooks clone it); docs/KAGGLE.md lists what
  making it private would take.
- **D54 (float16 overflow pages recomputed in CPU float32; 2026-12-14)** Session A2's first run
  (2026-12-13, version 1, 3c4299b, 2 x T4, 0.6 h) stopped in its page step: after ~430 finite pages
  (0.85 s/page), ColQwen2.5 in float16 returned NaN/inf on ABBV_2024 p90, an ordinary letter-size
  table page, so this is float16 overflow on the content, not padding; the guard stopped the step
  and nothing non-finite was cached. The benchmark's 5 sample pages had not hit it. Now a page
  whose float16 vectors are NaN/inf is recomputed in float32 on the CPU (the reference the float16
  vectors are checked against) and cached under the same `@float16` namespace, so the index finds
  every page; each one is listed in `fallback-<embedder>.jsonl` and in the `cpu_float32_fallback`
  block of `embed_pages_<embedder>.json`. At most `offload.max_cpu_fallback_pages` = **40** pages
  (~0.6% of the corpus; over reruns): past that, or if the CPU float32 vectors are not finite
  either, the step stops, and switching dtype or GPU is the owner's call. A float32 run never
  falls back. The float16 check leaves a sampled page that was recomputed out of its count
  (`cpu_fallback`), since it would compare float32 with float32.
- **D55 (candidate generation round 2; 2026-12-14)** The pre-screen of round 1 (259 candidates,
  Session E, seed 42, $0.17) left multi_hop at 13 of 22 and unanswerable at 4 of 8. The owner chose
  to generate more instead of the shortfall rule (pre-approved up to $0.50): about 30 multi_hop
  and 15 unanswerable with the same generator (gemini-3.5-flash-lite), prompts and seeded page
  sampling, **seed 43**, pages round 1 used left out, plus one rule each, checked in code:
  multi_hop combines two facts from the same filing in two different elements (fewer than two
  cited: dropped); unanswerable must be plausible for the filing, with its key term and at least
  two synonyms searched in the whole filing's PDF text (any occurrence: dropped). Pages planned at
  2x (multi_hop) and 4x (unanswerable) the target; at most $0.45 of new calls. It runs in Session
  **G2** (docrag-sg2-questions, CPU, GEMINI_API_KEY, mounts E's output; started from the editor
  for the secret) into `data/eval/candidates_round2.jsonl` (`.dropped.jsonl`, `.summary.json`),
  qids from c0260; round 1's file is only read. The new candidates are pre-screened like round 1
  and appended to `data/eval/candidates.jsonl` (backed up first). Until they are in the queue the
  shortfall slots are not redistributed (multi_hop and unanswerable stay open at 22 and 8). With
  `--assist` a candidate is drawn for the category its proposed edit puts it in, so one moved into
  a category already at its quota is not offered (round 1 would otherwise end with about 51 table
  lookups for a quota of 37). Gate 2 waits for 150 confirmed, with the mix as close to 30/37/38/
  22/15/8 as the candidates allow. Result: Session G2 (5d8d97f, CPU, editor-started with
  GEMINI_API_KEY) ran about 11:17-11:29 UTC; seed 43, 131 round-1 pages left out, 60 pages planned,
  34 requests, $0.05 (Google; the run stops itself at $0.45, the owner pre-approved $0.50). Kept
  30 multi_hop and 15 unanswerable (c0260-c0304, no shortfall); dropped 22 (2 multi_hop citing
  fewer than two distinct elements, 20 unanswerable whose key term or a synonym occurs in the
  filing), listed in `candidates_round2.dropped.jsonl`. Review crops were drawn locally from the
  45 gold or source pages only (PyMuPDF at 200 dpi, gold boxes as in eval-review); the 45 were
  appended to `data/eval/candidates.jsonl` after a byte copy (`candidates.backup-2026-12-14-
  round1.jsonl`), round-1 lines untouched. Pre-screen (same protocol): 17 accept, 10 edit,
  18 reject. Multi_hop: 18 kept as multi_hop; 2 KO questions had a wrong premise (2024 charges
  applied to the 2022 segment table) and are proposed as two-page questions on the 2024 table;
  rejects are layout, trivial, meaningless-sum and near-duplicate questions. Unanswerable: a
  wider PDF search than the generator's found 5 of the 15 answerable after all (employee counts,
  dividends), 3 are not plausible for the filing (crypto, quantum computing, space tourism at
  Coca-Cola), 2 repeat an existing question (CEO pay, retailer R&D); 5 accepted. With every
  recommendation followed, the restarted review reaches 150 at exactly 30/37/38/22/15/8 in about
  80 more decisions (simulated from the owner's 103 decisions at the time).
- **D56 (goldset done; ColQwen2.5 float16 failed its check; Gate 2 for the 25 planned runs;
  2026-12-14)** The author finished the review: 150 verified questions (text 30, table 37,
  chart 38, multi_hop 22, numeric 15, unanswerable 8; 182 decisions: 79 accepted, 71 edited,
  32 rejected; all `verified_by` the author). Checked before it was committed: schema, unique
  qids and questions, the filing prefix exactly once per question, every gold page and element
  in layout v3 (29c5c8b1ecc18fe4, read through its enriched parse, 64,883 elements) and on a gold
  page, numeric answers parse to one number with the scorer: 0 problems. Backed up and committed
  to results-draft only. **Session A2 version 2** (478654d, a 2 x T4 machine, ColQwen2.5 in
  float16 on one GPU, 1.84 h): page step ok, 6,344 pages (ColSmol's count) in 95 min; **1 page
  with NaN/inf** in float16 (ABBV_2024 p90) recomputed in CPU float32 (D54, limit 40). The
  float16-vs-CPU-float32 check **failed**: on 5 sampled pages the per-page mean patch cosine was
  **min 0.9895, mean 0.9938** against 0.995, with no NaN/inf but **one near-zero patch (0.048)**.
  The 0.995 threshold (D54) was set before any float16-vs-float32 measurement existed: the
  benchmark's float32 candidate had failed on device placement, so this check is the first
  measurement. **Float16 ColQwen2.5 vectors are kept out of every reported result**: no run uses
  them and none will. The text embedders and ColSmol passed (cosine 1.000000). **Gate 2** (owner,
  2026-12-14): passed for the 25 planned runs, since everything they use passed its check;
  `docrag gate` itself reports NOT passed only for Session A's ColQwen2.5 steps. Budget with 15%
  headroom (`docrag gate`, worst-case projection for 150 questions): google $5.09 of $7.71
  allowed, mistral $5.65 of $6.17 allowed (the $8 Mistral ceiling binds before its credit); the
  balances are ledger estimates (Gemini ~$9.07, Mistral ~$9.26), not read in the consoles; both
  accounts are prepaid with hard stops, so a credit error is a clean stop, reported, and the run
  waits for the owner. **ColQwen2.5, separately:** the two-GPU placement bug is fixed and every
  page re-embedded in **float32** over two T4s (free GPU hours only), which must pass the strict
  0.9999 check before the ColSmol-vs-ColQwen2.5 vision arm (one extra run, against pipeline_B)
  may run within the same cost rule.
- **D57 (ColQwen2.5 in float32: the placement fix and Session A3; 2026-12-14)** The cause of
  Session A's error (D51): spread over two GPUs (`device_map` auto), colpali-engine's
  `ColQwen2_5.forward` projects the last hidden states with `custom_text_proj` on the GPU holding
  the last layers, then multiplies them by the attention mask, which stays on the first GPU with
  the inputs ("Expected all tensors to be on the same device ... cuda:1 and cuda:0"). The fix: a
  forward hook moves the projection's output to the inputs' device (`model.device`) before that
  product (`outputs_to_input_device`, registered only for `device_map` auto); over two GPUs a
  batch holds 2 pages (`offload.gpu_vision_batch_size_spread`; 4 on one GPU). **Session A3**
  (`docrag-sa3-colqwen-float32`, GPU, no keys, mounts A2's output, which carries A's): first
  `vision-bench --only "colqwen2.5 float32"`, a benchmark limited this way replaces every earlier
  ColQwen2.5 run (kept under "superseded"), so no float16 selection remains and the page step
  stops at once if float32 does not run; then `embed-all --pages colqwen2.5` in the float32
  namespace (every page again; A2's float16 vectors stay in the cache under their own namespace,
  unused) and `embed-validate --only colqwen2.5` at the strict 0.9999. Its check supersedes A2's
  failed float16 check in embed_validation.json/.md and in `docrag gate` (kept on record under
  "superseded", no longer counted); A2's one CPU-recomputed float16 page counts neither in a
  float32 run nor in its check. **Half precision is refused** wherever page vectors are indexed
  or queried (`get_vision_embedder` raises `HalfPrecisionPages`) and in the gate's vision-arm
  validation, so float16 ColQwen2.5 cannot enter a result even by accident. **GPU:** one L4
  (`NvidiaL4X1`, 24 GB, free GPU hours): float32 ColQwen2.5 (about 15 GB of weights) fits on one
  GPU, and a T4 has no fast float32 path (its tensor cores serve float16 only), so two T4s would
  take an estimated 6 to 12 h against about 2 h on an L4 (estimates; the benchmark measures it
  first). If no L4 is free, two T4s with the fix. It runs alongside Session B if Kaggle allows a
  second GPU session, otherwise after it. The vision arm (pipeline_B with `vision.embedder`
  colqwen2.5, one extra run against pipeline_B; finished runs are skipped) is added only after
  A3 passes, from a session that mounts A3, within the cost rule (`docrag gate`: +$0.20 google,
  +$0.36 mistral, worst case).
  A3's slug is `docrag-sa3-colqwen-float32`: Kaggle names a new notebook after its title, not
  after the configured id (it was first configured as `docrag-sa3-colqwen32`); a test now checks
  that every session's slug is the one its title gives.
- **D58 (Session B run 1 killed for memory; one Qdrant folder per collection; 2026-12-15)** The
  owner started Session B from the editor at 04:34 UTC (0bd3f55, 2 x T4, Mistral and Gemini
  secrets). `index --all-arms` built every index of the sweep from A's cache in 61.6 min (13 text
  indexes, 11,327 to 34,057 chunks and 0.2 to 0.5 GB each on disk; the ColSmol page index, 6,447
  pages, 8.5 GB). `ablate --workers 8` printed its plan (25 runs pending, projected $6.01) and was
  then **killed after 144 s (exit -9, out of memory)** before its first question: embedded
  (local) Qdrant loads every collection of its folder into memory when a client opens it, and
  all the sweep's collections shared one folder, so the first run (base, which searches one text
  index) loaded the others too; the log shows 8 text collections loaded when it was killed.
  **No API call was made: $0 spent, no run finished**; GPU time 1.95 h. The fix: each collection
  has its own folder and at most two embedded clients stay open (pipeline C searches a text and a
  page collection together; the least recently used is closed first), so a run loads only what
  it searches; the index sizes are read from the collection's own folder. The tests now also
  keep indexes in their temp folder (a developer's DOCRAG_INDEX_DIR pointed them at the local
  scratch index). Session B runs again at the fixed commit (its indexes were on the scratch disk
  and are rebuilt, about 1 h); results stay on results-draft until the owner approves.
- **D59 (Session A3 passed; the vision arm joins the sweep; 2026-12-15)** Session A3 (0bd3f55)
  ran 04:35-10:10 UTC alongside Session B's first run, so Kaggle allowed a second GPU session.
  It was pushed with `--accelerator NvidiaL4X1`, but Kaggle ran it on **2 x T4** (its summary), so
  the placement fix ran as designed: ColQwen2.5 float32 spread over both GPUs (`device_map` auto).
  Benchmark (float32 only, 24 pages): ok, 2.40 s/page, no NaN/inf, 755 patches per page, GPU peak
  8.2 + 7.9 GiB; A's failed float32 run and its float16 run are kept under "superseded".
  `embed-all`: **6,344 pages** in float32 (the same count as ColSmol) in 307.6 min, no CPU
  fallback. **Check against CPU float32: passed**, n = 5 pages, per-page mean patch cosine
  **min 0.99999994, mean 0.99999999**, lowest patch 0.99997, threshold 0.9999, no NaN/inf, no
  missing page, no patch-count mismatch; A2's failed float16 check (min 0.9895) is kept on
  record as superseded. The text embedders and ColSmol stay at 1.000000. 5.55 h, $0.
  `docrag gate`: PASSED, the vision arm included (validation passed; extra google $0.20, mistral
  $0.36: google $5.29 of $7.71 allowed, mistral $6.01 of $6.17). Since Session B's first run
  finished no run (D58), the arm joins the sweep itself instead of a later session: the file
  moves from `configs/ablations_optional/` to `configs/ablations/` (26 runs; ablate runs it last,
  alphabetically, and skips finished runs), the gate now validates every page embedder a run of
  the sweep uses, and Session B mounts A3 as well (sources A, A2, A3: only A3's output is
  copied, as it carries A2's and A's). Same models, prompts, limits and caps; the arm is the one
  approved extra run, within the cost rule.
- **D60 (Session B run 2: 9 of 26 runs; no-answers, the sweep goes on, paired tests;
  2026-12-15)** Session B's second run (2719c45, 2 x T4, 2.21 h): `index --all-arms` ok in
  71.2 min; `ablate --workers 8` saved **9 runs** (base, chart_caption, chart_none,
  chart_vlm_table_summary, chunking_fixed/parent/semantic, embedder_bge_small/e5_base; base
  accuracy 0.667) and then failed (exit 1) 40 s into run 10, **generator_alt**: two Mistral
  Large 4 answers used the whole 1,024 + 2,048 tokens (stop_reason 'length') and came back as
  unusable JSON, and the first failed question ended the run and the whole step, so the 16 runs
  after it never started. No memory stop (D58 held). Spend $0.49 (mistral $0.477, google
  $0.016): $2.16 in all (google $0.95 of 11, mistral $1.22 of 8); 10 HTTP 429 on Mistral Small,
  all recovered by retry; calls served mistral 700, google 96. Owner decisions (approved):
  (1) **the sweep goes on past a failed run** (`run_ablations` records it as failed, finishes
  the rest and raises `SweepRunsFailed` at the end; `ablate` exits 5 and the Kaggle runner still runs
  the report, with the session marked not complete; quota, billing,
  spend-ceiling and time-budget stops still end it at once); (2) **generator_alt gets a
  4,096-token reasoning reserve** in its arm file, not in base.yaml (every run hash covers every
  model's settings, so a base.yaml change would have invalidated the 9 finished runs; the
  generator factor now also covers that key); the answer budget stays 1,024; (3) **an unusable
  answer is a no-answer**: billed but unusable (`UnusableReply`, cut off or invalid JSON) at the
  answer stage, it is scored incorrect, never judged, its cost counted, and counted per run
  (`no_answers` metric, `question_results.no_answer` / `no_answer_reason`, NoAns column in the
  overview and factor tables); other stages still fail on an unusable reply. Verified before
  the rerun: the 9 finished runs keep their run hashes, and re-aggregating their stored rows
  with the new code gives identical metrics and per-category metrics (rows from before D60 read
  as answered: any unusable reply failed the whole run then). (4) **Paired significance tests
  vs base** in the report (`results/tables/significance.md/.csv`): exact McNemar on accuracy
  with a paired bootstrap 95% interval, two-sided paired sign-flip permutation tests on element
  recall@5, page recall@5, nDCG@10 and MRR, Holm-adjusted across the arms compared with the
  same run; an arm with `run.reference` is also compared with that run. Fixed seeds, so the
  report is deterministic. The gate now leaves out runs already saved (local results or
  Session B's fetched results, uploaded as the resume dataset): remaining 17 runs, google $3.46
  of $7.70 allowed, mistral $5.22 of $5.77, total $8.68 of $14.31; PASSED.
- **D61 (the resume dataset's layout; Session B run 3 redoes all 26 runs; 2026-12-15)** Run 3
  (e61a6a7, running by 16:44 UTC) restored nothing: `docrag kaggle upload resume` sends `results/`
  as a zip archive and Kaggle unpacked it into the dataset's top level (`runs.duckdb`, `runs/`),
  while the runner looked only under `results/`. Caught from the console before any API call
  (the index step makes none). Owner decision: let run 3 redo all 26 runs (about $0.50 more;
  Mistral worst case $7.87 of the $8 cap accepted, beyond the 15% headroom of the 17-run plan;
  the code's ceiling stays the hard limit); run 3's 26 runs, one session and one commit, are the
  official results, and its repeats of the 9 earlier runs (kept in docrag-b-resume and
  data/kaggle/outputs/B-run2) are a reproducibility check. Fix for later resumes (not in run 3):
  the runner reads `runs.duckdb` from `results/` or the top level, and a resume dataset that is
  attached but restores nothing stops the session before any step (it would otherwise redo and
  pay for every finished run). The same unpacking would scatter an e_resume upload's `cache/` and
  `processed/` into the top level; that now stops the session too instead of passing silently.
- **D62 (Session B run 3: 11 of 26 runs, then an OS kill at pipeline B; owner decisions and
  checks; 2026-12-20)** Run 3 (e61a6a7, T4 x2, 2026-12-15) saved 11 runs: base, chart_caption,
  chart_none, chart_vlm_table_summary, chunking_fixed, chunking_parent, chunking_semantic,
  embedder_bge_small, embedder_e5_base, generator_alt and naive_baseline. The OS then killed it
  (exit -9) as pipeline_B opened its page index. Embedded Qdrant reloads a multivector
  collection as Python lists, then float64 arrays: about 50 bytes per stored float at peak
  (measured), so ~47 GB for ColSmol's 8.53 GB collection and ~31 GB for ColQwen2.5's 5.67 GB, on
  a ~30 GB machine. Run 3 spent $1.1757; total $3.3390 (Google $0.9685, Mistral $2.3705); 46
  Mistral HTTP 429s, all recovered. generator_alt has 2 no-answers (c0009, c0184, cut off at
  5,120 output tokens), scored incorrect under D60's rule. Owner decisions: the official results
  are run 3's 11 runs plus the other 15 from run 4 at the fix commit (D63); caps unchanged.
  Checks before the fix, all accepted:
  (1a) chart_caption equals chart_none on this goldset: 33 of the 407 figures have caption text,
  no figure chunk reaches the top 5 of any question in either run, and the 150 answers are
  identical; it stays in the sweep, reported as a finding.
  (1b) naive_baseline parses one element per page (`<doc>:p<N>:text0`); only 6 of the 185 gold
  element ids have that form, so its element recall, nDCG@10 and MRR are not comparable (n/a);
  it is compared on page recall (@1 0.264 vs base 0.444; @5 0.503 vs 0.739).
  (1c) Run 2 vs run 3 on the 9 runs both made (`results/reproducibility_run2_vs_run3.md`, with the
  results): retrieval identical in 1,350 of 1,350 questions; answers identical in 1,115 (82.6%);
  25 verdicts changed, all from the answerer; the judge scored the 360 answers that were
  identical in both runs the same (0 changes); accuracy within +-0.007 per run. The Mistral
  answerer is not deterministic at temperature 0 (about +-1 question per run).
  (1d) The Holm paragraph in METHODOLOGY was first written in e61a6a7, after run 2's results, so
  it was not pre-specified. Pre-specified on 2026-09-18: pipelines are compared on page recall,
  the naive baseline anchors every comparison, arms within the noise are listed. Owner's rule:
  Holm over all 25 non-base arms vs base, one family per metric, raw p shown; vision_colqwen vs
  pipeline_B is a family of one (raw p). Run 3's LLM reply cache lived on its scratch disk and is
  not in its output, so run 4 starts without it: run-4-vs-base comparisons carry cross-session
  answerer noise of about +-1 question.
- **D63 (page files replace embedded Qdrant for the two page indexes; run 4's setup;
  2026-12-20)** Owner-approved fix for D62's kill.
  - Page index: one float32 file per page embedder (ColSmol for pipelines B and C, ColQwen2.5 for
    vision_colqwen; `index/page_file.py`): `vectors.f32` (every page's patch vectors, rows
    L2-normalized as Qdrant's upsert does), `offsets.npy` and `manifest.json` (dim, dtype, page
    and patch counts, SHA-256 of each file, the source session and its report's SHA-256). Text
    indexes stay in Qdrant.
  - Search: exact cosine MaxSim over every page, computed as Qdrant's local mode does (stored
    rows renormalized in float32, the query normalized in float64), read from disk in memory-
    mapped windows of at most 256 MB; equal scores ranked by page order (Qdrant's order among
    ties was arbitrary). Tested against embedded Qdrant on random, un-normalized vectors of
    varied lengths with exact ties: same top-k ids, scores within 1e-5.
  - Sources: the build takes every vector from the cache and computes none when a source is
    declared (`page_sources` in configs/kaggle.yaml): ColSmol from Session A, ColQwen2.5 only from
    A3's float32 vectors. The runner reads each session's own report and stops before step 1 for
    anything but float32, a `@float16` namespace or CPU-fallback pages; the build also checks the
    model id and that the distinct page images equal the report's page count (6,344).
  - Isolation: pipeline_B, pipeline_C and vision_colqwen run first, each in a child process
    (`eval/isolation.py`). An OS kill becomes a FAILED run (`results/runs/failed/`, with the
    signal and peak RSS); the sweep, report and demo go on. Every run's metadata
    (`runs.run_meta_json`, `summary.run_meta` in its JSON): process, exit code, peak RSS (wait4
    ru_maxrss; RUSAGE_CHILDREN), content-cache hits and misses per namespace; report table
    `run_processes.md`.
  - Run 4: run 3's 11 runs go up as a new dataset, docrag-b-resume-run3 (run 2's docrag-b-resume
    stays as it is and can no longer be versioned). B's `resume_runs` lists run 3's 11 run IDs;
    the session stops before step 1 unless exactly those are restored. `index` and the new
    `preflight` step run without API keys. `docrag preflight` (`eval/preflight.py`) checks the
    restored runs and counts the cache entries, compares the page search with embedded Qdrant on
    the real vectors of two filings (20 goldset questions, top 10, scores within 1e-4), recomputes
    base's retrieval for all 150 questions against the official base run, and runs a memory
    smoke on each page file. Results go to `results/parity/`; a failed check exits 6 and stops the
    session before any API call.
  - No config key was added, so no run ID changed: `tests/test_run_ids.py` pins all 26 (run 3's
    11 and the 15 of its plan table).
- **D64 (judge validation samples every official run; 2026-12-20)** The owner chose option A:
  the 50 items for judge validation come from all 26 runs, not from the base run alone, so that
  the validation covers the answers behind the reported results. The run-4 instructions meant
  this; METHODOLOGY section 6 had said "from the base run". The change was made before the sample
  was drawn and before any judge-validation label existed. METHODOLOGY section 6 holds the rules:
  - **Pool.** Judged string answers only; no-answers are left out. One item per question id and
    normalized prediction.
  - **Draw.** Seed 42, at most 3 items per run, every producing run recorded. The draw happens
    only after run 4 has ended and all 26 runs are in the results database.
  - **Freeze.** The sample is frozen with its SHA-256 before the pre-screen is written.
  - **Blind.** Neither the pre-screen nor the `--assist` screen shows a verdict. The owner types
    every label, and only his labels are stored. The suggestions are kept apart, to count how
    often he changed one. The verdicts are joined only when scoring.
  - **Report.** Agreement with a Wilson 95% CI, kappa, the 2x2 table, the label counts, and
    agreement by run family (text pipelines, vision arms, generator_alt) where n >= 10,
    otherwise counts only.
  - **Code.** `eval/judge_validation.py`, `docrag judge-validate --draw | --assist | --score`.
    Files go in `data/judge_validation/` (`data/eval/` is left as it is). The scored items go to
    the results database's `judge_validation` table (new columns: item, suggested, n_runs,
    verdicts_agree).
- **D65 (pipelines A, B and C vs the naive baseline as their own family; how every answer was
  scored; 2026-12-20)** Two report additions, decided after run 4. Both
  are computed from the results database with no API call.
  - **Anchor family.** The FINDINGS skeleton (9aa4a26, 2026-09-18, before any result) says the
    naive baseline "anchors every comparison". New table `significance_vs_naive.md` (and
    `.csv`), with that line quoted above it: pipelines A (base), B and C, each against
    naive_baseline on the same 150 questions. It gives the accuracy difference with its paired
    bootstrap 95% CI, wins/losses, the exact McNemar p, and Holm over these three only. Page
    recall@5 gets its difference, sign-flip p and Holm. No other arm joins this family, and the
    vs-base family (25 arms) is unchanged: its tables regenerate byte for byte. Element recall
    is left out because naive_baseline's element ids are not comparable (D62 1b). The family was
    pre-specified; the table itself was added after the results were known.
  - **Scoring scope.** New table `scoring_scope.md` (and `.csv`) counts, per run and in total,
    how each answer was scored:
    - by the LLM judge: a string answer that was neither a refusal nor a no-answer;
    - without the LLM: numeric by tolerance match, boolean by match, unanswerable by the refusal
      check, a refusal to a string question as incorrect;
    - as a no-answer.

    Its note says that judge validation covers only the judged answers.
    `results_db.fetch_question_rows` now also returns `judge_score`.
- **D66 (Session D for the demo screenshot; the MPLBACKEND fix; judge-validation
  disagreements listed; 2026-12-20)** The owner approved one short extra session for the demo
  screenshot, which run 4 could not take ("Yes, do it").
  - **The crash.** Run 4's report step failed at `import matplotlib`. Kaggle's notebook exports
    `MPLBACKEND=module://matplotlib_inline.backend_inline`, a backend the project environment
    does not have, and matplotlib raises on it at import. The tables were written; the figures
    and the demo were not.
  - **The fix, twice.** `eval/figures.py` sets `MPLBACKEND=Agg` before it imports matplotlib.
    The runner also starts every step with `MPLBACKEND=Agg`. Tests reproduce the crash with a
    bare import and show the figures module draws with Agg anyway.
  - **Session D** (`docrag-sd-demo`, T4, `configs/kaggle.yaml`). It mounts A3 (the parsed
    corpus and Session A's cache) and B (run 4's results database). Its steps:
    - `index`: base's text index only, from the cache, without a key;
    - `demo-screenshot --install`: one answer call, so it needs MISTRAL_API_KEY;
    - `report`: redrawn from run 4's database into D's own output.

    Nothing from D replaces the official results; it is fetched to `data/kaggle/outputs/D/`.
    The demo step runs before the report, so a report problem cannot cost the screenshot.
  - **Gate.** `docrag gate --demo` costs D as one base answer at the sweep's per-call bounds
    (full context budget plus the whole reasoning reserve; no judge call), applies the same
    15% headroom rule, and writes `data/kaggle/gate_demo.json`. The sweep's `gate.json` stays
    as it is.
  - **Editor steps.** They end with the editor's own power button, not Active Events: the owner
    stops the draft session inside the editor, and the batch run goes on.
  - **Judge validation.** `judge_validation.md` and `.json` now list every disagreement after
    the existing lines: item, question, run, gold answer, prediction, judge verdict and the
    author's label. The gold answer and prediction come from the credited run's row. The
    existing lines, among them the pre-screen disclosure, are unchanged.
- **D67 (the systems note states metered spend; judge validation stays pass 1; 2026-12-20)**
  - **Systems note.** `systems.md` said "Cost is 0 on free API tiers". That note was written
    before both providers moved to paid tiers (D38, D40). The note (`report.SYSTEMS_NOTE`) now
    says cost per query is metered: every API call of the run (query transform, answer and
    judge) at its provider's price. A reply replayed from the content cache counts with its
    original cost and latency, so a run's cost is what it costs from scratch. The spend actually
    charged is in the spend ledger. Only the note changes; no number does.
  - **Judge-validation labels.** `labels.json` records the 50 labels as stored between 13:35:07
    and 13:38:26 UTC. A second labelling pass without the pre-screen's suggestions was
    considered. The author had labelled each item by hand, reading it first and then checking
    the filing, so pass 1 stays the reported judge validation, unchanged, with the "kept 50 of
    50" disclosure. There is no second pass.
- **D68 (Session D ran; its demo page never parsed the answer stream; 2026-12-20)**
  - **The run.** The owner started Session D from the editor at `b9d57cb` (T4 x2, 0.92 h,
    MISTRAL_API_KEY only). It spent $0.0004, for one Mistral answer, so the total is $4.6795.
    - `index`: ok in 325 s.
    - `demo-screenshot`: failed after the page had waited 300 s for the answer.
    - `report`: not run, because the runner stops at the first failure.

    Its summary is in `data/kaggle/outputs/D/`. Nothing official changed.
  - **The cause.**
    - The answer arrived: Mistral replied at 15:30:11 UTC.
    - sse-starlette ends each line of a server-sent event with "\r\n" by default, so events are
      separated by "\r\n\r\n". The demo page's reader splits events at "\n\n", so it never parsed
      one: no context, no answer and no `#meta`, which the screenshot waits for.
    - The API test read the stream with `splitlines()`, which accepts both line endings, so it
      passed.
  - **The fix.**
    - The API sends events with "\n" line endings (`sep="\n"`).
    - The page's reader turns CRLF into LF before it splits.
    - The page shows an error when a stream ends without an answer, so the demo fails in
      seconds instead of after 300 s.
    - A new test parses the stream exactly as the page does; it fails on the old code.
  - **Next.** A second run of Session D needs the owner's approval (gate worst case: Mistral
    $0.0011).
- **D69 (Session D's screenshot shows a copied context tag counted as ungrounded; 2026-12-20)**
  - **The run.** The owner started Session D again from the editor at `7847fd9` (queued 16:38
    UTC, running 17:03 UTC, T4 x2, 0.85 h, MISTRAL_API_KEY only). All three steps ran:
    - `index`: ok in 330 s.
    - `demo-screenshot`: ok in 138 s.
    - `report`: ok in 11 s.

    It spent $0.0004, so the total is $4.6799. Its summary, `demo.png` and `demo.json` are in
    `data/kaggle/outputs/D/`.
  - **What the screenshot shows.**
    - The answer to "What was Apple's total net sales in fiscal 2024?" is "$391,035", which is
      correct (millions).
    - Its one citation is `element_id=AAPL_2024:p38:table0`. The page strikes it out as
      ungrounded and draws no source region.
  - **The cause.**
    - Context blocks are tagged `[element_id=X]`, or `[element_ids=X; Y]` for a chunk of several
      elements.
    - The model copied the whole tag into `citations`.
    - The verifier compared each cited string with the shown ids exactly, so a cited element
      that was shown counted as ungrounded.
  - **Where a citation string is read.** In one place: `verify_citations` in
    `generate/citations.py`.
    - The API calls it for `/query`, both JSON and stream.
    - The eval calls it in `runner.py`, through the same function.
    - The demo page does not read citation strings itself. It shows the API's `citations`,
      `ungrounded_citations` and `cited_elements`.
    - The answerer only strips whitespace. The prompt and the verifier did not change between
      the sweep's two commits (`e61a6a7`, `0ead624`) and `7847fd9`.
  - **What it did to the sweep.**
    - The results database and the per-run JSON files keep only counts per answer (`n_cited`,
      `n_ungrounded`, `citation_precision`), not the cited strings. None of the 3,900 stored
      answer texts contains an element id.
    - Session B kept its reply cache on `/tmp` (scratch), so the strings are not saved
      anywhere. The forms the models produced cannot be counted, and the metrics cannot be
      recomputed without calling the models again.
    - What the counts show, over 26 runs:
      - 4,930 citations, 1,462 flagged ungrounded.
      - 1,169 answers have a flagged citation. In 1,131 of them every citation is flagged.
      - Text arms: 26-45% of answers flagged (base: 57 of 150, 70 of 194 citations).
      - `pipeline_B` and `vision_colqwen`: 3 of 150 each. `generator_alt` (Mistral Large):
        1 of 150.
    - Bounds on citation precision. Official values: 0.525 to 0.992. If every all-flagged
      answer was a copied tag, every run would be at 0.985 to 1.000.
    - So the sweep's citation precision and ungrounded-citation rate are not reliable as
      published. This touches the `CitPrec` and `Ungrnd` columns of `runs_overview`,
      `per_category_citation_precision.md` and `runs.json`.
    - Untouched: accuracy, numeric and boolean matching, the judge, refusals, no-answers,
      recall, nDCG and MRR.
      - Correctness reads only the answer text.
      - The judge gets the question, the gold answer and the answer text.
      - Refusal is the model's own `refused` flag.
      - A no-answer is a cut-off or invalid reply.
      - No significance test or finding uses the citation metrics.
  - **Units.** "$391,035" carries no unit (Apple reports millions).
    - The numeric match takes the last number and accepts it at x1, x10^3, x10^6, x10^9 or
      x10^12, so a missing or wrong unit is not penalized.
    - Every run used the same `eval` settings (tolerance 0.01), so this applies alike to all
      26 runs.
    - About half of the correct numeric answers in each run name no unit.
  - **The fix.**
    - Before the check, the verifier reduces each cited string to the well-formed element ids
      inside it (`normalize_citations`). This covers a copied `element_id=` or `element_ids=`
      prefix, brackets, quotes and whitespace, because none of them is part of an id. It does
      not rely on a list of forms; the one real form on record is Session D's.
    - A string that is itself a shown id is kept as it is.
    - A string with no id inside stays ungrounded and is kept. The answer is never rewritten.
    - The API reports the normalized ids, so the page draws the region.
    - Two tests use the demo's exact form, and both fail on the old code:
      - a unit test on `verify_citations`;
      - an API test that streams an answer citing `element_id=<id>` and parses it the way the
        page does.
    - Session D's log does not hold the stream payload, so there was nothing to replay.
  - **Official results.** Not changed. Recomputing them needs model calls, which this decision rules out.
    Re-answering all 26 runs costs about $3.21 at the sweep's measured costs ($0.68 of it
    `generator_alt`), against $0.50 approved. The re-answered texts may also differ from the
    judged ones. The owner decides.
  - **The demo question.** Session D now asks goldset question c0216: "In Microsoft's
    fiscal 2025 Form 10-K: What is the total unearned revenue for the Productivity and Business
    Processes segment as of June 30, 2025?"
    - The demo serves base's config (run `8bb6ece876939dac`, the same hash as the sweep's base).
    - In the sweep, base answered "$50,567 million": correct, its one citation grounded, the
      gold page in the top 5.
    - The gold element is one table, so the page has one clear region to draw.
    - The screenshot is still one live answer, and the README caption will say so.
- **D70 (the serving default is the top_k_12 arm; the image is built and smoke-tested in CI;
  model failures are clear errors; 2026-12-20)**
  - **The aim.** Keep or improve the accuracy, and make the project production-ready.
    - No new tuning runs on the 150-question goldset.
    - No numbers for configurations that were never run.
  - **The serving default.** `configs/serve.yaml` is an overlay on base equal to the `top_k_12`
    arm: pipeline A with 12 chunks to the answerer.
    - It is the best measured configuration that needs no GPU page index: its accuracy ties the
      best, with `pipeline_C` and `vision_colqwen`, which both need page vectors.
    - Its run hash is `top_k_12`'s (`69f1d41182b637c2`), and it serves from base's text index.
    - It was chosen on the same 150 questions it was measured on (there is no held-out set), so
      its measured accuracy is an optimistic estimate.
  - **What the API serves.**
    - `DOCRAG_ARM` names an arm (`base` for base.yaml), as `docrag serve --arm` sets it.
    - Otherwise `DOCRAG_CONFIG` names an overlay file.
    - Otherwise `configs/serve.yaml`. `/config` reports which one (`served`).
    - The demo page and Session D's screenshot use the default.
    - `base.yaml` and every ablation config are unchanged. `tests/test_serving.py` pins all 26
      official run ids and checks that the serving default equals `top_k_12`.
  - **Clear errors.** A request the model side cannot serve answers with a status and a plain
    reason, never a hang:
    - 503: a missing key (named), a quota or billing stop, the spend ceiling, rate limiting.
    - 502: a failed or refused call.
    - 504: no answer within `DOCRAG_ANSWER_TIMEOUT_S` (default 120 s). The client's own
      retries may run longer, so the request does not wait for them.
    - The stream ends with an `error` event that the page shows. A bug is a 500 with the
      request id and no internals.
    - Tests cover a missing key (the real answer model, no key), a provider failure, a billing
      stop, the spend ceiling, a timeout and a bug.
  - **The offline sample.** `docrag sample` writes, parses and indexes three synthetic filings
    with the stub models: no key, no download (`configs/sample.yaml`). These are the
    integration tests' filings, now in `docrag.sample`. Nothing it produces is a result.
  - **Docker in CI.** A `docker` job builds the image and runs `scripts/docker_smoke.sh`:
    - With no data and no key, the default command starts; `/health` says why it is not ready
      and `/query` answers 503.
    - The sample goes into a volume, and the default command serves it with the stub models.
    - Health turns ready; Docker's HEALTHCHECK turns healthy; a page image renders.
    - One JSON and one streamed query return an answer whose citation is grounded and drawn.
    - The README says "tested in CI" only once this job is green.
  - **What the first run of the job found.** It passed (image 4.04 GB, built in 6.6 min), and
    it showed two things to fix:
    - Docker's healthcheck read `/health`, which always answers 200. A container whose pipeline
      failed to load showed as healthy.
    - A missing index showed as a bare `FileNotFoundError` for a `meta.json`.
  - **The fixes.**
    - `/ready` answers 200 only once the pipeline is loaded, and 503 with the reason
      otherwise. The image's HEALTHCHECK and docker-compose use it; `/health` stays liveness.
    - A missing file now says what to run (`docrag ingest`, `docrag index`, or `docrag sample`
      for the offline sample).
    - The smoke test checks both.
- **D71 (the sweep's citation numbers are disclosed as bounds; base and top_k_12 are re-measured
  in Session D; 2026-12-20)**
  - **The decision.** Option A plus a small B in the
    same Session D run, so the owner starts one run.
    - **A, $0.** On results-draft, the per-run counts and bounds from D69 become a results
      table, with a plain disclosure in Limitations, FINDINGS and the results README.
      - The official values stay in every table.
      - No claim rests on citation precision until it is re-measured.
    - **B, cap $0.50 actual; the gate must pass.** Re-measure citation grounding for the two
      configurations the README features: base and `top_k_12`, the serving default.
  - **How (`docrag cite-remeasure`, Session D's last step).**
    - It re-answers the 150 goldset questions per configuration through the eval's own
      `answer_one`, with the fixed verifier and no judge.
    - It keeps every cited string as the model wrote it.
    - Each new answer is scored two ways: with the sweep's exact check, which a string the
      fixed check keeps and grounds reproduces exactly, and with the fixed check.
    - It counts the forms: a bare id, a copied tag, other wrapping, no id.
    - Where run 4's results database is in the session, it counts how many answer texts equal
      the sweep's.
    - Before each question it checks that the spent amount plus that question's worst case
      stays within $0.50. If not, it stops and says so.
    - Output: `results/tables/citation_remeasure.{md,json}` and
      `citation_remeasure_answers.jsonl`. These are new answers, reported apart ("re-measured
      after D69, new answers"); the official accuracy stays the sweep's.
  - **Session D.**
    - Steps: `index`, `demo-screenshot` (the serving default, c0216), `report`,
      `cite-remeasure` last, so the screenshot is saved whatever the re-measure does.
    - It now mounts the `eval` dataset, for the goldset.
    - `docrag gate --demo` costs one demo answer with the serving default plus the re-measure
      (150 x 2 answers): worst case about $0.32, all Mistral.
    - Expected actual cost from the sweep's own costs of these two runs: about $0.24.
  - **A correction to D69.** "Text arms: 26-45% of answers flagged" mixed two measures. In the
    21 text runs answered by Mistral Small (base and its arms, without `generator_alt`):
    - 28% to 45% of answers have a flagged citation (`chart_none` 42 and
      `chart_vlm_table_summary` 68 of 150);
    - 26% to 44% of citations are flagged (53 of 204 and 84 of 193).

    `naive_baseline` and `pipeline_C` have 22 and 25 flagged answers of 150. D69's bounds and
    base's counts are right. The per-run counts are in `results/tables/citation_bug_bounds.md`
    on results-draft.
- **D72 (the re-measure covers the four headline systems, one Session D step each, cap $0.75;
  2026-12-20)**
  - **The decision.**
    - Re-measure the four headline systems instead of two: base, `top_k_12` (the serving
      default), `naive_baseline` and `pipeline_C`.
    - `pipeline_B`, `vision_colqwen` and `generator_alt` had 4, 6 and 1 citations flagged of
      163, 185 and 185. They are not re-measured; the disclosure says so.
    - Same method as D71: the fixed verifier, the raw cited strings kept, no judge, reported
      apart. Cap: $0.75 actual over all four; the gate must pass.
  - **Session D's steps.**
    1. `index`: base's text index (`top_k_12` uses it too). No key.
    2. `demo-screenshot`: the serving default, goldset c0216.
    3. `report`.
    4. `cite-remeasure --arm base`.
    5. `cite-remeasure --arm top_k_12`.
    6. `index --arm naive_baseline --keep-going`. No key.
    7. `cite-remeasure --arm naive_baseline`.
    8. `index --arm pipeline_C --keep-going`: the page index from Session A's ColSmol vectors,
       checked against A's report (D63). No key.
    9. `cite-remeasure --arm pipeline_C`, last.
  - **Isolation.**
    - Each arm writes its own `citation_remeasure_<arm>.json` and `_answers.jsonl`.
      `citation_remeasure.{md,json}` combine whatever arms are there.
    - An arm that fails (a missing index, a model error) or stops at the cap is recorded and
      exits with 5. A failed `index --keep-going` exits with 5 too. The runner does not stop on
      5 (D60), so the next arm still runs.
    - A quota, spend-ceiling or time-budget stop is recorded in the arm's file, then stops the
      session as before.
    - The cap is shared: each arm counts what the arms before it spent, from their files.
  - **Sources.** Session D now mounts A, A2 and A3, as Session B did: only A3's output is
    copied, with A2's and A's data inside it. `page_sources: {colsmol-256m: A}`.
  - **A hard per-answer bound for the cap.**
    - The planning's bound counts the expected 200 output tokens. The sweep's largest
      answer-only costs (answers that were not judged) passed it: base $0.001128 and
      `top_k_12` $0.001648, against $0.001064.
    - The re-measure's bound takes the answerer's whole output budget (1,024 tokens) and
      doubles the input bound (context budget, prompt, question, image slots). The sweep kept
      no per-answer token counts to size a smaller margin from.
    - Bound per answer: $0.002503 for the three text arms and $0.005203 for `pipeline_C`.
      Uncapped worst case $1.91; the re-measure stops before $0.75, so it spends at most the
      cap.
    - `docrag gate --demo` costs Session D at the demo answer plus the $0.75 cap.
  - **Expected cost.** About $0.46: the sweep's average cost of an answer that was not judged
    ($0.000528, $0.000980, $0.000575 and $0.000966), 150 answers per arm.
  - **Expected duration.** About 2 h on T4 x2, about 2 GPU hours.
    - Run 2 of Session D took 0.85 h for 8 min of steps, so setup and copying take about
      40 min.
    - The re-measure answers one question at a time: at the sweep's mean latencies (5.0 s,
      1.6 s, 1.1 s and 11.7 s) about 50 min.
    - The two extra indexes and model loads: about 10 min. Time budget 3 h.
  - **The bounds table is part of the report.**
    - `docrag report` writes `citation_bug_bounds.{md,csv}` from the counts in the results
      database, per run and by group (pipeline and answerer model). A test checks the counts and
      both bounds on a small case.
    - On run 4's database it gives the same counts and bounds as D69 for all 26 runs, so the
      results-draft table is the report's own output.
- **D73 (corrections to D72's bound; the results database on results-draft; the README for
  readers; 2026-12-20)**
  - **D72 was wrong about the token counts.** The run files in `results/runs/` keep every
    answer's input and output tokens. The sweep's largest answers for the four re-measured arms:
    - input tokens: base 7,306, `top_k_12` 10,777, `naive_baseline` 3,982, `pipeline_C` 10,448;
    - output tokens: at most 302 (`pipeline_C`).
  - **So inputs, not outputs, passed the planning's bound.** The answerer attaches up to
    `max_crops` (3) images in every pipeline: figure crops in pipeline A, pages in B and C
    (`generate/answerer.py`, `build_context`). The planning's per-answer bound, and D72's, count
    images only for pipelines B and C.
  - **The fix.**
    - The re-measure's input bound counts the image slots in every pipeline, with the 2x margin:
      30,592 tokens.
    - The output bound is unchanged: 1,024 tokens.
    - $0.005203 per answer for all four arms; uncapped worst case $3.12.
    - The sweep's largest inputs are 0.13 to 0.35 of the input bound; a test pins them.
    - The cap stays $0.75, so `gate --demo` still costs Session D at $0.7511.
    - The planning's bound (`quota_plan`) is unchanged: it was the sweep's projection and no
      result uses it.
    - Session D is pushed again at this commit, saved and not started.
  - **The results database is committed on results-draft.** `results/runs.duckdb` (4.2 MB,
    sha256 `9dbdfd5f3095d72e...`) is tracked there, as D32 planned once the real runs were final,
    so a clone can run `docrag report`.
    - On it, `docrag report` rebuilt 37 of the committed tables byte for byte, plus the new
      `citation_bug_bounds` table.
    - The 38th, `chart_hallucination.json`, differs only in row order, as `results/README.md`
      says.
    - main still ignores the file until the owner approves the merge.
  - **The README for readers, on results-draft.** At the top:
    - what DocRAG does and its three headline results, each linked to its table;
    - a diagram of the pipelines and the evaluation harness;
    - how to reproduce it, on what hardware and at what cost;
    - engineering notes: the page-index memory blow-up, the citation bug, reproducibility.

    The screenshot is added after Session D runs. The README's pipeline B row now says page
    files (D63), not Qdrant multivectors, on main too.
  - **The start instructions name only the session's secrets.** `docrag kaggle push` asked
    to tick all three configured secrets. Session D needs only MISTRAL_API_KEY, so it now says
    so and names the other two as not needed.

- **D74 (Session D's results: the demo screenshot and the citation re-measure; 2026-12-21)**
  - **The run.** The owner started Session D from the editor.
    - It ran from about 14:23 to 16:11 UTC on Kaggle T4 x2 at `d110f2b` (1.77 h), with only
      MISTRAL_API_KEY attached.
    - All 9 steps were ok. Mistral rate-limited some requests (HTTP 429); each succeeded on
      retry.
  - **The screenshot.** One live answer from the serving default (top_k_12) to goldset question
    c0216.
    - The answer, $50,567 million, matches the goldset's 50567.
    - Its one citation, `MSFT_2025:p78:table1`, is a gold element; it is grounded and drawn on
      the page.
    - It took 4.6 s and cost $0.0008. The README shows it with the caption "a single live answer
      from the serving default".
  - **The re-measure.** base, top_k_12, naive_baseline and pipeline_C each answered the 150
    questions again, with no judge. All four arms completed, with no stop.
    - Fixed check: citation precision 0.986, 0.975, 1.000 and 0.982; ungrounded rate 0.027,
      0.033, 0.000 and 0.027.
    - The sweep's exact check on the same answers: 0.604, 0.591, 0.857 and 0.819; 0.380, 0.387,
      0.120 and 0.173.
    - Copied `element_id=` tags: 70 of 229 citations, 80 of 210, 19 of 171 and 28 of 206.
    - 13 citations stay ungrounded under the fixed check. 11 are not element ids: 10 end in
      `:table_summary`, an id form the model made up (a table found through its summary is shown
      under its own element id), and 1 names a page. The other 2, both top_k_12's, name real
      elements that were not in the shown context.
    - 114 to 131 of each arm's 150 answers have the sweep's text, so the values stand apart from
      the official ones.
  - **Spend.** The ledger's $0.4521 for the session is what was billed. The total is now
    $5.1320 of $19: Google $1.0014, Mistral $4.1306.
    - The re-measure's own total, $0.4619, is its cap accounting, not metered spend. It counts
      11 answers that the session replayed from its content cache at their original cost: 10 prompts that were identical in two arms, and
      c0216, which the demo had asked earlier.
    - The ledger plus those 11 equals the re-measure plus the demo, to the micro-dollar. So no
      answer came from the sweep's cache, and the cap counted the replays, which kept it on the
      safe side.
  - **Reported apart, on results-draft.**
    - The README, FINDINGS and results/README give the re-measured values next to the
      disclosure. The official values stay in every table.
    - `results/demo/` and `results/tables/citation_remeasure*` are committed, the cited strings
      included.
    - The merge to main waits for the owner's approval.

- **D75 (the official results are merged and frozen at the `v1.0-results` tag; 2026-12-21)**
  - **The merge.** The owner approved it. PR #8 merged `results-draft` into main with a merge
    commit (`0d615e4`), so the branch's history stays as it was.
  - **The wording.** The README's headline results and FINDINGS' status line said "results
    draft, not yet approved". They now say "official results, frozen at the `v1.0-results`
    tag".
  - **The tag.** `v1.0-results` marks main after that wording change. Its GitHub release lists
    the headline results, their tables and the metered spend. Work after the tag (the live
    search preview, the README animation) does not change any table, run or evaluation path.
  - **No hosted demo.** A public live demo would cost money to host, so there is none. The
    README says how to run the demo locally or in Docker on the offline sample.

- **D76 (the demo page previews the search while you type and answers only on Enter;
  2026-12-21)**
  - **The aim.** Show what retrieval finds before the answer, at no cost, and leave the answer
    step as it was.
  - **`GET /retrieve?q=&n=`.** This runs only the served configuration's first stage: dense +
    BM25 fused with RRF over the text index, on the question as typed.
    - It makes no query-transform, reranker or model call, so it costs nothing.
    - It returns the top pages (doc, page, rank, score), each with its first element and that
      element's bbox, and `search_only: true`.
    - `q` takes 3 to 2,000 characters and `n` 1 to 12 (default 5). Without a text index it
      answers 409 with the reason.
    - `/metrics` counts previews apart from answers, with their own p50 and p95.
  - **The page.**
    - After 3 words and a 300 ms pause, the page asks for a preview. A newer keystroke cancels
      the older request, and repeated queries come from a cache.
    - The top 5 pages appear as thumbnails, and a dashed box labelled "best match so far
      (search only)" outlines the best element.
    - It never answers on a pause. Enter asks `/query` and streams the answer as before. The
      viewer turns to the cited page and draws a solid box labelled "cited by the answer".
    - When the cited page is not the preview's best match, a note says so: the answer reranks
      the candidates before it cites.
    - With `prefers-reduced-motion`, nothing animates.
  - **Thumbnails.** `docrag thumbs` writes a 300-px WebP (quality 70) of every page under
    `data/page_images/thumbs_w300/`, from the page image or, for a page never rendered, from
    the PDF at 72 dpi. `GET /docs/{doc_id}/thumb/{n}.webp` serves them, and makes a missing one
    on first request.
  - **Tests.**
    - The API tests run in stub mode, with the answerer, the query transform and the reranker
      set to raise if called. They cover `/retrieve`, the page's HTML (no answer on a pause)
      and the thumbnails.
    - CI's new `e2e` job runs the page in headless Chromium on the offline sample, with and
      without reduced motion: type, preview, pause (no `/query`), Enter, a grounded drawn
      citation.
    - The same job then times 200 previews in stub mode (`docrag preview-latency`) and puts
      the result in the job summary.
    - The Docker smoke test also checks `/retrieve` and one thumbnail.
  - **Unchanged.** No table, run id, config or evaluation path changes. The preview uses the
    retriever's existing first stage, and `/query` is as it was. The real corpus's latency is
    measured when the README animation is recorded on Kaggle.

- **D77 (the README animation is recorded in its own Kaggle session, R; 2026-12-21)**
  - **The aim.** A 10 to 20 s animation of the real demo for the README: typing, the
    preview's pages, Enter, and the cited table outlined. It also measures the preview's
    latency on the real index.
  - **`docrag demo-record`.** It serves the demo with the serving default, as the screenshot
    does, then:
    - It times the preview first (`docrag.preview_latency`, no model call).
    - It records headless Chromium (Playwright's video) while it types the question a phrase
      at a time. After each phrase it waits until that phrase's preview has come back, then
      holds 0.8 s so the cards settle.
    - It presses Enter and holds 2.5 s on the answer's cited region.
    - ffmpeg cuts the video to the typing and the answer and makes a GIF. Frame rate and
      width step down (12 fps at 960 px, down to 8 fps at 640 px) until it is at most 8 MB.
    - It writes `results/demo/demo.gif`, `demo_record.json` (phrases, each preview's best
      page, the answer, whether the cited box was drawn) and `preview_latency.{json,md}`.
    - The previews cost nothing. The answer is one generator call.
  - **The question.** Goldset c0216, the screenshot's question, word for word, typed in
    three phrases: "In Microsoft's fiscal 2025 Form 10-K:", "What is the total unearned
    revenue", "for the Productivity and Business Processes segment as of June 30, 2025?".
  - **Session R** (`docrag-sr-recording`, GPU, MISTRAL_API_KEY only).
    - Its inputs are those of Session D without B: A, A2 and A3.
    - Steps: base's text index from the cache, every page's thumbnail (both without a key),
      then `demo-record`. The preview is timed on the goldset's first 20 questions as typed,
      300 requests.
    - Only its summary and `results/` are kept. Nothing in it replaces the official results.
  - **Gate.** `docrag gate --record` costs the one answer at the sweep's per-call bounds into
    `data/kaggle/gate_record.json`, with the same checks as Session D's gate.
  - **Checked before it costs anything.** CI's `e2e` job records the offline sample with the
    stub models the same way. It checks that both previews showed, that the cited box was
    drawn and that the GIF is at most 8 MB, and keeps the GIF and a few frames as a build
    artifact.
  - **Thumbnails from the PDF, one at a time.** PyMuPDF must not render from two threads at
    once, so a page with no page image is drawn from its PDF under a lock. Scaling and
    encoding stay parallel.
- **D78 (the server can warm up before it reports ready; Session R's first run; 2026-12-21)**
  - **Session R's first run.** Started from the editor at about 19:40 UTC on 2 x Tesla T4,
    COMPLETE at 20:36 UTC (0.88 h). It built base's text index (5.3 min) and the thumbnails
    (5.9 min), then `demo-record` stopped at its first search preview. Nothing was recorded
    and no model was called: the session's spend is $0.0000.
  - **Why it stopped.** The server reports ready once the pipeline objects are built. The
    embedder and the reranker load on the first request that needs them. The preview timer
    sent its untimed first preview with the default 30 s HTTP timeout. On the real corpus
    that request had to load BGE-M3 onto the GPU first: the server log shows it loading the
    embedder 25 s after the server reported ready, and the server stopping 30 s after it,
    when the client gave up. CI's recording uses the stub models, which load at once.
  - **`DOCRAG_WARM_UP=1`.** The service runs one retrieval of a fixed question before it
    reports ready, which loads the embedder and the reranker.
    - It never calls a paid model: when the served configuration has a query transform, the
      warm-up is skipped.
    - `/health` reports its time as `warm_up_s`.
    - It is off by default, so `docrag serve`, the Docker image and the tests behave as
      before.
  - **The recorder turns it on** and writes `warm_up_s` to `demo_record.json`. Neither the
    timed previews nor the recorded answer wait for a model to load, so the GIF shows a warm
    server; its caption says so.
  - **The timer's untimed previews get a long timeout** (the server's ready timeout: 900 s in
    the recorder, `--ready-timeout` in `docrag preview-latency`), so a server started without
    the warm-up also works. The timed previews keep 30 s.
  - **The record is written before the GIF too.** If no GIF fits under 8 MB, the session's
    output still holds `demo_record.json` and the recording (`demo.webm`).
  - **Checked.** `tests/test_warm_up.py` (before ready, only when asked, never with a query
    transform), the timer's and the recorder's tests, and CI's stub recording, which now
    asserts `warm_up_s`.
  - **Session R again** at this commit: the same session, gate and cost (one answer call).
    The index and the thumbnails are built again, since the session keeps no scratch output.
- **D79 (the preview follows the typing, and the reported answer time includes the search;
  2026-12-22)**
  - **Why.** In Session R's second run (at `8d8a6e7`) the preview appeared only after a pause
    in the typing, and its animations took up to 0.7 s, so the search looked slow. And the
    answer took 7.78 s from Enter in the recording while the page said 4.69 s.
  - **A throttle instead of a pause.** The page asks for a preview about every 250 ms while the
    text changes, from the third word on.
    - One request is in flight at a time. When it returns, only the newest text is sent, so a
      server slower than 250 ms sets the pace itself. The text the typing ends on always gets
      its own request.
    - A keystroke no longer cancels the request before it: with steady typing, none would
      finish. A result shows even if the text has moved on, but never over a newer one.
    - Enter drops a request that is still waiting to be sent. After it, only the question's own
      preview may still arrive.
    - Unchanged: 3 words at least, the cache per query, the dashed box's label, and an answer
      only on Enter.
  - **The motion takes 200 ms in total.** Cards, the best card's ring and the page turn start
    together. Parts that did not change are not redrawn, so updates close together do not
    flicker. The old page stays until the new one's image is ready, and the new one turns in
    over it. Nothing moves with `prefers-reduced-motion`. The solid box around the cited region
    still takes 0.8 s to draw.
  - **Where the other 3 s went.** The streamed answer started its clock after the retrieval, so
    `latency_ms` was the answer model's time only. By the session's console and the recording's
    times:
    - The last preview had ended 0.8 s before Enter, and the server received the request about
      0.02 s after it.
    - The search and the reranking of its 20 candidates on a T4 took about 3.1 s, then the
      answer model 4.69 s. The answer was on the page about 0.02 s after the model's reply.
    - So it was not a running preview, a queue, the event stream or the recording.
  - **The fix.** `latency_ms` now runs from the request to the answer for streamed answers too,
    as it always did for JSON ones. Both also give `retrieve_ms` and `generate_ms`, and the page
    shows the parts. `/metrics` used the same short time for streamed answers and is fixed with
    it. The wait itself is as long as before: only the number was wrong.
  - **The recorder** types the whole question at a steady 60 ms a key, without stops. It presses
    Enter 0.5 s after the whole question's preview shows, and holds 2 s on the drawn box. Only
    the video's start and end are trimmed. `--phrase` is gone; `--question` gives the text.
  - **Times in `demo_record.json`.** The page marks Enter, request received, retrieval done,
    first text, answer shown and box drawn (User Timing), and each preview it shows. The record
    has them in seconds of the video, with the Enter-to-answer time next to the time the app
    reported. "First text" is not a first token: the model's reply arrives whole, and the page
    then shows it in pieces.
  - **Checked.** `tests/test_demo_page.py` runs the page in headless Chromium with a clock the
    test moves and previews it answers by hand: the request timing, one request at a time, the
    final text, late results, late page images, Enter, a failed preview, the motion's length and
    reduced motion. The API tests check that both kinds of answer report the search. CI's stub
    recording checks that previews show during the typing, that the six times are in order, and
    that the reported time matches the wait.
  - **Unchanged.** Retrieval results, `serve.yaml`, run ids, the official results and the
    evaluation code, which has its own timer.
  - **Session R again** at this commit, for a new GIF: the same session, gate and cost (one
    answer call).
- **D80 (the search is prepared while the question is typed, and the answer streams;
  2026-12-22)**
  - **Why.** D79 showed that an answer waits about 3.1 s for search and reranking and 4.7 s for
    the model. Both waits can be shorter without changing an answer.
  - **The search starts before Enter.** When the typing pauses for 400 ms (3 words or more), the
    page sends the text to `POST /prepare`. The server then runs the served retrieval, reranker
    included, in the background (`docrag/api/search.py`).
    - An answer to the same text uses that result, or waits for the rest of it if it is still
      running. Any other text is searched as before.
    - It is the same call on the same text, run earlier: same ids, order and scores. The tests
      compare it with a retriever this code never touched, for pipelines A and C.
    - One text is prepared at a time and the newest wins. It starts only while no preview or
      answer runs. When one arrives, the reranker stops between two of its layers until that is
      done. If that is for another text, the preparation ends there, and starts over once the
      previews have rested for 0.4 s, unless a newer text has taken its place.
    - The last 32 searches are kept. A preview, a preparation and an answer to one text also
      share their first stage (dense and BM25), so it runs once.
    - It makes no model call. With a query transform, which would be one, nothing is prepared
      and `/prepare` answers 409.
  - **What it saves** is the time between the pause and Enter, no more. Enter 1 s after the last
    key saves about half a second. A visitor who reads for 3 to 4 s before Enter does not wait
    for the search at all.
  - **The answer streams.** The model's reply is structured JSON. The provider can stream it with
    the same request, prompt, schema and settings, so the answer's text now shows as it is
    written. Before, the page got the finished answer cut into words.
    - The reply is parsed, cached, metered and checked against the spend caps only when it is
      complete, as before. The citations are checked and the box is drawn only then.
    - A reply that breaks off is asked again like any failed call, and the page starts its text
      over. A provider that refuses to stream gets the plain request.
    - A streamed reply that reports no token usage is counted at its worst case.
    - The evaluation does not stream and does not prepare: its path is unchanged.
  - **The model's 4.7 s.** That call read 5,189 tokens and wrote 104 (corrected in D83), in one
    request without a retry. How long the first token took was not measured. The page and the record
    now report it (`model.first_token_ms`), so the next recording will show it.
  - **The reported times.** `retrieve_ms` is what the answer waited for the search, and `search`
    and `search_ms` say whether it was prepared and how long it took. The page's line says "search
    done while typing" or "begun while typing".
  - **The recorder** presses Enter 1 s after the last key, whatever the server has done by then.
    It no longer waits for the last preview. With `--unprepared` it then asks the same question
    once more without a prepared search, off camera, and records both times and whether the two
    searches gave the same ids and scores.
  - **Page fixes** found in a review of D79:
    - The last answer's box goes at once when the next question is asked, and its page as soon
      as the new question's preview is there. A question too short for a preview clears both.
    - An answer that fails halfway leaves no unchecked text behind.
    - A page image still loading at Enter no longer turns in afterwards.
    - An example gets its own preview, and a second click cannot start a second answer.
    - The note under the title compares the citation with the question's own preview, not with
      text typed since.
    - A lower-ranked card is no longer labelled the best match.
  - **Unchanged.** Models, prompts, `top_k`, the reranker and its precision, `serve.yaml`, run
    ids, the official results and the evaluation code.
  - **Session R** now makes two answer calls at most, and `docrag gate --record` costs two.
- **D81 (the demo page is redesigned around the filing page; 2026-12-22)**
  - **Why.** The page worked but looked like a form with a picture under it. What this project has
    to show is the source: the filing page with the cited table marked on it. So that page is now
    the main thing on screen, and the controls stay quiet beside it.
  - **Layout.**
    - It opens on the question alone, with one sentence about what the page does and example
      questions whose filings are really served. The sheets behind it are the first pages of
      served filings, blank until the models have loaded.
    - With the first preview the question moves to a narrow column on the left. The candidate
      pages stand beside it as a strip of loose sheets, which square up once the answer is there.
      The filing page takes the rest.
    - The answer is the largest text in its column. Its sources read "Microsoft, fiscal 2025 10-K,
      page 78". Element ids, run hash, cost, times and the passages are in a closed "Details".
    - While the next question is typed, the last answer stays, dimmed and under "You asked: ...".
      Before, the first key after an answer wiped it. Its box goes at once, because the page then
      follows the new text. The same question typed again brings all of it back.
    - Below 860 px it is one column: question, answer, sources, page, strip, Details. The page is
      cut to the part with the box, at one height for preview and answer. On an upright phone a
      short answer and its source fit on one screen; after a longer answer the source is the next
      thing below it. A button or a tap unfolds the whole page around the box. The document has
      the same order, so the keyboard goes down the page.
  - **Look.** Newsreader for the title and the answer, Public Sans for the rest, tabular figures
    in the answer and the details. Grey-green desk, white paper, ink. One accent, red, and it only
    ever means "cited by the answer". Errors, focus and the preview are ink; the preview's box
    stays dashed. The box's label stands at the right end, because the line above a table or a
    paragraph usually stops short of it. A box over most of a page gets no tint.
  - **Motion.** One longer moment: the cited page settles (420 ms), then its box is drawn as if by
    a pencil going round the table at one speed, and its label appears; about a second in all. In
    one column the box is drawn when it comes into view. A preview still takes 200 ms. Only
    transforms, opacity and the filing page's scroll position move, and nothing moves with
    reduced motion.
  - **States.** Loading, searching, writing, answered, refused, a source that was not in the
    context, an error with "Ask again", no match, and a server that does not answer. A refusal
    says that no page is cited and that the page on show is only the search's best match. The note
    that the full search reranks the candidates appears only if `/config` says that it does.
  - **No framework, no build step, no other host.** `index.html`, `assets/app.css` and
    `assets/app.js`, served under `/assets`. The browser checks for a new version of both each
    time; the fonts are kept for a year. Both fonts are under the SIL Open Font License, with
    their licences next to them.
  - **API.** `/documents` and `/docs/{id}/page/{n}.png` read the served configuration's manifest.
    They read `data/raw`'s before, so the offline sample could list filings it did not serve.
    `/documents` now answers 503 until the service is ready, like the other endpoints. Opening the
    page starts the load if none has run or the last one failed: the page only watches `/health`,
    so with `DOCRAG_EAGER_LOAD=false` it would have waited for ever.
  - **Kept.** Everything D76, D79 and D80 say about when the page asks, prepares and answers, the
    two labels, the note when preview and answer differ, and the marks `demo-record` reads.
  - **Checked.** The page tests now also run 11 states, from loading to error, for text contrast
    (WCAG AA, light and dark, opacity included) and for sideways overflow at 1440, 1024 and
    390 px. Contrast is also checked for each length of answer, and once it is dimmed. New tests
    cover keyboard use with a visible focus, where the focus goes when a pressed button
    disappears, what a screen reader hears, zoom, and an empty browser console after every test.
  - **Unchanged.** Retrieval, prompts, models, `serve.yaml`, run ids, the official results and the
    evaluation code.
- **D82 (the recorder keeps the browser's exact frames; 2026-12-22)**
  - **Why.** The new page (D81) shows its full layout at 1440 px, and GitHub shows a README image
    at about 880 px. Recorded as before, that GIF was 10.5 MB at 960 px and the filing's small
    text was blurred: Playwright's video has a low bit rate, and its noise is what fills a GIF.
  - **What.** `demo-record` now takes the frames the browser paints, as PNG with their times
    (DevTools `Page.startScreencast`), and joins them into a lossless `demo.mov` that shows at
    each sixtieth of a second what was on screen then. Its encoder (`qtrle`) is part of ffmpeg
    itself, so Kaggle's build need not have x264. The GIF comes from that video, without
    dithering: 1440 px at 20 frames per second if it is at most 8 MB, else fewer frames, then a
    smaller width.
  - **Nothing paid for is lost.** The answer costs money, so a small trial of both conversions runs
    before anything is served. The frames and their times stay on disk until the video exists, and
    the record is written before the conversion, so a failed conversion needs no new run.
  - **Measured on the laptop** with real filing pages and staged replies, about 21 s each. At
    1200 px and 12 frames per second: 15.5 MB as recorded before, with dithering; 4.3 MB from the
    exact frames without it. With 64 colours and no dithering for both: 11.5 against 3.7 MB. At
    1440 px and 20 frames per second: 6.5 to 7.3 MB in four recordings. Typing the question took
    as long as before (9.8 to 10.1 s against 9.8 s). The first run against the real index and
    models is still to come.
  - **Also.** A still of the answered page, `demo_answered.png`, from the same recording. Session
    D's `demo.png` stays as it is.
  - **Checked in CI** on the offline sample: the GIF's width and length, and that the accent colour
    appears in it only once the page says the answer is shown.
  - **Unchanged.** The steady typing, Enter one second after the last key, the times taken from
    the page, no cut and no speed-up (D79), the second, unprepared answer (D80), and the cost.
- **D83 (Session R's third run: the redesigned page, with a slow first answer; 2026-12-22)**
  - **The run.** Started from the editor at `a67f225`, queued for a GPU from 10:20 UTC, then
    0.98 h on 2 x Tesla T4: index 5.5 min, thumbnails 5.5 min, `demo-record` 4.9 min. It spent
    $0.0017 for two answers. The spend is now $5.1345 of $19 (Google $1.0014, Mistral $4.1330).
  - **The recording** (26.0 s) typed goldset c0216 without a stop, in 10.8 s, and pressed Enter one
    second later. It shows 16 previews. For the whole question the best match was MSFT_2023 page 87,
    the same table two years earlier.
  - **The answer** is "$50,567 million", which matches the goldset, with one citation,
    `MSFT_2025:p78:table1`, a gold element, and none ungrounded. The cited box was drawn.
  - **The times.** From the page, Enter to the first text was 10.0 s and to the answer 10.5 s. From
    the app:

    | | recorded | asked again, no prepared search |
    |---|---|---|
    | request to answer | 10,438 ms | 3,999 ms |
    | waited for the search | 2,277 ms (of 2,554; begun before Enter) | 3,011 ms |
    | model | 8,161 ms | 988 ms |
    | of that, to its first token | 7,673 ms | 568 ms |
    | tokens read / written | 5,189 / 81 | 5,190 / 76 |

    - The second question has one extra space, so that no kept search or cached reply is used.
      That is its one extra token.
    - The wait for the search was 0.73 s shorter: 0.28 s of the search ran before the request, and
      the search itself took 0.45 s less, probably because the question's preview had already done
      its first stage (D80). Both searches gave the same 12 chunks in the same order with the same
      scores.
    - The recorded answer still took longer in total, because its first token took 7.7 s. That
      clock starts before the app imports the `openai` package, creates its client and opens the
      connection, which it does at the first model call; the warm-up (D78) does not. So the 7.7 s
      are the app's own start and the provider's time together, and the run does not tell them
      apart. On the laptop, importing the package and creating the client take about 3 s.
    - Every first answer that was timed after a server start was slow on the model's side: 4.5 and
      4.6 s in Session D's second and third runs, 4.7 s in this session's second run, 8.2 s here.
      The one answer that was not the first took 1.0 s.
    - The client could be loaded during the warm-up, which needs no API call. D84 does that.
  - **The GIF.** 20 frames per second at 1440 px came to 8.78 MB, over the 8 MB limit. 15 frames
    per second came to 7.50 MB, and the recorder used that one.
  - **Preview latency on the real index**: client p50 365 ms, p95 471 ms, max 522 ms over 300
    previews, one at a time (the typed prefixes of the goldset's first 15 questions and most of the
    16th's); server p50 360 ms, p95 465 ms. In the recording, while the browser
    and the recorder shared the machine, the 16 previews took 543 to 789 ms on the server.
  - **Correction to D80.** It said the second run's answer read 2,419 tokens and wrote 84. Those
    are the counts of Session D's calls of 2026-12-20. The ledger has 5,189 and 104 for the second
    run, as many tokens read as in this one.
  - **The second run's recording** (`8d8a6e7`, 2026-12-22, $0.0008) showed the page before its
    redesign and never reached main.
  - **Replaced** by the fourth run's recording (D85) before it reached main. Its record is kept,
    unchanged from the session's output, as `results/demo/demo_record_run3.json`.

- **D84 (the warm-up also loads the answer model's client; 2026-12-22)**
  - **Why.** In the third run of Session R (D83) the recorded answer took 10.4 s, and the same
    question asked again 4.0 s. The wait for the model's first token was 7.1 s longer (7.7 against
    0.6 s). That is more than the whole difference, because the recorded answer waited 0.7 s less
    for its search. The 7.7 s hold what the app does at its first model call after a start,
    importing the `openai` package and creating its client, and the provider's own time. The run did
    not tell them apart.
  - **What.** With `DOCRAG_WARM_UP=1` the service now loads that client after the warm-up retrieval
    and before it reports ready, with everything a streamed answer imports. Nothing is sent to the
    provider. If the load fails, a missing key included, the service starts anyway; the first
    answer tries again and reports what is wrong, as before. This covers OpenAI-compatible
    endpoints. An Anthropic model's client is still created by its first answer.
  - **No connection is opened ahead.** The SDK does not reuse a connection that was idle for 5 s,
    and in that run the question came about 130 s after the service was ready. Keeping one open for
    200 s was tried and taken out again, because it could save little: opening one to Mistral's
    endpoint took 70 and 28 ms from the laptop, and on Kaggle the second answer had its first token
    after 0.57 s with a new connection included. The risk was larger. If a gateway drops an idle
    connection without telling, the first answer waits on it until it times out after 120 s.
  - **Times apart.** A streamed answer now reports `client_ms` (loading the client), `connect_ms`
    (opening a connection) and `provider_ms` (the rest), which add up to `first_token_ms`. They are
    in the answer event, in `demo_record.json` and, when the first two together reach 100 ms, in
    the page's Details. `/health` and the record have `client_load_s`, the load in the warm-up.
  - **Measured on the laptop**, three times each in a fresh process against a fake provider that
    answers at once: the first text came after 2.8 to 3.1 s without the warm-up and after 0.05 to
    0.07 s with it. About 0.045 s of that is the SDK's own work on its first request, which
    `provider_ms` includes. How long the load takes on Kaggle is not known yet. The next recording
    will say, but the 7.7 s of the last one cannot be divided afterwards.
  - **Tests** need no key. They use the real SDK over real connections to a fake provider (plain
    HTTP; for TLS and a proxy, the real HTTP library over a pretended network).
  - **Unchanged.** The evaluation's client has the same settings as before, and the prompts,
    models, `serve.yaml`, run ids and results are the same. So is the recorder's pause of one
    second.

- **D85 (the README animation, from Session R's fourth run; 2026-12-22)**
  - **The run.** Started from the editor at `a9e5340`, queued for a GPU from 13:30 UTC, then
    0.88 h on 2 x Tesla T4: index 5.9 min, thumbnails 5.8 min, `demo-record` 5.0 min. It spent
    $0.0016 for two answers. The spend is now $5.1361 of $19 (Google $1.0014, Mistral $4.1347).
  - **The recording** (18.8 s) typed goldset c0216 without a stop, in 11.0 s, and pressed Enter one
    second later. It shows 16 previews. For the whole question the best match was again MSFT_2023
    page 87, the same table two years earlier. The server had warmed up (85.5 s for the retrieval,
    3.3 s for the client) and then answered the timed previews before the page was opened.
  - **The answer** is "$50,567 million", which matches the goldset, with one citation,
    `MSFT_2025:p78:table1`, a gold element, and none ungrounded. The cited box was drawn.
  - **The times.** From the page, Enter to the first text was 2.75 s and to the answer 3.15 s. From
    the app, next to the third run's recording (D83):

    | | recorded | asked again, no prepared search | recorded in the third run |
    |---|---|---|---|
    | request to answer | 3,134 ms | 3,791 ms | 10,438 ms |
    | waited for the search | 2,002 ms (of 2,510; begun before Enter) | 2,974 ms | 2,277 ms (of 2,554; begun before Enter) |
    | model | 1,132 ms | 817 ms | 8,161 ms |
    | of that, to its first token | 714 ms | 417 ms | 7,673 ms |
    | ... loading the client | 0 ms | 0 ms | included, not told apart |
    | ... opening the connection | 98 ms | 56 ms | included, not told apart |
    | ... the provider | 616 ms | 361 ms | included, not told apart |
    | tokens read / written | 5,189 / 76 | 5,190 / 76 | 5,189 / 81 |

    - The client's 3.3 s in the warm-up are the number D84 left open.
    - The recorded answer was again the server's first model call, and its model part took 1.1 s.
      The four timed first answers before it, on servers that had not loaded the client, took
      4.5, 4.6, 4.7 and 8.2 s there (D83).
    - The recorded answer took 7.3 s less than the third run's, 7.0 s of it in the wait for the
      model's first token. If the client took as long to load then, that explains 3.3 s. The other
      3.7 s are probably mostly the provider's, whose reply time varies and is not in this project's
      control. Another recording could be slower.
    - The wait for the search was 0.97 s shorter than for the second answer: 0.51 s of the search
      ran before the request, and the search itself took 0.46 s less, probably for the reason in
      D83. Both searches gave the same 12 chunks in the same order with the same scores, and so did
      the third run's.
  - **The choice.** This recording is in the README, not the third run's. The answer, the citation
    and the passages are the same in both. This one shows the app as it is on main and answers
    sooner. It also fits the 8 MB limit at 20 frames per second (7.09 MB at 1440 px), where the
    third run's needed 15. The README names the slower time too.
  - **Preview latency on the real index**: client p50 374 ms, p95 472 ms, max 911 ms over 300
    previews, one at a time (the same texts as in D83); server p50 367 ms, p95 466 ms. In the
    recording, while the browser and the recorder shared the machine, the 16 previews took 0.34 to
    0.91 s on the server.
  - **In the README.** The animation is at the top, with what it shows and how long it took. "The
    demo page" has the still of its last view and both answers' times. Session D's screenshot of
    the old page stays in `results/demo/`.
  - **Committed** unchanged from the session's output: `demo.gif`, `demo_answered.png`,
    `demo_record.json` and `preview_latency.{json,md}`. They are live answers, not results. The run
    hash, `69f1d41182b637c2`, is the top_k_12 run's.

- **D86 (accuracy corrections in the README and docs, wording only; 2026-12-22)**
  - **Why.** Before the animation is merged, the README was read once more the way a sceptical
    reader would. Some statements said too little, and others were no longer true. No run, result,
    table, run id or label changes, the `v1.0-results` tag stays where it is, and nothing was spent.
  - **What the pre-screen was.** The texts called it "a pre-screen" or "a tool" (D53). It was an AI
    model, Claude Opus 5.5, both for the goldset's candidates and for the judge-validation sample.
    It suggested each decision with evidence; the author made every final decision. The questions
    were drafted by Gemini Flash-Lite, which also judges the string answers. The README,
    METHODOLOGY, the datasheet, results/README and FINDINGS now name them.
  - **What the author decided on the goldset**, counted from `review_progress.json` and
    `prescreen.jsonl`: 182 of the 304 candidates reviewed, 79 accepted, 71 edited, 32 rejected. The
    suggestion was on screen for 180 of these decisions, and 178 of them match it. 70 of the 150
    questions carry an edit that the pre-screen proposed. METHODOLOGY had said that the goldset
    "carries nothing from the pre-screen", which was wrong.
  - **The README's summary** no longer counts the judge's agreement among its headline results. It
    is in the section "Headline results", with its kept-50-of-50 line. Next to pipeline C's 76.0%,
    the summary now says that pipeline A with 12 passages scores the same 76.0% and is what the app
    serves, and that C's gain over A with 5 passages is not significant after correction (Holm p
    0.535).
  - **Limitations added.** The same model drafted the questions and judges the string answers. Every
    question names its company and fiscal year, which makes retrieval easier than for open
    questions, and accuracy without that prefix was not measured. There is no held-out set.
  - **Corrected.**
    - The hardware. The official runs used 2 x Tesla T4 on Kaggle, not the laptop's CPU. Every run
      record says `env_profile: cpu_api`, because the harness copies that label from the committed
      `results/env.json`. The records stay as they are; the README and results/README explain it.
    - The models. ColQwen2.5 is in the model table, and the model ids are no longer called
      unverified: `docrag check-models` passed for all four on 2026-12-10 (D40).
    - Finished work that was described as planned: the re-parse, the session times in
      docs/KAGGLE.md, and the open [TBD] entries in METHODOLOGY and the datasheet.
    - "Free tier", where both providers billed every call, and the datasheet's corpus numbers, which
      were those of the first parse (now `29c5c8b1ecc18fe4`).
    - D83 and D85 counted three timed first answers. There were four: 4.5, 4.6, 4.7 and 8.2 s.
    - Descriptions in METHODOLOGY and the datasheet that did not fit the code or the data: how the
      numeric check works, which pages and figures are left out, what the run hash ignores, which
      tables are split by category, what each seed drives, and the commands to reproduce.
    - `.env.example` suggested trying Mistral's free mode first. It has no API access.
  - **Left as they are.** The labels and their recorded times (D67), and the generated plans
    `quota_plan.md` and `index_plan.md`, which keep the wording of the day they were made.
- **D87 (two known scoring errors are disclosed; the official results keep them; 2026-12-22)**
  - **Completed by D89.** The check described here missed two more errors. With the one in the
    numeric check corrected too, one outcome changes, and D89's table replaces the one below.
  - **How they were found.** While the documents were corrected (D86), the stored answers were
    compared with the goldset: the 8 unanswerable questions, and the 33 other questions where at
    least 10 runs share an answer that was counted wrong. For those 33 the gold value was looked up
    again on its page or chart, and all 33 labels are right. The other 109 labels were not looked up
    again.
  - **The gold label of c0255 is wrong.** The question asks for AbbVie's common shares outstanding
    at the end of fiscal 2023 and is labelled unanswerable. The filing gives them: 1,766 million in
    the statement of equity (page 61), and 1,823,046,087 issued less 57,105,354 in treasury on the
    balance sheet (page 60). It is the one goldset question that the pre-screen had suggested
    rejecting, with this evidence; the author accepted it. 23 of the 26 runs answered with a number
    within 0.2% of the filing's and were counted wrong. The 3 that refused (pipeline_B,
    reranker_off, retrieval_sparse) were counted right.
  - **The numeric check misses some right answers.** `numeric_match` compares the last number in an
    answer, and the only units it converts are thousands, millions, billions and trillions.
    - Eight of generator_alt's longer answers state the right value and then another number, for
      example "1,791 restaurants (from 40,031 in 2021 to 41,822 in 2023)". All eight were counted
      wrong. With them its accuracy would be 103 of 150 (68.7%). No other run has such an answer.
    - c0141's gold answer is 2.0 percentage points, as the chart prints it. The filing's text says
      "200 basis points", and so did 23 other runs. They were counted wrong.
    - The opposite did not happen: in all 1,518 numeric answers counted right, the first number is
      right too.
  - **What correcting them would change**, computed from the stored answers, with no file changed
    and no model called (c0255 as 1,766 million at the default tolerance of 1%):

    | run | official | corrected |
    |---|---|---|
    | naive_baseline | 82 of 150 (54.7%) | 84 (56.0%) |
    | base (pipeline A) | 100 (66.7%) | 102 (68.0%) |
    | pipeline_B | 87 (58.0%) | 87 (58.0%) |
    | vision_colqwen | 114 (76.0%) | 116 (77.3%) |
    | pipeline_C | 114 (76.0%) | 116 (77.3%) |
    | top_k_12 | 114 (76.0%) | 116 (77.3%) |
    | generator_alt | 95 (63.3%) | 104 (69.3%) |

    - Every other run gains 0, 1 or 2 questions. generator_alt's difference from base goes from
      -0.033 (10 / 15, raw p 0.424) to +0.013 (11 / 9, raw p 0.824).
    - No accuracy comparison becomes significant or stops being significant. Pipeline C against the
      naive baseline stays at Holm p < 0.001, A against it at 0.055, C against A goes from 0.535 to
      0.510, top_k_12 against A stays at 0.064, and ColQwen2.5 against ColSmol stays at p < 0.001.
    - top_k_12 is close to the threshold, and one question can tip it. If c0255's answers had to
      match the filing within 0.05% instead of 1%, its Holm p would be 0.037.
  - **Decision.** The results are frozen at `v1.0-results` (D75), so the goldset, the database and
    every table stay as they are. The README, METHODOLOGY (section 5), FINDINGS and results/README
    say what is wrong and what it would change, and the datasheet names the wrong label. The scores
    could be corrected from the stored answers without a model call, but that would be a new version
    of the results.
- **D88 (the README checked statement by statement against code and data; 2026-12-22)**
  - **Why.** Before the merge, each statement in the README was checked once more against the code,
    the configs and the stored answers. Only wording changes: no run, result, table, label or run
    id.
  - **Pipeline B's answerer reads text too.** Each retrieved page goes to it as an image together
    with the page's PDF text (`Retriever.text_of`, `Answerer.build_context`). The README and
    FINDINGS had said "as images".
  - **How deep each pipeline looks.** pipeline_B and vision_colqwen retrieve 3 pages per question
    (`vision.top_k_pages`), while the naive baseline, base and pipeline C retrieve 5 passages. The
    two runs' page recall@5 is therefore their recall@3. No text had said so. Over the first 3
    results of each run, from the run files (142 answerable questions, paired permutation test):

    | run | page recall@5 | over the first 3 | against base | against naive |
    |---|---|---|---|---|
    | naive_baseline | 0.503 | 0.426 | -0.250 (p < 0.001) | |
    | base (pipeline A) | 0.739 | 0.676 | | +0.250 (p < 0.001) |
    | pipeline_B | 0.482 | 0.482 | -0.194 (p < 0.001) | +0.056 (p 0.30) |
    | vision_colqwen | 0.736 | 0.736 | +0.060 (p 0.20) | |
    | pipeline_C | 0.764 | 0.701 | +0.025 (p 0.48) | +0.275 (p < 0.001) |

    vision_colqwen against pipeline_B is the same at both depths (+0.254, p < 0.001). No comparison
    changes its outcome.
  - **"12 chunks" is a maximum.** The answerer's context is limited to 6,000 tokens
    (`generation.max_context_tokens`), and chunks that do not fit are left out. All 12 of
    top_k_12's fit for 83 of the 150 questions (10.3 on average), all 8 of top_k_8's for 122 and
    all 5 of base's for 141.
  - **Corrected.**
    - The charts with printed values hold 37% of the values that the VLM read (880 of 2,404), not
      45%.
    - The numeric check accepts a factor of a thousand to a trillion (a missing "million") and
      converts no other unit. Three texts had said that it converts none.
    - Two results hold for pipeline A's arms only: the list of the largest accuracy differences, and
      dense-only retrieval as the one factor with a significant page recall@5 change.
    - The runs repeated in two sessions: 1,115 of the 1,350 answers were identical, and the judge
      had scored 360 of those in both. The texts gave 360 as the number of identical answers. Up to
      six verdicts per run changed; it is the accuracy that moved by at most one question.
    - The page files were compared with Qdrant on two filings, and the peak memory is known for run
      4's 15 runs only.
    - NVDA_2025 holds the largest single axis-read error, not "the largest errors": 26 of the 44
      above 2% are in Johnson & Johnson's ten-year graph (JNJ_2023).
    - The axis-read errors are a small share of the chart's highest value, not a near-constant one:
      the charts' means run from 0.03% to 0.98%.
    - The 34 chart labels were made by confirming or correcting the VLM's rows against the image
      (METHODOLOGY section 7), and every row was confirmed. FINDINGS had called them "the human
      table".
    - FINDINGS' third heading counted "reading charts into tables" among the largest effects. The
      +0.053 comes from adding the VLM's summaries to the tables that base already has.
    - Two differences that are only not significant were called "the same" and "within noise":
      pipeline C's page recall@5 against base's, and page recall@5 without the reranker (raw p
      0.045).
    - The no-answer rule (D60) was set after run 2 had stopped on such answers, before the official
      runs, not before the sweep.
    - For 15 of the 38 chart-reading questions the same page also prints the values in a table.
    - Commands and settings: what `docrag report` rebuilds, which sessions start with `--run`, that
      `docrag serve` needs all 60 filings indexed, that the evaluation refuses `base_paid.yaml`, how
      the two spend caps were set, and the three API settings that `.env.example` left out. All
      indexes of the sweep take about 11 GB, not 8. Nothing reads `DOCRAG_API_CONCURRENCY`, and
      `HF_TOKEN` in `.env` reaches the Hugging Face libraries only through Docker Compose.
    - METHODOLOGY: Docling reads the PDF itself, and the 200 DPI renders serve the figure crops and
      page images. Round 2's candidates go to a file of their own, and `judge-validate --draw` is
      refused in a clone, because the sample is frozen.
    - Three comments in the code said, as METHODOLOGY had (D86), that the goldset carries nothing
      from the pre-screen.
- **D89 (two more scoring errors, one of which would change an outcome; the official results keep
  them; 2026-12-23)**
  - **Why D87 missed them.** It had looked at wrong answers that at least 10 runs share, and had
    compared the numbers in an answer together with their sign. An error in only a few runs, or a
    question to which the runs gave many different answers, escaped it. This time every numeric
    answer counted wrong was searched for the gold value in any sign and scale, and the text of all
    150 questions was compared with its draft and with the pre-screen's proposed edit. There are no
    further cases of either kind.
  - **The numeric check reads an amount in parentheses as negative.** `parse_numbers` follows the
    convention of financial statements, so "$(239) million" becomes -239 million and does not match
    239. Two of D87's eight answers of generator_alt (c0139, c0140) repeat the right amount in
    parentheses and failed for this reason. Eleven more right answers in ten runs were counted
    wrong:
    - c0028 (gold $547 million): pipeline_C, reranker_off, table_repr_linearized and
      table_repr_markdown;
    - c0068 (gold 146): generator_alt and pipeline_C;
    - c0139 (gold 239): base, chart_vlm_table_summary, chunking_fixed and qt_multi_query;
    - c0140 (gold 43929): qt_rewrite.
  - **c0198 lost its question text.** It reads only "In Cisco's fiscal 2025 Form 10-K: p". It was
    drafted as "What is the approximate number of employees located in the United States as of July
    26, 2025?", and the pre-screen proposed a corrected answer, 40,773 instead of 40,686. The review
    stored that answer, and a single "p" as the question: probably the key that takes a proposed
    edit, typed at the prompt for the question. No run found the page, and all 26 were counted
    wrong.
  - **What correcting them would change**, together with D87's errors, computed from the stored
    answers, with no file changed and no model called. c0198 stays counted wrong here, because no
    run was asked the real question:

    | run | official | corrected |
    |---|---|---|
    | naive_baseline | 82 of 150 (54.7%) | 84 (56.0%) |
    | base (pipeline A) | 100 (66.7%) | 103 (68.7%) |
    | pipeline_B | 87 (58.0%) | 87 (58.0%) |
    | vision_colqwen | 114 (76.0%) | 116 (77.3%) |
    | pipeline_C | 114 (76.0%) | 118 (78.7%) |
    | top_k_12 | 114 (76.0%) | 116 (77.3%) |
    | generator_alt | 95 (63.3%) | 105 (70.0%) |

    - generator_alt gains 10 questions, pipeline_C 4, base and five other runs 3, the rest 0 to 2.
    - **Pipeline A's accuracy gain over the naive baseline would be significant**: 40 wins / 21
      losses instead of 39 / 21, raw p 0.020 instead of 0.027, Holm p 0.041 instead of 0.055. A
      single answer decides that, base's "$(239) million" on c0139.
    - No other comparison changes its outcome. Pipeline C against the naive baseline stays at Holm
      p < 0.001 and ColQwen2.5 against ColSmol at p < 0.001. C against A goes from Holm p 0.535 to
      0.311, top_k_12 against A from 0.064 to 0.111, and no arm differs significantly from base.
      generator_alt's difference from base is +0.013 (10 / 8, raw p 0.815).
    - The outcomes are the same whether c0255 is scored with a tolerance of 1%, 0.05% or 0.001%.
      D87's 0.037 for top_k_12 at 0.05% becomes 0.064 once the parentheses are corrected.
    - Without c0198 every accuracy would be 0.4 to 0.5 points higher, and no accuracy comparison
      would change. Repaired and answered again, it could tip pipeline A against the naive baseline
      back: if only the naive baseline got it right, 40 / 22 would give Holm p 0.060.
  - **Decision.** As in D87, the results stay frozen at `v1.0-results`, and the goldset, the
    database, the tables and the scoring code stay as they are. The README, METHODOLOGY (section 5),
    FINDINGS and results/README say what is wrong and what it would change; the datasheet names the
    wrong label and the broken question. Corrected scores would be a new version of the results. The
    label and the numeric check need no model call for that; c0198 needs new answers from every run.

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

### Free-tier pass, Task 7 — pipeline A smoke test on real filings (2026-11-17)
- `scripts/smoke_pipeline_a.py`: AAPL_2023, ABBV_2023, COST_2023 (247 pages), stub enrichment, all four
  chunking strategies, offline hash embedder, index in an isolated `_smoke` scratch directory (deleted after),
  six questions through pipeline A with the stub LLM. Report: `results/tables/smoke_pipeline_a.md`.
  Runtime: 34 min with the scratch index on D:, 40 s on C: (see D26).
- Chunks per filing (AAPL / ABBV / COST): fixed 173 / 371 / 173; layout 344 / 574 / 307; parent 563 / 866 / 499
  (of which 344 / 575 / 307 embedded); semantic 559 / 1,144 / 659. Text-chunk tokens p50 / p95: fixed ~260 / 510,
  layout ~105-142 / ~500, semantic ~50-65 / 263-385; text chunks never exceed 512 after D25.
- Every check passed after the fixes: no table split across chunks, no empty chunk, no chunk without element
  ids or pages, no element id or page that does not exist, no text element lost; all 24 answers (6 questions x
  4 strategies) cited element ids that resolve to a real element on a real page of the right filing and that
  were in the shown context. With the stub LLM this checks plumbing, not answer quality.
- Bugs found and fixed: D24 (mojibake, 54 filings), D25 (semantic over-budget chunks, U+FFFD at window cuts,
  1.3 s per API call in the usage ledger), D26 (embedded Qdrant at 655 ms/point on D:, made configurable).
- **Design-level findings (reported, not changed)**, counted over all 60 filings with chunking only:
  - Headings: Docling labels 16,171 elements as headings (every risk-factor title, many bold lines). `layout`
    starts a chunk at every heading, so 3,080 of its 19,982 text chunks (15%) contain only a heading and 2,176
    have fewer than 10 tokens of body; 3,520 headings are followed by another heading, a table or a figure.
    `layout` never separates a heading from the text that follows it (224 cases are cuts inside an oversized
    group).
  - `parent`: 14,355 of 19,996 children (72%) have exactly their parent's text, because parents are also cut at
    headings and most hold a single child. The parent arm differs from `layout` for about a quarter of the
    chunks, so expect a small measured effect; that is a property of this design, not evidence about
    small-to-big retrieval in general.
  - `semantic` (hash embedder, so boundaries will move with BGE-M3): 61,756 chunks, twice `layout`; 11,875
    heading-only and 18,415 near-empty chunks; 6,477 headings end up in a different chunk from their body.
  - Tables: 797 of 4,786 table chunks exceed `chunk_tokens` (by design they are never split) and 197 exceed the
    embedder's `max_length` of 1,024 tokens, so only their first 1,024 tokens are embedded (the table-summary
    chunk of `markdown_summary` mitigates this). None exceeds the 6,000-token generation context.
  - Figures: 318 of 512 figure chunks contain only the placeholder "Figure on page N": the figures below
    `min_figure_area_px` (logos, signatures) are not read by the VLM but are still indexed.
  - 2,627 duplicate chunk texts in `layout` (repeated company-name headers, repeated table titles).

### Kaggle Session 0 — layout v3 parse (done 2026-12-10)
- Kernel `docrag-s0-layout`, commit 8fcc81e, Tesla T4, 0.94 h (layout parse 55.9 min, corpus statistics 0.1 min).
  The first `--run` (17:46 UTC) was cancelled while still queued; the re-push ran at once (18:45 UTC).
- Layout signature `29c5c8b1ecc18fe4`: 60/60 filings, 6,447 pages (page images at 200 dpi), 64,883 elements
  (text 36,838, headings 16,151, tables 4,751, figures 407).
- Mojibake: 0 elements repaired (39,783 before the encoding fix), so `ingest.repair_mojibake` is now `false` in
  both base configs (D34's switch). The layout signature does not include it; the parse signature does, so the
  enrichment of Session E runs with the repair off.
- Spend: $0 in the session (stub enrichment); total so far $0.0086 (Gemini $0.0055, Mistral $0.0031), all from
  the laptop's model checks.

### Kaggle Session E — first start failed (2026-12-10 20:05 UTC)
- `docrag kaggle push E --run` (f927c11) stopped after 14 s, before installing anything ($0): "secrets attached:
  []". Session 0's log shows the same, although the owner had attached the secrets to both notebooks: Kaggle
  gives Kaggle Secrets only to runs started from the notebook editor, never to runs started by `kaggle kernels
  push` (no secrets field in the CLI; kaggle-cli issue #582). Sessions that need keys (E, B) are now pushed
  without `--run` and started from the editor (Save Version -> Save & Run All); `push --run` refuses them with
  those steps, and `docrag next` shows them. A (no keys) still starts from the CLI. The notebook now also
  prints the exception type per missing secret (never a value).

## Open questions
- API keys are required from Phase 3 onward (and for the non-stub Phase 2 run). See the stop notice.
