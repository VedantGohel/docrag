# Methodology

This document describes how the evaluation set was built, how runs are identified and
compared, how the LLM judge was validated, and how to reproduce every number in
`docs/FINDINGS.md` and `README.md`.

> Numbers marked **[TBD]** are filled in by `make report` once the ablation sweep has run on
> the verified goldset. Everything else describes the fixed design.

## 1. Corpus

* Source: SEC EDGAR, form 10-K, fiscal years 2023-2025, 20 large-cap companies in three
  sectors (technology, healthcare, consumer). Financials were excluded because their filings
  run 300+ pages, which is infeasible for CPU-only layout parsing in the project's time budget.
* Acquisition (`docrag acquire`): the EDGAR submissions API selects the most recent original
  10-K (no 10-K/A) per fiscal year, where fiscal year = calendar year of the period end date.
  The primary iXBRL HTML document and every referenced image are downloaded with a
  descriptive User-Agent at <= 8 requests/second, image references are rewritten to local
  files, and headless Chromium prints the page to Letter-size PDF (scale 0.9, 0.6 in margins).
  Chromium never contacts sec.gov.
* Result: 60 filings, 6,521 pages; `data/raw/manifest.json` records cik, ticker, company,
  fiscal year, form type, accession, filing date, URL and page count per document.

## 2. Parsing

* Naive baseline parser: PyMuPDF text dump, one element per page.
* Pipeline A parser: Docling layout detection + TableFormer (FAST mode, see PROGRESS.md D9)
  at 200 DPI page renders. Elements are typed (text, heading, list_item, caption, footnote,
  page_header, page_footer, table, figure, other) with page-normalised bounding boxes and a
  section path built from the 10-K heading hierarchy (PART > Item N. > subsection).
* Enrichment (cached by SHA-256 of crop bytes + prompt version + model): each figure crop is
  read by a VLM into `{chart_type, title, axis_labels, units, legend, data_table, caption,
  summary, confidence}`; each table with >= 2 rows and >= 2 columns receives a 2-3 sentence
  LLM summary that is indexed as a separate vector pointing at the same element.
* Element ids are deterministic: `<doc_id>:p<page>:<type><n>`.

## 3. Evaluation set construction

### 3.1 Stratified page sampling

Every parsed page is assigned to exactly one stratum:

| stratum | rule |
|---|---|
| figure | at least one figure the VLM classified as a chart (not `not_a_chart`/`diagram`) with a non-empty data table |
| table  | no qualifying figure and at least one table with >= 2 rows |
| text   | neither, and >= 800 characters of running text |

Pages are sampled with a fixed seed (`run.seed`, 42), round-robin across documents so no
single filing dominates a category. Categories draw from strata as follows: text_lookup from
text pages; table_lookup and numeric_computation from table pages; chart_reading from figure
pages; multi_hop from table or figure pages; unanswerable from any stratum.

### 3.2 Candidate generation

A question-generating VLM proposes two Q/A pairs per sampled page. **The generator is a
different model family from the answerer** (`gpt-5-mini` via the OpenAI SDK vs Claude via the
Anthropic SDK); `PipelineConfig.assert_generator_differs_from_answerer()` runs at the start of
candidate generation and of every evaluation run, so a circular eval cannot happen silently.
The generator sees the page image plus a menu of the page's element ids and must cite the
element ids it used; ids not on that page are dropped. Near-duplicate questions are removed.

Target mix for 260 candidates: text_lookup 20%, table_lookup 25%, chart_reading 25%,
multi_hop 15%, numeric_computation 10%, unanswerable 5%. Target after review: 150 survivors.

### 3.3 Human verification

`docrag eval-review` shows each candidate with the source page (gold elements outlined) in the
system image viewer. Decisions: accept, edit (answer, type, tolerance, category, difficulty,
pages, elements, notes), reject, skip, quit. Progress is saved after every decision;
`data/eval/goldset.jsonl` is regenerated from accepted + edited candidates with `verified_by`.

Final goldset composition: **[TBD]** (per category, per answer type, per difficulty; see
`docs/DATASHEET.md`).

## 4. Runs, hashing, and the one-factor rule

* A run is fully identified by `run_hash` = SHA-256 (first 16 hex chars) of the canonical
  JSON of the resolved config, excluding `run.name`, `run.notes`, `run.arm_kind`. It is the
  primary key of `results/runs.duckdb::runs`.
* `configs/base.yaml` is the base pipeline; each `configs/ablations/*.yaml` overrides exactly
  one factor. `ablation_factor()` computes the set of changed dotted keys and rejects an arm
  that touches keys outside a single factor group; the test suite runs this check for every
  arm file, and `docrag ablate` runs it again before spending anything.
* Factor groups: chunking(4) table_repr(4) chart_handling(4) embedder(3) retrieval_mode(3)
  reranker(2) query_transform(4) pipeline(3) top_k(4) generator(2) = 33 arms incl. base, plus
  the naive baseline (multi-factor by design, flagged `arm_kind: baseline`).
* Indexes are shared between arms that have the same `index_signature` (corpus + ingest +
  chunking + embedder), and enrichment is shared across all arms with the same
  `parse_signature`; only the factor under test changes.

## 5. Metrics

Retrieval (answerable questions only): element-level recall@k and page-level recall@k for
k in {1, 3, 5, 10}, nDCG@10 (binary relevance, ideal DCG over min(|gold|, k) slots), MRR.
For pipeline B a retrieved page carries every element on that page, so element recall for B
is a page-level quantity by construction; compare pipelines on page recall.

Generation: numeric exact match with the question's relative tolerance (default 1%),
tolerant of 1e3/1e6/1e9 scale differences; boolean match; LLM judge for string answers;
refusal accuracy on unanswerables; false-refusal rate on answerables; citation precision
(cited element ids that were actually shown); ungrounded-citation rate. `accuracy` counts a
question correct when its type-appropriate check passes; unanswerables count as correct only
when the system refused.

Systems: p50/p95 end-to-end latency, cost per query (from token usage at configured prices),
index size, ingestion wall-clock.

Every run row stores per-category breakdowns; report tables never show aggregates alone.

## 6. Judge validation

`docrag judge-validate` samples 50 judged string answers from the base run (seeded), shows the
human the question, gold answer and prediction **without** the judge's verdict, and records a
correct/incorrect label. Cohen's kappa between human and judge is reported in the README; if
kappa < 0.6 the README says so and judge-based numbers are flagged as weak.

Result: kappa = **[TBD]** on n = **[TBD]**.

## 7. Chart hallucination study

`docrag chart-label` samples 40 charts (round-robin over VLM-assigned chart types, seeded),
opens each crop, and asks the labeler to confirm or correct each row of the VLM's data table
(or mark it fabricated) and to add missing rows. Scoring per chart type: values within 2%
relative tolerance, wrong values, fabricated values, missing values, mean absolute relative
error, and hallucination rate = (wrong + fabricated) / (compared + fabricated).

## 8. Reproduction

```powershell
.\scripts\bootstrap.ps1                 # uv, python, deps, chromium, env.json, tests
Copy-Item .env.example .env             # fill ANTHROPIC_API_KEY and OPENAI_API_KEY
uv run docrag acquire                   # 60 filings (~10 min)
uv run docrag ingest                    # layout (~10 h CPU) + enrichment (cached API calls)
uv run docrag eval-candidates           # 260 candidates -> data/eval/candidates.jsonl
uv run docrag eval-review               # human verification -> data/eval/goldset.jsonl
uv run docrag ablate --dry-run          # validates arms, projects spend against the ceiling
uv run python scripts/run_ablations.py  # all arms -> results/runs.duckdb, tables, figures
uv run docrag judge-validate            # kappa
uv run docrag chart-label               # chart ground truth -> hallucination table
uv run docrag report                    # regenerate results/tables and results/figures
```

Seeds: `run.seed` (42) drives page sampling, chart sampling and judge-validation sampling.
Model calls use temperature 0 where the provider allows it and are content-cached, so a
re-run reproduces the committed results without new API calls as long as `data/cache` is
present; with a cold cache, provider nondeterminism can move individual answers.
