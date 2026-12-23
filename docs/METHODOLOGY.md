# Methodology

This document describes how the evaluation set was built, how runs are identified and
compared, how the LLM judge was validated, and how to reproduce every number in
`docs/FINDINGS.md` and `README.md`.

> The evaluation is finished and its results are frozen at the `v1.0-results` tag. This document
> describes it as it was run; where a step was first planned differently, it says so.

## 1. Corpus

* Source: SEC EDGAR, form 10-K, fiscal years 2023-2025, 21 large-cap companies in three
  sectors (technology, healthcare, consumer). Financials were excluded because their filings
  run 300+ pages, which was infeasible for the CPU-only layout parsing planned at the time.
* Acquisition (`docrag acquire`): the EDGAR submissions API selects the most recent original
  10-K (no 10-K/A) per fiscal year, where fiscal year = calendar year of the period end date.
  The primary iXBRL HTML document and every referenced image are downloaded with a
  descriptive User-Agent at <= 8 requests/second, image references are rewritten to local
  files, and headless Chromium prints the page to Letter-size PDF (scale 0.9, 0.6 in margins).
  Chromium never contacts sec.gov.
* Result: 60 filings, 6,447 pages in the UTF-8 re-render that every official run used (the first
  render, with an encoding bug, had 6,521; PROGRESS.md D24, D34). `data/raw/manifest.json` records
  cik, ticker, company, fiscal year, form type, accession, filing date, URL and page count per
  document.

## 2. Parsing

* Naive baseline parser: PyMuPDF text dump, one element per page.
* Pipeline A parser: Docling layout detection + TableFormer (FAST mode, see PROGRESS.md D9), run
  on the PDF itself; the figure crops are cut from separate 200 DPI renders of the pages. Elements
  are typed (text, heading, list_item, caption, footnote, page_header, page_footer, table, figure,
  other) with page-normalised bounding boxes and a section path built from the 10-K heading
  hierarchy (PART > Item N. > subsection).
* Enrichment (cached by SHA-256 of crop bytes + prompt version + model): each figure crop of at
  least 40,000 px (177 of the 407 figures) is read by a VLM into `{chart_type, title,
  axis_labels, units, legend, data_table, caption, summary, confidence}`; each table with >= 2
  rows and >= 2 columns receives a 2-3 sentence LLM summary that is indexed as a separate vector
  pointing at the same element.
* Element ids are deterministic: `<doc_id>:p<page>:<type><n>`.

## 3. Evaluation set construction

In short: an LLM (Gemini Flash-Lite) drafted the questions, an AI model (Claude Opus 5.5)
pre-screened them and suggested a decision on each, and the author made every decision.

### 3.1 Stratified page sampling

Every parsed page is assigned to at most one stratum (462 of the 6,447 pages fit none and were
never sampled):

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
different model family from the answerer** (Gemini Flash-Lite, `gemini-3.5-flash-lite`, family
`google`, vs Mistral Small, family `mistral`; see section 9);
`PipelineConfig.assert_generator_differs_from_answerer()` runs at the start of candidate generation
and of every evaluation run, so a circular eval cannot happen silently. The generator is not
independent of the judge: the same model later grades the string answers (section 6).
The generator sees the page image plus a menu of the page's element ids and must cite the
element ids it used; ids not on that page are dropped. A question that repeats an earlier one
word for word is dropped; near-duplicates were left to the pre-screen (section 3.3).

Target mix for 260 candidates: text_lookup 20%, table_lookup 25%, chart_reading 25%,
multi_hop 15%, numeric_computation 10%, unanswerable 5%. Target after review: 150 survivors.
Round 1 (seed 42) gave 259 candidates: 52 text_lookup, 64 table_lookup, 65 chart_reading, 39
multi_hop, 26 numeric_computation and 13 unanswerable (PROGRESS.md D48).

Round 2 (PROGRESS.md D55). The pre-screen left multi_hop and unanswerable short of their quotas:
most round-1 multi_hop candidates were single lookups, and 9 of the 13 unanswerable ones are
answered in the filing. A second round added 30 multi_hop and 15 unanswerable candidates, 304 in
all, with the same generator, prompts and seeded page sampling (seed 43; pages round 1 used were
left out), plus one rule per category checked in code before a candidate is kept. A multi_hop
question must combine two facts from the same filing in two different elements of the page; one
citing fewer than two is dropped. An unanswerable question must be plausible for that filing, and
the generator names its key term and at least two synonyms; every term is searched in the whole
filing's PDF text (any case; hyphens, spaces and line breaks alike; plurals and longer word forms
count), and a question is dropped if any term occurs. Dropped proposals are kept with their reason.
The pre-screen's wider search still found 5 of these 15 questions answerable.

### 3.3 Verification by the author

`docrag eval-review` shows each candidate with the source page (gold elements outlined) in the
system image viewer. Decisions: accept, edit (question, answer, type, tolerance, category,
difficulty, pages, elements, notes), reject, skip, quit. Progress is saved after every decision;
`data/eval/goldset.jsonl` is regenerated from accepted + edited candidates with `verified_by`.
`docrag eval-review --target 150` fills per-category quotas (the target split by the planned
mix: 30 text lookup, 37 table lookup, 38 chart reading, 22 multi-hop, 15 numeric computation,
8 unanswerable) instead of walking the candidates file, which is grouped by category: categories
are interleaved at random (seed `run.seed` = 42, weighted by the slots each still needs, so a
resumed review continues as an uninterrupted one), candidates within a category come in a seeded
shuffle, a category at its quota is not offered again, and the review stops at 150 verified,
never more. Shortfall rule: a category that runs out of candidates below its quota keeps what it
has, and its unfilled slots go to the categories that still have candidates, in proportion to
their targets (largest remainder); the review announces it. With `--assist`, a candidate whose proposed edit moves it
to another category is drawn for that category, so it is not offered while that category is at
its quota. The sweep is costed for the verified
count, so verifying far more than planned would not fit the budget (PROGRESS.md D48).

Retrieval searches all 60 filings, and most generated questions do not name the company: of round
1's 259 candidates, 48 name it, and 88 name neither the company nor the year. Every goldset
question is therefore scoped to its filing with one fixed prefix, "In Alphabet's fiscal 2024 Form
10-K: ...", added when the goldset is written and shown as such in the review, the same for every
question and pipeline
(PROGRESS.md D50). The prefix makes retrieval easier than for open questions, and accuracy without
it was not measured. For unanswerable candidates the review also shows the filing's PDF path and
the elements with the most keyword hits, so the reviewer can confirm the answer is absent.

**The pre-screen was an AI model, Claude Opus 5.5.** It suggested a decision on every candidate,
with evidence; the author made every final decision (PROGRESS.md D53, D86). It checked the answer
against the evidence (numbers digit by digit, with units and the year column) and the question for
one clear answer and the right category. It flagged page-number and unspecific questions and
near-duplicates, gave "the page / table / chart" a specific rewording, searched the PDF for the key
term and synonyms of unanswerable candidates, and looked at the crop for every chart and table
question. Each record holds a recommendation (accept, edit, reject), any proposed edit and its
evidence (a quote or number and its page). The records are in `data/eval/prescreen.jsonl`, which is
not in the repository.

`docrag eval-review --target 150 --assist` shows the suggestion next to the candidate. The author
types every decision (Enter alone does nothing; `p` takes the proposed edit as shown), and the
goldset records the author as `verified_by`. The author's review protocol: reject questions that ask
for page numbers or cannot be made specific, reword "the page / table / chart" when the fix is
obvious, reject unanswerable candidates whose answer is in the filing (no reclassification), accept
only after checking the answer against the evidence (D52).

What the author decided: 182 of the 304 candidates were reviewed until the quotas were full, with 79
accepted, 71 edited and 32 rejected. The first two decisions were made without the pre-screen on
screen. Of the other 180, 178 match its suggestion: 76 accepted, 70 edited exactly as proposed and
32 rejected. The two that differ are c0198, whose question text was lost in the edit, and c0255,
which the pre-screen had suggested rejecting and whose label is wrong (section 5, "Known scoring
errors"). So 70 of the 150 questions carry an edit exactly as the pre-screen proposed it.

Final goldset composition (150 questions; more in `docs/DATASHEET.md`):

- category: 30 text_lookup, 37 table_lookup, 38 chart_reading, 22 multi_hop, 15
  numeric_computation, 8 unanswerable;
- answer type: 91 numeric, 50 string, 1 boolean, 8 unanswerable;
- difficulty: 89 easy, 59 medium, 2 hard.

There is no held-out set: every arm was compared on these 150 questions.

## 4. Runs, hashing, and the one-factor rule

* A run is fully identified by `run_hash` = SHA-256 (first 16 hex chars) of the canonical
  JSON of the resolved config. It leaves out what cannot change a result: `run.name`, `run.notes`,
  `run.arm_kind`, `run.reference`, the models' rate `limits`, the `workers` counts, `planning` and
  `offload`. It is the primary key of `results/runs.duckdb::runs`.
* `configs/base.yaml` is the base pipeline; each `configs/ablations/*.yaml` except the naive
  baseline's overrides exactly one factor, of base or, for vision_colqwen, of pipeline_B (its
  `run.reference`). `ablation_factor()` computes the set of changed dotted keys and rejects an arm
  that touches keys outside a single factor group; the test suite runs this check for every
  arm file, and `docrag ablate` runs it again before spending anything.
* Factor groups, with their number of settings (base's included): chunking(4) table_repr(4)
  chart_handling(4) embedder(3) retrieval_mode(3) reranker(2) query_transform(4) pipeline(3)
  top_k(4) generator(2). That makes 23 one-factor arms. With base, the naive baseline (multi-factor
  by design, flagged `arm_kind: baseline`) and vision_colqwen (pipeline B with one factor changed,
  its page embedder) there are 26 runs.
* Indexes are shared between arms that have the same `index_signature` (corpus + ingest +
  chunking + embedder), and enrichment is shared across all arms with the same
  `parse_signature`; only the factor under test changes.

## 5. Metrics

Retrieval (answerable questions only): element-level recall@k and page-level recall@k for
k in {1, 3, 5, 10}, nDCG@10 (binary relevance, ideal DCG over min(|gold|, k) slots), MRR.
For pipeline B a retrieved page carries every element on that page, so element recall for B
is a page-level quantity by construction; compare pipelines on page recall. Pipeline B and
vision_colqwen retrieve 3 pages per question (`vision.top_k_pages`), while base, the naive baseline
and pipeline C retrieve 5 passages (`retrieval.top_k`), so the two runs' page recall@5 is their
recall@3 (PROGRESS.md D88 compares all of them over the first 3 results).
The naive baseline parses one element per page (PyMuPDF text, ids `<doc>:p<N>:text0`), so its
element ids cannot match the layout parse's gold ids (6 of 185 have that form): its element
recall, nDCG@10 and MRR are not comparable, although the tables print them; it is compared on page
recall (PROGRESS.md D62).

Page search (pipelines B and C, the vision arm): a page is a set of patch vectors, and its score
is MaxSim, the sum over the query's token vectors of the best cosine with any of the page's
patch vectors. It is computed exactly over every page of the corpus, with no approximate
index. Since D63 the vectors are read from one float32 file per page embedder instead of
embedded Qdrant, with the same arithmetic as Qdrant's cosine MaxSim (tested: same top-k pages,
scores within 1e-5; checked on the real vectors before run 4). Equal scores are ranked by page
order.

The answerer gets the retrieved passages in rank order, up to 6,000 tokens
(`generation.max_context_tokens`); a passage that does not fit is left out, and of a page only the
image is kept. All 5 of base's passages fit for 141 of the 150 questions, and all 12 of top_k_12's
for 83.

Generation: a numeric check, which compares the last number in the answer with the gold number
within the question's relative tolerance (default 1%), accepts factors of 1e3, 1e6, 1e9 and 1e12,
and converts no other unit; boolean match; LLM judge for string answers; refusal accuracy on
unanswerables; false-refusal rate on answerables; citation precision (cited element ids that were
actually shown) and ungrounded-citation rate, whose values in the sweep are bounds (PROGRESS.md
D69). `accuracy` counts a question correct when its type-appropriate check passes; unanswerables
count as correct only when the system refused, which its structured reply states in a field of its
own. A refusal to an answerable question is incorrect without a judge call,
so the judge sees only string answers that are neither a refusal nor a no-answer;
`results/tables/scoring_scope.md` counts, per run, how every answer was scored, and judge
validation (section 6) covers the judged answers only.

No-answers: an answerer reply that was billed but is unusable (cut off by the token cap,
invalid JSON) is a no-answer. It counts as incorrect whatever the question type (an
unanswerable included: it is not a refusal), is never sent to the judge, keeps its cost, and is
counted per run (`NoAns` in the report). Retrieval metrics for that question are scored as
usual, since retrieval happened. A run with no-answers is still a complete run (PROGRESS.md D60).

**Known scoring errors.** They were found on 2026-12-22, after the results were frozen (PROGRESS.md
D87, D89). The official results keep them.

- *One gold label is wrong.* c0255 asks for AbbVie's common shares outstanding at the end of
  fiscal 2023 and is labelled unanswerable, but the filing gives the number: 1,766 million (page
  61). It is the one question in the goldset that the pre-screen had suggested rejecting. 23 of the
  26 runs answered with a number within 0.2% of the filing's and were counted wrong; the 3 that
  refused (pipeline_B, reranker_off, retrieval_sparse) were counted right.
- *One question lost its text.* c0198 reads only "In Cisco's fiscal 2025 Form 10-K: p". It was
  drafted as "What is the approximate number of employees located in the United States as of July
  26, 2025?" (page 11). In the review a single "p" was stored as the question, probably the key that
  takes a proposed edit, typed at the wrong prompt. No run found the page, and all 26 were counted
  wrong.
- *The numeric check misses some right answers.* It reads only the last number, converts no unit
  beyond the four factors above, and reads an amount in parentheses as negative, as in financial
  statements.
  - Eight of generator_alt's longer answers state the right value and then another number, or (c0139
    and c0140) the same amount again in parentheses.
  - On c0141, whose gold answer is 2.0 percentage points, 23 other runs answered "200 basis points",
    as the filing's text puts it.
  - Eleven more answers in ten runs give the right amount in parentheses, for example
    "$(239) million" for 239 (c0028, c0068, c0139, c0140).
  - The opposite did not happen: in every numeric answer counted right, the first number is right
    too, and no sign or unit contradicts the gold answer.
- *Effect.* With the label and the numeric check corrected, generator_alt gains 10 of the 150
  questions, pipeline_C 4 and every other run between 0 and 3. One accuracy comparison changes its
  outcome: pipeline A's gain over the naive baseline becomes significant, with Holm p 0.041 instead
  of 0.055 (40 wins / 21 losses instead of 39 / 21). A single answer decides that, base's
  "$(239) million" on c0139. No other comparison becomes significant or stops being significant;
  top_k_12 against base goes from Holm p 0.064 to 0.111. The outcomes are the same whether c0255 is
  scored with a tolerance of 1%, 0.05% or 0.001%. Leaving c0198 out changes no accuracy comparison,
  because every run was counted wrong on it. Repairing it needs new answers, and those could tip
  the comparison of pipeline A with the naive baseline again.
- *What was checked.* The 8 unanswerable questions, and the 33 others where at least 10 runs share
  an answer that was counted wrong, were looked up again in the filings. Those 33 labels are
  right. The other 109 were not looked up again. Every numeric answer counted wrong was searched for
  the gold value in any sign and scale, and all 150 question texts were compared with their drafts
  and with the pre-screen's proposed edits.

Systems: p50/p95 end-to-end latency, cost per query (from token usage at configured prices),
index size, and the time to build the run's index ("ingest wall-clock" in the tables: chunking and
storing, with the embeddings read from the cache; parsing, enrichment and embedding are not in it).

Every run row stores per-category breakdowns. Accuracy, citation precision, element recall@5 and
page recall@5 also have tables by category (`results/tables/per_category_*.md`).

Significance (`results/tables/significance.md`): every run is compared with base on the same
verified questions (paired). Accuracy uses the exact McNemar test on the discordant questions
(one run right, the other wrong) with a paired bootstrap 95% interval for the difference; the
retrieval metrics (element and page recall@5, nDCG@10, MRR) use a two-sided paired sign-flip
permutation test (10,000 resamples). p-values are Holm-adjusted over all 25 non-base arms
compared with base, one family per metric, and the raw p is shown next to them. This family was
set by the author on 2026-12-20 (PROGRESS.md D62); the Holm paragraph was first written after
run 2's results, so it is not a pre-registered choice. The vision arm vs pipeline B (ColQwen2.5
vs ColSmol, `run.reference`) is a separate family of one (raw p). Pipelines A (base), B and C
vs the naive baseline (`results/tables/significance_vs_naive.md`) are a third family: accuracy
and page recall@5, Holm over those three comparisons only, no other arm in it. The FINDINGS
skeleton pre-specified this anchor on 2026-09-18 (the naive baseline "anchors every
comparison"); the table was added on 2026-12-20, after the results were known (PROGRESS.md
D65). Element recall is not in it: the naive baseline's element ids are not comparable (section
5). Resampling uses fixed seeds.
Eleven runs, base among them, come from Session B run 3 and the other 15 from run 4, a
separate session. The Mistral answerer is not deterministic at temperature 0. Between two sessions
with identical retrieval and prompts, up to six verdicts per run changed, and a run's accuracy
moved by at most one question; a run-4 arm vs base carries that noise.

## 6. Judge validation

The judge is a different model family from the answerer (Gemini Flash-Lite judging Mistral
answers), asserted at the start of every evaluation stage by
`PipelineConfig.assert_judge_differs_from_answerer()`: a judge from the answerer's own family
tends to prefer that family's phrasing and errors (self-preference). It is the same model that
drafted the questions (section 3.2). Only string answers are judged; numeric, boolean and
unanswerable questions are scored without the LLM.

`docrag judge-validate` checks the judge on the answers behind the reported results: a sample
drawn from every official run, not from the base run alone (PROGRESS.md D64). The author decided
this on 2026-12-20, before the sample was drawn and before any judge-validation label existed.

- **Pool.** Every judged string answer of the 26 runs in the results database. A no-answer (D60)
  is never judged and is left out. Answers to the same question with the same prediction after
  normalization (Unicode NFKC, whitespace runs collapsed to one space, ends stripped, casefolded)
  are one item.
- **Draw.** Once every run of the sweep is in the database, and only once. The items are sorted
  by key and shuffled with seed 42. Each is credited to one of the runs that gave it and still
  has room (at most 3 items per run; the same seeded generator picks the run), until 50 items
  are drawn. Each item records the run it was drawn for and every run that gave it, and carries
  no verdict. The sample file is written once and made read-only, and its SHA-256 goes into a
  manifest before the pre-screen is written.
- **Pre-screen.** An AI model (Claude Opus 5.5) suggested one label per item, with reasons and
  evidence. It worked from the frozen sample (each record names the sample's SHA-256), never from
  the judge's verdict.
- **Labels.** `--assist` shows only the question, the gold answer, the prediction, the evidence
  and the suggestion: no verdict and no run name. The author types every label (Enter alone does
  nothing). Only the author's labels are stored; the suggestions stay in the pre-screen file.
- **Score.** The judge's verdicts are read from the results database only after the labels are
  stored: for each item, the verdict on the run it was drawn for. Reported:
  - raw agreement with a Wilson 95% interval, and Cohen's kappa;
  - the 2x2 table (judge vs author) and the counts of each label;
  - agreement by run family, by the run each item was drawn for: text pipelines; vision arms
    (pipelines B and C, with either page embedder); generator_alt. A family with at least 10
    items gets its agreement and interval; a smaller one gets its counts only;
  - how often the author changed the suggestion;
  - how many items' runs got different verdicts.

The scored items are stored in `results/runs.duckdb`, so `docrag report` rebuilds the table. If
kappa < 0.6, the README says so and flags the judge-based numbers as weak.

Result (`results/tables/judge_validation.md`): kappa = **0.959** on n = **50**.
- Raw agreement: 98.0% (49/50; Wilson 95% CI 89.5% to 99.6%).
- Pre-screen suggestions: the author kept 50 and changed 0 of 50 (0.0% changed).

## 7. Chart hallucination study

`docrag chart-label` samples 40 charts (round-robin over VLM-assigned chart types, seeded),
opens each crop, and asks the labeler to confirm or correct each row of the VLM's data table
(or mark it fabricated) and to add missing rows. Scoring per chart type: values within 2%
relative tolerance, wrong values, fabricated values, missing values, mean absolute relative
error, and hallucination rate = (wrong + fabricated) / (compared + fabricated).

The author labeled all 40. Six of them are line charts whose values have to be read off the axis.
Their labels hold the VLM's own estimates, so every chart-label metric leaves them out (PROGRESS.md
D49). That leaves 34 hand-checked charts with 372 printed values
(`results/tables/chart_hallucination.md`). Values read off an axis are scored against the filing's
own table instead, where it prints one (`docrag chart-axis-score`,
`results/tables/chart_axis_read.md`).

## 8. Reproduction

The official results were made in the Kaggle sessions of `docs/KAGGLE.md`, with 2 x Tesla T4 for the
embeddings, the indexes and the 26 runs. These are the same steps on one machine:

```powershell
.\scripts\bootstrap.ps1                    # uv, python, deps, chromium, env.json, tests
Copy-Item .env.example .env                # DOCRAG_EDGAR_USER_AGENT, MISTRAL_API_KEY, GEMINI_API_KEY
uv run docrag acquire                      # 60 filings (~10 min)
uv run docrag ingest --stub                # layout parse only: ~10 h on 4 CPU cores, 56 min on a T4
uv run docrag check-models                 # verify model ids, probe text + image (<= 10 calls)
uv run docrag ingest                       # enrichment on the cached layout (content-cached API calls)
uv run docrag ingest --arm naive_baseline  # the naive baseline's own text dump (no API calls)
uv run docrag eval-candidates              # 259 candidates -> data/eval/candidates.jsonl
uv run docrag eval-candidates --round 2    # 45 more -> candidates_round2.jsonl; append them by hand
uv run docrag eval-review --target 150     # the author's review -> data/eval/goldset.jsonl
uv run docrag ablate --dry-run             # validates arms (one factor, model families)
uv run python scripts/run_ablations.py     # all arms -> results/runs.duckdb, tables, figures
uv run docrag judge-validate --score       # kappa from the stored labels
uv run docrag chart-label                  # chart ground truth -> hallucination table
uv run docrag report                       # the report's tables and figures from the database
```

In a clone, the sweep skips the 26 runs already stored in `results/runs.duckdb`; `--force` repeats
them and overwrites their rows. The judge validation's sample is frozen in `data/judge_validation/`,
so `docrag judge-validate --draw` is refused there. For a new validation, move those files away
first; `--assist` then needs a pre-screen file made from the new sample. The other tables in
`results/tables/` come from their own commands, among them `docrag corpus-stats`,
`docrag chart-axis-score` and `docrag cite-remeasure`.

Any API step can stop with "<model> daily quota used; resets at <time>; rerun the same
command to continue" (a provider's daily limit), or with an HTTP 402 billing stop (used-up credit,
a budget or a spending limit). Rerunning the same command after the reset continues where it
stopped: finished calls come from the content cache and a half-finished evaluation run is
never recorded. `results/tables/quota_plan.md` lays out the expected number of quota days.

Seeds: `run.seed` (42) drives round 1's page sampling, the review order and the chart sampling.
Round 2's page sampling used seed 43, and the judge-validation draw has its own fixed seed, also 42.
Model calls use temperature 0 where the provider allows it (Gemini 3.x is left at its default
temperature, as Google advises) and are content-cached, so a re-run with the same `data/cache` makes
no new API calls. The sweep's cache was not kept (it was on Kaggle's scratch disks, and `data/cache`
is not in the repository). Repeating the sweep therefore makes new calls, and individual answers can
move: 9 runs made in two sessions gave the same text for 1,115 of 1,350 answers (PROGRESS.md D62).
`docrag report` rebuilds the report's tables and figures from `results/runs.duckdb` without a call.

## 9. Models

| Role | Model (config key) | Family | Why |
|---|---|---|---|
| answerer | Mistral Small 4 (`answerer`) | mistral | Vision input (page images for pipeline B and C, figure crops for A) and structured JSON output at a low price ($0.15 / $0.60 per M tokens): its 3,750 answers in the sweep, query transforms included, come to $2.45 at list price. Sent with `reasoning_effort: none` (Small 4 accepts only none or high). |
| table summaries, query transforms | Mistral Small (`table_llm`, `transform_llm`) | mistral | Text-only tasks that need no more than the answerer; sharing one model keeps a single quota bucket. |
| generator ablation arm | Mistral Large 4 (`generator_alt`) | mistral | The largest vision-capable Mistral model: the generator arm then varies model size inside one family, so it does not also change the family. Large 4 always reasons (it rejects `none`); it runs at `low` with a 4,096-token reserve on top of the shared 1,024-token answer budget (2,048 cut two answers off, PROGRESS.md D60; two answers still ran out with 4,096 and count as no-answers, D62). Note that the arm therefore also changes reasoning, not only size. |
| chart VLM | Gemini 3.8 Flash (`chart_vlm`) | google | The strongest stable Flash model when it was chosen (PROGRESS.md D38), with image input and structured output; it read 177 figures once during enrichment. Thinking stays at the model default (`medium`); a 6,144-token reserve keeps it from truncating JSON. |
| question generator | Gemini Flash-Lite (`question_generator`) | google | Must differ from the answerer's family so the eval set is not written by the system under test. |
| judge | Gemini Flash-Lite (`judge`) | google | Must differ from the answerer's family to avoid self-preference; validated against the author's labels (section 6). The same model as the question generator. |

All of these run on paid API tiers (PROGRESS.md D38, D40). They replaced the project's first set of
models (Claude Haiku 4.5 answerer, Claude Sonnet 5 judge, chart VLM and generator arm, `gpt-5-mini`
question generator), which is kept in `configs/base_paid.yaml` and was used by no official run. In
that set the judge shares the answerer's family, so evaluation stages on it stop with "Self-judging
eval" until its `eval.judge` is pointed at another family (PROGRESS.md D15).

The local models are open weights and ran on Kaggle's GPUs: BGE-M3 (with bge-small and e5-base as
arms) for text, bge-reranker-v2-m3 for reranking, and ColSmol-256M (pipelines B and C) and
ColQwen2.5 (vision_colqwen) for page images.

Consequences for comparability: results from the two sets of API models are different experiments
(different answerer, judge and enrichment models) and have different run hashes; they must not be
mixed in one comparison. Within one set, every ablation arm uses the same API models except the
generator arm, which changes exactly the answering model.
