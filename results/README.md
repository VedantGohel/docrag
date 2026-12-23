# Results: provenance

These are the official results of the ablation sweep: 26 runs on the 150 verified goldset
questions (layout v3, `29c5c8b1ecc18fe4`), produced in two Kaggle sessions on 2 x Tesla T4. The
two-session setup and the page-index change between them are described in PROGRESS.md D62 and D63.

The questions were drafted by an LLM (Gemini Flash-Lite) and pre-screened by an AI model (Claude
Opus 5.5), which suggested each decision with evidence; the author made every final decision
([METHODOLOGY section 3](../docs/METHODOLOGY.md#3-evaluation-set-construction)).

`runs.duckdb` and the run files give `env_profile: cpu_api` for every run. That is the development
laptop's profile, which the harness copies from the committed `env.json`. It is not the machine
the runs used.

## Where each run comes from

| source | commit | date | runs |
|---|---|---|---|
| Session B run 3 | `e61a6a7` | 2026-12-15 | base, chart_caption, chart_none, chart_vlm_table_summary, chunking_fixed, chunking_parent, chunking_semantic, embedder_bge_small, embedder_e5_base, generator_alt, naive_baseline (11) |
| Session B run 4 | `0ead624` | 2026-12-20 | pipeline_B, pipeline_C, vision_colqwen, qt_hyde, qt_multi_query, qt_rewrite, reranker_off, retrieval_dense, retrieval_sparse, table_repr_html, table_repr_linearized, table_repr_markdown, top_k_12, top_k_3, top_k_8 (15) |

Each run's commit is recorded in `runs.git_commit` and in its run file (`runs/<run id>_<name>.json`).
The run IDs did not change between the two commits; `tests/test_run_ids.py` pins all 26.

Between `e61a6a7` and `0ead624`, only the page indexes changed. There are two, ColSmol-256M's
(pipeline_B and pipeline_C) and ColQwen2.5's (vision_colqwen). They are now stored as float32 page
files and searched with exact in-process MaxSim instead of embedded Qdrant, and each of these three
runs has its own process. The text indexes, retrieval, generation, judging and scoring code are the
same.

## Checks before run 4's first API call (`parity/`)

- **Restored runs.** Exactly run 3's 11 runs, by ID.
- **Page search vs embedded Qdrant (3b).** Real page vectors of two filings (231 pages of MCD_2023
  and META_2025), 20 goldset questions, top 10:
  - ColSmol (pipeline B, pipeline C): the same top-10 for 20/20 questions, max score difference
    8.35e-07.
  - ColQwen2.5 (vision_colqwen): the same top-10 for 20/20 questions, max score difference
    3.82e-07.
  - Tolerance 1e-4. The stored vectors equal the cached ones for 231/231 pages.
- **Base retrieval (3c).** Base's retrieval at `0ead624` is identical to the official base run's
  for 150/150 questions.
- **Memory smoke (3d).** Page search adds about 260 MB per page file. In the sweep, the
  page-index runs peaked at 2,160 MB (pipeline_B), 5,676 MB (pipeline_C) and 8,553 MB
  (vision_colqwen) (`tables/run_processes.md`).

## Reproducibility

`reproducibility_run2_vs_run3.md` compares the runs that sessions 2 and 3 both finished.
Retrieval was identical, and the judge changed 0 verdicts on 360 identical answers. The Mistral
answerer is not deterministic at temperature 0: up to six verdicts per run changed, and a run's
accuracy moved by at most one question.

Run-4-vs-base comparisons therefore carry this cross-session answerer noise.

## Notes for reading the tables

- **generator_alt.** It has 2 no-answers: Mistral Large 4 used its whole output budget, 5,120
  tokens, with stop_reason `length`. Under the rule set before the official runs (D60), a no-answer
  is scored incorrect and counted. Its accuracy, 0.633, includes them. It is also too low because
  the numeric check counted nine of its right answers as wrong (next point).
- **Known scoring errors** (found after the results were frozen; METHODOLOGY section 5, PROGRESS.md
  D87, D89). The tables, the database and the goldset keep them.
  - The gold label of c0255 is wrong: the question is labelled unanswerable, but the filing gives
    the answer. 23 runs that gave it were counted wrong, and 3 that refused were counted right.
  - c0198 lost its question text in the review and reads only "In Cisco's fiscal 2025 Form 10-K: p".
    All 26 runs were counted wrong on it.
  - The numeric check reads only the last number of an answer. It accepts a missing "million" or the
    like, but converts no other unit, and it reads an amount in parentheses as negative. It counted
    as wrong eight right answers of generator_alt that go on to another number or repeat the amount
    in parentheses, "200 basis points" for 2.0 percentage points (c0141) in 23 other runs, and 11
    more answers in 10 runs (one of them generator_alt's) such as "$(239) million" for 239.
  - With the label and the numeric check corrected, generator_alt gains 10 of the 150 questions
    (0.700), pipeline_C 4 (0.787) and every other run between 0 and 3. One accuracy comparison
    changes its outcome: base's gain over naive_baseline becomes significant (Holm p 0.041 instead
    of 0.055). A single answer decides that.
- **naive_baseline.** Its element-level metrics (element recall, nDCG, MRR) are not comparable:
  only 6 of 185 gold element IDs can match its chunks. Compare it on page recall and accuracy.
- **Page-retrieving runs** (pipeline_B, vision_colqwen, and the page part of pipeline_C). A
  retrieved page carries every element on it, so their element recall is a page-level quantity
  by construction (METHODOLOGY section 5). Compare pipelines on page recall.
- **Citation precision and the ungrounded rate (`CitPrec`, `Ungrnd`) are bounds** (PROGRESS.md
  D69, `tables/citation_bug_bounds.md`).
  - They undercount grounded citations for the Mistral Small text arms. The verifier compared
    each cited string with the shown element ids exactly. The model often copied the whole
    context tag (`element_id=...`), so a citation of an element it had been shown counted as
    ungrounded. The fix came after the sweep.
  - In the 21 pipeline A runs answered by Mistral Small (base and its arms), 26% to 44% of
    citations were flagged. In pipeline B's two runs (page images) 10 of 348 were, and in
    generator_alt (Mistral Large) 1 of 185.
  - The official values stay in `runs_overview.md`, `ablations_by_factor.md`,
    `per_category_citation_precision.md` and `runs.json`. Citation precision is a lower bound
    and the ungrounded rate an upper bound; `citation_bug_bounds.md` shows the other bound per
    run (citation precision 0.985 to 1.000 if every answer whose citations were all flagged was
    grounded).
  - The database and run files keep only counts per answer, not the cited strings, so the
    official values cannot be recomputed without new answers.
  - Accuracy, the retrieval metrics, the significance tests and the judge do not use citations
    and are unaffected. No claim rests on the sweep's citation values.
  - Re-measured after D69, with new answers: see "Citation re-measure (Session D)" below.
    Pipeline B's two runs and generator_alt are barely affected and were not re-measured.
- **Significance.**
  - Each run is compared with base, paired on the same questions: exact McNemar test and a
    bootstrap 95% CI for accuracy, a sign-flip permutation test for the retrieval metrics.
  - Holm's correction is applied across the 25 non-base runs, per metric.
  - vision_colqwen vs pipeline_B is a family of one (raw p).
  - Pipelines A (base), B and C vs naive_baseline are their own family
    (`tables/significance_vs_naive.md`):
    - accuracy and page recall@5, with Holm over those three comparisons only;
    - the FINDINGS skeleton set this anchor on 2026-09-18, before any result (the naive
      baseline "anchors every comparison"); the table was added on 2026-12-20, after the
      results (D65);
    - the bootstrap CI for accuracy is not adjusted for multiplicity: base's CI excludes 0 while
      its Holm p is 0.055.
- **What the LLM judge scored** (`tables/scoring_scope.md`).
  - The LLM judge scored only 1,212 of the 3,900 answers (31%). These are the string answers
    that were neither a refusal nor a no-answer.
  - The other 2,686 were scored without the LLM:

    | type | answers | scored by |
    |---|---:|---|
    | numeric | 2,365 | tolerance match |
    | boolean | 26 | match |
    | unanswerable | 208 | refusal check |
    | refusals to string questions | 87 | scored incorrect (22 of them generator_alt's) |

  - 2 were no-answers.
  - Judge validation covers the judged string answers only (see "Judge validation" below).
- **Figures.** Run 4's in-session report step wrote the tables. It failed before drawing the
  figures: Kaggle's notebook sets `MPLBACKEND` to an inline backend that the project
  environment does not have. The figures in `figures/` were drawn on the laptop from the same
  results database, with figure code identical to `0ead624`'s. Rebuilding the tables the same
  way gives the same content (only the line endings differ on Windows). Since `b9d57cb` (D66) the
  report draws with Agg whatever `MPLBACKEND` says.
- **The demo screenshot.** Run 4 did not take it (step 5 was not run). Session D took it
  separately (D66), at commit `d110f2b`: `demo/demo.png`, with its question, answer and run in
  `demo/demo.json`. It is one live answer, not a result.
  It shows the demo page before its redesign (D81).
- **The demo animation.** Session R recorded it (D85), at commit `a9e5340`: `demo/demo.gif`, with
  its last view in `demo/demo_answered.png`, its previews, times, answer and run in
  `demo/demo_record.json`, and the search preview's latency on the real index in
  `demo/preview_latency.md` (300 previews). The record also has the times of a second, unrecorded
  answer to the same question. `demo/demo_record_run3.json` is the record of the earlier, slower
  recording it replaced (D83, commit `a67f225`). Like the screenshot, these are live answers, not
  results.

## Citation re-measure (Session D)

`tables/citation_remeasure.md` and `.json` hold new answers to the 150 questions, made after the
citation fix (PROGRESS.md D69, D71 to D74), with no judge. Session D ran at commit `d110f2b` on
Kaggle T4 x2 (1.77 h, 2026-12-21). These are not the sweep's answers, so the values stand apart
from the official ones and replace none of them.

| arm | CitPrec fixed | CitPrec exact | Ungrnd fixed | Ungrnd exact | copied tags / citations |
|---|---|---|---|---|---|
| base | 0.986 | 0.604 | 0.027 | 0.380 | 70 / 229 |
| top_k_12 (serving default) | 0.975 | 0.591 | 0.033 | 0.387 | 80 / 210 |
| naive_baseline | 1.000 | 0.857 | 0.000 | 0.120 | 19 / 171 |
| pipeline_C | 0.982 | 0.819 | 0.027 | 0.173 | 28 / 206 |

- **Both checks on the same answers.** "exact" is the sweep's string comparison and "fixed" the
  check since D69. The tags the model copied (`element_id=...`) explain nearly all of the gap.
- **What stays ungrounded.** 13 citations under the fixed check (4, 5, 0 and 4).
  - 11 are not element ids: 10 end in `:table_summary`, an id form the model made up (a table
    found through its summary is shown under its own element id), and 1 names a page
    (`KO_2025:page:136`). These are the table's "no id" column.
  - 2, both top_k_12's, name real elements that were not in the context it was shown.
- **The cited strings are kept.** `tables/citation_remeasure_<arm>_answers.jsonl` has each
  answer with its citations as the model wrote them, the form of each, and both checks.
- **Not the sweep's text.** 118, 131, 114 and 122 of 150 answers have the sweep's text.
- **Cost.** The spend ledger (`docrag spend`) billed $0.4521 for the whole session, the demo
  included, which brought the project to $5.1320 at that point (Google $1.0014, Mistral $4.1306).
  - The "$" column and "Spent $0.4619" in `citation_remeasure.md` are the re-measure's cap
    accounting, not metered spend. They count 11 answers that the session replayed from its own
    content cache at their original cost: 10 identical prompts in two arms, and c0216, which the
    demo had asked earlier in the session.
  - The ledger plus those 11 equals the cap accounting plus the demo, to the micro-dollar, so
    none of the answers came from the sweep's cache.

## Judge validation (from the author's labels)

`tables/judge_validation.md` and `.json` compare the author's labels with the LLM judge's
verdicts. They use 50 judged string answers sampled from every official run (METHODOLOGY
section 6, PROGRESS.md D64).

- Raw agreement: 98.0% (49/50; Wilson 95% CI 89.5% to 99.6%). Cohen's kappa: 0.959.
- The pre-screen was an AI model (Claude Opus 5.5). It suggested a label for each item, with
  evidence; the author typed every label.
- Pre-screen suggestions: the author kept 50 and changed 0 of 50 (0.0% changed).
- Scope: the judge scored 1,212 of the 3,900 answers (31%, `tables/scoring_scope.md`). The
  agreement applies to those answers only.
- The one disagreement:

  | question | run | gold | prediction | judge | author |
  |---|---|---|---|---|---|
  | c0202 | chunking_parent | 95% and $25,494 million | Franchised restaurants represented approximately 95% of McDonald's restaurants worldwide at December 31, 2023. Total Revenues for 2023 were $25.46 billion. | incorrect | correct |

The files in `data/judge_validation/`:
- `sample.jsonl`: the frozen sample. It was drawn once, at 2026-12-20 12:52:59 UTC, with seed
  42, from the 26 runs, and it is read-only. `sample.manifest.json` records its SHA-256
  (`cb3826c7…`) and the results database it was drawn from.
- `prescreen.jsonl`: Claude's suggested label for each item, with reasons and evidence. It was made
  from the frozen sample only (each record names the sample's SHA-256), never from the judge's
  verdict.
- `labels.json`: the author's 50 labels. They were typed in `docrag judge-validate --assist`,
  which shows no verdict and no run name.

`docrag judge-validate --score` read the judge's verdicts from the results database only after
the labels were stored. The tables here were rebuilt from that scored database at `b9d57cb`.
They equal the tables written at scoring (13:38 UTC), plus the disagreement list that
`b9d57cb` added.

Line endings: `sample.jsonl` and `prescreen.jsonl` are stored byte for byte, so the sample's
SHA-256 still matches. `labels.json` and `sample.manifest.json` were written with CRLF on
Windows; git stores them with LF.

## Chart-reading tables (from the author's chart labels)

The chart-reading tables come from the author's hand labels, made on the laptop on 2026-12-11.
- `docrag chart-label` wrote `tables/chart_hallucination.md`, `.csv` and `.json`, and
  `figures/chart_hallucination_by_type.png` and `.svg`. They cover 34 hand-labelled charts read
  from printed labels, at 2% relative tolerance.
- `docrag chart-axis-score` (`4b17b91`, no API calls) wrote `tables/chart_axis_read.md`,
  `.json` and `tables/chart_axis_read_values.csv`. They cover the axis-read chart values,
  scored against the filing's own table.

These files are the ones the tools wrote that day. The only change is line endings: git
stores the text files with LF.

The 34 label rows were later copied from the laptop's results database into run 4's. `docrag
report` rebuilds `chart_hallucination.md` and `.csv` from them with identical content (checked
2026-12-20). Its `.json` has the same values for each of the 34 charts, listed in database order.
