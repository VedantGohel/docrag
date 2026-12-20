# Results: provenance

These are the official results of the ablation sweep: 26 runs on the 150 verified goldset
questions (layout v3, `29c5c8b1ecc18fe4`), produced in two Kaggle sessions. The two-session
setup and the page-index change between them are described in PROGRESS.md D62 and D63.

## Where each run comes from

| source | commit | date | runs |
|---|---|---|---|
| Session B run 3 | `e61a6a7` | 2026-12-15 | base, chart_caption, chart_none, chart_vlm_table_summary, chunking_fixed, chunking_parent, chunking_semantic, embedder_bge_small, embedder_e5_base, generator_alt, naive_baseline (11) |
| Session B run 4 | `0ead624` | 2026-12-20 | pipeline_B, pipeline_C, vision_colqwen, qt_hyde, qt_multi_query, qt_rewrite, reranker_off, retrieval_dense, retrieval_sparse, table_repr_html, table_repr_linearized, table_repr_markdown, top_k_12, top_k_3, top_k_8 (15) |

Each run's commit is recorded in `runs.git_commit` and in its run file (`runs/<run id>_<name>.json`).
The run IDs did not change between the two commits; `tests/test_run_ids.py` pins all 26.

Between `e61a6a7` and `0ead624`, only the page indexes changed. The two page-index arms store
their page vectors as float32 page files, and search them with exact in-process MaxSim instead
of embedded Qdrant. They also run each page-index arm in its own process. The text indexes,
retrieval, generation, judging and scoring code are the same.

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
answerer is not deterministic at temperature 0: about ±1 question per run.

Run-4-vs-base comparisons therefore carry cross-session answerer noise of about ±1 question.

## Notes for reading the tables

- **generator_alt.** It has 2 no-answers: Mistral Large 4 used its whole output budget, 5,120
  tokens, with stop_reason `length`. Under the rule set before the sweep (D60), a no-answer is
  scored incorrect and counted. Its accuracy, 0.633, includes them.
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
    and are unaffected. No claim rests on citation precision until it is re-measured.
  - Session D re-measures base, top_k_12 (the serving default), naive_baseline and pipeline_C
    with new answers and the fixed check. They are reported apart, in
    `tables/citation_remeasure.md` once it has run. Pipeline B's two runs and
    generator_alt are barely affected and are not re-measured.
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
- **Not in this draft.** Run 4's demo screenshot (step 5 was not run). Session D takes it
  separately (D66). Its output stays apart from these results.

## Judge validation (from the owner's labels)

`tables/judge_validation.md` and `.json` compare the author's labels with the LLM judge's
verdicts. They use 50 judged string answers sampled from every official run (METHODOLOGY
section 6, PROGRESS.md D64).

- Raw agreement: 98.0% (49/50; Wilson 95% CI 89.5% to 99.6%). Cohen's kappa: 0.959.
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
- `prescreen.jsonl`: one suggested label per item. It was made from the frozen sample only
  (each record names the sample's SHA-256), never from the judge's verdict.
- `labels.json`: the author's 50 labels. They were typed in `docrag judge-validate --assist`,
  which shows no verdict and no run name.

`docrag judge-validate --score` read the judge's verdicts from the results database only after
the labels were stored. The tables here were rebuilt from that scored database at `b9d57cb`.
They equal the tables written at scoring (13:38 UTC), plus the disagreement list that
`b9d57cb` added.

Line endings: `sample.jsonl` and `prescreen.jsonl` are stored byte for byte, so the sample's
SHA-256 still matches. `labels.json` and `sample.manifest.json` were written with CRLF on
Windows; git stores them with LF.

## Chart-reading tables (from the owner's chart labels)

The chart-reading tables come from the owner's hand labels, made on the laptop on 2026-12-11.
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
