# Findings

> **Status: official results, frozen at the `v1.0-results` tag.** The three
> headline findings and the chart-hallucination section are written from the ablation results in
> `results/runs.duckdb`: 26 runs on the goldset of 150 questions, drafted by an LLM, pre-screened
> by another and each verified by the author (METHODOLOGY section 3). Every number
> below comes from a committed table in `results/tables/` (most are rebuilt by `make report`) or
> from the file named next to it. Nothing is computed by hand.

Page recall@5 and accuracy are also shown by question category: text_lookup, table_lookup,
chart_reading, multi_hop, numeric_computation, unanswerable. The naive baseline (PyMuPDF text
dump, fixed 512-token chunks, dense-only top-5, no reranking) anchors the comparison of pipelines A,
B and C; the arms are compared with base.

## Where the numbers come from

- **Two sessions, two commits** (`results/README.md`). 11 runs come from Session B run 3 at
  `e61a6a7` (2026-12-15) and 15 from run 4 at `0ead624` (2026-12-20). Between the two commits only
  the page indexes changed. The two of them (ColSmol-256M's and ColQwen2.5's) moved from embedded
  Qdrant to float32 page files searched with exact MaxSim.
- **Parity checks before run 4** (`results/parity/`, summarized in `results/README.md`):
  - 3b: on two filings (231 pages, 20 goldset questions, top 10), the page files returned the same
    top 10 as embedded Qdrant for 20 of 20 questions. This holds with ColSmol and with ColQwen2.5.
  - 3c: base's retrieval at `0ead624` is identical to the official base run's for 150 of 150
    questions.
- **Cross-session noise** (`results/reproducibility_run2_vs_run3.md`).
  - The same 9 runs repeated in two sessions had identical retrieval.
  - The judge gave the same score to all 360 identical answers that it scored in both sessions.
  - The Mistral answerer is not deterministic at temperature 0, so accuracy per run moved by at
    most one question of 150 (-0.007 to +0.007).
  - The run-4 arms are compared with base, which comes from run 3, so they carry this noise.
    Differences of one or two questions between arms are within it.
- **Citation metrics are bounds, not measurements** (PROGRESS.md D69,
  `results/tables/citation_bug_bounds.md`).
  - The sweep's citation precision and ungrounded-citation rate undercount grounded citations
    for the Mistral Small text arms. The verifier compared each cited string with the shown
    element ids exactly. The model often copied the whole context tag (`element_id=...`), so a
    citation of an element it had been shown counted as ungrounded. The fix came after the
    sweep.
  - In the 21 pipeline A runs answered by Mistral Small (base and its arms), 26% to 44% of
    citations were flagged. In pipeline B's two runs (page images) 10 of 348 were, and in
    generator_alt (Mistral Large) 1 of 185.
  - The official values stay in every table. Citation precision is a lower bound and the
    ungrounded rate an upper bound. If every answer whose citations were all flagged was
    grounded, citation precision would be 0.985 to 1.000 in every run.
  - Accuracy, the retrieval metrics, the significance tests and the judge do not use citations
    and are unaffected. No finding below rests on the sweep's citation values.
  - Re-measured after D69, with new answers (Session D, commit `d110f2b`; reported apart in
    `citation_remeasure.md`, written by `docrag cite-remeasure`, not by the report).
    base, top_k_12 (the serving default), naive_baseline and pipeline_C answered the 150
    questions again, with no judge.
    - With the fixed check, citation precision is 0.975 to 1.000 and the ungrounded rate 0.000
      to 0.033.
    - On the same new answers, the sweep's exact check gives citation precision 0.591 to 0.857
      and an ungrounded rate of 0.120 to 0.387. Nearly all of the gap is the check.
    - The new answers are not the sweep's (114 to 131 of 150 have the sweep's text), so these
      values stand apart from the official ones. Pipeline B's two runs and generator_alt are
      barely affected and were not re-measured.

## How the comparisons are tested

- **Pairing.** Every comparison is paired on the same 150 questions.
  - Accuracy: exact McNemar test on the questions one run got right and the other wrong
    (wins / losses), with a paired bootstrap 95% CI for the difference.
  - Retrieval metrics (answerable questions only): paired sign-flip permutation test.
- **Three families.** Each family has its own Holm correction, per metric:
  1. **vs base:** the 25 other runs vs base, which is pipeline A with its default settings
     (`significance.md`).
  2. **Anchor:** pipelines A (base), B and C vs the naive baseline, with Holm over these 3
     (`significance_vs_naive.md`). The skeleton line above set this anchor on 2026-09-18, before
     any result. The table was added on 2026-12-20, after the results (PROGRESS.md D65).
  3. **ColSmol vs ColQwen2.5:** vision_colqwen vs pipeline_B. This is a family of one, so its p
     is the raw p.
- **"Significant"** here means Holm p < 0.05 within the comparison's own family. Raw p is given
  next to Holm p. The bootstrap CIs are not adjusted for multiplicity, so a CI can exclude 0
  while the Holm p is above 0.05.
- **Pipelines are compared on page recall@5.**
  - A retrieved page carries every element on it, so the element-level metrics of
    page-retrieving runs are page-level by construction.
  - The naive baseline's element metrics are not comparable: only 6 of 185 gold element ids can
    match its chunks (`results/README.md`).
- **No-answers.** A no-answer counts as incorrect (D60). generator_alt has 2.
- **Known scoring errors** (found after the results were frozen, which keep them; METHODOLOGY
  section 5, PROGRESS.md D87, D89). The gold label of c0255, one of the 8 unanswerable questions, is
  wrong. c0198 lost its question text, so every run was counted wrong on it. The numeric check
  counted some right answers as wrong. With the label and the numeric check corrected,
  generator_alt gains 10 of the 150 questions, pipeline C 4 and every other run between 0 and 3. One
  accuracy comparison changes its outcome: pipeline A's gain over the naive baseline becomes
  significant (Finding 1).

## Finding 1 — Pipelines A and C find the right page far more often than the naive baseline; pipeline B with ColSmol does not

Pipelines A and C put a gold page in the top 5 significantly more often than the naive baseline:
- page recall@5 is +0.236 for A and +0.261 for C;
- both have Holm p < 0.001, with Holm over the 3 pipelines.

C also answers significantly more questions correctly: +0.213 (43 wins / 11 losses, Holm
p < 0.001).

A's accuracy gain is not significant:
- it is +0.120 (39 / 21), with raw p 0.027 and Holm p 0.055;
- its unadjusted bootstrap CI, [+0.020, +0.213], excludes 0 even so;
- if one wrong label and the numeric check were corrected ("Known scoring errors" above), it would
  be significant: +0.127 (40 / 21), raw p 0.020, Holm p 0.041. A single answer decides that
  (PROGRESS.md D89).

Pipeline B uses the small page retriever ColSmol-256M. It retrieves no better than the naive
baseline (page recall@5 -0.021, p 0.775) and does not answer significantly better (+0.033,
p 0.576). It retrieves 3 pages per question, while the naive baseline, A and C retrieve 5 passages,
so its page recall@5 is its recall@3. Over the first 3 results of each run (from the run files in
`results/runs/`; PROGRESS.md D88), page recall is 0.426 for naive, 0.676 for A, 0.482 for B and
0.701 for C: B is still not significantly better than naive (+0.056, p 0.30), and A and C still are
(both p < 0.001).

| pipeline | run | page recall@5 | Δ vs naive | p | p Holm | accuracy | Δ vs naive | 95% CI | wins/losses | p | p Holm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| naive | naive_baseline | 0.503 | | | | 0.547 | | | | | |
| A | base | 0.739 | +0.236 | <0.001 | <0.001 | 0.667 | +0.120 | [+0.020, +0.213] | 39/21 | 0.027 | 0.055 |
| B (3 pages, the others 5 passages) | pipeline_B | 0.482 | -0.021 | 0.775 | 0.775 | 0.580 | +0.033 | [-0.060, +0.127] | 28/23 | 0.576 | 0.576 |
| C | pipeline_C | 0.764 | +0.261 | <0.001 | <0.001 | 0.760 | +0.213 | [+0.127, +0.300] | 43/11 | <0.001 | <0.001 |

Against base (the 25-arm family):
- Pipeline C's page recall@5 does not differ significantly from base's (+0.025, Holm p 1.000). Its
  accuracy gain, +0.093 (24 / 10, raw p 0.024), is not significant (Holm p 0.535).
- Pipeline B's page recall@5 is significantly lower than base's (-0.257, Holm p 0.002). Its
  accuracy difference, -0.087 (raw p 0.098, Holm p 1.000), is not significant.

By category (descriptive; per-category differences are not tested):
- The naive baseline's page recall@5 trails base's most on text_lookup (0.300 against 0.733) and
  chart_reading (0.395 against 0.737).
- C's accuracy is above base's most on:
  - the 8 unanswerable questions (0.875 vs 0.500);
  - multi_hop (0.682 vs 0.409);
  - numeric_computation (0.733 vs 0.533).
- C's accuracy is below base's on text_lookup (0.800 vs 0.933).

page recall@5 (unanswerable questions have no gold page):

| run | overall | text_lookup | table_lookup | chart_reading | multi_hop | numeric_computation |
|---|---|---|---|---|---|---|
| naive_baseline | 0.503 | 0.300 | 0.649 | 0.395 | 0.705 | 0.533 |
| base (A) | 0.739 | 0.733 | 0.730 | 0.737 | 0.864 | 0.600 |
| pipeline_B | 0.482 | 0.333 | 0.540 | 0.605 | 0.568 | 0.200 |
| pipeline_C | 0.764 | 0.700 | 0.784 | 0.789 | 0.841 | 0.667 |

accuracy:

| run | overall | text_lookup | table_lookup | chart_reading | multi_hop | numeric_computation | unanswerable |
|---|---|---|---|---|---|---|---|
| naive_baseline | 0.547 | 0.533 | 0.703 | 0.421 | 0.455 | 0.533 | 0.750 |
| base (A) | 0.667 | 0.933 | 0.703 | 0.658 | 0.409 | 0.533 | 0.500 |
| pipeline_B | 0.580 | 0.700 | 0.595 | 0.553 | 0.500 | 0.267 | 1.00 |
| pipeline_C | 0.760 | 0.800 | 0.784 | 0.737 | 0.682 | 0.733 | 0.875 |

Sources: `results/tables/significance_vs_naive.md`, `significance.md`, `runs_overview.md`,
`per_category_page_recall_at_5.md`, `per_category_accuracy.md`.

## Finding 2 — The page retriever decides pipeline B: ColQwen2.5 instead of ColSmol lifts page recall@5 from 0.482 to 0.736

vision_colqwen is pipeline_B with one factor changed, the page embedder: ColQwen2.5 instead of
ColSmol-256M (`configs/ablations/vision_colqwen.yaml`). This comparison is a family of one, so its
p is the raw p. Both differences below are significant:
- page recall@5 is +0.254 higher (0.736 vs 0.482, p < 0.001; both runs retrieve 3 pages);
- accuracy is +0.180 higher (0.760 vs 0.580; 95% CI [+0.100, +0.260]; 34 wins / 7 losses;
  p < 0.001).

With ColQwen2.5, the vision-native pipeline reaches base's page recall@5 (difference -0.004,
Holm p 1.000) with 3 retrieved pages per question against base's 5 passages. Over the first 3
results of both it is +0.060 above base (0.736 vs 0.676, raw p 0.20; PROGRESS.md D88), which is not
significant. Its accuracy is +0.093 above base's (34 / 20, raw p 0.076, Holm p 1.000), which is not
significant either.

The two pipelines are strong on different categories (descriptive, not tested):

| compared with base | page recall@5 | accuracy |
|---|---|---|
| vision_colqwen higher on | chart_reading (0.868 vs 0.737), numeric_computation (0.800 vs 0.600) | numeric_computation (0.933 vs 0.533), multi_hop (0.727 vs 0.409) |
| vision_colqwen lower on | text_lookup (0.467 vs 0.733) | text_lookup (0.733 vs 0.933) |

Passing whole pages, as images with their PDF text, roughly doubles the prompt. Input tokens per
query are 6,396 for vision_colqwen and 6,831 for pipeline_B, against 3,425 for base (`systems.md`).

page recall@5:

| run | overall | text_lookup | table_lookup | chart_reading | multi_hop | numeric_computation |
|---|---|---|---|---|---|---|
| pipeline_B (ColSmol) | 0.482 | 0.333 | 0.540 | 0.605 | 0.568 | 0.200 |
| vision_colqwen (ColQwen2.5) | 0.736 | 0.467 | 0.730 | 0.868 | 0.841 | 0.800 |
| base (A) | 0.739 | 0.733 | 0.730 | 0.737 | 0.864 | 0.600 |

accuracy:

| run | overall | text_lookup | table_lookup | chart_reading | multi_hop | numeric_computation | unanswerable |
|---|---|---|---|---|---|---|---|
| pipeline_B (ColSmol) | 0.580 | 0.700 | 0.595 | 0.553 | 0.500 | 0.267 | 1.00 |
| vision_colqwen (ColQwen2.5) | 0.760 | 0.733 | 0.811 | 0.684 | 0.727 | 0.933 | 0.750 |
| base (A) | 0.667 | 0.933 | 0.703 | 0.658 | 0.409 | 0.533 | 0.500 |

Sources: `results/tables/significance.md` (rows vision_colqwen vs pipeline_B and vs base),
`per_category_page_recall_at_5.md`, `per_category_accuracy.md`, `systems.md`.

## Finding 3 — Within pipeline A, no single factor changes accuracy significantly; the largest gains come from how much context the answerer reads and from adding the VLM's chart summaries

After Holm over the 25 arms, no arm's accuracy differs significantly from base's. The smallest
Holm p is 0.064 (top_k_12). Four single-factor arms of pipeline A have unadjusted bootstrap CIs
that exclude 0. The other two arms with such CIs, pipeline C and the naive baseline, are in
Finding 1.

| arm | factor | accuracy | Δacc vs base | 95% CI | wins/losses | p | p Holm |
|---|---|---|---|---|---|---|---|
| top_k_12 | top_k | 0.760 | +0.093 | [+0.040, +0.153] | 17/3 | 0.003 | 0.064 |
| top_k_8 | top_k | 0.740 | +0.073 | [+0.027, +0.127] | 13/2 | 0.007 | 0.177 |
| chart_vlm_table_summary | chart_handling | 0.720 | +0.053 | [+0.020, +0.093] | 8/0 | 0.008 | 0.180 |
| qt_hyde | query_transform | 0.593 | -0.073 | [-0.140, -0.013] | 7/18 | 0.043 | 0.866 |

- **How much context the answerer reads (top_k).**
  - Base passes up to 5 chunks to the answerer. With 8 or 12, the top 5 retrieved are unchanged
    (page recall@5 difference +0.000); only what the answerer reads changes.
  - The answerer's context is limited to 6,000 tokens, and chunks that do not fit are left out. All
    5 of base's chunks fit for 141 of the 150 questions, all 8 for 122 and all 12 for 83.
  - With up to 12 chunks it won 17 questions and lost 3 (raw p 0.003, Holm p 0.064). Its input
    tokens per query nearly double (6,390 vs 3,425).
  - With 3 chunks, accuracy is within noise (-0.020, raw p 0.549).
- **Charts read into tables.**
  - Base reads every chart into a data table with the VLM (`chart_handling: vlm_table`).
  - Adding the VLM's summary of the chart (`vlm_table_summary`) won 8 questions and lost none
    (+0.053, raw p 0.008, Holm p 0.180). Its chart_reading accuracy is 0.842, against base's
    0.658.
  - Without chart reading (`none`) or with captions only (`caption`), chart_reading accuracy
    falls to 0.447. Overall accuracy is then -0.040 vs base (4 / 10, raw p 0.180, Holm p 1.000).
  - chart_caption and chart_none have the same accuracy and retrieval metrics, and their 150 answer
    texts are the same, because no figure chunk reaches the top 5 of any question in either run
    (PROGRESS.md D62).
- **Retrieval settings.**
  - Dense-only retrieval, instead of hybrid dense + BM25, is the only single factor of
    pipeline A whose page recall@5 change is significant: -0.092 (Holm p 0.041). Its accuracy
    difference, -0.040 (raw p 0.263), is not.
  - Turning the reranker off does not change page recall@5 significantly (-0.077, raw p 0.045, Holm
    p 0.906). It does lower the ranking metrics: nDCG@10 -0.137 (Holm p 0.004) and MRR -0.119 (Holm
    p 0.013).
  - Several other arms change the element-level ranking metrics significantly
    (`significance.md`).
- **HyDE query expansion.** Accuracy is -0.073 (7 / 18, raw p 0.043, Holm p 0.866), so the
  difference is not significant after Holm. Its chart_reading accuracy is 0.526, against 0.658.

accuracy:

| run | overall | text_lookup | table_lookup | chart_reading | multi_hop | numeric_computation | unanswerable |
|---|---|---|---|---|---|---|---|
| base (top_k 5, vlm_table) | 0.667 | 0.933 | 0.703 | 0.658 | 0.409 | 0.533 | 0.500 |
| top_k_3 | 0.647 | 0.900 | 0.703 | 0.579 | 0.409 | 0.467 | 0.750 |
| top_k_8 | 0.740 | 0.933 | 0.757 | 0.763 | 0.500 | 0.667 | 0.625 |
| top_k_12 | 0.760 | 0.967 | 0.784 | 0.789 | 0.500 | 0.667 | 0.625 |
| chart_none | 0.627 | 0.933 | 0.730 | 0.447 | 0.409 | 0.533 | 0.625 |
| chart_caption | 0.627 | 0.933 | 0.730 | 0.447 | 0.409 | 0.533 | 0.625 |
| chart_vlm_table_summary | 0.720 | 0.933 | 0.703 | 0.842 | 0.455 | 0.533 | 0.500 |
| retrieval_dense | 0.627 | 0.733 | 0.649 | 0.711 | 0.273 | 0.600 | 0.750 |
| qt_hyde | 0.593 | 0.867 | 0.649 | 0.526 | 0.318 | 0.467 | 0.625 |

Sources: `results/tables/significance.md`, `per_category_accuracy.md`, `systems.md`,
`runs_overview.md`; per factor `results/tables/factor_<factor>.csv`, figure
`results/figures/factor_panels.png`.

## Null results

No arm differs significantly from base in accuracy after Holm over the 25 arms (smallest Holm p
0.064, top_k_12). The 19 arms below are within the noise of a 150-question set:
- their bootstrap 95% CI for the accuracy difference includes 0;
- their raw p is at least 0.05.

The six arms whose CI excludes 0 are in Findings 1 and 3. Every chunking strategy, table
representation and text embedder is within 0.027 of base.

| arm | factor | Δacc vs base | 95% CI | wins/losses | p | p Holm |
|---|---|---|---|---|---|---|
| chunking_fixed | chunking | +0.013 | [-0.040, +0.067] | 9/7 | 0.804 | 1.000 |
| chunking_parent | chunking | +0.007 | [-0.020, +0.033] | 3/2 | 1.000 | 1.000 |
| chunking_semantic | chunking | +0.007 | [-0.033, +0.047] | 5/4 | 1.000 | 1.000 |
| table_repr_html | table_repr | -0.007 | [-0.060, +0.053] | 9/10 | 1.000 | 1.000 |
| table_repr_linearized | table_repr | +0.027 | [-0.040, +0.093] | 14/10 | 0.541 | 1.000 |
| table_repr_markdown | table_repr | +0.020 | [-0.033, +0.073] | 10/7 | 0.629 | 1.000 |
| chart_caption | chart_handling | -0.040 | [-0.087, +0.007] | 4/10 | 0.180 | 1.000 |
| chart_none | chart_handling | -0.040 | [-0.087, +0.007] | 4/10 | 0.180 | 1.000 |
| embedder_bge_small | embedder | -0.020 | [-0.073, +0.033] | 8/11 | 0.648 | 1.000 |
| embedder_e5_base | embedder | +0.027 | [-0.013, +0.073] | 8/4 | 0.388 | 1.000 |
| retrieval_dense | retrieval_mode | -0.040 | [-0.100, +0.020] | 7/13 | 0.263 | 1.000 |
| retrieval_sparse | retrieval_mode | -0.007 | [-0.060, +0.053] | 9/10 | 1.000 | 1.000 |
| reranker_off | reranker | -0.020 | [-0.100, +0.060] | 17/20 | 0.743 | 1.000 |
| qt_multi_query | query_transform | +0.033 | [-0.007, +0.073] | 7/2 | 0.180 | 1.000 |
| qt_rewrite | query_transform | -0.033 | [-0.100, +0.033] | 11/16 | 0.442 | 1.000 |
| pipeline_B | pipeline | -0.087 | [-0.180, +0.007] | 20/33 | 0.098 | 1.000 |
| vision_colqwen | vision_embedder | +0.093 | [+0.000, +0.187] | 34/20 | 0.076 | 1.000 |
| top_k_3 | top_k | -0.020 | [-0.060, +0.020] | 4/7 | 0.549 | 1.000 |
| generator_alt | generator | -0.033 | [-0.100, +0.033] | 10/15 | 0.424 | 1.000 |

generator_alt (Mistral Large 4 as the answerer) includes its 2 no-answers, scored incorrect
(`results/README.md`). Its difference is also too low, because the numeric check counted nine of
its right answers as wrong. With the label and the numeric check corrected it is +0.013 (10 / 8, raw
p 0.815; PROGRESS.md D89). So the sweep does not show that the larger model answers worse than
Mistral Small. Source of the table: `results/tables/significance.md`.

## VLM chart-reading hallucination (headline study)

Forty charts were hand-checked (`docrag chart-label`), stratified over the VLM-assigned chart
types present in the corpus. Six of them are line charts whose values are read off the axis.
Their "truth" holds the VLM's own estimates, so every chart-label metric leaves them out
(PROGRESS.md D49). For each of the other 34 charts, the VLM's extracted data table is compared
cell by cell, at 2% relative tolerance, with the table the author made by confirming or correcting
each of its rows against the image (METHODOLOGY section 7).

| chart_type | n_charts | n_values | within_tol_rate | hallucination_rate | fabricated_rate | missing_rate | mean_abs_rel_err |
|---|---|---|---|---|---|---|---|
| dual_axis | 6 | 36 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| grouped_bar | 6 | 120 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| pie | 6 | 64 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| simple_bar | 6 | 38 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| stacked_bar | 5 | 63 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| waterfall | 5 | 51 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 |

Source: `results/tables/chart_hallucination.md`, figure
`results/figures/chart_hallucination_by_type.png`.

Interpretation:
- On charts that print their values, the VLM read every value within tolerance. No value is
  wrong, fabricated or missing for any of the 6 chart types.
- The risk lies in charts that have to be read off the axis (below).
- In the `chart_handling` ablation (Finding 3), chart_reading accuracy depends on reading charts
  into tables. It is:
  - 0.447 with no chart reading or with captions only;
  - 0.658 with the VLM's table (base);
  - 0.842 with the table and the VLM's summary.

**Result (author-verified).** On 34 hand-checked charts with printed data labels (6 types), 0 of 372
values were wrong (95% upper bound ≈ 0.8%, rule of three). That covers charts that print their
values: 70 of the 123 charts read, holding 37% of the values. The other 53, nearly all five-year
shareholder-return graphs, have to be read off the axis. For 36 of them the filing prints the same
values in a table beside the graph; against those tables, 93.4% of the VLM's 665 axis-read values
fall within 2% (mean absolute error 0.7%, worst 5.8%). The remaining 17 (AbbVie, Costco, Alphabet,
Meta, Nike) print no table and stay unmeasured. The axis-read errors grow with how far a value sits
below the top of the chart's scale, not with which series sets that scale: the reads are off by a
small share of the chart's highest value (mean 0.34%, at most 1.4%), so values under about
half of it are within 2% 83% of the time against 100% above about 70% of it, which is why NVDA_2025,
where NVIDIA's return stretches the axis about nine-fold over the Nasdaq-100, holds the largest
single error (5.8%). Johnson & Johnson's ten-year graph (JNJ_2023) holds 26 of the 44 errors above
2%.
Sources: `results/tables/chart_hallucination.md` (printed labels, `docrag chart-label`) and
the tables `docrag chart-axis-score` writes (`chart_axis_read.md`: axis-read values vs the filings'
tables; `chart_axis_read_values.csv`: each value, from which the shares of the chart's highest value
are computed; PROGRESS.md D49, D88). No API calls.

## Judge validation

The LLM judge (Gemini Flash-Lite) scored 1,212 of the 3,900 answers (31%): the string answers that
were neither a refusal nor a no-answer. The other 2,686 were scored without the LLM:

| answers | scored by |
|---|---|
| numeric (2,365) | tolerance match |
| boolean (26) | match |
| unanswerable questions (208) | the refusal check |
| refusals to string questions (87) | scored incorrect |

The remaining 2 were no-answers (`scoring_scope.md`).

50 of the judged answers were sampled from every official run (METHODOLOGY section 6, PROGRESS.md
D64). On them, the judge agrees with the author's labels on 49:
- Raw agreement: 98.0% (49/50; Wilson 95% CI 89.5% to 99.6%).
- Cohen's kappa: 0.959 (acceptable: kappa >= 0.6).
- Judge precision / recall vs the author: 1.0 / 0.966.
- Pre-screen suggestions, made by an AI model (Claude Opus 5.5): the author kept 50 and changed 0
  of 50 (0.0% changed).
- By run family:
  - text pipelines: 39 of 40 agree;
  - vision arms: 8 of 8;
  - generator_alt: 2 of 2.

  Families with fewer than 10 items get counts only.

The one disagreement:

| question | run | gold | prediction | judge | author |
|---|---|---|---|---|---|
| c0202 | chunking_parent | 95% and $25,494 million | Franchised restaurants represented approximately 95% of McDonald's restaurants worldwide at December 31, 2023. Total Revenues for 2023 were $25.46 billion. | incorrect | correct |

Judge-based numbers in this document rest on this agreement. It covers the judged string answers
only. Sources: `results/tables/judge_validation.md`, `scoring_scope.md`; the sample, pre-screen
and labels are in `data/judge_validation/`.

## Systems

| arm | session | p50 latency (ms) | p95 latency (ms) | input tokens / query | output tokens / query | judge tokens / query | cost / query (USD) | index size (MB) |
|---|---|---|---|---|---|---|---|---|
| naive_baseline | run 3 | 1104 | 1602 | 3611 | 84.13 | 57.05 | 0.001 | 187 |
| base | run 3 | 4431 | 5900 | 3425 | 85.81 | 64.62 | 0.001 | 436 |
| pipeline_B | run 4 | 10725 | 12013 | 6831 | 84.03 | 65.60 | 0.001 | 3611 |
| pipeline_C | run 4 | 11599 | 13443 | 6445 | 89.13 | 68.25 | 0.001 | 4048 |
| vision_colqwen | run 4 | 8639 | 9834 | 6396 | 85.63 | 66.76 | 0.001 | 2402 |
| top_k_12 | run 4 | 1543 | 2309 | 6390 | 87.87 | 66.76 | 0.001 | 436 |
| generator_alt | run 3 | 7113 | 28281 | 3168 | 1098 | 34.69 | 0.005 | 436 |

Source: `results/tables/systems.md`, which has every arm and the ingest wall-clock.

- **Tokens.** Input and output tokens per query are the system's own: query transform plus answer
  generation. The judge's tokens are evaluation overhead and have their own column.
- **Cost.** Both providers ran on paid tiers (see the README, "Models and API cost"). Cost per
  query is metered at their prices and includes the judge call. A reply replayed from the content
  cache counts with its original cost, so a run's cost is what it costs from scratch; the spend
  actually charged is in the spend ledger (`systems.md`'s note, D67).
- **Latency.** It is pipeline time plus provider time. Time spent waiting for rate limits is
  excluded, and calls replayed from the content cache count with their original duration.
  - The runs come from two sessions (`results/README.md`), so compare latency within a session.
  - In run 4, the page-image pipelines had p50 latencies of 8,639 to 11,599 ms, against 1,410 to
    4,894 ms for the text-pipeline arms.
- **generator_alt** (Mistral Large 4) writes 1,098 output tokens per query, against base's 85.81.
  Its p95 latency is 28,281 ms.

## Future work (out of scope by design)

* Cross-document reasoning (e.g. year-over-year across filings) — not attempted; the goldset
  is single-document by construction.
* ColQwen2.5 in pipeline C's page half. C was run with ColSmol only, and ColQwen2.5 lifted
  pipeline B's page recall@5 by 0.254 (Finding 2).
* A confirmatory run for pipeline A's arms whose unadjusted CI excludes 0 but whose Holm p does not
  reach 0.05: top_k_12, top_k_8, chart_vlm_table_summary and qt_hyde.
* A second reviewer for inter-annotator agreement on the goldset and the judge-validation labels.
