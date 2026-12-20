# Citation metrics of the sweep: bounds after the D69 parser bug

The sweep's verifier compared each cited string with the shown element ids exactly. The answer model often copied the whole context tag (`element_id=AAPL_2024:p38:table0`) into its citation, so an element it had been shown counted as ungrounded (PROGRESS.md D69, fixed after the sweep). The results keep only counts per answer, not the cited strings, so the official values cannot be recomputed. They stay in every table; read them as bounds:

* **CitPrec official**: as in `runs_overview.md`. A lower bound: the bug counted grounded citations as ungrounded.
* **CitPrec upper**: the same mean with every answer whose citations were *all* flagged counted as fully grounded (the bug's pattern: the answer copied the tag for each citation). Answers with only some citations flagged keep their official value. This is the upper bound under that pattern; without it the only hard bound is 1.000.
* **Ungrnd official**: share of the answers with a flagged citation, as in `runs_overview.md`. An upper bound.
* **Ungrnd lower**: only the answers with some citations grounded and some flagged.

Accuracy, the retrieval metrics (recall, nDCG, MRR), the significance tests and the judge do not use citations and are unaffected. The re-measure with the fixed verifier (new answers, D71, D72) is reported apart, in `citation_remeasure.md`.

## By group (what the answerer read, which model answered)

| group | runs | answers flagged | citations flagged | citations flagged, all runs | CitPrec official | CitPrec upper |
|---|---|---|---|---|---|---|
| pipeline A, mistral-small-2603 | 21 runs | 28% to 45% | 26% to 44% | 1393 / 4014 | 0.525 to 0.704 | 0.985 to 1.000 |
| pipeline B, mistral-small-2603 | pipeline_B, vision_colqwen | 2.0% | 2.5% to 3.2% | 10 / 348 | 0.979 | 0.995 to 1.000 |
| naive baseline, mistral-small-2603 | naive_baseline | 15% | 16% | 27 / 173 | 0.824 | 1.000 |
| pipeline A, mistral-large-4-0 | generator_alt | 0.7% | 0.5% | 1 / 185 | 0.992 | 1.000 |
| pipeline C, mistral-small-2603 | pipeline_C | 17% | 15% | 31 / 210 | 0.827 | 0.993 |

## Per run (flagged answers: those with a citation the exact check flagged; in brackets, those with every citation flagged)

| run | run_hash | answers with citations | answers flagged (all flagged) | citations flagged / cited | CitPrec official | CitPrec upper | Ungrnd official | Ungrnd lower |
|---|---|---|---|---|---|---|---|---|
| chart_vlm_table_summary | bf7005842b602c79 | 142 | 68 (66) | 84 / 193 | 0.528 | 0.993 | 0.453 | 0.013 |
| reranker_off | 5b59c471f74e2fe7 | 128 | 62 (60) | 77 / 194 | 0.525 | 0.994 | 0.413 | 0.013 |
| top_k_12 | 69f1d41182b637c2 | 137 | 56 (52) | 76 / 204 | 0.606 | 0.985 | 0.373 | 0.027 |
| table_repr_markdown | 2a6f0ad967988304 | 133 | 55 (55) | 72 / 204 | 0.586 | 1.000 | 0.367 | 0.000 |
| embedder_e5_base | eb2c7a4d8017b6cc | 139 | 58 (58) | 71 / 189 | 0.583 | 1.000 | 0.387 | 0.000 |
| base | 8bb6ece876939dac | 140 | 57 (54) | 70 / 194 | 0.604 | 0.989 | 0.380 | 0.020 |
| chunking_parent | 0fd31c85f31bf840 | 140 | 56 (52) | 70 / 196 | 0.614 | 0.986 | 0.373 | 0.027 |
| table_repr_linearized | 1909ee5860334982 | 133 | 54 (54) | 70 / 191 | 0.594 | 1.000 | 0.360 | 0.000 |
| chunking_fixed | 8b21c6a741795a4c | 138 | 56 (53) | 69 / 179 | 0.605 | 0.989 | 0.373 | 0.020 |
| top_k_8 | 6a602efa11f9eb1b | 139 | 52 (49) | 69 / 197 | 0.637 | 0.989 | 0.347 | 0.020 |
| chunking_semantic | 73cf8bba8fcee7ec | 138 | 56 (55) | 68 / 197 | 0.598 | 0.996 | 0.373 | 0.007 |
| qt_rewrite | 24bac5b65e33954d | 133 | 49 (47) | 66 / 184 | 0.639 | 0.992 | 0.327 | 0.013 |
| embedder_bge_small | 4c38d754e5bce3fb | 138 | 56 (56) | 65 / 186 | 0.594 | 1.000 | 0.373 | 0.000 |
| retrieval_dense | badd5d009da5e93d | 137 | 52 (50) | 64 / 184 | 0.629 | 0.994 | 0.347 | 0.013 |
| qt_multi_query | a9ea0d47c5a573a7 | 137 | 50 (50) | 61 / 190 | 0.635 | 1.000 | 0.333 | 0.000 |
| table_repr_html | acf7551b3cf7fd42 | 132 | 48 (48) | 60 / 183 | 0.636 | 1.000 | 0.320 | 0.000 |
| retrieval_sparse | 1b54bb4e5c2dde36 | 130 | 48 (46) | 59 / 177 | 0.638 | 0.992 | 0.320 | 0.013 |
| qt_hyde | b0e434846b180428 | 133 | 46 (45) | 58 / 194 | 0.658 | 0.996 | 0.307 | 0.007 |
| top_k_3 | c87be7799345257b | 136 | 51 (51) | 57 / 170 | 0.625 | 1.000 | 0.340 | 0.000 |
| chart_caption | cafe0c649ab8d142 | 137 | 43 (40) | 54 / 204 | 0.697 | 0.989 | 0.287 | 0.020 |
| chart_none | 0093f6a12e1ab6f3 | 137 | 42 (39) | 53 / 204 | 0.704 | 0.989 | 0.280 | 0.020 |
| pipeline_C | 304e44739d48edfd | 139 | 25 (23) | 31 / 210 | 0.827 | 0.993 | 0.167 | 0.013 |
| naive_baseline | 02bfcf5506620c97 | 125 | 22 (22) | 27 / 173 | 0.824 | 1.000 | 0.147 | 0.000 |
| vision_colqwen | 32ffd5730c1cc2fe | 143 | 3 (3) | 6 / 185 | 0.979 | 1.000 | 0.020 | 0.000 |
| pipeline_B | fc26803128c0be75 | 130 | 3 (2) | 4 / 163 | 0.979 | 0.995 | 0.020 | 0.007 |
| generator_alt | faab79ee8e3ca600 | 121 | 1 (1) | 1 / 185 | 0.992 | 1.000 | 0.007 | 0.000 |
| all 26 runs |  | 3515 | 1169 (1131) | 1462 / 4930 |  |  |  |  |
