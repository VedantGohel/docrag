# Systems: latency, tokens and cost per query

Tokens per query cover query transform + answer generation; judge tokens are evaluation overhead. Latency excludes time spent waiting for rate limits. Cost per query is metered: every API call of the run (query transform, answer and judge) at its provider's price. Both providers bill these calls (paid tiers; PROGRESS.md D38, D40). A reply replayed from the content cache counts with its original cost and latency, so a run's cost is what it costs from scratch; the spend actually charged is in the spend ledger (`docrag spend`).

| arm | factor | p50 latency (ms) | p95 latency (ms) | input tokens / query | output tokens / query | judge tokens / query | cost / query (USD) | index size (MB) | ingest wall-clock (s) |
|---|---|---|---|---|---|---|---|---|---|
| naive_baseline | baseline | 1104 | 1602 | 3611 | 84.13 | 57.05 | 0.001 | 187 | 108 |
| base | base | 4431 | 5900 | 3425 | 85.81 | 64.62 | 0.001 | 436 | 339 |
| chunking_fixed | chunking | 3130 | 4370 | 3992 | 84.43 | 64.34 | 0.001 | 317 | 179 |
| chunking_parent | chunking | 1931 | 3634 | 3684 | 87.19 | 62.65 | 0.001 | 464 | 281 |
| chunking_semantic | chunking | 2547 | 3921 | 3371 | 84.73 | 63.77 | 0.001 | 479 | 329 |
| table_repr_html | table_repr | 1642 | 2653 | 3440 | 83.51 | 66.73 | 0.001 | 371 | 235 |
| table_repr_linearized | table_repr | 2732 | 4526 | 3642 | 82.65 | 62.17 | 0.001 | 372 | 232 |
| table_repr_markdown | table_repr | 2529 | 4553 | 3258 | 85.59 | 67.18 | 0.001 | 370 | 224 |
| chart_caption | chart_handling | 1463 | 2254 | 3239 | 87.29 | 66.50 | 0.001 | 436 | 284 |
| chart_none | chart_handling | 1433 | 2163 | 3237 | 87.15 | 66.50 | 0.001 | 432 | 270 |
| chart_vlm_table_summary | chart_handling | 1561 | 3543 | 3704 | 86.53 | 66.43 | 0.001 | 437 | 278 |
| embedder_bge_small | embedder | 2511 | 3562 | 3453 | 85.00 | 63.68 | 0.001 | 264 | 247 |
| embedder_e5_base | embedder | 1974 | 3289 | 3361 | 84.61 | 66.23 | 0.001 | 378 | 264 |
| retrieval_dense | retrieval_mode | 1802 | 2782 | 3501 | 85.81 | 63.57 | 0.001 | 436 | 316 |
| retrieval_sparse | retrieval_mode | 1981 | 3206 | 3447 | 82.66 | 62.89 | 0.001 | 436 | 316 |
| reranker_off | reranker | 1410 | 2060 | 3310 | 88.77 | 64.89 | 0.001 | 436 | 316 |
| qt_hyde | query_transform | 4894 | 6529 | 3257 | 205 | 60.39 | 0.001 | 436 | 316 |
| qt_multi_query | query_transform | 4615 | 6287 | 3607 | 215 | 67.17 | 0.001 | 436 | 316 |
| qt_rewrite | query_transform | 3056 | 5066 | 3348 | 134 | 59.51 | 0.001 | 436 | 316 |
| pipeline_B | pipeline | 10725 | 12013 | 6831 | 84.03 | 65.60 | 0.001 | 3611 | 73.00 |
| pipeline_C | pipeline | 11599 | 13443 | 6445 | 89.13 | 68.25 | 0.001 | 4048 | 389 |
| vision_colqwen | vision_embedder | 8639 | 9834 | 6396 | 85.63 | 66.76 | 0.001 | 2402 | 65.70 |
| top_k_12 | top_k | 1543 | 2309 | 6390 | 87.87 | 66.76 | 0.001 | 436 | 316 |
| top_k_3 | top_k | 1467 | 2169 | 2138 | 81.93 | 62.11 | 0.000 | 436 | 316 |
| top_k_8 | top_k | 1558 | 2285 | 4942 | 86.01 | 65.15 | 0.001 | 436 | 316 |
| generator_alt | generator | 7113 | 28281 | 3168 | 1098 | 34.69 | 0.005 | 436 | 339 |
