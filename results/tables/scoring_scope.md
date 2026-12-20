# How the answers were scored

The LLM judge scored 1,212 of the 3,900 answers (31%): the string answers that were neither a refusal nor a no-answer. The other 2,686 were scored without the LLM: numeric answers by tolerance match (2,365), boolean by match (26), unanswerable questions by the refusal check (208) and refusals to string questions as incorrect (87). 2 were no-answers (D60): incorrect, never judged. Judge validation (`judge_validation.md`) covers the judged answers only.

| run | answers | LLM judge | numeric | boolean | unanswerable | string, not judged | no-answers |
|---|---|---|---|---|---|---|---|
| naive_baseline | 150 | 42 | 91 | 1 | 8 | 8 | 0 |
| base | 150 | 48 | 91 | 1 | 8 | 2 | 0 |
| chunking_fixed | 150 | 48 | 91 | 1 | 8 | 2 | 0 |
| chunking_parent | 150 | 47 | 91 | 1 | 8 | 3 | 0 |
| chunking_semantic | 150 | 47 | 91 | 1 | 8 | 3 | 0 |
| table_repr_html | 150 | 49 | 91 | 1 | 8 | 1 | 0 |
| table_repr_linearized | 150 | 45 | 91 | 1 | 8 | 5 | 0 |
| table_repr_markdown | 150 | 49 | 91 | 1 | 8 | 1 | 0 |
| chart_caption | 150 | 49 | 91 | 1 | 8 | 1 | 0 |
| chart_none | 150 | 49 | 91 | 1 | 8 | 1 | 0 |
| chart_vlm_table_summary | 150 | 49 | 91 | 1 | 8 | 1 | 0 |
| embedder_bge_small | 150 | 47 | 91 | 1 | 8 | 3 | 0 |
| embedder_e5_base | 150 | 49 | 91 | 1 | 8 | 1 | 0 |
| retrieval_dense | 150 | 46 | 91 | 1 | 8 | 4 | 0 |
| retrieval_sparse | 150 | 46 | 91 | 1 | 8 | 4 | 0 |
| reranker_off | 150 | 47 | 91 | 1 | 8 | 3 | 0 |
| qt_hyde | 150 | 45 | 91 | 1 | 8 | 5 | 0 |
| qt_multi_query | 150 | 49 | 91 | 1 | 8 | 1 | 0 |
| qt_rewrite | 150 | 44 | 91 | 1 | 8 | 6 | 0 |
| pipeline_B | 150 | 48 | 91 | 1 | 8 | 2 | 0 |
| pipeline_C | 150 | 50 | 91 | 1 | 8 | 0 | 0 |
| vision_colqwen | 150 | 49 | 91 | 1 | 8 | 1 | 0 |
| top_k_12 | 150 | 49 | 91 | 1 | 8 | 1 | 0 |
| top_k_3 | 150 | 46 | 91 | 1 | 8 | 4 | 0 |
| top_k_8 | 150 | 48 | 91 | 1 | 8 | 2 | 0 |
| generator_alt | 150 | 27 | 90 | 1 | 8 | 22 | 2 |
| all runs | 3900 | 1212 | 2365 | 26 | 208 | 87 | 2 |
