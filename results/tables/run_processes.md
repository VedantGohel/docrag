# How each run ran

Peak RSS: the run's own process (a page-index run in a child process) or the sweep process so far; cache hits and misses: content-cache lookups during the run. Runs saved before D63 have none.

| run | run_hash | status | process | exit | peak RSS MB | cache hits | misses |
|---|---|---|---|---|---|---|---|
| naive_baseline | 02bfcf5506620c97 | saved | - | - | - | - | - |
| base | 8bb6ece876939dac | saved | - | - | - | - | - |
| chunking_fixed | 8b21c6a741795a4c | saved | - | - | - | - | - |
| chunking_parent | 0fd31c85f31bf840 | saved | - | - | - | - | - |
| chunking_semantic | 73cf8bba8fcee7ec | saved | - | - | - | - | - |
| table_repr_html | acf7551b3cf7fd42 | saved | sweep | - | 6327 | 2932 | 417 |
| table_repr_linearized | 1909ee5860334982 | saved | sweep | - | 6327 | 2154 | 1191 |
| table_repr_markdown | 2a6f0ad967988304 | saved | sweep | - | 6327 | 2106 | 1243 |
| chart_caption | cafe0c649ab8d142 | saved | - | - | - | - | - |
| chart_none | 0093f6a12e1ab6f3 | saved | - | - | - | - | - |
| chart_vlm_table_summary | bf7005842b602c79 | saved | - | - | - | - | - |
| embedder_bge_small | 4c38d754e5bce3fb | saved | - | - | - | - | - |
| embedder_e5_base | eb2c7a4d8017b6cc | saved | - | - | - | - | - |
| retrieval_dense | badd5d009da5e93d | saved | sweep | - | 6186 | 2711 | 635 |
| retrieval_sparse | 1b54bb4e5c2dde36 | saved | sweep | - | 6186 | 2371 | 825 |
| reranker_off | 5b59c471f74e2fe7 | saved | sweep | - | 6186 | 183 | 164 |
| qt_hyde | b0e434846b180428 | saved | sweep | - | 5773 | 1324 | 2171 |
| qt_multi_query | a9ea0d47c5a573a7 | saved | sweep | - | 5773 | 2672 | 1277 |
| qt_rewrite | 24bac5b65e33954d | saved | sweep | - | 6186 | 1936 | 1558 |
| pipeline_B | fc26803128c0be75 | saved | child | 0 | 2160 | 0 | 198 |
| pipeline_C | 304e44739d48edfd | saved | child | 0 | 5676 | 1678 | 1672 |
| vision_colqwen | 32ffd5730c1cc2fe | saved | child | 0 | 8553 | 47 | 152 |
| top_k_12 | 69f1d41182b637c2 | saved | sweep | - | 6327 | 3194 | 155 |
| top_k_3 | c87be7799345257b | saved | sweep | - | 6327 | 3188 | 158 |
| top_k_8 | 6a602efa11f9eb1b | saved | sweep | - | 6327 | 3214 | 134 |
| generator_alt | faab79ee8e3ca600 | saved | - | - | - | - | - |
