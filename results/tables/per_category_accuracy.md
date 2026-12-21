# accuracy by question category

| arm | factor | overall | text_lookup | table_lookup | chart_reading | multi_hop | numeric_computation | unanswerable |
|---|---|---|---|---|---|---|---|---|
| naive_baseline | baseline | 0.547 | 0.533 | 0.703 | 0.421 | 0.455 | 0.533 | 0.750 |
| base | base | 0.667 | 0.933 | 0.703 | 0.658 | 0.409 | 0.533 | 0.500 |
| chunking_fixed | chunking | 0.680 | 0.933 | 0.676 | 0.684 | 0.364 | 0.667 | 0.625 |
| chunking_parent | chunking | 0.673 | 0.967 | 0.703 | 0.711 | 0.364 | 0.467 | 0.500 |
| chunking_semantic | chunking | 0.673 | 0.900 | 0.703 | 0.737 | 0.318 | 0.600 | 0.500 |
| table_repr_html | table_repr | 0.660 | 0.933 | 0.622 | 0.711 | 0.409 | 0.467 | 0.625 |
| table_repr_linearized | table_repr | 0.693 | 0.933 | 0.649 | 0.737 | 0.409 | 0.600 | 0.750 |
| table_repr_markdown | table_repr | 0.687 | 0.933 | 0.676 | 0.763 | 0.409 | 0.467 | 0.625 |
| chart_caption | chart_handling | 0.627 | 0.933 | 0.730 | 0.447 | 0.409 | 0.533 | 0.625 |
| chart_none | chart_handling | 0.627 | 0.933 | 0.730 | 0.447 | 0.409 | 0.533 | 0.625 |
| chart_vlm_table_summary | chart_handling | 0.720 | 0.933 | 0.703 | 0.842 | 0.455 | 0.533 | 0.500 |
| embedder_bge_small | embedder | 0.647 | 0.900 | 0.649 | 0.658 | 0.364 | 0.600 | 0.500 |
| embedder_e5_base | embedder | 0.693 | 0.933 | 0.676 | 0.737 | 0.455 | 0.533 | 0.625 |
| retrieval_dense | retrieval_mode | 0.627 | 0.733 | 0.649 | 0.711 | 0.273 | 0.600 | 0.750 |
| retrieval_sparse | retrieval_mode | 0.660 | 0.867 | 0.676 | 0.605 | 0.364 | 0.667 | 0.875 |
| reranker_off | reranker | 0.647 | 0.733 | 0.649 | 0.658 | 0.409 | 0.733 | 0.750 |
| qt_hyde | query_transform | 0.593 | 0.867 | 0.649 | 0.526 | 0.318 | 0.467 | 0.625 |
| qt_multi_query | query_transform | 0.700 | 0.900 | 0.676 | 0.711 | 0.409 | 0.667 | 0.875 |
| qt_rewrite | query_transform | 0.633 | 0.667 | 0.703 | 0.684 | 0.364 | 0.600 | 0.750 |
| pipeline_B | pipeline | 0.580 | 0.700 | 0.595 | 0.553 | 0.500 | 0.267 | 1.00 |
| pipeline_C | pipeline | 0.760 | 0.800 | 0.784 | 0.737 | 0.682 | 0.733 | 0.875 |
| vision_colqwen | vision_embedder | 0.760 | 0.733 | 0.811 | 0.684 | 0.727 | 0.933 | 0.750 |
| top_k_12 | top_k | 0.760 | 0.967 | 0.784 | 0.789 | 0.500 | 0.667 | 0.625 |
| top_k_3 | top_k | 0.647 | 0.900 | 0.703 | 0.579 | 0.409 | 0.467 | 0.750 |
| top_k_8 | top_k | 0.740 | 0.933 | 0.757 | 0.763 | 0.500 | 0.667 | 0.625 |
| generator_alt | generator | 0.633 | 0.733 | 0.703 | 0.579 | 0.364 | 0.667 | 0.875 |
