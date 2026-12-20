# page_recall@5 by question category

| arm | factor | overall | text_lookup | table_lookup | chart_reading | multi_hop | numeric_computation | unanswerable |
|---|---|---|---|---|---|---|---|---|
| naive_baseline | baseline | 0.503 | 0.300 | 0.649 | 0.395 | 0.705 | 0.533 | - |
| base | base | 0.739 | 0.733 | 0.730 | 0.737 | 0.864 | 0.600 | - |
| chunking_fixed | chunking | 0.722 | 0.800 | 0.703 | 0.684 | 0.750 | 0.667 | - |
| chunking_parent | chunking | 0.732 | 0.733 | 0.730 | 0.737 | 0.864 | 0.533 | - |
| chunking_semantic | chunking | 0.743 | 0.700 | 0.757 | 0.763 | 0.841 | 0.600 | - |
| table_repr_html | table_repr | 0.739 | 0.733 | 0.730 | 0.737 | 0.864 | 0.600 | - |
| table_repr_linearized | table_repr | 0.739 | 0.733 | 0.703 | 0.763 | 0.864 | 0.600 | - |
| table_repr_markdown | table_repr | 0.739 | 0.733 | 0.757 | 0.789 | 0.818 | 0.467 | - |
| chart_caption | chart_handling | 0.697 | 0.733 | 0.730 | 0.579 | 0.864 | 0.600 | - |
| chart_none | chart_handling | 0.697 | 0.733 | 0.730 | 0.579 | 0.864 | 0.600 | - |
| chart_vlm_table_summary | chart_handling | 0.753 | 0.733 | 0.730 | 0.789 | 0.864 | 0.600 | - |
| embedder_bge_small | embedder | 0.697 | 0.700 | 0.730 | 0.658 | 0.773 | 0.600 | - |
| embedder_e5_base | embedder | 0.739 | 0.700 | 0.784 | 0.763 | 0.773 | 0.600 | - |
| retrieval_dense | retrieval_mode | 0.648 | 0.500 | 0.676 | 0.737 | 0.773 | 0.467 | - |
| retrieval_sparse | retrieval_mode | 0.683 | 0.700 | 0.676 | 0.632 | 0.773 | 0.667 | - |
| reranker_off | reranker | 0.662 | 0.433 | 0.730 | 0.684 | 0.773 | 0.733 | - |
| qt_hyde | query_transform | 0.697 | 0.767 | 0.757 | 0.553 | 0.864 | 0.533 | - |
| qt_multi_query | query_transform | 0.739 | 0.700 | 0.730 | 0.763 | 0.864 | 0.600 | - |
| qt_rewrite | query_transform | 0.634 | 0.400 | 0.784 | 0.684 | 0.591 | 0.667 | - |
| pipeline_B | pipeline | 0.482 | 0.333 | 0.540 | 0.605 | 0.568 | 0.200 | - |
| pipeline_C | pipeline | 0.764 | 0.700 | 0.784 | 0.789 | 0.841 | 0.667 | - |
| vision_colqwen | vision_embedder | 0.736 | 0.467 | 0.730 | 0.868 | 0.841 | 0.800 | - |
| top_k_12 | top_k | 0.739 | 0.733 | 0.730 | 0.737 | 0.864 | 0.600 | - |
| top_k_3 | top_k | 0.676 | 0.700 | 0.676 | 0.684 | 0.773 | 0.467 | - |
| top_k_8 | top_k | 0.739 | 0.733 | 0.730 | 0.737 | 0.864 | 0.600 | - |
| generator_alt | generator | 0.739 | 0.733 | 0.730 | 0.737 | 0.864 | 0.600 | - |
