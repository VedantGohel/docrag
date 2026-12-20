# citation_precision by question category

| arm | factor | overall | text_lookup | table_lookup | chart_reading | multi_hop | numeric_computation | unanswerable |
|---|---|---|---|---|---|---|---|---|
| naive_baseline | baseline | 0.824 | 0.680 | 0.824 | 0.903 | 0.895 | 0.786 | 1.00 |
| base | base | 0.604 | 0.867 | 0.528 | 0.361 | 0.857 | 0.500 | 0.500 |
| chunking_fixed | chunking | 0.605 | 0.900 | 0.443 | 0.417 | 0.738 | 0.643 | 0.750 |
| chunking_parent | chunking | 0.614 | 0.867 | 0.500 | 0.389 | 0.833 | 0.643 | 0.500 |
| chunking_semantic | chunking | 0.598 | 0.966 | 0.457 | 0.389 | 0.762 | 0.500 | 0.500 |
| table_repr_html | table_repr | 0.636 | 0.900 | 0.455 | 0.457 | 0.905 | 0.455 | 1.00 |
| table_repr_linearized | table_repr | 0.594 | 0.900 | 0.452 | 0.421 | 0.809 | 0.273 | 1.00 |
| table_repr_markdown | table_repr | 0.587 | 0.933 | 0.344 | 0.389 | 0.809 | 0.545 | 0.667 |
| chart_caption | chart_handling | 0.697 | 0.867 | 0.528 | 0.706 | 0.857 | 0.500 | 0.750 |
| chart_none | chart_handling | 0.704 | 0.900 | 0.528 | 0.706 | 0.857 | 0.500 | 0.750 |
| chart_vlm_table_summary | chart_handling | 0.528 | 0.867 | 0.486 | 0.162 | 0.773 | 0.500 | 0.500 |
| embedder_bge_small | embedder | 0.594 | 0.929 | 0.472 | 0.457 | 0.773 | 0.286 | 0.667 |
| embedder_e5_base | embedder | 0.583 | 0.900 | 0.444 | 0.405 | 0.762 | 0.385 | 1.00 |
| retrieval_dense | retrieval_mode | 0.629 | 0.926 | 0.518 | 0.472 | 0.881 | 0.333 | 1.00 |
| retrieval_sparse | retrieval_mode | 0.638 | 0.931 | 0.379 | 0.576 | 0.875 | 0.429 | 1.00 |
| reranker_off | reranker | 0.525 | 0.827 | 0.404 | 0.441 | 0.650 | 0.308 | 0.000 |
| qt_hyde | query_transform | 0.658 | 0.897 | 0.618 | 0.441 | 0.925 | 0.385 | 0.667 |
| qt_multi_query | query_transform | 0.635 | 0.933 | 0.486 | 0.432 | 0.900 | 0.500 | 1.00 |
| qt_rewrite | query_transform | 0.639 | 0.862 | 0.528 | 0.514 | 0.882 | 0.429 | 1.00 |
| pipeline_B | pipeline | 0.980 | 1.00 | 0.954 | 1.00 | 1.00 | 0.923 | - |
| pipeline_C | pipeline | 0.827 | 0.933 | 0.722 | 0.750 | 0.952 | 0.867 | 1.00 |
| vision_colqwen | vision_embedder | 0.979 | 1.00 | 0.946 | 1.00 | 0.955 | 1.00 | 1.00 |
| top_k_12 | top_k | 0.606 | 0.931 | 0.386 | 0.400 | 0.881 | 0.536 | 0.833 |
| top_k_3 | top_k | 0.625 | 0.862 | 0.571 | 0.444 | 0.857 | 0.308 | 1.00 |
| top_k_8 | top_k | 0.637 | 0.862 | 0.556 | 0.417 | 0.905 | 0.500 | 0.833 |
| generator_alt | generator | 0.992 | 0.958 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
