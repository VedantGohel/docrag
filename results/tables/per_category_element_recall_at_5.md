# element_recall@5 by question category

| arm | factor | overall | text_lookup | table_lookup | chart_reading | multi_hop | numeric_computation | unanswerable |
|---|---|---|---|---|---|---|---|---|
| naive_baseline | baseline | 0.011 | 0.033 | 0.013 | 0.000 | 0.000 | 0.000 | - |
| base | base | 0.581 | 0.717 | 0.622 | 0.487 | 0.523 | 0.533 | - |
| chunking_fixed | chunking | 0.570 | 0.800 | 0.581 | 0.421 | 0.477 | 0.600 | - |
| chunking_parent | chunking | 0.578 | 0.717 | 0.622 | 0.487 | 0.545 | 0.467 | - |
| chunking_semantic | chunking | 0.574 | 0.683 | 0.649 | 0.513 | 0.432 | 0.533 | - |
| table_repr_html | table_repr | 0.574 | 0.717 | 0.608 | 0.474 | 0.523 | 0.533 | - |
| table_repr_linearized | table_repr | 0.595 | 0.717 | 0.608 | 0.526 | 0.568 | 0.533 | - |
| table_repr_markdown | table_repr | 0.581 | 0.717 | 0.608 | 0.539 | 0.545 | 0.400 | - |
| chart_caption | chart_handling | 0.503 | 0.717 | 0.649 | 0.171 | 0.523 | 0.533 | - |
| chart_none | chart_handling | 0.503 | 0.717 | 0.649 | 0.171 | 0.523 | 0.533 | - |
| chart_vlm_table_summary | chart_handling | 0.623 | 0.717 | 0.595 | 0.658 | 0.545 | 0.533 | - |
| embedder_bge_small | embedder | 0.528 | 0.683 | 0.595 | 0.395 | 0.432 | 0.533 | - |
| embedder_e5_base | embedder | 0.578 | 0.683 | 0.649 | 0.500 | 0.477 | 0.533 | - |
| retrieval_dense | retrieval_mode | 0.500 | 0.500 | 0.568 | 0.474 | 0.455 | 0.467 | - |
| retrieval_sparse | retrieval_mode | 0.539 | 0.683 | 0.568 | 0.421 | 0.455 | 0.600 | - |
| reranker_off | reranker | 0.500 | 0.433 | 0.568 | 0.447 | 0.455 | 0.667 | - |
| qt_hyde | query_transform | 0.507 | 0.750 | 0.622 | 0.250 | 0.455 | 0.467 | - |
| qt_multi_query | query_transform | 0.570 | 0.683 | 0.595 | 0.500 | 0.523 | 0.533 | - |
| qt_rewrite | query_transform | 0.479 | 0.400 | 0.662 | 0.434 | 0.318 | 0.533 | - |
| pipeline_B | pipeline | 0.482 | 0.333 | 0.540 | 0.605 | 0.568 | 0.200 | - |
| pipeline_C | pipeline | 0.747 | 0.700 | 0.784 | 0.776 | 0.750 | 0.667 | - |
| vision_colqwen | vision_embedder | 0.736 | 0.467 | 0.730 | 0.868 | 0.841 | 0.800 | - |
| top_k_12 | top_k | 0.581 | 0.717 | 0.622 | 0.487 | 0.523 | 0.533 | - |
| top_k_3 | top_k | 0.496 | 0.683 | 0.513 | 0.395 | 0.455 | 0.400 | - |
| top_k_8 | top_k | 0.581 | 0.717 | 0.622 | 0.487 | 0.523 | 0.533 | - |
| generator_alt | generator | 0.581 | 0.717 | 0.622 | 0.487 | 0.523 | 0.533 | - |
