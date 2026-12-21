# Ablations by factor (base config first in each block)


## chunking

| arm | accuracy | acc:text_lookup | acc:table_lookup | acc:chart_reading | acc:multi_hop | acc:numeric_computation | acc:unanswerable | ElRec@5 | nDCG@10 | CitPrec | p50ms | $/q | NoAns |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 0.667 | 0.933 | 0.703 | 0.658 | 0.409 | 0.533 | 0.500 | 0.581 | 0.563 | 0.604 | 4431 | 0.001 | 0 |
| chunking_fixed | 0.680 | 0.933 | 0.676 | 0.684 | 0.364 | 0.667 | 0.625 | 0.570 | 0.534 | 0.605 | 3130 | 0.001 | 0 |
| chunking_parent | 0.673 | 0.967 | 0.703 | 0.711 | 0.364 | 0.467 | 0.500 | 0.578 | 0.547 | 0.614 | 1931 | 0.001 | 0 |
| chunking_semantic | 0.673 | 0.900 | 0.703 | 0.737 | 0.318 | 0.600 | 0.500 | 0.574 | 0.564 | 0.598 | 2547 | 0.001 | 0 |


## table_repr

| arm | accuracy | acc:text_lookup | acc:table_lookup | acc:chart_reading | acc:multi_hop | acc:numeric_computation | acc:unanswerable | ElRec@5 | nDCG@10 | CitPrec | p50ms | $/q | NoAns |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 0.667 | 0.933 | 0.703 | 0.658 | 0.409 | 0.533 | 0.500 | 0.581 | 0.563 | 0.604 | 4431 | 0.001 | 0 |
| table_repr_html | 0.660 | 0.933 | 0.622 | 0.711 | 0.409 | 0.467 | 0.625 | 0.574 | 0.478 | 0.636 | 1642 | 0.001 | 0 |
| table_repr_linearized | 0.693 | 0.933 | 0.649 | 0.737 | 0.409 | 0.600 | 0.750 | 0.595 | 0.500 | 0.594 | 2732 | 0.001 | 0 |
| table_repr_markdown | 0.687 | 0.933 | 0.676 | 0.763 | 0.409 | 0.467 | 0.625 | 0.581 | 0.485 | 0.587 | 2529 | 0.001 | 0 |


## chart_handling

| arm | accuracy | acc:text_lookup | acc:table_lookup | acc:chart_reading | acc:multi_hop | acc:numeric_computation | acc:unanswerable | ElRec@5 | nDCG@10 | CitPrec | p50ms | $/q | NoAns |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 0.667 | 0.933 | 0.703 | 0.658 | 0.409 | 0.533 | 0.500 | 0.581 | 0.563 | 0.604 | 4431 | 0.001 | 0 |
| chart_caption | 0.627 | 0.933 | 0.730 | 0.447 | 0.409 | 0.533 | 0.625 | 0.503 | 0.511 | 0.697 | 1463 | 0.001 | 0 |
| chart_none | 0.627 | 0.933 | 0.730 | 0.447 | 0.409 | 0.533 | 0.625 | 0.503 | 0.511 | 0.704 | 1433 | 0.001 | 0 |
| chart_vlm_table_summary | 0.720 | 0.933 | 0.703 | 0.842 | 0.455 | 0.533 | 0.500 | 0.623 | 0.593 | 0.528 | 1561 | 0.001 | 0 |


## embedder

| arm | accuracy | acc:text_lookup | acc:table_lookup | acc:chart_reading | acc:multi_hop | acc:numeric_computation | acc:unanswerable | ElRec@5 | nDCG@10 | CitPrec | p50ms | $/q | NoAns |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 0.667 | 0.933 | 0.703 | 0.658 | 0.409 | 0.533 | 0.500 | 0.581 | 0.563 | 0.604 | 4431 | 0.001 | 0 |
| embedder_bge_small | 0.647 | 0.900 | 0.649 | 0.658 | 0.364 | 0.600 | 0.500 | 0.528 | 0.516 | 0.594 | 2511 | 0.001 | 0 |
| embedder_e5_base | 0.693 | 0.933 | 0.676 | 0.737 | 0.455 | 0.533 | 0.625 | 0.578 | 0.568 | 0.583 | 1974 | 0.001 | 0 |


## retrieval_mode

| arm | accuracy | acc:text_lookup | acc:table_lookup | acc:chart_reading | acc:multi_hop | acc:numeric_computation | acc:unanswerable | ElRec@5 | nDCG@10 | CitPrec | p50ms | $/q | NoAns |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 0.667 | 0.933 | 0.703 | 0.658 | 0.409 | 0.533 | 0.500 | 0.581 | 0.563 | 0.604 | 4431 | 0.001 | 0 |
| retrieval_dense | 0.627 | 0.733 | 0.649 | 0.711 | 0.273 | 0.600 | 0.750 | 0.500 | 0.505 | 0.629 | 1802 | 0.001 | 0 |
| retrieval_sparse | 0.660 | 0.867 | 0.676 | 0.605 | 0.364 | 0.667 | 0.875 | 0.539 | 0.519 | 0.638 | 1981 | 0.001 | 0 |


## reranker

| arm | accuracy | acc:text_lookup | acc:table_lookup | acc:chart_reading | acc:multi_hop | acc:numeric_computation | acc:unanswerable | ElRec@5 | nDCG@10 | CitPrec | p50ms | $/q | NoAns |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 0.667 | 0.933 | 0.703 | 0.658 | 0.409 | 0.533 | 0.500 | 0.581 | 0.563 | 0.604 | 4431 | 0.001 | 0 |
| reranker_off | 0.647 | 0.733 | 0.649 | 0.658 | 0.409 | 0.733 | 0.750 | 0.500 | 0.426 | 0.525 | 1410 | 0.001 | 0 |


## query_transform

| arm | accuracy | acc:text_lookup | acc:table_lookup | acc:chart_reading | acc:multi_hop | acc:numeric_computation | acc:unanswerable | ElRec@5 | nDCG@10 | CitPrec | p50ms | $/q | NoAns |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 0.667 | 0.933 | 0.703 | 0.658 | 0.409 | 0.533 | 0.500 | 0.581 | 0.563 | 0.604 | 4431 | 0.001 | 0 |
| qt_hyde | 0.593 | 0.867 | 0.649 | 0.526 | 0.318 | 0.467 | 0.625 | 0.507 | 0.474 | 0.658 | 4894 | 0.001 | 0 |
| qt_multi_query | 0.700 | 0.900 | 0.676 | 0.711 | 0.409 | 0.667 | 0.875 | 0.570 | 0.571 | 0.635 | 4615 | 0.001 | 0 |
| qt_rewrite | 0.633 | 0.667 | 0.703 | 0.684 | 0.364 | 0.600 | 0.750 | 0.479 | 0.493 | 0.639 | 3056 | 0.001 | 0 |


## pipeline

| arm | accuracy | acc:text_lookup | acc:table_lookup | acc:chart_reading | acc:multi_hop | acc:numeric_computation | acc:unanswerable | ElRec@5 | nDCG@10 | CitPrec | p50ms | $/q | NoAns |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 0.667 | 0.933 | 0.703 | 0.658 | 0.409 | 0.533 | 0.500 | 0.581 | 0.563 | 0.604 | 4431 | 0.001 | 0 |
| pipeline_B | 0.580 | 0.700 | 0.595 | 0.553 | 0.500 | 0.267 | 1.00 | 0.482 | 0.350 | 0.980 | 10725 | 0.001 | 0 |
| pipeline_C | 0.760 | 0.800 | 0.784 | 0.737 | 0.682 | 0.733 | 0.875 | 0.747 | 0.719 | 0.827 | 11599 | 0.001 | 0 |


## vision_embedder

| arm | accuracy | acc:text_lookup | acc:table_lookup | acc:chart_reading | acc:multi_hop | acc:numeric_computation | acc:unanswerable | ElRec@5 | nDCG@10 | CitPrec | p50ms | $/q | NoAns |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pipeline_B | 0.580 | 0.700 | 0.595 | 0.553 | 0.500 | 0.267 | 1.00 | 0.482 | 0.350 | 0.980 | 10725 | 0.001 | 0 |
| vision_colqwen | 0.760 | 0.733 | 0.811 | 0.684 | 0.727 | 0.933 | 0.750 | 0.736 | 0.553 | 0.979 | 8639 | 0.001 | 0 |


## top_k

| arm | accuracy | acc:text_lookup | acc:table_lookup | acc:chart_reading | acc:multi_hop | acc:numeric_computation | acc:unanswerable | ElRec@5 | nDCG@10 | CitPrec | p50ms | $/q | NoAns |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 0.667 | 0.933 | 0.703 | 0.658 | 0.409 | 0.533 | 0.500 | 0.581 | 0.563 | 0.604 | 4431 | 0.001 | 0 |
| top_k_12 | 0.760 | 0.967 | 0.784 | 0.789 | 0.500 | 0.667 | 0.625 | 0.581 | 0.619 | 0.606 | 1543 | 0.001 | 0 |
| top_k_3 | 0.647 | 0.900 | 0.703 | 0.579 | 0.409 | 0.467 | 0.750 | 0.496 | 0.498 | 0.625 | 1467 | 0.000 | 0 |
| top_k_8 | 0.740 | 0.933 | 0.757 | 0.763 | 0.500 | 0.667 | 0.625 | 0.581 | 0.599 | 0.637 | 1558 | 0.001 | 0 |


## generator

| arm | accuracy | acc:text_lookup | acc:table_lookup | acc:chart_reading | acc:multi_hop | acc:numeric_computation | acc:unanswerable | ElRec@5 | nDCG@10 | CitPrec | p50ms | $/q | NoAns |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 0.667 | 0.933 | 0.703 | 0.658 | 0.409 | 0.533 | 0.500 | 0.581 | 0.563 | 0.604 | 4431 | 0.001 | 0 |
| generator_alt | 0.633 | 0.733 | 0.703 | 0.579 | 0.364 | 0.667 | 0.875 | 0.581 | 0.563 | 0.992 | 7113 | 0.005 | 2 |
