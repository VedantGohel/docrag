# VLM chart-reading hallucination by chart type

Tolerance: 2% relative. hallucination_rate = (wrong + fabricated) / (compared + fabricated). 34 hand-labeled charts.

| chart_type | n_charts | n_values | within_tol_rate | hallucination_rate | fabricated_rate | missing_rate | mean_abs_rel_err |
|---|---|---|---|---|---|---|---|
| dual_axis | 6 | 36 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| grouped_bar | 6 | 120 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| pie | 6 | 64 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| simple_bar | 6 | 38 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| stacked_bar | 5 | 63 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| waterfall | 5 | 51 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 |
