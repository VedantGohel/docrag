# Pipelines A, B and C vs the naive baseline

> "The naive baseline (PyMuPDF text dump, fixed 512-token chunks, dense-only top-5, no reranking) anchors every comparison."
>
> FINDINGS.md skeleton, commit 9aa4a26, 2026-09-18, written before any result.

Pipelines A (base), B and C, each compared with the naive baseline on the same verified questions (paired). Accuracy: exact McNemar test on the questions one run got right and the other wrong (wins / losses), with a paired bootstrap 95% interval for the difference. Page recall@5 (answerable questions): two-sided paired sign-flip permutation test. Holm over these three comparisons only, per metric; no other arm is in this family. The vs-base family (`significance.md`) is unchanged. A no-answer (D60) counts as incorrect.

| run | pipeline | vs | n | Δacc | 95% CI | wins/losses | p | p Holm | ΔPgRec@5 | p | p Holm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | A | naive_baseline | 150 | +0.120 | [+0.020, +0.213] | 39/21 | 0.027 | 0.055 | +0.236 | <0.001 | <0.001 |
| pipeline_B | B | naive_baseline | 150 | +0.033 | [-0.060, +0.127] | 28/23 | 0.576 | 0.576 | -0.021 | 0.775 | 0.775 |
| pipeline_C | C | naive_baseline | 150 | +0.213 | [+0.127, +0.300] | 43/11 | <0.001 | <0.001 | +0.261 | <0.001 | <0.001 |
