# Citation grounding, re-measured after D69 (new answers)

New answers to the goldset, made after the citation fix (PROGRESS.md D69, D71, D72); no judge. They are not the sweep's answers, so these numbers stand apart from the official results. Each answer is scored with the sweep's exact check and with the fixed check.

| arm | run_hash | answered | with citations | citations | bare | tag | other | no id | CitPrec exact | CitPrec fixed | Ungrnd exact | Ungrnd fixed | same text as sweep | $ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 8bb6ece876939dac | 150/150 | 140 | 229 | 155 | 70 | 0 | 4 | 0.604 | 0.986 | 0.380 | 0.027 | 118/150 | 0.0819 |
| top_k_12 | 69f1d41182b637c2 | 150/150 | 138 | 210 | 127 | 80 | 0 | 3 | 0.591 | 0.975 | 0.387 | 0.033 | 131/150 | 0.1477 |
| naive_baseline | 02bfcf5506620c97 | 150/150 | 126 | 171 | 152 | 19 | 0 | 0 | 0.857 | 1.000 | 0.120 | 0.000 | 114/150 | 0.0855 |
| pipeline_C | 304e44739d48edfd | 150/150 | 138 | 206 | 174 | 28 | 0 | 4 | 0.819 | 0.982 | 0.173 | 0.027 | 122/150 | 0.1469 |

Spent $0.4619 of the $0.75 cap; complete.

Forms: bare = exactly an element id; tag = a copied `element_id=` / `element_ids=` tag; other = ids inside other wrapping (brackets, quotes, several ids in one string); no id = no element id at all (ungrounded under both checks). Each arm's answers, with the cited strings as written: `citation_remeasure_<arm>_answers.jsonl`.
