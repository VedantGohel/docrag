# Judge validation

The author's labels vs the LLM judge's verdicts on 50 distinct judged string answers sampled from every run (METHODOLOGY section 6).

- Raw agreement: **98.0%** (49/50; Wilson 95% CI 89.5% to 99.6%)
- Cohen's kappa: **0.959**  (acceptable (kappa >= 0.6))
- Judge precision / recall vs the author: 1.0 / 0.966

| | judge: correct | judge: incorrect | total |
|---|---:|---:|---:|
| author: correct | 28 | 1 | 29 |
| author: incorrect | 0 | 21 | 21 |
| total | 28 | 22 | 50 |

Agreement by run family (the run each item was drawn for):

| family | n | agree | disagree | agreement (Wilson 95% CI) |
|---|---:|---:|---:|---|
| text pipelines | 40 | 39 | 1 | 97.5% (87.1% to 99.6%) |
| vision arms | 8 | 8 | 0 | counts only (n < 10) |
| generator_alt | 2 | 2 | 0 | counts only (n < 10) |

- Pre-screen suggestions: the author kept 50 and changed 0 of 50 (0.0% changed).
- Items given by more than one run: 25; items whose runs got different verdicts: 0.

Disagreements (the author's label vs the judge's verdict, for the run the item was drawn for):

| item | question | run | gold | prediction | judge | author |
|---|---|---|---|---|---|---|
| c0202:84c826528ac9 | c0202 | chunking_parent | 95% and $25,494 million | Franchised restaurants represented approximately 95% of McDonald's restaurants worldwide at December 31, 2023. Total Revenues for 2023 were $25.46 billion. | incorrect | correct |
