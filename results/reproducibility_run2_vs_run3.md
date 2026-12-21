# Reproducibility: Session B run 2 vs run 3 (the 9 runs both finished)

Run 2 (commit 2719c45) and run 3 (commit e61a6a7) both ran the same 9 runs
with the same run IDs (same resolved config, same goldset of 150 verified questions, same
models and prompts), each in a fresh Kaggle session that rebuilt every index from the same
cached embeddings. Run 3 is the official result for these runs; run 2's copy is kept as it is.

## Method

For every run ID present in both results databases, each of the 150 questions is compared
between the two runs:

- **same retrieval**: identical ordered list of retrieved chunk IDs (top-k after fusion and
  reranking);
- **same answer**: identical answer text from the answerer (Mistral Small 4, temperature 0);
- **same text, other fields differ**: identical answer text but a different refusal outcome or
  number of citations (both are part of the answerer's structured reply);
- **same verdict**: identical correct/incorrect score;
- accuracy, wins/losses (questions right in run 3 and wrong in run 2 / the reverse), and the
  differences in mean element recall@5, page recall@5, nDCG@10 and MRR (answerable questions);
- every changed verdict is attributed to the first stage that differs: retrieval (different
  chunks), answer (same chunks, different answerer output), or judge (same answerer output,
  different verdict).

The judge (Gemini Flash-Lite, at the provider's default temperature, since Gemini does not
accept one) is checked on its own: every question whose answer text is identical in both runs
and was judged in both is compared by judge score.

Caching: LLM replies are cached by exact prompt. Neither session started with cached answerer
or judge replies (in both, base's spend equals its full cost: $0.089). Within a session, a reply
is reused whenever the exact prompt recurs, e.g. an arm that retrieves the same chunks as base
for a question gets base's answer (in run 3, chart_caption paid $0.013 of its $0.085, chart_none
$0.001). The 9 runs are therefore not 9 independent repeats: base's 150 answers were all fresh
calls in both sessions, and each later arm made fresh calls only where its prompt was new.

## Results

| run | run ID | n | same retrieval | same answer | same text, other fields differ | same verdict | accuracy run 2 | accuracy run 3 | Δ accuracy | wins/losses (3 vs 2) | Δ element recall@5 | Δ page recall@5 | Δ nDCG@10 | Δ MRR | changed verdicts: retrieval / answer / judge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | `8bb6ece876939dac` | 150 | 150 | 123 | 10 | 146 | 0.667 | 0.667 | +0.000 | 2/2 | +0.000 | +0.000 | +0.000 | +0.000 | 0 / 4 / 0 |
| chart_caption | `cafe0c649ab8d142` | 150 | 150 | 120 | 10 | 148 | 0.627 | 0.627 | +0.000 | 1/1 | +0.000 | +0.000 | +0.000 | +0.000 | 0 / 2 / 0 |
| chart_none | `0093f6a12e1ab6f3` | 150 | 150 | 120 | 10 | 148 | 0.627 | 0.627 | +0.000 | 1/1 | +0.000 | +0.000 | +0.000 | +0.000 | 0 / 2 / 0 |
| chart_vlm_table_summary | `bf7005842b602c79` | 150 | 150 | 123 | 10 | 147 | 0.727 | 0.720 | -0.007 | 1/2 | +0.000 | +0.000 | +0.000 | +0.000 | 0 / 3 / 0 |
| chunking_fixed | `8b21c6a741795a4c` | 150 | 150 | 122 | 12 | 147 | 0.687 | 0.680 | -0.007 | 1/2 | +0.000 | +0.000 | +0.000 | +0.000 | 0 / 3 / 0 |
| chunking_parent | `0fd31c85f31bf840` | 150 | 150 | 125 | 9 | 148 | 0.673 | 0.673 | +0.000 | 1/1 | +0.000 | +0.000 | +0.000 | +0.000 | 0 / 2 / 0 |
| chunking_semantic | `73cf8bba8fcee7ec` | 150 | 150 | 125 | 8 | 149 | 0.667 | 0.673 | +0.007 | 1/0 | +0.000 | +0.000 | +0.000 | +0.000 | 0 / 1 / 0 |
| embedder_bge_small | `4c38d754e5bce3fb` | 150 | 150 | 130 | 12 | 148 | 0.647 | 0.647 | +0.000 | 1/1 | +0.000 | +0.000 | +0.000 | +0.000 | 0 / 2 / 0 |
| embedder_e5_base | `eb2c7a4d8017b6cc` | 150 | 150 | 127 | 9 | 144 | 0.693 | 0.693 | +0.000 | 3/3 | +0.000 | +0.000 | +0.000 | +0.000 | 0 / 6 / 0 |

All 9 runs, 1350 question pairs:

- retrieval identical in 1350 (100.0%); every retrieval metric difference is 0.000;
- answer text identical in 1115 (82.6%); 235 answers differ although
  the retrieved chunks are identical (235 of them with the same prompt size, i.e. the
  same prompt); 21 of the 235 differ only in case, punctuation or spacing;
- 90 more have identical text but a different refusal outcome or citation count;
- verdicts identical in 1325 (98.1%); the 25 changed verdicts all
  follow a change in the answerer's output (retrieval 0, answer 25, judge 0);
- the judge scored 360 identical answers in both runs and gave the same score every time
  (0 differences);
- accuracy per run differs by -0.007 to +0.007 (at most one question of 150).

## Conclusion

Retrieval and judging reproduced exactly. All run-to-run differences come from the answerer:
the Mistral API is not deterministic at temperature 0 (identical prompts gave a different answer
for about one question in six, and a different verdict for about one in sixty). The effect on
accuracy is at most ±1 question per run, but it is enough to move borderline results: for
example chart_vlm_table_summary vs base was +0.060 (p 0.004) in run 2 and +0.053 (p 0.008) in
run 3 (exact McNemar, unadjusted). Single-run differences of one or two questions between arms
are within this noise.
