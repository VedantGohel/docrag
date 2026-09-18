# Datasheet: DocRAG 10-K Multimodal QA goldset

Following the "Datasheets for Datasets" structure (Gebru et al.). File:
`data/eval/goldset.jsonl` (one JSON object per line, schema below).

## Motivation

* **Purpose.** Evaluate retrieval-augmented question answering over SEC 10-K filings where
  the answer lives in prose, a table, or a chart, with element-level provenance so that
  retrieval, generation and citation grounding can be scored separately.
* **Creator.** Built for the DocRAG project (this repository) by its author, with machine-
  proposed candidates verified by hand.
* **Funding.** None.

## Composition

* **Instances.** Question/answer pairs, each tied to one filing (`gold_doc_id`), the page(s)
  the answer comes from (`gold_pages`) and the specific layout element(s) (`gold_elements`,
  ids of the form `<doc_id>:p<page>:<type><n>` from the DocRAG parser).
* **Count.** **[TBD after review]** verified questions from 260 machine-proposed candidates.
* **Categories.** text_lookup, table_lookup, chart_reading, multi_hop (two facts on one
  page), numeric_computation (arithmetic over values on one page), unanswerable
  (plausible question the filing cannot answer). Target mix 20/25/25/15/10/5 %.
  Actual mix: **[TBD]**.
* **Answer types.** numeric (with a per-question relative `tolerance`), string, boolean,
  unanswerable.
* **Source documents.** 60 public 10-K filings (20 companies x FY2023-2025; technology,
  healthcare, consumer), listed in `data/raw/manifest.json`. The PDFs are re-creatable from
  EDGAR with `docrag acquire` and are not part of the dataset release.
* **Splits.** None; the set is an evaluation set. Do not train on it.
* **Errors / noise.** Answers were verified by one reviewer against the page image. Numeric
  answers carry a tolerance; rounding conventions of the filing (millions vs thousands) are
  noted in `notes` where relevant.
* **Confidential data.** None; 10-K filings are public disclosures.

## Collection process

* Pages were sampled with a fixed seed from strata (figure / table / text pages) balanced
  across documents; a VLM (`gpt-5-mini`) proposed two questions per page using the page image
  and a menu of element ids; a human accepted, edited or rejected each candidate with the
  source page open. See `docs/METHODOLOGY.md` section 3.
* Timeframe: September 2026.
* The question-generating model family differs from the answering model family used in the
  DocRAG experiments, and this is asserted at runtime.

## Preprocessing

* Questions are stored as written by the generator or as edited by the reviewer. Answers are
  short strings; numeric answers keep the unit as printed in the filing.
* Gold element ids depend on the DocRAG parser version (`ingest.layout_version`) and the
  Docling version pinned in `uv.lock`; re-parsing with a different parser will change ids.
  Page numbers refer to the Chromium-printed PDF, not to the filing's own page labels.

## Uses

* Intended: evaluating document QA / RAG systems on financial filings, especially their
  handling of tables and charts; measuring citation grounding.
* Not intended: training; questions of investment relevance; any inference about the
  companies beyond what the filings state.

## Distribution

* Format: JSONL with fields `qid, question, answer, answer_type, tolerance, category,
  gold_doc_id, gold_pages, gold_elements, difficulty, verified_by, notes`.
* License: CC BY 4.0 for the questions and annotations. The underlying filings are public
  SEC records.

## Maintenance

* Maintained in this repository; corrections via pull request. Versioned with the repository
  (git tag on release).

## Schema

```json
{
  "qid": "c0042",
  "question": "What was total net sales in fiscal 2024?",
  "answer": "$391,035 million",
  "answer_type": "numeric",
  "tolerance": 0.005,
  "category": "table_lookup",
  "gold_doc_id": "AAPL_2024",
  "gold_pages": [23],
  "gold_elements": ["AAPL_2024:p23:table0"],
  "difficulty": "easy",
  "verified_by": "reviewer-handle",
  "notes": ""
}
```
