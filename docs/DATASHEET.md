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
* **Source documents.** 60 public 10-K filings from 21 companies (fiscal years 2023-2025;
  technology, healthcare, consumer), listed in `data/raw/manifest.json` and described in
  "Corpus" below. The PDFs are re-creatable from EDGAR with `docrag acquire` and are not part
  of the dataset release.
* **Splits.** None; the set is an evaluation set. Do not train on it.
* **Errors / noise.** Answers were verified by the author (one reviewer) against the page image and
  the evidence a pre-screen pointed to; the author typed every decision (PROGRESS.md D53). Numeric
  answers carry a tolerance; rounding conventions of the filing (millions vs thousands) are
  noted in `notes` where relevant.
* **Confidential data.** None; 10-K filings are public disclosures. They are also the only
  content sent to the free-tier model APIs (see "Collection process").

## Corpus

All numbers in this section come from `docrag corpus-stats`, which reads the cached layout
parse (Docling, TableFormer FAST, 200 DPI; layout signature `a1c9e0bb00324b78`) and writes
`results/tables/corpus_stats.md` and `.csv` (per filing, by sector, by fiscal year, total).
Regenerate both after any re-parse.

* **Filings.** 60 filings, 6,521 pages, from 21 companies, 7 per sector. 18 companies
  contribute all three fiscal years; MCD (FY2023-2024), META and WMT (FY2024-2025) contribute
  two (see README, Limitations).
  * technology: AAPL, ADBE, CSCO, GOOGL, META, MSFT, NVDA
  * healthcare: ABBV, JNJ, LLY, MRK, PFE, TMO, UNH
  * consumer: COST, KO, MCD, NKE, PEP, PG, WMT
* **Size per filing.** 60 to 154 pages (median 104); 636 to 1,772 layout elements
  (median 1,107); 49 to 125 tables (median 74.5).

| | filings | pages | elements | tables | figures | text tokens | table tokens |
|---|---|---|---|---|---|---|---|
| technology | 20 | 2,048 | 22,074 | 1,484 | 118 | 1,132,418 | 431,418 |
| healthcare | 21 | 2,498 | 25,687 | 1,876 | 260 | 1,517,932 | 698,862 |
| consumer | 19 | 1,975 | 18,591 | 1,426 | 134 | 1,115,120 | 451,307 |
| FY2023 | 19 | 2,043 | 20,972 | 1,504 | 170 | 1,158,695 | 503,773 |
| FY2024 | 21 | 2,316 | 23,435 | 1,677 | 171 | 1,337,504 | 549,638 |
| FY2025 | 20 | 2,162 | 21,945 | 1,605 | 171 | 1,269,271 | 528,176 |
| **total** | **60** | **6,521** | **66,352** | **4,786** | **512** | **3,765,470** | **1,581,587** |

* **Elements by type (66,352).** text 38,623; heading 16,367; list_item 5,861; table 4,786;
  figure 512; other 82; footnote 72; caption 49. No page headers or footers: the filings are
  printed from HTML without them.
* **Tables.** 4,755 of the 4,786 tables have at least 2 rows
  (`ingest.min_table_rows_for_summary`); 4,745 also have at least 2 columns and receive an
  LLM summary.
* **Figures.** 512 figure regions were detected, but only 184 have a crop of at least
  40,000 px (`ingest.min_figure_area_px`) and are read by the chart VLM; the other 328 are
  logos, signatures and other small images. Qualifying figures are unevenly spread: 0 to 12
  per filing (median 2), and 9 filings have none. How many of the 184 are data charts is
  known only after the VLM has classified them, so the chart_reading category rests on at
  most 184 figures.
* **Tokens** (`cl100k_base`). 3.77 M tokens of running text (30 k to 108 k per filing) and
  1.58 M tokens of table Markdown.
* **Enrichment workload.** 184 figure readings + 4,745 table summaries = 4,929 calls, of
  which 4,865 are distinct (identical crops or tables in different filings share one cached
  call).

## Collection process

* Pages were sampled with a fixed seed from strata (figure / table / text pages) balanced
  across documents; a VLM (Gemini Flash-Lite, free tier; `gpt-5-mini` in the paid
  configuration) proposed two questions per page using the page image and a menu of element
  ids; a pre-screen checked every candidate and recommended accept, edit or reject with
  evidence (a quote or number and its page); the author accepted, edited or rejected each
  candidate with the source page open, and that decision is the only one recorded. See
  `docs/METHODOLOGY.md` section 3.
* Timeframe: corpus acquired and parsed September-November 2026; questions generated and
  reviewed after that (the goldset records `verified_by`: the author).
* The question-generating model family differs from the answering model family used in the
  DocRAG experiments, and this is asserted at runtime.
* **Data sent to third parties.** Question generation, figure reading, table summaries,
  answering and judging call Mistral's API (billed) and Google's free Gemini API tier. Free
  tiers may use the prompts and outputs to improve the providers' models (Google states this
  for the Gemini API free tier); check Mistral's data terms for your plan. Only public SEC filing content is sent:
  page images, figure crops, table text and passages from the 10-K filings, plus the questions
  and answers derived from them. No personal or confidential data is involved. Use a paid tier
  if your own documents must not be used for training.
* Page images of 54 of the 60 filings show garbled apostrophes, quotes and dashes (an encoding
  bug in the PDF conversion, see PROGRESS.md D24). Reviewers saw these images; the parsed text
  the models answer from is repaired.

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
