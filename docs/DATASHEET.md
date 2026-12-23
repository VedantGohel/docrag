# Datasheet: DocRAG 10-K Multimodal QA goldset

Following the "Datasheets for Datasets" structure (Gebru et al.). File:
`data/eval/goldset.jsonl` (one JSON object per line, schema below).

## Motivation

* **Purpose.** Evaluate retrieval-augmented question answering over SEC 10-K filings where
  the answer lives in prose, a table, or a chart, with element-level provenance so that
  retrieval, generation and citation grounding can be scored separately.
* **Creator.** Built for the DocRAG project (this repository) by its author. An LLM (Gemini
  Flash-Lite) drafted the questions, an AI model (Claude Opus 5.5) pre-screened them and suggested
  a decision on each, and the author made every decision.
* **Funding.** None.

## Composition

* **Instances.** Question/answer pairs, each tied to one filing (`gold_doc_id`), the page(s)
  the answer comes from (`gold_pages`) and the specific layout element(s) (`gold_elements`,
  ids of the form `<doc_id>:p<page>:<type><n>` from the DocRAG parser). For the 8 unanswerable
  questions both lists are empty.
* **Count.** 150 verified questions, from 304 machine-proposed candidates (259 in round 1, 45 in
  round 2). The author reviewed 182 of them: 79 accepted, 71 edited, 32 rejected. Reviewing
  stopped when the category quotas were full.
* **Categories.** text_lookup, table_lookup, chart_reading, multi_hop (two facts from one filing;
  on one page in all but one of these questions), numeric_computation (arithmetic over values on
  one page), unanswerable (plausible question the filing cannot answer). Target mix
  20/25/25/15/10/5 %.
  Actual mix: 30 text_lookup (20.0%), 37 table_lookup (24.7%), 38 chart_reading (25.3%), 22
  multi_hop (14.7%), 15 numeric_computation (10.0%), 8 unanswerable (5.3%).
* **Answer types.** 91 numeric (with a per-question relative `tolerance`), 50 string, 1 boolean,
  8 unanswerable.
* **Difficulty.** 89 easy, 59 medium, 2 hard.
* **Form of the questions.** Every question starts with the same prefix, which names the company
  and the fiscal year ("In Microsoft's fiscal 2025 Form 10-K: ..."; PROGRESS.md D50). That makes
  retrieval easier than for open questions; accuracy without the prefix was not measured.
* **Source documents.** 60 public 10-K filings from 21 companies (fiscal years 2023-2025;
  technology, healthcare, consumer), listed in `data/raw/manifest.json` and described in
  "Corpus" below. The questions cover all 21 companies and 53 of the 60 filings. The PDFs are
  re-creatable from EDGAR with `docrag acquire` and are not part of the dataset release.
* **Splits.** None; the set is an evaluation set, and there is no held-out part. Do not train on
  it.
* **Errors / noise.** Answers were verified by the author (one reviewer) against the page image and
  the evidence an AI model's pre-screen pointed to; the author typed every decision (PROGRESS.md
  D53, D86). 180 decisions were made with the pre-screen's suggestion on screen, and 178 of them
  match it. 70 of the 150 questions carry an edit exactly as it proposed it.
  * One label is known to be wrong. c0255 is labelled unanswerable, but AbbVie's fiscal 2023 filing
    gives the answer (1,766 million common shares, page 61; PROGRESS.md D87).
  * One question is broken. c0198 reads only "In Cisco's fiscal 2025 Form 10-K: p"; its text was
    lost in the review. It was drafted as "What is the approximate number of employees located in
    the United States as of July 26, 2025?" (PROGRESS.md D89). Repair it or leave it out before you
    use the set.
  * Numeric answers carry a tolerance. Their scale (millions or thousands) is often given neither in
    the answer nor in `notes`: c0216's `50567` is in millions.
* **Confidential data.** None; 10-K filings are public disclosures. They, and text derived from
  them, are also the only content sent to the model providers (see "Collection process").

## Corpus

All numbers in this section come from `docrag corpus-stats`, which reads the cached layout parse
(Docling, TableFormer FAST, page images at 200 DPI; layout signature `29c5c8b1ecc18fe4`) and writes
`results/tables/corpus_stats.md` and `.csv` (per filing, by sector, by fiscal year, total). It is
the parse behind the official results, of the PDFs printed again in UTF-8; the first render had
6,521 pages and garbled characters (PROGRESS.md D24, D34). The naive baseline reads the same PDFs
with PyMuPDF instead. Regenerate both files after any re-parse.

* **Filings.** 60 filings, 6,447 pages, from 21 companies, 7 per sector. 18 companies
  contribute all three fiscal years; MCD (FY2023-2024), META and WMT (FY2024-2025) contribute
  two (see README, Limitations).
  * technology: AAPL, ADBE, CSCO, GOOGL, META, MSFT, NVDA
  * healthcare: ABBV, JNJ, LLY, MRK, PFE, TMO, UNH
  * consumer: COST, KO, MCD, NKE, PEP, PG, WMT
* **Size per filing.** 60 to 154 pages (median 103.5); 636 to 1,717 layout elements
  (median 1,083); 48 to 126 tables (median 74.5).

| | filings | pages | elements | tables | figures | text tokens | table tokens |
|---|---|---|---|---|---|---|---|
| technology | 20 | 1,999 | 21,434 | 1,462 | 37 | 1,111,390 | 377,058 |
| healthcare | 21 | 2,489 | 25,000 | 1,868 | 268 | 1,476,344 | 638,908 |
| consumer | 19 | 1,959 | 18,449 | 1,421 | 102 | 1,092,589 | 423,471 |
| FY2023 | 19 | 2,020 | 20,549 | 1,501 | 131 | 1,134,460 | 464,921 |
| FY2024 | 21 | 2,290 | 22,854 | 1,661 | 144 | 1,305,353 | 495,717 |
| FY2025 | 20 | 2,137 | 21,480 | 1,589 | 132 | 1,240,510 | 478,799 |
| **total** | **60** | **6,447** | **64,883** | **4,751** | **407** | **3,680,323** | **1,439,437** |

* **Elements by type (64,883).** text 36,838; heading 16,151; list_item 6,177; table 4,751;
  other 432; figure 407; footnote 72; caption 55. No page headers or footers: the filings are
  printed from HTML without them.
* **Tables.** 4,715 of the 4,751 tables have at least 2 rows
  (`ingest.min_table_rows_for_summary`); 4,708 also have at least 2 columns and received an
  LLM summary.
* **Figures.** 407 figure regions were detected, but only 177 have a crop of at least
  40,000 px (`ingest.min_figure_area_px`) and were read by the chart VLM; the other 230 are
  logos, signatures and other small images. Qualifying figures are unevenly spread: 0 to 11
  per filing (median 2), and 9 filings have none. The VLM classified 123 of the 177 as charts
  (PROGRESS.md D49), so the chart_reading category rests on those.
* **Tokens** (`cl100k_base`). 3.68 M tokens of running text (30 k to 105 k per filing) and
  1.44 M tokens of table Markdown.
* **Enrichment workload.** 177 figure readings + 4,708 table summaries = 4,885 calls, of
  which 4,801 are distinct (identical crops or tables in different filings share one cached
  call).

## Collection process

* Pages were sampled with fixed seeds (42 in round 1, 43 in round 2) from strata (figure / table /
  text pages) balanced across documents.
* A VLM, Gemini Flash-Lite (`gemini-3.5-flash-lite`), drafted two questions per page using the page
  image and a menu of element ids.
* An AI model, Claude Opus 5.5, pre-screened every candidate and recommended accept, edit or reject
  with evidence (a quote or number and its page).
* The author accepted, edited or rejected each reviewed candidate with the source page open, and
  that decision is the one the goldset is built from. See `docs/METHODOLOGY.md` section 3.
* Timeframe: corpus acquired in September 2026, then printed again in UTF-8 and parsed again on
  2026-12-10; questions drafted on 2026-12-11 and 2026-12-14 and reviewed from 2026-12-11 to
  2026-12-14 (the goldset records `verified_by`: the author).
* The question-generating model family differs from the answering model family used in the
  DocRAG experiments, and this is asserted at runtime.
* **Data sent to third parties.** Question generation, figure reading, table summaries,
  answering and judging call Mistral's API and Google's Gemini API, both on paid tiers
  (PROGRESS.md D38, D40). The pre-screens used Anthropic's Claude. Only public SEC filing content
  is sent: page images, figure crops, table text and passages from the 10-K filings, plus the
  questions and answers derived from them. No personal or confidential data is involved.
  If you run this on your own documents, check each provider's data terms for your plan first: a
  free tier may use prompts and outputs to improve the provider's models (Google states this for
  the Gemini API free tier).
* The first PDFs of 54 of the 60 filings showed garbled apostrophes, quotes and dashes (an encoding
  bug in the PDF conversion, PROGRESS.md D24). All 60 were printed again in UTF-8 and parsed again
  before the questions were drafted (D34), so the questions, the review and the official runs use
  the corrected pages.

## Preprocessing

* Questions are stored as written by the generator or as edited in the review, with the fixed
  prefix in front. Answers are short strings, as the generator or the review wrote them. 79 of
  the 91 numeric answers are bare numbers without their unit (`50567` for $50,567 million).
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

* Maintained in this repository; corrections via pull request. Versioned with the repository; the
  official results use the goldset at the tag `v1.0-results`.

## Schema

```json
{
  "qid": "c0216",
  "question": "In Microsoft's fiscal 2025 Form 10-K: What is the total unearned revenue for the Productivity and Business Processes segment as of June 30, 2025?",
  "answer": "50567",
  "answer_type": "numeric",
  "tolerance": 0.0,
  "category": "table_lookup",
  "gold_doc_id": "MSFT_2025",
  "gold_pages": [78],
  "gold_elements": ["MSFT_2025:p78:table1", "MSFT_2025:p78:text5"],
  "difficulty": "medium",
  "verified_by": "vedant",
  "notes": "Combines the section label 'NOTE 12 - UNEARNED REVENUE', explanatory text, and the corresponding table row."
}
```
