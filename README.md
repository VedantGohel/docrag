# DocRAG — Multimodal RAG over documents with tables and charts

[![ci](https://github.com/VedantGohel/docrag/actions/workflows/ci.yml/badge.svg)](https://github.com/VedantGohel/docrag/actions/workflows/ci.yml)

**In short.** DocRAG answers questions about company annual reports (60 SEC 10-K filings from
21 companies, 6,447 pages) and shows the table, chart or paragraph each answer comes from. It
compares three ways of finding the right page: reading the parsed text (A), looking at page
images (B), and both together (C). All three are tested on the same 150 questions, drafted by an
LLM, pre-screened by another, and each verified by the author
([how](docs/METHODOLOGY.md#3-evaluation-set-construction)). Each evaluation result in this summary
links to its table.

- **Pipeline C answers 76.0% of the questions correctly, against 54.7% for a naive baseline**
  (Holm-corrected p < 0.001 over the three pipeline comparisons;
  [`significance_vs_naive.md`](results/tables/significance_vs_naive.md),
  [`runs_overview.md`](results/tables/runs_overview.md)). Pipeline A scores 66.7% with up to 5
  passages per question, and the same 76.0% as C with up to 12, which is what the app serves. C's
  gain over A with 5 passages is not significant after correction (Holm p 0.535), and neither is A's
  own gain from 5 to 12 (Holm p 0.064; [`significance.md`](results/tables/significance.md)).
- **Changing pipeline B's page retriever from ColSmol-256M to ColQwen2.5 lifts it from 58.0% to
  76.0%** (p < 0.001; [`significance.md`](results/tables/significance.md),
  [`runs_overview.md`](results/tables/runs_overview.md)).

![DocRAG demo: a question about Microsoft's 10-K is typed, the closest filing pages follow the typing, then the answer $50,567 million appears with its source table outlined in red on page 78](results/demo/demo.gif)

*The demo page answering c0216, one of the 150 verified questions, recorded live on Kaggle
(2 x T4) at commit `a9e5340`. The question was picked because the evaluation had already
answered it correctly. Nothing between the first key and the answer is cut or sped up.*

* *While the question is typed, the page shows the closest pages so far, by search only. The
  dashed box is the best match. For the whole question, that is the same table in the fiscal 2023
  filing.*
* *On Enter, the full pipeline answers $50,567 million, which matches the checked answer. The red
  box is the table it cites, on page 78 of Microsoft's fiscal 2025 10-K.*
* *The answer took 3.15 s from Enter: 2.00 s for the rest of the search, then 1.13 s for the answer
  model. The server was warmed up first, the model's API client included. Asked once more, off
  camera and without the search's head start, the question took 3.79 s. Single calls, not a
  benchmark ([the times](#the-demo-page)).*

DocRAG answers questions over SEC 10-K filings whose answers live in prose, tables, or charts,
and ships with an ablation harness that measures which design choices actually matter.
Two retrieval pipelines are built and compared head to head, plus their fusion:

| Pipeline | What it does |
|---|---|
| **A. Parse-and-index** | Docling layout parsing → typed elements; tables as Markdown + HTML + LLM summary; charts read by a VLM into structured data tables; text chunking (4 strategies); BGE-M3 dense + BM25 hybrid with RRF; cross-encoder reranking; query transforms |
| **B. Vision-native** | Page images embedded with a late-interaction retriever (ColSmol-256M; ColQwen2.5 in the vision_colqwen arm), stored as float32 page files and searched with exact MaxSim (PROGRESS.md D63); pages passed to the answerer as images with their PDF text |
| **C. Fusion** | A's and B's candidate lists fused with RRF before reranking |

Answers cite element ids, which are programmatically verified against the ids the model was shown;
ungrounded citations are reported as a metric, never dropped.

## How it works

```mermaid
flowchart LR
  subgraph offline["Built once, on Kaggle"]
    pdf["60 filings (PDF)"] --> parse["Docling layout parse:<br/>text, tables, charts"]
    parse --> enrich["tables as Markdown/HTML + summary;<br/>charts read by a VLM"]
    enrich --> tidx["text index:<br/>BGE-M3 dense + BM25"]
    pdf --> pages["page images"] --> pidx["page index:<br/>ColSmol-256M or ColQwen2.5,<br/>float32 page files"]
  end
  q["question"] --> a["A: hybrid search,<br/>RRF"]
  q --> b["B: exact MaxSim<br/>over pages"]
  tidx -.-> a
  pidx -.-> b
  a --> rr["cross-encoder<br/>rerank"]
  a --> c["C: RRF fusion<br/>of A and B"]
  b --> c
  c --> rr
  rr --> ans["answerer: Mistral Small<br/>(mistral-small-2603)"]
  b --> ans
  ans --> chk["citation check:<br/>cited ids vs shown ids"]
  chk --> out["answer + cited regions"]
  subgraph harness["Evaluation harness"]
    gold["150 verified questions"] --> score["numbers and yes/no by match;<br/>unanswerables by the refusal check;<br/>free text by the LLM judge"]
    score --> tests["paired tests vs base and vs the naive baseline,<br/>Holm-corrected"]
  end
  out --> score
```

Pipeline A reranks its own candidates; pipeline B passes its pages straight to the answerer, as
images with their PDF text; pipeline C fuses both lists, then reranks. Apart from the naive
baseline, the runs of the sweep change one design choice at a time (chunking, tables, charts,
embedder, retrieval mode, reranker, query transform, pipeline, page retriever, top-k, answer model).

## Reproduce

| What | How | Hardware | Cost |
|---|---|---|---|
| The result tables and figures from the stored runs | `uv sync`, then `uv run docrag report` (reads `results/runs.duckdb`) | any CPU, no key | $0 |
| The API on a tiny offline sample | `uv run docrag sample`, then `DOCRAG_STUB=1 DOCRAG_CONFIG=configs/sample.yaml uv run docrag serve` | any CPU, no key | $0 |
| The whole evaluation: parse, embed, index, 26 runs, judge | the Kaggle sessions in [docs/KAGGLE.md](docs/KAGGLE.md), each with `uv run docrag kaggle push <session>`: with `--run` if it needs no API key, otherwise started from the Kaggle editor | Kaggle T4 x2 | $5.136 of API spend for the whole project so far, $0.34 of it an estimate: Google $1.001, Mistral $4.135 (`docrag spend`, 2026-12-22; [Limitations](#limitations-honest-list)) |

## Engineering notes

- **A 47 GB memory blow-up, replaced by exact search over page files.** Embedded Qdrant reloaded
  a page-index collection as Python lists, then float64 arrays: about 47 GB for ColSmol's
  8.53 GB collection on a ~30 GB machine, so the OS killed the sweep ([PROGRESS.md](PROGRESS.md)
  D58, D62). The page vectors now sit in float32 page files, searched with exact MaxSim over
  memory-mapped windows (D63). Before the rerun, the page files of two filings gave the same top 10
  as Qdrant on 20 of 20 questions with both page retrievers
  ([`results/README.md`](results/README.md)). In the rerun the largest run peaked at 8,553 MB
  ([`run_processes.md`](results/tables/run_processes.md)).
- **A citation bug, found by the live demo.** The demo screenshot showed a correct answer whose
  citation was struck out as ungrounded: the model had copied the whole context tag
  (`element_id=...`) and the verifier compared strings exactly ([PROGRESS.md](PROGRESS.md) D69).
  The fix lives in the one function that the API and the evaluation share, with tests on the
  real string. The sweep's citation metrics are disclosed as bounds
  ([`citation_bug_bounds.md`](results/tables/citation_bug_bounds.md)); see Limitations.
  Re-measured with new answers for four systems, citation precision is 0.975 to 1.000 with the
  fixed check and 0.591 to 0.857 with the old exact check on the same answers
  ([`citation_remeasure.md`](results/tables/citation_remeasure.md)).
- **Run-to-run reproducibility.** Nine runs were repeated in two sessions: retrieval was
  identical for all 1,350 questions, and the judge gave the same score to all 360 identical
  answers that it scored in both. The answerer is not deterministic at temperature 0: up to six
  verdicts per run changed, and accuracy moved by at most one question of 150
  ([`reproducibility_run2_vs_run3.md`](results/reproducibility_run2_vs_run3.md)).

## Status

| Phase | State |
|---|---|
| 0 Scaffold + environment | done |
| 1 Corpus | done: 60 filings, 21 companies, 6,447 pages in the UTF-8 re-render that every official run used (the first render had 6,521; PROGRESS.md D24, D34); manifest committed |
| 2 Naive baseline + harness | done: the naive baseline is one of the 26 official runs |
| 3 Eval set | done: 150 questions verified by the author (`data/eval/goldset.jsonl`); Gemini Flash-Lite drafted them, an AI model (Claude) pre-screened them and suggested each decision, and the author made every decision (PROGRESS.md D53, D86) |
| 4 Parse-and-index | done: the 60 filings re-rendered with UTF-8 (6,447 pages) and parsed with Docling, layout v3 (`29c5c8b1ecc18fe4`, 64,883 elements), on a Kaggle GPU; enriched in Session E; text indexes built in Session B (docs/KAGGLE.md) |
| 5 Vision-native | done: page indexes of ColSmol-256M (pipelines B and C) and ColQwen2.5 (the vision_colqwen arm), searched with exact MaxSim over float32 page files (PROGRESS.md D63) |
| 6 Retrieval / fusion / generation | done: pipelines A, B and C ran in the sweep |
| 7 Metrics, judge, ablations | done: 26 official runs (Session B runs 3 and 4), significance tests and judge validation; see "Headline results" |
| 8 Deployment | API + demo page done; the API serves `configs/serve.yaml` (the top_k_12 arm) by default; the demo page shows a live search preview while you type (`/retrieve`, no model call) and answers on Enter; the Docker image is built and smoke-tested in CI (no key: stub models and the offline sample), and the demo page is tested end to end in headless Chromium; the README animation and the screenshot come from Session R |

Corpus numbers: `results/tables/corpus_stats.md` (`docrag corpus-stats`). Two plans made before the
runs: the API workload and calendar in `results/tables/quota_plan.md` (`docrag quota-plan`), and
the time and disk the indexes would need on a laptop's CPU in `results/tables/index_plan.md`
(`docrag index-plan`). Live state of a checkout: `docrag status`; the single next step towards the
final report: `docrag next`. Decision log: `PROGRESS.md`.

## Models and API cost

**API cost: metered on both providers, capped at $19 in total, $11 for Gemini and $8 for
Mistral.** Both providers are paid. Gemini runs on the paid tier with prepaid credit
(PROGRESS.md D38), so its roles carry Google's published prices, including a dated price
change for `gemini-3.8-flash` on 2027-01-01. Mistral bills pay-as-you-go from a $10 credit with
auto recharge off (D40); its free mode "doesn't include API access" ([usage and
limits](https://docs.mistral.ai/admin/billing-usage/usage-limits)). Its roles carry its list
prices. One spend ledger meters every call, per model family, and is merged across the development
laptop and the Kaggle sessions, so `DOCRAG_SPEND_CEILING_USD` (total) and
`DOCRAG_SPEND_CEILING_BY_FAMILY_USD` (`{"google": 11, "mistral": 8}`: Gemini's prepaid credit, and
Mistral's minus room for tax) are global. A provider's "payment required" (HTTP 402: an empty
prepaid balance, used-up credits or a spending limit) stops the run cleanly; it is never retried.
`results/tables/quota_plan.md` projects the cost per provider against these ceilings. Spend the
meter missed is added by hand as a labelled estimate (`docrag spend-estimate`): the ceilings count
it, and every spend total (`docrag status`, `docrag spend`, the quota plan, the gate, the session
summaries) marks it as an estimate. The ledger holds one: **estimated uncounted Gemini thinking
tokens, Session E: $0.34 (not console-verified)** (PROGRESS.md D46, D47). The providers' prepaid
balances remain the hard limit.

Every LLM/VLM role goes through one OpenAI-compatible client; the provider, model id,
endpoint and request details are config fields in `configs/base.yaml`.

| Role | Model | Provider | Family |
|---|---|---|---|
| answerer, table summaries, query transforms | Mistral Small (`mistral-small-2603`) | Mistral | mistral |
| generator ablation arm (`generator_alt`) | Mistral Large 4 (`mistral-large-4-0`, reasoning `low`) | Mistral | mistral |
| chart VLM | Gemini 3.8 Flash (`gemini-3.8-flash`, paid tier) | Google | google |
| question generator, judge | Gemini Flash-Lite (`gemini-3.5-flash-lite`, paid tier) | Google | google |
| embeddings, reranking | BGE-M3, bge-reranker-v2-m3 | open weights, run on the Kaggle GPUs | - |
| page retrieval | ColSmol-256M (pipelines B and C); ColQwen2.5 (`colqwen2.5-v0.2`, the vision_colqwen arm) | open weights, run on the Kaggle GPUs | - |

`docrag check-models` checks the model ids against the providers' own model lists and sends one
text and one image call per model. All four API models passed on 2026-12-10 (PROGRESS.md D40), and
the official results used exactly these ids. The question generator and the judge are the same
model, from a different family than the answerer; the harness enforces the different family at
runtime.

**Quotas.** Providers limit requests and tokens per minute, per day or per month, per model.
The limits are config fields (`models.<role>.limits`), enforced client-side across processes;
a per-minute `429` is retried after `Retry-After`, and when a model's daily quota is used up
the command stops with the reset time in IST ("rerun the same command to continue").
Finished calls are content-cached, so a rerun never repeats them, and a half-finished
evaluation run is never recorded. Google does not publish Gemini's paid Tier 1 limits, so the
author read them in AI Studio; Mistral's come from the rate-limit headers of its replies. Both were
checked on 2026-12-11 and are marked `confirmed: true` in the config; see
`results/tables/quota_plan.md`.

An earlier set of paid models (Claude Haiku/Sonnet + `gpt-5-mini`) is kept in
`configs/base_paid.yaml` (`--base configs/base_paid.yaml`). No official run used it, and the
evaluation commands refuse it, because its judge and its answerer are both Claude models. The spend
ceiling applies to both.

## Quickstart

```powershell
git clone https://github.com/VedantGohel/docrag.git; cd docrag
powershell -ExecutionPolicy Bypass -File scripts\bootstrap.ps1   # uv, python, deps, chromium, env.json, tests
Copy-Item .env.example .env           # fill in DOCRAG_EDGAR_USER_AGENT (your contact), MISTRAL_API_KEY, GEMINI_API_KEY
.\make.ps1 acquire -Limit 3           # smoke: 3 filings from EDGAR
.\make.ps1 ingest  -Limit 3 -Stub     # key-free layout pass (CPU only, no API calls)
.\make.ps1 ingest  -Limit 3           # enrichment (API): reuses the cached layout
.\make.ps1 index   -Limit 3           # chunk + embed + store
.\make.ps1 serve                      # http://localhost:8000  (demo UI at /); needs all 60 filings indexed, without -Limit
.\make.ps1 next                       # on the full corpus: what to do next, by whom, how long
```

Linux/macOS: `make setup`, `make acquire LIMIT=3`, `make ingest STUB=1`, etc. Docker:
`docker compose up --build` starts the app and Qdrant (`QDRANT_URL` is set automatically);
without Docker, Qdrant runs in embedded local mode under `data/processed/qdrant`.

To try the API with no key and no data, `docrag sample` writes, parses and indexes three
synthetic filings with the stub models; then serve them with
`DOCRAG_STUB=1 DOCRAG_CONFIG=configs/sample.yaml docrag serve` and open
http://localhost:8000. In Docker, the same sample is
`docker run --rm -v docrag-data:/app/data <image> docrag sample`, then
`docker run -p 8000:8000 -v docrag-data:/app/data -e DOCRAG_STUB=1 -e DOCRAG_CONFIG=configs/sample.yaml <image>`.
CI does the same inside the Docker image for every pull request and every push to `main`
(`scripts/docker_smoke.sh`): the container starts, `/ready` turns ready, Docker's healthcheck (on
`/ready`) passes, the search preview returns pages, a page thumbnail renders, and a query returns
an answer with a grounded, drawn citation. With no data or no key the API answers with the reason
(503) instead of hanging; `/health` is liveness and always answers. There is no hosted demo.

### The key-free layout pass

Ingestion has two stages. `.\make.ps1 ingest -Stub` (= `uv run docrag ingest --stub`) runs
the first one without any API key: page rendering, Docling layout parsing and figure crops
for every filing, written to `data/processed/layout/<layout_signature>/`. This is the
expensive part on a CPU: about 5.5 s/page on the development laptop's 4 cores, roughly 10 h for the
first render's 6,521 pages. The parse behind the official results took 0.9 h on a Kaggle GPU.

* **Resumable.** Each filing is saved as soon as it is parsed; re-running the same command
  skips filings that are already on disk, so the pass can be stopped and restarted freely.
* **Reused by real enrichment.** `.\make.ps1 ingest` (no `-Stub`) loads the cached layout and
  only makes the API calls (figure readings, table summaries), each of which is
  content-cached. Stub-enriched output lives in a separate `parsed/<signature>-stub/`
  directory and is never mistaken for real enrichment.
* `-Force` re-does cached work, **including the layout parse**; do not pass it to `ingest`
  unless you intend to spend the CPU hours again.

### The re-parse with the encoding fix (done, on Kaggle)

The first PDFs of 54 filings were printed with the wrong character encoding (PROGRESS.md D24).
All 60 were printed again with UTF-8 declared (`docrag acquire --rerender --redownload`; it moves
the old PDFs to `data/raw/_old_pdfs/`, and the new page counts are in the manifest). The new PDFs
were parsed on a Kaggle GPU on 2026-12-10 (**Session 0**, [docs/KAGGLE.md](docs/KAGGLE.md);
`ingest.layout_version: v3`, with the first parse, `a1c9e0bb00324b78`, kept as v2). `corpus-stats`
then found no element to repair, against 39,783 before, so `ingest.repair_mojibake` is off in both
base configs. Every official run uses the new PDFs.

Every `docrag` command except `status` also writes a plain-text UTF-8 log to
`results/logs/<command>_<YYYYmmdd-HHMMSS>.log` (same content as the console, without colour
codes), so there is no need to pipe output through `Tee-Object`.

Offline smoke of the whole pipeline (no keys, no model downloads): `uv run pytest -q`
runs a 3-document synthetic corpus through pipelines A, B and C with stub models.

## Configuration

`configs/base.yaml` defines the full pipeline, with its model names, chunk sizes and top-k values.
Each `configs/ablations/*.yaml` except the naive baseline's overrides exactly one factor
(vision_colqwen's one of pipeline_B, the others' one of base), and the harness refuses any other arm
that varies more than one. A run is identified by the hash of its resolved config
(`docrag config show --arm chunking_fixed`).

Runtime settings (keys, spend ceiling, paths) come from `.env`; every key is listed in
`.env.example`. `MISTRAL_API_KEY` and `GEMINI_API_KEY` are required for the default config;
`ANTHROPIC_API_KEY` and `OPENAI_API_KEY` only for `configs/base_paid.yaml`. The spend ceiling
(`DOCRAG_SPEND_CEILING_USD`; `.env.example` sets 19, the default without it is 25) and the
per-family ceilings (`DOCRAG_SPEND_CEILING_BY_FAMILY_USD`) are enforced across processes and
machines: the run aborts the moment one is crossed, and `docrag ablate` projects the sweep's
cost before starting. `docrag status` shows the spend per family against its ceiling. Tokens
per query are reported next to cost per query (`results/tables/systems.md`).

`DOCRAG_INDEX_DIR` moves the indexes and the embedded Qdrant store. On the development laptop,
`data/` is on a hard disk where embedded Qdrant needed 377 ms per point against 4.5 ms on the SSD;
for the sweep's 13 text indexes (about 350,000 points) that is ~37 h of writes against ~26 min.
Point it at an SSD folder with ~11 GB free: the text indexes took 4.9 GB in the official runs, and
the two page indexes 6.0 GB (`.env.example`; PROGRESS.md D26, D35).

On a laptop, indexing is CPU-bound. BGE-M3 embedded ~55 tokens/s on the development laptop's 4
cores, which projects to ~147 h of embedding for the 13 text indexes, even though every chunk
shared between arms is embedded once (the content cache cuts the BGE-M3 work ~4x), plus ~20 h for
a page index of a quarter of the pages. `docrag index-plan` makes this projection from the parsed
corpus; `results/tables/index_plan.md` has the breakdown. The official indexes were not built that
way: their embeddings were computed on Kaggle's GPUs, 3.2 h for all the texts
(`results/tables/embed_text_report.json`).

### What the API serves

`configs/serve.yaml` is the serving default: the `top_k_12` arm (pipeline A with up to 12 chunks to
the answerer, as many as fit 6,000 tokens), the best measured configuration that needs no GPU page
index. Its run hash is the `top_k_12` run's and it uses base's text index. It was measured at 0.760
accuracy, tied best with `pipeline_C` and `vision_colqwen` (`results/tables/runs_overview.md`),
but it was chosen on the same 150 questions it was measured on (there is no held-out set), so
0.760 is an optimistic estimate.
`base.yaml` and the arms are unchanged (`tests/test_serving.py` pins all 26 run ids).
`docrag serve --arm <arm>` (or `DOCRAG_ARM`; `base` for base.yaml) serves an arm and
`DOCRAG_CONFIG` an overlay file; `/config` reports which one is served. A request the
model side cannot serve gets a status and the reason: 503 (a missing key, named; a quota,
billing or spend stop), 502 (a failed call) or 504 (no answer within
`DOCRAG_ANSWER_TIMEOUT_S`, default 120 s); the demo page shows it.
With `DOCRAG_WARM_UP=1` the service warms up before it reports ready. It runs one retrieval, so
the first question does not wait for the embedder and reranker to load (skipped when a query
transform would call a paid model). It also loads the answer model's API client (for
OpenAI-compatible endpoints), so the first answer does not wait for that either. The warm-up
sends nothing to the provider and costs nothing. Without a key the service still starts, and the
first answer says that the key is missing. `/health` reports how long both took (`warm_up_s`,
`client_load_s`). The warm-up is off by default; the README animation's recording turns it on
(D78, D84).

### The demo page

The page at `/` previews the search while you type and answers only when you press Enter. The
filing page takes most of the window; the question, the answer and its sources stand beside it.

* **While you type.** From the third word on, the page asks `GET /retrieve?q=` about every
  250 ms, and once more for the text you stop at. That runs only the served configuration's
  first stage (dense + BM25 fused with RRF over the text index). It makes no reranker or model
  call, so it costs nothing. The page shows the top 5 candidate pages as a strip of sheets and
  outlines the best element with a dashed box labelled "best match so far (search only)". It
  sends one request at a time, always for the newest text. A late result never replaces a newer
  one, and repeated queries come from a cache.
* **When you pause.** After 400 ms without a key, the page sends the text to `POST /prepare`,
  which runs its full search, reranker included, in the background. It makes no model call. If
  you then ask that text, the answer uses the finished search or waits for the rest of it; the
  result is the same as without it. Previews and answers always go first.
* **On Enter.** The page asks `/query` (the whole pipeline: reranker and answerer) and streams
  the answer as the model writes it. When the answer is complete, its citations are checked, the
  cited page settles in the viewer and a red box labelled "cited by the answer" is drawn on it.
  Red means that and nothing else on the page. If the answer cites a different page from the
  preview's best match, the page says so, and that the full search reranks the candidates if the
  served configuration does. It never answers on a pause.
* **The next question.** The last answer stays, dimmed and under "You asked: ...", while you type
  the next question and the preview follows it. Typing the old question again brings the answer
  and its box back.
* **Sources.** Each one reads like "Microsoft, fiscal 2025 10-K, page 78"; choosing it brings its
  page and box into view, and so does its sheet in the strip. Page numbers count the pages of the
  PDF. Zoom with the buttons, with `+`, `-` and `0` when the page has the focus, with Ctrl and the
  wheel, or with a double click. A source the answer names but was not given is listed as such and
  never drawn.
* **On a phone** (below 860 px) everything is in one column. The filing page comes right after the
  answer and its sources, cut to the part with the box. On an upright phone a short answer and its
  source fit on one screen; after a longer answer the source is the next thing below it. "Show the
  whole page", or a tap on it, unfolds the rest and the zoom.
* **Details**, closed at first, has the time from the request to the answer, the time waited for
  the search and how much of it ran before you asked, the preview's and the model's time, the cost,
  the element ids, the run hash and the passages the model was given. If loading the API client
  and connecting took 0.1 s or more, the model's time shows both, and the provider's part.
* **Thumbnails.** `docrag thumbs` writes a 300-px WebP of every page to
  `data/page_images/thumbs_w300/`. The API makes a missing one on first request and serves it
  with a long cache lifetime.
* **Motion.** A preview's changes take 200 ms together, and what did not change does not move.
  The one longer moment is the cited page settling and its box being drawn, about a second; on a
  phone the box is drawn when it comes into view. Only transforms, opacity and the filing page's
  scroll position move. With `prefers-reduced-motion` set, the page skips all of it.
* **Look.** Light and dark follow the system. The page has no framework, no build step and no
  call to another host: `frontend/index.html` with its style, script and two fonts in
  `frontend/assets/`. The fonts are Newsreader and Public Sans under the SIL Open Font License;
  their licences are next to them.
* **Tests.** `tests/test_api.py` checks `/retrieve` in stub mode, including that it makes no
  model call. CI's `e2e` job runs `tests/test_e2e_demo.py` in headless Chromium on the offline
  sample: type, preview, pause (no answer), Enter, a grounded drawn citation. In the same job
  `tests/test_demo_page.py` checks the timing of the requests, late results, the streamed answer
  and the motion with a clock the test controls. In 11 states, from loading to error, it checks
  the text contrast (WCAG AA, both themes) and that nothing overflows at 1440, 1024 and 390 px. It
  also checks the keyboard and what a screen reader hears. `tests/test_served_search.py` checks
  that a prepared search equals an unprepared one and gives way to previews and answers. The job
  also puts `/retrieve`'s p50/p95 in stub mode in the job summary (`docrag preview-latency`);
  those are the offline sample's numbers, not the real index's.

![DocRAG demo page: the answer $50,567 million on the left, the candidate pages beside it, and the cited table outlined in red on page 78 of Microsoft's fiscal 2025 10-K](results/demo/demo_answered.png)

*The end of the recording: one live answer from the serving default to question c0216, which
matches the checked answer. Its one citation, `MSFT_2025:p78:table1`, is grounded and one of the
question's gold elements.*

**The recording** at the top is Session R's (`docrag demo-record`, D85). The server had warmed up
first (`DOCRAG_WARM_UP=1`): it ran one retrieval, which loads the embedder and the reranker
(85.5 s), and it loaded the answer model's API client (3.3 s). Then it answered the previews timed
below, and the recording came after them. The recorder typed the question without a stop, in
11.0 s, and pressed Enter one second later. Then it asked the same question once more, off camera
and without the search's head start (with one extra space in it, so that nothing came from a
cache). The record of both is `results/demo/demo_record.json`.

| | Recorded: search begun before Enter | Asked again: no head start |
|---|---|---|
| Enter to the answer on the page | 3.15 s | - |
| Request to answer | 3.13 s | 3.79 s |
| Waited for the search | 2.00 s of its 2.51 s | 2.97 s |
| Answer model | 1.13 s | 0.82 s |
| ... before its first token | 0.71 s | 0.42 s |
| ... of that, opening the connection | 0.10 s | 0.06 s |

* **The wait for the search** was 1.0 s shorter in the recording. 0.5 s of the search ran before
  Enter, and the search itself took 0.5 s less, probably because the preview had already done its
  first stage. Both searches gave the model the same passages in the same order with the same
  scores.
* **An earlier recording, which this one replaced, took 10.5 s** from Enter to the answer (D83,
  `results/demo/demo_record_run3.json`). 7.7 s of that were the wait for the model's first token,
  which then included loading the API client. In the newer run that load took 3.3 s, so it probably
  explains only part of the difference. The rest is probably mostly the provider's reply time,
  which varies and which this project does not control.
* These are single calls, not a benchmark.

**Preview latency on the real index** (`results/demo/preview_latency.md`): p50 374 ms, p95 472 ms,
max 911 ms over 300 previews, one at a time. They are the first of the 397 texts typed on the way to
20 goldset questions and reach the 16th question. It was timed over HTTP on the Kaggle machine that
served the demo, so there is no network time in it. In the recording, with the browser and the
recorder on the same machine, the 16 previews took 0.34 to 0.91 s on the server.

## Commands

| Command | Purpose |
|---|---|
| `docrag env` | detect hardware/software profile → `results/env.json` |
| `docrag status [--json]` | read-only overview: manifest, layout parse (s/page, ETA), enrichment (real vs stub), indexes, eval set, runs, today's API usage and remaining quota per model, which API keys are set |
| `docrag next [--json]` | read-only: the single next step towards the final report (command, what it does, who does it, expected time); stops at your review and labeling steps |
| `docrag check-models` | verify the configured model ids against each provider's model list and probe one text + one image call per model (at most 10 API calls, no retries); for each model it says "usable (paid plan)", "usable on free mode", "billing required (402/403)" or "model id not found" and what to change |
| `docrag clear-stops [--model M]` | forget recorded quota stops, e.g. after enabling billing |
| `docrag spend-estimate --family F --usd X --label L` | add spend the meter missed as a labelled estimate: counted by every ceiling, marked "estimated" in every spend total; raised, never lowered |
| `docrag acquire [--limit N]` | download 10-K filings, convert to PDF, write manifest |
| `docrag acquire --rerender [--redownload]` | print the manifest's filings to PDF again with UTF-8 declared (old PDFs and page images moved aside; resumable) |
| `docrag ingest [--arm A] [--limit N] [--stub]` | render, layout-parse, enrich (figures via VLM, table summaries); `--stub` = key-free layout pass |
| `docrag index [--arm A]` | chunk, embed, store (text and/or vision index) |
| `docrag index --all-arms` | every text and vision index the 26-run sweep needs, each built once (resumable) |
| `docrag index-plan [--measure]` | CPU time and disk for all indexes from the parsed corpus; `--measure` times each embedder on your CPU → `results/tables/index_plan.{json,md}` |
| `docrag corpus-stats` | real corpus statistics from the cached layout parse → `results/tables/corpus_stats.{csv,md}` |
| `docrag quota-plan` | calls, tokens, cost and quota days per stage under the configured rate limits and prices → `results/tables/quota_plan.md` |
| `docrag eval-candidates` | propose ~260 Q/A candidates with the different-family generator |
| `docrag eval-review [--target N] [--assist]` | the author's verification TUI → `data/eval/goldset.jsonl`; `--target` verifies N questions in the planned category mix, then stops; `--assist` shows the AI pre-screen's recommendation, evidence and proposed edit (`data/eval/prescreen.jsonl`), and every decision is typed by the author |
| `docrag run [--arm A]` | one evaluation run → row in `results/runs.duckdb` |
| `docrag ablate [--dry-run]` | all arms, one factor at a time, with spend projection |
| `docrag judge-validate` | the author's labels vs the LLM judge → Cohen's kappa |
| `docrag chart-label` | chart ground truth → VLM hallucination rate by chart type |
| `docrag chart-axis-score` | axis-read chart values vs the filing's own table (no API calls) |
| `docrag report` | regenerate the result tables and figures from `results/runs.duckdb`, deterministically |
| `docrag serve` | FastAPI service + demo (serves `configs/serve.yaml` by default) |
| `docrag thumbs [--width 300] [--workers 4] [--limit N]` | 300-px WebP page thumbnails for the demo's search preview (made once; existing ones are kept) |
| `docrag preview-latency [--url U] [--n 200] [--goldset G]` | time the search preview (`/retrieve`) on a running server as the page asks it while someone types; p50/p95/max, no model call |
| `docrag demo-record [--question Q] [--latency-n N] [--unprepared] [--install]` | serve the demo, time its search preview, then record it while a question is typed and answered: `results/demo/demo.gif` of at most 8 MB, made of the browser's exact frames at 1440 px, a still of the answer (`demo_answered.png`), and when each step happened in `demo_record.json` (one answer call; a second with `--unprepared`, which times the same question without a prepared search; ffmpeg) |
| `docrag sample` | Offline sample: three synthetic filings, stub models, no key |

## Headline results

*Official results, frozen at the `v1.0-results` tag.* These are 26 runs on the human-verified goldset of
150 questions, from two Kaggle sessions (`results/README.md`). The full write-up is in
`docs/FINDINGS.md`. Unless a line names another source, the numbers here come from the files in
`results/tables/`, most of them built by `docrag report`. The `per_category_*.md` tables there break
accuracy, citation precision and recall@5 out by question category (text_lookup, table_lookup,
chart_reading, multi_hop, numeric_computation, unanswerable). Pipelines are compared on page
recall@5. "Significant" means Holm p < 0.05 within the comparison's own family.

| run | what it is | page recall@5 | accuracy |
|---|---|---|---|
| naive_baseline | PyMuPDF text dump, fixed 512-token chunks, dense-only top-5, no reranking | 0.503 | 0.547 |
| base (pipeline A) | parse-and-index: hybrid retrieval, reranker, charts read into tables; 5 passages per question | 0.739 | 0.667 |
| pipeline_B | vision-native, ColSmol-256M page retriever; 3 pages per question, so its recall@5 is recall@3 | 0.482 | 0.580 |
| vision_colqwen | pipeline B with ColQwen2.5 as the page retriever; also 3 pages per question | 0.736 | 0.760 |
| pipeline_C | fusion of A and B (ColSmol); 5 passages per question | 0.764 | 0.760 |
| top_k_12 | base, with up to 12 chunks passed to the answerer instead of 5 (as many as fit 6,000 tokens) | 0.739 | 0.760 |

- **Pipelines vs the naive baseline** (`significance_vs_naive.md`; Holm over the 3 pipelines).
  - A and C find a gold page in the top 5 significantly more often: page recall@5 +0.236 and
    +0.261, both with Holm p < 0.001.
  - C also answers significantly more questions correctly: +0.213, Holm p < 0.001.
  - A's accuracy gain, +0.120, is not significant (raw p 0.027, Holm p 0.055). If one
    wrong label and the numeric check were corrected, it would be significant (Holm p 0.041; "Known
    scoring errors" in [Limitations](#limitations-honest-list)).
  - B with ColSmol is no better than naive on page recall@5 (-0.021, p 0.775).
  - B and vision_colqwen retrieve 3 pages per question, while naive, A and C retrieve 5 passages, so
    their page recall@5 is their recall@3. Over the first 3 results of each run, page recall is
    0.426 for naive, 0.676 for A, 0.482 for B, 0.736 for vision_colqwen and 0.701 for C (from the
    run files in `results/runs/`; PROGRESS.md D88). No comparison changes its outcome.
- **ColSmol vs ColQwen2.5** (`significance.md`; a family of one, so raw p). ColQwen2.5 lifts
  pipeline B by +0.254 on page recall@5 and +0.180 on accuracy (34 wins / 7 losses). Both have
  p < 0.001. Both runs retrieve 3 pages per question, against 5 passages for naive, A and C.
- **Single factors vs base** (`significance.md`; Holm over the 25 arms).
  - No arm's accuracy differs significantly from base's.
  - The largest differences within pipeline A, as raw p / Holm p:
    - top_k_12: +0.093 (0.003 / 0.064);
    - top_k_8: +0.073 (0.007 / 0.177);
    - the VLM's chart tables plus its summary: +0.053, 8 wins / 0 losses (0.008 / 0.180);
    - HyDE: -0.073 (0.043 / 0.866).
  - Dense-only retrieval is the only single factor of pipeline A with a significant page recall@5
    change: -0.092 (Holm p 0.041).
  - 19 arms are within the noise; `docs/FINDINGS.md` lists them.
- **What the LLM judge scored** (`scoring_scope.md`).
  - The judge scored 1,212 of the 3,900 answers (31%): the string answers that were neither a
    refusal nor a no-answer. The rest were scored by tolerance match, match or the refusal
    check.
  - **The judge agrees with the author on 98.0% of 50 sampled answers**: 49 of 50 (Wilson 95% CI
    89.5% to 99.6%), Cohen's kappa 0.959
    ([`judge_validation.md`](results/tables/judge_validation.md)).
  - An AI model (Claude) had suggested a label for each of the 50. The author typed every label and
    kept the suggestion on 50 of 50 (0.0% changed;
    [how the labels were made](results/README.md#judge-validation-from-the-authors-labels)).
- **Provenance** (`results/README.md`).
  - 11 runs come from `e61a6a7` (Session B run 3) and 15 from `0ead624` (run 4). Only the page
    indexes changed between the two commits.
  - Checked before run 4:
    - on two filings, the new page files returned embedded Qdrant's top 10 for 20 of 20 questions,
      with both page retrievers (check 3b);
    - base's retrieval was identical for 150 of 150 questions (check 3c).
  - The answerer is not deterministic at temperature 0. The same run's accuracy in two sessions
    moved by at most one question of 150, so comparisons between run-4 arms and base carry about
    one question of noise.

Chart reading: on 34 hand-checked charts with printed data labels (6 types), 0 of 372 values were
wrong (95% upper bound ≈ 0.8%, rule of three). That covers charts that print their values: 70 of the
123 charts read, holding 37% of the values. The other 53, nearly all five-year shareholder-return
graphs, have to be read off the axis. For 36 of them the filing prints the same values in a table
beside the graph; against those tables, 93.4% of the VLM's 665 axis-read values fall within 2% (mean
absolute error 0.7%, worst 5.8%). The remaining 17 (AbbVie, Costco, Alphabet, Meta, Nike) print no
table and stay unmeasured. The axis-read errors grow with how far a value sits below the top of the
chart's scale, not with which series sets that scale: the reads are off by a small share of
the chart's highest value (mean 0.34%, at most 1.4%), so values under about half of it are within 2%
83% of the time against 100% above about 70% of it, which is why NVDA_2025, where NVIDIA's return
stretches the axis about nine-fold over the Nasdaq-100, holds the largest single error (5.8%).
Johnson & Johnson's ten-year graph (JNJ_2023) holds 26 of the 44 errors above 2%.
Sources: `results/tables/chart_hallucination.md` (printed labels, `docrag chart-label`) and
`results/tables/chart_axis_read.md` (axis-read values vs the filings' tables, `docrag
chart-axis-score`; PROGRESS.md D49). No API calls.

## Hardware used for the committed results

**The evaluation ran on Kaggle, with 2 x Tesla T4** ([docs/KAGGLE.md](docs/KAGGLE.md)): the
embeddings, the indexes, the 26 official runs, the citation re-measure and the demo recording. The
local models (BGE-M3, bge-reranker-v2-m3, ColSmol-256M, ColQwen2.5) ran on those GPUs. The layout
parse ran on a Tesla T4 too. Two steps that only call APIs, the enrichment and the question
drafting, ran in Kaggle sessions without a GPU. The API models are Mistral Small as the answerer,
Mistral Large as the generator ablation arm, Gemini 3.8 Flash as chart VLM and Gemini Flash-Lite as
question generator and judge (see "Models and API cost").

**The development machine is a laptop** (profile `cpu_api`, `results/env.json`): Windows 11, Intel
i5-1035G1 (4 cores), 7.8 GB RAM, GeForce MX330 2 GB (driver 511.69; unusable for these models,
torch CPU wheels), no Docker. Code, narrow tests, the review and the labels were done there.

`results/runs.duckdb` and the run files give `env_profile: cpu_api` for every official run. That is
the laptop's profile, which the harness copies from the committed `results/env.json`. It is not
the machine the runs used.

## Limitations (honest list)

* Page retrievers.
  - Pipelines B and C use ColSmol-256M as the page retriever.
  - ColQwen2.5 was run only as one extra arm of pipeline B (vision_colqwen), not in pipeline C.
  - Docling's TableFormer runs in fast mode (PROGRESS.md D9).
* 10-K filings are chart-light. The layout parse finds 407 figures in the 60 filings
  (`results/tables/corpus_stats.md`), many of them logos and signatures. The chart VLM read 123
  charts (PROGRESS.md D49), and the 38 chart-reading questions rest on those. For 15 of the 38, the
  same page also prints the values in a table.
* The questions.
  - The same model, Gemini Flash-Lite, drafted the questions and judges the string answers.
  - Every question names its company and fiscal year, in a fixed prefix (PROGRESS.md D50). That
    makes retrieval easier than for open questions. Accuracy without the prefix was not measured.
  - There is no held-out set. The arms were compared, and the app's configuration was chosen, on
    the same 150 questions.
* Three companies contribute two fiscal years instead of three: WMT and META (EDGAR's `recent`
  submissions window is capped) and MCD, which filled the gap. The corpus has 60 filings from
  21 companies.
* Paid API tiers. Both providers billed every call (PROGRESS.md D38, D40).
  - The project's whole API spend so far is $5.136 of the $19 cap, from the merged spend ledger
    (`docrag spend`, 2026-12-22). The citation re-measure and an earlier demo screenshot (Session D)
    cost $0.45 of it, and the animation (five answers in three runs of Session R) $0.0041.
  - The "$0.4619" in `citation_remeasure.md` is the re-measure's cap accounting, not metered
    spend: it counts 11 answers replayed from the session's own cache at their original cost.
  - By provider: Google $1.001 and Mistral $4.135. Google's share includes an estimated $0.34 of
    Gemini thinking tokens the meter missed (D46, D47).
  - Only public SEC filing content is sent to the providers (see the datasheet).
* Single reviewer.
  - The goldset, the chart labels and the judge-validation labels are verified by the author
    alone.
  - An AI model (Claude Opus 5.5) pre-screened the goldset's candidates and the judge-validation
    sample. It suggested each decision with evidence; every final decision is the author's
    (PROGRESS.md D53, D86).
  - For the goldset, the author reviewed 182 candidates: 79 accepted, 71 edited, 32 rejected. 180
    of these decisions were made with a suggestion on screen, and 178 of them match it.
  - For the judge-validation labels, the author kept the pre-screen's suggestion on all 50 items
    (`results/tables/judge_validation.md`).
* Known scoring errors, found after the results were frozen (PROGRESS.md D87, D89). The official
  results keep them.
  - One of the 150 gold labels is wrong. c0255 asks for AbbVie's common shares outstanding at the
    end of fiscal 2023 and is labelled unanswerable, but the filing gives the number (1,766 million,
    page 61). 23 of the 26 runs gave about that number and were counted wrong; the 3 that refused
    were counted right.
  - One question lost its text in the review. c0198 reads only "In Cisco's fiscal 2025 Form 10-K: p"
    and cannot be answered. All 26 runs were counted wrong on it. Without it, every accuracy would
    be 0.4 to 0.5 points higher, and no accuracy comparison would change.
  - The check for numeric answers reads only the last number. It accepts a missing "million" or the
    like, but converts no other unit, and it reads an amount in parentheses as negative. So it
    counted some right answers as wrong: eight of generator_alt (Mistral Large) that go on to
    another number or repeat the amount in parentheses, "200 basis points" for 2.0 percentage points
    in 23 other runs (c0141), and 11 more answers in 10 runs such as "$(239) million" for 239.
  - With the label and the numeric check corrected, one accuracy comparison changes its outcome:
    pipeline A's gain over the naive baseline becomes significant (68.7% against 56.0%, Holm p 0.041
    instead of 0.055). A single answer decides that. No other comparison becomes significant or
    stops being significant. generator_alt would gain 10 of the 150 questions (70.0% instead of
    63.3%), pipeline C 4 (78.7%), and every other run between 0 and 3.
* Answerer noise. The Mistral answerer is not deterministic at temperature 0. The same run's
  accuracy differed by at most one question of 150 between two sessions
  (`results/reproducibility_run2_vs_run3.md`).
* Citation metrics of the sweep (PROGRESS.md D69). The sweep's citation precision and
  ungrounded-citation rate undercount grounded citations for the Mistral Small text arms.
  - The verifier compared each cited string with the shown element ids exactly. The model often
    copied the whole context tag (`element_id=...`) instead of the bare id, so a citation of an
    element it had been shown counted as ungrounded. The fix came after the sweep.
  - In the 21 pipeline A runs answered by Mistral Small (base and its arms), 26% to 44% of
    citations were flagged. In pipeline B's two runs (page images) 10 of 348 were, and in
    generator_alt (Mistral Large) 1 of 185.
  - The official values stay in every table. Citation precision is a lower bound and the
    ungrounded rate an upper bound. `results/tables/citation_bug_bounds.md` shows the other
    bound per run: citation precision 0.985 to 1.000 if every answer whose citations were all
    flagged was grounded.
  - Accuracy, the retrieval metrics, the significance tests and the judge do not use citations
    and are unaffected. No claim rests on the sweep's citation values.
  - Re-measured after D69, with new answers (Session D, commit `d110f2b`; reported apart in
    [`citation_remeasure.md`](results/tables/citation_remeasure.md), not replacing the official
    values). base, top_k_12 (the serving default), naive_baseline and pipeline_C answered the
    150 questions again, with no judge.
    - With the fixed check, citation precision is 0.975 to 1.000 and the ungrounded rate 0.000
      to 0.033.
    - On the same new answers, the sweep's exact check gives citation precision 0.591 to 0.857
      and an ungrounded rate of 0.120 to 0.387. Nearly all of the gap is the check.
    - The new answers are not the sweep's: 114 to 131 of 150 have the sweep's text. Pipeline B's
      two runs and generator_alt are barely affected and were not re-measured.
* Encoding. 54 of the 60 filings were first printed to PDF with a wrong character encoding, so
  apostrophes, quotes and dashes appeared garbled in their page images.
  - The filings were re-rendered with UTF-8 and re-parsed before the questions were generated
    and the page indexes were embedded (PROGRESS.md D24, D34).
  - The first parse's text had to be repaired on load. The new one has nothing to repair, so that
    step (`ingest.repair_mojibake`) is off.
* Cross-document reasoning is out of scope (future work).
* The Docker image is built and smoke-tested in CI with the stub models and the offline
  sample. A container with real models, keys and the full index has not been run (no
  Docker on the development host; the real pipeline runs on Kaggle).

## Layout

```
configs/            base.yaml (Gemini paid tier + Mistral), base_paid.yaml, serve.yaml, sample.yaml,
                    corpus.yaml, kaggle.yaml, ablations/ (one factor each, except the naive baseline)
src/docrag/         config, schemas, status, ingest/, index/, retrieve/, generate/, eval/, api/, utils/
frontend/           the demo page: index.html, assets/ (style, script, fonts with their licences)
scripts/            bootstrap.ps1, run_ablations.py, smoke_pipeline_a.py
tests/              unit + integration (stub models, synthetic corpus)
docs/               METHODOLOGY.md, FINDINGS.md, DATASHEET.md, KAGGLE.md
results/            README.md, env.json, runs.duckdb, runs/, tables/, figures/, parity/, demo/
                    (logs/ is written locally)
data/eval/          goldset.jsonl (the 150 verified questions; the candidates are not committed)
```
