# Running DocRAG on Kaggle

The development laptop (4 cores, 7.8 GB RAM, a 5400 rpm hard disk) cannot run the heavy steps:
the layout pass paged itself to a standstill there (PROGRESS.md D37). It is now a thin client.
It edits code, runs narrow tests, commits, and drives Kaggle with `docrag kaggle ...`. Every
heavy step runs in a private Kaggle session; GitHub Actions runs the full test suite and mypy
for every pull request and every push to `main`.

`uv run docrag next` always prints the single next step.

## How a session works

* **Definition.** `configs/kaggle.yaml` defines each session: GPU or not, the datasets and
  earlier sessions it mounts, the secrets it needs, and its `docrag` steps.
* **Push.** `docrag kaggle push <session>` pins the notebook to `HEAD`, which must already be
  on GitHub. It re-versions the private dataset `docrag-state` (the laptop's spend and usage
  ledgers plus its spend ceilings; no keys) and pushes the notebook **without running it**.
* **Setup inside Kaggle.** The notebook clones the repo at that commit and installs exactly
  what `uv.lock` pins. On a GPU session it swaps in CUDA builds of the same torch and
  torchvision versions.
* **Secrets.** The API keys come only from Kaggle Secrets, via `kaggle_secrets.UserSecretsClient`.
  Their values are never printed, logged or written to any file. **Kaggle gives secrets only to runs
  started from the notebook editor**, never to runs started with `kaggle kernels push` (checked
  2026-12-10: sessions 0 and E both got none, although the secrets were attached; the CLI has no
  secrets field, kaggle-cli issue #582). So the sessions that need keys (E, B) are pushed without
  `--run` and started on kaggle.com: open the notebook -> Edit -> Add-ons -> Secrets -> tick
  MISTRAL_API_KEY, GEMINI_API_KEY, DOCRAG_EDGAR_USER_AGENT -> run no cell -> Save Version -> Save &
  Run All (Commit) -> Save. That starts a batch run (a new version). Then stop only the editor's own
  session, with the power button inside the editor; the batch run goes on. Never stop the version
  that is queued or running. `docrag kaggle push E --run` refuses with these steps.
  Sessions without keys (0, A) are started with `push <s> --run`. `push B --prepare` creates
  Session B's notebook early (never run; the eval dataset is left out until it exists), so its
  secrets and settings can be checked ahead of time; the real `push B` follows the gate.
* **Saved versions.** A version saved without running (`push` without `--run`) shows a "run" that
  ends COMPLETE at once without executing anything, and its output is empty. A session mounts the
  *latest* version of its source notebook, so a source session is never pushed again after its
  run until the sessions that mount it have started (E before A starts, A before B starts).
* **Run.** `python -m docrag.remote.runner <session>` places the raw PDFs (and refuses a
  dataset that doesn't match the manifest at that commit). It copies earlier sessions' outputs
  in, merges every ledger, and runs the steps; the first failure stops it. It then writes
  `summary.json`, `summary.md` and `ledgers.json` to `/kaggle/working`. The next session mounts
  that output (`kernel_sources`), so large data never passes through the laptop.
* **Fetch.** `docrag kaggle fetch <session>` lists the outputs with sizes and downloads only the
  summary files (`--large` downloads everything). It merges the session's ledgers into the
  laptop's.

**One budget.** Every machine and session run writes its own spend and usage counters (its
*origin*), and merging keeps the larger value per counter. Both spend ceilings are therefore
global: `DOCRAG_SPEND_CEILING_USD=19`, and inside it `{"google": 11, "mistral": 8}` for the
Gemini prepaid credit and the Mistral credit. `docrag status` and every session summary show
the spend in total and per family.

**Secrets, once per notebook.** After the first `push` of a session, open the notebook on
kaggle.com, go to **Add-ons -> Secrets** and tick `MISTRAL_API_KEY`, `GEMINI_API_KEY` and
`DOCRAG_EDGAR_USER_AGENT`. Then start it from the editor, as described above: a run started with
`push --run` gets no secrets.

## The order, end to end

| # | Step | Command | Who / where | Time |
|---|---|---|---|---|
| 1 | Upload the 60 re-rendered PDFs and the manifest (dataset `docrag-raw`, 86 MB) | `uv run docrag kaggle upload-raw` | laptop -> Kaggle | ~10 min |
| 2 | Push Session 0 (not started) | `uv run docrag kaggle push 0` | laptop | ~5 min |
| 3 | (Session 0 needs no keys) | - | - | - |
| 4 | **Session 0** (GPU): layout v3 parse of all 60 filings (Docling), stub enrichment, corpus statistics and the mojibake check | `uv run docrag kaggle push 0 --run`, then `status 0`, then `fetch 0` | Kaggle T4 | ran 0.94 h on 2026-12-10 |
| 5 | If the remaining mojibake is near zero: set `ingest.repair_mojibake: false` in both base configs; commit and push (done: Session 0 found no element to repair) | edit, git | you / laptop | 10 min |
| 6 | Model check (already run on the laptop; it is light) | `uv run docrag check-models` | laptop + APIs | 2 min |
| 7 | **Session E** (CPU, no GPU hours): check-models, real enrichment, naive-baseline parse, candidate questions, the review pack, the quota plan with real counts | `push E`, then start it from the editor (Secrets, Save & Run All), `fetch E` | Kaggle CPU + APIs | the enrichment took 2.1 h in the first run, which then hung until Kaggle's 12-hour limit (PROGRESS.md D46); the rerun from its cache ran 0.28 h on 2026-12-11 |
| 8 | Review pack to the laptop: the candidates with a pre-rendered review crop each, the enriched parse and the chart crops (sizes shown first; installed into `data/`, never replacing a different local file without `--overwrite`) | `uv run docrag kaggle fetch E --review` | laptop | ~10 min |
| 9 | Review candidates (with the pre-screen; every decision yours); label charts | `uv run docrag eval-review --target 150 --assist --reviewer <you>`, `uv run docrag chart-label` | you | ~6.5 h + ~2 h |
| 10 | **Session A** (GPU, while you review): every embedding of the 13 text indexes (two-pass semantic chunking) in fp32 into the content cache, the ColSmol vs ColQwen2.5 benchmark, ColSmol and then ColQwen2.5 page embeddings for all 60 filings, the GPU-vs-CPU check (200 texts per model, 5 pages per page model); stops cleanly at its 11 h budget | `push A --run` (no keys), `fetch A` | Kaggle T4 x2 | ran 6.52 h on 2026-12-11; its last step, ColQwen2.5's pages, failed and moved to A2 (D51) |
| 10b | **Session A2** (GPU, `docrag-sa2-colqwen`): Session A's two unfinished steps, the ColQwen2.5 page embeddings of all 60 filings and their check, in the dtype and placement the benchmark selected (float16 on one T4; float32 over two T4s failed in A, PROGRESS.md D51); it mounts A's output and keeps it in its own, so Session B gets A's data from A2 without copying it twice; pages already cached are skipped, so a rerun resumes; a page whose float16 vectors overflow (NaN/inf) is recomputed in float32 on the CPU, at most 40 (PROGRESS.md D54) | `push A2 --run` (no keys), `fetch A2` | Kaggle T4 x2 | ran 1.84 h on 2026-12-14; its float16 vectors failed their check and are in no result (D56) |
| 10c | **Session G2** (CPU, `docrag-sg2-questions`): candidate questions round 2, about 30 multi_hop and 15 unanswerable (PROGRESS.md D55); mounts E's output; needs GEMINI_API_KEY, so it is pushed with `--prepare` and started from the editor (Edit, Add-ons, Secrets: tick GEMINI_API_KEY, Accelerator: None, Save Version, Save & Run All); at most $0.45 | `push G2 --prepare`, then the editor; `fetch G2` | Kaggle CPU | ran 0.10 h on 2026-12-14 |
| 10d | **Session A3** (GPU, `docrag-sa3-colqwen-float32`): the ColQwen2.5 page embeddings of all 60 filings again, in float32, and their check at the strict 0.9999 (A2's float16 vectors failed theirs and stay out of every result, PROGRESS.md D56); first a float32-only benchmark, so it stops at once if float32 does not run; one L4 (float32 fits on one GPU), or two T4s with the placement fix (D57); mounts A2's output and keeps it in its own; no keys; the vision arm runs only after this check passes, from a session that mounts A3 | `push A3 --run --accelerator NvidiaL4X1` (no keys), `fetch A3` | Kaggle L4 (or T4 x2) | ran 5.55 h on 2 x T4 on 2026-12-15 (pushed for an L4); passed its check, PROGRESS.md D59 |
| 11 | Gate 2: `docrag gate` (goldset >= 150 verified, 40 chart labels, Session A's check passed (A counts as complete once A2 ran what it left undone; page vectors only in float32, at 0.9999 against CPU float32: half precision never counts, PROGRESS.md D56, and A3's float32 check supersedes A2's float16 one, D57), no billing stop, worst-case sweep cost <= 85% of what is left of each provider's real balance and cap; with `--vision-arm`, the ColQwen2.5 arm's extra cost too) and `docrag ablate --dry-run` | `uv run docrag gate`, `uv run docrag ablate --dry-run` | laptop | - |
| 12 | Upload the verified goldset and chart labels (dataset `docrag-eval`); **Session B** (GPU, `docrag-sb-sweep`): every index from Session A's cache on the scratch disk, the sweep (26 runs: the 25 of Gate 2, passed on 2026-12-14, PROGRESS.md D56, and the ColQwen2.5 vision arm, which joined once A3's float32 pages passed their check, D59; float16 ColQwen2.5 vectors stay out of every result); it mounts A, A2 and A3 and copies only A3's output, which carries the others' data, the report, a demo screenshot; the output is results/ only. If it stops (time budget 10.5 h, checked between runs): `fetch B --large`, `upload resume_run3` (its resume dataset since D63; run 2's `resume` stays as it is), `push B --resume` and start it from the editor again; it skips the finished runs. Since D63 the two page indexes are float32 page files built only from the declared sessions' vectors (ColSmol from A, ColQwen2.5 from A3), the page-index runs go first, each in its own process, and `docrag preflight` checks everything before the first API call (`results/parity/`) | `uv run docrag kaggle upload eval`, `push B`, start it from the editor (Secrets, Save & Run All), `fetch B --large` | Kaggle T4 x2 + APIs | run 2 (2026-12-15, 2.21 h) saved 9 of 26 runs and failed at generator_alt (unusable answers, PROGRESS.md D60); run 3 (`e61a6a7`, 2026-12-15, 2.69 h) saved 11 and was killed for memory at pipeline_B (D62); run 4 (`0ead624`, 2026-12-20, 4.10 h) resumed from exactly those 11 (`resume_runs`) and did the other 15 (D63) |
| 12b | **Session D** (GPU, `docrag-sd-demo`, approved by the author on 2026-12-20, D66, D71, D72): the demo screenshot run 4 could not take (its report step failed on Kaggle's `MPLBACKEND`, fixed in D66), then the citation re-measure. It mounts A, A2 and A3 (the parsed corpus and Session A's cache, copied once from A3; A's ColSmol page report for pipeline_C) and B (run 4's results database). It builds base's text index, takes the screenshot with the serving default (one answer call, MISTRAL_API_KEY) and redraws the report from run 4's database. Then it re-answers the goldset for base, top_k_12, naive_baseline and pipeline_C with the fixed citation check, one step per arm, no judge, stopping before $0.75 over all four (`docrag cite-remeasure`). A failed arm or index build exits with 5 and the next step still runs. Nothing in it replaces the official results; it is fetched to `data/kaggle/outputs/D/` | `uv run docrag gate --demo`, `push D`, start it from the editor (Secrets, Save & Run All), `fetch D` | Kaggle T4 x2, the demo answer and up to $0.75 of re-measure answers ($0.45 billed) | ran 1.77 h on 2026-12-21 |
| 12c | **Session R** (GPU, `docrag-sr-recording`, D77): the README animation. It mounts A, A2 and A3 (the parsed corpus and Session A's cache, copied once from A3), builds base's text index and a 300-px WebP thumbnail of every page (both without a key), then serves the serving default, warmed up before it reports ready (D78, D84). It times the search preview on what is typed on the way to the goldset's first questions (300 requests, which reach the 16th; no model call), records the page while goldset question c0216 is typed and answered on Enter (D79), asks it once more without a prepared search to compare the times (D80; two answer calls in all, MISTRAL_API_KEY), and converts the recording to a GIF of at most 8 MB. Nothing in it replaces the official results; it is fetched to `data/kaggle/outputs/R/` | `uv run docrag gate --record`, `push R`, start it from the editor (Secrets, Save & Run All), `fetch R` | Kaggle T4 x2, two answers ($0.0016) | 0.88 h (the fourth run, D85) |
| 13 | Sanity check, then judge validation (draw and freeze the sample from all 26 runs, pre-screen, label, score; METHODOLOGY section 6), final report, docs, commit results | `uv run docrag judge-validate --draw`, `uv run docrag judge-validate --assist`, `uv run docrag report` | you / laptop | ~1 h + writing |

All sessions have run, and their times above are measured. The other times are estimates.

## Making the repository private later (not done)

The repository stays public for now: every session notebook runs `git clone` of
https://github.com/VedantGohel/docrag without credentials and checks out the pinned commit
(`kaggle/session.py`). If it were made private, that clone would fail and every later session would
stop at install. What it would take:

* **Code as a private Kaggle dataset (recommended).** Upload the pinned commit's files
  (`git archive <commit>`, a few MB) as a private dataset (e.g. `docrag-code`) before each push,
  attach it like `docrag-raw`, and let `kaggle/session.py` copy it instead of cloning. No credential
  reaches Kaggle, and sessions started with `docrag kaggle push <session> --run` (0, A, A2, A3)
  keep working.
* **A read-only GitHub token as a Kaggle Secret.** A fine-grained token limited to this repository
  with read-only Contents access and a short expiry, stored as a Kaggle Secret and used only for the
  clone (never printed, removed from the git remote afterwards). Kaggle gives secrets only to runs
  started from the notebook editor, so sessions now started from the CLI would have to be started
  from the editor as well.
* **Timing.** A running session has already cloned, but a queued one clones when it starts: switch
  only when no session is queued or about to be pushed.
* **Elsewhere.** GitHub Actions on a private repository uses the account's included minutes, and the
  README's CI badge needs sign-in to show.

## Rules on the laptop

Run only ruff, narrow tests, git, gh and the Kaggle CLI (`uvx --with six kaggle@latest`). No
model loading, no parsing or indexing, no full test suite, no mypy (CI does those). The laptop
never runs the layout pass again (`.\make.ps1 reparse` refuses). The re-rendered PDFs,
`data/raw/_old_pdfs/` and the v2 layout parse `a1c9e0bb00324b78` stay as they are.
