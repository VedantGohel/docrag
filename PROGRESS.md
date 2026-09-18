# DocRAG progress log

## Environment profile (detected 2026-09-18)

| Item | Value |
|---|---|
| OS | Windows 11 Home 10.0.26200, PowerShell + Git Bash |
| Python | 3.12.0 (system), uv 0.12.7 |
| CPU | Intel i5-1035G1, 4 cores / 8 threads, ~1.0 GHz base |
| RAM | 7.8 GB |
| GPU | GeForce MX330, 2 GB VRAM, driver 511.69 (CUDA 11.6). Not usable for ColQwen; torch CPU wheels used. |
| Docker | not installed -> Qdrant embedded local mode |
| make | not installed -> `make.ps1` mirrors the Makefile |
| Disk | 554 GB free |
| API keys | none present at start (ANTHROPIC / OPENAI / GEMINI all unset) |

Profile name: `cpu_api` (see `results/env.json`).

## Decisions

- **D1 (Phase 0)** CPU-only profile. Local models (BGE-M3, bge-reranker-v2-m3, ColSmol-256M) run on CPU;
  all VLM/LLM calls go through APIs. Pipeline B uses `vidore/colSmol-256M` (a real late-interaction
  multi-vector retriever small enough for CPU) on a reduced document subset controlled by `vision.max_docs`,
  per the spec's CPU fallback. `colqwen2.5` remains selectable in config for GPU hosts.
- **D2 (Phase 0)** Default answerer is `claude-haiku-4-5`; the generator ablation arm uses `claude-sonnet-5`.
  Reason: the $25 ceiling with ~35 arms x 150 questions (~5k generations) rules out Opus-tier pricing.
  Every model is a config key; flipping to `claude-opus-5` is a one-line change in `configs/base.yaml`.
- **D3 (Phase 0)** Question generator is an OpenAI-family model via the `openai` SDK (`gpt-5-mini` by default;
  any OpenAI-compatible endpoint incl. Gemini's works via `base_url_env`). `assert_generator_differs_from_answerer`
  enforces the family split at runtime.
- **D4 (Phase 0)** EDGAR 10-K filings are HTML (iXBRL), not PDF. They are converted to PDF locally with
  Playwright/Chromium after all referenced images are downloaded (rate-limited) and rewritten to local paths,
  so Chromium never hits sec.gov. This preserves tables and the embedded chart images.
- **D5 (Phase 0)** Sectors: Technology, Healthcare, Consumer. Financials avoided because their 10-Ks run 300+ pages,
  which would make CPU-only Docling parsing infeasible in the time budget.
- **D6 (Phase 0)** Run hash = sha256 of canonical JSON of the functional config, excluding `run.name/notes/arm_kind`.
  `ablation_factor()` enforces the one-factor rule against `FACTOR_GROUPS`; tests cover every arm file.
- **D7 (Phase 0)** Bash heredocs for large files failed in this transport; large files are written with the editor
  tool instead. No effect on the repo.

## Phase log

### Phase 0 — Scaffold and environment
- [x] Environment detected and recorded (`results/env.json`)
- [x] `uv` project, 183 pinned packages, `uv.lock` committed; torch CPU index
- [x] Directory structure, `.gitignore`, `.dockerignore`, `.env.example`
- [x] `config.py` (strict pydantic, overlays, hashing, one-factor check), `schemas.py`, utils (cache/cost/logging/env)
- [x] `configs/base.yaml` + 24 ablation arm files
- [x] Makefile / make.ps1 / bootstrap.ps1 / Dockerfile / docker-compose.yml
- [x] Tests: config resolution & hash stability, spend ceiling, content cache

### Phase 1 — Corpus acquisition
- [ ] pending

## Open questions
- API keys are required from Phase 3 onward (and for the non-stub Phase 2 run). See the stop notice.
