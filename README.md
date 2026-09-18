# DocRAG — Multimodal RAG over documents with tables and charts

A research system that answers questions over PDF filings containing text, tables, and charts,
plus an ablation harness that measures which design choices actually move the needle.

> Status: under construction. See `PROGRESS.md` for the phase log.

## Quickstart

```powershell
git clone <repo> docrag; cd docrag
.\scripts\bootstrap.ps1            # installs uv, python, deps, playwright chromium; verifies
Copy-Item .env.example .env        # then fill in API keys
.\make.ps1 acquire                 # download SEC 10-K filings
.\make.ps1 ingest                  # parse + index
.\make.ps1 serve                   # http://localhost:8000
```

Results, environment profile, limitations and findings are filled in as the phases complete.
