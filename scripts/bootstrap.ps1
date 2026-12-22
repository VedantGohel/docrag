<#
.SYNOPSIS
  Full DocRAG setup on a clean Windows machine, then verification.

  1. Installs uv if missing (winget, falling back to the official installer script)
  2. Installs a managed CPython 3.12 if none is available
  3. Creates the venv and installs every pinned dependency (uv.lock)
  4. Installs the Playwright Chromium build used for HTML->PDF conversion
  5. Creates .env from .env.example if absent
  6. Writes results/env.json and runs the unit tests

  Usage:  powershell -ExecutionPolicy Bypass -File scripts\bootstrap.ps1
#>
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

function Step($msg) { Write-Host "`n=== $msg ===" -ForegroundColor Green }

Step "1/6 uv"
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    $installed = $false
    if (Get-Command winget -ErrorAction SilentlyContinue) {
        try { winget install --id=astral-sh.uv -e --accept-source-agreements --accept-package-agreements; $installed = $true } catch { }
    }
    if (-not $installed) {
        powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    }
    $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
}
uv --version

Step "2/6 Python 3.12"
uv python install 3.12
uv python find 3.12

Step "3/6 Dependencies (pinned in uv.lock)"
uv sync --all-groups --frozen

Step "4/6 Playwright Chromium (HTML -> PDF for EDGAR filings)"
uv run playwright install chromium

Step "5/6 .env"
if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env from .env.example - fill in MISTRAL_API_KEY and GEMINI_API_KEY (both providers bill API calls)." -ForegroundColor Yellow
} else {
    Write-Host ".env already exists"
}

Step "6/6 Verify"
uv run docrag env
uv run python -c "import torch, transformers, docling, anthropic, qdrant_client, duckdb, fastapi, colpali_engine; print('imports ok; torch', torch.__version__)"
uv run pytest -q
if ($LASTEXITCODE -ne 0) { throw "tests failed" }

Write-Host "`nBootstrap complete. Next: .\make.ps1 acquire -Limit 3" -ForegroundColor Green
