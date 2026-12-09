<#
.SYNOPSIS
  Windows equivalent of the Makefile.  Usage:  .\make.ps1 <target> [-Arm name] [-Limit n] [-Stub] [-Force] [-DryRun]
  Targets: setup acquire reparse ingest index index-all eval-candidates eval-review ablate report status next serve test lint fmt docker-up docker-down env spend
  reparse  overnight, resumable: re-download + re-render all 60 filings with UTF-8 declared, then the key-free layout pass
  -Stub   key-free pass: stub LLM/VLM and offline hash embedder (ingest, index, eval-candidates, ablate)
  -Force  redo work that is already cached (acquire, ingest, index). CAUTION: ingest -Force re-runs the ~10 h layout parse.
  -DryRun print the commands without running them
#>
param(
    [Parameter(Position = 0)][string]$Target = "help",
    [string]$Arm = "",
    [int]$Limit = 0,
    [switch]$Stub,
    [switch]$Force,
    [switch]$DryRun
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Invoke-Step([string[]]$cmd) {
    Write-Host ">> $($cmd -join ' ')" -ForegroundColor Cyan
    if ($DryRun) { return }
    & $cmd[0] $cmd[1..($cmd.Length - 1)]
    if ($LASTEXITCODE -ne 0) { throw "command failed with exit code ${LASTEXITCODE}: $($cmd -join ' ')" }
}

$armFlag = @(); if ($Arm) { $armFlag = @("--arm", $Arm) }
$limitFlag = @(); if ($Limit -gt 0) { $limitFlag = @("--limit", "$Limit") }
$stubFlag = @(); if ($Stub) { $stubFlag = @("--stub") }
$forceFlag = @(); if ($Force) { $forceFlag = @("--force") }

switch ($Target) {
    "setup" {
        Invoke-Step @("uv", "sync", "--all-groups")
        Invoke-Step @("uv", "run", "playwright", "install", "chromium")
        Invoke-Step @("uv", "run", "docrag", "env")
    }
    "env"             { Invoke-Step (@("uv", "run", "docrag", "env")) }
    "acquire"         { Invoke-Step (@("uv", "run", "docrag", "acquire") + $limitFlag + $forceFlag) }
    "ingest"          { Invoke-Step (@("uv", "run", "docrag", "ingest") + $armFlag + $limitFlag + $stubFlag + $forceFlag) }
    "index"           { Invoke-Step (@("uv", "run", "docrag", "index") + $armFlag + $limitFlag + $stubFlag + $forceFlag) }
    "eval-candidates" { Invoke-Step (@("uv", "run", "docrag", "eval-candidates") + $limitFlag + $stubFlag) }
    "eval-review"     { Invoke-Step (@("uv", "run", "docrag", "eval-review")) }
    "ablate"          { Invoke-Step (@("uv", "run", "docrag", "ablate") + $limitFlag + $stubFlag) }
    "report"          { Invoke-Step (@("uv", "run", "docrag", "report")) }
    "serve"           { Invoke-Step (@("uv", "run", "docrag", "serve") + $armFlag) }
    "test"            { Invoke-Step @("uv", "run", "pytest", "--cov=docrag", "--cov-report=term-missing") }
    "lint" {
        Invoke-Step @("uv", "run", "ruff", "check", "src", "tests", "scripts")
        Invoke-Step @("uv", "run", "ruff", "format", "--check", "src", "tests", "scripts")
        Invoke-Step @("uv", "run", "mypy")
    }
    "fmt" {
        Invoke-Step @("uv", "run", "ruff", "format", "src", "tests", "scripts")
        Invoke-Step @("uv", "run", "ruff", "check", "--fix", "src", "tests", "scripts")
    }
    "spend"       { Invoke-Step (@("uv", "run", "docrag", "spend")) }
    "status"      { Invoke-Step (@("uv", "run", "docrag", "status")) }
    "next"        { Invoke-Step (@("uv", "run", "docrag", "next")) }
    "reparse" {
        # PROGRESS.md D34. Both steps skip finished filings: rerun the same target after an interruption.
        # Each command writes its full output to results/logs/<command>_<timestamp>.log.
        Write-Host "logs: results/logs/acquire_*.log, results/logs/ingest_*.log" -ForegroundColor Cyan
        Invoke-Step @("uv", "run", "docrag", "acquire", "--rerender", "--redownload")
        Invoke-Step @("uv", "run", "docrag", "ingest", "--stub")
    }
    "index-all"   { Invoke-Step (@("uv", "run", "docrag", "index", "--all-arms") + $stubFlag) }
    "docker-up"   { Invoke-Step @("docker", "compose", "up", "--build", "-d") }
    "docker-down" { Invoke-Step @("docker", "compose", "down") }
    default {
        Get-Content $PSCommandPath | Select-Object -First 8
    }
}
