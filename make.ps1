<#
.SYNOPSIS
  Windows equivalent of the Makefile.  Usage:  .\make.ps1 <target> [-Arm name] [-Limit n]
  Targets: setup acquire ingest index eval-candidates eval-review ablate report serve test lint fmt docker-up docker-down env spend
#>
param(
    [Parameter(Position = 0)][string]$Target = "help",
    [string]$Arm = "",
    [int]$Limit = 0
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Invoke-Step([string[]]$cmd) {
    Write-Host ">> $($cmd -join ' ')" -ForegroundColor Cyan
    & $cmd[0] $cmd[1..($cmd.Length - 1)]
    if ($LASTEXITCODE -ne 0) { throw "command failed with exit code $LASTEXITCODE: $($cmd -join ' ')" }
}

$armFlag = @(); if ($Arm) { $armFlag = @("--arm", $Arm) }
$limitFlag = @(); if ($Limit -gt 0) { $limitFlag = @("--limit", "$Limit") }

switch ($Target) {
    "setup" {
        Invoke-Step @("uv", "sync", "--all-groups")
        Invoke-Step @("uv", "run", "playwright", "install", "chromium")
        Invoke-Step @("uv", "run", "docrag", "env")
    }
    "env"             { Invoke-Step (@("uv", "run", "docrag", "env")) }
    "acquire"         { Invoke-Step (@("uv", "run", "docrag", "acquire") + $limitFlag) }
    "ingest"          { Invoke-Step (@("uv", "run", "docrag", "ingest") + $armFlag + $limitFlag) }
    "index"           { Invoke-Step (@("uv", "run", "docrag", "index") + $armFlag + $limitFlag) }
    "eval-candidates" { Invoke-Step (@("uv", "run", "docrag", "eval-candidates") + $limitFlag) }
    "eval-review"     { Invoke-Step (@("uv", "run", "docrag", "eval-review")) }
    "ablate"          { Invoke-Step (@("uv", "run", "docrag", "ablate") + $limitFlag) }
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
    "docker-up"   { Invoke-Step @("docker", "compose", "up", "--build", "-d") }
    "docker-down" { Invoke-Step @("docker", "compose", "down") }
    default {
        Get-Content $PSCommandPath | Select-Object -First 5
    }
}
