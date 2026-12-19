<#
.SYNOPSIS
    Zero-admin Windows installer for Aero (local-first AI voice, desktop, MCP & mission agent).
.DESCRIPTION
    Creates %USERPROFILE%\.aero\.venv, installs Python dependencies (core + optional Office extras),
    copies template configs only if missing, creates %USERPROFILE%\.local\bin\aero.cmd,
    and runs `aero doctor`.
#>
param(
    [switch]$WithOffice,
    [switch]$SkipDoctor
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$AeroHome = Join-Path $env:USERPROFILE ".aero"
$VenvDir  = Join-Path $AeroHome ".venv"
$ShimDir  = Join-Path $env:USERPROFILE ".local\bin"
$ShimPath = Join-Path $ShimDir "aero.cmd"

Write-Host "==> Installing Aero from $RepoRoot" -ForegroundColor Cyan
New-Item -ItemType Directory -Force -Path $AeroHome | Out-Null
New-Item -ItemType Directory -Force -Path $ShimDir  | Out-Null

# 1. Create virtual environment (prefers uv if installed, otherwise python / py)
$VenvPy = Join-Path $VenvDir "Scripts\python.exe"
if (-not (Test-Path $VenvPy)) {
    if (Get-Command uv -ErrorAction SilentlyContinue) {
        Write-Host "==> Creating venv with uv..." -ForegroundColor Green
        & uv venv $VenvDir --python 3.12
    } elseif (Get-Command py -ErrorAction SilentlyContinue) {
        Write-Host "==> Creating venv with py -3..." -ForegroundColor Green
        & py -3 -m venv $VenvDir
    } elseif (Get-Command python -ErrorAction SilentlyContinue) {
        Write-Host "==> Creating venv with python..." -ForegroundColor Green
        & python -m venv $VenvDir
    } else {
        throw "Python 3.11+ not found. Install Python from https://www.python.org/downloads/ or install uv."
    }
}

# 2. Install dependencies
if (Get-Command uv -ErrorAction SilentlyContinue) {
    Write-Host "==> Installing dependencies via uv..." -ForegroundColor Green
    & uv pip install --python $VenvPy -r (Join-Path $RepoRoot "requirements.txt")
    if ($WithOffice) {
        & uv pip install --python $VenvPy python-docx python-pptx openpyxl pypdf
    }
} else {
    Write-Host "==> Installing dependencies via pip..." -ForegroundColor Green
    & $VenvPy -m pip install --upgrade pip
    & $VenvPy -m pip install -r (Join-Path $RepoRoot "requirements.txt")
    if ($WithOffice) {
        & $VenvPy -m pip install python-docx python-pptx openpyxl pypdf
    }
}

# 3. Copy template configs only if missing (never overwrite existing user files)
$Templates = @(
    @{ Src = ".env.example";      Dst = ".env" },
    @{ Src = "user.example.json"; Dst = "user.json" },
    @{ Src = "mcp.example.json";  Dst = "mcp.json" }
)
foreach ($t in $Templates) {
    $srcPath = Join-Path $RepoRoot $t.Src
    $dstPath = Join-Path $AeroHome $t.Dst
    if ((Test-Path $srcPath) -and (-not (Test-Path $dstPath))) {
        Copy-Item -LiteralPath $srcPath -Destination $dstPath
        Write-Host "    Created $dstPath"
    }
}

# 4. Create global aero.cmd shim
$ShimContent = @"
@echo off
setlocal
set "PYTHONUTF8=1"
set "PYTHONPATH=$RepoRoot;%PYTHONPATH%"
"$VenvPy" -m local_agent.cli %*
endlocal
"@
Set-Content -LiteralPath $ShimPath -Value $ShimContent -Encoding ASCII
Write-Host "==> Installed CLI shim at $ShimPath" -ForegroundColor Green

# 5. PATH hint
if ($env:PATH -notlike "*$ShimDir*") {
    Write-Host ""
    Write-Host "NOTE: Add $ShimDir to your User PATH so 'aero' works from any terminal:" -ForegroundColor Yellow
    Write-Host "  [Environment]::SetEnvironmentVariable('Path', `$env:Path + ';$ShimDir', 'User')"
}

Write-Host ""
Write-Host "Next steps:" -ForegroundColor Cyan
Write-Host "  1. Edit $AeroHome\user.json to set your name, wake phrase, Chrome profile, and media folders."
Write-Host "  2. Run 'aero' and type /keys to add free Groq / Gemini / OpenRouter API keys (or use local Ollama)."
Write-Host "  3. Launch standby voice mode: $VenvPy -m local_agent.runner --standby"

if (-not $SkipDoctor) {
    Write-Host ""
    Write-Host "==> Running aero doctor..." -ForegroundColor Cyan
    & $ShimPath doctor
}
