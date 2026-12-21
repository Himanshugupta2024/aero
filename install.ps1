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
    [switch]$WithOcr,
    [switch]$WithWgc,
    [switch]$SmokeTest,
    [switch]$SkipDoctor,
    [string]$VenvName = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$AeroHome = Join-Path $env:USERPROFILE ".aero"
if (-not $VenvName) {
    if (Test-Path (Join-Path $AeroHome "voice-venv\Scripts\python.exe")) {
        $VenvName = "voice-venv"
    } else {
        $VenvName = ".venv"
    }
}
$VenvDir  = Join-Path $AeroHome $VenvName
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
    if ($WithOcr) {
        & uv pip install --python $VenvPy pymupdf pytesseract
    }
} else {
    Write-Host "==> Installing dependencies via pip..." -ForegroundColor Green
    & $VenvPy -m pip install --upgrade pip
    & $VenvPy -m pip install -r (Join-Path $RepoRoot "requirements.txt")
    if ($WithOffice) {
        & $VenvPy -m pip install python-docx python-pptx openpyxl pypdf
    }
    if ($WithOcr) {
        & $VenvPy -m pip install pymupdf pytesseract
    }
}

if ($WithOcr -and -not (Get-Command tesseract -ErrorAction SilentlyContinue)) {
    Write-Host "NOTE: Tesseract OCR binary not found on PATH. Install optionally via: winget install UB-Mannheim.TesseractOCR" -ForegroundColor Yellow
}

if ($WithWgc) {
    $WgcProj = Join-Path $RepoRoot "native\AeroCaptureBridge\AeroCaptureBridge.csproj"
    if (-not (Test-Path $WgcProj)) {
        Write-Host "NOTE: $WgcProj not found; skipping native WGC build (mss fallback active)." -ForegroundColor Yellow
    } elseif (Get-Command dotnet -ErrorAction SilentlyContinue) {
        Write-Host "==> Building native Windows.Graphics.Capture bridge (.NET 8)..." -ForegroundColor Green
        & dotnet publish $WgcProj -c Release -r win-x64 --self-contained false --nologo
        if ($LASTEXITCODE -ne 0) {
            Write-Host "WARNING: Native WGC build failed (exit $LASTEXITCODE); mss capture fallback remains active." -ForegroundColor Yellow
        }
    } else {
        Write-Host "NOTE: .NET 8 SDK not found; skipping native WGC build (mss fallback active)." -ForegroundColor Yellow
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

# 4. Create global aero.cmd shim & record repo_path (single source of truth: repo = code, ~/.aero = data)
foreach ($shadow in @("local_agent", "aero_core")) {
    $sp = Join-Path $AeroHome $shadow
    if (Test-Path $sp) {
        Write-Host "WARNING: $sp exists inside .aero and may shadow $RepoRoot. Move/rename it after backing up." -ForegroundColor Yellow
    }
}
$InstallMeta = @{ repo_path = $RepoRoot; venv_path = $VenvDir } | ConvertTo-Json -Depth 3
Set-Content -LiteralPath (Join-Path $AeroHome "install.json") -Value $InstallMeta -Encoding UTF8

$ShimContent = @"
@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "AERO_HOME=$AeroHome"
set "PYTHONPATH=$RepoRoot;%PYTHONPATH%"
"$VenvPy" -m local_agent.cli %*
exit /b %ERRORLEVEL%
"@
Set-Content -LiteralPath $ShimPath -Value $ShimContent -Encoding ASCII
Write-Host "==> Installed CLI shim at $ShimPath (code=$RepoRoot, data=$AeroHome)" -ForegroundColor Green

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
Write-Host "  3. Connect coding agents (preview-first): aero connect status  |  aero connect <codex|claude-code|cursor|antigravity|opencode>"
Write-Host "  4. Check local live capture: aero vision targets  |  aero vision status"
Write-Host "  5. Launch standby voice mode: $VenvPy -m local_agent.runner --standby"

if (-not $SkipDoctor) {
    Write-Host ""
    Write-Host "==> Running aero doctor..." -ForegroundColor Cyan
    & $ShimPath doctor
}

if ($SmokeTest) {
    Write-Host ""
    Write-Host "==> Running offline smoke checks..." -ForegroundColor Cyan
    & $ShimPath replay --json
    & $ShimPath connect status --json
}
