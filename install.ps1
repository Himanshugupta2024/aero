<#
.SYNOPSIS
  One-line, zero-admin Windows installer for Aero (Voice + Global CLI + MCP Agent).
.DESCRIPTION
  Works both piped directly from GitHub (`irm ... | iex`) and from a local clone (`.\install.ps1`).
  Installs Aero into %USERPROFILE%\.aero\, sets up voice-venv using uv (or python -m venv),
  installs pinned dependencies from requirements.txt, and places the global `aero` shim in
  %USERPROFILE%\.local\bin (added to User PATH if missing). Never overwrites your .env,
  brain.json, contacts.json, memory.sqlite, mic.json, or mcp.json.
.EXAMPLE
  irm https://raw.githubusercontent.com/Himanshugupta2024/aero/main/install.ps1 | iex
.EXAMPLE
  & ([scriptblock]::Create((irm https://raw.githubusercontent.com/Himanshugupta2024/aero/main/install.ps1))) -WithDesktopShortcut -WithStartup -PullOllama
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File .\install.ps1
#>
[CmdletBinding()]
param(
  [switch]$WithDesktopShortcut,
  [switch]$WithStartup,
  [switch]$PullOllama,
  [switch]$SkipDoctor,
  [string]$Branch = 'main'
)

$ErrorActionPreference = 'Stop'

if ($env:OS -ne 'Windows_NT') {
  throw 'Aero currently supports Windows 10/11 only.'
}

$RepoUrl  = 'https://github.com/Himanshugupta2024/aero.git'
$AeroHome = Join-Path $env:USERPROFILE '.aero'
$VenvDir  = Join-Path $AeroHome 'voice-venv'
$VenvPy   = Join-Path $VenvDir 'Scripts\python.exe'
$LocalBin = Join-Path $env:USERPROFILE '.local\bin'
$AeroShim = Join-Path $LocalBin 'aero.cmd'

Write-Host '=== Installing Aero ===' -ForegroundColor Cyan

# 1. Verify prerequisite tools (git is used for irm|iex bootstrap)
$UvCmd  = Get-Command uv -ErrorAction SilentlyContinue
$GitCmd = Get-Command git -ErrorAction SilentlyContinue
$PyCmd  = Get-Command python -ErrorAction SilentlyContinue

if (-not $GitCmd) {
  throw 'Git is required. Install Git for Windows: https://git-scm.com/download/win'
}
if (-not $UvCmd -and -not $PyCmd) {
  throw 'Python 3.11+ (or uv) is required. Install Python from https://www.python.org/downloads/windows/ or uv from https://docs.astral.sh/uv/'
}
if (-not $UvCmd -and $PyCmd) {
  $pyVer = & $PyCmd.Source -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")'
  if ([version]$pyVer -lt [version]'3.11') {
    throw "Python 3.11+ required (found $pyVer)."
  }
}

# 2. Resolve local repo root OR shallow-clone into a temp folder when run via `irm ... | iex`
$TempClone = $null
$RepoRoot = $PSScriptRoot
if (-not $RepoRoot -or -not (Test-Path (Join-Path $RepoRoot 'local_agent\cli.py'))) {
  $TempClone = Join-Path ([System.IO.Path]::GetTempPath()) ("aero-install-" + [guid]::NewGuid().ToString('N').Substring(0, 8))
  Write-Host "Downloading Aero ($Branch) from GitHub..." -ForegroundColor Yellow
  & $GitCmd.Source clone --depth 1 --branch $Branch $RepoUrl $TempClone
  if ($LASTEXITCODE -ne 0 -or -not (Test-Path (Join-Path $TempClone 'local_agent\cli.py'))) {
    if ($TempClone -and (Test-Path $TempClone)) { Remove-Item -Path $TempClone -Recurse -Force -ErrorAction SilentlyContinue }
    throw "Failed to clone $RepoUrl (branch: $Branch)."
  }
  $RepoRoot = $TempClone
}

try {
  # 3. Copy Aero code into %USERPROFILE%\.aero (preserve user data files)
  New-Item -ItemType Directory -Path $AeroHome -Force | Out-Null
  $TargetAgent = Join-Path $AeroHome 'local_agent'
  $SourceAgent = Join-Path $RepoRoot 'local_agent'
  $SameAgent = $false
  try {
    $srcResolved = (Resolve-Path $SourceAgent).Path.TrimEnd('\').ToLowerInvariant()
    $dstPathObj = Resolve-Path $TargetAgent -ErrorAction SilentlyContinue
    if ($dstPathObj) {
      $SameAgent = ($srcResolved -eq $dstPathObj.Path.TrimEnd('\').ToLowerInvariant())
    }
  } catch { $SameAgent = $false }

  if (-not $SameAgent) {
    New-Item -ItemType Directory -Path $TargetAgent -Force | Out-Null
    Copy-Item -Path (Join-Path $SourceAgent '*') -Destination $TargetAgent -Recurse -Force
    Get-ChildItem -Path $TargetAgent -Recurse -Directory -Filter '__pycache__' -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force
  }

  $AeroCoreDst = Join-Path $AeroHome 'aero_core'
  $AeroCoreSrc = Join-Path $RepoRoot 'aero_core'
  if (Test-Path $AeroCoreSrc) {
    $SameCore = $false
    try {
      $cSrc = (Resolve-Path $AeroCoreSrc).Path.TrimEnd('\').ToLowerInvariant()
      $cDstObj = Resolve-Path $AeroCoreDst -ErrorAction SilentlyContinue
      if ($cDstObj) { $SameCore = ($cSrc -eq $cDstObj.Path.TrimEnd('\').ToLowerInvariant()) }
    } catch { $SameCore = $false }
    if (-not $SameCore) {
      New-Item -ItemType Directory -Path $AeroCoreDst -Force | Out-Null
      Copy-Item -Path (Join-Path $AeroCoreSrc '*') -Destination $AeroCoreDst -Recurse -Force
      Get-ChildItem -Path $AeroCoreDst -Recurse -Directory -Filter '__pycache__' -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force
    }
  }

  $AeroCmdSrc = Join-Path $RepoRoot 'Aero.cmd'
  $AeroCmdDst = Join-Path $AeroHome 'Aero.cmd'
  if ((Test-Path $AeroCmdSrc) -and ($AeroCmdSrc.ToLowerInvariant() -ne $AeroCmdDst.ToLowerInvariant())) {
    Copy-Item -Path $AeroCmdSrc -Destination $AeroCmdDst -Force

# 3b. Copy static MIT-licensed catalog data (never touches user caches like openrouter.json)
$CatalogSrc = Join-Path $RepoRoot 'catalog\jiwa_data.json'
if (Test-Path $CatalogSrc) {
    $CatalogDst = Join-Path $AeroHome 'catalog'
    if (-not (Test-Path $CatalogDst)) { New-Item -ItemType Directory -Path $CatalogDst | Out-Null }
    Copy-Item -Path $CatalogSrc -Destination (Join-Path $CatalogDst 'jiwa_data.json') -Force
}
  }

  foreach ($example in @('.env.example', 'mcp.example.json')) {
    $exSrc = Join-Path $RepoRoot $example
    $exDst = Join-Path $AeroHome $example
    if ((Test-Path $exSrc) -and ($exSrc.ToLowerInvariant() -ne $exDst.ToLowerInvariant())) {
      Copy-Item -Path $exSrc -Destination $exDst -Force
    }
  }

  # 4. Create / update voice-venv and install requirements.txt
  $ReqFile = Join-Path $RepoRoot 'requirements.txt'
  if (-not (Test-Path $VenvPy)) {
    Write-Host "Creating virtual environment: $VenvDir" -ForegroundColor Yellow
    if ($UvCmd) {
      & $UvCmd.Source venv --python 3.12 $VenvDir
    } else {
      & $PyCmd.Source -m venv $VenvDir
    }
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $VenvPy)) {
      throw "Virtual environment creation failed (exit code $LASTEXITCODE)."
    }
  }

  Write-Host 'Installing Python dependencies (requirements.txt)...' -ForegroundColor Yellow
  if ($UvCmd) {
    & $UvCmd.Source pip install --python $VenvPy -r $ReqFile
  } else {
    & $VenvPy -m pip install --upgrade pip
    & $VenvPy -m pip install -r $ReqFile
  }
  if ($LASTEXITCODE -ne 0) {
    throw "Dependency installation failed (exit code $LASTEXITCODE)."
  }
  $SitePackages = Join-Path $VenvDir 'Lib\site-packages'
  if (Test-Path $SitePackages) {
    Set-Content -Path (Join-Path $SitePackages 'aero-home.pth') -Value $AeroHome -Encoding ascii
  }

  # 5. Install global `aero` CLI shim into %USERPROFILE%\.local\bin (zero admin)
  New-Item -ItemType Directory -Path $LocalBin -Force | Out-Null
  $ShimSrc = Join-Path $RepoRoot 'bin\aero.cmd'
  if (Test-Path $ShimSrc) {
    Copy-Item -Path $ShimSrc -Destination $AeroShim -Force
  } else {
    @(
      '@echo off'
      'setlocal EnableExtensions DisableDelayedExpansion'
      'chcp 65001 >nul'
      'set "PYTHONUTF8=1"'
      'set "PYTHONIOENCODING=utf-8"'
      '"%USERPROFILE%\.aero\voice-venv\Scripts\python.exe" "%USERPROFILE%\.aero\local_agent\cli.py" %*'
      'exit /b %ERRORLEVEL%'
    ) | Set-Content -Path $AeroShim -Encoding ASCII
  }

  # Add %USERPROFILE%\.local\bin to User PATH if absent
  $userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
  if (-not $userPath) { $userPath = '' }
  $parts = $userPath -split ';' | Where-Object { $_ }
  $hasBin = $parts | Where-Object { $_.TrimEnd('\').ToLowerInvariant() -eq $LocalBin.TrimEnd('\').ToLowerInvariant() }
  if (-not $hasBin) {
    $newPath = ($parts + $LocalBin) -join ';'
    [Environment]::SetEnvironmentVariable('Path', $newPath, 'User')
    $env:Path = "$LocalBin;$env:Path"
    Write-Host "Added $LocalBin to User PATH (restart open terminals to pick it up)." -ForegroundColor Green
  }

  # 6. Optional Desktop & Startup shortcuts
  $Wsh = New-Object -ComObject WScript.Shell
  if ($WithDesktopShortcut -and (Test-Path $AeroCmdDst)) {
    $desktop = [Environment]::GetFolderPath('Desktop')
    $lnkPath = Join-Path $desktop 'Aero.lnk'
    $sc = $Wsh.CreateShortcut($lnkPath)
    $sc.TargetPath = $AeroCmdDst
    $sc.WorkingDirectory = $AeroHome
    $sc.WindowStyle = 1
    $sc.Description = 'Aero Hybrid Voice and Desktop Assistant'
    $sc.Save()
    Write-Host "Created Desktop shortcut: $lnkPath" -ForegroundColor Green
  }

  if ($WithStartup -and (Test-Path $AeroCmdDst)) {
    $startup = [Environment]::GetFolderPath('Startup')
    $lnkPath = Join-Path $startup 'Aero Standby.lnk'
    $sc = $Wsh.CreateShortcut($lnkPath)
    $sc.TargetPath = $AeroCmdDst
    $sc.Arguments = '--startup'
    $sc.WorkingDirectory = $AeroHome
    $sc.WindowStyle = 7
    $sc.Description = 'Aero Local Voice Assistant (Standby mode)'
    $sc.Save()
    Write-Host "Created Startup shortcut: $lnkPath" -ForegroundColor Green
  }

  # 7. Optional Ollama local model pull
  $OllamaCmd = Get-Command ollama -ErrorAction SilentlyContinue
  if ($PullOllama -and $OllamaCmd) {
    Write-Host 'Pulling Ollama qwen3.5:2b (optional offline fallback)...' -ForegroundColor Yellow
    & $OllamaCmd.Source pull qwen3.5:2b
  }
} finally {
  if ($TempClone -and (Test-Path $TempClone)) {
    Remove-Item -Path $TempClone -Recurse -Force -ErrorAction SilentlyContinue
  }
}

# 8. Post-install summary & read-only doctor check
Write-Host "`nAero installed successfully!" -ForegroundColor Green
if (-not $SkipDoctor) {
  Write-Host "`nRunning aero doctor..." -ForegroundColor Cyan
  & $AeroShim doctor
}

Write-Host "`nNext steps:" -ForegroundColor Cyan
Write-Host '  1. Open a new PowerShell/CMD window and run:  aero'
Write-Host '  2. Add a free Groq key (optional, fast):      aero brain key groq'
Write-Host '  3. Preview safely without clicking:           aero run --dry-run "open notepad"'
Write-Host '  4. Check optional offline voice/AI servers:'
if (-not $OllamaCmd) {
  Write-Host '     - Ollama (optional local AI):  https://ollama.com/download  then: ollama pull qwen3.5:2b'
}
$whisperExe = Join-Path $AeroHome 'whisper.cpp\Release\whisper-server.exe'
if (-not (Test-Path $whisperExe)) {
  Write-Host '     - whisper.cpp (optional offline voice): place whisper-server.exe in %USERPROFILE%\.aero\whisper.cpp\Release\ and a ggml-*.bin model in ...\models\'
}
Write-Host '  5. Add a free offline MCP tool (needs Node.js/npx):'
Write-Host '     aero mcp add sequential-thinking -- npx -y @modelcontextprotocol/server-sequential-thinking'
