<#
.SYNOPSIS
    Build a zero-Git, zero-Python portable Windows x64 zip bundle for Aero.
.DESCRIPTION
    Downloads the official python.org Windows embeddable zip, enables `import site`
    and `..\..\app` in `pythonXY._pth`, bootstraps pip and installs core wheels
    (plus optional Office extras with -WithOffice), ensures pywin32 DLLs resolve
    reliably without admin rights, copies the clean Aero application payload
    (strictly excluding backups, caches, local runtime state, and secrets),
    writes `aero-<version>-win-x64-portable.zip`, and emits `SHA256SUMS.txt`.
#>
[CmdletBinding()]
param(
    [string]$PythonVersion = "3.12.9",
    [string]$ExpectedSha256 = "",
    [switch]$WithOffice,
    [string]$OutputDir = "dist"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

if ($PythonVersion -notmatch '^(\d+)\.(\d+)\.\d+$') {
    throw "Invalid -PythonVersion '$PythonVersion'. Expected format X.Y.Z (e.g. 3.12.9)."
}
$PyShortVer = "$($Matches[1])$($Matches[2])"

$RepoRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
$PyprojectPath = Join-Path $RepoRoot "pyproject.toml"
if (-not (Test-Path -LiteralPath $PyprojectPath)) {
    throw "pyproject.toml not found at $PyprojectPath"
}
$PyprojectText = [System.IO.File]::ReadAllText($PyprojectPath)
$VersionMatch = [regex]::Match($PyprojectText, '(?m)^version\s*=\s*"([^"]+)"\s*$')
if (-not $VersionMatch.Success) {
    throw "Could not parse project version from $PyprojectPath"
}
$AppVersion = $VersionMatch.Groups[1].Value

if ([System.IO.Path]::IsPathRooted($OutputDir)) {
    $ResolvedOutputDir = $OutputDir
} else {
    $ResolvedOutputDir = [System.IO.Path]::GetFullPath((Join-Path (Get-Location).Path $OutputDir))
}
New-Item -ItemType Directory -Force -Path $ResolvedOutputDir | Out-Null

$ZipFileName = "aero-$AppVersion-win-x64-portable.zip"
$ZipPath = Join-Path $ResolvedOutputDir $ZipFileName
$SumsPath = Join-Path $ResolvedOutputDir "SHA256SUMS.txt"

$TempWork = Join-Path ([System.IO.Path]::GetTempPath()) ("aero-portable-build-" + [guid]::NewGuid().ToString("N"))
$StageRoot = Join-Path $TempWork "stage"
$RuntimePyDir = Join-Path $StageRoot "runtime\python"
$AppDir = Join-Path $StageRoot "app"
$EmbedZip = Join-Path $TempWork "python-$PythonVersion-embed-amd64.zip"
$GetPipPy = Join-Path $TempWork "get-pip.py"

$ExcludedDirNames = @(
    "__pycache__",
    "runs",
    "graphify-out",
    "chrome-debug-profile",
    "playbooks",
    ".pytest_cache",
    ".venv",
    "voice-venv"
)
$ExcludedFileNames = @(
    ".env",
    "user.json",
    "brain.json",
    "mcp.json",
    "cloud_consent.json",
    "contacts.json",
    "candidate_profile.json",
    "mic.json",
    "mcp_cache.json",
    "file_undo.json",
    "job_session.json",
    "desktop_state.json",
    "openrouter.json"
)
$ExcludedFilePatterns = @(
    "*.bak",
    "*.pyc",
    "*.pyo",
    "*.key",
    "*.pem",
    "*.sqlite",
    "*.sqlite-wal",
    "*.sqlite-shm",
    "*.db",
    "*.jsonl",
    "*.log"
)

function Test-IsExcludedPath {
    param(
        [Parameter(Mandatory = $true)][string]$RelativePath,
        [Parameter(Mandatory = $true)][bool]$IsDirectory
    )
    $normalized = $RelativePath -replace '/', '\'
    $parts = $normalized.Split('\', [System.StringSplitOptions]::RemoveEmptyEntries)
    foreach ($part in $parts) {
        if ($part -like "*.bak") { return $true }
        if ($ExcludedDirNames -contains $part) { return $true }
    }
    if ($normalized -match '(^|\\)bench\\results(\\|$)') { return $true }
    if ($IsDirectory) { return $false }

    $leaf = $parts[-1]
    if ($ExcludedFileNames -contains $leaf) { return $true }
    if ($leaf -like ".env.*" -and $leaf -ne ".env.example") { return $true }
    foreach ($pattern in $ExcludedFilePatterns) {
        if ($leaf -like $pattern) { return $true }
    }
    return $false
}

function Copy-CleanTree {
    param(
        [Parameter(Mandatory = $true)][string]$SourceDir,
        [Parameter(Mandatory = $true)][string]$DestDir
    )
    if (-not (Test-Path -LiteralPath $SourceDir)) {
        throw "Required source directory missing: $SourceDir"
    }
    New-Item -ItemType Directory -Force -Path $DestDir | Out-Null
    $baseLen = $SourceDir.TrimEnd('\', '/').Length + 1

    Get-ChildItem -LiteralPath $SourceDir -Recurse -Force | ForEach-Object {
        $rel = $_.FullName.Substring($baseLen)
        if (Test-IsExcludedPath -RelativePath $rel -IsDirectory $_.PSIsContainer) {
            return
        }
        $target = Join-Path $DestDir $rel
        if ($_.PSIsContainer) {
            New-Item -ItemType Directory -Force -Path $target | Out-Null
        } else {
            $parent = Split-Path -Parent $target
            if (-not (Test-Path -LiteralPath $parent)) {
                New-Item -ItemType Directory -Force -Path $parent | Out-Null
            }
            Copy-Item -LiteralPath $_.FullName -Destination $target -Force
        }
    }
}

try {
    New-Item -ItemType Directory -Force -Path $RuntimePyDir, $AppDir | Out-Null

    # 1. Download official Python embeddable zip
    $EmbedUrl = "https://www.python.org/ftp/python/$PythonVersion/python-$PythonVersion-embed-amd64.zip"
    Write-Host "==> Downloading $EmbedUrl" -ForegroundColor Cyan
    Invoke-WebRequest -Uri $EmbedUrl -OutFile $EmbedZip -UseBasicParsing

    $EmbedSha256 = (Get-FileHash -LiteralPath $EmbedZip -Algorithm SHA256).Hash.ToLowerInvariant()
    Write-Host "    Embed zip SHA-256: $EmbedSha256"
    if ($ExpectedSha256) {
        $ExpectedNorm = $ExpectedSha256.Trim().ToLowerInvariant()
        if ($EmbedSha256 -ne $ExpectedNorm) {
            throw "SHA-256 mismatch for $EmbedZip. Expected: $ExpectedNorm, Actual: $EmbedSha256"
        }
        Write-Host "    SHA-256 verified against -ExpectedSha256." -ForegroundColor Green
    }

    Expand-Archive -LiteralPath $EmbedZip -DestinationPath $RuntimePyDir -Force
    $EmbedPy = Join-Path $RuntimePyDir "python.exe"
    if (-not (Test-Path -LiteralPath $EmbedPy)) {
        throw "Embedded python.exe missing after extraction at $EmbedPy"
    }

    # 2. Configure pythonXY._pth (UTF-8 without BOM) so site-packages & ..\..\app resolve
    $PthPath = Join-Path $RuntimePyDir "python$PyShortVer._pth"
    if (-not (Test-Path -LiteralPath $PthPath)) {
        throw "Expected ._pth file not found at $PthPath"
    }
    $PthLines = @(
        "python$PyShortVer.zip",
        ".",
        "Lib\site-packages",
        "..\..\app",
        "import site"
    )
    [System.IO.File]::WriteAllLines($PthPath, $PthLines, [System.Text.UTF8Encoding]::new($false))
    Write-Host "==> Configured $PthPath (import site + ..\\..\\app)" -ForegroundColor Cyan

    # 3. Bootstrap pip and install core wheels (+ optional Office extras)
    $GetPipUrl = "https://bootstrap.pypa.io/get-pip.py"
    Write-Host "==> Bootstrapping pip from $GetPipUrl" -ForegroundColor Cyan
    Invoke-WebRequest -Uri $GetPipUrl -OutFile $GetPipPy -UseBasicParsing
    & $EmbedPy $GetPipPy --no-cache-dir --no-warn-script-location
    if ($LASTEXITCODE -ne 0) {
        throw "get-pip.py failed with exit code $LASTEXITCODE"
    }
    Remove-Item -LiteralPath $GetPipPy -Force -ErrorAction SilentlyContinue

    $RequirementsPath = Join-Path $RepoRoot "requirements.txt"
    Write-Host "==> Installing core wheels from requirements.txt" -ForegroundColor Cyan
    & $EmbedPy -m pip install --no-cache-dir --no-warn-script-location -r $RequirementsPath
    if ($LASTEXITCODE -ne 0) {
        throw "pip install -r requirements.txt failed with exit code $LASTEXITCODE"
    }

    if ($WithOffice) {
        Write-Host "==> Installing optional Office extras (-WithOffice)" -ForegroundColor Cyan
        & $EmbedPy -m pip install --no-cache-dir --no-warn-script-location "python-docx>=1.1.0" "python-pptx>=1.0.2" "openpyxl>=3.1.0" "pypdf>=5.0.0"
        if ($LASTEXITCODE -ne 0) {
            throw "pip install office extras failed with exit code $LASTEXITCODE"
        }
    }

    # 4. Ensure pywin32_system32 DLLs and pywin32.pth work in non-admin embeddable runtime
    $SitePackages = Join-Path $RuntimePyDir "Lib\site-packages"
    $PyWin32Sys32 = Join-Path $SitePackages "pywin32_system32"
    if (-not (Test-Path -LiteralPath $PyWin32Sys32)) {
        throw "pywin32_system32 directory missing at $PyWin32Sys32"
    }
    $Dlls = Get-ChildItem -LiteralPath $PyWin32Sys32 -Filter "*.dll" -File
    if (-not $Dlls) {
        throw "No DLLs found in $PyWin32Sys32"
    }
    foreach ($dll in $Dlls) {
        Copy-Item -LiteralPath $dll.FullName -Destination (Join-Path $RuntimePyDir $dll.Name) -Force
    }
    $PyWin32Pth = Join-Path $SitePackages "pywin32.pth"
    if (-not (Test-Path -LiteralPath $PyWin32Pth)) {
        $PyWin32PthLines = @(
            "win32",
            "win32\lib",
            "pythonwin",
            "import pywin32_bootstrap"
        )
        [System.IO.File]::WriteAllLines($PyWin32Pth, $PyWin32PthLines, [System.Text.UTF8Encoding]::new($false))
    }
    Write-Host "==> Verifying pywin32 imports inside embedded runtime" -ForegroundColor Cyan
    & $EmbedPy -c "import win32gui, win32api, pywintypes, pythoncom; print('pywin32_ok')"
    if ($LASTEXITCODE -ne 0) {
        throw "pywin32 import verification failed with exit code $LASTEXITCODE"
    }

    # 5. Copy clean app/ payload + top-level launchers/docs
    Write-Host "==> Copying clean application payload to app/" -ForegroundColor Cyan
    foreach ($dirName in @("local_agent", "aero_core", "catalog", "bin")) {
        Copy-CleanTree -SourceDir (Join-Path $RepoRoot $dirName) -DestDir (Join-Path $AppDir $dirName)
    }

    # Copy root *.example.* templates (including .env.example)
    Get-ChildItem -LiteralPath $RepoRoot -File -Force | Where-Object {
        $_.Name -match '\.example(\.|$)'
    } | ForEach-Object {
        Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $AppDir $_.Name) -Force
    }

    foreach ($rootFile in @("LICENSE", "NOTICE", "README.md", "Aero.cmd", "Aero.example.cmd")) {
        $src = Join-Path $RepoRoot $rootFile
        if (-not (Test-Path -LiteralPath $src)) {
            throw "Required root file missing: $src"
        }
        Copy-Item -LiteralPath $src -Destination (Join-Path $AppDir $rootFile) -Force
        Copy-Item -LiteralPath $src -Destination (Join-Path $StageRoot $rootFile) -Force
    }

    # Mirror bin/ at bundle root so `<extract>\bin\aero.cmd` works directly
    Copy-CleanTree -SourceDir (Join-Path $RepoRoot "bin") -DestDir (Join-Path $StageRoot "bin")

    # 6. Safety audit: ensure zero backups, caches, runtime artifacts, or secrets leaked
    Write-Host "==> Auditing staged payload for excluded files" -ForegroundColor Cyan
    $AppBaseLen = $AppDir.TrimEnd('\', '/').Length + 1
    $Leaks = @()
    Get-ChildItem -LiteralPath $AppDir -Recurse -Force | ForEach-Object {
        $rel = $_.FullName.Substring($AppBaseLen)
        if (Test-IsExcludedPath -RelativePath $rel -IsDirectory $_.PSIsContainer) {
            $Leaks += "app\$rel"
        }
    }
    if ($Leaks.Count -gt 0) {
        throw "Excluded/sensitive files detected in staged payload:`n  - " + ($Leaks -join "`n  - ")
    }

    # 7. Pack flat-root zip archive & write SHA256SUMS.txt
    if (Test-Path -LiteralPath $ZipPath) {
        Remove-Item -LiteralPath $ZipPath -Force
    }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    Write-Host "==> Creating $ZipPath" -ForegroundColor Cyan
    [System.IO.Compression.ZipFile]::CreateFromDirectory(
        $StageRoot,
        $ZipPath,
        [System.IO.Compression.CompressionLevel]::Optimal,
        $false
    )

    $ZipSha256 = (Get-FileHash -LiteralPath $ZipPath -Algorithm SHA256).Hash.ToLowerInvariant()
    $ZipSizeMb = [math]::Round((Get-Item -LiteralPath $ZipPath).Length / 1MB, 2)
    $SumsLine = "$ZipSha256  $ZipFileName"
    [System.IO.File]::WriteAllText($SumsPath, "$SumsLine`n", [System.Text.UTF8Encoding]::new($false))

    Write-Host ""
    Write-Host "=== Portable Build Summary ===" -ForegroundColor Green
    Write-Host "  Version         : $AppVersion"
    Write-Host "  Python runtime  : $PythonVersion (embed-amd64)"
    Write-Host "  Embed SHA-256   : $EmbedSha256"
    Write-Host "  Office extras   : $([bool]$WithOffice)"
    Write-Host "  Output zip      : $ZipPath ($ZipSizeMb MB)"
    Write-Host "  Zip SHA-256     : $ZipSha256"
    Write-Host "  Checksums file  : $SumsPath"
} finally {
    if (Test-Path -LiteralPath $TempWork) {
        Remove-Item -LiteralPath $TempWork -Recurse -Force -ErrorAction SilentlyContinue
    }
}
