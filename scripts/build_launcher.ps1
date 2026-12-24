param(
    [switch]$SelfContained
)
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Project = Join-Path $RepoRoot "native\AeroLauncher\AeroLauncher.csproj"
$OutDir = Join-Path $RepoRoot "native\AeroLauncher\publish"

$scFlag = if ($SelfContained) { "true" } else { "false" }
dotnet publish $Project -c Release -r win-x64 --self-contained $scFlag -p:PublishSingleFile=true -o $OutDir --nologo
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

Copy-Item -Force (Join-Path $OutDir "Aero.exe") (Join-Path $RepoRoot "Aero.exe")
$sizeKB = [Math]::Round((Get-Item (Join-Path $RepoRoot "Aero.exe")).Length / 1KB, 1)
Write-Host "[AeroLauncher] Built $(Join-Path $RepoRoot 'Aero.exe') ($sizeKB KB, SelfContained=$scFlag)"
