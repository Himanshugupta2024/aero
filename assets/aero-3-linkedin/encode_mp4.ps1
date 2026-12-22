# Generates the 1280x720 H.264 MP4 master from index.html using render.py + ffmpeg.
# Requires ffmpeg on PATH (e.g. `winget install Gyan.FFmpeg`).

$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$repo = Resolve-Path (Join-Path $here "..\..")
$py   = Join-Path $repo ".venv\Scripts\python.exe"
$frames = Join-Path $here "_frames_mp4"

if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    Write-Error "ffmpeg not found on PATH. Install it (e.g., winget install Gyan.FFmpeg) and re-run this script."
    exit 1
}

& $py (Join-Path $here "render.py") --save-frames $frames
ffmpeg -y -framerate 16.6667 -i (Join-Path $frames "frame_%04d.png") `
  -c:v libx264 -pix_fmt yuv420p -crf 18 -preset slow -movflags +faststart `
  (Join-Path $here "aero-3-master.mp4")

Remove-Item -Recurse -Force $frames
Write-Host "Created aero-3-master.mp4"
