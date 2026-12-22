# Aero 3.0 — LinkedIn Animated Showcase Pack

Self-contained, editable **1280×720 (16:9), 24.0 s, 16.67 FPS (400 frames)** launch animation for **Aero 3.0 — Your Local-First Windows AI Agent** (`https://github.com/Himanshugupta2024/aero`).

## Deliverables

- `aero-3-linkedin.gif` — Optimized, flicker-free looping LinkedIn showcase GIF (shared OCTREE palette, zero dither shimmer)
- `aero-3-cover.png` — Static `1280×720` cover frame (`t = 1.8 s`, Scene 1 logo reveal)
- `index.html` — Editable HTML/CSS/SVG/JS master composition (open in any browser for live preview, or customize copy/timing/colors directly)
- `render.py` — Deterministic headless-Chrome CDP frame renderer + GIF/cover exporter (zero extra installs beyond repo `.venv` + Chrome)
- `encode_mp4.ps1` — One-command H.264 MP4 master generator (requires `ffmpeg` on `PATH`; not installed in the build environment)
- `media/` — Official Glacial Aurora logo (`aero-logo.svg`, `aero_orb.png`, `aero_cursor.png`) + sanitized UI captures rendered directly from Aero's Python modules (`terminal_ui.py`, `overlay.py`, `mission_dashboard.py`) + `wgc_telemetry.json`

## Storyboard (Scene-by-Scene Description)

1. **0.0–3.0 s — Meet Aero 3.0:** Official Glacial Aurora prism logo reveal with orbital rings and product tagline *"Your Local-First Windows AI Agent"*.
2. **3.0–6.0 s — Voice Intelligence:** *"English · Hindi · Hinglish"* showcasing Aero's real `terminal_ui.py` Command Center, live waveform meter concept, and authentic `overlay.py` listening pill.
3. **6.0–10.0 s — Desktop Automation:** *"Observe · Understand · Act"* showing the authentic `overlay.py` prism pointer gliding across a sanitized demo workspace with numbered target markers, click ripple, and verified postcondition state.
4. **10.0–14.0 s — Native Windows Screen Capture:** *"Continuous Changed-Frame Filtering"* illustrating Aero's 8×5 tile `ChangeGate` decisions (`initial_frame`, `noise_suppressed`, `visual_change`), live AWGC v2 probe output from `AeroCaptureBridge.exe`, and the user-reported `60.47%` frame suppression metric over `30.7 s` explicitly labeled **`Constrained-mode synthetic test`**.
5. **14.0–18.0 s — Autonomous Mission Engine:** *"Plan · Execute · Verify"* showing Aero's real loopback `mission_dashboard.py` interface with sanitized DAG execution traces, checkpoints, and an approval-gated mission row.
6. **18.0–21.0 s — Privacy First:** *"Human Approval · KillSwitch · Protected Actions"* featuring Aero's authentic `overlay.py` confirmation gate (`Confirm` / `Deny`, no auto-send), `Screen → Local only` egress indicator, and `Esc x2` paused KillSwitch pill.
7. **21.0–24.0 s — Closing CTA:** *"Built with Python · C# · .NET 8 · MCP"* → *"Explore the Project"* → `github.com/Himanshugupta2024/aero`, smoothly cross-fading back to Scene 1 for a seamless loop.

## Authenticity & Privacy Notes

- Uses Aero's **existing official logo** (`assets/aero-logo.svg`) — no invented logo.
- All UI screenshots use **sanitized mock data** (`D:/aero`, `m-04a9f2`, `IN[1] Headset Mic`). Zero API keys, emails, phone numbers, personal paths, browser profiles, or private desktop content.
- Scene 3 workspace is explicitly labeled **`Illustrative UI flow`**.
- Scene 4 `60.47%` / `30.7 s` statistic is cited from the Phase 8.3 report provided for this launch pack and labeled **`Constrained-mode synthetic test`**; normal-mode `10–15 FPS` performance is **not** claimed as verified.
- Cloud screen streaming is **not** shown as available (`CLOUD STREAM: OFF`, `Screen → Local only`).

## Re-rendering & MP4 Master

```powershell
# Re-render GIF + cover PNG after editing index.html
d:\aero-public\.venv\Scripts\python.exe .\assets\aero-3-linkedin\render.py

# Encode H.264 MP4 master (requires ffmpeg on PATH)
.\assets\aero-3-linkedin\encode_mp4.ps1
```
