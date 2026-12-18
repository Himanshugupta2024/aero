# Aero

Offline, low-VRAM Windows voice, screen, and desktop automation agent built for local hardware (CPU Whisper STT + deterministic Win32/UIA routing + WinRT OCR + Ollama `qwen3.5:2b` fallback + offline SAPI voice replies).

## Features
- **Voice Control (English, Hinglish & Hindi):** Local `whisper.cpp` (`ggml-base.bin` / `ggml-small`) with VAD sensitivity tuning, anti-echo gating during TTS replies, and wake-word normalization (`"hey aero"`).
- **Zero-VRAM Desktop Execution:**
  - App/URL/folder launching (`Start Menu`, `App Paths`, Windows `shell:AppsFolder` Store apps), media playback, window focus/close, hotkeys, and system info (time, date, battery).
  - Exact percentage brightness (`WmiSetBrightness`) and volume controls (`"brightness 50%"`, `"awaz 60 kar do"`).
  - Live **Windows UIA** (`Invoke`, `ValuePattern.SetValue`) and **WinRT OCR** target clicking/filling (`"click Submit"`, `"सबमिट पर क्लिक करो"`).
  - Optional local **`Ollama qwen3.5:2b`** text classification fallback when deterministic rules do not match.
- **Win32 Capture-Excluded Overlay HUD (`WDA_EXCLUDEFROMCAPTURE`):** Click-through, DPI-aware floating status pill and orbital pointer beacon hidden from screenshots/OCR.
- **Offline Voice Replies (`SAPI.SpVoice`):** Dedicated COM STA speech worker with `Esc` x2 instant cancellation and mic echo gating.
- **WhatsApp & Email Drafts:** Direct `whatsapp://send` drafts from local `contacts.json` or WhatsApp Desktop search+draft fallback (never auto-sends without confirmation).
- **Timers, Scheduler & Stdio MCP Server:** In-process countdown timers, `schtasks.exe` daily jobs (`Aero_*`), and FastMCP stdio server (`local_agent.mcp_server`) with `desktop_observe`, `desktop_click`, `desktop_fill`, `desktop_run`, `desktop_info`, and `desktop_schedule`.

## Quick Start
1. Ensure Python 3.12+ (with `requirements.txt` and the `freefall` core package installed inside `%USERPROFILE%\.freefall\voice-venv`), local `whisper-server.exe`, and `ollama` (`qwen3.5:2b`) are present.
2. Launch `Aero.cmd` (or Start Menu -> `Aero`) for the `Aero>` interactive prompt (`voice`, `mic`, `contacts`, `dry <task>`, or direct commands).
3. Run tests offline:
   ```powershell
   set AERO_SKIP_STARTAPPS=1
   set AERO_NO_WARMUP=1
   python -m unittest -v local_agent.test_router
   ```

## MCP Configuration
Print the stdio snippet for MCP clients via `python -c "import json; from local_agent.mcp_server import mcp_config_snippet; print(json.dumps(mcp_config_snippet(), indent=2))"`.
