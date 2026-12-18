# Aero

Hybrid Windows voice, screen, and desktop automation agent built for low-VRAM local hardware (CPU Whisper STT + deterministic Win32/UIA routing + WinRT OCR + Multi-Brain AI with Gemini / OpenRouter / Local Ollama `qwen3.5:2b` auto-fallback + offline SAPI voice replies).

## Features
- **Voice Control & Wake Standby (English, Hinglish & Hindi):** Local `whisper.cpp` (`ggml-base.bin` / `ggml-small`) with VAD sensitivity tuning, wake word (`"Aero, Himanshu here"`), anti-echo gating during TTS replies, and background standby mutex.
- **Multi-Brain AI Router (`Auto`, `Gemini`, `OpenRouter`, `Ollama`):**
  - Connects to Google Gemini, OpenRouter (`openrouter/free` or custom models), or local Ollama (`qwen3.5:2b`), with automatic `429`/network fallback to local Ollama in `Auto` mode.
  - Runtime commands (`"which ai"`, `"use gemini"`, `"use openrouter"`, `"use ollama"`, `"use auto"`, `"set key openrouter <KEY>"`) store keys securely in `~/.freefall/.env` with secret scrubbing across logs and UI.
  - Context-aware routing feeds foreground window title, safe non-password UIA controls, and 3-turn short memory into AI intent classification.
- **Zero-VRAM Desktop Execution & Everyday Productivity:**
  - App/URL/folder launching (`Start Menu`, `App Paths`, `shell:AppsFolder`), media playback, window snap (`"snap left"`, `"snap right"`), new folder, hotkeys, and system info (time, date, battery).
  - Exact percentage brightness (`WmiSetBrightness`) and volume controls (`"brightness 50%"`, `"awaz 60 kar do"`).
  - **Screen Q&A & Error Explainer:** Instant WinRT OCR + multimodal AI summaries (`"read screen"`, `"explain this error"`, `"summarize page"`, `"ask screen ..."`).
  - **Clipboard AI:** Summarize, fix grammar, translate (Hindi/English), or draft replies from clipboard text (`"... and paste"`).
  - **Smart File & Download Opener:** Opens recent downloads, screenshots, or matching PDFs (`"open latest download"`, `"open latest screenshot"`, `"open my latest resume pdf"`).
  - **Safe AST Quick Math:** Instant offline arithmetic and percentage calculations (`"18% of 2450"`, `"2450 ka 18 percent kitna hai"`).
  - Live **Windows UIA** (`Invoke`, `ValuePattern.SetValue`) and **WinRT OCR** target clicking/filling (`"click Submit"`).
- **Liquid Glass Capture-Excluded Overlay HUD (`WDA_EXCLUDEFROMCAPTURE`):** Click-through, DPI-aware floating status pill and pointer beacon hidden from screenshots/OCR.
- **Offline Voice Replies (`SAPI.SpVoice`), WhatsApp Drafts, Scheduler & MCP Server:** Dedicated COM STA speech worker (`Esc` x2 cancel), `contacts.json` WhatsApp drafts, daily `schtasks` reminders, and `aero-local` FastMCP stdio server.

## Quick Start
1. Ensure Python 3.12+ (with `requirements.txt` and `freefall` core installed in `%USERPROFILE%\.freefall\voice-venv`), local `whisper-server.exe`, and `ollama` (`qwen3.5:2b`) are present.
2. Launch `Aero.cmd` (or Start Menu -> `Aero`) for background Standby (`--standby`) or `Aero.cmd --repl` for interactive `Aero>` (`voice`, `standby`, `mic`, `contacts`, `ai`, `dry <task>`).
3. Configure cloud keys anytime without restarting:
   - `set key gemini <YOUR_GEMINI_KEY>` or `set key openrouter <YOUR_OPENROUTER_KEY>`
   - Switch brains via `use auto`, `use gemini`, `use openrouter`, or `use ollama`.
4. Run offline tests:
   ```powershell
   python -m unittest -v local_agent.test_router
   ```

## MCP Configuration
Print the stdio snippet for MCP clients via `python -c "import json; from local_agent.mcp_server import mcp_config_snippet; print(json.dumps(mcp_config_snippet(), indent=2))"`.
