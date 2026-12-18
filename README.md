# Aero

Local-first **Windows voice, terminal CLI, and MCP desktop automation agent** built for low-VRAM PCs (`16 GB` RAM / `4 GB` GPU or CPU-only). Works in **English, Hinglish, and Hindi** with deterministic Win32/UIA routing, WinRT OCR, persistent SQLite memory, closed-loop multi-step `goal_task`, multi-brain AI (`Groq` / `Gemini` / `OpenRouter` / local `Ollama`), and lazy spawn-on-use MCP support.

---

## Easy 1-Line Install (Windows 10/11, Zero Admin)

```powershell
irm https://raw.githubusercontent.com/Himanshugupta2024/aero/main/install.ps1 | iex
```

With optional Desktop shortcut, Windows Startup Standby, and local Ollama model:

```powershell
& ([scriptblock]::Create((irm https://raw.githubusercontent.com/Himanshugupta2024/aero/main/install.ps1))) -WithDesktopShortcut -WithStartup -PullOllama
```

Or install from a local clone:

```powershell
git clone https://github.com/Himanshugupta2024/aero.git
cd aero
powershell -ExecutionPolicy Bypass -File .\install.ps1
```

**Prerequisites:**
- **Git for Windows** (`git` on PATH) — used to download Aero (MIT-licensed core runtime is bundled in `aero_core/`)
- **Python 3.11+** or **[`uv`](https://docs.astral.sh/uv/)** (recommended — faster install)
- *(Optional)* **Ollama** (`ollama pull qwen3.5:2b`) for 100% offline AI fallback
- *(Optional)* **Node.js (`npx`)** / **`uvx`** for external MCP servers
- *(Optional)* **whisper.cpp** (`whisper-server.exe` + `ggml-small-q5_1.bin` or `ggml-base.bin`) for 100% offline voice STT

What `install.ps1` does (and never overwrites):
- Installs `local_agent\`, `aero_core\`, + `Aero.cmd` into `%USERPROFILE%\.aero\` *(keeps any existing `.env`, `brain.json`, `contacts.json`, `memory.sqlite`, `mic.json`, `mcp.json` untouched)*
- Creates `%USERPROFILE%\.aero\voice-venv\` and installs pinned dependencies from `requirements.txt`
- Installs the global **`aero`** CLI shim at `%USERPROFILE%\.local\bin\aero.cmd` (UTF-8 ready for Hindi/Devanagari) and adds it to your **User PATH** (no admin required)
- Runs `aero doctor` at the end

---

## What's New in v0.4.0
- **Safe Self-Learning Engine (`aero learn`):** Additive SQLite tables (`learned_aliases`, `learning_patterns`, `learning_failures`, `learning_preferences`, `learning_feedback`, `learning_events`) reusing `memory.sqlite`. Approval-gated corrections, 3+ repeat habit macro suggestions, verification-gated failure recoveries, preferences/feedback, rollback (`undo`), prompt-injection/secret blocking, and MCP `-32001` refusal.
- **Chrome CDP DOM Automation inside `goal_task`:** When loopback debug Chrome (`127.0.0.1:9222`) is active, `goal_task` observes fenced `[UNTRUSTED CDP DOM]` elements and uses `cdp_click` / `cdp_fill` / `cdp_navigate` (pauses safely on irreversible buttons and password fields; falls back to UIA/OCR otherwise).
- **Smart Media-Tab Conflict Prompt:** If music/video (`YouTube`, `NetMirror`, `Netflix`, `Hotstar`, `Spotify`, etc.) is already open in Chrome, Aero asks in Hindi/Hinglish/English whether to play/resume that tab or open a new tab.
- **Smart Email Drafter (`aero email`):** Subject + AI/fallback body drafting with `mailto:` (length-capped) or `--gmail` compose URLs, secret/OTP blocking, and manual send only.
- **Job Search & Shortlist Assistant (`aero jobs`):** Builds LinkedIn, Naukri, and Indeed India search URLs, optionally reads visible CDP job links, saves non-overwriting Markdown shortlist reports to `Documents\Aero`, and keeps application submission strictly manual.
- **Context & Voice Bug Fixes:** Fixed `fence_untrusted_text()` tuple-unpack crash in `_build_llm_context()` (OCR context now reaches the LLM) and allowed short numeric replies (`"5"`) during `pending_clarify` timer prompts instead of dropping them as silence noise.

## What's New in v0.3.0
- **Built-in Live News Reader (`Google News RSS India`):** `"today's news"`, `"aaj ki news batao"`, `"आज की न्यूज़ बताओ"` — real live Hindi/English headlines with zero confirmation prompts and no fabricated LLM answers (`ddg-search` bot-detection errors handled cleanly).
- **Global Push-to-Talk & Opt-In Double-Space:** `Ctrl+Alt+Space` wakes Standby immediately and cancels TTS (`--no-ptt` to disable). Optional `--double-space` / `voice.json` (`"double_space": true`) watches Space double-taps without blocking normal typing.
- **Numbered UI Overlay Badges:** Say `"numbers dikhao"` / `"show numbers"` to label up to `48` clickable UIA controls on the active window (`20s` auto-hide), then `"click 3"` / `"3 pe click karo"` (refuses stale clicks if the window changed).
- **Smart Window & Tab Reuse:** Reuses and un-minimizes open single-instance apps (`Notepad`, `Calculator`, `Settings`, `WhatsApp`, etc.) and matching `YouTube`/`Google` Chrome tabs — skips reuse when an explicit Chrome profile is requested.
- **Terminal Mic Switcher:** `aero mic select` interactive numbered menu, `aero mic list` (keeps distinct Bluetooth headsets separate), name-based persistence in `mic.json`, and Standby hot-switch warning.
- **Safe File Organizer (`aero files`):** `sort downloads`, `create folder <name> in downloads`, `rename`, `move`, `copy`, Recycle Bin `trash`, and `undo` journal (refused over MCP `-32001`).
- **Office & PDF Pack (`aero office`):** Create 16:9 `.pptx`, `.docx`, `.xlsx`, read/merge PDFs into `Documents\Aero` (never overwrites; writes refused over MCP `-32001`), plus CSV/summary helpers.
- **Hinglish & Indic Phrases:** Devanagari-to-Hinglish romanizer (`local_agent/hinglish.py`), 14+ natural Hinglish shortcut aliases (`neeche karo`, `agla tab`, `left click karo`, `desktop dikhao`, `win d dabao`), and `catalog/jiwa_data.json` adapted from MIT-licensed [AryaBandhu/jiwa](https://github.com/AryaBandhu/jiwa).

---

## Quick Start (`aero` CLI)

Open a new PowerShell or CMD terminal and run:

```powershell
aero                                        # Interactive slash-command REPL
aero doctor                                 # Check Whisper, Ollama, keys, mic, Startup
aero status --json                          # Clean JSON snapshot on stdout
aero brain key groq                         # Save free Groq key securely (hidden prompt -> .env)
aero brain use auto                         # Auto fallback: Groq/Gemini/OpenRouter -> Ollama
aero run --dry-run "open notepad"           # Preview plan safely (no clicks)
aero run "open chrome in himanshu profile"  # Real execution with UIA/OCR + Skydive overlay
aero goal "open youtube and play first video"
aero ask "explain python decorators in 2 lines"
aero voice                                  # Foreground voice mode
aero standby                                # Always-on wake word ("Aero, Himanshu here")
aero mic list                               # List & switch mics (e.g. earbuds / laptop mic)
```

### Pipeable Flags (work before or after subcommand)
- `--dry-run` — plan only, zero execution
- `--yes` — auto-confirm `confirm=True` intents *(WhatsApp send always stays manual confirmation)*
- `--json` — pure JSON envelope on `stdout` (progress/prompts go to `stderr`)
- `--no-overlay`, `--no-speak`, `--no-llm`, `--brain <mode>`, `--model <name>`, `--stdin`

### Interactive REPL Slash Commands
`/help`, `/voice`, `/standby`, `/mic`, `/brain`, `/mcp`, `/memory`, `/contacts`, `/goal`, `/dry`, `/history`, `/clear`, `/exit`

---

## MCP Support (Client + Server)

### 1. Aero as an MCP Client (Lazy Spawn-on-Use — 0 Idle RAM)
Servers live in `%USERPROFILE%\.aero\mcp.json` (see `mcp.example.json`). Aero spawns a server only for the call and closes it via Windows Job Object teardown.

```powershell
aero mcp list
aero mcp add sequential-thinking -- npx -y @modelcontextprotocol/server-sequential-thinking
aero mcp add my-files --root C:\Users\YOU\Downloads -- npx -y @modelcontextprotocol/server-filesystem C:\Users\YOU\Downloads
aero mcp test sequential-thinking
aero mcp tools
aero mcp call sequential-thinking sequentialthinking '{"thought":"plan","nextThoughtNeeded":false,"thoughtNumber":1,"totalThoughts":1}'
```

Security built in: explicit `allowed_roots` for filesystem servers (blocks `~/.aero`, `~/.ssh`, `~/.aws`, `~/.gnupg`, `~/.gemini/config`, `AppData`, `C:\`, `~`, `.env`/`.pem`/`.key`), `confirm=True` gate on mutating/unannotated tools (overrides spoofed `readOnlyHint=True`), and secret scrubbing on args/outputs/logs.

### 2. Aero as an MCP Server (`aero-local` — 14 Hardened Tools)
Print the config snippet for Antigravity, Claude Code, or Cursor:

```powershell
aero mcp config --client aero-local
```

Tools: `desktop_observe`, `desktop_screen_read`, `desktop_info`, `desktop_find_file`, `desktop_app`, `desktop_click`, `desktop_fill`, `desktop_hotkey` *(tight safe allowlist)*, `desktop_scroll`, `desktop_memory`, `desktop_mic`, `desktop_brain_status`, `desktop_schedule` *(read-only `list`)*, and `desktop_run` *(safe allowlist, irreversible/mutating actions refused with `-32001`)*.

---

## Features Overview
- **Voice & Wake Standby (EN / Hinglish / Hindi):** Local `whisper.cpp` or Groq `whisper-large-v3-turbo`, configurable mic picker (`aero mic use earbud`), wake phrase, anti-echo gating during TTS replies, and single-instance Standby mutex.
- **Persistent Memory & Voice Macros:** `remember my email is ...`, `what is my email`, `when I say office setup, open chrome and vs code`, `forget ...` (blocks passwords, OTPs, and API keys automatically).
- **Closed-Loop `goal_task` (`max 12 turns`):** Observe (UIA + WinRT OCR + visual diff) -> Plan -> Safety Check -> Act -> Verify with Esc x2 killswitch.
- **Productivity:** Chrome profile routing, WhatsApp draft + voice confirm (`contacts.json`), Screen Q&A & error explainer, Clipboard AI, file finder, exact brightness/volume `%`, window snap, timers & daily Task Scheduler jobs, and capture-excluded floating HUD (`WDA_EXCLUDEFROMCAPTURE`).

---


## All-in-One AI OS (Phase 9: A + B + C)
- **Playbooks & Approval Inbox (Pillar C):**
  - `aero playbook [seed|list|show <name>|run <name> --var k=v --dry-run]` — declarative JSON workflows (`~/.aero/playbooks/`); `coding_mode`, `focus_mode`, and `study_digest` included.
  - `aero inbox [list [--all]|approve <id>|deny <id>]` — atomic single-consume SQLite confirmation queue (`approvals` table with TTL expiry and secret blocking).
- **Morning Briefing & System Tray (Pillar A):**
  - `aero briefing [--lang en|hinglish|hi] [--no-save] [--speak] [--json]` — read-only summary (time, timers, approvals, recent Downloads, optional HTTPS `.ics` feed and free `open-meteo.com` weather via `~/.aero/briefing.json`).
  - `aero tray` — zero-bloat pure Win32 `ctypes` System Tray icon (re-registers on Explorer restart; quick access to status, briefing, inbox badge, Standby, and playbooks).
- **Dedicated-Profile Chrome CDP & Dev Copilot (Pillar B):**
  - `aero web [status|launch|read|elements|click <id>|fill <id> <text>|open <url>]` — loopback `127.0.0.1:9222` using a separate `~/.aero/chrome-debug-profile` (password & irreversible labels blocked; automatic UIA/OCR fallback when closed).
  - `aero dev [status [path]|explain [text|--stdin] --repo <path>]` — read-only git status and secret-scrubbed error explainer.
---

## Run Offline Tests

```powershell
cd $env:USERPROFILE\.aero
.\voice-venv\Scripts\python.exe -m unittest -v local_agent.test_router local_agent.test_cli local_agent.test_mcp local_agent.test_file_ops local_agent.test_playbooks local_agent.test_personal_os local_agent.test_dev_copilot
```

---

## Safety & Privacy
- Secrets stay in `%USERPROFILE%\.aero\.env` (gitignored) and are scrubbed across logs, memory, and MCP outputs.
- Press **Esc twice** anytime to stop live actions.
- Destructive actions (`shutdown`, `restart`, `clear memory`, `schedule daily`, mutating MCP calls) require confirmation; WhatsApp messages never auto-send.
