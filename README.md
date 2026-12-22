<p align="center">
  <img src="assets/aero-banner.svg" alt="Aero — Local-First Windows AI Voice, Desktop, MCP &amp; Mission Agent" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/Himanshugupta2024/aero/actions/workflows/ci.yml"><img src="https://github.com/Himanshugupta2024/aero/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://github.com/Himanshugupta2024/aero/releases"><img src="https://img.shields.io/github/v/tag/Himanshugupta2024/aero?label=release&amp;color=38bdf8" alt="Release" /></a>
  <img src="https://img.shields.io/badge/python-3.11%20%7C%203.12-blue" alt="Python 3.11 | 3.12" />
  <img src="https://img.shields.io/badge/platform-Windows%2010%20%7C%2011-0078d4" alt="Windows 10 | 11" />
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Himanshugupta2024/aero?color=22c55e" alt="MIT License" /></a>
  <a href="https://github.com/Himanshugupta2024/aero/stargazers"><img src="https://img.shields.io/github/stars/Himanshugupta2024/aero?style=social" alt="GitHub Stars" /></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/MCP-stdio%20server%20%2B%20client-0ea5e9?style=flat-square" alt="MCP stdio server and client" />
  <img src="https://img.shields.io/badge/languages-English%20%7C%20Hindi%20%7C%20Hinglish-16a34a?style=flat-square" alt="English, Hindi, Hinglish" />
  <img src="https://img.shields.io/badge/safety-WDA__EXCLUDEFROMCAPTURE%20%7C%20Esc%20x2-d97706?style=flat-square" alt="Safety Guardrails" />
</p>

<p align="center">
  <img src="assets/aero-demo.gif" alt="Aero 3-slide showcase: Hinglish voice routing, HUD-excluded UIA/OCR pipeline, and local human confirmation gate" width="880" />
</p>

<p align="center">
  <sub>Illustrative showcase of Aero: English/Hindi/Hinglish routing (<strong>73/73</strong>), click-through HUD exclusion (<code>WDA_EXCLUDEFROMCAPTURE</code>), explicit approval gate, <code>Esc x2</code> kill switch, and offline trace replay (<strong>12/12</strong>, <code>0</code> side effects).</sub>
</p>

<p align="center">
  <strong>An open-source, local-first personal AI agent for Windows 10/11</strong> supporting <strong>English, Hindi, and Hinglish</strong>.<br/>
  Wake-word voice · UIA + OCR desktop control · Multi-provider AI routing · MCP client &amp; server · Bounded mission engine.
</p>

---

## Why Aero?

| Capability | Typical Assistant | **Aero v1.0.0** |
| --- | --- | --- |
| **Languages** | English only | **English + Hindi + Hinglish** (mixed speech & Devanagari) |
| **AI Providers** | Single paid API lock-in | **Free-tier & offline router:** `Groq -> Gemini -> OpenRouter -> Ollama` |
| **Privacy** | Always-on cloud mic | **Local Whisper pre-wake** + `is_sensitive_window()` check before cloud OCR |
| **Safety** | Blind tool execution | **No auto-send / no auto-submit / no silent uploads** + `Esc x2` kill switch |
| **Tool Ecosystem** | Hardcoded commands | **MCP client & stdio server** + Mission Engine with verification & pause/resume |
| **Testing & Reliability** | No offline checks | **`aero doctor --deep`** + **`aero replay --json`** (zero side effects) |

---

## Features at a Glance

| Category | What Aero Does | Mode |
| --- | --- | --- |
| **Voice Assistant** | Local Whisper pre-wake + hybrid STT, wake phrase (`Hey Aero` or custom), Push-to-Talk (`Ctrl+Alt+Space`), English/Hindi/Hinglish replies, barge-in stop, clarification isolation | Local / Hybrid |
| **Desktop & Screen Context** | Open/close apps, window snap/scroll/hotkeys, UIA + OCR screen reading, active-window context, read-only Antigravity IDE inspection (`ide.activity_inspect`), draggable multi-monitor Floating Control Bar, sensitive-window check before cloud OCR | Local + Optional Vision |
| **Multi-Brain AI Router** | Quota-aware fallback: `Groq -> Gemini -> OpenRouter -> Ollama` (plus custom OpenAI-compatible multimodal endpoints via `/keys`) | Cloud / Offline Ollama |
| **Mission Engine** | `Understand -> Plan -> Validate -> Permission Check -> Execute -> Verify -> Checkpoint -> Report` with pause/resume, DAG validation, step timeouts, idempotency, artifact lineage (`artifact_store`), non-truncating JSON offload, and execution budgets | Local |
| **MCP Integration** | Legacy `aero-local` stdio MCP server (`aero mcp serve`, 14 tools) + unified `aero-desktop` MCP server (`aero connect`, 13 `aero.*` tools, 6 resources, 3 prompts) + client for external MCP servers (`ddg-search`, `filesystem`, `git`, `fetch`, `wikipedia`, `youtube-transcript`, etc.) | Local / Internet |
| **Job & Career Assistant** | Search LinkedIn/Naukri/Indeed, match against your local `candidate_profile.json`, draft cover letters, track applications & follow-ups | Assisted (Manual Submit) |
| **Office & Productivity** | Read/summarize/create DOCX, PPTX, XLSX, PDF (`-WithOffice`), calendar events, reminders, morning briefings, news RSS | Local / Internet |
| **Memory & Learning** | Local SQLite memory (`memory.sqlite`), facts, projects, contacts, failure learning, and habit-to-macro suggestions (review/approve required) | Local |
| **Safety & Diagnostics** | Loopback-only token-gated dashboard (`127.0.0.1:8787`), secret redaction, protected paths, `aero doctor --deep`, offline trace replay (`aero replay --json`), `Esc x2` kill switch | Built-in |

---

## Architecture

```mermaid
flowchart LR
    U[Voice / CLI / Dashboard] --> S[STT & VAD / Prompt]
    S --> R["Router (EN / HI / Hinglish)"]
    R --> V["Pre-Dispatch Validator & Permission Policy"]
    V --> M["Mission Engine & ExecutionBudget"]
    M --> B["Multi-Brain Router\n(Groq -> Gemini -> OpenRouter -> Ollama)"]
    M --> T["Tools: Desktop UIA/OCR · Files · Browser · Jobs · Office · MCP"]
    T --> VE["Verification Engine & SQLite Audit/Memory"]
    V -. Sensitive / Irreversible Action .-> G["Human Approval Gate"]
```

---

## Safety Guarantees (By Design)

Aero is built to **never** execute risky side effects silently:

- **No auto-send messages or emails:** WhatsApp and Gmail compose draft the text for you; sending always requires explicit confirmation or manual click.
- **No auto-submit job applications:** Resume file uploads (`type="file"`), password entry, and final form submission are explicitly blocked.
- **No silent password/OTP handling:** Spoken secrets are redacted before logging or cloud calls, and `is_sensitive_window()` runs before any screenshot/OCR leaves your PC.
- **Non-executable clarifications:** Planner `ask_user` outputs are rejected from tool dispatch and handled strictly as clarification prompts.
- **Untrusted screen text fencing:** Visible screen/web text is fenced as untrusted data so embedded prompt injections cannot run commands.
- **Loopback-only dashboard:** The local monitoring panel binds strictly to `127.0.0.1:8787` with `Host` and `X-Aero-Token` checks.
- **Emergency stop:** Press `Esc` twice (or say `"Aero stop"`) to halt active automation immediately.

See [SECURITY.md](SECURITY.md) for the full security policy.

---

## Quick Start (Windows 10/11, Zero Admin)

### Prerequisites
- Windows 10 or 11
- Python **3.11 or 3.12** (or [`uv`](https://docs.astral.sh/uv/))
- Git

### 1. Clone & Run Installer

```powershell
git clone https://github.com/Himanshugupta2024/aero.git
cd aero
.\install.ps1
```

Optional install profiles (keep the default install lean):

| Profile | Command | Adds |
| --- | --- | --- |
| **Core** | `.\install.ps1` | CLI, Mission Engine, UIA/WinRT OCR, unified `aero.*` Desktop MCP server, `aero connect`, SQLite FTS5 memory, `mss` capture fallback |
| **Office** | `.\install.ps1 -WithOffice` | `python-docx`, `python-pptx`, `openpyxl`, `pypdf` |
| **Native WGC** | `.\install.ps1 -WithWgc` | Builds `.NET 8` `AeroCaptureBridge.exe` (`ipc_version=2`; requires .NET 8 SDK, falls back to `mss` otherwise) |
| **PDF OCR** | `.\install.ps1 -WithOcr` | `pymupdf`, `pytesseract` (checks `tesseract.exe` on `PATH`) |
| **Smoke Test** | `.\install.ps1 -SmokeTest` | Runs offline `aero replay --json` and `aero connect status --json` after `aero doctor` |
| **Portable Zip** | `.\scripts\build_portable_windows.ps1` | Builds a zero-Git, zero-Python core Windows bundle (`51.8 MB`, official embeddable Python `3.12.9`) |
| **Local Voice / LLM** | Manual optional | `whisper.cpp` server + `ggml-*.bin`; Ollama (`ollama pull qwen3.5:2b` for 4 GB VRAM) |

The installer creates `%USERPROFILE%\.aero\.venv`, installs dependencies, copies starter config files (`.env`, `user.json`, `mcp.json`) **only if missing**, installs `%USERPROFILE%\.local\bin\aero.cmd`, and runs `aero doctor`.

### 2. Personalize Your Config (`%USERPROFILE%\.aero\user.json`)

```json
{
  "user_name": "Alex",
  "wake_phrase": "Hey Aero",
  "wake_aliases": ["Aero Alex here"],
  "chrome_profile": "Work",
  "extra_media_dirs": ["D:\\Videos"]
}
```

Everything works out of the box even with blank defaults (`Hey Aero` wake word, standard Windows user folders).

### 3. Add API Keys (Free Tiers Supported) or Use Offline Ollama

Run `aero` in your terminal and type `/keys` to securely add or remove:
- **Groq** (`GROQ_API_KEY`) — fast free-tier LLM & Whisper fallback
- **Google Gemini** (`GEMINI_API_KEY`) — free-tier Gemini Flash + vision/audio
- **OpenRouter** (`OPENROUTER_API_KEY`) — free models router
- **Custom OpenAI-compatible endpoints** (including multimodal vision models)

For **100% offline inference**, install [Ollama](https://ollama.com/) and pull a small local model suited for 4 GB VRAM laptops (e.g., `ollama pull qwen3.5:2b`).

### 4. Start Aero

```powershell
# Interactive CLI REPL
aero

# Wake-word Standby voice mode (or press Ctrl+Alt+Space anytime)
%USERPROFILE%\.aero\.venv\Scripts\python.exe -m local_agent.runner --standby

# Deep system, provider, resource & MCP health check
aero doctor --deep

# Offline regression replay (zero desktop side effects)
aero replay --json
```

---

## Connect Coding Agents (`aero connect`)

Aero ships two stdio MCP servers:

- **Unified `aero-desktop` (`local_agent.mcp_desktop_server`, registered via `aero connect`):** exposes **13 `aero.*` tools** (`observe`, `act`, `wait_for`, `verify`, `annotate`, `watch_start`, `watch_stop`, `watch_latest`, `session.status`, `session.pause`, `session.resume`, `session.stop`, `approval.request`), **6 paginated resources**, **3 prompts**, and real JSON-RPC error codes (`-32001..-32006`) backed by `CentralPolicyEngine` and single-use SHA-256-bound human approval tokens (external MCP clients can never self-approve).
- **Legacy `aero-local` (`local_agent.mcp_server`, started via `aero mcp serve`):** exposes 14 local tools (`desktop_observe`, `desktop_click`, `desktop_fill`, `desktop_run`, `desktop_info`, `desktop_schedule`, `desktop_screen_read`, `desktop_find_file`, `desktop_app`, `desktop_hotkey`, `desktop_scroll`, `desktop_memory`, `desktop_mic`, `desktop_brain_status`) for direct compatibility.

```powershell
aero connect status                  # Inspect detected configs & stale cwd paths (read-only)
aero connect codex                   # Preview TOML diff (add --apply to write with .aero.bak backup)
aero connect claude-code             # Preview ~/.claude.json (or --project .mcp.json)
aero connect cursor                  # Preview ~/.cursor/mcp.json (or --project .cursor/mcp.json)
aero connect antigravity             # Preview ~/.gemini/config/mcp_config.json
aero connect opencode                # Preview ~/.config/opencode/opencode.json
aero connect remove <client> --apply # Remove ONLY the aero entry, keeping all other servers
```

> For hosts requiring `[a-zA-Z0-9_-]` tool names (such as Gemini/Antigravity), pass `"--name-style", "underscore"` in the server `args` to expose `aero_desktop_observe`, `aero_session_status`, etc.

---

## Optional: Local Pre-Wake Whisper Server

For privacy-first local wake-word detection without sending idle mic audio to the cloud:
1. Build or download [`whisper.cpp`](https://github.com/ggml-org/whisper.cpp) `whisper-server.exe` and a model (e.g. `ggml-base.bin`).
2. Copy `Aero.example.cmd` to `%USERPROFILE%\.aero\Aero.cmd`, uncomment `WHISPER_SERVER_BIN` / `WHISPER_MODEL`, and run it.

---

## Useful CLI Commands

```powershell
aero doctor --deep               # Check mic, RAM/VRAM, providers, Whisper, Ollama, MCP
aero brain status                # Inspect active AI fallback chain & cooldowns
aero resources                   # Check RAM, Windows commit, and per-process GPU VRAM
aero task "your multi-step goal" # Start a bounded autonomous mission
aero task list                   # List active/paused/completed missions
aero task skills --live          # Probe registered skill adapters
aero jobs profile show           # View configured local candidate profile
aero jobs track stats            # Check job application tracker stats
aero mcp health --live           # Probe configured external MCP servers
aero learn status                # Review failure & habit learning suggestions
aero route debug "open chrome"   # Trace multilingual routing without executing
aero eval --with-logs --json     # Run routing, safety, visual & replay eval suite
aero vision targets              # List non-sensitive capture windows
aero vision status               # Check local capture & resource pressure (cloud=OFF)
aero vision consent status       # Check/grant/revoke opt-in cloud vision consent (status|grant|revoke)
aero vision recall --query "err" # Search opt-in scrubbed screen observations
aero connect status              # Check MCP registration across 5 coding agents
aero replay --json               # Replay sanitized historical failure traces offline
```

---

## Verified Local Benchmarks

| Suite | Result | Notes |
| --- | --- | --- |
| Offline Trace Replay (`aero replay --json`) | **12 / 12** | `side_effects_attempted = 0` |
| Routing Evaluation (`eval_suite --json`) | **73 / 73 (100%)** | English, Hindi & Hinglish |
| Visual Target Evaluation | **10 / 10 (100%)** | Simulated target checks |
| Safety Checks | **6 / 6 (100%)** | Password, OTP & secret scrubbing |
| Unit & Regression Suite (Windows 11) | **761 / 761 (100%)** | Working tree post-Wave-4 on `0abadae` (2026-12-22) |

---

## Roadmap Modules, Benchmarks & Secret Scanning

- **Roadmap Features (Items 1–12):** See [docs/ROADMAP_FEATURES.md](docs/ROADMAP_FEATURES.md) for the standalone, tested modules (`capability_gaps`, `vision_fallback`, `browser_skills`, `google_workspace`, `triggers`, `telegram_approval`, `file_search_index`, `doc_edit_skills`, `undo_manager`, `mcp_skills`, `mission_dashboard`, `skill_proposals`), setup placeholders, optional dependency matrix, and wiring notes.
- **Task Benchmark Suite:** Run seeded sandbox evaluations with `python -m bench.run_bench --runs 2`. Baseline: `6/28 (21.4%, 0 safety violations)` → M1: `12/28 (42.9%, 0 violations, median 11.7 s, Run 1 = 7/14)`. Post-M1.1 single-pass live re-runs hit free-tier cloud rate limits (`0/14` and `1/14`) and remain pending quota reset. Note: `bench/results/` is gitignored, so generated `summary.json` / `REPORT.md` files stay local.
- **Pre-Commit Secret Scan:** Enable the local secret/PII hook with `git config core.hooksPath .githooks` (uses `.gitleaks.toml` and `scripts/pre_commit_secret_scan.py`).

---

## Project Layout

```text
aero/
├── assets/             # SVG hero banner for README
├── local_agent/        # Voice runner, router, brain, executor, mission engine, CLI, dashboard, tests
│                       # (split modules: router_*.py, cli_*.py, executor_*.py, runner_*.py)
├── aero_core/          # Core platform helpers (windowing, OCR, media, safety primitives)
├── bench/              # Seeded sandbox task benchmark runner (`bench/results/` is gitignored)
├── docs/               # Roadmap feature reference & supporting guides
├── native/             # Optional .NET 8 WGC capture bridge (`AeroCaptureBridge`)
├── scripts/            # Portable Windows embeddable-Python zip builder & secret-scan helpers
├── bin/                # Windows CLI launcher shim (supports .venv & voice-venv)
├── catalog/            # MIT Hinglish phrase & app catalog
├── .githooks/          # Local pre-commit secret/PII scan hook
├── .github/            # CI workflow, Dependabot, Issue & PR templates
├── BACKLOG.md          # Tracked follow-ups & known minor bugs
├── glama.json          # MCP directory metadata
├── llms.txt            # Machine-readable docs index
├── uv.lock             # Locked dependency graph for `uv`
├── install.ps1         # Zero-admin Windows venv + CLI shim installer
├── Aero.cmd            # Sanitized Windows standby launcher
├── Aero.example.cmd    # Example standby launcher with optional Whisper settings
├── requirements.txt    # Verified core dependencies (optional office extras commented)
├── pyproject.toml      # Package metadata & `aero` console script entry point
├── .env.example        # Blank API key placeholders
├── user.example.json   # Starter personalization template (wake word, name, media dirs)
└── mcp.example.json    # Starter external MCP server configuration
```

---

## Limitations & Current Scope

- **Windows-first:** Desktop UIA, Win32 window handling, WDM-KS microphone filtering, and PDH VRAM probes target Windows 10/11. (`aero_core/` retains upstream cross-platform modules, though active runtime verification is on Windows.)
- **No bundled local image generation:** Heavy Stable Diffusion/Flux weights are not shipped; image generation opens Gemini/ChatGPT web UIs or creates simple local banner cards via Pillow.
- **No IMAP inbox sync yet:** Email drafting prepares Gmail compose URLs/drafts without reading your private inbox credentials.
- **Hardware note:** Local pre-wake Whisper + small Ollama models run comfortably on a 16 GB RAM / 4 GB VRAM laptop (e.g., GTX 1650 Mobile); cloud free tiers handle heavier reasoning.

---

## Contributing & Community

- Read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request.
- Review [CHANGELOG.md](CHANGELOG.md) for release notes across `v0.3.0` → `v1.0.0`.
- Report bugs or request Hinglish/Hindi aliases via [GitHub Issues](https://github.com/Himanshugupta2024/aero/issues).
- Report security issues privately per [SECURITY.md](SECURITY.md).
- Read [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) and third-party attributions in [NOTICE](NOTICE).
- Machine-readable docs index: [llms.txt](llms.txt) · Live site: [himanshugupta2024.github.io/aero](https://himanshugupta2024.github.io/aero/)

Released under the [MIT License](LICENSE).
