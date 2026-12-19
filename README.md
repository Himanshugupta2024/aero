# Aero — Local-First Windows AI Voice, Desktop, MCP & Mission Agent

**Aero** is an open-source, local-first personal AI agent for **Windows 10/11** supporting **English, Hindi, and Hinglish**. It combines wake-word & push-to-talk voice control, Windows desktop automation (UIA + OCR), multi-provider AI routing (`Groq -> Gemini -> OpenRouter -> Ollama`), Model Context Protocol (**MCP**) servers, job/office assistants, memory, and a bounded autonomous mission engine — all with strict human-in-the-loop safety gates.

> **Search tags:** Windows AI agent · Local-first voice assistant · Hinglish / Hindi AI · Desktop automation · MCP client & server · Whisper · Ollama · Python

---

## Features at a Glance

| Category | What Aero Does | Mode |
| --- | --- | --- |
| **Voice Assistant** | Local Whisper pre-wake + hybrid STT, wake phrase (`Hey Aero` or custom), Push-to-Talk (`Ctrl+Alt+Space`), English/Hindi/Hinglish replies, barge-in stop, clarification isolation | Local / Hybrid |
| **Desktop & Screen Context** | Open/close apps, window snap/scroll/hotkeys, UIA + OCR screen reading, active-window context, sensitive-window check before cloud OCR | Local + Optional Vision |
| **Multi-Brain AI Router** | Quota-aware fallback: `Groq -> Gemini -> OpenRouter -> Ollama` (plus custom OpenAI-compatible multimodal endpoints via `/keys`) | Cloud / Offline Ollama |
| **Mission Engine** | `Understand -> Plan -> Validate -> Permission Check -> Execute -> Verify -> Checkpoint -> Report` with pause/resume, idempotency, and execution budgets | Local |
| **MCP Integration** | Runs as an `aero-local` stdio MCP server **and** connects to external MCP servers (`ddg-search`, `filesystem`, `git`, `fetch`, `wikipedia`, `youtube-transcript`, etc.) | Local / Internet |
| **Job & Career Assistant** | Search LinkedIn/Naukri/Indeed, match against your local `candidate_profile.json`, draft cover letters, track applications & follow-ups | Assisted (Manual Submit) |
| **Office & Productivity** | Read/summarize/create DOCX, PPTX, XLSX, PDF (optional `[office]` extra), calendar events, reminders, morning briefings, news RSS | Local / Internet |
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

Aero is engineered to **never** perform risky side effects silently:

- **No auto-send messages or emails:** WhatsApp and Gmail compose draft the text for you; sending always requires explicit confirmation or manual click.
- **No auto-submit job applications:** Resume file uploads (`type="file"`), password entry, and final form submission are explicitly blocked.
- **No silent password/OTP handling:** Spoken secrets are redacted before logging or cloud calls, and `is_sensitive_window()` runs before any screenshot/OCR leaves your PC.
- **Non-executable clarifications:** Planner `ask_user` outputs are rejected from tool dispatch and handled strictly as clarification prompts.
- **Untrusted screen text fencing:** Visible screen/web text is fenced as untrusted data so embedded prompt injections cannot run commands.
- **Loopback-only dashboard:** The local monitoring panel binds strictly to `127.0.0.1:8787` with `Host` and `X-Aero-Token` checks.
- **Emergency stop:** Press `Esc` twice (or say `"Aero stop"`) to halt active automation immediately.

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

Optional Office/PDF automation extras (`python-docx`, `python-pptx`, `openpyxl`, `pypdf`):

```powershell
.\install.ps1 -WithOffice
```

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

## Optional: Local Pre-Wake Whisper Server

For privacy-first local wake-word detection without sending idle mic audio to the cloud:
1. Build or download [`whisper.cpp`](https://github.com/ggml-org/whisper.cpp) `whisper-server.exe` and a model (e.g. `ggml-base.bin`).
2. Copy `Aero.example.cmd` to `%USERPROFILE%\.aero\Aero.cmd`, uncomment `WHISPER_SERVER_BIN` / `WHISPER_MODEL`, and run it.

---

## Useful CLI Commands

```powershell
aero doctor --deep              # Check mic, RAM/VRAM, providers, Whisper, Ollama, MCP
aero brain status               # Inspect active AI fallback chain & cooldowns
aero resources                  # Check RAM, Windows commit, and per-process GPU VRAM
aero task "your multi-step goal"# Start a bounded autonomous mission
aero task list                  # List active/paused/completed missions
aero task skills --live         # Probe registered skill adapters
aero jobs profile show          # View configured local candidate profile
aero jobs track stats           # Check job application tracker stats
aero mcp health --live          # Probe configured external MCP servers
aero learn status               # Review failure & habit learning suggestions
aero eval --with-logs --json    # Run routing, safety, visual & replay eval suite
aero replay --json              # Replay sanitized historical failure traces offline
```

---

## Project Layout

```text
aero/
├── local_agent/        # Voice runner, router, brain, executor, mission engine, CLI, dashboard, tests
├── aero_core/          # Core platform helpers (windowing, OCR, media, safety primitives)
├── .github/workflows/  # Windows CI test workflow
├── install.ps1         # Zero-admin Windows venv + CLI shim installer
├── requirements.txt    # Verified core dependencies (optional office extras commented)
├── pyproject.toml      # Package metadata & `aero` console script entry point
├── .env.example        # Blank API key placeholders
├── user.example.json   # Starter personalization template (wake word, name, media dirs)
├── mcp.example.json    # Starter external MCP server configuration
└── Aero.example.cmd    # Example standby launcher with optional Whisper settings
```

---

## Limitations & Current Scope

- **Windows-first:** Desktop UIA, Win32 window handling, WDM-KS microphone filtering, and PDH VRAM probes target Windows 10/11. (`aero_core/` retains upstream cross-platform modules, though active runtime verification is on Windows.)
- **No bundled local image generation:** Heavy Stable Diffusion/Flux weights are not shipped; image generation opens Gemini/ChatGPT web UIs or creates simple local banner cards via Pillow.
- **No IMAP inbox sync yet:** Email drafting prepares Gmail compose URLs/drafts without reading your private inbox credentials.
- **Hardware note:** Local pre-wake Whisper + small Ollama models run comfortably on a 16 GB RAM / 4 GB VRAM laptop (e.g., GTX 1650 Mobile); cloud free tiers handle heavier reasoning.

---

## Contributing & License

Pull requests, bug reports, and Hinglish/Hindi routing improvements are welcome! Please keep all tests free of personal data and API keys.

Released under the [MIT License](LICENSE).
