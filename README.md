<p align="center">
  <img src="assets/aero-banner.svg" alt="Aero 3.0 — Local-First Windows AI Voice, Desktop, MCP &amp; Mission Agent" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/Himanshugupta2024/aero/actions/workflows/ci.yml"><img src="https://github.com/Himanshugupta2024/aero/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://github.com/Himanshugupta2024/aero/releases"><img src="https://img.shields.io/github/v/tag/Himanshugupta2024/aero?label=release%20tag&amp;color=38bdf8" alt="Release Tag" /></a>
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
  <img src="assets/aero-3-linkedin/aero-3-linkedin.gif" alt="Aero 3.0 24-second product showcase covering logo reveal, English/Hindi/Hinglish voice Command Center, sanitized desktop automation pointer demo, native WGC ChangeGate filtering, Mission Engine dashboard, and privacy confirmation/KillSwitch controls" width="880" />
</p>

<p align="center">
  <sub>24-second Aero 3.0 showcase (<code>1280×720</code>, sanitized UI renders). The desktop automation scene is an <strong>illustrative UI flow</strong>, and the <code>60.47%</code> frame suppression metric (<code>30.7 s</code>) comes from a <strong>constrained-mode synthetic test</strong> — not normal-mode performance. Cloud live video streaming is <strong>not currently available</strong>.</sub>
</p>

<p align="center">
  <strong>An open-source, local-first personal AI agent for Windows 10/11</strong> supporting <strong>English, Hindi, and Hinglish</strong>.<br/>
  Voice assistant · UIA + OCR desktop control · Native WGC capture · Multi-provider AI routing · MCP client &amp; server · Autonomous Mission Engine.
</p>

---

## Status & Versioning

> [!NOTE]
> **Active development showcase:** Aero 3.0 is under active development. Do not treat unverified live-hardware features (detailed below) as production-ready.

Version identifiers across the repository are intentionally reported verbatim rather than collapsed into a single claim:

| Component | Declared Version | Source |
| --- | --- | --- |
| **CLI & Command Center UI** | `3.0` | `local_agent/terminal_ui.py` (`AERO_CLI_VERSION`) |
| **Unified `aero-desktop` MCP Server** | `3.0.0-phase2` | `local_agent/mcp_desktop_server.py` (`SERVER_VERSION`) |
| **Native WGC Capture Bridge** | `3.0.0` (`ipc_version=2` default, `3` negotiated) | `native/AeroCaptureBridge` runtime `ready` handshake (`--changed-only` / opt-in `--enable-input`) |
| **Python Package / Latest Git Tag** | `1.0.0` (`v1.0.0`) | `pyproject.toml`, `local_agent/version.py`, `CHANGELOG.md`, git tag `v1.0.0` |
| **Core Platform Helpers** | `1.0.0` | `aero_core/__init__.py` (`__version__`) |

Aligning `pyproject.toml` and cutting a new Git tag (`v3.0.0`) is pending explicit release approval.

---

## Why Aero 3.0?

| Capability | Typical Assistant | **Aero 3.0** |
| --- | --- | --- |
| **Languages** | English only | **English + Hindi + Hinglish** (mixed speech & Devanagari) |
| **AI Providers** | Single paid API lock-in | **Free-tier & offline router:** `Groq -> Gemini -> OpenRouter -> Ollama` |
| **Privacy** | Always-on cloud mic/stream | **Local wake/pre-wake** + `is_sensitive_window()` check before cloud OCR; cloud video streaming disabled |
| **Safety** | Blind tool execution | **No auto-send / no auto-submit / no silent uploads** + human approval gate + `Esc x2` KillSwitch |
| **Tool Ecosystem** | Hardcoded commands | **MCP client & dual stdio servers** + Mission Engine with verification, checkpoints & undo |
| **Testing & Diagnostics** | Manual guesswork | **`aero doctor --deep`** + **`aero replay --json`** + **`eval_suite`** (zero side effects) |

---

## Aero 3.0 Feature Overview (9 Core Modules)

| # | Module | Key Capabilities | Primary Source Files |
| --- | --- | --- | --- |
| **1** | **Voice & Audio** | Wake word (`Hey Aero` or custom), Push-to-Talk (`Ctrl+Alt+Space`), standby/continuous modes, English/Hindi/Hinglish routing, hybrid STT (local Whisper + Groq STT), live mic waveform/dBFS meter, barge-in & `Esc x2` cancellation | `runner.py`, `wake_engine.py`, `speaker.py`, `audio_pipeline.py`, `mic_config.py`, `hinglish.py`, `multilingual_aliases.py` |
| **2** | **Multi-Brain AI Router & BYO API** | Quota-aware fallback chain (`Groq -> Gemini -> OpenRouter -> Ollama`), unified `aero brain byo` presets (`openai`, `anthropic`, `deepseek`, `gemini`, `groq`, `openrouter`, `ollama`, `lmstudio`, `vllm`, `openai-compatible`), `httpx` Anthropic `/messages` & OpenAI-compatible probing, non-secret TOML export, role-based routing (speech/brain/vision/decide/motor/verify) | `brain.py`, `byo_config.py`, `model_router.py`, `aero_core/providers/` |
| **3** | **Desktop Automation & Visual Overlay** | App/window launch & reuse, hotkeys, scroll/click/typing, opt-in isolated `InputLoop` (`--enable-input`, single-use policy tokens, unconditional `release_all()`), clipboard history, priority perception (UIA -> Win32 -> OCR -> optional VLM), click-through HUD (`WDA_EXCLUDEFROMCAPTURE` prism pointer, numbered badges, status/egress pills), Floating Control Bar, Chrome profile launch & CDP client, read-only Antigravity IDE inspection & draft review | `desktop_action.py`, `native_input.py`, `screen_find.py`, `screen_context.py`, `overlay.py`, `quick_bar.py`, `tray.py`, `cdp_client.py`, `ide_inspector.py`, `ide_relay*.py` |
| **4** | **Native Screen Capture & Live Vision** | Optional `.NET 8` `AeroCaptureBridge.exe` (`Windows.Graphics.Capture`, `AWGC v2` default + negotiated `AWGC v3` C#-side `8×5` tile `FrameChangeHasher` via `--changed-only`), `mss` fallback, macOS 14+ `SCKStreamBackend` (`SCStream` dirty-rect filtering — mock-tested on Windows), `ChangeGate`, bounded frame buffer, opt-in cloud consent guard (`cloud_consent.py` — **cloud streaming unavailable**) | `native/AeroCaptureBridge/`, `live_capture.py`, `live_vision.py`, `frame_change_gate.py`, `live_watcher.py`, `cloud_consent.py`, `aero_core/capture/backends.py` |
| **5** | **Autonomous Mission Engine** | `Understand -> Plan (DAG) -> Validate -> Permission Check -> Execute -> Verify -> Checkpoint -> Report` with pause/resume, step timeouts, idempotency, artifact store, undo restore points, execution budgets, and loopback CSRF-protected Missions Dashboard (`127.0.0.1:8788`) | `mission_engine.py`, `planner.py`, `verification_engine.py`, `undo_manager.py`, `artifact_store.py`, `mission_dashboard.py` |
| **6** | **MCP Platform & Connectors** | Unified `aero-desktop` stdio server (`13` `aero.*` tools, `6` paginated resources, `3` prompts, JSON-RPC `-32001..-32006`), legacy `aero-local` server (`14` tools), external MCP client (`ddg-search`, `filesystem`, `git`, `fetch`, `wikipedia`, `youtube-transcript`), and idempotent coding-agent connectors (`codex`, `claude-code`, `cursor`, `antigravity`, `opencode`) | `mcp_desktop_server.py`, `mcp_server.py`, `mcp_client.py`, `mcp_connect.py` |
| **7** | **Productivity, Career & Daily Workflows** | Job search/shortlist/profile match & cover-letter drafts (manual submit only), DOCX/PPTX/XLSX/PDF reading & creation (`-WithOffice`), Gmail/WhatsApp drafting (no auto-send), SQLite calendar, reminders, morning briefings, and RSS news research | `job_assistant.py`, `job_discovery.py`, `auto_apply_*.py`, `office_ops.py`, `office_studio.py`, `doc_edit_skills.py`, `email_drafter.py`, `executor_whatsapp.py`, `calendar_ops.py`, `briefing.py`, `news*.py`, `scheduler.py`, `triggers.py` |
| **8** | **Local Memory, Learning & CLI UI** | Local SQLite memory with FTS5 search (facts, projects, contacts, episodic missions), failure lessons, review-gated workflow/habit macro proposals, Glacial Aurora Command Center (`Aero.cmd`), and interactive CLI REPL (`/task`, `/plan`, `/jobs`, `/keys`, `/doctor`) | `memory.py`, `workflow_recorder.py`, `lesson_loop.py`, `skill_proposals.py`, `terminal_ui.py`, `cli.py` |
| **9** | **Safety, Resources & Diagnostics** | Central policy & permission gates, single-use human approval tokens, `Esc x2` KillSwitch, sensitive-window & NTFS-junction protected-path checks, secret redaction, prompt-injection fencing, RAM/Commit/VRAM Resource Manager, loopback token-gated dashboard (`127.0.0.1:8787`), trace replay & eval suite | `permission_policy.py`, `policy_engine.py`, `redaction.py`, `resources.py`, `dashboard.py`, `eval_suite.py`, `trace_replay.py` |

*(All paths under `local_agent/` unless otherwise specified. Current codebase snapshot: 130 non-test Python modules and 107 `test_*.py` suites in `local_agent/`.)*

---

## Implemented vs. Live-Verified Status

| Area | Implemented in Code | Verification Status | Notes |
| --- | --- | --- | --- |
| **Hinglish/Hindi/English Router & Instant Grammar** | Yes | Automated eval verified (2026-12-23) | `73/73 (100%)` via `eval_suite --json` (`0` regressions); `instant_grammar` warm `p50=0.0084 ms` / `p95=0.0235 ms` (`n=400`) |
| **AeroBench v1.0 & Voice Eval** | Yes | Offline verified (`live_sr=untested`) | `105/105 (100%)` offline checks (`route=29/29`, `safety_viol=0`); `voice_eval --self-test` `8/8` (`22` manifest entries, `0` committed audio) — see [docs/AEROBENCH.md](docs/AEROBENCH.md) |
| **Unified BYO API (`aero brain byo`)** | Yes | Unit & CLI verified (mocked HTTP) | `test_byo_api` `6/6` (OpenAI-compatible, Anthropic `/messages`, Gemini, `CWD_CONFIG_UNTRUSTED` parity, non-secret TOML export) |
| **Offline Trace Replay** | Yes | Automated verified (2026-12-23) | `12/12` traces, `side_effects_attempted = 0`, `false_vision_count = 0`, `contamination_count = 0` |
| **Safety Checks & Redaction** | Yes | Automated verified (2026-12-23) | `6/6` safety checks in `eval_suite --json`; NTFS-junction protected-path fixes committed in `0abadae` |
| **MCP Servers & `aero connect`** | Yes | Config & protocol tested (`live_client_tested=false`) | `connect status --json` detects `5/5` clients with `stale_cwd=false`; live per-client execution verification pending |
| **Unit & Regression Suite** | Yes | Baseline verified (`2026-12-23`) | Full discovery `900/903` initial (`scroll down N` fixed + CSRF socket reset passed on re-run; `test_06` live Tk foreground probe blocked by desktop focus lock) |
| **`AeroCaptureBridge.exe` (`AWGC v2/v3` & Opt-In Input)** | Yes | Live disposable-window bench verified | `bridge_version=3.0.0`; `6.0 s` disposable Tkinter `--changed-only` bench: `used_warp=false`, `55` native / `31` RGB / `24` skipped (`43.6%`), `copy_p50=1.342 ms`, `hash_p50=0.052 ms`, `downscale_p50=1.223 ms`. Default rejects `input` (`input_disabled`); `--enable-input` tested via `release_all` only |
| **macOS `SCKStreamBackend`** | Yes | Mock-tested on Windows only | Dirty-rect filtering & `win32` refusal guard verified via mocks; live testing requires macOS 14+ hardware |
| **`ChangeGate` Frame Filtering** | Yes | Synthetic / constrained test | `60.47%` frame suppression reported over `30.7 s` in a **constrained-mode synthetic test**; **normal-mode `10–15 FPS` capture is NOT yet verified** |
| **Live Voice / Headset Acceptance** | Yes | Partial / hardware-gated | Full 6-phrase live Bluetooth headset acceptance across EN/HI/Hinglish remains pending |
| **Antigravity IDE Live Relay** | Read-and-draft implemented | Read-only / draft-gated | Live message send is never run without explicit approval of the exact draft text |
| **Cloud Live Video Streaming** | Interface/consent stubs only | **Not currently available** | Disabled by default; local capture and cloud transmission remain separate controls |

---

## Architecture

```mermaid
flowchart LR
    U[Voice / CLI / Dashboard] --> S[Wake Engine / STT / Prompt]
    S --> R["Multilingual Router\n(EN / HI / Hinglish)"]
    R --> V["Central Policy & Permission Gate"]
    V --> M["Mission Engine & ExecutionBudget"]
    M --> B["Multi-Brain Router\n(Groq -> Gemini -> OpenRouter -> Ollama)"]
    M --> T["Tools: UIA/OCR · WGC ChangeGate · Files · Browser · Jobs · Office · MCP"]
    T --> VE["Verification Engine, Undo & SQLite Audit/Memory"]
    V -. Risky / Irreversible Action .-> G["Human Approval Gate (Single-Use Token)"]
    C[External MCP Clients] -. stdio JSON-RPC .-> D["aero-desktop MCP Server"]
    D --> V
```

Aero keeps orchestration, voice, routing, safety policy, and MCP in Python while isolating native Windows screen capture in the optional `.NET 8` `AeroCaptureBridge.exe` helper over anonymous binary pipes (`AWGC v2`). UIA and Win32 metadata are checked before OCR or vision models to avoid unnecessary latency and cloud calls.

---

## Safety Guarantees & Known Limitations

### Built-in Guardrails
- **No auto-send messages or emails:** WhatsApp and Gmail compose prepare drafts; sending requires explicit confirmation or manual click.
- **No auto-submit job applications:** Resume file uploads (`type="file"`), password entry, and final form submission are blocked.
- **No silent password/OTP handling:** Spoken secrets are redacted before logging/cloud calls, and `is_sensitive_window()` blocks capture/OCR on sensitive windows.
- **Non-executable clarifications:** Planner `ask_user` outputs are rejected from tool dispatch and routed strictly as clarification prompts.
- **Untrusted screen-text fencing:** Visible screen and web text is fenced as untrusted data to reduce prompt-injection risk.
- **No MCP self-approval:** External MCP clients cannot approve their own high-risk actions; approval tokens are single-use and action-bound.
- **Loopback-only local UIs:** Monitoring dashboard (`127.0.0.1:8787`, `X-Aero-Token`) and Missions Dashboard (`127.0.0.1:8788`, `X-Aero-CSRF`) refuse non-loopback binds.
- **Emergency stop:** Press `Esc` twice (or say `"Aero stop"`) to halt active automation immediately.

See [SECURITY.md](SECURITY.md) for full policy details.

### Current Limitations
- **Cloud live video streaming is not currently available:** Local capture only; cloud video sharing stays off.
- **Normal-mode `10–15 FPS` WGC capture is not yet verified:** Only a constrained-mode synthetic test (`60.47%` suppression over `30.7 s`) is reported; real sustained normal-mode soak validation is still pending.
- **Windows-first:** UIA, Win32 window handling, WDM-KS mic filtering, WGC capture, and PDH VRAM probes target Windows 10/11. (`aero_core/` keeps upstream cross-platform modules, though active runtime verification is Windows-only.)
- **No bundled local image-generation weights:** Heavy Stable Diffusion/Flux weights are not shipped; image generation opens web UIs or renders basic Pillow cards.
- **No IMAP inbox sync:** Email drafting creates compose drafts without accessing private inbox credentials.
- **Hardware note:** Local pre-wake Whisper and compact Ollama models (e.g., `qwen3.5:2b`) target `16 GB RAM / 4 GB VRAM` laptops; free-tier cloud APIs handle heavier reasoning subject to rate limits.

---

## Setup Instructions (Windows 10/11, Zero Admin)

### Prerequisites
- Windows 10 or 11
- Python **3.11 or 3.12** (or [`uv`](https://docs.astral.sh/uv/))
- Git

### 1. Clone & Install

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
| **Portable Zip** | `.\scripts\build_portable_windows.ps1` | Builds a zero-Git, zero-Python core Windows bundle (official embeddable Python `3.12.9`) |
| **Local Voice / LLM** | Manual optional | `whisper.cpp` server + `ggml-*.bin`; Ollama (`ollama pull qwen3.5:2b` for 4 GB VRAM) |

The installer creates `%USERPROFILE%\.aero\.venv`, installs dependencies, copies starter config files (`.env`, `user.json`, `mcp.json`) **only if missing**, installs `%USERPROFILE%\.local\bin\aero.cmd`, and runs `aero doctor`.

### 2. Personalize (`%USERPROFILE%\.aero\user.json`)

```json
{
  "user_name": "Alex",
  "wake_phrase": "Hey Aero",
  "wake_aliases": ["Aero Alex here"],
  "chrome_profile": "Work",
  "extra_media_dirs": ["D:\\Videos"]
}
```

Aero works out of the box with blank defaults (`Hey Aero` wake word, standard Windows user folders).

### 3. Add API Keys (Optional Free Tiers) or Run Offline with Ollama

Run `aero` and type `/keys` to securely configure:
- **Groq** (`GROQ_API_KEY`) — fast free-tier LLM & Whisper STT
- **Google Gemini** (`GEMINI_API_KEY`) — free-tier Gemini Flash + vision/audio
- **OpenRouter** (`OPENROUTER_API_KEY`) — free-tier model router
- **Custom OpenAI-compatible endpoints** (including multimodal vision models)

For **100% offline inference**, install [Ollama](https://ollama.com/) and pull a compact model (e.g., `ollama pull qwen3.5:2b`).

### 4. Launch Aero

```powershell
# Interactive Command Center / CLI REPL
aero

# Wake-word Standby voice mode (or press Ctrl+Alt+Space anytime)
%USERPROFILE%\.aero\.venv\Scripts\python.exe -m local_agent.runner --standby

# Deep system, provider, resource & MCP health check
aero doctor --deep
```

### 5. Optional: Local Pre-Wake Whisper Server

1. Build or download [`whisper.cpp`](https://github.com/ggml-org/whisper.cpp) `whisper-server.exe` and a model (e.g., `ggml-base.bin`).
2. Copy `Aero.example.cmd` to `%USERPROFILE%\.aero\Aero.cmd`, uncomment `WHISPER_SERVER_BIN` / `WHISPER_MODEL`, and run it.

---

## Connect Coding Agents (`aero connect`)

Aero ships two stdio MCP servers:

- **Unified `aero-desktop` (`local_agent.mcp_desktop_server`, registered via `aero connect`):** `13` `aero.*` tools (`observe`, `act`, `wait_for`, `verify`, `annotate`, `watch_start`, `watch_stop`, `watch_latest`, `session.status`, `session.pause`, `session.resume`, `session.stop`, `approval.request`), `6` paginated resources, `3` prompts, and JSON-RPC error codes (`-32001..-32006`) backed by `CentralPolicyEngine`.
- **Legacy `aero-local` (`local_agent.mcp_server`, started via `aero mcp serve`):** `14` local compatibility tools (`desktop_observe`, `desktop_click`, `desktop_fill`, `desktop_run`, `desktop_info`, `desktop_schedule`, `desktop_screen_read`, `desktop_find_file`, `desktop_app`, `desktop_hotkey`, `desktop_scroll`, `desktop_memory`, `desktop_mic`, `desktop_brain_status`).

```powershell
aero connect status                  # Inspect detected configs & stale cwd paths (read-only)
aero connect codex                   # Preview TOML diff (add --apply to write with .aero.bak backup)
aero connect claude-code             # Preview ~/.claude.json (or --project .mcp.json)
aero connect cursor                  # Preview ~/.cursor/mcp.json (or --project .cursor/mcp.json)
aero connect antigravity             # Preview ~/.gemini/config/mcp_config.json
aero connect opencode                # Preview ~/.config/opencode/opencode.json
aero connect remove <client> --apply # Remove ONLY the aero entry, keeping all other servers
```

> For hosts requiring `[a-zA-Z0-9_-]` tool names (such as Gemini/Antigravity), pass `"--name-style", "underscore"` in server `args` to expose `aero_desktop_observe`, `aero_session_status`, etc.

---

## Testing, Benchmarks & Secret Scanning

These commands mirror `.github/workflows/ci.yml` and run without modifying live desktop state:

```powershell
# Isolated config so tests never touch your real user profile
$env:PYTHONUTF8 = "1"
$env:AERO_USER_CONFIG = Join-Path $env:TEMP "aero-ci-user.json"

# 1. Offline trace replay, routing/safety eval & MCP status
python -m local_agent.cli replay --json
python -m local_agent.eval_suite --json
python -m local_agent.cli connect status --json

# 2. Full unit & regression suite (107 test_*.py files in local_agent/)
python -m unittest discover -s local_agent -p "test_*.py" -v

# 3. Optional seeded sandbox benchmark (results written to gitignored bench/results/)
python -m bench.run_bench --runs 2

# 4. Pre-commit secret/PII scan & whitespace check
git config core.hooksPath .githooks
git diff --check
python .\scripts\pre_commit_secret_scan.py
```

Verified on the current working tree (2026-12-22):
- Offline trace replay (`aero replay --json`): `12/12` (`side_effects_attempted = 0`, `false_vision_count = 0`, `contamination_count = 0`)
- Evaluation suite (`eval_suite --json`, `7.45 s`): routing `73/73 (100%)`, simulated visual target `10/10 (100%)`, safety `6/6 (100%)`, trace replay `12/12`, `0` regressions
- MCP client registration (`aero connect status --json`): `5/5` clients detected and valid (`stale_cwd=false`, `live_client_tested=false`)

Historical baselines (not re-run in the 2026-12-22 docs pass):
- Unit & regression suite on `0abadae`: `761/761` (2026-12-22)
- Task benchmark (`bench.run_bench --runs 2`): baseline `6/28` (`21.4%`, `0` violations) -> M1 `12/28` (`42.9%`, `0` violations, median `11.7 s`); post-M1.1 live single-pass runs were rate-limited on cloud free tiers (`0/14`, `1/14`).

For standalone roadmap modules (Items 1–12), see [docs/ROADMAP_FEATURES.md](docs/ROADMAP_FEATURES.md).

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
aero brain byo presets           # List BYO presets (OpenAI, Anthropic, DeepSeek, LM Studio, vLLM, etc.)
aero brain byo list              # Unified masked status across built-in, custom & aero_core env keys
aero brain byo export-toml       # Print non-secret aero_core TOML snippet (env-var names only)
aero task trace <id>             # Unified Planner/Decide/Brain/Executor/Verifier timeline
aero vision start --window <hwnd> --changed-only  # AWGC v3 native changed-frame gating
aero eval --with-logs --json     # Run routing, safety, visual & replay eval suite
aero vision targets              # List non-sensitive capture windows
aero vision status               # Check local capture & resource pressure (cloud=OFF)
aero vision consent status       # Check/grant/revoke opt-in cloud consent (status|grant|revoke)
aero vision recall --query "err" # Search opt-in scrubbed screen observations
aero connect status              # Check MCP registration across 5 coding agents
aero replay --json               # Replay sanitized historical failure traces offline
```

---

## Project Layout

```text
aero/
├── assets/
│   ├── aero-banner.svg        # Hero banner
│   ├── aero-logo.svg          # Official Glacial Aurora prism logo
│   └── aero-3-linkedin/       # 24 s LinkedIn showcase GIF, cover PNG & editable HTML/Python renderer
├── local_agent/               # Voice, router, brain, executor, missions, MCP, UI, 107 test suites
├── aero_core/                 # Core helpers (windowing, OCR, media, providers, safety primitives)
├── bench/                     # Seeded sandbox task benchmark runner (bench/results/ is gitignored)
├── docs/                      # Roadmap feature & memory references
├── native/                    # Optional .NET 8 WGC capture bridge (AeroCaptureBridge)
├── scripts/                   # Portable Windows zip builder & pre-commit secret scanner
├── bin/                       # Windows CLI launcher shim
├── catalog/                   # MIT Hinglish phrase & app catalog
├── .githooks/                 # Local pre-commit secret/PII scan hook
├── .github/                   # CI workflow, Dependabot, Issue & PR templates
├── install.ps1                # Zero-admin Windows venv + CLI shim installer
├── Aero.cmd / Aero.example.cmd
├── pyproject.toml             # Package metadata (`1.0.0`) & `aero` entry point
└── .env.example / user.example.json / mcp.example.json
```

---

## Contributing & Community

- Read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request.
- Review [CHANGELOG.md](CHANGELOG.md) for tagged release notes (`v0.3.0` -> `v1.0.0`).
- Report bugs or suggest Hinglish/Hindi aliases via [GitHub Issues](https://github.com/Himanshugupta2024/aero/issues).
- Report security issues privately per [SECURITY.md](SECURITY.md).
- Read [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) and third-party attributions in [NOTICE](NOTICE).
- Machine-readable docs index: [llms.txt](llms.txt) · Live site: [himanshugupta2024.github.io/aero](https://himanshugupta2024.github.io/aero/)

Released under the [MIT License](LICENSE).
