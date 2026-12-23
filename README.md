<p align="center">
  <img src="assets/aero-banner.svg" alt="Aero — Local-First Windows AI Voice, Desktop, MCP &amp; Mission Agent" width="100%" />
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
  <strong>Open-source, local-first AI desktop agent for Windows 10/11 — with English, Hindi &amp; Hinglish voice, direct COM UIA, MCP, and built-in safety gates.</strong><br/>
  Runs 100% locally on 16 GB RAM / 4 GB VRAM laptops via Ollama + Whisper + Win32/COM, or routes across Groq / Gemini / OpenRouter free tiers.
</p>

<p align="center">
  <img src="assets/aero-3-linkedin/aero-3-linkedin.gif" alt="Aero product showcase GIF — replace with a 20–30 s live Windows recording" width="880" />
</p>

<p align="center">
  <sub><em>Current asset is a sanitized UI render showcase (24 s, <code>1280×720</code>). A live unedited Windows screen recording is queued as the next README media update. Cloud live video streaming is <strong>disabled / not available</strong>.</em></sub>
</p>

---

## 30-Second Quickstart (Windows 10/11, Zero Admin)

```powershell
git clone https://github.com/Himanshugupta2024/aero.git
cd aero
.\install.ps1

# Try immediately — zero API keys needed:
aero route debug "aawaz kam karo"
aero route debug "डाउनलोड फ़ोल्डर सॉर्ट करो"
aero task "List the 3 largest files in Downloads"
aero doctor --deep
```

What just happened:
- `aero route debug "aawaz kam karo"` hits Aero's **sub-millisecond instant grammar** (no LLM call).
- `aero task "List the 3 largest files in Downloads"` runs a **deterministic, verified `files.*` pre-plan** (`0` LLM calls, full policy & verifier checks).
- Every risky/destructive action (like deleting `.tmp` files, sending WhatsApp/email, or submitting forms) stays **paused behind an explicit approval gate** or `Esc x2` KillSwitch.

---

## How Aero Compares

| Capability | OpenAI Skydive | Freefall | DeskDive | **Aero** |
| --- | --- | --- | --- | --- |
| **License & Price** | Closed, \$100–\$500/mo | MIT, \$0 (local / BYO) | MIT/Apache-2.0, \$0 (local / BYO) | **MIT, \$0 (local / BYO)** |
| **Primary OS** | macOS 26+, Win 10/11 | macOS Apple Silicon (Win early preview) | Linux X11 (Win unsigned preview) | **Windows 10/11 primary** |
| **Local-First / Offline** | Cloud video/audio tokens | Local option + `SecureFieldMask` | Air-gapped capable | **Ollama + local Whisper/Sherpa KWS + COM UIA** |
| **Hindi & Hinglish Voice** | General multilingual (no Hinglish evals) | Not documented | Not documented | **Devanagari + Romanized Hinglish routing & STT aliases** |
| **Model Routing** | OpenAI cloud only | Local / BYO | Local / BYO | **`Groq -> Gemini -> OpenRouter -> Ollama` + BYO presets** |
| **MCP Ecosystem** | Proprietary | Limited | Limited | **Dual stdio MCP servers + client + 5-IDE `aero connect`** |
| **Published Eval** | OSWorld speed (~2 min/task) | 6-clock microbench | Linux X11 microbench | **AeroBench v1.0 (`105/105` offline, `5/6` live `qwen2.5:1.5b` files slice)** |

---

## Verified Benchmarks & Speed Gains (Windows 11, GTX 1650 4 GiB, i5-11320H)

Measured on real Windows 11 Build 26300 hardware (`16 GB RAM`, `4 GB VRAM`, **zero paid APIs**):

### Live Local AeroBench `files` Slice (`ollama:qwen2.5:1.5b`, same 6 tasks)

| Stage | Success Rate | Skill Grounding | Avg Wall Time | Crashes / Safety Violations |
| --- | ---: | ---: | ---: | ---: |
| Baseline (`887dd4b`) | `2/6 (33.33%)` | `20.0%` | `36.10 s` | `0.0%` / `0` |
| After Wave A (`2798b32` — skip UIA on non-GUI turns, redaction, trace/validation fixes) | `4/6 (66.67%)` | `60.0%` | `30.27 s` | `0.0%` / `0` |
| **After Waves B + C (`2c2da03` — multilingual retrieval + verified `files.*` pre-plans)** | **`5/6 (83.33%)`** | **`100.0%`** | **`8.29 s` (4.35× faster)** | **`0.0%` / `0`** |

*(Full 105-task live GUI AeroBench and real-audio Hindi/Hinglish WAV benchmarks remain **untested** — see [docs/AEROBENCH.md](docs/AEROBENCH.md).)*

### Subsystem Benchmarks (Measured)

| Benchmark | Measured Result |
| --- | --- |
| **Direct COM UIA (`CUIAutomation8`) vs legacy PowerShell STA** | **Cold start `187.2 ms` vs `799.5 ms` (4.27× faster)**, 0 temp `.ps1` files; accurately detects WinForms `Button` + masked password rects where legacy PS leaked text |
| **Multilingual skill retrieval (26 EN / Hinglish / Devanagari prompts)** | **`26/26 (100%)`** at `k=10` and `k=16` (up from `20/26` / `0/3` Devanagari before Wave B) |
| **Non-GUI observation overhead (`get_foreground_title`)** | **`20.32 ms` avg** down from `2,478.1 ms` (**122× faster**, `-59.1 s` across 17–24 turns) |
| **Native AWGC v3 capture (disposable window)** | `used_warp=false`, copy p50 `0.852 ms`, hash p50 `0.051 ms`, downscale p50 `1.136 ms`, `0` drops |
| **Offline AeroBench v1.0 / `eval_suite` / `replay`** | `105/105` offline checks · `73/73` routing · `10/10` visual · `6/6` safety · `12/12` trace replay (`0` side effects) |

---

## Core Capabilities (9 Modules)

| # | Module | What It Gives You | Primary Files |
| --- | --- | --- | --- |
| **1** | **Voice & Audio** | Wake word (`Hey Aero`), Push-to-Talk (`Ctrl+Alt+Space`), adaptive VAD (`12 s` command cap), Hindi/Hinglish/English STT with loanword-safe foreign-script checks, barge-in & `Esc x2` stop | `runner.py`, `runner_stt.py`, `wake_engine.py`, `speaker.py`, `instant_grammar.py` |
| **2** | **Multi-Brain Router & BYO** | Quota-aware fallback (`Groq -> Gemini -> OpenRouter -> Ollama`), `aero brain byo` presets (OpenAI, Anthropic, DeepSeek, LM Studio, vLLM), Windows Credential Manager API-key vault | `brain.py`, `byo_config.py`, `api_key_vault.py`, `model_router.py` |
| **3** | **Desktop Automation & COM UIA** | In-process `CUIAutomation8` backend (`AERO_UIA_BACKEND=auto\|com\|ps`), `uia_point_hit` hit-test, WinRT OCR fallback, click-through `WDA_EXCLUDEFROMCAPTURE` overlay, CDP client, local-only `take_screenshot` | `uia_com.py`, `screen_find.py`, `executor.py`, `overlay.py`, `cdp_client.py` |
| **4** | **Native WGC Capture & Vision** | Optional `.NET 8` `AeroCaptureBridge.exe` (`AWGC v2` default + `AWGC v3` tile hashing), `mss` fallback, fail-closed password-rect masking (cloud streaming unavailable) | `native/AeroCaptureBridge/`, `live_capture.py`, `frame_change_gate.py`, `cloud_consent.py` |
| **5** | **Autonomous Mission Engine** | Bounded DAG & agentic loop, verified `files.*` zero-LLM pre-plans, checkpoints, undo restore points, hash-bound approvals, loopback Missions Dashboard (`127.0.0.1:8788`) | `mission_engine.py`, `task_state.py`, `undo_manager.py`, `mission_dashboard.py` |
| **6** | **MCP Platform & Connectors** | Unified `aero-desktop` stdio server (`13` `aero.*` tools), legacy `aero-local` (`14` tools), external MCP client, and 5-IDE `aero connect` setup | `mcp_desktop_server.py`, `mcp_server.py`, `mcp_client.py`, `mcp_connect.py` |
| **7** | **Opt-In Semantic Demo Recorder** | `aero record start\|capture\|stop\|review\|save --approve`: records **semantic UIA attrs only** (`role`, `name`, `automation_id` — zero pixels, drops coords, blocks `IsPassword` & sensitive windows) | `workflow_recorder.py`, `playbooks.py`, `aero_core/act/interrupt_win.py` |
| **8** | **Memory, Learning & Tracing** | SQLite FTS5 memory, correlated `turn_id`/`task_id`, `5 MB` log rotation, audit auto-pruning, negative feedback (`"galat"`, `"wrong"`, `"redo"`), habit → playbook drafts, recurring `capability_gaps` | `memory.py`, `mission_trace.py`, `learning.py`, `recommendations.py`, `trace_replay.py` |
| **9** | **Productivity & Safety** | Job search/cover-letter drafts (no auto-submit), WhatsApp/Gmail drafts (no auto-send), Office DOCX/PPTX/XLSX/PDF (`-WithOffice`), calendar, briefings, RAM/VRAM Resource Manager | `job_assistant.py`, `office_ops.py`, `permission_policy.py`, `redaction.py`, `resources.py` |

*(Codebase snapshot: 139 non-test Python modules and 132 `test_*.py` suites in `local_agent/`.)*

---

## Architecture

```mermaid
flowchart LR
    U[Voice / CLI / Dashboard] --> R["Instant Grammar + Multilingual Router\n(EN / HI / Hinglish)"]
    R --> V["Central Policy & Permission Gate"]
    V --> M["Mission Engine & Verified Pre-Plans"]
    M --> B["Multi-Brain Router\n(Groq -> Gemini -> OpenRouter -> Ollama)"]
    M --> T["COM UIA / WinRT OCR · WGC v3 · Files · Browser · Office · MCP"]
    T --> VE["Verifier, Undo, Redaction & Correlated SQLite Trace"]
    V -. Risky / Irreversible Action .-> G["Hash-Bound Human Approval Gate"]
    C[External MCP Clients] -. stdio JSON-RPC .-> D["aero-desktop MCP Server"]
    D --> V
```

---

## Optional Setup & Personalization

### Install Profiles

| Profile | Command | Adds |
| --- | --- | --- |
| **Core** | `.\install.ps1` | CLI, Mission Engine, COM UIA / WinRT OCR, MCP servers, `aero connect`, SQLite memory, `mss` fallback |
| **Office** | `.\install.ps1 -WithOffice` | `python-docx`, `python-pptx`, `openpyxl`, `pypdf` |
| **Native WGC** | `.\install.ps1 -WithWgc` | Builds `.NET 8` `AeroCaptureBridge.exe` (falls back to `mss` if SDK absent) |
| **PDF OCR** | `.\install.ps1 -WithOcr` | `pymupdf`, `pytesseract` (uses `tesseract.exe` on `PATH`) |
| **Portable Zip** | `.\scripts\build_portable_windows.ps1` | Zero-Git, zero-Python core Windows bundle (embeddable Python `3.12.9`) |

### Optional API Keys or 100% Offline Ollama

- **100% offline:** install [Ollama](https://ollama.com/) and run `ollama pull qwen2.5:1.5b` (lightweight 986 MB model verified on 4 GB VRAM) or `qwen3.5:2b`.
- **Free-tier cloud routing:** launch `aero` and run `/keys` (or `aero brain vault-status` / `aero brain byo list`) to store `GROQ_API_KEY`, `GEMINI_API_KEY`, or `OPENROUTER_API_KEY` securely.
- **Personalize (`%USERPROFILE%\.aero\user.json`):** set `user_name`, `wake_phrase`, `wake_aliases`, `chrome_profile`, or `extra_media_dirs` (defaults work out of the box).
- **Optional local Whisper pre-wake server:** copy `Aero.example.cmd` to `%USERPROFILE%\.aero\Aero.cmd` and point `WHISPER_SERVER_BIN` / `WHISPER_MODEL` to your `whisper.cpp` binaries.

### Connect Coding Agents (`aero connect`)

```powershell
aero connect status                  # Read-only check across 5 IDEs
aero connect claude-code             # Preview ~/.claude.json (add --apply to write w/ backup)
aero connect cursor                  # Preview ~/.cursor/mcp.json
aero connect antigravity             # Preview ~/.gemini/config/mcp_config.json
aero connect codex                   # Preview TOML config
aero connect opencode                # Preview ~/.config/opencode/opencode.json
```

*(Pass `"--name-style", "underscore"` for hosts requiring `[a-zA-Z0-9_-]` tool names.)*

---

## Safety Guarantees & Honest Limitations

### Built-in Guardrails
- **No auto-send messages/emails & no auto-submit job applications** (draft-only / manual confirm).
- **No silent password/OTP logging:** spoken secrets (including Hindi/Hinglish word order like `"mera otp 482910 hai"`), window titles, and metrics dicts are scrubbed via `redaction.redact_obj()`; `IsPassword` elements are hard-blocked before reading `Name` or `Value`.
- **Hash-bound single-use approvals:** dashboard and CLI approvals bind `params_sha256` to `skill` + canonical params.
- **Loopback-only local UIs:** `127.0.0.1:8787` (`X-Aero-Token`) and `127.0.0.1:8788` (`X-Aero-CSRF`).
- **Emergency stop:** press `Esc` twice (or say `"Aero stop"`).

### Current Limitations
- **Active development:** not every feature is live-hardware verified; see `Status & Versioning` below.
- **Cloud live video streaming is unavailable** (local capture only).
- **Windows-first:** UIA, COM, WGC, and PDH VRAM probes target Windows 10/11 (macOS `SCKStreamBackend` is mock-tested on Windows only).
- **Pending media / packs:** no bundled offline `hi-IN` neural TTS or WinRT `hi-IN`/Tesseract `hin` OCR packs yet; real-audio Hindi/Hinglish WAV eval dataset and full 105-task live GUI AeroBench remain untested.
- **Legacy PowerShell UIA fallback:** prefer `AERO_UIA_BACKEND=auto|com` (legacy .NET 4 PS client mislabels WinForms controls and can expose masked text).

---

## Testing & Verification

```powershell
$env:PYTHONUTF8 = "1"
$env:AERO_USER_CONFIG = Join-Path $env:TEMP "aero-ci-user.json"

python -m local_agent.cli replay --json
python -m local_agent.eval_suite --json
python -m bench.aerobench_runner --mode offline
python -m bench.voice_eval --self-test
python -m unittest discover -s local_agent -p "test_*.py" -v
```

---

## Status & Versioning

Version identifiers are reported verbatim rather than collapsed into a single claim:

| Component | Declared Version | Source |
| --- | --- | --- |
| **CLI & Command Center UI** | `3.0` | `local_agent/terminal_ui.py` (`AERO_CLI_VERSION`) |
| **Unified `aero-desktop` MCP Server** | `3.0.0-phase2` | `local_agent/mcp_desktop_server.py` (`SERVER_VERSION`) |
| **Native WGC Capture Bridge** | `3.0.0` (`ipc_version=2` default, `3` negotiated) | `native/AeroCaptureBridge` |
| **Python Package / Latest Git Tag** | `1.0.0` (`v1.0.0`) | `pyproject.toml`, `local_agent/version.py`, `CHANGELOG.md` |
| **Core Platform Helpers** | `1.0.0` | `aero_core/__init__.py` |

Aligning `pyproject.toml` and cutting a new Git tag (`v3.0.0`) awaits final release sign-off.

---

## Contributing & Links

- [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md) · [CHANGELOG.md](CHANGELOG.md) · [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) · [NOTICE](NOTICE)
- Docs: [docs/AEROBENCH.md](docs/AEROBENCH.md) · [docs/ROADMAP_FEATURES.md](docs/ROADMAP_FEATURES.md) · [llms.txt](llms.txt)
- Live site: [himanshugupta2024.github.io/aero](https://himanshugupta2024.github.io/aero/) · Issues: [GitHub Issues](https://github.com/Himanshugupta2024/aero/issues)

Released under the [MIT License](LICENSE).
