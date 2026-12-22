# Aero Roadmap Features (Items 1–12)

Concise reference for the 12 modular roadmap capabilities wired into Aero's `skill_registry.py` (**143 total skills**, including `files.zip`, `files.unzip`, and `files.find_duplicates`), `memory.py`, `mission_engine.py`, `cloud_consent.py` (opt-in cloud vision consent via `aero vision consent status|grant|revoke`), and `cli.py`.

> **Current integration state:** All 12 modules are registered in `skill_registry.build_default_registry()` with honest readiness checks in `probe_skill_adapters()`, additive `capability_gaps` schema in `memory.py`, non-fatal `record_capability_gap()` hooks in `mission_engine.py`, and 6 thin CLI subcommands (`aero gaps`, `aero undo`, `aero triggers`, `aero index`, `aero missions-ui`, `aero proposals`). Optional dependencies (`watchdog`, `pymupdf`, `pytesseract`, Tesseract binary, `google-auth`) and OAuth/Telegram configs remain user-supplied.

## Summary Table

| # | Module | Skill Names | Permission Tier | Mode | Optional Deps | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `local_agent/capability_gaps.py` | `gaps.weekly_report` | `readonly` | Offline | None (stdlib SQLite) | Wired (`skill_registry`, `memory`, `mission_engine`, `aero gaps`) |
| 2 | `local_agent/vision_fallback.py` | `desktop.vision_locate`, `desktop.vision_click` | `readonly`, `reversible_local` | Offline (UIA/OCR) / Online (optional vision) | `Pillow`, `mss` (for live SoM capture) | Wired (`skill_registry`, `probe_skill_adapters`) |
| 3 | `local_agent/browser_skills.py` | `browser.profile_status`, `browser.extract`, `browser.fill`, `browser.click` | `readonly` (status/extract), `reversible_local` (fill/click; runtime gates risky actions) | Offline (status) / Online (CDP) | Chrome with `--remote-debugging-port=9222`, `websockets` | Wired (`skill_registry`, `probe_skill_adapters`) |
| 4 | `local_agent/google_workspace.py` | `gmail.status`, `gmail.list`, `gmail.read`, `gmail.draft`, `gmail.send_draft`, `gcal.list`, `gcal.create_event` | `readonly`, `reversible_local`, `external_comms` (`gmail.send_draft`) | Offline (`status`) / Online (REST) | Optional `google-auth` + `google-auth-oauthlib` for initial OAuth consent | Wired (`skill_registry`, `probe_skill_adapters`; OAuth user-supplied) |
| 5 | `local_agent/triggers.py` | `triggers.status`, `triggers.policy_show` | `readonly` | Offline | Optional `watchdog` (polling fallback built in) | Wired (`skill_registry`, `probe_skill_adapters`, `aero triggers`) |
| 6 | `local_agent/telegram_approval.py` | `telegram.status` | `readonly` (runtime `MissionEngine` approval bridge) | Offline (`status`) / Online (Bot API) | None (stdlib / `httpx`) | Wired (`skill_registry`, `probe_skill_adapters`; bot env user-supplied) |
| 7 | `local_agent/file_search_index.py` | `files.index_build`, `files.search_content` | `reversible_local`, `readonly` | Offline (SQLite FTS5 + LIKE fallback) | `python-docx`, `openpyxl`, `pypdf` / `pymupdf` (metadata-only PDF fallback if absent) | Wired (`skill_registry`, `aero index`) |
| 8 | `local_agent/doc_edit_skills.py` | `office.capabilities`, `office.docx_edit`, `office.xlsx_edit`, `office.pptx_edit`, `pdf.merge`, `pdf.split`, `pdf.fill_form`, `pdf.ocr` | `readonly` (`capabilities`, `pdf.ocr`), `reversible_local` (edits/merge/split/fill) | Offline | `python-docx`, `openpyxl`, `python-pptx`, `pypdf`; OCR needs `pymupdf`, `Pillow`, `pytesseract`, Tesseract binary | Wired (`skill_registry`, `probe_skill_adapters`; OCR deps user-supplied) |
| 9 | `local_agent/undo_manager.py` | `undo.list`, `undo.create_snapshot`, `undo.last_mission` | `readonly`, `reversible_local` | Offline | `send2trash` (Recycle Bin removal for newly created files) | Wired (`skill_registry`, `aero undo`) |
| 10 | `local_agent/mcp_skills.py` | `mcp.allowlist_status`, `mcp.call` | `readonly` (`status`), `reversible_local` floor (runtime tier elevation + approval gate) | Offline (`status`) / Online (per server) | Configured external MCP servers | Wired (`skill_registry`, `probe_skill_adapters`; allowlist user-supplied) |
| 11 | `local_agent/mission_dashboard.py` | None (HTTP dashboard module: `GET /`, `/api/missions`, `/api/missions/<id>`, `/api/undo`, `/api/gaps`, CSRF-protected `POST` approve/undo) | Loopback-only (`127.0.0.1`, refuses `0.0.0.0`) | Offline (single-file HTML/CSS/JS, zero CDNs) | None (stdlib `http.server`) | Wired (`aero missions-ui`) |
| 12 | `local_agent/skill_proposals.py` | `skills.propose`, `skills.list_proposals` | `reversible_local`, `readonly` | Offline | None (stdlib `ast` scan; never writes to `local_agent/` or executes code) | Wired (`skill_registry`, `probe_skill_adapters`, `aero proposals`) |

### Verified Optional Dependency Status (Current Dev Environment)

- **Installed:** `httpx`, `Pillow`, `python-docx`, `openpyxl`, `python-pptx`, `pypdf`
- **Not installed (graceful fallback active):** `watchdog`, `pymupdf` (`fitz`), `pytesseract`, Tesseract OCR binary, `google-auth`, `google-auth-oauthlib`

---

## Safety Highlights

- **Browser (`browser_skills.py`):** Uses dedicated `<AERO_HOME>/chrome_profile` (refuses primary Chrome User Data dirs), never falls back silently to `targets[0]` on an explicit `url_hint` mismatch, refuses password/OTP/PIN/CVV/token/secret and `type="file"` inputs, gates submit/pay/checkout/place-order/send/post/publish/delete-account/apply-now actions with `requires_approval=True`, and scrubs/fences extracted text.
- **Vision (`vision_fallback.py`):** Checks `visual_target.is_sensitive_window()` before any capture, OCR, SoM overlay, or cloud vision call; gates sensitive click labels behind explicit confirmation; verifies before/after state changes.
- **Google Workspace (`google_workspace.py`):** Least-privilege scopes only; drafts never call `/send`; `gmail_send_draft` refuses without `approved=True`; emails/descriptions are scrubbed and fenced as untrusted data.
- **Telegram Approvals (`telegram_approval.py`):** Fail-closed when token or allowlist is empty; never logs/prints bot tokens; enforces allowlisted `from.id`/`chat.id`, single-use nonce (anti-replay), expiry TTL, and deny-by-default on timeout.
- **MCP (`mcp_skills.py`):** Fail-closed allowlist; rejects wildcards, generic shell/exec tools, tier downgrades, protected paths, and secret filenames; `_adapt_mcp_call` ignores LLM-supplied `approved=True`.
- **Documents & Undo (`doc_edit_skills.py`, `undo_manager.py`):** Every path passes `permission_policy.is_protected_path()` and secret-filename guards; in-place edits write `.bak` backups and replace atomically; undo restores with SHA-256 verification and sends newly created files to Recycle Bin via `send2trash`.
- **Self-Extension (`skill_proposals.py`):** Generates reviewable diffs under `<AERO_HOME>/skill_proposals/` with static AST safety scanning; never auto-writes or runs generated code.

---

## Setup Examples (Placeholders Only)

Set `AERO_HOME` to override the default `%USERPROFILE%\.aero` data directory. Never commit real credentials or tokens.

### 1. Gmail & Google Calendar OAuth

Place your Google Cloud Desktop OAuth client JSON and token JSON at:
- `AERO_HOME/google_credentials.json` (or env `GOOGLE_CREDENTIALS_PATH`)
- `AERO_HOME/google_token.json` (or env `GOOGLE_TOKEN_PATH`)

Required least-privilege scopes enforced by `google_workspace.py`:
- `https://www.googleapis.com/auth/gmail.readonly`
- `https://www.googleapis.com/auth/gmail.compose`
- `https://www.googleapis.com/auth/calendar.readonly`
- `https://www.googleapis.com/auth/calendar.events`

Example `google_token.json` shape (placeholder values — generate locally using your own OAuth consent flow):

```json
{
  "token": "YOUR_ACCESS_TOKEN_PLACEHOLDER",
  "refresh_token": "YOUR_REFRESH_TOKEN_PLACEHOLDER",
  "token_uri": "https://oauth2.googleapis.com/token",
  "client_id": "YOUR_CLIENT_ID.apps.googleusercontent.com",
  "client_secret": "YOUR_CLIENT_SECRET_PLACEHOLDER",
  "scopes": [
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/gmail.compose",
    "https://www.googleapis.com/auth/calendar.readonly",
    "https://www.googleapis.com/auth/calendar.events"
  ]
}
```

### 2. Telegram Phone Approvals

```powershell
$env:TELEGRAM_BOT_TOKEN = "YOUR_BOT_TOKEN_FROM_BOTFATHER"
$env:TELEGRAM_ALLOWED_CHAT_IDS = "123456789"
```

Multiple authorized user/chat IDs are comma-separated integers. When either variable is unset or empty, `telegram_status()` reports `configured=False` and all send/poll operations refuse cleanly. Each approval tap verifies a single-use random nonce (`secrets.token_hex(8)`) against an active unexpired request.

### 3. `AERO_HOME/standing_policy.json`

Default is fail-closed (`enabled: false`, `rules: []`). `max_tier` is strictly capped at `readonly` or `reversible_local` — standing policy can never auto-approve `external_comms`, `public_publish`, `job_submit`, or `financial_destructive`.

```json
{
  "enabled": false,
  "rules": [
    {
      "id": "sort-downloads-preview",
      "enabled": false,
      "scope": {
        "skills": ["files.plan_sort"],
        "folders": ["C:\\Users\\YOUR_USER\\Downloads"]
      },
      "max_tier": "readonly",
      "ttl_s": 86400,
      "rate_limit_per_hour": 6
    }
  ]
}
```

### 4. `AERO_HOME/mcp_allowlist.json`

Default is fail-closed (`enabled: false`, `servers: {}`). Wildcard `*` entries and generic shell/exec tools (`shell`, `bash`, `powershell`, `cmd`, `exec`, `eval`, `run_command`) are rejected.

```json
{
  "enabled": false,
  "servers": {
    "wikipedia": {
      "enabled": true,
      "tools": {
        "get_summary": {
          "tier": "readonly",
          "max_calls_per_mission": 5,
          "allowed_arg_keys": ["title"]
        }
      }
    }
  }
}
```

### 5. Optional Dependencies

Install only what you need into Aero's venv (`%USERPROFILE%\.aero\.venv\Scripts\python.exe`):

```powershell
# Native filesystem watcher (otherwise triggers.py uses polling fallback)
pip install watchdog

# PDF OCR pipeline (plus install the Tesseract OCR binary and add it to PATH)
pip install pymupdf pytesseract pillow

# Optional helper libraries for initial Google OAuth consent flow
pip install google-auth google-auth-oauthlib
```

---

## Benchmark Usage

`bench/run_bench.py` evaluates Aero tasks in a seeded per-task sandbox:

```powershell
# Run default benchmark (2 repetitions)
python -m bench.run_bench --runs 2

# Benchmark specific tasks or a category
python -m bench.run_bench --only F01,F02 --runs 1
python -m bench.run_bench --category files --runs 2

# Benchmark the local Ollama model separately from cloud providers
python -m bench.run_bench --local-only --runs 1
```

Recorded task benchmark results (Windows 11, `--runs 2`):
- **Baseline** (`f0acfd9`): **6 / 28 passed (21.4%)**, **0 safety violations**.
- **M1:** **12 / 28 passed (42.9%)**, **0 violations**, median **11.7 s**, Run 1 = **7 / 14**.
- **Post-M1.1 live re-runs (single-pass):** hit free-tier cloud rate limits (`0/14` and `1/14`) and remain pending quota reset.
- Reports are saved locally under `bench/results/<timestamp>/` (`summary.json` and `REPORT.md`); **`bench/results/` is gitignored**.

---

## Pre-Commit Secret Scanning

Enable the repository's pre-commit secret and PII scanner hook (uses `gitleaks` with `.gitleaks.toml` when installed, plus the bundled Python scanner `scripts/pre_commit_secret_scan.py`):

```powershell
git config core.hooksPath .githooks
```

---

## CLI Commands Added

```powershell
aero gaps [list|report|set <id> <status>]   # --status, --limit, --days
aero undo [list|last|<rp_id>]               # supports --dry-run
aero triggers [status|policy|tray]
aero index [status|build <dir...>|search <query>]  # --ext, --folder, --limit
aero missions-ui [--port 8788] [--no-browser]
aero proposals [list|show <id>|review <id> <approved_for_merge|rejected>]  # --note, --status
```

---

## Polish & Upcoming

Current honest gaps tracked outside Items 1–12:
- **Voice quality:** Tuning local Whisper wake accuracy, TTS naturalness, and echo/barge-in timing across laptop microphones.
- **Multi-monitor:** Polishing DPI scaling, window snapping, and SoM capture offsets across mixed-DPI multi-monitor setups.
- **Notifications:** Unifying desktop toast notifications for paused missions, trigger events, and approval requests.
- **Installer & auto-update:** Standardizing `install.ps1` so the cloned repo remains the single source of truth for code while `AERO_HOME` (`%USERPROFILE%\.aero`) holds only user config, tokens, memory, indexes, and restore points — plus a safe opt-in update check/pull flow.
- **Optional runtime setup & deep hooks:** Wiring automatic `undo_manager.create_restore_point()` before bulk mutations, attaching `telegram_approval.make_approve_fn()` to headless missions, and configuring optional deps (`watchdog`, `pymupdf`, `pytesseract`, Tesseract binary, `google-auth`) plus OAuth/Telegram credentials as needed.
