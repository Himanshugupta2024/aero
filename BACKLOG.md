# Aero Backlog

Unrelated bugs/improvements noted during phased work (kept out of current phase scope):

- ~~Router: `"find Step by step all theory jobs on linkedin"` routes to `job_search` as a literal query (`ep211`); refine job-query sanity filter in a routing pass.~~ — **done** (`_match_job_search` now asks for job role on conversational filler phrases like `"step by step"` / `"all theory"`).
- ~~Router: `"antigravita"` typo fails `_match_ide_inspect` (`FL-8`).~~ — **done** (`_match_ide_inspect` and `_IDE_RELAY_AG_RE` match `antigravit(?:y|a)`).
- Security: rotate OpenRouter API key in `%USERPROFILE%\.aero\.env` if not already rotated, then remove `%USERPROFILE%\.aero\*.bak` after verifying live runtime stability.
- MCP: restart any host-managed `mcp_server` process so it spawns from the repo root instead of pre-migration bytecode.
- Relay / Clipboard: verify whether clipboard save/restore preserves non-text formats (images, files, HTML/RTF) before ever enabling `allow_clipboard_copy=True` in `ide_relay.py`.
- ~~Screen capture: replace deprecated `mss.mss()` with `mss.MSS()` in `local_agent/screen_find.py`~~ — **done** (`screen_find.create_mss()`, `WP-03`/`WP-09`).
- ~~Config: `local_agent/brain.py` `DEFAULT_HOME_DIR` ignores the `AERO_HOME` environment variable.~~ — **done** (`brain.get_home_dir()` and `wake_engine._resolve_home_dir()` both honor `AERO_HOME`).
- ~~Screen capture: `screen_find.uia_password_rects()` returns `[]` on bridge error rather than distinguishing an error from zero password fields.~~ — **done** (`screen_find.uia_password_rects_checked()` returns `(rects, ok, err)` and `live_capture._fetch_password_rects()` now fails closed to `None` on error).
- Security (follow-up): legacy PowerShell `UIAutomationClient` fallback misreports WinForms `Button`/`TextBox(UseSystemPasswordChar)` as `Pane` and leaks masked text — prefer `CUIAutomation8` (`AERO_UIA_BACKEND=auto|com`) and note the legacy PS limitation when falling back.
