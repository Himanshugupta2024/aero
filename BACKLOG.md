# Aero Backlog

Unrelated bugs/improvements noted during phased work (kept out of current phase scope):

- Router: `"find Step by step all theory jobs on linkedin"` routes to `job_search` as a literal query (`ep211`); refine job-query sanity filter in a routing pass.
- Router: `"antigravita"` typo fails `_match_ide_inspect` (`FL-8`).
- Security: rotate OpenRouter API key in `%USERPROFILE%\.aero\.env` if not already rotated, then remove `%USERPROFILE%\.aero\*.bak` after verifying live runtime stability.
- MCP: restart any host-managed `mcp_server` process so it spawns from the repo root instead of pre-migration bytecode.
- Relay / Clipboard: verify whether clipboard save/restore preserves non-text formats (images, files, HTML/RTF) before ever enabling `allow_clipboard_copy=True` in `ide_relay.py`.
- ~~Screen capture: replace deprecated `mss.mss()` with `mss.MSS()` in `local_agent/screen_find.py`~~ — **done** (`screen_find.create_mss()`, `WP-03`/`WP-09`).
- Config: `local_agent/brain.py` `DEFAULT_HOME_DIR` ignores the `AERO_HOME` environment variable.
- Screen capture: `screen_find.uia_password_rects()` returns `[]` on bridge error rather than distinguishing an error from zero password fields.
