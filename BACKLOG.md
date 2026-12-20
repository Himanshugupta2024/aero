# Aero Backlog

Unrelated bugs/improvements noted during phased work (kept out of current phase scope):

- Router: `"find Step by step all theory jobs on linkedin"` routes to `job_search` as a literal query (`ep211`); refine job-query sanity filter in a routing pass.
- Router: `"antigravita"` typo fails `_match_ide_inspect` (`FL-8`).
- Security: rotate OpenRouter API key in `C:\Users\User\.aero\.env` if not already rotated, then remove `C:\Users\User\.aero\*.bak` after verifying live runtime stability.
- MCP: restart any host-managed `mcp_server` process so it spawns from `D:\aero-public` instead of pre-migration bytecode.
- Relay / Clipboard: verify whether clipboard save/restore preserves non-text formats (images, files, HTML/RTF) before ever enabling `allow_clipboard_copy=True` in `ide_relay.py`.
- Screen capture: replace deprecated `mss.mss()` with `mss.MSS()` in `local_agent/screen_find.py` (observed `DeprecationWarning` during test runs; kept out of Phase B scope).
