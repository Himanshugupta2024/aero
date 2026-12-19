# Changelog

All notable changes to **Aero** are documented in this file.

## [1.0.0] — 2026-12-19

### Added
- **Config-driven open-source personalization (`local_agent/user_config.py`):** Neutral default wake phrase (`Hey Aero`), customizable via `~/.aero/user.json` (`user_name`, `wake_phrase`, `wake_aliases`, `chrome_profile`, `extra_media_dirs`).
- **Mission Engine integration:** `aero task` CLI (`list`, `status`, `pause`, `resume`, `cancel`, `approve`, `report`, `skills --live`), persistent task state, idempotency ledger, and `ExecutionBudget`.
- **Screen Context & Intent Validation (P0–P6):** `screen_context.py` with `is_sensitive_window()` before any cloud screenshot/OCR, untrusted screen-text fencing, non-executable `ask_user` validation, paused clarification continuity, and transparent candidate-profile default city for job searches.
- **Intelligent Resource Manager (`resources.py`):** RAM, Windows commit, per-PID PDH GPU VRAM checks, Ollama `/api/ps` verification & reuse, preventing duplicate loads on 4 GB VRAM laptops.
- **Offline Trace Replay (`trace_replay.py`):** `aero replay --json` replays sanitized historical failure traces with zero desktop side effects.
- **Loopback-only Dashboard (`dashboard.py`):** Bound strictly to `127.0.0.1:8787` with `Host` + `X-Aero-Token` authentication and secret scrubbing.
- **Calendar & Job Tracker (`calendar_ops.py`, `job_assistant.py`):** SQLite calendar events, application tracker, follow-up merging into morning briefings.
- **Open-source scaffolding:** `LICENSE` (MIT), `pyproject.toml`, `user.example.json`, `Aero.example.cmd`, `install.ps1`, `.github/workflows/ci.yml`, issue/PR templates, `CONTRIBUTING.md`, `SECURITY.md`, and hero banner.

### Fixed
- Prevented bare `"Aero"` from triggering wake word so app/exit commands (e.g., `"aero band karo"`) route cleanly.
- Fixed GitHub Actions CI YAML (`runner.temp` context scope, Office dependency install for full test coverage).
- Added Devanagari transliteration entries (`हे`, `ओके`, `वर्क`) and generalized `briefing.py` Hindi morning greeting through `user_config`.
- Excluded phantom `Windows WDM-KS` Bluetooth endpoints in `mic_config.py`.
- Replaced hardcoded personal paths/names across `app_index.py`, `brain.py`, `briefing.py`, `executor.py`, `media_agent.py`, `mic_config.py`, `router.py`, `runner.py`, `skill_registry.py`, `Aero.cmd`, and `bin/aero.cmd`.

## [0.4.0]
- Safe self-learning (failure & habit learning with review/approval gates), Chrome CDP `goal_task`, media-tab choice prompt, email drafter, job shortlist, context fixes.

## [0.3.0]
- Google News RSS, global Push-to-Talk & Double-Space toggle, UI element numbering, window reuse, Office/PDF helpers, and Hinglish routing catalog.
