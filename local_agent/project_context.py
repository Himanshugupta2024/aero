"""Bounded, secret-scrubbed active-project context capsule for Aero P4.

Reuses MemoryStore (projects, episodes, facts) and dev_copilot.inspect_repo()
with zero schema changes and zero unsafe path exposure.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .brain import scrub_secrets
from .dev_copilot import _is_safe_repo_path, inspect_repo
from .memory import MemoryStore
from .visual_target import is_sensitive_window


def _read_facts(memory: MemoryStore, limit: int = 3) -> list[tuple[str, str]]:
    try:
        if hasattr(memory, "list_facts"):
            rows = memory.list_facts()
        elif hasattr(memory, "all_facts"):
            rows = memory.all_facts()
        else:
            return []
    except Exception:
        return []
    out: list[tuple[str, str]] = []
    if isinstance(rows, dict):
        for k, v in list(rows.items())[:limit]:
            out.append((str(k), str(v)))
    elif isinstance(rows, list):
        for item in rows[:limit]:
            if isinstance(item, dict):
                out.append((str(item.get("key") or ""), str(item.get("value") or "")))
            elif isinstance(item, (tuple, list)) and len(item) >= 2:
                out.append((str(item[0]), str(item[1])))
    return [(scrub_secrets(k)[:36], scrub_secrets(v)[:80]) for k, v in out if k and v]


def build_project_context(
    project_name: str = "",
    *,
    memory: MemoryStore | None = None,
    max_chars: int = 900,
) -> dict[str, Any]:
    """Assemble a concise, secret-scrubbed context capsule for the active project."""
    mem = memory or MemoryStore()
    proj: dict[str, object] | None = None
    want = " ".join((project_name or "").split()).strip()
    if want:
        proj = mem.get_project(want)
        if proj is None:
            return {"ok": False, "error": f"Project '{want}' not found in memory."}
    else:
        rows = mem.list_projects(limit=1)
        proj = rows[0] if rows else None

    name = str(proj.get("name") or "") if proj else ""
    raw_path = str(proj.get("path") or "").strip() if proj else ""
    git_info: dict[str, Any] = {}
    safe_path = ""
    if raw_path:
        p = Path(raw_path)
        if _is_safe_repo_path(p):
            safe_path = str(p.resolve(strict=False))
            gi = inspect_repo(p)
            if gi.get("ok"):
                git_info = {
                    "branch": str(gi.get("branch") or ""),
                    "dirty_count": int(gi.get("dirty_count") or 0),
                    "recent_commits": [scrub_secrets(str(c))[:72] for c in list(gi.get("recent_commits") or [])[:3]],
                }
        else:
            git_info = {"blocked": "Refused protected path."}

    all_eps = mem.recent_episodes(limit=16)
    name_low = name.lower()
    matched_eps: list[str] = []
    last_screen = ""
    for cmd, out, app in reversed(all_eps):
        cmd_s = str(cmd or "")
        out_s = str(out or "")
        app_s = str(app or "")
        if app_s.lower() == "live_vision" or cmd_s.lower().startswith("vision:"):
            if not last_screen and name_low and name_low in f"{cmd_s} {out_s}".lower():
                if not is_sensitive_window(cmd_s):
                    last_screen = scrub_secrets(f"{cmd_s} -> {out_s}")[:90]
            continue
        hay = f"{cmd_s} {app_s}".lower()
        if (not name_low or name_low in hay or len(matched_eps) == 0) and len(matched_eps) < 2:
            matched_eps.append(scrub_secrets(f"{cmd_s} -> {out_s}")[:90])
        if len(matched_eps) >= 2 and (last_screen or not name_low):
            break

    facts = _read_facts(mem, limit=3)

    lines: list[str] = []
    if proj:
        lines.append(f"Project: {name}" + (f" ({safe_path})" if safe_path else ""))
        summary = scrub_secrets(str(proj.get("summary") or "")).strip()
        if summary:
            lines.append(f"Summary: {summary[:180]}")
        last_task = scrub_secrets(str(proj.get("last_task") or "")).strip()
        if last_task:
            lines.append(f"Last task: {last_task[:120]}")
        next_step = scrub_secrets(str(proj.get("next_step") or "")).strip()
        if next_step:
            lines.append(f"Next step: {next_step[:120]}")
    else:
        lines.append("Project: (none saved yet — run 'aero project save <name>')")

    if git_info.get("branch"):
        lines.append(f"Git: {git_info['branch']} (dirty: {git_info['dirty_count']})")
        for cm in git_info["recent_commits"][:3]:
            lines.append(f"  - {cm}")
    elif git_info.get("blocked"):
        lines.append("Git: skipped (protected path)")

    if matched_eps:
        lines.append("Recent:")
        for ep in matched_eps:
            lines.append(f"  - {ep}")

    if last_screen:
        lines.append(f"Last screen (context only): {last_screen}")

    if facts:
        lines.append("Facts: " + "; ".join(f"{k}={v}" for k, v in facts))

    cap = max(200, min(2000, int(max_chars)))
    text = "\n".join(lines).strip()
    if len(text) > cap:
        text = text[: cap - 1].rstrip() + "…"

    return {
        "ok": True,
        "project_name": name,
        "path": safe_path,
        "git": git_info,
        "checkpoint": {
            "summary": scrub_secrets(str(proj.get("summary") or ""))[:180] if proj else "",
            "last_task": scrub_secrets(str(proj.get("last_task") or ""))[:120] if proj else "",
            "next_step": scrub_secrets(str(proj.get("next_step") or ""))[:120] if proj else "",
        },
        "recent_episodes": matched_eps,
        "last_screen": last_screen,
        "facts": [{"key": k, "value": v} for k, v in facts],
        "context_text": text,
    }
