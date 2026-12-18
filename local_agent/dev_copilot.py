"""Read-only repo inspection and error-explanation Copilot for Aero Phase 9.3 (Pillar B)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from .brain import AeroBrain, scrub_secrets

_BLOCKED_SEGMENTS = frozenset({".ssh", ".aws", ".gnupg", "appdata"})
_MAX_ERROR_CHARS = 6000
_CREATION_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _is_safe_repo_path(path: Path) -> bool:
    try:
        resolved = path.resolve(strict=False)
    except Exception:
        return False
    parts_low = {p.lower() for p in resolved.parts}
    if parts_low & _BLOCKED_SEGMENTS:
        return False
    if resolved.name.lower() in {".env", "id_rsa"} or resolved.suffix.lower() in {".pem", ".key", ".pfx"}:
        return False
    # Block ~/.aero itself so secrets are never inspected as a repo.
    aero_home = (Path.home() / ".aero").resolve(strict=False)
    if resolved == aero_home or aero_home in resolved.parents:
        return False
    return True


def inspect_repo(repo_path: Path | str | None = None, *, timeout_s: float = 4.0) -> dict[str, Any]:
    """Read-only git status + last 5 commits (no shell, never mutates repo)."""
    target = Path(repo_path) if repo_path else Path.cwd()
    if not _is_safe_repo_path(target):
        return {"ok": False, "error": f"Refused protected path: {target}"}
    if not target.is_dir():
        return {"ok": False, "error": f"Directory not found: {target}"}
    try:
        st = subprocess.run(
            ["git", "-C", str(target), "status", "--short", "--branch"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            creationflags=_CREATION_FLAGS,
        )
        if st.returncode != 0:
            return {"ok": False, "error": (st.stderr or "Not a git repository.").strip()[:200]}
        lg = subprocess.run(
            ["git", "-C", str(target), "log", "-5", "--oneline"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            creationflags=_CREATION_FLAGS,
        )
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:200]}

    st_lines = [ln for ln in (st.stdout or "").splitlines() if ln.strip()]
    branch = st_lines[0].removeprefix("## ").strip() if st_lines else ""
    changes = st_lines[1:] if len(st_lines) > 1 else []
    commits = [ln.strip() for ln in (lg.stdout or "").splitlines() if ln.strip()]
    return {
        "ok": True,
        "path": str(target.resolve(strict=False)),
        "branch": branch,
        "dirty_count": len(changes),
        "changes": changes[:20],
        "recent_commits": commits,
    }


def explain_error(
    error_text: str,
    *,
    brain: AeroBrain | None = None,
    repo_path: Path | str | None = None,
    lang: str = "hinglish",
) -> dict[str, Any]:
    """Scrub secrets, tail-truncate stack trace to 6 KB, add optional git context, and ask AI for root cause + safe fixes."""
    raw = (error_text or "").strip()
    if not raw:
        return {"ok": False, "error": "Missing error text to explain."}
    br = brain or AeroBrain()
    scrubbed = scrub_secrets(raw, br._active_secrets())
    truncated = len(scrubbed) > _MAX_ERROR_CHARS
    tail = scrubbed[-_MAX_ERROR_CHARS:] if truncated else scrubbed

    repo_info: dict[str, Any] | None = None
    ctx_lines = [f"Error output (tail {len(tail)} chars):\n{tail}"]
    if repo_path:
        ri = inspect_repo(repo_path)
        if ri.get("ok"):
            repo_info = ri
            ctx_lines.append(
                f"Git context: branch={ri['branch']}, dirty_files={ri['dirty_count']}, "
                f"last_commit={ri['recent_commits'][0] if ri['recent_commits'] else 'none'}"
            )
            if ri["dirty_count"]:
                ctx_lines.append("Warning: working tree has uncommitted changes.")

    lang_hint = {
        "hi": "Reply concisely in Hindi (Devanagari). Keep code/commands in English.",
        "hinglish": "Reply concisely in Hinglish (Roman script). Keep code/commands in English.",
        "en": "Reply concisely in clear English.",
    }.get((lang or "hinglish").lower(), "Reply concisely in clear English.")
    system = (
        "You are Aero Dev Copilot (strictly read-only advisor). "
        "Give: 1) Root cause (1-2 lines), 2) Ranked fix steps, 3) Optional safe verification command. "
        "Never ask the user to disable security checks. " + lang_hint
    )
    rep = br.ask_text("\n\n".join(ctx_lines), system=system, max_tokens=450, timeout_s=18.0)
    if not rep.ok:
        return {"ok": False, "error": scrub_secrets(rep.error or "AI backend unavailable.", br._active_secrets())}
    return {
        "ok": True,
        "truncated": truncated,
        "provider": rep.provider,
        "model": rep.model,
        "repo": repo_info,
        "explanation": scrub_secrets(rep.text, br._active_secrets()),
    }
