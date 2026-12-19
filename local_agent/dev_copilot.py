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


def summarize_recent_changes(
    repo_path: Path | str | None = None,
    *,
    lang: str = "en",
    timeout_s: float = 4.0,
) -> dict[str, Any]:
    """Read-only git status, diff --stat, and recent commits summary (reuses inspect_repo, no shell)."""
    info = inspect_repo(repo_path, timeout_s=timeout_s)
    if not info.get("ok"):
        return info
    target = Path(str(info["path"]))
    diff_stat = ""
    try:
        dp = subprocess.run(
            ["git", "-C", str(target), "diff", "--stat"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            creationflags=_CREATION_FLAGS,
        )
        if dp.returncode == 0:
            diff_stat = scrub_secrets((dp.stdout or "").strip())[-1200:]
    except Exception:
        diff_stat = ""
    branch = str(info.get("branch") or "")
    dirty = int(info.get("dirty_count") or 0)
    commits = [scrub_secrets(str(c)) for c in (info.get("recent_commits") or [])[:5]]
    changes = [scrub_secrets(str(c)) for c in (info.get("changes") or [])[:8]]
    last_commit = commits[0] if commits else "none"
    diff_tail = diff_stat.splitlines()[-1].strip() if diff_stat else ""
    if lang == "hi":
        msg = f"ब्रांच {branch}: {dirty} अनकमिटेड बदलाव।"
        if diff_tail:
            msg += f" {diff_tail}."
        msg += f" पिछला कमिट: {last_commit}."
    elif lang == "hinglish":
        msg = f"Branch {branch}: {dirty} uncommitted changes."
        if diff_tail:
            msg += f" {diff_tail}."
        msg += f" Last commit: {last_commit}."
    else:
        msg = f"Branch {branch}: {dirty} uncommitted change(s)."
        if diff_tail:
            msg += f" {diff_tail}."
        msg += f" Latest commit: {last_commit}."
    return {
        **info,
        "diff_stat": diff_stat,
        "changes": changes,
        "recent_commits": commits,
        "summary": scrub_secrets(msg),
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


import re as _re
import shutil as _shutil
import time as _time

_CHECK_PRESETS: dict[str, tuple[str, ...]] = {
    "status": ("git", "status", "--short", "--branch"),
    "diff": ("git", "diff", "--stat"),
    "pytest": ("pytest", "-q"),
    "unittest": ("python", "-m", "unittest"),
    "npm_test": ("npm", "test", "--", "--watchAll=false"),
}

_ERR_LOC_PATTERNS = (
    _re.compile(r'File\s+"([^"]+)",\s+line\s+(\d+)'),
    _re.compile(r"([A-Za-z]:\\[^\s:()]+\.(?:py|ts|tsx|js|jsx|go|rs|java)):(\d+)(?::\d+)?"),
    _re.compile(r"([A-Za-z0-9_./\\-]+\.(?:py|ts|tsx|js|jsx|go|rs|java)):(\d+)(?::\d+)?"),
)


def set_active_project(memory: Any, name: str, path: Path | str) -> dict[str, Any]:
    """Save/switch active coding project inside existing memory.sqlite projects & facts tables."""
    clean_name = " ".join((name or "").lower().split()).strip()[:60]
    if not clean_name:
        return {"ok": False, "error": "Missing project name."}
    p = Path(path).resolve(strict=False)
    if not _is_safe_repo_path(p):
        return {"ok": False, "error": f"Refused protected path: {p}"}
    if not p.is_dir():
        return {"ok": False, "error": f"Directory not found: {p}"}
    now = _time.time()
    try:
        with memory._lock:
            with memory._db() as conn:
                conn.execute(
                    "INSERT INTO projects(name, path, summary, last_task, next_step, decisions, failures, updated_ts) "
                    "VALUES(?, ?, '', '', '', '[]', '[]', ?) "
                    "ON CONFLICT(name) DO UPDATE SET path=excluded.path, updated_ts=excluded.updated_ts",
                    (clean_name, str(p), now),
                )
        memory.remember_fact("active_project", clean_name, category="pref")
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:180]}
    return {"ok": True, "name": clean_name, "path": str(p)}


def list_projects(memory: Any) -> list[dict[str, str]]:
    """List saved projects from memory.sqlite newest first."""
    try:
        with memory._lock:
            with memory._db() as conn:
                rows = conn.execute(
                    "SELECT name, path, summary, updated_ts FROM projects ORDER BY updated_ts DESC LIMIT 25"
                ).fetchall()
        return [{"name": str(r[0]), "path": str(r[1]), "summary": str(r[2])} for r in rows]
    except Exception:
        return []


def get_active_project(memory: Any) -> dict[str, str] | None:
    """Return active project dict {name, path} if set and safe."""
    active_name = ""
    try:
        recalled = memory.recall_fact("active_project")
        if recalled and recalled[0] == "active_project":
            active_name = str(recalled[1] or "").strip().lower()
    except Exception:
        active_name = ""
    projs = list_projects(memory)
    if not projs:
        return None
    if active_name:
        for pr in projs:
            if pr["name"].lower() == active_name:
                return pr
    return projs[0]


def extract_error_location(error_text: str, repo_path: Path | str | None = None) -> dict[str, Any] | None:
    """Extract the most relevant safe file:line reference from a traceback/compiler output."""
    text = error_text or ""
    base = Path(repo_path).resolve(strict=False) if repo_path else None
    candidates: list[tuple[str, int]] = []
    for pat in _ERR_LOC_PATTERNS:
        for m in pat.finditer(text):
            raw_path, line_s = m.group(1), m.group(2)
            try:
                line_n = max(1, int(line_s))
            except ValueError:
                continue
            candidates.append((raw_path, line_n))
    for raw_path, line_n in reversed(candidates):
        cand = Path(raw_path)
        if not cand.is_absolute() and base is not None:
            cand = (base / cand).resolve(strict=False)
        else:
            cand = cand.resolve(strict=False)
        if not _is_safe_repo_path(cand):
            continue
        if cand.is_file() or base is None:
            return {"path": str(cand), "line": line_n}
    return None


def open_in_vscode(path: Path | str, line: int = 1) -> dict[str, Any]:
    """Open file:line in VS Code safely without a shell."""
    p = Path(path).resolve(strict=False)
    if not _is_safe_repo_path(p):
        return {"ok": False, "error": f"Refused protected path: {p}"}
    if not p.is_file():
        return {"ok": False, "error": f"File not found: {p}"}
    code_exe = _shutil.which("code") or _shutil.which("code.cmd")
    if not code_exe:
        return {"ok": False, "error": "VS Code CLI ('code') not found in PATH."}
    ln = max(1, int(line or 1))
    try:
        subprocess.Popen([code_exe, "-g", f"{p}:{ln}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=_CREATION_FLAGS)
        return {"ok": True, "path": str(p), "line": ln}
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:180]}


def run_repo_check(repo_path: Path | str | None = None, *, preset: str = "status", timeout_s: float = 20.0) -> dict[str, Any]:
    """Run an allowlisted read-only/check command (no shell) and return scrubbed output + error location."""
    key = (preset or "status").strip().lower()
    argv = _CHECK_PRESETS.get(key)
    if not argv:
        return {"ok": False, "error": f"Unknown preset '{key}'. Allowed: {', '.join(sorted(_CHECK_PRESETS))}"}
    target = Path(repo_path).resolve(strict=False) if repo_path else Path.cwd().resolve(strict=False)
    if not _is_safe_repo_path(target):
        return {"ok": False, "error": f"Refused protected path: {target}"}
    if not target.is_dir():
        return {"ok": False, "error": f"Directory not found: {target}"}
    try:
        proc = subprocess.run(
            list(argv),
            cwd=str(target),
            capture_output=True,
            text=True,
            timeout=max(2.0, min(60.0, float(timeout_s))),
            creationflags=_CREATION_FLAGS,
        )
    except FileNotFoundError as exc:
        return {"ok": False, "preset": key, "error": f"Command unavailable: {exc}"}
    except subprocess.TimeoutExpired:
        return {"ok": False, "preset": key, "error": f"Check '{key}' timed out after {int(timeout_s)}s."}
    except Exception as exc:
        return {"ok": False, "preset": key, "error": str(exc)[:200]}

    combined = ((proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")).strip()
    scrubbed = scrub_secrets(combined)
    tail = scrubbed[-_MAX_ERROR_CHARS:] if len(scrubbed) > _MAX_ERROR_CHARS else scrubbed
    loc = extract_error_location(tail, target) if proc.returncode != 0 else None
    return {
        "ok": proc.returncode == 0,
        "preset": key,
        "exit_code": int(proc.returncode),
        "path": str(target),
        "output": tail,
        "location": loc,
    }


def draft_fix_preview(
    error_text: str,
    *,
    brain: AeroBrain | None = None,
    repo_path: Path | str | None = None,
    lang: str = "hinglish",
) -> dict[str, Any]:
    """Generate a read-only unified diff / fix preview (NEVER writes to disk)."""
    raw = (error_text or "").strip()
    if not raw:
        return {"ok": False, "error": "Missing error text."}
    br = brain or AeroBrain()
    scrubbed = scrub_secrets(raw, br._active_secrets())[-_MAX_ERROR_CHARS:]
    loc = extract_error_location(scrubbed, repo_path)
    snippet = ""
    if loc and Path(loc["path"]).is_file():
        try:
            lines = Path(loc["path"]).read_text(encoding="utf-8", errors="replace").splitlines()
            start = max(0, int(loc["line"]) - 8)
            end = min(len(lines), int(loc["line"]) + 8)
            snippet = "\n".join(f"{i+1}: {lines[i]}" for i in range(start, end))
        except Exception:
            snippet = ""
    prompt = f"Error:\n{scrubbed}"
    if snippet and loc:
        prompt += f"\n\nSource ({loc['path']} around line {loc['line']}):\n{snippet}"
    system = (
        "You are Aero Dev Copilot (strictly read-only — do not assume edits are applied). "
        "Propose a minimal unified diff preview + 1-line explanation + verification command. "
        + ("Reply explanation in Hinglish; keep diff/code in English." if lang == "hinglish" else "Keep concise and clear.")
    )
    rep = br.ask_text(prompt, system=system, max_tokens=500, timeout_s=20.0)
    if not rep.ok:
        return {"ok": False, "error": scrub_secrets(rep.error or "AI backend unavailable.", br._active_secrets())}
    return {
        "ok": True,
        "read_only": True,
        "location": loc,
        "provider": rep.provider,
        "preview": scrub_secrets(rep.text, br._active_secrets()),
    }
