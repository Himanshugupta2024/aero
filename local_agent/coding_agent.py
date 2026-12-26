"""Permission-controlled Coding Agent extending read-only dev_copilot for Aero 3.0.

Always isolates edits onto a dedicated branch (aero/<task_id>), blocks protected files
and Aero's own security policy modules, never overwrites unrelated dirty edits, and
requires explicit approval before commit, push, or destructive operations.
"""

from __future__ import annotations

import ast
import os
import py_compile
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from aero_core.safety.procs import run_tracked

from .atomic_config import atomic_write_text
from .audit import scrub_audit_detail
from .brain import scrub_secrets
from .dev_copilot import _is_safe_repo_path, extract_error_location, inspect_repo
from .diff_guard import DEFAULT_MAX_FILES, DEFAULT_MAX_LINES, check_unified_diff
from .permission_policy import is_protected_path

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_ALLOWED_PRESETS = ("unittest", "pytest", "ruff", "flake8", "py_compile", "node_check", "tsc", "eslint", "npm_test", "sql_check")

_IDE_PROCESSES: dict[str, str] = {
    "antigravity ide.exe": "Antigravity IDE",
    "antigravity.exe": "Antigravity",
    "code.exe": "VS Code",
    "cursor.exe": "Cursor",
    "windsurf.exe": "Windsurf",
    "pycharm64.exe": "PyCharm",
}

_EXT_TO_LANG: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".jsx": "react",
    ".ts": "typescript",
    ".tsx": "react-ts",
    ".html": "html",
    ".htm": "html",
    ".css": "css",
    ".scss": "css",
    ".sql": "sql",
    ".json": "json",
}

_RISKY_PLAN_RE = __import__("re").compile(
    r"\b(?:delete|remove|rm\s+-rf|drop\s+table|truncate|uninstall|install\s+(?:major|global)|"
    r"pip\s+install|npm\s+install|pnpm\s+add|yarn\s+add|deploy|publish|push\s+--force|reset\s+--hard|"
    r"sudo|chmod|registry|credential|secret|\.env)\b",
    __import__("re").I,
)


def _git(
    repo: Path,
    args: list[str],
    *,
    timeout_s: float = 12.0,
    killswitch: Any = None,
) -> tuple[int, str, str]:
    return run_tracked(
        ["git", "-C", str(repo), *args],
        timeout=timeout_s,
        killswitch=killswitch,
    )


def check_workspace_safety(repo_path: str | Path) -> dict[str, Any]:
    """Verify repo path is safe, is a valid git work tree, and report dirty status."""
    raw = Path(repo_path)
    if not _is_safe_repo_path(raw):
        return {"ok": False, "error": f"Refused protected workspace: {raw}"}
    is_prot, why = is_protected_path(raw)
    if is_prot:
        return {"ok": False, "error": why}
    if not raw.is_dir():
        return {"ok": False, "error": f"Workspace directory not found: {raw}"}
    info = inspect_repo(raw)
    if not info.get("ok"):
        return info
    return {
        "ok": True,
        "path": str(info["path"]),
        "branch": str(info.get("branch") or ""),
        "dirty_count": int(info.get("dirty_count") or 0),
        "changes": list(info.get("changes") or []),
        "recent_commits": list(info.get("recent_commits") or []),
    }


def prepare_worktree_branch(repo_path: str | Path, task_id: str, *, dry_run: bool = False) -> dict[str, Any]:
    """Create and switch to a dedicated local branch 'aero/<task_id>' without force flags."""
    chk = check_workspace_safety(repo_path)
    if not chk.get("ok"):
        return chk
    if int(chk["dirty_count"]) > 0:
        return {
            "ok": False,
            "error": f"Workspace has {chk['dirty_count']} uncommitted change(s); refusing to overwrite or branch automatically.",
            "dirty_count": chk["dirty_count"],
        }
    safe_tid = "".join(ch for ch in (task_id or "task") if ch.isalnum() or ch in "-_")[:32] or "task"
    branch = f"aero/{safe_tid}"
    if dry_run:
        return {"ok": True, "dry_run": True, "branch": branch, "path": chk["path"]}
    repo = Path(chk["path"])
    rc, _out, err = _git(repo, ["checkout", "-b", branch])
    if rc != 0:
        # Branch may already exist when resuming — switch safely without resetting.
        rc2, _out2, err2 = _git(repo, ["checkout", branch])
        if rc2 != 0:
            return {"ok": False, "error": scrub_audit_detail(err or err2, max_chars=240)}
    return {"ok": True, "branch": branch, "path": chk["path"]}


def apply_bounded_edit(
    workspace: str | Path,
    rel_path: str,
    target: str,
    replacement: str,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Apply one exact validated text replacement inside an approved workspace."""
    chk = check_workspace_safety(workspace)
    if not chk.get("ok"):
        return chk
    ws = Path(chk["path"]).resolve(strict=False)
    cand = (ws / (rel_path or "").strip()).resolve(strict=False)
    if ws not in cand.parents:
        return {"ok": False, "error": f"Path escapes approved workspace: {rel_path}"}
    is_prot, why = is_protected_path(cand)
    if is_prot:
        return {"ok": False, "error": why}
    if not cand.is_file():
        return {"ok": False, "error": f"File not found: {rel_path}"}
    if not target:
        return {"ok": False, "error": "Empty target snippet refused."}
    try:
        orig = cand.read_text(encoding="utf-8")
    except Exception as exc:
        return {"ok": False, "error": f"Could not read file: {exc}"}
    count = orig.count(target)
    if count != 1:
        return {"ok": False, "error": f"Target matched {count} occurrence(s) in '{rel_path}' (must match exactly 1)."}
    updated = orig.replace(target, replacement, 1)
    if dry_run:
        return {"ok": True, "dry_run": True, "path": str(cand), "changed_files": [rel_path]}
    ok_w, msg_w = atomic_write_text(cand, updated, keep_backup=True)
    if not ok_w:
        return {"ok": False, "error": msg_w}
    return {"ok": True, "path": str(cand), "changed_files": [rel_path], "backup": str(cand.with_name(cand.name + ".bak"))}


def _read_diff_text(ws: Path, *, max_chars: int = 120_000) -> str:
    """Return bounded unified git diff text preserving newlines & hunk headers for diff_guard."""
    try:
        rc, out, _ = _git(ws, ["diff", "--no-color"])
        if rc != 0 or not out:
            return ""
        return scrub_secrets(out[:max_chars])
    except Exception:
        return ""


def run_project_checks(
    workspace: str | Path,
    *,
    preset: str = "unittest",
    timeout_s: float = 60.0,
    killswitch: Any = None,
) -> dict[str, Any]:
    """Run safe argument-list tests or linters inside an approved workspace (shell=False)."""
    chk = check_workspace_safety(workspace)
    if not chk.get("ok"):
        return chk
    ws = Path(chk["path"])
    kind = (preset or "unittest").strip().lower()
    if kind not in _ALLOWED_PRESETS:
        return {"ok": False, "error": f"Unsupported check preset '{preset}'. Allowed: {', '.join(_ALLOWED_PRESETS)}"}

    if kind == "unittest":
        cmd = [sys.executable, "-B", "-m", "unittest", "discover", "-s", "."]
    elif kind == "pytest":
        cmd = [sys.executable, "-B", "-m", "pytest", "-q"]
    elif kind == "py_compile":
        py_files = [str(p.relative_to(ws)) for p in sorted(ws.rglob("*.py")) if "__pycache__" not in p.parts][:40]
        if not py_files:
            return {"ok": True, "preset": kind, "tests_exit_code": 0, "branch": chk["branch"], "diff_stat": f"dirty={chk['dirty_count']}", "output": "No Python files found."}
        cmd = [sys.executable, "-B", "-m", "py_compile", *py_files]
    elif kind == "node_check":
        exe = shutil.which("node")
        if not exe:
            return {"ok": False, "error": "Node.js ('node') is not installed."}
        js_files = [str(p.relative_to(ws)) for p in sorted(ws.rglob("*.js")) if "node_modules" not in p.parts][:30]
        if not js_files:
            return {"ok": True, "preset": kind, "tests_exit_code": 0, "branch": chk["branch"], "diff_stat": f"dirty={chk['dirty_count']}", "output": "No JS files found."}
        cmd = [exe, "--check", js_files[0]]
    elif kind == "tsc":
        exe = shutil.which("tsc") or shutil.which("npx")
        if not exe:
            return {"ok": False, "error": "TypeScript compiler ('tsc'/'npx') is not installed."}
        cmd = [exe, "--noEmit"] if Path(exe).stem.lower() == "tsc" else [exe, "--no-install", "tsc", "--noEmit"]
    elif kind == "eslint":
        exe = shutil.which("eslint") or shutil.which("npx")
        if not exe:
            return {"ok": False, "error": "ESLint ('eslint'/'npx') is not installed."}
        cmd = [exe, "."] if Path(exe).stem.lower() == "eslint" else [exe, "--no-install", "eslint", "."]
    elif kind == "npm_test":
        exe = shutil.which("npm")
        if not exe:
            return {"ok": False, "error": "npm is not installed."}
        cmd = [exe, "test", "--", "--watchAll=false"]
    elif kind == "sql_check":
        import sqlite3 as _sqlite3

        sql_files = [p for p in sorted(ws.rglob("*.sql")) if "node_modules" not in p.parts][:30]
        errors: list[str] = []
        for sf in sql_files:
            try:
                txt = sf.read_text(encoding="utf-8", errors="ignore")
                if not txt.strip():
                    continue
                con = _sqlite3.connect(":memory:")
                try:
                    con.executescript(txt)
                finally:
                    con.close()
            except Exception as exc:
                errors.append(f"{sf.name}: {exc}")
        ok_sql = not errors
        return {
            "ok": ok_sql,
            "preset": kind,
            "tests_exit_code": 0 if ok_sql else 1,
            "branch": chk["branch"],
            "diff_stat": f"dirty={chk['dirty_count']}",
            "output": "; ".join(errors) if errors else f"Validated {len(sql_files)} SQL file(s) with in-memory SQLite.",
        }
    else:
        exe = shutil.which(kind)
        if not exe:
            return {"ok": False, "error": f"Linter '{kind}' is not installed."}
        cmd = [exe, "."]

    try:
        sub_env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        rc, out_s, err_s = run_tracked(
            cmd,
            timeout=max(5.0, min(180.0, float(timeout_s))),
            killswitch=killswitch,
            cwd=ws,
            env=sub_env,
        )
    except Exception as exc:
        return {"ok": False, "error": scrub_audit_detail(str(exc), max_chars=240)}

    if rc in (-9, -15) and "killed (" in (err_s or ""):
        reason = scrub_audit_detail(err_s.strip(), max_chars=240)
        return {
            "ok": False,
            "preset": kind,
            "tests_exit_code": int(rc),
            "branch": chk["branch"],
            "diff_stat": f"dirty={chk['dirty_count']}",
            "output": reason,
            "error": reason,
        }

    combined = scrub_audit_detail((out_s + "\n" + err_s).strip(), max_chars=1200)
    payload: dict[str, Any] = {
        "ok": rc == 0,
        "preset": kind,
        "tests_exit_code": int(rc),
        "branch": chk["branch"],
        "diff_stat": f"dirty={chk['dirty_count']}",
        "diff_text": _read_diff_text(ws),
        "output": combined,
    }
    if kind in {"ruff", "flake8", "eslint"}:
        payload["lint_exit_code"] = int(rc)
    elif kind == "tsc":
        payload["typecheck_exit_code"] = int(rc)
    return payload


def review_diff(workspace: str | Path, *, max_chars: int = 4000) -> dict[str, Any]:
    """Return secret-scrubbed git status, diff --stat, bounded diff text, and diff_text for diff_guard."""
    chk = check_workspace_safety(workspace)
    if not chk.get("ok"):
        return chk
    ws = Path(chk["path"])
    rc_s, stat_out, _ = _git(ws, ["diff", "--stat"])
    rc_d, diff_out, _ = _git(ws, ["diff", "--no-color"])
    if rc_s != 0 or rc_d != 0:
        return {"ok": False, "error": "git diff failed."}
    rc_f, names_out, _ = _git(ws, ["status", "--short"])
    changed = [ln.strip() for ln in (names_out if rc_f == 0 else "").splitlines() if ln.strip()]
    return {
        "ok": True,
        "branch": chk["branch"],
        "changed_files": changed,
        "diff_stat": scrub_audit_detail(stat_out.strip() or "no_changes", max_chars=600),
        "diff": scrub_audit_detail(diff_out, max_chars=max_chars),
        "diff_text": scrub_secrets(diff_out[:120_000]) if diff_out else "",
    }


def propose_commit(workspace: str | Path, message: str) -> dict[str, Any]:
    """Return an approval-gated commit proposal (NEVER commits or pushes automatically)."""
    diff = review_diff(workspace)
    if not diff.get("ok"):
        return diff
    clean_msg = scrub_audit_detail(" ".join((message or "").split()).strip(), max_chars=120)
    if not clean_msg:
        return {"ok": False, "error": "Commit message required."}
    return {
        "ok": True,
        "requires_approval": True,
        "action": "git.commit",
        "branch": diff["branch"],
        "changed_files": diff["changed_files"],
        "message": clean_msg,
        "summary": f"Proposed commit on '{diff['branch']}' ({len(diff['changed_files'])} file(s)) — run manually after review.",
    }


def locate_bug(
    workspace: str | Path,
    *,
    error_text: str = "",
    preset: str = "unittest",
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    """Locate the failing file:line inside an approved workspace via dev_copilot.extract_error_location()."""
    chk = check_workspace_safety(workspace)
    if not chk.get("ok"):
        return chk
    ws = Path(chk["path"]).resolve(strict=False)
    err_src = (error_text or "").strip()
    check_res: dict[str, Any] | None = None
    if not err_src:
        check_res = run_project_checks(ws, preset=preset, timeout_s=timeout_s)
        if check_res.get("ok"):
            return {
                "ok": True,
                "found": False,
                "branch": chk["branch"],
                "tests_exit_code": 0,
                "location": None,
                "message": "Checks passed — no failing location detected.",
            }
        err_src = str(check_res.get("output") or check_res.get("error") or "")

    loc = extract_error_location(err_src, ws)
    if loc:
        lp = Path(loc["path"]).resolve(strict=False)
        if lp != ws and ws not in lp.parents:
            loc = None
        else:
            is_prot, _ = is_protected_path(lp)
            if is_prot:
                loc = None
    return {
        "ok": True,
        "found": bool(loc),
        "branch": chk["branch"],
        "location": loc,
        "tests_exit_code": int(check_res["tests_exit_code"]) if check_res and "tests_exit_code" in check_res else None,
        "error_tail": scrub_audit_detail(err_src[-800:], max_chars=800),
        "message": f"Located failure at {loc['path']}:{loc['line']}." if loc else "Could not map error to a safe workspace file.",
    }


def create_regression_test(
    workspace: str | Path,
    rel_path: str,
    test_source: str,
    *,
    overwrite: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Create a py_compile-validated regression test file inside an approved workspace."""
    chk = check_workspace_safety(workspace)
    if not chk.get("ok"):
        return chk
    ws = Path(chk["path"]).resolve(strict=False)
    rel = (rel_path or "").strip()
    if not rel:
        return {"ok": False, "error": "rel_path is required."}
    cand = (ws / rel).resolve(strict=False)
    if ws not in cand.parents:
        return {"ok": False, "error": f"Test path escapes approved workspace: {rel}"}
    is_prot, why = is_protected_path(cand)
    if is_prot:
        return {"ok": False, "error": why}
    if cand.suffix.lower() != ".py":
        return {"ok": False, "error": "Regression test file must end with '.py'."}
    if cand.exists() and not overwrite:
        return {"ok": False, "error": f"Refusing to overwrite existing file '{rel}' without overwrite=True."}
    src = str(test_source or "")
    if not src.strip():
        return {"ok": False, "error": "Empty test_source refused."}
    try:
        ast.parse(src, filename=rel)
    except SyntaxError as exc:
        return {"ok": False, "error": f"Test source failed AST syntax check: {exc.msg} (line {exc.lineno})"}

    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", encoding="utf-8", delete=False) as tf:
            tf.write(src)
            tmp_py = Path(tf.name)
        try:
            py_compile.compile(str(tmp_py), doraise=True)
        finally:
            tmp_py.unlink(missing_ok=True)
    except py_compile.PyCompileError as exc:
        return {"ok": False, "error": scrub_audit_detail(f"Test failed py_compile: {exc.msg}", max_chars=240)}

    if dry_run:
        return {"ok": True, "dry_run": True, "path": str(cand), "changed_files": [rel], "syntax_ok": True}
    cand.parent.mkdir(parents=True, exist_ok=True)
    ok_w, err_w = atomic_write_text(cand, src, keep_backup=cand.exists())
    if not ok_w:
        return {"ok": False, "error": err_w}
    return {"ok": True, "path": str(cand), "changed_files": [rel], "syntax_ok": True, "message": f"Created regression test '{rel}'."}


def run_bounded_fix_loop(
    workspace: str | Path,
    candidate_edits: list[dict[str, str]] | tuple[dict[str, str], ...],
    *,
    preset: str = "unittest",
    max_attempts: int = 2,
    rollback_on_failure: bool = True,
    timeout_s: float = 60.0,
    max_files: int = DEFAULT_MAX_FILES,
    max_lines: int = DEFAULT_MAX_LINES,
    reject_suppressions: bool = True,
) -> dict[str, Any]:
    """Run a bounded (max 2 attempts) edit -> test -> optional rollback loop inside an approved workspace."""
    chk = check_workspace_safety(workspace)
    if not chk.get("ok"):
        return chk
    ws = Path(chk["path"]).resolve(strict=False)
    cap = max(1, min(2, int(max_attempts or 2)))

    baseline = run_project_checks(ws, preset=preset, timeout_s=timeout_s)
    if baseline.get("ok"):
        return {
            "ok": True,
            "verified_fixed": True,
            "attempts": [],
            "tests_exit_code": 0,
            "branch": chk["branch"],
            "message": "Tests already pass — no edits applied.",
        }

    attempts: list[dict[str, Any]] = []
    last_check = baseline
    for idx, edit in enumerate(list(candidate_edits or ())[:cap], start=1):
        rel = str(edit.get("rel_path") or "").strip()
        target = str(edit.get("target") or "")
        repl = str(edit.get("replacement") or "")
        ed = apply_bounded_edit(ws, rel, target, repl)
        if not ed.get("ok"):
            attempts.append({"attempt": idx, "rel_path": rel, "edit_ok": False, "error": ed.get("error", ""), "rolled_back": False})
            continue
        res = run_project_checks(ws, preset=preset, timeout_s=timeout_s)
        last_check = res
        diff_txt = str(res.get("diff_text") or "")
        dg = check_unified_diff(
            diff_txt,
            max_files=max_files,
            max_lines=max_lines,
            reject_suppressions=reject_suppressions,
        )
        passed = bool(res.get("ok")) and bool(dg["ok"])
        reason_code = (
            "OK" if passed else (str(dg["reason_code"]) if res.get("ok") else "TEST_FAIL")
        )
        rolled_back = False
        if not passed and rollback_on_failure and ed.get("backup"):
            bak = Path(ed["backup"])
            dst = Path(ed["path"])
            if bak.is_file():
                try:
                    dst.write_text(bak.read_text(encoding="utf-8"), encoding="utf-8")
                    rolled_back = True
                except Exception:
                    rolled_back = False
        loc = extract_error_location(str(res.get("output") or ""), ws) if (not passed and not res.get("ok")) else None
        attempts.append({
            "attempt": idx,
            "rel_path": rel,
            "edit_ok": True,
            "tests_exit_code": int(res.get("tests_exit_code", -1)),
            "passed": passed,
            "reason_code": reason_code,
            "rolled_back": rolled_back,
            "location": loc,
        })
        if passed:
            return {
                "ok": True,
                "verified_fixed": True,
                "attempts": attempts,
                "tests_exit_code": 0,
                "branch": chk["branch"],
                "changed_files": [rel],
                "diff_text": diff_txt,
                "diff_guard": dg,
                "reason_code": "OK",
                "message": f"Fixed and verified on attempt {idx}/{cap} ({rel}).",
            }

    last_diff = str(last_check.get("diff_text") or "")
    last_rc = attempts[-1].get("reason_code", "TEST_FAIL") if attempts else "TEST_FAIL"
    return {
        "ok": False,
        "verified_fixed": False,
        "attempts": attempts,
        "tests_exit_code": int(last_check.get("tests_exit_code", -1)),
        "branch": chk["branch"],
        "diff_text": last_diff,
        "reason_code": last_rc,
        "message": f"Bounded fix loop exhausted ({len(attempts)}/{cap} attempt(s)); tests/diff guard failed ({last_rc}).",
    }


def build_completion_report(
    workspace: str | Path,
    *,
    test_result: dict[str, Any] | None = None,
    attempts: list[dict[str, Any]] | None = None,
    commit_message: str = "",
) -> dict[str, Any]:
    """Build an honest verified completion report (never marks fixed unless tests_exit_code == 0)."""
    diff = review_diff(workspace)
    if not diff.get("ok"):
        return diff
    exit_code: int | None = None
    if isinstance(test_result, dict) and "tests_exit_code" in test_result and test_result["tests_exit_code"] is not None:
        exit_code = int(test_result["tests_exit_code"])
    verified_fixed = bool(exit_code == 0)
    rep: dict[str, Any] = {
        "ok": True,
        "branch": diff["branch"],
        "changed_files": diff["changed_files"],
        "diff_stat": diff["diff_stat"],
        "diff_text": diff.get("diff_text", ""),
        "diff_guard": check_unified_diff(str(diff.get("diff_text") or "")),
        "tests_exit_code": exit_code,
        "verified_fixed": verified_fixed,
        "attempts": list(attempts or []),
        "requires_approval_for_commit_push": True,
        "status": "verified_fixed" if verified_fixed else ("unverified_or_failing" if exit_code is not None else "diff_only"),
    }
    if commit_message.strip():
        rep["commit_proposal"] = propose_commit(workspace, commit_message)
    return rep


def detect_active_ide_and_project(
    *,
    memory: Any = None,
    windows: list[dict[str, Any]] | None = None,
    project_hint: str = "",
) -> dict[str, Any]:
    """Detect active IDE (Antigravity/VS Code/Cursor/etc.) and resolve the linked safe project."""
    from .dev_copilot import get_active_project, list_projects
    from .window_reuse import list_visible_windows

    wlist = list_visible_windows() if windows is None else list(windows)
    ide_hit: dict[str, Any] | None = None
    for w in wlist:
        title = str(w.get("title") or "").strip()
        if "aero control bar" in title.lower():
            continue
        proc = str(w.get("proc") or "").strip().lower()
        if proc in _IDE_PROCESSES:
            ide_hit = {"ide": _IDE_PROCESSES[proc], "proc": proc, "title": title, "hwnd": w.get("hwnd")}
            break
    _NON_IDE_PROCS = frozenset({
        "chrome.exe", "msedge.exe", "brave.exe", "firefox.exe", "opera.exe",
        "powershell.exe", "pwsh.exe", "cmd.exe", "windowsterminal.exe", "wt.exe",
        "explorer.exe", "notepad.exe",
    })
    if ide_hit is None:
        for w in wlist:
            title = str(w.get("title") or "").strip()
            low_t = title.lower()
            proc_low = str(w.get("proc") or "").strip().lower()
            if "aero control bar" in low_t or proc_low in _NON_IDE_PROCS:
                continue
            for key, label in (("antigravity", "Antigravity"), ("visual studio code", "VS Code"), ("cursor", "Cursor")):
                if key in low_t and proc_low:
                    ide_hit = {"ide": label, "proc": proc_low, "title": title, "hwnd": w.get("hwnd")}
                    break
            if ide_hit is not None:
                break

    projects = list_projects(memory) if memory is not None else []
    selected: dict[str, str] | None = None
    if project_hint:
        hl = project_hint.strip().lower()
        for p in projects:
            if hl in str(p.get("name") or "").lower() or hl in str(p.get("path") or "").lower():
                selected = p
                break
    if selected is None and ide_hit is not None and projects:
        tlow = str(ide_hit["title"]).lower()
        for p in projects:
            pname = str(p.get("name") or "").lower()
            ppath_name = Path(str(p.get("path") or "")).name.lower()
            if (pname and pname in tlow) or (ppath_name and ppath_name in tlow):
                selected = p
                break
    if selected is None and memory is not None:
        selected = get_active_project(memory)

    return {
        "ok": bool(ide_hit or selected),
        "ide": ide_hit["ide"] if ide_hit else "",
        "window": ide_hit,
        "project": selected,
        "known_projects": [str(p.get("name") or "") for p in projects[:10]],
        "message": (
            f"IDE: {ide_hit['ide'] if ide_hit else 'none'} | Project: {(selected or {}).get('name') or (selected or {}).get('path') or 'unselected'}"
        ),
    }


def inspect_project_context(workspace: str | Path, *, max_files: int = 200) -> dict[str, Any]:
    """Inspect project structure, languages, manifests, and recommended check presets (no secrets read)."""
    raw = Path(workspace)
    if not _is_safe_repo_path(raw):
        return {"ok": False, "error": f"Refused protected workspace: {raw}"}
    is_prot, why = is_protected_path(raw)
    if is_prot:
        return {"ok": False, "error": why}
    if not raw.is_dir():
        return {"ok": False, "error": f"Workspace directory not found: {raw}"}

    skip_dirs = {".git", "node_modules", "__pycache__", ".venv", "venv", "voice-venv", "dist", "build", ".next"}
    files: list[str] = []
    lang_counts: dict[str, int] = {}
    manifests: list[str] = []
    manifest_names = {"package.json", "tsconfig.json", "pyproject.toml", "requirements.txt", "setup.py", "Cargo.toml", "go.mod"}
    for p in sorted(raw.rglob("*")):
        if len(files) >= max_files:
            break
        if any(part in skip_dirs for part in p.parts):
            continue
        if not p.is_file():
            continue
        rel = str(p.relative_to(raw)).replace("\\", "/")
        if p.name.startswith(".env") or p.suffix.lower() in {".pem", ".key", ".pfx", ".p12", ".sqlite", ".db"}:
            continue
        files.append(rel)
        if p.name in manifest_names:
            manifests.append(rel)
        lang = _EXT_TO_LANG.get(p.suffix.lower())
        if lang:
            lang_counts[lang] = lang_counts.get(lang, 0) + 1

    recommended: list[str] = []
    if lang_counts.get("python"):
        recommended.append("unittest" if any("test_" in f for f in files) else "py_compile")
    if lang_counts.get("javascript") or lang_counts.get("react"):
        recommended.append("npm_test" if "package.json" in manifests else "node_check")
    if lang_counts.get("typescript") or lang_counts.get("react-ts") or "tsconfig.json" in manifests:
        recommended.append("tsc")
    if lang_counts.get("sql"):
        recommended.append("sql_check")

    deps: list[str] = []
    pkg_p = raw / "package.json"
    if pkg_p.is_file():
        try:
            import json as _json

            pkg = _json.loads(pkg_p.read_text(encoding="utf-8", errors="ignore"))
            if isinstance(pkg, dict):
                d = {**(pkg.get("dependencies") or {}), **(pkg.get("devDependencies") or {})}
                deps.extend(sorted(str(k) for k in list(d.keys())[:25]))
        except Exception:
            pass
    req_p = raw / "requirements.txt"
    if req_p.is_file():
        try:
            for ln in req_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                s = ln.strip()
                if s and not s.startswith("#"):
                    deps.append(s.split(">=")[0].split("==")[0].split("<")[0].strip())
                    if len(deps) >= 40:
                        break
        except Exception:
            pass

    repo_info = inspect_repo(raw)
    return {
        "ok": True,
        "path": str(raw.resolve()),
        "is_git": bool(repo_info.get("ok")),
        "branch": str(repo_info.get("branch") or ""),
        "languages": lang_counts,
        "manifests": manifests,
        "dependencies": deps[:40],
        "recommended_checks": recommended or ["py_compile"],
        "sample_files": files[:60],
        "file_count_scanned": len(files),
    }


def build_coding_plan(
    request: str,
    project_ctx: dict[str, Any],
    *,
    target_files: list[str] | tuple[str, ...] = (),
) -> dict[str, Any]:
    """Convert an English/Hinglish coding request into a scoped, risk-classified plan."""
    req = " ".join((request or "").split()).strip()
    if not req:
        return {"ok": False, "error": "Coding request cannot be empty."}
    risk_hits = sorted({m.group(0).lower() for m in _RISKY_PLAN_RE.finditer(req)})
    requires_approval = bool(risk_hits)
    checks = list(project_ctx.get("recommended_checks") or ["unittest"])
    scoped = [str(f).strip() for f in target_files if str(f).strip() and not str(f).strip().startswith(".env")]
    steps = [
        {"step": "inspect", "detail": f"Inspect {', '.join(scoped) if scoped else 'relevant project files'} in {project_ctx.get('path', '')}"},
        {"step": "isolate", "detail": "Create isolated git worktree/branch (aero/<task_id>) before editing"},
        {"step": "edit", "detail": f"Apply bounded scoped edit(s) for: {req[:140]}"},
        {"step": "verify", "detail": f"Run checks: {', '.join(checks)}"},
        {"step": "diff", "detail": "Review git diff and produce evidence-backed report (no auto-commit/push)"},
    ]
    return {
        "ok": True,
        "request": req,
        "project_path": str(project_ctx.get("path") or ""),
        "languages": dict(project_ctx.get("languages") or {}),
        "target_files": scoped,
        "recommended_checks": checks,
        "requires_approval": requires_approval,
        "risk_flags": risk_hits,
        "steps": steps,
        "safety_note": (
            f"Approval required before risky operation(s): {', '.join(risk_hits)}."
            if requires_approval
            else "Scoped edits only; commit, push, and deploy always remain manual."
        ),
    }


def prepare_git_worktree(
    repo_path: str | Path,
    task_id: str,
    *,
    worktree_root: str | Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Create an isolated `git worktree add` directory on branch aero/<task_id> without touching main tree."""
    raw = Path(repo_path)
    if not _is_safe_repo_path(raw):
        return {"ok": False, "error": f"Refused protected workspace: {raw}"}
    is_prot, why = is_protected_path(raw)
    if is_prot:
        return {"ok": False, "error": why}
    info = inspect_repo(raw)
    if not info.get("ok"):
        return info
    repo = Path(info["path"]).resolve()
    safe_tid = "".join(ch for ch in (task_id or "task") if ch.isalnum() or ch in "-_")[:32] or "task"
    branch = f"aero/{safe_tid}"
    base_dir = Path(worktree_root).resolve() if worktree_root else Path(tempfile.gettempdir()) / "aero_worktrees"
    wt_path = base_dir / f"{repo.name}_{safe_tid}"
    if dry_run:
        return {"ok": True, "dry_run": True, "branch": branch, "worktree_path": str(wt_path), "source_repo": str(repo)}
    base_dir.mkdir(parents=True, exist_ok=True)
    if wt_path.exists():
        return {"ok": True, "branch": branch, "worktree_path": str(wt_path), "source_repo": str(repo), "reused": True}
    rc, _out, err = _git(repo, ["worktree", "add", "-b", branch, str(wt_path)])
    if rc != 0:
        rc2, _out2, err2 = _git(repo, ["worktree", "add", str(wt_path), branch])
        if rc2 != 0:
            return {"ok": False, "error": scrub_audit_detail(err or err2, max_chars=240)}
    return {"ok": True, "branch": branch, "worktree_path": str(wt_path), "source_repo": str(repo), "reused": False}


def save_coding_session(
    task_id: str,
    state: dict[str, Any],
    *,
    store: Any = None,
) -> dict[str, Any]:
    """Persist resumable coding mission context via TaskStateStore checkpoints."""
    from .task_state import TaskStateStore

    ts = store or TaskStateStore()
    tid = str(task_id or "").strip()
    if not tid:
        return {"ok": False, "error": "task_id is required."}
    existing = ts.load_mission(tid, hydrate_artifacts=False)
    if existing is None:
        return {"ok": False, "error": f"Coding mission '{tid}' not found."}
    clean_state = {
        "project_path": scrub_audit_detail(str(state.get("project_path") or ""), max_chars=260),
        "branch": scrub_audit_detail(str(state.get("branch") or ""), max_chars=80),
        "worktree_path": scrub_audit_detail(str(state.get("worktree_path") or ""), max_chars=260),
        "last_error": scrub_audit_detail(str(state.get("last_error") or ""), max_chars=300),
        "target_files": [str(f)[:120] for f in (state.get("target_files") or ())[:20]],
        "last_check_exit_code": state.get("last_check_exit_code"),
    }
    ts.update_mission(tid, structured_goal={**(existing.get("structured_goal") or {}), "coding_context": clean_state})
    ts.append_checkpoint(tid, f"Saved coding context ({clean_state['branch'] or 'workspace'})", step_id="coding_ctx")
    return {"ok": True, "task_id": tid, "coding_context": clean_state}


def load_coding_session(task_id: str, *, store: Any = None) -> dict[str, Any] | None:
    """Restore saved resumable coding context from TaskStateStore."""
    from .task_state import TaskStateStore

    ts = store or TaskStateStore()
    m = ts.load_mission(str(task_id or "").strip(), hydrate_artifacts=False)
    if not m:
        return None
    sg = m.get("structured_goal") or {}
    ctx = sg.get("coding_context") if isinstance(sg, dict) else None
    return dict(ctx) if isinstance(ctx, dict) else None
