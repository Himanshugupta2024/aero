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

from .atomic_config import atomic_write_text
from .audit import scrub_audit_detail
from .dev_copilot import _is_safe_repo_path, extract_error_location, inspect_repo
from .permission_policy import is_protected_path

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_ALLOWED_PRESETS = ("unittest", "pytest", "ruff", "flake8")


def _git(repo: Path, args: list[str], *, timeout_s: float = 12.0) -> tuple[int, str, str]:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
        creationflags=_NO_WINDOW,
    )
    return int(proc.returncode), (proc.stdout or ""), (proc.stderr or "")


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


def run_project_checks(
    workspace: str | Path,
    *,
    preset: str = "unittest",
    timeout_s: float = 60.0,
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
    else:
        exe = shutil.which(kind)
        if not exe:
            return {"ok": False, "error": f"Linter '{kind}' is not installed."}
        cmd = [exe, "."]

    try:
        sub_env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        proc = subprocess.run(
            cmd,
            cwd=str(ws),
            capture_output=True,
            text=True,
            timeout=max(5.0, min(180.0, float(timeout_s))),
            check=False,
            env=sub_env,
            creationflags=_NO_WINDOW,
        )
    except Exception as exc:
        return {"ok": False, "error": scrub_audit_detail(str(exc), max_chars=240)}

    combined = scrub_audit_detail(((proc.stdout or "") + "\n" + (proc.stderr or "")).strip(), max_chars=1200)
    return {
        "ok": proc.returncode == 0,
        "preset": kind,
        "tests_exit_code": int(proc.returncode),
        "branch": chk["branch"],
        "diff_stat": f"dirty={chk['dirty_count']}",
        "output": combined,
    }


def review_diff(workspace: str | Path, *, max_chars: int = 4000) -> dict[str, Any]:
    """Return secret-scrubbed git status, diff --stat, and bounded diff text."""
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
        passed = bool(res.get("ok"))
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
        loc = extract_error_location(str(res.get("output") or ""), ws) if not passed else None
        attempts.append({
            "attempt": idx,
            "rel_path": rel,
            "edit_ok": True,
            "tests_exit_code": int(res.get("tests_exit_code", -1)),
            "passed": passed,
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
                "message": f"Fixed and verified on attempt {idx}/{cap} ({rel}).",
            }

    return {
        "ok": False,
        "verified_fixed": False,
        "attempts": attempts,
        "tests_exit_code": int(last_check.get("tests_exit_code", -1)),
        "branch": chk["branch"],
        "message": f"Bounded fix loop exhausted ({len(attempts)}/{cap} attempt(s)); tests still failing.",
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
        "tests_exit_code": exit_code,
        "verified_fixed": verified_fixed,
        "attempts": list(attempts or []),
        "requires_approval_for_commit_push": True,
        "status": "verified_fixed" if verified_fixed else ("unverified_or_failing" if exit_code is not None else "diff_only"),
    }
    if commit_message.strip():
        rep["commit_proposal"] = propose_commit(workspace, commit_message)
    return rep
