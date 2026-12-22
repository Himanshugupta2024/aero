"""Typed Phase 2 desktop, file, and system skills for Aero's SkillRegistry.

Safety invariants:
- No generic shell / PowerShell / Python-exec operations.
- Every path argument passes permission_policy.is_protected_path() and secret filename checks.
- File deletion uses OS Recycle Bin via send2trash (never permanent unlink / rmtree).
- Windows-only libraries (pycaw, comtypes, win32) are imported lazily with POSIX-safe fallbacks.
- Tool text outputs (file contents, clipboard, window titles) are secret-scrubbed and bounded.
"""

from __future__ import annotations

import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

from .atomic_config import atomic_write_text
from .audit import fence_untrusted_text
from .brain import scrub_secrets
from .env_context import is_posix_style_path, posix_path_error, resolve_known_folder
from .file_ops import (
    _record_undo,
    _unique_dest,
    find_duplicate_files,
    is_secret_filename,
    plan_sort_folder,
    resolve_user_folder,
    unzip_archive,
    zip_folder_or_file,
)
from .models import Intent
from .permission_policy import is_protected_path
from .visual_target import is_sensitive_window

_SKIP_SCAN_NAMES = frozenset({
    "$recycle.bin",
    "system volume information",
    "recovery",
    "perflogs",
    "node_modules",
    ".git",
    "__pycache__",
})


def _is_link_or_junction(path_or_entry: Path | os.DirEntry[str] | str) -> bool:
    """Return True if path/entry is a symbolic link or Windows NTFS directory junction."""
    try:
        if isinstance(path_or_entry, os.DirEntry):
            if path_or_entry.is_symlink():
                return True
            raw = path_or_entry.path
        else:
            p = Path(path_or_entry)
            if p.is_symlink():
                return True
            raw = str(p)
        is_junction_fn = getattr(os.path, "isjunction", None)
        if callable(is_junction_fn) and is_junction_fn(raw):
            return True
    except OSError:
        return True
    return False


def _hwnd_proc_name(hwnd: int) -> str:
    try:
        from .screen_find import _hwnd_title_and_proc

        _t, proc = _hwnd_title_and_proc(int(hwnd))
        return str(proc or "").strip().lower()
    except Exception:
        return ""


def _check_path(raw: str | Path, *, check_secret_name: bool = True) -> tuple[bool, Path | None, str]:
    s = str(raw or "").strip()
    if not s or "\x00" in s:
        return False, None, "Empty or invalid path."
    if is_posix_style_path(s):
        return False, None, posix_path_error(s)
    # Deterministically resolve known-folder aliases ('Downloads', '~/Downloads[/sub]', etc.)
    # BEFORE calling is_protected_path() (never loosens is_protected_path).
    known = resolve_known_folder(s)
    if known is not None:
        cand = known
    else:
        cand = Path(s).expanduser()
    try:
        resolved = cand.resolve(strict=False)
    except Exception as exc:
        return False, None, f"Unresolvable path: {exc}"
    if _is_link_or_junction(cand):
        try:
            target = cand.resolve(strict=True)
        except OSError:
            return False, None, f"Broken symlink or junction refused: {s}"
        prot_t, why_t = is_protected_path(target)
        if prot_t:
            return False, None, why_t
    prot, why = is_protected_path(resolved)
    if prot:
        return False, None, why
    if check_secret_name and is_secret_filename(resolved.name):
        return False, None, f"Secret filename blocked: '{resolved.name}'."
    return True, resolved, ""


def _resolve_folder_or_path(raw: str) -> tuple[bool, Path | None, str]:
    s = str(raw or "").strip()
    if not s:
        return False, None, "Empty folder path."
    if is_posix_style_path(s):
        return False, None, posix_path_error(s)
    known = resolve_known_folder(s)
    if known is not None:
        return _check_path(known, check_secret_name=False)
    # Check legacy user folder aliases ('downloads', 'documents', 'desktop', etc.) for bare names.
    if "/" not in s and "\\" not in s and ":" not in s and not s.startswith("."):
        named = resolve_user_folder(s)
        if named is not None:
            return _check_path(named, check_secret_name=False)
    return _check_path(s, check_secret_name=False)


def _get_executor(ctx: dict[str, Any]):
    ex = ctx.get("executor")
    if ex is not None:
        return ex
    from .executor import WindowsExecutor

    return WindowsExecutor(
        overlay=None,
        killswitch=ctx.get("killswitch"),
        memory=ctx.get("memory"),
        brain=ctx.get("brain"),
    )


def _is_cancelled(ctx: dict[str, Any]) -> bool:
    ev = ctx.get("cancel")
    if ev is not None and getattr(ev, "is_set", None) and ev.is_set():
        return True
    ks = ctx.get("killswitch")
    return bool(ks is not None and getattr(ks, "stopped", False) is True)


# ---------------------------------------------------------------------------
# File Skills (readonly + reversible_local)
# ---------------------------------------------------------------------------

def skill_files_list(params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    if "limit" in params and "max_results" not in params:
        return {
            "ok": False,
            "error": "Ambiguous parameter 'limit' for files.list: use 'max_results' (1-500, default 100).",
        }
    raw_dir = str(params.get("path") or params.get("folder") or "downloads")
    ok, folder, err = _resolve_folder_or_path(raw_dir)
    if not ok or folder is None:
        return {"ok": False, "error": err}
    if not folder.is_dir():
        return {"ok": False, "error": f"Directory not found: {folder}"}
    pattern = str(params.get("pattern") or "*").strip() or "*"
    recursive = bool(params.get("recursive", False))
    max_results = max(1, min(500, int(params.get("max_results") if params.get("max_results") is not None else 100)))
    items: list[dict[str, Any]] = []
    it = folder.rglob(pattern) if recursive else folder.glob(pattern)
    for entry in it:
        if _is_link_or_junction(entry):
            continue
        prot, _ = is_protected_path(entry)
        if prot or is_secret_filename(entry.name):
            continue
        try:
            st = entry.stat()
            items.append({
                "name": entry.name,
                "path": str(entry),
                "is_dir": entry.is_dir(),
                "size_bytes": 0 if entry.is_dir() else int(st.st_size),
                "mtime": round(float(st.st_mtime), 2),
            })
        except OSError:
            continue
        if len(items) >= max_results:
            break
    items.sort(key=lambda x: (not x["is_dir"], x["name"].lower()))
    return {"ok": True, "path": str(folder), "items": items, "count": len(items), "summary": f"Listed {len(items)} item(s) in {folder}."}


def skill_files_stat(params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    ok, target, err = _check_path(str(params.get("path") or ""))
    if not ok or target is None:
        return {"ok": False, "error": err}
    if not target.exists():
        return {"ok": False, "error": f"Path not found: {target}"}
    try:
        st = target.stat()
    except OSError as exc:
        return {"ok": False, "error": str(exc)}
    return {
        "ok": True,
        "path": str(target),
        "is_dir": target.is_dir(),
        "is_file": target.is_file(),
        "size_bytes": int(st.st_size),
        "mtime": round(float(st.st_mtime), 2),
        "summary": f"{target.name}: {st.st_size} bytes ({'dir' if target.is_dir() else 'file'}).",
    }


def skill_files_find_largest(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    bad_args = [k for k in ("max_files", "limit", "root") if k in params]
    if bad_args:
        return {
            "ok": False,
            "error": (
                f"Ambiguous/deprecated parameter(s) {', '.join(repr(k) for k in bad_args)} for files.find_largest. "
                "Use 'path' (folder alias or Windows path), 'top_n' (how many largest files to return, e.g. 5), "
                "and 'scan_limit' (max total files to scan before stopping, default 50000)."
            ),
        }
    raw_root = str(params.get("path") or "")
    ok, root, err = _resolve_folder_or_path(raw_root)
    if not ok or root is None:
        return {"ok": False, "error": err}
    if not root.is_dir():
        return {"ok": False, "error": f"Directory not found: {root}"}
    top_n = max(1, min(50, int(params.get("top_n") if params.get("top_n") is not None else 5)))
    raw_scan = int(params.get("scan_limit") if params.get("scan_limit") is not None else 50000)
    floor_scan = max(top_n, 100)
    scan_limit = max(floor_scan, min(100000, raw_scan))
    scan_limit_clamped = scan_limit != raw_scan
    deadline = time.monotonic() + max(0.05, min(30.0, float(params.get("max_seconds") if params.get("max_seconds") is not None else 15.0)))

    import heapq

    heap: list[tuple[int, str]] = []
    scanned_count = 0
    truncated = False
    stack = [root]
    while stack:
        if _is_cancelled(ctx):
            return {"ok": False, "error": "Scan cancelled."}
        if time.monotonic() >= deadline or scanned_count >= scan_limit:
            truncated = True
            break
        cur = stack.pop()
        try:
            with os.scandir(cur) as entries:
                for ent in entries:
                    if scanned_count >= scan_limit or time.monotonic() >= deadline:
                        truncated = True
                        break
                    name_low = ent.name.lower()
                    if name_low in _SKIP_SCAN_NAMES or is_secret_filename(ent.name):
                        continue
                    try:
                        if _is_link_or_junction(ent):
                            continue
                        p = Path(ent.path)
                        prot, _ = is_protected_path(p)
                        if prot:
                            continue
                        if ent.is_dir(follow_symlinks=False):
                            stack.append(p)
                        elif ent.is_file(follow_symlinks=False):
                            sz = int(ent.stat(follow_symlinks=False).st_size)
                            scanned_count += 1
                            if len(heap) < top_n:
                                heapq.heappush(heap, (sz, str(p)))
                            elif sz > heap[0][0]:
                                heapq.heapreplace(heap, (sz, str(p)))
                    except OSError:
                        continue
        except OSError:
            continue

    top = sorted(heap, key=lambda x: x[0], reverse=True)
    items = [{"path": p, "size_bytes": sz, "size_mb": round(sz / (1024.0 * 1024.0), 2)} for sz, p in top]
    if truncated:
        summary = (
            f"PARTIAL (TRUNCATED — scan cap reached after {scanned_count} file(s)): "
            f"top {len(items)} among scanned files under {root}; results are incomplete."
        )
    else:
        summary = f"Found {len(items)} largest file(s) across {scanned_count} scanned file(s) under {root}."
    return {
        "ok": True,
        "root": str(root),
        "items": items,
        "count": len(items),
        "top_n": top_n,
        "scan_limit": scan_limit,
        "scan_limit_clamped": scan_limit_clamped,
        "scanned_count": scanned_count,
        "truncated": truncated,
        "summary": summary,
    }


def skill_files_read(params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    ok, target, err = _check_path(str(params.get("path") or ""))
    if not ok or target is None:
        return {"ok": False, "error": err}
    if not target.is_file():
        return {"ok": False, "error": f"File not found: {target}"}
    max_chars = max(64, min(24000, int(params.get("max_chars") or 8000)))
    try:
        raw_bytes = target.read_bytes()
    except OSError as exc:
        return {"ok": False, "error": str(exc)}
    if b"\x00" in raw_bytes[:2048]:
        return {"ok": False, "error": f"Refused binary file read: {target.name}"}
    text = scrub_secrets(raw_bytes.decode("utf-8", errors="replace"))
    truncated = len(text) > max_chars
    shown = text[:max_chars]
    fenced = fence_untrusted_text(f"FILE:{target.name}", shown, max_chars=max_chars)
    return {
        "ok": True,
        "path": str(target),
        "content": shown,
        "fenced_content": fenced,
        "size_bytes": len(raw_bytes),
        "truncated": truncated,
        "summary": f"Read {len(shown)} char(s) from {target.name}" + (" (truncated)." if truncated else "."),
    }


def skill_files_write(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    ok, target, err = _check_path(str(params.get("path") or ""))
    if not ok or target is None:
        return {"ok": False, "error": err}
    content = str(params.get("content") if params.get("content") is not None else "")
    overwrite = bool(params.get("overwrite", False))
    if target.exists() and not overwrite:
        return {"ok": False, "error": f"File already exists (pass overwrite=True to replace): {target}"}
    if ctx.get("dry_run"):
        return {"ok": True, "dry_run": True, "path": str(target), "size": len(content.encode("utf-8")), "summary": f"Dry-run: would write {target}."}
    target.parent.mkdir(parents=True, exist_ok=True)
    ok_w, msg_w = atomic_write_text(target, content, keep_backup=target.exists())
    if not ok_w:
        return {"ok": False, "error": msg_w}
    st_sz = target.stat().st_size if target.exists() else 0
    return {"ok": True, "path": str(target), "size": int(st_sz), "evidence": msg_w, "summary": f"Wrote {st_sz} byte(s) to {target}."}


def skill_files_mkdir(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    ok, target, err = _check_path(str(params.get("path") or ""), check_secret_name=False)
    if not ok or target is None:
        return {"ok": False, "error": err}
    if ctx.get("dry_run"):
        return {"ok": True, "dry_run": True, "path": str(target), "summary": f"Dry-run: would create folder {target}."}
    try:
        target.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return {"ok": False, "error": str(exc)}
    return {"ok": target.is_dir(), "path": str(target), "summary": f"Created folder {target}."}


def skill_files_copy(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    ok_s, src, err_s = _check_path(str(params.get("src") or ""))
    if not ok_s or src is None:
        return {"ok": False, "error": err_s}
    if not src.is_file():
        return {"ok": False, "error": f"Source file not found: {src}"}
    ok_d, dst, err_d = _check_path(str(params.get("dst") or ""))
    if not ok_d or dst is None:
        return {"ok": False, "error": err_d}
    if dst.is_dir():
        dst = dst / src.name
    overwrite = bool(params.get("overwrite", False))
    if dst.exists() and not overwrite:
        return {"ok": False, "error": f"Destination already exists: {dst}"}
    if ctx.get("dry_run"):
        return {"ok": True, "dry_run": True, "src": str(src), "dst": str(dst), "op": "copy", "summary": f"Dry-run: would copy {src.name} to {dst}."}
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(src), str(dst))
    except OSError as exc:
        return {"ok": False, "error": str(exc)}
    return {"ok": True, "src": str(src), "dst": str(dst), "op": "copy", "path": str(dst), "summary": f"Copied {src.name} to {dst}."}


def skill_files_move(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    ok_s, src, err_s = _check_path(str(params.get("src") or ""))
    if not ok_s or src is None:
        return {"ok": False, "error": err_s}
    if not src.exists():
        return {"ok": False, "error": f"Source not found: {src}"}
    ok_d, dst, err_d = _check_path(str(params.get("dst") or ""))
    if not ok_d or dst is None:
        return {"ok": False, "error": err_d}
    if dst.is_dir():
        dst = dst / src.name
    if dst.exists():
        dst = _unique_dest(dst)
    if ctx.get("dry_run"):
        return {"ok": True, "dry_run": True, "src": str(src), "dst": str(dst), "op": "move", "summary": f"Dry-run: would move {src} to {dst}."}
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
        _record_undo({"op": "move", "src": str(src), "dst": str(dst), "ts": round(time.time(), 2)})
    except OSError as exc:
        return {"ok": False, "error": str(exc)}
    return {"ok": True, "src": str(src), "dst": str(dst), "op": "move", "path": str(dst), "summary": f"Moved {src.name} to {dst}."}


def skill_files_rename(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    ok_s, src, err_s = _check_path(str(params.get("src") or ""))
    if not ok_s or src is None:
        return {"ok": False, "error": err_s}
    new_name = str(params.get("new_name") or "").strip()
    if not new_name or "/" in new_name or "\\" in new_name or new_name in {".", ".."}:
        return {"ok": False, "error": f"Invalid new_name: '{new_name}'."}
    return skill_files_move({"src": str(src), "dst": str(src.parent / new_name)}, ctx)


def skill_files_trash(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    ok_s, target, err_s = _check_path(str(params.get("path") or ""))
    if not ok_s or target is None:
        return {"ok": False, "error": err_s}
    if not target.exists():
        return {"ok": False, "error": f"Path not found: {target}"}
    if ctx.get("dry_run"):
        return {"ok": True, "dry_run": True, "src": str(target), "recycle_bin": False, "summary": f"Dry-run: would move {target} to Recycle Bin."}
    try:
        from send2trash import send2trash
    except Exception as exc:
        return {"ok": False, "error": f"send2trash unavailable: {exc}"}
    try:
        send2trash(str(target))
    except Exception as exc:
        return {"ok": False, "error": f"Recycle Bin move failed: {exc}"}
    return {"ok": not target.exists(), "src": str(target), "recycle_bin": True, "summary": f"Moved '{target.name}' to Recycle Bin."}


def skill_files_apply_sort(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    raw_folder = str(params.get("folder") or params.get("path") or "downloads")
    ok_f, folder, err_f = _resolve_folder_or_path(raw_folder)
    if not ok_f or folder is None:
        return {"ok": False, "error": err_f}
    plan = plan_sort_folder(str(folder), allowed_roots=[folder])
    if not plan.get("ok"):
        return {"ok": False, "error": str(plan.get("error") or "Sort plan failed.")}
    moves = list(plan.get("moves") or [])
    if ctx.get("dry_run"):
        return {"ok": True, "dry_run": True, "folder": str(folder), "moved": 0, "planned": len(moves), "destinations": [], "summary": f"Dry-run: would organize {len(moves)} file(s) in {folder}."}
    moved_rows: list[dict[str, str]] = []
    dests: list[str] = []
    errors: list[str] = []
    for mv in moves:
        src_p = Path(mv["src"])
        dst_p = Path(mv["dst"])
        ok_s, _, _ = _check_path(src_p)
        ok_d, _, _ = _check_path(dst_p)
        if not ok_s or not ok_d:
            errors.append(f"Blocked protected path: {src_p.name}")
            continue
        if not src_p.exists():
            continue
        if dst_p.exists():
            dst_p = _unique_dest(dst_p)
        try:
            dst_p.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src_p), str(dst_p))
            moved_rows.append({"src": str(src_p), "dst": str(dst_p)})
            dests.append(str(dst_p))
        except OSError as exc:
            errors.append(f"{src_p.name}: {exc}")
    if moved_rows:
        _record_undo({"op": "sort", "folder": str(folder), "moves": moved_rows, "ts": round(time.time(), 2)})
    return {
        "ok": len(errors) == 0,
        "folder": str(folder),
        "moved": len(moved_rows),
        "destinations": dests,
        "skipped": int(plan.get("skipped") or 0),
        "errors": errors,
        "summary": f"Organized {len(moved_rows)} file(s) in {folder}" + (f" ({len(errors)} error(s))." if errors else "."),
    }


def _is_link_or_junction_path(p: Path) -> bool:
    try:
        if p.is_symlink():
            return True
        if hasattr(os.path, "isjunction") and os.path.isjunction(p):
            return True
    except OSError:
        return True
    return False


def _check_archive_path(
    raw: str,
    *,
    check_secret_name: bool = True,
    allow_folder_alias: bool = False,
) -> tuple[bool, Path | None, str]:
    s = str(raw or "").strip()
    if not s or "\x00" in s:
        return False, None, "Empty or invalid path."
    if is_posix_style_path(s):
        return False, None, posix_path_error(s)
    cand_raw: str | Path = s
    if allow_folder_alias and "/" not in s and "\\" not in s and ":" not in s and not s.startswith("."):
        named = resolve_user_folder(s)
        if named is not None:
            cand_raw = named
    cand = Path(cand_raw).expanduser() if isinstance(cand_raw, str) else cand_raw
    if _is_link_or_junction_path(cand):
        return False, None, f"Refused symlink or junction path: '{cand}'."
    return _check_path(cand, check_secret_name=check_secret_name)


def _dedupe_roots(paths: list[Path]) -> list[Path]:
    seen: set[str] = set()
    out: list[Path] = []
    for p in paths:
        key = os.path.normcase(str(p))
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def skill_files_zip(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    def _fail(msg: str, path_out: str = "") -> dict[str, Any]:
        return {
            "ok": False,
            "path": path_out,
            "entries": 0,
            "bytes": 0,
            "skipped": 0,
            "undo_id": None,
            "error": msg,
        }

    ok_s, src, err_s = _check_archive_path(str(params.get("src") or ""), check_secret_name=True, allow_folder_alias=True)
    if not ok_s or src is None:
        return _fail(err_s)
    ok_d, dst, err_d = _check_archive_path(str(params.get("dst") or ""), check_secret_name=True, allow_folder_alias=False)
    if not ok_d or dst is None:
        return _fail(err_d)
    if ctx.get("dry_run"):
        return {
            "ok": True,
            "dry_run": True,
            "path": str(dst),
            "src": str(src),
            "entries": 0,
            "bytes": 0,
            "skipped": 0,
            "undo_id": None,
            "error": "",
            "summary": f"Dry-run: would zip {src} to {dst}.",
        }
    roots = _dedupe_roots([src if src.is_dir() else src.parent, dst.parent])
    kwargs: dict[str, Any] = {"allowed_roots": roots}
    if params.get("max_bytes") is not None:
        kwargs["max_bytes"] = int(params["max_bytes"])
    if params.get("max_entries") is not None:
        kwargs["max_entries"] = int(params["max_entries"])
    res = dict(zip_folder_or_file(src, dst, **kwargs))
    if res.get("ok"):
        skipped = int(res.get("skipped") or 0)
        res["summary"] = (
            f"Created zip archive {res['path']} ({res['entries']} entry(s), {res['bytes']} bytes"
            + (f", {skipped} skipped)." if skipped > 0 else ").")
        )
    return res


def skill_files_unzip(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    def _fail(msg: str, dst_out: str = "") -> dict[str, Any]:
        return {
            "ok": False,
            "dst": dst_out,
            "extracted": 0,
            "bytes": 0,
            "skipped": 0,
            "undo_id": None,
            "error": msg,
        }

    ok_s, src, err_s = _check_archive_path(str(params.get("src") or ""), check_secret_name=True, allow_folder_alias=False)
    if not ok_s or src is None:
        return _fail(err_s)
    ok_d, dst, err_d = _check_archive_path(str(params.get("dst") or ""), check_secret_name=False, allow_folder_alias=True)
    if not ok_d or dst is None:
        return _fail(err_d)
    if ctx.get("dry_run"):
        return {
            "ok": True,
            "dry_run": True,
            "dst": str(dst),
            "src": str(src),
            "extracted": 0,
            "bytes": 0,
            "skipped": 0,
            "undo_id": None,
            "error": "",
            "summary": f"Dry-run: would unzip {src} to {dst}.",
        }
    roots = _dedupe_roots([src.parent, dst])
    kwargs: dict[str, Any] = {"allowed_roots": roots}
    if params.get("max_bytes") is not None:
        kwargs["max_bytes"] = int(params["max_bytes"])
    if params.get("max_entries") is not None:
        kwargs["max_entries"] = int(params["max_entries"])
    if params.get("max_ratio") is not None:
        kwargs["max_ratio"] = float(params["max_ratio"])
    res = dict(unzip_archive(src, dst, **kwargs))
    if res.get("ok"):
        skipped = int(res.get("skipped") or 0)
        res["summary"] = (
            f"Extracted {res['extracted']} file(s) ({res['bytes']} bytes) to {res['dst']}"
            + (f" ({skipped} skipped)." if skipped > 0 else ".")
        )
    return res


def skill_files_find_duplicates(params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    ok_r, root, err_r = _check_archive_path(str(params.get("path") or ""), check_secret_name=False, allow_folder_alias=True)
    if not ok_r or root is None:
        return {"ok": False, "root": "", "scanned": 0, "groups": [], "error": err_r}
    kwargs: dict[str, Any] = {
        "allowed_roots": [root],
        "recursive": bool(params.get("recursive", True)),
    }
    if params.get("max_files") is not None:
        kwargs["max_files"] = int(params["max_files"])
    if params.get("max_bytes_per_file") is not None:
        kwargs["max_bytes_per_file"] = int(params["max_bytes_per_file"])
    res = dict(find_duplicate_files(root, **kwargs))
    if res.get("ok"):
        res["summary"] = f"Found {len(res['groups'])} duplicate group(s) across {res['scanned']} scanned file(s) under {res['root']}."
    return res


# ---------------------------------------------------------------------------
# Desktop & System Skills (typed wrappers; Windows-only degraded cleanly)
# ---------------------------------------------------------------------------

def _get_pycaw_volume_interface():
    if sys.platform != "win32":
        return None
    try:
        from pycaw.pycaw import AudioUtilities  # type: ignore[import-untyped]

        speakers = AudioUtilities.GetSpeakers()
        if hasattr(speakers, "EndpointVolume") and speakers.EndpointVolume is not None:
            return speakers.EndpointVolume
        from ctypes import POINTER, cast
        from comtypes import CLSCTX_ALL  # type: ignore[import-untyped]
        from pycaw.pycaw import IAudioEndpointVolume  # type: ignore[import-untyped]

        iface = speakers.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
        return cast(iface, POINTER(IAudioEndpointVolume))
    except Exception:
        return None


def skill_desktop_volume(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    direction = str(params.get("direction") or "").strip().lower()
    raw_level = params.get("level")
    if ctx.get("dry_run"):
        return {"ok": True, "dry_run": True, "level": int(raw_level) if raw_level is not None else 50, "summary": "Dry-run: volume control simulated."}
    ep = _get_pycaw_volume_interface()
    if ep is not None:
        try:
            cur_level = int(round(float(ep.GetMasterVolumeLevelScalar()) * 100.0))
            muted = bool(ep.GetMute())
            if direction == "get":
                return {"ok": True, "level": cur_level, "muted": muted, "backend": "pycaw", "summary": f"Volume is {cur_level}% ({'muted' if muted else 'unmuted'})."}
            if direction == "mute":
                ep.SetMute(1, None)
                return {"ok": True, "level": cur_level, "muted": True, "backend": "pycaw", "summary": "Muted system volume."}
            if direction == "unmute":
                ep.SetMute(0, None)
                return {"ok": True, "level": cur_level, "muted": False, "backend": "pycaw", "summary": f"Unmuted system volume ({cur_level}%)."}
            if raw_level is not None:
                target = max(0, min(100, int(raw_level)))
            elif direction == "up":
                target = min(100, cur_level + int(params.get("step") or 10))
            elif direction == "down":
                target = max(0, cur_level - int(params.get("step") or 10))
            else:
                return {"ok": False, "error": "Provide 'level' (0-100) or 'direction' (up|down|mute|unmute|get)."}
            ep.SetMasterVolumeLevelScalar(target / 100.0, None)
            after = int(round(float(ep.GetMasterVolumeLevelScalar()) * 100.0))
            return {"ok": True, "level": after, "muted": bool(ep.GetMute()), "backend": "pycaw", "summary": f"Volume set to {after}%."}
        except Exception:
            pass
    # Fallback to existing Win32 executor method.
    ex = _get_executor(ctx)
    args_v: dict[str, Any] = {}
    if raw_level is not None:
        args_v["level"] = max(0, min(100, int(raw_level)))
    tgt = direction or ("set" if raw_level is not None else "up")
    res = ex.run_one(Intent("volume", target=tgt, args=args_v, raw_text=f"volume {tgt}"))
    return {
        "ok": bool(res.ok),
        "level": int(raw_level) if (raw_level is not None and res.ok) else None,
        "backend": "win32_fallback",
        "message": res.message,
        "summary": res.message,
        "error": "" if res.ok else res.message,
    }


def skill_desktop_brightness(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    if ctx.get("dry_run"):
        return {"ok": True, "dry_run": True, "summary": "Dry-run: brightness simulated."}
    ex = _get_executor(ctx)
    raw_level = params.get("level")
    direction = str(params.get("direction") or ("set" if raw_level is not None else "up")).lower()
    args_b = {"level": max(5, min(100, int(raw_level)))} if raw_level is not None else {}
    res = ex.run_one(Intent("brightness", target=direction, args=args_b, raw_text=f"brightness {direction}"))
    return {"ok": bool(res.ok), "message": res.message, "summary": res.message, "error": "" if res.ok else res.message}


def skill_desktop_window_list(_params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    if sys.platform != "win32":
        return {"ok": False, "error": "window_list requires Windows.", "items": []}
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        wins: list[dict[str, Any]] = []

        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        def _enum_cb(hwnd, _lp):
            if not user32.IsWindowVisible(hwnd):
                return True
            ln = user32.GetWindowTextLengthW(hwnd)
            if ln <= 0:
                return True
            buf = ctypes.create_unicode_buffer(ln + 1)
            user32.GetWindowTextW(hwnd, buf, ln + 1)
            title = buf.value.strip()
            if not title:
                return True
            pid = wintypes.DWORD(0)
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            proc = _hwnd_proc_name(int(hwnd))
            sens = is_sensitive_window(title, process_name=proc)
            wins.append({
                "hwnd": int(hwnd),
                "pid": int(pid.value),
                "title": "[sensitive window]" if sens else scrub_secrets(title)[:140],
                "sensitive": sens,
            })
            return len(wins) < 60

        user32.EnumWindows(_enum_cb, 0)
        return {"ok": True, "items": wins, "count": len(wins), "summary": f"Found {len(wins)} visible window(s)."}
    except Exception as exc:
        return {"ok": False, "error": str(exc), "items": []}


def skill_desktop_open_app(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    app_name = str(params.get("app") or params.get("name") or "").strip()
    if not app_name:
        return {"ok": False, "error": "Missing 'app' name."}
    if ctx.get("dry_run"):
        return {"ok": True, "dry_run": True, "matched": True, "window_title": app_name, "summary": f"Dry-run: would open {app_name}."}
    from .app_index import AppIndex

    entry = AppIndex().resolve_app(app_name)
    ex = _get_executor(ctx)
    if entry is not None:
        it = Intent("open_app", target=entry.name, args={"launch_target": entry.launch_target, "source": entry.source}, raw_text=f"open {app_name}")
    else:
        it = Intent("open_app", target=app_name, args={"launch_target": app_name}, raw_text=f"open {app_name}")
    res = ex.run_one(it)
    matched_title = ""
    if res.ok:
        try:
            from .window_reuse import find_existing_app_window

            win = find_existing_app_window(entry.name if entry else app_name)
            matched_title = str((win or {}).get("title") or res.message)
        except Exception:
            matched_title = res.message
    return {
        "ok": bool(res.ok),
        "matched": bool(res.ok),
        "window_title": matched_title,
        "message": res.message,
        "summary": res.message,
        "error": "" if res.ok else res.message,
    }


def skill_desktop_focus_app(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    app_name = str(params.get("app") or params.get("name") or "").strip()
    if not app_name:
        return {"ok": False, "error": "Missing 'app' name."}
    if ctx.get("dry_run"):
        return {"ok": True, "dry_run": True, "matched": True, "window_title": app_name, "summary": f"Dry-run: would focus {app_name}."}
    ex = _get_executor(ctx)
    res = ex.run_one(Intent("focus_app", target=app_name, raw_text=f"focus {app_name}"))
    return {
        "ok": bool(res.ok),
        "matched": bool(res.ok),
        "window_title": app_name if res.ok else "",
        "message": res.message,
        "summary": res.message,
        "error": "" if res.ok else res.message,
    }


def skill_desktop_close_app(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    app_name = str(params.get("app") or params.get("name") or "").strip()
    if not app_name:
        return {"ok": False, "error": "Missing 'app' name."}
    if ctx.get("dry_run"):
        return {"ok": True, "dry_run": True, "summary": f"Dry-run: would close {app_name}."}
    ex = _get_executor(ctx)
    res = ex.run_one(Intent("close_app", target=app_name, raw_text=f"close {app_name}"))
    return {"ok": bool(res.ok), "message": res.message, "summary": res.message, "error": "" if res.ok else res.message}


def skill_desktop_open_folder(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    ok_f, folder, err_f = _resolve_folder_or_path(str(params.get("path") or params.get("folder") or ""))
    if not ok_f or folder is None:
        return {"ok": False, "error": err_f}
    if ctx.get("dry_run"):
        return {"ok": True, "dry_run": True, "path": str(folder), "summary": f"Dry-run: would open folder {folder}."}
    ex = _get_executor(ctx)
    res = ex.run_one(Intent("open_folder", target=str(folder), args={"path": str(folder)}, raw_text=f"open folder {folder}"))
    return {"ok": bool(res.ok), "path": str(folder), "message": res.message, "summary": res.message, "error": "" if res.ok else res.message}


def skill_desktop_hotkey(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    combo = str(params.get("combo") or "").strip()
    if not combo:
        return {"ok": False, "error": "Missing 'combo'."}
    norm = combo.lower().replace(" ", "")
    if any(bad in norm for bad in ("ctrl+alt+del", "win+l", "ctrl+shift+del")):
        return {"ok": False, "error": f"Dangerous hotkey blocked: '{combo}'."}
    if ctx.get("dry_run"):
        return {"ok": True, "dry_run": True, "summary": f"Dry-run: would send hotkey {combo}."}
    ex = _get_executor(ctx)
    res = ex.run_one(Intent("hotkey", target=combo, raw_text=f"hotkey {combo}"))
    return {"ok": bool(res.ok), "message": res.message, "summary": res.message, "error": "" if res.ok else res.message}


def skill_desktop_type_text(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    text = str(params.get("text") or "")
    if not text:
        return {"ok": False, "error": "Missing 'text'."}
    if ctx.get("dry_run"):
        return {"ok": True, "dry_run": True, "summary": f"Dry-run: would type {len(text)} char(s)."}
    if sys.platform == "win32":
        try:
            from .screen_find import get_screen_context
            import ctypes

            fg, _ = get_screen_context(max_labels=1)
            fg_proc = _hwnd_proc_name(int(ctypes.windll.user32.GetForegroundWindow() or 0))
            if is_sensitive_window(fg, process_name=fg_proc):
                return {"ok": False, "error": "Refused typing into sensitive auth/password/banking window."}
        except Exception as exc:
            return {"ok": False, "error": f"Blocked typing: could not verify foreground window sensitivity ({type(exc).__name__})."}
    ex = _get_executor(ctx)
    res = ex.run_one(Intent("type_text", target=text, raw_text=f"type {text[:40]}"))
    return {"ok": bool(res.ok), "message": res.message, "summary": res.message, "error": "" if res.ok else res.message}


def skill_desktop_fill_field(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    field_name = str(params.get("field") or "").strip()
    text = str(params.get("text") or "")
    if not field_name:
        return {"ok": False, "error": "Missing 'field'."}
    if any(k in field_name.lower() for k in ("password", "passcode", "otp", "pin", "cvv", "secret", "token")):
        return {"ok": False, "error": f"Refused secret/password field '{field_name}'."}
    if ctx.get("dry_run"):
        return {"ok": True, "dry_run": True, "summary": f"Dry-run: would fill '{field_name}'."}
    ex = _get_executor(ctx)
    res = ex.run_one(Intent("fill_field", target=field_name, args={"text": text}, raw_text=f"fill {field_name}"))
    return {"ok": bool(res.ok), "message": res.message, "summary": res.message, "error": "" if res.ok else res.message}


def skill_desktop_scroll(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    direction = str(params.get("direction") or "down").strip().lower()
    if direction not in {"up", "down", "left", "right"}:
        return {"ok": False, "error": "direction must be up|down|left|right."}
    if ctx.get("dry_run"):
        return {"ok": True, "dry_run": True, "summary": f"Dry-run: would scroll {direction}."}
    ex = _get_executor(ctx)
    res = ex.run_one(Intent("scroll", target=direction, raw_text=f"scroll {direction}"))
    return {"ok": bool(res.ok), "message": res.message, "summary": res.message, "error": "" if res.ok else res.message}


def skill_desktop_click_target(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    target = str(params.get("target") or "").strip()
    if not target:
        return {"ok": False, "error": "Missing 'target'."}
    if ctx.get("dry_run"):
        return {"ok": True, "dry_run": True, "summary": f"Dry-run: would click '{target}'."}
    ex = _get_executor(ctx)
    res = ex.run_one(Intent("click_target", target=target, raw_text=f"click {target}"))
    return {"ok": bool(res.ok), "message": res.message, "summary": res.message, "error": "" if res.ok else res.message}


def skill_desktop_clipboard_read(_params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    if sys.platform != "win32":
        return {"ok": False, "error": "clipboard_read requires Windows."}
    try:
        from .screen_find import get_clipboard_text

        txt = scrub_secrets(str(get_clipboard_text() or ""))
        return {"ok": True, "content": txt[:8000], "summary": f"Read {min(len(txt), 8000)} char(s) from clipboard."}
    except Exception:
        try:
            import tkinter as tk

            r = tk.Tk()
            r.withdraw()
            try:
                txt = scrub_secrets(str(r.clipboard_get() or ""))
            finally:
                r.destroy()
            return {"ok": True, "content": txt[:8000], "summary": f"Read {min(len(txt), 8000)} char(s) from clipboard."}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}


def skill_desktop_clipboard_write(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    text = str(params.get("text") or "")
    if ctx.get("dry_run"):
        return {"ok": True, "dry_run": True, "summary": f"Dry-run: would copy {len(text)} char(s) to clipboard."}
    if sys.platform != "win32":
        return {"ok": False, "error": "clipboard_write requires Windows."}
    try:
        import tkinter as tk

        r = tk.Tk()
        r.withdraw()
        try:
            r.clipboard_clear()
            r.clipboard_append(text[:16000])
            r.update()
        finally:
            r.destroy()
        return {"ok": True, "count": min(len(text), 16000), "summary": f"Copied {min(len(text), 16000)} char(s) to clipboard."}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
