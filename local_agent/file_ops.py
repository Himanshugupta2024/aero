"""Safe local file and folder organizer worker (dry-run preview, Recycle Bin, undo journal)."""

from __future__ import annotations

import ctypes
import json
import os
import re
import shutil
import time
from ctypes import wintypes
from pathlib import Path
from typing import Any

from .brain import DEFAULT_HOME_DIR
from .mcp_client import is_secret_filename

DEFAULT_UNDO_PATH = DEFAULT_HOME_DIR / "file_undo.json"
_MAX_UNDO_ENTRIES = 25

_SKIP_SUFFIXES = frozenset({".tmp", ".crdownload", ".part", ".partial", ".ini", ".lnk"})
_SKIP_NAMES = frozenset({"desktop.ini", "thumbs.db", ".ds_store"})

CATEGORY_MAP: dict[str, tuple[str, ...]] = {
    "Images": (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".svg", ".heic", ".ico"),
    "Documents": (".pdf", ".doc", ".docx", ".txt", ".md", ".rtf", ".odt", ".xls", ".xlsx", ".csv", ".ppt", ".pptx"),
    "Archives": (".zip", ".rar", ".7z", ".tar", ".gz", ".bz2"),
    "Audio": (".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac"),
    "Video": (".mp4", ".mkv", ".avi", ".mov", ".webm", ".wmv"),
    "Installers": (".exe", ".msi", ".msix", ".appx", ".bat", ".cmd"),
    "Code": (".py", ".js", ".ts", ".tsx", ".jsx", ".json", ".html", ".css", ".sql", ".ps1", ".sh", ".yaml", ".yml"),
}

_EXT_TO_CATEGORY: dict[str, str] = {
    ext: cat for cat, exts in CATEGORY_MAP.items() for ext in exts
}

_FOLDER_ALIASES: dict[str, tuple[str, ...]] = {
    "downloads": ("Downloads",),
    "download": ("Downloads",),
    "desktop": ("Desktop",),
    "documents": ("Documents",),
    "docs": ("Documents",),
    "screenshots": ("Pictures/Screenshots",),
}


def default_allowed_roots() -> list[Path]:
    """Return existing user-safe roots allowed for file organization."""
    home = Path.home()
    onedrive = home / "OneDrive"
    cands = (
        home / "Downloads",
        home / "Desktop",
        home / "Documents",
        onedrive / "Downloads",
        onedrive / "Desktop",
        onedrive / "Documents",
        home / "Pictures" / "Screenshots",
        onedrive / "Pictures" / "Screenshots",
    )
    seen: set[str] = set()
    out: list[Path] = []
    for p in cands:
        if p.is_dir():
            key = _norm_path(p)
            if key not in seen:
                seen.add(key)
                out.append(p.resolve())
    return out


def _norm_path(p: Path) -> str:
    try:
        resolved = p.resolve()
    except OSError:
        resolved = p.absolute()
    return os.path.normcase(str(resolved))


def _hard_blocked_dirs(*, include_appdata: bool = True) -> list[str]:
    home = Path.home()
    dirs = [
        DEFAULT_HOME_DIR,
        home / ".ssh",
        home / ".aws",
        home / ".gnupg",
        home / ".gemini" / "config",
    ]
    if include_appdata:
        dirs.append(home / "AppData")
    sysroot = os.environ.get("SYSTEMROOT") or r"C:\Windows"
    dirs.append(Path(sysroot))
    return [_norm_path(d) for d in dirs]


def _is_inside(child: str, parent: str) -> bool:
    if child == parent:
        return True
    sep = os.sep
    pref = parent if parent.endswith(sep) else parent + sep
    return child.startswith(pref)


def _validate_path(
    raw_path: str | Path,
    *,
    allowed_roots: list[Path] | None = None,
    allow_root_itself: bool = False,
) -> tuple[Path | None, str]:
    """Resolve symlinks/junctions and enforce allowed roots + secret/system blocks."""
    s = str(raw_path or "").strip().strip('"').strip("'")
    if not s:
        return None, "Empty path."
    p = Path(s).expanduser()
    try:
        resolved = p.resolve()
    except OSError as exc:
        return None, f"Invalid path '{s}': {exc}"

    norm = _norm_path(resolved)
    home_norm = _norm_path(Path.home())
    if norm == home_norm or resolved == resolved.parent:
        return None, f"Refused unsafe root path '{resolved}'."
    if is_secret_filename(resolved.name):
        return None, f"Refused secret file '{resolved.name}'."

    explicit_roots = allowed_roots is not None
    for blk in _hard_blocked_dirs(include_appdata=not explicit_roots):
        if _is_inside(norm, blk):
            return None, f"Refused protected path '{resolved}'."

    roots = [r.resolve() for r in (allowed_roots if explicit_roots else default_allowed_roots())]
    if not roots:
        return None, "No allowed user folders found."
    matched_root = False
    for r in roots:
        rn = _norm_path(r)
        if _is_inside(norm, rn):
            if norm == rn and not allow_root_itself:
                return None, f"Refused mutating root folder directly: '{resolved}'."
            matched_root = True
            break
    if not matched_root:
        return None, f"Path outside allowed user folders (Downloads/Desktop/Documents): '{resolved}'."
    return resolved, ""


def resolve_user_folder(name: str, *, allowed_roots: list[Path] | None = None) -> Path | None:
    """Resolve friendly folder names ('downloads', 'desktop', 'documents') or explicit paths."""
    raw = (name or "").strip().strip('"').strip("'")
    if not raw:
        return None
    cand = Path(raw).expanduser()
    if ":" in raw or raw.startswith(("\\\\", "/", "~")):
        ok_p, _ = _validate_path(cand, allowed_roots=allowed_roots, allow_root_itself=True)
        return ok_p if (ok_p and ok_p.is_dir()) else None

    low = raw.lower()
    if low in _FOLDER_ALIASES:
        roots = allowed_roots if allowed_roots is not None else default_allowed_roots()
        for r in roots:
            r_low = r.name.lower()
            if r_low == low or (low == "download" and r_low == "downloads") or (low == "docs" and r_low == "documents"):
                return r.resolve()
        home = Path.home()
        for rel in _FOLDER_ALIASES[low]:
            p = home / rel
            if p.is_dir():
                ok_p, _ = _validate_path(p, allowed_roots=allowed_roots, allow_root_itself=True)
                if ok_p:
                    return ok_p
    return None


def _resolve_item(raw: str, *, base_folder: str = "", allowed_roots: list[Path] | None = None) -> tuple[Path | None, str]:
    s = (raw or "").strip().strip('"').strip("'")
    if not s:
        return None, "Missing file or folder name."
    if ":" in s or s.startswith(("\\\\", "/", "~")):
        return _validate_path(s, allowed_roots=allowed_roots)
    base = resolve_user_folder(base_folder, allowed_roots=allowed_roots) if base_folder else None
    search_bases = [base] if base else (allowed_roots if allowed_roots is not None else default_allowed_roots())
    for root in search_bases:
        if root is None:
            continue
        p = root / s
        if p.exists():
            return _validate_path(p, allowed_roots=allowed_roots)
    # Fallback: fuzzy/exact name match inside top-level of allowed bases
    low = s.lower()
    for root in search_bases:
        if root is None or not root.is_dir():
            continue
        try:
            for item in root.iterdir():
                if item.name.lower() == low:
                    return _validate_path(item, allowed_roots=allowed_roots)
        except OSError:
            continue
    return None, f"Could not find '{s}' in allowed folders."


def _unique_dest(dest: Path) -> Path:
    if not dest.exists():
        return dest
    stem = dest.stem
    suf = dest.suffix
    for i in range(1, 500):
        cand = dest.with_name(f"{stem} ({i}){suf}")
        if not cand.exists():
            return cand
    raise FileExistsError(f"Could not pick unique filename for '{dest}'.")


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _load_undo(path: Path | None = None) -> list[dict[str, Any]]:
    p = path or DEFAULT_UNDO_PATH
    if not p.is_file():
        return []
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        return raw if isinstance(raw, list) else []
    except Exception:
        return []


def _record_undo(entry: dict[str, Any], path: Path | None = None) -> None:
    p = path or DEFAULT_UNDO_PATH
    hist = _load_undo(p)
    hist.append(entry)
    _atomic_write_json(p, hist[-_MAX_UNDO_ENTRIES:])


def _send_to_recycle_bin(target: Path) -> tuple[bool, str]:
    """Move a file or folder to the Windows Recycle Bin (never permanent delete)."""
    if os.name != "nt":
        return False, "Recycle Bin move requires Windows SHFileOperationW."

    class _SHFILEOPSTRUCTW(ctypes.Structure):
        _fields_ = [
            ("hwnd", wintypes.HWND),
            ("wFunc", wintypes.UINT),
            ("pFrom", wintypes.LPCWSTR),
            ("pTo", wintypes.LPCWSTR),
            ("fFlags", wintypes.WORD),
            ("fAnyOperationsAborted", wintypes.BOOL),
            ("hNameMappings", ctypes.c_void_p),
            ("lpszProgressTitle", wintypes.LPCWSTR),
        ]

    FO_DELETE = 3
    FOF_SILENT = 0x0004
    FOF_NOCONFIRMATION = 0x0010
    FOF_ALLOWUNDO = 0x0040
    FOF_NOERRORUI = 0x0400

    op = _SHFILEOPSTRUCTW()
    op.hwnd = None
    op.wFunc = FO_DELETE
    op.pFrom = str(target) + "\0\0"
    op.pTo = None
    op.fFlags = FOF_ALLOWUNDO | FOF_NOCONFIRMATION | FOF_NOERRORUI | FOF_SILENT
    rc = int(ctypes.windll.shell32.SHFileOperationW(ctypes.byref(op)))
    if rc != 0 or op.fAnyOperationsAborted:
        return False, f"Recycle Bin move failed (code={rc})."
    return True, f"Moved '{target.name}' to Recycle Bin."


def plan_sort_folder(folder_name_or_path: str = "downloads", *, allowed_roots: list[Path] | None = None) -> dict[str, Any]:
    """Build a dry-run category sort plan for top-level files in a safe user folder."""
    folder = resolve_user_folder(folder_name_or_path or "downloads", allowed_roots=allowed_roots)
    if folder is None or not folder.is_dir():
        return {"ok": False, "folder": "", "moves": [], "skipped": 0, "error": f"Folder not found or disallowed: '{folder_name_or_path}'."}

    moves: list[dict[str, str]] = []
    skipped = 0
    try:
        entries = sorted(folder.iterdir(), key=lambda x: x.name.lower())
    except OSError as exc:
        return {"ok": False, "folder": str(folder), "moves": [], "skipped": 0, "error": str(exc)}

    for item in entries:
        if not item.is_file() or item.is_symlink():
            continue
        low_name = item.name.lower()
        suf = item.suffix.lower()
        if low_name.startswith(".") or low_name in _SKIP_NAMES or suf in _SKIP_SUFFIXES or is_secret_filename(item.name):
            skipped += 1
            continue
        cat = _EXT_TO_CATEGORY.get(suf, "Other")
        dst = folder / cat / item.name
        if _norm_path(item) == _norm_path(dst):
            continue
        moves.append({"src": str(item), "dst": str(dst), "category": cat, "name": item.name})
    return {"ok": True, "folder": str(folder), "moves": moves, "skipped": skipped, "error": ""}


def _sanitize_folder_name(name: str) -> str:
    clean = re.sub(r'[<>:"/\\|?*]+', " ", (name or "").strip()).strip(" .")
    if clean in {"", ".", ".."}:
        return ""
    return clean[:80]


def execute_file_op(
    op: str,
    *,
    src: str = "",
    dst: str = "",
    name: str = "",
    folder: str = "",
    dry_run: bool = False,
    allowed_roots: list[Path] | None = None,
    undo_path: Path | None = None,
    stop_check=None,
) -> dict[str, Any]:
    """Execute one safe file/folder action with preview, collision safety, and undo journal."""
    act = (op or "").strip().lower()
    u_path = undo_path or DEFAULT_UNDO_PATH

    if act == "sort":
        plan = plan_sort_folder(folder or "downloads", allowed_roots=allowed_roots)
        if not plan["ok"]:
            return {"ok": False, "op": "sort", "message": plan["error"], "plan": plan, "moved": 0}
        moves = plan["moves"]
        if not moves:
            return {"ok": True, "op": "sort", "message": f"Nothing to sort in {plan['folder']} ({plan['skipped']} skipped).", "plan": plan, "moved": 0}
        if dry_run:
            cats: dict[str, int] = {}
            for m in moves:
                cats[m["category"]] = cats.get(m["category"], 0) + 1
            summary = ", ".join(f"{k}: {v}" for k, v in sorted(cats.items()))
            return {
                "ok": True,
                "op": "sort",
                "dry_run": True,
                "message": f"Would sort {len(moves)} file(s) in {Path(plan['folder']).name} ({summary}); {plan['skipped']} skipped.",
                "plan": plan,
                "moved": 0,
            }
        done_items: list[dict[str, str]] = []
        created_dirs: list[str] = []
        errors: list[str] = []
        for m in moves:
            if callable(stop_check) and stop_check():
                errors.append("Stopped by user (Esc x2).")
                break
            s_path = Path(m["src"])
            d_raw = Path(m["dst"])
            if not s_path.is_file():
                continue
            try:
                if not d_raw.parent.exists():
                    d_raw.parent.mkdir(parents=True, exist_ok=True)
                    created_dirs.append(str(d_raw.parent))
                final_dst = _unique_dest(d_raw)
                shutil.move(str(s_path), str(final_dst))
                done_items.append({"src": str(s_path), "dst": str(final_dst)})
            except Exception as exc:
                errors.append(f"{s_path.name}: {exc}")
        if done_items:
            _record_undo({"op": "sort", "ts": time.time(), "moves": done_items, "created_dirs": created_dirs}, u_path)
        msg = f"Sorted {len(done_items)} file(s) in {Path(plan['folder']).name}."
        if errors:
            msg += f" ({len(errors)} error(s): {errors[0]})"
        return {"ok": bool(done_items) or not errors, "op": "sort", "message": msg, "moved": len(done_items), "errors": errors}

    if act == "mkdir":
        raw_input = (name or src).strip().strip('"').strip("'")
        if not raw_input or raw_input.startswith(".") or is_secret_filename(raw_input):
            return {"ok": False, "op": "mkdir", "message": f"Invalid or protected folder name: '{raw_input}'."}
        raw_name = _sanitize_folder_name(raw_input)
        if not raw_name:
            return {"ok": False, "op": "mkdir", "message": "Invalid or missing folder name."}
        base = resolve_user_folder(folder or "downloads", allowed_roots=allowed_roots)
        if base is None:
            return {"ok": False, "op": "mkdir", "message": f"Base folder not allowed or missing: '{folder or 'downloads'}'."}
        target, err = _validate_path(base / raw_name, allowed_roots=allowed_roots)
        if err or target is None:
            return {"ok": False, "op": "mkdir", "message": err}
        if target.exists():
            return {"ok": True, "op": "mkdir", "message": f"Folder already exists: {target}"}
        if dry_run:
            return {"ok": True, "op": "mkdir", "dry_run": True, "message": f"Would create folder: {target}"}
        try:
            target.mkdir(parents=False, exist_ok=True)
        except Exception as exc:
            return {"ok": False, "op": "mkdir", "message": f"Could not create folder: {exc}"}
        _record_undo({"op": "mkdir", "ts": time.time(), "created_dirs": [str(target)]}, u_path)
        return {"ok": True, "op": "mkdir", "message": f"Created folder {target.name} in {base.name}.", "path": str(target)}

    if act in {"move", "copy"}:
        s_path, err = _resolve_item(src, base_folder=folder, allowed_roots=allowed_roots)
        if err or s_path is None:
            return {"ok": False, "op": act, "message": err}
        dst_folder = resolve_user_folder(dst, allowed_roots=allowed_roots)
        if dst_folder is not None:
            cand_dst = dst_folder / s_path.name
        else:
            cand_dst_raw, derr = _validate_path(dst, allowed_roots=allowed_roots)
            if derr or cand_dst_raw is None:
                return {"ok": False, "op": act, "message": derr}
            cand_dst = (cand_dst_raw / s_path.name) if cand_dst_raw.is_dir() else cand_dst_raw
        final_dst, ferr = _validate_path(cand_dst, allowed_roots=allowed_roots)
        if ferr or final_dst is None:
            return {"ok": False, "op": act, "message": ferr}
        if _norm_path(s_path) == _norm_path(final_dst):
            return {"ok": False, "op": act, "message": "Source and destination are identical."}
        final_dst = _unique_dest(final_dst)
        if dry_run:
            return {"ok": True, "op": act, "dry_run": True, "message": f"Would {act} '{s_path.name}' -> '{final_dst}'."}
        try:
            final_dst.parent.mkdir(parents=True, exist_ok=True)
            if act == "move":
                shutil.move(str(s_path), str(final_dst))
                _record_undo({"op": "move", "ts": time.time(), "moves": [{"src": str(s_path), "dst": str(final_dst)}]}, u_path)
            else:
                if s_path.is_dir():
                    shutil.copytree(str(s_path), str(final_dst))
                else:
                    shutil.copy2(str(s_path), str(final_dst))
                _record_undo({"op": "copy", "ts": time.time(), "created": [str(final_dst)]}, u_path)
        except Exception as exc:
            return {"ok": False, "op": act, "message": f"{act.title()} failed: {exc}"}
        return {"ok": True, "op": act, "message": f"{'Moved' if act == 'move' else 'Copied'} '{s_path.name}' -> '{final_dst}'.", "dst": str(final_dst)}

    if act == "rename":
        s_path, err = _resolve_item(src, base_folder=folder, allowed_roots=allowed_roots)
        if err or s_path is None:
            return {"ok": False, "op": "rename", "message": err}
        raw_target = (name or dst).strip().strip('"').strip("'")
        if not raw_target or raw_target.startswith(".") or is_secret_filename(raw_target):
            return {"ok": False, "op": "rename", "message": f"Refused renaming to protected name '{raw_target}'."}
        new_name = _sanitize_folder_name(raw_target)
        if not new_name:
            return {"ok": False, "op": "rename", "message": "Invalid new name."}
        # Preserve extension for files when user omits it.
        if s_path.is_file() and not Path(new_name).suffix and s_path.suffix:
            new_name = new_name + s_path.suffix
        if is_secret_filename(new_name):
            return {"ok": False, "op": "rename", "message": f"Refused renaming to protected name '{new_name}'."}
        final_dst, derr = _validate_path(s_path.with_name(new_name), allowed_roots=allowed_roots)
        if derr or final_dst is None:
            return {"ok": False, "op": "rename", "message": derr}
        if final_dst.exists():
            return {"ok": False, "op": "rename", "message": f"Target already exists: '{final_dst.name}'."}
        if dry_run:
            return {"ok": True, "op": "rename", "dry_run": True, "message": f"Would rename '{s_path.name}' -> '{final_dst.name}'."}
        try:
            s_path.rename(final_dst)
            _record_undo({"op": "rename", "ts": time.time(), "moves": [{"src": str(s_path), "dst": str(final_dst)}]}, u_path)
        except Exception as exc:
            return {"ok": False, "op": "rename", "message": f"Rename failed: {exc}"}
        return {"ok": True, "op": "rename", "message": f"Renamed '{s_path.name}' -> '{final_dst.name}'.", "dst": str(final_dst)}

    if act == "trash":
        s_path, err = _resolve_item(src, base_folder=folder, allowed_roots=allowed_roots)
        if err or s_path is None:
            return {"ok": False, "op": "trash", "message": err}
        if dry_run:
            return {"ok": True, "op": "trash", "dry_run": True, "message": f"Would move '{s_path}' to Recycle Bin."}
        ok, msg = _send_to_recycle_bin(s_path)
        return {"ok": ok, "op": "trash", "message": msg}

    if act == "undo":
        hist = _load_undo(u_path)
        if not hist:
            return {"ok": False, "op": "undo", "message": "Nothing to undo in file history."}
        last = hist[-1]
        if dry_run:
            return {"ok": True, "op": "undo", "dry_run": True, "message": f"Would undo last '{last.get('op')}' operation."}
        undone = 0
        errs: list[str] = []
        for mv in reversed(last.get("moves") or []):
            cur_dst = Path(mv["dst"])
            orig_src = Path(mv["src"])
            if not cur_dst.exists():
                errs.append(f"Missing: {cur_dst.name}")
                continue
            try:
                back = _unique_dest(orig_src)
                back.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(cur_dst), str(back))
                undone += 1
            except Exception as exc:
                errs.append(f"{cur_dst.name}: {exc}")
        for created in reversed(last.get("created") or []):
            cp = Path(created)
            if cp.exists():
                ok_t, msg_t = _send_to_recycle_bin(cp)
                if ok_t:
                    undone += 1
                else:
                    errs.append(msg_t)
        for d in reversed(last.get("created_dirs") or []):
            dp = Path(d)
            if dp.is_dir():
                try:
                    dp.rmdir()
                    undone += 1
                except OSError:
                    pass
        hist.pop()
        _atomic_write_json(u_path, hist)
        msg = f"Undid last '{last.get('op')}' ({undone} step(s))."
        if errs:
            msg += f" Warnings: {errs[0]}"
        return {"ok": not errs or undone > 0, "op": "undo", "message": msg, "undone": undone, "errors": errs}

    return {"ok": False, "op": act, "message": f"Unsupported file op: '{op}'."}
