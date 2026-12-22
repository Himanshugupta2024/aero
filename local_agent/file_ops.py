"""Safe local file and folder organizer worker (dry-run preview, Recycle Bin, undo journal)."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import time
import zipfile
from ctypes import wintypes
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from .brain import DEFAULT_HOME_DIR
from .mcp_client import is_secret_filename

DEFAULT_UNDO_PATH = DEFAULT_HOME_DIR / "file_undo.json"
_MAX_UNDO_ENTRIES = 25

_SKIP_SUFFIXES = frozenset({".tmp", ".crdownload", ".part", ".partial", ".ini", ".lnk"})
_SKIP_NAMES = frozenset({"desktop.ini", "thumbs.db", ".ds_store"})
_PROTECTED_DIR_NAMES = frozenset({".ssh", ".aws", ".gnupg", ".kube", ".docker", ".aero", ".gemini"})
_EXTRA_SECRET_NAMES = frozenset(
    {
        "brain.json",
        "mcp.json",
        "mcp_allowlist.json",
        "contacts.json",
        "mic.json",
        "credentials.json",
        "google_credentials.json",
        "google_token.json",
        "desktop_state.json",
        "utterances.jsonl",
        "memory.sqlite",
        "clipboard.sqlite",
        "autoapply_policy.json",
        "candidate_profile.json",
        ".npmrc",
        ".netrc",
        ".pypirc",
        ".git-credentials",
    }
)
_IO_CHUNK_BYTES = 64 * 1024
_DEFAULT_MAX_ARCHIVE_BYTES = 256 * 1024 * 1024
_DEFAULT_MAX_ARCHIVE_ENTRIES = 5000
_DEFAULT_MAX_ZIP_RATIO = 100.0
_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")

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


def _is_link_or_junction(path: Path) -> bool:
    """Return True for symlinks and NTFS junctions without following them."""
    try:
        if path.is_symlink():
            return True
        if hasattr(os.path, "isjunction") and os.path.isjunction(path):
            return True
    except OSError:
        return True
    return False


def _is_secret_name(name: str) -> bool:
    return bool(is_secret_filename(name) or name.lower() in _EXTRA_SECRET_NAMES)


def _has_protected_segment(parts: tuple[str, ...] | list[str]) -> bool:
    for part in parts:
        if part.lower() in _PROTECTED_DIR_NAMES:
            return True
    return False


def _is_protected_path(path: Path, *, explicit_roots: bool) -> bool:
    if _is_secret_name(path.name):
        return True
    if _has_protected_segment(path.parts):
        return True
    norm = _norm_path(path)
    for blk in _hard_blocked_dirs(include_appdata=not explicit_roots):
        if _is_inside(norm, blk):
            return True
    return False


def _has_link_ancestor(path: Path, stop_at: Path) -> bool:
    """Return True if any directory component strictly below stop_at up to path is a link/junction."""
    stop_norm = _norm_path(stop_at)
    cur = path
    while True:
        cur_norm = _norm_path(cur)
        if cur_norm == stop_norm:
            return False
        if _is_link_or_junction(cur):
            return True
        parent = cur.parent
        if parent == cur:
            return False
        cur = parent


def _safe_zip_member_parts(member_name: str) -> tuple[list[str] | None, str]:
    """Validate a zip entry name against zip-slip, absolute paths, and ADS colons."""
    if "\x00" in member_name:
        return None, f"Unsafe archive member containing NUL byte: {member_name!r}"
    if member_name.startswith(("/", "\\")) or _DRIVE_PREFIX_RE.match(member_name):
        return None, f"Unsafe absolute archive member path: {member_name}"
    if PurePosixPath(member_name).is_absolute() or PureWindowsPath(member_name).is_absolute():
        return None, f"Unsafe absolute archive member path: {member_name}"
    norm_name = member_name.replace("\\", "/")
    raw_segments = norm_name.split("/")
    if ".." in raw_segments or ".." in Path(member_name).parts:
        return None, f"Unsafe archive member path traversal: {member_name}"
    parts: list[str] = []
    for seg in raw_segments:
        if seg in ("", "."):
            continue
        if ":" in seg:
            return None, f"Unsafe archive member containing colon: {member_name}"
        parts.append(seg)
    return parts, ""


def zip_folder_or_file(
    src: Path,
    dst_zip: Path,
    *,
    allowed_roots: list[Path] | None = None,
    max_bytes: int = _DEFAULT_MAX_ARCHIVE_BYTES,
    max_entries: int = _DEFAULT_MAX_ARCHIVE_ENTRIES,
) -> dict[str, Any]:
    """Safely archive a file or folder to a CRC-checked zip using atomic temp->replace.

    Skips secret/protected files and symlinks/junctions. Reports uncompressed bytes archived.
    `undo_id` is None because `_record_undo` stores un-ID'd history in ~/.aero/file_undo.json.
    """
    dst_str = str(dst_zip) if dst_zip is not None else ""
    src_str = str(src) if src is not None else ""

    def _fail(msg: str, path_out: str = dst_str, skipped_out: int = 0) -> dict[str, Any]:
        return {
            "ok": False,
            "path": path_out,
            "entries": 0,
            "bytes": 0,
            "skipped": skipped_out,
            "undo_id": None,
            "error": msg,
        }

    if max_bytes <= 0 or max_entries <= 0:
        return _fail("max_bytes and max_entries must be positive integers.")
    if not src_str.strip() or "\x00" in src_str:
        return _fail("Invalid source path.")
    if not dst_str.strip() or "\x00" in dst_str:
        return _fail("Invalid destination zip path.")

    src_raw = Path(src_str).expanduser()
    dst_raw = Path(dst_str).expanduser()
    if _is_link_or_junction(src_raw):
        return _fail(f"Refused symlink or junction source: '{src_raw}'.")
    if _is_link_or_junction(dst_raw):
        return _fail(f"Refused symlink or junction destination: '{dst_raw}'.")

    explicit_roots = allowed_roots is not None
    src_resolved, err = _validate_path(src_raw, allowed_roots=allowed_roots, allow_root_itself=True)
    if err or src_resolved is None:
        return _fail(err)
    if _is_protected_path(src_resolved, explicit_roots=explicit_roots):
        return _fail(f"Refused protected source path: '{src_resolved}'.")
    if not src_resolved.exists():
        return _fail(f"Source path not found: '{src_resolved}'.")
    if not (src_resolved.is_file() or src_resolved.is_dir()):
        return _fail(f"Source path is neither a regular file nor directory: '{src_resolved}'.")

    dst_resolved, derr = _validate_path(dst_raw, allowed_roots=allowed_roots, allow_root_itself=False)
    if derr or dst_resolved is None:
        return _fail(derr)
    if _is_protected_path(dst_resolved, explicit_roots=explicit_roots):
        return _fail(f"Refused protected destination path: '{dst_resolved}'.", path_out=str(dst_resolved))
    if dst_resolved.exists() and dst_resolved.is_dir():
        return _fail(f"Destination zip path is a directory: '{dst_resolved}'.", path_out=str(dst_resolved))
    if _norm_path(dst_resolved) == _norm_path(src_resolved):
        return _fail("Source and destination zip path are identical.", path_out=str(dst_resolved))

    blocked_dirs = _hard_blocked_dirs(include_appdata=not explicit_roots)
    dst_norm = _norm_path(dst_resolved)
    src_norm = _norm_path(src_resolved)

    targets: list[tuple[Path, str, os.stat_result]] = []
    skipped = 0
    declared_total = 0

    if src_resolved.is_file():
        try:
            st = os.lstat(src_resolved)
        except OSError as exc:
            return _fail(f"Cannot stat source file: {exc}", path_out=str(dst_resolved))
        if not stat.S_ISREG(st.st_mode):
            return _fail("Source is not a regular file.", path_out=str(dst_resolved))
        if st.st_size > max_bytes:
            return _fail(f"Source file exceeds max_bytes limit ({st.st_size} > {max_bytes}).", path_out=str(dst_resolved))
        targets.append((src_resolved, src_resolved.name, st))
        declared_total = st.st_size
    else:
        for dirpath, dirnames, filenames in os.walk(src_resolved, topdown=True, followlinks=False):
            dp_root = Path(dirpath)
            dirnames.sort(key=str.lower)
            filenames.sort(key=str.lower)
            keep_dirs: list[str] = []
            for dname in dirnames:
                dp = dp_root / dname
                if _is_link_or_junction(dp) or dname.lower() in _PROTECTED_DIR_NAMES:
                    skipped += 1
                    continue
                if any(_is_inside(_norm_path(dp), blk) for blk in blocked_dirs):
                    skipped += 1
                    continue
                keep_dirs.append(dname)
            dirnames[:] = keep_dirs

            for fname in filenames:
                fp = dp_root / fname
                if _is_link_or_junction(fp):
                    skipped += 1
                    continue
                if _norm_path(fp) == dst_norm:
                    skipped += 1
                    continue
                if _is_secret_name(fname) or any(_is_inside(_norm_path(fp), blk) for blk in blocked_dirs):
                    skipped += 1
                    continue
                try:
                    fp_resolved = fp.resolve()
                except OSError:
                    skipped += 1
                    continue
                if not _is_inside(_norm_path(fp_resolved), src_norm):
                    skipped += 1
                    continue
                if _is_protected_path(fp_resolved, explicit_roots=explicit_roots):
                    skipped += 1
                    continue
                try:
                    st = os.lstat(fp)
                except OSError:
                    skipped += 1
                    continue
                if not stat.S_ISREG(st.st_mode):
                    skipped += 1
                    continue
                if len(targets) + 1 > max_entries:
                    return _fail(
                        f"Archive exceeds max_entries limit ({len(targets) + 1} > {max_entries}).",
                        path_out=str(dst_resolved),
                        skipped_out=skipped,
                    )
                if declared_total + st.st_size > max_bytes:
                    return _fail(
                        f"Archive exceeds max_bytes limit ({declared_total + st.st_size} > {max_bytes}).",
                        path_out=str(dst_resolved),
                        skipped_out=skipped,
                    )
                arcname = fp.relative_to(src_resolved).as_posix()
                _, arc_err = _safe_zip_member_parts(arcname)
                if arc_err:
                    skipped += 1
                    continue
                targets.append((fp, arcname, st))
                declared_total += st.st_size

    tmp_path: Path | None = None
    bytes_written = 0
    try:
        dst_resolved.parent.mkdir(parents=True, exist_ok=True)
        fd, raw_tmp = tempfile.mkstemp(prefix=".aero_zip_", suffix=".tmp", dir=str(dst_resolved.parent))
        os.close(fd)
        tmp_path = Path(raw_tmp)

        with zipfile.ZipFile(tmp_path, mode="w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
            for fp, arcname, st in targets:
                mtime = time.localtime(st.st_mtime)
                date_tuple = mtime[:6] if mtime.tm_year >= 1980 else (1980, 1, 1, 0, 0, 0)
                zinfo = zipfile.ZipInfo(arcname, date_time=date_tuple)
                zinfo.compress_type = zipfile.ZIP_DEFLATED
                zinfo.external_attr = (stat.S_IFREG | (stat.S_IMODE(st.st_mode) & 0o777)) << 16
                with fp.open("rb") as rf, zf.open(zinfo, "w") as wf:
                    while True:
                        chunk = rf.read(_IO_CHUNK_BYTES)
                        if not chunk:
                            break
                        bytes_written += len(chunk)
                        if bytes_written > max_bytes:
                            raise ValueError(f"Archive exceeded max_bytes limit while reading ({bytes_written} > {max_bytes}).")
                        wf.write(chunk)

        with zipfile.ZipFile(tmp_path, mode="r") as zf_check:
            bad_member = zf_check.testzip()
            if bad_member is not None:
                raise ValueError(f"CRC check failed for archive member '{bad_member}'.")

        os.replace(tmp_path, dst_resolved)
        tmp_path = None
    except Exception as exc:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        return _fail(str(exc), path_out=str(dst_resolved), skipped_out=skipped)

    return {
        "ok": True,
        "path": str(dst_resolved),
        "entries": len(targets),
        "bytes": bytes_written,
        "skipped": skipped,
        "undo_id": None,
        "error": "",
    }


def unzip_archive(
    src_zip: Path,
    dst_dir: Path,
    *,
    allowed_roots: list[Path] | None = None,
    max_bytes: int = _DEFAULT_MAX_ARCHIVE_BYTES,
    max_entries: int = _DEFAULT_MAX_ARCHIVE_ENTRIES,
    max_ratio: float = _DEFAULT_MAX_ZIP_RATIO,
) -> dict[str, Any]:
    """Safely extract a zip archive with zip-slip, symlink, and zip-bomb guards.

    All entries are pre-flight validated before any file is written. Secret/protected
    member names are skipped. `undo_id` is None (see zip_folder_or_file).
    """
    dst_str = str(dst_dir) if dst_dir is not None else ""
    src_str = str(src_zip) if src_zip is not None else ""

    def _fail(msg: str, dst_out: str = dst_str, skipped_out: int = 0) -> dict[str, Any]:
        return {
            "ok": False,
            "dst": dst_out,
            "extracted": 0,
            "bytes": 0,
            "skipped": skipped_out,
            "undo_id": None,
            "error": msg,
        }

    if max_bytes <= 0 or max_entries <= 0 or max_ratio <= 0:
        return _fail("max_bytes, max_entries, and max_ratio must be positive.")
    if not src_str.strip() or "\x00" in src_str:
        return _fail("Invalid archive path.")
    if not dst_str.strip() or "\x00" in dst_str:
        return _fail("Invalid destination directory path.")

    src_raw = Path(src_str).expanduser()
    dst_raw = Path(dst_str).expanduser()
    if _is_link_or_junction(src_raw):
        return _fail(f"Refused symlink or junction archive: '{src_raw}'.")
    if _is_link_or_junction(dst_raw):
        return _fail(f"Refused symlink or junction destination: '{dst_raw}'.")

    explicit_roots = allowed_roots is not None
    src_resolved, err = _validate_path(src_raw, allowed_roots=allowed_roots, allow_root_itself=False)
    if err or src_resolved is None:
        return _fail(err)
    if _is_protected_path(src_resolved, explicit_roots=explicit_roots):
        return _fail(f"Refused protected archive path: '{src_resolved}'.")
    if not src_resolved.is_file():
        return _fail(f"Archive file not found: '{src_resolved}'.")

    dst_resolved, derr = _validate_path(dst_raw, allowed_roots=allowed_roots, allow_root_itself=True)
    if derr or dst_resolved is None:
        return _fail(derr)
    if _is_protected_path(dst_resolved, explicit_roots=explicit_roots):
        return _fail(f"Refused protected destination directory: '{dst_resolved}'.", dst_out=str(dst_resolved))
    if dst_resolved.exists() and not dst_resolved.is_dir():
        return _fail(f"Destination path is not a directory: '{dst_resolved}'.", dst_out=str(dst_resolved))

    try:
        zip_disk_size = max(1, os.lstat(src_resolved).st_size)
    except OSError as exc:
        return _fail(f"Cannot stat archive: {exc}", dst_out=str(dst_resolved))

    skipped = 0
    extracted = 0
    extracted_bytes = 0
    created_files: list[Path] = []
    created_dirs: list[Path] = []
    tmp_path: Path | None = None

    try:
        with zipfile.ZipFile(src_resolved, mode="r") as zf:
            infos = zf.infolist()
            if len(infos) > max_entries:
                return _fail(
                    f"Archive contains too many entries ({len(infos)} > {max_entries}).",
                    dst_out=str(dst_resolved),
                )

            plan: list[tuple[zipfile.ZipInfo, Path, bool]] = []
            total_declared = 0
            total_compressed = 0

            for info in infos:
                mode_type = (info.external_attr >> 16) & 0o170000
                if mode_type == 0o120000:
                    return _fail(f"Rejected symlink entry in archive: {info.filename}", dst_out=str(dst_resolved))
                if mode_type not in (0, 0o100000, 0o040000):
                    return _fail(f"Rejected special file entry in archive: {info.filename}", dst_out=str(dst_resolved))

                parts, perr = _safe_zip_member_parts(info.filename)
                if perr or parts is None:
                    return _fail(perr, dst_out=str(dst_resolved))

                if info.file_size < 0 or info.compress_size < 0:
                    return _fail(f"Invalid negative size in archive member: {info.filename}", dst_out=str(dst_resolved))
                if info.file_size > max_bytes:
                    return _fail(
                        f"Archive member '{info.filename}' exceeds max_bytes limit ({info.file_size} > {max_bytes}).",
                        dst_out=str(dst_resolved),
                    )
                total_declared += int(info.file_size)
                total_compressed += int(info.compress_size)
                if total_declared > max_bytes:
                    return _fail(
                        f"Archive exceeds max_bytes uncompressed limit ({total_declared} > {max_bytes}).",
                        dst_out=str(dst_resolved),
                    )
                if info.file_size > 0:
                    if info.compress_size == 0 or (info.file_size / info.compress_size) > max_ratio:
                        return _fail(
                            f"Rejected zip-bomb compression ratio on member '{info.filename}'.",
                            dst_out=str(dst_resolved),
                        )

                if not parts:
                    continue

                target = dst_resolved.joinpath(*parts)
                target_resolved = target.resolve(strict=False)
                if not target_resolved.is_relative_to(dst_resolved):
                    return _fail(
                        f"Rejected zip-slip path escaping destination: {info.filename}",
                        dst_out=str(dst_resolved),
                    )
                if _has_link_ancestor(target, dst_resolved):
                    return _fail(
                        f"Rejected extraction through symlink/junction path: {info.filename}",
                        dst_out=str(dst_resolved),
                    )

                is_dir_entry = info.is_dir() or mode_type == 0o040000
                if _has_protected_segment(parts) or (not is_dir_entry and _is_secret_name(parts[-1])):
                    skipped += 1
                    continue
                plan.append((info, target, is_dir_entry))

            if total_declared > 0:
                if total_compressed == 0 or (total_declared / total_compressed) > max_ratio:
                    return _fail("Rejected archive exceeding max compression ratio.", dst_out=str(dst_resolved))

            def _ensure_dir(dpath: Path) -> None:
                missing: list[Path] = []
                cur = dpath
                while not cur.exists():
                    missing.append(cur)
                    if _norm_path(cur) == _norm_path(dst_resolved) or cur.parent == cur:
                        break
                    cur = cur.parent
                dpath.mkdir(parents=True, exist_ok=True)
                created_dirs.extend(missing)

            _ensure_dir(dst_resolved)

            for info, target, is_dir_entry in plan:
                if is_dir_entry:
                    if target.exists() and not target.is_dir():
                        raise ValueError(f"Cannot create directory over existing file: '{target.name}'.")
                    _ensure_dir(target)
                    continue

                if _is_link_or_junction(target) or _has_link_ancestor(target.parent, dst_resolved):
                    raise ValueError(f"Refused writing through symlink/junction: '{info.filename}'.")
                if target.exists() and target.is_dir():
                    raise ValueError(f"Cannot overwrite directory with file: '{info.filename}'.")

                _ensure_dir(target.parent)
                existed_before = target.exists()
                fd, raw_tmp = tempfile.mkstemp(prefix=".aero_unzip_", suffix=".tmp", dir=str(target.parent))
                os.close(fd)
                tmp_path = Path(raw_tmp)

                entry_bytes = 0
                entry_cap_ratio = max(1, int(info.compress_size)) * max_ratio
                with zf.open(info, mode="r") as rf, tmp_path.open("wb") as wf:
                    while True:
                        chunk = rf.read(_IO_CHUNK_BYTES)
                        if not chunk:
                            break
                        entry_bytes += len(chunk)
                        extracted_bytes += len(chunk)
                        if extracted_bytes > max_bytes:
                            raise ValueError(f"Archive exceeded max_bytes limit during extraction ({extracted_bytes} > {max_bytes}).")
                        if entry_bytes > 0 and (
                            info.compress_size == 0
                            or entry_bytes > entry_cap_ratio
                            or extracted_bytes > zip_disk_size * max_ratio
                        ):
                            raise ValueError(f"Rejected zip-bomb stream ratio on member '{info.filename}'.")
                        wf.write(chunk)

                os.replace(tmp_path, target)
                tmp_path = None
                if not existed_before:
                    created_files.append(target)
                extracted += 1
    except Exception as exc:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        for cf in reversed(created_files):
            try:
                cf.unlink(missing_ok=True)
            except OSError:
                pass
        for cd in sorted(set(created_dirs), key=lambda p: len(p.parts), reverse=True):
            try:
                cd.rmdir()
            except OSError:
                pass
        return _fail(str(exc), dst_out=str(dst_resolved), skipped_out=skipped)

    return {
        "ok": True,
        "dst": str(dst_resolved),
        "extracted": extracted,
        "bytes": extracted_bytes,
        "skipped": skipped,
        "undo_id": None,
        "error": "",
    }


def _sha256_file(path: Path, max_bytes: int) -> str | None:
    h = hashlib.sha256()
    seen = 0
    try:
        with path.open("rb") as fh:
            while True:
                chunk = fh.read(_IO_CHUNK_BYTES)
                if not chunk:
                    break
                seen += len(chunk)
                if seen > max_bytes:
                    return None
                h.update(chunk)
    except OSError:
        return None
    return h.hexdigest()


def find_duplicate_files(
    root: Path,
    *,
    allowed_roots: list[Path] | None = None,
    recursive: bool = True,
    max_files: int = _DEFAULT_MAX_ARCHIVE_ENTRIES,
    max_bytes_per_file: int = _DEFAULT_MAX_ARCHIVE_BYTES,
) -> dict[str, Any]:
    """Find duplicate regular files under root using size buckets then streaming SHA-256.

    Strictly read-only (never deletes or modifies files). Skips secret/protected files and symlinks.
    """
    root_str = str(root) if root is not None else ""

    def _fail(msg: str, out_root: str = root_str) -> dict[str, Any]:
        return {"ok": False, "root": out_root, "scanned": 0, "groups": [], "error": msg}

    if max_files <= 0 or max_bytes_per_file <= 0:
        return _fail("max_files and max_bytes_per_file must be positive integers.")
    if not root_str.strip() or "\x00" in root_str:
        return _fail("Invalid root path.")

    root_raw = Path(root_str).expanduser()
    if _is_link_or_junction(root_raw):
        return _fail(f"Refused symlink or junction root: '{root_raw}'.")

    explicit_roots = allowed_roots is not None
    root_resolved, err = _validate_path(root_raw, allowed_roots=allowed_roots, allow_root_itself=True)
    if err or root_resolved is None:
        return _fail(err)
    if _is_protected_path(root_resolved, explicit_roots=explicit_roots):
        return _fail(f"Refused protected root path: '{root_resolved}'.", out_root=str(root_resolved))
    if not root_resolved.is_dir():
        return _fail(f"Root directory not found: '{root_resolved}'.", out_root=str(root_resolved))

    blocked_dirs = _hard_blocked_dirs(include_appdata=not explicit_roots)
    root_norm = _norm_path(root_resolved)
    size_buckets: dict[int, list[Path]] = {}
    scanned = 0

    def _consider_file(fp: Path) -> bool:
        nonlocal scanned
        if scanned >= max_files:
            return False
        if _is_link_or_junction(fp):
            return True
        if _is_secret_name(fp.name) or any(_is_inside(_norm_path(fp), blk) for blk in blocked_dirs):
            return True
        try:
            fp_resolved = fp.resolve()
        except OSError:
            return True
        if not _is_inside(_norm_path(fp_resolved), root_norm):
            return True
        if _is_protected_path(fp_resolved, explicit_roots=explicit_roots):
            return True
        try:
            st = os.lstat(fp)
        except OSError:
            return True
        if not stat.S_ISREG(st.st_mode):
            return True
        if st.st_size > max_bytes_per_file:
            return True
        size_buckets.setdefault(st.st_size, []).append(fp)
        scanned += 1
        return scanned < max_files

    try:
        if recursive:
            stop = False
            for dirpath, dirnames, filenames in os.walk(root_resolved, topdown=True, followlinks=False):
                dp_root = Path(dirpath)
                dirnames.sort(key=str.lower)
                filenames.sort(key=str.lower)
                keep_dirs: list[str] = []
                for dname in dirnames:
                    dp = dp_root / dname
                    if _is_link_or_junction(dp) or dname.lower() in _PROTECTED_DIR_NAMES:
                        continue
                    if any(_is_inside(_norm_path(dp), blk) for blk in blocked_dirs):
                        continue
                    keep_dirs.append(dname)
                dirnames[:] = keep_dirs

                for fname in filenames:
                    if not _consider_file(dp_root / fname):
                        stop = True
                        break
                if stop:
                    break
        else:
            for item in sorted(root_resolved.iterdir(), key=lambda p: p.name.lower()):
                if not _consider_file(item):
                    break
    except OSError as exc:
        return _fail(str(exc), out_root=str(root_resolved))

    groups: list[dict[str, Any]] = []
    for size_bytes, paths in size_buckets.items():
        if len(paths) < 2:
            continue
        by_hash: dict[str, list[str]] = {}
        for p in paths:
            digest = _sha256_file(p, max_bytes_per_file)
            if digest is None:
                continue
            by_hash.setdefault(digest, []).append(str(p))
        for digest, dup_paths in by_hash.items():
            if len(dup_paths) >= 2:
                groups.append({"sha256": digest, "size_bytes": size_bytes, "paths": sorted(dup_paths)})

    groups.sort(key=lambda g: (-g["size_bytes"], g["sha256"]))
    return {
        "ok": True,
        "root": str(root_resolved),
        "scanned": scanned,
        "groups": groups,
        "error": "",
    }
