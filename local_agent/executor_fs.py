"""Filesystem lookup and safe file_ops helpers extracted from local_agent.executor."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from .models import ExecutionResult, Intent


def _default_file_roots(folder_hint: str) -> list[Path]:
    from .user_config import extra_media_dirs

    home = Path.home()
    onedrive = home / "OneDrive"
    extra = extra_media_dirs()
    if folder_hint == "screenshots":
        cands = [home / "Pictures" / "Screenshots", onedrive / "Pictures" / "Screenshots", home / "Desktop"]
    elif folder_hint == "downloads":
        cands = [home / "Downloads", onedrive / "Downloads", *extra]
    else:
        cands = [
            home / "Downloads",
            home / "Desktop",
            home / "Documents",
            onedrive / "Desktop",
            onedrive / "Documents",
            home / "Pictures" / "Screenshots",
            *extra,
            home / "Videos",
        ]
    seen: set[str] = set()
    out: list[Path] = []
    for p in cands:
        key = str(p).lower()
        if p.exists() and key not in seen:
            seen.add(key)
            out.append(p)
    return out


_EXT_ALIASES: dict[str, set[str]] = {
    "pdf": {".pdf"},
    "doc": {".doc", ".docx"},
    "docx": {".doc", ".docx"},
    "xls": {".xls", ".xlsx", ".csv"},
    "xlsx": {".xls", ".xlsx", ".csv"},
    "csv": {".csv"},
    "ppt": {".ppt", ".pptx"},
    "pptx": {".ppt", ".pptx"},
    "txt": {".txt", ".md", ".log"},
    "image": {".png", ".jpg", ".jpeg", ".webp", ".bmp"},
}
_TEMP_FILE_SUFFIXES = frozenset({".tmp", ".crdownload", ".part", ".partial", ".ini", ".lnk"})
_SECRET_FILE_RE = re.compile(
    r"(?:^\.env(?:\..*)?$|\.pem$|\.key$|\.p12$|\.pfx$|^id_rsa|^id_ed25519|^credentials(?:\.json)?$|^secrets?\.)",
    re.I,
)


def _readonly_file_roots(folder_hint: str) -> list[Path]:
    home = Path.home()
    onedrive = home / "OneDrive"
    hint = (folder_hint or "all").lower()
    if hint == "screenshots":
        cands = [home / "Pictures" / "Screenshots", onedrive / "Pictures" / "Screenshots", home / "Desktop"]
    elif hint == "downloads":
        cands = [home / "Downloads", onedrive / "Downloads"]
    elif hint == "desktop":
        cands = [home / "Desktop", onedrive / "Desktop"]
    elif hint == "documents":
        cands = [home / "Documents", onedrive / "Documents"]
    else:
        cands = [home / "Downloads", home / "Desktop", home / "Documents", onedrive / "Desktop", onedrive / "Documents"]
    seen: set[str] = set()
    out: list[Path] = []
    for p in cands:
        key = str(p).lower()
        if p.exists() and key not in seen:
            seen.add(key)
            out.append(p)
    return out


def find_files_readonly(
    query: str = "",
    folder: str = "all",
    ext: str = "",
    limit: int = 10,
    *,
    search_roots: list[Path] | None = None,
) -> list[dict[str, Any]]:
    """List matching recent files under Downloads/Desktop/Documents (skips dotfiles/secrets, never opens)."""
    roots = search_roots if search_roots is not None else _readonly_file_roots(folder)
    ext_hint = (ext or "").lower().lstrip(".")
    allowed_exts = _EXT_ALIASES.get(ext_hint, {f".{ext_hint}"} if ext_hint else set())
    if (folder or "").lower() == "screenshots" and not allowed_exts:
        allowed_exts = _EXT_ALIASES["image"]
    kw = (query or "").lower().strip()
    kw_tokens = [t for t in re.split(r"[\s_\-.]+", kw) if len(t) >= 2]
    cap = max(1, min(50, int(limit)))

    candidates: list[tuple[int, float, Path, int]] = []
    scanned = 0
    for root in roots:
        if not root.exists():
            continue
        stack: list[tuple[Path, int]] = [(root, 0)]
        while stack and scanned < 1500:
            cur, depth = stack.pop()
            try:
                with os.scandir(cur) as it:
                    for entry in it:
                        scanned += 1
                        name = entry.name
                        if name.startswith(".") or _SECRET_FILE_RE.search(name):
                            continue
                        p = Path(entry.path)
                        if entry.is_dir(follow_symlinks=False):
                            if depth < 2 and name.lower() not in {"node_modules", ".git", "__pycache__"}:
                                stack.append((p, depth + 1))
                            continue
                        if p.suffix.lower() in _TEMP_FILE_SUFFIXES:
                            continue
                        if allowed_exts and p.suffix.lower() not in allowed_exts:
                            continue
                        low_name = name.lower()
                        if kw_tokens and not all(tok in low_name for tok in kw_tokens):
                            continue
                        try:
                            st = entry.stat(follow_symlinks=False)
                        except OSError:
                            continue
                        exact_bonus = 1 if (kw and kw in low_name) else 0
                        candidates.append((exact_bonus, st.st_mtime, p, int(st.st_size)))
            except OSError:
                continue

    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [
        {"name": p.name, "path": str(p), "size": sz, "mtime": round(mt, 2)}
        for _, mt, p, sz in candidates[:cap]
    ]


def find_file(executor: Any, intent: Intent, *, search_roots: list[Path] | None = None) -> ExecutionResult:
    folder_hint = str(intent.args.get("folder") or "all").lower()
    ext_hint = str(intent.args.get("ext") or "").lower().lstrip(".")
    kw = str(intent.args.get("keywords") or "").lower().strip()
    roots = search_roots if search_roots is not None else _default_file_roots(folder_hint)
    if not roots:
        return ExecutionResult(False, "No Downloads, Desktop, or Documents folders found.", verified=True)

    allowed_exts = _EXT_ALIASES.get(ext_hint, {f".{ext_hint}"} if ext_hint else set())
    if folder_hint == "screenshots" and not allowed_exts:
        allowed_exts = _EXT_ALIASES["image"]
    kw_tokens = [t for t in re.split(r"[\s_\-.]+", kw) if len(t) >= 2]

    candidates: list[tuple[int, float, Path]] = []
    scanned = 0
    for root in roots:
        if not root.exists():
            continue
        stack: list[tuple[Path, int]] = [(root, 0)]
        while stack and scanned < 1500:
            cur, depth = stack.pop()
            try:
                with os.scandir(cur) as it:
                    for entry in it:
                        scanned += 1
                        name = entry.name
                        if name.startswith(".") or _SECRET_FILE_RE.search(name):
                            continue
                        p = Path(entry.path)
                        if entry.is_dir(follow_symlinks=False):
                            if depth < 2 and name.lower() not in {"node_modules", ".git", "__pycache__"}:
                                stack.append((p, depth + 1))
                            continue
                        if p.suffix.lower() in _TEMP_FILE_SUFFIXES:
                            continue
                        if allowed_exts and p.suffix.lower() not in allowed_exts:
                            continue
                        low_name = name.lower()
                        if kw_tokens and not all(tok in low_name for tok in kw_tokens):
                            continue
                        try:
                            mtime = entry.stat().st_mtime
                        except OSError:
                            continue
                        exact_bonus = 1 if (kw and kw in low_name) else 0
                        candidates.append((exact_bonus, mtime, p))
            except OSError:
                continue

    if not candidates:
        label = kw or ext_hint or folder_hint
        executor._status(f"File not found: {label[:24]}", "#f59e0b")
        return ExecutionResult(False, f"No matching recent file found for '{label}'.", verified=True)

    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    best = candidates[0][2]
    resolved_best = best.resolve(strict=False)
    if _SECRET_FILE_RE.search(best.name) or _SECRET_FILE_RE.search(resolved_best.name):
        executor._status("Blocked secret file", "#ef4444")
        return ExecutionResult(False, f"Refused to open sensitive file '{best.name}'.", verified=True, action_taken="find_file_blocked")
    executor._status(f"Opening {best.name[:32]}", "#38bdf8")
    try:
        os.startfile(str(best))  # type: ignore[attr-defined]
    except Exception as exc:
        executor._status("File open failed", "#ef4444")
        return ExecutionResult(False, f"Found '{best.name}' but failed to open: {exc}", verified=False)
    executor._pulse_here(best.name[:20], pulse=True)
    executor._status(f"Opened {best.name[:32]}", "#22c55e")
    return ExecutionResult(True, f"Opened {best.name}", verified=True, action_taken="find_file")


def file_ops(executor: Any, intent: Intent) -> ExecutionResult:
    """Execute safe local file/folder organization via file_ops worker."""
    from .file_ops import execute_file_op

    act = (intent.target or "").strip().lower()
    res = execute_file_op(
        act,
        src=str(intent.args.get("src") or ""),
        dst=str(intent.args.get("dst") or ""),
        name=str(intent.args.get("name") or ""),
        folder=str(intent.args.get("folder") or ""),
        dry_run=bool(intent.args.get("dry_run", False)),
        stop_check=lambda: executor.killswitch.stopped,
    )
    ok = bool(res.get("ok"))
    msg = str(res.get("message") or f"file_ops:{act}")
    executor._status(msg[:38], "#22c55e" if ok else "#f59e0b")
    return ExecutionResult(ok, msg, verified=True, action_taken="file_ops")
