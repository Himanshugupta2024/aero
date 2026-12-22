"""Compact OS and known-folder environment context for Aero's planner and file skills.

Uses Windows SHGetKnownFolderPath (via ctypes) for Downloads, Documents, Desktop,
Pictures, and Videos, with OneDrive/Path.home() fallbacks and POSIX-safe degradation.
"""

from __future__ import annotations

import os
import platform
import re
import sys
import time
from pathlib import Path
from typing import Any

# Windows Known Folder GUIDs (FOLDERID_*)
_WIN_FOLDER_GUIDS: dict[str, str] = {
    "Downloads": "{374DE290-123F-4565-9164-39C4925E467B}",
    "Documents": "{FDD39AD0-238F-46AF-ADB4-6C85480369C7}",
    "Desktop": "{B4BFCC3A-DB2C-424C-B029-7FE99A87C641}",
    "Pictures": "{33E28130-4E1E-4676-835A-98395C3BC3BB}",
    "Videos": "{18989B1D-99B5-455B-841C-AB7C74E4DDFC}",
}

_KNOWN_ALIASES: dict[str, tuple[str, str]] = {
    "downloads": ("Downloads", ""),
    "download": ("Downloads", ""),
    "documents": ("Documents", ""),
    "document": ("Documents", ""),
    "docs": ("Documents", ""),
    "desktop": ("Desktop", ""),
    "pictures": ("Pictures", ""),
    "picture": ("Pictures", ""),
    "photos": ("Pictures", ""),
    "videos": ("Videos", ""),
    "video": ("Videos", ""),
    "screenshots": ("Pictures", "Screenshots"),
}

_POSIX_ABS_RE = re.compile(
    r"^/(?:home|users|tmp|var|etc|opt|root|usr|mnt|media)(?:/|$)",
    re.I,
)


def _sh_get_known_folder(name: str) -> Path | None:
    if sys.platform != "win32":
        return None
    guid_str = _WIN_FOLDER_GUIDS.get(name)
    if not guid_str:
        return None
    try:
        import ctypes
        import uuid
        from ctypes import wintypes

        class _GUID(ctypes.Structure):
            _fields_ = [
                ("Data1", wintypes.DWORD),
                ("Data2", wintypes.WORD),
                ("Data3", wintypes.WORD),
                ("Data4", ctypes.c_ubyte * 8),
            ]

        g_bytes = uuid.UUID(guid_str).bytes_le
        guid = _GUID.from_buffer_copy(g_bytes)
        out_ptr = ctypes.c_wchar_p()
        rc = ctypes.windll.shell32.SHGetKnownFolderPath(
            ctypes.byref(guid),
            0,
            None,
            ctypes.byref(out_ptr),
        )
        try:
            if rc == 0 and out_ptr.value:
                return Path(out_ptr.value)
        finally:
            if out_ptr:
                ctypes.windll.ole32.CoTaskMemFree(out_ptr)
    except Exception:
        return None
    return None


def get_known_folders() -> dict[str, str]:
    """Return resolved absolute paths for standard user folders."""
    home = Path.home()
    out: dict[str, str] = {}
    for label in ("Downloads", "Documents", "Desktop", "Pictures", "Videos"):
        p = _sh_get_known_folder(label)
        if p is None:
            cand = home / label
            od = home / "OneDrive" / label
            if not cand.exists() and od.exists():
                cand = od
            p = cand
        out[label] = str(p)
    return out


def get_available_drives() -> list[str]:
    """Return mounted Windows drive roots (e.g. ['C:\\', 'D:\\']) without disk I/O."""
    if sys.platform != "win32":
        return []
    try:
        import ctypes

        mask = int(ctypes.windll.kernel32.GetLogicalDrives())
        return [f"{chr(65 + i)}:\\" for i in range(26) if mask & (1 << i)]
    except Exception:
        return [f"{d}:\\" for d in "CDEFG" if os.path.exists(f"{d}:\\")]


def is_posix_style_path(raw: str, *, is_windows: bool | None = None) -> bool:
    """Return True when a Linux/macOS absolute path is supplied on Windows."""
    win = (sys.platform == "win32") if is_windows is None else bool(is_windows)
    if not win:
        return False
    s = str(raw or "").strip().strip('"').strip("'")
    if not s:
        return False
    return bool(_POSIX_ABS_RE.match(s))


def posix_path_error(raw: str) -> str:
    return (
        f"Invalid Windows path '{str(raw).strip()}'. Do not use POSIX paths like /home/... or /Users/.... "
        "Valid forms: folder aliases ('downloads', 'documents', 'desktop', 'pictures', 'videos'), "
        "'~/Downloads', or full Windows paths (e.g. 'C:\\Users\\<you>\\Downloads', 'D:\\...')."
    )


def resolve_known_folder(raw: str, *, known_folders: dict[str, str] | None = None) -> Path | None:
    """Deterministically resolve known-folder aliases and '~/Downloads[/sub]' forms.

    Returns None for arbitrary paths (including '~/.aero', '~/.ssh') so callers pass
    them directly to is_protected_path().
    """
    s = str(raw or "").strip().strip('"').strip("'")
    if not s:
        return None
    norm_s = s.replace("\\", "/")
    if norm_s.startswith("~/"):
        body = norm_s[2:]
    elif norm_s == "~":
        return None
    elif "/" in norm_s and not (len(norm_s) >= 2 and norm_s[1] == ":"):
        if norm_s.startswith("/"):
            return None
        body = norm_s
    elif ":" in norm_s or norm_s.startswith("."):
        return None
    else:
        body = norm_s

    parts = [p for p in body.split("/") if p]
    if not parts:
        return None
    head = parts[0].lower()
    alias_info = _KNOWN_ALIASES.get(head)
    if alias_info is None:
        return None
    folder_key, extra_sub = alias_info
    folders = known_folders if known_folders is not None else get_known_folders()
    base_str = folders.get(folder_key)
    if not base_str:
        return None
    target = Path(base_str)
    if extra_sub:
        target = target / extra_sub
    for seg in parts[1:]:
        if seg in (".", ".."):
            target = target / seg
        else:
            target = target / seg
    return target


def get_env_context() -> dict[str, Any]:
    os_label = "Windows" if sys.platform == "win32" else platform.system() or sys.platform
    rel = platform.release()
    return {
        "os": f"{os_label} {rel}".strip(),
        "user_profile": str(Path.home()),
        "cwd": os.getcwd(),
        "known_folders": get_known_folders(),
        "drives": get_available_drives(),
    }


def format_env_context_block(*, env_ctx: dict[str, Any] | None = None) -> str:
    """Format a compact environment block for planner and agentic prompts."""
    ctx = env_ctx if env_ctx is not None else get_env_context()
    kf = ctx.get("known_folders") or {}
    kf_str = ", ".join(f"{k}={v}" for k, v in kf.items())
    drives = ctx.get("drives") or []
    drv_str = ", ".join(drives) if drives else "(POSIX root /)"
    cwd = str(ctx.get("cwd") or "").strip()
    cwd_part = f" | Cwd={cwd}" if cwd else ""
    today_part = f" | Date={time.strftime('%Y-%m-%d')}"
    return (
        f"Environment: OS={ctx.get('os')} | Profile={ctx.get('user_profile')} | Drives={drv_str}{cwd_part}{today_part}\n"
        f"Known folders: {kf_str}\n"
        "Path rule: NEVER invent paths (e.g. /home/user/... or /Users/...). "
        "Use listed folder aliases ('downloads', 'documents', 'desktop', 'pictures', 'videos'), '~/Downloads', or exact paths above; "
        "bare relative paths (e.g. 'archive.zip', 'counts.csv', 'Projects/Alpha/src') resolve from Cwd."
    )
