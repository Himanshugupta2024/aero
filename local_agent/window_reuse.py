"""Smart Windows app and browser tab reuse (single-instance focus/un-minimize).

Adapted from AryaBandhu/jiwa (MIT License):
- https://github.com/AryaBandhu/jiwa/blob/main/app/desktop-state.js
"""

from __future__ import annotations

import ctypes
import os
import re
import time
from ctypes import wintypes
from typing import Any
from urllib.parse import urlparse

_SW_RESTORE = 9
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

_SHARED_HOSTS = frozenset({"applicationframehost.exe", "explorer.exe"})

# Single-instance/shared-host app title patterns (checked against window title when host is shared).
_APP_TITLE_PATTERNS: dict[str, str] = {
    "calculator": r"^(?:calculator|कैलकुलेटर)$",
    "calc": r"^(?:calculator|कैलकुलेटर)$",
    "settings": r"^settings$",
    "camera": r"^camera$",
    "whatsapp": r"whatsapp",
    "teams": r"teams",
    "notepad": r"notepad",
}

_SITE_TAB_PATTERNS: dict[str, str] = {
    "www.youtube.com": r"\s[-–—]\syoutube$|^youtube$",
    "youtube.com": r"\s[-–—]\syoutube$|^youtube$",
    "www.google.com": r"\s[-–—]\sgoogle search$|^google$",
    "google.com": r"\s[-–—]\sgoogle search$|^google$",
    "www.hotstar.com": r"hotstar",
    "hotstar.com": r"hotstar",
    "www.jiohotstar.com": r"hotstar",
    "jiohotstar.com": r"hotstar",
}

_BROWSER_PROCS = frozenset({"chrome.exe", "msedge.exe", "brave.exe", "firefox.exe"})
_TAB_SUFFIX_RE = re.compile(r"\s[-–—]\s(?:google chrome|microsoft(?:\s+edge)?|brave|mozilla firefox)$", re.I)

_APP_PROC_MAP: dict[str, frozenset[str]] = {
    "notepad": frozenset({"notepad.exe"}),
    "calculator": frozenset({"applicationframehost.exe", "calculatorapp.exe", "win32calc.exe"}),
    "calc": frozenset({"applicationframehost.exe", "calculatorapp.exe", "win32calc.exe"}),
    "settings": frozenset({"applicationframehost.exe", "systemsettings.exe"}),
    "camera": frozenset({"applicationframehost.exe", "windowscamera.exe"}),
    "whatsapp": frozenset({"whatsapp.exe", "whatsapp.root.exe", "applicationframehost.exe"}),
    "teams": frozenset({"ms-teams.exe", "teams.exe", "applicationframehost.exe"}),
    "spotify": frozenset({"spotify.exe"}),
    "vlc": frozenset({"vlc.exe"}),
    "windows media player": frozenset({"wmplayer.exe", "microsoft.media.player.exe", "video.ui.exe"}),
    "wmp": frozenset({"wmplayer.exe", "microsoft.media.player.exe", "video.ui.exe"}),
    "media player": frozenset({"microsoft.media.player.exe", "wmplayer.exe", "video.ui.exe"}),
    "mpv": frozenset({"mpv.exe"}),
    "potplayer": frozenset({"potplayermini64.exe", "potplayermini.exe", "potplayer64.exe"}),
    "vscode": frozenset({"code.exe"}),
    "vs code": frozenset({"code.exe"}),
    "antigravity ide": frozenset({"antigravity ide.exe"}),
    "antigravity": frozenset({"antigravity ide.exe", "antigravity.exe"}),
    "google chrome": frozenset({"chrome.exe"}),
    "chrome": frozenset({"chrome.exe"}),
    "edge": frozenset({"msedge.exe"}),
    "microsoft edge": frozenset({"msedge.exe"}),
    "brave": frozenset({"brave.exe"}),
    "firefox": frozenset({"firefox.exe"}),
}


def get_process_exe_path(pid: int) -> str:
    """Return normalized full executable path for a PID on Windows, or '' on failure."""
    if os.name != "nt" or pid <= 0:
        return ""
    k32 = ctypes.windll.kernel32
    h = k32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not h:
        return ""
    try:
        size = wintypes.DWORD(1024)
        buf = ctypes.create_unicode_buffer(1024)
        if k32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)):
            return os.path.normcase(os.path.realpath(buf.value))
    except Exception:
        return ""
    finally:
        k32.CloseHandle(h)
    return ""


def _proc_name_for_pid(pid: int) -> str:
    full = get_process_exe_path(pid)
    return os.path.basename(full).lower() if full else ""


def verify_hwnd_identity(
    hwnd: int,
    expected_exe_path: str,
    *,
    actual_exe_path: str | None = None,
) -> tuple[bool, str]:
    """Fail-closed check verifying an active HWND belongs to the exact resolved executable path."""
    exp_raw = str(expected_exe_path or "").strip()
    if not exp_raw:
        return False, "Missing expected executable path."
    exp_norm = os.path.normcase(os.path.realpath(exp_raw))
    if actual_exe_path is not None:
        act_norm = os.path.normcase(os.path.realpath(actual_exe_path)) if actual_exe_path.strip() else ""
    elif hwnd and os.name == "nt":
        pid = wintypes.DWORD(0)
        ctypes.windll.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        act_norm = get_process_exe_path(int(pid.value))
    else:
        return False, "Unable to inspect target window process."
    if not act_norm:
        return False, "Process executable path unavailable (fail-closed)."
    if act_norm != exp_norm:
        return False, f"Executable mismatch: active '{act_norm}' != expected '{exp_norm}'."
    return True, act_norm


def list_visible_windows() -> list[dict[str, Any]]:
    """Enumerate visible top-level windows front-to-back with process name and minimized state."""
    if os.name != "nt":
        return []
    u32 = ctypes.windll.user32
    out: list[dict[str, Any]] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def _cb(hwnd, _lp):
        if not u32.IsWindowVisible(hwnd):
            return True
        length = u32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        u32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value.strip()
        if not title or title in {"AeroOverlay", "AeroPointer", "AeroNumbers", "Aero Control Bar", "Program Manager"}:
            return True
        pid = wintypes.DWORD(0)
        u32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        proc = _proc_name_for_pid(int(pid.value))
        out.append(
            {
                "hwnd": int(hwnd),
                "title": title,
                "proc": proc,
                "minimized": bool(u32.IsIconic(hwnd)),
            }
        )
        return True

    try:
        u32.EnumWindows(_cb, 0)
    except Exception:
        return []
    return out


def find_existing_app_window(
    app_name: str,
    *,
    windows: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Return an existing window dict for a known single-instance/shared-host app, or None."""
    key = " ".join((app_name or "").lower().split()).strip()
    procs = _APP_PROC_MAP.get(key)
    if not procs:
        return None
    title_pat = _APP_TITLE_PATTERNS.get(key, "")
    title_re = re.compile(title_pat, re.I) if title_pat else None
    wlist = list_visible_windows() if windows is None else windows
    for w in wlist:
        proc = str(w.get("proc") or "").lower()
        title = str(w.get("title") or "").strip()
        if proc not in procs:
            continue
        if proc in _SHARED_HOSTS:
            if title_re and title_re.search(title):
                return w
            continue
        return w
    return None


def find_matching_browser_tab(
    url: str,
    *,
    browser_procs: set[str] | frozenset[str] | None = None,
    windows: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Return a visible browser window whose active tab matches YouTube/Google home/tab title."""
    try:
        host = (urlparse(url).hostname or "").lower()
    except Exception:
        return None
    pat = _SITE_TAB_PATTERNS.get(host)
    if not pat:
        return None
    site_re = re.compile(pat, re.I)
    allowed = {p.lower() for p in (browser_procs or _BROWSER_PROCS)}
    wlist = list_visible_windows() if windows is None else windows
    for w in wlist:
        proc = str(w.get("proc") or "").lower()
        if proc not in allowed:
            continue
        tab = _TAB_SUFFIX_RE.sub("", str(w.get("title") or "")).strip()
        if tab and site_re.search(tab):
            return w
    return None


_MEDIA_TITLE_RE = re.compile(
    r"(?:\byoutube\b|\bnetflix\b|\bnetmirror\b|\bhotstar\b|\bjiohotstar\b|\bprime\s+video\b|"
    r"\bspotify\b|\bsoundcloud\b|\btwitch\b|\bjiosaavn\b|\bgaana\b|\bwynk\b|\bmusic\b)",
    re.I,
)
_MEDIA_HOST_RE = re.compile(
    r"(?:^|\.)(?:youtube\.com|youtu\.be|spotify\.com|netflix\.com|netmirror\.\w+|"
    r"hotstar\.com|jiohotstar\.com|primevideo\.com|soundcloud\.com|twitch\.tv|jiosaavn\.com|gaana\.com)$",
    re.I,
)


def is_media_url(url: str) -> bool:
    """Return True when URL points at a video/music streaming site."""
    try:
        host = (urlparse(url or "").hostname or "").lower()
    except Exception:
        return False
    return bool(host and _MEDIA_HOST_RE.search(host))


def find_media_browser_window(
    *,
    browser_procs: set[str] | frozenset[str] | None = None,
    windows: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Return a visible browser window whose active tab looks like music/video playback."""
    allowed = {p.lower() for p in (browser_procs or _BROWSER_PROCS)}
    wlist = list_visible_windows() if windows is None else windows
    for w in wlist:
        proc = str(w.get("proc") or "").lower()
        if proc not in allowed:
            continue
        tab = _TAB_SUFFIX_RE.sub("", str(w.get("title") or "")).strip()
        if tab and _MEDIA_TITLE_RE.search(tab):
            return {**w, "tab": tab}
    return None


def focus_and_restore(hwnd: int) -> bool:
    """Restore a minimized window and return True ONLY when it is actually foreground."""
    if os.name != "nt" or not hwnd:
        return False
    target = int(hwnd)
    try:
        u32 = ctypes.windll.user32
        k32 = ctypes.windll.kernel32
        if u32.IsIconic(target):
            u32.ShowWindow(target, _SW_RESTORE)
        ret = bool(u32.SetForegroundWindow(target))
        if int(u32.GetForegroundWindow() or 0) == target:
            return True
        # Fallback for background/HTTP threads blocked by Windows foreground lock:
        # temporarily attach to the current foreground window's input queue, then always detach.
        fg = int(u32.GetForegroundWindow() or 0)
        fg_tid = int(u32.GetWindowThreadProcessId(fg, None) or 0) if fg else 0
        cur_tid = int(k32.GetCurrentThreadId() or 0)
        attached = False
        try:
            if fg_tid and cur_tid and fg_tid != cur_tid:
                attached = bool(u32.AttachThreadInput(cur_tid, fg_tid, True))
            u32.BringWindowToTop(target)
            u32.ShowWindow(target, _SW_RESTORE if u32.IsIconic(target) else 5)
            ret = bool(u32.SetForegroundWindow(target)) or ret
        finally:
            if attached:
                u32.AttachThreadInput(cur_tid, fg_tid, False)
        if int(u32.GetForegroundWindow() or 0) == target:
            return True
        if ret:
            time.sleep(0.05)
            return int(u32.GetForegroundWindow() or 0) == target
        return False
    except Exception:
        return False


# MIT-adapted from AryaBandhu/jiwa/app/open-check.js: verify launched foreground app matches expected exe.
_EXPECTED_LAUNCH_PROCS: dict[str, frozenset[str]] = {
    "android studio": frozenset({"studio64.exe", "studio.exe"}),
    "cmd": frozenset({"cmd.exe", "windowsterminal.exe", "conhost.exe", "openconsole.exe"}),
    "command prompt": frozenset({"cmd.exe", "windowsterminal.exe", "conhost.exe", "openconsole.exe"}),
    "powershell": frozenset({"powershell.exe", "pwsh.exe", "windowsterminal.exe", "conhost.exe", "openconsole.exe"}),
    "terminal": frozenset({"windowsterminal.exe", "conhost.exe", "openconsole.exe"}),
    "paint": frozenset({"mspaint.exe", "paint.exe"}),
    "task manager": frozenset({"taskmgr.exe"}),
    "taskmanager": frozenset({"taskmgr.exe"}),
    "snipping tool": frozenset({"snippingtool.exe", "screensketch.exe"}),
    "powerpoint": frozenset({"powerpnt.exe"}),
    "outlook": frozenset({"outlook.exe", "olk.exe"}),
    "firefox": frozenset({"firefox.exe"}),
    "brave": frozenset({"brave.exe"}),
    "vlc": frozenset({"vlc.exe"}),
    "chrome": frozenset({"chrome.exe"}),
    "google chrome": frozenset({"chrome.exe"}),
    "notepad": frozenset({"notepad.exe"}),
    "calculator": frozenset({"calculatorapp.exe", "win32calc.exe", "applicationframehost.exe"}),
    "calc": frozenset({"calculatorapp.exe", "win32calc.exe", "applicationframehost.exe"}),
    "edge": frozenset({"msedge.exe"}),
    "microsoft edge": frozenset({"msedge.exe"}),
    "word": frozenset({"winword.exe"}),
    "excel": frozenset({"excel.exe"}),
    "vscode": frozenset({"code.exe"}),
    "vs code": frozenset({"code.exe"}),
    "antigravity ide": frozenset({"antigravity ide.exe"}),
    "antigravity": frozenset({"antigravity ide.exe", "antigravity.exe"}),
    "slack": frozenset({"slack.exe"}),
    "spotify": frozenset({"spotify.exe"}),
    "whatsapp": frozenset({"whatsapp.exe", "whatsapp.root.exe", "applicationframehost.exe"}),
    "teams": frozenset({"ms-teams.exe", "teams.exe", "applicationframehost.exe"}),
}


def verify_launched_app(
    app_name: str,
    hwnd: int,
    title: str = "",
    *,
    proc_name: str | None = None,
) -> tuple[bool | None, str]:
    """Check whether foreground hwnd matches the expected app executable.

    Returns (True, proc) on match, (False, proc) on mismatch, or (None, proc) when unknown/shared.
    """
    key = " ".join((app_name or "").lower().split()).strip()
    key = re.sub(r"\s*\([^)]*\)$", "", key).strip()
    want = _EXPECTED_LAUNCH_PROCS.get(key)
    if not want:
        return None, ""
    if proc_name is not None:
        actual = proc_name.strip().lower()
    elif hwnd and os.name == "nt":
        pid = wintypes.DWORD(0)
        ctypes.windll.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        actual = _proc_name_for_pid(int(pid.value))
    else:
        return None, ""
    if not actual:
        return None, ""
    if actual in _SHARED_HOSTS and actual not in want:
        return None, actual
    # Windows 11 Terminal hosts both cmd and PowerShell — disambiguate via title.
    if actual in {"windowsterminal.exe", "conhost.exe", "openconsole.exe"} and key in {"cmd", "command prompt", "powershell"}:
        t_low = (title or "").lower()
        if key in {"cmd", "command prompt"} and ("powershell" in t_low or "pwsh" in t_low):
            return False, f"{actual} ({title[:28]})"
        if key == "powershell" and "command prompt" in t_low:
            return False, f"{actual} ({title[:28]})"
    return (actual in want), actual


def tile_window_half(hwnd: int, side: str = "left") -> bool:
    """Restore a maximized/minimized window and place it on the left or right half of the work area."""
    if os.name != "nt" or not hwnd:
        return False
    u32 = ctypes.windll.user32
    if not u32.IsWindow(hwnd):
        return False
    if u32.IsIconic(hwnd) or u32.IsZoomed(hwnd):
        u32.ShowWindow(hwnd, _SW_RESTORE)
    rect = wintypes.RECT()
    if not u32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rect), 0):
        return False
    total_w = max(400, int(rect.right - rect.left))
    total_h = max(300, int(rect.bottom - rect.top))
    half_w = total_w // 2
    s = (side or "left").strip().lower()
    x = int(rect.left) if s == "left" else int(rect.left + half_w)
    w = half_w if s == "left" else (total_w - half_w)
    return bool(u32.SetWindowPos(hwnd, 0, x, int(rect.top), w, total_h, 0x0004 | 0x0040))
