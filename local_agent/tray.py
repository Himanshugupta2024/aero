"""Zero-bloat pure Win32 System Tray host for Aero Phase 9.2 (Pillar A)."""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import time
from ctypes import wintypes
from pathlib import Path
from typing import Any

from .brain import DEFAULT_HOME_DIR
from .memory import MemoryStore
from .playbooks import load_playbooks

_ASSETS_DIR = Path(__file__).resolve().parent / "assets"
DEFAULT_TRAY_ICO_PATH = DEFAULT_HOME_DIR / "aero_tray.ico"

_WM_DESTROY = 0x0002
_WM_COMMAND = 0x0111
_WM_APP = 0x8000
_WM_TRAY = _WM_APP + 21
_WM_LBUTTONDBLCLK = 0x0203
_WM_RBUTTONUP = 0x0205

_NIM_ADD = 0x00000000
_NIM_MODIFY = 0x00000001
_NIM_DELETE = 0x00000002
_NIF_MESSAGE = 0x00000001
_NIF_ICON = 0x00000002
_NIF_TIP = 0x00000004

_IMAGE_ICON = 1
_LR_LOADFROMFILE = 0x0010
_IDI_APPLICATION = 32512
_MF_STRING = 0x0000
_MF_GRAYED = 0x0001
_MF_SEPARATOR = 0x0800
_TPM_RIGHTBUTTON = 0x0002
_TPM_RETURNCMD = 0x0100
_TPM_NONOTIFY = 0x0080

_ID_STATUS = 101
_ID_BRIEFING = 102
_ID_INBOX = 103
_ID_STANDBY = 104
_ID_BAR = 105
_ID_STOP = 106
_ID_DASHBOARD = 107
_ID_MODE_SAFE = 110
_ID_MODE_REVIEW = 111
_ID_MODE_AUTO = 112
_ID_MODE_TURBO = 113
_ID_QUIT = 199
_ID_PB_BASE = 200


def ensure_tray_icon_file(
    *,
    png_path: Path | None = None,
    ico_path: Path | None = None,
) -> Path | None:
    """Convert bundled aero_orb.png to a cached 32x32 .ico file via Pillow."""
    src = png_path or (_ASSETS_DIR / "aero_orb.png")
    dst = ico_path or DEFAULT_TRAY_ICO_PATH
    if dst.is_file() and dst.stat().st_size > 100:
        return dst
    if not src.is_file():
        return None
    try:
        from PIL import Image

        dst.parent.mkdir(parents=True, exist_ok=True)
        img = Image.open(src).convert("RGBA").resize((32, 32), Image.Resampling.LANCZOS)
        img.save(dst, format="ICO", sizes=[(32, 32), (16, 16)])
        return dst if dst.is_file() else None
    except Exception:
        return None


def _standby_running() -> bool:
    if os.name != "nt":
        return False
    try:
        k32 = ctypes.windll.kernel32
        k32.OpenMutexW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
        k32.OpenMutexW.restype = wintypes.HANDLE
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        h = k32.OpenMutexW(0x00100000, False, "Local\\AeroVoiceStandbyMutex")
        if h:
            k32.CloseHandle(h)
            return True
        return False
    except Exception:
        return False


def collect_tray_snapshot(
    *,
    memory: MemoryStore | None = None,
    playbooks_dir: Path | None = None,
) -> dict[str, Any]:
    mem = memory or MemoryStore()
    approvals = mem.list_approvals(status="pending", limit=20)
    timers = mem.list_timers()
    pbs = sorted(load_playbooks(playbooks_dir).keys())[:6]
    sb_on = _standby_running()
    vw_state = "STOPPED"
    try:
        from .desktop_state import read_desktop_state
        from .status_contracts import classify_voice_worker_state

        ds = read_desktop_state() or {}
        ds["standby_running"] = sb_on
        vw_state = classify_voice_worker_state(ds)["worker_state"]
    except Exception:
        vw_state = "PAUSED" if sb_on else "STOPPED"
    return {
        "standby_running": sb_on,
        "voice_worker_state": vw_state,
        "pending_approvals": len(approvals),
        "active_timers": len(timers),
        "playbooks": pbs,
    }


def build_menu_items(snap: dict[str, Any]) -> list[dict[str, Any]]:
    """Pure menu specification (easy to unit test offline)."""
    n_app = int(snap.get("pending_approvals") or 0)
    n_tm = int(snap.get("active_timers") or 0)
    sb_on = bool(snap.get("standby_running"))
    items: list[dict[str, Any]] = [
        {"id": _ID_STATUS, "label": f"Aero Status (timers: {n_tm})", "action": "status", "enabled": True},
        {"id": _ID_BAR, "label": "Open Control Bar", "action": "bar", "enabled": True},
        {"id": _ID_DASHBOARD, "label": "Open Dashboard", "action": "dashboard", "enabled": True},
        {"id": _ID_STOP, "label": "Stop Active Task", "action": "stop", "enabled": sb_on},
        {"id": _ID_BRIEFING, "label": "Run Morning Briefing", "action": "briefing", "enabled": True},
        {"id": _ID_INBOX, "label": f"Approval Inbox ({n_app})", "action": "inbox", "enabled": True},
        {
            "id": _ID_STANDBY,
            "label": f"Voice: {str(snap.get('voice_worker_state') or ('PAUSED' if sb_on else 'STOPPED')).upper()}" if sb_on else "Start Standby Listener (STOPPED)",
            "action": "standby",
            "enabled": not sb_on,
        },
    ]
    pbs = [str(p) for p in (snap.get("playbooks") or [])][:6]
    if pbs:
        items.append({"id": 0, "label": "-", "action": "sep", "enabled": False})
        for idx, name in enumerate(pbs):
            items.append({"id": _ID_PB_BASE + idx, "label": f"Playbook: {name}", "action": f"playbook:{name}", "enabled": True})
    items.append({"id": 0, "label": "-", "action": "sep", "enabled": False})
    try:
        from .autonomy_modes import get_mode_manager

        cur_m = get_mode_manager().effective_mode
    except Exception:
        cur_m = "review"
    for mid, mkey, mlbl in (
        (_ID_MODE_SAFE, "safe", "Safe"),
        (_ID_MODE_REVIEW, "review", "Review"),
        (_ID_MODE_AUTO, "auto", "Auto"),
        (_ID_MODE_TURBO, "turbo", "Turbo"),
    ):
        mark = "● " if cur_m == mkey else "  "
        items.append({"id": mid, "label": f"{mark}Mode: {mlbl}", "action": f"mode:{mkey}", "enabled": True})
    items.append({"id": 0, "label": "-", "action": "sep", "enabled": False})
    items.append({"id": _ID_QUIT, "label": "Quit Tray", "action": "quit", "enabled": True})
    return items


def _launch_aero_console(subargs: str | list[str]) -> None:
    """Launch an Aero CLI command in a new console using sys.executable (no global PATH reliance)."""
    parts = subargs.split() if isinstance(subargs, str) else list(subargs)
    repo_root = str(Path(__file__).resolve().parent.parent)
    flags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
    subprocess.Popen(
        [sys.executable, "-m", "local_agent.cli", *parts],
        cwd=repo_root,
        creationflags=flags,
    )


def _handle_action(action: str) -> bool:
    """Handle one tray menu selection; returns False to quit tray loop."""
    if action == "quit":
        return False
    if action == "status":
        _launch_aero_console(["status"])
    elif action == "bar":
        subprocess.Popen(
            [sys.executable, "-m", "local_agent.cli", "bar"],
            cwd=str(Path(__file__).resolve().parent.parent),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    elif action == "dashboard":
        _launch_aero_console(["dashboard"])
    elif action == "stop":
        from .desktop_state import request_remote_stop

        request_remote_stop(reason="Tray Stop")
    elif action == "briefing":
        _launch_aero_console(["briefing"])
    elif action == "inbox":
        _launch_aero_console(["inbox", "list"])
    elif action.startswith("mode:"):
        m_key = action.split(":", 1)[1].strip().lower()
        if m_key in {"safe", "review", "auto", "turbo"}:
            _launch_aero_console(["mode", m_key, "--yes"] if m_key in {"safe", "review"} else ["mode", m_key])
    elif action == "standby":
        repo_cmd = Path(__file__).resolve().parent.parent / "Aero.cmd"
        aero_cmd = repo_cmd if repo_cmd.is_file() else (DEFAULT_HOME_DIR / "Aero.cmd")
        if aero_cmd.is_file():
            subprocess.Popen(["cmd", "/c", str(aero_cmd)], cwd=str(aero_cmd.parent), creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0))
        else:
            _launch_aero_console(["standby"])
    elif action.startswith("playbook:"):
        pb_name = action.split(":", 1)[1].strip()
        if pb_name:
            _launch_aero_console(["playbook", "run", pb_name])
    return True


class _NOTIFYICONDATAW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("hWnd", wintypes.HWND),
        ("uID", wintypes.UINT),
        ("uFlags", wintypes.UINT),
        ("uCallbackMessage", wintypes.UINT),
        ("hIcon", wintypes.HICON),
        ("szTip", wintypes.WCHAR * 128),
        ("dwState", wintypes.DWORD),
        ("dwStateMask", wintypes.DWORD),
        ("szInfo", wintypes.WCHAR * 256),
        ("uTimeoutOrVersion", wintypes.UINT),
        ("szInfoTitle", wintypes.WCHAR * 64),
        ("dwInfoFlags", wintypes.DWORD),
    ]


def run_tray() -> int:
    """Run lightweight Win32 System Tray host (< 15 MB RAM, handles TaskbarCreated)."""
    if os.name != "nt":
        print("Aero Tray requires Windows.", file=sys.stderr)
        return 1

    u32 = ctypes.windll.user32
    k32 = ctypes.windll.kernel32
    shell32 = ctypes.windll.shell32

    u32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    u32.DefWindowProcW.restype = ctypes.c_ssize_t

    WNDPROC = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)

    class _WNDCLASSEXW(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.UINT),
            ("style", wintypes.UINT),
            ("lpfnWndProc", WNDPROC),
            ("cbClsExtra", ctypes.c_int),
            ("cbWndExtra", ctypes.c_int),
            ("hInstance", wintypes.HINSTANCE),
            ("hIcon", wintypes.HANDLE),
            ("hCursor", wintypes.HANDLE),
            ("hbrBackground", wintypes.HANDLE),
            ("lpszMenuName", wintypes.LPCWSTR),
            ("lpszClassName", wintypes.LPCWSTR),
            ("hIconSm", wintypes.HANDLE),
        ]

    ico = ensure_tray_icon_file()
    hicon = None
    if ico is not None:
        hicon = u32.LoadImageW(None, str(ico), _IMAGE_ICON, 32, 32, _LR_LOADFROMFILE)
    if not hicon:
        hicon = u32.LoadIconW(None, _IDI_APPLICATION)

    taskbar_created_msg = int(u32.RegisterWindowMessageW("TaskbarCreated"))
    running = {"alive": True}
    mem = MemoryStore()
    hwnd_ref: list[int] = [0]

    def _nid(tip: str) -> _NOTIFYICONDATAW:
        nid = _NOTIFYICONDATAW()
        nid.cbSize = ctypes.sizeof(_NOTIFYICONDATAW)
        nid.hWnd = hwnd_ref[0]
        nid.uID = 1
        nid.uFlags = _NIF_MESSAGE | _NIF_ICON | _NIF_TIP
        nid.uCallbackMessage = _WM_TRAY
        nid.hIcon = hicon
        nid.szTip = tip[:127]
        return nid

    def _register_icon(tip: str) -> None:
        nid = _nid(tip)
        shell32.Shell_NotifyIconW(_NIM_ADD, ctypes.byref(nid))

    def _modify_tip(tip: str) -> None:
        nid = _nid(tip)
        shell32.Shell_NotifyIconW(_NIM_MODIFY, ctypes.byref(nid))

    def _show_menu() -> None:
        snap = collect_tray_snapshot(memory=mem)
        items = build_menu_items(snap)
        action_map = {it["id"]: it["action"] for it in items if it["id"]}
        hmenu = u32.CreatePopupMenu()
        if not hmenu:
            return
        try:
            for it in items:
                if it["action"] == "sep":
                    u32.AppendMenuW(hmenu, _MF_SEPARATOR, 0, None)
                else:
                    flags = _MF_STRING | (0 if it["enabled"] else _MF_GRAYED)
                    u32.AppendMenuW(hmenu, flags, int(it["id"]), str(it["label"]))
            pt = wintypes.POINT()
            u32.GetCursorPos(ctypes.byref(pt))
            u32.SetForegroundWindow(hwnd_ref[0])
            cmd = int(u32.TrackPopupMenu(hmenu, _TPM_RIGHTBUTTON | _TPM_RETURNCMD | _TPM_NONOTIFY, pt.x, pt.y, 0, hwnd_ref[0], None))
            if cmd and cmd in action_map:
                if not _handle_action(action_map[cmd]):
                    running["alive"] = False
        finally:
            u32.DestroyMenu(hmenu)

    @WNDPROC
    def _wndproc(hwnd, msg, wp, lp):
        if msg == taskbar_created_msg and taskbar_created_msg != 0:
            _register_icon("Aero AI OS")
            return 0
        if msg == _WM_TRAY:
            event = int(lp) & 0xFFFF
            if event == _WM_RBUTTONUP:
                _show_menu()
            elif event == _WM_LBUTTONDBLCLK:
                _handle_action("status")
            return 0
        if msg == _WM_DESTROY:
            running["alive"] = False
            return 0
        return u32.DefWindowProcW(hwnd, msg, wp, lp)

    hinst = k32.GetModuleHandleW(None)
    cls_name = "AeroTrayHost"
    wc = _WNDCLASSEXW()
    wc.cbSize = ctypes.sizeof(_WNDCLASSEXW)
    wc.lpfnWndProc = _wndproc
    wc.hInstance = hinst
    wc.lpszClassName = cls_name
    u32.RegisterClassExW(ctypes.byref(wc))

    hwnd = u32.CreateWindowExW(0, cls_name, "AeroTray", 0, 0, 0, 0, 0, None, None, hinst, None)
    if not hwnd:
        return 1
    hwnd_ref[0] = int(hwnd)
    _register_icon("Aero AI OS")
    msg = wintypes.MSG()
    last_tip_ts = 0.0
    try:
        while running["alive"]:
            while u32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 1):
                u32.TranslateMessage(ctypes.byref(msg))
                u32.DispatchMessageW(ctypes.byref(msg))
            now = time.monotonic()
            if now - last_tip_ts >= 5.0:
                last_tip_ts = now
                snap = collect_tray_snapshot(memory=mem)
                tip = f"Aero | {'Standby ON' if snap['standby_running'] else 'Standby OFF'} | Approvals: {snap['pending_approvals']}"
                _modify_tip(tip)
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        nid = _nid("Aero")
        shell32.Shell_NotifyIconW(_NIM_DELETE, ctypes.byref(nid))
        try:
            u32.DestroyWindow(hwnd)
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(run_tray())
