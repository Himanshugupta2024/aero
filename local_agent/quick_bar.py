"""Lightweight floating desktop Control Bar — Aero Fluent Aurora edition (stdlib tkinter + Win32 ctypes).

Preserves all existing P3/Phase 11 functionality and safety contracts:
- Persistent QuickBarSession (IntentRouter + WindowsExecutor + multi-turn pending_clarify)
- Thread-safe queue.SimpleQueue UI pump (zero cross-thread root.after calls)
- KillSwitch + cross-process stop.signal + TTS cancel
- Capture exclusion via WDA_EXCLUDEFROMCAPTURE (unless AERO_HUD_VISIBLE_IN_CAPTURE=1)
- Collapsible 4-tab drawer: Response | Timeline | Approvals | History & Undo
- Expanded (600x190), Compact Pill (400x48), and Drawer-Expanded (600x420) modes
"""

from __future__ import annotations

import json
import os
import queue
import threading
import time
from pathlib import Path
from typing import Any, Callable

from .desktop_state import (
    decide_inbox_approval,
    format_resource_pill,
    load_execution_timeline,
    load_history_and_undo,
    perform_safe_file_undo,
    read_desktop_state,
    request_remote_stop,
)

# ---- Aero Fluent Aurora Design Tokens ----
AURORA_TOKENS: dict[str, str] = {
    "bg": "#101827",
    "surface": "#182437",
    "surface_hover": "#22324B",
    "input": "#1E2D42",
    "accent": "#67E8F9",
    "accent_hover": "#8CF0FC",
    "secondary": "#818CF8",
    "success": "#34D399",
    "success_bg": "#13362F",
    "warning": "#FBBF24",
    "warning_bg": "#3D2F16",
    "danger": "#F87171",
    "danger_bg": "#431D24",
    "text": "#F1F5F9",
    "muted": "#94A3B8",
    "border": "#2B3B52",
    "border_hover": "#3D5270",
    "egress": "#E11D48",
}

DEFAULT_BAR_W = 600
DEFAULT_BAR_H = 190
DEFAULT_PILL_W = 400
DEFAULT_PILL_H = 48
DEFAULT_DRAWER_W = 600
DEFAULT_DRAWER_H = 420
DEFAULT_LOGO_PATH = Path(__file__).resolve().parent / "assets" / "aero_orb.png"
_IGNORED_ACTIVE_TITLES = frozenset({"aero control bar", "aerooverlay", "aeropointer", "aeronumbers", ""})
_DWMWA_USE_IMMERSIVE_DARK_MODE = 20
_DWMWA_WINDOW_CORNER_PREFERENCE = 33
_DWMWA_BORDER_COLOR = 34
_DWMWA_SYSTEMBACKDROP_TYPE = 38
_DWMWCP_ROUND = 2
_DWMSBT_TRANSIENTWINDOW = 3


def default_bar_state_path() -> Path:
    from .brain import DEFAULT_HOME_DIR

    return DEFAULT_HOME_DIR / "desktop_bar.json"


def _hex_to_rgb(hex_color: str, fallback: tuple[int, int, int] = (16, 24, 39)) -> tuple[int, int, int]:
    h = str(hex_color or "").strip().lstrip("#")
    if len(h) != 6:
        return fallback
    try:
        return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    except ValueError:
        return fallback


def _hex_to_colorref(hex_color: str) -> int:
    r, g, b = _hex_to_rgb(hex_color, (43, 59, 82))
    return (b << 16) | (g << 8) | r


def defringe_rgba_image(img: Any, bg_hex: str = "#101827") -> Any:
    """Attenuate bright semi-transparent edge matte pixels against dark bg without altering source PNG."""
    rgba = img.convert("RGBA")
    bg_r, bg_g, bg_b = _hex_to_rgb(bg_hex)
    px = rgba.load()
    w, h = rgba.size
    for y in range(h):
        for x in range(w):
            r, g, b, a = px[x, y]
            if 0 < a < 235:
                t = a / 255.0
                r2 = max(0, min(255, int(r * t + bg_r * (1.0 - t) * 0.45)))
                g2 = max(0, min(255, int(g * t + bg_g * (1.0 - t) * 0.45)))
                b2 = max(0, min(255, int(b * t + bg_b * (1.0 - t) * 0.45)))
                a2 = int(a * 0.32) if a < 60 else a
                px[x, y] = (r2, g2, b2, a2)
    return rgba


def load_aero_logo_photo(size: int = 22, *, logo_path: Path | None = None, bg_hex: str = "#101827"):
    """Load, defringe, and resize bundled aero_orb.png into a Tk PhotoImage (None if unavailable)."""
    p = Path(logo_path) if logo_path is not None else DEFAULT_LOGO_PATH
    if not p.is_file():
        return None
    try:
        from PIL import Image, ImageTk

        with Image.open(p) as raw_img:
            defringed = defringe_rgba_image(raw_img, bg_hex=bg_hex)
            resized = defringed.resize((int(size), int(size)), Image.Resampling.LANCZOS)
            return ImageTk.PhotoImage(resized)
    except Exception:
        return None


def pick_ui_font(root=None) -> str:
    """Prefer Segoe UI Variable Text on Windows 11, falling back cleanly to Segoe UI."""
    if root is not None:
        try:
            import tkinter.font as tkfont

            fams = set(tkfont.families(root))
            for cand in ("Segoe UI Variable Text", "Segoe UI Variable", "Segoe UI"):
                if cand in fams:
                    return cand
        except Exception:
            pass
    return "Segoe UI"


def border_color_for_state(
    state_key: str,
    *,
    busy: bool = False,
    confirm: bool = False,
) -> str:
    """Return Aero Fluent Aurora accent/border hex for the bar's live state."""
    key = str(state_key or "").strip().lower()
    if confirm or key in {"confirm", "confirmation_required", "waiting"}:
        return AURORA_TOKENS["warning"]
    if key in {"error", "blocked", "stopped", "failed"}:
        return AURORA_TOKENS["danger"]
    if key == "listening":
        return AURORA_TOKENS["success"]
    if busy or key in {"thinking", "transcribing"}:
        return AURORA_TOKENS["secondary"]
    if key in {"speaking", "acting", "completed"}:
        return AURORA_TOKENS["accent"]
    return AURORA_TOKENS["border"]


def should_refresh_file_sig(path: Path, prev_sig: tuple[int, int, int, int] | None) -> tuple[bool, tuple[int, int, int, int]]:
    """Return (changed, sig) for a SQLite file and its optional -wal sidecar (no DB query needed)."""
    try:
        st = path.stat() if path.is_file() else None
        wal = path.with_name(path.name + "-wal")
        wst = wal.stat() if wal.is_file() else None
        sig = (
            st.st_mtime_ns if st else 0,
            st.st_size if st else 0,
            wst.st_mtime_ns if wst else 0,
            wst.st_size if wst else 0,
        )
    except OSError:
        sig = (0, 0, 0, 0)
    return (prev_sig is None or sig != prev_sig), sig


def parse_approval_card(item: dict[str, Any]) -> dict[str, str]:
    """Extract read-only risk tier, target application, and exact action preview from an approval row."""
    summary = str(item.get("summary") or "Pending approval").strip()
    app_ctx = str(item.get("app_context") or "").strip()
    source = str(item.get("source") or "local").strip()
    raw_json = str(item.get("action_json") or "").strip()
    target_app = app_ctx or source
    risk = "MEDIUM RISK"
    risk_tone = "warning"
    detail = ""
    try:
        payload = json.loads(raw_json) if raw_json else {}
    except Exception:
        payload = {}
    if isinstance(payload, dict) and payload:
        kind = str(payload.get("kind") or payload.get("action") or "").strip().lower()
        target = str(payload.get("target") or "").strip()
        args = payload.get("args") if isinstance(payload.get("args"), dict) else {}
        if kind in {"send_message", "email_draft", "mcp_call", "control", "delete", "trash", "job_prefill"} or any(
            tok in kind for tok in ("send", "shutdown", "restart", "delete", "submit")
        ):
            risk = "HIGH RISK"
            risk_tone = "danger"
        elif kind in {"open_app", "open_url", "find_file", "screen_qa", "clipboard_ai"}:
            risk = "LOW RISK"
            risk_tone = "accent"
        if args.get("browser"):
            target_app = str(args["browser"])
        elif args.get("channel"):
            target_app = str(args["channel"])
        elif target:
            target_app = target[:36]
        parts = [f"{kind}({target})" if target else kind] if kind else []
        if args:
            _secret_keys = ("key", "token", "pass", "secret", "auth", "cookie", "credential", "otp", "bearer")
            safe_kv = [
                f"{k}={str(v)[:36]!r}"
                for k, v in list(args.items())[:4]
                if not any(sk in k.lower() for sk in _secret_keys)
            ]
            if safe_kv:
                parts.append("  ".join(safe_kv))
        detail = "  ·  ".join(p for p in parts if p)
    return {
        "id": str(item.get("id") or ""),
        "summary": summary[:120],
        "target_app": target_app[:36] or "desktop",
        "risk": risk,
        "risk_tone": risk_tone,
        "detail": detail[:180] or summary[:140],
        "source": source[:24],
    }


_SHORT_APP_NAMES: dict[str, str] = {
    "visual studio code": "VS Code",
    "google chrome": "Chrome",
    "microsoft edge": "Edge",
    "brave browser": "Brave",
    "mozilla firefox": "Firefox",
    "windows explorer": "Explorer",
    "file explorer": "Explorer",
    "windows terminal": "Terminal",
    "command prompt": "CMD",
}


def _short_active_app(title: str) -> str:
    raw = " ".join((title or "").split()).strip()
    if not raw or raw.lower() in _IGNORED_ACTIVE_TITLES:
        return ""
    for sep in (" - ", " — ", " – "):
        if sep in raw:
            parts = [p.strip() for p in raw.split(sep) if p.strip()]
            if len(parts) >= 2:
                app_raw = parts[-1]
                app = _SHORT_APP_NAMES.get(app_raw.lower(), app_raw)
                doc = parts[0]
                if len(app) > 10:
                    app = app[:9] + "…"
                if len(doc) > 12:
                    doc = doc[:11] + "…"
                return f"{app} · {doc}"
    return raw[:20] + ("…" if len(raw) > 20 else "")


def get_virtual_screen_bounds(fallback_w: int = 1280, fallback_h: int = 720) -> tuple[int, int, int, int]:
    """Return (vx, vy, vw, vh) covering all connected monitors on Windows (reusing overlay helper)."""
    fw = max(320, int(fallback_w or 1280))
    fh = max(240, int(fallback_h or 720))
    if os.name == "nt":
        try:
            from .overlay import get_virtual_screen_bounds as _ov_bounds

            vx, vy, vw, vh = _ov_bounds()
            if vw >= 320 and vh >= 240:
                return vx, vy, vw, vh
        except Exception:
            pass
    return 0, 0, fw, fh


def get_work_area_bounds(fallback_w: int = 1280, fallback_h: int = 720) -> tuple[int, int, int, int]:
    """Return primary monitor working area (x, y, w, h) excluding taskbar when available."""
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            rect = wintypes.RECT()
            # SPI_GETWORKAREA = 0x0030
            if ctypes.windll.user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rect), 0):
                w = int(rect.right - rect.left)
                h = int(rect.bottom - rect.top)
                if w >= 320 and h >= 240:
                    return int(rect.left), int(rect.top), w, h
        except Exception:
            pass
    return 0, 0, max(320, int(fallback_w or 1280)), max(240, int(fallback_h or 720))


def get_monitor_dpi_scale(root=None) -> float:
    """Return DPI scale factor (>= 1.0, clamped <= 2.5) for crisp high-DPI sizing."""
    if os.name != "nt":
        return 1.0
    try:
        import ctypes
        from ctypes import wintypes

        u32 = ctypes.WinDLL("user32", use_last_error=True)
        dpi = 0
        if root is not None and hasattr(u32, "GetDpiForWindow"):
            u32.GetParent.argtypes = [wintypes.HWND]
            u32.GetParent.restype = wintypes.HWND
            u32.GetDpiForWindow.argtypes = [wintypes.HWND]
            u32.GetDpiForWindow.restype = wintypes.UINT
            wid = int(root.winfo_id())
            hwnd = int(u32.GetParent(wid) or wid)
            if hwnd:
                dpi = int(u32.GetDpiForWindow(hwnd) or 0)
        if dpi <= 0 and hasattr(u32, "GetDpiForSystem"):
            u32.GetDpiForSystem.restype = wintypes.UINT
            dpi = int(u32.GetDpiForSystem() or 0)
        if dpi > 0:
            return max(1.0, min(2.5, dpi / 96.0))
    except Exception:
        pass
    return 1.0


def _apply_exclude_from_capture(root) -> bool:
    """Exclude Aero Control Bar HWND from screenshots/OCR unless AERO_HUD_VISIBLE_IN_CAPTURE=1."""
    if os.name != "nt" or os.environ.get("AERO_HUD_VISIBLE_IN_CAPTURE") == "1":
        return False
    try:
        import ctypes
        import sys
        from ctypes import wintypes

        root.update_idletasks()
        u32 = ctypes.WinDLL("user32", use_last_error=True)
        u32.GetParent.argtypes = [wintypes.HWND]
        u32.GetParent.restype = wintypes.HWND
        wid = int(root.winfo_id())
        hwnd = int(u32.GetParent(wid) or wid)
        from .overlay import _apply_display_affinity, format_affinity_warning

        ok, flag, err = _apply_display_affinity(hwnd)
        warn = format_affinity_warning(ok, flag, err)
        if warn:
            print(f"[quick_bar] {warn} hwnd={hwnd}", file=sys.stderr, flush=True)
        return ok
    except Exception:
        return False


def enable_dpi_awareness() -> bool:
    """Enable sharp Per-Monitor v2 DPI scaling on Windows (safe no-op elsewhere)."""
    if os.name != "nt":
        return False
    try:
        import ctypes

        u32 = ctypes.windll.user32
        if hasattr(u32, "SetProcessDpiAwarenessContext"):
            if u32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
                return True
        if hasattr(u32, "SetProcessDPIAware"):
            return bool(u32.SetProcessDPIAware())
    except Exception:
        pass
    return False


def apply_window_corner_preference(root, *, corner_pref: int = _DWMWCP_ROUND) -> bool:
    """Request Windows 11 native rounded corners (DWMWCP_ROUND=2) safely (no-op on Win10/non-NT)."""
    if os.name != "nt":
        return False
    try:
        import ctypes
        from ctypes import wintypes

        root.update_idletasks()
        u32 = ctypes.WinDLL("user32", use_last_error=True)
        u32.GetParent.argtypes = [wintypes.HWND]
        u32.GetParent.restype = wintypes.HWND
        wid = int(root.winfo_id())
        hwnd = int(u32.GetParent(wid) or wid)
        dwmapi = ctypes.WinDLL("dwmapi", use_last_error=True)
        val = ctypes.c_int(int(corner_pref))
        hr = dwmapi.DwmSetWindowAttribute(wintypes.HWND(hwnd), ctypes.c_uint(_DWMWA_WINDOW_CORNER_PREFERENCE), ctypes.byref(val), ctypes.sizeof(val))
        return int(hr) == 0
    except Exception:
        return False


def apply_fluent_dwm_style(
    root,
    *,
    border_hex: str | None = None,
    enable_backdrop: bool = True,
    corner_pref: int = _DWMWCP_ROUND,
) -> dict[str, bool]:
    """Apply optional Windows 11 Fluent DWM attributes (rounded corners, dark mode, border tint, Acrylic)."""
    res = {"corners": False, "dark_mode": False, "border": False, "backdrop": False}
    if os.name != "nt":
        return res
    try:
        import ctypes
        import sys
        from ctypes import wintypes

        root.update_idletasks()
        u32 = ctypes.WinDLL("user32", use_last_error=True)
        u32.GetParent.argtypes = [wintypes.HWND]
        u32.GetParent.restype = wintypes.HWND
        wid = int(root.winfo_id())
        hwnd = int(u32.GetParent(wid) or wid)
        if not hwnd:
            return res
        dwmapi = ctypes.WinDLL("dwmapi", use_last_error=True)
        hw = wintypes.HWND(hwnd)

        def _set_int(attr: int, value: int) -> bool:
            try:
                v = ctypes.c_int(int(value))
                return int(dwmapi.DwmSetWindowAttribute(hw, ctypes.c_uint(attr), ctypes.byref(v), ctypes.sizeof(v))) == 0
            except Exception:
                return False

        build = int(getattr(sys.getwindowsversion(), "build", 0))
        res["dark_mode"] = _set_int(_DWMWA_USE_IMMERSIVE_DARK_MODE, 1)
        if build >= 22000 or build == 0:
            res["corners"] = _set_int(_DWMWA_WINDOW_CORNER_PREFERENCE, corner_pref)
            if border_hex:
                res["border"] = _set_int(_DWMWA_BORDER_COLOR, _hex_to_colorref(border_hex))
        if enable_backdrop and build >= 22621:
            res["backdrop"] = _set_int(_DWMWA_SYSTEMBACKDROP_TYPE, _DWMSBT_TRANSIENTWINDOW)
    except Exception:
        pass
    return res


def update_dwm_border_color(root, border_hex: str) -> bool:
    """Lightweight single-attribute DWM border tint update on state transitions."""
    if os.name != "nt":
        return False
    try:
        import ctypes
        from ctypes import wintypes

        u32 = ctypes.WinDLL("user32", use_last_error=True)
        u32.GetParent.argtypes = [wintypes.HWND]
        u32.GetParent.restype = wintypes.HWND
        wid = int(root.winfo_id())
        hwnd = int(u32.GetParent(wid) or wid)
        if not hwnd:
            return False
        dwmapi = ctypes.WinDLL("dwmapi", use_last_error=True)
        v = ctypes.c_int(_hex_to_colorref(border_hex))
        return int(dwmapi.DwmSetWindowAttribute(wintypes.HWND(hwnd), ctypes.c_uint(_DWMWA_BORDER_COLOR), ctypes.byref(v), ctypes.sizeof(v))) == 0
    except Exception:
        return False


def clamp_position(
    x: int,
    y: int,
    w: int,
    h: int,
    *,
    vx: int = 0,
    vy: int = 0,
    vw: int = 1280,
    vh: int = 720,
    pad: int = 8,
) -> tuple[int, int]:
    """Clamp window top-left (x, y) safely inside the virtual screen rectangle."""
    min_x = int(vx) + int(pad)
    min_y = int(vy) + int(pad)
    max_x = max(min_x, int(vx) + int(vw) - int(w) - int(pad))
    max_y = max(min_y, int(vy) + int(vh) - int(h) - int(pad))
    cx = min(max(int(x), min_x), max_x)
    cy = min(max(int(y), min_y), max_y)
    return cx, cy


def compute_anchored_bounds(
    anchor_x: int,
    anchor_y: int,
    w: int,
    h: int,
    *,
    vx: int = 0,
    vy: int = 0,
    vw: int = 1280,
    vh: int = 720,
    prev_h: int = 86,
    grow_up: bool | None = None,
    pad: int = 8,
    min_h: int = 64,
) -> tuple[int, int, int, int]:
    """Resize/expand the bar relative to its current dragged anchor without jumping to bottom-center."""
    clamped_w = min(max(260, int(w)), max(260, int(vw) - 24))
    clamped_h = min(max(int(min_h), int(h)), max(int(min_h), int(vh) - 24))
    mid_y = int(vy) + int(vh) // 2
    keep_bottom = (int(anchor_y) >= mid_y) if grow_up is None else bool(grow_up)
    if keep_bottom and clamped_h != int(prev_h):
        target_y = int(anchor_y) + int(prev_h) - clamped_h
    else:
        target_y = int(anchor_y)
    cx, cy = clamp_position(int(anchor_x), target_y, clamped_w, clamped_h, vx=vx, vy=vy, vw=vw, vh=vh, pad=pad)
    return cx, cy, clamped_w, clamped_h


def compute_popup_bounds(
    bar_x: int,
    bar_y: int,
    bar_w: int,
    bar_h: int,
    pop_w: int,
    pop_h: int,
    *,
    vx: int = 0,
    vy: int = 0,
    vw: int = 1280,
    vh: int = 720,
    pad: int = 12,
) -> tuple[int, int]:
    """Place confirm/undo popups near the bar's current anchor, clamped inside the virtual screen."""
    px = int(bar_x) + (int(bar_w) - int(pop_w)) // 2
    above_y = int(bar_y) - int(pop_h) - 10
    below_y = int(bar_y) + int(bar_h) + 10
    py = above_y if above_y >= int(vy) + int(pad) else below_y
    return clamp_position(px, py, int(pop_w), int(pop_h), vx=vx, vy=vy, vw=vw, vh=vh, pad=pad)


def _format_geometry(w: int, h: int, x: int, y: int) -> str:
    # Signed formatting avoids invalid Tk strings like '580x86+-120+40' on left monitors.
    return f"{int(w)}x{int(h)}{int(x):+d}{int(y):+d}"


def load_bar_position(path: Path | None = None) -> tuple[int, int] | None:
    p = Path(path) if path is not None else default_bar_state_path()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("x"), (int, float)) and isinstance(data.get("y"), (int, float)):
            return int(data["x"]), int(data["y"])
    except Exception:
        pass
    return None


def save_bar_position(x: int, y: int, path: Path | None = None) -> bool:
    p = Path(path) if path is not None else default_bar_state_path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps({"x": int(x), "y": int(y)}, indent=2), encoding="utf-8")
        os.replace(tmp, p)
        return True
    except Exception:
        return False


def compute_bar_bounds(
    screen_w: int,
    screen_h: int,
    *,
    bar_w: int = 580,
    bar_h: int = 86,
    bottom_margin: int = 72,
) -> tuple[int, int, int, int]:
    """Compute bottom-center compact floating bar geometry clamped inside screen dimensions."""
    sw = max(320, int(screen_w or 1280))
    sh = max(240, int(screen_h or 720))
    w = min(max(300, int(bar_w)), sw - 24)
    h = min(max(64, int(bar_h)), sh - 24)
    x = max(12, (sw - w) // 2)
    y = max(12, sh - h - max(16, int(bottom_margin)))
    return x, y, w, h


def compute_expanded_bounds(
    screen_w: int,
    screen_h: int,
    *,
    bar_w: int = 640,
    bar_h: int = 340,
    bottom_margin: int = 56,
) -> tuple[int, int, int, int]:
    """Compute bottom-center expanded drawer geometry clamped inside laptop screens."""
    sw = max(360, int(screen_w or 1280))
    sh = max(300, int(screen_h or 720))
    w = min(max(420, int(bar_w)), sw - 24)
    h = min(max(220, int(bar_h)), sh - 40)
    x = max(12, (sw - w) // 2)
    y = max(16, sh - h - max(16, int(bottom_margin)))
    return x, y, w, h


def _bind_hover(widget, *, bg_normal: str, bg_hover: str, fg_normal: str | None = None, fg_hover: str | None = None) -> None:
    def _on_enter(_e=None) -> None:
        try:
            widget.configure(bg=bg_hover, **({"fg": fg_hover} if fg_hover is not None else {}))
        except Exception:
            pass

    def _on_leave(_e=None) -> None:
        try:
            widget.configure(bg=bg_normal, **({"fg": fg_normal} if fg_normal is not None else {}))
        except Exception:
            pass

    widget.bind("<Enter>", _on_enter, add="+")
    widget.bind("<Leave>", _on_leave, add="+")


class _Tooltip:
    """Lightweight borderless hover tooltip for icon-only controls (cleaned up on Leave/Destroy)."""

    def __init__(self, widget, text: str, *, font_family: str = "Segoe UI", bg: str = "#182437", fg: str = "#F1F5F9", bd: str = "#3D5270") -> None:
        self.widget = widget
        self.text = text
        self.font_family = font_family
        self.bg = bg
        self.fg = fg
        self.bd = bd
        self._after_id: str | None = None
        self._win = None
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self.hide, add="+")
        widget.bind("<ButtonPress>", self.hide, add="+")
        widget.bind("<Destroy>", self.hide, add="+")

    def _schedule(self, _e=None) -> None:
        self.hide()
        try:
            self._after_id = self.widget.after(450, self._show)
        except Exception:
            self._after_id = None

    def _show(self) -> None:
        import tkinter as tk

        self._after_id = None
        if self._win is not None:
            return
        try:
            w = tk.Toplevel(self.widget)
            w.wm_overrideredirect(True)
            w.attributes("-topmost", True)
            lbl = tk.Label(
                w,
                text=self.text,
                bg=self.bg,
                fg=self.fg,
                highlightthickness=1,
                highlightbackground=self.bd,
                font=(self.font_family, 8),
                padx=7,
                pady=3,
            )
            lbl.pack()
            x = int(self.widget.winfo_rootx())
            y = int(self.widget.winfo_rooty()) + int(self.widget.winfo_height()) + 5
            w.wm_geometry(f"+{x}+{y}")
            self._win = w
        except Exception:
            self._win = None

    def hide(self, _e=None) -> None:
        if self._after_id is not None:
            try:
                self.widget.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None
        if self._win is not None:
            try:
                self._win.destroy()
            except Exception:
                pass
            self._win = None


def _make_executor(router, killswitch=None, *, confirm_fn=None):
    from aero_core.safety.killswitch import KillSwitch

    from .executor import WindowsExecutor

    ks = killswitch if killswitch is not None else KillSwitch()
    return WindowsExecutor(
        overlay=None,
        killswitch=ks,
        brain=getattr(router, "brain", None),
        memory=getattr(router, "memory", None),
        confirm_fn=confirm_fn,
    )


def execute_confirmed_intents(
    intents: list[Any],
    *,
    router=None,
    executor=None,
    killswitch=None,
    reply_lang: str = "en",
) -> dict[str, Any]:
    """Execute intents only after explicit user confirmation in the inline popup.

    Honors KillSwitch.stopped and keeps WhatsApp send_message draft-only.
    """
    if not intents:
        return {"ok": False, "message": "Nothing to execute."}
    ks = killswitch if killswitch is not None else getattr(executor, "killswitch", None)
    if ks is not None and ks.stopped:
        return {"ok": False, "stopped": True, "message": f"Stopped ({ks.reason or 'user cancelled'})."}

    has_send = any(getattr(it, "kind", "") == "send_message" for it in intents)
    ex = executor
    if ex is None:
        ex = _make_executor(router, killswitch=ks, confirm_fn=(None if has_send else (lambda _p: True)))

    results = ex.run_all(intents, reply_lang=reply_lang)
    if not results:
        return {"ok": False, "message": "No action executed."}
    last = results[-1]
    all_ok = all(r.ok for r in results)
    extra = " (Draft kept — review and send manually.)" if getattr(last, "action_taken", "") == "await_send_confirm" else ""
    out: dict[str, Any] = {
        "ok": all_ok,
        "action_taken": str(getattr(last, "action_taken", "") or ""),
        "message": str(last.message) + extra,
    }
    if getattr(last, "data", None):
        out["data"] = last.data
        if isinstance(last.data, dict):
            if last.data.get("status"):
                out["status"] = str(last.data["status"])
            if last.data.get("next_step"):
                out["next_step"] = str(last.data["next_step"])
    return out


def execute_bar_command(
    text: str,
    *,
    router=None,
    executor=None,
    killswitch=None,
    dry_run: bool = False,
    use_llm: bool = True,
    allow_confirm: bool = False,
) -> dict[str, Any]:
    """Route and optionally execute one command entered into the floating bar."""
    raw = " ".join((text or "").split()).strip()
    if not raw:
        return {"ok": False, "message": "Enter a command."}
    if router is None:
        from .router import IntentRouter

        router = IntentRouter()
    intents = router.route_with_llm(raw) if use_llm else router.route(raw)
    if not intents:
        return {"ok": False, "message": f"Didn't understand '{raw}'."}
    from .router_clarify import split_executable_and_clarify

    exec_its, ask_it, _rej = split_executable_and_clarify(intents)
    if ask_it is not None and not exec_its:
        return {
            "ok": True,
            "clarify_required": True,
            "pending_clarify": {
                "slot": str(ask_it.args.get("slot") or "detail"),
                "original_text": str(ask_it.args.get("original_text") or raw),
                "resolved_application": str(ask_it.args.get("resolved_application") or ""),
                "resolved_target": str(ask_it.args.get("resolved_target") or ""),
                "question": ask_it.target,
            },
            "reply_lang": getattr(router, "last_reply_lang", "en"),
            "message": ask_it.target,
        }
    plan = ", ".join(it.describe() for it in intents)
    if dry_run:
        return {"ok": True, "dry_run": True, "plan": plan, "message": f"Plan: {plan}"}
    reply_lang = getattr(router, "last_reply_lang", "en")
    if any(it.confirm for it in intents) and not allow_confirm:
        return {
            "ok": False,
            "confirm_required": True,
            "plan": plan,
            "pending_intents": intents,
            "reply_lang": reply_lang,
            "message": f"Confirm '{raw}' in terminal ('aero run \"{raw}\"').",
        }
    if allow_confirm and any(it.confirm for it in intents):
        return execute_confirmed_intents(intents, router=router, executor=executor, killswitch=killswitch, reply_lang=reply_lang)
    ex = executor if executor is not None else _make_executor(router, killswitch=killswitch)
    results = ex.run_all(intents, reply_lang=reply_lang)
    if not results:
        return {"ok": False, "message": "No action executed."}
    last = results[-1]
    all_ok = all(r.ok for r in results)
    if hasattr(router, "record_outcome"):
        try:
            router.record_outcome(intents, last, raw_text=raw)
        except Exception:
            pass
    out: dict[str, Any] = {
        "ok": all_ok,
        "plan": plan,
        "action_taken": str(getattr(last, "action_taken", "") or ""),
        "message": last.message,
        "reply_lang": reply_lang,
    }
    if getattr(last, "data", None):
        out["data"] = last.data
        if isinstance(last.data, dict):
            if last.data.get("status"):
                out["status"] = str(last.data["status"])
            if last.data.get("next_step"):
                out["next_step"] = str(last.data["next_step"])
    return out


class QuickBarSession:
    """Persistent router/executor session so multi-turn context survives across bar commands."""

    def __init__(self, *, killswitch=None, memory=None, router=None, executor=None) -> None:
        self.killswitch = killswitch
        self.memory = memory
        self._router = router
        self._executor = executor
        self._pending_clarify: dict[str, Any] | None = None

    def ensure_router(self):
        if self._router is None:
            from .router import IntentRouter

            self._router = IntentRouter(memory=self.memory)
        return self._router

    def ensure_executor(self):
        if self._executor is None:
            r = self.ensure_router()
            self._executor = _make_executor(r, killswitch=self.killswitch)
        return self._executor

    def run(self, cmd: str, *, dry_run: bool = False, use_llm: bool = True) -> dict[str, Any]:
        r = self.ensure_router()
        eff_cmd = " ".join((cmd or "").split()).strip()
        if not eff_cmd:
            return {"ok": False, "message": "Enter a command."}
        if self._pending_clarify is not None:
            cl = self._pending_clarify
            self._pending_clarify = None
            if time.monotonic() <= float(cl.get("expires", 0.0)):
                low_c = eff_cmd.lower().strip(" .!?।")
                if low_c in {"cancel", "stop", "nevermind", "never mind", "nahi", "rehne do"}:
                    return {"ok": True, "message": "Cancelled pending question."}
                from .router import combine_clarification_reply

                eff_cmd = combine_clarification_reply(
                    str(cl.get("original_text") or ""),
                    str(cl.get("slot") or "detail"),
                    eff_cmd,
                    app_index=getattr(r, "app_index", None),
                    resolved_application=str(cl.get("resolved_application") or ""),
                )
        ex = None if dry_run else self.ensure_executor()
        res = execute_bar_command(eff_cmd, router=r, executor=ex, killswitch=self.killswitch, dry_run=dry_run, use_llm=use_llm)
        ask_meta = res.get("pending_clarify")
        if isinstance(ask_meta, dict):
            self._pending_clarify = {**ask_meta, "expires": time.monotonic() + 60.0}
        return res

    def run_confirmed(self, intents: list[Any], *, reply_lang: str = "en") -> dict[str, Any]:
        r = self.ensure_router()
        has_send = any(getattr(it, "kind", "") == "send_message" for it in intents)
        ex = _make_executor(r, killswitch=self.killswitch, confirm_fn=(None if has_send else (lambda _p: True)))
        return execute_confirmed_intents(intents, router=r, executor=ex, killswitch=self.killswitch, reply_lang=reply_lang)


def run_quick_bar(
    *,
    dry_run: bool = False,
    use_llm: bool = True,
    on_submit: Callable[[str], dict[str, Any]] | None = None,
) -> int:
    """Launch the Aero Fluent Aurora always-on-top Control Bar (Enter runs, Ctrl+M compact, Shift+Esc closes)."""
    import tkinter as tk
    from tkinter import ttk

    from aero_core.safety.killswitch import KillSwitch

    from .memory import MemoryStore
    from .resources import get_resource_snapshot

    enable_dpi_awareness()

    BG = AURORA_TOKENS["bg"]
    ELEV = AURORA_TOKENS["surface"]
    ELEV_HOVER = AURORA_TOKENS["surface_hover"]
    INPUT_BG = AURORA_TOKENS["input"]
    ACCENT = AURORA_TOKENS["accent"]
    ACCENT_HOVER = AURORA_TOKENS["accent_hover"]
    INDIGO = AURORA_TOKENS["secondary"]
    OK = AURORA_TOKENS["success"]
    OK_BG = AURORA_TOKENS["success_bg"]
    WARN = AURORA_TOKENS["warning"]
    WARN_BG = AURORA_TOKENS["warning_bg"]
    DANGER = AURORA_TOKENS["danger"]
    DANGER_BG = AURORA_TOKENS["danger_bg"]
    TEXT = AURORA_TOKENS["text"]
    MUTED = AURORA_TOKENS["muted"]
    BORDER = AURORA_TOKENS["border"]
    BORDER_HOVER = AURORA_TOKENS["border_hover"]
    EGRESS = AURORA_TOKENS["egress"]
    PLACEHOLDER = "Ask Aero — open Brave, snap left, read screen…"

    root = tk.Tk()
    ui_font = pick_ui_font(root)
    dpi_scale = get_monitor_dpi_scale(root)

    def _px(n: int) -> int:
        return max(1, int(round(n * dpi_scale)))

    root.title("Aero Control Bar")
    root.overrideredirect(True)
    root.attributes("-topmost", True)
    try:
        root.attributes("-alpha", 0.99)
    except Exception:
        pass
    # Configure slim dark ttk scrollbar (zero bright Win32 classic scrollbar strips).
    try:
        _sb_style = ttk.Style(root)
        _sb_style.theme_use("clam")
        _sb_style.layout(
            "Aurora.Vertical.TScrollbar",
            [
                (
                    "Vertical.Scrollbar.trough",
                    {
                        "sticky": "ns",
                        "children": [("Vertical.Scrollbar.thumb", {"expand": "1", "sticky": "nswe"})],
                    },
                )
            ],
        )
        _sb_style.configure(
            "Aurora.Vertical.TScrollbar",
            troughcolor=BG,
            background=BORDER_HOVER,
            darkcolor=BORDER_HOVER,
            lightcolor=BORDER_HOVER,
            bordercolor=BG,
            gripcount=0,
            relief="flat",
            width=max(6, _px(6)),
        )
        _sb_style.map("Aurora.Vertical.TScrollbar", background=[("active", ACCENT), ("pressed", ACCENT)])
    except Exception:
        pass
    # Native DWM 1px border pairs cleanly with rounded corners on Win11; keep thin slate fallback on Win10.
    root.configure(bg=BG, highlightthickness=0)

    sw = root.winfo_screenwidth()
    sh = root.winfo_screenheight()
    wx, wy, ww, wh = get_work_area_bounds(sw, sh)
    vx, vy, vw, vh = get_virtual_screen_bounds(sw, sh)
    bar_w_t = _px(DEFAULT_BAR_W)
    bar_h_t = _px(DEFAULT_BAR_H)
    pill_w_t = _px(DEFAULT_PILL_W)
    pill_h_t = _px(DEFAULT_PILL_H)
    drawer_w_t = _px(DEFAULT_DRAWER_W)
    drawer_h_t = _px(DEFAULT_DRAWER_H)
    def_x, def_y, cw, ch = compute_bar_bounds(ww, wh, bar_w=bar_w_t, bar_h=bar_h_t, bottom_margin=_px(28))
    def_x += wx
    def_y += wy
    saved_pos = load_bar_position()
    if saved_pos is not None:
        cx, cy = clamp_position(saved_pos[0], saved_pos[1], cw, ch, vx=vx, vy=vy, vw=vw, vh=vh)
    else:
        cx, cy = def_x, def_y
    root.geometry(_format_geometry(cw, ch, cx, cy))
    _apply_exclude_from_capture(root)
    dwm_caps = apply_fluent_dwm_style(root, border_hex=BORDER, enable_backdrop=True)
    if not dwm_caps.get("border"):
        root.configure(highlightthickness=1, highlightbackground=BORDER)

    ks = KillSwitch()
    mem = MemoryStore()
    session = QuickBarSession(killswitch=ks, memory=mem)
    ui_q: queue.SimpleQueue[Callable[[], None]] = queue.SimpleQueue()
    state: dict[str, Any] = {
        "busy": False,
        "expanded": False,
        "minimized": False,
        "dry_run": bool(dry_run),
        "tab": "timeline",
        "alive": True,
        "res_busy": False,
        "hist": [],
        "hist_idx": -1,
        "after_ids": [],
        "anim_ids": [],
        "pos": (cx, cy),
        "drag": None,
        "cur_w": cw,
        "cur_h": ch,
        "grow_up": False,
        "last_summary": "Ready · Multi-turn active",
        "last_full_text": "",
        "last_ok": True,
        "last_lang": "hinglish",
        "speaker": None,
        "egress_shown": False,
        "placeholder_on": True,
        "db_sig": None,
        "inbox_count": 0,
        "drawer_sig": None,
        "last_state_key": "idle",
        "last_border_col": BORDER,
        "confirm_active": False,
        "active_app": "",
        "mic_phase": 0,
        "mic_anim_on": False,
        "cloud_local": True,
        "cloud_label": "Local-only",
        "ram_txt": "RAM …",
        "vram_txt": "",
        "ram_col": MUTED,
        "vram_col": MUTED,
        "tooltips": [],
        "standby_running": False,
    }

    def _schedule(ms: int, fn: Callable[[], None]) -> str | None:
        if not state["alive"]:
            return None
        try:
            aid = root.after(ms, fn)
            state["after_ids"].append(aid)
            if len(state["after_ids"]) > 40:
                state["after_ids"] = state["after_ids"][-20:]
            return aid
        except Exception:
            return None

    def _cancel_anim() -> None:
        for aid in state["anim_ids"]:
            try:
                root.after_cancel(aid)
            except Exception:
                pass
        state["anim_ids"] = []

    def _reset_ks() -> None:
        ks.reset()

    def _dispatch_default(cmd: str) -> dict[str, Any]:
        return session.run(cmd, dry_run=bool(state["dry_run"]), use_llm=use_llm)

    dispatch = on_submit or _dispatch_default

    def _update_accent(state_key: str | None = None) -> None:
        if state_key is not None:
            state["last_state_key"] = state_key
        col = border_color_for_state(
            str(state["last_state_key"]),
            busy=bool(state["busy"]),
            confirm=bool(state["confirm_active"]),
        )
        if col == state.get("last_border_col"):
            return
        state["last_border_col"] = col
        try:
            accent_bar.configure(bg=ACCENT if col == BORDER else col)
            if dwm_caps.get("border"):
                update_dwm_border_color(root, col)
            else:
                root.configure(highlightbackground=col)
        except Exception:
            pass

    def _mk_tooltip(widget, text: str) -> None:
        state["tooltips"].append(_Tooltip(widget, text, font_family=ui_font, bg=ELEV, fg=TEXT, bd=BORDER_HOVER))

    # Subtle 2px top aurora hairline
    accent_bar = tk.Frame(root, bg=ACCENT, height=2)
    accent_bar.pack(fill="x")

    # ---- Row 1: Clear Fluent Header ----
    top = tk.Frame(root, bg=BG, cursor="fleur")
    top.pack(fill="x", padx=_px(10), pady=(_px(6), _px(2)))

    # Crisp 6-dot Canvas drag handle (avoids missing glyph boxes in Segoe UI)
    grip = tk.Canvas(top, width=_px(10), height=_px(20), bg=BG, highlightthickness=0, bd=0, cursor="fleur")
    for _gx in (2, 6):
        for _gy in (5, 10, 15):
            grip.create_oval(_px(_gx) - 1, _px(_gy) - 1, _px(_gx) + 1, _px(_gy) + 1, fill="#64748B", outline="")
    grip.pack(side="left", padx=(0, _px(5)))
    _mk_tooltip(grip, "Drag to move · Double-click to reset")

    logo_img = load_aero_logo_photo(_px(22), bg_hex=BG)
    logo_win_img = load_aero_logo_photo(32, bg_hex=BG)
    state["logo_img"] = logo_img
    state["logo_win_img"] = logo_win_img
    if logo_win_img is not None:
        try:
            root.iconphoto(False, logo_win_img)
        except Exception:
            pass
    if logo_img is not None:
        logo_lbl = tk.Label(top, image=logo_img, bg=BG, bd=0, cursor="fleur")
    else:
        logo_lbl = tk.Label(top, text="A", bg=ACCENT, fg=BG, font=(ui_font, 9, "bold"), padx=5, pady=0, cursor="fleur")
    logo_lbl.pack(side="left", padx=(0, _px(6)))

    brand_lbl = tk.Label(top, text="Aero", bg=BG, fg=TEXT, font=(ui_font, 10, "bold"), cursor="fleur")
    brand_lbl.pack(side="left", padx=(0, _px(6)))

    # Status pill (text + dot + color — never color-only!)
    status_pill = tk.Frame(top, bg=ELEV, highlightthickness=1, highlightbackground=BORDER, cursor="fleur")
    status_pill.pack(side="left", padx=(0, _px(6)))
    state_dot = tk.Label(status_pill, text="●", bg=ELEV, fg=MUTED, font=(ui_font, 8), cursor="fleur")
    state_dot.pack(side="left", padx=(_px(6), 1), pady=_px(2))
    state_lbl = tk.Label(status_pill, text="Standby OFF", bg=ELEV, fg=MUTED, font=(ui_font, 8, "bold"), cursor="fleur")
    state_lbl.pack(side="left", padx=(2, _px(7)), pady=_px(2))

    # Active application chip (compact, hidden in pill mode)
    active_app_lbl = tk.Label(
        top,
        text="",
        bg=ELEV,
        fg=MUTED,
        font=(ui_font, 8),
        padx=_px(7),
        pady=_px(2),
        highlightthickness=1,
        highlightbackground=BORDER,
        cursor="fleur",
    )

    # RIGHT controls (comfortable click targets, packed right-to-left)
    close_btn = tk.Button(
        top, text="×", bg=ELEV, fg=MUTED, activebackground=DANGER_BG, activeforeground=DANGER,
        relief="flat", bd=0, padx=_px(7), pady=_px(2), font=(ui_font, 10, "bold"), cursor="hand2",
    )
    close_btn.pack(side="right", padx=(_px(3), 0))
    _bind_hover(close_btn, bg_normal=ELEV, bg_hover=DANGER_BG, fg_normal=MUTED, fg_hover=DANGER)
    _mk_tooltip(close_btn, "Close (Shift+Esc)")

    min_btn = tk.Button(
        top, text="−", bg=ELEV, fg=TEXT, activebackground=ELEV_HOVER, activeforeground=TEXT,
        relief="flat", bd=0, padx=_px(7), pady=_px(2), font=(ui_font, 10, "bold"), cursor="hand2",
    )
    min_btn.pack(side="right", padx=(_px(3), 0))
    _bind_hover(min_btn, bg_normal=ELEV, bg_hover=ELEV_HOVER)
    _mk_tooltip(min_btn, "Compact pill (Ctrl+M)")

    toggle_btn = tk.Button(
        top, text="▾", bg=ELEV, fg=TEXT, activebackground=ELEV_HOVER, activeforeground=TEXT,
        relief="flat", bd=0, padx=_px(7), pady=_px(2), font=(ui_font, 10, "bold"), cursor="hand2",
    )
    toggle_btn.pack(side="right", padx=(_px(3), 0))
    _bind_hover(toggle_btn, bg_normal=ELEV, bg_hover=ELEV_HOVER)
    _mk_tooltip(toggle_btn, "Toggle drawer (Ctrl+D)")

    stop_btn = tk.Button(
        top, text="Stop", bg=DANGER_BG, fg=DANGER, activebackground=DANGER, activeforeground=BG,
        relief="flat", bd=0, padx=_px(9), pady=_px(3), font=(ui_font, 8, "bold"), cursor="hand2",
    )
    stop_btn.pack(side="right", padx=(_px(3), 0))
    _bind_hover(stop_btn, bg_normal=DANGER_BG, bg_hover="#632731", fg_normal=DANGER, fg_hover="#FECACA")
    _mk_tooltip(stop_btn, "Emergency stop & interrupt speech")

    dry_btn = tk.Button(
        top,
        text="DRY" if state["dry_run"] else "LIVE",
        bg=WARN_BG if state["dry_run"] else ELEV,
        fg=WARN if state["dry_run"] else ACCENT,
        activebackground=ELEV_HOVER,
        activeforeground=TEXT,
        relief="flat",
        bd=0,
        padx=_px(7),
        pady=_px(3),
        font=(ui_font, 8, "bold"),
        cursor="hand2",
    )
    dry_btn.pack(side="right", padx=(_px(3), 0))
    _mk_tooltip(dry_btn, "Toggle DRY (plan only) / LIVE mode")

    approvals_btn = tk.Button(
        top, text="Inbox 0", bg=ELEV, fg=MUTED, activebackground=ELEV_HOVER, activeforeground=TEXT,
        relief="flat", bd=0, padx=_px(7), pady=_px(3), font=(ui_font, 8, "bold"), cursor="hand2",
    )
    approvals_btn.pack(side="right")
    _bind_hover(approvals_btn, bg_normal=ELEV, bg_hover=ELEV_HOVER)

    def _cur_mode_badge() -> tuple[str, str, str]:
        try:
            from .autonomy_modes import get_mode_manager

            m = get_mode_manager().effective_mode
        except Exception:
            m = "review"
        return {
            "safe": ("SAFE", OK, OK_BG),
            "review": ("REV", ACCENT, ELEV),
            "auto": ("AUTO", INDIGO, ELEV),
            "turbo": ("TURBO", WARN, WARN_BG),
        }.get(m, ("REV", ACCENT, ELEV))

    _m_txt, _m_fg, _m_bg = _cur_mode_badge()
    mode_btn = tk.Button(
        top, text=_m_txt, bg=_m_bg, fg=_m_fg, activebackground=ELEV_HOVER, activeforeground=TEXT,
        relief="flat", bd=0, padx=_px(7), pady=_px(3), font=(ui_font, 8, "bold"), cursor="hand2",
    )
    mode_btn.pack(side="right", padx=(0, _px(3)))
    _mk_tooltip(mode_btn, "Safety & Autonomy Mode (click to switch; Guardrails ON)")

    def _cycle_mode() -> None:
        from tkinter import messagebox
        from .autonomy_modes import MODE_LABELS, VALID_AUTONOMY_MODES, get_mode_manager, is_less_restrictive

        mgr = get_mode_manager()
        cur_m = mgr.effective_mode
        idx = VALID_AUTONOMY_MODES.index(cur_m) if cur_m in VALID_AUTONOMY_MODES else 1
        nxt = VALID_AUTONOMY_MODES[(idx + 1) % len(VALID_AUTONOMY_MODES)]
        if is_less_restrictive(cur_m, nxt):
            ok_c = messagebox.askyesno(
                "Aero Autonomy Mode",
                f"Switch from {MODE_LABELS[cur_m]} to less restrictive {MODE_LABELS[nxt]}?\n\nMandatory safety protections remain permanently ON.",
                parent=root,
            )
            if not ok_c:
                return
        mgr.set_mode(nxt, scope="session", actor="quick_bar", reason="bar_cycle", confirm_relaxed=True)
        nt, nfg, nbg = _cur_mode_badge()
        mode_btn.configure(text=nt, fg=nfg, bg=nbg)

    mode_btn.configure(command=_cycle_mode)
    _mk_tooltip(approvals_btn, "Pending Approvals (Ctrl+3)")

    egress_lbl = tk.Label(top, text="", bg=EGRESS, fg="#FFF1F2", font=(ui_font, 8, "bold"), padx=_px(6), pady=_px(2), cursor="fleur")

    # Compact RAM chip shown ONLY in pill mode
    pill_ram_lbl = tk.Label(top, text="", bg=BG, fg=MUTED, font=(ui_font, 8), cursor="fleur")

    # ---- Row 2: Prominent Command Input (46px scaled) ----
    input_outer = tk.Frame(root, bg=BG)
    input_outer.pack(fill="x", padx=_px(10), pady=(_px(5), _px(4)))

    input_wrap = tk.Frame(input_outer, bg=INPUT_BG, height=_px(46), highlightthickness=1, highlightbackground=BORDER, highlightcolor=ACCENT)
    input_wrap.pack(fill="x")
    input_wrap.pack_propagate(False)

    # Clickable 5-bar Canvas microphone indicator (also launches voice standby if off)
    mic_canvas = tk.Canvas(input_wrap, width=_px(28), height=_px(28), bg=INPUT_BG, highlightthickness=0, bd=0, cursor="hand2")
    _bar_ids: list[int] = []
    for _bi, _bh in enumerate((6, 12, 16, 11, 6)):
        _bx = _px(4 + _bi * 5)
        _by0 = _px((28 - _bh) // 2)
        _by1 = _px((28 + _bh) // 2)
        _bar_ids.append(mic_canvas.create_rectangle(_bx, _by0, _bx + _px(2), _by1, fill=MUTED, outline=""))
    mic_canvas.pack(side="left", padx=(_px(10), _px(6)))
    _mk_tooltip(mic_canvas, "Voice standby (click to start or check status)")

    send_btn = tk.Button(
        input_wrap, text="Send", bg=ACCENT, fg=BG, activebackground=ACCENT_HOVER, activeforeground=BG,
        relief="flat", bd=0, padx=_px(14), pady=_px(5), font=(ui_font, 9, "bold"), cursor="hand2",
    )
    send_btn.pack(side="right", padx=(_px(6), _px(8)))
    _bind_hover(send_btn, bg_normal=ACCENT, bg_hover=ACCENT_HOVER, fg_normal=BG, fg_hover=BG)

    key_hint_lbl = tk.Label(input_wrap, text="Ctrl+L", bg=INPUT_BG, fg=MUTED, font=("Consolas", 8))
    key_hint_lbl.pack(side="right", padx=(_px(4), _px(2)))

    entry = tk.Entry(
        input_wrap,
        bg=INPUT_BG,
        fg=MUTED,
        insertbackground=ACCENT,
        relief="flat",
        bd=0,
        highlightthickness=0,
        font=(ui_font, 11),
    )
    entry.insert(0, PLACEHOLDER)
    entry.pack(side="left", fill="both", expand=True, padx=(_px(2), _px(4)))

    def _set_input_border(focused: bool, hovered: bool = False) -> None:
        try:
            col = ACCENT if focused else (BORDER_HOVER if hovered else BORDER)
            input_wrap.configure(highlightbackground=col)
        except Exception:
            pass

    def _clear_placeholder(*, keep_focus_text: bool = False) -> None:
        if state["placeholder_on"]:
            entry.delete(0, tk.END)
            entry.configure(fg=TEXT)
            state["placeholder_on"] = False

    def _restore_placeholder(_event=None) -> None:
        if not entry.get().strip() and not state["placeholder_on"]:
            entry.delete(0, tk.END)
            entry.insert(0, PLACEHOLDER)
            entry.configure(fg=MUTED)
            state["placeholder_on"] = True

    def _on_entry_key(e) -> None:
        if state["placeholder_on"] and e.char and ord(e.char) >= 32:
            _clear_placeholder()

    def _on_entry_click(_e=None) -> None:
        _clear_placeholder()

    entry.bind("<FocusIn>", lambda _e: _set_input_border(True), add="+")
    entry.bind("<FocusOut>", lambda _e: (_set_input_border(False), _restore_placeholder()), add="+")
    entry.bind("<Button-1>", _on_entry_click, add="+")
    entry.bind("<<Paste>>", lambda _e: _clear_placeholder(), add="+")
    entry.bind("<KeyPress>", _on_entry_key, add="+")
    input_wrap.bind("<Enter>", lambda _e: _set_input_border(root.focus_get() == entry, True), add="+")
    input_wrap.bind("<Leave>", lambda _e: _set_input_border(root.focus_get() == entry, False), add="+")

    def _draw_mic_bars(*, active_listening: bool = False, standby_on: bool = False) -> None:
        col = OK if active_listening else (ACCENT if standby_on else MUTED)
        phase = int(state["mic_phase"])
        heights = (6, 12, 16, 11, 6)
        for i, bid in enumerate(_bar_ids):
            h = heights[(i + phase) % len(heights)] if active_listening else heights[i]
            y0 = _px((28 - h) // 2)
            y1 = _px((28 + h) // 2)
            bx = _px(4 + i * 5)
            try:
                mic_canvas.coords(bid, bx, y0, bx + _px(2), y1)
                mic_canvas.itemconfigure(bid, fill=col)
            except Exception:
                pass

    def _tick_mic_anim() -> None:
        if not state["alive"] or not state["mic_anim_on"]:
            return
        state["mic_phase"] = (int(state["mic_phase"]) + 1) % 5
        _draw_mic_bars(active_listening=True, standby_on=True)
        _schedule(220, _tick_mic_anim)

    # ---- Row 3: Status & Resource Chip Row ----
    status_row = tk.Frame(root, bg=BG)
    status_row.pack(fill="x", padx=_px(12), pady=(_px(2), _px(2)))

    def _speak_summary() -> None:
        txt = str(state.get("last_summary") or status_var.get() or "").strip()
        if not txt:
            return
        lang = str(state.get("last_lang") or "hinglish")

        def _say_bg() -> None:
            try:
                spk = state.get("speaker")
                if spk is None:
                    from .speaker import VoiceSpeaker

                    spk = VoiceSpeaker(enabled=True)
                    spk.start()
                    state["speaker"] = spk
                spk.say_sync(txt, clean=True, lang=lang)
            except Exception:
                pass

        threading.Thread(target=_say_bg, name="aero-bar-tts", daemon=True).start()

    # Right-side Speak/View Full buttons MUST remain packed before status_lbl (test_ide_inspector invariant).
    speak_btn = tk.Button(
        status_row, text="Speak", command=_speak_summary, bg=ELEV, fg=TEXT,
        relief="flat", bd=0, padx=_px(8), pady=_px(2), font=(ui_font, 8, "bold"), cursor="hand2",
    )
    speak_btn.pack(side="right", padx=(_px(4), 0))
    _bind_hover(speak_btn, bg_normal=ELEV, bg_hover=ELEV_HOVER)

    view_full_btn = tk.Button(
        status_row, text="View Full", command=lambda: _set_tab("response"), bg=ELEV, fg=ACCENT,
        relief="flat", bd=0, padx=_px(8), pady=_px(2), font=(ui_font, 8, "bold"), cursor="hand2",
    )
    view_full_btn.pack(side="right", padx=(_px(5), 0))
    _bind_hover(view_full_btn, bg_normal=ELEV, bg_hover=ELEV_HOVER)

    status_var = tk.StringVar(value="Ready · Multi-turn active")
    status_lbl = tk.Label(
        status_row,
        textvariable=status_var,
        bg=ELEV,
        fg=TEXT,
        font=(ui_font, 8),
        anchor="w",
        justify="left",
        padx=_px(8),
        pady=_px(2),
        highlightthickness=1,
        highlightbackground=BORDER,
        wraplength=_px(240),
    )
    status_lbl.pack(side="left", padx=(0, _px(5)))

    ram_chip = tk.Label(status_row, text="RAM …", bg=ELEV, fg=MUTED, font=(ui_font, 8), padx=_px(7), pady=_px(2), highlightthickness=1, highlightbackground=BORDER)
    ram_chip.pack(side="left", padx=(0, _px(4)))

    vram_chip = tk.Label(status_row, text="", bg=ELEV, fg=MUTED, font=(ui_font, 8), padx=_px(7), pady=_px(2), highlightthickness=1, highlightbackground=BORDER)

    cloud_chip = tk.Label(status_row, text="Local-only", bg=ELEV, fg=INDIGO, font=(ui_font, 8), padx=_px(7), pady=_px(2), highlightthickness=1, highlightbackground="#39447A")
    cloud_chip.pack(side="left")

    # ---- Row 4: Restrained Shortcut Hint Strip ----
    hint_lbl = tk.Label(
        root,
        text="Enter Run  ·  ↑↓ History  ·  Ctrl+D Drawer  ·  Ctrl+M Compact  ·  Ctrl+1–4 Tabs  ·  Shift+Esc Close",
        bg=BG,
        fg=MUTED,
        font=(ui_font, 8),
        anchor="w",
    )
    hint_lbl.pack(fill="x", padx=_px(12), pady=(_px(3), _px(5)))

    def _set_status(msg: str, color: str = TEXT) -> None:
        clean = " ".join((msg or "").split())
        shown = (clean[:46] + "…") if len(clean) > 46 else clean
        status_var.set(shown or "Ready")
        status_lbl.configure(fg=color)

    # ---- Collapsible Fluent Drawer (4 Tabs, Signature-Cached & Scrollable) ----
    drawer = tk.Frame(root, bg=ELEV, highlightthickness=1, highlightbackground=BORDER)
    tab_bar = tk.Frame(drawer, bg=ELEV)
    tab_bar.pack(fill="x", padx=_px(10), pady=(_px(8), _px(6)))
    content = tk.Frame(drawer, bg=ELEV)
    content.pack(fill="both", expand=True, padx=_px(10), pady=(0, _px(10)))

    tab_btns: dict[str, tk.Button] = {}

    def _style_tabs() -> None:
        for k, btn in tab_btns.items():
            active = state["tab"] == k
            btn.configure(bg=ACCENT if active else INPUT_BG, fg=BG if active else TEXT)

    def _clear_content() -> None:
        for w in content.winfo_children():
            w.destroy()

    def _open_confirm_popup(title: str, detail: str, on_approve: Callable[[], None], *, warning: str = "") -> None:
        dlg = tk.Toplevel(root)
        dlg.title(title)
        dlg.attributes("-topmost", True)
        dlg.configure(bg=BG, highlightthickness=1, highlightbackground=WARN)
        dlg.resizable(False, False)
        dw, dh = _px(440), _px(185 if warning else 160)
        nvx, nvy, nvw, nvh = get_virtual_screen_bounds(sw, sh)
        ax, ay = state["pos"]
        dx, dy = compute_popup_bounds(ax, ay, int(state["cur_w"]), int(state["cur_h"]), dw, dh, vx=nvx, vy=nvy, vw=nvw, vh=nvh)
        dlg.geometry(_format_geometry(dw, dh, dx, dy))
        apply_fluent_dwm_style(dlg, border_hex=WARN, enable_backdrop=False)
        dlg.grab_set()
        state["confirm_active"] = True
        _update_accent()

        tk.Label(dlg, text=title, bg=BG, fg=WARN, font=(ui_font, 10, "bold"), anchor="w").pack(fill="x", padx=_px(14), pady=(_px(12), _px(4)))
        tk.Label(dlg, text=detail[:240], bg=BG, fg=TEXT, font=(ui_font, 9), justify="left", wraplength=_px(408), anchor="w").pack(fill="x", padx=_px(14))
        if warning:
            tk.Label(dlg, text=warning[:140], bg=BG, fg=DANGER, font=(ui_font, 8), justify="left", wraplength=_px(408), anchor="w").pack(fill="x", padx=_px(14), pady=(_px(5), 0))

        btn_row = tk.Frame(dlg, bg=BG)
        btn_row.pack(fill="x", padx=_px(14), pady=(_px(14), _px(12)))

        def _finish_dlg() -> None:
            state["confirm_active"] = False
            _update_accent()
            try:
                dlg.destroy()
            except Exception:
                pass

        def _cancel(_e=None) -> None:
            _finish_dlg()
            _set_status("Cancelled.", MUTED)

        def _approve() -> None:
            _finish_dlg()
            on_approve()

        tk.Button(btn_row, text="Cancel (Esc)", command=_cancel, bg=ELEV, fg=TEXT, relief="flat", padx=_px(12), pady=_px(5), font=(ui_font, 9), cursor="hand2").pack(side="right", padx=(_px(6), 0))
        tk.Button(btn_row, text="Approve & Run", command=_approve, bg=OK_BG, fg=OK, relief="flat", padx=_px(12), pady=_px(5), font=(ui_font, 9, "bold"), cursor="hand2").pack(side="right")
        dlg.bind("<Escape>", _cancel)
        dlg.protocol("WM_DELETE_WINDOW", _cancel)
        dlg.focus_force()

    def _run_bg(fn: Callable[[], dict[str, Any]], *, clear_entry: bool = False, refresh_after: bool = True) -> None:
        if state["busy"]:
            return
        state["busy"] = True
        _update_accent()
        _reset_ks()
        _set_status("Working…", INDIGO)

        def _worker() -> None:
            try:
                res = fn()
            except Exception as exc:
                res = {"ok": False, "message": str(exc)}

            def _done() -> None:
                if not state["alive"]:
                    return
                state["busy"] = False
                if res.get("confirm_required") and res.get("pending_intents"):
                    _set_status("Approval required", WARN)
                    intents_p = list(res["pending_intents"])
                    plan_txt = str(res.get("plan") or "")
                    rl = str(res.get("reply_lang") or "en")
                    _open_confirm_popup(
                        "Confirm Aero Action",
                        f"Plan: {plan_txt}",
                        lambda: _run_bg(lambda: session.run_confirmed(intents_p, reply_lang=rl), clear_entry=True),
                        warning="High-impact or confirmed action. WhatsApp messages remain draft-only.",
                    )
                    return
                ok = bool(res.get("ok"))
                msg_str = str(res.get("message") or ("Done." if ok else "Failed."))
                data = res.get("data") if isinstance(res.get("data"), dict) else {}
                full_txt = str(data.get("full_text") or msg_str)
                summary_txt = str(data.get("summary") or msg_str)
                state["last_summary"] = summary_txt
                state["last_full_text"] = full_txt
                state["last_ok"] = ok
                if res.get("reply_lang"):
                    state["last_lang"] = str(res["reply_lang"])
                _set_status(summary_txt, OK if ok else DANGER)
                _update_accent("completed" if ok else "error")
                if ok and clear_entry:
                    entry.delete(0, tk.END)
                    if root.focus_get() != entry:
                        _restore_placeholder()
                if data.get("full_text") or len(full_txt) > 150 or "\n" in full_txt:
                    state["tab"] = "response"
                    state["drawer_sig"] = None
                    if state["minimized"]:
                        _toggle_minimize(force=False)
                    if not state["expanded"]:
                        _toggle_drawer(force=True)
                    else:
                        _render_drawer(force=True)
                elif refresh_after and state["expanded"]:
                    _render_drawer(force=True)
                _refresh_inbox_badge(force=True)

            ui_q.put(_done)

        threading.Thread(target=_worker, name="aero-bar-worker", daemon=True).start()

    def _make_scrollable_frame() -> tk.Frame:
        wrap = tk.Frame(content, bg=ELEV)
        wrap.pack(fill="both", expand=True)
        canvas = tk.Canvas(wrap, bg=ELEV, highlightthickness=0, bd=0, height=_px(150))
        sb = ttk.Scrollbar(wrap, orient="vertical", command=canvas.yview, style="Aurora.Vertical.TScrollbar")
        inner = tk.Frame(canvas, bg=ELEV)

        def _sync_scroll(_e=None) -> None:
            bbox = canvas.bbox("all")
            if not bbox:
                return
            canvas.configure(scrollregion=bbox)
            content_h = bbox[3] - bbox[1]
            view_h = max(1, canvas.winfo_height())
            if content_h > view_h + 2:
                if not sb.winfo_ismapped():
                    sb.pack(side="right", fill="y", padx=(_px(4), 0))
            elif sb.winfo_ismapped():
                sb.pack_forget()

        inner.bind("<Configure>", _sync_scroll)
        win_id = canvas.create_window((0, 0), window=inner, anchor="nw")
        canvas.bind("<Configure>", lambda e: (canvas.itemconfigure(win_id, width=e.width), _sync_scroll()))
        canvas.configure(yscrollcommand=sb.set)
        canvas.pack(side="left", fill="both", expand=True)

        def _on_wheel(ev) -> None:
            delta = int(-1 * (ev.delta / 120)) if getattr(ev, "delta", 0) else 0
            if delta:
                canvas.yview_scroll(delta, "units")

        canvas.bind("<MouseWheel>", _on_wheel)
        inner.bind("<MouseWheel>", _on_wheel)
        return inner

    def _render_timeline(rows: list[dict[str, Any]] | None = None) -> None:
        if rows is None:
            rows = load_execution_timeline(limit=18)
        if not rows:
            tk.Label(content, text="No recent voice or command activity yet.", bg=ELEV, fg=MUTED, font=(ui_font, 9)).pack(anchor="w", pady=_px(14))
            return
        inner = _make_scrollable_frame()
        for row in rows:
            ok_r = bool(row.get("ok"))
            st_raw = str(row.get("status") or ("OK" if ok_r else "FAILED")).upper()
            st_col = OK if ok_r else (WARN if "CLARIFY" in st_raw or "WAIT" in st_raw else DANGER)
            card = tk.Frame(inner, bg=INPUT_BG, highlightthickness=1, highlightbackground=BORDER)
            card.pack(fill="x", pady=_px(2), padx=(0, _px(4)))
            left_col = tk.Frame(card, bg=INPUT_BG)
            left_col.pack(side="left", fill="x", expand=True, padx=_px(8), pady=_px(4))
            raw_t = str(row.get("text") or "")
            norm_t = str(row.get("normalized_text") or "")
            norm_hint = f"  ({norm_t[:22]})" if (norm_t and norm_t.lower() != raw_t.lower() and any(ord(c) > 127 for c in raw_t)) else ""
            tk.Label(left_col, text=f"{row.get('dt') or '--:--:--'}  ·  {raw_t[:36]}{norm_hint}", bg=INPUT_BG, fg=TEXT, font=(ui_font, 8, "bold"), anchor="w").pack(fill="x")
            tk.Label(left_col, text=str(row.get("label") or "")[:44], bg=INPUT_BG, fg=MUTED, font=(ui_font, 8), anchor="w").pack(fill="x")
            msg_raw = " ".join(str(row.get("message") or "").split())
            if msg_raw and msg_raw.lower() != str(row.get("label") or "").strip().lower():
                try:
                    from .brain import scrub_secrets

                    msg_safe = scrub_secrets(msg_raw)
                except Exception:
                    msg_safe = msg_raw
                msg_shown = (msg_safe[:54] + "…") if len(msg_safe) > 54 else msg_safe
                tk.Label(left_col, text=f"↳ {msg_shown}", bg=INPUT_BG, fg=TEXT if ok_r else MUTED, font=(ui_font, 8), anchor="w").pack(fill="x", pady=(1, 0))
            right_col = tk.Frame(card, bg=INPUT_BG)
            right_col.pack(side="right", padx=_px(8), pady=_px(4))
            tk.Label(right_col, text=st_raw[:15], bg=BG, fg=st_col, font=(ui_font, 7, "bold"), padx=_px(6), pady=1).pack(anchor="e")
            lat_parts = []
            if row.get("stt_ms") is not None:
                lat_parts.append(f"stt {row['stt_ms']}ms")
            if row.get("exec_ms") is not None:
                lat_parts.append(f"exec {row['exec_ms']}ms")
            if lat_parts:
                tk.Label(right_col, text=" · ".join(lat_parts), bg=INPUT_BG, fg=MUTED, font=("Consolas", 7)).pack(anchor="e", pady=(2, 0))

    def _render_approvals(rows: list[dict[str, Any]] | None = None) -> None:
        if rows is None:
            rows = mem.list_approvals(status="pending", limit=8)
        if not rows:
            tk.Label(content, text="Approval Inbox is empty.", bg=ELEV, fg=MUTED, font=(ui_font, 9)).pack(anchor="w", pady=_px(14))
            return
        inner = _make_scrollable_frame()
        for item in rows:
            info = parse_approval_card(item)
            aid = info["id"]
            r_col = DANGER if info["risk_tone"] == "danger" else (WARN if info["risk_tone"] == "warning" else ACCENT)
            r_bg = DANGER_BG if info["risk_tone"] == "danger" else (WARN_BG if info["risk_tone"] == "warning" else BG)
            bd_col = DANGER if info["risk_tone"] == "danger" else (WARN if info["risk_tone"] == "warning" else BORDER_HOVER)
            card = tk.Frame(inner, bg=INPUT_BG, highlightthickness=1, highlightbackground=bd_col)
            card.pack(fill="x", pady=_px(2), padx=(0, _px(2)))
            meta = tk.Frame(card, bg=INPUT_BG)
            meta.pack(fill="x", padx=_px(8), pady=(_px(4), _px(1)))
            tk.Label(meta, text=info["risk"], bg=r_bg, fg=r_col, font=(ui_font, 7, "bold"), padx=_px(6), pady=1).pack(side="left", padx=(0, _px(5)))
            tk.Label(meta, text=f"Target: {info['target_app']}", bg=ELEV, fg=MUTED, font=(ui_font, 7), padx=_px(6), pady=1).pack(side="left")
            tk.Label(meta, text=f"#{aid}", bg=INPUT_BG, fg=MUTED, font=("Consolas", 7)).pack(side="right")
            tk.Label(card, text=info["summary"], bg=INPUT_BG, fg=TEXT, font=(ui_font, 9, "bold"), anchor="w", justify="left", wraplength=_px(520)).pack(fill="x", padx=_px(8))
            tk.Label(card, text=info["detail"], bg=INPUT_BG, fg=MUTED, font=("Consolas", 8), anchor="w", justify="left", wraplength=_px(520)).pack(fill="x", padx=_px(8), pady=(1, _px(2)))
            btns = tk.Frame(card, bg=INPUT_BG)
            btns.pack(fill="x", padx=_px(8), pady=(0, _px(4)))
            tk.Button(btns, text="Approve", command=lambda a=aid: _run_bg(lambda: decide_inbox_approval(a, "approved", memory=mem)), bg=OK_BG, fg=OK, relief="flat", padx=_px(11), pady=_px(2), font=(ui_font, 8, "bold"), cursor="hand2").pack(side="right", padx=(_px(5), 0))
            tk.Button(btns, text="Deny", command=lambda a=aid: _run_bg(lambda: decide_inbox_approval(a, "denied", memory=mem)), bg=DANGER_BG, fg=DANGER, relief="flat", padx=_px(11), pady=_px(2), font=(ui_font, 8, "bold"), cursor="hand2").pack(side="right")

    def _render_history(data: dict[str, Any] | None = None) -> None:
        if data is None:
            data = load_history_and_undo(memory=mem, limit=14)
        top_undo = data["file_undo_stack"][0] if data["file_undo_stack"] else None
        bar = tk.Frame(content, bg=INPUT_BG, highlightthickness=1, highlightbackground=BORDER)
        bar.pack(fill="x", pady=(0, _px(6)))
        if top_undo:
            u_txt = f"Reversible file op: {top_undo['op']} ({top_undo['count']} item(s))"
            tk.Label(bar, text=u_txt, bg=INPUT_BG, fg=OK, font=(ui_font, 8, "bold"), anchor="w").pack(side="left", padx=_px(8), pady=_px(5))

            def _confirm_undo() -> None:
                prev = perform_safe_file_undo(dry_run=True)
                _open_confirm_popup(
                    "Undo Last File Op",
                    str(prev.get("message") or "Undo last file operation?"),
                    lambda: _run_bg(lambda: perform_safe_file_undo(dry_run=False)),
                )

            tk.Button(bar, text="Undo Last File Op", command=_confirm_undo, bg="#1E3A5F", fg=ACCENT, relief="flat", padx=_px(10), pady=_px(3), font=(ui_font, 8, "bold"), cursor="hand2").pack(side="right", padx=_px(6), pady=_px(4))
        else:
            tk.Label(bar, text="No reversible file ops recorded (app/web actions are non-reversible).", bg=INPUT_BG, fg=MUTED, font=(ui_font, 8), anchor="w").pack(side="left", padx=_px(8), pady=_px(5))

        eps = data["episodes"]
        if not eps:
            tk.Label(content, text="No recent task episodes.", bg=ELEV, fg=MUTED, font=(ui_font, 8)).pack(anchor="w", pady=_px(6))
            return
        inner = _make_scrollable_frame()
        for ep in eps:
            line = tk.Frame(inner, bg=INPUT_BG, highlightthickness=1, highlightbackground=BORDER)
            line.pack(fill="x", pady=1, padx=(0, _px(4)))
            tk.Label(line, text=f"{ep['command'][:38]}  →  {ep['outcome'][:34]}", bg=INPUT_BG, fg=TEXT, font=(ui_font, 8), anchor="w").pack(side="left", fill="x", expand=True, padx=_px(8), pady=_px(3))
            tk.Label(line, text="NON-REVERSIBLE", bg=BG, fg=MUTED, font=(ui_font, 7), padx=_px(5), pady=1).pack(side="right", padx=_px(6))

    def _render_response() -> None:
        full_txt = str(state.get("last_full_text") or "").strip()
        ok_r = bool(state.get("last_ok", True))
        toolbar = tk.Frame(content, bg=ELEV)
        toolbar.pack(fill="x", pady=(0, _px(6)))
        st_lbl = "OK" if ok_r else "FAILED"
        st_col = OK if ok_r else DANGER
        st_bg = OK_BG if ok_r else DANGER_BG
        tk.Label(toolbar, text=st_lbl, bg=st_bg, fg=st_col, font=(ui_font, 7, "bold"), padx=_px(6), pady=1).pack(side="left", padx=(0, _px(6)))
        info = f"{len(full_txt)} chars · full output" if full_txt else "No response yet."
        tk.Label(toolbar, text=info, bg=ELEV, fg=MUTED, font=(ui_font, 8), anchor="w").pack(side="left")

        def _copy_full() -> None:
            if not full_txt:
                return
            try:
                root.clipboard_clear()
                root.clipboard_append(full_txt)
                _set_status(f"Copied ({len(full_txt)} chars)", OK)
            except Exception:
                pass

        tk.Button(toolbar, text="Copy Full", command=_copy_full, bg=INPUT_BG, fg=TEXT, relief="flat", padx=_px(10), pady=_px(2), font=(ui_font, 8), cursor="hand2").pack(side="right", padx=(_px(4), 0))
        tk.Button(toolbar, text="Read Aloud", command=_speak_summary, bg="#1E3A5F", fg=ACCENT, relief="flat", padx=_px(10), pady=_px(2), font=(ui_font, 8, "bold"), cursor="hand2").pack(side="right")

        box = tk.Frame(content, bg=INPUT_BG, highlightthickness=1, highlightbackground=BORDER)
        box.pack(fill="both", expand=True)
        sb = ttk.Scrollbar(box, orient="vertical", style="Aurora.Vertical.TScrollbar")
        sb.pack(side="right", fill="y", padx=(0, 2), pady=2)
        txt_w = tk.Text(
            box, bg=INPUT_BG, fg=TEXT, insertbackground=ACCENT, relief="flat", wrap="word",
            font=("Consolas", 9), yscrollcommand=sb.set, padx=_px(10), pady=_px(8), height=8,
        )
        txt_w.pack(side="left", fill="both", expand=True)
        sb.configure(command=txt_w.yview)
        txt_w.insert("1.0", full_txt or "Run any command or ask about Antigravity IDE to inspect the full output here.")
        txt_w.configure(state="disabled")

    def _render_drawer(*, force: bool = False) -> None:
        if not state["expanded"] or not state["alive"]:
            return
        tab = str(state["tab"])
        _style_tabs()
        if tab == "response":
            sig = ("response", str(state.get("last_full_text") or ""), bool(state.get("last_ok", True)))
            if not force and state.get("drawer_sig") == sig:
                return
            state["drawer_sig"] = sig
            _clear_content()
            _render_response()
        elif tab == "timeline":
            rows = load_execution_timeline(limit=18)
            sig = ("timeline", tuple((r.get("dt"), r.get("text"), r.get("label"), r.get("ok"), r.get("message")) for r in rows))
            if not force and state.get("drawer_sig") == sig:
                return
            state["drawer_sig"] = sig
            _clear_content()
            _render_timeline(rows)
        elif tab == "approvals":
            rows = mem.list_approvals(status="pending", limit=8)
            sig = ("approvals", tuple((str(i.get("id")), str(i.get("summary"))) for i in rows))
            if not force and state.get("drawer_sig") == sig:
                return
            state["drawer_sig"] = sig
            _clear_content()
            _render_approvals(rows)
        else:
            data = load_history_and_undo(memory=mem, limit=14)
            sig = ("history", tuple((e["command"], e["outcome"]) for e in data["episodes"]), len(data["file_undo_stack"]))
            if not force and state.get("drawer_sig") == sig:
                return
            state["drawer_sig"] = sig
            _clear_content()
            _render_history(data)

    def _set_tab(tab_name: str) -> None:
        state["tab"] = tab_name
        state["drawer_sig"] = None
        if state["minimized"]:
            _toggle_minimize(force=False)
        if not state["expanded"]:
            _toggle_drawer(force=True)
        else:
            _render_drawer(force=True)

    for key, label in (("response", "Response"), ("timeline", "Timeline"), ("approvals", "Approvals"), ("history", "History & Undo")):
        btn = tk.Button(
            tab_bar, text=label, command=lambda k=key: _set_tab(k), bg=INPUT_BG, fg=TEXT,
            relief="flat", bd=0, padx=_px(11), pady=_px(4), font=(ui_font, 8, "bold"), cursor="hand2",
        )
        btn.pack(side="left", padx=(0, _px(5)))
        tab_btns[key] = btn

    # ---- Smooth Stepped Drawer Transition (150ms, 6 frames, zero busy loop) ----
    def _animate_geometry(target_w: int, target_h: int, *, grow_up: bool, on_done: Callable[[], None] | None = None) -> None:
        _cancel_anim()
        nvx, nvy, nvw, nvh = get_virtual_screen_bounds(sw, sh)
        ax, ay = state["pos"]
        start_w = int(state["cur_w"])
        start_h = int(state["cur_h"])
        steps = 6
        if abs(target_h - start_h) < 12:
            nx, ny, nw, nh = compute_anchored_bounds(ax, ay, target_w, target_h, vx=nvx, vy=nvy, vw=nvw, vh=nvh, prev_h=start_h, grow_up=grow_up, min_h=pill_h_t)
            state["pos"] = (nx, ny)
            state["cur_w"] = nw
            state["cur_h"] = nh
            root.geometry(_format_geometry(nw, nh, nx, ny))
            if on_done:
                on_done()
            return

        anchor_bottom = ay + start_h

        def _step(idx: int) -> None:
            if not state["alive"]:
                return
            t = idx / float(steps)
            # Subtle cubic ease-out
            eased = 1.0 - (1.0 - t) ** 3
            iw = int(round(start_w + (target_w - start_w) * eased))
            ih = int(round(start_h + (target_h - start_h) * eased))
            ty = (anchor_bottom - ih) if grow_up else ay
            nx, ny = clamp_position(ax, ty, iw, ih, vx=nvx, vy=nvy, vw=nvw, vh=nvh)
            state["pos"] = (nx, ny)
            state["cur_w"] = iw
            state["cur_h"] = ih
            try:
                root.geometry(_format_geometry(iw, ih, nx, ny))
            except Exception:
                return
            if idx < steps:
                aid = root.after(25, lambda: _step(idx + 1))
                state["anim_ids"].append(aid)
            else:
                state["anim_ids"] = []
                if on_done:
                    on_done()

        _step(1)

    def _on_drag_start(event) -> None:
        _cancel_anim()
        state["drag"] = (int(event.x_root) - int(root.winfo_x()), int(event.y_root) - int(root.winfo_y()))

    def _on_drag_motion(event) -> None:
        drag = state.get("drag")
        if not drag:
            return
        dx_off, dy_off = drag
        w = max(260, int(root.winfo_width() or state["cur_w"]))
        h = max(pill_h_t, int(root.winfo_height() or state["cur_h"]))
        nvx, nvy, nvw, nvh = get_virtual_screen_bounds(sw, sh)
        nx, ny = clamp_position(int(event.x_root) - dx_off, int(event.y_root) - dy_off, w, h, vx=nvx, vy=nvy, vw=nvw, vh=nvh)
        state["pos"] = (nx, ny)
        root.geometry(_format_geometry(w, h, nx, ny))

    def _on_drag_end(_event=None) -> None:
        if state.get("drag") is None:
            return
        state["drag"] = None
        px, py = state["pos"]
        save_bar_position(px, py)

    def _on_reset_pos(_event=None) -> None:
        _cancel_anim()
        if state["minimized"]:
            _toggle_minimize(force=False)
        nwx, nwy, nww, nwh = get_work_area_bounds(sw, sh)
        if state["expanded"]:
            rx, ry, rw, rh = compute_expanded_bounds(nww, nwh, bar_w=drawer_w_t, bar_h=drawer_h_t, bottom_margin=_px(28))
        else:
            rx, ry, rw, rh = compute_bar_bounds(nww, nwh, bar_w=bar_w_t, bar_h=bar_h_t, bottom_margin=_px(28))
        rx += nwx
        ry += nwy
        state["pos"] = (rx, ry)
        state["cur_w"] = rw
        state["cur_h"] = rh
        root.geometry(_format_geometry(rw, rh, rx, ry))
        save_bar_position(rx, ry)
        _set_status("Position reset", MUTED)

    def _toggle_minimize(*, force: bool | None = None) -> None:
        _cancel_anim()
        want = (not state["minimized"]) if force is None else bool(force)
        if want == bool(state["minimized"]):
            return
        state["minimized"] = want
        nvx, nvy, nvw, nvh = get_virtual_screen_bounds(sw, sh)
        ax, ay = state["pos"]
        prev_h = int(state["cur_h"])
        if want:
            if state["expanded"]:
                drawer.pack_forget()
                state["expanded"] = False
                toggle_btn.configure(text="▾")
            input_outer.pack_forget()
            status_row.pack_forget()
            hint_lbl.pack_forget()
            active_app_lbl.pack_forget()
            if state["egress_shown"]:
                egress_lbl.pack_forget()
                state["egress_shown"] = False
            toggle_btn.pack_forget()
            dry_btn.pack_forget()
            approvals_btn.pack_forget()
            pill_ram_lbl.configure(text=str(state.get("ram_txt") or ""))
            pill_ram_lbl.pack(side="left", padx=(_px(2), _px(4)), after=status_pill)
            min_btn.configure(text="□")
            nx, ny, nw, nh = compute_anchored_bounds(ax, ay, pill_w_t, pill_h_t, vx=nvx, vy=nvy, vw=nvw, vh=nvh, prev_h=prev_h, min_h=pill_h_t)
            state["pos"] = (nx, ny)
            state["cur_w"] = nw
            state["cur_h"] = nh
            root.geometry(_format_geometry(nw, nh, nx, ny))
        else:
            pill_ram_lbl.pack_forget()
            min_btn.configure(text="−")
            toggle_btn.pack(side="right", padx=(_px(3), 0), before=stop_btn)
            dry_btn.pack(side="right", padx=(_px(3), 0), after=stop_btn)
            approvals_btn.pack(side="right", after=dry_btn)
            if state.get("active_app"):
                active_app_lbl.pack(side="left", padx=(0, _px(6)), after=status_pill)
            input_outer.pack(fill="x", padx=_px(10), pady=(_px(5), _px(4)))
            status_row.pack(fill="x", padx=_px(12), pady=(_px(2), _px(2)))
            hint_lbl.pack(fill="x", padx=_px(12), pady=(_px(3), _px(5)))
            nx, ny, nw, nh = compute_anchored_bounds(ax, ay, bar_w_t, bar_h_t, vx=nvx, vy=nvy, vw=nvw, vh=nvh, prev_h=prev_h, min_h=pill_h_t)
            state["pos"] = (nx, ny)
            state["cur_w"] = nw
            state["cur_h"] = nh
            root.geometry(_format_geometry(nw, nh, nx, ny))
            entry.focus_force()

    def _toggle_dry() -> None:
        state["dry_run"] = not bool(state["dry_run"])
        is_dry = bool(state["dry_run"])
        dry_btn.configure(
            text="DRY" if is_dry else "LIVE",
            bg=WARN_BG if is_dry else ELEV,
            fg=WARN if is_dry else ACCENT,
        )
        _set_status("DRY mode (plan only)" if is_dry else "LIVE mode active", WARN if is_dry else OK)

    def _on_voice_btn(_e=None) -> None:
        try:
            from .tray import _launch_aero_console, _standby_running

            if _standby_running():
                _set_status("Voice standby active — say 'Hey Aero'", OK)
                return
            _launch_aero_console(["standby"])
            _set_status("Starting voice standby…", ACCENT)
        except Exception as exc:
            _set_status(f"Voice launch failed: {exc}", DANGER)

    def _toggle_drawer(*, force: bool | None = None, animate: bool = True) -> None:
        if state["minimized"]:
            _toggle_minimize(force=False)
        want = (not state["expanded"]) if force is None else bool(force)
        if want == bool(state["expanded"]):
            return
        state["expanded"] = want
        nvx, nvy, nvw, nvh = get_virtual_screen_bounds(sw, sh)
        _ax, ay = state["pos"]
        if want:
            grow_up = ay >= (nvy + nvh // 2)
            state["grow_up"] = grow_up
            toggle_btn.configure(text="▴")
            drawer.pack(fill="both", expand=True, padx=_px(12), pady=(0, _px(10)))
            _render_drawer(force=True)
            if animate:
                _animate_geometry(drawer_w_t, drawer_h_t, grow_up=grow_up)
            else:
                nx, ny, nw, nh = compute_anchored_bounds(state["pos"][0], state["pos"][1], drawer_w_t, drawer_h_t, vx=nvx, vy=nvy, vw=nvw, vh=nvh, prev_h=int(state["cur_h"]), grow_up=grow_up, min_h=pill_h_t)
                state["pos"] = (nx, ny)
                state["cur_w"] = nw
                state["cur_h"] = nh
                root.geometry(_format_geometry(nw, nh, nx, ny))
        else:
            grow_up = bool(state["grow_up"])
            toggle_btn.configure(text="▾")

            def _hide_after() -> None:
                if not state["expanded"]:
                    drawer.pack_forget()

            if animate:
                _animate_geometry(bar_w_t, bar_h_t, grow_up=grow_up, on_done=_hide_after)
            else:
                drawer.pack_forget()
                nx, ny, nw, nh = compute_anchored_bounds(state["pos"][0], state["pos"][1], bar_w_t, bar_h_t, vx=nvx, vy=nvy, vw=nvw, vh=nvh, prev_h=int(state["cur_h"]), grow_up=grow_up, min_h=pill_h_t)
                state["pos"] = (nx, ny)
                state["cur_w"] = nw
                state["cur_h"] = nh
                root.geometry(_format_geometry(nw, nh, nx, ny))

    def _refresh_inbox_badge(*, force: bool = False) -> None:
        db_p = Path(getattr(mem, "path", Path.home() / ".aero" / "memory.sqlite"))
        changed, sig = should_refresh_file_sig(db_p, state.get("db_sig"))
        if not force and not changed:
            return
        state["db_sig"] = sig
        try:
            n_app = len(mem.list_approvals(status="pending", limit=20))
        except Exception:
            n_app = 0
        if n_app != state.get("inbox_count"):
            state["inbox_count"] = n_app
            approvals_btn.configure(
                text=f"Inbox {n_app}",
                bg=WARN_BG if n_app > 0 else ELEV,
                fg=WARN if n_app > 0 else MUTED,
            )

    def _on_stop() -> None:
        ks.trigger("Control Bar Stop")
        request_remote_stop(reason="Control Bar Stop")
        spk = state.get("speaker")
        if spk is not None:
            try:
                spk.cancel()
            except Exception:
                pass
        _update_accent("stopped")
        _set_status("Stop sent — interrupting Aero", DANGER)

    def _on_enter(_event=None) -> None:
        if state["placeholder_on"]:
            return
        cmd = entry.get().strip()
        if not cmd or state["busy"]:
            return
        if not state["hist"] or state["hist"][-1] != cmd:
            state["hist"].append(cmd)
            if len(state["hist"]) > 30:
                state["hist"] = state["hist"][-30:]
        state["hist_idx"] = len(state["hist"])
        _run_bg(lambda: dispatch(cmd), clear_entry=True)

    def _on_clear_entry(_event=None) -> str:
        entry.delete(0, tk.END)
        state["placeholder_on"] = False
        entry.configure(fg=TEXT)
        return "break"

    def _on_escape(_event=None) -> str:
        if state["expanded"]:
            _toggle_drawer(force=False)
            return "break"
        if not state["placeholder_on"] and entry.get().strip():
            entry.delete(0, tk.END)
            return "break"
        _on_close()
        return "break"

    def _on_hist(delta: int) -> str:
        hist = state["hist"]
        if not hist:
            return "break"
        idx = max(0, min(len(hist), state["hist_idx"] + delta))
        state["hist_idx"] = idx
        state["placeholder_on"] = False
        entry.configure(fg=TEXT)
        entry.delete(0, tk.END)
        if idx < len(hist):
            entry.insert(0, hist[idx])
        return "break"

    def _on_close(_event=None) -> None:
        state["alive"] = False
        state["mic_anim_on"] = False
        _cancel_anim()
        for tt in state["tooltips"]:
            tt.hide()
        spk = state.get("speaker")
        if spk is not None:
            try:
                spk.stop()
            except Exception:
                pass
        for aid in state["after_ids"]:
            try:
                root.after_cancel(aid)
            except Exception:
                pass
        try:
            root.destroy()
        except Exception:
            pass

    def _poll_status() -> None:
        if not state["alive"]:
            return
        from .overlay import format_egress_badge

        snap = read_desktop_state()
        cloud_on = bool(snap.get("cloud_sharing", False))
        egress_prov = str(snap.get("egress_provider") or "")
        egress_txt = format_egress_badge(cloud_on, egress_prov, max_provider_len=14)
        if egress_txt and not state["minimized"]:
            egress_lbl.configure(text=egress_txt)
            if not state["egress_shown"]:
                egress_lbl.pack(side="right", padx=(0, _px(5)), after=approvals_btn)
                state["egress_shown"] = True
        elif state["egress_shown"]:
            egress_lbl.pack_forget()
            state["egress_shown"] = False
        if cloud_on:
            cloud_chip.configure(text=f"Cloud: {(egress_prov or 'active')[:10]}", fg=DANGER, highlightbackground=DANGER)
        else:
            cloud_chip.configure(text="Local-only", fg=INDIGO, highlightbackground="#39447A")

        from .status_contracts import classify_voice_worker_state

        raw_lbl = str(snap.get("label") or "Standby OFF")
        vw = classify_voice_worker_state(snap)
        worker_st = vw["worker_state"]
        standby_on = worker_st in {"STARTING", "LISTENING", "PAUSED"}
        state["standby_running"] = standby_on
        dot_col = OK if worker_st == "LISTENING" else (WARN if worker_st in {"STARTING", "PAUSED"} else (DANGER if worker_st == "ERROR" else MUTED))
        pill_bg = OK_BG if worker_st == "LISTENING" else (DANGER_BG if worker_st == "ERROR" else (WARN_BG if worker_st in {"STARTING", "PAUSED"} else ELEV))
        lbl_cap = 14 if (state["minimized"] or egress_txt) else 18
        show_lbl = f"Voice: {worker_st}" if worker_st in {"STOPPED", "ERROR", "STARTING"} else raw_lbl
        state_dot.configure(fg=dot_col, bg=pill_bg)
        state_lbl.configure(text=show_lbl[:lbl_cap], fg=TEXT if worker_st == "LISTENING" else (DANGER if worker_st == "ERROR" else MUTED), bg=pill_bg)
        status_pill.configure(bg=pill_bg, highlightbackground=dot_col if worker_st in {"LISTENING", "ERROR"} else BORDER)

        # Gentle mic-bar animation ONLY while freshly LISTENING (never stale green!)
        want_anim = worker_st == "LISTENING"
        if want_anim and not state["mic_anim_on"]:
            state["mic_anim_on"] = True
            _tick_mic_anim()
        elif not want_anim:
            state["mic_anim_on"] = False
            _draw_mic_bars(active_listening=False, standby_on=standby_on)

        if not state["busy"] and not state["confirm_active"]:
            _update_accent(st_key)
        _refresh_inbox_badge()
        _schedule(750, _poll_status)

    def _poll_active_app() -> None:
        if not state["alive"]:
            return
        try:
            from .screen_find import get_foreground_title

            app_txt = _short_active_app(get_foreground_title())
        except Exception:
            app_txt = ""
        if app_txt != state.get("active_app"):
            state["active_app"] = app_txt
            if app_txt and not state["minimized"]:
                active_app_lbl.configure(text=app_txt)
                if not active_app_lbl.winfo_ismapped():
                    active_app_lbl.pack(side="left", padx=(0, _px(6)), after=status_pill)
            elif active_app_lbl.winfo_ismapped():
                active_app_lbl.pack_forget()
        _schedule(1500, _poll_active_app)

    def _poll_resources() -> None:
        if not state["alive"]:
            return
        if not state["res_busy"]:
            state["res_busy"] = True

            def _probe() -> None:
                try:
                    snap = get_resource_snapshot()
                    txt, col = format_resource_pill(snap)
                    if " · " in txt:
                        ram_t, vram_t = txt.split(" · ", 1)
                    else:
                        ram_t, vram_t = txt, ""
                except Exception:
                    ram_t, vram_t, col = "RAM n/a", "", MUTED

                def _apply() -> None:
                    state["res_busy"] = False
                    if not state["alive"]:
                        return
                    col_a = OK if col == "#22c55e" else (WARN if col == "#f59e0b" else (DANGER if col == "#ef4444" else MUTED))
                    state["ram_txt"] = ram_t
                    state["vram_txt"] = vram_t
                    ram_chip.configure(text=ram_t, fg=col_a)
                    if state["minimized"]:
                        pill_ram_lbl.configure(text=ram_t, fg=col_a)
                    if vram_t:
                        vram_chip.configure(text=vram_t, fg=col_a)
                        if not vram_chip.winfo_ismapped():
                            vram_chip.pack(side="left", padx=(0, _px(4)), after=ram_chip)
                    elif vram_chip.winfo_ismapped():
                        vram_chip.pack_forget()

                ui_q.put(_apply)

            threading.Thread(target=_probe, name="aero-bar-res", daemon=True).start()
        _schedule(3000, _poll_resources)

    def _poll_drawer() -> None:
        if not state["alive"]:
            return
        if state["expanded"] and not state["busy"] and state["tab"] != "response":
            _render_drawer()
        _schedule(2000, _poll_drawer)

    def _drain_ui_queue() -> None:
        if not state["alive"]:
            return
        while True:
            try:
                cb = ui_q.get_nowait()
            except queue.Empty:
                break
            try:
                cb()
            except Exception:
                pass
        _schedule(40, _drain_ui_queue)

    close_btn.configure(command=_on_close)
    min_btn.configure(command=_toggle_minimize)
    toggle_btn.configure(command=_toggle_drawer)
    stop_btn.configure(command=_on_stop)
    dry_btn.configure(command=_toggle_dry)
    send_btn.configure(command=_on_enter)
    approvals_btn.configure(command=lambda: _set_tab("approvals"))
    mic_canvas.bind("<Button-1>", _on_voice_btn)

    for drag_widget in (accent_bar, top, grip, logo_lbl, brand_lbl, status_pill, state_dot, state_lbl, active_app_lbl, pill_ram_lbl, egress_lbl):
        drag_widget.bind("<ButtonPress-1>", _on_drag_start)
        drag_widget.bind("<B1-Motion>", _on_drag_motion)
        drag_widget.bind("<ButtonRelease-1>", _on_drag_end)
    for reset_widget in (grip, logo_lbl, brand_lbl):
        reset_widget.bind("<Double-Button-1>", _on_reset_pos)

    entry.bind("<Return>", _on_enter)
    entry.bind("<Up>", lambda _e: _on_hist(-1))
    entry.bind("<Down>", lambda _e: _on_hist(1))
    root.bind("<Escape>", _on_escape)
    entry.bind("<Escape>", _on_escape)
    root.bind("<Shift-Escape>", _on_close)
    entry.bind("<Shift-Escape>", _on_close)
    root.bind("<Control-d>", lambda _e: (_toggle_drawer(), "break")[1])
    root.bind("<Control-m>", lambda _e: (_toggle_minimize(), "break")[1])
    entry.bind("<Control-l>", _on_clear_entry)
    for _idx, _tname in enumerate(("response", "timeline", "approvals", "history"), 1):
        root.bind(f"<Control-Key-{_idx}>", lambda _e, tn=_tname: (_set_tab(tn), "break")[1])
    root.protocol("WM_DELETE_WINDOW", _on_close)

    # Keep placeholder visible until user clicks/types/pastes (no FocusIn wipe on startup!)
    _draw_mic_bars(active_listening=False, standby_on=False)
    _drain_ui_queue()
    _poll_status()
    _poll_active_app()
    _poll_resources()
    _poll_drawer()
    root.mainloop()
    return 0
