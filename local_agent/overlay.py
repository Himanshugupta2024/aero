"""Click-through non-focus-stealing Win32 layered status pill and Orbital Prism AI pointer."""

from __future__ import annotations

import ctypes
import functools
import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
from ctypes import wintypes
from pathlib import Path

_ASSETS_DIR = Path(__file__).resolve().parent / "assets"

_WS_POPUP = 0x80000000
_WS_EX_TOPMOST = 0x00000008
_WS_EX_TRANSPARENT = 0x00000020
_WS_EX_TOOLWINDOW = 0x00000080
_WS_EX_LAYERED = 0x00080000
_WS_EX_NOACTIVATE = 0x08000000
_SW_SHOWNA = 8
_SW_HIDE = 0
_WM_NCHITTEST = 0x0084
_HTTRANSPARENT = -1
_ULW_ALPHA = 0x00000002
_AC_SRC_OVER = 0
_AC_SRC_ALPHA = 1
_HWND_TOPMOST = -1
_SWP_NOMOVE = 0x0002
_SWP_NOSIZE = 0x0001
_SWP_NOACTIVATE = 0x0010
_WDA_MONITOR = 0x00000001
_WDA_EXCLUDEFROMCAPTURE = 0x00000011
_WM_DPICHANGED = 0x02E0
_WM_DISPLAYCHANGE = 0x007E


def _apply_display_affinity(hwnd: int) -> tuple[bool, int, int]:
    """Exclude an overlay HWND from capture with proper 64-bit argtypes and WDA_MONITOR fallback."""
    if os.name != "nt" or not hwnd:
        return False, 0, 0
    u32 = ctypes.WinDLL("user32", use_last_error=True)
    u32.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]
    u32.SetWindowDisplayAffinity.restype = wintypes.BOOL
    ctypes.set_last_error(0)
    if u32.SetWindowDisplayAffinity(hwnd, _WDA_EXCLUDEFROMCAPTURE):
        return True, _WDA_EXCLUDEFROMCAPTURE, 0
    err = int(ctypes.get_last_error())
    ctypes.set_last_error(0)
    if u32.SetWindowDisplayAffinity(hwnd, _WDA_MONITOR):
        return True, _WDA_MONITOR, err
    return False, 0, int(ctypes.get_last_error()) or err


def _get_hwnd_dpi_scale(hwnd: int = 0) -> float:
    """Return per-monitor DPI scale factor clamped to [1.0, 2.5] (1.0 on non-Windows/errors)."""
    if os.name != "nt":
        return 1.0
    try:
        u32 = ctypes.windll.user32
        dpi = int(u32.GetDpiForWindow(int(hwnd))) if hwnd else 96
        if dpi <= 0:
            return 1.0
        return max(1.0, min(2.5, dpi / 96.0))
    except Exception:
        return 1.0


def _hex_rgba(hex_color: str, alpha: int = 255) -> tuple[int, int, int, int]:
    s = (hex_color or "#38bdf8").strip().lstrip("#")
    if len(s) == 6:
        try:
            return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16), alpha
        except ValueError:
            pass
    return 56, 189, 248, alpha


def _load_ui_font(size: int):
    from PIL import ImageFont

    for path in (
        r"C:\Windows\Fonts\seguisb.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
    ):
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


@functools.lru_cache(maxsize=8)
def _load_sprite(name: str, size: int):
    """Load and resize bundled Nano Banana RGBA icon asset cleanly."""
    p = _ASSETS_DIR / name
    if not p.is_file():
        return None
    try:
        from PIL import Image

        return Image.open(p).convert("RGBA").resize((size, size), Image.Resampling.LANCZOS)
    except Exception:
        return None


@functools.lru_cache(maxsize=48)
def _render_glass_capsule_layer(
    width: int,
    height: int,
    box: tuple[int, int, int, int],
    radius: int,
    accent: tuple[int, int, int],
    fill_alpha: int,
):
    """Cache blurred drop-shadow + frosted glass capsule bitmap so animation frames skip GaussianBlur."""
    from PIL import Image, ImageDraw, ImageFilter

    x0, y0, x1, y1 = box
    shadow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    sd.rounded_rectangle((x0, y0 + 2, x1, y1 + 2), radius=radius, fill=(0, 0, 0, 120))
    out = shadow.filter(ImageFilter.GaussianBlur(radius=4))

    d = ImageDraw.Draw(out)
    d.rounded_rectangle(box, radius=radius, fill=(13, 17, 29, fill_alpha), outline=(255, 255, 255, 48), width=1)
    if x1 - x0 > radius * 2:
        d.line([(x0 + radius, y0 + 1), (x1 - radius, y0 + 1)], fill=(255, 255, 255, 58), width=1)
    d.rounded_rectangle((x0 + 1, y0 + 1, x1 - 1, y1 - 1), radius=max(1, radius - 1), outline=(*accent, 42), width=1)
    return out


def _draw_glass_capsule(im, box: tuple[int, int, int, int], *, radius: int, accent: tuple[int, int, int], fill_alpha: int = 204):
    """Composite cached frosted dark-glass capsule layer onto im."""
    from PIL import Image

    layer = _render_glass_capsule_layer(im.size[0], im.size[1], tuple(box), int(radius), tuple(accent), int(fill_alpha))
    return Image.alpha_composite(im, layer)


@functools.lru_cache(maxsize=32)
def _render_orb_aura_layer(width: int, height: int, orb_cx: int, cy: int, rgb: tuple[int, int, int]):
    """Cache blurred ambient color aura around the status orb."""
    from PIL import Image, ImageDraw, ImageFilter

    aura = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    ad = ImageDraw.Draw(aura)
    ad.ellipse((orb_cx - 14, cy - 14, orb_cx + 14, cy + 14), fill=(*rgb, 90))
    return aura.filter(ImageFilter.GaussianBlur(radius=5))


@functools.lru_cache(maxsize=32)
def _render_pointer_glow_layer(width: int, height: int, gcx: int, gcy: int, primary: tuple[int, int, int], pulse: bool):
    """Cache blurred radial glow behind pointer so 33 ms animation ticks perform zero blurs."""
    from PIL import Image, ImageDraw, ImageFilter

    glow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.ellipse((gcx - 20, gcy - 20, gcx + 20, gcy + 20), fill=(*primary, 110 if pulse else 75))
    return glow.filter(ImageFilter.GaussianBlur(radius=7))


def get_virtual_screen_bounds() -> tuple[int, int, int, int]:
    """Return Windows virtual desktop bounds (x, y, width, height) covering all monitors."""
    try:
        u32 = ctypes.windll.user32
        vx = int(u32.GetSystemMetrics(76))  # SM_XVIRTUALSCREEN
        vy = int(u32.GetSystemMetrics(77))  # SM_YVIRTUALSCREEN
        vw = int(u32.GetSystemMetrics(78))  # SM_CXVIRTUALSCREEN
        vh = int(u32.GetSystemMetrics(79))  # SM_CYVIRTUALSCREEN
        if vw > 0 and vh > 0:
            return vx, vy, max(640, vw), max(480, vh)
        return 0, 0, max(640, int(u32.GetSystemMetrics(0))), max(480, int(u32.GetSystemMetrics(1)))
    except Exception:
        return 0, 0, 1920, 1080


def clamp_pointer_origin(
    px: int,
    py: int,
    *,
    ptr_w: int,
    ptr_h: int,
    ptr_cx: int,
    ptr_cy: int,
    bounds: tuple[int, int, int, int],
) -> tuple[int, int, int, bool]:
    """Clamp pointer overlay top-left inside virtual multi-monitor bounds (supports negative coords)."""
    vx, vy, vw, vh = bounds
    v_right = vx + vw
    v_bottom = vy + vh
    flip = px > (v_right - ptr_w + ptr_cx)
    cx_use = (ptr_w - ptr_cx) if flip else ptr_cx
    wx = max(vx, min(max(vx, v_right - ptr_w), int(px) - cx_use))
    wy = max(vy, min(max(vy, v_bottom - ptr_h), int(py) - ptr_cy))
    return wx, wy, cx_use, flip


def render_status_pill(text: str, color: str = "#38bdf8", width: int = 380, height: int = 52, *, scale: float = 1.0):
    """Render compact auto-sizing frosted Dynamic-Island pill with Nano Banana 3D Aero orb."""
    from PIL import Image, ImageDraw

    sc = max(1.0, min(2.5, float(scale or 1.0)))
    im = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    rgb = _hex_rgba(color)[:3]
    shown = (text or "Aero Ready").strip()[:34]
    if shown == "Aero Companion Ready":
        shown = "Aero Ready"

    font = _load_ui_font(max(10, int(round(14 * sc))))
    tb = ImageDraw.Draw(im).textbbox((0, 0), shown, font=font)
    tw = max(int(round(44 * sc)), int(tb[2] - tb[0]))

    pill_h = min(height - 8, int(round(38 * sc)))
    y0 = (height - pill_h) // 2
    y1 = y0 + pill_h
    cy = (y0 + y1) // 2
    orb_sz = max(16, int(round(28 * sc)))
    pad_l = int(round(46 * sc))
    pad_r = int(round(18 * sc))
    pill_w = min(width - int(round(14 * sc)), max(int(round(136 * sc)), pad_l + tw + pad_r))
    x1 = width - int(round(7 * sc))
    x0 = x1 - pill_w
    orb_cx = x0 + int(round(21 * sc))

    im = _draw_glass_capsule(im, (x0, y0, x1, y1), radius=pill_h // 2, accent=rgb)

    # Cached ambient color aura around orb edge (inside translucent glass)
    im = Image.alpha_composite(im, _render_orb_aura_layer(width, height, orb_cx, cy, rgb))

    orb = _load_sprite("aero_orb.png", orb_sz)
    d = ImageDraw.Draw(im)
    if orb is not None:
        im.alpha_composite(orb, (orb_cx - orb_sz // 2, cy - orb_sz // 2))
        d = ImageDraw.Draw(im)
    else:
        r_orb = max(8, orb_sz // 2 - 2)
        d.ellipse((orb_cx - r_orb, cy - r_orb, orb_cx + r_orb, cy + r_orb), fill=(*rgb, 240))

    # Micro status dot tucked on lower-right rim of the 3D orb
    dot_off = int(round(5 * sc))
    dot_out = int(round(12 * sc))
    d.ellipse((orb_cx + dot_off, cy + dot_off, orb_cx + dot_out, cy + dot_out), fill=(13, 17, 29, 245))
    d.ellipse((orb_cx + dot_off + 1, cy + dot_off + 1, orb_cx + dot_out - 1, cy + dot_out - 1), fill=(*rgb, 255))
    d.text((orb_cx + int(round(21 * sc)), cy), shown, fill=(244, 247, 254, 252), font=font, anchor="lm")
    return im


@functools.lru_cache(maxsize=48)
def _render_pointer_static_layers(
    width: int,
    height: int,
    cx: int,
    cy: int,
    pulse: bool,
    tag: str,
    flip_left: bool,
    accent_rgb: tuple[int, int, int] = (),
):
    """Build and cache static pointer glow + glass dart + frosted label pill (zero blur per frame)."""
    from PIL import Image, ImageDraw

    if len(accent_rgb) == 3:
        primary = accent_rgb
        secondary = accent_rgb
    else:
        primary = (249, 115, 22) if pulse else (56, 189, 248)
        secondary = (34, 197, 94) if pulse else (168, 85, 247)
    gcx, gcy = cx + 6, cy + 6

    glow = _render_pointer_glow_layer(width, height, gcx, gcy, primary, pulse).copy()
    fg = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    d = ImageDraw.Draw(fg)
    sprite = _load_sprite("aero_cursor.png", 44)
    if sprite is not None:
        sx = max(0, min(width - 44, cx - 10))
        sy = max(0, min(height - 44, cy - 9))
        fg.alpha_composite(sprite, (sx, sy))
    else:
        d.ellipse((cx - 12, cy - 12, cx + 12, cy + 12), fill=(*primary, 235), outline=(255, 255, 255, 210))

    if tag:
        font = _load_ui_font(13)
        tb = ImageDraw.Draw(fg).textbbox((0, 0), tag, font=font)
        tw = max(36, int(tb[2] - tb[0]))
        y0 = max(4, min(height - 34, cy - 7))
        y1 = y0 + 30
        tag_cy = (y0 + y1) // 2
        if flip_left:
            x1 = cx - 18
            x0 = max(6, x1 - tw - 32)
        else:
            x0 = cx + 38
            x1 = min(width - 6, x0 + tw + 32)
        fg = _draw_glass_capsule(fg, (x0, y0, x1, y1), radius=15, accent=primary, fill_alpha=212)
        d = ImageDraw.Draw(fg)
        d.ellipse((x0 + 10, tag_cy - 4, x0 + 18, tag_cy + 4), fill=(*secondary, 255))
        d.text((x0 + 23, tag_cy), tag, fill=(244, 247, 254, 252), font=font, anchor="lm")
    return glow, fg


def render_prism_pointer(
    *,
    pulse: bool = False,
    label: str = "",
    angle_deg: float = 0.0,
    ripple_phase: float = 0.0,
    width: int = 310,
    height: int = 84,
    center: tuple[int, int] = (42, 42),
    flip_left: bool = False,
    state: str = "",
    accent_color: str = "",
):
    """Render Aero pointer using cached Nano Banana 3D glass dart + frosted tag pill (0 blurs/frame)."""
    from PIL import Image, ImageDraw

    cx, cy = center
    tag = (label or "").strip()[:26]
    st_key = (state or "").strip().lower().replace(" ", "_")
    col_hex = accent_color or (_ACTIVITY_STATES[st_key][1] if st_key in _ACTIVITY_STATES else "")
    accent_rgb: tuple[int, int, int] = _hex_rgba(col_hex)[:3] if col_hex else ()  # type: ignore[assignment]
    primary = accent_rgb if len(accent_rgb) == 3 else ((249, 115, 22) if pulse else (56, 189, 248))
    gcx, gcy = cx + 6, cy + 6

    glow, fg = _render_pointer_static_layers(width, height, cx, cy, bool(pulse), tag, bool(flip_left), accent_rgb)
    im = glow.copy()
    d = ImageDraw.Draw(im)
    if pulse:
        rr = 14.0 + 18.0 * ripple_phase
        ra = max(30, int(225 * (1.0 - ripple_phase)))
        d.ellipse((gcx - rr, gcy - rr, gcx + rr, gcy + rr), outline=(*primary, ra), width=2)
    else:
        br = 21.0 + 1.5 * math.sin(math.radians(angle_deg))
        d.ellipse((gcx - br, gcy - br, gcx + br, gcy + br), outline=(*primary, 85 if accent_rgb else 65), width=1)
    return Image.alpha_composite(im, fg)


_ACTIVITY_STATES: dict[str, tuple[str, str]] = {
    "idle": ("Aero Ready", "#38bdf8"),
    "listening": ("Listening...", "#22c55e"),
    "thinking": ("Thinking...", "#a855f7"),
    "acting": ("Acting...", "#f97316"),
    "waiting": ("Waiting...", "#f59e0b"),
    "waiting_for_user": ("Waiting for user...", "#f59e0b"),
    "verifying": ("Verifying...", "#38bdf8"),
    "confirmation_required": ("Confirmation required", "#f59e0b"),
    "blocked": ("Blocked", "#ef4444"),
    "failed": ("Failed", "#ef4444"),
    "completed": ("Completed", "#22c55e"),
    "capturing": ("LIVE LOCAL", "#06b6d4"),
    "capture_paused": ("CAPTURE PAUSED", "#f59e0b"),
    "capture_blocked": ("CAPTURE BLOCKED", "#ef4444"),
    "cloud_sharing": ("SHARING SCREEN", "#e11d48"),
}


class _CURSORINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("hCursor", wintypes.HANDLE),
        ("ptScreenPos", wintypes.POINT),
    ]


def get_cursor_info() -> dict:
    """Read Windows cursor visibility & screen coordinates safely (never modifies settings)."""
    if os.name != "nt":
        return {"ok": False, "cursor_visible": True, "x": 0, "y": 0}
    try:
        ci = _CURSORINFO()
        ci.cbSize = ctypes.sizeof(_CURSORINFO)
        if not ctypes.windll.user32.GetCursorInfo(ctypes.byref(ci)):
            return {"ok": False, "cursor_visible": True, "x": 0, "y": 0}
        return {
            "ok": True,
            "cursor_visible": bool(ci.flags & 0x00000001),  # CURSOR_SHOWING
            "x": int(ci.ptScreenPos.x),
            "y": int(ci.ptScreenPos.y),
        }
    except Exception:
        return {"ok": False, "cursor_visible": True, "x": 0, "y": 0}


def ensure_cursor_visible(max_steps: int = 8) -> dict:
    """Restore Win32 cursor visibility ONLY when CURSOR_SHOWING is clear (bounded counter steps)."""
    if os.name != "nt":
        return {"ok": True, "restored": False, "cursor_visible": True, "steps": 0}
    info = get_cursor_info()
    if info["ok"] and info["cursor_visible"]:
        return {"ok": True, "restored": False, "cursor_visible": True, "steps": 0}
    steps = 0
    try:
        u32 = ctypes.windll.user32
        for _ in range(max(1, min(16, int(max_steps)))):
            steps += 1
            cnt = int(u32.ShowCursor(True))
            if cnt >= 0:
                break
        after = get_cursor_info()
        return {"ok": True, "restored": bool(after.get("cursor_visible", False)), "cursor_visible": bool(after.get("cursor_visible", False)), "steps": steps}
    except Exception:
        return {"ok": False, "restored": False, "cursor_visible": False, "steps": steps}


class OverlayUI:
    """Controller for isolated Win32 layered overlay subprocess."""

    def __init__(self, enabled: bool = True, *, state_path: Path | None = None) -> None:
        self.enabled = enabled
        self.state_path = state_path
        self._proc: subprocess.Popen[str] | None = None
        self._err_fh = None
        self._lock = threading.Lock()
        self._stopped = False
        self._last_restart_ts = 0.0
        self._restart_count = 0
        self._last_status: tuple[str, str] | None = None
        self._activity_state: str = "idle"
        self._controlled_app: str = ""
        self._last_pointer_label: str = ""
        self._last_pointer_pos: tuple[int, int] | None = None

    def _open_err_log(self):
        try:
            home = Path(os.environ.get("AERO_HOME") or (Path.home() / ".aero"))
            if home.is_dir():
                return open(home / "overlay.err.log", "a", encoding="utf-8", errors="replace")
        except Exception:
            pass
        return None

    def _close_err_fh_locked(self) -> None:
        fh = self._err_fh
        self._err_fh = None
        if fh is not None:
            try:
                fh.close()
            except Exception:
                pass

    def _spawn_locked(self) -> bool:
        try:
            env = os.environ.copy()
            creation = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            self._close_err_fh_locked()
            self._err_fh = self._open_err_log()
            self._proc = subprocess.Popen(
                [sys.executable, "-m", "local_agent.overlay"],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=self._err_fh if self._err_fh is not None else subprocess.DEVNULL,
                text=True,
                env=env,
                creationflags=creation,
            )
            return True
        except Exception:
            self._close_err_fh_locked()
            self._proc = None
            return False

    def start(self) -> "OverlayUI":
        with self._lock:
            if not self.enabled or self._proc is not None:
                return self
            self._stopped = False
            self._restart_count = 0
            if not self._spawn_locked():
                self.enabled = False
        return self

    def _maybe_restart_locked(self) -> bool:
        if not self.enabled or self._stopped or self._restart_count >= 5:
            return False
        now = time.monotonic()
        if (now - self._last_restart_ts) < 2.0:
            return False
        self._last_restart_ts = now
        self._restart_count += 1
        ok = self._spawn_locked()
        if ok and self._last_status is not None and self._proc is not None and self._proc.stdin is not None:
            try:
                txt, col = self._last_status
                self._proc.stdin.write(json.dumps({"kind": "status", "text": txt, "color": col}) + "\n")
                self._proc.stdin.flush()
            except Exception:
                pass
        return ok

    def _send(self, payload: dict) -> None:
        with self._lock:
            if not self.enabled or self._stopped:
                return
            if self._proc is None or self._proc.poll() is not None:
                if not self._maybe_restart_locked():
                    return
            if self._proc is None or self._proc.stdin is None:
                return
            try:
                self._proc.stdin.write(json.dumps(payload) + "\n")
                self._proc.stdin.flush()
            except Exception:
                if self._maybe_restart_locked() and self._proc is not None and self._proc.stdin is not None:
                    try:
                        self._proc.stdin.write(json.dumps(payload) + "\n")
                        self._proc.stdin.flush()
                    except Exception:
                        pass

    def stop(self) -> None:
        with self._lock:
            self._stopped = True
            proc = self._proc
            self._proc = None
        if proc is not None:
            try:
                try:
                    if proc.stdin is not None:
                        proc.stdin.write(json.dumps({"kind": "quit"}) + "\n")
                        proc.stdin.flush()
                        proc.stdin.close()
                except Exception:
                    pass
                proc.wait(timeout=1.5)
            except Exception:
                try:
                    proc.terminate()
                    proc.wait(timeout=1.0)
                except Exception:
                    pass
        with self._lock:
            self._close_err_fh_locked()
            self._activity_state = "idle"
            self._controlled_app = ""
        ensure_cursor_visible()

    def set_state(self, state: str, detail: str = "", *, app: str = "") -> None:
        """Update visible Aero activity state across all 9 canonical states (plus aliases)."""
        key = (state or "idle").strip().lower().replace(" ", "_")
        default_lbl, col = _ACTIVITY_STATES.get(key, _ACTIVITY_STATES["idle"])
        canon = key if key in _ACTIVITY_STATES else "idle"
        with self._lock:
            self._activity_state = canon
            if app:
                self._controlled_app = str(app).strip()[:26]
            elif canon in {"idle", "completed", "failed"}:
                self._controlled_app = ""
            ctrl_app = self._controlled_app
        if detail:
            shown = detail.strip()
        elif ctrl_app and canon in {"acting", "waiting", "waiting_for_user", "confirmation_required", "blocked"}:
            shown = f"{default_lbl} · {ctrl_app}"
        else:
            shown = default_lbl
        self.show_status(shown, col, state=canon)

    def pointer_status(self) -> dict:
        """Return secret-free cursor visibility, coordinates, and activity indicator state."""
        ci = get_cursor_info()
        with self._lock:
            running = bool(self._proc is not None and self._proc.poll() is None)
            st = self._activity_state
            ctrl_app = self._controlled_app
            lbl = self._last_pointer_label
            pos = self._last_pointer_pos
        return {
            "cursor_visible": bool(ci.get("cursor_visible", True)),
            "x": int(ci.get("x", 0)),
            "y": int(ci.get("y", 0)),
            "overlay_running": running,
            "activity_state": st,
            "controlled_app": ctrl_app,
            "last_pointer_label": lbl,
            "last_pointer_pos": list(pos) if pos else None,
        }

    def show_status(self, text: str, color: str = "#38bdf8", *, state: str = "") -> None:
        trimmed = text[:72]
        with self._lock:
            self._last_status = (trimmed, color)
        self._send({"kind": "status", "text": trimmed, "color": color})
        if self.state_path is not None:
            try:
                from .desktop_state import publish_desktop_state

                publish_desktop_state(text, color, path=self.state_path, state=state)
            except Exception:
                pass

    def show_pointer(
        self,
        x: float,
        y: float,
        pulse: bool = False,
        label: str = "",
        *,
        persist: bool = False,
        state: str = "",
    ) -> None:
        ensure_cursor_visible()
        tag = str(label or "").strip()[:26]
        with self._lock:
            self._last_pointer_pos = (int(x), int(y))
            self._last_pointer_label = tag
        payload: dict = {"kind": "pointer", "x": int(x), "y": int(y), "pulse": bool(pulse), "label": tag}
        if persist:
            payload["persist"] = True
        if state:
            payload["state"] = (state or "").strip().lower().replace(" ", "_")
        self._send(payload)

    def hide_pointer(self) -> None:
        self._send({"kind": "hide_pointer"})

    def show_numbers(self, badges: list[dict], ttl_s: float = 20.0) -> None:
        compact = [
            {"num": int(b["num"]), "x": int(b["x"]), "y": int(b["y"])}
            for b in badges[:48]
            if isinstance(b, dict) and "num" in b and "x" in b and "y" in b
        ]
        self._send({"kind": "numbers", "badges": compact, "ttl_s": float(max(1.0, min(60.0, ttl_s)))})

    def hide_numbers(self) -> None:
        self._send({"kind": "hide_numbers"})


def render_number_badges(badges: list[dict]):
    """Render numbered pill badges cropped to their bounding box on a transparent RGBA canvas."""
    from PIL import Image, ImageDraw

    if not badges:
        return None, 0, 0
    pad = 22
    min_x = min(int(b["x"]) for b in badges) - pad
    min_y = min(int(b["y"]) for b in badges) - pad
    max_x = max(int(b["x"]) for b in badges) + pad
    max_y = max(int(b["y"]) for b in badges) + pad
    w = max(48, min(3840, max_x - min_x))
    h = max(48, min(2160, max_y - min_y))
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    font = _load_ui_font(13)
    for b in badges[:48]:
        num = str(b["num"])
        cx = int(b["x"]) - min_x
        cy = int(b["y"]) - min_y
        if cx < -20 or cy < -20 or cx > w + 20 or cy > h + 20:
            continue
        r = 12 if len(num) == 1 else 14
        draw.rounded_rectangle(
            (cx - r, cy - 11, cx + r, cy + 11),
            radius=10,
            fill=(15, 23, 42, 232),
            outline=(56, 189, 248, 255),
            width=2,
        )
        draw.text((cx, cy), num, fill=(248, 250, 252, 255), font=font, anchor="mm")
    return img, min_x, min_y


def _serve_stdin() -> int:
    """Entrypoint for Win32 layered overlay process (ULW_ALPHA + WDA_EXCLUDEFROMCAPTURE)."""
    from PIL import Image

    u32 = ctypes.windll.user32
    gdi32 = ctypes.windll.gdi32
    k32 = ctypes.windll.kernel32
    try:
        # Per-monitor v2 DPI awareness keeps multi-monitor mixed-DPI pointer coordinates accurate.
        if not u32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
            u32.SetProcessDPIAware()
    except Exception:
        try:
            u32.SetProcessDPIAware()
        except Exception:
            pass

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

    class _BMIH(ctypes.Structure):
        _fields_ = [
            ("biSize", wintypes.DWORD),
            ("biWidth", ctypes.c_long),
            ("biHeight", ctypes.c_long),
            ("biPlanes", wintypes.WORD),
            ("biBitCount", wintypes.WORD),
            ("biCompression", wintypes.DWORD),
            ("biSizeImage", wintypes.DWORD),
            ("biXPelsPerMeter", ctypes.c_long),
            ("biYPelsPerMeter", ctypes.c_long),
            ("biClrUsed", wintypes.DWORD),
            ("biClrImportant", wintypes.DWORD),
        ]

    class _BLENDFUNCTION(ctypes.Structure):
        _fields_ = [
            ("BlendOp", ctypes.c_ubyte),
            ("BlendFlags", ctypes.c_ubyte),
            ("SourceConstantAlpha", ctypes.c_ubyte),
            ("AlphaFormat", ctypes.c_ubyte),
        ]

    dpi_dirty = [False]

    @WNDPROC
    def _wndproc(hwnd, msg, wp, lp):
        if msg == _WM_NCHITTEST:
            return _HTTRANSPARENT
        if msg in (_WM_DPICHANGED, _WM_DISPLAYCHANGE):
            dpi_dirty[0] = True
            return 0
        return u32.DefWindowProcW(hwnd, msg, wp, lp)

    hinst = k32.GetModuleHandleW(None)
    cls_name = "AeroLayeredHUD"
    wc = _WNDCLASSEXW()
    wc.cbSize = ctypes.sizeof(_WNDCLASSEXW)
    wc.lpfnWndProc = _wndproc
    wc.hInstance = hinst
    wc.lpszClassName = cls_name
    u32.RegisterClassExW(ctypes.byref(wc))

    exstyle = _WS_EX_LAYERED | _WS_EX_TRANSPARENT | _WS_EX_TOOLWINDOW | _WS_EX_TOPMOST | _WS_EX_NOACTIVATE
    sw = max(640, int(u32.GetSystemMetrics(0)))
    sh = max(480, int(u32.GetSystemMetrics(1)))
    pill_w, pill_h = 380, 52
    pill_x, pill_y = max(12, sw - pill_w - 16), 14
    ptr_w, ptr_h, ptr_cx, ptr_cy = 310, 84, 42, 42

    u32.CreateWindowExW.restype = wintypes.HWND
    hwnd_pill = u32.CreateWindowExW(exstyle, cls_name, "AeroOverlay", _WS_POPUP, pill_x, pill_y, pill_w, pill_h, None, None, hinst, None)
    hwnd_ptr = u32.CreateWindowExW(exstyle, cls_name, "AeroPointer", _WS_POPUP, 0, 0, ptr_w, ptr_h, None, None, hinst, None)
    hwnd_nums = u32.CreateWindowExW(exstyle, cls_name, "AeroNumbers", _WS_POPUP, 0, 0, 64, 64, None, None, hinst, None)

    dpi_scale = _get_hwnd_dpi_scale(hwnd_pill)
    pill_w = int(round(380 * dpi_scale))
    pill_h = int(round(52 * dpi_scale))
    pill_x = max(12, sw - pill_w - int(round(16 * dpi_scale)))
    pill_y = int(round(14 * dpi_scale))
    last_pill = ["Aero Ready", "#38bdf8"]

    if os.environ.get("AERO_HUD_VISIBLE_IN_CAPTURE") != "1":
        for h in (hwnd_pill, hwnd_ptr, hwnd_nums):
            if not h:
                continue
            try:
                ok_wda, flag_wda, err_wda = _apply_display_affinity(int(h))
                if not ok_wda:
                    print(f"[overlay] SetWindowDisplayAffinity failed hwnd={h} err={err_wda}", file=sys.stderr, flush=True)
                elif flag_wda != _WDA_EXCLUDEFROMCAPTURE:
                    print(f"[overlay] SetWindowDisplayAffinity fallback flag={flag_wda} hwnd={h} orig_err={err_wda}", file=sys.stderr, flush=True)
            except Exception as exc:
                print(f"[overlay] SetWindowDisplayAffinity error: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)

    def _blit(hwnd: int, x: int, y: int, img) -> bool:
        w, h = img.size
        pm = img.convert("RGBa")
        r, g, b, a = pm.split()
        raw = Image.merge("RGBA", (b, g, r, a)).tobytes()

        bmi = _BMIH(ctypes.sizeof(_BMIH), w, -h, 1, 32, 0, 0, 0, 0, 0, 0)
        bits = ctypes.c_void_p()
        sdc = None
        mdc = None
        hbmp = None
        old = None
        try:
            sdc = u32.GetDC(None)
            if not sdc:
                return False
            mdc = gdi32.CreateCompatibleDC(sdc)
            if not mdc:
                return False
            hbmp = gdi32.CreateDIBSection(sdc, ctypes.byref(bmi), 0, ctypes.byref(bits), None, 0)
            if not hbmp or not bits.value:
                return False
            old = gdi32.SelectObject(mdc, hbmp)
            ctypes.memmove(bits.value, raw, len(raw))
            pt_dst = wintypes.POINT(int(x), int(y))
            sz = wintypes.SIZE(w, h)
            pt_src = wintypes.POINT(0, 0)
            bf = _BLENDFUNCTION(_AC_SRC_OVER, 0, 255, _AC_SRC_ALPHA)
            u32.UpdateLayeredWindow(hwnd, sdc, ctypes.byref(pt_dst), ctypes.byref(sz), mdc, ctypes.byref(pt_src), 0, ctypes.byref(bf), _ULW_ALPHA)
            u32.SetWindowPos(hwnd, _HWND_TOPMOST, 0, 0, 0, 0, _SWP_NOMOVE | _SWP_NOSIZE | _SWP_NOACTIVATE)
            return True
        except Exception as exc:
            try:
                print(f"[overlay] _blit failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            except Exception:
                pass
            return False
        finally:
            try:
                if mdc and old:
                    gdi32.SelectObject(mdc, old)
                if hbmp:
                    gdi32.DeleteObject(hbmp)
                if mdc:
                    gdi32.DeleteDC(mdc)
                if sdc:
                    u32.ReleaseDC(None, sdc)
            except Exception:
                pass

    _blit(hwnd_pill, pill_x, pill_y, render_status_pill(last_pill[0], last_pill[1], pill_w, pill_h, scale=dpi_scale))
    u32.ShowWindow(hwnd_pill, _SW_SHOWNA)

    cmd_q: queue.Queue[dict] = queue.Queue()

    def _reader() -> None:
        try:
            for line in sys.stdin:
                line = line.strip()
                if not line:
                    continue
                try:
                    cmd_q.put(json.loads(line))
                except Exception:
                    continue
        finally:
            cmd_q.put({"kind": "quit"})

    threading.Thread(target=_reader, name="overlay-stdin", daemon=True).start()

    msg = wintypes.MSG()
    ptr_visible = False
    ptr_until = 0.0
    nums_visible = False
    nums_until = 0.0
    ptr_state = {"wx": 0, "wy": 0, "cx": ptr_cx, "flip": False, "pulse": False, "label": "", "state": "", "angle": 0.0, "ripple": 0.0}

    try:
        while True:
            while u32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 1):
                u32.TranslateMessage(ctypes.byref(msg))
                u32.DispatchMessageW(ctypes.byref(msg))

            if dpi_dirty[0]:
                dpi_dirty[0] = False
                dpi_scale = _get_hwnd_dpi_scale(hwnd_pill)
                sw = max(640, int(u32.GetSystemMetrics(0)))
                pill_w = int(round(380 * dpi_scale))
                pill_h = int(round(52 * dpi_scale))
                pill_x = max(12, sw - pill_w - int(round(16 * dpi_scale)))
                pill_y = int(round(14 * dpi_scale))
                _blit(hwnd_pill, pill_x, pill_y, render_status_pill(last_pill[0], last_pill[1], pill_w, pill_h, scale=dpi_scale))
                u32.ShowWindow(hwnd_pill, _SW_SHOWNA)

            dirty_ptr = False
            while not cmd_q.empty():
                item = cmd_q.get_nowait()
                kind = item.get("kind")
                if kind == "quit":
                    return 0
                if kind == "status":
                    txt = str(item.get("text", ""))
                    col = str(item.get("color", "#38bdf8"))
                    last_pill[0], last_pill[1] = txt, col
                    _blit(hwnd_pill, pill_x, pill_y, render_status_pill(txt, col, pill_w, pill_h, scale=dpi_scale))
                    u32.ShowWindow(hwnd_pill, _SW_SHOWNA)
                elif kind == "pointer":
                    px = int(item.get("x", 0))
                    py = int(item.get("y", 0))
                    pulse = bool(item.get("pulse", False))
                    persist = bool(item.get("persist", False))
                    tag = str(item.get("label") or "").strip()[:26]
                    st_name = str(item.get("state") or "").strip()
                    vbounds = get_virtual_screen_bounds()
                    wx, wy, cx_use, flip = clamp_pointer_origin(
                        px,
                        py,
                        ptr_w=ptr_w,
                        ptr_h=ptr_h,
                        ptr_cx=ptr_cx,
                        ptr_cy=ptr_cy,
                        bounds=vbounds,
                    )
                    ptr_state["wx"] = wx
                    ptr_state["wy"] = wy
                    ptr_state["cx"] = cx_use
                    ptr_state["flip"] = flip
                    ptr_state["pulse"] = pulse
                    ptr_state["label"] = tag
                    ptr_state["state"] = st_name
                    ptr_state["ripple"] = 0.0
                    ptr_until = (time.monotonic() + 86400.0) if persist else (time.monotonic() + (2.4 if (pulse or tag) else 1.8))
                    dirty_ptr = True
                elif kind == "hide_pointer":
                    if ptr_visible:
                        u32.ShowWindow(hwnd_ptr, _SW_HIDE)
                        ptr_visible = False
                    ptr_until = 0.0
                elif kind == "numbers":
                    badges = item.get("badges") or []
                    ttl_s = float(item.get("ttl_s") or 20.0)
                    surf_n, nx, ny = render_number_badges(badges)
                    if surf_n is not None:
                        _blit(hwnd_nums, nx, ny, surf_n)
                        u32.ShowWindow(hwnd_nums, _SW_SHOWNA)
                        nums_visible = True
                        nums_until = time.monotonic() + max(1.0, min(60.0, ttl_s))
                    else:
                        u32.ShowWindow(hwnd_nums, _SW_HIDE)
                        nums_visible = False
                        nums_until = 0.0
                elif kind == "hide_numbers":
                    if nums_visible:
                        u32.ShowWindow(hwnd_nums, _SW_HIDE)
                        nums_visible = False
                    nums_until = 0.0

            if nums_until and time.monotonic() > nums_until:
                if nums_visible:
                    u32.ShowWindow(hwnd_nums, _SW_HIDE)
                    nums_visible = False
                nums_until = 0.0

            if ptr_until and time.monotonic() > ptr_until:
                if ptr_visible:
                    u32.ShowWindow(hwnd_ptr, _SW_HIDE)
                    ptr_visible = False
                ptr_until = 0.0
            elif ptr_until > time.monotonic():
                ptr_state["angle"] = (ptr_state["angle"] + 12.0) % 360.0
                if ptr_state["pulse"]:
                    ptr_state["ripple"] = (ptr_state["ripple"] + 0.09) % 1.0
                if dirty_ptr or ptr_state["pulse"] or ptr_visible:
                    try:
                        surf = render_prism_pointer(
                            pulse=ptr_state["pulse"],
                            label=ptr_state["label"],
                            angle_deg=ptr_state["angle"],
                            ripple_phase=ptr_state["ripple"],
                            width=ptr_w,
                            height=ptr_h,
                            center=(ptr_state["cx"], ptr_cy),
                            flip_left=ptr_state["flip"],
                            state=ptr_state["state"],
                        )
                        if _blit(hwnd_ptr, ptr_state["wx"], ptr_state["wy"], surf) and not ptr_visible:
                            u32.ShowWindow(hwnd_ptr, _SW_SHOWNA)
                            ptr_visible = True
                    except Exception as exc:
                        try:
                            print(f"[overlay] pointer frame failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                        except Exception:
                            pass

            time.sleep(0.033)
    finally:
        for h in (hwnd_ptr, hwnd_pill, hwnd_nums):
            try:
                u32.DestroyWindow(h)
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(_serve_stdin())
