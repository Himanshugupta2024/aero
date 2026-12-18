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
_WDA_EXCLUDEFROMCAPTURE = 0x00000011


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
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\arial.ttf",
    ):
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def render_status_pill(text: str, color: str = "#38bdf8", width: int = 380, height: int = 46):
    """Render frosted dark-glass status pill with crisp RGBA corners and zero black backing."""
    from PIL import Image, ImageDraw, ImageFilter

    im = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    pad = 4
    box = (pad, pad, width - pad - 1, height - pad - 1)

    shadow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    sd.rounded_rectangle((pad, pad + 2, width - pad - 1, height - pad + 1), radius=16, fill=(0, 0, 0, 125))
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=3))
    im = Image.alpha_composite(im, shadow)

    d = ImageDraw.Draw(im)
    rgb = _hex_rgba(color)[:3]
    d.rounded_rectangle(box, radius=16, fill=(11, 17, 32, 232), outline=(*rgb, 210), width=2)

    dot_r = 5
    dcx, dcy = pad + 18, height // 2
    d.ellipse((dcx - dot_r - 3, dcy - dot_r - 3, dcx + dot_r + 3, dcy + dot_r + 3), fill=(*rgb, 70))
    d.ellipse((dcx - dot_r, dcy - dot_r, dcx + dot_r, dcy + dot_r), fill=(*rgb, 255))

    font = _load_ui_font(15)
    shown = (text or "Aero Companion Ready").strip()[:42]
    d.text((dcx + 14, dcy), shown, fill=(248, 250, 252, 255), font=font, anchor="lm")
    return im


@functools.lru_cache(maxsize=4)
def _cloud_badge_sprite(size: int = 84, pulse: bool = False):
    """Build 3x-supersampled frosted cloud blossom sprite with midnight-sapphire gem core."""
    from PIL import Image, ImageChops, ImageDraw, ImageFilter

    sc = 3
    w = size * sc
    cx = cy = w // 2

    # 1. Soft 7-lobe pillowy cloud alpha silhouette
    mask = Image.new("L", (w, w), 0)
    md = ImageDraw.Draw(mask)
    core_r = 16.5 * sc
    md.ellipse((cx - core_r, cy - core_r, cx + core_r, cy + core_r), fill=255)
    r_orbit = 13.5 * sc
    for idx, lr in enumerate((12.8, 11.4, 13.2, 11.8, 12.6, 13.0, 11.6)):
        ang = math.radians(idx * (360.0 / 7.0) - 90.0)
        lx = cx + math.cos(ang) * r_orbit
        ly = cy + math.sin(ang) * r_orbit
        rad = lr * sc
        md.ellipse((lx - rad, ly - rad, lx + rad, ly + rad), fill=255)

    sh_col = Image.new("RGBA", (w, w), (10, 28, 66, 255))
    sh_alpha = ImageChops.offset(mask, 0, int(1.8 * sc)).point(lambda p: int(p * 0.28)).filter(ImageFilter.GaussianBlur(radius=3.8 * sc))
    sh_col.putalpha(sh_alpha)

    # 2. Inner iridescent sky-cloud body clipped cleanly inside cloud silhouette
    cloud = Image.new("RGBA", (w, w), (255, 255, 255, 255))
    aura = Image.new("RGBA", (w, w), (0, 0, 0, 0))
    ad = ImageDraw.Draw(aura)
    if pulse:
        c_top = (251, 146, 60, 240)
        c_bot = (236, 72, 153, 220)
        c_mid = (56, 189, 248, 185)
    else:
        c_top = (14, 215, 250, 245)
        c_bot = (47, 112, 245, 230)
        c_mid = (99, 102, 241, 150)

    ad.ellipse((cx - 18 * sc, cy - 22 * sc, cx + 22 * sc, cy + 14 * sc), fill=c_top)
    ad.ellipse((cx - 22 * sc, cy - 10 * sc, cx + 16 * sc, cy + 23 * sc), fill=c_bot)
    ad.ellipse((cx - 14 * sc, cy - 14 * sc, cx + 14 * sc, cy + 14 * sc), fill=c_mid)
    aura = aura.filter(ImageFilter.GaussianBlur(radius=6.0 * sc))
    cloud = Image.alpha_composite(cloud, aura)

    # Pillowy pearlescent white rim highlight
    inner = mask.filter(ImageFilter.MinFilter(size=int(5 * sc) | 1))
    rim_mask = ImageChops.subtract(mask, inner).filter(ImageFilter.GaussianBlur(radius=1.8 * sc))
    white_rim = Image.new("RGBA", (w, w), (255, 255, 255, 255))
    white_rim.putalpha(rim_mask.point(lambda p: min(255, int(p * 1.15))))
    cloud = Image.alpha_composite(cloud, white_rim)

    edge_outer = mask.filter(ImageFilter.MaxFilter(size=3))
    border_mask = ImageChops.subtract(edge_outer, mask)
    cloud.putalpha(mask)

    composed = Image.alpha_composite(sh_col, cloud)
    border_layer = Image.new("RGBA", (w, w), (178, 208, 235, 230))
    border_layer.putalpha(border_mask)
    composed = Image.alpha_composite(composed, border_layer)

    # 3. Original deep midnight-sapphire 4-lobe neural-cushion gem (zero copied arrows)
    gem_mask = Image.new("L", (w, w), 0)
    gd = ImageDraw.Draw(gem_mask)
    pts = []
    for k in range(120):
        t = 2.0 * math.pi * k / 120.0
        rad = (8.8 + 1.85 * math.cos(4.0 * t)) * sc
        rot = t + math.radians(15.0)
        pts.append((cx + math.cos(rot) * rad, cy + math.sin(rot) * rad))
    gd.polygon(pts, fill=255)
    gem = Image.new("RGBA", (w, w), (7, 25, 58, 255))
    sheen = Image.new("RGBA", (w, w), (0, 0, 0, 0))
    sd = ImageDraw.Draw(sheen)
    sd.ellipse(
        (cx - 10 * sc, cy - 12 * sc, cx + 10 * sc, cy + 4 * sc),
        fill=(185, 68, 120, 215) if pulse else (24, 130, 185, 215),
    )
    sheen = sheen.filter(ImageFilter.GaussianBlur(radius=3.0 * sc))
    gem = Image.alpha_composite(gem, sheen)
    cd = ImageDraw.Draw(gem)
    cd.ellipse((cx - 2.3 * sc, cy - 2.3 * sc, cx + 2.3 * sc, cy + 2.3 * sc), fill=(230, 249, 255, 245))
    gem.putalpha(gem_mask)
    composed = Image.alpha_composite(composed, gem)
    return composed.resize((size, size), Image.Resampling.LANCZOS)


def render_prism_pointer(
    *,
    pulse: bool = False,
    label: str = "",
    angle_deg: float = 0.0,
    ripple_phase: float = 0.0,
    width: int = 290,
    height: int = 84,
    center: tuple[int, int] = (42, 42),
    flip_left: bool = False,
):
    """Render luminous frosted cloud blossom AI pointer with soft click ripple and glass pill."""
    from PIL import Image, ImageDraw

    cx, cy = center
    im = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    primary = (249, 115, 22) if pulse else (56, 189, 248)
    secondary = (236, 72, 153) if pulse else (59, 130, 246)
    d = ImageDraw.Draw(im)

    if pulse:
        rr = 26.0 + 13.0 * ripple_phase
        ra = max(30, int(215 * (1.0 - ripple_phase)))
        d.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), outline=(*primary, ra), width=2)
    else:
        # Subtle breathing shimmer ring around the frosted cloud edge
        br = 29.0 + 1.5 * math.sin(math.radians(angle_deg))
        d.ellipse((cx - br, cy - br, cx + br, cy + br), outline=(125, 211, 252, 85), width=2)

    sprite = _cloud_badge_sprite(84, pulse=pulse)
    im.alpha_composite(sprite, (cx - 42, cy - 42))

    # Attached frosted glass action tag pill beside the cloud
    tag = (label or "").strip()[:26]
    if tag:
        font = _load_ui_font(14)
        tb = d.textbbox((0, 0), tag, font=font)
        tw = max(40, (tb[2] - tb[0]))
        y0, y1 = cy - 15, cy + 15
        if flip_left:
            x1 = cx - 34
            x0 = max(6, x1 - tw - 34)
        else:
            x0 = cx + 34
            x1 = min(width - 6, x0 + tw + 34)
        d.rounded_rectangle((x0 + 1, y0 + 2, x1 + 1, y1 + 2), radius=12, fill=(0, 0, 0, 110))
        d.rounded_rectangle((x0, y0, x1, y1), radius=12, fill=(11, 17, 32, 232), outline=(*primary, 225), width=2)
        d.ellipse((x0 + 10, cy - 4, x0 + 18, cy + 4), fill=(*secondary, 255))
        d.text((x0 + 24, cy), tag, fill=(248, 250, 252, 255), font=font, anchor="lm")

    return im


class OverlayUI:
    """Controller for isolated Win32 layered overlay subprocess."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()

    def start(self) -> "OverlayUI":
        if not self.enabled or self._proc is not None:
            return self
        try:
            env = os.environ.copy()
            creation = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            self._proc = subprocess.Popen(
                [sys.executable, "-m", "local_agent.overlay"],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
                env=env,
                creationflags=creation,
            )
        except Exception:
            self.enabled = False
            self._proc = None
        return self

    def _send(self, payload: dict) -> None:
        with self._lock:
            if not self.enabled or self._proc is None or self._proc.stdin is None:
                return
            if self._proc.poll() is not None:
                return
            try:
                self._proc.stdin.write(json.dumps(payload) + "\n")
                self._proc.stdin.flush()
            except Exception:
                pass

    def stop(self) -> None:
        with self._lock:
            proc = self._proc
            self._proc = None
        if proc is None:
            return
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

    def show_status(self, text: str, color: str = "#38bdf8") -> None:
        self._send({"kind": "status", "text": text[:72], "color": color})

    def show_pointer(self, x: float, y: float, pulse: bool = False, label: str = "") -> None:
        self._send({"kind": "pointer", "x": int(x), "y": int(y), "pulse": bool(pulse), "label": str(label)[:28]})


def _serve_stdin() -> int:
    """Entrypoint for Win32 layered overlay process (ULW_ALPHA + WDA_EXCLUDEFROMCAPTURE)."""
    from PIL import Image

    u32 = ctypes.windll.user32
    gdi32 = ctypes.windll.gdi32
    k32 = ctypes.windll.kernel32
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

    @WNDPROC
    def _wndproc(hwnd, msg, wp, lp):
        if msg == _WM_NCHITTEST:
            return _HTTRANSPARENT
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
    pill_w, pill_h = 380, 46
    pill_x, pill_y = max(12, sw - pill_w - 22), 18
    ptr_w, ptr_h, ptr_cx, ptr_cy = 290, 84, 42, 42

    hwnd_pill = u32.CreateWindowExW(exstyle, cls_name, "AeroOverlay", _WS_POPUP, pill_x, pill_y, pill_w, pill_h, None, None, hinst, None)
    hwnd_ptr = u32.CreateWindowExW(exstyle, cls_name, "AeroPointer", _WS_POPUP, 0, 0, ptr_w, ptr_h, None, None, hinst, None)

    if os.environ.get("AERO_HUD_VISIBLE_IN_CAPTURE") != "1" and os.environ.get("FREEFALL_HUD_VISIBLE_IN_CAPTURE") != "1":
        for h in (hwnd_pill, hwnd_ptr):
            try:
                u32.SetWindowDisplayAffinity(h, _WDA_EXCLUDEFROMCAPTURE)
            except Exception:
                pass

    def _blit(hwnd: int, x: int, y: int, img) -> None:
        w, h = img.size
        pm = img.convert("RGBa")
        r, g, b, a = pm.split()
        raw = Image.merge("RGBA", (b, g, r, a)).tobytes()

        bmi = _BMIH(ctypes.sizeof(_BMIH), w, -h, 1, 32, 0, 0, 0, 0, 0, 0)
        bits = ctypes.c_void_p()
        sdc = u32.GetDC(None)
        mdc = gdi32.CreateCompatibleDC(sdc)
        hbmp = gdi32.CreateDIBSection(sdc, ctypes.byref(bmi), 0, ctypes.byref(bits), None, 0)
        old = gdi32.SelectObject(mdc, hbmp)
        ctypes.memmove(bits.value, raw, len(raw))
        pt_dst = wintypes.POINT(int(x), int(y))
        sz = wintypes.SIZE(w, h)
        pt_src = wintypes.POINT(0, 0)
        bf = _BLENDFUNCTION(_AC_SRC_OVER, 0, 255, _AC_SRC_ALPHA)
        u32.UpdateLayeredWindow(hwnd, sdc, ctypes.byref(pt_dst), ctypes.byref(sz), mdc, ctypes.byref(pt_src), 0, ctypes.byref(bf), _ULW_ALPHA)
        gdi32.SelectObject(mdc, old)
        gdi32.DeleteObject(hbmp)
        gdi32.DeleteDC(mdc)
        u32.ReleaseDC(None, sdc)
        u32.SetWindowPos(hwnd, _HWND_TOPMOST, 0, 0, 0, 0, _SWP_NOMOVE | _SWP_NOSIZE | _SWP_NOACTIVATE)

    _blit(hwnd_pill, pill_x, pill_y, render_status_pill("Aero Companion Ready", "#38bdf8", pill_w, pill_h))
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
    ptr_state = {"wx": 0, "wy": 0, "cx": ptr_cx, "flip": False, "pulse": False, "label": "", "angle": 0.0, "ripple": 0.0}

    try:
        while True:
            while u32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 1):
                u32.TranslateMessage(ctypes.byref(msg))
                u32.DispatchMessageW(ctypes.byref(msg))

            dirty_ptr = False
            while not cmd_q.empty():
                item = cmd_q.get_nowait()
                kind = item.get("kind")
                if kind == "quit":
                    return 0
                if kind == "status":
                    txt = str(item.get("text", ""))
                    col = str(item.get("color", "#38bdf8"))
                    _blit(hwnd_pill, pill_x, pill_y, render_status_pill(txt, col, pill_w, pill_h))
                    u32.ShowWindow(hwnd_pill, _SW_SHOWNA)
                elif kind == "pointer":
                    px = int(item.get("x", 0))
                    py = int(item.get("y", 0))
                    pulse = bool(item.get("pulse", False))
                    tag = str(item.get("label") or "").strip()
                    flip = px > (sw - ptr_w + ptr_cx)
                    cx_use = (ptr_w - ptr_cx) if flip else ptr_cx
                    ptr_state["wx"] = max(0, min(max(0, sw - ptr_w), px - cx_use))
                    ptr_state["wy"] = max(0, min(max(0, sh - ptr_h), py - ptr_cy))
                    ptr_state["cx"] = cx_use
                    ptr_state["flip"] = flip
                    ptr_state["pulse"] = pulse
                    ptr_state["label"] = tag
                    ptr_state["ripple"] = 0.0
                    ptr_until = time.monotonic() + (2.4 if (pulse or tag) else 1.8)
                    dirty_ptr = True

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
                    surf = render_prism_pointer(
                        pulse=ptr_state["pulse"],
                        label=ptr_state["label"],
                        angle_deg=ptr_state["angle"],
                        ripple_phase=ptr_state["ripple"],
                        width=ptr_w,
                        height=ptr_h,
                        center=(ptr_state["cx"], ptr_cy),
                        flip_left=ptr_state["flip"],
                    )
                    _blit(hwnd_ptr, ptr_state["wx"], ptr_state["wy"], surf)
                    if not ptr_visible:
                        u32.ShowWindow(hwnd_ptr, _SW_SHOWNA)
                        ptr_visible = True

            time.sleep(0.033)
    finally:
        for h in (hwnd_ptr, hwnd_pill):
            try:
                u32.DestroyWindow(h)
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(_serve_stdin())
