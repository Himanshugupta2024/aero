"""Continuous local-only screen capture layer for Aero 3.0 Phase 8 (zero disk persistence).

Supports a pluggable CaptureBackend protocol:
- MssCaptureBackend: Milestone 1 zero-install local capture backend (window/monitor).
- WgcBridgeBackend: Milestone 2 stub/IPC adapter for the .NET 8 Windows.Graphics.Capture bridge.
"""

from __future__ import annotations

import atexit
from collections import deque
from dataclasses import dataclass, field
from io import BytesIO
import os
import threading
import time
from typing import Any, Callable, Protocol

from .visual_target import is_sensitive_window, mask_password_rects
from .window_reuse import get_process_exe_path, list_visible_windows


@dataclass(slots=True, frozen=True)
class CaptureTarget:
    kind: str = "window"  # "window" | "monitor"
    hwnd: int = 0
    monitor_index: int = 1
    expected_proc: str = ""
    expected_title_substr: str = ""
    private_mode: bool = False


@dataclass(slots=True)
class CapturedFrame:
    seq: int
    ts_mono: float
    ts_wall: float
    width: int
    height: int
    hwnd: int
    proc: str
    title: str
    image: Any = None  # PIL.Image (RGB) held strictly in memory; cleared on release()
    size_bytes: int = 0
    arrival_latency_ms: float = 0.0
    origin_x: int = 0
    origin_y: int = 0
    mask_scale: float = 1.0
    private_mode: bool = False
    masked_count: int = 0
    blacked_out: bool = False
    privacy_reason: str = ""

    def release(self) -> None:
        img = self.image
        self.image = None
        if img is not None and hasattr(img, "close"):
            try:
                img.close()
            except Exception:
                pass


def black_image_like(img: Any) -> Any:
    """Return a solid #000000 image matching img's mode and size (never mutates img)."""
    from PIL import Image

    mode = getattr(img, "mode", "RGB")
    size = getattr(img, "size", (1, 1))
    if mode == "RGBA":
        return Image.new("RGBA", size, (0, 0, 0, 255))
    if mode in {"1", "L", "I", "F", "P"}:
        return Image.new(mode, size, 0)
    return Image.new("RGB", size, (0, 0, 0))


def _fetch_password_rects(
    hwnd: int,
    *,
    fetch_fn: Callable[[int], list[dict[str, int]] | None] | None = None,
) -> list[dict[str, int]] | None:
    """Fetch UIA IsPassword rects lazily (returns None on failure/missing)."""
    try:
        if fetch_fn is not None:
            res = fetch_fn(int(hwnd or 0))
        else:
            from . import screen_find

            res, ok, _err = screen_find.uia_password_rects_checked(hwnd=int(hwnd or 0))
            if not ok:
                return None
    except Exception:
        return None
    if res is None or not isinstance(res, list):
        return None
    return res


class _PasswordRectCache:
    """Thread-safe per-HWND cache for UIA password rects with refresh and staleness bounds."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._hwnd: int | None = None
        self._ts_mono: float | None = None
        self._rects: list[dict[str, int]] | None = None

    def invalidate(self) -> None:
        with self._lock:
            self._hwnd = None
            self._ts_mono = None
            self._rects = None

    def get_rects(
        self,
        *,
        hwnd: int,
        now_mono: float,
        fetch_fn: Callable[[int], list[dict[str, int]] | None] | None = None,
        refresh_s: float = 0.5,
        max_age_s: float = 2.0,
    ) -> list[dict[str, int]] | None:
        target_hwnd = int(hwnd or 0)
        with self._lock:
            same_hwnd = self._hwnd == target_hwnd
            cached_ts = self._ts_mono if same_hwnd else None
            cached_rects = self._rects if same_hwnd else None
            if cached_ts is not None and cached_rects is not None:
                age = now_mono - cached_ts
                if 0.0 <= age < max(0.0, float(refresh_s)):
                    return cached_rects

        fetched = _fetch_password_rects(target_hwnd, fetch_fn=fetch_fn)
        with self._lock:
            if fetched is not None:
                self._hwnd = target_hwnd
                self._ts_mono = now_mono
                self._rects = fetched
                return fetched
            if self._hwnd == target_hwnd and self._ts_mono is not None and self._rects is not None:
                age = now_mono - self._ts_mono
                if 0.0 <= age <= max(0.0, float(max_age_s)):
                    return self._rects
            self._hwnd = target_hwnd
            self._ts_mono = None
            self._rects = None
            return None


def _check_frame_guard(guard: Any, img: Any) -> bool:
    """Validate img against an unmodified aero_core.privacy.FrameGuard (fail closed)."""
    if guard is None:
        return True
    try:
        if hasattr(guard, "held_too_long") and guard.held_too_long():
            return False
        buf = BytesIO()
        enc_img = img.convert("RGB") if getattr(img, "mode", "RGB") not in {"RGB", "L"} else img
        try:
            enc_img.save(buf, format="JPEG", quality=85)
        finally:
            if enc_img is not img and hasattr(enc_img, "close"):
                enc_img.close()
        return bool(guard(buf.getvalue()))
    except Exception:
        return False


def apply_privacy_mask(
    img: Any,
    *,
    hwnd: int = 0,
    origin: tuple[int, int] = (0, 0),
    scale: float = 1.0,
    pad: int = 4,
    private_mode: bool = False,
    mask_passwords: bool = False,
    password_rects_fn: Callable[[int], list[dict[str, int]] | None] | None = None,
    frame_guard: Any = None,
    rect_cache: _PasswordRectCache | None = None,
    rect_refresh_s: float = 0.5,
    rect_max_age_s: float = 2.0,
    now_mono: float | None = None,
) -> tuple[Any, bool, int, str]:
    """Apply password-rect masking and optional FrameGuard (fail closed -> all-black frame).

    Returns (out_image, blacked_out, masked_count, reason). Never mutates caller image.
    """
    now = time.monotonic() if now_mono is None else float(now_mono)
    out_img = img
    masked_count = 0
    should_mask = bool(private_mode or mask_passwords or password_rects_fn is not None)
    if should_mask:
        if rect_cache is not None:
            rects = rect_cache.get_rects(
                hwnd=hwnd,
                now_mono=now,
                fetch_fn=password_rects_fn,
                refresh_s=rect_refresh_s,
                max_age_s=rect_max_age_s,
            )
        else:
            rects = _fetch_password_rects(hwnd, fetch_fn=password_rects_fn)
        if rects is None:
            if private_mode:
                return black_image_like(img), True, 0, "password_rects_missing_or_stale"
        else:
            try:
                out_img = mask_password_rects(img, rects, origin=origin, scale=scale, pad=pad)
                masked_count = len(rects)
            except Exception:
                if private_mode:
                    return black_image_like(img), True, 0, "password_mask_failed"
                out_img = img

    if frame_guard is not None and not _check_frame_guard(frame_guard, out_img):
        if out_img is not img and hasattr(out_img, "close"):
            try:
                out_img.close()
            except Exception:
                pass
        return black_image_like(img), True, masked_count, "frame_guard_blocked"

    return out_img, False, masked_count, ""


class LatestFrameBuffer:
    """Thread-safe bounded ring (default max_frames=2) dropping evicted frames immediately."""

    def __init__(self, max_frames: int = 2) -> None:
        self._max_frames = max(1, min(4, int(max_frames)))
        self._lock = threading.Lock()
        self._buf: deque[CapturedFrame] = deque()
        self.captured_count = 0
        self.dropped_count = 0
        self.overwrite_count = 0
        self.suppressed_count = 0
        self.stale_dropped_count = 0
        self.out_of_order_count = 0
        self.last_seq = 0
        self._latencies_ms: deque[float] = deque(maxlen=120)

    def set_max_frames(self, max_frames: int) -> None:
        cap = max(1, min(4, int(max_frames)))
        with self._lock:
            self._max_frames = cap
            while len(self._buf) > cap:
                evicted = self._buf.popleft()
                evicted.release()
                self.overwrite_count += 1
                self.dropped_count += 1

    def push(self, frame: CapturedFrame) -> bool:
        with self._lock:
            # Reject strictly out-of-order frames immediately without leaking image memory.
            if frame.seq > 0 and self.last_seq > 0 and frame.seq < self.last_seq:
                self.out_of_order_count += 1
                frame.release()
                return False
            self.captured_count += 1
            if frame.seq > 0:
                self.last_seq = frame.seq
            if frame.arrival_latency_ms > 0:
                self._latencies_ms.append(float(frame.arrival_latency_ms))
            while len(self._buf) >= self._max_frames:
                evicted = self._buf.popleft()
                evicted.release()
                self.overwrite_count += 1
                self.dropped_count += 1
            self._buf.append(frame)
            return True

    def pop_latest(self, *, max_age_ms: float = 750.0, now_mono: float | None = None) -> CapturedFrame | None:
        now = time.monotonic() if now_mono is None else now_mono
        with self._lock:
            if not self._buf:
                return None
            # Keep newest frame; release older superseded frames.
            while len(self._buf) > 1:
                old = self._buf.popleft()
                old.release()
                self.suppressed_count += 1
                self.dropped_count += 1
            cand = self._buf.popleft()
            age_ms = (now - cand.ts_mono) * 1000.0
            if max_age_ms > 0 and age_ms > max_age_ms:
                cand.release()
                self.stale_dropped_count += 1
                return None
            return cand

    def clear(self) -> None:
        with self._lock:
            while self._buf:
                self._buf.popleft().release()

    def reset_stats(self) -> None:
        """Reset cumulative frame counters & latency ring for a fresh capture session."""
        with self._lock:
            self.captured_count = 0
            self.dropped_count = 0
            self.overwrite_count = 0
            self.suppressed_count = 0
            self.stale_dropped_count = 0
            self.out_of_order_count = 0
            self.last_seq = 0
            self._latencies_ms.clear()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            lats = sorted(self._latencies_ms)
            p50 = round(lats[len(lats) // 2], 2) if lats else 0.0
            p95 = round(lats[min(len(lats) - 1, int(len(lats) * 0.95))], 2) if lats else 0.0
            return {
                "buffered": len(self._buf),
                "max_frames": self._max_frames,
                "captured_count": self.captured_count,
                "dropped_count": self.dropped_count,
                "overwrite_count": self.overwrite_count,
                "buffer_overwrites": self.overwrite_count,
                "suppressed_count": self.suppressed_count,
                "stale_dropped_count": self.stale_dropped_count,
                "stale_frames_discarded": self.stale_dropped_count,
                "out_of_order_count": self.out_of_order_count,
                "last_seq": self.last_seq,
                "frame_arrival_p50_ms": p50,
                "frame_arrival_p95_ms": p95,
            }


def _inspect_hwnd_meta(hwnd: int) -> tuple[bool, str, str, tuple[int, int, int, int] | None, bool]:
    """Return (exists, title, proc_name, (left, top, width, height) | None, minimized)."""
    if os.name != "nt" or not hwnd:
        return False, "", "", None, False
    try:
        import ctypes
        from ctypes import wintypes

        u32 = ctypes.windll.user32
        target = int(hwnd)
        if not u32.IsWindow(target):
            return False, "", "", None, False
        minimized = bool(u32.IsIconic(target))
        buf = ctypes.create_unicode_buffer(512)
        u32.GetWindowTextW(target, buf, 512)
        title = buf.value or ""
        pid = wintypes.DWORD(0)
        u32.GetWindowThreadProcessId(target, ctypes.byref(pid))
        full = get_process_exe_path(int(pid.value))
        proc = os.path.basename(full).lower() if full else ""
        if minimized:
            return True, title, proc, None, True
        rc = wintypes.RECT()
        if not u32.GetWindowRect(target, ctypes.byref(rc)):
            return True, title, proc, None, False
        w, h = int(rc.right - rc.left), int(rc.bottom - rc.top)
        if w <= 0 or h <= 0:
            return True, title, proc, None, False
        return True, title, proc, (int(rc.left), int(rc.top), w, h), False
    except Exception:
        return False, "", "", None, False


def list_capture_targets() -> list[dict[str, Any]]:
    """List user-selectable non-sensitive visible windows for live capture."""
    out: list[dict[str, Any]] = []
    for w in list_visible_windows():
        title = str(w.get("title") or "")
        proc = str(w.get("proc") or "")
        if not title or is_sensitive_window(title, process_name=proc):
            continue
        out.append(
            {
                "kind": "window",
                "hwnd": int(w.get("hwnd") or 0),
                "proc": proc,
                "title": title[:120],
                "minimized": bool(w.get("minimized")),
            }
        )
    return out


class CaptureBackend(Protocol):
    def start(self, target: CaptureTarget, fps: float = 12.0) -> bool: ...
    def pause(self) -> None: ...
    def resume(self) -> None: ...
    def stop(self) -> None: ...
    def set_fps(self, fps: float) -> None: ...
    def is_alive(self) -> bool: ...
    def stats(self) -> dict[str, Any]: ...


class MssCaptureBackend:
    """Zero-install Milestone 1 capture backend using mss + strict sensitive-window gating."""

    def __init__(
        self,
        buffer: LatestFrameBuffer | None = None,
        *,
        private_mode: bool = False,
        frame_guard: Any = None,
        password_rects_fn: Callable[[int], list[dict[str, int]] | None] | None = None,
        rect_refresh_s: float = 0.5,
        rect_max_age_s: float = 2.0,
        mask_pad: int = 4,
    ) -> None:
        self.buffer = buffer if buffer is not None else LatestFrameBuffer(max_frames=2)
        self._target = CaptureTarget()
        self._fps = 12.0
        self._stop_evt = threading.Event()
        self._pause_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._seq = 0
        self._state = "stopped"
        self._last_error = ""
        self._sensitive_blocks = 0
        self._privacy_blackouts = 0
        self._last_privacy_reason = ""
        self._resize_count = 0
        self._last_dims: tuple[int, int] = (0, 0)
        self._window_closed = False
        self._private_mode = bool(private_mode)
        self._frame_guard = frame_guard
        self._password_rects_fn = password_rects_fn
        self._rect_refresh_s = float(rect_refresh_s)
        self._rect_max_age_s = float(rect_max_age_s)
        self._mask_pad = int(mask_pad)
        self._rect_cache = _PasswordRectCache()

    def start(self, target: CaptureTarget, fps: float = 12.0) -> bool:
        if self._thread is not None and self._thread.is_alive():
            self.stop()
        self.buffer.reset_stats()
        self._rect_cache.invalidate()
        self._target = target
        self._fps = max(0.5, min(30.0, float(fps)))
        self._stop_evt.clear()
        self._pause_evt.clear()
        self._window_closed = False
        self._last_error = ""
        self._privacy_blackouts = 0
        self._last_privacy_reason = ""
        self._state = "running"
        self._thread = threading.Thread(target=self._loop, name="aero-live-capture", daemon=True)
        self._thread.start()
        return True

    def pause(self) -> None:
        self._pause_evt.set()
        if self._state == "running":
            self._state = "paused"
        self.buffer.clear()

    def resume(self) -> None:
        self._pause_evt.clear()
        if self._thread is not None and self._thread.is_alive():
            self._state = "running"

    def set_fps(self, fps: float) -> None:
        self._fps = max(0.5, min(30.0, float(fps)))

    def stop(self) -> None:
        self._stop_evt.set()
        self._pause_evt.clear()
        th = self._thread
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=1.0)
        self._thread = None
        self._state = "stopped"
        self.buffer.clear()

    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _loop(self) -> None:
        try:
            from PIL import Image
            from . import screen_find
        except Exception as exc:
            self._last_error = f"capture_dep_missing:{type(exc).__name__}"
            self._state = "error"
            return

        sct = None
        try:
            sct = screen_find.create_mss()
            while not self._stop_evt.is_set():
                if self._pause_evt.is_set():
                    time.sleep(0.05)
                    continue
                t0 = time.monotonic()
                tgt = self._target
                hwnd = int(tgt.hwnd or 0)
                title = ""
                proc = ""
                rect: dict[str, int] | None = None
                if tgt.kind == "window":
                    exists, title, proc, box, minimized = _inspect_hwnd_meta(hwnd)
                    if not exists:
                        self._window_closed = True
                        self._state = "target_closed"
                        self._last_error = "target_window_closed"
                        break
                    if is_sensitive_window(title, process_name=proc):
                        self._sensitive_blocks += 1
                        self._state = "blocked_sensitive"
                        self.buffer.clear()
                        time.sleep(0.15)
                        continue
                    if tgt.expected_proc and proc and proc != tgt.expected_proc.lower():
                        self._state = "blocked_mismatch"
                        self._last_error = "process_mismatch"
                        self.buffer.clear()
                        time.sleep(0.15)
                        continue
                    if tgt.expected_title_substr and tgt.expected_title_substr.lower() not in title.lower():
                        self._state = "blocked_mismatch"
                        self._last_error = "title_mismatch"
                        self.buffer.clear()
                        time.sleep(0.15)
                        continue
                    if minimized or box is None:
                        self._state = "paused_minimized"
                        time.sleep(0.15)
                        continue
                    left, top, w, h = box
                    if self._last_dims != (0, 0) and self._last_dims != (w, h):
                        self._resize_count += 1
                        self._rect_cache.invalidate()
                    self._last_dims = (w, h)
                    rect = {"left": left, "top": top, "width": w, "height": h}
                    self._state = "running"
                else:
                    mons = getattr(sct, "monitors", [])
                    mi = int(tgt.monitor_index or 1)
                    if mi < 0 or mi >= len(mons):
                        self._last_error = "invalid_monitor"
                        self._state = "error"
                        break
                    sens_hit, sens_why = has_sensitive_window_on_monitor(mi)
                    if sens_hit:
                        self._sensitive_blocks += 1
                        self._state = "blocked_sensitive"
                        self._last_error = sens_why
                        self.buffer.clear()
                        time.sleep(0.15)
                        continue
                    rect = dict(mons[mi])
                    self._state = "running"

                raw = sct.grab(rect)
                img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
                ox = int(rect.get("left", 0))
                oy = int(rect.get("top", 0))
                rw = int(rect.get("width", img.width) or img.width)
                scale = (float(img.width) / float(rw)) if rw > 0 else 1.0
                is_private = bool(self._private_mode or tgt.private_mode)
                masked_count = 0
                blacked_out = False
                privacy_reason = ""
                if is_private or self._frame_guard is not None or self._password_rects_fn is not None:
                    raw_img = img
                    img, blacked_out, masked_count, privacy_reason = apply_privacy_mask(
                        raw_img,
                        hwnd=hwnd,
                        origin=(ox, oy),
                        scale=scale,
                        pad=self._mask_pad,
                        private_mode=is_private,
                        password_rects_fn=self._password_rects_fn,
                        frame_guard=self._frame_guard,
                        rect_cache=self._rect_cache,
                        rect_refresh_s=self._rect_refresh_s,
                        rect_max_age_s=self._rect_max_age_s,
                    )
                    if img is not raw_img and hasattr(raw_img, "close"):
                        try:
                            raw_img.close()
                        except Exception:
                            pass
                    if blacked_out:
                        self._privacy_blackouts += 1
                        self._last_privacy_reason = privacy_reason
                        self._state = "blocked_sensitive"
                        if privacy_reason == "frame_guard_blocked" and getattr(self._frame_guard, "tripped", None):
                            self._last_error = f"frame_guard_tripped:{self._frame_guard.tripped}"[:120]
                    else:
                        self._last_privacy_reason = ""
                self._seq += 1
                t1 = time.monotonic()
                frame = CapturedFrame(
                    seq=self._seq,
                    ts_mono=t1,
                    ts_wall=time.time(),
                    width=int(img.width),
                    height=int(img.height),
                    hwnd=hwnd,
                    proc=proc,
                    title=title,
                    image=img,
                    size_bytes=int(img.width * img.height * 3),
                    arrival_latency_ms=round((t1 - t0) * 1000.0, 2),
                    origin_x=ox,
                    origin_y=oy,
                    mask_scale=scale,
                    private_mode=is_private,
                    masked_count=masked_count,
                    blacked_out=blacked_out,
                    privacy_reason=privacy_reason,
                )
                self.buffer.push(frame)
                budget = 1.0 / max(0.5, self._fps)
                sleep_s = budget - (time.monotonic() - t0)
                if sleep_s > 0:
                    self._stop_evt.wait(sleep_s)
        except Exception as exc:
            self._last_error = f"{type(exc).__name__}:{exc}"[:120]
            self._state = "error"
        finally:
            if sct is not None:
                try:
                    sct.close()
                except Exception:
                    pass
            self.buffer.clear()

    def stats(self) -> dict[str, Any]:
        return {
            "backend": "mss",
            "state": self._state,
            "fps_target": round(self._fps, 2),
            "sensitive_blocks": self._sensitive_blocks,
            "private_mode": bool(self._private_mode or self._target.private_mode),
            "privacy_blackouts": self._privacy_blackouts,
            "last_privacy_reason": self._last_privacy_reason,
            "resize_count": self._resize_count,
            "window_closed": self._window_closed,
            "last_error": self._last_error,
            **self.buffer.stats(),
        }


_AWGC_MAGIC = b"AWGC"
_MAX_WGC_HEADER_BYTES = 16 * 1024
_MAX_WGC_PAYLOAD_BYTES = 16 * 1024 * 1024
_CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


def default_wgc_bridge_exe() -> str:
    """Return built native AeroCaptureBridge.exe path if present, else ''."""
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    cand = (
        root
        / "native"
        / "AeroCaptureBridge"
        / "bin"
        / "Release"
        / "net8.0-windows10.0.19041.0"
        / "win-x64"
        / "publish"
        / "AeroCaptureBridge.exe"
    )
    return str(cand) if cand.is_file() else ""


def has_sensitive_window_on_monitor(_monitor_index: int = 1) -> tuple[bool, str]:
    """Fail-closed check: True if foreground or any visible non-minimized window is sensitive."""
    try:
        if os.name == "nt":
            import ctypes

            u32 = ctypes.windll.user32
            fg = int(u32.GetForegroundWindow() or 0)
            if fg:
                buf = ctypes.create_unicode_buffer(512)
                u32.GetWindowTextW(fg, buf, 512)
                if buf.value and is_sensitive_window(buf.value):
                    return True, "sensitive_foreground_window"
        for w in list_visible_windows():
            if w.get("minimized"):
                continue
            title = str(w.get("title") or "")
            proc = str(w.get("proc") or "")
            if (title or proc) and is_sensitive_window(title, process_name=proc):
                return True, "sensitive_visible_window"
    except Exception:
        return True, "sensitive_probe_error"
    return False, ""


def _read_exact(stream: Any, n: int) -> bytes:
    if n <= 0:
        return b""
    chunks: list[bytes] = []
    rem = n
    while rem > 0:
        part = stream.read(rem)
        if not part:
            return b""
        chunks.append(part)
        rem -= len(part)
    return b"".join(chunks)


def read_wgc_packet(stream: Any) -> tuple[dict[str, Any], bytes] | None:
    """Read one length-prefixed AWGC binary packet from an anonymous stdout pipe."""
    import json
    import struct

    hdr_prefix = _read_exact(stream, 12)
    if len(hdr_prefix) < 12:
        return None
    magic = hdr_prefix[:4]
    if magic != _AWGC_MAGIC:
        raise ValueError(f"Invalid AWGC magic: {magic!r}")
    header_len, payload_len = struct.unpack("<II", hdr_prefix[4:12])
    if header_len <= 0 or header_len > _MAX_WGC_HEADER_BYTES:
        raise ValueError(f"Invalid AWGC header length: {header_len}")
    if payload_len > _MAX_WGC_PAYLOAD_BYTES:
        raise ValueError(f"AWGC payload exceeds cap: {payload_len}")
    header_bytes = _read_exact(stream, header_len)
    if len(header_bytes) < header_len:
        return None
    header = json.loads(header_bytes.decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("AWGC header must be a JSON object")
    payload = _read_exact(stream, payload_len) if payload_len > 0 else b""
    if len(payload) < payload_len:
        return None
    return header, payload


def encode_wgc_packet(header: dict[str, Any], payload: bytes = b"") -> bytes:
    """Encode one AWGC packet (primarily for unit tests and protocol symmetry)."""
    import json
    import struct

    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return _AWGC_MAGIC + struct.pack("<II", len(hb), len(payload)) + hb + payload


class WgcBridgeBackend:
    """Milestone 2 native .NET 8 Windows.Graphics.Capture backend via anonymous stdin/stdout pipes."""

    def __init__(
        self,
        bridge_exe: str = "",
        buffer: LatestFrameBuffer | None = None,
        *,
        max_width: int = 1280,
        changed_only: bool = False,
        heartbeat_ms: int = 2000,
        change_threshold: float = 0.03,
        enable_input: bool = False,
        kill_switch: Any = None,
        acting_lock: Any = None,
        private_mode: bool = False,
        frame_guard: Any = None,
        password_rects_fn: Callable[[int], list[dict[str, int]] | None] | None = None,
        rect_refresh_s: float = 0.5,
        rect_max_age_s: float = 2.0,
        mask_pad: int = 4,
    ) -> None:
        self.bridge_exe = bridge_exe
        self.buffer = buffer if buffer is not None else LatestFrameBuffer(max_frames=2)
        self.max_width = max(160, min(1920, int(max_width)))
        self._proc: Any = None
        self._write_lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._reader_thread: threading.Thread | None = None
        self._guard_thread: threading.Thread | None = None
        self._target = CaptureTarget()
        self._fps = 12.0
        self._state = "unavailable" if not bridge_exe else "stopped"
        self._last_error = "wgc_bridge_not_built" if not bridge_exe else ""
        self._wgc_supported: bool | None = None
        self._native_frames_received = 0
        self._last_native_seq = 0
        self._dropped_native = 0
        self._unchanged_skipped = 0
        self._changed_only = bool(changed_only)
        self._heartbeat_ms = max(250, min(30000, int(heartbeat_ms)))
        self._change_threshold = max(0.002, min(0.5, float(change_threshold)))
        self._enable_input = bool(enable_input)
        self._kill_switch = kill_switch
        self._acting_lock = acting_lock
        self.input_client: Any = None
        if self._enable_input:
            from .native_input import NativeInputClient

            self.input_client = NativeInputClient(
                send_fn=self._send_cmd,
                enabled=True,
                kill_switch=self._kill_switch,
                acting_lock=self._acting_lock,
            )
        self._ipc_version = 3 if self._changed_only else 2
        self._used_warp: bool | None = None
        self._native_copy_ms: deque[float] = deque(maxlen=120)
        self._native_hash_ms: deque[float] = deque(maxlen=120)
        self._native_downscale_ms: deque[float] = deque(maxlen=120)
        self._ipc_packets_received = 0
        self._ipc_header_bytes = 0
        self._ipc_payload_bytes = 0
        self._started_mono = 0.0
        self._resize_count = 0
        self._sensitive_blocks = 0
        self._privacy_blackouts = 0
        self._last_privacy_reason = ""
        self._window_closed = False
        self._paused = False
        self._guard_paused = False
        self._private_mode = bool(private_mode)
        self._frame_guard = frame_guard
        self._password_rects_fn = password_rects_fn
        self._rect_refresh_s = float(rect_refresh_s)
        self._rect_max_age_s = float(rect_max_age_s)
        self._mask_pad = int(mask_pad)
        self._rect_cache = _PasswordRectCache()

    def _send_cmd(self, obj: dict[str, Any]) -> bool:
        import json

        proc = self._proc
        if proc is None or proc.stdin is None:
            return False
        data = (json.dumps(obj, separators=(",", ":")) + "\n").encode("utf-8")
        try:
            with self._write_lock:
                proc.stdin.write(data)
                proc.stdin.flush()
            return True
        except Exception:
            return False

    def start(self, target: CaptureTarget, fps: float = 12.0) -> bool:
        import subprocess

        if not self.bridge_exe or not os.path.isfile(self.bridge_exe):
            self._state = "unavailable"
            self._last_error = "wgc_bridge_not_built"
            return False
        if target.kind == "window" and target.hwnd > 0:
            exists, title, proc_name, _box, _min = _inspect_hwnd_meta(target.hwnd)
            if not exists:
                self._state = "target_closed"
                self._window_closed = True
                self._last_error = "target_window_closed"
                return False
            if is_sensitive_window(title, process_name=proc_name):
                self._sensitive_blocks += 1
                self._state = "blocked_sensitive"
                self._last_error = "sensitive_window"
                return False
            if target.expected_proc and proc_name and proc_name != target.expected_proc.lower():
                self._state = "blocked_mismatch"
                self._last_error = "process_mismatch"
                return False
        elif target.kind == "monitor":
            sens_hit, sens_why = has_sensitive_window_on_monitor(target.monitor_index)
            if sens_hit:
                self._sensitive_blocks += 1
                self._state = "blocked_sensitive"
                self._last_error = sens_why
                return False

        self.stop()
        self.buffer.reset_stats()
        self._rect_cache.invalidate()
        self._target = target
        self._fps = max(0.5, min(30.0, float(fps)))
        self._stop_evt.clear()
        self._window_closed = False
        self._last_error = ""
        self._privacy_blackouts = 0
        self._last_privacy_reason = ""
        self._native_frames_received = 0
        self._last_native_seq = 0
        self._dropped_native = 0
        self._unchanged_skipped = 0
        self._ipc_version = 3 if self._changed_only else 2
        self._used_warp = None
        self._native_copy_ms.clear()
        self._native_hash_ms.clear()
        self._native_downscale_ms.clear()
        self._ipc_packets_received = 0
        self._ipc_header_bytes = 0
        self._ipc_payload_bytes = 0
        self._started_mono = time.monotonic()
        self._paused = False
        self._guard_paused = False
        cmd_argv = [self.bridge_exe, "--enable-input"] if self._enable_input else [self.bridge_exe]
        try:
            self._proc = subprocess.Popen(
                cmd_argv,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
                creationflags=_CREATE_NO_WINDOW,
            )
        except Exception as exc:
            self._state = "error"
            self._last_error = f"spawn_failed:{type(exc).__name__}"
            return False
        self._state = "running"
        self._stderr_tail = ""
        self._reader_thread = threading.Thread(target=self._reader_loop, name="aero-wgc-reader", daemon=True)
        self._guard_thread = threading.Thread(target=self._guard_loop, name="aero-wgc-guard", daemon=True)
        self._stderr_thread = threading.Thread(target=self._drain_stderr, name="aero-wgc-stderr", daemon=True)
        self._reader_thread.start()
        self._guard_thread.start()
        self._stderr_thread.start()
        start_cmd: dict[str, Any] = {
            "cmd": "start",
            "kind": target.kind,
            "hwnd": int(target.hwnd or 0),
            "monitor_index": int(target.monitor_index or 1),
            "fps": round(self._fps, 2),
            "max_width": self.max_width,
            "max_height": self.max_width,
        }
        if self._changed_only:
            start_cmd["changed_only"] = True
            start_cmd["heartbeat_ms"] = self._heartbeat_ms
            start_cmd["change_threshold"] = round(self._change_threshold, 4)
        ok_cmd = self._send_cmd(start_cmd)
        if not ok_cmd:
            self.stop()
            self._state = "error"
            self._last_error = "start_cmd_failed"
            return False
        return True

    def _drain_stderr(self) -> None:
        proc = self._proc
        if proc is None or proc.stderr is None:
            return
        try:
            chunks: list[str] = []
            total = 0
            while True:
                data = proc.stderr.read(512)
                if not data:
                    break
                txt = data.decode("utf-8", "replace")
                chunks.append(txt)
                total += len(txt)
                while total > 1024 and len(chunks) > 1:
                    total -= len(chunks.pop(0))
            self._stderr_tail = "".join(chunks)[-512:]
        except Exception:
            pass

    def _guard_loop(self) -> None:
        while not self._stop_evt.is_set():
            tgt = self._target
            if tgt.kind == "window" and tgt.hwnd > 0:
                exists, title, proc_name, _box, minimized = _inspect_hwnd_meta(tgt.hwnd)
                if not exists:
                    self._window_closed = True
                    self._state = "target_closed"
                    self._last_error = "target_window_closed"
                    self._send_cmd({"cmd": "stop"})
                    self._stop_evt.set()
                    break
                title_mismatch = bool(tgt.expected_title_substr) and bool(title) and (tgt.expected_title_substr.lower() not in title.lower())
                sens_hit = is_sensitive_window(title, process_name=proc_name)
                proc_mismatch = bool(tgt.expected_proc) and bool(proc_name) and proc_name != tgt.expected_proc.lower()
                bad = sens_hit or proc_mismatch or title_mismatch
                if bad:
                    self._sensitive_blocks += 1
                    self._state = "blocked_sensitive" if sens_hit else "blocked_mismatch"
                    self.buffer.clear()
                    if not self._guard_paused:
                        self._guard_paused = True
                        self._send_cmd({"cmd": "pause"})
                elif minimized:
                    self._state = "paused_minimized"
                elif self._guard_paused and not self._paused:
                    self._guard_paused = False
                    self._state = "running"
                    self._send_cmd({"cmd": "resume"})
                elif self._state == "paused_minimized" and not self._paused:
                    self._state = "running"
            elif tgt.kind == "monitor":
                sens_hit, sens_why = has_sensitive_window_on_monitor(tgt.monitor_index)
                if sens_hit:
                    self._sensitive_blocks += 1
                    self._state = "blocked_sensitive"
                    self._last_error = sens_why
                    self.buffer.clear()
                    if not self._guard_paused:
                        self._guard_paused = True
                        self._send_cmd({"cmd": "pause"})
                elif self._guard_paused and not self._paused:
                    self._guard_paused = False
                    self._state = "running"
                    self._send_cmd({"cmd": "resume"})
            self._stop_evt.wait(0.15)

    def _reader_loop(self) -> None:
        try:
            from PIL import Image
        except Exception as exc:
            self._last_error = f"pil_missing:{type(exc).__name__}"
            self._state = "error"
            return

        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        prev_mono = time.monotonic()
        try:
            while not self._stop_evt.is_set():
                pkt = read_wgc_packet(proc.stdout)
                if pkt is None:
                    break
                header, payload = pkt
                ptype = str(header.get("type") or "")
                self._ipc_packets_received += 1
                self._ipc_payload_bytes += len(payload)
                # Approximate wire header bytes (12-byte AWGC prefix + compact JSON UTF-8 header).
                import json as _json

                self._ipc_header_bytes += 12 + len(_json.dumps(header, separators=(",", ":")).encode("utf-8"))
                self._dropped_native = int(header.get("dropped_native") or self._dropped_native)
                if ptype == "event":
                    ev = str(header.get("ev") or "")
                    detail = str(header.get("detail") or "")
                    if "ipc_version" in header:
                        try:
                            self._ipc_version = int(header["ipc_version"])
                        except Exception:
                            pass
                    if ev == "ready":
                        self._wgc_supported = "true" in detail.lower()
                    elif ev == "started":
                        if "driver=warp" in detail.lower():
                            self._used_warp = True
                        elif "driver=hw" in detail.lower():
                            self._used_warp = False
                    elif ev == "frame_unchanged":
                        self._unchanged_skipped += 1
                        hdr_seq = int(header.get("seq") or 0)
                        if hdr_seq > self._last_native_seq:
                            self._last_native_seq = hdr_seq
                        if "used_warp" in header:
                            self._used_warp = bool(header["used_warp"])
                        if isinstance(header.get("copy_ms"), (int, float)):
                            self._native_copy_ms.append(float(header["copy_ms"]))
                        if isinstance(header.get("hash_ms"), (int, float)):
                            self._native_hash_ms.append(float(header["hash_ms"]))
                    elif ev == "resize":
                        self._resize_count += 1
                    elif ev == "target_closed":
                        self._window_closed = True
                        self._state = "target_closed"
                        self._last_error = "target_window_closed"
                        self._stop_evt.set()
                        break
                    elif ev == "error":
                        self._last_error = detail[:120]
                    continue
                if ptype != "frame":
                    continue
                # Always return 1 credit so max 2 frames stay in flight.
                self._send_cmd({"cmd": "credit", "count": 1})
                self._native_frames_received += 1
                if "ipc_version" in header:
                    try:
                        self._ipc_version = int(header["ipc_version"])
                    except Exception:
                        pass
                if "used_warp" in header:
                    self._used_warp = bool(header["used_warp"])
                if isinstance(header.get("copy_ms"), (int, float)):
                    self._native_copy_ms.append(float(header["copy_ms"]))
                if isinstance(header.get("hash_ms"), (int, float)):
                    self._native_hash_ms.append(float(header["hash_ms"]))
                if isinstance(header.get("downscale_ms"), (int, float)):
                    self._native_downscale_ms.append(float(header["downscale_ms"]))
                hdr_seq = int(header.get("seq") or 0)
                if hdr_seq > self._last_native_seq:
                    self._last_native_seq = hdr_seq
                if self._paused or self._guard_paused:
                    continue
                w = int(header.get("width") or 0)
                h = int(header.get("height") or 0)
                fmt = str(header.get("fmt") or "rgb24")
                if w <= 0 or h <= 0 or not payload:
                    continue
                now_mono = time.monotonic()
                arrival_ms = round((now_mono - prev_mono) * 1000.0, 2)
                prev_mono = now_mono
                if fmt == "rgb24" and len(payload) == w * h * 3:
                    img = Image.frombytes("RGB", (w, h), payload)
                else:
                    continue
                title = ""
                proc_name = ""
                ox = 0
                oy = 0
                scale = 1.0
                hwnd = int(header.get("hwnd") or self._target.hwnd or 0)
                if self._target.kind == "window" and hwnd > 0:
                    _ex, title, proc_name, box, _mn = _inspect_hwnd_meta(hwnd)
                    if is_sensitive_window(title, process_name=proc_name):
                        img.close()
                        self._sensitive_blocks += 1
                        self._state = "blocked_sensitive"
                        self.buffer.clear()
                        continue
                    if box is not None:
                        ox, oy, bw, _bh = box
                        if bw > 0:
                            scale = float(w) / float(bw)
                elif self._target.kind == "monitor":
                    sens_hit, _sens_why = has_sensitive_window_on_monitor(self._target.monitor_index)
                    if sens_hit:
                        img.close()
                        self._sensitive_blocks += 1
                        self._state = "blocked_sensitive"
                        self.buffer.clear()
                        continue
                is_private = bool(self._private_mode or self._target.private_mode)
                masked_count = 0
                blacked_out = False
                privacy_reason = ""
                if is_private or self._frame_guard is not None or self._password_rects_fn is not None:
                    raw_img = img
                    img, blacked_out, masked_count, privacy_reason = apply_privacy_mask(
                        raw_img,
                        hwnd=hwnd,
                        origin=(ox, oy),
                        scale=scale,
                        pad=self._mask_pad,
                        private_mode=is_private,
                        password_rects_fn=self._password_rects_fn,
                        frame_guard=self._frame_guard,
                        rect_cache=self._rect_cache,
                        rect_refresh_s=self._rect_refresh_s,
                        rect_max_age_s=self._rect_max_age_s,
                    )
                    if img is not raw_img and hasattr(raw_img, "close"):
                        try:
                            raw_img.close()
                        except Exception:
                            pass
                    if blacked_out:
                        self._privacy_blackouts += 1
                        self._last_privacy_reason = privacy_reason
                        self._state = "blocked_sensitive"
                        if privacy_reason == "frame_guard_blocked" and getattr(self._frame_guard, "tripped", None):
                            self._last_error = f"frame_guard_tripped:{self._frame_guard.tripped}"[:120]
                    else:
                        self._last_privacy_reason = ""
                frame = CapturedFrame(
                    seq=int(header.get("seq") or 0),
                    ts_mono=now_mono,
                    ts_wall=time.time(),
                    width=w,
                    height=h,
                    hwnd=hwnd,
                    proc=proc_name,
                    title=title,
                    image=img,
                    size_bytes=len(payload),
                    arrival_latency_ms=arrival_ms,
                    origin_x=ox,
                    origin_y=oy,
                    mask_scale=scale,
                    private_mode=is_private,
                    masked_count=masked_count,
                    blacked_out=blacked_out,
                    privacy_reason=privacy_reason,
                )
                self.buffer.push(frame)
        except Exception as exc:
            if not self._stop_evt.is_set():
                self._last_error = f"{type(exc).__name__}:{exc}"[:120]
                self._state = "error"
        finally:
            self.buffer.clear()

    def pause(self) -> None:
        self._paused = True
        self._send_cmd({"cmd": "pause"})
        if self._state == "running":
            self._state = "paused"
        self.buffer.clear()

    def resume(self) -> None:
        self._paused = False
        if not self._guard_paused and self._proc is not None and self._proc.poll() is None:
            self._send_cmd({"cmd": "resume"})
            self._state = "running"

    def set_fps(self, fps: float) -> None:
        self._fps = max(0.5, min(30.0, float(fps)))
        self._send_cmd({"cmd": "set_fps", "fps": round(self._fps, 2)})

    def stop(self) -> None:
        self._stop_evt.set()
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                if proc.stdin is not None:
                    if self.input_client is not None:
                        try:
                            proc.stdin.write(b'{"cmd":"release_all"}\n')
                            proc.stdin.flush()
                        except Exception:
                            pass
                    try:
                        proc.stdin.write(b'{"cmd":"stop"}\n')
                        proc.stdin.flush()
                    except Exception:
                        pass
                    try:
                        proc.stdin.close()
                    except Exception:
                        pass
                try:
                    proc.wait(timeout=0.5)
                except Exception:
                    proc.terminate()
                    try:
                        proc.wait(timeout=0.5)
                    except Exception:
                        proc.kill()
            except Exception:
                pass
        cur_th = threading.current_thread()
        for th in (self._reader_thread, self._guard_thread, getattr(self, "_stderr_thread", None)):
            if th is not None and th.is_alive() and th is not cur_th:
                th.join(timeout=0.5)
        self._reader_thread = None
        self._guard_thread = None
        self._stderr_thread = None
        if proc is not None:
            for stream in (proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
        self._state = "stopped"
        self.buffer.clear()

    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def stats(self) -> dict[str, Any]:
        elapsed = max(0.001, time.monotonic() - self._started_mono) if self._started_mono > 0 else 0.0
        cap_fps = round(self._native_frames_received / elapsed, 2) if elapsed > 0 else 0.0
        ipc_total = self._ipc_header_bytes + self._ipc_payload_bytes
        ipc_mb_s = round((ipc_total / (1024.0 * 1024.0)) / elapsed, 3) if elapsed > 0 else 0.0
        def _pct(vals: deque[float]) -> tuple[float, float]:
            if not vals:
                return 0.0, 0.0
            s = sorted(vals)
            return round(s[len(s) // 2], 3), round(s[min(len(s) - 1, int(len(s) * 0.95))], 3)

        copy_p50, copy_p95 = _pct(self._native_copy_ms)
        hash_p50, hash_p95 = _pct(self._native_hash_ms)
        ds_p50, ds_p95 = _pct(self._native_downscale_ms)
        return {
            "backend": "wgc_bridge",
            "state": self._state,
            "ipc_version": self._ipc_version,
            "changed_only": self._changed_only,
            "input_enabled": self._enable_input,
            "used_warp": self._used_warp,
            "fps_target": round(self._fps, 2),
            "capture_fps": cap_fps,
            "wgc_supported": self._wgc_supported,
            "native_frames_sent": self._last_native_seq,
            "native_frames_received": self._native_frames_received,
            "unchanged_skipped": self._unchanged_skipped,
            "native_frames_dropped": self._dropped_native,
            "dropped_native": self._dropped_native,
            "native_copy_p50_ms": copy_p50,
            "native_copy_p95_ms": copy_p95,
            "native_hash_p50_ms": hash_p50,
            "native_hash_p95_ms": hash_p95,
            "native_downscale_p50_ms": ds_p50,
            "native_downscale_p95_ms": ds_p95,
            "ipc_packets_received": self._ipc_packets_received,
            "ipc_header_bytes": self._ipc_header_bytes,
            "ipc_payload_bytes": self._ipc_payload_bytes,
            "ipc_bytes_received": ipc_total,
            "ipc_mb_per_s": ipc_mb_s,
            "resize_count": self._resize_count,
            "sensitive_blocks": self._sensitive_blocks,
            "private_mode": bool(self._private_mode or self._target.private_mode),
            "privacy_blackouts": self._privacy_blackouts,
            "last_privacy_reason": self._last_privacy_reason,
            "window_closed": self._window_closed,
            "last_error": self._last_error,
            **self.buffer.stats(),
        }


class LiveCaptureSession:
    """Safe lifecycle manager ensuring zero leaked capture threads or in-memory frames."""

    def __init__(self, backend: CaptureBackend | None = None) -> None:
        self.buffer = LatestFrameBuffer(max_frames=2)
        self.backend: CaptureBackend = backend if backend is not None else MssCaptureBackend(self.buffer)
        self.target: CaptureTarget | None = None
        atexit.register(self.stop)

    def start(self, target: CaptureTarget, *, fps: float = 12.0) -> dict[str, Any]:
        if (
            target.kind == "window"
            and (target.expected_title_substr or target.expected_proc)
            and is_sensitive_window(target.expected_title_substr, process_name=target.expected_proc)
        ):
            return {"ok": False, "state": "blocked_sensitive", "error": "Sensitive window refused before capture."}
        self.target = target
        ok = self.backend.start(target, fps=fps)
        return {"ok": bool(ok), **self.backend.stats()}

    def pause(self) -> dict[str, Any]:
        self.backend.pause()
        return {"ok": True, **self.backend.stats()}

    def resume(self) -> dict[str, Any]:
        self.backend.resume()
        return {"ok": True, **self.backend.stats()}

    def stop(self) -> dict[str, Any]:
        self.backend.stop()
        self.buffer.clear()
        return {"ok": True, **self.backend.stats()}

    def health(self) -> dict[str, Any]:
        return self.backend.stats()
