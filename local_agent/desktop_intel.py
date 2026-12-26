"""Aero 3.1 Wave 4 — Desktop Intelligence Freshness Contract & Read-Only Foreground Snapshot.

Zero modifications to existing screen_find.py or executor.py pipelines.
Enforces fresh, identity-bound, non-sensitive observations before screen-dependent clicks.
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from typing import Any

from .brain import scrub_secrets

_DIALOG_CLASS_RE = re.compile(r"^(?:#32770|Dialog|TaskDialog)$", re.I)
_DIALOG_TITLE_RE = re.compile(
    r"\b(?:save\s+as|confirm|delete|permission|warning|error|alert|security|credential|sign\s+in|log\s+in|open\s+file|properties)\b",
    re.I,
)
_SENSITIVE_TITLE_RE = re.compile(
    r"\b(?:password|passcode|otp|2fa|mfa|bitwarden|1password|keepass|keychain|netbanking|banking|hdfc|icici|sbi|axis|upi|checkout|payment|card|cvv|private|incognito|inprivate)\b",
    re.I,
)


@dataclass(frozen=True, slots=True)
class ObservationSnapshot:
    """Read-only observation of the active desktop surface (no raw sensitive titles persisted)."""

    hwnd: int
    pid: int
    process_name: str
    window_title: str
    class_name: str
    is_sensitive: bool
    is_dialog: bool
    observed_mono: float
    source: str = "win32"

    def to_dict(self) -> dict[str, Any]:
        return {
            "hwnd": self.hwnd,
            "pid": self.pid,
            "process_name": self.process_name,
            "window_title": "[redacted sensitive window]" if self.is_sensitive else scrub_secrets(self.window_title)[:120],
            "class_name": self.class_name,
            "is_sensitive": self.is_sensitive,
            "is_dialog": self.is_dialog,
            "observed_mono": self.observed_mono,
            "source": self.source,
        }


def detect_modal_dialog(title: str, class_name: str = "") -> bool:
    """Identify standard Win32 modal dialogs or prompt/confirmation windows."""
    if _DIALOG_CLASS_RE.match((class_name or "").strip()):
        return True
    return bool(_DIALOG_TITLE_RE.search(title or ""))


def is_sensitive_window_title(title: str) -> bool:
    """Conservative check masking password managers, banking, OTP/MFA, payment, and private tabs."""
    return bool(_SENSITIVE_TITLE_RE.search(title or ""))


def capture_foreground_snapshot(*, source: str = "win32") -> ObservationSnapshot:
    """Strictly read-only foreground HWND/process/title/dialog snapshot (Windows Win32)."""
    now_m = time.monotonic()
    if os.name != "nt":
        return ObservationSnapshot(0, 0, "", "", "", False, False, now_m, source=source)
    try:
        import ctypes
        from ctypes import wintypes

        u32 = ctypes.windll.user32
        k32 = ctypes.windll.kernel32
        hwnd = int(u32.GetForegroundWindow() or 0)
        if not hwnd:
            return ObservationSnapshot(0, 0, "", "", "", False, False, now_m, source=source)
        t_buf = ctypes.create_unicode_buffer(512)
        u32.GetWindowTextW(hwnd, t_buf, 512)
        title = str(t_buf.value or "")
        c_buf = ctypes.create_unicode_buffer(128)
        u32.GetClassNameW(hwnd, c_buf, 128)
        cls_name = str(c_buf.value or "")
        pid = wintypes.DWORD(0)
        u32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        proc_name = ""
        if pid.value:
            h = k32.OpenProcess(0x1000, False, pid.value)
            if h:
                try:
                    pb = ctypes.create_unicode_buffer(512)
                    sz = wintypes.DWORD(512)
                    if k32.QueryFullProcessImageNameW(h, 0, pb, ctypes.byref(sz)):
                        proc_name = os.path.basename(str(pb.value or ""))
                finally:
                    k32.CloseHandle(h)
        sensitive = is_sensitive_window_title(title)
        safe_title = "[redacted sensitive window]" if sensitive else scrub_secrets(title)[:160]
        return ObservationSnapshot(
            hwnd=hwnd,
            pid=int(pid.value),
            process_name=proc_name,
            window_title=safe_title,
            class_name=cls_name,
            is_sensitive=sensitive,
            is_dialog=detect_modal_dialog(title, cls_name),
            observed_mono=now_m,
            source=source,
        )
    except Exception:
        return ObservationSnapshot(0, 0, "", "", "", False, False, now_m, source=source)


def check_observation_freshness(
    obs: ObservationSnapshot | None,
    *,
    max_age_s: float = 2.0,
    expected_hwnd: int | None = None,
    expected_process: str = "",
    allow_sensitive: bool = False,
    now_mono: float | None = None,
) -> dict[str, Any]:
    """Fail-closed freshness & identity gate for screen-dependent desktop actions."""
    if obs is None:
        return {"ok": False, "reason": "observation_missing", "age_s": None, "require_reobserve": True}
    now = time.monotonic() if now_mono is None else float(now_mono)
    age_s = now - float(obs.observed_mono)
    if age_s < -0.01:
        return {"ok": False, "reason": "observation_clock_skew", "age_s": round(age_s, 3), "require_reobserve": True}
    if age_s > max(0.05, float(max_age_s)):
        return {"ok": False, "reason": "observation_stale", "age_s": round(age_s, 3), "require_reobserve": True}
    if obs.is_sensitive and not allow_sensitive:
        return {"ok": False, "reason": "sensitive_foreground_blocked", "age_s": round(age_s, 3), "require_reobserve": False}
    if expected_hwnd is not None and int(obs.hwnd) != int(expected_hwnd):
        return {"ok": False, "reason": "foreground_hwnd_changed", "age_s": round(age_s, 3), "require_reobserve": True}
    if expected_process:
        ep = expected_process.strip().lower()
        gp = (obs.process_name or "").strip().lower()
        if not gp or ep not in gp:
            return {"ok": False, "reason": "foreground_process_changed", "age_s": round(age_s, 3), "require_reobserve": True}
    if obs.hwnd == 0:
        return {"ok": False, "reason": "no_foreground_window", "age_s": round(age_s, 3), "require_reobserve": True}
    return {
        "ok": True,
        "reason": "fresh_verified",
        "age_s": round(max(0.0, age_s), 3),
        "require_reobserve": False,
        "is_dialog": obs.is_dialog,
    }
