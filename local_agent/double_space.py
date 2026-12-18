"""Watch-only Double-Space voice toggle (never suppresses normal typing).

Adapted from AryaBandhu/jiwa (MIT License):
- https://github.com/AryaBandhu/jiwa/blob/main/app/double-space.js
"""

from __future__ import annotations

import ctypes
import os
import threading
import time
from typing import Any, Callable

_VK_SPACE = 0x20
_TYPING_VKS: tuple[int, ...] = (
    8, 9, 13,
    *range(_VK_SPACE, 0x2F),
    *range(0x30, 0x3A),
    *range(0x41, 0x5B),
    *range(0x60, 0x70),
    *range(0xBA, 0xC1),
    *range(0xDB, 0xE0),
    0xE2,
)
_MODIFIER_VKS: tuple[int, ...] = (0x10, 0x11, 0x12, 0x5B, 0x5C)


class DoubleTap:
    """State machine detecting two quick un-modified Space taps after a quiet typing pause."""

    def __init__(self, *, gap_ms: float = 420.0, tap_ms: float = 300.0, quiet_ms: float = 250.0) -> None:
        self.gap_ms = float(gap_ms)
        self.tap_ms = float(tap_ms)
        self.quiet_ms = float(quiet_ms)
        self.key_at = float("-inf")
        self.pair_at = float("-inf")
        self.count: int | None = None
        self.pressed_at: float | None = None
        self.first: dict[str, Any] | None = None
        self.second = False
        self.settled = False

    def reset(self) -> None:
        self.pressed_at = None
        self.first = None
        self.second = False

    def sample(self, *, pressed: bool, count: int, modifiers: bool, now_ms: float) -> str | None:
        if self.count is not None and count != self.count and not pressed:
            if self.pressed_at is None:
                self.key_at = now_ms
        self.count = count
        if modifiers:
            self.reset()
            return None

        if self.first and not pressed and (now_ms - float(self.first["up"])) > self.gap_ms:
            alone = bool(self.first["lone"]) and count == int(self.first["count"])
            self.first = None
            if alone:
                return "single"

        if pressed and self.pressed_at is None:
            self.pressed_at = now_ms
            self.settled = (now_ms - self.key_at) >= self.quiet_ms
            first = self.first
            self.first = None
            between = (count - int(first["count"])) if first else -1
            if first and (now_ms - float(first["up"])) <= self.gap_ms and 0 <= between <= 1:
                self.second = True
                return "double"
            return None

        if not pressed and self.pressed_at is not None:
            brief = (now_ms - self.pressed_at) <= self.tap_ms
            if self.second:
                self.pair_at = now_ms
            self.first = (
                {"up": now_ms, "count": count, "lone": (now_ms - self.pair_at) > self.gap_ms}
                if (brief and not self.second and self.settled)
                else None
            )
            self.pressed_at = None
            self.second = False
        return None


def make_windows_space_reader(held_fn: Callable[[int], int] | None = None) -> Callable[[], tuple[bool, int, bool]]:
    """Build a read-only poll function backed by Win32 GetAsyncKeyState."""
    if held_fn is None:
        held_fn = ctypes.windll.user32.GetAsyncKeyState
    down: set[int] = set()
    state = {"count": 0}

    def _read() -> tuple[bool, int, bool]:
        for vk in _TYPING_VKS:
            if int(held_fn(vk)) >= 0:
                down.discard(vk)
            elif vk not in down:
                down.add(vk)
                state["count"] += 1
        mods = any(int(held_fn(vk)) < 0 for vk in _MODIFIER_VKS)
        return (_VK_SPACE in down, state["count"], mods)

    return _read


class WindowsSpaceWatcher:
    """Daemon thread watching for opt-in Double-Space toggle on Windows."""

    def __init__(
        self,
        on_double: Callable[[], Any],
        *,
        on_single: Callable[[], Any] | None = None,
        poll_ms: float = 15.0,
        reader: Callable[[], tuple[bool, int, bool]] | None = None,
    ) -> None:
        self._on_double = on_double
        self._on_single = on_single
        self._poll_s = max(0.005, float(poll_ms) / 1000.0)
        self._reader = reader
        self._stop_ev = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def is_running(self) -> bool:
        return bool(self._thread is not None and self._thread.is_alive())

    def start(self) -> tuple[bool, str]:
        if self._reader is None and os.name != "nt":
            return False, "Double-Space watcher is only available on Windows."
        if self.is_running:
            return True, ""
        read_fn = self._reader or make_windows_space_reader()
        self._stop_ev.clear()

        def _loop() -> None:
            taps = DoubleTap()
            while not self._stop_ev.is_set():
                try:
                    pressed, count, mods = read_fn()
                    hit = taps.sample(pressed=pressed, count=count, modifiers=mods, now_ms=time.monotonic() * 1000.0)
                    if hit == "double":
                        self._on_double()
                    elif hit == "single" and self._on_single is not None:
                        self._on_single()
                except Exception:
                    pass
                self._stop_ev.wait(self._poll_s)

        self._thread = threading.Thread(target=_loop, name="aero-double-space", daemon=True)
        self._thread.start()
        return True, ""

    def stop(self) -> None:
        self._stop_ev.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
