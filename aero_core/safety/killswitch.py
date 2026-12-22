"""Kill switch: Esc twice within 1 s stops everything. Pure logic + flag."""

from __future__ import annotations

import threading


class KillSwitch:
    def __init__(self, window_s: float = 1.0):
        self.window_s = window_s
        self._lock = threading.Lock()
        self._last_esc: float | None = None
        self._stopped = threading.Event()
        self.reason: str | None = None

    def on_escape(self, t: float) -> bool:
        """Feed an Esc key-down at time t (seconds). True if this triggers the stop."""
        with self._lock:
            if self._last_esc is not None and 0 <= t - self._last_esc <= self.window_s:
                if not self._stopped.is_set():
                    self.reason = "Esc pressed twice"
                    self._stopped.set()
                self._last_esc = None
                return True
            self._last_esc = t
            return False

    def trigger(self, reason: str) -> None:
        with self._lock:
            if not self._stopped.is_set():
                self.reason = reason
                self._stopped.set()

    def reset(self) -> None:
        """Clear kill-switch stop state and double-Esc tracking cleanly."""
        with self._lock:
            self._stopped.clear()
            self.reason = None
            self._last_esc = None

    @property
    def stopped(self) -> bool:
        with self._lock:
            return self._stopped.is_set()
