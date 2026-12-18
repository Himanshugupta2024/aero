"""Offline in-process timers and Windows Task Scheduler (schtasks.exe) manager."""

from __future__ import annotations

import re
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

_TASK_PREFIX = "Aero_"
_CREATION_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)


@dataclass(slots=True)
class ActiveTimer:
    timer_id: str
    seconds: int
    message: str
    handle: threading.Timer
    fire_at: float = 0.0


def parse_hhmm(raw: str) -> str | None:
    """Normalize '9am', '9:30 pm', '08:15', '21:00' into 24h 'HH:MM', or None."""
    s = (raw or "").strip().lower()
    m = re.match(r"^(\d{1,2})(?::(\d{2}))?\s*(am|pm)?$", s)
    if not m:
        return None
    hh = int(m.group(1))
    mm = int(m.group(2) or "0")
    mer = m.group(3)
    if mm < 0 or mm > 59:
        return None
    if mer:
        if hh < 1 or hh > 12:
            return None
        if mer == "am":
            hh = 0 if hh == 12 else hh
        else:
            hh = 12 if hh == 12 else hh + 12
    elif hh < 0 or hh > 23:
        return None
    return f"{hh:02d}:{mm:02d}"


def _sanitize_slug(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", (text or "task").strip()).strip("_")
    return (slug or "task")[:28]


class ScheduleManager:
    """Coordinates spoken in-process reminders and persistent daily Windows schtasks."""

    def __init__(
        self,
        on_reminder: Callable[[str], None] | None = None,
        *,
        memory: Any = None,
    ) -> None:
        self.on_reminder = on_reminder
        self.memory = memory
        self._lock = threading.Lock()
        self._timers: dict[str, ActiveTimer] = {}

    def _arm_timer(self, tid: str, delay_s: float, seconds: int, message: str, fire_at: float) -> ActiveTimer:
        def _fire() -> None:
            with self._lock:
                self._timers.pop(tid, None)
            if self.memory is not None:
                try:
                    self.memory.delete_timer(tid)
                except Exception:
                    pass
            if self.on_reminder is not None:
                try:
                    self.on_reminder(message)
                except Exception:
                    pass

        t = threading.Timer(max(0.05, float(delay_s)), _fire)
        t.daemon = True
        entry = ActiveTimer(timer_id=tid, seconds=seconds, message=message, handle=t, fire_at=float(fire_at))
        with self._lock:
            self._timers[tid] = entry
        t.start()
        return entry

    def set_timer(self, seconds: int, message: str = "Time's up!") -> ActiveTimer:
        secs = max(1, min(86400, int(seconds)))
        msg = (message or "Time's up!").strip()
        tid = uuid.uuid4().hex[:6]
        fire_at = time.time() + float(secs)
        if self.memory is not None:
            try:
                self.memory.save_timer(tid, fire_at, secs, msg)
            except Exception:
                pass
        return self._arm_timer(tid, float(secs), secs, msg, fire_at)

    def restore_timers(self, *, grace_s: float = 300.0) -> int:
        """Re-arm persisted timers from memory.sqlite; fire recently overdue ones or drop stale rows."""
        if self.memory is None:
            return 0
        try:
            rows = list(self.memory.list_timers())
        except Exception:
            return 0
        now = time.time()
        restored = 0
        for tid, fire_at, secs, msg in rows:
            with self._lock:
                if tid in self._timers:
                    continue
            rem = float(fire_at) - now
            if rem > 0.0:
                self._arm_timer(tid, rem, int(secs), msg, float(fire_at))
                restored += 1
            elif abs(rem) <= float(grace_s):
                try:
                    self.memory.delete_timer(tid)
                except Exception:
                    pass
                if self.on_reminder is not None:
                    try:
                        self.on_reminder(f"[Missed reminder] {msg}")
                    except Exception:
                        pass
                restored += 1
            else:
                try:
                    self.memory.delete_timer(tid)
                except Exception:
                    pass
        return restored

    def list_timers(self) -> list[ActiveTimer]:
        with self._lock:
            return list(self._timers.values())

    def clear_timers(self, *, persist: bool = False) -> int:
        """Cancel in-memory timer threads; only delete persisted SQLite rows when persist=True."""
        with self._lock:
            items = list(self._timers.values())
            self._timers.clear()
        for item in items:
            item.handle.cancel()
            if persist and self.memory is not None:
                try:
                    self.memory.delete_timer(item.timer_id)
                except Exception:
                    pass
        return len(items)

    def create_daily_task(self, time_hhmm: str, task_cmd: str) -> tuple[bool, str]:
        """Register a safe Aero_* daily scheduled task running runner.py --text."""
        hhmm = parse_hhmm(time_hhmm)
        if not hhmm:
            return False, f"Invalid time '{time_hhmm}'. Use HH:MM or 9am/9:30pm."
        clean_cmd = " ".join((task_cmd or "").split()).strip()
        if not clean_cmd:
            return False, "Missing command to schedule."
        # Reject shell metacharacters so Task Scheduler cannot interpret command chaining or env expansion.
        if any(ch in clean_cmd for ch in '\r\n&|<>^%;"'):
            return False, f"Unsafe characters in scheduled command: '{clean_cmd}'."
        # Validate command with local IntentRouter before registering in Windows Task Scheduler.
        from .router import IntentRouter

        blocked_kinds = {"control", "schedule", "vision_task", "goal_task", "send_message", "hotkey", "click_target"}
        intents = IntentRouter().route(clean_cmd)
        if not intents or any(i.confirm or i.kind in blocked_kinds for i in intents):
            return False, f"Only safe deterministic tasks can be scheduled automatically (got '{clean_cmd}')."

        task_name = f"{_TASK_PREFIX}{_sanitize_slug(clean_cmd)}_{hhmm.replace(':', '')}"
        runner_py = str(Path(__file__).resolve().parent / "runner.py")
        tr = f'"{sys.executable}" "{runner_py}" --no-overlay --text "{clean_cmd}"'
        res = subprocess.run(
            ["schtasks", "/Create", "/SC", "DAILY", "/TN", task_name, "/ST", hhmm, "/TR", tr, "/F"],
            capture_output=True,
            text=True,
            timeout=8,
            creationflags=_CREATION_FLAGS,
        )
        if res.returncode != 0:
            err = (res.stderr or res.stdout or "schtasks error").strip()
            return False, f"Could not schedule '{clean_cmd}': {err}"
        return True, f"Scheduled daily at {hhmm}: '{clean_cmd}' ({task_name})"

    def list_daily_tasks(self) -> list[str]:
        res = subprocess.run(
            ["schtasks", "/Query", "/FO", "LIST"],
            capture_output=True,
            text=True,
            timeout=8,
            creationflags=_CREATION_FLAGS,
        )
        if res.returncode != 0:
            return []
        found: list[str] = []
        for line in res.stdout.splitlines():
            if line.lower().startswith("taskname:"):
                name = line.split(":", 1)[1].strip().lstrip("\\")
                if name.startswith(_TASK_PREFIX):
                    found.append(name)
        return found

    def delete_daily_task(self, name_or_all: str) -> tuple[bool, str]:
        raw = (name_or_all or "").strip()
        existing = self.list_daily_tasks()
        if not existing:
            return False, "No Aero scheduled tasks found."
        if raw.lower() in {"all", "*"}:
            removed = 0
            for tn in existing:
                r = subprocess.run(
                    ["schtasks", "/Delete", "/TN", tn, "/F"],
                    capture_output=True,
                    text=True,
                    timeout=8,
                    creationflags=_CREATION_FLAGS,
                )
                if r.returncode == 0:
                    removed += 1
            return removed > 0, f"Deleted {removed} scheduled task(s)."

        low = raw.lower()
        matches = [t for t in existing if low in t.lower()]
        if not matches:
            return False, f"No schedule matching '{raw}'."
        target = matches[0]
        r = subprocess.run(
            ["schtasks", "/Delete", "/TN", target, "/F"],
            capture_output=True,
            text=True,
            timeout=8,
            creationflags=_CREATION_FLAGS,
        )
        if r.returncode != 0:
            return False, (r.stderr or r.stdout or "Delete failed").strip()
        return True, f"Deleted schedule '{target}'."
