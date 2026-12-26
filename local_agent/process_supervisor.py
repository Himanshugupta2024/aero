"""Aero 3.1 Wave 2 — Lightweight ProcessSupervisor & atomic PID/heartbeat registry.

Safety guarantees:
- Tracks ONLY Aero-owned managed roles (`command_center`, `floating_bar`, `voice_standby`, `mission_worker`).
- NEVER kills arbitrary or unrelated user processes.
- Preserves existing `SingleInstanceLock` (`Local\\AeroDesktopApp_v1`) and `runner.acquire_voice_mutex()`.
- Enforces bounded exponential restart backoff so crash loops enter an honest `degraded` state.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable

from .brain import DEFAULT_HOME_DIR, scrub_secrets

DEFAULT_REGISTRY_PATH = DEFAULT_HOME_DIR / "state" / "process_registry.json"
MANAGED_ROLES: frozenset[str] = frozenset({
    "command_center",
    "floating_bar",
    "voice_standby",
    "mission_worker",
})


def _default_pid_alive(pid: int) -> bool:
    """Read-only check whether a process ID currently exists (never signals or kills)."""
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes

            k32 = ctypes.windll.kernel32
            handle = k32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
            if not handle:
                return False
            try:
                exit_code = ctypes.c_ulong(0)
                if k32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return int(exit_code.value) == 259  # STILL_ACTIVE
                return True
            finally:
                k32.CloseHandle(handle)
        except Exception:
            return False
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


class ProcessSupervisor:
    """Atomic PID/heartbeat tracker with orphan pruning and bounded restart backoff."""

    def __init__(
        self,
        *,
        registry_path: Path | None = None,
        stale_after_s: float = 30.0,
        max_restarts: int = 3,
        base_backoff_s: float = 1.0,
        max_backoff_s: float = 30.0,
        reset_after_s: float = 60.0,
        pid_alive_fn: Callable[[int], bool] = _default_pid_alive,
        clock_fn: Callable[[], float] = time.time,
    ) -> None:
        self.registry_path = Path(registry_path) if registry_path is not None else DEFAULT_REGISTRY_PATH
        self.stale_after_s = max(1.0, float(stale_after_s))
        self.max_restarts = max(0, int(max_restarts))
        self.base_backoff_s = max(0.1, float(base_backoff_s))
        self.max_backoff_s = max(self.base_backoff_s, float(max_backoff_s))
        self.reset_after_s = max(1.0, float(reset_after_s))
        self._pid_alive = pid_alive_fn
        self._clock = clock_fn
        self._lock = threading.Lock()
        self._entries: dict[str, dict[str, Any]] = self._load_unlocked()

    def _load_unlocked(self) -> dict[str, dict[str, Any]]:
        try:
            if not self.registry_path.is_file():
                return {}
            data = json.loads(self.registry_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("processes"), dict):
                return {str(k): dict(v) for k, v in data["processes"].items() if isinstance(v, dict)}
        except Exception:
            pass
        return {}

    def _save_unlocked(self) -> None:
        try:
            self.registry_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {"updated_ts": round(self._clock(), 3), "processes": self._entries}
            raw = scrub_secrets(json.dumps(payload, ensure_ascii=False, indent=2))
            tmp = self.registry_path.with_suffix(f".tmp.{os.getpid()}")
            tmp.write_text(raw, encoding="utf-8")
            tmp.replace(self.registry_path)
        except Exception:
            pass

    def _validate_role(self, role: str) -> str:
        rk = (role or "").strip().lower()
        if rk not in MANAGED_ROLES:
            raise ValueError(f"Unsupported managed role '{role}'. Expected one of: {sorted(MANAGED_ROLES)}")
        return rk

    def register(self, role: str, pid: int, *, meta: dict[str, Any] | None = None) -> dict[str, Any]:
        rk = self._validate_role(role)
        now = round(self._clock(), 3)
        with self._lock:
            prev = self._entries.get(rk) or {}
            # Reset restart counter if the previous run stayed healthy past reset_after_s.
            restarts = int(prev.get("restarts") or 0)
            last_fail = float(prev.get("last_failure_ts") or 0.0)
            if last_fail and (now - last_fail) >= self.reset_after_s:
                restarts = 0
            rec: dict[str, Any] = {
                "role": rk,
                "pid": int(pid),
                "status": "running",
                "started_ts": now,
                "heartbeat_ts": now,
                "restarts": restarts,
                "next_restart_ts": 0.0,
                "last_failure_ts": last_fail,
                "last_error": "",
                "meta": {str(k): str(v)[:80] for k, v in (meta or {}).items()},
            }
            self._entries[rk] = rec
            self._save_unlocked()
            return dict(rec)

    def heartbeat(self, role: str, *, pid: int | None = None) -> dict[str, Any] | None:
        rk = self._validate_role(role)
        now = round(self._clock(), 3)
        with self._lock:
            rec = self._entries.get(rk)
            if rec is None:
                return None
            if pid is not None:
                rec["pid"] = int(pid)
            rec["heartbeat_ts"] = now
            rec["status"] = "running"
            if float(rec.get("last_failure_ts") or 0.0) and (now - float(rec["started_ts"])) >= self.reset_after_s:
                rec["restarts"] = 0
            self._save_unlocked()
            return dict(rec)

    def mark_stopped(self, role: str, *, reason: str = "clean_stop") -> dict[str, Any] | None:
        rk = self._validate_role(role)
        now = round(self._clock(), 3)
        with self._lock:
            rec = self._entries.get(rk)
            if rec is None:
                return None
            rec["status"] = "stopped"
            rec["pid"] = 0
            rec["heartbeat_ts"] = now
            rec["last_error"] = "" if reason == "clean_stop" else scrub_secrets(reason)[:160]
            self._save_unlocked()
            return dict(rec)

    def record_failure(self, role: str, error: str) -> dict[str, Any]:
        """Record worker crash and compute bounded exponential restart backoff (or degraded)."""
        rk = self._validate_role(role)
        now = round(self._clock(), 3)
        with self._lock:
            rec = self._entries.get(rk) or {"role": rk, "started_ts": now, "restarts": 0, "meta": {}}
            restarts = int(rec.get("restarts") or 0) + 1
            rec["pid"] = 0
            rec["restarts"] = restarts
            rec["last_failure_ts"] = now
            rec["heartbeat_ts"] = now
            rec["last_error"] = scrub_secrets(str(error or "unexpected_exit"))[:180]
            if restarts > self.max_restarts:
                rec["status"] = "degraded"
                rec["next_restart_ts"] = 0.0
            else:
                backoff = min(self.max_backoff_s, self.base_backoff_s * (2 ** (restarts - 1)))
                rec["status"] = "backoff"
                rec["next_restart_ts"] = round(now + backoff, 3)
            self._entries[rk] = rec
            self._save_unlocked()
            return dict(rec)

    def can_restart(self, role: str) -> tuple[bool, float, str]:
        """Return (allowed, wait_seconds, reason) without killing or spawning anything."""
        rk = self._validate_role(role)
        now = self._clock()
        with self._lock:
            rec = self._entries.get(rk)
            if rec is None:
                return True, 0.0, "not_started"
            status = str(rec.get("status") or "")
            if status == "running" and self._pid_alive(int(rec.get("pid") or 0)):
                return False, 0.0, "already_running"
            if status == "degraded" or int(rec.get("restarts") or 0) > self.max_restarts:
                return False, 0.0, "restart_limit_reached"
            nxt = float(rec.get("next_restart_ts") or 0.0)
            if nxt > now:
                return False, round(nxt - now, 3), "backoff_active"
            return True, 0.0, "ready"

    def inspect_all(self, *, prune_orphans: bool = False) -> dict[str, Any]:
        """Audit every registered Aero role for dead PIDs or stale heartbeats (read-only on OS)."""
        now = self._clock()
        orphans: list[str] = []
        stale: list[str] = []
        snapshot: dict[str, dict[str, Any]] = {}
        with self._lock:
            for rk, rec in list(self._entries.items()):
                pid = int(rec.get("pid") or 0)
                st = str(rec.get("status") or "unknown")
                hb = float(rec.get("heartbeat_ts") or 0.0)
                alive = self._pid_alive(pid) if pid > 0 else False
                if st == "running" and not alive:
                    orphans.append(rk)
                    if prune_orphans:
                        rec["status"] = "orphaned"
                        rec["pid"] = 0
                        rec["last_error"] = "pid_not_alive"
                elif st == "running" and hb and (now - hb) > self.stale_after_s:
                    stale.append(rk)
                snapshot[rk] = {**dict(rec), "alive": alive, "heartbeat_age_s": round(max(0.0, now - hb), 1) if hb else None}
            if prune_orphans and orphans:
                self._save_unlocked()
        return {
            "registry_path": str(self.registry_path),
            "roles": snapshot,
            "orphans": orphans,
            "stale": stale,
            "healthy": (len(orphans) == 0) and (len(stale) == 0),
        }
