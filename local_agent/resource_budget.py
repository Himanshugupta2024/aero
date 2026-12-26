"""Aero 3.1 Wave 5 — Centralized Lease-Based ResourceBudget.

Coordinates local model processes, capture/perception workers, and background mission workers
against Aero's existing ResourceManager pressure telemetry. Never kills unrelated user processes.
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable

from . import resources

BUDGET_LIMITS: dict[str, dict[str, int]] = {
    "normal": {"local_model": 1, "capture_perception": 2, "mission_worker": 3},
    "constrained": {"local_model": 0, "capture_perception": 1, "mission_worker": 1},
    "critical": {"local_model": 0, "capture_perception": 0, "mission_worker": 1},
}


@dataclass(slots=True)
class ResourceLease:
    lease_id: str
    kind: str
    owner: str
    heavy: bool
    acquired_mono: float
    expires_mono: float


class ResourceBudget:
    """Thread-safe, TTL-expiring shared worker budget backed by resources.assess_resource_pressure()."""

    def __init__(
        self,
        *,
        pressure_fn: Callable[[], dict[str, Any]] = resources.assess_resource_pressure,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._pressure_fn = pressure_fn
        self._clock = clock_fn
        self._lock = threading.Lock()
        self._leases: dict[str, ResourceLease] = {}

    def _prune_unlocked(self, now: float) -> None:
        expired = [lid for lid, l in self._leases.items() if now >= l.expires_mono]
        for lid in expired:
            self._leases.pop(lid, None)

    def _counts_unlocked(self) -> dict[str, int]:
        out = {"local_model": 0, "capture_perception": 0, "mission_worker": 0}
        for l in self._leases.values():
            out[l.kind] = out.get(l.kind, 0) + 1
        return out

    def acquire(
        self,
        kind: str,
        owner: str,
        *,
        ttl_s: float = 60.0,
        heavy: bool = False,
    ) -> dict[str, Any]:
        """Request one bounded lease; fails closed when RAM/commit/CPU pressure forbids it."""
        k = (kind or "").strip().lower()
        if k not in BUDGET_LIMITS["normal"]:
            return {"ok": False, "lease_id": "", "reason": f"unknown_resource_kind:{k}"}
        pr = dict(self._pressure_fn() or {})
        lvl = str(pr.get("level") or "normal").strip().lower()
        if lvl not in BUDGET_LIMITS:
            lvl = "constrained"
        limits = BUDGET_LIMITS[lvl]
        now = self._clock()
        with self._lock:
            self._prune_unlocked(now)
            counts = self._counts_unlocked()
            if heavy and lvl in {"constrained", "critical"}:
                return {"ok": False, "lease_id": "", "reason": f"heavy_blocked:{lvl}", "pressure_level": lvl, "active": counts}
            limit = int(limits.get(k, 0))
            if counts.get(k, 0) >= limit:
                why = f"pressure_limit:{lvl}:{k}={counts.get(k, 0)}/{limit}"
                return {"ok": False, "lease_id": "", "reason": why, "pressure_level": lvl, "active": counts}
            lid = f"rl-{uuid.uuid4().hex[:8]}"
            self._leases[lid] = ResourceLease(
                lease_id=lid,
                kind=k,
                owner=str(owner or "unknown")[:64],
                heavy=bool(heavy),
                acquired_mono=now,
                expires_mono=now + max(1.0, float(ttl_s)),
            )
            counts = self._counts_unlocked()
            return {"ok": True, "lease_id": lid, "reason": "granted", "pressure_level": lvl, "limit": limit, "active": counts}

    def release(self, lease_id: str) -> bool:
        with self._lock:
            return self._leases.pop(str(lease_id or ""), None) is not None

    def snapshot(self) -> dict[str, Any]:
        pr = dict(self._pressure_fn() or {})
        lvl = str(pr.get("level") or "normal").strip().lower()
        now = self._clock()
        with self._lock:
            self._prune_unlocked(now)
            counts = self._counts_unlocked()
        return {
            "pressure_level": lvl,
            "limits": dict(BUDGET_LIMITS.get(lvl, BUDGET_LIMITS["constrained"])),
            "active": counts,
            "reasons": list(pr.get("reasons") or []),
            "active_model_procs": list(pr.get("active_model_procs") or []),
        }


_SHARED_BUDGET = ResourceBudget()


def get_shared_resource_budget() -> ResourceBudget:
    return _SHARED_BUDGET
