"""Unified conversation & pending-task context store for Aero voice and CLI.

Consolidates loose pending dicts (clarify, paused clarify, confirm, send,
followup, tab choice) plus recent entity references (app, player, folder, file,
search, job shortlist) with TTL expiration and secret-safe snapshots.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ConversationContext:
    """Mutable per-session state shared between router and runner."""

    last_app: str = ""
    last_player: str = ""
    last_folder: str = ""
    last_file: str = ""
    last_url: str = ""
    last_search: dict[str, Any] = field(default_factory=dict)
    last_shortlist: list[dict[str, Any]] = field(default_factory=list)
    active_project: str = ""
    active_mission_id: str = ""
    last_clarify_slot: str = ""

    pending_send: dict[str, Any] | None = None
    pending_confirm: dict[str, Any] | None = None
    pending_followup: dict[str, Any] | None = None
    pending_clarify: dict[str, Any] | None = None
    paused_clarify: dict[str, Any] | None = None
    pending_tab_choice: dict[str, Any] | None = None

    def clear_pending(self, *, include_paused: bool = True) -> None:
        self.pending_send = None
        self.pending_confirm = None
        self.pending_followup = None
        self.pending_clarify = None
        self.pending_tab_choice = None
        self.last_clarify_slot = ""
        if include_paused:
            self.paused_clarify = None

    def expire(self, now: float | None = None, *, paused_ttl_s: float = 300.0) -> list[str]:
        """Drop expired pending entries and return names of expired buckets."""
        ts = time.monotonic() if now is None else float(now)
        expired: list[str] = []
        for attr in ("pending_send", "pending_confirm", "pending_followup", "pending_clarify", "pending_tab_choice"):
            cur = getattr(self, attr)
            if cur is not None and ts > float(cur.get("expires", 0.0)):
                setattr(self, attr, None)
                expired.append(attr)
        if self.paused_clarify is not None and (ts - float(self.paused_clarify.get("paused_at", 0.0))) > paused_ttl_s:
            self.paused_clarify = None
            expired.append("paused_clarify")
        return expired

    def pause_clarify(self, entry: dict[str, Any], *, now: float | None = None) -> None:
        """Preserve an active clarification cleanly when a standalone command interrupts it."""
        ts = time.monotonic() if now is None else float(now)
        self.paused_clarify = {**entry, "paused_at": ts}
        self.pending_clarify = None

    def resume_paused_clarify(self, *, now: float | None = None, extra_ttl_s: float = 30.0) -> dict[str, Any] | None:
        """Restore a paused clarification with a fresh expiry window, if present."""
        if self.paused_clarify is None:
            return None
        ts = time.monotonic() if now is None else float(now)
        restored = {**self.paused_clarify, "expires": ts + extra_ttl_s}
        self.paused_clarify = None
        self.pending_clarify = restored
        return restored

    def set_shortlist(self, items: list[dict[str, Any]], *, query: str = "", location: str = "", platforms: list[str] | None = None) -> None:
        self.last_shortlist = [dict(x) for x in items if isinstance(x, dict)]
        self.last_search = {
            "kind": "job_search",
            "query": query,
            "location": location,
            "platforms": list(platforms or []),
        }

    def snapshot(self) -> dict[str, Any]:
        """Return lightweight, secret-free context snapshot for RoutingEnvelope / debug."""
        return {
            "last_app": self.last_app,
            "last_player": self.last_player,
            "last_folder": self.last_folder,
            "last_file": self.last_file,
            "last_url": self.last_url,
            "last_search": dict(self.last_search) if self.last_search else {},
            "shortlist_count": len(self.last_shortlist),
            "active_project": self.active_project,
            "active_mission_id": self.active_mission_id,
            "has_pending_clarify": self.pending_clarify is not None,
            "has_paused_clarify": self.paused_clarify is not None,
        }
