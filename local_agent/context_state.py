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
class ActiveTaskContext:
    """Short-lived, expiring active task context for multi-turn follow-up resolution."""

    task_id: str
    previous_request: str
    resolved_intent: str
    active_app: str = ""
    target_query: str = ""
    last_verified_target: str = ""
    last_action_status: str = ""
    last_action_result: str = ""
    recent_ui_evidence: tuple[str, ...] = ()
    pending_clarification: str = ""
    created_at_mono: float = 0.0
    expires_at_mono: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
    conversation_id: str = ""
    original_request: str = ""
    resolved_application: str = ""
    resolved_target: str = ""
    missing_slots: tuple[str, ...] = ()
    last_transcript: str = ""
    pending_actions: tuple[dict[str, Any], ...] = ()

    def is_expired(self, now: float | None = None) -> bool:
        ts = time.monotonic() if now is None else float(now)
        return self.expires_at_mono > 0.0 and ts > self.expires_at_mono

    def to_dict(self) -> dict[str, Any]:
        out = {
            "task_id": self.task_id,
            "previous_request": self.previous_request[:120],
            "resolved_intent": self.resolved_intent,
            "active_app": self.active_app,
            "target_query": self.target_query[:100],
            "last_verified_target": self.last_verified_target[:100],
            "last_action_status": self.last_action_status,
            "last_action_result": self.last_action_result[:160],
            "recent_ui_evidence": list(self.recent_ui_evidence[:6]),
            "pending_clarification": self.pending_clarification[:140],
        }
        if self.conversation_id:
            out["conversation_id"] = self.conversation_id
        if self.resolved_application:
            out["resolved_application"] = self.resolved_application
        if self.resolved_target:
            out["resolved_target"] = self.resolved_target
        if self.missing_slots:
            out["missing_slots"] = list(self.missing_slots)
        if self.pending_actions:
            out["pending_actions"] = list(self.pending_actions[:6])
        return out


def build_pending_clarify_task(
    *,
    conversation_id: str,
    task_id: str,
    original_request: str,
    question: str,
    slot: str,
    lang: str = "en",
    resolved_application: str = "",
    resolved_target: str = "",
    missing_slots: list[str] | tuple[str, ...] | None = None,
    last_transcript: str = "",
    pending_actions: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None = None,
    ttl_s: float = 35.0,
    now: float | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a backward-compatible pending_clarify dict carrying full Phase 11 task state."""
    ts = time.monotonic() if now is None else float(now)
    exp = ts + max(5.0, float(ttl_s))
    slots = [str(s) for s in (missing_slots or ([slot] if slot else [])) if str(s).strip()]
    entry: dict[str, Any] = {
        "conversation_id": str(conversation_id or "default")[:48],
        "task_id": str(task_id or "task-0")[:48],
        "origin_turn_id": str(task_id or "task-0")[:48],
        "original_text": str(original_request or "")[:240],
        "original_request": str(original_request or "")[:240],
        "resolved_application": str(resolved_application or "").strip()[:64],
        "resolved_target": str(resolved_target or "").strip()[:160],
        "missing_slots": slots,
        "slot": str(slot or (slots[0] if slots else "detail")),
        "question": str(question or "")[:240],
        "clarification_question": str(question or "")[:240],
        "last_transcript": str(last_transcript or original_request or "")[:240],
        "created_at": ts,
        "creation_time": ts,
        "expires": exp,
        "expiration_time": exp,
        "pending_actions": [dict(a) for a in list(pending_actions or [])[:6] if isinstance(a, dict)],
        "lang": lang if lang in {"hi", "hinglish", "en"} else "en",
    }
    if extra:
        entry.update(extra)
    return entry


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
    last_result_items: list[dict[str, Any]] = field(default_factory=list)
    last_result_app: str = ""
    last_result_expires_mono: float = 0.0
    active_project: str = ""
    active_mission_id: str = ""
    last_clarify_slot: str = ""
    active_task: ActiveTaskContext | None = None
    recent_verified_actions: list[dict[str, Any]] = field(default_factory=list)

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
        if self.active_task is not None and self.active_task.is_expired(ts):
            self.active_task = None
            expired.append("active_task")
        if self.last_result_items and self.last_result_expires_mono > 0.0 and ts > self.last_result_expires_mono:
            self.last_result_items = []
            self.last_result_app = ""
            self.last_result_expires_mono = 0.0
            expired.append("last_result_items")
        return expired

    def set_active_task(
        self,
        *,
        task_id: str,
        previous_request: str,
        resolved_intent: str,
        active_app: str = "",
        target_query: str = "",
        last_verified_target: str = "",
        last_action_status: str = "",
        last_action_result: str = "",
        recent_ui_evidence: tuple[str, ...] | list[str] = (),
        pending_clarification: str = "",
        ttl_s: float = 120.0,
        now: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ActiveTaskContext:
        ts = time.monotonic() if now is None else float(now)
        ev_tuple = tuple(str(x)[:80] for x in list(recent_ui_evidence)[:6] if str(x).strip())
        ctx = ActiveTaskContext(
            task_id=str(task_id or "task-0")[:40],
            previous_request=str(previous_request or "")[:160],
            resolved_intent=str(resolved_intent or "")[:64],
            active_app=str(active_app or "").strip().lower()[:40],
            target_query=str(target_query or "")[:120],
            last_verified_target=str(last_verified_target or "")[:120],
            last_action_status=str(last_action_status or "")[:40],
            last_action_result=str(last_action_result or "")[:200],
            recent_ui_evidence=ev_tuple,
            pending_clarification=str(pending_clarification or "")[:180],
            created_at_mono=ts,
            expires_at_mono=ts + max(5.0, float(ttl_s)),
            metadata=dict(metadata or {}),
        )
        self.active_task = ctx
        return ctx

    def get_active_task(self, *, now: float | None = None) -> ActiveTaskContext | None:
        if self.active_task is None:
            return None
        if self.active_task.is_expired(now):
            self.active_task = None
            return None
        return self.active_task

    def clear_active_task(self) -> None:
        self.active_task = None

    def set_result_items(
        self,
        items: list[dict[str, Any]],
        *,
        app: str = "",
        ttl_s: float = 120.0,
        now: float | None = None,
    ) -> None:
        ts = time.monotonic() if now is None else float(now)
        self.last_result_items = [dict(x) for x in items[:20] if isinstance(x, dict)]
        self.last_result_app = str(app or "").strip().lower()[:40]
        self.last_result_expires_mono = ts + max(5.0, float(ttl_s))

    def record_verified_action(
        self,
        *,
        app: str,
        action: str,
        target: str,
        outcome_status: str,
        detail: str = "",
        verified: bool = False,
        now: float | None = None,
    ) -> None:
        ts = time.monotonic() if now is None else float(now)
        entry = {
            "app": str(app or "")[:40],
            "action": str(action or "")[:48],
            "target": str(target or "")[:100],
            "outcome_status": str(outcome_status or "UNKNOWN")[:32],
            "detail": str(detail or "")[:160],
            "verified": bool(verified),
            "ts_mono": round(ts, 3),
        }
        self.recent_verified_actions.append(entry)
        if len(self.recent_verified_actions) > 12:
            self.recent_verified_actions = self.recent_verified_actions[-12:]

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
            "active_task": self.active_task.to_dict() if self.active_task is not None else None,
            "recent_verified_actions_count": len(self.recent_verified_actions),
            "result_items_count": len(self.last_result_items),
        }
