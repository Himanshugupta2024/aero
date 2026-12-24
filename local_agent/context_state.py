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


# ---- Shared Persistent Conversation Context Manager (cross-interface) ----

TASK_LIFECYCLE_EVENTS = (
    "task_created",
    "task_updated",
    "task_paused",
    "task_resumed",
    "task_completed",
    "task_cancelled",
    "task_expired",
)
TERMINAL_TASK_STATUSES = frozenset({"completed", "cancelled", "expired"})
DEFAULT_CONTEXT_PATH_NAME = "conversation_context.json"
DEFAULT_TASK_TTL_S = 600.0


def default_conversation_context_path() -> Any:
    from .brain import DEFAULT_HOME_DIR

    return DEFAULT_HOME_DIR / DEFAULT_CONTEXT_PATH_NAME


class ConversationContextManager:
    """Shared structured task & entity context store used across Voice, PTT, CLI, Bar, Dashboard & Missions.

    Stores strictly bounded, secret-scrubbed structured state (never full chat logs, never secrets/OTPs).
    Isolates records cleanly by `conversation_id` and `session_id`.
    """

    def __init__(
        self,
        *,
        path: Any = None,
        conversation_id: str = "default",
        session_id: str = "shared",
        ttl_s: float = DEFAULT_TASK_TTL_S,
    ) -> None:
        from pathlib import Path as _Path

        self.path = _Path(path) if path is not None else default_conversation_context_path()
        self.conversation_id = str(conversation_id or "default")[:48]
        self.session_id = str(session_id or "shared")[:48]
        self.ttl_s = max(5.0, float(ttl_s))
        self._state: dict[str, Any] = self._empty_state()
        self.load()

    def _scope_key(self) -> str:
        return f"{self.session_id}::{self.conversation_id}"

    def _empty_state(self) -> dict[str, Any]:
        return {
            "conversation_id": self.conversation_id,
            "session_id": self.session_id,
            "active_task_id": "",
            "previous_user_intent": "",
            "previous_assistant_action": "",
            "active_task_type": "",
            "task_parameters": {},
            "entities": {},
            "unresolved_slots": [],
            "task_status": "idle",
            "last_interaction_timestamp": 0.0,
            "expires_at_ts": 0.0,
            "pending_confirmation": None,
            "tasks": {},
            "window_contexts": {},
            "lifecycle_log": [],
        }

    def _scrub(self, val: Any) -> Any:
        from .brain import scrub_secrets

        if isinstance(val, str):
            return scrub_secrets(val)[:240]
        if isinstance(val, list):
            return [self._scrub(x) for x in val[:20]]
        if isinstance(val, dict):
            out: dict[str, Any] = {}
            for k, v in list(val.items())[:24]:
                kl = str(k).lower()
                if any(s in kl for s in ("password", "otp", "token", "secret", "api_key", "cookie")):
                    continue
                out[str(k)[:48]] = self._scrub(v)
            return out
        return val

    def _read_store(self) -> dict[str, Any]:
        import json as _json

        try:
            if not self.path.is_file():
                return {}
            raw = _json.loads(self.path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else {}
        except Exception:
            return {}

    def _write_store(self, data: dict[str, Any]) -> bool:
        import json as _json
        import os as _os
        import tempfile as _tf

        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = _tf.mkstemp(prefix=".ctx_", suffix=".tmp", dir=str(self.path.parent))
            try:
                with _os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(_json.dumps(data, ensure_ascii=False, indent=2) + "\n")
                    fh.flush()
                _os.replace(tmp, self.path)
                return True
            except Exception:
                try:
                    _os.unlink(tmp)
                except OSError:
                    pass
                return False
        except Exception:
            return False

    def load(self) -> dict[str, Any]:
        root = self._read_store()
        scoped = (root.get("scopes") or {}).get(self._scope_key()) if isinstance(root.get("scopes"), dict) else None
        if isinstance(scoped, dict):
            self._state = {**self._empty_state(), **scoped}
        else:
            self._state = self._empty_state()
        return self._state

    def save(self) -> bool:
        root = self._read_store()
        scopes = dict(root.get("scopes") or {}) if isinstance(root.get("scopes"), dict) else {}
        scopes[self._scope_key()] = self._scrub(self._state)
        if len(scopes) > 16:
            oldest = sorted(scopes.keys(), key=lambda k: float((scopes[k] or {}).get("last_interaction_timestamp") or 0.0))[0]
            scopes.pop(oldest, None)
        return self._write_store({"version": 1, "scopes": scopes})

    def _log_event(self, event: str, task_id: str = "", *, now_ts: float | None = None) -> None:
        if event not in TASK_LIFECYCLE_EVENTS:
            return
        ts = time.time() if now_ts is None else float(now_ts)
        log = list(self._state.get("lifecycle_log") or [])
        log.append({"event": event, "task_id": task_id, "ts": round(ts, 3)})
        self._state["lifecycle_log"] = log[-20:]

    def expire_stale(self, *, now_ts: float | None = None) -> bool:
        self.load()
        ts = time.time() if now_ts is None else float(now_ts)
        changed = False
        tasks = dict(self._state.get("tasks") or {})
        for k, rec in list(tasks.items()):
            if isinstance(rec, dict) and rec.get("task_status") in {"active", "paused"}:
                r_exp = float(rec.get("expires_at_ts") or 0.0)
                if r_exp > 0.0 and ts > r_exp:
                    rec = dict(rec)
                    rec["task_status"] = "expired"
                    rec["pending_confirmation"] = None
                    tasks[k] = rec
                    changed = True
        if changed:
            self._state["tasks"] = tasks
        exp = float(self._state.get("expires_at_ts") or 0.0)
        if self._state.get("task_status") in {"active", "paused"} and exp > 0.0 and ts > exp:
            tid = str(self._state.get("active_task_id") or "")
            self._state["task_status"] = "expired"
            self._state["pending_confirmation"] = None
            if tid and isinstance(tasks.get(tid), dict):
                tasks[tid]["task_status"] = "expired"
                tasks[tid]["pending_confirmation"] = None
                self._state["tasks"] = tasks
            self._log_event("task_expired", tid, now_ts=ts)
            changed = True
        if changed:
            self.save()
        return changed

    def create_task(
        self,
        *,
        task_type: str,
        user_intent: str,
        assistant_action: str = "",
        task_parameters: dict[str, Any] | None = None,
        entities: dict[str, Any] | None = None,
        unresolved_slots: list[str] | None = None,
        pending_confirmation: dict[str, Any] | None = None,
        task_id: str = "",
        ttl_s: float | None = None,
        now_ts: float | None = None,
    ) -> str:
        import uuid as _uuid

        from .memory import is_sensitive_memory

        self.load()
        if is_sensitive_memory(user_intent, assistant_action):
            return ""
        ts = time.time() if now_ts is None else float(now_ts)
        tid = str(task_id or f"ctx-{_uuid.uuid4().hex[:8]}")[:40]
        new_type = str(task_type or "general")[:48]
        prev_type = str(self._state.get("active_task_type") or "")
        # Avoid leaking stale artifact entities into unrelated task types.
        if prev_type and prev_type == new_type and self._state.get("task_status") == "active":
            merged_entities = dict(self._state.get("entities") or {})
        else:
            merged_entities = {}
            prev_br = (self._state.get("entities") or {}).get("last_browser")
            if prev_br and new_type in {"job_search", "browser_session"} and self._state.get("task_status") == "active":
                merged_entities["last_browser"] = prev_br
        if entities:
            for k, v in entities.items():
                if v:
                    merged_entities[str(k)] = self._scrub(v)
        params = self._scrub(dict(task_parameters or {}))
        exp = round(ts + max(5.0, float(self.ttl_s if ttl_s is None else ttl_s)), 3)
        if pending_confirmation is not None and isinstance(pending_confirmation, dict) and not pending_confirmation.get("created_ts"):
            pending_confirmation = {**pending_confirmation, "created_ts": round(ts, 3)}
        task_rec = {
            "task_id": tid,
            "conversation_id": self.conversation_id,
            "session_id": self.session_id,
            "previous_user_intent": self._scrub(user_intent),
            "previous_assistant_action": self._scrub(assistant_action),
            "active_task_type": str(task_type or "general")[:48],
            "task_parameters": params,
            "entities": merged_entities,
            "unresolved_slots": [str(x)[:32] for x in (unresolved_slots or [])[:8]],
            "task_status": "active",
            "last_interaction_timestamp": round(ts, 3),
            "expires_at_ts": exp,
            "pending_confirmation": self._scrub(pending_confirmation) if pending_confirmation else None,
        }
        tasks = dict(self._state.get("tasks") or {})
        tasks[tid] = task_rec
        if len(tasks) > 8:
            oldest = sorted(tasks.keys(), key=lambda k: float((tasks[k] or {}).get("last_interaction_timestamp") or 0.0))[0]
            tasks.pop(oldest, None)
        self._state.update({
            "active_task_id": tid,
            "previous_user_intent": task_rec["previous_user_intent"],
            "previous_assistant_action": task_rec["previous_assistant_action"],
            "active_task_type": task_rec["active_task_type"],
            "task_parameters": params,
            "entities": merged_entities,
            "unresolved_slots": task_rec["unresolved_slots"],
            "task_status": "active",
            "last_interaction_timestamp": round(ts, 3),
            "expires_at_ts": exp,
            "pending_confirmation": task_rec["pending_confirmation"],
            "tasks": tasks,
        })
        self._log_event("task_created", tid, now_ts=ts)
        self.save()
        return tid

    def update_task(
        self,
        *,
        task_id: str = "",
        assistant_action: str = "",
        task_parameters: dict[str, Any] | None = None,
        entities: dict[str, Any] | None = None,
        unresolved_slots: list[str] | None = None,
        pending_confirmation: dict[str, Any] | None = None,
        now_ts: float | None = None,
    ) -> bool:
        self.load()
        active_id = str(self._state.get("active_task_id") or "")
        tid = task_id or active_id
        if not tid:
            return False
        tasks = dict(self._state.get("tasks") or {})
        rec = dict(tasks.get(tid)) if isinstance(tasks.get(tid), dict) else None
        is_primary = tid == active_id
        cur_status = str(self._state.get("task_status") if is_primary else ((rec or {}).get("task_status") or ""))
        if cur_status in TERMINAL_TASK_STATUSES or (not is_primary and rec is None):
            return False
        ts = time.time() if now_ts is None else float(now_ts)
        exp = round(ts + self.ttl_s, 3)
        if is_primary:
            if assistant_action:
                self._state["previous_assistant_action"] = self._scrub(assistant_action)
            if task_parameters:
                cur_p = dict(self._state.get("task_parameters") or {})
                cur_p.update(self._scrub(task_parameters))
                self._state["task_parameters"] = cur_p
            if entities:
                cur_e = dict(self._state.get("entities") or {})
                for k, v in entities.items():
                    if v:
                        cur_e[str(k)] = self._scrub(v)
                self._state["entities"] = cur_e
            if unresolved_slots is not None:
                self._state["unresolved_slots"] = [str(x)[:32] for x in unresolved_slots[:8]]
            if pending_confirmation is not None:
                _pc = dict(pending_confirmation) if isinstance(pending_confirmation, dict) else pending_confirmation
                if isinstance(_pc, dict) and not _pc.get("created_ts"):
                    _pc["created_ts"] = round(ts, 3)
                self._state["pending_confirmation"] = self._scrub(_pc)
            self._state["last_interaction_timestamp"] = round(ts, 3)
            self._state["expires_at_ts"] = exp
            if rec is not None:
                rec.update({
                    "previous_assistant_action": self._state["previous_assistant_action"],
                    "task_parameters": dict(self._state["task_parameters"]),
                    "entities": dict(self._state["entities"]),
                    "unresolved_slots": list(self._state["unresolved_slots"]),
                    "pending_confirmation": self._state["pending_confirmation"],
                    "task_status": "active",
                    "last_interaction_timestamp": round(ts, 3),
                    "expires_at_ts": exp,
                })
                tasks[tid] = rec
                self._state["tasks"] = tasks
        elif rec is not None:
            if assistant_action:
                rec["previous_assistant_action"] = self._scrub(assistant_action)
            if task_parameters:
                cur_p = dict(rec.get("task_parameters") or {})
                cur_p.update(self._scrub(task_parameters))
                rec["task_parameters"] = cur_p
            if entities:
                cur_e = dict(rec.get("entities") or {})
                for k, v in entities.items():
                    if v:
                        cur_e[str(k)] = self._scrub(v)
                rec["entities"] = cur_e
            if unresolved_slots is not None:
                rec["unresolved_slots"] = [str(x)[:32] for x in unresolved_slots[:8]]
            if pending_confirmation is not None:
                rec["pending_confirmation"] = self._scrub(pending_confirmation)
            rec["last_interaction_timestamp"] = round(ts, 3)
            rec["expires_at_ts"] = exp
            tasks[tid] = rec
            self._state["tasks"] = tasks
        self._log_event("task_updated", tid, now_ts=ts)
        self.save()
        return True

    def _transition(self, target_status: str, event_name: str, *, task_id: str = "", now_ts: float | None = None) -> bool:
        self.load()
        active_id = str(self._state.get("active_task_id") or "")
        tid = task_id or active_id
        if not tid:
            return False
        tasks = dict(self._state.get("tasks") or {})
        rec = dict(tasks.get(tid)) if isinstance(tasks.get(tid), dict) else None
        is_primary = tid == active_id
        cur_status = str(self._state.get("task_status") if is_primary else ((rec or {}).get("task_status") or ""))
        if not is_primary and rec is None:
            return False
        if target_status == "active" and cur_status in TERMINAL_TASK_STATUSES:
            return False
        ts = time.time() if now_ts is None else float(now_ts)
        exp = round(ts + self.ttl_s, 3)
        if is_primary:
            self._state["task_status"] = target_status
            self._state["last_interaction_timestamp"] = round(ts, 3)
            if target_status in TERMINAL_TASK_STATUSES:
                self._state["pending_confirmation"] = None
            else:
                self._state["expires_at_ts"] = exp
        if rec is not None:
            rec["task_status"] = target_status
            rec["last_interaction_timestamp"] = round(ts, 3)
            if target_status in TERMINAL_TASK_STATUSES:
                rec["pending_confirmation"] = None
            else:
                rec["expires_at_ts"] = exp
            tasks[tid] = rec
            self._state["tasks"] = tasks
        self._log_event(event_name, tid, now_ts=ts)
        self.save()
        return True

    def pause_task(self, task_id: str = "", *, now_ts: float | None = None) -> bool:
        return self._transition("paused", "task_paused", task_id=task_id, now_ts=now_ts)

    def resume_task(self, task_id: str = "", *, now_ts: float | None = None) -> bool:
        return self._transition("active", "task_resumed", task_id=task_id, now_ts=now_ts)

    def complete_task(self, task_id: str = "", *, now_ts: float | None = None) -> bool:
        return self._transition("completed", "task_completed", task_id=task_id, now_ts=now_ts)

    def cancel_task(self, task_id: str = "", *, now_ts: float | None = None) -> bool:
        return self._transition("cancelled", "task_cancelled", task_id=task_id, now_ts=now_ts)

    def clear_pending_confirmation(self, *, now_ts: float | None = None) -> bool:
        """Clear any pending draft/action confirmation (called when an unrelated command runs)."""
        self.load()
        if not self._state.get("pending_confirmation"):
            return False
        ts = time.time() if now_ts is None else float(now_ts)
        self._state["pending_confirmation"] = None
        tid = str(self._state.get("active_task_id") or "")
        tasks = dict(self._state.get("tasks") or {})
        if tid and isinstance(tasks.get(tid), dict):
            tasks[tid]["pending_confirmation"] = None
            self._state["tasks"] = tasks
        self._state["last_interaction_timestamp"] = round(ts, 3)
        self.save()
        return True

    def get_active_task(self, *, task_id: str = "", now_ts: float | None = None) -> dict[str, Any] | None:
        self.expire_stale(now_ts=now_ts)
        if task_id:
            rec = (self._state.get("tasks") or {}).get(task_id)
            if isinstance(rec, dict) and rec.get("task_status") == "active":
                return dict(rec)
            return None
        if self._state.get("task_status") != "active" or not self._state.get("active_task_id"):
            return None
        return dict(self._state)

    def set_window_context(
        self,
        key: str,
        *,
        app: str = "",
        hwnd: int = 0,
        pid: int = 0,
        last_action: str = "",
        last_search: str = "",
        last_url: str = "",
        last_result: str = "",
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        """Store per-window context (keyed e.g. 'chrome', 'brave', 'antigravity') safely and atomically."""
        k = " ".join(str(key or "").lower().split()).strip()
        if not k:
            return {}
        self.load()
        ts = time.time() if now_ts is None else float(now_ts)
        wmap = dict(self._state.get("window_contexts") or {})
        rec = {
            "key": k[:32],
            "app": self._scrub(app or k),
            "hwnd": int(hwnd or 0),
            "pid": int(pid or 0),
            "last_action": self._scrub(last_action),
            "last_search": self._scrub(last_search),
            "last_url": self._scrub(last_url),
            "last_result": self._scrub(last_result),
            "timestamp": round(ts, 3),
        }
        wmap[k[:32]] = rec
        if len(wmap) > 10:
            oldest = sorted(wmap.keys(), key=lambda x: float((wmap[x] or {}).get("timestamp") or 0.0))[0]
            wmap.pop(oldest, None)
        self._state["window_contexts"] = wmap
        self.save()
        return rec

    def get_window_context(self, key: str) -> dict[str, Any] | None:
        self.load()
        k = " ".join(str(key or "").lower().split()).strip()
        wmap = self._state.get("window_contexts") or {}
        rec = wmap.get(k) if isinstance(wmap, dict) else None
        return dict(rec) if isinstance(rec, dict) else None

    def format_prompt_summary(self, *, now_ts: float | None = None) -> str:
        t = self.get_active_task(now_ts=now_ts)
        if not t:
            return ""
        ents = t.get("entities") or {}
        brief_ent = ", ".join(f"{k}={str(v)[:36]}" for k, v in list(ents.items())[:4] if v)
        return (
            f"Active task: id={t.get('active_task_id')}, type={t.get('active_task_type')}, "
            f"status={t.get('task_status')}, prev='{str(t.get('previous_user_intent') or '')[:60]}'"
            + (f", entities=[{brief_ent}]" if brief_ent else "")
        )

    def resolve_followup(
        self,
        text: str,
        *,
        app_index: Any = None,
        now_ts: float | None = None,
    ) -> list[Any] | None:
        """Resolve short anaphoric English/Hindi/Hinglish follow-ups against the active task."""
        import re as _re

        from .models import Intent

        raw = " ".join((text or "").replace("’", "'").split()).strip(" .!?,।;:")
        if not raw:
            return None
        low = raw.lower()

        # 0) Per-window browser follow-up: "Chrome wale me pehla result kholo" / "Brave wale me ..."
        m_w = _re.match(
            r"^(chrome|google\s+chrome|brave|edge|microsoft\s+edge|firefox)\s+(?:wale|wali|window)\s+(?:mein|me|par|pe)\s+(.+)$",
            low,
        )
        if m_w:
            b_raw = m_w.group(1)
            b_key = "chrome" if "chrome" in b_raw else ("edge" if "edge" in b_raw else ("brave" if "brave" in b_raw else "firefox"))
            wctx = self.get_window_context(b_key)
            if wctx:
                tail = m_w.group(2).strip()
                op = "open_first_result" if _re.search(r"\b(?:pehla|first|1st|top)\s+(?:result|link)\b", tail) else "focus_window"
                return [
                    Intent(
                        "browser_window_action",
                        target=op,
                        args={
                            "browser": b_key,
                            "hwnd": int(wctx.get("hwnd") or 0),
                            "pid": int(wctx.get("pid") or 0),
                            "last_search": str(wctx.get("last_search") or ""),
                            "last_url": str(wctx.get("last_url") or ""),
                            "instruction": tail,
                        },
                        raw_text=raw,
                    )
                ]

        active = self.get_active_task(now_ts=now_ts)
        if not active:
            return None
        t_type = str(active.get("active_task_type") or "")
        params = dict(active.get("task_parameters") or {})
        ents = dict(active.get("entities") or {})
        tid = str(active.get("active_task_id") or "")
        pend = active.get("pending_confirmation") if isinstance(active.get("pending_confirmation"), dict) else None

        # 0b) Explicit "bhej do" confirmation sends ONLY a fresh pending draft on the exact same live foreground window.
        if pend and pend.get("type") == "ide_draft" and _re.match(
            r"^(?:bhej\s+do|bhejo|send\s+it|send\s+now|भेज\s+दो|भेजो)$",
            low,
        ):
            now_v = time.time() if now_ts is None else float(now_ts)
            created_ts = float(pend.get("created_ts") or active.get("last_interaction_timestamp") or 0.0)
            if created_ts <= 0.0 or (now_v - created_ts) > 120.0:
                self.clear_pending_confirmation(now_ts=now_v)
                return None
            target_hwnd = int(pend.get("hwnd") or ents.get("last_hwnd") or 0)
            if target_hwnd:
                try:
                    import ctypes as _ct

                    fg_hwnd = int(_ct.windll.user32.GetForegroundWindow() or 0)
                except Exception:
                    fg_hwnd = 0
                if fg_hwnd != target_hwnd:
                    self.clear_pending_confirmation(now_ts=now_v)
                    return None
            return [
                Intent(
                    "ide_relay",
                    target="send",
                    args={
                        "app": "antigravity",
                        "open_if_needed": False,
                        "explicit_send": True,
                        "target_hwnd": target_hwnd,
                        "context_task_id": tid,
                        "reply_instruction": raw,
                    },
                    raw_text=raw,
                )
            ]

        # 0c) Deictic active-window follow-up: "isme", "iske andar", "usme", "yahan" (Roman & Devanagari).
        _has_deictic = bool(_re.search(r"(?:\b(?:isme|ismein|iske\s+andar|usme|usmein|yahan|is\s+window\s+me)\b|इसमें|इसके\s+अंदर|उसमें|यहाँ|यहा)", raw, _re.I))
        _last_app = str(ents.get("last_app") or "").strip()
        _last_hwnd = int(ents.get("last_hwnd") or 0)
        if t_type == "app_session" and _last_app and _has_deictic:
            if _last_hwnd:
                try:
                    from .window_reuse import list_visible_windows

                    vis = list_visible_windows()
                    if not any(int(w.get("hwnd") or 0) == _last_hwnd for w in vis):
                        return [
                            Intent(
                                "ask_user",
                                target=f"{_last_app} window is closed now — should I reopen it?",
                                args={"slot": "reopen_window", "app": _last_app, "dead_hwnd": _last_hwnd, "context_task_id": tid},
                                raw_text=raw,
                            )
                        ]
                except Exception:
                    pass
            if "antigravity" in _last_app.lower() and _re.search(
                r"(?:\b(?:message|msg|prompt|reply|response|behalf|padh|padho|read|likho|draft|write)\b|मैसेज|प्रॉम्प्ट|बिहाफ|पढ़|लिखो|रिप्लाई|जवाब)",
                raw,
                _re.I,
            ):
                return [
                    Intent(
                        "ide_relay",
                        target="draft",
                        args={
                            "app": "antigravity",
                            "open_if_needed": False,
                            "explicit_send": False,
                            "target_hwnd": _last_hwnd,
                            "context_task_id": tid,
                            "reply_instruction": raw,
                        },
                        raw_text=raw,
                    )
                ]

        # 1) Job workflow continuation (always keeps manual_approval_required!).
        if t_type == "job_search":
            low_jw = _re.sub(r"\b(?:linked\s+in|link(?:din|edn|edin)|lindin|linkd\s+in)\b", "linkedin", low)
            _plat_m = _re.search(r"\b(linkedin|naukri|indeed)\b", low_jw)
            _plat = _plat_m.group(1) if _plat_m else str(ents.get("last_platform") or "")
            if _re.match(
                r"^(?:(?:apply|अप्लाई)\s+(?:karo|kar\s+do|करो|कर\s+दो)(?:\s+(?:jo\s+jo|jo\s+bhi|jo\s+suitable|saare|sabhi|जो\s+जो|जो\s+भी)\s+(?:mile|mil\s+jaye|मिल\s+जाए|मिले|h[ai]n))?|"
                r"(?:jo\s+jo|jo\s+suitable|jo\s+bhi|जो\s+जो|जो\s+भी)\s+(?:mile|mil\s+jaye|मिल\s+जाए|मिले)\s+(?:apply|अप्लाई)(?:\s+karo|\s+kar\s+do|\s+करो|\s+कर\s+दो)?|"
                r"(?:(?:linkedin|naukri|indeed)\s+(?:par|pe|mein|me|also|bhi)?\s*)?(?:also\s+|bhi\s+)?apply(?:\s+(?:to|for))?(?:\s+(?:all|suitable|matching|found|these))?(?:\s+jobs?)?(?:\s+(?:on|in)\s+(?:linkedin|naukri|indeed))?(?:\s+(?:karo|kar\s+do))?)$",
                low_jw,
            ):
                return [
                    Intent(
                        "job_workflow",
                        target="prepare_suitable",
                        args={
                            "context_task_id": tid,
                            "platform": _plat,
                            "role": str(params.get("role") or ""),
                            "location": str(params.get("location") or ""),
                            "final_submission": "manual_approval_required",
                        },
                        raw_text=raw,
                    )
                ]
            if _re.match(
                r"^(?:next\s+page(?:\s+(?:dikhao|dekho|kholo))?|agla\s+page(?:\s+(?:dikhao|dekho|kholo))?|"
                r"(?:next|agle|agla|aur)\s+jobs?(?:\s+(?:dikhao|dekho|kholo|find\s+karo|search\s+karo|batao))?)$",
                low_jw,
            ):
                tgt = "next_page" if "page" in low_jw else "find_more"
                return [Intent("job_workflow", target=tgt, args={"context_task_id": tid}, raw_text=raw)]
            if _re.match(r"^(?:shortlist(?:\s+(?:dikhao|batao|show\s+karo))?|show\s+(?:the\s+|my\s+)?shortlist)$", low_jw):
                return [Intent("job_workflow", target="show_shortlist", args={"context_task_id": tid}, raw_text=raw)]
            m_loc = _re.match(
                r"^(?:sirf|only|bas)\s+([a-z][a-z ]{1,24}?)(?:\s+(?:ki|ka|ke|mein|me|location))?\s+(?:jobs?|roles?|openings?)(?:\s+(?:dikhao|show\s+karo|filter\s+karo|chahiye))?$|"
                r"^([a-z][a-z ]{1,24}?)\s+(?:only|wali)\s+(?:jobs?|roles?|openings?)(?:\s+(?:dikhao|show\s+karo))?$",
                low_jw,
            )
            if m_loc:
                city = (m_loc.group(1) or m_loc.group(2) or "").strip()
                if city and city not in {"fresher", "entry", "remote", "autocad", "cad", "python", "all", "suitable"}:
                    return [Intent("job_workflow", target="change_location", args={"location": city.title(), "context_task_id": tid}, raw_text=raw)]
            if _re.match(r"^(?:salary\s+(?:bhi\s+)?(?:kitni\s+hai|check(?:\s+karo|\s+kar\s+do)?|batao|dikhao)|(?:check\s+)?salary(?:\s+too|\s+also)?|package\s+(?:bhi\s+)?(?:kitna\s+hai|batao|check\s+karo))$", low_jw):
                return [Intent("job_workflow", target="check_salary", args={"context_task_id": tid}, raw_text=raw)]

        # 2) Anaphoric file reference: "usko open karo" / "ise kholo" / "open it" / "उसे खोलो"
        if ents.get("last_file") and _re.match(
            r"^(?:(?:usko|use|ise|isko|उसे|इसे|इसको)\s+(?:open(?:\s+karo|\s+kar\s+do)?|kholo|khol\s+do|खोलो)|open\s+it|open\s+that\s+file)$",
            low,
        ):
            return [Intent("open_file", target=str(ents["last_file"]), args={"context_task_id": tid}, raw_text=raw)]

        # 3) Screenshot artifact reference: "usko save kar do" / "save it" / "उसे सेव कर दो"
        if (t_type == "screenshot" or ents.get("last_screenshot")) and _re.match(
            r"^(?:(?:usko|use|ise|isko|उसे|इसे|इसको)\s+(?:save|सेव)(?:\s+(?:kar\s+do|karo|कर\s+दो|करो))?|save\s+it|save\s+(?:the\s+)?screenshot)$",
            low,
        ):
            return [Intent("take_screenshot", target="local", args={"save_only": True, "context_task_id": tid}, raw_text=raw)]

        # 4) Report / Excel / document edit continuation: "isme total bhi add karo" / "isme changes karo"
        if t_type in {"excel_report", "office_ops", "document"} and _re.match(
            r"^(?:(?:isme|ismein|इसमें)\s+.+|add\s+(?:a\s+)?total(?:\s+to\s+it)?|edit\s+it|update\s+it)$",
            low,
        ):
            return [
                Intent(
                    "office_ops",
                    target=str(params.get("file_path") or ents.get("last_report") or ents.get("last_file") or "excel"),
                    args={"op": "update_active_doc", "instruction": raw, "context_task_id": tid},
                    raw_text=raw,
                )
            ]

        # 5) Browser session continuation: "ab linkedin kholo" / "now open youtube" / "अब लिंक्डइन खोलो"
        last_br = str(ents.get("last_browser") or ents.get("last_app") or "").strip()
        if last_br and any(b in last_br.lower() for b in ("chrome", "brave", "edge", "firefox")):
            from .router_lexicon import normalize_spoken as _ns_fu

            low_br = (_ns_fu(raw) or raw).lower()
            m_br = _re.match(
                r"^(?:ab|now|अब|phir)\s+(?:open\s+)?([a-z0-9][a-z0-9 .-]{1,28})(?:\s+(?:kholo|khol\s+do|open(?:\s+karo)?))?$",
                low_br,
            ) or _re.match(
                r"^(?:ab|now|अब|phir)\s+(?:open|launch|go\s+to)\s+([a-z0-9][a-z0-9 .-]{1,28})$",
                low_br,
            )
            if m_br:
                site_tok = _re.sub(r"\s+(?:kholo|open|karo)$", "", m_br.group(1).strip(), flags=_re.I).strip()
                url = app_index.resolve_url(site_tok) if (app_index is not None and hasattr(app_index, "resolve_url")) else ""
                if not url:
                    from .router import _SITE_IN_BROWSER_URLS

                    hit = _SITE_IN_BROWSER_URLS.get(site_tok.lower())
                    url = hit[0] if hit else ""
                if url:
                    b_exe = app_index.resolve_browser_exe(last_br) if (app_index is not None and hasattr(app_index, "resolve_browser_exe")) else ""
                    args_b: dict[str, Any] = {"label": site_tok.title(), "browser": last_br, "context_task_id": tid}
                    if b_exe:
                        args_b["browser_exe"] = b_exe
                    return [Intent("open_url", target=url, args=args_b, raw_text=raw)]
        return None
