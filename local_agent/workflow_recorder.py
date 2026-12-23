"""Privacy-gated semantic desktop workflow recorder for Aero Phase 4.

Converts user-approved semantic actions into reviewable draft JSON playbooks
compatible with `local_agent.playbooks` — NEVER records raw screenshots,
sensitive windows, password fields, or secret values, and NEVER auto-saves or
auto-replays without explicit human approval.
"""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .atomic_config import atomic_write_json
from .playbooks import (
    ALLOWED_ACTIONS,
    DEFAULT_PLAYBOOKS_DIR,
    _ALWAYS_APPROVAL_ACTIONS,
    _IRREVERSIBLE_LABEL_RE,
    _MAX_STEPS,
    _VALID_NAME_RE,
)
from .redaction import redact_obj, redact_text
from .visual_target import is_sensitive_window

_PASSWORD_TARGET_RE = re.compile(
    r"\b(?:password|passwd|passcode|passphrase|master\s*key|pwd|pin|otp|cvv|secret|api[\s_-]*key|token|aadhaar|card\s*number)\b",
    re.I,
)


@dataclass(slots=True)
class RecordedStep:
    action: str
    params: dict[str, Any]
    ts: float
    window_title: str = ""
    process_exe: str = ""


@dataclass
class WorkflowRecorder:
    """In-memory semantic action recorder producing reviewable draft playbooks."""

    max_steps: int = _MAX_STEPS
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _recording: bool = False
    _steps: list[RecordedStep] = field(default_factory=list, repr=False)
    _blocked_events: int = 0

    def start(self) -> None:
        with self._lock:
            self._recording = True
            self._steps.clear()
            self._blocked_events = 0

    def stop(self) -> list[RecordedStep]:
        with self._lock:
            self._recording = False
            return list(self._steps)

    @property
    def is_recording(self) -> bool:
        with self._lock:
            return self._recording

    @property
    def blocked_events(self) -> int:
        with self._lock:
            return self._blocked_events

    def record_action(
        self,
        action: str,
        params: dict[str, Any] | None = None,
        *,
        window_title: str = "",
        process_exe: str = "",
    ) -> tuple[bool, str]:
        """Record one semantic action if active, allowed, and non-sensitive."""
        with self._lock:
            if not self._recording:
                return False, "not_recording"
            if len(self._steps) >= max(1, min(_MAX_STEPS, int(self.max_steps))):
                return False, "max_steps_reached"

        act = (action or "").strip().lower()
        if act not in ALLOWED_ACTIONS:
            return False, f"disallowed_action:{act}"

        proc_name = (process_exe or "").replace("\\", "/").rsplit("/", 1)[-1]
        if is_sensitive_window(window_title, process_name=proc_name):
            with self._lock:
                self._blocked_events += 1
            return False, "blocked_sensitive_window"

        raw_params = dict(params or {})
        target_str = " ".join(
            str(raw_params.get(k) or "")
            for k in ("target", "field", "query", "label", "name")
        )
        if act in {"fill_field", "type_text"} and _PASSWORD_TARGET_RE.search(target_str):
            with self._lock:
                self._blocked_events += 1
            return False, "blocked_password_field"

        clean_params = redact_obj(raw_params)
        if act == "type_text" and "***" in str(clean_params.get("text") or ""):
            with self._lock:
                self._blocked_events += 1
            return False, "blocked_secret_text"

        step = RecordedStep(
            action=act,
            params=clean_params,
            ts=time.time(),
            window_title=redact_text(window_title, max_chars=80),
            process_exe=proc_name[:60],
        )
        with self._lock:
            self._steps.append(step)
        return True, "recorded"

    def build_draft_playbook(
        self,
        name: str,
        *,
        description: str = "",
        triggers: list[str] | None = None,
    ) -> dict[str, Any]:
        """Return a reviewable draft playbook dict (NOT saved to disk, NOT auto-enabled)."""
        clean_name = re.sub(r"[^a-z0-9_-]+", "_", (name or "").strip().lower()).strip("_-")[:48]
        if not _VALID_NAME_RE.match(clean_name):
            raise ValueError(f"Invalid playbook name: {name!r}")
        with self._lock:
            steps = list(self._steps)
            blocked = self._blocked_events
        if not steps:
            raise ValueError("No recorded steps to convert into a playbook.")

        needs_confirm = False
        pb_steps: list[dict[str, Any]] = []
        for s in steps:
            if s.action in _ALWAYS_APPROVAL_ACTIONS:
                needs_confirm = True
            if s.action == "click_target" and _IRREVERSIBLE_LABEL_RE.search(str(s.params.get("target") or s.params.get("query") or "")):
                needs_confirm = True
            pb_steps.append({"action": s.action, "params": s.params})

        return {
            "name": clean_name,
            "description": redact_text(description or f"Recorded workflow ({len(pb_steps)} steps)", max_chars=160),
            "triggers": [redact_text(t, max_chars=48) for t in (triggers or []) if str(t).strip()][:5],
            "requires_confirm": needs_confirm,
            "approval_status": "pending_user_review",
            "max_seconds": max(30, min(180, len(pb_steps) * 15)),
            "blocked_sensitive_events": blocked,
            "steps": pb_steps,
        }


    def record_semantic_uia_element(
        self,
        *,
        role: str,
        name: str = "",
        automation_id: str = "",
        is_password: bool = False,
        window_title: str = "",
        process_exe: str = "",
    ) -> tuple[bool, str]:
        """Record strictly semantic UIA click metadata (role, name, automation_id — never pixel coords)."""
        if is_password:
            with self._lock:
                self._blocked_events += 1
            return False, "blocked_password_field"
        clean_name = redact_text(str(name or "").strip(), max_chars=80)
        clean_role = redact_text(str(role or "Control").strip(), max_chars=40)
        clean_aid = redact_text(str(automation_id or "").strip(), max_chars=80)
        target_label = clean_name or clean_aid or clean_role
        if _PASSWORD_TARGET_RE.search(f"{clean_name} {clean_aid}"):
            with self._lock:
                self._blocked_events += 1
            return False, "blocked_password_field"
        return self.record_action(
            "click_target",
            {
                "target": target_label,
                "role": clean_role,
                "name": clean_name,
                "automation_id": clean_aid,
            },
            window_title=window_title,
            process_exe=process_exe,
        )

    def to_session_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "schema": "aero_record_session_v1",
                "recording": bool(self._recording),
                "blocked_events": int(self._blocked_events),
                "steps": [
                    {
                        "action": s.action,
                        "params": redact_obj(s.params),
                        "ts": round(float(s.ts), 3),
                        "window_title": s.window_title,
                        "process_exe": s.process_exe,
                    }
                    for s in self._steps
                ],
            }


def default_recording_session_path() -> Path:
    from .brain import get_home_dir

    return get_home_dir() / "recording_session.json"


def save_recording_session(rec: WorkflowRecorder, path: Path | None = None) -> tuple[bool, str]:
    dst = Path(path) if path is not None else default_recording_session_path()
    dst.parent.mkdir(parents=True, exist_ok=True)
    return atomic_write_json(dst, rec.to_session_dict(), keep_backup=False)


def load_recording_session(path: Path | None = None) -> WorkflowRecorder:
    import json

    src = Path(path) if path is not None else default_recording_session_path()
    rec = WorkflowRecorder()
    if not src.is_file():
        return rec
    try:
        data = json.loads(src.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return rec
    if not isinstance(data, dict):
        return rec
    rec._recording = bool(data.get("recording", False))
    rec._blocked_events = int(data.get("blocked_events") or 0)
    for st in list(data.get("steps") or [])[:_MAX_STEPS]:
        if not isinstance(st, dict):
            continue
        act = str(st.get("action") or "").strip().lower()
        if act not in ALLOWED_ACTIONS:
            continue
        rec._steps.append(
            RecordedStep(
                action=act,
                params=redact_obj(dict(st.get("params") or {})),
                ts=float(st.get("ts") or time.time()),
                window_title=redact_text(str(st.get("window_title") or ""), max_chars=80),
                process_exe=redact_text(str(st.get("process_exe") or ""), max_chars=60),
            )
        )
    return rec


def clear_recording_session(path: Path | None = None) -> bool:
    dst = Path(path) if path is not None else default_recording_session_path()
    try:
        if dst.is_file():
            dst.unlink()
        return True
    except OSError:
        return False


def approve_and_save_playbook(
    draft: dict[str, Any],
    *,
    approved_by_user: bool,
    playbooks_dir: Path | None = None,
) -> tuple[bool, str, Path | None]:
    """Persist a draft playbook ONLY when the user explicitly approves it."""
    if approved_by_user is not True:
        return False, "Refused: workflow playbooks require explicit user approval before saving or reuse.", None
    name = str(draft.get("name") or "").strip().lower()
    if not _VALID_NAME_RE.match(name):
        return False, f"Invalid playbook name '{name}'.", None
    steps = list(draft.get("steps") or [])
    if not steps or len(steps) > _MAX_STEPS:
        return False, f"Playbook must contain 1..{_MAX_STEPS} steps.", None
    for st in steps:
        if not isinstance(st, dict) or st.get("action") not in ALLOWED_ACTIONS:
            return False, f"Disallowed action in draft playbook: {st!r}", None

    payload = {
        "name": name,
        "description": redact_text(str(draft.get("description") or ""), max_chars=160),
        "triggers": list(draft.get("triggers") or []),
        "requires_confirm": bool(draft.get("requires_confirm", False)),
        "approval_status": "approved_by_user",
        "max_seconds": int(draft.get("max_seconds") or 60),
        "steps": steps,
    }
    base = Path(playbooks_dir) if playbooks_dir is not None else DEFAULT_PLAYBOOKS_DIR
    base.mkdir(parents=True, exist_ok=True)
    target = base / f"{name}.json"
    ok_w, err_w = atomic_write_json(target, payload, keep_backup=True)
    if not ok_w:
        return False, err_w, None
    return True, f"Approved and saved playbook '{name}' ({len(steps)} steps).", target
