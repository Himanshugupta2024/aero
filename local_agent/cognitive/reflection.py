"""Bounded ReflectionEngine, Recovery taxonomy & approval-gated Learning proposal bridge."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..brain import scrub_secrets
from ..memory import is_sensitive_memory


@dataclass(slots=True)
class ReflectionResult:
    """Short, observable pre/post-action reflection summary (zero private CoT)."""

    phase: str  # pre | post
    verdict: str  # proceed | clarify | approval_required | verified | failed | partial | unknown
    summary: str
    recovery_action: str = "none"  # none | retry_idempotent | focus_window | escalate_ocr | fallback_model | clarify_user | stop_unknown
    can_auto_retry: bool = False
    learning_proposal_id: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase": self.phase,
            "verdict": self.verdict,
            "summary": scrub_secrets(self.summary)[:220],
            "recovery_action": self.recovery_action,
            "can_auto_retry": self.can_auto_retry,
            "learning_proposal_id": self.learning_proposal_id,
            "evidence": dict(self.evidence),
        }


def classify_recovery(
    error_detail: str,
    *,
    idempotent: bool = False,
    side_effect_attempted: bool = False,
) -> tuple[str, bool, str]:
    """Map failure signal to safe recovery action.

    Invariant: uncertain external/non-idempotent side effects stay UNKNOWN (never blindly retried).
    """
    low = (error_detail or "").lower()
    if side_effect_attempted and not idempotent:
        return "stop_unknown", False, "Non-idempotent side effect was attempted; marking UNKNOWN to prevent duplicates."
    if any(k in low for k in ("uia", "control not found", "element not found", "com_timeout", "com_worker")):
        return "escalate_ocr", bool(idempotent), "UIA control unavailable; escalate to OCR/screenshot context before clarifying."
    if any(k in low for k in ("429", "rate limit", "quota", "timeout", "unreachable", "invalid json")):
        if idempotent and not side_effect_attempted:
            return "fallback_model", True, "Provider failure before side effect; safe to try fallback model."
        return "stop_unknown", False, "Provider error after side-effect attempt; reconciliation required."
    if any(k in low for k in ("not foreground", "wrong window", "focus_failed", "focus")):
        return "focus_window", bool(idempotent), "Target window not foreground; refocus before retrying."
    if any(k in low for k in ("not found", "missing file", "no such file")):
        return "clarify_user", False, "Target file or resource missing; ask user for updated path."
    if idempotent:
        return "retry_idempotent", True, "Idempotent step failed without side effect; single bounded retry allowed."
    return "stop_unknown", False, "Outcome uncertain; stop and ask user to avoid unintended repeats."


class ReflectionEngine:
    """Performs at most one structured pre/post reflection pass per step."""

    def reflect_before(
        self,
        *,
        goal: str,
        target_app: str,
        selected_action: str,
        confidence_band: str,
        requires_approval: bool,
        killswitch_stopped: bool = False,
    ) -> ReflectionResult:
        if killswitch_stopped:
            return ReflectionResult(phase="pre", verdict="clarify", summary="KillSwitch active; halted before execution.", recovery_action="none")
        if selected_action == "ask_user" or confidence_band == "low":
            return ReflectionResult(phase="pre", verdict="clarify", summary="Low confidence or missing detail; clarify before acting.", recovery_action="clarify_user")
        if requires_approval:
            return ReflectionResult(phase="pre", verdict="approval_required", summary=f"Action '{selected_action}' requires explicit human approval.", recovery_action="none")
        return ReflectionResult(
            phase="pre",
            verdict="proceed",
            summary=f"Goal clear for '{selected_action}'" + (f" on {target_app}." if target_app else "."),
            evidence={"goal": scrub_secrets(goal)[:120], "target_app": target_app},
        )

    def reflect_after(
        self,
        *,
        action: str,
        ok: bool,
        verified: bool | None,
        error_detail: str = "",
        idempotent: bool = False,
        side_effect_attempted: bool = False,
        evidence: dict[str, Any] | None = None,
    ) -> ReflectionResult:
        ev = dict(evidence or {})
        if ok and verified is True:
            return ReflectionResult(
                phase="post",
                verdict="verified",
                summary=f"Verified outcome for '{action}'.",
                evidence=ev,
            )
        if side_effect_attempted and not idempotent and (verified is not True):
            rec_a, can_r, note = classify_recovery(error_detail, idempotent=False, side_effect_attempted=True)
            return ReflectionResult(phase="post", verdict="unknown", summary=note, recovery_action=rec_a, can_auto_retry=can_r, evidence=ev)
        if ok and verified is False:
            return ReflectionResult(
                phase="post",
                verdict="partial",
                summary=f"Action '{action}' ran, but postcondition could not be verified from evidence.",
                recovery_action="clarify_user",
                can_auto_retry=False,
                evidence=ev,
            )
        rec_a, can_r, note = classify_recovery(error_detail, idempotent=idempotent, side_effect_attempted=side_effect_attempted)
        return ReflectionResult(
            phase="post",
            verdict="failed",
            summary=f"'{action}' failed: {note}",
            recovery_action=rec_a,
            can_auto_retry=can_r,
            evidence=ev,
        )

    def propose_learning(
        self,
        *,
        memory: Any,
        command: str,
        error_detail: str,
        category: str = "",
        task_name: str = "",
        context: dict[str, Any] | None = None,
        origin: str = "cognitive_core",
    ) -> dict[str, Any]:
        """Record a sanitized, PENDING-only learning proposal via existing LearningEngine.

        Never edits source code, brain.json, permission policies, or model defaults.
        """
        if memory is None:
            return {"ok": False, "error": "No memory store configured for learning proposals."}
        if is_sensitive_memory("learning", command) or is_sensitive_memory("learning", error_detail):
            return {"ok": False, "blocked": True, "error": "Refused sensitive content from learning queue."}
        try:
            from ..learning import LearningEngine

            eng = LearningEngine(memory)
            return eng.record_failure(
                command,
                error_detail,
                category=category,
                actor="cognitive_core",
                task_name=task_name,
                context=context,
                origin=origin,
            )
        except Exception as exc:
            return {"ok": False, "error": f"Learning proposal failed: {type(exc).__name__}"}
