"""Pure UI/status state contracts separating dashboard connectivity, voice worker, mic, Turbo, and AI handoff."""

from __future__ import annotations

from typing import Any

VOICE_WORKER_STATES: tuple[str, ...] = ("STARTING", "LISTENING", "PAUSED", "STOPPED", "ERROR")
DASHBOARD_STATES: tuple[str, ...] = ("CONNECTED", "STALE", "DISCONNECTED")
AI_HANDOFF_STATES: tuple[str, ...] = (
    "URL_OPENED",
    "PROMPT_COPIED",
    "PROMPT_PASTED",
    "USER_SUBMITTED",
    "RESPONSE_RECEIVED",
    "UNKNOWN",
)


def classify_dashboard_connectivity(
    last_ok_age_s: float | None,
    *,
    connected: bool = True,
    stale_after_s: float = 15.0,
) -> str:
    """Separate dashboard polling health from voice-worker listening state."""
    if not connected:
        return "DISCONNECTED"
    if last_ok_age_s is None:
        return "CONNECTED"
    if float(last_ok_age_s) > max(1.0, float(stale_after_s)):
        return "STALE"
    return "CONNECTED"


def classify_voice_worker_state(
    voice_state: dict[str, Any] | None,
    *,
    stale_after_s: float = 15.0,
    mic_available: bool | None = None,
) -> dict[str, Any]:
    """Derive exact voice worker state from worker lifecycle/heartbeat (never from dashboard polling).

    Returns keys: worker_state, stale, crashed, mic_status, reason.
    """
    vs = voice_state if isinstance(voice_state, dict) else {}
    running = bool(vs.get("running") or vs.get("standby_running"))
    raw_state = str(vs.get("state") or "").strip().lower()
    wake_state = str(vs.get("wake_state") or "").strip().lower()
    last_err = str(vs.get("last_error") or "").strip()
    age_raw = vs.get("age_s")
    age_s = float(age_raw) if isinstance(age_raw, (int, float)) else None
    crashed = bool(vs.get("crashed")) or (raw_state in {"error", "crash", "crashed", "failed"}) or bool(last_err)
    stale = bool(age_s is not None and age_s > max(1.0, float(stale_after_s)))

    if mic_available is True:
        mic_status = "AVAILABLE"
    elif mic_available is False:
        mic_status = "UNAVAILABLE"
    else:
        mic_status = "UNKNOWN"

    # Never report green LISTENING when stopped, errored, crashed, stale, or mic failed.
    if crashed:
        return {
            "worker_state": "ERROR",
            "stale": stale,
            "crashed": True,
            "mic_status": mic_status,
            "reason": last_err or "worker_error_or_crash",
        }
    if not running:
        return {
            "worker_state": "STOPPED",
            "stale": stale,
            "crashed": False,
            "mic_status": mic_status,
            "reason": "standby_stopped",
        }
    if stale:
        return {
            "worker_state": "ERROR",
            "stale": True,
            "crashed": False,
            "mic_status": mic_status,
            "reason": f"stale_heartbeat:{int(age_s or 0)}s",
        }
    if mic_available is False:
        return {
            "worker_state": "ERROR",
            "stale": False,
            "crashed": False,
            "mic_status": "UNAVAILABLE",
            "reason": "mic_init_failed",
        }
    if raw_state in {"starting", "initializing", "loading", "booting"} or wake_state in {"starting", "loading"}:
        return {
            "worker_state": "STARTING",
            "stale": False,
            "crashed": False,
            "mic_status": mic_status,
            "reason": "worker_starting",
        }
    if raw_state in {"listening", "active"} or wake_state in {"listening", "active"}:
        return {
            "worker_state": "LISTENING",
            "stale": False,
            "crashed": False,
            "mic_status": mic_status,
            "reason": "worker_listening",
        }
    return {
        "worker_state": "PAUSED",
        "stale": False,
        "crashed": False,
        "mic_status": mic_status,
        "reason": raw_state or wake_state or "standby_paused",
    }


def classify_external_ai_handoff(
    *,
    url_opened: bool,
    prompt_copied: bool = False,
    prompt_pasted: bool = False,
    user_submitted: bool = False,
    response_received: bool = False,
    error: str = "",
) -> dict[str, Any]:
    """Truthful state machine for Gemini/ChatGPT/external AI handoff workflows.

    Never reports USER_SUBMITTED or RESPONSE_RECEIVED from URL open or clipboard copy alone.
    """
    if error and not url_opened:
        return {"state": "UNKNOWN", "submitted": False, "response_received": False, "reason": str(error)[:120]}
    if response_received and user_submitted:
        return {"state": "RESPONSE_RECEIVED", "submitted": True, "response_received": True, "reason": "response_observed"}
    if user_submitted:
        return {"state": "USER_SUBMITTED", "submitted": True, "response_received": False, "reason": "submission_observed"}
    if prompt_pasted:
        return {"state": "PROMPT_PASTED", "submitted": False, "response_received": False, "reason": "paste_verified"}
    if url_opened and prompt_copied:
        return {"state": "PROMPT_COPIED", "submitted": False, "response_received": False, "reason": "clipboard_ready_manual_paste"}
    if url_opened:
        return {"state": "URL_OPENED", "submitted": False, "response_received": False, "reason": "url_opened_only"}
    return {"state": "UNKNOWN", "submitted": False, "response_received": False, "reason": "handoff_outcome_unknown"}
