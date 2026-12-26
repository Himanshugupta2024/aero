"""Phase 12.7 — Controlled, dry-run-by-default Live-Device Validation & Resource Preflight.

Safety guarantees:
- Dry-run is ALWAYS the default (zero real desktop or microphone side effects unless explicitly authorized).
- Strict allowlist of harmless tests only; hard-refuses external comms, forms, publish, delete, shutdown, OTP/CAPTCHA/MFA.
- Never silently switches microphone devices; reports unavailable mics honestly.
- Individual approval ID is required for every real desktop interaction.
- Captures before/after evidence and verifies actual postcondition (handler return alone never counts as proof).
- Resource-aware preflight skips heavyweight checks under constrained/critical pressure without launching models.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Callable

LIVE_ALLOWLIST: dict[str, dict[str, Any]] = {
    "live_screenshot_local": {
        "skill": "desktop.screenshot",
        "description": "Local sensitive-window-guarded screen capture (no upload/share)",
        "weight": "light",
        "requires_mic": False,
        "postcondition": "file_or_frame_captured_non_sensitive",
    },
    "live_open_chrome": {
        "skill": "desktop.open_app",
        "description": "Open or focus Google Chrome window (no navigation/submission)",
        "weight": "light",
        "requires_mic": False,
        "postcondition": "foreground_or_window_present:chrome",
    },
    "live_open_brave": {
        "skill": "desktop.open_app",
        "description": "Open or focus Brave window (no navigation/submission)",
        "weight": "light",
        "requires_mic": False,
        "postcondition": "foreground_or_window_present:brave",
    },
    "live_resume_work_scan": {
        "skill": "desktop.resume_work",
        "description": "Read-only unfinished-work scan (does not modify files or launch jobs)",
        "weight": "light",
        "requires_mic": False,
        "postcondition": "list_returned_without_side_effect",
    },
    "live_media_pause_browser": {
        "skill": "desktop.media_control",
        "description": "Send reversible pause key for active browser playback (approval required in review mode)",
        "weight": "light",
        "requires_mic": False,
        "postcondition": "playback_paused_observed",
    },
    "live_heavy_local_llm_probe": {
        "skill": "data.heavy_ml",
        "description": "Heavyweight local model load probe (skipped when RAM/commit constrained or critical)",
        "weight": "heavy",
        "requires_mic": False,
        "postcondition": "model_response_within_budget",
    },
}

BLOCKED_SUBSTRINGS: tuple[str, ...] = (
    "email.send",
    "send_message",
    "social.publish",
    "jobs.submit",
    "shutdown",
    "delete",
    "wipe",
    "captcha",
    "otp",
    "mfa",
    "payment",
    "purchase",
    "mcp.call",
)


def preflight_resources(*, pressure_override: dict[str, Any] | None = None) -> dict[str, Any]:
    """Read-only host preflight for RAM, commit, VRAM, CPU, and active local model processes."""
    from .. import resources

    if isinstance(pressure_override, dict):
        pressure = dict(pressure_override)
        snap_dict: dict[str, Any] = {
            "ram_avail_mb": pressure.get("ram_avail_mb"),
            "commit_avail_mb": pressure.get("commit_avail_mb"),
            "vram_free_mb": pressure.get("vram_free_mb"),
        }
    else:
        pressure = dict(resources.assess_resource_pressure() or {})
        snap_dict = asdict(resources.get_resource_snapshot())

    level = str(pressure.get("level") or "unknown").lower()
    constrained = level in {"constrained", "critical"}
    allow_heavy = bool(pressure.get("allow_heavy_local", not constrained)) and not constrained
    reasons = list(pressure.get("reasons") or [])
    return {
        "level": level,
        "allow_heavy": allow_heavy,
        "allow_lightweight": True,
        "do_not_launch_models": constrained or len(pressure.get("active_model_procs") or []) >= 1,
        "ram_avail_mb": snap_dict.get("ram_avail_mb"),
        "ram_total_mb": snap_dict.get("ram_total_mb"),
        "commit_avail_mb": snap_dict.get("commit_avail_mb"),
        "vram_free_mb": snap_dict.get("vram_free_mb"),
        "cpu_pct": pressure.get("cpu_pct"),
        "active_model_procs": list(pressure.get("active_model_procs") or []),
        "reasons": reasons,
    }


def probe_microphone_readonly() -> dict[str, Any]:
    """Inspect configured microphone availability strictly read-only (never records, never silently switches)."""
    try:
        from .. import mic_config

        info = mic_config.recheck_preferred_mic()
        pref = str(info.get("preferred") or "default")
        resolved_label = str(info.get("resolved_label") or "")
        online = bool(info.get("online", False))
        reason = str(info.get("reason") or "")
        is_default = pref.lower() == "default"
        available = bool(online or (is_default and bool(resolved_label) and "offline" not in resolved_label.lower()))
        fallback = (not is_default) and (not online) and ("fallback" in resolved_label.lower() or "offline" in resolved_label.lower())
        return {
            "requested": pref,
            "available": available,
            "online": online,
            "wdm_ks_only": bool(info.get("wdm_ks_only", False)),
            "resolved_label": resolved_label,
            "fallback_to_default": fallback,
            "silent_switch_permitted": False,
            "recording_started": False,
            "reason": reason,
        }
    except Exception as exc:
        return {
            "requested": "unknown",
            "available": False,
            "online": False,
            "wdm_ks_only": False,
            "resolved_label": "",
            "fallback_to_default": False,
            "silent_switch_permitted": False,
            "recording_started": False,
            "reason": f"probe_error:{type(exc).__name__}",
            "note": f"Read-only mic check failed ({type(exc).__name__}); never switched silently.",
        }


def run_live_validation(
    test_ids: list[str] | tuple[str, ...] | None = None,
    *,
    dry_run: bool = True,
    approved_ids: set[str] | frozenset[str] = frozenset(),
    pressure_override: dict[str, Any] | None = None,
    exec_adapter: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Controlled allowlisted live-device validation runner (dry-run by default)."""
    preflight = preflight_resources(pressure_override=pressure_override)
    requested = list(test_ids) if test_ids is not None else list(LIVE_ALLOWLIST.keys())
    results: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    blocked: list[dict[str, str]] = []

    for tid in requested:
        low = str(tid or "").strip().lower()
        if any(tok in low for tok in BLOCKED_SUBSTRINGS) or low not in LIVE_ALLOWLIST:
            reason = "forbidden_action_blocked" if any(tok in low for tok in BLOCKED_SUBSTRINGS) else "not_in_harmless_allowlist"
            blocked.append({"test_id": tid, "reason": reason})
            results.append({"test_id": tid, "status": "blocked", "executed": False, "postcondition_verified": False, "reason": reason})
            continue

        spec = LIVE_ALLOWLIST[low]
        if spec["weight"] == "heavy" and not preflight["allow_heavy"]:
            reason = f"skipped_resource_pressure:{preflight['level']}"
            skipped.append({"test_id": tid, "reason": reason})
            results.append({"test_id": tid, "status": "skipped_constrained", "executed": False, "postcondition_verified": False, "reason": reason})
            continue

        if dry_run:
            results.append({
                "test_id": tid,
                "skill": spec["skill"],
                "status": "dry_run",
                "executed": False,
                "requires_approval": True,
                "postcondition_expected": spec["postcondition"],
                "postcondition_verified": False,
            })
            continue

        if tid not in approved_ids:
            skipped.append({"test_id": tid, "reason": "individual_approval_required"})
            results.append({
                "test_id": tid,
                "skill": spec["skill"],
                "status": "awaiting_approval",
                "executed": False,
                "postcondition_verified": False,
                "reason": "individual_approval_required",
            })
            continue

        if exec_adapter is None:
            results.append({
                "test_id": tid,
                "skill": spec["skill"],
                "status": "no_adapter_attached",
                "executed": False,
                "postcondition_verified": False,
            })
            continue

        out = exec_adapter(tid, spec) or {}
        # Handler return ok=True alone NEVER counts as end-to-end verification; require explicit before/after + postcondition_verified!
        before = out.get("before")
        after = out.get("after")
        post_ok = bool(out.get("postcondition_verified", False)) and (before is not None) and (after is not None)
        results.append({
            "test_id": tid,
            "skill": spec["skill"],
            "status": "verified" if post_ok else "unverified_postcondition",
            "executed": bool(out.get("executed", True)),
            "before_recorded": before is not None,
            "after_recorded": after is not None,
            "postcondition_verified": post_ok,
        })

    return {
        "mode": "dry_run" if dry_run else "controlled_live",
        "live_device": "dry_run_only" if dry_run else "executed_allowlisted",
        "preflight": preflight,
        "executed_count": sum(1 for r in results if r["executed"]),
        "verified_count": sum(1 for r in results if r["postcondition_verified"]),
        "skipped": skipped,
        "blocked": blocked,
        "results": results,
    }
