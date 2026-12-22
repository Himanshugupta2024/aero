"""Closed-Loop Screen-Aware Execution Controller for Aero 3.0 (Phase 10).

Strictly reuses existing Aero foundations (zero duplication):
- `ScreenContextResolver` (observe -> re-verify binding -> re-observe)
- `DesktopAction` (target binding + canonical SHA-256 payload)
- `CentralPolicyEngine` (KillSwitch + sensitive-window + protected paths + hash-bound approvals)
- `BaseAppAdapter` / `get_app_adapter` (app-aware target resolution & verification)
- `VerificationEngine` (explicit OutcomeStatus evidence verification)

Invariants:
- Never executes on a stale snapshot or changed HWND/process.
- Never captures or acts on sensitive windows.
- Never retries uncertain non-idempotent operations automatically.
- Timeout / missing postcondition evidence produces UNKNOWN or FAILED, never SUCCESS.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

from .app_adapters import BaseAppAdapter, TargetResolution, get_app_adapter
from .desktop_action import DesktopAction, DesktopTarget, RiskLevel, TargetKind
from .policy_engine import CentralPolicyEngine
from .screen_context_resolver import OutcomeStatus, ScreenContextResolver, ScreenContextSnapshot


@dataclass(slots=True)
class ClosedLoopResult:
    ok: bool
    outcome_status: OutcomeStatus
    message: str
    app_identity: str
    verified: bool
    target_label: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)
    resolution: TargetResolution | None = None
    latency_ms: dict[str, float] = field(default_factory=dict)
    candidates: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "outcome_status": self.outcome_status.value,
            "message": self.message,
            "app_identity": self.app_identity,
            "verified": self.verified,
            "target_label": self.target_label,
            "evidence": dict(self.evidence),
            "latency_ms": {k: round(v, 2) for k, v in self.latency_ms.items()},
            "candidates": list(self.candidates),
        }


class ClosedLoopController:
    """Executes ONE context-dependent desktop action through a verified observe-act-verify loop."""

    def __init__(
        self,
        resolver: ScreenContextResolver,
        policy: CentralPolicyEngine | None = None,
        *,
        adapter_lookup: Callable[[str], BaseAppAdapter] = get_app_adapter,
        idempotency_store: set[str] | None = None,
    ) -> None:
        self.resolver = resolver
        self.policy = policy if policy is not None else CentralPolicyEngine()
        self._adapter_lookup = adapter_lookup
        self._executed_keys: set[str] = idempotency_store if idempotency_store is not None else set()

    def execute_step(
        self,
        *,
        query: str,
        verb: str,
        expected_postcondition: str,
        action_fn: Callable[[DesktopAction, ScreenContextSnapshot, TargetResolution], dict[str, Any]],
        session_id: str = "voice",
        origin: str = "voice",
        risk_level: RiskLevel = RiskLevel.REVERSIBLE_LOCAL,
        approval_token: str | None = None,
        idempotency_key: str = "",
        idempotent: bool = False,
        allow_ocr: bool = True,
        require_visible_target: bool = True,
        conversation_context: Any = None,
        expected_app: str = "",
        max_frame_age_ms: float | None = None,
        consume_approval: bool = True,
    ) -> ClosedLoopResult:
        t0 = time.perf_counter()
        lat: dict[str, float] = {}

        # 1. Observe current screen (reuses cached fresh snapshot when same HWND/process).
        t_obs = time.perf_counter()
        before_snap = self.resolver.resolve(
            allow_ocr=allow_ocr,
            force_refresh=False,
            conversation_context=conversation_context,
        )
        lat["observe_ms"] = (time.perf_counter() - t_obs) * 1000.0

        app_id = before_snap.app_identity
        adapter = self._adapter_lookup(expected_app or app_id)

        if before_snap.sensitive or before_snap.capture_state == "blocked_sensitive":
            return ClosedLoopResult(
                ok=False,
                outcome_status=OutcomeStatus.BLOCKED,
                message="Blocked: active window is sensitive (auth/password/OTP/banking).",
                app_identity=app_id,
                verified=True,
                evidence={"reason": "blocked_sensitive"},
                latency_ms=lat,
            )

        if before_snap.capture_state == "paused_pressure":
            return ClosedLoopResult(
                ok=False,
                outcome_status=OutcomeStatus.BLOCKED,
                message="Paused screen perception due to critical host resource pressure.",
                app_identity=app_id,
                verified=False,
                evidence={"reason": "paused_pressure", "pressure_level": before_snap.pressure_level},
                latency_ms=lat,
            )

        if expected_app and app_id != expected_app and app_id != "none":
            return ClosedLoopResult(
                ok=False,
                outcome_status=OutcomeStatus.BLOCKED,
                message=f"Active window is '{app_id}', expected '{expected_app}'. Refusing cross-app action.",
                app_identity=app_id,
                verified=True,
                evidence={"expected_app": expected_app, "observed_app": app_id},
                latency_ms=lat,
            )

        # 2. Resolve target via app-specific adapter.
        resolution = adapter.resolve_target(query, before_snap) if query else TargetResolution("matched", adapter.app_id, "", target={"label": ""})
        if require_visible_target and resolution.status in {"ambiguous", "not_visible", "blocked_sensitive", "paused_pressure"}:
            out_st = OutcomeStatus.BLOCKED if resolution.status in {"blocked_sensitive", "paused_pressure"} else OutcomeStatus.UNKNOWN
            return ClosedLoopResult(
                ok=False,
                outcome_status=out_st,
                message=resolution.reason or f"Target '{query}' could not be uniquely resolved in {adapter.app_id}.",
                app_identity=adapter.app_id,
                verified=False,
                resolution=resolution,
                candidates=resolution.candidates,
                evidence={"resolution_status": resolution.status, "strategy": resolution.strategy},
                latency_ms=lat,
            )

        # 3. Verify target window binding & freshness immediately before acting.
        bind_ok, bind_why = self.resolver.verify_binding_before_act(before_snap, max_age_ms=max_frame_age_ms)
        if not bind_ok:
            return ClosedLoopResult(
                ok=False,
                outcome_status=OutcomeStatus.BLOCKED,
                message=f"Refused stale or window-shifted action ({bind_why}).",
                app_identity=app_id,
                verified=True,
                resolution=resolution,
                evidence={"binding_error": bind_why},
                latency_ms=lat,
            )

        # 4. Build DesktopAction & enforce CentralPolicyEngine (KillSwitch, sensitivity, approval token).
        t_lbl = str((resolution.target or {}).get("label") or query)[:120]
        tgt_kind = TargetKind.OCR if (resolution.target or {}).get("source") == "ocr" else TargetKind.UIA
        action = DesktopAction(
            action_id=f"act_{uuid.uuid4().hex[:10]}",
            session_id=session_id,
            origin=origin,  # type: ignore[arg-type]
            verb=verb,
            target=DesktopTarget(
                kind=tgt_kind,
                binding=before_snap.to_window_binding(),
                uia_selector={"label": t_lbl} if tgt_kind == TargetKind.UIA else None,
                ocr_query=t_lbl if tgt_kind == TargetKind.OCR else "",
            ),
            params={"query": query, "app_identity": adapter.app_id},
            expected_postconditions=(expected_postcondition,),
            max_retries=0,  # Never auto-retry uncertain non-idempotent operations.
            risk_level=risk_level,
            approval_token=approval_token,
        )
        decision = self.policy.evaluate(
            action,
            live_title=before_snap.window_title,
            live_process_exe=before_snap.process_exe or before_snap.process_name,
            consume_approval=consume_approval,
        )
        if not decision.allowed:
            return ClosedLoopResult(
                ok=False,
                outcome_status=OutcomeStatus.BLOCKED,
                message=decision.reason,
                app_identity=adapter.app_id,
                verified=True,
                target_label=t_lbl,
                resolution=resolution,
                evidence={"policy_status": decision.status, "error_code": decision.error_code},
                latency_ms=lat,
            )

        # 5. Idempotency guard against accidental duplicate execution.
        if idempotency_key and idempotency_key in self._executed_keys:
            return ClosedLoopResult(
                ok=False,
                outcome_status=OutcomeStatus.BLOCKED,
                message=f"Duplicate non-idempotent action suppressed (key={idempotency_key}).",
                app_identity=adapter.app_id,
                verified=True,
                target_label=t_lbl,
                evidence={"idempotency_key": idempotency_key},
                latency_ms=lat,
            )

        # 6. Execute EXACTLY ONE action step (no automatic retry on uncertain errors).
        t_exec = time.perf_counter()
        try:
            raw_out = action_fn(action, before_snap, resolution) or {}
        except TimeoutError as exc:
            lat["exec_ms"] = (time.perf_counter() - t_exec) * 1000.0
            lat["total_ms"] = (time.perf_counter() - t0) * 1000.0
            if idempotency_key and not idempotent:
                self._executed_keys.add(idempotency_key)
            return ClosedLoopResult(
                ok=False,
                outcome_status=OutcomeStatus.UNKNOWN,
                message=f"Action timed out with unknown side-effect state ({exc}). Not retrying automatically.",
                app_identity=adapter.app_id,
                verified=False,
                target_label=t_lbl,
                resolution=resolution,
                evidence={"error": str(exc)[:160]},
                latency_ms=lat,
            )
        except Exception as exc:
            lat["exec_ms"] = (time.perf_counter() - t_exec) * 1000.0
            lat["total_ms"] = (time.perf_counter() - t0) * 1000.0
            if idempotency_key and not idempotent:
                self._executed_keys.add(idempotency_key)
            return ClosedLoopResult(
                ok=False,
                outcome_status=OutcomeStatus.FAILED,
                message=f"Action failed ({type(exc).__name__}: {exc}).",
                app_identity=adapter.app_id,
                verified=False,
                target_label=t_lbl,
                resolution=resolution,
                evidence={"error": f"{type(exc).__name__}: {exc}"[:160]},
                latency_ms=lat,
            )
        lat["exec_ms"] = (time.perf_counter() - t_exec) * 1000.0
        if idempotency_key:
            self._executed_keys.add(idempotency_key)

        if raw_out.get("timeout") or str(raw_out.get("outcome_status") or "").upper() == "UNKNOWN":
            lat["total_ms"] = (time.perf_counter() - t0) * 1000.0
            return ClosedLoopResult(
                ok=False,
                outcome_status=OutcomeStatus.UNKNOWN,
                message=str(raw_out.get("message") or "Action outcome uncertain; manual check recommended."),
                app_identity=adapter.app_id,
                verified=False,
                target_label=t_lbl,
                resolution=resolution,
                evidence=dict(raw_out),
                latency_ms=lat,
            )

        # 7. Observe resulting screen again and compare actual state with expected postcondition.
        t_ver = time.perf_counter()
        after_snap = self.resolver.resolve(
            allow_ocr=allow_ocr,
            force_refresh=True,
            conversation_context=conversation_context,
        )
        v_ok, outcome_status, v_msg, v_ev = adapter.verify_outcome(
            expected_postcondition,
            raw_out,
            before_snap=before_snap,
            after_snap=after_snap,
        )
        lat["verify_ms"] = (time.perf_counter() - t_ver) * 1000.0
        lat["total_ms"] = (time.perf_counter() - t0) * 1000.0

        # 8. Record verified action evidence into ConversationContext if provided.
        if conversation_context is not None and hasattr(conversation_context, "record_verified_action"):
            conversation_context.record_verified_action(
                app=adapter.app_id,
                action=verb,
                target=t_lbl,
                outcome_status=outcome_status.value,
                detail=v_msg,
                verified=v_ok,
            )

        return ClosedLoopResult(
            ok=v_ok,
            outcome_status=outcome_status,
            message=v_msg,
            app_identity=adapter.app_id,
            verified=v_ok,
            target_label=t_lbl,
            resolution=resolution,
            evidence={**v_ev, "post_capture_state": after_snap.capture_state},
            latency_ms=lat,
        )
