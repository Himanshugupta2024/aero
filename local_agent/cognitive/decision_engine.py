"""Explicit DecisionEngine producing structured, CoT-free DecisionRecords."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from typing import Any

from ..autonomy_modes import ActionRiskClass, AutonomyMode, evaluate_mode_policy
from ..brain import scrub_secrets
from .capability_intel import get_cached_adapter_probes
from .context_bundle import ContextBundle
from .intent_integrity import validate_intent_integrity
from .tool_selector import ToolCandidate, select_tools

_BROWSER_NAMES = ("brave", "chrome", "edge", "firefox")
_MEDIA_WORDS_RE = re.compile(r"\b(?:play|pause|resume|song|music|playlist|video|movie|youtube|track)\b", re.I)
_AMBIGUOUS_ONLY_RE = re.compile(
    r"^(?:do\s+it|handle\s+it|fix\s+it|help|something|mera\s+kaam(?:\s+karo)?|kar\s+do|find\s+jobs?|search)$",
    re.I,
)
_CRITICAL_SLOTS_RE: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (re.compile(r"^(?:find|search)\s+jobs?$", re.I), "job_role", "Which job role and city should I search?"),
    (re.compile(r"^(?:send|bhejo)\s+(?:an?\s+)?(?:email|mail|message|whatsapp)$", re.I), "recipient", "Who should I send it to, and what should I write?"),
)


@dataclass(slots=True)
class DecisionRecord:
    """Observable, privacy-safe record explaining what Aero decided (never private CoT)."""

    decision_id: str
    task_id: str
    interpreted_goal: str
    context_sources: list[str]
    target_app: str
    candidate_actions: list[dict[str, Any]]
    selected_action: str
    selection_reason_summary: str
    confidence: float
    confidence_band: str  # high | medium | low
    risk_level: str
    permissions_required: str
    requires_approval: bool
    preconditions: list[str] = field(default_factory=list)
    expected_postconditions: list[str] = field(default_factory=list)
    verification_method: str = "result_ok"
    fallback_strategy: str = "clarify_user"
    needs_clarification: bool = False
    clarification_question: str = ""
    mode: str = "deterministic"  # deterministic | model_assisted
    integrity_ok: bool = True
    integrity_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_id": self.decision_id,
            "task_id": self.task_id,
            "interpreted_goal": scrub_secrets(self.interpreted_goal)[:180],
            "context_sources": list(self.context_sources)[:8],
            "target_app": self.target_app,
            "candidate_actions": list(self.candidate_actions)[:5],
            "selected_action": self.selected_action,
            "selection_reason_summary": scrub_secrets(self.selection_reason_summary)[:220],
            "confidence": round(max(0.0, min(1.0, self.confidence)), 3),
            "confidence_band": self.confidence_band,
            "risk_level": self.risk_level,
            "permissions_required": self.permissions_required,
            "requires_approval": self.requires_approval,
            "preconditions": list(self.preconditions)[:5],
            "expected_postconditions": list(self.expected_postconditions)[:5],
            "verification_method": self.verification_method,
            "fallback_strategy": self.fallback_strategy,
            "needs_clarification": self.needs_clarification,
            "clarification_question": self.clarification_question,
            "mode": self.mode,
            "integrity_ok": self.integrity_ok,
            "integrity_reason": self.integrity_reason,
        }


def _confidence_band(score: float) -> str:
    if score >= 0.78:
        return "high"
    if score >= 0.50:
        return "medium"
    return "low"


_CONTEXTUAL_FOLLOWUP_RE = re.compile(
    r"\b(?:this|that|it|here|there|again|resume|continue|reply|draft|send\s+back|same|isko|ise|usko|use|isme|yeh|ye)\b",
    re.I,
)
_GLOBAL_SYSTEM_OR_COMMS_RE = re.compile(
    r"\b(?:shutdown|restart|reboot|lock|sleep|log\s*off|email|gmail|mail|whatsapp|sms|payment|pay|delete|format)\b",
    re.I,
)


def resolve_target_app(text: str, ctx: ContextBundle) -> tuple[str, str]:
    """Bind target application explicitly (user-named app beats default; never leak stale app onto unrelated cmds)."""
    low = (text or "").lower()
    # 1. Explicit browser/app named in current request wins over default/other open apps.
    for br in _BROWSER_NAMES:
        if re.search(rf"\b{br}\b", low):
            return br, f"explicit_app:{br}"
    for app_tok in ("spotify", "antigravity", "vscode", "vlc", "notepad", "excel", "word"):
        if re.search(rf"\b{app_tok}\b", low):
            return app_tok, f"explicit_app:{app_tok}"
    # 2. Never bleed a previous app context onto global system/comms requests (e.g. shutdown, email).
    if _GLOBAL_SYSTEM_OR_COMMS_RE.search(low):
        return "", "global_system_or_comms"
    # 3. Contextual binding for media follow-ups (e.g. "Play Only Music" while Spotify is active).
    if _MEDIA_WORDS_RE.search(low):
        if ctx.active_app in {"spotify", "vlc", "mpv", "brave", "chrome", "edge"}:
            return ctx.active_app, f"context_active_app:{ctx.active_app}"
        for op in ctx.open_apps:
            ol = op.lower()
            if "spotify" in ol:
                return "spotify", "open_window:spotify"
    # 4. Only carry active_app for genuine contextual follow-ups (prevents cross-task contamination).
    if ctx.active_app and _CONTEXTUAL_FOLLOWUP_RE.search(low):
        return ctx.active_app, f"working_context:{ctx.active_app}"
    return "", "unspecified"


class DecisionEngine:
    """Deterministic-first decision engine with bounded model escalation for ambiguous tasks."""

    def __init__(self, *, model_router: Any = None, autonomy_mode: str | AutonomyMode = "review") -> None:
        self.model_router = model_router
        self.autonomy_mode = autonomy_mode

    def decide(
        self,
        user_text: str,
        ctx: ContextBundle,
        *,
        task_id: str = "",
        registry: Any = None,
        mcp_tools: list[dict[str, Any]] | None = None,
        cooldowns: set[str] | frozenset[str] = frozenset(),
        latency_map: dict[str, int] | None = None,
        probe_map: dict[str, dict[str, Any]] | None = None,
        autonomy_mode: str | AutonomyMode | None = None,
        allow_model: bool = False,
        killswitch_stopped: bool = False,
    ) -> DecisionRecord:
        raw = " ".join((user_text or "").split()).strip()
        tid = task_id or f"dec-{uuid.uuid4().hex[:8]}"
        did = f"d-{uuid.uuid4().hex[:8]}"
        eff_mode = autonomy_mode if autonomy_mode is not None else self.autonomy_mode
        target_app, app_reason = resolve_target_app(raw, ctx)

        # 1. Missing critical slots -> clarify instead of guessing.
        for rx, _slot, q in _CRITICAL_SLOTS_RE:
            if rx.match(raw):
                return DecisionRecord(
                    decision_id=did,
                    task_id=tid,
                    interpreted_goal=raw,
                    context_sources=list(ctx.sources),
                    target_app=target_app,
                    candidate_actions=[],
                    selected_action="ask_user",
                    selection_reason_summary=f"Missing required detail ({_slot}) for safe execution.",
                    confidence=0.35,
                    confidence_band="low",
                    risk_level=ActionRiskClass.READ_ONLY.value,
                    permissions_required="readonly",
                    requires_approval=False,
                    fallback_strategy="wait_for_clarification",
                    needs_clarification=True,
                    clarification_question=q,
                    mode="deterministic",
                )

        if not raw or _AMBIGUOUS_ONLY_RE.match(raw):
            return DecisionRecord(
                decision_id=did,
                task_id=tid,
                interpreted_goal=raw or "(empty)",
                context_sources=list(ctx.sources),
                target_app=target_app,
                candidate_actions=[],
                selected_action="ask_user",
                selection_reason_summary="Request lacks an unambiguous target action or object.",
                confidence=0.25,
                confidence_band="low",
                risk_level=ActionRiskClass.READ_ONLY.value,
                permissions_required="readonly",
                requires_approval=False,
                fallback_strategy="wait_for_clarification",
                needs_clarification=True,
                clarification_question="Which specific task or target should I act on?",
                mode="deterministic",
            )

        # 2. Score registered capabilities + optional MCP tools.
        p_lvl = str(ctx.resource_pressure.get("level") or "normal")
        eff_probes = probe_map
        if eff_probes is None and registry is not None:
            eff_probes, _probed_at = get_cached_adapter_probes(registry, ttl_s=15.0)
        ranked, unavail_reason = select_tools(
            raw,
            registry=registry,
            mcp_tools=mcp_tools,
            target_app=target_app,
            pressure_level=p_lvl,
            cooldowns=cooldowns,
            latency_map=latency_map,
            probe_map=eff_probes,
        )

        # Optional bounded model-assisted disambiguation ONLY when ambiguous, allowed, and host isn't critical.
        used_mode = "deterministic"
        if (
            allow_model
            and self.model_router is not None
            and p_lvl != "critical"
            and (not ranked or ranked[0].score < 0.65)
            and hasattr(self.model_router, "decide_risk_hybrid")
        ):
            try:
                _dec = self.model_router.decide_risk_hybrid(raw[:160], context=f"app={target_app}")
                if isinstance(_dec, dict) and _dec.get("model_used"):
                    used_mode = "model_assisted"
            except Exception:
                pass

        if not ranked:
            return DecisionRecord(
                decision_id=did,
                task_id=tid,
                interpreted_goal=raw,
                context_sources=list(ctx.sources),
                target_app=target_app,
                candidate_actions=[],
                selected_action="ask_user",
                selection_reason_summary=f"No matching available capability ({unavail_reason or 'no_match'}).",
                confidence=0.30,
                confidence_band="low",
                risk_level=ActionRiskClass.CRITICAL.value,
                permissions_required="clarify",
                requires_approval=False,
                fallback_strategy="explain_limitation",
                needs_clarification=True,
                clarification_question="I don't have a clear registered tool for that — could you rephrase or pick an app/action?",
                mode=used_mode,
            )

        best: ToolCandidate = ranked[0]
        # Intent Integrity Gate between Decision and Permission Policy (never weaken requested outcome).
        spec_obj = registry.get(best.name) if (registry is not None and hasattr(registry, "get")) else None
        integ = validate_intent_integrity(
            raw,
            selected_skill=best.name,
            permission_tier=best.permission_tier,
            adapter_mode=str(getattr(spec_obj, "adapter_mode", "") or ""),
            available=best.available,
        )
        # Score confidence strictly from observable tool score + app binding bonus (never invented constants).
        app_bonus = 0.12 if (app_reason.startswith("explicit_app:") and "generic_single_overlap_capped" not in best.reasons) else 0.0
        conf = min(0.98, max(0.15, best.score + app_bonus))
        if not best.available:
            conf = min(conf, 0.40)
        band = _confidence_band(conf)

        pol = evaluate_mode_policy(
            mode=eff_mode,
            action_or_skill=best.name,
            permission_tier=best.permission_tier,
            known=True,
            target_app=target_app,
            sensitive_data=ctx.foreground_sensitive,
            killswitch_stopped=killswitch_stopped,
        )

        need_cl = (band == "low") or (not best.available) or bool(integ.force_clarify)
        req_apr = bool(pol.requires_approval or integ.force_approval)
        cl_q = ""
        if integ.force_clarify and integ.clarification_question:
            cl_q = integ.clarification_question
        elif not best.available:
            cl_q = f"'{best.name}' is currently unavailable ({', '.join(best.reasons)}). Should I try a safer alternative?"
        elif band == "low":
            cl_q = f"Did you want to run '{best.name}' on {target_app or 'the active window'}?"

        reason = f"Selected '{best.name}' ({', '.join(best.reasons)})"
        if target_app:
            reason += f"; target={target_app} ({app_reason})"
        if not integ.ok:
            reason += f"; integrity_gate={integ.violation_code}"
        if req_apr:
            reason += f"; approval required ({pol.risk_class.value})"

        return DecisionRecord(
            decision_id=did,
            task_id=tid,
            interpreted_goal=raw,
            context_sources=list(ctx.sources),
            target_app=target_app,
            candidate_actions=[c.to_dict() for c in ranked],
            selected_action="ask_user" if need_cl else best.name,
            selection_reason_summary=reason,
            confidence=conf,
            confidence_band=band,
            risk_level=pol.risk_class.value,
            permissions_required=best.permission_tier,
            requires_approval=req_apr,
            preconditions=[f"tool_available:{best.name}"] + ([f"app_target:{target_app}"] if target_app else []),
            expected_postconditions=[f"verifier_pass:{best.verifier}"],
            verification_method=best.verifier,
            fallback_strategy="escalate_ocr_or_clarify" if best.group == "desktop" else "clarify_user",
            needs_clarification=need_cl,
            clarification_question=cl_q,
            mode=used_mode,
            integrity_ok=integ.ok,
            integrity_reason=integ.reason,
        )
