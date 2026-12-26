"""Capability-scored ToolSelector over Aero's existing SkillRegistry and cached MCP tools."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from ..autonomy_modes import ActionRiskClass, classify_action_risk
from .intent_integrity import detect_requested_outcome

_WORD_RE = re.compile(r"[a-z0-9\u0900-\u097f]{2,}")
_STOPWORDS = frozenset({
    "the", "and", "for", "with", "into", "from", "this", "that", "your", "please",
    "now", "then", "also", "all", "any", "are", "can", "will", "not", "but",
    "across", "over", "under", "about", "using", "via", "karo", "kar", "do",
    "me", "mein", "par", "pe", "ko", "se", "hi", "to", "in", "on", "at", "of",
})
_ALIAS_BONUS_SKILLS: dict[str, tuple[str, ...]] = {
    "send_email": ("email.send",),
    "draft_email": ("email.draft",),
    "review_email": ("email.read_inbox", "email.verify_recipient"),
    "shutdown": ("system.shutdown",),
    "screenshot": ("desktop.screenshot",),
    "resume_work": ("desktop.resume_work",),
    "open_app": ("desktop.open_app",),
    "pause_media": ("desktop.media_control", "desktop.local_player_control"),
    "play_media": ("desktop.media_control", "desktop.media_resume", "desktop.media_play"),
}
_INCOMPATIBLE_BY_OUTCOME: dict[str, frozenset[str]] = {
    "open_app": frozenset({"browser.profile_status", "browser.extract", "browser.read_url", "browser.click", "browser.fill"}),
    "pause_media": frozenset({"browser.profile_status", "browser.extract", "browser.read_url", "browser.click", "browser.fill", "desktop.media_search"}),
}
_RISK_ORDER = {
    ActionRiskClass.READ_ONLY: 0,
    ActionRiskClass.LOW_RISK: 1,
    ActionRiskClass.MEDIUM_RISK: 2,
    ActionRiskClass.HIGH_RISK: 3,
    ActionRiskClass.CRITICAL: 4,
}


@dataclass(frozen=True, slots=True)
class ToolCandidate:
    """One ranked tool/skill option with declared contract, availability, and risk."""

    name: str
    source: str  # skill_registry | mcp
    group: str
    description: str
    score: float
    risk_class: str
    permission_tier: str
    available: bool
    resource_class: str
    verifier: str
    expected_latency_ms: int | None
    reasons: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "source": self.source,
            "group": self.group,
            "score": round(self.score, 3),
            "risk_class": self.risk_class,
            "permission_tier": self.permission_tier,
            "available": self.available,
            "resource_class": self.resource_class,
            "verifier": self.verifier,
            "expected_latency_ms": self.expected_latency_ms,
            "reasons": list(self.reasons),
        }


def _tokens(text: str) -> set[str]:
    return {t for t in _WORD_RE.findall((text or "").lower()) if t not in _STOPWORDS}


def select_tools(
    goal: str,
    *,
    registry: Any = None,
    mcp_tools: list[dict[str, Any]] | None = None,
    target_app: str = "",
    pressure_level: str = "normal",
    cooldowns: set[str] | frozenset[str] = frozenset(),
    latency_map: dict[str, int] | None = None,
    probe_map: dict[str, dict[str, Any]] | None = None,
    top_k: int = 5,
    min_score: float = 0.22,
) -> tuple[list[ToolCandidate], str]:
    """Score registered skills & cached MCP tools without keyword-only blind picking.

    Returns (ranked_candidates, unavailable_reason).
    """
    goal_toks = _tokens(goal)
    if not goal_toks:
        return [], "empty_goal"
    app_tok = (target_app or "").strip().lower()
    req_outcome = detect_requested_outcome(goal)
    alias_targets = _ALIAS_BONUS_SKILLS.get(req_outcome, ())

    pressure = (pressure_level or "normal").strip().lower()
    lat = latency_map if isinstance(latency_map, dict) else {}
    raw_specs: list[Any] = []
    if registry is not None:
        if hasattr(registry, "_skills") and isinstance(registry._skills, dict):
            raw_specs = list(registry._skills.values())
        elif hasattr(registry, "list_specs"):
            raw_specs = list(registry.list_specs())

    cands: list[ToolCandidate] = []
    for sp in raw_specs:
        if isinstance(sp, dict):
            name = str(sp.get("name") or "")
            group = str(sp.get("group") or "")
            desc = str(sp.get("description") or "")
            tier = str(sp.get("permission_tier") or "reversible_local")
            res_cls = str(sp.get("resource_class") or "light")
            verifier = str(sp.get("verifier") or "result_ok")
            adapter = str(sp.get("adapter_mode") or "live")
        else:
            name = str(getattr(sp, "name", "") or "")
            group = str(getattr(sp, "group", "") or "")
            desc = str(getattr(sp, "description", "") or "")
            tier = str(getattr(sp, "permission_tier", "reversible_local") or "reversible_local")
            res_cls = str(getattr(sp, "resource_class", "light") or "light")
            verifier = str(getattr(sp, "verifier", "result_ok") or "result_ok")
            adapter = str(getattr(sp, "adapter_mode", "live") or "live")
        if not name:
            continue
        # Hard-reject outcome-incompatible tools before scoring (e.g. open chrome != browser.profile_status, pause != browser.extract).
        if name in _INCOMPATIBLE_BY_OUTCOME.get(req_outcome, ()):
            continue
        if not callable(getattr(sp, "handler", None)) and not isinstance(sp, dict):
            continue
        hay_toks = _tokens(f"{name.replace('.', ' ').replace('_', ' ')} {group} {desc}")
        # Overlap MUST come from goal tokens (or explicit outcome alias), NEVER from leaked active_app alone!
        overlap = len(goal_toks & hay_toks)
        alias_hit = name in alias_targets
        if overlap == 0 and not alias_hit:
            continue
        base_score = min(0.75, overlap / max(1, min(len(goal_toks), 4)) * 0.75) if overlap > 0 else 0.0
        reasons = [f"overlap:{overlap}"] if overlap > 0 else []
        if alias_hit:
            base_score += 0.42 if req_outcome == "play_media" else 0.56
            reasons.append(f"outcome_alias:{req_outcome}")

        # Prevent generic 1-word overlap (or bare single-noun queries like "chrome") from dominating without an explicit outcome alias.
        app_matched = bool(app_tok and app_tok in f"{name} {group} {desc}".lower())
        bare_single = (len(goal_toks) == 1) and not alias_hit
        if bare_single or (overlap == 1 and not alias_hit and not app_matched):
            base_score = min(base_score, 0.30)
            reasons.append("generic_single_overlap_capped")

        # Browser playback uses OS/CDP media keys, not desktop.local_player_control (VLC/WMP/mpv).
        if req_outcome == "pause_media" and app_tok in {"chrome", "brave", "edge", "firefox"} and name == "desktop.local_player_control":
            base_score -= 0.30
            reasons.append("penalized_local_player_for_browser")

        # Intent integrity penalty: never let lower-risk draft/read outrank send/delete/publish!
        if req_outcome == "send_email" and name != "email.send" and ("email" in name or adapter == "draft_only"):
            base_score -= 0.55
            reasons.append("penalized_send_downgrade")
        elif req_outcome == "delete" and tier == "readonly":
            base_score -= 0.55
            reasons.append("penalized_delete_downgrade")
        elif req_outcome == "publish" and (adapter == "draft_only" or "draft" in name):
            base_score -= 0.55
            reasons.append("penalized_publish_downgrade")

        if app_matched and not bare_single:
            base_score += 0.18
            reasons.append(f"app_match:{app_tok}")

        p_info = probe_map.get(name) if isinstance(probe_map, dict) else None
        available = (adapter != "requires_dep") and (name not in cooldowns)
        if isinstance(p_info, dict):
            if not p_info.get("implemented", True):
                available = False
                reasons.append("not_implemented")
            elif not p_info.get("configured", True):
                available = False
                reasons.append("adapter_unconfigured")
            elif adapter == "live" and not p_info.get("reachable", True):
                available = False
                reasons.append("service_unreachable")
            if p_info.get("verified_e2e"):
                base_score += 0.03
                reasons.append("verified_e2e")
        if pressure == "critical" and res_cls == "heavy":
            available = False
            reasons.append("paused_critical_pressure")
        elif pressure == "constrained" and res_cls == "heavy":
            base_score -= 0.2
            reasons.append("penalized_constrained_pressure")
        if not available:
            base_score -= 0.45
            if adapter == "requires_dep":
                reasons.append("requires_dep")
            if name in cooldowns:
                reasons.append("cooldown")

        risk_cls, _rev, _egress, _why = classify_action_risk(name, permission_tier=tier, known=True)
        # Mild preference for safer equivalent options without hiding gated capabilities.
        base_score += max(0.0, (4 - _RISK_ORDER.get(risk_cls, 4)) * 0.025)
        if name in lat and lat[name] <= 500:
            base_score += 0.04
            reasons.append("low_latency")

        final_s = round(max(0.0, min(1.0, base_score)), 3)
        if final_s >= min_score:
            cands.append(
                ToolCandidate(
                    name=name,
                    source="skill_registry",
                    group=group,
                    description=desc[:120],
                    score=final_s,
                    risk_class=risk_cls.value,
                    permission_tier=tier,
                    available=available,
                    resource_class=res_cls,
                    verifier=verifier,
                    expected_latency_ms=int(lat[name]) if name in lat else None,
                    reasons=tuple(reasons),
                )
            )

    for mt in mcp_tools or []:
        if not isinstance(mt, dict):
            continue
        m_name = str(mt.get("name") or "")
        m_desc = str(mt.get("description") or "")
        if not m_name:
            continue
        hay_toks = _tokens(f"{m_name.replace('.', ' ').replace('_', ' ')} {m_desc}")
        overlap = len(goal_toks & hay_toks)
        if overlap == 0:
            continue
        score = min(0.7, overlap / max(1, min(len(goal_toks), 4)) * 0.7)
        available = (m_name not in cooldowns) and bool(mt.get("available", True))
        if not available:
            score -= 0.35
        risk_cls, _rev, _egress, _why = classify_action_risk("mcp_call", known=True)
        if score >= min_score:
            cands.append(
                ToolCandidate(
                    name=m_name,
                    source="mcp",
                    group="mcp",
                    description=m_desc[:120],
                    score=round(max(0.0, min(1.0, score)), 3),
                    risk_class=risk_cls.value,
                    permission_tier="external_comms",
                    available=available,
                    resource_class="light",
                    verifier="result_ok",
                    expected_latency_ms=int(lat[m_name]) if m_name in lat else None,
                    reasons=(f"mcp_overlap:{overlap}",),
                )
            )

    cands.sort(key=lambda c: (-int(c.available), -c.score, _RISK_ORDER.get(ActionRiskClass(c.risk_class), 4), c.name))
    ranked = cands[: max(1, min(10, int(top_k)))]
    if not ranked:
        return [], "capability_unavailable"
    if not any(c.available for c in ranked):
        return ranked, "capability_temporarily_unavailable"
    return ranked, ""
