"""Capability Intelligence layer auditing Aero's existing SkillRegistry & MCP tools.

Read-only metadata & schema validation layer (never modifies skills, policies, or runtime state).
"""

from __future__ import annotations

from collections import Counter
import threading
import time
from typing import Any

from ..autonomy_modes import classify_action_risk
from ..skill_registry import validate_skill_inputs

_PROBE_CACHE_LOCK = threading.Lock()
_PROBE_CACHE: dict[int, tuple[float, float, dict[str, dict[str, Any]]]] = {}

MATURITY_LEVELS: tuple[str, ...] = (
    "unverified",
    "unit_tested",
    "integration_tested",
    "simulated_execution",
    "live_read_only_tested",
    "live_action_tested",
    "end_to_end_verified",
)


def classify_verification_maturity(
    *,
    implemented: bool,
    configured: bool,
    verified_e2e: bool,
    adapter_mode: str = "live",
    permission_tier: str = "reversible_local",
    evidence_level: str = "",
) -> str:
    """Honest verification maturity classification (never inflates callable handlers to verified_e2e)."""
    if verified_e2e:
        return "end_to_end_verified"
    ev = (evidence_level or "").strip().lower()
    if ev in MATURITY_LEVELS:
        return ev
    if not implemented or not configured:
        return "unverified"
    if adapter_mode in {"draft_only", "proposal_only"}:
        return "simulated_execution"
    return "unverified"


def get_cached_adapter_probes(
    registry: Any,
    *,
    ttl_s: float = 15.0,
    force_refresh: bool = False,
    live_probe: bool = False,
) -> tuple[dict[str, dict[str, Any]], float]:
    """Bounded-TTL runtime adapter probe cache (rechecks temporarily unavailable services automatically)."""
    if registry is None:
        return {}, 0.0
    key = id(registry)
    now_m = time.monotonic()
    with _PROBE_CACHE_LOCK:
        hit = _PROBE_CACHE.get(key)
        if not force_refresh and hit is not None and (now_m - hit[0]) < max(0.0, ttl_s):
            return dict(hit[2]), hit[1]
    probe_map: dict[str, dict[str, Any]] = {}
    try:
        from ..skill_registry import probe_skill_adapters

        for row in probe_skill_adapters(registry=registry, live=live_probe):
            nm = str(row.get("name") or "")
            if nm:
                probe_map[nm] = row
    except Exception:
        probe_map = {}
    probed_at = round(time.time(), 3)
    with _PROBE_CACHE_LOCK:
        _PROBE_CACHE[key] = (now_m, probed_at, dict(probe_map))
    return probe_map, probed_at


def invalidate_probe_cache(registry: Any = None) -> None:
    """Clear bounded probe cache so temporary outages are re-probed immediately."""
    with _PROBE_CACHE_LOCK:
        if registry is None:
            _PROBE_CACHE.clear()
        else:
            _PROBE_CACHE.pop(id(registry), None)

_ADAPTER_LIMITATIONS: dict[str, str] = {
    "gated_manual_handoff": "Requires manual human handoff for final submit/send/publish.",
    "draft_only": "Creates draft output only; does not transmit externally.",
    "proposal_only": "Creates pending proposal only; requires human approval before applying.",
    "requires_dep": "Unavailable until optional dependency is installed.",
}


def build_capability_record(
    spec: Any,
    *,
    pressure_level: str = "normal",
    cooldowns: set[str] | frozenset[str] = frozenset(),
    probe_info: dict[str, Any] | None = None,
    probed_at: float | None = None,
) -> dict[str, Any]:
    """Return a structured, truthful contract record for one SkillSpec."""
    name = str(getattr(spec, "name", "") or "")
    group = str(getattr(spec, "group", "") or "")
    desc = str(getattr(spec, "description", "") or "")
    tier = str(getattr(spec, "permission_tier", "reversible_local") or "reversible_local")
    res_cls = str(getattr(spec, "resource_class", "light") or "light")
    verifier = str(getattr(spec, "verifier", "result_ok") or "result_ok")
    adapter = str(getattr(spec, "adapter_mode", "live") or "live")
    req_inputs = list(getattr(spec, "required_inputs", ()) or ())
    in_schema = dict(getattr(spec, "input_schema", {}) or {})
    requires_online = bool(getattr(spec, "requires_online", False))
    idempotent = bool(getattr(spec, "idempotent", False))
    timeout_s = float(getattr(spec, "timeout_s", 10.0) or 10.0)

    risk_cls, reversible, leaves, _why = classify_action_risk(name, permission_tier=tier, known=True)
    pressure = (pressure_level or "normal").strip().lower()
    available = True
    unavail_reason = ""
    limitations: list[str] = []
    if adapter in _ADAPTER_LIMITATIONS:
        limitations.append(_ADAPTER_LIMITATIONS[adapter])
    if requires_online:
        limitations.append("Requires network connectivity.")
    if adapter == "requires_dep":
        available = False
        unavail_reason = "missing_dependency"
    elif name in cooldowns:
        available = False
        unavail_reason = "provider_or_tool_cooldown"
    elif pressure == "critical" and res_cls == "heavy":
        available = False
        unavail_reason = "paused_critical_resource_pressure"
        limitations.append("Temporarily paused under critical RAM/commit pressure.")

    configured = True
    reachable = adapter != "gated_manual_handoff"
    verified_e2e = False
    verified_task_id = ""
    verified_at: Any = None
    verified_evidence_keys: list[str] = []
    implemented = callable(getattr(spec, "handler", None))
    adapter_note = ""
    temporarily_unavailable = False
    permanently_unsupported = adapter == "requires_dep" or not implemented
    if not implemented:
        available = False
        unavail_reason = "missing_handler"
        limitations.append("Skill handler is not callable.")
    if name in cooldowns or (pressure == "critical" and res_cls == "heavy"):
        temporarily_unavailable = True
    if isinstance(probe_info, dict):
        implemented = bool(probe_info.get("implemented", implemented))
        configured = bool(probe_info.get("configured", True))
        reachable = bool(probe_info.get("reachable", reachable))
        verified_e2e = bool(probe_info.get("verified_e2e", False))
        verified_task_id = str(probe_info.get("verified_task_id") or "")
        verified_at = probe_info.get("verified_at")
        verified_evidence_keys = list(probe_info.get("verified_evidence_keys") or [])
        adapter_note = str(probe_info.get("note") or "")[:140]
        if not implemented:
            available = False
            permanently_unsupported = True
            unavail_reason = "not_implemented"
        elif not configured:
            available = False
            temporarily_unavailable = True
            unavail_reason = "adapter_unconfigured"
            if adapter_note:
                limitations.append(adapter_note)
        elif adapter == "live" and not reachable:
            temporarily_unavailable = True

    maturity = classify_verification_maturity(
        implemented=implemented,
        configured=configured,
        verified_e2e=verified_e2e,
        adapter_mode=adapter,
        permission_tier=tier,
    )

    preconditions = [f"input:{k}" for k in req_inputs]
    if requires_online:
        preconditions.append("network:online")
    if res_cls == "heavy":
        preconditions.append("resources:not_critical")
    missing_prereqs: list[str] = []
    if not implemented:
        missing_prereqs.append("callable_handler")
    if not configured:
        missing_prereqs.append(adapter_note or "adapter_configuration")
    elif adapter == "live" and not reachable:
        missing_prereqs.append(adapter_note or "service_reachability")
    if pressure == "critical" and res_cls == "heavy":
        missing_prereqs.append("ram_commit_headroom")
    if not verified_e2e:
        missing_prereqs.append("live_postcondition_evidence")

    return {
        "name": name,
        "group": group,
        "description": desc[:160],
        "supported_task_types": [group] if group else [],
        "required_inputs": req_inputs,
        "input_schema": in_schema,
        "permission_tier": tier,
        "risk_class": risk_cls.value,
        "reversible": reversible,
        "data_leaves_machine": leaves,
        "adapter_mode": adapter,
        "implemented": implemented,
        "configured": configured,
        "reachable": reachable,
        "verified_e2e": verified_e2e,
        "verified_task_id": verified_task_id,
        "verified_at": verified_at,
        "verified_evidence_keys": verified_evidence_keys,
        "missing_prerequisites": missing_prereqs,
        "verification_maturity": maturity,
        "temporarily_unavailable": temporarily_unavailable,
        "permanently_unsupported": permanently_unsupported,
        "probed_at": probed_at,
        "adapter_note": adapter_note,
        "available": available,
        "availability_reason": unavail_reason or "ready",
        "resource_class": res_cls,
        "timeout_s": timeout_s,
        "idempotent": idempotent,
        "preconditions": preconditions,
        "expected_postconditions": [f"verifier:{verifier}"],
        "verification_method": verifier,
        "limitations": limitations,
    }


def audit_capabilities(
    registry: Any,
    *,
    pressure_level: str = "normal",
    cooldowns: set[str] | frozenset[str] = frozenset(),
    use_adapter_probe: bool = False,
    live_probe: bool = False,
) -> dict[str, Any]:
    """Audit every registered skill in SkillRegistry and return coverage & gap summary."""
    raw_specs: list[Any] = []
    if registry is not None and hasattr(registry, "_skills") and isinstance(registry._skills, dict):
        raw_specs = list(registry._skills.values())
    probe_map: dict[str, dict[str, Any]] = {}
    probed_at: float | None = None
    if use_adapter_probe and registry is not None:
        probe_map, probed_at = get_cached_adapter_probes(registry, live_probe=live_probe)
    records = [
        build_capability_record(
            sp,
            pressure_level=pressure_level,
            cooldowns=cooldowns,
            probe_info=probe_map.get(str(getattr(sp, "name", "") or "")),
            probed_at=probed_at,
        )
        for sp in sorted(raw_specs, key=lambda x: str(getattr(x, "name", "")))
    ]
    groups = dict(Counter(r["group"] for r in records))
    adapters = dict(Counter(r["adapter_mode"] for r in records))
    maturity_dist = dict(Counter(r["verification_maturity"] for r in records))
    unavailable = [
        {"name": r["name"], "reason": r["availability_reason"], "limitations": r["limitations"]}
        for r in records
        if not r["available"]
    ]
    restricted = [
        {"name": r["name"], "adapter_mode": r["adapter_mode"], "reason": r["limitations"][0] if r["limitations"] else r["adapter_mode"]}
        for r in records
        if r["adapter_mode"] != "live"
    ]
    unconfigured = [r["name"] for r in records if not r["configured"]]
    unreachable = [r["name"] for r in records if not r["reachable"]]
    verified_e2e = [r["name"] for r in records if r["verified_e2e"]]
    return {
        "total": len(records),
        "available_count": len(records) - len(unavailable),
        "unavailable_count": len(unavailable),
        "unconfigured_count": len(unconfigured),
        "unreachable_count": len(unreachable),
        "verified_e2e_count": len(verified_e2e),
        "verification_maturity": maturity_dist,
        "probed_at": probed_at,
        "adapter_probe_used": bool(probe_map),
        "pressure_level": (pressure_level or "normal").strip().lower(),
        "groups": groups,
        "adapter_modes": adapters,
        "unavailable": unavailable,
        "restricted_count": len(restricted),
        "capabilities": records,
    }


def validate_candidate_params(registry: Any, skill_name: str, params: dict[str, Any] | None) -> tuple[bool, str]:
    """Validate candidate arguments against SkillSpec input_schema/required_inputs."""
    if registry is None or not hasattr(registry, "get"):
        return False, "Skill registry unavailable."
    spec = registry.get(skill_name)
    if spec is None:
        return False, f"Unregistered skill '{skill_name}'."
    return validate_skill_inputs(spec, params if isinstance(params, dict) else {})


def register_core_cognitive_skills(registry: Any) -> list[str]:
    """Register metadata for real-backed core desktop/safety skills absent from default registry.

    Does NOT create unimplemented stubs:
    - desktop.screenshot wraps screen_find.capture_screen_frame(allow_sensitive=False)
    - desktop.resume_work wraps work_resume.list_unfinished_work()
    - system.shutdown is gated_manual_handoff + financial_destructive (never shuts down autonomously)
    """
    from ..skill_registry import SkillSpec

    added: list[str] = []
    if registry is None or not hasattr(registry, "get") or not hasattr(registry, "register"):
        return added

    def _screenshot_handler(_p: dict[str, Any], _c: dict[str, Any]) -> dict[str, Any]:
        from ..screen_find import capture_screen_frame

        snap = capture_screen_frame(allow_sensitive=False)
        if snap is None:
            return {"ok": False, "error": "Screenshot blocked (sensitive window or capture unavailable)."}
        return {"ok": True, "evidence": {"captured": True}}

    def _resume_work_handler(p: dict[str, Any], _c: dict[str, Any]) -> dict[str, Any]:
        from ..work_resume import list_unfinished_work

        items = list_unfinished_work(query=str(p.get("query") or ""), limit=3)
        if not items:
            return {"ok": False, "error": "No resumable task found."}
        return {"ok": True, "items": items, "evidence": {"count": len(items)}}

    def _shutdown_handler(_p: dict[str, Any], _c: dict[str, Any]) -> dict[str, Any]:
        return {
            "ok": False,
            "status": "approval_required",
            "message": "Shutdown requires explicit human confirmation (never executed autonomously).",
        }

    specs = (
        SkillSpec(
            name="desktop.screenshot",
            group="desktop",
            description="Take a screenshot of the current screen locally (sensitive-window guarded)",
            input_schema={"destination": "str"},
            output_schema={"captured": "bool"},
            permission_tier="readonly",
            requires_online=False,
            resource_class="light",
            timeout_s=10.0,
            idempotent=True,
            verifier="result_ok",
            handler=_screenshot_handler,
            adapter_mode="live",
        ),
        SkillSpec(
            name="desktop.resume_work",
            group="desktop",
            description="Resume unfinished work adhura kaam mission goal project reopen complete",
            input_schema={"query": "str"},
            output_schema={"items": "list"},
            permission_tier="reversible_local",
            requires_online=False,
            resource_class="light",
            timeout_s=15.0,
            idempotent=False,
            verifier="result_ok",
            handler=_resume_work_handler,
            adapter_mode="live",
        ),
        SkillSpec(
            name="system.shutdown",
            group="desktop",
            description="Shutdown power off turn off PC computer (critical approval required)",
            input_schema={},
            output_schema={"status": "str"},
            permission_tier="financial_destructive",
            requires_online=False,
            resource_class="light",
            timeout_s=5.0,
            idempotent=False,
            verifier="result_ok",
            handler=_shutdown_handler,
            adapter_mode="gated_manual_handoff",
        ),
    )
    for sp in specs:
        if registry.get(sp.name) is None:
            registry.register(sp)
            added.append(sp.name)
    return added
