"""Central CognitiveCore orchestrating Understand -> Context -> Decide -> Select -> Verify -> Reflect -> Learn."""

from __future__ import annotations

import json
import os
import threading
import time
from enum import Enum
from pathlib import Path
from typing import Any, Callable

from ..brain import DEFAULT_HOME_DIR, scrub_secrets
from .context_bundle import ContextBundle, build_context_bundle
from .decision_engine import DecisionEngine, DecisionRecord
from .reflection import ReflectionEngine, ReflectionResult

DEFAULT_TRACE_PATH = DEFAULT_HOME_DIR / "runs" / "cognitive_trace.jsonl"
_MAX_TRACE_BYTES = 1_048_576


class CognitiveMode(str, Enum):
    OFF = "off"
    SHADOW = "shadow"
    ON = "on"


def resolve_cognitive_mode(raw: str | None = None) -> CognitiveMode:
    """Resolve AERO_COGNITIVE_CORE env flag (defaults safely to 'shadow')."""
    val = ((os.environ.get("AERO_COGNITIVE_CORE") if raw is None else raw) or "shadow").strip().lower()
    if val in {"off", "0", "false", "disabled"}:
        return CognitiveMode.OFF
    if val in {"on", "1", "true", "active"}:
        return CognitiveMode.ON
    return CognitiveMode.SHADOW


class CognitiveCore:
    """Single thin coordinator wrapping Aero's existing modules with bounded, CoT-free tracing."""

    def __init__(
        self,
        *,
        memory: Any = None,
        registry: Any = None,
        context_mgr: Any = None,
        mission_store: Any = None,
        model_router: Any = None,
        trace_path: Path | None = None,
        mode: str | CognitiveMode | None = None,
    ) -> None:
        self.memory = memory
        self.registry = registry
        self.context_mgr = context_mgr
        self.mission_store = mission_store
        self.decision_engine = DecisionEngine(model_router=model_router)
        self.reflection_engine = ReflectionEngine()
        self.trace_path = Path(trace_path) if trace_path is not None else DEFAULT_TRACE_PATH
        self._explicit_mode = resolve_cognitive_mode(mode.value if isinstance(mode, CognitiveMode) else mode) if mode is not None else None
        self._lock = threading.Lock()
        self._last_decision: dict[str, Any] | None = None
        self._last_reflection: dict[str, Any] | None = None
        self._last_disagreement: dict[str, Any] | None = None
        self._last_execution: dict[str, Any] | None = None
        self._cap_cache: tuple[float, dict[str, Any], list[str]] | None = None
        self._trace_count = 0

    @property
    def mode(self) -> CognitiveMode:
        return self._explicit_mode if self._explicit_mode is not None else resolve_cognitive_mode()

    def _append_trace(self, entry: dict[str, Any]) -> None:
        try:
            self.trace_path.parent.mkdir(parents=True, exist_ok=True)
            if self.trace_path.is_file() and self.trace_path.stat().st_size > _MAX_TRACE_BYTES:
                bak = self.trace_path.with_suffix(".jsonl.1")
                self.trace_path.replace(bak)
            line = json.dumps(entry, ensure_ascii=False)
            line = scrub_secrets(line)
            with self._lock:
                with self.trace_path.open("a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
                self._trace_count += 1
        except Exception:
            pass

    def process_request(
        self,
        user_text: str,
        *,
        task_id: str = "",
        autonomy_mode: str = "review",
        open_apps: list[str] | tuple[str, ...] = (),
        screen_title: str = "",
        screen_sensitive: bool = False,
        mcp_tools: list[dict[str, Any]] | None = None,
        pressure: dict[str, Any] | None = None,
        allow_model: bool = False,
        killswitch_stopped: bool = False,
        execute_fn: Callable[[DecisionRecord, ContextBundle], dict[str, Any]] | None = None,
        propose_on_failure: bool = True,
        router_action: str = "",
        router_disagreement: str = "",
    ) -> dict[str, Any]:
        """Run one bounded closed loop and log a scrubbed cognitive trace record."""
        t0 = time.perf_counter()
        cur_mode = self.mode
        if cur_mode == CognitiveMode.OFF:
            return {"mode": "off", "skipped": True}

        ctx = build_context_bundle(
            user_text,
            context_mgr=self.context_mgr,
            memory=self.memory,
            mission_store=self.mission_store,
            screen_title=screen_title,
            screen_sensitive=screen_sensitive,
            open_apps=open_apps,
            pressure=pressure,
            include_unfinished=False,
        )
        dec = self.decision_engine.decide(
            user_text,
            ctx,
            task_id=task_id,
            registry=self.registry,
            mcp_tools=mcp_tools,
            autonomy_mode=autonomy_mode,
            allow_model=allow_model,
            killswitch_stopped=killswitch_stopped,
        )
        pre_ref = self.reflection_engine.reflect_before(
            goal=dec.interpreted_goal,
            target_app=dec.target_app,
            selected_action=dec.selected_action,
            confidence_band=dec.confidence_band,
            requires_approval=dec.requires_approval,
            killswitch_stopped=killswitch_stopped,
        )

        exec_out: dict[str, Any] | None = None
        post_ref: ReflectionResult | None = None
        learning_res: dict[str, Any] | None = None
        # In shadow mode we NEVER trigger execute_fn; shadow only observes & traces!
        if cur_mode == CognitiveMode.ON and pre_ref.verdict == "proceed" and execute_fn is not None:
            raw_exec = execute_fn(dec, ctx) or {}
            exec_out = {
                "ok": bool(raw_exec.get("ok")),
                "verified": raw_exec.get("verified"),
                "error": scrub_secrets(str(raw_exec.get("error") or ""))[:180],
                "side_effect_attempted": bool(raw_exec.get("side_effect_attempted", False)),
                "idempotent": bool(raw_exec.get("idempotent", False)),
            }
            post_ref = self.reflection_engine.reflect_after(
                action=dec.selected_action,
                ok=exec_out["ok"],
                verified=exec_out["verified"],
                error_detail=exec_out["error"],
                idempotent=exec_out["idempotent"],
                side_effect_attempted=exec_out["side_effect_attempted"],
                evidence=dict(raw_exec.get("evidence") or {}),
            )
            if propose_on_failure and post_ref.verdict in {"failed", "unknown"}:
                learning_res = self.reflection_engine.propose_learning(
                    memory=self.memory,
                    command=user_text,
                    error_detail=exec_out["error"] or post_ref.summary,
                    task_name=dec.selected_action,
                    context={"app": dec.target_app, "recovery": post_ref.recovery_action},
                )
                if isinstance(learning_res, dict) and learning_res.get("item_id"):
                    post_ref.learning_proposal_id = str(learning_res["item_id"])

        elapsed_ms = int(round((time.perf_counter() - t0) * 1000.0))
        dec_dict = dec.to_dict()
        ref_dict = (post_ref or pre_ref).to_dict()
        disagree_rec: dict[str, Any] | None = None
        if router_action or router_disagreement:
            disagree_rec = {
                "router_action": scrub_secrets(str(router_action or ""))[:120],
                "cognitive_action": dec.selected_action,
                "reason": scrub_secrets(str(router_disagreement or ""))[:160],
            }
        trace = {
            "ts": round(time.time(), 3),
            "mode": cur_mode.value,
            "latency_ms": elapsed_ms,
            "context": ctx.to_summary_dict(),
            "decision": dec_dict,
            "pre_reflection": pre_ref.to_dict(),
            "execution": exec_out,
            "post_reflection": post_ref.to_dict() if post_ref is not None else None,
            "learning_proposed": bool(learning_res and learning_res.get("ok")),
            "router_disagreement": disagree_rec,
        }
        self._append_trace(trace)
        with self._lock:
            self._last_decision = dec_dict
            self._last_reflection = ref_dict
            self._last_execution = dict(exec_out) if exec_out is not None else None
            if disagree_rec is not None:
                self._last_disagreement = disagree_rec

        return {
            "mode": cur_mode.value,
            "context": ctx,
            "decision": dec,
            "pre_reflection": pre_ref,
            "execution": exec_out,
            "post_reflection": post_ref,
            "learning_proposal": learning_res,
            "latency_ms": elapsed_ms,
        }

    def get_status_snapshot(self) -> dict[str, Any]:
        """Return honest, measured Cognitive Core state for Dashboard / CLI (zero fabricated scores)."""
        with self._lock:
            last_d = dict(self._last_decision) if self._last_decision else None
            last_r = dict(self._last_reflection) if self._last_reflection else None
            last_dis = dict(self._last_disagreement) if self._last_disagreement else None
            last_ex = dict(self._last_execution) if self._last_execution else None
            cap_cache = self._cap_cache
            t_cnt = self._trace_count
        pending_learning = 0
        if self.memory is not None:
            try:
                from ..learning import LearningEngine

                summ = LearningEngine(self.memory).status_summary()
                pending_learning = sum(
                    int(v.get("pending") or 0) for v in summ.values() if isinstance(v, dict)
                )
            except Exception:
                pending_learning = 0
        cap_summary: dict[str, Any] = {}
        missing_caps: list[str] = []
        now_m = time.monotonic()
        if self.registry is not None:
            if cap_cache is not None and (now_m - cap_cache[0]) < 30.0:
                cap_summary, missing_caps = dict(cap_cache[1]), list(cap_cache[2])
            else:
                try:
                    from ..resources import assess_resource_pressure
                    from .capability_intel import audit_capabilities

                    p_lvl = str((assess_resource_pressure() or {}).get("level") or "normal")
                    aud = audit_capabilities(self.registry, pressure_level=p_lvl, use_adapter_probe=True, live_probe=False)
                    _prio_names = (
                        "desktop.open_app",
                        "desktop.screenshot",
                        "desktop.resume_work",
                        "desktop.media_control",
                        "browser.read_url",
                    )
                    _cap_by_name = {r["name"]: r for r in aud.get("capabilities") or []}
                    _prio_rows = [
                        {
                            "name": pn,
                            "maturity": _cap_by_name[pn]["verification_maturity"],
                            "configured": bool(_cap_by_name[pn]["configured"]),
                            "reachable": bool(_cap_by_name[pn]["reachable"]),
                            "verified_at": _cap_by_name[pn].get("verified_at"),
                            "missing": list(_cap_by_name[pn].get("missing_prerequisites") or [])[:2],
                        }
                        for pn in _prio_names
                        if pn in _cap_by_name
                    ]
                    cap_summary = {
                        "total": aud["total"],
                        "available_count": aud["available_count"],
                        "unavailable_count": aud["unavailable_count"],
                        "unconfigured_count": aud["unconfigured_count"],
                        "unreachable_count": aud["unreachable_count"],
                        "verified_e2e_count": aud["verified_e2e_count"],
                        "verification_maturity": aud.get("verification_maturity", {}),
                        "priority_skills": _prio_rows,
                        "probed_at": aud.get("probed_at"),
                        "restricted_count": aud["restricted_count"],
                        "adapter_modes": aud["adapter_modes"],
                        "adapter_probe_used": aud["adapter_probe_used"],
                        "pressure_level": aud["pressure_level"],
                    }
                    missing_caps = [f"{u['name']} ({u['reason']})" for u in aud["unavailable"][:8]]
                    with self._lock:
                        self._cap_cache = (now_m, dict(cap_summary), list(missing_caps))
                except Exception:
                    pass
        return {
            "mode": self.mode.value,
            "active": last_d is not None,
            "trace_count": t_cnt,
            "last_decision": last_d,
            "last_reflection": last_r,
            "last_disagreement": last_dis,
            "last_execution": last_ex,
            "pending_learning_count": pending_learning,
            "capability_summary": cap_summary,
            "missing_capabilities": missing_caps,
        }


_SHARED_CORE: CognitiveCore | None = None
_SHARED_LOCK = threading.Lock()


def get_shared_core(*, memory: Any = None, registry: Any = None) -> CognitiveCore:
    global _SHARED_CORE
    with _SHARED_LOCK:
        if _SHARED_CORE is None:
            _SHARED_CORE = CognitiveCore(memory=memory, registry=registry)
        else:
            if memory is not None and _SHARED_CORE.memory is None:
                _SHARED_CORE.memory = memory
            if registry is not None and _SHARED_CORE.registry is None:
                _SHARED_CORE.registry = registry
        return _SHARED_CORE
