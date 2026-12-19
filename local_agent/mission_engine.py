"""Unified resumable Mission Orchestrator for Aero 3.0.

Reuses planner._topo_order(), resources.ExecutionBudget, skill_registry,
permission_policy, task_state, and verification_engine.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import re
import threading
import time
from typing import Any

from . import permission_policy, planner, resources, verification_engine
from .artifact_store import ArtifactStore
from .skill_registry import SkillRegistry, build_default_registry, validate_skill_inputs
from .task_state import DEFAULT_MISSIONS_DB_PATH, TaskStateStore

MAX_STEP_RETRIES = 3
MIN_STEP_TIMEOUT_S = 1.0
MAX_STEP_TIMEOUT_S = 180.0
MAX_PLAN_STEPS = 12
_EXPLICIT_STATUS_RE = re.compile(
    r"\b(?:system\s+status|host\s+status|resource(?:s|\s+status)?|ram\b|vram\b|cpu\b|battery|disk\s+space|system\s+health)\b",
    re.I,
)


def _make_idempotency_key(task_id: str, step_id: str, skill: str, params: dict[str, Any]) -> str:
    raw = f"{task_id}:{step_id}:{skill}:{sorted((str(k), str(v)) for k, v in (params or {}).items())}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _resolve_placeholders(
    obj: Any,
    outputs_by_step: dict[str, dict[str, Any]],
    artifacts_by_step: dict[str, list[dict[str, Any]]] | None = None,
    artifact_store: ArtifactStore | None = None,
) -> Any:
    """Resolve '$step.<step_id>.<field>' and '$artifact.<step_id|latest>.<kind|path|id>' refs."""
    if isinstance(obj, str) and obj.startswith("$step."):
        parts = obj.split(".", 2)
        if len(parts) == 3:
            _prefix, sid, fld = parts
            src = outputs_by_step.get(sid) or {}
            if fld in src:
                return src[fld]
        return ""
    if isinstance(obj, str) and obj.startswith("$artifact."):
        parts = obj.split(".", 2)
        if len(parts) == 3:
            _prefix, sid, selector = parts
            sel = selector.strip().lower()
            cand: dict[str, Any] | None = None
            if sid == "latest" and artifact_store is not None:
                cand = artifact_store.resolve_artifact(kind="" if sel in {"path", "id", "any"} else sel, verified_only=True)
            elif artifacts_by_step:
                step_arts = list(artifacts_by_step.get(sid) or [])
                if sel in {"path", "id", "any"} and step_arts:
                    cand = step_arts[0]
                else:
                    cand = next((a for a in step_arts if str(a.get("kind") or "").lower() == sel), None)
            if cand is not None:
                if sel == "id":
                    return str(cand.get("artifact_id") or "")
                return str(cand.get("file_path") or cand.get("url") or cand.get("artifact_id") or "")
        return ""
    if isinstance(obj, dict):
        return {k: _resolve_placeholders(v, outputs_by_step, artifacts_by_step, artifact_store) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_resolve_placeholders(v, outputs_by_step, artifacts_by_step, artifact_store) for v in obj]
    return obj


def _build_deterministic_steps(goal: str) -> tuple[dict[str, Any], list[str], list[dict[str, Any]]]:
    """Map common high-value goals into validated multi-skill step plans without needing LLM."""
    raw = " ".join((goal or "").split()).strip()
    low = raw.lower()

    if any(tok in low for tok in ("application tracker", "job tracker", "tracker summary", "daily job summary")):
        steps = [
            {
                "step_id": "tracker_summary",
                "title": "Build daily 9-status job application tracker summary",
                "skill": "jobs.tracker_summary",
                "params": {},
                "depends_on": [],
            }
        ]
        return {"domain": "job_tracker"}, [], steps

    if any(tok in low for tok in ("job", "autocad", "resume", "cover letter", "naukri", "indeed")) and "post" not in low:
        m_role = re.search(r"\b(?:find|search|suitable)\s+(?:suitable\s+)?([a-z0-9 +#-]+?)\s+(?:jobs?|roles?|openings?)\b", raw, re.I)
        role = (m_role.group(1).strip() if m_role else "").strip()
        if not role and "autocad" in low:
            role = "AutoCAD"
        m_loc = re.search(r"\bin\s+([a-z][a-z ]{1,24})(?:,|\band\b|\bfor\b|$)", raw, re.I)
        if m_loc:
            loc = m_loc.group(1).strip().title()
            loc_source = "user"
        else:
            from .job_assistant import resolve_default_job_location

            loc, loc_source = resolve_default_job_location()
        exp = "fresher" if "fresher" in low else ""
        if not role:
            return {"domain": "jobs", "location": loc, "location_source": loc_source}, ["job_role"], []
        steps = [
            {
                "step_id": "search_jobs",
                "title": f"Search {role} jobs in {loc}" + (f" (default from {loc_source})" if loc_source != "user" else ""),
                "skill": "jobs.search",
                "params": {"role": role, "location": loc, "experience_level": exp, "platforms": ["linkedin", "naukri", "indeed"], "open_browser": False},
                "depends_on": [],
            },
            {
                "step_id": "check_suitability",
                "title": f"Compare {role} requirements against verified profile",
                "skill": "jobs.suitability",
                "params": {"job_text": f"{role} {exp} {loc}"},
                "depends_on": ["search_jobs"],
            },
            {
                "step_id": "prepare_docs",
                "title": f"Prepare tailored {role} resume & cover letter draft",
                "skill": "jobs.prepare_docs",
                "params": {"role": role, "location": loc, "description": f"{role} opening in {loc}"},
                "depends_on": ["check_suitability"],
            },
        ]
        return {"domain": "jobs", "role": role, "location": loc, "location_source": loc_source, "experience_level": exp}, [], steps

    if any(tok in low for tok in ("linkedin post", "social post", "engineering post", "draft post", "post about")):
        m_topic = re.search(r"\babout\s+(.+)$", raw, re.I)
        topic = m_topic.group(1).strip(" .") if m_topic else raw
        steps = [
            {
                "step_id": "preview_card",
                "title": f"Generate LinkedIn preview card: {topic[:36]}",
                "skill": "social.preview_card",
                "params": {"topic": topic},
                "depends_on": [],
            },
            {
                "step_id": "draft_post",
                "title": f"Prepare LinkedIn post draft: {topic[:40]}",
                "skill": "social.draft",
                "params": {"topic": topic, "platform": "linkedin", "asset_paths": ["$step.preview_card.path"]},
                "depends_on": ["preview_card"],
            },
        ]
        return {"domain": "social", "topic": topic, "platform": "linkedin"}, [], steps

    if any(tok in low for tok in ("movie", "video", "watch ")) and any(tok in low for tok in ("play", "chala", "chalao", "dikhao", "open")):
        m_q = re.sub(r"^(?:aero[, ]+)?(?:play|watch|open)\s+(?:movie|video)?\s*", "", raw, flags=re.I)
        m_q = re.sub(r"\s+(?:movie|video)\s+(?:chala|chalao|dikhao|play karo)$", "", m_q, flags=re.I).strip(" .")
        if not m_q or m_q.lower() in {"my", "my movie", "a movie", "movie", "video", "some movie"}:
            return {"domain": "media"}, ["movie_name"], []
        steps = [
            {
                "step_id": "play_media",
                "title": f"Play or search '{m_q[:40]}'",
                "skill": "desktop.media_play",
                "params": {"query": m_q, "source": "auto"},
                "depends_on": [],
            }
        ]
        return {"domain": "media", "query": m_q}, [], steps

    if re.search(r"\b(?:repo|repository|github|git\s+diff|bug|test\s+suite|regression\s+test)\b", low) and "report" not in low:
        m_path = re.search(r'([A-Za-z]:\\[^"\']+)', raw)
        repo_p = m_path.group(1).strip() if m_path else ""
        if not repo_p:
            return {"domain": "coding"}, ["repo_path"], []
        steps = [
            {
                "step_id": "inspect_repo",
                "title": "Inspect git repository",
                "skill": "git.inspect",
                "params": {"repo_path": repo_p},
                "depends_on": [],
            },
            {
                "step_id": "review_diff",
                "title": "Review git diff",
                "skill": "coding.diff",
                "params": {"repo_path": repo_p},
                "depends_on": ["inspect_repo"],
            },
        ]
        return {"domain": "coding", "repo_path": repo_p}, [], steps

    if any(tok in low for tok in ("earlier", "previous", "last")) and any(tok in low for tok in ("report", "research", "analysis", "document")) and any(tok in low for tok in ("presentation", "powerpoint", "pptx", "deck", "slides")):
        q_hint = "report" if "report" in low else ("analysis" if "analysis" in low else "research")
        steps = [
            {
                "step_id": "find_prior",
                "title": f"Resolve earlier verified {q_hint} artifact",
                "skill": "artifacts.resolve",
                "params": {"query": q_hint},
                "depends_on": [],
            },
            {
                "step_id": "build_deck",
                "title": "Build PowerPoint presentation from prior artifact",
                "skill": "office.pptx_from_data",
                "params": {"title": raw[:60], "xlsx_path": "$artifact.find_prior.xlsx", "source_text": "$step.find_prior.summary"},
                "depends_on": ["find_prior"],
            },
        ]
        return {"domain": "cross_app_reuse", "query": q_hint}, [], steps

    if "research" in low and any(tok in low for tok in ("excel", "xlsx", "spreadsheet")) and any(tok in low for tok in ("powerpoint", "presentation", "pptx", "slides", "deck")):
        m_topic = re.search(r"research\s+(?:the\s+)?(.+?)(?:,|;|\band\b|\btake\b|\bprepare\b|\bcreate\b|$)", raw, re.I)
        topic = (m_topic.group(1).strip(" .") if m_topic else raw[:60]).strip()
        steps = [
            {
                "step_id": "research",
                "title": f"Research: {topic[:40]}",
                "skill": "research.chatgpt_or_fallback",
                "params": {"prompt": f"Research {topic} with key trends and numeric metrics.", "prefer_chatgpt_cdp": "chatgpt" in low},
                "depends_on": [],
            },
            {
                "step_id": "excel_analysis",
                "title": f"Prepare Excel analysis for {topic[:32]}",
                "skill": "office.xlsx_analysis",
                "params": {
                    "title": f"{topic[:32]} Analysis",
                    "source_text": "$step.research.response_text",
                },
                "depends_on": ["research"],
            },
            {
                "step_id": "powerpoint_deck",
                "title": f"Create PowerPoint deck for {topic[:32]}",
                "skill": "office.pptx_from_data",
                "params": {
                    "title": topic[:50],
                    "xlsx_path": "$artifact.excel_analysis.xlsx",
                    "source_text": "$step.research.response_text",
                },
                "depends_on": ["research", "excel_analysis"],
            },
        ]
        return {"domain": "cross_app_research_deck", "topic": topic}, [], steps

    if "research" in low and "pdf" in low:
        m_topic = re.search(r"research\s+(?:the\s+)?(.+?)(?:,|;|\band\b|\bprepare\b|\bcreate\b|\bpdf\b|$)", raw, re.I)
        topic = (m_topic.group(1).strip(" .") if m_topic else raw[:60]).strip()
        steps = [
            {
                "step_id": "research",
                "title": f"Research: {topic[:40]}",
                "skill": "research.chatgpt_or_fallback",
                "params": {"prompt": topic, "prefer_chatgpt_cdp": "chatgpt" in low},
                "depends_on": [],
            },
            {
                "step_id": "pdf_report",
                "title": f"Export PDF report for {topic[:36]}",
                "skill": "office.pdf_report",
                "params": {"title": topic[:50], "source_text": "$step.research.response_text"},
                "depends_on": ["research"],
            },
        ]
        return {"domain": "cross_app_research_pdf", "topic": topic}, [], steps

    if any(tok in low for tok in ("inbox", "email", "mail")):
        steps = [
            {
                "step_id": "read_inbox",
                "title": "Inspect authorized local inbox",
                "skill": "email.read_inbox",
                "params": {},
                "depends_on": [],
            }
        ]
        return {"domain": "email"}, [], steps

    if _EXPLICIT_STATUS_RE.search(low):
        steps = [
            {
                "step_id": "system_status",
                "title": "Check host resources and system status",
                "skill": "desktop.system_status",
                "params": {"metric": "resources"},
                "depends_on": [],
            }
        ]
        return {"domain": "system_status", "raw_goal": raw}, [], steps

    # Never silently convert an unrecognized general goal into desktop.system_status!
    return {"domain": "unsupported", "raw_goal": raw}, [], []


class MissionEngine:
    """Lifecycle manager orchestrating Aero 3.0 autonomous missions safely."""

    def __init__(
        self,
        *,
        store: TaskStateStore | None = None,
        registry: SkillRegistry | None = None,
        memory: Any = None,
        brain: Any = None,
        artifact_store: ArtifactStore | None = None,
    ) -> None:
        self.store = store or TaskStateStore()
        self.registry = registry or build_default_registry()
        self.memory = memory
        self.brain = brain
        self.artifacts = artifact_store or ArtifactStore(db_path=self.store.path)

    def _llm_plan_steps(
        self,
        goal: str,
        *,
        budget: resources.ExecutionBudget | None = None,
    ) -> tuple[list[dict[str, Any]] | None, str]:
        """Ask the configured AI brain for ordered registered-skill steps (strict, zero silent dropping)."""
        if self.brain is None or not hasattr(self.brain, "ask_json"):
            return None, "AI planner unavailable."
        if budget is not None:
            ok_b, b_why = budget.check()
            if not ok_b:
                return None, f"Planning budget exceeded ({b_why})."
            budget.llm_calls_used += 1
        allowed_specs = self.registry.list_specs()
        # Include ALL registered skills compactly so office/research/social/email/artifact skills are never dropped.
        catalog = "; ".join(
            f"{s['name']}({','.join(s['input_schema'].keys())})[{s['permission_tier']}]"
            for s in allowed_specs
        )
        prompt = (
            f"Goal: {goal}\n"
            f"Registered skills ONLY: {catalog}\n"
            f"Return strict JSON ONLY (max {MAX_PLAN_STEPS} steps): "
            '{"steps":[{"step_id":"s1","title":"...","skill":"registered.name","params":{},"depends_on":[]}]}. '
            "Never invent unregistered skills, skip critical subtasks, or claim elevated permissions. "
            'If the goal cannot be planned using these skills, return {"steps":[],"error":"reason"}.'
        )
        try:
            obj, _used = self.brain.ask_json(
                prompt,
                system="Plan strictly using registered Aero skills as JSON. Do not omit required subtasks.",
                max_tokens=1024,
                task_type="json",
            )
        except Exception as exc:
            return None, f"AI planner failed ({type(exc).__name__})."
        if not isinstance(obj, dict) or not isinstance(obj.get("steps"), list):
            return None, "AI planner returned invalid JSON structure."
        if obj.get("error"):
            return None, str(obj["error"])[:240]
        raw_list = obj["steps"]
        if not raw_list:
            return None, "AI planner could not decompose this goal into registered skills."
        if len(raw_list) > MAX_PLAN_STEPS:
            return None, f"AI plan exceeded max step limit ({MAX_PLAN_STEPS})."
        validated_raw: list[dict[str, Any]] = []
        for idx, item in enumerate(raw_list, start=1):
            if not isinstance(item, dict) or not str(item.get("skill") or "").strip():
                return None, f"AI plan step #{idx} is incomplete or missing 'skill' — rejected instead of skipping."
            validated_raw.append(item)
        return validated_raw, ""

    def _validate_step_list(
        self,
        tid: str,
        raw_steps: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[str], list[str]]:
        """Validate skill allowlist, params/types, retry/timeout bounds, permissions, and full DAG."""
        validated_steps: list[dict[str, Any]] = []
        selected_skills: list[str] = []
        validation_errors: list[str] = []
        seen_ids: set[str] = set()

        if len(raw_steps) > MAX_PLAN_STEPS:
            validation_errors.append(f"Plan has {len(raw_steps)} steps (max allowed: {MAX_PLAN_STEPS}).")
            return [], [], validation_errors

        for idx, rs in enumerate(raw_steps, start=1):
            if not isinstance(rs, dict):
                validation_errors.append(f"Step #{idx}: must be an object.")
                continue
            sid = str(rs.get("step_id") or f"s{idx}").strip()
            if not sid:
                validation_errors.append(f"Step #{idx}: empty step_id.")
                continue
            if sid in seen_ids:
                validation_errors.append(f"Duplicate step_id '{sid}'.")
                continue
            seen_ids.add(sid)
            sname = str(rs.get("skill") or "").strip().lower()
            raw_params = rs.get("params")
            if raw_params is None:
                params: dict[str, Any] = {}
            elif isinstance(raw_params, dict):
                params = dict(raw_params)
            else:
                validation_errors.append(f"Step '{sid}': params must be a dict.")
                continue
            spec = self.registry.get(sname)
            if spec is None:
                validation_errors.append(f"Step '{sid}': unregistered skill '{sname}' rejected.")
                continue
            in_ok, in_err = validate_skill_inputs(spec, params)
            if not in_ok:
                validation_errors.append(f"Step '{sid}': {in_err}")
                continue
            # Ignore any LLM-supplied 'permission' / 'permission_tier' downgrade completely!
            dec = permission_policy.classify_skill_permission(sname, params, declared_tier=spec.permission_tier)
            if dec.blocked:
                validation_errors.append(f"Step '{sid}': blocked by policy ({dec.reason}).")
                continue
            try:
                max_retries = max(0, min(MAX_STEP_RETRIES, int(rs.get("max_retries", 1))))
            except (TypeError, ValueError):
                validation_errors.append(f"Step '{sid}': max_retries must be an integer.")
                continue
            try:
                raw_to = float(rs.get("timeout_s", spec.timeout_s))
                timeout_s = max(MIN_STEP_TIMEOUT_S, min(MAX_STEP_TIMEOUT_S, raw_to))
            except (TypeError, ValueError):
                validation_errors.append(f"Step '{sid}': timeout_s must be numeric.")
                continue
            raw_deps = rs.get("depends_on")
            if raw_deps is None:
                deps: list[str] = []
            elif isinstance(raw_deps, (list, tuple)):
                deps = [str(d).strip() for d in raw_deps if str(d).strip()]
            else:
                validation_errors.append(f"Step '{sid}': depends_on must be a list.")
                continue
            ik = str(rs.get("idempotency_key") or _make_idempotency_key(tid, sid, sname, params))
            validated_steps.append({
                "step_id": sid,
                "title": str(rs.get("title") or spec.description),
                "skill": sname,
                "params": params,
                "depends_on": deps,
                "permission_tier": dec.tier,
                "idempotency_key": ik,
                "verifier": str(rs.get("verifier") or spec.verifier),
                "expect": dict(rs.get("expect") or {}) if isinstance(rs.get("expect"), dict) else {},
                "max_retries": max_retries,
                "timeout_s": timeout_s,
                "status": "pending",
                "attempts": 0,
            })
            selected_skills.append(sname)

        if not validation_errors and validated_steps:
            subtasks = [
                planner.Subtask(
                    id=s["step_id"],
                    title=s["title"],
                    action=s["skill"],
                    params=s["params"],
                    depends_on=s["depends_on"],
                    permission=s["permission_tier"],
                )
                for s in validated_steps
            ]
            try:
                planner._topo_order(subtasks)
            except ValueError as exc:
                validation_errors.append(str(exc))

        return validated_steps, selected_skills, validation_errors

    def _estimate_resources(self, validated_steps: list[dict[str, Any]]) -> dict[str, Any]:
        heavy = sum(
            1 for s in validated_steps
            if (sp := self.registry.get(s["skill"])) is not None and sp.resource_class == "heavy"
        )
        total_timeout_s = round(sum(float(s.get("timeout_s") or 30.0) for s in validated_steps), 1)
        return {
            "heavy_steps": heavy,
            "timeout_budget_s": total_timeout_s,
            "recommended_min_ram_mb": 2200 if heavy else 1200,
        }

    def create_and_plan(
        self,
        goal: str,
        *,
        explicit_steps: list[dict[str, Any]] | None = None,
        replay: bool = False,
        task_id: str | None = None,
        ttl_s: float = 86400.0,
        use_llm: bool = False,
        budget: resources.ExecutionBudget | None = None,
    ) -> dict[str, Any]:
        """Create, understand, plan, and validate a mission without executing side effects."""
        tid = self.store.create_mission(goal, task_id=task_id, replay_mode=replay, ttl_s=ttl_s)
        self.store.transition(tid, "UNDERSTANDING")
        structured, missing, det_steps = _build_deterministic_steps(goal)
        plan_err = ""
        plan_budget = budget or resources.ExecutionBudget(max_steps=MAX_PLAN_STEPS * 2, max_seconds=120.0, max_llm_calls=15)

        if explicit_steps is not None:
            raw_steps: list[dict[str, Any]] | None = list(explicit_steps)
            missing = []
        elif structured.get("domain") == "unsupported":
            if use_llm:
                raw_steps, plan_err = self._llm_plan_steps(goal, budget=plan_budget)
            else:
                raw_steps = None
                plan_err = (
                    "Unsupported or unrecognized task without AI planner enabled — "
                    "refused to fall back silently to desktop.system_status."
                )
        else:
            raw_steps = det_steps

        if missing:
            self.store.update_mission(tid, structured_goal=structured, required_inputs=missing)
            self.store.transition(tid, "CLARIFICATION", summary=f"Missing required input(s): {', '.join(missing)}")
            return self.store.load_mission(tid, artifact_store=self.artifacts) or {"task_id": tid, "status": "CLARIFICATION"}

        self.store.transition(tid, "PLANNING")
        self.store.update_mission(tid, structured_goal=structured, required_inputs=[])
        self.store.transition(tid, "VALIDATION")

        if not raw_steps:
            err_msg = plan_err or "No valid executable steps could be planned for this goal."
            self.store.transition(tid, "FAILED", error=err_msg, summary=err_msg, failure_kind="validation")
            return self.store.load_mission(tid, artifact_store=self.artifacts) or {"task_id": tid, "status": "FAILED", "failure_kind": "validation", "error": err_msg}

        validated_steps, selected_skills, validation_errors = self._validate_step_list(tid, raw_steps)

        if validation_errors:
            err_msg = "; ".join(validation_errors)
            self.store.save_steps(tid, validated_steps)
            self.store.update_mission(tid, plan=validated_steps, selected_skills=selected_skills)
            self.store.transition(tid, "FAILED", error=err_msg, summary=err_msg, failure_kind="validation")
            return self.store.load_mission(tid, artifact_store=self.artifacts) or {"task_id": tid, "status": "FAILED", "failure_kind": "validation", "error": err_msg}

        self.store.save_steps(tid, validated_steps)
        est = self._estimate_resources(validated_steps)
        est["llm_calls_used"] = int(plan_budget.llm_calls_used)
        self.store.update_mission(tid, plan=validated_steps, selected_skills=selected_skills, resource_usage=est)
        self.store.append_checkpoint(tid, f"Validated {len(validated_steps)} step(s).")

        gated = [s for s in validated_steps if s["permission_tier"] in permission_policy.APPROVAL_REQUIRED_TIERS]
        if gated:
            if self.memory is not None and hasattr(self.memory, "queue_approval") and not replay:
                import json as _json

                for gs in gated:
                    try:
                        self.memory.queue_approval(
                            f"mission:{tid}",
                            _json.dumps({"kind": "answer", "target": f"Approve mission {tid} step '{gs['step_id']}' via: aero task approve {tid} --step {gs['step_id']}"}),
                            f"Mission {tid} [{gs['permission_tier']}]: {gs['title']}",
                        )
                    except Exception:
                        pass
            self.store.transition(tid, "WAITING_APPROVAL", summary="Awaiting explicit approval for gated step(s).")
        return self.store.load_mission(tid, artifact_store=self.artifacts) or {"task_id": tid}

    def run_mission(
        self,
        task_id: str,
        *,
        dry_run: bool = False,
        approve_step_ids: tuple[str, ...] | set[str] = (),
        killswitch: Any = None,
        pause_event: Any = None,
        max_seconds: float | None = None,
        budget: resources.ExecutionBudget | None = None,
        budget_profile: str = "normal",
    ) -> dict[str, Any]:
        """Execute validated mission steps in topological order with timeouts, pause safety, verification & resume."""
        self.store.expire_stale_missions()
        mission = self.store.load_mission(task_id, artifact_store=self.artifacts)
        if mission is None:
            return {"ok": False, "error": f"Mission '{task_id}' not found."}
        if mission["status"] in {"COMPLETED", "CANCELLED", "CLARIFICATION"}:
            return mission
        fkind = str(mission.get("failure_kind") or "").lower()
        if mission["status"] == "FAILED" and (
            fkind in {"validation", "expired"}
            or "expired" in str(mission.get("error") or "").lower()
            or any((t.get("from") == "VALIDATION" and t.get("to") == "FAILED") for t in (mission.get("transitions") or []))
        ):
            return {**mission, "ok": False}

        steps = list(mission.get("steps") or [])
        if not steps:
            return {**mission, "ok": False, "error": "Mission has no validated steps to execute."}

        # Re-verify saved plan integrity before resuming/executing any mission.
        re_val_steps, _re_skills, re_errors = self._validate_step_list(task_id, steps)
        if re_errors:
            err_msg = f"Saved plan failed re-validation: {'; '.join(re_errors)}"
            self.store.transition(task_id, "FAILED", error=err_msg, summary=err_msg, failure_kind="validation")
            loaded_err = self.store.load_mission(task_id, artifact_store=self.artifacts) or {"task_id": task_id, "status": "FAILED", "error": err_msg}
            return {**loaded_err, "ok": False}

        t0 = time.monotonic()
        replay = bool(dry_run or mission.get("replay_mode"))
        approved_set = set(approve_step_ids) | {
            str(a.get("step_id"))
            for a in (mission.get("approvals") or [])
            if str(a.get("decision") or "").lower() == "approved"
        }

        # Reuse planner._topo_order() / group_topo_waves() for dependency ordering.
        subtasks = [
            planner.Subtask(
                id=s["step_id"],
                title=s["title"],
                action=s["skill"],
                params=s["params"],
                depends_on=s["depends_on"],
                permission=s["permission_tier"],
            )
            for s in steps
        ]
        ordered_waves = planner.group_topo_waves(subtasks)
        ordered_ids = [st.id for wave in ordered_waves for st in wave]
        by_id = {s["step_id"]: dict(s) for s in steps}

        prev_res = dict(mission.get("resource_usage") or {})
        if budget is not None:
            eff_budget = budget
        else:
            overrides: dict[str, Any] = {
                "llm_calls_used": int(prev_res.get("llm_calls_used") or 0),
            }
            if max_seconds is not None:
                overrides["max_seconds"] = max(1.0, float(max_seconds))
            eff_budget = resources.ExecutionBudget.from_profile(budget_profile, **overrides)
            if eff_budget.max_steps < max(1, len(steps) * 2):
                eff_budget.max_steps = max(1, len(steps) * 2)
        outputs_by_step: dict[str, dict[str, Any]] = {
            s["step_id"]: dict(s.get("output") or {})
            for s in steps
            if s.get("status") == "completed" and isinstance(s.get("output"), dict)
        }
        artifacts_by_step: dict[str, list[dict[str, Any]]] = {}
        try:
            for art in self.artifacts.list_artifacts(task_id=task_id, limit=100):
                sid_a = str(art.get("step_id") or "")
                if sid_a:
                    artifacts_by_step.setdefault(sid_a, []).append(art)
        except Exception:
            artifacts_by_step = {}
        evidence_map: dict[str, Any] = dict(mission.get("verification_evidence") or {})
        rec_hist: list[dict[str, Any]] = list(mission.get("recovery_history") or [])
        side_effects_attempted = 0

        if mission["status"] in {"VALIDATION", "WAITING_APPROVAL", "PAUSED", "PARTIAL", "FAILED"}:
            self.store.transition(task_id, "EXECUTING")

        completed_n = 0
        failed_n = 0
        waiting_n = 0
        abandoned_n = 0
        cancelled = False
        paused_hit = False

        def _exec_with_timeout(skill_name: str, params_d: dict[str, Any], ctx_d: dict[str, Any], timeout_s: float) -> dict[str, Any]:
            eff_to = max(0.05, min(float(timeout_s), max(0.05, eff_budget.remaining_s())))
            cancel_ev = threading.Event()
            ctx_run = dict(ctx_d)
            ctx_run["cancel"] = cancel_ev
            ctx_run["killswitch"] = killswitch
            pool = ThreadPoolExecutor(max_workers=1)
            fut = pool.submit(self.registry.execute, skill_name, params_d, ctx_run)
            deadline = time.monotonic() + eff_to
            try:
                while True:
                    if killswitch is not None and getattr(killswitch, "stopped", False) is True:
                        cancel_ev.set()
                        pool.shutdown(wait=False, cancel_futures=True)
                        return {"ok": False, "killed": True, "abandoned": True, "error": "Step stopped by user (Esc x2); abandoned."}
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        cancel_ev.set()
                        pool.shutdown(wait=False, cancel_futures=True)
                        return {"ok": False, "timed_out": True, "abandoned": True, "error": f"Step timed out after {eff_to:.2f}s (abandoned)."}
                    try:
                        return fut.result(timeout=min(0.25, rem))
                    except TimeoutError:
                        continue
            except Exception as exc:
                cancel_ev.set()
                return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            finally:
                pool.shutdown(wait=False)

        def _run_readonly_probe(s_dict: dict[str, Any], res_p: dict[str, Any]) -> dict[str, Any]:
            return _exec_with_timeout(
                s_dict["skill"],
                res_p,
                {"memory": self.memory, "brain": self.brain, "dry_run": False, "task_id": task_id, "artifact_store": self.artifacts, "budget": eff_budget},
                float(s_dict.get("timeout_s") or 30.0),
            )

        def _is_pause_requested() -> bool:
            if pause_event is not None and getattr(pause_event, "is_set", None) and pause_event.is_set():
                return True
            cur = (self.store.load_mission(task_id, hydrate_artifacts=False) or {}).get("status")
            return cur == "PAUSED"

        # Execute wave-by-wave: prefetch >=2 independent readonly/light steps concurrently (max_workers=2).
        wave_by_first_id: dict[str, list[Any]] = {w[0].id: w for w in ordered_waves if len(w) >= 2}
        prefetched_outputs: dict[str, dict[str, Any]] = {}
        for sid in ordered_ids:
            if killswitch is not None and getattr(killswitch, "stopped", False) is True:
                cancelled = True
                break
            cur_state = (self.store.load_mission(task_id, hydrate_artifacts=False) or {}).get("status")
            if cur_state == "CANCELLED":
                cancelled = True
                break
            if cur_state == "PAUSED" or (pause_event is not None and getattr(pause_event, "is_set", None) and pause_event.is_set()):
                paused_hit = True
                break

            if not replay and sid in wave_by_first_id:
                ro_batch: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
                for wst in wave_by_first_id[sid]:
                    sd = by_id[wst.id]
                    if sd["status"] == "completed":
                        continue
                    sp_w = self.registry.get(sd["skill"])
                    if sp_w and sp_w.permission_tier == "readonly" and sp_w.resource_class == "light":
                        rp_w = _resolve_placeholders(sd["params"], outputs_by_step, artifacts_by_step, self.artifacts)
                        dc_w = permission_policy.classify_skill_permission(sd["skill"], rp_w, declared_tier=sp_w.permission_tier)
                        if not dc_w.blocked and not dc_w.requires_approval and all(d in outputs_by_step for d in sd["depends_on"]):
                            ro_batch.append((wst.id, sd, rp_w))
                if len(ro_batch) >= 2:
                    with ThreadPoolExecutor(max_workers=2) as pool:
                        futs = {sid_b: pool.submit(_run_readonly_probe, sd_b, rp_b) for sid_b, sd_b, rp_b in ro_batch}
                        for sid_b, fut in futs.items():
                            prefetched_outputs[sid_b] = fut.result()
            st = by_id[sid]

            if st["status"] == "completed":
                completed_n += 1
                continue

            if st["status"] == "abandoned":
                abandoned_n += 1
                continue

            # Idempotency / duplicate external action protection across restarts & crash windows.
            if not replay:
                prev_exec = self.store.has_executed_key(st["idempotency_key"], artifact_store=self.artifacts)
                if prev_exec is not None:
                    if prev_exec.get("state") == "in_flight":
                        err_inf = "Previous run crashed mid-execution (in-flight idempotency marker); manual reconciliation required to avoid duplicate action."
                        self.store.update_step(task_id, sid, status="waiting_approval", attempts=int(st["attempts"]), error=err_inf)
                        waiting_n += 1
                        continue
                    outputs_by_step[sid] = dict(prev_exec["output"] or {})
                    self.store.update_step(
                        task_id,
                        sid,
                        status="completed",
                        attempts=int(st["attempts"]),
                        output=outputs_by_step[sid],
                        verification={"ok": True, "reason": "skipped_duplicate_idempotency_key"},
                        artifact_store=self.artifacts,
                    )
                    completed_n += 1
                    continue

            spec = self.registry.get(st["skill"])
            if spec is None:
                self.store.update_step(task_id, sid, status="failed", attempts=1, error="Unregistered skill")
                failed_n += 1
                continue

            # Re-evaluate permission authoritatively before execution.
            resolved_params = _resolve_placeholders(st["params"], outputs_by_step, artifacts_by_step, self.artifacts)
            dec = permission_policy.classify_skill_permission(st["skill"], resolved_params, declared_tier=spec.permission_tier)
            if dec.blocked:
                self.store.update_step(task_id, sid, status="failed", attempts=1, error=dec.reason)
                failed_n += 1
                continue

            if dec.requires_approval and sid not in approved_set and not replay:
                self.store.update_step(task_id, sid, status="waiting_approval", attempts=int(st["attempts"]), error="Explicit approval required.")
                waiting_n += 1
                continue

            # Prerequisite guard.
            bad_deps = [d for d in st["depends_on"] if d not in outputs_by_step and not replay]
            if bad_deps:
                self.store.update_step(task_id, sid, status="pending", attempts=int(st["attempts"]), error=f"Waiting on {', '.join(bad_deps)}")
                continue

            self.store.update_mission(task_id, current_step_id=sid)
            if replay:
                sim_out = {"ok": True, "replay": True, "skill": st["skill"], "permission_tier": dec.tier, "evidence": "dry_run_simulated"}
                outputs_by_step[sid] = sim_out
                self.store.update_step(task_id, sid, status="dry_run", attempts=0, output=sim_out, verification={"ok": True, "reason": "replay_zero_side_effects"})
                completed_n += 1
                continue

            ok_b, b_why = eff_budget.check(killswitch=killswitch)
            if not ok_b:
                cancelled = "stop" in b_why.lower() or "esc" in b_why.lower()
                if not cancelled:
                    failed_n += 1
                rec_hist.append({"step_id": sid, "reason": b_why, "ts": round(time.time(), 3)})
                break

            attempts = int(st["attempts"])
            run_attempts = 0
            max_att = max(1, min(MAX_STEP_RETRIES, int(st["max_retries"])) + 1)
            step_ok = False
            last_out: dict[str, Any] = {}
            last_ver: dict[str, Any] = {}
            last_err = ""
            need_idem_guard = (not spec.idempotent or dec.tier != "readonly")
            while run_attempts < max_att:
                if killswitch is not None and getattr(killswitch, "stopped", False) is True:
                    cancelled = True
                    break
                if _is_pause_requested():
                    paused_hit = True
                    break
                ok_a, a_why = eff_budget.check(killswitch=killswitch)
                if not ok_a:
                    cancelled = "stop" in a_why.lower() or "esc" in a_why.lower()
                    last_err = a_why
                    rec_hist.append({"step_id": sid, "reason": a_why, "ts": round(time.time(), 3)})
                    break
                eff_budget.steps_used += 1
                run_attempts += 1
                attempts += 1
                if dec.tier != "readonly":
                    side_effects_attempted += 1
                if need_idem_guard:
                    self.store.mark_inflight_key(st["idempotency_key"], task_id, sid)
                if sid in prefetched_outputs and run_attempts == 1:
                    last_out = prefetched_outputs.pop(sid)
                else:
                    last_out = _exec_with_timeout(
                        st["skill"],
                        resolved_params,
                        {"memory": self.memory, "brain": self.brain, "dry_run": False, "task_id": task_id, "artifact_store": self.artifacts, "budget": eff_budget},
                        float(st.get("timeout_s") or spec.timeout_s),
                    )
                if _is_pause_requested():
                    paused_hit = True
                if not paused_hit:
                    self.store.transition(task_id, "VERIFYING")
                if bool(last_out.get("needs_user")):
                    if need_idem_guard:
                        self.store.clear_inflight_key(st["idempotency_key"])
                    pause_msg = str(last_out.get("error") or f"User action required ({last_out.get('reason') or 'auth'}).")
                    self.store.update_step(task_id, sid, status="waiting_approval", attempts=attempts, output=last_out, verification={"ok": False, "reason": pause_msg, "evidence": {}}, error=pause_msg, artifact_store=self.artifacts)
                    waiting_n += 1
                    if not paused_hit:
                        self.store.transition(task_id, "EXECUTING")
                    break
                v_ok, v_msg, v_ev = verification_engine.verify_step_output(st["verifier"], last_out, st.get("expect"))
                last_ver = {"ok": v_ok, "reason": v_msg, "evidence": v_ev}
                if v_ok:
                    step_ok = True
                    break
                is_abandoned = bool(last_out.get("abandoned") or last_out.get("timed_out") or last_out.get("killed"))
                if need_idem_guard and not is_abandoned:
                    self.store.clear_inflight_key(st["idempotency_key"])
                last_err = v_msg if not is_abandoned else str(last_out.get("error") or v_msg)
                rec_hist.append({"step_id": sid, "attempt": attempts, "error": last_err, "ts": round(time.time(), 3)})
                if paused_hit:
                    break
                if is_abandoned:
                    break
                self.store.transition(task_id, "EXECUTING")

            if cancelled:
                break
            if bool(last_out.get("needs_user")):
                if paused_hit:
                    break
                continue
            if bool(last_out.get("abandoned") or last_out.get("timed_out") or last_out.get("killed")):
                # Keep in_flight idempotency marker intact and never silently re-execute on resume.
                self.store.mark_inflight_key(st["idempotency_key"], task_id, sid)
                self.store.update_step(
                    task_id,
                    sid,
                    status="abandoned",
                    attempts=attempts,
                    output=last_out,
                    verification=last_ver,
                    error=last_err or str(last_out.get("error") or "Step abandoned after timeout/abort."),
                    artifact_store=self.artifacts,
                )
                abandoned_n += 1
                if bool(last_out.get("killed")):
                    cancelled = True
                    break
                if paused_hit:
                    break
                self.store.transition(task_id, "EXECUTING")
                continue
            if step_ok:
                parent_arts: list[str] = []
                for dep_id in st["depends_on"]:
                    for pa in artifacts_by_step.get(dep_id) or []:
                        if pa.get("artifact_id"):
                            parent_arts.append(str(pa["artifact_id"]))
                try:
                    captured = self.artifacts.capture_step_artifacts(
                        task_id,
                        sid,
                        st["skill"],
                        last_out,
                        parent_ids=parent_arts,
                        allow_protected_override=bool(self.store.path != DEFAULT_MISSIONS_DB_PATH),
                    )
                    if captured:
                        artifacts_by_step.setdefault(sid, []).extend(captured)
                        last_out["artifact_ids"] = [str(a["artifact_id"]) for a in captured]
                except Exception as exc:
                    rec_hist.append({"step_id": sid, "reason": f"artifact_capture_error: {type(exc).__name__}", "ts": round(time.time(), 3)})
                outputs_by_step[sid] = last_out
                evidence_map[sid] = last_ver
                self.store.complete_step_atomic(
                    task_id,
                    sid,
                    attempts=attempts,
                    output=last_out,
                    verification=last_ver,
                    idempotency_key=st["idempotency_key"],
                    record_idempotency=need_idem_guard,
                    artifact_store=self.artifacts,
                    parent_ids=parent_arts,
                )
                self.store.append_checkpoint(task_id, f"Verified {sid}", step_id=sid)
                completed_n += 1
                if paused_hit:
                    break
                self.store.transition(task_id, "EXECUTING")
            elif paused_hit:
                self.store.update_step(task_id, sid, status="pending", attempts=attempts, output=last_out, verification=last_ver, error="Paused at safe boundary.", artifact_store=self.artifacts)
                break
            else:
                self.store.update_step(task_id, sid, status="failed", attempts=attempts, output=last_out, verification=last_ver, error=last_err, artifact_store=self.artifacts)
                failed_n += 1
                self.store.transition(task_id, "EXECUTING")

        elapsed_ms = int((time.monotonic() - t0) * 1000)
        snap = resources.get_resource_snapshot()
        res_usage = dict(prev_res)
        res_usage.update({
            "ram_avail_mb": snap.ram_avail_mb,
            "vram_free_mb": snap.vram_free_mb,
            "steps_used": int(eff_budget.steps_used),
            "llm_calls_used": int(eff_budget.llm_calls_used),
        })
        self.store.update_mission(
            task_id,
            artifact_store=self.artifacts,
            results=outputs_by_step,
            verification_evidence=evidence_map,
            recovery_history=rec_hist[-20:],
            resource_usage=res_usage,
            elapsed_ms=elapsed_ms,
        )

        total = len(ordered_ids)
        if cancelled:
            final_status = "CANCELLED"
            summary = f"Cancelled ({completed_n}/{total} verified)."
        elif paused_hit:
            final_status = "PAUSED"
            summary = f"Paused safely ({completed_n}/{total} verified)."
        elif waiting_n > 0:
            final_status = "WAITING_APPROVAL"
            if abandoned_n > 0:
                summary = f"Waiting approval ({waiting_n} step(s)); {abandoned_n} abandoned; {completed_n}/{total} verified."
            else:
                summary = f"Waiting approval ({waiting_n} step(s)); {completed_n}/{total} verified."
        elif failed_n == 0 and abandoned_n == 0 and completed_n == total:
            final_status = "COMPLETED"
            summary = f"{'Replay simulated' if replay else 'Completed'} {completed_n}/{total} step(s)."
        elif completed_n > 0:
            final_status = "PARTIAL"
            summary = f"Partial completion: {completed_n}/{total} verified, {failed_n} failed, {abandoned_n} abandoned."
        else:
            final_status = "FAILED"
            if abandoned_n > 0:
                summary = f"Abandoned {abandoned_n}/{total} step(s) (timed out; manual reconciliation required)."
            else:
                summary = f"Failed ({failed_n}/{total} failed)."

        fk = "execution" if final_status == "FAILED" else ""
        self.store.transition(task_id, final_status, summary=summary, failure_kind=fk)
        loaded = self.store.load_mission(task_id, artifact_store=self.artifacts) or {"task_id": task_id, "status": final_status}
        loaded["side_effects_attempted"] = side_effects_attempted
        loaded["ok"] = final_status in {"COMPLETED"}
        return loaded

    def approve_step(
        self,
        task_id: str,
        step_id: str = "",
        *,
        actor: str = "cli",
        killswitch: Any = None,
        budget_profile: str = "normal",
    ) -> dict[str, Any]:
        m = self.store.load_mission(task_id)
        if m is None:
            return {"ok": False, "error": f"Mission '{task_id}' not found."}
        targets = [step_id] if step_id else [s["step_id"] for s in m["steps"] if s["status"] == "waiting_approval"]
        if not targets:
            return {"ok": False, "error": "No steps awaiting approval."}
        for sid in targets:
            self.store.record_approval(task_id, sid, "approved", actor=actor)
        return self.run_mission(task_id, approve_step_ids=set(targets), killswitch=killswitch, budget_profile=budget_profile)

    def pause(self, task_id: str) -> dict[str, Any]:
        m = self.store.load_mission(task_id)
        if m is None:
            return {"ok": False, "error": f"Mission '{task_id}' not found."}
        self.store.transition(task_id, "PAUSED", summary="Paused by user.")
        return self.store.load_mission(task_id) or {"task_id": task_id, "status": "PAUSED"}

    def cancel(self, task_id: str) -> dict[str, Any]:
        m = self.store.load_mission(task_id)
        if m is None:
            return {"ok": False, "error": f"Mission '{task_id}' not found."}
        self.store.transition(task_id, "CANCELLED", summary="Cancelled by user.")
        return self.store.load_mission(task_id) or {"task_id": task_id, "status": "CANCELLED"}

    def run_coding_bugfix_mission(
        self,
        goal: str,
        *,
        repo_path: str,
        rel_path: str,
        target: str,
        replacement: str,
        test_rel_path: str = "",
        test_target: str = "",
        test_replacement: str = "",
        commit_message: str = "Fix bug with regression test",
        preset: str = "unittest",
        task_id: str | None = None,
    ) -> dict[str, Any]:
        """Run isolated coding workflow: inspect -> branch -> edit -> test -> diff -> propose_commit (no commit/push)."""
        tid = task_id or ""
        steps: list[dict[str, Any]] = [
            {"step_id": "inspect_repo", "title": "Inspect git repository", "skill": "git.inspect", "params": {"repo_path": repo_path}, "depends_on": []},
            {"step_id": "isolate_branch", "title": "Create isolated aero/<task_id> branch", "skill": "coding.branch", "params": {"repo_path": repo_path}, "depends_on": ["inspect_repo"]},
            {"step_id": "apply_fix", "title": f"Apply bounded fix in {rel_path}", "skill": "coding.edit", "params": {"repo_path": repo_path, "rel_path": rel_path, "target": target, "replacement": replacement}, "depends_on": ["isolate_branch"]},
        ]
        prev = "apply_fix"
        if test_rel_path and test_target:
            steps.append({"step_id": "add_regression_test", "title": f"Update regression test {test_rel_path}", "skill": "coding.edit", "params": {"repo_path": repo_path, "rel_path": test_rel_path, "target": test_target, "replacement": test_replacement}, "depends_on": [prev]})
            prev = "add_regression_test"
        steps.extend([
            {"step_id": "run_tests", "title": f"Run {preset} test suite", "skill": "coding.check", "params": {"repo_path": repo_path, "preset": preset}, "depends_on": [prev], "expect": {"require_tests": True}},
            {"step_id": "review_diff", "title": "Review git diff", "skill": "coding.diff", "params": {"repo_path": repo_path}, "depends_on": ["run_tests"]},
            {"step_id": "propose_commit", "title": "Prepare commit proposal (manual)", "skill": "coding.propose_commit", "params": {"repo_path": repo_path, "message": commit_message}, "depends_on": ["review_diff"]},
        ])
        created = self.create_and_plan(goal, explicit_steps=steps, task_id=tid or None)
        if created.get("status") == "FAILED":
            return created
        return self.run_mission(str(created["task_id"]))


def format_mission_report(mission: dict[str, Any]) -> str:
    """Render full evidence-backed mission report including transitions, evidence, recovery, and resources."""
    ru = mission.get("resource_usage") or {}
    lines = [
        f"Mission Report : {mission.get('task_id')} [{mission.get('status')}]",
        f"Goal           : {mission.get('goal')}",
        f"Summary        : {mission.get('result_summary') or '(none)'}",
        f"Current Step   : {mission.get('current_step_id') or '-'}",
        f"Elapsed / Res  : {mission.get('elapsed_ms', 0)} ms | RAM free={ru.get('ram_avail_mb', '?')} MB | VRAM free={ru.get('vram_free_mb', '?')} MB",
    ]
    if mission.get("error"):
        lines.append(f"Error          : {mission['error']}")
    if mission.get("required_inputs"):
        lines.append(f"Missing Inputs : {', '.join(str(x) for x in mission['required_inputs'])}")
    lines.append("Steps:")
    for s in mission.get("steps") or []:
        ver = s.get("verification") or {}
        v_tag = "abandoned" if s.get("status") == "abandoned" else ("verified" if ver.get("ok") else ("unverified" if s.get("status") in {"failed", "completed"} else "-"))
        detail = s.get("error") or ver.get("reason") or ""
        lines.append(f"  [{s['step_id']}] {s['status']:16s} tier={s['permission_tier']:16s} ver={v_tag:10s} {s['skill']} — {detail}")
    cps = mission.get("checkpoints") or []
    if cps:
        lines.append("Checkpoints:")
        for cp in cps[-6:]:
            lines.append(f"  - {cp.get('step_id') or '-'}: {cp.get('note') or cp.get('summary') or ''}")
    recs = mission.get("recovery_history") or []
    if recs:
        lines.append(f"Recovery History ({len(recs)}):")
        for rh in recs[-5:]:
            lines.append(f"  - {rh.get('step_id', '-')}: {rh.get('error') or rh.get('reason') or ''}")
    trans = mission.get("transitions") or []
    if trans:
        chain = " -> ".join(str(t.get("to") or "") for t in trans[-8:])
        lines.append(f"Transitions    : {chain}")
    return "\n".join(lines)
