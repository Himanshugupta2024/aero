"""Unified resumable Mission Orchestrator for Aero 3.0.

Reuses planner._topo_order(), resources.ExecutionBudget, skill_registry,
permission_policy, task_state, and verification_engine.
"""

from __future__ import annotations

import hashlib
import re
import time
from typing import Any

from . import permission_policy, planner, resources, verification_engine
from .skill_registry import SkillRegistry, build_default_registry
from .task_state import TaskStateStore


def _make_idempotency_key(task_id: str, step_id: str, skill: str, params: dict[str, Any]) -> str:
    raw = f"{task_id}:{step_id}:{skill}:{sorted((str(k), str(v)) for k, v in (params or {}).items())}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _resolve_placeholders(obj: Any, outputs_by_step: dict[str, dict[str, Any]]) -> Any:
    """Resolve '$step.<step_id>.<field>' references from verified prior step outputs."""
    if isinstance(obj, str) and obj.startswith("$step."):
        parts = obj.split(".", 2)
        if len(parts) == 3:
            _prefix, sid, fld = parts
            src = outputs_by_step.get(sid) or {}
            if fld in src:
                return src[fld]
        return ""
    if isinstance(obj, dict):
        return {k: _resolve_placeholders(v, outputs_by_step) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_resolve_placeholders(v, outputs_by_step) for v in obj]
    return obj


def _build_deterministic_steps(goal: str) -> tuple[dict[str, Any], list[str], list[dict[str, Any]]]:
    """Map common high-value goals into validated multi-skill step plans without needing LLM."""
    raw = " ".join((goal or "").split()).strip()
    low = raw.lower()

    if any(tok in low for tok in ("job", "autocad", "resume", "cover letter", "naukri", "indeed")) and "post" not in low:
        m_role = re.search(r"\b(?:find|search|suitable)\s+(?:suitable\s+)?([a-z0-9 +#-]+?)\s+(?:jobs?|roles?|openings?)\b", raw, re.I)
        role = (m_role.group(1).strip() if m_role else "").strip()
        if not role and "autocad" in low:
            role = "AutoCAD"
        m_loc = re.search(r"\bin\s+([a-z][a-z ]{1,24})(?:,|\band\b|\bfor\b|$)", raw, re.I)
        loc = (m_loc.group(1).strip().title() if m_loc else "India")
        exp = "fresher" if "fresher" in low else ""
        if not role:
            return {"domain": "jobs", "location": loc}, ["job_role"], []
        steps = [
            {
                "step_id": "search_jobs",
                "title": f"Search {role} jobs in {loc}",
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
        return {"domain": "jobs", "role": role, "location": loc, "experience_level": exp}, [], steps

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

    if any(tok in low for tok in ("repo", "github", "diff", "bug", "test suite", "regression test")):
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

    steps = [
        {
            "step_id": "system_status",
            "title": "Check host resources before planning",
            "skill": "desktop.system_status",
            "params": {"metric": "resources"},
            "depends_on": [],
        }
    ]
    return {"domain": "general", "raw_goal": raw}, [], steps


class MissionEngine:
    """Lifecycle manager orchestrating Aero 3.0 autonomous missions safely."""

    def __init__(
        self,
        *,
        store: TaskStateStore | None = None,
        registry: SkillRegistry | None = None,
        memory: Any = None,
        brain: Any = None,
    ) -> None:
        self.store = store or TaskStateStore()
        self.registry = registry or build_default_registry()
        self.memory = memory
        self.brain = brain

    def _llm_plan_steps(self, goal: str) -> list[dict[str, Any]] | None:
        """Ask the configured AI brain for ordered registered-skill steps (fail-safe, zero dynamic code)."""
        if self.brain is None or not hasattr(self.brain, "ask_json"):
            return None
        allowed_specs = self.registry.list_specs()
        catalog = ", ".join(f"{s['name']}({','.join(s['input_schema'].keys())})" for s in allowed_specs[:24])
        prompt = (
            f"Goal: {goal}\n"
            f"Registered skills ONLY: {catalog}\n"
            'Return strict JSON ONLY: {"steps":[{"step_id":"s1","title":"...","skill":"registered.name","params":{},"depends_on":[]}]}. '
            "Never invent unregistered skills or grant permissions."
        )
        try:
            obj, _used = self.brain.ask_json(prompt, system="Plan strictly using registered Aero skills as JSON.", max_tokens=512, task_type="json")
        except Exception:
            return None
        if not isinstance(obj, dict) or not isinstance(obj.get("steps"), list):
            return None
        raw = [x for x in obj["steps"][:8] if isinstance(x, dict) and x.get("skill")]
        return raw or None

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
    ) -> dict[str, Any]:
        """Create, understand, plan, and validate a mission without executing side effects."""
        tid = self.store.create_mission(goal, task_id=task_id, replay_mode=replay, ttl_s=ttl_s)
        self.store.transition(tid, "UNDERSTANDING")
        structured, missing, det_steps = _build_deterministic_steps(goal)

        if explicit_steps is not None:
            raw_steps = list(explicit_steps)
            missing = []
        elif structured.get("domain") == "general" and use_llm:
            ai_steps = self._llm_plan_steps(goal)
            raw_steps = ai_steps if ai_steps else det_steps
        else:
            raw_steps = det_steps

        if missing:
            self.store.update_mission(tid, structured_goal=structured, required_inputs=missing)
            self.store.transition(tid, "CLARIFICATION", summary=f"Missing required input(s): {', '.join(missing)}")
            return self.store.load_mission(tid) or {"task_id": tid, "status": "CLARIFICATION"}

        self.store.transition(tid, "PLANNING")
        self.store.update_mission(tid, structured_goal=structured, required_inputs=[])
        self.store.transition(tid, "VALIDATION")

        validated_steps: list[dict[str, Any]] = []
        selected_skills: list[str] = []
        validation_errors: list[str] = []

        for idx, rs in enumerate(raw_steps, start=1):
            sid = str(rs.get("step_id") or f"s{idx}").strip()
            sname = str(rs.get("skill") or "").strip().lower()
            params = dict(rs.get("params") or {})
            spec = self.registry.get(sname)
            if spec is None:
                validation_errors.append(f"Step '{sid}': unregistered skill '{sname}' rejected.")
                continue
            # Ignore any LLM-supplied 'permission' / 'permission_tier' downgrade completely!
            dec = permission_policy.classify_skill_permission(sname, params, declared_tier=spec.permission_tier)
            if dec.blocked:
                validation_errors.append(f"Step '{sid}': blocked by policy ({dec.reason}).")
                continue
            ik = str(rs.get("idempotency_key") or _make_idempotency_key(tid, sid, sname, params))
            validated_steps.append({
                "step_id": sid,
                "title": str(rs.get("title") or spec.description),
                "skill": sname,
                "params": params,
                "depends_on": list(rs.get("depends_on") or []),
                "permission_tier": dec.tier,
                "idempotency_key": ik,
                "verifier": str(rs.get("verifier") or spec.verifier),
                "expect": dict(rs.get("expect") or {}),
                "max_retries": int(rs.get("max_retries", 1)),
                "timeout_s": float(rs.get("timeout_s", spec.timeout_s)),
                "status": "pending",
                "attempts": 0,
            })
            selected_skills.append(sname)

        if validation_errors:
            err_msg = "; ".join(validation_errors)
            self.store.save_steps(tid, validated_steps)
            self.store.update_mission(tid, plan=validated_steps, selected_skills=selected_skills)
            self.store.transition(tid, "FAILED", error=err_msg, summary=err_msg)
            return self.store.load_mission(tid) or {"task_id": tid, "status": "FAILED", "error": err_msg}

        self.store.save_steps(tid, validated_steps)
        est = self._estimate_resources(validated_steps)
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
        return self.store.load_mission(tid) or {"task_id": tid}

    def run_mission(
        self,
        task_id: str,
        *,
        dry_run: bool = False,
        approve_step_ids: tuple[str, ...] | set[str] = (),
        killswitch: Any = None,
        max_seconds: float = 120.0,
    ) -> dict[str, Any]:
        """Execute validated mission steps in topological order with verification & resume."""
        self.store.expire_stale_missions()
        mission = self.store.load_mission(task_id)
        if mission is None:
            return {"ok": False, "error": f"Mission '{task_id}' not found."}
        if mission["status"] in {"COMPLETED", "CANCELLED"}:
            return mission
        if mission["status"] == "FAILED" and "expired" in str(mission.get("error") or "").lower():
            return mission

        t0 = time.monotonic()
        replay = bool(dry_run or mission.get("replay_mode"))
        approved_set = set(approve_step_ids) | {
            str(a.get("step_id"))
            for a in (mission.get("approvals") or [])
            if str(a.get("decision") or "").lower() == "approved"
        }

        steps = list(mission.get("steps") or [])
        # Reuse planner._topo_order() for dependency ordering.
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
        ordered_ids = [st.id for st in planner._topo_order(subtasks)]
        by_id = {s["step_id"]: dict(s) for s in steps}

        budget = resources.ExecutionBudget(max_steps=max(1, len(steps) * 2), max_seconds=max(5.0, float(max_seconds)), max_llm_calls=15)
        outputs_by_step: dict[str, dict[str, Any]] = {
            s["step_id"]: dict(s.get("output") or {})
            for s in steps
            if s.get("status") == "completed"
        }
        evidence_map: dict[str, Any] = dict(mission.get("verification_evidence") or {})
        rec_hist: list[dict[str, Any]] = list(mission.get("recovery_history") or [])
        side_effects_attempted = 0

        if mission["status"] in {"VALIDATION", "WAITING_APPROVAL", "PAUSED", "PARTIAL", "FAILED"}:
            self.store.transition(task_id, "EXECUTING")

        completed_n = 0
        failed_n = 0
        waiting_n = 0
        cancelled = False

        for sid in ordered_ids:
            st = by_id[sid]
            if killswitch is not None and getattr(killswitch, "stopped", False) is True:
                cancelled = True
                break
            cur_state = (self.store.load_mission(task_id) or {}).get("status")
            if cur_state == "CANCELLED":
                cancelled = True
                break

            if st["status"] == "completed":
                completed_n += 1
                continue

            # Idempotency / duplicate external action protection across restarts & resumes.
            if not replay:
                prev_exec = self.store.has_executed_key(st["idempotency_key"])
                if prev_exec is not None:
                    outputs_by_step[sid] = dict(prev_exec["output"] or {})
                    self.store.update_step(task_id, sid, status="completed", attempts=int(st["attempts"]), output=outputs_by_step[sid], verification={"ok": True, "reason": "skipped_duplicate_idempotency_key"})
                    completed_n += 1
                    continue

            spec = self.registry.get(st["skill"])
            if spec is None:
                self.store.update_step(task_id, sid, status="failed", attempts=1, error="Unregistered skill")
                failed_n += 1
                continue

            # Re-evaluate permission authoritatively before execution.
            resolved_params = _resolve_placeholders(st["params"], outputs_by_step)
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

            ok_b, b_why = budget.check(killswitch=killswitch)
            if not ok_b:
                cancelled = "stop" in b_why.lower() or "esc" in b_why.lower()
                rec_hist.append({"step_id": sid, "reason": b_why, "ts": round(time.time(), 3)})
                break
            budget.steps_used += 1

            attempts = int(st["attempts"])
            run_attempts = 0
            max_att = max(1, int(st["max_retries"]) + 1)
            step_ok = False
            last_out: dict[str, Any] = {}
            last_ver: dict[str, Any] = {}
            last_err = ""
            while run_attempts < max_att:
                if killswitch is not None and getattr(killswitch, "stopped", False) is True:
                    cancelled = True
                    break
                run_attempts += 1
                attempts += 1
                if dec.tier != "readonly":
                    side_effects_attempted += 1
                try:
                    last_out = self.registry.execute(
                        st["skill"],
                        resolved_params,
                        {"memory": self.memory, "brain": self.brain, "dry_run": False, "task_id": task_id},
                    )
                except Exception as exc:
                    last_out = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                self.store.transition(task_id, "VERIFYING")
                v_ok, v_msg, v_ev = verification_engine.verify_step_output(st["verifier"], last_out, st.get("expect"))
                last_ver = {"ok": v_ok, "reason": v_msg, "evidence": v_ev}
                if v_ok:
                    step_ok = True
                    break
                last_err = v_msg
                rec_hist.append({"step_id": sid, "attempt": attempts, "error": v_msg, "ts": round(time.time(), 3)})
                self.store.transition(task_id, "EXECUTING")

            if cancelled:
                break
            if step_ok:
                outputs_by_step[sid] = last_out
                evidence_map[sid] = last_ver
                self.store.update_step(task_id, sid, status="completed", attempts=attempts, output=last_out, verification=last_ver)
                if not spec.idempotent or dec.tier != "readonly":
                    self.store.record_executed_key(st["idempotency_key"], task_id, sid, last_out)
                self.store.append_checkpoint(task_id, f"Verified {sid}", step_id=sid)
                completed_n += 1
                self.store.transition(task_id, "EXECUTING")
            else:
                self.store.update_step(task_id, sid, status="failed", attempts=attempts, output=last_out, verification=last_ver, error=last_err)
                failed_n += 1
                self.store.transition(task_id, "EXECUTING")

        elapsed_ms = int((time.monotonic() - t0) * 1000)
        snap = resources.get_resource_snapshot()
        res_usage = dict(mission.get("resource_usage") or {})
        res_usage.update({"ram_avail_mb": snap.ram_avail_mb, "vram_free_mb": snap.vram_free_mb})
        self.store.update_mission(
            task_id,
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
        elif waiting_n > 0:
            final_status = "WAITING_APPROVAL"
            summary = f"Waiting approval ({waiting_n} step(s)); {completed_n}/{total} verified."
        elif failed_n == 0 and completed_n == total:
            final_status = "COMPLETED"
            summary = f"{'Replay simulated' if replay else 'Completed'} {completed_n}/{total} step(s)."
        elif completed_n > 0:
            final_status = "PARTIAL"
            summary = f"Partial completion: {completed_n}/{total} verified, {failed_n} failed."
        else:
            final_status = "FAILED"
            summary = f"Failed ({failed_n}/{total} failed)."

        self.store.transition(task_id, final_status, summary=summary)
        loaded = self.store.load_mission(task_id) or {"task_id": task_id, "status": final_status}
        loaded["side_effects_attempted"] = side_effects_attempted
        loaded["ok"] = final_status in {"COMPLETED"}
        return loaded

    def approve_step(self, task_id: str, step_id: str = "", *, actor: str = "cli", killswitch: Any = None) -> dict[str, Any]:
        m = self.store.load_mission(task_id)
        if m is None:
            return {"ok": False, "error": f"Mission '{task_id}' not found."}
        targets = [step_id] if step_id else [s["step_id"] for s in m["steps"] if s["status"] == "waiting_approval"]
        if not targets:
            return {"ok": False, "error": "No steps awaiting approval."}
        for sid in targets:
            self.store.record_approval(task_id, sid, "approved", actor=actor)
        return self.run_mission(task_id, approve_step_ids=set(targets), killswitch=killswitch)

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
        v_tag = "verified" if ver.get("ok") else ("unverified" if s.get("status") in {"failed", "completed"} else "-")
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
