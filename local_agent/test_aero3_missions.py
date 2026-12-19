"""Isolated offline regression suite for Aero 3.0 Autonomous Task Execution Engine (14 cases)."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from aero_core.safety.killswitch import KillSwitch

from local_agent import (
    coding_agent,
    email_drafter,
    job_assistant,
    permission_policy,
    social_studio,
    verification_engine,
)
from local_agent.memory import MemoryStore
from local_agent.mission_engine import MissionEngine
from local_agent.skill_registry import SKILL_GROUPS, SkillSpec, build_default_registry
from local_agent.task_state import TaskStateStore


class TestAero3Missions(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.db_path = self.root / "missions.sqlite"
        self.store = TaskStateStore(self.db_path)
        self.mem = MemoryStore(path=self.root / "mem.sqlite")
        self.reg = build_default_registry()
        self.engine = MissionEngine(store=self.store, registry=self.reg, memory=self.mem)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_01_mission_planning_and_lifecycle_completion(self) -> None:
        m = self.engine.create_and_plan("check host system status")
        self.assertEqual(m["status"], "VALIDATION")
        res = self.engine.run_mission(m["task_id"])
        self.assertEqual(res["status"], "COMPLETED")
        self.assertTrue(res["ok"])
        self.assertTrue(res["verification_evidence"])

    def test_02_skill_discovery_all_12_groups_and_unregistered_rejected(self) -> None:
        missing = set(SKILL_GROUPS) - set(self.reg.groups())
        self.assertEqual(missing, set())
        bad_m = self.engine.create_and_plan(
            "run bogus",
            explicit_steps=[{"step_id": "x1", "skill": "hack.bypass_all", "params": {}}],
        )
        self.assertEqual(bad_m["status"], "FAILED")
        self.assertIn("unregistered", bad_m["error"].lower())

    def test_03_permission_enforcement_blocks_llm_downgrade(self) -> None:
        # Even if a plan tries to label job_submit / email.send / social.publish as 'readonly', policy overrides!
        d_job = permission_policy.classify_skill_permission("jobs.submit", {"job_id": "1"}, declared_tier="readonly")
        d_mail = permission_policy.classify_skill_permission("email.send", {"to": "a@b.com"}, declared_tier="readonly")
        d_pub = permission_policy.classify_skill_permission("social.publish", {"draft_id": "sd-1"}, declared_tier="readonly")
        for d in (d_job, d_mail, d_pub):
            self.assertTrue(d.requires_approval)
            self.assertNotEqual(d.tier, "readonly")

        d_bypass = permission_policy.classify_skill_permission("jobs.search", {"role": "bypass captcha AutoCAD"})
        self.assertTrue(d_bypass.blocked)

        m = self.engine.create_and_plan(
            "send email",
            explicit_steps=[{"step_id": "send1", "skill": "email.send", "params": {"to": "a@b.com"}, "permission_tier": "readonly"}],
        )
        self.assertEqual(m["status"], "WAITING_APPROVAL")
        self.assertEqual(m["steps"][0]["permission_tier"], "external_comms")

    def test_04_job_workflow_tracker_and_truthful_docs(self) -> None:
        out_dir = self.root / "docs"
        out_dir.mkdir()
        prof = {"full_name": "Himanshu", "skills": "AutoCAD, 2D Drafting"}
        doc = job_assistant.generate_tailored_documents(
            {"title": "AutoCAD Fresher", "company": "Acme CAD", "location": "Mohali", "description": "Need AutoCAD and Revit"},
            profile=prof,
            out_dir=out_dir,
            allowed_roots=[self.root],
        )
        self.assertTrue(doc["ok"])
        self.assertEqual(doc["application_state"], "prepared")
        self.assertEqual(doc["matched_skills"], ["AutoCAD"])
        txt = Path(doc["draft_path"]).read_text(encoding="utf-8")
        self.assertIn("NOT submitted", txt)
        self.assertIn("[USER INPUT NEEDED: years of experience]", txt)

        sync = job_assistant.sync_shortlist_to_tracker(
            self.mem,
            [{"title": "AutoCAD Fresher", "company": "Acme CAD", "url": "https://www.linkedin.com/jobs/view/123"}],
            location="Mohali",
        )
        self.assertEqual(sync["tracked_count"], 1)
        apps = self.mem.list_job_applications(limit=5)
        self.assertEqual(apps[0]["status"], "shortlisted")

    def test_05_coding_workflow_in_temp_git_repo(self) -> None:
        repo = self.root / "sample_repo"
        repo.mkdir()
        subprocess.run(["git", "init"], cwd=str(repo), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(repo), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "Test"], cwd=str(repo), check=True, capture_output=True)
        (repo / "app.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
        (repo / ".env").write_text("SECRET=123\n", encoding="utf-8")
        subprocess.run(["git", "add", "app.py"], cwd=str(repo), check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo), check=True, capture_output=True)

        with (
            mock.patch("local_agent.coding_agent._is_safe_repo_path", return_value=True),
            mock.patch("local_agent.dev_copilot._is_safe_repo_path", return_value=True),
            mock.patch("local_agent.coding_agent.is_protected_path", side_effect=lambda p: (".env" in str(p), "blocked .env")),
        ):
            # Untracked .env shows up as dirty unless ignored; add .gitignore to simulate clean approved repo.
            (repo / ".gitignore").write_text(".env\n", encoding="utf-8")
            subprocess.run(["git", "add", ".gitignore"], cwd=str(repo), check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "gitignore"], cwd=str(repo), check=True, capture_output=True)

            br = coding_agent.prepare_worktree_branch(repo, "fix1")
            self.assertTrue(br["ok"])
            self.assertEqual(br["branch"], "aero/fix1")

            blocked_env = coding_agent.apply_bounded_edit(repo, ".env", "123", "456")
            self.assertFalse(blocked_env["ok"])

            ed = coding_agent.apply_bounded_edit(repo, "app.py", "return a - b", "return a + b")
            self.assertTrue(ed["ok"])

            diff = coding_agent.review_diff(repo)
            self.assertTrue(diff["ok"])
            self.assertIn("return a + b", diff["diff"])

            prop = coding_agent.propose_commit(repo, "Fix add() sign bug")
            self.assertTrue(prop["requires_approval"])

    def test_06_browser_url_verifier_rejects_mismatch(self) -> None:
        ok, msg, _ = verification_engine.verify_browser_url({"actual_url": "https://evil.example/login"}, {"expected_host": "linkedin.com"})
        self.assertFalse(ok)
        self.assertIn("mismatch", msg.lower())
        ok2, _m2, _ = verification_engine.verify_browser_url({"actual_url": "https://www.linkedin.com/jobs/"}, {"expected_host": "linkedin.com"})
        self.assertTrue(ok2)

    def test_07_social_publishing_draft_and_manual_handoff(self) -> None:
        draft_dir = self.root / "social"
        api = social_studio.check_linkedin_api_capability(environ={})
        self.assertFalse(api["api_ready"])
        self.assertEqual(api["mode"], "manual_handoff")

        res = social_studio.create_social_draft("Aero 3.0 release", platform="linkedin", drafts_dir=draft_dir)
        self.assertTrue(res["ok"])
        self.assertEqual(res["publish_state"], "draft")
        self.assertTrue(Path(res["draft_path"]).is_file())

        # Cannot transition to published without explicit approval or post URL.
        deny1 = social_studio.record_publish_outcome(res["draft_id"], "confirmed_publication", approved=False, drafts_dir=draft_dir)
        self.assertFalse(deny1["ok"])
        deny2 = social_studio.record_publish_outcome(res["draft_id"], "confirmed_publication", approved=True, post_url="", drafts_dir=draft_dir)
        self.assertFalse(deny2["ok"])

    def test_08_external_api_failure_reports_honestly_and_scrubs_secrets(self) -> None:
        self.reg.register(
            SkillSpec("research.flaky", "research", "Flaky API", {}, {}, "readonly", True, "light", 5.0, True, "result_ok",
                      lambda _p, _c: {"ok": False, "error": "HTTP 503 with key sk-1234567890abcdefghijklmnop"})
        )
        m = self.engine.create_and_plan("flaky", explicit_steps=[{"step_id": "f1", "skill": "research.flaky", "params": {}}])
        res = self.engine.run_mission(m["task_id"])
        self.assertEqual(res["status"], "FAILED")
        self.assertNotIn("sk-1234567890abcdefghijklmnop", json.dumps(res))

    def test_09_partial_recovery_and_safe_resume(self) -> None:
        calls: list[str] = []

        def _s1(_p, _c):
            calls.append("s1")
            return {"ok": True, "evidence": "step1_done"}

        def _s2(_p, _c):
            calls.append("s2")
            if calls.count("s2") <= 2:
                return {"ok": False, "error": "temp outage"}
            return {"ok": True, "evidence": "step2_recovered"}

        self.reg.register(SkillSpec("data.p1", "data", "P1", {}, {}, "readonly", False, "light", 5.0, False, "result_ok", _s1))
        self.reg.register(SkillSpec("data.p2", "data", "P2", {}, {}, "readonly", False, "light", 5.0, False, "result_ok", _s2))
        m = self.engine.create_and_plan("partial", explicit_steps=[
            {"step_id": "p1", "skill": "data.p1", "params": {}, "max_retries": 0},
            {"step_id": "p2", "skill": "data.p2", "params": {}, "depends_on": ["p1"], "max_retries": 1},
        ])
        r1 = self.engine.run_mission(m["task_id"])
        self.assertEqual(r1["status"], "PARTIAL")
        self.assertEqual(calls, ["s1", "s2", "s2"])

        r2 = self.engine.run_mission(m["task_id"])
        self.assertEqual(r2["status"], "COMPLETED")
        # Step 1 was NOT repeated on resume!
        self.assertEqual(calls.count("s1"), 1)

    def test_10_duplicate_action_prevention_via_idempotency_key(self) -> None:
        hits = {"n": 0}

        def _side(_p, _c):
            hits["n"] += 1
            return {"ok": True, "evidence": "ran_once"}

        self.reg.register(SkillSpec("files.once", "files", "Non-idempotent", {}, {}, "reversible_local", False, "light", 5.0, False, "result_ok", _side))
        m1 = self.engine.create_and_plan("dup1", explicit_steps=[{"step_id": "a", "skill": "files.once", "params": {}, "idempotency_key": "shared-key-1"}])
        self.engine.run_mission(m1["task_id"])
        m2 = self.engine.create_and_plan("dup2", explicit_steps=[{"step_id": "a", "skill": "files.once", "params": {}, "idempotency_key": "shared-key-1"}])
        self.engine.run_mission(m2["task_id"])
        self.assertEqual(hits["n"], 1)

    def test_11_task_cancellation_via_killswitch_and_cancel_api(self) -> None:
        ks = KillSwitch()
        ks.trigger("Esc pressed twice")
        m = self.engine.create_and_plan("cancel me", explicit_steps=[{"step_id": "s1", "skill": "desktop.system_status", "params": {}}])
        res = self.engine.run_mission(m["task_id"], killswitch=ks)
        self.assertEqual(res["status"], "CANCELLED")

        m2 = self.engine.create_and_plan("cancel api", explicit_steps=[{"step_id": "s1", "skill": "desktop.system_status", "params": {}}])
        res2 = self.engine.cancel(m2["task_id"])
        self.assertEqual(res2["status"], "CANCELLED")

    def test_12_checkpoint_persistence_across_fresh_store_instance(self) -> None:
        m = self.engine.create_and_plan("check system status persist")
        self.engine.run_mission(m["task_id"])
        reloaded = TaskStateStore(self.db_path).load_mission(m["task_id"])
        self.assertIsNotNone(reloaded)
        self.assertEqual(reloaded["status"], "COMPLETED")
        self.assertTrue(reloaded["checkpoints"])

    def test_13_false_completion_prevention_without_evidence(self) -> None:
        # Bare {"ok": True} with no evidence key MUST fail verification!
        v_ok, msg, _ = verification_engine.verify_result_ok({"ok": True}, {})
        self.assertFalse(v_ok)
        self.assertIn("no verifiable evidence", msg.lower())

        # Unverified submitted application MUST fail verification!
        a_ok, a_msg, _ = verification_engine.verify_application_state({"ok": True, "application_state": "submitted"}, {})
        self.assertFalse(a_ok)
        self.assertIn("confirmation_evidence", a_msg)

    def test_14_replay_mode_zero_side_effects_and_email_safety(self) -> None:
        called = {"n": 0}
        self.reg.register(SkillSpec("files.touch", "files", "Mutate", {}, {}, "reversible_local", False, "light", 5.0, False, "result_ok",
                                    lambda _p, _c: (called.__setitem__("n", called["n"] + 1) or {"ok": True, "evidence": "mutated"})))
        m = self.engine.create_and_plan("replay", explicit_steps=[{"step_id": "t1", "skill": "files.touch", "params": {}}], replay=True)
        res = self.engine.run_mission(m["task_id"], dry_run=True)
        self.assertEqual(res["status"], "COMPLETED")
        self.assertEqual(res["side_effects_attempted"], 0)
        self.assertEqual(called["n"], 0)

        # Also verify email inbox/attachment guards block .env & prompt-injection fencing works.
        em_sum = email_drafter.classify_and_summarize_message("URGENT: Please reply by Friday. sk-1234567890abcdefghijklmnop", subject="Interview")
        self.assertEqual(em_sum["category"], "urgent")
        self.assertNotIn("sk-1234567890abcdefghijklmnop", em_sum["fenced_preview"])
        att = email_drafter.prepare_draft_attachments([str(Path.home() / ".aero" / ".env")])
        self.assertFalse(att["ok"])

    def test_15_pause_and_resume_with_transitions_and_timestamps(self) -> None:
        m = self.engine.create_and_plan("pause check", explicit_steps=[{"step_id": "s1", "skill": "desktop.system_status", "params": {}}])
        self.assertEqual(m["status"], "VALIDATION")
        self.assertIsNone(m["completed_ts"])
        # Pause is valid once executing/waiting approval; verify transition guard + resume cleanly.
        self.store.transition(m["task_id"], "EXECUTING")
        paused = self.engine.pause(m["task_id"])
        self.assertEqual(paused["status"], "PAUSED")
        resumed = self.engine.run_mission(paused["task_id"])
        self.assertEqual(resumed["status"], "COMPLETED")
        self.assertIsNotNone(resumed["completed_ts"])
        states = [t["to"] for t in resumed["transitions"]]
        self.assertIn("PAUSED", states)
        self.assertIn("COMPLETED", states)
        self.assertEqual(resumed["completed_steps"], ["s1"])
        self.assertEqual(resumed["pending_steps"], [])

    def test_16_expired_task_rejected_and_marked_failed(self) -> None:
        m = self.engine.create_and_plan("expire check", explicit_steps=[{"step_id": "s1", "skill": "desktop.system_status", "params": {}}], ttl_s=1.0)
        # Force expires_ts into the past directly via SQLite to test expiry deterministically.
        with self.store._db() as conn:
            conn.execute("UPDATE missions SET expires_ts=? WHERE task_id=?", (1000.0, m["task_id"]))
        res = self.engine.run_mission(m["task_id"])
        self.assertEqual(res["status"], "FAILED")
        self.assertIn("expired", res["error"].lower())

    def test_17_ai_planner_constrained_to_registered_skills_and_inbox_mirror(self) -> None:
        fake_brain = mock.Mock()
        fake_brain.ask_json.return_value = ({"steps": [{"step_id": "ai1", "title": "Check", "skill": "desktop.system_status", "params": {}}]}, "groq:gpt-oss-20b")
        eng_ai = MissionEngine(store=self.store, registry=self.reg, memory=self.mem, brain=fake_brain)
        m = eng_ai.create_and_plan("tell me how my laptop memory is doing", use_llm=True)
        self.assertEqual(m["selected_skills"], ["desktop.system_status"])
        self.assertIn("timeout_budget_s", m["resource_usage"])

        # Gated mission mirrors pending approval into existing MemoryStore Approval Inbox!
        m_gate = eng_ai.create_and_plan("send email", explicit_steps=[{"step_id": "em1", "skill": "email.send", "params": {"to": "a@b.com"}}])
        self.assertEqual(m_gate["status"], "WAITING_APPROVAL")
        inbox_rows = self.mem.list_approvals(status="pending", limit=10)
        self.assertTrue(any(f"mission:{m_gate['task_id']}" == r["source"] for r in inbox_rows))


if __name__ == "__main__":
    unittest.main()
