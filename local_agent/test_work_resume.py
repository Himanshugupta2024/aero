"""Regression suite for Aero 3.0 Unfinished Work — Reopen & Finish (MVP)."""

from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from aero_core.safety.killswitch import KillSwitch

from local_agent import cli, work_resume
from local_agent.executor import ExecutionResult, WindowsExecutor
from local_agent.memory import MemoryStore
from local_agent.mission_engine import MissionEngine
from local_agent.router import Intent, IntentRouter
from local_agent.skill_registry import SkillSpec, build_default_registry
from local_agent.task_state import TaskStateStore


class TestUnfinishedWorkResume(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.mem = MemoryStore(path=self.root / "mem.sqlite")
        self.store = TaskStateStore(self.root / "missions.sqlite")
        self.ckpt = self.root / "goal_checkpoints.json"
        self.router = IntentRouter(memory=self.mem)
        self.reg = build_default_registry()
        self.calls: list[str] = []
        self.reg.register(
            SkillSpec(
                name="test.step_done",
                group="desktop",
                description="already done step",
                input_schema={},
                output_schema={},
                permission_tier="readonly",
                requires_online=False,
                resource_class="light",
                idempotent=True,
                timeout_s=10.0,
                verifier="result_ok",
                handler=lambda p, c: (self.calls.append("done"), {"ok": True, "evidence": {"ok": 1}})[1],
            )
        )
        self.reg.register(
            SkillSpec(
                name="test.step_left",
                group="desktop",
                description="remaining step",
                input_schema={},
                output_schema={},
                permission_tier="readonly",
                requires_online=False,
                resource_class="light",
                idempotent=True,
                timeout_s=10.0,
                verifier="result_ok",
                handler=lambda p, c: (self.calls.append("left"), {"ok": True, "evidence": {"ok": 2}})[1],
            )
        )
        self.eng = MissionEngine(store=self.store, registry=self.reg, memory=self.mem)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_01_ranking_and_filtering_skips_completed_expired_and_protected(self) -> None:
        now = time.time()
        # Completed mission -> skipped
        m_done = self.eng.create_and_plan("done task", explicit_steps=[{"step_id": "s1", "skill": "test.step_done", "params": {}}])
        self.eng.run_mission(m_done["task_id"])
        # Paused mission -> included
        m_paused = self.eng.create_and_plan("AutoCAD report mission", explicit_steps=[{"step_id": "s1", "skill": "test.step_left", "params": {}}])
        self.eng.pause(m_paused["task_id"])
        # Active goal checkpoint -> included; expired checkpoint -> skipped
        self.ckpt.write_text(
            json.dumps(
                {
                    "gk-1": {"checkpoint_id": "gk-1", "goal": "Finish LinkedIn shortlist", "status": "paused", "reason": "Waiting", "completed_steps": ["open"], "updated_ts": now - 10},
                    "gk-old": {"checkpoint_id": "gk-old", "goal": "Very old task", "status": "paused", "updated_ts": now - 10 * 86400},
                    "gk-done": {"checkpoint_id": "gk-done", "goal": "Finished goal", "status": "done", "updated_ts": now},
                }
            ),
            encoding="utf-8",
        )
        # Safe project included; protected ~/.ssh project skipped
        safe_dir = self.root / "myproj"
        safe_dir.mkdir()
        self.mem.upsert_project("AeroDemo", path=str(safe_dir), last_task="Init", next_step="Verify tests")
        self.mem.upsert_project("SecretSSH", path=str(Path.home() / ".ssh"), last_task="Bad", next_step="Never")

        _orig_prot = work_resume.is_protected_path

        def _test_prot(p):
            s = str(p).lower()
            if ".ssh" in s:
                return True, "Protected directory blocked: .ssh"
            if str(self.root).lower() in s:
                return False, ""
            return _orig_prot(p)

        with mock.patch("local_agent.work_resume.is_protected_path", side_effect=_test_prot):
            items = work_resume.list_unfinished_work(memory=self.mem, mission_store=self.store, checkpoint_path=self.ckpt, now=now)
            ids = {it["id"] for it in items}
            self.assertIn(f"mission:{m_paused['task_id']}", ids)
            self.assertIn("goal:gk-1", ids)
            self.assertIn("project:aerodemo", ids)
            self.assertNotIn(f"mission:{m_done['task_id']}", ids)
            self.assertNotIn("goal:gk-old", ids)
            self.assertNotIn("goal:gk-done", ids)
            self.assertNotIn("project:secretssh", ids)

            # Multiple items without query -> ambiguous (never guesses!)
            amb = work_resume.resolve_unfinished_work(memory=self.mem, mission_store=self.store, checkpoint_path=self.ckpt, now=now)
            self.assertEqual(amb["status"], "ambiguous")
            self.assertLessEqual(len(amb["candidates"]), 3)

            # Specific query picks single match
            one = work_resume.resolve_unfinished_work(memory=self.mem, mission_store=self.store, checkpoint_path=self.ckpt, query="AeroDemo", now=now)
            self.assertEqual(one["status"], "single")
            self.assertEqual(one["item"]["id"], "project:aerodemo")

    def test_02_multilingual_routing_and_media_not_hijacked(self) -> None:
        for text in (
            "जो काम छोड़ दिया था उसे खोल कर पूरा करो",
            "अधूरा काम पूरा करो",
            "mera adhura kaam open karke pura karo",
            "jo kaam maine chhod diya tha use open karke pura karo",
            "finish what I was working on",
            "reopen and finish my unfinished work",
        ):
            with self.subTest(text=text):
                its = self.router.route(text)
                self.assertEqual(len(its), 1, its)
                self.assertEqual(its[0].kind, "resume_work")

        # Media commands stay owned by local_media_control
        m_it = self.router.route("resume my movie in chrome")
        self.assertEqual(m_it[0].kind, "local_media_control")
        # Explicit project recall keeps existing answer behavior
        self.mem.upsert_project("FlatFlick", path=str(self.root), last_task="Fixed auth", next_step="Deploy API")
        p_it = self.router.route("continue my project flatflick")
        self.assertEqual(p_it[0].kind, "answer")

    def test_03_executor_resumes_mission_project_goal_and_honors_killswitch(self) -> None:
        ks = KillSwitch()
        ex = WindowsExecutor(memory=self.mem, killswitch=ks)

        # 1. Mission resume finishes remaining step and respects AutonomyMode
        m = self.eng.create_and_plan(
            "Finish report",
            explicit_steps=[
                {"step_id": "s1", "skill": "test.step_done", "params": {}},
                {"step_id": "s2", "skill": "test.step_left", "params": {}, "depends_on": ["s1"]},
            ],
        )
        self.eng.pause(m["task_id"])
        with mock.patch("local_agent.mission_engine.MissionEngine", return_value=self.eng):
            r_m = ex.run_one(Intent("resume_work", target="report", raw_text="finish report"), reply_lang="en")
        self.assertTrue(r_m.ok)
        self.assertIn("COMPLETED", r_m.message)
        self.assertEqual(self.calls, ["done", "left"])

        # 2. Critical mission step stays WAITING_APPROVAL even when resumed
        m_crit = self.eng.create_and_plan(
            "Send proposal mail",
            explicit_steps=[{"step_id": "em1", "skill": "email.send", "params": {"to": "a@example.com"}}],
        )
        self.eng.pause(m_crit["task_id"])
        with mock.patch("local_agent.mission_engine.MissionEngine", return_value=self.eng):
            r_c = ex.run_one(Intent("resume_work", target="proposal", raw_text="finish proposal"), reply_lang="en")
        self.assertIn("WAITING_APPROVAL", r_c.message)

        # 3. Project resume opens folder (never runs protected path)
        proj_dir = self.root / "work_dir"
        proj_dir.mkdir()
        self.mem.upsert_project("DesignApp", path=str(proj_dir), last_task="UI", next_step="Check layout")
        with (
            mock.patch("local_agent.mission_engine.MissionEngine", return_value=self.eng),
            mock.patch("local_agent.work_resume.is_protected_path", return_value=(False, "")),
            mock.patch("local_agent.permission_policy.is_protected_path", return_value=(False, "")),
            mock.patch.object(ex, "_open_folder", return_value=ExecutionResult(True, f"Opened {proj_dir}", verified=True)) as m_open,
        ):
            r_p = ex.run_one(Intent("resume_work", target="DesignApp", raw_text="resume DesignApp"), reply_lang="en")
        self.assertTrue(r_p.ok)
        self.assertEqual(r_p.action_taken, "resume_work_project")
        m_open.assert_called_once()
        self.assertIn("Check layout", r_p.message)

        # 4. Goal resume dispatches _run_goal with checkpoint_id
        self.ckpt.write_text(
            json.dumps({"gk-9": {"checkpoint_id": "gk-9", "goal": "Check portal", "status": "paused", "updated_ts": time.time()}}),
            encoding="utf-8",
        )
        with (
            mock.patch("local_agent.mission_engine.MissionEngine", return_value=self.eng),
            mock.patch.object(ex, "_run_goal", return_value=ExecutionResult(True, "Goal finished", verified=True)) as m_goal,
        ):
            r_g = ex.run_one(Intent("resume_work", target="portal", raw_text="finish portal"), reply_lang="en")
        self.assertTrue(r_g.ok)
        self.assertEqual(m_goal.call_args[0][0].args.get("checkpoint_id"), "gk-9")

        # 5. KillSwitch blocks resume immediately
        ks.trigger("Esc x2")
        r_ks = ex.run_one(Intent("resume_work", target="", raw_text="resume work"), reply_lang="en")
        self.assertFalse(r_ks.ok)
        self.assertEqual(r_ks.action_taken, "resume_work_cancelled")

    def test_04_cli_resume_work_list_json(self) -> None:
        safe_dir = self.root / "cli_proj"
        safe_dir.mkdir()
        self.mem.upsert_project("CliProj", path=str(safe_dir), last_task="Step 1", next_step="Step 2")
        with (
            mock.patch.object(cli, "MemoryStore", return_value=self.mem),
            mock.patch("local_agent.work_resume.is_protected_path", return_value=(False, "")),
            mock.patch("local_agent.task_state.TaskStateStore", return_value=self.store),
        ):
            rc = cli.main(["resume", "work", "--list", "--json"])
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
