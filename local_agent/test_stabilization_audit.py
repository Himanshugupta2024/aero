"""Regression tests for Aero full repository audit & stabilization fixes (Phases 2-9)."""

from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from local_agent import cdp_client, job_assistant, mcp_server, planner
from local_agent.app_index import AppIndex
from local_agent.artifact_store import ArtifactStore
from local_agent.executor import WindowsExecutor
from local_agent.memory import MemoryStore
from local_agent.mission_engine import MAX_STEP_RETRIES, MissionEngine
from local_agent.models import Intent
from local_agent.resources import ExecutionBudget
from local_agent.router import IntentRouter
from local_agent.skill_registry import SkillSpec, build_default_registry
from local_agent.task_state import TaskStateStore


class TestStabilizationAudit(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.db_path = self.root / "missions.sqlite"
        self.art_dir = self.root / "artifacts"
        self.store = TaskStateStore(self.db_path)
        self.arts = ArtifactStore(db_path=self.db_path, artifacts_dir=self.art_dir)
        self.reg = build_default_registry()
        self.engine = MissionEngine(store=self.store, registry=self.reg, artifact_store=self.arts)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_mcp_observe_and_screen_read_block_sensitive_windows(self) -> None:
        with (
            mock.patch("local_agent.mcp_server._foreground_info", return_value=(123, "Sign in - Bank Password Manager")),
            mock.patch("mss.mss", side_effect=AssertionError("mss must NOT be called on sensitive window")),
            mock.patch("mss.MSS", side_effect=AssertionError("mss.MSS must NOT be called on sensitive window"), create=True),
        ):
            obs = mcp_server.desktop_observe(max_edge=640)
        payload = json.loads(obs[0])
        self.assertFalse(payload["ok"])
        self.assertTrue(payload["blocked_sensitive"])
        self.assertEqual(len(obs), 1)

        with (
            mock.patch("local_agent.mcp_server._foreground_info", return_value=(123, "1Password Vault - OTP")),
            mock.patch("local_agent.mcp_server.get_foreground_title", return_value="1Password Vault - OTP"),
            mock.patch("local_agent.mcp_server.get_screen_context", side_effect=AssertionError("UIA must NOT run")),
            mock.patch("local_agent.mcp_server.read_screen_text", side_effect=AssertionError("OCR must NOT run")),
        ):
            sr = json.loads(mcp_server.desktop_screen_read("both"))
        self.assertFalse(sr["ok"])
        self.assertTrue(sr["blocked_sensitive"])
        self.assertEqual(sr["ocr_text"], "")

        # Window switch during OCR also blocks returning data.
        with (
            mock.patch("local_agent.mcp_server.get_foreground_title", return_value="Notepad"),
            mock.patch("local_agent.mcp_server.get_screen_context", return_value=("Notepad", ["File"])),
            mock.patch("local_agent.mcp_server.read_screen_text", return_value=("Login - Enter Password", "secret123")),
        ):
            sr2 = json.loads(mcp_server.desktop_screen_read("both"))
        self.assertFalse(sr2["ok"])
        self.assertTrue(sr2["blocked_sensitive"])
        self.assertNotIn("secret123", json.dumps(sr2))

        # Safe window returns explicit untrusted notice + fenced OCR.
        with (
            mock.patch("local_agent.mcp_server.get_foreground_title", return_value="Notes"),
            mock.patch("local_agent.mcp_server.get_screen_context", return_value=("Notes", ["Save"])),
            mock.patch("local_agent.mcp_server.read_screen_text", return_value=("Notes", "Hello world")),
        ):
            sr3 = json.loads(mcp_server.desktop_screen_read("both"))
        self.assertIn("untrusted_notice", sr3)
        self.assertIn("UNTRUSTED MCP_SCREEN_OCR", sr3["ocr_fenced"])

    def test_executor_goal_and_router_context_guard_sensitive_windows(self) -> None:
        fake_brain = mock.Mock()
        fake_brain.mode = "auto"
        fake_brain.load_config.return_value = {"mode": "auto"}
        mem = MemoryStore(path=self.root / "mem.sqlite")
        ex = WindowsExecutor(overlay=None, brain=fake_brain, memory=mem)
        with (
            mock.patch("local_agent.executor.get_screen_context", return_value=("Chase Bank - Sign in", ["Password"])),
            mock.patch("local_agent.executor.capture_screen_frame", side_effect=AssertionError("Must not capture sensitive screen")),
        ):
            res = ex.run_one(Intent("goal_task", target="click next", args={"max_turns": 2}))
        self.assertFalse(res.ok)
        self.assertEqual(res.action_taken, "goal_blocked_sensitive")
        fake_brain.ask_json.assert_not_called()

        r = IntentRouter(AppIndex(), memory=mem)
        with (
            mock.patch("local_agent.router.get_screen_context", return_value=("Bitwarden Password Vault", ["SecretKeyField"])),
            mock.patch("local_agent.router.read_screen_text", side_effect=AssertionError("Must not OCR sensitive window")),
        ):
            ctx = r._build_llm_context("what is on screen right now?")
        self.assertIn("sensitive window redacted", ctx)
        self.assertNotIn("SecretKeyField", ctx)

    def test_cdp_pick_target_never_falls_back_on_explicit_hint(self) -> None:
        targets = [
            {"url": "https://example.com/home", "title": "Home", "webSocketDebuggerUrl": "ws://127.0.0.1:9222/1"},
            {"url": "https://docs.python.org/3/", "title": "Python Docs", "webSocketDebuggerUrl": "ws://127.0.0.1:9222/2"},
        ]
        self.assertIsNone(cdp_client._pick_target(targets, "linkedin.com"))
        self.assertEqual(cdp_client._pick_target(targets, "docs.python")["title"], "Python Docs")
        self.assertEqual(cdp_client._pick_target(targets, "")["title"], "Home")

    def test_mission_validation_dag_params_retries_and_no_resume_after_validation_fail(self) -> None:
        # Duplicate step ID
        m_dup = self.engine.create_and_plan(
            "dup test",
            explicit_steps=[
                {"step_id": "s1", "skill": "desktop.system_status", "params": {}},
                {"step_id": "s1", "skill": "desktop.system_status", "params": {}},
            ],
        )
        self.assertEqual(m_dup["status"], "FAILED")
        self.assertEqual(m_dup["failure_kind"], "validation")
        self.assertIn("Duplicate", m_dup["error"])

        # Missing dependency + cycle detection (both planner & engine)
        with self.assertRaises(ValueError):
            planner._topo_order([planner.Subtask("a", "A", "x"), planner.Subtask("a", "A2", "x")])
        m_miss = self.engine.create_and_plan(
            "missing dep",
            explicit_steps=[{"step_id": "s1", "skill": "desktop.system_status", "params": {}, "depends_on": ["ghost"]}],
        )
        self.assertEqual(m_miss["status"], "FAILED")
        self.assertEqual(m_miss["failure_kind"], "validation")

        m_cyc = self.engine.create_and_plan(
            "cycle",
            explicit_steps=[
                {"step_id": "a", "skill": "desktop.system_status", "params": {}, "depends_on": ["b"]},
                {"step_id": "b", "skill": "desktop.system_status", "params": {}, "depends_on": ["a"]},
            ],
        )
        self.assertEqual(m_cyc["status"], "FAILED")
        self.assertEqual(m_cyc["failure_kind"], "validation")

        # Validation-failed mission can NEVER transition to EXECUTING (directly or via run_mission)
        resumed = self.engine.run_mission(m_cyc["task_id"])
        self.assertFalse(resumed["ok"])
        self.assertEqual(resumed["status"], "FAILED")
        with self.assertRaises(ValueError):
            self.store.transition(m_cyc["task_id"], "EXECUTING")

        # Skill input required-param / type validation
        m_bad_param = self.engine.create_and_plan(
            "bad param",
            explicit_steps=[{"step_id": "j1", "skill": "jobs.search", "params": {"location": "Mohali"}}],
        )
        self.assertEqual(m_bad_param["status"], "FAILED")
        self.assertIn("role", m_bad_param["error"])

        # Unbounded retry clamped
        m_clamped = self.engine.create_and_plan(
            "retry clamp",
            explicit_steps=[{"step_id": "s1", "skill": "desktop.system_status", "params": {}, "max_retries": 999}],
        )
        self.assertEqual(m_clamped["steps"][0]["max_retries"], MAX_STEP_RETRIES)

    def test_mission_pause_timeout_inflight_and_unrecognized_goal_planning(self) -> None:
        # Unrecognized general goal MUST NOT fall back silently to desktop.system_status.
        m_unk = self.engine.create_and_plan("orchestrate my quarterly tax reconciliation workflow", use_llm=False)
        self.assertEqual(m_unk["status"], "FAILED")
        self.assertEqual(m_unk["failure_kind"], "validation")
        self.assertEqual(m_unk["selected_skills"], [])

        # LLM planner gets full skill catalog (>24 skills) and tracks ExecutionBudget.llm_calls_used.
        seen_prompts: list[str] = []
        fake_brain = mock.Mock()

        def _fake_ask(prompt: str, **_kwargs):
            seen_prompts.append(prompt)
            return ({"steps": [{"step_id": "r1", "title": "Check", "skill": "desktop.system_status", "params": {}}]}, "fake")

        fake_brain.ask_json.side_effect = _fake_ask
        eng_ai = MissionEngine(store=self.store, registry=self.reg, artifact_store=self.arts, brain=fake_brain)
        b_shared = ExecutionBudget(max_steps=10, max_seconds=60.0, max_llm_calls=5)
        m_ai = eng_ai.create_and_plan("orchestrate my quarterly tax reconciliation workflow", use_llm=True, budget=b_shared)
        self.assertEqual(m_ai["status"], "VALIDATION")
        self.assertEqual(b_shared.llm_calls_used, 1)
        self.assertIn("office.pptx_from_data", seen_prompts[0])
        self.assertIn("artifacts.resolve", seen_prompts[0])

        # Active pause_event stops safely before step 2, then resumes to completion.
        pause_ev = threading.Event()
        calls: list[str] = []

        def _step_one(_p, _c):
            calls.append("s1")
            pause_ev.set()
            return {"ok": True, "summary": "done s1"}

        def _step_two(_p, _c):
            calls.append("s2")
            return {"ok": True, "summary": "done s2"}

        self.reg.register(SkillSpec("test.s1", "desktop", "S1", {}, {"summary": "str"}, "readonly", False, "light", 5.0, True, "result_ok", _step_one))
        self.reg.register(SkillSpec("test.s2", "desktop", "S2", {}, {"summary": "str"}, "readonly", False, "light", 5.0, True, "result_ok", _step_two))
        m_p = self.engine.create_and_plan(
            "pause mid-run",
            explicit_steps=[
                {"step_id": "s1", "skill": "test.s1", "params": {}},
                {"step_id": "s2", "skill": "test.s2", "params": {}, "depends_on": ["s1"]},
            ],
        )
        paused = self.engine.run_mission(m_p["task_id"], pause_event=pause_ev)
        self.assertEqual(paused["status"], "PAUSED")
        self.assertEqual(calls, ["s1"])
        resumed = self.engine.run_mission(m_p["task_id"])
        self.assertEqual(resumed["status"], "COMPLETED")
        self.assertEqual(calls, ["s1", "s2"])

        # Step timeout enforced cleanly.
        self.reg.register(
            SkillSpec(
                "test.slow",
                "desktop",
                "Slow",
                {},
                {"summary": "str"},
                "readonly",
                False,
                "light",
                5.0,
                True,
                "result_ok",
                lambda _p, _c: (time.sleep(2.5), {"ok": True, "summary": "late"})[1],
            )
        )
        m_to = self.engine.create_and_plan(
            "timeout test",
            explicit_steps=[{"step_id": "sl", "skill": "test.slow", "params": {}, "timeout_s": 1.0, "max_retries": 0}],
        )
        out_to = self.engine.run_mission(m_to["task_id"], max_seconds=1.5)
        self.assertEqual(out_to["status"], "FAILED")
        self.assertIn("timed out", str(out_to["steps"][0]["output"].get("error") or "").lower())

        # In-flight idempotency marker prevents silent duplicate execution after simulated crash.
        dup_called = {"n": 0}
        self.reg.register(
            SkillSpec(
                "test.mut",
                "files",
                "Mutate",
                {},
                {"summary": "str"},
                "reversible_local",
                False,
                "light",
                5.0,
                False,
                "result_ok",
                lambda _p, _c: (dup_called.__setitem__("n", dup_called["n"] + 1), {"ok": True, "summary": "mutated"})[1],
            )
        )
        m_inf = self.engine.create_and_plan(
            "crash test",
            explicit_steps=[{"step_id": "x1", "skill": "test.mut", "params": {}, "idempotency_key": "crash-key-99"}],
        )
        self.store.mark_inflight_key("crash-key-99", m_inf["task_id"], "x1")
        out_inf = self.engine.run_mission(m_inf["task_id"])
        self.assertEqual(out_inf["status"], "WAITING_APPROVAL")
        self.assertEqual(dup_called["n"], 0)

    def test_large_nested_unicode_json_offload_and_exact_hydration(self) -> None:
        fake_secret = "gsk_LargePayloadSecretKey1234567890"
        big_payload = {
            "ok": True,
            "summary": "Hinglish research report तैयार hai — Mohali & Pune डेटा",
            "sections": [
                {
                    "idx": i,
                    "heading": f"Section {i}: बाजार विश्लेषण",
                    "body": f"Detail line {i}: " + ("अच्छे परिणाम और metrics " * 8),
                    "secret_note": f"leaked={fake_secret}",
                }
                for i in range(60)
            ],
            "nested": {"flags": [True, False, None], "numbers": [1, 2.5, 42]},
        }
        tid = self.store.create_mission("large output mission")
        self.store.transition(tid, "UNDERSTANDING")
        self.store.transition(tid, "PLANNING")
        self.store.transition(tid, "VALIDATION")
        self.store.save_steps(
            tid,
            [{
                "step_id": "research",
                "title": "Large research",
                "skill": "research.headlines",
                "params": {"query": "solar"},
                "depends_on": [],
                "permission_tier": "readonly",
                "idempotency_key": "large-key-1",
                "verifier": "result_ok",
                "expect": {},
                "max_retries": 0,
                "timeout_s": 10.0,
                "status": "pending",
                "attempts": 0,
            }],
        )
        self.store.complete_step_atomic(
            tid,
            "research",
            attempts=1,
            output=big_payload,
            verification={"ok": True, "reason": "ok", "evidence": {}},
            idempotency_key="large-key-1",
            record_idempotency=True,
            artifact_store=self.arts,
        )
        self.store.update_mission(tid, results={"research": big_payload}, artifact_store=self.arts)

        # Verify raw SQLite column is strictly valid JSON (pointer envelope, NOT truncated string!).
        raw_loaded = TaskStateStore(self.db_path).load_mission(tid, hydrate_artifacts=False)
        self.assertTrue(raw_loaded["steps"][0]["output"].get("__aero_artifact__"))

        # Verify fresh store + ArtifactStore hydrates exact full nested Unicode output with secret scrubbed.
        fresh_store = TaskStateStore(self.db_path)
        fresh_arts = ArtifactStore(db_path=self.db_path, artifacts_dir=self.art_dir)
        hydrated = fresh_store.load_mission(tid, artifact_store=fresh_arts)
        out = hydrated["steps"][0]["output"]
        self.assertEqual(len(out["sections"]), 60)
        self.assertEqual(out["sections"][59]["heading"], "Section 59: बाजार विश्लेषण")
        self.assertEqual(out["nested"]["flags"], [True, False, None])
        self.assertNotIn(fake_secret, json.dumps(out))
        self.assertEqual(hydrated["results"]["research"]["nested"]["numbers"], [1, 2.5, 42])

    def test_job_default_location_uses_candidate_profile_transparently(self) -> None:
        loc, src = job_assistant.resolve_default_job_location({"city": "Mohali, Punjab"})
        self.assertEqual((loc, src), ("Mohali", "candidate_profile"))
        loc_fb, src_fb = job_assistant.resolve_default_job_location({})
        self.assertEqual((loc_fb, src_fb), ("India", "fallback_default"))

        with mock.patch("local_agent.job_assistant.load_candidate_profile", return_value={"city": "Mohali, Punjab"}):
            res = job_assistant.search_jobs("AutoCAD", open_browser=False, save_report=False, save_session=False, dry_run=True)
        self.assertTrue(res["ok"])
        self.assertEqual(res["location"], "Mohali")
        self.assertEqual(res["location_source"], "candidate_profile")
        self.assertIn("candidate_profile", res["message"])

    def test_research_text_to_excel_rows_never_invents_numbers(self) -> None:
        from local_agent.office_ops import extract_table_rows_from_text

        h_tbl, r_tbl, num_tbl = extract_table_rows_from_text(
            "| Year | GW Added |\n| --- | --- |\n| 2024 | 18 |\n| 2025 | 25.5 |"
        )
        self.assertTrue(num_tbl)
        self.assertEqual(h_tbl, ["Year", "GW Added"])
        self.assertEqual(r_tbl, [["2024", 18], ["2025", 25.5]])

        h_kv, r_kv, num_kv = extract_table_rows_from_text("- Adoption rate: 42%\n- Capacity added: 25 GW")
        self.assertTrue(num_kv)
        self.assertEqual(h_kv, ["Metric", "Value", "Unit / Notes"])
        self.assertEqual(r_kv[0][1], 42)
        self.assertEqual(r_kv[1][1], 25)

        h_q, r_q, num_q = extract_table_rows_from_text("Demand is shifting toward rooftop solar.\nBattery storage costs fell.")
        self.assertFalse(num_q)
        self.assertEqual(len(r_q), 2)
        self.assertIn("Qualitative", r_q[0][2])
        self.assertFalse(any(isinstance(c, (int, float)) for row in r_q for c in row))

    def test_create_mss_avoids_eager_mss_fallback(self) -> None:
        import sys
        from local_agent import screen_find

        class _FakeMSS:
            pass

        class _ModernMssMod:
            MSS = _FakeMSS

            @property
            def mss(self):
                raise AssertionError("mss.mss must NOT be accessed when MSS exists")

        with mock.patch.dict(sys.modules, {"mss": _ModernMssMod()}):
            inst = screen_find.create_mss()
        self.assertIsInstance(inst, _FakeMSS)

        class _LegacyMssMod:
            def mss(self):
                return "legacy-sct"

        with mock.patch.dict(sys.modules, {"mss": _LegacyMssMod()}):
            self.assertEqual(screen_find.create_mss(), "legacy-sct")

        class _NoneMssMod:
            MSS = None

            def mss(self):
                return "none-fallback-sct"

        with mock.patch.dict(sys.modules, {"mss": _NoneMssMod()}):
            self.assertEqual(screen_find.create_mss(), "none-fallback-sct")

    def test_uia_password_rects_shape_and_no_value_leak(self) -> None:
        from local_agent import screen_find

        # Static safety check: PS branch only reads IsPassword, IsOffscreen, and BoundingRectangle.
        preamble = screen_find._PS_WARM_PREAMBLE
        start = preamble.index('$req.op -eq "uia_password_rects"')
        end = preamble.index('$req.op -eq "ocr"', start)
        ps_branch = preamble[start:end]
        for forbidden in (".Name", ".Value", "ValuePattern", "TextPattern", ".Length", "HelpText"):
            self.assertNotIn(forbidden, ps_branch)

        mock_lines = [
            "10|20|200|30",
            "10|20|200|30",
            "50|60|180|28|secret123",
            "ERR|boom",
            "0|0|1|1",
            "bad|row|x|y",
            "100|120|240|32",
        ]
        with (
            mock.patch.object(screen_find.os, "name", "nt"),
            mock.patch.object(screen_find._PS_BRIDGE, "request", return_value=mock_lines) as req_m,
        ):
            rects = screen_find.uia_password_rects(hwnd=42, timeout_s=1.2, max_rects=10)
        req_m.assert_called_once_with(
            {"op": "uia_password_rects", "hwnd": 42, "fg": 0, "max_rects": 10},
            timeout_s=1.2,
        )
        self.assertEqual(
            rects,
            [{"x": 10, "y": 20, "w": 200, "h": 30}, {"x": 100, "y": 120, "w": 240, "h": 32}],
        )
        for r in rects:
            self.assertEqual(set(r.keys()), {"x", "y", "w", "h"})
            self.assertTrue(all(type(v) is int for v in r.values()))
        self.assertNotIn("secret123", json.dumps(rects))

        with (
            mock.patch.object(screen_find.os, "name", "nt"),
            mock.patch.object(screen_find._PS_BRIDGE, "request", return_value=mock_lines),
        ):
            self.assertEqual(len(screen_find.uia_password_rects(hwnd=42, max_rects=1)), 1)

        with (
            mock.patch.object(screen_find.os, "name", "posix"),
            mock.patch.object(screen_find._PS_BRIDGE, "request", side_effect=AssertionError("must not invoke PS on non-Windows")),
        ):
            self.assertEqual(screen_find.uia_password_rects(hwnd=42), [])

        with (
            mock.patch.object(screen_find.os, "name", "nt"),
            mock.patch.object(screen_find._PS_BRIDGE, "request", side_effect=TimeoutError("timeout")),
        ):
            self.assertEqual(screen_find.uia_password_rects(hwnd=42), [])

        with (
            mock.patch.object(screen_find.os, "name", "nt"),
            mock.patch.object(screen_find.ctypes, "windll") as mock_windll,
            mock.patch.object(screen_find._PS_BRIDGE, "request", side_effect=AssertionError("must not invoke PS when fg=0")),
        ):
            mock_windll.user32.GetForegroundWindow.return_value = 0
            self.assertEqual(screen_find.uia_password_rects(hwnd=0), [])

    def test_frame_mad_blocks_sensitive_window(self) -> None:
        from local_agent import screen_find

        with (
            mock.patch.object(screen_find, "_is_capture_blocked", return_value=True),
            mock.patch.object(screen_find, "create_mss", side_effect=AssertionError("frame_mad must NOT capture sensitive window")),
        ):
            self.assertIsNone(screen_find.frame_mad((0, 0, 100, 100)))

    def test_write_ide_chat_input_passes_process_name_to_sensitive_check(self) -> None:
        from local_agent import screen_find

        with (
            mock.patch.object(screen_find.os, "name", "nt"),
            mock.patch.object(screen_find.ctypes, "windll") as mock_windll,
            mock.patch.object(screen_find, "_hwnd_title_and_proc", return_value=("Workspace", "antigravity.exe")),
            mock.patch("local_agent.ide_inspector._ANTIGRAVITY_PROCS", frozenset({"antigravity.exe"})),
            mock.patch("local_agent.visual_target.is_sensitive_window", return_value=True) as sens_m,
        ):
            mock_windll.user32.IsIconic.return_value = 0
            res = screen_find.write_ide_chat_input(99, "hello")
        sens_m.assert_called_once_with("Workspace", process_name="antigravity.exe")
        self.assertFalse(res["ok"])
        self.assertEqual(res["error"], "sensitive_blocked")


if __name__ == "__main__":
    unittest.main()
