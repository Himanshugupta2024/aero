"""Phase 1 safe autonomy regression tests:
- run_tracked killswitch & timeout process-tree termination (parent + grandchild)
- MissionEngine cancel token + abandoned step status + retained in_flight marker (no rerun on resume)
- ExecutionBudget profiles (quick/normal/long) & CLI --budget parsing
- Per-utterance LLM-call cap & deterministic 'open <app>' fast path ('Open Antigravity, Open Karo' <= 1 LLM call)
- _PsBridge kill_tree / killswitch abort behavior
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import psutil

from aero_core.safety.killswitch import KillSwitch
from aero_core.safety.procs import kill_tree, run_tracked

from local_agent import cli, resources
from local_agent.app_index import AppIndex
from local_agent.artifact_store import ArtifactStore
from local_agent.brain import AeroBrain
from local_agent.executor import WindowsExecutor, fast_open_app_intent
from local_agent.memory import MemoryStore
from local_agent.mission_engine import MissionEngine, format_mission_report
from local_agent.models import AppEntry, ExecutionResult, Intent
from local_agent.screen_find import _PsBridge
from local_agent.skill_registry import SkillRegistry, SkillSpec
from local_agent.task_state import TaskStateStore


def _make_fake_app_index() -> AppIndex:
    idx = AppIndex.__new__(AppIndex)
    idx.entries = {
        "antigravity": AppEntry(name="Antigravity", launch_target="C:\\Fake\\Antigravity.exe", source="start_menu"),
        "google chrome": AppEntry(name="Google Chrome", launch_target="C:\\Fake\\chrome.exe", source="start_menu"),
    }
    return idx


class Phase1SafetyTests(unittest.TestCase):
    def test_run_tracked_rejects_string_cmd(self) -> None:
        with self.assertRaises(ValueError):
            run_tracked("echo hi", timeout=2.0)  # type: ignore[arg-type]

    def test_run_tracked_killswitch_kills_sleeping_child_fast(self) -> None:
        ks = KillSwitch()
        t_fire = threading.Timer(0.35, lambda: ks.trigger("Esc x2"))
        t_fire.start()
        t0 = time.monotonic()
        try:
            rc, _out, err = run_tracked(
                [sys.executable, "-c", "import time; time.sleep(30)"],
                timeout=15.0,
                killswitch=ks,
                poll_s=0.1,
            )
        finally:
            t_fire.cancel()
        elapsed = time.monotonic() - t0
        self.assertEqual(rc, -15)
        self.assertIn("killed (esc)", err.lower())
        self.assertLess(elapsed, 2.0)

    def test_run_tracked_timeout_kills_parent_and_grandchild_tree(self) -> None:
        script = (
            "import subprocess, sys, time; "
            "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
            "print(c.pid, flush=True); "
            "time.sleep(30)"
        )
        t0 = time.monotonic()
        rc, out, err = run_tracked(
            [sys.executable, "-c", script],
            timeout=0.9,
            poll_s=0.1,
        )
        elapsed = time.monotonic() - t0
        self.assertEqual(rc, -9)
        self.assertIn("killed (timeout)", err.lower())
        self.assertLess(elapsed, 3.0)
        lines = [ln.strip() for ln in (out or "").splitlines() if ln.strip().isdigit()]
        self.assertTrue(lines, f"Expected grandchild PID in stdout, got: {out!r}")
        grandchild_pid = int(lines[0])
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline and psutil.pid_exists(grandchild_pid):
            time.sleep(0.05)
        still_alive = False
        if psutil.pid_exists(grandchild_pid):
            try:
                p = psutil.Process(grandchild_pid)
                still_alive = p.status() != psutil.STATUS_ZOMBIE
            except psutil.NoSuchProcess:
                still_alive = False
            if still_alive:
                kill_tree(grandchild_pid)
        self.assertFalse(still_alive, f"Grandchild PID {grandchild_pid} survived timeout kill_tree")

    def test_mission_timeout_marks_abandoned_keeps_inflight_and_skips_rerun(self) -> None:
        calls = [0]
        cancel_ev_ref: list[threading.Event] = []
        reg = SkillRegistry()

        def _slow(_params: dict, ctx: dict) -> dict:
            calls[0] += 1
            ev = ctx.get("cancel")
            if isinstance(ev, threading.Event):
                cancel_ev_ref.append(ev)
                ev.wait(timeout=2.0)
            return {"ok": True, "evidence": "late-finish"}

        reg.register(
            SkillSpec(
                name="desktop.slow_task",
                group="desktop",
                description="Test slow task",
                input_schema={},
                output_schema={"ok": "bool"},
                permission_tier="reversible_local",
                requires_online=False,
                resource_class="light",
                timeout_s=0.2,
                idempotent=False,
                verifier="result_ok",
                handler=_slow,
            )
        )
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            store = TaskStateStore(path=td_p / "missions.sqlite")
            arts = ArtifactStore(db_path=td_p / "missions.sqlite", artifacts_dir=td_p / "arts")
            eng = MissionEngine(store=store, registry=reg, artifact_store=arts)
            created = eng.create_and_plan(
                "slow timeout test",
                explicit_steps=[
                    {"step_id": "s1", "title": "Slow step", "skill": "desktop.slow_task", "params": {}, "timeout_s": 0.2, "max_retries": 2}
                ],
            )
            tid = str(created["task_id"])
            res1 = eng.run_mission(tid, budget_profile="quick")
            step1 = res1["steps"][0]
            self.assertEqual(step1["status"], "abandoned")
            self.assertFalse(res1["ok"])
            self.assertEqual(calls[0], 1)
            self.assertEqual(len(cancel_ev_ref), 1)
            self.assertTrue(cancel_ev_ref[0].is_set())

            # in_flight idempotency marker must still be retained.
            idem = store.has_executed_key(step1["idempotency_key"], artifact_store=arts)
            self.assertIsNotNone(idem)
            self.assertEqual(idem.get("state"), "in_flight")

            # Report must surface 'abandoned' explicitly.
            rep = format_mission_report(res1)
            self.assertIn("abandoned", rep.lower())

            # Resume must NOT silently re-execute the abandoned step.
            res2 = eng.run_mission(tid, budget_profile="quick")
            self.assertEqual(res2["steps"][0]["status"], "abandoned")
            self.assertEqual(calls[0], 1)
            self.assertFalse(res2["ok"])

    def test_budget_profiles_and_cli_flag(self) -> None:
        q = resources.ExecutionBudget.from_profile("quick")
        n = resources.ExecutionBudget.from_profile("normal")
        lg = resources.ExecutionBudget.from_profile("long")
        self.assertEqual(q.max_seconds, 60.0)
        self.assertEqual(n.max_seconds, 600.0)
        self.assertEqual(lg.max_seconds, 3600.0)
        self.assertLess(q.max_llm_calls, n.max_llm_calls)
        self.assertLess(n.max_llm_calls, lg.max_llm_calls)
        with self.assertRaises(ValueError):
            resources.ExecutionBudget.from_profile("ultra")

        buf = io.StringIO()
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.object(cli, "MemoryStore", return_value=MemoryStore(path=Path(td) / "mem.sqlite")),
            mock.patch("local_agent.mission_engine.MissionEngine") as mk_eng,
            redirect_stdout(buf),
        ):
            eng_inst = mk_eng.return_value
            eng_inst.create_and_plan.return_value = {"task_id": "m_test", "status": "VALIDATION"}
            eng_inst.run_mission.return_value = {
                "task_id": "m_test",
                "status": "COMPLETED",
                "goal": "check time",
                "steps": [],
                "result_summary": "ok",
            }
            rc = cli.main(["task", "check time", "--budget", "quick", "--dry-run", "--json"])
        self.assertEqual(rc, 0)
        eng_inst.run_mission.assert_called_once()
        self.assertEqual(eng_inst.run_mission.call_args.kwargs.get("budget_profile"), "quick")
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["ok"])

    def test_open_antigravity_open_karo_fast_path_zero_extra_llm_calls(self) -> None:
        idx = _make_fake_app_index()
        it = fast_open_app_intent("Open Antigravity, Open Karo", idx)
        self.assertIsNotNone(it)
        assert it is not None
        self.assertEqual(it.kind, "open_app")
        self.assertEqual(it.target, "Antigravity")

        # Compound action commands must NOT take the simple open_app fast path.
        self.assertIsNone(fast_open_app_intent("Open Chrome and search for Python jobs", idx))
        self.assertIsNone(fast_open_app_intent("Open WhatsApp and send message hello", idx))

        with tempfile.TemporaryDirectory() as td:
            mem = MemoryStore(path=Path(td) / "mem.sqlite")
            brain = AeroBrain()
            ex = WindowsExecutor(overlay=None, killswitch=KillSwitch(), memory=mem, brain=brain)
            ex._app_index = idx
            llm_calls = [0]

            def _boom(*_a, **_kw):
                llm_calls[0] += 1
                return {"action": "scroll", "direction": "down"}, "mock"

            with (
                mock.patch.object(brain, "ask_json", side_effect=_boom),
                mock.patch.object(ex, "_open_app", return_value=ExecutionResult(True, "Opened Antigravity", verified=True, action_taken="open_app")) as mk_open,
            ):
                # 1) Trailing filler goal_task after open_app is skipped with 0 LLM calls.
                res_all = ex.run_all(
                    [
                        Intent("open_app", target="Antigravity", raw_text="Open Antigravity"),
                        Intent("goal_task", target="Open Karo", raw_text="Open Antigravity, Open Karo"),
                    ]
                )
                self.assertEqual(len(res_all), 2)
                self.assertTrue(all(r.ok for r in res_all))
                self.assertEqual(llm_calls[0], 0)

                # 2) Direct goal_task("Open Karo", raw_text="Open Antigravity, Open Karo") resolves deterministically.
                res_goal = ex._run_goal(Intent("goal_task", target="Open Karo", raw_text="Open Antigravity, Open Karo"))
                self.assertTrue(res_goal.ok)
                self.assertEqual(llm_calls[0], 0)
                self.assertGreaterEqual(mk_open.call_count, 2)

    def test_per_utterance_llm_call_cap_across_goal_steps(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mem = MemoryStore(path=Path(td) / "mem.sqlite")
            brain = AeroBrain()
            ex = WindowsExecutor(overlay=None, killswitch=KillSwitch(), memory=mem, brain=brain)
            calls = [0]

            def _fake_ask(*_a, **_kw):
                calls[0] += 1
                # Return distinct actions so RepeatGuard doesn't exit before the utterance LLM cap.
                return {"action": "scroll", "direction": "down" if calls[0] % 2 else "up"}, "mock"

            def _fake_ocr(*_a, **_kw):
                return ("Notepad", f"content-page-{calls[0]}")

            with (
                mock.patch.object(brain, "ask_json", side_effect=_fake_ask),
                mock.patch("local_agent.executor.get_screen_context", return_value=("Notepad", ["OK"])),
                mock.patch("local_agent.executor.get_foreground_rect", return_value=None),
                mock.patch("local_agent.executor.capture_screen_frame", return_value=None),
                mock.patch("local_agent.executor.read_screen_text", side_effect=_fake_ocr),
                mock.patch("local_agent.executor.frame_mad", return_value=None),
                mock.patch.object(ex, "_goal_cdp_snapshot", return_value=None),
                mock.patch.object(ex, "_goal_exec_step", return_value=("continue", ExecutionResult(True, "scrolled"))),
            ):
                res = ex.run_all(
                    [
                        Intent("goal_task", target="scroll page one", args={"max_turns": 12}),
                        Intent("goal_task", target="scroll page two", args={"max_turns": 12}),
                    ]
                )
            self.assertEqual(calls[0], resources.DEFAULT_UTTERANCE_MAX_LLM_CALLS)
            self.assertFalse(res[-1].ok)
            self.assertEqual(res[-1].action_taken, "goal_budget_exceeded")

    def test_ps_bridge_respects_killswitch_and_uses_kill_tree(self) -> None:
        br = _PsBridge()
        ks = KillSwitch()
        ks.trigger("Esc x2")
        with mock.patch.object(br, "_start_locked") as mk_start:
            self.assertEqual(br.request({"op": "noop"}, killswitch=ks), [])
            mk_start.assert_not_called()

        fake_proc = mock.MagicMock()
        fake_proc.pid = 424242
        br._proc = fake_proc
        with mock.patch("aero_core.safety.procs.kill_tree") as mk_kt:
            br.close_locked()
            mk_kt.assert_called_once_with(424242, grace_s=0.2)


if __name__ == "__main__":
    unittest.main()
