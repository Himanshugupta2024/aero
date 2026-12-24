"""Phase 2 failing-first tests: per-step checkpoint, Paused message, resume without repeating actions."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_agent.executor_goal import run_goal
from local_agent.memory import MemoryStore
from local_agent.models import ExecutionResult, Intent
from local_agent.router import IntentRouter


class _FakeKillSwitch:
    stopped = False


class _StubAppIndex:
    def resolve_app(self, name: str) -> None:
        return None

    def resolve_url(self, name: str) -> str:
        return "https://www.linkedin.com/" if "linkedin" in (name or "").lower() else ""

    def resolve_browser_exe(self, name: str) -> str:
        return ""

    def resolve_folder(self, name: str, **_kw: object) -> str:
        return ""

    def resolve_media(self, name: str, **_kw: object) -> str:
        return ""

    def canonical_browser(self, name: str) -> str:
        return ""

    def resolve_browser_profile(self, *args: object, **_kw: object) -> str:
        return ""

    def resolve_chrome_profile(self, *args: object, **_kw: object) -> str:
        return ""

    def resolve_process_names(self, name: str) -> list[str]:
        return []

    def resolve_vlc_exe(self) -> str:
        return ""

    def explorer_dir_from_title(self, title: str) -> str:
        return ""


class _FakeBrain:
    def __init__(self, responses: list[tuple[dict | None, str]]) -> None:
        self._responses = list(responses)
        self.calls = 0
        self.last_all_failed = False

    def ask_json(self, _prompt: str, **_kw: object) -> tuple[dict | None, str]:
        self.calls += 1
        if self._responses:
            return self._responses.pop(0)
        return None, "empty"


class _StepCheckExecutor:
    def __init__(self, tmp_dir: str, brain: _FakeBrain, ckpt_path: Path) -> None:
        self.memory = MemoryStore(Path(tmp_dir) / "memory.sqlite")
        self.brain = brain
        self.killswitch = _FakeKillSwitch()
        self._app_index = _StubAppIndex()
        self._utterance_budget = None
        self.executed: list[str] = []
        self.ckpt_exists_at_step: list[bool] = []
        self._ckpt_path = ckpt_path

    def _status(self, *_a: object, **_kw: object) -> None:
        pass

    def _overlay_state(self, *_a: object, **_kw: object) -> None:
        pass

    def _pulse_here(self, *_a: object, **_kw: object) -> None:
        pass

    def _goal_cdp_snapshot(self, _fg: str) -> None:
        return None

    def _goal_resolve_app(self, _name: str, profile_hint: str = "") -> None:
        return None

    def _goal_exec_step(self, step: dict, _parent: Intent, **_kw: object) -> tuple[str, ExecutionResult]:
        act = str(step.get("action") or "")
        tgt = str(step.get("target") or step.get("direction") or "")
        self.executed.append(f"{act}:{tgt}")
        # After step 1 finishes, step 2 inspects whether step 1 was ALREADY persisted to disk.
        self.ckpt_exists_at_step.append(self._ckpt_path.is_file())
        if act == "done":
            return "done", ExecutionResult(True, str(step.get("text") or "done"), verified=True, action_taken="goal_done")
        return "step", ExecutionResult(True, f"ran {act} {tgt}", verified=True, action_taken=act)


class TestPhase2MissionBudget(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = self._tmp.name
        self.ckpt_path = Path(self.tmp_dir) / "goal_checkpoints.json"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _patches(self, obs_seq: list[tuple[str, list[str]]]):
        it = iter(obs_seq)
        return (
            mock.patch("local_agent.executor.get_screen_context", side_effect=lambda **_kw: next(it, obs_seq[-1])),
            mock.patch("local_agent.executor.capture_screen_frame", return_value=None),
            mock.patch("local_agent.executor.read_screen_text", return_value=("Chrome", "Page")),
            mock.patch("local_agent.executor.frame_mad", return_value=object()),
            mock.patch("local_agent.executor.mean_abs_diff", return_value=12.0),
            mock.patch("local_agent.executor._foreground_info", return_value=(1, "Chrome")),
            mock.patch("local_agent.executor.capture_screen_png", return_value=None),
            mock.patch("local_agent.executor.get_foreground_rect", return_value=(0, 0, 100, 100)),
            mock.patch("time.sleep", return_value=None),
        )

    def test_01_checkpoints_after_every_completed_step(self) -> None:
        brain = _FakeBrain([
            ({"action": "open_url", "target": "https://example.com/a"}, "groq"),
            ({"action": "scroll", "direction": "down"}, "groq"),
        ])
        ex = _StepCheckExecutor(self.tmp_dir, brain, self.ckpt_path)
        ps = self._patches([("Chrome - A", ["1"]), ("Chrome - B", ["2"])])
        for p in ps:
            p.start()
        try:
            res = run_goal(
                ex,
                Intent(
                    "goal_task",
                    target="Browse example layout",
                    args={"max_turns": 4, "max_llm_calls": 2, "checkpoint_path": str(self.ckpt_path), "allow_job_shortcut": False},
                ),
            )
        finally:
            for p in ps:
                p.stop()
        # Before step 1 ran, no checkpoint existed; BEFORE step 2 ran, step 1's checkpoint MUST already be on disk!
        self.assertEqual(ex.ckpt_exists_at_step, [False, True])
        self.assertFalse(res.ok)
        self.assertEqual(res.action_taken, "goal_budget_exceeded")

    def test_02_call_limit_shows_paused_status(self) -> None:
        brain = _FakeBrain([({"action": "open_url", "target": "https://example.com/p1"}, "groq")])
        ex = _StepCheckExecutor(self.tmp_dir, brain, self.ckpt_path)
        ps = self._patches([("Chrome - P1", ["A"])])
        for p in ps:
            p.start()
        try:
            res = run_goal(
                ex,
                Intent(
                    "goal_task",
                    target="Check multi-page report",
                    args={"max_turns": 4, "max_llm_calls": 1, "checkpoint_path": str(self.ckpt_path), "allow_job_shortcut": False},
                ),
            )
        finally:
            for p in ps:
                p.stop()
        self.assertFalse(res.ok)
        self.assertIn("Paused", res.message)
        self.assertEqual(res.data.get("status"), "Paused")

    def test_03_resume_skips_already_completed_action_without_repeating(self) -> None:
        goal_txt = "Open target report and scroll once"
        b1 = _FakeBrain([({"action": "open_url", "target": "https://example.com/report"}, "groq")])
        ex1 = _StepCheckExecutor(self.tmp_dir, b1, self.ckpt_path)
        ps1 = self._patches([("Chrome - Start", ["Open"])])
        for p in ps1:
            p.start()
        try:
            r1 = run_goal(
                ex1,
                Intent("goal_task", target=goal_txt, args={"max_turns": 4, "max_llm_calls": 1, "checkpoint_path": str(self.ckpt_path), "allow_job_shortcut": False}),
            )
        finally:
            for p in ps1:
                p.stop()
        ckpt_id = r1.data["checkpoint_id"]
        self.assertEqual(ex1.executed, ["open_url:https://example.com/report"])

        # On resume, even if LLM mistakenly suggests repeating the already-completed open_url,
        # Aero MUST skip executing it again and continue to the next step (scroll)!
        b2 = _FakeBrain([
            ({"action": "open_url", "target": "https://example.com/report"}, "groq"),
            ({"action": "scroll", "direction": "down"}, "groq"),
        ])
        ex2 = _StepCheckExecutor(self.tmp_dir, b2, self.ckpt_path)
        ps2 = self._patches([("Chrome - Report", ["Body"]), ("Chrome - Report2", ["Footer"])])
        for p in ps2:
            p.start()
        try:
            r2 = run_goal(
                ex2,
                Intent(
                    "goal_task",
                    target=goal_txt,
                    args={"resume": True, "checkpoint_id": ckpt_id, "max_turns": 4, "max_llm_calls": 2, "checkpoint_path": str(self.ckpt_path), "allow_job_shortcut": False},
                ),
            )
        finally:
            for p in ps2:
                p.stop()
        self.assertNotIn("open_url:https://example.com/report", ex2.executed)
        self.assertIn("scroll:down", ex2.executed)
        self.assertGreaterEqual(r2.data.get("skipped_completed_count", 0), 1)

    def test_04_previous_search_continue_without_context_asks_role_0_llm(self) -> None:
        mem = MemoryStore(Path(self.tmp_dir) / "mem.sqlite")
        with (
            mock.patch("local_agent.job_assistant.load_active_job_context", return_value={}),
            mock.patch("local_agent.job_assistant.load_stale_job_context", return_value={}),
        ):
            r = IntentRouter(memory=mem, app_index=_StubAppIndex())
            its = r.route("previous search continue karo")
        self.assertEqual(len(its), 1)
        self.assertEqual(its[0].kind, "ask_user")
        self.assertEqual(its[0].args.get("slot"), "job_role")


if __name__ == "__main__":
    unittest.main()
