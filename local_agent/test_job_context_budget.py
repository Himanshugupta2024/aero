"""Regression tests for active job context resolution & goal budget checkpointing (10 scenarios)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_agent.context_state import ConversationContextManager
from local_agent.executor_goal import run_goal
from local_agent.job_assistant import (
    load_active_job_context,
    prepare_suitable_applications,
    search_jobs,
)
from local_agent.memory import MemoryStore
from local_agent.models import ExecutionResult, Intent
from local_agent.router import IntentRouter
from local_agent.router_lexicon import normalize_spoken


class _StubAppIndex:
    def resolve_app(self, name: str) -> None:
        return None

    def resolve_url(self, name: str) -> str:
        return "https://www.linkedin.com" if "linkedin" in (name or "").lower() else ""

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


class _FakeKillSwitch:
    stopped = False


class _FakeBrain:
    def __init__(self, responses: list[tuple[dict | None, str]]) -> None:
        self._responses = list(responses)
        self.calls: list[str] = []
        self.last_all_failed = False

    def ask_json(self, prompt: str, **_kw: object) -> tuple[dict | None, str]:
        self.calls.append(prompt[:160])
        if self._responses:
            return self._responses.pop(0)
        return None, "empty"


class _FakeExecutor:
    def __init__(self, tmp_dir: str, brain: _FakeBrain) -> None:
        self.memory = MemoryStore(Path(tmp_dir) / "memory.sqlite")
        self.brain = brain
        self.killswitch = _FakeKillSwitch()
        self._app_index = _StubAppIndex()
        self._utterance_budget = None
        self.ran: list[str] = []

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
        self.ran.append(f"{act}:{step.get('target') or step.get('direction') or ''}")
        if act == "done":
            return "done", ExecutionResult(True, str(step.get("text") or "done"), verified=True, action_taken="goal_done")
        if act == "ask_user":
            return "ask_user", ExecutionResult(False, str(step.get("text") or "approve?"), verified=True, action_taken="goal_ask")
        return "step", ExecutionResult(True, f"ok {act}", verified=True, action_taken=act)


class JobContextBudgetTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = self._tmp.name
        self.sess_path = Path(self.tmp_dir) / "job_session.json"
        self.ckpt_path = Path(self.tmp_dir) / "goal_checkpoints.json"
        self.mem = MemoryStore(Path(self.tmp_dir) / "memory.sqlite")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _make_router(self, active_job: dict | None) -> tuple[IntentRouter, mock._patch]:
        p = mock.patch("local_agent.job_assistant.load_active_job_context", return_value=active_job or {})
        p.start()
        r = IntentRouter(memory=self.mem, app_index=_StubAppIndex())
        return r, p

    def _seed_job_session(self, *, listings: list[dict] | None = None, inspected: list[dict] | None = None) -> dict:
        with mock.patch("webbrowser.open_new_tab", return_value=True):
            search_jobs(
                "AutoCAD",
                location="Mohali",
                platforms=["linkedin"],
                open_browser=False,
                save_report=False,
                save_session=True,
                session_path=self.sess_path,
                raw_leads=inspected or listings or [],
            )
        ctx = load_active_job_context(session_path=self.sess_path)
        if inspected is not None and listings is not None:
            raw = json.loads(self.sess_path.read_text(encoding="utf-8"))
            raw["inspected_jobs"] = inspected
            raw["inspected_listings"] = inspected
            raw["shortlisted_jobs"] = listings
            raw["shortlisted_listings"] = listings
            raw["listings"] = listings
            raw["workflows"][raw["workflow_id"]].update({k: v for k, v in raw.items() if k != "workflows"})
            self.sess_path.write_text(json.dumps(raw), encoding="utf-8")
            ctx = load_active_job_context(session_path=self.sess_path)
        return ctx

    def test_01_initial_autocad_mohali_search_schema(self) -> None:
        ctx = self._seed_job_session()
        for key in (
            "workflow_id",
            "conversation_id",
            "active_task_id",
            "platform",
            "keywords",
            "location",
            "inspected_jobs",
            "shortlisted_jobs",
            "prepared_applications",
            "completed_steps",
            "pending_user_approval",
            "cumulative_llm_calls",
        ):
            self.assertIn(key, ctx)
        self.assertEqual(ctx["location"], "Mohali")
        self.assertEqual(ctx["platform"], "linkedin")
        self.assertEqual(ctx["inspected_jobs"], [])
        self.assertEqual(ctx["cumulative_llm_calls"], 0)

    def test_02_followup_lindin_also_apply_jobs_deterministic(self) -> None:
        ctx = self._seed_job_session()
        r, p = self._make_router(ctx)
        try:
            its = r.route("lindin also apply jobs")
            self.assertEqual(len(its), 1)
            self.assertEqual(its[0].kind, "job_workflow")
            self.assertEqual(its[0].target, "prepare_suitable")
            self.assertEqual(its[0].args.get("platform"), "linkedin")
            self.assertEqual(its[0].args.get("final_submission"), "manual_approval_required")
        finally:
            p.stop()

    def test_03_followup_apply_karo_jo_suitable_mile(self) -> None:
        ctx = self._seed_job_session()
        r, p = self._make_router(ctx)
        try:
            for phrase in ("apply karo", "apply karo jo suitable mile", "next jobs dikhao", "shortlist dikhao", "sirf Mohali ki jobs", "salary bhi check karo"):
                its = r.route(phrase)
                self.assertEqual(len(its), 1, phrase)
                self.assertEqual(its[0].kind, "job_workflow", phrase)
            self.assertEqual(r.route("sirf Mohali ki jobs")[0].args.get("location"), "Mohali")
            self.assertEqual(r.route("salary bhi check karo")[0].target, "check_salary")
            self.assertEqual(r.route("shortlist dikhao")[0].target, "show_shortlist")
        finally:
            p.stop()

    def test_04_linkedin_spelling_variations_safe(self) -> None:
        for variant in ("lindin", "linkdin", "linked in", "linkd in", "linkedn", "linkedin"):
            self.assertEqual(normalize_spoken(f"{variant} also apply jobs").lower(), "linkedin also apply jobs", variant)
        # Must NOT corrupt ordinary English phrase "link in bio".
        self.assertEqual(normalize_spoken("check link in bio").lower(), "check link in bio")

    def test_05_context_survives_multiple_turns(self) -> None:
        ctx_path = Path(self.tmp_dir) / "conversation_context.json"
        mgr = ConversationContextManager(path=ctx_path)
        tid = mgr.create_task(
            task_type="job_search",
            user_intent="Find AutoCAD jobs in Mohali on LinkedIn",
            task_parameters={"role": "AutoCAD", "location": "Mohali"},
            entities={"last_platform": "linkedin"},
        )
        for q, expected_t in (
            ("lindin also apply jobs", "prepare_suitable"),
            ("shortlist dikhao", "show_shortlist"),
            ("next jobs dikhao", "find_more"),
            ("sirf Mohali ki jobs", "change_location"),
            ("salary bhi check karo", "check_salary"),
        ):
            res = mgr.resolve_followup(q)
            self.assertIsNotNone(res, q)
            self.assertEqual(res[0].target, expected_t, q)
            self.assertEqual(res[0].args.get("context_task_id"), tid, q)

    def test_06_mission_goal_resumes_after_budget_exhaustion(self) -> None:
        brain1 = _FakeBrain([
            ({"action": "scroll", "direction": "down"}, "groq"),
            ({"action": "scroll", "direction": "down"}, "groq"),
            ({"action": "scroll", "direction": "down"}, "groq"),
        ])
        ex1 = _FakeExecutor(self.tmp_dir, brain1)
        obs = [("Chrome - Page1", ["Btn1"]), ("Chrome - Page2", ["Btn2"]), ("Chrome - Page3", ["Btn3"])]
        obs_iter = iter(obs)
        goal_txt = "Inspect active browser layout carefully"
        with (
            mock.patch("local_agent.executor.get_screen_context", side_effect=lambda **_kw: next(obs_iter, ("Chrome - Page3", ["Btn3"]))),
            mock.patch("local_agent.executor.capture_screen_frame", return_value=None),
            mock.patch("local_agent.executor.read_screen_text", side_effect=lambda **_kw: ("Chrome", "text")),
            mock.patch("local_agent.executor.frame_mad", return_value=object()),
            mock.patch("local_agent.executor.mean_abs_diff", return_value=12.0),
            mock.patch("local_agent.executor.capture_screen_png", return_value=None),
            mock.patch("local_agent.executor.get_foreground_rect", return_value=(0, 0, 100, 100)),
            mock.patch("time.sleep", return_value=None),
        ):
            res1 = run_goal(ex1, Intent("goal_task", target=goal_txt, args={"max_turns": 6, "max_llm_calls": 3, "checkpoint_path": str(self.ckpt_path), "allow_job_shortcut": False}))
        self.assertFalse(res1.ok)
        self.assertEqual(res1.action_taken, "goal_budget_exceeded")
        self.assertTrue(res1.data["resumable"])
        self.assertEqual(res1.data["cumulative_llm_calls"], 3)
        ckpt_id = res1.data["checkpoint_id"]
        self.assertTrue(self.ckpt_path.is_file())

        # Resume from checkpoint: must continue turn 4+ and track cumulative_llm_calls=4.
        brain2 = _FakeBrain([({"action": "done", "text": "Finished layout check"}, "groq")])
        ex2 = _FakeExecutor(self.tmp_dir, brain2)
        with (
            mock.patch("local_agent.executor_goal.get_screen_context", return_value=("Chrome - Page4", ["Btn4"])),
            mock.patch("local_agent.executor_goal.capture_screen_frame", return_value=None),
            mock.patch("local_agent.executor_goal.read_screen_text", return_value=("Chrome", "Page 4")),
            mock.patch("local_agent.executor_goal.frame_mad", return_value=None),
            mock.patch("local_agent.executor_goal.capture_screen_png", return_value=None),
            mock.patch("local_agent.executor_goal.get_foreground_rect", return_value=(0, 0, 100, 100)),
            mock.patch("time.sleep", return_value=None),
        ):
            res2 = run_goal(ex2, Intent("goal_task", target=goal_txt, args={"resume": True, "checkpoint_id": ckpt_id, "max_turns": 3, "max_llm_calls": 3, "checkpoint_path": str(self.ckpt_path), "allow_job_shortcut": False}))
        self.assertEqual(res2.action_taken, "goal_done_unverified")  # No screen diff mocked
        saved_after = json.loads(self.ckpt_path.read_text(encoding="utf-8"))
        self.assertEqual(saved_after[ckpt_id]["last_turn"], 3)

    def test_07_no_duplicate_llm_calls_on_unchanged_observation(self) -> None:
        brain = _FakeBrain([
            ({"action": "scroll", "direction": "down"}, "groq"),
            ({"action": "scroll", "direction": "down"}, "groq"),
        ])
        ex = _FakeExecutor(self.tmp_dir, brain)
        with (
            mock.patch("local_agent.executor.get_screen_context", return_value=("Chrome - Static", ["Same"])),
            mock.patch("local_agent.executor.capture_screen_frame", return_value=None),
            mock.patch("local_agent.executor.read_screen_text", return_value=("Chrome - Static", "Same text")),
            mock.patch("local_agent.executor.frame_mad", return_value=None),
            mock.patch("local_agent.executor.mean_abs_diff", return_value=0.0),
            mock.patch("local_agent.executor._foreground_info", return_value=(1, "Chrome - Static")),
            mock.patch("local_agent.executor.capture_screen_png", return_value=None),
            mock.patch("local_agent.executor.get_foreground_rect", return_value=(0, 0, 100, 100)),
            mock.patch("time.sleep", return_value=None),
        ):
            res = run_goal(ex, Intent("goal_task", target="Inspect static view", args={"max_turns": 4, "max_llm_calls": 3, "checkpoint_path": str(self.ckpt_path), "allow_job_shortcut": False}))
        self.assertEqual(len(brain.calls), 1)
        self.assertEqual(res.action_taken, "goal_duplicate_obs_paused")
        self.assertTrue(any(t.get("deduped") for t in res.data["llm_trace"]))

    def test_08_zero_inspected_listings_not_reported_as_success_and_0_llm_shortcut(self) -> None:
        self._seed_job_session(listings=[], inspected=[])
        res_prep = prepare_suitable_applications(session_path=self.sess_path, platform="linkedin")
        self.assertFalse(res_prep["ok"])
        self.assertEqual(res_prep["inspected_count"], 0)
        self.assertEqual(res_prep["prepared_count"], 0)
        self.assertIn("not a completed shortlist", res_prep["message"].lower())

        # Goal mode must short-circuit with 0 LLM calls instead of burning max_llm_calls=3.
        brain = _FakeBrain([])
        ex = _FakeExecutor(self.tmp_dir, brain)
        goal_res = run_goal(
            ex,
            Intent(
                "goal_task",
                target="On the active LinkedIn job search page for AutoCAD jobs in Mohali, identify suitable job listings and apply to them.",
                args={"job_session_path": str(self.sess_path), "checkpoint_path": str(self.ckpt_path)},
            ),
        )
        self.assertEqual(len(brain.calls), 0)
        self.assertFalse(goal_res.ok)
        self.assertEqual(goal_res.data["llm_calls_used"], 0)
        self.assertEqual(goal_res.data["shortcut"], "deterministic_job_workflow")

    def test_09_approval_retained_across_mission_resume(self) -> None:
        brain1 = _FakeBrain([({"action": "ask_user", "text": "Approve submission?"}, "groq")])
        ex1 = _FakeExecutor(self.tmp_dir, brain1)
        goal_txt = "Review draft before sending"
        with (
            mock.patch("local_agent.executor_goal.get_screen_context", return_value=("Chrome - Draft", ["Send"])),
            mock.patch("local_agent.executor_goal.capture_screen_frame", return_value=None),
            mock.patch("local_agent.executor_goal.read_screen_text", return_value=("Chrome", "Draft")),
            mock.patch("local_agent.executor_goal.frame_mad", return_value=None),
            mock.patch("local_agent.executor_goal.capture_screen_png", return_value=None),
            mock.patch("local_agent.executor_goal.get_foreground_rect", return_value=(0, 0, 100, 100)),
        ):
            r1 = run_goal(ex1, Intent("goal_task", target=goal_txt, args={"max_turns": 4, "checkpoint_path": str(self.ckpt_path), "allow_job_shortcut": False}))
        self.assertIsNotNone(r1.data["pending_user_approval"])
        ckpt_id = r1.data["checkpoint_id"]

        # Resume and hit budget -> pending_user_approval must remain intact!
        brain2 = _FakeBrain([({"action": "scroll", "direction": "down"}, "groq")])
        ex2 = _FakeExecutor(self.tmp_dir, brain2)
        with (
            mock.patch("local_agent.executor.get_screen_context", return_value=("Chrome - Draft2", ["Btn"])),
            mock.patch("local_agent.executor.capture_screen_frame", return_value=None),
            mock.patch("local_agent.executor.read_screen_text", return_value=("Chrome", "Draft2")),
            mock.patch("local_agent.executor.frame_mad", return_value=None),
            mock.patch("local_agent.executor.capture_screen_png", return_value=None),
            mock.patch("local_agent.executor.get_foreground_rect", return_value=(0, 0, 100, 100)),
            mock.patch("time.sleep", return_value=None),
        ):
            r2 = run_goal(ex2, Intent("goal_task", target=goal_txt, args={"resume": True, "checkpoint_id": ckpt_id, "max_turns": 3, "max_llm_calls": 1, "checkpoint_path": str(self.ckpt_path), "allow_job_shortcut": False}))
        self.assertEqual(r2.action_taken, "goal_budget_exceeded")
        self.assertEqual(r2.data["pending_user_approval"]["message"], "Approve submission?")

    def test_10_unrelated_commands_do_not_reuse_job_context(self) -> None:
        ctx = self._seed_job_session()
        r, p = self._make_router(ctx)
        try:
            r.context_mgr.create_task(
                task_type="job_search",
                user_intent="Find AutoCAD jobs in Mohali",
                task_parameters={"role": "AutoCAD", "location": "Mohali"},
                entities={"last_platform": "linkedin"},
            )
            its_time = r.route("what time is it")
            self.assertEqual(its_time[0].kind, "system_info")
            its_calc = r.route("open calculator")
            self.assertNotEqual(its_calc[0].kind, "job_workflow") if its_calc else None
            # Switching to a different active task clears job_search follow-up resolution.
            r.context_mgr.create_task(task_type="file_search", user_intent="Find notes.pdf", entities={"last_file": r"C:\tmp\notes.pdf"})
            self.assertEqual(r.context_mgr.resolve_followup("lindin also apply jobs"), None)
        finally:
            p.stop()


if __name__ == "__main__":
    unittest.main()
