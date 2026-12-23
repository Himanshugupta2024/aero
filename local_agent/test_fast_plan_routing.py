"""Tests for expanded instant_grammar, zero-UIA context gating, and fast_plan mode."""

from __future__ import annotations

import statistics
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from local_agent import planner, router as router_mod
from local_agent.app_index import AppIndex
from local_agent.brain import AeroBrain
from local_agent.instant_grammar import match_instant_grammar
from local_agent.memory import MemoryStore
from local_agent.models import AppEntry


class _FakeAppIndex:
    entries = {
        "camera": AppEntry("Camera", "microsoft.windows.camera:", "uwp_alias"),
        "chrome": AppEntry("Google Chrome", "chrome.exe", "start_menu"),
    }

    def resolve_app(self, name: str):
        return self.entries.get((name or "").strip().lower())


class TestFastPlanAndRouting(unittest.TestCase):
    def test_instant_grammar_local_screenshot_camera_and_bailouts(self) -> None:
        idx = _FakeAppIndex()
        for phrase in (
            "screenshot lo",
            "screen shot le lo",
            "take screenshot",
            "save screenshot locally",
            "bas screenshot lena hai",
            "स्क्रीनशॉट लो",
            "स्क्रीनशॉट लेना है",
        ):
            with self.subTest(phrase=phrase):
                res = match_instant_grammar(phrase, app_index=idx)
                self.assertIsNotNone(res)
                self.assertEqual((res[0].kind, res[0].target), ("take_screenshot", "local"))
                self.assertFalse(res[0].args.get("share"))
                self.assertFalse(res[0].args.get("upload"))

        cam = match_instant_grammar("open camera", app_index=idx)
        self.assertIsNotNone(cam)
        self.assertEqual((cam[0].kind, cam[0].target), ("open_app", "Camera"))

        # Positive outbound send MUST bail out of instant_grammar.
        self.assertIsNone(match_instant_grammar("take screenshot and send to chatgpt", app_index=idx))
        self.assertIsNone(match_instant_grammar("screenshot bhejo rahul ko", app_index=idx))

        # Latency sanity: warm p95 <= 1.0 ms.
        phrases = ["screenshot lo", "bas screenshot lena hai", "open camera", "mute", "volume 50%"]
        for p in phrases:
            match_instant_grammar(p, app_index=idx)
        samples = []
        for i in range(200):
            t0 = time.perf_counter()
            match_instant_grammar(phrases[i % len(phrases)], app_index=idx)
            samples.append((time.perf_counter() - t0) * 1000.0)
        samples.sort()
        self.assertLessEqual(samples[int(len(samples) * 0.95)], 1.0, f"p50={statistics.median(samples):.4f}ms")

    def test_build_llm_context_skips_uia_for_non_screen_queries(self) -> None:
        self.assertFalse(router_mod.needs_screen_uia_context("set a timer for 5 minutes"))
        self.assertFalse(router_mod.needs_screen_uia_context("what is python"))
        self.assertTrue(router_mod.needs_screen_uia_context("click the save button"))
        self.assertTrue(router_mod.needs_screen_uia_context("explain this error"))
        self.assertTrue(router_mod.needs_screen_uia_context("hello", has_active_task=True))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            br = AeroBrain(env_path=root / ".env", config_path=root / "b.json", environ={}, mode="ollama")
            r = router_mod.IntentRouter(AppIndex(), brain=br, memory=MemoryStore(path=root / "m.sqlite"))
            with (
                mock.patch("local_agent.router.get_screen_context", side_effect=AssertionError("UIA must be skipped")),
                mock.patch("local_agent.router.get_foreground_title", return_value="Notepad"),
                mock.patch("local_agent.screen_context._get_foreground_process_name", return_value="notepad.exe"),
            ):
                ctx = r._build_llm_context("set a timer for 5 minutes")
            self.assertIn("Active window: Notepad", ctx)

            with (
                mock.patch("local_agent.router.get_screen_context", return_value=("Notepad", ["Save (Button)"])) as mk_uia,
                mock.patch("local_agent.screen_context._get_foreground_process_name", return_value="notepad.exe"),
            ):
                ctx2 = r._build_llm_context("click the save button")
            mk_uia.assert_called_once()
            self.assertIn("Save (Button)", ctx2)

    def test_planner_fast_plan_routing_and_reasoning_fallback(self) -> None:
        self.assertTrue(planner.is_simple_plan_goal("open notepad"))
        self.assertTrue(planner.is_simple_plan_goal("check battery level"))
        self.assertFalse(planner.is_simple_plan_goal("open chrome and search python jobs then draft email"))
        self.assertFalse(planner.is_simple_plan_goal("refactor auth module, run tests, compare diff"))

        calls: list[dict] = []

        class _FastBrain:
            def ask_json(self, _prompt: str, **kw):
                calls.append(dict(kw))
                return (
                    {
                        "goal": "open notepad",
                        "steps": [{"id": "s1", "title": "Open", "action": "open_app", "params": {"app": "notepad"}, "depends_on": [], "verify": "result_ok"}],
                    },
                    "groq:fast",
                )

        plan_fast = planner.create_plan("open notepad", brain=_FastBrain())
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["task_type"], "json")
        self.assertEqual(calls[0]["max_tokens"], 360)
        self.assertEqual(calls[0]["timeout_s"], 8.0)
        self.assertEqual(len(plan_fast.steps), 1)

        # Compound goal goes straight to full reasoning planner.
        calls.clear()
        planner.create_plan("open chrome and search python jobs then draft email", brain=_FastBrain())
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["task_type"], "reasoning")
        self.assertEqual(calls[0]["max_tokens"], 900)
        self.assertEqual(calls[0]["timeout_s"], 18.0)

        # If fast_plan returns None, escalate once to full reasoning planner.
        esc_calls: list[str] = []

        class _EscBrain:
            def ask_json(self, _prompt: str, **kw):
                esc_calls.append(kw.get("task_type", ""))
                if kw.get("task_type") == "json":
                    return None, "timeout"
                return (
                    {
                        "goal": "open notepad",
                        "steps": [{"id": "s1", "title": "Open", "action": "open_app", "params": {"app": "notepad"}, "depends_on": [], "verify": "result_ok"}],
                    },
                    "gemini:reasoning",
                )

        plan_esc = planner.create_plan("open notepad", brain=_EscBrain())
        self.assertEqual(esc_calls, ["json", "reasoning"])
        self.assertEqual(len(plan_esc.steps), 1)


if __name__ == "__main__":
    unittest.main()
