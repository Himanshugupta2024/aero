"""Offline unit tests for Jiwa-inspired Aero upgrades: open-check, Bezier cursor, guard hints, and quick bar."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from aero_core.safety.killswitch import KillSwitch

from local_agent import quick_bar, window_reuse
from local_agent.app_index import AppIndex
from local_agent.brain import AeroBrain
from local_agent.executor import WindowsExecutor
from local_agent.memory import MemoryStore
from local_agent.models import Intent
from local_agent.router import IntentRouter


class TestJiwaUpgrades(unittest.TestCase):
    def test_verify_launched_app_matches_mismatches_and_terminal_disambiguation(self) -> None:
        self.assertEqual(window_reuse.verify_launched_app("notepad", 10, "Untitled - Notepad", proc_name="notepad.exe"), (True, "notepad.exe"))
        self.assertEqual(window_reuse.verify_launched_app("chrome", 10, "Google Chrome", proc_name="notepad.exe"), (False, "notepad.exe"))
        self.assertEqual(window_reuse.verify_launched_app("Google Chrome (Himanshu)", 10, "Tab - Chrome", proc_name="chrome.exe"), (True, "chrome.exe"))
        self.assertEqual(window_reuse.verify_launched_app("unknown_custom_app", 10, "X", proc_name="foo.exe"), (None, ""))
        self.assertEqual(window_reuse.verify_launched_app("cmd", 10, "Windows PowerShell", proc_name="windowsterminal.exe")[0], False)
        self.assertEqual(window_reuse.verify_launched_app("powershell", 10, "Windows PowerShell", proc_name="windowsterminal.exe")[0], True)

    def test_bezier_smooth_move_curve_endpoint_and_killswitch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            ks = KillSwitch()
            ex = WindowsExecutor(overlay=None, killswitch=ks, brain=AeroBrain(env_path=p / ".env", config_path=p / "b.json", environ={}), memory=MemoryStore(path=p / "m.sqlite"))
            pts: list[tuple[float, float]] = []
            with (
                mock.patch("local_agent.executor._cursor_pos", return_value=(100.0, 100.0)),
                mock.patch.object(ex, "_post_safe", side_effect=lambda ev: (pts.append((ev.x, ev.y)), None)[1]),
                mock.patch.object(ex, "_pointer"),
                mock.patch("local_agent.executor.time.sleep"),
            ):
                ex.smooth_move_to(500.0, 100.0, steps=10)
            self.assertEqual(len(pts), 10)
            # Midpoint deviates slightly along y (quadratic arc), final point lands exactly at (500, 100)
            self.assertGreater(max(abs(y - 100.0) for _, y in pts), 5.0)
            self.assertAlmostEqual(pts[-1][0], 500.0, places=2)
            self.assertAlmostEqual(pts[-1][1], 100.0, places=2)

            # Killswitch stops immediately
            pts.clear()
            ks.trigger("Esc pressed twice")
            with (
                mock.patch("local_agent.executor._cursor_pos", return_value=(100.0, 100.0)),
                mock.patch.object(ex, "_post_safe", side_effect=lambda ev: (pts.append((ev.x, ev.y)), None)[1]),
            ):
                ex.smooth_move_to(500.0, 100.0, steps=10)
            self.assertEqual(pts, [])

    def test_goal_guard_recovery_hint_on_no_change_click(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            b = AeroBrain(env_path=p / ".env", config_path=p / "b.json", environ={}, mode="ollama")
            ex = WindowsExecutor(overlay=None, killswitch=KillSwitch(), brain=b, memory=MemoryStore(path=p / "m.sqlite"))
            seen_prompts: list[str] = []

            def _fake_ask(prompt, **kw):
                seen_prompts.append(prompt)
                if len(seen_prompts) <= 2:
                    return {"action": "click_target", "target": "Play"}, "stub"
                return {"action": "done", "text": "ok"}, "stub"

            with (
                mock.patch.object(b, "ask_json", side_effect=_fake_ask),
                mock.patch("local_agent.executor.get_screen_context", return_value=("Player", ["Play (Button)"])),
                mock.patch("local_agent.executor.get_foreground_rect", return_value=(0, 0, 400, 300)),
                mock.patch("local_agent.executor.capture_screen_frame", return_value=None),
                mock.patch("local_agent.executor.read_screen_text", return_value=("Player", "Play")),
                mock.patch("local_agent.executor.frame_mad", return_value=b"\x01\x01"),
                mock.patch("local_agent.executor.mean_abs_diff", return_value=0.0),
                mock.patch("local_agent.executor.capture_screen_png", return_value=None),
                mock.patch("local_agent.executor._foreground_info", return_value=(1, "Player")),
                mock.patch.object(ex, "_click_target", return_value=mock.Mock(ok=True, message="Clicked Play", action_taken="click")),
                mock.patch("local_agent.executor.time.sleep"),
                mock.patch.object(ex, "_pulse_here"),
            ):
                res = ex.run_one(Intent("goal_task", target="play video"))
            # No visible change after clicks -> done fails closed as unverified.
            self.assertFalse(res.ok)
            self.assertEqual(res.action_taken, "goal_done_unverified")
            self.assertIn("no visible change; do not repeat blindly", seen_prompts[1].lower())
            self.assertIn("recovery hint: no visible change near the click", seen_prompts[2].lower())
            self.assertIn("Do not repeat this click", seen_prompts[2])

    def test_quick_bar_bounds_and_safe_dispatch(self) -> None:
        x, y, w, h = quick_bar.compute_bar_bounds(1920, 1080)
        self.assertEqual((w, h), (580, 86))
        self.assertEqual(x, (1920 - 580) // 2)
        self.assertLess(y + h, 1080)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            r = IntentRouter(
                AppIndex(),
                brain=AeroBrain(env_path=p / ".env", config_path=p / "b.json", environ={}, mode="ollama"),
                memory=MemoryStore(path=p / "m.sqlite"),
            )
            dry = quick_bar.execute_bar_command("open notepad", router=r, dry_run=True, use_llm=False)
            self.assertTrue(dry["ok"] and dry["dry_run"])
            self.assertIn("open_app(notepad)", dry["message"])

            # Destructive/confirm commands refuse silently executing inside quick bar
            conf = quick_bar.execute_bar_command("shutdown", router=r, dry_run=False, use_llm=False)
            self.assertFalse(conf["ok"])
            self.assertTrue(conf.get("confirm_required"))


if __name__ == "__main__":
    unittest.main()
