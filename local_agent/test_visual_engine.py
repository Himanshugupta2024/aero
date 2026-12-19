"""Offline unit tests for Aero 2.0 P1 Visual Automation Engine."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from aero_core.safety.killswitch import KillSwitch

from local_agent import router as router_mod
from local_agent import screen_find, visual_target
from local_agent.brain import AeroBrain
from local_agent.executor import WindowsExecutor
from local_agent.memory import MemoryStore
from local_agent.models import Intent


class TestVisualFusionAndGuards(unittest.TestCase):
    def test_fuse_candidates_boosts_agreement_and_dedupes(self) -> None:
        uia = [
            {"x": 200, "y": 100, "w": 80, "h": 30, "label": "Save", "source": "uia", "score": 0.85, "control_type": "Button"},
            {"x": 205, "y": 102, "w": 78, "h": 28, "label": "Save", "source": "uia", "score": 0.80, "control_type": "Button"},
        ]
        ocr = [
            {"x": 208, "y": 104, "w": 60, "h": 20, "label": "Save", "source": "ocr", "score": 0.84},
            {"x": 500, "y": 300, "w": 60, "h": 20, "label": "Cancel", "source": "ocr", "score": 0.60},
        ]
        fused = visual_target.fuse_candidates(uia, ocr)
        self.assertEqual(len(fused), 2)
        self.assertEqual(fused[0].source, "fused")
        self.assertTrue(fused[0].uia_agree and fused[0].ocr_agree)
        self.assertAlmostEqual(fused[0].score, 0.95, places=2)

    def test_detect_ambiguity_catches_duplicate_buttons_only_when_separate(self) -> None:
        # Two Submit buttons far apart -> ambiguous
        dec_amb = visual_target.decide_target(
            [
                {"x": 100, "y": 100, "w": 80, "h": 30, "label": "Submit", "source": "uia", "score": 0.95},
                {"x": 400, "y": 100, "w": 80, "h": 30, "label": "Submit", "source": "uia", "score": 0.95},
            ],
            [],
        )
        self.assertEqual(dec_amb.status, "ambiguous")
        self.assertEqual(len(dec_amb.candidates), 2)

        # Single button detected by UIA + OCR at same place -> NOT ambiguous, fused hit
        dec_one = visual_target.decide_target(
            [{"x": 100, "y": 100, "w": 80, "h": 30, "label": "Submit", "source": "uia", "score": 0.90}],
            [{"x": 105, "y": 104, "w": 70, "h": 22, "label": "Submit", "source": "ocr", "score": 0.88}],
        )
        self.assertEqual(dec_one.status, "hit")
        self.assertEqual(dec_one.best.source, "fused")

    def test_sensitive_window_guard_blocks_cloud_vision(self) -> None:
        for bad in ("Sign in - Google Accounts", "Bitwarden Password Manager", "Enter OTP - HDFC NetBanking", "edit .env - VS Code"):
            self.assertTrue(visual_target.is_sensitive_window(bad), msg=bad)
        for good in ("Untitled - Notepad", "YouTube - Google Chrome", "portfolio - Visual Studio Code"):
            self.assertFalse(visual_target.is_sensitive_window(good), msg=good)

        brain = mock.Mock()
        hit = visual_target.locate_icon_via_vision(
            "settings gear",
            brain=brain,
            fg_title="Bitwarden Password Vault",
            capture_fn=mock.Mock(return_value=(b"png", (0, 0, 800, 600))),
        )
        self.assertIsNone(hit)
        brain.ask_json.assert_not_called()

    def test_locate_icon_scales_roi_and_rejects_low_confidence(self) -> None:
        brain = mock.Mock()
        brain.ask_json.return_value = ({"found": True, "x": 500, "y": 250, "confidence": 0.82, "label": "Gear"}, "gemini")
        hit = visual_target.locate_icon_via_vision(
            "settings gear",
            brain=brain,
            fg_title="Dashboard - Chrome",
            roi_rect=(100, 200, 800, 400),
            capture_fn=lambda _r, max_width=960: (b"fakepng", (100, 200, 800, 400)),
        )
        self.assertIsNotNone(hit)
        self.assertEqual((hit.x, hit.y), (500, 300))
        self.assertEqual(hit.source, "vision")

        brain.ask_json.return_value = ({"found": True, "x": 500, "y": 250, "confidence": 0.40, "label": "Maybe"}, "gemini")
        low = visual_target.locate_icon_via_vision(
            "settings gear",
            brain=brain,
            fg_title="Dashboard - Chrome",
            roi_rect=(100, 200, 800, 400),
            capture_fn=lambda _r, max_width=960: (b"fakepng", (100, 200, 800, 400)),
        )
        self.assertIsNone(low)

    def test_verify_click_outcome_cases(self) -> None:
        self.assertEqual(visual_target.verify_click_outcome(before_hwnd=1, after_hwnd=2, before_mad=None, after_mad=None)[:2], (True, "window_changed"))
        with mock.patch("local_agent.screen_find.mean_abs_diff", return_value=4.2):
            self.assertEqual(visual_target.verify_click_outcome(before_hwnd=1, after_hwnd=1, before_mad=b"a", after_mad=b"b")[:2], (True, "pixels_changed"))
        with mock.patch("local_agent.screen_find.mean_abs_diff", return_value=0.1):
            self.assertEqual(visual_target.verify_click_outcome(before_hwnd=1, after_hwnd=1, before_mad=b"a", after_mad=b"b")[:2], (False, "no_change"))
        self.assertEqual(visual_target.verify_click_outcome(before_hwnd=1, after_hwnd=1, before_mad=None, after_mad=None)[:2], (False, "unmeasurable"))


class TestExecutorVisualFlows(unittest.TestCase):
    def test_ambiguous_target_shows_badges_and_never_clicks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            overlay = mock.Mock()
            ex = WindowsExecutor(
                overlay=overlay,
                killswitch=KillSwitch(),
                brain=AeroBrain(env_path=p / ".env", config_path=p / "b.json", environ={}, mode="ollama"),
                memory=MemoryStore(path=p / "m.sqlite"),
            )
            amb_dec = visual_target.decide_target(
                [
                    {"x": 100, "y": 150, "w": 80, "h": 30, "label": "Submit", "source": "uia", "score": 0.95},
                    {"x": 450, "y": 150, "w": 80, "h": 30, "label": "Submit", "source": "uia", "score": 0.95},
                ],
                [],
            )
            with (
                mock.patch("local_agent.screen_find.resolve_target_fused", return_value=amb_dec),
                mock.patch("local_agent.executor._foreground_info", return_value=(77, "Form Page")),
                mock.patch.object(ex, "_click_at") as m_clk,
                mock.patch("local_agent.executor.uia_act") as m_uia,
            ):
                res = ex.run_one(Intent("click_target", target="Submit"))
            self.assertTrue(res.ok)
            self.assertEqual(res.action_taken, "await_target_choice")
            overlay.show_numbers.assert_called_once()
            m_clk.assert_not_called()
            m_uia.assert_not_called()
            self.assertEqual(len(ex._ui_numbers["items"]), 2)

            # Verify voice clarification helper maps "2" / "doosra" -> "click 2"
            self.assertEqual(router_mod.combine_clarification_reply("click", "ui_number", "2"), "click 2")
            self.assertEqual(router_mod.combine_clarification_reply("click", "ui_number", "doosra"), "click 2")

    def test_no_change_uia_invoke_retries_coords_then_reports_unverified(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            ex = WindowsExecutor(
                overlay=None,
                killswitch=KillSwitch(),
                brain=AeroBrain(env_path=p / ".env", config_path=p / "b.json", environ={}, mode="ollama"),
                memory=MemoryStore(path=p / "m.sqlite"),
            )
            hit_dec = visual_target.decide_target(
                [{"x": 200, "y": 200, "w": 80, "h": 30, "label": "Apply", "source": "uia", "score": 0.95}],
                [],
            )
            with (
                mock.patch("local_agent.screen_find.resolve_target_fused", return_value=hit_dec),
                mock.patch("local_agent.executor._foreground_info", return_value=(55, "App")),
                mock.patch("local_agent.executor.get_foreground_rect", return_value=(0, 0, 800, 600)),
                mock.patch("local_agent.executor.frame_mad", return_value=b"\x01\x01"),
                mock.patch("local_agent.screen_find.mean_abs_diff", return_value=0.0),
                mock.patch("local_agent.executor.uia_act", return_value=(True, 200, 200, "Apply (Invoke)")),
                mock.patch.object(ex, "smooth_move_to"),
                mock.patch.object(ex, "_click_at", return_value=mock.Mock(ok=True, message="Clicked")) as m_clk,
                mock.patch("local_agent.executor.time.sleep"),
            ):
                res = ex.run_one(Intent("click_target", target="Apply"))
            self.assertTrue(res.ok)
            self.assertFalse(res.verified)
            self.assertEqual(res.action_taken, "click_unverified")
            self.assertEqual(m_clk.call_count, 1)

    def test_miss_on_sensitive_window_blocks_vision_and_does_not_escalate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            ex = WindowsExecutor(
                overlay=None,
                killswitch=KillSwitch(),
                brain=AeroBrain(env_path=p / ".env", config_path=p / "b.json", environ={}, mode="ollama"),
                memory=MemoryStore(path=p / "m.sqlite"),
            )
            miss = visual_target.decide_target([], [])
            with (
                mock.patch("local_agent.screen_find.resolve_target_fused", return_value=miss),
                mock.patch("local_agent.executor._foreground_info", return_value=(99, "Login - Enter Password")),
                mock.patch("local_agent.visual_target.locate_icon_via_vision") as m_vis,
                mock.patch.object(ex, "_run_goal") as m_goal,
            ):
                res = ex.run_one(Intent("click_target", target="eye icon"))
            self.assertFalse(res.ok)
            self.assertEqual(res.action_taken, "vision_blocked_sensitive")
            m_vis.assert_not_called()
            m_goal.assert_not_called()

    def test_find_target_xy_backward_compatibility(self) -> None:
        with mock.patch("local_agent.screen_find.find_via_uia", return_value=(10, 20, "uia:Save")):
            self.assertEqual(screen_find.find_target_xy("Save"), (10, 20, "uia:Save"))


if __name__ == "__main__":
    unittest.main()
