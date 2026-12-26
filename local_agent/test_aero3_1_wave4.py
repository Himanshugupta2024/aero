"""Aero 3.1 Wave 4 tests: Desktop Intelligence freshness, window identity, dialog & sensitive masking."""

from __future__ import annotations

import unittest

from local_agent.desktop_intel import (
    ObservationSnapshot,
    capture_foreground_snapshot,
    check_observation_freshness,
    detect_modal_dialog,
    is_sensitive_window_title,
)


class TestAero3_1Wave4(unittest.TestCase):
    def _obs(
        self,
        *,
        hwnd: int = 1001,
        proc: str = "chrome.exe",
        title: str = "Docs",
        cls: str = "Chrome_WidgetWin_1",
        sensitive: bool = False,
        ts: float = 50.0,
    ) -> ObservationSnapshot:
        return ObservationSnapshot(
            hwnd=hwnd,
            pid=4321,
            process_name=proc,
            window_title=title,
            class_name=cls,
            is_sensitive=sensitive,
            is_dialog=detect_modal_dialog(title, cls),
            observed_mono=ts,
            source="mock",
        )

    def test_01_fresh_valid_observation_passes(self) -> None:
        obs = self._obs(ts=50.0)
        res = check_observation_freshness(obs, max_age_s=2.0, expected_hwnd=1001, expected_process="chrome", now_mono=50.5)
        self.assertTrue(res["ok"])
        self.assertEqual(res["reason"], "fresh_verified")
        self.assertFalse(res["require_reobserve"])

    def test_02_missing_stale_and_clock_skew_rejected(self) -> None:
        self.assertEqual(check_observation_freshness(None)["reason"], "observation_missing")
        obs = self._obs(ts=50.0)
        r_stale = check_observation_freshness(obs, max_age_s=2.0, now_mono=55.0)
        self.assertFalse(r_stale["ok"])
        self.assertEqual(r_stale["reason"], "observation_stale")
        self.assertTrue(r_stale["require_reobserve"])
        r_skew = check_observation_freshness(obs, max_age_s=2.0, now_mono=40.0)
        self.assertEqual(r_skew["reason"], "observation_clock_skew")

    def test_03_hwnd_and_process_identity_changes_fail_closed(self) -> None:
        obs = self._obs(hwnd=2002, proc="notepad.exe", ts=50.0)
        r_hwnd = check_observation_freshness(obs, expected_hwnd=1001, now_mono=50.2)
        self.assertEqual(r_hwnd["reason"], "foreground_hwnd_changed")
        r_proc = check_observation_freshness(obs, expected_process="chrome", now_mono=50.2)
        self.assertEqual(r_proc["reason"], "foreground_process_changed")

    def test_04_sensitive_window_blocked_and_masked(self) -> None:
        self.assertTrue(is_sensitive_window_title("HDFC NetBanking - Chrome"))
        obs = self._obs(title="HDFC NetBanking", sensitive=True, ts=50.0)
        self.assertEqual(obs.to_dict()["window_title"], "[redacted sensitive window]")
        r_blk = check_observation_freshness(obs, now_mono=50.1)
        self.assertFalse(r_blk["ok"])
        self.assertEqual(r_blk["reason"], "sensitive_foreground_blocked")
        self.assertFalse(r_blk["require_reobserve"])

    def test_05_dialog_detection_and_readonly_foreground_probe(self) -> None:
        self.assertTrue(detect_modal_dialog("Untitled", "#32770"))
        self.assertTrue(detect_modal_dialog("Save As", "Win32"))
        self.assertFalse(detect_modal_dialog("YouTube", "Chrome_WidgetWin_1"))
        snap = capture_foreground_snapshot()
        self.assertIsInstance(snap, ObservationSnapshot)
        self.assertGreater(snap.observed_mono, 0.0)


if __name__ == "__main__":
    unittest.main()
