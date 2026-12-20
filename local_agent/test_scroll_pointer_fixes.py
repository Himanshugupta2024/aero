"""Regression tests for AeroPointer overlay recovery, embedded scroll routing, and scroll glide."""

from __future__ import annotations

import ctypes
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from aero_core.safety.killswitch import KillSwitch

from local_agent.executor import WindowsExecutor
from local_agent.memory import MemoryStore
from local_agent.models import Intent
from local_agent.overlay import OverlayUI
from local_agent.router import IntentRouter


class _FakeOverlay:
    def __init__(self) -> None:
        self.statuses: list[tuple[str, str]] = []
        self.pointers: list[tuple[int, int, bool, str]] = []

    def show_status(self, text: str, color: str = "#38bdf8") -> None:
        self.statuses.append((text, color))

    def show_pointer(self, x: float, y: float, pulse: bool = False, label: str = "") -> None:
        self.pointers.append((int(x), int(y), bool(pulse), str(label)))


class _FakeStdin:
    def __init__(self) -> None:
        self.writes: list[str] = []
        self.closed = False

    def write(self, data: str) -> int:
        self.writes.append(data)
        return len(data)

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


class _FakeProc:
    def __init__(self, *, exit_code: int | None = None) -> None:
        self.exit_code = exit_code
        self.stdin = _FakeStdin()

    def poll(self):
        return self.exit_code

    def wait(self, timeout: float | None = None) -> int:
        return 0 if self.exit_code is None else self.exit_code

    def terminate(self) -> None:
        self.exit_code = -15


class TestScrollAndPointerFixes(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.mem = MemoryStore(Path(self._tmp.name) / "memory.sqlite")
        self.router = IntentRouter(memory=self.mem)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_01_embedded_scroll_phrases_route_deterministically(self) -> None:
        up_cases = (
            "ये थोड़ा सा इसको, same screen, पर इसको scroll up karo",
            "is page ko upar scroll karo",
            "scroll up please",
            "ऊपर स्क्रॉल करो",
        )
        for phrase in up_cases:
            its = self.router.route(phrase)
            self.assertEqual(len(its), 1, msg=phrase)
            self.assertEqual(its[0].kind, "scroll", msg=phrase)
            self.assertGreater(int(its[0].args.get("dy", 0)), 0, msg=phrase)

        down_cases = (
            "is screen ko niche scroll karo",
            "thoda scroll down kar do",
            "नीचे स्क्रॉल करो",
        )
        for phrase in down_cases:
            its = self.router.route(phrase)
            self.assertEqual(len(its), 1, msg=phrase)
            self.assertEqual(its[0].kind, "scroll", msg=phrase)
            self.assertLess(int(its[0].args.get("dy", 0)), 0, msg=phrase)

        # Must not hijack explanatory questions about scrolling.
        q_its = self.router.route("what does scroll up mean")
        self.assertFalse(q_its and q_its[0].kind == "scroll")

    def test_02_scroll_animates_aero_pointer_directionally_without_moving_cursor(self) -> None:
        ov = _FakeOverlay()
        ex = WindowsExecutor(overlay=ov, killswitch=KillSwitch(), memory=self.mem)
        events = []
        with (
            mock.patch("local_agent.executor._cursor_pos", return_value=(600, 500)),
            mock.patch.object(ex, "_post_safe", side_effect=lambda ev: events.append(ev) or None),
            mock.patch("local_agent.executor.time.sleep", return_value=None),
        ):
            r_up = ex.run_one(Intent("scroll", target="up", args={"dy": 4}))
            up_pts = list(ov.pointers)
            ov.pointers.clear()
            r_dn = ex.run_one(Intent("scroll", target="down", args={"dy": -4}))
            dn_pts = list(ov.pointers)

        self.assertTrue(r_up.ok)
        self.assertTrue(r_dn.ok)
        # Up glides to smaller y; down glides to larger y; final frame pulses.
        self.assertEqual(len(up_pts), 4)
        self.assertLess(up_pts[-1][1], up_pts[0][1])
        self.assertTrue(up_pts[-1][2])
        self.assertEqual(up_pts[-1][3], "Scrolling up")

        self.assertEqual(len(dn_pts), 4)
        self.assertGreater(dn_pts[-1][1], dn_pts[0][1])
        self.assertTrue(dn_pts[-1][2])
        self.assertEqual(dn_pts[-1][3], "Scrolling down")

        # Real scroll event stays at the unchanged cursor position.
        self.assertEqual((events[0].x, events[0].y, events[0].dy), (600, 500, 4))
        self.assertEqual((events[1].x, events[1].y, events[1].dy), (600, 500, -4))

    def test_03_overlay_auto_restarts_after_crash_and_stops_cleanly(self) -> None:
        p1 = _FakeProc(exit_code=None)
        p2 = _FakeProc(exit_code=None)
        ov = OverlayUI(enabled=True)
        with (
            mock.patch.object(ov, "_open_err_log", return_value=None),
            mock.patch("local_agent.overlay.subprocess.Popen", side_effect=[p1, p2]) as m_popen,
        ):
            ov.start()
            ov.show_status("Aero Ready", "#38bdf8")
            # Simulate silent subprocess crash.
            p1.exit_code = 1
            ov.show_pointer(500, 400, pulse=True, label="Scrolling up")
            self.assertEqual(m_popen.call_count, 2)
            sent_p2 = [json.loads(line) for line in p2.stdin.writes]
            self.assertEqual(sent_p2[0]["kind"], "status")
            self.assertEqual(sent_p2[0]["text"], "Aero Ready")
            self.assertEqual(sent_p2[1]["kind"], "pointer")
            self.assertEqual(sent_p2[1]["label"], "Scrolling up")

            # After stop(), no further restart happens.
            ov.stop()
            p2.exit_code = 1
            ov.show_pointer(500, 400, pulse=True, label="After stop")
            self.assertEqual(m_popen.call_count, 2)

    def test_04_live_overlay_pointer_maps_visibly_on_scroll(self) -> None:
        u32 = ctypes.windll.user32
        ov = OverlayUI(enabled=True)
        with mock.patch.object(ov, "_open_err_log", return_value=None):
            ov.start()
            try:
                ov.show_pointer(600, 420, pulse=True, label="Scrolling up")
                deadline = time.monotonic() + 2.5
                h_ptr = 0
                while time.monotonic() < deadline:
                    h_ptr = int(u32.FindWindowW(None, "AeroPointer"))
                    if h_ptr and u32.IsWindowVisible(h_ptr):
                        break
                    time.sleep(0.05)
                self.assertNotEqual(h_ptr, 0)
                self.assertEqual(u32.IsWindowVisible(h_ptr), 1)
            finally:
                ov.stop()


if __name__ == "__main__":
    unittest.main()
