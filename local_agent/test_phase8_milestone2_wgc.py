"""Phase 8 Milestone 2 tests for WgcBridgeBackend IPC, monitor sensitive guard, and native handshake."""

from __future__ import annotations

import io
import os
import subprocess
import unittest
from unittest import mock

from local_agent import live_capture


class TestPhase8Milestone2Wgc(unittest.TestCase):
    def test_01_awgc_binary_framing_roundtrip_and_invalid_magic(self) -> None:
        raw = live_capture.encode_wgc_packet(
            {"type": "frame", "seq": 7, "width": 2, "height": 2, "fmt": "rgb24"},
            b"\x01\x02\x03" * 4,
        )
        pkt = live_capture.read_wgc_packet(io.BytesIO(raw))
        self.assertIsNotNone(pkt)
        assert pkt is not None
        hdr, payload = pkt
        self.assertEqual(hdr["seq"], 7)
        self.assertEqual(len(payload), 12)
        with self.assertRaises(ValueError):
            live_capture.read_wgc_packet(io.BytesIO(b"NOPE" + b"\x00" * 8))

    def test_02_monitor_sensitive_overlap_blocks_closed(self) -> None:
        with mock.patch(
            "local_agent.live_capture.list_visible_windows",
            return_value=[{"hwnd": 11, "title": "HDFC NetBanking - Login", "minimized": False}],
        ), mock.patch("ctypes.windll", create=True):
            blocked, reason = live_capture.has_sensitive_window_on_monitor(1)
        self.assertTrue(blocked)
        self.assertIn("sensitive", reason)

        with mock.patch(
            "local_agent.live_capture.list_visible_windows",
            return_value=[{"hwnd": 12, "title": "Notepad - Notes", "minimized": False}],
        ), mock.patch("ctypes.windll", create=True):
            blocked2, _ = live_capture.has_sensitive_window_on_monitor(1)
        self.assertFalse(blocked2)

    def test_03_wgc_backend_refuses_missing_exe_and_sensitive_window(self) -> None:
        be_miss = live_capture.WgcBridgeBackend(bridge_exe="C:/does/not/exist.exe")
        self.assertFalse(be_miss.start(live_capture.CaptureTarget(kind="window", hwnd=10)))
        self.assertEqual(be_miss.stats()["state"], "unavailable")

        fake_exe = live_capture.default_wgc_bridge_exe()
        if not fake_exe:
            self.skipTest("AeroCaptureBridge.exe not built")
        be = live_capture.WgcBridgeBackend(bridge_exe=fake_exe)
        with mock.patch("local_agent.live_capture._inspect_hwnd_meta", return_value=(True, "Bitwarden Vault", "bitwarden.exe", (0, 0, 800, 600), False)):
            self.assertFalse(be.start(live_capture.CaptureTarget(kind="window", hwnd=999)))
        self.assertEqual(be.stats()["state"], "blocked_sensitive")
        self.assertGreaterEqual(be.stats()["sensitive_blocks"], 1)

    def test_04_native_bridge_ready_and_clean_stop_handshake(self) -> None:
        exe = live_capture.default_wgc_bridge_exe()
        if not exe or not os.path.isfile(exe):
            self.skipTest("AeroCaptureBridge.exe not built")
        proc = subprocess.Popen(
            [exe],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            creationflags=live_capture._CREATE_NO_WINDOW,
        )
        try:
            assert proc.stdin is not None and proc.stdout is not None
            pkt_ready = live_capture.read_wgc_packet(proc.stdout)
            self.assertIsNotNone(pkt_ready)
            assert pkt_ready is not None
            self.assertEqual(pkt_ready[0]["type"], "event")
            self.assertEqual(pkt_ready[0]["ev"], "ready")
            self.assertIn("wgc_supported=", pkt_ready[0]["detail"])
            proc.stdin.write(b'{"cmd":"stop"}\n')
            proc.stdin.flush()
            pkt_stop = live_capture.read_wgc_packet(proc.stdout)
            self.assertIsNotNone(pkt_stop)
            assert pkt_stop is not None
            self.assertEqual(pkt_stop[0]["ev"], "stopped")
            rc = proc.wait(timeout=3.0)
            self.assertEqual(rc, 0)
        finally:
            if proc.poll() is None:
                proc.kill()
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass

    def test_05_guard_loop_recovers_from_minimized_to_running(self) -> None:
        import threading

        be = live_capture.WgcBridgeBackend(bridge_exe="dummy.exe")
        be._target = live_capture.CaptureTarget(kind="window", hwnd=555, expected_proc="python.exe")
        be._state = "running"
        seq = iter([
            (True, "Aero Anim", "python.exe", None, True),
            (True, "Aero Anim", "python.exe", (0, 0, 480, 320), False),
        ])
        states: list[str] = []

        def _fake_meta(_hwnd: int):
            val = next(seq, (True, "Aero Anim", "python.exe", (0, 0, 480, 320), False))
            return val

        def _fake_wait(_t: float) -> bool:
            states.append(be._state)
            if len(states) >= 2:
                be._stop_evt.set()
            return be._stop_evt.is_set()

        with mock.patch("local_agent.live_capture._inspect_hwnd_meta", side_effect=_fake_meta), mock.patch.object(
            be._stop_evt, "wait", side_effect=_fake_wait
        ):
            be._guard_loop()
        self.assertEqual(states, ["paused_minimized", "running"])


if __name__ == "__main__":
    unittest.main()
