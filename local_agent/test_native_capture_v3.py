"""Mocked protocol & telemetry tests for AWGC v3 changed-frame gating (`live_capture.py`)."""

from __future__ import annotations

import io
import json
import threading
import time
import unittest
from unittest import mock

from local_agent.live_capture import (
    CaptureTarget,
    LatestFrameBuffer,
    WgcBridgeBackend,
    encode_wgc_packet,
)


class _FakePipe:
    def __init__(self, packets: list[bytes], hold_evt: threading.Event | None = None) -> None:
        self._buf = io.BytesIO(b"".join(packets))
        self._hold_evt = hold_evt

    def read(self, n: int = -1) -> bytes:
        data = self._buf.read(n)
        if not data and self._hold_evt is not None:
            self._hold_evt.wait(timeout=2.0)
        return data

    def close(self) -> None:
        if self._hold_evt is not None:
            self._hold_evt.set()
        self._buf.close()


class _FakeStdin:
    def __init__(self) -> None:
        self.lines: list[dict] = []
        self.closed = False

    def write(self, data: bytes) -> int:
        for line in data.decode("utf-8", "replace").splitlines():
            if line.strip():
                self.lines.append(json.loads(line))
        return len(data)

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


class _FakeProc:
    def __init__(self, packets: list[bytes]) -> None:
        self._hold = threading.Event()
        self.stdin = _FakeStdin()
        self.stdout = _FakePipe(packets, hold_evt=self._hold)
        self.stderr = _FakePipe([])
        self._rc: int | None = None

    def poll(self) -> int | None:
        return self._rc

    def wait(self, timeout: float | None = None) -> int:
        self._hold.set()
        self._rc = 0
        return 0

    def terminate(self) -> None:
        self._hold.set()
        self._rc = 0

    def kill(self) -> None:
        self._hold.set()
        self._rc = -9


class TestNativeCaptureV3(unittest.TestCase):
    def test_v2_default_does_not_enable_changed_only(self) -> None:
        rgb = bytes([10, 20, 30]) * (4 * 4)
        pkts = [
            encode_wgc_packet({"type": "event", "ipc_version": 2, "ev": "ready", "detail": "ipc_version=2;wgc_supported=true"}),
            encode_wgc_packet({"type": "frame", "ipc_version": 2, "seq": 1, "width": 4, "height": 4, "fmt": "rgb24", "hwnd": 100}, rgb),
        ]
        proc = _FakeProc(pkts)
        buf = LatestFrameBuffer(max_frames=2)
        backend = WgcBridgeBackend(bridge_exe="fake_bridge.exe", buffer=buf)
        with (
            mock.patch("os.path.isfile", return_value=True),
            mock.patch("local_agent.live_capture._inspect_hwnd_meta", return_value=(True, "Demo", "python.exe", (0, 0, 4, 4), False)),
            mock.patch("subprocess.Popen", return_value=proc),
        ):
            self.assertTrue(backend.start(CaptureTarget(kind="window", hwnd=100, expected_proc="python.exe"), fps=10.0))
            time.sleep(0.15)
            st = backend.stats()
            backend.stop()

        start_cmd = next(c for c in proc.stdin.lines if c.get("cmd") == "start")
        self.assertFalse(start_cmd.get("changed_only", False))
        self.assertEqual(st["native_frames_received"], 1)
        self.assertEqual(st["unchanged_skipped"], 0)

    def test_v3_changed_only_negotiation_unchanged_events_and_stage_timings(self) -> None:
        rgb1 = bytes([12, 34, 56]) * (4 * 4)
        rgb2 = bytes([200, 100, 50]) * (4 * 4)
        pkts = [
            encode_wgc_packet({"type": "event", "ipc_version": 3, "ev": "ready", "detail": "ipc_version=3;wgc_supported=true"}),
            encode_wgc_packet(
                {
                    "type": "frame",
                    "ipc_version": 3,
                    "seq": 1,
                    "width": 4,
                    "height": 4,
                    "fmt": "rgb24",
                    "hwnd": 100,
                    "copy_ms": 1.2,
                    "hash_ms": 0.3,
                    "downscale_ms": 2.4,
                    "used_warp": False,
                    "active_tiles": 40,
                },
                rgb1,
            ),
            encode_wgc_packet(
                {
                    "type": "event",
                    "ipc_version": 3,
                    "ev": "frame_unchanged",
                    "seq": 2,
                    "copy_ms": 0.9,
                    "hash_ms": 0.25,
                    "used_warp": False,
                    "active_tiles": 0,
                }
            ),
            encode_wgc_packet(
                {
                    "type": "event",
                    "ipc_version": 3,
                    "ev": "frame_unchanged",
                    "seq": 3,
                    "copy_ms": 1.0,
                    "hash_ms": 0.2,
                    "used_warp": False,
                    "active_tiles": 0,
                }
            ),
            encode_wgc_packet(
                {
                    "type": "frame",
                    "ipc_version": 3,
                    "seq": 4,
                    "width": 4,
                    "height": 4,
                    "fmt": "rgb24",
                    "hwnd": 100,
                    "copy_ms": 1.3,
                    "hash_ms": 0.28,
                    "downscale_ms": 2.1,
                    "used_warp": False,
                    "active_tiles": 12,
                },
                rgb2,
            ),
        ]
        proc = _FakeProc(pkts)
        buf = LatestFrameBuffer(max_frames=2)
        backend = WgcBridgeBackend(
            bridge_exe="fake_bridge.exe",
            buffer=buf,
            changed_only=True,
            heartbeat_ms=2000,
            change_threshold=0.03,
        )
        with (
            mock.patch("os.path.isfile", return_value=True),
            mock.patch("local_agent.live_capture._inspect_hwnd_meta", return_value=(True, "Demo", "python.exe", (0, 0, 4, 4), False)),
            mock.patch("subprocess.Popen", return_value=proc),
        ):
            self.assertTrue(backend.start(CaptureTarget(kind="window", hwnd=100, expected_proc="python.exe"), fps=10.0))
            time.sleep(0.18)
            st = backend.stats()
            # Unchanged events MUST NOT overwrite or push blank frames into LatestFrameBuffer.
            self.assertEqual(buf.captured_count, 2)
            latest = buf.pop_latest(max_age_ms=5000.0)
            self.assertIsNotNone(latest)
            self.assertEqual(latest.seq, 4)
            latest.release()
            backend.stop()

        start_cmd = next(c for c in proc.stdin.lines if c.get("cmd") == "start")
        self.assertTrue(start_cmd.get("changed_only"))
        self.assertEqual(start_cmd.get("heartbeat_ms"), 2000)
        self.assertAlmostEqual(start_cmd.get("change_threshold"), 0.03, places=4)
        self.assertEqual(st["ipc_version"], 3)
        self.assertEqual(st["native_frames_received"], 2)
        self.assertEqual(st["unchanged_skipped"], 2)
        self.assertFalse(st["used_warp"])
        self.assertGreater(st["native_copy_p50_ms"], 0.0)
        self.assertGreater(st["native_hash_p50_ms"], 0.0)
        self.assertGreater(st["native_downscale_p50_ms"], 0.0)

    def test_enable_input_opt_in_and_release_on_stop(self) -> None:
        from local_agent.live_watcher import LiveVisionDaemon
        from local_agent.native_input import make_policy_token

        spawn_argvs: list[list[str]] = []

        def fake_popen(argv, **_kw):
            spawn_argvs.append(list(argv))
            return _FakeProc([])

        buf = LatestFrameBuffer(max_frames=2)
        cap_only = WgcBridgeBackend(bridge_exe="fake_bridge.exe", buffer=buf)
        self.assertIsNone(cap_only.input_client)
        with (
            mock.patch("os.path.isfile", return_value=True),
            mock.patch("local_agent.live_capture._inspect_hwnd_meta", return_value=(True, "Demo", "python.exe", (0, 0, 4, 4), False)),
            mock.patch("subprocess.Popen", side_effect=fake_popen),
        ):
            self.assertTrue(cap_only.start(CaptureTarget(kind="window", hwnd=100, expected_proc="python.exe"), fps=10.0))
            self.assertFalse(cap_only.stats()["input_enabled"])
            cap_only.stop()
        self.assertEqual(spawn_argvs[-1], ["fake_bridge.exe"])

        last_proc: list[_FakeProc] = []

        def fake_popen_in(argv, **_kw):
            spawn_argvs.append(list(argv))
            p = _FakeProc([])
            last_proc.append(p)
            return p

        inp_be = WgcBridgeBackend(bridge_exe="fake_bridge.exe", buffer=buf, enable_input=True)
        self.assertIsNotNone(inp_be.input_client)
        with (
            mock.patch("os.path.isfile", return_value=True),
            mock.patch("local_agent.live_capture._inspect_hwnd_meta", return_value=(True, "Demo", "python.exe", (0, 0, 4, 4), False)),
            mock.patch("subprocess.Popen", side_effect=fake_popen_in),
        ):
            self.assertTrue(inp_be.start(CaptureTarget(kind="window", hwnd=100, expected_proc="python.exe"), fps=10.0))
            self.assertTrue(inp_be.stats()["input_enabled"])
            res = inp_be.input_client.submit("move", {"x": 10, "y": 20}, policy_token=make_policy_token(action="move"))
            self.assertTrue(res["ok"])
            inp_be.stop()
        self.assertEqual(spawn_argvs[-1], ["fake_bridge.exe", "--enable-input"])
        cmds = [c.get("cmd") for c in last_proc[-1].stdin.lines]
        self.assertIn("input", cmds)
        self.assertIn("release_all", cmds)

        # LiveVisionDaemon forwards AWGC v3 flags to WgcBridgeBackend cleanly.
        daemon = LiveVisionDaemon(changed_only=True, heartbeat_ms=1500, change_threshold=0.05)
        with mock.patch("local_agent.live_capture.default_wgc_bridge_exe", return_value="fake_bridge.exe"):
            built = daemon._build_backend(buf, CaptureTarget(kind="window", hwnd=100))
        self.assertTrue(built._changed_only)
        self.assertEqual(built._heartbeat_ms, 1500)
        self.assertAlmostEqual(built._change_threshold, 0.05, places=4)


if __name__ == "__main__":
    unittest.main()
