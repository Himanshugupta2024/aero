"""Targeted unit tests for Aero 3.0 Phase 8.4:
Timer/poll-driven cached heartbeat semantics, IPC efficiency telemetry,
and sensitive-window / KillSwitch / cloud-guard safety during idle heartbeats.
"""

from __future__ import annotations

import io
import time
import unittest
from PIL import Image

from local_agent import live_capture, live_vision, live_watcher
from local_agent.frame_change_gate import ChangeGate, GateConfig


class _FakeKillSwitch:
    def __init__(self, stopped: bool = False) -> None:
        self.stopped = stopped


def _img(rgb: tuple[int, int, int] = (20, 40, 60)) -> Image.Image:
    return Image.new("RGB", (320, 180), rgb)


def _frame(seq: int, ts_mono: float, *, hwnd: int = 101, title: str = "Notes - Notepad", proc: str = "notepad.exe") -> live_capture.CapturedFrame:
    im = _img()
    return live_capture.CapturedFrame(
        seq=seq, ts_mono=ts_mono, ts_wall=time.time(),
        width=im.width, height=im.height, hwnd=hwnd, proc=proc, title=title,
        image=im, size_bytes=im.width * im.height * 3, arrival_latency_ms=2.0,
    )


class TestPhase84HeartbeatAndIpc(unittest.TestCase):
    def test_01_cached_heartbeat_fires_without_new_frame_and_preserves_timestamps(self) -> None:
        buf = live_capture.LatestFrameBuffer(max_frames=2)
        uia_calls = 0

        def _uia(_h: int):
            nonlocal uia_calls
            uia_calls += 1
            return {"ok": True, "text": "initial ui"}

        pipe = live_vision.LiveVisionPipeline(
            buf,
            live_capture.CaptureTarget(kind="window", hwnd=101, expected_proc="notepad.exe"),
            tuning=live_vision.VisionTuning(heartbeat_interval_s=4.0),
            uia_probe_fn=_uia,
            pressure_fn=lambda: {"level": "normal"},
            hwnd_check_fn=lambda _h: (True, "Notes - Notepad", "notepad.exe", (0, 0, 320, 180), False),
            measurement_mode="simulated",
        )
        # Initial frame captured at t=100.0
        buf.push(_frame(1, 100.0))
        ev0 = pipe.step(now_mono=100.05)
        self.assertIsNotNone(ev0)
        assert ev0 is not None
        self.assertEqual(ev0.gate_reason, "initial_frame")
        self.assertFalse(ev0.is_cached_heartbeat)
        self.assertEqual(ev0.capture_ts_mono, 100.0)
        self.assertEqual(uia_calls, 1)

        # No new frames at t=102.0 -> no heartbeat yet.
        self.assertIsNone(pipe.step(now_mono=102.0))

        # No new frames at t=104.2 -> cached heartbeat fires ONCE with preserved capture_ts_mono & seq!
        hb1 = pipe.step(now_mono=104.2)
        self.assertIsNotNone(hb1)
        assert hb1 is not None
        self.assertEqual(hb1.gate_reason, "heartbeat")
        self.assertEqual(hb1.source, "heartbeat")
        self.assertTrue(hb1.is_cached_heartbeat)
        self.assertEqual(hb1.seq, 1)
        self.assertEqual(hb1.capture_ts_mono, 100.0)
        self.assertEqual(hb1.delivery_ts_mono, 104.2)
        self.assertGreater(hb1.frame_delivery_latency_ms, 4000.0)
        self.assertEqual(uia_calls, 1)  # Does NOT fabricate new UIA/OCR read!

        # Polling immediately again at t=104.3 must NOT emit duplicate heartbeat.
        self.assertIsNone(pipe.step(now_mono=104.3))

        # Next interval t=108.3 emits heartbeat #2.
        hb2 = pipe.step(now_mono=108.3)
        self.assertIsNotNone(hb2)
        assert hb2 is not None
        self.assertEqual(hb2.seq, 1)
        self.assertEqual(pipe.snapshot_metrics()["heartbeat_from_cache"], 2)
        self.assertEqual(pipe.snapshot_metrics()["perception_consumer_callbacks"], 3)

    def test_02_heartbeat_blocks_when_live_window_turns_sensitive(self) -> None:
        buf = live_capture.LatestFrameBuffer(max_frames=2)
        live_title = {"t": "Notes - Notepad", "p": "notepad.exe"}
        pipe = live_vision.LiveVisionPipeline(
            buf,
            live_capture.CaptureTarget(kind="window", hwnd=101, expected_proc="notepad.exe"),
            tuning=live_vision.VisionTuning(heartbeat_interval_s=3.0),
            pressure_fn=lambda: {"level": "normal"},
            hwnd_check_fn=lambda _h: (True, live_title["t"], live_title["p"], (0, 0, 320, 180), False),
            measurement_mode="simulated",
        )
        buf.push(_frame(1, 10.0))
        pipe.step(now_mono=10.05)

        # Window becomes a password vault while idle.
        live_title["t"] = "1Password - Vault"
        live_title["p"] = "1password.exe"
        ev = pipe.step(now_mono=13.5)
        self.assertIsNotNone(ev)
        assert ev is not None
        self.assertEqual(ev.source, "blocked_sensitive")
        self.assertEqual(ev.gate_reason, "sensitive_blocked")
        # Metadata cache purged -> subsequent polls return None.
        self.assertIsNone(pipe.step(now_mono=18.0))

    def test_03_heartbeat_respects_killswitch_and_critical_pressure(self) -> None:
        buf = live_capture.LatestFrameBuffer(max_frames=2)
        lvl = {"v": "normal"}
        pipe = live_vision.LiveVisionPipeline(
            buf,
            tuning=live_vision.VisionTuning(heartbeat_interval_s=3.0),
            pressure_fn=lambda: {"level": lvl["v"]},
            measurement_mode="simulated",
        )
        buf.push(_frame(1, 50.0))
        pipe.step(now_mono=50.05)

        lvl["v"] = "critical"
        self.assertIsNone(pipe.step(now_mono=54.0))

        lvl["v"] = "normal"
        ks = _FakeKillSwitch(stopped=True)
        self.assertIsNone(pipe.step(killswitch=ks, now_mono=55.0))
        # KillSwitch cleared cached metadata too.
        ks.stopped = False
        self.assertIsNone(pipe.step(now_mono=60.0))

    def test_04_watcher_never_uploads_cached_heartbeat_to_cloud(self) -> None:
        class _SpyProvider:
            def __init__(self) -> None:
                self.sent = 0

            def status(self) -> dict[str, object]:
                return {"provider": "spy"}

            def send_frame(self, *_a, **_k):
                self.sent += 1

        prov = _SpyProvider()
        d = live_watcher.LiveVisionDaemon(live_provider=prov)
        d._config.cloud_sharing = True  # noqa: SLF001
        ev_hb = live_vision.ChangeEvent(
            seq=1, ts_mono=10.0, hwnd=1, proc="notepad.exe", title="Notes",
            change_score=0.0, roi_box=None, source="heartbeat",
            gate_reason="heartbeat", is_cached_heartbeat=True,
        )
        d._forward_live_frame_if_needed(ev_hb, _img())  # noqa: SLF001
        self.assertEqual(prov.sent, 0)

    def test_05_ipc_telemetry_counts_header_payload_and_native_seq(self) -> None:
        pkt1 = live_capture.encode_wgc_packet({"type": "event", "ev": "ready", "detail": "wgc_supported=true"}, b"")
        payload = b"\x11\x22\x33" * 16  # 4x4 rgb24
        pkt2 = live_capture.encode_wgc_packet(
            {"type": "frame", "seq": 5, "width": 4, "height": 4, "fmt": "rgb24", "hwnd": 0, "dropped_native": 2},
            payload,
        )

        class _FakeProc:
            def __init__(self, data: bytes) -> None:
                self.stdout = io.BytesIO(data)
                self.stdin = io.BytesIO()
                self.stderr = io.BytesIO()

            def poll(self):
                return 0

        be = live_capture.WgcBridgeBackend(bridge_exe="dummy.exe")
        be._proc = _FakeProc(pkt1 + pkt2)  # noqa: SLF001
        be._started_mono = time.monotonic() - 1.0  # noqa: SLF001
        be._target = live_capture.CaptureTarget(kind="window", hwnd=0)  # noqa: SLF001
        be._reader_loop()  # noqa: SLF001

        st = be.stats()
        self.assertEqual(st["ipc_packets_received"], 2)
        self.assertEqual(st["ipc_payload_bytes"], len(payload))
        self.assertGreater(st["ipc_header_bytes"], 24)
        self.assertEqual(st["ipc_bytes_received"], st["ipc_header_bytes"] + len(payload))
        self.assertEqual(st["native_frames_sent"], 5)
        self.assertEqual(st["native_frames_received"], 1)
        self.assertEqual(st["native_frames_dropped"], 2)
        self.assertGreaterEqual(st["ipc_mb_per_s"], 0.0)

    def test_06_gate_emit_heartbeat_does_not_advance_seq(self) -> None:
        gate = ChangeGate(GateConfig(heartbeat_interval_s=3.0))
        d0 = gate.evaluate(seq=7, ts_mono=1.0, image=_img(), width=320, height=180, hwnd=1, proc="a.exe", title="A", now_mono=1.0)
        self.assertTrue(d0.accepted)
        hb = gate.emit_heartbeat(now_mono=4.2)
        self.assertIsNotNone(hb)
        assert hb is not None
        self.assertEqual(hb.reason, "heartbeat")
        # seq=7 still rejected as out_of_order, seq=8 accepted.
        d_dup = gate.evaluate(seq=7, ts_mono=4.5, image=_img(), width=320, height=180, hwnd=1, proc="a.exe", title="A", now_mono=4.5)
        self.assertEqual(d_dup.reason, "out_of_order")
        d_ok = gate.evaluate(seq=8, ts_mono=4.6, image=_img(), width=320, height=180, hwnd=1, proc="a.exe", title="A", now_mono=4.6)
        self.assertNotEqual(d_ok.reason, "out_of_order")


if __name__ == "__main__":
    unittest.main()
