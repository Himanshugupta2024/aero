"""Synthetic offline unit tests for Aero 3.0 Phase 8.3:
Continuous Changed-Frame Streaming Engine (Freefall-inspired ChangeGate).

Covers all 16 required scenarios strictly with synthetic PIL frames,
fake clocks, and mock probes (zero live real-desktop capture, zero cloud/disk).
"""

from __future__ import annotations

import time
import unittest
from PIL import Image, ImageDraw

from local_agent import live_capture, live_vision
from local_agent.frame_change_gate import ChangeGate, GateConfig, downscale_for_ai


def _base_img(bg: tuple[int, int, int] = (24, 28, 36), size: tuple[int, int] = (320, 180)) -> Image.Image:
    return Image.new("RGB", size, bg)


def _with_rect(
    box: tuple[int, int, int, int],
    color: tuple[int, int, int],
    bg: tuple[int, int, int] = (24, 28, 36),
    size: tuple[int, int] = (320, 180),
) -> Image.Image:
    img = _base_img(bg, size)
    ImageDraw.Draw(img).rectangle(box, fill=color)
    return img


def _frame(
    seq: int,
    img: Image.Image,
    *,
    ts_mono: float = 100.0,
    hwnd: int = 101,
    proc: str = "notepad.exe",
    title: str = "Notes - Notepad",
) -> live_capture.CapturedFrame:
    return live_capture.CapturedFrame(
        seq=seq,
        ts_mono=ts_mono,
        ts_wall=time.time(),
        width=img.width,
        height=img.height,
        hwnd=hwnd,
        proc=proc,
        title=title,
        image=img,
        size_bytes=img.width * img.height * 3,
        arrival_latency_ms=2.0,
    )


class TestPhase83Streaming(unittest.TestCase):
    # 1. Initial frame accepted.
    def test_01_initial_frame_accepted(self) -> None:
        gate = ChangeGate()
        d = gate.evaluate(seq=1, ts_mono=10.0, image=_base_img(), width=320, height=180, hwnd=1, proc="app.exe", title="App", now_mono=10.05)
        self.assertTrue(d.accepted)
        self.assertEqual(d.reason, "initial_frame")
        self.assertTrue(d.baseline_reset)

    # 2. Identical frames suppressed.
    def test_02_identical_frames_suppressed(self) -> None:
        gate = ChangeGate()
        img = _base_img()
        self.assertTrue(gate.evaluate(seq=1, ts_mono=10.0, image=img, width=320, height=180, hwnd=1, proc="app.exe", title="App", now_mono=10.0).accepted)
        for s in range(2, 6):
            d = gate.evaluate(seq=s, ts_mono=10.0 + s * 0.2, image=img, width=320, height=180, hwnd=1, proc="app.exe", title="App", now_mono=10.0 + s * 0.2)
            self.assertFalse(d.accepted)
            self.assertEqual(d.reason, "duplicate_suppressed")
        self.assertEqual(gate.snapshot_metrics()["change_gate_suppressed"], 4)

    # 3. Small noise / blinking caret suppressed.
    def test_03_small_noise_changes_suppressed(self) -> None:
        gate = ChangeGate()
        base = _base_img()
        gate.evaluate(seq=1, ts_mono=10.0, image=base, width=320, height=180, hwnd=1, proc="app.exe", title="App", now_mono=10.0)
        # 2x6 pixel blinking caret in one corner (<0.8% total, 0 active tiles)
        caret = _with_rect((20, 20, 22, 26), (255, 255, 255))
        d = gate.evaluate(seq=2, ts_mono=11.5, image=caret, width=320, height=180, hwnd=1, proc="app.exe", title="App", now_mono=11.5)
        self.assertFalse(d.accepted)
        self.assertIn(d.reason, {"noise_suppressed", "duplicate_suppressed"})

    # 4. Significant visual changes accepted.
    def test_04_significant_visual_change_accepted(self) -> None:
        gate = ChangeGate()
        gate.evaluate(seq=1, ts_mono=10.0, image=_base_img(), width=320, height=180, hwnd=1, proc="app.exe", title="App", now_mono=10.0)
        changed = _with_rect((0, 0, 320, 180), (220, 220, 240))
        d = gate.evaluate(seq=2, ts_mono=11.2, image=changed, width=320, height=180, hwnd=1, proc="app.exe", title="App", now_mono=11.2)
        self.assertTrue(d.accepted)
        self.assertIn(d.reason, {"visual_change", "major_layout_change"})
        self.assertGreater(d.change_score, 0.3)

    # 5. Small localized text/region change detected via tile ratio.
    def test_05_small_text_region_change_detected(self) -> None:
        gate = ChangeGate(GateConfig(change_threshold=0.05, region_threshold=0.025))
        gate.evaluate(seq=1, ts_mono=10.0, image=_base_img(), width=320, height=180, hwnd=1, proc="app.exe", title="App", now_mono=10.0)
        # Single localized banner (40x36 px ~2.5% total image, fills 1 full tile -> active_tiles >= 1).
        local = _with_rect((0, 0, 42, 38), (240, 240, 240))
        d = gate.evaluate(seq=2, ts_mono=11.5, image=local, width=320, height=180, hwnd=1, proc="app.exe", title="App", now_mono=11.5)
        self.assertTrue(d.accepted)
        self.assertEqual(d.reason, "visual_change")
        self.assertGreaterEqual(d.region_change_ratio, 0.025)
        self.assertGreaterEqual(d.active_tiles, 1)

    # 6. Heartbeat accepted after configured interval.
    def test_06_heartbeat_accepted_after_interval(self) -> None:
        gate = ChangeGate(GateConfig(heartbeat_interval_s=4.0))
        img = _base_img()
        gate.evaluate(seq=1, ts_mono=10.0, image=img, width=320, height=180, hwnd=1, proc="app.exe", title="App", now_mono=10.0)
        d_early = gate.evaluate(seq=2, ts_mono=12.0, image=img, width=320, height=180, hwnd=1, proc="app.exe", title="App", now_mono=12.0)
        self.assertFalse(d_early.accepted)
        d_hb = gate.evaluate(seq=3, ts_mono=14.1, image=img, width=320, height=180, hwnd=1, proc="app.exe", title="App", now_mono=14.1)
        self.assertTrue(d_hb.accepted)
        self.assertEqual(d_hb.reason, "heartbeat")
        self.assertEqual(gate.snapshot_metrics()["heartbeat_frames"], 1)

    # 7. Post-action frame forced even on identical image.
    def test_07_post_action_frame_forced(self) -> None:
        gate = ChangeGate()
        img = _base_img()
        gate.evaluate(seq=1, ts_mono=10.0, image=img, width=320, height=180, hwnd=1, proc="app.exe", title="App", now_mono=10.0)
        gate.request_post_action()
        d = gate.evaluate(seq=2, ts_mono=10.1, image=img, width=320, height=180, hwnd=1, proc="app.exe", title="App", now_mono=10.1)
        self.assertTrue(d.accepted)
        self.assertEqual(d.reason, "post_action")
        # One-shot flag must clear afterwards.
        d_next = gate.evaluate(seq=3, ts_mono=10.2, image=img, width=320, height=180, hwnd=1, proc="app.exe", title="App", now_mono=10.2)
        self.assertFalse(d_next.accepted)

    # 8. Window switch detected.
    def test_08_window_switch_detected(self) -> None:
        gate = ChangeGate()
        img = _base_img()
        gate.evaluate(seq=1, ts_mono=10.0, image=img, width=320, height=180, hwnd=101, proc="notepad.exe", title="A", now_mono=10.0)
        d = gate.evaluate(seq=2, ts_mono=10.2, image=img, width=320, height=180, hwnd=202, proc="chrome.exe", title="B", now_mono=10.2)
        self.assertTrue(d.accepted)
        self.assertEqual(d.reason, "window_change")
        self.assertTrue(d.baseline_reset)

    # 9. UIA event triggers observation without major pixel change.
    def test_09_uia_event_triggers_observation(self) -> None:
        gate = ChangeGate()
        img = _base_img()
        gate.evaluate(seq=1, ts_mono=10.0, image=img, width=320, height=180, hwnd=1, proc="app.exe", title="App", now_mono=10.0)
        gate.notify_uia_change("button_enabled")
        d = gate.evaluate(seq=2, ts_mono=10.2, image=img, width=320, height=180, hwnd=1, proc="app.exe", title="App", now_mono=10.2)
        self.assertTrue(d.accepted)
        self.assertEqual(d.reason, "uia_change")
        self.assertEqual(gate.snapshot_metrics()["uia_triggered_frames"], 1)

    # 10. Resize resets comparison baseline.
    def test_10_resize_resets_comparison_baseline(self) -> None:
        gate = ChangeGate()
        gate.evaluate(seq=1, ts_mono=10.0, image=_base_img(size=(320, 180)), width=320, height=180, hwnd=1, proc="app.exe", title="App", now_mono=10.0)
        d = gate.evaluate(seq=2, ts_mono=10.3, image=_base_img(size=(640, 360)), width=640, height=360, hwnd=1, proc="app.exe", title="App", now_mono=10.3)
        self.assertTrue(d.accepted)
        self.assertTrue(d.baseline_reset)
        self.assertEqual(d.reason, "major_layout_change")
        self.assertEqual(gate.snapshot_metrics()["resize_resets"], 1)

    # 11. Out-of-order frame rejected (both ChangeGate and LatestFrameBuffer).
    def test_11_out_of_order_frame_rejected(self) -> None:
        gate = ChangeGate()
        gate.evaluate(seq=5, ts_mono=10.0, image=_base_img(), width=320, height=180, hwnd=1, proc="app.exe", title="App", now_mono=10.0)
        d = gate.evaluate(seq=4, ts_mono=10.1, image=_with_rect((0, 0, 320, 180), (255, 0, 0)), width=320, height=180, hwnd=1, proc="app.exe", title="App", now_mono=10.1)
        self.assertFalse(d.accepted)
        self.assertEqual(d.reason, "out_of_order")

        buf = live_capture.LatestFrameBuffer(max_frames=2)
        self.assertTrue(buf.push(_frame(10, _base_img(), ts_mono=10.0)))
        self.assertFalse(buf.push(_frame(9, _base_img(), ts_mono=10.1)))
        self.assertEqual(buf.stats()["out_of_order_count"], 1)

    # 12. Stale frame discarded.
    def test_12_stale_frame_discarded(self) -> None:
        gate = ChangeGate(GateConfig(max_frame_age_ms=500.0))
        d = gate.evaluate(seq=1, ts_mono=10.0, image=_base_img(), width=320, height=180, hwnd=1, proc="app.exe", title="App", now_mono=11.0)
        self.assertFalse(d.accepted)
        self.assertEqual(d.reason, "stale_frame")
        self.assertEqual(gate.snapshot_metrics()["gate_stale_discarded"], 1)

    # 13. Sensitive transition purges queued frames.
    def test_13_sensitive_transition_purges_queued_frames(self) -> None:
        buf = live_capture.LatestFrameBuffer(max_frames=2)
        pipe = live_vision.LiveVisionPipeline(
            buf,
            pressure_fn=lambda: {"level": "normal"},
            uia_probe_fn=lambda _h: {"ok": True, "text": "must not leak"},
            measurement_mode="simulated",
        )
        # Queue older benign frame + newer sensitive frame.
        buf.push(_frame(1, _base_img(), ts_mono=100.0, title="Notes - Notepad"))
        buf.push(_frame(2, _base_img(), ts_mono=100.1, title="Bitwarden Password Vault"))
        ev = pipe.step(now_mono=100.2)
        self.assertIsNotNone(ev)
        assert ev is not None
        self.assertEqual(ev.source, "blocked_sensitive")
        self.assertEqual(ev.gate_reason, "sensitive_blocked")
        self.assertEqual(buf.stats()["buffered"], 0)
        self.assertEqual(ev.fenced_text, "")

    # 14. Critical resource state pauses perception.
    def test_14_critical_resource_state_pauses_perception(self) -> None:
        buf = live_capture.LatestFrameBuffer(max_frames=2)
        uia_calls = 0

        def _uia(_h: int):
            nonlocal uia_calls
            uia_calls += 1
            return {"ok": True, "text": "hi"}

        pipe = live_vision.LiveVisionPipeline(
            buf,
            pressure_fn=lambda: {"level": "critical"},
            uia_probe_fn=_uia,
            measurement_mode="simulated",
        )
        buf.push(_frame(1, _base_img(), ts_mono=100.0))
        ev = pipe.step(now_mono=100.05)
        self.assertIsNotNone(ev)
        assert ev is not None
        self.assertEqual(ev.source, "paused_critical")
        self.assertEqual(ev.gate_reason, "resource_paused")
        self.assertEqual(uia_calls, 0)
        self.assertEqual(live_vision.choose_adaptive_rates({"level": "constrained"})["max_image_edge"], 960)
        self.assertEqual(live_vision.choose_adaptive_rates({"level": "normal"})["max_image_edge"], 1280)

    # 15. Slow AI consumer does not grow frame queue & separates overwrite vs suppressed counts.
    def test_15_slow_consumer_does_not_grow_frame_queue(self) -> None:
        buf = live_capture.LatestFrameBuffer(max_frames=2)
        for i in range(1, 51):
            buf.push(_frame(i, _base_img(), ts_mono=100.0 + i * 0.01))
        st = buf.stats()
        self.assertEqual(st["buffered"], 2)
        self.assertEqual(st["buffer_overwrites"], 48)
        self.assertEqual(st["suppressed_count"], 0)
        latest = buf.pop_latest(max_age_ms=2000.0, now_mono=100.6)
        self.assertIsNotNone(latest)
        assert latest is not None
        self.assertEqual(latest.seq, 50)
        latest.release()
        st2 = buf.stats()
        self.assertEqual(st2["suppressed_count"], 1)
        self.assertEqual(st2["dropped_count"], 49)

        # deliver_only=True suppresses unchanged frame cleanly before perception consumer.
        pipe = live_vision.LiveVisionPipeline(
            buf,
            pressure_fn=lambda: {"level": "normal"},
            measurement_mode="simulated",
        )
        buf.push(_frame(51, _base_img(), ts_mono=101.0))
        ev1 = pipe.step(deliver_only=True, now_mono=101.05)
        self.assertIsNotNone(ev1)
        assert ev1 is not None
        self.assertEqual(ev1.gate_reason, "initial_frame")
        buf.push(_frame(52, _base_img(), ts_mono=101.5))
        self.assertIsNone(pipe.step(deliver_only=True, now_mono=101.55))

        # Downscale helper caps long edge at 1280 without touching smaller images.
        small = _base_img(size=(640, 360))
        self.assertIs(downscale_for_ai(small, max_edge=1280), small)
        big = _base_img(size=(2560, 1440))
        resized = downscale_for_ai(big, max_edge=1280)
        self.assertEqual(resized.size, (1280, 720))

    # 16. Stop/start resets session-specific statistics.
    def test_16_stop_start_resets_session_statistics(self) -> None:
        buf = live_capture.LatestFrameBuffer(max_frames=2)
        for i in range(1, 5):
            buf.push(_frame(i, _base_img(), ts_mono=100.0))
        pipe = live_vision.LiveVisionPipeline(buf, pressure_fn=lambda: {"level": "normal"}, measurement_mode="simulated")
        pipe.step(now_mono=100.05)
        self.assertGreater(buf.stats()["captured_count"], 0)
        self.assertGreater(pipe.snapshot_metrics()["change_gate_accepted"], 0)

        buf.reset_stats()
        pipe.reset_state()
        st_buf = buf.stats()
        st_pipe = pipe.snapshot_metrics()
        self.assertEqual(st_buf["captured_count"], 0)
        self.assertEqual(st_buf["buffer_overwrites"], 0)
        self.assertEqual(st_buf["suppressed_count"], 0)
        self.assertEqual(st_buf["out_of_order_count"], 0)
        self.assertEqual(st_buf["last_seq"], 0)
        self.assertEqual(st_pipe["change_gate_accepted"], 0)
        self.assertEqual(st_pipe["change_gate_suppressed"], 0)

        # Verify all 15 required telemetry keys exist in snapshot_metrics().
        for key in (
            "native_frames_received",
            "native_frames_dropped",
            "change_gate_accepted",
            "change_gate_suppressed",
            "heartbeat_frames",
            "post_action_frames",
            "uia_triggered_frames",
            "stale_frames_discarded",
            "buffer_overwrites",
            "frame_change_score",
            "capture_fps",
            "perception_delivery_fps",
            "change_gate_processing_ms",
            "frame_delivery_latency_ms",
            "perception_inference_latency_ms",
        ):
            self.assertIn(key, st_pipe, msg=f"Missing metric: {key}")


if __name__ == "__main__":
    unittest.main()
