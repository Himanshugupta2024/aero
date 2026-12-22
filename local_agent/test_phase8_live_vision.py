"""Phase 8 tests: Continuous Live Desktop Perception (local-only, zero disk/cloud side effects)."""

from __future__ import annotations

import threading
import time
import unittest
from unittest import mock

from PIL import Image

from local_agent import desktop_state, live_capture, live_vision, live_vision_provider, overlay


class _FakeKillSwitch:
    def __init__(self, stopped: bool = False) -> None:
        self.stopped = stopped


def _solid(rgb: tuple[int, int, int], size: tuple[int, int] = (128, 72)) -> Image.Image:
    return Image.new("RGB", size, rgb)


def _frame(seq: int, img: Image.Image, *, title: str = "Notepad - Test", hwnd: int = 1001, proc: str = "notepad.exe", ts_mono: float | None = None, arrival_ms: float = 5.0) -> live_capture.CapturedFrame:
    t = time.monotonic() if ts_mono is None else ts_mono
    return live_capture.CapturedFrame(
        seq=seq, ts_mono=t, ts_wall=time.time(), width=img.width, height=img.height,
        hwnd=hwnd, proc=proc, title=title, image=img, size_bytes=img.width * img.height * 3,
        arrival_latency_ms=arrival_ms,
    )


class TestPhase8LiveVision(unittest.TestCase):
    def test_01_bounded_buffer_stress_latency_and_dropped_frames(self) -> None:
        buf = live_capture.LatestFrameBuffer(max_frames=2)
        for i in range(1, 201):
            buf.push(_frame(i, _solid((i % 255, 10, 20)), arrival_ms=4.0 + (i % 5)))
        st = buf.stats()
        self.assertEqual(st["buffered"], 2)
        self.assertEqual(st["captured_count"], 200)
        self.assertEqual(st["dropped_count"], 198)
        self.assertGreater(st["frame_arrival_p50_ms"], 0.0)
        self.assertGreaterEqual(st["frame_arrival_p95_ms"], st["frame_arrival_p50_ms"])
        latest = buf.pop_latest(max_age_ms=2000.0)
        self.assertIsNotNone(latest)
        assert latest is not None
        self.assertEqual(latest.seq, 200)
        latest.release()
        self.assertIsNone(latest.image)

    def test_02_stale_frame_rejection(self) -> None:
        buf = live_capture.LatestFrameBuffer(max_frames=2)
        buf.push(_frame(1, _solid((10, 20, 30)), ts_mono=10.0))
        self.assertIsNone(buf.pop_latest(max_age_ms=500.0, now_mono=11.0))
        self.assertEqual(buf.stats()["stale_dropped_count"], 1)

    def test_03_resource_backpressure_and_critical_ai_pause(self) -> None:
        buf = live_capture.LatestFrameBuffer(max_frames=2)
        pipe = live_vision.LiveVisionPipeline(
            buf,
            live_capture.CaptureTarget(kind="window", hwnd=1001, expected_proc="notepad.exe"),
            pressure_fn=lambda: {"level": "critical"},
            uia_probe_fn=lambda _h: {"ok": True, "text": "should not run"},
            measurement_mode="simulated",
        )
        buf.push(_frame(1, _solid((0, 0, 0))))
        ev = pipe.step(force_perceive=True)
        self.assertIsNotNone(ev)
        assert ev is not None
        self.assertEqual(ev.source, "paused_critical")
        self.assertEqual(pipe.snapshot_metrics()["ai_ticks"], 0)
        self.assertEqual(pipe.snapshot_metrics()["max_frames"], 1)
        self.assertEqual(live_vision.choose_adaptive_rates({"level": "constrained"}, active_task=True)["ai_fps"], 1.0)
        self.assertEqual(live_vision.choose_adaptive_rates({"level": "normal"}, active_task=True)["ai_fps"], 3.0)

    def test_04_sensitive_window_blocks_before_capture_and_cloud(self) -> None:
        sess = live_capture.LiveCaptureSession(backend=live_capture.MssCaptureBackend())
        res = sess.start(live_capture.CaptureTarget(kind="window", hwnd=99, expected_title_substr="Bitwarden Password Vault"))
        self.assertFalse(res["ok"])
        self.assertEqual(res["state"], "blocked_sensitive")

        buf = live_capture.LatestFrameBuffer(max_frames=2)
        uia_calls = {"n": 0}
        pipe = live_vision.LiveVisionPipeline(
            buf,
            pressure_fn=lambda: {"level": "normal"},
            uia_probe_fn=lambda _h: (uia_calls.__setitem__("n", uia_calls["n"] + 1) or {"ok": True, "text": "secret"}),
            measurement_mode="simulated",
        )
        buf.push(_frame(1, _solid((255, 255, 255)), title="HDFC NetBanking - Login OTP"))
        ev = pipe.step(force_perceive=True)
        self.assertIsNotNone(ev)
        assert ev is not None
        self.assertEqual(ev.source, "blocked_sensitive")
        self.assertEqual(uia_calls["n"], 0)
        self.assertEqual(ev.fenced_text, "")

    def test_05_change_detection_roi_uia_first_ocr_fallback_and_popup(self) -> None:
        buf = live_capture.LatestFrameBuffer(max_frames=2)
        ocr_hits = {"n": 0}
        pipe = live_vision.LiveVisionPipeline(
            buf,
            live_capture.CaptureTarget(kind="window", hwnd=1001, expected_proc="notepad.exe"),
            pressure_fn=lambda: {"level": "normal"},
            uia_probe_fn=lambda _h: {"ok": False, "text": ""},
            ocr_fn=lambda: (ocr_hits.__setitem__("n", ocr_hits["n"] + 1) or {"ok": True, "text": "Error: permission denied"}),
            measurement_mode="simulated",
        )
        # First frame triggers change=1.0 -> OCR fallback + popup cue + untrusted fence.
        buf.push(_frame(1, _solid((0, 0, 0)), ts_mono=100.0))
        ev1 = pipe.step(now_mono=100.0)
        self.assertIsNotNone(ev1)
        assert ev1 is not None
        self.assertEqual(ev1.source, "ocr")
        self.assertTrue(ev1.popup_detected)
        self.assertIn("UNTRUSTED", ev1.fenced_text)
        # Identical second frame throttles AI/OCR completely (0 extra OCR calls).
        buf.push(_frame(2, _solid((0, 0, 0)), ts_mono=102.0))
        ev2 = pipe.step(now_mono=102.0)
        self.assertIsNotNone(ev2)
        assert ev2 is not None
        self.assertEqual(ev2.source, "none")
        self.assertEqual(ev2.change_score, 0.0)
        self.assertEqual(ocr_hits["n"], 1)

    def test_06_window_mismatch_killswitch_and_teardown(self) -> None:
        buf = live_capture.LatestFrameBuffer(max_frames=2)
        pipe = live_vision.LiveVisionPipeline(
            buf,
            live_capture.CaptureTarget(kind="window", hwnd=1001, expected_proc="notepad.exe"),
            pressure_fn=lambda: {"level": "normal"},
            measurement_mode="simulated",
        )
        buf.push(_frame(1, _solid((5, 5, 5)), hwnd=9999, proc="chrome.exe"))
        self.assertIsNone(pipe.step(force_perceive=True))
        self.assertEqual(pipe.snapshot_metrics()["window_mismatches"], 1)

        buf.push(_frame(2, _solid((9, 9, 9))))
        self.assertIsNone(pipe.step(killswitch=_FakeKillSwitch(stopped=True)))
        self.assertEqual(buf.stats()["buffered"], 0)

    def test_07_cloud_provider_strictly_opt_in_and_local_default(self) -> None:
        loc = live_vision_provider.LocalOnlyVisionProvider()
        self.assertTrue(loc.connect(target_label="Notepad")["ok"])
        self.assertFalse(loc.send_frame(b"jpg", window_title="Notepad")["cloud_sharing"])
        self.assertTrue(loc.send_frame(b"jpg", window_title="Password Manager")["blocked"])

        cloud = live_vision_provider.OpenAiGptLiveProvider(cloud_sharing_enabled=False, api_key="dummy-never-sent")
        self.assertFalse(cloud.connect(consent_token="ok")["ok"])
        self.assertEqual(cloud.connect(consent_token="ok")["reason"], "cloud_sharing_disabled")

        cloud_on = live_vision_provider.OpenAiGptLiveProvider(cloud_sharing_enabled=True, api_key="")
        self.assertEqual(cloud_on.connect(consent_token="")["reason"], "explicit_consent_required")
        self.assertEqual(cloud_on.connect(consent_token="tok")["reason"], "invalid_or_expired_consent_token")
        import os
        import tempfile
        from pathlib import Path
        from local_agent import cloud_consent
        with tempfile.TemporaryDirectory() as td:
            old_home = os.environ.get("AERO_HOME")
            os.environ["AERO_HOME"] = td
            try:
                tok = cloud_consent.grant_consent(cloud_on.PROVIDER_NAME, path=Path(td) / "cloud_consent.json")["token"]
                self.assertEqual(cloud_on.connect(consent_token=tok)["reason"], "openai_api_key_missing")
            finally:
                if old_home is None:
                    os.environ.pop("AERO_HOME", None)
                else:
                    os.environ["AERO_HOME"] = old_home
        self.assertFalse(cloud_on.send_frame(b"jpg", window_title="Notepad")["ok"])

    def test_08_overlay_states_and_desktop_state_capture_fields(self) -> None:
        for st in ("capturing", "capture_paused", "capture_blocked", "cloud_sharing"):
            self.assertIn(st, overlay._ACTIVITY_STATES)
        self.assertEqual(live_capture.WgcBridgeBackend().start(live_capture.CaptureTarget()), False)
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "state.json"
            ok = desktop_state.publish_desktop_state(
                "LIVE LOCAL",
                "#06b6d4",
                path=p,
                state="capturing",
                capture={"state": "running", "fps": 12.0, "dropped_frames": 3, "cloud_sharing": False},
            )
            self.assertTrue(ok)
            import json
            raw = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(raw["capture_state"], "running")
            self.assertEqual(raw["cloud_sharing"], False)
            self.assertEqual(raw["dropped_frames"], 3)

    def test_09_mss_backend_handles_closed_window_cleanly(self) -> None:
        backend = live_capture.MssCaptureBackend()
        with mock.patch("local_agent.live_capture._inspect_hwnd_meta", return_value=(False, "", "", None, False)):
            backend.start(live_capture.CaptureTarget(kind="window", hwnd=4242), fps=10.0)
            time.sleep(0.2)
            st = backend.stats()
            backend.stop()
        self.assertTrue(st["window_closed"])
        self.assertEqual(st["last_error"], "target_window_closed")
        self.assertFalse(backend.is_alive())

    def test_10_desktop_state_read_propagates_capture_fields(self) -> None:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "state.json"
            desktop_state.publish_desktop_state(
                "LIVE LOCAL",
                "#06b6d4",
                path=p,
                state="capturing",
                capture={"state": "running", "fps": 11.5, "dropped_frames": 2, "cloud_sharing": False},
            )
            read_back = desktop_state.read_desktop_state(path=p, standby_alive=True, stale_after_s=30.0)
            self.assertEqual(read_back["capture_state"], "running")
            self.assertEqual(read_back["capture_fps"], 11.5)
            self.assertEqual(read_back["dropped_frames"], 2)
            self.assertFalse(read_back["cloud_sharing"])

    def test_11_mission_engine_closed_loop_vision_evidence_and_sensitive_block(self) -> None:
        import tempfile
        from pathlib import Path

        from local_agent.artifact_store import ArtifactStore
        from local_agent.mission_engine import MissionEngine
        from local_agent.skill_registry import SkillSpec, build_default_registry
        from local_agent.task_state import TaskStateStore

        def _run_case(frame_title: str, ocr_text: str, timeout_step: bool = False):
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                store = TaskStateStore(td_p / "missions.sqlite")
                arts = ArtifactStore(td_p / "missions.sqlite")
                reg = build_default_registry()
                buf = live_capture.LatestFrameBuffer(max_frames=2)
                pipe = live_vision.LiveVisionPipeline(
                    buf,
                    live_capture.CaptureTarget(kind="window", hwnd=1001, expected_proc="notepad.exe"),
                    pressure_fn=lambda: {"level": "normal"},
                    ocr_fn=lambda: {"ok": True, "text": ocr_text},
                    measurement_mode="simulated",
                )

                def _handler(_params, _ctx):
                    if timeout_step:
                        return {"ok": False, "timed_out": True, "abandoned": True, "result_state": "UNKNOWN", "error": "timeout"}
                    buf.push(_frame(5, _solid((200, 100, 50)), title=frame_title))
                    return {"ok": True, "summary": "action completed"}

                reg.register(
                    SkillSpec(
                        name="test.vision_step",
                        group="desktop",
                        description="Test closed-loop step",
                        input_schema={},
                        output_schema={"ok": "bool"},
                        permission_tier="readonly",
                        requires_online=False,
                        resource_class="light",
                        timeout_s=5.0,
                        idempotent=True,
                        verifier="result_ok",
                        handler=_handler,
                    )
                )
                eng = MissionEngine(registry=reg, store=store, artifact_store=arts)
                plan = eng.create_and_plan(
                    "test closed loop",
                    explicit_steps=[{"step_id": "s1", "title": "Do step", "skill": "test.vision_step", "params": {}, "depends_on": []}],
                )
                tid = plan["task_id"]
                return eng.run_mission(tid, vision_pipeline=pipe), pipe

        # A) Normal change + popup detected -> evidence attached & popup noted.
        res_ok, pipe_ok = _run_case("Notepad - Demo", "Error: popup alert visible")
        self.assertTrue(res_ok["ok"], res_ok)
        lv = res_ok["verification_evidence"]["s1"]["evidence"]["live_vision"]
        self.assertTrue(lv["changed_after_action"])
        self.assertEqual(lv["before_seq"], 0)
        self.assertEqual(lv["seq"], 5)
        self.assertTrue(lv["popup_detected"])
        self.assertIn("popup detected", res_ok["steps"][0]["verification"]["reason"])
        self.assertFalse(pipe_ok.snapshot_metrics()["active_task"])

        # B) Sensitive screen during verification -> blocks completion!
        res_sens, _ = _run_case("Bitwarden Password Vault", "secret")
        self.assertFalse(res_sens["ok"], res_sens)
        self.assertEqual(res_sens["status"], "FAILED")
        self.assertEqual(res_sens["steps"][0]["verification"]["evidence"]["live_vision"]["source"], "blocked_sensitive")

        # C) UNKNOWN timeout stays abandoned and never triggers vision verification override or retry.
        res_unk, pipe_unk = _run_case("Notepad - Demo", "ok", timeout_step=True)
        self.assertFalse(res_unk["ok"])
        self.assertEqual(res_unk["steps"][0]["status"], "abandoned")
        self.assertEqual(pipe_unk.snapshot_metrics()["ai_ticks"], 0)

    def test_12_cli_vision_subcommands_local_only(self) -> None:
        import json
        from local_agent import cli

        def _invoke(argv: list[str]) -> tuple[int, dict]:
            buf: list[str] = []
            with mock.patch("builtins.print", side_effect=lambda *a, **_kw: buf.append(" ".join(str(x) for x in a))):
                rc = cli.main(argv)
            return rc, json.loads("\n".join(buf))

        with mock.patch("local_agent.live_capture.list_capture_targets", return_value=[{"kind": "window", "hwnd": 77, "proc": "notepad.exe", "title": "Scratch", "minimized": False}]):
            rc, out = _invoke(["vision", "targets", "--json"])
            self.assertEqual(rc, 0)
            self.assertEqual(out["data"]["count"], 1)
            self.assertFalse(out["data"]["cloud_sharing"])

        rc_st, out_st = _invoke(["vision", "status", "--json"])
        self.assertEqual(rc_st, 0)
        self.assertFalse(out_st["data"]["cloud_sharing"])

        rc_bad, out_bad = _invoke(["vision", "start", "--json"])
        self.assertEqual(rc_bad, 2)
        self.assertEqual(out_bad["status"], "usage_error")

        with mock.patch("local_agent.live_capture._inspect_hwnd_meta", return_value=(True, "HDFC NetBanking Login", "chrome.exe", (0, 0, 800, 600), False)), mock.patch("local_agent.desktop_state.publish_desktop_state"):
            rc_sens, out_sens = _invoke(["vision", "start", "--window", "88", "--seconds", "0.2", "--json"])
            self.assertEqual(rc_sens, 1)
            self.assertEqual(out_sens["status"], "blocked_sensitive")

        with mock.patch("local_agent.desktop_state.publish_desktop_state"), mock.patch("local_agent.desktop_state.request_remote_stop"):
            self.assertEqual(_invoke(["vision", "pause", "--json"])[0], 0)
            self.assertEqual(_invoke(["vision", "resume", "--json"])[0], 0)
            self.assertEqual(_invoke(["vision", "stop", "--json"])[0], 0)

    def test_13_mask_password_rects_non_mutating_offset_scale_pad(self) -> None:
        import math
        from local_agent import visual_target

        src = _solid((200, 120, 40), size=(120, 80))

        # Empty rects returns a separate copy without mutating caller image.
        empty_out = visual_target.mask_password_rects(src, [])
        self.assertIsNot(empty_out, src)
        self.assertEqual(empty_out.getpixel((10, 10)), (200, 120, 40))

        # Translate negative virtual-screen origin, scale by 0.5, and pad by 4 px.
        # Rect (-1880, 120, 40, 20) with origin=(-1920, 100) -> local (40, 20, 40, 20)
        # Scaled 0.5 -> (20, 10, 40, 20) -> padded 4 -> x: 16..44, y: 6..24 inclusive.
        rects = [
            {"x": -1880, "y": 120, "w": 40, "h": 20},
            {"x": 5000, "y": 5000, "w": 40, "h": 20},  # completely out of bounds
        ]
        masked = visual_target.mask_password_rects(src, rects, origin=(-1920, 100), scale=0.5, pad=4)
        # Original image is untouched.
        self.assertEqual(src.getpixel((30, 15)), (200, 120, 40))
        # Inside rect and padding border are solid #000000.
        self.assertEqual(masked.getpixel((30, 15)), (0, 0, 0))
        self.assertEqual(masked.getpixel((16, 6)), (0, 0, 0))
        self.assertEqual(masked.getpixel((44, 24)), (0, 0, 0))
        # Just outside padded rect and far edge remain unmasked.
        self.assertEqual(masked.getpixel((15, 15)), (200, 120, 40))
        self.assertEqual(masked.getpixel((45, 15)), (200, 120, 40))
        self.assertEqual(masked.getpixel((119, 79)), (200, 120, 40))

        # Grayscale and RGBA modes work cleanly.
        rgba_src = Image.new("RGBA", (40, 40), (10, 20, 30, 255))
        rgba_out = visual_target.mask_password_rects(rgba_src, [{"x": 10, "y": 10, "w": 10, "h": 10}], pad=0)
        self.assertEqual(rgba_out.getpixel((15, 15)), (0, 0, 0, 255))
        self.assertEqual(rgba_src.getpixel((15, 15)), (10, 20, 30, 255))

        gray_src = Image.new("L", (40, 40), 180)
        gray_out = visual_target.mask_password_rects(gray_src, [{"x": 10, "y": 10, "w": 10, "h": 10}], pad=0)
        self.assertEqual(gray_out.getpixel((15, 15)), 0)
        self.assertEqual(gray_src.getpixel((15, 15)), 180)

        # Invalid scale fails closed to all-black frame.
        bad_scale = visual_target.mask_password_rects(src, rects, scale=math.nan)
        self.assertEqual(bad_scale.getextrema(), ((0, 0), (0, 0), (0, 0)))

    def test_14_private_mode_masking_and_frame_guard_fail_closed(self) -> None:
        from aero_core.privacy import FrameGuard

        # A) Missing password rects in Private mode -> fail closed (blacked_out, UIA skipped).
        buf = live_capture.LatestFrameBuffer(max_frames=2)
        uia_calls = {"n": 0}
        pipe_missing = live_vision.LiveVisionPipeline(
            buf,
            live_capture.CaptureTarget(kind="window", hwnd=1001, expected_proc="notepad.exe", private_mode=True),
            pressure_fn=lambda: {"level": "normal"},
            uia_probe_fn=lambda _h: (uia_calls.__setitem__("n", uia_calls["n"] + 1) or {"ok": True, "text": "ok"}),
            password_rects_fn=lambda _h: None,
            measurement_mode="simulated",
        )
        buf.push(_frame(1, _solid((200, 200, 200)), ts_mono=10.0))
        ev_missing = pipe_missing.step(force_perceive=True, now_mono=10.0)
        self.assertIsNotNone(ev_missing)
        assert ev_missing is not None
        self.assertEqual(ev_missing.source, "blocked_sensitive")
        self.assertTrue(ev_missing.blacked_out)
        self.assertEqual(ev_missing.privacy_reason, "password_rects_missing_or_stale")
        self.assertEqual(uia_calls["n"], 0)

        # B) Stale password rects fail closed once past rect_max_age_s.
        rect_state = {"val": [{"x": 100, "y": 200, "w": 20, "h": 10}]}
        pipe_stale = live_vision.LiveVisionPipeline(
            buf,
            live_capture.CaptureTarget(kind="window", hwnd=1001, expected_proc="notepad.exe", private_mode=True),
            pressure_fn=lambda: {"level": "normal"},
            uia_probe_fn=lambda _h: (uia_calls.__setitem__("n", uia_calls["n"] + 1) or {"ok": True, "text": "visible"}),
            password_rects_fn=lambda _h: rect_state["val"],
            rect_refresh_s=0.5,
            rect_max_age_s=2.0,
            measurement_mode="simulated",
        )
        f1 = _frame(2, _solid((180, 180, 180)), ts_mono=10.0)
        f1.origin_x, f1.origin_y = 100, 200
        buf.push(f1)
        ev1 = pipe_stale.step(force_perceive=True, now_mono=10.0)
        self.assertIsNotNone(ev1)
        assert ev1 is not None
        self.assertEqual(ev1.source, "uia")
        self.assertFalse(ev1.blacked_out)

        rect_state["val"] = None  # Probe starts failing.
        f2 = _frame(3, _solid((180, 180, 180)), ts_mono=10.8)
        f2.origin_x, f2.origin_y = 100, 200
        buf.push(f2)
        ev2 = pipe_stale.step(force_perceive=True, now_mono=10.8)
        assert ev2 is not None
        self.assertFalse(ev2.blacked_out)  # Still within max_age_s=2.0

        f3 = _frame(4, _solid((180, 180, 180)), ts_mono=13.0)
        f3.origin_x, f3.origin_y = 100, 200
        buf.push(f3)
        ev3 = pipe_stale.step(force_perceive=True, now_mono=13.0)
        assert ev3 is not None
        self.assertTrue(ev3.blacked_out)
        self.assertEqual(ev3.source, "blocked_sensitive")
        self.assertEqual(ev3.privacy_reason, "password_rects_missing_or_stale")

        # C) Unmodified aero_core.privacy.FrameGuard: unlearned -> blacked out; tripped -> stays blacked out; clean -> passes.
        guard_empty = FrameGuard()
        uia_g = {"n": 0}
        pipe_g_empty = live_vision.LiveVisionPipeline(
            buf,
            pressure_fn=lambda: {"level": "normal"},
            uia_probe_fn=lambda _h: (uia_g.__setitem__("n", uia_g["n"] + 1) or {"ok": True, "text": "x"}),
            frame_guard=guard_empty,
            measurement_mode="simulated",
        )
        buf.push(_frame(5, _solid((200, 200, 200)), ts_mono=20.0))
        ev_ge = pipe_g_empty.step(force_perceive=True, now_mono=20.0)
        assert ev_ge is not None
        self.assertTrue(ev_ge.blacked_out)
        self.assertEqual(ev_ge.privacy_reason, "frame_guard_blocked")
        self.assertEqual(uia_g["n"], 0)

        guard_trip = FrameGuard(rects=[[0, 0, 40, 40]], size=(128, 72))
        pipe_g_trip = live_vision.LiveVisionPipeline(
            buf,
            pressure_fn=lambda: {"level": "normal"},
            uia_probe_fn=lambda _h: (uia_g.__setitem__("n", uia_g["n"] + 1) or {"ok": True, "text": "x"}),
            frame_guard=guard_trip,
            measurement_mode="simulated",
        )
        buf.push(_frame(6, _solid((200, 200, 200), size=(128, 72)), ts_mono=21.0))
        ev_gt = pipe_g_trip.step(force_perceive=True, now_mono=21.0)
        assert ev_gt is not None
        self.assertTrue(ev_gt.blacked_out)
        self.assertIsNotNone(guard_trip.tripped)
        self.assertEqual(uia_g["n"], 0)
        # Subsequent all-black frame stays blocked because guard is tripped.
        buf.push(_frame(7, _solid((0, 0, 0), size=(128, 72)), ts_mono=21.5))
        ev_gt2 = pipe_g_trip.step(force_perceive=True, now_mono=21.5)
        assert ev_gt2 is not None
        self.assertTrue(ev_gt2.blacked_out)

        guard_ok = FrameGuard(rects=[[0, 0, 128, 72]], size=(128, 72))
        pipe_g_ok = live_vision.LiveVisionPipeline(
            buf,
            pressure_fn=lambda: {"level": "normal"},
            uia_probe_fn=lambda _h: {"ok": True, "text": "safe"},
            private_mode=True,
            password_rects_fn=lambda _h: [{"x": 10, "y": 10, "w": 20, "h": 12}],
            frame_guard=guard_ok,
            measurement_mode="simulated",
        )
        buf.push(_frame(8, _solid((150, 150, 150), size=(128, 72)), ts_mono=22.0))
        ev_ok = pipe_g_ok.step(force_perceive=True, now_mono=22.0)
        assert ev_ok is not None
        self.assertFalse(ev_ok.blacked_out)
        self.assertEqual(ev_ok.source, "uia")

        # D) MssCaptureBackend uses screen_find.create_mss() and subtracts window origin for masking.
        class _FakeRaw:
            size = (100, 80)
            bgra = bytes([50, 100, 200, 255]) * (100 * 80)

        class _FakeSct:
            def __init__(self) -> None:
                self.monitors = [{"left": 0, "top": 0, "width": 100, "height": 80}]
                self.closed = False

            def grab(self, _rect):
                return _FakeRaw()

            def close(self) -> None:
                self.closed = True

        fake_sct = _FakeSct()
        backend = live_capture.MssCaptureBackend(
            private_mode=True,
            password_rects_fn=lambda _h: [{"x": 120, "y": 210, "w": 20, "h": 10}],
        )
        with (
            mock.patch("local_agent.screen_find.create_mss", return_value=fake_sct) as m_mss,
            mock.patch("local_agent.live_capture._inspect_hwnd_meta", return_value=(True, "Editor", "notepad.exe", (100, 200, 100, 80), False)),
        ):
            backend.start(live_capture.CaptureTarget(kind="window", hwnd=555), fps=10.0)
            got = None
            for _ in range(30):
                got = backend.buffer.pop_latest(max_age_ms=5000.0)
                if got is not None:
                    break
                time.sleep(0.02)
            backend.stop()
        m_mss.assert_called_once()
        self.assertIsNotNone(got)
        assert got is not None
        self.assertFalse(got.blacked_out)
        self.assertEqual(got.masked_count, 1)
        self.assertEqual((got.origin_x, got.origin_y), (100, 200))
        assert got.image is not None
        self.assertEqual(got.image.getpixel((25, 15)), (0, 0, 0))
        self.assertEqual(got.image.getpixel((80, 70)), (200, 100, 50))
        got.release()

        # E) MssCaptureBackend fails closed to all-black frame when Private-mode rects are missing.
        fake_sct2 = _FakeSct()
        backend_blk = live_capture.MssCaptureBackend(
            private_mode=True,
            password_rects_fn=lambda _h: None,
        )
        with (
            mock.patch("local_agent.screen_find.create_mss", return_value=fake_sct2),
            mock.patch("local_agent.live_capture._inspect_hwnd_meta", return_value=(True, "Editor", "notepad.exe", (100, 200, 100, 80), False)),
        ):
            backend_blk.start(live_capture.CaptureTarget(kind="window", hwnd=556), fps=10.0)
            got_blk = None
            for _ in range(30):
                got_blk = backend_blk.buffer.pop_latest(max_age_ms=5000.0)
                if got_blk is not None:
                    break
                time.sleep(0.02)
            st_blk = backend_blk.stats()
            backend_blk.stop()
        self.assertIsNotNone(got_blk)
        assert got_blk is not None
        self.assertTrue(got_blk.blacked_out)
        self.assertGreaterEqual(st_blk["privacy_blackouts"], 1)
        assert got_blk.image is not None
        self.assertEqual(got_blk.image.getextrema(), ((0, 0), (0, 0), (0, 0)))
        got_blk.release()

    def test_15_process_name_forwarded_to_is_sensitive_window(self) -> None:
        from local_agent import screen_context, visual_target

        # visual_target.locate_icon_via_vision
        brain = mock.Mock()
        hit = visual_target.locate_icon_via_vision(
            "unlock",
            brain=brain,
            fg_title="Main",
            process_name="keepass.exe",
            capture_fn=mock.Mock(return_value=(b"png", (0, 0, 800, 600))),
        )
        self.assertIsNone(hit)
        brain.ask_json.assert_not_called()

        # live_capture.LiveCaptureSession.start with empty title and sensitive expected_proc
        sess = live_capture.LiveCaptureSession(backend=live_capture.MssCaptureBackend())
        res = sess.start(live_capture.CaptureTarget(kind="window", hwnd=10, expected_proc="keepass.exe"))
        self.assertFalse(res["ok"])
        self.assertEqual(res["state"], "blocked_sensitive")

        # live_capture.list_capture_targets skips sensitive process with neutral title
        with mock.patch(
            "local_agent.live_capture.list_visible_windows",
            return_value=[
                {"hwnd": 1, "proc": "bitwarden.exe", "title": "Vault", "minimized": False},
                {"hwnd": 2, "proc": "notepad.exe", "title": "Notes", "minimized": False},
            ],
        ):
            tgts = live_capture.list_capture_targets()
        self.assertEqual([t["hwnd"] for t in tgts], [2])

        # live_capture.MssCaptureBackend._loop blocks sensitive process even with neutral title
        grab_called = {"n": 0}

        class _NoGrabSct:
            def grab(self, _rect):
                grab_called["n"] += 1
                raise AssertionError("grab must not run for sensitive process")

            def close(self) -> None:
                pass

        backend = live_capture.MssCaptureBackend()
        with (
            mock.patch("local_agent.screen_find.create_mss", return_value=_NoGrabSct()),
            mock.patch("local_agent.live_capture._inspect_hwnd_meta", return_value=(True, "Main", "1password.exe", (0, 0, 100, 100), False)),
        ):
            backend.start(live_capture.CaptureTarget(kind="window", hwnd=777), fps=10.0)
            time.sleep(0.12)
            st = backend.stats()
            backend.stop()
        self.assertEqual(grab_called["n"], 0)
        self.assertEqual(st["state"], "blocked_sensitive")
        self.assertGreaterEqual(st["sensitive_blocks"], 1)

        # live_vision.LiveVisionPipeline.step blocks neutral title with sensitive proc
        buf = live_capture.LatestFrameBuffer(max_frames=2)
        uia_calls = {"n": 0}
        pipe = live_vision.LiveVisionPipeline(
            buf,
            pressure_fn=lambda: {"level": "normal"},
            uia_probe_fn=lambda _h: (uia_calls.__setitem__("n", uia_calls["n"] + 1) or {"ok": True, "text": "secret"}),
            measurement_mode="simulated",
        )
        buf.push(_frame(1, _solid((255, 255, 255)), title="Main", proc="keepass.exe"))
        ev = pipe.step(force_perceive=True)
        assert ev is not None
        self.assertEqual(ev.source, "blocked_sensitive")
        self.assertEqual(uia_calls["n"], 0)

        # live_vision.record_vision_observation blocks sensitive proc and blacked_out events
        mem = mock.Mock()
        ev_proc = live_vision.ChangeEvent(
            seq=1, ts_mono=1.0, hwnd=1, proc="dashlane.exe", title="Main",
            change_score=0.5, roi_box=None, source="ocr", plain_text="normal looking text",
        )
        self.assertEqual(live_vision.record_vision_observation(mem, ev_proc)[:2], (False, "blocked_sensitive"))
        ev_blk = live_vision.ChangeEvent(
            seq=2, ts_mono=2.0, hwnd=1, proc="notepad.exe", title="Notes",
            change_score=0.5, roi_box=None, source="ocr", plain_text="normal", blacked_out=True,
        )
        self.assertEqual(live_vision.record_vision_observation(mem, ev_blk)[:2], (False, "blocked_sensitive"))

        # screen_context.identify_active_window forwards process_name (override & live)
        w_ov = screen_context.identify_active_window(title_override="Untitled", process_name_override="keepass.exe")
        self.assertTrue(w_ov["sensitive"])
        self.assertEqual(w_ov["process_name"], "keepass.exe")
        with (
            mock.patch("local_agent.screen_context.get_foreground_title", return_value="Untitled"),
            mock.patch("local_agent.screen_context._get_foreground_process_name", return_value="bitwarden.exe"),
        ):
            w_live = screen_context.identify_active_window()
        self.assertTrue(w_live["sensitive"])
        self.assertEqual(w_live["process_name"], "bitwarden.exe")

        pp_blk = screen_context.prepare_paste("draft", active_window="", process_name="authy.exe", confirmed=True, paste_fn=lambda _t: None)
        self.assertFalse(pp_blk["ok"])
        self.assertTrue(pp_blk["blocked_sensitive"])


if __name__ == "__main__":
    unittest.main()
