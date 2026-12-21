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
        self.assertEqual(cloud_on.connect(consent_token="tok")["reason"], "openai_api_key_missing")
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


if __name__ == "__main__":
    unittest.main()
