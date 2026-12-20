"""Regression tests for Aero 3.0 Voice, Speed, Pointer & Task Execution Repair."""

from __future__ import annotations

import argparse
import io
import json
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from local_agent import cli, mic_config, overlay, user_config
from local_agent.brain import AeroBrain
from local_agent.router import IntentRouter
from local_agent.voice_metrics import VoiceTurnMetrics


class TestVoiceAndVocab(unittest.TestCase):
    def test_user_config_stt_vocab_contains_core_terms_and_is_used_by_groq(self) -> None:
        vocab = user_config.stt_vocab_prompt()
        for term in ("Antigravity", "Antigravity IDE", "Excel", "Power BI", "Python", "SQL", "AutoApply"):
            self.assertIn(term, vocab)
        with tempfile.TemporaryDirectory() as td:
            br = AeroBrain(
                env_path=Path(td) / ".env",
                config_path=Path(td) / "brain.json",
                environ={"GROQ_API_KEY": "gsk_fake_test_key_12345"},
                mode="auto",
            )
            seen_fields: dict = {}

            def fake_mp(_url, _headers, fields, _file, **_kw):
                seen_fields.update(fields)
                return 200, {"text": "Antigravity kholo"}, ""

            with (
                mock.patch("local_agent.brain._http_post_multipart", side_effect=fake_mp),
                mock.patch("local_agent.user_config.stt_vocab_prompt", return_value="CustomWake. Antigravity IDE. Himanshu."),
            ):
                rep = br.transcribe_audio_groq(b"\x00\x00" * 1600, 16000)
            self.assertTrue(rep.ok)
            self.assertIn("CustomWake", seen_fields.get("prompt", ""))
            self.assertIn("Antigravity IDE", seen_fields.get("prompt", ""))

    def test_voice_turn_metrics_never_invents_confidence(self) -> None:
        m = VoiceTurnMetrics(stt_ms=120, stt_provider="groq", route_ms=5, exec_ms=80, intent_to_action_ms=80, llm_calls=0, audio_duration_s=1.4, stt_confidence=None)
        d = m.to_dict()
        self.assertIsNone(d["stt_confidence"])
        self.assertEqual(d["llm_calls"], 0)
        self.assertEqual(d["audio_duration_s"], 1.4)

    def test_mic_test_record_returns_signal_metrics_without_saving_audio(self) -> None:
        import struct

        class _FakeStream:
            def __init__(self, callback, **_kw):
                self._cb = callback

            def __enter__(self):
                # Emit 0.25s of non-clipping 16kHz sine-like sample bursts.
                samples = [3000 if (i % 40) < 20 else -3000 for i in range(4000)]
                self._cb(struct.pack(f"<{len(samples)}h", *samples), len(samples), None, None)
                return self

            def __exit__(self, *_a):
                return False

        fake_sd = mock.Mock()
        fake_sd.RawInputStream = _FakeStream
        with (
            mock.patch.dict("sys.modules", {"sounddevice": fake_sd}),
            mock.patch.object(mic_config, "resolve_input_device", return_value=(2, "IN[2] Headset (realme Buds Air7)")),
            mock.patch.object(mic_config, "probe_device_settings", return_value=(True, "ok")),
        ):
            res = mic_config.run_mic_test(spec="realme Buds Air7", rate=16000, duration_s=0.25)
        self.assertTrue(res["ok"])
        self.assertEqual(res["channels"], 1)
        self.assertIn("peak_dbfs", res)
        self.assertIn("clipped_pct", res)
        self.assertIn("speech_detected_s", res)
        self.assertGreater(res["speech_detected_s"], 0.0)


class TestFastDeterministicRouting(unittest.TestCase):
    def test_hinglish_commands_route_deterministically_without_llm(self) -> None:
        r = IntentRouter()
        t0 = time.perf_counter()
        excel = r.route("Excel report banao")
        jobs = r.route("Data Analyst jobs dhundo")
        reply_no_ctx = r.route("Uska reply likho")
        r.last_app = "Antigravity IDE"
        r._last_app_fresh = True
        reply_ctx = r.route("Uska reply likho")
        send_ctx = r.route("Reply send karo")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        self.assertEqual(excel[0].kind, "office_ops")
        self.assertEqual(excel[0].target, "xlsx")
        self.assertEqual(jobs[0].kind, "job_search")
        self.assertEqual(jobs[0].target.lower(), "data analyst")
        # Without IDE context, NEVER literally type "Uska reply"!
        self.assertEqual(reply_no_ctx[0].kind, "ask_user")
        # With fresh Antigravity IDE context, route cleanly to ide_relay draft/send.
        self.assertEqual(reply_ctx[0].kind, "ide_relay")
        self.assertFalse(reply_ctx[0].args.get("explicit_send"))
        self.assertEqual(send_ctx[0].kind, "ide_relay")
        self.assertTrue(send_ctx[0].args.get("explicit_send"))
        self.assertLess(elapsed_ms, 500.0)

    def test_implicit_reply_never_steals_external_comms(self) -> None:
        r = IntentRouter()
        r.last_app = "Antigravity IDE"
        r._last_app_fresh = True
        wa = r.route("WhatsApp par reply send karo")
        self.assertFalse(any(i.kind == "ide_relay" for i in wa))


class TestPointerAndCursorSafety(unittest.TestCase):
    def test_ensure_cursor_visible_bounded_when_hidden(self) -> None:
        calls = {"show": 0}
        with (
            mock.patch.object(overlay, "get_cursor_info", side_effect=[
                {"ok": True, "cursor_visible": False, "x": 100, "y": 200},
                {"ok": True, "cursor_visible": True, "x": 100, "y": 200},
            ]),
            mock.patch("ctypes.windll.user32.ShowCursor", side_effect=lambda _v: (calls.__setitem__("show", calls["show"] + 1) or 0)),
        ):
            res = overlay.ensure_cursor_visible(max_steps=8)
        self.assertTrue(res["ok"])
        self.assertTrue(res["restored"])
        self.assertEqual(calls["show"], 1)

    def test_overlay_state_and_pointer_status(self) -> None:
        ov = overlay.OverlayUI(enabled=False)
        ov.set_state("thinking")
        st = ov.pointer_status()
        self.assertEqual(st["activity_state"], "thinking")
        self.assertIn("cursor_visible", st)
        self.assertIn("x", st)
        self.assertIn("y", st)
        ov.stop()
        self.assertEqual(ov.pointer_status()["activity_state"], "idle")

    def test_multi_monitor_negative_clamp(self) -> None:
        wx, wy, _cx, flip = overlay.clamp_pointer_origin(
            -500, 120, ptr_w=310, ptr_h=84, ptr_cx=42, ptr_cy=42, bounds=(-1920, 0, 3840, 1080)
        )
        self.assertGreaterEqual(wx, -1920)
        self.assertGreaterEqual(wy, 0)
        self.assertFalse(flip)


class TestUnifiedDoctorDiagnostics(unittest.TestCase):
    def test_doctor_deep_json_includes_voice_perf_pointer_execution(self) -> None:
        buf = io.StringIO()
        ns = argparse.Namespace(json=True, deep=True, live=False, mode=None, ollama_model=None, config=None)
        with (
            mock.patch.object(cli, "_probe_http", return_value=True),
            mock.patch.object(cli, "_mutex_held", return_value=False),
            mock.patch("local_agent.resources.probe_ollama_models_info", return_value={"ok": False, "installed": [], "loaded": []}),
            mock.patch("local_agent.resources.probe_gpu_process_memory", return_value={"ok": True, "processes": []}),
            mock.patch("local_agent.health_ptt.check_mcp_health", return_value={"total": 0, "servers": []}),
            redirect_stdout(buf),
        ):
            rc = cli._cmd_doctor(ns)
        self.assertEqual(rc, 0)
        deep = json.loads(buf.getvalue())["data"]["deep"]
        for sec in ("voice", "performance", "pointer", "execution"):
            self.assertIn(sec, deep)
        self.assertIn("cursor_visible", deep["pointer"])
        self.assertIn("cooldowns", deep["performance"])


if __name__ == "__main__":
    unittest.main()
