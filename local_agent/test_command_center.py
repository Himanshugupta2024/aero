"""Deterministic offline tests for Aero 3.0 AI Agent Command Center (Phases A-J)."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from local_agent import command_center, dashboard, voice_metrics
from local_agent.memory import MemoryStore
from local_agent.router import IntentRouter


class TestCommandCenter(unittest.TestCase):
    def test_status_cache_ttl_and_force_refresh(self) -> None:
        cache = command_center.StatusCache(max_trends=10)
        calls = {"n": 0}

        def _compute():
            calls["n"] += 1
            return {"count": calls["n"]}

        v1, c1 = cache.get_or_compute("k", 15.0, _compute, now_mono=100.0)
        v2, c2 = cache.get_or_compute("k", 15.0, _compute, now_mono=110.0)
        v3, c3 = cache.get_or_compute("k", 15.0, _compute, now_mono=116.0)
        v4, c4 = cache.get_or_compute("k", 15.0, _compute, force=True, now_mono=117.0)
        self.assertEqual((v1["count"], c1), (1, False))
        self.assertEqual((v2["count"], c2), (1, True))
        self.assertEqual((v3["count"], c3), (2, False))
        self.assertEqual((v4["count"], c4), (3, False))

        # Trend ring buffer caps cleanly at max_trends.
        for i in range(15):
            cache.record_resource_sample(
                ram_used_pct=40.0 + i,
                commit_avail_mb=4000 - i * 10,
                vram_free_mb=3000,
                cpu_pct=15.0,
                min_interval_s=0.0,
                now_ts=1000.0 + i,
            )
        trends = cache.get_trends()
        self.assertEqual(len(trends), 10)
        self.assertEqual(trends[-1]["ram_used_pct"], 54.0)

    def test_greetings_hi_hello_hlo_hey_route_conversationally(self) -> None:
        router = IntentRouter()
        for greet in ("hi", "hello", "hlo", "hey", "namaste"):
            with self.subTest(greet=greet):
                res = router.route(greet)
                self.assertEqual(len(res), 1)
                self.assertEqual(res[0].kind, "answer")
                self.assertTrue(res[0].target)

    def test_error_center_classifies_all_7_categories_scrubs_and_skips_greetings(self) -> None:
        audit_rows = [
            {"id": 1, "ts": 100.0, "source": "exec", "action": "open_app", "detail": "permission denied by policy"},
            {"id": 2, "ts": 101.0, "source": "exec", "action": "click", "detail": "window focus not_foreground"},
            {"id": 3, "ts": 102.0, "source": "exec", "action": "verify_file", "detail": "postcondition mismatch"},
            {"id": 4, "ts": 103.0, "source": "stt", "action": "transcribe", "detail": "whisper timeout"},
        ]
        utt_rows = [
            {"turn_id": "g1", "ts": 104.0, "utterance": "hi", "status": "not_understood", "ok": False},
            {"turn_id": "g2", "ts": 105.0, "utterance": "hlo", "status": "not_understood", "ok": False},
            {"turn_id": "u1", "ts": 106.0, "utterance": "blah blah", "status": "not_understood", "ok": False, "message": "not understood"},
            {"turn_id": "u2", "ts": 107.0, "utterance": "my password is secret123", "status": "error", "ok": False, "fallback_reason": "groq 429 rate_limit"},
            {"turn_id": "u3", "ts": 108.0, "utterance": "open chrome", "status": "ok", "ok": True, "stt_provider": "groq"},
        ]
        pressure = {"level": "constrained", "reasons": ["ram_high"]}
        errors, history = command_center.classify_error_events(audit_rows, utt_rows, pressure=pressure, limit=30)
        cats = {e["category"] for e in errors}
        self.assertEqual(
            cats,
            {
                "permission_denial",
                "window_focus_failure",
                "verification_failure",
                "stt_failure",
                "unrecognized_utterance",
                "llm_api_error",
                "resource_pressure",
            },
        )
        blob = json.dumps(errors) + json.dumps(history)
        self.assertNotIn("secret123", blob)
        self.assertTrue(all(e["recovery_label"] and e["recovery_hint"] for e in errors))
        hist_texts = [h["text"] for h in history]
        self.assertNotIn("hi", hist_texts)
        self.assertNotIn("hlo", hist_texts)
        self.assertIn("open chrome", hist_texts)

    def test_voice_metrics_vad_and_session_split(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "utterances.jsonl"
            rows = [
                {"ts": 100.0, "metrics": {"stt_ms": 500, "route_ms": 50, "exec_ms": 100, "verify_ms": 20, "tts_first_audio_ms": 200, "total_to_audio_ms": 870, "vad_silence_end_ms": 500, "wake_detection_latency_ms": 120, "wake_source": "sherpa", "stt_provider": "groq"}},
                {"ts": 250.0, "metrics": {"stt_ms": 300, "route_ms": 30, "exec_ms": 40, "verify_ms": 10, "tts_first_audio_ms": 150, "total_to_audio_ms": 530, "vad_silence_end_ms": 350, "wake_detection_latency_ms": 90, "wake_source": "sherpa", "stt_provider": "groq"}},
            ]
            p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            both = voice_metrics.summarize_voice_sessions(p, session_since_ts=200.0)
            self.assertEqual(both["historical"]["count"], 2)
            self.assertEqual(both["session"]["count"], 1)
            self.assertEqual(both["historical"]["vad_p50_ms"], 350)
            self.assertEqual(both["historical"]["vad_p95_ms"], 500)
            self.assertEqual(both["session"]["stt_p50_ms"], 300)
            self.assertEqual(both["historical"]["last_wake_source"], "sherpa")
            self.assertEqual(both["last_measurement_ts"], 250.0)

    def test_vision_never_false_live_and_provider_diag_no_secrets(self) -> None:
        vis_off = command_center.build_vision_snapshot({"capture_state": "off", "capture_fps": 12.0, "cloud_sharing": True, "egress_provider": "gemini"})
        self.assertFalse(vis_off["is_live"])
        self.assertEqual(vis_off["capture_fps"], 0.0)
        self.assertFalse(vis_off["cloud_sharing"])

        vis_on = command_center.build_vision_snapshot(
            {"capture_state": "active", "capture_fps": 10.5, "perception_fps": 2.4, "suppression_ratio": 60.5, "frame_age_ms": 85, "cloud_sharing": False}
        )
        self.assertTrue(vis_on["is_live"])
        self.assertEqual(vis_on["suppression_ratio"], 60.5)

        class _FakeBrain:
            last_error = "429 sk-1234567890abcdefghijklmnop"  # secret-scan: allow

            def load_config(self):
                return {"mode": "auto", "groq_model": "qwen/qwen3.8-27b", "gemini_api_key": "SUPERSECRETKEY123456"}

            def provider_chain(self):
                return ["groq", "ollama"]

            def active_cooldowns(self):
                return {"groq": 42}

        pd = command_center.build_provider_diagnostics(
            _FakeBrain(),
            {"ok": True, "loaded": [{"name": "qwen3.5:2b"}], "installed": [{"name": "qwen3.5:2b"}]},
            {"llm_p50_ms": 410, "fallback_reasons": {"groq 429": 2}},
        )
        dumped = json.dumps(pd)
        self.assertNotIn("SUPERSECRETKEY", dumped)
        self.assertNotIn("sk-1234567890", dumped)
        self.assertEqual(pd["active_provider"], "ollama")
        self.assertEqual(pd["rate_limit_hits"], 2)

    def test_command_center_html_tokens_accessibility_and_auth(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mem = MemoryStore(Path(td) / "mem.db")
            cache = command_center.StatusCache(max_trends=10)
            srv, url, tok = dashboard.create_dashboard_server(
                port=0,
                memory=mem,
                status_cache=cache,
            )
            base = url.split("/?")[0]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
                    html = resp.read().decode("utf-8")
                for token_hex in ("#101827", "#182437", "#1E2D42", "#67E8F9", "#818CF8", "#34D399", "#FBBF24", "#F87171", "#F1F5F9", "#94A3B8"):
                    self.assertIn(token_hex, html)
                for marker in ("Voice Health Center", "Error Center", "Voice Latency Breakdown", "Active Mission", "Desktop &amp; Live Vision", "AI Provider Diagnostics", "Chat &amp; History", 'role="dialog"'):
                    self.assertIn(marker, html)

                # Auth guard intact.
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(f"{base}/api/status", timeout=5)
                self.assertEqual(ctx.exception.code, 403)
                ctx.exception.close()

                with (
                    mock.patch.object(dashboard.resources, "probe_gpu_process_memory", return_value={"ok": True, "processes": []}) as m_gpu,
                    mock.patch.object(dashboard.resources, "probe_ollama_models_info", return_value={"ok": False, "installed": [], "loaded": [], "reason": "off"}) as m_ol,
                    mock.patch.object(dashboard.health_ptt, "check_mcp_health", return_value={"total": 0, "healthy": 0, "degraded": 0, "disabled": 0, "servers": []}) as m_mcp,
                    mock.patch.object(dashboard.mic_config, "inspect_input_selection", return_value={"requested": "Test Mic", "resolved_label": "Test Mic", "resolved_host": "wasapi", "resolved_native_rate": 16000, "resolved_index": None, "fallback_to_default": False, "variants": []}),
                ):
                    req1 = urllib.request.Request(f"{base}/api/status", headers={"X-Aero-Token": tok})
                    with urllib.request.urlopen(req1, timeout=5) as r1:
                        d1 = json.loads(r1.read().decode("utf-8"))
                    req2 = urllib.request.Request(f"{base}/api/status", headers={"X-Aero-Token": tok})
                    with urllib.request.urlopen(req2, timeout=5) as r2:
                        json.loads(r2.read().decode("utf-8"))
                    # Cached! Heavy probes executed only once across 2 consecutive polls.
                    self.assertEqual(m_gpu.call_count, 1)
                    self.assertEqual(m_ol.call_count, 1)
                    self.assertEqual(m_mcp.call_count, 1)
                    for k in ("voice_health", "voice_perf", "errors", "command_history", "vision", "providers", "chat_history", "episodes"):
                        self.assertIn(k, d1)
                    # Force bypasses cache.
                    req3 = urllib.request.Request(f"{base}/api/status?force=1", headers={"X-Aero-Token": tok})
                    with urllib.request.urlopen(req3, timeout=5) as r3:
                        json.loads(r3.read().decode("utf-8"))
                    self.assertEqual(m_gpu.call_count, 2)
                    self.assertEqual(m_ol.call_count, 2)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_voice_config_endpoint_and_hybrid_stt_selection(self) -> None:
        import asyncio
        from local_agent import runner_stt

        self.assertIn('id="vcMic"', dashboard._HTML_TEMPLATE)
        self.assertIn('id="vcSttProv"', dashboard._HTML_TEMPLATE)
        self.assertIn('id="vcSttLang"', dashboard._HTML_TEMPLATE)
        self.assertIn("Change Mic / STT", dashboard._HTML_TEMPLATE)

        with tempfile.TemporaryDirectory() as td:
            v_path = Path(td) / "voice.json"
            m_path = Path(td) / "mic.json"
            v_path.write_text(json.dumps({"ptt_enabled": False}), encoding="utf-8")

            runner_stt.save_voice_settings({"stt_provider": "gemini", "stt_language": "hi"}, path=v_path)
            loaded = runner_stt.load_voice_settings(path=v_path)
            self.assertFalse(loaded["ptt_enabled"])
            self.assertEqual(loaded["stt_provider"], "gemini")
            self.assertEqual(loaded["stt_language"], "hi")
            with self.assertRaises(ValueError):
                runner_stt.save_voice_settings({"stt_provider": "bogus"}, path=v_path)

            # HybridSTT respects stt_provider='local', 'gemini', 'groq', and stt_language='hi'.
            class _Rep:
                def __init__(self, ok: bool, text: str = "", error: str = "") -> None:
                    self.ok, self.text, self.error = ok, text, error

            class _FakeBrain:
                def __init__(self) -> None:
                    self.calls: list[tuple[str, str]] = []

                def load_config(self):
                    return {"mode": "auto"}

                def get_key(self, name: str):
                    return f"fake-{name}"

                def transcribe_audio_groq(self, pcm, rate, language=""):
                    self.calls.append(("groq", language))
                    return _Rep(True, "open chrome")

                def transcribe_audio(self, pcm, rate):
                    self.calls.append(("gemini", ""))
                    return _Rep(True, "open notepad")

            class _FakeWhisper:
                async def transcribe(self, pcm, rate):
                    return "local whisper text"

            fb = _FakeBrain()
            hstt = runner_stt.HybridSTT(fb, _FakeWhisper())
            pcm = b"\x00\x00" * 16000
            with mock.patch.object(runner_stt, "load_voice_settings", return_value={"stt_provider": "local", "stt_language": "auto"}):
                self.assertEqual(asyncio.run(hstt.transcribe(pcm, 16000)), "local whisper text")
                self.assertEqual(fb.calls, [])
            with mock.patch.object(runner_stt, "load_voice_settings", return_value={"stt_provider": "gemini", "stt_language": "auto"}):
                self.assertEqual(asyncio.run(hstt.transcribe(pcm, 16000)), "open notepad")
                self.assertEqual(fb.calls, [("gemini", "")])
            with mock.patch.object(runner_stt, "load_voice_settings", return_value={"stt_provider": "groq", "stt_language": "hi"}):
                self.assertEqual(asyncio.run(hstt.transcribe(pcm, 16000)), "open chrome")
                self.assertEqual(fb.calls[-1], ("groq", "hi"))

            # Dashboard POST /api/voice/config validation, auth, cache invalidation, atomic save.
            mem = MemoryStore(Path(td) / "mem.db")
            cache = command_center.StatusCache(max_trends=10)
            cache.get_or_compute("mic_info", 60.0, lambda: {"old": True})
            srv, url, tok = dashboard.create_dashboard_server(port=0, memory=mem, status_cache=cache)
            base = url.split("/?")[0]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                fake_mics = [{"name": "Headset USB", "host": "WASAPI", "rate": 48000, "channels": 1, "index": 3}]
                with (
                    mock.patch.object(dashboard.mic_config, "list_input_devices", return_value=fake_mics),
                    mock.patch.object(dashboard.mic_config, "DEFAULT_MIC_CONFIG_PATH", m_path),
                    mock.patch.object(runner_stt, "DEFAULT_VOICE_CONFIG_PATH", v_path),
                ):
                    req_unauth = urllib.request.Request(
                        f"{base}/api/voice/config",
                        method="POST",
                        data=json.dumps({"stt_provider": "local"}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                    )
                    with self.assertRaises(urllib.error.HTTPError) as ctx_403:
                        urllib.request.urlopen(req_unauth, timeout=5)
                    self.assertEqual(ctx_403.exception.code, 403)
                    ctx_403.exception.close()

                    for bad in ({"stt_provider": "nope"}, {"stt_language": "zz"}, {"device": "Phantom Mic"}):
                        req_bad = urllib.request.Request(
                            f"{base}/api/voice/config",
                            method="POST",
                            data=json.dumps(bad).encode("utf-8"),
                            headers={"X-Aero-Token": tok, "Content-Type": "application/json"},
                        )
                        with self.assertRaises(urllib.error.HTTPError) as ctx_400:
                            urllib.request.urlopen(req_bad, timeout=5)
                        self.assertEqual(ctx_400.exception.code, 400)
                        ctx_400.exception.close()

                    req_ok = urllib.request.Request(
                        f"{base}/api/voice/config",
                        method="POST",
                        data=json.dumps({"device": "Headset USB", "stt_provider": "groq", "stt_language": "hi"}).encode("utf-8"),
                        headers={"X-Aero-Token": tok, "Content-Type": "application/json"},
                    )
                    with urllib.request.urlopen(req_ok, timeout=5) as resp:
                        out = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(out["ok"])
                    self.assertTrue(out["restart_required"])
                    self.assertEqual(json.loads(m_path.read_text(encoding="utf-8"))["device"], "Headset USB")
                    saved_v = json.loads(v_path.read_text(encoding="utf-8"))
                    self.assertEqual(saved_v["stt_provider"], "groq")
                    self.assertEqual(saved_v["stt_language"], "hi")
            finally:
                srv.shutdown()
                srv.server_close()

    def test_brain_config_and_clear_cooldowns_endpoint(self) -> None:
        from local_agent.brain import AeroBrain

        self.assertIn('id="brMode"', dashboard._HTML_TEMPLATE)
        self.assertIn("Change AI / Models", dashboard._HTML_TEMPLATE)
        self.assertIn("clearBrainCooldowns", dashboard._HTML_TEMPLATE)

        with tempfile.TemporaryDirectory() as td:
            br = AeroBrain(env_path=Path(td) / ".env", config_path=Path(td) / "brain.json", environ={})
            br._note_provider_failure("groq", "HTTP 429")
            self.assertIn("groq", br.active_cooldowns())
            mem = MemoryStore(Path(td) / "mem.db")
            srv, url, tok = dashboard.create_dashboard_server(port=0, brain=br, memory=mem)
            base = url.split("/?")[0]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                # Auth required.
                req_403 = urllib.request.Request(
                    f"{base}/api/brain/config",
                    method="POST",
                    data=json.dumps({"mode": "groq"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx_403:
                    urllib.request.urlopen(req_403, timeout=5)
                self.assertEqual(ctx_403.exception.code, 403)
                ctx_403.exception.close()

                # Reject invalid mode / model ID.
                for bad in ({"mode": "invalid_ai"}, {"groq_model": "bad model; rm -rf /"}):
                    req_bad = urllib.request.Request(
                        f"{base}/api/brain/config",
                        method="POST",
                        data=json.dumps(bad).encode("utf-8"),
                        headers={"X-Aero-Token": tok, "Content-Type": "application/json"},
                    )
                    with self.assertRaises(urllib.error.HTTPError) as ctx_400:
                        urllib.request.urlopen(req_bad, timeout=5)
                    self.assertEqual(ctx_400.exception.code, 400)
                    ctx_400.exception.close()

                # Save valid mode and models atomically in temp home (never touches real ~/.aero).
                req_ok = urllib.request.Request(
                    f"{base}/api/brain/config",
                    method="POST",
                    data=json.dumps({"mode": "groq", "groq_model": "qwen/qwen3.8-27b", "ollama_model": "qwen3.5:2b"}).encode("utf-8"),
                    headers={"X-Aero-Token": tok, "Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req_ok, timeout=5) as resp:
                    out = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(out["ok"])
                cfg_saved = json.loads((Path(td) / "brain.json").read_text(encoding="utf-8"))
                self.assertEqual(cfg_saved["mode"], "groq")
                self.assertEqual(cfg_saved["groq_model"], "qwen/qwen3.8-27b")
                self.assertNotIn("api_key", json.dumps(cfg_saved).lower())

                # Clear cooldowns.
                req_cd = urllib.request.Request(
                    f"{base}/api/brain/cooldowns/clear",
                    method="POST",
                    data=b"{}",
                    headers={"X-Aero-Token": tok, "Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req_cd, timeout=5) as resp:
                    out_cd = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(out_cd["ok"])
                self.assertGreaterEqual(out_cd["cleared"], 1)
                self.assertEqual(br.active_cooldowns(), {})
            finally:
                srv.shutdown()
                srv.server_close()

    def test_wake_autodetect_recursive_and_default_mic_channels(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_dir = Path(td) / "wake" / "sherpa-onnx-kws-test"
            model_dir.mkdir(parents=True)
            (model_dir / "tokens.txt").write_text("a 0\n", encoding="utf-8")
            with mock.patch.dict("os.environ", {"AERO_HOME": td}, clear=False):
                env_copy = {k: v for k, v in __import__("os").environ.items() if k != "AERO_WAKE_ENGINE"}
                with mock.patch.dict("os.environ", env_copy, clear=True):
                    vh = command_center.build_voice_health(
                        {"requested": "default", "resolved_label": "IN[1] Mic", "fallback_to_default": False, "variants": []},
                        {"running": False},
                        {},
                        channels=4,
                    )
                    self.assertEqual(vh["wake_engine"], "sherpa")
                    self.assertEqual(vh["channels"], 4)

            mem = MemoryStore(Path(td) / "mem.db")
            cache = command_center.StatusCache(max_trends=10)
            with (
                mock.patch.object(dashboard.mic_config, "inspect_input_selection", return_value={"requested": "default", "resolved_index": None, "resolved_label": "IN[1] Mic", "resolved_host": "MME", "resolved_native_rate": 44100, "fallback_to_default": False, "variants": [{"index": 1}]}),
                mock.patch.object(dashboard.mic_config, "list_input_devices", return_value=[{"name": "Headset (realme Buds Air7)", "host": "MME", "rate": 44100, "channels": 1, "index": 2}]),
                mock.patch.object(command_center, "probe_mic_channels_readonly", return_value=4) as m_ch,
                mock.patch.object(dashboard.resources, "probe_gpu_process_memory", return_value={"ok": True, "processes": []}),
                mock.patch.object(dashboard.resources, "probe_ollama_models_info", return_value={"ok": False, "installed": [], "loaded": [], "reason": "off"}),
                mock.patch.object(dashboard.health_ptt, "check_mcp_health", return_value={"total": 0, "healthy": 0, "degraded": 0, "disabled": 0, "servers": []}),
                mock.patch.object(command_center, "rescan_audio_devices_readonly", return_value=True) as m_rescan,
            ):
                st = dashboard.collect_dashboard_status(memory=mem, status_cache=cache, force=True)
                self.assertEqual(st["mic"]["requested"], "")
                self.assertEqual(st["mic"]["channels"], 4)
                self.assertEqual(st["available_mics"][0]["name"], "Headset (realme Buds Air7)")
                m_ch.assert_called_with(1)
                m_rescan.assert_called_once()

    def test_command_center_cmd_hist_time_format_and_dedup(self) -> None:
        from local_agent import command_center_ui

        html = command_center_ui.COMMAND_CENTER_HTML
        self.assertIn("function _fmtCmdTime(dt)", html)
        self.assertIn("new Date().toTimeString().slice(0, 8)", html)
        self.assertNotIn('new Date().toLocaleTimeString(), utterance', html)
        self.assertIn("seenText", html)
        self.assertIn('"DRY RUN"', html)
        self.assertIn("canPause", html)
        self.assertIn("canResume", html)

    def test_brain_api_key_connect_and_remove_write_only(self) -> None:
        from local_agent import command_center_ui

        html = command_center_ui.COMMAND_CENTER_HTML
        for tok_ui in ('id="brOpenAI"', 'id="keyProv"', 'id="keyVal"', 'type="password"', "/api/brain/keys", "/api/brain/keys/remove"):
            self.assertIn(tok_ui, html)

        with tempfile.TemporaryDirectory() as td:
            env_file = Path(td) / ".env"
            cfg_file = Path(td) / "brain.json"
            mem = MemoryStore(Path(td) / "k.db")
            fake_env: dict[str, str] = {"AERO_HOME": td}
            br = dashboard.AeroBrain(env_path=env_file, config_path=cfg_file, environ=fake_env)
            srv, url, tok = dashboard.create_dashboard_server(port=0, brain=br, memory=mem)
            base = url.split("/?")[0]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            fake_key = "gsk_FAKEUNITTESTKEY1234567890"
            try:
                # Missing token fails closed (403).
                req_403 = urllib.request.Request(
                    f"{base}/api/brain/keys",
                    method="POST",
                    data=json.dumps({"provider": "groq", "api_key": fake_key}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx_403:
                    urllib.request.urlopen(req_403, timeout=5)
                self.assertEqual(ctx_403.exception.code, 403)
                ctx_403.exception.close()

                # Invalid provider / wrong prefix -> 400 with zero secret echo.
                for bad in ({"provider": "custom_evil", "api_key": fake_key}, {"provider": "groq", "api_key": "wrong-prefix-123456"}):
                    req_bad = urllib.request.Request(
                        f"{base}/api/brain/keys",
                        method="POST",
                        data=json.dumps(bad).encode("utf-8"),
                        headers={"X-Aero-Token": tok, "Content-Type": "application/json"},
                    )
                    with self.assertRaises(urllib.error.HTTPError) as ctx_400:
                        urllib.request.urlopen(req_bad, timeout=5)
                    self.assertEqual(ctx_400.exception.code, 400)
                    err_body = ctx_400.exception.read().decode("utf-8", errors="replace")
                    self.assertNotIn(fake_key, err_body)
                    self.assertNotIn("wrong-prefix-123456", err_body)
                    ctx_400.exception.close()

                # Connect valid fake key -> isolated temp .env only, never echoed in response or /api/status.
                req_ok = urllib.request.Request(
                    f"{base}/api/brain/keys",
                    method="POST",
                    data=json.dumps({"provider": "groq", "api_key": fake_key}).encode("utf-8"),
                    headers={"X-Aero-Token": tok, "Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req_ok, timeout=5) as resp:
                    raw_ok = resp.read().decode("utf-8")
                    self.assertNotIn(fake_key, raw_ok)
                    self.assertTrue(json.loads(raw_ok)["ok"])
                self.assertIn(fake_key, env_file.read_text(encoding="utf-8"))

                req_st = urllib.request.Request(f"{base}/api/status", headers={"X-Aero-Token": tok})
                with urllib.request.urlopen(req_st, timeout=5) as resp_st:
                    raw_st = resp_st.read().decode("utf-8")
                    self.assertNotIn(fake_key, raw_st)
                    st = json.loads(raw_st)
                    self.assertTrue(st["providers"]["keys_configured"]["groq"])

                # Remove key -> deleted from temp .env and boolean flips False.
                req_rm = urllib.request.Request(
                    f"{base}/api/brain/keys/remove",
                    method="POST",
                    data=json.dumps({"provider": "groq"}).encode("utf-8"),
                    headers={"X-Aero-Token": tok, "Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req_rm, timeout=5) as resp_rm:
                    out_rm = json.loads(resp_rm.read().decode("utf-8"))
                    self.assertTrue(out_rm["ok"])
                    self.assertTrue(out_rm["removed"])
                self.assertNotIn(fake_key, env_file.read_text(encoding="utf-8"))
                self.assertFalse(br.get_key("groq"))
                # Audit log must never contain the secret value.
                audit_txt = json.dumps(mem.list_audit(limit=20))
                self.assertNotIn(fake_key, audit_txt)
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
