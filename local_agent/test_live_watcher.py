"""Tests for continuous DeskDive-style Live Vision Watcher, Ollama/Gemini providers, MCP watch tools, and HUD Confirm Gate."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import io
import json
import tempfile
import threading
import time
import unittest
from unittest import mock

from PIL import Image

from local_agent import (
    cli,
    cloud_consent,
    desktop_action,
    executor,
    live_capture,
    live_vision,
    live_vision_provider,
    live_watcher,
    mcp_desktop_server,
    models,
    overlay,
    policy_engine,
)


class _FakeKillSwitch:
    def __init__(self, stopped: bool = False) -> None:
        self.stopped = stopped
        self.reason = ""

    def trigger(self, reason: str = "") -> None:
        self.stopped = True
        self.reason = reason


class _FakeCaptureBackend:
    """Thread-safe in-memory fake capture backend driving LatestFrameBuffer."""

    def __init__(self, buffer: live_capture.LatestFrameBuffer) -> None:
        self.buffer = buffer
        self.started_target: live_capture.CaptureTarget | None = None
        self.fps_target = 6.0
        self.running = False
        self.paused = False
        self.seq = 0
        self.stopped_called = False

    def start(self, target: live_capture.CaptureTarget, *, fps: float = 6.0) -> dict[str, object]:
        self.started_target = target
        self.fps_target = float(fps)
        self.running = True
        return {"ok": True, "backend": "fake", "state": "running"}

    def push_image(
        self,
        rgb: tuple[int, int, int],
        *,
        title: str = "TradeAI Dashboard",
        proc: str = "chrome.exe",
        hwnd: int = 2026,
    ) -> None:
        self.seq += 1
        img = Image.new("RGB", (128, 72), rgb)
        self.buffer.push(
            live_capture.CapturedFrame(
                seq=self.seq,
                ts_mono=time.monotonic(),
                ts_wall=time.time(),
                width=img.width,
                height=img.height,
                hwnd=hwnd,
                proc=proc,
                title=title,
                image=img,
                size_bytes=img.width * img.height * 3,
                arrival_latency_ms=3.0,
            )
        )

    def pause(self) -> None:
        self.paused = True

    def resume(self) -> None:
        self.paused = False

    def set_fps(self, fps: float) -> None:
        self.fps_target = float(fps)

    def stop(self) -> dict[str, object]:
        self.running = False
        self.stopped_called = True
        return {"stopped": True, "dropped_count": 0}

    def stats(self) -> dict[str, object]:
        return {"running": self.running, "paused": self.paused, "fps_target": self.fps_target, "dropped_count": 0}


class _FakeWebSocket:
    def __init__(self, sent_log: list[dict[str, object]]) -> None:
        self.sent_log = sent_log

    async def send(self, raw: str) -> None:
        self.sent_log.append(json.loads(raw))


class TestLiveWatcher(unittest.TestCase):
    def test_01_daemon_diff_skip_then_uia_ocr_and_watch_rule_alert(self) -> None:
        backends: list[_FakeCaptureBackend] = []
        uia_calls = 0

        def _make_be(buf: live_capture.LatestFrameBuffer, _choice: str, _tgt: live_capture.CaptureTarget) -> _FakeCaptureBackend:
            be = _FakeCaptureBackend(buf)
            backends.append(be)
            return be

        def _fake_uia(_hwnd: int) -> dict[str, object]:
            nonlocal uia_calls
            uia_calls += 1
            return {"ok": True, "text": "NIFTY breakout alert triggered at 24500"}

        daemon = live_watcher.LiveVisionDaemon(
            killswitch=_FakeKillSwitch(),
            backend_factory=_make_be,
            uia_probe_fn=_fake_uia,
            ocr_fn=lambda: {"ok": True, "text": "Order confirmation popup"},
            pressure_fn=lambda: {"level": "normal"},
            tuning=live_vision.VisionTuning(idle_ai_fps=20.0, active_ai_fps=20.0, change_threshold=0.05),
        )
        alerts: list[dict[str, object]] = []
        daemon._on_alert = alerts.append  # noqa: SLF001

        with mock.patch("local_agent.live_capture.has_sensitive_window_on_monitor", return_value=(False, "")):
            res = daemon.start(
                live_capture.CaptureTarget(kind="monitor", monitor_index=1),
                fps=10.0,
                perceive=True,
                rules=[live_watcher.WatchRule(name="trade_breakout", keywords=("breakout",), cooldown_s=5.0)],
            )
        self.assertTrue(res["ok"])
        self.assertEqual(len(backends), 1)
        be = backends[0]

        with tempfile.TemporaryDirectory() as tmpdir:
            # First significant frame triggers UIA + WatchRule alert.
            be.push_image((15, 180, 90))
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and not alerts:
                time.sleep(0.03)
            self.assertGreaterEqual(len(alerts), 1)
            self.assertEqual(alerts[0]["rule"], "trade_breakout")
            self.assertIn("breakout", alerts[0]["matched_keywords"])

            # Identical pixel frames should stay below diff threshold and avoid spurious alert duplicates.
            prev_uia = uia_calls
            be.push_image((15, 180, 90))
            time.sleep(0.15)
            ctx = daemon.get_latest_context(max_age_s=3.0)
            self.assertTrue(ctx["ok"])
            self.assertFalse(ctx["stale"])
            self.assertEqual(uia_calls, prev_uia)
            self.assertEqual(list(mock.MagicMock() and __import__("pathlib").Path(tmpdir).iterdir()), [])

        st = daemon.stop()
        self.assertTrue(st["ok"])
        self.assertTrue(be.stopped_called)
        self.assertFalse(daemon.is_running)

    def test_02_killswitch_stops_daemon_under_500ms_and_sensitive_blocks(self) -> None:
        ks = _FakeKillSwitch(stopped=False)
        backends: list[_FakeCaptureBackend] = []
        daemon = live_watcher.LiveVisionDaemon(
            killswitch=ks,
            backend_factory=lambda buf, _c, _t: backends.append(_FakeCaptureBackend(buf)) or backends[-1],
            uia_probe_fn=lambda _h: {"ok": True, "text": "safe text"},
            ocr_fn=lambda: {"ok": True, "text": ""},
            pressure_fn=lambda: {"level": "normal"},
        )
        # Sensitive target blocked before capture starts.
        blocked = daemon.start(
            live_capture.CaptureTarget(kind="window", hwnd=55, expected_title_substr="1Password Vault", expected_proc="1password.exe"),
        )
        self.assertFalse(blocked["ok"])
        self.assertEqual(blocked["state"], "blocked_sensitive")

        with mock.patch("local_agent.live_capture.has_sensitive_window_on_monitor", return_value=(False, "")):
            ok_start = daemon.start(live_capture.CaptureTarget(kind="monitor", monitor_index=1), fps=6.0)
        self.assertTrue(ok_start["ok"])
        self.assertTrue(daemon.is_running)

        t0 = time.monotonic()
        ks.trigger("esc_x2")
        stop_res = daemon.stop()
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        self.assertTrue(stop_res["ok"])
        self.assertLess(elapsed_ms, 500.0)
        self.assertFalse(daemon.is_running)

    def test_03_ollama_vision_filter_local_only_and_sensitive_guard(self) -> None:
        posted: list[dict[str, object]] = []

        def _fake_post(_url: str, payload: dict[str, object], _timeout: float) -> dict[str, object]:
            posted.append(payload)
            return {"message": {"content": '{"alert": true, "summary": "Build error in terminal"}'}}

        filt = live_vision_provider.OllamaVisionFilterProvider(post_fn=_fake_post)
        res = filt.evaluate_delta(
            window_title="VS Code",
            proc="code.exe",
            text="FAILED test_suite.py line 42",
            rules_hint="error",
        )
        self.assertTrue(res["ok"])
        self.assertTrue(res["alert"])
        self.assertFalse(res["cloud_sharing"])
        self.assertEqual(res["summary"], "Build error in terminal")
        self.assertEqual(posted[0]["model"], "qwen3.5:2b")

        # Sensitive window never hits Ollama HTTP.
        blocked = filt.evaluate_delta(
            window_title="Bitwarden Password Manager",
            proc="bitwarden.exe",
            text="secret vault",
        )
        self.assertFalse(blocked["ok"])
        self.assertTrue(blocked["blocked"])
        self.assertEqual(len(posted), 1)

    def test_04_gemini_live_consent_coalescing_and_ws_packet(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir, mock.patch.dict("os.environ", {"AERO_HOME": tmpdir}):
            # Disabled by default / fails-closed without consent or key.
            denied = live_vision_provider.GeminiLiveVisionProvider(cloud_sharing_enabled=False, api_key="test-key")
            self.assertFalse(denied.connect(consent_token="ok")["ok"])

            no_token = live_vision_provider.GeminiLiveVisionProvider(cloud_sharing_enabled=True, api_key="test-key")
            self.assertEqual(no_token.connect(consent_token="")["reason"], "explicit_consent_required")
            # Arbitrary non-empty strings must be refused when no consent token was issued.
            arb_gemini = no_token.connect(consent_token="user-approved", target_label="Notepad")
            self.assertFalse(arb_gemini["ok"])
            self.assertEqual(arb_gemini["reason"], "invalid_or_expired_consent_token")

            oai = live_vision_provider.OpenAiGptLiveProvider(cloud_sharing_enabled=True, api_key="test-oai-key")
            arb_oai = oai.connect(consent_token="user-approved", target_label="Notepad")
            self.assertFalse(arb_oai["ok"])
            self.assertEqual(arb_oai["reason"], "invalid_or_expired_consent_token")

            issued_gemini = cloud_consent.grant_consent("gemini_live_ws", ttl_s=60.0)
            self.assertTrue(issued_gemini["ok"])
            gemini_tok = str(issued_gemini["token"])

            # Valid OpenAI consent still stays blocked at milestone3 gate (not invalid token).
            issued_oai = cloud_consent.grant_consent("openai_gpt_live_1_2", ttl_s=60.0)
            self.assertTrue(issued_oai["ok"])
            oai_ok_tok = oai.connect(consent_token=str(issued_oai["token"]), target_label="Notepad")
            self.assertFalse(oai_ok_tok["ok"])
            self.assertEqual(oai_ok_tok["reason"], "milestone3_webrtc_not_enabled")
            # Process-name sensitivity check for OpenAI provider.
            oai_sens = oai.send_frame(b"123", window_title="Main", process_name="keepass.exe")
            self.assertFalse(oai_sens["ok"])
            self.assertEqual(oai_sens["reason"], "sensitive_window")

            # Cross-provider token must not verify.
            self.assertFalse(no_token.connect(consent_token=str(issued_oai["token"]), target_label="Notepad")["ok"])

            sent_packets: list[dict[str, object]] = []

            @asynccontextmanager
            async def _fake_ws_connect(_url: str):
                yield _FakeWebSocket(sent_packets)

            prov = live_vision_provider.GeminiLiveVisionProvider(
                cloud_sharing_enabled=True,
                api_key="dummy-key",
                min_frame_interval_s=0.5,
                ws_connect_fn=_fake_ws_connect,
            )
            # Sensitive target (both title and process_name) blocked before connecting.
            sens = prov.connect(consent_token=gemini_tok, target_label="Bitwarden Password Vault")
            self.assertFalse(sens["ok"])
            self.assertEqual(sens["reason"], "sensitive_window")
            sens_proc = prov.connect(consent_token=gemini_tok, target_label="Main", process_name="bitwarden.exe")
            self.assertFalse(sens_proc["ok"])
            self.assertEqual(sens_proc["reason"], "sensitive_window")

            # Connect with non-sensitive target and push 2 frames back-to-back to verify single-slot coalescing.
            conn = prov.connect(consent_token=gemini_tok, target_label="Notepad")
            self.assertTrue(conn["ok"])
            jpg1 = live_watcher._encode_frame_jpeg(Image.new("RGB", (64, 48), (10, 20, 30)))  # noqa: SLF001
            jpg2 = live_watcher._encode_frame_jpeg(Image.new("RGB", (64, 48), (200, 30, 40)))  # noqa: SLF001

            r1 = prov.send_frame(jpg1, window_title="Notepad")
            r2 = prov.send_frame(jpg2, window_title="Notepad")
            self.assertTrue(r1["ok"])
            self.assertTrue(r2["ok"])
            self.assertTrue(r2["coalesced_previous"])

            # Sensitive frame (title or process_name) clears pending queue and blocks.
            r_sens = prov.send_frame(jpg2, window_title="Incognito - Chrome InPrivate")
            self.assertFalse(r_sens["ok"])
            self.assertEqual(r_sens["reason"], "sensitive_window")
            r_sens_proc = prov.send_frame(jpg2, window_title="Main", process_name="1password.exe")
            self.assertFalse(r_sens_proc["ok"])
            self.assertEqual(r_sens_proc["reason"], "sensitive_window")

            # LocalOnlyVisionProvider also checks process_name.
            local_only = live_vision_provider.LocalOnlyVisionProvider()
            self.assertEqual(
                local_only.send_frame(jpg1, window_title="Main", process_name="authy.exe")["reason"],
                "sensitive_window",
            )

            # drain_next_frame_payload enforces process_name sensitivity on queued frames too.
            with prov._lock:  # noqa: SLF001
                prov._pending_frame = (jpg2, "Main", "keepass.exe", time.monotonic())  # noqa: SLF001
            self.assertIsNone(prov.drain_next_frame_payload())

            # Resubmit valid frame and wait for async sender thread to dispatch setup + realtime_input.
            prov.send_frame(jpg2, window_title="Notepad", process_name="notepad.exe")
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and len(sent_packets) < 2:
                time.sleep(0.03)
            prov.disconnect()

            self.assertGreaterEqual(len(sent_packets), 2)
            self.assertIn("setup", sent_packets[0])
            self.assertIn("realtime_input", sent_packets[1])
            self.assertEqual(sent_packets[1]["realtime_input"]["media_chunks"][0]["mime_type"], "image/jpeg")

    def test_05_mcp_watch_tools_status_and_sensitive_error(self) -> None:
        backends: list[_FakeCaptureBackend] = []

        def _make_watcher() -> live_watcher.LiveVisionDaemon:
            return live_watcher.LiveVisionDaemon(
                killswitch=rt.policy.killswitch,
                backend_factory=lambda buf, _c, _t: backends.append(_FakeCaptureBackend(buf)) or backends[-1],
                uia_probe_fn=lambda _h: {"ok": True, "text": "NIFTY chart live watch ok"},
                ocr_fn=lambda: {"ok": True, "text": ""},
                pressure_fn=lambda: {"level": "normal"},
            )

        rt = mcp_desktop_server.DesktopRuntime(
            foreground_fn=lambda: {
                "hwnd": 1001,
                "title": "TradeAI Terminal",
                "process_exe": "chrome.exe",
                "rect_screen": (0, 0, 1280, 720),
                "monitor_dpi": 96,
            },
            watcher_factory=_make_watcher,
        )
        srv = mcp_desktop_server.create_desktop_mcp_server(runtime=rt, name_style="dotted")

        # Verify schemas include strict additionalProperties=False on all 3 new tools.
        defs = {t.name: t for t in mcp_desktop_server._tool_definitions()}  # noqa: SLF001
        for name in ("aero.desktop.watch_start", "aero.desktop.watch_stop", "aero.desktop.watch_latest"):
            self.assertIn(name, defs)
            self.assertFalse(defs[name].inputSchema.get("additionalProperties", True))

        async def _run_mcp() -> None:
            # Sensitive title rejected with -32004.
            with self.assertRaises(mcp_desktop_server.McpError) as ctx_err:
                await mcp_desktop_server._dispatch_tool(  # noqa: SLF001
                    srv,
                    rt,
                    "aero.desktop.watch_start",
                    {"title_hint": "Bitwarden Password Vault"},
                )
            self.assertEqual(ctx_err.exception.error.code, mcp_desktop_server.ERR_SENSITIVE_WINDOW)

            # Start watch cleanly.
            st_res = await mcp_desktop_server._dispatch_tool(  # noqa: SLF001
                srv,
                rt,
                "aero.desktop.watch_start",
                {"fps": 8.0, "keywords": ["breakout"]},
            )
            self.assertTrue(st_res["ok"])
            self.assertEqual(len(backends), 1)
            backends[0].push_image((40, 190, 220))
            await asyncio.sleep(0.18)

            sess = await mcp_desktop_server._dispatch_tool(srv, rt, "aero.session.status", {})  # noqa: SLF001
            self.assertEqual(sess["capture_state"], "watching")
            self.assertFalse(sess["cloud_sharing"])

            latest = await mcp_desktop_server._dispatch_tool(  # noqa: SLF001
                srv,
                rt,
                "aero.desktop.watch_latest",
                {"max_age_s": 5.0},
            )
            self.assertTrue(latest["watching"])
            self.assertTrue(latest["latest"]["ok"])

            stopped = await mcp_desktop_server._dispatch_tool(srv, rt, "aero.desktop.watch_stop", {})  # noqa: SLF001
            self.assertTrue(stopped["ok"])
            sess_after = await mcp_desktop_server._dispatch_tool(srv, rt, "aero.session.status", {})  # noqa: SLF001
            self.assertEqual(sess_after["capture_state"], "off")

        with mock.patch("local_agent.live_capture.has_sensitive_window_on_monitor", return_value=(False, "")):
            asyncio.run(_run_mcp())

    def test_06_cli_vision_watch_and_executor_fast_path(self) -> None:
        parser = cli.build_parser()
        ns = parser.parse_args(["vision", "watch", "--continuous", "--keywords", "error,filled", "--ollama-filter", "--json"])
        self.assertEqual(ns.action, "watch")
        self.assertTrue(ns.continuous)
        self.assertTrue(ns.ollama_filter)
        self.assertEqual(ns.keywords, "error,filled")

        fake_daemon = mock.MagicMock()
        fake_daemon.is_running = False
        fake_daemon.start.return_value = {"ok": True, "capture_state": "running"}
        fake_daemon.stop.return_value = {"ok": True, "events_seen": 3, "rule_hits": 1, "dropped_frames": 0, "cloud_sharing": False}

        buf = io.StringIO()
        ns_short = parser.parse_args(["vision", "watch", "--seconds", "0.5", "--json"])
        with mock.patch("local_agent.live_watcher.LiveVisionDaemon", return_value=fake_daemon):
            with mock.patch("sys.stdout", buf):
                rc = cli._cmd_vision(ns_short)  # noqa: SLF001
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue().strip())
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["data"]["events_seen"], 3)

        # Verify WindowsExecutor._screen_qa reads shared watcher cache without slow OCR fallback.
        mock_watcher = mock.MagicMock()
        mock_watcher.is_running = True
        mock_watcher.is_paused = False
        mock_watcher.get_latest_context.return_value = {
            "ok": True,
            "stale": False,
            "event": {"title": "Code", "plain_text": "Tests passed 100% (sufficient length to skip png)"},
        }
        ex = executor.WindowsExecutor(
            overlay=None,
            killswitch=_FakeKillSwitch(),
            scheduler=mock.MagicMock(),
            brain=mock.MagicMock(),
            memory=mock.MagicMock(),
        )
        try:
            live_watcher.set_shared_watcher(mock_watcher)
            with mock.patch("local_agent.executor.read_screen_text", side_effect=AssertionError("Should use live watcher cache")):
                with mock.patch("local_agent.screen_context.explain_visible_message", return_value={"ok": True, "message": "All tests passed."}) as mock_exp:
                    qa = ex._screen_qa(models.Intent(kind="screen_qa", raw_text="what is on screen?"))  # noqa: SLF001
            self.assertTrue(qa.ok)
            self.assertEqual(qa.message, "All tests passed.")
            self.assertIn("Tests passed 100%", mock_exp.call_args.kwargs["ocr_text"])
        finally:
            live_watcher.set_shared_watcher(None)

    def test_07_overlay_confirm_gate_hitbox_and_policy_resolution(self) -> None:
        img = overlay.render_confirm_gate("Approve click", "Submit form on demo", request_id="req_1", width=380, height=112)
        self.assertEqual(img.size, (380, 112))

        rects = overlay.gate_button_rects(380, 112, scale=1.0)
        cx1, cy1, cx2, cy2 = rects["confirm"]
        dx1, dy1, dx2, dy2 = rects["deny"]
        self.assertEqual(overlay.hit_test_confirm_gate((cx1 + cx2) // 2, (cy1 + cy2) // 2, 380, 112), "confirm")
        self.assertEqual(overlay.hit_test_confirm_gate((dx1 + dx2) // 2, (dy1 + dy2) // 2, 380, 112), "deny")
        self.assertIsNone(overlay.hit_test_confirm_gate(5, 5, 380, 112))

        pol = policy_engine.CentralPolicyEngine()
        act = desktop_action.DesktopAction(
            action_id="a1",
            session_id="s1",
            origin="cli",
            verb="click",
            risk_level=desktop_action.RiskLevel.FINANCIAL_DESTRUCTIVE,
        )
        req_ok = pol.request_approval(act, reason="confirm click")
        res_ok = overlay.resolve_gate_decision(pol, req_ok.request_id, "confirm")
        self.assertTrue(res_ok["ok"])
        self.assertEqual(res_ok["status"], "approved")
        self.assertTrue(str(res_ok["token"]).startswith("aero_apr_"))

        req_no = pol.request_approval(act, reason="deny click")
        res_no = overlay.resolve_gate_decision(pol, req_no.request_id, "deny")
        self.assertTrue(res_no["ok"])
        self.assertEqual(res_no["status"], "denied")

    def test_08_cloud_consent_grant_verify_revoke_expiry_and_no_secrets(self) -> None:
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmpdir, mock.patch.dict("os.environ", {"AERO_HOME": tmpdir}):
            store_path = Path(tmpdir) / "cloud_consent.json"
            # Deny-by-default before any file exists.
            st0 = cloud_consent.consent_status()
            self.assertEqual(st0["default_policy"], "deny")
            self.assertEqual(st0["providers"], {})
            self.assertFalse(cloud_consent.consent_status("gemini_live_ws")["granted"])
            self.assertFalse(cloud_consent.verify_consent_token("gemini_live_ws", "arbitrary-token"))

            # Grant stores only SHA-256 hash, never plaintext token or API keys.
            g = cloud_consent.grant_consent("gemini_live_ws", ttl_s=60.0)
            self.assertTrue(g["ok"])
            self.assertEqual(g["provider"], "gemini_live_ws")
            tok = str(g["token"])
            raw = store_path.read_text(encoding="utf-8")
            self.assertNotIn(tok, raw)
            parsed = json.loads(raw)
            self.assertEqual(parsed["version"], 1)
            rec = parsed["providers"]["gemini_live_ws"]
            self.assertEqual(set(rec.keys()), {"granted", "token_sha256", "issued_at", "expires_at"})
            self.assertTrue(rec["granted"])

            self.assertTrue(cloud_consent.verify_consent_token("gemini_live_ws", tok))
            self.assertFalse(cloud_consent.verify_consent_token("gemini_live_ws", tok + "x"))
            self.assertFalse(cloud_consent.verify_consent_token("openai_gpt_live_1_2", tok))
            self.assertTrue(cloud_consent.consent_status("gemini_live_ws")["granted"])

            # Revoke clears hash and invalidates token immediately.
            rv = cloud_consent.revoke_consent("gemini_live_ws")
            self.assertTrue(rv["ok"])
            self.assertTrue(rv["revoked"])
            self.assertFalse(cloud_consent.verify_consent_token("gemini_live_ws", tok))
            self.assertFalse(cloud_consent.consent_status("gemini_live_ws")["granted"])

            # Expiry check.
            g_exp = cloud_consent.grant_consent("openai_gpt_live_1_2", ttl_s=0.05)
            self.assertTrue(g_exp["ok"])
            time.sleep(0.08)
            self.assertFalse(cloud_consent.verify_consent_token("openai_gpt_live_1_2", str(g_exp["token"])))
            st_exp = cloud_consent.consent_status("openai_gpt_live_1_2")
            self.assertFalse(st_exp["granted"])
            self.assertTrue(st_exp["expired"])

            # Corrupt file fails closed.
            store_path.write_text("{bad json", encoding="utf-8")
            self.assertFalse(cloud_consent.verify_consent_token("gemini_live_ws", tok))
            self.assertEqual(cloud_consent.consent_status()["providers"], {})

    def test_09_ollama_filter_mode_routing_and_monitor_sensitivity_and_egress_state(self) -> None:
        backends: list[_FakeCaptureBackend] = []
        alerts: list[dict[str, object]] = []
        fake_ollama = mock.MagicMock()
        fake_ollama.evaluate_delta.return_value = {"ok": True, "alert": True, "summary": "Actionable popup"}
        fake_ollama.status.return_value = {"provider": "ollama_local_filter", "calls": 1}

        daemon = live_watcher.LiveVisionDaemon(
            killswitch=_FakeKillSwitch(),
            backend_factory=lambda buf, _c, _t: backends.append(_FakeCaptureBackend(buf)) or backends[-1],
            uia_probe_fn=lambda _h: {"ok": True, "text": "Build finished with warning"},
            ocr_fn=lambda: {"ok": True, "text": ""},
            pressure_fn=lambda: {"level": "normal"},
            ollama_provider=fake_ollama,
            on_alert=alerts.append,
            tuning=live_vision.VisionTuning(idle_ai_fps=20.0, active_ai_fps=20.0, change_threshold=0.05),
        )

        # Monitor sensitivity blocks pre-start and resolve_capture_target.
        with mock.patch("local_agent.live_capture.has_sensitive_window_on_monitor", return_value=(True, "sensitive_foreground_window")):
            ok_res, tgt_res, err_res = live_watcher.resolve_capture_target(monitor_index=1)
            self.assertFalse(ok_res)
            self.assertIsNone(tgt_res)
            self.assertIn("sensitive", err_res.lower())
            blocked = daemon.start(live_capture.CaptureTarget(kind="monitor", monitor_index=1), mode="ollama_filter")
            self.assertFalse(blocked["ok"])
            self.assertEqual(blocked["state"], "blocked_sensitive")

        # mode="ollama_filter" preserves mode, enables ollama_filter=True, and stays strictly local.
        with mock.patch("local_agent.live_capture.has_sensitive_window_on_monitor", return_value=(False, "")):
            st = daemon.start(live_capture.CaptureTarget(kind="monitor", monitor_index=1), mode="ollama_filter", fps=10.0)
        self.assertTrue(st["ok"])
        self.assertEqual(st["mode"], "ollama_filter")
        self.assertTrue(daemon._config.ollama_filter)  # noqa: SLF001
        self.assertFalse(st["cloud_sharing"])
        backends[-1].push_image((30, 120, 210))
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not alerts:
            time.sleep(0.03)
        daemon.stop()
        self.assertTrue(fake_ollama.evaluate_delta.called)
        self.assertEqual(alerts[0]["rule"], "ollama_filter")

        # Verify publish_desktop_state emits cloud_sharing + egress_provider and resets on pause/stop.
        published: list[dict[str, object]] = []
        fake_live = mock.MagicMock()
        fake_live.connect.return_value = {"ok": True, "provider": "gemini_live_ws", "cloud_sharing": True}
        fake_live.status.return_value = {"provider": "gemini_live_ws", "connected": True, "cloud_sharing": True}
        cloud_daemon = live_watcher.LiveVisionDaemon(
            killswitch=_FakeKillSwitch(),
            backend_factory=lambda buf, _c, _t: _FakeCaptureBackend(buf),
            uia_probe_fn=lambda _h: {"ok": True, "text": "ok"},
            ocr_fn=lambda: {"ok": True, "text": ""},
            pressure_fn=lambda: {"level": "normal"},
            live_provider=fake_live,
            publish_state=True,
        )

        def _cap_pub(label: str, color: str = "#38bdf8", *, state: str = "", capture=None, **_kw):
            published.append({"label": label, "state": state, "capture": dict(capture or {})})
            return True

        with mock.patch("local_agent.live_capture.has_sensitive_window_on_monitor", return_value=(False, "")):
            with mock.patch("local_agent.desktop_state.publish_desktop_state", side_effect=_cap_pub):
                res_g = cloud_daemon.start(
                    live_capture.CaptureTarget(kind="monitor", monitor_index=1),
                    mode="gemini_live",
                    cloud_sharing=True,
                    consent_token="fake-for-mock-provider",
                )
                self.assertTrue(res_g["ok"])
                cloud_daemon.pause()
                cloud_daemon.resume()
                cloud_daemon.stop()

        self.assertEqual(len(published), 5)
        # Index 0 is start()'s defensive pre-stop reset; indices 1..4 are start/pause/resume/stop.
        self.assertEqual(published[0]["capture"]["state"], "off")
        self.assertEqual(published[0]["capture"]["egress_provider"], "")
        self.assertEqual(published[1]["capture"]["state"], "cloud_sharing")
        self.assertTrue(published[1]["capture"]["cloud_sharing"])
        self.assertEqual(published[1]["capture"]["egress_provider"], "gemini_live_ws")
        self.assertFalse(published[2]["capture"]["cloud_sharing"])
        self.assertEqual(published[2]["capture"]["egress_provider"], "")
        self.assertEqual(published[3]["capture"]["state"], "cloud_sharing")
        self.assertTrue(published[3]["capture"]["cloud_sharing"])
        self.assertEqual(published[3]["capture"]["egress_provider"], "gemini_live_ws")
        self.assertEqual(published[4]["capture"]["state"], "off")
        self.assertFalse(published[4]["capture"]["cloud_sharing"])
        self.assertEqual(published[4]["capture"]["egress_provider"], "")


if __name__ == "__main__":
    unittest.main()
