"""Deterministic offline tests for Aero Desktop App host and dashboard app endpoints."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from local_agent import dashboard, desktop_app
from local_agent.memory import MemoryStore


class _FakeProc:
    def __init__(self, pid: int = 4242) -> None:
        self.pid = pid
        self._rc: int | None = None
        self.terminated = False
        self.killed = False

    def poll(self) -> int | None:
        return self._rc

    def terminate(self) -> None:
        self.terminated = True
        self._rc = 0

    def kill(self) -> None:
        self.killed = True
        self._rc = -9

    def wait(self, timeout: float | None = None) -> int:
        if self._rc is None:
            self._rc = 0
        return self._rc


class TestDesktopAppHost(unittest.TestCase):
    def test_find_app_browser_prefers_edge_then_chrome(self) -> None:
        def _only_edge(path: str) -> bool:
            return path.lower().endswith("msedge.exe")

        def _only_chrome(path: str) -> bool:
            return path.lower().endswith("chrome.exe")

        with mock.patch("local_agent.desktop_app.os.path.isfile", side_effect=_only_edge):
            hit = desktop_app.find_app_browser()
            self.assertIsNotNone(hit)
            assert hit is not None
            self.assertEqual(hit[0], "Microsoft Edge")

        with mock.patch("local_agent.desktop_app.os.path.isfile", side_effect=_only_chrome):
            hit2 = desktop_app.find_app_browser()
            self.assertIsNotNone(hit2)
            assert hit2 is not None
            self.assertEqual(hit2[0], "Google Chrome")

        with (
            mock.patch("local_agent.desktop_app.os.path.isfile", return_value=False),
            mock.patch("local_agent.desktop_app.shutil.which", return_value=None),
        ):
            self.assertIsNone(desktop_app.find_app_browser())

    def test_browser_args_use_isolated_profile(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            prof = Path(td) / "app-window-profile"
            argv = desktop_app._build_browser_app_args("msedge.exe", "http://127.0.0.1:8787/?t=abc", profile_dir=prof)
            self.assertIn("--app=http://127.0.0.1:8787/?t=abc", argv)
            self.assertIn(f"--user-data-dir={prof}", argv)
            self.assertIn("--no-first-run", argv)
            self.assertNotIn("User Data", " ".join(argv))

    def test_voice_standby_controller_single_owner_and_stop(self) -> None:
        spawned: list[tuple[list[str], dict]] = []
        stop_reasons: list[str] = []
        logs: list[str] = []
        fake_proc = _FakeProc(pid=9901)

        def _fake_popen(cmd, **kwargs):
            spawned.append((list(cmd), kwargs))
            return fake_proc

        with tempfile.TemporaryDirectory() as td:
            log_file = Path(td) / "desktop_app.log"
            with mock.patch.object(desktop_app, "APP_LOG_PATH", log_file):
                ctrl = desktop_app.VoiceStandbyController(
                    popen_fn=_fake_popen,
                    stop_signal_fn=lambda reason: stop_reasons.append(reason),
                    log_fn=logs.append,
                )
                r1 = ctrl.start()
                self.assertTrue(r1["ok"])
                self.assertTrue(r1["running"])
                self.assertEqual(len(spawned), 1)
                self.assertIn("--standby", spawned[0][0])
                self.assertIn("--no-menu", spawned[0][0])

                # Second start reuses the existing child instead of opening a duplicate mic listener.
                r2 = ctrl.start()
                self.assertTrue(r2["ok"])
                self.assertEqual(len(spawned), 1)

                with mock.patch("local_agent.desktop_app.read_desktop_state", return_value={"state": "listening", "label": "Hearing...", "color": "#22c55e", "standby_running": True}):
                    st = ctrl.status()
                    self.assertTrue(st["running"])
                    self.assertEqual(st["label"], "Hearing...")

                r3 = ctrl.stop()
                self.assertTrue(r3["ok"])
                self.assertFalse(r3["running"])
                self.assertTrue(fake_proc.terminated)
                self.assertTrue(stop_reasons)

    def test_dashboard_app_routes_logo_auth_and_hooks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mem = MemoryStore(Path(td) / "mem.db")
            calls: list[str] = []
            hooks = {
                "voice_status": lambda: {"running": True, "label": "Standby ON", "state": "idle"},
                "voice_start": lambda: (calls.append("start"), {"ok": True, "running": True, "message": "started"})[1],
                "voice_stop": lambda: (calls.append("stop"), {"ok": True, "running": False, "message": "stopped"})[1],
                "run_command": lambda p: (calls.append(f"cmd:{p.get('command')}"), {"ok": True, "dry_run": bool(p.get("dry_run")), "message": "ok"})[1],
                "open_bar": lambda: (calls.append("bar"), {"ok": True, "message": "bar"})[1],
                "shutdown": lambda: (calls.append("shutdown"), {"ok": True, "message": "bye"})[1],
            }
            srv, url, tok = dashboard.create_dashboard_server(
                port=0,
                memory=mem,
                status_fn=lambda _live: {
                    "resources": {"summary": "ok", "gpu_processes": {"processes": []}},
                    "ollama": {"ok": False, "installed": [], "loaded": []},
                    "brain": {"summary": "auto", "mode": "auto", "chain": ["groq"], "cooldowns": {}},
                    "mic": {"device": "test", "hostapi": "wasapi", "samplerate": 16000, "variants": 1},
                    "voice_latency": {"count": 0},
                    "mcp": {"total": 0, "healthy": 0, "degraded": 0, "disabled": 0, "servers": []},
                    "approvals": [],
                    "recent_failures": [],
                    "calendar_upcoming": 0,
                    "jobs": {"total": 0, "due_followups": 0},
                    "missions": [],
                    "artifacts": [],
                    "credentials": {"available": False, "auto_fill_enabled": False, "vault_entry_count": 0, "bindings": []},
                    "autoapply": {"policy": {}, "metrics": {}},
                },
                app_hooks=hooks,
            )
            base = url.split("/?")[0]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                with urllib.request.urlopen(f"{base}/", timeout=5) as r_html:
                    html = r_html.read().decode("utf-8")
                    self.assertIn("/aero-logo.svg", html)
                    self.assertIn("Quick Command", html)
                    self.assertIn("Approvals &amp; Vault", html)

                with urllib.request.urlopen(f"{base}/aero-logo.svg", timeout=5) as r_svg:
                    svg = r_svg.read().decode("utf-8")
                    self.assertEqual(r_svg.headers.get_content_type(), "image/svg+xml")
                    self.assertIn("<svg", svg)

                req_st = urllib.request.Request(f"{base}/api/status", headers={"X-Aero-Token": tok})
                with urllib.request.urlopen(req_st, timeout=5) as r_st:
                    data = json.loads(r_st.read().decode("utf-8"))
                    self.assertEqual(data["voice_state"]["label"], "Standby ON")

                # Missing token must fail closed (403).
                req_no_tok = urllib.request.Request(
                    f"{base}/api/voice/start",
                    method="POST",
                    data=b"{}",
                    headers={"Content-Type": "application/json"},
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(req_no_tok, timeout=5)
                self.assertEqual(ctx.exception.code, 403)
                ctx.exception.close()

                # Valid token invokes hook routes cleanly.
                for path, body in (
                    ("/api/voice/start", {}),
                    ("/api/command", {"command": "open chrome and serch youtube", "dry_run": True}),
                    ("/api/voice/stop", {}),
                    ("/api/bar/open", {}),
                    ("/api/app/shutdown", {}),
                ):
                    req = urllib.request.Request(
                        f"{base}{path}",
                        method="POST",
                        data=json.dumps(body).encode("utf-8"),
                        headers={"X-Aero-Token": tok, "Content-Type": "application/json"},
                    )
                    with urllib.request.urlopen(req, timeout=5) as resp:
                        out = json.loads(resp.read().decode("utf-8"))
                        self.assertTrue(out["ok"], path)

                self.assertEqual(calls, ["start", "cmd:open chrome and serch youtube", "stop", "bar", "shutdown"])
            finally:
                srv.shutdown()
                srv.server_close()

    def test_missions_ui_gates_controls_and_flags_unverified(self) -> None:
        html = dashboard._HTML_TEMPLATE
        self.assertIn("#msg.err", html)
        self.assertIn("button:disabled", html)
        self.assertIn("UNVERIFIED", html)
        self.assertIn("PARTIAL (", html)
        self.assertIn("No steps awaiting approval", html)
        self.assertIn("Mission already finished", html)
        self.assertIn("r && r.ok === false", html)

    def test_chat_history_tab_and_secret_redaction(self) -> None:
        html = dashboard._HTML_TEMPLATE
        self.assertIn('data-view="history"', html)
        self.assertIn('id="view-history"', html)
        self.assertIn('id="histSearch"', html)
        self.assertIn("function renderHistory()", html)
        with tempfile.TemporaryDirectory() as td:
            log_p = Path(td) / "utterances.jsonl"
            lines = [
                json.dumps({
                    "dt": "2026-12-24 16:00:01",
                    "source": "standby",
                    "utterance": "Open Brave browser",
                    "normalized_text": "open brave browser",
                    "message": "Opened Brave (New Tab - Brave)",
                    "app": "Brave",
                    "status": "ok",
                    "ok": True,
                    "routed": [{"kind": "open_app", "target": "Brave"}],
                    "metrics": {"stt_ms": 510, "route_ms": 20, "exec_ms": 340, "stt_provider": "groq"},
                }),
                json.dumps({
                    "dt": "2026-12-24 16:00:10",
                    "source": "standby",
                    "utterance": "my api key is sk-FAKEOPENAI1234567890ABCDEFGH",
                    "message": "ok",
                    "ok": True,
                }),
                "not-json",
            ]
            log_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
            rows = dashboard.load_chat_history_rows(log_p, limit=10)
            self.assertEqual(len(rows), 2)
            # Newest-first, sensitive row redacted.
            self.assertEqual(rows[0]["utterance"], "[sensitive content redacted]")
            self.assertNotIn("sk-FAKEOPENAI", json.dumps(rows))
            self.assertEqual(rows[1]["utterance"], "Open Brave browser")
            self.assertEqual(rows[1]["reply"], "Opened Brave (New Tab - Brave)")
            self.assertEqual(rows[1]["provider"], "groq")

    def test_quick_command_logging_and_ui_history(self) -> None:
        html = dashboard._HTML_TEMPLATE
        self.assertIn('id="cmdHist"', html)
        self.assertIn("function renderCmdHistory()", html)
        self.assertIn("text-align:left", html)
        self.assertIn("if (!dryRun) refresh();", html)
        with tempfile.TemporaryDirectory() as td:
            log_p = Path(td) / "utterances.jsonl"
            # Dry run must not persist.
            self.assertFalse(desktop_app.log_quick_command("open brave", {"ok": True, "message": "Plan: open"}, dry_run=True, path=log_p))
            self.assertFalse(log_p.exists())
            # Live run persists with source=quick_cmd.
            self.assertTrue(desktop_app.log_quick_command("open brave", {"ok": True, "message": "Launched Brave"}, dry_run=False, exec_ms=215, path=log_p))
            # Sensitive command is redacted before writing.
            self.assertTrue(desktop_app.log_quick_command("api key sk-FAKEOPENAI1234567890ABCDEFGH", {"ok": True, "message": "ok"}, dry_run=False, path=log_p))
            rows = dashboard.load_chat_history_rows(log_p, limit=10)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["utterance"], "[sensitive content redacted]")
            self.assertNotIn("sk-FAKEOPENAI", log_p.read_text(encoding="utf-8"))
            self.assertEqual(rows[1]["source"], "quick_cmd")
            self.assertEqual(rows[1]["utterance"], "open brave")
            self.assertEqual(rows[1]["reply"], "Launched Brave")

    def test_quick_command_returns_real_message_not_http_400_and_greetings_work(self) -> None:
        from local_agent.router_matchers import _match_greeting_or_job_portal

        html = dashboard._HTML_TEMPLATE
        self.assertIn("d.error || d.message", html)
        self.assertIn("#cmdOut.err", html)
        self.assertIn(".scroll::-webkit-scrollbar", html)
        self.assertIn("grid-template-rows:auto 1fr", html)
        self.assertIn(".navbtn{width:auto;", html)
        self.assertIn("shortRep", html)
        for greet in ("hi", "hlo", "hello", "hey", "namaste", "hi aero"):
            res = _match_greeting_or_job_portal(greet, reply_lang="en")
            self.assertIsNotNone(res, greet)
            self.assertEqual(res[0].kind, "answer", greet)
        # Must not hijack real multi-word commands starting with greetings.
        self.assertIsNone(_match_greeting_or_job_portal("hi send message to rahul", reply_lang="en"))

        # POST /api/command returns HTTP 200 with ok=false + real message instead of HTTP 400.
        with tempfile.TemporaryDirectory() as td:
            mem = MemoryStore(Path(td) / "cmd.db")
            srv, url, tok = dashboard.create_dashboard_server(
                port=0,
                memory=mem,
                app_hooks={"run_command": lambda _p: {"ok": False, "message": "Didn't understand 'xyz'."}},
            )
            base = url.split("/?")[0]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                req = urllib.request.Request(
                    f"{base}/api/command",
                    method="POST",
                    data=json.dumps({"command": "xyz", "dry_run": False}).encode("utf-8"),
                    headers={"X-Aero-Token": tok, "Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    data = json.loads(resp.read().decode("utf-8"))
                    self.assertFalse(data["ok"])
                    self.assertEqual(data["message"], "Didn't understand 'xyz'.")
            finally:
                srv.shutdown()
                srv.server_close()

    def test_live_mic_telemetry_roundtrip_and_wake_env_parity(self) -> None:
        from local_agent import command_center, desktop_state

        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "desktop_state.json"
            ok = desktop_state.publish_desktop_state(
                "Wake ready: Hey Aero",
                "#64748b",
                path=sp,
                state="idle",
                voice={
                    "active_mic": "IN[2] Headset (HBTS001)",
                    "wake_engine": "sherpa",
                    "wake_state": "standby",
                    "audio_level_dbfs": -48.3,
                },
            )
            self.assertTrue(ok)
            read_st = desktop_state.read_desktop_state(path=sp, standby_alive=True)
            self.assertEqual(read_st["active_mic"], "IN[2] Headset (HBTS001)")
            self.assertEqual(read_st["wake_engine"], "sherpa")
            self.assertEqual(read_st["wake_state"], "standby")
            self.assertAlmostEqual(read_st["audio_level_dbfs"], -48.3)

            # Follow-up status update without voice= preserves live voice telemetry.
            desktop_state.publish_desktop_state("Listening...", "#22c55e", path=sp, state="listening")
            read_st2 = desktop_state.read_desktop_state(path=sp, standby_alive=True)
            self.assertEqual(read_st2["active_mic"], "IN[2] Headset (HBTS001)")

            vh = command_center.build_voice_health(
                {"requested": "", "resolved_label": "IN[1] Microphone Array (Intel® Smart)", "resolved_host": "MME", "resolved_native_rate": 44100},
                read_st,
                {},
                channels=4,
            )
            self.assertEqual(vh["device"], "IN[2] Headset (HBTS001)")
            self.assertEqual(vh["wake_engine"], "sherpa")
            self.assertEqual(vh["wake_state"], "standby")

            # VoiceStandbyController.start() sets AERO_WAKE_ENGINE when unset.
            captured_env: dict[str, str] = {}
            fake_proc = mock.Mock()
            fake_proc.poll.return_value = None
            fake_proc.pid = 4242

            def _fake_popen(*_a, **kw):
                captured_env.update(kw.get("env") or {})
                return fake_proc

            with mock.patch.dict("os.environ", {"AERO_WAKE_ENGINE": ""}, clear=False):
                ctrl = desktop_app.VoiceStandbyController(popen_fn=_fake_popen)
                res = ctrl.start()
                ctrl.stop()
            self.assertTrue(res["ok"])
            self.assertIn(captured_env.get("AERO_WAKE_ENGINE"), {"sherpa", "legacy"})


if __name__ == "__main__":
    unittest.main()
