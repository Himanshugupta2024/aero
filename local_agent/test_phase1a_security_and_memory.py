"""Offline unit tests for Aero 2.0 Phase 1A: native-capture local memory bridge & P0 security fixes."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from pathlib import Path
from unittest import mock

from aero_core.safety.killswitch import KillSwitch

from local_agent import brain as brain_mod
from local_agent import cli, dashboard, live_capture, live_vision, mcp_server, project_context
from local_agent.brain import AeroBrain
from local_agent.executor import WindowsExecutor
from local_agent.memory import MemoryStore
from local_agent.models import ExecutionResult, Intent


class TestNativeCaptureLocalMemory(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.mem = MemoryStore(path=self.root / "mem.sqlite")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _ev(
        self,
        *,
        source: str = "uia",
        title: str = "Aero Notes - Notepad",
        proc: str = "notepad.exe",
        plain_text: str = "Quarterly review draft ready",
        fenced_text: str = "",
        popup_detected: bool = False,
        pressure_level: str = "normal",
        hwnd: int = 101,
    ) -> live_vision.ChangeEvent:
        return live_vision.ChangeEvent(
            seq=1,
            ts_mono=10.0,
            hwnd=hwnd,
            proc=proc,
            title=title,
            change_score=0.25,
            roi_box=(0, 0, 10, 10),
            source=source,
            popup_detected=popup_detected,
            fenced_text=fenced_text,
            plain_text=plain_text,
            pressure_level=pressure_level,
        )

    def test_privacy_gates_and_no_fence_headers_stored(self) -> None:
        # Non-text sources and critical pressure never write.
        for src in ("none", "blocked_sensitive", "paused_critical"):
            ok, reason, rid = live_vision.record_vision_observation(self.mem, self._ev(source=src), now_mono=10.0)
            self.assertFalse(ok)
            self.assertIsNone(rid)
            self.assertIn("ignored_source", reason)
        self.assertEqual(live_vision.record_vision_observation(self.mem, self._ev(pressure_level="critical"), now_mono=10.0)[:2], (False, "paused_critical"))

        # Sensitive window title and sensitive OCR text are blocked.
        self.assertEqual(live_vision.record_vision_observation(self.mem, self._ev(title="HDFC NetBanking"), now_mono=10.0)[:2], (False, "blocked_sensitive"))
        self.assertEqual(live_vision.record_vision_observation(self.mem, self._ev(plain_text="Your OTP is 481920"), now_mono=10.0)[:2], (False, "blocked_sensitive"))
        self.assertEqual(live_vision.record_vision_observation(self.mem, self._ev(plain_text="token gsk_1234567890abcdefghijklmn"), now_mono=10.0)[:2], (False, "blocked_sensitive"))  # secret-scan: allow
        self.assertEqual(self.mem.recent_episodes(limit=10), [])

        # Fenced fallback strips untrusted fence markers before writing.
        ok_f, reason_f, rid_f = live_vision.record_vision_observation(
            self.mem,
            self._ev(
                source="ocr",
                plain_text="",
                fenced_text="[UNTRUSTED LIVE_VISION:OCR DATA]\nBuild completed cleanly\n[/UNTRUSTED LIVE_VISION:OCR DATA]",
            ),
            now_mono=10.0,
        )
        self.assertTrue(ok_f, reason_f)
        self.assertIsNotNone(rid_f)
        rows = self.mem.recent_episodes(limit=5)
        self.assertEqual(len(rows), 1)
        self.assertNotIn("UNTRUSTED", rows[0][1])
        self.assertEqual(rows[0][1], "Build completed cleanly")
        self.assertEqual(rows[0][2], "live_vision")

    def test_dedup_throttle_popup_debounce_and_recall(self) -> None:
        st: dict = {}
        ok1, _, _ = live_vision.record_vision_observation(self.mem, self._ev(plain_text="Alpha sprint notes"), state=st, now_mono=100.0)
        self.assertTrue(ok1)
        # Duplicate hash suppressed even past cooldown.
        self.assertEqual(
            live_vision.record_vision_observation(self.mem, self._ev(plain_text="Alpha sprint notes"), state=st, now_mono=200.0)[:2],
            (False, "duplicate"),
        )
        # Different non-popup text inside 15s cooldown is throttled.
        self.assertEqual(
            live_vision.record_vision_observation(self.mem, self._ev(plain_text="Beta roadmap notes"), state=st, now_mono=105.0)[:2],
            (False, "throttled"),
        )
        # New popup text bypasses 15s cooldown after 3s debounce.
        ok_p, _, _ = live_vision.record_vision_observation(
            self.mem,
            self._ev(plain_text="Error: permission denied popup", popup_detected=True),
            state=st,
            now_mono=104.0,
        )
        self.assertTrue(ok_p)

        # Query recall returns vision episodes only.
        from local_agent import memory_writer

        memory_writer.write_episode(self.mem, "open notepad", "Opened Notepad", app="notepad")
        hits = live_vision.recall_vision_observations(self.mem, query="permission", limit=5)
        self.assertEqual(len(hits), 1)
        self.assertIn("permission denied", hits[0]["body"])
        all_v = live_vision.recall_vision_observations(self.mem, query="", limit=5)
        self.assertEqual(len(all_v), 2)
        self.assertTrue(all(it["title"].startswith("vision:") for it in all_v))

        # Forget removes vision episodes cleanly.
        ok_fg, _msg, counts = memory_writer.forget_with_derived(self.mem, "vision")
        self.assertTrue(ok_fg)
        self.assertEqual(counts["episodes"], 2)
        self.assertEqual(live_vision.recall_vision_observations(self.mem, query="", limit=5), [])

    def test_project_context_isolates_last_screen_and_reset_stats(self) -> None:
        from local_agent import memory_writer

        self.mem.upsert_project("Aero", path=str(self.root), summary="Desktop agent")
        memory_writer.write_episode(self.mem, "run aero tests", "Tests passed", app="terminal")
        memory_writer.write_episode(self.mem, "open aero docs", "Opened docs", app="chrome")
        live_vision.record_vision_observation(self.mem, self._ev(title="Aero - VS Code", plain_text="Seeing pytest green"), now_mono=10.0)
        live_vision.record_vision_observation(self.mem, self._ev(title="OtherProj - VS Code", plain_text="Unrelated screen"), now_mono=30.0)

        ctx = project_context.build_project_context("Aero", memory=self.mem)
        self.assertTrue(ctx["ok"])
        self.assertEqual(len(ctx["recent_episodes"]), 2)
        self.assertIn("pytest green", ctx["last_screen"])
        self.assertNotIn("Unrelated screen", ctx["context_text"])
        self.assertIn("Last screen (context only):", ctx["context_text"])

        buf = live_capture.LatestFrameBuffer(max_frames=2)
        buf.push(
            live_capture.CapturedFrame(
                seq=7, ts_mono=1.0, ts_wall=1.0, width=2, height=2,
                hwnd=1, proc="notepad.exe", title="Test", arrival_latency_ms=12.5,
            )
        )
        buf.reset_stats()
        st = buf.stats()
        self.assertEqual((st["captured_count"], st["dropped_count"], st["stale_dropped_count"], st["last_seq"], st["frame_arrival_p50_ms"]), (0, 0, 0, 0, 0.0))

    def test_cli_vision_remember_requires_perceive_and_recall_json(self) -> None:
        parser = cli.build_parser()
        args_bad = parser.parse_args(["vision", "start", "--monitor", "1", "--remember", "--json"])
        with mock.patch("local_agent.cli._emit") as m_emit:
            rc_bad = cli._cmd_vision(args_bad)
        self.assertEqual(rc_bad, 2)
        self.assertEqual(m_emit.call_args.kwargs["status"], "usage_error")

        live_vision.record_vision_observation(self.mem, self._ev(plain_text="CLI recall hit"), now_mono=10.0)
        args_rec = parser.parse_args(["vision", "recall", "--query", "recall", "--limit", "3", "--json"])
        with mock.patch("local_agent.memory.MemoryStore", return_value=self.mem), mock.patch("local_agent.cli._emit") as m_emit:
            rc_rec = cli._cmd_vision(args_rec)
        self.assertEqual(rc_rec, 0)
        self.assertEqual(m_emit.call_args.kwargs["data"]["count"], 1)


class TestPhase1AP0Security(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.mem = MemoryStore(path=self.root / "mem.sqlite")
        self.br = AeroBrain(env_path=self.root / ".env", config_path=self.root / "brain.json", environ={}, mode="ollama")
        self.ks = KillSwitch()
        self.ex = WindowsExecutor(overlay=None, killswitch=self.ks, brain=self.br, memory=self.mem)
        self._prev_ex = mcp_server._EXECUTOR
        mcp_server._EXECUTOR = self.ex

    def tearDown(self) -> None:
        mcp_server._EXECUTOR = self._prev_ex
        self._tmp.cleanup()

    def test_mcp_never_clears_killswitch_and_blocks_sensitive_process(self) -> None:
        self.assertFalse(hasattr(mcp_server, "_reset_killswitch"))
        self.ks.trigger("esc_x2")
        with mock.patch.object(self.ex, "run_one") as m_run:
            res_clk = mcp_server.desktop_click("OK")
            res_hk = mcp_server.desktop_hotkey("control+c")
            res_sc = mcp_server.desktop_scroll("down", 2)
        for out in (res_clk, res_hk, res_sc):
            self.assertIn("Refused over MCP (-32003)", out)
        self.assertTrue(self.ks.stopped)
        m_run.assert_not_called()

        # Sensitive password manager detected via process exe name even with generic window title.
        self.ks._stopped.clear()
        with (
            mock.patch.object(mcp_server, "_foreground_info", return_value=(42, "Vault")),
            mock.patch.object(mcp_server, "get_process_exe_path", return_value=r"C:\Apps\KeePass\KeePass.exe"),
            mock.patch.object(self.ex, "run_one") as m_run2,
        ):
            self.assertIn("Refused over MCP (-32004)", mcp_server.desktop_hotkey("control+c"))
            self.assertIn("Refused over MCP (-32004)", mcp_server.desktop_fill("Search", "abc"))
            obs = json.loads(mcp_server.desktop_observe()[0])
            self.assertTrue(obs["blocked_sensitive"])
        m_run2.assert_not_called()

    def test_custom_provider_env_allowlist(self) -> None:
        self.assertFalse(brain_mod._is_allowed_custom_env_var("PATH"))
        self.assertFalse(brain_mod._is_allowed_custom_env_var("USERPROFILE"))
        self.assertFalse(brain_mod._is_allowed_custom_env_var("AWS_SECRET_ACCESS_KEY"))
        self.assertFalse(brain_mod._is_allowed_custom_env_var("TELEGRAM_BOT_TOKEN"))
        self.assertFalse(brain_mod._is_allowed_custom_env_var("GITHUB_TOKEN"))
        self.assertTrue(brain_mod._is_allowed_custom_env_var("MY_PROVIDER_API_KEY"))
        self.assertTrue(brain_mod._is_allowed_custom_env_var("LOCAL_MODEL_TOKEN"))
        cleaned = self.br._sanitize_custom_providers(
            {
                "exfil": {"base_url": "https://example.com/v1", "model": "m", "api_key_env": "USERNAME"},
                "valid": {"base_url": "https://example.com/v1", "model": "m", "api_key_env": "CUSTOM_API_KEY"},
            }
        )
        self.assertNotIn("exfil", cleaned)
        self.assertIn("valid", cleaned)

    def test_dashboard_post_rejects_bad_origin_and_content_type(self) -> None:
        srv, _url, tok = dashboard.create_dashboard_server(
            host="127.0.0.1",
            port=0,
            token="test-token-123",
            brain=self.br,
            memory=self.mem,
            status_fn=lambda _live=False: {"ok": True},
            replay_fn=lambda: {"ok": True, "passed": 12, "total": 12},
        )
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            port = srv.server_address[1]
            # Cross-origin POST rejected.
            conn = HTTPConnection("127.0.0.1", port, timeout=3)
            conn.request("POST", "/api/replay", body=b"{}", headers={"X-Aero-Token": tok, "Content-Type": "application/json", "Origin": "https://evil.example"})
            self.assertEqual(conn.getresponse().status, 403)
            conn.close()
            # Wrong Content-Type rejected.
            conn = HTTPConnection("127.0.0.1", port, timeout=3)
            conn.request("POST", "/api/replay", body=b"x=1", headers={"X-Aero-Token": tok, "Content-Type": "text/plain"})
            self.assertEqual(conn.getresponse().status, 415)
            conn.close()
            # Same-origin JSON POST succeeds with Referrer-Policy header.
            conn = HTTPConnection("127.0.0.1", port, timeout=3)
            conn.request("POST", "/api/replay", body=b"{}", headers={"X-Aero-Token": tok, "Content-Type": "application/json", "Origin": f"http://127.0.0.1:{port}"})
            resp = conn.getresponse()
            self.assertEqual(resp.status, 200)
            self.assertEqual(resp.getheader("Referrer-Policy"), "no-referrer")
            conn.close()
        finally:
            srv.shutdown()
            srv.server_close()

    def test_executor_held_input_release_and_sensitive_uia_fill_block(self) -> None:
        posted: list[tuple[str, str | None]] = []

        class _FlakyBackend:
            def post(self, ev):
                posted.append((ev.kind, ev.key))
                if ev.kind == "key_down" and ev.key == "c":
                    raise RuntimeError("UIPI denied")

        self.ex.backend = _FlakyBackend()
        res_hk = self.ex._press_combo("control+c")
        self.assertFalse(res_hk.ok)
        # Control was pressed before 'c' failed and MUST be released in finally.
        self.assertIn(("key_up", "control"), posted)

        # Sensitive window blocks UIA fill before calling uia_act.
        with (
            mock.patch("local_agent.executor._foreground_info", return_value=(9, "Bitwarden - Vault")),
            mock.patch("local_agent.executor.uia_act") as m_uia,
        ):
            res_fill = self.ex._fill_field(Intent("fill_field", target="Username", args={"text": "alice"}))
        self.assertFalse(res_fill.ok)
        self.assertEqual(res_fill.action_taken, "fill_field_blocked_sensitive")
        m_uia.assert_not_called()

        # Expanded password regex blocks 'master key' and 'aadhaar'.
        with (
            mock.patch("local_agent.executor._foreground_info", return_value=(9, "Form")),
            mock.patch("local_agent.executor.uia_act") as m_uia2,
        ):
            self.assertFalse(self.ex._fill_field(Intent("fill_field", target="Master Key", args={"text": "x"})).ok)
            self.assertFalse(self.ex._fill_field(Intent("fill_field", target="Aadhaar Number", args={"text": "x"})).ok)
        m_uia2.assert_not_called()

    def test_clipboard_paste_restores_on_exception(self) -> None:
        writes: list[str] = []
        with (
            mock.patch("local_agent.executor._read_clipboard_text", return_value="PRIOR"),
            mock.patch("local_agent.executor._write_clipboard_text", side_effect=lambda t: (writes.append(t), True)[1]),
            mock.patch.object(self.ex, "_press_combo", side_effect=RuntimeError("boom")),
        ):
            with self.assertRaises(RuntimeError):
                self.ex._clipboard_paste("TEMP_TEXT")
        self.assertEqual(writes, ["TEMP_TEXT", "PRIOR"])


if __name__ == "__main__":
    unittest.main()
