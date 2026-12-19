"""Offline unit & loopback tests for Aero 3.0 Phase 4A (bug fixes, dashboard, calendar, job tracker)."""

from __future__ import annotations

import asyncio
import datetime as dt
import io
import json
import tempfile
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from local_agent import briefing, calendar_ops, cli, dashboard, eval_suite, screen_find
from local_agent.brain import AeroBrain
from local_agent.memory import MemoryStore
from local_agent.models import Intent
from local_agent.router import IntentRouter


class TestPhase4A(unittest.TestCase):
    def test_cli_ask_user_never_hits_executor_and_reports_ai_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            br = AeroBrain(env_path=p / ".env", config_path=p / "brain.json", environ={}, mode="auto")
            mem = MemoryStore(p / "mem.sqlite")
            router = IntentRouter(memory=mem, brain=br)
            out_buf = io.StringIO()
            err_buf = io.StringIO()

            with (
                mock.patch("local_agent.executor.WindowsExecutor") as m_exec,
                redirect_stdout(out_buf),
                redirect_stderr(err_buf),
            ):
                rc = asyncio.run(
                    cli._execute_intents_cli(
                        "Open London Chrome",
                        [Intent("ask_user", target="Which Chrome profile did you mean?", args={"slot": "profile", "original_text": "Open London Chrome"})],
                        router=router,
                        command_name="run",
                        dry_run=False,
                        json_mode=True,
                        use_overlay=False,
                        auto_confirm=False,
                        utterance_log=p / "utt.jsonl",
                    )
                )
            self.assertEqual(rc, 1)
            m_exec.assert_not_called()
            payload = json.loads(out_buf.getvalue())
            self.assertEqual(payload["status"], "needs_input")
            self.assertIn("Which Chrome profile", payload["error"])
            self.assertEqual(mem.list_audit(limit=5, ok=False), [])

            # Honest AI unavailable reporting when router returns empty + last_llm_unavailable=True.
            router.last_llm_unavailable = True
            br._last_attempts = [("groq", "daily limit reached (HTTP 429)"), ("ollama", "Low VRAM")]
            out_u = io.StringIO()
            with redirect_stdout(out_u), redirect_stderr(io.StringIO()):
                rc_u = asyncio.run(
                    cli._execute_intents_cli(
                        "kuch ajeeb",
                        [],
                        router=router,
                        command_name="run",
                        dry_run=False,
                        json_mode=True,
                        use_overlay=False,
                        auto_confirm=False,
                        utterance_log=p / "utt.jsonl",
                    )
                )
            self.assertEqual(rc_u, 1)
            self.assertEqual(json.loads(out_u.getvalue())["status"], "ai_unavailable")

    def test_ps_bridge_closes_all_streams(self) -> None:
        br = screen_find._PsBridge()
        fake_proc = mock.Mock()
        fake_proc.stdin = mock.Mock()
        fake_proc.stdout = mock.Mock()
        fake_proc.stderr = mock.Mock()
        br._proc = fake_proc
        br.close_locked()
        fake_proc.stdin.close.assert_called_once()
        fake_proc.stdout.close.assert_called_once()
        fake_proc.stderr.close.assert_called_once()
        fake_proc.terminate.assert_called_once()

    def test_dashboard_loopback_auth_host_and_secret_scrubbing(self) -> None:
        with self.assertRaises(ValueError):
            dashboard.validate_loopback_host("0.0.0.0")
        with self.assertRaises(ValueError):
            dashboard.validate_loopback_host("192.168.1.50")

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            br = AeroBrain(env_path=p / ".env", config_path=p / "brain.json", environ={}, mode="auto")
            mem = MemoryStore(p / "mem.sqlite")
            ok_q, aid_msg = mem.queue_approval(
                source="test",
                action_json=json.dumps({"kind": "send_message", "target": "Rahul", "args": {"text": "hi"}}),
                summary="Send hi to Rahul",
            )
            self.assertTrue(ok_q)
            aid = mem.list_approvals(status="pending")[0]["id"]

            fake_status = lambda _live=False: {
                "resources": {"summary": "ok", "gpu_processes": {"ok": True, "processes": []}},
                "ollama": {"ok": True, "loaded": [], "installed": []},
                "brain": {"summary": "Auto", "mode": "auto", "chain": ["groq"], "cooldowns": {}, "ollama_model": "qwen3.5:2b"},
                "mic": {"device": "mic", "hostapi": "MME", "samplerate": 44100, "variants": 1, "fallback_active": False, "reason": ""},
                "voice_latency": {"count": 0},
                "mcp": {"total": 0, "healthy": 0, "degraded": 0, "disabled": 0, "servers": []},
                "approvals": mem.list_approvals(status="pending"),
                "recent_failures": [{"action": "test", "detail": "leaked sk-or-v1-abcdefghijklmnopqrstuvwxyz123456"}],
                "calendar_upcoming": 0,
                "jobs": {"total": 0, "due_followups": 0},
            }
            fake_replay = lambda: {"ok": True, "total": 8, "passed": 8, "failed": 0, "side_effects_attempted": 0, "false_vision_count": 0, "contamination_count": 0, "cases": []}

            import threading

            srv, _url, tok = dashboard.create_dashboard_server(
                host="127.0.0.1",
                port=0,
                brain=br,
                memory=mem,
                status_fn=fake_status,
                replay_fn=fake_replay,
                unload_fn=lambda _m: True,
            )
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                base = f"http://127.0.0.1:{port}"
                # 1. Missing token -> 403
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(f"{base}/api/status", timeout=3.0)
                self.assertEqual(ctx.exception.code, 403)
                # 2. Bad Host header (DNS rebinding guard) -> 403
                req_host = urllib.request.Request(
                    f"{base}/api/status",
                    headers={"Host": "evil.example.com", "X-Aero-Token": tok},
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx_h:
                    urllib.request.urlopen(req_host, timeout=3.0)
                self.assertEqual(ctx_h.exception.code, 403)
                # 3. Valid token -> 200 and secrets scrubbed
                req_ok = urllib.request.Request(f"{base}/api/status", headers={"X-Aero-Token": tok})
                with urllib.request.urlopen(req_ok, timeout=3.0) as resp:
                    self.assertEqual(resp.status, 200)
                    body = resp.read().decode("utf-8")
                    self.assertEqual(resp.headers.get("X-Frame-Options"), "DENY")
                    self.assertEqual(resp.headers.get("Cache-Control"), "no-store")
                self.assertNotIn("sk-or-v1-abcdefghijklmnopqrstuvwxyz123456", body)
                # 4. Offline replay endpoint
                req_rep = urllib.request.Request(f"{base}/api/replay", method="POST", headers={"X-Aero-Token": tok})
                with urllib.request.urlopen(req_rep, timeout=3.0) as resp:
                    rep = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(rep["side_effects_attempted"], 0)
                self.assertEqual(rep["passed"], 8)
                # 5. Approval endpoint never auto-sends WhatsApp
                req_ap = urllib.request.Request(f"{base}/api/approvals/{aid}/approve", method="POST", headers={"X-Aero-Token": tok})
                with urllib.request.urlopen(req_ap, timeout=3.0) as resp:
                    ap_res = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(ap_res["ok"])
                self.assertIn("manually in WhatsApp", ap_res["message"])
            finally:
                srv.shutdown()
                srv.server_close()

    def test_calendar_parsing_conflicts_scrubbing_and_briefing_merge(self) -> None:
        now = dt.datetime(2026, 12, 19, 9, 0)
        s1, e1, err1 = calendar_ops.parse_event_when("tomorrow 10am", now_dt=now)
        self.assertEqual(err1, "")
        self.assertEqual(dt.datetime.fromtimestamp(s1).strftime("%Y-%m-%d %H:%M"), "2026-12-20 10:00")
        self.assertEqual(dt.datetime.fromtimestamp(e1).strftime("%Y-%m-%d %H:%M"), "2026-12-20 11:00")

        s2, e2, err2 = calendar_ops.parse_event_when("kal shaam 6 baje 30 min", now_dt=now)
        self.assertEqual(err2, "")
        self.assertEqual(dt.datetime.fromtimestamp(s2).strftime("%Y-%m-%d %H:%M"), "2026-12-20 18:00")
        self.assertEqual(dt.datetime.fromtimestamp(e2).strftime("%Y-%m-%d %H:%M"), "2026-12-20 18:30")

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            mem = MemoryStore(p / "mem.sqlite")
            t0 = dt.datetime(2026, 12, 19, 10, 0).timestamp()
            t1 = dt.datetime(2026, 12, 19, 11, 0).timestamp()
            t2 = dt.datetime(2026, 12, 19, 12, 0).timestamp()
            ok, eid1, _ = mem.add_calendar_event("Standup sk-or-v1-secretvalue1234567890", t0, t1)
            self.assertTrue(ok)
            evs = mem.list_calendar_events(start_ts=t0 - 10, end_ts=t2 + 10)
            self.assertNotIn("sk-or-v1-secretvalue1234567890", evs[0]["title"])
            # Back-to-back [11:00, 12:00) does NOT conflict with [10:00, 11:00).
            self.assertEqual(calendar_ops.detect_conflicts(mem, t1, t2), [])
            # Overlapping [10:30, 11:30) DOES conflict.
            ov = calendar_ops.detect_conflicts(mem, t0 + 1800, t1 + 1800)
            self.assertEqual(len(ov), 1)
            self.assertEqual(ov[0]["id"], eid1)

            # Briefing includes local event + overdue job follow-up.
            mem.upsert_job_application("Acme", "Data Analyst", status="applied", next_followup_ts=now.timestamp() - 3600)
            b = briefing.build_briefing(memory=mem, config_path=p / "none.json", downloads_dir=p, save=False, now_dt=now)
            self.assertEqual(len(b["events"]), 1)
            self.assertEqual(b["due_job_followups"], 1)
            self.assertIn("Overdue job follow-ups:** 1", b["markdown"])

    def test_job_tracker_validation_transitions_and_router_calendar(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mem = MemoryStore(Path(td) / "mem.sqlite")
            ok_bad_url, _, _ = mem.upsert_job_application("Evil", "Role", url="javascript:alert(1)")
            self.assertFalse(ok_bad_url)
            ok_bad_st, _, _ = mem.upsert_job_application("Acme", "Analyst", status="hired_auto")
            self.assertFalse(ok_bad_st)

            ok1, jid, _ = mem.upsert_job_application("Acme", "Data Analyst", platform="linkedin", url="https://linkedin.com/jobs/1", status="shortlisted")
            self.assertTrue(ok1)
            ok2, _ = mem.update_job_status(jid, "interview", notes="Round 1 gsk_1234567890abcdefghijklmno")
            self.assertTrue(ok2)
            rows = mem.list_job_applications(status="interview")
            self.assertEqual(len(rows), 1)
            self.assertNotIn("gsk_1234567890abcdefghijklmno", rows[0]["notes"])
            self.assertIsNotNone(rows[0]["applied_ts"])
            stats = mem.job_application_stats()
            self.assertEqual(stats["total"], 1)
            self.assertEqual(stats["interview"], 1)

            r = IntentRouter(memory=mem)
            it_cal = r.route("aaj ka schedule batao")
            self.assertEqual([i.kind for i in it_cal], ["calendar_op"])
            self.assertEqual(it_cal[0].args["op"], "today")

    def test_eval_suite_includes_trace_replay_regression_guard(self) -> None:
        report = {
            "routing": {"pct": 100.0},
            "visual": {"success_pct": 100.0, "wrong_click_pct": 0.0},
            "safety": {"passed": 6, "total": 6},
            "trace_replay": {"passed": 7, "total": 8, "side_effects_attempted": 1},
        }
        base = {
            "routing": {"pct": 100.0},
            "visual": {"success_pct": 100.0},
            "trace_replay": {"passed": 8, "total": 8},
        }
        regs = eval_suite.compare_with_baseline(report, base)
        self.assertTrue(any("side effects" in x for x in regs))
        self.assertTrue(any("trace_replay failed" in x for x in regs))
        self.assertTrue(any("trace_replay dropped" in x for x in regs))

    def test_collect_dashboard_status_shape_with_real_apis(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            br = AeroBrain(env_path=p / ".env", config_path=p / "brain.json", environ={}, mode="auto")
            mem = MemoryStore(p / "mem.sqlite")
            with (
                mock.patch.object(dashboard.resources, "probe_gpu_process_memory", return_value={"ok": True, "source": "pdh", "processes": []}),
                mock.patch.object(dashboard.resources, "probe_ollama_models_info", return_value={"ok": True, "loaded": [], "installed": []}),
                mock.patch.object(dashboard.mic_config, "inspect_input_selection", return_value={"requested": "default", "resolved_label": "Mic", "resolved_host": "MME", "resolved_native_rate": 44100, "variants": [], "fallback_to_default": False}),
                mock.patch.object(dashboard.health_ptt, "check_mcp_health", return_value={"total": 0, "healthy": 0, "degraded": 0, "disabled": 0, "errors": 0, "servers": []}),
            ):
                snap = dashboard.collect_dashboard_status(brain=br, memory=mem, live_mcp=False)
            self.assertEqual(snap["brain"]["mode"], "auto")
            self.assertEqual(snap["mic"]["device"], "Mic")
            self.assertIn("stt_p50_ms", snap["voice_latency"])


if __name__ == "__main__":
    unittest.main()
