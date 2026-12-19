"""Aero 3.0 Phase 2 integration tests: adapters, CLI, voice, dashboard, safety, and 4 safe assists."""

from __future__ import annotations

import io
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from local_agent import cli, dashboard, skill_registry, social_studio
from local_agent.brain import AeroBrain
from local_agent.executor import WindowsExecutor
from local_agent.memory import MemoryStore
from local_agent.mission_engine import MissionEngine, format_mission_report
from local_agent.models import Intent
from local_agent.router import IntentRouter
from local_agent.task_state import TaskStateStore


class _FakeKillSwitch:
    def __init__(self, stopped: bool = False) -> None:
        self.stopped = stopped


class TestPhase2MissionIntegration(unittest.TestCase):
    def test_skill_registry_headlines_fix_coding_adapters_and_probe(self) -> None:
        reg = skill_registry.build_default_registry()
        names = {s["name"] for s in reg.list_specs()}
        for expected in (
            "coding.branch",
            "coding.edit",
            "coding.check",
            "coding.diff",
            "coding.propose_commit",
            "desktop.media_play",
            "jobs.prefill_assist",
            "social.preview_card",
            "research.headlines",
        ):
            self.assertIn(expected, names)

        # research.headlines calls real news.fetch_google_news_rss (no missing fetch_headlines).
        fake_rss = {"ok": True, "items": [{"title": "AI news"}], "error": ""}
        with mock.patch("local_agent.news.fetch_google_news_rss", return_value=fake_rss) as m_rss:
            out = reg.execute("research.headlines", {"query": "AI", "limit": 1}, {})
        self.assertTrue(out["ok"])
        self.assertEqual(out["count"], 1)
        m_rss.assert_called_once()

        # Probe distinguishes manual handoff / unconfigured CDP rather than claiming all available.
        rows = {r["name"]: r for r in skill_registry.probe_skill_adapters(registry=reg, live=False)}
        self.assertEqual(rows["email.send"]["adapter_mode"], "gated_manual_handoff")
        self.assertFalse(rows["email.send"]["reachable"])
        self.assertEqual(rows["jobs.submit"]["adapter_mode"], "gated_manual_handoff")
        self.assertFalse(rows["social.publish"]["reachable"])

    def test_voice_routing_and_executor_mission_lifecycle_with_killswitch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            mem = MemoryStore(p / "mem.sqlite")
            br = AeroBrain(env_path=p / ".env", config_path=p / "b.json", environ={}, mode="auto")
            r = IntentRouter(memory=mem, brain=br)

            it_job = r.route("Aero, find five AutoCAD jobs in Mohali.")
            self.assertEqual([i.kind for i in it_job], ["mission_op"])
            self.assertEqual(it_job[0].args["op"], "start")
            self.assertIn("AutoCAD", it_job[0].raw_text)

            it_code = r.route("Aero, inspect my FlatFlick project and fix the login bug.")
            self.assertEqual([i.kind for i in it_code], ["mission_op"])

            it_soc = r.route("Aero, prepare a LinkedIn post about my latest project.")
            self.assertEqual([i.kind for i in it_soc], ["mission_op"])

            it_pause = r.route("pause mission")
            self.assertEqual(it_pause[0].args["op"], "pause")

            # Executor clarification for missing repo_path & KillSwitch cancellation.
            store = TaskStateStore(p / "missions.sqlite")
            eng = MissionEngine(store=store, memory=mem, brain=br)
            ex = WindowsExecutor(overlay=None, killswitch=_FakeKillSwitch(False), brain=br, memory=mem)
            with mock.patch("local_agent.mission_engine.MissionEngine", return_value=eng):
                res_cl = ex.run_one(Intent("mission_op", target="fix bug", args={"op": "start", "goal": "inspect my FlatFlick project and fix the login bug"}))
            self.assertFalse(res_cl.ok)
            self.assertEqual(res_cl.action_taken, "mission_clarify")

            # KillSwitch cancels mission run cleanly.
            created = eng.create_and_plan("Prepare a LinkedIn post about Aero 3.0")
            tid = created["task_id"]
            cancelled = eng.run_mission(tid, killswitch=_FakeKillSwitch(True))
            self.assertEqual(cancelled["status"], "CANCELLED")
            rep_txt = format_mission_report(cancelled)
            self.assertIn("CANCELLED", rep_txt)

    def test_cli_task_skills_report_pause_resume_cancel(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            store = TaskStateStore(p / "missions.sqlite")
            mem = MemoryStore(p / "mem.sqlite")
            br = AeroBrain(env_path=p / ".env", config_path=p / "b.json", environ={}, mode="auto")
            eng = MissionEngine(store=store, memory=mem, brain=br)

            m = eng.create_and_plan("Prepare a LinkedIn post about Aero", replay=True)
            tid = m["task_id"]
            eng.pause(tid)

            def _run(argv: list[str]) -> tuple[int, str]:
                buf = io.StringIO()
                with (
                    mock.patch("local_agent.mission_engine.MissionEngine", return_value=eng),
                    mock.patch.object(cli, "MemoryStore", return_value=mem),
                    mock.patch.object(cli, "_make_brain", return_value=br),
                    redirect_stdout(buf),
                    redirect_stderr(io.StringIO()),
                ):
                    rc = cli.main(argv)
                return rc, buf.getvalue()

            rc_sk, out_sk = _run(["task", "skills", "--json"])
            self.assertEqual(rc_sk, 0)
            self.assertGreaterEqual(len(json.loads(out_sk)["data"]), 25)

            rc_rp, out_rp = _run(["task", "report", tid, "--json"])
            self.assertEqual(rc_rp, 0)
            self.assertEqual(json.loads(out_rp)["data"]["task_id"], tid)

            rc_rs, out_rs = _run(["task", "resume", tid, "--replay", "--json"])
            self.assertEqual(rc_rs, 0)
            self.assertEqual(json.loads(out_rs)["status"], "COMPLETED")

    def test_dashboard_mission_controls_auth_and_payload(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            br = AeroBrain(env_path=p / ".env", config_path=p / "b.json", environ={}, mode="auto")
            mem = MemoryStore(p / "mem.sqlite")
            store = TaskStateStore(p / "missions.sqlite")
            eng = MissionEngine(store=store, memory=mem, brain=br)
            m = eng.create_and_plan("Prepare a LinkedIn post about Dashboard", replay=True)
            tid = m["task_id"]

            srv, _url, tok = dashboard.create_dashboard_server(
                host="127.0.0.1",
                port=0,
                brain=br,
                memory=mem,
                status_fn=lambda _live=False: {"missions": [{"task_id": tid}]},
            )
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                base = f"http://127.0.0.1:{port}"
                # Missing token -> 403
                req_no = urllib.request.Request(f"{base}/api/missions/{tid}/pause", method="POST")
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(req_no, timeout=3.0)
                self.assertEqual(ctx.exception.code, 403)

                # With token -> pauses real mission in patched TaskStateStore
                with mock.patch("local_agent.mission_engine.MissionEngine", return_value=eng):
                    req_ok = urllib.request.Request(
                        f"{base}/api/missions/{tid}/pause",
                        method="POST",
                        headers={"X-Aero-Token": tok},
                    )
                    with urllib.request.urlopen(req_ok, timeout=3.0) as resp:
                        body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(body["status"], "PAUSED")
            finally:
                srv.shutdown()
                srv.server_close()

    def test_four_safe_assists_media_card_email_prefill(self) -> None:
        reg = skill_registry.build_default_registry()
        # 1. Media play vague query fails safely; valid query dry-runs YouTube search.
        self.assertFalse(reg.execute("desktop.media_play", {"query": "   "}, {})["ok"])
        med = reg.execute("desktop.media_play", {"query": "Interstellar trailer", "source": "web"}, {"dry_run": True})
        self.assertTrue(med["ok"])
        self.assertIn("youtube.com", med["actual_url"])

        # 2. Offline Pillow PNG card refuses protected path & succeeds on safe temp path.
        bad_card = social_studio.create_preview_card_png("Test", out_path=r"C:\Users\User\.aero\card.png")
        self.assertFalse(bad_card["ok"])
        # Non-AppData safe dir check mocked only for temp file verification via Documents/AeroE2ETemp
        safe_card_dir = Path.home() / "Documents" / "AeroE2ETemp_TestCard"
        card_path = safe_card_dir / "card.png"
        try:
            ok_card = social_studio.create_preview_card_png("Aero 3.0 Showcase", key_points=("291 tests OK", "Local-first"), out_path=card_path)
            self.assertTrue(ok_card["ok"], ok_card)
            self.assertTrue(card_path.is_file() and card_path.stat().st_size > 1000)
        finally:
            if card_path.exists():
                card_path.unlink()
            if safe_card_dir.exists():
                try:
                    safe_card_dir.rmdir()
                except OSError:
                    pass

        # 3. Email draft never auto-sends.
        em = reg.execute("email.draft", {"to": "hr@example.com", "subject": "Hello", "body": "Checking in"}, {"dry_run": True})
        self.assertTrue(em["ok"])
        self.assertFalse(em.get("sent", False))

        # 4. Job prefill assist keeps file upload & submit manual.
        with mock.patch("local_agent.job_assistant.prepare_job_application", return_value={"ok": True, "message": "Prefill ready"}):
            jp = reg.execute("jobs.prefill_assist", {"url_hint": "linkedin"}, {"dry_run": True})
        self.assertTrue(jp["ok"])
        self.assertTrue(jp["manual_file_upload_required"])


if __name__ == "__main__":
    unittest.main()
