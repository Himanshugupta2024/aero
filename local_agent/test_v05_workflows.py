"""Comprehensive offline unit tests for Aero v0.5 core workflows."""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from local_agent import cdp_client, dev_copilot, job_assistant, site_search, watch_history
from local_agent.app_index import AppIndex
from local_agent.brain import AeroBrain
from local_agent.memory import MemoryStore
from local_agent.models import Intent
from local_agent.router import IntentRouter


class TestSiteSearchAndWebAI(unittest.TestCase):
    def test_app_index_resolves_google_gemini_and_vendor_prefixes(self) -> None:
        idx = AppIndex()
        self.assertEqual(idx.resolve_url("google gemini"), "https://gemini.google.com")
        self.assertEqual(idx.resolve_url("gemini ai"), "https://gemini.google.com")
        self.assertEqual(idx.resolve_url("openai chatgpt"), "https://chatgpt.com")
        self.assertEqual(idx.resolve_url("anthropic claude"), "https://claude.ai")
        self.assertEqual(idx.resolve_url("naukri"), "https://www.naukri.com")
        self.assertEqual(idx.resolve_url("internshala"), "https://internshala.com")
        self.assertEqual(idx.resolve_url("google maps"), "https://maps.google.com")

    def test_site_search_urls_india_defaults_and_fallback(self) -> None:
        amz = site_search.build_site_search_url("amazon", "wireless mouse")
        self.assertTrue(amz["ok"])
        self.assertEqual(amz["mode"], "direct_url")
        self.assertIn("amazon.in/s?k=wireless+mouse", amz["url"])

        fk = site_search.build_site_search_url("flipkart.com", "laptop")
        self.assertTrue(fk["ok"])
        self.assertIn("flipkart.com/search?q=laptop", fk["url"])

        nk = site_search.build_site_search_url("naukri", "Python Developer")
        self.assertTrue(nk["ok"])
        self.assertIn("naukri.com/python-developer-jobs", nk["url"])

        dom = site_search.build_site_search_url("docs.python.org", "pathlib")
        self.assertTrue(dom["ok"])
        self.assertEqual(dom["mode"], "google_site_fallback")
        self.assertIn("site%3Adocs.python.org", dom["url"])

        unk = site_search.build_site_search_url("randomsite", "shoes")
        self.assertFalse(unk["ok"])
        self.assertEqual(unk["mode"], "cdp_search")

    def test_router_web_ai_site_search_resume_and_secret_refusal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            r = IntentRouter(
                AppIndex(),
                brain=AeroBrain(env_path=p / ".env", config_path=p / "b.json", environ={}, mode="ollama"),
                memory=MemoryStore(path=p / "m.sqlite"),
            )
            it1 = r.route("Can you generate car image on Google Gemini?")
            self.assertEqual(len(it1), 1)
            self.assertEqual(it1[0].kind, "open_url")
            self.assertEqual(it1[0].args.get("web_ai_prompt"), "Generate an image of car")
            self.assertEqual(it1[0].args.get("copy_prompt"), "Generate an image of car")

            it2 = r.route("generate logo on google gemini")
            self.assertEqual(len(it2), 1)
            self.assertEqual(it2[0].kind, "open_url")
            self.assertIn("logo", str(it2[0].args.get("web_ai_prompt")).lower())

            it3 = r.route("gemini par resume banao")
            self.assertEqual(len(it3), 1)
            self.assertEqual(it3[0].kind, "open_url")
            self.assertIn("resume", str(it3[0].args.get("copy_prompt")).lower())

            sec = r.route("ask chatgpt my password is secret123")
            self.assertEqual(len(sec), 1)
            self.assertEqual(sec[0].kind, "answer")
            self.assertNotIn("secret123", sec[0].target)

            ss = r.route("search wireless mouse on amazon")
            self.assertEqual(len(ss), 1)
            self.assertEqual(ss[0].kind, "site_search")
            self.assertEqual(ss[0].args["site"], "amazon")
            self.assertEqual(ss[0].args["query"], "wireless mouse")

            rv = r.route("kal jo video dekh rahe the wo chalao")
            self.assertEqual(len(rv), 1)
            self.assertEqual(rv[0].kind, "resume_media")
            self.assertEqual(rv[0].args["day_offset"], 1)

            jb = r.route("search python jobs on naukri")
            self.assertEqual(len(jb), 1)
            self.assertEqual(jb[0].kind, "job_search")

            jp = r.route("prefill this linkedin job application")
            self.assertEqual(len(jp), 1)
            self.assertEqual(jp[0].kind, "job_prefill")

            # Verify soft AI URL resolution + copy_prompt seeding on multi-step LLM plan
            resolved = r._resolve_llm_pick(
                {
                    "steps": [
                        {"tool": "open_url", "arg": "google gemini"},
                        {"tool": "goal_task", "arg": "Generate a red car image"},
                    ]
                },
                raw_text="generate red car image on google gemini",
            )
            self.assertTrue(resolved)
            self.assertEqual(resolved[0].kind, "open_url")
            self.assertEqual(resolved[0].args.get("copy_prompt"), "Generate a red car image")
            self.assertEqual(resolved[0].args.get("web_ai_prompt"), "Generate a red car image")


class TestWatchHistoryAndResume(unittest.TestCase):
    def test_watch_history_crud_dedupe_secret_guard_and_yesterday_resume(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mem = MemoryStore(path=Path(td) / "mem.sqlite")
            now = time.time()
            yesterday = now - 86400.0
            # Existing table compatibility + new watch_history table
            self.assertTrue(mem.record_watch("video", "Python Tutorial", "https://www.youtube.com/watch?v=abc123", position_sec=145, app="chrome_cdp", ts=yesterday))
            # Secret blocked
            self.assertFalse(mem.record_watch("video", "Login OTP 123456", "https://www.youtube.com/watch?v=bad", position_sec=10, ts=now))
            # Dedupe within 30 min updates position
            self.assertTrue(mem.record_watch("video", "Today Vid", "https://www.youtube.com/watch?v=today1", position_sec=20, app="chrome_cdp", ts=now - 60))
            self.assertTrue(mem.record_watch("video", "Today Vid", "https://www.youtube.com/watch?v=today1", position_sec=95, app="chrome_cdp", ts=now))
            rows = mem.list_watch_history(kind="video")
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["position_sec"], 95)

            res = watch_history.resolve_resume_video(mem, day_offset=1, history_paths=[], now_ts=now)
            self.assertTrue(res["ok"])
            self.assertEqual(res["source"], "watch_history")
            self.assertTrue(res["exact_day"])
            self.assertIn("t=145s", res["target"])

    def test_chrome_history_readonly_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            mem = MemoryStore(path=td_p / "mem.sqlite")
            hist = td_p / "History"
            conn = sqlite3.connect(str(hist))
            now = time.time()
            y_ts = now - 86400.0
            chrome_us = watch_history._unix_to_chrome_us(y_ts)
            conn.execute("CREATE TABLE urls (url TEXT, title TEXT, last_visit_time INTEGER)")
            conn.execute(
                "INSERT INTO urls VALUES (?, ?, ?)",
                ("https://www.youtube.com/watch?v=hist99", "FastAPI Full Course - YouTube", chrome_us),
            )
            conn.commit()
            conn.close()

            res = watch_history.resolve_resume_video(mem, day_offset=1, history_paths=[hist], now_ts=now)
            self.assertTrue(res["ok"])
            self.assertEqual(res["source"], "chrome_history")
            self.assertEqual(res["position_sec"], 0)
            self.assertIn("hist99", res["target"])


class TestCdpHelpersAndJobAndDev(unittest.TestCase):
    def test_cdp_play_youtube_search_and_ai_auth_guard(self) -> None:
        fake_tabs = [{"type": "page", "url": "https://www.youtube.com/results?search_query=lofi", "webSocketDebuggerUrl": "ws://127.0.0.1:9222/page/1"}]
        eval_seq = [
            (True, json.dumps({"clicked": True, "title": "Lofi Hip Hop", "href": "/watch?v=xyz"}), ""),
            (True, json.dumps({"url": "https://www.youtube.com/watch?v=xyz", "title": "Lofi Hip Hop", "hasMedia": True, "playing": True, "paused": False, "currentTime": 3, "duration": 300}), ""),
        ]
        with mock.patch("local_agent.cdp_client.probe_cdp", return_value=fake_tabs), mock.patch("local_agent.cdp_client._cdp_eval", side_effect=eval_seq):
            vp = cdp_client.play_first_youtube_video(timeout_s=1.0)
        self.assertTrue(vp["ok"] and vp["verified"])
        self.assertIn("watch?v=xyz", vp["url"])

        # Web-AI refuses password text before touching CDP
        sec = cdp_client.fill_web_ai_prompt("my password is abc")
        self.assertFalse(sec["ok"])

        # Web-AI pauses on auth wall
        with mock.patch("local_agent.cdp_client.detect_form_fields_and_auth", return_value={"ok": True, "auth_wall": True, "captcha": False, "fields": []}):
            auth = cdp_client.fill_web_ai_prompt("Generate a car image")
        self.assertFalse(auth["ok"])
        self.assertTrue(auth.get("needs_user"))
        self.assertEqual(auth.get("reason"), "login")

    def test_job_profile_safety_and_manual_submit_pause(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            prof_path = Path(td) / "candidate_profile.json"
            bad = job_assistant.save_candidate_profile({"password": "abc"}, path=prof_path)
            self.assertFalse(bad["ok"])
            ok = job_assistant.save_candidate_profile(
                {
                    "full_name": "Himanshu Gupta",
                    "email": "h@example.com",
                    "phone": "+919999999999",
                    "city": "Delhi",
                },
                path=prof_path,
            )
            self.assertTrue(ok["ok"])

            # Captcha stops immediately
            with mock.patch("local_agent.cdp_client.detect_form_fields_and_auth", return_value={"ok": True, "captcha": True, "auth_wall": False, "url": "https://linkedin.com"}):
                cap = job_assistant.prepare_job_application(profile_path=prof_path)
            self.assertFalse(cap["ok"])
            self.assertEqual(cap["status"], "needs_captcha")

            # Safe fields filled, unknown screening question skipped, NEVER submits
            fake_probe = {
                "ok": True,
                "url": "https://www.linkedin.com/jobs/view/123",
                "title": "Python Dev",
                "auth_wall": False,
                "captcha": False,
                "has_submit": True,
                "fields": [
                    {"id": 1, "tag": "input", "type": "email", "label": "Email address", "hasValue": False},
                    {"id": 2, "tag": "input", "type": "text", "label": "Expected salary in USD?", "hasValue": False},
                    {"id": 3, "tag": "input", "type": "text", "label": "First name", "hasValue": False},
                ],
            }
            with (
                mock.patch("local_agent.cdp_client.detect_form_fields_and_auth", return_value=fake_probe),
                mock.patch("local_agent.cdp_client.fill_element", return_value={"ok": True}) as m_fill,
            ):
                res = job_assistant.prepare_job_application(profile_path=prof_path)
            self.assertTrue(res["ok"])
            self.assertEqual(res["status"], "ready_for_manual_submit")
            self.assertEqual(m_fill.call_count, 2)
            self.assertEqual(len(res["skipped"]), 1)
            self.assertIn("manually", res["message"].lower())

    def test_dev_copilot_project_error_location_and_allowlist(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            repo = p / "sample_repo"
            repo.mkdir()
            src_f = repo / "app.py"
            src_f.write_text("print('hi')\nraise ValueError('boom')\n", encoding="utf-8")
            mem = MemoryStore(path=p / "m.sqlite")

            # Verify protected path (e.g. ~/.aero and AppData Temp) is refused by default
            self.assertFalse(dev_copilot.set_active_project(mem, "bad_aero", Path.home() / ".aero")["ok"])
            self.assertFalse(dev_copilot.set_active_project(mem, "bad_tmp", repo)["ok"])

            # Mock safe repo gate for Windows %TEMP% (lives under AppData) while verifying all logic
            with mock.patch("local_agent.dev_copilot._is_safe_repo_path", return_value=True):
                sv = dev_copilot.set_active_project(mem, "sample", repo)
                self.assertTrue(sv["ok"])
                self.assertEqual(dev_copilot.get_active_project(mem)["name"], "sample")

                tb = f'Traceback:\n  File "{src_f}", line 2, in <module>\nValueError: boom'
                loc = dev_copilot.extract_error_location(tb, repo)
                self.assertEqual(loc, {"path": str(src_f.resolve()), "line": 2})

                bad_preset = dev_copilot.run_repo_check(repo, preset="rm_rf")
                self.assertFalse(bad_preset["ok"])

                with mock.patch("local_agent.dev_copilot._shutil.which", return_value="C:/VSCode/code.cmd"), mock.patch("local_agent.dev_copilot.subprocess.Popen") as m_popen:
                    op = dev_copilot.open_in_vscode(src_f, 2)
                self.assertTrue(op["ok"])
                m_popen.assert_called_once()


if __name__ == "__main__":
    unittest.main()
