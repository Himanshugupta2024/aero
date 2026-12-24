"""Focused tests for Debug Chrome CDP launch/attach, login/CAPTCHA stop, scoring, and PARTIAL/NEEDS INPUT badges."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_agent.desktop_app import _run_cmd_result_to_payload, log_quick_command
from local_agent.job_assistant import search_jobs
from local_agent.models import ExecutionResult, Intent
from local_agent.quick_bar import execute_bar_command


class TestCdpJobFlowAndBadges(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.sess_path = Path(self._tmp.name) / "job_session.json"
        self.utt_log = Path(self._tmp.name) / "utterances.jsonl"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_01_launches_debug_chrome_with_cdp_port_and_profile_attaches_and_scores(self) -> None:
        url = "https://www.linkedin.com/jobs/search/?keywords=AutoCAD&location=Mohali"
        probe_seq = [None, [{"url": url, "title": "AutoCAD Jobs in Mohali | LinkedIn"}]]
        fake_list = {
            "ok": True,
            "url": url,
            "elements": [
                {
                    "id": 1,
                    "tag": "a",
                    "label": "AutoCAD Designer | Acme CAD | Mohali",
                    "href": "https://www.linkedin.com/jobs/view/12345/",
                }
            ],
        }
        with (
            mock.patch("local_agent.cdp_client.probe_cdp", side_effect=probe_seq),
            mock.patch("local_agent.cdp_client.launch_debug_chrome", return_value=(True, "Launched debug Chrome", mock.Mock())) as m_launch,
            mock.patch("local_agent.cdp_client.detect_form_fields_and_auth", return_value={"ok": True, "url": url, "title": "AutoCAD Jobs | LinkedIn", "captcha": False, "auth_wall": False}),
            mock.patch("local_agent.cdp_client.list_elements", return_value=fake_list),
            mock.patch("webbrowser.open_new_tab") as m_wb,
            mock.patch("time.sleep", return_value=None),
        ):
            res = search_jobs(
                "AutoCAD",
                location="Mohali",
                platforms=["linkedin"],
                open_browser=True,
                save_report=False,
                session_path=self.sess_path,
                cdp_wait_s=1.0,
            )
        m_launch.assert_called_once()
        m_wb.assert_not_called()
        kw = m_launch.call_args.kwargs
        self.assertEqual(kw["port"], 9222)
        self.assertIn("chrome-debug-profile", str(kw["profile_dir"]).lower())
        self.assertTrue(res["ok"])
        self.assertEqual(res["status"], "ok")
        self.assertTrue(res["cdp_log"]["connected"])
        self.assertEqual(res["cdp_log"]["cards_found"], 1)
        self.assertIn("linkedin.com", res["cdp_log"]["tab_url"])
        self.assertEqual(len(res["listings"]), 1)
        self.assertTrue(res["listings"][0].get("recommendation_reason"))
        self.assertFalse(res["phase_status"]["submitted"])

    def test_02_login_or_captcha_stops_with_needs_input_and_plain_next_step(self) -> None:
        url = "https://www.linkedin.com/jobs/search/?keywords=AutoCAD&location=Mohali"
        for flag, expected_word in (("auth_wall", "sign in"), ("captcha", "captcha")):
            with (
                mock.patch("local_agent.cdp_client.probe_cdp", return_value=[{"url": url, "title": "LinkedIn"}]),
                mock.patch("local_agent.cdp_client.detect_form_fields_and_auth", return_value={"ok": True, "url": url, "title": "LinkedIn", "captcha": flag == "captcha", "auth_wall": flag == "auth_wall"}),
                mock.patch("time.sleep", return_value=None),
            ):
                res = search_jobs("AutoCAD", location="Mohali", platforms=["linkedin"], open_browser=True, save_report=False, session_path=self.sess_path, cdp_wait_s=0.5)
            self.assertFalse(res["ok"])
            self.assertEqual(res["status"], "needs_input")
            self.assertIn(expected_word, res["next_step"].lower())
            self.assertTrue(res["cdp_log"]["connected"])

    def test_03_partial_and_needs_input_forwarded_through_quick_bar_and_desktop_app(self) -> None:
        class _R:
            def route(self, _t: str) -> list[Intent]:
                return [Intent("job_search", target="AutoCAD")]

            def record_outcome(self, *_a: object, **_kw: object) -> None:
                pass

        class _E:
            def run_all(self, *_a: object, **_kw: object) -> list[ExecutionResult]:
                return [ExecutionResult(False, "0 listings inspected", verified=False, data={"status": "partial", "next_step": "Open Debug Chrome and wait for jobs to load."})]

        out = execute_bar_command("find autocad jobs", router=_R(), executor=_E(), dry_run=False, use_llm=False)
        self.assertEqual(out.get("status"), "partial")
        self.assertIn("next_step", out)
        payload = _run_cmd_result_to_payload(out, dry=False)
        self.assertEqual(payload.get("status"), "partial")
        self.assertIn("Open Debug Chrome", payload.get("next_step", ""))
        self.assertTrue(log_quick_command("find autocad jobs", out, path=self.utt_log))
        import json

        rec = json.loads(self.utt_log.read_text(encoding="utf-8").strip())
        self.assertEqual(rec["status"], "partial")


if __name__ == "__main__":
    unittest.main()
