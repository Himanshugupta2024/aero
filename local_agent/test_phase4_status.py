"""Phase 4 failing-first tests: separated opened/inspected/prepared/submitted & honest partial/needs_input status."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_agent.job_assistant import prepare_suitable_applications, search_jobs, verify_submission_evidence


class TestPhase4StatusSeparation(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.sess_path = Path(self._tmp.name) / "job_session.json"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_01_search_opened_with_zero_inspected_is_partial_not_ok(self) -> None:
        with mock.patch("webbrowser.open_new_tab", return_value=True):
            res = search_jobs(
                "AutoCAD",
                location="Mohali",
                platforms=["linkedin"],
                open_browser=True,
                save_report=False,
                session_path=self.sess_path,
                raw_leads=[],
            )
        # Opened the tab, but 0 listings were inspected -> MUST report partial, NOT full ok!
        self.assertEqual(res.get("status"), "partial")
        self.assertFalse(res.get("ok"))
        st = res.get("phase_status", {})
        self.assertTrue(st.get("opened"))
        self.assertFalse(st.get("inspected"))
        self.assertFalse(st.get("prepared"))
        self.assertFalse(st.get("submitted"))

    def test_02_search_with_inspected_relevant_listings_shows_inspected_true(self) -> None:
        leads = [
            {
                "title": "AutoCAD Designer",
                "company": "Acme CAD",
                "location": "Mohali",
                "description": "AutoCAD drafting role in Mohali",
                "source": "linkedin",
                "url": "https://www.linkedin.com/jobs/view/111",
                "inspected": True,
            }
        ]
        with mock.patch("webbrowser.open_new_tab", return_value=True):
            res = search_jobs(
                "AutoCAD",
                location="Mohali",
                platforms=["linkedin"],
                open_browser=True,
                save_report=False,
                session_path=self.sess_path,
                raw_leads=leads,
            )
        self.assertTrue(res.get("ok"))
        self.assertEqual(res.get("status"), "ok")
        st = res.get("phase_status", {})
        self.assertTrue(st.get("opened"))
        self.assertTrue(st.get("inspected"))
        self.assertFalse(st.get("prepared"))
        self.assertFalse(st.get("submitted"))

    def test_03_prepare_with_zero_selected_is_needs_input_and_with_selected_is_prepared_not_submitted(self) -> None:
        leads = [
            {
                "title": "AutoCAD Designer",
                "company": "Acme CAD",
                "location": "Mohali",
                "description": "AutoCAD drafting role in Mohali",
                "source": "linkedin",
                "url": "https://www.linkedin.com/jobs/view/222",
                "inspected": True,
            }
        ]
        with mock.patch("webbrowser.open_new_tab", return_value=True):
            search_jobs("AutoCAD", location="Mohali", platforms=["linkedin"], open_browser=False, save_report=False, session_path=self.sess_path, raw_leads=leads)
        # No selected job -> needs_input
        r_none = prepare_suitable_applications(session_path=self.sess_path, selected_only=True)
        self.assertFalse(r_none["ok"])
        self.assertEqual(r_none.get("status"), "needs_input")
        st0 = r_none.get("phase_status", {})
        self.assertFalse(st0.get("prepared"))
        self.assertFalse(st0.get("submitted"))

        # Select one job -> prepared=True, submitted=False, status=needs_input (awaiting user review/approval!)
        raw = json.loads(self.sess_path.read_text(encoding="utf-8"))
        raw["selected_job"] = leads[0]
        raw["workflows"][raw["workflow_id"]]["selected_job"] = leads[0]
        self.sess_path.write_text(json.dumps(raw), encoding="utf-8")
        r_sel = prepare_suitable_applications(session_path=self.sess_path, selected_only=True)
        self.assertTrue(r_sel["ok"])
        self.assertEqual(r_sel.get("status"), "needs_input")
        st1 = r_sel.get("phase_status", {})
        self.assertTrue(st1.get("inspected"))
        self.assertTrue(st1.get("prepared"))
        self.assertFalse(st1.get("submitted"))

    def test_04_submitted_only_true_with_approval_and_confirmation_evidence(self) -> None:
        v_no = verify_submission_evidence(user_approved=False, confirmation_id="CONF-12345")
        self.assertFalse(v_no["verified_submitted"])
        self.assertEqual(v_no.get("status"), "needs_input")

        v_ok = verify_submission_evidence(user_approved=True, confirmation_id="CONF-12345")
        self.assertTrue(v_ok["verified_submitted"])
        self.assertEqual(v_ok.get("status"), "ok")
        self.assertTrue(v_ok.get("phase_status", {}).get("submitted"))

    def test_05_executor_job_search_preserves_partial_status_and_phase_flags(self) -> None:
        from local_agent.executor import WindowsExecutor
        from local_agent.models import Intent

        ex = WindowsExecutor(overlay=None, killswitch=mock.Mock(stopped=False), brain=None, memory=None)  # type: ignore[arg-type]
        fake_res = {
            "ok": False,
            "status": "partial",
            "workflow_id": "jw-1",
            "workflow_state": "SEARCH_STARTED",
            "stage": "search_opened_no_leads",
            "role": "AutoCAD",
            "location": "Mohali",
            "urls": [],
            "listings": [],
            "collected_count": 0,
            "inspected_count": 0,
            "phase_status": {"opened": True, "inspected": False, "prepared": False, "submitted": False},
            "message": "Opened Linkedin job search for 'AutoCAD' in Mohali [status=partial]. 0 live listings inspected yet.",
        }
        with mock.patch("local_agent.job_assistant.search_jobs", return_value=fake_res):
            out = ex._job_search(Intent("job_search", target="AutoCAD", args={"location": "Mohali", "platforms": ["linkedin"]}))
        self.assertFalse(out.ok)
        self.assertEqual(out.data["status"], "partial")
        self.assertEqual(out.data["phase_status"], {"opened": True, "inspected": False, "prepared": False, "submitted": False})


if __name__ == "__main__":
    unittest.main()
