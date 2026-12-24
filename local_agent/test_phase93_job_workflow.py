"""Phase 9.3 offline regression tests: active job workflow continuation, CDP inspection, state machine & safety."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_agent import job_assistant
from local_agent.app_index import AppEntry, AppIndex
from local_agent.desktop_app import CommandIdempotencyGuard
from local_agent.executor import WindowsExecutor
from local_agent.memory import MemoryStore
from local_agent.models import Intent
from local_agent.router import IntentRouter


class _DummyKS:
    stopped = False


class _FakeAppIndex(AppIndex):
    def __init__(self) -> None:
        self.entries = {"google chrome": AppEntry("Google Chrome", r"C:\Fake\chrome.exe", "fake")}

    def resolve_browser_exe(self, query: str) -> str:
        return r"C:\Fake\chrome.exe" if "chrome" in (query or "").lower() else ""


class TestPhase93JobWorkflow(unittest.TestCase):
    def setUp(self) -> None:
        self.td = tempfile.TemporaryDirectory()
        self.tmp = Path(self.td.name)
        self.sess = self.tmp / "job_session.json"
        self.mem = MemoryStore(self.tmp / "mem.sqlite")
        self.router = IntentRouter(app_index=_FakeAppIndex(), memory=self.mem)

    def tearDown(self) -> None:
        self.td.cleanup()

    def _seed_autocad_workflow(self, *, leads=None) -> dict:
        with mock.patch.object(job_assistant, "extract_cdp_job_cards", return_value=[]):
            return job_assistant.search_jobs(
                "AutoCAD",
                location="Mohali",
                platforms=["linkedin"],
                job_titles=["AutoCAD Designer", "CAD Drafter"],
                skills=["AutoCAD"],
                raw_leads=leads,
                original_request="chrome me linkedin open karo or autocad ke liye job find karo mohali me",
                open_browser=False,
                save_report=False,
                session_path=self.sess,
            )

    def test_01_initial_autocad_mohali_search_honest_zero_listings_state(self) -> None:
        res = self._seed_autocad_workflow(leads=[])
        self.assertFalse(res["ok"])
        self.assertEqual(res["status"], "partial")
        self.assertEqual(res["workflow_state"], "SEARCH_STARTED")
        self.assertEqual(res["stage"], "search_opened_no_leads")
        self.assertIn("not a completed shortlist", res["message"].lower())
        self.assertTrue(res["workflow_id"].startswith("jw-"))

        ctx = job_assistant.load_active_job_context(session_path=self.sess)
        self.assertEqual(ctx["active_platform"], "linkedin")
        self.assertEqual(ctx["location"], "Mohali")
        self.assertEqual(ctx["search_keywords"], "AutoCAD")

    def test_02_followup_apply_karo_jo_jo_mil_jaye_uses_active_context(self) -> None:
        leads = [
            {
                "title": "AutoCAD Designer",
                "company": "SunGrid Pvt Ltd",
                "location": "Mohali",
                "source": "linkedin",
                "url": "https://www.linkedin.com/jobs/view/101",
                "salary": "₹25,000/month",
                "description": "AutoCAD 2D drawings",
            }
        ]
        self._seed_autocad_workflow(leads=leads)
        with mock.patch.object(self.router, "_has_active_job_context", return_value=True):
            for utt in (
                "apply karo jo jo mil jaye",
                "apply karo",
                "jo suitable mile apply karo",
                "is job ke liye apply karo",
            ):
                its = self.router.route(utt)
                self.assertEqual(len(its), 1, utt)
                self.assertEqual(its[0].kind, "job_workflow", utt)

    def test_03_followup_shortlist_dikhao_and_salary_and_save(self) -> None:
        leads = [
            {
                "title": "AutoCAD Designer",
                "company": "SolarWorks",
                "location": "Mohali",
                "source": "linkedin",
                "url": "https://www.linkedin.com/jobs/view/202",
                "salary": "₹30,000/month",
                "description": "AutoCAD drafting",
            }
        ]
        self._seed_autocad_workflow(leads=leads)
        with mock.patch.object(self.router, "_has_active_job_context", return_value=True):
            self.assertEqual(self.router.route("shortlist dikhao")[0].target, "show_shortlist")
            self.assertEqual(self.router.route("salary kitni hai")[0].target, "check_salary")
            self.assertEqual(self.router.route("ye job save kar do")[0].target, "save_job")
        sal = job_assistant.get_active_job_salary(session_path=self.sess)
        self.assertEqual(sal["salary"], "₹30,000/month")
        sv = job_assistant.save_active_job_listing(session_path=self.sess)
        self.assertEqual(sv["saved_count"], 1)

    def test_04_followup_next_page_and_aur_jobs_never_search_aur(self) -> None:
        self._seed_autocad_workflow(leads=[])
        with mock.patch.object(self.router, "_has_active_job_context", return_value=True):
            self.assertEqual(self.router.route("next page dekho")[0].target, "next_page")
            self.assertEqual(self.router.route("aur jobs find karo")[0].target, "find_more")
        # Even without active context, bare 'aur' must NEVER become a job role keyword (asks role instead).
        with mock.patch.object(self.router, "_has_active_job_context", return_value=False):
            r_aur = self.router.route("aur jobs find karo")
            self.assertTrue(r_aur == [] or (r_aur[0].kind == "ask_user" and r_aur[0].args.get("slot") == "job_role"))
        pg = job_assistant.advance_job_search_page(session_path=self.sess)
        self.assertEqual(pg["page"], 2)
        self.assertIn("start=25", pg["url"])

    def test_05_generic_apply_without_context_does_not_hit_job_workflow(self) -> None:
        with mock.patch.object(self.router, "_has_active_job_context", return_value=False), \
             mock.patch.object(self.router, "_load_stale_job_context", return_value={}):
            r1 = self.router.route("apply karo")
            r2 = self.router.route("apply karo jo jo mil jaye")
            for res in (r1, r2):
                self.assertEqual(len(res), 1)
                self.assertEqual(res[0].kind, "ask_user")
                self.assertEqual(res[0].args.get("slot"), "job_role")

    def test_06_job_context_expiration(self) -> None:
        res = self._seed_autocad_workflow(leads=[])
        self.assertFalse(res["ok"])
        self.assertEqual(res["status"], "partial")
        now = job_assistant.load_job_session(self.sess)["expires_at_ts"] + 5.0
        self.assertEqual(job_assistant.load_active_job_context(session_path=self.sess, now_ts=now), {})

    def test_07_multiple_simultaneous_job_searches(self) -> None:
        r1 = self._seed_autocad_workflow(leads=[])
        with mock.patch.object(job_assistant, "extract_cdp_job_cards", return_value=[]):
            r2 = job_assistant.search_jobs(
                "Python Developer",
                location="Pune",
                platforms=["naukri"],
                open_browser=False,
                save_report=False,
                session_path=self.sess,
            )
        wfs = job_assistant.list_job_workflows(session_path=self.sess)
        ids = {w["workflow_id"] for w in wfs}
        self.assertIn(r1["workflow_id"], ids)
        self.assertIn(r2["workflow_id"], ids)
        self.assertEqual(job_assistant.load_active_job_context(session_path=self.sess, workflow_id=r1["workflow_id"])["location"], "Mohali")
        self.assertEqual(job_assistant.load_active_job_context(session_path=self.sess, workflow_id=r2["workflow_id"])["location"], "Pune")

    def test_08_and_12_cdp_blocked_and_zero_listings_honesty(self) -> None:
        with mock.patch("local_agent.cdp_client.probe_cdp", return_value=None):
            b1 = job_assistant.inspect_cdp_job_listings(url_hint="linkedin")
        self.assertFalse(b1["ok"])
        self.assertEqual(b1["state"], "BLOCKED")
        self.assertEqual(b1["reason"], "cdp_unavailable")

        with (
            mock.patch("local_agent.cdp_client.probe_cdp", return_value=[{"url": "https://www.linkedin.com/jobs"}]),
            mock.patch("local_agent.cdp_client.detect_form_fields_and_auth", return_value={"captcha": True}),
        ):
            b2 = job_assistant.inspect_cdp_job_listings(url_hint="linkedin")
        self.assertEqual(b2["state"], "BLOCKED")
        self.assertEqual(b2["reason"], "captcha_detected")

        with (
            mock.patch("local_agent.cdp_client.probe_cdp", return_value=[{"url": "https://www.linkedin.com/jobs"}]),
            mock.patch("local_agent.cdp_client.detect_form_fields_and_auth", return_value={"auth_wall": True}),
        ):
            b3 = job_assistant.inspect_cdp_job_listings(url_hint="linkedin")
        self.assertEqual(b3["state"], "BLOCKED")
        self.assertEqual(b3["reason"], "login_required")

        # Zero inspected listings cannot prepare bulk applications.
        self._seed_autocad_workflow(leads=[])
        prep_empty = job_assistant.prepare_suitable_applications(session_path=self.sess)
        self.assertFalse(prep_empty["ok"])
        self.assertEqual(prep_empty["prepared_count"], 0)

    def test_09_job_detail_extraction_via_mocked_cdp(self) -> None:
        fake_cards = [
            {"id": "1", "title": "AutoCAD Designer", "company": "SolarEdge", "location": "Mohali", "url": "https://www.linkedin.com/jobs/view/99", "source": "linkedin"}
        ]
        with (
            mock.patch("local_agent.cdp_client.probe_cdp", return_value=[{"url": "https://www.linkedin.com/jobs"}]),
            mock.patch("local_agent.cdp_client.detect_form_fields_and_auth", return_value={"ok": True, "captcha": False, "auth_wall": False}),
            mock.patch.object(job_assistant, "extract_cdp_job_cards", return_value=fake_cards),
            mock.patch("local_agent.cdp_client.navigate", return_value={"ok": True}),
            mock.patch("local_agent.cdp_client.read_page", return_value={"ok": True, "text": "AutoCAD 2D, Excel, 0-1 years, ₹28,000/month"}),
        ):
            insp = job_assistant.inspect_cdp_job_listings(url_hint="linkedin", inspect_details=True)
        self.assertTrue(insp["ok"])
        self.assertEqual(insp["state"], "LISTINGS_INSPECTED")
        self.assertIn("AutoCAD 2D", insp["inspected"][0]["description"])

    def test_10_duplicate_task_dispatch_guard(self) -> None:
        g = CommandIdempotencyGuard(window_s=10.0)
        g.record("apply karo jo jo mil jaye", dry_run=False, result={"ok": True, "message": "Prepared 1"}, now_mono=50.0)
        is_dup, _age, _prev = g.check("apply karo jo jo mil jaye", dry_run=False, now_mono=52.0)
        self.assertTrue(is_dup)
        is_dup_later, _, _ = g.check("apply karo jo jo mil jaye", dry_run=False, now_mono=65.0)
        self.assertFalse(is_dup_later)

    def test_11_approval_required_application_flow_never_submits(self) -> None:
        leads = [
            {
                "title": "AutoCAD Designer",
                "company": "SunGrid Pvt Ltd",
                "location": "Mohali",
                "source": "linkedin",
                "url": "https://www.linkedin.com/jobs/view/501",
                "salary": "₹25,000/month",
                "description": "AutoCAD drafting",
            }
        ]
        self._seed_autocad_workflow(leads=leads)
        prep = job_assistant.prepare_suitable_applications(session_path=self.sess)
        self.assertTrue(prep["ok"])
        self.assertEqual(prep["workflow_state"], "AWAITING_USER_APPROVAL")
        self.assertEqual(prep["final_submission"], "manual_approval_required")
        self.assertEqual(prep["prepared_count"], 1)
        self.assertEqual(prep["prepared_applications"][0]["company"], "SunGrid Pvt Ltd")
        self.assertEqual(prep["prepared_applications"][0]["application_url"], "https://www.linkedin.com/jobs/view/501")
        self.assertNotIn("submitted", prep["workflow_state"].lower())

        # Executor delegates cleanly to prepare_suitable_applications without submitting.
        ex = WindowsExecutor(overlay=None, killswitch=_DummyKS(), memory=self.mem)
        with mock.patch("local_agent.job_assistant.prepare_suitable_applications", return_value=prep):
            er = ex._job_workflow(Intent("job_workflow", target="prepare_suitable"))
        self.assertTrue(er.ok)
        self.assertEqual(er.data["workflow_state"], "AWAITING_USER_APPROVAL")
        self.assertEqual(er.data["final_submission"], "manual_approval_required")


if __name__ == "__main__":
    unittest.main()
