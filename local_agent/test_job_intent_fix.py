"""Regression tests for structured job search intent extraction, relevance filtering, and idempotency."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_agent.app_index import AppEntry, AppIndex
from local_agent.desktop_app import CommandIdempotencyGuard
from local_agent.executor import WindowsExecutor
from local_agent.job_assistant import (
    build_job_search_urls,
    filter_rank_and_dedupe_job_leads,
    search_jobs,
)
from local_agent.memory import MemoryStore
from local_agent.models import Intent
from local_agent.router import IntentRouter
from local_agent.router_matchers import _match_job_search, sanitize_job_role_query


class _DummyKS:
    stopped = False


class _FakeAppIndex(AppIndex):
    def __init__(self) -> None:
        self.entries = {
            "google chrome": AppEntry("Google Chrome", r"C:\Fake\chrome.exe", "fake"),
            "brave": AppEntry("Brave", r"C:\Fake\brave.exe", "fake"),
        }

    def resolve_browser_exe(self, query: str) -> str:
        low = (query or "").lower()
        return r"C:\Fake\chrome.exe" if "chrome" in low else (r"C:\Fake\brave.exe" if "brave" in low else "")


class TestJobIntentFix(unittest.TestCase):
    def setUp(self) -> None:
        self.td = tempfile.TemporaryDirectory()
        self.tmp = Path(self.td.name)
        self.mem = MemoryStore(self.tmp / "mem.sqlite")
        self.router = IntentRouter(app_index=_FakeAppIndex(), memory=self.mem)

    def tearDown(self) -> None:
        self.td.cleanup()

    def test_01_hinglish_command_separates_browser_and_structured_job_intent(self) -> None:
        cmd = "Chrome me LinkedIn open karo or AutoCAD ke liye job find karo Mohali me agar mile to apply karo."
        # Standalone _match_job_search MUST NOT swallow a compound browser+job command.
        self.assertIsNone(_match_job_search(cmd))
        for res in (self.router.route(cmd), self.router.route_with_llm(cmd)):
            self.assertGreaterEqual(len(res), 2, res)
            self.assertEqual(res[0].kind, "open_url")
            self.assertEqual(res[0].target, "https://www.linkedin.com/")
            self.assertEqual(res[0].args.get("browser"), "Google Chrome")
            jobs = [it for it in res if it.kind == "job_search"]
            self.assertEqual(len(jobs), 1, res)
            jb = jobs[0]
            self.assertEqual(jb.target.lower(), "autocad")
            self.assertNotIn("chrome", jb.target.lower())
            self.assertNotIn("open karo", jb.target.lower())
            ji = jb.args["job_intent"]
            self.assertEqual(ji["browser"], "chrome")
            self.assertEqual(ji["platforms"], ["linkedin"])
            self.assertEqual(ji["job_titles"], ["AutoCAD Designer", "CAD Drafter", "AutoCAD Draftsman"])
            self.assertIn("AutoCAD", ji["skills"])
            self.assertEqual(ji["location"].lower(), "mohali")
            self.assertTrue(ji["search"])
            self.assertTrue(ji["shortlist"])
            self.assertTrue(ji["apply_requested"])
            self.assertEqual(ji["final_submission"], "manual_approval_required")

    def test_02_hindi_devanagari_job_search_command(self) -> None:
        cmd = "क्रोम में लिंक्डइन खोलो और ऑटोकैड के लिए जॉब खोजो मोहाली में अगर मिले तो अप्लाई करो"
        res = self.router.route(cmd)
        self.assertGreaterEqual(len(res), 2, res)
        self.assertEqual(res[0].kind, "open_url")
        self.assertEqual(res[0].args.get("browser"), "Google Chrome")
        jobs = [it for it in res if it.kind == "job_search"]
        self.assertEqual(len(jobs), 1, res)
        self.assertEqual(jobs[0].target.lower(), "autocad")
        self.assertEqual(jobs[0].args.get("location", "").lower(), "mohali")
        self.assertTrue(jobs[0].args.get("apply_requested"))

    def test_03_sanitize_strips_browser_navigation_phrases(self) -> None:
        dirty = "chrome me linkdin open karo or autocad ke liye job find karo mohali me agr mile to apply karo"
        self.assertEqual(sanitize_job_role_query(dirty).lower(), "autocad")
        self.assertEqual(sanitize_job_role_query("chrome me linkdin open karo or autocad").lower(), "autocad")

    def test_04_role_skill_and_constraint_extraction(self) -> None:
        it = _match_job_search("find fresher AutoCAD jobs in Mohali with ₹25,000/month full-time")
        self.assertIsNotNone(it)
        assert it is not None
        ji = it.args["job_intent"]
        self.assertIn("AutoCAD Designer", ji["job_titles"])
        self.assertIn("AutoCAD", ji["skills"])
        self.assertEqual(ji["experience"], "fresher")
        self.assertEqual(ji["employment_type"], "full-time")
        self.assertIn("25,000", ji["salary"])

    def test_05_mohali_location_preserved_without_india_expansion(self) -> None:
        urls = build_job_search_urls(
            "chrome me linkdin open karo or autocad",
            location="Mohali",
            platforms=["linkedin", "naukri", "indeed"],
            job_titles=["AutoCAD Designer", "CAD Drafter", "AutoCAD Draftsman"],
        )
        self.assertEqual(len(urls), 3)
        for u in urls:
            self.assertEqual(u["location"], "Mohali")
            self.assertNotIn("india", u["location"].lower())
            self.assertNotIn("chrome+me", u["url"].lower())
            self.assertNotIn("open+karo", u["url"].lower())
            self.assertNotIn("chrome-me", u["url"].lower())
            self.assertIn("mohali", u["url"].lower())

    def test_06_multi_portal_query_consistency(self) -> None:
        urls = build_job_search_urls(
            "AutoCAD",
            location="Mohali",
            platforms=["linkedin", "naukri", "indeed"],
            job_titles=["AutoCAD Designer", "CAD Drafter", "AutoCAD Draftsman"],
        )
        by_p = {u["platform"]: u for u in urls}
        self.assertIn("AutoCAD Designer", by_p["linkedin"]["query"])
        self.assertIn("autocad-designer-jobs-in-mohali", by_p["naukri"]["url"])
        self.assertIn("AutoCAD+Designer", by_p["indeed"]["url"])

    def test_07_and_08_irrelevant_rejection_and_cross_portal_dedupe(self) -> None:
        raw_leads = [
            {
                "title": "Insurance Sales Executive",
                "company": "Acme Insure",
                "location": "Mohali",
                "source": "naukri",
                "url": "https://www.naukri.com/job/111",
                "description": "Cold calling insurance policies",
            },
            {
                "title": "GET Architecture Trainee",
                "company": "BuildCorp",
                "location": "Mohali",
                "source": "indeed",
                "url": "https://in.indeed.com/viewjob?jk=222",
                "description": "Site visits and client meetings",
            },
            {
                "title": "AutoCAD Designer",
                "company": "SolarTech Mohali",
                "location": "Delhi",  # Wrong city -> rejected!
                "source": "linkedin",
                "url": "https://www.linkedin.com/jobs/view/333",
                "description": "AutoCAD 2D drawings",
            },
            {
                "title": "AutoCAD Designer",
                "company": "SunGrid Pvt Ltd",
                "location": "Mohali",
                "source": "linkedin",
                "url": "https://www.linkedin.com/jobs/view/444?utm_source=test&trk=abc",
                "description": "Requires AutoCAD, Excel, Solar PV drafting",
                "salary": "₹25,000/month",
                "experience": "0-1 years",
            },
            {
                "title": "AutoCAD Designer",
                "company": "SunGrid Pvt Ltd",
                "location": "Mohali",
                "source": "naukri",
                "url": "https://www.linkedin.com/jobs/view/444?utm_campaign=dup",  # Duplicate canonical URL!
                "description": "Requires AutoCAD, Excel",
            },
        ]
        profile = {"city": "Mohali", "skills": "AutoCAD, Excel", "resume_verified_domains": "autocad"}
        ranked, rejected = filter_rank_and_dedupe_job_leads(
            raw_leads,
            role="AutoCAD",
            skills=["AutoCAD"],
            job_titles=["AutoCAD Designer", "CAD Drafter"],
            location="Mohali",
            profile=profile,
        )
        self.assertEqual(rejected, 3)  # insurance, unrelated architecture, wrong city Delhi
        self.assertEqual(len(ranked), 1)  # deduplicated across LinkedIn/Naukri
        j = ranked[0]
        self.assertEqual(j["title"], "AutoCAD Designer")
        self.assertEqual(j["company_display"], "SunGrid Pvt Ltd")
        self.assertEqual(j["location"], "Mohali")
        self.assertEqual(j["experience_requirement"], "0-1 years")
        self.assertEqual(j["salary_disclosed"], "₹25,000/month")
        self.assertIn("autocad", j["skills_match"])
        self.assertIn("solar pv", j["missing_skills"])
        self.assertTrue(j["application_url"].startswith("https://www.linkedin.com/jobs/view/444"))
        self.assertEqual(j["source_portal"], "linkedin")

        # Zero relevant matches reported honestly.
        res_zero = search_jobs(
            "AutoCAD",
            location="Mohali",
            platforms=["naukri"],
            raw_leads=raw_leads[:2],
            open_browser=False,
            save_report=False,
            save_session=False,
        )
        self.assertEqual(res_zero["stage"], "no_relevant_matches")
        self.assertEqual(res_zero["relevant_count"], 0)
        self.assertIn("0 relevant matches found", res_zero["message"])

    def test_09_apply_request_requires_manual_approval_never_submits(self) -> None:
        ex = WindowsExecutor(overlay=None, killswitch=_DummyKS(), memory=self.mem)
        it = Intent(
            "job_search",
            target="AutoCAD",
            args={
                "location": "Mohali",
                "platforms": ["linkedin"],
                "job_titles": ["AutoCAD Designer"],
                "skills": ["AutoCAD"],
                "apply_requested": True,
            },
        )
        fake_res = {
            "ok": True,
            "stage": "search_opened_no_leads",
            "relevant_count": 0,
            "rejected_count": 0,
            "message": "Opened LinkedIn job search for 'AutoCAD Designer' in Mohali.",
        }
        with mock.patch("local_agent.job_assistant.search_jobs", return_value=fake_res) as mk_s:
            out = ex._job_search(it)
        self.assertTrue(out.ok)
        self.assertEqual(out.data["final_submission"], "manual_approval_required")
        self.assertIn("manual approval", out.message.lower())
        self.assertIn("never bypassed", out.message.lower())
        self.assertEqual(mk_s.call_args.kwargs["job_titles"], ["AutoCAD Designer"])

    def test_10_duplicate_command_idempotency_guard(self) -> None:
        guard = CommandIdempotencyGuard(window_s=10.0)
        sample = {"ok": True, "message": "Opened LinkedIn"}
        guard.record("Find AutoCAD jobs in Mohali", dry_run=False, result=sample, now_mono=100.0)
        # Immediate duplicate blocked.
        dup1, age1, prev1 = guard.check("find autocad jobs in mohali", dry_run=False, now_mono=102.5)
        self.assertTrue(dup1)
        self.assertAlmostEqual(age1, 2.5, places=1)
        self.assertEqual(prev1, sample)
        # Different query allowed immediately.
        dup_diff, _, _ = guard.check("Find Python jobs in Mohali", dry_run=False, now_mono=102.5)
        self.assertFalse(dup_diff)
        # Same query allowed again after 10s window (intentional re-search).
        dup_later, _, _ = guard.check("Find AutoCAD jobs in Mohali", dry_run=False, now_mono=112.0)
        self.assertFalse(dup_later)


if __name__ == "__main__":
    unittest.main()
