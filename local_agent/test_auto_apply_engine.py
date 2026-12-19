"""Offline mocked regression tests for Aero's Automatic Job Application Engine.

Zero real job portals, zero real emails sent, zero network calls, zero personal PII.
"""

from __future__ import annotations

import io
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from local_agent import (
    auto_apply_adapters,
    auto_apply_engine,
    auto_apply_policy,
    cli,
    dashboard,
    job_discovery,
)
from local_agent.memory import MemoryStore


class _FakePortalClient:
    def __init__(self, responses: list[dict]) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []

    def submit_application(self, payload: dict) -> dict:
        self.calls.append(payload)
        return self._responses.pop(0) if self._responses else {"ok": False, "error": "no fake response"}


class _FakeEmailClient:
    def __init__(self, responses: list[dict]) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []

    def send_message(self, **kwargs) -> dict:
        self.calls.append(kwargs)
        return self._responses.pop(0) if self._responses else {"ok": False, "error": "no fake response"}


class TestAutoApplyEngine(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.mem = MemoryStore(path=self.root / "mem.sqlite")
        self.pol_path = self.root / "autoapply_policy.json"
        self.out_dir = self.root / "docs"
        self.out_dir.mkdir()
        self.resume_file = self.root / "candidate_data_analyst.pdf"
        self.resume_file.write_bytes(b"%PDF-1.4 mock")
        self.profile = {
            "full_name": "Alex Rivera",
            "email": "alex@example.com",
            "phone": "9000000000",
            "city": "CityA",
            "current_employer": "ExampleCo",
            "education": "B.E. Electronics",
            "graduation_year": "2025",
            "years_exp": "Fresher",
            "skills": "Excel, SQL, Power BI, Python",
            "relocation_allowed": "yes",
            "monthly_take_home_min_inr": "35000",
            "monthly_take_home_max_inr": "40000",
            "resume_path": str(self.resume_file),
            "resume_verified_domains": "",  # Solar/AutoCAD NOT verified
        }

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_01_policy_defaults_locks_validation_and_pause_disable(self) -> None:
        p0 = auto_apply_policy.load_auto_apply_policy(self.pol_path)
        self.assertFalse(p0["enabled"])
        self.assertFalse(p0["standing_auth_enabled"])
        self.assertTrue(p0["reject_scams"])
        self.assertTrue(p0["require_verified_facts_only"])
        self.assertEqual(p0["locations"], [])

        # Hard safety locks & secrets refused
        self.assertFalse(auto_apply_policy.save_auto_apply_policy({"reject_scams": False}, path=self.pol_path)["ok"])
        self.assertFalse(auto_apply_policy.save_auto_apply_policy({"require_verified_facts_only": False}, path=self.pol_path)["ok"])
        self.assertFalse(auto_apply_policy.save_auto_apply_policy({"smtp_password": "nope"}, path=self.pol_path)["ok"])
        self.assertFalse(auto_apply_policy.save_auto_apply_policy({"min_monthly_salary_inr": 50000, "max_monthly_salary_inr": 30000}, path=self.pol_path)["ok"])

        saved = auto_apply_policy.save_auto_apply_policy(
            {
                "enabled": True,
                "standing_auth_enabled": True,
                "min_match_score": 50,
                "max_daily_applications": 3,
                "min_monthly_salary_inr": 35000,
                "max_monthly_salary_inr": 40000,
                "locations": "CityA, CityB",
                "relocation_allowed": True,
                "excluded_companies": "SpamCorp",
                "allowed_domains": "careers.good.example",
            },
            path=self.pol_path,
        )
        self.assertTrue(saved["ok"], saved)
        self.assertEqual(saved["policy"]["locations"], ["CityA", "CityB"])
        self.assertEqual(len(saved["policy_hash"]), 16)

        paused = auto_apply_policy.set_auto_apply_paused(True, path=self.pol_path)
        self.assertTrue(paused["policy"]["paused"])
        self.assertTrue(paused["policy"]["enabled"])

        disabled = auto_apply_policy.disable_auto_apply(path=self.pol_path)
        self.assertFalse(disabled["policy"]["enabled"])
        self.assertFalse(disabled["policy"]["standing_auth_enabled"])

    def test_02_discovery_feeds_dedupe_scams_and_policy_gates(self) -> None:
        json_feed = json.dumps({
            "jobs": [
                {
                    "title": "Data Analyst",
                    "company": "Good Analytics",
                    "location": "CityA",
                    "experience": "0-1 years",
                    "salary": "₹38,000 per month",
                    "url": "https://careers.good.example/jobs/101?utm_source=feed",
                    "source": "company_career_page",
                    "application_method": "company_career_page",
                    "automation_permitted": True,
                    "description": "Excel, SQL, Power BI and Python reporting.",
                },
                {
                    "title": "Data Analyst",
                    "company": "Good Analytics",
                    "location": "CityA",
                    "url": "https://careers.good.example/jobs/101?ref=dup",
                    "source": "company_career_page",
                    "description": "Excel, SQL.",
                },
            ]
        })
        rss_feed = """<?xml version="1.0" encoding="UTF-8"?>
        <rss version="2.0"><channel><title>Jobs</title>
          <item>
            <title>Junior Python Developer</title>
            <link>https://careers.beta.example/py-1</link>
            <description>Python API role. Email hr@beta.example. Registration fee Rs 1000.</description>
            <pubDate>2026-12-19</pubDate>
          </item>
        </channel></rss>"""

        res = auto_apply_engine.discover_from_authorized_sources(
            [
                {"source_type": "json_feed", "url": "https://careers.good.example/feed.json", "platform": "company_career_page"},
                {"source_type": "rss_feed", "url": "https://careers.beta.example/rss.xml", "platform": "company_career_page", "company": "BetaTech"},
                {"source_type": "official_api", "platform": "linkedin", "official_api_authorized": False},
                {
                    "source_type": "recruiter_email",
                    "source_dir": "",
                },
            ],
            profile=self.profile,
            memory=self.mem,
            fetcher=lambda u: json_feed if "good.example" in u else rss_feed,
            inbox_reader=lambda **_kw: {
                "ok": True,
                "items": [{
                    "sender": "hiring@recruiter.example",
                    "subject": "SQL Analyst Opening",
                    "body": "Need Excel, SQL, Power BI in CityA. Salary ₹37,000 per month. https://careers.recruiter.example/sql",
                }],
            },
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["discovered_count"], 3)
        self.assertEqual(res["persisted_count"], 3)
        self.assertTrue(any("linkedin" in e.lower() for e in res["source_errors"]))
        by_title = {j["title"]: j for j in res["jobs"]}
        self.assertIn("upfront_fee", by_title["Junior Python Developer"]["scam_flags"])
        self.assertTrue(by_title["Data Analyst"]["automation_permitted"])
        self.assertEqual(by_title["SQL Analyst Opening"]["recruiter_email"], "hiring@recruiter.example")

    def test_03_channel_adapters_honest_states_and_security_stops(self) -> None:
        job_base = {
            "title": "Data Analyst",
            "company": "Acme",
            "url": "https://careers.good.example/jobs/1",
            "description": "Excel and SQL analyst.",
            "automation_permitted": True,
            "recruiter_email": "hr@acme.example",
        }
        pkg = {
            "selected_resume": str(self.resume_file),
            "resume_version": "ats_data_2026",
            "cover_letter": "Hello team, interested in Data Analyst.",
            "email_subject": "Application for Data Analyst",
            "email_body": "Hello team, attaching my resume.",
            "answers": {"Full name": "Alex Rivera"},
        }

        # LinkedIn, Indeed, Naukri NEO refuse without official partner authorization/client.
        for cls in (
            auto_apply_adapters.NaukriNeoAdapter,
            auto_apply_adapters.LinkedInAuthorizedAdapter,
            auto_apply_adapters.IndeedAuthorizedAdapter,
        ):
            ad = cls(environ={})
            r_unauth = ad.submit(job_base, pkg, standing_auth_enabled=True, official_api_authorized=False)
            self.assertFalse(r_unauth.ok)
            self.assertEqual(r_unauth.state, "blocked_policy")
            r_noclient = ad.submit(job_base, pkg, standing_auth_enabled=True, official_api_authorized=True)
            self.assertFalse(r_noclient.ok)
            self.assertEqual(r_noclient.state, "blocked_policy")

        # Official partner client with confirmation ID -> confirmed
        li_ok = auto_apply_adapters.LinkedInAuthorizedAdapter(
            official_client=_FakePortalClient([{"ok": True, "confirmation_id": "LI-998877"}])
        ).submit(job_base, pkg, standing_auth_enabled=True, official_api_authorized=True)
        self.assertTrue(li_ok.ok)
        self.assertEqual(li_ok.state, "confirmed")

        # Career portal: not permitted -> blocked; CAPTCHA -> blocked_security; no ref -> submitted; ref -> confirmed
        portal = auto_apply_adapters.CompanyCareerPortalAdapter(
            portal_client=_FakePortalClient([
                {"ok": True, "message": "Accepted"},
                {"ok": True, "delivered": True, "message": "Queued for review"},
                {"ok": True, "confirmation_id": "PORT-5566"},
                {"ok": False, "security_challenge": True, "message": "Please complete CAPTCHA"},
            ])
        )
        self.assertEqual(portal.submit({**job_base, "automation_permitted": False}, pkg, standing_auth_enabled=True).state, "blocked_policy")
        self.assertEqual(portal.submit({**job_base, "portal_page_text": "Verify you are human OTP"}, pkg, standing_auth_enabled=True).state, "blocked_security")
        self.assertEqual(portal.submit(job_base, pkg, standing_auth_enabled=True).state, "submitted")
        self.assertEqual(portal.submit(job_base, pkg, standing_auth_enabled=True).state, "delivered")
        self.assertEqual(portal.submit(job_base, pkg, standing_auth_enabled=True).state, "confirmed")
        self.assertEqual(portal.submit(job_base, pkg, standing_auth_enabled=True).state, "blocked_security")

        # Recruiter email adapter: bulk blocked, secret blocked, submitted vs delivered vs confirmed
        em_client = _FakeEmailClient([
            {"ok": True, "id": "msg-1"},
            {"ok": True, "id": "msg-2", "delivered": True},
            {"ok": True, "id": "msg-3", "sent_folder_ids": ["msg-3"]},
        ])
        em_ad = auto_apply_adapters.RecruiterEmailAdapter(email_client=em_client)
        self.assertEqual(em_ad.submit(job_base, pkg, standing_auth_enabled=False).state, "blocked_policy")
        self.assertEqual(em_ad.submit({**job_base, "recruiter_email": "a@x.com, b@x.com"}, pkg, standing_auth_enabled=True).state, "blocked_policy")
        self.assertEqual(em_ad.submit(job_base, {**pkg, "email_body": "My password is SecretValue999"}, standing_auth_enabled=True).state, "blocked_security")
        self.assertEqual(em_ad.submit(job_base, pkg, standing_auth_enabled=True).state, "submitted")
        self.assertEqual(em_ad.submit(job_base, pkg, standing_auth_enabled=True).state, "delivered")
        self.assertEqual(em_ad.submit(job_base, pkg, standing_auth_enabled=True).state, "confirmed")

        # Platform check helper stays backward-compatible and honors standing auth ONLY on permitted channels
        self.assertFalse(job_discovery.check_platform_action("linkedin", "auto_submit")["allowed"])
        self.assertFalse(job_discovery.check_platform_action("linkedin", "auto_submit", standing_auth_enabled=True)["allowed"])
        self.assertTrue(job_discovery.check_platform_action("recruiter_email", "auto_submit", standing_auth_enabled=True)["allowed"])
        self.assertFalse(job_discovery.check_platform_action("company_career_page", "auto_submit", standing_auth_enabled=True, automation_permitted=False)["allowed"])
        self.assertTrue(job_discovery.check_platform_action("company_career_page", "auto_submit", standing_auth_enabled=True, automation_permitted=True)["allowed"])

    def test_04_end_to_end_cycle_dedupe_daily_cap_pause_audit_and_reports(self) -> None:
        auto_apply_policy.save_auto_apply_policy(
            {
                "enabled": True,
                "standing_auth_enabled": True,
                "min_match_score": 50,
                "max_daily_applications": 2,
                "min_monthly_salary_inr": 35000,
                "max_monthly_salary_inr": 40000,
                "locations": ["CityA", "CityB"],
                "relocation_allowed": True,
                "allowed_domains": ["careers.good.example"],
                "excluded_companies": ["BlockedCo"],
            },
            path=self.pol_path,
        )
        jobs = [
            {
                "title": "Data Analyst",
                "company": "GoodOne",
                "location": "CityA",
                "experience": "Fresher",
                "salary": "₹38,000 per month",
                "url": "https://careers.good.example/1",
                "source": "company_career_page",
                "application_method": "company_career_page",
                "automation_permitted": True,
                "description": "Excel, SQL, Power BI.",
            },
            {
                "title": "SQL Analyst",
                "company": "RecruitCo",
                "location": "CityB",
                "experience": "0-1 years",
                "salary": "₹36,000 per month",
                "url": "https://jobs.recruit.example/sql",
                "source": "recruiter_email",
                "application_method": "recruiter_email",
                "recruiter_email": "hr@recruit.example",
                "description": "SQL, Excel, Power BI.",
            },
            {
                "title": "Power BI Analyst",
                "company": "CapHitCo",
                "location": "CityA",
                "salary": "₹39,000 per month",
                "url": "https://careers.good.example/cap",
                "source": "company_career_page",
                "automation_permitted": True,
                "description": "Power BI, SQL, Excel.",
            },
            {
                "title": "Data Analyst",
                "company": "BlockedCo",
                "location": "CityA",
                "salary": "₹39,000 per month",
                "url": "https://careers.good.example/exc",
                "source": "company_career_page",
                "automation_permitted": True,
                "description": "Excel, SQL.",
            },
            {
                "title": "Data Analyst",
                "company": "ScamCo",
                "location": "CityA",
                "salary": "₹40,000 per month",
                "url": "https://careers.good.example/scam",
                "source": "company_career_page",
                "automation_permitted": True,
                "description": "Excel, SQL. Pay registration fee Rs 2000.",
            },
        ]
        # Store discovered jobs so metrics reflect them.
        for j in jobs:
            self.mem.upsert_discovered_job(job_discovery.score_and_enrich_job(j, profile=self.profile))

        adapters = auto_apply_adapters.build_default_adapters(
            portal_client=_FakePortalClient([{"ok": True, "confirmation_id": "PORT-001"}]),
            email_client=_FakeEmailClient([{"ok": True, "id": "EM-001", "sent_folder_ids": ["EM-001"]}]),
        )
        with (
            mock.patch("local_agent.permission_policy.is_protected_path", return_value=(False, "")),
            mock.patch("local_agent.job_assistant._prepare_output_path", side_effect=lambda fn, **_kw: (self.out_dir / fn, "")),
        ):
            run1 = auto_apply_engine.run_auto_apply_cycle(
                jobs,
                policy_path=self.pol_path,
                profile=self.profile,
                memory=self.mem,
                adapters=adapters,
                out_dir=self.out_dir,
            )
        self.assertTrue(run1["ok"])
        self.assertEqual(run1["counts"]["confirmed"], 2)
        self.assertEqual(run1["counts"]["daily_cap_reached"], 1)
        self.assertEqual(run1["submitted_today"], 2)

        # Duplicate attempt on next cycle with higher daily cap must be skipped!
        auto_apply_policy.save_auto_apply_policy({"max_daily_applications": 10}, path=self.pol_path)
        with (
            mock.patch("local_agent.permission_policy.is_protected_path", return_value=(False, "")),
            mock.patch("local_agent.job_assistant._prepare_output_path", side_effect=lambda fn, **_kw: (self.out_dir / fn, "")),
        ):
            run2 = auto_apply_engine.run_auto_apply_cycle(
                [jobs[0], jobs[3], jobs[4]],
                policy_path=self.pol_path,
                profile=self.profile,
                memory=self.mem,
                adapters=adapters,
                out_dir=self.out_dir,
            )
        self.assertEqual(run2["counts"]["skipped_duplicate"], 1)
        self.assertEqual(run2["counts"]["skipped_filter"], 1)
        self.assertEqual(run2["counts"]["blocked_scam"], 1)

        # Pause halts immediately before processing any job!
        auto_apply_policy.set_auto_apply_paused(True, path=self.pol_path)
        run_paused = auto_apply_engine.run_auto_apply_cycle([jobs[2]], policy_path=self.pol_path, profile=self.profile, memory=self.mem, adapters=adapters)
        self.assertEqual(run_paused["results"][0]["state"], "policy_paused")

        # Interview invitation update + permanent audit log + reports
        apps = self.mem.list_job_applications(limit=10)
        self.assertGreaterEqual(len(apps), 2)
        inv = auto_apply_engine.process_recruiter_reply_for_interview(
            {"sender": "hr@recruit.example", "subject": "Interview Invitation — SQL Analyst", "body": "We would like to schedule a technical round."},
            memory=self.mem,
            job_id=int(apps[0]["id"]),
        )
        self.assertTrue(inv["is_interview_invite"])
        self.assertTrue(inv["updated"])

        metrics = self.mem.build_application_metrics()
        self.assertEqual(metrics["jobs_discovered"], 5)
        self.assertEqual(metrics["applications_confirmed"], 2)
        self.assertEqual(metrics["recruiter_emails_sent"], 1)
        self.assertEqual(metrics["interview_invitations"], 1)
        self.assertEqual(metrics["blocked_scam"], 1)
        self.assertIn("daily_report", metrics)
        self.assertIn("weekly_report", metrics)
        self.assertGreaterEqual(len(self.mem.list_application_audit(limit=50)), 6)

    def test_05_dashboard_and_cli_autoapply_endpoints(self) -> None:
        with (
            mock.patch("local_agent.auto_apply_policy.DEFAULT_AUTO_APPLY_POLICY_PATH", self.pol_path),
        ):
            srv, url, tok = dashboard.create_dashboard_server(port=0, memory=self.mem)
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                base = url.split("/?", 1)[0]
                # Unauthenticated GET refused
                with self.assertRaises(urllib.error.HTTPError) as ctx_err:
                    urllib.request.urlopen(f"{base}/api/autoapply/status", timeout=3.0)
                self.assertEqual(ctx_err.exception.code, 403)

                # Save policy via dashboard POST JSON
                req_save = urllib.request.Request(
                    f"{base}/api/autoapply/policy",
                    method="POST",
                    data=json.dumps({"enabled": True, "standing_auth_enabled": True, "min_match_score": 70, "max_daily_applications": 5}).encode("utf-8"),
                    headers={"X-Aero-Token": tok, "Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req_save, timeout=3.0) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(body["ok"])
                self.assertEqual(body["policy"]["max_daily_applications"], 5)

                # Pause -> Disable
                req_pause = urllib.request.Request(f"{base}/api/autoapply/pause", method="POST", headers={"X-Aero-Token": tok})
                with urllib.request.urlopen(req_pause, timeout=3.0) as resp:
                    self.assertTrue(json.loads(resp.read().decode("utf-8"))["policy"]["paused"])
                req_dis = urllib.request.Request(f"{base}/api/autoapply/disable", method="POST", headers={"X-Aero-Token": tok})
                with urllib.request.urlopen(req_dis, timeout=3.0) as resp:
                    dis_b = json.loads(resp.read().decode("utf-8"))
                self.assertFalse(dis_b["policy"]["enabled"])
                self.assertFalse(dis_b["policy"]["standing_auth_enabled"])

                # Status endpoint & HTML includes AutoApply configuration screen
                req_st = urllib.request.Request(f"{base}/api/autoapply/status", headers={"X-Aero-Token": tok})
                with urllib.request.urlopen(req_st, timeout=3.0) as resp:
                    st_b = json.loads(resp.read().decode("utf-8"))
                self.assertIn("metrics", st_b)
                self.assertIn("adapters", st_b)
                html = urllib.request.urlopen(f"{base}/", timeout=3.0).read().decode("utf-8")
                self.assertIn("Automatic Job Application Engine", html)
                self.assertIn("Save AutoApply Policy", html)

                # CLI JSON purity
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = cli.main(["jobs", "autoapply", "status", "--json"])
                self.assertEqual(rc, 0)
                parsed = json.loads(buf.getvalue())
                self.assertTrue(parsed["ok"])
                self.assertIn("policy", parsed["data"])
            finally:
                srv.shutdown()
                srv.server_close()
                th.join(timeout=2.0)


if __name__ == "__main__":
    unittest.main()
