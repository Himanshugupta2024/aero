"""Mocked offline regression tests for Aero Personal Coding & Career Automation Agent (Modules 1-7).

Zero real job accounts, zero real portal scraping, zero emails sent, and zero personal PII.
"""

from __future__ import annotations

import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from local_agent import coding_agent, dashboard, job_assistant, job_discovery, job_profiles
from local_agent.app_index import AppIndex
from local_agent.memory import MemoryStore
from local_agent.mission_engine import MissionEngine
from local_agent.router import IntentRouter
from local_agent.skill_registry import build_default_registry
from local_agent.task_state import TaskStateStore


def _git_init_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "-C", str(repo), "init", "-b", "main"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@example.com"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test User"], check=True, capture_output=True)
    (repo / "app.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    (repo / "schema.sql").write_text("CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT);\n", encoding="utf-8")
    (repo / "package.json").write_text('{"name":"demo","dependencies":{"react":"19.0.0"}}\n', encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "init"], check=True, capture_output=True)


class TestCareerAndCodingAgent(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.mem = MemoryStore(path=self.root / "mem.sqlite")
        self.store = TaskStateStore(path=self.root / "missions.sqlite")
        self.reg = build_default_registry()
        self.router = IntentRouter(AppIndex(), memory=self.mem)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_01_ide_project_detection_and_context_inspection(self) -> None:
        repo = self.root / "demo_proj"
        _git_init_repo(repo)
        (repo / ".env").write_text("SECRET_KEY=should_never_be_scanned\n", encoding="utf-8")
        with (
            mock.patch("local_agent.permission_policy.is_protected_path", return_value=(False, "")),
            mock.patch("local_agent.coding_agent.is_protected_path", return_value=(False, "")),
            mock.patch("local_agent.coding_agent._is_safe_repo_path", return_value=True),
            mock.patch("local_agent.dev_copilot._is_safe_repo_path", return_value=True),
        ):
            self.mem.upsert_project("demo_proj", path=str(repo))
            det = coding_agent.detect_active_ide_and_project(
                memory=self.mem,
                windows=[
                    {"hwnd": 1, "proc": "python.exe", "title": "Aero Control Bar"},
                    {"hwnd": 2, "proc": "antigravity.exe", "title": "demo_proj - Workspace"},
                ],
            )
            self.assertTrue(det["ok"])
            self.assertEqual(det["ide"], "Antigravity")
            self.assertEqual(det["project"]["name"], "demo_proj")

            ctx = coding_agent.inspect_project_context(repo)
            self.assertTrue(ctx["ok"])
            self.assertIn("python", ctx["languages"])
            self.assertIn("sql", ctx["languages"])
            self.assertIn("react", ctx["dependencies"])
            self.assertNotIn(".env", ctx["sample_files"])

            sql_chk = coding_agent.run_project_checks(repo, preset="sql_check")
            self.assertTrue(sql_chk["ok"])
            self.assertEqual(sql_chk["tests_exit_code"], 0)

            plan_risky = coding_agent.build_coding_plan("delete old file and pip install pandas", ctx, target_files=["app.py"])
            self.assertTrue(plan_risky["requires_approval"])
            self.assertIn("delete", plan_risky["risk_flags"])

    def test_02_safe_worktree_edit_diff_and_session_resume(self) -> None:
        repo = self.root / "wt_repo"
        wt_root = self.root / "wts"
        _git_init_repo(repo)
        with (
            mock.patch("local_agent.permission_policy.is_protected_path", return_value=(False, "")),
            mock.patch("local_agent.coding_agent.is_protected_path", return_value=(False, "")),
            mock.patch("local_agent.coding_agent._is_safe_repo_path", return_value=True),
            mock.patch("local_agent.dev_copilot._is_safe_repo_path", return_value=True),
        ):
            wt = coding_agent.prepare_git_worktree(repo, "m-code-1", worktree_root=wt_root)
            self.assertTrue(wt["ok"], wt)
            wt_dir = Path(wt["worktree_path"])
            self.assertTrue(wt_dir.is_dir())
            ed = coding_agent.apply_bounded_edit(wt_dir, "app.py", "return a - b", "return a + b")
            self.assertTrue(ed["ok"], ed)
            # Original main repo untouched!
            self.assertIn("a - b", (repo / "app.py").read_text(encoding="utf-8"))
            diff = coding_agent.review_diff(wt_dir)
            self.assertTrue(diff["ok"])
            self.assertIn("+    return a + b", diff["diff"])

            # Resumable coding session persistence via fresh TaskStateStore
            tid = self.store.create_mission("fix add bug", task_id="m-code-1")
            coding_agent.save_coding_session(
                tid,
                {"project_path": str(repo), "branch": wt["branch"], "worktree_path": str(wt_dir), "target_files": ["app.py"], "last_check_exit_code": 0},
                store=self.store,
            )
            reloaded = coding_agent.load_coding_session(tid, store=TaskStateStore(self.root / "missions.sqlite"))
            self.assertIsNotNone(reloaded)
            self.assertEqual(reloaded["branch"], "aero/m-code-1")
            self.assertEqual(reloaded["target_files"], ["app.py"])

    def test_03_job_profiles_editable_and_matching(self) -> None:
        pf = self.root / "job_profiles.json"
        profs = job_profiles.load_job_profiles(pf)
        self.assertEqual(set(profs.keys()), {"data_analytics", "solar_autocad", "electronics_embedded", "ai_software"})
        self.assertTrue(profs["solar_autocad"]["requires_resume_verification"])

        hit_da = job_profiles.match_job_profile("Junior Power BI & SQL Data Analyst", profiles=profs)
        self.assertIsNotNone(hit_da)
        self.assertEqual(hit_da[0], "data_analytics")

        saved = job_profiles.save_job_profile("custom_bi", label="Custom BI", roles=["BI Developer"], core_skills=["sql", "tableau"], path=pf)
        self.assertTrue(saved["ok"])
        self.assertIn("custom_bi", job_profiles.load_job_profiles(pf))
        deleted = job_profiles.delete_job_profile("custom_bi", path=pf)
        self.assertTrue(deleted["ok"])

    def test_04_job_discovery_dedup_ranking_scam_and_platform_policy(self) -> None:
        # Platform terms restrictions
        self.assertFalse(job_discovery.check_platform_action("linkedin", "scrape")["allowed"])
        self.assertFalse(job_discovery.check_platform_action("indeed", "automate_ui")["allowed"])
        self.assertFalse(job_discovery.check_platform_action("linkedin", "auto_submit")["allowed"])
        self.assertFalse(job_discovery.check_platform_action("naukri", "impersonate_official")["allowed"])
        self.assertTrue(job_discovery.check_platform_action("company_career_page", "read_user_provided")["allowed"])

        profile = {
            "skills": "Excel, SQL, Power BI",
            "city": "Mohali",
            "relocation_allowed": "yes",
            "monthly_take_home_min_inr": "35000",
            "resume_verified_domains": "",  # Solar/AutoCAD NOT verified
        }
        j1 = job_discovery.score_and_enrich_job(
            {
                "title": "Data Analyst",
                "company": "Acme Corp",
                "location": "Mohali",
                "experience": "0-1 years",
                "salary": "₹38,000 per month",
                "date_posted": "2026-12-18",
                "url": "https://careers.acme.example/jobs/1?utm_source=test",
                "source": "company_career_page",
                "description": "Need Excel, SQL, Power BI and Python dashboard skills.",
            },
            profile=profile,
        )
        # Duplicate URL with different tracking params -> must collapse
        j1_dup = job_discovery.score_and_enrich_job(
            {
                "title": "Data Analyst",
                "company": "Acme Corp",
                "location": "Mohali",
                "url": "https://careers.acme.example/jobs/1?ref=social",
                "source": "company_career_page",
                "description": "Excel, SQL.",
            },
            profile=profile,
        )
        j_solar = job_discovery.score_and_enrich_job(
            {
                "title": "Solar PV AutoCAD Designer",
                "company": "SunCo",
                "location": "Mohali",
                "experience": "Fresher",
                "url": "https://careers.sunco.example/solar-1",
                "source": "company_career_page",
                "description": "AutoCAD 2D solar layout.",
            },
            profile=profile,
        )
        j_scam = job_discovery.score_and_enrich_job(
            {
                "title": "Data Analyst Fast Hire",
                "company": "QuickCash",
                "location": "Mohali",
                "salary": "₹40,000 per month",
                "url": "https://quickcash.example/job",
                "source": "user_url",
                "description": "Pay registration fee Rs 1500 and contact on WhatsApp only.",
            },
            profile=profile,
        )
        self.assertEqual(j1["dedupe_key"], j1_dup["dedupe_key"])
        self.assertIn("python", j1["missing_skills"])
        self.assertIn("upfront_fee", j_scam["scam_flags"])
        self.assertIn("chat_only_interview", j_scam["scam_flags"])
        self.assertLessEqual(j_solar["match_score"], 35.0)

        ranked = job_discovery.deduplicate_and_rank_jobs([j_scam, j_solar, j1_dup, j1], max_exp_years=2.0)
        self.assertEqual(len(ranked), 3)
        self.assertEqual(ranked[0]["company"], "Acme Corp")
        self.assertEqual(ranked[-1]["company"], "QuickCash")

        # Persistence in MemoryStore
        ok_d, jid_d, _ = self.mem.upsert_discovered_job(j1)
        self.assertTrue(ok_d)
        self.assertIsNotNone(jid_d)
        listed = self.mem.list_discovered_jobs(category="data_analytics")
        self.assertEqual(len(listed), 1)

        # Recruiter email ingestion
        rec_e = job_discovery.ingest_recruiter_email(
            "Hiring SQL Analyst with Excel and Power BI.\nApply: https://jobs.example.com/sql",
            sender="hr@analytics.example",
            subject="SQL Analyst Opening",
            profile=profile,
            memory=self.mem,
        )
        self.assertTrue(rec_e["ok"])
        self.assertEqual(rec_e["job"]["source"], "recruiter_email")

    def test_05_ats_resume_truthfulness_answers_and_email_approval(self) -> None:
        out_dir = self.root / "docs"
        out_dir.mkdir()
        prof = {
            "full_name": "Alex Rivera",
            "email": "alex@example.com",
            "phone": "9000000000",
            "city": "Mohali",
            "current_employer": "ExampleCo",
            "education": "B.E. ECE",
            "graduation_year": "2025",
            "skills": "Excel, SQL, Power BI",
            "resume_verified_domains": "",
        }
        with mock.patch("local_agent.job_assistant._prepare_output_path", side_effect=lambda fn, **_kw: (out_dir / fn, "")):
            res = job_assistant.generate_ats_resume(
                {"title": "Solar Design Engineer", "company": "SunCo", "description": "AutoCAD and Solar PV"},
                profile=prof,
            )
        self.assertTrue(res["ok"])
        self.assertFalse(res["solar_autocad_included"])
        self.assertIn("resume_verified_domains (solar/autocad)", res["missing_info"])
        self.assertNotIn("PVsyst", res["content"])

        ans = job_assistant.prepare_application_answers({"title": "Data Analyst"}, profile=prof)
        self.assertEqual(ans["answers"]["Current employer"], "ExampleCo")
        self.assertIn("notice_period", ans["missing_or_uncertain"])

        # Bulk email blocked!
        bulk = job_assistant.draft_recruiter_email({"title": "Data Analyst"}, "a@example.com, b@example.com", profile=prof)
        self.assertFalse(bulk["ok"])
        single = job_assistant.draft_recruiter_email(
            {"title": "Data Analyst", "company": "Acme", "url": "https://careers.acme.example/1"},
            "hr@acme.example",
            profile=prof,
        )
        self.assertTrue(single["ok"])
        self.assertFalse(single["auto_sent"])
        self.assertTrue(single["requires_explicit_approval"])
        self.assertEqual(single["approval_fields_required"], ["recipient", "subject", "complete_body"])

        # Portal CAPTCHA/OTP challenge never bypassed!
        blk = job_assistant.check_portal_security_block("Please complete reCAPTCHA and enter OTP")
        self.assertTrue(blk["blocked"])

    def test_06_tracker_9_statuses_duplicate_prevention_and_daily_summary(self) -> None:
        all_9 = (
            "discovered", "shortlisted", "resume_ready", "awaiting_approval",
            "submitted", "followup_due", "interview_scheduled", "rejected", "offer_received",
        )
        for i, st in enumerate(all_9):
            ok, jid, _ = self.mem.upsert_job_application(
                f"Company {i}", f"Role {i}", status=st, resume_version="ats_v1", email_status="draft", next_followup_ts=time.time() - 60 if st == "followup_due" else None,
            )
            self.assertTrue(ok, st)
            self.assertIsNotNone(jid)

        # Duplicate submission MUST be refused!
        ok_dup, _jid_dup, msg_dup = self.mem.upsert_job_application(
            "Company 4", "Role 4", status="submitted", url="https://careers.example/4",
        )
        self.assertFalse(ok_dup)
        self.assertIn("Duplicate application prevented", msg_dup)

        # Sensitive data scrubbed from tracker notes!
        self.mem.upsert_job_application("SafeCo", "Analyst", status="shortlisted", notes="token gsk_TrackerSecretKey1234567890")
        rows = self.mem.list_job_applications(limit=30)
        self.assertFalse(any("gsk_TrackerSecretKey1234567890" in str(r["notes"]) for r in rows))

        summary = job_assistant.build_daily_job_summary(self.mem)
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["counts"]["submitted"], 1)
        self.assertGreaterEqual(len(summary["due_followups"]), 1)

    def test_07_voice_routing_skills_mission_and_dashboard_integration(self) -> None:
        # 8 requested natural commands
        r_da = self.router.route("Aero, mere liye Data Analyst jobs find karo.")
        self.assertEqual(r_da[0].kind, "job_search")
        self.assertEqual(r_da[0].target.lower(), "data analyst")

        r_cad = self.router.route("Mohali ke aas-paas AutoCAD Designer jobs search karo.")
        self.assertEqual(r_cad[0].kind, "job_search")
        self.assertEqual(r_cad[0].args["location"].lower(), "mohali")

        self.assertEqual(self.router.route("Is job ke liye mera resume customize karo.")[0].kind, "mission_op")
        self.assertEqual(self.router.route("Recruiter ko application email draft karo.")[0].kind, "mission_op")
        self.assertEqual(self.router.route("Mera application tracker dikhao.")[0].kind, "mission_op")
        self.assertEqual(self.router.route("Aero, Antigravity mein mera code likho.")[0].kind, "mission_op")
        self.assertEqual(self.router.route("Is project ka bug find karke fix karo.")[0].kind, "mission_op")
        self.assertEqual(self.router.route("Tests run karo aur errors solve karo.")[0].kind, "mission_op")

        # Skill registry + MissionEngine deterministic tracker summary
        for sname in (
            "coding.detect_project", "coding.inspect_project", "coding.plan", "coding.worktree",
            "jobs.profiles", "jobs.discover", "jobs.ats_resume", "jobs.answers",
            "jobs.recruiter_email", "jobs.tracker_summary", "jobs.check_policy",
        ):
            self.assertIsNotNone(self.reg.get(sname), sname)

        eng = MissionEngine(store=self.store, registry=self.reg, memory=self.mem)
        m = eng.create_and_plan("show job application tracker summary")
        out = eng.run_mission(m["task_id"])
        self.assertEqual(out["status"], "COMPLETED")

        # Dashboard snapshot includes additive career/coding keys (mock Ollama probe for offline determinism)
        with mock.patch("local_agent.dashboard.resources.probe_ollama_models_info", return_value={"ok": False, "installed": [], "loaded": []}):
            snap = dashboard.collect_dashboard_status(memory=self.mem)
        self.assertIn("job_tracker_summary", snap)
        self.assertIn("active_coding_project", snap)


if __name__ == "__main__":
    unittest.main()
