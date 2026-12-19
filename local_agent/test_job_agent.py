"""Isolated tests for Aero 3.0 Phase 3 — Skill 2: Job Application Agent."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_agent import job_assistant, permission_policy
from local_agent.memory import MemoryStore
from local_agent.mission_engine import MissionEngine
from local_agent.skill_registry import build_default_registry
from local_agent.task_state import TaskStateStore


class TestJobApplicationAgent(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.rdir = self.root / "resumes"
        self.rdir.mkdir()
        self.cad_pdf = self.rdir / "Himanshu_AutoCAD_2026.pdf"
        self.py_pdf = self.rdir / "Himanshu_Python_Dev.pdf"
        self.cad_pdf.write_bytes(b"%PDF-1.4 cad")
        self.py_pdf.write_bytes(b"%PDF-1.4 py")
        self.sess = self.root / "job_session.json"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_multi_resume_selection_and_preview_card(self) -> None:
        prof = {
            "full_name": "Himanshu Gupta",
            "email": "h@example.com",
            "phone": "9999999999",
            "years_exp": "Fresher",
            "skills": "AutoCAD, 2D Drafting, Python",
            "resumes": {"autocad": str(self.cad_pdf), "python": str(self.py_pdf)},
        }
        with mock.patch("local_agent.permission_policy.is_protected_path", return_value=(False, "")):
            pick = job_assistant.select_resume("AutoCAD Draftsman", description="Need 2D Drafting in AutoCAD", profile=prof)
            self.assertTrue(pick["ok"], pick)
            self.assertEqual(Path(pick["selected_resume"]).name, "Himanshu_AutoCAD_2026.pdf")

            card = job_assistant.build_application_preview_card(
                {"title": "AutoCAD Draftsman", "company": "BuildCorp", "location": "Mohali", "url": "https://www.linkedin.com/jobs/view/1", "description": "AutoCAD 2D Drafting"},
                profile=prof,
                form_preview={"filled": ["full_name", "email"], "skipped": ["notice_period"]},
                tracker_row={"status": "shortlisted"},
            )
            self.assertTrue(card["ok"])
            self.assertFalse(card["submitted"])
            self.assertTrue(card["requires_approval"])
            self.assertEqual(card["application_state"], "ready_for_review")
            self.assertEqual(card["skipped_questions"], ["notice_period"])
            self.assertEqual(card["tracker_status"], "shortlisted")

    def test_checkpoint_save_resume_and_strict_submission_verifier(self) -> None:
        ck = job_assistant.save_application_checkpoint(
            "m-job1",
            {"title": "AutoCAD Fresher", "company": "Acme", "url": "https://www.linkedin.com/jobs/view/9"},
            stage="preview_ready",
            resume_path=str(self.cad_pdf),
            skipped_questions=["expected_salary"],
            session_path=self.sess,
        )
        self.assertTrue(ck["ok"])
        loaded = job_assistant.load_application_checkpoint(session_path=self.sess)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["task_id"], "m-job1")
        self.assertEqual(loaded["stage"], "preview_ready")

        # Missing approval or missing evidence MUST fail honestly.
        v1 = job_assistant.verify_submission_evidence(user_approved=False, confirmation_id="CONF-12345")
        self.assertFalse(v1["verified_submitted"])
        v2 = job_assistant.verify_submission_evidence(user_approved=True, confirmation_text="I applied!")
        self.assertFalse(v2["verified_submitted"])

        v3 = job_assistant.verify_submission_evidence(user_approved=True, confirmation_text="Thank you for applying to Acme!")
        self.assertTrue(v3["ok"] and v3["verified_submitted"])
        self.assertEqual(v3["application_state"], "confirmed_submitted")

    def test_permissions_and_mission_dry_run(self) -> None:
        reg = build_default_registry()
        for nm, want_tier in (
            ("jobs.select_resume", "readonly"),
            ("jobs.preview_card", "readonly"),
            ("jobs.verify_submission", "readonly"),
            ("jobs.submit", "job_submit"),
        ):
            sp = reg.get(nm)
            self.assertIsNotNone(sp)
            dec = permission_policy.classify_skill_permission(nm, {"role": "AutoCAD"}, declared_tier=sp.permission_tier)
            self.assertEqual(dec.tier, want_tier)

        me = MissionEngine(store=TaskStateStore(self.root / "m.sqlite"), registry=reg, memory=MemoryStore(path=self.root / "mem.sqlite"))
        m = me.create_and_plan(
            "job preview dry run",
            explicit_steps=[{"step_id": "jp1", "skill": "jobs.preview_card", "params": {"role": "AutoCAD Fresher", "company": "Acme"}}],
            replay=True,
        )
        out = me.run_mission(m["task_id"], dry_run=True)
        self.assertEqual(out["status"], "COMPLETED")
        self.assertEqual(out["side_effects_attempted"], 0)


if __name__ == "__main__":
    unittest.main()
