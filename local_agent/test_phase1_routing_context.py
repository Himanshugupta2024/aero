"""Phase 1 failing-first regression tests: normalization, compound splitting, job context & safety."""

from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from local_agent.job_assistant import search_jobs
from local_agent.memory import MemoryStore
from local_agent.models import AppEntry
from local_agent.router import IntentRouter
from local_agent.router_lexicon import normalize_spoken


class _MockAppIndex:
    def resolve_app(self, name: str) -> AppEntry | None:
        if "chrome" in (name or "").lower():
            return AppEntry("Google Chrome", r"C:\Program Files\Google\Chrome\Application\chrome.exe", "registry")
        return None

    def resolve_url(self, name: str) -> str:
        m = {
            "linkedin": "https://www.linkedin.com/",
            "youtube": "https://www.youtube.com/",
            "google": "https://www.google.com/",
            "naukri": "https://www.naukri.com/",
            "indeed": "https://in.indeed.com/",
        }
        return m.get((name or "").strip().lower(), "")

    def resolve_browser_exe(self, name: str) -> str:
        return r"C:\Program Files\Google\Chrome\Application\chrome.exe" if "chrome" in (name or "").lower() else ""

    def resolve_folder(self, name: str, **_kw: object) -> str:
        return ""

    def resolve_media(self, name: str, **_kw: object) -> str:
        return ""

    def canonical_browser(self, name: str) -> str:
        return "Google Chrome" if "chrome" in (name or "").lower() else ""

    def resolve_browser_profile(self, *args: object, **_kw: object) -> str:
        return ""

    def resolve_chrome_profile(self, *args: object, **_kw: object) -> str:
        return ""

    def resolve_process_names(self, name: str) -> list[str]:
        return ["chrome.exe"] if "chrome" in (name or "").lower() else []

    def resolve_vlc_exe(self) -> str:
        return ""

    def explorer_dir_from_title(self, title: str) -> str:
        return ""


class TestPhase1RoutingAndContext(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = self._tmp.name
        self.mem = MemoryStore(Path(self.tmp_dir) / "memory.sqlite")
        self.sess_path = Path(self.tmp_dir) / "job_session.json"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _router(self, active_ctx: dict | None = None, stale_ctx: dict | None = None) -> tuple[IntentRouter, list]:
        p1 = mock.patch("local_agent.job_assistant.load_active_job_context", return_value=active_ctx or {})
        p2 = mock.patch("local_agent.job_assistant.load_stale_job_context", return_value=stale_ctx or {}, create=True)
        p1.start()
        p2.start()
        r = IntentRouter(memory=self.mem, app_index=_MockAppIndex())
        return r, [p1, p2]

    def _stop(self, patches: list) -> None:
        for p in patches:
            p.stop()

    def _active_ctx(self, *, listings: list[dict] | None = None, selected_job: dict | None = None) -> dict:
        return {
            "workflow_id": "jw-autocad-1",
            "role": "autocad",
            "keywords": "autocad",
            "location": "mohali",
            "platform": "linkedin",
            "active_platform": "linkedin",
            "platforms": ["linkedin"],
            "inspected_jobs": list(listings or []),
            "shortlisted_jobs": list(listings or []),
            "listings": list(listings or []),
            "selected_job": selected_job,
            "updated_ts": time.time(),
            "expires_at_ts": time.time() + 3600,
        }

    def test_01_chrome_me_open_karo_linkdin(self) -> None:
        r, ps = self._router()
        try:
            self.assertEqual(normalize_spoken("linkedln aytocad lindin linkdin linked in"), "linkedin autocad linkedin linkedin linkedin")
            self.assertEqual(normalize_spoken("check link in bio").lower(), "check link in bio")
            its = r.route("chrome me open karo linkdin")
            self.assertEqual(len(its), 1)
            self.assertEqual(its[0].kind, "open_url")
            self.assertIn("linkedin.com", its[0].target)
            self.assertIn("chrome", str(its[0].args.get("browser") or "").lower())
        finally:
            self._stop(ps)

    def test_02_chrome_me_open_karo_linkedin_fir_jobs_dekho(self) -> None:
        r, ps = self._router(active_ctx=self._active_ctx())
        try:
            its = r.route("chrome me open karo linkedin fir jobs dekho")
            kinds = [i.kind for i in its if i.kind != "wait_ms"]
            self.assertEqual(kinds, ["open_url", "job_workflow"])
            self.assertIn("linkedin.com", its[0].target)
            self.assertEqual([i for i in its if i.kind == "job_workflow"][0].target, "show_shortlist")
        finally:
            self._stop(ps)

    def test_03_linkdin_bhi_apply_jobs(self) -> None:
        # With active context -> deterministic prepare_suitable on linkedin (never bulk-apply)
        r_act, ps = self._router(active_ctx=self._active_ctx())
        try:
            its = r_act.route("linkdin bhi apply jobs")
            self.assertEqual(len(its), 1)
            self.assertEqual(its[0].kind, "job_workflow")
            self.assertEqual(its[0].target, "prepare_suitable")
            self.assertEqual(its[0].args.get("platform"), "linkedin")
            self.assertEqual(its[0].args.get("final_submission"), "manual_approval_required")
        finally:
            self._stop(ps)

        # Without active context -> MUST NOT search for literal role "bhi apply"
        r_no, ps2 = self._router()
        try:
            its_no = r_no.route("linkdin bhi apply jobs")
            self.assertEqual(len(its_no), 1)
            self.assertEqual(its_no[0].kind, "ask_user")
            self.assertEqual(its_no[0].args.get("slot"), "job_role")
        finally:
            self._stop(ps2)

    def test_04_previous_search_continue_karo_and_stale_context(self) -> None:
        # Active context -> continue previous search deterministically
        r_act, ps = self._router(active_ctx=self._active_ctx())
        try:
            its = r_act.route("previous search continue karo")
            self.assertEqual(len(its), 1)
            self.assertEqual(its[0].kind, "job_workflow")
            self.assertEqual(its[0].target, "show_shortlist")
        finally:
            self._stop(ps)

        # Stale/expired context -> ask before reusing it!
        stale = {
            "workflow_id": "jw-old",
            "role": "autocad",
            "location": "mohali",
            "platform": "linkedin",
            "updated_ts": time.time() - 7200,
        }
        r_stale, ps2 = self._router(active_ctx={}, stale_ctx=stale)
        try:
            its_st = r_stale.route("previous search continue karo")
            self.assertEqual(len(its_st), 1)
            self.assertEqual(its_st[0].kind, "ask_user")
            self.assertIn("autocad", its_st[0].target.lower())
            self.assertIn("mohali", its_st[0].target.lower())
            self.assertIn("linkedin", its_st[0].target.lower())
        finally:
            self._stop(ps2)

    def test_05_apply_karo_jo_suitable_mile(self) -> None:
        r_act, ps = self._router(active_ctx=self._active_ctx())
        try:
            its = r_act.route("apply karo jo suitable mile")
            self.assertEqual(len(its), 1)
            self.assertEqual(its[0].kind, "job_workflow")
            self.assertEqual(its[0].target, "prepare_suitable")
            self.assertEqual(its[0].args.get("final_submission"), "manual_approval_required")
        finally:
            self._stop(ps)

        # Without active context -> ask specific job role instead of "Didn't understand"
        r_no, ps2 = self._router()
        try:
            its_no = r_no.route("apply karo jo suitable mile")
            self.assertEqual(len(its_no), 1)
            self.assertEqual(its_no[0].kind, "ask_user")
        finally:
            self._stop(ps2)

    def test_06_linkedin_kholo_autocad_jobs_dikhao_and_trailing_job(self) -> None:
        r, ps = self._router()
        try:
            its = r.route("LinkedIn kholo, AutoCAD jobs dikhao")
            kinds = [i.kind for i in its if i.kind != "wait_ms"]
            self.assertEqual(kinds, ["open_url", "job_search"])
            jb = [i for i in its if i.kind == "job_search"][0]
            self.assertEqual(jb.target.lower(), "autocad")
            self.assertEqual(jb.args.get("platforms"), ["linkedin"])

            # Evidence #3: trailing "apply karo job" must STILL extract autocad!
            its2 = r.route("chrome me linkdin open karo or autocad ke liye job find karo mohali me agr mile to apply karo job")
            jb2 = [i for i in its2 if i.kind == "job_search"]
            self.assertEqual(len(jb2), 1)
            self.assertEqual(jb2[0].target.lower(), "autocad")
            self.assertEqual(jb2[0].args.get("location").lower(), "mohali")
            self.assertEqual(jb2[0].args.get("platforms"), ["linkedin"])

            # Typo variants: linkedln + aytocad
            its3 = r.route("linkedln me aytocad jobs dhundo mohali me")
            self.assertEqual(len(its3), 1)
            self.assertEqual(its3[0].kind, "job_search")
            self.assertEqual(its3[0].target.lower(), "autocad")
            self.assertEqual(its3[0].args.get("platforms"), ["linkedin"])
        finally:
            self._stop(ps)

    def test_07_failing_command_with_and_without_active_context(self) -> None:
        # WITH active context: Chrome -> LinkedIn -> continue/prepare active job workflow
        r_act, ps = self._router(active_ctx=self._active_ctx())
        try:
            its = r_act.route("chrome me open karo linkdin fir apply karo")
            non_wait = [i for i in its if i.kind != "wait_ms"]
            self.assertEqual([i.kind for i in non_wait], ["open_url", "job_workflow"])
            self.assertIn("linkedin.com", non_wait[0].target)
            self.assertIn("chrome", str(non_wait[0].args.get("browser") or "").lower())
            self.assertEqual(non_wait[1].target, "prepare_suitable")
            self.assertEqual(non_wait[1].args.get("platform"), "linkedin")
            self.assertEqual(non_wait[1].args.get("final_submission"), "manual_approval_required")
        finally:
            self._stop(ps)

        # WITHOUT active context: Chrome -> LinkedIn -> ask what job to find!
        r_no, ps2 = self._router()
        try:
            its_no = r_no.route("chrome me open karo linkdin fir apply karo")
            non_wait = [i for i in its_no if i.kind != "wait_ms"]
            self.assertEqual([i.kind for i in non_wait], ["open_url", "ask_user"])
            self.assertIn("linkedin.com", non_wait[0].target)
            self.assertEqual(non_wait[1].args.get("slot"), "job_role")
        finally:
            self._stop(ps2)

    def test_08_no_selected_job_does_not_bulk_apply(self) -> None:
        with mock.patch("webbrowser.open_new_tab", return_value=True):
            search_jobs("AutoCAD", location="Mohali", platforms=["linkedin"], open_browser=False, save_report=False, session_path=self.sess_path)
        raw = json.loads(self.sess_path.read_text(encoding="utf-8"))
        sample_job = {"title": "AutoCAD Designer", "company": "Acme CAD", "location": "Mohali", "url": "https://www.linkedin.com/jobs/view/123"}
        raw["inspected_jobs"] = [sample_job]
        raw["inspected_listings"] = [sample_job]
        raw["shortlisted_jobs"] = [sample_job]
        raw["shortlisted_listings"] = [sample_job]
        raw["listings"] = [sample_job]
        raw["selected_job"] = None
        raw["workflows"][raw["workflow_id"]].update({k: v for k, v in raw.items() if k != "workflows"})
        self.sess_path.write_text(json.dumps(raw), encoding="utf-8")

        from local_agent.job_assistant import prepare_suitable_applications

        # When no job is selected, MUST NOT silently bulk-apply; return needs-pick / manual approval!
        res = prepare_suitable_applications(session_path=self.sess_path, selected_only=True)
        self.assertFalse(res["ok"])
        self.assertEqual(res.get("prepared_count", 0), 0)

    def test_09_explicit_unrelated_new_task_replaces_context(self) -> None:
        r, ps = self._router(active_ctx=self._active_ctx())
        try:
            r.context_mgr.create_task(
                task_type="job_search",
                user_intent="Find AutoCAD jobs in Mohali",
                task_parameters={"role": "autocad", "location": "mohali"},
                entities={"last_platform": "linkedin"},
            )
            its_time = r.route("what time is it")
            self.assertEqual(its_time[0].kind, "system_info")
            # New explicit task replaces context_mgr active task cleanly.
            r.context_mgr.create_task(task_type="file_search", user_intent="Find budget.xlsx", entities={"last_file": r"C:\tmp\budget.xlsx"})
            self.assertEqual(r.context_mgr.get_active_task()["active_task_type"], "file_search")
            self.assertIsNone(r.context_mgr.resolve_followup("apply karo"))
        finally:
            self._stop(ps)

    def test_10_captcha_and_approval_safety(self) -> None:
        from local_agent.job_assistant import check_portal_security_block

        blk = check_portal_security_block("Please complete reCAPTCHA to verify you are human")
        self.assertTrue(blk["blocked"])
        r_act, ps = self._router(active_ctx=self._active_ctx())
        try:
            its = r_act.route("auto apply all jobs on linkedin")
            self.assertEqual(its[0].kind, "answer")
            self.assertNotEqual(its[0].kind, "job_workflow")
        finally:
            self._stop(ps)


if __name__ == "__main__":
    unittest.main()
