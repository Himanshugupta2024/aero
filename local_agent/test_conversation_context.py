"""Regression tests for shared persistent ConversationContextManager (17 scenarios)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_agent.context_state import (
    TASK_LIFECYCLE_EVENTS,
    ConversationContextManager,
)
from local_agent.memory import MemoryStore
from local_agent.models import ExecutionResult as ActionResult, Intent
from local_agent.quick_bar import execute_bar_command
from local_agent.router import IntentRouter, combine_clarification_reply


class _StubAppIndex:
    def resolve_url(self, name: str) -> str:
        return {
            "linkedin": "https://www.linkedin.com",
            "youtube": "https://www.youtube.com",
        }.get((name or "").strip().lower(), "")

    def resolve_browser_exe(self, name: str) -> str:
        return r"C:\Program Files\Google\Chrome\Application\chrome.exe" if "chrome" in (name or "").lower() else ""

    def resolve_app(self, name: str) -> object | None:
        if "chrome" in (name or "").lower():
            from local_agent.models import AppEntry

            return AppEntry(name="Google Chrome", launch_target=r"C:\Program Files\Google\Chrome\Application\chrome.exe", source="registry")
        return None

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


class _StubExecutor:
    def run_all(self, intents: list[Intent], **_kw: object) -> list[ActionResult]:
        return [self.execute(it) for it in intents]

    def execute(self, intent: Intent) -> ActionResult:
        if intent.kind == "open_app":
            return ActionResult(ok=True, message=f"Opened {intent.target}", data={"app": intent.target})
        if intent.kind == "find_file":
            return ActionResult(ok=True, message="Found budget.xlsx", data={"file_path": r"C:\Users\Test\Downloads\budget.xlsx"})
        if intent.kind == "job_search":
            return ActionResult(ok=True, message=f"Opened job search for {intent.target}", data={"role": intent.target})
        return ActionResult(ok=True, message=f"Executed {intent.kind}:{intent.target}", data={})


def _isolated_router(tmp_dir: str, **ctx_kw: object) -> IntentRouter:
    mem = MemoryStore(Path(tmp_dir) / "memory.sqlite")
    router = IntentRouter(memory=mem, app_index=_StubAppIndex())
    if ctx_kw:
        router.context_mgr = ConversationContextManager(path=Path(tmp_dir) / "conversation_context.json", **ctx_kw)
    return router


class ConversationContextTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = self._tmp.name
        # Prevent host ~/.aero/job_session.json from leaking into isolated tests.
        self._job_ctx_patch = mock.patch("local_agent.job_assistant.load_active_job_context", return_value=None)
        self._job_ctx_patch.start()

    def tearDown(self) -> None:
        self._job_ctx_patch.stop()
        self._tmp.cleanup()

    def test_01_multi_turn_job_search_continuation(self) -> None:
        r = _isolated_router(self.tmp_dir)
        r.record_outcome(
            [Intent("job_search", target="AutoCAD", args={"location": "Mohali", "platforms": ["linkedin"]}, raw_text="Mohali me AutoCAD jobs find karo")],
            ActionResult(ok=True, message="LinkedIn job search opened", data={"role": "AutoCAD", "location": "Mohali"}),
            raw_text="Chrome me LinkedIn open karo aur Mohali me AutoCAD jobs find karo.",
        )
        follow = r.route("apply karo jo suitable mile")
        self.assertEqual(len(follow), 1)
        self.assertEqual(follow[0].kind, "job_workflow")
        self.assertEqual(follow[0].target, "prepare_suitable")
        self.assertEqual(follow[0].args.get("role"), "AutoCAD")
        self.assertEqual(follow[0].args.get("location"), "Mohali")
        self.assertTrue(follow[0].args.get("context_task_id"))

    def test_02_apply_karo_jo_suitable_mile_manual_approval(self) -> None:
        r = _isolated_router(self.tmp_dir)
        tid = r.context_mgr.create_task(
            task_type="job_search",
            user_intent="Find AutoCAD jobs in Mohali",
            task_parameters={"role": "AutoCAD Designer", "location": "Mohali"},
            entities={"last_platform": "linkedin"},
        )
        follow = r.route("Apply karo jo suitable mile.")
        self.assertEqual(len(follow), 1)
        self.assertEqual(follow[0].kind, "job_workflow")
        self.assertEqual(follow[0].args.get("context_task_id"), tid)
        self.assertEqual(follow[0].args.get("final_submission"), "manual_approval_required")

    def test_03_usko_open_karo_file_reference(self) -> None:
        r = _isolated_router(self.tmp_dir)
        fp = r"C:\Users\Test\Downloads\budget_2026.xlsx"
        r.record_outcome(
            [Intent("find_file", target="budget", raw_text="find budget file in Downloads")],
            ActionResult(ok=True, message="Found budget_2026.xlsx", data={"file_path": fp}),
            raw_text="Find budget file in Downloads",
        )
        follow = r.route("Usko open karo.")
        self.assertEqual(len(follow), 1)
        self.assertEqual(follow[0].kind, "open_file")
        self.assertEqual(follow[0].target, fp)

    def test_04_next_page_dikhao(self) -> None:
        r = _isolated_router(self.tmp_dir)
        tid = r.context_mgr.create_task(
            task_type="job_search",
            user_intent="Find CAD jobs in Mohali",
            task_parameters={"role": "CAD", "location": "Mohali"},
        )
        follow = r.route("Next page dikhao.")
        self.assertEqual(len(follow), 1)
        self.assertEqual(follow[0].kind, "job_workflow")
        self.assertEqual(follow[0].target, "next_page")
        self.assertEqual(follow[0].args.get("context_task_id"), tid)

    def test_05_isme_changes_and_total_excel_report(self) -> None:
        r = _isolated_router(self.tmp_dir)
        rp = r"C:\Users\Test\Documents\sales_report.xlsx"
        r.record_outcome(
            [Intent("office_ops", target="excel", raw_text="Create an Excel report")],
            ActionResult(ok=True, message="Created sales_report.xlsx", data={"path": rp}),
            raw_text="Create an Excel report",
        )
        f1 = r.route("Isme changes karo.")
        f2 = r.route("Isme total bhi add karo.")
        for res in (f1, f2):
            self.assertEqual(len(res), 1)
            self.assertEqual(res[0].kind, "office_ops")
            self.assertEqual(res[0].target, rp)
            self.assertEqual(res[0].args.get("op"), "update_active_doc")

    def test_06_hindi_followups(self) -> None:
        r = _isolated_router(self.tmp_dir)
        fp = r"C:\Users\Test\Downloads\notes.pdf"
        r.context_mgr.create_task(task_type="file_search", user_intent="नोट्स खोजो", entities={"last_file": fp})
        self.assertEqual(r.route("उसे खोलो")[0].kind, "open_file")

        r.context_mgr.create_task(task_type="screenshot", user_intent="स्क्रीनशॉट लो", entities={"last_screenshot": "ss_1"})
        ss = r.route("उसे सेव कर दो")
        self.assertEqual(ss[0].kind, "take_screenshot")
        self.assertTrue(ss[0].args.get("save_only"))

        r.context_mgr.create_task(task_type="app_session", user_intent="क्रोम खोलो", entities={"last_browser": "Google Chrome"})
        br = r.route("अब लिंक्डइन खोलो")
        self.assertEqual(br[0].kind, "open_url")
        self.assertIn("linkedin", br[0].target.lower())
        self.assertIn("chrome", str(br[0].args.get("browser") or "").lower())

        r.context_mgr.create_task(task_type="job_search", user_intent="मोहाली में ऑटोकैड जॉब", task_parameters={"role": "AutoCAD", "location": "Mohali"})
        jb = r.route("अप्लाई करो जो जो मिल जाए")
        self.assertEqual(jb[0].kind, "job_workflow")
        self.assertEqual(jb[0].args.get("final_submission"), "manual_approval_required")

    def test_07_hinglish_browser_followup(self) -> None:
        r = _isolated_router(self.tmp_dir)
        r.record_outcome(
            [Intent("open_app", target="Google Chrome", raw_text="Open Chrome")],
            ActionResult(ok=True, message="Opened Google Chrome"),
            raw_text="Open Chrome",
        )
        follow = r.route("Ab LinkedIn kholo.")
        self.assertEqual(len(follow), 1)
        self.assertEqual(follow[0].kind, "open_url")
        self.assertEqual(follow[0].target, "https://www.linkedin.com")
        self.assertEqual(follow[0].args.get("browser"), "Google Chrome")

    def test_08_english_followups(self) -> None:
        r = _isolated_router(self.tmp_dir)
        r.context_mgr.create_task(task_type="file_search", user_intent="Find invoice", entities={"last_file": r"C:\tmp\inv.pdf"})
        self.assertEqual(r.route("open it")[0].kind, "open_file")

        r.context_mgr.create_task(task_type="screenshot", user_intent="Take a screenshot", entities={"last_screenshot": "ss_2"})
        ss = r.route("save it")
        self.assertEqual(ss[0].kind, "take_screenshot")
        self.assertTrue(ss[0].args.get("save_only"))

        r.context_mgr.create_task(task_type="excel_report", user_intent="Create Excel report", task_parameters={"file_path": r"C:\tmp\r.xlsx"})
        ed = r.route("add a total to it")
        self.assertEqual(ed[0].kind, "office_ops")
        self.assertEqual(ed[0].args.get("op"), "update_active_doc")

    def test_09_pending_clarification_merge(self) -> None:
        combined = combine_clarification_reply(
            "Open a website in Brave",
            "website",
            "YouTube",
        )
        self.assertIn("brave", combined.lower())
        self.assertIn("youtube", combined.lower())

    def test_10_multiple_active_tasks_isolated(self) -> None:
        mgr = ConversationContextManager(path=Path(self.tmp_dir) / "ctx.json")
        t1 = mgr.create_task(task_type="job_search", user_intent="AutoCAD jobs", task_parameters={"role": "AutoCAD"})
        t2 = mgr.create_task(task_type="excel_report", user_intent="Create report", task_parameters={"file_path": "r.xlsx"})
        self.assertEqual(mgr.get_active_task(task_id=t1)["active_task_type"], "job_search")
        self.assertEqual(mgr.get_active_task(task_id=t2)["active_task_type"], "excel_report")
        # Completing t1 must NOT close the primary active task t2.
        self.assertTrue(mgr.complete_task(task_id=t1))
        self.assertIsNone(mgr.get_active_task(task_id=t1))
        self.assertIsNotNone(mgr.get_active_task(task_id=t2))
        self.assertEqual(mgr.get_active_task()["active_task_id"], t2)

    def test_11_new_unrelated_task_resets_stale_context(self) -> None:
        r = _isolated_router(self.tmp_dir)
        r.context_mgr.create_task(
            task_type="file_search",
            user_intent="Find old budget",
            task_parameters={"query": "budget"},
            entities={"last_file": r"C:\tmp\old.xlsx"},
        )
        r.context_mgr.create_task(
            task_type="excel_report",
            user_intent="Create new Q4 deck",
            task_parameters={"file_path": r"C:\tmp\q4.xlsx"},
        )
        active = r.context_mgr.get_active_task()
        self.assertEqual(active["active_task_type"], "excel_report")
        self.assertNotIn("query", active["task_parameters"])
        self.assertNotIn("last_file", active["entities"])
        # "usko open karo" must NOT reopen the stale unrelated file.
        self.assertEqual(r.route("usko open karo"), [])

    def test_12_completed_task_does_not_resume(self) -> None:
        r = _isolated_router(self.tmp_dir)
        tid = r.context_mgr.create_task(
            task_type="file_search",
            user_intent="Find report",
            entities={"last_file": r"C:\tmp\done.pdf"},
        )
        self.assertTrue(r.context_mgr.complete_task(task_id=tid))
        self.assertFalse(r.context_mgr.resume_task(task_id=tid))
        self.assertIsNone(r.context_mgr.get_active_task())
        self.assertEqual(r.route("usko open karo"), [])

    def test_13_expired_context_triggers_lifecycle_event(self) -> None:
        mgr = ConversationContextManager(path=Path(self.tmp_dir) / "ctx.json", ttl_s=10.0)
        tid = mgr.create_task(task_type="job_search", user_intent="CAD jobs", ttl_s=10.0, now_ts=100.0)
        self.assertIsNotNone(mgr.get_active_task(now_ts=105.0))
        self.assertIsNone(mgr.get_active_task(now_ts=120.0))
        events = [e["event"] for e in mgr._state.get("lifecycle_log") or []]
        self.assertIn("task_created", events)
        self.assertIn("task_expired", events)
        self.assertTrue(all(e in TASK_LIFECYCLE_EVENTS for e in events))
        self.assertEqual(mgr._state["tasks"][tid]["task_status"], "expired")

    def test_14_session_and_conversation_isolation(self) -> None:
        ctx_path = Path(self.tmp_dir) / "ctx.json"
        m1 = ConversationContextManager(path=ctx_path, session_id="s1", conversation_id="c1")
        m2 = ConversationContextManager(path=ctx_path, session_id="s2", conversation_id="c1")
        m3 = ConversationContextManager(path=ctx_path, session_id="s1", conversation_id="c2")
        m1.create_task(task_type="file_search", user_intent="Find secret_free.txt", entities={"last_file": r"C:\tmp\a.txt"})
        self.assertIsNotNone(m1.get_active_task())
        self.assertIsNone(m2.get_active_task())
        self.assertIsNone(m3.get_active_task())

    def test_15_dashboard_bar_and_voice_share_context(self) -> None:
        # Dashboard / Floating Bar calls execute_bar_command on router_bar
        router_bar = _isolated_router(self.tmp_dir)
        out = execute_bar_command("Open Chrome", router=router_bar, executor=_StubExecutor(), dry_run=False, use_llm=False)
        self.assertTrue(out["ok"])
        # Voice spawns a brand-new IntentRouter pointing at the same MemoryStore dir
        router_voice = _isolated_router(self.tmp_dir)
        follow = router_voice.route("Ab LinkedIn kholo.")
        self.assertEqual(len(follow), 1)
        self.assertEqual(follow[0].kind, "open_url")
        self.assertEqual(follow[0].target, "https://www.linkedin.com")
        self.assertEqual(follow[0].args.get("browser"), "Google Chrome")

    def test_16_safety_approval_and_secret_redaction_enforced(self) -> None:
        mgr = ConversationContextManager(path=Path(self.tmp_dir) / "ctx.json")
        # Sensitive intents (password / OTP) must NOT be persisted.
        blocked_tid = mgr.create_task(task_type="general", user_intent="my otp is 123456 login password secret")
        self.assertEqual(blocked_tid, "")
        self.assertIsNone(mgr.get_active_task())
        # Secret keys in parameters/entities must be scrubbed on write.
        tid = mgr.create_task(
            task_type="job_search",
            user_intent="Find AutoCAD jobs in Mohali",
            task_parameters={
                "role": "AutoCAD",
                "api_key": "fake_key_placeholder",  # secret-scan: allow
                "password": "fake_pw_placeholder",  # secret-scan: allow
                "otp": "000000",
            },
        )
        self.assertTrue(tid)
        raw_text = (Path(self.tmp_dir) / "ctx.json").read_text(encoding="utf-8")
        self.assertNotIn("fake_key_placeholder", raw_text)
        self.assertNotIn("fake_pw_placeholder", raw_text)
        self.assertNotIn('"otp"', raw_text)
        # Apply follow-up never bypasses manual approval.
        fu = mgr.resolve_followup("apply karo")
        self.assertEqual(fu[0].args.get("final_submission"), "manual_approval_required")

    def test_17_context_survives_restart_only_when_active(self) -> None:
        ctx_path = Path(self.tmp_dir) / "ctx.json"
        m1 = ConversationContextManager(path=ctx_path)
        tid = m1.create_task(
            task_type="job_search",
            user_intent="Find AutoCAD jobs in Mohali",
            task_parameters={"role": "AutoCAD", "location": "Mohali"},
        )
        # Simulated restart: new manager instance reads persisted active task.
        m2 = ConversationContextManager(path=ctx_path)
        active = m2.get_active_task()
        self.assertIsNotNone(active)
        self.assertEqual(active["active_task_id"], tid)
        self.assertEqual(active["task_parameters"]["location"], "Mohali")
        # Pause & resume persist cleanly too.
        self.assertTrue(m2.pause_task())
        m3 = ConversationContextManager(path=ctx_path)
        self.assertIsNone(m3.get_active_task())
        self.assertTrue(m3.resume_task())
        self.assertEqual(m3.get_active_task()["active_task_id"], tid)
        # Cancel prevents resurrection across restart.
        self.assertTrue(m3.cancel_task())
        m4 = ConversationContextManager(path=ctx_path)
        self.assertIsNone(m4.get_active_task())


if __name__ == "__main__":
    unittest.main()
