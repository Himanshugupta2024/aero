"""End-to-end mocked tests for Aero Cross-Application Task Orchestration (all 7 scenarios + lineage + waves)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_agent import (
    app_registry,
    cdp_client,
    email_drafter,
    job_assistant,
    permission_policy,
    planner,
)
from local_agent.artifact_store import ArtifactStore
from local_agent.memory import MemoryStore
from local_agent.mission_engine import MissionEngine
from local_agent.skill_registry import build_default_registry
from local_agent.task_state import TaskStateStore


class _FakeBrain:
    def ask_text(self, prompt: str, **_kw):
        from local_agent.brain import BrainReply

        return BrainReply(
            ok=True,
            text="Solar capacity grew 28% in 2026.\nUtility-scale PV costs dropped 14%.\nGrid storage adoption doubled.",
            provider="groq",
            model="fake",
        )


class TestCrossAppOrchestration(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.db = self.root / "missions.sqlite"
        self.art_dir = self.root / "artifacts"
        self.out_dir = self.root / "docs"
        self.out_dir.mkdir()
        self.store = TaskStateStore(self.db)
        self.artifacts = ArtifactStore(db_path=self.db, artifacts_dir=self.art_dir)
        self.mem = MemoryStore(path=self.root / "mem.sqlite")
        self.reg = build_default_registry()
        self.engine = MissionEngine(
            store=self.store,
            registry=self.reg,
            memory=self.mem,
            brain=_FakeBrain(),
            artifact_store=self.artifacts,
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _allow_temp_paths(self):
        return (
            mock.patch("local_agent.office_ops._prepare_output_path", side_effect=lambda fn, out_dir=None, allowed_roots=None: (self.out_dir / fn, "")),
            mock.patch("local_agent.permission_policy.is_protected_path", return_value=(False, "")),
            mock.patch("local_agent.image_gen.is_protected_path", return_value=(False, "")),
            mock.patch("local_agent.social_studio.is_protected_path", return_value=(False, "")),
            mock.patch("local_agent.artifact_store.is_protected_path", return_value=(False, "")),
        )

    def test_01_chatgpt_research_to_word_report_with_lineage(self) -> None:
        p1, p2, p3, p4, p5 = self._allow_temp_paths()
        fake_cdp_cap = {"ok": True, "status": "captured", "actual_url": "https://chatgpt.com/c/123", "response_text": "Solar PV grew 28% YoY.\nIndia added 25 GW."}
        with p1, p2, p3, p4, p5, mock.patch("local_agent.cdp_client.read_web_ai_response", return_value=fake_cdp_cap):
            m = self.engine.create_and_plan(
                "ChatGPT solar research to Word report",
                explicit_steps=[
                    {"step_id": "res", "skill": "research.chatgpt_or_fallback", "params": {"prompt": "solar trends", "prefer_chatgpt_cdp": True}, "depends_on": []},
                    {"step_id": "doc", "skill": "office.docx_from_artifact", "params": {"title": "Solar Trends Report", "source_text": "$step.res.response_text", "out_dir": str(self.out_dir)}, "depends_on": ["res"]},
                ],
            )
            out = self.engine.run_mission(m["task_id"])
        self.assertEqual(out["status"], "COMPLETED", out)
        arts = self.artifacts.list_artifacts(task_id=m["task_id"])
        docx_art = next(a for a in arts if a["kind"] == "docx")
        self.assertTrue(docx_art["verified"])
        self.assertTrue(Path(docx_art["file_path"]).is_file())
        lin = self.artifacts.get_lineage(docx_art["artifact_id"])
        self.assertTrue(lin["parents"], lin)

    def test_02_and_03_research_to_excel_analysis_to_powerpoint_chain(self) -> None:
        p1, p2, p3, p4, p5 = self._allow_temp_paths()
        with p1, p2, p3, p4, p5, mock.patch("local_agent.cdp_client.read_web_ai_response", return_value={"ok": False, "auth_required": False}):
            m = self.engine.create_and_plan(
                "Solar research -> Excel -> PPTX",
                explicit_steps=[
                    {"step_id": "res", "skill": "research.chatgpt_or_fallback", "params": {"prompt": "solar industry trends", "prefer_chatgpt_cdp": False}, "depends_on": []},
                    {
                        "step_id": "xls",
                        "skill": "office.xlsx_analysis",
                        "params": {
                            "title": "Solar Growth Analysis",
                            "headers": ["Year", "GW Added"],
                            "rows": [[2023, 12], [2024, 18], [2025, 25]],
                            "chart_type": "bar",
                            "out_dir": str(self.out_dir),
                        },
                        "depends_on": ["res"],
                    },
                    {
                        "step_id": "ppt",
                        "skill": "office.pptx_from_data",
                        "params": {
                            "title": "Solar Industry Deck",
                            "xlsx_path": "$artifact.xls.xlsx",
                            "source_text": "$step.res.response_text",
                            "out_dir": str(self.out_dir),
                        },
                        "depends_on": ["res", "xls"],
                    },
                ],
            )
            out = self.engine.run_mission(m["task_id"])
        self.assertEqual(out["status"], "COMPLETED", out)
        arts = self.artifacts.list_artifacts(task_id=m["task_id"])
        xls_art = next(a for a in arts if a["kind"] == "xlsx")
        ppt_art = next(a for a in arts if a["kind"] == "pptx")
        self.assertGreaterEqual(xls_art["meta"]["formula_count"], 5)
        self.assertEqual(xls_art["meta"]["chart_count"], 1)
        self.assertGreaterEqual(ppt_art["meta"]["slide_count"], 3)
        self.assertIn(xls_art["artifact_id"], ppt_art["parents"])

        # Cross-mission lookup: resolve earlier verified report/analysis without re-running research!
        found = self.artifacts.resolve_artifact("Solar Growth Analysis", kind="xlsx")
        self.assertIsNotNone(found)
        self.assertEqual(found["artifact_id"], xls_art["artifact_id"])

    def test_04_browser_research_to_pdf_report(self) -> None:
        p1, p2, p3, p4, p5 = self._allow_temp_paths()
        with p1, p2, p3, p4, p5:
            m = self.engine.create_and_plan(
                "Research solar trends and create PDF report",
                explicit_steps=[
                    {"step_id": "res", "skill": "research.chatgpt_or_fallback", "params": {"prompt": "solar growth", "prefer_chatgpt_cdp": False}, "depends_on": []},
                    {"step_id": "pdf", "skill": "office.pdf_report", "params": {"title": "Solar Trends PDF", "source_text": "$step.res.response_text", "sources": ["https://example.com/solar"], "out_dir": str(self.out_dir)}, "depends_on": ["res"]},
                ],
            )
            out = self.engine.run_mission(m["task_id"])
        self.assertEqual(out["status"], "COMPLETED", out)
        pdf_art = next(a for a in self.artifacts.list_artifacts(task_id=m["task_id"]) if a["kind"] == "pdf")
        self.assertTrue(pdf_art["verified"])
        self.assertGreaterEqual(pdf_art["meta"]["pages"], 1)
        from pypdf import PdfReader

        txt = PdfReader(pdf_art["file_path"]).pages[0].extract_text()
        self.assertIn("Solar Trends PDF", txt)

    def test_05_06_07_jobs_email_approval_and_canva_fallback(self) -> None:
        p1, p2, p3, p4, p5 = self._allow_temp_paths()
        with p1, p2, p3, p4, p5:
            # Scenario 5: job preview card (never auto-submits)
            card = job_assistant.build_application_preview_card(
                {"title": "AutoCAD Fresher", "company": "Acme", "description": "AutoCAD"},
                profile={"full_name": "Alex Rivera", "skills": "AutoCAD"},
            )
            self.assertFalse(card["submitted"])
            self.assertTrue(card["requires_approval"])

            # Scenario 6: email send pauses in WAITING_APPROVAL (0 sends)
            m_mail = self.engine.create_and_plan(
                "email reply",
                explicit_steps=[{"step_id": "snd", "skill": "email.send", "params": {"to": "hr@acme.com", "subject": "Re: Interview", "body": "Thank you"}}],
            )
            self.assertEqual(m_mail["status"], "WAITING_APPROVAL")
            self.assertFalse(email_drafter.GmailApiAdapter(environ={}).send_message("hr@acme.com", "Hi", "Body", user_approved=False)["sent"])

            # Scenario 7: Canva unset -> honest manual_handoff + Pillow fallback verified image artifact
            m_cv = self.engine.create_and_plan(
                "canva asset",
                explicit_steps=[{"step_id": "cv", "skill": "canva.create_asset", "params": {"prompt": "Solar Deck Banner", "out_dir": str(self.out_dir)}}],
            )
            with mock.patch.dict("os.environ", {"CANVA_API_KEY": ""}, clear=False):
                out_cv = self.engine.run_mission(m_cv["task_id"])
            self.assertEqual(out_cv["status"], "COMPLETED", out_cv)
            img_art = next(a for a in self.artifacts.list_artifacts(task_id=m_cv["task_id"]) if a["kind"] == "image")
            self.assertTrue(img_art["verified"])

    def test_08_app_registry_permissions_waves_and_auth_pause(self) -> None:
        # App capability registry never assumes ChatGPT signed in; falls back cleanly.
        probed = app_registry.probe_app_capabilities(environ={}, cdp_probe_fn=lambda: [])
        sel_chat = app_registry.select_best_tool("chatgpt", action="research", probed=probed)
        self.assertTrue(sel_chat["ok"])
        self.assertNotEqual(sel_chat["selected_app"], "chatgpt")  # fell back when CDP closed
        sel_canva = app_registry.select_best_tool("canva", probed=probed)
        self.assertEqual(sel_canva["selected_app"], "image_gen")

        # 10-action permission matrix stays fail-closed.
        self.assertEqual(permission_policy.classify_action_verb("read").tier, "readonly")
        self.assertEqual(permission_policy.classify_action_verb("research").tier, "readonly")
        self.assertEqual(permission_policy.classify_action_verb("draft").tier, "reversible_local")
        self.assertTrue(permission_policy.classify_action_verb("paste_external").requires_approval)
        self.assertTrue(permission_policy.classify_action_verb("send").requires_approval)
        self.assertTrue(permission_policy.classify_action_verb("publish").requires_approval)
        self.assertTrue(permission_policy.classify_action_verb("submit").requires_approval)
        self.assertTrue(permission_policy.classify_action_verb("purchase").requires_approval)
        self.assertTrue(permission_policy.classify_action_verb("unknown_verb").blocked)

        # DAG wave grouping groups independent roots together.
        s1 = planner.Subtask("a", "A", "x", {})
        s2 = planner.Subtask("b", "B", "x", {})
        s3 = planner.Subtask("c", "C", "x", {}, depends_on=["a", "b"])
        waves = planner.group_topo_waves([s1, s2, s3])
        self.assertEqual([[s.id for s in w] for w in waves], [["a", "b"], ["c"]])

        # ChatGPT CAPTCHA/login wall pauses honestly (never bypasses!).
        auth_res = cdp_client.read_web_ai_response(
            probe_fn=lambda **kw: [{"url": "https://chatgpt.com", "webSocketDebuggerUrl": "ws://127.0.0.1/fake"}],
            eval_fn=lambda ws, js, **kw: (True, {"url": "https://chatgpt.com", "title": "Just a moment", "bodySample": "Verify you are human Cloudflare"}, ""),
            sleep_fn=lambda _s: None,
        )
        self.assertFalse(auth_res["ok"])
        self.assertTrue(auth_res["auth_required"])

        # Replay zero side effects.
        m_rep = self.engine.create_and_plan("Research solar trends and create PDF report", replay=True)
        out_rep = self.engine.run_mission(m_rep["task_id"], dry_run=True)
        self.assertEqual(out_rep["status"], "COMPLETED")
        self.assertEqual(out_rep["side_effects_attempted"], 0)


if __name__ == "__main__":
    unittest.main()
