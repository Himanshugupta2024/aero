"""Regression tests for the 2026-12-20 live standby bugs and local autonomy routes."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_agent import auto_apply_engine, job_assistant
from local_agent.brain import AeroBrain, BrainReply
from local_agent.executor import Intent, WindowsExecutor
from local_agent.memory import MemoryStore
from local_agent.router import IntentRouter, combine_clarification_reply


class TestLiveBugfixes20261220(unittest.TestCase):
    def setUp(self) -> None:
        self.router = IntentRouter()

    def test_job_role_clarify_and_match_preserves_autocad_role_and_apply_flag(self) -> None:
        raw_reply = "CtVaj, Mohali, search on LinkedIn job for AutoCAD designer and also apply it."
        combined = combine_clarification_reply("find jobs on linkedin", "job_role", raw_reply)
        self.assertEqual(combined, raw_reply.rstrip("."))

        for text in (
            combined,
            "find CtVaj, Mohali, search on LinkedIn job for AutoCAD designer and also apply it jobs on linkedin",
        ):
            with self.subTest(text=text):
                intents = self.router.route(text)
                self.assertEqual(len(intents), 1, intents)
                it = intents[0]
                self.assertEqual(it.kind, "job_search")
                self.assertEqual(it.target, "AutoCAD designer")
                self.assertEqual(it.args.get("location"), "Mohali")
                self.assertEqual(it.args.get("platforms"), ["linkedin"])
                self.assertTrue(it.args.get("apply_requested"))

    def test_open_chrome_and_find_jobs_still_splits(self) -> None:
        intents = self.router.route("Open chrome and find jobs in mohali.")
        self.assertEqual(intents[0].kind, "open_app")
        self.assertEqual(intents[-1].kind, "ask_user")
        self.assertEqual(intents[-1].args.get("slot"), "job_role")

    def test_close_and_reopen_or_restart_chrome_is_deterministic(self) -> None:
        for phrase in ("Close Chrome and reopen Chrome.", "restart Chrome", "Chrome restart karo"):
            with self.subTest(phrase=phrase):
                intents = self.router.route(phrase)
                self.assertEqual([i.kind for i in intents], ["close_app", "open_app"], intents)
                self.assertEqual([i.target for i in intents], ["Google Chrome", "Google Chrome"])

        reopen_only = self.router.route("reopen Chrome")
        self.assertEqual([i.kind for i in reopen_only], ["open_app"])
        self.assertEqual(reopen_only[0].target, "Google Chrome")

        tab_shortcut = self.router.route("reopen closed tab")
        self.assertEqual(tab_shortcut[0].kind, "hotkey")
        self.assertEqual(tab_shortcut[0].target, "control+shift+t")

    def test_autoapply_voice_routes_vs_blanket_refusal(self) -> None:
        st = self.router.route("auto apply status")
        self.assertEqual([(i.kind, i.target) for i in st], [("job_workflow", "autoapply_status")])

        for phrase in ("run auto apply", "auto apply chalao", "start job auto-apply"):
            with self.subTest(phrase=phrase):
                res = self.router.route(phrase)
                self.assertEqual([(i.kind, i.target) for i in res], [("job_workflow", "autoapply_run")])

        for refusal in ("Why manually? You can do it.", "apply to all", "auto apply for me", "khud apply karo"):
            with self.subTest(refusal=refusal):
                res = self.router.route(refusal)
                self.assertEqual(res[0].kind, "answer")
                low = res[0].target.lower()
                self.assertTrue("auto-submit" in low or "auto-apply" in low, res[0].target)

    def test_executor_job_search_apply_requested_reports_honest_manual_gate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mem = MemoryStore(Path(td) / "mem.sqlite")
            ex = WindowsExecutor(memory=mem)
            fake_res = {
                "ok": True,
                "message": "Opened Linkedin job search for 'AutoCAD designer' in Mohali.",
            }
            with mock.patch.object(job_assistant, "search_jobs", return_value=fake_res), mock.patch(
                "local_agent.auto_apply_policy.load_auto_apply_policy",
                return_value={"enabled": False, "standing_auth_enabled": False, "official_api_authorized": {}},
            ):
                res = ex.run_one(
                    Intent(
                        "job_search",
                        target="AutoCAD designer",
                        args={"location": "Mohali", "platforms": ["linkedin"], "apply_requested": True},
                    )
                )
            self.assertTrue(res.ok)
            self.assertIn("Auto-apply requested", res.message)
            self.assertIn("stays manual", res.message)

    def test_executor_autoapply_status_and_run_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mem = MemoryStore(Path(td) / "mem.sqlite")
            ex = WindowsExecutor(memory=mem)
            with mock.patch.object(
                auto_apply_engine,
                "build_auto_apply_reports",
                return_value={
                    "ok": True,
                    "policy": {"enabled": False, "standing_auth_enabled": False, "paused": False},
                    "metrics": {"jobs_discovered": 0, "applications_prepared": 0, "applications_submitted": 0, "manual_required": 0},
                },
            ):
                res_st = ex.run_one(Intent("job_workflow", target="autoapply_status"))
            self.assertTrue(res_st.ok)
            self.assertIn("standing_auth=False", res_st.message)

            with mock.patch.object(
                auto_apply_engine,
                "run_auto_apply_cycle",
                return_value={"ok": False, "error": "AutoApply policy disabled.", "prepared": 0, "submitted": 0, "blocked": 0},
            ):
                res_run = ex.run_one(Intent("job_workflow", target="autoapply_run", args={"dry_run": True}))
            self.assertFalse(res_run.ok)
            self.assertIn("disabled", res_run.message.lower())

    def test_brain_last_call_count_and_groq_reasoning_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg_p = Path(td) / "brain.json"
            cfg_p.write_text(json.dumps({"mode": "auto", "groq_model": "openai/gpt-oss-20b"}), encoding="utf-8")
            env_p = Path(td) / ".env"
            env_p.write_text("", encoding="utf-8")
            b = AeroBrain(
                env_path=env_p,
                config_path=cfg_p,
                environ={"GROQ_API_KEY": "gsk_test_dummy_key_1234567890", "GEMINI_API_KEY": "AIza_test_dummy_key_1234567890"},
            )
            self.assertEqual(b.last_call_count, 0)

            models_called: list[str] = []

            def fake_chat(**kwargs):
                models_called.append(kwargs["model"])
                if len(models_called) == 1:
                    return BrainReply(False, "", "groq", kwargs["model"], "No text returned by groq (reasoning-only/truncated)")
                return BrainReply(True, '{"steps":[]}', "groq", kwargs["model"])

            with mock.patch.object(b, "_call_openai_chat", side_effect=fake_chat):
                obj, used = b.ask_json("test", task_type="json")
            self.assertEqual(obj, {"steps": []})
            self.assertIn("groq:", used)
            self.assertEqual(b.last_call_count, 1)
            self.assertEqual(len(models_called), 2)

            b._cooldown_until["groq"] = 1e18
            with mock.patch.object(b, "_call_gemini", return_value=BrainReply(True, "ok", "gemini", "g")):
                rep = b.ask_text("hi", task_type="json")
            self.assertTrue(rep.ok)
            self.assertEqual(b.last_call_count, 1)

    def test_runner_audio_duration_uses_audio_not_pcm(self) -> None:
        src = Path(__file__).with_name("runner.py").read_text(encoding="utf-8")
        self.assertIn("audio_duration_s=round(len(audio) / max(1.0, float(rate) * 2.0), 2)", src)
        self.assertNotIn("audio_duration_s=round(len(pcm) / max(1.0, float(rate) * 2.0), 2)", src)


if __name__ == "__main__":
    unittest.main()
