"""Aero CLI 3.0 — Job Assistant Workflow & Microphone Reliability regression suite (15 tests)."""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_agent import brain as brain_mod
from local_agent import job_assistant, mic_config
from local_agent.app_index import AppIndex
from local_agent.brain import AeroBrain, BrainReply
from local_agent.memory import MemoryStore
from local_agent.router import IntentRouter, combine_clarification_reply


class TestJobMicReliabilityV3(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.mem = MemoryStore(path=self.root / "m.sqlite")
        self.brain = AeroBrain(
            env_path=self.root / ".env",
            config_path=self.root / "b.json",
            environ={
                "GROQ_API_KEY": "gsk_test_key_12345678901234567890",
                "GEMINI_API_KEY": "AIzaSyTestKey12345678901234567890",
                "OPENROUTER_API_KEY": "sk-or-v1-testkey12345678901234567890",
            },
            mode="auto",
        )
        self.router = IntentRouter(AppIndex(), brain=self.brain, memory=self.mem)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_01_invalid_mic_device_fallback_names_actual_device(self) -> None:
        notes: list[str] = []

        class _FakeStream:
            def __init__(self, device=None, **_kw):
                if device == 35:
                    raise RuntimeError("PortAudioError")
                self.device = device

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        async def _run():
            with (
                mock.patch("sounddevice.RawInputStream", side_effect=_FakeStream),
                mock.patch.object(mic_config, "probe_device_settings", side_effect=[(False, "PortAudioError")]),
                mock.patch.object(mic_config, "_default_input_label", return_value="IN[1] Microphone Array (Intel)"),
            ):
                gen = mic_config.mic_chunks_for_device(device=35, rate=16000, on_fallback=notes.append)
                with self.assertRaises(StopAsyncIteration):
                    await asyncio.wait_for(gen.__anext__(), timeout=0.05)

        try:
            asyncio.run(_run())
        except asyncio.TimeoutError:
            pass
        self.assertTrue(notes)
        self.assertIn("IN[1] Microphone Array (Intel)", notes[0])
        self.assertIn("IN[35]", notes[0])

    def test_02_stable_mic_selection_excludes_wdmks_phantom(self) -> None:
        devs = [
            {"index": 1, "name": "Microphone Array (Intel Smart)", "host": "MME", "rate": 44100, "channels": 2},
            {"index": 35, "name": "Headset (realme Buds Air7)", "host": "Windows WDM-KS", "rate": 16000, "channels": 1},
        ]
        with mock.patch.object(mic_config, "_default_input_label", return_value="IN[1] Microphone Array (Intel Smart)"):
            idx, lbl = mic_config.resolve_input_device("realme Buds Air7", devices=devs)
        self.assertIsNone(idx)
        self.assertIn("offline", lbl)

    def test_03_mic_reconnection_resolves_mme_when_earbuds_return(self) -> None:
        cfg_p = self.root / "mic.json"
        mic_config.save_preferred_mic("realme Buds Air7", path=cfg_p)
        self.assertEqual(mic_config.load_preferred_mic(path=cfg_p), "realme Buds Air7")
        devs_reconnected = [
            {"index": 1, "name": "Microphone Array (Intel Smart)", "host": "MME", "rate": 44100, "channels": 2},
            {"index": 2, "name": "Headset (realme Buds Air7)", "host": "MME", "rate": 44100, "channels": 1},
            {"index": 35, "name": "Headset (realme Buds Air7)", "host": "Windows WDM-KS", "rate": 16000, "channels": 1},
        ]
        idx, lbl = mic_config.resolve_input_device(mic_config.load_preferred_mic(path=cfg_p), devices=devs_reconnected)
        self.assertEqual(idx, 2)
        self.assertIn("realme Buds Air7", lbl)

    def test_04_chrome_and_linkedin_job_search_workflow(self) -> None:
        js = self.router.route("Now find job, AutoCAD related.")
        self.assertEqual(len(js), 1)
        self.assertEqual(js[0].kind, "job_search")
        self.assertEqual(js[0].target.lower(), "autocad")

        urls = job_assistant.build_job_search_urls("AutoCAD", location="Mohali", platforms=["linkedin"], experience_level="fresher")
        self.assertEqual(len(urls), 1)
        self.assertIn("f_E=2", urls[0]["url"])
        self.assertIn("keywords=AutoCAD", urls[0]["url"])
        self.assertIn("location=Mohali", urls[0]["url"])

    def test_05_shortlist_persistence_and_filter(self) -> None:
        sess_p = self.root / "job_session.json"
        fake_cards = [
            {"id": "1", "title": "Senior AutoCAD Manager (8 yrs)", "source": "linkedin"},
            {"id": "2", "title": "AutoCAD Fresher Draughtsman", "source": "linkedin"},
        ]
        with (
            mock.patch.object(job_assistant, "extract_cdp_job_cards", return_value=fake_cards),
            mock.patch.object(job_assistant.webbrowser, "open_new_tab", return_value=True),
        ):
            res = job_assistant.search_jobs(
                "AutoCAD",
                location="Mohali",
                platforms=["linkedin"],
                save_report=False,
                session_path=sess_p,
            )
        self.assertTrue(res["ok"])
        loaded = job_assistant.load_job_session(sess_p)
        self.assertEqual(loaded["role"], "AutoCAD")
        self.assertEqual(len(loaded["listings"]), 2)

        flt = job_assistant.filter_shortlist(experience_level="fresher", session_path=sess_p)
        self.assertTrue(flt["ok"])
        self.assertEqual(flt["matched_count"], 1)
        self.assertIn("Fresher", flt["matched"][0]["title"])

    def test_06_all_fresher_jobs_clarification(self) -> None:
        ans = self.router.route("All fresher jobs")
        self.assertEqual(len(ans), 1)
        self.assertEqual(ans[0].kind, "ask_user")
        self.assertEqual(ans[0].args.get("slot"), "job_select")
        self.assertIn("filter", ans[0].target.lower())

    def test_07_selecting_one_job_from_shortlist(self) -> None:
        sess_p = self.root / "job_session.json"
        job_assistant.save_job_session(
            {"role": "AutoCAD", "location": "Mohali", "listings": [{"id": "10", "title": "Junior AutoCAD Engineer"}, {"id": "11", "title": "CAD Intern"}]},
            path=sess_p,
        )
        sel = job_assistant.select_shortlisted_job(2, session_path=sess_p)
        self.assertTrue(sel["ok"])
        self.assertEqual(sel["job"]["title"], "CAD Intern")
        self.assertEqual(job_assistant.load_job_session(sess_p)["selected_index"], 2)

    def test_08_context_preservation_between_clarification_turns(self) -> None:
        self.assertEqual(combine_clarification_reply("which job", "job_select", "2"), "open job 2")
        self.assertEqual(combine_clarification_reply("which job", "job_select", "first"), "open job 1")
        self.assertEqual(combine_clarification_reply("which job", "job_select", "All fresher job."), "all fresher jobs")
        self.assertEqual(combine_clarification_reply("which job", "job_select", "cancel"), "cancel application")

        it_show = self.router.route("show shortlist")
        self.assertEqual((it_show[0].kind, it_show[0].target), ("job_workflow", "show_shortlist"))
        it_loc = self.router.route("change location to Chandigarh")
        self.assertEqual((it_loc[0].kind, it_loc[0].target, it_loc[0].args["location"]), ("job_workflow", "change_location", "Chandigarh"))
        it_role = self.router.route("change role to CAD Engineer")
        self.assertEqual((it_role[0].kind, it_role[0].target, it_role[0].args["role"]), ("job_workflow", "change_role", "cad engineer"))
        it_can = self.router.route("cancel application")
        self.assertEqual((it_can[0].kind, it_can[0].target), ("job_workflow", "cancel"))

    def test_09_no_blanket_auto_application(self) -> None:
        for phrase in ("Why manually? You can do it.", "apply to all", "auto apply for me", "khud apply karo"):
            with self.subTest(phrase=phrase):
                out = self.router.route(phrase)
                self.assertEqual(out[0].kind, "answer")
                low_t = out[0].target.lower()
                self.assertIn("prefill this job", low_t)
                self.assertTrue("auto-submit" in low_t or "auto-apply" in low_t)

    def test_10_final_submission_confirmation_and_no_fabrication(self) -> None:
        draft = job_assistant.prepare_application_draft("AutoCAD Fresher", profile={"full_name": "Himanshu", "skills": "AutoCAD, 2D Drafting"})
        self.assertTrue(draft["ok"])
        self.assertFalse(draft["submitted"])
        self.assertTrue(draft["requires_user_confirmation"])
        self.assertIn("[USER INPUT NEEDED: years of experience]", draft["cover_letter_draft"])

        suit = job_assistant.assess_job_suitability("Need AutoCAD and Revit", profile={"skills": "AutoCAD, SketchUp"})
        self.assertEqual(suit["matched_skills"], ["AutoCAD"])
        self.assertNotIn("Revit", suit["matched_skills"])

    def test_11_groq_http_404_not_classified_as_quota(self) -> None:
        self.assertEqual(AeroBrain.classify_provider_error("HTTP 404: model not found"), "model_not_found")
        self.assertNotEqual(AeroBrain.classify_provider_error("HTTP 404: model not found"), "quota_exhausted")
        self.assertIn("HTTP 404", AeroBrain._short_failure_tag("HTTP 404: model not found"))

    def test_12_gemini_http_429_cooldown_enforced(self) -> None:
        self.brain._note_provider_failure("gemini", "HTTP 429: quota exceeded. Please try again in 90s")
        cds = self.brain.active_cooldowns()
        self.assertIn("gemini", cds)
        self.assertGreaterEqual(cds["gemini"], 60)

        with mock.patch.object(self.brain, "_call_gemini") as m_gem, mock.patch.object(self.brain, "_call_groq", return_value=BrainReply(True, "ok", "groq", "m")):
            self.brain.ask("hello", task_type="simple")
        m_gem.assert_not_called()

    def test_13_openrouter_empty_response_is_invalid_output(self) -> None:
        with mock.patch(
            "local_agent.brain._http_post_json",
            return_value=(200, {"choices": [{"finish_reason": "length", "message": {"content": "", "reasoning": "internal"}}]}, ""),
        ):
            rep = self.brain._call_openrouter("hi", cfg=self.brain.load_config())
        self.assertFalse(rep.ok)
        self.assertEqual(AeroBrain.classify_provider_error(rep.error), "empty_output")

    def test_14_ollama_unreachable_vs_invalid_json_distinct(self) -> None:
        with (
            mock.patch.object(self.brain, "_call_groq", return_value=BrainReply(False, "", "groq", "m", "HTTP 404: model not found")),
            mock.patch.object(self.brain, "_call_gemini", return_value=BrainReply(False, "", "gemini", "m", "HTTP 429: quota exceeded")),
            mock.patch.object(self.brain, "_call_openrouter", return_value=BrainReply(False, "", "openrouter", "m", "No text returned by openrouter")),
            mock.patch.object(brain_mod.resources, "can_run_local_llm", return_value=(True, "ok")),
        ):
            obj1, _ = self.brain.ask_json("hi", ollama_fn=lambda: (_ for _ in ()).throw(ConnectionRefusedError("down")))
            self.assertIsNone(obj1)
            self.assertIn("unreachable", self.brain.last_error_summary)
            self.assertNotIn("non-JSON", self.brain.last_error_summary)

            obj2, _ = self.brain.ask_json("hi", ollama_fn=lambda: "not-a-dict")
            self.assertIsNone(obj2)
            self.assertIn("invalid JSON output", self.brain.last_error_summary)

    def test_15_honest_error_reporting_and_secret_redaction_when_all_fail(self) -> None:
        secret = self.brain.get_key("groq")
        with (
            mock.patch.object(self.brain, "_call_groq", return_value=BrainReply(False, "", "groq", "m", f"HTTP 404: {secret}")),
            mock.patch.object(self.brain, "_call_gemini", return_value=BrainReply(False, "", "gemini", "m", "HTTP 429: quota exhausted")),
            mock.patch.object(self.brain, "_call_openrouter", return_value=BrainReply(False, "", "openrouter", "m", "No text returned by openrouter")),
            mock.patch.object(brain_mod.resources, "can_run_local_llm", return_value=(False, "Low RAM: 500 MB free")),
        ):
            rep = self.brain.ask("hello")
        self.assertFalse(rep.ok)
        msg = self.brain.format_unavailable_reason("en")
        self.assertIn("model not found (HTTP 404)", msg)
        self.assertIn("quota exhausted (HTTP 429)", msg)
        self.assertNotIn(secret, msg)
        health = json.dumps(self.brain.provider_health_summary())
        self.assertNotIn(secret, health)


if __name__ == "__main__":
    unittest.main()
