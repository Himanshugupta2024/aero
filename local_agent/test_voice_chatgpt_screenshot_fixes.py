"""Offline regression tests for the 2026-12-22 voice session fixes (t5, t6, t7, t8, t9)."""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_agent.app_index import AppIndex
from local_agent.brain import AeroBrain
from local_agent.executor import WindowsExecutor
from local_agent.memory import MemoryStore
from local_agent.models import Intent
from local_agent.router import IntentRouter, combine_clarification_reply, validate_llm_plan
from local_agent.router_lexicon import normalize_spoken
from local_agent.router_matchers import _match_clipped_fragment, _match_screenshot_to_ai


class TestVoiceChatGptScreenshotFixes(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.brain = AeroBrain(env_path=root / ".env", config_path=root / "b.json", environ={}, mode="ollama")
        self.memory = MemoryStore(path=root / "m.sqlite")
        self.app_index = AppIndex()
        self.router = IntentRouter(self.app_index, brain=self.brain, memory=self.memory)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_t5_devanagari_chatgpt_and_profile_normalization_and_route(self) -> None:
        raw = "तुम Chrome पर हिमानसू profile में चाट जेक्रीटी open karo."
        norm_raw = normalize_spoken(raw, romanize_unknown=True)
        self.assertIn("chatgpt", norm_raw.lower())
        self.assertIn("himaansu", norm_raw.lower())

        # Verify raw LLM-facing default keeps conservative non-romanized behavior.
        norm_default = normalize_spoken(raw)
        self.assertIn("chatgpt", norm_default.lower())

        with (
            mock.patch.object(self.app_index, "resolve_browser_exe", return_value=r"C:\Chrome\chrome.exe"),
            mock.patch.object(self.app_index, "resolve_browser_profile", return_value=("Profile 1", "Himanshu")),
            mock.patch.object(self.brain, "ask_json", side_effect=AssertionError("LLM must not be called for t5")),
        ):
            out = self.router.route_with_llm(raw)
        self.assertEqual([i.kind for i in out], ["open_url"])
        self.assertEqual(out[0].target, "https://chatgpt.com/")
        self.assertEqual(out[0].args.get("profile_dir"), "Profile 1")
        self.assertEqual(out[0].args.get("profile_name"), "Himanshu")

    def test_t7_clipped_fragment_asks_locally_without_llm(self) -> None:
        it_br = _match_clipped_fragment("in karo,", active_title="ChatGPT - Google Search - Google Chrome", reply_lang="hinglish")
        self.assertIsNotNone(it_br)
        self.assertEqual(it_br.kind, "ask_user")
        self.assertIn("login", it_br.target.lower())

        with (
            mock.patch("local_agent.screen_find.get_foreground_title", return_value="Google Chrome"),
            mock.patch.object(self.brain, "ask_json", side_effect=AssertionError("LLM must not be called for clipped fragment")),
        ):
            out = self.router.route_with_llm("in karo,")
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].kind, "ask_user")

    def test_t8_screenshot_and_send_clarifies_with_ai_options_and_combines(self) -> None:
        out = self.router.route("Now take screenshot and send")
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].kind, "ask_user")
        self.assertEqual(out[0].args.get("slot"), "screenshot_dest")
        self.assertIn("ChatGPT", out[0].target)
        self.assertIn("Gemini", out[0].target)
        self.assertIn("WhatsApp", out[0].target)

        merged = combine_clarification_reply("Now take screenshot and send", "screenshot_dest", "ChatGPT")
        self.assertEqual(merged, "take screenshot and send to chatgpt")
        routed = self.router.route(merged)
        self.assertEqual([i.kind for i in routed], ["screenshot_to_ai"])
        self.assertEqual(routed[0].target, "chatgpt")
        self.assertTrue(routed[0].confirm)

    def test_t9_hinglish_devanagari_screenshot_to_chatgpt_routes_deterministically(self) -> None:
        raw = "तुम जो अभी chat GPT open कियो, उसको screenshot send karo, अभी screenshot लेकर,"
        with mock.patch.object(self.brain, "ask_json", side_effect=AssertionError("LLM must not be called for t9")):
            out = self.router.route_with_llm(raw)
        self.assertEqual([i.kind for i in out], ["screenshot_to_ai"])
        self.assertEqual(out[0].target, "chatgpt")
        self.assertTrue(out[0].confirm)

        # Pronoun resolution works only when fresh AI context exists.
        self.assertIsNone(_match_screenshot_to_ai("usko screenshot send karo", last_ai_site=""))
        self.router.remember_context([Intent("open_url", target="https://chatgpt.com/", raw_text="open chatgpt")], ok=True)
        pron = self.router.route("usko screenshot send karo")
        self.assertEqual([i.kind for i in pron], ["screenshot_to_ai"])
        self.assertEqual(pron[0].target, "chatgpt")
        self.assertTrue(pron[0].confirm)

        # WhatsApp screenshot sends stay excluded from AI web handoff.
        self.assertIsNone(_match_screenshot_to_ai("take screenshot and send on whatsapp", last_ai_site="chatgpt"))

    def test_llm_schema_accepts_known_ai_site_and_rejects_arbitrary_urls(self) -> None:
        ok, steps = validate_llm_plan({"steps": [{"action": "screenshot_to_ai", "params": {"site": "chatgpt"}}]})
        self.assertTrue(ok)
        self.assertEqual(steps[0]["tool"], "screenshot_to_ai")

        ok_bad, _ = validate_llm_plan({"steps": [{"action": "screenshot_to_ai", "params": {"site": "evil.com"}}]})
        self.assertFalse(ok_bad)

        resolved = self.router._resolve_llm_pick({"steps": steps}, raw_text="send screenshot to chatgpt")
        self.assertEqual([i.kind for i in resolved], ["screenshot_to_ai"])
        self.assertTrue(resolved[0].confirm)

    def test_executor_screenshot_to_ai_enforces_confirm_sensitivity_and_no_autosend(self) -> None:
        ex = WindowsExecutor()
        intent = Intent("screenshot_to_ai", target="chatgpt", args={"url": "https://chatgpt.com/", "label": "ChatGPT"}, confirm=True)

        # 1. Wave 1B gate refuses unconfirmed execution via run_one().
        unconf = ex.run_one(intent, confirmed=False)
        self.assertFalse(unconf.ok)
        self.assertEqual(unconf.action_taken, "confirm_required")

        # 2. Sensitive window (capture_screen_frame -> None) refuses cleanly without touching clipboard.
        with (
            mock.patch("local_agent.screen_find.capture_screen_frame", return_value=None),
            mock.patch("local_agent.screen_find.write_clipboard_image_png") as mk_clip,
        ):
            blk = ex.run_one(intent, confirmed=True, reply_lang="en")
        self.assertFalse(blk.ok)
        self.assertEqual(blk.action_taken, "screenshot_to_ai_blocked")
        mk_clip.assert_not_called()

        # 3. Safe capture copies image in-memory, focuses matching tab, and never auto-sends.
        fake_img = object()
        with (
            mock.patch("local_agent.screen_find.capture_screen_frame", return_value=(fake_img, {})),
            mock.patch("local_agent.screen_find.write_clipboard_image_png", return_value=True) as mk_clip,
            mock.patch("local_agent.window_reuse.find_matching_browser_tab", return_value={"hwnd": 101, "title": "ChatGPT"}),
            mock.patch("local_agent.window_reuse.focus_and_restore", return_value=True) as mk_focus,
            mock.patch.object(ex, "_press_combo") as mk_combo,
        ):
            ok_res = ex.run_one(intent, confirmed=True, reply_lang="hinglish")
        self.assertTrue(ok_res.ok)
        self.assertEqual(ok_res.action_taken, "screenshot_to_ai_handoff")
        self.assertIn("Ctrl+V", ok_res.message)
        mk_clip.assert_called_once_with(fake_img)
        mk_focus.assert_called_once_with(101)
        mk_combo.assert_not_called()

    def test_runner_clarify_no_self_echo_and_logs_tts_after_speaking(self) -> None:
        from local_agent import runner

        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "utterances.jsonl"

            async def _seq():
                if False:
                    yield b"", 16000

            stt_mock = mock.Mock()
            stt_mock.last_provider = "groq"
            stt_mock.last_fallback_reason = ""
            buf = io.StringIO()
            order: list[str] = []

            async def _fake_say_streaming(msg, **kw):
                order.append("tts")
                cb = kw.get("on_first_audio")
                if cb:
                    cb()
                return True

            sp_mock = mock.Mock()
            sp_mock.enabled = True
            sp_mock.is_speaking = False
            sp_mock.last_error = ""
            sp_mock.start = mock.Mock()
            sp_mock.stop = mock.Mock()
            sp_mock.cancel = mock.Mock()
            sp_mock.say_streaming = _fake_say_streaming

            # Verify clarify_prompted executes _say_reply before logging so tts_first_audio_ms is populated.
            src = runner.__file__
            txt = Path(src).read_text(encoding="utf-8")
            idx_say = txt.index("await _say_reply(question, lang=reply_lang)")
            idx_log = txt.index('_log_v("clarify_prompted", intents=[ask_it]')
            self.assertLess(idx_say, idx_log, "clarify_prompted must log AFTER TTS reply so tts_first_audio_ms is recorded")
            self.assertIn('and combined != text:', txt)
            self.assertIn("[Clarify] Standalone reply:", txt)


if __name__ == "__main__":
    unittest.main()
