"""Regression tests for live voice log bugs: Hindi truncation, chart screenshot, noise collapse, and continuation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_agent import brain as brain_mod, screen_context
from local_agent.executor import WindowsExecutor
from local_agent.memory import MemoryStore
from local_agent.models import Intent
from local_agent.router import is_continuation_request, is_noise_hallucination


class _CapturingBrain:
    def __init__(self, reply: brain_mod.BrainReply) -> None:
        self.reply = reply
        self.calls: list[dict] = []

    def ask_text(self, prompt: str, **kwargs):
        self.calls.append({"prompt": prompt, **kwargs})
        return self.reply


class TestVoiceChartAndNoiseFixes(unittest.TestCase):
    def test_noise_hallucinations_and_repeated_tokens(self) -> None:
        for noisy in (
            "Yeah. Yeah.",
            "Gracias.",
            "Ben.",
            "Merci.",
            "Thank you. Thank you.",
            "yeah",
            "Okay. Okay.",
        ):
            self.assertTrue(is_noise_hallucination(noisy), f"expected noise: {noisy!r}")
        for real in (
            "open chrome",
            "see my screen",
            "बताओ आगे जवाब दो, क्या है?",
            "yes send it",
        ):
            self.assertFalse(is_noise_hallucination(real), f"unexpected noise: {real!r}")

    def test_continuation_request_matches_without_hijacking_media(self) -> None:
        for q in (
            "बताओ आगे जवाब दो, क्या है?",
            "आगे बताओ",
            "पूरा जवाब दो",
            "aage batao",
            "continue",
            "keep going",
        ):
            self.assertTrue(is_continuation_request(q), f"expected continuation: {q!r}")
        for q in (
            "video continue karo",
            "continue my project",
            "resume VLC",
            "open chrome",
        ):
            self.assertFalse(is_continuation_request(q), f"should not hijack: {q!r}")

    def test_gemini_and_openai_finish_reason_sets_truncated(self) -> None:
        b = brain_mod.AeroBrain(env_path=Path(tempfile.gettempdir()) / "nope.env", environ={"GEMINI_API_KEY": "AIzaFakeTestKey1234567890", "GROQ_API_KEY": "gsk_FakeTestKey1234567890"})  # secret-scan: allow
        gem_payload = {
            "candidates": [
                {
                    "finishReason": "MAX_TOKENS",
                    "content": {"parts": [{"text": "1. Trend\n2. Support"}]},
                }
            ]
        }
        with mock.patch.object(brain_mod, "_http_post_json", return_value=(200, gem_payload, "")):
            r = b._call_gemini("hi", cfg=dict(brain_mod.DEFAULT_CONFIG))
        self.assertTrue(r.ok)
        self.assertTrue(r.truncated)
        self.assertEqual(r.finish_reason, "MAX_TOKENS")

        oa_payload = {
            "choices": [
                {
                    "finish_reason": "length",
                    "message": {"content": "partial reply"},
                }
            ]
        }
        with mock.patch.object(brain_mod, "_http_post_json", return_value=(200, oa_payload, "")):
            r2 = b._call_openai_chat(
                provider="groq",
                url="https://example.invalid/chat",
                key="gsk_FakeTestKey1234567890",  # secret-scan: allow
                model="test-model",
                prompt="hi",
            )
        self.assertTrue(r2.ok)
        self.assertTrue(r2.truncated)
        self.assertEqual(r2.finish_reason, "length")

    def test_hindi_max_tokens_and_truncation_cue_and_blind_chart_note(self) -> None:
        self.assertTrue(screen_context.needs_visual_capture("Analyze the BTCUSDT chart and 15m timeframe"))
        self.assertTrue(screen_context.needs_visual_capture("एक बार ग्राफ देख लो"))
        self.assertFalse(screen_context.needs_visual_capture("Read the latest WhatsApp message"))

        cb = _CapturingBrain(
            brain_mod.BrainReply(ok=True, text="1. ट्रेंड\n2. सपोर्ट", provider="gemini", model="flash", truncated=True, finish_reason="MAX_TOKENS")
        )
        res = screen_context.explain_visible_message(
            "Analyze the BTCUSDT chart",
            brain=cb,
            ocr_text="BTCUSDT 44830.76 -3.47% RSI(14) 15m TradingView",
            active_window="TradingView - Google Chrome",
            reply_lang="hi",
            op="screen_qa",
        )
        self.assertTrue(res["ok"])
        self.assertTrue(res["truncated"])
        self.assertEqual(cb.calls[0]["max_tokens"], 768)
        self.assertIn("No screenshot image was attached", cb.calls[0]["prompt"])
        self.assertIn("आगे बताओ", res["message"])

    def test_executor_captures_png_for_chart_and_continues_truncated_reply(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mem = MemoryStore(Path(td) / "mem.sqlite")
            cb = _CapturingBrain(
                brain_mod.BrainReply(ok=True, text="1. ट्रेंड\n2. सपोर्ट", provider="gemini", model="flash", truncated=True, finish_reason="MAX_TOKENS")
            )
            ex = WindowsExecutor(brain=cb, memory=mem)
            fake_png = b"\x89PNG\r\n\x1a\nFAKE"
            with (
                mock.patch("local_agent.executor.read_screen_text", return_value=("TradingView - Google Chrome", "BTCUSDT 44830.76 -3.47% RSI 14 Strategy Buys 1,500 BTC 15-minute chart")),
                mock.patch("local_agent.executor.capture_screen_png", return_value=fake_png) as mk_cap,
            ):
                r1 = ex._screen_qa(
                    Intent("screen_qa", target="question", args={"prompt": "Analyze the BTCUSDT chart and indicators"}),
                    reply_lang="hi",
                )
            self.assertTrue(r1.ok)
            mk_cap.assert_called_once()
            self.assertEqual(cb.calls[0]["image_png"], fake_png)
            self.assertTrue(ex.has_truncated_reply())

            cb.reply = brain_mod.BrainReply(ok=True, text="3. RSI और संभावित रेंज।", provider="gemini", model="flash", truncated=False)
            r2 = ex.continue_truncated_reply(reply_lang="hi")
            self.assertTrue(r2.ok)
            self.assertEqual(r2.action_taken, "screen_qa_continue")
            self.assertIn("3. RSI", r2.message)
            self.assertFalse(ex.has_truncated_reply())
            self.assertIn("1. ट्रेंड", cb.calls[1]["prompt"])


if __name__ == "__main__":
    unittest.main()
