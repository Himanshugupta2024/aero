"""Offline tests for Hindi/Hinglish STT accuracy improvements (#2 & #3)."""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_agent import runner_stt, user_config
from local_agent.brain import AeroBrain, BrainReply, STT_VOCAB_PROMPT


class _DummyFallback:
    async def transcribe(self, _pcm: bytes, _rate: int) -> str:
        return "local fallback"


class TestSttAccuracyFixes(unittest.TestCase):
    def test_vocab_prompts_include_screenshot_and_hinglish_cues(self) -> None:
        uv = user_config.stt_vocab_prompt()
        for term in ("screenshot", "screen shot", "स्क्रीनशॉट", "save locally", "send mat karo", "Antigravity"):
            self.assertIn(term, uv)
        for term in ("screenshot", "स्क्रीनशॉट", "send mat karo", "local save"):
            self.assertIn(term, STT_VOCAB_PROMPT)

    def test_whisper_large_v3_symmetric_429_fallback_to_turbo(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            cfg = p / "brain.json"
            cfg.write_text(json.dumps({"mode": "auto", "groq_stt_model": "whisper-large-v3"}), encoding="utf-8")
            br = AeroBrain(
                env_path=p / ".env",
                config_path=cfg,
                environ={"GROQ_API_KEY": "gsk_" + "DummyTestKey123456789012"},
                mode="auto",
            )
            seen: list[str] = []

            def fake_mp(_url, _headers, fields, _file, **_kw):
                seen.append(fields["model"])
                if fields["model"] == "whisper-large-v3":
                    return 429, None, "HTTP 429: Rate limit"
                return 200, {"text": "screenshot lo"}, ""

            with mock.patch("local_agent.brain._http_post_multipart", side_effect=fake_mp):
                rep = br.transcribe_audio_groq(b"\x01\x00" * 1600, 16000)

        self.assertTrue(rep.ok)
        self.assertEqual(rep.text, "screenshot lo")
        self.assertEqual(seen, ["whisper-large-v3", "whisper-large-v3-turbo"])

    def test_foreign_script_and_accented_latin_trigger_hi_retry_and_gemini_rescue(self) -> None:
        pcm_1s = b"\x02\x00" * 16000
        self.assertTrue(runner_stt.HybridSTT._needs_hi_retry("A to je to mnou benátil Kuperman.", pcm_1s, 16000))
        self.assertTrue(runner_stt.HybridSTT._needs_hi_retry("И apoi di kognina.", pcm_1s, 16000))
        self.assertFalse(runner_stt.HybridSTT._needs_hi_retry("open chrome", pcm_1s, 16000))
        self.assertFalse(runner_stt.HybridSTT._needs_hi_retry("स्क्रीनशॉट लेना है", pcm_1s, 16000))

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            br = AeroBrain(
                env_path=p / ".env",
                config_path=p / "b.json",
                environ={
                    "GROQ_API_KEY": "gsk_" + "DummyTestKey123456789012",
                    "GEMINI_API_KEY": "AIza" + "DummyGeminiKey1234567890123",
                },
                mode="auto",
            )
            stt = runner_stt.HybridSTT(br, _DummyFallback())
            calls: list[str] = []

            def fake_groq(_pcm, _rate, language=""):
                calls.append(language or "auto")
                if not language:
                    return BrainReply(True, "A to je to mnou benátil Kuperman.", "groq", "whisper-large-v3")
                return BrainReply(True, "बस स्क्रीनशॉट लेना है", "groq", "whisper-large-v3")

            with (
                mock.patch.object(br, "transcribe_audio_groq", side_effect=fake_groq, autospec=True),
                mock.patch.object(runner_stt, "_cloud_stt_allowed", return_value=True),
                mock.patch.object(runner_stt, "_stt_provider_consented", return_value=True),
            ):
                txt = asyncio.run(stt.transcribe(pcm_1s, 16000))
            self.assertEqual(calls, ["auto", "hi"])
            self.assertTrue(stt.last_retry_used)
            self.assertEqual(txt, "बस स्क्रीनशॉट लेना है")

            # If Groq retry stays garbled, consented Gemini audio STT rescues it once.
            stt2 = runner_stt.HybridSTT(br, _DummyFallback())
            with (
                mock.patch.object(
                    br,
                    "transcribe_audio_groq",
                    return_value=BrainReply(True, "A to je to mnou benátil Kuperman.", "groq", "whisper-large-v3"),
                    autospec=True,
                ),
                mock.patch.object(
                    br,
                    "transcribe_audio",
                    return_value=BrainReply(True, "screenshot le lo", "gemini", "gemini-2.5-flash-lite"),
                ),
                mock.patch.object(runner_stt, "_cloud_stt_allowed", return_value=True),
                mock.patch.object(runner_stt, "_stt_provider_consented", return_value=True),
            ):
                rescued = asyncio.run(stt2.transcribe(pcm_1s, 16000))
            self.assertEqual(rescued, "screenshot le lo")
            self.assertEqual(stt2.last_provider, "gemini")


if __name__ == "__main__":
    unittest.main()
