"""10-stage mocked voice reliability stabilization benchmark & regression tests.

Covers all 10 pipeline stages independently with temp MemoryStore and temp JSONL log.
Real-world microphone STT accuracy is NOT claimed here; use `aero voice diagnose`
for live hardware capture measurements.
"""

from __future__ import annotations

import array
import asyncio
import contextlib
import io
import json
import math
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from aero_core.audio.vad import EnergyVAD
from aero_core.safety.killswitch import KillSwitch

from local_agent import hinglish, mic_config, router as rmod, runner
from local_agent.brain import AeroBrain, BrainReply
from local_agent.memory import MemoryStore
from local_agent.models import ExecutionResult, Intent


def _tone_pcm(freq_hz: float = 300.0, amp: int = 8000, duration_s: float = 0.6, rate: int = 16000) -> bytes:
    n = int(rate * duration_s)
    buf = array.array("h", [int(amp * math.sin(2.0 * math.pi * freq_hz * i / rate)) for i in range(n)])
    return buf.tobytes()


def _silence_pcm(duration_s: float = 0.7, rate: int = 16000) -> bytes:
    return b"\x00\x00" * int(rate * duration_s)


class _DummyOverlay:
    enabled = False

    def start(self):
        return self

    def stop(self):
        pass

    def show_status(self, *_a, **_kw):
        pass


class _DummySpeaker:
    enabled = False

    def start(self):
        pass

    def stop(self):
        pass

    def cancel(self):
        pass

    def say_sync(self, *_a, **_kw):
        return False


class _DummyExecutor:
    def __init__(self):
        self.killswitch = KillSwitch()
        self.overlay = None
        self.scheduler = None
        self.calls: list[list[Intent]] = []
        self.notify_fn = None

    def run_all(self, intents, **_kw):
        self.calls.append(list(intents))
        out = []
        for it in intents:
            if it.kind == "control" and it.target in {"sleep_voice", "exit_voice"}:
                out.append(ExecutionResult(True, f"{it.target}", action_taken=it.target))
            elif it.kind == "job_search":
                out.append(ExecutionResult(True, f"Searched {it.target}", action_taken="job_search"))
            elif it.kind == "screen_qa":
                out.append(ExecutionResult(True, "Screen read ok", action_taken="screen_qa"))
            else:
                out.append(ExecutionResult(True, f"Ran {it.kind}:{it.target}", action_taken=it.kind))
        return out


class _ScriptedSTT:
    def __init__(self, lines: list[str], provider: str = "mock", on_done=None):
        self.lines = list(lines)
        self.last_provider = provider
        self.calls = 0
        self.local_only_flags: list[bool] = []
        self._on_done = on_done

    async def transcribe(self, _pcm: bytes, _rate: int, *, local_only: bool = False) -> str:
        self.calls += 1
        self.local_only_flags.append(local_only)
        out = self.lines.pop(0) if self.lines else ""
        if self._on_done is not None:
            self._on_done()
        return out


class _FakeFallbackWhisper:
    def __init__(self, text: str = "fallback text"):
        self.text = text
        self.calls = 0

    async def transcribe(self, _pcm: bytes, _rate: int) -> str:
        self.calls += 1
        return self.text


class _FakeSTTBrain:
    def __init__(self, groq_replies: list[BrainReply], gemini_replies: list[BrainReply] | None = None):
        self._groq = list(groq_replies)
        self._gemini = list(gemini_replies or [])
        self.groq_languages: list[str] = []

    def load_config(self):
        return {"mode": "auto"}

    def get_key(self, prov: str) -> str:
        return "sk-test-placeholder" if prov in {"groq", "gemini"} else ""

    def _active_secrets(self):
        return []

    def transcribe_audio_groq(self, _pcm: bytes, _rate: int = 16000, *, language: str = "") -> BrainReply:
        self.groq_languages.append(language)
        return self._groq.pop(0) if self._groq else BrainReply(False, "", "groq", "whisper", "unavailable")

    def transcribe_audio(self, _pcm: bytes, _rate: int = 16000) -> BrainReply:
        return self._gemini.pop(0) if self._gemini else BrainReply(False, "", "gemini", "flash", "unavailable")


async def _paced_chunks(count: int, gate: asyncio.Event, rate: int = 16000):
    chunk_bytes = int(rate * 0.02) * 2
    for idx in range(count):
        if idx > 0:
            await asyncio.wait_for(gate.wait(), timeout=5.0)
            gate.clear()
            await asyncio.sleep(0.03)
        blob = _tone_pcm(duration_s=0.6, rate=rate) + _silence_pcm(duration_s=0.7, rate=rate)
        for i in range(0, len(blob), chunk_bytes):
            yield blob[i : i + chunk_bytes], rate


class TestVoiceStabilization10Stages(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.mem = MemoryStore(self.tmp_dir / "mem.sqlite")
        self.utt_log = self.tmp_dir / "utterances.jsonl"
        self.brain = AeroBrain(
            env_path=self.tmp_dir / ".env",
            config_path=self.tmp_dir / "brain.json",
            environ={},
        )
        self.router = rmod.IntentRouter(memory=self.mem, brain=self.brain)

    def tearDown(self):
        self._tmp.cleanup()

    def _read_log(self) -> list[dict]:
        if not self.utt_log.exists():
            return []
        return [json.loads(ln) for ln in self.utt_log.read_text(encoding="utf-8").splitlines() if ln.strip()]

    # Stage 1: Audio capture selection, loud fallback warning, diagnostics
    def test_stage01_audio_capture_and_diagnose(self):
        devices = [
            {"index": 1, "name": "Microphone Array (Intel Smart)", "host": "MME", "rate": 44100, "channels": 2},
            {"index": 2, "name": "Headset (realme Buds Air7)", "host": "MME", "rate": 44100, "channels": 1},
            {"index": 17, "name": "Headset (realme Buds Air7)", "host": "Windows WASAPI", "rate": 16000, "channels": 1},
        ]
        info = mic_config.inspect_input_selection("realme Buds Air7", devices=devices, rate=16000)
        self.assertFalse(info["fallback_to_default"])
        self.assertEqual(info["resolved_index"], 2)
        self.assertEqual(len(info["variants"]), 2)

        missing = mic_config.inspect_input_selection("nonexistent earbuds", devices=devices, rate=16000)
        self.assertTrue(missing["fallback_to_default"])

        clip_pcm = array.array("h", [32767, -32767] * 8000).tobytes()
        rep = runner.run_voice_diagnose(duration_s=1.0, brain=self.brain, pcm_override=clip_pcm, json_mode=True)
        self.assertEqual(rep["audio"]["clipping_samples"], 16000)
        self.assertFalse(rep["thresholds_modified"])
        self.assertFalse(rep["stt"]["raw_audio_saved"])

    # Stage 2: VAD segmentation (no truncation, no duplicate end events)
    def test_stage02_vad_segmentation(self):
        vad = EnergyVAD(rate=16000, min_db=-51.0, margin_db=10.0, start_ms=120, hangover_ms=500, noise_db=-60.0)
        blob = _tone_pcm(duration_s=0.6) + _silence_pcm(duration_s=0.7)
        chunk_bytes = 640
        starts = 0
        ends = 0
        for i in range(0, len(blob), chunk_bytes):
            for ev in vad.feed(blob[i : i + chunk_bytes], emit_speech=False):
                if ev.kind == "start":
                    starts += 1
                elif ev.kind == "end":
                    ends += 1
        self.assertEqual(starts, 1)
        self.assertEqual(ends, 1)

    # Stage 3: STT fallback logging + bounded single Hindi retry
    def test_stage03_stt_fallback_and_single_hi_retry(self):
        buf = io.StringIO()
        brain = _FakeSTTBrain(
            groq_replies=[BrainReply(False, "", "groq", "turbo", "HTTP 429 rate limit exceeded")],
            gemini_replies=[BrainReply(False, "", "gemini", "flash", "timeout waiting")],
        )
        fb = _FakeFallbackWhisper("Chrome kholo")
        stt = runner.HybridSTT(brain=brain, fallback=fb)  # type: ignore[arg-type]
        with contextlib.redirect_stdout(buf):
            txt = asyncio.run(stt.transcribe(_tone_pcm(duration_s=1.0), 16000))
        self.assertEqual(txt, "Chrome kholo")
        self.assertEqual(stt.last_provider, "local")
        self.assertEqual(stt.last_error_by_provider["groq"], "http_429")
        self.assertEqual(stt.last_error_by_provider["gemini"], "timeout")
        self.assertNotIn("sk-test-placeholder", buf.getvalue())

        # Uncertain non-Devanagari script triggers exactly 1 retry with language='hi'
        brain2 = _FakeSTTBrain(
            groq_replies=[
                BrainReply(True, "جیمنے", "groq", "turbo"),
                BrainReply(True, "Gemini kholo", "groq", "turbo"),
            ]
        )
        stt2 = runner.HybridSTT(brain=brain2, fallback=_FakeFallbackWhisper())  # type: ignore[arg-type]
        txt2 = asyncio.run(stt2.transcribe(_tone_pcm(duration_s=1.0), 16000))
        self.assertEqual(txt2, "Gemini kholo")
        self.assertTrue(stt2.last_retry_used)
        self.assertEqual(brain2.groq_languages, ["", "hi"])

    # Stage 4: Language & script detection
    def test_stage04_language_and_script_detection(self):
        self.assertEqual(rmod.detect_reply_language("Open Chrome browser."), "en")
        self.assertEqual(rmod.detect_reply_language("Chrome band karo."), "hinglish")
        self.assertEqual(rmod.detect_reply_language("स्क्रीन पर क्या चल रहा है?"), "hi")
        self.assertTrue(rmod.is_unclear_transcript("جیمنے"))
        self.assertTrue(rmod.is_unclear_transcript("Hvað er?"))

    # Stage 5: Hinglish normalization preserves original text separately
    def test_stage05_hinglish_normalization_and_raw_separation(self):
        raw_hi = "स्क्रीन पर क्या चल रहा है?"
        rom = hinglish.romanize(raw_hi)
        self.assertIn("screen", rom.lower())
        runner.log_utterance(
            "Chrome kholo",
            raw_text="Chrome, kholo!",
            turn_id="t1-abc123",
            stt_provider="groq",
            source="standby",
            intents=[Intent("open_app", target="Google Chrome", raw_text="Chrome kholo")],
            ok=True,
            status="ok",
            path=self.utt_log,
        )
        row = self._read_log()[0]
        self.assertEqual(row["turn_id"], "t1-abc123")
        self.assertEqual(row["raw_text"], "Chrome, kholo!")
        self.assertEqual(row["stt_provider"], "groq")

    # Stage 6 & 7: Intent classification & parameter extraction across all benchmark phrases
    def test_stage06_and_07_routing_and_params(self):
        cases = [
            ("Hey Aero.", "control", "wake_voice"),
            ("Find jobs for me on LinkedIn.", "ask_user", None),
            ("Can you find jobs for me on LinkedIn?", "ask_user", None),
            ("Can you find jobs for me in LinkedIn, my LinkedIn profile?", "ask_user", None),
            ("open LinkedIn and find jobs for me", "ask_user", None),
            ("Find data analyst jobs in Mohali.", "job_search", "data analyst"),
            ("Find a data analyst job in Mohali on LinkedIn.", "job_search", "data analyst"),
            ("Chrome kholo.", "open_app", "Google Chrome"),
            ("Chrome band karo.", "close_app", "Google Chrome"),
            ("LinkedIn open karo.", "open_url", "https://www.linkedin.com/jobs/"),
            ("Open LinkedIn in Chrome.", "open_url", "https://www.linkedin.com/"),
            ("Read the current screen.", "screen_qa", "read"),
            ("Screen par kya chal raha hai?", "screen_qa", "read"),
            ("Mujhe Hindi mein jawab do.", "answer", None),
            ("Rahul ko message bhejo.", "ask_user", None),
            ("Go to sleep.", "control", "sleep_voice"),
            ("Stop listening.", "control", "exit_voice"),
            ("Go to sleep, open Karo, band karo, message bhejo.", "control", "sleep_voice"),
        ]
        for phrase, exp_kind, exp_target in cases:
            intents = self.router.route(phrase)
            self.assertTrue(intents, f"Empty route for: {phrase!r}")
            self.assertEqual(intents[0].kind, exp_kind, f"Bad kind for {phrase!r}: {intents}")
            if exp_target is not None:
                self.assertEqual(intents[0].target, exp_target, f"Bad target for {phrase!r}: {intents}")

        # Verify Hinglish WhatsApp never treats literal 'message' as text body
        msg_ask = self.router.route("Rahul ko message bhejo.")[0]
        self.assertEqual(msg_ask.args.get("slot"), "message_body")

        # Verify compound Notepad + type and Chrome + AutoCAD jobs
        np_intents = self.router.route("Notepad kholo aur hello type karo.")
        self.assertEqual([i.kind for i in np_intents], ["open_app", "wait_ms", "type_text"])

        cad_intents = self.router.route("Open Chrome and search for AutoCAD jobs.")
        self.assertEqual([i.kind for i in cad_intents], ["open_app", "wait_ms", "job_search"])
        self.assertEqual(cad_intents[-1].target, "AutoCAD")

        # Verify browser binding preserved on 'Open LinkedIn in Chrome.'
        li_ch = self.router.route("Open LinkedIn in Chrome.")[0]
        self.assertEqual(li_ch.args.get("browser"), "Google Chrome")

        # Verify 'Reply in Hindi' sets reply language properly
        self.router.route("Mujhe Hindi mein jawab do.")
        self.assertEqual(self.router.last_reply_lang, "hi")

    # Stage 8: Clarification contamination (exact log example), multi-question guard, '1', expired clarify
    def test_stage08_clarification_isolation_and_contamination_fix(self):
        # Multi-question LLM prompt rejected as vague
        self.assertTrue(
            rmod.is_vague_clarify_question(
                "Aapko kis app ko open karna hai aur kis ko band karna hai? Saath hi kis person ko message bhejna hai?"
            )
        )
        # combine_clarification_reply never concatenates onto 'detail'
        orig = "Go to sleep, open Karo, band karo, message bhejo."
        garbled = "तो में में बेरा इस्क्रिं, देखो इस्क्रिंगे पे क्या चल्डार"
        self.assertEqual(rmod.combine_clarification_reply(orig, "detail", garbled), garbled)
        # message_body combines cleanly with structured header
        self.assertEqual(rmod.combine_clarification_reply("message Rahul", "message_body", "hello"), "message Rahul: hello")
        # ui_number handles bare '1'
        self.assertEqual(rmod.combine_clarification_reply("click", "ui_number", "1"), "click 1")
        # global unclear check stays strict outside clarify
        self.assertTrue(rmod.is_unclear_transcript("1"))

        # End-to-end mock voice run: exact contamination phrase MUST NOT merge into next utterance
        ex = _DummyExecutor()
        loop_gate: list[asyncio.Event] = []

        async def _run_s8():
            gate = asyncio.Event()
            loop_gate.append(gate)
            stt = _ScriptedSTT(
                [
                    "Hey Aero.",
                    "Find jobs for me on LinkedIn.",
                    "data analyst in Mohali",
                    "Go to sleep.",
                ],
                on_done=gate.set,
            )
            with patch.object(runner, "get_foreground_title", return_value="Desktop"), contextlib.redirect_stdout(io.StringIO()):
                await runner._run_voice(
                    use_overlay=False,
                    standby=True,
                    audio_source=_paced_chunks(4, gate),
                    stt=stt,
                    router=self.router,
                    executor=ex,
                    use_llm=False,
                    use_tts=False,
                    speaker=_DummySpeaker(),
                    overlay=_DummyOverlay(),
                    utterance_log=self.utt_log,
                )
            return stt

        stt = asyncio.run(_run_s8())
        # Pre-wake turn stayed local_only=True
        self.assertTrue(stt.local_only_flags[0])
        self.assertFalse(stt.local_only_flags[1])
        # Job search dispatched to executor once with normalized role (no contamination, no send/submit)
        js_calls = [it for call in ex.calls for it in call if it.kind == "job_search"]
        self.assertEqual(len(js_calls), 1)
        self.assertEqual(js_calls[0].target, "data analyst")
        self.assertEqual(js_calls[0].args.get("location"), "Mohali")

        # Verify unique turn_id logged on every record
        rows = self._read_log()
        turn_ids = [r.get("turn_id") for r in rows if r.get("turn_id")]
        self.assertEqual(len(turn_ids), len(set(turn_ids)))

    # Stage 9: Expired clarification never merges with new command; standby logs rate-limited
    def test_stage09_and_10_dispatch_rate_limit_and_termination(self):
        # Standby noise rate-limit: 3 ignored ambient utterances -> only 1 [Standby] Ignored line
        buf = io.StringIO()
        ex = _DummyExecutor()

        async def _run_s9():
            gate = asyncio.Event()
            stt = _ScriptedSTT(
                [
                    "random background talk one",
                    "random background talk two",
                    "random background talk three",
                    "Hey Aero.",
                    "Stop listening.",
                    "Hey Aero.",
                    "exit aero",
                ],
                on_done=gate.set,
            )
            with patch.object(runner, "get_foreground_title", return_value="Desktop"), contextlib.redirect_stdout(buf):
                await runner._run_voice(
                    use_overlay=False,
                    standby=True,
                    audio_source=_paced_chunks(7, gate),
                    stt=stt,
                    router=self.router,
                    executor=ex,
                    use_llm=False,
                    use_tts=False,
                    speaker=_DummySpeaker(),
                    overlay=_DummyOverlay(),
                    utterance_log=self.utt_log,
                )
            return stt

        stt = asyncio.run(_run_s9())
        ignored_prints = [ln for ln in buf.getvalue().splitlines() if ln.startswith("[Standby] Ignored")]
        self.assertEqual(len(ignored_prints), 1)
        self.assertTrue(all(stt.local_only_flags[:4]))

        # Verify both sleep ('Stop listening.' in standby) and exit ('exit aero') logged cleanly
        rows = self._read_log()
        self.assertTrue(any(r.get("status") == "sleep" for r in rows))
        self.assertTrue(any(r.get("status") == "exit" for r in rows))

        self.assertTrue(rmod.is_standalone_command("Chrome kholo."))
        self.assertTrue(rmod.is_standalone_command("Chrome band karo."))

        # Verify expired clarification never contaminates a subsequent fresh command
        ex2 = _DummyExecutor()

        async def _run_expired():
            gate2 = asyncio.Event()
            stt2 = _ScriptedSTT(
                ["Find jobs for me on LinkedIn.", "Chrome kholo.", "exit aero"],
                on_done=gate2.set,
            )
            orig_mono = time.monotonic
            clock_offset = [0.0]

            def _fake_mono():
                return orig_mono() + clock_offset[0]

            def _wrap_done():
                # Advance clock right as Turn 2 is transcribed (after Turn 1 already armed expires=+30s).
                if stt2.calls == 2:
                    clock_offset[0] = 35.0
                gate2.set()

            stt2._on_done = _wrap_done
            with (
                patch.object(runner.time, "monotonic", side_effect=_fake_mono),
                patch.object(runner, "get_foreground_title", return_value="Desktop"),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                await runner._run_voice(
                    use_overlay=False,
                    standby=False,
                    audio_source=_paced_chunks(3, gate2),
                    stt=stt2,
                    router=self.router,
                    executor=ex2,
                    use_llm=False,
                    use_tts=False,
                    speaker=_DummySpeaker(),
                    overlay=_DummyOverlay(),
                    utterance_log=self.utt_log,
                )

        asyncio.run(_run_expired())
        dispatched = [(it.kind, it.target) for call in ex2.calls for it in call]
        self.assertIn(("open_app", "Google Chrome"), dispatched)
        self.assertNotIn("job_search", [k for k, _ in dispatched])


if __name__ == "__main__":
    unittest.main()
