"""Offline unit tests for Aero 2.0 P2 Real-Time Voice Engine."""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from aero_core.safety.killswitch import KillSwitch

from local_agent import cli, runner, speaker, voice_metrics
from local_agent.app_index import AppIndex
from local_agent.brain import AeroBrain, BrainReply
from local_agent.executor import WindowsExecutor
from local_agent.memory import MemoryStore
from local_agent.models import ExecutionResult, Intent
from local_agent.router import IntentRouter


class TestSentenceStreamingTTS(unittest.TestCase):
    def test_split_speech_sentences_handles_abbrevs_hindi_and_wrap(self) -> None:
        txt = "Dr. Sharma said version 3.5 is ready. It is fast! क्या आज बारिश होगी। Yes."
        chunks = speaker.split_speech_sentences(txt, max_chunk_chars=80)
        self.assertGreaterEqual(len(chunks), 2)
        self.assertTrue(chunks[0].startswith("Dr. Sharma"))
        self.assertIn("3.5", chunks[0])

        long_line = " ".join(["word"] * 60)
        wrapped = speaker.split_speech_sentences(long_line, max_chunk_chars=60)
        self.assertGreater(len(wrapped), 2)
        self.assertTrue(all(len(c) <= 60 for c in wrapped))

    def test_streaming_prefetches_next_sentence_and_cleans_on_cancel(self) -> None:
        sp = speaker.Speaker(enabled=True, use_neural=True)
        sp._use_neural = True
        sp._neural_cooldown_until = 0.0
        synth_events: list[tuple[str, float]] = []
        play_events: list[tuple[str, float]] = []
        first_audio_hits = 0

        with tempfile.TemporaryDirectory() as td:
            def _fake_synth(text: str, *, timeout_s: float, lang: str = "auto") -> str | None:
                synth_events.append((text, time.monotonic()))
                p = Path(td) / f"seg_{len(synth_events)}.mp3"
                p.write_bytes(b"0" * 256)
                return str(p)

            def _fake_play(mp3_path: str, *, timeout_s: float, on_start=None) -> bool:
                if on_start is not None:
                    on_start()
                play_events.append((Path(mp3_path).name, time.monotonic()))
                time.sleep(0.08)
                try:
                    os.remove(mp3_path)
                except OSError:
                    pass
                return True

            def _on_first() -> None:
                nonlocal first_audio_hits
                first_audio_hits += 1

            with (
                mock.patch.object(sp, "_synth_neural_mp3", side_effect=_fake_synth),
                mock.patch.object(sp, "_play_mp3_sync", side_effect=_fake_play),
            ):
                ok = sp.say_streaming(
                    "First sentence is ready to play now. Second sentence should prefetch while first plays.",
                    clean=False,
                    on_first_audio=_on_first,
                )
            self.assertTrue(ok)
            self.assertEqual(first_audio_hits, 1)
            self.assertEqual(len(synth_events), 2)
            self.assertEqual(len(play_events), 2)
            # Second synthesis started while or before first finished playing (overlap)
            self.assertLess(synth_events[1][1], play_events[0][1] + 0.08)

            # Cancel mid-playback deletes leftover prefetched files
            leftover = Path(td) / "leftover.mp3"
            leftover.write_bytes(b"1" * 256)

            def _synth_cancel(text: str, *, timeout_s: float, lang: str = "auto") -> str | None:
                p = Path(td) / f"c_{hash(text) & 0xFFFF}.mp3"
                p.write_bytes(b"2" * 256)
                return str(p)

            def _play_cancel(mp3_path: str, *, timeout_s: float, on_start=None) -> bool:
                sp.cancel()
                try:
                    os.remove(mp3_path)
                except OSError:
                    pass
                return False

            with (
                mock.patch.object(sp, "_synth_neural_mp3", side_effect=_synth_cancel),
                mock.patch.object(sp, "_play_mp3_sync", side_effect=_play_cancel),
            ):
                res_c = sp.say_streaming("First chunk here to cancel. Second chunk should unlink. Third chunk.", clean=False)
            self.assertFalse(res_c)
            remaining = [f.name for f in Path(td).glob("c_*.mp3")]
            self.assertEqual(remaining, [])

    def test_streaming_offline_sapi_fallback(self) -> None:
        sp = speaker.Speaker(enabled=True, use_neural=False)
        calls: list[str] = []
        with mock.patch.object(sp, "say_sync", side_effect=lambda t, **kw: (calls.append(t), True)[1]):
            ok = sp.say_streaming("Hello one two three four. Second sentence five six seven.", clean=False)
        self.assertTrue(ok)
        self.assertEqual(len(calls), 2)


class TestVoiceMetricsAndCli(unittest.TestCase):
    def test_headset_detection_and_barge_in_mode(self) -> None:
        self.assertTrue(voice_metrics.is_headset_mic("IN[2] Headset (realme Buds Air7)"))
        self.assertTrue(voice_metrics.is_headset_mic("AirPods Pro Hands-Free"))
        self.assertFalse(voice_metrics.is_headset_mic("IN[1] Microphone Array (Intel Smart Sound)"))

        self.assertTrue(voice_metrics.should_enable_tts_barge_in("auto", "Headset (realme Buds Air7)"))
        self.assertFalse(voice_metrics.should_enable_tts_barge_in("auto", "Microphone Array (Intel)"))
        self.assertTrue(voice_metrics.should_enable_tts_barge_in("on", "Microphone Array (Intel)"))
        self.assertFalse(voice_metrics.should_enable_tts_barge_in("off", "Headset (realme Buds Air7)"))

    def test_metrics_summary_percentiles_and_cli_latency_flag(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log_p = Path(td) / "utterances.jsonl"
            runner.log_utterance(
                "open chrome",
                source="voice",
                intents=[Intent("open_app", target="chrome")],
                ok=True,
                status="ok",
                path=log_p,
                metrics={"stt_ms": 200, "stt_provider": "groq", "route_ms": 10, "exec_ms": 90, "tts_first_audio_ms": 300, "total_to_audio_ms": 600, "barge_in": False},
            )
            # Legacy row without metrics + corrupt line must be tolerated
            with open(log_p, "a", encoding="utf-8") as f:
                f.write('{"utterance": "legacy row", "ok": true}\n')
                f.write("{corrupt json\n")
            runner.log_utterance(
                "news batao",
                source="voice",
                intents=[Intent("news", target="")],
                ok=True,
                status="ok",
                path=log_p,
                metrics={"stt_ms": 800, "stt_provider": "local", "route_ms": 20, "exec_ms": 200, "tts_first_audio_ms": 500, "total_to_audio_ms": 1520, "barge_in": True},
            )
            s = voice_metrics.summarize_voice_latency(log_p, limit=10)
            self.assertEqual(s["count"], 2)
            self.assertEqual(s["barge_in_count"], 1)
            self.assertEqual(s["providers"], {"groq": 1, "local": 1})
            self.assertEqual(s["total_p95_ms"], 1520)

            out = io.StringIO()
            with mock.patch.object(cli, "DEFAULT_UTTERANCE_LOG", log_p), contextlib.redirect_stdout(out):
                rc = cli.main(["logs", "--latency", "--json"])
            self.assertEqual(rc, 0)
            payload = json.loads(out.getvalue())
            self.assertEqual(payload["data"]["count"], 2)

            line = voice_metrics.format_metrics_line(
                voice_metrics.VoiceTurnMetrics(stt_ms=200, stt_provider="groq", route_ms=10, exec_ms=90, tts_first_audio_ms=300, total_to_audio_ms=600)
            )
            self.assertIn("[Perf] stt=200ms(groq)", line)


class TestHybridSttAndMidTtsBargeIn(unittest.TestCase):
    def test_hybrid_stt_tracks_last_provider(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            b = AeroBrain(env_path=p / ".env", config_path=p / "b.json", environ={"GROQ_API_KEY": "gsk_TestKey123456789012345"}, mode="auto")
            fb = mock.Mock()
            fb.transcribe = mock.AsyncMock(return_value="local text")
            hstt = runner.HybridSTT(b, fb)
            with mock.patch.object(b, "transcribe_audio_groq", return_value=BrainReply(True, "groq text", "groq", "whisper-large-v3-turbo")):
                t1 = asyncio.run(hstt.transcribe(b"\x01\x00" * 1600, 16000))
            self.assertEqual((t1, hstt.last_provider), ("groq text", "groq"))
            t2 = asyncio.run(hstt.transcribe(b"\x01\x00" * 1600, 16000, local_only=True))
            self.assertEqual((t2, hstt.last_provider), ("local text", "local"))

    def test_mid_tts_barge_in_cancels_on_ruko_and_uses_local_only(self) -> None:
        import struct

        rate = 16000
        loud = struct.pack("<" + "h" * 640, *([12000] * 640))
        quiet = struct.pack("<" + "h" * 640, *([0] * 640))

        tts_started = threading.Event()

        class _InterruptSpeaker:
            def __init__(self) -> None:
                self.enabled = True
                self.cancelled = threading.Event()

            def start(self) -> None:
                pass

            def cancel(self) -> None:
                self.cancelled.set()

            def say_streaming(self, text: str, *, clean: bool = True, lang: str = "auto", on_first_audio=None) -> bool:
                if on_first_audio:
                    on_first_audio()
                tts_started.set()
                # Wait up to 2.0s for barge-in cancel
                return not self.cancelled.wait(timeout=2.0)

        class _ProbeStt:
            def __init__(self) -> None:
                self.calls: list[bool] = []
                self.last_provider = "local"

            async def transcribe(self, pcm: bytes, r: int, *, local_only: bool = False) -> str:
                self.calls.append(bool(local_only))
                return "open notepad" if len(self.calls) == 1 else "ruko"

        async def _audio():
            # Initial command utterance
            for _ in range(10):
                yield (loud, rate)
            for _ in range(25):
                yield (quiet, rate)
            # Wait deterministically until TTS actually starts, then past runner's 0.45s echo-suppression grace.
            for _ in range(150):
                if tts_started.is_set():
                    break
                await asyncio.sleep(0.02)
            await asyncio.sleep(0.55)
            for _ in range(10):
                yield (loud, rate)
            for _ in range(25):
                yield (quiet, rate)
            await asyncio.sleep(0.5)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            b = AeroBrain(env_path=p / ".env", config_path=p / "b.json", environ={}, mode="ollama")
            r = IntentRouter(AppIndex(), brain=b, memory=MemoryStore(path=p / "m.sqlite"))
            ex = WindowsExecutor(overlay=None, killswitch=KillSwitch(), brain=b, memory=r.memory)
            sp = _InterruptSpeaker()
            stt = _ProbeStt()
            fake_ov = mock.Mock(enabled=False)

            with (
                mock.patch.object(ex, "run_all", return_value=[ExecutionResult(True, "Opening notepad with a long spoken explanation so barge in can trigger.", verified=True, action_taken="open_app")]),
                mock.patch("local_agent.runner._active_input_device_label", return_value="IN[2] Headset (realme Buds Air7)"),
                mock.patch("local_agent.runner.load_voice_settings", return_value={"ptt_enabled": False, "double_space": False, "barge_in_during_tts": "auto", "show_latency": False}),
            ):
                rc = asyncio.run(
                    runner._run_voice(
                        use_overlay=False,
                        standby=False,
                        audio_source=_audio(),
                        stt=stt,
                        router=r,
                        executor=ex,
                        use_llm=False,
                        use_tts=True,
                        speaker=sp,  # type: ignore[arg-type]
                        overlay=fake_ov,  # type: ignore[arg-type]
                        utterance_log=p / "u.jsonl",
                    )
                )
            self.assertEqual(rc, 0)
            self.assertTrue(sp.cancelled.is_set(), "Expected mid-TTS barge-in 'ruko' to cancel active speech")
            # Second STT call (during TTS playback) MUST be local_only=True
            self.assertGreaterEqual(len(stt.calls), 2)
            self.assertTrue(stt.calls[1], "Mid-TTS barge-in probe must stay strictly local_only=True")

            rows = [json.loads(ln) for ln in (p / "u.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertTrue(rows and "metrics" in rows[0])
            self.assertTrue(rows[0]["metrics"]["barge_in"])

    def test_mid_tts_barge_in_handoff_executes_new_command(self) -> None:
        import struct

        rate = 16000
        loud = struct.pack("<" + "h" * 640, *([12000] * 640))
        quiet = struct.pack("<" + "h" * 640, *([0] * 640))
        ran_cmds: list[str] = []

        tts_started = threading.Event()

        class _InterruptSpeaker:
            def __init__(self) -> None:
                self.enabled = True
                self.cancelled = threading.Event()

            def start(self) -> None:
                pass

            def cancel(self) -> None:
                self.cancelled.set()

            def say_streaming(self, text: str, *, clean: bool = True, lang: str = "auto", on_first_audio=None) -> bool:
                if on_first_audio:
                    on_first_audio()
                if len(ran_cmds) == 1:
                    tts_started.set()
                    return not self.cancelled.wait(timeout=2.0)
                return True

        class _SeqStt:
            def __init__(self) -> None:
                self.calls = 0
                self.last_provider = "local"

            async def transcribe(self, pcm: bytes, r: int, *, local_only: bool = False) -> str:
                self.calls += 1
                return "open chrome" if self.calls == 1 else "open notepad"

        async def _audio():
            for _ in range(10):
                yield (loud, rate)
            for _ in range(25):
                yield (quiet, rate)
            # Wait deterministically until first TTS starts, then past runner's 0.45s echo-suppression grace.
            for _ in range(150):
                if tts_started.is_set():
                    break
                await asyncio.sleep(0.02)
            await asyncio.sleep(0.55)
            for _ in range(10):
                yield (loud, rate)
            for _ in range(25):
                yield (quiet, rate)
            await asyncio.sleep(0.5)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            b = AeroBrain(env_path=p / ".env", config_path=p / "b.json", environ={}, mode="ollama")
            r = IntentRouter(AppIndex(), brain=b, memory=MemoryStore(path=p / "m.sqlite"))
            ex = WindowsExecutor(overlay=None, killswitch=KillSwitch(), brain=b, memory=r.memory)

            def _fake_run(intents, **kw):
                ran_cmds.append(intents[0].target)
                return [ExecutionResult(True, f"Opened {intents[0].target}.", verified=True, action_taken="open_app")]

            with (
                mock.patch.object(ex, "run_all", side_effect=_fake_run),
                mock.patch("local_agent.runner._active_input_device_label", return_value="IN[2] Headset (realme Buds Air7)"),
                mock.patch("local_agent.runner.load_voice_settings", return_value={"ptt_enabled": False, "double_space": False, "barge_in_during_tts": "auto", "show_latency": False}),
            ):
                rc = asyncio.run(
                    runner._run_voice(
                        use_overlay=False,
                        standby=False,
                        audio_source=_audio(),
                        stt=_SeqStt(),
                        router=r,
                        executor=ex,
                        use_llm=False,
                        use_tts=True,
                        speaker=_InterruptSpeaker(),  # type: ignore[arg-type]
                        overlay=mock.Mock(enabled=False),  # type: ignore[arg-type]
                        utterance_log=p / "u2.jsonl",
                    )
                )
            self.assertEqual(rc, 0)
            self.assertEqual(ran_cmds, ["Google Chrome", "notepad"])

    def test_groq_429_falls_back_to_whisper_large_v3_and_prompt_echo_filtered(self) -> None:
        from local_agent import router as router_mod

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            b = AeroBrain(env_path=p / ".env", config_path=p / "b.json", environ={"GROQ_API_KEY": "gsk_DummyKey1234567890123"}, mode="auto")
            seen_models: list[str] = []

            def _fake_mp(url, headers, fields, file_tuple, *, timeout_s=12.0, secrets=None):
                seen_models.append(fields["model"])
                if fields["model"] == "whisper-large-v3-turbo":
                    return 429, None, "HTTP 429: Rate limit reached"
                return 200, {"text": "open notepad"}, ""

            with mock.patch("local_agent.brain._http_post_multipart", side_effect=_fake_mp):
                rep = b.transcribe_audio_groq(b"\x01\x00" * 1600, 16000)
            self.assertTrue(rep.ok)
            self.assertEqual(rep.text, "open notepad")
            self.assertEqual(rep.model, "whisper-large-v3")
            self.assertEqual(seen_models, ["whisper-large-v3-turbo", "whisper-large-v3"])

            self.assertTrue(router_mod.is_noise_hallucination("Go to sleep, open Karo, band karo, message bhejo."))
            self.assertFalse(router_mod.is_noise_hallucination("open chrome"))

            r = IntentRouter(AppIndex(), brain=b, memory=MemoryStore(path=p / "m.sqlite"))
            it_job = r.route("Can you find jobs for me in LinkedIn, my LinkedIn profile?")
            self.assertEqual(len(it_job), 1)
            self.assertEqual(it_job[0].kind, "ask_user")
            self.assertEqual(it_job[0].args.get("slot"), "job_role")

            it_talk = r.route("mere se baat kar sakte ho")
            self.assertEqual(len(it_talk), 1)
            self.assertEqual(it_talk[0].kind, "answer")


if __name__ == "__main__":
    unittest.main()
