"""Phase 9 regression tests: audio pipeline, WakeWordEngine, runner gating, and metrics.

All tests are synthetic/mocked (zero live mic capture, zero network, zero sherpa-onnx required).
"""

from __future__ import annotations

import array
import asyncio
import contextlib
import io
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_agent import runner
from local_agent.audio_pipeline import (
    AudioChunk,
    MicUnavailableError,
    PreRollRingBuffer,
    SingleOwnerMicCapture,
    StreamingResampler,
    resolve_capture_device,
    select_channel_mono,
)
from local_agent.voice_metrics import VoiceTurnMetrics, should_enable_tts_barge_in, summarize_voice_latency
from local_agent.wake_engine import (
    DEFAULT_SHERPA_KEYWORDS,
    SherpaOnnxWakeEngine,
    WakeGate,
    WakeState,
    resolve_wake_engine_mode,
    write_default_aero_keywords,
)


def _tone_pcm16(freq_hz: float, dur_s: float, rate: int = 16000, amp: float = 0.4) -> bytes:
    n = int(rate * dur_s)
    vals = [int(max(-1.0, min(1.0, amp * math.sin(2.0 * math.pi * freq_hz * i / rate))) * 32767) for i in range(n)]
    return array.array("h", vals).tobytes()


class _FakeStreamCtx:
    def __init__(self, **kw) -> None:
        self.kw = kw
        self.entered = 0
        self.exited = 0
        self.cb = kw.get("callback")

    def __enter__(self):
        self.entered += 1
        return self

    def __exit__(self, *_args):
        self.exited += 1
        return False


class _FakeStream:
    def __init__(self, spotter: "_FakeSpotter") -> None:
        self._spotter = spotter

    def accept_waveform(self, _sr: int, _samples: list[float]) -> None:
        self._spotter.accept_calls += 1
        if self._spotter._triggers:
            self._spotter._pending = self._spotter._triggers.pop(0)
        else:
            self._spotter._pending = ""


class _FakeSpotter:
    def __init__(self, triggers: list[str] | None = None, **_kw) -> None:
        self._triggers = list(triggers or [])
        self.accept_calls = 0
        self.reset_calls = 0
        self._pending = ""

    def create_stream(self):
        return _FakeStream(self)

    def is_ready(self, _st) -> bool:
        return bool(self._pending)

    def decode_stream(self, _st) -> None:
        return None

    def get_result(self, _st) -> str:
        return self._pending

    def reset_stream(self, _st) -> None:
        self.reset_calls += 1
        self._pending = ""


class TestPhase9AudioPipeline(unittest.TestCase):
    def test_01_streaming_resampler_passthrough_and_continuity(self) -> None:
        pcm16 = _tone_pcm16(440.0, 0.1, rate=16000)
        r_same = StreamingResampler(16000, 16000)
        self.assertIs(r_same.process(pcm16), pcm16)

        pcm48 = _tone_pcm16(440.0, 0.1, rate=48000)
        out16_from48 = StreamingResampler(48000, 16000).process(pcm48)
        self.assertAlmostEqual(len(out16_from48) / 2, 1600, delta=2)

        pcm44 = _tone_pcm16(440.0, 0.2, rate=44100)
        r44 = StreamingResampler(44100, 16000)
        step = 4410 * 2  # 100 ms chunks
        pieces = [r44.process(pcm44[i : i + step]) for i in range(0, len(pcm44), step)]
        joined = b"".join(pieces)
        self.assertAlmostEqual(len(joined) / 2, 3200, delta=4)

    def test_02_multichannel_safe_selection_no_blind_averaging(self) -> None:
        # Opposite-phase stereo: blind averaging yields 0, ch0 preserves full signal.
        stereo = array.array("h", [10000, -10000, -10000, 10000]).tobytes()
        ch0 = array.array("h")
        ch0.frombytes(select_channel_mono(stereo, 2, "ch0"))
        self.assertEqual(list(ch0), [10000, -10000])

        avg = array.array("h")
        avg.frombytes(select_channel_mono(stereo, 2, "average"))
        self.assertEqual(list(avg), [0, 0])

        # 4-channel laptop mic array explicit channel select.
        quad = array.array("h", [1, 2, 300, 4, 5, 6, 400, 8]).tobytes()
        ch2 = array.array("h")
        ch2.frombytes(select_channel_mono(quad, 4, "ch2"))
        self.assertEqual(list(ch2), [300, 400])

        with self.assertRaises(ValueError):
            select_channel_mono(quad, 4, "ch4")

    def test_03_04_chunk_continuity_and_preroll_ring_buffer(self) -> None:
        ring = PreRollRingBuffer(max_duration_s=1.0)
        chunk_pcm = _tone_pcm16(300.0, 0.2, rate=16000)
        for i in range(8):  # 1.6 s pushed into 1.0 s ring
            ring.push(AudioChunk(pcm=chunk_pcm, rate=16000, channels=1, ts=float(i) * 0.2, seq=i + 1))
        self.assertLessEqual(ring.duration_s, 1.01)
        snaps = ring.snapshot()
        self.assertEqual([c.seq for c in snaps], [4, 5, 6, 7, 8])
        ring.clear()
        self.assertEqual(len(ring), 0)

    def test_10_12_explicit_mic_unavailable_no_silent_substitution(self) -> None:
        def _offline_resolver(_spec: str, allow_fallback: bool = True):
            return (None, "IN[1] Laptop (saved mic 'realme Buds Air7' offline)" if allow_fallback else "")

        with self.assertRaises(MicUnavailableError) as ctx:
            resolve_capture_device(
                "realme Buds Air7",
                resolver=_offline_resolver,
                explicit_device_required=True,
                allow_fallback=False,
            )
        self.assertIn("mic_unavailable", str(ctx.exception))

        # Only when allow_fallback=True is OS default fallback explicitly allowed & surfaced.
        idx, lbl, fb = resolve_capture_device(
            "realme Buds Air7",
            resolver=_offline_resolver,
            explicit_device_required=True,
            allow_fallback=True,
        )
        self.assertIsNone(idx)
        self.assertTrue(fb)
        self.assertIn("realme Buds Air7", lbl)

    def test_11_15_19_single_owner_overflow_reconnect_and_start_stop(self) -> None:
        created: list[_FakeStreamCtx] = []

        def _factory(**kw):
            c = _FakeStreamCtx(**kw)
            created.append(c)
            return c

        async def _run() -> None:
            cap = SingleOwnerMicCapture(
                requested_device="headset",
                queue_maxsize=3,
                resolver=lambda _s, allow_fallback=True: (2, "IN[2] Headset"),
                stream_factory=_factory,
            )
            cap.start(loop=asyncio.get_running_loop(), src_rate=16000, src_channels=1)
            cap.start(loop=asyncio.get_running_loop())  # idempotent: still 1 stream
            self.assertEqual(len(created), 1)
            pcm20 = _tone_pcm16(440.0, 0.02, rate=16000)
            for _ in range(6):
                cap.ingest_raw_pcm(pcm20, src_rate=16000, src_channels=1)
            await asyncio.sleep(0.02)
            st = cap.status()
            self.assertEqual(st["queue_depth"], 3)
            self.assertEqual(st["dropped_chunks"], 3)
            self.assertEqual(cap.seq, 6)
            # Reconnect cleanly closes old stream before opening new single owner.
            cap.reconnect(src_rate=16000, src_channels=1)
            self.assertEqual(created[0].exited, 1)
            self.assertEqual(created[1].entered, 1)
            self.assertEqual(cap.reconnect_count, 1)
            cap.stop()
            cap.stop()  # idempotent
            self.assertEqual(created[1].exited, 1)

        asyncio.run(_run())


class TestPhase9WakeEngine(unittest.TestCase):
    def test_06_07_08_09_gate_hysteresis_refractory_and_single_event(self) -> None:
        # Hysteresis rejects single-window spike.
        gate = WakeGate(min_score=0.5, confirm_windows=2, refractory_s=3.0)
        self.assertEqual(gate.evaluate(matched=True, score=0.9, now=1.0), (False, "candidate"))
        self.assertEqual(gate.evaluate(matched=False, score=0.0, now=1.1), (False, "no_match"))
        self.assertEqual(gate.evaluate(matched=True, score=0.9, now=1.2), (False, "candidate"))
        self.assertEqual(gate.evaluate(matched=True, score=0.9, now=1.3), (True, "triggered"))
        # Refractory period suppresses immediate duplicate.
        self.assertEqual(gate.evaluate(matched=True, score=0.9, now=2.0), (False, "refractory"))
        self.assertEqual(gate.rejections, 1)
        # Re-arms after refractory expires.
        self.assertEqual(gate.evaluate(matched=True, score=0.9, now=4.5), (False, "candidate"))
        self.assertEqual(gate.evaluate(matched=True, score=0.9, now=4.6), (True, "triggered"))

        # Noise-only Sherpa engine yields zero wake events.
        now_box = {"t": 10.0}
        spot = _FakeSpotter(triggers=[])
        eng = SherpaOnnxWakeEngine(spotter_factory=lambda **_k: spot, clock=lambda: now_box["t"])
        self.assertTrue(eng.start())
        for i in range(5):
            now_box["t"] += 0.08
            self.assertIsNone(eng.process_audio_chunk(AudioChunk(_tone_pcm16(60.0, 0.08, amp=0.01), 16000, 1, now_box["t"] - 0.01, i)))
        eng.stop()

    def test_sherpa_engine_triggers_once_resets_and_writes_keywords(self) -> None:
        now_box = {"t": 10.0}
        spot = _FakeSpotter(triggers=["HEY_AERO", "HEY_AERO"])
        eng = SherpaOnnxWakeEngine(refractory_s=3.0, spotter_factory=lambda **_k: spot, clock=lambda: now_box["t"])
        self.assertTrue(eng.start())
        ev1 = eng.process_audio_chunk(AudioChunk(_tone_pcm16(440.0, 0.08), 16000, 1, 9.99, 1))
        self.assertIsNotNone(ev1)
        self.assertEqual(ev1.phrase, "HEY_AERO")
        self.assertEqual(eng.get_status().state, WakeState.AWAKE.value)
        # While AWAKE, second chunk does not re-trigger.
        self.assertIsNone(eng.process_audio_chunk(AudioChunk(_tone_pcm16(440.0, 0.08), 16000, 1, 10.05, 2)))
        eng.resume()
        # Inside refractory window: suppressed even when spotter matches.
        now_box["t"] = 10.5
        self.assertIsNone(eng.process_audio_chunk(AudioChunk(_tone_pcm16(440.0, 0.08), 16000, 1, 10.49, 3)))
        self.assertEqual(eng.get_status().rejections, 1)
        eng.stop()

        with tempfile.TemporaryDirectory() as tmp:
            kw_path = write_default_aero_keywords(Path(tmp) / "aero_keywords.txt")
            lines = kw_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(tuple(lines), DEFAULT_SHERPA_KEYWORDS)
            self.assertIn("\u2581HE Y \u2581A ER O", lines[0])

    def test_05_13_14_16_17_18_runner_no_whisper_in_standby_and_ptt_fallback(self) -> None:
        # Feature flag defaults safely to legacy.
        with mock.patch.dict("os.environ", {"AERO_WAKE_ENGINE": ""}):
            self.assertEqual(resolve_wake_engine_mode(), "legacy")
        with mock.patch.dict("os.environ", {"AERO_WAKE_ENGINE": "sherpa"}):
            self.assertEqual(resolve_wake_engine_mode(), "sherpa")

        # 13 & 14: With active wake engine in standby, noise produces zero STT/Whisper calls.
        stt_mock = mock.Mock()
        stt_mock.transcribe = mock.AsyncMock(return_value="should never run")

        async def _chunks_noise():
            for _ in range(3):
                yield _tone_pcm16(200.0, 0.08, amp=0.2), 16000

        spot = _FakeSpotter(triggers=[])
        eng = SherpaOnnxWakeEngine(spotter_factory=lambda **_k: spot)
        with (
            mock.patch.object(runner, "apply_learned_voice_defaults", return_value={"ptt_enabled": False, "double_space": False, "barge_in_during_tts": "auto", "show_latency": False, "duplicate_app_window_s": 3.0}),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            asyncio.run(
                runner._run_voice(
                    audio_source=_chunks_noise(),
                    stt=stt_mock,
                    use_overlay=False,
                    use_tts=False,
                    standby=True,
                    whisper_ready=True,
                    wake_engine=eng,
                )
            )
        stt_mock.transcribe.assert_not_awaited()
        self.assertEqual(spot.accept_calls, 3)

        # 17: Failed wake engine stays PTT-ready and NEVER calls Whisper STT in standby.
        class _BrokenEngine:
            def start(self) -> bool:
                return False

            def stop(self) -> None:
                return None

            def get_status(self):
                return mock.Mock(engine="sherpa-onnx", error="missing model", state=WakeState.ERROR.value)

        buf = io.StringIO()
        with (
            mock.patch.object(runner, "apply_learned_voice_defaults", return_value={"ptt_enabled": False, "double_space": False, "barge_in_during_tts": "auto", "show_latency": False, "duplicate_app_window_s": 3.0}),
            contextlib.redirect_stdout(buf),
        ):
            asyncio.run(
                runner._run_voice(
                    audio_source=_chunks_noise(),
                    stt=stt_mock,
                    use_overlay=False,
                    use_tts=False,
                    standby=True,
                    whisper_ready=True,
                    wake_engine=_BrokenEngine(),
                )
            )
        stt_mock.transcribe.assert_not_awaited()
        self.assertIn("NOT falling back to slow Whisper standby", buf.getvalue())

        # 18: Echo-gate stays off for fallback laptop mic mentioning offline Buds Air7.
        self.assertFalse(should_enable_tts_barge_in("auto", "IN[1] Intel Array (saved mic 'realme Buds Air7' offline)"))
        self.assertTrue(should_enable_tts_barge_in("auto", "IN[3] Headset (realme Buds Air7 Hands-Free)"))

        # 05 & 16: Extended VoiceTurnMetrics stay backward-compatible and summarize wake fields.
        m = VoiceTurnMetrics(stt_ms=650, stt_provider="groq", total_to_audio_ms=1200, wake_inference_ms=0.2, wake_detection_latency_ms=95.0, dropped_audio_chunks=2)
        d = m.to_dict()
        self.assertEqual(d["wake_inference_ms"], 0.2)
        self.assertEqual(d["dropped_audio_chunks"], 2)
        with tempfile.TemporaryDirectory() as tmp:
            import json
            p = Path(tmp) / "u.jsonl"
            p.write_text(json.dumps({"metrics": d}) + "\n", encoding="utf-8")
            s = summarize_voice_latency(p)
            self.assertEqual(s["wake_det_p50_ms"], 95)
            self.assertEqual(s["dropped_chunks_total"], 2)

    def test_terminal_mic_meter_and_soft_agc_and_banner(self) -> None:
        from local_agent.terminal_ui import TerminalMicMeter

        # Non-TTY default stays safely disabled.
        buf_off = io.StringIO()
        m_off = TerminalMicMeter(stream=buf_off)
        self.assertFalse(m_off.update(-30.0, label="WAKE:sherpa", now=1.0))
        self.assertEqual(buf_off.getvalue(), "")

        # Enabled meter renders Unicode wave, ASCII fallback, throttles, detects NO AUDIO?, and clears cleanly.
        buf = io.StringIO()
        m = TerminalMicMeter(width=8, min_interval_s=0.1, stream=buf, use_color=False, unicode_ok=True, enabled=True)
        self.assertTrue(m.update(-80.0, label="WAKE:sherpa", now=1.0))
        self.assertFalse(m.update(-80.0, label="WAKE:sherpa", now=1.05))  # throttled
        self.assertTrue(m.update(-80.0, label="WAKE:sherpa", now=3.2))
        self.assertIn("NO AUDIO?", buf.getvalue())
        self.assertTrue(m.update(-22.0, label="WAKE:sherpa", now=3.5))
        self.assertIn("dBFS", buf.getvalue())
        self.assertTrue(any(ch in buf.getvalue() for ch in "▁▂▃▄▅▆▇█"))
        m.clear_line()

        buf_asc = io.StringIO()
        m_asc = TerminalMicMeter(width=6, min_interval_s=0.05, stream=buf_asc, use_color=False, unicode_ok=False, enabled=True)
        self.assertTrue(m_asc.update(-25.0, label="ACTIVE", now=1.0))
        self.assertIn("ACTIVE", buf_asc.getvalue())

        # Soft AGC boosts quiet speech (~-26 dBFS) while leaving pure silence (~-80 dBFS) untouched.
        now_box = {"t": 1.0}
        spot = _FakeSpotter(triggers=[])
        eng = SherpaOnnxWakeEngine(auto_gain=True, max_gain=6.0, idle_reset_s=4.0, spotter_factory=lambda **_k: spot, clock=lambda: now_box["t"])
        self.assertTrue(eng.start())
        quiet_speech = [0.05 * math.sin(2.0 * math.pi * 440.0 * i / 16000) for i in range(320)]
        boosted = eng._apply_soft_agc(quiet_speech, now=1.0)
        self.assertGreater(max(abs(x) for x in boosted), max(abs(x) for x in quiet_speech))
        silence = [0.0001] * 320
        untouched = eng._apply_soft_agc(silence, now=1.1)
        self.assertEqual(untouched, silence)
        # Idle reset clears stale decoder state after sustained silence following speech.
        now_box["t"] = 6.0
        resets_before = spot.reset_calls
        eng.process_audio_chunk(AudioChunk(_tone_pcm16(60.0, 0.02, amp=0.0001), 16000, 1, 5.99, 99))
        self.assertGreater(spot.reset_calls, resets_before)
        eng.stop()

        # Standby banner honestly displays sherpa-onnx when active.
        async def _empty_audio():
            if False:
                yield b"", 16000

        out_buf = io.StringIO()
        eng_b = SherpaOnnxWakeEngine(spotter_factory=lambda **_k: _FakeSpotter())
        with (
            mock.patch.object(runner, "apply_learned_voice_defaults", return_value={"ptt_enabled": False, "double_space": False, "barge_in_during_tts": "auto", "show_latency": False, "duplicate_app_window_s": 3.0}),
            contextlib.redirect_stdout(out_buf),
        ):
            asyncio.run(
                runner._run_voice(
                    audio_source=_empty_audio(),
                    use_overlay=False,
                    use_tts=False,
                    standby=True,
                    whisper_ready=True,
                    wake_engine=eng_b,
                )
            )
        self.assertIn("sherpa-onnx streaming wake", out_buf.getvalue())
        self.assertNotIn("Local Whisper pre-wake", out_buf.getvalue())

    def test_runner_enables_sherpa_auto_gain_by_default_and_allows_opt_out(self) -> None:
        async def _empty_audio():
            if False:
                yield b"", 16000

        seen_kwargs: list[dict] = []

        def _fake_ctor(**kwargs):
            seen_kwargs.append(kwargs)
            return SherpaOnnxWakeEngine(spotter_factory=lambda **_k: _FakeSpotter(), **kwargs)

        with (
            mock.patch.dict("os.environ", {"AERO_WAKE_ENGINE": "sherpa"}, clear=False),
            mock.patch("local_agent.wake_engine.SherpaOnnxWakeEngine", side_effect=_fake_ctor),
            mock.patch.object(runner, "apply_learned_voice_defaults", return_value={"ptt_enabled": False, "double_space": False, "barge_in_during_tts": "auto", "show_latency": False, "duplicate_app_window_s": 3.0}),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            asyncio.run(runner._run_voice(audio_source=_empty_audio(), use_overlay=False, use_tts=False, standby=True, whisper_ready=True))
            with mock.patch.dict("os.environ", {"AERO_WAKE_AUTO_GAIN": "0"}, clear=False):
                asyncio.run(runner._run_voice(audio_source=_empty_audio(), use_overlay=False, use_tts=False, standby=True, whisper_ready=True))
        self.assertEqual(len(seen_kwargs), 2)
        self.assertTrue(seen_kwargs[0]["auto_gain"])
        self.assertFalse(seen_kwargs[1]["auto_gain"])


if __name__ == "__main__":
    unittest.main()
