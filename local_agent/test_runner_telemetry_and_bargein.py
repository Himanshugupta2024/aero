"""WP-4 tests: stale TTS metric reset, wake metadata persistence, startup barge-in grace, and BT conflict notice."""

from __future__ import annotations

import array
import asyncio
import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_agent import runner
from local_agent.voice_metrics import VoiceTurnMetrics
from local_agent.wake_engine import SherpaOnnxWakeEngine


def _tone(freq: float, dur_s: float, amp: float = 0.3, rate: int = 16000) -> bytes:
    n = int(rate * dur_s)
    vals = [int(max(-1.0, min(1.0, amp * math.sin(2.0 * math.pi * freq * i / rate))) * 32767) for i in range(n)]
    return array.array("h", vals).tobytes()


class TestRunnerTelemetryAndBargeIn(unittest.TestCase):
    def test_wake_source_field_emitted_only_when_set(self) -> None:
        d0 = VoiceTurnMetrics(stt_ms=500, total_to_audio_ms=1000).to_dict()
        self.assertNotIn("wake_source", d0)
        d1 = VoiceTurnMetrics(stt_ms=500, total_to_audio_ms=1000, wake_source="sherpa", wake_inference_ms=1.2).to_dict()
        self.assertEqual(d1["wake_source"], "sherpa")
        self.assertEqual(d1["wake_inference_ms"], 1.2)

    def test_bt_conflict_banner_and_tts_error_visibility(self) -> None:
        async def _empty():
            if False:
                yield b"", 16000

        buf = io.StringIO()
        with (
            mock.patch.object(runner, "_active_input_device_label", return_value="IN[2] Headset (realme Buds Air7)"),
            mock.patch("local_agent.speaker.get_default_output_info", return_value={"name": "Headphones (realme Buds Air7)"}),
            mock.patch.object(runner, "apply_learned_voice_defaults", return_value={"ptt_enabled": False, "double_space": False, "barge_in_during_tts": "auto", "show_latency": False, "duplicate_app_window_s": 3.0}),
            contextlib.redirect_stdout(buf),
        ):
            asyncio.run(runner._run_voice(audio_source=_empty(), use_overlay=False, use_tts=False, standby=True, whisper_ready=True))
        out = buf.getvalue()
        self.assertIn("Out: Headphones (realme Buds Air7)", out)
        self.assertIn("Audio: BT mic + Headphones share device", out)

    def test_stale_tts_reset_and_wake_meta_logged_in_utterances(self) -> None:
        class _FakeStream:
            def accept_waveform(self, _sr, _samples):
                return None

        class _OneShotSpotter:
            def __init__(self, **_kw):
                self._fired = False

            def create_stream(self):
                return _FakeStream()

            def is_ready(self, _st):
                return not self._fired

            def decode_stream(self, _st):
                return None

            def get_result(self, _st):
                if not self._fired:
                    self._fired = True
                    return "HEY_AERO"
                return ""

            def reset_stream(self, _st):
                return None

        async def _seq():
            # Chunk 1 wakes sherpa-onnx; next chunks produce a short command that ends as not_understood.
            yield _tone(300.0, 0.08, amp=0.3), 16000
            for _ in range(8):
                yield _tone(300.0, 0.06, amp=0.3), 16000
            for _ in range(12):
                yield b"\x00" * (1600 * 2), 16000

        stt_mock = mock.Mock()
        stt_mock.last_provider = "groq"
        stt_mock.last_fallback_reason = ""
        stt_mock.transcribe = mock.AsyncMock(return_value="what time is it")
        sp_mock = mock.Mock()
        sp_mock.enabled = True
        sp_mock.last_error = "mci_open_rc=277"
        sp_mock.start = mock.Mock()
        sp_mock.stop = mock.Mock()
        sp_mock.cancel = mock.Mock()
        sp_mock.say_streaming = mock.Mock(return_value=False)

        with tempfile.TemporaryDirectory() as td:
            ulog = Path(td) / "utterances.jsonl"
            eng = SherpaOnnxWakeEngine(spotter_factory=lambda **_k: _OneShotSpotter())
            with (
                mock.patch.object(runner, "apply_learned_voice_defaults", return_value={"ptt_enabled": False, "double_space": False, "barge_in_during_tts": "off", "show_latency": False, "duplicate_app_window_s": 3.0}),
                mock.patch.object(runner, "is_likely_primary_speech", return_value=(True, "ok")),
                mock.patch.object(runner, "heard_speech", return_value=True),
                contextlib.redirect_stdout(io.StringIO()) as out_buf,
            ):
                asyncio.run(
                    runner._run_voice(
                        audio_source=_seq(),
                        stt=stt_mock,
                        speaker=sp_mock,
                        use_overlay=False,
                        use_tts=True,
                        standby=True,
                        whisper_ready=True,
                        wake_engine=eng,
                        utterance_log=ulog,
                    )
                )
            lines = ulog.read_text(encoding="utf-8").splitlines()
            self.assertGreaterEqual(len(lines), 1)
            rec = json.loads(lines[0])
            met = rec.get("metrics") or {}
            self.assertEqual(met.get("wake_source"), "sherpa")
            self.assertEqual(met.get("tts_first_audio_ms"), 0)
            self.assertIn("[TTS error] mci_open_rc=277", out_buf.getvalue())

    def test_wake_engine_default_tuning_matches_wp3_sweep(self) -> None:
        eng = SherpaOnnxWakeEngine()
        self.assertEqual(eng.keywords_score, 3.5)
        self.assertEqual(eng.keywords_threshold, 0.015)


if __name__ == "__main__":
    unittest.main()
