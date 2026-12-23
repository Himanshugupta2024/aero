"""Tests for command-mode VAD max utterance cap and opt-in adaptive hangover."""

from __future__ import annotations

import math
import os
import struct
import unittest
from unittest import mock

from aero_core.audio.vad import EnergyVAD
from local_agent import runner_stt


def _pcm_tone(duration_ms: int, *, amp: int = 8000, rate: int = 16000) -> bytes:
    n = int(rate * duration_ms / 1000)
    samples = [int(amp * math.sin(2.0 * math.pi * 440.0 * i / rate)) for i in range(n)]
    return struct.pack(f"<{n}h", *samples)


def _pcm_silence(duration_ms: int, *, rate: int = 16000) -> bytes:
    return b"\x00\x00" * int(rate * duration_ms / 1000)


class TestAdaptiveVad(unittest.TestCase):
    def test_default_vad_keeps_500ms_hangover_and_12s_command_cap(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("AERO_ADAPTIVE_HANGOVER", None)
            os.environ.pop("AERO_VAD_MAX_S", None)
            vad = runner_stt.make_voice_vad(16000)
        self.assertEqual(vad.hangover_ms, 500)
        self.assertEqual(vad.short_hangover_ms, 0)
        self.assertEqual(vad.max_utterance_s, 12.0)

        # Strict mode respects noise floor without losing 12s cap.
        with mock.patch.dict(os.environ, {"AERO_NOISE_MODE": "strict"}):
            svad = runner_stt.make_voice_vad(16000)
        self.assertEqual(svad.min_db, -44.0)
        self.assertEqual(svad.max_utterance_s, 12.0)

    def test_opt_in_adaptive_hangover_closes_short_at_350ms_and_keeps_long_open(self) -> None:
        # Short 0.6s utterance closes after 360 ms of silence when adaptive hangover is enabled.
        short_vad = EnergyVAD(rate=16000, margin_db=10.0, min_db=-51.0, start_ms=100, hangover_ms=550, short_hangover_ms=350, short_utterance_s=2.5)
        evs = []
        for _ in range(6):
            evs.extend(short_vad.feed(_pcm_tone(100), emit_speech=False))
        self.assertTrue(any(e.kind == "start" for e in evs))
        end_hit = False
        for _ in range(4):  # 4 * 90ms = 360ms silence -> crosses 350ms short hangover
            if any(e.kind == "end" for e in short_vad.feed(_pcm_silence(90), emit_speech=False)):
                end_hit = True
                break
        self.assertTrue(end_hit, "Short command should close after ~350 ms silence")

        # Long 3.0s utterance survives a 400 ms pause and closes only after >=550 ms.
        long_vad = EnergyVAD(rate=16000, margin_db=10.0, min_db=-51.0, start_ms=100, hangover_ms=550, short_hangover_ms=350, short_utterance_s=2.5)
        for _ in range(30):
            long_vad.feed(_pcm_tone(100), emit_speech=False)
        early_end = False
        for _ in range(4):  # 400 ms silence < 550 ms long hangover
            if any(e.kind == "end" for e in long_vad.feed(_pcm_silence(100), emit_speech=False)):
                early_end = True
        self.assertFalse(early_end, "Long sentence must stay open through a 400 ms pause")
        late_end = False
        for _ in range(2):  # +200 ms -> 600 ms total >= 550 ms
            if any(e.kind == "end" for e in long_vad.feed(_pcm_silence(100), emit_speech=False)):
                late_end = True
        self.assertTrue(late_end, "Long sentence must close after >= 550 ms silence")


if __name__ == "__main__":
    unittest.main()
