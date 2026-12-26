"""Aero 3.1 Wave 6 tests: read-only voice latency p50/p95, Hinglish failure breakdown & zero raw leakage."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from local_agent.voice_diagnostics import analyze_utterance_rows, run_readonly_voice_report


class TestAero3_1Wave6(unittest.TestCase):
    def test_01_latency_bottleneck_and_hinglish_breakdown(self) -> None:
        rows = [
            {"utterance": "open chrome", "ok": True, "status": "ok", "stt_provider": "groq", "stt_ms": 500, "route_ms": 100, "exec_ms": 50, "total_ms": 700},
            {"utterance": "chrome me video play karo", "ok": False, "status": "not_understood", "stt_provider": "groq", "stt_ms": 1800, "route_ms": 400, "total_ms": 2300},
            {"utterance": "मेरा अधूरा काम खोलो", "ok": True, "status": "ok", "stt_provider": "whisper", "stt_ms": 900, "route_ms": 200, "total_ms": 1200},
        ]
        rep = analyze_utterance_rows(rows)
        self.assertEqual(rep["rows_analyzed"], 3)
        self.assertEqual(rep["bottleneck_stage"], "stt_ms")
        self.assertEqual(rep["stages"]["stt_ms"]["n"], 3)
        self.assertEqual(rep["stages"]["stt_ms"]["p50_ms"], 900.0)
        self.assertEqual(rep["stages"]["stt_ms"]["p95_ms"], 1800.0)
        self.assertIsNone(rep["stages"]["wake_ms"]["p50_ms"])
        self.assertEqual(rep["language_breakdown"]["hinglish"]["failures"], 1)
        self.assertEqual(rep["language_breakdown"]["hindi"]["failures"], 0)
        self.assertEqual(rep["language_breakdown"]["english"]["failures"], 0)
        self.assertFalse(rep["live_mic_recorded"])
        # Raw utterance text must NEVER be echoed into the diagnostics summary
        self.assertNotIn("video play karo", json.dumps(rep))

    def test_02_empty_and_file_report_are_readonly_and_honest(self) -> None:
        empty = analyze_utterance_rows([])
        self.assertIsNone(empty["bottleneck_stage"])
        self.assertIsNone(empty["stages"]["total_ms"]["p95_ms"])
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "utt.jsonl"
            p.write_text(json.dumps({"utterance": "hello", "ok": True, "stt_ms": 250}) + "\n", encoding="utf-8")
            rep = run_readonly_voice_report(path=p, include_mic_probe=False)
            self.assertTrue(rep["source_exists"])
            self.assertEqual(rep["rows_analyzed"], 1)
            self.assertEqual(rep["stages"]["stt_ms"]["p50_ms"], 250.0)

    def test_03_nested_metrics_schema_and_hindi_deterministic_fixes(self) -> None:
        from local_agent.router import IntentRouter

        rows = [
            {
                "utterance": "open chrome",
                "ok": True,
                "status": "ok",
                "metrics": {
                    "stt_provider": "groq",
                    "wake_inference_ms": 18,
                    "vad_silence_end_ms": 500,
                    "stt_ms": 620,
                    "route_ms": 12,
                    "exec_ms": 150,
                    "verify_ms": 40,
                    "tts_first_audio_ms": 380,
                    "total_to_audio_ms": 1720,
                },
            }
        ]
        rep = analyze_utterance_rows(rows)
        self.assertEqual(rep["stages"]["wake_ms"]["p50_ms"], 18.0)
        self.assertEqual(rep["stages"]["vad_ms"]["p50_ms"], 500.0)
        self.assertEqual(rep["stages"]["stt_ms"]["p50_ms"], 620.0)
        self.assertEqual(rep["stages"]["tts_first_ms"]["p50_ms"], 380.0)
        self.assertEqual(rep["stages"]["total_ms"]["p50_ms"], 1720.0)
        self.assertEqual(rep["bottleneck_stage"], "stt_ms")
        self.assertEqual(rep["stt_providers"]["groq"], 1)

        rt = IntentRouter()
        r_brave = rt.route("ब्रेब ब्राउजर को बंद करो।")
        self.assertEqual(len(r_brave), 1)
        self.assertEqual(r_brave[0].kind, "close_app")
        self.assertEqual(r_brave[0].target, "Brave")

        rt.last_app = "Brave"
        r_br = rt.route("ब्राउजर को बंद करो.")
        self.assertEqual(len(r_br), 1)
        self.assertEqual(r_br[0].kind, "close_app")
        self.assertEqual(r_br[0].target, "Brave")

        for fs_q in ("इसको फूल स्क्रीन पे कर दो.", "ये जो मॉबी चाल रही है इसको फूल स्क्रीन पर कर दो।"):
            r_fs = rt.route(fs_q)
            self.assertEqual(len(r_fs), 1, fs_q)
            self.assertEqual(r_fs[0].kind, "hotkey", fs_q)
            self.assertEqual(r_fs[0].target, "f11", fs_q)

        r_ss = rt.route("स्क्रीनशॉप ले लो")
        self.assertEqual(len(r_ss), 1)
        self.assertEqual(r_ss[0].kind, "take_screenshot")
        self.assertEqual(r_ss[0].target, "local")


if __name__ == "__main__":
    unittest.main()
