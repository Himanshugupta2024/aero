"""Offline unit tests for Aero 3.0 6-role model_router.py and telemetry ledger."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_agent.brain import AeroBrain, BrainReply
from local_agent.model_router import (
    ProviderTelemetryLedger,
    Role,
    RoleModelRouter,
    decide_risk,
    is_imperative_command,
    should_escalate_to_vision,
)


class TestPhase3BModelRouter(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        cfg = self.root / "brain.json"
        cfg.write_text(json.dumps({"mode": "auto", "groq_model": "qwen/qwen3.8-27b"}), encoding="utf-8")
        self.br = AeroBrain(
            env_path=self.root / ".env",
            config_path=cfg,
            environ={"GROQ_API_KEY": "gsk_" + "1234567890abcdefghijklmn", "GEMINI_API_KEY": "AIzaSyTestKey123456789012345678"},
            mode="auto",
        )
        self.router = RoleModelRouter(self.br)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_vision_escalation_gate_skips_vlm_when_uia_or_ocr_resolves(self) -> None:
        self.assertEqual(should_escalate_to_vision(["Save", "Cancel"], "", target_query="save"), (False, "resolved_by_uia"))
        self.assertEqual(should_escalate_to_vision([], "Click Submit", target_query="submit"), (False, "resolved_by_ocr"))
        self.assertEqual(should_escalate_to_vision([], "", target_query="icon"), (True, "target_missing_in_uia_and_ocr"))
        self.assertEqual(should_escalate_to_vision(["Save"], "", force_vision=True), (True, "forced_by_caller"))

        with mock.patch.object(self.br, "ask_text", side_effect=AssertionError("VLM must not run")):
            res = self.router.ask_role(Role.VISION, "find save", uia_labels=["Save"])
        self.assertTrue(res["ok"])
        self.assertTrue(res["skipped_vlm"])

    def test_decide_risk_multilingual_backout_and_homoglyph(self) -> None:
        self.assertFalse(decide_risk("Cancel", "Delete file?")["risky"])
        self.assertTrue(decide_risk("Cancel subscription")["risky"])
        self.assertTrue(decide_risk("OK", "Delete Report 12? This cannot be undone.")["risky"])
        self.assertTrue(decide_risk("भुगतान करें")["risky"])
        self.assertTrue(decide_risk("Ѕеnd")["risky"])  # Cyrillic lookalikes S/e
        self.assertFalse(decide_risk("Next")["risky"])
        self.assertTrue(is_imperative_command("please open chrome"))
        self.assertTrue(is_imperative_command("क्रोम खोलो"))

    def test_ledger_records_p50_p95_ema_and_429(self) -> None:
        led = ProviderTelemetryLedger()
        for ms in (100.0, 200.0, 300.0, 400.0, 500.0):
            led.record(Role.BRAIN, "groq:qwen", ok=True, latency_ms=ms)
        led.record(Role.BRAIN, "groq:qwen", ok=False, latency_ms=120.0, error="HTTP 429 quota")
        snap = led.snapshot()
        self.assertEqual(snap["total_calls"], 6)
        self.assertEqual(snap["total_failures"], 1)
        self.assertEqual(snap["total_rate_limits"], 1)
        entry = snap["entries"][0]
        self.assertEqual(entry["p50_ms"], 300.0)
        self.assertGreaterEqual(entry["p95_ms"], 400.0)

    def test_role_router_dispatches_and_motor_stays_deterministic(self) -> None:
        res_m = self.router.ask_role(Role.MOTOR, "open notepad")
        self.assertTrue(res_m["skipped"])

        with mock.patch.object(self.br, "ask_text", return_value=BrainReply(True, "ok", "groq", "qwen/qwen3.8-27b")):
            res_b = self.router.ask_role(Role.BRAIN, "plan task")
        self.assertTrue(res_b["ok"])
        snap = self.router.status_snapshot()
        self.assertIn("speech", snap["roles"])
        self.assertIn("verify", snap["roles"])
        self.assertEqual(snap["roles"]["motor"], ["deterministic_router"])
        self.assertEqual(snap["ledger"]["total_calls"], 1)


if __name__ == "__main__":
    unittest.main()
