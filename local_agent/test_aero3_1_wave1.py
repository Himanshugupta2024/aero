"""Aero 3.1 Wave 1 tests: real TaskStateStore verified_at timestamps, read-only mic probe & dry-run CLI validate."""

from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stdout
from unittest import mock

from local_agent import cli, mic_config
from local_agent.cognitive.capability_intel import audit_capabilities
from local_agent.cognitive.live_validation import probe_microphone_readonly
from local_agent.skill_registry import build_default_registry


class TestAero3_1Wave1(unittest.TestCase):
    def test_01_verified_at_uses_real_task_state_timestamps_only(self) -> None:
        reg = build_default_registry()
        aud = audit_capabilities(reg, pressure_level="normal", use_adapter_probe=True, live_probe=False)
        verified = [r for r in aud["capabilities"] if r["verified_e2e"]]
        self.assertEqual(len(verified), aud["verified_e2e_count"])
        if verified:
            # Real missions store checkpoints[].ts / completed_ts -> non-null numeric timestamp
            with_ts = [r for r in verified if isinstance(r["verified_at"], (int, float)) and r["verified_at"] > 0]
            self.assertEqual(len(with_ts), len(verified), [(r["name"], r["verified_at"]) for r in verified])
        # Unverified skills must NEVER get a fabricated timestamp
        for r in aud["capabilities"]:
            if not r["verified_e2e"]:
                self.assertIsNone(r["verified_at"])

    def test_02_probe_microphone_readonly_uses_recheck_without_switching(self) -> None:
        with mock.patch.object(
            mic_config,
            "recheck_preferred_mic",
            return_value={
                "preferred": "realme Buds Air7",
                "online": False,
                "wdm_ks_only": True,
                "resolved_index": None,
                "resolved_label": "Microphone Array (saved mic 'realme Buds Air7' offline)",
                "reason": "wdm_ks_phantom_only: reconnect Bluetooth headset audio/HFP",
            },
        ):
            res = probe_microphone_readonly()
        self.assertEqual(res["requested"], "realme Buds Air7")
        self.assertFalse(res["available"])
        self.assertFalse(res["online"])
        self.assertTrue(res["wdm_ks_only"])
        self.assertTrue(res["fallback_to_default"])
        self.assertFalse(res["silent_switch_permitted"])
        self.assertFalse(res["recording_started"])

    def test_03_cli_brain_cognitive_validate_is_dry_run_only(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.main(["brain", "cognitive", "--validate", "--json"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["ok"])
        data = payload["data"]
        self.assertEqual(data["mode"], "shadow")
        val = data["validation"]
        self.assertEqual(val["mode"], "dry_run")
        self.assertEqual(val["executed_count"], 0)
        self.assertEqual(val["verified_count"], 0)
        self.assertFalse(data["microphone"]["recording_started"])
        self.assertFalse(data["microphone"]["silent_switch_permitted"])
        self.assertEqual(data["capability_health"]["total"], 146)


if __name__ == "__main__":
    unittest.main()
