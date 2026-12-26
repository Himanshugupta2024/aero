"""Regression tests for separated voice/dashboard/mic status, Turbo explanations & AI handoff states."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_agent import autonomy_modes, command_center_ui, dashboard, tray
from local_agent.memory import MemoryStore
from local_agent.status_contracts import (
    classify_dashboard_connectivity,
    classify_external_ai_handoff,
    classify_voice_worker_state,
)


class TestStatusContracts(unittest.TestCase):
    def test_01_dashboard_connectivity_states(self) -> None:
        self.assertEqual(classify_dashboard_connectivity(0.0, connected=True), "CONNECTED")
        self.assertEqual(classify_dashboard_connectivity(20.0, connected=True, stale_after_s=15.0), "STALE")
        self.assertEqual(classify_dashboard_connectivity(0.0, connected=False), "DISCONNECTED")

    def test_02_voice_worker_transitions_all_states_and_never_stale_green(self) -> None:
        # Stopped worker (even if raw label/state says listening -> MUST stay STOPPED)
        st_stop = classify_voice_worker_state({"standby_running": False, "state": "listening", "age_s": 0.5}, mic_available=True)
        self.assertEqual(st_stop["worker_state"], "STOPPED")
        self.assertEqual(st_stop["mic_status"], "AVAILABLE")

        # Starting worker
        st_start = classify_voice_worker_state({"standby_running": True, "state": "starting", "age_s": 1.0}, mic_available=True)
        self.assertEqual(st_start["worker_state"], "STARTING")

        # Healthy fresh listening worker
        st_listen = classify_voice_worker_state({"standby_running": True, "state": "listening", "age_s": 1.2}, mic_available=True)
        self.assertEqual(st_listen["worker_state"], "LISTENING")
        self.assertFalse(st_listen["stale"])
        self.assertFalse(st_listen["crashed"])

        # Paused / idle standby worker
        st_pause = classify_voice_worker_state({"standby_running": True, "state": "idle", "age_s": 1.0}, mic_available=True)
        self.assertEqual(st_pause["worker_state"], "PAUSED")

        # Crashed worker
        st_crash = classify_voice_worker_state({"standby_running": True, "state": "listening", "last_error": "AudioError", "age_s": 0.5}, mic_available=True)
        self.assertEqual(st_crash["worker_state"], "ERROR")
        self.assertTrue(st_crash["crashed"])

        # Stale heartbeat while claiming listening -> MUST downgrade to ERROR, NEVER green LISTENING
        st_stale = classify_voice_worker_state({"standby_running": True, "state": "listening", "age_s": 42.0}, mic_available=True)
        self.assertEqual(st_stale["worker_state"], "ERROR")
        self.assertTrue(st_stale["stale"])
        self.assertIn("stale_heartbeat", st_stale["reason"])

        # Failed microphone initialization -> ERROR + UNAVAILABLE
        st_mic = classify_voice_worker_state({"standby_running": True, "state": "listening", "age_s": 0.5}, mic_available=False)
        self.assertEqual(st_mic["worker_state"], "ERROR")
        self.assertEqual(st_mic["mic_status"], "UNAVAILABLE")
        self.assertEqual(st_mic["reason"], "mic_init_failed")

    def test_03_turbo_throttling_includes_exact_reason_and_recovery_condition(self) -> None:
        cons = autonomy_modes.compute_turbo_concurrency(
            {"level": "constrained", "reasons": ["low_commit:983MB", "multiple_model_procs:2"]}
        )
        self.assertEqual(cons["level"], "constrained")
        self.assertEqual(cons["max_readonly_workers"], 1)
        self.assertFalse(cons["batch_enabled"])
        self.assertIn("low_commit:983MB", cons["reason"])
        self.assertTrue(cons["recovery_condition"])

        crit = autonomy_modes.compute_turbo_concurrency({"level": "critical", "reasons": ["critical_commit:500MB"]})
        self.assertEqual(crit["max_readonly_workers"], 1)
        self.assertFalse(crit["batch_enabled"])
        self.assertTrue(crit["pause_heavy"])
        self.assertTrue(crit["recovery_condition"])

        norm = autonomy_modes.compute_turbo_concurrency({"level": "normal"})
        self.assertEqual(norm["max_readonly_workers"], 3)
        self.assertTrue(norm["batch_enabled"])

    def test_04_external_ai_handoff_never_fabricates_submit_or_response(self) -> None:
        # URL only
        h1 = classify_external_ai_handoff(url_opened=True)
        self.assertEqual(h1["state"], "URL_OPENED")
        self.assertFalse(h1["submitted"])
        self.assertFalse(h1["response_received"])

        # URL + clipboard copy MUST stay PROMPT_COPIED (never submitted/response!)
        h2 = classify_external_ai_handoff(url_opened=True, prompt_copied=True)
        self.assertEqual(h2["state"], "PROMPT_COPIED")
        self.assertFalse(h2["submitted"])
        self.assertFalse(h2["response_received"])

        # Verified paste only
        h3 = classify_external_ai_handoff(url_opened=True, prompt_copied=True, prompt_pasted=True)
        self.assertEqual(h3["state"], "PROMPT_PASTED")
        self.assertFalse(h3["submitted"])

        # Genuine submission observed
        h4 = classify_external_ai_handoff(url_opened=True, prompt_copied=True, prompt_pasted=True, user_submitted=True)
        self.assertEqual(h4["state"], "USER_SUBMITTED")
        self.assertTrue(h4["submitted"])
        self.assertFalse(h4["response_received"])

        # Response received requires genuine submission too
        h5 = classify_external_ai_handoff(url_opened=True, user_submitted=True, response_received=True)
        self.assertEqual(h5["state"], "RESPONSE_RECEIVED")
        self.assertTrue(h5["response_received"])

        # Unsubmitted response flag cannot falsely report RESPONSE_RECEIVED
        h6 = classify_external_ai_handoff(url_opened=True, prompt_copied=True, response_received=True)
        self.assertEqual(h6["state"], "PROMPT_COPIED")
        self.assertFalse(h6["response_received"])

        # Failed open -> UNKNOWN
        h7 = classify_external_ai_handoff(url_opened=False, error="browser_launch_failed")
        self.assertEqual(h7["state"], "UNKNOWN")

    def test_05_dashboard_ui_and_tray_sync_separated_indicators(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mem = MemoryStore(path=Path(td) / "dash.sqlite")
            with mock.patch.object(dashboard, "MemoryStore", return_value=mem):
                snap = dashboard.collect_dashboard_status()
            self.assertIn("voice_worker", snap)
            self.assertIn("dashboard_state", snap)
            self.assertIn(snap["voice_worker"]["worker_state"], ("STARTING", "LISTENING", "PAUSED", "STOPPED", "ERROR"))

        html = command_center_ui.COMMAND_CENTER_HTML
        for marker in ("id=\"heroTag\"", "id=\"dashTag\"", "id=\"micTag\"", "Turbo Throttle Reason", "Recovery Condition", "DASH: DISCONNECTED", "VOICE: STALE"):
            self.assertIn(marker, html)

        items_off = tray.build_menu_items({"standby_running": False, "voice_worker_state": "STOPPED", "pending_approvals": 0, "active_timers": 0, "playbooks": []})
        sb_off = next(i for i in items_off if i["action"] == "standby")
        self.assertIn("STOPPED", sb_off["label"])

        items_err = tray.build_menu_items({"standby_running": True, "voice_worker_state": "ERROR", "pending_approvals": 0, "active_timers": 0, "playbooks": []})
        sb_err = next(i for i in items_err if i["action"] == "standby")
        self.assertIn("ERROR", sb_err["label"])


if __name__ == "__main__":
    unittest.main()
