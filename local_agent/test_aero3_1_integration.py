"""Aero 3.1 integration tests: ProcessSupervisor, ResourceBudget & VoiceDiagnostics exposed in CLI/Dashboard/UI."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from local_agent import cli, command_center_ui, dashboard
from local_agent.memory import MemoryStore


class TestAero3_1Integration(unittest.TestCase):
    def test_01_cli_validate_includes_supervisor_budget_and_voice_diagnostics(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.main(["brain", "cognitive", "--validate", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())["data"]
        self.assertEqual(data["validation"]["mode"], "dry_run")
        self.assertEqual(data["validation"]["executed_count"], 0)
        for key in ("supervisor", "resource_budget", "voice_diagnostics", "microphone", "capability_health"):
            self.assertIn(key, data)
        self.assertIn("healthy", data["supervisor"])
        self.assertIn("limits", data["resource_budget"])
        self.assertFalse(data["voice_diagnostics"]["live_mic_recorded"])

    def test_02_dashboard_and_ui_expose_ops_snapshots_readonly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mem = MemoryStore(path=Path(td) / "dash.sqlite")
            with mock.patch.object(dashboard, "MemoryStore", return_value=mem):
                snap = dashboard.collect_dashboard_status()
        for key in ("supervisor", "resource_budget", "voice_diagnostics"):
            self.assertIn(key, snap)
        self.assertIn("limits", snap["resource_budget"])
        self.assertIn("healthy", snap["supervisor"])
        html = command_center_ui.COMMAND_CENTER_HTML
        for marker in ("Process Supervisor &amp; Resource Budget", "supervisorBudgetBox", "voiceDiagSummary", "Shared Budget Leases", "Language Failure Rate"):
            self.assertIn(marker, html)


if __name__ == "__main__":
    unittest.main()
