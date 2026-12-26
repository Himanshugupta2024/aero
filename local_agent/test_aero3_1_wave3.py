"""Aero 3.1 Wave 3 tests: router shadow registry wiring & Capability Health Center maturity display."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_agent import command_center_ui, dashboard
from local_agent.cognitive import CognitiveCore
from local_agent.memory import MemoryStore
from local_agent.router import IntentRouter
from local_agent.skill_registry import build_default_registry


class TestAero3_1Wave3(unittest.TestCase):
    def test_01_core_snapshot_exposes_verification_maturity_and_priority_skills(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mem = MemoryStore(path=root / "m.sqlite")
            reg = build_default_registry()
            core = CognitiveCore(memory=mem, registry=reg, trace_path=root / "t.jsonl", mode="shadow")
            snap = core.get_status_snapshot()
            cs = snap["capability_summary"]
            self.assertEqual(cs["total"], 146)
            vm = cs["verification_maturity"]
            self.assertEqual(vm.get("end_to_end_verified", 0), cs["verified_e2e_count"])
            self.assertGreater(vm.get("unverified", 0), 0)
            p_names = [r["name"] for r in cs["priority_skills"]]
            for expected in ("desktop.open_app", "desktop.screenshot", "desktop.resume_work", "desktop.media_control", "browser.read_url"):
                self.assertIn(expected, p_names)

    def test_02_router_shadow_hook_wires_production_registry_and_disagreement(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mem = MemoryStore(path=root / "m.sqlite")
            router = IntentRouter(memory=mem)
            fake_core = mock.Mock()
            fake_core.mode.value = "shadow"
            fake_core.process_request.return_value = {"decision": None}
            with mock.patch("local_agent.cognitive.get_shared_core", return_value=fake_core) as m_get:
                with mock.patch.object(router.brain, "ask_json", return_value=(None, "none")):
                    router.route_with_llm("zzqwxvj ambiguous request", llm_url="", model="")
            self.assertTrue(m_get.called)
            reg_arg = m_get.call_args.kwargs.get("registry")
            self.assertIsNotNone(reg_arg)
            self.assertEqual(len(reg_arg._skills), 146)
            self.assertEqual(fake_core.process_request.call_args.kwargs.get("router_action"), "none")
            self.assertEqual(fake_core.process_request.call_args.kwargs.get("router_disagreement"), "router_unmatched_ambiguous")

    def test_03_dashboard_and_ui_show_maturity_and_priority_skills(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mem = MemoryStore(path=Path(td) / "dash.sqlite")
            with mock.patch.object(dashboard, "MemoryStore", return_value=mem):
                snap = dashboard.collect_dashboard_status()
            cs = (snap.get("cognitive") or {}).get("capability_summary") or {}
            self.assertIn("verification_maturity", cs)
            self.assertIn("priority_skills", cs)
        html = command_center_ui.COMMAND_CENTER_HTML
        self.assertIn("Verification Maturity", html)
        self.assertIn("Priority Skills", html)


if __name__ == "__main__":
    unittest.main()
