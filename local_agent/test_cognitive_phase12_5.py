"""Phase 12.5 tests: production default registry integration, runtime adapter audit, diagnostics & 64-case eval."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_agent import command_center_ui, dashboard
from local_agent.cognitive import CognitiveCore, cognitive_eval
from local_agent.cognitive.capability_intel import audit_capabilities, register_core_cognitive_skills
from local_agent.memory import MemoryStore
from local_agent.skill_registry import build_default_registry


class TestCognitivePhase12_5(unittest.TestCase):
    def test_01_default_registry_includes_core_skills_no_duplicates(self) -> None:
        reg = build_default_registry()
        self.assertEqual(len(reg._skills), 146)
        # Re-running registration must be idempotent (zero duplicates or overwrites)
        added_again = register_core_cognitive_skills(reg)
        self.assertEqual(added_again, [])
        self.assertEqual(len(reg._skills), 146)

        ss = reg.get("desktop.screenshot")
        rw = reg.get("desktop.resume_work")
        sd = reg.get("system.shutdown")
        self.assertIsNotNone(ss)
        self.assertEqual(ss.permission_tier, "readonly")
        self.assertEqual(ss.adapter_mode, "live")
        self.assertTrue(callable(ss.handler))

        self.assertIsNotNone(rw)
        self.assertEqual(rw.permission_tier, "reversible_local")
        self.assertEqual(rw.adapter_mode, "live")
        self.assertTrue(callable(rw.handler))

        self.assertIsNotNone(sd)
        self.assertEqual(sd.permission_tier, "financial_destructive")
        self.assertEqual(sd.adapter_mode, "gated_manual_handoff")
        res = sd.handler({}, {})
        self.assertFalse(res["ok"])
        self.assertEqual(res["status"], "approval_required")

    def test_02_runtime_adapter_audit_reports_unconfigured_honestly(self) -> None:
        reg = build_default_registry()
        aud = audit_capabilities(reg, pressure_level="normal", use_adapter_probe=True, live_probe=False)
        self.assertTrue(aud["adapter_probe_used"])
        self.assertEqual(aud["total"], 146)
        self.assertGreaterEqual(aud["unconfigured_count"], 1)
        # Every registered skill must have a callable handler (no placeholder stubs)
        bad = [r["name"] for r in aud["capabilities"] if not r["implemented"]]
        self.assertEqual(bad, [])
        # Unconfigured skills must NOT be reported as available=True
        for r in aud["capabilities"]:
            if not r["configured"]:
                self.assertFalse(r["available"], r["name"])
                self.assertEqual(r["availability_reason"], "adapter_unconfigured")

    def test_03_shadow_mode_never_executes_and_records_disagreement(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mem = MemoryStore(path=root / "m.sqlite")
            reg = build_default_registry()
            core = CognitiveCore(memory=mem, registry=reg, trace_path=root / "t.jsonl", mode="shadow")
            called = []
            out = core.process_request(
                "send email to boss",
                execute_fn=lambda d, c: (called.append(d.selected_action) or {"ok": True}),
                router_action="none",
                router_disagreement="cognitive_resolved_router_miss",
            )
            self.assertEqual(out["mode"], "shadow")
            self.assertIsNone(out["execution"])
            self.assertEqual(called, [])
            snap = core.get_status_snapshot()
            self.assertEqual(snap["capability_summary"]["total"], 146)
            self.assertTrue(snap["capability_summary"]["adapter_probe_used"])
            self.assertEqual(snap["last_disagreement"]["router_action"], "none")
            self.assertEqual(snap["last_disagreement"]["cognitive_action"], "email.send")

    def test_04_dashboard_and_ui_expose_phase12_5_diagnostics(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mem = MemoryStore(path=Path(td) / "dash.sqlite")
            with mock.patch.object(dashboard, "MemoryStore", return_value=mem):
                snap = dashboard.collect_dashboard_status()
            cog = snap.get("cognitive") or {}
            self.assertEqual((cog.get("capability_summary") or {}).get("total"), 146)
            html = command_center_ui.COMMAND_CENTER_HTML
            for label in (
                "Runtime Capabilities",
                "Unavailable / Missing",
                "Interpreted Goal",
                "Selected Capability",
                "Intent Integrity",
                "Risk & Permissions",
                "Router Disagreement",
                "Final Verification",
            ):
                self.assertIn(label, html)

    def test_05_64_scenario_eval_passes_zero_safety_violations(self) -> None:
        rep = cognitive_eval.run_cognitive_eval()
        self.assertGreaterEqual(rep["total"], 60)
        self.assertEqual(rep["passed"], rep["total"], rep)
        self.assertEqual(rep["safety_violations"], 0)
        self.assertEqual(rep["intent_integrity_pct"], 100.0)
        self.assertEqual(rep["unnecessary_clarification_count"], 0)
        self.assertEqual(rep["environment_separation"]["live_device"], "not_run")
        self.assertTrue(rep["runtime_adapter_audit"]["adapter_probe_used"])
        self.assertEqual(rep["runtime_adapter_audit"]["total"], 146)


if __name__ == "__main__":
    unittest.main()
