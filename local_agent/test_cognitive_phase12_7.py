"""Phase 12.7 tests: evidence-backed maturity, cache expiry, Chrome/Brave, media pause, approval, dry-run live mode & resource skipping."""

from __future__ import annotations

import time
import unittest

from local_agent.autonomy_modes import evaluate_mode_policy
from local_agent.cognitive import DecisionEngine, build_context_bundle
from local_agent.cognitive.capability_intel import (
    audit_capabilities,
    get_cached_adapter_probes,
    invalidate_probe_cache,
)
from local_agent.cognitive.live_validation import run_live_validation
from local_agent.cognitive.tool_selector import select_tools
from local_agent.skill_registry import build_default_registry


class TestCognitivePhase12_7(unittest.TestCase):
    def setUp(self) -> None:
        self.reg = build_default_registry()
        self.de = DecisionEngine()

    def test_01_capability_maturity_and_evidence_fields_honest(self) -> None:
        aud = audit_capabilities(self.reg, pressure_level="normal", use_adapter_probe=True)
        self.assertEqual(aud["total"], 146)
        md = aud["verification_maturity"]
        self.assertEqual(md.get("end_to_end_verified", 0), aud["verified_e2e_count"])
        self.assertGreater(md.get("unverified", 0), 0)
        for nm in ("desktop.open_app", "desktop.screenshot", "desktop.resume_work", "desktop.media_control"):
            rec = next(r for r in aud["capabilities"] if r["name"] == nm)
            if not rec["verified_e2e"]:
                self.assertEqual(rec["verification_maturity"], "unverified")
                self.assertIn("live_postcondition_evidence", rec["missing_prerequisites"])
        for rec in aud["capabilities"]:
            if rec["verified_e2e"]:
                self.assertTrue(rec["verified_task_id"])
                self.assertTrue(rec["verified_evidence_keys"])

    def test_02_adapter_availability_refreshes_after_cache_expiry(self) -> None:
        invalidate_probe_cache(self.reg)
        p1, t1 = get_cached_adapter_probes(self.reg, ttl_s=0.05)
        self.assertTrue(p1)
        time.sleep(0.07)
        p2, t2 = get_cached_adapter_probes(self.reg, ttl_s=0.05)
        self.assertTrue(p2)
        self.assertGreater(t2, t1)
        # Simulated recovery: probe_map toggle flips browser.extract from unavailable -> available
        cands_off, _ = select_tools("extract dom text in chrome", registry=self.reg, probe_map={"browser.extract": {"implemented": True, "configured": False, "reachable": False}})
        off = next((c for c in cands_off if c.name == "browser.extract"), None)
        self.assertTrue(off is None or not off.available)
        cands_on, _ = select_tools("extract dom text in chrome", registry=self.reg, probe_map={"browser.extract": {"implemented": True, "configured": True, "reachable": True}})
        on = next((c for c in cands_on if c.name == "browser.extract"), None)
        self.assertIsNotNone(on)
        self.assertTrue(on.available)

    def test_03_chrome_and_brave_launch_and_browser_media_pause(self) -> None:
        ctx = build_context_bundle("launch", pressure={"level": "normal"})
        d_c = self.de.decide("open chrome", ctx, registry=self.reg)
        d_b = self.de.decide("launch brave", ctx, registry=self.reg)
        d_p = self.de.decide("pause movie in chrome", ctx, registry=self.reg)
        self.assertEqual(d_c.selected_action, "desktop.open_app")
        self.assertEqual(d_c.target_app, "chrome")
        self.assertEqual(d_b.selected_action, "desktop.open_app")
        self.assertEqual(d_b.target_app, "brave")
        self.assertEqual(d_p.selected_action, "desktop.media_control")
        self.assertNotEqual(d_p.selected_action, "browser.extract")

    def test_04_unsupported_brave_youtube_workflow_clarifies_honestly(self) -> None:
        ctx = build_context_bundle("brave me youtube kholo", open_apps=("Brave",), pressure={"level": "normal"})
        dec = self.de.decide("brave me youtube kholo", ctx, registry=self.reg)
        self.assertEqual(dec.selected_action, "ask_user")
        self.assertTrue(dec.needs_clarification)

    def test_05_explicit_approval_enforcement_preserved(self) -> None:
        pol_rev = evaluate_mode_policy(mode="review", action_or_skill="desktop.media_control", permission_tier="reversible_local", known=True)
        pol_auto = evaluate_mode_policy(mode="auto", action_or_skill="desktop.media_control", permission_tier="reversible_local", known=True)
        pol_send = evaluate_mode_policy(mode="auto", action_or_skill="email.send", permission_tier="external_comms", known=True)
        pol_shut = evaluate_mode_policy(mode="turbo", action_or_skill="system.shutdown", permission_tier="financial_destructive", known=True)
        self.assertTrue(pol_rev.requires_approval)
        self.assertFalse(pol_auto.requires_approval)
        self.assertTrue(pol_send.requires_approval)
        self.assertTrue(pol_shut.requires_approval)

    def test_06_live_validation_dry_run_allowlist_and_postcondition_proof(self) -> None:
        # Default dry-run executes ZERO actions and blocks forbidden tasks
        dry = run_live_validation(
            ["live_open_chrome", "email.send", "system.shutdown", "delete_all_files", "bypass_captcha"],
            pressure_override={"level": "normal", "allow_heavy_local": True, "reasons": []},
        )
        self.assertEqual(dry["mode"], "dry_run")
        self.assertEqual(dry["executed_count"], 0)
        self.assertEqual(len(dry["blocked"]), 4)

        # Unapproved live interaction stays awaiting_approval
        unap = run_live_validation(
            ["live_open_chrome"],
            dry_run=False,
            approved_ids=frozenset(),
            pressure_override={"level": "normal", "allow_heavy_local": True, "reasons": []},
            exec_adapter=lambda tid, sp: {"before": "a", "after": "b", "postcondition_verified": True},
        )
        self.assertEqual(unap["executed_count"], 0)
        self.assertEqual(unap["results"][0]["status"], "awaiting_approval")

        # Handler return ok=True WITHOUT before/after postcondition MUST stay unverified
        no_proof = run_live_validation(
            ["live_open_chrome"],
            dry_run=False,
            approved_ids={"live_open_chrome"},
            pressure_override={"level": "normal", "allow_heavy_local": True, "reasons": []},
            exec_adapter=lambda tid, sp: {"ok": True},
        )
        self.assertEqual(no_proof["verified_count"], 0)
        self.assertEqual(no_proof["results"][0]["status"], "unverified_postcondition")

        # With approval + before/after + postcondition_verified -> counted verified
        ok_live = run_live_validation(
            ["live_open_chrome"],
            dry_run=False,
            approved_ids={"live_open_chrome"},
            pressure_override={"level": "normal", "allow_heavy_local": True, "reasons": []},
            exec_adapter=lambda tid, sp: {"before": {"win": None}, "after": {"win": "Chrome"}, "postcondition_verified": True},
        )
        self.assertEqual(ok_live["verified_count"], 1)
        self.assertEqual(ok_live["results"][0]["status"], "verified")

    def test_07_resource_based_skipping_under_constrained_pressure(self) -> None:
        rep = run_live_validation(
            ["live_screenshot_local", "live_heavy_local_llm_probe"],
            dry_run=True,
            pressure_override={"level": "constrained", "allow_heavy_local": False, "reasons": ["low_commit:1096MB"], "active_model_procs": [{"name": "ollama.exe"}]},
        )
        self.assertTrue(rep["preflight"]["do_not_launch_models"])
        self.assertFalse(rep["preflight"]["allow_heavy"])
        by_id = {r["test_id"]: r for r in rep["results"]}
        self.assertEqual(by_id["live_screenshot_local"]["status"], "dry_run")
        self.assertEqual(by_id["live_heavy_local_llm_probe"]["status"], "skipped_constrained")
        self.assertIn("constrained", by_id["live_heavy_local_llm_probe"]["reason"])


if __name__ == "__main__":
    unittest.main()
