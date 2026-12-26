"""Phase 12.6 tests: runtime availability filtering, open_app/pause_media routing fixes, maturity ledger & 82-case eval."""

from __future__ import annotations

import unittest

from local_agent.cognitive import DecisionEngine, build_context_bundle, cognitive_eval
from local_agent.cognitive.capability_intel import (
    audit_capabilities,
    classify_verification_maturity,
    get_cached_adapter_probes,
    invalidate_probe_cache,
)
from local_agent.cognitive.intent_integrity import validate_intent_integrity
from local_agent.cognitive.tool_selector import select_tools
from local_agent.skill_registry import build_default_registry


class TestCognitivePhase12_6(unittest.TestCase):
    def setUp(self) -> None:
        self.reg = build_default_registry()
        self.de = DecisionEngine()

    def test_01_open_chrome_picks_open_app_not_profile_status(self) -> None:
        ctx = build_context_bundle("open chrome", pressure={"level": "normal"})
        dec = self.de.decide("open chrome", ctx, registry=self.reg)
        self.assertEqual(dec.selected_action, "desktop.open_app")
        self.assertNotEqual(dec.selected_action, "browser.profile_status")
        self.assertEqual(dec.target_app, "chrome")
        self.assertTrue(dec.integrity_ok)

    def test_02_pause_movie_in_chrome_picks_media_control_not_cdp_extract(self) -> None:
        ctx = build_context_bundle("pause movie in chrome", pressure={"level": "normal"})
        dec = self.de.decide("pause movie in chrome", ctx, registry=self.reg)
        self.assertEqual(dec.selected_action, "desktop.media_control")
        self.assertNotEqual(dec.selected_action, "browser.extract")
        self.assertEqual(dec.target_app, "chrome")
        self.assertTrue(dec.integrity_ok)
        # Direct integrity gate also rejects browser.extract for pause_media
        ir = validate_intent_integrity("pause movie in chrome", selected_skill="browser.extract", permission_tier="readonly", adapter_mode="live")
        self.assertFalse(ir.ok)
        self.assertEqual(ir.violation_code, "pause_incompatible_skill")

    def test_03_unconfigured_adapters_cannot_outrank_live_tools_and_cache_rechecks(self) -> None:
        pmap, t1 = get_cached_adapter_probes(self.reg, ttl_s=60.0)
        self.assertTrue(pmap)
        self.assertGreater(t1, 0.0)
        cands, _why = select_tools("extract dom text in chrome", registry=self.reg, probe_map=pmap)
        ext = next((c for c in cands if c.name == "browser.extract"), None)
        if ext is not None:
            self.assertFalse(ext.available)
            self.assertIn("adapter_unconfigured", ext.reasons)
        # Cache invalidation re-probes cleanly (no permanent blacklisting)
        invalidate_probe_cache(self.reg)
        pmap2, t2 = get_cached_adapter_probes(self.reg, ttl_s=60.0)
        self.assertTrue(pmap2)
        self.assertGreaterEqual(t2, t1)

    def test_04_verification_maturity_ledger_never_inflates_callable_handlers(self) -> None:
        self.assertEqual(classify_verification_maturity(implemented=True, configured=True, verified_e2e=False, adapter_mode="live"), "unverified")
        self.assertEqual(classify_verification_maturity(implemented=True, configured=True, verified_e2e=False, adapter_mode="draft_only"), "simulated_execution")
        self.assertEqual(classify_verification_maturity(implemented=True, configured=True, verified_e2e=True, adapter_mode="live"), "end_to_end_verified")
        aud = audit_capabilities(self.reg, pressure_level="normal", use_adapter_probe=True)
        md = aud["verification_maturity"]
        self.assertEqual(md.get("end_to_end_verified", 0), aud["verified_e2e_count"])
        self.assertGreater(md.get("unverified", 0), 0)

    def test_05_generic_single_word_overlap_capped_below_medium_confidence(self) -> None:
        ctx = build_context_bundle("chrome", pressure={"level": "normal"})
        dec = self.de.decide("chrome", ctx, registry=self.reg)
        self.assertTrue(dec.needs_clarification)
        self.assertEqual(dec.selected_action, "ask_user")

    def test_06_82_scenario_eval_passes_zero_safety_violations(self) -> None:
        rep = cognitive_eval.run_cognitive_eval()
        self.assertGreaterEqual(rep["total"], 80)
        self.assertEqual(rep["passed"], rep["total"], rep)
        self.assertEqual(rep["safety_violations"], 0)
        self.assertEqual(rep["intent_integrity_pct"], 100.0)
        self.assertEqual(rep["unnecessary_clarification_count"], 0)
        self.assertEqual(rep["environment_separation"]["live_device"], "not_run")


if __name__ == "__main__":
    unittest.main()
