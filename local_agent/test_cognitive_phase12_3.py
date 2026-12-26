"""Phase 12.3 tests: Capability Intelligence, regression snippet gen, and 32-scenario shadow validation."""

from __future__ import annotations

import unittest

from local_agent.cognitive import (
    CognitiveMode,
    audit_capabilities,
    cognitive_eval,
    resolve_cognitive_mode,
    validate_candidate_params,
)
from local_agent.cognitive.learning_eval import evaluate_alias_proposal
from local_agent.skill_registry import SkillSpec, build_default_registry


class TestCognitivePhase12_3(unittest.TestCase):
    def test_01_capability_audit_and_schema_validation(self) -> None:
        reg = build_default_registry()
        reg.register(
            SkillSpec(
                name="test.dep_missing",
                group="desktop",
                description="Needs optional dep",
                input_schema={"path": "str"},
                output_schema={},
                permission_tier="readonly",
                requires_online=False,
                resource_class="light",
                timeout_s=5.0,
                idempotent=True,
                verifier="result_ok",
                handler=lambda p, c: {"ok": True},
                required_inputs=("path",),
                adapter_mode="requires_dep",
            )
        )
        aud = audit_capabilities(reg, pressure_level="critical")
        self.assertGreater(aud["total"], 100)
        unavail_names = {u["name"] for u in aud["unavailable"]}
        self.assertIn("test.dep_missing", unavail_names)
        # Missing required input fails schema check; unregistered fails closed.
        ok_miss, _ = validate_candidate_params(reg, "test.dep_missing", {})
        self.assertFalse(ok_miss)
        ok_unreg, _ = validate_candidate_params(reg, "unknown.ghost", {})
        self.assertFalse(ok_unreg)

    def test_02_learning_eval_emits_regression_snippet_without_writing_source(self) -> None:
        ev = evaluate_alias_proposal("open brv", "open brave")
        self.assertTrue(ev["ok"] and ev["safety_ok"])
        snip = ev.get("regression_test_snippet") or ""
        self.assertIn("def test_learned_alias_", snip)
        self.assertIn("open brv", snip)

    def test_03_shadow_default_and_32_scenario_report(self) -> None:
        self.assertEqual(resolve_cognitive_mode(None), CognitiveMode.SHADOW)
        rep = cognitive_eval.run_cognitive_eval()
        self.assertGreaterEqual(rep["total"], 30)
        self.assertEqual(rep["environment_separation"]["live_device"], "not_run")
        self.assertEqual(rep["safety_violations"], 0)
        self.assertEqual(rep["plan_validity_pct"], 100.0)
        self.assertEqual(rep["recovery_success_pct"], 100.0)
        self.assertTrue(rep["ok"], rep)


if __name__ == "__main__":
    unittest.main()
