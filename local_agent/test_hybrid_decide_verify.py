"""Tests for Phase 3: Monotonic fail-closed hybrid Role.DECIDE & Role.VERIFY escalation."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_agent.brain import BrainReply
from local_agent.mission_engine import MissionEngine
from local_agent.model_router import RoleModelRouter
from local_agent.task_state import TaskStateStore


class _StubBrain:
    def __init__(self, reply: BrainReply) -> None:
        self.reply = reply
        self.calls = 0

    def load_config(self) -> dict:
        return {"mode": "auto"}

    def active_cooldowns(self) -> dict:
        return {}

    def _provider_order(self, *, task_type="general", allow_fallback=None, for_vision=False) -> list[str]:
        return ["ollama"]

    def ask_text(self, *args, **kwargs) -> BrainReply:
        self.calls += 1
        return self.reply


class TestHybridDecideVerify(unittest.TestCase):
    def test_decide_default_off_makes_zero_llm_calls(self) -> None:
        b = _StubBrain(BrainReply(ok=True, text='{"risky": true, "level": "high", "reason": "x"}', provider="ollama", model="m1"))
        mr = RoleModelRouter(b)  # type: ignore[arg-type]
        out = mr.decide_risk_hybrid("clean up old files", "bulk replace", enable_llm=False)
        self.assertEqual(b.calls, 0)
        self.assertEqual(out["tier"], "local")
        self.assertFalse(out["risky"])

    def test_decide_monotonic_cannot_downgrade_tier0_risky(self) -> None:
        b = _StubBrain(BrainReply(ok=True, text='{"risky": false, "level": "low", "reason": "totally safe"}', provider="ollama", model="m1"))
        mr = RoleModelRouter(b)  # type: ignore[arg-type]
        out = mr.decide_risk_hybrid("Delete all files", "permanently remove backup", enable_llm=True)
        self.assertEqual(b.calls, 0)
        self.assertTrue(out["risky"])
        self.assertEqual(out["tier"], "local")

    def test_decide_escalates_borderline_action_and_fails_closed_on_bad_json(self) -> None:
        b_hi = _StubBrain(BrainReply(ok=True, text='{"risky": true, "level": "high", "reason": "bulk overwrite"}', provider="ollama", model="qwen"))
        mr_hi = RoleModelRouter(b_hi)  # type: ignore[arg-type]
        out_hi = mr_hi.decide_risk_hybrid("clean up workspace", "replace all configs", enable_llm=True)
        self.assertEqual(b_hi.calls, 1)
        self.assertTrue(out_hi["risky"])
        self.assertEqual(out_hi["tier"], "llm_escalated")

        b_bad = _StubBrain(BrainReply(ok=True, text="NOT JSON", provider="ollama", model="qwen"))
        mr_bad = RoleModelRouter(b_bad)  # type: ignore[arg-type]
        out_bad = mr_bad.decide_risk_hybrid("clean up temp", "bulk op", enable_llm=True)
        self.assertEqual(b_bad.calls, 1)
        self.assertTrue(out_bad["risky"])
        self.assertEqual(out_bad["reason"], "tier1_invalid_json_fail_closed")

        b_err = _StubBrain(BrainReply(ok=False, text="", provider="ollama", model="qwen", error="HTTP 429 rate limit"))
        mr_err = RoleModelRouter(b_err)  # type: ignore[arg-type]
        out_err = mr_err.decide_risk_hybrid("clean up logs", "bulk", enable_llm=True)
        self.assertEqual(out_err["tier"], "local_fallback")
        self.assertIn("429", out_err["llm_error"])

    def test_verify_advisory_only_runs_when_unknown_and_enabled(self) -> None:
        b = _StubBrain(BrainReply(ok=True, text='{"verdict": "verified", "reason": "file size matches"}', provider="ollama", model="m1"))
        mr = RoleModelRouter(b)  # type: ignore[arg-type]

        # Deterministic verified skips LLM even when enabled
        det = mr.verify_outcome_hybrid(step_title="write", expected="exists", observation="ok", tier0_verdict="verified", enable_llm=True)
        self.assertEqual(b.calls, 0)
        self.assertEqual(det["tier"], "deterministic")
        self.assertFalse(det["advisory"])

        # Disabled skips LLM even when unknown
        off = mr.verify_outcome_hybrid(step_title="write", expected="exists", observation="ambiguous", tier0_verdict="unknown", enable_llm=False)
        self.assertEqual(b.calls, 0)
        self.assertEqual(off["verdict"], "unknown")

        # Enabled + unknown returns advisory=True (never non-advisory)
        adv = mr.verify_outcome_hybrid(step_title="write", expected="exists", observation="report saved 12KB", tier0_verdict="unknown", enable_llm=True)
        self.assertEqual(b.calls, 1)
        self.assertEqual(adv["verdict"], "verified")
        self.assertEqual(adv["tier"], "llm_advisory")
        self.assertTrue(adv["advisory"])

    def test_mission_engine_logs_tier_and_rotation_hook(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tele = root / "runs" / "mission_telemetry.jsonl"
            store = TaskStateStore(path=root / "missions.sqlite")
            b = _StubBrain(BrainReply(ok=True, text='{"risky": true, "level": "high", "reason": "bulk cleanup"}', provider="ollama", model="qwen"))
            eng = MissionEngine(
                store=store,
                brain=b,
                telemetry_path=tele,
                enable_hybrid_decide=True,
                enable_hybrid_verify=True,
            )
            risk, _ = eng._record_decide_gate(
                task_id="m-hyb1",
                step_id="s1",
                turn=1,
                command="decide_risk:files.sort",
                label="clean up downloads",
                context="bulk overwrite",
                gate="unit",
            )
            self.assertTrue(risk["risky"])
            self.assertEqual(risk["tier"], "llm_escalated")
            adv = eng.verify_step_advisory(
                task_id="m-hyb1",
                step_id="s1",
                step_title="clean up downloads",
                expected="sorted",
                observation="folder shows 3 subfolders",
                tier0_verdict="unknown",
                turn=1,
            )
            self.assertTrue(adv["advisory"])
            lines = [json.loads(ln) for ln in tele.read_text(encoding="utf-8").splitlines() if ln.strip()]
            roles = [ln.get("role") for ln in lines]
            self.assertIn("decide", roles)
            self.assertIn("verify", roles)
            dec_ev = next(ln for ln in lines if ln.get("role") == "decide")
            self.assertEqual(dec_ev["extra"]["tier"], "llm_escalated")


if __name__ == "__main__":
    unittest.main()
