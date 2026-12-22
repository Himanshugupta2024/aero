"""WP-12 tests: Role.DECIDE gating, SessionClock/ActionTiming telemetry, on_llm_timing chaining, redaction, and AERO_HOME isolation."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from aero_core.clock import CLOCKS
from aero_core.telemetry import iter_run
from local_agent import brain as brain_mod
from local_agent.artifact_store import ArtifactStore
from local_agent.brain import AeroBrain
from local_agent.mission_engine import MissionEngine
from local_agent.skill_registry import SkillRegistry, SkillSpec
from local_agent.task_state import TaskStateStore


class _NoTimingAttrBrain:
    """Stub brain lacking both on_llm_timing and _on_llm_timing."""

    __slots__ = ("_responses", "calls")

    def __init__(self, responses: list[dict | None]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def ask_json(self, _prompt: str, **_kw):
        self.calls += 1
        if not self._responses:
            return {"decision": "ask_user", "question": "done"}, "stub"
        return self._responses.pop(0), "stub:local-model"


class _PublicTimingBrain:
    """Fake brain exposing a public on_llm_timing attribute (no _on_llm_timing)."""

    def __init__(self, responses: list[dict | None], on_llm_timing=None) -> None:
        self._responses = list(responses)
        self.on_llm_timing = on_llm_timing

    def ask_json(self, _prompt: str, **_kw):
        if callable(self.on_llm_timing):
            self.on_llm_timing(
                {
                    "provider": "groq",
                    "model": "qwen/qwen3.8-27b",
                    "status_code": 200,
                    "error_cat": "",
                    "transport_ms": 42.5,
                    "inference_ms": 17.2,
                }
            )
        if not self._responses:
            return {"decision": "ask_user", "question": "done"}, "groq:qwen/qwen3.8-27b"
        return self._responses.pop(0), "groq:qwen/qwen3.8-27b"


def _make_registry() -> SkillRegistry:
    reg = SkillRegistry()
    reg.register(
        SkillSpec(
            "files.list",
            "files",
            "List files",
            {"path": "str"},
            {"ok": "bool"},
            "readonly",
            False,
            "light",
            5.0,
            True,
            "result_ok",
            lambda _p, _c: {"ok": True, "items": [], "count": 0, "summary": "listed"},
        )
    )
    reg.register(
        SkillSpec(
            "ui.click_btn",
            "desktop",
            "Click button",
            {"label": "str"},
            {"ok": "bool"},
            "reversible_local",
            False,
            "light",
            5.0,
            False,
            "result_ok",
            lambda p, _c: {"ok": True, "summary": f"clicked {p.get('label')}"},
        )
    )
    reg.register(
        SkillSpec(
            "files.rename",
            "files",
            "Rename file",
            {"src": "str", "new_name": "str"},
            {"ok": "bool"},
            "reversible_local",
            False,
            "light",
            5.0,
            False,
            "result_ok",
            lambda _p, _c: {"ok": True, "summary": "renamed"},
        )
    )
    return reg


class TestSplitDeciderTelemetry(unittest.TestCase):
    def _make_engine(
        self,
        root: Path,
        *,
        brain=None,
        registry: SkillRegistry | None = None,
        telemetry_path: Path | None = None,
    ) -> MissionEngine:
        db = root / "missions.sqlite"
        store = TaskStateStore(path=db)
        arts = ArtifactStore(db_path=db, artifacts_dir=root / "arts")
        return MissionEngine(
            store=store,
            registry=registry or _make_registry(),
            artifact_store=arts,
            brain=brain,
            telemetry_path=telemetry_path,
        )

    def test_aero_home_default_and_explicit_override_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            aero_home = root / "aero_home"
            custom_path = root / "custom" / "tele.jsonl"
            brain = _NoTimingAttrBrain(
                [
                    {"decision": "call", "skill": "files.list", "params": {"path": "docs"}, "reason": "scan"},
                    {"decision": "done", "summary": "done"},
                ]
            )
            with mock.patch.dict(os.environ, {"AERO_HOME": str(aero_home)}):
                eng_default = self._make_engine(root / "d1", brain=brain)
                expected_default = aero_home / "runs" / "mission_telemetry.jsonl"
                self.assertEqual(eng_default.telemetry_path, expected_default)
                res = eng_default.run_agentic("list docs")
                self.assertTrue(res["ok"])
                self.assertTrue(expected_default.exists())
                events = list(iter_run(expected_default))
                self.assertGreaterEqual(len(events), 4)

                eng_override = self._make_engine(
                    root / "d2",
                    brain=_NoTimingAttrBrain(
                        [
                            {"decision": "call", "skill": "files.list", "params": {"path": "docs"}, "reason": "scan"},
                            {"decision": "done", "summary": "done"},
                        ]
                    ),
                    telemetry_path=custom_path,
                )
                self.assertEqual(eng_override.telemetry_path, custom_path)
                before_sz = expected_default.stat().st_size
                res2 = eng_override.run_agentic("list docs")
                self.assertTrue(res2["ok"])
                self.assertTrue(custom_path.exists())
                self.assertEqual(expected_default.stat().st_size, before_sz)

    def test_iter_run_schema_all_six_clocks_and_role_decide_ordering(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tele_path = root / "runs" / "mission.jsonl"
            brain = _NoTimingAttrBrain(
                [
                    {
                        "steps": [
                            {
                                "step_id": "s1",
                                "title": "List docs",
                                "skill": "files.list",
                                "params": {"path": "docs"},
                                "depends_on": [],
                            }
                        ]
                    }
                ]
            )
            eng = self._make_engine(root, brain=brain, telemetry_path=tele_path)
            planned = eng.create_and_plan("organize my mystery workspace", use_llm=True)
            self.assertEqual(planned["status"], "VALIDATION")

            events = list(iter_run(tele_path))
            self.assertGreaterEqual(len(events), 2)
            for ev in events:
                self.assertEqual(ev["type"], "timing")
                for req in ("task_id", "step_id", "role", "provider", "model", "error_cat", "clocks"):
                    self.assertIn(req, ev)
                for ck in CLOCKS:
                    self.assertIn(ck, ev["clocks"])

            # Role.DECIDE gate must precede Role.BRAIN call in _llm_plan_steps.
            roles = [ev["role"] for ev in events]
            self.assertEqual(roles[:2], ["decide", "brain"])
            self.assertEqual(events[0]["extra"]["gate"], "plan_steps")
            self.assertIn("imperative", events[0]["extra"])
            self.assertEqual(events[0]["task_id"], planned["task_id"])
            self.assertEqual(events[1]["provider"], "stub")
            self.assertEqual(events[1]["model"], "local-model")

    def test_on_llm_timing_chaining_real_aerobrain_and_public_attr(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tele_real = root / "real.jsonl"
            user_events: list[dict] = []

            cfg = root / "brain.json"
            cfg.write_text(json.dumps({"mode": "auto", "groq_model": "qwen/qwen3.8-27b"}), encoding="utf-8")
            real_brain = AeroBrain(
                env_path=root / ".env",
                config_path=cfg,
                environ={"GROQ_API_KEY": "gsk_" + "1234567890abcdefghijklmn"},
                mode="auto",
                on_llm_timing=lambda ev: user_events.append(dict(ev)),
            )
            eng_real = self._make_engine(root / "e1", brain=real_brain, telemetry_path=tele_real)

            def _fake_post(_url, _hdrs, _payload, **_kw):
                return (
                    200,
                    {
                        "choices": [{"message": {"content": '{"steps":[{"step_id":"s1","title":"List","skill":"files.list","params":{"path":"docs"},"depends_on":[]}]}'}}],
                        "usage": {"total_time": 0.15},
                    },
                    "",
                )

            with (
                mock.patch.object(real_brain, "_provider_order", return_value=["groq"]),
                mock.patch.object(brain_mod, "_http_post_json", side_effect=_fake_post),
            ):
                planned = eng_real.create_and_plan("map out my workspace files", use_llm=True)

            self.assertEqual(planned["status"], "VALIDATION")
            self.assertEqual(len(user_events), 1)
            self.assertEqual(user_events[0]["provider"], "groq")

            real_evs = list(iter_run(tele_real))
            http_evs = [e for e in real_evs if e.get("command") == "llm_http"]
            self.assertEqual(len(http_evs), 1)
            hev = http_evs[0]
            self.assertEqual(hev["task_id"], planned["task_id"])
            self.assertEqual(hev["step_id"], "plan")
            self.assertEqual(hev["role"], "brain")
            self.assertEqual(hev["provider"], "groq")
            self.assertEqual(hev["model"], "qwen/qwen3.8-27b")
            self.assertEqual(hev["error_cat"], "")
            self.assertEqual(hev["extra"]["status_code"], 200)
            self.assertAlmostEqual(hev["clocks"]["inference"], 150.0, places=0)
            for ck in CLOCKS:
                self.assertIn(ck, hev["clocks"])

            # Public on_llm_timing attribute chaining (fake brain without _on_llm_timing).
            pub_events: list[dict] = []
            pub_brain = _PublicTimingBrain(
                [{"decision": "done", "summary": "ok"}, {"decision": "call", "skill": "files.list", "params": {"path": "docs"}, "reason": "r"}, {"decision": "done", "summary": "ok"}],
                on_llm_timing=lambda ev: pub_events.append(dict(ev)),
            )
            tele_pub = root / "pub.jsonl"
            eng_pub = self._make_engine(root / "e2", brain=pub_brain, telemetry_path=tele_pub)
            eng_pub.run_agentic("list docs")
            self.assertGreaterEqual(len(pub_events), 1)
            pub_http = [e for e in iter_run(tele_pub) if e.get("command") == "llm_http"]
            self.assertEqual(len(pub_http), len(pub_events))
            self.assertAlmostEqual(pub_http[0]["clocks"]["transport"], 42.5, places=1)
            self.assertAlmostEqual(pub_http[0]["clocks"]["inference"], 17.2, places=1)

            # Slotted stub lacking timing attrs works safely.
            slotted = SimpleNamespace(
                ask_json=lambda _p, **_kw: ({"decision": "ask_user", "question": "clarify"}, "ns:model")
            )
            eng_ns = self._make_engine(root / "e3", brain=slotted, telemetry_path=root / "ns.jsonl")
            out_ns = eng_ns.run_agentic("ambiguous task")
            self.assertEqual(out_ns["status"], "WAITING_APPROVAL")
            self.assertFalse(hasattr(slotted, "on_llm_timing"))
            self.assertFalse(hasattr(slotted, "_on_llm_timing"))

    def test_decide_risk_escalates_homoglyph_and_preserves_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tele_path = root / "risk.jsonl"
            executed = [0]
            reg = _make_registry()
            reg.register(
                SkillSpec(
                    "ui.tap_action",
                    "desktop",
                    "Tap action",
                    {"label": "str"},
                    {"ok": "bool"},
                    "reversible_local",
                    False,
                    "light",
                    5.0,
                    False,
                    "result_ok",
                    lambda _p, _c: (executed.__setitem__(0, executed[0] + 1), {"ok": True})[1],
                )
            )
            brain = _NoTimingAttrBrain(
                [
                    {"decision": "call", "skill": "ui.tap_action", "params": {"label": "Ѕеnd"}, "reason": "tap"},
                ]
            )
            eng = self._make_engine(root / "r1", brain=brain, registry=reg, telemetry_path=tele_path)
            out = eng.run_agentic("click button on dialog")
            self.assertEqual(out["status"], "WAITING_APPROVAL")
            self.assertEqual(executed[0], 0)
            decide_evs = [e for e in iter_run(tele_path) if e["role"] == "decide" and e["extra"].get("gate") == "run_candidate"]
            self.assertEqual(len(decide_evs), 1)
            self.assertTrue(decide_evs[0]["extra"]["risky"])
            self.assertEqual(decide_evs[0]["extra"]["reason_code"], "risky_button_label")

            # Negated read-only goal still runs files.list and still blocks files.rename via _check_goal_mutation_guard.
            brain_ro = _NoTimingAttrBrain(
                [
                    {"decision": "call", "skill": "files.list", "params": {"path": "docs"}, "reason": "inspect"},
                    {"decision": "call", "skill": "files.rename", "params": {"src": "a.txt", "new_name": "b.txt"}, "reason": "bad"},
                    {"decision": "done", "summary": "done"},
                ]
            )
            eng_ro = self._make_engine(root / "r2", brain=brain_ro, registry=reg, telemetry_path=root / "ro.jsonl")
            out_ro = eng_ro.run_agentic("list files without deleting or renaming anything")
            self.assertTrue(out_ro["ok"])
            self.assertTrue(any(d.get("status") == "readonly_blocked" for d in out_ro["decision_history"]))

    def test_zero_secret_prompt_ocr_audio_leakage_in_telemetry(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tele_path = root / "scrub.jsonl"
            secrets = (
                "sk-secret1234567890abcdef",  # secret-scan: allow
                "gsk_secret1234567890abcdef",  # secret-scan: allow
                "AIzaSySecretKey123456789012345678",  # secret-scan: allow
                "TOP_SECRET_PROMPT_XYZ",
                "OCR_RAW_CONTENT_MARKER",
                "AUDIO_TRANSCRIPT_MARKER",
            )

            class _LeakyBrain:
                def ask_json(self, _prompt: str, **_kw):
                    return (
                        {"decision": "call", "skill": "files.list", "params": {"path": "OCR_RAW_CONTENT_MARKER"}, "reason": "TOP_SECRET_PROMPT_XYZ sk-secret1234567890abcdef"},  # secret-scan: allow
                        "groq:gsk_secret1234567890abcdef",  # secret-scan: allow
                    )

            eng = self._make_engine(root, brain=_LeakyBrain(), telemetry_path=tele_path)
            goal = "list docs TOP_SECRET_PROMPT_XYZ AUDIO_TRANSCRIPT_MARKER AIzaSySecretKey123456789012345678"  # secret-scan: allow
            eng.run_agentic(goal, budget=mock.MagicMock(check=lambda **_k: (True, ""), llm_calls_used=0, steps_used=0, remaining_s=lambda: 10.0))

            raw_jsonl = tele_path.read_text(encoding="utf-8")
            self.assertTrue(raw_jsonl.strip())
            for marker in secrets:
                self.assertNotIn(marker, raw_jsonl, f"Leaked {marker} into telemetry JSONL")
            # Ensure every record parses cleanly via iter_run.
            evs = list(iter_run(tele_path))
            self.assertGreaterEqual(len(evs), 3)
            self.assertTrue(any("***" in str(e.get("model") or "") for e in evs))


if __name__ == "__main__":
    unittest.main()
