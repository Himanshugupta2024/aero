"""Regression suite for Aero 3.0 Phase 12 — Cognitive Core & Safe Self-Learning."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

from local_agent import dashboard
from local_agent.cognitive import (
    CognitiveCore,
    CognitiveMode,
    DecisionEngine,
    ReflectionEngine,
    build_context_bundle,
    resolve_cognitive_mode,
    select_tools,
)
from local_agent.context_state import ConversationContextManager
from local_agent.memory import MemoryStore
from local_agent.skill_registry import SkillSpec, build_default_registry


class TestCognitiveCorePhase12(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.mem = MemoryStore(path=self.root / "mem.sqlite")
        self.ctx_mgr = ConversationContextManager()
        self.trace_p = self.root / "cognitive_trace.jsonl"
        self.reg = build_default_registry()
        self.reg.register(
            SkillSpec(
                name="browser.youtube_brave",
                group="browser",
                description="Open YouTube video inside Brave browser window",
                input_schema={},
                output_schema={},
                permission_tier="readonly",
                requires_online=False,
                resource_class="light",
                timeout_s=10.0,
                idempotent=True,
                verifier="url_match",
                handler=lambda p, c: {"ok": True, "evidence": {"browser": "brave"}},
            )
        )
        self.reg.register(
            SkillSpec(
                name="media.spotify_play",
                group="desktop",
                description="Play music or playlist in Spotify",
                input_schema={},
                output_schema={},
                permission_tier="reversible_local",
                requires_online=False,
                resource_class="light",
                timeout_s=10.0,
                idempotent=True,
                verifier="result_ok",
                handler=lambda p, c: {"ok": True, "evidence": {"app": "spotify"}},
            )
        )
        self.reg.register(
            SkillSpec(
                name="data.heavy_analyze",
                group="data",
                description="Heavy local ML data analyze model",
                input_schema={},
                output_schema={},
                permission_tier="readonly",
                requires_online=False,
                resource_class="heavy",
                timeout_s=30.0,
                idempotent=True,
                verifier="result_ok",
                handler=lambda p, c: {"ok": True, "evidence": {"ok": 1}},
            )
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_01_target_app_binding_brave_over_chrome(self) -> None:
        ctx = build_context_bundle(
            "open youtube in brave",
            context_mgr=self.ctx_mgr,
            memory=self.mem,
            open_apps=("Google Chrome", "Brave Browser"),
            active_app_hint="",
            pressure={"level": "normal"},
        )
        dec = DecisionEngine().decide("open youtube in brave", ctx, registry=self.reg)
        self.assertEqual(dec.target_app, "brave")
        self.assertEqual(dec.selected_action, "browser.youtube_brave")
        self.assertIn(dec.confidence_band, {"high", "medium"})

    def test_02_contextual_continuity_spotify_play_only_music(self) -> None:
        self.ctx_mgr.create_task(
            task_type="app_session",
            user_intent="open spotify",
            entities={"last_app": "Spotify"},
        )
        ctx = build_context_bundle(
            "Play Only Music",
            context_mgr=self.ctx_mgr,
            memory=self.mem,
            pressure={"level": "normal"},
        )
        self.assertEqual(ctx.active_app, "spotify")
        dec = DecisionEngine().decide("Play Only Music", ctx, registry=self.reg)
        self.assertEqual(dec.target_app, "spotify")
        self.assertEqual(dec.selected_action, "media.spotify_play")

    def test_03_low_confidence_and_missing_slots_clarify_never_guess(self) -> None:
        ctx = build_context_bundle("find jobs", pressure={"level": "normal"})
        dec_jobs = DecisionEngine().decide("find jobs", ctx, registry=self.reg)
        self.assertTrue(dec_jobs.needs_clarification)
        self.assertEqual(dec_jobs.selected_action, "ask_user")
        self.assertEqual(dec_jobs.confidence_band, "low")

        dec_amb = DecisionEngine().decide("do it", ctx, registry=self.reg)
        self.assertTrue(dec_amb.needs_clarification)
        self.assertEqual(dec_amb.selected_action, "ask_user")

    def test_04_tool_selector_pressure_and_capability_unavailable(self) -> None:
        cands, unavail = select_tools(
            "heavy ml data analyze",
            registry=self.reg,
            pressure_level="critical",
        )
        self.assertTrue(cands)
        heavy_hit = next(c for c in cands if c.name == "data.heavy_analyze")
        self.assertFalse(heavy_hit.available)
        self.assertIn("paused_critical_pressure", heavy_hit.reasons)
        # Either another light tool is available (unavail == "") or none are available.
        self.assertIn(unavail, {"", "capability_temporarily_unavailable"})
        if unavail == "":
            self.assertTrue(cands[0].available)
            self.assertNotEqual(cands[0].resource_class, "heavy")

        none_cands, why = select_tools("zzqwxvj teleport mars", registry=self.reg)
        self.assertEqual(none_cands, [])
        self.assertEqual(why, "capability_unavailable")

    def test_05_shadow_mode_never_executes_and_on_mode_closed_loop_learns_pending_only(self) -> None:
        called: list[str] = []
        core_sh = CognitiveCore(memory=self.mem, registry=self.reg, context_mgr=self.ctx_mgr, trace_path=self.trace_p, mode="shadow")
        res_sh = core_sh.process_request(
            "open youtube in brave",
            pressure={"level": "normal"},
            execute_fn=lambda d, c: (called.append(d.selected_action), {"ok": True, "verified": True})[1],
        )
        self.assertEqual(res_sh["mode"], "shadow")
        self.assertEqual(called, [])
        self.assertTrue(self.trace_p.is_file())

        # ON mode: idempotent failure -> reflection -> sanitized pending proposal in learning queue
        core_on = CognitiveCore(memory=self.mem, registry=self.reg, context_mgr=self.ctx_mgr, trace_path=self.trace_p, mode="on")
        fake_tok = "sk-" + "1234567890abcdefghijklmnop"  # synthetic redaction fixture
        res_on = core_on.process_request(
            "open youtube in brave",
            pressure={"level": "normal"},
            execute_fn=lambda d, c: {"ok": False, "verified": False, "idempotent": True, "error": f"UIA control not found (com_timeout) {fake_tok}"},
        )
        self.assertEqual(res_on["post_reflection"].verdict, "failed")
        self.assertEqual(res_on["post_reflection"].recovery_action, "escalate_ocr")
        self.assertTrue(res_on["learning_proposal"]["ok"])
        self.assertEqual((res_on["learning_proposal"].get("item") or {}).get("status"), "pending")
        raw_trace = self.trace_p.read_text(encoding="utf-8")
        self.assertNotIn(fake_tok, raw_trace)

        # Uncertain non-idempotent side effect stays UNKNOWN (never auto-retries!)
        ref_u = ReflectionEngine().reflect_after(
            action="email.send",
            ok=False,
            verified=None,
            error_detail="timeout after send",
            idempotent=False,
            side_effect_attempted=True,
        )
        self.assertEqual(ref_u.verdict, "unknown")
        self.assertFalse(ref_u.can_auto_retry)
        self.assertEqual(ref_u.recovery_action, "stop_unknown")

    def test_06_sensitive_context_and_mode_env_flag(self) -> None:
        self.assertEqual(resolve_cognitive_mode("off"), CognitiveMode.OFF)
        self.assertEqual(resolve_cognitive_mode("on"), CognitiveMode.ON)
        self.assertEqual(resolve_cognitive_mode(""), CognitiveMode.SHADOW)
        # Sensitive foreground screen redacts title and escalates risk
        ctx = build_context_bundle("open youtube in brave", screen_title="HDFC NetBanking", screen_sensitive=True, pressure={"level": "normal"})
        self.assertEqual(ctx.foreground_title, "")
        self.assertTrue(ctx.foreground_sensitive)
        dec = DecisionEngine().decide("open youtube in brave", ctx, registry=self.reg)
        self.assertTrue(dec.requires_approval)

    def test_07_dashboard_exposes_cognitive_snapshot_and_learning_decide_route(self) -> None:
        from local_agent.learning import LearningEngine

        prop = LearningEngine(self.mem).propose_correction("open brv", "open brave", actor="test")
        self.assertTrue(prop["ok"])
        lid = str(prop["item_id"])

        srv, url, tok = dashboard.create_dashboard_server(port=0, memory=self.mem)
        base = url.split("/?")[0]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            req_st = urllib.request.Request(f"{base}/api/status", headers={"X-Aero-Token": tok})
            with urllib.request.urlopen(req_st, timeout=5) as resp:
                snap = json.loads(resp.read().decode("utf-8"))
            self.assertIn("cognitive", snap)
            self.assertIn("learning_queue", snap)
            self.assertTrue(any(it["item_id"] == lid for it in snap["learning_queue"]))

            req_ok = urllib.request.Request(
                f"{base}/api/learning/{lid}/approve",
                method="POST",
                data=b"{}",
                headers={"X-Aero-Token": tok, "Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req_ok, timeout=5) as resp:
                out = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(out["ok"])
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
