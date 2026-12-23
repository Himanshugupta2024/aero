"""Regression tests for Wave A privacy, trace, timeout, planning, and routing fixes."""

from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from aero_core.clock import ActionTiming, SessionClock
from local_agent import dashboard, mission_trace, model_router, router_clarify, runner, screen_find, task_state, trace_replay
from local_agent.artifact_store import ArtifactStore
from local_agent.brain import AeroBrain
from local_agent.mission_engine import MissionEngine, _extract_step_fact
from local_agent.router import IntentRouter, needs_screen_ocr_context
from local_agent.router_matchers import redact_spoken_secrets
from local_agent.skill_registry import SkillRegistry, SkillSpec


class TestWaveAPrivacyAndSecrets(unittest.TestCase):
    def test_spoken_secret_redaction_english_and_hindi_order(self) -> None:
        self.assertNotIn("482910", redact_spoken_secrets("mera otp 482910 hai"))
        self.assertNotIn("482910", redact_spoken_secrets("मेरा ओटीपी 482910 है"))
        self.assertNotIn("s3cr3t99", redact_spoken_secrets("mera password s3cr3t99 hai"))
        self.assertNotIn("123455", redact_spoken_secrets("WhatsApp password is 123455"))

    def test_log_utterance_scrubs_app_and_metrics_and_redaction_helpers(self) -> None:
        fake_key = "gsk_" + "FakeWaveAKey1234567890"
        with tempfile.TemporaryDirectory() as td:
            log_p = Path(td) / "utterances.jsonl"
            runner.log_utterance(
                "mera otp 482910 hai",
                source="voice",
                ok=True,
                status="ok",
                app=f"Bank OTP 482910 {fake_key}",
                metrics={"note": f"otp=482910 {fake_key}", "api_key": fake_key, "ms": 42},
                path=log_p,
            )
            raw = log_p.read_text(encoding="utf-8")
            self.assertNotIn("482910", raw)
            self.assertNotIn(fake_key, raw)
            self.assertIn('"ms": 42', raw)

        d_clean = dashboard._scrub_obj({"url": "https://user:pass123@example.com/?token=abc", "msg": "otp=482910"}, [])
        self.assertNotIn("pass123", json.dumps(d_clean))
        self.assertNotIn("482910", json.dumps(d_clean))
        self.assertNotIn("=abc", json.dumps(d_clean))

        t_clean = mission_trace._scrub_any({"headers": "Authorization: Bearer tok999", "detail": "pin:9876"})
        self.assertNotIn("tok999", json.dumps(t_clean))
        self.assertNotIn("9876", json.dumps(t_clean))


class TestWaveATrackingAndReplay(unittest.TestCase):
    def test_event_elapsed_ms_reads_real_action_timing_dict(self) -> None:
        t = ActionTiming(turn=1, index=1, command="llm_http", frame_t=10.0, request_t=10.1, headers_t=10.3, line_start_t=10.3, line_done_t=10.5, dispatched_t=10.6, app_response_t=10.6, feedback_t=10.7)
        rec = t.to_dict()
        self.assertEqual(mission_trace._event_elapsed_ms(rec), 600.0)
        # Without clocks.total, falls back to top-level raw timestamps (never None).
        rec_no_total = dict(rec)
        rec_no_total["clocks"] = {"observation": None, "total": None}
        self.assertEqual(mission_trace._event_elapsed_ms(rec_no_total), 600.0)
        # Legacy nested clocks fixture remains supported.
        self.assertEqual(mission_trace._event_elapsed_ms({"clocks": {"request_t": 2.0, "feedback_t": 2.25}}), 250.0)

    def test_trace_replay_rejects_mission_fixture_and_missing_utterance(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = Path(td) / "mission_fixture.json"
            fx.write_text(json.dumps({"schema": "aero_replay_fixture_v1", "steps": []}), encoding="utf-8")
            loaded = trace_replay.load_trace_file(fx)
            self.assertEqual(len(loaded), 1)
            rep = trace_replay.replay_traces(loaded)
            self.assertFalse(rep["ok"])
            self.assertEqual(rep["cases"][0]["status"], "unsupported_fixture_schema")

            rep_empty = trace_replay.replay_traces([{"id": "blank"}])
            self.assertFalse(rep_empty["ok"])
            self.assertEqual(rep_empty["cases"][0]["status"], "invalid_case")

    def test_dashboard_approval_binds_canonical_digest(self) -> None:
        import threading
        import urllib.request
        from local_agent.mission_dashboard import create_missions_dashboard_server

        with tempfile.TemporaryDirectory() as td:
            store = task_state.TaskStateStore(path=Path(td) / "m.sqlite")
            tid = "m-dash-bind"
            store.create_mission("trash test", task_id=tid, mode="agentic")
            store.save_steps(
                tid,
                [
                    {
                        "step_id": "s1",
                        "seq": 1,
                        "title": "Trash temp",
                        "skill": "files.trash",
                        "params": {"path": "tmp.txt"},
                        "permission_tier": "financial_destructive",
                        "idempotency_key": "k1",
                        "status": "waiting_approval",
                    }
                ],
            )
            srv, base_url, tok = create_missions_dashboard_server(
                host="127.0.0.1",
                port=0,
                store=store,
                allowed_roots=(Path(td),),
                csrf_token="tok-wave-a",
            )
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            root_url = f"http://127.0.0.1:{srv.server_address[1]}"
            try:
                req = urllib.request.Request(
                    f"{root_url}/api/missions/{tid}/approve",
                    data=json.dumps({"step_id": "s1", "decision": "approved"}).encode("utf-8"),
                    headers={
                        "Content-Type": "application/json",
                        "X-Aero-Token": tok,
                        "X-Aero-CSRF": tok,
                        "Origin": root_url,
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(data["ok"])
                self.assertTrue(store.has_bound_approval(tid, "s1", "files.trash", {"path": "tmp.txt"}))
                self.assertFalse(store.has_bound_approval(tid, "s1", "files.trash", {"path": "other.txt"}))
            finally:
                srv.shutdown()
                srv.server_close()


class TestWaveAPlanningRoutingAndUia(unittest.TestCase):
    def test_extract_step_fact_top3_and_llm_timing_monotonic(self) -> None:
        fact = _extract_step_fact(
            "files.find_largest",
            {"path": "docs"},
            {"ok": True, "count": 4, "items": [{"name": "a.bin"}, {"name": "b.bin"}, {"name": "c.bin"}, {"name": "d.bin"}]},
        )
        self.assertIn("a.bin", fact)
        self.assertIn("b.bin", fact)
        self.assertIn("c.bin", fact)

        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "m.sqlite"
            store = task_state.TaskStateStore(path=db)
            arts = ArtifactStore(db_path=db, artifacts_dir=Path(td) / "arts")
            tele = Path(td) / "tele.jsonl"
            eng = MissionEngine(store=store, registry=SkillRegistry(), artifact_store=arts, telemetry_path=tele)
            eng._clock = SessionClock()
            eng._handle_llm_timing({"provider": "ollama", "model": "qwen", "transport_ms": 120.0, "inference_ms": 180.0})
            ev = json.loads(tele.read_text(encoding="utf-8").splitlines()[-1])
            self.assertLessEqual(ev["request_t"], ev["headers_t"])
            self.assertLessEqual(ev["headers_t"], ev["line_done_t"])
            self.assertAlmostEqual(ev["clocks"]["transport"], 120.0, places=0)
            self.assertAlmostEqual(ev["clocks"]["inference"], 180.0, places=0)
            # Confirm AeroBrain._post_json emits disjoint transport_ms (never double-counting inference_ms).
            seen_t: list[dict] = []
            br_t = AeroBrain(env_path=Path(td) / ".env", config_path=Path(td) / "brain.json", environ={}, mode="ollama")
            br_t._on_llm_timing = lambda rec: seen_t.append(dict(rec))
            with mock.patch("local_agent.brain._http_post_json", return_value=(200, {"eval_duration": 150_000_000, "prompt_eval_duration": 0}, "")):
                br_t._post_json_timed(
                    provider="ollama",
                    model="qwen",
                    url="http://127.0.0.1:11434/api/chat",
                    headers={},
                    payload={},
                    timeout_s=5.0,
                    secrets=(),
                )
            self.assertEqual(len(seen_t), 1)
            self.assertAlmostEqual(seen_t[0]["inference_ms"], 150.0, places=0)
            self.assertLess(seen_t[0]["transport_ms"], 50.0)

    def test_observe_skips_uia_and_history_includes_params_and_loop_keeps_facts(self) -> None:
        reg = SkillRegistry()
        reg.register(
            SkillSpec(
                "files.find_largest",
                "files",
                "Find largest",
                {"n": "int"},
                {"ok": "bool"},
                "readonly",
                False,
                "light",
                5.0,
                True,
                "result_ok",
                lambda p, _c: {"ok": True, "count": 2, "items": [{"name": f"big{p.get('n')}.iso"}, {"name": "second.bin"}]},
            )
        )

        class _LoopBrain:
            def __init__(self) -> None:
                self.prompts: list[str] = []
                self.last_all_failed = False

            def ask_json(self, prompt: str, **_kw):
                self.prompts.append(prompt)
                return {"decision": "call", "skill": "files.find_largest", "params": {"n": 2}, "reason": "find top 2"}, "stub"

        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "m.sqlite"
            store = task_state.TaskStateStore(path=db)
            arts = ArtifactStore(db_path=db, artifacts_dir=Path(td) / "arts")
            br = _LoopBrain()
            eng = MissionEngine(store=store, registry=reg, artifact_store=arts, brain=br)
            with (
                mock.patch("local_agent.screen_find.get_screen_context", side_effect=AssertionError("must not call UIA")),
                mock.patch("local_agent.screen_find.get_foreground_title", return_value="Terminal"),
            ):
                res = eng.run_agentic("Find the 2 largest files without deleting anything")
            self.assertIn("big2.iso", res["result_summary"])
            self.assertIn("second.bin", res["result_summary"])
            self.assertTrue(any('"n": 2' in p for p in br.prompts))

    def test_validation_failed_reflects_instead_of_provider_failed(self) -> None:
        class _ValFailThenDone:
            def __init__(self) -> None:
                self.calls = 0
                self.last_all_failed = False

            def ask_tool_call(self, _prompt: str, **_kw):
                self.calls += 1
                if self.calls == 1:
                    self.last_all_failed = True  # Even stale True must not abort validation_failed.
                    return None, "validation_failed:bad_schema"
                self.last_all_failed = False
                if self.calls == 2:
                    return {"decision": "call", "skill": "desktop.ping", "params": {}, "reason": "ok"}, "stub:native_tool"
                return {"decision": "done", "summary": "Recovered after validation reflection."}, "stub:native_tool"

            def ask_json(self, _prompt: str, **_kw):
                self.last_all_failed = False
                return {"decision": "done", "summary": "Recovered after validation reflection."}, "stub"

        reg = SkillRegistry()
        reg.register(SkillSpec("desktop.ping", "desktop", "Ping", {}, {"ok": "bool"}, "readonly", False, "light", 5.0, True, "result_ok", lambda _p, _c: {"ok": True, "summary": "pong"}))
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "m.sqlite"
            store = task_state.TaskStateStore(path=db)
            arts = ArtifactStore(db_path=db, artifacts_dir=Path(td) / "arts")
            eng = MissionEngine(store=store, registry=reg, artifact_store=arts, brain=_ValFailThenDone())
            with mock.patch("local_agent.screen_find.get_foreground_title", return_value="Shell"):
                res = eng.run_agentic("ping desktop", budget_profile="quick")
            self.assertTrue(res["ok"], res)
            self.assertEqual(res["status"], "COMPLETED")

    def test_brain_validation_failed_sets_last_all_failed_false(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            br = AeroBrain(env_path=Path(td) / ".env", config_path=Path(td) / "brain.json", environ={}, mode="ollama")
            with (
                mock.patch("local_agent.brain._http_post_json", return_value=(400, None, "no tools")),
                mock.patch.object(br, "ask_json", return_value=({"bad": 1}, "ollama:test")),
            ):
                out, tag = br.ask_tool_call("test", specs=[{"name": "desktop.ping", "description": "p", "input_schema": {}}], validator_fn=lambda _d: (False, "bad"))
            self.assertIsNone(out)
            self.assertTrue(tag.startswith("validation_failed:"))
            self.assertFalse(br.last_all_failed)

    def test_decide_risk_goal_negation_preserves_button_safety(self) -> None:
        self.assertFalse(model_router.decide_risk("Find duplicates and do not delete anything", is_goal=True)["risky"])
        self.assertTrue(model_router.decide_risk("Do not delete temp, format C:", is_goal=True)["risky"])
        self.assertTrue(model_router.decide_risk("Do not delete this system file", is_goal=False)["risky"])
        self.assertTrue(model_router.decide_risk("Delete", is_goal=False)["risky"])

    def test_ps_bridge_skips_fallback_when_com_exhausted_budget(self) -> None:
        br = screen_find._PsBridge()

        def _slow_com(_payload, timeout_s=1.0, killswitch=None):
            time.sleep(0.18)
            return None

        with (
            mock.patch("local_agent.uia_com.dispatch", side_effect=_slow_com),
            mock.patch.object(br, "_start_locked", side_effect=AssertionError("must not spawn PS after budget spent")),
        ):
            self.assertEqual(br.request({"op": "uia_find"}, timeout_s=0.2), [])

    def test_cv_resume_skips_ocr_and_take_screenshot_llm_roundtrip(self) -> None:
        self.assertFalse(needs_screen_ocr_context("mera resume email draft karo"))
        self.assertFalse(needs_screen_ocr_context("send my resume pdf"))
        self.assertTrue(needs_screen_ocr_context("resume where I left off"))
        coerced = router_clarify._coerce_plan_step({"action": "take_screenshot", "params": {}})
        self.assertEqual(coerced, {"tool": "take_screenshot", "arg": "local", "extra": ""})
        from local_agent.memory import MemoryStore

        with tempfile.TemporaryDirectory() as td:
            br = AeroBrain(env_path=Path(td) / ".env", config_path=Path(td) / "brain.json", environ={}, mode="ollama")
            r = IntentRouter(memory=MemoryStore(Path(td) / "mem.sqlite"), brain=br)
            intents = r._resolve_single_llm_pick(coerced, raw_text="screenshot lo")
        self.assertEqual(len(intents), 1)
        self.assertEqual((intents[0].kind, intents[0].target), ("take_screenshot", "local"))


if __name__ == "__main__":
    unittest.main()
