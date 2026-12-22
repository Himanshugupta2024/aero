"""Focused offline regression tests for Wave 1 router, version, CLI, crash diagnostics, and aero_core fixes."""

from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest
from email.utils import formatdate
from pathlib import Path
from unittest import mock

import aero_core
from aero_core import config as aero_config
from aero_core import update as aero_update
from aero_core.providers.openai_compatible import OpenAICompatibleProvider, is_known_vision_model
from local_agent import brain as brain_mod
from local_agent import cli, cli_ops, crash_diagnostics, eval_suite
from local_agent.brain import AeroBrain, DEFAULT_CONFIG, TASK_PROVIDER_ORDER, VALID_MODES, _compute_ollama_num_ctx, scrub_secrets
from local_agent.model_router import ProviderTelemetryLedger, ROLE_ALIASES, ROLE_SPECS, Role, RoleModelRouter, check_provider_capabilities
from local_agent.router import IntentRouter
from local_agent.terminal_ui import AERO_CLI_VERSION
from local_agent.version import AERO_VERSION


class TestVersionAndUpdateAlignment(unittest.TestCase):
    def test_unified_version_constants(self) -> None:
        self.assertEqual(AERO_VERSION, "1.0.0")
        self.assertEqual(aero_core.__version__, "1.0.0")
        self.assertEqual(AERO_CLI_VERSION, "1.0.0")

    def test_cli_version_flag(self) -> None:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = cli.main(["--version"])
        self.assertEqual(rc, 0)
        self.assertEqual(out.getvalue().strip(), "Aero 1.0.0")

    def test_update_repo_and_fail_closed_keys(self) -> None:
        self.assertEqual(aero_update.FEED_REPO, "Himanshugupta2024/aero")
        res = aero_update.check("1.0.0")
        self.assertEqual(res["status"], "no_key")


class TestAeroCoreDefaultsAndVision(unittest.TestCase):
    def test_local_first_defaults_no_paid_models(self) -> None:
        cfg = aero_config.Config()
        self.assertEqual(cfg.provider, "ollama:qwen3.5:2b")
        self.assertEqual(cfg.decider, "local")
        self.assertEqual(cfg.stt, "whisper-local")
        self.assertEqual(cfg.live_provider, "")
        self.assertEqual(cfg.grounder, "")

    def test_openai_compatible_does_not_assume_vision(self) -> None:
        text_prov = OpenAICompatibleProvider("llama-3.3-70b", None, "http://127.0.0.1:8000/v1")
        self.assertFalse(text_prov.supports_images)
        free_prov = OpenAICompatibleProvider("openrouter/free", "k", "https://openrouter.ai/api/v1")
        self.assertFalse(free_prov.supports_images)
        vis_prov = OpenAICompatibleProvider("qwen2.5-vl-7b", None, "http://127.0.0.1:8000/v1")
        self.assertTrue(vis_prov.supports_images)
        explicit_prov = OpenAICompatibleProvider("custom-model", None, "http://127.0.0.1:8000/v1", supports_images=True)
        self.assertTrue(explicit_prov.supports_images)
        self.assertFalse(is_known_vision_model("mistral-7b-instruct"))


class TestBrainHardeningW1(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_aero_home_env_var_respected(self) -> None:
        custom_home = self.root / "custom_aero"
        b = AeroBrain(environ={"AERO_HOME": str(custom_home)})
        self.assertEqual(b.env_path, custom_home / ".env")
        self.assertEqual(b.config_path, custom_home / "brain.json")
        with mock.patch.dict(os.environ, {"AERO_HOME": str(custom_home)}, clear=False):
            self.assertEqual(brain_mod.get_home_dir(), custom_home)

    def test_redaction_delegates_to_canonical_helper(self) -> None:
        fake_sk = "sk-" + "1234567890abcdefghij"
        fake_jwt = "eyJhbGciOiJIUzI1NiI" + "sInR5cCI6IkpXVCJ9"
        raw = "Author" + "ization: Bear" + f"er {fake_jwt} {fake_sk} --header X-Test: secret"
        cleaned = scrub_secrets(raw)
        self.assertNotIn(fake_sk, cleaned)
        self.assertNotIn("eyJhbGciOi", cleaned)
        self.assertIn("***", cleaned)

    def test_openai_supported_in_modes_order_and_tool_call(self) -> None:
        self.assertIn("openai", VALID_MODES)
        for task_k in ("simple", "coding", "reasoning", "vision", "json", "general"):
            self.assertIn("openai", TASK_PROVIDER_ORDER[task_k])
            self.assertEqual(TASK_PROVIDER_ORDER[task_k][-1], "ollama")

        env = {"OPENAI_API_KEY": "sk-dummy-openai-test-key-123456", "OPENAI_MODEL": "gpt-4o-mini"}
        b = AeroBrain(env_path=self.root / ".env", config_path=self.root / "brain.json", environ=env, mode="openai")
        self.assertEqual(b.load_config()["openai_model"], "gpt-4o-mini")
        self.assertEqual(b._provider_order("general"), ["openai"])

        fake_resp = (
            200,
            {
                "choices": [{"message": {"tool_calls": [{"function": {"name": "files__list", "arguments": '{"folder":"Docs"}'}}]}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 25},
            },
            "",
        )
        with mock.patch.object(brain_mod, "_http_post_json", return_value=fake_resp) as m_post:
            cand, prov = b.ask_tool_call("list docs", specs=[{"name": "files.list", "description": "list", "params": {"folder": "str"}}])
        self.assertIsNotNone(cand)
        self.assertIn("openai:gpt-4o-mini:native_tool", prov)
        self.assertEqual(m_post.call_args.args[0], "https://api.openai.com/v1/chat/completions")
        usage = b.usage_snapshot()
        self.assertEqual(usage["total_tokens"], 125)
        self.assertGreater(usage["estimated_cost_usd"], 0.0)

    def test_dynamic_ollama_num_ctx_and_zero_cost(self) -> None:
        self.assertEqual(_compute_ollama_num_ctx("hello"), 2048)
        big_prompt = "x" * 6800
        ctx = _compute_ollama_num_ctx(big_prompt)
        self.assertGreaterEqual(ctx, 4096)
        self.assertLessEqual(ctx, 16384)
        self.assertEqual(AeroBrain._estimate_cost_usd("ollama", "qwen3.5:2b", 5000, 1000), 0.0)

    def test_retry_after_header_and_single_transient_retry(self) -> None:
        self.assertEqual(AeroBrain._parse_retry_after_s("HTTP 429 [Retry-After: 12.5s]"), 12.5)
        self.assertEqual(AeroBrain._parse_retry_after_s("", retry_after_header="7"), 7.0)
        http_date = formatdate(usegmt=True)
        parsed_dt = AeroBrain._parse_retry_after_s("", retry_after_header=http_date)
        self.assertIsNotNone(parsed_dt)
        self.assertGreaterEqual(parsed_dt, 0.0)

        b = AeroBrain(env_path=self.root / ".env", config_path=self.root / "brain.json", environ={"OPENAI_API_KEY": "sk-dummy-retry-1234567890"})
        calls = 0

        def _transient(_url, _hdrs, _payload, **_kw):
            nonlocal calls
            calls += 1
            if calls == 1:
                return 503, None, "HTTP 503: busy [Retry-After: 0.05s]"
            return 200, {"choices": [{"message": {"content": "ok"}}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}, ""

        with mock.patch.object(brain_mod, "_http_post_json", side_effect=_transient), mock.patch.object(brain_mod.time, "sleep"):
            code, data, err = b._post_json_timed(
                provider="openai",
                model="gpt-4o-mini",
                url="https://example.invalid/chat",
                headers={},
                payload={},
            )
        self.assertEqual(calls, 2)
        self.assertEqual(code, 200)
        self.assertEqual(err, "")
        self.assertIsNotNone(data)

    def test_add_custom_provider_denies_reserved_env_vars(self) -> None:
        b = AeroBrain(env_path=self.root / ".env", config_path=self.root / "brain.json", environ={})
        with self.assertRaises(ValueError):
            b.add_custom_provider("badaws", "https://api.example.com/v1", "m1", api_key_env="AWS_SECRET_KEY")
        with self.assertRaises(ValueError):
            b.add_custom_provider("badtok", "https://api.example.com/v1", "m1", api_key_env="SESSION_TOKEN")

    def test_latency_aware_auto_reordering_preserves_empty_order(self) -> None:
        env = {
            "GEMINI_API_KEY": "AIzaDummyGeminiTest1234567890123",
            "GROQ_API_KEY": "gsk_DummyGroqTest1234567890123456",
        }
        b = AeroBrain(env_path=self.root / ".env", config_path=self.root / "brain.json", environ=env, mode="auto")
        base_order = b._provider_order("general")
        self.assertEqual(base_order, ["gemini", "groq", "ollama"])

        led = ProviderTelemetryLedger()
        b.attach_telemetry_ledger(led)
        self.assertEqual(b._provider_order("general"), ["gemini", "groq", "ollama"])

        led.record(Role.BRAIN, "gemini:gemini-2.5-flash-lite", ok=True, latency_ms=900.0)
        led.record(Role.BRAIN, "groq:qwen/qwen3.8-27b", ok=True, latency_ms=80.0)
        self.assertEqual(b._provider_order("general"), ["groq", "gemini", "ollama"])

    def test_ask_text_per_model_cooldown_isolation(self) -> None:
        b = AeroBrain(
            env_path=self.root / ".env",
            config_path=self.root / "brain.json",
            environ={"GEMINI_API_KEY": "AIzaDummyGeminiTest1234567890123"},
            mode="gemini",
        )
        # Direct per-model failure stays isolated to that model (doesn't wipe provider).
        b._note_provider_failure("gemini", "HTTP 404: model not found", model="gemini-2.5-flash-lite")
        self.assertTrue(b._is_cooled_down("gemini", "gemini-2.5-flash-lite"))
        self.assertFalse(b._is_cooled_down("gemini"))
        b._clear_cooldown("gemini")
        # Outer ask_text records BOTH per-model cooldown and provider exhaustion cooldown (backward compatible).
        with mock.patch.object(b, "_call_gemini", return_value=brain_mod.BrainReply(False, "", "gemini", "gemini-2.5-flash-lite", "HTTP 404: model not found")):
            rep = b.ask_text("hi", allow_fallback=False)
        self.assertFalse(rep.ok)
        self.assertTrue(b._is_cooled_down("gemini", "gemini-2.5-flash-lite"))
        self.assertTrue(b._is_cooled_down("gemini"))


class TestModelRouterCapabilities(unittest.TestCase):
    def test_six_role_aliases_and_conservative_capabilities(self) -> None:
        self.assertEqual(set(ROLE_ALIASES.keys()), {"PLANNING", "VISION", "FAST_DECIDE", "STT", "TTS", "VERIFICATION"})
        self.assertEqual(set(ROLE_SPECS.keys()), set(ROLE_ALIASES.keys()))
        self.assertFalse(check_provider_capabilities("groq", "qwen/qwen3.8-27b")["supports_vision"])
        self.assertFalse(check_provider_capabilities("openrouter", "openrouter/free")["supports_vision"])
        self.assertFalse(check_provider_capabilities("unknown", "mystery-model")["supports_tools"])
        self.assertTrue(check_provider_capabilities("gemini", "gemini-2.5-flash-lite")["supports_vision"])

        with tempfile.TemporaryDirectory() as td:
            r = RoleModelRouter(AeroBrain(env_path=Path(td) / ".env", config_path=Path(td) / "b.json", environ={}))
            self.assertEqual(r.resolve_role("PLANNING"), Role.BRAIN)
            self.assertEqual(r.resolve_role("STT"), Role.SPEECH)
            self.assertEqual(r.resolve_role("VERIFICATION"), Role.VERIFY)
            self.assertFalse(r.supports_capability("groq", "supports_vision", "qwen/qwen3.8-27b"))


class TestRouterSensitiveProcessAndCrashDiagnostics(unittest.TestCase):
    def test_router_passes_process_name_to_is_sensitive_window(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            router = IntentRouter(
                brain=AeroBrain(env_path=p / ".env", config_path=p / "b.json", environ={}, mode="ollama"),
            )
            with (
                mock.patch("local_agent.screen_context._get_foreground_process_name", return_value="KeePass.exe"),
                mock.patch("local_agent.router.get_screen_context", return_value=("Untitled", ["Save"])),
                mock.patch("local_agent.visual_target.is_sensitive_window", return_value=True) as m_sens,
            ):
                ctx = router._build_llm_context("what is on screen")
            self.assertIn("[sensitive window redacted]", ctx)
            m_sens.assert_called_with("Untitled", process_name="KeePass.exe")

    def test_crash_diagnostics_scrubs_and_prunes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td) / "crashes"
            fake_tok = "sk-" + "1234567890abcdefghijklmnop"
            for i in range(12):
                try:
                    raise RuntimeError(f"boom {i} {fake_tok}")
                except RuntimeError as exc:
                    path = crash_diagnostics.write_crash_report(
                        type(exc),
                        exc,
                        exc.__traceback__,
                        crash_dir=cdir,
                        context="unit_test",
                    )
                    self.assertIsNotNone(path)
            files = sorted(cdir.glob("crash_*.json"))
            self.assertLessEqual(len(files), crash_diagnostics.MAX_CRASH_FILES)
            payload = json.loads(files[-1].read_text(encoding="utf-8"))
            self.assertEqual(payload["version"], "1.0.0")
            self.assertNotIn(fake_tok, payload["message"])
            self.assertIn("***", payload["message"])


class TestCliTaskDryRunPartialAndDoctorAndEval(unittest.TestCase):
    def test_task_dry_run_unsupported_does_not_call_llm_and_partial_exits_2(self) -> None:
        fake_eng = mock.Mock()
        fake_eng.brain = mock.Mock()
        fake_eng.create_and_plan.return_value = {"task_id": "t1", "status": "FAILED", "error": "no valid plan"}
        fake_eng.run_agentic.side_effect = AssertionError("dry-run must not fall through to LLM agentic loop")

        out = io.StringIO()
        with (
            mock.patch("local_agent.mission_engine.MissionEngine", return_value=fake_eng),
            contextlib.redirect_stdout(out),
        ):
            rc = cli.main(["task", "unsupported weird goal", "--dry-run", "--json"])
        self.assertEqual(rc, 1)
        fake_eng.run_agentic.assert_not_called()

        fake_eng2 = mock.Mock()
        fake_eng2.brain = None
        fake_eng2.create_and_plan.return_value = {"task_id": "t2", "status": "PLANNED", "steps": []}
        fake_eng2.run_mission.return_value = {"task_id": "t2", "status": "PARTIAL", "steps": [], "result_summary": "half done"}
        out2 = io.StringIO()
        with (
            mock.patch("local_agent.mission_engine.MissionEngine", return_value=fake_eng2),
            contextlib.redirect_stdout(out2),
        ):
            rc2 = cli.main(["task", "do partial work", "--json"])
        self.assertEqual(rc2, 2)
        payload = json.loads(out2.getvalue())
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["status"], "PARTIAL")

    def test_doctor_reports_env_diagnostics_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            b = AeroBrain(env_path=Path(td) / ".env", config_path=Path(td) / "b.json", environ={}, mode="auto")
            fake_env = {
                "version": "1.0.0",
                "python_version": "3.14.2",
                "winrt_hi_in_ocr": False,
                "winrt_ocr_languages": ["en-US"],
                "tesseract_hin": False,
                "tesseract_languages": ["eng"],
                "onecore_en_in_voices": ["Microsoft Heera"],
                "voice_venv_status": "broken_missing_scripts",
                "voice_venv_path": "d:/aero-public/voice-venv",
                "sherpa_onnx_installed": False,
                "sherpa_onnx_compat_note": "Python 3.14 detected: sherpa-onnx wheels may be unavailable",
            }
            out = io.StringIO()
            with (
                mock.patch.object(cli, "_make_brain", return_value=b),
                mock.patch.object(cli, "_probe_http", return_value=True),
                mock.patch.object(cli, "_mutex_held", return_value=False),
                mock.patch.object(cli, "resolve_input_device", return_value=(None, "default")),
                mock.patch.object(cli_ops, "_probe_doctor_environment", return_value=fake_env),
                contextlib.redirect_stdout(out),
            ):
                rc = cli.main(["doctor", "--json"])
            self.assertEqual(rc, 0)
            payload = json.loads(out.getvalue())
            self.assertEqual(payload["data"]["version"], "1.0.0")
            self.assertEqual(payload["data"]["environment"]["voice_venv_status"], "broken_missing_scripts")
            self.assertTrue(any("voice-venv" in w for w in payload["data"]["warnings"]))

    def test_eval_suite_with_logs_matches_voice_metrics_keys(self) -> None:
        fake_lat = {
            "count": 7,
            "providers": {"groq": 7},
            "stt_p50_ms": 110,
            "stt_p95_ms": 220,
            "total_p50_ms": 480,
            "total_p95_ms": 820,
            "barge_in_count": 1,
        }
        with (
            mock.patch("local_agent.voice_metrics.summarize_voice_latency", return_value=fake_lat),
            mock.patch.object(eval_suite.eval_golden_routes, "run_eval", return_value=(1, 1, [])),
            mock.patch.object(
                eval_suite.benchmark_desktop,
                "run_offline_benchmark",
                return_value={"passed": 1, "total": 1, "success_pct": 100.0, "wrong_click_pct": 0.0, "ambiguity_catch_pct": 100.0, "avg_latency_ms": 1.0},
            ),
            mock.patch.object(eval_suite, "run_safety_eval", return_value={"passed": 1, "total": 1, "ok": True, "checks": []}),
            mock.patch("local_agent.trace_replay.replay_traces", return_value={"ok": True, "passed": 1, "total": 1, "failed": 0, "side_effects_attempted": 0, "false_vision_count": 0, "contamination_count": 0, "cases": []}),
        ):
            rep = eval_suite.run_eval_suite(with_logs=True)
        self.assertEqual(
            rep["latency_aggregate"],
            {
                "count": 7,
                "providers": {"groq": 7},
                "stt_p50_ms": 110,
                "stt_p95_ms": 220,
                "total_p50_ms": 480,
                "total_p95_ms": 820,
                "barge_in_count": 1,
            },
        )


if __name__ == "__main__":
    unittest.main()
