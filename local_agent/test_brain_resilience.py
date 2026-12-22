"""Focused offline regression tests for WP-05 AeroBrain resilience improvements."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from local_agent import brain as brain_mod
from local_agent.brain import AeroBrain, DEFAULT_CONFIG

_SPECS = [{"name": "files.list", "description": "List files", "params": {"folder": "str"}}]


class TestBrainResilienceWP05(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.cfg_path = self.root / "brain.json"
        self.env_path = self.root / ".env"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _make_brain(
        self,
        cfg: dict | None = None,
        env: dict[str, str] | None = None,
        *,
        on_llm_timing=None,
    ) -> AeroBrain:
        payload = cfg or {
            "mode": "auto",
            "groq_model": "qwen/qwen3.8-27b",
            "gemini_model": "gemini-2.5-flash-lite",
            "openrouter_model": "openrouter/free",
        }
        self.cfg_path.write_text(json.dumps(payload), encoding="utf-8")
        self.env_path.write_text("", encoding="utf-8")
        environ = {
            "GROQ_API_KEY": "gsk_dummy_wp05_unit_test",  # secret-scan: allow
            "GEMINI_API_KEY": "AIza_dummy_wp05_unit_test",  # secret-scan: allow
            "OPENROUTER_API_KEY": "sk-or-v1-dummy_wp05_test",  # secret-scan: allow
        } if env is None else dict(env)
        return AeroBrain(
            env_path=self.env_path,
            config_path=self.cfg_path,
            environ=environ,
            mode=payload.get("mode", "auto"),
            on_llm_timing=on_llm_timing,
        )

    def test_1_snapshot_attempts_and_no_unlocked_append(self) -> None:
        src = Path(brain_mod.__file__).read_text(encoding="utf-8")
        # Only _append_attempt may mutate self._last_attempts via .append().
        self.assertEqual(src.count("self._last_attempts.append("), 1)
        self.assertEqual(DEFAULT_CONFIG["groq_model"], "qwen/qwen3.8-27b")

        b = self._make_brain()
        b._reset_attempts()
        b._append_attempt("groq", "rate limited (HTTP 429)")
        snap = b.snapshot_attempts()
        self.assertEqual(snap, [("groq", "rate limited (HTTP 429)")])
        snap.append(("mutated", "local"))
        self.assertEqual(b.snapshot_attempts(), [("groq", "rate limited (HTTP 429)")])

        errors: list[Exception] = []

        def _worker(idx: int) -> None:
            try:
                for i in range(40):
                    b._append_attempt(f"p{idx}", f"e{i}")
                    _ = b.snapshot_attempts()
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(k,)) for k in range(6)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=5.0)
        self.assertEqual(errors, [])

    def test_2_openai_chat_json_response_format_and_single_400_strip_retry(self) -> None:
        b = self._make_brain()
        sent_payloads: list[dict] = []

        def _fake_post(_url, _hdrs, payload, **_kw):
            sent_payloads.append(dict(payload))
            if len(sent_payloads) == 1:
                return 400, None, "HTTP 400: response_format json_object is not supported"
            return 200, {"choices": [{"message": {"content": '{"ok": true}'}}]}, ""

        with mock.patch.object(brain_mod, "_http_post_json", side_effect=_fake_post):
            rep = b._call_openai_chat(
                provider="openrouter",
                url="https://example.invalid/chat",
                key="sk-or-v1-test",
                model="openrouter/free",
                prompt="hi",
                json_mode=True,
            )
        self.assertTrue(rep.ok)
        self.assertEqual(len(sent_payloads), 2)
        self.assertEqual(sent_payloads[0].get("response_format"), {"type": "json_object"})
        self.assertNotIn("response_format", sent_payloads[1])

        # Persistent 400 after stripping retries only once (total 2 calls).
        calls = 0

        def _always_bad_rf(_url, _hdrs, payload, **_kw):
            nonlocal calls
            calls += 1
            return 400, None, "HTTP 400: invalid response_format"

        with mock.patch.object(brain_mod, "_http_post_json", side_effect=_always_bad_rf):
            rep2 = b._call_openai_chat(
                provider="openrouter",
                url="https://example.invalid/chat",
                key="sk-or-v1-test",
                model="openrouter/free",
                prompt="hi",
                json_mode=True,
            )
        self.assertFalse(rep2.ok)
        self.assertEqual(calls, 2)

        # Unrelated HTTP 400 must NOT retry.
        unrelated_calls = 0

        def _bad_model(_url, _hdrs, _payload, **_kw):
            nonlocal unrelated_calls
            unrelated_calls += 1
            return 400, None, "HTTP 400: context_length_exceeded"

        with mock.patch.object(brain_mod, "_http_post_json", side_effect=_bad_model):
            rep3 = b._call_openai_chat(
                provider="openrouter",
                url="https://example.invalid/chat",
                key="sk-or-v1-test",
                model="openrouter/free",
                prompt="hi",
                json_mode=True,
            )
        self.assertFalse(rep3.ok)
        self.assertEqual(unrelated_calls, 1)

        # Non-JSON mode must NOT send response_format.
        non_json_payloads: list[dict] = []

        def _ok_post(_url, _hdrs, payload, **_kw):
            non_json_payloads.append(dict(payload))
            return 200, {"choices": [{"message": {"content": "hello"}}]}, ""

        with mock.patch.object(brain_mod, "_http_post_json", side_effect=_ok_post):
            rep4 = b._call_openai_chat(
                provider="openrouter",
                url="https://example.invalid/chat",
                key="sk-or-v1-test",
                model="openrouter/free",
                prompt="hi",
                json_mode=False,
            )
        self.assertTrue(rep4.ok)
        self.assertNotIn("response_format", non_json_payloads[0])

    def test_3_llama_server_startup_failed_classified_oom_and_30s_cooldown(self) -> None:
        err = "HTTP 500: llama-server startup failed"
        self.assertEqual(AeroBrain.classify_provider_error(err), "ollama_oom")
        b = self._make_brain()
        b._note_provider_failure("ollama", err)
        cds = b.active_cooldowns()
        self.assertIn("ollama", cds)
        self.assertGreaterEqual(cds["ollama"], 25)
        self.assertLessEqual(cds["ollama"], 31)

    def test_4_ask_tool_call_groq_empty_reasoning_and_tool_choice_400_fallback(self) -> None:
        b = self._make_brain()
        seen_models: list[str] = []

        def _empty_then_tool(_url, _hdrs, payload, **_kw):
            seen_models.append(payload["model"])
            if len(seen_models) == 1:
                return (
                    200,
                    {"choices": [{"finish_reason": "length", "message": {"content": "", "reasoning": "thinking"}}]},
                    "",
                )
            return (
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "tool_calls": [
                                    {"function": {"name": "files__list", "arguments": '{"folder":"Docs"}'}}
                                ]
                            }
                        }
                    ]
                },
                "",
            )

        with (
            mock.patch.object(b, "_provider_order", return_value=["groq"]),
            mock.patch.object(brain_mod, "_http_post_json", side_effect=_empty_then_tool),
        ):
            cand, prov = b.ask_tool_call("list docs", specs=_SPECS)
        self.assertIsNotNone(cand)
        self.assertEqual(seen_models, ["qwen/qwen3.8-27b", "openai/gpt-oss-20b"])
        self.assertIn("groq:openai/gpt-oss-20b:native_tool", prov)
        self.assertEqual(b.last_call_count, 1)

        # _call_groq retries fallback Groq model on HTTP 400 mentioning tool choice / tool_choice.
        groq_models: list[str] = []

        def _tool_choice_400(_url, _hdrs, payload, **_kw):
            groq_models.append(payload["model"])
            if len(groq_models) == 1:
                return 400, None, "HTTP 400: tool choice auto is not supported for this model"
            return 200, {"choices": [{"message": {"content": "ok"}}]}, ""

        with mock.patch.object(brain_mod, "_http_post_json", side_effect=_tool_choice_400):
            rep = b._call_groq("hello", cfg=b.load_config())
        self.assertTrue(rep.ok)
        self.assertEqual(groq_models, ["qwen/qwen3.8-27b", "openai/gpt-oss-20b"])

        # ask_tool_call also retries fallback Groq model on HTTP 400 tool_choice.
        tc_models: list[str] = []

        def _ask_tc_400(_url, _hdrs, payload, **_kw):
            tc_models.append(payload["model"])
            if len(tc_models) == 1:
                return 400, None, "HTTP 400: invalid tool_choice"
            return (
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "tool_calls": [
                                    {"function": {"name": "files__list", "arguments": '{"folder":"Tmp"}'}}
                                ]
                            }
                        }
                    ]
                },
                "",
            )

        b2 = self._make_brain()
        with (
            mock.patch.object(b2, "_provider_order", return_value=["groq"]),
            mock.patch.object(brain_mod, "_http_post_json", side_effect=_ask_tc_400),
        ):
            cand2, prov2 = b2.ask_tool_call("list tmp", specs=_SPECS)
        self.assertIsNotNone(cand2)
        self.assertEqual(tc_models, ["qwen/qwen3.8-27b", "openai/gpt-oss-20b"])
        self.assertIn("groq:openai/gpt-oss-20b:native_tool", prov2)
        self.assertEqual(b2.last_call_count, 1)

    def test_5_per_model_cooldown_isolation_and_provider_exhaustion(self) -> None:
        b = self._make_brain()
        b._note_provider_failure("groq", "HTTP 404: model not found", model="qwen/qwen3.8-27b")
        self.assertTrue(b._is_cooled_down("groq", "qwen/qwen3.8-27b"))
        self.assertFalse(b._is_cooled_down("groq", "openai/gpt-oss-20b"))
        self.assertFalse(b._is_cooled_down("groq"))
        self.assertEqual(b.active_cooldowns(), {})

        # _call_groq skips cooled primary model and succeeds on sibling without clearing primary cooldown.
        called: list[str] = []

        def _fake_ok(_url, _hdrs, payload, **_kw):
            called.append(payload["model"])
            return 200, {"choices": [{"message": {"content": '{"ok": true}'}}]}, ""

        with (
            mock.patch.object(b, "_provider_order", return_value=["groq"]),
            mock.patch.object(brain_mod, "_http_post_json", side_effect=_fake_ok),
        ):
            rep = b.ask_text("hi")
        self.assertTrue(rep.ok)
        self.assertEqual(called, ["openai/gpt-oss-20b"])
        self.assertTrue(b._is_cooled_down("groq", "qwen/qwen3.8-27b"))
        self.assertFalse(b._is_cooled_down("groq", "openai/gpt-oss-20b"))

        # Auth rejection (401/403) with model= still cools down the entire provider.
        b._note_provider_failure("groq", "HTTP 401: invalid api key", model="openai/gpt-oss-20b")
        self.assertTrue(b._is_cooled_down("groq"))
        self.assertIn("groq", b.active_cooldowns())

        # All sibling models cooled individually -> skipped without incrementing last_call_count.
        b2 = self._make_brain()
        for m in ("qwen/qwen3.8-27b", "openai/gpt-oss-20b", "openai/gpt-oss-120b"):
            b2._note_provider_failure("groq", "HTTP 429: rate limit", model=m)
        self.assertEqual(b2.active_cooldowns(), {})
        with (
            mock.patch.object(b2, "_provider_order", return_value=["groq", "gemini"]),
            mock.patch.object(b2, "_call_gemini", return_value=brain_mod.BrainReply(True, "ok", "gemini", "g")),
            mock.patch.object(brain_mod, "_http_post_json") as m_post,
        ):
            rep2 = b2.ask_text("hi")
        self.assertTrue(rep2.ok)
        self.assertEqual(rep2.provider, "gemini")
        self.assertEqual(b2.last_call_count, 1)
        m_post.assert_not_called()

        # Exhausting all Groq models in outer ask_text cools down provider level for backwards compatibility.
        b3 = self._make_brain()
        with (
            mock.patch.object(b3, "_provider_order", return_value=["groq"]),
            mock.patch.object(brain_mod, "_http_post_json", return_value=(429, None, "HTTP 429: rate limit")),
        ):
            rep3 = b3.ask_text("hi")
        self.assertFalse(rep3.ok)
        self.assertIn("groq", b3.active_cooldowns())

    def test_6_gpt_oss_json_max_tokens_floor_is_1024(self) -> None:
        b = self._make_brain(
            {"mode": "auto", "groq_model": "openai/gpt-oss-20b"},
        )
        captured: list[dict] = []

        def _fake_post(_url, _hdrs, payload, **_kw):
            captured.append(dict(payload))
            return 200, {"choices": [{"message": {"content": '{"steps":[]}'}}]}, ""

        with mock.patch.object(brain_mod, "_http_post_json", side_effect=_fake_post):
            rep_json = b._call_groq("hello", cfg=b.load_config(), json_mode=True, max_tokens=300)
            rep_txt = b._call_groq("hello", cfg=b.load_config(), json_mode=False, max_tokens=300)
        self.assertTrue(rep_json.ok)
        self.assertTrue(rep_txt.ok)
        self.assertEqual(captured[0]["max_tokens"], 1024)
        self.assertEqual(captured[1]["max_tokens"], 512)

    def test_7_http_timing_telemetry_reset_and_callback_exception_swallowed(self) -> None:
        events: list[dict] = []

        def _flaky_cb(ev: dict) -> None:
            events.append(ev)
            raise RuntimeError("telemetry sink boom")

        b = self._make_brain(on_llm_timing=_flaky_cb)

        def _groq_429_then_ok(_url, _hdrs, payload, **_kw):
            if payload["model"] == "qwen/qwen3.8-27b":
                return 429, None, "HTTP 429: rate limit"
            return (
                200,
                {
                    "choices": [{"message": {"content": '{"ok": true}'}}],
                    "usage": {"total_time": 0.25},
                },
                "",
            )

        with (
            mock.patch.object(b, "_provider_order", return_value=["groq"]),
            mock.patch.object(brain_mod, "_http_post_json", side_effect=_groq_429_then_ok),
        ):
            obj, used = b.ask_json("hi")
        self.assertEqual(obj, {"ok": True})
        self.assertEqual(used, "groq:openai/gpt-oss-20b")
        self.assertEqual(b.last_call_count, 1)
        self.assertEqual(len(b.last_http_attempts), 2)
        self.assertEqual(len(events), 2)
        first, second = b.last_http_attempts
        self.assertEqual(
            set(first.keys()),
            {"provider", "model", "status_code", "error_cat", "transport_ms", "inference_ms"},
        )
        self.assertEqual((first["provider"], first["model"], first["status_code"], first["error_cat"]), ("groq", "qwen/qwen3.8-27b", 429, "rate_limited"))
        self.assertEqual((second["provider"], second["model"], second["status_code"], second["error_cat"]), ("groq", "openai/gpt-oss-20b", 200, ""))
        self.assertAlmostEqual(second["inference_ms"], 250.0, places=2)
        self.assertGreaterEqual(first["transport_ms"], 0.0)

        # Next public ask_* resets last_http_attempts, and code=0 maps status_code to None.
        with (
            mock.patch.object(b, "_provider_order", return_value=["ollama"]),
            mock.patch.object(b, "_force_local", return_value=True),
            mock.patch.object(brain_mod, "_http_post_json", return_value=(0, None, "ConnectError: refused")),
        ):
            rep = b.ask_text("ping")
        self.assertFalse(rep.ok)
        self.assertEqual(len(b.last_http_attempts), 1)
        self.assertIsNone(b.last_http_attempts[0]["status_code"])
        self.assertEqual(b.last_http_attempts[0]["error_cat"], "ollama_unreachable")

        # Ollama eval_duration + prompt_eval_duration ns -> ms (clear cooldown from prior refused test).
        b._clear_cooldown("ollama")
        with (
            mock.patch.object(b, "_provider_order", return_value=["ollama"]),
            mock.patch.object(b, "_force_local", return_value=True),
            mock.patch.object(
                brain_mod,
                "_http_post_json",
                return_value=(200, {"message": {"content": "pong"}, "prompt_eval_duration": 10_000_000, "eval_duration": 40_000_000}, ""),
            ),
        ):
            rep_ol = b.ask_text("ping")
        self.assertTrue(rep_ol.ok)
        self.assertEqual(len(b.last_http_attempts), 1)
        self.assertAlmostEqual(b.last_http_attempts[0]["inference_ms"], 50.0, places=2)


if __name__ == "__main__":
    unittest.main()
