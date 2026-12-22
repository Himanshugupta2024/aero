"""Offline unit tests for unified BYO API registry & CLI (`aero brain byo`)."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from aero_core import config as core_config
from local_agent import cli
from local_agent.brain import AeroBrain


class _FakeResp:
    def __init__(self, status_code: int, payload: dict | None = None, text: str = "") -> None:
        self.status_code = status_code
        self._payload = payload or {}
        self.text = text or json.dumps(self._payload)

    def json(self) -> dict:
        return dict(self._payload)


class TestByoApi(unittest.TestCase):
    def _make_brain(self, td: str, environ: dict[str, str] | None = None) -> AeroBrain:
        base = Path(td)
        return AeroBrain(env_path=base / ".env", config_path=base / "brain.json", environ={} if environ is None else environ)

    def test_presets_cover_all_vendors_and_match_core_urls(self) -> None:
        from local_agent import byo_config

        expected = {
            "openai",
            "anthropic",
            "deepseek",
            "gemini",
            "groq",
            "openrouter",
            "ollama",
            "lmstudio",
            "vllm",
            "openai-compatible",
        }
        self.assertTrue(expected.issubset(set(byo_config.BYO_PRESETS)))
        for name in ("openai", "anthropic", "deepseek", "gemini", "openrouter", "ollama", "lmstudio", "vllm"):
            core_url = core_config.DEFAULT_BASE_URLS.get(name, "").rstrip("/")
            preset_url = byo_config.BYO_PRESETS[name]["base_url"].rstrip("/")
            self.assertTrue(preset_url, msg=f"Missing base_url for {name}")
            if core_url:
                self.assertEqual(preset_url, core_url, msg=f"URL drift for {name}")

    def test_configure_list_mask_and_remove_byo_providers(self) -> None:
        from local_agent import byo_config

        dummy_ds = "sk-" + "DummyDeepSeekKey9876543210"
        dummy_ant = "sk-" + "ant-api03-DummyAnthropicKey123456"
        with tempfile.TemporaryDirectory() as td:
            env: dict[str, str] = {}
            brain = self._make_brain(td, env)

            ok_lm, msg_lm = byo_config.configure_byo_provider(brain, "lmstudio", model="qwen2.5-7b-instruct")
            self.assertTrue(ok_lm, msg_lm)

            ok_vl, msg_vl = byo_config.configure_byo_provider(brain, "vllm", model="Qwen/Qwen2.5-7B-Instruct")
            self.assertTrue(ok_vl, msg_vl)

            ok_ds, msg_ds = byo_config.configure_byo_provider(
                brain, "deepseek", model="deepseek-chat", api_key=dummy_ds
            )
            self.assertTrue(ok_ds, msg_ds)

            ok_ant, msg_ant = byo_config.configure_byo_provider(
                brain, "anthropic", model="claude-sonnet-4-20250514", api_key=dummy_ant
            )
            self.assertTrue(ok_ant, msg_ant)

            # Keys must NEVER appear in brain.json.
            cfg_raw = (Path(td) / "brain.json").read_text(encoding="utf-8")
            self.assertNotIn(dummy_ds, cfg_raw)
            self.assertNotIn(dummy_ant, cfg_raw)

            # Keys must live in .env and remain masked in list output.
            env_raw = (Path(td) / ".env").read_text(encoding="utf-8")
            self.assertIn("DEEPSEEK_API_KEY=", env_raw)
            self.assertIn("ANTHROPIC_API_KEY=", env_raw)

            rows = byo_config.list_byo_providers(brain)
            dumped = json.dumps(rows)
            self.assertNotIn(dummy_ds, dumped)
            self.assertNotIn(dummy_ant, dumped)
            by_name = {r["name"]: r for r in rows}
            self.assertTrue(by_name["deepseek"]["key_set"])
            self.assertTrue(by_name["anthropic"]["key_set"])
            self.assertEqual(by_name["anthropic"]["protocol"], "anthropic")
            self.assertFalse(by_name["lmstudio"]["requires_key"])

            # Built-in provider update saves key in .env without creating a duplicate custom entry.
            dummy_oa = "sk-" + "DummyOpenAIKey1234567890"
            ok_oa, msg_oa = byo_config.configure_byo_provider(brain, "openai", api_key=dummy_oa)
            self.assertTrue(ok_oa, msg_oa)
            self.assertEqual(brain.get_key("openai"), dummy_oa)
            self.assertNotIn("openai", brain._custom_providers_map())

            # TOML export must contain env-var names only, never key values.
            toml_out = byo_config.export_aero_core_toml_snippet(brain)
            self.assertIn("DEEPSEEK_API_KEY", toml_out)
            self.assertIn("ANTHROPIC_API_KEY", toml_out)
            self.assertNotIn(dummy_ds, toml_out)
            self.assertNotIn(dummy_ant, toml_out)
            self.assertNotIn(dummy_oa, toml_out)

            ok_rm, _ = byo_config.remove_byo_provider(brain, "deepseek", delete_key=True)
            self.assertTrue(ok_rm)
            self.assertNotIn("deepseek", brain._custom_providers_map())

    def test_url_guard_and_env_allowlist_refusal(self) -> None:
        from local_agent import byo_config

        with tempfile.TemporaryDirectory() as td:
            brain = self._make_brain(td, {})
            # Cleartext remote HTTP must be rejected.
            ok_http, msg_http = byo_config.configure_byo_provider(
                brain, "openai-compatible", base_url="http://evil.example.com/v1", model="m1"
            )
            self.assertFalse(ok_http)
            self.assertIn("https://", msg_http)

            # Dangerous or non-allowlisted env var names must be rejected.
            for bad_env in ("PATH", "LD_PRELOAD", "AWS_SECRET_ACCESS_KEY", "GITHUB_TOKEN", "SECRET_KEY"):
                ok_env, msg_env = byo_config.configure_byo_provider(
                    brain,
                    "myapi",
                    base_url="https://api.example.com/v1",
                    model="m1",
                    api_key_env=bad_env,
                )
                self.assertFalse(ok_env, msg=f"Should reject env var {bad_env}")
                self.assertTrue(msg_env)

    def test_cwd_config_untrusted_parity(self) -> None:
        from local_agent import byo_config

        required = {"base_urls", "keys", "key_envs", "provider", "allowed_providers"}
        self.assertTrue(required.issubset(core_config.CWD_CONFIG_UNTRUSTED))
        self.assertTrue(byo_config.verify_cwd_trust_guards())

    def test_probe_byo_provider_openai_and_anthropic_mocked(self) -> None:
        from local_agent import byo_config

        dummy_ds = "sk-" + "DummyDeepSeekProbeKey1234"
        dummy_ant = "sk-" + "ant-api03-DummyProbeKey12345"
        with tempfile.TemporaryDirectory() as td:
            brain = self._make_brain(td, {})
            byo_config.configure_byo_provider(brain, "deepseek", model="deepseek-chat", api_key=dummy_ds)
            byo_config.configure_byo_provider(brain, "anthropic", model="claude-sonnet-4-20250514", api_key=dummy_ant)

            calls: list[tuple[str, dict, dict]] = []

            def fake_post(url: str, *, headers: dict, json: dict, timeout: float):  # noqa: A002
                calls.append((url, dict(headers), dict(json)))
                if url.endswith("/messages"):
                    return _FakeResp(200, {"content": [{"type": "text", "text": "ok"}]})
                return _FakeResp(200, {"choices": [{"message": {"content": "ok"}}]})

            with mock.patch("local_agent.byo_config.httpx.post", side_effect=fake_post):
                res_ds = byo_config.probe_byo_provider(brain, "deepseek")
                res_ant = byo_config.probe_byo_provider(brain, "anthropic")

            self.assertTrue(res_ds["ok"])
            self.assertEqual(res_ds["protocol"], "openai-compatible")
            self.assertTrue(res_ant["ok"])
            self.assertEqual(res_ant["protocol"], "anthropic")
            ant_call = next(c for c in calls if c[0].endswith("/messages"))
            self.assertEqual(ant_call[1].get("x-api-key"), dummy_ant)
            self.assertEqual(ant_call[1].get("anthropic-version"), "2023-06-01")
            self.assertNotIn(dummy_ds, json.dumps(res_ds))
            self.assertNotIn(dummy_ant, json.dumps(res_ant))

            # Error path scrubs secrets.
            def fake_err(url: str, *, headers: dict, json: dict, timeout: float):  # noqa: A002
                return _FakeResp(401, text=f"Invalid key Bearer {dummy_ds}")

            with mock.patch("local_agent.byo_config.httpx.post", side_effect=fake_err):
                bad = byo_config.probe_byo_provider(brain, "deepseek")
            self.assertFalse(bad["ok"])
            self.assertNotIn(dummy_ds, json.dumps(bad))

    def test_cli_brain_byo_subcommands_json(self) -> None:
        dummy_ds = "sk-" + "DummyCliDeepSeekKey123456"
        with tempfile.TemporaryDirectory() as td:
            brain = self._make_brain(td, {})
            with mock.patch("local_agent.cli._make_brain", return_value=brain):
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    rc = cli.main(["brain", "byo", "presets", "--json"])
                self.assertEqual(rc, 0)
                payload = json.loads(out.getvalue())
                self.assertTrue(payload["ok"])
                self.assertIn("anthropic", {p["name"] for p in payload["data"]})

                # Add via stdin key (never CLI arg echo)
                out = io.StringIO()
                with mock.patch("sys.stdin", io.StringIO(dummy_ds + "\n")), contextlib.redirect_stdout(out):
                    rc = cli.main(["brain", "byo", "add", "deepseek", "--model", "deepseek-chat", "--stdin", "--json"])
                self.assertEqual(rc, 0)
                add_data = json.loads(out.getvalue())
                self.assertTrue(add_data["ok"])
                self.assertNotIn(dummy_ds, out.getvalue())

                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    rc = cli.main(["brain", "byo", "list", "--json"])
                self.assertEqual(rc, 0)
                self.assertNotIn(dummy_ds, out.getvalue())
                names = {r["name"] for r in json.loads(out.getvalue())["data"]}
                self.assertIn("deepseek", names)

                out = io.StringIO()
                with mock.patch("local_agent.byo_config.httpx.post", return_value=_FakeResp(200, {"choices": [{"message": {"content": "ok"}}]})), contextlib.redirect_stdout(out):
                    rc = cli.main(["brain", "byo", "test", "deepseek", "--json"])
                self.assertEqual(rc, 0)
                self.assertTrue(json.loads(out.getvalue())["data"]["ok"])

                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    rc = cli.main(["brain", "byo", "remove", "deepseek", "--delete-key", "--json"])
                self.assertEqual(rc, 0)
                self.assertTrue(json.loads(out.getvalue())["ok"])


if __name__ == "__main__":
    unittest.main()
