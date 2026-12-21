"""Offline regression tests for Phase 3A: ask_tool_call fixes + live MCP DesktopAction adapter."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_agent import brain as brain_mod
from local_agent import mcp_desktop_server as mds
from local_agent.brain import AeroBrain, BrainReply
from local_agent.desktop_action import DesktopAction, DesktopTarget, RiskLevel, TargetKind, WindowBinding
from local_agent.models import ExecutionResult


_SPECS = [{"name": "files.list", "description": "List files", "params": {"folder": "str"}}]


class TestPhase3ABrainToolCalls(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.cfg_path = self.root / "brain.json"
        self.env_path = self.root / ".env"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _make_brain(self, cfg: dict, env: dict[str, str]) -> AeroBrain:
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        return AeroBrain(env_path=self.env_path, config_path=self.cfg_path, environ=dict(env), mode=cfg.get("mode", "auto"))

    def test_openrouter_and_custom_provider_tool_calls(self) -> None:
        br = self._make_brain(
            {"mode": "openrouter", "openrouter_model": "meta/test"},
            {"OPENROUTER_API_KEY": "sk-or-test-key-123456"},
        )
        br._cooldown_until["openrouter"] = 999999.0
        resp = {"choices": [{"message": {"tool_calls": [{"function": {"name": "files__list", "arguments": '{"folder":"Downloads"}'}}]}}]}
        with mock.patch.object(brain_mod, "_http_post_json", return_value=(200, resp, "")), mock.patch.object(br, "_is_cooled_down", return_value=False):
            cand, prov = br.ask_tool_call("list", specs=_SPECS)
        self.assertIsNotNone(cand)
        self.assertIn("openrouter:", prov)
        self.assertNotIn("openrouter", br._cooldown_until)

        br_c = self._make_brain(
            {
                "mode": "auto",
                "custom_providers": {
                    "myvllm": {
                        "base_url": "http://127.0.0.1:8000/v1",
                        "model": "qwen-local",
                        "api_key_env": "MY_VLLM_API_KEY",
                        "enabled": True,
                    }
                },
            },
            {"MY_VLLM_API_KEY": "local-key-123456"},
        )
        with (
            mock.patch.object(br_c, "_provider_order", return_value=["custom:myvllm"]),
            mock.patch.object(brain_mod, "_http_post_json", return_value=(200, resp, "")),
        ):
            cand_c, prov_c = br_c.ask_tool_call("list", specs=_SPECS)
        self.assertIsNotNone(cand_c)
        self.assertIn("custom:myvllm:qwen-local", prov_c)

    def test_validation_failure_falls_through_to_next_provider(self) -> None:
        br = self._make_brain(
            {"mode": "auto", "groq_model": "qwen/qwen3.8-27b", "gemini_model": "gemini-2.5-flash-lite"},
            {"GROQ_API_KEY": "gsk_" + "1234567890abcdefghijklmn", "GEMINI_API_KEY": "AIzaSyTestKey123456789012345678"},
        )
        seen_urls: list[str] = []

        def _fake_post(url, _hdrs, _payload, **_kw):
            seen_urls.append(url)
            if "groq" in url:
                return 200, {"choices": [{"message": {"content": '{"bad": true}'}}]}, ""
            return 200, {"candidates": [{"content": {"parts": [{"functionCall": {"name": "files__list", "args": {"folder": "Docs"}}}]}}]}, ""

        def _val(obj):
            return (True, "ok") if obj.get("skill") == "files.list" or obj.get("action") == "files.list" else (False, "missing skill")

        with (
            mock.patch.object(br, "_provider_order", return_value=["groq", "gemini"]),
            mock.patch.object(brain_mod, "_http_post_json", side_effect=_fake_post),
        ):
            cand, prov = br.ask_tool_call("list docs", specs=_SPECS, validator_fn=_val)
        self.assertIsNotNone(cand)
        self.assertIn("gemini:", prov)
        self.assertEqual(len(seen_urls), 2)

    def test_ollama_num_ctx_clear_cooldown_and_local_400_fallback(self) -> None:
        br = self._make_brain({"mode": "ollama", "ollama_model": "qwen3.5:2b"}, {})
        captured: dict = {}
        ok_resp = {"message": {"tool_calls": [{"function": {"name": "files__list", "arguments": {"folder": "Desktop"}}}]}}

        def _fake_post(_url, _hdrs, payload, **_kw):
            captured.update(payload)
            return 200, ok_resp, ""

        br._cooldown_until["ollama"] = 999999.0
        with mock.patch.object(br, "_is_cooled_down", return_value=False), mock.patch.object(brain_mod, "_http_post_json", side_effect=_fake_post):
            cand, prov = br.ask_tool_call("list", specs=_SPECS)
        self.assertIsNotNone(cand)
        self.assertIn("ollama:", prov)
        self.assertEqual(captured["options"]["num_ctx"], 2048)
        self.assertEqual(captured["keep_alive"], "5m")
        self.assertNotIn("ollama", br._cooldown_until)

        # HTTP 400 fallback delegates to ask_json (cooled cloud providers skipped) AND enforces validator_fn.
        with (
            mock.patch.object(brain_mod, "_http_post_json", return_value=(400, None, "does not support tools")),
            mock.patch.object(br, "ask_json", return_value=({"action": "call", "skill": "files.list", "params": {"folder": "Docs"}}, "ollama:qwen3.5:2b")) as m_aj,
        ):
            cand2, prov2 = br.ask_tool_call("list", specs=_SPECS)
        self.assertIsNotNone(cand2)
        self.assertIn(":json_fallback", prov2)
        m_aj.assert_called_once()

    def test_groq_stt_clamps_oversized_pcm(self) -> None:
        br = self._make_brain({"mode": "auto"}, {"GROQ_API_KEY": "gsk_" + "1234567890abcdefghijklmn"})
        captured_len: list[int] = []

        def _fake_mp(_url, _hdrs, _fields, file_tuple, **_kw):
            captured_len.append(len(file_tuple[2]))
            return 200, {"text": "hello"}, ""

        huge_pcm = b"\x00\x00" * (16000 * 35)  # 35s audio
        with mock.patch.object(brain_mod, "_http_post_multipart", side_effect=_fake_mp):
            rep = br.transcribe_audio_groq(huge_pcm, 16000)
        self.assertTrue(rep.ok)
        # 20s @ 16kHz 16-bit mono = 640,000 bytes + 44-byte WAV header.
        self.assertLessEqual(captured_len[0], 640_100)


class TestPhase3AMcpLiveExecutorAdapter(unittest.TestCase):
    def test_adapter_translations_and_defense_in_depth(self) -> None:
        bind = WindowBinding(hwnd=1, process_exe=r"C:\Windows\notepad.exe", title_fingerprint="abcd1234", rect_screen=(100, 200, 1100, 800))
        tgt_xy = DesktopTarget(kind=TargetKind.VISUAL, binding=bind, norm_xy=(0.5, 0.5))
        it_xy = mds._desktop_action_to_intent(DesktopAction("a1", "s1", "mcp_external", "click", target=tgt_xy))
        self.assertEqual((it_xy.kind, it_xy.args["x"], it_xy.args["y"]), ("click_xy", 600, 500))

        fake_ex = mock.Mock()
        fake_ex.run_one.return_value = ExecutionResult(True, "Opened", verified=True)
        fake_ex._click_at.return_value = ExecutionResult(True, "Clicked", verified=True)
        rt = mds.attach_live_executor(mds.DesktopRuntime(), executor=fake_ex)

        # Normal reversible action dispatches cleanly.
        out_ok = rt.execute_action_fn(DesktopAction("a2", "s1", "mcp_external", "open_app", params={"name": "notepad"}))
        self.assertEqual(out_ok["status"], "ok")
        self.assertTrue(out_ok["verification"]["verified"])

        # Defense-in-depth blocks password fill & unapproved irreversible click.
        out_pw = rt.execute_action_fn(DesktopAction("a3", "s1", "mcp_external", "fill", params={"field": "Password", "text": "x"}))
        self.assertEqual(out_pw["status"], "blocked_policy")
        out_pay = rt.execute_action_fn(DesktopAction("a4", "s1", "mcp_external", "click", params={"query": "Pay Now"}, risk_level=RiskLevel.REVERSIBLE_LOCAL))
        self.assertEqual(out_pay["status"], "approval_required")

        self.assertEqual(mds._monitor_dpi_for_hwnd(0), 96)


if __name__ == "__main__":
    unittest.main()
