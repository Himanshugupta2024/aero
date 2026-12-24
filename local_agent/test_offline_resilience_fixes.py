"""Regression tests for offline resilience fixes (Ollama error tags, conhost mic meter, DNS cooldown)."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_agent import runner_stt, terminal_ui
from local_agent.app_index import AppIndex
from local_agent.brain import AeroBrain
from local_agent.memory import MemoryStore
from local_agent.router import IntentRouter


class TestOfflineResilienceFixes(unittest.TestCase):
    def test_ollama_classify_uses_2048_ctx_18s_timeout_and_preserves_error_tag(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            br = AeroBrain(env_path=root / ".env", config_path=root / "b.json", environ={}, mode="ollama")
            r = IntentRouter(AppIndex(), brain=br, memory=MemoryStore(path=root / "m.sqlite"))
            seen: dict = {}

            def fake_urlopen(req, timeout=0):
                seen["timeout"] = timeout
                seen["body"] = json.loads(req.data.decode("utf-8"))
                raise TimeoutError("timed out")

            with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
                out = r._ollama_classify("open video folder", llm_url="http://127.0.0.1:11434/api/chat", model="qwen3.5:2b")

            self.assertIsNone(out)
            self.assertEqual(seen["timeout"], 18.0)
            self.assertEqual(seen["body"]["options"]["num_ctx"], 2048)
            self.assertEqual(r._last_ollama_error, "timeout")

            # AeroBrain.ask_json surfaces callback's real error tag instead of blind "invalid JSON output".
            def _cb():
                res = r._ollama_classify("x", llm_url="http://127.0.0.1:11434/api/chat", model="qwen3.5:2b")
                _cb.last_error = r._last_ollama_error
                return res

            _cb.last_error = ""

            with mock.patch("urllib.request.urlopen", side_effect=TimeoutError("timed out")):
                data, _model = br.ask_json("x", ollama_fn=_cb)
            self.assertIsNone(data)
            self.assertIn("timeout", br.last_error_summary)
            self.assertNotIn("invalid JSON output", br.last_error_summary)

    def test_terminal_mic_meter_uses_ascii_on_windows_conhost(self) -> None:
        env = dict(os.environ)
        env.pop("WT_SESSION", None)
        env.pop("TERM_PROGRAM", None)
        env.pop("AERO_MIC_UNICODE", None)
        env.pop("AERO_MIC_ASCII", None)
        with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(os, "name", "nt"):
            m = terminal_ui.TerminalMicMeter(width=10, use_color=False, enabled=True)
            self.assertFalse(m.unicode_ok)
            line = m.format_line(-50.0, label="WAKE:sherpa")
            self.assertTrue(all(ord(ch) < 128 for ch in line), repr(line))

        with mock.patch.dict(os.environ, {**env, "WT_SESSION": "wt-1"}, clear=True), mock.patch.object(os, "name", "nt"):
            m2 = terminal_ui.TerminalMicMeter(width=10, use_color=False, enabled=True)
            self.assertTrue(m2.unicode_ok)

    def test_dns_error_uses_90s_stt_cooldown(self) -> None:
        self.assertEqual(runner_stt._stt_cooldown_seconds("network", "ConnectError: [Errno 11001] getaddrinfo failed"), 90.0)
        self.assertEqual(runner_stt._stt_cooldown_seconds("network", "RemoteProtocolError: closed"), 30.0)


if __name__ == "__main__":
    unittest.main()
