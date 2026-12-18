"""Offline isolated unit tests for terminal_ui.py and REPL /keys integration."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_agent import cli
from local_agent.brain import AeroBrain, remove_env_key, save_env_key
from local_agent.router import IntentRouter
from local_agent.terminal_ui import (
    _read_masked_secret,
    render_startup_banner,
    run_home_menu,
    run_keys_wizard,
    select_menu,
    strip_ansi,
)


class TestTerminalUI(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.env_path = self.root / ".env"
        self.cfg_path = self.root / "brain.json"
        self.brain = AeroBrain(env_path=self.env_path, config_path=self.cfg_path, environ={}, mode="auto")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_truecolor_banner_layout_and_missing_key_nudge(self) -> None:
        out = render_startup_banner(
            self.brain,
            cwd=r"C:\Users\Demo",
            resource_line="RAM: 3200/16167 MB free",
            width=96,
            color=True,
        )
        self.assertIn("\x1b[38;2;", out)
        self.assertIn("▀", out)
        self.assertIn("┃", out)
        plain = strip_ansi(out)
        self.assertIn("Aero CLI 3.0", plain)
        self.assertIn("C:/Users/Demo", plain)
        self.assertIn("RAM: 3200/16167 MB free", plain)
        self.assertIn("Run /keys", plain)

    def test_banner_never_leaks_secret_and_plain_fallback(self) -> None:
        fake_key = "AQ.FakeGeminiSecretKey1234567890XYZ"
        self.brain.environ["GEMINI_API_KEY"] = fake_key
        out_color = render_startup_banner(self.brain, width=96, color=True)
        self.assertNotIn(fake_key, out_color)
        self.assertIn("Gemini=SET", strip_ansi(out_color))
        self.assertIn("Ctrl+Alt+Space", strip_ansi(out_color))

        # Plain-text / narrow fallback emits zero ANSI codes.
        out_plain = render_startup_banner(self.brain, width=96, color=False)
        self.assertNotIn("\x1b[", out_plain)
        self.assertIn("[A]  Aero CLI 3.0", out_plain)
        self.assertNotIn(fake_key, out_plain)

        out_narrow = render_startup_banner(self.brain, width=40, color=True)
        self.assertNotIn("\x1b[", out_narrow)

        with mock.patch.dict(os.environ, {"NO_COLOR": "1"}, clear=False):
            out_nc = render_startup_banner(self.brain, width=96, color=None)
            self.assertNotIn("\x1b[", out_nc)

    def test_keys_wizard_saves_masked_cancels_and_rejects_bad_choice(self) -> None:
        fake_secret = "AIzaSyMockGeminiKey9876543210ABC"
        fake_custom_secret = "sk-custom-multimodal-9999999999"
        printed: list[str] = []
        choices = iter([
            "bogus",
            "1",      # add gemini
            "2",      # cancel groq
            "c",      # add custom multimodal provider
            "qwenvl",
            "https://api.example.com/v1",
            "qwen/qwen2.5-vl-72b",
            "y",
            "r",      # remove gemini key
            "gemini",
            "d",      # remove custom provider + delete key
            "qwenvl",
            "y",
            "q",
        ])
        secrets = iter([fake_secret, "", fake_custom_secret])
        saved = run_keys_wizard(
            self.brain,
            input_fn=lambda _p: next(choices),
            secret_fn=lambda _p: next(secrets),
            print_fn=printed.append,
        )
        self.assertEqual(saved, 4)
        joined = "\n".join(printed)
        self.assertIn("Invalid choice", joined)
        self.assertIn("aistudio.google.com/apikey", joined)
        self.assertIn("Saved GEMINI_API_KEY", joined)
        self.assertIn("Added custom provider 'qwenvl'", joined)
        self.assertIn("vision+text", joined)
        self.assertIn("Removed GEMINI_API_KEY", joined)
        self.assertIn("Removed custom provider 'qwenvl'", joined)
        self.assertNotIn(fake_secret, joined)
        self.assertNotIn(fake_custom_secret, joined)
        self.assertEqual(self.brain.get_key("gemini"), "")
        self.assertEqual(self.brain.list_custom_providers(), [])

    def test_remove_env_key_and_custom_multimodal_provider_routing(self) -> None:
        # Comments and unrelated env vars survive add/remove intact.
        self.env_path.write_text("# comment\nKEEP_ME=ok\n", encoding="utf-8")
        save_env_key("gemini", "AIzaSyKeepTest1234567890", env_path=self.env_path, environ=self.brain.environ)
        removed, var = remove_env_key("gemini", env_path=self.env_path, environ=self.brain.environ)
        self.assertTrue(removed)
        self.assertEqual(var, "GEMINI_API_KEY")
        env_txt = self.env_path.read_text(encoding="utf-8")
        self.assertIn("# comment", env_txt)
        self.assertIn("KEEP_ME=ok", env_txt)
        self.assertNotIn("GEMINI_API_KEY", env_txt)
        with self.assertRaises(ValueError):
            remove_env_key("bad name!", env_path=self.env_path, environ=self.brain.environ)

        # Reject non-ASCII / Hindi / short / wrong-prefix keys before writing .env.
        for prov, bad_key in (
            ("openrouter", "अàकब12345"),
            ("openrouter", "not-an-openrouter-key-123456"),
            ("groq", "wrong_prefix_1234567890123"),
            ("gemini", "short"),
            ("openai", "wrong_openai_1234567890"),
        ):
            with self.assertRaises(ValueError, msg=f"{prov}:{bad_key}"):
                save_env_key(prov, bad_key, env_path=self.env_path, environ=self.brain.environ)

        # Reject insecure http remote URLs and built-in name shadowing.
        with self.assertRaises(ValueError):
            self.brain.add_custom_provider("deepseek", "http://evil.example.com/v1", "ds-chat")
        with self.assertRaises(ValueError):
            self.brain.add_custom_provider("gemini", "https://api.example.com/v1", "m1")

        # Register 1 text-only + 1 multimodal custom API; ensure keys live ONLY in .env, never brain.json.
        self.brain.add_custom_provider(
            "deepseek", "https://api.deepseek.com/v1", "deepseek-chat", supports_vision=False, api_key="sk-ds-fake-11111111"
        )
        self.brain.add_custom_provider(
            "qwenvl", "https://api.qwen.example/v1", "qwen-vl-max", supports_vision=True, api_key="sk-qv-fake-22222222"
        )
        cfg_txt = self.cfg_path.read_text(encoding="utf-8")
        self.assertNotIn("sk-ds-fake-11111111", cfg_txt)
        self.assertNotIn("sk-qv-fake-22222222", cfg_txt)
        self.assertIn("sk-ds-fake-11111111", self.brain._active_secrets())
        self.assertIn("sk-qv-fake-22222222", self.brain._active_secrets())

        # Vision chain includes multimodal custom provider, skips text-only custom provider.
        vis_chain = self.brain.provider_chain(for_vision=True)
        self.assertIn("custom:qwenvl", vis_chain)
        self.assertNotIn("custom:deepseek", vis_chain)
        txt_chain = self.brain.provider_chain(for_vision=False)
        self.assertIn("custom:deepseek", txt_chain)
        self.assertIn("custom:qwenvl", txt_chain)

        # Custom multimodal call sends OpenAI image_url data URL.
        seen_payloads: list[dict] = []

        def _fake_post(url, headers, payload, *, timeout_s=14.0, secrets=()):
            seen_payloads.append({"url": url, "payload": payload})
            return 200, {"choices": [{"message": {"content": "Saw the screenshot"}}]}, ""

        with mock.patch("local_agent.brain._http_post_json", side_effect=_fake_post):
            rep = self.brain.ask("what is this?", image_png=b"\x89PNGdemo", task_type="vision")
        self.assertTrue(rep.ok)
        self.assertEqual(rep.provider, "custom:qwenvl")
        self.assertEqual(seen_payloads[0]["url"], "https://api.qwen.example/v1/chat/completions")
        content = seen_payloads[0]["payload"]["messages"][0]["content"]
        self.assertEqual(content[1]["type"], "image_url")
        self.assertTrue(content[1]["image_url"]["url"].startswith("data:image/png;base64,"))

        # Banner shows custom multimodal count cleanly.
        banner = strip_ansi(render_startup_banner(self.brain, width=96, color=True))
        self.assertIn("Custom=2(1V)", banner)

        # Remove provider with delete_key=True cleans both brain.json and .env.
        ok_rm, _ = self.brain.remove_custom_provider("qwenvl", delete_key=True)
        self.assertTrue(ok_rm)
        self.assertEqual(self.brain.get_key("qwenvl"), "")
        self.assertNotIn("QWENVL_API_KEY", self.env_path.read_text(encoding="utf-8"))

    def test_runner_standby_prints_aero_banner(self) -> None:
        import asyncio
        import contextlib
        import io
        from local_agent.runner import _run_voice

        buf = io.StringIO()

        async def _empty_stream():
            if False:
                yield (b"", 16000)

        with (
            mock.patch("local_agent.runner._active_input_device_label", return_value="IN[2] Headset (realme Buds Air7)"),
            contextlib.redirect_stdout(buf),
        ):
            rc = asyncio.run(
                _run_voice(
                    use_overlay=False,
                    standby=True,
                    audio_source=_empty_stream(),
                    stt=mock.Mock(),
                    router=IntentRouter(brain=self.brain),
                    use_llm=False,
                    use_tts=False,
                )
            )
        self.assertEqual(rc, 0)
        out = strip_ansi(buf.getvalue())
        self.assertIn("Aero CLI 3.0 · Standby", out)
        self.assertIn("realme Buds Air7", out)
        self.assertIn("Aero, Himanshu here", out)
        self.assertIn("/keys", out)

    def test_arrow_key_select_menu_and_home_menu_and_keys_wizard(self) -> None:
        # Down -> Down -> Up -> Enter selects index 1; wrap-around Up from 0 selects last.
        keys1 = iter(["down", "down", "up", "enter"])
        idx1 = select_menu("Pick", [("A", "1"), ("B", "2"), ("C", "3")], key_reader=lambda: next(keys1), print_fn=lambda _s: None, color=False)
        self.assertEqual(idx1, 1)

        keys_wrap = iter(["up", "enter"])
        idx_wrap = select_menu("Pick", [("A", ""), ("B", ""), ("C", "")], key_reader=lambda: next(keys_wrap), print_fn=lambda _s: None, color=False)
        self.assertEqual(idx_wrap, 2)

        keys_esc = iter(["down", "esc"])
        self.assertIsNone(select_menu("Pick", [("A", ""), ("B", "")], key_reader=lambda: next(keys_esc), print_fn=lambda _s: None, color=False))

        keys_digit = iter(["2"])
        self.assertEqual(select_menu("Pick", [("A", ""), ("B", "")], key_reader=lambda: next(keys_digit), print_fn=lambda _s: None, color=False), 1)

        # Home menu: navigate to API Keys (index 2) -> add Gemini (index 0) -> Done (index 6) -> Start Standby (index 0).
        nav = iter([
            "down", "down", "enter",        # Home -> API Keys & Multimodal Models
            "enter",                        # Keys -> Gemini (first row)
            "up", "enter",                  # Keys -> Done / Back (last row)
            "enter",                        # Home -> Start Standby Voice (index 0)
        ])
        out_lines: list[str] = []
        choice = run_home_menu(
            self.brain,
            key_reader=lambda: next(nav),
            secret_fn=lambda _p: "AIzaSyArrowMenuKey123456789",
            print_fn=out_lines.append,
            color=False,
        )
        self.assertEqual(choice, "standby")
        self.assertEqual(self.brain.get_key("gemini"), "AIzaSyArrowMenuKey123456789")
        joined = "\n".join(out_lines)
        self.assertIn("API Keys & Multimodal Models", joined)
        self.assertNotIn("AIzaSyArrowMenuKey123456789", joined)

    def test_masked_secret_asterisks_backspace_ctrl_v_and_esc(self) -> None:
        import io

        buf = io.StringIO()
        seq = iter(["a", "b", "x", "\x08", "\x16", "\r"])
        val = _read_masked_secret(
            "Key: ",
            key_fn=lambda: next(seq),
            clipboard_fn=lambda: "YZ12\r\n",
            stream=buf,
        )
        self.assertEqual(val, "abYZ12")
        self.assertNotIn("ab", buf.getvalue())
        self.assertNotIn("YZ12", buf.getvalue())
        self.assertIn("****", buf.getvalue())
        self.assertIn("\b \b", buf.getvalue())

        buf_esc = io.StringIO()
        seq_esc = iter(["a", "b", "\x1b"])
        self.assertEqual(_read_masked_secret("Key: ", key_fn=lambda: next(seq_esc), stream=buf_esc), "")

    def test_dispatch_slash_keys(self) -> None:
        args = cli.build_parser().parse_args([])
        router = mock.Mock(spec=IntentRouter)
        self.assertEqual(cli._dispatch_slash("/keys", args, router), "keys")
        self.assertIn("/keys", cli._REPL_HELP)
        for cmd_line, expected_cmd in (
            ("/plan", ["plan"]),
            ("/plan open whatsapp and send a message to shubhank hello", ["plan", "open", "whatsapp", "and", "send", "a", "message", "to", "shubhank", "hello"]),
            ("/news india --lang hi", ["news", "india", "--lang", "hi"]),
            ("/research AI tools --save", ["research", "AI", "tools", "--save"]),
            ("/yt dQw4w9WgXcQ", ["yt", "dQw4w9WgXcQ"]),
            ("/clips list", ["clips", "list"]),
            ("/resources", ["resources"]),
            ("/audit --limit 5", ["audit", "--limit", "5"]),
            ("/project list", ["project", "list"]),
            ("/search invoice", ["search", "invoice"]),
        ):
            argv = cli._dispatch_slash(cmd_line, args, router)
            self.assertEqual(argv, expected_cmd, cmd_line)
            parsed = cli.build_parser().parse_args(argv)
            self.assertEqual(parsed.command, expected_cmd[0])

        # Bare "voice" inside Aero> REPL routes to Aero voice (never Windows Voice Access app).
        import asyncio
        import contextlib
        import io

        inputs = iter(["voice", "exit"])
        args_repl = cli.build_parser().parse_args(["--no-overlay", "--no-speak"])
        with (
            mock.patch("builtins.input", side_effect=lambda _p="": next(inputs)),
            mock.patch("local_agent.cli.acquire_voice_mutex", return_value=123),
            mock.patch("local_agent.cli.release_voice_mutex"),
            mock.patch("local_agent.cli._run_voice", new_callable=mock.AsyncMock, return_value=0) as rv_mock,
            mock.patch("local_agent.cli._run_text_cli", new_callable=mock.AsyncMock) as rt_mock,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            rc = asyncio.run(cli._run_slash_repl(args_repl))
        self.assertEqual(rc, 0)
        rv_mock.assert_awaited_once()
        rt_mock.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
