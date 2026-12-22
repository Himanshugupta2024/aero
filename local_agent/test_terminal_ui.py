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
        self.assertIn("Aero CLI 1.0.0", plain)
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
        self.assertIn("[A]  Aero CLI 1.0.0", out_plain)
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
        self.assertIn("Aero CLI 1.0.0 · Standby", out)
        self.assertIn("realme Buds Air7", out)
        self.assertIn("Hey Aero", out)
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

        # Home menu: 'r' refresh -> '7' (API Keys & Multimodal Models) -> add Gemini -> Done -> '1' (Start Standby).
        nav = iter([
            "refresh",                      # Home -> live pulse refresh
            "7",                            # Home -> API Keys & Multimodal Models (index 6)
            "enter",                        # Keys -> Gemini (first row)
            "up", "enter",                  # Keys -> Done / Back (last row)
            "1",                            # Home -> Start Standby Voice (index 0)
        ])
        out_lines: list[str] = []
        fake_pulse = {
            "build": "20:50",
            "double_space": True,
            "whisper_up": True,
            "ollama_up": True,
            "mic_short": "IN[1] Intel",
            "mcp_count": 7,
            "approvals_n": 1,
            "missions_active": 0,
            "job_label": "AutoCAD (Mohali)",
            "attention": "Saved mic 'realme Buds Air7' offline (WDM-KS only) -> press 6 to check",
            "live_line": "Live    : Mic IN[1] Intel · Whisper ON · Ollama ON · MCP 7 cfg",
            "pending_line": "Pending : 1 approval · 0 active missions · Jobs: AutoCAD (Mohali)",
        }
        choice = run_home_menu(
            self.brain,
            resource_line="RAM: 4500/16167 MB free (72.0% used) | VRAM: 3500/4096 MB free",
            key_reader=lambda: next(nav),
            secret_fn=lambda _p: "AIzaSyArrowMenuKey123456789",
            print_fn=out_lines.append,
            color=False,
            pulse_fn=lambda _b: fake_pulse,
            width=126,
        )
        self.assertEqual(choice, "standby")
        self.assertEqual(self.brain.get_key("gemini"), "AIzaSyArrowMenuKey123456789")
        joined = "\n".join(out_lines)
        self.assertIn("API Keys & Multimodal Models", joined)
        self.assertIn("VOICE", joined)
        self.assertIn("WORKSPACE", joined)
        self.assertIn("SETUP & HEALTH", joined)
        self.assertIn("Double-Space: on", joined)
        self.assertIn("Build 20:50", joined)
        self.assertIn("r refresh", joined)
        self.assertIn("Esc/q exit", joined)
        self.assertIn("/ palette", joined)
        self.assertNotIn("AIzaSyArrowMenuKey123456789", joined)

    def test_command_center_bars_responsive_ascii_and_palette(self) -> None:
        from local_agent.resources import get_commit_totals
        from local_agent.terminal_ui import (
            _format_provider_pills,
            _pick_full_mic_name,
            _render_meter_bar,
            _resolve_palette_command,
            render_command_center_frame,
        )

        # 1. Exact progress bar math, thresholds & zero approximation when total missing.
        b_ok = _render_meter_bar("RAM", 16384, 8192, bar_w=10, use_color=True, unicode_ok=True)
        self.assertIn("\x1b[38;2;34;197;94m", b_ok)
        self.assertIn("50.0%", strip_ansi(b_ok))
        b_warn = _render_meter_bar("VRAM", 4096, 819, bar_w=10, use_color=True, unicode_ok=True)
        self.assertIn("\x1b[38;2;245;158;11m", b_warn)
        b_err = _render_meter_bar("Commit", 20480, 1024, bar_w=10, use_color=True, unicode_ok=True)
        self.assertIn("\x1b[38;2;239;68;68m", b_err)
        b_miss = _render_meter_bar("Commit", 0, 2048, bar_w=10, use_color=False, unicode_ok=True)
        self.assertIn("total unavailable", b_miss)
        self.assertNotIn("%", b_miss)

        # 2. Full mic name prefers non-WDM-KS DirectSound/WASAPI name over MME 31-char truncation.
        full_mic = _pick_full_mic_name({
            "resolved_label": "IN[1] Microphone Array (Intel® Smart ",
            "variants": [
                {"host": "MME", "name": "Microphone Array (Intel® Smart"},
                {"host": "Windows DirectSound", "name": "Microphone Array (Intel® Smart Sound Technology for Digital Microphones)"},
                {"host": "Windows WDM-KS", "name": "Very Long Phantom Bluetooth WDM-KS Device Name"},
            ],
        })
        self.assertIn("Digital Microphones", full_mic)
        self.assertNotIn("WDM-KS", full_mic)

        # 3. Provider pills show cooldown without leaking secret values.
        self.brain.environ["GROQ_API_KEY"] = "gsk_SecretTokenNeverLeak12345"
        with mock.patch.object(
            self.brain,
            "provider_health_summary",
            return_value={"providers": {"groq": {"configured": True, "cooldown_s": 19}}},
        ):
            pills = _format_provider_pills(self.brain, use_color=True, unicode_ok=True)
        self.assertIn("Groq (19s)", strip_ansi(pills))
        self.assertNotIn("gsk_SecretToken", pills)

        # 4. Wide two-column (>=100 cols) vs narrow single-column (<100 cols) + ASCII fallback.
        pulse = {
            "build_stamp": "2026-12-19 20:55",
            "double_space": False,
            "whisper_up": True,
            "ollama_up": True,
            "ollama_model": "qwen3.5:2b",
            "mic_short": "IN[1] Intel",
            "mic_full": full_mic,
            "active_ai": "Groq openai/gpt-oss-20b",
            "mcp_count": 7,
            "approvals_n": 1,
            "missions_active": 2,
            "last_mission": "m-410081f1 · COMPLETED",
            "last_event": "20:51 sleep",
            "job_label": "AutoCAD (Mohali)",
            "attention": "",
            "live_line": "Live: Mic IN[1] Intel · Whisper ON",
            "pending_line": "Pending: 1 approval · 2 active",
            "ram_total_mb": 16167,
            "ram_avail_mb": 4500,
            "vram_total_mb": 4096,
            "vram_free_mb": 3500,
            "commit_total_mb": 20480,
            "commit_avail_mb": 2500,
        }
        opts = [("Start Standby Voice", "Wake word"), ("Exit", "Close")]
        grps = {0: "VOICE"}
        wide = strip_ansi(render_command_center_frame(self.brain, pulse, opts, grps, 0, width=120, color=True, unicode_ok=True))
        self.assertIn("Live Status", wide)
        self.assertIn("m-410081f1", wide)
        self.assertIn("Digital", wide)
        self.assertIn("Microphones)", wide)
        self.assertIn("Aero Command Center", wide)
        self.assertIn("2026-12-19 20:55", wide)

        narrow = strip_ansi(render_command_center_frame(self.brain, pulse, opts, grps, 0, width=80, color=False, unicode_ok=True))
        self.assertNotIn("┌─ Live Status", narrow)
        self.assertIn("VOICE", narrow)

        ascii_f = strip_ansi(render_command_center_frame(self.brain, pulse, opts, grps, 0, width=120, color=False, unicode_ok=False))
        self.assertIn("[#####", ascii_f)
        self.assertIn("+- Live Status", ascii_f)
        self.assertNotIn("█", ascii_f)

        # 5. '/' command palette resolution & interactive selection.
        self.assertEqual(_resolve_palette_command("/dash"), "dashboard")
        self.assertEqual(_resolve_palette_command("mic"), "mic")
        self.assertIsNone(_resolve_palette_command(""))
        pal_keys = iter(["palette"])
        pal_choice = run_home_menu(
            self.brain,
            key_reader=lambda: next(pal_keys),
            input_fn=lambda _p: "doctor",
            print_fn=lambda _s: None,
            color=False,
            pulse_fn=lambda _b: pulse,
            width=120,
        )
        self.assertEqual(pal_choice, "doctor")

        # 6. get_commit_totals returns real non-negative integers on Windows.
        ct, ca = get_commit_totals()
        self.assertGreaterEqual(ct, ca)
        self.assertGreaterEqual(ca, 0)

    def test_home_pulse_cooldown_badges_ollama_chain_and_ram_colors(self) -> None:
        from local_agent.terminal_ui import _colorize_resource_line, _compact_key_status, _active_model_label, collect_home_pulse

        self.brain.environ["GROQ_API_KEY"] = "gsk_FakeSecretValue1234567890"
        with mock.patch.object(
            self.brain,
            "provider_health_summary",
            return_value={"providers": {"groq": {"configured": True, "cooldown_s": 42}}},
        ):
            k_str, any_cloud = _compact_key_status(self.brain)
        self.assertTrue(any_cloud)
        self.assertIn("Groq=429(42s)", k_str)
        self.assertNotIn("gsk_FakeSecretValue", k_str)

        with mock.patch.object(self.brain, "provider_chain", return_value=["groq", "gemini", "openrouter", "ollama"]):
            lbl = _active_model_label(self.brain)
        self.assertIn("Ollama (local)", lbl)

        self.assertIn("\x1b[38;2;34;197;94m", _colorize_resource_line("RAM 70.0% used", use_color=True))
        self.assertIn("\x1b[38;2;245;158;11m", _colorize_resource_line("RAM 80.0% used", use_color=True))
        self.assertIn("\x1b[38;2;239;68;68m", _colorize_resource_line("RAM 92.0% used", use_color=True))

        p = collect_home_pulse(self.brain, tcp_probe=lambda port: port == 8178)
        self.assertTrue(p["whisper_up"])
        self.assertFalse(p["ollama_up"])
        self.assertIn("Whisper ON", p["live_line"])
        self.assertIn("Ollama off", p["live_line"])
        self.assertNotIn("gsk_FakeSecretValue", str(p))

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

    def test_disable_and_restore_quick_edit_mode(self) -> None:
        import ctypes
        from local_agent import terminal_ui

        terminal_ui._saved_console_input_mode = None
        orig_mode = 0x0040 | 0x0010 | 0x0004  # QuickEdit + Mouse + Echo
        state = {"mode": orig_mode}

        class _FakeK32:
            def __init__(self) -> None:
                self.GetStdHandle = mock.Mock(return_value=1234)
                self.GetConsoleMode = mock.Mock(side_effect=self._get_mode)
                self.SetConsoleMode = mock.Mock(side_effect=self._set_mode)

            def _get_mode(self, _h, out_ptr) -> int:
                out_ptr._obj.value = state["mode"]
                return 1

            def _set_mode(self, _h, val) -> int:
                state["mode"] = int(val)
                return 1

        fake_k32 = _FakeK32()
        with (
            mock.patch.object(terminal_ui.os, "name", "nt"),
            mock.patch.object(ctypes, "WinDLL", return_value=fake_k32),
        ):
            self.assertTrue(terminal_ui.disable_quick_edit_mode())
            self.assertEqual(state["mode"] & 0x0040, 0)
            self.assertNotEqual(state["mode"] & 0x0080, 0)
            self.assertNotEqual(state["mode"] & 0x0014, 0)
            self.assertTrue(terminal_ui.restore_console_input_mode())
            self.assertEqual(state["mode"], orig_mode)
            self.assertIsNone(terminal_ui._saved_console_input_mode)

    def test_overlay_apply_display_affinity_fallback(self) -> None:
        import ctypes
        from local_agent import overlay

        def _run_case(*, set_map: dict[int, tuple[int, int]], get_seq: list[tuple[int, int, int]]):
            set_calls: list[tuple[int, int]] = []
            get_calls: list[int] = []
            last_err = {"v": 0}
            get_iter = iter(get_seq)

            def _fake_set_wda(hwnd: int, flag: int) -> int:
                set_calls.append((int(hwnd), int(flag)))
                rc, err = set_map.get(int(flag), (1, 0))
                last_err["v"] = int(err)
                return rc

            def _fake_get_wda(hwnd: int, out_ptr) -> int:
                get_calls.append(int(hwnd))
                rc, val, err = next(get_iter)
                out_ptr._obj.value = int(val)
                last_err["v"] = int(err)
                return rc

            fake_u32 = mock.Mock()
            fake_u32.SetWindowDisplayAffinity = mock.Mock(side_effect=_fake_set_wda)
            fake_u32.GetWindowDisplayAffinity = mock.Mock(side_effect=_fake_get_wda)
            with (
                mock.patch.object(overlay.os, "name", "nt"),
                mock.patch.object(ctypes, "WinDLL", return_value=fake_u32),
                mock.patch.object(ctypes, "set_last_error", side_effect=lambda v: last_err.__setitem__("v", v)),
                mock.patch.object(ctypes, "get_last_error", side_effect=lambda: last_err["v"]),
            ):
                res = overlay._apply_display_affinity(4242)
            return res, set_calls, get_calls, fake_u32

        # 1. Exact readback match on WDA_EXCLUDEFROMCAPTURE -> ok=True, no warning.
        res, set_c, get_c, u32 = _run_case(
            set_map={overlay._WDA_EXCLUDEFROMCAPTURE: (1, 0)},
            get_seq=[(1, overlay._WDA_EXCLUDEFROMCAPTURE, 0)],
        )
        self.assertEqual(res, (True, overlay._WDA_EXCLUDEFROMCAPTURE, 0))
        self.assertEqual(set_c, [(4242, overlay._WDA_EXCLUDEFROMCAPTURE)])
        self.assertEqual(get_c, [4242])
        self.assertEqual(len(u32.SetWindowDisplayAffinity.argtypes), 2)
        self.assertEqual(len(u32.GetWindowDisplayAffinity.argtypes), 2)
        self.assertEqual(overlay.format_affinity_warning(*res), "")

        # 2. Fallback to WDA_MONITOR verified by readback -> ok=True, downgrade warning.
        res, set_c, get_c, _ = _run_case(
            set_map={
                overlay._WDA_EXCLUDEFROMCAPTURE: (0, 8),
                overlay._WDA_MONITOR: (1, 0),
            },
            get_seq=[(1, overlay._WDA_MONITOR, 0)],
        )
        self.assertEqual(res, (True, overlay._WDA_MONITOR, 8))
        self.assertEqual(set_c, [(4242, overlay._WDA_EXCLUDEFROMCAPTURE), (4242, overlay._WDA_MONITOR)])
        self.assertEqual(get_c, [4242])
        warn_fb = overlay.format_affinity_warning(*res)
        self.assertIn("WDA_MONITOR", warn_fb)
        self.assertIn("err=8", warn_fb)

        # 3. Silent downgrade: Set(WDA_EXCLUDEFROMCAPTURE) succeeds, readback reports WDA_MONITOR.
        res, set_c, get_c, _ = _run_case(
            set_map={
                overlay._WDA_EXCLUDEFROMCAPTURE: (1, 0),
                overlay._WDA_MONITOR: (1, 0),
            },
            get_seq=[(1, overlay._WDA_MONITOR, 0), (1, overlay._WDA_MONITOR, 0)],
        )
        self.assertEqual(res, (True, overlay._WDA_MONITOR, 0))
        self.assertEqual(set_c, [(4242, overlay._WDA_EXCLUDEFROMCAPTURE), (4242, overlay._WDA_MONITOR)])
        self.assertEqual(get_c, [4242, 4242])
        self.assertIn("downgraded", overlay.format_affinity_warning(*res).lower())

        # 4. Readback mismatch: Set succeeds, GetWindowDisplayAffinity reports WDA_NONE (0).
        res, set_c, get_c, _ = _run_case(
            set_map={
                overlay._WDA_EXCLUDEFROMCAPTURE: (1, 0),
                overlay._WDA_MONITOR: (1, 0),
            },
            get_seq=[(1, 0, 0), (1, 0, 0)],
        )
        self.assertEqual(res, (False, 0, 0))
        self.assertEqual(set_c, [(4242, overlay._WDA_EXCLUDEFROMCAPTURE), (4242, overlay._WDA_MONITOR)])
        self.assertEqual(get_c, [4242, 4242])
        warn_fail = overlay.format_affinity_warning(*res)
        self.assertIn("failed", warn_fail.lower())
        self.assertIn("0x0", warn_fail)

    def test_desktop_state_preserves_capture_and_egress_across_status_updates(self) -> None:
        import json
        import time
        from local_agent import desktop_state

        sp = self.root / "desktop_state.json"

        # Default read on missing file includes egress_provider == "" (never None).
        missing = desktop_state.read_desktop_state(path=sp, standby_alive=False)
        self.assertEqual(missing["egress_provider"], "")

        # Active cloud capture writes egress_provider as str.
        ok = desktop_state.publish_desktop_state(
            "SHARING SCREEN",
            "#e11d48",
            path=sp,
            state="cloud_sharing",
            capture={
                "state": "running",
                "fps": 4.5,
                "dropped_frames": 2,
                "cloud_sharing": True,
                "egress_provider": "gemini_live",
            },
        )
        self.assertTrue(ok)

        # Unrelated status update (capture=None, e.g. overlay.show_status) preserves all 5 fields.
        ok2 = desktop_state.publish_desktop_state(
            "Listening...",
            "#22c55e",
            path=sp,
            state="listening",
            capture=None,
        )
        self.assertTrue(ok2)
        snap = desktop_state.read_desktop_state(path=sp, standby_alive=True, stale_after_s=20.0)
        self.assertEqual(snap["label"], "Listening...")
        self.assertEqual(snap["capture_state"], "running")
        self.assertEqual(snap["capture_fps"], 4.5)
        self.assertEqual(snap["dropped_frames"], 2)
        self.assertTrue(snap["cloud_sharing"])
        self.assertEqual(snap["egress_provider"], "gemini_live")

        # Passing None for egress_provider normalizes to "" (never None).
        desktop_state.publish_desktop_state(
            "LIVE LOCAL",
            "#06b6d4",
            path=sp,
            state="capturing",
            capture={"state": "running", "fps": 2.0, "dropped_frames": 0, "cloud_sharing": False, "egress_provider": None},
        )
        raw_local = json.loads(sp.read_text(encoding="utf-8"))
        self.assertEqual(raw_local["egress_provider"], "")

        # Stale previous state is NOT preserved across capture=None.
        sp.write_text(
            json.dumps({
                "state": "cloud_sharing",
                "label": "SHARING SCREEN",
                "color": "#e11d48",
                "ts": time.time() - 60.0,
                "capture_state": "running",
                "capture_fps": 4.0,
                "dropped_frames": 1,
                "cloud_sharing": True,
                "egress_provider": "gemini_live",
            }),
            encoding="utf-8",
        )
        stale_read = desktop_state.read_desktop_state(path=sp, standby_alive=False, stale_after_s=20.0)
        self.assertEqual(stale_read["egress_provider"], "")
        desktop_state.publish_desktop_state("Aero Ready", "#38bdf8", path=sp, state="idle", capture=None)
        raw_after_stale = json.loads(sp.read_text(encoding="utf-8"))
        self.assertNotIn("capture_state", raw_after_stale)
        self.assertNotIn("cloud_sharing", raw_after_stale)
        self.assertEqual(raw_after_stale["egress_provider"], "")

    def test_egress_badge_formatting_layout_and_quick_bar_warning(self) -> None:
        import contextlib
        import io
        from local_agent import overlay, quick_bar

        self.assertEqual(overlay.format_egress_badge(False, ""), "")
        self.assertEqual(overlay.format_egress_badge(False, "   "), "")
        self.assertEqual(overlay.format_egress_badge(True, ""), "Screen → cloud")
        self.assertEqual(overlay.format_egress_badge(True, "gemini_live"), "Screen → gemini_live")
        self.assertEqual(overlay.format_egress_badge(False, "openai_gpt_live"), "Screen → openai_gpt_live")
        self.assertEqual(
            overlay.format_egress_badge(True, "very_long_provider_name_exceeding_limit", max_provider_len=16),
            "Screen → very_long_provid",
        )
        self.assertIsNone(overlay.render_egress_pill("", cloud_sharing=False))
        img = overlay.render_egress_pill("gemini_live", width=280, height=36, scale=1.0, cloud_sharing=True)
        self.assertIsNotNone(img)
        self.assertEqual(img.size, (280, 36))

        # Verify zero overlap with hwnd_pill and hwnd_gate (gy = pill_y + pill_h + 8).
        pill_x, pill_y, pill_w, pill_h = 884, 14, 380, 52
        gy = pill_y + pill_h + 8
        gh = 112
        ex_no_gate, ey_no_gate, ew, eh = overlay.compute_egress_pill_rect(
            pill_x, pill_y, pill_w, pill_h, scale=1.0, gate_visible=False, gate_h=gh
        )
        self.assertGreaterEqual(ey_no_gate, pill_y + pill_h)
        self.assertEqual(ex_no_gate + ew, pill_x + pill_w)
        ex_gate, ey_gate, _, _ = overlay.compute_egress_pill_rect(
            pill_x, pill_y, pill_w, pill_h, scale=1.0, gate_visible=True, gate_h=gh
        )
        self.assertGreaterEqual(ey_gate, gy + gh)
        self.assertGreaterEqual(ex_gate, pill_x)
        self.assertGreater(eh, 0)

        # Compact bar max width stays 580 px.
        self.assertLessEqual(quick_bar.compute_bar_bounds(1920, 1080)[2], 580)

        # quick_bar._apply_exclude_from_capture logs format_affinity_warning on downgrade.
        fake_root = mock.Mock()
        fake_root.winfo_id.return_value = 100
        fake_u32 = mock.Mock()
        fake_u32.GetParent.return_value = 200
        stderr_buf = io.StringIO()
        with (
            mock.patch.object(quick_bar.os, "name", "nt"),
            mock.patch.dict(os.environ, {"AERO_HUD_VISIBLE_IN_CAPTURE": "0"}, clear=False),
            mock.patch("ctypes.WinDLL", return_value=fake_u32),
            mock.patch.object(overlay, "_apply_display_affinity", return_value=(True, overlay._WDA_MONITOR, 8)),
            contextlib.redirect_stderr(stderr_buf),
        ):
            ok = quick_bar._apply_exclude_from_capture(fake_root)
        self.assertTrue(ok)
        self.assertIn("WDA_MONITOR", stderr_buf.getvalue())
        self.assertIn("hwnd=200", stderr_buf.getvalue())

    def test_runner_quick_edit_lifecycle_and_offline_mic_notice(self) -> None:
        import contextlib
        import io
        from local_agent import runner

        with (
            mock.patch("local_agent.terminal_ui.disable_quick_edit_mode", return_value=True) as dis_m,
            mock.patch("local_agent.terminal_ui.restore_console_input_mode", return_value=True) as res_m,
            mock.patch.object(runner, "acquire_voice_mutex", return_value=777),
            mock.patch.object(runner, "release_voice_mutex"),
            mock.patch.object(runner, "_run_voice", new_callable=mock.AsyncMock, return_value=0),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            rc = runner.main(["--standby", "--no-menu", "--no-overlay", "--no-speak"])
        self.assertEqual(rc, 0)
        dis_m.assert_called_once()
        res_m.assert_called_once()

        # Verify offline saved-mic notice appears in standby startup output.
        async def _empty_audio():
            if False:
                yield b"", 16000

        buf = io.StringIO()
        with (
            mock.patch.object(runner, "_active_input_device_label", return_value="IN[1] Intel Array (saved mic 'realme Buds Air7' offline)"),
            mock.patch.object(runner, "apply_learned_voice_defaults", return_value={"ptt_enabled": False, "double_space": False, "barge_in_during_tts": "auto", "show_latency": False, "duplicate_app_window_s": 3.0}),
            contextlib.redirect_stdout(buf),
        ):
            import asyncio
            asyncio.run(
                runner._run_voice(
                    audio_source=_empty_audio(),
                    use_overlay=False,
                    use_tts=False,
                    standby=True,
                    whisper_ready=True,
                )
            )
        out_txt = buf.getvalue()
        self.assertIn("Aero Standby Ready", out_txt)
        self.assertIn("Mic notice: saved mic offline", out_txt)


if __name__ == "__main__":
    unittest.main()
