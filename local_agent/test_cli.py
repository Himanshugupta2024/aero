"""Offline unit tests for Aero CLI (cli.py), brain.py overrides/scrubbing, memory.py, and models.py."""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_agent import cli
from local_agent.brain import AeroBrain, BrainReply, save_env_key, scrub_secrets
from local_agent.memory import MemoryStore
from local_agent.models import ExecutionResult, Intent


class _FakeStream(io.StringIO):
    def __init__(self, text: str = "", *, is_tty: bool = False) -> None:
        super().__init__(text)
        self._is_tty = is_tty

    def isatty(self) -> bool:
        return self._is_tty


class TestBrainMemoryModels(unittest.TestCase):
    def test_secret_re_extended_and_quoted_header(self) -> None:
        samples = [
            ("ghp_1234567890abcdefghijklmnop", "ghp_"),
            ("github_pat_1234567890abcdefghijklmno", "github_pat_"),
            ("gho_1234567890abcdefghijklmnop", "gho_"),
            ("AQ.AbCdEfGhIjKlMnOpQr", "AQ."),
            ("xoxb-1234567890-abcdef", "xoxb-"),
            ("tvly-1234567890abcdef", "tvly-"),
            ("fc-1234567890abcdef", "fc-"),
            ("pplx-1234567890abcdef", "pplx-"),
            ("Bearer superSecretTokenValue123", "superSecretTokenValue123"),
            ("X-Goog-Api-Key: secretVal999", "secretVal999"),
            ('--header "X-Goog-Api-Key: super secret key"', "super secret key"),
            ("--header='Authorization: Bearer xyz 123'", "xyz 123"),
            ("--header X-Custom-Key: bareSecretVal", "bareSecretVal"),
            ("AIzaSyDummyKeyValue1234567890", "AIza"),
            ("gsk_DummyGroqKey1234567890123456", "gsk_"),
            ("sk-or-v1-dummyopenrouter123456", "sk-or-v1-"),
        ]
        for raw, needle in samples:
            out = scrub_secrets(f"cmd {raw}")
            self.assertNotIn(needle, out, msg=f"Leaked {needle!r} in {out!r}")
            self.assertIn("***", out, msg=f"Missing mask for {raw!r} in {out!r}")

    def test_save_env_key_error_lists_all_providers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError) as ctx:
                save_env_key("bogus", "val", env_path=Path(td) / ".env", environ={})
        msg = str(ctx.exception)
        for p in ("gemini", "groq", "openrouter", "openai"):
            self.assertIn(p, msg)

    def test_brain_model_override_is_ephemeral(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "brain.json"
            env_path = Path(td) / ".env"
            orig = {"mode": "ollama", "ollama_model": "qwen3.5:2b"}
            cfg_path.write_text(json.dumps(orig), encoding="utf-8")

            b = AeroBrain(env_path=env_path, config_path=cfg_path, environ={}, model_override="llama3.2:3b")
            self.assertEqual(b.load_config()["ollama_model"], "llama3.2:3b")
            saved = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["ollama_model"], "qwen3.5:2b")

            # Auto mode with cloud key overrides active cloud provider model without mutating disk.
            cfg_path.write_text(json.dumps({"mode": "auto", "cloud_first": "groq", "groq_model": "qwen/qwen3.8-27b"}), encoding="utf-8")
            b2 = AeroBrain(
                env_path=env_path,
                config_path=cfg_path,
                environ={"GROQ_API_KEY": "gsk_TestOnlyDummyKey1234567890"},
                model_override="llama-3.3-70b",
            )
            self.assertEqual(b2.load_config()["groq_model"], "llama-3.3-70b")
            saved2 = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertEqual(saved2["groq_model"], "qwen/qwen3.8-27b")

            # set_mode clears ephemeral override so it never leaks onto disk.
            b2.set_mode("ollama")
            saved3 = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertEqual(saved3["ollama_model"], "qwen3.5:2b")

    def test_memory_allows_literal_stars_and_blocks_real_secrets(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mem = MemoryStore(path=Path(td) / "mem.sqlite")
            ok_star, _ = mem.remember_fact("movie rating", "5 out of 5 ***")
            self.assertTrue(ok_star)
            mem.log_episode("note", "marked *** important")
            self.assertEqual(len(mem.recent_episodes(limit=5)), 1)

            ok_gh, _ = mem.remember_fact("github info", "ghp_1234567890abcdefghijklmnop")
            self.assertFalse(ok_gh)
            ok_hdr, _ = mem.remember_fact("curl cmd", '--header "X-Goog-Api-Key: secret123"')
            self.assertFalse(ok_hdr)
            mem.log_episode("run", "Bearer superSecretToken999")
            self.assertEqual(len(mem.recent_episodes(limit=5)), 1)

    def test_intent_describe_masks_sensitive_keys(self) -> None:
        it = Intent(
            "mcp_call",
            target="srv:tool",
            args={
                "query": "hello",
                "key": "k1",
                "api_key": "k2",
                "Token": "k3",
                "secret": "k4",
                "password": "k5",
                "Authorization": "Bearer abc",
                "header": "X-Goog-Api-Key: xyz",
            },
        )
        desc = it.describe()
        self.assertIn("hello", desc)
        for leaked in ("k1", "k2", "k3", "k4", "k5", "Bearer abc", "xyz"):
            self.assertNotIn(leaked, desc)


class TestCli(unittest.TestCase):
    def setUp(self) -> None:
        self._real_home = Path.home() / ".aero"
        self._tracked = {
            p.name: (p.stat().st_mtime_ns, p.stat().st_size)
            for p in self._real_home.glob("*")
            if p.is_file() and p.name in {"brain.json", "memory.sqlite", "contacts.json", "utterances.jsonl", "mcp.json"}
        }

    def tearDown(self) -> None:
        after = {
            p.name: (p.stat().st_mtime_ns, p.stat().st_size)
            for p in self._real_home.glob("*")
            if p.is_file() and p.name in {"brain.json", "memory.sqlite", "contacts.json", "utterances.jsonl", "mcp.json"}
        }
        self.assertEqual(self._tracked, after, msg="Tests must never mutate real ~/.aero files!")

    def test_argparse_flags_before_and_after_subcommand(self) -> None:
        p = cli.build_parser()
        a1 = p.parse_args(["--json", "--dry-run", "--brain", "groq", "--model", "m1", "run", "open", "notepad"])
        self.assertTrue(a1.json)
        self.assertTrue(a1.dry_run)
        self.assertEqual(a1.brain, "groq")
        self.assertEqual(a1.model, "m1")
        self.assertEqual(a1.command, "run")

        a2 = p.parse_args(["run", "open", "notepad", "--json", "--dry-run", "--yes", "--no-llm", "--no-overlay", "--no-speak"])
        self.assertTrue(a2.json)
        self.assertTrue(a2.dry_run)
        self.assertTrue(a2.yes)
        self.assertTrue(a2.no_llm)
        self.assertTrue(a2.no_overlay)
        self.assertTrue(a2.no_speak)

        a3 = p.parse_args(["mcp", "add", "seq", "--policy", "always", "--", "npx", "-y", "pkg", "--flag"])
        self.assertEqual(a3.command, "mcp")
        self.assertEqual(a3.mcp_action, "add")
        self.assertEqual(a3.policy, "always")
        self.assertEqual(a3.cmd_args, ["npx", "-y", "pkg", "--flag"])

    def test_ask_json_stdout_purity_and_devanagari(self) -> None:
        fake_brain = mock.Mock()
        fake_brain.ask_text.return_value = BrainReply(ok=True, text="नमस्ते हिमांशु!", provider="ollama", model="qwen3.5:2b")
        out = io.StringIO()
        err = io.StringIO()
        with (
            mock.patch.object(cli, "_make_brain", return_value=fake_brain),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            rc = cli.main(["ask", "नमस्ते", "--json"])
        self.assertEqual(rc, 0)
        self.assertEqual(err.getvalue(), "")
        payload = json.loads(out.getvalue())
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["data"]["reply"], "नमस्ते हिमांशु!")

    def test_run_dry_run_json_isolated(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log_p = Path(td) / "utterances.jsonl"
            fake_brain = AeroBrain(env_path=Path(td) / ".env", config_path=Path(td) / "brain.json", environ={}, mode="ollama")
            from local_agent.router import IntentRouter

            iso_router = IntentRouter(brain=fake_brain, memory=MemoryStore(path=Path(td) / "m.sqlite"))
            out = io.StringIO()
            err = io.StringIO()
            with (
                mock.patch.object(cli, "IntentRouter", return_value=iso_router),
                mock.patch.object(cli, "DEFAULT_UTTERANCE_LOG", log_p),
                mock.patch("local_agent.cli.log_utterance"),
                mock.patch("local_agent.cli.get_foreground_title", return_value="PowerShell"),
                contextlib.redirect_stdout(out),
                contextlib.redirect_stderr(err),
            ):
                rc = cli.main(["run", "open notepad", "--dry-run", "--json"])
        self.assertEqual(rc, 0)
        self.assertEqual(err.getvalue(), "")
        payload = json.loads(out.getvalue())
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["status"], "dry_run")
        self.assertTrue(payload["intents"])

    def test_confirm_fn_yes_vs_nontty_and_stderr_only(self) -> None:
        it = Intent("control", target="shutdown", confirm=True, raw_text="shutdown pc")
        err = io.StringIO()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            c_yes = cli.make_confirm_fn(auto_confirm=True, json_mode=False, stdin=_FakeStream("n\n", is_tty=False), stderr=err)
            self.assertTrue(c_yes(it))
            c_nontty = cli.make_confirm_fn(auto_confirm=False, json_mode=False, stdin=_FakeStream("y\n", is_tty=False), stderr=err)
            self.assertFalse(c_nontty(it))
            c_json = cli.make_confirm_fn(auto_confirm=False, json_mode=True, stdin=_FakeStream("y\n", is_tty=True), stderr=err)
            self.assertFalse(c_json(it))
            c_tty_yes = cli.make_confirm_fn(auto_confirm=False, json_mode=False, stdin=_FakeStream("haan\n", is_tty=True), stderr=err)
            self.assertTrue(c_tty_yes(it))
        self.assertEqual(out.getvalue(), "")
        self.assertIn("Refused non-interactive", err.getvalue())
        self.assertIn("[confirm] Run 'shutdown pc'? [y/N]:", err.getvalue())

    def test_doctor_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "brain.json"
            env = Path(td) / ".env"

            # 1) mode=auto with active cloud key + Whisper up + Ollama down -> exit 0 (warning only)
            cfg.write_text(json.dumps({"mode": "auto", "cloud_first": "groq"}), encoding="utf-8")
            b_cloud = AeroBrain(env_path=env, config_path=cfg, environ={"GROQ_API_KEY": "gsk_DummyKeyForDoctorTest123456"})
            out = io.StringIO()
            with (
                mock.patch.object(cli, "_make_brain", return_value=b_cloud),
                mock.patch.object(cli, "_probe_http", side_effect=lambda u: "8178" in u),
                mock.patch.object(cli, "_mutex_held", return_value=False),
                mock.patch.object(cli, "resolve_input_device", return_value=(None, "default")),
                contextlib.redirect_stdout(out),
            ):
                rc1 = cli.main(["doctor", "--json"])
            self.assertEqual(rc1, 0)
            p1 = json.loads(out.getvalue())
            self.assertTrue(p1["ok"])
            self.assertTrue(p1["data"]["warnings"])

            # 2) mode=ollama + Ollama down -> exit 3
            cfg.write_text(json.dumps({"mode": "ollama"}), encoding="utf-8")
            b_ollama = AeroBrain(env_path=env, config_path=cfg, environ={})
            out2 = io.StringIO()
            with (
                mock.patch.object(cli, "_make_brain", return_value=b_ollama),
                mock.patch.object(cli, "_probe_http", side_effect=lambda u: "8178" in u),
                mock.patch.object(cli, "_mutex_held", return_value=False),
                mock.patch.object(cli, "resolve_input_device", return_value=(None, "default")),
                contextlib.redirect_stdout(out2),
            ):
                rc2 = cli.main(["doctor", "--json"])
            self.assertEqual(rc2, 3)

            # 3) Whisper down -> exit 3 even with cloud key
            out3 = io.StringIO()
            with (
                mock.patch.object(cli, "_make_brain", return_value=b_cloud),
                mock.patch.object(cli, "_probe_http", return_value=False),
                mock.patch.object(cli, "_mutex_held", return_value=False),
                mock.patch.object(cli, "resolve_input_device", return_value=(None, "default")),
                contextlib.redirect_stdout(out3),
            ):
                rc3 = cli.main(["doctor", "--json"])
            self.assertEqual(rc3, 3)

    def test_slash_dispatch_and_mcp_lazy_call_approval(self) -> None:
        args = cli.build_parser().parse_args([])
        router = mock.Mock()
        self.assertEqual(cli._dispatch_slash("/help", args, router), "help")
        self.assertEqual(cli._dispatch_slash("/clear", args, router), "clear")
        self.assertEqual(cli._dispatch_slash("/exit", args, router), "exit")
        self.assertEqual(cli._dispatch_slash("/voice", args, router), "voice")
        self.assertEqual(cli._dispatch_slash("/standby", args, router), "standby")
        self.assertEqual(cli._dispatch_slash("/dry open chrome", args, router), "dry:open chrome")
        self.assertEqual(cli._dispatch_slash("/history 5", args, router), "history:5")
        self.assertEqual(cli._dispatch_slash("/goal open notepad", args, router), ["goal", "open", "notepad"])
        self.assertEqual(cli._dispatch_slash("/mcp tools", args, router), ["mcp", "tools"])

        out = io.StringIO()
        err = io.StringIO()
        with (
            mock.patch("local_agent.mcp_client.call_tool", return_value={"ok": False, "confirm_required": True, "reason": "mutating"}) as m_call,
            mock.patch.object(cli, "make_confirm_fn", return_value=lambda _it: False),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            rc = cli.main(["mcp", "call", "srv", "write_file", '{"a":1}', "--json"])
        self.assertEqual(rc, 1)
        m_call.assert_called_once()
        self.assertEqual(m_call.call_args.kwargs["caller_mode"], "cli_interactive")
        self.assertFalse(json.loads(out.getvalue())["ok"])

        # With --yes, caller_mode='cli_yes' and approved=True.
        out2 = io.StringIO()
        with (
            mock.patch("local_agent.mcp_client.call_tool", return_value={"ok": True, "text": "done"}) as m_call2,
            contextlib.redirect_stdout(out2),
        ):
            rc2 = cli.main(["mcp", "call", "srv", "write_file", '{"a":1}', "--yes", "--json"])
        self.assertEqual(rc2, 0)
        self.assertEqual(m_call2.call_args.kwargs["caller_mode"], "cli_yes")
        self.assertTrue(m_call2.call_args.kwargs["approved"])
        self.assertEqual(json.loads(out2.getvalue())["data"]["text"], "done")

    def test_run_whatsapp_never_autosends_with_yes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fake_brain = AeroBrain(env_path=Path(td) / ".env", config_path=Path(td) / "brain.json", environ={}, mode="ollama")
            fake_router = mock.Mock(brain=fake_brain, memory=MemoryStore(path=Path(td) / "m.sqlite"), last_reply_lang="en")
            fake_ex = mock.Mock()
            fake_ex.run_all.return_value = [ExecutionResult(True, "Draft ready", action_taken="await_send_confirm")]
            fake_ex.confirm_whatsapp_send = mock.Mock()
            out = io.StringIO()
            err = io.StringIO()
            with (
                mock.patch("local_agent.executor.WindowsExecutor", return_value=fake_ex),
                mock.patch("aero_core.act.interrupt.UserInputMonitor") as mon_cls,
                mock.patch("local_agent.cli.log_utterance"),
                mock.patch("local_agent.cli.get_foreground_title", return_value="WhatsApp"),
                contextlib.redirect_stdout(out),
                contextlib.redirect_stderr(err),
            ):
                mon_cls.return_value.start.return_value = mon_cls.return_value
                rc = asyncio.run(
                    cli._execute_intents_cli(
                        "message rahul hi",
                        [Intent("send_message", target="rahul", args={"text": "hi"})],
                        router=fake_router,
                        command_name="run",
                        dry_run=False,
                        json_mode=True,
                        use_overlay=False,
                        auto_confirm=True,
                    )
                )
            self.assertEqual(rc, 0)
            fake_ex.confirm_whatsapp_send.assert_not_called()
            self.assertIn("Kept draft in WhatsApp", err.getvalue())
            self.assertTrue(json.loads(out.getvalue())["ok"])

    def test_mic_dedup_use_name_and_interactive_select(self) -> None:
        from local_agent.mic_config import list_input_devices

        fake_devs = [
            {"index": 1, "name": "Microphone Array (Intel® Smart ", "host": "MME", "rate": 44100, "channels": 4},
            {"index": 2, "name": "Headset (realme Buds Air7)", "host": "MME", "rate": 44100, "channels": 1},
            {"index": 3, "name": "Headset (M423SP)", "host": "MME", "rate": 44100, "channels": 1},
            {"index": 10, "name": "Microphone Array (Intel® Smart Sound Technology)", "host": "Windows DirectSound", "rate": 44100, "channels": 4},
            {"index": 11, "name": "Headset (realme Buds Air7)", "host": "Windows DirectSound", "rate": 44100, "channels": 1},
            {"index": 12, "name": "Headset (M423SP)", "host": "Windows DirectSound", "rate": 44100, "channels": 1},
            {"index": 22, "name": "Headset (realme Buds Air7)", "host": "Windows WASAPI", "rate": 16000, "channels": 1},
        ]
        deduped = list_input_devices(devices=fake_devs)
        self.assertEqual([d["index"] for d in deduped], [1, 2, 3])

        saved: list[str] = []
        out_use = io.StringIO()
        with (
            mock.patch.object(cli, "list_input_devices", return_value=deduped),
            mock.patch.object(cli, "resolve_input_device", return_value=(2, "IN[2] Headset (realme Buds Air7)")),
            mock.patch.object(cli, "save_preferred_mic", side_effect=saved.append),
            mock.patch.object(cli, "_mutex_held", return_value=True),
            contextlib.redirect_stdout(out_use),
        ):
            rc = cli.main(["mic", "use", "2", "--json"])
        self.assertEqual(rc, 0)
        self.assertEqual(saved, ["Headset (realme Buds Air7)"])
        payload = json.loads(out_use.getvalue())
        self.assertEqual(payload["data"]["saved"], "Headset (realme Buds Air7)")
        self.assertIn("standby_warning", payload["data"])

        # Unknown mic fails cleanly with exit 1 and does not call save_preferred_mic
        out_bad = io.StringIO()
        with (
            mock.patch.object(cli, "resolve_input_device", return_value=(None, "")),
            mock.patch.object(cli, "save_preferred_mic") as m_save_bad,
            contextlib.redirect_stdout(out_bad),
        ):
            rc_bad = cli.main(["mic", "use", "nonexistent_xyz", "--json"])
        self.assertEqual(rc_bad, 1)
        m_save_bad.assert_not_called()
        self.assertEqual(json.loads(out_bad.getvalue())["status"], "not_found")

        # Interactive select picks device 3 and saves its name
        saved_sel: list[str] = []
        out_sel = io.StringIO()
        with (
            mock.patch.object(cli, "list_input_devices", return_value=deduped),
            mock.patch.object(cli, "load_preferred_mic", return_value="Headset (realme Buds Air7)"),
            mock.patch.object(cli, "resolve_input_device", return_value=(2, "IN[2] Headset (realme Buds Air7)")),
            mock.patch.object(cli, "save_preferred_mic", side_effect=saved_sel.append),
            mock.patch.object(cli, "_mutex_held", return_value=False),
            mock.patch.object(cli.sys, "stdin", mock.Mock(isatty=lambda: True)),
            mock.patch("builtins.input", return_value="3"),
            contextlib.redirect_stdout(out_sel),
        ):
            rc_sel = cli.main(["mic", "select"])
        self.assertEqual(rc_sel, 0)
        self.assertEqual(saved_sel, ["Headset (M423SP)"])
        self.assertIn("Saved mic: IN[3] Headset (M423SP)", out_sel.getvalue())

        # select --json refuses non-interactive mode cleanly
        out_sel_j = io.StringIO()
        with contextlib.redirect_stdout(out_sel_j):
            rc_sel_j = cli.main(["mic", "select", "--json"])
        self.assertEqual(rc_sel_j, 2)


if __name__ == "__main__":
    unittest.main()
