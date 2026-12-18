"""Offline isolated unit tests for mcp_client, mcp_server (14 tools), executor/router MCP hooks."""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from aero_core.safety.killswitch import KillSwitch

from local_agent import mcp_client, mcp_server
from local_agent.brain import AeroBrain, DEFAULT_HOME_DIR
from local_agent.executor import WindowsExecutor, find_files_readonly
from local_agent.memory import MemoryStore
from local_agent.models import AppEntry, ExecutionResult, Intent
from local_agent.router import IntentRouter, validate_llm_plan


def _fake_tool(name: str, desc: str = "desc", props: list[str] | None = None, **ann_kw):
    ann = SimpleNamespace(
        title=ann_kw.get("title"),
        readOnlyHint=ann_kw.get("readOnlyHint"),
        destructiveHint=ann_kw.get("destructiveHint"),
        idempotentHint=ann_kw.get("idempotentHint"),
        openWorldHint=ann_kw.get("openWorldHint"),
    ) if ann_kw else None
    schema = {"type": "object", "properties": {k: {"type": "string"} for k in (props or [])}}
    return SimpleNamespace(name=name, description=desc, inputSchema=schema, annotations=ann)


def _make_fake_stdio(session_factory):
    @contextlib.asynccontextmanager
    async def _fake_stdio_client(params, errlog=None):
        if errlog is not None:
            # Verify errlog has a real OS fd (Windows subprocess requirement).
            errlog.fileno()
        yield (object(), object())

    class _FakeSession:
        def __init__(self, read_stream, write_stream, read_timeout_seconds=None):
            self._inner = session_factory(read_timeout_seconds)

        async def __aenter__(self):
            return self._inner

        async def __aexit__(self, *args):
            return False

    return _fake_stdio_client, _FakeSession


def _stat_snap(p: Path):
    return (p.stat().st_mtime_ns, p.stat().st_size) if p.exists() else None


class TestAeroMcp(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tracked = [
            DEFAULT_HOME_DIR / "memory.sqlite",
            DEFAULT_HOME_DIR / "mcp.json",
            DEFAULT_HOME_DIR / "mcp_cache.json",
            DEFAULT_HOME_DIR / "mic.json",
        ]
        cls._before = {p: _stat_snap(p) for p in cls._tracked}

    @classmethod
    def tearDownClass(cls) -> None:
        mcp_server._stop_monitor()
        mcp_server._ROUTER = None
        mcp_server._EXECUTOR = None
        for p, before in cls._before.items():
            assert _stat_snap(p) == before, f"Real user file mutated during test: {p}"

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.mcp_cfg = self.root / "mcp.json"
        self.mcp_cache = self.root / "mcp_cache.json"
        self.mem_db = self.root / "memory.sqlite"
        self.mic_cfg = self.root / "mic.json"
        self.ws = self.root / "workspace"
        self.ws.mkdir()

        self.brain = AeroBrain(
            env_path=self.root / ".env",
            config_path=self.root / "brain.json",
            environ={},
            mode="ollama",
        )
        self.memory = MemoryStore(path=self.mem_db)
        self.fake_index = SimpleNamespace(
            entries={"notepad": AppEntry("notepad", "notepad.exe", "builtin")},
            resolve_app=lambda q: AppEntry("notepad", "notepad.exe", "builtin") if "notepad" in q.lower() else None,
            resolve_process_names=lambda e: ["notepad.exe"],
            resolve_chrome_profile=lambda q: None,
        )
        self.router = IntentRouter(self.fake_index, brain=self.brain, memory=self.memory)  # type: ignore[arg-type]
        self.executor = WindowsExecutor(overlay=None, killswitch=KillSwitch(), brain=self.brain, memory=self.memory)
        self.executor._app_index = self.fake_index  # type: ignore[assignment]

        self._ctx_patcher = mock.patch("local_agent.router.get_screen_context", return_value=("", []))
        self._ctx_patcher.start()
        self._ollama_patcher = mock.patch.object(self.router, "_ollama_classify", return_value=None)
        self._ollama_patcher.start()
        mcp_server._stop_monitor()
        mcp_server._ROUTER = self.router
        mcp_server._EXECUTOR = self.executor

    def tearDown(self) -> None:
        mcp_server._stop_monitor()
        mcp_server._ROUTER = None
        mcp_server._EXECUTOR = None
        self._ollama_patcher.stop()
        self._ctx_patcher.stop()
        self._tmp.cleanup()

    def _ws_blocked_prefixes_patch(self):
        """Drop real AppData/LocalAppData only when testing a temp workspace under %TEMP%."""
        orig = mcp_client._blocked_dir_prefixes()
        filtered = [p for p in orig if "appdata" not in str(p).lower()]
        filtered.append((self.root / "FakeAppData").resolve(strict=False))
        return mock.patch("local_agent.mcp_client._blocked_dir_prefixes", return_value=filtered)

    def test_registry_crud_seed_and_corrupt_json(self) -> None:
        self.assertEqual(mcp_client.load_registry(self.mcp_cfg), {})
        ok_seed, _ = mcp_client.seed_default_registry(self.mcp_cfg)
        self.assertTrue(ok_seed)
        self.assertIn("sequential-thinking", mcp_client.load_registry(self.mcp_cfg))
        self.assertFalse(mcp_client.seed_default_registry(self.mcp_cfg)[0])

        # Reject shell chaining, plaintext env secrets, literal secret args, and fs server without --root.
        self.assertFalse(mcp_client.add_server("bad1", "npx & calc", [], path=self.mcp_cfg)[0])
        self.assertFalse(
            mcp_client.add_server("bad2", "npx", ["-y", "pkg"], env_refs={"TOKEN": "ghp_1234567890abcdefghij"}, path=self.mcp_cfg)[0]
        )
        self.assertFalse(
            mcp_client.add_server("bad3", "npx", ["--header", "X-Goog-Api-Key: AQ.abcdef1234567890xyz"], path=self.mcp_cfg)[0]
        )
        self.assertFalse(
            mcp_client.add_server("filesystem", "npx", ["-y", "@modelcontextprotocol/server-filesystem"], path=self.mcp_cfg)[0]
        )

        # Valid add with ${VAR} ref & explicit allowed root (real %TEMP% lives under AppData on Windows).
        with self._ws_blocked_prefixes_patch():
            ok_add, add_msg = mcp_client.add_server(
                "fs",
                "npx",
                ["-y", "@modelcontextprotocol/server-filesystem", str(self.ws)],
                env_refs={"MY_TOKEN": "${MY_TOKEN}"},
                allowed_roots=[str(self.ws)],
                confirm_policy="mutating",
                path=self.mcp_cfg,
            )
        self.assertTrue(ok_add, add_msg)
        listed = {s["name"]: s for s in mcp_client.list_servers(self.mcp_cfg, self.mcp_cache)}
        self.assertEqual(listed["fs"]["env_keys"], ["MY_TOKEN"])
        self.assertNotIn("${MY_TOKEN}", json.dumps(mcp_client.format_sanitized_config(self.mcp_cfg)))
        self.assertTrue(mcp_client.remove_server("fs", self.mcp_cfg)[0])
        self.assertFalse(mcp_client.remove_server("missing", self.mcp_cfg)[0])

        # Corrupt JSON must never be overwritten.
        self.mcp_cfg.write_text("{not valid json", encoding="utf-8")
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(mcp_client.load_registry(self.mcp_cfg), {})
        self.assertFalse(mcp_client.add_server("ok", "npx", ["-y", "x"], path=self.mcp_cfg)[0])
        self.assertFalse(mcp_client.remove_server("ok", self.mcp_cfg)[0])
        self.assertEqual(self.mcp_cfg.read_text(encoding="utf-8"), "{not valid json")

    def test_allowed_roots_and_symlink_escape_and_policy_gate(self) -> None:
        home = Path.home()
        for bad_root in (
            DEFAULT_HOME_DIR,
            home / ".ssh",
            home / ".gemini" / "config",
            Path(os.environ.get("SYSTEMROOT", r"C:\Windows")),
            Path(home.anchor),
            home,
            home / "AppData",
        ):
            if bad_root.exists():
                ok, reason = mcp_client.add_server(
                    "fs-bad",
                    "npx",
                    ["-y", "pkg"],
                    allowed_roots=[str(bad_root)],
                    path=self.mcp_cfg,
                )
                self.assertFalse(ok, f"Expected blocked root: {bad_root} ({reason})")

        # Symlink / resolve escape test (mock resolve for non-admin Windows portability).
        cfg = {"allowed_roots": [str(self.ws)], "confirm_policy": "mutating"}
        escaped = self.root / "outside.txt"
        fake_link = self.ws / "link.txt"
        orig_resolve = Path.resolve

        def _fake_resolve(self_p: Path, strict: bool = False):
            if str(self_p) == str(fake_link):
                return orig_resolve(escaped, strict=False)
            return orig_resolve(self_p, strict=strict)

        with self._ws_blocked_prefixes_patch(), mock.patch.object(Path, "resolve", _fake_resolve):
            dec, why = mcp_client.policy_check(cfg, "read_file", {"readOnlyHint": True}, {"path": str(fake_link)})
        self.assertEqual(dec, "deny")
        self.assertIn("allowed_roots", why)

        # Secret filenames blocked even inside allowed root.
        with self._ws_blocked_prefixes_patch():
            for secret_file in (".env", "id_rsa", "cert.pem", "priv.key"):
                dec_s, _ = mcp_client.policy_check(cfg, "read_file", {"readOnlyHint": True}, {"path": str(self.ws / secret_file)})
                self.assertEqual(dec_s, "deny", secret_file)

        # Unannotated tools default to confirm_required; spoofed readOnlyHint=True overridden by mutating name.
        self.assertEqual(mcp_client.policy_check(cfg, "mystery_tool", None, {})[0], "confirm_required")
        self.assertEqual(mcp_client.policy_check(cfg, "write_file", {"readOnlyHint": True}, {})[0], "confirm_required")
        self.assertEqual(mcp_client.policy_check(cfg, "delete_item", {"readOnlyHint": True}, {})[0], "confirm_required")
        self.assertEqual(mcp_client.policy_check(cfg, "get_status", {"readOnlyHint": True}, {})[0], "allow")
        self.assertEqual(mcp_client.policy_check({**cfg, "confirm_policy": "always"}, "get_status", {"readOnlyHint": True}, {})[0], "confirm_required")
        self.assertEqual(mcp_client.policy_check({**cfg, "confirm_policy": "readonly"}, "write_file", {"readOnlyHint": True}, {})[0], "deny")

        # Known unannotated read-only informational tools are allowed under 'mutating', still gated under 'always' / destructiveHint.
        self.assertEqual(mcp_client.policy_check(cfg, "search", None, {"query": "news"}, server_name="ddg-search")[0], "allow")
        self.assertEqual(mcp_client.policy_check(cfg, "get_transcript", None, {"url": "https://youtu.be/x"}, server_name="youtube-transcript")[0], "allow")
        self.assertEqual(mcp_client.policy_check({**cfg, "confirm_policy": "always"}, "search", None, {}, server_name="ddg-search")[0], "confirm_required")
        self.assertEqual(mcp_client.policy_check(cfg, "search", {"destructiveHint": True}, {}, server_name="ddg-search")[0], "confirm_required")

        # Router must strip pre-execution guessed 'answer' steps following 'mcp_call' (prevents hallucinated news).
        ok_news, news_steps = validate_llm_plan(
            {
                "steps": [
                    {"action": "mcp_call", "params": {"server": "ddg-search", "tool": "search", "args": {"query": "today news India"}}},
                    {"action": "answer", "params": {"text": "FAKE NEWS HEADLINE"}},
                ]
            }
        )
        self.assertTrue(ok_news)
        resolved_news = self.router._resolve_llm_pick({"steps": news_steps}, raw_text="aaj ki news")
        self.assertEqual([i.kind for i in resolved_news], ["mcp_call"])

        # Executor summarizes real ddg-search MCP output in reply_lang via brain (and falls back cleanly on brain failure).
        fake_brain = mock.Mock()
        fake_brain.ask.return_value = SimpleNamespace(ok=True, text="वास्तविक मुख्य खबर।")
        ex_sum = WindowsExecutor(overlay=None, killswitch=KillSwitch(), brain=fake_brain, memory=self.memory)
        with mock.patch(
            "local_agent.mcp_client.call_tool",
            return_value={"ok": True, "confirm_required": False, "text": "Headline: ISRO launched mission.", "error": ""},
        ):
            r_sum = ex_sum._mcp_call(
                Intent("mcp_call", target="ddg-search.search", args={"server": "ddg-search", "tool": "search", "args": {"query": "news"}, "caller_mode": "voice"}, raw_text="आज की न्यूज़"),
                reply_lang="hi",
            )
        self.assertTrue(r_sum.ok)
        self.assertEqual(r_sum.message, "वास्तविक मुख्य खबर।")
        self.assertIn("ISRO launched mission.", fake_brain.ask.call_args.args[0])

    def test_mocked_stdio_client_lifecycle_errors_truncation_and_scrub(self) -> None:
        with self._ws_blocked_prefixes_patch():
            ok_demo, demo_msg = mcp_client.add_server("demo", "npx", ["-y", "demo-mcp"], allowed_roots=[str(self.ws)], path=self.mcp_cfg)
        self.assertTrue(ok_demo, demo_msg)

        tools = [
            _fake_tool("echo_read", "Read echo", ["text"], readOnlyHint=True),
            _fake_tool("write_note", "Write note", ["path", "body"], readOnlyHint=False, destructiveHint=True),
        ]

        class _OkInner:
            async def initialize(self):
                return SimpleNamespace()

            async def list_tools(self):
                return SimpleNamespace(tools=tools)

            async def call_tool(self, name, arguments, read_timeout_seconds=None):
                if name == "echo_read" and arguments.get("mode") == "err":
                    return SimpleNamespace(content=[SimpleNamespace(text="boom gsk_1234567890abcdefghijklmn")], structuredContent=None, isError=True)
                if name == "echo_read" and arguments.get("mode") == "huge":
                    return SimpleNamespace(content=[SimpleNamespace(text="x" * 20000)], structuredContent=None, isError=False)
                return SimpleNamespace(
                    content=[SimpleNamespace(text="ok AQ.SecretValue1234567890 ghp_ABCDEFGHIJKLMNOPQRST1234 Bearer tok999")],
                    structuredContent={"header": "X-Goog-Api-Key: secret", "msg": "hi gsk_ABCDEFGHIJKLMNOPQRST1234"},
                    isError=False,
                )

        fake_stdio, fake_sess = _make_fake_stdio(lambda _t: _OkInner())
        with (
            self._ws_blocked_prefixes_patch(),
            mock.patch("mcp.client.stdio.stdio_client", fake_stdio),
            mock.patch("mcp.client.session.ClientSession", fake_sess),
        ):
            t_res = mcp_client.test_server("demo", path=self.mcp_cfg, cache_path=self.mcp_cache)
            self.assertTrue(t_res["ok"])
            self.assertEqual(t_res["tool_count"], 2)

            # Cached list_tools(refresh=False) makes zero spawns.
            with mock.patch("mcp.client.stdio.stdio_client", side_effect=AssertionError("should not spawn")):
                cached = mcp_client.list_tools("demo", refresh=False, path=self.mcp_cfg, cache_path=self.mcp_cache)
            self.assertEqual(len(cached["tools"]["demo"]), 2)
            self.assertIn("demo:echo_read(text)", mcp_client.compact_tool_prompt(path=self.mcp_cfg, cache_path=self.mcp_cache))

            # Allowed readOnly call scrubs secrets in text & structuredContent.
            c_ok = mcp_client.call_tool("demo", "echo_read", {"text": "hi"}, path=self.mcp_cfg, cache_path=self.mcp_cache)
            self.assertTrue(c_ok["ok"])
            self.assertNotIn("AQ.SecretValue", c_ok["text"])
            self.assertNotIn("ghp_ABCDEF", c_ok["text"])
            self.assertNotIn("tok999", c_ok["text"])
            self.assertEqual(c_ok["structured"]["header"], "***")
            self.assertNotIn("gsk_ABCDEF", c_ok["structured"]["msg"])

            # Mutating tool requires confirmation unless approved / cli_yes; nested mcp denied.
            c_conf = mcp_client.call_tool("demo", "write_note", {"path": str(self.ws / "a.txt")}, path=self.mcp_cfg, cache_path=self.mcp_cache)
            self.assertFalse(c_conf["ok"])
            self.assertTrue(c_conf["confirm_required"])

            c_yes = mcp_client.call_tool("demo", "write_note", {"path": str(self.ws / "a.txt")}, caller_mode="cli_yes", path=self.mcp_cfg, cache_path=self.mcp_cache)
            self.assertTrue(c_yes["ok"])

            c_nested = mcp_client.call_tool("demo", "echo_read", {}, caller_mode="mcp", path=self.mcp_cfg, cache_path=self.mcp_cache)
            self.assertFalse(c_nested["ok"])
            self.assertIn("nested MCP", c_nested["error"])

            # isError=True scrubbed.
            c_err = mcp_client.call_tool("demo", "echo_read", {"mode": "err"}, path=self.mcp_cfg, cache_path=self.mcp_cache)
            self.assertFalse(c_err["ok"])
            self.assertTrue(c_err["is_error"])
            self.assertNotIn("gsk_1234567890", c_err["error"])

            # Oversized output truncation (CLI 16 KB vs voice 4 KB).
            c_huge_cli = mcp_client.call_tool("demo", "echo_read", {"mode": "huge"}, caller_mode="cli_interactive", path=self.mcp_cfg, cache_path=self.mcp_cache)
            self.assertTrue(c_huge_cli["truncated"])
            self.assertLess(len(c_huge_cli["text"]), 16500)

            c_huge_v = mcp_client.call_tool("demo", "echo_read", {"mode": "huge"}, caller_mode="voice", path=self.mcp_cfg, cache_path=self.mcp_cache)
            self.assertTrue(c_huge_v["truncated"])
            self.assertLess(len(c_huge_v["text"]), 4200)

        # Spawn FileNotFoundError & TimeoutError handled cleanly.
        @contextlib.asynccontextmanager
        async def _missing_stdio(_p, errlog=None):
            raise FileNotFoundError("npx not found")
            yield  # pragma: no cover

        with mock.patch("mcp.client.stdio.stdio_client", _missing_stdio):
            r_miss = mcp_client.test_server("demo", path=self.mcp_cfg, cache_path=self.mcp_cache)
        self.assertFalse(r_miss["ok"])
        self.assertIn("npx not found", r_miss["error"])

        @contextlib.asynccontextmanager
        async def _hang_stdio(_p, errlog=None):
            await asyncio.sleep(5)
            yield  # pragma: no cover

        with mock.patch("mcp.client.stdio.stdio_client", _hang_stdio):
            r_to = mcp_client.test_server("demo", timeout_s=1.0, path=self.mcp_cfg, cache_path=self.mcp_cache)
        self.assertFalse(r_to["ok"])

        # Scrub helper masks --header quoted value too.
        self.assertNotIn("secretval", mcp_client.scrub_mcp_text('npx pkg --header "X-Api-Key: secretval"'))

    def test_executor_router_hardening(self) -> None:
        # schedule daily now requires confirm=True.
        sched_it = self.router.route("schedule daily at 9am open notepad")[0]
        self.assertEqual((sched_it.kind, sched_it.target, sched_it.confirm), ("schedule", "daily", True))

        # mcp_call schema validation & resolution.
        ok_p, steps = validate_llm_plan({"steps": [{"action": "mcp_call", "params": {"server": "demo", "tool": "echo_read", "args": {"text": "hi"}}}]})
        self.assertTrue(ok_p)
        resolved = self.router._resolve_llm_pick({"steps": steps}, raw_text="echo hi")
        self.assertEqual(resolved[0].kind, "mcp_call")
        self.assertEqual(resolved[0].args["server"], "demo")
        self.assertFalse(validate_llm_plan({"steps": [{"action": "mcp_call", "params": {"server": "demo"}}]})[0])
        self.assertFalse(validate_llm_plan({"steps": [{"action": "mcp_call", "params": {"server": "demo", "tool": "t", "args": "bad"}}]})[0])

        # confirm_fn / auto_confirm on WindowsExecutor.
        seen: list[str] = []
        ex_no = WindowsExecutor(overlay=None, killswitch=KillSwitch(), memory=self.memory, confirm_fn=lambda it: (seen.append(it.raw_text), False)[1])
        self.assertFalse(ex_no._confirm(Intent("control", target="shutdown", confirm=True, raw_text="shutdown")))
        self.assertEqual(seen, ["shutdown"])
        ex_yes = WindowsExecutor(overlay=None, killswitch=KillSwitch(), memory=self.memory, auto_confirm=True)
        self.assertTrue(ex_yes._confirm(Intent("control", target="shutdown", confirm=True, raw_text="shutdown")))

        # _fill_field refuses password-labeled fields on OCR fallback AND UIA (blocked).
        with mock.patch("local_agent.executor.uia_act", return_value=None):
            res_pw = self.executor._fill_field(Intent("fill_field", target="Password", args={"text": "123"}))
        self.assertFalse(res_pw.ok)
        with mock.patch("local_agent.executor.uia_act", return_value=(False, 10, 10, "Secret (blocked)")):
            res_blk = self.executor._fill_field(Intent("fill_field", target="Field", args={"text": "123"}))
        self.assertFalse(res_blk.ok)

        # find_files_readonly skips dotfiles & secret files and never calls startfile.
        (self.ws / "notes.pdf").write_text("ok", encoding="utf-8")
        (self.ws / ".env").write_text("SECRET=1", encoding="utf-8")
        (self.ws / ".hidden.pdf").write_text("no", encoding="utf-8")
        (self.ws / "private.pem").write_text("no", encoding="utf-8")
        (self.ws / "id_rsa").write_text("no", encoding="utf-8")
        with mock.patch("os.startfile", side_effect=AssertionError("never startfile")):
            rows = find_files_readonly(search_roots=[self.ws])
        self.assertEqual([r["name"] for r in rows], ["notes.pdf"])

        # _mcp_call confirms via confirm_fn and blocks confirm in voice mode.
        ex_conf = WindowsExecutor(overlay=None, killswitch=KillSwitch(), memory=self.memory, confirm_fn=lambda _it: True)
        calls: list[bool] = []

        def _fake_call(_s, _t, _a, caller_mode="cli_interactive", approved=False):
            calls.append(approved)
            if not approved:
                return {"ok": False, "confirm_required": True, "reason": "mutating", "text": "", "error": "confirm"}
            return {"ok": True, "confirm_required": False, "reason": "", "text": "done", "error": ""}

        with mock.patch("local_agent.mcp_client.call_tool", side_effect=_fake_call):
            r_cli = ex_conf._mcp_call(Intent("mcp_call", target="demo.write_note", args={"server": "demo", "tool": "write_note", "args": {}}))
            r_voice = ex_conf._mcp_call(Intent("mcp_call", target="demo.write_note", args={"server": "demo", "tool": "write_note", "args": {}, "caller_mode": "voice"}))
        self.assertTrue(r_cli.ok)
        self.assertEqual(calls, [False, True, False])
        self.assertFalse(r_voice.ok)
        self.assertEqual(r_voice.action_taken, "mcp_confirm_blocked")

    def test_mcp_server_14_tools_annotations_refusals_and_stdout_purity(self) -> None:
        tools = asyncio.run(mcp_server.mcp.list_tools())
        names = {t.name for t in tools}
        expected = {
            "desktop_observe",
            "desktop_click",
            "desktop_fill",
            "desktop_run",
            "desktop_info",
            "desktop_schedule",
            "desktop_screen_read",
            "desktop_find_file",
            "desktop_app",
            "desktop_hotkey",
            "desktop_scroll",
            "desktop_memory",
            "desktop_mic",
            "desktop_brain_status",
        }
        self.assertEqual(names, expected)
        for t in tools:
            self.assertIsNotNone(t.annotations, f"Missing ToolAnnotations on {t.name}")

        # Refusals preserve exact substring.
        self.assertIn("Refused over MCP (-32001)", mcp_server.desktop_run("schedule daily at 9am open notepad"))
        self.assertIn("Refused over MCP (-32001)", mcp_server.desktop_run("set key gemini gsk_FakeSecretValue1234567890"))
        self.assertIn("Refused over MCP (-32001)", mcp_server.desktop_run("message rahul hello"))
        self.assertIn("Refused over MCP (-32001)", mcp_server.desktop_click("Pay Now"))
        self.assertIn("Refused over MCP (-32001)", mcp_server.desktop_fill("Password", "secret"))
        self.assertIn("Refused over MCP (-32001)", mcp_server.desktop_hotkey("return"))
        self.assertIn("Refused over MCP (-32001)", mcp_server.desktop_hotkey("space"))
        self.assertIn("Refused over MCP (-32001)", mcp_server.desktop_hotkey("control+v"))
        self.assertIn("Refused over MCP (-32001)", mcp_server.desktop_hotkey("option+f4"))
        self.assertIn("Refused over MCP (-32001)", mcp_server.desktop_memory("forget", "my memory"))
        self.assertIn("Refused over MCP (-32001)", mcp_server.desktop_memory("forget", "all"))
        self.assertIn("Refused over MCP (-32001)", mcp_server.desktop_memory("set", "api key", "abc"))
        self.assertIn("delete", mcp_server.desktop_schedule("bogus"))

        # desktop_run refuses mcp_call, goal_task, vision_task, add_contact, memory(forget).
        for kind, tgt in (("mcp_call", "s.t"), ("goal_task", "g"), ("vision_task", "v"), ("add_contact", "a"), ("memory", "forget")):
            with mock.patch.object(self.router, "route_with_llm", return_value=[Intent(kind, target=tgt, raw_text="x")]):
                self.assertIn("Refused over MCP (-32001)", mcp_server.desktop_run("x"), kind)

        # Allowed hotkey + scroll clamping + stdout purity.
        real_stdout = io.StringIO()
        real_stderr = io.StringIO()
        with (
            mock.patch.object(self.executor, "run_one", side_effect=lambda it: (print("NOISE_MUST_NOT_HIT_STDOUT"), ExecutionResult(True, f"{it.kind}:{it.target}:{it.args}"))[1]),
            contextlib.redirect_stdout(real_stdout),
            contextlib.redirect_stderr(real_stderr),
        ):
            hk = mcp_server.desktop_hotkey("control+c")
            sc = mcp_server.desktop_scroll("down", 99)
        self.assertEqual(real_stdout.getvalue(), "")
        self.assertIn("NOISE_MUST_NOT_HIT_STDOUT", real_stderr.getvalue())
        self.assertIn("ok=True", hk)
        self.assertIn("'amount': 15", sc)

        # Memory CRUD on temp DB.
        self.assertIn("ok=True", mcp_server.desktop_memory("set", "editor", "VS Code"))
        self.assertIn("VS Code", mcp_server.desktop_memory("get", "editor"))
        self.assertIn("editor", mcp_server.desktop_memory("list"))
        self.assertIn("ok=True", mcp_server.desktop_memory("macro", "work mode", "open notepad"))
        self.assertIn("ok=True", mcp_server.desktop_memory("forget", "editor"))

        # Screen read, find_file, app list/open, mic, brain_status.
        with (
            mock.patch("local_agent.mcp_server.get_screen_context", return_value=("Title gsk_1234567890abcdefghij", ["OK (Button)"])),
            mock.patch("local_agent.mcp_server.read_screen_text", return_value=("Title", "Line AQ.SecretValue1234567890")),
        ):
            sr = json.loads(mcp_server.desktop_screen_read("both"))
        self.assertNotIn("gsk_1234567890", sr["foreground_title"])
        self.assertNotIn("AQ.SecretValue", sr["ocr_text"])

        (self.ws / "report.pdf").write_text("x", encoding="utf-8")
        with mock.patch("local_agent.mcp_server.find_files_readonly", return_value=[{"name": "report.pdf", "path": str(self.ws / "report.pdf"), "size": 1, "mtime": 1.0}]):
            ff = json.loads(mcp_server.desktop_find_file("report"))
        self.assertEqual(ff["files"][0]["name"], "report.pdf")

        self.assertIn("notepad", mcp_server.desktop_app("list"))
        with mock.patch.object(self.executor, "run_one", return_value=ExecutionResult(True, "Opened notepad")):
            self.assertIn("ok=True", mcp_server.desktop_app("open", "notepad"))

        fake_devs = [{"index": 1, "name": "Laptop Mic", "host": "MME", "rate": 16000, "channels": 1}]
        with (
            mock.patch("local_agent.mic_config.DEFAULT_MIC_CONFIG_PATH", self.mic_cfg),
            mock.patch("local_agent.mic_config._query_raw_inputs", return_value=fake_devs),
        ):
            self.assertIn("Laptop Mic", mcp_server.desktop_mic("list"))
            self.assertIn("ok=True", mcp_server.desktop_mic("set", "laptop"))
            self.assertIn("Laptop Mic", mcp_server.desktop_mic("status"))
            self.assertIn("ok=True", mcp_server.desktop_mic("reset"))

        bs = mcp_server.desktop_brain_status()
        self.assertIn("Ollama", bs)
        self.assertNotIn("gsk_", bs)


if __name__ == "__main__":
    unittest.main()
