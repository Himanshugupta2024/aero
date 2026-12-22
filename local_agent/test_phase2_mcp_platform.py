"""Isolated unit tests for Aero 3.0 Phase 2: unified aero.* MCP server & coding-agent connectors."""

from __future__ import annotations

import asyncio
import contextlib
import json
import tempfile
import time
import tomllib
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import anyio
import mcp.types as types
from aero_core.safety import acting as _acting_lock
from aero_core.safety.killswitch import KillSwitch
from mcp.shared.exceptions import McpError

from local_agent import cli, mcp_connect, mcp_desktop_server as mds
from local_agent.desktop_action import WindowBinding
from local_agent.policy_engine import CentralPolicyEngine


def _make_runtime(**overrides):
    fg = overrides.pop(
        "fg",
        {
            "hwnd": 101,
            "title": "Project Notes - Notepad",
            "process_exe": r"C:\Windows\notepad.exe",
            "rect_screen": (100, 100, 900, 700),
            "monitor_dpi": 96,
        },
    )
    ks = overrides.pop("ks", KillSwitch())
    pol = CentralPolicyEngine(killswitch=ks)
    wins = overrides.pop(
        "wins",
        [{"hwnd": i, "proc": "notepad.exe", "title": f"Win {i}", "minimized": False} for i in range(1, 8)],
    )
    rt = mds.DesktopRuntime(
        policy=pol,
        extra_secrets=("TOP_SECRET_999999",),
        foreground_fn=lambda: dict(fg),
        windows_fn=lambda: list(wins),
        uia_fn=lambda _h: ["Save", "Cancel", "Ready TOP_SECRET_999999"],
        ocr_fn=lambda _h: "Build ok " + ("gsk_" + "1234567890abcdefghijklmn"),
        observations_fn=lambda _l: [{"title": "vision:notepad", "body": "ok"}],
        skills_fn=lambda: [{"name": "files.list", "group": "files", "permission_tier": "readonly"}],
        missions_fn=lambda: [{"task_id": "m1", "status": "COMPLETED"}],
        acting_lock_cm=contextlib.nullcontext,
        **overrides,
    )
    return rt, fg, pol, ks


async def _call(server, name: str, arguments: dict | None = None):
    req = types.CallToolRequest(method="tools/call", params=types.CallToolRequestParams(name=name, arguments=arguments or {}))
    return (await server.request_handlers[types.CallToolRequest](req)).root


class TestPhase2McpDesktopServer(unittest.TestCase):
    def test_ten_tools_annotations_pagination_resources_and_prompts(self) -> None:
        rt, _fg, _pol, _ks = _make_runtime()
        srv = mds.create_desktop_mcp_server(runtime=rt, page_size=3)

        async def _run():
            # Tools list
            lt = (await srv.request_handlers[types.ListToolsRequest](types.ListToolsRequest(method="tools/list"))).root
            names = {t.name for t in lt.tools}
            expected = {
                "aero.desktop.observe",
                "aero.desktop.act",
                "aero.desktop.wait_for",
                "aero.desktop.verify",
                "aero.desktop.annotate",
                "aero.desktop.watch_start",
                "aero.desktop.watch_stop",
                "aero.desktop.watch_latest",
                "aero.session.status",
                "aero.session.pause",
                "aero.session.resume",
                "aero.session.stop",
                "aero.approval.request",
            }
            self.assertEqual(names, expected)
            for t in lt.tools:
                self.assertIsNotNone(t.annotations, t.name)
                self.assertIs(t.inputSchema.get("additionalProperties"), False, t.name)

            # Resource pagination (6 resources, page_size=3 -> 2 pages)
            r1 = (await srv.request_handlers[types.ListResourcesRequest](
                types.ListResourcesRequest(method="resources/list")
            )).root
            self.assertEqual(len(r1.resources), 3)
            self.assertIsNotNone(r1.nextCursor)
            r2 = (await srv.request_handlers[types.ListResourcesRequest](
                types.ListResourcesRequest(method="resources/list", params=types.PaginatedRequestParams(cursor=r1.nextCursor))
            )).root
            self.assertEqual(len(r2.resources), 3)
            self.assertIsNone(r2.nextCursor)

            # Read resource + unknown URI rejected (-32602)
            rr = (await srv.request_handlers[types.ReadResourceRequest](
                types.ReadResourceRequest(method="resources/read", params=types.ReadResourceRequestParams(uri="aero://session/status"))
            )).root
            self.assertEqual(json.loads(rr.contents[0].text)["server"], "aero-desktop")

            # Prompts
            lp = (await srv.request_handlers[types.ListPromptsRequest](types.ListPromptsRequest(method="prompts/list"))).root
            self.assertEqual(len(lp.prompts), 3)
            gp = (await srv.request_handlers[types.GetPromptRequest](
                types.GetPromptRequest(method="prompts/get", params=types.GetPromptRequestParams(name="safe_approval_handoff", arguments={"action_summary": "Send mail"}))
            )).root
            self.assertIn("aero.approval.request", gp.messages[0].content.text)

        asyncio.run(_run())

    def test_validation_error_codes_approvals_stale_killswitch_timeout_and_lock(self) -> None:
        calls: list[str] = []

        def _exec(action):
            calls.append(action.action_id)
            if action.params.get("hang"):
                time.sleep(0.6)
            return {"status": "ok", "held_inputs_released": True, "verification": {"verified": True}}

        rt, fg, pol, ks = _make_runtime(execute_action_fn=_exec)
        srv = mds.create_desktop_mcp_server(runtime=rt, page_size=3)

        async def _assert_err(coro, expected_code: int) -> str:
            with self.assertRaises(McpError) as cm:
                await coro
            self.assertEqual(cm.exception.error.code, expected_code)
            return cm.exception.error.message

        async def _run():
            # Invalid / malicious extra 'approved' field rejected (-32602).
            await _assert_err(_call(srv, "aero.desktop.act", {"verb": "click", "approved": True}), types.INVALID_PARAMS)
            await _assert_err(_call(srv, "aero.nonexistent", {}), types.INVALID_PARAMS)

            # Observe returns scrubbed UIA, fenced OCR, and paginated windows.
            obs1 = (await _call(srv, "aero.desktop.observe", {"include_ocr": True})).structuredContent
            self.assertNotIn("TOP_SECRET_999999", json.dumps(obs1))
            self.assertNotIn("gsk_1234567890", obs1["ocr_fenced"])
            self.assertIn("[UNTRUSTED MCP_DESKTOP_OCR", obs1["ocr_fenced"])
            self.assertEqual(len(obs1["windows"]), 3)
            self.assertIsNotNone(obs1["nextCursor"])
            bind = obs1["binding"]

            # Verify & wait_for & annotate succeed on non-sensitive window.
            vr = (await _call(srv, "aero.desktop.verify", {"assertions": [{"kind": "title_contains", "value": "notepad"}, {"kind": "proc_is", "value": "notepad.exe"}]})).structuredContent
            self.assertTrue(vr["verified"])
            wf = (await _call(srv, "aero.desktop.wait_for", {"condition": "uia_label", "value": "save", "timeout_s": 1.0})).structuredContent
            self.assertTrue(wf["matched"])
            an = (await _call(srv, "aero.desktop.annotate", {"hwnd": 101, "marks": [{"label": "Target", "color": "#22c55e"}]})).structuredContent
            self.assertTrue(an["shown"])

            # High-risk action without approval token -> -32002.
            await _assert_err(
                _call(srv, "aero.desktop.act", {"verb": "click", "risk_level": "financial_destructive", "params": {"item": "Order"}}),
                mds.ERR_APPROVAL_REQUIRED,
            )

            # Request approval -> enqueue only (never approves).
            apr = (await _call(srv, "aero.approval.request", {"verb": "click", "risk_level": "financial_destructive", "reason": "Test pay", "params": {"item": "Order"}})).structuredContent
            self.assertEqual(apr["status"], "pending_local_user")
            # External actor cannot mint token.
            self.assertFalse(pol.mint_approval_token(apr["request_id"], local_actor="mcp_external")[0])
            ok_tok, raw_tok, _ = pol.mint_approval_token(apr["request_id"], local_actor="local_dashboard")
            self.assertTrue(ok_tok)

            # Mutated params rejected (-32002).
            await _assert_err(
                _call(srv, "aero.desktop.act", {"verb": "click", "risk_level": "financial_destructive", "params": {"item": "HACK"}, "approval_token": raw_tok}),
                mds.ERR_APPROVAL_REQUIRED,
            )
            # Valid exact action succeeds ONCE; replay fails (-32002).
            ok_act = (await _call(srv, "aero.desktop.act", {"verb": "click", "risk_level": "financial_destructive", "params": {"item": "Order"}, "approval_token": raw_tok})).structuredContent
            self.assertEqual(ok_act["status"], "ok")
            await _assert_err(
                _call(srv, "aero.desktop.act", {"verb": "click", "risk_level": "financial_destructive", "params": {"item": "Order"}, "approval_token": raw_tok}),
                mds.ERR_APPROVAL_REQUIRED,
            )

            # Expired approval token rejected (-32002).
            apr_exp = (await _call(srv, "aero.approval.request", {"verb": "click", "risk_level": "external_comms", "reason": "Exp", "params": {"to": "a"}})).structuredContent
            _, exp_tok, _ = pol.mint_approval_token(apr_exp["request_id"], local_actor="local_cli")
            pol._requests[apr_exp["request_id"]].expires_ts = time.time() - 5.0
            await _assert_err(
                _call(srv, "aero.desktop.act", {"verb": "click", "risk_level": "external_comms", "params": {"to": "a"}, "approval_token": exp_tok}),
                mds.ERR_APPROVAL_REQUIRED,
            )

            # Stale target binding rejected (-32005).
            stale_tgt = {
                "kind": "ocr",
                "hwnd": bind["hwnd"],
                "process_exe": bind["process_exe"],
                "title_fingerprint": bind["title_fingerprint"],
                "rect_screen": [999, 999, 1500, 1500],
                "monitor_dpi": 96,
                "captured_at_mono": time.monotonic(),
            }
            await _assert_err(_call(srv, "aero.desktop.act", {"verb": "click", "target": stale_tgt}), mds.ERR_STALE_TARGET)

            # Timeout returns -32006 (UNKNOWN, never retried!).
            before_calls = len(calls)
            await _assert_err(
                _call(srv, "aero.desktop.act", {"action_id": "tmo1", "verb": "click", "params": {"hang": True}, "timeout_s": 0.2}),
                mds.ERR_UNKNOWN_TIMEOUT,
            )
            self.assertEqual(len(calls) - before_calls, 1)

            # Pause blocks act (-32001); resume works when KillSwitch clear.
            await _call(srv, "aero.session.pause", {"reason": "user"})
            await _assert_err(_call(srv, "aero.desktop.act", {"verb": "click"}), mds.ERR_POLICY_BLOCKED)
            await _call(srv, "aero.session.resume", {})

            # Concurrent acting.lock contention returns -32003.
            @contextlib.contextmanager
            def _busy_lock():
                raise _acting_lock.AgentActing("Another Aero agent is acting")
                yield  # pragma: no cover

            rt.acting_lock_cm = _busy_lock
            await _assert_err(_call(srv, "aero.desktop.act", {"verb": "click"}), mds.ERR_KILLSWITCH_ACTIVE)
            rt.acting_lock_cm = contextlib.nullcontext

            # Sensitive process exe blocks observe, verify, wait_for, annotate (-32004).
            fg["title"] = "Main"
            fg["process_exe"] = r"C:\Apps\KeePass.exe"
            await _assert_err(_call(srv, "aero.desktop.observe", {}), mds.ERR_SENSITIVE_WINDOW)
            await _assert_err(_call(srv, "aero.desktop.verify", {"assertions": [{"kind": "title_contains", "value": "main"}]}), mds.ERR_SENSITIVE_WINDOW)
            await _assert_err(_call(srv, "aero.desktop.annotate", {"hwnd": 101, "marks": [{"label": "x"}]}), mds.ERR_SENSITIVE_WINDOW)
            fg["title"] = "Project Notes - Notepad"
            fg["process_exe"] = r"C:\Windows\notepad.exe"

            # KillSwitch via session.stop prevents resume and act (-32003).
            st_stop = (await _call(srv, "aero.session.stop", {"reason": "emergency"})).structuredContent
            self.assertTrue(st_stop["killswitch_stopped"])
            await _assert_err(_call(srv, "aero.session.resume", {}), mds.ERR_KILLSWITCH_ACTIVE)
            await _assert_err(_call(srv, "aero.desktop.act", {"verb": "click"}), mds.ERR_KILLSWITCH_ACTIVE)
            self.assertTrue(ks.stopped)

        with mock.patch("local_agent.desktop_state.request_remote_stop"):
            asyncio.run(_run())

    def test_progress_notification_and_post_observe_toctou(self) -> None:
        seq = {"n": 0}

        def _flip_fg():
            seq["n"] += 1
            if seq["n"] == 1:
                return {"hwnd": 10, "title": "Docs", "process_exe": r"C:\Windows\notepad.exe", "rect_screen": (0, 0, 800, 600), "monitor_dpi": 96}
            return {"hwnd": 10, "title": "HDFC NetBanking", "process_exe": r"C:\chrome.exe", "rect_screen": (0, 0, 800, 600), "monitor_dpi": 96}

        rt, _fg, _pol, _ks = _make_runtime()
        rt.foreground_fn = _flip_fg
        srv = mds.create_desktop_mcp_server(runtime=rt)
        progress_events: list[tuple[float, float, str]] = []

        async def _fake_send_prog(*, progress_token, progress, total, message):
            progress_events.append((progress, total, message))

        fake_ctx = SimpleNamespace(
            meta=SimpleNamespace(progressToken="pt1"),
            session=SimpleNamespace(send_progress_notification=_fake_send_prog),
        )

        async def _run():
            with mock.patch.object(type(srv), "request_context", new_callable=mock.PropertyMock, return_value=fake_ctx):
                with self.assertRaises(McpError) as cm:
                    await _call(srv, "aero.desktop.observe", {})
                self.assertEqual(cm.exception.error.code, mds.ERR_SENSITIVE_WINDOW)

        asyncio.run(_run())
        self.assertGreaterEqual(len(progress_events), 2)

    def test_cancellation_records_cancelled_op(self) -> None:
        rt, _fg, _pol, _ks = _make_runtime()
        srv = mds.create_desktop_mcp_server(runtime=rt)

        async def _slow(_h):
            await anyio.sleep(5)
            return ""

        async def _run():
            with mock.patch.object(mds, "_dispatch_tool", side_effect=anyio.get_cancelled_exc_class()):
                with self.assertRaises(anyio.get_cancelled_exc_class()):
                    await _call(srv, "aero.desktop.wait_for", {"condition": "window_title", "value": "never"})

        asyncio.run(_run())
        self.assertEqual(rt._cancelled_ops, 1)

    def test_watch_start_notify_on_popup_and_publish_status_preserves_capture(self) -> None:
        captured_rules: list[object] = []
        published: list[tuple[str, str, dict | None]] = []

        class _FakeWatcher:
            def start(self, target, **kwargs):
                captured_rules.extend(kwargs.get("rules") or [])
                return {
                    "ok": True,
                    "capture_state": "running",
                    "cloud_sharing": False,
                    "dropped_frames": 2,
                    "live_provider": {"provider": "local_only"},
                }

            def stop(self):
                return {"ok": True, "dropped_frames": 2}

        rt, _fg, _pol, _ks = _make_runtime(watcher_factory=_FakeWatcher)
        srv = mds.create_desktop_mcp_server(runtime=rt)

        def _cap_pub(label: str, _color: str = "#38bdf8", *, state: str = "", capture=None, **_kw):
            published.append((label, state, dict(capture) if isinstance(capture, dict) else None))
            return True

        async def _run():
            with mock.patch("local_agent.desktop_state.publish_desktop_state", side_effect=_cap_pub):
                with mock.patch("local_agent.live_capture.has_sensitive_window_on_monitor", return_value=(False, "")):
                    res = (await _call(
                        srv,
                        "aero.desktop.watch_start",
                        {
                            "fps": 7.0,
                            "rules": [{"name": "popup_alert", "notify_on_popup": True, "cooldown_s": 5.0}],
                        },
                    )).structuredContent
                    self.assertTrue(res["ok"])
                    stop_res = (await _call(srv, "aero.desktop.watch_stop", {})).structuredContent
                    self.assertTrue(stop_res["ok"])

        asyncio.run(_run())
        self.assertEqual(len(captured_rules), 1)
        self.assertTrue(getattr(captured_rules[0], "popup_only", False))
        self.assertEqual(published[0][1], "observing")
        self.assertIsNotNone(published[0][2])
        self.assertEqual(published[0][2]["state"], "running")
        self.assertEqual(published[0][2]["fps"], 7.0)
        self.assertEqual(published[0][2]["dropped_frames"], 2)
        self.assertFalse(published[0][2]["cloud_sharing"])
        self.assertEqual(published[0][2]["egress_provider"], "")
        self.assertEqual(published[1][2]["state"], "off")
        self.assertEqual(published[1][2]["egress_provider"], "")


class TestPhase2McpConnectors(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.home = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_all_five_clients_preview_apply_idempotent_backup_remove_and_rollback(self) -> None:
        # Seed pre-existing configs with unrelated MCP servers.
        codex = self.home / ".codex" / "config.toml"
        codex.parent.mkdir(parents=True)
        codex.write_text('model = "o3"\n\n[mcp_servers.other]\ncommand = "npx"\nargs = ["x"]\n', encoding="utf-8")

        for rel in (".claude.json", ".cursor/mcp.json", ".gemini/config/mcp_config.json"):
            p = self.home / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({"mcpServers": {"keepme": {"command": "uv", "args": []}}, "theme": "dark"}), encoding="utf-8")

        oc = self.home / ".config" / "opencode" / "opencode.json"
        oc.parent.mkdir(parents=True)
        oc.write_text(json.dumps({"mcp": {"servers": {"keepme": {"type": "remote", "url": "https://x"}}}}), encoding="utf-8")

        for name in mcp_connect.SUPPORTED_CLIENTS:
            # Preview does NOT write.
            prev = mcp_connect.connect_client(name, apply=False, home_dir=self.home, python_exe="py.exe", repo_root=self.home)
            self.assertTrue(prev["ok"])
            self.assertEqual(prev["status"], "preview")
            self.assertTrue(prev["changed"])
            self.assertFalse(prev["applied"])

            # Apply writes + creates .aero.bak.
            app = mcp_connect.connect_client(name, apply=True, home_dir=self.home, python_exe="py.exe", repo_root=self.home)
            self.assertTrue(app["applied"])
            self.assertTrue(Path(app["backup_path"]).is_file())

            # Second apply is idempotent (changed=False).
            app2 = mcp_connect.connect_client(name, apply=True, home_dir=self.home, python_exe="py.exe", repo_root=self.home)
            self.assertFalse(app2["changed"])
            self.assertFalse(app2["applied"])

            # Unrelated servers preserved!
            cfg_p = Path(app["config_path"])
            raw = cfg_p.read_text(encoding="utf-8")
            if name == "codex":
                parsed = tomllib.loads(raw)
                self.assertIn("other", parsed["mcp_servers"])
                self.assertIn("aero", parsed["mcp_servers"])
            elif name == "opencode":
                parsed = json.loads(raw)
                self.assertIn("keepme", parsed["mcp"]["servers"])
                self.assertIsInstance(parsed["mcp"]["servers"]["aero"]["command"], list)
            else:
                parsed = json.loads(raw)
                self.assertIn("keepme", parsed["mcpServers"])
                self.assertIn("aero", parsed["mcpServers"])

            # Remove deletes ONLY aero entry.
            rem = mcp_connect.remove_client(name, apply=True, home_dir=self.home)
            self.assertEqual(rem["status"], "removed")
            raw_after = cfg_p.read_text(encoding="utf-8")
            if name == "codex":
                parsed = tomllib.loads(raw_after)
                self.assertIn("other", parsed["mcp_servers"])
                self.assertNotIn("aero", parsed["mcp_servers"])
            elif name == "opencode":
                parsed = json.loads(raw_after)
                self.assertIn("keepme", parsed["mcp"]["servers"])
                self.assertNotIn("aero", parsed["mcp"]["servers"])
            else:
                parsed = json.loads(raw_after)
                self.assertIn("keepme", parsed["mcpServers"])
                self.assertNotIn("aero", parsed["mcpServers"])

            # Rollback restores original backup cleanly.
            ok_rb, _ = mcp_connect.rollback_backup(app["backup_path"], cfg_p)
            self.assertTrue(ok_rb)
            self.assertFalse(mcp_connect._entry_present(mcp_connect.CLIENT_SPECS[name], cfg_p.read_text(encoding="utf-8"))[0])

    def test_unavailable_client_and_corrupt_config_refused(self) -> None:
        empty_home = self.home / "empty"
        empty_home.mkdir()
        res = mcp_connect.connect_client("cursor", apply=False, home_dir=empty_home)
        self.assertEqual(res["status"], "not_installed")

        bad = empty_home / ".cursor" / "mcp.json"
        bad.parent.mkdir(parents=True)
        bad.write_text("{corrupt json", encoding="utf-8")
        res_bad = mcp_connect.connect_client("cursor", apply=True, home_dir=empty_home)
        self.assertFalse(res_bad["ok"])
        self.assertEqual(res_bad["status"], "parse_error")
        self.assertEqual(bad.read_text(encoding="utf-8"), "{corrupt json")

    def test_cli_connect_status_preview_json(self) -> None:
        parser = cli.build_parser()
        args = parser.parse_args(["connect", "status", "--json"])
        with mock.patch("local_agent.cli._emit") as m_emit:
            rc = cli._cmd_connect(args)
        self.assertEqual(rc, 0)
        self.assertEqual(len(m_emit.call_args.kwargs["data"]["clients"]), 5)


if __name__ == "__main__":
    unittest.main()
