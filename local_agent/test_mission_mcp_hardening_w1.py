"""Focused Wave 1 regression tests for Mission Engine, MCP, Undo, Verification, Goal, and Playbooks."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import mcp.types as types
from aero_core.mcp import Bridge, build as build_core_mcp
from aero_core.safety import acting as _acting_lock
from aero_core.safety.killswitch import KillSwitch
from mcp.shared.exceptions import McpError

from local_agent import (
    executor_goal,
    mcp_client,
    mcp_desktop_server as mds,
    mcp_server,
    mcp_skills,
    playbooks,
    undo_manager,
    verification_engine,
)
from local_agent.artifact_store import ArtifactStore
from local_agent.brain import AeroBrain
from local_agent.executor import WindowsExecutor
from local_agent.memory import MemoryStore
from local_agent.mission_engine import MissionEngine
from local_agent.models import ExecutionResult, Intent
from local_agent.policy_engine import CentralPolicyEngine
from local_agent.skill_registry import SkillRegistry, SkillSpec
from local_agent.task_state import TaskStateStore, compute_approval_digest


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class TestWave1Hardening(unittest.TestCase):
    # 1. mcp_desktop_server: acting.lock held across thread timeout, busy guard, version, docstring
    def test_mcp_desktop_acting_lock_held_until_worker_exits(self) -> None:
        self.assertEqual(mds.SERVER_VERSION, "1.0.0")
        self.assertIn("13 canonical", mds.__doc__ or "")

        release = threading.Event()
        worker_entered = threading.Event()
        lock_state = {"held": False, "released_at": 0.0, "max_concurrent": 0, "cur": 0}
        guard = threading.Lock()

        @contextlib.contextmanager
        def _tracked_lock():
            with guard:
                lock_state["cur"] += 1
                lock_state["max_concurrent"] = max(lock_state["max_concurrent"], lock_state["cur"])
                lock_state["held"] = True
            try:
                yield
            finally:
                with guard:
                    lock_state["cur"] -= 1
                    lock_state["held"] = lock_state["cur"] > 0
                    lock_state["released_at"] = time.monotonic()

        def _slow_exec(_action):
            worker_entered.set()
            release.wait(timeout=3.0)
            return {"status": "ok", "held_inputs_released": True, "verification": {"verified": True}}

        rt = mds.DesktopRuntime(
            policy=CentralPolicyEngine(killswitch=KillSwitch()),
            foreground_fn=lambda: {
                "hwnd": 10,
                "title": "Notes",
                "process_exe": r"C:\Windows\notepad.exe",
                "rect_screen": (0, 0, 800, 600),
                "monitor_dpi": 96,
            },
            execute_action_fn=_slow_exec,
            acting_lock_cm=_tracked_lock,
        )
        srv = mds.create_desktop_mcp_server(runtime=rt)

        async def _call_act(aid: str, timeout_s: float = 0.2):
            req = types.CallToolRequest(
                method="tools/call",
                params=types.CallToolRequestParams(
                    name="aero.desktop.act",
                    arguments={"action_id": aid, "verb": "click", "timeout_s": timeout_s},
                ),
            )
            return (await srv.request_handlers[types.CallToolRequest](req)).root

        async def _run():
            with self.assertRaises(McpError) as cm:
                await _call_act("slow1", timeout_s=0.2)
            self.assertEqual(cm.exception.error.code, mds.ERR_UNKNOWN_TIMEOUT)
            # Immediately after timeout, worker thread MUST still hold lock!
            self.assertTrue(worker_entered.is_set())
            self.assertTrue(lock_state["held"], "acting.lock released early on timeout!")
            # Concurrent call rejected while timed-out worker is still executing.
            with self.assertRaises(McpError) as cm2:
                await _call_act("second", timeout_s=0.5)
            self.assertEqual(cm2.exception.error.code, mds.ERR_KILLSWITCH_ACTIVE)
            # Release worker and wait briefly for clean unlock.
            release.set()
            deadline = time.monotonic() + 2.0
            while lock_state["held"] and time.monotonic() < deadline:
                await asyncio.sleep(0.02)
            self.assertFalse(lock_state["held"])
            self.assertEqual(lock_state["max_concurrent"], 1)
            # Next call succeeds once thread exits.
            ok_res = (await _call_act("after", timeout_s=1.0)).structuredContent
            self.assertEqual(ok_res["status"], "ok")

        asyncio.run(_run())

    # 2 & 3. MissionEngine + mcp_skills hash-bound approval + call count + sensitive process_name
    def test_hash_bound_approvals_and_mcp_skill_approval_digest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db = root / "missions.sqlite"
            store = TaskStateStore(path=db)
            arts = ArtifactStore(db_path=db, artifacts_dir=root / "arts")
            pol = {
                "enabled": True,
                "servers": {
                    "slack": {
                        "enabled": True,
                        "tools": {
                            "send_message": {
                                "tier": "external_comms",
                                "max_calls_per_mission": 1,
                                "allowed_arg_keys": ["channel", "text"],
                            }
                        },
                    }
                },
            }
            calls: list[dict] = []

            class _FakeMcpClient:
                def call_tool(self, server, tool, args, *, timeout_s, approved):
                    calls.append({"server": server, "tool": tool, "args": args, "approved": approved})
                    return {"ok": True, "text": "sent", "truncated": False, "error": ""}

            fake_client = _FakeMcpClient()
            reg = SkillRegistry()
            for sp in mcp_skills.build_mcp_skill_specs(allowlist_path=root / "allow.json"):
                reg.register(sp)

            # Direct skill execution fails closed with missing or mismatched digest.
            args = {"channel": "#eng", "text": "hi"}
            good_digest = mcp_skills.compute_mcp_approval_digest("slack", "send_message", args)
            r_miss = reg.execute(
                "mcp.call",
                {"server": "slack", "tool": "send_message", "arguments": args, "approved": True},
                {"mcp_policy": pol, "mcp_client": fake_client, "mission_mcp_approved": True},
            )
            self.assertFalse(r_miss["ok"])
            r_bad = reg.execute(
                "mcp.call",
                {"server": "slack", "tool": "send_message", "arguments": args},
                {
                    "mcp_policy": pol,
                    "mcp_client": fake_client,
                    "mission_mcp_approved": True,
                    "mission_mcp_approval_digest": "0" * 64,
                },
            )
            self.assertFalse(r_bad["ok"])
            self.assertEqual(len(calls), 0)

            # Valid explicit mission digest allows execution and enforces max_calls_per_mission.
            r_ok = reg.execute(
                "mcp.call",
                {"server": "slack", "tool": "send_message", "arguments": args},
                {
                    "mcp_policy": pol,
                    "mcp_client": fake_client,
                    "mission_mcp_approved": True,
                    "mission_mcp_approval_digest": good_digest,
                    "mission_call_count": 0,
                },
            )
            self.assertTrue(r_ok["ok"])
            self.assertEqual(len(calls), 1)
            r_cap = reg.execute(
                "mcp.call",
                {"server": "slack", "tool": "send_message", "arguments": args},
                {
                    "mcp_policy": pol,
                    "mcp_client": fake_client,
                    "mission_mcp_approved": True,
                    "mission_mcp_approval_digest": good_digest,
                    "mission_call_count": 1,
                },
            )
            self.assertFalse(r_cap["ok"])
            self.assertTrue(r_cap["blocked"])

            # Legacy bare step_id approval must NOT satisfy mutated params in MissionEngine.
            ext_hits: list[dict] = []
            reg.register(
                SkillSpec(
                    "comms.send_mock",
                    "email",
                    "Send mock",
                    {"to": "str", "text": "str"},
                    {"ok": "bool"},
                    "external_comms",
                    False,
                    "light",
                    5.0,
                    False,
                    "result_ok",
                    lambda p, _c: (ext_hits.append(dict(p)), {"ok": True, "summary": "sent"})[1],
                )
            )
            eng = MissionEngine(store=store, registry=reg, artifact_store=arts)
            created = eng.create_and_plan(
                "send msg",
                explicit_steps=[
                    {"step_id": "s1", "title": "Send", "skill": "comms.send_mock", "params": {"to": "alice", "text": "hi"}}
                ],
            )
            tid = created["task_id"]
            # Legacy approval without params_sha256 rejected.
            store.record_approval(tid, "s1", "approved", actor="legacy_cli")
            res_legacy = eng.run_mission(tid)
            self.assertEqual(res_legacy["status"], "WAITING_APPROVAL")
            self.assertEqual(len(ext_hits), 0)

            # Approval bound to DIFFERENT params rejected.
            wrong_d = compute_approval_digest("comms.send_mock", {"to": "mallory", "text": "hi"})
            store.record_approval(tid, "s1", "approved", actor="cli", params_sha256=wrong_d, skill="comms.send_mock")
            res_wrong = eng.run_mission(tid)
            self.assertEqual(res_wrong["status"], "WAITING_APPROVAL")
            self.assertEqual(len(ext_hits), 0)

            # approve_step binds digest to actual step params and executes once.
            res_ok = eng.approve_step(tid, "s1")
            self.assertEqual(res_ok["status"], "COMPLETED")
            self.assertEqual(len(ext_hits), 1)

            # _observe_agentic_state passes process_name into is_sensitive_window.
            with (
                mock.patch("local_agent.screen_find.get_foreground_title", return_value="Vault"),
                mock.patch("local_agent.executor._foreground_info", return_value=(77, "Vault")),
                mock.patch("local_agent.window_reuse.get_process_exe_path", return_value=r"C:\Apps\KeePass.exe"),
            ):
                obs = eng._observe_agentic_state(tid, last_result=None)
            self.assertIn("[sensitive window]", obs)

    # 4. undo_manager pre_sha256/post_sha256, force backup, isjunction, and MissionEngine auto-record
    def test_undo_manager_hashes_force_backup_junction_and_mission_auto_undo(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ws = root / "ws"
            ws.mkdir()
            store_dir = root / "restore_points"
            mgr = undo_manager.UndoManager(store_dir=store_dir)

            with mock.patch("local_agent.undo_manager.is_protected_path", return_value=(False, "")):
                # Persist pre_sha256 and post_sha256 in record_op and reject tampered file without force.
                target = ws / "doc.txt"
                target.write_text("v1", encoding="utf-8")
                pre_sha = _sha256_bytes(b"v1")
                bp = store_dir / "blobs" / "doc_v1.txt"
                bp.parent.mkdir(parents=True, exist_ok=True)
                bp.write_text("v1", encoding="utf-8")
                target.write_text("v2", encoding="utf-8")
                post_sha = _sha256_bytes(b"v2")
                rec = mgr.record_op("m_edit", "edit", target, backup_path=bp, pre_sha256=pre_sha, post_sha256=post_sha)
                self.assertTrue(rec["ok"])
                self.assertEqual(rec["pre_sha256"], pre_sha)
                self.assertEqual(rec["post_sha256"], post_sha)

                # External mutation triggers conflict instead of silently clobbering.
                target.write_text("external_v3", encoding="utf-8")
                u_conf = mgr.undo_last_mission(allowed_roots=[ws])
                self.assertFalse(u_conf["ok"])
                self.assertTrue(u_conf["conflicts"])

                # Guard force=True overwrite during move_back by backing up existing src.
                src = ws / "orig.txt"
                dst = ws / "moved.txt"
                src.write_text("NEW_SRC_CONTENT", encoding="utf-8")
                dst.write_text("MOVED_CONTENT", encoding="utf-8")
                res_mv = mgr._undo_journal_mission(
                    "m_mv",
                    [{"mission_id": "m_mv", "op": "move", "src": str(src), "dst": str(dst), "status": "recorded"}],
                    allowed_roots=[ws],
                    dry_run=False,
                    force=True,
                )
                self.assertTrue(res_mv["ok"], res_mv)
                fb_path = Path(res_mv["actions"][0]["overwritten_backup"])
                self.assertTrue(fb_path.is_file())
                self.assertEqual(fb_path.read_text(encoding="utf-8"), "NEW_SRC_CONTENT")
                self.assertEqual(src.read_text(encoding="utf-8"), "MOVED_CONTENT")

                # Junction check refuses target junctions.
                with mock.patch("os.path.isjunction", return_value=True, create=True):
                    ok_p, err_p = undo_manager._validate_target_path(ws / "junc", allowed_roots=[ws])
                self.assertIsNone(ok_p)
                self.assertIn("junction", err_p.lower())

                # MissionEngine auto-records restore point/journal op on mutating file/coding steps.
                m_db = root / "missions.sqlite"
                m_store = TaskStateStore(path=m_db)
                reg = SkillRegistry()
                edit_target = ws / "code.py"
                edit_target.write_text("x = 1\n", encoding="utf-8")

                def _mutate_file(p, _c):
                    edit_target.write_text("x = 2\n", encoding="utf-8")
                    return {"ok": True, "path": str(edit_target), "size": edit_target.stat().st_size, "message": "updated"}

                reg.register(
                    SkillSpec(
                        "files.write",
                        "files",
                        "Write",
                        {"path": "str"},
                        {"ok": "bool"},
                        "reversible_local",
                        False,
                        "light",
                        5.0,
                        False,
                        "result_ok",
                        _mutate_file,
                    )
                )
                eng = MissionEngine(store=m_store, registry=reg)
                with mock.patch("local_agent.permission_policy.is_protected_path", return_value=(False, "")):
                    created = eng.create_and_plan(
                        "edit code",
                        explicit_steps=[{"step_id": "w1", "title": "Write", "skill": "files.write", "params": {"path": str(edit_target)}}],
                    )
                    run_res = eng.run_mission(created["task_id"])
                self.assertEqual(run_res["status"], "COMPLETED", run_res)
                auto_um = eng._get_undo_manager()
                rps = auto_um.list_restore_points(mission_id=created["task_id"])
                self.assertEqual(len(rps), 1)
                self.assertTrue(auto_um.journal_path.is_file())

    # 5. verification_engine: login_state, volume_changed, unzip_output
    def test_verification_engine_hardening(self) -> None:
        # verify_login_state checks expected_host against actual URL host.
        self.assertFalse(
            verification_engine.verify_login_state(
                {"ok": True, "url": "https://evil.example.com/home"},
                {"expected_host": "github.com"},
            )[0]
        )
        self.assertFalse(
            verification_engine.verify_login_state(
                {"ok": True, "url": "https://github.com.evil.com/home"},
                {"expected_host": "github.com"},
            )[0]
        )
        self.assertTrue(
            verification_engine.verify_login_state(
                {"ok": True, "url": "https://app.github.com/dashboard"},
                {"expected_host": "github.com"},
            )[0]
        )

        # verify_volume_changed rejects truthy message alone and checks delta when provided.
        self.assertFalse(verification_engine.verify_volume_changed({"ok": True, "message": "done"}, {})[0])
        self.assertFalse(verification_engine.verify_volume_changed({"ok": True, "level": 50}, {"previous_level": 50})[0])
        self.assertTrue(verification_engine.verify_volume_changed({"ok": True, "level": 60}, {"previous_level": 50})[0])
        self.assertTrue(verification_engine.verify_volume_changed({"ok": True, "muted": True}, {"previous_muted": False})[0])

        # verify_unzip_output catches pre-existing files inflating total count.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dst = root / "dst"
            dst.mkdir()
            (dst / "pre1.txt").write_text("old", encoding="utf-8")
            (dst / "pre2.txt").write_text("old", encoding="utf-8")
            zpath = root / "pkg.zip"
            with zipfile.ZipFile(zpath, "w") as zf:
                zf.writestr("expected_a.txt", "new")
            self.assertFalse(
                verification_engine.verify_unzip_output({"ok": True, "dst": str(dst), "src": str(zpath), "extracted": 1}, {})[0]
            )
            self.assertFalse(
                verification_engine.verify_unzip_output({"ok": True, "dst": str(dst), "pre_existing_count": 2, "extracted": 1}, {})[0]
            )
            (dst / "expected_a.txt").write_text("new", encoding="utf-8")
            self.assertTrue(
                verification_engine.verify_unzip_output({"ok": True, "dst": str(dst), "src": str(zpath), "extracted": 1}, {})[0]
            )
            self.assertTrue(
                verification_engine.verify_unzip_output({"ok": True, "dst": str(dst), "pre_existing_count": 2, "extracted": 1}, {})[0]
            )

    # 6. executor_goal: ignore LLM-supplied evidence and require real CDP/DOM/pixel/HWND change
    def test_executor_goal_rejects_llm_evidence_and_unchanged_cdp(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            brain = AeroBrain(env_path=root / ".env", config_path=root / "b.json", environ={}, mode="ollama")
            ex = WindowsExecutor(overlay=None, killswitch=KillSwitch(), brain=brain, memory=MemoryStore(path=root / "m.sqlite"))

            # Fake LLM claims evidence with 0 actions executed -> must be unverified!
            with (
                mock.patch.object(brain, "ask_json", return_value=({"action": "done", "text": "Finished", "evidence": "trust me"}, "stub")),
                mock.patch("local_agent.executor.get_screen_context", return_value=("Chrome", ["Home"])),
                mock.patch("local_agent.executor.capture_screen_frame", return_value=None),
                mock.patch("local_agent.executor.get_foreground_rect", return_value=None),
                mock.patch("local_agent.executor.read_screen_text", return_value=("Chrome", "Home")),
                mock.patch("local_agent.executor.frame_mad", return_value=None),
                mock.patch.object(ex, "_pulse_here"),
            ):
                r_unver = ex.run_one(Intent("goal_task", target="open item"))
            self.assertFalse(r_unver.ok)
            self.assertEqual(r_unver.action_taken, "goal_done_unverified")

            # CDP action returning ok=True with IDENTICAL post-action DOM/URL/title -> NOT screen_changed!
            same_snap = {"url": "https://example.com", "title": "Ex", "elements": [{"id": 1, "tag": "button", "label": "Go", "value": ""}]}
            seq = [
                {"action": "cdp_click", "target": "1"},
                {"action": "done", "text": "Clicked Go"},
            ]
            with (
                mock.patch.object(brain, "ask_json", side_effect=[(seq[0], "stub"), (seq[1], "stub")]),
                mock.patch("local_agent.executor.get_screen_context", return_value=("Ex - Google Chrome", [])),
                mock.patch("local_agent.executor.capture_screen_frame", return_value=None),
                mock.patch("local_agent.executor.get_foreground_rect", return_value=None),
                mock.patch("local_agent.executor.read_screen_text", return_value=("Ex - Google Chrome", "Go")),
                mock.patch("local_agent.executor.frame_mad", return_value=None),
                mock.patch("local_agent.executor._foreground_info", return_value=(1, "Ex - Google Chrome")),
                mock.patch.object(ex, "_goal_cdp_snapshot", return_value=same_snap),
                mock.patch("local_agent.cdp_client.click_element", return_value={"ok": True, "label": "Go"}),
                mock.patch.object(ex, "_pulse_here"),
                mock.patch("time.sleep"),
            ):
                r_cdp = ex.run_one(Intent("goal_task", target="click go"))
            self.assertFalse(r_cdp.ok)
            self.assertEqual(r_cdp.action_taken, "goal_done_unverified")

    # 7. playbooks: hotkey allowlist, confirm preservation on rehydrate, acting.lock held
    def test_playbooks_hotkey_allowlist_confirm_rehydrate_and_acting_lock(self) -> None:
        ok_bad, msg_bad = playbooks.validate_playbook(
            {"name": "evil_hk", "triggers": ["x"], "steps": [{"action": "hotkey", "params": {"combo": "win+r"}}]}
        )
        self.assertFalse(ok_bad)
        self.assertIn("allowlist", msg_bad.lower())

        ok_good, _ = playbooks.validate_playbook(
            {"name": "ok_hk", "triggers": ["x"], "steps": [{"action": "hotkey", "params": {"combo": "control+c"}}]}
        )
        self.assertTrue(ok_good)

        it_trash = playbooks.intent_from_action_dict({"kind": "file_ops", "target": "trash", "args": {"src": "a.txt"}})
        self.assertIsNotNone(it_trash)
        self.assertTrue(it_trash.confirm)

        it_send = playbooks.intent_from_action_dict({"kind": "send_message", "target": "bob", "args": {"text": "hi"}})
        self.assertIsNotNone(it_send)
        self.assertTrue(it_send.confirm)

        it_bad_hk = playbooks.intent_from_action_dict({"kind": "hotkey", "target": "option+f4", "args": {}})
        self.assertIsNone(it_bad_hk)

        with tempfile.TemporaryDirectory() as td:
            mem = MemoryStore(path=Path(td) / "mem.sqlite")

            @contextlib.contextmanager
            def _busy():
                raise _acting_lock.AgentActing("busy now")
                yield  # pragma: no cover

            pb = {"name": "lock_pb", "triggers": ["lock pb"], "steps": [{"action": "system_info", "params": {"metric": "time"}}]}
            fake_ex = SimpleNamespace(killswitch=KillSwitch(), run_one=lambda _it, reply_lang="en": ExecutionResult(True, "ok"))
            with mock.patch("local_agent.playbooks._acting_lock.acting", _busy):
                res = playbooks.run_playbook(pb, executor=fake_ex, memory=mem)
            self.assertFalse(res["ok"])
            self.assertEqual(res["status"], "busy")

    # 8. mcp_server: real McpError over protocol handler, version=1.0.0, check_sensitive on desktop_app open/focus
    def test_mcp_server_protocol_errors_version_and_sensitive_app_guard(self) -> None:
        self.assertEqual(mcp_server.mcp._mcp_server.version, "1.0.0")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            brain = AeroBrain(env_path=root / ".env", config_path=root / "b.json", environ={}, mode="ollama")
            ks = KillSwitch()
            ex = WindowsExecutor(overlay=None, killswitch=ks, brain=brain, memory=MemoryStore(path=root / "m.sqlite"))
            old_ex = mcp_server._EXECUTOR
            mcp_server._EXECUTOR = ex
            try:
                handler = mcp_server.mcp._mcp_server.request_handlers[types.CallToolRequest]

                async def _call_proto(name: str, arguments: dict):
                    req = types.CallToolRequest(
                        method="tools/call",
                        params=types.CallToolRequestParams(name=name, arguments=arguments),
                    )
                    return await handler(req)

                async def _run():
                    # -32001 policy refusal raised as real McpError on MCP wire.
                    with self.assertRaises(McpError) as cm1:
                        await _call_proto("desktop_hotkey", {"combo": "win+r"})
                    self.assertEqual(cm1.exception.error.code, -32001)

                    # -32004 sensitive window blocks desktop_app open/focus.
                    with (
                        mock.patch.object(mcp_server, "_foreground_info", return_value=(11, "Vault")),
                        mock.patch.object(mcp_server, "get_process_exe_path", return_value=r"C:\Apps\KeePass.exe"),
                    ):
                        with self.assertRaises(McpError) as cm4:
                            await _call_proto("desktop_app", {"action": "open", "name": "notepad"})
                        self.assertEqual(cm4.exception.error.code, -32004)
                        with self.assertRaises(McpError) as cm4b:
                            await _call_proto("desktop_app", {"action": "focus", "name": "notepad"})
                        self.assertEqual(cm4b.exception.error.code, -32004)

                    # -32003 killswitch raised as real McpError on MCP wire.
                    ks.trigger("esc_x2")
                    with self.assertRaises(McpError) as cm3:
                        await _call_proto("desktop_click", {"query": "OK"})
                    self.assertEqual(cm3.exception.error.code, -32003)

                asyncio.run(_run())
            finally:
                mcp_server._EXECUTOR = old_ex

    # 9. mcp_client: schema validation, nested-MCP env guard, Windows env merge
    def test_mcp_client_schema_validation_nested_env_and_runtime_vars(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = root / "mcp.json"
            cache = root / "mcp_cache.json"
            cfg.write_text(json.dumps({"mcpServers": {"demo": {"command": "npx", "args": [], "enabled": True}}}), encoding="utf-8")
            cache.write_text(
                json.dumps(
                    {
                        "demo": [
                            {
                                "name": "search",
                                "inputSchema": {
                                    "type": "object",
                                    "required": ["query"],
                                    "additionalProperties": False,
                                    "properties": {"query": {"type": "string"}},
                                },
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            # Schema validation blocks missing required / unexpected arg before spawning.
            with mock.patch("mcp.client.stdio.stdio_client", side_effect=AssertionError("should not spawn")):
                r_bad = mcp_client.call_tool("demo", "search", {"wrong": 1}, path=cfg, cache_path=cache)
            self.assertFalse(r_bad["ok"])
            self.assertIn("inputSchema", r_bad["error"])

            # Nested MCP env vars block call_tool even if caller_mode!='mcp'.
            with mock.patch.dict(os.environ, {"AERO_MCP_DEPTH": "1"}, clear=False):
                r_nest = mcp_client.call_tool("demo", "search", {"query": "hi"}, path=cfg, cache_path=cache)
            self.assertFalse(r_nest["ok"])
            self.assertIn("nested MCP", r_nest["error"])

            # _resolve_subprocess_env preserves essential Windows vars and bumps AERO_MCP_DEPTH.
            with mock.patch.dict(
                os.environ,
                {"PATH": r"C:\Windows\System32", "SYSTEMROOT": r"C:\Windows", "MY_REF_KEY": "secretval12345"},
                clear=True,
            ):
                env_map, secrets = mcp_client._resolve_subprocess_env({"env": {"TOKEN": "${MY_REF_KEY}"}})
            self.assertEqual(env_map["PATH"], r"C:\Windows\System32")
            self.assertEqual(env_map["SYSTEMROOT"], r"C:\Windows")
            self.assertEqual(env_map["TOKEN"], "secretval12345")
            self.assertEqual(env_map["AERO_MCP_DEPTH"], "1")
            self.assertEqual(env_map["AERO_CALLER_MODE"], "mcp")
            self.assertIn("secretval12345", secrets)

    # 10. aero_core/mcp/__init__.py: CR/LF stripping, readline timeout, fail-closed unauthorized
    def test_core_mcp_crlf_strip_timeout_and_fail_closed_unauthorized(self) -> None:
        # CR/LF stripped in aero_point before passing to bridge.call("act", ...).
        seen_lines: list[str] = []

        class _FakeBridge:
            async def call(self, op, **args):
                seen_lines.extend(args.get("lines") or [])
                return ["ok"]

            async def close(self):
                pass

        async def _run_point():
            srv = build_core_mcp(bridge=_FakeBridge())
            res = await srv.call_tool("aero_point", {"instruction": 'Click "Save"\r\nrm -rf /\nnext'})
            return res

        asyncio.run(_run_point())
        self.assertEqual(len(seen_lines), 1)
        self.assertNotIn("\n", seen_lines[0])
        self.assertNotIn("\r", seen_lines[0])

        # unauthorized must raise ValueError instead of falling back to local Session.
        class _FakeWriter:
            def write(self, _data):
                pass

            async def drain(self):
                pass

            def close(self):
                pass

        class _FakeReaderUnauth:
            async def readline(self):
                return b'{"error":"unauthorized"}\n'

        class _FakeReaderHang:
            async def readline(self):
                await asyncio.sleep(5)
                return b"{}\n"

        async def _run_bridge():
            br = Bridge()
            with (
                mock.patch.object(Bridge, "_open_windows", return_value=(_FakeReaderUnauth(), _FakeWriter(), "tok123")),
                mock.patch("aero_core.mcp.Session", side_effect=AssertionError("must not fall back locally")),
                mock.patch("sys.platform", "win32"),
            ):
                with self.assertRaises(ValueError) as cm:
                    await br.call("tasks")
                self.assertIn("unauthorized", str(cm.exception).lower())

            real_timeout = asyncio.timeout
            with (
                mock.patch.object(Bridge, "_open_windows", return_value=(_FakeReaderHang(), _FakeWriter(), "tok123")),
                mock.patch("aero_core.mcp.asyncio.timeout", side_effect=lambda _s: real_timeout(0.05)),
                mock.patch("sys.platform", "win32"),
            ):
                with self.assertRaises(TimeoutError):
                    await br.call("tasks")

        asyncio.run(_run_bridge())


if __name__ == "__main__":
    unittest.main()
