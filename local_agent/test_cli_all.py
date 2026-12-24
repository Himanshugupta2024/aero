"""Automated offline coverage for all Aero CLI subcommands and health_ptt.py."""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import io
import json
import os
import shutil
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from local_agent import cli
from local_agent import health_ptt
from local_agent import mcp_client
from local_agent.app_index import ContactStore
from local_agent.brain import AeroBrain, BrainReply
from local_agent.memory import MemoryStore
from local_agent.router import IntentRouter

_TRACKED_HOME_FILES = frozenset(
    {
        "brain.json",
        "memory.sqlite",
        "contacts.json",
        "utterances.jsonl",
        "mcp.json",
        "mcp_cache.json",
        "mic.json",
        "file_undo.json",
        "briefing.json",
        "clipboard.sqlite",
    }
)


def _snapshot_real_home() -> dict[str, tuple[int, int]]:
    home = Path.home() / ".aero"
    if not home.is_dir():
        return {}
    return {
        p.name: (p.stat().st_mtime_ns, p.stat().st_size)
        for p in home.iterdir()
        if p.is_file() and p.name in _TRACKED_HOME_FILES
    }


def _extract_subcommands(parser: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return dict(action.choices)
    return {}


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = cli.main(argv)
    return rc, out.getvalue(), err.getvalue()


class _FakeHomeGuardMixin:
    def setUp(self) -> None:
        self._home_before = _snapshot_real_home()

    def tearDown(self) -> None:
        home_after = _snapshot_real_home()
        self.assertEqual(  # type: ignore[attr-defined]
            self._home_before,
            home_after,
            msg="Tests must never create or mutate real ~/.aero files!",
        )


class TestCliAllSubcommands(_FakeHomeGuardMixin, unittest.TestCase):
    def test_all_subcommands_help_and_minimum_coverage(self) -> None:
        parser = cli.build_parser()
        subs = _extract_subcommands(parser)
        self.assertGreaterEqual(
            len(subs),
            20,
            msg=f"Expected >= 20 CLI subcommands, found {len(subs)}: {sorted(subs)}",
        )
        for name in sorted(subs):
            with self.subTest(subcommand=name):
                rc, out, err = _run_cli([name, "--help"])
                self.assertEqual(rc, 0, msg=f"'{name} --help' exited {rc}, stderr={err!r}")
                self.assertIn("usage:", (out + err).lower())
                self.assertIn(name, (out + err).lower())

        mcp_subs = _extract_subcommands(subs["mcp"])
        self.assertGreaterEqual(len(mcp_subs), 6)
        for mname in sorted(mcp_subs):
            with self.subTest(mcp_subcommand=mname):
                rc, out, err = _run_cli(["mcp", mname, "--help"])
                self.assertEqual(rc, 0, msg=f"'mcp {mname} --help' exited {rc}, stderr={err!r}")
                self.assertIn("usage:", (out + err).lower())

    def test_smoke_every_registered_subcommand(self) -> None:
        subs = _extract_subcommands(cli.build_parser())
        tested: set[str] = set()

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mem_path = root / "mem.sqlite"
            con_path = root / "contacts.json"
            cfg_path = root / "brain.json"
            env_path = root / ".env"
            utt_path = root / "utterances.jsonl"

            def _make_iso_mem() -> MemoryStore:
                return MemoryStore(path=mem_path)

            def _make_iso_con() -> ContactStore:
                return ContactStore(path=con_path)

            def _make_iso_brain() -> AeroBrain:
                return AeroBrain(env_path=env_path, config_path=cfg_path, environ={}, mode="ollama")

            fake_brain = mock.Mock()
            fake_brain.ask_text.return_value = BrainReply(ok=True, text="pong", provider="ollama", model="qwen3.5:2b")
            fake_brain._active_secrets.return_value = ()

            # 1. ask
            with mock.patch.object(cli, "_make_brain", return_value=fake_brain):
                rc, out, err = _run_cli(["ask", "ping", "--json"])
            self.assertEqual(rc, 0, err)
            self.assertEqual(json.loads(out)["data"]["reply"], "pong")
            rc_u, out_u, _ = _run_cli(["ask", "--json"])
            self.assertEqual(rc_u, 2)
            self.assertEqual(json.loads(out_u)["status"], "usage_error")
            tested.add("ask")

            # 2. run (--dry-run)
            iso_router = IntentRouter(brain=_make_iso_brain(), memory=_make_iso_mem())
            with (
                mock.patch.object(cli, "IntentRouter", return_value=iso_router),
                mock.patch.object(cli, "DEFAULT_UTTERANCE_LOG", utt_path),
                mock.patch.object(cli, "log_utterance"),
                mock.patch.object(cli, "get_foreground_title", return_value="PowerShell"),
            ):
                rc, out, err = _run_cli(["run", "open notepad", "--dry-run", "--json"])
            self.assertEqual(rc, 0, err)
            self.assertEqual(json.loads(out)["status"], "dry_run")
            tested.add("run")

            # 3. goal (--dry-run)
            with (
                mock.patch.object(cli, "IntentRouter", return_value=iso_router),
                mock.patch.object(cli, "DEFAULT_UTTERANCE_LOG", utt_path),
                mock.patch.object(cli, "log_utterance"),
                mock.patch.object(cli, "get_foreground_title", return_value="PowerShell"),
            ):
                rc, out, err = _run_cli(["goal", "draft weekly summary", "--max-turns", "99", "--dry-run", "--json"])
            self.assertEqual(rc, 0, err)
            payload = json.loads(out)
            self.assertEqual(payload["status"], "dry_run")
            self.assertEqual(payload["intents"][0]["kind"], "goal_task")
            self.assertEqual(payload["intents"][0]["args"]["max_turns"], 15)
            tested.add("goal")

            # 4. voice (mocked mutex + voice loop)
            async def _fake_voice(**_kwargs) -> int:
                return 0

            with (
                mock.patch.object(cli, "acquire_voice_mutex", return_value=123),
                mock.patch.object(cli, "release_voice_mutex") as m_rel,
                mock.patch.object(cli, "ensure_local_servers", return_value=(True, True)) as m_srv,
                mock.patch.object(cli, "IntentRouter", return_value=iso_router),
                mock.patch.object(cli, "_run_voice", side_effect=_fake_voice) as m_voice,
            ):
                rc, _, err = _run_cli(["voice", "--no-overlay", "--no-speak"])
            self.assertEqual(rc, 0, err)
            m_srv.assert_called_once()
            self.assertFalse(m_voice.call_args.kwargs["standby"])
            m_rel.assert_called_once_with(123)
            tested.add("voice")

            # 5. standby (--startup when mutex already held)
            with (
                mock.patch.object(cli, "acquire_voice_mutex", return_value=None),
                mock.patch.object(cli, "_run_voice") as m_voice_sb,
            ):
                rc, _, _ = _run_cli(["standby", "--startup"])
            self.assertEqual(rc, 0)
            m_voice_sb.assert_not_called()
            tested.add("standby")

            # 6. mic
            fake_devs = [{"index": 1, "name": "Test Mic", "host": "MME", "rate": 16000, "channels": 1}]
            saved_mic: list[str] = []
            with (
                mock.patch.object(cli, "list_input_devices", return_value=fake_devs),
                mock.patch.object(cli, "load_preferred_mic", return_value=""),
                mock.patch.object(cli, "resolve_input_device", return_value=(1, "IN[1] Test Mic")),
                mock.patch.object(cli, "save_preferred_mic", side_effect=saved_mic.append),
                mock.patch.object(cli, "_mutex_held", return_value=False),
            ):
                rc, out, err = _run_cli(["mic", "list", "--json"])
                rc_r, out_r, err_r = _run_cli(["mic", "reset", "--json"])
            self.assertEqual(rc, 0, err)
            self.assertEqual(len(json.loads(out)["data"]["devices"]), 1)
            self.assertEqual(rc_r, 0, err_r)
            self.assertEqual(saved_mic, [""])
            tested.add("mic")

            # 7. memory (temp sqlite)
            with mock.patch.object(cli, "MemoryStore", side_effect=_make_iso_mem):
                rc1, _, err1 = _run_cli(["memory", "add", "city", "Bengaluru", "--json"])
                rc2, out2, _ = _run_cli(["memory", "list", "--json"])
                rc3, out3, _ = _run_cli(["memory", "recall", "city", "--json"])
                rc4, out4, _ = _run_cli(["memory", "history", "5", "--json"])
                rc5, _, _ = _run_cli(["memory", "forget", "city", "--json"])
            self.assertEqual((rc1, rc2, rc3, rc4, rc5), (0, 0, 0, 0, 0), err1)
            self.assertEqual(json.loads(out2)["data"][0]["key"], "city")
            self.assertEqual(json.loads(out3)["data"]["value"], "Bengaluru")
            self.assertIsInstance(json.loads(out4)["data"], list)
            tested.add("memory")

            # 8. contacts (temp json)
            with mock.patch.object(cli, "ContactStore", side_effect=_make_iso_con):
                rc1, _, err1 = _run_cli(["contacts", "add", "rahul", "+919999999999", "--json"])
                rc2, _, _ = _run_cli(["contacts", "alias", "rahul", "rahl", "--json"])
                rc3, out3, _ = _run_cli(["contacts", "list", "--json"])
                rc4, out4, _ = _run_cli(["contacts", "resolve", "rahl", "--json"])
            self.assertEqual((rc1, rc2, rc3, rc4), (0, 0, 0, 0), err1)
            self.assertIn("rahul", json.loads(out3)["data"])
            self.assertEqual(json.loads(out4)["data"]["name"], "rahul")
            tested.add("contacts")

            # 9. brain (temp config/env)
            with mock.patch.object(cli, "_make_brain", side_effect=lambda _a: _make_iso_brain()):
                rc1, out1, err1 = _run_cli(["brain", "status", "--json"])
                rc2, out2, err2 = _run_cli(["brain", "use", "ollama", "--json"])
            self.assertEqual(rc1, 0, err1)
            self.assertEqual(json.loads(out1)["data"]["mode"], "ollama")
            self.assertEqual(rc2, 0, err2)
            self.assertTrue(json.loads(out2)["ok"])
            tested.add("brain")

            # 10. schedule (mocked ScheduleManager; non-interactive daily refuses)
            fake_sched = mock.Mock()
            fake_sched.list_daily_tasks.return_value = ["Aero_Morning (09:00)"]
            with mock.patch.object(cli, "ScheduleManager", return_value=fake_sched):
                rc1, out1, err1 = _run_cli(["schedule", "list", "--json"])
                rc2, out2, _ = _run_cli(["schedule", "daily", "09:00", "open notepad", "--json"])
            self.assertEqual(rc1, 0, err1)
            self.assertEqual(len(json.loads(out1)["data"]), 1)
            self.assertEqual(rc2, 1)
            self.assertEqual(json.loads(out2)["status"], "cancelled")
            fake_sched.create_daily_task.assert_not_called()
            tested.add("schedule")

            # 11. files (--dry-run + mocked execute_file_op)
            with mock.patch("local_agent.file_ops.execute_file_op", return_value={"ok": True, "message": "Would sort 0 files"}) as m_fop:
                rc1, out1, err1 = _run_cli(["files", "sort", "--dry-run", "--json"])
                rc2, out2, err2 = _run_cli(["files", "mkdir", "demo", "--dry-run", "--json"])
            self.assertEqual((rc1, rc2), (0, 0), err1 + err2)
            self.assertEqual(json.loads(out1)["status"], "dry_run")
            self.assertEqual(json.loads(out2)["status"], "dry_run")
            self.assertTrue(all(c.kwargs["dry_run"] is True for c in m_fop.call_args_list))
            tested.add("files")

            # 12. mcp (all nested actions mocked)
            with (
                mock.patch("local_agent.mcp_client.list_servers", return_value=[]),
                mock.patch("local_agent.mcp_client.list_tools", return_value={"ok": True, "tools": {}}),
                mock.patch("local_agent.mcp_client.format_sanitized_config", return_value={"mcpServers": {}}),
                mock.patch("local_agent.mcp_client.add_server", return_value=(True, "added")),
                mock.patch("local_agent.mcp_client.remove_server", return_value=(True, "removed")),
                mock.patch("local_agent.mcp_client.test_server", return_value={"ok": True, "tool_count": 2}),
                mock.patch("local_agent.mcp_client.call_tool", return_value={"ok": True, "text": "ok"}),
                mock.patch("local_agent.mcp_server.mcp_config_snippet", return_value={"mcpServers": {"aero-local": {}}}),
                mock.patch("local_agent.mcp_server.main", return_value=0) as m_serve,
                mock.patch(
                    "local_agent.health_ptt.check_mcp_health",
                    return_value={"ok": True, "total": 1, "healthy": 1, "degraded": 0, "disabled": 0, "errors": 0, "servers": [], "checked_ts": 1.0},
                ) as m_health,
            ):
                self.assertEqual(_run_cli(["mcp", "list", "--json"])[0], 0)
                self.assertEqual(_run_cli(["mcp", "tools", "--json"])[0], 0)
                self.assertEqual(_run_cli(["mcp", "config", "--client", "aero", "--json"])[0], 0)
                self.assertEqual(_run_cli(["mcp", "config", "--client", "aero-local", "--json"])[0], 0)
                self.assertEqual(_run_cli(["mcp", "add", "demo", "--", "python", "-V", "--json"])[0], 0)
                self.assertEqual(_run_cli(["mcp", "test", "demo", "--json"])[0], 0)
                self.assertEqual(_run_cli(["mcp", "call", "demo", "ping", "{}", "--yes", "--json"])[0], 0)
                self.assertEqual(_run_cli(["mcp", "remove", "demo", "--json"])[0], 0)
                self.assertEqual(_run_cli(["mcp", "serve"])[0], 0)
                rc_h, out_h, err_h = _run_cli(["mcp", "health", "--json"])
                self.assertEqual(rc_h, 0, err_h)
                self.assertEqual(json.loads(out_h)["data"]["healthy"], 1)
                self.assertFalse(m_health.call_args.kwargs["live_probe"])
                m_serve.assert_called_once()
            tested.add("mcp")

            # 13. playbook
            sample_pb = {
                "name": "coding_mode",
                "description": "Open tools",
                "triggers": ["coding mode"],
                "requires_confirm": False,
                "steps": [{"action": "system_info", "params": {"metric": "time"}}],
            }
            with (
                mock.patch.object(cli, "MemoryStore", side_effect=_make_iso_mem),
                mock.patch("local_agent.playbooks.load_playbooks", return_value={"coding_mode": sample_pb}),
                mock.patch("local_agent.playbooks.ensure_starter_playbooks", return_value=["coding_mode"]),
                mock.patch("local_agent.playbooks.run_playbook", return_value={"ok": True, "status": "dry_run", "summary": "preview", "steps": []}),
            ):
                self.assertEqual(_run_cli(["playbook", "list", "--json"])[0], 0)
                self.assertEqual(_run_cli(["playbook", "seed", "--json"])[0], 0)
                self.assertEqual(_run_cli(["playbook", "show", "coding_mode", "--json"])[0], 0)
                rc_pb, out_pb, err_pb = _run_cli(["playbook", "run", "coding_mode", "--dry-run", "--json"])
                self.assertEqual(rc_pb, 0, err_pb)
                self.assertEqual(json.loads(out_pb)["status"], "dry_run")
            tested.add("playbook")

            # 14. inbox (temp sqlite)
            iso_mem = _make_iso_mem()
            ok_q, aid = iso_mem.queue_approval(
                "test_source",
                json.dumps({"action": "system_info", "params": {}}),
                "test action",
            )
            self.assertTrue(ok_q, aid)
            with mock.patch.object(cli, "MemoryStore", side_effect=_make_iso_mem):
                rc_l, out_l, err_l = _run_cli(["inbox", "list", "--json"])
                rc_d, out_d, err_d = _run_cli(["inbox", "deny", aid, "--json"])
            self.assertEqual((rc_l, rc_d), (0, 0), err_l + err_d)
            self.assertEqual(len(json.loads(out_l)["data"]), 1)
            self.assertEqual(json.loads(out_d)["status"], "denied")
            tested.add("inbox")

            # 15. briefing (--no-save + mocked build_briefing)
            fake_brief = {
                "lang": "hinglish",
                "markdown": "# Morning Briefing\nAll good.",
                "spoken_summary": "All good.",
                "saved_path": "",
            }
            with (
                mock.patch.object(cli, "MemoryStore", side_effect=_make_iso_mem),
                mock.patch("local_agent.briefing.build_briefing", return_value=fake_brief) as m_br,
            ):
                rc, out, err = _run_cli(["briefing", "--no-save", "--json"])
            self.assertEqual(rc, 0, err)
            self.assertFalse(m_br.call_args.kwargs["save"])
            self.assertIn("Morning Briefing", json.loads(out)["data"]["markdown"])
            tested.add("briefing")

            # 16. web (mocked CDP probe)
            with mock.patch("local_agent.cdp_client.probe_cdp", return_value=None):
                rc1, out1, err1 = _run_cli(["web", "status", "--json"])
                rc2, _, _ = _run_cli(["web", "open", "--json"])
            self.assertEqual(rc1, 0, err1)
            self.assertEqual(json.loads(out1)["status"], "fallback_uia_ocr")
            self.assertEqual(rc2, 2)
            tested.add("web")

            # 17. dev (mocked inspect_repo & explain_error)
            with (
                mock.patch.object(cli, "_make_brain", return_value=fake_brain),
                mock.patch.object(cli, "MemoryStore", side_effect=_make_iso_mem),
                mock.patch(
                    "local_agent.dev_copilot.inspect_repo",
                    return_value={"ok": True, "path": str(root), "branch": "main", "dirty_count": 0, "recent_commits": ["abc init"]},
                ),
                mock.patch(
                    "local_agent.dev_copilot.explain_error",
                    return_value={"ok": True, "explanation": "Root cause: bad input."},
                ),
            ):
                rc1, out1, err1 = _run_cli(["dev", "status", "--json"])
                rc2, out2, err2 = _run_cli(["dev", "explain", "ValueError: bad", "--json"])
            self.assertEqual((rc1, rc2), (0, 0), err1 + err2)
            self.assertEqual(json.loads(out1)["data"]["branch"], "main")
            self.assertIn("Root cause", json.loads(out2)["data"]["explanation"])
            tested.add("dev")

            # 18. tray (mocked run_tray)
            with mock.patch("local_agent.tray.run_tray", return_value=0) as m_tray:
                rc, _, _ = _run_cli(["tray"])
            self.assertEqual(rc, 0)
            m_tray.assert_called_once()
            tested.add("tray")

            # 19. doctor
            with (
                mock.patch.object(cli, "_make_brain", side_effect=lambda _a: _make_iso_brain()),
                mock.patch.object(cli, "_probe_http", return_value=True),
                mock.patch.object(cli, "_mutex_held", return_value=False),
                mock.patch.object(cli, "resolve_input_device", return_value=(None, "default")),
                mock.patch.object(cli, "startup_shortcut_path", return_value=root / "missing.lnk"),
            ):
                rc, out, err = _run_cli(["doctor", "--json"])
            self.assertEqual(rc, 0, err)
            self.assertTrue(json.loads(out)["ok"])
            tested.add("doctor")

            # 20. status
            fake_mcp_health = {"ok": True, "total": 2, "healthy": 1, "degraded": 1, "disabled": 0, "errors": 0, "servers": [], "checked_ts": 1.0}
            with (
                mock.patch.object(cli, "_make_brain", side_effect=lambda _a: _make_iso_brain()),
                mock.patch.object(cli, "MemoryStore", side_effect=_make_iso_mem),
                mock.patch.object(cli, "ContactStore", side_effect=_make_iso_con),
                mock.patch.object(cli, "ScheduleManager", return_value=fake_sched),
                mock.patch("local_agent.playbooks.load_playbooks", return_value={}),
                mock.patch("local_agent.cdp_client.probe_cdp", return_value=None),
                mock.patch("local_agent.resources.format_resource_summary", return_value="RAM: 4096/16384 MB free"),
                mock.patch("local_agent.health_ptt.check_mcp_health", return_value=fake_mcp_health) as m_st_h,
                mock.patch.object(cli, "load_preferred_mic", return_value=""),
                mock.patch.object(cli, "resolve_input_device", return_value=(None, "default")),
                mock.patch.object(cli, "_last_utterance_info", return_value={"dt": "2026-01-01", "status": "ok"}),
                mock.patch.object(cli, "_mutex_held", return_value=False),
                mock.patch.object(cli, "_probe_http", return_value=False),
                mock.patch.object(cli, "_probe_port", return_value=False),
                mock.patch.object(cli, "_running_aero_processes", return_value={"python": 1}),
                mock.patch.object(cli, "_collect_model_availability", return_value={"ollama_installed": [], "ollama_loaded": [], "whisper_models": []}),
                mock.patch.object(cli, "_memory_headroom", return_value={"ram_free_mb": 4096.0, "ram_total_mb": 16384.0, "commit_free_mb": 4096.0, "commit_total_mb": 18000.0}),
                mock.patch.object(cli, "_vram_headroom", return_value={}),
            ):
                rc, out, err = _run_cli(["status", "--json"])
            self.assertEqual(rc, 0, err)
            st_data = json.loads(out)["data"]
            self.assertTrue(json.loads(out)["ok"])
            self.assertEqual(st_data["mic"], "default")
            self.assertIn("RAM: 4096/16384", st_data["resources"])
            self.assertEqual(st_data["mcp_health"]["degraded"], 1)
            self.assertFalse(m_st_h.call_args.kwargs["live_probe"])
            tested.add("status")

            # 22. resources (mocked snapshot + unload)
            from local_agent.resources import ResourceSnapshot

            fake_snap = ResourceSnapshot(16384, 4096, 75.0, 2048, 4096, 3000, 1.0)
            with (
                mock.patch("local_agent.resources.get_resource_snapshot", return_value=fake_snap),
                mock.patch("local_agent.resources.format_resource_summary", return_value="RAM: 4096/16384 MB free"),
                mock.patch("local_agent.resources.unload_ollama", return_value=True) as m_un,
                mock.patch.object(cli, "_make_brain", side_effect=lambda _a: _make_iso_brain()),
            ):
                rc1, out1, err1 = _run_cli(["resources", "--json"])
                rc2, out2, err2 = _run_cli(["resources", "--unload", "--model", "qwen3.5:2b", "--json"])
            self.assertEqual((rc1, rc2), (0, 0), err1 + err2)
            self.assertEqual(json.loads(out1)["data"]["ram_avail_mb"], 4096)
            self.assertTrue(json.loads(out2)["data"]["unloaded"])
            m_un.assert_called_once_with(model="qwen3.5:2b")
            tested.add("resources")

            # 23. audit (temp sqlite)
            iso_mem.log_audit(source="test", action="open_app", target="notepad", ok=True, duration_ms=12, detail="ok Bearer HiddenAudTok123")
            with mock.patch.object(cli, "MemoryStore", side_effect=_make_iso_mem):
                rc_a, out_a, err_a = _run_cli(["audit", "--limit", "5", "--action", "open_app", "--permission", "reversible", "--json"])
            self.assertEqual(rc_a, 0, err_a)
            self.assertEqual(len(json.loads(out_a)["data"]), 1)
            self.assertNotIn("HiddenAudTok123", out_a)
            tested.add("audit")

            # 24. project (temp sqlite)
            with mock.patch.object(cli, "MemoryStore", side_effect=_make_iso_mem):
                rc1, _, err1 = _run_cli(["project", "save", "aero", "--summary", "local assistant", "--next-step", "wire cli", "--decision", "stdlib", "--json"])
                rc2, out2, _ = _run_cli(["project", "show", "aero", "--json"])
                rc3, out3, _ = _run_cli(["project", "list", "--json"])
                rc4, _, _ = _run_cli(["project", "delete", "aero", "--json"])
            self.assertEqual((rc1, rc2, rc3, rc4), (0, 0, 0, 0), err1)
            self.assertEqual(json.loads(out2)["data"]["next_step"], "wire cli")
            self.assertEqual(len(json.loads(out3)["data"]), 1)
            tested.add("project")

            # 25. search (mocked universal_search)
            with (
                mock.patch.object(cli, "MemoryStore", side_effect=_make_iso_mem),
                mock.patch("local_agent.planner.universal_search", return_value=[{"source": "memory", "kind": "fact", "title": "city", "path": "", "snippet": "Bengaluru", "ts": 1.0}]),
            ):
                rc_s, out_s, err_s = _run_cli(["search", "city", "--limit", "5", "--json"])
                rc_su, _, _ = _run_cli(["search", "--json"])
            self.assertEqual(rc_s, 0, err_s)
            self.assertEqual(json.loads(out_s)["data"][0]["title"], "city")
            self.assertEqual(rc_su, 2)
            tested.add("search")

            # 26. plan (dry-run + non-interactive sensitive queues to temp Approval Inbox)
            from local_agent.planner import Subtask, TaskPlan

            fake_plan = TaskPlan(
                plan_id="p_test",
                goal="message rahul hi",
                project="comms",
                steps=[Subtask(id="s1", title="Send message", action="send_message", params={"to": "rahul", "text": "hi"})],
            )
            fake_ex = mock.Mock()
            with (
                mock.patch.object(cli, "MemoryStore", side_effect=_make_iso_mem),
                mock.patch("local_agent.planner.create_plan", return_value=fake_plan),
                mock.patch("local_agent.executor.WindowsExecutor", return_value=fake_ex),
            ):
                rc_pd, out_pd, err_pd = _run_cli(["plan", "message rahul hi", "--dry-run", "--no-llm", "--json"])
                rc_pa, out_pa, _ = _run_cli(["plan", "message rahul hi", "--project", "comms", "--no-llm", "--json"])
            self.assertEqual(rc_pd, 0, err_pd)
            self.assertEqual(json.loads(out_pd)["status"], "dry_run")
            self.assertEqual(rc_pa, 1)
            self.assertEqual(json.loads(out_pa)["status"], "awaiting_approval")
            fake_ex.run_one.assert_not_called()
            self.assertGreaterEqual(len(iso_mem.list_approvals(status="pending")), 1)
            tested.add("plan")

            # 27. news (mocked RSS + briefing)
            fake_news = {
                "ok": True,
                "query": "ai",
                "lang": "en",
                "items": [{"title": "AI update", "source": "Test", "url": "https://example.com", "published": "2026-12-18"}],
                "error": "",
            }
            with (
                mock.patch("local_agent.news_research.fetch_google_news", return_value=fake_news) as m_fn,
                mock.patch("local_agent.news_research.briefing_news", return_value={**fake_news, "summary": "Top summary"}) as m_bn,
                mock.patch("local_agent.news_research.format_news", return_value="AI update — Test"),
            ):
                rc1, out1, err1 = _run_cli(["news", "ai", "--lang", "en", "--limit", "3", "--json"])
                rc2, out2, err2 = _run_cli(["news", "ai", "--summarize", "--no-llm", "--json"])
            self.assertEqual((rc1, rc2), (0, 0), err1 + err2)
            self.assertEqual(m_fn.call_args.kwargs["max_items"], 3)
            m_bn.assert_called_once()
            self.assertEqual(json.loads(out1)["data"]["items"][0]["title"], "AI update")
            self.assertEqual(json.loads(out2)["data"]["summary"], "Top summary")
            tested.add("news")

            # 28. research (mocked deep_research)
            with mock.patch(
                "local_agent.news_research.deep_research",
                return_value={"ok": True, "topic": "rag", "report": "# RAG\nCited [1].", "report_path": ""},
            ) as m_dr:
                rc1, out1, err1 = _run_cli(["research", "rag", "--lang", "hinglish", "--no-llm", "--json"])
                rc2, _, _ = _run_cli(["research", "--json"])
            self.assertEqual(rc1, 0, err1)
            self.assertIsNone(m_dr.call_args.kwargs["save_dir"])
            self.assertIn("RAG", json.loads(out1)["data"]["report"])
            self.assertEqual(rc2, 2)
            tested.add("research")

            # 29. yt (mocked summarize_youtube)
            with mock.patch(
                "local_agent.news_research.summarize_youtube",
                return_value={"ok": True, "video_id": "dQw4w9WgXcQ", "summary": "Key takeaways."},
            ) as m_yt:
                rc1, out1, err1 = _run_cli(["yt", "https://youtu.be/dQw4w9WgXcQ", "--lang", "en", "--no-llm", "--json"])
                rc2, _, _ = _run_cli(["yt", "--json"])
            self.assertEqual(rc1, 0, err1)
            m_yt.assert_called_once()
            self.assertEqual(json.loads(out1)["data"]["summary"], "Key takeaways.")
            self.assertEqual(rc2, 2)
            tested.add("yt")

            # 30. clips (temp clipboard.sqlite)
            from local_agent.clipboard_history import ClipboardHistory

            clip_db = root / "clipboard.sqlite"
            with mock.patch("local_agent.clipboard_history.ClipboardHistory", side_effect=lambda: ClipboardHistory(path=clip_db)):
                rc1, _, err1 = _run_cli(["clips", "save", "hello aero clipboard", "--json"])
                rc2, out2, _ = _run_cli(["clips", "list", "--json"])
                rc3, out3, _ = _run_cli(["clips", "search", "aero", "--json"])
                rc4, out4, _ = _run_cli(["clips", "clear", "--json"])
                rc5, out5, _ = _run_cli(["clips", "clear", "--yes", "--json"])
            self.assertEqual((rc1, rc2, rc3, rc4, rc5), (0, 0, 0, 1, 0), err1)
            self.assertEqual(len(json.loads(out2)["data"]), 1)
            self.assertEqual(len(json.loads(out3)["data"]), 1)
            self.assertEqual(json.loads(out4)["status"], "cancelled")
            self.assertEqual(json.loads(out5)["data"]["deleted"], 1)
            tested.add("clips")

            # 31. office (mocked office_studio)
            sample_csv = root / "data.csv"
            with (
                mock.patch("local_agent.office_studio.csv_to_xlsx", return_value={"ok": True, "path": str(root / "data.xlsx"), "rows": 2, "cols": 2}),
                mock.patch("local_agent.office_studio.read_table_summary", return_value={"ok": True, "headers": ["a", "b"], "row_count": 2}),
                mock.patch("local_agent.office_studio.read_document_text", return_value={"ok": True, "text": "doc body"}),
                mock.patch("local_agent.office_studio.summarize_document", return_value={"ok": True, "summary": "short"}),
            ):
                rc1, _, err1 = _run_cli(["office", "to-xlsx", str(sample_csv), "--no-summary", "--json"])
                rc2, out2, _ = _run_cli(["office", "summary", str(sample_csv), "--json"])
                rc3, out3, _ = _run_cli(["office", "read", str(sample_csv), "--json"])
                rc4, out4, _ = _run_cli(["office", "summarize", str(sample_csv), "--no-llm", "--json"])
            self.assertEqual((rc1, rc2, rc3, rc4), (0, 0, 0, 0), err1)
            self.assertEqual(json.loads(out2)["data"]["row_count"], 2)
            self.assertEqual(json.loads(out3)["data"]["text"], "doc body")
            self.assertEqual(json.loads(out4)["data"]["summary"], "short")
            tested.add("office")

            # 32. learn (isolated temp MemoryStore)
            with (
                mock.patch.object(cli, "MemoryStore", return_value=MemoryStore(path=root / "learn.sqlite")),
                mock.patch("local_agent.learning.DEFAULT_HOME_DIR", root),
            ):
                rc_ls, out_ls, err_ls = _run_cli(["learn", "status", "--json"])
                rc_lr, out_lr, _ = _run_cli(["learn", "review", "--json"])
                rc_le, out_le, _ = _run_cli(["learn", "export", "--json"])
            self.assertEqual((rc_ls, rc_lr, rc_le), (0, 0, 0), err_ls)
            self.assertTrue(json.loads(out_ls)["ok"])
            self.assertTrue(json.loads(out_lr)["ok"])
            self.assertTrue(json.loads(out_le)["ok"])
            tested.add("learn")

            # 33. email (dry-run, never opens browser/mail client)
            rc_em, out_em, err_em = _run_cli(["email", "user@example.com", "meeting tomorrow", "--subject", "Sync", "--dry-run", "--json"])
            self.assertEqual(rc_em, 0, err_em)
            self.assertEqual(json.loads(out_em)["status"], "dry_run")
            tested.add("email")

            # 34. jobs (dry-run, no browser launch)
            rc_jb, out_jb, err_jb = _run_cli(["jobs", "Python", "developer", "--location", "Pune", "--no-save", "--dry-run", "--json"])
            self.assertEqual(rc_jb, 0, err_jb)
            self.assertEqual(json.loads(out_jb)["status"], "dry_run")
            tested.add("jobs")

            # 35. bar (mocked GUI launcher + --json usage error check)
            with mock.patch("local_agent.quick_bar.run_quick_bar", return_value=0) as m_bar:
                rc_b, _, err_b = _run_cli(["bar", "--dry-run"])
            self.assertEqual(rc_b, 0, err_b)
            m_bar.assert_called_once()
            rc_bj, out_bj, _ = _run_cli(["bar", "--json"])
            self.assertEqual(rc_bj, 2)
            self.assertEqual(json.loads(out_bj)["status"], "usage_error")
            tested.add("bar")

            # 36. resume (temp memory store, zero real home mutation)
            tmp_mem = MemoryStore(path=root / "resume_mem.sqlite")
            with mock.patch.object(cli, "MemoryStore", return_value=tmp_mem):
                rc_rl, out_rl, err_rl = _run_cli(["resume", "list", "--json"])
            self.assertEqual(rc_rl, 0, err_rl)
            self.assertEqual(json.loads(out_rl)["command"], "resume")
            tested.add("resume")

            # 21. logs (temp jsonl + secret scrubbing)
            utt_path.write_text(
                '{"text": "hi Bearer SuperSecretLogToken123", "status": "ok"}\n',
                encoding="utf-8",
            )
            with (
                mock.patch.object(cli, "DEFAULT_UTTERANCE_LOG", utt_path),
                mock.patch.object(cli, "_make_brain", return_value=fake_brain),
            ):
                rc, out, err = _run_cli(["logs", "--source", "utterances", "-n", "5", "--json"])
            self.assertEqual(rc, 0, err)
            self.assertNotIn("SuperSecretLogToken123", out)
            self.assertIn("***", out)
            with mock.patch.object(cli, "DEFAULT_UTTERANCE_LOG", root / "nope.jsonl"):
                rc_miss, _, _ = _run_cli(["logs", "--source", "utterances", "--json"])
            self.assertEqual(rc_miss, 1)
            tested.add("logs")

            # 37. integrations (read-only status, mocked app probe)
            with mock.patch("local_agent.integrations.probe_integrations", return_value=[{"id": "vscode", "name": "VS Code", "installed": True, "mode": "local_app", "auth_required": False, "notes": "ok"}]):
                rc_in, out_in, err_in = _run_cli(["integrations", "status", "--json"])
            self.assertEqual(rc_in, 0, err_in)
            self.assertEqual(json.loads(out_in)["command"], "integrations")
            tested.add("integrations")

            # 38. eval (offline unified suite, mocked for fast smoke)
            fake_eval = {"ok": True, "duration_ms": 1.0, "routing": {"passed": 73, "total": 73, "pct": 100.0}, "visual": {"passed": 10, "total": 10, "success_pct": 100.0, "wrong_click_pct": 0.0, "ambiguity_catch_pct": 100.0}, "safety": {"passed": 6, "total": 6, "ok": True}, "regressions": []}
            with mock.patch("local_agent.eval_suite.run_eval_suite", return_value=fake_eval):
                rc_ev, out_ev, err_ev = _run_cli(["eval", "--json"])
            self.assertEqual(rc_ev, 0, err_ev)
            self.assertEqual(json.loads(out_ev)["command"], "eval")
            tested.add("eval")

            # 39. replay (offline trace replay, mocked for fast smoke)
            fake_rep = {"ok": True, "mode": "offline_replay", "total": 1, "passed": 1, "failed": 0, "side_effects_attempted": 0, "false_vision_count": 0, "contamination_count": 0, "cases": []}
            with mock.patch("local_agent.trace_replay.replay_traces", return_value=fake_rep):
                rc_rp, out_rp, err_rp = _run_cli(["replay", "--json"])
            self.assertEqual(rc_rp, 0, err_rp)
            self.assertEqual(json.loads(out_rp)["command"], "replay")
            tested.add("replay")

            # 40. calendar (isolated temp SQLite)
            with mock.patch.object(cli, "MemoryStore", side_effect=_make_iso_mem):
                rc_ca, out_ca, err_ca = _run_cli(["calendar", "add", "Team standup", "--when", "tomorrow 10am", "--json"])
                rc_ct, out_ct, err_ct = _run_cli(["calendar", "today", "--json"])
                rc_cf, out_cf, err_cf = _run_cli(["calendar", "conflicts", "--json"])
            self.assertEqual(rc_ca, 0, err_ca)
            self.assertEqual(rc_ct, 0, err_ct)
            self.assertEqual(rc_cf, 0, err_cf)
            self.assertEqual(json.loads(out_ca)["command"], "calendar")
            tested.add("calendar")

            # 41. dashboard (mocked server run)
            with mock.patch("local_agent.dashboard.run_dashboard", return_value=0) as m_dash:
                rc_db, _, err_db = _run_cli(["dashboard", "--no-open", "--port", "8799"])
            self.assertEqual(rc_db, 0, err_db)
            m_dash.assert_called_once_with(port=8799, open_browser=False)
            tested.add("dashboard")

            # 42. task (Aero 3.0 mission engine, isolated temp DB)
            from local_agent.task_state import TaskStateStore
            from local_agent.mission_engine import MissionEngine as _ME

            tmp_store = TaskStateStore(root / "missions.sqlite")
            with (
                mock.patch.object(cli, "MemoryStore", side_effect=_make_iso_mem),
                mock.patch("local_agent.mission_engine.MissionEngine", return_value=_ME(store=tmp_store)),
            ):
                rc_tk1, out_tk1, err_tk1 = _run_cli(["task", "check system status", "--replay", "--json"])
                rc_tk2, out_tk2, err_tk2 = _run_cli(["task", "list", "--json"])
                rc_tk3, out_tk3, err_tk3 = _run_cli(["task", "artifacts", "--json"])
            self.assertEqual(rc_tk1, 0, err_tk1)
            self.assertEqual(rc_tk2, 0, err_tk2)
            self.assertEqual(rc_tk3, 0, err_tk3)
            self.assertEqual(json.loads(out_tk1)["command"], "task")
            self.assertEqual(json.loads(out_tk1)["data"]["side_effects_attempted"], 0)
            tested.add("task")

            # 43. apps (cross-app capability registry, mocked CDP probe + isolated MemoryStore)
            with (
                mock.patch("local_agent.memory.MemoryStore", side_effect=_make_iso_mem),
                mock.patch("local_agent.cdp_client.probe_cdp", return_value=[]),
            ):
                rc_ap, out_ap, err_ap = _run_cli(["apps", "status", "--json"])
            self.assertEqual(rc_ap, 0, err_ap)
            self.assertEqual(json.loads(out_ap)["command"], "apps")
            tested.add("apps")

            # jobs track smoke (uses isolated temp SQLite)
            with mock.patch.object(cli, "MemoryStore", side_effect=_make_iso_mem):
                rc_jt, out_jt, err_jt = _run_cli(["jobs", "track", "add", "Data Analyst", "--company", "Acme", "--status", "shortlisted", "--json"])
                rc_js, out_js, err_js = _run_cli(["jobs", "track", "stats", "--json"])
            self.assertEqual(rc_jt, 0, err_jt)
            self.assertEqual(rc_js, 0, err_js)
            self.assertEqual(json.loads(out_js)["data"]["total"], 1)

            # route debug smoke (isolated router MemoryStore)
            with mock.patch.object(cli, "IntentRouter", return_value=iso_router):
                rc_rt, out_rt, err_rt = _run_cli(["route", "debug", "open chrome", "--json"])
            self.assertEqual(rc_rt, 0, err_rt)
            self.assertEqual(json.loads(out_rt)["command"], "route")
            tested.add("route")

            # credentials smoke (metadata-only, mocked vault backend + isolated MemoryStore)
            with (
                mock.patch.object(cli, "MemoryStore", side_effect=_make_iso_mem),
                mock.patch("local_agent.credential_vault.WindowsCredentialVault.available", return_value=(True, "mock ready")),
                mock.patch("local_agent.credential_vault.WindowsCredentialVault.list_targets", return_value=[]),
            ):
                rc_cr1, out_cr1, err_cr1 = _run_cli(["credentials", "status", "--json"])
                rc_cr2, out_cr2, err_cr2 = _run_cli(["credentials", "list", "--json"])
            self.assertEqual(rc_cr1, 0, err_cr1)
            self.assertEqual(rc_cr2, 0, err_cr2)
            self.assertEqual(json.loads(out_cr1)["command"], "credentials")
            self.assertFalse(json.loads(out_cr1)["data"]["auto_fill_enabled"])
            tested.add("credentials")

            # 44. gaps (isolated temp MemoryStore)
            with mock.patch.object(cli, "MemoryStore", side_effect=_make_iso_mem):
                rc_gp1, out_gp1, err_gp1 = _run_cli(["gaps", "list", "--json"])
                rc_gp2, out_gp2, err_gp2 = _run_cli(["gaps", "report", "--days", "7", "--json"])
            self.assertEqual((rc_gp1, rc_gp2), (0, 0), err_gp1 + err_gp2)
            self.assertEqual(json.loads(out_gp1)["command"], "gaps")
            self.assertEqual(json.loads(out_gp2)["data"]["days"], 7)
            tested.add("gaps")

            # 45. undo (isolated temp UndoManager)
            from local_agent.undo_manager import UndoManager as _UM

            iso_undo = _UM(store_dir=root / "restore_points")
            with mock.patch("local_agent.undo_manager.UndoManager", return_value=iso_undo):
                rc_un, out_un, err_un = _run_cli(["undo", "list", "--json"])
            self.assertEqual(rc_un, 0, err_un)
            self.assertEqual(json.loads(out_un)["data"]["count"], 0)
            tested.add("undo")

            # 46. triggers (isolated AERO_HOME standing policy)
            with mock.patch.dict(os.environ, {"AERO_HOME": str(root / "aero_home")}):
                rc_tr1, out_tr1, err_tr1 = _run_cli(["triggers", "status", "--json"])
                rc_tr2, out_tr2, err_tr2 = _run_cli(["triggers", "policy", "--json"])
                rc_tr3, out_tr3, err_tr3 = _run_cli(["triggers", "tray", "--json"])
            self.assertEqual((rc_tr1, rc_tr2, rc_tr3), (0, 0, 0), err_tr1 + err_tr2 + err_tr3)
            self.assertFalse(json.loads(out_tr2)["data"]["enabled"])
            tested.add("triggers")

            # 47. index (isolated AERO_HOME index DB)
            idx_home = root / "idx_home"
            idx_home.mkdir()
            with mock.patch.dict(os.environ, {"AERO_HOME": str(idx_home)}):
                rc_ix1, out_ix1, err_ix1 = _run_cli(["index", "status", "--json"])
                rc_ix2, out_ix2, err_ix2 = _run_cli(["index", "search", "needle", "--json"])
            self.assertEqual((rc_ix1, rc_ix2), (0, 0), err_ix1 + err_ix2)
            self.assertEqual(json.loads(out_ix1)["data"]["indexed_count"], 0)
            self.assertEqual(json.loads(out_ix2)["data"]["count"], 0)
            tested.add("index")

            # 48. missions-ui (mocked server + isolated MemoryStore & UndoManager)
            with (
                mock.patch.object(cli, "MemoryStore", side_effect=_make_iso_mem),
                mock.patch("local_agent.undo_manager.UndoManager", return_value=iso_undo),
                mock.patch("local_agent.mission_dashboard.run_missions_dashboard", return_value=0) as m_mui,
            ):
                rc_mu, _, err_mu = _run_cli(["missions-ui", "--port", "8795", "--no-browser"])
            self.assertEqual(rc_mu, 0, err_mu)
            m_mui.assert_called_once()
            self.assertEqual(m_mui.call_args.kwargs["port"], 8795)
            self.assertFalse(m_mui.call_args.kwargs["open_browser"])
            tested.add("missions-ui")

            # 49. proposals (isolated AERO_HOME proposal store)
            with mock.patch.dict(os.environ, {"AERO_HOME": str(root / "prop_home")}):
                rc_pr, out_pr, err_pr = _run_cli(["proposals", "list", "--json"])
            self.assertEqual(rc_pr, 0, err_pr)
            self.assertEqual(json.loads(out_pr)["data"]["count"], 0)
            tested.add("proposals")

            # 50. vision (local-only read-only status & targets; zero capture/cloud egress)
            with (
                mock.patch("local_agent.live_capture.list_capture_targets", return_value=[]),
                mock.patch("local_agent.desktop_state.read_desktop_state", return_value={"state": "idle", "capture_state": "off", "capture_fps": 0.0, "dropped_frames": 0, "cloud_sharing": False}),
                mock.patch("local_agent.resources.assess_resource_pressure", return_value={"level": "normal"}),
            ):
                rc_v1, out_v1, err_v1 = _run_cli(["vision", "targets", "--json"])
                rc_v2, out_v2, err_v2 = _run_cli(["vision", "status", "--json"])
                rc_v3, out_v3, err_v3 = _run_cli(["vision", "start", "--json"])
            self.assertEqual((rc_v1, rc_v2, rc_v3), (0, 0, 2), err_v1 + err_v2 + err_v3)
            self.assertFalse(json.loads(out_v1)["data"]["cloud_sharing"])
            self.assertFalse(json.loads(out_v2)["data"]["cloud_sharing"])
            self.assertEqual(json.loads(out_v3)["status"], "usage_error")
            tested.add("vision")

            # 51. connect (read-only status & usage error check; never mutates real client configs)
            with mock.patch("local_agent.mcp_connect.status_clients", return_value=[]):
                rc_c1, out_c1, err_c1 = _run_cli(["connect", "status", "--json"])
                rc_c2, out_c2, err_c2 = _run_cli(["connect", "bogus", "--json"])
            self.assertEqual((rc_c1, rc_c2), (0, 2), err_c1 + err_c2)
            self.assertEqual(json.loads(out_c1)["data"]["clients"], [])
            self.assertEqual(json.loads(out_c2)["status"], "usage_error")
            tested.add("connect")

            # 52. record (opt-in semantic demo recorder status; isolated session path)
            with mock.patch("local_agent.workflow_recorder.default_recording_session_path", return_value=root / "rec_sess.json"):
                rc_r1, out_r1, err_r1 = _run_cli(["record", "status", "--json"])
            self.assertEqual(rc_r1, 0, err_r1)
            self.assertEqual(json.loads(out_r1)["status"], "idle")
            tested.add("record")

            # 53. mode (safety & autonomy mode status + safe switch in isolated temp config)
            from local_agent import autonomy_modes as _am

            _tmp_mgr = _am.AutonomyModeManager(config_path=root / "autonomy_mode.json")
            with mock.patch.object(_am, "_DEFAULT_MANAGER", _tmp_mgr):
                rc_m1, out_m1, err_m1 = _run_cli(["mode", "status", "--json"])
                rc_m2, out_m2, err_m2 = _run_cli(["mode", "safe", "--json"])
            self.assertEqual((rc_m1, rc_m2), (0, 0), err_m1 + err_m2)
            self.assertEqual(json.loads(out_m1)["data"]["effective_mode"], "review")
            self.assertEqual(json.loads(out_m2)["data"]["effective_mode"], "safe")
            tested.add("mode")

        self.assertEqual(
            tested,
            set(subs),
            msg=f"Untested CLI subcommands: {sorted(set(subs) - tested)}",
        )


class TestMcpHealthMonitor(_FakeHomeGuardMixin, unittest.TestCase):
    def test_empty_registry(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "mcp.json"
            cache = Path(td) / "mcp_cache.json"
            with mock.patch.object(mcp_client, "test_server") as m_test:
                rep = health_ptt.check_mcp_health(config_path=cfg, cache_path=cache)
            m_test.assert_not_called()
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["total"], 0)
        self.assertEqual(rep["servers"], [])
        formatted = health_ptt.format_mcp_health(rep)
        self.assertIn("No MCP servers configured.", formatted)

    def test_static_health_statuses_no_spawn_and_no_secret_leak(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            valid_dir = root / "allowed"
            valid_dir.mkdir()
            missing_dir = root / "gone"
            fake_exe = root / "fake_server.exe"
            fake_exe.write_bytes(b"")

            secret_env = "TOP_SECRET_ENV_VALUE_987654321"
            secret_tok = "Bearer SuperSecretCmdToken987654321"
            registry = {
                "mcpServers": {
                    "ok-srv": {
                        "command": str(fake_exe),
                        "args": ["--header", secret_tok],
                        "env": {"API_KEY": secret_env},
                        "enabled": True,
                        "allowed_roots": [str(valid_dir)],
                        "confirm_policy": "readonly",
                    },
                    "no-cache-srv": {
                        "command": "mock-rt-present",
                        "args": [],
                        "env": {},
                        "enabled": True,
                        "allowed_roots": [],
                        "confirm_policy": "mutating",
                    },
                    "bad-root-srv": {
                        "command": "mock-rt-present",
                        "args": [],
                        "env": {},
                        "enabled": True,
                        "allowed_roots": [str(missing_dir)],
                        "confirm_policy": "always",
                    },
                    "off-srv": {
                        "command": "does-not-exist-xyz",
                        "args": [],
                        "env": {"SECRET": secret_env},
                        "enabled": False,
                        "allowed_roots": [],
                        "confirm_policy": "mutating",
                    },
                    "missing-rt-srv": {
                        "command": f"missing-bin-{secret_tok}",
                        "args": [],
                        "env": {"TOKEN": secret_env},
                        "enabled": True,
                        "allowed_roots": [],
                        "confirm_policy": "mutating",
                    },
                }
            }
            cache_obj = {
                "ok-srv": [{"name": "search"}, {"name": "fetch"}],
                "bad-root-srv": [{"name": "read"}],
            }
            cfg = root / "mcp.json"
            cache = root / "mcp_cache.json"
            cfg.write_text(json.dumps(registry), encoding="utf-8")
            cache.write_text(json.dumps(cache_obj), encoding="utf-8")

            def _fake_which(name: str) -> str | None:
                return "C:\\bin\\mock-rt-present.exe" if name.startswith("mock-rt-present") else None

            with (
                mock.patch.object(shutil, "which", side_effect=_fake_which),
                mock.patch.object(mcp_client, "test_server") as m_test,
            ):
                rep = health_ptt.check_mcp_health(config_path=cfg, cache_path=cache, live_probe=False)
            m_test.assert_not_called()

        self.assertFalse(rep["ok"])
        self.assertEqual(rep["total"], 5)
        self.assertEqual(rep["healthy"], 1)
        self.assertEqual(rep["degraded"], 2)
        self.assertEqual(rep["disabled"], 1)
        self.assertEqual(rep["errors"], 1)
        self.assertIsInstance(rep["checked_ts"], float)

        by_name = {s["name"]: s for s in rep["servers"]}
        self.assertEqual(by_name["ok-srv"]["status"], "healthy")
        self.assertEqual(by_name["ok-srv"]["cached_tools"], 2)
        self.assertTrue(by_name["ok-srv"]["allowed_roots_ok"])
        self.assertIsNone(by_name["ok-srv"]["live_ok"])
        self.assertEqual(by_name["no-cache-srv"]["status"], "degraded")
        self.assertEqual(by_name["bad-root-srv"]["status"], "degraded")
        self.assertFalse(by_name["bad-root-srv"]["allowed_roots_ok"])
        self.assertEqual(by_name["off-srv"]["status"], "disabled")
        self.assertEqual(by_name["missing-rt-srv"]["status"], "missing_runtime")
        self.assertIsNone(by_name["missing-rt-srv"]["live_ok"])

        rendered_json = json.dumps(rep)
        rendered_txt = health_ptt.format_mcp_health(rep)
        for blob in (rendered_json, rendered_txt):
            self.assertNotIn(secret_env, blob)
            self.assertNotIn("SuperSecretCmdToken987654321", blob)
        self.assertIn("MCP Health: 5 total", rendered_txt)
        self.assertIn("ok-srv", rendered_txt)
        self.assertIn("missing_runtime", rendered_txt)

    def test_live_probe_mocked_and_bounded_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = root / "mcp.json"
            cache = root / "mcp_cache.json"
            cfg.write_text(
                json.dumps(
                    {
                        "mcpServers": {
                            "good": {"command": "mock-rt", "enabled": True},
                            "bad": {"command": "mock-rt", "enabled": True},
                            "boom": {"command": "mock-rt", "enabled": True},
                            "off": {"command": "mock-rt", "enabled": False},
                            "miss": {"command": "no-such-bin", "enabled": True},
                        }
                    }
                ),
                encoding="utf-8",
            )
            cache.write_text("{}", encoding="utf-8")

            def _fake_which(name: str) -> str | None:
                return "C:\\bin\\mock-rt.exe" if name.startswith("mock-rt") else None

            def _fake_test(name: str, *, timeout_s: float, path=None, cache_path=None):
                self.assertEqual(timeout_s, 3.5)
                self.assertEqual(path, cfg)
                self.assertEqual(cache_path, cache)
                if name == "good":
                    return {"ok": True, "tool_count": 3, "tools": [], "error": ""}
                if name == "bad":
                    return {"ok": False, "tool_count": 0, "tools": [], "error": "fail Bearer HideMeLiveSecret123"}
                raise TimeoutError("timed out")

            with (
                mock.patch.object(shutil, "which", side_effect=_fake_which),
                mock.patch.object(mcp_client, "test_server", side_effect=_fake_test) as m_test,
            ):
                rep = health_ptt.check_mcp_health(
                    config_path=cfg,
                    cache_path=cache,
                    live_probe=True,
                    timeout_s=3.5,
                )

        probed = [c.args[0] for c in m_test.call_args_list]
        self.assertEqual(probed, ["bad", "boom", "good"])
        by_name = {s["name"]: s for s in rep["servers"]}
        self.assertEqual(by_name["good"]["status"], "healthy")
        self.assertTrue(by_name["good"]["live_ok"])
        self.assertEqual(by_name["good"]["cached_tools"], 3)
        self.assertEqual(by_name["bad"]["status"], "error")
        self.assertFalse(by_name["bad"]["live_ok"])
        self.assertNotIn("HideMeLiveSecret123", by_name["bad"]["issue"])
        self.assertEqual(by_name["boom"]["status"], "error")
        self.assertIn("timed out", by_name["boom"]["issue"])
        self.assertEqual(by_name["off"]["status"], "disabled")
        self.assertIsNone(by_name["off"]["live_ok"])
        self.assertEqual(by_name["miss"]["status"], "missing_runtime")
        self.assertFalse(by_name["miss"]["live_ok"])


class _FakeWin32User32:
    def __init__(self, *, register_ok: bool = True, immediate_quit: bool = False) -> None:
        self.register_ok = register_ok
        self.immediate_quit = immediate_quit
        self.register_calls: list[tuple] = []
        self.unregister_calls: list[tuple] = []
        self.posted: list[tuple] = []
        self._queue: list[tuple[int, int, int]] = []
        self._cv = threading.Condition()

    def push_message(self, message: int, wparam: int = 0, ret: int = 1) -> None:
        with self._cv:
            self._queue.append((message, wparam, ret))
            self._cv.notify_all()

    def PeekMessageW(self, _msg_ptr, _hwnd, _fmin, _fmax, _remove) -> int:
        return 0

    def RegisterHotKey(self, hwnd, hotkey_id, mods, vk) -> int:
        self.register_calls.append((hwnd, hotkey_id, mods, vk))
        return 1 if self.register_ok else 0

    def UnregisterHotKey(self, hwnd, hotkey_id) -> int:
        self.unregister_calls.append((hwnd, hotkey_id))
        return 1

    def GetMessageW(self, msg_ptr, _hwnd, _fmin, _fmax) -> int:
        if self.immediate_quit:
            return 0
        with self._cv:
            while not self._queue:
                self._cv.wait(timeout=0.5)
            message, wparam, ret = self._queue.pop(0)
        msg_ptr._obj.message = message
        msg_ptr._obj.wParam = wparam
        return ret

    def PostThreadMessageW(self, tid, message, wparam, lparam) -> int:
        self.posted.append((tid, message, wparam, lparam))
        if message == health_ptt.WM_QUIT:
            self.push_message(health_ptt.WM_QUIT, 0, 0)
        return 1


class _FakeWin32Kernel32:
    def __init__(self, *, tid: int = 4242) -> None:
        self.tid = tid

    def GetCurrentThreadId(self) -> int:
        return self.tid


def _fake_windll_factory(user32: _FakeWin32User32, kernel32: _FakeWin32Kernel32):
    calls: list[tuple[str, bool]] = []

    def _loader(name: str, use_last_error: bool = False):
        calls.append((name, use_last_error))
        return user32 if name == "user32" else kernel32

    _loader.calls = calls  # type: ignore[attr-defined]
    return _loader


class TestGlobalPushToTalk(_FakeHomeGuardMixin, unittest.TestCase):
    def test_non_windows_fallback(self) -> None:
        ptt = health_ptt.GlobalPushToTalk(lambda: None)
        with mock.patch.object(os, "name", "posix"):
            ok, msg = ptt.start()
        self.assertFalse(ok)
        self.assertIn("Windows", msg)
        self.assertFalse(ptt.is_running)
        self.assertTrue(ptt.stop())

    def test_hotkey_already_in_use_fails_cleanly(self) -> None:
        user32 = _FakeWin32User32(register_ok=False)
        kernel32 = _FakeWin32Kernel32()
        loader = _fake_windll_factory(user32, kernel32)
        ptt = health_ptt.GlobalPushToTalk(lambda: None)
        with (
            mock.patch.object(os, "name", "nt"),
            mock.patch.object(ctypes, "WinDLL", side_effect=loader, create=True),
            mock.patch.object(ctypes, "get_last_error", return_value=1409, create=True),
        ):
            ok, msg = ptt.start()
        self.assertFalse(ok)
        self.assertIn("1409", msg)
        self.assertIn("already in use", msg)
        self.assertEqual(loader.calls, [("user32", True), ("kernel32", True)])
        self.assertFalse(ptt.is_running)
        self.assertEqual(user32.unregister_calls, [])
        self.assertTrue(ptt.stop())

    def test_lifecycle_trigger_exception_safety_and_clean_stop(self) -> None:
        user32 = _FakeWin32User32(register_ok=True)
        kernel32 = _FakeWin32Kernel32(tid=7777)
        loader = _fake_windll_factory(user32, kernel32)
        events: list[str] = []
        triggered = threading.Event()

        def _on_press() -> None:
            events.append("press")
            triggered.set()
            if len(events) == 1:
                raise RuntimeError("callback boom")

        ptt = health_ptt.GlobalPushToTalk(_on_press)
        with (
            mock.patch.object(os, "name", "nt"),
            mock.patch.object(ctypes, "WinDLL", side_effect=loader, create=True),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            ok, msg = ptt.start()
            self.assertTrue(ok, msg)
            self.assertTrue(ptt.is_running)
            # Idempotent second start
            ok2, _ = ptt.start()
            self.assertTrue(ok2)
            # Verify default Ctrl+Alt+Space + MOD_NOREPEAT + VK_SPACE
            self.assertEqual(
                user32.register_calls,
                [(None, health_ptt.DEFAULT_HOTKEY_ID, health_ptt.MOD_CONTROL | health_ptt.MOD_ALT | health_ptt.MOD_NOREPEAT, health_ptt.VK_SPACE)],
            )
            # First press raises inside callback, pump stays alive
            user32.push_message(health_ptt.WM_HOTKEY, health_ptt.DEFAULT_HOTKEY_ID, 1)
            self.assertTrue(triggered.wait(timeout=1.5))
            triggered.clear()
            # Second press still fires
            user32.push_message(health_ptt.WM_HOTKEY, health_ptt.DEFAULT_HOTKEY_ID, 1)
            self.assertTrue(triggered.wait(timeout=1.5))
            self.assertEqual(len(events), 2)
            # Clean stop via WM_QUIT
            self.assertTrue(ptt.stop(timeout_s=1.5))
            self.assertFalse(ptt.is_running)
            # Idempotent second stop
            self.assertTrue(ptt.stop(timeout_s=0.5))

        self.assertEqual(user32.posted, [(7777, health_ptt.WM_QUIT, 0, 0)])
        self.assertEqual(user32.unregister_calls, [(None, health_ptt.DEFAULT_HOTKEY_ID)])

    def test_immediate_quit_does_not_race_start_result(self) -> None:
        user32 = _FakeWin32User32(register_ok=True, immediate_quit=True)
        kernel32 = _FakeWin32Kernel32(tid=8888)
        loader = _fake_windll_factory(user32, kernel32)
        ptt = health_ptt.GlobalPushToTalk(lambda: None)
        with (
            mock.patch.object(os, "name", "nt"),
            mock.patch.object(ctypes, "WinDLL", side_effect=loader, create=True),
        ):
            ok, msg = ptt.start()
            stopped = ptt.stop(timeout_s=1.0)
        self.assertTrue(ok, msg)
        self.assertTrue(stopped)


class TestStandbyPttWake(_FakeHomeGuardMixin, unittest.TestCase):
    def test_standby_ptt_wake_activates_without_wake_phrase(self) -> None:
        import asyncio
        import math
        import struct
        from aero_core.safety.killswitch import KillSwitch
        from local_agent import runner
        from local_agent.models import ExecutionResult, Intent

        def _tone(dur_s: float, dbfs: float = -20.0, rate: int = 16000) -> bytes:
            n = int(rate * dur_s)
            amp = min(32767.0, (10.0 ** (dbfs / 20.0)) * 32768.0 * math.sqrt(2.0))
            return struct.pack(f"<{n}h", *[int(amp * math.sin(2.0 * math.pi * 440.0 * i / rate)) for i in range(n)])

        def _chunks(pcm: bytes, rate: int = 16000, ms: int = 30) -> list[bytes]:
            step = rate * ms // 1000 * 2
            return [pcm[i : i + step] for i in range(0, len(pcm), step) if pcm[i : i + step]]

        captured: dict[str, object] = {}

        class _FakePtt:
            def __init__(self, on_trigger, **_kwargs) -> None:
                self.label = "Ctrl+Alt+Space"
                self._cb = on_trigger
                self.started = False
                self.stopped = False
                captured["inst"] = self

            def start(self) -> tuple[bool, str]:
                self.started = True
                return True, "ok"

            def stop(self, timeout_s: float = 2.0) -> bool:
                self.stopped = True
                return True

        class _FakeOverlay:
            def __init__(self) -> None:
                self.enabled = False
                self.statuses: list[tuple[str, str]] = []

            def show_status(self, text: str, color: str = "#38bdf8") -> None:
                self.statuses.append((text, color))

            def stop(self) -> None:
                pass

        class _FakeSpeaker:
            enabled = False

            def start(self) -> None:
                pass

            def cancel(self) -> None:
                pass

            def stop(self) -> None:
                pass

        transcribe_calls: list[dict[str, object]] = []

        class _FakeSTT:
            async def transcribe(self, _pcm: bytes, _rate: int, *, local_only: bool = False) -> str:
                transcribe_calls.append({"local_only": local_only})
                return "open notepad"

        async def _fake_mic_gen(device=None, rate: int = 16000, on_fallback=None):
            # Trigger PTT while Standby is asleep, let event loop process ptt_wake, then emit speech + silence.
            await asyncio.sleep(0.02)
            inst = captured["inst"]
            inst._cb()  # type: ignore[attr-defined]
            await asyncio.sleep(0.05)
            for c in _chunks(_tone(0.6), rate=rate):
                yield c, rate
            for c in _chunks(b"\x00\x00" * int(rate * 0.7), rate=rate):
                yield c, rate

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mem = MemoryStore(path=root / "mem.sqlite")
            brain = AeroBrain(env_path=root / ".env", config_path=root / "brain.json", environ={}, mode="ollama")
            router = IntentRouter(brain=brain, memory=mem)
            router.route = lambda _t: [Intent("open_app", target="notepad", raw_text="open notepad")]  # type: ignore[method-assign]
            overlay = _FakeOverlay()
            ex = mock.Mock()
            ex.killswitch = KillSwitch()
            ex.overlay = overlay
            ex.scheduler = None
            ex.run_all.return_value = [ExecutionResult(True, "Opened Notepad", action_taken="open_app")]

            out = io.StringIO()
            with (
                mock.patch.dict(os.environ, {"AERO_PTT": "1", "AERO_FOLLOWUP": "0"}),
                mock.patch("local_agent.health_ptt.GlobalPushToTalk", _FakePtt),
                mock.patch.object(runner, "mic_chunks_for_device", side_effect=_fake_mic_gen),
                mock.patch.object(runner, "warm_ollama_async"),
                mock.patch.object(runner, "get_foreground_title", return_value="PowerShell"),
                mock.patch.object(runner, "_active_input_device_label", return_value="Test Mic"),
                mock.patch.object(runner, "resolve_input_device", return_value=(1, "Test Mic")),
                contextlib.redirect_stdout(out),
            ):
                rc = asyncio.run(
                    runner._run_voice(
                        use_overlay=False,
                        standby=True,
                        audio_source=None,
                        stt=_FakeSTT(),
                        router=router,
                        executor=ex,
                        use_llm=False,
                        use_tts=False,
                        speaker=_FakeSpeaker(),
                        utterance_log=root / "utt.jsonl",
                    )
                )

        inst = captured["inst"]
        self.assertEqual(rc, 0)
        self.assertTrue(inst.started)  # type: ignore[attr-defined]
        self.assertTrue(inst.stopped)  # type: ignore[attr-defined]
        stdout = out.getvalue()
        self.assertIn("Push-to-Talk: Ctrl+Alt+Space", stdout)
        self.assertIn("[PTT] Activated (Ctrl+Alt+Space)", stdout)
        self.assertIn(("Active — Push-to-Talk", "#22c55e"), overlay.statuses)
        self.assertEqual(transcribe_calls, [{"local_only": False}])
        ex.run_all.assert_called_once()


class TestVisionCloudConsent(_FakeHomeGuardMixin, unittest.TestCase):
    def test_vision_consent_status_grant_revoke_lifecycle(self) -> None:
        fake_gem_key = "AIzaSyFAKE_DO_NOT_LEAK_KEY_999"
        fake_oai_key = "sk-FAKE_DO_NOT_LEAK_KEY_888"
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.dict(
                os.environ,
                {
                    "AERO_HOME": td,
                    "GEMINI_API_KEY": fake_gem_key,
                    "OPENAI_API_KEY": fake_oai_key,
                },
            ),
        ):
            # Default deny with no persisted store.
            rc0, out0, err0 = _run_cli(["vision", "consent", "status", "--json"])
            self.assertEqual(rc0, 0, err0)
            p0 = json.loads(out0)
            self.assertTrue(p0["ok"])
            self.assertEqual(p0["command"], "vision")
            self.assertEqual(p0["data"]["default_policy"], "deny")
            self.assertEqual(p0["data"]["providers"], {})

            # Usage errors for missing provider or invalid TTL.
            for bad_argv in (
                ["vision", "consent", "grant", "--json"],
                ["vision", "consent", "grant", "--provider", "gemini_live_ws", "--ttl-hours", "0", "--json"],
                ["vision", "consent", "grant", "--provider", "gemini_live_ws", "--ttl-hours", "-1", "--json"],
                ["vision", "consent", "grant", "--provider", "gemini_live_ws", "--ttl-hours", "nan", "--json"],
                ["vision", "consent", "grant", "--provider", "gemini_live_ws", "--ttl-hours", "inf", "--json"],
                ["vision", "consent", "grant", "--provider", "gemini_live_ws", "--ttl-hours", "1e308", "--json"],
                ["vision", "consent", "revoke", "--json"],
                ["vision", "consent", "bogus", "--json"],
            ):
                rc_bad, _out_bad, _err_bad = _run_cli(bad_argv)
                self.assertEqual(rc_bad, 2, msg=f"Expected exit 2 for {bad_argv}, got {rc_bad}")

            # Grant returns raw token only on explicit grant call; disk stores hash only.
            rc_g, out_g, err_g = _run_cli(
                ["vision", "consent", "grant", "--provider", "gemini_live_ws", "--ttl-hours", "12", "--json"]
            )
            self.assertEqual(rc_g, 0, err_g)
            pg = json.loads(out_g)
            self.assertTrue(pg["ok"])
            tok_gem = str(pg["data"]["token"])
            self.assertTrue(tok_gem.startswith("aero_cc_"))
            self.assertEqual(pg["data"]["provider"], "gemini_live_ws")
            self.assertNotIn(fake_gem_key, out_g + err_g)
            self.assertNotIn(fake_oai_key, out_g + err_g)

            store_raw = (Path(td) / "cloud_consent.json").read_text(encoding="utf-8")
            self.assertNotIn(tok_gem, store_raw)
            self.assertNotIn(fake_gem_key, store_raw)

            # Grant second provider (OpenAI GPT Live 1.2).
            rc_go, out_go, err_go = _run_cli(
                ["vision", "consent", "grant", "--provider", "openai_gpt_live_1_2", "--ttl-hours", "24", "--json"]
            )
            self.assertEqual(rc_go, 0, err_go)
            tok_oai = str(json.loads(out_go)["data"]["token"])
            self.assertTrue(tok_oai.startswith("aero_cc_"))

            # Status (all / single / human) never leaks raw tokens or API keys.
            for st_argv in (
                ["vision", "consent", "status", "--json"],
                ["vision", "consent", "status", "--provider", "gemini_live_ws", "--json"],
                ["vision", "consent", "status", "--provider", "gemini_live_ws"],
                ["vision", "consent", "status"],
            ):
                rc_s, out_s, err_s = _run_cli(st_argv)
                self.assertEqual(rc_s, 0, err_s)
                blob = out_s + err_s
                self.assertNotIn(tok_gem, blob)
                self.assertNotIn(tok_oai, blob)
                self.assertNotIn(fake_gem_key, blob)
                self.assertNotIn(fake_oai_key, blob)

            _, out_sg, _ = _run_cli(["vision", "consent", "status", "--provider", "gemini_live_ws", "--json"])
            sg = json.loads(out_sg)["data"]
            self.assertTrue(sg["granted"])
            self.assertTrue(sg["active"])
            self.assertFalse(sg["expired"])

            # Revoking an unknown provider reports revoked=False.
            rc_ru, out_ru, err_ru = _run_cli(["vision", "consent", "revoke", "--provider", "never_granted_prov", "--json"])
            self.assertEqual(rc_ru, 0, err_ru)
            ru = json.loads(out_ru)["data"]
            self.assertFalse(ru["revoked"])
            self.assertFalse(ru["granted"])

            # Revoke clears active grant and stays granted=False on repeat calls.
            rc_r1, out_r1, err_r1 = _run_cli(["vision", "consent", "revoke", "--provider", "gemini_live_ws", "--json"])
            self.assertEqual(rc_r1, 0, err_r1)
            r1 = json.loads(out_r1)["data"]
            self.assertTrue(r1["revoked"])
            self.assertFalse(r1["granted"])
            self.assertNotIn(tok_gem, out_r1 + err_r1)

            rc_r2, out_r2, err_r2 = _run_cli(["vision", "consent", "revoke", "--provider", "gemini_live_ws", "--json"])
            self.assertEqual(rc_r2, 0, err_r2)
            r2 = json.loads(out_r2)["data"]
            self.assertTrue(r2["ok"])
            self.assertFalse(r2["granted"])

            _, out_sa, _ = _run_cli(["vision", "consent", "status", "--provider", "gemini_live_ws", "--json"])
            self.assertFalse(json.loads(out_sa)["data"]["granted"])

    def test_vision_watch_gemini_live_refuses_unverified_and_accepts_valid_token(self) -> None:
        from local_agent import cloud_consent, live_capture
        import time

        fake_gem_key = "AIzaSyFAKE_WATCH_KEY_777"
        fake_daemon = mock.MagicMock()
        fake_daemon.is_running = False
        fake_daemon.start.return_value = {"ok": True, "capture_state": "running"}
        fake_daemon.stop.return_value = {
            "ok": True,
            "events_seen": 1,
            "rule_hits": 0,
            "dropped_frames": 0,
            "cloud_sharing": True,
        }
        fake_target = live_capture.CaptureTarget(kind="monitor", monitor_index=1)

        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.dict(os.environ, {"AERO_HOME": td, "GEMINI_API_KEY": fake_gem_key}),
        ):
            # Missing token and arbitrary non-empty tokens must refuse with cloud_sharing=False.
            with mock.patch("local_agent.live_watcher.LiveVisionDaemon", return_value=fake_daemon) as m_daemon:
                for argv, expected_status in (
                    (["vision", "watch", "--mode", "gemini_live", "--json"], "explicit_consent_required"),
                    (
                        ["vision", "watch", "--mode", "gemini_live", "--consent-token", "arbitrary-non-empty", "--json"],
                        "invalid_or_expired_consent_token",
                    ),
                    (
                        ["vision", "watch", "--mode", "gemini_live", "--cloud-consent", "arbitrary-non-empty", "--json"],
                        "invalid_or_expired_consent_token",
                    ),
                ):
                    rc, out, err = _run_cli(argv)
                    self.assertEqual(rc, 1, msg=f"Expected refusal for {argv}: out={out!r} err={err!r}")
                    payload = json.loads(out)
                    self.assertFalse(payload["ok"])
                    self.assertEqual(payload["command"], "vision")
                    self.assertEqual(payload["status"], expected_status)
                    self.assertIs(payload["data"]["cloud_sharing"], False)
                    self.assertNotIn("arbitrary-non-empty", out + err)
                    self.assertNotIn(fake_gem_key, out + err)

                # Token issued for a different provider must be refused for gemini_live_ws.
                oai_tok = str(cloud_consent.grant_consent("openai_gpt_live_1_2", ttl_s=60.0)["token"])
                rc_x, out_x, err_x = _run_cli(
                    ["vision", "watch", "--mode", "gemini_live", "--consent-token", oai_tok, "--json"]
                )
                self.assertEqual(rc_x, 1, err_x)
                px = json.loads(out_x)
                self.assertFalse(px["ok"])
                self.assertIs(px["data"]["cloud_sharing"], False)
                self.assertNotIn(oai_tok, out_x + err_x)

                # Expired token must be refused.
                exp_tok = str(cloud_consent.grant_consent("gemini_live_ws", ttl_s=0.05)["token"])
                time.sleep(0.08)
                rc_e, out_e, err_e = _run_cli(
                    ["vision", "watch", "--mode", "gemini_live", "--consent-token", exp_tok, "--json"]
                )
                self.assertEqual(rc_e, 1, err_e)
                pe = json.loads(out_e)
                self.assertFalse(pe["ok"])
                self.assertIs(pe["data"]["cloud_sharing"], False)
                self.assertNotIn(exp_tok, out_e + err_e)

                # Revoked token must be refused.
                rev_tok = str(cloud_consent.grant_consent("gemini_live_ws", ttl_s=60.0)["token"])
                cloud_consent.revoke_consent("gemini_live_ws")
                rc_rv, out_rv, err_rv = _run_cli(
                    ["vision", "watch", "--mode", "gemini_live", "--consent-token", rev_tok, "--json"]
                )
                self.assertEqual(rc_rv, 1, err_rv)
                prv = json.loads(out_rv)
                self.assertFalse(prv["ok"])
                self.assertIs(prv["data"]["cloud_sharing"], False)
                self.assertNotIn(rev_tok, out_rv + err_rv)

                m_daemon.assert_not_called()

            # Valid issued token for gemini_live_ws enables cloud_sharing=True.
            valid_tok = str(cloud_consent.grant_consent("gemini_live_ws", ttl_s=60.0)["token"])
            with (
                mock.patch("local_agent.live_watcher.resolve_capture_target", return_value=(True, fake_target, "")),
                mock.patch("local_agent.live_watcher.LiveVisionDaemon", return_value=fake_daemon),
            ):
                rc_ok, out_ok, err_ok = _run_cli(
                    ["vision", "watch", "--mode", "gemini_live", "--consent-token", valid_tok, "--seconds", "0.5", "--json"]
                )
            self.assertEqual(rc_ok, 0, err_ok)
            self.assertTrue(json.loads(out_ok)["ok"])
            self.assertIs(fake_daemon.start.call_args.kwargs["cloud_sharing"], True)
            self.assertEqual(fake_daemon.start.call_args.kwargs["consent_token"], valid_tok)
            self.assertNotIn(valid_tok, out_ok + err_ok)

            # In local_diff mode, passing a consent token still keeps cloud_sharing=False.
            fake_daemon.start.reset_mock()
            with (
                mock.patch("local_agent.live_watcher.resolve_capture_target", return_value=(True, fake_target, "")),
                mock.patch("local_agent.live_watcher.LiveVisionDaemon", return_value=fake_daemon),
            ):
                rc_ld, _out_ld, err_ld = _run_cli(
                    ["vision", "watch", "--mode", "local_diff", "--consent-token", valid_tok, "--seconds", "0.5", "--json"]
                )
            self.assertEqual(rc_ld, 0, err_ld)
            self.assertIs(fake_daemon.start.call_args.kwargs["cloud_sharing"], False)
            self.assertEqual(fake_daemon.start.call_args.kwargs["consent_token"], "")


if __name__ == "__main__":
    unittest.main()
