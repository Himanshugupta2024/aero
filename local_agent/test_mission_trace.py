"""Tests for Phase 1 & Phase 2: Mission Trace, filtered run logs, memory stats/history, JSONL rotation & replay export."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from local_agent import cli, mission_trace
from local_agent.memory import MemoryStore
from local_agent.task_state import TaskStateStore


class TestMissionTraceAndMemoryPolish(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.store = TaskStateStore(path=self.root / "missions.sqlite")
        self.mem = MemoryStore(path=self.root / "memory.sqlite")
        self.tele = self.root / "runs" / "mission_telemetry.jsonl"
        self.tele.parent.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _seed_mission_and_telemetry(self) -> str:
        tid = "m-trace01"
        self.store.create_mission("Organize notes and verify backup", task_id=tid, mode="agentic")
        self.store.save_steps(
            tid,
            [
                {
                    "step_id": "s1",
                    "seq": 1,
                    "title": "List notes",
                    "skill": "files.list",
                    "permission_tier": "readonly",
                    "idempotency_key": "idem-s1",
                    "status": "completed",
                    "attempts": 1,
                    "verification": {"ok": True, "reason": "found 3 files"},
                },
                {
                    "step_id": "s2",
                    "seq": 2,
                    "title": "Archive notes",
                    "skill": "files.zip",
                    "permission_tier": "mutating",
                    "idempotency_key": "idem-s2",
                    "status": "failed",
                    "attempts": 1,
                    "error": "disk full " + ("sk-" + "DummyTestSecret1234567890"),
                    "verification": {"ok": False, "reason": "archive missing"},
                },
            ],
        )
        self.store.record_approval(tid, "s2", "approved", actor="user")
        self.store.append_checkpoint(tid, "listed ok", step_id="s1")
        events = [
            {
                "event": "timing",
                "task_id": tid,
                "step_id": "plan",
                "role": "brain",
                "command": "plan_dag",
                "provider": "groq",
                "model": "qwen/qwen3.8-27b",
                "error_cat": "",
                "clocks": {"request_t": 1.0, "feedback_t": 1.25},
                "extra": {},
            },
            {
                "event": "timing",
                "task_id": tid,
                "step_id": "s1",
                "role": "decide",
                "command": "decide_risk:files.list",
                "provider": "local",
                "model": "decide.local",
                "error_cat": "",
                "clocks": {"request_t": 2.0, "feedback_t": 2.001},
                "extra": {"risky": False, "level": "low", "reason_code": "heuristic_clear", "tier": "local"},
            },
            {
                "event": "timing",
                "task_id": tid,
                "step_id": "s2",
                "role": "brain",
                "command": "llm_http",
                "provider": "groq",
                "model": "qwen/qwen3.8-27b",
                "error_cat": "rate_limited",
                "clocks": {"request_t": 3.0, "feedback_t": 3.4},
                "extra": {"status_code": 429, "token": "gsk_" + "FakeSecretValue123456789"},
            },
            {
                "event": "timing",
                "task_id": "m-other99",
                "step_id": "s1",
                "role": "motor",
                "command": "other_mission",
                "provider": "local",
                "model": "router",
                "error_cat": "",
                "clocks": {"request_t": 4.0, "feedback_t": 4.05},
                "extra": {},
            },
        ]
        raw = "\n".join(json.dumps(e) for e in events) + "\n{corrupt-json-line\n"
        self.tele.write_text(raw, encoding="utf-8")
        return tid

    def test_build_and_format_mission_trace_joins_scrubs_and_filters(self) -> None:
        tid = self._seed_mission_and_telemetry()
        tr = mission_trace.build_mission_trace(
            tid,
            store=self.store,
            telemetry_path=self.tele,
            secrets=("gsk_" + "FakeSecretValue123456789", "sk-" + "DummyTestSecret1234567890"),
        )
        self.assertIsNotNone(tr)
        assert tr is not None
        self.assertFalse(tr["telemetry_missing"])
        self.assertEqual(tr["skipped_lines"], 1)
        self.assertEqual(len(tr["planner_events"]), 1)
        self.assertEqual(tr["summary_metrics"]["total_events"], 3)
        self.assertEqual(tr["summary_metrics"]["error_events"], 1)
        txt = mission_trace.format_mission_trace(tr)
        self.assertIn("m-trace01", txt)
        self.assertIn("decide.local", txt) if "decide.local" in txt else self.assertIn("heuristic_clear", txt)
        self.assertIn("rate_limited", txt)
        self.assertNotIn("gsk_" + "FakeSecretValue123456789", json.dumps(tr))
        self.assertNotIn("sk-" + "DummyTestSecret1234567890", json.dumps(tr))

        err_only = mission_trace.build_mission_trace(tid, store=self.store, telemetry_path=self.tele, errors_only=True)
        assert err_only is not None
        self.assertEqual([s["step_id"] for s in err_only["steps"]], ["s2"])

        missing_tr = mission_trace.build_mission_trace(tid, store=self.store, telemetry_path=self.root / "nope.jsonl")
        assert missing_tr is not None
        self.assertTrue(missing_tr["telemetry_missing"])
        self.assertEqual(len(missing_tr["steps"]), 2)

    def test_filter_run_log_and_rotation_and_replay_export(self) -> None:
        tid = self._seed_mission_and_telemetry()
        f1 = mission_trace.filter_run_log(self.tele, mission_id=tid, errors_only=True, secrets=("gsk_" + "FakeSecretValue123456789",))
        self.assertTrue(f1["ok"])
        self.assertEqual(f1["matched"], 1)
        self.assertEqual(f1["skipped_lines"], 1)
        self.assertNotIn("gsk_" + "FakeSecretValue123456789", f1["lines"][0])

        # Rotation keeps bounded <= 2 backups
        big = self.root / "big.jsonl"
        for i in range(4):
            big.write_text("x" * 2048, encoding="utf-8")
            rot = mission_trace.rotate_jsonl_if_needed(big, max_bytes=1024, keep_backups=2)
            self.assertTrue(rot["rotated"], f"iter={i} {rot}")
        self.assertTrue((self.root / "big.jsonl.1").is_file())
        self.assertTrue((self.root / "big.jsonl.2").is_file())
        self.assertFalse((self.root / "big.jsonl.3").exists())

        # Replay export scrubs secrets (allow temp dir in test while keeping real guard on ~/.ssh).
        out_fx = self.root / "fixture.json"
        real_prot = mission_trace.is_protected_path
        with mock.patch(
            "local_agent.mission_trace.is_protected_path",
            side_effect=lambda p: (False, "") if Path(p).resolve() == out_fx.resolve() else real_prot(p),
        ):
            ex_ok = mission_trace.export_mission_replay_fixture(
                tid,
                out_fx,
                store=self.store,
                telemetry_path=self.tele,
                secrets=("sk-" + "DummyTestSecret1234567890", "gsk_" + "FakeSecretValue123456789"),
            )
            bad = mission_trace.export_mission_replay_fixture(tid, Path.home() / ".ssh" / "bad.json", store=self.store)
        self.assertTrue(ex_ok["ok"], ex_ok)
        raw_fx = out_fx.read_text(encoding="utf-8")
        self.assertNotIn("sk-" + "DummyTestSecret1234567890", raw_fx)
        self.assertFalse(json.loads(raw_fx)["side_effects_allowed"])
        self.assertFalse(bad["ok"])

    def test_memory_stats_and_recent_episodes_filters_and_cli_json(self) -> None:
        self.mem.remember_fact("editor", "VS Code")
        self.mem.log_episode("open chrome", "Opened Chrome", app="chrome")
        self.mem.log_episode("open notepad", "Opened Notepad", app="notepad")
        # Backdate one episode to 10 days ago
        with self.mem._db() as conn:
            conn.execute("UPDATE episodes SET ts = ? WHERE app = 'chrome'", (time.time() - 10 * 86400.0,))

        # Default tuple shape remains backward-compatible (3-tuple)
        all_eps = self.mem.recent_episodes(limit=10)
        self.assertEqual(len(all_eps), 2)
        self.assertEqual(len(all_eps[0]), 3)

        only_np = self.mem.recent_episodes(limit=10, app="notepad")
        self.assertEqual(len(only_np), 1)
        self.assertEqual(only_np[0][2], "notepad")

        last_7d = self.mem.recent_episodes(limit=10, days=7, include_ts=True)
        self.assertEqual(len(last_7d), 1)
        self.assertEqual(last_7d[0][3], "notepad")

        st = self.mem.memory_stats()
        self.assertEqual(st["counts"]["facts"], 1)
        self.assertEqual(st["counts"]["episodes"], 2)
        self.assertGreater(st["db_size_bytes"], 0)

        # CLI `aero memory stats --json` & `aero memory history --app notepad --days 7 --json`
        with mock.patch("local_agent.cli.MemoryStore", return_value=self.mem):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc1 = cli.main(["--json", "memory", "stats"])
            self.assertEqual(rc1, 0)
            p1 = json.loads(buf.getvalue())
            self.assertTrue(p1["ok"])
            self.assertEqual(p1["data"]["counts"]["episodes"], 2)

            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc2 = cli.main(["--json", "memory", "history", "--app", "notepad", "--days", "7"])
            self.assertEqual(rc2, 0)
            p2 = json.loads(buf2.getvalue())
            self.assertTrue(p2["ok"])
            self.assertEqual(len(p2["data"]), 1)
            self.assertEqual(p2["data"][0]["app"], "notepad")


if __name__ == "__main__":
    unittest.main()
