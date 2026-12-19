"""Isolated offline unit tests for Aero Phase 3: Habit Learning System."""

from __future__ import annotations

import io
import json
import sqlite3
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from aero_core.safety.killswitch import KillSwitch

from local_agent import cli
from local_agent.app_index import AppIndex
from local_agent.brain import AeroBrain
from local_agent.executor import WindowsExecutor
from local_agent.learning import LearningEngine
from local_agent.memory import MemoryStore
from local_agent.models import ExecutionResult
from local_agent.router import IntentRouter


class TestHabitLearningPhase3(unittest.TestCase):
    def _make_env(self, td: str):
        p = Path(td)
        mem = MemoryStore(path=p / "memory.sqlite")
        eng = LearningEngine(mem, utterances_path=p / "utterances.jsonl")
        brain = AeroBrain(env_path=p / ".env", config_path=p / "brain.json", environ={}, mode="ollama")
        router = IntentRouter(AppIndex(), brain=brain, memory=mem)
        return p, mem, eng, brain, router

    def test_legacy_learning_patterns_migration_preserves_rows(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "legacy.sqlite"
            conn = sqlite3.connect(str(db))
            conn.execute(
                "CREATE TABLE learning_patterns ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "pattern_key TEXT NOT NULL UNIQUE, "
                "sequence_json TEXT NOT NULL, "
                "count INTEGER NOT NULL DEFAULT 0, "
                "suggested_macro TEXT NOT NULL DEFAULT '', "
                "macro_key TEXT NOT NULL DEFAULT '', "
                "status TEXT NOT NULL DEFAULT 'pending', "
                "created_at REAL NOT NULL, "
                "decided_at REAL, "
                "rolled_back_at REAL)"
            )
            conn.execute(
                "INSERT INTO learning_patterns(pattern_key, sequence_json, count, suggested_macro, macro_key, status, created_at) "
                "VALUES('pk1', '[\"open chrome\", \"open notepad\"]', 4, 'habit_pk1', 'habit_pk1', 'approved', 500.0)"
            )
            conn.commit()
            conn.close()

            mem = MemoryStore(path=db)
            eng = LearningEngine(mem)
            rows = eng.list_patterns()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["suggested_macro"], "habit_pk1")
            self.assertEqual(rows[0]["last_seen_at"], 500.0)
            self.assertEqual(rows[0]["exec_count"], 0)
            self.assertFalse(rows[0]["outdated"])

    def test_detection_canonicalization_subsumption_and_dedupe(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _p, mem, eng, _brain, _router = self._make_env(td)
            # 2 repeats -> NOT detected
            variants = [
                ("please open google chrome", "open vscode", "set brightness 60%"),
                ("open chrome", "open vs code", "set brightness 60%"),
            ]
            for a, b, c in variants:
                mem.log_episode(a, "ok")
                mem.log_episode(b, "ok")
                mem.log_episode(c, "ok")
            self.assertEqual(eng.scan_habits(min_count=3)["created"], 0)

            # 3rd repeat -> ONE clean 3-step coding workflow (subsumes 2-step sub-sequences!)
            mem.log_episode("aero open chrome", "ok")
            mem.log_episode("open visual studio code", "ok")
            mem.log_episode("set brightness 60%", "ok")
            s3 = eng.scan_habits(min_count=3)
            self.assertEqual(s3["created"], 1)
            pat = s3["patterns"][0]
            self.assertEqual(len(pat["sequence"]), 3)
            self.assertEqual(pat["workflow_group"], "coding")
            self.assertIn("coding workflow", pat["description"])
            self.assertFalse(pat["suggested_macro"].startswith("habit_"))

            # Rescan -> zero duplicates!
            again = eng.scan_habits(min_count=3)
            self.assertEqual(again["created"], 0)
            self.assertEqual(again["updated"], 0)

            # 4th repeat -> updates existing row count instead of inserting new row
            mem.log_episode("open chrome", "ok")
            mem.log_episode("open vscode", "ok")
            mem.log_episode("set brightness 60%", "ok")
            s4 = eng.scan_habits(min_count=3)
            self.assertEqual(s4["created"], 0)
            self.assertEqual(s4["updated"], 1)
            self.assertEqual(eng.list_patterns()[0]["count"], 4)

    def test_privacy_and_destructive_actions_excluded_from_habits(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _p, mem, eng, _brain, _router = self._make_env(td)
            for _ in range(3):
                mem.log_episode("message rahul secret hi", "Draft opened")
                mem.log_episode("whatsapp mom hello", "Draft opened")
                mem.log_episode("email boss report", "Opened")
                mem.log_episode("file_ops:trash old.txt", "Moved to bin")
                mem.log_episode("powershell -Command Get-Process", "ok")
                mem.log_episode("shutdown", "ok")
                mem.log_episode("open chrome password=abc", "ok")
                mem.log_episode("open notepad", "Opened")
                mem.log_episode("open calculator", "Opened")
            res = eng.scan_habits(min_count=3)
            self.assertEqual(res["created"], 1)
            seq_txt = " ".join(" ".join(p["sequence"]) for p in res["patterns"]).lower()
            for bad in ("rahul", "whatsapp", "email", "trash", "powershell", "shutdown", "password"):
                self.assertNotIn(bad, seq_txt)

            # Edit also refuses destructive or private steps.
            pid = res["patterns"][0]["item_id"]
            self.assertFalse(eng.edit_habit(pid, steps=["open notepad", "send message rahul hi"])["ok"])
            self.assertFalse(eng.edit_habit(pid, steps=["powershell -Command ls"])["ok"])
            self.assertFalse(eng.edit_habit(pid, name="shutdown")["ok"])

    def test_edit_approve_reject_delete_and_audit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _p, mem, eng, _brain, _router = self._make_env(td)
            for _ in range(3):
                mem.log_episode("open notepad", "Opened")
                mem.log_episode("open calculator", "Opened")
            pid = eng.scan_habits(min_count=3)["patterns"][0]["item_id"]

            ed = eng.edit_habit(pid, name="desk setup", description="Open writing and math apps", steps=["open notepad", "open calculator"])
            self.assertTrue(ed["ok"])
            self.assertEqual(ed["item"]["suggested_macro"], "desk_setup")
            self.assertEqual(ed["item"]["description"], "Open writing and math apps")
            # Editing keeps status pending; macro does NOT exist yet.
            self.assertIsNone(mem.resolve_macro("desk_setup"))

            ap = eng.approve_item(pid)
            self.assertTrue(ap["ok"])
            self.assertIsNotNone(mem.resolve_macro("desk_setup"))

            # Reject works and logs event.
            self.assertTrue(eng.reject_item(pid)["ok"])

            # Delete removes row AND its owned unmodified macro while preserving audit history.
            dl = eng.delete_habit(pid)
            self.assertTrue(dl["ok"] and dl["deleted"])
            self.assertEqual(dl["removed_macro"], "desk_setup")
            self.assertEqual(eng.list_patterns(), [])
            self.assertIsNone(mem.resolve_macro("desk_setup"))
            acts = {a["action"] for a in mem.list_audit(limit=30)}
            for expected in ("learn:edited", "learn:approved", "learn:rejected", "learn:deleted"):
                self.assertIn(expected, acts)

    def test_execution_tracking_outdated_failure_and_workflow_drift(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _p, mem, eng, brain, router = self._make_env(td)
            for _ in range(3):
                mem.log_episode("open chrome", "Opened")
                mem.log_episode("open vscode", "Opened")
            pid = eng.scan_habits(min_count=3)["patterns"][0]["item_id"]
            eng.edit_habit(pid, name="dev_pack")
            eng.approve_item(pid)

            # Router tags expanded intents with macro_key!
            expanded = router.route("dev_pack")
            self.assertTrue(expanded and all(it.args.get("macro_key") == "dev_pack" for it in expanded))

            ex = WindowsExecutor(overlay=None, killswitch=KillSwitch(), brain=brain, memory=mem)
            with mock.patch.object(ex, "_run_one_raw", return_value=ExecutionResult(True, "Opened", verified=True, action_taken="open_app")):
                ex.run_all(expanded)
            st1 = eng.habit_stats()
            self.assertEqual(st1["habits"][0]["exec_count"], 1)
            self.assertEqual(st1["habits"][0]["success_count"], 1)

            # 2 failed runs flag repeated_failures!
            with mock.patch.object(ex, "_run_one_raw", return_value=ExecutionResult(False, "App missing", verified=True, action_taken="open_app")):
                ex.run_all(expanded)
                ex.run_all(expanded)
            det = eng.get_habit_detail(pid)
            self.assertEqual(det["item"]["exec_count"], 3)
            self.assertEqual(det["item"]["failure_count"], 2)
            self.assertEqual(det["item"]["outdated_reason"], "repeated_failures")

            # Playbook runs also aggregated in habit_stats.
            mem.log_playbook_run("coding_mode", True, "ok", [])
            self.assertEqual(eng.habit_stats()["playbooks"][0]["playbook"], "coding_mode")

            # Workflow drift: user starts doing chrome -> vscode -> set brightness 50% (3x)
            # Clear history by creating fresh episode stream on a new DB or appending 3x new workflow:
            fresh_mem = MemoryStore(path=_p / "drift.sqlite")
            fresh_eng = LearningEngine(fresh_mem)
            for _ in range(3):
                fresh_mem.log_episode("open chrome", "ok")
                fresh_mem.log_episode("open vscode", "ok")
            p_old = fresh_eng.scan_habits(min_count=3)["patterns"][0]["item_id"]
            fresh_eng.edit_habit(p_old, name="code_start")
            fresh_eng.approve_item(p_old)
            old_val = fresh_mem.resolve_macro("code_start")[1]
            # Append drifted 3-step workflow with brightness 50%
            for _ in range(3):
                fresh_mem.log_episode("open chrome", "ok")
                fresh_mem.log_episode("open vscode", "ok")
                fresh_mem.log_episode("set brightness 50%", "ok")
            drift_scan = fresh_eng.scan_habits(min_count=3)
            self.assertGreaterEqual(drift_scan["outdated_flagged"], 1)
            # Existing macro stays UNCHANGED until user explicitly approves!
            self.assertEqual(fresh_mem.resolve_macro("code_start")[1], old_val)
            d_item = fresh_eng.get_habit_detail(p_old)["item"]
            self.assertEqual(d_item["outdated_reason"], "workflow_changed")
            self.assertEqual(len(d_item["suggested_update"]), 3)
            # Approving the outdated habit applies the proposed update cleanly!
            ap_upd = fresh_eng.approve_item(p_old)
            self.assertTrue(ap_upd["ok"])
            self.assertIn("brightness 50%", fresh_mem.resolve_macro("code_start")[1])
            self.assertFalse(fresh_eng.get_habit_detail(p_old)["item"]["outdated"])

    def test_cli_learn_habits_subcommands(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p, mem, eng, _brain, _router = self._make_env(td)
            for _ in range(3):
                mem.log_episode("open notepad", "ok")
                mem.log_episode("open calculator", "ok")
            mem.log_playbook_run("focus_mode", True, "done", [])

            with (
                mock.patch("local_agent.cli.MemoryStore", return_value=mem),
                mock.patch("local_agent.learning.DEFAULT_HOME_DIR", p),
            ):
                for argv in (
                    ["learn", "habits", "--scan", "--json"],
                    ["learn", "habits", "--json"],
                    ["learn", "habits", "review", "--json"],
                    ["learn", "habits", "show", "PT-1", "--json"],
                    ["learn", "habits", "edit", "PT-1", "--name", "notes_calc", "--desc", "Notes and calc", "--json"],
                    ["learn", "habits", "approve", "PT-1", "--json"],
                    ["learn", "habits", "stats", "--json"],
                    ["learn", "habits", "reject", "PT-1", "--json"],
                    ["learn", "habits", "delete", "PT-1", "--json"],
                ):
                    buf = io.StringIO()
                    with redirect_stdout(buf):
                        rc = cli.main(argv)
                    self.assertEqual(rc, 0, f"{argv} -> {buf.getvalue()}")
                    payload = json.loads(buf.getvalue())
                    self.assertTrue(payload["ok"], f"{argv} -> {payload}")

                # Non-PT ID rejected cleanly with exit code 2.
                buf_bad = io.StringIO()
                with redirect_stdout(buf_bad):
                    rc_bad = cli.main(["learn", "habits", "approve", "FL-1", "--json"])
                self.assertEqual(rc_bad, 2)


if __name__ == "__main__":
    unittest.main()
