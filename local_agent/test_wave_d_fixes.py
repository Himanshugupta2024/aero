"""Regression tests for Wave D: correlation envelope, rotation/pruning, corrections, habit drafts, gaps, and semantic demo recorder."""

from __future__ import annotations

import contextlib
import io
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_agent import capability_gaps, cli, recommendations, runner, workflow_recorder
from local_agent.executor import WindowsExecutor
from local_agent.learning import LearningEngine
from local_agent.memory import MemoryStore
from local_agent.models import ExecutionResult, Intent


class TestWaveDCorrelationAndRotation(unittest.TestCase):
    def test_additive_migration_and_correlation_fields_across_memory_and_executor(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "legacy.sqlite"
            con = sqlite3.connect(str(db))
            con.execute("CREATE TABLE episodes (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, command TEXT NOT NULL, outcome TEXT NOT NULL, app TEXT NOT NULL DEFAULT '')")
            con.execute("CREATE TABLE action_audit (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, source TEXT NOT NULL DEFAULT '', action TEXT NOT NULL, target TEXT NOT NULL DEFAULT '', permission TEXT NOT NULL, ok INTEGER NOT NULL, verifier TEXT NOT NULL DEFAULT '', model_used TEXT NOT NULL DEFAULT '', duration_ms INTEGER NOT NULL DEFAULT 0, detail TEXT NOT NULL DEFAULT '')")
            con.commit()
            con.close()

            mem = MemoryStore(path=db)
            mem.log_episode("open notepad", "ok", app="Notepad", turn_id="t-101", task_id="m-abc")
            with mem._db() as c:
                ep_row = c.execute("SELECT turn_id, task_id FROM episodes ORDER BY id DESC LIMIT 1").fetchone()
            self.assertEqual(tuple(ep_row), ("t-101", "m-abc"))

            ex = WindowsExecutor(memory=mem)
            with mock.patch.object(ex, "_run_one_raw", return_value=ExecutionResult(True, "ok", verified=True, action_taken="answer")):
                ex.run_all([Intent("answer", target="hi", raw_text="hi")], turn_id="t-202", task_id="m-xyz")
            rows = mem.list_audit(limit=5)
            self.assertEqual(len(rows), 1)
            self.assertEqual((rows[0]["turn_id"], rows[0]["task_id"]), ("t-202", "m-xyz"))

    def test_audit_auto_prunes_past_2000_on_interval(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mem = MemoryStore(path=Path(td) / "mem.sqlite")
            with mem._db() as c:
                c.executemany(
                    "INSERT INTO action_audit(ts, source, action, target, permission, ok, verifier, model_used, duration_ms, detail) VALUES(1.0,'t','a','t','readonly',1,'v','',0,'d')",
                    [() for _ in range(2199)],
                )
            row_id = mem.log_audit(source="t", action="a", target="last", max_audit_rows=2000)
            self.assertEqual(row_id, 2200)
            with mem._db() as c:
                cnt = int(c.execute("SELECT COUNT(*) FROM action_audit").fetchone()[0])
            self.assertEqual(cnt, 2000)

    def test_log_utterance_rotates_and_records_task_id(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log_p = Path(td) / "utterances.jsonl"
            log_p.write_text("x" * 5_000_100, encoding="utf-8")
            runner.log_utterance("hello", source="voice", ok=True, status="ok", turn_id="t-9", task_id="m-9", path=log_p)
            self.assertTrue((Path(td) / "utterances.jsonl.1").is_file())
            rec = json.loads(log_p.read_text(encoding="utf-8").splitlines()[-1])
            self.assertEqual((rec["turn_id"], rec["task_id"]), ("t-9", "m-9"))


class TestWaveDCorrectionsHabitsAndGaps(unittest.TestCase):
    def test_negative_correction_detector_and_pending_feedback(self) -> None:
        for yes in ("galat", "galat tha", "wrong", "that was wrong", "redo", "गलत था"):
            self.assertTrue(runner.is_negative_correction(yes), yes)
        for no in ("open chrome", "wrong file delete mat karo", "hello"):
            self.assertFalse(runner.is_negative_correction(no), no)

        with tempfile.TemporaryDirectory() as td:
            mem = MemoryStore(path=Path(td) / "mem.sqlite")
            eng = LearningEngine(mem, utterances_path=Path(td) / "u.jsonl")
            out = eng.record_user_correction("galat tha", last_command="open brave", last_outcome="opened edge", app="Edge", turn_id="t-77")
            self.assertTrue(out["ok"])
            self.assertEqual(out["item"]["rating"], -1)
            self.assertEqual(out["item"]["category"], "accuracy")
            self.assertEqual(out["item"]["status"], "pending")
            self.assertIn("t-77", out["item"]["note"])

    def test_export_pattern_playbook_draft_and_approval_gate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mem = MemoryStore(path=Path(td) / "mem.sqlite")
            eng = LearningEngine(mem, utterances_path=Path(td) / "u.jsonl")
            for _ in range(3):
                mem.log_episode("open notepad", "ok", app="Notepad")
                mem.log_episode("open chrome", "ok", app="Chrome")
            scan = eng.scan_habits(min_count=3)
            self.assertGreaterEqual(scan["created"], 1, scan)
            self.assertTrue(scan["patterns"], scan)
            pid = scan["patterns"][0]["item_id"]

            pb_dir = Path(td) / "playbooks"
            draft_res = eng.export_pattern_playbook_draft(pid, playbooks_dir=pb_dir, approve=False)
            self.assertTrue(draft_res["ok"])
            self.assertFalse(draft_res["saved"])
            self.assertEqual(draft_res["draft"]["approval_status"], "pending_user_review")
            self.assertEqual(list(pb_dir.glob("*.json")) if pb_dir.exists() else [], [])

            saved_res = eng.export_pattern_playbook_draft(pid, playbooks_dir=pb_dir, approve=True)
            self.assertTrue(saved_res["ok"])
            self.assertTrue(saved_res["saved"])
            self.assertTrue(Path(saved_res["path"]).is_file())

    def test_recommendations_surface_recurring_capability_gaps(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mem = MemoryStore(path=Path(td) / "mem.sqlite")
            capability_gaps.record_capability_gap(mem, "split pdf pages", source="mission")
            capability_gaps.record_capability_gap(mem, "split pdf into halves", source="mission")
            recs = recommendations.generate_recommendations(memory=mem, utterances_path=Path(td) / "u.jsonl", limit=5)
            gap_cards = [r for r in recs if r["kind"] == "capability_gap"]
            self.assertEqual(len(gap_cards), 1)
            self.assertIn("office.pdf_split", gap_cards[0]["title"])
            self.assertTrue(gap_cards[0]["approval_required"])


class TestWaveDSemanticDemoRecorderAndCli(unittest.TestCase):
    def test_semantic_uia_recorder_blocks_password_and_omits_pixel_coords(self) -> None:
        rec = workflow_recorder.WorkflowRecorder()
        rec.start()
        self.assertEqual(rec.record_semantic_uia_element(role="Edit", name="Email", is_password=True), (False, "blocked_password_field"))
        self.assertEqual(rec.record_semantic_uia_element(role="Edit", name="Enter OTP", is_password=False), (False, "blocked_password_field"))
        self.assertEqual(rec.record_semantic_uia_element(role="Button", name="Copy", window_title="Bitwarden Vault"), (False, "blocked_sensitive_window"))
        ok, msg = rec.record_semantic_uia_element(role="Button", name="Export CSV", automation_id="btn_export", window_title="Reports")
        self.assertTrue(ok, msg)
        rec.stop()
        draft = rec.build_draft_playbook("Export Flow")
        raw = json.dumps(draft)
        self.assertNotIn('"x"', raw)
        self.assertNotIn('"y"', raw)
        self.assertEqual(draft["steps"][0]["params"]["automation_id"], "btn_export")
        self.assertEqual(draft["blocked_sensitive_events"], 3)

    def test_cli_record_lifecycle_refuses_save_without_approve(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pb_dir = Path(td) / "playbooks"
            sess_p = Path(td) / "recording_session.json"
            with (
                mock.patch("local_agent.workflow_recorder.default_recording_session_path", return_value=sess_p),
                mock.patch("local_agent.workflow_recorder.DEFAULT_PLAYBOOKS_DIR", pb_dir),
            ):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    self.assertEqual(cli.main(["--json", "record", "start"]), 0)
                rec = workflow_recorder.load_recording_session(sess_p)
                rec.record_action("open_app", {"app": "Notepad"})
                workflow_recorder.save_recording_session(rec, sess_p)
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(cli.main(["--json", "record", "stop"]), 0)
                buf_rev = io.StringIO()
                with contextlib.redirect_stdout(buf_rev):
                    self.assertEqual(cli.main(["--json", "record", "review", "note_flow"]), 0)
                self.assertEqual(json.loads(buf_rev.getvalue())["status"], "pending_user_review")
                # Without --approve, CLI must refuse to save.
                buf_no = io.StringIO()
                with contextlib.redirect_stdout(buf_no):
                    rc_no = cli.main(["--json", "record", "save", "note_flow"])
                self.assertEqual(rc_no, 2)
                self.assertFalse(json.loads(buf_no.getvalue())["ok"])
                self.assertEqual(list(pb_dir.glob("*.json")) if pb_dir.exists() else [], [])
                # With --approve, saves cleanly and clears session.
                buf_yes = io.StringIO()
                with contextlib.redirect_stdout(buf_yes):
                    rc_yes = cli.main(["--json", "record", "save", "note_flow", "--approve"])
                self.assertEqual(rc_yes, 0)
                self.assertTrue((pb_dir / "note_flow.json").is_file())
                self.assertFalse(sess_p.exists())


if __name__ == "__main__":
    unittest.main()
