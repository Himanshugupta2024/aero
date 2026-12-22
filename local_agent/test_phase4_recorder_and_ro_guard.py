"""Offline unit tests for mission_engine read-only goal guard & workflow_recorder.py."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from local_agent.mission_engine import _check_goal_mutation_guard
from local_agent.workflow_recorder import WorkflowRecorder, approve_and_save_playbook


class TestReadOnlyGoalGuard(unittest.TestCase):
    def test_blocks_mutations_on_readonly_and_nodelete_queries(self) -> None:
        # F14 case: read-only newest-file query must never sort/move/trash/write.
        for sk in ("files.apply_sort", "files.move", "files.trash", "files.write", "files.rename"):
            self.assertIsNotNone(_check_goal_mutation_guard("Which file in Downloads was modified most recently?", sk), sk)
        # F06 case: explicit no-delete forbids trash/delete.
        self.assertIsNotNone(_check_goal_mutation_guard("Find duplicate files in Downloads and report them, do not delete anything", "files.trash"))
        # F10 case: explicit "save it as counts.csv" IS allowed.
        self.assertIsNone(_check_goal_mutation_guard("Count files by extension in Downloads and save it as counts.csv", "files.write"))
        # Explicit sort/move goals remain allowed.
        self.assertIsNone(_check_goal_mutation_guard("Sort Downloads into subfolders by file type", "files.apply_sort"))
        # Read-only skills are never blocked.
        self.assertIsNone(_check_goal_mutation_guard("Which file in Downloads was modified most recently?", "files.list"))

        # Expanded read-only verbs: show, tell, count (without save/write/create/export).
        for g in (
            "Show me the newest file in Downloads",
            "Tell me which file in Downloads is largest",
            "Count files by extension in Downloads",
            "Please count PDFs in Downloads",
        ):
            for sk in ("files.apply_sort", "files.move", "files.rename", "files.write", "files.trash"):
                self.assertIsNotNone(_check_goal_mutation_guard(g, sk), f"{g!r} -> {sk}")

        # Count with explicit save/write/create/export target IS allowed for files.write.
        for g in (
            "Count files by extension in Downloads and write counts.csv",
            "Count files by extension in Downloads and create counts.csv",
            "Count files by extension in Downloads and export counts.csv",
        ):
            self.assertIsNone(_check_goal_mutation_guard(g, "files.write"), g)

        # Negation phrases block mutations even when phrased with otherwise active verbs.
        self.assertIsNotNone(_check_goal_mutation_guard("Check Downloads without moving anything", "files.apply_sort"))
        self.assertIsNotNone(_check_goal_mutation_guard("Check Downloads without moving anything", "files.move"))
        self.assertIsNotNone(_check_goal_mutation_guard("Check Downloads without renaming files", "files.rename"))
        self.assertIsNotNone(_check_goal_mutation_guard("Check Downloads without modifying files", "files.apply_sort"))
        self.assertIsNotNone(_check_goal_mutation_guard("Inspect Downloads, don't modify anything", "files.write"))
        self.assertIsNotNone(_check_goal_mutation_guard("Inspect Downloads, do not modify anything", "files.trash"))
        self.assertIsNotNone(_check_goal_mutation_guard("Which file is newest? Do not move, or rename anything", "files.apply_sort"))
        self.assertIsNotNone(_check_goal_mutation_guard("Which file is newest? Do not move, or rename anything", "files.rename"))
        self.assertIsNotNone(_check_goal_mutation_guard("Count files in Downloads without saving", "files.write"))
        # Negating rename only should still permit explicit move.
        self.assertIsNotNone(_check_goal_mutation_guard("Move report.pdf to Archive without renaming it", "files.rename"))
        self.assertIsNone(_check_goal_mutation_guard("Move report.pdf to Archive without renaming it", "files.move"))


class TestWorkflowRecorder(unittest.TestCase):
    def test_privacy_blocks_approval_gate_and_save(self) -> None:
        rec = WorkflowRecorder()
        self.assertEqual(rec.record_action("open_app", {"app": "Chrome"}), (False, "not_recording"))
        rec.start()

        # Sensitive window (by title or process exe), password field, and secret text blocked.
        self.assertEqual(rec.record_action("click_target", {"target": "Login"}, window_title="HDFC NetBanking"), (False, "blocked_sensitive_window"))
        self.assertEqual(rec.record_action("click_target", {"target": "Copy"}, window_title="Vault", process_exe=r"C:\Apps\KeePass.exe"), (False, "blocked_sensitive_window"))
        self.assertEqual(rec.record_action("fill_field", {"field": "Password", "text": "hunter2"}), (False, "blocked_password_field"))
        self.assertEqual(rec.record_action("type_text", {"text": "gsk_" + "1234567890abcdefghijklmn"}), (False, "blocked_secret_text"))
        self.assertEqual(rec.blocked_events, 4)

        # Safe actions recorded; irreversible click flags requires_confirm=True.
        self.assertTrue(rec.record_action("open_app", {"app": "Notepad"})[0])
        self.assertTrue(rec.record_action("click_target", {"target": "Submit Order"})[0])
        rec.stop()

        draft = rec.build_draft_playbook("Morning Flow", description="Daily check", triggers=["morning flow"])
        self.assertEqual(draft["name"], "morning_flow")
        self.assertEqual(draft["approval_status"], "pending_user_review")
        self.assertTrue(draft["requires_confirm"])
        self.assertEqual(len(draft["steps"]), 2)
        self.assertEqual(draft["blocked_sensitive_events"], 4)

        with tempfile.TemporaryDirectory() as td:
            pb_dir = Path(td)
            # Refuses save without explicit approval.
            ok_no, _msg, path_no = approve_and_save_playbook(draft, approved_by_user=False, playbooks_dir=pb_dir)
            self.assertFalse(ok_no)
            self.assertIsNone(path_no)
            self.assertEqual(list(pb_dir.glob("*.json")), [])

            # Saves cleanly when user approves.
            ok_yes, _msg2, path_yes = approve_and_save_playbook(draft, approved_by_user=True, playbooks_dir=pb_dir)
            self.assertTrue(ok_yes)
            assert path_yes is not None and path_yes.is_file()
            saved = json.loads(path_yes.read_text(encoding="utf-8"))
            self.assertEqual(saved["approval_status"], "approved_by_user")


if __name__ == "__main__":
    unittest.main()
