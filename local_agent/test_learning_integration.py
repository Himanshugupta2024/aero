"""Isolated offline tests for Aero Phase 5: Unified Learning Integration & Corrections Parity."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from local_agent import cli, runner
from local_agent.learning import LearningEngine
from local_agent.memory import MemoryStore


class TestLearningIntegrationPhase5(unittest.TestCase):
    def _make_env(self, td: str):
        p = Path(td)
        mem = MemoryStore(path=p / "memory.sqlite")
        eng = LearningEngine(mem, utterances_path=p / "utterances.jsonl")
        return p, mem, eng

    def test_corrections_parity_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p, mem, eng = self._make_env(td)
            # Blocked unsafe edit
            r = eng.propose_correction("my pad", "open notepad")
            self.assertTrue(r["ok"])
            aid = r["item_id"]
            self.assertFalse(eng.edit_correction(aid, target_command="powershell -Command ls")["ok"])
            self.assertFalse(eng.edit_correction(aid, target_command="my pad")["ok"])

            with (
                mock.patch("local_agent.cli.MemoryStore", return_value=mem),
                mock.patch("local_agent.learning.DEFAULT_HOME_DIR", p),
            ):
                for argv in (
                    ["learn", "corrections", "--json"],
                    ["learn", "corrections", "review", "--json"],
                    ["learn", "corrections", "show", aid, "--json"],
                    ["learn", "corrections", "edit", aid, "--value", "open calculator", "--json"],
                    ["learn", "corrections", "approve", aid, "--json"],
                    ["learn", "corrections", "undo", aid, "--json"],
                    ["learn", "corrections", "reject", aid, "--json"],
                    ["learn", "corrections", "delete", aid, "--json"],
                ):
                    buf = io.StringIO()
                    with redirect_stdout(buf):
                        rc = cli.main(argv)
                    self.assertEqual(rc, 0, f"{argv} -> {buf.getvalue()}")
                    self.assertTrue(json.loads(buf.getvalue())["ok"], argv)

                buf_bad = io.StringIO()
                with redirect_stdout(buf_bad):
                    self.assertEqual(cli.main(["learn", "corrections", "approve", "PT-1", "--json"]), 2)
            self.assertEqual(eng.list_corrections(), [])

    def test_enriched_review_queue_status_and_runtime_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p, mem, eng = self._make_env(td)
            # Recurring failure + verified fix
            f = eng.record_failure("open missing_x", "Could not find missing_x", task_name="open_app")
            eng.record_failure("open missing_x", "Could not find missing_x", task_name="open_app")
            eng.propose_recovery(f["item_id"], "open notepad")
            eng.record_fix_attempt(f["item_id"], "open notepad", ok=True)

            # Outdated habit
            for _ in range(3):
                mem.log_episode("open notepad", "ok")
                mem.log_episode("open calculator", "ok")
            pat_id = eng.scan_habits(min_count=3)["patterns"][0]["item_id"]
            eng.approve_item(pat_id)
            eng.record_habit_execution(eng.list_patterns()[0]["macro_key"], ok=False, detail="err1")
            eng.record_habit_execution(eng.list_patterns()[0]["macro_key"], ok=False, detail="err2")

            # Recurring negative feedback + ref warning
            eng.record_feedback(-1, "slow search", category="speed", item_ref=pat_id)
            eng.record_feedback(-1, "slow search", category="speed")

            # Pending preference MUST NOT appear in resolve_runtime_defaults()
            pr_ptt = eng.propose_preference("voice", "ptt_enabled", "false")
            pr_ds = eng.propose_preference("voice", "double_space", "true")
            pr_lang = eng.propose_preference("language", "default", "hinglish")
            pr_mode = eng.propose_preference("model", "mode", "groq")
            self.assertEqual(eng.resolve_runtime_defaults(), {})

            for pr in (pr_ptt, pr_ds, pr_lang, pr_mode):
                eng.approve_item(pr["item_id"])
            defs = eng.resolve_runtime_defaults()
            self.assertEqual(defs, {"model_mode": "groq", "language": "hinglish", "ptt_enabled": False, "double_space": True})

            # Explicit env vars ALWAYS beat learned preferences in runner.apply_learned_voice_defaults!
            base = {"ptt_enabled": True, "double_space": False}
            applied = runner.apply_learned_voice_defaults(base, memory=mem, env={})
            self.assertEqual(applied, {"ptt_enabled": False, "double_space": True})
            overridden = runner.apply_learned_voice_defaults(base, memory=mem, env={"AERO_PTT": "1", "AERO_DOUBLE_SPACE": "0"})
            self.assertEqual(overridden, {"ptt_enabled": True, "double_space": False})

            # Enriched status_summary & review_queue
            st = eng.status_summary()
            self.assertEqual(st["outdated_habits"], 1)
            self.assertEqual(st["recurring_failures"], 1)
            self.assertEqual(st["verified_fixes"], 1)
            q = eng.review_queue(scan_habits_now=False)
            self.assertEqual(len(q["outdated_habits"]), 1)
            self.assertEqual(len(q["recurring_failures"]), 1)
            self.assertEqual(len(q["feedback_warnings"]["recurring_disliked"]), 1)
            self.assertEqual(len(q["feedback_warnings"]["flagged_refs"]), 1)

            with (
                mock.patch("local_agent.cli.MemoryStore", return_value=mem),
                mock.patch("local_agent.learning.DEFAULT_HOME_DIR", p),
            ):
                for argv in (["learn", "status", "--json"], ["learn", "review", "--json"]):
                    buf = io.StringIO()
                    with redirect_stdout(buf):
                        self.assertEqual(cli.main(argv), 0)
                    self.assertTrue(json.loads(buf.getvalue())["ok"])


if __name__ == "__main__":
    unittest.main()
