"""Isolated tests for Aero 3.0 Phase 3 — Skill 6: Autonomous Coding Agent."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_agent import coding_agent, permission_policy
from local_agent.memory import MemoryStore
from local_agent.mission_engine import MissionEngine
from local_agent.skill_registry import build_default_registry
from local_agent.task_state import TaskStateStore


class TestAutonomousCodingAgent(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.repo = self.root / "sample_repo"
        self.repo.mkdir()
        subprocess.run(["git", "init"], cwd=str(self.repo), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "test@aero.local"], cwd=str(self.repo), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "Aero Test"], cwd=str(self.repo), check=True, capture_output=True)
        (self.repo / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
        (self.repo / "test_calc.py").write_text(
            "import unittest\nfrom calc import add\n\nclass T(unittest.TestCase):\n    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n",
            encoding="utf-8",
        )
        subprocess.run(["git", "add", "."], cwd=str(self.repo), check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "init buggy repo"], cwd=str(self.repo), check=True, capture_output=True)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _safe_patches(self):
        return (
            mock.patch("local_agent.coding_agent._is_safe_repo_path", return_value=True),
            mock.patch("local_agent.dev_copilot._is_safe_repo_path", return_value=True),
            mock.patch("local_agent.coding_agent.is_protected_path", side_effect=lambda p: (".env" in str(p), "blocked .env")),
        )

    def test_locate_bug_create_test_and_reject_bad_syntax(self) -> None:
        p1, p2, p3 = self._safe_patches()
        with p1, p2, p3:
            loc = coding_agent.locate_bug(self.repo, preset="unittest")
            self.assertTrue(loc["ok"] and loc["found"], loc)
            self.assertIn("test_calc.py", loc["location"]["path"])

            # Invalid syntax rejected cleanly without writing file.
            bad = coding_agent.create_regression_test(self.repo, "test_bad.py", "def broken(:\n    pass\n")
            self.assertFalse(bad["ok"])
            self.assertFalse((self.repo / "test_bad.py").exists())

            # Path escape rejected.
            esc = coding_agent.create_regression_test(self.repo, "../escape.py", "x = 1\n")
            self.assertFalse(esc["ok"])

            # Valid test created after py_compile passes.
            good = coding_agent.create_regression_test(
                self.repo,
                "test_extra.py",
                "import unittest\nfrom calc import add\n\nclass E(unittest.TestCase):\n    def test_zero(self):\n        self.assertEqual(add(0, 0), 0)\n",
            )
            self.assertTrue(good["ok"] and good["syntax_ok"], good)
            self.assertTrue((self.repo / "test_extra.py").is_file())

    def test_bounded_fix_loop_rollback_and_verified_report(self) -> None:
        p1, p2, p3 = self._safe_patches()
        with p1, p2, p3:
            br = coding_agent.prepare_worktree_branch(self.repo, "fix_calc")
            self.assertTrue(br["ok"])

            # First attempt wrong (rolled back), second attempt fixes add().
            loop = coding_agent.run_bounded_fix_loop(
                self.repo,
                [
                    {"rel_path": "calc.py", "target": "return a - b", "replacement": "return a * b"},
                    {"rel_path": "calc.py", "target": "return a - b", "replacement": "return a + b"},
                ],
                preset="unittest",
                max_attempts=2,
            )
            self.assertTrue(loop["ok"] and loop["verified_fixed"], loop)
            self.assertEqual(len(loop["attempts"]), 2)
            self.assertTrue(loop["attempts"][0]["rolled_back"])
            self.assertTrue(loop["attempts"][1]["passed"])

            rep_ok = coding_agent.build_completion_report(
                self.repo,
                test_result={"tests_exit_code": 0},
                attempts=loop["attempts"],
                commit_message="Fix add sign bug",
            )
            self.assertTrue(rep_ok["verified_fixed"])
            self.assertEqual(rep_ok["status"], "verified_fixed")
            self.assertTrue(rep_ok["commit_proposal"]["requires_approval"])

            rep_fail = coding_agent.build_completion_report(self.repo, test_result={"tests_exit_code": 1})
            self.assertFalse(rep_fail["verified_fixed"])
            self.assertEqual(rep_fail["status"], "unverified_or_failing")

    def test_permissions_and_mission_dry_run(self) -> None:
        reg = build_default_registry()
        for nm, want_tier in (
            ("coding.locate_bug", "readonly"),
            ("coding.create_test", "reversible_local"),
            ("coding.fix_loop", "reversible_local"),
            ("coding.report", "readonly"),
            ("git.commit", "financial_destructive"),
        ):
            sp = reg.get(nm)
            self.assertIsNotNone(sp)
            dec = permission_policy.classify_skill_permission(
                nm,
                {"repo_path": str(Path.home() / "Documents" / "proj"), "rel_path": "test_x.py", "test_source": "x=1", "message": "ok"},
                declared_tier=sp.permission_tier,
            )
            self.assertEqual(dec.tier, want_tier)

        me = MissionEngine(store=TaskStateStore(self.root / "m.sqlite"), registry=reg, memory=MemoryStore(path=self.root / "mem.sqlite"))
        with mock.patch("local_agent.permission_policy.is_protected_path", return_value=(False, "")):
            m = me.create_and_plan(
                "coding test dry run",
                explicit_steps=[{"step_id": "ct1", "skill": "coding.create_test", "params": {"repo_path": str(self.repo), "rel_path": "test_dry.py", "test_source": "x = 1\n"}}],
                replay=True,
            )
            out = me.run_mission(m["task_id"], dry_run=True)
        self.assertEqual(out["status"], "COMPLETED")
        self.assertEqual(out["side_effects_attempted"], 0)


if __name__ == "__main__":
    unittest.main()
