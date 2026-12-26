"""Offline unit tests for Debt-Crew-inspired local guardrails in Aero 3.0.

Covers:
1. diff_guard: max_files/max_lines caps, oversized/binary diffs, hunk-level
   suppression detection (added/widened blocked; moved/unchanged/removed/narrowed allowed).
2. verify_git_diff_and_tests: backward compat + build/typecheck/lint/test reason codes + diff guard.
3. MissionEngine: single-round repair with scrubbed repair_context, repair rescue tracking,
   non-repairable immediate stop, UNKNOWN/abandoned no-retry, and SQLite checkpoint resume.
4. run_report: read-only SQLite digest, missing/empty/corrupt rows, secret scrubbing, Markdown output.
"""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from local_agent.artifact_store import ArtifactStore
from local_agent.diff_guard import added_suppressions, check_unified_diff, find_suppression
from local_agent.mission_engine import MissionEngine, decide_repair
from local_agent.run_report import build_run_report, format_run_report_markdown
from local_agent.skill_registry import SkillSpec, build_default_registry
from local_agent.task_state import TaskStateStore
from local_agent.verification_engine import verify_git_diff_and_tests


def _make_diff(path: str, old_lines: list[str], new_lines: list[str], *, start: int = 1) -> str:
    body = [f"-{ln}" for ln in old_lines] + [f"+{ln}" for ln in new_lines]
    return "\n".join([
        f"diff --git a/{path} b/{path}",
        f"--- a/{path}",
        f"+++ b/{path}",
        f"@@ -{start},{len(old_lines)} +{start},{len(new_lines)} @@",
        *body,
    ])


class TestDiffGuard(unittest.TestCase):
    def test_clean_small_diff_passes(self) -> None:
        diff = _make_diff("src/calc.py", ["return a - b"], ["return a + b"])
        res = check_unified_diff(diff, max_files=3, max_lines=80)
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["reason_code"], "OK")
        self.assertEqual(res["changed_file_count"], 1)
        self.assertEqual(res["total_lines"], 2)

    def test_empty_diff_when_required(self) -> None:
        res = check_unified_diff("", require_nonempty=True)
        self.assertFalse(res["ok"])
        self.assertEqual(res["reason_code"], "DIFF_EMPTY")

    def test_max_files_and_max_lines_and_byte_cap(self) -> None:
        d4 = "\n".join(_make_diff(f"pkg/f{i}.py", ["x = 1"], ["x = 2"]) for i in range(4))
        r_files = check_unified_diff(d4, max_files=3, max_lines=80)
        self.assertFalse(r_files["ok"])
        self.assertEqual(r_files["reason_code"], "DIFF_TOO_MANY_FILES")

        big_new = [f"v_{i} = {i}" for i in range(90)]
        d_lines = _make_diff("pkg/big.py", [], big_new)
        r_lines = check_unified_diff(d_lines, max_files=3, max_lines=80)
        self.assertFalse(r_lines["ok"])
        self.assertEqual(r_lines["reason_code"], "DIFF_TOO_MANY_LINES")

        r_bytes = check_unified_diff("x" * 200, max_diff_bytes=100)
        self.assertFalse(r_bytes["ok"])
        self.assertTrue(r_bytes["truncated"])
        self.assertEqual(r_bytes["reason_code"], "DIFF_TOO_MANY_LINES")

    def test_binary_file_counted_without_crash(self) -> None:
        diff = "diff --git a/assets/logo.png b/assets/logo.png\nBinary files a/assets/logo.png and b/assets/logo.png differ\n"
        res = check_unified_diff(diff, max_files=1, max_lines=5)
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["binary_files"], ["assets/logo.png"])
        self.assertEqual(res["changed_file_count"], 1)

    def test_suppression_added_blocked_across_python_and_js(self) -> None:
        cases = [
            ("a.py", ["x = foo()"], ["x = foo()  # noqa"]),
            ("a.py", ["x: int = bar()"], ["x: int = bar()  # type: ignore[assignment]"]),
            ("a.py", ["def f():"], ["def f():  # pragma: no cover"]),
            ("a.py", ["x = 1"], ["x = 1  # pylint: disable=invalid-name"]),
            ("a.ts", ["const x = y;"], ["// @ts-ignore", "const x = y;"]),
            ("a.js", ["doThing();"], ["// eslint-disable-next-line no-console", "doThing();"]),
            ("a.js", ["doThing();"], ["doThing(); // NOSONAR"]),
        ]
        for path, old_l, new_l in cases:
            res = check_unified_diff(_make_diff(path, old_l, new_l))
            self.assertFalse(res["ok"], msg=f"Should reject suppression in {path}: {new_l}")
            self.assertEqual(res["reason_code"], "SUPPRESSION_ADDED")
            self.assertGreaterEqual(len(res["added_suppressions"]), 1)

    def test_moved_unchanged_removed_and_narrowed_suppressions_allowed(self) -> None:
        # Unchanged / moved
        self.assertEqual(added_suppressions(_make_diff("a.py", ["x = 1  # noqa: F401"], ["x = 1  # noqa: F401"])), [])
        # Removed
        self.assertEqual(added_suppressions(_make_diff("a.py", ["x = 1  # noqa: F401"], ["x = 1"])), [])
        # Narrowed from blanket to specific rule
        self.assertEqual(added_suppressions(_make_diff("a.py", ["x = 1  # noqa"], ["x = 1  # noqa: F401"])), [])
        # Widened rule list MUST fail
        widened = added_suppressions(_make_diff("a.py", ["x = 1  # noqa: F401"], ["x = 1  # noqa: F401, S603"]))
        self.assertEqual(len(widened), 1)
        # Bare widening from rule-scoped to blanket MUST fail
        widened_bare = added_suppressions(_make_diff("a.py", ["x = 1  # noqa: F401"], ["x = 1  # noqa"]))
        self.assertEqual(len(widened_bare), 1)
        # Markdown docs ignored by default; explicit allowlist honored
        self.assertEqual(added_suppressions(_make_diff("README.md", [], ["Use `# noqa` sparingly"])), [])
        self.assertEqual(added_suppressions(_make_diff("tests/test_guard.py", [], ["x = '# noqa'"]), allow_files={"tests/test_guard.py"}), [])

    def test_find_suppression_metadata(self) -> None:
        s = find_suppression("import os  # noqa: F401, S603 - needed")
        assert s is not None
        self.assertEqual(s["kind"], "noqa")
        self.assertEqual(s["rules"], ["f401", "s603"])


class TestVerifierAndRepairLoop(unittest.TestCase):
    def test_verify_git_diff_and_tests_backward_compat_and_codes(self) -> None:
        # Legacy payload without diff_text stays green.
        ok, _msg, ev = verify_git_diff_and_tests(
            {"ok": True, "tests_exit_code": 0, "changed_files": ["a.py"], "branch": "aero/t1"},
            {"require_tests": True},
        )
        self.assertTrue(ok)
        self.assertEqual(ev["reason_code"], "OK")

        # Lint/typecheck/build/test failure codes.
        for key, rc_want in (
            ("build_exit_code", "BUILD_FAIL"),
            ("typecheck_exit_code", "TYPECHECK_FAIL"),
            ("lint_exit_code", "LINT_FAIL"),
            ("tests_exit_code", "TEST_FAIL"),
        ):
            ok_f, _m, ev_f = verify_git_diff_and_tests(
                {"ok": True, key: 1, "changed_files": ["a.py"], "stderr": "boom detail"},
                {},
            )
            self.assertFalse(ok_f)
            self.assertEqual(ev_f["reason_code"], rc_want)
            self.assertIn("boom detail", ev_f["failure_tail"])

        # Missing required diff_text when reject_suppressions=True
        ok_miss, _m, ev_miss = verify_git_diff_and_tests(
            {"ok": True, "tests_exit_code": 0, "changed_files": ["a.py"]},
            {"reject_suppressions": True},
        )
        self.assertFalse(ok_miss)
        self.assertEqual(ev_miss["reason_code"], "MISSING_EVIDENCE")

    def test_decide_repair_policy(self) -> None:
        fake_tok = "sk-" + "1234567890abcdefghij"  # synthetic redaction fixture
        r1 = decide_repair(attempt=1, max_attempts=2, reason_code="SUPPRESSION_ADDED", failure_tail=f"secret {fake_tok}", is_abandoned=False, budget_ok=True)
        self.assertEqual(r1["kind"], "repair")
        self.assertNotIn(fake_tok, r1["repair_context"]["failure_tail"])
        self.assertIn("without adding suppression", r1["repair_context"]["guidance"].lower())

        # Non-repairable reason stops immediately.
        self.assertEqual(
            decide_repair(attempt=1, max_attempts=2, reason_code="MISSING_EVIDENCE", failure_tail="x", is_abandoned=False, budget_ok=True)["kind"],
            "stop",
        )
        # Abandoned / budget stop immediately.
        self.assertEqual(
            decide_repair(attempt=1, max_attempts=2, reason_code="TEST_FAIL", failure_tail="x", is_abandoned=True, budget_ok=True)["kind"],
            "stop",
        )
        # At attempt cap stops immediately.
        self.assertEqual(
            decide_repair(attempt=2, max_attempts=2, reason_code="TEST_FAIL", failure_tail="x", is_abandoned=False, budget_ok=True)["kind"],
            "stop",
        )

    def test_mission_engine_single_round_repair_rescue_and_report(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "missions.sqlite"
            store = TaskStateStore(db)
            arts = ArtifactStore(db)
            reg = build_default_registry()
            seen_repair_ctxs: list[dict | None] = []

            def _fix_handler(_params, ctx):
                rc = ctx.get("repair_context")
                seen_repair_ctxs.append(rc)
                if len(seen_repair_ctxs) == 1:
                    return {
                        "ok": True,
                        "tests_exit_code": 0,
                        "diff_text": _make_diff("src/app.py", ["x = 1"], ["x = 1  # noqa: F401"]),
                        "branch": "aero/r1",
                    }
                return {
                    "ok": True,
                    "tests_exit_code": 0,
                    "diff_text": _make_diff("src/app.py", ["x = 1"], ["x = 2"]),
                    "branch": "aero/r1",
                }

            reg.register(
                SkillSpec(
                    name="test.fix_code",
                    group="coding",
                    description="Fake code fix step",
                    input_schema={},
                    output_schema={"ok": "bool"},
                    permission_tier="readonly",
                    requires_online=False,
                    resource_class="light",
                    timeout_s=5.0,
                    idempotent=True,
                    verifier="git_diff_and_tests",
                    handler=_fix_handler,
                )
            )
            eng = MissionEngine(registry=reg, store=store, artifact_store=arts)
            plan = eng.create_and_plan(
                "Repair lint issue safely",
                explicit_steps=[{
                    "step_id": "fix1",
                    "title": "Fix lint",
                    "skill": "test.fix_code",
                    "params": {},
                    "depends_on": [],
                    "max_retries": 3,  # Should still be capped to 1 repair round (max 2 attempts)!
                    "expect": {"require_tests": True, "max_files": 3, "max_lines": 80, "reject_suppressions": True},
                }],
            )
            tid = plan["task_id"]
            res = eng.run_mission(tid)
            self.assertTrue(res["ok"], res)
            self.assertEqual(len(seen_repair_ctxs), 2)
            self.assertIsNone(seen_repair_ctxs[0])
            self.assertEqual(seen_repair_ctxs[1]["previous_reason"], "SUPPRESSION_ADDED")
            ev = res["verification_evidence"]["fix1"]["evidence"]
            self.assertTrue(ev["repair_rescued"])
            self.assertEqual(ev["repaired_from_reason"], "SUPPRESSION_ADDED")

            # Report builder reflects exact factual digits.
            facts = build_run_report(db, task_id=tid)
            self.assertEqual(facts["runs"], 1)
            self.assertEqual(facts["verified_steps"], 1)
            self.assertEqual(facts["repair_rescues"], 1)
            self.assertEqual(facts["diff_files_total"], 1)
            self.assertEqual(facts["diff_lines_total"], 2)
            md = format_run_report_markdown(facts)
            self.assertIn("Repair rescues: 1", md)
            self.assertIn("Diff totals: 1 file(s), 2 line(s)", md)

            # Re-running the completed/checkpointed mission skips already verified fix1.
            res2 = eng.run_mission(tid)
            self.assertEqual(res2["status"], "COMPLETED")
            self.assertEqual(len(seen_repair_ctxs), 2)

    def test_mission_engine_caps_consecutive_failures_and_stops_on_unknown(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "m2.sqlite"
            store = TaskStateStore(db)
            arts = ArtifactStore(db)
            reg = build_default_registry()
            calls = {"fail": 0, "unk": 0, "nonrep": 0}

            def _always_fail(_p, _c):
                calls["fail"] += 1
                return {"ok": True, "tests_exit_code": 1, "changed_files": ["a.py"], "stderr": "assert 1 == 2"}

            def _unknown(_p, _c):
                calls["unk"] += 1
                return {"ok": False, "timed_out": True, "abandoned": True, "result_state": "UNKNOWN", "error": "timed out"}

            def _nonrep(_p, _c):
                calls["nonrep"] += 1
                return {"ok": True, "tests_exit_code": 0}  # Missing diff_text/branch -> MISSING_EVIDENCE

            for name, fn in (("test.fail", _always_fail), ("test.unk", _unknown), ("test.nonrep", _nonrep)):
                reg.register(
                    SkillSpec(
                        name=name, group="coding", description=name,
                        input_schema={}, output_schema={"ok": "bool"},
                        permission_tier="readonly", requires_online=False,
                        resource_class="light", timeout_s=5.0, idempotent=True,
                        verifier="git_diff_and_tests", handler=fn,
                    )
                )

            eng = MissionEngine(registry=reg, store=store, artifact_store=arts)
            p1 = eng.create_and_plan("Always fail", explicit_steps=[{"step_id": "s1", "skill": "test.fail", "params": {}, "max_retries": 3}])
            r1 = eng.run_mission(p1["task_id"])
            self.assertFalse(r1["ok"])
            self.assertEqual(calls["fail"], 2)  # 1 initial + 1 repair round cap

            p2 = eng.create_and_plan("Timeout unknown", explicit_steps=[{"step_id": "s1", "skill": "test.unk", "params": {}, "max_retries": 3}])
            r2 = eng.run_mission(p2["task_id"])
            self.assertFalse(r2["ok"])
            self.assertEqual(calls["unk"], 1)

            p3 = eng.create_and_plan("Missing evidence", explicit_steps=[{"step_id": "s1", "skill": "test.nonrep", "params": {}, "max_retries": 3}])
            r3 = eng.run_mission(p3["task_id"])
            self.assertFalse(r3["ok"])
            self.assertEqual(calls["nonrep"], 1)

            facts = build_run_report(db, since_ts=0.0)
            self.assertEqual(facts["runs"], 3)
            self.assertEqual(facts["rejected_by_reason"].get("TEST_FAIL"), 1)
            self.assertEqual(facts["rejected_by_reason"].get("MISSING_EVIDENCE"), 1)
            self.assertEqual(len(facts["abandoned_unknown"]), 1)
            md = format_run_report_markdown(facts)
            self.assertIn("TEST_FAIL", md)
            self.assertIn("Abandoned / UNKNOWN", md)

    def test_run_report_missing_db_and_corrupt_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "nope.sqlite"
            empty = build_run_report(missing)
            self.assertEqual(empty["runs"], 0)
            self.assertIn("Runs: 0", format_run_report_markdown(empty))

            db = Path(td) / "corrupt.sqlite"
            store = TaskStateStore(db)
            conn = sqlite3.connect(str(db))
            conn.execute(
                "INSERT INTO missions(task_id, goal, status, created_ts, updated_ts, checkpoints_json) VALUES(?,?,?,?,?,?)",
                ("t-bad", "goal", "FAILED", 10.0, 100.0, "{not-json"),
            )
            conn.execute(
                "INSERT INTO mission_steps(task_id, step_id, seq, title, skill, permission_tier, idempotency_key, status, verification_json, updated_ts) VALUES(?,?,?,?,?,?,?,?,?,?)",
                ("t-bad", "s1", 1, "step", "coding.diff", "readonly", "ik1", "failed", "{bad", 100.0),
            )
            conn.commit()
            conn.close()
            del store
            facts = build_run_report(db, since_ts=0.0)
            self.assertEqual(facts["runs"], 1)
            self.assertGreaterEqual(facts["corrupt_rows"], 2)

    def test_cli_task_report_digest_and_coding_agent_diff_guard(self) -> None:
        import json
        import subprocess
        from unittest import mock

        from local_agent import cli, coding_agent

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db = root / "missions.sqlite"
            store = TaskStateStore(db)
            store.create_mission("Fix calc lint", task_id="m-cli-1")
            store.append_step(
                "m-cli-1",
                {
                    "step_id": "s1",
                    "title": "Fix",
                    "skill": "coding.fix_loop",
                    "params": {},
                    "permission_tier": "readonly",
                    "idempotency_key": "ik-cli",
                },
            )
            store.transition("m-cli-1", "UNDERSTANDING")
            store.transition("m-cli-1", "PLANNING")
            store.transition("m-cli-1", "VALIDATION")
            store.transition("m-cli-1", "COMPLETED")
            store.update_step(
                "m-cli-1",
                "s1",
                status="verified",
                attempts=2,
                verification={"ok": True, "reason": "ok", "evidence": {"reason_code": "OK", "repair_rescued": True, "changed_files": 1, "total_lines": 4}},
            )

            buf: list[str] = []
            with (
                mock.patch("local_agent.task_state.DEFAULT_MISSIONS_DB_PATH", db),
                mock.patch("builtins.print", side_effect=lambda *a, **_k: buf.append(" ".join(str(x) for x in a))),
            ):
                rc = cli.main(["task", "report", "--digest", "--hours", "24", "--json"])
            self.assertEqual(rc, 0)
            parsed = json.loads("\n".join(buf))
            self.assertTrue(parsed["ok"])
            self.assertEqual(parsed["data"]["runs"], 1)
            self.assertEqual(parsed["data"]["repair_rescues"], 1)
            self.assertEqual(parsed["data"]["diff_lines_total"], 4)

            # coding_agent.run_bounded_fix_loop rolls back a suppression-comment "fix" even when tests exit 0.
            repo = root / "repo"
            repo.mkdir()
            subprocess.run(["git", "init"], cwd=str(repo), check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "test@aero.local"], cwd=str(repo), check=True, capture_output=True)
            subprocess.run(["git", "config", "user.name", "Aero Test"], cwd=str(repo), check=True, capture_output=True)
            (repo / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
            (repo / "test_calc.py").write_text(
                "import unittest\nfrom calc import add\n\nclass T(unittest.TestCase):\n    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n",
                encoding="utf-8",
            )
            subprocess.run(["git", "add", "."], cwd=str(repo), check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo), check=True, capture_output=True)

            with (
                mock.patch("local_agent.coding_agent._is_safe_repo_path", return_value=True),
                mock.patch("local_agent.dev_copilot._is_safe_repo_path", return_value=True),
                mock.patch("local_agent.coding_agent.is_protected_path", return_value=(False, "")),
            ):
                loop = coding_agent.run_bounded_fix_loop(
                    repo,
                    [
                        {"rel_path": "calc.py", "target": "return a - b", "replacement": "return a + b  # noqa: F401"},
                        {"rel_path": "calc.py", "target": "return a - b", "replacement": "return a + b"},
                    ],
                    preset="unittest",
                    max_attempts=2,
                )
                self.assertTrue(loop["ok"] and loop["verified_fixed"], loop)
                self.assertFalse(loop["attempts"][0]["passed"])
                self.assertEqual(loop["attempts"][0]["reason_code"], "SUPPRESSION_ADDED")
                self.assertTrue(loop["attempts"][0]["rolled_back"])
                self.assertTrue(loop["attempts"][1]["passed"])
                self.assertIn("return a + b", loop["diff_text"])
                rep = coding_agent.build_completion_report(repo, test_result={"tests_exit_code": 0})
                self.assertIn("diff_text", rep)
                self.assertTrue(rep["diff_guard"]["ok"])


if __name__ == "__main__":
    unittest.main()
