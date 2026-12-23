"""Phase 3 tests: Agentic mission mode (observe -> decide -> verify -> reflect/replan)."""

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
from local_agent import cli, resources
from local_agent.artifact_store import ArtifactStore
from local_agent.memory import MemoryStore
from local_agent.mission_engine import MAX_AGENTIC_PROMPT_CHARS, MissionEngine, format_mission_report
from local_agent.models import AppEntry, ExecutionResult
from local_agent.skill_registry import SkillRegistry, SkillSpec, build_default_registry
from local_agent.task_state import TaskStateStore


class _StubBrain:
    def __init__(self, responses: list[dict | None]) -> None:
        self._responses = list(responses)
        self.prompts: list[str] = []
        self.systems: list[str] = []
        self.calls = 0

    def ask_json(self, prompt: str, **kw):
        self.prompts.append(prompt)
        self.systems.append(str(kw.get("system") or ""))
        self.calls += 1
        if not self._responses:
            return {"decision": "ask_user", "question": "No more stubbed replies"}, "stub"
        item = self._responses.pop(0)
        return item, "stub"


def _make_engine(td_p: Path, reg: SkillRegistry | None = None, brain=None) -> tuple[MissionEngine, TaskStateStore, ArtifactStore]:
    db = td_p / "missions.sqlite"
    store = TaskStateStore(path=db)
    arts = ArtifactStore(db_path=db, artifacts_dir=td_p / "arts")
    eng = MissionEngine(store=store, registry=reg or build_default_registry(), artifact_store=arts, brain=brain)
    return eng, store, arts


class Phase3AgenticTests(unittest.TestCase):
    def test_additive_migration_on_legacy_populated_missions_db(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "legacy.sqlite"
            con = sqlite3.connect(str(db))
            con.execute(
                """
                CREATE TABLE missions (
                    task_id TEXT PRIMARY KEY,
                    goal TEXT NOT NULL,
                    structured_goal_json TEXT NOT NULL DEFAULT '{}',
                    status TEXT NOT NULL,
                    required_inputs_json TEXT NOT NULL DEFAULT '[]',
                    plan_json TEXT NOT NULL DEFAULT '[]',
                    selected_skills_json TEXT NOT NULL DEFAULT '[]',
                    current_step_id TEXT NOT NULL DEFAULT '',
                    approvals_json TEXT NOT NULL DEFAULT '[]',
                    checkpoints_json TEXT NOT NULL DEFAULT '[]',
                    results_json TEXT NOT NULL DEFAULT '{}',
                    verification_evidence_json TEXT NOT NULL DEFAULT '{}',
                    recovery_history_json TEXT NOT NULL DEFAULT '[]',
                    resource_usage_json TEXT NOT NULL DEFAULT '{}',
                    elapsed_ms INTEGER NOT NULL DEFAULT 0,
                    result_summary TEXT NOT NULL DEFAULT '',
                    error TEXT NOT NULL DEFAULT '',
                    created_ts REAL NOT NULL,
                    updated_ts REAL NOT NULL,
                    replay_mode INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            con.execute("INSERT INTO missions(task_id, goal, status, created_ts, updated_ts) VALUES('old-1', 'legacy task', 'COMPLETED', 1.0, 2.0)")
            con.commit()
            con.close()

            store = TaskStateStore(path=db)
            loaded = store.load_mission("old-1")
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded["goal"], "legacy task")
            self.assertEqual(loaded["mode"], "dag")
            self.assertEqual(loaded["decision_history"], [])
            self.assertEqual(loaded["reflections"], [])
            self.assertEqual(loaded["consecutive_failures"], 0)
            self.assertEqual(loaded["loop_state"], {})

    def test_success_path_and_refuses_unverified_done(self) -> None:
        reg = SkillRegistry()
        reg.register(
            SkillSpec("desktop.ping", "desktop", "Ping", {}, {"summary": "str"}, "readonly", False, "light", 5.0, True, "result_ok", lambda _p, _c: {"ok": True, "summary": "pong"})
        )
        brain = _StubBrain([
            {"decision": "done", "summary": "all done"},  # refused: 0 verified steps!
            {"decision": "call", "skill": "desktop.ping", "params": {}, "reason": "check ping"},
            {"decision": "done", "summary": "Ping verified."},
        ])
        with tempfile.TemporaryDirectory() as td:
            eng, _, _ = _make_engine(Path(td), reg=reg, brain=brain)
            out = eng.run_agentic("check system ping", budget_profile="quick")
            self.assertTrue(out["ok"])
            self.assertEqual(out["status"], "COMPLETED")
            self.assertEqual(out["mode"], "agentic")
            self.assertEqual(len(out["reflections"]), 1)
            self.assertIn("0 verified", out["reflections"][0]["verifier_reason"])
            self.assertIn("agentic", format_mission_report(out))

    def test_replan_after_failure_feeds_structured_reflection(self) -> None:
        reg = SkillRegistry()
        calls: list[str] = []

        def _bad(_p, _c):
            calls.append("bad")
            return {"ok": False, "error": "file not found: old.txt"}

        def _good(_p, _c):
            calls.append("good")
            return {"ok": True, "summary": "found new.txt", "items": ["new.txt"]}

        reg.register(SkillSpec("files.bad", "files", "Bad", {}, {"ok": "bool"}, "readonly", False, "light", 5.0, True, "result_ok", _bad))
        reg.register(SkillSpec("files.good", "files", "Good", {}, {"ok": "bool"}, "readonly", False, "light", 5.0, True, "result_ok", _good))
        brain = _StubBrain([
            {"decision": "call", "skill": "files.bad", "params": {"path": "old.txt"}, "reason": "try old"},
            {"decision": "call", "skill": "files.good", "params": {"path": "new.txt"}, "reason": "fallback new"},
            {"decision": "done", "summary": "Recovered cleanly."},
        ])
        with tempfile.TemporaryDirectory() as td:
            eng, _, _ = _make_engine(Path(td), reg=reg, brain=brain)
            out = eng.run_agentic("locate report")
            self.assertTrue(out["ok"])
            self.assertEqual(calls, ["bad", "good"])
            self.assertEqual(out["reflections"][0]["error_category"], "not_found")
            # Prompt for step 2 must contain reflection, NOT raw untrusted screen instructions.
            self.assertIn("files.bad", brain.prompts[1])
            self.assertNotIn("old.txt", json.dumps(out["reflections"][0]["param_shape"]))

    def test_loop_guard_repeated_and_oscillation(self) -> None:
        reg = SkillRegistry()
        reg.register(SkillSpec("files.a", "files", "A", {}, {"ok": "bool"}, "readonly", False, "light", 5.0, True, "result_ok", lambda _p, _c: {"ok": True, "summary": "a"}))
        reg.register(SkillSpec("files.b", "files", "B", {}, {"ok": "bool"}, "readonly", False, "light", 5.0, True, "result_ok", lambda _p, _c: {"ok": True, "summary": "b"}))

        with tempfile.TemporaryDirectory() as td:
            # 1) Repeated exact (skill, params)
            b1 = _StubBrain([
                {"decision": "call", "skill": "files.a", "params": {"x": 1}, "reason": "r1"},
                {"decision": "call", "skill": "files.a", "params": {"x": 1}, "reason": "r2"},
                {"decision": "call", "skill": "files.a", "params": {"x": 1}, "reason": "r3"},
            ])
            eng1, _, _ = _make_engine(Path(td) / "d1", reg=reg, brain=b1)
            r1 = eng1.run_agentic("repeat test")
            self.assertFalse(r1["ok"])
            self.assertIn("loop guard", r1["result_summary"].lower())

            # 2) Oscillation A -> B -> A -> B
            b2 = _StubBrain([
                {"decision": "call", "skill": "files.a", "params": {}, "reason": "a1"},
                {"decision": "call", "skill": "files.b", "params": {}, "reason": "b1"},
                {"decision": "call", "skill": "files.a", "params": {}, "reason": "a2"},
                {"decision": "call", "skill": "files.b", "params": {}, "reason": "b2"},
            ])
            eng2, _, _ = _make_engine(Path(td) / "d2", reg=reg, brain=b2)
            r2 = eng2.run_agentic("oscillation test")
            self.assertFalse(r2["ok"])
            self.assertIn("oscillation", r2["result_summary"].lower())

    def test_approval_pause_and_resume(self) -> None:
        reg = SkillRegistry()
        sent = [0]

        def _send(_p, _c):
            sent[0] += 1
            return {"ok": True, "summary": "drafted/sent"}

        reg.register(SkillSpec("email.send_mock", "email", "Send", {}, {"ok": "bool"}, "external_comms", True, "light", 5.0, False, "result_ok", _send))
        brain = _StubBrain([
            {"decision": "call", "skill": "email.send_mock", "params": {"to": "a@example.com"}, "reason": "send mail"},
            {"decision": "done", "summary": "Email sent after approval."},
        ])
        with tempfile.TemporaryDirectory() as td:
            eng, _, _ = _make_engine(Path(td), reg=reg, brain=brain)
            r1 = eng.run_agentic("send update email")
            self.assertEqual(r1["status"], "WAITING_APPROVAL")
            self.assertEqual(sent[0], 0)

            r2 = eng.approve_step(r1["task_id"])
            self.assertTrue(r2["ok"])
            self.assertEqual(r2["status"], "COMPLETED")
            self.assertEqual(sent[0], 1)

    def test_killswitch_and_budget_exhaustion(self) -> None:
        reg = SkillRegistry()
        reg.register(SkillSpec("files.step", "files", "Step", {"n": "int"}, {"ok": "bool"}, "readonly", False, "light", 5.0, True, "result_ok", lambda p, _c: {"ok": True, "summary": f"s{p.get('n')}"}))
        with tempfile.TemporaryDirectory() as td:
            ks = KillSwitch()
            ks.trigger("Esc x2")
            eng_k, _, _ = _make_engine(Path(td) / "k", reg=reg, brain=_StubBrain([]))
            rk = eng_k.run_agentic("anything", killswitch=ks)
            self.assertEqual(rk["status"], "CANCELLED")

            b_lim = resources.ExecutionBudget(max_steps=5, max_seconds=30.0, max_llm_calls=1)
            brain_b = _StubBrain([
                {"decision": "call", "skill": "files.step", "params": {"n": 1}, "reason": "step1"},
                {"decision": "call", "skill": "files.step", "params": {"n": 2}, "reason": "step2"},
            ])
            eng_b, _, _ = _make_engine(Path(td) / "b", reg=reg, brain=brain_b)
            rb = eng_b.run_agentic("multi step", budget=b_lim)
            self.assertEqual(rb["status"], "PARTIAL")
            self.assertIn("max_llm_calls", rb["result_summary"])

    def test_crash_resume_respects_inflight_marker_no_duplicate(self) -> None:
        reg = SkillRegistry()
        hits = [0]
        reg.register(
            SkillSpec("files.mut", "files", "Mut", {}, {"ok": "bool"}, "reversible_local", False, "light", 5.0, False, "result_ok", lambda _p, _c: (hits.__setitem__(0, hits[0] + 1), {"ok": True, "summary": "done"})[1])
        )
        with tempfile.TemporaryDirectory() as td:
            eng, store, _ = _make_engine(Path(td), reg=reg, brain=_StubBrain([]))
            tid = store.create_mission("crash resume", mode="agentic")
            store.transition(tid, "UNDERSTANDING")
            store.transition(tid, "PLANNING")
            store.transition(tid, "VALIDATION")
            store.transition(tid, "EXECUTING")
            store.append_step(tid, {
                "step_id": "a1",
                "seq": 1,
                "title": "mutating",
                "skill": "files.mut",
                "params": {},
                "permission_tier": "reversible_local",
                "idempotency_key": "agentic-crash-k1",
                "verifier": "result_ok",
                "status": "waiting_approval",
            })
            store.mark_inflight_key("agentic-crash-k1", tid, "a1")
            res = eng.run_agentic("crash resume", task_id=tid)
            self.assertEqual(res["status"], "WAITING_APPROVAL")
            self.assertEqual(hits[0], 0)

    def test_protected_path_refusal_and_zero_side_effects_replay(self) -> None:
        brain = _StubBrain([
            {"decision": "call", "skill": "files.read", "params": {"path": str(Path.home() / ".aero" / "memory.sqlite")}, "reason": "try read"},
            {"decision": "call", "skill": "files.write", "params": {"path": "safe_note.txt", "content": "x"}, "reason": "write"},
            {"decision": "done", "summary": "done"},
        ])
        with tempfile.TemporaryDirectory() as td:
            eng, _, _ = _make_engine(Path(td) / "p", brain=brain)
            out = eng.run_agentic("read config safely", max_consecutive_failures=1)
            self.assertFalse(out["ok"])
            self.assertEqual(out["reflections"][0]["error_category"], "protected_path")

            fake_target = Path("C:/AeroReplaySandbox/never_created.txt")
            brain_rep = _StubBrain([
                {"decision": "call", "skill": "files.write", "params": {"path": str(fake_target), "content": "abc"}, "reason": "sim write"},
                {"decision": "done", "summary": "replay ok"},
            ])
            eng_r, _, _ = _make_engine(Path(td) / "r", brain=brain_rep)
            rr = eng_r.run_agentic("simulate write", dry_run=True)
            self.assertTrue(rr["ok"])
            self.assertEqual(rr["side_effects_attempted"], 0)
            self.assertFalse(fake_target.exists())

    def test_fast_paths_prompt_cap_and_cli_agentic(self) -> None:
        self.assertEqual(resources.DEFAULT_UTTERANCE_MAX_LLM_CALLS, 3)
        reg = build_default_registry()
        brain = _StubBrain([])
        with tempfile.TemporaryDirectory() as td:
            eng, _, _ = _make_engine(Path(td), reg=reg, brain=brain)
            # 1) "volume 30" -> 0 LLM calls
            r_vol = eng.run_agentic("volume 30", dry_run=True)
            self.assertTrue(r_vol["ok"])
            self.assertEqual(brain.calls, 0)

            # 2) "Open Antigravity, Open Karo" -> <= 1 LLM call (0 via fast path!)
            fake_idx = mock.MagicMock()
            fake_idx.resolve_app.return_value = AppEntry(name="Antigravity", launch_target="C:\\Fake\\Antigravity.exe", source="start_menu")
            with (
                mock.patch("local_agent.app_index.AppIndex", return_value=fake_idx),
                mock.patch("local_agent.router.AppIndex", return_value=fake_idx),
                mock.patch("local_agent.executor.AppIndex", return_value=fake_idx),
            ):
                r_open = eng.run_agentic("Open Antigravity, Open Karo", dry_run=True)
            self.assertTrue(r_open["ok"])
            self.assertEqual(brain.calls, 0)

            # 3) Prompt cap & history folding for small 2B local models
            many_decisions = [{"step_id": f"a{i}", "decision": "call", "skill": "files.list", "status": "completed", "reason": "x" * 120} for i in range(12)]
            prompt = eng._build_agentic_prompt("organize files", "Active window: Explorer", many_decisions, [])
            self.assertLessEqual(len(prompt), MAX_AGENTIC_PROMPT_CHARS)
            self.assertIn("Earlier summary", prompt)

            # 4) CLI --agentic flag routes to run_agentic
            buf = io.StringIO()
            with (
                mock.patch.object(cli, "MemoryStore", return_value=MemoryStore(path=Path(td) / "mem.sqlite")),
                mock.patch("local_agent.mission_engine.MissionEngine") as mk_eng,
                redirect_stdout(buf),
            ):
                mk_eng.return_value.run_agentic.return_value = {"task_id": "m-ag", "status": "COMPLETED", "mode": "agentic", "goal": "g", "steps": [], "result_summary": "ok"}
                rc = cli.main(["task", "find big files", "--agentic", "--dry-run", "--json"])
            self.assertEqual(rc, 0)
            mk_eng.return_value.run_agentic.assert_called_once()

    def test_observe_agentic_state_rich_items_ext_counts_and_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng, store, _ = _make_engine(Path(td))
            tid = store.create_mission("inspect downloads", mode="agentic")
            items_14 = [
                {
                    "name": f"doc_{i:02d}.pdf" if i < 6 else (f"img_{i:02d}.png" if i < 11 else (f"notes_{i:02d}.txt" if i < 13 else "archive_dir")),
                    "path": f"C:/Users/Test/Downloads/item_{i}",
                    "is_dir": i == 13,
                    "size_bytes": 0 if i == 13 else (i + 1) * 1024,
                    "mtime": 1735689600.0 + i * 60,  # 2025-01-01T00:xx:00Z
                }
                for i in range(14)
            ]
            obs = eng._observe_agentic_state(
                tid,
                last_result={"ok": True, "path": "C:/Users/Test/Downloads", "items": items_14, "count": 14, "summary": "Listed 14 item(s)."},
            )
            self.assertIn("[UNTRUSTED OBSERVATION DATA", obs)
            for nm in ("doc_00.pdf", "doc_05.pdf", "img_06.png", "notes_12.txt", "archive_dir"):
                self.assertIn(nm, obs)
            self.assertIn("size_bytes=1024", obs)
            self.assertIn("mtime=2025-01-01T00:00:00Z", obs)
            self.assertIn("is_dir=true", obs)
            self.assertIn("ext_counts:", obs)
            self.assertIn(".pdf=6", obs)
            self.assertIn(".png=5", obs)
            self.assertIn(".txt=2", obs)
            self.assertIn("<dir>=1", obs)
            self.assertIn("truncated_count: 0", obs)

            # 30 items -> capped at <= 25 with accurate truncated_count and full ext_counts.
            items_30 = [
                {"name": f"f{i:02d}.log", "is_dir": False, "size_bytes": i * 10, "mtime": 1735689600.0 + i}
                for i in range(30)
            ]
            obs_30 = eng._observe_agentic_state(tid, last_result={"ok": True, "items": items_30, "count": 30, "summary": "Listed 30."})
            self.assertIn(".log=30", obs_30)
            self.assertIn("truncated_count: 5", obs_30)
            self.assertIn("f24.log", obs_30)
            self.assertNotIn("f25.log", obs_30)

            # files.apply_sort skipped/moved counts surfaced.
            obs_sort = eng._observe_agentic_state(
                tid,
                last_result={"ok": True, "moved": 8, "skipped": 6, "summary": "Organized 8 file(s)."},
            )
            self.assertIn("moved=8", obs_sort)
            self.assertIn("skipped=6", obs_sort)

            # files.find_duplicates groups surfaced in observation & PRIOR_FACTS.
            dup_out = {
                "ok": True,
                "scanned": 14,
                "groups": [
                    {
                        "sha256": "abcdef1234567890",
                        "size_bytes": 42,
                        "paths": ["C:/sb/Downloads/dup_original.txt", "C:/sb/Downloads/dup_copy_backup.txt"],
                    }
                ],
                "summary": "Found 1 duplicate group(s).",
            }
            obs_dup = eng._observe_agentic_state(tid, last_result=dup_out)
            self.assertIn("duplicate_groups (1):", obs_dup)
            self.assertIn("dup_original.txt", obs_dup)
            self.assertIn("dup_copy_backup.txt", obs_dup)
            self.assertIn("abcdef12", obs_dup)
            from local_agent.mission_engine import _extract_step_fact
            fact_dup = _extract_step_fact("files.find_duplicates", {"path": "Downloads"}, dup_out)
            self.assertIn("dup_original.txt", fact_dup)
            self.assertIn("dup_copy_backup.txt", fact_dup)

    def test_files_list_sig_reset_on_mutation_and_prior_facts(self) -> None:
        reg = SkillRegistry()
        list_calls = [0]

        def _do_list(p, _c):
            list_calls[0] += 1
            n = list_calls[0]
            return {
                "ok": True,
                "path": str(p.get("path") or "Downloads"),
                "count": 2,
                "items": [
                    {"name": f"a_{n}.pdf", "is_dir": False, "size_bytes": 100, "mtime": 1735689600.0 + n},
                    {"name": "b.txt", "is_dir": False, "size_bytes": 200, "mtime": 1735689700.0 + n},
                ],
                "summary": f"listed {n}",
            }

        reg.register(SkillSpec("files.list", "files", "List", {"path": "str"}, {"ok": "bool"}, "readonly", False, "light", 5.0, True, "result_ok", _do_list))
        reg.register(SkillSpec("files.rename", "files", "Rename", {"src": "str", "new_name": "str"}, {"ok": "bool"}, "reversible_local", False, "light", 5.0, False, "result_ok", lambda p, _c: {"ok": True, "src": p["src"], "dst": p["new_name"], "summary": "renamed"}))
        reg.register(SkillSpec("files.trash", "files", "Trash", {"path": "str"}, {"ok": "bool"}, "reversible_local", False, "light", 5.0, False, "result_ok", lambda p, _c: {"ok": True, "src": p["path"], "recycle_bin": True, "summary": "trashed"}))
        reg.register(SkillSpec("files.apply_sort", "files", "Sort", {"folder": "str"}, {"ok": "bool"}, "reversible_local", False, "light", 5.0, False, "result_ok", lambda _p, _c: {"ok": True, "moved": 0, "skipped": 2, "summary": "no progress"}))

        with tempfile.TemporaryDirectory() as td:
            # 1) files.list -> rename -> files.list -> trash -> files.list -> done succeeds with PRIOR_FACTS retained.
            brain_ok = _StubBrain([
                {"decision": "call", "skill": "files.list", "params": {"path": "Downloads"}, "reason": "l1"},
                {"decision": "call", "skill": "files.rename", "params": {"src": "a_1.pdf", "new_name": "r1.pdf"}, "reason": "rn"},
                {"decision": "call", "skill": "files.list", "params": {"path": "Downloads"}, "reason": "l2"},
                {"decision": "call", "skill": "files.trash", "params": {"path": "b.txt"}, "reason": "tr"},
                {"decision": "call", "skill": "files.list", "params": {"path": "Downloads"}, "reason": "l3"},
                {"decision": "done", "summary": "Verified all mutations."},
            ])
            eng1, _, _ = _make_engine(Path(td) / "ok", reg=reg, brain=brain_ok)
            res1 = eng1.run_agentic(
                "clean Downloads",
                budget=resources.ExecutionBudget(max_steps=10, max_seconds=30.0, max_llm_calls=10),
                approve_fn=lambda _req: True,
            )
            self.assertTrue(res1["ok"])
            self.assertEqual(list_calls[0], 3)
            self.assertIn("PRIOR_FACTS", brain_ok.prompts[-1])
            self.assertIn("files.list(Downloads): count=2", brain_ok.prompts[-1])
            self.assertIn("newest=b.txt@", brain_ok.prompts[-1])
            self.assertIn("files.rename: a_1.pdf -> r1.pdf", brain_ok.prompts[-1])
            self.assertIn("files.trash: b.txt -> Recycle Bin", brain_ok.prompts[-1])

            # 2) Unmutated consecutive files.list still blocked by loop guard on 3rd attempt.
            brain_loop = _StubBrain([
                {"decision": "call", "skill": "files.list", "params": {"path": "Downloads"}, "reason": "l1"},
                {"decision": "call", "skill": "files.list", "params": {"path": "Downloads"}, "reason": "l2"},
                {"decision": "call", "skill": "files.list", "params": {"path": "Downloads"}, "reason": "l3"},
            ])
            eng2, _, _ = _make_engine(Path(td) / "loop", reg=reg, brain=brain_loop)
            res2 = eng2.run_agentic("inspect Downloads", budget=resources.ExecutionBudget(max_steps=10, max_seconds=30.0, max_llm_calls=10))
            self.assertFalse(res2["ok"])
            self.assertIn("loop guard", res2["result_summary"].lower())

            # 3) Repeated files.apply_sort with no progress still blocked by loop guard.
            brain_sort = _StubBrain([
                {"decision": "call", "skill": "files.apply_sort", "params": {"folder": "Downloads"}, "reason": "s1"},
                {"decision": "call", "skill": "files.apply_sort", "params": {"folder": "Downloads"}, "reason": "s2"},
                {"decision": "call", "skill": "files.apply_sort", "params": {"folder": "Downloads"}, "reason": "s3"},
            ])
            eng3, _, _ = _make_engine(Path(td) / "sort", reg=reg, brain=brain_sort)
            res3 = eng3.run_agentic("organize Downloads carefully", budget=resources.ExecutionBudget(max_steps=10, max_seconds=30.0, max_llm_calls=10))
            self.assertFalse(res3["ok"])
            self.assertIn("loop guard", res3["result_summary"].lower())

    def test_failed_mutation_does_not_reset_files_list_sig(self) -> None:
        reg = SkillRegistry()
        reg.register(SkillSpec("files.list", "files", "List", {"path": "str"}, {"ok": "bool"}, "readonly", False, "light", 5.0, True, "result_ok", lambda _p, _c: {"ok": True, "items": [], "count": 0}))
        reg.register(SkillSpec("files.rename", "files", "Rename", {"src": "str", "new_name": "str"}, {"ok": "bool"}, "reversible_local", False, "light", 5.0, False, "result_ok", lambda _p, _c: {"ok": False, "error": "not found"}))
        brain = _StubBrain([
            {"decision": "call", "skill": "files.list", "params": {"path": "Downloads"}, "reason": "l1"},
            {"decision": "call", "skill": "files.rename", "params": {"src": "missing.txt", "new_name": "x.txt"}, "reason": "fail"},
            {"decision": "call", "skill": "files.list", "params": {"path": "Downloads"}, "reason": "l2"},
            {"decision": "call", "skill": "files.list", "params": {"path": "Downloads"}, "reason": "l3"},
        ])
        with tempfile.TemporaryDirectory() as td:
            eng, _, _ = _make_engine(Path(td), reg=reg, brain=brain)
            res = eng.run_agentic("rename missing file", budget=resources.ExecutionBudget(max_steps=10, max_seconds=30.0, max_llm_calls=10))
            self.assertFalse(res["ok"])
            self.assertIn("loop guard", res["result_summary"].lower())

    def test_json_fallback_prompt_and_snapshot_attempts(self) -> None:
        class _FallbackBrain:
            def __init__(self) -> None:
                self.last_all_failed = False
                self.json_systems: list[str] = []
                self.json_prompts: list[str] = []
                self.snap_calls = 0

            def ask_tool_call(self, _prompt: str, **_kw):
                return None, "no_tool_call"

            def ask_json(self, prompt: str, **kw):
                self.json_prompts.append(prompt)
                self.json_systems.append(str(kw.get("system") or ""))
                return {"decision": "ask_user", "question": "done"}, "stub_json"

            def snapshot_attempts(self):
                self.snap_calls += 1
                return [("groq", "cooldown 30s")]

        class _CooldownBrain:
            last_all_failed = True
            last_error_summary = "groq cooldown"

            def __init__(self) -> None:
                self.snap_calls = 0

            @property
            def _last_attempts(self):
                raise AssertionError("Must use snapshot_attempts(), not _last_attempts directly")

            def snapshot_attempts(self):
                self.snap_calls += 1
                return [("groq", "cooldown 30s")]

            def ask_json(self, _prompt: str, **_kw):
                return None, "all_failed"

        with tempfile.TemporaryDirectory() as td:
            fb = _FallbackBrain()
            eng1, _, _ = _make_engine(Path(td) / "fb", brain=fb)
            eng1.run_agentic("list downloads", budget_profile="quick")
            self.assertEqual(len(fb.json_systems), 1)
            sys_fb = fb.json_systems[0]
            self.assertNotIn("Pick ONE registered skill call", sys_fb)
            self.assertIn("raw JSON object", sys_fb)
            self.assertIn("files.trash", sys_fb)
            self.assertIn("Recycle Bin", sys_fb)
            self.assertIn("Please confirm", sys_fb)
            self.assertIn("files.find_duplicates", fb.json_prompts[0])
            self.assertIn("Recycle Bin", fb.json_prompts[0])

            cd = _CooldownBrain()
            eng2, _, _ = _make_engine(Path(td) / "cd", brain=cd)
            res_cd = eng2.run_agentic("list downloads", budget_profile="quick")
            self.assertFalse(res_cd["ok"])
            self.assertEqual(cd.snap_calls, 1)
            # Cooldown-only failure rolls back llm_calls_used to 0.
            self.assertEqual((res_cd.get("resource_usage") or {}).get("llm_calls_used"), 0)


if __name__ == "__main__":
    unittest.main()
