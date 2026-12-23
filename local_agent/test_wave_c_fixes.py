"""Regression tests for Wave C deterministic files.* pre-plans and planner env_context fix."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_agent import planner
from local_agent.artifact_store import ArtifactStore
from local_agent.mission_engine import MissionEngine, _build_files_preplan
from local_agent.skill_registry import SkillRegistry, SkillSpec, build_default_registry
from local_agent.task_state import TaskStateStore


class _ExplodingBrain:
    def ask_tool_call(self, *_a, **_kw):
        raise AssertionError("LLM must not be called when deterministic pre-plan succeeds")

    def ask_json(self, *_a, **_kw):
        raise AssertionError("LLM must not be called when deterministic pre-plan succeeds")


class TestWaveCFilesPreplans(unittest.TestCase):
    def test_preplan_patterns_and_bailouts(self) -> None:
        self.assertEqual(_build_files_preplan("Sort Downloads into subfolders by file type"), [("files.apply_sort", {"folder": "downloads"}, "Sort downloads by file type")])
        self.assertEqual(_build_files_preplan("List the 3 largest files in Downloads")[0][1], {"path": "Downloads", "top_n": 3})  # type: ignore[index]
        self.assertEqual(_build_files_preplan("Find duplicate files in Downloads and report them, do not delete anything")[0][0], "files.find_duplicates")  # type: ignore[index]
        self.assertEqual(_build_files_preplan("Zip Documents/Reports to Documents/reports.zip")[0][1], {"src": "Documents/Reports", "dst": "Documents/reports.zip"})  # type: ignore[index]
        self.assertEqual(_build_files_preplan("Unzip archive.zip into Downloads/extracted")[0][1], {"src": "archive.zip", "dst": "Downloads/extracted"})  # type: ignore[index]
        mk = _build_files_preplan("Create folders Projects/Alpha/src and Projects/Alpha/docs")
        self.assertEqual(len(mk or []), 2)
        # Bailouts: compound/external/vague (no folder) go to normal LLM planner.
        self.assertIsNone(_build_files_preplan("Sort Downloads then email summary"))
        self.assertIsNone(_build_files_preplan("Find the 2 largest files without deleting anything"))
        self.assertIsNone(_build_files_preplan("Delete all .tmp files in Downloads"))

    def test_run_agentic_executes_preplan_with_zero_llm_calls_and_reports_facts(self) -> None:
        reg = SkillRegistry()
        created_dirs: list[str] = []

        def _mkdir(p, _c):
            created_dirs.append(p["path"])
            return {"ok": True, "path": p["path"], "summary": f"created {p['path']}"}

        reg.register(SkillSpec("files.mkdir", "files", "mkdir", {"path": "path"}, {"path": "str"}, "reversible_local", False, "light", 5.0, True, "result_ok", _mkdir, ("path",)))
        reg.register(
            SkillSpec(
                "files.find_largest",
                "files",
                "largest",
                {"path": "path", "top_n": "int"},
                {"items": "list"},
                "readonly",
                False,
                "light",
                5.0,
                True,
                "result_ok",
                lambda _p, _c: {"ok": True, "count": 3, "items": [{"name": "a.mp4"}, {"name": "b.pdf"}, {"name": "c.jpg"}]},
            )
        )
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "m.sqlite"
            eng = MissionEngine(store=TaskStateStore(path=db), registry=reg, artifact_store=ArtifactStore(db_path=db, artifacts_dir=Path(td) / "a"), brain=_ExplodingBrain())
            with mock.patch("local_agent.screen_find.get_foreground_title", return_value="Shell"):
                r1 = eng.run_agentic("Create folders Projects/Alpha/src and Projects/Alpha/docs")
                r2 = eng.run_agentic("List the 3 largest files in Downloads")
            self.assertTrue(r1["ok"], r1)
            self.assertEqual(created_dirs, ["Projects/Alpha/src", "Projects/Alpha/docs"])
            self.assertEqual(r1["resource_usage"]["llm_calls_used"], 0)
            self.assertTrue(r2["ok"], r2)
            self.assertIn("a.mp4", r2["result_summary"])
            self.assertIn("b.pdf", r2["result_summary"])
            self.assertIn("c.jpg", r2["result_summary"])
            self.assertEqual(r2["resource_usage"]["llm_calls_used"], 0)

    def test_preplan_still_enforces_approval_gate(self) -> None:
        reg = SkillRegistry()
        called = [0]

        def _zip(_p, _c):
            called[0] += 1
            return {"ok": True, "path": "out.zip"}

        # Escalate permission tier to confirm pre-plan never bypasses approval.
        reg.register(SkillSpec("files.zip", "files", "zip", {"src": "path", "dst": "path"}, {"path": "str"}, "financial_destructive", False, "light", 5.0, False, "result_ok", _zip, ("src", "dst")))
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "m.sqlite"
            eng = MissionEngine(store=TaskStateStore(path=db), registry=reg, artifact_store=ArtifactStore(db_path=db, artifacts_dir=Path(td) / "a"), brain=_ExplodingBrain())
            with mock.patch("local_agent.screen_find.get_foreground_title", return_value="Shell"):
                res = eng.run_agentic("Zip Documents/Reports to Documents/reports.zip")
            self.assertEqual(res["status"], "WAITING_APPROVAL")
            self.assertEqual(called[0], 0)

    def test_fast_plan_includes_env_context(self) -> None:
        seen: list[str] = []

        class _Br:
            def ask_json(self, prompt: str, **_kw):
                seen.append(prompt)
                return {"goal": "list", "steps": [{"id": "s1", "title": "List", "action": "files.list", "params": {"path": "downloads"}}]}, "stub"

        planner.create_plan("list files in downloads", brain=_Br(), registry=build_default_registry())
        self.assertTrue(seen)
        self.assertIn("Environment:", seen[0])


if __name__ == "__main__":
    unittest.main()
