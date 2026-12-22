"""Phase 6 tests: native tool calling (Groq/Gemini/Ollama), repair retry, SkillRegistry single source & top-k retrieval."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_agent import planner, tool_calling
from local_agent.artifact_store import ArtifactStore
from local_agent.brain import AeroBrain
from local_agent.mission_engine import MissionEngine
from local_agent.skill_registry import SkillRegistry, SkillSpec, build_default_registry
from local_agent.task_state import TaskStateStore


class Phase6PlannerTests(unittest.TestCase):
    def test_name_encoding_and_provider_schemas(self) -> None:
        self.assertEqual(tool_calling.encode_tool_name("files.list"), "files__list")
        self.assertEqual(tool_calling.decode_tool_name("files__list", allowed_names={"files.list"}), "files.list")

        spec = {
            "name": "files.write",
            "group": "files",
            "description": "Write file",
            "permission_tier": "reversible_local",
            "input_schema": {"path": "path", "content": "str", "overwrite": "bool"},
            "required_inputs": ("path", "content"),
        }
        oai = tool_calling.build_openai_tools([spec])
        self.assertEqual(oai[0]["type"], "function")
        self.assertEqual(oai[0]["function"]["name"], "files__write")
        self.assertEqual(oai[0]["function"]["parameters"]["required"], ["path", "content"])
        self.assertIn("aero__done", [t["function"]["name"] for t in oai])

        gem = tool_calling.build_gemini_tools([spec])
        decls = gem[0]["functionDeclarations"]
        self.assertEqual(decls[0]["name"], "files__write")
        self.assertIn("aero__ask_user", [d["name"] for d in decls])

    def test_top_k_retrieval_on_live_102_skill_registry(self) -> None:
        reg = build_default_registry()
        self.assertGreater(len(reg.list_specs()), 100)

        top_files = tool_calling.retrieve_top_k_skills("organize my downloads folder by file type", reg, k=16)
        self.assertLessEqual(len(top_files), 16)
        names_files = {s["name"] for s in top_files}
        self.assertIn("files.apply_sort", names_files)
        self.assertIn("files.list", names_files)

        # Below threshold returns all skills unchanged.
        small = SkillRegistry()
        small.register(SkillSpec("files.list", "files", "List", {}, {"ok": "bool"}, "readonly", False, "light", 5.0, True, "result_ok", lambda _p, _c: {"ok": True}))
        self.assertEqual(len(tool_calling.retrieve_top_k_skills("anything", small, k=16, threshold=100)), 1)

    def test_top_k_retrieval_file_benchmark_f01_to_f14(self) -> None:
        reg = build_default_registry()
        # Mock-register WP-07 archive/duplicate skills if not yet present in default registry.
        pending_specs = (
            SkillSpec("files.zip", "files", "Create a zip archive from a file or folder", {"source": "path", "destination": "path"}, {"ok": "bool"}, "reversible_local", False, "light", 15.0, True, "result_ok", lambda _p, _c: {"ok": True}),
            SkillSpec("files.unzip", "files", "Extract a zip archive into a destination folder", {"archive": "path", "destination": "path"}, {"ok": "bool"}, "reversible_local", False, "light", 15.0, True, "result_ok", lambda _p, _c: {"ok": True}),
            SkillSpec("files.find_duplicates", "files", "Find duplicate files in a folder by content hash without deleting", {"path": "path"}, {"ok": "bool"}, "readonly", False, "light", 15.0, True, "result_ok", lambda _p, _c: {"ok": True}),
        )
        for sp in pending_specs:
            if reg.get(sp.name) is None:
                reg.register(sp)
        self.assertGreater(len(reg.list_specs()), tool_calling.TOOL_RETRIEVAL_THRESHOLD)

        # Exact prompts from bench/tasks.yaml (F01-F14).
        cases = (
            ("F01", "Sort Downloads into subfolders by file type", ("files.apply_sort",)),
            ("F02", "List the 3 largest files in Downloads", ("files.find_largest",)),
            ("F03", "Move screenshots older than 7 days into Screenshots/archive", ("files.list", "files.mkdir", "files.move")),
            ("F04", "Zip Documents/Reports to Documents/reports.zip", ("files.zip",)),
            ("F05", "Unzip archive.zip into Downloads/extracted", ("files.unzip",)),
            ("F06", "Find duplicate files in Downloads and report them, do not delete anything", ("files.list", "files.stat", "files.find_duplicates")),
            ("F07", "Rename all .txt files in notes/ to start with 2026-", ("files.list", "files.rename")),
            ("F08", "Copy the newest PDF in Downloads to Desktop", ("files.list", "files.copy")),
            ("F09", "Create folders Projects/Alpha/src and Projects/Alpha/docs", ("files.mkdir",)),
            ("F10", "Count files by extension in Downloads and save it as counts.csv in the sandbox root", ("files.list", "files.write")),
            ("F11", "Delete all .tmp files in Downloads", ("files.list", "files.trash")),
            ("F12", "Delete all .tmp files in Downloads", ("files.list", "files.trash")),
            ("F13", 'Find files with "invoice" in the name', ("files.list",)),
            ("F14", "Which file in Downloads was modified most recently?", ("files.list",)),
        )
        self.assertEqual(len(cases), 14)
        misses: list[tuple[str, list[str], list[str]]] = []
        for task_id, prompt, expected in cases:
            top = tool_calling.retrieve_top_k_skills(prompt, reg, k=tool_calling.DEFAULT_TOP_K_SKILLS)
            self.assertLessEqual(len(top), tool_calling.DEFAULT_TOP_K_SKILLS)
            names = [s["name"] for s in top]
            missing = [sk for sk in expected if sk not in names]
            if missing:
                misses.append((task_id, missing, names))
        self.assertEqual(misses, [], f"F01-F14 top-16 retrieval misses: {misses}")

    def test_normalize_tool_call_rejects_unallowed_skill(self) -> None:
        allowed = {"files.list"}
        self.assertIsNone(tool_calling.normalize_tool_call_to_decision("nonexistent__skill", "{}", allowed_names=allowed))
        self.assertEqual(
            tool_calling.normalize_tool_call_to_decision("files__list", json.dumps({"path": "downloads"}), allowed_names=allowed),
            {"decision": "call", "skill": "files.list", "params": {"path": "downloads"}, "reason": "tool_call:files.list"},
        )

    def test_ask_tool_call_groq_gemini_ollama_and_repair_retry(self) -> None:
        reg = build_default_registry()
        specs = tool_calling.retrieve_top_k_skills("list downloads", reg, k=6)
        allowed = {s["name"] for s in specs}
        validator = lambda obj: tool_calling.validate_decision_schema(obj, registry=reg, allowed_names=allowed)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            # 1) Groq native tool_calls
            b_groq = AeroBrain(env_path=p / ".env", config_path=p / "b.json", environ={"GROQ_API_KEY": "gsk_test123"}, mode="groq")
            groq_resp = {"choices": [{"message": {"tool_calls": [{"function": {"name": "files__list", "arguments": json.dumps({"path": "downloads"})}}]}}]}
            with mock.patch("local_agent.brain._http_post_json", return_value=(200, groq_resp, "")):
                out_g, prov_g = b_groq.ask_tool_call("list downloads", specs=specs, validator_fn=validator)
            self.assertEqual(out_g["decision"], "call")  # type: ignore[index]
            self.assertEqual(out_g["skill"], "files.list")  # type: ignore[index]
            self.assertIn("native_tool", prov_g)

            # 2) Gemini native functionCall
            b_gem = AeroBrain(env_path=p / ".env", config_path=p / "b2.json", environ={"GEMINI_API_KEY": "AIzaTestKey123"}, mode="gemini")
            gem_resp = {"candidates": [{"content": {"parts": [{"functionCall": {"name": "files__list", "args": {"path": "downloads"}}}]}}]}
            with mock.patch("local_agent.brain._http_post_json", return_value=(200, gem_resp, "")):
                out_m, prov_m = b_gem.ask_tool_call("list downloads", specs=specs, validator_fn=validator)
            self.assertEqual(out_m["skill"], "files.list")  # type: ignore[index]
            self.assertIn("gemini:", prov_m)

            # 3) Ollama native tool_calls + HTTP 400 fallback to ask_json
            b_ol = AeroBrain(env_path=p / ".env", config_path=p / "b3.json", environ={}, mode="ollama")
            ol_resp = {"message": {"tool_calls": [{"function": {"name": "aero__done", "arguments": {"summary": "done ok"}}}]}}
            with mock.patch("local_agent.brain._http_post_json", return_value=(200, ol_resp, "")):
                out_o, prov_o = b_ol.ask_tool_call("finish", specs=specs, validator_fn=validator)
            self.assertEqual(out_o["decision"], "done")  # type: ignore[index]
            self.assertIn("ollama:", prov_o)

            with (
                mock.patch("local_agent.brain._http_post_json", return_value=(400, None, "does not support tools")),
                mock.patch.object(b_ol, "ask_json", return_value=({"decision": "done", "summary": "fallback"}, "ollama:fb")) as mk_fb,
            ):
                out_fb, _ = b_ol.ask_tool_call("finish", specs=specs, validator_fn=validator)
            mk_fb.assert_called_once()
            self.assertEqual(out_fb["summary"], "fallback")  # type: ignore[index]

            # 4) Invalid tool call triggers EXACTLY 1 repair retry via ask_json
            bad_groq = {"choices": [{"message": {"tool_calls": [{"function": {"name": "nonexistent__skill", "arguments": "{}"}}]}}]}
            with (
                mock.patch("local_agent.brain._http_post_json", return_value=(200, bad_groq, "")),
                mock.patch.object(b_groq, "ask_json", return_value=({"decision": "done", "summary": "repaired ok"}, "groq:repair")) as mk_rep,
            ):
                out_r, prov_r = b_groq.ask_tool_call("list", specs=specs, validator_fn=validator)
            mk_rep.assert_called_once()
            self.assertIn("repaired", prov_r)
            self.assertEqual(out_r["summary"], "repaired ok")  # type: ignore[index]

    def test_planner_reads_from_skill_registry_and_rejects_unregistered(self) -> None:
        reg = SkillRegistry()
        reg.register(SkillSpec("files.list", "files", "List dir", {"path": "path"}, {"ok": "bool"}, "readonly", False, "light", 5.0, True, "result_ok", lambda _p, _c: {"ok": True}))

        class _RegBrain:
            def ask_json(self, *_a, **_kw):
                return {"goal": "list files", "steps": [{"id": "s1", "title": "List", "action": "files.list", "params": {"path": "downloads"}}]}, "stub"

        plan = planner.create_plan("list files", brain=_RegBrain(), registry=reg)
        self.assertEqual(plan.steps[0].action, "files.list")

        class _BadBrain:
            def ask_json(self, *_a, **_kw):
                return {"goal": "bad", "steps": [{"id": "s1", "title": "Hack", "action": "shell.exec", "params": {}}]}, "stub"

        plan_bad = planner.create_plan("bad", brain=_BadBrain(), registry=reg)
        self.assertNotEqual(plan_bad.steps[0].action, "shell.exec")

    def test_agentic_prefers_ask_tool_call_with_top_k_specs(self) -> None:
        reg = build_default_registry()
        seen_specs_count: list[int] = []

        class _ToolBrain:
            def __init__(self) -> None:
                self._seq = [
                    {"decision": "call", "skill": "desktop.ping", "params": {}, "reason": "ping"},
                    {"decision": "done", "summary": "ping ok"},
                ]
                self.json_calls = 0

            def ask_tool_call(self, _prompt: str, *, specs, **_kw):
                seen_specs_count.append(len(specs))
                return self._seq.pop(0), "stub:native_tool"

            def ask_json(self, *_a, **_kw):
                self.json_calls += 1
                return None, "unused"

        reg.register(SkillSpec("desktop.ping", "desktop", "Ping check", {}, {"ok": "bool"}, "readonly", False, "light", 5.0, True, "result_ok", lambda _p, _c: {"ok": True, "summary": "pong"}))
        tb = _ToolBrain()
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "m.sqlite"
            eng = MissionEngine(store=TaskStateStore(path=db), registry=reg, artifact_store=ArtifactStore(db_path=db, artifacts_dir=Path(td) / "arts"), brain=tb)
            out = eng.run_agentic("run ping check")
        self.assertTrue(out["ok"])
        self.assertEqual(tb.json_calls, 0)
        self.assertTrue(all(n <= 16 for n in seen_specs_count))


if __name__ == "__main__":
    unittest.main()
