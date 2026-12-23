"""Regression tests for Wave B multilingual skill recall, slim tool prompts, instant grammar, loanwords, and schema drift."""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_agent import instant_grammar, router_clarify, runner_stt, tool_calling
from local_agent.artifact_store import ArtifactStore
from local_agent.brain import AeroBrain
from local_agent.intent_schema import ALLOWED_LLM_TOOLS
from local_agent.memory import MemoryStore
from local_agent.mission_engine import MissionEngine
from local_agent.models import AppEntry
from local_agent.router import IntentRouter
from local_agent.skill_registry import SkillRegistry, SkillSpec, build_default_registry
from local_agent.task_state import TaskStateStore


class _FakeApps:
    def __init__(self) -> None:
        self.entries = {
            "chrome": AppEntry("Google Chrome", "chrome.exe", "path"),
            "notepad": AppEntry("Notepad", "notepad.exe", "path"),
            "calculator": AppEntry("Calculator", "calc.exe", "path"),
            "spotify": AppEntry("Spotify", "spotify.exe", "path"),
            "vlc": AppEntry("VLC", "vlc.exe", "path"),
        }

    def resolve_app(self, name: str):
        return self.entries.get((name or "").strip().lower())

    def resolve_url(self, _raw: str):
        return None

    def resolve_folder(self, _raw: str, **_kw):
        return None

    def canonical_browser(self, name: str):
        return "chrome" if "chrome" in (name or "").lower() else None


class TestWaveBMultilingualRetrievalAndSchemas(unittest.TestCase):
    def test_26_prompt_multilingual_recall_at_k10_and_k16(self) -> None:
        reg = build_default_registry()
        cases = [
            ("EN", "Sort Downloads into subfolders by file type", "files.apply_sort"),
            ("EN", "List the 3 largest files in Downloads", "files.find_largest"),
            ("EN", "Zip Documents/Reports to Documents/reports.zip", "files.zip"),
            ("EN", "Unzip archive.zip into Downloads/extracted", "files.unzip"),
            ("EN", "Find duplicate files in Downloads", "files.find_duplicates"),
            ("EN", "Create folders Projects/Alpha/src and docs", "files.mkdir"),
            ("EN", "Delete all .tmp files in Downloads", "files.trash"),
            ("EN", "Open Google Chrome", "desktop.open_app"),
            ("EN", "Set volume to 30 percent", "desktop.volume"),
            ("EN", "Turn screen brightness down", "desktop.brightness"),
            ("EN", "Read clipboard text", "desktop.clipboard_read"),
            ("EN", "Find python jobs on LinkedIn", "jobs.search"),
            ("EN", "Inspect git status in repo", "git.inspect"),
            ("EN", "Read a file", "files.read"),
            ("HI_ROM", "aawaz kam karo", "desktop.volume"),
            ("HI_ROM", "Projects/Alpha/src aur docs folder banao", "files.mkdir"),
            ("HI_ROM", "Downloads sort karo", "files.apply_sort"),
            ("HI_ROM", "sabse badi 3 file dikhao", "files.find_largest"),
            ("HI_ROM", "duplicate files dhoondho", "files.find_duplicates"),
            ("HI_ROM", "chrome kholo", "desktop.open_app"),
            ("HI_ROM", "brightness kam karo", "desktop.brightness"),
            ("HI_ROM", "file delete karo", "files.trash"),
            ("HI_ROM", "reports folder zip karo", "files.zip"),
            ("HI_DEV", "डाउनलोड फ़ोल्डर सॉर्ट करो", "files.apply_sort"),
            ("HI_DEV", "सबसे बड़ी 3 फाइल दिखाओ", "files.find_largest"),
            ("HI_DEV", "आवाज़ कम करो", "desktop.volume"),
        ]
        for k in (10, 16):
            misses = []
            for lang, q, exp in cases:
                names = [s["name"] for s in tool_calling.retrieve_top_k_skills(q, reg, k=k)]
                if exp not in names:
                    misses.append((lang, q, exp))
            self.assertEqual(misses, [], f"k={k} misses: {misses}")
        # Standalone "बड़ी फाइल" (without "सबसे") still hits files.find_largest.
        self.assertIn("files.find_largest", [s["name"] for s in tool_calling.retrieve_top_k_skills("बड़ी फाइल", reg, k=10)])

    def test_all_files_and_desktop_param_skills_have_descriptions(self) -> None:
        reg = build_default_registry()
        missing = [
            s["name"]
            for s in reg.list_specs()
            if s["name"].startswith(("files.", "desktop.")) and s.get("input_schema") and not s.get("param_descriptions")
        ]
        self.assertEqual(missing, [])

    def test_mission_engine_retrieves_once_and_omits_duplicate_skills_for_native_tools(self) -> None:
        reg = SkillRegistry()
        reg.register(SkillSpec("desktop.ping", "desktop", "Ping", {}, {"ok": "bool"}, "readonly", False, "light", 5.0, True, "result_ok", lambda _p, _c: {"ok": True, "summary": "pong"}))

        class _NativeBrain:
            def __init__(self) -> None:
                self.prompts: list[str] = []
                self.specs_seen: list[int] = []
                self.calls = 0
                self.last_all_failed = False

            def ask_tool_call(self, prompt: str, *, specs=None, **_kw):
                self.prompts.append(prompt)
                self.specs_seen.append(len(specs or []))
                self.calls += 1
                if self.calls == 1:
                    return {"decision": "call", "skill": "desktop.ping", "params": {}, "reason": "ok"}, "stub:native_tool"
                return {"decision": "done", "summary": "done"}, "stub:native_tool"

            def ask_json(self, _prompt: str, **_kw):
                raise AssertionError("ask_json fallback should not fire when native tool succeeds")

        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "m.sqlite"
            store = TaskStateStore(path=db)
            arts = ArtifactStore(db_path=db, artifacts_dir=Path(td) / "arts")
            br = _NativeBrain()
            eng = MissionEngine(store=store, registry=reg, artifact_store=arts, brain=br)
            with (
                mock.patch("local_agent.tool_calling.retrieve_top_k_skills", wraps=tool_calling.retrieve_top_k_skills) as mk_ret,
                mock.patch("local_agent.screen_find.get_foreground_title", return_value="Shell"),
            ):
                res = eng.run_agentic("ping desktop", budget_profile="quick")
            self.assertTrue(res["ok"])
            self.assertEqual(mk_ret.call_count, br.calls)
            for p in br.prompts:
                self.assertNotIn("Available skills:", p)
                self.assertNotIn("Return strict JSON matching ONE of:", p)


class TestWaveBFastRoutingSttAndSchemaDrift(unittest.TestCase):
    def test_instant_grammar_new_commands_and_devanagari_apps(self) -> None:
        apps = _FakeApps()
        cases = [
            ("क्रोम खोलो", "open_app", "Google Chrome"),
            ("नोटपैड खोलो", "open_app", "Notepad"),
            ("brightness up", "brightness", "up"),
            ("brightness kam karo", "brightness", "down"),
            ("what time is it", "system_info", "time"),
            ("battery status", "system_info", "battery"),
            ("date", "system_info", "date"),
            ("pause", "media_key", "play_pause"),
            ("next track", "media_key", "next"),
            ("show desktop", "hotkey", "cmd+d"),
            ("copy karo", "hotkey", "control+c"),
            ("paste", "hotkey", "control+v"),
            ("save karo", "hotkey", "control+s"),
            ("lock screen", "control", "lock"),
        ]
        for txt, want_k, want_t in cases:
            with self.subTest(text=txt):
                out = instant_grammar.match_instant_grammar(txt, app_index=apps)
                self.assertIsNotNone(out)
                assert out is not None
                self.assertEqual((out[0].kind, out[0].target), (want_k, want_t))

    def test_route_with_llm_hits_instant_grammar_without_llm_or_normalize(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            br = AeroBrain(env_path=Path(td) / ".env", config_path=Path(td) / "brain.json", environ={}, mode="ollama")
            r = IntentRouter(app_index=_FakeApps(), memory=MemoryStore(Path(td) / "mem.sqlite"), brain=br)
            with (
                mock.patch.object(r, "_ollama_classify", side_effect=AssertionError("must not call LLM")),
                mock.patch("local_agent.router.normalize_spoken", side_effect=AssertionError("must skip normalize_spoken")),
            ):
                out = r.route_with_llm("आवाज़ कम करो")
            self.assertEqual(len(out), 1)
            self.assertEqual((out[0].kind, out[0].target), ("volume", "down"))

    def test_has_foreign_script_allows_loanwords_but_catches_real_leaks(self) -> None:
        self.assertFalse(runner_stt.HybridSTT._has_foreign_script("mera résumé email draft karo"))
        self.assertFalse(runner_stt.HybridSTT._has_foreign_script("café near me"))
        self.assertFalse(runner_stt.HybridSTT._has_foreign_script("naïve approach"))
        self.assertTrue(runner_stt.HybridSTT._has_foreign_script("A to je to mnou benátil Kuperman."))
        self.assertTrue(runner_stt.HybridSTT._has_foreign_script("И apoi di kognina."))

    def test_intent_schema_no_new_drift_for_llm_system_prompt(self) -> None:
        import inspect

        r_stub = IntentRouter.__new__(IntentRouter)
        sys_txt = r_stub._llm_system_prompt()
        m = re.search(r"Allowed actions ONLY:\s*([^.]+)\.", sys_txt)
        self.assertIsNotNone(m)
        prompt_tools = {tok.strip() for tok in m.group(1).split(",") if tok.strip()}  # type: ignore[union-attr]
        res_src = inspect.getsource(IntentRouter._resolve_single_llm_pick)
        coe_src = inspect.getsource(router_clarify._coerce_plan_step)
        # Every tool advertised in _llm_system_prompt must exist in ALLOWED_LLM_TOOLS and _resolve_single_llm_pick.
        for tool in sorted(prompt_tools):
            if tool == "none":
                continue
            self.assertIn(tool, ALLOWED_LLM_TOOLS, f"{tool} in system prompt missing from ALLOWED_LLM_TOOLS")
            self.assertRegex(res_src, rf'tool == "{re.escape(tool)}"', f"{tool} missing from _resolve_single_llm_pick")
        # take_screenshot specifically must also be handled in _coerce_plan_step.
        self.assertIn('"take_screenshot"', coe_src)
        # Freeze the current 17 deterministic-only tools that are allow_in_llm=True in intent_schema but excluded from prompt.
        known_det_only = {
            "app_action", "calendar_op", "dev_open_error", "dev_project", "dev_status",
            "email_draft", "file_ops", "job_prefill", "job_search", "job_workflow",
            "local_media_control", "mission_op", "news", "office_ops", "resume_media",
            "schedule", "site_search",
        }
        unprompted = (set(ALLOWED_LLM_TOOLS) - prompt_tools) - known_det_only
        self.assertEqual(unprompted, set(), f"Unexpected new ALLOWED_LLM_TOOLS drift: {sorted(unprompted)}")


if __name__ == "__main__":
    unittest.main()
