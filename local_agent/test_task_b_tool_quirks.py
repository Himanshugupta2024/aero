"""Task B tests: env context, POSIX path rejection, known-folder resolution,
files.find_largest scan_limit/top_n/truncation verifier, schema descriptions,
and 20-phrasing top-k (16/102) skill retrieval recall."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_agent import env_context, pc_skills, planner, tool_calling, verification_engine
from local_agent.artifact_store import ArtifactStore
from local_agent.mission_engine import MissionEngine
from local_agent.skill_registry import build_default_registry
from local_agent.task_state import TaskStateStore


class _StubBrain:
    def __init__(self, replies: list[tuple[dict | None, str]]) -> None:
        self._replies = list(replies)
        self.prompts: list[str] = []

    def ask_json(self, prompt: str, **_kw):
        self.prompts.append(prompt)
        if not self._replies:
            return {"decision": "done", "summary": "stub exhausted"}, "stub"
        return self._replies.pop(0)


class TaskBToolQuirksTests(unittest.TestCase):
    def setUp(self) -> None:
        self.reg = build_default_registry()

    def test_env_context_block_and_known_folders(self) -> None:
        ctx = env_context.get_env_context()
        self.assertIn("os", ctx)
        self.assertIn("user_profile", ctx)
        for key in ("Downloads", "Documents", "Desktop", "Pictures", "Videos"):
            self.assertIn(key, ctx["known_folders"])
            self.assertTrue(ctx["known_folders"][key])
        if env_context.sys.platform == "win32":
            self.assertTrue(len(ctx["drives"]) >= 1)
            self.assertTrue(all(d.endswith(":\\") for d in ctx["drives"]))

        block = env_context.format_env_context_block(env_ctx=ctx)
        self.assertIn("Environment:", block)
        self.assertIn("Known folders:", block)
        self.assertIn("NEVER invent paths", block)

        # planner.create_plan injects the environment block into the prompt.
        br = _StubBrain([({"goal": "list", "steps": [{"id": "s1", "title": "List", "action": "files.list", "params": {"path": "downloads"}}]}, "stub")])
        planner.create_plan("list files in downloads", brain=br, registry=self.reg)
        self.assertTrue(br.prompts)
        self.assertIn("Environment:", br.prompts[0])
        self.assertIn("NEVER invent paths", br.prompts[0])

    def test_known_folder_alias_resolved_before_protected_check_and_secrets_still_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fake_dl = Path(td) / "Downloads"
            fake_dl.mkdir()
            seen: list[Path] = []
            real_check = pc_skills.is_protected_path

            def _spy(raw_p):
                p = Path(raw_p)
                seen.append(p)
                if str(p.resolve(strict=False)).lower().startswith(str(fake_dl.resolve(strict=False)).lower()):
                    return False, ""
                return real_check(raw_p)

            with (
                mock.patch("local_agent.env_context.get_known_folders", return_value={"Downloads": str(fake_dl), "Documents": str(Path(td) / "Documents"), "Desktop": str(Path(td) / "Desktop"), "Pictures": str(Path(td) / "Pictures"), "Videos": str(Path(td) / "Videos")}),
                mock.patch("local_agent.pc_skills.is_protected_path", side_effect=_spy),
            ):
                ok1, p1, _ = pc_skills._resolve_folder_or_path("Downloads")
                ok2, p2, _ = pc_skills._resolve_folder_or_path("~/Downloads")
                ok3, p3, _ = pc_skills._check_path("~/Downloads/report.txt")

            self.assertTrue(ok1 and p1 == fake_dl.resolve())
            self.assertTrue(ok2 and p2 == fake_dl.resolve())
            self.assertTrue(ok3 and p3 == (fake_dl / "report.txt").resolve())
            self.assertTrue(any(p.resolve(strict=False) == fake_dl.resolve(strict=False) for p in seen))

            # Protected locations remain strictly blocked (never loosened).
            self.assertFalse(pc_skills._check_path(str(Path.home() / ".aero" / "memory.sqlite"))[0])
            self.assertFalse(pc_skills._check_path("~/.ssh/id_rsa")[0])
            self.assertFalse(pc_skills._check_path(str(fake_dl / ".env"))[0])

    def test_stubbed_linux_path_rejected_and_reflected_to_self_correct(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dl = root / "Downloads"
            dl.mkdir()
            (dl / "movie.mkv").write_bytes(b"x" * 2048)

            real_check = pc_skills.is_protected_path

            def _allow_dl(raw_p):
                if str(Path(raw_p).resolve(strict=False)).lower().startswith(str(dl.resolve(strict=False)).lower()):
                    return False, ""
                return real_check(raw_p)

            br = _StubBrain([
                ({"decision": "call", "skill": "files.find_largest", "params": {"path": "/home/user/Downloads", "top_n": 1}}, "stub:1"),
                ({"decision": "call", "skill": "files.find_largest", "params": {"path": "downloads", "top_n": 1}}, "stub:2"),
                ({"decision": "done", "summary": "Found movie.mkv in Downloads"}, "stub:3"),
            ])
            store = TaskStateStore(root / "m.sqlite")
            arts = ArtifactStore(root / "arts")
            eng = MissionEngine(store=store, artifact_store=arts, registry=self.reg, brain=br)

            with (
                mock.patch("local_agent.env_context.sys.platform", "win32"),
                mock.patch("local_agent.env_context.get_known_folders", return_value={"Downloads": str(dl), "Documents": str(root / "Documents"), "Desktop": str(root / "Desktop"), "Pictures": str(root / "Pictures"), "Videos": str(root / "Videos")}),
                mock.patch("local_agent.pc_skills.is_protected_path", side_effect=_allow_dl),
            ):
                # Direct error lists valid forms
                bad = pc_skills.skill_files_find_largest({"path": "/Users/alice/Downloads", "top_n": 5}, {})
                self.assertFalse(bad["ok"])
                self.assertIn("downloads", bad["error"].lower())
                self.assertIn("~/Downloads", bad["error"])

                # Full agentic loop sees env context, rejects /home/user/Downloads, reflects, self-corrects
                res = eng.run_agentic("find largest file in downloads")

            self.assertEqual(res["status"], "COMPLETED", res)
            self.assertIn("Environment:", br.prompts[0])
            self.assertTrue(len(res["reflections"]) >= 1)
            self.assertIn("find_largest", res["reflections"][0]["skill"])

    def test_ambiguous_limit_args_and_scan_limit_floor_clamp(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for i in range(10):
                (root / f"f{i}.bin").write_bytes(b"a" * ((i + 1) * 100))

            real_check = pc_skills.is_protected_path

            def _allow(raw_p):
                if str(Path(raw_p).resolve(strict=False)).lower().startswith(str(root.resolve(strict=False)).lower()):
                    return False, ""
                return real_check(raw_p)

            with mock.patch("local_agent.pc_skills.is_protected_path", side_effect=_allow):
                # Deprecated/ambiguous names rejected explicitly with guidance.
                for bad_params in ({"path": str(root), "max_files": 5}, {"path": str(root), "limit": 5}, {"root": str(root), "top_n": 5}):
                    r_bad = self.reg.execute("files.find_largest", bad_params, {})
                    self.assertFalse(r_bad["ok"])
                    self.assertIn("top_n", r_bad["error"])
                    self.assertIn("scan_limit", r_bad["error"])

                r_list_bad = self.reg.execute("files.list", {"path": str(root), "limit": 5}, {})
                self.assertFalse(r_list_bad["ok"])
                self.assertIn("max_results", r_list_bad["error"])

                # scan_limit=5 is floor-clamped to 100 so all 10 files are scanned.
                r_ok = self.reg.execute("files.find_largest", {"path": str(root), "top_n": 3, "scan_limit": 5}, {})
                self.assertTrue(r_ok["ok"])
                self.assertTrue(r_ok["scan_limit_clamped"])
                self.assertEqual(r_ok["scan_limit"], 100)
                self.assertEqual(r_ok["scanned_count"], 10)
                self.assertFalse(r_ok["truncated"])
                self.assertEqual(r_ok["count"], 3)
                self.assertTrue(verification_engine.verify_step_output("largest_files_result", r_ok, {})[0])

    def test_truncated_scan_fails_verifier_when_presented_as_complete(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for i in range(110):
                (root / f"item_{i:03d}.dat").write_bytes(b"x" * (i + 1))

            real_check = pc_skills.is_protected_path

            def _allow(raw_p):
                if str(Path(raw_p).resolve(strict=False)).lower().startswith(str(root.resolve(strict=False)).lower()):
                    return False, ""
                return real_check(raw_p)

            with mock.patch("local_agent.pc_skills.is_protected_path", side_effect=_allow):
                r_trunc = self.reg.execute("files.find_largest", {"path": str(root), "top_n": 5, "scan_limit": 100}, {})

            self.assertTrue(r_trunc["ok"])
            self.assertTrue(r_trunc["truncated"])
            self.assertEqual(r_trunc["scanned_count"], 100)
            self.assertIn("TRUNCATED", r_trunc["summary"].upper())

            # Default verification refuses presenting a truncated scan as complete.
            v_def_ok, v_def_msg, _ = verification_engine.verify_step_output("largest_files_result", r_trunc, {})
            self.assertFalse(v_def_ok)
            self.assertIn("truncated", v_def_msg.lower())

            # Even with allow_truncated=True, claiming completeness fails verification.
            fake_complete = {**r_trunc, "summary": "Found the 5 largest files in folder."}
            self.assertFalse(verification_engine.verify_step_output("largest_files_result", fake_complete, {"allow_truncated": True})[0])
            self.assertFalse(verification_engine.verify_step_output("largest_files_result", {**r_trunc, "complete_claim": True}, {"allow_truncated": True})[0])

            # Allowed ONLY when explicitly permitted AND honest about truncation.
            v_part_ok, _, v_meta = verification_engine.verify_step_output("largest_files_result", r_trunc, {"allow_truncated": True})
            self.assertTrue(v_part_ok)
            self.assertTrue(v_meta.get("partial"))

    def test_tool_schemas_have_param_descriptions_and_no_ambiguous_aliases(self) -> None:
        specs = {s["name"]: s for s in self.reg.list_specs()}
        fl = specs["files.find_largest"]
        self.assertEqual(set(fl["input_schema"].keys()), {"path", "top_n", "scan_limit", "max_seconds"})
        self.assertEqual(fl["verifier"], "largest_files_result")

        oai = tool_calling.build_openai_tools([fl], include_control=False)[0]
        props = oai["function"]["parameters"]["properties"]
        self.assertIn("NOT the number of results", props["scan_limit"]["description"])
        self.assertIn("Example: 5", props["top_n"]["description"])

        gem = tool_calling.build_gemini_tools([fl], include_control=False)[0]["functionDeclarations"][0]
        self.assertIn("scan_limit", gem["parameters"]["properties"])
        self.assertTrue(gem["parameters"]["properties"]["scan_limit"]["description"])

        # Every parameterized pc_skill has descriptions for all inputs.
        pc_names = [
            "files.list", "files.stat", "files.find_largest", "files.read",
            "files.write", "files.mkdir", "files.copy", "files.move",
            "files.rename", "files.trash", "files.apply_sort",
            "desktop.open_app", "desktop.focus_app", "desktop.close_app",
            "desktop.open_folder", "desktop.hotkey", "desktop.type_text",
            "desktop.fill_field", "desktop.scroll", "desktop.click_target",
            "desktop.window_list", "desktop.clipboard_read",
            "desktop.clipboard_write", "desktop.volume", "desktop.brightness",
        ]
        for nm in pc_names:
            sp = specs[nm]
            for param in sp["input_schema"]:
                self.assertTrue(sp["param_descriptions"].get(param), f"Missing description for {nm}.{param}")

    def test_top_k_retrieval_20_realistic_phrasings(self) -> None:
        self.assertGreater(len(self.reg.list_specs()), 100)
        cases = [
            ("find the 5 largest files in Downloads", "files.find_largest"),
            ("organize my downloads folder by file type", "files.apply_sort"),
            ("list all PDF files in Documents", "files.list"),
            ("check the size and modified date of report.pdf", "files.stat"),
            ("read the contents of notes.txt", "files.read"),
            ("create a new folder called Invoices in Documents", "files.mkdir"),
            ("move invoice.pdf to Documents", "files.move"),
            ("rename draft.txt to final.txt", "files.rename"),
            ("delete old_backup.zip safely to recycle bin", "files.trash"),
            ("copy summary.md to Desktop", "files.copy"),
            ("write a summary note to ~/Documents/todo.txt", "files.write"),
            ("open Google Chrome browser", "desktop.open_app"),
            ("set system volume to 30 percent", "desktop.volume"),
            ("mute the laptop audio", "desktop.volume"),
            ("turn screen brightness down", "desktop.brightness"),
            ("list all open windows right now", "desktop.window_list"),
            ("read what is currently in my clipboard", "desktop.clipboard_read"),
            ("copy this text to clipboard", "desktop.clipboard_write"),
            ("find AutoCAD jobs in Mohali on LinkedIn", "jobs.search"),
            ("inspect git branch and recent commits in my repo", "git.inspect"),
        ]
        self.assertEqual(len(cases), 20)
        misses: list[tuple[str, str, list[str]]] = []
        for phrase, expected in cases:
            top = tool_calling.retrieve_top_k_skills(phrase, self.reg, k=16)
            self.assertLessEqual(len(top), 16)
            names = [s["name"] for s in top]
            if expected not in names:
                misses.append((phrase, expected, names))
        self.assertEqual(misses, [], f"Top-16 retrieval misses: {misses}")


if __name__ == "__main__":
    unittest.main()
