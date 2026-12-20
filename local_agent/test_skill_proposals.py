"""Comprehensive unit tests for local_agent.skill_proposals (zero live writes)."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_agent import skill_proposals as sp
from local_agent.skill_registry import SkillRegistry


class TestSkillProposals(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store_dir = Path(self._tmp.name) / "skill_proposals"
        self.local_agent_dir = Path(sp.__file__).resolve().parent

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_valid_proposal_bundle_diff_and_never_touches_local_agent(self) -> None:
        before_files = set(self.local_agent_dir.glob("*.py"))
        res = sp.create_skill_proposal(
            "files.count_lines",
            description="Count lines in a text file",
            group="files",
            permission_tier="readonly",
            params_schema={"path": "path"},
            required_inputs=("path",),
            sample_code='return {"ok": True, "lines": 0}',
            store_dir=self.store_dir,
        )
        after_files = set(self.local_agent_dir.glob("*.py"))
        self.assertEqual(before_files, after_files)

        self.assertTrue(res["ok"])
        self.assertEqual(res["status"], "pending_review")
        self.assertTrue(res["auto_apply_blocked"])
        self.assertTrue(res["scan"]["ok"])
        self.assertTrue(res["scan"]["syntax_ok"])
        self.assertIn("b/local_agent/proposed_files_count_lines.py", res["diff_preview"])
        self.assertIn("b/local_agent/test_proposed_files_count_lines.py", res["diff_preview"])
        self.assertIn("b/local_agent/skill_registry.py", res["diff_preview"])

        # Secrets inside descriptions are scrubbed before persisting.
        sec_desc = sp.create_skill_proposal(
            "files.count_chars",
            description="Count chars api_key=sk-1234567890abcdefghij",  # secret-scan: allow
            group="files",
            permission_tier="readonly",
            store_dir=self.store_dir,
        )
        self.assertTrue(sec_desc["ok"])
        self.assertNotIn("sk-1234567890abcdefghij", sec_desc["module_code"])  # secret-scan: allow
        self.assertNotIn("sk-1234567890abcdefghij", sec_desc["diff_preview"])  # secret-scan: allow

        # Proposal files exist only under store_dir.
        prop_dir = Path(res["proposal_dir"])
        self.assertTrue(prop_dir.resolve().is_relative_to(self.store_dir.resolve()))
        self.assertTrue((prop_dir / "proposal.json").is_file())
        self.assertTrue((prop_dir / "diff_preview.patch").is_file())

        fetched = sp.get_proposal(res["proposal_id"], store_dir=self.store_dir)
        self.assertTrue(fetched["ok"])
        self.assertEqual(fetched["skill_name"], "files.count_lines")

        listed = sp.list_proposals(status="pending_review", store_dir=self.store_dir)
        self.assertTrue(listed["ok"])
        self.assertEqual(listed["count"], 2)

    def test_invalid_and_forbidden_skill_names_and_groups_rejected(self) -> None:
        for bad_name in (
            "",
            "nodot",
            "too.many.dots",
            "Upper.Case",
            "files.shell",
            "coding.exec_script",
            "desktop.eval",
            "desktop.bash_run",
            "desktop.powershell",
            "desktop.cmd",
            "files.bypass_guard",
            "../evil.name",
        ):
            out = sp.create_skill_proposal(bad_name, store_dir=self.store_dir)
            self.assertFalse(out["ok"], f"Expected rejection for '{bad_name}'")

        bad_grp = sp.create_skill_proposal("files.count_it", group="nonexistent_group", store_dir=self.store_dir)
        self.assertFalse(bad_grp["ok"])

        bad_req = sp.create_skill_proposal(
            "files.count_it",
            params_schema={"a": "str"},
            required_inputs=("missing_key",),
            store_dir=self.store_dir,
        )
        self.assertFalse(bad_req["ok"])

    def test_tier_downgrade_blocked_for_destructive_and_sensitive_names(self) -> None:
        for name, bad_tier, want_min in (
            ("files.delete_all", "readonly", "financial_destructive"),
            ("files.delete_all", "reversible_local", "financial_destructive"),
            ("email.send_blast", "readonly", "external_comms"),
            ("jobs.submit_batch", "reversible_local", "job_submit"),
            ("desktop.publish_note", "readonly", "public_publish"),
            ("browser.login_site", "reversible_local", "financial_destructive"),
            ("files.write_note", "readonly", "reversible_local"),
        ):
            out = sp.create_skill_proposal(
                name,
                group="files" if name.startswith("files.") else ("email" if name.startswith("email.") else ("jobs" if name.startswith("jobs.") else ("browser" if name.startswith("browser.") else "desktop"))),
                permission_tier=bad_tier,
                store_dir=self.store_dir,
            )
            self.assertFalse(out["ok"], f"Expected tier downgrade rejection for {name} @ {bad_tier}")
            self.assertEqual(out["required_min_tier"], want_min)

    def test_ast_safety_scan_flags_dangerous_constructs_and_syntax_errors(self) -> None:
        # Dangerous code must NOT execute during scan or proposal creation.
        sentinel = Path(self._tmp.name) / "SHOULD_NOT_EXIST"
        cases = [
            ("eval", 'eval("1+1")', "dangerous_call:eval"),
            ("exec", 'exec("x=1")', "dangerous_call:exec"),
            ("compile", 'compile("1", "<x>", "eval")', "dangerous_call:compile"),
            ("import", '__import__("os")', "dangerous_call:__import__"),
            ("os_system", 'import os\nos.system("echo hi")', "dangerous_call:os.system"),
            ("shell_true", 'import subprocess\nsubprocess.run("dir", shell=True)', "subprocess_shell_true"),
            ("rmtree", 'import shutil\nshutil.rmtree("tmp")', "dangerous_call:shutil.rmtree"),
            ("unlink", 'from pathlib import Path\nPath("x").unlink()', "dangerous_call:unlink"),
            ("open_protected", f'open({str(sentinel.parent / ".env")!r}, "r")', "open_protected_path"),
            ("policy_edit", 'target = "local_agent/permission_policy.py"', "policy_file_reference"),
            ("secret", 'k = "AIzaSyDUMMYKEYVALUE123456789012"', "hardcoded_secret"),
            ("side_effect", f'open({str(sentinel)!r}, "w").write("pwn")', None),
        ]
        for label, snippet, want_rule in cases:
            scan = sp.scan_proposal_code(snippet)
            self.assertTrue(scan["syntax_ok"], label)
            if want_rule is not None:
                self.assertFalse(scan["ok"], f"Expected block for {label}: {scan}")
                rules = [f["rule"] for f in scan["findings"]]
                self.assertIn(want_rule, rules, f"Missing {want_rule} in {rules} for {label}")
        self.assertFalse(sentinel.exists())

        syn = sp.scan_proposal_code("def broken(:\n    pass")
        self.assertFalse(syn["ok"])
        self.assertFalse(syn["syntax_ok"])
        self.assertEqual(syn["findings"][0]["rule"], "syntax_error")

        # Hardcoded secret in create_skill_proposal is flagged AND scrubbed from disk!
        prop = sp.create_skill_proposal(
            "files.check_key",
            group="files",
            permission_tier="readonly",
            sample_code='key = "AIzaSyDUMMYKEYVALUE123456789012"\nreturn {"ok": True}',
            store_dir=self.store_dir,
        )
        self.assertTrue(prop["ok"])
        self.assertFalse(prop["scan"]["ok"])
        raw_saved = (Path(prop["proposal_dir"]) / "proposal.json").read_text(encoding="utf-8")
        self.assertNotIn("AIzaSyDUMMYKEYVALUE123456789012", raw_saved)

        # Unsafe proposal CANNOT be marked approved_for_merge.
        blocked_rev = sp.review_proposal(prop["proposal_id"], "approved_for_merge", store_dir=self.store_dir)
        self.assertFalse(blocked_rev["ok"])

        # Unsafe proposal CAN be marked rejected.
        rej = sp.review_proposal(prop["proposal_id"], "rejected", "contains hardcoded key", store_dir=self.store_dir)
        self.assertTrue(rej["ok"])
        self.assertEqual(rej["status"], "rejected")

    def test_review_lifecycle_never_executes_or_writes_live_code(self) -> None:
        sentinel = Path(self._tmp.name) / "executed.flag"
        prop = sp.create_skill_proposal(
            "files.safe_stat",
            group="files",
            permission_tier="readonly",
            sample_code='return {"ok": True, "executed": False}',
            store_dir=self.store_dir,
        )
        self.assertTrue(prop["ok"])
        self.assertTrue(prop["scan"]["ok"])

        # Also verify a sentinel-writing snippet never executes during create or review.
        prop_side = sp.create_skill_proposal(
            "files.side_effect_check",
            group="files",
            permission_tier="readonly",
            sample_code=f'open({str(sentinel)!r}, "w").write("ran")\nreturn {{"ok": True}}',
            store_dir=self.store_dir,
        )
        self.assertTrue(prop_side["ok"])
        self.assertFalse(sentinel.exists())
        # Write-mode open() must be blocked for readonly skills regardless of target path.
        self.assertFalse(prop_side["scan"]["ok"])

        before_files = set(self.local_agent_dir.glob("*.py"))
        rev = sp.review_proposal(
            prop["proposal_id"],
            "approved_for_merge",
            "Looks clean — will merge manually api_key=secret9999",
            store_dir=self.store_dir,
        )
        after_files = set(self.local_agent_dir.glob("*.py"))
        self.assertEqual(before_files, after_files)
        self.assertFalse(sentinel.exists())
        self.assertTrue(rev["ok"])
        self.assertEqual(rev["status"], "approved_for_merge")
        self.assertTrue(rev["auto_apply_blocked"])
        self.assertNotIn("secret9999", rev["review_note"])

        # Bad proposal IDs / traversal refused.
        self.assertFalse(sp.get_proposal("../escape", store_dir=self.store_dir)["ok"])
        self.assertFalse(sp.review_proposal(prop["proposal_id"], "auto_apply", store_dir=self.store_dir)["ok"])

    def test_build_proposal_skill_specs_and_dry_run(self) -> None:
        specs = sp.build_proposal_skill_specs(store_dir_getter=lambda: self.store_dir)
        self.assertEqual([s.name for s in specs], ["skills.propose", "skills.list_proposals"])
        reg = SkillRegistry()
        for s in specs:
            reg.register(s)
        self.assertEqual(reg.get("skills.propose").permission_tier, "reversible_local")
        self.assertEqual(reg.get("skills.propose").adapter_mode, "proposal_only")
        self.assertEqual(reg.get("skills.list_proposals").permission_tier, "readonly")

        # Dry run writes nothing.
        dr = reg.execute(
            "skills.propose",
            {"skill_name": "files.count_words", "group": "files", "permission_tier": "readonly"},
            {"dry_run": True},
        )
        self.assertTrue(dr["ok"])
        self.assertTrue(dr["dry_run"])
        self.assertFalse(self.store_dir.exists())

        # Live draft writes under store_dir only.
        live = reg.execute(
            "skills.propose",
            {
                "skill_name": "files.count_words",
                "group": "files",
                "permission_tier": "readonly",
                "params_schema": {"path": "path"},
                "required_inputs": ["path"],
            },
            {},
        )
        self.assertTrue(live["ok"])
        listed = reg.execute("skills.list_proposals", {}, {})
        self.assertTrue(listed["ok"])
        self.assertEqual(listed["count"], 1)

        with mock.patch.dict(os.environ, {"AERO_HOME": str(Path(self._tmp.name) / "alt_home")}, clear=False):
            empty = sp.build_proposal_skill_specs()[1].handler({}, {})
            self.assertEqual(empty["count"], 0)


if __name__ == "__main__":
    unittest.main()
