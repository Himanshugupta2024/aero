"""Sprint 1 regression tests: brain 429 cooldowns, readonly proposal AST hardening,
external permission tiers, voice runner fixes, and readiness metadata."""

from __future__ import annotations

import argparse
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from local_agent import cli, doc_edit_skills, google_workspace, mcp_skills, permission_policy, runner, skill_proposals, skill_registry
from local_agent.brain import AeroBrain
from local_agent.voice_metrics import should_enable_tts_barge_in


def _make_brain(tmp: Path) -> AeroBrain:
    return AeroBrain(
        env_path=tmp / ".env",
        config_path=tmp / "brain.json",
        environ={
            "GROQ_API_KEY": "gsk_fake_test_key_12345",
            "GEMINI_API_KEY": "AIzaFakeTestKey_1234567890",
        },
        mode="auto",
    )


class TestTask1BrainToolCallCooldown(unittest.TestCase):
    def test_groq_429_activates_cooldown_no_attribute_error_and_falls_back(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            br = _make_brain(Path(td))
            calls: list[str] = []

            def fake_post(url, _headers, _payload, **_kw):
                calls.append(url)
                if "groq" in url:
                    return 429, None, "HTTP 429 rate limit exceeded; try again in 90s"
                if "generativelanguage" in url:
                    return 200, {
                        "candidates": [{
                            "content": {
                                "parts": [{"functionCall": {"name": "desktop.system_status", "args": {}}}]
                            }
                        }]
                    }, ""
                return 500, None, "unexpected"

            with mock.patch("local_agent.brain._http_post_json", side_effect=fake_post):
                out, prov = br.ask_tool_call(
                    "check system",
                    specs=[{"name": "desktop.system_status", "description": "status", "input_schema": {}}],
                    validator_fn=lambda d: (isinstance(d, dict) and d.get("skill") == "desktop.system_status", "bad"),
                    task_type="json",  # groq -> gemini -> openrouter -> ollama
                )
            self.assertTrue(any("groq" in u for u in calls), f"Expected groq to be tried first, got {calls}")
            self.assertTrue(any("generativelanguage" in u for u in calls), f"Expected gemini fallback, got {calls}")
            self.assertIsNotNone(out)
            self.assertIn("gemini", prov)
            cds = br.active_cooldowns()
            self.assertIn("groq", cds)
            self.assertGreaterEqual(cds["groq"], 60)

    def test_gemini_429_quota_cooldown_and_validator_enforced_on_ollama_400_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            br = _make_brain(Path(td))
            seen_validator: list[dict] = []

            def fake_post(url, _headers, _payload, **_kw):
                if "groq" in url:
                    return 429, None, "HTTP 429 quota exceeded"
                if "generativelanguage" in url:
                    return 429, None, "HTTP 429 quota exhausted"
                if "11434" in url:
                    return 400, None, "model does not support tools"
                return 500, None, "unexpected"

            def strict_validator(d: dict) -> tuple[bool, str]:
                seen_validator.append(d)
                return (d.get("action") == "call" and d.get("skill") == "desktop.system_status"), "must_call_status"

            with (
                mock.patch("local_agent.brain._http_post_json", side_effect=fake_post),
                mock.patch.object(br, "_force_local", return_value=True),
                mock.patch.object(br, "ask_json", return_value=({"action": "call", "skill": "WRONG_SKILL"}, "ollama:test")),
            ):
                out, tag = br.ask_tool_call(
                    "check system",
                    specs=[{"name": "desktop.system_status", "description": "status", "input_schema": {}}],
                    validator_fn=strict_validator,
                )

            self.assertIsNone(out)
            self.assertTrue(tag.startswith("validation_failed:"))
            self.assertGreaterEqual(len(seen_validator), 2)
            cds = br.active_cooldowns()
            self.assertIn("groq", cds)
            self.assertIn("gemini", cds)
            self.assertGreaterEqual(cds["groq"], 250)
            self.assertGreaterEqual(cds["gemini"], 250)


class TestTask2SkillProposalReadonlyAst(unittest.TestCase):
    def test_readonly_blocks_writes_outside_appdata_and_indirect_exec(self) -> None:
        cases = {
            "open_w_d_drive": 'open("D:/temp/out.txt", "w").write("x")',
            "open_a_d_drive": 'open("D:/temp/out.txt", "a").write("x")',
            "open_ambiguous_mode": 'def f(m):\n    return open("D:/temp/out.txt", m)',
            "path_write_text": 'from pathlib import Path\nPath("D:/temp/out.txt").write_text("x")',
            "path_write_bytes": 'from pathlib import Path\nPath("D:/temp/out.bin").write_bytes(b"x")',
            "path_open_w": 'from pathlib import Path\nPath("D:/temp/out.txt").open("w")',
            "shutil_copy": 'import shutil\nshutil.copy("D:/a.txt", "D:/b.txt")',
            "shutil_move_alias": 'import shutil as sh\nsh.move("D:/a.txt", "D:/b.txt")',
            "subprocess_run": 'import subprocess\nsubprocess.run(["whoami"])',
            "subprocess_alias": 'from subprocess import Popen as P\nP(["whoami"])',
            "importlib_dyn": 'import importlib\nimportlib.import_module("os")',
            "dunder_import": '__import__("os")',
            "getattr_exec": 'import os\ngetattr(os, "system")("dir")',
            "globals_indirect": 'globals()["eval"]("1+1")',
            "os_system_alias": 'from os import system as run_cmd\nrun_cmd("dir")',
            "ctypes_import": 'import ctypes\nctypes.windll.kernel32.Beep(500, 100)',
        }
        for label, snippet in cases.items():
            with self.subTest(case=label):
                scan = skill_proposals.scan_proposal_code(snippet, permission_tier="readonly")
                self.assertFalse(scan["ok"], f"{label} should be blocked for readonly: {scan}")
                self.assertIn("not a complete sandbox", scan["sandbox_note"].lower())

    def test_readonly_allows_safe_read_only_code(self) -> None:
        safe = 'from pathlib import Path\ntext = Path("D:/notes/a.txt").read_text(encoding="utf-8")\nreturn {"ok": True, "len": len(text)}'
        scan = skill_proposals.scan_proposal_code(safe, permission_tier="readonly")
        self.assertTrue(scan["ok"], scan)


class TestTask3ExternalPermissionTiers(unittest.TestCase):
    def test_gcal_create_event_requires_approval_and_cannot_be_downgraded(self) -> None:
        specs = {s.name: s for s in google_workspace.build_google_skill_specs()}
        self.assertEqual(specs["gcal.create_event"].permission_tier, "external_comms")
        self.assertEqual(specs["gcal.create_event"].adapter_mode, "gated_manual_handoff")
        dec = permission_policy.classify_skill_permission(
            "gcal.create_event",
            {"summary": "Sync", "start_iso": "2026-12-21T10:00:00+05:30", "end_iso": "2026-12-21T10:30:00+05:30"},
            declared_tier="readonly",  # simulated LLM downgrade attempt
        )
        self.assertEqual(dec.tier, "external_comms")
        self.assertTrue(dec.requires_approval)

    def test_mcp_call_tier_and_dynamic_fail_closed_gate(self) -> None:
        specs = {s.name: s for s in mcp_skills.build_mcp_skill_specs()}
        self.assertEqual(specs["mcp.call"].permission_tier, "external_comms")
        self.assertEqual(specs["mcp.call"].adapter_mode, "gated_manual_handoff")

        # Missing server/tool -> blocked fail-closed.
        dec_missing = permission_policy.classify_skill_permission("mcp.call", {}, declared_tier="readonly")
        self.assertTrue(dec_missing.blocked)
        self.assertTrue(dec_missing.requires_approval)

        # Unallowlisted external tool -> blocked fail-closed.
        fake_pol = {"enabled": True, "servers": {"github": {"enabled": True, "tools": {"search_issues": {"tier": "readonly", "requires_approval": False}}}}, "rejected": []}
        with mock.patch("local_agent.mcp_skills.load_mcp_allowlist", return_value=fake_pol):
            dec_unlisted = permission_policy.classify_skill_permission(
                "mcp.call",
                {"server": "slack", "tool": "send_message", "arguments": {"text": "hi"}},
                declared_tier="readonly",
            )
            self.assertTrue(dec_unlisted.blocked)
            self.assertTrue(dec_unlisted.requires_approval)

            dec_ok_ro = permission_policy.classify_skill_permission(
                "mcp.call",
                {"server": "github", "tool": "search_issues", "arguments": {"query": "bug"}},
                declared_tier="external_comms",
            )
            self.assertFalse(dec_ok_ro.blocked)
            self.assertEqual(dec_ok_ro.tier, "readonly")
            self.assertFalse(dec_ok_ro.requires_approval)


class TestTask4VoiceRunnerFixes(unittest.TestCase):
    def test_paused_clarify_reply_lang_initialized_before_use(self) -> None:
        src = Path(runner.__file__).read_text(encoding="utf-8")
        init_idx = src.index("reply_lang = detect_reply_language(text)")
        resume_idx = src.index('restored.get("lang") or reply_lang')
        self.assertLess(init_idx, resume_idx, "reply_lang must be assigned before paused_clarify resume uses it")

    def test_live_mic_switch_updates_echo_gate_and_preserves_fallback(self) -> None:
        src = Path(runner.__file__).read_text(encoding="utf-8")
        marker = src.index('if status == "mic_changed" and audio_source is None:')
        block = src[marker: marker + 1200]
        self.assertIn("mic_label = new_lbl", block)
        self.assertIn("barge_in_enabled = should_enable_tts_barge_in(", block)
        self.assertIn("on_fallback=_on_mic_fallback", block)
        # Verify auto barge-in flips cleanly headset -> laptop -> headset.
        self.assertTrue(should_enable_tts_barge_in("auto", "IN[2] Headset (realme Buds Air7)"))
        self.assertFalse(should_enable_tts_barge_in("auto", "IN[1] Microphone Array (Intel Smart Sound)"))


class TestTask5ReadinessMetadataAndDoctor(unittest.TestCase):
    def test_canva_and_pdf_ocr_adapter_modes_are_honest(self) -> None:
        reg = skill_registry.build_default_registry()
        canva = reg.get("canva.create_asset")
        ocr = reg.get("pdf.ocr")
        self.assertIsNotNone(canva)
        self.assertIsNotNone(ocr)
        self.assertEqual(canva.adapter_mode, "gated_manual_handoff")  # type: ignore[union-attr]
        expected_ocr = "live" if doc_edit_skills.pdf_capabilities().get("ocr_ready") else "requires_dep"
        self.assertEqual(ocr.adapter_mode, expected_ocr)  # type: ignore[union-attr]

    def test_doctor_json_exposes_feature_readiness_without_secrets(self) -> None:
        buf = io.StringIO()
        ns = argparse.Namespace(json=True, deep=False, live=False, mode=None, ollama_model=None, config=None)
        with (
            mock.patch.object(cli, "_probe_http", return_value=True),
            mock.patch.object(cli, "_mutex_held", return_value=False),
            redirect_stdout(buf),
        ):
            rc = cli._cmd_doctor(ns)
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        fr = payload["data"]["feature_readiness"]
        for key in ("pdf_ocr", "canva_create_asset", "social_publish", "google_workspace", "smtp_recruiter_email", "telegram_approval"):
            self.assertIn(key, fr)
        self.assertFalse(fr["canva_create_asset"]["ready"])
        self.assertFalse(fr["social_publish"]["ready"])


if __name__ == "__main__":
    unittest.main()
