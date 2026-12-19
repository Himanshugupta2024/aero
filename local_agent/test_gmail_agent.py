"""Isolated tests for Aero 3.0 Phase 3 — Skill 1: Gmail Agent."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_agent import email_drafter, permission_policy
from local_agent.memory import MemoryStore
from local_agent.mission_engine import MissionEngine
from local_agent.skill_registry import build_default_registry
from local_agent.task_state import TaskStateStore


class _FakeGmailClient:
    def __init__(self, msg_id: str = "msg-abc123") -> None:
        self.msg_id = msg_id
        self.sent_calls: list[dict] = []

    def send_message(self, *, to: str, subject: str, body: str) -> dict:
        self.sent_calls.append({"to": to, "subject": subject, "body": body})
        return {"id": self.msg_id}


class TestGmailAgent(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.mem = MemoryStore(path=self.root / "mem.sqlite")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_verify_recipient_blocks_injection_and_invalid_domains(self) -> None:
        bad_crlf = email_drafter.verify_recipient("hr@acme.com\r\nBcc:evil@x.com")
        self.assertFalse(bad_crlf["ok"])
        bad_tld = email_drafter.verify_recipient("test@foo.invalid")
        self.assertFalse(bad_tld["ok"])
        ok_lit = email_drafter.verify_recipient("hr@company.com")
        self.assertTrue(ok_lit["ok"] and ok_lit["valid"] and ok_lit["requires_review"])

    def test_gmail_oauth_status_adapter_and_sent_verification(self) -> None:
        st_off = email_drafter.check_gmail_api_capability(environ={})
        self.assertFalse(st_off["api_ready"])
        self.assertEqual(st_off["mode"], "not_configured")
        self.assertIn("GMAIL_CREDENTIALS_PATH", st_off["missing"])

        fake_cred = self.root / "creds.json"
        fake_cred.write_text('{"installed": {"client_secret": "SUPER_SECRET_NEVER_PRINT"}}', encoding="utf-8")
        st_on = email_drafter.check_gmail_api_capability(environ={"GMAIL_CREDENTIALS_PATH": str(fake_cred)})
        self.assertTrue(st_on["credentials_file_exists"])
        self.assertNotIn("SUPER_SECRET_NEVER_PRINT", str(st_on))

        # Unconfigured adapter fails closed.
        ad_off = email_drafter.GmailApiAdapter(environ={})
        self.assertFalse(ad_off.send_message("hr@acme.com", "Hi", "Hello", user_approved=True)["sent"])

        # Mocked authorized client still blocks without approval and blocks secrets.
        fake_cli = _FakeGmailClient()
        ad = email_drafter.GmailApiAdapter(client=fake_cli)
        deny = ad.send_message("hr@acme.com", "Hi", "Hello", user_approved=False)
        self.assertFalse(deny["sent"])
        self.assertEqual(deny["state"], "awaiting_approval")
        deny_sec = ad.send_message("hr@acme.com", "OTP", "My OTP is 123456", user_approved=True)
        self.assertFalse(deny_sec["sent"])
        self.assertEqual(deny_sec["state"], "blocked_secret")
        self.assertEqual(len(fake_cli.sent_calls), 0)

        sent = ad.send_message("hr@acme.com", "Application", "Hello team", user_approved=True)
        self.assertTrue(sent["ok"] and sent["sent"])
        self.assertEqual(sent["message_id"], "msg-abc123")

        # Sent-folder verification requires concrete evidence matching message_id.
        self.assertFalse(email_drafter.verify_sent_evidence(user_approved=False, message_id="msg-abc123", sent_folder_ids=["msg-abc123"])["verified_sent"])
        self.assertFalse(email_drafter.verify_sent_evidence(user_approved=True, message_id="msg-abc123", sent_folder_ids=["other-id"])["verified_sent"])
        v_ok = email_drafter.verify_sent_evidence(user_approved=True, message_id="msg-abc123", sent_folder_ids=["msg-abc123"])
        self.assertTrue(v_ok["ok"] and v_ok["verified_sent"])
        self.assertEqual(v_ok["state"], "confirmed_sent")

    def test_followup_calendar_sync_permissions_and_mission(self) -> None:
        msgs = [
            {"subject": "Interview invite", "sender": "hr@acme.com", "category": "urgent", "action_items": ["Reply by Friday"]},
            {"subject": "Weekly digest", "sender": "news@site.com", "category": "newsletter", "action_items": []},
        ]
        sync = email_drafter.sync_followups_to_calendar(self.mem, msgs, when="tomorrow 10am")
        self.assertTrue(sync["ok"])
        self.assertEqual(sync["added_count"], 1)
        self.assertGreaterEqual(len(self.mem.list_calendar_events(limit=5)), 1)

        reg = build_default_registry()
        for nm, want_tier in (
            ("email.verify_recipient", "readonly"),
            ("email.api_status", "readonly"),
            ("email.verify_sent", "readonly"),
            ("email.sync_followups", "reversible_local"),
            ("email.send", "external_comms"),
        ):
            sp = reg.get(nm)
            self.assertIsNotNone(sp)
            dec = permission_policy.classify_skill_permission(nm, {"to": "hr@acme.com", "messages": []}, declared_tier=sp.permission_tier)
            self.assertEqual(dec.tier, want_tier)

        me = MissionEngine(store=TaskStateStore(self.root / "m.sqlite"), registry=reg, memory=self.mem)
        m = me.create_and_plan(
            "email api status dry run",
            explicit_steps=[{"step_id": "ea1", "skill": "email.api_status", "params": {}}],
            replay=True,
        )
        out = me.run_mission(m["task_id"], dry_run=True)
        self.assertEqual(out["status"], "COMPLETED")
        self.assertEqual(out["side_effects_attempted"], 0)


if __name__ == "__main__":
    unittest.main()
