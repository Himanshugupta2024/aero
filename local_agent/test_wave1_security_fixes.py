"""Wave 1B regression tests for P0 security and false-success fixes."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_agent import (
    auto_apply_engine,
    google_workspace,
    mcp_client,
    news,
    office_studio,
    permission_policy,
    policy_engine,
    skill_registry,
)
from local_agent.desktop_action import DesktopAction, DesktopTarget, RiskLevel, TargetKind, WindowBinding
from local_agent.executor import WindowsExecutor
from local_agent.models import Intent


class TestWave1SecurityFixes(unittest.TestCase):
    def test_executor_run_one_blocks_unconfirmed_and_bad_url_schemes(self) -> None:
        ex = WindowsExecutor()
        res_unconf = ex.run_one(Intent("control", target="shutdown", confirm=True))
        self.assertFalse(res_unconf.ok)
        self.assertEqual(res_unconf.action_taken, "confirm_required")

        for bad_url in ("file:///C:/Windows/win.ini", "javascript:alert(1)", "data:text/html,hi", "vbscript:x"):
            res_u = ex._open_url(Intent("open_url", target=bad_url))
            self.assertFalse(res_u.ok, bad_url)
            self.assertEqual(res_u.action_taken, "url_blocked")

    def test_manual_only_skill_stubs_do_not_report_ok_true(self) -> None:
        reg = skill_registry.build_default_registry()
        for name, params in (
            ("desktop.send_message", {"to": "alice", "text": "hi"}),
            ("git.commit", {"repo_path": "C:/sample_repo", "message": "test"}),
            ("email.send", {"to": "a@example.com", "subject": "s", "body": "b"}),
        ):
            spec = reg.get(name)
            self.assertIsNotNone(spec)
            out = spec.handler(params, {})
            self.assertFalse(out["ok"], name)
            self.assertTrue(out.get("needs_user"), name)
            self.assertEqual(out.get("status"), "manual_handoff", name)

    def test_google_oauth_files_protected_and_nested_policy_paths_blocked(self) -> None:
        for fn in ("google_token.json", "google_credentials.json"):
            prot, _why = permission_policy.is_protected_path(Path("C:/outside_aero") / fn)
            self.assertTrue(prot, fn)
            self.assertIsNotNone(mcp_client._SECRET_FILE_RE.search(fn))

        eng = policy_engine.CentralPolicyEngine()
        act = DesktopAction(
            action_id="a1",
            session_id="s1",
            origin="cli",
            verb="click",
            target=DesktopTarget(
                kind=TargetKind.WIN32,
                binding=WindowBinding(
                    hwnd=1,
                    process_exe="notepad.exe",
                    title_fingerprint=WindowBinding.title_hash("Notepad"),
                    rect_screen=(0, 0, 800, 600),
                ),
            ),
            params={"file_path": str(Path("C:/outside_aero/google_token.json"))},
            risk_level=RiskLevel.READONLY,
        )
        dec = eng.evaluate(act, live_title="Notepad", live_process_exe="notepad.exe")
        self.assertFalse(dec.allowed)
        self.assertEqual(dec.status, "blocked_policy")

        ok_off, _msg = office_studio._validate_office_path(Path("C:/outside_aero/google_token.json"), for_write=True)
        self.assertFalse(ok_off)

    def test_is_protected_path_blocks_junction_and_resolved_aero_home(self) -> None:
        logical_aero = Path.home() / ".aero" / "card.png"
        prot_logical, why_logical = permission_policy.is_protected_path(logical_aero)
        self.assertTrue(prot_logical, why_logical)
        self.assertIn(".aero", why_logical)

        real_aero_home = (Path.home() / ".aero").resolve(strict=False)
        prot_real, why_real = permission_policy.is_protected_path(real_aero_home / "card.png")
        self.assertTrue(prot_real, why_real)
        self.assertIn(".aero", why_real)

        # Lexical path protection still catches ~/.aero even when resolve() redirects elsewhere.
        with mock.patch("pathlib.Path.resolve", return_value=Path("D:/redirected_home/card.png")):
            prot_mock, why_mock = permission_policy.is_protected_path(logical_aero)
        self.assertTrue(prot_mock, why_mock)
        self.assertIn(".aero", why_mock)

    def test_gcal_create_event_requires_explicit_approval(self) -> None:
        with mock.patch.object(google_workspace, "calendar_create_event") as mk_create:
            res = google_workspace._adapt_gcal_create_event(
                {"summary": "Sync", "start_iso": "2026-12-22T10:00:00Z", "end_iso": "2026-12-22T11:00:00Z"},
                {},
            )
        self.assertFalse(res["ok"])
        self.assertEqual(res["state"], "approval_required")
        mk_create.assert_not_called()

    def test_xml_xxe_doctype_and_size_guards(self) -> None:
        evil = '<!DOCTYPE foo [<!ENTITY xxe "boom">]><rss><channel><item><title>&xxe;</title></item></channel></rss>'
        with self.assertRaises(ValueError):
            news.parse_google_news_xml(evil)
        with self.assertRaises(ValueError):
            auto_apply_engine.parse_rss_job_feed(evil)
        huge = "<rss>" + ("a" * (2 * 1024 * 1024 + 10)) + "</rss>"
        with self.assertRaises(ValueError):
            news.parse_google_news_xml(huge)
        with self.assertRaises(ValueError):
            auto_apply_engine.parse_rss_job_feed(huge)

        good_rss = "<rss><channel><item><title>AI News - Example</title><link>https://example.com</link></item></channel></rss>"
        items = news.parse_google_news_xml(good_rss)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["title"], "AI News")


if __name__ == "__main__":
    unittest.main()
