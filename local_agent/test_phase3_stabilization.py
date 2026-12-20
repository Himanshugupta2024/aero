"""Aero 3.0 Stabilization Phase 3 regression tests."""

from __future__ import annotations

import unittest
from unittest import mock

from local_agent import ide_relay, window_reuse
from local_agent.router import IntentRouter


class TestFocusAndRestoreHonesty(unittest.TestCase):
    def test_set_foreground_failure_returns_false(self) -> None:
        u32 = mock.Mock()
        u32.IsIconic.return_value = 0
        u32.SetForegroundWindow.return_value = 0
        u32.GetForegroundWindow.return_value = 999
        with mock.patch.object(window_reuse.ctypes, "windll", mock.Mock(user32=u32)), mock.patch.object(
            window_reuse.time, "sleep"
        ):
            self.assertFalse(window_reuse.focus_and_restore(1234))

    def test_incorrect_foreground_hwnd_returns_false(self) -> None:
        u32 = mock.Mock()
        u32.IsIconic.return_value = 0
        u32.SetForegroundWindow.return_value = 1
        u32.GetForegroundWindow.return_value = 5678
        with mock.patch.object(window_reuse.ctypes, "windll", mock.Mock(user32=u32)), mock.patch.object(
            window_reuse.time, "sleep"
        ):
            self.assertFalse(window_reuse.focus_and_restore(1234))

    def test_minimized_window_restores_and_verifies_foreground(self) -> None:
        u32 = mock.Mock()
        u32.IsIconic.return_value = 1
        u32.SetForegroundWindow.return_value = 1
        u32.GetForegroundWindow.side_effect = [999, 1234]
        with mock.patch.object(window_reuse.ctypes, "windll", mock.Mock(user32=u32)), mock.patch.object(
            window_reuse.time, "sleep"
        ):
            self.assertTrue(window_reuse.focus_and_restore(1234))
        u32.ShowWindow.assert_called_once_with(1234, window_reuse._SW_RESTORE)

        u32_fail = mock.Mock()
        u32_fail.IsIconic.return_value = 1
        u32_fail.SetForegroundWindow.return_value = 0
        u32_fail.GetForegroundWindow.return_value = 999
        with mock.patch.object(window_reuse.ctypes, "windll", mock.Mock(user32=u32_fail)), mock.patch.object(
            window_reuse.time, "sleep"
        ):
            self.assertFalse(window_reuse.focus_and_restore(1234))
        u32_fail.ShowWindow.assert_called_once_with(1234, window_reuse._SW_RESTORE)


class TestConversationIdentityAndWrongProcess(unittest.TestCase):
    def test_wrong_process_blocked_before_probe_or_write(self) -> None:
        with mock.patch.object(
            ide_relay, "_hwnd_title_and_proc", return_value=("aero-public - Antigravity IDE", "chrome.exe")
        ):
            res = ide_relay.send_ide_reply(444, "hello", explicit_send=True)
        self.assertFalse(res["ok"])
        self.assertEqual(res["state"], "blocked")
        self.assertEqual(res["error"], "process_mismatch")

    def test_empty_conv_title_fingerprint_blocks_switched_chat_tab(self) -> None:
        win = [{"hwnd": 555, "title": "aero-public - Antigravity IDE", "proc": "antigravity ide.exe", "minimized": False}]
        probe_chat_a = {
            "ok": True,
            "window_title": "aero-public - Antigravity IDE",
            "process": "antigravity ide.exe",
            "conversation_title": "",
            "has_input_box": True,
            "input_value_len": 0,
            "response_actions_count": 2,
            "user_turn_count": 2,
            "has_stop_cue": False,
            "chat_panel_verified": True,
            "text": "Chat A finished refactoring module alpha cleanly.",
        }
        r_a = ide_relay.read_last_response(
            windows=win,
            uia_probe_fn=lambda *_a, **_kw: probe_chat_a,
            sleep_fn=lambda _s: None,
        )
        self.assertTrue(r_a["ok"])
        self.assertTrue(r_a["conversation_fingerprint"])

        # Same window title + same hwnd + empty conversation_title, but user switched to Chat B.
        probe_chat_b = dict(probe_chat_a, text="Chat B unrelated discussion about database backups.")
        wrote = {"hit": False}
        s_res = ide_relay.send_ide_reply(
            555,
            "Sounds good, proceed.",
            explicit_send=True,
            expected_win_title="aero-public - Antigravity IDE",
            expected_conversation_fingerprint=r_a["conversation_fingerprint"],
            probe_fn=lambda *_a, **_kw: probe_chat_b,
            write_fn=lambda *_a, **_kw: (wrote.__setitem__("hit", True) or {"ok": True}),
            foreground_fn=lambda: 555,
            sleep_fn=lambda _s: None,
        )
        self.assertFalse(s_res["ok"])
        self.assertEqual(s_res["state"], "blocked")
        self.assertEqual(s_res["error"], "conversation_fingerprint_mismatch")
        self.assertFalse(wrote["hit"])

    def test_verify_submission_empty_conv_title_rejects_turn_advance_without_prefix(self) -> None:
        v = ide_relay.verify_ide_submission(
            555,
            "Unique approved reply text",
            prev_user_turn_count=1,
            expected_win_title="aero-public - Antigravity IDE",
            probe_fn=lambda *_a, **_kw: {
                "ok": True,
                "window_title": "aero-public - Antigravity IDE",
                "conversation_title": "",
                "input_value_len": 0,
                "user_turn_count": 2,
                "has_stop_cue": True,
                "text": "Unrelated chat content",
            },
            timeout_s=0.0,
            sleep_fn=lambda _s: None,
        )
        self.assertFalse(v["verified"])
        self.assertEqual(v["reason"], "submit_not_confirmed")

    def test_missing_window_title_fails_closed_for_verify_and_send(self) -> None:
        # Even when caller's expected_title matches caller's expected_win_title AND prefix is visible,
        # missing live window_title + empty conversation_title MUST fail closed.
        v_missing = ide_relay.verify_ide_submission(
            555,
            "Hello Aero IDE reply",
            prev_user_turn_count=1,
            expected_title="Aero Fix Session",
            expected_win_title="Aero Fix Session - Antigravity IDE",
            probe_fn=lambda *_a, **_kw: {
                "ok": True,
                "conversation_title": "",
                "window_title": "",
                "input_value_len": 0,
                "user_turn_count": 2,
                "has_stop_cue": False,
                "text": "Hello Aero IDE reply",
            },
            timeout_s=0.0,
            sleep_fn=lambda _s: None,
        )
        self.assertFalse(v_missing["verified"])
        self.assertEqual(v_missing["reason"], "window_title_missing")

        # Mismatched window_title fails closed even when prefix matches.
        v_win_bad = ide_relay.verify_ide_submission(
            555,
            "Hello Aero IDE reply",
            expected_win_title="aero-public - Antigravity IDE",
            probe_fn=lambda *_a, **_kw: {
                "ok": True,
                "conversation_title": "",
                "window_title": "other-repo - Antigravity IDE",
                "input_value_len": 0,
                "text": "Hello Aero IDE reply",
            },
            timeout_s=0.0,
            sleep_fn=lambda _s: None,
        )
        self.assertFalse(v_win_bad["verified"])
        self.assertEqual(v_win_bad["reason"], "window_title_mismatch")

        # Mismatched probe hwnd / process fail closed.
        v_hwnd = ide_relay.verify_ide_submission(
            555,
            "Hello Aero IDE reply",
            probe_fn=lambda *_a, **_kw: {
                "ok": True,
                "hwnd": 999,
                "conversation_title": "Aero Fix Session",
                "window_title": "aero-public - Antigravity IDE",
                "input_value_len": 0,
                "text": "Hello Aero IDE reply",
            },
            timeout_s=0.0,
            sleep_fn=lambda _s: None,
        )
        self.assertFalse(v_hwnd["verified"])
        self.assertEqual(v_hwnd["reason"], "hwnd_mismatch")

        v_proc = ide_relay.verify_ide_submission(
            555,
            "Hello Aero IDE reply",
            probe_fn=lambda *_a, **_kw: {
                "ok": True,
                "process": "chrome.exe",
                "conversation_title": "Aero Fix Session",
                "window_title": "aero-public - Antigravity IDE",
                "input_value_len": 0,
                "text": "Hello Aero IDE reply",
            },
            timeout_s=0.0,
            sleep_fn=lambda _s: None,
        )
        self.assertFalse(v_proc["verified"])
        self.assertEqual(v_proc["reason"], "process_mismatch")

        # send_ide_reply blocks when live window_title is missing under empty conversation_title.
        wrote = {"hit": False}
        s_no_titles = ide_relay.send_ide_reply(
            555,
            "Reply text",
            explicit_send=True,
            probe_fn=lambda *_a, **_kw: {
                "ok": True,
                "conversation_title": "",
                "window_title": "",
                "has_input_box": True,
                "input_value_len": 0,
            },
            write_fn=lambda *_a, **_kw: (wrote.__setitem__("hit", True) or {"ok": True}),
            foreground_fn=lambda: 555,
            sleep_fn=lambda _s: None,
        )
        self.assertFalse(s_no_titles["ok"])
        self.assertEqual(s_no_titles["error"], "window_title_missing")
        self.assertFalse(wrote["hit"])

        # send_ide_reply also blocks when expected_win_title is set and live window_title is empty.
        s_exp_win_missing = ide_relay.send_ide_reply(
            555,
            "Reply text",
            explicit_send=True,
            expected_win_title="aero-public - Antigravity IDE",
            probe_fn=lambda *_a, **_kw: {
                "ok": True,
                "conversation_title": "Aero Fix Session",
                "window_title": "",
                "has_input_box": True,
                "input_value_len": 0,
            },
            write_fn=lambda *_a, **_kw: (wrote.__setitem__("hit", True) or {"ok": True}),
            foreground_fn=lambda: 555,
            sleep_fn=lambda _s: None,
        )
        self.assertFalse(s_exp_win_missing["ok"])
        self.assertEqual(s_exp_win_missing["error"], "window_title_missing")
        self.assertFalse(wrote["hit"])

        # Live probe path (probe_fn=None) populates window_title & proc from _hwnd_title_and_proc.
        with mock.patch.object(
            ide_relay,
            "probe_ide_chat_uia",
            return_value={
                "ok": True,
                "conversation_title": "",
                "input_value_len": 0,
                "user_turn_count": 2,
                "text": "Hello Aero IDE reply",
            },
        ), mock.patch.object(
            ide_relay,
            "_hwnd_title_and_proc",
            return_value=("aero-public - Antigravity IDE", "antigravity ide.exe"),
        ):
            v_live_ok = ide_relay.verify_ide_submission(
                555,
                "Hello Aero IDE reply",
                expected_win_title="aero-public - Antigravity IDE",
                timeout_s=0.0,
                sleep_fn=lambda _s: None,
            )
            self.assertTrue(v_live_ok["verified"])
            self.assertEqual(v_live_ok["reason"], "ok_win_title_prefix")

        with mock.patch.object(
            ide_relay,
            "probe_ide_chat_uia",
            return_value={
                "ok": True,
                "conversation_title": "",
                "input_value_len": 0,
                "user_turn_count": 2,
                "text": "Hello Aero IDE reply",
            },
        ), mock.patch.object(
            ide_relay,
            "_hwnd_title_and_proc",
            return_value=("", "antigravity ide.exe"),
        ):
            v_live_miss = ide_relay.verify_ide_submission(
                555,
                "Hello Aero IDE reply",
                expected_win_title="aero-public - Antigravity IDE",
                timeout_s=0.0,
                sleep_fn=lambda _s: None,
            )
            self.assertFalse(v_live_miss["verified"])
            self.assertEqual(v_live_miss["reason"], "window_title_missing")


class TestHinglishJobTargetExtraction(unittest.TestCase):
    def test_location_prefix_not_included_in_job_title(self) -> None:
        r = IntentRouter()
        cases = [
            ("Mohali mein Data Analyst jobs dhundo", "Data Analyst", "Mohali"),
            ("Chandigarh me AutoCAD Designer job search karo", "AutoCAD Designer", "Chandigarh"),
            ("LinkedIn par AI engineer jobs search karo", "AI engineer", ""),
        ]
        for text, exp_role, exp_loc in cases:
            with self.subTest(text=text):
                its = r.route(text)
                self.assertEqual(len(its), 1, its)
                self.assertEqual(its[0].kind, "job_search")
                self.assertEqual(its[0].target, exp_role)
                if exp_loc:
                    self.assertEqual(its[0].args.get("location"), exp_loc)


if __name__ == "__main__":
    unittest.main()
