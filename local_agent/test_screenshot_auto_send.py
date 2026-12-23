"""Offline tests for strict opt-in verified screenshot auto-send (Option B)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

from local_agent import cdp_client, user_config
from local_agent.executor import WindowsExecutor
from local_agent.models import Intent


class _FakeKS:
    def __init__(self, stopped: bool = False) -> None:
        self.stopped = stopped


class TestScreenshotAutoSendOptIn(unittest.TestCase):
    def test_user_config_defaults_false_and_requires_strict_bool_true(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "user.json"
            self.assertFalse(user_config.screenshot_auto_send(p))

            # Non-boolean truthy strings must NOT silently enable external upload.
            p.write_text(json.dumps({"screenshot_auto_send": "true"}), encoding="utf-8")
            self.assertFalse(user_config.screenshot_auto_send(p))

            p.write_text(json.dumps({"screenshot_auto_send": True}), encoding="utf-8")
            self.assertTrue(user_config.screenshot_auto_send(p))

    def test_cdp_verify_and_send_happy_path_and_auth_block(self) -> None:
        fake_targets = [
            {
                "type": "page",
                "url": "https://chatgpt.com/c/123",
                "title": "ChatGPT",
                "webSocketDebuggerUrl": "ws://127.0.0.1:9222/devtools/page/1",
            }
        ]
        eval_seq = [
            # 1. Inspect host, auth wall, password field, composer, initial attachment count
            (True, json.dumps({"url": "https://chatgpt.com/c/123", "title": "ChatGPT", "has_pw": False, "auth_wall": False, "composer_ok": True, "attachments": 0}), ""),
            # 2. Focus composer
            (True, True, ""),
            # 3. Poll upload & send button -> attachment appeared and send button enabled
            (True, json.dumps({"attachments": 1, "send_ready": True}), ""),
            # 4. Click verified send button
            (True, True, ""),
        ]
        pasted = []
        with (
            mock.patch.object(cdp_client, "probe_cdp", return_value=fake_targets),
            mock.patch.object(cdp_client, "_cdp_eval", side_effect=eval_seq),
        ):
            res = cdp_client.verify_and_send_ai_screenshot(
                "chatgpt.com",
                paste_fn=lambda: (pasted.append(True), True)[1],
                killswitch=_FakeKS(False),
                max_wait_s=1.0,
            )
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["stage"], "sent")
        self.assertTrue(res["pasted"])
        self.assertTrue(res["sent"])
        self.assertTrue(res["verified_upload"])
        self.assertEqual(pasted, [True])

        # Auth wall / password field MUST fail closed before paste!
        auth_seq = [
            (True, json.dumps({"url": "https://chatgpt.com/auth/login", "title": "Sign in", "has_pw": True, "auth_wall": True, "composer_ok": False, "attachments": 0}), ""),
        ]
        pasted2 = []
        with (
            mock.patch.object(cdp_client, "probe_cdp", return_value=fake_targets),
            mock.patch.object(cdp_client, "_cdp_eval", side_effect=auth_seq),
        ):
            bad = cdp_client.verify_and_send_ai_screenshot(
                "chatgpt.com",
                paste_fn=lambda: (pasted2.append(True), True)[1],
                killswitch=_FakeKS(False),
                max_wait_s=0.5,
            )
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["stage"], "blocked_auth")
        self.assertEqual(pasted2, [])

        # Wrong host MUST fail closed before paste!
        evil_targets = [
            {
                "type": "page",
                "url": "https://evil.example.com/chatgpt.com",
                "title": "ChatGPT",
                "webSocketDebuggerUrl": "ws://127.0.0.1:9222/devtools/page/2",
            }
        ]
        pasted3 = []
        with (
            mock.patch.object(cdp_client, "probe_cdp", return_value=evil_targets),
            mock.patch.object(cdp_client, "_cdp_eval", side_effect=[(True, json.dumps({"url": "https://evil.example.com/chatgpt.com", "title": "ChatGPT", "has_pw": False, "auth_wall": False, "composer_ok": True, "attachments": 0}), "")]),
        ):
            wrong = cdp_client.verify_and_send_ai_screenshot(
                "chatgpt.com",
                paste_fn=lambda: (pasted3.append(True), True)[1],
                killswitch=_FakeKS(False),
                max_wait_s=0.5,
            )
        self.assertFalse(wrong["ok"])
        self.assertEqual(wrong["stage"], "wrong_host")
        self.assertEqual(pasted3, [])

    def test_cdp_unverified_upload_stops_before_send_and_killswitch_aborts(self) -> None:
        fake_targets = [
            {
                "type": "page",
                "url": "https://chatgpt.com/",
                "title": "ChatGPT",
                "webSocketDebuggerUrl": "ws://127.0.0.1:9222/devtools/page/1",
            }
        ]
        n_poll = {"i": 0}

        def _fake_poll_eval(_ws, _expr, timeout_s=3.0):
            n_poll["i"] += 1
            if n_poll["i"] == 1:
                return True, json.dumps({"url": "https://chatgpt.com/", "title": "ChatGPT", "has_pw": False, "auth_wall": False, "composer_ok": True, "attachments": 0}), ""
            if n_poll["i"] == 2:
                return True, True, ""
            return True, json.dumps({"attachments": 0, "send_ready": False}), ""

        clock = {"t": 0.0}

        def _fake_sleep(dt: float) -> None:
            clock["t"] += dt

        with (
            mock.patch.object(cdp_client, "probe_cdp", return_value=fake_targets),
            mock.patch.object(cdp_client, "_cdp_eval", side_effect=_fake_poll_eval),
            mock.patch("time.monotonic", side_effect=lambda: clock["t"]),
            mock.patch("time.sleep", side_effect=_fake_sleep),
        ):
            res = cdp_client.verify_and_send_ai_screenshot(
                "chatgpt.com",
                paste_fn=lambda: True,
                killswitch=_FakeKS(False),
                max_wait_s=0.25,
            )
        self.assertFalse(res["ok"])
        self.assertEqual(res["stage"], "pasted_only")
        self.assertTrue(res["pasted"])
        self.assertFalse(res["sent"])

        # KillSwitch triggered during upload poll aborts immediately without clicking Send.
        ks = _FakeKS(False)
        calls = {"n": 0}

        def fake_eval(_ws, _expr, timeout_s=3.0):
            calls["n"] += 1
            if calls["n"] == 1:
                return True, json.dumps({"url": "https://chatgpt.com/", "title": "ChatGPT", "has_pw": False, "auth_wall": False, "composer_ok": True, "attachments": 0}), ""
            if calls["n"] == 2:
                return True, True, ""
            ks.stopped = True
            return True, json.dumps({"attachments": 1, "send_ready": True}), ""

        with (
            mock.patch.object(cdp_client, "probe_cdp", return_value=fake_targets),
            mock.patch.object(cdp_client, "_cdp_eval", side_effect=fake_eval),
        ):
            aborted = cdp_client.verify_and_send_ai_screenshot(
                "chatgpt.com",
                paste_fn=lambda: True,
                killswitch=ks,
                max_wait_s=1.0,
            )
        self.assertFalse(aborted["ok"])
        self.assertEqual(aborted["stage"], "cancelled")
        self.assertFalse(aborted["sent"])

    def test_executor_opt_in_blocks_background_sensitive_window_masks_pw_and_sends_verified(self) -> None:
        ex = WindowsExecutor(killswitch=_FakeKS(False))
        intent = Intent("screenshot_to_ai", target="chatgpt", args={"url": "https://chatgpt.com/", "label": "ChatGPT"}, confirm=True)

        # 1. Opt-in ON + sensitive window ANYWHERE on monitor -> MUST block BEFORE capture/clipboard!
        with (
            mock.patch("local_agent.user_config.screenshot_auto_send", return_value=True),
            mock.patch("local_agent.live_capture.has_sensitive_window_on_monitor", return_value=(True, "sensitive_visible_window")),
            mock.patch("local_agent.screen_find.capture_screen_frame", side_effect=AssertionError("Must not capture")),
            mock.patch("local_agent.screen_find.write_clipboard_image_png", side_effect=AssertionError("Must not copy")),
        ):
            blk = ex.run_one(intent, confirmed=True, reply_lang="en")
        self.assertFalse(blk.ok)
        self.assertEqual(blk.action_taken, "screenshot_to_ai_blocked")

        # 2. Opt-in ON + safe monitor + password rect masked + CDP verified send -> sent!
        img = Image.new("RGB", (100, 80), (200, 200, 200))
        with (
            mock.patch("local_agent.user_config.screenshot_auto_send", return_value=True),
            mock.patch("local_agent.live_capture.has_sensitive_window_on_monitor", return_value=(False, "")),
            mock.patch("local_agent.screen_find.capture_screen_frame", return_value=(img, 0, 0)),
            mock.patch("local_agent.executor._foreground_info", return_value=(55, "Notepad")),
            mock.patch("local_agent.screen_find.uia_password_rects_checked", return_value=([{"x": 10, "y": 10, "w": 30, "h": 20}], True, "")),
            mock.patch("local_agent.screen_find.write_clipboard_image_png", return_value=True) as mk_clip,
            mock.patch("local_agent.window_reuse.find_matching_browser_tab", return_value={"hwnd": 101, "title": "ChatGPT"}),
            mock.patch("local_agent.window_reuse.focus_and_restore", return_value=True),
            mock.patch("local_agent.cdp_client.verify_and_send_ai_screenshot", return_value={"ok": True, "stage": "sent", "pasted": True, "sent": True, "verified_upload": True}),
        ):
            ok_res = ex.run_one(intent, confirmed=True, reply_lang="en")
        self.assertTrue(ok_res.ok)
        self.assertTrue(ok_res.verified)
        self.assertEqual(ok_res.action_taken, "screenshot_to_ai_sent")
        # Confirm password rect pixel was masked black before clipboard copy!
        copied_img = mk_clip.call_args.args[0]
        self.assertEqual(copied_img.getpixel((15, 15)), (0, 0, 0))

        # 3. Opt-in ON but CDP unavailable -> honest clipboard-only fallback (NEVER blind Ctrl+V / Enter!).
        with (
            mock.patch("local_agent.user_config.screenshot_auto_send", return_value=True),
            mock.patch("local_agent.live_capture.has_sensitive_window_on_monitor", return_value=(False, "")),
            mock.patch("local_agent.screen_find.capture_screen_frame", return_value=(Image.new("RGB", (60, 40), (1, 2, 3)), 0, 0)),
            mock.patch("local_agent.executor._foreground_info", return_value=(55, "Notepad")),
            mock.patch("local_agent.screen_find.uia_password_rects_checked", return_value=([], True, "")),
            mock.patch("local_agent.screen_find.write_clipboard_image_png", return_value=True),
            mock.patch("local_agent.window_reuse.find_matching_browser_tab", return_value={"hwnd": 101, "title": "ChatGPT"}),
            mock.patch("local_agent.window_reuse.focus_and_restore", return_value=True),
            mock.patch("local_agent.cdp_client.verify_and_send_ai_screenshot", return_value={"ok": False, "stage": "cdp_unavailable", "pasted": False, "sent": False, "error": "CDP unavailable"}),
            mock.patch.object(ex, "_press_combo", side_effect=AssertionError("Must never blind-paste without CDP verification")),
        ):
            fb = ex.run_one(intent, confirmed=True, reply_lang="en")
        self.assertTrue(fb.ok)
        self.assertFalse(fb.verified)
        self.assertEqual(fb.action_taken, "screenshot_to_ai_handoff")
        self.assertIn("9222", fb.message)


if __name__ == "__main__":
    unittest.main()
