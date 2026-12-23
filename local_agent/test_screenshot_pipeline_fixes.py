"""Regression tests for local screenshot routing, clarification recovery, UIA decoupling, and COM worker recovery."""

from __future__ import annotations

import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

from local_agent import screen_find, uia_com
from local_agent.app_index import AppIndex
from local_agent.brain import AeroBrain
from local_agent.executor import WindowsExecutor
from local_agent.memory import MemoryStore
from local_agent.models import Intent
from local_agent.router import IntentRouter, combine_clarification_reply


class TestScreenshotPipelineFixes(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.root = root
        self.brain = AeroBrain(env_path=root / ".env", config_path=root / "b.json", environ={}, mode="ollama")
        self.memory = MemoryStore(path=root / "m.sqlite")
        self.router = IntentRouter(AppIndex(), brain=self.brain, memory=self.memory)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_01_hindi_screenshot_command(self) -> None:
        phrases = [
            "नहीं करना है, बस स्क्रीनशॉट लेना है।",
            "नहीं करना है, बस स्क्रीम सोट लेना है",
            "स्क्रीम सोट लो",
            "स्क्रीनशॉट लो",
            "स्क्रीनशॉट लेना है",
            "स्क्रीन शॉट ले लो",
        ]
        for text in phrases:
            with self.subTest(text=text):
                with mock.patch.object(self.brain, "ask_json", side_effect=AssertionError("LLM must not run")):
                    out = self.router.route_with_llm(text)
                self.assertEqual(len(out), 1)
                self.assertEqual((out[0].kind, out[0].target), ("take_screenshot", "local"))
                self.assertFalse(out[0].args.get("share"))
                self.assertFalse(out[0].args.get("upload"))
                self.assertFalse(out[0].args.get("send_external"))

    def test_02_hinglish_screenshot_command(self) -> None:
        phrases = [
            "Jo screen par dikh raha hai uska screenshot le lo.",
            "Jho screen pere dekh raye, uska screen shot lelayda hai. Lelay jajatokan.",
            "screenshot lo",
            "screen shot le lo",
            "current screen capture karo",
            "bas screenshot lena hai",
        ]
        for text in phrases:
            with self.subTest(text=text):
                with mock.patch.object(self.brain, "ask_json", side_effect=AssertionError("LLM must not run")):
                    out = self.router.route_with_llm(text)
                self.assertEqual(len(out), 1)
                self.assertEqual((out[0].kind, out[0].target), ("take_screenshot", "local"))
                self.assertEqual(out[0].args.get("destination"), "local")
                self.assertFalse(out[0].args.get("share"))

    def test_03_screenshot_without_sharing(self) -> None:
        phrases = [
            "screenshot lekar send mat karna",
            "take screenshot without sharing",
            "save screenshot locally",
            "screenshot lo, whatsapp par send mat karo",
        ]
        for text in phrases:
            with self.subTest(text=text):
                out = self.router.route(text)
                self.assertEqual(len(out), 1)
                self.assertEqual((out[0].kind, out[0].target), ("take_screenshot", "local"))
                self.assertFalse(out[0].args.get("share"))
                self.assertFalse(out[0].args.get("upload"))
                self.assertFalse(out[0].args.get("send_external"))

        # Explicit positive AI send still routes to screenshot_to_ai (never hijacked).
        ai_out = self.router.route("take screenshot and send to chatgpt")
        self.assertEqual([i.kind for i in ai_out], ["screenshot_to_ai"])
        self.assertTrue(ai_out[0].confirm)

    def test_04_clarification_followed_by_local_screenshot(self) -> None:
        # Step 1: ambiguous "take screenshot and send" asks screenshot_dest.
        first = self.router.route("Now take screenshot and send")
        self.assertEqual(first[0].kind, "ask_user")
        self.assertEqual(first[0].args.get("slot"), "screenshot_dest")

        # Step 2: every negative / local-only follow-up merges to local capture (never send!).
        for reply in ("नहीं करना है, बस स्क्रीनशॉट लेना है।", "send mat karna", "save locally", "don't send"):
            with self.subTest(reply=reply):
                merged = combine_clarification_reply("Now take screenshot and send", "screenshot_dest", reply)
                self.assertEqual(merged, "save screenshot locally")
                with mock.patch.object(self.brain, "ask_json", side_effect=AssertionError("LLM must not run")):
                    routed = self.router.route_with_llm(merged)
                self.assertEqual(len(routed), 1)
                self.assertEqual((routed[0].kind, routed[0].target), ("take_screenshot", "local"))
                self.assertFalse(routed[0].args.get("share"))

    def test_05_uia_com_worker_limit_recovers_and_skips_uia_for_screenshot(self) -> None:
        worker = uia_com._ComUiaWorker()
        release = threading.Event()
        entered = threading.Event()

        class _SlowEngine:
            def execute(self, _payload, timeout_s=1.0):
                entered.set()
                release.wait(timeout=1.5)
                return ["0|0|10|10|20|20|Button|OK"]

        with mock.patch.object(uia_com, "_create_com_uia_engine", side_effect=lambda: _SlowEngine()):
            # Saturate both zombie slots with truly hung calls.
            lines1, err1 = worker.request({"op": "uia_find", "fg": 1}, timeout_s=0.1)
            self.assertIsNone(lines1)
            self.assertEqual(err1, "com_timeout")

            lines2, err2 = worker.request({"op": "uia_find", "fg": 1}, timeout_s=0.1)
            self.assertIsNone(lines2)
            self.assertEqual(err2, "com_timeout")

            # While both zombie threads are still alive, backpressure returns com_worker_limit_reached.
            lines3, err3 = worker.request({"op": "uia_find", "fg": 1}, timeout_s=0.1)
            self.assertIsNone(lines3)
            self.assertEqual(err3, "com_worker_limit_reached")

            # Once hung COM calls finish, worker pool MUST auto-recover instead of staying bricked!
            release.set()
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and worker._zombie_count > 0:
                time.sleep(0.02)
            self.assertEqual(worker._zombie_count, 0)

            ok_lines, ok_err = worker.request({"op": "uia_find", "fg": 1}, timeout_s=1.0)
            self.assertEqual(ok_err, "")
            self.assertEqual(ok_lines, ["0|0|10|10|20|20|Button|OK"])
        worker.close()

        # Also prove _build_llm_context never calls UIA get_screen_context for screenshot requests.
        with (
            mock.patch("local_agent.router.get_screen_context", side_effect=AssertionError("UIA must not run for screenshot")),
            mock.patch("local_agent.router.get_foreground_title", return_value="Notepad"),
        ):
            self.router._build_llm_context("बस स्क्रीनशॉट लेना है")

    def test_06_wgc_fallback_to_mss(self) -> None:
        fake_img = Image.new("RGB", (64, 48), (12, 34, 56))
        out_dir = self.root / "shots"

        class _DeadWgc:
            def __init__(self, **_kw):
                self.buffer = mock.MagicMock()

            def start(self, *_a, **_kw):
                return False

            def stop(self):
                pass

        with (
            mock.patch("local_agent.permission_policy.is_protected_path", side_effect=lambda p: (False, "") if str(p).startswith(str(self.root)) else (True, "blocked")),
            mock.patch("local_agent.live_capture.default_wgc_bridge_exe", return_value="fake.exe"),
            mock.patch("local_agent.live_capture.WgcBridgeBackend", _DeadWgc),
            mock.patch("local_agent.screen_find._is_capture_blocked", return_value=False),
            mock.patch("local_agent.screen_find.get_foreground_title", return_value="Notepad"),
            mock.patch("local_agent.screen_context._get_foreground_process_name", return_value="notepad.exe"),
            mock.patch("local_agent.screen_find.capture_screen_frame", return_value=(fake_img, 0, 0)),
        ):
            res = screen_find.capture_and_save_screenshot(out_dir=out_dir, allow_sensitive=False, prefer_wgc=True)

        self.assertTrue(res["ok"], res)
        self.assertEqual(res["backend"], "mss")
        self.assertTrue(Path(res["path"]).is_file())
        self.assertFalse(res["share"])
        self.assertFalse(res["upload"])

    def test_07_sensitive_window_blocks_capture(self) -> None:
        out_dir = self.root / "shots_sens"
        with (
            mock.patch("local_agent.screen_find._is_capture_blocked", return_value=False),
            mock.patch("local_agent.screen_find.get_foreground_title", return_value="1Password - Vault"),
            mock.patch("local_agent.screen_context._get_foreground_process_name", return_value="1password.exe"),
            mock.patch("local_agent.screen_find.capture_screen_frame", side_effect=AssertionError("MSS must not run")),
            mock.patch("local_agent.live_capture.WgcBridgeBackend", side_effect=AssertionError("WGC must not run")),
        ):
            res = screen_find.capture_and_save_screenshot(out_dir=out_dir, allow_sensitive=False, prefer_wgc=True)

        self.assertFalse(res["ok"])
        self.assertTrue(res["blocked"])
        self.assertEqual(res["reason"], "sensitive_window")
        self.assertFalse(out_dir.exists())

    def test_08_screenshot_artifact_verification(self) -> None:
        fake_img = Image.new("RGB", (120, 80), (90, 120, 200))
        out_dir = self.root / "verified_shots"
        with (
            mock.patch("local_agent.permission_policy.is_protected_path", side_effect=lambda p: (False, "") if str(p).startswith(str(self.root)) else (True, "blocked")),
            mock.patch("local_agent.screen_find._is_capture_blocked", return_value=False),
            mock.patch("local_agent.screen_find.get_foreground_title", return_value="Notepad"),
            mock.patch("local_agent.screen_context._get_foreground_process_name", return_value="notepad.exe"),
            mock.patch("local_agent.screen_find.capture_screen_frame", return_value=(fake_img, 0, 0)),
        ):
            res = screen_find.capture_and_save_screenshot(out_dir=out_dir, allow_sensitive=False, prefer_wgc=False)

        self.assertTrue(res["ok"], res)
        saved = Path(res["path"])
        self.assertTrue(saved.is_file())
        self.assertGreater(res["size_bytes"], 0)
        self.assertEqual((res["width"], res["height"]), (120, 80))
        with Image.open(saved) as im:
            self.assertEqual(im.size, (120, 80))

    def test_09_executor_no_cloud_upload_or_external_send(self) -> None:
        ex = WindowsExecutor()
        saved_path = str(self.root / "local_only.png")
        fake_res = {
            "ok": True,
            "blocked": False,
            "reason": "",
            "path": saved_path,
            "width": 640,
            "height": 360,
            "size_bytes": 1234,
            "backend": "mss",
            "destination": "local",
            "share": False,
            "upload": False,
            "send_external": False,
        }
        intent = Intent(
            "take_screenshot",
            target="local",
            args={"destination": "local", "share": False, "upload": False, "send_external": False},
            raw_text="bas screenshot lena hai",
        )
        with (
            mock.patch("local_agent.screen_find.capture_and_save_screenshot", return_value=fake_res) as mk_cap,
            mock.patch("local_agent.screen_find.write_clipboard_image_png", side_effect=AssertionError("Must not copy to clipboard")),
            mock.patch.object(ex, "_screenshot_to_ai", side_effect=AssertionError("Must not invoke AI share")),
            mock.patch.object(ex, "_open_url", side_effect=AssertionError("Must not open external URL")),
        ):
            out = ex.run_one(intent, reply_lang="hinglish")

        self.assertTrue(out.ok)
        self.assertTrue(out.verified)
        self.assertEqual(out.action_taken, "take_screenshot_local")
        self.assertIn("local_only.png", out.message)
        mk_cap.assert_called_once()
        self.assertFalse(out.data["share"])
        self.assertFalse(out.data["upload"])
        self.assertFalse(out.data["send_external"])


if __name__ == "__main__":
    unittest.main()
