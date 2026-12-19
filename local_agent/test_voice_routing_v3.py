"""Aero CLI 3.0 Voice Routing & Hinglish regression tests (10 required cases)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from aero_core.safety.killswitch import KillSwitch

from local_agent import router as router_mod
from local_agent import runner
from local_agent.app_index import AppIndex
from local_agent.brain import AeroBrain
from local_agent.executor import WindowsExecutor
from local_agent.memory import MemoryStore
from local_agent.models import Intent
from local_agent.router import IntentRouter


class TestVoiceRoutingV3(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        p = Path(self._tmp.name)
        self.brain = AeroBrain(env_path=p / ".env", config_path=p / "b.json", environ={}, mode="ollama")
        self.mem = MemoryStore(path=p / "m.sqlite")
        self.router = IntentRouter(AppIndex(), brain=self.brain, memory=self.mem)
        self.ex = WindowsExecutor(overlay=None, killswitch=KillSwitch(), brain=self.brain, memory=self.mem, dup_suppress_s=3.0)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_01_duplicate_chrome_command_suppressed_and_02_already_running_focused(self) -> None:
        chrome_it = Intent("open_app", target="Google Chrome", args={"launch_target": "chrome.exe"}, raw_text="open chrome")
        fake_win = {"hwnd": 1001, "title": "New Tab - Google Chrome", "proc": "chrome.exe", "minimized": False}
        # First call when Chrome is running in background -> focuses existing window (NO relaunch!)
        with (
            mock.patch("local_agent.window_reuse.find_existing_app_window", return_value=fake_win),
            mock.patch("local_agent.window_reuse.focus_and_restore", return_value=True) as m_focus,
            mock.patch("local_agent.executor._foreground_info", return_value=(2002, "Aero")),
            mock.patch("local_agent.executor.subprocess.Popen") as m_popen,
            mock.patch("local_agent.executor.time.sleep"),
        ):
            r1 = self.ex._open_app(chrome_it)
            self.assertTrue(r1.ok)
            self.assertEqual(r1.action_taken, "focus_reuse")
            m_focus.assert_called_once_with(1001)
            m_popen.assert_not_called()

            # Second duplicate Chrome command within dup_suppress_s -> suppressed immediately (NO focus jitter, NO relaunch!)
            r2 = self.ex._open_app(chrome_it)
            self.assertTrue(r2.ok)
            self.assertEqual(r2.action_taken, "focus_reuse_suppressed")
            self.assertEqual(m_focus.call_count, 1)
            m_popen.assert_not_called()

        # Already in front -> suppressed even across window checks
        with (
            mock.patch("local_agent.window_reuse.find_existing_app_window", return_value=fake_win),
            mock.patch("local_agent.window_reuse.focus_and_restore") as m_focus2,
            mock.patch("local_agent.executor._foreground_info", return_value=(1001, "New Tab - Google Chrome")),
            mock.patch("local_agent.executor.subprocess.Popen") as m_popen2,
        ):
            r3 = self.ex._open_app(chrome_it)
            self.assertTrue(r3.ok)
            self.assertEqual(r3.action_taken, "focus_reuse_suppressed")
            m_focus2.assert_not_called()
            m_popen2.assert_not_called()

    def test_03_04_linkedin_in_chrome_variations_and_browser_ambiguity(self) -> None:
        for phrase in (
            "Open LinkedIn in Chrome.",
            "Chrome mein LinkedIn kholo.",
            "LinkedIn Chrome mein open karo.",
            "Open in LinkedIn Chrome karo.",
        ):
            with self.subTest(phrase=phrase):
                its = self.router.route(phrase)
                self.assertEqual(len(its), 1, msg=f"{phrase!r} -> {its}")
                self.assertEqual(its[0].kind, "open_url")
                self.assertEqual(router_mod.canonical_intent_label(its[0]), "browser_open_url")
                self.assertIn("linkedin.com", its[0].target)
                self.assertEqual(its[0].args.get("browser"), "Google Chrome")

        web_its = self.router.route("Open LinkedIn website.")
        self.assertEqual(len(web_its), 1)
        self.assertEqual(web_its[0].kind, "open_url")
        self.assertIn("linkedin.com", web_its[0].target)

        comp = self.router.route("Chrome kholo aur LinkedIn open karo.")
        self.assertTrue(comp)
        self.assertEqual(comp[0].kind, "open_url")
        self.assertEqual(comp[0].args.get("browser"), "Google Chrome")

        # Ambiguous generic "browser" asks which browser instead of guessing blindly
        with mock.patch.object(self.router.app_index, "resolve_browser_exe", return_value="C:/fake/browser.exe"):
            amb = self.router.route("Open LinkedIn in browser")
        self.assertEqual(len(amb), 1)
        self.assertEqual(amb[0].kind, "ask_user")
        self.assertEqual(amb[0].args.get("slot"), "browser")

    def test_05_06_07_screen_reading_aliases_and_hinglish_normalization(self) -> None:
        read_cases = (
            "Screen par kya chal raha hai?",
            "Screen pe kya dikh raha hai?",
            "Read the current screen.",
            "Is screen ko read karo.",
            "Current screen read karo.",
            "What is happening on my screen?",
            "मेरे स्क्रीन पर क्या चल रहा है बताओ।",
            "screen, screen par kya chal raha hai, batao.",
        )
        for phrase in read_cases:
            with self.subTest(phrase=phrase):
                its = self.router.route(phrase)
                self.assertEqual(len(its), 1, msg=f"{phrase!r} -> {its}")
                self.assertEqual(its[0].kind, "screen_qa")
                self.assertEqual(its[0].target, "read")
                self.assertEqual(router_mod.canonical_intent_label(its[0]), "read_screen")

        exp = self.router.route("Screen explain karo.")
        self.assertEqual(len(exp), 1)
        self.assertEqual(exp[0].kind, "screen_qa")
        self.assertEqual(exp[0].target, "explain")
        self.assertEqual(router_mod.canonical_intent_label(exp[0]), "explain_screen")

        orig, norm = router_mod.normalize_pair("मेरे स्क्रीन पर क्या चल रहा है बताओ।")
        self.assertEqual(orig, "मेरे स्क्रीन पर क्या चल रहा है बताओ।")
        self.assertIn("screen", norm)
        self.assertIn("chal", norm)
        self.assertIn("raha", norm)
        self.assertNotIn("चल", norm)

    def test_08_uncertain_open_london_chrome_asks_instead_of_guessing(self) -> None:
        orig, norm = router_mod.normalize_pair("Open London Chrome")
        self.assertIn("London", orig)
        self.assertIn("London", norm)  # Never mutates uncertain proper nouns!
        its = self.router.route("Open London Chrome")
        self.assertEqual(len(its), 1)
        self.assertEqual(its[0].kind, "ask_user")
        self.assertIn("London Chrome", its[0].target)

    def test_09_stop_listening_and_canonical_labels(self) -> None:
        its = self.router.route("Stop listening.")
        self.assertEqual(len(its), 1)
        self.assertEqual(its[0].kind, "control")
        self.assertEqual(its[0].target, "exit_voice")
        self.assertEqual(router_mod.canonical_intent_label(its[0]), "stop_listening")

        sl_its = self.router.route("go to sleep")
        self.assertEqual(len(sl_its), 1)
        self.assertEqual(router_mod.canonical_intent_label(sl_its[0]), "sleep")

    def test_10_unrelated_command_after_chrome_not_suppressed_and_log_preserves_raw_and_norm(self) -> None:
        chrome_it = Intent("open_app", target="Google Chrome", args={"launch_target": "chrome.exe"})
        note_it = Intent("open_app", target="Notepad", args={"launch_target": "notepad.exe"})
        fake_chrome = {"hwnd": 1001, "title": "Chrome", "proc": "chrome.exe", "minimized": False}
        fake_note = {"hwnd": 2002, "title": "Untitled - Notepad", "proc": "notepad.exe", "minimized": False}
        with (
            mock.patch("local_agent.window_reuse.find_existing_app_window", side_effect=[fake_chrome, fake_note]),
            mock.patch("local_agent.window_reuse.focus_and_restore", return_value=True) as m_focus,
            mock.patch("local_agent.executor._foreground_info", return_value=(999, "Aero")),
            mock.patch("local_agent.executor.time.sleep"),
        ):
            r_c = self.ex._open_app(chrome_it)
            r_n = self.ex._open_app(note_it)
        self.assertEqual(r_c.action_taken, "focus_reuse")
        self.assertEqual(r_n.action_taken, "focus_reuse")
        self.assertEqual(m_focus.call_count, 2)

        log_p = Path(self._tmp.name) / "utt.jsonl"
        runner.log_utterance(
            "मेरे स्क्रीन पर क्या चल रहा है बताओ।",
            source="standby",
            intents=[],
            ok=True,
            status="ok",
            raw_text="मेरे स्क्रीन पर क्या चल रहा है बताओ।",
            normalized_text=router_mod.normalize_spoken("मेरे स्क्रीन पर क्या चल रहा है बताओ।"),
            path=log_p,
        )
        row = json.loads(log_p.read_text(encoding="utf-8").strip())
        self.assertIn("normalized_text", row)
        self.assertIn("chal raha", row["normalized_text"])


if __name__ == "__main__":
    unittest.main()
