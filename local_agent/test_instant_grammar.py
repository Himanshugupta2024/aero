"""Offline correctness, safety-bailout, and ~1 ms latency tests for instant_grammar.py."""

from __future__ import annotations

import statistics
import time
import unittest

from local_agent.models import AppEntry
from local_agent.router import IntentRouter


class _FakeAppIndex:
    def __init__(self) -> None:
        self.entries = {
            "chrome": AppEntry("Google Chrome", r"C:\Program Files\Google\Chrome\Application\chrome.exe", "start_menu"),
            "google chrome": AppEntry("Google Chrome", r"C:\Program Files\Google\Chrome\Application\chrome.exe", "start_menu"),
            "notepad": AppEntry("Notepad", "notepad.exe", "path"),
            "calculator": AppEntry("Calculator", "calc.exe", "path"),
            "calc": AppEntry("Calculator", "calc.exe", "path"),
            "vscode": AppEntry("Visual Studio Code", "code.exe", "path"),
        }

    def resolve_app(self, name: str):
        return self.entries.get((name or "").strip().lower())

    def resolve_url(self, _raw: str):
        return None

    def resolve_folder(self, _raw: str, **_kwargs):
        return None

    def canonical_browser(self, name: str):
        low = (name or "").lower()
        return "chrome" if "chrome" in low else None


class TestInstantGrammar(unittest.TestCase):
    def test_en_hinglish_hi_hits(self) -> None:
        from local_agent.instant_grammar import match_instant_grammar

        idx = _FakeAppIndex()
        cases = [
            ("mute", "", "volume", "mute"),
            ("unmute", "", "volume", "mute"),
            ("awaz band karo", "", "volume", "mute"),
            ("आवाज बंद करो", "", "volume", "mute"),
            ("volume 50%", "", "volume", "set"),
            ("volume 50 percent", "", "volume", "set"),
            ("set volume to 35%", "", "volume", "set"),
            ("volume up", "", "volume", "up"),
            ("volume down", "", "volume", "down"),
            ("awaz badhao", "", "volume", "up"),
            ("awaz kam karo", "", "volume", "down"),
            ("आवाज कम करो", "", "volume", "down"),
            ("open chrome", "", "open_app", "Google Chrome"),
            ("chrome kholo", "", "open_app", "Google Chrome"),
            ("open notepad", "", "open_app", "Notepad"),
            ("scroll down", "", "scroll", ""),
            ("scroll up 3", "", "scroll", ""),
            ("scroll down 3", "", "scroll", ""),
            ("neeche scroll karo", "", "scroll", ""),
            ("upar scroll karo", "", "scroll", ""),
            ("page down", "", "scroll", ""),
            ("page up", "", "scroll", ""),
            ("next tab", "", "hotkey", "control+tab"),
            ("previous tab", "", "hotkey", "control+shift+tab"),
            ("zoom in", "", "hotkey", "control+="),
            ("zoom out", "", "hotkey", "control+-"),
            ("go back", "Google Chrome", "hotkey", "alt+left"),
            ("reload page", "Google Chrome", "hotkey", "control+r"),
            ("new tab", "Google Chrome", "hotkey", "control+t"),
            ("find on page", "Microsoft Edge", "hotkey", "control+f"),
            ("undo", "Notepad", "hotkey", "control+z"),
            ("stop listening", "", "control", "exit_voice"),
            ("go to sleep", "", "control", "sleep_voice"),
        ]
        for text, active_app, kind, target in cases:
            with self.subTest(text=text, active_app=active_app):
                res = match_instant_grammar(text, app_index=idx, active_app=active_app)
                self.assertIsNotNone(res, msg=f"Expected instant match for {text!r}")
                self.assertEqual(len(res), 1)
                self.assertEqual(res[0].kind, kind)
                if target:
                    self.assertEqual(res[0].target, target)
                if text in {"volume 50%", "volume 50 percent"}:
                    self.assertEqual(res[0].args.get("level"), 50)
                if text == "scroll down 3":
                    self.assertLess(res[0].args.get("dy", 0), 0)
                if text == "scroll up 3":
                    self.assertGreater(res[0].args.get("dy", 0), 0)

    def test_safety_and_ambiguity_bailouts(self) -> None:
        from local_agent.instant_grammar import match_instant_grammar

        idx = _FakeAppIndex()
        must_bail = [
            "open chrome and send email",
            "open chrome then open notepad",
            "open notepad, type hello",
            "delete all files",
            "password is mysecretpassword",
            "otp 123456",
            "transfer 5000 rupees",
            "send whatsapp to rahul",
            "go back",  # unknown active app -> browser-only shortcut must bail
            "go back",  # checked below with notepad too
            "reload page",  # unknown active app
            "open nonexistentappxyz",
            "open chrome and check chatgpt",
            "volume 50% and mute",
            "click delete button",
            "type hello world",  # typing goes through full router/policy
            "",
            "   ",
        ]
        for text in must_bail:
            with self.subTest(text=text):
                self.assertIsNone(match_instant_grammar(text, app_index=idx, active_app=""))

        # Browser-only shortcut inside non-browser MUST bail.
        self.assertIsNone(match_instant_grammar("go back", app_index=idx, active_app="Notepad"))
        self.assertIsNone(match_instant_grammar("reload", app_index=idx, active_app="Code"))
        self.assertIsNone(match_instant_grammar("new tab", app_index=idx, active_app="Word"))
        # "find on page" inside non-browser MUST bail.
        self.assertIsNone(match_instant_grammar("find on page", app_index=idx, active_app="VS Code"))

    def test_warm_latency_under_1ms_p95(self) -> None:
        from local_agent.instant_grammar import match_instant_grammar

        idx = _FakeAppIndex()
        phrases = [
            "open chrome",
            "volume 50%",
            "mute",
            "scroll down 3",
            "next tab",
            "awaz kam karo",
            "open notepad",
            "zoom in",
        ]
        # Warmup
        for p in phrases:
            match_instant_grammar(p, app_index=idx, active_app="Google Chrome")

        samples_ms: list[float] = []
        for i in range(200):
            p = phrases[i % len(phrases)]
            t0 = time.perf_counter()
            res = match_instant_grammar(p, app_index=idx, active_app="Google Chrome")
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.assertIsNotNone(res)
            samples_ms.append(dt_ms)

        samples_ms.sort()
        p50 = statistics.median(samples_ms)
        p95 = samples_ms[min(len(samples_ms) - 1, int(len(samples_ms) * 0.95))]
        self.assertLessEqual(p95, 1.0, msg=f"instant_grammar warm p50={p50:.4f}ms p95={p95:.4f}ms exceeded 1.0ms")

    def test_router_integration_fast_path_and_bailout(self) -> None:
        idx = _FakeAppIndex()
        router = IntentRouter(app_index=idx, brain=None)
        intents = router.route("volume 50%")
        self.assertEqual(len(intents), 1)
        self.assertEqual((intents[0].kind, intents[0].target), ("volume", "set"))
        self.assertEqual(intents[0].args.get("level"), 50)

        # Compound command still splits & routes normally (never swallowed by instant grammar).
        comp = router.route("open chrome and open notepad")
        self.assertGreaterEqual(len(comp), 2)


if __name__ == "__main__":
    unittest.main()
