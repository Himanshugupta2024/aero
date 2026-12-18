"""Offline unit tests for Hinglish romanizer and Jiwa-adapted phrase aliases."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from local_agent.app_index import AppIndex
from local_agent.brain import AeroBrain
from local_agent.hinglish import apply_jiwa_phrase_aliases, romanize
from local_agent.memory import MemoryStore
from local_agent.router import IntentRouter


class TestHinglishAndJiwaData(unittest.TestCase):
    def test_romanize_devanagari_to_hinglish(self) -> None:
        self.assertEqual(romanize("ठीक है, यूट्यूब खोल दिया"), "theek hai, YouTube khol diya")
        self.assertEqual(romanize("करना"), "karna")
        self.assertEqual(romanize("चाहिए"), "chahiye")
        self.assertEqual(romanize("१२३।"), "123.")
        self.assertEqual(romanize("Open Chrome"), "Open Chrome")

    def test_jiwa_phrase_aliases_in_router(self) -> None:
        self.assertEqual(apply_jiwa_phrase_aliases("neeche karo"), "scroll down")
        self.assertEqual(apply_jiwa_phrase_aliases("win d dabao"), "show desktop")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            r = IntentRouter(
                AppIndex(),
                brain=AeroBrain(env_path=p / ".env", config_path=p / "b.json", environ={}, mode="ollama"),
                memory=MemoryStore(path=p / "m.sqlite"),
            )
            cases = {
                "neeche karo": ("scroll", ""),
                "upar karo": ("scroll", ""),
                "नीचे स्क्रोल करो": ("scroll", ""),
                "agla tab": ("hotkey", "control+tab"),
                "pichla tab": ("hotkey", "control+shift+tab"),
                "naya tab": ("hotkey", "control+t"),
                "left click karo": ("click", ""),
                "right click karo": ("click", ""),
                "double click karo": ("click", ""),
                "desktop dikhao": ("hotkey", "cmd+d"),
                "डेस्कटॉप दिखाओ": ("hotkey", "cmd+d"),
                "sab minimize karo": ("hotkey", "cmd+d"),
                "win d dabao": ("hotkey", "cmd+d"),
                "minimize all windows": ("hotkey", "cmd+d"),
                "ब्राउज़र खोलो": ("open_app", None),
            }
            for phrase, (exp_kind, exp_target) in cases.items():
                out = r.route(phrase)
                self.assertEqual(len(out), 1, f"{phrase} -> {out}")
                self.assertEqual(out[0].kind, exp_kind, f"{phrase} -> {out}")
                if exp_target is not None:
                    self.assertEqual(out[0].target, exp_target, f"{phrase} -> {out}")

    def test_catalog_jiwa_data_json_valid(self) -> None:
        p = Path(__file__).resolve().parent.parent / "catalog" / "jiwa_data.json"
        self.assertTrue(p.is_file())
        data = json.loads(p.read_text(encoding="utf-8-sig"))
        self.assertEqual(data["_meta"]["license"], "MIT")
        self.assertIn("hi", data["phrases"])
        self.assertIn("whatsapp", data["windows_apps"])
        self.assertIn("key_aliases", data)


if __name__ == "__main__":
    unittest.main()
