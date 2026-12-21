"""Regression tests for the 4 core structural stabilization fixes."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_agent import voice_metrics
from local_agent.app_index import AppIndex
from local_agent.brain import AeroBrain
from local_agent.memory import MemoryStore
from local_agent.router import IntentRouter, combine_clarification_reply


class TestCoreStabilization(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        p = Path(self._tmp.name)
        self.brain = AeroBrain(env_path=p / ".env", config_path=p / "b.json", environ={}, mode="ollama")
        self.mem = MemoryStore(path=p / "m.sqlite")
        self.app_index = AppIndex()
        self.router = IntentRouter(self.app_index, brain=self.brain, memory=self.mem)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_01_fallback_mic_label_never_enables_headset_barge_in(self) -> None:
        fallback_lbl = "IN[1] Microphone Array (Intel® Smart  (saved mic 'realme Buds Air7' offline)"
        self.assertFalse(voice_metrics.is_headset_mic(fallback_lbl))
        self.assertFalse(voice_metrics.should_enable_tts_barge_in("auto", fallback_lbl))
        self.assertFalse(voice_metrics.is_headset_mic("OS default input (fallback)"))
        self.assertTrue(voice_metrics.is_headset_mic("IN[2] Headset (realme Buds Air7)"))

    def test_02_spotify_clarify_slot_and_raw_devanagari_preservation(self) -> None:
        its = self.router.route("Open Spotify and play a song.")
        self.assertEqual(len(its), 1)
        self.assertEqual(its[0].kind, "ask_user")
        self.assertEqual(its[0].args.get("slot"), "spotify_song")

        # Both explicit spotify_song slot and legacy LLM search slot on Spotify combine cleanly.
        self.assertEqual(combine_clarification_reply("play on spotify", "spotify_song", "तारे जमीन पर"), "play तारे जमीन पर on spotify")
        self.assertEqual(combine_clarification_reply("play a song on spotify", "search", "तारे जमीन पर"), "play तारे जमीन पर on spotify")

        with mock.patch.object(self.app_index, "resolve_app", return_value=object()):
            sp_app = self.router.route("play तारे जमीन पर on spotify")
        self.assertEqual(len(sp_app), 1)
        self.assertEqual(sp_app[0].kind, "open_url")
        self.assertTrue(sp_app[0].target.startswith("spotify:search:"))
        self.assertIn("तारे जमीन पर", sp_app[0].args.get("label", ""))
        self.assertNotIn("par", sp_app[0].args.get("label", "").lower())

        with mock.patch.object(self.app_index, "resolve_app", return_value=None):
            sp_web = self.router.route("play तारे जमीन पर on spotify")
        self.assertTrue(sp_web[0].target.startswith("https://open.spotify.com/search/"))
        self.assertIn("तारे जमीन पर", sp_web[0].args.get("label", ""))

    def test_03_fast_path_all_fresher_jobs_clarifies_instead_of_refusing(self) -> None:
        fp = self.router._fast_path("All fresher job.")
        self.assertEqual(len(fp), 1)
        self.assertEqual(fp[0].kind, "ask_user")
        self.assertEqual(fp[0].args.get("slot"), "job_select")

    def test_04_runner_build_stamp_mergeable_slots_and_live_brain_config(self) -> None:
        runner_src = (Path(__file__).resolve().parent / "runner.py").read_text(encoding="utf-8")
        self.assertIn("_aero_build_stamp", runner_src)
        self.assertIn('"spotify_song"', runner_src)
        self.assertIn('"job_select"', runner_src)
        self.assertIn("barge_in_enabled = False", runner_src)

        live_cfg_path = Path.home() / ".aero" / "brain.json"
        if live_cfg_path.is_file():
            live_cfg = json.loads(live_cfg_path.read_text(encoding="utf-8"))
            self.assertIsInstance(live_cfg.get("groq_model"), str)
            self.assertTrue(bool(str(live_cfg.get("groq_model") or "").strip()))


if __name__ == "__main__":
    unittest.main()
