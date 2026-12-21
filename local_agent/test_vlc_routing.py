"""Regression tests for local VLC / media player voice routing and verified playback control."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_agent import media_agent, window_reuse
from local_agent.executor import WindowsExecutor
from local_agent.memory import MemoryStore
from local_agent.router import IntentRouter


class _DummyKillSwitch:
    stopped = False


class TestVlcRoutingAndControl(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.mem = MemoryStore(Path(self._tmp.name) / "m.sqlite")
        self.router = IntentRouter(memory=self.mem)
        # Ensure VLC resolves deterministically on clean CI runners without VLC installed.
        _vlc_hit = self.router.app_index.resolve_app("vlc")
        if _vlc_hit is None or "vlc" not in _vlc_hit.name.lower():
            from local_agent.models import AppEntry

            fake_vlc = Path(self._tmp.name) / "vlc.exe"
            fake_vlc.write_bytes(b"")
            self.router.app_index.entries["vlc media player"] = AppEntry(
                name="VLC media player",
                launch_target=str(fake_vlc),
                source="start_menu",
            )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_explicit_vlc_and_hinglish_routing_never_hits_youtube(self) -> None:
        resume_cases = (
            "Can you play my VLC video?",
            "Resume my VLC video",
            "Resume VLC",
            "Play VLC",
            "VLC video chalao",
            "video continue karo",
            "Play my video in Windows Media Player",
        )
        for q in resume_cases:
            with self.subTest(query=q):
                intents = self.router.route(q)
                self.assertEqual(len(intents), 1, f"{q} -> {intents}")
                self.assertEqual(intents[0].kind, "local_media_control", f"{q} -> {intents}")
                self.assertEqual(intents[0].target, "resume", f"{q} -> {intents}")
                if "vlc" in q.lower():
                    self.assertEqual(intents[0].args.get("player"), "vlc")
                elif "windows media player" in q.lower():
                    self.assertEqual(intents[0].args.get("player"), "windows media player")

        pause_intents = self.router.route("Pause VLC")
        self.assertEqual(len(pause_intents), 1)
        self.assertEqual(pause_intents[0].kind, "local_media_control")
        self.assertEqual(pause_intents[0].target, "pause")
        self.assertEqual(pause_intents[0].args.get("player"), "vlc")

        # Explicit YouTube / online search stays unchanged!
        yt = self.router.route("YouTube par video search karo")
        self.assertEqual(len(yt), 1)
        self.assertIn(yt[0].kind, {"site_search", "open_url"})
        self.assertIn("youtube", str(yt[0].target).lower())

        # Genuine open_app / close_app routes preserved ("open blc" -> open_app VLC).
        blc = self.router.route("open blc")
        self.assertEqual(blc[0].kind, "open_app")
        self.assertIn("vlc", blc[0].target.lower())

    def test_vlc_not_running_asks_user_without_web_or_spawn(self) -> None:
        res = media_agent.control_local_player(
            "resume",
            player="vlc",
            windows=[{"hwnd": 10, "proc": "chrome.exe", "title": "YouTube - Google Chrome", "minimized": False}],
            sleep_fn=lambda _s: None,
        )
        self.assertFalse(res["ok"])
        self.assertFalse(res["verified"])
        self.assertEqual(res["status"], "player_not_running")
        self.assertTrue(res["needs_media_choice"])
        self.assertIn("which video", res["message"].lower())

        # Executor never opens browser/YouTube or launches a new VLC instance.
        ex = WindowsExecutor(overlay=None, killswitch=_DummyKillSwitch(), memory=self.mem)
        it = self.router.route("Can you play my VLC video?")[0]
        with (
            mock.patch("local_agent.window_reuse.list_visible_windows", return_value=[]),
            mock.patch("local_agent.executor.webbrowser.open") as m_wb,
            mock.patch("local_agent.executor.subprocess.Popen") as m_pop,
        ):
            out = ex.run_one(it)
        self.assertFalse(out.ok)
        self.assertEqual(out.action_taken, "local_media_player_not_running")
        m_wb.assert_not_called()
        m_pop.assert_not_called()

    def test_vlc_open_no_media_loaded_does_not_infer_playing(self) -> None:
        idle_wins = [{"hwnd": 42, "proc": "vlc.exe", "title": "VLC media player", "minimized": False}]
        keys: list[int] = []
        res = media_agent.control_local_player(
            "resume",
            player="vlc",
            windows=idle_wins,
            key_fn=lambda vk: (keys.append(vk) or True),
            sleep_fn=lambda _s: None,
        )
        self.assertFalse(res["ok"])
        self.assertFalse(res["verified"])
        self.assertEqual(res["status"], "no_media_loaded")
        self.assertTrue(res["needs_media_choice"])
        self.assertEqual(keys, [])
        self.assertIn("no video is loaded", res["message"].lower())

    def test_vlc_resume_sends_space_and_verifies_frame_delta(self) -> None:
        wins = [{"hwnd": 77, "proc": "vlc.exe", "title": "Inception.mkv - VLC media player", "minimized": False}]
        focused: list[int] = []
        keys: list[int] = []
        # Before Space: static (0.0). After Space: moving (6.4).
        diffs = iter([0.0, 6.4])
        res = media_agent.control_local_player(
            "resume",
            player="vlc",
            windows=wins,
            focus_fn=lambda h: (focused.append(h) or True),
            key_fn=lambda vk: (keys.append(vk) or True),
            get_rect_fn=lambda _h: (100, 100, 640, 360),
            capture_fn=lambda _r: object(),
            diff_fn=lambda _a, _b: next(diffs),
            sleep_fn=lambda _s: None,
        )
        self.assertTrue(res["ok"] and res["verified"], res)
        self.assertEqual(res["status"], "resumed")
        self.assertEqual(focused, [77])
        self.assertEqual(keys, [0x20])
        self.assertIn("Inception.mkv", res["message"])

        # Static frames after Space -> honest unverified_playback (never claims success!).
        diffs_static = iter([0.0, 0.0])
        res_unv = media_agent.control_local_player(
            "resume",
            player="vlc",
            windows=wins,
            focus_fn=lambda _h: True,
            key_fn=lambda _vk: True,
            get_rect_fn=lambda _h: (100, 100, 640, 360),
            capture_fn=lambda _r: object(),
            diff_fn=lambda _a, _b: next(diffs_static),
            sleep_fn=lambda _s: None,
        )
        self.assertFalse(res_unv["ok"])
        self.assertFalse(res_unv["verified"])
        self.assertEqual(res_unv["status"], "unverified_playback")

        # Already playing -> does NOT tap Space (prevents accidentally pausing!).
        keys_ap: list[int] = []
        res_ap = media_agent.control_local_player(
            "resume",
            player="vlc",
            windows=wins,
            focus_fn=lambda _h: True,
            key_fn=lambda vk: (keys_ap.append(vk) or True),
            get_rect_fn=lambda _h: (100, 100, 640, 360),
            capture_fn=lambda _r: object(),
            diff_fn=lambda _a, _b: 8.2,
            sleep_fn=lambda _s: None,
        )
        self.assertTrue(res_ap["ok"] and res_ap["verified"])
        self.assertEqual(res_ap["status"], "already_playing")
        self.assertEqual(keys_ap, [])

    def test_window_reuse_registers_vlc(self) -> None:
        w = window_reuse.find_existing_app_window(
            "vlc",
            windows=[{"hwnd": 9, "proc": "vlc.exe", "title": "Movie.mp4 - VLC media player", "minimized": False}],
        )
        self.assertIsNotNone(w)
        self.assertEqual(w["hwnd"], 9)


if __name__ == "__main__":
    unittest.main()
