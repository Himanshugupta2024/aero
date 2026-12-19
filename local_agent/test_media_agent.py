"""Isolated end-to-end tests for Aero 3.0 Phase 3 — Skill 3: Universal Media Agent."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_agent import media_agent, permission_policy
from local_agent.memory import MemoryStore
from local_agent.mission_engine import MissionEngine
from local_agent.skill_registry import build_default_registry
from local_agent.task_state import TaskStateStore


class TestUniversalMediaAgent(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.vdir = self.root / "Videos"
        self.vdir.mkdir()
        self.mem = MemoryStore(path=self.root / "m.sqlite")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_exact_fuzzy_and_ambiguous_media_search(self) -> None:
        (self.vdir / "Inception 2010.mkv").write_bytes(b"fake")
        (self.vdir / "Interstellar 2014.mp4").write_bytes(b"fake")
        with mock.patch("local_agent.media_agent.is_protected_path", return_value=(False, "")):
            r_exact = media_agent.search_media("Inception 2010", directories=[self.vdir])
            self.assertEqual(r_exact["status"], "exact")
            self.assertEqual(r_exact["best"]["name"], "Inception 2010.mkv")

            r_fuzzy = media_agent.search_media("interstelar", directories=[self.vdir])
            self.assertTrue(r_fuzzy["ok"])
            self.assertEqual(r_fuzzy["best"]["name"], "Interstellar 2014.mp4")

            (self.vdir / "Avatar Part 1.mp4").write_bytes(b"fake")
            (self.vdir / "Avatar Part 2.mp4").write_bytes(b"fake")
            r_amb = media_agent.search_media("Avatar", directories=[self.vdir])
            self.assertEqual(r_amb["status"], "ambiguous")
            self.assertTrue(r_amb["needs_choice"])
            self.assertGreaterEqual(len(r_amb["candidates"]), 2)

    def test_open_vlc_logs_history_and_resume(self) -> None:
        mv = self.vdir / "Matrix.mkv"
        mv.write_bytes(b"fake")
        fake_idx = mock.Mock()
        fake_idx.resolve_vlc_exe.return_value = "C:/VLC/vlc.exe"
        with (
            mock.patch("local_agent.media_agent.is_protected_path", return_value=(False, "")),
            mock.patch("local_agent.media_agent.subprocess.Popen") as m_pop,
        ):
            r = media_agent.open_media_file(mv, start_sec=120, memory=self.mem, app_index=fake_idx)
        self.assertTrue(r["ok"])
        self.assertEqual(r["player"], "vlc")
        self.assertIn("--start-time=120", m_pop.call_args[0][0])
        hist = self.mem.list_watch_history(limit=5)
        self.assertEqual(len(hist), 1)
        self.assertEqual(hist[0]["position_sec"], 120)

        with (
            mock.patch("local_agent.media_agent.is_protected_path", return_value=(False, "")),
            mock.patch("local_agent.media_agent.resolve_resume_video", return_value={"ok": True, "source": "file", "title": "Matrix", "target": str(mv), "position_sec": 120}),
        ):
            res = media_agent.resume_last_movie(memory=self.mem, dry_run=True)
        self.assertTrue(res["ok"] and res["dry_run"])
        self.assertEqual(res["start_sec"], 120)

    def test_control_playback_and_streaming_drm_safe(self) -> None:
        dry = media_agent.control_playback("pause", dry_run=True)
        self.assertTrue(dry["ok"] and dry["dry_run"])
        seek = media_agent.control_playback("seek", seek_sec=45)
        self.assertFalse(seek["ok"])
        self.assertEqual(seek["status"], "unsupported_live_seek")

        st = media_agent.open_streaming_search("netflix", "sci fi", dry_run=True)
        self.assertTrue(st["ok"])
        self.assertTrue(st["actual_url"].startswith("https://www.netflix.com/"))
        self.assertIn("zero drm bypass", st["drm_note"].lower())

    def test_mission_engine_and_permission_integration(self) -> None:
        reg = build_default_registry()
        for s_name, want_tier in (
            ("desktop.media_search", "readonly"),
            ("desktop.media_control", "reversible_local"),
            ("desktop.media_resume", "reversible_local"),
        ):
            sp = reg.get(s_name)
            self.assertIsNotNone(sp)
            dec = permission_policy.classify_skill_permission(s_name, {"query": "test", "action": "pause"}, declared_tier=sp.permission_tier)
            self.assertEqual(dec.tier, want_tier)

        me = MissionEngine(store=TaskStateStore(self.root / "m.sqlite"), registry=reg, memory=self.mem)
        m = me.create_and_plan(
            "media dry run",
            explicit_steps=[{"step_id": "mc1", "skill": "desktop.media_control", "params": {"action": "pause"}}],
            replay=True,
        )
        out = me.run_mission(m["task_id"], dry_run=True)
        self.assertEqual(out["status"], "COMPLETED")
        self.assertEqual(out["side_effects_attempted"], 0)


if __name__ == "__main__":
    unittest.main()
