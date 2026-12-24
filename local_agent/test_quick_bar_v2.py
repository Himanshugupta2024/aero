"""Offline unit tests for Aero floating Control Bar upgrades (Tiers 1, 2, and 3)."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_agent import quick_bar
from local_agent.app_index import AppEntry, AppIndex
from local_agent.memory import MemoryStore
from local_agent.router import IntentRouter


class _FakeAppIndex(AppIndex):
    def __init__(self) -> None:
        self.entries = {
            "brave": AppEntry("Brave", r"C:\Fake\brave.exe", "fake"),
            "google chrome": AppEntry("Google Chrome", r"C:\Fake\chrome.exe", "fake"),
        }

    def resolve_browser_exe(self, query: str) -> str:
        low = (query or "").lower()
        return r"C:\Fake\brave.exe" if "brave" in low else (r"C:\Fake\chrome.exe" if "chrome" in low else "")


class TestQuickBarUpgrades(unittest.TestCase):
    def test_default_bar_state_path_uses_aero_home(self) -> None:
        p = quick_bar.default_bar_state_path()
        self.assertEqual(p.name, "desktop_bar.json")
        self.assertTrue(str(p).endswith("desktop_bar.json"))

    def test_border_color_for_state(self) -> None:
        self.assertEqual(quick_bar.border_color_for_state("idle"), "#334155")
        self.assertEqual(quick_bar.border_color_for_state("listening"), "#22c55e")
        self.assertEqual(quick_bar.border_color_for_state("thinking"), "#a855f7")
        self.assertEqual(quick_bar.border_color_for_state("idle", busy=True), "#a855f7")
        self.assertEqual(quick_bar.border_color_for_state("idle", confirm=True), "#f59e0b")
        self.assertEqual(quick_bar.border_color_for_state("error"), "#ef4444")
        self.assertEqual(quick_bar.border_color_for_state("speaking"), "#38bdf8")

    def test_should_refresh_file_sig_tracks_db_and_wal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "memory.sqlite"
            changed0, sig0 = quick_bar.should_refresh_file_sig(db, None)
            self.assertTrue(changed0)
            changed1, sig1 = quick_bar.should_refresh_file_sig(db, sig0)
            self.assertFalse(changed1)
            db.write_bytes(b"sqlite-data")
            changed2, sig2 = quick_bar.should_refresh_file_sig(db, sig1)
            self.assertTrue(changed2)
            changed3, sig3 = quick_bar.should_refresh_file_sig(db, sig2)
            self.assertFalse(changed3)
            Path(str(db) + "-wal").write_bytes(b"wal-1")
            changed4, _sig4 = quick_bar.should_refresh_file_sig(db, sig3)
            self.assertTrue(changed4)

    def test_compute_popup_bounds_clamps_multimonitor_and_top_edge(self) -> None:
        # Left secondary monitor near bottom -> popup opens above bar and stays on left monitor.
        px, py = quick_bar.compute_popup_bounds(-1700, 900, 580, 104, 430, 175, vx=-1920, vy=0, vw=3840, vh=1080)
        self.assertGreaterEqual(px, -1908)
        self.assertLess(py, 900)
        # Near top edge -> popup flips below bar.
        px2, py2 = quick_bar.compute_popup_bounds(100, 20, 580, 104, 430, 175, vx=0, vy=0, vw=1920, vh=1080)
        self.assertGreater(py2, 20 + 104)
        self.assertGreaterEqual(px2, 12)

    def test_quick_bar_session_reuses_router_and_confirmed_executor(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mem = MemoryStore(Path(td) / "mem.sqlite")
            r = IntentRouter(app_index=_FakeAppIndex(), memory=mem)
            sess = quick_bar.QuickBarSession(router=r, memory=mem)
            r1 = sess.run("open brave", dry_run=True, use_llm=False)
            self.assertTrue(r1["ok"])
            self.assertSameRouter = sess.ensure_router() is r
            self.assertTrue(self.assertSameRouter)
            # Same router instance is passed into confirmed execution (never router=None).
            with mock.patch.object(quick_bar, "execute_confirmed_intents", return_value={"ok": True, "message": "ok"}) as mk_exec:
                sess.run_confirmed([], reply_lang="en")
                self.assertIs(mk_exec.call_args.kwargs["router"], r)

            # Multi-turn clarify survives inside QuickBarSession (never asks/executes blindly).
            q1 = sess.run("Open a website in Brave.", dry_run=True, use_llm=False)
            self.assertTrue(q1["ok"])
            self.assertTrue(q1.get("clarify_required"))
            self.assertIn("Brave", q1["message"])
            r2 = sess.run("GeoHot Star", dry_run=True, use_llm=False)
            self.assertTrue(r2["ok"])
            self.assertIn("hotstar.com", r2.get("plan", "").lower())
            # Cancel clears pending clarify cleanly.
            q2 = sess.run("Open a website in Brave.", dry_run=True, use_llm=False)
            self.assertTrue(q2.get("clarify_required"))
            c = sess.run("cancel", dry_run=True, use_llm=False)
            self.assertIn("cancelled", c["message"].lower())
            self.assertIsNone(sess._pending_clarify)

    def test_corner_preference_safe_on_non_nt_and_win11_mock(self) -> None:
        fake_root = mock.Mock()
        fake_root.winfo_id.return_value = 100
        with mock.patch.object(quick_bar.os, "name", "posix"):
            self.assertFalse(quick_bar.apply_window_corner_preference(fake_root))
        fake_u32 = mock.Mock()
        fake_u32.GetParent.return_value = 200
        fake_dwm = mock.Mock()
        fake_dwm.DwmSetWindowAttribute.return_value = 0

        def _fake_dll(name, **_kw):
            return fake_u32 if name == "user32" else fake_dwm

        with (
            mock.patch.object(quick_bar.os, "name", "nt"),
            mock.patch("ctypes.WinDLL", side_effect=_fake_dll),
        ):
            self.assertTrue(quick_bar.apply_window_corner_preference(fake_root))
            self.assertTrue(fake_dwm.DwmSetWindowAttribute.called)

    def test_source_preserves_right_before_left_and_pill_restore_order(self) -> None:
        src = Path(quick_bar.__file__).read_text(encoding="utf-8")
        self.assertLess(src.index('speak_btn.pack(side="right"'), src.index('status_lbl.pack(side="left"'))
        self.assertLess(src.index('view_full_btn.pack(side="right"'), src.index('status_lbl.pack(side="left"'))
        self.assertIn('after=stop_btn', src)
        self.assertIn('after=voice_btn', src)
        self.assertIn('after=dry_btn', src)
        self.assertIn('state["logo_img"] = logo_img', src)

    def test_aero_logo_asset_exists_and_loader_fails_safe(self) -> None:
        self.assertTrue(quick_bar.DEFAULT_LOGO_PATH.is_file())
        self.assertIsNone(quick_bar.load_aero_logo_photo(logo_path=Path("Z:/does_not_exist/no_logo.png")))


if __name__ == "__main__":
    unittest.main()
