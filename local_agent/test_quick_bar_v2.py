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
        t = quick_bar.AURORA_TOKENS
        self.assertEqual(quick_bar.border_color_for_state("idle"), t["border"])
        self.assertEqual(quick_bar.border_color_for_state("listening"), t["success"])
        self.assertEqual(quick_bar.border_color_for_state("thinking"), t["secondary"])
        self.assertEqual(quick_bar.border_color_for_state("idle", busy=True), t["secondary"])
        self.assertEqual(quick_bar.border_color_for_state("idle", confirm=True), t["warning"])
        self.assertEqual(quick_bar.border_color_for_state("error"), t["danger"])
        self.assertEqual(quick_bar.border_color_for_state("speaking"), t["accent"])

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
        self.assertIn('before=stop_btn', src)
        self.assertIn('after=stop_btn', src)
        self.assertIn('after=dry_btn', src)
        self.assertIn('state["logo_img"] = logo_img', src)
        self.assertIn('queue.SimpleQueue', src)

    def test_aurora_tokens_and_bounds_invariants(self) -> None:
        req = {
            "bg", "surface", "surface_hover", "input", "accent", "secondary",
            "success", "warning", "danger", "text", "muted", "border",
        }
        self.assertTrue(req.issubset(set(quick_bar.AURORA_TOKENS.keys())))
        self.assertLessEqual(quick_bar.compute_bar_bounds(1920, 1080)[2], 580)
        ex = quick_bar.compute_expanded_bounds(1920, 1080)
        self.assertEqual((ex[2], ex[3]), (640, 340))
        self.assertEqual((quick_bar.DEFAULT_BAR_W, quick_bar.DEFAULT_BAR_H), (600, 190))
        self.assertEqual((quick_bar.DEFAULT_PILL_W, quick_bar.DEFAULT_PILL_H), (400, 48))
        self.assertEqual((quick_bar.DEFAULT_DRAWER_W, quick_bar.DEFAULT_DRAWER_H), (600, 420))

    def test_defringe_rgba_reduces_semi_light_edge_halo_without_mutating_asset(self) -> None:
        from PIL import Image

        raw_bytes_before = quick_bar.DEFAULT_LOGO_PATH.read_bytes()
        with Image.open(quick_bar.DEFAULT_LOGO_PATH) as img:
            raw_rgba = img.convert("RGBA")
            before_halo = sum(1 for r, g, b, a in raw_rgba.getdata() if 0 < a < 235 and r > 170 and g > 170 and b > 170)
            cleaned = quick_bar.defringe_rgba_image(raw_rgba, bg_hex=quick_bar.AURORA_TOKENS["bg"])
            after_halo = sum(1 for r, g, b, a in cleaned.getdata() if 0 < a < 235 and r > 170 and g > 170 and b > 170)
        self.assertGreater(before_halo, 0)
        self.assertLess(after_halo, before_halo // 2)
        self.assertEqual(quick_bar.DEFAULT_LOGO_PATH.read_bytes(), raw_bytes_before)

    def test_parse_approval_card_classifies_risk_and_redacts_secrets(self) -> None:
        high = quick_bar.parse_approval_card({
            "id": "42",
            "source": "telegram",
            "summary": "Send message to Rahul",
            "action_json": '{"kind": "send_message", "target": "Rahul", "args": {"channel": "whatsapp", "api_key": "sk-secret-123", "auth_token": "tok-abc", "text": "hi"}}',
        })
        self.assertEqual(high["risk"], "HIGH RISK")
        self.assertEqual(high["risk_tone"], "danger")
        self.assertEqual(high["target_app"], "whatsapp")
        self.assertNotIn("sk-secret-123", high["detail"])
        self.assertNotIn("tok-abc", high["detail"])
        self.assertIn("channel='whatsapp'", high["detail"])

        low = quick_bar.parse_approval_card({
            "id": "43",
            "source": "local",
            "summary": "Open YouTube",
            "action_json": '{"kind": "open_url", "target": "https://youtube.com", "args": {"browser": "chrome"}}',
        })
        self.assertEqual(low["risk"], "LOW RISK")
        self.assertEqual(low["risk_tone"], "accent")
        self.assertEqual(low["target_app"], "chrome")

        med = quick_bar.parse_approval_card({"id": "44", "source": "mcp", "summary": "Unknown op", "action_json": "not-json"})
        self.assertEqual(med["risk"], "MEDIUM RISK")
        self.assertEqual(med["risk_tone"], "warning")

    def test_fluent_dwm_style_win10_win11_and_non_nt_mocks(self) -> None:
        fake_root = mock.Mock()
        fake_root.winfo_id.return_value = 100
        with mock.patch.object(quick_bar.os, "name", "posix"):
            self.assertEqual(
                quick_bar.apply_fluent_dwm_style(fake_root, border_hex="#2B3B52"),
                {"corners": False, "dark_mode": False, "border": False, "backdrop": False},
            )
            self.assertEqual(quick_bar.get_monitor_dpi_scale(fake_root), 1.0)
            self.assertEqual(quick_bar.get_work_area_bounds(1366, 768), (0, 0, 1366, 768))

        fake_u32 = mock.Mock()
        fake_u32.GetParent.return_value = 200
        fake_dwm = mock.Mock()
        fake_dwm.DwmSetWindowAttribute.return_value = 0

        def _fake_dll(name, **_kw):
            return fake_u32 if name == "user32" else fake_dwm

        win10_ver = mock.Mock(build=19045)
        win11_ver = mock.Mock(build=22631)
        with (
            mock.patch.object(quick_bar.os, "name", "nt"),
            mock.patch("ctypes.WinDLL", side_effect=_fake_dll),
            mock.patch("sys.getwindowsversion", return_value=win10_ver, create=True),
        ):
            c10 = quick_bar.apply_fluent_dwm_style(fake_root, border_hex="#2B3B52", enable_backdrop=True)
            self.assertTrue(c10["dark_mode"])
            self.assertFalse(c10["corners"])
            self.assertFalse(c10["border"])
            self.assertFalse(c10["backdrop"])

        with (
            mock.patch.object(quick_bar.os, "name", "nt"),
            mock.patch("ctypes.WinDLL", side_effect=_fake_dll),
            mock.patch("sys.getwindowsversion", return_value=win11_ver, create=True),
        ):
            c11 = quick_bar.apply_fluent_dwm_style(fake_root, border_hex="#67E8F9", enable_backdrop=True)
            self.assertTrue(all(c11.values()))

    def test_pick_ui_font_fallback(self) -> None:
        self.assertEqual(quick_bar.pick_ui_font(None), "Segoe UI")

    def test_aero_logo_asset_exists_and_loader_fails_safe(self) -> None:
        self.assertTrue(quick_bar.DEFAULT_LOGO_PATH.is_file())
        self.assertIsNone(quick_bar.load_aero_logo_photo(logo_path=Path("Z:/does_not_exist/no_logo.png")))


if __name__ == "__main__":
    unittest.main()
