"""Offline unit tests for Aero v0.3.0 features (news, double-space, UI numbers, window reuse, office_ops)."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from aero_core.safety.killswitch import KillSwitch

from local_agent import cli, double_space, mcp_server, news, office_ops, overlay, screen_find, window_reuse
from local_agent.app_index import AppIndex
from local_agent.brain import AeroBrain
from local_agent.executor import WindowsExecutor
from local_agent.memory import MemoryStore
from local_agent.models import Intent
from local_agent.router import IntentRouter


class TestNewsAndHallucinationGuard(unittest.TestCase):
    def test_parse_rss_and_url_builder(self) -> None:
        self.assertIn("hl=hi&gl=IN&ceid=IN:hi", news.build_google_news_url("", lang="hi"))
        self.assertIn("rss/search?q=cricket+match", news.build_google_news_url("cricket match", lang="en"))
        sample = b"""<?xml version="1.0" encoding="UTF-8"?>
        <rss><channel>
          <item><title>India launches AI policy - BBC</title><link>https://example.com/1</link></item>
          <item><title>Monsoon alert issued</title><source>AajTak</source><link>https://example.com/2</link></item>
        </channel></rss>"""
        items = news.parse_google_news_xml(sample, limit=5)
        self.assertEqual(len(items), 2)
        self.assertEqual(items[0]["title"], "India launches AI policy")
        self.assertEqual(items[0]["source"], "BBC")
        self.assertEqual(items[1]["source"], "AajTak")
        msg = news.format_news_summary({"ok": True, "query": "", "items": items}, lang="en")
        self.assertIn("Top headlines:", msg)
        self.assertIn("BBC", msg)

    def test_news_routing_has_mcp_guard_and_ddg_block(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            mem = MemoryStore(path=p / "m.sqlite")
            brain = AeroBrain(env_path=p / ".env", config_path=p / "b.json", environ={}, mode="ollama")
            r = IntentRouter(AppIndex(), brain=brain, memory=mem)

            for phrase, exp_lang in (
                ("आज के निवज बताओश? आज", "hi"),
                ("aaj ki news batao", "hinglish"),
                ("today's news", "en"),
            ):
                its = r.route(phrase)
                self.assertEqual(len(its), 1, phrase)
                self.assertEqual(its[0].kind, "news", phrase)
                self.assertFalse(its[0].confirm, phrase)
                self.assertEqual(its[0].args["lang"], exp_lang, phrase)

            # Even if an LLM puts a guessed answer BEFORE mcp_call, drop it completely!
            plan = {
                "steps": [
                    {"tool": "answer", "arg": "Fake headline before tool"},
                    {"tool": "mcp_call", "arg": "wikipedia:search", "extra": '{"query":"AI"}'},
                    {"tool": "answer", "arg": "Fake headline after tool"},
                ]
            }
            resolved = r._resolve_llm_pick(plan, raw_text="test")
            self.assertEqual([it.kind for it in resolved], ["mcp_call"])

            # DDG bot-detection output turns into ok=False cleanly
            ex = WindowsExecutor(overlay=None, killswitch=KillSwitch(), brain=brain, memory=mem)
            fake_ddg = {"ok": True, "text": "No results were found for your search query. This could be due to DuckDuckGo's bot detection."}
            with mock.patch("local_agent.mcp_client.call_tool", return_value=fake_ddg):
                res = ex.run_one(Intent("mcp_call", target="ddg-search.search", args={"server": "ddg-search", "tool": "search", "args": {"query": "news"}}))
            self.assertFalse(res.ok)
            self.assertIn("DuckDuckGo", res.message)


class TestDoubleSpaceAndOverlayNumbers(unittest.TestCase):
    def test_double_tap_state_machine(self) -> None:
        dt = double_space.DoubleTap(gap_ms=420, tap_ms=300, quiet_ms=250)
        # Rapid double-tap after quiet pause fires 'double'
        self.assertIsNone(dt.sample(pressed=True, count=1, modifiers=False, now_ms=1000))
        self.assertIsNone(dt.sample(pressed=False, count=1, modifiers=False, now_ms=1080))
        self.assertEqual(dt.sample(pressed=True, count=2, modifiers=False, now_ms=1220), "double")
        self.assertIsNone(dt.sample(pressed=False, count=2, modifiers=False, now_ms=1290))

        # Modifier held resets detection
        dt2 = double_space.DoubleTap()
        self.assertIsNone(dt2.sample(pressed=True, count=1, modifiers=False, now_ms=1000))
        self.assertIsNone(dt2.sample(pressed=False, count=1, modifiers=False, now_ms=1060))
        self.assertIsNone(dt2.sample(pressed=True, count=2, modifiers=True, now_ms=1200))

    def test_numbered_uia_cap_render_and_stale_window_refusal(self) -> None:
        fake_lines = [f"0|{i}|{100 + i * 25}|{200 + (i // 10) * 40}|20|20|Button|Btn{i}" for i in range(60)]
        with (
            mock.patch("local_agent.screen_find.ctypes.windll.user32.GetForegroundWindow", return_value=777),
            mock.patch("local_agent.screen_find._PS_BRIDGE.request", return_value=fake_lines),
        ):
            fg, items = screen_find.list_numbered_uia_targets(max_items=60)
        self.assertEqual(fg, 777)
        self.assertEqual(len(items), 48)
        surf, nx, ny = overlay.render_number_badges(items[:5])
        self.assertIsNotNone(surf)
        self.assertGreater(surf.size[0], 48)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            mem = MemoryStore(path=p / "m.sqlite")
            brain = AeroBrain(env_path=p / ".env", config_path=p / "b.json", environ={}, mode="ollama")
            r = IntentRouter(AppIndex(), brain=brain, memory=mem)
            self.assertEqual(r.route("numbers dikhao")[0].kind, "ui_numbers")
            self.assertEqual(r.route("click 3")[0].args["num"], 3)
            self.assertEqual(r.route("12 pe click karo")[0].args["num"], 12)
            self.assertEqual(r.route("hide numbers")[0].target, "hide")

            fake_ov = mock.Mock()
            ex = WindowsExecutor(overlay=fake_ov, killswitch=KillSwitch(), brain=brain, memory=mem)
            with mock.patch("local_agent.screen_find.list_numbered_uia_targets", return_value=(777, items[:3])):
                sr = ex.run_one(Intent("ui_numbers", target="show"))
            self.assertTrue(sr.ok)
            fake_ov.show_numbers.assert_called_once()

            # Window changed -> refuse click cleanly!
            with mock.patch("local_agent.executor._foreground_info", return_value=(999, "Other Window")):
                cr_stale = ex.run_one(Intent("ui_numbers", target="click", args={"num": 1}))
            self.assertFalse(cr_stale.ok)
            self.assertEqual(cr_stale.action_taken, "ui_numbers_stale")

            # Matching window -> clicks target and hides numbers
            with (
                mock.patch("local_agent.screen_find.list_numbered_uia_targets", return_value=(777, items[:3])),
                mock.patch("local_agent.executor._foreground_info", return_value=(777, "Target")),
                mock.patch.object(ex, "_click_at", return_value=mock.Mock(ok=True, message="clicked", action_taken="click")) as m_clk,
            ):
                ex.run_one(Intent("ui_numbers", target="show"))
                cr_ok = ex.run_one(Intent("ui_numbers", target="click", args={"num": 2}))
            self.assertTrue(cr_ok.ok)
            m_clk.assert_called_once()


class TestWindowReuseAndOfficeOps(unittest.TestCase):
    def test_window_and_tab_reuse_skips_explicit_chrome_profile(self) -> None:
        wins = [
            {"hwnd": 10, "title": "Untitled - Notepad", "proc": "notepad.exe", "minimized": True},
            {"hwnd": 20, "title": "Calculator", "proc": "applicationframehost.exe", "minimized": False},
            {"hwnd": 30, "title": "Lo-Fi Beats - YouTube - Google Chrome", "proc": "chrome.exe", "minimized": False},
        ]
        self.assertEqual(window_reuse.find_existing_app_window("notepad", windows=wins)["hwnd"], 10)
        self.assertEqual(window_reuse.find_existing_app_window("calculator", windows=wins)["hwnd"], 20)
        self.assertIsNone(window_reuse.find_existing_app_window("settings", windows=wins))
        self.assertEqual(window_reuse.find_matching_browser_tab("https://www.youtube.com", windows=wins)["hwnd"], 30)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            ex = WindowsExecutor(
                overlay=None,
                killswitch=KillSwitch(),
                brain=AeroBrain(env_path=p / ".env", config_path=p / "b.json", environ={}, mode="ollama"),
                memory=MemoryStore(path=p / "m.sqlite"),
            )
            with (
                mock.patch("local_agent.window_reuse.find_existing_app_window", return_value=wins[0]),
                mock.patch("local_agent.window_reuse.focus_and_restore", return_value=True) as m_foc,
                mock.patch("local_agent.executor._foreground_anchor", return_value=(100, 100)),
                mock.patch("local_agent.executor.subprocess.Popen") as m_pop,
            ):
                # Without profile_dir -> reuses existing window
                r_reuse = ex.run_one(Intent("open_app", target="notepad", args={"launch_target": "notepad.exe"}))
                self.assertEqual(r_reuse.action_taken, "focus_reuse")
                m_foc.assert_called_once_with(10)
                m_pop.assert_not_called()

                # With explicit Chrome profile_dir -> MUST launch with --profile-directory (no reuse!)
                m_foc.reset_mock()
                with mock.patch.object(ex, "_wait_foreground_change", return_value=(True, "Chrome")):
                    ex.run_one(
                        Intent(
                            "open_app",
                            target="Google Chrome (Himanshu)",
                            args={"launch_target": "chrome.exe", "browser_exe": "chrome.exe", "profile_dir": "Profile 1"},
                        )
                    )
                m_foc.assert_not_called()
                m_pop.assert_called_once()

    def test_office_ops_roundtrip_no_overwrite_and_mcp_refusal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "Documents"
            out_dir = root / "Aero"
            root.mkdir()

            # PPTX + unique suffix collision protection
            p1 = office_ops.create_pptx("AI Deck", out_dir=out_dir, allowed_roots=[root])
            p2 = office_ops.create_pptx("AI Deck", out_dir=out_dir, allowed_roots=[root])
            self.assertTrue(p1["ok"] and Path(p1["path"]).is_file())
            self.assertTrue(p2["ok"] and p2["path"] != p1["path"])

            # DOCX
            d1 = office_ops.create_docx("Project Brief", sections=[{"heading": "Goals", "body": "Ship v0.3.0", "bullets": ["Fast", "Safe"]}], out_dir=out_dir, allowed_roots=[root])
            self.assertTrue(d1["ok"] and Path(d1["path"]).is_file())

            # XLSX
            x1 = office_ops.create_xlsx("Expenses", headers=["Item", "Cost"], rows=[["Chai", 20]], out_dir=out_dir, allowed_roots=[root])
            self.assertTrue(x1["ok"] and Path(x1["path"]).is_file())

            # PDF create -> read -> merge using pypdf
            from pypdf import PdfWriter

            pdf_a = root / "a.pdf"
            pdf_b = root / "b.pdf"
            for dst in (pdf_a, pdf_b):
                w = PdfWriter()
                w.add_blank_page(width=200, height=200)
                with dst.open("wb") as fh:
                    w.write(fh)
                w.close()

            rd = office_ops.read_pdf(str(pdf_a), allowed_roots=[root])
            self.assertTrue(rd["ok"])
            self.assertEqual(rd["pages"], 1)

            mg = office_ops.merge_pdfs([str(pdf_a), str(pdf_b)], filename="combo.pdf", out_dir=out_dir, allowed_roots=[root])
            self.assertTrue(mg["ok"])
            self.assertEqual(office_ops.read_pdf(mg["path"], allowed_roots=[root])["pages"], 2)

            # Blocks protected path (.env)
            bad = office_ops.read_pdf(str(Path.home() / ".aero" / ".env"))
            self.assertFalse(bad["ok"])

            # CLI dry-run JSON purity
            out_buf = io.StringIO()
            with redirect_stdout(out_buf):
                rc = cli.main(["office", "pptx", "DryRun Deck", "--dry-run", "--json"])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(out_buf.getvalue())["status"], "dry_run")

            # Router + MCP refusal (-32001)
            mem = MemoryStore(path=Path(td) / "m.sqlite")
            brain = AeroBrain(env_path=Path(td) / ".env", config_path=Path(td) / "b.json", environ={}, mode="ollama")
            r = IntentRouter(AppIndex(), brain=brain, memory=mem)
            self.assertEqual(r.route("create ppt on AI agents")[0].kind, "office_ops")
            old = mcp_server._ROUTER
            mcp_server._ROUTER = r
            try:
                ref = mcp_server.desktop_run("create ppt on AI agents")
                self.assertIn("Refused over MCP (-32001)", ref)
            finally:
                mcp_server._ROUTER = old

    def test_existing_media_tab_prompts_reuse_or_new_tab(self) -> None:
        from local_agent.runner import match_tab_choice

        # Voice choice parser (English, Hinglish, Hindi)
        self.assertEqual(match_tab_choice("new tab me kholo"), "new_tab")
        self.assertEqual(match_tab_choice("open in new tab"), "new_tab")
        self.assertEqual(match_tab_choice("नए टैब में"), "new_tab")
        self.assertEqual(match_tab_choice("isko play karo"), "reuse")
        self.assertEqual(match_tab_choice("play that tab"), "reuse")
        self.assertEqual(match_tab_choice("यही चलाओ"), "reuse")
        self.assertEqual(match_tab_choice("rehne do"), "cancel")
        self.assertIsNone(match_tab_choice("open notepad"))

        # Window & URL media detection
        wins = [{"hwnd": 55, "title": "Home - NetMirror - Google Chrome", "proc": "chrome.exe", "minimized": False}]
        mw = window_reuse.find_media_browser_window(windows=wins)
        self.assertIsNotNone(mw)
        self.assertEqual(mw["tab"], "Home - NetMirror")
        self.assertTrue(window_reuse.is_media_url("https://www.youtube.com/results?search_query=lofi"))
        self.assertFalse(window_reuse.is_media_url("https://github.com/trending"))

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            ex = WindowsExecutor(
                overlay=None,
                killswitch=KillSwitch(),
                brain=AeroBrain(env_path=p / ".env", config_path=p / "b.json", environ={}, mode="ollama"),
                memory=MemoryStore(path=p / "m.sqlite"),
            )
            with (
                mock.patch("local_agent.window_reuse.find_media_browser_window", return_value=mw),
                mock.patch("local_agent.cdp_client.check_media_cdp", return_value={"playing": True, "resumed": False}),
            ):
                ask = ex.run_one(
                    Intent("open_url", target="https://www.youtube.com", args={"label": "YouTube", "caller_mode": "voice"}),
                    reply_lang="hinglish",
                )
            self.assertTrue(ask.ok)
            self.assertEqual(ask.action_taken, "await_tab_choice")
            self.assertIn("Isko play karu ya naye tab me kholu?", ask.message)

            # Choosing reuse focuses existing window and resumes CDP media if paused
            with (
                mock.patch("local_agent.window_reuse.find_media_browser_window", return_value=mw),
                mock.patch("local_agent.window_reuse.focus_and_restore", return_value=True) as m_foc,
                mock.patch("local_agent.cdp_client.check_media_cdp", return_value={"playing": False, "resumed": True}),
                mock.patch("local_agent.executor._foreground_anchor", return_value=(100, 100)),
            ):
                reused = ex.run_one(
                    Intent("open_url", target="https://www.youtube.com", args={"label": "YouTube", "caller_mode": "voice", "tab_choice": "reuse"}),
                    reply_lang="hinglish",
                )
            self.assertEqual(reused.action_taken, "tab_reuse")
            self.assertIn("resumed playback", reused.message)
            m_foc.assert_called_once_with(55)

            # Choosing new_tab skips reuse and opens a new tab
            with (
                mock.patch("local_agent.window_reuse.find_matching_browser_tab") as m_match,
                mock.patch("local_agent.executor.webbrowser.open_new_tab", return_value=True) as m_open,
                mock.patch.object(ex, "_wait_foreground_change", return_value=(False, "")),
            ):
                nt = ex.run_one(
                    Intent("open_url", target="https://www.youtube.com", args={"label": "YouTube", "caller_mode": "voice", "tab_choice": "new_tab"}),
                    reply_lang="hinglish",
                )
            self.assertEqual(nt.action_taken, "open_url")
            m_match.assert_not_called()
            m_open.assert_called_once_with("https://www.youtube.com")


if __name__ == "__main__":
    unittest.main()
