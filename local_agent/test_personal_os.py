"""Isolated offline unit tests for Phase 9.2 Pillar A (briefing.py + tray.py)."""

from __future__ import annotations

import contextlib
import ctypes
import datetime as dt
import io
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from local_agent import briefing, cli, tray
from local_agent.memory import MemoryStore


class TestPersonalOS(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.mem = MemoryStore(path=self.root / "memory.sqlite")
        self.dl = self.root / "Downloads"
        self.dl.mkdir()
        self.out_dir = self.root / "briefings"
        self.cfg_p = self.root / "briefing.json"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_briefing_offline_languages_and_markdown_card(self) -> None:
        (self.dl / "notes.pdf").write_bytes(b"pdf")
        (self.dl / "secret.pem").write_bytes(b"key")
        self.mem.save_timer("t1", time.time() + 1800, 1800, "Drink water")
        self.mem.queue_approval("playbook:test", '{"kind":"system_info","target":"time","args":{}}', "check time")
        fixed = dt.datetime(2026, 12, 19, 8, 30)

        for lang, marker in (("en", "Good morning, it is 08:30"), ("hinglish", "abhi time 08:30"), ("hi", "नमस्ते, अभी समय 08:30")):
            data = briefing.build_briefing(
                memory=self.mem,
                config_path=self.cfg_p,
                briefings_dir=self.out_dir,
                downloads_dir=self.dl,
                lang=lang,
                save=True,
                now_dt=fixed,
            )
            self.assertIn(marker, data["spoken_summary"])
            self.assertLessEqual(len(data["spoken_summary"]), 220)
            self.assertEqual(data["recent_downloads"], ["notes.pdf"])
            self.assertEqual(len(data["timers"]), 1)
            self.assertEqual(len(data["approvals"]), 1)
            self.assertTrue(Path(data["saved_path"]).is_file())

    def test_ics_parser_and_open_meteo_mock_and_graceful_failure(self) -> None:
        ics = (
            "BEGIN:VCALENDAR\r\n"
            "BEGIN:VEVENT\r\n"
            "DTSTART:20261219T093000\r\n"
            "SUMMARY:Team Standup\r\n"
            "END:VEVENT\r\n"
            "BEGIN:VEVENT\r\n"
            "DTSTART:20261219T140000\r\n"
            "SUMMARY:Client\r\n"
            "  Call\r\n"
            "END:VEVENT\r\n"
            "BEGIN:VEVENT\r\n"
            "DTSTART:20261220T100000\r\n"
            "SUMMARY:Tomorrow Event\r\n"
            "END:VEVENT\r\n"
            "END:VCALENDAR\r\n"
        )
        evs = briefing.parse_ics_today(ics, dt.date(2026, 12, 19))
        self.assertEqual(evs, [{"start": "09:30", "title": "Team Standup"}, {"start": "14:00", "title": "Client Call"}])
        # Non-HTTPS ICS URLs refused without calling urlopen.
        with mock.patch("local_agent.briefing.urllib.request.urlopen") as u_mock:
            self.assertEqual(briefing._fetch_ics_events("http://example.com/cal.ics", dt.date(2026, 12, 19)), [])
        u_mock.assert_not_called()

        self.cfg_p.write_text(json.dumps({"city": "Delhi", "lat": 28.6139, "lon": 77.2090, "ics_url": "https://example.com/cal.ics"}), encoding="utf-8")
        with (
            mock.patch("local_agent.briefing._fetch_open_meteo", return_value={"city": "Delhi", "temp_c": 21.5, "condition": "clear sky"}),
            mock.patch("local_agent.briefing._fetch_ics_events", return_value=evs),
        ):
            data = briefing.build_briefing(memory=self.mem, config_path=self.cfg_p, downloads_dir=self.dl, lang="hinglish", save=False)
        self.assertEqual(data["weather"]["temp_c"], 21.5)
        self.assertIn("Delhi", data["spoken_summary"])
        self.assertEqual(len(data["events"]), 2)

        # Offline errors omit unavailable sources silently without raising.
        with (
            mock.patch("local_agent.briefing._fetch_open_meteo", side_effect=RuntimeError("offline")),
            mock.patch("local_agent.briefing._fetch_ics_events", side_effect=RuntimeError("timeout")),
        ):
            data_off = briefing.build_briefing(memory=self.mem, config_path=self.cfg_p, downloads_dir=self.dl, lang="en", save=False)
        self.assertIsNone(data_off["weather"])
        self.assertEqual(data_off["events"], [])

    def test_tray_icon_menu_and_struct(self) -> None:
        from PIL import Image

        png = self.root / "orb.png"
        ico = self.root / "orb.ico"
        Image.new("RGBA", (64, 64), (56, 189, 248, 255)).save(png, format="PNG")
        res = tray.ensure_tray_icon_file(png_path=png, ico_path=ico)
        self.assertEqual(res, ico)
        self.assertEqual(ico.read_bytes()[:4], b"\x00\x00\x01\x00")

        items_off = tray.build_menu_items({"standby_running": False, "pending_approvals": 2, "active_timers": 1, "playbooks": ["coding_mode", "focus_mode"]})
        labels = [i["label"] for i in items_off]
        self.assertIn("Approval Inbox (2)", labels)
        self.assertIn("Aero Status (timers: 1)", labels)
        self.assertIn("Start Standby Listener", labels)
        self.assertIn("Playbook: coding_mode", labels)
        self.assertTrue(next(i for i in items_off if i["action"] == "standby")["enabled"])

        items_on = tray.build_menu_items({"standby_running": True, "pending_approvals": 0, "active_timers": 0, "playbooks": []})
        self.assertFalse(next(i for i in items_on if i["action"] == "standby")["enabled"])
        self.assertGreater(ctypes.sizeof(tray._NOTIFYICONDATAW), 500)

    def test_cli_briefing_json_pure_stdout(self) -> None:
        out = io.StringIO()
        with (
            mock.patch("local_agent.cli.MemoryStore", return_value=self.mem),
            mock.patch("local_agent.briefing.load_briefing_config", return_value={}),
            mock.patch("local_agent.briefing._recent_downloads", return_value=["resume.pdf"]),
            contextlib.redirect_stdout(out),
        ):
            rc = cli.main(["briefing", "--lang", "hinglish", "--no-save", "--json"])
        self.assertEqual(rc, 0)
        payload = json.loads(out.getvalue())
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["data"]["recent_downloads"], ["resume.pdf"])

    def test_phase9_4_integration_status_files_and_voice_hooks(self) -> None:
        import asyncio
        from aero_core.safety.killswitch import KillSwitch
        from local_agent import playbooks, runner
        from local_agent.models import ExecutionResult
        from local_agent.router import IntentRouter

        # 1) _cmd_files passes auto_confirm= (regression fix for yes= keyword bug)
        out_f = io.StringIO()
        with (
            mock.patch("local_agent.file_ops.execute_file_op", return_value={"ok": True, "message": "Sorted 0 files"}) as fo_m,
            mock.patch.object(cli, "make_confirm_fn", return_value=lambda _it: False) as mc_m,
            contextlib.redirect_stdout(out_f),
        ):
            rc_f = cli.main(["files", "sort", "downloads", "--json"])
        self.assertEqual(rc_f, 1)
        mc_m.assert_called_once_with(auto_confirm=False, json_mode=True)
        fo_m.assert_called_once()  # dry-run preview only; cancelled before execute

        # 2) _cmd_status reports playbooks, pending_approvals, active_timers, and cdp_9222
        self.mem.queue_approval("playbook:demo", '{"kind":"system_info","target":"time","args":{}}', "check time")
        self.mem.save_timer("t94", time.time() + 600, 600, "Break")
        pb_dir = self.root / "pbs"
        playbooks.ensure_starter_playbooks(pb_dir)
        out_st = io.StringIO()
        with (
            mock.patch("local_agent.cli.MemoryStore", return_value=self.mem),
            mock.patch("local_agent.playbooks.DEFAULT_PLAYBOOKS_DIR", pb_dir),
            mock.patch("local_agent.cdp_client.probe_cdp", return_value=[{"type": "page"}]),
            mock.patch("local_agent.cli._probe_http", return_value=False),
            mock.patch("local_agent.cli._probe_port", return_value=False),
            mock.patch("local_agent.cli._running_aero_processes", return_value={"whisper-server": 0, "ollama": 0, "llama-server": 0, "python": 1}),
            mock.patch("local_agent.cli._collect_model_availability", return_value={"ollama_installed": [], "ollama_loaded": [], "whisper_models": []}),
            mock.patch("local_agent.cli._memory_headroom", return_value={}),
            mock.patch("local_agent.cli._vram_headroom", return_value={}),
            contextlib.redirect_stdout(out_st),
        ):
            rc_st = cli.main(["status", "--json"])
        self.assertEqual(rc_st, 0)
        st_data = json.loads(out_st.getvalue())["data"]
        self.assertEqual(st_data["playbooks"], 3)
        self.assertEqual(st_data["pending_approvals"], 1)
        self.assertEqual(st_data["active_timers"], 1)
        self.assertTrue(st_data["cdp_9222"])

        # 3) _is_briefing_phrase + _run_voice briefing & playbook hooks
        self.assertTrue(runner._is_briefing_phrase("Good morning Aero!"))
        self.assertTrue(runner._is_briefing_phrase("subah ki briefing"))
        self.assertFalse(runner._is_briefing_phrase("open chrome"))

        async def _voice_hooks() -> tuple[list[str], list[str]]:
            from local_agent.test_router import _FakeOverlay, _SequenceSTT, _chunk_pcm, _silence_pcm16, _tone_pcm16

            overlay = _FakeOverlay()
            ks = KillSwitch()
            spoken: list[str] = []
            ran: list[str] = []
            q: asyncio.Queue[tuple[bytes, int] | None] = asyncio.Queue()

            class _Ex:
                def __init__(self) -> None:
                    self.overlay = overlay
                    self.killswitch = ks

                def run_one(self, it, reply_lang="en"):
                    ran.append(f"{it.kind}:{it.target}")
                    return ExecutionResult(True, f"ran {it.kind}:{it.target}", verified=True, action_taken=it.kind)

                def run_all(self, intents, reply_lang="en"):
                    return [self.run_one(i, reply_lang=reply_lang) for i in intents]

            class _Spk:
                enabled = True
                def start(self) -> None: pass
                def stop(self) -> None: pass
                def cancel(self) -> None: pass
                def say_sync(self, text: str, clean: bool = True, lang: str = "auto") -> bool:
                    spoken.append(text)
                    return True

            async def _stream():
                while True:
                    item = await q.get()
                    if item is None:
                        return
                    yield item

            steps = ["good morning aero", "focus mode", "exit voice"]
            stt = _SequenceSTT(steps)
            router = IntentRouter(memory=self.mem)

            async def _feed() -> None:
                for idx in range(len(steps)):
                    prev_len = len(overlay.statuses)
                    for c in _chunk_pcm(_silence_pcm16(0.08) + _tone_pcm16(0.45, dbfs=-46.0) + _silence_pcm16(0.55)):
                        await q.put((c, 16000))
                    while stt.calls < idx + 1:
                        await asyncio.sleep(0.01)
                    if idx < len(steps) - 1:
                        while not (len(overlay.statuses) > prev_len and overlay.statuses[-1][0] == "Listening..."):
                            await asyncio.sleep(0.01)
                await q.put(None)

            feeder = asyncio.create_task(_feed())
            with (
                mock.patch("local_agent.runner.UserInputMonitor") as mon_cls,
                mock.patch("local_agent.playbooks.DEFAULT_PLAYBOOKS_DIR", pb_dir),
                mock.patch("local_agent.briefing.build_briefing", return_value={"spoken_summary": "Briefing OK test."}),
                mock.patch("local_agent.runner.log_utterance"),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                mon_cls.return_value.start.return_value = mon_cls.return_value
                rc_v = await runner._run_voice(
                    use_overlay=False,
                    standby=False,
                    audio_source=_stream(),
                    stt=stt,
                    router=router,
                    executor=_Ex(),  # type: ignore[arg-type]
                    use_llm=False,
                    speaker=_Spk(),  # type: ignore[arg-type]
                )
            await feeder
            self.assertEqual(rc_v, 0)
            return spoken, ran

        spoken, ran = asyncio.run(_voice_hooks())
        self.assertTrue(any("Briefing OK test" in s for s in spoken), spoken)
        self.assertIn("volume:set", ran)
        self.assertIn("system_info:time", ran)


if __name__ == "__main__":
    unittest.main()
