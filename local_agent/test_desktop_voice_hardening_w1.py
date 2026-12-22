"""Wave 1 regression tests for desktop, input-tagging, privacy, voice, DPI & OCR hardening."""

from __future__ import annotations

import asyncio
import io
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from aero_core._win32 import OUR_TAG
from aero_core.act.interrupt import UserInputMonitor
from aero_core.audio import utterance
from aero_core.capture import displays_win
from aero_core.safety.killswitch import KillSwitch

from local_agent import (
    cloud_consent,
    executor_ide,
    ide_inspector,
    ide_relay,
    media_agent,
    pc_skills,
    runner_stt,
    screen_context,
    screen_find,
    speaker as speaker_mod,
    vision_fallback,
)
from local_agent.brain import AeroBrain, BrainReply
from local_agent.executor import WindowsExecutor
from local_agent.models import Intent


class TestDesktopVoiceHardeningW1(unittest.TestCase):
    def test_01_screen_context_title_override_resolves_fg_proc(self) -> None:
        with mock.patch.object(screen_context, "_get_foreground_process_name", return_value="keepass.exe"):
            info = screen_context.identify_active_window(title_override="Untitled Document")
        self.assertTrue(info["sensitive"])
        self.assertEqual(info["process_name"], "keepass.exe")

        # Explicit override still wins when caller already knows the real process.
        with mock.patch.object(screen_context, "_get_foreground_process_name", return_value="keepass.exe"):
            info_ov = screen_context.identify_active_window(title_override="Notes", process_name_override="notepad.exe")
        self.assertFalse(info_ov["sensitive"])
        self.assertEqual(info_ov["process_name"], "notepad.exe")

    def test_02_sensitive_process_name_forwarded_everywhere(self) -> None:
        # ide_inspector blocks benign title when process is sensitive.
        snap = ide_inspector.extract_antigravity_snapshot(
            windows=[{"hwnd": 101, "title": "Workspace", "proc": "antigravity ide.exe", "minimized": False}],
            uia_dump_fn=lambda _h: [],
            ocr_fn=lambda _h: "",
        )
        # Verify is_sensitive_window receives process_name=...
        with mock.patch.object(ide_inspector, "is_sensitive_window", return_value=True) as sens_m:
            snap_blk = ide_inspector.extract_antigravity_snapshot(
                windows=[{"hwnd": 101, "title": "Workspace", "proc": "antigravity ide.exe", "minimized": False}],
            )
        self.assertTrue(snap_blk.get("blocked_sensitive"))
        sens_m.assert_called_once_with("Workspace", process_name="antigravity ide.exe")
        self.assertIsInstance(snap, dict)

        # ide_relay read_last_response forwards process_name.
        with mock.patch.object(ide_relay, "is_sensitive_window", return_value=True) as relay_m:
            r_blk = ide_relay.read_last_response(
                windows=[{"hwnd": 202, "title": "Project", "proc": "antigravity ide.exe", "minimized": False}],
                pinned_hwnd=202,
            )
        self.assertEqual(r_blk["state"], "sensitive_blocked")
        relay_m.assert_called_once_with("Project", process_name="antigravity ide.exe")

        # ide_relay send_ide_reply forwards process_name.
        with (
            mock.patch.object(ide_relay, "_hwnd_title_and_proc", return_value=("Project", "antigravity ide.exe")),
            mock.patch.object(ide_relay, "is_sensitive_window", return_value=True) as send_m,
        ):
            s_blk = ide_relay.send_ide_reply(202, "hi", explicit_send=True)
        self.assertEqual(s_blk["error"], "sensitive_blocked")
        send_m.assert_called_once_with("Project", process_name="antigravity ide.exe")

        # vision_fallback blocks sensitive process even with benign window title.
        with mock.patch.object(vision_fallback, "_resolve_window_proc", return_value="bitwarden.exe"):
            loc = vision_fallback.locate_target("OK", window_title="Untitled")
            clk = vision_fallback.locate_and_click("OK", window_title="Untitled")
        self.assertEqual(loc.status, "blocked_sensitive")
        self.assertEqual(clk.status, "blocked_sensitive")

        # executor _click_target blocks sensitive process even with benign window title.
        ex = WindowsExecutor(overlay=None, killswitch=KillSwitch(), brain=mock.Mock())
        with (
            mock.patch("local_agent.screen_find.resolve_target_fused", return_value=mock.Mock(status="miss")),
            mock.patch("local_agent.executor._foreground_info", return_value=(77, "Untitled")),
            mock.patch("local_agent.executor._proc_name_for_hwnd", return_value="keepass.exe"),
        ):
            res = ex._click_target(Intent("click_target", target="Save"))
        self.assertFalse(res.ok)
        self.assertEqual(res.action_taken, "vision_blocked_sensitive")

        # executor_ide forwards process_name on sensitive check.
        ex_ide = mock.Mock()
        ex_ide.killswitch = KillSwitch()
        ex_ide._find_app_hwnds.return_value = [303]
        ex_ide._window_title_for_hwnd.return_value = "Workspace"
        ex_ide._overlay_state = mock.Mock()
        ex_ide._status = mock.Mock()
        with (
            mock.patch("local_agent.executor._foreground_info", return_value=(303, "Workspace")),
            mock.patch.object(executor_ide, "_proc_name_for_hwnd", return_value="1password.exe"),
        ):
            ide_res = executor_ide.ide_relay(ex_ide, Intent("ide_relay", target="reply"))
        self.assertEqual(ide_res.action_taken, "ide_relay_sensitive_blocked")

        # pc_skills.skill_desktop_type_text checks foreground process name.
        with (
            mock.patch("local_agent.screen_find.get_screen_context", return_value=("Untitled", [])),
            mock.patch.object(pc_skills, "_hwnd_proc_name", return_value="authy.exe"),
        ):
            t_res = pc_skills.skill_desktop_type_text({"text": "hello"}, {})
        self.assertFalse(t_res["ok"])
        self.assertIn("sensitive", t_res["error"].lower())

    def test_03_executor_run_vision_no_longer_passes_no_confirm(self) -> None:
        ex = WindowsExecutor(overlay=None, killswitch=KillSwitch())
        seen_cmds: list[list[str]] = []

        def _fake_tracked(cmd, **_kw):
            seen_cmds.append(list(cmd))
            return 0, "", ""

        with mock.patch("local_agent.executor.run_tracked", side_effect=_fake_tracked):
            res = ex._run_vision("open calculator")
        self.assertTrue(res.ok)
        self.assertEqual(len(seen_cmds), 1)
        self.assertNotIn("--no-confirm", seen_cmds[0])
        self.assertIn("--live", seen_cmds[0])

    def test_04_executor_move_to_and_drag_use_virtual_bounds_and_killswitch(self) -> None:
        ex = WindowsExecutor(overlay=None, killswitch=KillSwitch())
        posted = []
        ex.backend = mock.Mock()
        ex.backend._virtual_screen.return_value = (-1920, 0, 3840, 1080)
        ex.backend.post.side_effect = lambda ev: posted.append(ev)
        ex.smooth_move_to = mock.Mock()  # type: ignore[method-assign]

        with mock.patch("local_agent.executor._cursor_pos", return_value=(-500, 300)):
            res_mv = ex._move_to(Intent("move", target="xy", args={"x": -1200, "y": 400}))
        self.assertTrue(res_mv.ok)
        ex.smooth_move_to.assert_called_once()
        tx, ty = ex.smooth_move_to.call_args.args[:2]
        self.assertEqual((tx, ty), (-1200, 400))

        # Drag clamps to virtual bounds and emits mouse_move -> mouse_down -> mouse_drag* -> mouse_up.
        with mock.patch("local_agent.executor._cursor_pos", return_value=(0, 0)):
            res_dr = ex._drag(
                Intent("drag", args={"start_x": -2500, "start_y": -10, "end_x": 500, "end_y": 600, "steps": 3, "step_ms": 0})
            )
        self.assertTrue(res_dr.ok)
        self.assertEqual(posted[0].kind, "mouse_move")
        self.assertEqual((posted[0].x, posted[0].y), (-1920, 0))
        self.assertEqual(posted[1].kind, "mouse_down")
        self.assertEqual(posted[-1].kind, "mouse_up")
        self.assertEqual(sum(1 for e in posted if e.kind == "mouse_drag"), 3)

        # Drag aborts cleanly when killswitch is already stopped.
        ex.killswitch.trigger("test stop")
        posted.clear()
        res_stop = ex._drag(Intent("drag", args={"x1": 0, "y1": 0, "x2": 100, "y2": 100}))
        self.assertFalse(res_stop.ok)
        self.assertEqual(res_stop.action_taken, "drag_cancelled")
        self.assertEqual(posted, [])

    def test_05_pc_skills_checks_isjunction(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            jpath = Path(td) / "junc"
            jpath.mkdir()
            with (
                mock.patch.object(os.path, "isjunction", return_value=True, create=True),
                mock.patch.object(pc_skills, "is_protected_path", return_value=(False, "")),
            ):
                self.assertTrue(pc_skills._is_link_or_junction(jpath))
                ok_c, _p, err = pc_skills._check_path(str(jpath))
                # Junction pointing to safe dir passes target check; broken junction fails closed.
                self.assertTrue(ok_c, err)
            with (
                mock.patch.object(os.path, "isjunction", return_value=True, create=True),
                mock.patch.object(pc_skills, "is_protected_path", return_value=(True, "Protected target")),
            ):
                ok_prot, _pp, err_prot = pc_skills._check_path(str(jpath))
                self.assertFalse(ok_prot)
                self.assertIn("Protected target", err_prot)
            with (
                mock.patch.object(os.path, "isjunction", return_value=True, create=True),
                mock.patch.object(Path, "resolve", side_effect=[jpath, OSError("broken")]),
            ):
                ok_bad, _p2, err_bad = pc_skills._check_path(str(jpath))
                self.assertFalse(ok_bad)
                self.assertIn("junction", err_bad.lower())

    def test_06_screen_find_ocr_in_memory_and_tagged_sendinput(self) -> None:
        from PIL import Image

        img = Image.new("RGB", (64, 24), (255, 255, 255))
        seen_reqs: list[dict] = []

        def _fake_req(payload, timeout_s=4.5):
            seen_reqs.append(dict(payload))
            return ["0|4|4|30|12|Hello"]

        with (
            mock.patch.object(screen_find._PS_BRIDGE, "request", side_effect=_fake_req),
            mock.patch.object(screen_find.tempfile, "mkstemp", side_effect=AssertionError("must not touch temp disk!")),
        ):
            boxes = screen_find._ocr_boxes_from_image(img, off_x=10, off_y=20)
        self.assertEqual(len(seen_reqs), 1)
        self.assertEqual(seen_reqs[0]["op"], "ocr_b64")
        self.assertTrue(seen_reqs[0]["png_b64"])
        self.assertEqual([(b.text, b.x, b.y) for b in boxes], [("Hello", 14, 24)])

        # _send_vk_combo uses tagged WindowsBackend (OUR_TAG) instead of keybd_event.
        sent_batches: list[list] = []
        with mock.patch("aero_core.act.windows.WindowsBackend") as wb_cls:
            wb = wb_cls.return_value
            wb._vk_inputs.side_effect = lambda vk, up=False: [mock.Mock(ki=mock.Mock(wVk=vk, dwExtraInfo=OUR_TAG), up=up)]
            wb._dispatch.side_effect = lambda inps: sent_batches.append(list(inps))
            screen_find._send_vk_combo((0x11, 0x56))
        self.assertEqual(len(sent_batches), 4)
        self.assertTrue(all(inp.ki.dwExtraInfo == OUR_TAG for batch in sent_batches for inp in batch))

    def test_07_media_agent_and_vision_fallback_tag_events_with_our_tag(self) -> None:
        media_batches: list[list] = []
        with mock.patch("aero_core.act.windows.WindowsBackend") as wb_cls:
            wb = wb_cls.return_value
            wb._vk_inputs.side_effect = lambda vk, up=False: [mock.Mock(ki=mock.Mock(wVk=vk, dwExtraInfo=OUR_TAG))]
            wb._dispatch.side_effect = lambda inps: media_batches.append(list(inps))
            r1 = media_agent.control_playback("play_pause")
            r2 = media_agent._default_tap_vk(0x20)
        self.assertTrue(r1["ok"])
        self.assertTrue(r2)
        self.assertEqual(len(media_batches), 2)
        self.assertTrue(all(inp.ki.dwExtraInfo == OUR_TAG for batch in media_batches for inp in batch))

        posted = []
        with mock.patch("aero_core.act.windows.WindowsBackend") as wb_cls:
            wb = wb_cls.return_value
            wb.post.side_effect = lambda ev: posted.append(ev)
            ok, note = vision_fallback._default_click_xy(120, 240)
        self.assertEqual((ok, note), (True, "clicked"))
        self.assertEqual([(e.kind, e.button, e.x, e.y) for e in posted], [("mouse_down", "left", 120, 240), ("mouse_up", "left", None, None)])

    def test_08_user_input_monitor_ignores_tagged_and_triggers_takeover(self) -> None:
        ks = KillSwitch()
        takeovers: list[tuple[str, int | None]] = []
        mon = UserInputMonitor(ks, on_user_input=lambda k, kc, _at: takeovers.append((k, kc)))
        # Tagged OUR_TAG events must be ignored.
        mon.handle("mouse_down", None, tagged=True, now=1.0)
        mon.handle("key_down", 0x41, tagged=True, now=1.1)
        self.assertEqual(takeovers, [])
        # Physical user click triggers callback.
        mon.handle("mouse_down", None, tagged=False, now=1.2)
        self.assertEqual(takeovers, [("mouse_down", None)])
        # Verify runner.py wires on_user_input and calls ks.reset() (no direct _stopped.clear).
        runner_src = Path("local_agent/runner.py").read_text(encoding="utf-8")
        self.assertIn("on_user_input=_on_user_input", runner_src)
        self.assertIn("ks.reset()", runner_src)
        self.assertNotIn("ks._stopped.clear()", runner_src)

    def test_09_runner_stt_respects_local_only_and_consent_gate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            env_keys = {"GROQ_API_KEY": "gsk_TestKey123456789012345", "GEMINI_API_KEY": "AIzaTestKey123456789012345"}
            b = AeroBrain(env_path=p / ".env", config_path=p / "b.json", environ=env_keys, mode="auto")
            fb = mock.Mock()
            fb.transcribe = mock.AsyncMock(return_value="local whisper text")
            hstt = runner_stt.HybridSTT(b, fb)

            # AERO_STT_LOCAL_ONLY=1 blocks cloud STT completely.
            with (
                mock.patch.dict(os.environ, {"AERO_STT_LOCAL_ONLY": "1"}, clear=False),
                mock.patch.object(b, "transcribe_audio_groq") as g_m,
                mock.patch.object(b, "transcribe_audio") as gem_m,
            ):
                out = asyncio.run(hstt.transcribe(b"\x01\x00" * 1600, 16000))
            self.assertEqual((out, hstt.last_provider, hstt.last_fallback_reason), ("local whisper text", "local", "cloud_stt_disabled"))
            g_m.assert_not_called()
            gem_m.assert_not_called()

            # AERO_STT_REQUIRE_CONSENT=1 denies without consent grant, allows once granted.
            with (
                mock.patch.dict(os.environ, {"AERO_HOME": td, "AERO_STT_REQUIRE_CONSENT": "1", "AERO_STT_LOCAL_ONLY": "0"}, clear=False),
                mock.patch.object(b, "transcribe_audio_groq", return_value=BrainReply(True, "cloud ok", "groq", "turbo")) as g_m,
            ):
                out_denied = asyncio.run(hstt.transcribe(b"\x01\x00" * 1600, 16000))
                self.assertEqual(out_denied, "local whisper text")
                g_m.assert_not_called()

                cloud_consent.grant_consent("groq_stt", ttl_s=60.0)
                out_ok = asyncio.run(hstt.transcribe(b"\x01\x00" * 1600, 16000))
                self.assertEqual((out_ok, hstt.last_provider), ("cloud ok", "groq"))
                g_m.assert_called_once()

    def test_10_speaker_local_only_en_in_voice_and_devanagari_warning(self) -> None:
        # local_only / env blocks edge_tts cloud egress.
        with mock.patch.dict(os.environ, {"AERO_TTS_LOCAL_ONLY": "1"}, clear=False):
            sp_lo = speaker_mod.Speaker(enabled=True, use_neural=True)
            self.assertFalse(sp_lo._use_neural)
            self.assertIsNone(sp_lo._synth_neural_mp3("hello", timeout_s=1.0))
            self.assertFalse(sp_lo.cloud_egress_used)

        # Prefer Indian OneCore voice (Heera/Ravi) over US David/Zira.
        class _Tok:
            def __init__(self, desc: str) -> None:
                self._desc = desc

            def GetDescription(self) -> str:
                return self._desc

        class _Tokens:
            def __init__(self, items: list[_Tok]) -> None:
                self._items = items
                self.Count = len(items)

            def Item(self, idx: int) -> _Tok:
                return self._items[idx]

        class _Voice:
            Voice = None

            def GetVoices(self) -> _Tokens:
                return _Tokens([
                    _Tok("Microsoft David Desktop - English (United States)"),
                    _Tok("Microsoft Heera - English (India)"),
                    _Tok("Microsoft Zira Desktop - English (United States)"),
                ])

        v = _Voice()
        chosen = speaker_mod.select_preferred_sapi_voice(v)
        self.assertIn("Heera", chosen)
        self.assertIsNotNone(v.Voice)

        # Offline Devanagari reply emits warning and sets dropped_offline_devanagari flag.
        fake_v = mock.Mock()
        sp_hi = speaker_mod.Speaker(enabled=True, voice_factory=lambda: fake_v, use_neural=False, local_only=True)
        buf = io.StringIO()
        with mock.patch("sys.stdout", buf):
            sp_hi.say_sync("नमस्ते दुनिया", clean=False, lang="hi")
        sp_hi.stop()
        self.assertTrue(sp_hi.dropped_offline_devanagari)
        self.assertEqual(sp_hi.last_backend, "dropped_offline_hi")
        self.assertIn("no_local_hi_voice", sp_hi.last_error)
        self.assertIn("TTS warn", buf.getvalue())

    def test_11_utterance_hinglish_stop_words_and_aero_typo_fix(self) -> None:
        for phrase in ("ruko", "band karo", "ruk jao", "bas karo", "chup", "hey aero ruko", "please aero band karo"):
            self.assertTrue(utterance.is_stop(phrase), phrase)
        self.assertFalse(utterance.is_stop("ruko mat chrome kholo"))

    def test_12_displays_win_dpi_scale_and_fallback(self) -> None:
        fake_shcore = mock.Mock()

        def _set_dpi(_hm, _t, dx, dy):
            dx._obj.value = 144
            dy._obj.value = 144
            return 0

        fake_shcore.GetDpiForMonitor.side_effect = _set_dpi
        with mock.patch.object(displays_win.ctypes, "WinDLL", return_value=fake_shcore):
            self.assertEqual(displays_win._monitor_dpi_scale(1), 1.5)

        with mock.patch.object(displays_win.ctypes, "WinDLL", side_effect=OSError("no shcore")):
            self.assertEqual(displays_win._monitor_dpi_scale(1), 1.0)


if __name__ == "__main__":
    unittest.main()
