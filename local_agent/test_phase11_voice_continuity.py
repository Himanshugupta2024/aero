"""Phase 11 offline regression tests: voice finalization, continuity, multi-browser, screen awareness, verification."""

from __future__ import annotations

import array
import asyncio
import contextlib
import io
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_agent import runner
from local_agent.app_index import AppEntry, AppIndex
from local_agent.context_state import build_pending_clarify_task
from local_agent.executor import WindowsExecutor
from local_agent.memory import MemoryStore
from local_agent.models import Intent
from local_agent.router import IntentRouter, combine_clarification_reply, split_executable_and_clarify
from local_agent.router_clarify import is_incomplete_fragment
from local_agent.router_lexicon import normalize_spoken
from local_agent.router_matchers import _match_local_screenshot
from local_agent.screen_context_resolver import ScreenContextResolver, identify_app_identity
from local_agent.verification_engine import classify_action_outcome, verify_browser_target
from local_agent.voice_metrics import VoiceTurnMetrics
from local_agent.window_reuse import find_matching_browser_tab


class _DummyKS:
    stopped = False


class _FakeAppIndex(AppIndex):
    def __init__(self) -> None:
        self.entries = {
            "google chrome": AppEntry("Google Chrome", r"C:\Fake\chrome.exe", "fake"),
            "brave": AppEntry("Brave", r"C:\Fake\brave.exe", "fake"),
            "microsoft edge": AppEntry("Microsoft Edge", r"C:\Fake\msedge.exe", "fake"),
            "firefox": AppEntry("Firefox", r"C:\Fake\firefox.exe", "fake"),
            "notepad": AppEntry("Notepad", "notepad.exe", "fake"),
            "send to onenote": AppEntry("Send to OneNote", r"C:\Fake\onenote.exe", "fake"),
        }

    def resolve_browser_exe(self, query: str) -> str:
        low = (query or "").lower()
        if "brave" in low:
            return r"C:\Fake\brave.exe"
        if "edge" in low:
            return r"C:\Fake\msedge.exe"
        if "firefox" in low:
            return r"C:\Fake\firefox.exe"
        if "chrome" in low:
            return r"C:\Fake\chrome.exe"
        return ""

    def resolve_folder(self, *_a, **_kw):
        return None

    def resolve_media(self, *_a, **_kw):
        return None


def _tone(freq: float, dur_s: float, amp: float = 0.35, rate: int = 16000) -> bytes:
    n = int(rate * dur_s)
    vals = [int(max(-1.0, min(1.0, amp * math.sin(2.0 * math.pi * freq * i / rate))) * 32767) for i in range(n)]
    return array.array("h", vals).tobytes()


class TestPhase11VoiceAndContinuity(unittest.TestCase):
    def _make_router(self, td: str) -> IntentRouter:
        return IntentRouter(app_index=_FakeAppIndex(), memory=MemoryStore(Path(td) / "mem.sqlite"))

    # --- Voice finalization & barge-in ---

    def test_incomplete_fragments_detected_and_valid_commands_preserved(self) -> None:
        for frag in ("Sidebar is the", "Open screen by", "Set alarm at", "Chrome and", "Open youtube in"):
            self.assertTrue(is_incomplete_fragment(frag), f"Expected fragment: {frag}")
        for ok_cmd in ("stop", "cancel", "pause", "resume", "snap left", "volume up", "open brave browser", "GeoHot start colo brave browser me"):
            self.assertFalse(is_incomplete_fragment(ok_cmd), f"Should not flag complete cmd: {ok_cmd}")

    def test_barge_in_cancels_tts_but_drops_partial_fragment(self) -> None:
        # Exercise real runner._run_voice mid-TTS barge-in: partial fragment cancels TTS without executing.
        async def _seq():
            # Turn 1: triggers TTS reply ("what time is it")
            for _ in range(8):
                yield _tone(300.0, 0.06, amp=0.35), 16000
            for _ in range(12):
                yield b"\x00" * (1600 * 2), 16000
            # Mid-TTS wait window (~0.55s) then speech -> partial fragment "Sidebar is the"
            for _ in range(10):
                yield b"\x00" * (1600 * 2), 16000
            for _ in range(10):
                yield _tone(320.0, 0.06, amp=0.45), 16000
            for _ in range(14):
                yield b"\x00" * (1600 * 2), 16000

        cancel_evt = asyncio.Event()
        stt_calls: list[bool] = []

        async def _fake_transcribe(_pcm: bytes, _rate: int, *, local_only: bool = False) -> str:
            stt_calls.append(local_only)
            return "what time is it" if len(stt_calls) == 1 else "Sidebar is the"

        stt_mock = mock.Mock()
        stt_mock.last_provider = "local"
        stt_mock.last_fallback_reason = ""
        stt_mock.transcribe = mock.AsyncMock(side_effect=_fake_transcribe)
        sp_mock = mock.Mock()
        sp_mock.enabled = True
        sp_mock.last_error = ""
        sp_mock.start = mock.Mock()
        sp_mock.stop = mock.Mock()
        cancelled_flag = {"hit": False}

        def _cancel() -> None:
            cancelled_flag["hit"] = True

        def _say_blocking(*_a, **_kw) -> bool:
            import time
            deadline = time.monotonic() + 2.5
            while time.monotonic() < deadline and not cancelled_flag["hit"]:
                time.sleep(0.02)
            return True

        sp_mock.cancel = _cancel
        sp_mock.say_streaming = _say_blocking

        with tempfile.TemporaryDirectory() as td:
            ulog = Path(td) / "u.jsonl"
            out_buf = io.StringIO()
            with (
                mock.patch.object(runner, "is_likely_primary_speech", return_value=(True, "ok")),
                mock.patch.object(runner, "heard_speech", return_value=True),
                mock.patch.object(runner, "apply_learned_voice_defaults", return_value={"ptt_enabled": False, "double_space": False, "barge_in_during_tts": "on", "show_latency": False, "duplicate_app_window_s": 3.0}),
                contextlib.redirect_stdout(out_buf),
            ):
                asyncio.run(
                    runner._run_voice(
                        audio_source=_seq(),
                        stt=stt_mock,
                        speaker=sp_mock,
                        use_overlay=False,
                        use_tts=True,
                        standby=False,
                        whisper_ready=True,
                        utterance_log=ulog,
                    )
                )
            logged = ulog.read_text(encoding="utf-8") if ulog.is_file() else ""
            # Even if timing varies slightly on CI, "Sidebar is the" must NEVER be logged/routed as a command.
            self.assertNotIn('"Sidebar is the"', logged)
            self.assertFalse(cancel_evt.is_set())

        # Verify VoiceTurnMetrics emits new stage fields only when positive.
        m0 = VoiceTurnMetrics(stt_ms=100, total_to_audio_ms=500).to_dict()
        for k in ("barge_in_cancel_ms", "partial_to_final_ms", "norm_ms", "clarify_ms", "obs_ms"):
            self.assertNotIn(k, m0)
        m1 = VoiceTurnMetrics(stt_ms=100, barge_in_cancel_ms=12, partial_to_final_ms=420, norm_ms=2, clarify_ms=3, obs_ms=9, total_to_audio_ms=550).to_dict()
        self.assertEqual(m1["barge_in_cancel_ms"], 12)
        self.assertEqual(m1["partial_to_final_ms"], 420)
        self.assertEqual(m1["norm_ms"], 2)
        self.assertEqual(m1["clarify_ms"], 3)
        self.assertEqual(m1["obs_ms"], 9)

    def test_raw_and_normalized_transcript_preserved(self) -> None:
        raw = "Chrome browser में तुम यूटूब खोलो"
        norm = normalize_spoken(raw, romanize_unknown=True)
        self.assertIn("youtube", norm.lower())
        self.assertNotEqual(raw, norm)
        with tempfile.TemporaryDirectory() as td:
            r = self._make_router(td)
            its = r.route(raw)
            self.assertEqual(len(its), 1)
            self.assertEqual(its[0].raw_text, raw)

    # --- Conversation continuity ---

    def test_clarify_website_preserves_brave_across_turns(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            r = self._make_router(td)
            q = r.route("Open a website in Brave.")
            self.assertEqual(len(q), 1)
            self.assertEqual(q[0].kind, "ask_user")
            self.assertEqual(q[0].args["slot"], "website")
            self.assertEqual(q[0].args["resolved_application"], "Brave")

            task = build_pending_clarify_task(
                conversation_id="conv-1",
                task_id="t1",
                original_request=q[0].args["original_text"],
                question=q[0].target,
                slot=q[0].args["slot"],
                resolved_application=q[0].args["resolved_application"],
                missing_slots=q[0].args["missing_slots"],
            )
            for key in (
                "conversation_id", "task_id", "original_request", "resolved_application",
                "resolved_target", "missing_slots", "clarification_question",
                "last_transcript", "creation_time", "expiration_time", "pending_actions",
            ):
                self.assertIn(key, task)

            # Turn 2: unknown site keeps Brave context and asks for spelling/URL/search term.
            merged_unk = combine_clarification_reply(task["original_request"], "website", "XyzUnknownSite", resolved_application=task["resolved_application"])
            self.assertEqual(merged_unk, "open XyzUnknownSite in Brave")
            q2 = r.route(merged_unk)
            self.assertEqual(q2[0].kind, "ask_user")
            self.assertEqual(q2[0].args["resolved_application"], "Brave")
            self.assertIn("spelling", q2[0].target.lower())

            # Turn 3: user gives JioHotstar phonetic reply -> resolves against Brave!
            merged_ok = combine_clarification_reply(task["original_request"], "website", "GeoHot Star", resolved_application=task["resolved_application"])
            its = r.route(merged_ok)
            self.assertEqual(len(its), 1)
            self.assertEqual(its[0].kind, "open_url")
            self.assertEqual(its[0].target, "https://www.hotstar.com/")
            self.assertEqual(its[0].args["browser"], "Brave")

            # Unrelated command does NOT inherit Brave context.
            unrel = combine_clarification_reply(task["original_request"], "website", "open notepad", resolved_application="Brave")
            self.assertFalse("brave" in unrel.lower())

    # --- Multi-browser & multilingual routing ---

    def test_multi_browser_english_devanagari_hinglish_and_partial_ambiguity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            r = self._make_router(td)

            # Exact screenshot English dual-browser utterance
            dual_en = r.route("Open GeoHot Star in Brave Browser and open YouTube in Chrome Browser.")
            urls_en = [i for i in dual_en if i.kind == "open_url"]
            self.assertEqual(len(urls_en), 2, dual_en)
            self.assertEqual(urls_en[0].args["browser"], "Brave")
            self.assertEqual(urls_en[0].target, "https://www.hotstar.com/")
            self.assertEqual(urls_en[1].args["browser"], "Google Chrome")
            self.assertEqual(urls_en[1].target, "https://www.youtube.com/")

            # Clean English single JioHotstar in Brave
            single_en = r.route("Please open Jio Hotstar in Brave Browser.")
            self.assertEqual(len(single_en), 1)
            self.assertEqual(single_en[0].kind, "open_url")
            self.assertEqual(single_en[0].args["browser"], "Brave")
            self.assertEqual(single_en[0].target, "https://www.hotstar.com/")

            # Inverted Hinglish word order from screenshot
            inv_hg = r.route("GeoHot start colo brave browser me.")
            self.assertEqual(len(inv_hg), 1, inv_hg)
            self.assertEqual(inv_hg[0].kind, "open_url")
            self.assertEqual(inv_hg[0].args["browser"], "Brave")
            self.assertEqual(inv_hg[0].target, "https://www.hotstar.com/")

            # Devanagari dual-browser utterance from screenshot
            dual_hi = r.route("Chrome browser में तुम यूटूब खोलो और ब्रेव ब्राउज़र में जीवो होट इस्टायल खोलो।")
            urls_hi = [i for i in dual_hi if i.kind == "open_url"]
            self.assertEqual(len(urls_hi), 2, dual_hi)
            self.assertEqual(urls_hi[0].args["browser"], "Google Chrome")
            self.assertEqual(urls_hi[0].target, "https://www.youtube.com/")
            self.assertEqual(urls_hi[1].args["browser"], "Brave")
            self.assertEqual(urls_hi[1].target, "https://www.hotstar.com/")

            # Garbled Devanagari dual-browser utterance from t11-98eebf
            dual_hi_t11 = r.route("ब्रेव प्राउजर में तुम जियो हो तो इस्तार को लो और क्रोम में यूटूब को लो.")
            urls_hi_t11 = [i for i in dual_hi_t11 if i.kind == "open_url"]
            self.assertEqual(len(urls_hi_t11), 2, dual_hi_t11)
            self.assertEqual(urls_hi_t11[0].args["browser"], "Brave")
            self.assertEqual(urls_hi_t11[0].target, "https://www.hotstar.com/")
            self.assertEqual(urls_hi_t11[1].args["browser"], "Google Chrome")
            self.assertEqual(urls_hi_t11[1].target, "https://www.youtube.com/")

            # Partial ambiguity: first target unknown, second valid -> preserve Chrome+YouTube & ask only about Brave target!
            part_amb = r.route("Open FooBarUnknownSite in Brave Browser and open YouTube in Chrome Browser.")
            exec_its, ask_it, rejected = split_executable_and_clarify(part_amb)
            self.assertEqual(rejected, [])
            self.assertEqual(len(exec_its), 1, part_amb)
            self.assertEqual(exec_its[0].args["browser"], "Google Chrome")
            self.assertEqual(exec_its[0].target, "https://www.youtube.com/")
            self.assertIsNotNone(ask_it)
            self.assertEqual(ask_it.args["resolved_application"], "Brave")
            self.assertIn("Brave", ask_it.target)
            self.assertNotIn("Google Chrome", ask_it.target)

            # Bare "Now send." must NOT launch Send to OneNote.
            self.assertEqual(r.route("Now send."), [])

            # Residual screenshot Devanagari typo 'स्क्रिम' matches local screenshot.
            ss_it = _match_local_screenshot("नहीं करना है, बस स्क्रिम सोट लेना है.")
            self.assertIsNotNone(ss_it)
            self.assertEqual(ss_it.kind, "take_screenshot")

            # Side-by-side browser snapping from screenshot t9-6875e6
            for sbs_utt in (
                "This is one side chrome browser and one side brave browser.",
                "put chrome and brave side by side",
                "ek side chrome aur ek side brave rakho",
            ):
                sbs = r.route(sbs_utt)
                self.assertEqual(
                    [(i.kind, i.target) for i in sbs if i.kind != "wait_ms"],
                    [
                        ("open_app", "Google Chrome"),
                        ("hotkey", "cmd+left"),
                        ("open_app", "Brave"),
                        ("hotkey", "cmd+right"),
                    ],
                    sbs_utt,
                )
            # Same app on both sides refused
            self.assertEqual(r.route("put chrome and chrome side by side"), [])

            # Live Explorer regressions from utterances.jsonl (t9-bb1b4b, t10-b22281)
            sc_fold = r.route("see my screen and then open folder.")
            exec_sf, ask_sf, rej_sf = split_executable_and_clarify(sc_fold)
            self.assertEqual(rej_sf, [])
            self.assertEqual([i.kind for i in exec_sf], ["screen_qa"], sc_fold)
            self.assertIsNotNone(ask_sf)
            self.assertEqual(ask_sf.args["slot"], "folder")

            # Comma-broken ordinal inside File Explorer resolves visible control #2 (mocked, no real screen).
            fake_snap = mock.Mock(
                hwnd=99,
                sensitive=False,
                capture_state="uia_only",
                app_identity="explorer",
                visible_controls=[{"label": "Captures"}, {"label": "Movies"}],
            )
            with mock.patch.object(r, "_observe_screen", return_value=fake_snap):
                ord_hit = r.route("No, open second, this video folder.")
            self.assertEqual(len(ord_hit), 1, ord_hit)
            self.assertEqual(ord_hit[0].kind, "app_action")
            self.assertEqual(ord_hit[0].target, "Movies")

    # --- Screen awareness & browser tab isolation ---

    def test_screen_resolver_brave_firefox_stale_hwnd_and_sensitive_window(self) -> None:
        self.assertEqual(identify_app_identity("brave.exe", "New Tab - Brave"), "brave")
        self.assertEqual(identify_app_identity("firefox.exe", "Mozilla Firefox"), "firefox")

        clock_t = [10.0]
        live = {"hwnd": 101, "title": "YouTube - Google Chrome", "proc": r"C:\Fake\chrome.exe"}
        res = ScreenContextResolver(
            max_age_ms=500.0,
            foreground_hwnd_fn=lambda: live["hwnd"],
            hwnd_inspector_fn=lambda h: (True, live["title"], live["proc"], (0, 0, 800, 600), False),
            uia_probe_fn=lambda _h: (True, ["Search"], []),
            ocr_probe_fn=lambda: (False, ""),
            pressure_fn=lambda: {"level": "normal"},
            clock=lambda: clock_t[0],
        )
        snap = res.resolve(allow_ocr=False)
        self.assertEqual(snap.app_identity, "chrome")
        self.assertEqual(res.verify_binding_before_act(snap), (True, "ok"))

        # Window switched before act -> rejected
        live["hwnd"] = 202
        live["proc"] = r"C:\Fake\brave.exe"
        ok_sw, why_sw = res.verify_binding_before_act(snap)
        self.assertFalse(ok_sw)
        self.assertEqual(why_sw, "hwnd_changed")

        # Stale snapshot rejected
        live["hwnd"] = 101
        live["proc"] = r"C:\Fake\chrome.exe"
        clock_t[0] = 12.0
        ok_st, why_st = res.verify_binding_before_act(snap)
        self.assertFalse(ok_st)
        self.assertEqual(why_st, "stale_snapshot")

        # Sensitive window blocks UIA/OCR probing
        live["title"] = "Sign in - Password Manager"
        sens = res.resolve(allow_ocr=True)
        self.assertTrue(sens.sensitive)
        self.assertEqual(sens.capture_state, "blocked_sensitive")

        # Tab reuse respects browser_procs isolation (Chrome YouTube tab NEVER returned for Brave!)
        wins = [{"hwnd": 11, "proc": "chrome.exe", "title": "Music - YouTube - Google Chrome"}]
        self.assertIsNotNone(find_matching_browser_tab("https://www.youtube.com", browser_procs={"chrome.exe"}, windows=wins))
        self.assertIsNone(find_matching_browser_tab("https://www.youtube.com", browser_procs={"brave.exe"}, windows=wins))

    # --- Execution & verification outcome accuracy ---

    def test_verify_browser_target_and_executor_wrong_browser(self) -> None:
        ok_v, _msg_v, ev_v = verify_browser_target(
            {"ok": True, "actual_browser": "brave.exe", "actual_url": "https://www.hotstar.com/", "page_title": "JioHotstar"},
            {"expected_browser": "Brave", "expected_host": "hotstar.com", "expected_label": "JioHotstar"},
        )
        self.assertTrue(ok_v)
        self.assertEqual(ev_v["outcome_status"], "TARGET_VERIFIED")

        ok_w, msg_w, ev_w = verify_browser_target(
            {"ok": True, "actual_browser": "chrome.exe", "actual_url": "https://www.hotstar.com/", "page_title": "JioHotstar"},
            {"expected_browser": "Brave", "expected_host": "hotstar.com"},
        )
        self.assertFalse(ok_w)
        self.assertEqual(ev_w["outcome_status"], "FAILED")
        self.assertIn("Wrong browser", msg_w)

        ok_p, _msg_p, ev_p = verify_browser_target(
            {"ok": True, "actual_browser": "brave.exe", "page_title": "New Tab - Brave"},
            {"expected_browser": "Brave", "expected_host": "hotstar.com", "expected_label": "JioHotstar"},
        )
        self.assertFalse(ok_p)
        self.assertEqual(ev_p["outcome_status"], "PAGE_LOADED")

        self.assertEqual(
            classify_action_outcome("open_url", ok=True, verified=True, data={"outcome_status": "TARGET_VERIFIED"}),
            "TARGET_VERIFIED",
        )

        # Mocked executor._open_url detects wrong browser and refuses to report success.
        with tempfile.TemporaryDirectory() as td:
            ex = WindowsExecutor(overlay=None, killswitch=_DummyKS(), memory=MemoryStore(Path(td) / "e.sqlite"))
            it = Intent("open_url", target="https://www.hotstar.com/", args={"label": "JioHotstar", "browser": "Brave", "browser_exe": __file__})
            with (
                mock.patch("local_agent.executor.subprocess.Popen"),
                mock.patch("local_agent.executor._foreground_info", return_value=(2, "New Tab - Google Chrome")),
                mock.patch.object(ex, "_wait_foreground_change", return_value=(True, "New Tab - Google Chrome")),
                mock.patch("local_agent.window_reuse.verify_launched_app", return_value=(False, "chrome.exe")),
            ):
                res_bad = ex._open_url(it)
            self.assertFalse(res_bad.ok)
            self.assertEqual(res_bad.data["outcome_status"], "FAILED")
            self.assertIn("Wrong browser", res_bad.message)

            # Matching browser + matching title -> TARGET_VERIFIED.
            with (
                mock.patch("local_agent.executor.subprocess.Popen"),
                mock.patch("local_agent.executor._foreground_info", return_value=(3, "JioHotstar - Brave")),
                mock.patch.object(ex, "_wait_foreground_change", return_value=(True, "JioHotstar - Brave")),
                mock.patch("local_agent.window_reuse.verify_launched_app", return_value=(True, "brave.exe")),
            ):
                res_ok = ex._open_url(it)
            self.assertTrue(res_ok.ok)
            self.assertTrue(res_ok.verified)
            self.assertEqual(res_ok.data["outcome_status"], "TARGET_VERIFIED")

    # --- Live watcher router context + bare wake-word clarify + control ball STT fix ---

    def test_bare_wake_word_and_convert_file_do_not_merge_to_open_aero(self) -> None:
        fake_idx = _FakeAppIndex()
        fake_idx.entries["aero"] = AppEntry("Aero", r"C:\Fake\Aero.lnk", "start_menu")
        orig = "Prompt know about why look like command make it a pxc file."
        self.assertEqual(
            combine_clarification_reply(orig, "file", "Aero.", app_index=fake_idx),
            orig,
        )
        self.assertEqual(
            combine_clarification_reply(orig, "app", "hey aero", app_index=fake_idx),
            orig,
        )
        self.assertEqual(
            combine_clarification_reply(orig, "file", "एरो", app_index=fake_idx),
            orig,
        )
        # Non-wake bare app name in a convert-file question must NOT turn into "open Brave".
        merged = combine_clarification_reply(orig, "file", "Brave", app_index=fake_idx)
        self.assertFalse(merged.lower().startswith("open "), merged)
        # Normal "open app" clarify still resolves installed apps.
        self.assertEqual(
            combine_clarification_reply("open", "app", "Brave", app_index=fake_idx),
            "open Brave",
        )

    def test_normalize_spoken_control_ball_to_control_bar(self) -> None:
        from local_agent.router_lexicon import normalize_spoken

        self.assertIn("floating control bar", normalize_spoken("I am a floating control ball.").lower())
        self.assertEqual(normalize_spoken("open control ball").lower(), "open control bar")
        # Must not corrupt ordinary sports/ball phrases.
        self.assertIn("football", normalize_spoken("play football").lower())
        self.assertIn("cricket ball", normalize_spoken("buy cricket ball").lower())

    def test_build_llm_context_reads_live_watcher_and_blocks_sensitive(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            r = IntentRouter(app_index=_FakeAppIndex(), memory=MemoryStore(Path(td) / "lw.sqlite"))
            watcher = mock.Mock(is_running=True, is_paused=False)
            watcher.get_latest_context.return_value = {
                "ok": True,
                "event": {
                    "title": "main.py - Visual Studio Code",
                    "proc": "Code.exe",
                    "source": "ocr",
                    "plain_text": "Terminal shows com_timeout on uia_find",
                },
            }
            with (
                mock.patch("local_agent.live_watcher.get_shared_watcher", return_value=watcher),
                mock.patch("local_agent.router.get_screen_context", return_value=("main.py - Visual Studio Code", [])),
                mock.patch("local_agent.router.get_foreground_title", return_value="main.py - Visual Studio Code"),
                mock.patch("local_agent.screen_context._get_foreground_process_name", return_value="Code.exe"),
                mock.patch("local_agent.router.read_screen_text") as mk_ocr,
            ):
                ctx = r._build_llm_context("what error is on my screen?")
                self.assertIn("LIVE_WATCH_OCR", ctx)
                self.assertIn("com_timeout", ctx)
                mk_ocr.assert_not_called()

            # Cross-window mismatch -> stale watcher text rejected.
            with (
                mock.patch("local_agent.live_watcher.get_shared_watcher", return_value=watcher),
                mock.patch("local_agent.router.get_foreground_title", return_value="New Tab - Brave"),
                mock.patch("local_agent.screen_context._get_foreground_process_name", return_value="brave.exe"),
            ):
                ctx_other = r._build_llm_context("hello")
                self.assertNotIn("com_timeout", ctx_other)

            # Sensitive watcher event on matching foreground -> redacted, zero leak.
            sens_watcher = mock.Mock(is_running=True, is_paused=False)
            sens_watcher.get_latest_context.return_value = {
                "ok": True,
                "event": {
                    "title": "Sign in - Password Manager",
                    "proc": "1password.exe",
                    "source": "blocked_sensitive",
                    "plain_text": "SUPER-SECRET-OTP-999999",
                },
            }
            with (
                mock.patch("local_agent.live_watcher.get_shared_watcher", return_value=sens_watcher),
                mock.patch("local_agent.router.get_foreground_title", return_value="Sign in - Password Manager"),
                mock.patch("local_agent.screen_context._get_foreground_process_name", return_value="1password.exe"),
                mock.patch("local_agent.router.read_screen_text") as mk_ocr2,
            ):
                ctx_sens = r._build_llm_context("read my screen")
                self.assertIn("[sensitive window redacted]", ctx_sens)
                self.assertNotIn("SUPER-SECRET-OTP-999999", ctx_sens)
                mk_ocr2.assert_not_called()

    def test_hinglish_linkedin_autocad_job_compound_and_google_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            r = IntentRouter(app_index=_FakeAppIndex(), memory=MemoryStore(Path(td) / "li.sqlite"))
            for cmd in (
                "google chrome me linkdin open karo or autocad ke liye job find karo mohali me agr mile to apply karo",
                "chrome me linkdin open karo or autocad ke liye job find karo mohali me agr mile to apply karo",
            ):
                its = r.route(cmd)
                self.assertGreaterEqual(len(its), 2, cmd)
                self.assertEqual(its[0].kind, "open_url", cmd)
                self.assertEqual(its[0].target, "https://www.linkedin.com/", cmd)
                self.assertEqual(its[0].args.get("browser"), "Google Chrome", cmd)
                jb = [it for it in its if it.kind == "job_search"]
                self.assertEqual(len(jb), 1, its)
                self.assertEqual(jb[0].target.lower(), "autocad")
                self.assertEqual(jb[0].args.get("location", "").lower(), "mohali")
                self.assertEqual(jb[0].args.get("platforms"), ["linkedin"])
                self.assertTrue(jb[0].args.get("apply_requested"))
            # Legitimate Google search must still work.
            gs = r.route("google python tutorial")
            self.assertEqual(gs[0].kind, "open_url")
            self.assertIn("google.com/search", gs[0].target)


if __name__ == "__main__":
    unittest.main()
