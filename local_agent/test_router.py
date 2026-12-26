"""Offline unit tests for AppIndex, IntentRouter, and voice runner guards."""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import math
import os
import struct
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from aero_core.safety.killswitch import KillSwitch

from local_agent import mcp_server as _mcp_server, memory as memory_mod
from local_agent.app_index import AppIndex, ContactStore
from local_agent.brain import AeroBrain, BrainReply, DEFAULT_HOME_DIR, load_dotenv, save_env_key, scrub_secrets
from local_agent.executor import WindowsExecutor
from local_agent.memory import MemoryStore
from local_agent.models import ExecutionResult, Intent
from local_agent.overlay import OverlayUI
from local_agent.router import (
    IntentRouter,
    detect_reply_language,
    is_noise_hallucination,
    is_sleep_phrase,
    is_unclear_transcript,
    match_send_confirmation,
    match_wake_phrase,
)
from local_agent.runner import (
    DEFAULT_UTTERANCE_LOG,
    _VAD_MAX_UTTERANCE_S,
    HybridSTT,
    _run_text,
    _run_voice,
    acquire_voice_mutex,
    install_startup_shortcut,
    log_utterance,
    make_voice_vad,
    release_voice_mutex,
    remove_startup_shortcut,
    vad_threshold_db,
)
from local_agent.screen_find import ScreenBox, _best_uia_candidate, match_ocr_words, score_label_match
from local_agent.speaker import Speaker, format_speech_text, pick_neural_voice


def _tone_pcm16(duration_s: float, dbfs: float, rate: int = 16000, freq_hz: float = 440.0) -> bytes:
    """Synthesize a mono PCM16 sine wave at an exact RMS dBFS level."""
    n = int(rate * duration_s)
    amp = min(32767.0, (10.0 ** (dbfs / 20.0)) * 32768.0 * math.sqrt(2.0))
    samples = [int(amp * math.sin(2.0 * math.pi * freq_hz * i / rate)) for i in range(n)]
    return struct.pack(f"<{n}h", *samples)


def _silence_pcm16(duration_s: float, rate: int = 16000) -> bytes:
    return b"\x00\x00" * int(rate * duration_s)


def _chunk_pcm(pcm: bytes, rate: int = 16000, chunk_ms: int = 30) -> list[bytes]:
    step = rate * chunk_ms // 1000 * 2
    return [pcm[i : i + step] for i in range(0, len(pcm), step) if pcm[i : i + step]]


class _FakeOverlay:
    def __init__(self) -> None:
        self.statuses: list[tuple[str, str]] = []
        self.pointers: list[tuple[int, int, bool, str]] = []

    def start(self):
        return self

    def stop(self) -> None:
        pass

    def show_status(self, text: str, color: str = "#38bdf8") -> None:
        self.statuses.append((text, color))

    def show_pointer(self, x: float, y: float, pulse: bool = False, label: str = "") -> None:
        self.pointers.append((int(x), int(y), bool(pulse), str(label)))


class _SequenceSTT:
    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.calls = 0

    async def transcribe(self, pcm: bytes, rate: int) -> str:
        idx = min(self.calls, len(self.responses) - 1)
        self.calls += 1
        return self.responses[idx]


class TestLocalAgentRouter(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp_dir = tempfile.TemporaryDirectory()
        tmp_root = Path(cls._tmp_dir.name)
        cls._real_memory_path = DEFAULT_HOME_DIR / "memory.sqlite"
        cls._real_utterance_log = DEFAULT_HOME_DIR / "utterances.jsonl"
        cls._mem_patcher = mock.patch("local_agent.memory.DEFAULT_MEMORY_PATH", tmp_root / "fallback_memory.sqlite")
        cls._contacts_patcher = mock.patch("local_agent.app_index._CONTACTS_PATH", tmp_root / "fallback_contacts.json")
        cls._utt_patcher = mock.patch("local_agent.runner.DEFAULT_UTTERANCE_LOG", tmp_root / "suite_utterances.jsonl")
        cls._mem_patcher.start()
        cls._contacts_patcher.start()
        cls._utt_patcher.start()
        _mcp_server._ROUTER = None
        _mcp_server._EXECUTOR = None
        cls._test_seq = 0
        cls.index = AppIndex()
        # Seed minimal synthetic entries only when absent so tests pass on clean CI runners.
        from local_agent.models import AppEntry

        _ci_seed_dir = tmp_root / "ci_fake_apps"
        _ci_seed_dir.mkdir(exist_ok=True)
        for _query, _key, _name, _exe, _must in (
            ("bravebrowser", "brave", "Brave", "brave.exe", "brave"),
            ("vlc", "vlc media player", "VLC media player", "vlc.exe", "vlc"),
            ("spotify", "spotify", "Spotify", "spotify.exe", "spotify"),
            ("antigravity", "antigravity", "Antigravity", "Antigravity.exe", "antigravity"),
        ):
            _hit = cls.index.resolve_app(_query)
            if _hit is None or _must not in _hit.name.lower():
                _fp = _ci_seed_dir / _exe
                _fp.write_bytes(b"")
                cls.index.entries[_key] = AppEntry(name=_name, launch_target=str(_fp), source="start_menu")
        cls.brain = AeroBrain(
            env_path=tmp_root / ".env",
            config_path=tmp_root / "brain.json",
            environ={},
            mode="ollama",
        )
        cls.memory = MemoryStore(path=tmp_root / "suite_memory.sqlite")
        cls._ctx_patcher = mock.patch("local_agent.router.get_screen_context", return_value=("", []))
        cls._ctx_patcher.start()
        cls.router = IntentRouter(cls.index, brain=cls.brain, memory=cls.memory)

    def setUp(self) -> None:
        TestLocalAgentRouter._test_seq += 1
        mem_path = Path(self._tmp_dir.name) / f"test_mem_{self._test_seq}.sqlite"
        self.memory = MemoryStore(path=mem_path)
        self.router.memory = self.memory
        self.router._history.clear()
        _mcp_server._stop_monitor()
        _mcp_server._ROUTER = None
        _mcp_server._EXECUTOR = None

    def tearDown(self) -> None:
        _mcp_server._stop_monitor()
        _mcp_server._ROUTER = None
        _mcp_server._EXECUTOR = None

    @classmethod
    def tearDownClass(cls) -> None:
        _mcp_server._stop_monitor()
        _mcp_server._ROUTER = None
        _mcp_server._EXECUTOR = None
        cls._ctx_patcher.stop()
        cls._utt_patcher.stop()
        cls._contacts_patcher.stop()
        cls._mem_patcher.stop()
        cls._tmp_dir.cleanup()

    def test_unsafe_shortcuts_excluded(self) -> None:
        for key in self.index.entries:
            self.assertNotIn("uninstall", key)
            self.assertNotIn("documentation", key)

    def test_whisper_notepad_and_chrome_typos(self) -> None:
        for phrase in (
            "Open Node Pad",
            "open nodepad",
            "Open Notepad",
            "open notebad",
            "open up windows notepad",
            "open text editor",
            "notepad",
        ):
            intents = self.router.route(phrase)
            self.assertEqual(len(intents), 1, phrase)
            self.assertEqual(intents[0].kind, "open_app", phrase)
            self.assertEqual(intents[0].target, "notepad", phrase)

        for phrase in ("Open Chrome Browser", "open crome", "open cro", "open krome", "open the chrome", "launch Google Chrome", "open chrome.exe"):
            intents = self.router.route(phrase)
            self.assertEqual(len(intents), 1, phrase)
            self.assertEqual(intents[0].kind, "open_app", phrase)
            self.assertIn("chrome", intents[0].target.lower(), phrase)

        blc = self.router.route("open blc")
        self.assertEqual(blc[0].kind, "open_app")
        self.assertIn("vlc", blc[0].target.lower())

        np_exe = self.router.route("open notepad.exe")
        self.assertEqual(np_exe[0].kind, "open_app")
        self.assertEqual(np_exe[0].target, "notepad")

    def test_close_app_and_key_edge_cases(self) -> None:
        cc = self.router.route("Close Chrome.")
        self.assertEqual(len(cc), 1)
        self.assertEqual(cc[0].kind, "close_app")
        self.assertEqual(cc[0].target, "Google Chrome")
        self.assertIn("chrome.exe", cc[0].args["process_names"])

        cn = self.router.route("notepad band karo")
        self.assertEqual(len(cn), 1)
        self.assertEqual(cn[0].kind, "close_app")
        self.assertEqual(cn[0].target, "notepad")

        # Never fall back to opening an unknown app when closing/deleting!
        for negative in ("close nonexistent app", "kill unknown", "stop foobar"):
            self.assertEqual(self.router.route(negative), [], negative)

        esc = self.router.route("press escape")
        self.assertEqual(esc[0].kind, "hotkey")
        self.assertEqual(esc[0].target, "escape")

        lc = self.router.route("left click here")
        self.assertEqual(lc[0].kind, "click")
        self.assertEqual(lc[0].args["button"], "left")
        self.assertEqual(lc[0].args["count"], 1)

        self.assertEqual(self.router.route("vision task:"), [])
        self.assertEqual(make_voice_vad().max_utterance_s, 12.0)
        self.assertEqual(make_voice_vad(max_utterance_s=25.0).max_utterance_s, 25.0)

    def test_folders_local_movies_media_messaging_and_llm_fallback(self) -> None:
        # 1) Folder resolution & movie playback
        dl = self.router.route("open downloads")
        self.assertEqual(dl[0].kind, "open_folder")
        self.assertTrue(dl[0].target.lower().endswith("downloads"))

        with tempfile.TemporaryDirectory() as vtmp:
            vdir = Path(vtmp) / "Video"
            vdir.mkdir(parents=True)
            sample_movie = vdir / "Sample.Movie.2026.1080p.mp4"
            sample_movie.write_bytes(b"fake-video")
            ucfg = Path(vtmp) / "user.json"
            ucfg.write_text(json.dumps({"extra_media_dirs": [str(vdir)]}), encoding="utf-8")
            with mock.patch.dict(os.environ, {"AERO_USER_CONFIG": str(ucfg)}):
                blc_movie = self.router.route("Open, BLC and play my movie")
                self.assertEqual(len(blc_movie), 1)
                self.assertEqual(blc_movie[0].kind, "play_media")
                self.assertTrue(os.path.isfile(blc_movie[0].target))

                folder_play = self.router.route(
                    rf"open this folder {vdir} and play this movie Sample.Movie.2026"
                )
                self.assertEqual([i.kind for i in folder_play], ["open_folder", "wait_ms", "play_media"])
                self.assertIn("Sample.Movie", folder_play[2].target)

        # 2) Messaging, contacts, media keys, focus, brightness, lock
        msg = self.router.route("message rahul I am coming in 10 minutes")
        self.assertEqual(msg[0].kind, "send_message")
        self.assertEqual(msg[0].target, "rahul")
        self.assertEqual(msg[0].args["channel"], "whatsapp")
        self.assertEqual(msg[0].args["text"], "I am coming in 10 minutes")

        msg2 = self.router.route("send message to mom that reached safely")
        self.assertEqual(msg2[0].kind, "send_message")
        self.assertEqual(msg2[0].target, "mom")

        mail = self.router.route("email john@example.com hello")
        self.assertEqual(mail[0].kind, "send_message")
        self.assertEqual(mail[0].args["channel"], "email")

        addc = self.router.route("add contact rahul 919876543210")
        self.assertEqual(addc[0].kind, "add_contact")
        self.assertEqual(addc[0].args["value"], "919876543210")

        with tempfile.TemporaryDirectory() as tmp:
            store = ContactStore(Path(tmp) / "contacts.json")
            store.save_contact("Rahul Sharma", "9876543210")
            self.assertEqual(store.resolve("rahul sharma"), ("rahul sharma", "9876543210"))
            self.assertEqual(store.resolve("rahul shrma"), ("rahul sharma", "9876543210"))

        with mock.patch("local_agent.media_agent.detect_active_media_player", return_value={"found": False, "ambiguous": False, "player": "", "candidates": []}):
            self.assertEqual(self.router.route("pause video")[0].kind, "media_key")
        with mock.patch("local_agent.media_agent.detect_active_media_player", return_value={"found": True, "ambiguous": False, "player": "vlc", "candidates": []}):
            pv = self.router.route("pause video")[0]
            self.assertEqual((pv.kind, pv.target, pv.args.get("player")), ("local_media_control", "pause", "vlc"))
        self.assertEqual(self.router.route("next song")[0].target, "next")
        self.assertEqual(self.router.route("brightness up")[0].kind, "brightness")
        self.assertEqual(self.router.route("switch to chrome")[0].kind, "focus_app")
        self.assertEqual(self.router.route("lock screen")[0].target, "lock")

        # 3) Fast text-only LLM fallback accepts safe tool picks and rejects unapproved ones
        with mock.patch.object(
            self.router,
            "_ollama_classify",
            return_value={"tool": "brightness", "arg": "up", "extra": ""},
        ):
            picked = self.router.route_with_llm("please make my screen a bit brighter")
            self.assertEqual(picked[0].kind, "brightness")
            self.assertEqual(picked[0].target, "up")

        with mock.patch.object(
            self.router,
            "_ollama_classify",
            return_value={"tool": "run_shell", "arg": "del /f *", "extra": ""},
        ):
            self.assertEqual(self.router.route_with_llm("do something weird"), [])

    def test_natural_explorer_calculator_settings_variations(self) -> None:
        for phrase in ("open file manager", "open my files", "open windows explorer"):
            intents = self.router.route(phrase)
            self.assertEqual(intents[0].kind, "open_app", phrase)
            self.assertEqual(intents[0].target, "file explorer", phrase)

        for phrase in ("open calci", "open calculater", "open windows calculator"):
            intents = self.router.route(phrase)
            self.assertEqual(intents[0].kind, "open_app", phrase)
            self.assertEqual(intents[0].target, "calculator", phrase)

        for phrase in ("open setting", "open system settings", "open pc settings"):
            intents = self.router.route(phrase)
            self.assertEqual(intents[0].kind, "open_app", phrase)
            self.assertEqual(intents[0].target, "ms-settings:", phrase)

    def test_hinglish_commands(self) -> None:
        np = self.router.route("notepad kholo")
        self.assertEqual(len(np), 1)
        self.assertEqual(np[0].kind, "open_app")
        self.assertEqual(np[0].target, "notepad")

        ch = self.router.route("chrome chalao")
        self.assertEqual(len(ch), 1)
        self.assertEqual(ch[0].kind, "open_app")
        self.assertIn("chrome", ch[0].target.lower())

        yt = self.router.route("youtube chala do")
        self.assertEqual(yt[0].kind, "open_url")
        self.assertEqual(yt[0].target, "https://www.youtube.com")

        tp = self.router.route("likho namaste duniya")
        self.assertEqual(tp[0].kind, "type_text")
        self.assertEqual(tp[0].target, "namaste duniya")

    def test_compound_open_and_type(self) -> None:
        intents = self.router.route("Open Notepad and type hello world")
        self.assertEqual([i.kind for i in intents], ["open_app", "wait_ms", "type_text"])
        self.assertEqual(intents[0].target, "notepad")
        self.assertEqual(intents[2].target, "hello world")

        hi = self.router.route("notepad kholo aur likho namaste")
        self.assertEqual([i.kind for i in hi], ["open_app", "wait_ms", "type_text"])
        self.assertEqual(hi[0].target, "notepad")
        self.assertEqual(hi[2].target, "namaste")

        comma = self.router.route("open notepad, then type hello")
        self.assertEqual([i.kind for i in comma], ["open_app", "wait_ms", "type_text"])
        self.assertEqual(comma[2].target, "hello")

        web = self.router.route("open chrome and search python tutorials")
        self.assertEqual([i.kind for i in web], ["open_url"])
        self.assertIn("google.com/search?q=python+tutorials", web[0].target)
        self.assertIn("chrome", web[0].args["browser"].lower())
        if web[0].args["browser_exe"] is not None:
            self.assertTrue(os.path.isfile(web[0].args["browser_exe"]))

        non_url_step2 = self.router.route("open bravebrowser and press ctrl+t")
        self.assertEqual([i.kind for i in non_url_step2], ["open_app", "wait_ms", "hotkey"])
        self.assertEqual(non_url_step2[0].target, "Brave")

        non_browser_step1 = self.router.route("open notepad and open youtube")
        self.assertEqual([i.kind for i in non_browser_step1], ["open_app", "wait_ms", "open_url"])
        self.assertEqual(non_browser_step1[0].target, "notepad")
        self.assertEqual(non_browser_step1[2].target, "https://www.youtube.com")

    def test_chrome_search_typos_and_compound_fallback(self) -> None:
        from local_agent.router_clarify import combine_clarification_reply

        for typo in ("serch", "sarch", "serach", "seach", "srch", "sreach"):
            with self.subTest(typo=typo):
                intents = self.router.route(f"open chrome and {typo} youtube")
                self.assertEqual([i.kind for i in intents], ["open_url"])
                self.assertIn("google.com/search?q=youtube", intents[0].target)
                self.assertIn("chrome", intents[0].args["browser"].lower())

        yt = self.router.route("serch python on youtube")
        self.assertEqual([i.kind for i in yt], ["site_search"])
        self.assertEqual(yt[0].target, "youtube")
        self.assertEqual(yt[0].args.get("site"), "youtube")
        self.assertEqual(yt[0].args.get("query"), "python")

        comp = self.router.route("open chrome and research papers")
        self.assertEqual([i.kind for i in comp], ["ask_user"])
        self.assertEqual(comp[0].target, "I heard Google Chrome, but didn't understand 'research papers' — which site or search term should I open?")
        self.assertEqual(comp[0].args["slot"], "website")
        self.assertEqual(comp[0].args["resolved_application"], "Google Chrome")

        merged = combine_clarification_reply(
            comp[0].args["original_text"],
            comp[0].args["slot"],
            "youtube",
            resolved_application=comp[0].args["resolved_application"],
            app_index=self.index,
        )
        self.assertEqual(merged, "open youtube in Google Chrome")
        follow = self.router.route(merged)
        self.assertEqual([i.kind for i in follow], ["open_url"])
        self.assertEqual(follow[0].target, "https://www.youtube.com/")
        self.assertIn("chrome", follow[0].args["browser"].lower())

    def test_browser_aliases_and_resolve_browser_exe(self) -> None:
        self.assertEqual(self.index.resolve_app("bravebrowser").name, "Brave")
        self.assertEqual(self.index.resolve_app("brave-browser").name, "Brave")
        self.assertEqual(self.index.resolve_app("edgebrowser").name, "Microsoft Edge")
        self.assertEqual(self.index.resolve_url("youtube music"), "https://music.youtube.com")
        self.assertEqual(self.index.resolve_url("yt music"), "https://music.youtube.com")
        self.assertEqual(self.index.resolve_url("youtubemusic"), "https://music.youtube.com")

        self.assertIsNone(self.index.resolve_browser_exe("notepad"))
        self.assertIsNone(self.index.resolve_browser_exe(r"C:\Windows\System32\notepad.exe"))

        for browser_query, expected_exe in (
            ("chrome", "chrome.exe"),
            ("bravebrowser", "brave.exe"),
            ("edgebrowser", "msedge.exe"),
            ("firefox", "firefox.exe"),
        ):
            resolved = self.index.resolve_browser_exe(browser_query)
            if resolved is not None:
                self.assertTrue(os.path.isfile(resolved), browser_query)
                self.assertTrue(resolved.lower().endswith(expected_exe), resolved)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_local = root / "LocalAppData"
            fake_brave = fake_local / "BraveSoftware" / "Brave-Browser" / "Application" / "brave.exe"
            fake_brave.parent.mkdir(parents=True, exist_ok=True)
            fake_brave.write_bytes(b"")
            with mock.patch.dict(
                os.environ,
                {
                    "ProgramData": str(root / "EmptyProgramData"),
                    "APPDATA": str(root / "EmptyAppData"),
                    "ProgramFiles": str(root / "EmptyPF"),
                    "ProgramFiles(x86)": str(root / "EmptyPF86"),
                    "LOCALAPPDATA": str(fake_local),
                },
                clear=False,
            ), mock.patch("local_agent.app_index.shutil.which", return_value=None):
                fallback_index = AppIndex()
                brave_entry = fallback_index.resolve_app("bravebrowser")
                self.assertIsNotNone(brave_entry)
                self.assertEqual(brave_entry.launch_target, str(fake_brave))
                self.assertEqual(fallback_index.resolve_browser_exe("brave"), str(fake_brave))

    def test_play_youtube_music_and_browser_compound(self) -> None:
        brave_ytm = self.router.route("open bravebrowser and play youtube music")
        self.assertEqual(len(brave_ytm), 1)
        self.assertEqual(brave_ytm[0].kind, "open_url")
        self.assertEqual(brave_ytm[0].target, "https://music.youtube.com")
        self.assertEqual(brave_ytm[0].args["browser"], "Brave")
        expected_brave_exe = self.index.resolve_browser_exe("brave")
        self.assertEqual(brave_ytm[0].args["browser_exe"], expected_brave_exe)
        if expected_brave_exe is not None:
            self.assertTrue(os.path.isfile(expected_brave_exe))
            self.assertTrue(expected_brave_exe.lower().endswith("brave.exe"))

        for phrase in ("play youtube music", "open youtube music", "youtube music", "play yt music"):
            intents = self.router.route(phrase)
            self.assertEqual(len(intents), 1, phrase)
            self.assertEqual(intents[0].kind, "open_url", phrase)
            self.assertEqual(intents[0].target, "https://music.youtube.com", phrase)

        lofi = self.router.route("play lofi beats")
        self.assertEqual(len(lofi), 1)
        self.assertEqual(lofi[0].kind, "open_url")
        self.assertEqual(lofi[0].target, "https://www.youtube.com/results?search_query=lofi+beats")

        chrome_lofi = self.router.route("open chrome and play lofi beats")
        self.assertEqual(len(chrome_lofi), 1)
        self.assertEqual(chrome_lofi[0].kind, "open_url")
        self.assertEqual(chrome_lofi[0].target, "https://www.youtube.com/results?search_query=lofi+beats")
        self.assertIn("chrome", chrome_lofi[0].args["browser"].lower())

    def test_vision_safety_gate(self) -> None:
        # Greetings route conversationally as 'answer', never as vision_task.
        hi_res = self.router.route("hi")
        self.assertEqual([i.kind for i in hi_res], ["answer"])
        for non_visual in (
            "how are you",
            "open unknown xyz",
            "random unknown phrase",
            "open unknownxyz and play youtube music",
            "vision",
        ):
            self.assertEqual(self.router.route(non_visual), [], non_visual)

        vis_prefix = self.router.route("vision click login button")
        self.assertEqual(len(vis_prefix), 1)
        self.assertEqual(vis_prefix[0].kind, "vision_task")
        self.assertEqual(vis_prefix[0].target, "click login button")

        for click_cmd, exp_target, exp_btn, exp_cnt in (
            ("click on submit button", "submit button", "left", 1),
            ("double click the folder icon", "the folder icon", "left", 2),
            ("right click on desktop", "desktop", "right", 1),
        ):
            c_intents = self.router.route(click_cmd)
            self.assertEqual(len(c_intents), 1, click_cmd)
            self.assertEqual(c_intents[0].kind, "click_target", click_cmd)
            self.assertEqual(c_intents[0].target, exp_target, click_cmd)
            self.assertEqual(c_intents[0].args["button"], exp_btn, click_cmd)
            self.assertEqual(c_intents[0].args["count"], exp_cnt, click_cmd)

        for qa_cmd, exp_target in (
            ("read screen", "read"),
            ("what is on screen", "read"),
            ("explain this error", "explain"),
            ("summarize page", "summarize"),
            ("ask screen how to fix npm error", "question"),
        ):
            qa_i = self.router.route(qa_cmd)
            self.assertEqual(len(qa_i), 1, qa_cmd)
            self.assertEqual((qa_i[0].kind, qa_i[0].target), ("screen_qa", exp_target), qa_cmd)

        for visual_cmd in (
            "drag file to folder",
            "hover over profile icon",
            "look at error popup",
            "find submit button on screen",
            "screen check dialog",
        ):
            intents = self.router.route(visual_cmd)
            self.assertEqual(len(intents), 1, visual_cmd)
            self.assertEqual(intents[0].kind, "vision_task", visual_cmd)

    def test_web_search_and_urls(self) -> None:
        yt = self.router.route("youtube lo-fi beats")
        self.assertEqual(yt[0].kind, "open_url")
        self.assertIn("youtube.com/results?search_query=lo-fi+beats", yt[0].target)

        yt2 = self.router.route("play lo-fi beats on youtube")
        self.assertEqual(yt2[0].kind, "open_url")
        self.assertIn("youtube.com/results?search_query=lo-fi+beats", yt2[0].target)

        web = self.router.route("open youtube please")
        self.assertEqual(web[0].kind, "open_url")
        self.assertEqual(web[0].target, "https://www.youtube.com")

    def test_controls_and_safety_confirm(self) -> None:
        shut = self.router.route("shutdown pc")
        self.assertEqual(shut[0].kind, "control")
        self.assertTrue(shut[0].confirm)

        close_win = self.router.route("close window")
        self.assertEqual(close_win[0].kind, "hotkey")
        self.assertTrue(close_win[0].confirm)

        vol = self.router.route("volume up")
        self.assertEqual(vol[0].kind, "volume")
        self.assertEqual(vol[0].target, "up")

        vol2 = self.router.route("turn up the volume")
        self.assertEqual(vol2[0].kind, "volume")
        self.assertEqual(vol2[0].target, "up")

        reopen = self.router.route("reopen closed tab")
        self.assertEqual(reopen[0].kind, "hotkey")
        self.assertEqual(reopen[0].target, "control+shift+t")

    def test_move_scroll_and_vision_fallback(self) -> None:
        mv = self.router.route("move mouse to center")
        self.assertEqual(mv[0].kind, "move")
        self.assertEqual(mv[0].target, "center")

        sc = self.router.route("scroll down 5")
        self.assertEqual(sc[0].kind, "scroll")
        self.assertEqual(sc[0].args["dy"], -5)

        sc_word = self.router.route("scroll down five")
        self.assertEqual(sc_word[0].kind, "scroll")
        self.assertEqual(sc_word[0].args["dy"], -5)

        ct = self.router.route("click on the sign in button in the top right")
        self.assertEqual(ct[0].kind, "click_target")
        self.assertEqual(ct[0].target, "the sign in button in the top right")

    def test_hallucination_and_non_latin_unclear_guard(self) -> None:
        self.assertTrue(is_noise_hallucination("Thank you."))
        self.assertTrue(is_noise_hallucination("Thank you very much."))
        self.assertTrue(is_noise_hallucination("Thank you so much."))
        self.assertTrue(is_noise_hallucination("[BLANK_AUDIO]"))
        self.assertTrue(is_noise_hallucination(""))
        self.assertFalse(is_noise_hallucination("open notepad"))

        for bad in (
            "오픈 크로.",
            "打开浏览器",
            "오픈 크로 1a",
            "...",
            "1234",
            "krrr",
            "zzzz",
            "uh huh",
            "जबूत्तिनाउंखर Vijayan Pala तबसबगषquir Kal болद़े बाजմदूछη",
        ):
            self.assertTrue(is_unclear_transcript(bad), bad)
            self.assertEqual(self.router.route(bad), [], bad)

        # Stray single unrecognized fragments should not trigger vision_task either.
        for fragment in ("Buh.", "Yeah.", "Actually."):
            self.assertEqual(self.router.route(fragment), [], fragment)

        # English, Hinglish & Hindi (Devanagari) commands must never be rejected by unclear guard.
        for good in ("open notepad", "notepad kholo", "chrome chalao", "likho hello", "open wt", "नोटपैड खोलो", "आवाज़ 60 कर दो"):
            self.assertFalse(is_unclear_transcript(good), good)

    def test_voice_vad_sensitivity_unclear_guard_and_queue_drain(self) -> None:
        vad = make_voice_vad()
        self.assertLess(vad.min_db, -45.0)
        self.assertLess(vad_threshold_db(vad), -45.0)

        # Quiet speech at -50 dBFS (which previously failed min_db=-45.0) triggers VAD cleanly.
        quiet_utterance = _silence_pcm16(0.15) + _tone_pcm16(0.55, dbfs=-50.0) + _silence_pcm16(0.60)
        seen_events: list[str] = []
        for chunk in _chunk_pcm(quiet_utterance):
            for ev in vad.feed(chunk, emit_speech=False):
                seen_events.append(ev.kind)
        self.assertEqual(seen_events, ["start", "end"])

        async def _scenario() -> tuple[str, list[list[str]], list[tuple[str, str]]]:
            loop = asyncio.get_running_loop()
            overlay = _FakeOverlay()
            ks = KillSwitch()
            executed: list[list[str]] = []
            q: asyncio.Queue[tuple[bytes, int] | None] = asyncio.Queue()

            class _FakeExecutor:
                def __init__(self) -> None:
                    self.overlay = overlay
                    self.killswitch = ks

                def run_all(self, intents):
                    executed.append([i.kind for i in intents])
                    if intents[0].kind == "open_app":
                        # Simulate loud room/click noise queued from mic callback WHILE command runs.
                        noisy_pcm = _tone_pcm16(0.45, dbfs=-32.0) + _silence_pcm16(0.55)
                        for c in _chunk_pcm(noisy_pcm):
                            loop.call_soon_threadsafe(q.put_nowait, (c, 16000))
                        time.sleep(0.06)
                    return [
                        ExecutionResult(
                            True,
                            "ok",
                            action_taken="exit_voice" if intents[0].target == "exit_voice" else "open_app",
                        )
                    ]

            async def _mock_stream():
                while True:
                    item = await q.get()
                    if item is None:
                        break
                    yield item

            stt = _SequenceSTT(["오픈 크로.", "open notepad", "exit voice"])

            async def _feed_utterances() -> None:
                # 1) Unclear Korean transcript -> must NOT call executor / vision_task
                for c in _chunk_pcm(_silence_pcm16(0.1) + _tone_pcm16(0.45, dbfs=-49.0) + _silence_pcm16(0.55)):
                    await q.put((c, 16000))
                while not any("Unclear" in s[0] for s in overlay.statuses):
                    await asyncio.sleep(0.01)

                # 2) Valid quiet English command -> executor injects stale audio during execution
                for c in _chunk_pcm(_tone_pcm16(0.45, dbfs=-49.0) + _silence_pcm16(0.55)):
                    await q.put((c, 16000))
                while len(executed) < 1:
                    await asyncio.sleep(0.01)
                # Wait until _handle_utterance completes execution, drains stale queue, and re-arms Listening...
                while overlay.statuses[-1][0] != "Listening...":
                    await asyncio.sleep(0.01)
                await asyncio.sleep(0.02)

                # 3) Clean exit after VAD reset + stale queue drain
                for c in _chunk_pcm(_tone_pcm16(0.45, dbfs=-48.0) + _silence_pcm16(0.55)):
                    await q.put((c, 16000))
                await q.put(None)

            feeder = asyncio.create_task(_feed_utterances())
            buf = io.StringIO()
            with (
                mock.patch("local_agent.runner._active_input_device_label", return_value="IN[1] Microphone Array (Intel Smart Sound)"),
                mock.patch("local_agent.runner.load_voice_settings", return_value={"ptt_enabled": False, "double_space": False, "barge_in_during_tts": "auto", "show_latency": False}),
                contextlib.redirect_stdout(buf),
            ):
                rc = await _run_voice(
                    use_overlay=False,
                    audio_source=_mock_stream(),
                    stt=stt,
                    router=self.router,
                    executor=_FakeExecutor(),
                    use_llm=False,
                )
            await feeder
            self.assertEqual(rc, 0)
            self.assertEqual(stt.calls, 3)
            return buf.getvalue(), executed, overlay.statuses

        out, executed, statuses = asyncio.run(_scenario())
        self.assertIn("VAD threshold:", out)
        self.assertIn("STT lang:", out)
        self.assertIn("[Mic] Hearing...", out)
        self.assertIn("[Unclear] Heard '오픈 크로.' — please repeat in English/Hinglish", out)
        # Only "open notepad" and "exit voice" executed; stale noise during execution never triggered a 3rd STT call!
        self.assertEqual(executed, [["open_app"], ["control"]])
        self.assertTrue(any("Unclear" in s[0] for s in statuses))

    def test_exact_brightness_volume_and_llm_numeric_args(self) -> None:
        for cmd, lvl in (
            ("Set brightness level at 50%.", 50),
            ("Adjust the brightness at 40%.", 40),
            ("brightness 85", 85),
            ("full brightness", 100),
            ("min brightness", 10),
            ("half brightness", 50),
        ):
            intents = self.router.route(cmd)
            self.assertEqual(len(intents), 1, cmd)
            self.assertEqual(intents[0].kind, "brightness", cmd)
            self.assertEqual(intents[0].target, "set", cmd)
            self.assertEqual(intents[0].args["level"], lvl, cmd)

        for cmd, lvl in (("set volume to 60%", 60), ("adjust sound at 25 percent", 25), ("volume 0", 0)):
            intents = self.router.route(cmd)
            self.assertEqual(len(intents), 1, cmd)
            self.assertEqual(intents[0].kind, "volume", cmd)
            self.assertEqual(intents[0].target, "set", cmd)
            self.assertEqual(intents[0].args["level"], lvl, cmd)

        self.assertEqual(self.router.route("mute voice")[0].target, "tts_off")
        self.assertEqual(self.router.route("speak replies")[0].target, "tts_on")

        with mock.patch.object(
            self.router,
            "_ollama_classify",
            return_value={"tool": "brightness", "arg": "45%", "extra": ""},
        ):
            res = self.router.route_with_llm("make display forty five percent please")
            self.assertEqual(res[0].kind, "brightness")
            self.assertEqual(res[0].args["level"], 45)

        with mock.patch.object(
            self.router,
            "_ollama_classify",
            return_value={"tool": "click_target", "arg": "Save", "extra": ""},
        ):
            res2 = self.router.route_with_llm("please hit the save option")
            self.assertEqual(res2[0].kind, "click_target")
            self.assertEqual(res2[0].target, "Save")

    def test_screen_find_matching_and_ocr_spans(self) -> None:
        self.assertGreater(score_label_match("submit button", "Submit"), score_label_match("submit button", "Submit your application now"))
        self.assertEqual(score_label_match("ok button", "Bookstore"), 0.0)
        long_log = "Run full compile and execute automated test suite with Apply Probe verification output details across workers"
        self.assertEqual(score_label_match("Apply Probe", long_log), 0.0)
        cand = _best_uia_candidate(
            "Apply",
            [
                "0|1|100|100|40|20|Text|Apply",
                "0|2|200|200|40|20|Button|Apply",
            ],
        )
        self.assertIsNotNone(cand)
        self.assertEqual((cand[2], cand[3]), (200, 200))

        boxes = [
            ScreenBox("Welcome", 10, 10, 80, 20, line_id=0),
            ScreenBox("Sign", 100, 50, 40, 20, line_id=1),
            ScreenBox("in", 145, 50, 25, 20, line_id=1),
            ScreenBox("Cancel", 200, 50, 60, 20, line_id=1),
        ]
        hit = match_ocr_words("the sign in button", boxes)
        self.assertIsNotNone(hit)
        self.assertEqual((hit[0], hit[1]), (135, 60))
        self.assertEqual(hit[2], "Sign in")

    def test_speaker_formatting_and_tts_echo_suppression(self) -> None:
        self.assertEqual(format_speech_text("-> Opened Google Chrome (Google Chrome)"), "Opened Google Chrome")
        self.assertEqual(format_speech_text("-> Brightness set to 50%"), "Brightness set to 50 percent")
        self.assertEqual(
            format_speech_text("[Not understood] 'foo bar' — try 'open <app>'"),
            "Didn't understand foo bar",
        )
        self.assertEqual(format_speech_text("[Unclear] Heard 'x'"), "Didn't catch that. Please repeat.")

        async def _tts_scenario() -> tuple[list[str], int]:
            loop = asyncio.get_running_loop()
            overlay = _FakeOverlay()
            ks = KillSwitch()
            q: asyncio.Queue[tuple[bytes, int] | None] = asyncio.Queue()
            spoken_lines: list[str] = []

            class _FakeVoice:
                def Speak(self, text: str, _flags: int = 0) -> None:
                    pass

                def WaitUntilDone(self, _ms: int = 40) -> bool:
                    return True

            class _SpySpeaker(Speaker):
                def say_sync(self, text: str, *, timeout_s: float = 8.0, clean: bool = True) -> bool:
                    spoken_lines.append(text)
                    # Simulate microphone picking up speaker audio while agent talks!
                    echo_pcm = _tone_pcm16(0.45, dbfs=-32.0) + _silence_pcm16(0.55)
                    for c in _chunk_pcm(echo_pcm):
                        loop.call_soon_threadsafe(q.put_nowait, (c, 16000))
                    return True

            class _SimpleExec:
                def __init__(self) -> None:
                    self.overlay = overlay
                    self.killswitch = ks

                def run_all(self, intents):
                    if intents[0].target == "tts_off":
                        return [ExecutionResult(True, "Voice replies muted", action_taken="tts_off")]
                    if intents[0].target == "exit_voice":
                        return [ExecutionResult(True, "Exiting voice loop", action_taken="exit_voice")]
                    return [ExecutionResult(True, "Brightness set to 50%", action_taken="brightness")]

            async def _mock_stream():
                while True:
                    item = await q.get()
                    if item is None:
                        break
                    yield item

            stt = _SequenceSTT(["set brightness 50%", "mute voice", "exit voice"])
            spy_speaker = _SpySpeaker(enabled=True, voice_factory=_FakeVoice)

            async def _feeder() -> None:
                for _turn in range(3):
                    for c in _chunk_pcm(_tone_pcm16(0.45, dbfs=-48.0) + _silence_pcm16(0.55)):
                        await q.put((c, 16000))
                    if _turn < 2:
                        target_calls = _turn + 1
                        while stt.calls < target_calls or overlay.statuses[-1][0] != "Listening...":
                            await asyncio.sleep(0.01)
                await q.put(None)

            feeder = asyncio.create_task(_feeder())
            buf = io.StringIO()
            with (
                mock.patch("local_agent.runner._active_input_device_label", return_value="IN[1] Microphone Array (Intel Smart Sound)"),
                mock.patch("local_agent.runner.load_voice_settings", return_value={"ptt_enabled": False, "double_space": False, "barge_in_during_tts": "auto", "show_latency": False}),
                contextlib.redirect_stdout(buf),
            ):
                rc = await _run_voice(
                    use_overlay=False,
                    audio_source=_mock_stream(),
                    stt=stt,
                    router=self.router,
                    executor=_SimpleExec(),
                    use_llm=False,
                    use_tts=True,
                    speaker=spy_speaker,
                )
            await feeder
            self.assertEqual(rc, 0)
            return spoken_lines, stt.calls

        lines, calls = asyncio.run(_tts_scenario())
        self.assertEqual(calls, 3)
        self.assertEqual(lines, ["Brightness set to 50 percent"])

    def test_skydive_pointer_feedback_and_live_overlay_visibility(self) -> None:
        import ctypes

        fake = _FakeOverlay()
        ex = WindowsExecutor(overlay=fake, killswitch=KillSwitch(), memory=self.memory)
        with (
            mock.patch.object(ex, "_post_safe", return_value=None),
            mock.patch.object(ex, "_tap_vk", return_value=None),
            mock.patch.object(ex, "_wait_foreground_change", return_value=(False, "")),
            mock.patch("webbrowser.open_new_tab", return_value=True),
        ):
            ex.run_one(Intent("open_url", target="https://example.com", args={"label": "Example"}))
            ex.run_one(Intent("volume", target="set", args={"level": 50}))
            ex.run_one(Intent("type_text", target="hello"))
            ex.run_one(Intent("hotkey", target="control+t"))

        labels = [p[3] for p in fake.pointers]
        self.assertTrue(any("Example" in lb for lb in labels), labels)
        self.assertTrue(any("Volume 50%" in lb for lb in labels), labels)
        self.assertTrue(any("Typed 5 chars" in lb for lb in labels), labels)
        self.assertTrue(any("Key control+t" in lb for lb in labels), labels)

        # Live overlay subprocess must map both windows visibly without stealing focus.
        u32 = ctypes.windll.user32
        fg_before = int(u32.GetForegroundWindow())
        ov = OverlayUI(enabled=True).start()
        try:
            ov.show_status("Testing Aero Pointer", "#38bdf8")
            ov.show_pointer(500, 400, pulse=True, label="Aero Test")
            deadline = time.monotonic() + 2.5
            h_pill = 0
            h_ptr = 0
            while time.monotonic() < deadline:
                h_pill = int(u32.FindWindowW(None, "AeroOverlay"))
                h_ptr = int(u32.FindWindowW(None, "AeroPointer"))
                if h_pill and h_ptr and u32.IsWindowVisible(h_pill) and u32.IsWindowVisible(h_ptr):
                    break
                time.sleep(0.05)
            self.assertNotEqual(h_pill, 0)
            self.assertNotEqual(h_ptr, 0)
            self.assertEqual(u32.IsWindowVisible(h_pill), 1)
            self.assertEqual(u32.IsWindowVisible(h_ptr), 1)
            self.assertNotIn(int(u32.GetForegroundWindow()), (h_pill, h_ptr))
        finally:
            ov.stop()

    def test_hindi_hinglish_and_whatsapp_fallback(self) -> None:
        # Hindi Devanagari + digits normalization -> deterministic routes
        self.assertEqual(self.router.route("नोटपैड खोलो")[0].kind, "open_app")
        self.assertEqual(self.router.route("नोटपैड खोलो")[0].target, "notepad")
        b_hi = self.router.route("ब्राइटनेस 50 कर दो")[0]
        self.assertEqual((b_hi.kind, b_hi.target, b_hi.args["level"]), ("brightness", "set", 50))
        v_hi = self.router.route("आवाज़ 60 कर दो")[0]
        self.assertEqual((v_hi.kind, v_hi.target, v_hi.args["level"]), ("volume", "set", 60))
        self.assertEqual(self.router.route("आवाज़ कम करो")[0].target, "down")
        self.assertEqual(self.router.route("नीचे स्क्रॉल करो")[0].args["dy"], -4)
        self.assertEqual(self.router.route("सबमिट पर क्लिक करो")[0].kind, "click_target")
        self.assertEqual(self.router.route("राहुल को हेलो भेजो")[0].kind, "send_message")

        # Hinglish daily phrases & Whisper "across" quirk on messaging
        self.assertEqual(self.router.route("brightness 40 kar do")[0].args["level"], 40)
        self.assertEqual(self.router.route("brightness badhao")[0].target, "up")
        self.assertEqual(self.router.route("awaz kam karo")[0].target, "down")
        self.assertEqual(self.router.route("awaz mute karo")[0].target, "mute")
        self.assertEqual(self.router.route("niche scroll karo")[0].args["dy"], -4)
        self.assertEqual(self.router.route("submit par click karo")[0].target, "submit")
        self.assertEqual(self.router.route("naya tab kholo")[0].target, "control+t")
        self.assertEqual(self.router.route("tab band karo")[0].target, "control+w")
        self.assertEqual(self.router.route("piche jao")[0].target, "option+left")
        self.assertEqual(self.router.route("youtube par lofi songs chalao")[0].kind, "open_url")
        self.assertEqual(self.router.route("bolna band karo")[0].target, "tts_off")

        m1 = self.router.route("Send message across EC2 Hello.")[0]
        self.assertEqual((m1.kind, m1.target, m1.args["text"]), ("send_message", "EC2", "Hello"))
        m2 = self.router.route("rahul ko message bhejo I am coming")[0]
        self.assertEqual((m2.kind, m2.target, m2.args["text"]), ("send_message", "rahul", "I am coming"))

        # Unsaved WhatsApp contact triggers in-app UIA search first, falling back cleanly to Ctrl+F + draft typing.
        fake = _FakeOverlay()
        ex = WindowsExecutor(overlay=fake, killswitch=KillSwitch(), memory=self.memory)
        posted_events: list[tuple[str, str]] = []
        combos: list[str] = []
        with tempfile.TemporaryDirectory() as tmp:
            empty_contacts = Path(tmp) / "contacts.json"
            empty_contacts.write_text("{}", encoding="utf-8")
            with (
                mock.patch("local_agent.app_index._CONTACTS_PATH", empty_contacts),
                mock.patch("os.startfile"),
                mock.patch("local_agent.executor.uia_act", return_value=None),
                mock.patch("local_agent.executor.get_screen_context", return_value=("WhatsApp", ["Rahul (Text)", "Type a message (Edit)"])),
                mock.patch("local_agent.executor._foreground_info", return_value=(1001, "WhatsApp")),
                mock.patch("local_agent.executor._foreground_anchor", return_value=(500, 300)),
                mock.patch("time.sleep"),
                mock.patch.object(ex, "_press_combo", side_effect=lambda c: combos.append(c) or ExecutionResult(True, c)),
                mock.patch.object(ex, "_post_safe", side_effect=lambda ev: posted_events.append((ev.kind, str(ev.text or ""))) or None),
            ):
                res = ex.run_one(Intent("send_message", target="Rahul", args={"text": "Hello", "channel": "whatsapp"}))
        self.assertTrue(res.ok)
        self.assertTrue(res.verified)
        self.assertEqual(combos, ["control+f", "control+a", "return"])
        self.assertEqual(posted_events, [("unicode", "Rahul"), ("unicode", "Hello")])

        # UIA ValuePattern hit avoids blind Ctrl+F
        posted_uia: list[tuple[str, str]] = []
        combos_uia: list[str] = []
        with tempfile.TemporaryDirectory() as tmp:
            empty_contacts = Path(tmp) / "contacts.json"
            empty_contacts.write_text("{}", encoding="utf-8")
            with (
                mock.patch("local_agent.app_index._CONTACTS_PATH", empty_contacts),
                mock.patch("os.startfile"),
                mock.patch("local_agent.executor.uia_act", return_value=(True, 220, 110, "Search or start a new chat (ValuePattern)")) as uia_m,
                mock.patch("local_agent.executor.get_screen_context", return_value=("WhatsApp", ["Akash (Text)", "Type a message (Edit)"])),
                mock.patch("local_agent.executor._foreground_info", return_value=(1001, "WhatsApp")),
                mock.patch("local_agent.executor._foreground_anchor", return_value=(500, 300)),
                mock.patch("time.sleep"),
                mock.patch.object(ex, "_press_combo", side_effect=lambda c: combos_uia.append(c) or ExecutionResult(True, c)),
                mock.patch.object(ex, "_post_safe", side_effect=lambda ev: posted_uia.append((ev.kind, str(ev.text or ""))) or None),
            ):
                res_uia = ex.run_one(Intent("send_message", target="Akash", args={"text": "Hi", "channel": "whatsapp"}))
        self.assertTrue(res_uia.ok)
        uia_m.assert_called_once()
        self.assertEqual(combos_uia, ["return"])
        self.assertEqual(posted_uia, [("unicode", "Hi")])

    def test_startapps_spotify_settings_system_info_and_llm_tools(self) -> None:
        # Windows StartApps / Store apps (Spotify, Camera, Snipping Tool) + Settings subpages
        spotify = self.router.route("Open Spotify")
        self.assertEqual(len(spotify), 1)
        self.assertEqual(spotify[0].kind, "open_app")
        self.assertIn("spotify", spotify[0].target.lower())

        wifi = self.router.route("open wifi settings")
        self.assertEqual((wifi[0].kind, wifi[0].args["launch_target"]), ("open_app", "ms-settings:network-wifi"))
        bt = self.router.route("open bluetooth settings")
        self.assertEqual((bt[0].kind, bt[0].args["launch_target"]), ("open_app", "ms-settings:bluetooth"))

        cap = self.router.route("capture this")
        self.assertEqual((cap[0].kind, cap[0].target), ("hotkey", "cmd+shift+s"))
        cap2 = self.router.route("take screenshot")
        self.assertEqual((cap2[0].kind, cap2[0].target), ("take_screenshot", "local"))

        sp_play = self.router.route("play kesariya on spotify")
        self.assertEqual(sp_play[0].kind, "open_url")
        self.assertEqual(sp_play[0].target, "spotify:search:kesariya")

        t_info = self.router.route("what time is it")
        self.assertEqual((t_info[0].kind, t_info[0].target), ("system_info", "time"))
        d_info = self.router.route("what's today's date")
        self.assertEqual((d_info[0].kind, d_info[0].target), ("system_info", "date"))
        b_info = self.router.route("check battery")
        self.assertEqual((b_info[0].kind, b_info[0].target), ("system_info", "battery"))

        ex = WindowsExecutor(overlay=_FakeOverlay(), killswitch=KillSwitch(), memory=self.memory)
        self.assertEqual(self.router.route("hey aero, open notepad")[0].target, "notepad")
        self.assertEqual(self.router.route("exit aero")[0].target, "exit_voice")
        self.assertIn("The time is", ex.run_one(t_info[0]).message)
        self.assertIn("Today is", ex.run_one(d_info[0]).message)
        bat_res = ex.run_one(b_info[0])
        self.assertTrue(bat_res.ok)
        self.assertTrue("Battery" in bat_res.message)

        # Expanded LLM fallback tools: answer, safe hotkey, scroll, and unsafe hotkey rejection
        with mock.patch.object(
            self.router,
            "_ollama_classify",
            return_value={"tool": "answer", "arg": "Python is a programming language.", "extra": ""},
        ):
            ans = self.router.route_with_llm("what is python")
            self.assertEqual((ans[0].kind, ans[0].target), ("answer", "Python is a programming language."))
            self.assertEqual(ex.run_one(ans[0]).message, "Python is a programming language.")

        with mock.patch.object(
            self.router,
            "_ollama_classify",
            return_value={"tool": "hotkey", "arg": "control+r", "extra": ""},
        ):
            hk = self.router.route_with_llm("reload this page please")
            self.assertEqual((hk[0].kind, hk[0].target), ("hotkey", "control+r"))

        with mock.patch.object(
            self.router,
            "_ollama_classify",
            return_value={"tool": "hotkey", "arg": "cmd+shift+s", "extra": ""},
        ):
            self.assertEqual(self.router.route_with_llm("close everything please"), [])
        self.assertEqual((self.router.route("screenshot lo")[0].kind, self.router.route("screenshot lo")[0].target), ("take_screenshot", "local"))

        with mock.patch.object(
            self.router,
            "_ollama_classify",
            return_value={"tool": "hotkey", "arg": "option+f4", "extra": ""},
        ):
            self.assertEqual(self.router.route_with_llm("force close something"), [])

    def test_multistep_chains_fill_repeat_guard_scheduler_and_mcp(self) -> None:
        from local_agent import mcp_server
        from local_agent.scheduler import ScheduleManager, parse_hhmm

        # 1) Multi-step 3+ clause deterministic chain
        chain = self.router.route("open notepad, then type hello, then check battery")
        self.assertEqual([i.kind for i in chain], ["open_app", "wait_ms", "type_text", "system_info"])
        self.assertEqual(chain[0].target, "notepad")
        self.assertEqual(chain[2].target, "hello")
        self.assertEqual(chain[3].target, "battery")

        # 2) Multi-step JSON array from Ollama fallback
        with mock.patch.object(
            self.router,
            "_ollama_classify",
            return_value={
                "steps": [
                    {"tool": "open_app", "arg": "notepad", "extra": ""},
                    {"tool": "fill_field", "arg": "search box", "extra": "aero"},
                    {"tool": "click_target", "arg": "Submit", "extra": ""},
                ]
            },
        ):
            llm_steps = self.router.route_with_llm("open notepad fill search with aero and click submit")
        self.assertEqual([i.kind for i in llm_steps], ["open_app", "wait_ms", "fill_field", "click_target"])
        self.assertEqual(llm_steps[2].args["text"], "aero")

        # 3) fill_field and schedule routing
        ff1 = self.router.route("fill email field with a@b.com")[0]
        self.assertEqual((ff1.kind, ff1.target, ff1.args["text"]), ("fill_field", "email field", "a@b.com"))
        ff2 = self.router.route("enter hello into search box")[0]
        self.assertEqual((ff2.kind, ff2.target, ff2.args["text"]), ("fill_field", "search box", "hello"))

        tm = self.router.route("remind me in 2 minutes check tea")[0]
        self.assertEqual((tm.kind, tm.target, tm.args["seconds"], tm.args["message"]), ("schedule", "timer", 120, "check tea"))
        sc = self.router.route("schedule daily at 9:30pm open gmail")[0]
        self.assertEqual((sc.kind, sc.target, sc.args["time"], sc.args["task"]), ("schedule", "daily", "9:30pm", "open gmail"))
        dl = self.router.route("delete schedule Gmail")[0]
        self.assertEqual((dl.kind, dl.target, dl.confirm), ("schedule", "delete", True))

        # 4) RepeatGuard + UIA fill_field execution + live in-process reminder timer
        fired: list[str] = []
        sched = ScheduleManager(on_reminder=fired.append)
        ex = WindowsExecutor(overlay=_FakeOverlay(), killswitch=KillSwitch(), scheduler=sched, memory=self.memory)
        rep = [Intent("system_info", target="time", raw_text="time") for _ in range(5)]
        rep_res = ex.run_all(rep)
        self.assertEqual(len(rep_res), 4)
        self.assertFalse(rep_res[-1].ok)
        self.assertIn("RepeatGuard", rep_res[-1].message)

        with (
            mock.patch("local_agent.executor._foreground_info", return_value=(100, "Untitled - Notepad")),
            mock.patch("local_agent.executor._proc_name_for_hwnd", return_value="notepad.exe"),
            mock.patch("local_agent.executor.uia_act", return_value=(True, 200, 200, "Email (ValuePattern)")),
        ):
            f_res = ex.run_one(ff1)
            self.assertTrue(f_res.ok)
            self.assertIn("UIA", f_res.message)

        self.assertEqual(parse_hhmm("9am"), "09:00")
        self.assertEqual(parse_hhmm("9:30 pm"), "21:30")
        self.assertIsNone(parse_hhmm("25:99"))
        self.assertFalse(sched.create_daily_task("09:00", "shutdown pc")[0])

        t_res = ex.run_one(Intent("schedule", target="timer", args={"seconds": 1, "message": "Break time"}))
        self.assertTrue(t_res.ok)
        deadline = time.monotonic() + 2.0
        while not fired and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertEqual(fired, ["Break time"])
        sched.clear_timers()

        # 5) Local MCP server safety gate refuses confirm=True actions
        refused = mcp_server.desktop_run("shutdown pc")
        self.assertIn("Refused over MCP", refused)
        info_out = mcp_server.desktop_info("time")
        self.assertIn("The time is", info_out)

    def test_wake_word_standby_sleep_mutex_and_startup(self) -> None:
        # 1) Default wake phrase variants & negatives + custom user.json wake phrase
        for phrase, expected in (
            ("Hey Aero.", (True, "")),
            ("OK Aero", (True, "")),
            ("Hi Aero, open Chrome.", (True, "open Chrome")),
            ("Aero, open Chrome.", (True, "open Chrome")),
            ("Aero check battery", (True, "check battery")),
            ("हे एयरो", (True, "")),
            ("open chrome", (False, "")),
            ("Aero", (False, "")),
            ("random background chat", (False, "")),
        ):
            self.assertEqual(match_wake_phrase(phrase), expected, phrase)

        with tempfile.TemporaryDirectory() as utmp:
            ucfg = Path(utmp) / "user.json"
            ucfg.write_text(json.dumps({"user_name": "Alex", "wake_phrase": "Aero, Alex here"}), encoding="utf-8")
            with mock.patch.dict(os.environ, {"AERO_USER_CONFIG": str(ucfg)}):
                self.assertEqual(match_wake_phrase("Aero, Alex here."), (True, ""))
                self.assertEqual(match_wake_phrase("Aero, Alex here, open Chrome."), (True, "open Chrome"))

        for slp in ("go to sleep", "stop listening", "standby", "stand by", "sleep aero", "so jao", "listening band karo"):
            self.assertTrue(is_sleep_phrase(slp), slp)
        self.assertFalse(is_sleep_phrase("open spotify"))

        # 2) Full Standby -> Active -> Sleep -> Standby -> One-breath wake -> Exit state machine
        async def _standby_scenario() -> tuple[list[tuple[str, str]], list[tuple[str, str]], list[str]]:
            overlay = _FakeOverlay()
            ks = KillSwitch()
            executed: list[tuple[str, str]] = []
            spoken: list[str] = []
            q: asyncio.Queue[tuple[bytes, int] | None] = asyncio.Queue()

            class _FakeExec:
                def __init__(self) -> None:
                    self.overlay = overlay
                    self.killswitch = ks

                def run_all(self, intents):
                    for it in intents:
                        executed.append((it.kind, it.target))
                    return [
                        ExecutionResult(
                            True,
                            f"ran {intents[-1].target}",
                            action_taken="exit_voice" if intents[-1].target == "exit_voice" else intents[-1].kind,
                        )
                    ]

            class _FakeSpeaker:
                enabled = True

                def start(self) -> None:
                    pass

                def stop(self) -> None:
                    pass

                def cancel(self) -> None:
                    pass

                def say_sync(self, text: str, clean: bool = True) -> bool:
                    spoken.append(text)
                    return True

            async def _mock_stream():
                while True:
                    item = await q.get()
                    if item is None:
                        break
                    yield item

            steps = [
                ("open chrome", "Standby: Hey Aero"),                        # ignored in Standby
                ("Hey Aero", "Listening..."),                                # wakes -> active
                ("check time", "Listening..."),                              # runs while Active
                ("go to sleep", "Standby: Hey Aero"),                        # returns to Standby
                ("open notepad", "Standby: Hey Aero"),                       # ignored again while asleep!
                ("Hey Aero, open notepad", "Listening..."),                  # one-breath wake + run!
                ("stop listening", "Standby: Hey Aero"),                     # returns to Standby (doesn't exit!)
                ("Hey Aero exit aero", None),                                # wakes + exits cleanly
            ]
            stt = _SequenceSTT([t for t, _ in steps])

            async def _feeder() -> None:
                for idx, (_phrase, wait_status) in enumerate(steps, 1):
                    prev_len = len(overlay.statuses)
                    for c in _chunk_pcm(_silence_pcm16(0.08) + _tone_pcm16(0.45, dbfs=-46.0) + _silence_pcm16(0.55)):
                        await q.put((c, 16000))
                    while stt.calls < idx:
                        await asyncio.sleep(0.01)
                    if wait_status is not None:
                        while not (len(overlay.statuses) > prev_len and overlay.statuses[-1][0] == wait_status):
                            await asyncio.sleep(0.01)
                        await asyncio.sleep(0.01)
                await asyncio.sleep(0.05)
                await q.put(None)

            feeder = asyncio.create_task(_feeder())
            buf = io.StringIO()
            with (
                mock.patch("local_agent.runner.UserInputMonitor") as mon_cls,
                contextlib.redirect_stdout(buf),
            ):
                mon_inst = mon_cls.return_value
                mon_inst.start.return_value = mon_inst
                rc = await _run_voice(
                    use_overlay=False,
                    standby=True,
                    audio_source=_mock_stream(),
                    stt=stt,
                    router=self.router,
                    executor=_FakeExec(),
                    use_llm=False,
                    speaker=_FakeSpeaker(),
                )
            await feeder
            self.assertEqual(rc, 0)
            self.assertEqual(stt.calls, len(steps))
            return executed, overlay.statuses, spoken

        executed, statuses, spoken = asyncio.run(_standby_scenario())
        self.assertEqual(
            executed,
            [("system_info", "time"), ("open_app", "notepad"), ("control", "exit_voice")],
        )
        self.assertTrue(any("Standby:" in s[0] for s in statuses), statuses)
        self.assertTrue(any("Active" in s[0] for s in statuses), statuses)
        self.assertIn("Yes, listening", spoken)
        self.assertIn("Going to sleep. Say Hey Aero to wake me", spoken)

        # 3) Single-instance Win32 mutex conflict + Startup shortcut install/remove round-trip
        mname = f"Local\\AeroUnitTestMutex_{os.getpid()}"
        h1 = acquire_voice_mutex(mname)
        self.assertIsNotNone(h1)
        h2 = acquire_voice_mutex(mname)
        self.assertIsNone(h2)
        release_voice_mutex(h1)
        h3 = acquire_voice_mutex(mname)
        self.assertIsNotNone(h3)
        release_voice_mutex(h3)

        with tempfile.TemporaryDirectory() as tmp:
            fake_cmd = Path(tmp) / "Aero.cmd"
            fake_cmd.write_text("@echo off\n", encoding="utf-8")
            lnk = Path(tmp) / "Aero Standby.lnk"
            ok_i, msg_i = install_startup_shortcut(aero_home=Path(tmp), lnk_path=lnk)
            self.assertTrue(ok_i, msg_i)
            self.assertTrue(lnk.exists())
            ok_r, msg_r = remove_startup_shortcut(lnk_path=lnk)
            self.assertTrue(ok_r, msg_r)
            self.assertFalse(lnk.exists())

    def test_multibrain_auto_fallback_keys_and_scrub(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            cfg_file = Path(tmp) / "brain.json"
            env: dict[str, str] = {}

            fake_key = "sk-or-v1-" + "secretkey1234567890abcdef"
            brain = AeroBrain(env_path=env_file, config_path=cfg_file, environ=env)
            r = IntentRouter(self.index, brain=brain, memory=self.memory)
            ex = WindowsExecutor(overlay=_FakeOverlay(), killswitch=KillSwitch(), brain=brain, memory=self.memory)

            save_intent = r.route(f"set key openrouter {fake_key}")
            self.assertEqual(len(save_intent), 1)
            self.assertEqual(save_intent[0].kind, "brain_config")
            # Raw key must never appear in describe() or raw_text logs!
            self.assertNotIn(fake_key, save_intent[0].describe())
            self.assertNotIn(fake_key, save_intent[0].raw_text)

            save_res = ex.run_one(save_intent[0])
            self.assertTrue(save_res.ok)
            self.assertNotIn(fake_key, save_res.message)
            self.assertEqual(env["OPENROUTER_API_KEY"], fake_key)
            self.assertEqual(load_dotenv(env_file, environ={}).get("OPENROUTER_API_KEY"), fake_key)

            # Switch provider modes + persist across instances
            use_or = ex.run_one(r.route("use openrouter google/gemini-2.5-flash-lite")[0])
            self.assertTrue(use_or.ok)
            self.assertIn("google/gemini-2.5-flash-lite", use_or.message)
            brain2 = AeroBrain(env_path=env_file, config_path=cfg_file, environ={})
            self.assertEqual(brain2.load_config()["mode"], "openrouter")
            self.assertEqual(brain2.load_config()["openrouter_model"], "google/gemini-2.5-flash-lite")

            # Auto mode respects last selected cloud provider (`cloud_first`), so switching to gemini then auto tries gemini first -> falls back on 429
            ex.run_one(r.route("use gemini")[0])
            ex.run_one(r.route("use auto")[0])
            fake_gem = "AIza" + "SyDummySecretKeyForUnitTest123456"
            save_env_key("gemini", fake_gem, env_path=env_file, environ=env)
            calls: list[str] = []

            def _fake_http(url, headers, payload, *, timeout_s=12.0, secrets=()):
                calls.append(url)
                if "googleapis.com" in url:
                    return 429, None, scrub_secrets(f"HTTP 429: {fake_gem} quota exceeded", secrets)
                if "openrouter.ai" in url:
                    return 200, {"choices": [{"message": {"content": '{"tool":"system_info","arg":"time","extra":""}'}}]}, ""
                return 200, {"message": {"content": '{"tool":"system_info","arg":"time","extra":""}'}}, ""

            with mock.patch("local_agent.brain._http_post_json", side_effect=_fake_http):
                rep = brain.ask_text("hello world")
                self.assertTrue(rep.ok)
                self.assertEqual(rep.provider, "openrouter")
                self.assertTrue(any("googleapis.com" in u for u in calls))
                self.assertTrue(any("openrouter.ai" in u for u in calls))

                json_obj, used = brain.ask_json("check time")
                self.assertEqual(json_obj, {"tool": "system_info", "arg": "time", "extra": ""})
                self.assertTrue(used.startswith("openrouter:"))

            scrubbed = scrub_secrets(f"Error {fake_gem} and {fake_key} and " + "gsk_" + "DummySecretGroqKeyForUnitTest987654")
            self.assertNotIn("AIza", scrubbed)
            self.assertNotIn("sk-or-v1-", scrubbed)
            self.assertNotIn("gsk_", scrubbed)

            # Groq STT preferred over Gemini/fallback in HybridSTT; Gemini 429 falls back cleanly to Groq LLM
            fake_groq = "gsk_" + "DummySecretGroqKeyForUnitTest987654"
            ex.run_one(r.route(f"set key groq {fake_groq}")[0])
            ex.run_one(r.route("use gemini")[0])
            ex.run_one(r.route("use auto")[0])
            g_calls: list[str] = []

            def _fake_groq_llm(url, headers, payload, *, timeout_s=12.0, secrets=()):
                g_calls.append(url)
                if "googleapis.com" in url:
                    return 429, None, "HTTP 429: quota exceeded"
                if "api.groq.com" in url:
                    return 200, {"choices": [{"message": {"content": "Groq reply ok"}}]}, ""
                return 200, {"message": {"content": "Ollama"}} , ""

            with mock.patch("local_agent.brain._http_post_json", side_effect=_fake_groq_llm):
                g_rep = brain.ask_text("hi groq")
                self.assertTrue(g_rep.ok)
                self.assertEqual(g_rep.provider, "groq")
                self.assertTrue(any("api.groq.com" in u for u in g_calls))

    def test_screen_qa_clipboard_ai_find_file_snap_math_and_memory(self) -> None:
        from local_agent import screen_find

        # 1) Snap hotkeys + AST quick math + Hinglish Devanagari normalization
        self.assertEqual(self.router.route("snap left")[0].target, "cmd+left")
        self.assertEqual(self.router.route("snap window to the right")[0].target, "cmd+right")
        self.assertEqual(self.router.route("new folder")[0].target, "control+shift+n")
        self.assertEqual(self.router.route("स्क्रीन पढ़ो")[0].kind, "screen_qa")
        self.assertEqual(self.router.route("लेटेस्ट डाउनलोड खोलो")[0].kind, "find_file")
        self.assertEqual(self.router.route("open downloads")[0].kind, "open_folder")

        m1 = self.router.route("18% of 2450")[0]
        self.assertEqual((m1.kind, m1.target), ("answer", "18% of 2450 is 441"))
        m2 = self.router.route("2450 ka 18 percent kitna hai")[0]
        self.assertEqual((m2.kind, m2.target), ("answer", "18% of 2450 is 441"))
        m3 = self.router.route("calculate 125 * 48")[0]
        self.assertEqual((m3.kind, m3.target), ("answer", "6000"))
        self.assertEqual(self.router.route("__import__('os').system('calc')"), [])

        # 2) Screen QA execution (WinRT OCR + AI brain, 0-VRAM text path)
        ex = WindowsExecutor(overlay=_FakeOverlay(), killswitch=KillSwitch(), brain=self.brain, memory=self.memory)
        with (
            mock.patch("local_agent.executor.read_screen_text", return_value=("PowerShell", "npm ERR! code ECONNREFUSED")),
            mock.patch("local_agent.executor.capture_screen_png", return_value=None),
            mock.patch.object(self.brain, "ask_text", return_value=BrainReply(True, "The local server port is not running.", "ollama", "qwen3.5:2b")),
        ):
            qa_res = ex.run_one(self.router.route("explain this error")[0])
            self.assertTrue(qa_res.ok)
            self.assertEqual(qa_res.action_taken, "screen_qa")
            self.assertIn("not running", qa_res.message)

        # 3) Clipboard AI execution (grammar + translate + optional paste)
        tr_intent = self.router.route("translate clipboard to hindi and paste")[0]
        self.assertEqual((tr_intent.kind, tr_intent.target, tr_intent.args["lang"], tr_intent.args["paste"]), ("clipboard_ai", "translate", "hindi", True))
        with (
            mock.patch("local_agent.executor._read_clipboard_text", return_value="Hello team, see you tomorrow"),
            mock.patch("local_agent.executor._write_clipboard_text", return_value=True),
            mock.patch.object(self.brain, "ask_text", return_value=BrainReply(True, "Namaste team, kal milte hain.", "gemini", "gemini-2.5-flash-lite")),
            mock.patch.object(ex, "_clipboard_paste", return_value=None) as paste_mock,
        ):
            c_res = ex.run_one(tr_intent)
            self.assertTrue(c_res.ok)
            paste_mock.assert_called_once_with("Namaste team, kal milte hain.")

        # 4) Smart File Finder selects newest matching PDF & ignores .crdownload temp files
        with tempfile.TemporaryDirectory() as tmp:
            dl = Path(tmp) / "Downloads"
            dl.mkdir()
            old_pdf = dl / "resume_old.pdf"
            new_pdf = dl / "Himanshu_Resume_2026.pdf"
            tmp_part = dl / "Himanshu_Resume_2026.pdf.crdownload"
            old_pdf.write_bytes(b"old")
            new_pdf.write_bytes(b"new")
            tmp_part.write_bytes(b"tmp")
            os.utime(old_pdf, (1000, 1000))
            os.utime(new_pdf, (2000, 2000))
            os.utime(tmp_part, (3000, 3000))

            with mock.patch("os.startfile", create=True) as start_mock:
                f_res = ex._find_file(self.router.route("open my latest resume pdf")[0], search_roots=[dl])
                self.assertTrue(f_res.ok)
                self.assertEqual(f_res.message, "Opened Himanshu_Resume_2026.pdf")
                start_mock.assert_called_once_with(str(new_pdf))

        # 5) Context-aware UIA labels + 3-turn memory feed into Brain.ask_json
        with mock.patch.object(screen_find._PS_BRIDGE, "request", return_value=[
            "0|1|50|50|40|20|Button|Send",
            "0|2|10|10|40|20|Edit|Message box",
        ]):
            with mock.patch("ctypes.windll.user32.GetForegroundWindow", return_value=12345), mock.patch("ctypes.windll.user32.GetWindowTextW"):
                fg, ctrls = screen_find.get_screen_context()
                self.assertIn("Send (Button)", ctrls)

        captured_prompts: list[str] = []
        r_mem = IntentRouter(self.index, brain=self.brain, memory=self.memory)
        r_mem.remember("open notepad", "Opened Notepad")

        def _cap_json(prompt, **kwargs):
            captured_prompts.append(prompt)
            return {"tool": "click_target", "arg": "Send", "extra": ""}, "ollama:qwen3.5:2b"

        with (
            mock.patch("local_agent.router.get_screen_context", return_value=("WhatsApp", ["Send (Button)"])),
            mock.patch.object(self.brain, "ask_json", side_effect=_cap_json),
        ):
            res_mem = r_mem.route_with_llm("please send it now")
            self.assertEqual((res_mem[0].kind, res_mem[0].target), ("click_target", "Send"))
            self.assertIn("Active window: WhatsApp", captured_prompts[0])
            self.assertIn("Send (Button)", captured_prompts[0])
            self.assertIn("open notepad -> Opened Notepad", captured_prompts[0])

        # 6) Reject non-English diacritic noise, literal placeholder 'concise', plus capability & Hinglish STT normalization
        self.assertTrue(is_unclear_transcript("Minä olen vikkiä koko saattui, jopa tosiaan."))
        self.assertEqual(self.router.route("WhatsApp o pincolo.")[0].kind, "open_app")
        self.assertEqual(self.router.route("WhatsApp o pincolo.")[0].target, "whatsapp")
        cap = self.router.route("Which of the things you have to do?")
        self.assertEqual(len(cap), 1)
        self.assertEqual(cap[0].kind, "answer")
        self.assertIn("WhatsApp", cap[0].target)
        with mock.patch.object(self.router, "_ollama_classify", return_value={"tool": "answer", "arg": "concise", "extra": ""}):
            self.assertEqual(self.router.route_with_llm("tell me something random"), [])

    def test_multilingual_same_language_reply_hybrid_stt_and_neural_tts(self) -> None:
        # 1) Language detection precision (no English false positives on 'remind me' / 'for me')
        self.assertEqual(detect_reply_language("Open Chrome"), "en")
        self.assertEqual(detect_reply_language("remind me in 2 minutes check tea"), "en")
        self.assertEqual(detect_reply_language("Chrome open karo aur time batao"), "hinglish")
        self.assertEqual(detect_reply_language("स्क्रीन पर क्या लिखा है"), "hi")

        # 2) Same-language capability/greeting/system_info/screen_qa replies
        self.assertIn("मैं", self.router.route("तुम क्या कर सकते हो")[0].target)
        self.assertIn("Main ", self.router.route("kya kya kar sakte ho")[0].target)
        self.assertIn("Theek", self.router.route("kaise ho")[0].target.title())

        ex = WindowsExecutor(overlay=_FakeOverlay(), killswitch=KillSwitch(), brain=self.brain, memory=self.memory)
        t_hi = ex.run_one(self.router.route("time")[0], reply_lang="hi")
        self.assertIn("अभी समय", t_hi.message)
        t_hing = ex.run_one(self.router.route("time")[0], reply_lang="hinglish")
        self.assertIn("Abhi time", t_hing.message)
        loc_open = ex._localize_result(ExecutionResult(True, "Opened Google Chrome", action_taken="open_app"), Intent("open_app", target="Chrome"), "hinglish")
        self.assertEqual(loc_open.message, "Chrome khol diya hai.")

        seen_sys: list[str] = []
        with (
            mock.patch("local_agent.executor.read_screen_text", return_value=("PowerShell", "Error 404")),
            mock.patch.object(
                self.brain,
                "ask_text",
                side_effect=lambda p, **kw: (seen_sys.append(kw.get("system", "")), BrainReply(True, "Server band hai.", "gemini", "gemini-2.5-flash-lite"))[1],
            ),
        ):
            qa_h = ex.run_one(self.router.route("explain this error")[0], reply_lang="hinglish")
            self.assertEqual(qa_h.message, "Server band hai.")
            self.assertIn("Hinglish", seen_sys[0])

        # 3) Neural TTS voice selector matches Hindi, Hinglish, and English accurately
        self.assertEqual(pick_neural_voice("Chrome खोल दिया है।"), "hi-IN-SwaraNeural")
        self.assertEqual(pick_neural_voice("Chrome khol diya hai."), "hi-IN-SwaraNeural")
        self.assertEqual(pick_neural_voice("Opened Google Chrome"), "en-IN-NeerjaNeural")

        # 4) HybridSTT uses Gemini primary when ok and falls back to local Whisper cleanly on HTTP 429
        class _FallbackSTT:
            def __init__(self) -> None:
                self.calls = 0

            async def transcribe(self, pcm: bytes, rate: int) -> str:
                self.calls += 1
                return "open notepad fallback"

        async def _hybrid_scenario() -> tuple[str, str, str, int]:
            with tempfile.TemporaryDirectory() as tmp:
                env: dict[str, str] = {"GEMINI_API_KEY": "AIza" + "DummyHybridSttTest1234567890"}
                b = AeroBrain(env_path=Path(tmp) / ".env", config_path=Path(tmp) / "brain.json", environ=env, mode="auto")
                fb = _FallbackSTT()
                hstt = HybridSTT(b, fb)  # type: ignore[arg-type]
                with mock.patch.object(b, "transcribe_audio", return_value=BrainReply(True, "स्क्रीन समझाओ", "gemini", "gemini-2.5-flash-lite")):
                    r1 = await hstt.transcribe(b"\x00\x00" * 800, 16000)
                with mock.patch.object(b, "transcribe_audio", return_value=BrainReply(False, "", "gemini", "gemini-2.5-flash-lite", "HTTP 429: quota exceeded")):
                    r2 = await hstt.transcribe(b"\x00\x00" * 800, 16000)
                env["GROQ_API_KEY"] = "gsk_" + "DummyHybridSttGroqKey987654"
                with mock.patch.object(b, "transcribe_audio_groq", return_value=BrainReply(True, "WhatsApp open karo", "groq", "whisper-large-v3-turbo")):
                    r0 = await hstt.transcribe(b"\x00\x00" * 800, 16000)
                return r0, r1, r2, fb.calls

        r0, r1, r2, fb_calls = asyncio.run(_hybrid_scenario())
        self.assertEqual(r0, "WhatsApp open karo")
        self.assertEqual(r1, "स्क्रीन समझाओ")
        self.assertEqual(r2, "open notepad fallback")
        self.assertEqual(fb_calls, 1)

    def test_whatsapp_compound_and_contact_placeholder_guard(self) -> None:
        # 1) Compound "Open WhatsApp and send message to Akash Hello." splits & extracts 'Akash' + 'Hello'
        for phrase in (
            "Open WhatsApp and send message to Akash Hello.",
            "Open WhatsApp, send message to Akash Hello.",
            "Open WhatsApp and send a WhatsApp message to Akash saying Hello",
            "Open WhatsApp and send message to contact Akash, Hello",
        ):
            intents = self.router.route(phrase)
            self.assertEqual([i.kind for i in intents], ["open_app", "wait_ms", "send_message"], phrase)
            self.assertEqual(intents[0].target, "whatsapp", phrase)
            self.assertEqual(intents[2].target, "Akash", phrase)
            self.assertEqual(intents[2].args["text"], "Hello", phrase)
            self.assertEqual(intents[2].args["channel"], "whatsapp", phrase)

        # 2) Hinglish "whatsapp par Akash ko message bhejo Hello" extracts 'Akash' (not 'par Akash')
        h1 = self.router.route("whatsapp par Akash ko message bhejo Hello")
        self.assertEqual(len(h1), 1)
        self.assertEqual((h1[0].kind, h1[0].target, h1[0].args["text"]), ("send_message", "Akash", "Hello"))

        # 3) Placeholder 'contact' / 'friend' must be stripped or rejected in both deterministic & LLM paths
        c_det = self.router.route("send message to contact Akash Hello")
        self.assertEqual((c_det[0].kind, c_det[0].target, c_det[0].args["text"]), ("send_message", "Akash", "Hello"))

        with mock.patch.object(
            self.router,
            "_ollama_classify",
            return_value={"tool": "send_message", "arg": "contact", "extra": "Akash Hello"},
        ):
            self.assertEqual(self.router.route_with_llm("please send it to someone"), [])

        # 4) Executor skips duplicate whatsapp: protocol activation when WhatsApp is already foregrounded
        ex = WindowsExecutor(overlay=_FakeOverlay(), killswitch=KillSwitch(), memory=self.memory)
        with tempfile.TemporaryDirectory() as tmp:
            empty_contacts = Path(tmp) / "contacts.json"
            empty_contacts.write_text("{}", encoding="utf-8")
            with (
                mock.patch("local_agent.app_index._CONTACTS_PATH", empty_contacts),
                mock.patch("os.startfile") as st_mock,
                mock.patch("local_agent.executor._foreground_info", return_value=(1001, "WhatsApp")),
                mock.patch("local_agent.executor._foreground_anchor", return_value=(500, 300)),
                mock.patch("local_agent.executor.uia_act", return_value=(True, 150, 90, "Search or start a new chat")),
                mock.patch("local_agent.executor.get_screen_context", return_value=("WhatsApp", ["Akash (Text)", "Type a message (Edit)"])),
                mock.patch("time.sleep"),
                mock.patch.object(ex, "_press_combo", return_value=ExecutionResult(True, "ok")),
                mock.patch.object(ex, "_post_safe", return_value=None),
            ):
                res = ex.run_one(Intent("send_message", target="Akash", args={"text": "Hello", "channel": "whatsapp"}))
        self.assertTrue(res.ok)
        self.assertEqual(res.action_taken, "await_send_confirm")
        st_mock.assert_not_called()
        self.assertIn("'Akash'", res.message)

    def test_chrome_profile_and_hinglish_karke_multistep_chains(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ls = Path(tmp) / "Local State"
            ls.write_text(
                json.dumps(
                    {
                        "profile": {
                            "info_cache": {
                                "Default": {"name": "Your Chrome", "gaia_name": "Himanshu Gupta", "shortcut_name": "Himanshu (Your Chrome)"},
                                "Profile 1": {"name": "Work", "gaia_name": "Alex Doe", "shortcut_name": "Work"},
                                "Profile 16": {"name": "Ravan", "gaia_name": "Ravan", "shortcut_name": "Ravan"},
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            fake_chrome = str(Path(tmp) / "chrome.exe")
            Path(fake_chrome).write_bytes(b"")

            idx = AppIndex()
            self.assertEqual(idx.resolve_chrome_profile("work", local_state_path=ls), ("Profile 1", "Work"))
            self.assertEqual(idx.resolve_chrome_profile("ravan", local_state_path=ls), ("Profile 16", "Ravan"))

            with (
                mock.patch.object(self.index, "_chrome_local_state", return_value=ls),
                mock.patch.object(self.index, "resolve_browser_exe", return_value=fake_chrome),
            ):
                for phrase in (
                    "crome open kar ke work profile khol kar youtube par video chalo",
                    "chrome open karke work profile kholkar youtube par video chalao",
                    "क्रोम ओपन करके वर्क प्रोफाइल खोलकर यूट्यूब पर वीडियो चलाओ",
                ):
                    intents = self.router.route(phrase)
                    self.assertEqual(len(intents), 1, phrase)
                    self.assertEqual(intents[0].kind, "open_url", phrase)
                    self.assertEqual(intents[0].target, "https://www.youtube.com", phrase)
                    self.assertEqual(intents[0].args.get("profile_dir"), "Profile 1", phrase)
                    self.assertEqual(intents[0].args.get("profile_name"), "Work", phrase)
                    self.assertEqual(intents[0].args.get("browser_exe"), fake_chrome, phrase)

                # Specific query in Work profile searches YouTube directly in that profile
                q_int = self.router.route("crome open kar ke work profile khol kar youtube par lofi song chalao")
                self.assertEqual(len(q_int), 1)
                self.assertEqual(q_int[0].kind, "open_url")
                self.assertIn("search_query=lofi+song", q_int[0].target)
                self.assertEqual(q_int[0].args.get("profile_dir"), "Profile 1")

                # Chrome + profile alone
                p_only = self.router.route("chrome me work profile kholo")
                self.assertEqual(len(p_only), 1)
                self.assertEqual(p_only[0].kind, "open_app")
                self.assertEqual(p_only[0].args.get("profile_dir"), "Profile 1")

                # Executor passes --profile-directory flag cleanly to chrome.exe
                ex = WindowsExecutor(overlay=_FakeOverlay(), killswitch=KillSwitch(), memory=self.memory)
                with mock.patch("subprocess.Popen") as popen_mock, mock.patch("time.sleep"):
                    u_res = ex.run_one(q_int[0], reply_lang="hinglish")
                self.assertTrue(u_res.ok)
                popen_mock.assert_called_once_with([fake_chrome, "--profile-directory=Profile 1", q_int[0].target])
                self.assertIn("Work", u_res.message)

                # Chrome + profile with "Browser," comma wording from voice STT
                p_voice = self.router.route("Open Chrome Browser, Work Profile.")
                self.assertEqual(len(p_voice), 1)
                self.assertEqual(p_voice[0].kind, "open_app")
                self.assertEqual(p_voice[0].args.get("profile_dir"), "Profile 1")
                self.assertEqual(p_voice[0].args.get("profile_name"), "Work")

                # Non-profile edge cases must remain unaffected
                self.assertEqual(self.router.route("chrome band kar do")[0].kind, "close_app")
                np = self.router.route("notepad open karke hello likho")
                self.assertEqual([i.kind for i in np], ["open_app", "wait_ms", "type_text"])

        # Devanagari chat preserves natural Hindi words ('से' is not mangled into 'from') when routed to LLM
        seen_prompts: list[str] = []
        r_hi = IntentRouter(self.index, brain=self.brain, memory=self.memory)

        def _cap_hi(prompt, **kwargs):
            seen_prompts.append(prompt)
            return {"tool": "answer", "arg": "हाँ, बिल्कुल! बताइए क्या मदद करूँ?", "extra": ""}, "groq:qwen/qwen3.8-27b"

        with mock.patch.object(self.brain, "ask_json", side_effect=_cap_hi):
            hi_res = r_hi.route_with_llm("क्या तुम मेरे से बात कर सकते हो अभी?")
        self.assertEqual(len(hi_res), 1)
        self.assertEqual(hi_res[0].kind, "answer")
        self.assertIn("क्या तुम मेरे से बात कर सकते हो अभी", seen_prompts[0])
        self.assertNotIn("mere from", seen_prompts[0])

        # Also reject filler acknowledgments cleanly & handle answer placed in 'extra' when 'arg' is empty
        self.assertTrue(is_noise_hallucination("All right."))
        with mock.patch.object(
            self.brain,
            "ask_json",
            return_value=({"tool": "answer", "arg": "", "extra": "जी हाँ, मैं आपसे बात कर सकता हूँ।"}, "groq:qwen/qwen3.8-27b"),
        ):
            hi_extra = r_hi.route_with_llm("क्या तुम मुझसे बात करोगे?")
        self.assertEqual((hi_extra[0].kind, hi_extra[0].target), ("answer", "जी हाँ, मैं आपसे बात कर सकता हूँ।"))

    def test_whatsapp_voice_confirmation_gate_and_safety(self) -> None:
        # 1) match_send_confirmation accepts English, Hinglish, and Hindi yes/no without swallowing unrelated commands
        for y in ("Yes", "ok", "haan bhej do", "हाँ भेज दो", "bhej do", "Send it"):
            self.assertEqual(match_send_confirmation(y), "yes", y)
        for n in ("No", "nahi", "mat bhejo", "Cancel", "रहने दो"):
            self.assertEqual(match_send_confirmation(n), "no", n)
        for other in ("open chrome", "what time is it", "no, open notepad"):
            self.assertIsNone(match_send_confirmation(other), other)

        # 2) confirm_whatsapp_send refuses to press Enter when WhatsApp cannot be focused, and presses Return when focused
        ex = WindowsExecutor(overlay=_FakeOverlay(), killswitch=KillSwitch(), memory=self.memory)
        with (
            mock.patch("local_agent.executor._foreground_info", return_value=(10, "Windows PowerShell")),
            mock.patch.object(ex, "_focus_app", return_value=ExecutionResult(False, "not open")),
            mock.patch("time.sleep"),
            mock.patch.object(ex, "_press_combo") as press_mock,
        ):
            blocked = ex.confirm_whatsapp_send("Rahul", reply_lang="hinglish")
        self.assertFalse(blocked.ok)
        self.assertIn("WhatsApp samne nahi hai", blocked.message)
        press_mock.assert_not_called()

        with (
            mock.patch("local_agent.executor._foreground_info", return_value=(20, "WhatsApp")),
            mock.patch("local_agent.screen_find._hwnd_title_and_proc", return_value=("WhatsApp", "chrome.exe")),
            mock.patch.object(ex, "_press_combo") as spoof_press,
        ):
            spoofed = ex.confirm_whatsapp_send("Rahul", reply_lang="en")
        self.assertFalse(spoofed.ok)
        spoof_press.assert_not_called()

        with (
            mock.patch("local_agent.executor._foreground_info", return_value=(20, "WhatsApp")),
            mock.patch("local_agent.screen_find._hwnd_title_and_proc", return_value=("WhatsApp", "whatsapp.exe")),
            mock.patch.object(ex, "_press_combo", return_value=ExecutionResult(True, "Pressed return")) as press_ok,
        ):
            sent = ex.confirm_whatsapp_send("Rahul", reply_lang="en")
        self.assertTrue(sent.ok)
        self.assertEqual(sent.action_taken, "send_confirmed")
        press_ok.assert_called_once_with("return")

        # 3) Full voice loop flow: draft -> confirm ('ok' bypasses noise drop) -> draft -> cancel ('nahi') -> draft -> unrelated command ('open notepad')
        async def _confirm_voice_scenario() -> tuple[list[tuple[str, str]], list[str]]:
            overlay = _FakeOverlay()
            ks = KillSwitch()
            confirmed: list[tuple[str, str]] = []
            spoken: list[str] = []
            q: asyncio.Queue[tuple[bytes, int] | None] = asyncio.Queue()

            class _ConfirmExec:
                def __init__(self) -> None:
                    self.overlay = overlay
                    self.killswitch = ks
                    self.opened: list[str] = []

                def run_all(self, intents, reply_lang="en"):
                    it = intents[0]
                    if it.kind == "send_message":
                        return [
                            ExecutionResult(
                                True,
                                f"'{it.target}' ko '{it.args['text']}' bhejoon?",
                                action_taken="await_send_confirm",
                            )
                        ]
                    if it.kind == "open_app":
                        self.opened.append(it.target)
                        return [ExecutionResult(True, f"Opened {it.target}", action_taken="open_app")]
                    return [ExecutionResult(True, "Exiting", action_taken="exit_voice")]

                def confirm_whatsapp_send(self, recipient: str = "", *, reply_lang: str = "en"):
                    confirmed.append((recipient, reply_lang))
                    return ExecutionResult(True, f"Sent message to '{recipient}'.", action_taken="send_confirmed")

            class _SpySpeak:
                enabled = True

                def start(self) -> None:
                    pass

                def stop(self) -> None:
                    pass

                def cancel(self) -> None:
                    pass

                def say_sync(self, text: str, clean: bool = True, lang: str = "auto") -> bool:
                    spoken.append(text)
                    return True

            async def _mock_stream():
                while True:
                    item = await q.get()
                    if item is None:
                        break
                    yield item

            steps = [
                ("message Rahul hello", "Confirm send? Say Yes/No"),
                ("ok", "Listening..."),
                ("message Akash hi", "Confirm send? Say Yes/No"),
                ("nahi", "Listening..."),
                ("message Amit test", "Confirm send? Say Yes/No"),
                ("open notepad", "Listening..."),
                ("exit voice", None),
            ]
            stt = _SequenceSTT([s[0] for s in steps])

            async def _feed() -> None:
                for idx, (_, wait_st) in enumerate(steps, 1):
                    prev_len = len(overlay.statuses)
                    for c in _chunk_pcm(_silence_pcm16(0.08) + _tone_pcm16(0.45, dbfs=-46.0) + _silence_pcm16(0.55)):
                        await q.put((c, 16000))
                    while stt.calls < idx:
                        await asyncio.sleep(0.01)
                    if wait_st is not None:
                        while not (len(overlay.statuses) > prev_len and overlay.statuses[-1][0] == wait_st):
                            await asyncio.sleep(0.01)
                        await asyncio.sleep(0.01)
                await asyncio.sleep(0.05)
                await q.put(None)

            ex_inst = _ConfirmExec()
            feeder = asyncio.create_task(_feed())
            with (
                mock.patch("local_agent.runner.UserInputMonitor") as mon_cls,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                mon_cls.return_value.start.return_value = mon_cls.return_value
                rc = await _run_voice(
                    use_overlay=False,
                    standby=False,
                    audio_source=_mock_stream(),
                    stt=stt,
                    router=self.router,
                    executor=ex_inst,  # type: ignore[arg-type]
                    use_llm=False,
                    speaker=_SpySpeak(),  # type: ignore[arg-type]
                )
            await feeder
            self.assertEqual(rc, 0)
            self.assertEqual(ex_inst.opened, ["notepad"])
            return confirmed, spoken

        confirmed, spoken = asyncio.run(_confirm_voice_scenario())
        self.assertEqual(confirmed, [("Rahul", "en")])
        self.assertTrue(any("Sent message to 'Rahul" in s for s in spoken), spoken)
        self.assertTrue(any("Cancelled" in s for s in spoken), spoken)

        # 4) Period after contact name in "message to Himanshu. Hi buddy." extracts 'Himanshu', never 'to'; AI prompt writing doesn't type literally
        m_dot = self.router.route("Open WhatsApp and message to Himanshu. Hi buddy.")
        self.assertEqual([i.kind for i in m_dot], ["open_app", "wait_ms", "send_message"])
        self.assertEqual((m_dot[2].target, m_dot[2].args["text"]), ("Himanshu", "Hi buddy"))
        self.assertEqual(self.router.route("Can you write a prompt for make it better mode?"), [])

    def test_memory_store_persistence_secrets_and_macros(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "memory.sqlite"
            mem = MemoryStore(path=db_path)

            ok, _ = mem.remember_fact("email", "himanshu@example.com")
            self.assertTrue(ok)
            ok2, _ = mem.remember_fact("favorite language", "Python")
            self.assertTrue(ok2)

            # Secret guard rejects keys, tokens, OTPs, and passwords
            for bad_k, bad_v in (
                ("gemini api key", "demo-key"),
                ("note", "AIzaSyDemo12345678901234567890"),
                ("wifi password", "secret123"),
                ("bank otp", "482910"),
                ("token", "gsk_abcdefghijklmnop123456"),
            ):
                bad_ok, bad_msg = mem.remember_fact(bad_k, bad_v)
                self.assertFalse(bad_ok, (bad_k, bad_v))
                self.assertIn("Refused", bad_msg)

            ok_m, _ = mem.save_macro("office setup", "open chrome and open notepad")
            self.assertTrue(ok_m)
            mem.log_episode("open notepad", "Opened Notepad", app="Notepad")

            # Re-open from disk with a fresh MemoryStore instance to prove cross-session SQLite persistence
            reopened = MemoryStore(path=db_path)
            self.assertEqual(reopened.recall_fact("email"), ("email", "himanshu@example.com", "fact"))
            self.assertEqual(reopened.resolve_macro("office setup"), ("office setup", "open chrome and open notepad"))
            ctx = reopened.format_context(query="email")
            self.assertIn("himanshu@example.com", ctx)
            self.assertIn("office setup", ctx)
            self.assertIn("Opened Notepad", ctx)

            ok_del, _ = reopened.forget("email")
            self.assertTrue(ok_del)
            self.assertIsNone(reopened.recall_fact("email"))
            ok_all, _ = reopened.forget("all")
            self.assertTrue(ok_all)
            self.assertEqual(reopened.list_facts(), [])

    def test_router_and_executor_memory_and_macro_execution(self) -> None:
        self.assertGreaterEqual(_VAD_MAX_UTTERANCE_S, 25.0)
        with tempfile.TemporaryDirectory() as tmp:
            mem = MemoryStore(path=Path(tmp) / "mem.sqlite")
            router = IntentRouter(app_index=self.index, memory=mem)
            ex = WindowsExecutor(overlay=None, killswitch=KillSwitch(), memory=mem)

            set_intents = router.route("remember my favorite editor is VS Code")
            self.assertEqual(len(set_intents), 1)
            self.assertEqual(set_intents[0].kind, "memory")
            self.assertEqual(set_intents[0].target, "set")
            res_set = ex.run_one(set_intents[0])
            self.assertTrue(res_set.ok)

            get_intents = router.route("what is my favorite editor")
            self.assertEqual(len(get_intents), 1)
            self.assertEqual(get_intents[0].kind, "memory")
            self.assertEqual(get_intents[0].target, "get")
            res_get = ex.run_one(get_intents[0])
            self.assertTrue(res_get.ok)
            self.assertIn("VS Code", res_get.message)

            # Built-in system queries must never be shadowed by memory lookup
            bat_intents = router.route("what is battery")
            self.assertEqual(bat_intents[0].kind, "system_info")
            self.assertEqual(bat_intents[0].target, "battery")

            mac_intents = router.route("when I say coding mode, open notepad and wait 1 second")
            self.assertEqual(mac_intents[0].kind, "memory")
            self.assertEqual(mac_intents[0].target, "macro")
            self.assertTrue(ex.run_one(mac_intents[0]).ok)

            expanded = router.route("coding mode")
            self.assertEqual([i.kind for i in expanded], ["open_app", "wait_ms", "wait_ms"])
            self.assertEqual(expanded[0].target, "notepad")

            clear_intents = router.route("clear memory")
            self.assertEqual(clear_intents[0].kind, "memory")
            self.assertTrue(clear_intents[0].confirm)

    def test_long_task_routing_and_closed_loop_goal_execution(self) -> None:
        class _OfflineBrain:
            def status_summary(self) -> str:
                return "Offline stub"

            def ask_json(self, *args, **kwargs):
                return None, "offline"

        with tempfile.TemporaryDirectory() as tmp:
            mem = MemoryStore(path=Path(tmp) / "goal_mem.sqlite")
            router = IntentRouter(app_index=self.index, brain=_OfflineBrain(), memory=mem)  # type: ignore[arg-type]

            # 1) Chains >5 steps (up to 12) must all parse deterministically without dropping
            seven = router.route("mute, unmute, volume down, brightness down, scroll down, scroll up, pause")
            self.assertEqual(len(seven), 7)
            eight = router.route("open notepad, wait 1 second, mute, unmute, volume down, brightness down, scroll down")
            self.assertEqual(len(eight), 8)

            # 2) Explicit long goal prefix produces goal_task
            explicit = router.route("goal open youtube in work profile and play first trending video")
            self.assertEqual(len(explicit), 1)
            self.assertEqual(explicit[0].kind, "goal_task")
            self.assertEqual(explicit[0].args.get("max_turns"), 12)

            # 3) Hybrid partial chain keeps deterministic prefix and hands dynamic tail to goal_task
            fake_chrome = str(Path(tmp) / "chrome.exe")
            Path(fake_chrome).write_text("", encoding="utf-8")
            ls_path = Path(tmp) / "Local State"
            ls_path.write_text(
                json.dumps({"profile": {"info_cache": {"Default": {"name": "Personal"}, "Profile 1": {"name": "Work"}}}}),
                encoding="utf-8",
            )
            orig_resolve_prof = self.index.resolve_chrome_profile
            with (
                mock.patch.dict(self.index.entries, {**self.index.entries, "chrome": self.index.entries["notepad"].__class__("Google Chrome", fake_chrome, "start_menu")}),
                mock.patch.object(self.index, "resolve_chrome_profile", side_effect=lambda q: orig_resolve_prof(q, local_state_path=ls_path)),
            ):
                hybrid = router.route_with_llm(
                    "crome open kar ke work profile khol kar youtube kholo aur pehle trending video par click karo"
                )
            self.assertGreaterEqual(len(hybrid), 2)
            self.assertEqual(hybrid[0].kind, "open_url")
            self.assertEqual(hybrid[0].args.get("profile_dir"), "Profile 1")
            self.assertEqual(hybrid[-1].kind, "goal_task")
            self.assertIn("trending", hybrid[-1].target.lower())

            # 3b) Direct "youtube par pehle video par click karo" (without 'aur') also splits into Chrome Profile + YouTube + goal_task
            with (
                mock.patch.dict(self.index.entries, {**self.index.entries, "chrome": self.index.entries["notepad"].__class__("Google Chrome", fake_chrome, "start_menu")}),
                mock.patch.object(self.index, "resolve_chrome_profile", side_effect=lambda q: orig_resolve_prof(q, local_state_path=ls_path)),
            ):
                hybrid_par = router.route_with_llm(
                    "chrome open kar ke work profile khol kar youtube par pehle video par click karo"
                )
            self.assertGreaterEqual(len(hybrid_par), 2)
            self.assertEqual(hybrid_par[0].kind, "open_url")
            self.assertEqual(hybrid_par[0].target, "https://www.youtube.com")
            self.assertEqual(hybrid_par[0].args.get("profile_dir"), "Profile 1")
            self.assertEqual(hybrid_par[-1].kind, "goal_task")
            self.assertIn("pehle video", hybrid_par[-1].target.lower())

            # 3c) "Okay, and now open my anti-gravity / camera and check why ..." routes deterministically
            # (inject synthetic entries so Windows Server CI runners without Store Camera/Antigravity still verify routing).
            app_cls = self.index.entries["notepad"].__class__
            with mock.patch.dict(
                self.index.entries,
                {
                    **self.index.entries,
                    "antigravity": app_cls("Antigravity", r"C:\Apps\Antigravity.exe", "start_menu"),
                    "camera": app_cls("Camera", r"shell:AppsFolder\Microsoft.WindowsCamera_8wekyb3d8bbwe!App", "start_apps"),
                },
            ):
                ag_chain = router.route("Okay, and now open my anti-gravity and check why auto-crash.")
                self.assertEqual([i.kind for i in ag_chain], ["open_app", "wait_ms", "screen_qa"])
                self.assertEqual(ag_chain[0].target, "Antigravity")
                cam_chain = router.route("Can you open camera and check why my camera is not working.")
                self.assertEqual([i.kind for i in cam_chain], ["open_app", "wait_ms", "screen_qa"])
                self.assertEqual(cam_chain[0].target, "Camera")

            # 4) Closed-loop _run_goal step-by-step Observe -> Act -> Verify -> Done
            scripted_steps = [
                {"action": "click_target", "target": "Trending", "thought": "open trending"},
                {"action": "scroll", "direction": "down", "thought": "scroll down"},
                {"action": "done", "text": "Opened Trending video cleanly."},
            ]

            class _StepBrain:
                def __init__(self, steps):
                    self._steps = list(steps)
                    self.calls = 0

                def ask_json(self, prompt, **kwargs):
                    self.calls += 1
                    idx = min(self.calls - 1, len(self._steps) - 1)
                    return dict(self._steps[idx]), "stub"

            brain_ok = _StepBrain(scripted_steps)
            ex = WindowsExecutor(overlay=None, killswitch=KillSwitch(), brain=brain_ok, memory=mem)  # type: ignore[arg-type]
            with (
                mock.patch("local_agent.executor.get_screen_context", return_value=("YouTube - Chrome", ["Trending", "Shorts"])),
                mock.patch("local_agent.executor.capture_screen_frame", return_value=None),
                mock.patch("local_agent.executor.get_foreground_rect", return_value=None),
                mock.patch("local_agent.executor.read_screen_text", return_value=("YouTube - Chrome", "Trending Shorts Subscriptions")),
                mock.patch("local_agent.executor.frame_mad", return_value=object()),
                mock.patch("local_agent.executor.mean_abs_diff", return_value=12.0),
                mock.patch("local_agent.executor._foreground_info", return_value=(1, "YouTube - Chrome")),
                mock.patch("local_agent.executor.uia_act", return_value=(True, 200, 180, "Trending")),
                mock.patch.object(ex, "_glide_overlay"),
                mock.patch.object(ex, "_pulse_here"),
                mock.patch.object(ex, "_scroll", return_value=ExecutionResult(True, "Scrolled down", verified=True, action_taken="scroll")),
                mock.patch("time.sleep"),
            ):
                g_res = ex.run_one(Intent("goal_task", target="open trending video", args={"max_turns": 6}))
            self.assertTrue(g_res.ok)
            self.assertEqual(g_res.action_taken, "goal_done")
            self.assertEqual(brain_ok.calls, 3)

            # 5) Repeat guard stops infinite loops cleanly
            stuck_brain = _StepBrain([{"action": "click_target", "target": "MissingBtn"}] * 8)
            ex_stuck = WindowsExecutor(overlay=None, killswitch=KillSwitch(), brain=stuck_brain, memory=mem)  # type: ignore[arg-type]
            with (
                mock.patch("local_agent.executor.get_screen_context", return_value=("Chrome", ["Home"])),
                mock.patch("local_agent.executor.capture_screen_frame", return_value=None),
                mock.patch("local_agent.executor.get_foreground_rect", return_value=None),
                mock.patch("local_agent.executor.read_screen_text", return_value=("Chrome", "Home Feed")),
                mock.patch("local_agent.executor.frame_mad", return_value=None),
                mock.patch("local_agent.executor.capture_screen_png", return_value=None),
                mock.patch("local_agent.executor._foreground_info", return_value=(1, "Chrome")),
                mock.patch("local_agent.executor.uia_act", return_value=None),
                mock.patch("local_agent.executor.find_target_xy", return_value=None),
                mock.patch.object(ex_stuck, "_pulse_here"),
            ):
                s_res = ex_stuck.run_one(Intent("goal_task", target="click missing", args={"max_turns": 8, "max_llm_calls": 6}))
            self.assertFalse(s_res.ok)
            self.assertEqual(s_res.action_taken, "goal_stuck")
            self.assertEqual(stuck_brain.calls, 4)

            # 6) Risky action inside autonomous goal mode pauses for confirmation without firing
            risky_brain = _StepBrain([{"action": "hotkey", "target": "return", "requires_confirmation": True}])
            ex_risk = WindowsExecutor(overlay=None, killswitch=KillSwitch(), brain=risky_brain, memory=mem)  # type: ignore[arg-type]
            with (
                mock.patch("local_agent.executor.get_screen_context", return_value=("WhatsApp", ["Send"])),
                mock.patch("local_agent.executor.capture_screen_frame", return_value=None),
                mock.patch("local_agent.executor.get_foreground_rect", return_value=None),
                mock.patch("local_agent.executor.read_screen_text", return_value=("WhatsApp", "Type a message")),
                mock.patch("local_agent.executor.frame_mad", return_value=None),
                mock.patch.object(ex_risk, "_press_combo") as press_mock,
            ):
                r_res = ex_risk.run_one(Intent("goal_task", target="send hello", args={"max_turns": 5}))
            self.assertFalse(r_res.ok)
            self.assertEqual(r_res.action_taken, "goal_confirm")
            press_mock.assert_not_called()

            # 7) KillSwitch aborts immediately before querying brain
            ks_stop = KillSwitch()
            ks_stop.trigger("Esc pressed twice")
            ks_brain = _StepBrain([{"action": "done", "text": "should not run"}])
            ex_ks = WindowsExecutor(overlay=None, killswitch=ks_stop, brain=ks_brain, memory=mem)  # type: ignore[arg-type]
            k_res = ex_ks.run_one(Intent("goal_task", target="anything"))
            self.assertFalse(k_res.ok)
            self.assertEqual(ks_brain.calls, 0)

            # 8) ask_json exposes real failure reason (never empty ''), and _run_goal keeps Turn 1 text-only + falls back from image timeout
            b_err = AeroBrain(env_path=Path(tmp) / "no.env", config_path=Path(tmp) / "no.json", environ={}, mode="ollama")
            with mock.patch.object(b_err, "_call_ollama", return_value=BrainReply(False, "", "ollama", "qwen3.5:2b", "timed out")):
                obj_err, err_str = b_err.ask_json("hi")
            self.assertIsNone(obj_err)
            self.assertIn("timed out", err_str)

            seen_imgs: list[bool] = []

            class _VisionTimeoutBrain:
                def ask_json(self, prompt, **kwargs):
                    has_img = kwargs.get("image_png") is not None
                    seen_imgs.append(has_img)
                    if has_img:
                        return None, "timed out"
                    return {"action": "done", "text": "Recovered via Groq text-only."}, "groq:qwen/qwen3.8-27b"

            ex_rec = WindowsExecutor(overlay=None, killswitch=KillSwitch(), brain=_VisionTimeoutBrain(), memory=mem)  # type: ignore[arg-type]
            with (
                mock.patch("local_agent.executor.get_screen_context", return_value=("New tab - Google Chrome", [])),
                mock.patch("local_agent.executor.capture_screen_frame", return_value=None),
                mock.patch("local_agent.executor.get_foreground_rect", return_value=None),
                mock.patch("local_agent.executor.read_screen_text", return_value=("New tab - Google Chrome", "New Tab")),
                mock.patch("local_agent.executor.frame_mad", return_value=None),
                mock.patch("local_agent.executor._foreground_info", return_value=(1, "New tab - Google Chrome")),
                mock.patch("local_agent.executor.capture_screen_png", return_value=b"PNG") as png_m,
                mock.patch.object(ex_rec, "_pulse_here"),
            ):
                rec_res = ex_rec.run_one(Intent("goal_task", target="open LinkedIn jobs", args={"max_turns": 4}))
            # Bare LLM "done" with 0 actions executed must NOT be reported as verified success.
            self.assertFalse(rec_res.ok)
            self.assertEqual(rec_res.action_taken, "goal_done_unverified")
            self.assertEqual(seen_imgs, [False])
            png_m.assert_not_called()

            # 9) "open welcome to Daemon School" plays local media match when folder exists
            vid_dir = Path(tmp) / "vid"
            vid_dir.mkdir()
            ep_file = vid_dir / "[Toonworld4all] Welcome to Demon School! Iruma-kun S03E01.mkv"
            ep_file.write_bytes(b"")
            with mock.patch.object(self.index, "resolve_media", return_value=str(ep_file)):
                m_play = router.route("Now open welcome to Daemon School.")
            self.assertEqual(len(m_play), 1)
            self.assertEqual(m_play[0].kind, "play_media")
            self.assertEqual(m_play[0].target, str(ep_file))

    def test_isolation_and_utterance_jsonl_logging(self) -> None:
        # 1) Default MemoryStore / Router / Executor / MCP never point at real ~/.aero/memory.sqlite during tests
        real_mem = self._real_memory_path
        before_stat = (real_mem.stat().st_mtime_ns, real_mem.stat().st_size) if real_mem.exists() else None
        self.assertNotEqual(MemoryStore().path, real_mem)
        self.assertNotEqual(IntentRouter().memory.path, real_mem)
        self.assertNotEqual(WindowsExecutor(overlay=None, killswitch=KillSwitch()).memory.path, real_mem)
        self.assertNotEqual(_mcp_server._get_router().memory.path, real_mem)

        with tempfile.TemporaryDirectory() as tmp:
            t_root = Path(tmp)
            iso_mem = MemoryStore(path=t_root / "iso_mem.sqlite")
            iso_log = t_root / "utterances.jsonl"
            iso_brain = AeroBrain(env_path=t_root / ".env", config_path=t_root / "brain.json", environ={}, mode="ollama")
            iso_router = IntentRouter(self.index, brain=iso_brain, memory=iso_mem)

            # 2) _run_text logs dry_run, ok, not_understood, exec_failed, and masks secrets cleanly
            with (
                mock.patch("local_agent.runner.get_foreground_title", return_value="PowerShell"),
                mock.patch("local_agent.runner.UserInputMonitor") as mon_cls,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                mon_cls.return_value.start.return_value = mon_cls.return_value
                rc_dry = asyncio.run(
                    _run_text("open notepad", dry_run=True, use_overlay=False, router=iso_router, use_llm=False, utterance_log=iso_log)
                )
                rc_nu = asyncio.run(
                    _run_text("zzxqzv unknown", dry_run=False, use_overlay=False, router=iso_router, use_llm=False, utterance_log=iso_log)
                )
                rc_ok = asyncio.run(
                    _run_text("what time is it", dry_run=False, use_overlay=False, router=iso_router, utterance_log=iso_log)
                )
                rc_key = asyncio.run(
                    _run_text(
                        "set key groq gsk_SecretShouldNeverBeLogged123456",
                        dry_run=False,
                        use_overlay=False,
                        router=iso_router,
                        use_llm=False,
                        utterance_log=iso_log,
                    )
                )
            self.assertEqual((rc_dry, rc_nu, rc_ok, rc_key), (0, 1, 0, 0))

            # 3) _run_voice logs active voice utterances (unclear, confirm_blocked, ok) without leaking secrets
            q: asyncio.Queue[tuple[bytes, int] | None] = asyncio.Queue()

            async def _v_stream():
                while True:
                    item = await q.get()
                    if item is None:
                        return
                    yield item

            stt = _SequenceSTT(["check time", "shutdown pc", "exit voice"])

            class _QuietExec:
                def __init__(self, ov) -> None:
                    self.killswitch = KillSwitch()
                    self.overlay = ov
                    self.scheduler = None

                def run_all(self, intents, **kwargs):
                    it = intents[-1]
                    act = it.target if it.kind == "control" else it.kind
                    return [ExecutionResult(True, f"ran {it.target}", verified=True, action_taken=act)]

            async def _voice_log_case() -> None:
                overlay = _FakeOverlay()

                async def _feed() -> None:
                    for idx in range(3):
                        prev_len = len(overlay.statuses)
                        for c in _chunk_pcm(_tone_pcm16(0.45, dbfs=-46.0) + _silence_pcm16(0.55)):
                            await q.put((c, 16000))
                        while stt.calls < idx + 1:
                            await asyncio.sleep(0.01)
                        if idx < 2:
                            while not (len(overlay.statuses) > prev_len and overlay.statuses[-1][0] == "Listening..."):
                                await asyncio.sleep(0.01)
                    await q.put(None)

                feeder = asyncio.create_task(_feed())
                with (
                    mock.patch("local_agent.runner.get_foreground_title", return_value="Chrome"),
                    mock.patch("local_agent.runner.UserInputMonitor") as mon_cls,
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    mon_cls.return_value.start.return_value = mon_cls.return_value
                    rc_v = await _run_voice(
                        use_overlay=False,
                        audio_source=_v_stream(),
                        stt=stt,
                        router=iso_router,
                        executor=_QuietExec(overlay),  # type: ignore[arg-type]
                        overlay=overlay,  # type: ignore[arg-type]
                        use_llm=False,
                        use_tts=False,
                        utterance_log=iso_log,
                    )
                await feeder
                self.assertEqual(rc_v, 0)

            asyncio.run(_voice_log_case())

            lines = [json.loads(ln) for ln in iso_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
            statuses = [r["status"] for r in lines]
            self.assertEqual(statuses, ["dry_run", "not_understood", "ok", "ok", "ok", "confirm_blocked", "exit"])
            raw_dump = iso_log.read_text(encoding="utf-8")
            self.assertNotIn("gsk_SecretShouldNeverBeLogged123456", raw_dump)
            self.assertEqual(lines[0]["routed"][0]["kind"], "open_app")
            self.assertEqual(lines[4]["source"], "voice")
            self.assertEqual(lines[5]["status"], "confirm_blocked")

        # 4) Verify real memory.sqlite on disk had zero modifications
        after_stat = (real_mem.stat().st_mtime_ns, real_mem.stat().st_size) if real_mem.exists() else None
        self.assertEqual(before_stat, after_stat)

    def test_phase2_stability_and_guardrails(self) -> None:
        from local_agent.runner import ensure_local_servers, warm_ollama_async
        from local_agent.scheduler import ScheduleManager

        with tempfile.TemporaryDirectory() as tmp:
            t_root = Path(tmp)

            # 2.1) Skip warm_ollama_async when cloud key active; enforce keep_alive=5m and num_ctx=2048 offline
            cloud_brain = AeroBrain(
                env_path=t_root / ".env",
                config_path=t_root / "brain.json",
                environ={"GROQ_API_KEY": "gsk_test_cloud_key_123456"},
                mode="auto",
            )
            local_brain = AeroBrain(
                env_path=t_root / ".env2",
                config_path=t_root / "brain2.json",
                environ={},
                mode="ollama",
            )
            self.assertTrue(cloud_brain.has_active_cloud_key())
            self.assertFalse(local_brain.has_active_cloud_key())

            with mock.patch("local_agent.runner.threading.Thread") as th_mock:
                warm_ollama_async(brain=cloud_brain)
                th_mock.assert_not_called()

            sent_payloads: list[dict] = []

            class _FakeResp:
                def __enter__(self):
                    return self

                def __exit__(self, *a):
                    return False

                def read(self):
                    return b'{"message":{"content":"{\\"tool\\":\\"none\\"}"}}'

            def _cap_urlopen(req, timeout=0):
                sent_payloads.append(json.loads(req.data.decode("utf-8")))
                return _FakeResp()

            with (
                mock.patch("local_agent.runner.urllib.request.urlopen", side_effect=_cap_urlopen),
                mock.patch("local_agent.runner.threading.Thread", side_effect=lambda target, **kw: mock.Mock(start=target)),
            ):
                warm_ollama_async(brain=local_brain)
            self.assertEqual(sent_payloads[-1]["keep_alive"], "5m")
            self.assertEqual(sent_payloads[-1]["options"]["num_ctx"], 2048)

            ollama_bodies: list[dict] = []
            with mock.patch(
                "local_agent.brain._http_post_json",
                side_effect=lambda u, h, p, **kw: (ollama_bodies.append(p), (200, {"message": {"content": "ok"}}, ""))[1],
            ):
                rep = local_brain._call_ollama("hello", cfg=local_brain.load_config())
            self.assertTrue(rep.ok)
            self.assertEqual(ollama_bodies[-1]["keep_alive"], "5m")
            self.assertEqual(ollama_bodies[-1]["options"]["num_ctx"], 2048)

            # 2.2) ensure_local_servers launches Whisper with -t 4 and multilingual model when stt_language=""
            fake_home = t_root / "home"
            w_exe = fake_home / "whisper.cpp" / "Release" / "whisper-server.exe"
            w_mod_multi = fake_home / "whisper.cpp" / "models" / "ggml-small-q5_1.bin"
            w_exe.parent.mkdir(parents=True)
            w_mod_multi.parent.mkdir(parents=True)
            w_exe.write_bytes(b"")
            w_mod_multi.write_bytes(b"")
            cfg_stub = mock.Mock(stt_language="")
            from local_agent.resources import ResourceSnapshot

            popen_calls: list[list[str]] = []
            with (
                mock.patch("local_agent.runner.load_config", return_value=cfg_stub),
                mock.patch("local_agent.runner._probe_http", side_effect=[False, True, True]),
                mock.patch(
                    "local_agent.resources.get_resource_snapshot",
                    return_value=ResourceSnapshot(16000, 6000, 62.5, 4000, 4096, 3000, 1.0),
                ),
                mock.patch("local_agent.resources.preflight_local_server", return_value=(True, "ok", {})),
                mock.patch("local_agent.runner.subprocess.Popen", side_effect=lambda cmd, **kw: popen_calls.append(cmd)),
            ):
                ensure_local_servers(aero_home=fake_home, wait_s=1.0)
            self.assertEqual(len(popen_calls), 1)
            self.assertIn("-t", popen_calls[0])
            self.assertEqual(popen_calls[0][popen_calls[0].index("-t") + 1], "4")
            self.assertIn(str(w_mod_multi), popen_calls[0])

            # 2.3) _ollama_classify receives built prompt (UIA + memory + history) and real reply_lang + num_ctx=2048
            r_off = IntentRouter(self.index, brain=local_brain, memory=self.memory)
            r_off.memory.remember_fact("editor", "VS Code")
            r_off.remember("open notepad", "Opened Notepad")
            off_bodies: list[dict] = []

            def _cap_ollama(req, timeout=0):
                off_bodies.append(json.loads(req.data.decode("utf-8")))
                return _FakeResp()

            with (
                mock.patch("local_agent.router.get_screen_context", return_value=("WhatsApp", ["Send (Button)"])),
                mock.patch("local_agent.router.urllib.request.urlopen", side_effect=_cap_ollama),
            ):
                r_off.route_with_llm("mera kaam batao yaar")
            self.assertTrue(off_bodies)
            self.assertEqual(off_bodies[-1]["keep_alive"], "5m")
            self.assertEqual(off_bodies[-1]["options"]["num_ctx"], 2048)
            sys_msg = off_bodies[-1]["messages"][0]["content"]
            usr_msg = off_bodies[-1]["messages"][1]["content"]
            self.assertIn("Hinglish", sys_msg)
            self.assertIn("Active window: WhatsApp", usr_msg)
            self.assertIn("Send (Button)", usr_msg)
            self.assertIn("editor=VS Code", usr_msg)
            self.assertIn("Reply language: hinglish", usr_msg)

        # 2.4a) goal_task open_url allows only http/https; unindexed app_name rejected
        ex = WindowsExecutor(overlay=_FakeOverlay(), killswitch=KillSwitch(), brain=self.brain, memory=self.memory)
        parent = Intent("goal_task", target="test goal")
        for bad_url in ("file:///C:/Windows/win.ini", "javascript://alert(1)", "ftp://example.com/a", "data:text/html,hi"):
            with mock.patch.object(ex, "run_one") as run_mock:
                kind, res = ex._goal_exec_step({"action": "open_url", "target": bad_url}, parent)
            self.assertEqual(kind, "step")
            self.assertFalse(res.ok, bad_url)
            self.assertIn("non-http(s)", res.message)
            run_mock.assert_not_called()
        with mock.patch.object(ex, "run_one", return_value=ExecutionResult(True, "ok")) as run_ok:
            _, ok_url = ex._goal_exec_step({"action": "open_url", "target": "https://example.com"}, parent)
        self.assertTrue(ok_url.ok)
        run_ok.assert_called_once()

        with mock.patch.object(self.index, "resolve_app", return_value=None):
            ex._app_index = self.index
            self.assertIsNone(ex._goal_resolve_app("definitely_not_indexed_xyz"))

        # 2.4b) _GOAL_IRREVERSIBLE_RE pauses click_target on Send/Delete/Pay/Submit/Publish/bhejo/hatao
        for risky_label in ("Send", "Delete", "Pay ₹500", "Submit", "Publish", "bhejo", "hatao"):
            with mock.patch.object(ex, "_click_target") as clk_mock:
                st, r_res = ex._goal_exec_step({"action": "click_target", "target": risky_label}, parent)
            self.assertEqual(st, "ask_user", risky_label)
            self.assertEqual(r_res.action_taken, "goal_confirm", risky_label)
            clk_mock.assert_not_called()

        # 2.4c) scheduler.create_daily_task blocks goal_task, send_message, hotkey, click_target, and shell metachars; avoids cmd /c
        sched = ScheduleManager()
        for bad_cmd in (
            "goal open chrome and check mail",
            "message rahul hello",
            "press ctrl+t",
            "click Submit",
            "open notepad & calc",
            "open notepad | more",
            "open notepad %TEMP%",
        ):
            with mock.patch("local_agent.scheduler.subprocess.run") as sub_mock:
                ok_s, _ = sched.create_daily_task("09:00", bad_cmd)
            self.assertFalse(ok_s, bad_cmd)
            sub_mock.assert_not_called()

        sch_cmds: list[list[str]] = []
        ok_proc = mock.Mock(returncode=0, stdout="", stderr="")
        with mock.patch("local_agent.scheduler.subprocess.run", side_effect=lambda cmd, **kw: (sch_cmds.append(cmd), ok_proc)[1]):
            ok_good, _ = sched.create_daily_task("09:00", "open notepad")
        self.assertTrue(ok_good)
        tr_val = sch_cmds[0][sch_cmds[0].index("/TR") + 1]
        self.assertNotIn("cmd /c", tr_val.lower())
        self.assertIn("runner.py", tr_val)

        # 2.4d) mcp_server attaches UserInputMonitor and refuses desktop_schedule("daily", ...)
        with mock.patch("local_agent.mcp_server.UserInputMonitor") as mon_cls:
            mon_cls.return_value.start.return_value = mon_cls.return_value
            _mcp_server._get_executor()
            mon_cls.assert_called_once()
            mon_cls.return_value.start.assert_called_once()
            daily_ref = _mcp_server.desktop_schedule("daily", "09:00", "open notepad")
        self.assertIn("Refused over MCP (-32001)", daily_ref)

    def test_phase3_real_usage_regressions(self) -> None:
        # 3.1) YouTube Hinglish greedy parse -> goal_task (NOT search_query URL) in both route() and route_with_llm()
        with tempfile.TemporaryDirectory() as tmp:
            t_root = Path(tmp)
            fake_chrome = str(t_root / "chrome.exe")
            Path(fake_chrome).write_bytes(b"")
            ls_path = t_root / "Local State"
            ls_path.write_text(
                json.dumps({"profile": {"info_cache": {"Default": {"name": "Personal"}, "Profile 1": {"name": "Work"}}}}),
                encoding="utf-8",
            )
            orig_resolve_prof = self.index.resolve_chrome_profile
            with (
                mock.patch.dict(
                    self.index.entries,
                    {
                        **self.index.entries,
                        "chrome": self.index.entries["notepad"].__class__("Google Chrome", fake_chrome, "start_menu"),
                        "antigravity": self.index.entries["notepad"].__class__("Antigravity", r"C:\Apps\Antigravity.exe", "start_menu"),
                        "camera": self.index.entries["notepad"].__class__("Camera", r"shell:AppsFolder\Microsoft.WindowsCamera_8wekyb3d8bbwe!App", "start_apps"),
                    },
                ),
                mock.patch.object(self.index, "resolve_chrome_profile", side_effect=lambda q: orig_resolve_prof(q, local_state_path=ls_path)),
            ):
                yt_full = self.router.route(
                    "chrome open kar ke work profile khol kar youtube par pehle video par click karo"
                )
                yt_short = self.router.route("youtube par pehle video par click karo")
            self.assertGreaterEqual(len(yt_full), 2)
            self.assertEqual(yt_full[0].kind, "open_url")
            self.assertEqual(yt_full[0].target, "https://www.youtube.com")
            self.assertNotIn("search_query", yt_full[0].target)
            self.assertEqual(yt_full[0].args.get("profile_dir"), "Profile 1")
            self.assertEqual(yt_full[-1].kind, "goal_task")
            self.assertIn("pehle video", yt_full[-1].target.lower())

            self.assertGreaterEqual(len(yt_short), 2)
            self.assertEqual(yt_short[0].kind, "open_url")
            self.assertEqual(yt_short[0].target, "https://www.youtube.com")
            self.assertEqual(yt_short[-1].kind, "goal_task")
            self.assertIn("pehle video", yt_short[-1].target.lower())

        # 3.2) Tail-drop regression: strip filler ("Okay, and now"), run open_app -> wait foreground -> screen_qa
        anti_chain = self.router.route("Okay, and now open my anti-gravity and check why auto-crash")
        self.assertEqual([i.kind for i in anti_chain], ["open_app", "wait_ms", "screen_qa"])
        self.assertIn("antigravity", anti_chain[0].target.lower())
        self.assertIn("auto-crash", anti_chain[2].args["prompt"].lower())

        ex = WindowsExecutor(overlay=_FakeOverlay(), killswitch=KillSwitch(), brain=self.brain, memory=self.memory)
        order: list[str] = []
        with (
            mock.patch.object(ex, "_open_app", side_effect=lambda it: (order.append("open_app"), ExecutionResult(True, "Opened Antigravity", verified=True, action_taken="open_app"))[1]),
            mock.patch.object(ex, "_wait_foreground_for", side_effect=lambda tgt, **kw: (order.append(f"wait_fg:{tgt}"), True)[1]),
            mock.patch.object(ex, "_screen_qa", side_effect=lambda it, **kw: (order.append("screen_qa"), ExecutionResult(True, "Found crash cause", verified=True, action_taken="screen_qa"))[1]),
            mock.patch("time.sleep"),
        ):
            r_anti = ex.run_all(anti_chain)
        self.assertTrue(all(r.ok for r in r_anti))
        self.assertEqual(order[0], "open_app")
        self.assertTrue(order[1].startswith("wait_fg:"))
        self.assertEqual(order[-1], "screen_qa")

        # 3.3) WhatsApp UIA search box + chat header verification before drafting or confirming
        with tempfile.TemporaryDirectory() as tmp:
            empty_contacts = Path(tmp) / "contacts.json"
            empty_contacts.write_text("{}", encoding="utf-8")
            with (
                mock.patch("local_agent.app_index._CONTACTS_PATH", empty_contacts),
                mock.patch("local_agent.executor._foreground_info", return_value=(1001, "WhatsApp")),
                mock.patch("local_agent.executor._foreground_anchor", return_value=(500, 300)),
                mock.patch("local_agent.executor.uia_act", return_value=(True, 150, 90, "Search or start a new chat")) as uia_mock,
                mock.patch("local_agent.executor.get_screen_context", return_value=("WhatsApp", ["Random Group (Text)", "Type a message (Edit)"])),
                mock.patch("local_agent.executor.read_screen_text", return_value=("WhatsApp", "Random Group\nhello")),
                mock.patch("time.sleep"),
                mock.patch.object(ex, "_press_combo", return_value=ExecutionResult(True, "ok")),
                mock.patch.object(ex, "_post_safe", return_value=None) as post_mock,
            ):
                bad_res = ex.run_one(Intent("send_message", target="Himanshu", args={"text": "Hi buddy", "channel": "whatsapp"}))
        self.assertFalse(bad_res.ok)
        self.assertEqual(bad_res.action_taken, "send_abort")
        uia_mock.assert_called_once_with("Search or start a new chat", action="value", value="Himanshu", timeout_s=1.5)
        post_mock.assert_not_called()

        with tempfile.TemporaryDirectory() as tmp:
            empty_contacts = Path(tmp) / "contacts.json"
            empty_contacts.write_text("{}", encoding="utf-8")
            with (
                mock.patch("local_agent.app_index._CONTACTS_PATH", empty_contacts),
                mock.patch("local_agent.executor._foreground_info", return_value=(1001, "WhatsApp")),
                mock.patch("local_agent.executor._foreground_anchor", return_value=(500, 300)),
                mock.patch("local_agent.executor.uia_act", return_value=(True, 150, 90, "Search or start a new chat")),
                mock.patch("local_agent.executor.get_screen_context", return_value=("WhatsApp", ["Himanshu (Text)", "Type a message (Edit)"])),
                mock.patch("time.sleep"),
                mock.patch.object(ex, "_press_combo", return_value=ExecutionResult(True, "ok")),
                mock.patch.object(ex, "_post_safe", return_value=None) as post_ok,
            ):
                ok_res = ex.run_one(Intent("send_message", target="Himanshu", args={"text": "Hi buddy", "channel": "whatsapp"}))
        self.assertTrue(ok_res.ok)
        self.assertEqual(ok_res.action_taken, "await_send_confirm")
        post_ok.assert_called_once()

    def test_phase4_llm_first_schema_fuzzy_aliases_and_regression_suite(self) -> None:
        from local_agent.router import validate_llm_plan

        # 1) Schema validator accepts new {steps:[{action,params}]} + legacy {tool,arg,extra} and rejects invalid shapes
        ok_new, steps_new = validate_llm_plan({
            "steps": [
                {"action": "open_app", "params": {"app": "chrome", "profile": "Himanshu"}},
                {"action": "send_message", "params": {"to": "Rahul", "text": "Hi buddy"}},
            ]
        })
        self.assertTrue(ok_new)
        self.assertEqual(steps_new, [
            {"tool": "open_app", "arg": "chrome", "extra": "Himanshu"},
            {"tool": "send_message", "arg": "Rahul", "extra": "Hi buddy"},
        ])
        ok_leg, steps_leg = validate_llm_plan({"tool": "volume", "arg": "60%", "extra": ""})
        self.assertTrue(ok_leg)
        self.assertEqual(steps_leg, [{"tool": "volume", "arg": "60%", "extra": ""}])

        for bad_plan in (
            None,
            "not a dict",
            {"steps": []},
            {"steps": "bad"},
            {"steps": [{"action": "unknown_tool", "params": {}}]},
            {"steps": [{"action": "open_app", "params": "not-a-dict"}]},
            {"steps": [{"action": "send_message", "params": {"to": "contact", "text": "hi"}}]},
            {"steps": [{"action": "send_message", "params": {"to": "Rahul"}}]},
            {"steps": [{"action": "hotkey", "params": {"combo": "option+f4"}}]},
            {"steps": [{"action": "volume", "params": {"level": "superloud"}}]},
            {"steps": [{"action": "answer", "params": {"text": "concise"}}]},
            {"tool": "none", "arg": "", "extra": ""},
        ):
            bad_ok, _ = validate_llm_plan(bad_plan)
            self.assertFalse(bad_ok, bad_plan)

        # 2) LLM-first routing: exact short fast-path skips LLM; complex commands hit LLM; invalid JSON falls back to regex router
        class _SpyBrain:
            def __init__(self, payload):
                self.payload = payload
                self.calls = 0

            def ask_json(self, prompt, **kwargs):
                self.calls += 1
                return self.payload, "spy"

        spy_fast = _SpyBrain({"steps": [{"action": "answer", "params": {"text": "should not be called"}}]})
        r_fast = IntentRouter(self.index, brain=spy_fast, memory=self.memory)  # type: ignore[arg-type]
        self.assertEqual(r_fast.route_with_llm("volume 60%")[0].kind, "volume")
        self.assertEqual(r_fast.route_with_llm("open chrome")[0].kind, "open_app")
        self.assertEqual(r_fast.route_with_llm("pause")[0].kind, "media_key")
        self.assertEqual(spy_fast.calls, 0)

        spy_plan = _SpyBrain({
            "steps": [
                {"action": "open_app", "params": {"app": "notepad"}},
                {"action": "type_text", "params": {"text": "hello aero"}},
            ]
        })
        r_plan = IntentRouter(self.index, brain=spy_plan, memory=self.memory)  # type: ignore[arg-type]
        llm_res = r_plan.route_with_llm("can you open notepad and write hello aero please")
        self.assertEqual(spy_plan.calls, 1)
        self.assertEqual([i.kind for i in llm_res], ["open_app", "wait_ms", "type_text"])

        spy_bad = _SpyBrain({"steps": [{"action": "bogus_op", "params": {}}]})
        r_fb = IntentRouter(self.index, brain=spy_bad, memory=self.memory)  # type: ignore[arg-type]
        fb_res = r_fb.route_with_llm("Okay, and now open my anti-gravity and check why auto-crash.")
        self.assertEqual(spy_bad.calls, 1)
        self.assertEqual([i.kind for i in fb_res], ["open_app", "wait_ms", "screen_qa"])

        # "write code" / "can you write code" must not literally type "code"
        self.assertEqual(self.router.route("write code"), [])
        self.assertEqual(self.router.route("can you write code"), [])

        # 3) Fuzzy compact app matching ("anti gravity" -> Antigravity, "what sapp" -> WhatsApp)
        idx_fake = AppIndex.__new__(AppIndex)
        app_cls = self.index.entries["notepad"].__class__
        idx_fake.entries = {
            "antigravity": app_cls("Antigravity", r"C:\Apps\Antigravity.exe", "start_menu"),
            "whatsapp": app_cls("WhatsApp", "whatsapp:", "builtin"),
            "powerpoint": app_cls("PowerPoint", r"C:\Apps\POWERPNT.EXE", "start_menu"),
        }
        self.assertEqual(idx_fake.resolve_app("anti gravity").name, "Antigravity")
        self.assertEqual(idx_fake.resolve_app("what sapp").name, "WhatsApp")
        self.assertEqual(idx_fake.resolve_app("power point").name, "PowerPoint")
        self.assertEqual(idx_fake.resolve_app("antigrvty").name, "Antigravity")

        # 4) ContactStore Hinglish alias support (backward compatible with plain string entries)
        with tempfile.TemporaryDirectory() as tmp:
            cs = ContactStore(Path(tmp) / "contacts.json")
            cs.save_contact("Rahul", "919876543210", aliases=["rahul bhai", "rahl"])
            cs.save_contact("Akash", "919111222333")
            ok_al, _ = cs.add_alias("Akash", "aakash")
            self.assertTrue(ok_al)
            self.assertEqual(cs.load(), {"rahul": "919876543210", "akash": "919111222333"})
            self.assertEqual(cs.resolve("rahl"), ("rahul", "919876543210"))
            self.assertEqual(cs.resolve("rahul bhai"), ("rahul", "919876543210"))
            self.assertEqual(cs.resolve("rahulbhai"), ("rahul", "919876543210"))
            self.assertEqual(cs.resolve("aakash"), ("akash", "919111222333"))

        # 5) 100+ real Hinglish/Hindi regression phrases suite
        reg_path = Path(__file__).resolve().parent / "hinglish_regression.json"
        cases = json.loads(reg_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(cases), 100)

        with tempfile.TemporaryDirectory() as tmp:
            t_root = Path(tmp)
            fake_chrome = str(t_root / "chrome.exe")
            Path(fake_chrome).write_bytes(b"")
            ls_path = t_root / "Local State"
            ls_path.write_text(
                json.dumps({"profile": {"info_cache": {"Default": {"name": "Personal"}, "Profile 1": {"name": "Work"}}}}),
                encoding="utf-8",
            )
            orig_resolve_prof = self.index.resolve_chrome_profile
            with (
                mock.patch.dict(
                    self.index.entries,
                    {
                        **self.index.entries,
                        "chrome": self.index.entries["notepad"].__class__("Google Chrome", fake_chrome, "start_menu"),
                        "antigravity": self.index.entries["notepad"].__class__("Antigravity", r"C:\Apps\Antigravity.exe", "start_menu"),
                        "camera": self.index.entries["notepad"].__class__("Camera", r"shell:AppsFolder\Microsoft.WindowsCamera_8wekyb3d8bbwe!App", "start_apps"),
                    },
                ),
                mock.patch.object(self.index, "resolve_chrome_profile", side_effect=lambda q: orig_resolve_prof(q, local_state_path=ls_path)),
            ):
                for case in cases:
                    phrase = case["phrase"]
                    if case.get("via_llm_fallback"):
                        r_off = IntentRouter(self.index, brain=_SpyBrain(None), memory=self.memory)  # type: ignore[arg-type]
                        got = r_off.route_with_llm(phrase)
                    else:
                        got = self.router.route(phrase)
                    if case.get("allow_empty"):
                        self.assertEqual(got, [], f"expected empty for {phrase!r}")
                        continue
                    self.assertEqual([i.kind for i in got], case["expect_kinds"], f"phrase={phrase!r} got={got}")
                    if "profile_dir" in case:
                        self.assertEqual(got[0].args.get("profile_dir"), case["profile_dir"], f"phrase={phrase!r}")
                    if "not_url_substr" in case:
                        self.assertNotIn(case["not_url_substr"], got[0].target, f"phrase={phrase!r}")
                    if "target_substr" in case:
                        self.assertIn(case["target_substr"].lower(), got[0].target.lower(), f"phrase={phrase!r} target={got[0].target!r}")
                    if case.get("confirm"):
                        self.assertTrue(any(i.confirm for i in got), f"expected confirm=True for {phrase!r}")

    def test_quick_fix_write_guard_exit_aliases_and_mic_picker(self) -> None:
        from local_agent.mic_config import (
            list_input_devices,
            load_preferred_mic,
            resolve_input_device,
            save_preferred_mic,
        )

        # 1) "can you write code" / "write email" never trigger literal typing (even if LLM emits type_text)
        self.assertEqual(self.router.route("can you write code"), [])
        self.assertEqual(self.router.route("write code"), [])
        self.assertEqual(self.router.route("write sql"), [])
        self.assertEqual(self.router.route("write \"code\"")[0].kind, "type_text")
        with mock.patch.object(self.brain, "ask_json", return_value=({"tool": "type_text", "arg": "code", "extra": ""}, "groq:stub")):
            self.assertEqual(self.router.route_with_llm("can you write code"), [])

        # 2) Whisper English/Hindi exit typos route to exit_voice and NEVER launch Aero app
        for phrase in ("Egjut Aero.", "egjit aero", "एक जिट एरो.", "exit aero", "aero band karo"):
            res = self.router.route(phrase)
            self.assertEqual(len(res), 1, phrase)
            self.assertEqual(res[0].kind, "control", phrase)
            self.assertEqual(res[0].target, "exit_voice", phrase)

        # 3) Mic config routing & device resolution (prefers MME over WASAPI for 16 kHz stability)
        fake_devs = [
            {"index": 1, "name": "Microphone Array (Intel® Smart ", "host": "MME", "rate": 44100, "channels": 4},
            {"index": 2, "name": "Headset (realme Buds Air7)", "host": "MME", "rate": 44100, "channels": 1},
            {"index": 17, "name": "Headset (realme Buds Air7)", "host": "Windows WASAPI", "rate": 16000, "channels": 1},
            {"index": 18, "name": "Microphone Array (Intel® Smart Sound)", "host": "Windows WASAPI", "rate": 48000, "channels": 2},
            {"index": 20, "name": "Stereo Mix (Realtek)", "host": "Windows WDM-KS", "rate": 48000, "channels": 2},
        ]
        deduped = list_input_devices(devices=fake_devs)
        self.assertEqual([d["index"] for d in deduped], [1, 2])
        self.assertEqual(resolve_input_device("earbud", devices=fake_devs)[0], 2)
        self.assertEqual(resolve_input_device("realme", devices=fake_devs)[0], 2)
        self.assertEqual(resolve_input_device("laptop", devices=fake_devs)[0], 1)
        self.assertEqual(resolve_input_device("17", devices=fake_devs)[0], 17)

        # 4) Router mic commands never collide with AI brain switching ("use groq", "use ollama")
        self.assertEqual(self.router.route("list mics")[0].kind, "mic_config")
        self.assertEqual(self.router.route("which microphone are you using")[0].target, "status")
        set_eb = self.router.route("use earbud mic")[0]
        self.assertEqual((set_eb.kind, set_eb.target, set_eb.args["device"]), ("mic_config", "set", "earbud"))
        self.assertEqual(self.router.route("use default mic")[0].target, "reset")
        self.assertEqual(self.router.route("use groq")[0].kind, "brain_config")
        self.assertEqual(self.router.route("use ollama")[0].kind, "brain_config")

        # 5) Persist & execute via executor with isolated temp mic.json
        with tempfile.TemporaryDirectory() as tmp:
            mic_p = Path(tmp) / "mic.json"
            ex = WindowsExecutor(overlay=None, killswitch=KillSwitch(), memory=self.memory)
            with (
                mock.patch("local_agent.mic_config.DEFAULT_MIC_CONFIG_PATH", mic_p),
                mock.patch("local_agent.mic_config._query_raw_inputs", return_value=fake_devs),
            ):
                r_set = ex.run_one(set_eb, reply_lang="hinglish")
                self.assertTrue(r_set.ok)
                self.assertEqual(r_set.action_taken, "mic_changed")
                self.assertIn("realme Buds Air7", load_preferred_mic(mic_p))
                save_preferred_mic("default", mic_p)
                self.assertEqual(load_preferred_mic(mic_p), "")

    def test_phase5_pack_b_voice_brain_volume_profiles_and_speaker(self) -> None:
        from local_agent.brain import _get_http_client, _http_post_raw, close_http_client
        from local_agent.speaker import Speaker

        # 5.1) Standby uses local Whisper ONLY pre-wake, switches to HybridSTT after wake phrase
        class _SpyFallbackSTT:
            def __init__(self) -> None:
                self.calls = 0

            async def transcribe(self, pcm: bytes, rate: int) -> str:
                self.calls += 1
                return "local wake text"

        async def _check_hybrid_local_only() -> tuple[str, int]:
            with tempfile.TemporaryDirectory() as tmp:
                env = {
                    "GROQ_API_KEY": "gsk_" + "DummyPhase5GroqKey123456",
                    "GEMINI_API_KEY": "AIza" + "DummyPhase5GeminiKey1234567",
                }
                b = AeroBrain(env_path=Path(tmp) / ".env", config_path=Path(tmp) / "brain.json", environ=env, mode="auto")
                fb = _SpyFallbackSTT()
                hstt = HybridSTT(b, fb)  # type: ignore[arg-type]
                with (
                    mock.patch.object(b, "transcribe_audio_groq") as g_mock,
                    mock.patch.object(b, "transcribe_audio") as gem_mock,
                ):
                    txt = await hstt.transcribe(b"\x00\x00" * 800, 16000, local_only=True)
                g_mock.assert_not_called()
                gem_mock.assert_not_called()
                return txt, fb.calls

        lo_txt, lo_calls = asyncio.run(_check_hybrid_local_only())
        self.assertEqual((lo_txt, lo_calls), ("local wake text", 1))

        class _FlagSTT:
            def __init__(self, phrases: list[str]) -> None:
                self._phrases = list(phrases)
                self.flags: list[bool] = []
                self.calls = 0

            async def transcribe(self, pcm: bytes, rate: int, *, local_only: bool = False) -> str:
                self.flags.append(bool(local_only))
                out = self._phrases[self.calls]
                self.calls += 1
                return out

        async def _check_standby_local_only_and_confirm() -> tuple[list[bool], list[tuple[str, bool]], list[str]]:
            overlay = _FakeOverlay()
            ks = KillSwitch()
            executed: list[tuple[str, bool]] = []
            spoken: list[str] = []
            q: asyncio.Queue[tuple[bytes, int] | None] = asyncio.Queue()

            class _StandbyExec:
                def __init__(self) -> None:
                    self.overlay = overlay
                    self.killswitch = ks

                def run_all(self, intents, reply_lang="en"):
                    for it in intents:
                        executed.append((f"{it.kind}:{it.target}", bool(it.confirm)))
                    it = intents[-1]
                    act = it.target if it.kind == "control" else it.kind
                    return [ExecutionResult(True, f"ran {it.target}", verified=True, action_taken=act)]

            class _SpySpeaker:
                enabled = True

                def start(self) -> None:
                    pass

                def stop(self) -> None:
                    pass

                def cancel(self) -> None:
                    pass

                def say_sync(self, text: str, clean: bool = True, lang: str = "auto") -> bool:
                    spoken.append(text)
                    return True

            async def _stream():
                while True:
                    item = await q.get()
                    if item is None:
                        return
                    yield item

            # Sequence covers 5.1 (pre-wake local_only=True, post-wake local_only=False)
            # AND 5.5 (spoken Yes/No confirm gate for confirm=True commands in standby mode).
            steps = [
                ("random background chat", "Standby: Hey Aero"),
                ("Hey Aero", "Listening..."),
                ("open notepad", "Listening..."),
                ("shutdown pc", "Confirm? Say Yes/No"),
                ("yes", "Listening..."),
                ("shutdown pc", "Confirm? Say Yes/No"),
                ("no", "Listening..."),
                ("exit voice", None),
            ]
            stt = _FlagSTT([s[0] for s in steps])

            async def _feed() -> None:
                for idx, (_, wait_st) in enumerate(steps, 1):
                    prev_len = len(overlay.statuses)
                    for c in _chunk_pcm(_silence_pcm16(0.08) + _tone_pcm16(0.45, dbfs=-46.0) + _silence_pcm16(0.55)):
                        await q.put((c, 16000))
                    while stt.calls < idx:
                        await asyncio.sleep(0.01)
                    if wait_st is not None:
                        while not (len(overlay.statuses) > prev_len and overlay.statuses[-1][0] == wait_st):
                            await asyncio.sleep(0.01)
                        await asyncio.sleep(0.01)
                await asyncio.sleep(0.05)
                await q.put(None)

            feeder = asyncio.create_task(_feed())
            with (
                mock.patch("local_agent.runner.UserInputMonitor") as mon_cls,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                mon_cls.return_value.start.return_value = mon_cls.return_value
                rc = await _run_voice(
                    use_overlay=False,
                    standby=True,
                    audio_source=_stream(),
                    stt=stt,
                    router=self.router,
                    executor=_StandbyExec(),  # type: ignore[arg-type]
                    use_llm=False,
                    speaker=_SpySpeaker(),  # type: ignore[arg-type]
                )
            await feeder
            self.assertEqual(rc, 0)
            return stt.flags, executed, spoken

        flags, executed, spoken = asyncio.run(_check_standby_local_only_and_confirm())
        self.assertEqual(flags, [True, True, False, False, False, False, False, False])
        self.assertEqual(executed, [("open_app:notepad", False), ("control:shutdown", False), ("control:exit_voice", False)])
        self.assertTrue(any("Confirm" in s for s in spoken), spoken)
        self.assertTrue(any("Cancelled" in s for s in spoken), spoken)

        # 5.2) Brain cooldown cache (401/404/429), vision chain skips text-only Groq, shared httpx.Client
        with tempfile.TemporaryDirectory() as tmp:
            env = {
                "GEMINI_API_KEY": "AIza" + "DummyCooldownGemini12345678",
                "GROQ_API_KEY": "gsk_" + "DummyCooldownGroq1234567890",
                "OPENROUTER_API_KEY": "sk-or-v1-" + "DummyCooldownOR1234567890",
            }
            cfg_p = Path(tmp) / "brain.json"
            cfg_p.write_text(json.dumps({"mode": "auto", "cloud_first": "groq"}), encoding="utf-8")
            b_vis = AeroBrain(env_path=Path(tmp) / ".env", config_path=cfg_p, environ=env)
            self.assertEqual(b_vis.provider_chain(for_vision=True), ["gemini", "openrouter", "ollama"])
            b_groq = AeroBrain(env_path=Path(tmp) / ".env", config_path=cfg_p, environ=env, mode="groq")
            self.assertEqual(b_groq.provider_chain(for_vision=True), ["groq", "gemini", "openrouter", "ollama"])
            self.assertEqual(b_groq.provider_chain(for_vision=True, allow_fallback=False), ["groq"])

            b_cd = AeroBrain(env_path=Path(tmp) / ".env", config_path=cfg_p, environ=env)
            groq_calls = 0
            gem_calls = 0
            or_calls = 0

            def _fake_groq(*a, **kw):
                nonlocal groq_calls
                groq_calls += 1
                return BrainReply(False, "", "groq", "m", "HTTP 429: rate limit")

            def _fake_gem(*a, **kw):
                nonlocal gem_calls
                gem_calls += 1
                return BrainReply(False, "", "gemini", "m", "HTTP 401: invalid key")

            def _fake_or(*a, **kw):
                nonlocal or_calls
                or_calls += 1
                return BrainReply(False, "", "openrouter", "m", "HTTP 404: model missing")

            with (
                mock.patch("local_agent.brain.resources.can_run_local_llm", return_value=(True, "ok")),
                mock.patch.object(b_cd, "_call_groq", side_effect=_fake_groq),
                mock.patch.object(b_cd, "_call_gemini", side_effect=_fake_gem),
                mock.patch.object(b_cd, "_call_openrouter", side_effect=_fake_or),
                mock.patch.object(b_cd, "_call_ollama", return_value=BrainReply(True, "local ok", "ollama", "q")),
            ):
                r1 = b_cd.ask_text("first")
                r2 = b_cd.ask_text("second")
            self.assertTrue(r1.ok and r2.ok)
            self.assertEqual((groq_calls, gem_calls, or_calls), (1, 1, 1))
            self.assertTrue(b_cd._is_cooled_down("groq"))
            self.assertTrue(b_cd._is_cooled_down("gemini"))
            self.assertTrue(b_cd._is_cooled_down("openrouter"))

        close_http_client()
        c1 = _get_http_client()
        c2 = _get_http_client()
        self.assertIs(c1, c2)
        fake_resp = mock.Mock(status_code=200, text='{"ok": true}', reason_phrase="OK")
        with mock.patch.object(c1, "post", return_value=fake_resp) as post_m:
            code, data, err = _http_post_raw("https://example.invalid/api", {"Content-Type": "application/json"}, b"{}")
        self.assertEqual((code, data, err), (200, {"ok": True}, ""))
        post_m.assert_called_once()
        close_http_client()
        c3 = _get_http_client()
        self.assertIsNot(c1, c3)
        close_http_client()

        # 5.3) _click_target runs fused UIA+OCR, guarded icon vision, scrolls once, retries fused lookup, then escalates to bounded _run_goal(max_turns=6) + forwards reply_lang
        from local_agent.visual_target import decide_target as _decide_target

        ex = WindowsExecutor(overlay=None, killswitch=KillSwitch(), memory=self.memory)
        with (
            mock.patch("local_agent.screen_find.resolve_target_fused", return_value=_decide_target([], [])) as fused_m,
            mock.patch("local_agent.visual_target.locate_icon_via_vision", return_value=None) as vis_m,
            mock.patch("local_agent.executor._foreground_info", return_value=(101, "Normal App")),
            mock.patch.object(ex, "_scroll", return_value=ExecutionResult(True, "scrolled")) as scr_m,
            mock.patch.object(ex, "_run_goal", return_value=ExecutionResult(True, "goal ok", action_taken="goal_done")) as goal_m,
            mock.patch("time.sleep"),
        ):
            clk_res = ex.run_one(Intent("click_target", target="Next Page", raw_text="click Next Page"), reply_lang="hinglish")
        self.assertTrue(clk_res.ok)
        self.assertEqual(fused_m.call_count, 2)
        self.assertEqual(vis_m.call_count, 1)
        scr_m.assert_called_once()
        self.assertEqual(scr_m.call_args.args[0].args.get("dy"), -4)
        goal_m.assert_called_once()
        goal_intent = goal_m.call_args.args[0]
        self.assertEqual(goal_intent.args.get("max_turns"), 6)
        self.assertEqual(goal_m.call_args.kwargs.get("reply_lang"), "hinglish")

        # 5.4) CoreAudio volume set (no _tap_vk), 150ms clipboard restore delay, Edge/Brave/custom profile dirs
        with (
            mock.patch("local_agent.executor._set_master_volume_scalar", return_value=True) as vol_m,
            mock.patch.object(ex, "_tap_vk") as vk_m,
        ):
            v_res = ex._volume("set", 0, level=60)
        self.assertTrue(v_res.ok)
        vol_m.assert_called_once_with(60)
        vk_m.assert_not_called()

        with (
            mock.patch("local_agent.executor._read_clipboard_text", return_value="old clip"),
            mock.patch("local_agent.executor._write_clipboard_text", return_value=True) as wc_m,
            mock.patch.object(ex, "_press_combo", return_value=ExecutionResult(True, "ok")),
            mock.patch("local_agent.executor.time.sleep") as slp_m,
        ):
            self.assertIsNone(ex._clipboard_paste("new text"))
        slp_m.assert_called_once_with(0.15)
        self.assertEqual([c.args[0] for c in wc_m.call_args_list], ["new text", "old clip"])

        with tempfile.TemporaryDirectory() as tmp:
            ls_custom = Path(tmp) / "Local State"
            ls_custom.write_text(
                json.dumps({
                    "profile": {
                        "info_cache": {
                            "Work Custom": {"name": "Office Work"},
                            "System Profile": {"name": "System"},
                            "../bad": {"name": "Evil"},
                        }
                    }
                }),
                encoding="utf-8",
            )
            idx = AppIndex.__new__(AppIndex)
            idx.entries = {}
            self.assertEqual(idx.resolve_browser_profile("office work", browser="microsoft edge", local_state_path=ls_custom), ("Work Custom", "Office Work"))
            self.assertEqual(idx.resolve_browser_profile("work custom", browser="brave", local_state_path=ls_custom), ("Work Custom", "Office Work"))
            self.assertIsNone(idx.resolve_browser_profile("system", browser="google chrome", local_state_path=ls_custom))
            self.assertIsNone(idx.resolve_browser_profile("evil", browser="google chrome", local_state_path=ls_custom))

        # 5.5) Speaker decouples edge_tts from SAPI init and cools down 120s on neural TTS failure
        class _BoomEdgeTTS:
            calls = 0

            class Communicate:
                def __init__(self, *a, **kw) -> None:
                    _BoomEdgeTTS.calls += 1

                async def save(self, path: str) -> None:
                    raise RuntimeError("offline")

        with (
            mock.patch("local_agent.speaker.edge_tts", _BoomEdgeTTS),
            mock.patch.object(Speaker, "_default_voice_factory", side_effect=RuntimeError("no SAPI")),
        ):
            sp = Speaker(enabled=True, use_neural=True)
            sp.start()
            try:
                self.assertTrue(sp.available)
                ok1 = sp._speak_neural_sync("Hello", timeout_s=2.0)
                self.assertFalse(ok1)
                self.assertEqual(_BoomEdgeTTS.calls, 1)
                self.assertGreater(sp._neural_cooldown_until, time.monotonic() + 15.0)
                self.assertLess(sp._neural_cooldown_until, time.monotonic() + 40.0)
                ok2 = sp._speak_neural_sync("Hello again", timeout_s=2.0)
                self.assertFalse(ok2)
                self.assertEqual(_BoomEdgeTTS.calls, 1)
            finally:
                sp.stop()

    def test_phase6_whisper_prompt_and_status(self) -> None:
        from local_agent.cli import build_parser, _cmd_status
        from local_agent.runner import _build_whisper_prompt

        with tempfile.TemporaryDirectory() as tmp:
            cp = Path(tmp) / "contacts.json"
            cs = ContactStore(cp)
            cs.save_contact("Akash", "919111222333", aliases=["aakash", "akash bhai"])
            prompt = _build_whisper_prompt(contacts_path=cp)
            self.assertIn("Hey Aero", prompt)
            self.assertIn("WhatsApp", prompt)
            self.assertIn("Chrome", prompt)
            self.assertIn("Akash", prompt)
            self.assertIn("Aakash", prompt)
            self.assertIn("Akash Bhai", prompt)
            self.assertLessEqual(len(prompt), 420)

            short_prompt = _build_whisper_prompt("Aero, Open Chrome", contacts_path=cp, max_chars=40)
            self.assertLessEqual(len(short_prompt), 40)

        args = build_parser().parse_args(["status", "--json"])
        buf = io.StringIO()
        from local_agent.resources import ResourceSnapshot

        fake_snap = ResourceSnapshot(
            ram_total_mb=16000,
            ram_avail_mb=5000,
            ram_used_pct=68.8,
            commit_avail_mb=4200,
            vram_total_mb=4096,
            vram_free_mb=3600,
            ts=1.0,
        )
        with (
            mock.patch("local_agent.cli._probe_http", return_value=True),
            mock.patch("local_agent.cli._probe_port", return_value=False),
            mock.patch("local_agent.cdp_client.probe_cdp", return_value=None),
            mock.patch("local_agent.cli._running_aero_processes", return_value={"whisper-server": 1, "ollama": 1, "llama-server": 0, "python": 2}),
            mock.patch("local_agent.cli._collect_model_availability", return_value={"ollama_installed": ["qwen3.5:2b"], "ollama_loaded": [], "whisper_models": ["ggml-small-q5_1.bin"]}),
            mock.patch("local_agent.resources.get_resource_snapshot", return_value=fake_snap),
            contextlib.redirect_stdout(buf),
        ):
            rc = _cmd_status(args)
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["ok"])
        data = payload["data"]
        self.assertEqual(data["ports"], {"whisper_8178": True, "ollama_11434": True, "brain_ws_8765": False, "cdp_9222": False})
        self.assertIn("playbooks", data)
        self.assertIn("pending_approvals", data)
        self.assertIn("active_timers", data)
        self.assertEqual(data["processes"]["whisper-server"], 1)
        self.assertEqual(data["models"]["ollama_installed"], ["qwen3.5:2b"])
        self.assertEqual(data["vram_headroom"]["vram_free_mb"], 3600)
        self.assertIn("ram_free_mb", data["memory_headroom"])
        self.assertIn("contacts", data)
        self.assertIn("macros", data)

    def test_phase7_uia_single_pass_roi_timers_and_jpeg_observe(self) -> None:
        from PIL import Image
        from local_agent import mcp_server as ms
        from local_agent.scheduler import ScheduleManager
        from local_agent.screen_find import _PS_WARM_PREAMBLE, crop_gray_roi, uia_find_and_act

        # 7.2a) Single-pass uia_find_and_act, ScrollItemPattern, and #32770 modal dialog roots
        self.assertIn("ScrollItemPattern", _PS_WARM_PREAMBLE)
        self.assertIn("#32770", _PS_WARM_PREAMBLE)
        self.assertIn("uia_find_and_act", _PS_WARM_PREAMBLE)
        with (
            mock.patch("local_agent.screen_find.ctypes.windll.user32.GetForegroundWindow", return_value=1234),
            mock.patch("local_agent.screen_find._PS_BRIDGE.request", return_value=["OK|InvokePattern|400|300|Save"]) as req_m,
        ):
            res = uia_find_and_act("Save button", action="invoke")
        self.assertEqual(res, (True, 400, 300, "Save (InvokePattern)"))
        req_m.assert_called_once()
        self.assertEqual(req_m.call_args.args[0]["op"], "uia_find_and_act")

        # 7.2b) _run_goal uses ONE capture_screen_frame per turn and computes ROI on active window rect (including negative maximized border)
        fake_img = Image.new("RGB", (1920, 1080), (120, 130, 140))
        cropped = crop_gray_roi(fake_img, (-8, -8, 1008, 608), off_x=0, off_y=0)
        self.assertEqual(cropped.size, (1000, 600))

        class _DoneBrain:
            def ask_json(self, prompt, **kw):
                return {"action": "done", "text": "ok"}, "stub"

        ex = WindowsExecutor(overlay=None, killswitch=KillSwitch(), brain=_DoneBrain(), memory=self.memory)  # type: ignore[arg-type]
        with (
            mock.patch("local_agent.executor.get_screen_context", return_value=("Chrome", ["Play (Button)"])),
            mock.patch("local_agent.executor.get_foreground_rect", return_value=(100, 50, 800, 500)),
            mock.patch("local_agent.executor.capture_screen_frame", return_value=(fake_img, 0, 0)) as cap_m,
            mock.patch("local_agent.executor.read_text_from_image", return_value="Play video") as ocr_m,
            mock.patch("local_agent.executor.read_screen_text", side_effect=AssertionError("must not call read_screen_text")),
            mock.patch("local_agent.executor.frame_mad", side_effect=AssertionError("must not grab again before action")),
            mock.patch("local_agent.executor.capture_screen_png", side_effect=AssertionError("must not grab png separately")),
            mock.patch.object(ex, "_pulse_here"),
        ):
            gr = ex.run_one(Intent("goal_task", target="check screen", args={"max_turns": 3}))
        # Bare LLM "done" with 0 actions executed fails closed as unverified.
        self.assertFalse(gr.ok)
        self.assertEqual(gr.action_taken, "goal_done_unverified")
        cap_m.assert_called_once()
        ocr_m.assert_called_once()

        # 7.3a) ActiveTimer persists in memory.sqlite across ScheduleManager restarts and fires missed reminders within grace window
        with tempfile.TemporaryDirectory() as tmp:
            mem = MemoryStore(path=Path(tmp) / "timers.sqlite")
            fired1: list[str] = []
            sm1 = ScheduleManager(on_reminder=fired1.append, memory=mem)
            t = sm1.set_timer(60, "Drink water")
            self.assertEqual(len(mem.list_timers()), 1)
            # Clear without persist simulates process shutdown (SQLite row survives).
            sm1.clear_timers(persist=False)
            self.assertEqual(len(mem.list_timers()), 1)

            fired2: list[str] = []
            sm2 = ScheduleManager(on_reminder=fired2.append, memory=mem)
            restored = sm2.restore_timers(grace_s=300.0)
            self.assertEqual(restored, 1)
            self.assertEqual(len(sm2.list_timers()), 1)
            sm2.clear_timers(persist=True)
            self.assertEqual(len(mem.list_timers()), 0)

            # Missed timer within grace fires immediately; stale timer (> grace) is dropped silently.
            mem.save_timer("recent", time.time() - 10.0, 60, "Check oven")
            mem.save_timer("stale", time.time() - 900.0, 60, "Old task")
            sm2.restore_timers(grace_s=300.0)
            self.assertEqual(fired2, ["[Missed reminder] Check oven"])
            self.assertEqual(mem.list_timers(), [])

        # 7.3b) desktop_observe emits JPEG quality 75 (not PNG)
        fake_raw = mock.Mock(size=(640, 360), bgra=b"\x20\x40\x60\xff" * (640 * 360))
        fake_sct = mock.MagicMock()
        fake_sct.__enter__.return_value = fake_sct
        fake_sct.monitors = [{"left": 0, "top": 0, "width": 640, "height": 360}]
        fake_sct.grab.return_value = fake_raw
        with (
            mock.patch("mss.mss", return_value=fake_sct),
            mock.patch("mss.MSS", return_value=fake_sct, create=True),
            mock.patch("local_agent.mcp_server._foreground_info", return_value=(1, "TestWin")),
        ):
            obs = ms.desktop_observe(max_edge=640)
        meta = json.loads(obs[0])
        self.assertEqual(meta["format"], "jpeg")
        img_out = obs[1]
        self.assertEqual(img_out._format, "jpeg")
        self.assertEqual(img_out.data[:3], b"\xff\xd8\xff")

    def test_phase8_overlay_cache_multimonitor_and_barge_in(self) -> None:
        from local_agent import overlay as ov
        from local_agent.router import is_barge_in_stop

        # 8.1) Overlay caches static glow & glass capsule bitmaps (zero GaussianBlur per 33 ms frame)
        ov._render_pointer_static_layers.cache_clear()
        ov._render_pointer_glow_layer.cache_clear()
        ov._render_glass_capsule_layer.cache_clear()
        for idx in range(12):
            ov.render_prism_pointer(
                pulse=True,
                label="Click Play",
                angle_deg=float(idx * 12),
                ripple_phase=(idx * 0.08) % 1.0,
                width=310,
                height=84,
                center=(42, 42),
                flip_left=False,
            )
        self.assertEqual(ov._render_pointer_glow_layer.cache_info().misses, 1)
        self.assertEqual(ov._render_glass_capsule_layer.cache_info().misses, 1)
        self.assertGreaterEqual(ov._render_pointer_static_layers.cache_info().hits, 11)

        # 8.2) Multi-monitor virtual bounds support negative coordinates (monitor on left) and right-edge flip
        wx_l, wy_l, cx_l, flip_l = ov.clamp_pointer_origin(
            -1200, 300, ptr_w=310, ptr_h=84, ptr_cx=42, ptr_cy=42, bounds=(-1920, 0, 3840, 1080)
        )
        self.assertFalse(flip_l)
        self.assertEqual((wx_l, wy_l, cx_l), (-1242, 258, 42))
        wx_r, _, cx_r, flip_r = ov.clamp_pointer_origin(
            1900, 300, ptr_w=310, ptr_h=84, ptr_cx=42, ptr_cy=42, bounds=(-1920, 0, 3840, 1080)
        )
        self.assertTrue(flip_r)
        self.assertEqual(cx_r, 268)
        self.assertLessEqual(wx_r + 310, 1920)

        # 8.3) "Aero stop" voice barge-in matches EN/Hinglish/Hindi and cancels pending confirm + speech silently
        for phrase in ("Aero stop", "Hey Aero, stop!", "stop aero", "aero ruk jao", "एरो स्टॉप", "एरो रुको"):
            self.assertTrue(is_barge_in_stop(phrase), phrase)
        for non in ("open chrome", "aero open notepad", "stop listening to spotify"):
            self.assertFalse(is_barge_in_stop(non), non)

        async def _barge_in_flow() -> tuple[list[str], int, list[str]]:
            overlay = _FakeOverlay()
            ks = KillSwitch()
            executed: list[str] = []
            spoken: list[str] = []
            cancels = 0
            q: asyncio.Queue[tuple[bytes, int] | None] = asyncio.Queue()

            class _Exec:
                def __init__(self) -> None:
                    self.overlay = overlay
                    self.killswitch = ks

                def run_all(self, intents, reply_lang="en"):
                    for it in intents:
                        executed.append(f"{it.kind}:{it.target}")
                    it = intents[-1]
                    act = it.target if it.kind == "control" else it.kind
                    return [ExecutionResult(True, f"ran {it.target}", verified=True, action_taken=act)]

            class _Spk:
                enabled = True

                def start(self) -> None:
                    pass

                def stop(self) -> None:
                    pass

                def cancel(self) -> None:
                    nonlocal cancels
                    cancels += 1

                def say_sync(self, text: str, clean: bool = True, lang: str = "auto") -> bool:
                    spoken.append(text)
                    return True

            async def _stream():
                while True:
                    item = await q.get()
                    if item is None:
                        return
                    yield item

            steps = [
                ("Hey Aero", "Listening..."),
                ("shutdown pc", "Confirm? Say Yes/No"),
                ("Aero stop", "Listening..."),
                ("exit voice", None),
            ]
            stt = _SequenceSTT([s[0] for s in steps])

            async def _feed() -> None:
                for idx, (_, wait_st) in enumerate(steps, 1):
                    prev_len = len(overlay.statuses)
                    for c in _chunk_pcm(_silence_pcm16(0.08) + _tone_pcm16(0.45, dbfs=-46.0) + _silence_pcm16(0.55)):
                        await q.put((c, 16000))
                    while stt.calls < idx:
                        await asyncio.sleep(0.01)
                    if wait_st is not None:
                        while not (len(overlay.statuses) > prev_len and overlay.statuses[-1][0] == wait_st):
                            await asyncio.sleep(0.01)
                        await asyncio.sleep(0.01)
                await asyncio.sleep(0.05)
                await q.put(None)

            feeder = asyncio.create_task(_feed())
            with (
                mock.patch("local_agent.runner.UserInputMonitor") as mon_cls,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                mon_cls.return_value.start.return_value = mon_cls.return_value
                rc = await _run_voice(
                    use_overlay=False,
                    standby=True,
                    audio_source=_stream(),
                    stt=stt,
                    router=self.router,
                    executor=_Exec(),  # type: ignore[arg-type]
                    use_llm=False,
                    speaker=_Spk(),  # type: ignore[arg-type]
                )
            await feeder
            self.assertEqual(rc, 0)
            return executed, cancels, spoken

        executed, cancels, spoken = asyncio.run(_barge_in_flow())
        self.assertEqual(executed, ["control:exit_voice"])
        self.assertGreaterEqual(cancels, 1)
        self.assertTrue(any("Confirm" in s for s in spoken), spoken)

    def test_folder_navigation_and_season_phonetic_matching(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "Video"
            demon_s03 = root / "Welcome to Demon School Iruma-kun S03 1080p HEVC 10bit WEB-DL Multi Audio ESub"
            demon_s03.mkdir(parents=True)
            other_show = root / "Berlin.and.the.Lady.with.an.Ermine.S01.1080p.WEB-DL"
            other_show.mkdir(parents=True)
            # Also test nested parent/child show layout: Show/Season 3
            nested_parent = root / "Attack On Titan"
            nested_s03 = nested_parent / "Season 3"
            nested_s03.mkdir(parents=True)
            nested_s01 = nested_parent / "Season 1"
            nested_s01.mkdir(parents=True)

            idx = AppIndex()
            mem = MemoryStore(path=Path(td) / "mem.sqlite")
            router = IntentRouter(app_index=idx, brain=self.brain, memory=mem)

            with (
                mock.patch.object(idx, "_folder_search_roots", return_value=[(root, 0.0)]),
                mock.patch("local_agent.router.get_foreground_title", return_value=f"{root} - File Explorer"),
            ):
                # Exact real-world Whisper bug: "Go to demon school, open Seizan 3 folder,"
                r1 = router.route("Go to demon school, open Seizan 3 folder,")
                self.assertEqual(len(r1), 1, r1)
                self.assertEqual(r1[0].kind, "open_folder")
                self.assertEqual(Path(r1[0].target), demon_s03)

                # Standard English and Hinglish variants
                r2 = router.route("open demon school season 3 folder")
                self.assertEqual([(i.kind, Path(i.target)) for i in r2], [("open_folder", demon_s03)])

                r3 = router.route("demon school s03 folder kholo")
                self.assertEqual([(i.kind, Path(i.target)) for i in r3], [("open_folder", demon_s03)])

                # Dot-separated release folder names (e.g. Berlin.and.the.Lady...)
                r_dot = router.route("open berlin folder")
                self.assertEqual([(i.kind, Path(i.target)) for i in r_dot], [("open_folder", other_show)])

                # Nested parent -> child layout ("go to X, open season 3 folder")
                r4 = router.route("Go to attack on titan, open Seizan 3 folder")
                self.assertEqual([(i.kind, Path(i.target)) for i in r4], [("open_folder", nested_s03)])

                # Season mismatch guard: must NOT open S03 when user asks for Season 2
                r_miss = router.route("Go to demon school, open Seizan 2 folder")
                self.assertEqual(r_miss, [])

                # Non-existent folder must fail cleanly
                r_bad = router.route("open quantum banana xyzzy folder")
                self.assertEqual(r_bad, [])

                # LLM emitting 2 sequential open_folder steps collapses cleanly
                llm_plan = {
                    "steps": [
                        {"action": "open_folder", "params": {"folder": "demon school"}},
                        {"action": "open_folder", "params": {"folder": "Seizan 3"}},
                    ]
                }
                with mock.patch.object(self.brain, "ask_json", return_value=(llm_plan, "mock")):
                    r_llm = router.route_with_llm("Go to demon school, open Seizan 3 folder,")
                self.assertEqual([(i.kind, Path(i.target)) for i in r_llm], [("open_folder", demon_s03)])

                # Bare "<name> folder" (e.g. "Video folder.")
                r_bare = router.route("Video folder.")
                self.assertEqual(len(r_bare), 1)
                self.assertEqual(r_bare[0].kind, "open_folder")

                # Destructive/edit phrases must NOT trigger bare folder open
                self.assertNotEqual(router.route("create test folder")[0].kind if router.route("create test folder") else "", "open_folder")

            # Explorer title parser handles both path titles and named folder titles
            self.assertEqual(idx.explorer_dir_from_title(f"{root} - File Explorer"), str(root))
            self.assertIsNone(idx.explorer_dir_from_title("Google Chrome"))

    def test_primary_speech_noise_gate_and_idle_auto_sleep(self) -> None:
        from local_agent.runner import is_likely_primary_speech

        # Close-mic speech passes normal gate; quiet distant noise and short spikes are rejected.
        ok_close, _ = is_likely_primary_speech(_tone_pcm16(0.45, dbfs=-46.0), 16000, noise_db=-60.0, noise_mode="normal")
        self.assertTrue(ok_close)
        ok_far, why_far = is_likely_primary_speech(_tone_pcm16(0.45, dbfs=-53.0), 16000, noise_db=-60.0, noise_mode="normal")
        self.assertFalse(ok_far, why_far)
        ok_blip, why_blip = is_likely_primary_speech(_silence_pcm16(0.35) + _tone_pcm16(0.05, dbfs=-40.0) + _silence_pcm16(0.2), 16000, noise_db=-60.0, noise_mode="normal")
        self.assertFalse(ok_blip, why_blip)
        # Strict mode rejects steady flat room hum even at -45 dBFS.
        ok_hum, why_hum = is_likely_primary_speech(_tone_pcm16(0.45, dbfs=-45.0), 16000, noise_db=-60.0, noise_mode="strict")
        self.assertFalse(ok_hum, why_hum)

        # Idle auto-sleep in standby returns Aero to wake-word mode after idle_sleep_s.
        async def _idle_sleep_flow():
            overlay = _FakeOverlay()
            ks = KillSwitch()
            q: asyncio.Queue[tuple[bytes, int] | None] = asyncio.Queue()

            class _Exec:
                def __init__(self) -> None:
                    self.overlay = overlay
                    self.killswitch = ks

                def run_all(self, intents, reply_lang="en"):
                    return [ExecutionResult(True, "ok", verified=True)]

            async def _stream():
                while True:
                    item = await q.get()
                    if item is None:
                        return
                    yield item

            stt = _SequenceSTT(["Hey Aero"])

            async def _feed() -> None:
                for c in _chunk_pcm(_silence_pcm16(0.08) + _tone_pcm16(0.45, dbfs=-46.0) + _silence_pcm16(0.55)):
                    await q.put((c, 16000))
                while stt.calls < 1:
                    await asyncio.sleep(0.01)
                await asyncio.sleep(0.18)
                for c in _chunk_pcm(_silence_pcm16(0.06)):
                    await q.put((c, 16000))
                await asyncio.sleep(0.05)
                await q.put(None)

            feeder = asyncio.create_task(_feed())
            with (
                mock.patch("local_agent.runner.UserInputMonitor") as mon_cls,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                mon_cls.return_value.start.return_value = mon_cls.return_value
                rc = await _run_voice(
                    use_overlay=False,
                    standby=True,
                    audio_source=_stream(),
                    stt=stt,
                    router=self.router,
                    executor=_Exec(),  # type: ignore[arg-type]
                    use_llm=False,
                    idle_sleep_s=0.10,
                )
            await feeder
            return rc, [s[0] for s in overlay.statuses]

        rc, statuses = asyncio.run(_idle_sleep_flow())
        self.assertEqual(rc, 0)
        self.assertEqual(statuses[-1], "Standby: Hey Aero")

    def test_contextual_followup_prompt_and_graceful_sleep(self) -> None:
        from local_agent.router import build_followup_prompt, is_followup_decline

        # Meaningful tasks get same-language follow-up questions; quick tweaks stay quiet.
        self.assertIn("file chalani", build_followup_prompt("open_folder", "hinglish") or "")
        self.assertIn("और काम", build_followup_prompt("open_app", "hi") or "")
        self.assertIn("anything else", (build_followup_prompt("mcp_call", "en") or "").lower())
        for quiet_act in ("volume", "brightness", "scroll", "media_key", "hotkey", "tts_off", "await_send_confirm"):
            self.assertIsNone(build_followup_prompt(quiet_act, "en"), quiet_act)
        self.assertIsNone(build_followup_prompt("open_app", "en", ok=False))

        # Decline phrases match pure "no / nothing / bas" only (never hijack real commands).
        for yes_decl in ("no", "nothing else", "that's all", "nahi", "bas itna hi", "नहीं", "बस"):
            self.assertTrue(is_followup_decline(yes_decl), yes_decl)
        for not_decl in ("no open chrome", "nahi chrome kholo", "open notepad", "bas volume up"):
            self.assertFalse(is_followup_decline(not_decl), not_decl)

        async def _followup_flow():
            overlay = _FakeOverlay()
            ks = KillSwitch()
            spoken: list[str] = []
            q: asyncio.Queue[tuple[bytes, int] | None] = asyncio.Queue()

            class _Exec:
                def __init__(self) -> None:
                    self.overlay = overlay
                    self.killswitch = ks

                def run_all(self, intents, reply_lang="en"):
                    return [ExecutionResult(True, "Opened folder Video", verified=True, action_taken="open_folder")]

            class _Spk:
                enabled = True

                def start(self) -> None:
                    pass

                def stop(self) -> None:
                    pass

                def cancel(self) -> None:
                    pass

                def say_sync(self, text: str, clean: bool = True, lang: str = "auto") -> bool:
                    spoken.append(text)
                    return True

            async def _stream():
                while True:
                    item = await q.get()
                    if item is None:
                        return
                    yield item

            steps = [
                ("Hey Aero", "Listening..."),
                ("open video folder", "Listening..."),
                ("bas itna hi", "Standby: Hey Aero"),
            ]
            stt = _SequenceSTT([s[0] for s in steps])

            async def _feed() -> None:
                for idx, (_, wait_st) in enumerate(steps, 1):
                    prev_len = len(overlay.statuses)
                    for c in _chunk_pcm(_silence_pcm16(0.08) + _tone_pcm16(0.45, dbfs=-46.0) + _silence_pcm16(0.55)):
                        await q.put((c, 16000))
                    while stt.calls < idx:
                        await asyncio.sleep(0.01)
                    while not (len(overlay.statuses) > prev_len and overlay.statuses[-1][0] == wait_st):
                        await asyncio.sleep(0.01)
                    await asyncio.sleep(0.01)
                await asyncio.sleep(0.05)
                await q.put(None)

            feeder = asyncio.create_task(_feed())
            with (
                mock.patch("local_agent.runner.UserInputMonitor") as mon_cls,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                mon_cls.return_value.start.return_value = mon_cls.return_value
                rc = await _run_voice(
                    use_overlay=False,
                    standby=True,
                    audio_source=_stream(),
                    stt=stt,
                    router=self.router,
                    executor=_Exec(),  # type: ignore[arg-type]
                    use_llm=False,
                    speaker=_Spk(),  # type: ignore[arg-type]
                )
            await feeder
            return rc, spoken, overlay.statuses[-1][0]

        rc, spoken, final_status = asyncio.run(_followup_flow())
        self.assertEqual(rc, 0)
        self.assertTrue(any("anything else" in s.lower() or "open a file" in s.lower() for s in spoken), spoken)
        self.assertEqual(final_status, "Standby: Hey Aero")

    def test_browser_movie_resume_and_google_search_guard(self) -> None:
        cases = (
            ("now resume my movie in chrome", "resume", "chrome"),
            ("play my movie in chrome", "resume", "chrome"),
            ("mai pale se hi play kiya hua hu to chrome open kar ke usse play kar do", "resume", "chrome"),
            ("chrome me movie pause hai play karo", "resume", "chrome"),
            ("pause movie in chrome", "pause", "chrome"),
            ("chrome open karke usse play kar do", "resume", "chrome"),
        )
        for text, want_tgt, want_player in cases:
            with self.subTest(text=text):
                its = self.router.route(text)
                self.assertEqual(len(its), 1, its)
                self.assertEqual(its[0].kind, "local_media_control")
                self.assertEqual(its[0].target, want_tgt)
                self.assertEqual(its[0].args.get("player"), want_player)

        # Negative: specific movie title must NOT be hijacked as resume.
        its_title = self.router.route("play inception in chrome")
        self.assertFalse(its_title and its_title[0].kind == "local_media_control", its_title)

        # Hard LLM google_search guard: block Hinglish/media commands, allow explicit searches.
        blocked = self.router._resolve_single_llm_pick(
            {"tool": "google_search", "arg": "mai pale se hi play kiya hua hu to chrome open"},
            raw_text="mai pale se hi play kiya hua hu to chrome open kar ke usse play kar do",
        )
        self.assertEqual(len(blocked), 1)
        self.assertEqual(blocked[0].kind, "ask_user")

        allowed = self.router._resolve_single_llm_pick(
            {"tool": "google_search", "arg": "python decorators"},
            raw_text="search python decorators on google",
        )
        self.assertEqual(len(allowed), 1)
        self.assertEqual(allowed[0].kind, "open_url")
        self.assertIn("google.com/search?q=python+decorators", allowed[0].target)


if __name__ == "__main__":
    unittest.main()
