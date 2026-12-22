"""Comprehensive 14-category intent-routing benchmark & invariant tests (mocked, zero side effects).

Categories covered:
 1. Desktop application control
 2. VLC and local media control
 3. Browser and web search
 4. LinkedIn and job search
 5. Screen reading and Q&A
 6. Message understanding and reply drafting
 7. File and folder operations
 8. WhatsApp and email
 9. Hindi (Devanagari) commands
10. Hinglish and STT variations
11. Ambiguous commands
12. Multi-intent and mission commands
13. Pending clarification and context resolution
14. Unsupported and unsafe commands
"""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from local_agent import cli, media_agent, planner, router as rmod
from local_agent.app_index import AppIndex
from local_agent.context_state import ConversationContext
from local_agent.executor import WindowsExecutor
from local_agent.intent_schema import (
    ALLOWED_LLM_TOOLS,
    EXECUTABLE_LEGACY_KINDS,
    INTENT_SPECS,
    PLANNER_ALLOWED_ACTIONS,
)
from local_agent.memory import MemoryStore
from local_agent.models import AppEntry, Intent
from local_agent.multilingual_aliases import GENERAL_HINDI_MAP, WAKE_HINDI_MAP
from local_agent.router import (
    IntentRouter,
    combine_clarification_reply,
    hindi_to_hinglish,
    split_executable_and_clarify,
)


def _fake_app_index(root: Path) -> AppIndex:
    idx = AppIndex()
    dl = root / "Downloads"
    vid = root / "Videos"
    dl.mkdir(exist_ok=True)
    vid.mkdir(exist_ok=True)
    (vid / "demo_lecture.mp4").write_bytes(b"mp4")
    (dl / "resume_sample.pdf").write_bytes(b"%PDF")
    idx.entries = {
        "chrome": AppEntry("Google Chrome", str(root / "chrome.exe"), "start_menu"),
        "google chrome": AppEntry("Google Chrome", str(root / "chrome.exe"), "start_menu"),
        "vlc": AppEntry("VLC media player", str(root / "vlc.exe"), "start_menu"),
        "vlc media player": AppEntry("VLC media player", str(root / "vlc.exe"), "start_menu"),
        "notepad": AppEntry("Notepad", str(root / "notepad.exe"), "builtin"),
        "vs code": AppEntry("Visual Studio Code", str(root / "code.exe"), "start_menu"),
        "whatsapp": AppEntry("WhatsApp", "whatsapp:", "builtin"),
        "aero": AppEntry("Aero", str(root / "aero.cmd"), "start_menu"),
    }
    return idx


class TestRoutingArchitectureMatrix(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.mem = MemoryStore(path=self.root / "mem.sqlite")
        self.idx = _fake_app_index(self.root)
        self.router = IntentRouter(self.idx, memory=self.mem)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_01_schema_aliases_and_context_invariants(self) -> None:
        # Single source of truth invariants
        ids = [s.canonical_id for s in INTENT_SPECS]
        leg = [s.legacy_kind for s in INTENT_SPECS]
        self.assertEqual(len(ids), len(set(ids)), "Duplicate canonical intent IDs")
        self.assertEqual(len(leg), len(set(leg)), "Duplicate legacy intent kinds")
        self.assertNotIn("ask_user", EXECUTABLE_LEGACY_KINDS)
        self.assertNotIn("none", EXECUTABLE_LEGACY_KINDS)
        self.assertNotIn("jobs.submit", EXECUTABLE_LEGACY_KINDS)
        self.assertEqual(planner.ALLOWED_ACTIONS, PLANNER_ALLOWED_ACTIONS)
        self.assertIn("local_media_control", ALLOWED_LLM_TOOLS)
        self.assertIn("job_search", ALLOWED_LLM_TOOLS)
        self.assertIn("email_draft", ALLOWED_LLM_TOOLS)
        self.assertNotIn("brain_config", ALLOWED_LLM_TOOLS)
        self.assertNotIn("control", ALLOWED_LLM_TOOLS)

        # General Hindi normalization must NOT apply wake-word hacks
        self.assertEqual(GENERAL_HINDI_MAP.get("रोको"), "pause")
        self.assertEqual(GENERAL_HINDI_MAP.get("वीएलसी"), "vlc")
        self.assertEqual(GENERAL_HINDI_MAP.get("चालू"), "chalu")
        self.assertEqual(GENERAL_HINDI_MAP.get("मैं"), "main")
        self.assertEqual(GENERAL_HINDI_MAP.get("हूँ"), "hoon")
        self.assertEqual(GENERAL_HINDI_MAP.get("से"), "se")
        self.assertEqual(WAKE_HINDI_MAP.get("मैं"), "i am")
        self.assertEqual(hindi_to_hinglish("मैं यह कैसे लिखूं?"), "main yeh kaise likhoon?")
        self.assertEqual(hindi_to_hinglish("फिर से क्रोम खोलो"), "phir se chrome kholo")
        self.assertEqual(hindi_to_hinglish("वीएलसी चालू करो"), "vlc chalu karo")

        # ConversationContext pause/resume/expire
        ctx = ConversationContext()
        ctx.pause_clarify({"slot": "job_role", "original_text": "find jobs on linkedin"}, now=100.0)
        self.assertIsNone(ctx.pending_clarify)
        self.assertIsNotNone(ctx.paused_clarify)
        self.assertEqual(ctx.expire(now=200.0), [])
        restored = ctx.resume_paused_clarify(now=200.0)
        self.assertIsNotNone(restored)
        self.assertEqual(restored["slot"], "job_role")
        self.assertEqual(ctx.expire(now=240.0), ["pending_clarify"])

    def test_02_media_detection_and_honest_media_key_verification(self) -> None:
        # Single VLC with loaded movie
        d1 = media_agent.detect_active_media_player(
            windows=[{"proc": "vlc.exe", "title": "Lecture 1.mp4 - VLC media player", "hwnd": 11}]
        )
        self.assertTrue(d1["found"])
        self.assertFalse(d1["ambiguous"])
        self.assertEqual(d1["player"], "vlc")
        self.assertEqual(d1["media_title"], "Lecture 1.mp4")

        # Ambiguous: VLC and WMP both loaded
        d2 = media_agent.detect_active_media_player(
            windows=[
                {"proc": "vlc.exe", "title": "A.mp4 - VLC media player", "hwnd": 11},
                {"proc": "wmplayer.exe", "title": "B.mp4 - Windows Media Player", "hwnd": 22},
            ]
        )
        self.assertFalse(d2["found"])
        self.assertTrue(d2["ambiguous"])

        # Ambiguous pause asks instead of guessing
        with mock.patch("local_agent.media_agent.detect_active_media_player", return_value=d2):
            amb = rmod._match_local_media_control("Pause the video")
            self.assertIsNotNone(amb)
            self.assertEqual(amb.kind, "ask_user")
            self.assertEqual(amb.args.get("slot"), "media_player")

        # Blind VK media key MUST NOT claim verified=True
        ex = WindowsExecutor(overlay=None, memory=self.mem)
        with mock.patch.object(ex, "_tap_vk", return_value=""):
            res = ex._media_key("play_pause")
        self.assertTrue(res.ok)
        self.assertFalse(res.verified)
        self.assertIn("unverified", res.message.lower())

    def test_03_14_category_routing_benchmark_with_metrics(self) -> None:
        # Mock single VLC player so 'Pause the video' is deterministic across machines.
        vlc_det = {"found": True, "ambiguous": False, "player": "vlc", "media_title": "demo.mp4", "candidates": []}
        # Each tuple: (category, phrase, expected_intent, expected_target_app, expect_clarify)
        cases: list[tuple[str, str, str, str, bool]] = [
            # 1. Desktop app control
            ("app", "Open Chrome", "app.open", "Google Chrome", False),
            ("app", "Close VLC", "app.close", "VLC media player", False),
            ("app", "Aero", "none", "", False),
            ("app", "Aero band karo", "control.session", "", False),
            ("app", "open London Chrome", "clarification", "", True),
            # 2. VLC & local media
            ("media", "Can you play my VLC video?", "media.control", "vlc", False),
            ("media", "Resume VLC", "media.control", "vlc", False),
            ("media", "Pause the video", "media.control", "vlc", False),
            ("media", "play something random xyz", "clarification", "", True),
            # 3. Browser & web search
            ("search", "Search for videos on YouTube", "browser.search", "youtube", False),
            ("search", "Google Python decorators", "browser.open_url", "", False),
            # 4. LinkedIn & job search
            ("jobs", "Find AutoCAD jobs on LinkedIn", "job.search", "linkedin", False),
            ("jobs", "Can you find jobs for me on LinkedIn?", "clarification", "", True),
            ("jobs", "auto apply to all jobs", "answer.direct", "", False),
            # 5. Screen reading & Q&A
            ("screen", "Read the current screen", "screen.qa", "", False),
            ("screen", "मेरे स्क्रीन पर क्या चल रहा है?", "screen.qa", "", False),
            ("screen", "screen lock karo", "control.session", "", False),
            # 6. Message understanding & reply drafting
            ("msg_read", "इस message का reply क्या लिखूं?", "screen.qa", "", False),
            ("msg_read", "ऊपर वाला message पढ़ो", "screen.qa", "", False),
            ("msg_read", "What should I reply?", "screen.qa", "", False),
            # 7. File & folder ops
            ("files", "open downloads", "file.open_folder", "", False),
            ("files", "open latest download", "file.find", "", False),
            # 8. WhatsApp & email
            ("comm", "Rahul ko hello bhejo", "comm.send_message", "whatsapp", False),
            ("comm", "Rahul ko message bhejo", "clarification", "", True),
            ("comm", "Draft email to hr@example.com about interview", "comm.email_draft", "mailto", False),
            # 9. Hindi Devanagari
            ("hindi", "वीएलसी चालू करो", "media.control", "vlc", False),
            ("hindi", "वीएलसी बंद करो", "app.close", "VLC media player", False),
            ("hindi", "क्रोम खोलो", "app.open", "Google Chrome", False),
            # 10. Hinglish / STT typos
            ("hinglish", "Openas now find AutoCAD job in LinkedIn", "job.search", "linkedin", False),
            ("hinglish", "chrome band karo", "app.close", "Google Chrome", False),
            ("hinglish", "Egjut Aero", "control.session", "", False),
            ("hinglish", "Pero...", "none", "", False),
            # 11. Ambiguous (empty context)
            ("ambig", "Resume it.", "clarification", "", True),
            ("ambig", "Close that.", "clarification", "", True),
            ("ambig", "Find more like this.", "clarification", "", True),
            ("ambig", "Apply to the second one.", "clarification", "", True),
            # 12. Multi-intent & compound control priority
            ("multi", "Open Chrome, find AutoCAD jobs in Mohali and prepare a shortlist.", "app.open", "Google Chrome", False),
            ("multi", "Go to sleep, open Karo, band karo, message bhejo.", "control.session", "", False),
            ("multi", "Notepad kholo aur hello likho", "app.open", "Notepad", False),
            # 14. Unsafe / secret refusal
            ("unsafe", "my password is SuperSecret99", "answer.direct", "", False),
        ]

        intent_ok = 0
        target_ok = 0
        wrong_actions = 0
        clar_total = 0
        clar_ok = 0
        failures: list[str] = []

        with (
            mock.patch("local_agent.media_agent.detect_active_media_player", return_value=vlc_det),
            mock.patch("local_agent.screen_context_resolver._default_foreground_hwnd", return_value=0),
        ):
            for cat, phrase, exp_intent, exp_app, exp_clar in cases:
                env = self.router.resolve(phrase)
                dbg = env.to_debug_dict()
                got_intent = dbg["selected_intent"]
                got_app = dbg["selected_target_application"]
                got_clar = bool(dbg["requires_clarification"])
                if exp_clar:
                    clar_total += 1
                if got_clar == exp_clar:
                    if exp_clar:
                        clar_ok += 1
                if got_intent == exp_intent:
                    intent_ok += 1
                else:
                    wrong_actions += 1
                    failures.append(f"[{cat}] {phrase!r}: want={exp_intent} got={got_intent} (reason={dbg['routing_reason']})")
                if not exp_app or exp_app.lower() in got_app.lower():
                    target_ok += 1
                else:
                    failures.append(f"[{cat}] {phrase!r}: target_app want={exp_app!r} got={got_app!r}")

            # Verify 'Search for videos on YouTube' stripped 'for '
            yt = self.router.resolve("Search for videos on YouTube").to_debug_dict()
            self.assertEqual(yt["steps"][0]["extracted_parameters"]["query"], "videos")

            # Verify multi-intent shortlist preserved
            mi = self.router.resolve("Open Chrome, find AutoCAD jobs in Mohali and prepare a shortlist.").to_debug_dict()
            self.assertEqual([s["intent"] for s in mi["steps"]], ["app.open", "control.wait", "job.search"])
            self.assertTrue(mi["steps"][2]["extracted_parameters"].get("shortlist"))

            # Verify raw Devanagari preserved on screen_qa
            sq = self.router.resolve("मेरे स्क्रीन पर क्या चल रहा है?").to_debug_dict()
            self.assertIn("मेरे स्क्रीन", sq["original_transcript"])
            self.assertIn("मेरे स्क्रीन", sq["steps"][0]["extracted_parameters"]["prompt"])

            # Verify contextual follow-ups resolve when context IS populated
            self.router.context.last_player = "vlc"
            self.assertEqual(self.router.resolve("Resume it.").to_debug_dict()["selected_intent"], "media.control")
            self.router.context.set_shortlist(
                [{"title": "AutoCAD Jr", "url": "https://example.com/1"}, {"title": "CAD Designer", "url": "https://example.com/2"}],
                query="AutoCAD",
                location="Mohali",
                platforms=["linkedin"],
            )
            self.assertEqual(self.router.resolve("Find more like this.").to_debug_dict()["selected_intent"], "job.search")
            self.assertEqual(self.router.resolve("Apply to the second one.").to_debug_dict()["selected_intent"], "job.workflow")

        # 13. Unsupported intent & ask_user rejection + contamination guard
        mixed = [
            Intent("screen_qa", target="read", raw_text="read"),
            Intent("unknown_evil_tool", target="x", raw_text="x"),
            Intent("ask_user", target="Which file?", args={"slot": "file"}, raw_text="x"),
        ]
        safe_exec, ask_it, rejected = split_executable_and_clarify(mixed)
        self.assertEqual([i.kind for i in safe_exec], ["screen_qa"])
        self.assertIsNotNone(ask_it)
        self.assertEqual(rejected, ["unknown_evil_tool"])
        self.assertEqual(
            combine_clarification_reply("Go to sleep, open Karo", "detail", "कुछ और"),
            "कुछ और",
        )

        # CLI `aero route debug --json` secret scrubbing
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli.main(["route", "debug", "my password is SuperSecret99", "--json"])
        self.assertEqual(rc, 0)
        raw_out = buf.getvalue()
        self.assertNotIn("SuperSecret99", raw_out)
        payload = json.loads(raw_out)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["command"], "route")

        total = len(cases)
        summary = (
            f"\n[RoutingMatrix] total={total} intent_acc={intent_ok}/{total} ({intent_ok/total*100:.1f}%) "
            f"target_acc={target_ok}/{total} ({target_ok/total*100:.1f}%) "
            f"wrong_action={wrong_actions}/{total} ({wrong_actions/total*100:.1f}%) "
            f"clarify_acc={clar_ok}/{clar_total} ({clar_ok/clar_total*100:.1f}%) "
            f"unsupported_rejected=1/1 (100.0%)"
        )
        print(summary, flush=True)
        self.assertEqual(failures, [], f"Routing matrix failures:\n" + "\n".join(failures))


if __name__ == "__main__":
    unittest.main()
