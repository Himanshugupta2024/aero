"""Offline regression tests for bugs found in the 2026-12-19 live Aero voice log."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from aero_core.safety.killswitch import KillSwitch

from local_agent import runner
from local_agent.app_index import AppIndex
from local_agent.brain import AeroBrain
from local_agent.executor import WindowsExecutor
from local_agent.memory import MemoryStore
from local_agent.models import Intent
from local_agent.router import (
    IntentRouter,
    is_standalone_command,
    is_unclear_transcript,
    is_vague_clarify_question,
    redact_spoken_secrets,
    validate_llm_plan,
)


class TestVoiceLogFixes(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.mem = MemoryStore(path=self.root / "mem.sqlite")
        self.brain = AeroBrain(env_path=self.root / ".env", config_path=self.root / "brain.json", environ={}, mode="ollama")
        self.router = IntentRouter(AppIndex(), brain=self.brain, memory=self.mem)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_compound_shutdown_and_hotkey_storm_blocked(self) -> None:
        for phrase, exp in (
            ("Close each and everything and shut down my PC.", "shutdown"),
            ("sab band karke pc band kar do", "shutdown"),
            ("close everything and restart my laptop", "restart"),
        ):
            its_r = self.router.route(phrase)
            self.assertEqual([(i.kind, i.target, i.confirm) for i in its_r], [("control", exp, True)], phrase)
            its_l = self.router.route_with_llm(phrase)
            self.assertEqual([(i.kind, i.target, i.confirm) for i in its_l], [("control", exp, True)], phrase)

        # Dangerous / noisy hotkeys removed from LLM allowlist.
        for bad in ("cmd+shift+s", "control+shift+n", "option+tab", "cmd+down", "cmd+left", "cmd+right", "cmd+up", "f11", "cmd"):
            ok, _ = validate_llm_plan({"steps": [{"action": "hotkey", "params": {"combo": bad}}]})
            self.assertFalse(ok, f"Should have rejected LLM hotkey: {bad}")

        # Cap LLM-emitted hotkeys to max 1 per turn when user didn't ask for multiple shortcuts.
        res = self.router._resolve_llm_pick(
            {"steps": [{"tool": "hotkey", "arg": "control+t"}, {"tool": "hotkey", "arg": "control+r"}, {"tool": "hotkey", "arg": "control+l"}]},
            raw_text="open browser and refresh",
        )
        self.assertEqual(len([i for i in res if i.kind == "hotkey"]), 1)

    def test_spoken_passwords_redacted_and_refused(self) -> None:
        self.assertNotIn("123455", redact_spoken_secrets("Open WhatsApp and WhatsApp password is 123455."))
        self.assertNotIn("123455", runner._scrub_log_text("Enter a password 123455."))

        # Router refuses fill_field(password) at schema validation and resolver levels.
        ok, _ = validate_llm_plan({"steps": [{"action": "fill_field", "params": {"field": "password", "text": "123455"}}]})
        self.assertFalse(ok)
        ref = self.router._resolve_llm_pick({"steps": [{"tool": "fill_field", "arg": "password", "extra": "123455"}]}, raw_text="login")
        self.assertEqual(ref[0].kind, "answer")
        self.assertNotIn("123455", ref[0].raw_text)

        # Spoken password entry never calls cloud LLM and returns an explicit refusal.
        with mock.patch.object(self.brain, "ask_json") as ask_m:
            its = self.router.route_with_llm("Open WhatsApp and WhatsApp password is 123455.")
            ask_m.assert_not_called()
        self.assertEqual(its[0].kind, "answer")
        self.assertIn("password", its[0].target.lower())
        self.assertNotIn("123455", its[0].raw_text)

        its2 = self.router.route("Enter a password 123455.")
        self.assertEqual(its2[0].kind, "answer")
        self.assertNotIn("123455", its2[0].raw_text)

    def test_unclear_icelandic_clarify_guards_wait_and_history_context(self) -> None:
        self.assertTrue(is_unclear_transcript("Hvað er?"))
        self.assertFalse(is_unclear_transcript("Open anti-gravity side by side."))
        self.assertTrue(is_standalone_command("Open anti-gravity side by side."))
        self.assertFalse(is_standalone_command("Himanshu."))
        self.assertTrue(is_vague_clarify_question("What would you like me to do?"))
        self.assertFalse(is_vague_clarify_question("Which Chrome profile should I switch to?"))

        wait_it = self.router.route("Wait, wait.")
        self.assertEqual(wait_it[0].kind, "answer")
        self.assertIn("waiting", wait_it[0].target.lower())

        # Recent executed actions are exposed in LLM context so Aero doesn't deny them.
        self.router.remember_context([Intent("hotkey", target="control+s"), Intent("open_app", target="Calculator")], ok=True)
        with mock.patch("local_agent.router.get_screen_context", return_value=("", [])):
            ctx = self.router._build_llm_context("what did you just do")
        self.assertIn("Recent actions executed:", ctx)
        self.assertIn("hotkey(control+s)", ctx)
        self.assertIn("open_app(Calculator)", ctx)

    def test_open_app_detaches_lnk_launch_from_console(self) -> None:
        ex = WindowsExecutor(overlay=None, killswitch=KillSwitch(), brain=self.brain, memory=self.mem)
        it = Intent("open_app", target="Antigravity", args={"launch_target": r"C:\Users\me\Antigravity.lnk", "source": "start_menu"})
        with (
            mock.patch("local_agent.window_reuse.find_existing_app_window", return_value=None),
            mock.patch("local_agent.window_reuse.verify_launched_app", return_value=(True, "antigravity.exe")),
            mock.patch("local_agent.executor.subprocess.Popen") as popen_m,
            mock.patch.object(ex, "_wait_foreground_change", return_value=(True, "Antigravity")),
        ):
            res = ex._open_app(it)
        self.assertTrue(res.ok)
        popen_m.assert_called_once()
        args, kw = popen_m.call_args
        self.assertEqual(args[0], ["explorer.exe", r"C:\Users\me\Antigravity.lnk"])
        self.assertEqual(kw["stdin"], subprocess.DEVNULL)
        self.assertEqual(kw["stdout"], subprocess.DEVNULL)
        self.assertEqual(kw["stderr"], subprocess.DEVNULL)

    def test_whatsapp_lock_pause_resume_and_timeout(self) -> None:
        # Preserve open_app -> wait_ms -> send_message contract; lock-wait runs safely inside _send_message.
        its = self.router.route("open whatsapp and message rahul hello")
        self.assertEqual([i.kind for i in its], ["open_app", "wait_ms", "send_message"])

        notices: list[tuple[str, str]] = []
        ex = WindowsExecutor(overlay=None, killswitch=KillSwitch(), brain=self.brain, memory=self.mem, notify_fn=lambda m, l: notices.append((m, l)))
        # Screen state classifier detects App Lock vs Ready cleanly.
        with mock.patch("local_agent.executor.get_screen_context", return_value=("WhatsApp", ["Enter your password", "Unlock WhatsApp"])):
            self.assertEqual(ex._whatsapp_screen_state(), "locked")
        with mock.patch("local_agent.executor.get_screen_context", return_value=("WhatsApp", ["Search or start a new chat", "Chats"])):
            self.assertEqual(ex._whatsapp_screen_state(), "ready")

        # Pause cleanly while locked, speak notice ONCE, then auto-resume once user unlocks manually!
        with (
            mock.patch.object(ex, "_whatsapp_screen_state", side_effect=["locked", "locked", "ready"]),
            mock.patch("local_agent.executor.time.sleep"),
        ):
            ok_u, st_u = ex._wait_whatsapp_unlocked_and_ready(reply_lang="hinglish", timeout_s=5.0)
        self.assertTrue(ok_u)
        self.assertEqual(st_u, "ready")
        self.assertEqual(len(notices), 1)
        self.assertIn("locked", notices[0][0].lower())
        self.assertEqual(notices[0][1], "hinglish")

        # If killswitch stops while waiting -> abort cleanly.
        ex.killswitch.trigger("test stop")
        ok_s, st_s = ex._wait_whatsapp_unlocked_and_ready(reply_lang="en", timeout_s=5.0)
        self.assertFalse(ok_s)
        self.assertEqual(st_s, "stopped")

    def test_ai_web_sites_image_gen_nano_banana_and_clipboard_prompt(self) -> None:
        from local_agent.router import combine_clarification_reply

        # Direct image gen on Google Gemini.
        g_car = self.router.route("Can you generate car image on Google Gemini?")
        self.assertEqual(len(g_car), 1)
        self.assertEqual(g_car[0].kind, "open_url")
        self.assertEqual(g_car[0].target, "https://gemini.google.com/app")
        self.assertEqual(g_car[0].args["copy_prompt"], "Generate an image of car")

        # Missing subject asks ONCE with slot=image_prompt (nano banana -> gemini, chat gpt -> chatgpt).
        nb = self.router.route("Generate image on nano banana.")
        self.assertEqual((nb[0].kind, nb[0].args["slot"]), ("ask_user", "image_prompt"))
        self.assertIn("gemini", nb[0].args["original_text"])

        combined = combine_clarification_reply(nb[0].args["original_text"], "image_prompt", "Nature of Nature.")
        self.assertEqual(combined, "generate image of Nature on gemini")
        g_nat = self.router.route(combined)
        self.assertEqual(g_nat[0].target, "https://gemini.google.com/app")
        self.assertEqual(g_nat[0].args["copy_prompt"], "Generate an image of Nature")

        cg = self.router.route("Use chat GPT for generate image.")
        self.assertEqual((cg[0].kind, cg[0].args["slot"]), ("ask_user", "image_prompt"))
        self.assertIn("chatgpt", cg[0].args["original_text"])

        # Open aliases & ask-site shortcuts.
        self.assertEqual(self.router.route("open nano banana")[0].target, "https://gemini.google.com/app")
        self.assertEqual(self.router.route("open claude")[0].target, "https://claude.ai/")
        ask_cg = self.router.route("ask chatgpt explain recursion")
        self.assertEqual(ask_cg[0].target, "https://chatgpt.com/")
        self.assertEqual(ask_cg[0].args["copy_prompt"], "explain recursion")
        pplx = self.router.route("perplexity search quantum computing")
        self.assertIn("perplexity.ai/search?q=quantum+computing", pplx[0].target)

        # Urdu mishear of "Gemini" remains blocked as unclear.
        self.assertTrue(is_unclear_transcript("جیمنے"))

        # Executor copies prompt cleanly without auto-submitting.
        ex = WindowsExecutor(overlay=None, killswitch=KillSwitch(), brain=self.brain, memory=self.mem)
        with (
            mock.patch("local_agent.executor.webbrowser.open_new_tab", return_value=True),
            mock.patch("local_agent.executor._write_clipboard_text", return_value=True) as clip_m,
            mock.patch.object(ex, "_wait_foreground_change", return_value=(True, "Google Gemini")),
        ):
            res = ex._open_url(g_car[0])
        self.assertTrue(res.ok)
        clip_m.assert_called_once_with("Generate an image of car")
        self.assertIn("prompt copied", res.message)

    def test_camera_video_photo_and_screen_recording_routes(self) -> None:
        # Video recording opens Camera, switches to video mode, and gates actual recording with confirm=True.
        for phrase in ("Start video recording.", "record video", "video record karo", "video shoot karo"):
            its = self.router.route(phrase)
            self.assertEqual([i.kind for i in its], ["open_app", "wait_ms", "click_target", "click_target"], phrase)
            self.assertEqual(its[0].target.lower(), "camera", phrase)
            self.assertEqual(its[2].target, "Switch to video mode", phrase)
            self.assertEqual((its[3].target, its[3].confirm), ("Take video", True), phrase)

        # Screen recording start requires confirm=True; stop does not.
        sr_start = self.router.route("start screen recording")
        self.assertEqual([(i.kind, i.target, i.confirm) for i in sr_start], [("hotkey", "cmd+option+r", True)])
        sr_stop = self.router.route("stop screen recording")
        self.assertEqual([(i.kind, i.target, i.confirm) for i in sr_stop], [("hotkey", "cmd+option+r", False)])

        # Photo/selfie opens Camera without firing shutter.
        ph = self.router.route("take a selfie")
        self.assertEqual([i.kind for i in ph], ["open_app"])
        self.assertEqual(ph[0].target.lower(), "camera")

    def test_greeting_halo_and_job_portal_clarify_flow(self) -> None:
        from local_agent.router import combine_clarification_reply

        # Phonetic Whisper greeting 'Halo.' gets a friendly reply (while 'hi' stays unchanged for existing gate test).
        for g in ("Halo.", "Hello.", "Namaste"):
            its = self.router.route(g)
            self.assertEqual(its[0].kind, "answer", g)
            self.assertIn("help", its[0].target.lower(), g)

        # Standalone job portal open.
        li = self.router.route("open LinkedIn")
        self.assertEqual((li[0].kind, li[0].target), ("open_url", "https://www.linkedin.com/jobs/"))

        # Role-less "open LinkedIn and find jobs for me" asks ONCE with slot=job_role, then routes to job_search!
        jb = self.router.route("open LinkedIn and find jobs for me")
        self.assertEqual((jb[0].kind, jb[0].args["slot"]), ("ask_user", "job_role"))
        self.assertIn("linkedin", jb[0].args["original_text"])

        combined_loc = combine_clarification_reply(jb[0].args["original_text"], "job_role", "Python developer in Bangalore")
        self.assertEqual(combined_loc, "find Python developer jobs in Bangalore on linkedin")
        js = self.router.route(combined_loc)
        self.assertEqual((js[0].kind, js[0].target, js[0].args["location"]), ("job_search", "Python developer", "Bangalore"))
        self.assertIn("linkedin", js[0].args["platforms"])

    def test_pero_never_fuzzy_launches_aero_and_lock_regex_tightened(self) -> None:
        from local_agent.models import AppEntry

        idx = AppIndex()
        idx.entries["aero"] = AppEntry(name="Aero", launch_target=r"C:\Aero.lnk", source="start_menu")
        # Short fuzzy mismatch ("pero" vs "aero", ratio=0.75) MUST NOT match!
        self.assertIsNone(idx.resolve_app("pero"))
        self.assertIsNone(idx.resolve_app("Pero..."))
        r_aero = IntentRouter(idx, brain=self.brain, memory=self.mem)
        # Even exact bare "Aero" MUST NOT self-launch another Aero terminal!
        self.assertEqual(r_aero.route("Aero"), [])
        self.assertEqual(r_aero.route("Pero..."), [])

        # Tightened WhatsApp lock regex ignores casual "screen lock" / "forgot password" labels.
        ex = WindowsExecutor(overlay=None, killswitch=KillSwitch(), brain=self.brain, memory=self.mem)
        with (
            mock.patch("local_agent.executor.get_screen_context", return_value=("WhatsApp", ["Chats", "Settings", "Screen lock"])),
            mock.patch("local_agent.executor.read_screen_text", return_value=("WhatsApp", "Screen lock settings")),
        ):
            self.assertEqual(ex._whatsapp_screen_state(), "loading")
        with mock.patch("local_agent.executor.get_screen_context", return_value=("WhatsApp", ["Enter your password", "Unlock WhatsApp"])):
            self.assertEqual(ex._whatsapp_screen_state(), "locked")


if __name__ == "__main__":
    unittest.main()
