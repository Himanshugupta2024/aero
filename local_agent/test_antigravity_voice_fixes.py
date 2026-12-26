"""Regression tests for Antigravity voice routing, file clarify, contextual refs, and STT clarify guards."""

from __future__ import annotations

import asyncio
import contextlib
import io
import math
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from aero_core.safety.killswitch import KillSwitch

from local_agent.app_index import AppEntry, AppIndex
from local_agent.memory import MemoryStore
from local_agent.models import ExecutionResult, Intent
from local_agent.router import (
    IntentRouter,
    combine_clarification_reply,
    is_corrupted_clarify_reply,
)
from local_agent.runner import _run_voice


def _make_fake_index() -> AppIndex:
    idx = AppIndex.__new__(AppIndex)
    idx.entries = {
        "antigravity": AppEntry(
            name="Antigravity",
            launch_target=r"C:\Program Files\Antigravity\Antigravity.exe",
            source="start_menu",
        ),
        "google chrome": AppEntry(
            name="Google Chrome",
            launch_target=r"C:\ProgramData\Microsoft\Windows\Start Menu\Programs\Google Chrome.lnk",
            source="start_menu",
        ),
    }
    return idx


def _silence_pcm16(dur_s: float, rate: int = 16000) -> bytes:
    return b"\x00\x00" * int(dur_s * rate)


def _tone_pcm16(dur_s: float, *, dbfs: float = -46.0, freq: float = 440.0, rate: int = 16000) -> bytes:
    amp = int(32767 * (10.0 ** (dbfs / 20.0)) * math.sqrt(2.0))
    n = int(dur_s * rate)
    return b"".join(struct.pack("<h", max(-32768, min(32767, int(amp * math.sin(2.0 * math.pi * freq * i / rate))))) for i in range(n))


def _chunk_pcm(pcm: bytes, chunk_bytes: int = 960) -> list[bytes]:
    return [pcm[i : i + chunk_bytes] for i in range(0, len(pcm), chunk_bytes) if pcm[i : i + chunk_bytes]]


class _SeqSTT:
    def __init__(self, outputs: list[str]) -> None:
        self._outputs = list(outputs)
        self.calls = 0

    async def transcribe(self, _pcm: bytes, _rate: int, *, local_only: bool = False) -> str:
        idx = self.calls
        self.calls += 1
        return self._outputs[idx] if idx < len(self._outputs) else ""


class _FakeOverlay:
    def __init__(self) -> None:
        self.statuses: list[tuple[str, str]] = []

    def start(self) -> None: pass
    def stop(self) -> None: pass
    def hide(self) -> None: pass
    def show_status(self, text: str, color: str = "") -> None: self.statuses.append((text, color))
    def show_heard(self, *_a, **_kw) -> None: pass
    def show_reply(self, *_a, **_kw) -> None: pass
    def show_action(self, *_a, **_kw) -> None: pass
    def show_transcript(self, *_a, **_kw) -> None: pass
    def set_metrics(self, *_a, **_kw) -> None: pass
    def clear(self) -> None: pass


class TestAntigravityVoiceFixes(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.mem = MemoryStore(Path(self._tmp.name) / "memory.sqlite")
        self.idx = _make_fake_index()
        self.router = IntentRouter(app_index=self.idx, memory=self.mem)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_01_file_clarification_removes_forced_pdf_and_resolves_app(self) -> None:
        merged_ag = combine_clarification_reply("open anti-gravity", "file", "Antigravity, IDE.", app_index=self.idx)
        self.assertEqual(merged_ag, "open Antigravity")
        self.assertNotIn("pdf", merged_ag.lower())

        merged_generic = combine_clarification_reply("open demo", "file", "Notes", app_index=self.idx)
        self.assertEqual(merged_generic, "open Notes")

        # Explicit PDF requests remain preserved.
        self.assertEqual(combine_clarification_reply("open doc", "file", "resume pdf", app_index=self.idx), "open resume pdf")
        self.assertEqual(combine_clarification_reply("open doc", "file", "report.pdf", app_index=self.idx), "open report.pdf")
        self.assertEqual(combine_clarification_reply("open doc", "file", "open report pdf", app_index=self.idx), "open report pdf")

    def test_02_compound_open_antigravity_and_check_ordered_steps(self) -> None:
        for phrase in ("Open Antigravity and check.", "Open anti-gravity and check", "Open Antigravity aur check karo"):
            intents = self.router.route(phrase)
            self.assertEqual([it.kind for it in intents], ["open_app", "wait_ms", "ide_inspect"], msg=phrase)
            self.assertEqual(intents[0].target, "Antigravity")
            self.assertTrue(intents[0].args.get("verify_window"))
            self.assertEqual(intents[2].target, "last_message")
            self.assertFalse(intents[2].args.get("allow_cloud"))

        # Non-IDE app also splits cleanly and verifies via read-only screen_qa.
        ch_intents = self.router.route("Open Google Chrome and check.")
        self.assertEqual([it.kind for it in ch_intents], ["open_app", "wait_ms", "screen_qa"])
        self.assertEqual(ch_intents[0].target, "Google Chrome")
        self.assertFalse(ch_intents[2].args.get("allow_cloud"))

    def test_03_contextual_references_and_stale_context_guards(self) -> None:
        self.router.remember_context([Intent("open_app", target="Antigravity")], ok=True)
        for q in (
            "Isme last mein kya hua?",
            "Iska result kya aaya?",
            "Uska latest output batao.",
            "Check karo ka batao isme last mein kya hua hai, jo last iska result aaya, kya result aaya.",
            "जो लास्ट में मेरी कमांड थी उसके बाद रिजल्ट क्या आया है?",
        ):
            its = self.router.route(q)
            self.assertEqual(its[0].kind, "ide_inspect", msg=q)
            self.assertEqual(its[0].args.get("app"), "antigravity")
            self.assertFalse(its[0].args.get("allow_cloud"))

        # Unrelated task invalidates IDE freshness (no stale Antigravity hijack).
        self.router.remember_context([Intent("job_search", target="AutoCAD")], ok=True)
        self.assertIsNone(self.router._match_contextual_result_inspect("Isme last mein kya hua?"))

        # Switching to another app replaces context cleanly.
        self.router.remember_context([Intent("open_app", target="Google Chrome")], ok=True)
        self.assertIsNone(self.router._match_contextual_result_inspect("Iska result kya aaya?"))

        # Closing Antigravity clears context cleanly.
        self.router.remember_context([Intent("open_app", target="Antigravity")], ok=True)
        self.router.remember_context([Intent("close_app", target="Antigravity")], ok=True)
        self.assertEqual(self.router.last_app, "")
        self.assertIsNone(self.router._match_contextual_result_inspect("Isme last mein kya hua?"))

    def test_04_corrupted_stt_preserves_pending_clarify_end_to_end(self) -> None:
        self.assertTrue(is_corrupted_clarify_reply("Jawab it..."))
        self.assertTrue(is_corrupted_clarify_reply("..."))
        self.assertTrue(is_corrupted_clarify_reply("uh it"))
        self.assertTrue(is_corrupted_clarify_reply("um..."))

        for valid in ("Antigravity, IDE.", "resume pdf", "5", "mohali", "yes", "no", "cancel", "rahul hello"):
            self.assertFalse(is_corrupted_clarify_reply(valid), msg=valid)

        async def _flow():
            overlay = _FakeOverlay()
            ks = KillSwitch()
            spoken: list[str] = []
            executed: list[tuple[str, str]] = []
            q: asyncio.Queue[tuple[bytes, int] | None] = asyncio.Queue()

            class _Exec:
                def __init__(self) -> None:
                    self.overlay = overlay
                    self.killswitch = ks

                def run_all(self, intents, reply_lang="en"):
                    for it in intents:
                        executed.append((it.kind, it.target))
                    return [ExecutionResult(True, f"Opened {intents[0].target}.", verified=True, action_taken=intents[-1].kind)]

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

            orig_route = self.router.route

            def _wrapped_route(t, **kw):
                if t == "open anti-gravity":
                    return [Intent("ask_user", target="Which application or file?", args={"slot": "file", "original_text": t}, raw_text=t)]
                return orig_route(t, **kw)

            steps = [
                ("open anti-gravity", "Waiting for your reply..."),
                ("Jawab it...", None),
                ("Antigravity, IDE.", "Listening..."),
                ("exit voice", None),
            ]
            stt = _SeqSTT([s[0] for s in steps])

            async def _feed() -> None:
                import time as _t

                for idx, (_, wait_st) in enumerate(steps, 1):
                    prev_len = len(overlay.statuses)
                    for c in _chunk_pcm(_silence_pcm16(0.08) + _tone_pcm16(0.45, dbfs=-46.0) + _silence_pcm16(0.55)):
                        await q.put((c, 16000))
                    deadline = _t.monotonic() + 3.0
                    while stt.calls < idx and _t.monotonic() < deadline:
                        await asyncio.sleep(0.01)
                    if wait_st is not None:
                        deadline_st = _t.monotonic() + 2.0
                        while _t.monotonic() < deadline_st and not (len(overlay.statuses) > prev_len and overlay.statuses[-1][0] == wait_st):
                            await asyncio.sleep(0.01)
                    await asyncio.sleep(0.08)
                await q.put(None)

            feeder = asyncio.create_task(_feed())
            with (
                mock.patch("local_agent.runner.UserInputMonitor") as mon_cls,
                mock.patch("local_agent.runner._active_input_device_label", return_value="IN[1] Microphone Array"),
                mock.patch("local_agent.runner.load_voice_settings", return_value={"ptt_enabled": False, "double_space": False, "barge_in_during_tts": "auto", "show_latency": False}),
                mock.patch.object(self.router, "route", side_effect=_wrapped_route),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                mon_cls.return_value.start.return_value = mon_cls.return_value
                rc = await _run_voice(
                    use_overlay=False,
                    standby=False,
                    audio_source=_stream(),
                    stt=stt,
                    router=self.router,
                    executor=_Exec(),  # type: ignore[arg-type]
                    use_llm=False,
                    speaker=_Spk(),  # type: ignore[arg-type]
                    utterance_log=Path(self._tmp.name) / "utterances.jsonl",
                )
            await feeder
            return rc, spoken, executed

        rc, spoken, executed = asyncio.run(_flow())
        self.assertEqual(rc, 0)
        self.assertTrue(any("repeat" in s.lower() or "catch" in s.lower() for s in spoken), msg=spoken)
        self.assertEqual(executed, [("open_app", "Antigravity")])

    def test_05_antigravity_screenshot_handoff_and_clarify_dedupe(self) -> None:
        from PIL import Image

        from local_agent.executor import WindowsExecutor
        from local_agent.router import Intent, combine_clarification_reply
        from local_agent.router_matchers import _match_ide_relay

        # 1. "Take screenshot and send to antigravity." routes directly (never asks ChatGPT/Gemini/Claude).
        it1 = self.router.route("Take screenshot and send to antigravity.")
        self.assertEqual(len(it1), 1)
        self.assertEqual(it1[0].kind, "screenshot_to_ai")
        self.assertEqual(it1[0].target, "antigravity")
        self.assertTrue(it1[0].confirm)

        # 2. Duplicate "send to" stripped in screenshot_dest clarification merge.
        merged = combine_clarification_reply("take screenshot and send to", "screenshot_dest", "Send to antigravity IDE.")
        self.assertEqual(merged, "take screenshot and send to antigravity")

        # 3. "Now this screenshot sent to antigravity." reuses last_screenshot and is NEVER hijacked by ide_relay.
        self.router.last_app = "Antigravity"
        shot_p = str(Path(self._tmp.name) / "shot.png")
        self.router.context_mgr.create_task(
            task_type="screenshot",
            user_intent="take screenshot",
            entities={"last_screenshot": shot_p},
        )
        self.assertIsNone(_match_ide_relay("Now this screenshot sent to antigravity.", allow_implicit_antigravity=True))
        self.assertIsNone(_match_ide_relay("Now send the screenshot to this draft.", allow_implicit_antigravity=True))

        it2 = self.router.route("Now this screenshot sent to antigravity.")
        self.assertEqual(len(it2), 1)
        self.assertEqual(it2[0].kind, "screenshot_to_ai")
        self.assertEqual(it2[0].target, "antigravity")
        self.assertTrue(it2[0].args.get("reuse_last"))
        self.assertEqual(it2[0].args.get("last_screenshot"), shot_p)

        it3 = self.router.route("Now send the screenshot to this draft.")
        self.assertEqual(len(it3), 1)
        self.assertEqual(it3[0].kind, "screenshot_to_ai")
        self.assertEqual(it3[0].target, "antigravity")

        # 4. Pure text Antigravity relay still routes to ide_relay(draft).
        ir = _match_ide_relay("read Antigravity's latest response and draft a reply", allow_implicit_antigravity=True)
        self.assertIsNotNone(ir)
        self.assertEqual(ir.kind, "ide_relay")

        # 5. Executor reuses last_screenshot, copies to clipboard, focuses Antigravity IDE (manual Ctrl+V).
        shot = Path(self._tmp.name) / "shot.png"
        Image.new("RGB", (64, 64), (16, 24, 39)).save(shot)
        ex = WindowsExecutor(memory=self.router.memory)
        with (
            mock.patch("local_agent.permission_policy.is_protected_path", return_value=(False, "")),
            mock.patch("local_agent.screen_find.write_clipboard_image_png", return_value=True) as m_cb,
            mock.patch("local_agent.window_reuse.list_visible_windows", return_value=[{"hwnd": 77, "title": "aero-public - Antigravity IDE", "proc": "Antigravity.exe"}]),
            mock.patch("local_agent.window_reuse.focus_and_restore", return_value=True) as m_foc,
        ):
            res = ex._screenshot_to_ai(
                Intent("screenshot_to_ai", target="antigravity", args={"reuse_last": True, "last_screenshot": str(shot)}),
                reply_lang="en",
            )
        self.assertTrue(res.ok and res.verified)
        self.assertEqual(res.action_taken, "screenshot_to_antigravity_handoff")
        self.assertIn("Ctrl+V", res.message)
        m_cb.assert_called_once()
        m_foc.assert_called_once_with(77)


if __name__ == "__main__":
    unittest.main()
