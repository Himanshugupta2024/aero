"""Comprehensive mocked end-to-end regression suite for the Antigravity IDE workflow.

Exercises the real production routing, executor orchestration, IDE reader/reviewer/sender,
STT/brain fallback & cooldown logic, mission budget fail-fast, killswitch handling, and
external-comms isolation — with only OS/Win32/network/LLM boundaries mocked.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import httpx

from local_agent import (
    brain as brain_mod,
    executor as executor_mod,
    ide_relay,
    ide_relay_review,
    mission_engine,
    resources,
    runner as runner_mod,
    screen_find,
    skill_registry,
    window_reuse,
)
from local_agent.brain import AeroBrain, BrainReply
from local_agent.executor import ExecutionResult, WindowsExecutor
from local_agent.intent_schema import Intent
from aero_core.safety.killswitch import KillSwitch
from local_agent.memory import MemoryStore
from local_agent.router import IntentRouter

_HAPPY_UTTERANCE = (
    "Aero, Antigravity kholo, screen par jo latest output/result aaya hai use padho, "
    "uska response likho aur Antigravity mein send kar do"
)
_CLEAN_IDE_RESPONSE = (
    "I completed the config update and kept all existing tests passing.\n"
    "Ran 4 tests in 0.12s\n"
    "OK\n"
    "Command exited with code 0"
)
_NEUTRAL_OCR_RESPONSE = (
    "Summary note: updated the configuration section as requested. Review complete."
)
_DRAFT_REPLY_TEXT = "Thanks, the config update looks clean with all 4 tests passing. Ready for the next step."


def _text_hash(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8", errors="ignore")).hexdigest()[:16]


class _FakeBrain:
    def __init__(
        self,
        *,
        reply_json: dict | None = None,
        ok: bool = True,
        error: str = "",
        last_all_failed: bool = False,
        last_error_summary: str = "",
        provider_chain_list: list[str] | None = None,
        cooled_down: set[str] | None = None,
        last_attempts: list[tuple[str, str]] | None = None,
    ) -> None:
        self.reply_json = reply_json if reply_json is not None else {
            "done_summary": "All 4 tests passed after config update.",
            "missing_or_risky": "None",
            "draft_prompt": _DRAFT_REPLY_TEXT,
        }
        self.ok = ok
        self.error = error
        self.last_all_failed = last_all_failed
        self.last_error_summary = last_error_summary
        self._chain = list(provider_chain_list or ["groq", "gemini", "ollama"])
        self._cooled = set(cooled_down or ())
        self._last_attempts = list(last_attempts or [])
        self.calls: list[str] = []

    def ask_text(self, prompt: str, **_kwargs):
        self.calls.append(prompt)
        if not self.ok:
            return BrainReply(False, "", "none", error=self.error or "provider failed")
        return BrainReply(True, json.dumps(self.reply_json), "mock")

    def ask_json(self, prompt: str, **_kwargs):
        self.calls.append(prompt)
        return None, self.last_error_summary or "all_failed"

    def provider_chain(self, *, for_vision: bool = False):
        return list(self._chain)

    def _is_cooled_down(self, provider: str) -> bool:
        return provider in self._cooled

    def active_cooldowns(self) -> dict[str, int]:
        return {p: 60 for p in self._cooled}

    def format_unavailable_reason(self, lang: str = "en") -> str:
        return f"AI unavailable: {self.last_error_summary or 'all providers failed'}"


def _make_executor(td: str, brain=None, killswitch: KillSwitch | None = None) -> WindowsExecutor:
    mem = MemoryStore(Path(td) / "memory.sqlite")
    ks = killswitch or KillSwitch()
    return WindowsExecutor(brain=brain or _FakeBrain(), memory=mem, killswitch=ks)


def _mock_probe_ok(
    text: str = _CLEAN_IDE_RESPONSE,
    *,
    conv_title: str = "Aero Fix Session",
    window_title: str = "aero-public - Antigravity",
    user_turn_count: int = 2,
    response_actions_count: int = 2,
    input_value_len: int = 0,
    chat_panel_verified: bool = True,
    used_fallback: bool = False,
    has_stop_cue: bool = False,
    approval_buttons: list[str] | None = None,
) -> dict:
    return {
        "ok": True,
        "text": text,
        "bounded_turn": True,
        "used_fallback": used_fallback,
        "has_input_box": True,
        "chat_panel_verified": chat_panel_verified,
        "window_title": window_title,
        "conversation_title": conv_title,
        "response_actions_count": response_actions_count,
        "user_turn_count": user_turn_count,
        "input_value_len": input_value_len,
        "has_stop_cue": has_stop_cue,
        "has_queued_cue": False,
        "approval_buttons": list(approval_buttons or []),
        "input_disabled": False,
        "copy_code_count": 0,
        "last_copy_index": -1,
        "truncated": False,
    }


def _make_patch_stack(
    *,
    ex: WindowsExecutor,
    ag_hwnd: int = 5050,
    ag_title: str = "aero-public - Antigravity",
    ag_proc: str = "antigravity.exe",
    state: dict,
    probe_fn,
    write_fn,
    ocr_fn=None,
    focus_fn=None,
    open_app_fn=None,
    trace: list[str] | None = None,
):
    """Build ExitStack context patches covering only OS/Win32 boundaries."""
    from contextlib import ExitStack

    stack = ExitStack()
    if ocr_fn is None:
        ocr_fn = lambda *_a, **_kw: ""

    def _default_focus(hwnd: int) -> bool:
        if trace is not None:
            trace.append("VERIFY_ANTIGRAVITY_FOREGROUND")
        state["fg_hwnd"] = int(hwnd)
        state["fg_title"] = ag_title
        return True

    def _default_open(intent: Intent) -> ExecutionResult:
        if trace is not None:
            trace.append("OPEN_APP")
        state["ag_open"] = True
        state["hwnds"] = [ag_hwnd]
        return ExecutionResult(True, "Opened Antigravity", verified=True, action_taken="open_app")

    eff_focus = focus_fn or _default_focus
    eff_open = open_app_fn or _default_open

    def _list_wins():
        if not state.get("ag_open"):
            return []
        return [{"hwnd": ag_hwnd, "title": ag_title, "proc": ag_proc, "minimized": False}]

    def _hwnd_tp(h: int):
        if int(h) == ag_hwnd and state.get("ag_open"):
            return ag_title, ag_proc
        return str(state.get("fg_title") or "Other Window"), "other.exe"

    fake_idx = SimpleNamespace(
        resolve_app=lambda _name: SimpleNamespace(name="Antigravity", launch_target="Antigravity.exe", source="mock")
    )
    ex._app_index = fake_idx

    stack.enter_context(mock.patch.object(ex, "_find_app_hwnds", side_effect=lambda _procs: list(state.get("hwnds", []))))
    stack.enter_context(mock.patch.object(ex, "_window_title_for_hwnd", side_effect=lambda h: ag_title if int(h) == ag_hwnd else ""))
    stack.enter_context(mock.patch.object(ex, "_open_app", side_effect=eff_open))
    stack.enter_context(mock.patch.object(executor_mod, "_foreground_info", side_effect=lambda: (int(state["fg_hwnd"]), str(state["fg_title"]))))
    stack.enter_context(mock.patch.object(window_reuse, "focus_and_restore", side_effect=eff_focus))
    stack.enter_context(mock.patch.object(ide_relay, "focus_and_restore", side_effect=eff_focus))
    stack.enter_context(mock.patch.object(ide_relay, "list_visible_windows", side_effect=_list_wins))
    stack.enter_context(mock.patch.object(ide_relay, "_hwnd_title_and_proc", side_effect=_hwnd_tp))
    stack.enter_context(mock.patch.object(ide_relay, "_get_foreground_hwnd", side_effect=lambda: int(state["fg_hwnd"])))
    stack.enter_context(mock.patch.object(ide_relay, "probe_ide_chat_uia", side_effect=probe_fn))
    stack.enter_context(mock.patch.object(screen_find, "probe_ide_chat_uia", side_effect=probe_fn))
    stack.enter_context(mock.patch.object(ide_relay, "write_ide_chat_input", side_effect=write_fn))
    stack.enter_context(mock.patch.object(ide_relay, "capture_window_ocr_text", side_effect=ocr_fn))
    stack.enter_context(mock.patch("time.sleep", return_value=None))
    return stack


class TestIdeWorkflowE2E(unittest.TestCase):
    def test_01_happy_path_exact_ordered_trace(self) -> None:
        """Full mocked happy path for exact Hinglish utterance verifying exact step order."""
        router = IntentRouter()
        intents = router.route(_HAPPY_UTTERANCE)
        self.assertEqual(len(intents), 1)
        intent = intents[0]
        self.assertEqual(intent.kind, "ide_relay")
        self.assertTrue(intent.args["open_if_needed"])
        self.assertTrue(intent.args["explicit_send"])

        trace: list[str] = []
        state = {"ag_open": False, "hwnds": [], "fg_hwnd": 9999, "fg_title": "Desktop", "submitted": False}

        def probe_fn(_hwnd: int, **_kw):
            if state["submitted"]:
                return _mock_probe_ok(
                    f"{_CLEAN_IDE_RESPONSE}\n{_DRAFT_REPLY_TEXT}",
                    user_turn_count=3,
                    response_actions_count=2,
                    input_value_len=0,
                )
            return _mock_probe_ok(_CLEAN_IDE_RESPONSE, user_turn_count=2, response_actions_count=2, input_value_len=0)

        def write_fn(_hwnd: int, text: str, *, submit: bool = False, **_kw):
            trace.append("TYPE_INTO_CHAT_INPUT")
            self.assertIn("config update", text.lower())
            if submit:
                trace.append("SEND")
                state["submitted"] = True
            return {"ok": True, "typed": True, "submitted": bool(submit), "method": "value_pattern", "error": "", "input_value_len": 0}

        orig_read = ide_relay.read_last_response
        orig_draft = ide_relay_review.draft_next_prompt
        orig_verify = ide_relay.verify_ide_submission

        def wrap_read(*a, **kw):
            trace.append("READ_LATEST_IDE_RESPONSE")
            out = orig_read(*a, **kw)
            self.assertNotEqual(out["state"], "terminal_detected")
            self.assertTrue(out["chat_panel_verified"])
            trace.append("CHECK_NOT_TERMINAL")
            return out

        def wrap_draft(*a, **kw):
            trace.append("DRAFT_CONTEXTUAL_REPLY")
            return orig_draft(*a, **kw)

        def wrap_verify(*a, **kw):
            trace.append("VERIFY_SUBMITTED")
            return orig_verify(*a, **kw)

        with tempfile.TemporaryDirectory() as td:
            ex = _make_executor(td)
            with _make_patch_stack(ex=ex, state=state, probe_fn=probe_fn, write_fn=write_fn, trace=trace) as stack:
                stack.enter_context(mock.patch.object(ide_relay, "read_last_response", side_effect=wrap_read))
                stack.enter_context(mock.patch.object(ide_relay_review, "draft_next_prompt", side_effect=wrap_draft))
                stack.enter_context(mock.patch.object(ide_relay, "verify_ide_submission", side_effect=wrap_verify))
                res = ex.run_one(intent)
                trace.append("REPORT_RESULT")

                self.assertEqual(res.action_taken, "await_ide_send_confirm", msg=res)
                self.assertIn("Summary:", res.message)
                self.assertIn(_DRAFT_REPLY_TEXT, res.data["draft_text"])
                self.assertEqual(
                    trace,
                    [
                        "OPEN_APP",
                        "VERIFY_ANTIGRAVITY_FOREGROUND",
                        "READ_LATEST_IDE_RESPONSE",
                        "CHECK_NOT_TERMINAL",
                        "DRAFT_CONTEXTUAL_REPLY",
                        "REPORT_RESULT",
                    ],
                )
                # Step 8-10: only after explicit confirmation does typing, submit, and verification run.
                confirm_res = ex.confirm_ide_send(res.data)

        self.assertTrue(confirm_res.ok, msg=confirm_res)
        self.assertTrue(confirm_res.verified, msg=confirm_res)
        self.assertEqual(confirm_res.action_taken, "ide_relay_sent_verified", msg=confirm_res)
        self.assertEqual(confirm_res.data["state"], "sent_verified")
        self.assertEqual(
            trace,
            [
                "OPEN_APP",
                "VERIFY_ANTIGRAVITY_FOREGROUND",
                "READ_LATEST_IDE_RESPONSE",
                "CHECK_NOT_TERMINAL",
                "DRAFT_CONTEXTUAL_REPLY",
                "REPORT_RESULT",
                "TYPE_INTO_CHAT_INPUT",
                "SEND",
                "VERIFY_SUBMITTED",
            ],
        )

    def test_02_edge_slow_boot_retries_until_ready(self) -> None:
        """Antigravity opens slowly; retries boot/UIA probe until ready."""
        calls = {"probe": 0}
        state = {"ag_open": False, "hwnds": [], "fg_hwnd": 5050, "fg_title": "aero-public - Antigravity", "submitted": False}

        def probe_fn(_hwnd: int, **_kw):
            calls["probe"] += 1
            if calls["probe"] <= 2:
                return {"ok": False, "error": "root_null", "has_input_box": False}
            return _mock_probe_ok(
                _CLEAN_IDE_RESPONSE,
                user_turn_count=3 if state["submitted"] else 2,
                input_value_len=0,
            )

        def write_fn(_hwnd: int, _text: str, *, submit: bool = False, **_kw):
            state["submitted"] = bool(submit)
            return {"ok": True, "typed": True, "submitted": bool(submit), "method": "value_pattern", "error": "", "input_value_len": 0}

        with tempfile.TemporaryDirectory() as td:
            ex = _make_executor(td)
            intent = Intent(
                "ide_relay",
                target="send",
                args={"app": "antigravity", "open_if_needed": True, "explicit_send": True, "ready_timeout_s": 5.0},
                raw_text=_HAPPY_UTTERANCE,
            )
            with _make_patch_stack(ex=ex, state=state, probe_fn=probe_fn, write_fn=write_fn):
                res = ex.run_one(intent)

        self.assertGreaterEqual(calls["probe"], 3)
        self.assertTrue(res.ok, msg=res)
        self.assertEqual(res.action_taken, "await_ide_send_confirm")
        with tempfile.TemporaryDirectory() as td2:
            ex2 = _make_executor(td2)
            with _make_patch_stack(ex=ex2, state=state, probe_fn=probe_fn, write_fn=write_fn):
                sent = ex2.confirm_ide_send(res.data)
        self.assertTrue(sent.ok, msg=sent)
        self.assertEqual(sent.action_taken, "ide_relay_sent_verified")

        # Direct reader retry verification: root_null twice then ok -> idle.
        r_calls = {"n": 0}

        def direct_probe(_hwnd: int, **_kw):
            r_calls["n"] += 1
            if r_calls["n"] <= 2:
                return {"ok": False, "error": "root_null"}
            return _mock_probe_ok(_CLEAN_IDE_RESPONSE)

        r = ide_relay.read_last_response(
            windows=[{"hwnd": 12, "title": "Demo - Antigravity", "proc": "antigravity.exe", "minimized": False}],
            uia_probe_fn=direct_probe,
            idle_timeout_s=2.0,
            poll_interval_s=0.05,
            sleep_fn=lambda _s: None,
        )
        self.assertTrue(r["ok"], msg=r)
        self.assertEqual(r["state"], "idle")
        self.assertGreaterEqual(r_calls["n"], 4)

    def test_03_edge_wrong_foreground_refocus_or_block(self) -> None:
        """Focuses Antigravity & re-verifies; blocks if wrong window persists."""
        # Subcase A: Wrong window initially, refocus succeeds.
        state_a = {"ag_open": True, "hwnds": [5050], "fg_hwnd": 8888, "fg_title": "Google Chrome", "submitted": False}
        focused = {"n": 0}

        def focus_ok(hwnd: int) -> bool:
            focused["n"] += 1
            state_a["fg_hwnd"] = int(hwnd)
            state_a["fg_title"] = "aero-public - Antigravity"
            return True

        def probe_a(_hwnd: int, **_kw):
            return _mock_probe_ok(_CLEAN_IDE_RESPONSE, user_turn_count=3 if state_a["submitted"] else 2)

        def write_a(_hwnd: int, _text: str, *, submit: bool = False, **_kw):
            state_a["submitted"] = bool(submit)
            return {"ok": True, "typed": True, "submitted": bool(submit), "method": "value_pattern", "error": "", "input_value_len": 0}

        with tempfile.TemporaryDirectory() as td:
            ex = _make_executor(td)
            intent = Intent("ide_relay", target="send", args={"app": "antigravity", "explicit_send": True}, raw_text="send reply")
            with _make_patch_stack(ex=ex, state=state_a, probe_fn=probe_a, write_fn=write_a, focus_fn=focus_ok):
                res_a = ex.run_one(intent)

        self.assertGreaterEqual(focused["n"], 1)
        self.assertTrue(res_a.ok, msg=res_a)
        self.assertEqual(res_a.action_taken, "await_ide_send_confirm")
        with tempfile.TemporaryDirectory() as td2:
            ex2 = _make_executor(td2)
            with _make_patch_stack(ex=ex2, state=state_a, probe_fn=probe_a, write_fn=write_a, focus_fn=focus_ok):
                sent_a = ex2.confirm_ide_send(res_a.data)
        self.assertTrue(sent_a.ok, msg=sent_a)
        self.assertEqual(sent_a.action_taken, "ide_relay_sent_verified")

        # Subcase B: Wrong window persists even after focus attempt -> blocked without read/draft/send.
        state_b = {"ag_open": True, "hwnds": [5050], "fg_hwnd": 8888, "fg_title": "PowerShell Terminal"}
        calls_b = {"probe": 0, "write": 0}

        with tempfile.TemporaryDirectory() as td:
            ex_b = _make_executor(td)
            intent_b = Intent("ide_relay", target="send", args={"app": "antigravity", "explicit_send": True}, raw_text="send reply")
            with _make_patch_stack(
                ex=ex_b,
                state=state_b,
                probe_fn=lambda *_a, **_kw: calls_b.__setitem__("probe", calls_b["probe"] + 1) or _mock_probe_ok(),
                write_fn=lambda *_a, **_kw: calls_b.__setitem__("write", calls_b["write"] + 1) or {"ok": True},
                focus_fn=lambda _h: False,
            ):
                res_b = ex_b.run_one(intent_b)

        self.assertFalse(res_b.ok)
        self.assertEqual(res_b.action_taken, "ide_relay_focus_failed")
        self.assertEqual(calls_b["probe"], 0)
        self.assertEqual(calls_b["write"], 0)

        # Subcase C: read_last_response refuses when foreground remains wrong.
        r_fg = ide_relay.read_last_response(
            windows=[{"hwnd": 5050, "title": "Demo - Antigravity", "proc": "antigravity.exe", "minimized": False}],
            foreground_fn=lambda: 8888,
            focus_fn=lambda _h: False,
            uia_probe_fn=lambda *_a, **_kw: _mock_probe_ok(),
            sleep_fn=lambda _s: None,
        )
        self.assertFalse(r_fg["ok"])
        self.assertEqual(r_fg["state"], "not_foreground")

    def test_04_edge_terminal_detected_never_drafts_or_sends(self) -> None:
        """Terminal output instead of verified Antigravity chat fails closed."""
        term_text = (
            "PS D:\\aero-public> pytest -q\n"
            "Command exited with code 0\n"
            "PS D:\\aero-public> git status\n"
        )
        state = {"ag_open": True, "hwnds": [5050], "fg_hwnd": 5050, "fg_title": "aero-public - Antigravity"}
        draft_called = {"n": 0}
        write_called = {"n": 0}

        with tempfile.TemporaryDirectory() as td:
            ex = _make_executor(td)
            intent = Intent("ide_relay", target="send", args={"app": "antigravity", "explicit_send": True}, raw_text=_HAPPY_UTTERANCE)
            with _make_patch_stack(
                ex=ex,
                state=state,
                probe_fn=lambda *_a, **_kw: _mock_probe_ok(term_text, chat_panel_verified=False, used_fallback=True),
                write_fn=lambda *_a, **_kw: write_called.__setitem__("n", write_called["n"] + 1) or {"ok": True},
            ) as stack:
                stack.enter_context(
                    mock.patch.object(
                        ide_relay_review,
                        "draft_next_prompt",
                        side_effect=lambda *_a, **_kw: draft_called.__setitem__("n", draft_called["n"] + 1) or {},
                    )
                )
                res = ex.run_one(intent)

        self.assertFalse(res.ok)
        self.assertEqual(res.action_taken, "ide_relay_terminal_detected", msg=res)
        self.assertEqual(res.data["state"], "terminal_detected")
        self.assertTrue(res.data["terminal_like"])
        self.assertEqual(draft_called["n"], 0)
        self.assertEqual(write_called["n"], 0)

    def test_05_edge_empty_response_fails_closed(self) -> None:
        """Empty IDE response fails closed cleanly without drafting or sending."""
        state = {"ag_open": True, "hwnds": [5050], "fg_hwnd": 5050, "fg_title": "aero-public - Antigravity"}
        draft_called = {"n": 0}
        write_called = {"n": 0}

        with tempfile.TemporaryDirectory() as td:
            ex = _make_executor(td)
            intent = Intent("ide_relay", target="send", args={"app": "antigravity", "explicit_send": True}, raw_text=_HAPPY_UTTERANCE)
            with _make_patch_stack(
                ex=ex,
                state=state,
                probe_fn=lambda *_a, **_kw: _mock_probe_ok("", chat_panel_verified=True),
                write_fn=lambda *_a, **_kw: write_called.__setitem__("n", write_called["n"] + 1) or {"ok": True},
                ocr_fn=lambda *_a, **_kw: "",
            ) as stack:
                stack.enter_context(
                    mock.patch.object(
                        ide_relay_review,
                        "draft_next_prompt",
                        side_effect=lambda *_a, **_kw: draft_called.__setitem__("n", draft_called["n"] + 1) or {},
                    )
                )
                res = ex.run_one(intent)

        self.assertFalse(res.ok)
        self.assertEqual(res.action_taken, "ide_relay_empty", msg=res)
        self.assertEqual(res.data["state"], "empty")
        self.assertEqual(draft_called["n"], 0)
        self.assertEqual(write_called["n"], 0)

    def test_06_edge_ocr_fallback_requires_confirm_no_blind_send(self) -> None:
        """Low-confidence OCR fallback drafts and returns await_ide_send_confirm (never blind-sends)."""
        state = {"ag_open": True, "hwnds": [5050], "fg_hwnd": 5050, "fg_title": "aero-public - Antigravity"}
        write_called = {"n": 0}

        with tempfile.TemporaryDirectory() as td:
            ex = _make_executor(td)
            intent = Intent(
                "ide_relay",
                target="send",
                args={"app": "antigravity", "explicit_send": True, "idle_timeout_s": 0.2},
                raw_text=_HAPPY_UTTERANCE,
            )
            with _make_patch_stack(
                ex=ex,
                state=state,
                probe_fn=lambda *_a, **_kw: {"ok": False, "error": "root_null", "has_input_box": False},
                write_fn=lambda *_a, **_kw: write_called.__setitem__("n", write_called["n"] + 1) or {"ok": True},
                ocr_fn=lambda *_a, **_kw: _NEUTRAL_OCR_RESPONSE,
            ):
                res = ex.run_one(intent)

        self.assertTrue(res.ok, msg=res)
        self.assertEqual(res.action_taken, "await_ide_send_confirm", msg=res)
        self.assertEqual(res.data["source"], "ocr")
        self.assertEqual(write_called["n"], 0, "Must never blind-send low-confidence OCR output")

    def test_07_edge_stale_response_detected(self) -> None:
        """Stale response via baseline_hash or min_response_actions_count returns stale & ok=False."""
        old_text = "Previous reply that should be rejected as stale."
        old_hash = _text_hash(ide_relay.redact_relay_text(old_text))
        wins = [{"hwnd": 5050, "title": "aero-public - Antigravity", "proc": "antigravity.exe", "minimized": False}]

        r_hash = ide_relay.read_last_response(
            windows=wins,
            baseline_hash=old_hash,
            idle_timeout_s=0.1,
            poll_interval_s=0.05,
            uia_probe_fn=lambda *_a, **_kw: _mock_probe_ok(old_text, response_actions_count=3),
            sleep_fn=lambda _s: None,
        )
        self.assertFalse(r_hash["ok"])
        self.assertEqual(r_hash["state"], "stale")
        self.assertTrue(r_hash["is_stale"])

        r_count = ide_relay.read_last_response(
            windows=wins,
            min_response_actions_count=4,
            idle_timeout_s=0.1,
            poll_interval_s=0.05,
            uia_probe_fn=lambda *_a, **_kw: _mock_probe_ok("Fresh text", response_actions_count=2),
            sleep_fn=lambda _s: None,
        )
        self.assertFalse(r_count["ok"])
        self.assertEqual(r_count["state"], "stale")
        self.assertTrue(r_count["is_stale"])

    def test_08_edge_groq_fails_gemini_succeeds_stt_and_brain(self) -> None:
        """Groq 429/ReadTimeout falls back cleanly to Gemini in BOTH HybridSTT and AeroBrain."""
        with tempfile.TemporaryDirectory() as td:
            b = AeroBrain(config_path=Path(td) / "brain.json")
            b._env_overrides = {"groq": "gsk_mock_key_1234", "gemini": "AIza_mock_key_1234"}
            with (
                mock.patch.object(b, "load_config", return_value={
                    "mode": "auto",
                    "cloud_first": "groq",
                    "groq_model": "llama-3.3-70b-versatile",
                    "gemini_model": "gemini-2.5-flash",
                    "openrouter_model": "openrouter/auto",
                    "ollama_model": "qwen2.5:3b",
                    "ollama_url": "http://127.0.0.1:11434",
                }),
                mock.patch.object(b, "get_key", side_effect=lambda p: {"groq": "gsk_mock_123456", "gemini": "AIza_mock_123456"}.get(p, "")),
            ):
                # 1) _http_post_raw preserves empty ReadTimeout exception name (never "").
                fake_client = mock.Mock()
                fake_client.post.side_effect = httpx.ReadTimeout("")
                with mock.patch.object(brain_mod, "_get_http_client", return_value=fake_client):
                    code, data, err = brain_mod._http_post_raw("https://example.invalid", {}, b"{}", secrets=("gsk_mock_123456",))
                self.assertEqual(code, 0)
                self.assertIsNone(data)
                self.assertEqual(err, "ReadTimeout")

                # 2) HybridSTT: Groq fails with empty ReadTimeout -> Gemini succeeds; separate cooldown only.
                with (
                    mock.patch.object(b, "transcribe_audio_groq", return_value=BrainReply(False, "", "groq", error="ReadTimeout")),
                    mock.patch.object(b, "transcribe_audio", return_value=BrainReply(True, "Antigravity kholo", "gemini")),
                ):
                    local_fb = mock.Mock()
                    local_fb.transcribe = mock.AsyncMock(return_value="local fallback")
                    stt = runner_mod.HybridSTT(brain=b, fallback=local_fb)
                    txt = asyncio.run(stt.transcribe(b"\x00" * 1600, 16000))

                self.assertEqual(txt, "Antigravity kholo")
                self.assertEqual(stt.last_provider, "gemini")
                self.assertEqual(stt.last_fallback_reason, "groq:timeout")
                self.assertGreater(stt._groq_cooldown_until, 0.0)
                self.assertNotIn("groq", b._cooldown_until)

                # 3) AeroBrain reasoning: Groq HTTP 429 -> sets brain cooldown -> Gemini succeeds.
                with (
                    mock.patch.object(b, "_call_groq", return_value=BrainReply(False, "", "groq", error="HTTP 429: rate limit exceeded")),
                    mock.patch.object(b, "_call_gemini", return_value=BrainReply(True, "Gemini reply ok", "gemini")),
                ):
                    rep = b.ask_text("Summarize output", task_type="general")

                self.assertTrue(rep.ok)
                self.assertEqual(rep.provider, "gemini")
                self.assertEqual(rep.text, "Gemini reply ok")
                self.assertIn("groq", b._cooldown_until)

    def test_09_edge_cloud_fails_local_fallback_and_openrouter_empty_cooldown(self) -> None:
        """Cloud providers fail -> local Whisper STT + Ollama (or honest ai_unavailable) + OpenRouter cooldown."""
        with tempfile.TemporaryDirectory() as td:
            b = AeroBrain(config_path=Path(td) / "brain.json")
            cfg = {
                "mode": "auto",
                "cloud_first": "groq",
                "groq_model": "llama-3.3-70b-versatile",
                "gemini_model": "gemini-2.5-flash",
                "openrouter_model": "openrouter/auto",
                "ollama_model": "qwen2.5:3b",
                "ollama_url": "http://127.0.0.1:11434",
            }
            keys = {"groq": "gsk_mock_999999", "gemini": "AIza_mock_999999", "openrouter": "sk-or-v1-mock999999"}
            with (
                mock.patch.object(b, "load_config", return_value=cfg),
                mock.patch.object(b, "get_key", side_effect=lambda p: keys.get(p, "")),
            ):
                # OpenRouter empty output triggers 60s cooldown.
                b._note_provider_failure("openrouter", "no text returned from openrouter")
                self.assertGreaterEqual(b.active_cooldowns().get("openrouter", 0), 50)
                b._clear_cooldown("openrouter")

                # STT: both Groq & Gemini fail -> local Whisper used.
                with (
                    mock.patch.object(b, "transcribe_audio_groq", return_value=BrainReply(False, "", "groq", error="HTTP 429")),
                    mock.patch.object(b, "transcribe_audio", return_value=BrainReply(False, "", "gemini", error="ConnectError")),
                ):
                    local_fb = mock.Mock()
                    local_fb.transcribe = mock.AsyncMock(return_value="local transcript ok")
                    stt = runner_mod.HybridSTT(brain=b, fallback=local_fb)
                    out = asyncio.run(stt.transcribe(b"\x00" * 1600, 16000))

                self.assertEqual(out, "local transcript ok")
                self.assertEqual(stt.last_provider, "local")
                local_fb.transcribe.assert_awaited_once()

                # Reasoning: cloud fails -> Ollama succeeds.
                with (
                    mock.patch.object(b, "_call_groq", return_value=BrainReply(False, "", "groq", error="HTTP 429")),
                    mock.patch.object(b, "_call_gemini", return_value=BrainReply(False, "", "gemini", error="HTTP 503")),
                    mock.patch.object(b, "_call_openrouter", return_value=BrainReply(False, "", "openrouter", error="empty_output")),
                    mock.patch.object(brain_mod.resources, "can_run_local_llm", return_value=(True, "ok")),
                    mock.patch.object(b, "_call_ollama", return_value=BrainReply(True, "local ollama answer", "ollama")),
                ):
                    rep_local = b.ask_text("hello")
                self.assertTrue(rep_local.ok)
                self.assertEqual(rep_local.provider, "ollama")
                self.assertIn("openrouter", b._cooldown_until)

                # Reasoning: cloud + Ollama all fail -> honest last_all_failed + executor ai_unavailable.
                b._clear_cooldown("groq")
                b._clear_cooldown("gemini")
                b._clear_cooldown("openrouter")
                with (
                    mock.patch.object(b, "_call_groq", return_value=BrainReply(False, "", "groq", error="HTTP 429")),
                    mock.patch.object(b, "_call_gemini", return_value=BrainReply(False, "", "gemini", error="HTTP 503")),
                    mock.patch.object(b, "_call_openrouter", return_value=BrainReply(False, "", "openrouter", error="empty_output")),
                    mock.patch.object(brain_mod.resources, "can_run_local_llm", return_value=(False, "ollama offline")),
                ):
                    rep_none = b.ask_text("hello")
                self.assertFalse(rep_none.ok)
                self.assertTrue(b.last_all_failed)

                # Verify _ide_relay surfaces honest error if contextual draft fails when brain reports failure.
                ex = _make_executor(td, brain=b)
                state = {"ag_open": True, "hwnds": [5050], "fg_hwnd": 5050, "fg_title": "aero-public - Antigravity"}
                with (
                    _make_patch_stack(
                        ex=ex,
                        state=state,
                        probe_fn=lambda *_a, **_kw: _mock_probe_ok(_CLEAN_IDE_RESPONSE),
                        write_fn=lambda *_a, **_kw: {"ok": True},
                    ),
                    mock.patch.object(
                        ide_relay_review,
                        "draft_next_prompt",
                        return_value={"ok": False, "draft_prompt": "", "draft_hash": "", "llm_error": "", "error": ""},
                    ),
                ):
                    res_fail = ex.run_one(Intent("ide_relay", target="draft", args={"app": "antigravity"}, raw_text="draft reply"))
                self.assertFalse(res_fail.ok)
                self.assertEqual(res_fail.action_taken, "ide_relay_draft_failed")
                self.assertIn("unavailable", res_fail.message.lower())

    def test_10_edge_mission_budget_no_cooldown_burn_no_false_completed(self) -> None:
        """mission_engine.run_agentic skips cooled-down calls and blocks COMPLETED on last_all_failed."""
        with tempfile.TemporaryDirectory() as td:
            store = mission_engine.TaskStateStore(Path(td) / "tasks.sqlite")

            # 1) All providers cooled down -> llm_calls_used stays 0, fails fast honestly.
            cooled_brain = _FakeBrain(
                provider_chain_list=["groq", "gemini"],
                cooled_down={"groq", "gemini"},
                last_error_summary="groq(60s), gemini(60s)",
            )
            eng1 = mission_engine.MissionEngine(store=store, brain=cooled_brain)
            b1 = resources.ExecutionBudget(max_llm_calls=3, max_steps=3, max_seconds=15.0)
            out1 = eng1.run_agentic("check status", budget=b1)
            self.assertEqual(out1["status"], "FAILED")
            self.assertEqual(b1.llm_calls_used, 0)
            self.assertEqual(cooled_brain.calls, [])

            # 2) Brain returns {"decision": "done"} while last_all_failed=True -> NEVER COMPLETED.
            class _DoneOnFailBrain(_FakeBrain):
                def ask_json(self, prompt: str, **_kwargs):
                    self.calls.append(prompt)
                    return {"decision": "done", "summary": "fake done"}, "none"

            bad_brain = _DoneOnFailBrain(last_all_failed=True, last_error_summary="HTTP 429: all failed")
            eng2 = mission_engine.MissionEngine(store=store, brain=bad_brain)
            b2 = resources.ExecutionBudget(max_llm_calls=2, max_steps=2, max_seconds=15.0)
            out2 = eng2.run_agentic("finish task", budget=b2)
            self.assertEqual(out2["status"], "FAILED")
            self.assertNotEqual(out2["status"], "COMPLETED")

    def test_11_edge_killswitch_esc_x2_cancels_without_typing_or_sending(self) -> None:
        """KillSwitch.stopped (Esc x2) cancels cleanly with zero typing/sending."""
        ks = KillSwitch()
        ks.trigger("esc_x2")
        self.assertTrue(ks.stopped)
        write_called = {"n": 0}
        state = {"ag_open": True, "hwnds": [5050], "fg_hwnd": 5050, "fg_title": "aero-public - Antigravity"}

        with tempfile.TemporaryDirectory() as td:
            ex = _make_executor(td, killswitch=ks)
            intent = Intent("ide_relay", target="send", args={"app": "antigravity", "explicit_send": True}, raw_text=_HAPPY_UTTERANCE)
            with _make_patch_stack(
                ex=ex,
                state=state,
                probe_fn=lambda *_a, **_kw: _mock_probe_ok(_CLEAN_IDE_RESPONSE),
                write_fn=lambda *_a, **_kw: write_called.__setitem__("n", write_called["n"] + 1) or {"ok": True},
            ):
                res = ex.run_one(intent)

        self.assertFalse(res.ok)
        self.assertEqual(res.action_taken, "ide_relay_cancelled")
        self.assertEqual(write_called["n"], 0)

        # Mid-flight killswitch right inside send_ide_reply cancels without calling writer.
        ks2 = KillSwitch()
        ks2.trigger("esc_x2")
        s_res = ide_relay.send_ide_reply(
            5050,
            "draft reply",
            draft_hash=_text_hash("draft reply"),
            explicit_send=True,
            killswitch=ks2,
            write_fn=lambda *_a, **_kw: write_called.__setitem__("n", write_called["n"] + 1) or {"ok": True},
            probe_fn=lambda *_a, **_kw: _mock_probe_ok(_CLEAN_IDE_RESPONSE),
        )
        self.assertFalse(s_res["ok"])
        self.assertEqual(s_res["state"], "cancelled")
        self.assertEqual(write_called["n"], 0)

    def test_12_safety_negated_send_confirm_reverify_and_external_isolation(self) -> None:
        """Negated send awaits confirm, confirm_ide_send re-verifies bindings, and external comms stay isolated."""
        router = IntentRouter()

        # A) Negated send -> explicit_send=False -> await_ide_send_confirm, never auto-sends.
        neg_its = router.route("Antigravity ka latest output padho aur reply draft only, mat bhejo")
        self.assertEqual(len(neg_its), 1)
        neg_it = neg_its[0]
        self.assertEqual(neg_it.kind, "ide_relay")
        self.assertFalse(neg_it.args["explicit_send"])

        write_called = {"n": 0}
        state = {"ag_open": True, "hwnds": [5050], "fg_hwnd": 5050, "fg_title": "aero-public - Antigravity", "submitted": False}

        def write_fn(_hwnd: int, _text: str, *, submit: bool = False, **_kw):
            write_called["n"] += 1
            state["submitted"] = bool(submit)
            return {"ok": True, "typed": True, "submitted": bool(submit), "method": "value_pattern", "error": "", "input_value_len": 0}

        with tempfile.TemporaryDirectory() as td:
            ex = _make_executor(td)
            with _make_patch_stack(
                ex=ex,
                state=state,
                probe_fn=lambda *_a, **_kw: _mock_probe_ok(
                    _CLEAN_IDE_RESPONSE,
                    user_turn_count=3 if state["submitted"] else 2,
                ),
                write_fn=write_fn,
            ):
                res_neg = ex.run_one(neg_it)
                self.assertTrue(res_neg.ok, msg=res_neg)
                self.assertEqual(res_neg.action_taken, "await_ide_send_confirm")
                self.assertEqual(write_called["n"], 0)

                pending = dict(res_neg.data)
                # B) Tampered draft_hash -> blocked.
                bad_hash_res = ex.confirm_ide_send({**pending, "draft_hash": "deadbeefdeadbeef"})
                self.assertFalse(bad_hash_res.ok)
                self.assertEqual(bad_hash_res.action_taken, "ide_relay_blocked")
                self.assertEqual(write_called["n"], 0)

                # C) Wrong conversation_title -> blocked.
                bad_title_res = ex.confirm_ide_send({**pending, "conversation_title": "Different Chat Session"})
                self.assertFalse(bad_title_res.ok)
                self.assertEqual(bad_title_res.action_taken, "ide_relay_blocked")
                self.assertEqual(write_called["n"], 0)

                # D) Missing pinned_hwnd -> blocked.
                bad_hwnd_res = ex.confirm_ide_send({**pending, "pinned_hwnd": 0})
                self.assertFalse(bad_hwnd_res.ok)
                self.assertEqual(bad_hwnd_res.action_taken, "ide_relay_blocked")
                self.assertEqual(write_called["n"], 0)

                # E) Exact matching pending slot -> sends and verifies.
                ok_confirm = ex.confirm_ide_send(pending)
                self.assertTrue(ok_confirm.ok, msg=ok_confirm)
                self.assertEqual(ok_confirm.action_taken, "ide_relay_sent_verified")
                self.assertEqual(write_called["n"], 1)

        # F) External-comms isolation: email/WhatsApp/social never route to ide_relay.
        for ext_cmd in (
            "Antigravity ka latest output padho aur WhatsApp par bhej do",
            "Antigravity ka latest output email kar do",
            "Antigravity ka latest output Gmail se send kar do",
            "Antigravity ka latest result LinkedIn par send kar do",
            "Antigravity ka latest output padho aur Instagram DM mein bhej do",
            "Antigravity ka latest output Slack par bhej do",
        ):
            for it in router.route(ext_cmd):
                self.assertNotEqual(it.kind, "ide_relay", msg=f"External comms leaked to ide_relay: {ext_cmd}")

        # G) Skill registry ide.type_and_send refuses explicit_send=False.
        reg = skill_registry.build_default_registry()
        refused = reg.execute(
            "ide.type_and_send",
            {
                "pinned_hwnd": 5050,
                "text": "Should not send",
                "draft_hash": _text_hash("Should not send"),
                "explicit_send": False,
                "expected_title": "Aero Fix Session",
            },
            {},
        )
        self.assertFalse(refused["ok"])
        self.assertEqual(refused["state"], "blocked")
        self.assertIn("explicit_send", refused["error"].lower())

    def test_13_side_by_side_antigravity_ide_preferred_confirm_first_and_safety(self) -> None:
        """Antigravity IDE.exe is strictly preferred over Antigravity.exe; confirm-first phrases never auto-send."""
        # A) Side-by-side exe preference.
        both = [
            {"hwnd": 1001, "title": "Main App - Antigravity", "proc": "Antigravity.exe", "minimized": False},
            {"hwnd": 2002, "title": "aero-public - Antigravity IDE", "proc": "Antigravity IDE.exe", "minimized": False},
        ]
        win, status, _why, _cands = ide_relay.resolve_bound_ide_window(windows=both)
        self.assertEqual(status, "ok")
        self.assertIsNotNone(win)
        self.assertEqual(win["hwnd"], 2002)
        self.assertEqual(win["proc"], "Antigravity IDE.exe")

        # B) Confirm-first Hinglish/English phrases set explicit_send=False.
        router = IntentRouter()
        for phrase in (
            "Antigravity ka latest output padho aur draft dikhake bhej do",
            "Antigravity ka latest response read karo, pehle dikhao phir send karo",
            "Antigravity output padho aur confirm karke reply bhejo",
        ):
            its = router.route(phrase)
            self.assertEqual(len(its), 1, msg=phrase)
            self.assertEqual(its[0].kind, "ide_relay", msg=phrase)
            self.assertFalse(its[0].args["explicit_send"], msg=phrase)

        # C) verify_ide_submission rejects empty conversation_title unless window title AND prefix match.
        v_miss = ide_relay.verify_ide_submission(
            2002,
            "Hello Aero IDE reply",
            prev_user_turn_count=1,
            expected_title="Aero Fix Session",
            expected_win_title="Other Workspace",
            probe_fn=lambda *_a, **_kw: {
                "ok": True,
                "conversation_title": "",
                "input_value_len": 0,
                "user_turn_count": 2,
                "has_stop_cue": True,
                "text": "streaming...",
            },
            timeout_s=0.1,
            sleep_fn=lambda _s: None,
        )
        self.assertFalse(v_miss["verified"])
        self.assertEqual(v_miss["reason"], "window_title_missing")

        v_ok = ide_relay.verify_ide_submission(
            2002,
            "Hello Aero IDE reply",
            prev_user_turn_count=1,
            expected_title="Aero Fix Session",
            expected_win_title="Aero Fix Session - Antigravity IDE",
            probe_fn=lambda *_a, **_kw: {
                "ok": True,
                "window_title": "Aero Fix Session - Antigravity IDE",
                "conversation_title": "",
                "input_value_len": 0,
                "user_turn_count": 2,
                "has_stop_cue": False,
                "text": "Hello Aero IDE reply",
            },
            timeout_s=0.1,
            sleep_fn=lambda _s: None,
        )
        self.assertTrue(v_ok["verified"])

        # D) _clipboard_ai blocks sensitive windows before reading clipboard or calling cloud AI.
        with tempfile.TemporaryDirectory() as td:
            spy_brain = _FakeBrain()
            ex = _make_executor(td, brain=spy_brain)
            with mock.patch.object(executor_mod, "_foreground_info", return_value=(77, "Bitwarden - Vault Password")):
                res_clip = ex.run_one(Intent("clipboard_ai", target="summarize"))
            self.assertFalse(res_clip.ok)
            self.assertEqual(res_clip.action_taken, "clipboard_ai_blocked_sensitive")
            self.assertEqual(spy_brain.calls, [])

        # E) redact_spoken_secrets scrubs bare API keys via brain.scrub_secrets.
        from local_agent.router import redact_spoken_secrets

        self.assertNotIn("gsk_FAKEKEY1234567890abcdef", redact_spoken_secrets("check gsk_FAKEKEY1234567890abcdef"))

        # F) mission_engine treats unexpected exception as UNKNOWN/abandoned, keeps in_flight, never retries.
        calls = {"n": 0}
        reg = skill_registry.SkillRegistry()

        def _boom(_p: dict, _c: dict) -> dict:
            calls["n"] += 1
            raise RuntimeError("socket dropped after commit")

        reg.register(
            skill_registry.SkillSpec(
                name="files.flaky_write",
                group="files",
                description="Test exception UNKNOWN",
                input_schema={},
                output_schema={"ok": "bool"},
                permission_tier="reversible_local",
                requires_online=False,
                resource_class="light",
                timeout_s=2.0,
                idempotent=False,
                verifier="result_ok",
                handler=_boom,
            )
        )
        with tempfile.TemporaryDirectory() as td:
            store = mission_engine.TaskStateStore(Path(td) / "missions.sqlite")
            eng = mission_engine.MissionEngine(store=store, registry=reg)
            m = eng.create_and_plan(
                "flaky write",
                explicit_steps=[{"step_id": "s1", "skill": "files.flaky_write", "params": {}, "max_retries": 2}],
            )
            r1 = eng.run_mission(m["task_id"])
            self.assertEqual(r1["steps"][0]["status"], "abandoned")
            self.assertEqual(r1["steps"][0]["output"].get("result_state"), "UNKNOWN")
            self.assertEqual(calls["n"], 1)
            r2 = eng.run_mission(m["task_id"])
            self.assertEqual(r2["steps"][0]["status"], "abandoned")
            self.assertEqual(calls["n"], 1)

        # G) confirm_whatsapp_send rejects title-spoofed non-WhatsApp process.
        with tempfile.TemporaryDirectory() as td:
            ex_wa = _make_executor(td)
            with (
                mock.patch.object(executor_mod, "_foreground_info", return_value=(88, "WhatsApp - Notepad")),
                mock.patch.object(screen_find, "_hwnd_title_and_proc", return_value=("WhatsApp - Notepad", "notepad.exe")),
                mock.patch.object(ex_wa, "_focus_app", return_value=ExecutionResult(False, "not open")),
                mock.patch.object(ex_wa, "_press_combo") as mk_press,
                mock.patch("time.sleep", return_value=None),
            ):
                wa_res = ex_wa.confirm_whatsapp_send("Rahul")
            self.assertFalse(wa_res.ok)
            self.assertEqual(wa_res.action_taken, "send_cancelled")
            mk_press.assert_not_called()

        # H) Minimized window (IsIconic==True) refused by both write_ide_chat_input and capture_window_ocr_text.
        with (
            mock.patch.object(screen_find.ctypes.windll.user32, "IsIconic", return_value=1),
            mock.patch.object(screen_find, "_hwnd_title_and_proc", return_value=("aero-public - Antigravity IDE", "antigravity ide.exe")),
        ):
            w_min = screen_find.write_ide_chat_input(999, "hello", submit=True)
            o_min = screen_find.capture_window_ocr_text(999)
        self.assertFalse(w_min["ok"])
        self.assertEqual(w_min["error"], "window_minimized")
        self.assertEqual(o_min, "")


if __name__ == "__main__":
    unittest.main()
