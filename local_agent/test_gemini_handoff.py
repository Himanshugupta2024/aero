"""Regression tests for Gemini Auto-Paste, Approval-Based Send & Response Reading (ZERO live submissions)."""

from __future__ import annotations

import json
import unittest

from local_agent import command_center_ui
from local_agent.gemini_handoff import GEMINI_APP_URL, GEMINI_ORIGIN, GeminiHandoffController


def _make_target(url: str = GEMINI_APP_URL, tab_id: str = "tab-1") -> dict:
    return {"id": tab_id, "url": url, "webSocketDebuggerUrl": "ws://127.0.0.1:9222/devtools/page/1"}


class TestGeminiHandoff(unittest.TestCase):
    def _ctrl(self, *, probe=None, eval_fn=None, auth=None, clipboard=None, clock=None) -> GeminiHandoffController:
        return GeminiHandoffController(
            probe_fn=probe or (lambda **_k: [_make_target()]),
            eval_fn=eval_fn or (lambda _ws, _js, **_k: (True, json.dumps({}), "")),
            auth_probe_fn=auth or (lambda **_k: {"ok": True, "captcha": False, "auth_wall": False}),
            clipboard_fn=clipboard or (lambda _t: True),
            clock_fn=clock or (lambda: 1000.0),
        )

    def test_01_cdp_unavailable_falls_back_to_clipboard(self) -> None:
        copied = []
        c = self._ctrl(probe=lambda **_k: None, clipboard=lambda t: (copied.append(t) or True))
        r = c.prepare_handoff("Summarize notes")
        self.assertFalse(r["ok"])
        self.assertEqual(r["state"], "FAILED")
        self.assertEqual(r["failure_reason"], "cdp_unavailable")
        self.assertTrue(r["fallback_clipboard"])
        self.assertEqual(copied, ["Summarize notes"])

    def test_02_wrong_browser_domain_rejected(self) -> None:
        c = self._ctrl(probe=lambda **_k: [_make_target(url="https://example.com/")])
        r = c.prepare_handoff("Hello Gemini")
        self.assertFalse(r["ok"])
        self.assertEqual(r["failure_reason"], "gemini_tab_not_found")
        r2 = c.prepare_handoff("Hello", destination_url="https://evil.example/")
        self.assertEqual(r2["failure_reason"], "wrong_destination_domain")

    def test_03_gemini_page_not_loaded_rejected(self) -> None:
        c = self._ctrl(eval_fn=lambda _w, _j, **_k: (True, json.dumps({"ready": False, "isGemini": True, "composer_count": 1}), ""))
        r = c.prepare_handoff("Hello")
        self.assertFalse(r["ok"])
        self.assertEqual(r["failure_reason"], "gemini_page_not_loaded")

    def test_04_composer_missing_and_multiple_composers_rejected(self) -> None:
        c0 = self._ctrl(eval_fn=lambda _w, _j, **_k: (True, json.dumps({"ready": True, "isGemini": True, "composer_count": 0}), ""))
        self.assertEqual(c0.prepare_handoff("Hello")["failure_reason"], "composer_missing")
        c2 = self._ctrl(eval_fn=lambda _w, _j, **_k: (True, json.dumps({"ready": True, "isGemini": True, "composer_count": 2}), ""))
        self.assertEqual(c2.prepare_handoff("Hello")["failure_reason"], "multiple_composers_detected")

    def test_05_prompt_insertion_verified_and_mismatch_rejected(self) -> None:
        # Mismatch after insert
        calls_bad = [
            (True, json.dumps({"ready": True, "isGemini": True, "composer_count": 1, "conversation_id": "/app/abc"}), ""),
            (True, json.dumps({"ok": True, "inserted": True, "readback": "CORRUPTED"}), ""),
        ]
        cb = self._ctrl(eval_fn=lambda _w, _j, **_k: calls_bad.pop(0))
        rb = cb.prepare_handoff("Hello world")
        self.assertFalse(rb["ok"])
        self.assertEqual(rb["failure_reason"], "prompt_mismatch_after_insert")
        self.assertFalse(rb["prompt_verified"])

        # Verified insertion reaches AWAITING_SEND_APPROVAL (never sends!)
        calls_ok = [
            (True, json.dumps({"ready": True, "isGemini": True, "composer_count": 1, "conversation_id": "/app/abc"}), ""),
            (True, json.dumps({"ok": True, "inserted": True, "readback": "Hello world"}), ""),
        ]
        co = self._ctrl(eval_fn=lambda _w, _j, **_k: calls_ok.pop(0))
        ro = co.prepare_handoff("Hello world")
        self.assertTrue(ro["ok"])
        self.assertEqual(ro["state"], "AWAITING_SEND_APPROVAL")
        self.assertTrue(ro["prompt_inserted"])
        self.assertTrue(ro["prompt_verified"])
        self.assertEqual(ro["send_status"], "not_sent")
        self.assertIn("PROMPT_INSERTED", ro["history"])
        self.assertIn("PROMPT_VERIFIED", ro["history"])

    def test_06_approval_security_missing_expired_changed_wrong_tab_reused_and_turbo(self) -> None:
        now = [1000.0]

        def _ready() -> GeminiHandoffController:
            seq = [
                (True, json.dumps({"ready": True, "isGemini": True, "composer_count": 1, "conversation_id": "/app/c1"}), ""),
                (True, json.dumps({"ok": True, "inserted": True, "readback": "Draft this"}), ""),
                (True, json.dumps({"ok": True, "sent": True, "conversation_id": "/app/c1"}), ""),
            ]
            return self._ctrl(eval_fn=lambda _w, _j, **_k: seq.pop(0), clock=lambda: now[0])

        # Missing token (even in turbo mode!)
        c = _ready()
        c.prepare_handoff("Draft this")
        self.assertEqual(c.approve_and_send(approval_token=None, autonomy_mode="turbo")["error"], "approval_missing")

        # Expired token
        c2 = _ready()
        c2.prepare_handoff("Draft this")
        tok2 = c2._session.approval.token  # type: ignore[union-attr]
        now[0] = 2000.0
        self.assertEqual(c2.approve_and_send(approval_token=tok2, autonomy_mode="turbo")["error"], "approval_expired")

        # Prompt changed after approval
        now[0] = 1000.0
        c3 = _ready()
        c3.prepare_handoff("Draft this")
        tok3 = c3._session.approval.token  # type: ignore[union-attr]
        self.assertEqual(c3.approve_and_send(approval_token=tok3, prompt_text="DIFFERENT")["error"], "prompt_changed_after_approval")

        # Wrong tab after approval
        c4 = _ready()
        c4.prepare_handoff("Draft this")
        tok4 = c4._session.approval.token  # type: ignore[union-attr]
        self.assertEqual(c4.approve_and_send(approval_token=tok4, tab_id="tab-other")["error"], "wrong_tab_after_approval")

        # Token reuse blocked after successful send
        c5 = _ready()
        c5.prepare_handoff("Draft this")
        tok5 = c5._session.approval.token  # type: ignore[union-attr]
        ok_send = c5.approve_and_send(approval_token=tok5, tab_id="tab-1", origin=GEMINI_ORIGIN, autonomy_mode="turbo")
        self.assertTrue(ok_send["ok"])
        self.assertEqual(ok_send["state"], "SENT")
        self.assertEqual(c5.approve_and_send(approval_token=tok5)["error"], "approval_token_reused")

    def test_07_send_timeout_marks_unknown_and_cancel_invalidates(self) -> None:
        seq = [
            (True, json.dumps({"ready": True, "isGemini": True, "composer_count": 1, "conversation_id": "/app/c9"}), ""),
            (True, json.dumps({"ok": True, "inserted": True, "readback": "Ping"}), ""),
            (False, None, "timeout"),
        ]
        c = self._ctrl(eval_fn=lambda _w, _j, **_k: seq.pop(0))
        c.prepare_handoff("Ping")
        tok = c._session.approval.token  # type: ignore[union-attr]
        rs = c.approve_and_send(approval_token=tok)
        self.assertFalse(rs["ok"])
        self.assertEqual(rs["state"], "UNKNOWN")
        self.assertEqual(rs["send_status"], "unknown")

        # Cancel invalidates token
        seq2 = [
            (True, json.dumps({"ready": True, "isGemini": True, "composer_count": 1, "conversation_id": "/app/c10"}), ""),
            (True, json.dumps({"ok": True, "inserted": True, "readback": "Cancel me"}), ""),
        ]
        cc = self._ctrl(eval_fn=lambda _w, _j, **_k: seq2.pop(0))
        cc.prepare_handoff("Cancel me")
        tok_c = cc._session.approval.token  # type: ignore[union-attr]
        rc = cc.cancel()
        self.assertEqual(rc["state"], "CANCELLED")
        self.assertFalse(cc.approve_and_send(approval_token=tok_c)["ok"])

    def test_08_response_reading_rejects_stale_and_extracts_fresh(self) -> None:
        seq = [
            (True, json.dumps({"ready": True, "isGemini": True, "composer_count": 1, "conversation_id": "/app/conv-new"}), ""),
            (True, json.dumps({"ok": True, "inserted": True, "readback": "Explain DAG"}), ""),
            (True, json.dumps({"ok": True, "sent": True, "conversation_id": "/app/conv-new"}), ""),
            (True, json.dumps({"conversation_id": "/app/conv-old", "generating": False, "text": "STALE", "url": "https://gemini.google.com/app/conv-old"}), ""),
        ]
        c = self._ctrl(eval_fn=lambda _w, _j, **_k: seq.pop(0))
        c.prepare_handoff("Explain DAG")
        c.approve_and_send(approval_token=c._session.approval.token)  # type: ignore[union-attr]
        r_stale = c.read_response()
        self.assertFalse(r_stale["ok"])
        self.assertEqual(r_stale["state"], "UNKNOWN")
        self.assertIn("stale_conversation_mismatch", r_stale["failure_reason"])

        seq2 = [
            (True, json.dumps({"ready": True, "isGemini": True, "composer_count": 1, "conversation_id": "/app/conv-2"}), ""),
            (True, json.dumps({"ok": True, "inserted": True, "readback": "Hi"}), ""),
            (True, json.dumps({"ok": True, "sent": True, "conversation_id": "/app/conv-2"}), ""),
            (True, json.dumps({"conversation_id": "/app/conv-2", "generating": False, "text": "A DAG has no cycles.", "url": "https://gemini.google.com/app/conv-2"}), ""),
        ]
        c2 = self._ctrl(eval_fn=lambda _w, _j, **_k: seq2.pop(0))
        c2.prepare_handoff("Hi", task_id="m-123")
        c2.approve_and_send(approval_token=c2._session.approval.token)  # type: ignore[union-attr]
        r_ok = c2.read_response()
        self.assertTrue(r_ok["ok"])
        self.assertEqual(r_ok["state"], "RESPONSE_RECEIVED")
        self.assertEqual(r_ok["response_text"], "A DAG has no cycles.")
        self.assertEqual(r_ok["task_id"], "m-123")
        self.assertEqual(r_ok["source_url"], "https://gemini.google.com/app/conv-2")

    def test_09_ui_panel_present_and_token_never_exposed(self) -> None:
        html = command_center_ui.COMMAND_CENTER_HTML
        for marker in ("External AI Handoff (Gemini)", "handoffStatePill", "handoffPanel", "Edit Prompt", "Cancel Handoff"):
            self.assertIn(marker, html)
        c = self._ctrl(eval_fn=lambda _w, _j, **_k: (True, json.dumps({"ready": True, "isGemini": True, "composer_count": 1, "conversation_id": "/app/c"}), ""))
        pub = c.current_status()
        self.assertNotIn("token", pub)


if __name__ == "__main__":
    unittest.main()
