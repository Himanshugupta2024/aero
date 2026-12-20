"""Comprehensive mocked tests for local_agent.telegram_approval (zero live network)."""

from __future__ import annotations

import os
import unittest
import urllib.error
from typing import Any
from unittest import mock

from local_agent import telegram_approval as ta
from local_agent.skill_registry import SkillRegistry

MOCK_TOKEN = "123456789:AAHmock_bot_token_DO_NOT_LEAK_abcdefgh12345"
ALLOW_CHAT = 42424242
OTHER_CHAT = 99999999


class _FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


class TestTelegramApproval(unittest.TestCase):
    def _assert_no_token(self, obj: Any) -> None:
        blob = repr(obj)
        self.assertNotIn(MOCK_TOKEN, blob)
        self.assertNotIn(f"/bot{MOCK_TOKEN}", blob)

    def _make_callback_update(
        self,
        update_id: int,
        data: str,
        *,
        from_id: Any = ALLOW_CHAT,
        chat_id: Any = ALLOW_CHAT,
        msg_id: int | None = 77,
        cb_id: str = "cb_1",
        include_chat: bool = True,
    ) -> dict[str, Any]:
        msg: dict[str, Any] = {}
        if include_chat:
            msg["chat"] = {"id": chat_id}
        if msg_id is not None:
            msg["message_id"] = msg_id
        return {
            "update_id": update_id,
            "callback_query": {
                "id": cb_id,
                "from": {"id": from_id},
                "message": msg,
                "data": data,
            },
        }

    def test_missing_token_or_empty_allowlist_fails_closed(self) -> None:
        st_empty = ta.telegram_status(environ={})
        self.assertFalse(st_empty["ok"])
        self.assertFalse(st_empty["configured"])
        self.assertIn("TELEGRAM_BOT_TOKEN", st_empty["missing"])
        self.assertIn("TELEGRAM_ALLOWED_CHAT_IDS", st_empty["missing"])
        self.assertTrue(st_empty["setup_hint"])

        st_no_allow = ta.telegram_status(
            environ={"TELEGRAM_BOT_TOKEN": MOCK_TOKEN, "TELEGRAM_ALLOWED_CHAT_IDS": " , bad, 0 "}
        )
        self.assertFalse(st_no_allow["configured"])
        self.assertTrue(st_no_allow["token_set"])
        self.assertEqual(st_no_allow["allowlist_count"], 0)
        self.assertEqual(st_no_allow["invalid_chat_id_count"], 2)
        self._assert_no_token(st_no_allow)

        st_bad_tok_in_chats = ta.telegram_status(
            environ={"TELEGRAM_BOT_TOKEN": "", "TELEGRAM_ALLOWED_CHAT_IDS": MOCK_TOKEN}
        )
        self.assertFalse(st_bad_tok_in_chats["configured"])
        self._assert_no_token(st_bad_tok_in_chats)

        # Unconfigured bridge refuses every call with zero HTTP requests.
        post_calls: list[Any] = []
        get_calls: list[Any] = []
        bridge = ta.TelegramApprovalBridge(
            token="",
            allowed_chat_ids=[],
            http_post=lambda u, b: post_calls.append((u, b)),
            http_get=lambda u, p: get_calls.append((u, p)),
        )
        self.assertFalse(bridge.request_approval("m1", "s1", "email.send", "external_comms", {})["ok"])
        self.assertFalse(bridge.poll_updates()["ok"])
        self.assertFalse(bridge.answer_callback("cb1", "ok")["ok"])
        self.assertFalse(bridge.send_status_note("hi")["ok"])
        self.assertEqual(post_calls, [])
        self.assertEqual(get_calls, [])

        # MissionEngine approve_fn defaults to False when unconfigured.
        approve_fn = ta.make_approve_fn(bridge, ttl_s=5.0, max_polls=1)
        self.assertFalse(approve_fn({"task_id": "m1", "step_id": "s1", "skill": "email.send", "permission_tier": "external_comms"}))

    def test_token_never_leaked_in_repr_errors_or_logs(self) -> None:
        def _boom_post(url: str, _body: dict[str, Any]) -> dict[str, Any]:
            raise RuntimeError(f"Connection reset for {url} using {MOCK_TOKEN}")

        def _err_get(_url: str, _params: Any) -> dict[str, Any]:
            return {"ok": False, "description": f"Unauthorized for bot{MOCK_TOKEN}/getUpdates"}

        bridge = ta.TelegramApprovalBridge(
            token=MOCK_TOKEN,
            allowed_chat_ids=[ALLOW_CHAT],
            http_post=_boom_post,
            http_get=_err_get,
        )
        self._assert_no_token(repr(bridge))
        self._assert_no_token(bridge.status())

        with mock.patch("builtins.print") as mock_print:
            req_res = bridge.request_approval("m1", "s1", "email.send", "external_comms", {"to": "str"})
            poll_res = bridge.poll_updates()
            note_res = bridge.send_status_note(f"Note with {MOCK_TOKEN}", force=True)
        self.assertEqual(mock_print.call_count, 0)
        self.assertFalse(req_res["ok"])
        self.assertFalse(poll_res["ok"])
        self.assertFalse(note_res["ok"])
        self._assert_no_token(req_res)
        self._assert_no_token(poll_res)
        self._assert_no_token(note_res)

        # Stdlib urllib error redaction.
        with (
            mock.patch.object(ta, "httpx", None),
            mock.patch.object(
                ta.urllib.request,
                "urlopen",
                side_effect=urllib.error.URLError(f"failed https://api.telegram.org/bot{MOCK_TOKEN}/sendMessage"),
            ),
        ):
            b2 = ta.TelegramApprovalBridge(token=MOCK_TOKEN, allowed_chat_ids=[ALLOW_CHAT])
            res2 = b2.send_status_note("hello", force=True)
        self.assertFalse(res2["ok"])
        self._assert_no_token(res2)

    def test_send_inline_keyboard_scrubs_secrets_and_targets_allowlist_only(self) -> None:
        sent_posts: list[tuple[str, dict[str, Any]]] = []

        def _post(url: str, body: dict[str, Any]) -> dict[str, Any]:
            sent_posts.append((url, body))
            return {"ok": True, "result": {"message_id": 77}}

        bridge = ta.TelegramApprovalBridge(
            token=MOCK_TOKEN,
            allowed_chat_ids=[ALLOW_CHAT, -1001234567890],
            http_post=_post,
        )
        res = bridge.request_approval(
            "mission_1",
            "step_2",
            "gmail.send_draft",
            "external_comms",
            ta.summarize_params_shape({"draft_id": "d1", "body": "SECRET_BODY_VALUE_99999", "api_key": "sk-secret1234567890"}),  # secret-scan: allow
            reason=f"Sending draft password=hunter2 Bearer {MOCK_TOKEN} AIzaSyDUMMYKEYVALUE123456789012",
            ttl_s=120,
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["sent_count"], 2)
        self.assertEqual({b["chat_id"] for _u, b in sent_posts}, {ALLOW_CHAT, -1001234567890})

        body = sent_posts[0][1]
        text = body["text"]
        self.assertNotIn("SECRET_BODY_VALUE_99999", text)
        self.assertNotIn("sk-secret1234567890", text)  # secret-scan: allow
        self.assertNotIn("hunter2", text)
        self.assertNotIn("AIzaSyDUMMYKEYVALUE123456789012", text)
        self._assert_no_token(text)
        self.assertIn("draft_id:str(2c)", text)

        buttons = body["reply_markup"]["inline_keyboard"][0]
        self.assertEqual([b["text"] for b in buttons], ["Approve", "Deny"])
        for btn in buttons:
            self.assertLessEqual(len(btn["callback_data"].encode("utf-8")), 64)
        self.assertEqual(buttons[0]["callback_data"], f"ap:{res['nonce']}")
        self.assertEqual(buttons[1]["callback_data"], f"dn:{res['nonce']}")

    def test_authorized_approve_deny_replay_and_unauthorized_rejection(self) -> None:
        clk = _FakeClock(1000.0)
        updates: list[dict[str, Any]] = []

        bridge = ta.TelegramApprovalBridge(
            token=MOCK_TOKEN,
            allowed_chat_ids=[ALLOW_CHAT],
            http_post=lambda _u, _b: {"ok": True, "result": {"message_id": 77}},
            http_get=lambda _u, _p: {"ok": True, "result": list(updates)},
            clock=clk,
        )
        req = bridge.request_approval("m1", "s1", "gmail.send_draft", "external_comms", {"draft_id": "str"}, ttl_s=60)
        nonce = req["nonce"]

        # Unauthorized from.id, unauthorized chat.id, missing chat, bool ID, spoofed msg_id, malformed data.
        updates.extend([
            self._make_callback_update(1, f"ap:{nonce}", from_id=OTHER_CHAT, chat_id=ALLOW_CHAT, cb_id="u1"),
            self._make_callback_update(2, f"ap:{nonce}", from_id=ALLOW_CHAT, chat_id=OTHER_CHAT, cb_id="u2"),
            self._make_callback_update(3, f"ap:{nonce}", from_id=ALLOW_CHAT, include_chat=False, cb_id="u3"),
            self._make_callback_update(4, f"ap:{nonce}", from_id=True, chat_id=ALLOW_CHAT, cb_id="u4"),
            self._make_callback_update(5, f"ap:{nonce}", from_id=ALLOW_CHAT, chat_id=ALLOW_CHAT, msg_id=999, cb_id="u5"),
            self._make_callback_update(6, "ap:not_a_valid_nonce", from_id=ALLOW_CHAT, chat_id=ALLOW_CHAT, cb_id="u6"),
        ])
        with self.assertLogs(ta.logger.name, level="WARNING"):
            p1 = bridge.poll_updates()
        self.assertTrue(p1["ok"])
        self.assertEqual(p1["next_offset"], 7)
        self.assertEqual(
            [d["decision"] for d in p1["decisions"]],
            ["unauthorized", "unauthorized", "unauthorized", "unauthorized", "unauthorized", "not_found"],
        )

        # Legitimate nonce is STILL pending and can now be approved once!
        updates.clear()
        updates.append(self._make_callback_update(7, f"ap:{nonce}", from_id=ALLOW_CHAT, chat_id=ALLOW_CHAT, msg_id=77, cb_id="ok1"))
        p2 = bridge.poll_updates(offset=7)
        self.assertEqual(len(p2["decisions"]), 1)
        self.assertEqual(p2["decisions"][0]["decision"], "approved")
        self.assertEqual(p2["decisions"][0]["nonce"], nonce)
        self.assertEqual(p2["next_offset"], 8)

        # Replay tap (both approve and deny) MUST be rejected!
        updates.clear()
        updates.extend([
            self._make_callback_update(8, f"ap:{nonce}", cb_id="r1"),
            self._make_callback_update(9, f"dn:{nonce}", cb_id="r2"),
        ])
        p3 = bridge.poll_updates(offset=8)
        self.assertEqual([d["decision"] for d in p3["decisions"]], ["replay", "replay"])

        # Explicit deny returns "denied".
        req2 = bridge.request_approval("m2", "s2", "email.send", "external_comms", {}, ttl_s=60)
        updates.clear()
        updates.append(self._make_callback_update(10, f"dn:{req2['nonce']}", cb_id="d1"))
        p4 = bridge.poll_updates(offset=10)
        self.assertEqual(p4["decisions"][0]["decision"], "denied")

    def test_expired_nonce_rejected(self) -> None:
        clk = _FakeClock(500.0)
        updates: list[dict[str, Any]] = []
        bridge = ta.TelegramApprovalBridge(
            token=MOCK_TOKEN,
            allowed_chat_ids=[ALLOW_CHAT],
            http_post=lambda _u, _b: {"ok": True, "result": {"message_id": 77}},
            http_get=lambda _u, _p: {"ok": True, "result": list(updates)},
            clock=clk,
        )
        req = bridge.request_approval("m1", "s1", "email.send", "external_comms", {}, ttl_s=10)
        clk.advance(11.0)
        updates.append(self._make_callback_update(1, f"ap:{req['nonce']}"))
        res = bridge.poll_updates()
        self.assertEqual(res["decisions"][0]["decision"], "expired")

    def test_make_approve_fn_approve_deny_and_timeout_defaults_false(self) -> None:
        clk = _FakeClock(100.0)
        captured_posts: list[dict[str, Any]] = []
        current_nonce: dict[str, str] = {}
        poll_mode = {"mode": "approve"}

        def _post(url: str, body: dict[str, Any]) -> dict[str, Any]:
            captured_posts.append({"url": url, "body": body})
            if url.endswith("/sendMessage"):
                cb_data = body["reply_markup"]["inline_keyboard"][0][0]["callback_data"]
                current_nonce["nonce"] = cb_data.split(":", 1)[1]
                return {"ok": True, "result": {"message_id": 77}}
            return {"ok": True, "result": True}

        def _get(_url: str, _params: Any) -> dict[str, Any]:
            if poll_mode["mode"] == "approve":
                return {"ok": True, "result": [self._make_callback_update(1, f"ap:{current_nonce['nonce']}")]}
            if poll_mode["mode"] == "deny":
                return {"ok": True, "result": [self._make_callback_update(2, f"dn:{current_nonce['nonce']}")]}
            if poll_mode["mode"] == "error":
                return {"ok": False, "description": "temporary outage"}
            return {"ok": True, "result": []}

        bridge = ta.TelegramApprovalBridge(
            token=MOCK_TOKEN,
            allowed_chat_ids=[ALLOW_CHAT],
            http_post=_post,
            http_get=_get,
            clock=clk,
        )
        approve_fn = ta.make_approve_fn(
            bridge,
            ttl_s=5.0,
            poll_interval_s=0.1,
            max_polls=3,
            sleep_fn=lambda s: clk.advance(s),
            clock=clk,
        )
        req = {
            "task_id": "mission-9",
            "step_id": "s-send",
            "skill": "gmail.send_draft",
            "permission_tier": "external_comms",
            "params": {"draft_id": "d1", "body": "TOP_SECRET_DRAFT_CONTENT_777"},
            "reason": "Send drafted reply",
        }

        poll_mode["mode"] = "approve"
        self.assertTrue(approve_fn(req))
        self.assertNotIn("TOP_SECRET_DRAFT_CONTENT_777", captured_posts[0]["body"]["text"])
        self.assertTrue(any(p["url"].endswith("/answerCallbackQuery") for p in captured_posts))

        poll_mode["mode"] = "deny"
        self.assertFalse(approve_fn(req))

        poll_mode["mode"] = "timeout"
        self.assertFalse(approve_fn(req))

        poll_mode["mode"] = "error"
        self.assertFalse(approve_fn(req))

    def test_status_note_rate_limit_and_secret_scrubbing(self) -> None:
        clk = _FakeClock(200.0)
        sent: list[dict[str, Any]] = []
        bridge = ta.TelegramApprovalBridge(
            token=MOCK_TOKEN,
            allowed_chat_ids=[ALLOW_CHAT],
            http_post=lambda _u, b: (sent.append(b) or {"ok": True, "result": {"message_id": 1}}),
            clock=clk,
            min_note_interval_s=5.0,
        )
        r1 = bridge.send_status_note(f"Mission done api_key=sk-1234567890abcdef {MOCK_TOKEN}")  # secret-scan: allow
        self.assertTrue(r1["ok"])
        self.assertNotIn("sk-1234567890abcdef", sent[0]["text"])  # secret-scan: allow
        self._assert_no_token(sent[0]["text"])

        r2 = bridge.send_status_note("Second note too soon")
        self.assertFalse(r2["ok"])
        self.assertTrue(r2["rate_limited"])

        clk.advance(6.0)
        r3 = bridge.send_status_note("Allowed after cooldown")
        self.assertTrue(r3["ok"])

    def test_build_telegram_skill_specs_readonly(self) -> None:
        specs = ta.build_telegram_skill_specs()
        self.assertEqual([s.name for s in specs], ["telegram.status"])
        self.assertEqual(specs[0].permission_tier, "readonly")
        reg = SkillRegistry()
        for sp in specs:
            reg.register(sp)
        with mock.patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": "", "TELEGRAM_ALLOWED_CHAT_IDS": ""}, clear=False):
            out = reg.execute("telegram.status", {}, {})
        self.assertFalse(out["ok"])
        self.assertFalse(out["configured"])


if __name__ == "__main__":
    unittest.main()
