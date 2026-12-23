"""Dry-run & security tests for isolated native input loop (`native_input.py`)."""

from __future__ import annotations

import json
import unittest
from unittest import mock


class _FakeKillSwitch:
    def __init__(self, stopped: bool = False) -> None:
        self._stopped = stopped

    def is_triggered(self) -> bool:
        return self._stopped


class _FakeLock:
    def __init__(self, available: bool = True) -> None:
        self.available = available
        self.acquired = 0
        self.released = 0

    def acquire(self, blocking: bool = False) -> bool:
        if not self.available:
            return False
        self.acquired += 1
        return True

    def release(self) -> None:
        self.released += 1


class TestNativeInput(unittest.TestCase):
    def test_refuses_missing_policy_token(self) -> None:
        from local_agent.native_input import NativeInputClient

        sent: list[dict] = []
        client = NativeInputClient(
            send_fn=lambda obj: sent.append(obj) or True,
            enabled=True,
            kill_switch=_FakeKillSwitch(False),
            acting_lock=_FakeLock(True),
        )
        res = client.submit("click", {"x": 10, "y": 20}, policy_token=None)
        self.assertFalse(res["ok"])
        self.assertEqual(res["error"], "missing_policy_token")
        self.assertEqual(sent, [])

    def test_capture_only_disabled_mode_rejects_input(self) -> None:
        from local_agent.native_input import NativeInputClient, make_policy_token

        sent: list[dict] = []
        client = NativeInputClient(
            send_fn=lambda obj: sent.append(obj) or True,
            enabled=False,
            kill_switch=_FakeKillSwitch(False),
            acting_lock=_FakeLock(True),
        )
        tok = make_policy_token(action="click", risk_tier="low")
        res = client.submit("click", {"x": 10, "y": 20}, policy_token=tok)
        self.assertFalse(res["ok"])
        self.assertEqual(res["error"], "input_disabled")
        self.assertEqual(sent, [])

    def test_kill_switch_aborts_and_calls_release_all(self) -> None:
        from local_agent.native_input import NativeInputClient, make_policy_token

        sent: list[dict] = []
        client = NativeInputClient(
            send_fn=lambda obj: sent.append(obj) or True,
            enabled=True,
            kill_switch=_FakeKillSwitch(True),
            acting_lock=_FakeLock(True),
        )
        tok = make_policy_token(action="key_down", risk_tier="low")
        res = client.submit("key_down", {"vk": 0x10}, policy_token=tok)
        self.assertFalse(res["ok"])
        self.assertEqual(res["error"], "kill_switch_triggered")
        self.assertEqual([c["cmd"] for c in sent], ["release_all"])

    def test_acting_lock_busy_refuses_without_sending(self) -> None:
        from local_agent.native_input import NativeInputClient, make_policy_token

        sent: list[dict] = []
        client = NativeInputClient(
            send_fn=lambda obj: sent.append(obj) or True,
            enabled=True,
            kill_switch=_FakeKillSwitch(False),
            acting_lock=_FakeLock(False),
        )
        tok = make_policy_token(action="move", risk_tier="low")
        res = client.submit("move", {"x": 50, "y": 60}, policy_token=tok)
        self.assertFalse(res["ok"])
        self.assertEqual(res["error"], "acting_lock_busy")
        self.assertEqual(sent, [])

    def test_single_use_token_and_send_error_triggers_release_all(self) -> None:
        from local_agent.native_input import NativeInputClient, make_policy_token

        sent: list[dict] = []

        def fake_send(obj: dict) -> bool:
            sent.append(obj)
            return True

        lock = _FakeLock(True)
        client = NativeInputClient(
            send_fn=fake_send,
            enabled=True,
            kill_switch=_FakeKillSwitch(False),
            acting_lock=lock,
            max_queue_depth=2,
        )
        tok = make_policy_token(action="click", risk_tier="low")
        ok_res = client.submit("click", {"x": 100, "y": 200}, policy_token=tok)
        self.assertTrue(ok_res["ok"])
        self.assertEqual(sent[0]["cmd"], "input")
        self.assertEqual(sent[0]["op"], "click")
        self.assertEqual(lock.acquired, 1)
        self.assertEqual(lock.released, 1)

        # Replay of the same single-use token MUST fail.
        replay = client.submit("click", {"x": 100, "y": 200}, policy_token=tok)
        self.assertFalse(replay["ok"])
        self.assertEqual(replay["error"], "token_replayed")

        # Send failure must call release_all() unconditionally.
        calls: list[dict] = []

        def flaky_send(obj: dict) -> bool:
            calls.append(obj)
            if obj.get("cmd") == "input":
                raise OSError("broken pipe")
            return True

        c2 = NativeInputClient(
            send_fn=flaky_send,
            enabled=True,
            kill_switch=_FakeKillSwitch(False),
            acting_lock=_FakeLock(True),
        )
        tok2 = make_policy_token(action="scroll", risk_tier="low")
        fail_res = c2.submit("scroll", {"dy": -120}, policy_token=tok2)
        self.assertFalse(fail_res["ok"])
        self.assertEqual([c["cmd"] for c in calls], ["input", "release_all"])

    def test_unknown_op_rejected_and_high_risk_requires_human_approval(self) -> None:
        from local_agent.native_input import NativeInputClient, make_policy_token

        sent: list[dict] = []
        client = NativeInputClient(
            send_fn=lambda obj: sent.append(obj) or True,
            enabled=True,
            kill_switch=_FakeKillSwitch(False),
            acting_lock=_FakeLock(True),
        )
        bad_tok = make_policy_token(action="format_disk", risk_tier="low")
        r1 = client.submit("format_disk", {}, policy_token=bad_tok)
        self.assertFalse(r1["ok"])
        self.assertEqual(r1["error"], "unsupported_op")

        # Action mismatch token must fail.
        wrong_tok = make_policy_token(action="move", risk_tier="low")
        r2 = client.submit("click", {"x": 1, "y": 2}, policy_token=wrong_tok)
        self.assertFalse(r2["ok"])
        self.assertEqual(r2["error"], "token_action_mismatch")

        # High-risk token without explicit human_approved=True must fail.
        hi_tok = make_policy_token(action="unicode_text", risk_tier="high", human_approved=False)
        r3 = client.submit("unicode_text", {"text": "secret"}, policy_token=hi_tok)
        self.assertFalse(r3["ok"])
        self.assertEqual(r3["error"], "human_approval_required")


if __name__ == "__main__":
    unittest.main()
