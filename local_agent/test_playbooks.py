"""Isolated offline unit tests for Phase 9.1 Playbook Engine and Approval Inbox."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from aero_core.safety.killswitch import KillSwitch

from local_agent import cli, playbooks
from local_agent.memory import MemoryStore
from local_agent.models import ExecutionResult


class _FakeExec:
    def __init__(self, *, ks: KillSwitch | None = None, fail_actions: set[str] | None = None) -> None:
        self.killswitch = ks or KillSwitch()
        self.fail_actions = set(fail_actions or ())
        self.ran: list[str] = []

    def run_one(self, intent, reply_lang: str = "en") -> ExecutionResult:
        self.ran.append(f"{intent.kind}:{intent.target}")
        if intent.kind in self.fail_actions:
            return ExecutionResult(False, f"{intent.kind} boom", verified=True, action_taken=intent.kind)
        act = "await_send_confirm" if intent.kind == "send_message" else intent.kind
        return ExecutionResult(True, f"ran {intent.kind}:{intent.target}", verified=True, action_taken=act)


class TestPlaybooksAndInbox(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.mem = MemoryStore(path=self.root / "memory.sqlite")
        self.pb_dir = self.root / "playbooks"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_schema_validation_and_safe_var_substitution(self) -> None:
        ok, clean = playbooks.validate_playbook(playbooks.STARTER_PLAYBOOKS["coding_mode"])
        self.assertTrue(ok)
        self.assertEqual(clean["name"], "coding_mode")

        for bad in (
            None,
            {"name": "Bad Name!", "triggers": ["x"], "steps": [{"action": "system_info"}]},
            {"name": "empty_t", "triggers": [], "steps": [{"action": "system_info"}]},
            {"name": "bad_act", "triggers": ["x"], "steps": [{"action": "shell_exec", "params": {"cmd": "dir"}}]},
            {"name": "bad_url", "triggers": ["x"], "steps": [{"action": "open_url", "params": {"url": "file:///C:/a"}}]},
            {"name": "bad_err", "triggers": ["x"], "steps": [{"action": "system_info", "on_error": "ignore"}]},
            {"name": "too_many", "triggers": ["x"], "steps": [{"action": "wait_ms", "params": {"ms": 100}}] * 13},
        ):
            bad_ok, _ = playbooks.validate_playbook(bad)
            self.assertFalse(bad_ok, bad)

        # Safe placeholder substitution rejects missing vars and never executes format attributes.
        it_miss, err = playbooks.step_to_intent({"action": "open_url", "params": {"url": "{url}"}}, {})
        self.assertIsNone(it_miss)
        self.assertIn("url", err)

        it_ok, _ = playbooks.step_to_intent(
            {"action": "type_text", "params": {"text": "hi {name} {__class__}"}},
            {"name": "Himanshu"},
        )
        self.assertIsNone(it_ok)  # unresolved {__class__} treated cleanly as missing variable

        it_good, _ = playbooks.step_to_intent(
            {"action": "type_text", "params": {"text": "hi {name}"}},
            {"name": "Himanshu"},
        )
        self.assertIsNotNone(it_good)
        self.assertEqual(it_good.target, "hi Himanshu")

    def test_runner_on_error_killswitch_lock_and_approval_gating(self) -> None:
        pb = {
            "name": "mixed_flow",
            "triggers": ["mixed flow"],
            "steps": [
                {"action": "open_app", "params": {"app": "Chrome"}, "on_error": "skip"},
                {"action": "system_info", "params": {"metric": "time"}},
                {"action": "send_message", "params": {"to": "Rahul", "text": "Hi"}},
            ],
        }
        ex = _FakeExec(fail_actions={"open_app"})
        res = playbooks.run_playbook(pb, executor=ex, memory=self.mem)
        self.assertTrue(res["ok"])
        self.assertEqual(res["status"], "queued")
        # open_app failed but skipped; system_info ran; send_message queued (NEVER executed directly!).
        self.assertEqual(ex.ran, ["open_app:Chrome", "system_info:time"])
        pending = self.mem.list_approvals()
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0]["source"], "playbook:mixed_flow")
        runs = self.mem.recent_playbook_runs()
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0]["playbook"], "mixed_flow")

        # on_error="stop" halts immediately on failure.
        pb_stop = {
            "name": "stop_flow",
            "triggers": ["stop flow"],
            "steps": [
                {"action": "open_app", "params": {"app": "Chrome"}, "on_error": "stop"},
                {"action": "system_info", "params": {"metric": "time"}},
            ],
        }
        ex_stop = _FakeExec(fail_actions={"open_app"})
        res_stop = playbooks.run_playbook(pb_stop, executor=ex_stop, memory=self.mem)
        self.assertFalse(res_stop["ok"])
        self.assertEqual(res_stop["status"], "step_failed")
        self.assertEqual(ex_stop.ran, ["open_app:Chrome"])

        # Esc x2 killswitch aborts before Step 1.
        ks = KillSwitch()
        ks.trigger("Esc pressed twice")
        ex_ks = _FakeExec(ks=ks)
        res_ks = playbooks.run_playbook(pb_stop, executor=ex_ks, memory=self.mem)
        self.assertFalse(res_ks["ok"])
        self.assertEqual(res_ks["status"], "stopped")
        self.assertEqual(ex_ks.ran, [])

        # Duplicate concurrent run lock rejects second instance of same playbook name.
        entered = threading.Event()
        release = threading.Event()

        class _SlowExec(_FakeExec):
            def run_one(self, intent, reply_lang: str = "en") -> ExecutionResult:
                entered.set()
                release.wait(timeout=3.0)
                return ExecutionResult(True, "done", verified=True, action_taken=intent.kind)

        pb_slow = {"name": "slow_one", "triggers": ["slow"], "steps": [{"action": "system_info", "params": {"metric": "time"}}]}
        t = threading.Thread(target=lambda: playbooks.run_playbook(pb_slow, executor=_SlowExec(), memory=self.mem))
        t.start()
        self.assertTrue(entered.wait(timeout=2.0))
        dup = playbooks.run_playbook(pb_slow, executor=_FakeExec(), memory=self.mem)
        release.set()
        t.join(timeout=2.0)
        self.assertFalse(dup["ok"])
        self.assertEqual(dup["status"], "already_running")

    def test_approval_inbox_secrets_ttl_and_single_consume(self) -> None:
        # Secret values are blocked from Approval Inbox.
        bad_ok, bad_msg = self.mem.queue_approval("playbook:x", '{"text":"gsk_ABCDEFGHIJKLMNOPQRSTUV12"}', "send api key")
        self.assertFalse(bad_ok)
        self.assertIn("Refused", bad_msg)

        # Single-consume atomic claim blocks double-approve.
        ok, aid = self.mem.queue_approval("playbook:test", '{"kind":"system_info","target":"time","args":{}}', "check time", ttl_s=60.0)
        self.assertTrue(ok)
        c1, item1, _ = self.mem.claim_approval(aid, "approved")
        c2, item2, msg2 = self.mem.claim_approval(aid, "approved")
        self.assertTrue(c1 and item1 is not None and item1["status"] == "approved")
        self.assertFalse(c2)
        self.assertIsNone(item2)
        self.assertIn("approved", msg2)

        # Expired pending item transitions to expired and cannot be approved.
        ok_exp, aid_exp = self.mem.queue_approval("playbook:test", '{"kind":"system_info","target":"time","args":{}}', "old item", ttl_s=10.0)
        self.assertTrue(ok_exp)
        with self.mem._db() as conn:
            conn.execute("UPDATE approvals SET expires_at=? WHERE id=?", (time.time() - 5.0, aid_exp))
        ce, _, msg_e = self.mem.claim_approval(aid_exp, "approved")
        self.assertFalse(ce)
        self.assertIn("expired", msg_e)

    def test_cli_playbook_and_inbox_json(self) -> None:
        with (
            mock.patch("local_agent.playbooks.DEFAULT_PLAYBOOKS_DIR", self.pb_dir),
            mock.patch("local_agent.cli.MemoryStore", return_value=self.mem),
        ):
            out_seed = io.StringIO()
            with contextlib.redirect_stdout(out_seed):
                rc_seed = cli.main(["playbook", "seed", "--json"])
            self.assertEqual(rc_seed, 0)
            self.assertIn("coding_mode", json.loads(out_seed.getvalue())["data"]["created"])

            out_list = io.StringIO()
            with contextlib.redirect_stdout(out_list):
                rc_list = cli.main(["playbook", "list", "--json"])
            self.assertEqual(rc_list, 0)
            self.assertEqual(len(json.loads(out_list.getvalue())["data"]), 3)

            out_dry = io.StringIO()
            with contextlib.redirect_stdout(out_dry):
                rc_dry = cli.main(["playbook", "run", "study_digest", "--var", "url=https://youtube.com/watch?v=abc", "--dry-run", "--json"])
            self.assertEqual(rc_dry, 0)
            self.assertEqual(json.loads(out_dry.getvalue())["data"]["steps"][0]["status"], "would_queue")

            # Seed one pending approval, deny via CLI, verify double-deny fails.
            ok_q, aid = self.mem.queue_approval("playbook:demo", '{"kind":"system_info","target":"time","args":{}}', "check time")
            self.assertTrue(ok_q)
            out_in = io.StringIO()
            with contextlib.redirect_stdout(out_in):
                rc_in = cli.main(["inbox", "list", "--json"])
            self.assertEqual(rc_in, 0)
            self.assertEqual(json.loads(out_in.getvalue())["data"][0]["id"], aid)

            out_deny = io.StringIO()
            with contextlib.redirect_stdout(out_deny):
                rc_deny = cli.main(["inbox", "deny", aid, "--json"])
            self.assertEqual(rc_deny, 0)
            out_deny2 = io.StringIO()
            with contextlib.redirect_stdout(out_deny2):
                rc_deny2 = cli.main(["inbox", "deny", aid, "--json"])
            self.assertEqual(rc_deny2, 1)


if __name__ == "__main__":
    unittest.main()
