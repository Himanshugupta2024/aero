"""Wave 2A regression tests for runtime reliability fixes (isolated, offline)."""

from __future__ import annotations

import asyncio
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from aero_core.safety.killswitch import KillSwitch
from local_agent import cdp_client, tray
from local_agent.brain import AeroBrain
from local_agent.mission_engine import MissionEngine
from local_agent.resources import ExecutionBudget
from local_agent.speaker import Speaker


class TestWave2ARuntime(unittest.TestCase):
    def test_killswitch_reset_clears_stopped_reason_and_last_esc(self) -> None:
        ks = KillSwitch(window_s=1.0)
        self.assertFalse(ks.on_escape(1.0))
        self.assertTrue(ks.on_escape(1.2))
        self.assertTrue(ks.stopped)
        self.assertEqual(ks.reason, "Esc pressed twice")
        ks.reset()
        self.assertFalse(ks.stopped)
        self.assertIsNone(ks.reason)
        # Single Esc after reset must NOT trigger immediately.
        self.assertFalse(ks.on_escape(1.25))

    def test_tray_uses_sys_executable_not_cmd_aero(self) -> None:
        calls: list[list[str]] = []

        def _fake_popen(cmd, **_kw):
            calls.append(list(cmd))
            return mock.Mock()

        with mock.patch.object(tray.subprocess, "Popen", side_effect=_fake_popen):
            self.assertTrue(tray._handle_action("status"))
            self.assertTrue(tray._handle_action("dashboard"))
            self.assertTrue(tray._handle_action("briefing"))
            self.assertTrue(tray._handle_action("inbox"))
            self.assertTrue(tray._handle_action("playbook:morning"))

        self.assertEqual(len(calls), 5)
        for cmd in calls:
            self.assertEqual(cmd[0], sys.executable)
            self.assertEqual(cmd[1:3], ["-m", "local_agent.cli"])
            self.assertNotIn("aero", cmd)

    def test_cdp_strict_loopback_validation_and_running_loop_safety(self) -> None:
        self.assertTrue(cdp_client._is_loopback_cdp_ws_url("ws://127.0.0.1:9222/devtools/page/1"))
        for bad in (
            "ws://127.0.0.1:9222.evil.com/devtools",
            "ws://127.0.0.1:9222@evil.com/devtools",  # secret-scan: allow
            "ws://evil.com:9222/devtools",
            "wss://127.0.0.1:9222/devtools",
            "ws://127.0.0.1/devtools",
        ):
            self.assertFalse(cdp_client._is_loopback_cdp_ws_url(bad), bad)

        async def _inside_loop() -> int:
            async def _work() -> int:
                await asyncio.sleep(0)
                return 42

            return cdp_client._run_coro_sync(_work(), timeout_s=2.0)

        self.assertEqual(asyncio.run(_inside_loop()), 42)

    def test_mission_engine_reuses_shared_pool_and_caps_hung_workers(self) -> None:
        eng = MissionEngine()
        try:
            seen_threads: list[int] = []

            def _fast_ok(_skill, _params, _ctx):
                seen_threads.append(threading.get_ident())
                return {"ok": True}

            with mock.patch.object(eng.registry, "execute", side_effect=_fast_ok):
                for _ in range(5):
                    out = eng._exec_step_with_timeout(
                        "demo.ok", {}, {}, 1.0, budget=ExecutionBudget(max_seconds=5.0)
                    )
                    self.assertTrue(out["ok"])
                pool_id = id(eng._step_pool)
                self.assertIsNotNone(eng._step_pool)
                self.assertLessEqual(len(set(seen_threads)), 4)
                eng._exec_step_with_timeout(
                    "demo.ok", {}, {}, 1.0, budget=ExecutionBudget(max_seconds=5.0)
                )
                self.assertEqual(id(eng._step_pool), pool_id)

            # Simulate 4 wedged slots: 5th call fails fast UNKNOWN without spawning more threads.
            with eng._pool_lock:
                eng._active_step_workers = 4
            sat = eng._exec_step_with_timeout(
                "demo.hung", {}, {}, 0.2, budget=ExecutionBudget(max_seconds=5.0)
            )
            self.assertFalse(sat["ok"])
            self.assertEqual(sat.get("result_state"), "UNKNOWN")
            self.assertTrue(sat.get("abandoned"))
            self.assertIn("saturated", sat["error"].lower())
        finally:
            eng.close()
        self.assertIsNone(eng._step_pool)

    def test_brain_cooldown_and_attempt_log_thread_safety(self) -> None:
        b = AeroBrain(environ={}, mode="auto")
        errors: list[Exception] = []

        def _worker(idx: int) -> None:
            try:
                for i in range(40):
                    prov = f"p{(idx + i) % 3}"
                    b._note_provider_failure(prov, "HTTP 429 rate limit")
                    _ = b._is_cooled_down(prov)
                    _ = b.active_cooldowns()
                    b._reset_attempts()
                    b._append_attempt(prov, f"err-{i}")
                    _ = b.format_unavailable_reason()
                    b._clear_cooldown(prov)
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(k,)) for k in range(6)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=5.0)
        self.assertEqual(errors, [])

    def test_speaker_reuses_async_loop_and_stops_cleanly(self) -> None:
        sp = Speaker(enabled=False, use_neural=False)
        lp1 = sp._ensure_async_loop()
        lp2 = sp._ensure_async_loop()
        self.assertIs(lp1, lp2)
        self.assertFalse(lp1.is_closed())
        sp.stop()
        time.sleep(0.05)
        self.assertTrue(lp1.is_closed())
        self.assertIsNone(sp._async_loop)


if __name__ == "__main__":
    unittest.main()
