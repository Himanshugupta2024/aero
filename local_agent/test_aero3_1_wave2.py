"""Aero 3.1 Wave 2 tests: Error Center not_understood classification, Quick Command OFF/LIVE badge & ProcessSupervisor."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from local_agent import command_center, command_center_ui
from local_agent.process_supervisor import ProcessSupervisor


class TestAero3_1Wave2(unittest.TestCase):
    def test_01_error_center_classifies_not_understood_as_unrecognized_utterance(self) -> None:
        self.assertEqual(command_center._classify_error_category("not_understood", "", "not_understood"), "unrecognized_utterance")
        errs, _hist = command_center.classify_error_events(
            audit_rows=[],
            utterance_rows=[{"ts": 1000.0, "status": "not_understood", "ok": False, "utterance": "kuch random bola", "source": "voice"}],
        )
        self.assertEqual(len(errs), 1)
        self.assertEqual(errs[0]["category"], "unrecognized_utterance")
        self.assertEqual(errs[0]["recovery_label"], "Preview Command")

    def test_02_hero_tag_defaults_off_and_updates_with_standby_state(self) -> None:
        html = command_center_ui.COMMAND_CENTER_HTML
        self.assertIn('id="heroTag" title="Actual voice worker lifecycle state">VOICE: STOPPED</span>', html)
        self.assertIn('hTag.textContent = `VOICE: ${wState}`;', html)

    def test_03_process_supervisor_lifecycle_and_orphan_pruning(self) -> None:
        now = [100.0]
        alive = {1234: True}
        with tempfile.TemporaryDirectory() as td:
            reg_path = Path(td) / "proc_reg.json"
            sup = ProcessSupervisor(
                registry_path=reg_path,
                stale_after_s=10.0,
                pid_alive_fn=lambda p: alive.get(p, False),
                clock_fn=lambda: now[0],
            )
            sup.register("voice_standby", 1234, meta={"source": "test"})
            ok_rep = sup.inspect_all()
            self.assertTrue(ok_rep["healthy"])
            self.assertTrue(ok_rep["roles"]["voice_standby"]["alive"])

            # Stale heartbeat detected honestly
            now[0] = 120.0
            st_rep = sup.inspect_all()
            self.assertFalse(st_rep["healthy"])
            self.assertEqual(st_rep["stale"], ["voice_standby"])

            # Dead PID detected as orphan and pruned without touching OS
            alive[1234] = False
            orph_rep = sup.inspect_all(prune_orphans=True)
            self.assertEqual(orph_rep["orphans"], ["voice_standby"])
            self.assertEqual(orph_rep["roles"]["voice_standby"]["status"], "orphaned")
            self.assertEqual(orph_rep["roles"]["voice_standby"]["pid"], 0)

            # Unsupported role rejected
            with self.assertRaises(ValueError):
                sup.register("chrome_browser", 9999)

    def test_04_process_supervisor_bounded_exponential_backoff(self) -> None:
        now = [1000.0]
        with tempfile.TemporaryDirectory() as td:
            sup = ProcessSupervisor(
                registry_path=Path(td) / "proc_reg.json",
                max_restarts=2,
                base_backoff_s=1.0,
                max_backoff_s=10.0,
                pid_alive_fn=lambda p: False,
                clock_fn=lambda: now[0],
            )
            f1 = sup.record_failure("voice_standby", "crash1")
            self.assertEqual(f1["status"], "backoff")
            ok1, wait1, r1 = sup.can_restart("voice_standby")
            self.assertFalse(ok1)
            self.assertEqual(r1, "backoff_active")
            self.assertAlmostEqual(wait1, 1.0, places=2)

            now[0] += 1.5
            self.assertTrue(sup.can_restart("voice_standby")[0])

            f2 = sup.record_failure("voice_standby", "crash2")
            self.assertEqual(f2["status"], "backoff")
            self.assertAlmostEqual(f2["next_restart_ts"] - now[0], 2.0, places=2)

            # 3rd failure exceeds max_restarts=2 -> degraded (no infinite restart loop)
            f3 = sup.record_failure("voice_standby", "crash3")
            self.assertEqual(f3["status"], "degraded")
            ok3, _w3, r3 = sup.can_restart("voice_standby")
            self.assertFalse(ok3)
            self.assertEqual(r3, "restart_limit_reached")


if __name__ == "__main__":
    unittest.main()
