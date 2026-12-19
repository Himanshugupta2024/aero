"""Headless unit tests for Aero 2.0 — P3 Desktop Experience."""

from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from aero_core.safety.killswitch import KillSwitch

from local_agent import desktop_state, file_ops, quick_bar, tray
from local_agent.app_index import AppIndex
from local_agent.brain import AeroBrain
from local_agent.executor import ExecutionResult
from local_agent.memory import MemoryStore
from local_agent.models import Intent
from local_agent.overlay import OverlayUI
from local_agent.resources import ResourceSnapshot
from local_agent.router import IntentRouter


class TestDesktopExperienceP3(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.mem = MemoryStore(path=self.root / "m.sqlite")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_01_desktop_state_roundtrip_scrub_corrupt_and_stale(self) -> None:
        sp = self.root / "desktop_state.json"
        ok = desktop_state.publish_desktop_state("Active — Listening... sk-1234567890abcdefghijklmnop", "#22c55e", path=sp)
        self.assertTrue(ok)
        raw_txt = sp.read_text(encoding="utf-8")
        self.assertNotIn("sk-1234567890abcdefghijklmnop", raw_txt)

        snap = desktop_state.read_desktop_state(path=sp, standby_alive=True, stale_after_s=20.0)
        self.assertEqual(snap["state"], "listening")
        self.assertTrue(snap["standby_running"])
        self.assertEqual(snap["color"], "#22c55e")

        # Stale state with no standby mutex degrades cleanly to Standby OFF.
        old_ts = time.time() - 60.0
        sp.write_text(json.dumps({"state": "listening", "label": "Active — Listening...", "color": "#22c55e", "ts": old_ts}), encoding="utf-8")
        stale = desktop_state.read_desktop_state(path=sp, standby_alive=False, stale_after_s=20.0)
        self.assertEqual(stale["label"], "Standby OFF")
        self.assertFalse(stale["standby_running"])

        # Corrupt JSON degrades safely instead of crashing UI polling.
        sp.write_text("{bad json", encoding="utf-8")
        bad = desktop_state.read_desktop_state(path=sp, standby_alive=False)
        self.assertEqual(bad["label"], "Standby OFF")

    def test_02_classify_status_state_mappings(self) -> None:
        cases = {
            "Standby: Hey Aero": "standby",
            "Active — Listening...": "listening",
            "Active — Push-to-Talk": "listening",
            "Transcribing...": "transcribing",
            "Speaking...": "speaking",
            "Confirm? Say Yes/No": "confirm",
            "Stopped (Esc x2)": "stopped",
            "AI providers unavailable": "error",
            "Opening Chrome...": "acting",
            "": "idle",
        }
        for label, want in cases.items():
            with self.subTest(label=label):
                self.assertEqual(desktop_state.classify_status_state(label), want)

    def test_03_remote_stop_single_consume_and_expiry(self) -> None:
        sig = self.root / "stop.signal"
        self.assertTrue(desktop_state.request_remote_stop(reason="Control Bar Stop", path=sig))
        self.assertEqual(desktop_state.consume_remote_stop(path=sig), "Control Bar Stop")
        # Consumed once — second read returns None.
        self.assertIsNone(desktop_state.consume_remote_stop(path=sig))

        # Stale signal ignored and removed.
        sig.write_text(json.dumps({"ts": time.time() - 120.0, "reason": "Old Stop"}), encoding="utf-8")
        self.assertIsNone(desktop_state.consume_remote_stop(path=sig, max_age_s=15.0))
        self.assertFalse(sig.exists())

    def test_04_load_execution_timeline_skips_bad_lines(self) -> None:
        log = self.root / "utterances.jsonl"
        lines = [
            json.dumps({"dt": "2026-12-19 16:55:42", "utterance": "Chrome kholo.", "ok": True, "status": "ok", "routed": [{"kind": "open_app", "target": "Google Chrome"}], "metrics": {"stt_ms": 688, "exec_ms": 358, "stt_provider": "groq"}}),
            "{corrupt line",
            json.dumps({"dt": "2026-12-19 16:56:16", "utterance": "Screen read", "normalized_text": "screen read", "ok": False, "status": "not_understood", "routed": []}),
        ]
        log.write_text("\n".join(lines), encoding="utf-8")
        rows = desktop_state.load_execution_timeline(limit=5, path=log)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["dt"], "16:56:16")
        self.assertFalse(rows[0]["ok"])
        self.assertEqual(rows[1]["label"], "open_app(Google Chrome)")
        self.assertEqual(rows[1]["stt_ms"], 688)
        self.assertEqual(rows[1]["provider"], "groq")

    def test_05_history_and_safe_file_undo(self) -> None:
        self.mem.log_episode("open chrome", "ok", app="Chrome")
        docs = self.root / "Docs"
        docs.mkdir()
        src = docs / "old.txt"
        src.write_text("hello", encoding="utf-8")
        undo_p = self.root / "file_undo.json"

        mv = file_ops.execute_file_op("rename", src=str(src), name="new.txt", allowed_roots=[self.root], undo_path=undo_p)
        self.assertTrue(mv["ok"])
        self.assertTrue((docs / "new.txt").is_file())

        data = desktop_state.load_history_and_undo(memory=self.mem, undo_path=undo_p, limit=5)
        self.assertTrue(data["can_undo_file"])
        self.assertEqual(data["file_undo_stack"][0]["op"], "rename")
        self.assertEqual(data["episodes"][0]["command"], "open chrome")
        self.assertFalse(data["episodes"][0]["reversible"])

        dry = desktop_state.perform_safe_file_undo(dry_run=True, undo_path=undo_p)
        self.assertTrue(dry["ok"] and dry["dry_run"])
        self.assertTrue((docs / "new.txt").is_file())

        real = desktop_state.perform_safe_file_undo(dry_run=False, undo_path=undo_p)
        self.assertTrue(real["ok"])
        self.assertTrue(src.is_file())

    def test_06_format_resource_pill_thresholds(self) -> None:
        ok_txt, ok_col = desktop_state.format_resource_pill(ResourceSnapshot(16384, 5120, 68.7, 4500, 4096, 3200, time.time()))
        self.assertIn("RAM 5.0G", ok_txt)
        self.assertIn("VRAM 3.1G", ok_txt)
        self.assertEqual(ok_col, "#22c55e")

        _, warn_col = desktop_state.format_resource_pill(ResourceSnapshot(16384, 1900, 88.0, 2000, 4096, 1500, time.time()))
        self.assertEqual(warn_col, "#f59e0b")

        _, crit_col = desktop_state.format_resource_pill(ResourceSnapshot(16384, 3000, 81.0, 2000, 4096, 400, time.time()))
        self.assertEqual(crit_col, "#ef4444")

        cpu_txt, cpu_col = desktop_state.format_resource_pill(ResourceSnapshot(8192, 3072, 62.5, 2500, None, None, time.time()))
        self.assertNotIn("VRAM", cpu_txt)
        self.assertEqual(cpu_col, "#22c55e")

    def test_07_decide_inbox_approval_single_consume_and_draft_safety(self) -> None:
        ok_q, aid = self.mem.queue_approval(
            source="test",
            action_json=json.dumps({"kind": "send_message", "target": "Rahul", "args": {"text": "hi", "channel": "whatsapp"}}),
            summary="Draft WhatsApp to Rahul",
        )
        self.assertTrue(ok_q)
        fake_ex = mock.Mock()
        fake_ex.run_one.return_value = ExecutionResult(True, "Draft typed in WhatsApp.", action_taken="await_send_confirm")
        res1 = desktop_state.decide_inbox_approval(aid, "approved", memory=self.mem, executor=fake_ex)
        self.assertTrue(res1["ok"])
        self.assertIn("review and send manually", res1["message"])
        fake_ex.run_one.assert_called_once()

        # Double-approve is blocked atomically.
        res2 = desktop_state.decide_inbox_approval(aid, "approved", memory=self.mem, executor=fake_ex)
        self.assertFalse(res2["ok"])
        self.assertEqual(fake_ex.run_one.call_count, 1)

        # Deny works once and never invokes executor.
        ok_q2, aid2 = self.mem.queue_approval(
            source="test",
            action_json=json.dumps({"kind": "open_app", "target": "notepad"}),
            summary="Open notepad",
        )
        self.assertTrue(ok_q2)
        d1 = desktop_state.decide_inbox_approval(aid2, "denied", memory=self.mem, executor=fake_ex)
        self.assertTrue(d1["ok"] and d1["status"] == "denied")
        self.assertEqual(fake_ex.run_one.call_count, 1)

        # Disallowed payload is rejected without calling executor.
        ok_q3, aid3 = self.mem.queue_approval(
            source="test",
            action_json=json.dumps({"kind": "shell_exec", "target": "whoami"}),
            summary="Disallowed test action",
        )
        self.assertTrue(ok_q3)
        bad = desktop_state.decide_inbox_approval(aid3, "approved", memory=self.mem, executor=fake_ex)
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["status"], "invalid")
        self.assertEqual(fake_ex.run_one.call_count, 1)

    def test_08_quick_bar_confirm_popup_payload_and_killswitch(self) -> None:
        brain = AeroBrain(env_path=self.root / ".env", config_path=self.root / "b.json", environ={}, mode="ollama")
        r = IntentRouter(AppIndex(), brain=brain, memory=self.mem)
        conf = quick_bar.execute_bar_command("shutdown", router=r, dry_run=False, use_llm=False)
        self.assertFalse(conf["ok"])
        self.assertTrue(conf["confirm_required"])
        self.assertTrue(conf["pending_intents"])
        self.assertIn("control", conf["plan"].lower())

        ks = KillSwitch()
        ks.trigger("Stop clicked")
        stopped = quick_bar.execute_confirmed_intents(conf["pending_intents"], router=r, killswitch=ks)
        self.assertFalse(stopped["ok"])
        self.assertTrue(stopped.get("stopped"))

    def test_09_overlay_opt_in_state_publish_and_tray_menu_items(self) -> None:
        sp = self.root / "ov_state.json"
        ov_off = OverlayUI(enabled=False)
        ov_off.show_status("Listening", "#22c55e")
        self.assertFalse(sp.exists())

        ov_on = OverlayUI(enabled=False, state_path=sp)
        ov_on.show_status("Active — Listening...", "#22c55e")
        self.assertTrue(sp.is_file())
        self.assertEqual(desktop_state.read_desktop_state(path=sp, standby_alive=True)["state"], "listening")

        items_off = tray.build_menu_items({"standby_running": False, "pending_approvals": 1, "active_timers": 0, "playbooks": []})
        bar_item = next(i for i in items_off if i["action"] == "bar")
        stop_item_off = next(i for i in items_off if i["action"] == "stop")
        self.assertEqual(bar_item["label"], "Open Control Bar")
        self.assertTrue(bar_item["enabled"])
        self.assertFalse(stop_item_off["enabled"])

        items_on = tray.build_menu_items({"standby_running": True, "pending_approvals": 0, "active_timers": 0, "playbooks": []})
        self.assertTrue(next(i for i in items_on if i["action"] == "stop")["enabled"])

    def test_10_compute_expanded_bounds_clamps_small_and_large_screens(self) -> None:
        x1, y1, w1, h1 = quick_bar.compute_expanded_bounds(1920, 1080)
        self.assertEqual((w1, h1), (640, 340))
        self.assertGreaterEqual(x1, 12)
        self.assertLessEqual(y1 + h1, 1080)

        x2, y2, w2, h2 = quick_bar.compute_expanded_bounds(800, 300)
        self.assertLessEqual(w2, 800 - 24)
        self.assertLessEqual(h2, 300 - 40)
        self.assertGreaterEqual(x2, 12)
        self.assertGreaterEqual(y2, 16)


    def test_11_floating_bar_drag_persistence_multimonitor_and_anchor(self) -> None:
        pos_file = self.root / "desktop_bar.json"
        self.assertIsNone(quick_bar.load_bar_position(pos_file))
        self.assertTrue(quick_bar.save_bar_position(140, 88, pos_file))
        self.assertEqual(quick_bar.load_bar_position(pos_file), (140, 88))

        # Corrupt JSON fails gracefully.
        pos_file.write_text("{bad", encoding="utf-8")
        self.assertIsNone(quick_bar.load_bar_position(pos_file))

        # Clamps off-screen coordinates cleanly inside virtual screen (including left secondary monitor).
        self.assertEqual(quick_bar.clamp_position(-5000, -200, 580, 86, vx=-1920, vy=0, vw=3840, vh=1080), (-1912, 8))
        self.assertEqual(quick_bar.clamp_position(9999, 9999, 580, 86, vx=0, vy=0, vw=1920, vh=1080), (1332, 986))
        self.assertEqual(quick_bar._format_geometry(580, 86, -120, 40), "580x86-120+40")

        # Top-half anchor expands downward without snapping to bottom-center.
        tx, ty, tw, th = quick_bar.compute_anchored_bounds(120, 90, 640, 340, vw=1920, vh=1080, prev_h=86, grow_up=False)
        self.assertEqual((tx, ty, tw, th), (120, 90, 640, 340))
        bx, by, _, _ = quick_bar.compute_anchored_bounds(tx, ty, 580, 86, vw=1920, vh=1080, prev_h=th, grow_up=False)
        self.assertEqual((bx, by), (120, 90))

        # Lower-half anchor expands upward and collapses right back to original Y.
        ux, uy, _, uh = quick_bar.compute_anchored_bounds(80, 600, 640, 340, vw=1920, vh=1080, prev_h=86, grow_up=True)
        self.assertEqual((ux, uy), (80, 346))
        rx, ry, _, _ = quick_bar.compute_anchored_bounds(ux, uy, 580, 86, vw=1920, vh=1080, prev_h=uh, grow_up=True)
        self.assertEqual((rx, ry), (80, 600))


if __name__ == "__main__":
    unittest.main()
