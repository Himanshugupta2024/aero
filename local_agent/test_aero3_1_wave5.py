"""Aero 3.1 Wave 5 tests: centralized lease-based ResourceBudget across normal, constrained & critical pressure."""

from __future__ import annotations

import unittest

from local_agent.resource_budget import ResourceBudget


class TestAero3_1Wave5(unittest.TestCase):
    def test_01_normal_grants_and_caps_local_model_exclusively(self) -> None:
        now = [10.0]
        rb = ResourceBudget(pressure_fn=lambda: {"level": "normal", "reasons": []}, clock_fn=lambda: now[0])
        l1 = rb.acquire("local_model", "ollama", ttl_s=30.0, heavy=True)
        self.assertTrue(l1["ok"])
        l2 = rb.acquire("local_model", "whisper", ttl_s=30.0, heavy=True)
        self.assertFalse(l2["ok"])
        self.assertIn("pressure_limit:normal:local_model=1/1", l2["reason"])
        self.assertTrue(rb.release(l1["lease_id"]))
        self.assertTrue(rb.acquire("local_model", "whisper", ttl_s=30.0, heavy=True)["ok"])

    def test_02_constrained_and_critical_block_heavy_and_cap_workers(self) -> None:
        rb_c = ResourceBudget(pressure_fn=lambda: {"level": "constrained", "reasons": ["low_commit:1100MB"]})
        self.assertFalse(rb_c.acquire("local_model", "ollama", heavy=True)["ok"])
        self.assertFalse(rb_c.acquire("mission_worker", "m1", heavy=True)["ok"])
        self.assertTrue(rb_c.acquire("capture_perception", "wgc")["ok"])
        self.assertFalse(rb_c.acquire("capture_perception", "ocr")["ok"])

        rb_k = ResourceBudget(pressure_fn=lambda: {"level": "critical", "reasons": ["critical_commit:600MB"]})
        self.assertFalse(rb_k.acquire("capture_perception", "wgc")["ok"])
        self.assertTrue(rb_k.acquire("mission_worker", "light_task")["ok"])
        self.assertFalse(rb_k.acquire("mission_worker", "second_task")["ok"])

    def test_03_stale_leases_auto_expire_and_unknown_kind_rejected(self) -> None:
        now = [100.0]
        rb = ResourceBudget(pressure_fn=lambda: {"level": "normal"}, clock_fn=lambda: now[0])
        self.assertFalse(rb.acquire("gpu_miner", "bad")["ok"])
        l1 = rb.acquire("local_model", "ollama", ttl_s=5.0)
        self.assertTrue(l1["ok"])
        now[0] = 106.0
        snap = rb.snapshot()
        self.assertEqual(snap["active"]["local_model"], 0)
        self.assertTrue(rb.acquire("local_model", "ollama", ttl_s=5.0)["ok"])


if __name__ == "__main__":
    unittest.main()
