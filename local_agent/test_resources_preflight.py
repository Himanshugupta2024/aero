"""Focused unit tests for VLM projector headroom and critical-pressure preflight gating."""

from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from local_agent import resources
from local_agent.resources import ResourceSnapshot


class TestResourcesPreflight(unittest.TestCase):
    def setUp(self) -> None:
        resources.clear_resource_cache()

    def tearDown(self) -> None:
        resources.clear_resource_cache()

    def test_vlm_projector_headroom_fallback_and_non_vlm_unchanged(self) -> None:
        vlm_tags = [
            "qwen3.5:2b",
            "qwen3.5:latest",
            "qwen2.5-vl:3b",
            "deepseek-vl2:latest",
            "llava:7b",
            "llava-phi3:3.8b",
            "gemma3:4b",
            "gemma3",
            "llama3.2-vision:11b",
            "custom-mm:3b",
            "custom-projector:1b",
        ]
        for tag in vlm_tags:
            with self.subTest(vlm_tag=tag):
                est = resources.estimate_local_model_mb(tag)
                self.assertEqual(est, {"ram_mb": 1800 + 512, "vram_mb": 1200 + 512, "already_loaded": 0})

        non_vlm_tags = [
            "llama3:8b",
            "llama3.2:3b",
            "qwen2.5:3b",
            "qwen3:4b",
            "gemma2:9b",
            "gemma:2b",
            "command-r:35b",
            "mistral:7b",
            "other:4b",
            "whisper",
            "evil-bot:7b",
        ]
        for tag in non_vlm_tags:
            with self.subTest(non_vlm_tag=tag):
                est = resources.estimate_local_model_mb(tag)
                self.assertEqual(est, {"ram_mb": 1800, "vram_mb": 1200, "already_loaded": 0})

    def test_vlm_projector_headroom_installed_vs_already_loaded_and_file(self) -> None:
        ollama_info = {
            "loaded": [{"name": "qwen3.5:2b", "size_mb": 1900.0, "size_vram_mb": 1700.0}],
            "installed": [
                {"name": "llava:7b", "size_mb": 2000.0},
                {"name": "other:4b", "size_mb": 2000.0},
            ],
        }
        # Already-loaded /api/ps entries retain live measured footprint (no double-counting).
        loaded_est = resources.estimate_local_model_mb("qwen3.5:2b", ollama_info=ollama_info)
        self.assertEqual(loaded_est, {"ram_mb": 456, "vram_mb": 1700, "already_loaded": 1})

        # Cold-load installed VLM adds exactly +512 MB over identical non-VLM size.
        non_vlm_est = resources.estimate_local_model_mb("other:4b", ollama_info=ollama_info)
        vlm_est = resources.estimate_local_model_mb("llava:7b", ollama_info=ollama_info)
        self.assertEqual(non_vlm_est, {"ram_mb": 3012, "vram_mb": 2500, "already_loaded": 0})
        self.assertEqual(vlm_est, {"ram_mb": 3012 + 512, "vram_mb": 2500 + 512, "already_loaded": 0})

        with tempfile.TemporaryDirectory() as tmp:
            blob = Path(tmp) / "model.gguf"
            blob.write_bytes(b"\x00" * (100 * 1024))  # ~0.1 MB -> hits 512 MB floor
            self.assertEqual(
                resources.estimate_local_model_mb("whisper", model_path=blob),
                {"ram_mb": 512, "vram_mb": 0, "already_loaded": 0},
            )
            self.assertEqual(
                resources.estimate_local_model_mb("qwen2.5-vl:3b", model_path=blob),
                {"ram_mb": 512 + 512, "vram_mb": 0, "already_loaded": 0},
            )

    def test_can_run_local_llm_blocks_on_critical_pressure_and_skips_pdh(self) -> None:
        crit_vram_snap = ResourceSnapshot(16384, 5000, 69.5, 4000, 4096, 400, time.time())
        with (
            mock.patch.object(resources, "get_resource_snapshot", return_value=crit_vram_snap),
            mock.patch.object(resources, "probe_gpu_process_memory") as pdh_m,
            mock.patch.object(resources, "probe_ollama_loaded_model", return_value=(False, "no model loaded")),
        ):
            ok, msg = resources.can_run_local_llm(
                ollama_url="http://127.0.0.1:11434/api/chat",
                target_model="qwen3.5:2b",
            )
        self.assertFalse(ok)
        self.assertIn("Critical resource pressure", msg)
        self.assertIn("critical_vram:400MB", msg)
        self.assertIn("no model loaded", msg)
        pdh_m.assert_not_called()

        healthy_snap = ResourceSnapshot(16384, 5000, 69.5, 4000, 4096, 3000, time.time())
        with (
            mock.patch.object(resources, "get_resource_snapshot", return_value=healthy_snap),
            mock.patch.object(
                resources,
                "assess_resource_pressure",
                return_value={"level": "critical", "reasons": ["synthetic_critical"]},
            ),
            mock.patch.object(resources, "probe_gpu_process_memory") as pdh_m2,
        ):
            ok2, msg2 = resources.can_run_local_llm()
        self.assertFalse(ok2)
        self.assertIn("Critical resource pressure", msg2)
        self.assertIn("synthetic_critical", msg2)
        pdh_m2.assert_not_called()

    def test_can_run_local_llm_critical_pressure_allows_already_loaded_only_when_ram_ok(self) -> None:
        # 1) Critical VRAM + target already loaded + RAM & commit healthy -> allowed (reusing).
        crit_vram_snap = ResourceSnapshot(16384, 5000, 69.5, 4000, 4096, 400, time.time())
        with (
            mock.patch.object(resources, "get_resource_snapshot", return_value=crit_vram_snap),
            mock.patch.object(resources, "probe_gpu_process_memory") as pdh_m,
            mock.patch.object(
                resources,
                "probe_ollama_loaded_model",
                return_value=(True, "already loaded (qwen3.5:2b)"),
            ),
        ):
            ok, msg = resources.can_run_local_llm(
                ollama_url="http://127.0.0.1:11434/api/chat",
                target_model="qwen3.5:2b",
            )
        self.assertTrue(ok)
        self.assertIn("reusing already loaded (qwen3.5:2b)", msg)
        pdh_m.assert_not_called()

        # 2) Critical pressure + target already loaded + RAM BELOW hard floor -> ALWAYS blocked.
        low_ram_snap = ResourceSnapshot(16384, 1000, 93.9, 4000, 4096, 400, time.time())
        with (
            mock.patch.object(resources, "get_resource_snapshot", return_value=low_ram_snap),
            mock.patch.object(
                resources,
                "probe_ollama_loaded_model",
                return_value=(True, "already loaded (qwen3.5:2b)"),
            ),
        ):
            ok_ram, msg_ram = resources.can_run_local_llm(
                ollama_url="http://127.0.0.1:11434/api/chat",
                target_model="qwen3.5:2b",
            )
        self.assertFalse(ok_ram)
        self.assertIn("Low RAM", msg_ram)

        # 3) Critical commit + target already loaded + RAM ok -> commit safety floor still blocks.
        low_commit_snap = ResourceSnapshot(16384, 5000, 69.5, 500, 4096, 3000, time.time())
        with (
            mock.patch.object(resources, "get_resource_snapshot", return_value=low_commit_snap),
            mock.patch.object(
                resources,
                "probe_ollama_loaded_model",
                return_value=(True, "already loaded (qwen3.5:2b)"),
            ),
        ):
            ok_commit, msg_commit = resources.can_run_local_llm(
                ollama_url="http://127.0.0.1:11434/api/chat",
                target_model="qwen3.5:2b",
            )
        self.assertFalse(ok_commit)
        self.assertIn("commit", msg_commit.lower())


if __name__ == "__main__":
    unittest.main()
