"""Offline unit tests for Aero 3.0 resources.py and brain.py task routing."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile
import threading
import time
import unittest
from unittest import mock

import httpx

from local_agent import resources
from local_agent.brain import (
    AeroBrain,
    BrainReply,
    TASK_PROVIDER_ORDER,
    _get_http_client,
    close_http_client,
)


def _dummy_env() -> dict[str, str]:
    return {
        "GEMINI_API_KEY": "AIza" + "DummyCoreGeminiKey12345678",
        "GROQ_API_KEY": "gsk_" + "DummyCoreGroqKey1234567890",
        "OPENROUTER_API_KEY": "sk-or-v1-" + "DummyCoreOpenRouter12345",
    }


class TestResources(unittest.TestCase):
    def setUp(self) -> None:
        resources.clear_resource_cache()

    def tearDown(self) -> None:
        resources.clear_resource_cache()

    def test_snapshot_ctypes_and_nvidia_smi_and_cache(self) -> None:
        def _fake_global_mem(ptr: object) -> int:
            stat = ptr._obj  # type: ignore[attr-defined]
            stat.dwMemoryLoad = 62
            stat.ullTotalPhys = 16384 * 1024 * 1024
            stat.ullAvailPhys = 6200 * 1024 * 1024
            stat.ullAvailPageFile = 5400 * 1024 * 1024
            return 1

        fake_kernel32 = mock.Mock()
        fake_kernel32.GlobalMemoryStatusEx.side_effect = _fake_global_mem
        fake_windll = mock.Mock(kernel32=fake_kernel32)
        fake_proc = subprocess.CompletedProcess(
            args=["nvidia-smi"], returncode=0, stdout="4096, 3100\n", stderr=""
        )

        with (
            mock.patch.object(resources.sys, "platform", "win32"),
            mock.patch.object(resources.ctypes, "windll", fake_windll, create=True),
            mock.patch.object(resources.subprocess, "run", return_value=fake_proc) as run_m,
        ):
            s1 = resources.get_resource_snapshot(cache_ttl_s=10.0, vram_ttl_s=15.0)
            s2 = resources.get_resource_snapshot(cache_ttl_s=10.0, vram_ttl_s=15.0)
            s3 = resources.get_resource_snapshot(cache_ttl_s=0.0, vram_ttl_s=15.0)

        self.assertEqual(s1.ram_total_mb, 16384)
        self.assertEqual(s1.ram_avail_mb, 6200)
        self.assertAlmostEqual(s1.ram_used_pct, 62.2, places=1)
        self.assertEqual(s1.commit_avail_mb, 5400)
        self.assertEqual(s1.vram_total_mb, 4096)
        self.assertEqual(s1.vram_free_mb, 3100)
        self.assertGreater(s1.ts, 0.0)
        # Snapshot cache reused on s2; s3 re-probed RAM while reusing VRAM cache.
        self.assertIs(s1, s2)
        self.assertEqual(fake_kernel32.GlobalMemoryStatusEx.call_count, 2)
        self.assertEqual(run_m.call_count, 1)
        self.assertEqual(s3.vram_free_mb, 3100)

    def test_snapshot_non_windows_and_nvidia_failures(self) -> None:
        with (
            mock.patch.object(resources.sys, "platform", "linux"),
            mock.patch.object(resources.subprocess, "run", side_effect=FileNotFoundError("no nvidia-smi")),
        ):
            s = resources.get_resource_snapshot(cache_ttl_s=0.0, vram_ttl_s=0.0)
        self.assertEqual((s.ram_total_mb, s.ram_avail_mb, s.commit_avail_mb), (0, 0, 0))
        self.assertIsNone(s.vram_total_mb)
        self.assertIsNone(s.vram_free_mb)
        ok, msg = resources.can_run_local_llm()
        self.assertTrue(ok)
        self.assertIn("unavailable", msg)
        self.assertIn("RAM: n/a", resources.format_resource_summary(s))

        resources.clear_resource_cache()
        with mock.patch.object(
            resources.subprocess,
            "run",
            side_effect=subprocess.TimeoutExpired(cmd="nvidia-smi", timeout=1.5),
        ):
            self.assertEqual(resources._probe_vram_csv(timeout_s=1.5), (None, None))

        bad_proc = subprocess.CompletedProcess(args=["nvidia-smi"], returncode=0, stdout="not-a-csv\n", stderr="")
        with mock.patch.object(resources.subprocess, "run", return_value=bad_proc):
            self.assertEqual(resources._probe_vram_csv(timeout_s=1.5), (None, None))

    def test_can_run_local_llm_thresholds_and_summary(self) -> None:
        snap_ok = resources.ResourceSnapshot(16384, 4200, 74.4, 4000, 4096, 2500, time.time())
        with mock.patch.object(resources, "get_resource_snapshot", return_value=snap_ok):
            ok, msg = resources.can_run_local_llm(min_ram_mb=1800, min_vram_mb=1200)
        self.assertTrue(ok)
        self.assertIn("ok", msg)
        summary = resources.format_resource_summary(snap_ok)
        self.assertNotIn("\n", summary)
        self.assertIn("4200/16384 MB free", summary)
        self.assertIn("2500/4096 MB free", summary)

        snap_low_ram = resources.ResourceSnapshot(16384, 900, 94.5, 4000, 4096, 2500, time.time())
        with mock.patch.object(resources, "get_resource_snapshot", return_value=snap_low_ram):
            ok, msg = resources.can_run_local_llm(min_ram_mb=1800, min_vram_mb=1200)
        self.assertFalse(ok)
        self.assertIn("Low RAM", msg)

        snap_low_commit = resources.ResourceSnapshot(16384, 4000, 75.6, 600, 4096, 2500, time.time())
        with mock.patch.object(resources, "get_resource_snapshot", return_value=snap_low_commit):
            ok, msg = resources.can_run_local_llm(min_ram_mb=1800, min_vram_mb=1200)
        self.assertFalse(ok)
        self.assertIn("commit", msg.lower())

        snap_low_vram = resources.ResourceSnapshot(16384, 4000, 75.6, 4000, 4096, 600, time.time())
        with mock.patch.object(resources, "get_resource_snapshot", return_value=snap_low_vram):
            ok, msg = resources.can_run_local_llm(min_ram_mb=1800, min_vram_mb=1200)
        self.assertFalse(ok)
        self.assertIn("Low VRAM", msg)

        snap_no_gpu = resources.ResourceSnapshot(16384, 4000, 75.6, 4000, None, None, time.time())
        with mock.patch.object(resources, "get_resource_snapshot", return_value=snap_no_gpu):
            ok, _msg = resources.can_run_local_llm(min_ram_mb=1800, min_vram_mb=1200)
        self.assertTrue(ok)
        self.assertIn("VRAM: n/a", resources.format_resource_summary(snap_no_gpu))

    def test_heavy_task_guard_mutual_exclusion(self) -> None:
        entered = threading.Event()
        release = threading.Event()
        errors: list[str] = []

        def _worker() -> None:
            try:
                with resources.HeavyTaskGuard().acquire(timeout_s=0.05):
                    errors.append("unexpectedly acquired")
            except TimeoutError:
                errors.append("busy")

        def _holder() -> None:
            with resources.HeavyTaskGuard(timeout_s=1.0):
                entered.set()
                release.wait(timeout=2.0)

        t1 = threading.Thread(target=_holder)
        t1.start()
        self.assertTrue(entered.wait(timeout=1.0))

        t2 = threading.Thread(target=_worker)
        t2.start()
        t2.join(timeout=1.0)
        self.assertEqual(errors, ["busy"])

        release.set()
        t1.join(timeout=1.0)

        # Slot is cleanly released afterward.
        with resources.HeavyTaskGuard().acquire(timeout_s=0.1) as got:
            self.assertTrue(got)

    def test_heavy_task_guard_reentrant_same_thread(self) -> None:
        guard = resources.HeavyTaskGuard(timeout_s=0.05)
        other_errors: list[str] = []

        def _contender() -> None:
            try:
                with resources.HeavyTaskGuard().acquire(timeout_s=0.05):
                    other_errors.append("unexpectedly acquired")
            except TimeoutError:
                other_errors.append("busy")

        with guard:
            with guard:
                with resources.HeavyTaskGuard().acquire(timeout_s=0.0) as got:
                    self.assertTrue(got)
                    t = threading.Thread(target=_contender)
                    t.start()
                    t.join(timeout=1.0)
            # Still held by outermost frame until exit.
            t2 = threading.Thread(target=_contender)
            t2.start()
            t2.join(timeout=1.0)

        self.assertEqual(other_errors, ["busy", "busy"])
        # Released cleanly once depth returns to 0.
        with guard:
            pass

    def test_unload_ollama_keep_alive_zero(self) -> None:
        ok_resp = mock.Mock(status_code=200)
        with mock.patch.object(resources.httpx, "post", return_value=ok_resp) as post_m:
            self.assertTrue(resources.unload_ollama(model="qwen3.5:2b", timeout_s=2.5))
        post_m.assert_called_once_with(
            "http://127.0.0.1:11434/api/generate",
            json={"model": "qwen3.5:2b", "keep_alive": 0, "stream": False},
            timeout=2.5,
        )

        err_resp = mock.Mock(status_code=500)
        with mock.patch.object(resources.httpx, "post", return_value=err_resp):
            self.assertFalse(resources.unload_ollama(model="qwen3.5:2b"))

        with mock.patch.object(resources.httpx, "post", side_effect=httpx.ConnectError("down")):
            self.assertFalse(resources.unload_ollama(model="qwen3.5:2b"))


class TestBrainRoutingAndGating(unittest.TestCase):
    def _make_brain(self, tmp: str, *, mode: str = "auto", cloud_first: str = "gemini", env: dict[str, str] | None = None) -> AeroBrain:
        cfg_p = Path(tmp) / "brain.json"
        cfg_p.write_text(json.dumps({"mode": mode, "cloud_first": cloud_first}), encoding="utf-8")
        return AeroBrain(env_path=Path(tmp) / ".env", config_path=cfg_p, environ=dict(_dummy_env() if env is None else env))

    def test_task_provider_order_policy_and_vision_skips_groq(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            b = self._make_brain(tmp, cloud_first="groq")
            self.assertEqual(b._provider_order("simple"), ["groq", "gemini", "openrouter", "ollama"])
            self.assertEqual(b._provider_order("summarize"), ["groq", "gemini", "openrouter", "ollama"])
            self.assertEqual(b._provider_order("coding"), ["gemini", "groq", "openrouter", "ollama"])
            self.assertEqual(b._provider_order("reasoning"), ["gemini", "openrouter", "groq", "ollama"])
            self.assertEqual(b._provider_order("vision"), ["gemini", "openrouter", "ollama"])
            self.assertEqual(b._provider_order("json"), ["groq", "gemini", "openrouter", "ollama"])
            # Default/general preserves configured cloud_first order.
            self.assertEqual(b._provider_order("general"), ["groq", "gemini", "openrouter", "ollama"])
            self.assertEqual(b.provider_chain(), ["groq", "gemini", "openrouter", "ollama"])
            # Unknown task_type falls back safely to general.
            self.assertEqual(b._provider_order("nonexistent"), ["groq", "gemini", "openrouter", "ollama"])
            # image_png / for_vision removes Groq even for text-first task_type.
            self.assertEqual(b._provider_order("simple", for_vision=True), ["gemini", "openrouter", "ollama"])
            self.assertEqual(b.provider_chain(for_vision=True), ["gemini", "openrouter", "ollama"])
            self.assertNotIn("groq", TASK_PROVIDER_ORDER["vision"])

    def test_ask_metadata_and_cloud_skips_resource_probe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            b = self._make_brain(tmp, cloud_first="gemini")
            with (
                mock.patch.object(b, "_call_groq", return_value=BrainReply(True, "fast", "groq", "qwen")) as groq_m,
                mock.patch.object(b, "_call_gemini", return_value=BrainReply(True, "code", "gemini", "flash")) as gem_m,
                mock.patch.object(resources, "can_run_local_llm") as gate_m,
            ):
                r_simple = b.ask("hi", task_type="simple")
                r_code = b.ask("fix bug", task_type="coding")
            self.assertTrue(r_simple.ok)
            self.assertEqual(r_simple.last_task_type, "simple")
            self.assertEqual(r_simple.last_model_used, "groq:qwen")
            self.assertTrue(r_code.ok)
            self.assertEqual(r_code.last_task_type, "coding")
            self.assertEqual(r_code.last_model_used, "gemini:flash")
            self.assertEqual(groq_m.call_count, 1)
            self.assertEqual(gem_m.call_count, 1)
            gate_m.assert_not_called()

    def test_ollama_fallback_gating_and_force_local_override_and_secret_scrub(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env = _dummy_env()
            b = self._make_brain(tmp, cloud_first="groq", env=env)
            secret = env["GROQ_API_KEY"]

            with (
                mock.patch.object(b, "_call_groq", return_value=BrainReply(False, "", "groq", "m", f"HTTP 500: {secret}")),
                mock.patch.object(b, "_call_gemini", return_value=BrainReply(False, "", "gemini", "m", "timeout")),
                mock.patch.object(b, "_call_openrouter", return_value=BrainReply(False, "", "openrouter", "m", "down")),
                mock.patch.object(resources, "can_run_local_llm", return_value=(False, "Low RAM: 700 MB free < 1800 MB required")) as gate_m,
                mock.patch.object(b, "_call_ollama", return_value=BrainReply(True, "local", "ollama", "q")) as ol_m,
            ):
                rep = b.ask("hello", task_type="simple")
            self.assertFalse(rep.ok)
            self.assertIn("Low RAM", rep.error)
            self.assertIn("AERO_FORCE_LOCAL=1", rep.error)
            self.assertNotIn(secret, rep.error)
            self.assertEqual(rep.last_task_type, "simple")
            gate_m.assert_called_once()
            ol_m.assert_not_called()

            # ask_json also gates Ollama fallback cleanly.
            with (
                mock.patch.object(b, "_call_groq", return_value=BrainReply(False, "", "groq", "m", "HTTP 503: down")),
                mock.patch.object(b, "_call_gemini", return_value=BrainReply(False, "", "gemini", "m", "HTTP 503: down")),
                mock.patch.object(b, "_call_openrouter", return_value=BrainReply(False, "", "openrouter", "m", "HTTP 503: down")),
                mock.patch.object(resources, "can_run_local_llm", return_value=(False, "Low VRAM: 400 MB free < 1200 MB required")),
                mock.patch.object(b, "_call_ollama") as ol_json_m,
            ):
                obj, err = b.ask_json("return json", task_type="json")
            self.assertIsNone(obj)
            self.assertIn("Low VRAM", err)
            ol_json_m.assert_not_called()

            # AERO_FORCE_LOCAL=1 bypasses the low-resource gate on auto fallback.
            env_force = {"AERO_FORCE_LOCAL": "1"}
            b_force = self._make_brain(tmp, mode="auto", env=env_force)
            with (
                mock.patch.object(resources, "can_run_local_llm", return_value=(False, "Low RAM: 400 MB free")) as gate_f,
                mock.patch.object(b_force, "_call_ollama", return_value=BrainReply(True, "forced ok", "ollama", "qwen3.5:2b")) as ol_f,
            ):
                rf = b_force.ask_text("hi")
            self.assertTrue(rf.ok)
            self.assertEqual(rf.text, "forced ok")
            self.assertEqual(rf.last_model_used, "ollama:qwen3.5:2b")
            gate_f.assert_not_called()
            ol_f.assert_called_once()

            # Explicit mode="ollama" skips fallback gating.
            b_explicit = self._make_brain(tmp, mode="ollama", env={})
            with (
                mock.patch.object(resources, "can_run_local_llm", return_value=(False, "Low RAM: 400 MB free")) as gate_e,
                mock.patch.object(b_explicit, "_call_ollama", return_value=BrainReply(True, "explicit ok", "ollama", "qwen3.5:2b")) as ol_e,
            ):
                re_rep = b_explicit.ask_text("hi")
            self.assertTrue(re_rep.ok)
            self.assertEqual(re_rep.text, "explicit ok")
            gate_e.assert_not_called()
            ol_e.assert_called_once()

    def test_vision_ask_json_skips_groq_and_cooldown_and_http_client_intact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            b = self._make_brain(tmp, cloud_first="groq")
            with (
                mock.patch.object(b, "_call_groq") as groq_m,
                mock.patch.object(b, "_call_gemini", return_value=BrainReply(False, "", "gemini", "g", "HTTP 401: bad")),
                mock.patch.object(b, "_call_openrouter", return_value=BrainReply(True, '{"ok": true}', "openrouter", "or")),
            ):
                obj, used = b.ask_json("describe screen", image_png=b"\x89PNG", task_type="vision")
            self.assertEqual(obj, {"ok": True})
            self.assertEqual(used, "openrouter:or")
            groq_m.assert_not_called()
            self.assertTrue(b._is_cooled_down("gemini"))

        close_http_client()
        c1 = _get_http_client()
        c2 = _get_http_client()
        self.assertIs(c1, c2)
        close_http_client()


if __name__ == "__main__":
    unittest.main()
