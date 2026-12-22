"""Aero 3.0 Phase 6 regression tests: Resource pressure, Hinglish/compound routing, and Observability."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_agent import resources, voice_metrics
from local_agent.resources import ResourceSnapshot
from local_agent.router import IntentRouter


class TestPhase6ResourcePressure(unittest.TestCase):
    def test_normal_constrained_critical_and_hysteresis(self) -> None:
        s_norm = ResourceSnapshot(16000, 6000, 62.5, 4000, 4096, 3000, 1.0)
        p_norm = resources.assess_resource_pressure(s_norm, cpu_pct=30.0, active_model_procs=[])
        self.assertEqual(p_norm["level"], "normal")
        self.assertTrue(p_norm["allow_heavy_local"])
        self.assertFalse(p_norm["low_resource_mode"])

        s_low_commit = ResourceSnapshot(16000, 4000, 75.0, 1300, 4096, 3000, 1.0)
        p_const = resources.assess_resource_pressure(s_low_commit, cpu_pct=40.0, active_model_procs=[])
        self.assertEqual(p_const["level"], "constrained")
        self.assertFalse(p_const["allow_heavy_local"])
        self.assertTrue(p_const["low_resource_mode"])
        self.assertTrue(any("low_commit" in r for r in p_const["reasons"]))

        s_crit = ResourceSnapshot(16000, 900, 94.4, 500, 4096, 300, 1.0)
        p_crit = resources.assess_resource_pressure(s_crit, cpu_pct=92.0, active_model_procs=[{"pid": 1}, {"pid": 2}])
        self.assertEqual(p_crit["level"], "critical")
        self.assertFalse(p_crit["allow_heavy_local"])

        # Hysteresis: recovering slightly above critical floor holds 'critical' to prevent flapping.
        s_barely = ResourceSnapshot(16000, 1350, 91.5, 950, 4096, 1500, 1.0)
        p_hold = resources.assess_resource_pressure(
            s_barely, previous_level="critical", cpu_pct=25.0, active_model_procs=[]
        )
        self.assertEqual(p_hold["level"], "critical")
        self.assertIn("hysteresis_hold_critical", p_hold["reasons"])

        # High CPU or multiple model processes also trigger constrained mode cleanly.
        p_cpu = resources.assess_resource_pressure(s_norm, cpu_pct=90.0, active_model_procs=[])
        self.assertEqual(p_cpu["level"], "constrained")
        p_multi = resources.assess_resource_pressure(
            s_norm, cpu_pct=20.0, active_model_procs=[{"pid": 10}, {"pid": 20}]
        )
        self.assertEqual(p_multi["level"], "constrained")
        self.assertIn("multiple_model_procs:2", p_multi["reasons"])

    def test_cpu_and_model_process_probes_are_read_only_and_safe(self) -> None:
        cpu = resources.probe_cpu_percent(sample_s=0.02)
        if cpu is not None:
            self.assertGreaterEqual(cpu, 0.0)
            self.assertLessEqual(cpu, 100.0)
        procs = resources.list_active_model_processes()
        self.assertIsInstance(procs, list)
        for p in procs:
            self.assertIn("pid", p)
            self.assertIn("name", p)


class TestPhase6VoiceIntelligence(unittest.TestCase):
    def setUp(self) -> None:
        self.router = IntentRouter()

    def test_compound_hinglish_volume_and_soft_qualifiers(self) -> None:
        its = self.router.route("awaz thodi kam karo aur volume 40% rakho")
        self.assertEqual(len(its), 2, its)
        self.assertEqual(its[0].kind, "volume")
        self.assertEqual(its[0].target, "down")
        self.assertEqual(its[1].kind, "volume")
        self.assertEqual(its[1].target, "set")
        self.assertEqual(its[1].args.get("level"), 40)

        up = self.router.route("awaz zara badha do")
        self.assertEqual(len(up), 1, up)
        self.assertEqual((up[0].kind, up[0].target), ("volume", "up"))

        vset = self.router.route("volume 40% rakho")
        self.assertEqual(len(vset), 1, vset)
        self.assertEqual((vset[0].kind, vset[0].target, vset[0].args.get("level")), ("volume", "set", 40))

    def test_phonetic_hinglish_job_search_and_app_launch(self) -> None:
        for phrase in (
            "Mohali me data analyst jobs dhund ho",
            "Mohali may data analyst jobs doon do",
        ):
            with self.subTest(phrase=phrase):
                its = self.router.route(phrase)
                self.assertEqual(len(its), 1, its)
                self.assertEqual(its[0].kind, "job_search")
                self.assertEqual(its[0].target.lower(), "data analyst")
                self.assertEqual(its[0].args.get("location"), "Mohali")

        # Compound Whisper variant: "Chrome, Kholu and LinkedIn par AutoCAD Designer Jobs Search Karo"
        comp = self.router.route("Chrome, Kholu and LinkedIn par AutoCAD Designer Jobs Search Karo")
        self.assertEqual(
            [(i.kind, i.target) for i in comp],
            [("open_app", "Google Chrome"), ("wait_ms", ""), ("job_search", "AutoCAD Designer")],
            comp,
        )

        # Ensure "find python jobs in Mohali on linkedin and naukri" is NOT erroneously split.
        no_split = self.router.route("find python jobs in Mohali on linkedin and naukri")
        self.assertEqual(len(no_split), 1, no_split)
        self.assertEqual(no_split[0].kind, "job_search")

        # Phonetic IDE launch (inject synthetic entry so headless CI without Antigravity installed tests routing).
        app_cls = self.router.app_index.entries["notepad"].__class__
        with mock.patch.dict(
            self.router.app_index.entries,
            {**self.router.app_index.entries, "antigravity": app_cls("Antigravity", r"C:\Apps\Antigravity.exe", "start_menu")},
        ):
            ag = self.router.route("Antigravity kolo")
        self.assertEqual(len(ag), 1, ag)
        self.assertEqual((ag[0].kind, ag[0].target), ("open_app", "Antigravity"))


class TestPhase6Observability(unittest.TestCase):
    def test_summarize_voice_latency_extended_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "utterances.jsonl"
            rows = [
                {
                    "metrics": {
                        "stt_ms": 600,
                        "stt_provider": "groq",
                        "route_ms": 30,
                        "llm_ms": 250,
                        "exec_ms": 200,
                        "verify_ms": 80,
                        "intent_to_action_ms": 110,
                        "tts_first_audio_ms": 1200,
                        "total_to_audio_ms": 2300,
                        "verified": True,
                    }
                },
                {
                    "metrics": {
                        "stt_ms": 7000,
                        "stt_provider": "local",
                        "route_ms": 40,
                        "llm_ms": 900,
                        "exec_ms": 500,
                        "verify_ms": 190,
                        "intent_to_action_ms": 300,
                        "tts_first_audio_ms": 1800,
                        "total_to_audio_ms": 9800,
                        "fallback_reason": "groq_http_429",
                        "verified": False,
                    }
                },
            ]
            log.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            s = voice_metrics.summarize_voice_latency(log, limit=10)
            self.assertEqual(s["count"], 2)
            self.assertEqual(s["llm_p50_ms"], 250)
            self.assertEqual(s["llm_p95_ms"], 900)
            self.assertEqual(s["verify_p50_ms"], 80)
            self.assertEqual(s["verify_p95_ms"], 190)
            self.assertEqual(s["intent_to_action_p50_ms"], 110)
            self.assertEqual(s["intent_to_action_p95_ms"], 300)
            self.assertEqual(s["fallback_count"], 1)
            self.assertEqual(s["fallback_reasons"], {"groq_http_429": 1})
            self.assertEqual(s["verification_failed_count"], 1)

    def test_doctor_deep_reports_pressure_and_live_measurement_mode(self) -> None:
        from local_agent import cli

        fake_pressure = {
            "level": "constrained",
            "allow_heavy_local": False,
            "low_resource_mode": True,
            "cpu_pct": 52.0,
            "ram_avail_mb": 3900,
            "commit_avail_mb": 1450,
            "vram_free_mb": 3500,
            "active_model_procs": [{"pid": 1, "name": "whisper-server.exe", "rss_mb": 12.0}],
            "reasons": ["low_commit:1450MB"],
        }
        buf: list[str] = []
        with mock.patch("local_agent.cli._probe_http", return_value=True), mock.patch(
            "local_agent.resources.assess_resource_pressure", return_value=fake_pressure
        ), mock.patch(
            "local_agent.resources.probe_gpu_process_memory", return_value={"ok": False, "processes": []}
        ), mock.patch(
            "local_agent.resources.probe_ollama_models_info", return_value={"ok": True, "loaded": [], "installed": []}
        ), mock.patch(
            "local_agent.health_ptt.check_mcp_health", return_value={"total": 0}
        ), mock.patch(
            "local_agent.mic_config.inspect_input_selection",
            return_value={"resolved_label": "mock", "resolved_host": "MME", "resolved_native_rate": 44100, "variants": []},
        ), mock.patch(
            "builtins.print", side_effect=lambda *a, **_kw: buf.append(" ".join(str(x) for x in a))
        ):
            rc = cli.main(["doctor", "--deep", "--json"])
        self.assertEqual(rc, 0)
        payload = json.loads("\n".join(buf))
        deep = payload["data"]["deep"]
        self.assertEqual(deep["measurement_mode"], "live_runtime")
        self.assertEqual(deep["resources"]["pressure"]["level"], "constrained")
        self.assertEqual(deep["performance"]["pressure_level"], "constrained")
        self.assertIn("fallback_count", deep["execution"])
        self.assertIn("verification_failed_count", deep["execution"])


if __name__ == "__main__":
    unittest.main()
