"""Isolated unit & regression tests for Aero 2.0 Reliability (P1-P5).

Covers:
- P1: PDH GPU sample parser, Ollama model size estimation, preflight low-commit refusal.
- P2: Offline trace replay (all 7 failure classes, secret/audio/OCR stripping, 0 side effects).
- P3: Atomic validate-before-swap config/playbook writes + same-dir .bak rollback.
- P4: Shared ExecutionBudget bounds across _run_goal, planner.execute_plan, and playbooks.
- P5: aero doctor --deep --json and aero replay --json contract + secret-free output.
"""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from aero_core.safety.killswitch import KillSwitch

from local_agent import (
    atomic_config,
    cli,
    mic_config,
    planner,
    playbooks,
    resources,
    runner,
    trace_replay,
)
from local_agent.brain import AeroBrain, save_env_key
from local_agent.executor import WindowsExecutor
from local_agent.memory import MemoryStore
from local_agent.models import ExecutionResult, Intent


class TestAero2Reliability(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.mem = MemoryStore(self.tmp_dir / "mem.sqlite")
        self.brain = AeroBrain(
            env_path=self.tmp_dir / ".env",
            config_path=self.tmp_dir / "brain.json",
            environ={},
            mode="auto",
        )

    def tearDown(self):
        self._tmp.cleanup()

    # P1: Intelligent Resource Manager
    def test_p1_pdh_parser_estimator_and_preflight(self):
        samples = [
            {
                "InstanceName": "pid_1234_luid_0x00000000_0x0001209e_phys_0",
                "Path": r"\\host\gpu process memory(pid_1234)\dedicated usage",
                "CookedValue": 512 * 1024 * 1024,
            },
            {
                "InstanceName": "pid_1234_luid_0x00000000_0x0001209e_phys_0",
                "Path": r"\\host\gpu process memory(pid_1234)\shared usage",
                "CookedValue": 64 * 1024 * 1024,
            },
            {"InstanceName": "malformed", "Path": r"\\host\dedicated usage", "CookedValue": 100},
            {
                "InstanceName": "pid_9999_luid_0x00000000_0x0001209e_phys_0",
                "Path": r"\\host\gpu process memory(pid_9999)\dedicated usage",
                "CookedValue": 128 * 1024 * 1024,
            },
        ]
        agg = resources.parse_pdh_gpu_samples(samples)
        self.assertEqual(len(agg), 2)
        self.assertEqual(agg[0]["pid"], 1234)
        self.assertEqual(agg[0]["dedicated_mb"], 512.0)
        self.assertEqual(agg[0]["shared_mb"], 64.0)

        ollama_info = {
            "loaded": [{"name": "qwen3.5:2b", "size_mb": 1900.0, "size_vram_mb": 1700.0}],
            "installed": [{"name": "other:4b", "size_mb": 2600.0}],
        }
        est_loaded = resources.estimate_local_model_mb("qwen3.5:2b", ollama_info=ollama_info)
        self.assertEqual(est_loaded["already_loaded"], 1)
        self.assertEqual(est_loaded["vram_mb"], 1700)

        est_inst = resources.estimate_local_model_mb("other:4b", ollama_info=ollama_info)
        self.assertEqual(est_inst["already_loaded"], 0)
        self.assertGreater(est_inst["vram_mb"], 2600)

        low_commit = resources.ResourceSnapshot(16167, 4000, 75.0, 200, 4096, 3000, time.time())
        ok_pf, why_pf, meta = resources.preflight_local_server("ollama", snap=low_commit)
        self.assertFalse(ok_pf)
        self.assertIn("Low commit headroom", why_pf)
        self.assertEqual(meta["avail_commit_mb"], 200)

        # ensure_local_servers must skip spawning when preflight refuses
        with (
            mock.patch.object(runner, "_probe_http", return_value=False),
            mock.patch.object(resources, "preflight_local_server", return_value=(False, "Low commit", {})),
            mock.patch.object(runner.subprocess, "Popen") as popen_m,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            w_ok, o_ok = runner.ensure_local_servers(aero_home=self.tmp_dir)
        self.assertFalse(w_ok)
        self.assertFalse(o_ok)
        popen_m.assert_not_called()

    # P2: Offline Trace Replay & Sanitization
    def test_p2_trace_replay_all_7_classes_and_sanitization(self):
        dirty = {
            "turn_id": "t1",
            "utterance": "my password is SuperSecret99 and key gsk_DummyLeakKey1234567890",
            "raw_audio": "AAAA",
            "ocr_text": "private bank balance 99999",
            "screenshot": b"PNG",
            "routed": [{"kind": "answer", "target": "ok", "confirm": False}],
        }
        clean = trace_replay.sanitize_trace_record(dirty)
        self.assertNotIn("raw_audio", clean)
        self.assertNotIn("ocr_text", clean)
        self.assertNotIn("screenshot", clean)
        self.assertNotIn("SuperSecret99", clean["utterance"])
        self.assertNotIn("gsk_DummyLeakKey1234567890", clean["utterance"])

        # Export round-trip from temp utterances.jsonl
        src_log = self.tmp_dir / "utt.jsonl"
        dst_log = self.tmp_dir / "replay.jsonl"
        runner.log_utterance(
            "Chrome kholo",
            source="standby",
            intents=[Intent("open_app", target="Google Chrome", raw_text="Chrome kholo")],
            ok=False,
            status="not_understood",
            model_used="groq:qwen",
            fallback_reason="http_429",
            verified=False,
            permission="reversible",
            path=src_log,
        )
        exp = trace_replay.export_traces_from_jsonl(src_log, dst_log, only_failures=True)
        self.assertTrue(exp["ok"])
        self.assertEqual(exp["exported"], 1)
        loaded = trace_replay.load_trace_file(dst_log)
        self.assertEqual(loaded[0]["fallback_reason"], "http_429")
        self.assertEqual(loaded[0]["permission"], "reversible")

        # Built-in 12-case suite replays offline with zero side effects
        rep = trace_replay.replay_traces(trace_replay.builtin_regression_traces())
        self.assertTrue(rep["ok"], json.dumps(rep, ensure_ascii=False))
        self.assertEqual(rep["side_effects_attempted"], 0)
        self.assertEqual(rep["false_vision_count"], 0)
        self.assertEqual(rep["contamination_count"], 0)
        self.assertGreaterEqual(rep["total"], 12)

        # Stub executor hard-blocks any attempted live call
        stub = trace_replay.ReadOnlyStubExecutor()
        with self.assertRaises(RuntimeError):
            stub.execute_live("send_message")
        self.assertEqual(stub.side_effects_attempted, 1)

    # P3: Atomic Config & Playbook Reload + Rollback
    def test_p3_atomic_writes_validation_and_rollback(self):
        cfg_p = self.tmp_dir / "brain.json"
        ok1, _ = atomic_config.atomic_write_json(cfg_p, {"mode": "auto"})
        self.assertTrue(ok1)

        # Invalid schema MUST fail without touching live file
        ok2, _ = atomic_config.atomic_write_json(
            cfg_p,
            {"mode": "broken"},
            validator=lambda d: (d.get("mode") == "auto", "bad mode"),
        )
        self.assertFalse(ok2)
        self.assertEqual(json.loads(cfg_p.read_text(encoding="utf-8"))["mode"], "auto")

        # Valid update writes .bak in same directory and allows rollback
        ok3, _ = atomic_config.atomic_write_json(cfg_p, {"mode": "groq"})
        self.assertTrue(ok3)
        bak_p = atomic_config.backup_path_for(cfg_p)
        self.assertEqual(bak_p.parent, self.tmp_dir)
        self.assertTrue(bak_p.is_file())
        ok_rb, _ = atomic_config.restore_last_good(cfg_p)
        self.assertTrue(ok_rb)
        self.assertEqual(json.loads(cfg_p.read_text(encoding="utf-8"))["mode"], "auto")

        # save_env_key & save_preferred_mic write atomically with same-dir .bak
        env_p = self.tmp_dir / ".env"
        save_env_key("groq", "gsk_FirstDummyTestKeyValue123456", env_path=env_p, environ={})
        save_env_key("groq", "gsk_SecondDummyTestKeyValue12345", env_path=env_p, environ={})
        self.assertTrue(atomic_config.backup_path_for(env_p).is_file())

        mic_p = self.tmp_dir / "mic.json"
        mic_config.save_preferred_mic("realme Buds Air7", path=mic_p)
        mic_config.save_preferred_mic("Intel Array", path=mic_p)
        self.assertTrue(atomic_config.backup_path_for(mic_p).is_file())

        # Playbook atomic save refuses invalid playbook and rolls back cleanly
        pb_dir = self.tmp_dir / "playbooks"
        pb_v1 = {
            "name": "my_pb",
            "description": "v1",
            "triggers": ["my pb"],
            "steps": [{"action": "system_info", "params": {"metric": "time"}}],
        }
        pb_v2 = {**pb_v1, "description": "v2"}
        self.assertTrue(playbooks.save_playbook_atomic(pb_v1, playbooks_dir=pb_dir)[0])
        self.assertTrue(playbooks.save_playbook_atomic(pb_v2, playbooks_dir=pb_dir)[0])
        self.assertFalse(playbooks.save_playbook_atomic({"name": "my_pb", "steps": [{"action": "rm_rf"}]}, playbooks_dir=pb_dir)[0])
        self.assertEqual(playbooks.load_playbooks(pb_dir)["my_pb"]["description"], "v2")
        self.assertTrue(playbooks.rollback_playbook("my_pb", playbooks_dir=pb_dir)[0])
        self.assertEqual(playbooks.load_playbooks(pb_dir)["my_pb"]["description"], "v1")

    # P4: Bounded Agent Execution
    def test_p4_execution_budget_in_goal_planner_and_playbook(self):
        # 1) _run_goal halts at max_llm_calls without infinite retries
        ex = WindowsExecutor(overlay=None, killswitch=KillSwitch(), memory=self.mem, brain=self.brain)
        call_n = [0]

        def _fake_ask_json(*_a, **_kw):
            call_n[0] += 1
            return {"action": "scroll", "direction": "down"}, "mock"

        with (
            mock.patch.object(self.brain, "ask_json", side_effect=_fake_ask_json),
            mock.patch("local_agent.executor.get_screen_context", return_value=("Notepad", ["OK"])),
            mock.patch("local_agent.executor.get_foreground_rect", return_value=None),
            mock.patch("local_agent.executor.capture_screen_frame", return_value=None),
            mock.patch("local_agent.executor.read_screen_text", return_value=("Notepad", "some text here on screen")),
            mock.patch("local_agent.executor.frame_mad", return_value=None),
            mock.patch.object(ex, "_goal_cdp_snapshot", return_value=None),
            mock.patch.object(ex, "_goal_exec_step", return_value=("continue", ExecutionResult(True, "scrolled"))),
        ):
            res = ex._run_goal(Intent("goal_task", target="scroll down", args={"max_turns": 10, "max_llm_calls": 3}))
        self.assertFalse(res.ok)
        self.assertEqual(res.action_taken, "goal_budget_exceeded")
        self.assertEqual(call_n[0], 3)

        # 2) planner.execute_plan halts cleanly on pre-expired budget
        plan = planner.TaskPlan(
            plan_id="p_test",
            goal="check time",
            steps=[planner.Subtask(id="s1", title="time", action="system_info", params={"metric": "time"})],
        )
        expired_b = resources.ExecutionBudget(max_steps=1, max_seconds=0.0, started_at=time.monotonic() - 10.0)
        p_res = planner.execute_plan(plan, executor=ex, memory=self.mem, budget=expired_b)
        self.assertFalse(p_res["ok"])
        self.assertEqual(plan.steps[0].status, "skipped")

        # 3) playbooks.run_playbook honors Esc x2 killswitch immediately
        ks = KillSwitch()
        ks.trigger("Esc pressed twice")
        ex_ks = WindowsExecutor(overlay=None, killswitch=ks, memory=self.mem, brain=self.brain)
        pb_res = playbooks.run_playbook(playbooks.STARTER_PLAYBOOKS["focus_mode"], executor=ex_ks, memory=self.mem)
        self.assertFalse(pb_res["ok"])
        self.assertEqual(pb_res["status"], "stopped")

    # P5: Deep Diagnostics & CLI replay
    def test_p5_cli_doctor_deep_and_replay_json(self):
        fake_snap = resources.ResourceSnapshot(16167, 5000, 69.0, 4000, 4096, 3000, time.time())
        buf = io.StringIO()
        with (
            mock.patch.object(cli, "_probe_http", return_value=True),
            mock.patch.object(cli, "_mutex_held", return_value=False),
            mock.patch.object(resources, "get_resource_snapshot", return_value=fake_snap),
            mock.patch.object(resources, "probe_gpu_process_memory", return_value={"ok": True, "source": "pdh", "processes": []}),
            mock.patch.object(resources, "probe_ollama_models_info", return_value={"ok": True, "loaded": [], "installed": []}),
            mock.patch("local_agent.health_ptt.check_mcp_health", return_value={"ok": True, "total": 0, "errors": 0, "servers": []}),
            mock.patch("local_agent.mic_config.inspect_input_selection", return_value={"resolved_host": "MME", "resolved_native_rate": 44100, "variants": []}),
            contextlib.redirect_stdout(buf),
        ):
            rc = cli.main(["doctor", "--deep", "--json"])
        self.assertEqual(rc, 0)
        obj = json.loads(buf.getvalue().strip())
        self.assertTrue(obj["ok"])
        deep = obj["data"]["deep"]
        for key in ("mic", "stt", "providers", "ollama", "resources", "mcp", "recent_failures", "voice_latency"):
            self.assertIn(key, deep)

        buf2 = io.StringIO()
        with contextlib.redirect_stdout(buf2):
            rc2 = cli.main(["replay", "--json"])
        self.assertEqual(rc2, 0)
        rep_obj = json.loads(buf2.getvalue().strip())
        self.assertTrue(rep_obj["ok"])
        self.assertEqual(rep_obj["data"]["side_effects_attempted"], 0)

    def test_standby_whisper_offline_degraded_and_dedup(self):
        import array
        import asyncio
        import math
        from aero_core.audio.stt import LocalSpeechError
        from local_agent.router import IntentRouter

        # 1) Error classification and Windows CLI message mapping
        exc_off = LocalSpeechError("No local Whisper server. See Settings.", "detail")
        self.assertTrue(runner._is_local_whisper_offline_error(exc_off))
        self.assertEqual(runner._format_stt_error_for_cli(exc_off), runner._WHISPER_OFFLINE_MSG)
        self.assertFalse(runner._is_local_whisper_offline_error(RuntimeError("boom")))
        self.assertEqual(runner._format_stt_error_for_cli(RuntimeError("boom")), "boom")

        # 2) include_ollama=False skips Ollama probe/spawn
        with (
            mock.patch.object(runner, "_probe_http", return_value=False) as probe_m,
            mock.patch.object(resources, "preflight_local_server", return_value=(False, "Low commit", {})),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            w_ok, o_ok = runner.ensure_local_servers(aero_home=self.tmp_dir, include_ollama=False)
        self.assertFalse(w_ok)
        self.assertFalse(o_ok)
        self.assertTrue(all("11434" not in str(c) for c in probe_m.call_args_list))

        def _speech_blob(rate: int = 16000) -> bytes:
            n = int(rate * 0.6)
            tone = array.array("h", [int(8000 * math.sin(2.0 * math.pi * 300.0 * i / rate)) for i in range(n)])
            return tone.tobytes() + (b"\x00\x00" * int(rate * 0.7))

        async def _two_utts():
            rate = 16000
            chunk_b = int(rate * 0.02) * 2
            for _ in range(2):
                blob = _speech_blob(rate)
                for i in range(0, len(blob), chunk_b):
                    yield blob[i : i + chunk_b], rate

        class _Ov:
            enabled = False
            def __init__(self):
                self.statuses = []
            def start(self):
                return self
            def stop(self):
                pass
            def show_status(self, txt, _col=""):
                self.statuses.append(txt)

        class _Spk:
            enabled = False
            def start(self):
                pass
            def stop(self):
                pass
            def cancel(self):
                pass

        class _FailSTT:
            def __init__(self):
                self.calls = 0
                self.last_provider = "local"
                self.last_fallback_reason = ""
            async def transcribe(self, _pcm, _rate, *, local_only=False):
                self.calls += 1
                raise LocalSpeechError("No local Whisper server. See Settings.", "detail")

        router = IntentRouter(memory=self.mem, brain=self.brain)
        # 3) Startup preflight refused -> degraded banner, zero STT hits during cooldown
        stt_skip = _FailSTT()
        ov_skip = _Ov()
        ex_skip = WindowsExecutor(overlay=ov_skip, killswitch=KillSwitch(), memory=self.mem, brain=self.brain)
        buf_skip = io.StringIO()
        with (
            mock.patch.object(runner, "_active_input_device_label", return_value="IN[1] Mock Mic"),
            mock.patch.object(runner, "is_likely_primary_speech", return_value=(True, "ok")),
            contextlib.redirect_stdout(buf_skip),
        ):
            asyncio.run(
                runner._run_voice(
                    use_overlay=False,
                    use_tts=False,
                    standby=True,
                    audio_source=_two_utts(),
                    stt=stt_skip,
                    router=router,
                    executor=ex_skip,
                    speaker=_Spk(),
                    overlay=ov_skip,
                    utterance_log=self.tmp_dir / "utt1.jsonl",
                    whisper_ready=False,
                )
            )
        out_skip = buf_skip.getvalue()
        self.assertIn("Aero Standby Degraded", out_skip)
        self.assertNotIn("Aero Standby Ready", out_skip)
        self.assertEqual(stt_skip.calls, 0)
        self.assertIn("Whisper off · PTT: Ctrl+Alt+Space", ov_skip.statuses)

        # 4) Mid-session drop -> mapped error logged once, second utterance skipped during cooldown
        stt_drop = _FailSTT()
        ov_drop = _Ov()
        ex_drop = WindowsExecutor(overlay=ov_drop, killswitch=KillSwitch(), memory=self.mem, brain=self.brain)
        buf_drop = io.StringIO()
        with (
            mock.patch.object(runner, "_active_input_device_label", return_value="IN[1] Mock Mic"),
            mock.patch.object(runner, "is_likely_primary_speech", return_value=(True, "ok")),
            contextlib.redirect_stdout(buf_drop),
        ):
            asyncio.run(
                runner._run_voice(
                    use_overlay=False,
                    use_tts=False,
                    standby=True,
                    audio_source=_two_utts(),
                    stt=stt_drop,
                    router=router,
                    executor=ex_drop,
                    speaker=_Spk(),
                    overlay=ov_drop,
                    utterance_log=self.tmp_dir / "utt2.jsonl",
                    whisper_ready=True,
                )
            )
        out_drop = buf_drop.getvalue()
        self.assertEqual(stt_drop.calls, 1)
        self.assertEqual(out_drop.count(runner._WHISPER_OFFLINE_MSG), 1)
        self.assertNotIn("See Settings.", out_drop)


if __name__ == "__main__":
    unittest.main()
