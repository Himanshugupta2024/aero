"""Regression tests for Aero Voice & Brain Reliability Milestone (A + B + C).

Covers:
1. Safe Ollama VRAM self-block reuse (exact model loaded vs wrong model vs low RAM still blocked).
2. Quota-aware provider fallback (Groq 429 fallback model, retry-after cooldowns, Gemini 429,
   missing OpenRouter, Ollama low-VRAM reporting, secret scrubbing).
3. Conservative Hindi/Devanagari/Hinglish routing with raw STT text preservation:
   - LinkedIn repeat navigation ('आप फिर से LinkedIn खोलो.')
   - Screen questions ('मेरा स्क्रीन देखो', 'स्क्रीन पर क्या चल रहा है?')
   - Antigravity / code-change questions -> dev_status (read-only git summary, protected ~/.aero blocked)
4. Honest AI-unavailable error responses (never silent generic 'Not understood' when all providers fail).
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from aero_core.safety.killswitch import KillSwitch

from local_agent import dev_copilot, resources, router as rmod, runner
from local_agent.brain import AeroBrain, BrainReply
from local_agent.executor import WindowsExecutor
from local_agent.memory import MemoryStore
from local_agent.models import Intent


class _DummyOverlay:
    enabled = False

    def start(self):
        return self

    def stop(self):
        pass

    def show_status(self, *_a, **_kw):
        pass


class _SpySpeaker:
    enabled = True

    def __init__(self):
        self.spoken: list[tuple[str, str]] = []

    def start(self):
        pass

    def stop(self):
        pass

    def cancel(self):
        pass

    def say_sync(self, text: str, *, clean: bool = True, lang: str = "en"):
        self.spoken.append((text, lang))
        return True


class _FakeHttpResp:
    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload


class _FakeClientCtx:
    def __init__(self, resp: _FakeHttpResp):
        self._resp = resp

    def __enter__(self):
        return self

    def __exit__(self, *_a):
        return False

    def get(self, _url: str):
        return self._resp


class TestBrainVoiceReliability(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.mem = MemoryStore(self.tmp_dir / "mem.sqlite")
        self.utt_log = self.tmp_dir / "utterances.jsonl"
        self.brain = AeroBrain(
            env_path=self.tmp_dir / ".env",
            config_path=self.tmp_dir / "brain.json",
            environ={
                "GROQ_API_KEY": "gsk_DummyTestKeyForUnitTestsOnly123456",
                "GEMINI_API_KEY": "AIzaDummyTestKeyForUnitTestsOnly1234567",
            },
            mode="auto",
        )
        self.router = rmod.IntentRouter(memory=self.mem, brain=self.brain)

    def tearDown(self):
        self._tmp.cleanup()

    def test_ollama_vram_self_block_reuse_and_safety(self):
        low_vram_snap = resources.ResourceSnapshot(
            ram_total_mb=16167,
            ram_avail_mb=5200,
            ram_used_pct=67.8,
            commit_avail_mb=4800,
            vram_total_mb=4096,
            vram_free_mb=692,
            ts=time.time(),
        )
        low_ram_snap = resources.ResourceSnapshot(
            ram_total_mb=16167,
            ram_avail_mb=900,
            ram_used_pct=94.4,
            commit_avail_mb=2000,
            vram_total_mb=4096,
            vram_free_mb=692,
            ts=time.time(),
        )

        # 1) Exact model already loaded -> allowed despite low free VRAM (RAM/commit healthy)
        with (
            mock.patch.object(resources, "get_resource_snapshot", return_value=low_vram_snap),
            mock.patch.object(
                resources.httpx,
                "Client",
                return_value=_FakeClientCtx(_FakeHttpResp(200, {"models": [{"name": "qwen3.5:2b"}]})),
            ),
        ):
            ok, msg = resources.can_run_local_llm(
                ollama_url="http://127.0.0.1:11434/api/chat",
                target_model="qwen3.5:2b",
            )
        self.assertTrue(ok)
        self.assertIn("reusing already loaded", msg)

        # 2) Different model loaded -> still blocked (never launches a duplicate model into low VRAM)
        with (
            mock.patch.object(resources, "get_resource_snapshot", return_value=low_vram_snap),
            mock.patch.object(
                resources.httpx,
                "Client",
                return_value=_FakeClientCtx(_FakeHttpResp(200, {"models": [{"name": "llama3:8b"}]})),
            ),
        ):
            ok2, msg2 = resources.can_run_local_llm(
                ollama_url="http://127.0.0.1:11434/api/chat",
                target_model="qwen3.5:2b",
            )
        self.assertFalse(ok2)
        self.assertIn("different model loaded", msg2)

        # 3) Empty /api/ps -> still blocked on low VRAM
        with (
            mock.patch.object(resources, "get_resource_snapshot", return_value=low_vram_snap),
            mock.patch.object(
                resources.httpx,
                "Client",
                return_value=_FakeClientCtx(_FakeHttpResp(200, {"models": []})),
            ),
        ):
            ok3, msg3 = resources.can_run_local_llm(
                ollama_url="http://127.0.0.1:11434/api/chat",
                target_model="qwen3.5:2b",
            )
        self.assertFalse(ok3)
        self.assertIn("no model loaded", msg3)

        # 4) Low host RAM -> NEVER bypassed even if Ollama model is already loaded
        with (
            mock.patch.object(resources, "get_resource_snapshot", return_value=low_ram_snap),
            mock.patch.object(resources, "probe_ollama_loaded_model", return_value=(True, "already loaded (qwen3.5:2b)")),
        ):
            ok4, msg4 = resources.can_run_local_llm(
                ollama_url="http://127.0.0.1:11434/api/chat",
                target_model="qwen3.5:2b",
            )
        self.assertFalse(ok4)
        self.assertIn("Low RAM", msg4)

        # 5) Non-loopback URL rejected cleanly
        ok5, msg5 = resources.probe_ollama_loaded_model("http://example.com:11434/api/chat", "qwen3.5:2b")
        self.assertFalse(ok5)
        self.assertIn("non-loopback", msg5)

    def test_groq_429_fallback_model_and_retry_after_cooldown(self):
        called_models: list[str] = []

        def _fake_chat(*, model: str, **_kw):
            called_models.append(model)
            if model == "qwen/qwen3.8-27b":
                return BrainReply(False, "", "groq", model, "HTTP 429: RPD Limit 100. Please try again in 14m24s")
            return BrainReply(True, '{"steps":[]}', "groq", model)

        with mock.patch.object(self.brain, "_call_openai_chat", side_effect=_fake_chat):
            rep = self.brain._call_groq("hello", cfg=self.brain.load_config(), json_mode=True)
        self.assertTrue(rep.ok)
        self.assertEqual(called_models, ["qwen/qwen3.8-27b", "openai/gpt-oss-20b"])
        self.assertEqual(self.brain._parse_retry_after_s("Please try again in 14m24s"), 14 * 60 + 24)

    def test_provider_exhaustion_status_and_no_secret_leak(self):
        with (
            mock.patch.object(
                self.brain,
                "_call_groq",
                return_value=BrainReply(False, "", "groq", "qwen", "HTTP 429: requests per day (RPD) limit reached. Please try again in 10m"),
            ),
            mock.patch.object(
                self.brain,
                "_call_gemini",
                return_value=BrainReply(False, "", "gemini", "flash", "HTTP 429: You exceeded your current quota"),
            ),
            mock.patch.object(
                resources,
                "can_run_local_llm",
                return_value=(False, "Low VRAM: 692 MB free < 1200 MB required (no model loaded)"),
            ),
        ):
            picked, err = self.brain.ask_json("random conversational query")
        self.assertIsNone(picked)
        self.assertTrue(self.brain.last_all_failed)
        self.assertIn("groq=", err)
        self.assertIn("gemini=", err)
        self.assertIn("openrouter=key missing", err)
        self.assertIn("ollama=Low VRAM", err)
        self.assertNotIn("gsk_DummyTestKeyForUnitTestsOnly123456", err)
        self.assertNotIn("AIzaDummyTestKeyForUnitTestsOnly1234567", err)
        cds = self.brain.active_cooldowns()
        self.assertIn("groq", cds)
        self.assertIn("gemini", cds)
        self.assertIn("Cooldown:", self.brain.status_summary())
        hi_msg = self.brain.format_unavailable_reason("hi")
        self.assertIn("AI", hi_msg)
        self.assertIn("OpenRouter", hi_msg)

    def test_hindi_devanagari_hinglish_routing_and_raw_preservation(self):
        # 1) LinkedIn repeat navigation in Hindi
        li = self.router.route("आप फिर से LinkedIn खोलो.")
        self.assertEqual(len(li), 1)
        self.assertEqual(li[0].kind, "open_url")
        self.assertIn("linkedin.com", li[0].target)

        # 2) Screen questions stay on screen_qa
        for phrase in ("मेरा स्क्रीन देखो", "स्क्रीन पर क्या चल रहा है?", "screen par kya dikh raha hai"):
            sq = self.router.route(phrase)
            self.assertEqual(len(sq), 1, phrase)
            self.assertEqual(sq[0].kind, "screen_qa", phrase)

        # 3) Antigravity IDE inspection routes to ide_inspect (never hijacked to git dev_status) and preserves raw Devanagari
        raw_q = "अभी मेरी जो अंटी ग्रेविटी कोड है इसमें क्या क्या फिक्स किया गया है बताओ।"
        ds = self.router.route(raw_q)
        self.assertEqual(len(ds), 1)
        self.assertEqual(ds[0].kind, "ide_inspect")
        self.assertEqual(ds[0].args.get("app"), "antigravity")
        self.assertIn("अंटी ग्रेविटी कोड", ds[0].raw_text)

        # 4) Explicit Git / repository status queries stay strictly on dev_status
        self.assertEqual(self.router.route("git status")[0].kind, "dev_status")
        self.assertEqual(self.router.route("git diff")[0].kind, "dev_status")
        self.assertEqual(self.router.route("recent commits batao")[0].kind, "dev_status")

    def test_dev_copilot_git_summary_and_protected_path_block(self):
        # Protected ~/.aero path must stay refused
        aero_home = Path.home() / ".aero"
        refused = dev_copilot.summarize_recent_changes(aero_home)
        self.assertFalse(refused["ok"])
        self.assertIn("Refused protected path", refused["error"])

        # Real temp git repo summary (no shell, read-only)
        repo = self.tmp_dir / "sample_repo"
        repo.mkdir()
        subprocess.run(["git", "init", str(repo)], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@example.com"], check=True)
        subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True)
        (repo / "app.py").write_text("print('v1')\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(repo), "add", "app.py"], check=True)
        subprocess.run(["git", "-C", str(repo), "commit", "-m", "initial commit"], check=True, capture_output=True)
        (repo / "app.py").write_text("print('v2')\n", encoding="utf-8")

        # Real ~/.aero stays refused; for pytest/unittest temp dir under AppData\Local\Temp,
        # patch _is_safe_repo_path solely for the isolated fixture path without weakening prod guards.
        safe_orig = dev_copilot._is_safe_repo_path

        def _allow_only_fixture_repo(p: Path) -> bool:
            try:
                if p.resolve(strict=False) == repo.resolve(strict=False):
                    return True
            except Exception:
                pass
            return safe_orig(p)

        with mock.patch.object(dev_copilot, "_is_safe_repo_path", side_effect=_allow_only_fixture_repo):
            set_res = dev_copilot.set_active_project(self.mem, "antigravity", repo)
            self.assertTrue(set_res["ok"])
            ex = WindowsExecutor(overlay=None, killswitch=KillSwitch(), memory=self.mem)
            res = ex.run_all([Intent("dev_status", target="changes", args={"project_hint": "antigravity"}, raw_text="code changes")], reply_lang="hinglish")[0]
        self.assertTrue(res.ok, res.message)
        self.assertEqual(res.action_taken, "dev_status")
        self.assertIn("1 uncommitted changes", res.message)
        self.assertIn("initial commit", res.message)

    def test_honest_ai_unavailable_never_generic_not_understood(self):
        buf = io.StringIO()
        with (
            mock.patch.object(
                self.brain,
                "_call_groq",
                return_value=BrainReply(False, "", "groq", "qwen", "HTTP 429: daily limit reached"),
            ),
            mock.patch.object(
                self.brain,
                "_call_gemini",
                return_value=BrainReply(False, "", "gemini", "flash", "HTTP 429: quota exceeded"),
            ),
            mock.patch.object(
                resources,
                "can_run_local_llm",
                return_value=(False, "Low VRAM: 692 MB free < 1200 MB required (no model loaded)"),
            ),
            mock.patch.object(runner, "get_foreground_title", return_value="Desktop"),
            contextlib.redirect_stdout(buf),
        ):
            rc = asyncio.run(
                runner._run_text(
                    "aaj mausam kaisa hai",
                    dry_run=False,
                    use_overlay=False,
                    router=self.router,
                    use_llm=True,
                    utterance_log=self.utt_log,
                )
            )
        self.assertEqual(rc, 1)
        out = buf.getvalue()
        self.assertIn("[AI unavailable]", out)
        self.assertNotIn("[Not understood]", out)
        row = json.loads(self.utt_log.read_text(encoding="utf-8").strip().splitlines()[-1])
        self.assertEqual(row["status"], "ai_unavailable")


if __name__ == "__main__":
    unittest.main()
