"""Headless offline unit tests for Aero 2.0 — P4 Advanced Intelligence."""

from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from local_agent import eval_suite, integrations, project_context, recommendations, resources
from local_agent.app_index import AppIndex
from local_agent.brain import AeroBrain, DEFAULT_HOME_DIR
from local_agent.memory import MemoryStore
from local_agent.router import IntentRouter


class TestP4AdvancedIntelligence(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.mem = MemoryStore(path=self.root / "m.sqlite")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_01_local_vlm_opt_in_and_vram_swap(self) -> None:
        b = AeroBrain(env_path=self.root / ".env", config_path=self.root / "b.json", environ={}, mode="ollama")
        cfg = b.load_config()
        # Unconfigured VLM skips cleanly without posting PNG bytes to text-only model.
        with mock.patch("local_agent.brain._http_post_json") as m_post:
            rep = b._call_ollama("find icon", cfg=cfg, image_png=b"\x89PNGfake")
        self.assertFalse(rep.ok)
        self.assertIn("ollama_vlm_model", rep.error)
        m_post.assert_not_called()

        # Configured VLM respects VRAM gate and unloads text model before running with keep_alive="60s".
        cfg_vlm = dict(cfg, ollama_vlm_model="moondream:latest")
        with (
            mock.patch.object(resources, "can_run_local_llm", return_value=(False, "Low VRAM: 400 MB free")),
            mock.patch.object(resources, "unload_ollama") as m_unload,
            mock.patch("local_agent.brain._http_post_json") as m_post,
        ):
            r_skip = b._call_ollama("find icon", cfg=cfg_vlm, image_png=b"\x89PNGfake")
        self.assertFalse(r_skip.ok)
        self.assertIn("Low VRAM", r_skip.error)
        m_unload.assert_not_called()
        m_post.assert_not_called()

        with (
            mock.patch.object(resources, "can_run_local_llm", return_value=(True, "ok")),
            mock.patch.object(resources, "unload_ollama", return_value=True) as m_unload,
            mock.patch("local_agent.brain._http_post_json", return_value=(200, {"message": {"content": "ok"}}, "")) as m_post,
        ):
            r_ok = b._call_ollama("find icon", cfg=cfg_vlm, image_png=b"\x89PNGfake")
        self.assertTrue(r_ok.ok)
        self.assertEqual(r_ok.model, "moondream:latest")
        m_unload.assert_called_once()
        sent_payload = m_post.call_args[0][2]
        self.assertEqual(sent_payload["model"], "moondream:latest")
        self.assertEqual(sent_payload["keep_alive"], "60s")
        self.assertIn("images", sent_payload["messages"][-1])

    def test_02_project_context_bounded_scrubbed_and_path_guard(self) -> None:
        repo_dir = self.root / "demo_repo"
        repo_dir.mkdir()
        ok_p, _ = self.mem.upsert_project(
            "demo",
            path=str(repo_dir),
            summary="Building Aero P4 intelligence layer",
            last_task="Wrote eval_suite",
            next_step="Run verification",
        )
        self.assertTrue(ok_p)
        self.mem.remember_fact("editor", "vscode")
        self.mem.log_episode("open vscode", "ok", app="demo")

        fake_git = {
            "ok": True,
            "branch": "main",
            "dirty_count": 2,
            "recent_commits": ["abc1234 Add P4 with sk-1234567890abcdefghijklmnop"],
        }
        with (
            mock.patch("local_agent.project_context._is_safe_repo_path", return_value=True),
            mock.patch("local_agent.project_context.inspect_repo", return_value=fake_git),
        ):
            ctx = project_context.build_project_context("demo", memory=self.mem, max_chars=900)
        self.assertTrue(ctx["ok"])
        self.assertLessEqual(len(ctx["context_text"]), 900)
        self.assertIn("Git: main (dirty: 2)", ctx["context_text"])
        self.assertNotIn("sk-1234567890abcdefghijklmnop", ctx["context_text"])
        self.assertIn("editor=vscode", ctx["context_text"])

        # Protected ~/.aero path is blocked cleanly without calling inspect_repo.
        self.mem.upsert_project("secretproj", path=str(DEFAULT_HOME_DIR), summary="blocked")
        with mock.patch("local_agent.project_context.inspect_repo") as m_git:
            bctx = project_context.build_project_context("secretproj", memory=self.mem)
        self.assertTrue(bctx["ok"])
        self.assertIn("blocked", bctx["git"])
        m_git.assert_not_called()

    def test_03_recommendations_read_only_ranking(self) -> None:
        ok_q, _aid = self.mem.queue_approval("test", json.dumps({"kind": "open_app", "target": "notepad"}), "Approve test")
        self.assertTrue(ok_q)
        for _ in range(3):
            self.mem.log_episode("open chrome", "ok", app="Chrome")
            self.mem.log_episode("open linkedin", "ok", app="Chrome")
        log_p = self.root / "utt.jsonl"
        now = time.time()
        rows = [
            json.dumps({"ts": now, "status": "not_understood", "utterance": "play synthwave mix"}),
            json.dumps({"ts": now, "status": "not_understood", "normalized_text": "Play synthwave mix"}),
        ]
        log_p.write_text("\n".join(rows), encoding="utf-8")

        recs = recommendations.generate_recommendations(memory=self.mem, utterances_path=log_p, limit=3, now=now)
        self.assertEqual(len(recs), 3)
        kinds = [r["kind"] for r in recs]
        self.assertEqual(kinds[0], "approvals")
        self.assertIn("macro_suggestion", kinds)
        self.assertIn("alias_review", kinds)
        self.assertTrue(all(r["approval_required"] for r in recs))

    def test_04_integrations_no_secret_leak_and_safe_targets(self) -> None:
        mcp_p = self.root / "mcp.json"
        mcp_p.write_text(
            json.dumps({
                "mcpServers": {
                    "github": {"command": "npx", "env": {"TOKEN": "ghp_SUPERSECRET1234567890"}},
                    "old_srv": {"command": "foo", "disabled": True},
                }
            }),
            encoding="utf-8",
        )
        fake_idx = mock.Mock(spec=AppIndex)
        fake_idx.resolve_app.return_value = None
        probed = integrations.probe_integrations(app_index=fake_idx, mcp_config_path=mcp_p)
        blob = json.dumps(probed)
        self.assertNotIn("ghp_SUPERSECRET1234567890", blob)
        self.assertIn("github", blob)
        self.assertNotIn("old_srv", blob)

        sp = integrations.build_integration_target("spotify", "lofi beats", app_index=fake_idx)
        self.assertTrue(sp["ok"])
        self.assertTrue(sp["target"].startswith("https://open.spotify.com/search/"))

        bad_q = integrations.build_integration_target("github", "foo; rm -rf /")
        self.assertFalse(bad_q["ok"])
        bad_p = integrations.build_integration_target("vscode", project_path=str(DEFAULT_HOME_DIR))
        self.assertFalse(bad_p["ok"])

    def test_05_eval_suite_offline_and_baseline_regression_detection(self) -> None:
        rep = eval_suite.run_eval_suite(with_logs=False, save=False)
        self.assertTrue(rep["ok"], msg=eval_suite.format_eval_summary(rep))
        self.assertGreaterEqual(rep["routing"]["total"], 70)
        self.assertEqual(rep["visual"]["wrong_click_pct"], 0.0)
        self.assertTrue(rep["safety"]["ok"])

        base = {
            "routing": {"pct": 100.0},
            "visual": {"success_pct": 100.0, "wrong_click_pct": 0.0},
        }
        bad_rep = {
            "routing": {"pct": 95.0},
            "visual": {"success_pct": 90.0, "wrong_click_pct": 10.0},
            "safety": {"passed": 5, "total": 6},
        }
        regs = eval_suite.compare_with_baseline(bad_rep, base)
        self.assertEqual(len(regs), 4)

    def test_06_reversed_send_message_quick_win(self) -> None:
        r = IntentRouter(
            AppIndex(),
            brain=AeroBrain(env_path=self.root / ".env", config_path=self.root / "b.json", environ={}, mode="ollama"),
            memory=self.mem,
        )
        its = r.route("Now send hello message to mummy.")
        self.assertEqual(len(its), 1)
        self.assertEqual(its[0].kind, "send_message")
        self.assertEqual(its[0].target.lower(), "mummy")
        self.assertEqual(its[0].args.get("text"), "hello")
        self.assertEqual(its[0].args.get("channel"), "whatsapp")

    def test_07_live_session_fixes_groq_fallback_job_related_and_honesty_guard(self) -> None:
        from local_agent import brain as brain_mod

        self.assertIn("openai/gpt-oss-20b", brain_mod.GROQ_CHAT_FALLBACK_MODELS)
        self.assertNotIn("llama-3.3-70b-versatile", brain_mod.GROQ_CHAT_FALLBACK_MODELS)

        b = AeroBrain(
            env_path=self.root / ".env",
            config_path=self.root / "b.json",
            environ={"GROQ_API_KEY": "gsk_test12345678901234567890"},
            mode="auto",
        )
        cfg = b.load_config()
        calls: list[str] = []

        def _fake_oai(**kw):
            calls.append(kw["model"])
            if kw["model"] == cfg["groq_model"]:
                return brain_mod.BrainReply(False, "", "groq", kw["model"], "HTTP 404: model not found")
            return brain_mod.BrainReply(True, "ok", "groq", kw["model"])

        with mock.patch.object(b, "_call_openai_chat", side_effect=_fake_oai):
            rep = b._call_groq("hello", cfg=cfg)
        self.assertTrue(rep.ok)
        self.assertEqual(calls[:2], [cfg["groq_model"], "openai/gpt-oss-20b"])

        # OpenRouter empty reasoning-only content produces diagnostic error.
        with mock.patch(
            "local_agent.brain._http_post_json",
            return_value=(200, {"choices": [{"finish_reason": "length", "message": {"content": "", "reasoning": "thinking..."}}]}, ""),
        ):
            r_or = b._call_openai_chat(
                provider="openrouter",
                url="https://example.invalid",
                key="k",
                model="openrouter/free",
                prompt="hi",
            )
        self.assertFalse(r_or.ok)
        self.assertIn("reasoning-only", r_or.error)

        # Router extracts AutoCAD from "Now find job, AutoCAD related." and guards honesty/bulk-apply.
        r = IntentRouter(AppIndex(), brain=b, memory=self.mem)
        js = r.route("Now find job, AutoCAD related.")
        self.assertEqual(len(js), 1)
        self.assertEqual(js[0].kind, "job_search")
        self.assertEqual(js[0].target.lower(), "autocad")

        for phrase in ("Why manually? You can do it.", "auto apply for me"):
            with self.subTest(phrase=phrase):
                ans = r.route(phrase)
                self.assertEqual(len(ans), 1)
                self.assertEqual(ans[0].kind, "answer")
                self.assertIn("prefill this job", ans[0].target.lower())

        # "All fresher job." now asks filter vs single job (never blanket auto-apply).
        f_ask = r.route("All fresher job.")
        self.assertEqual(len(f_ask), 1)
        self.assertEqual(f_ask[0].kind, "ask_user")
        self.assertEqual(f_ask[0].args.get("slot"), "job_select")


if __name__ == "__main__":
    unittest.main()
