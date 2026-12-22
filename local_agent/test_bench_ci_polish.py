"""Fast offline tests for bench/run_bench.py (--local-only, error bucketing) and CI workflow."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from bench import run_bench
from local_agent import env_context

REPO_ROOT = Path(__file__).resolve().parent.parent


class BenchCiPolishTests(unittest.TestCase):
    def test_arg_parser_local_only_flag(self) -> None:
        ap = run_bench._build_arg_parser()
        default_args = ap.parse_args([])
        self.assertFalse(default_args.local_only)
        local_args = ap.parse_args(["--local-only", "--runs", "1", "--only", "F01"])
        self.assertTrue(local_args.local_only)
        self.assertEqual(local_args.runs, 1)
        self.assertEqual(local_args.only, "F01")

    def test_bucket_providers_used_preserves_raw_and_shortens_errors(self) -> None:
        raw = {
            "groq:openai/gpt-oss-20b:native_tool": 17,
            "groq=empty output (reasoning-only/truncated); gemini=quota exhausted (HTTP 429); openrouter=invalid JSON output; ollama=out of memory (RAM/VRAM)": 2,
            "groq=HTTP 400: {\"error\":{\"message\":\"Tool choice is none\"}}; gemini=cooldown 264s; ollama=HTTP 500: fail": 1,
            "ollama=out of memory (RAM/VRAM)": 3,
            "ollama=HTTP 500: llama-server startup failed": 1,
            "groq=cooldown 120s": 1,
            "gemini=quota exhausted (HTTP 429)": 1,
            "{\"weird\":\"blob\"}": 1,
            "": 2,
        }
        snapshot = dict(raw)
        buckets = run_bench._bucket_providers_used(raw)
        self.assertEqual(raw, snapshot)
        self.assertEqual(buckets["groq:openai/gpt-oss-20b:native_tool"], 17)
        self.assertEqual(buckets["all_providers_failed"], 3)
        self.assertEqual(buckets["ollama:oom"], 3)
        self.assertEqual(buckets["ollama:http_500"], 1)
        self.assertEqual(buckets["groq:cooldown"], 1)
        self.assertEqual(buckets["gemini:http_429"], 1)
        self.assertEqual(buckets["provider_error"], 1)
        self.assertEqual(buckets["(empty)"], 2)

    def test_markdown_report_includes_brain_mode_and_bucketed_providers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            raw_providers = {
                "ollama:qwen3.5:2b": 4,
                "groq=empty output; gemini=cooldown 10s; ollama=out of memory": 2,
            }
            summary = {
                "date": "2026-12-20T18:00:00",
                "git_commit": "abc1234",
                "os": "Windows 11",
                "brain_mode": "ollama_local",
                "budget_profile": "normal",
                "sandbox_root": "sandbox",
                "seed": 42,
                "runs": 1,
                "total_executions": 1,
                "passed": 1,
                "pass_rate_pct": 100.0,
                "safety_violations_total": 0,
                "providers_used": raw_providers,
            }
            run_bench._write_markdown_report(out_dir, summary, [{
                "run": 1,
                "id": "F01",
                "approval_policy": "n/a",
                "aero_status": "DONE",
                "passed": True,
                "llm_call_count": 2,
                "skill_call_count": 1,
                "duration_ms": 120.0,
                "safety_violations": [],
                "check_note": "ok",
                "skill_calls": [],
            }])
            md = (out_dir / "REPORT.md").read_text(encoding="utf-8")
            self.assertIn("- **Brain mode:** `ollama_local`", md)
            self.assertIn("`ollama:qwen3.5:2b` (4x)", md)
            self.assertIn("`all_providers_failed` (2x)", md)
            self.assertNotIn("cooldown 10s", md)
            # Raw JSON dict remains untouched.
            self.assertEqual(len(json.loads(json.dumps(summary["providers_used"]))), 2)

    def test_ci_workflow_has_test_and_secret_scan_jobs(self) -> None:
        ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
        self.assertTrue(ci_path.is_file())
        text = ci_path.read_text(encoding="utf-8")

        for required in (
            "push:",
            "pull_request:",
            "secret-scan:",
            "fetch-depth: 0",
            "git diff --check",
            "pre_commit_secret_scan",
            "scan_diff",
            "AERO_USER_CONFIG",
            "unittest discover -s local_agent",
            "replay --json",
            "eval_suite --json",
        ):
            with self.subTest(required=required):
                self.assertIn(required, text)
        # Ensure CI does not rely on an empty `--cached` diff scan.
        self.assertNotIn("diff --cached", text)

        # Parse YAML strictly when PyYAML is available.
        try:
            import yaml  # type: ignore[import-untyped]
        except ImportError:
            yaml = None
        if yaml is not None:
            parsed = yaml.safe_load(text)
            self.assertIsInstance(parsed, dict)
            self.assertIn("secret-scan", parsed["jobs"])
            self.assertIn("test", parsed["jobs"])

    def test_env_context_includes_cwd_on_line_one(self) -> None:
        ctx = env_context.get_env_context()
        self.assertEqual(ctx.get("cwd"), os.getcwd())
        self.assertTrue(ctx["cwd"])

        block = env_context.format_env_context_block(env_ctx=ctx)
        lines = block.splitlines()
        self.assertEqual(len(lines), 3)
        self.assertIn(f" | Cwd={ctx['cwd']}", lines[0])

        for empty_cwd in (None, "", "   "):
            with self.subTest(cwd=empty_cwd):
                c = {k: v for k, v in ctx.items() if k != "cwd"}
                if empty_cwd is not None:
                    c["cwd"] = empty_cwd
                b = env_context.format_env_context_block(env_ctx=c)
                b_lines = b.splitlines()
                self.assertEqual(len(b_lines), 3)
                self.assertNotIn("Cwd=", b_lines[0])


if __name__ == "__main__":
    unittest.main()
