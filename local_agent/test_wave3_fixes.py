"""Focused regression tests for Wave 3 backlog, privacy, and portable-install fixes."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

from local_agent import live_capture, screen_find, uia_com, wake_engine
from local_agent.router_matchers import _IDE_RELAY_AG_RE, _match_ide_inspect, _match_job_search


class TestWave3Fixes(unittest.TestCase):
    def test_live_capture_password_rects_fail_closed_on_uia_error(self) -> None:
        with mock.patch.object(screen_find, "uia_password_rects_checked", return_value=([], False, "com_failed")):
            self.assertIsNone(live_capture._fetch_password_rects(42))
            img = Image.new("RGB", (64, 48), (200, 100, 50))
            out_img, blacked, cnt, reason = live_capture.apply_privacy_mask(
                img,
                hwnd=42,
                private_mode=True,
            )
            self.assertTrue(blacked)
            self.assertEqual(cnt, 0)
            self.assertEqual(reason, "password_rects_missing_or_stale")
            self.assertEqual(out_img.getpixel((10, 10)), (0, 0, 0))

        # Genuine empty result (ok=True, rects=[]) must NOT falsely black out the frame.
        with mock.patch.object(screen_find, "uia_password_rects_checked", return_value=([], True, "")):
            self.assertEqual(live_capture._fetch_password_rects(42), [])

    def test_job_search_rejects_instruction_filler_ep211_without_breaking_real_roles(self) -> None:
        bad = _match_job_search("find Step by step all theory jobs on linkedin")
        self.assertIsNotNone(bad)
        self.assertEqual(bad.kind, "ask_user")
        self.assertEqual(bad.args.get("slot"), "job_role")

        for phrase, exp_role in (
            ("find python jobs on linkedin", "python"),
            ("find data analyst jobs in mohali on naukri", "data analyst"),
            ("mere liye AutoCAD Designer jobs find karo", "AutoCAD Designer"),
        ):
            with self.subTest(phrase=phrase):
                it = _match_job_search(phrase)
                self.assertIsNotNone(it)
                self.assertEqual(it.kind, "job_search")
                self.assertEqual(it.target, exp_role)

    def test_ide_inspect_and_relay_handle_antigravita_typo_fl8(self) -> None:
        it1 = _match_ide_inspect("antigravita mein kya changes hue hain")
        self.assertIsNotNone(it1)
        self.assertEqual(it1.kind, "ide_inspect")
        self.assertEqual(it1.target, "changes")

        it2 = _match_ide_inspect("check antigravita status")
        self.assertIsNotNone(it2)
        self.assertEqual(it2.kind, "ide_inspect")
        self.assertTrue(_IDE_RELAY_AG_RE.search("check antigravita"))

        # Path containing antigravity still must not trigger ide_inspect.
        self.assertIsNone(_match_ide_inspect(r"read D:\workspace\.gemini\antigravity\notes.txt"))

    def test_uia_com_readonly_gen_dir_retries_under_aero_home(self) -> None:
        import comtypes.client  # type: ignore[import-untyped]

        with tempfile.TemporaryDirectory() as td:
            old_gen = comtypes.client.gen_dir
            calls: list[str | None] = []

            def _fake_get_module(_name: str):
                calls.append(comtypes.client.gen_dir)
                if len(calls) == 1:
                    raise PermissionError("read-only site-packages")
                return mock.sentinel.mod

            try:
                with (
                    mock.patch.dict(os.environ, {"AERO_HOME": td}),
                    mock.patch.object(comtypes.client, "GetModule", side_effect=_fake_get_module),
                ):
                    mod = uia_com._load_uia_module()
                self.assertIs(mod, mock.sentinel.mod)
                self.assertEqual(len(calls), 2)
                self.assertEqual(calls[1], os.path.join(td, "comtypes_gen"))
                self.assertTrue(Path(td, "comtypes_gen").is_dir())
            finally:
                comtypes.client.gen_dir = old_gen

    def test_wake_engine_resolve_home_dir_honors_aero_home(self) -> None:
        with mock.patch.dict(os.environ, {"AERO_HOME": r"D:\custom-aero-home"}):
            self.assertEqual(wake_engine._resolve_home_dir(), Path(r"D:\custom-aero-home"))

    def test_ask_tool_call_ollama_oom_skips_json_repair_and_cools_down(self) -> None:
        from local_agent.brain import AeroBrain

        with tempfile.TemporaryDirectory() as td:
            b = AeroBrain(env_path=Path(td) / ".env", config_path=Path(td) / "brain.json", environ={}, mode="ollama")
            specs = [{"name": "desktop.ping", "description": "ping", "params": {}}]
            with (
                mock.patch(
                    "local_agent.brain._http_post_json",
                    return_value=(500, None, 'HTTP 500: {"error":"llama-server startup failed: cudaMalloc failed: out of memory"}'),
                ) as mk_http,
                mock.patch.object(b, "ask_json", side_effect=AssertionError("must not repair-retry on HTTP 500 OOM!")),
            ):
                out, err = b.ask_tool_call("ping", specs=specs)
            self.assertIsNone(out)
            self.assertEqual(mk_http.call_count, 1)
            self.assertTrue(b.last_all_failed)
            self.assertIn("ollama", b.active_cooldowns())
            self.assertNotIn("validation_failed:", err)


if __name__ == "__main__":
    unittest.main()
