"""Isolated tests for Aero 3.0 Phase 3 — Skill 4: Image Generation Agent."""

from __future__ import annotations

import base64
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_agent import image_gen, permission_policy
from local_agent.memory import MemoryStore
from local_agent.mission_engine import MissionEngine
from local_agent.skill_registry import build_default_registry
from local_agent.task_state import TaskStateStore


def _fake_png_bytes() -> bytes:
    from io import BytesIO
    from PIL import Image

    buf = BytesIO()
    Image.new("RGB", (64, 64), (30, 120, 200)).save(buf, format="PNG")
    return buf.getvalue()


class _FakeResp:
    def __init__(self, status_code: int, payload: dict) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> dict:
        return self._payload


class TestImageGenerationAgent(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.out_dir = self.root / "images"
        self.ledger = self.root / "ledger.jsonl"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_provider_check_masks_keys_and_gates_local_diffusion(self) -> None:
        fake_snap = mock.Mock(ram_avail_mb=2048, vram_free_mb=3500)
        with mock.patch("local_agent.image_gen.get_resource_snapshot", return_value=fake_snap):
            res = image_gen.check_image_providers(environ={"GEMINI_API_KEY": "AIzaFAKE_SECRET_1234567890123456"})
        self.assertTrue(res["ok"])
        self.assertTrue(res["providers"]["gemini"]["configured"])
        self.assertFalse(res["providers"]["openai"]["configured"])
        self.assertFalse(res["local_diffusion_allowed"])
        self.assertNotIn("AIzaFAKE_SECRET", str(res))

    def test_cloud_gemini_mock_and_explicit_failure(self) -> None:
        b64 = base64.b64encode(_fake_png_bytes()).decode("ascii")
        with mock.patch("local_agent.image_gen.is_protected_path", return_value=(False, "")):
            r = image_gen.generate_image(
                "modern engineering banner",
                provider="gemini",
                output_dir=self.out_dir,
                environ={"GEMINI_API_KEY": "AIzaFAKE_12345678901234567890"},
                ledger_path=self.ledger,
                http_post=lambda *a, **kw: _FakeResp(200, {"predictions": [{"bytesBase64Encoded": b64}]}),
            )
            self.assertTrue(r["ok"], r)
            self.assertEqual(r["mode"], "cloud_generated")
            self.assertFalse(r["fallback_used"])
            self.assertTrue(Path(r["path"]).is_file())

            # Explicit cloud failure stays honest (no silent banner substitution).
            rf = image_gen.generate_image(
                "car photo",
                provider="gemini",
                output_dir=self.out_dir,
                environ={"GEMINI_API_KEY": "AIzaFAKE_12345678901234567890"},
                ledger_path=self.ledger,
                http_post=lambda *a, **kw: _FakeResp(403, {}),
            )
            self.assertFalse(rf["ok"])
            self.assertIn("403", rf["error"])

    def test_auto_pillow_fallback_and_edit_ops_and_history(self) -> None:
        with (
            mock.patch("local_agent.image_gen.is_protected_path", return_value=(False, "")),
            mock.patch("local_agent.social_studio.is_protected_path", return_value=(False, "")),
        ):
            r = image_gen.generate_image(
                "AutoCAD Launch Post",
                provider="auto",
                output_dir=self.out_dir,
                key_points=["2D drafting tips", "Mohali fresher guide"],
                environ={},
                ledger_path=self.ledger,
            )
            self.assertTrue(r["ok"], r)
            self.assertEqual(r["mode"], "pillow_fallback")
            self.assertTrue(r["fallback_used"])
            src = Path(r["path"])
            self.assertTrue(src.is_file())

            er = image_gen.edit_image(src, "resize", params={"width": 600, "height": 315}, output_dir=self.out_dir, ledger_path=self.ledger)
            self.assertTrue(er["ok"], er)
            self.assertEqual(er["dimensions"], "600x315")

            ec = image_gen.edit_image(er["path"], "crop", params={"box": [0, 0, 300, 200]}, output_dir=self.out_dir, ledger_path=self.ledger)
            self.assertTrue(ec["ok"], ec)
            self.assertEqual(ec["dimensions"], "300x200")

            et = image_gen.edit_image(ec["path"], "text_overlay", params={"text": "Aero 3.0"}, output_dir=self.out_dir, ledger_path=self.ledger)
            self.assertTrue(et["ok"], et)
            self.assertTrue(Path(et["path"]).is_file())

            hist = image_gen.list_generated_images(ledger_path=self.ledger)
            self.assertEqual(len(hist), 4)

    def test_protected_path_blocked_and_mission_dry_run(self) -> None:
        bad = image_gen.generate_image("test", output_dir=Path.home() / ".ssh", dry_run=True)
        self.assertFalse(bad["ok"])

        reg = build_default_registry()
        sample_path = str(Path.home() / "Documents" / "sample.png")
        cases = (
            ("image.providers", {}, "readonly"),
            ("image.generate", {"prompt": "car"}, "reversible_local"),
            ("image.edit", {"path": sample_path, "operation": "resize"}, "reversible_local"),
            ("image.history", {}, "readonly"),
        )
        for nm, sample_params, tier in cases:
            sp = reg.get(nm)
            self.assertIsNotNone(sp)
            dec = permission_policy.classify_skill_permission(nm, sample_params, declared_tier=sp.permission_tier)
            self.assertEqual(dec.tier, tier)

        me = MissionEngine(store=TaskStateStore(self.root / "m.sqlite"), registry=reg, memory=MemoryStore(path=self.root / "mem.sqlite"))
        m = me.create_and_plan(
            "image dry run",
            explicit_steps=[{"step_id": "ig1", "skill": "image.generate", "params": {"prompt": "banner", "provider": "pillow"}}],
            replay=True,
        )
        out = me.run_mission(m["task_id"], dry_run=True)
        self.assertEqual(out["status"], "COMPLETED")
        self.assertEqual(out["side_effects_attempted"], 0)


if __name__ == "__main__":
    unittest.main()
