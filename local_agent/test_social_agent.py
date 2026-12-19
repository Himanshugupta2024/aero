"""Isolated tests for Aero 3.0 Phase 3 — Skill 5: LinkedIn Content Agent."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_agent import permission_policy, social_studio
from local_agent.memory import MemoryStore
from local_agent.mission_engine import MissionEngine
from local_agent.skill_registry import build_default_registry
from local_agent.task_state import TaskStateStore


class TestLinkedInContentAgent(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.drafts = self.root / "drafts"
        self.assets = self.root / "assets"
        self.ledger = self.root / "img_ledger.jsonl"
        self.mem = MemoryStore(path=self.root / "mem.sqlite")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_research_topics_via_rss_no_scraping(self) -> None:
        def _fake_rss(query: str, lang: str, limit: int) -> dict:
            return {
                "ok": True,
                "items": [
                    {"title": "CAD Automation Gains Speed", "source": "TechDaily", "link": "https://example.com/1"},
                    {"title": "Local AI Assistants on Windows", "source": "DevNews", "link": "https://example.com/2"},
                ],
            }

        res = social_studio.research_linkedin_topics("CAD automation", rss_fetcher=_fake_rss)
        self.assertTrue(res["ok"])
        self.assertEqual(res["count"], 2)
        self.assertIn("zero linkedin scraping", res["source_note"].lower())

        bad = social_studio.research_linkedin_topics("CAD", rss_fetcher=lambda **kw: {"ok": False, "error": "timeout"})
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["topics"], [])

    def test_generate_post_with_pillow_graphic_and_payload_builder(self) -> None:
        with (
            mock.patch("local_agent.image_gen.is_protected_path", return_value=(False, "")),
            mock.patch("local_agent.social_studio.is_protected_path", return_value=(False, "")),
        ):
            post = social_studio.generate_linkedin_post(
                "AutoCAD Automation Workflow",
                key_points=["Faster drawing checks", "Zero manual errors"],
                hashtags=["AutoCAD", "Engineering"],
                generate_graphic=True,
                image_provider="pillow",
                publish_at="tomorrow 10am",
                drafts_dir=self.drafts,
                asset_out_dir=self.assets,
                ledger_path=self.ledger,
                memory=self.mem,
            )
        self.assertTrue(post["ok"], post)
        self.assertTrue(post["graphic"]["ok"])
        self.assertTrue(Path(post["graphic"]["path"]).is_file())
        self.assertTrue(Path(post["draft_path"]).is_file())
        self.assertGreaterEqual(len(self.mem.list_calendar_events(limit=5)), 1)

        # Unconfigured env -> honest manual_handoff.
        handoff = social_studio.build_linkedin_api_payload(post["draft_id"], drafts_dir=self.drafts, environ={})
        self.assertTrue(handoff["ok"])
        self.assertEqual(handoff["mode"], "manual_handoff")
        self.assertFalse(handoff["can_publish_via_api"])
        self.assertIn("LINKEDIN_ACCESS_TOKEN", handoff["missing"])

        # Configured env -> official API payload preview, secret token NEVER leaked, still approval-gated!
        fake_tok = "SECRET_LI_TOKEN_9876543210"
        ready = social_studio.build_linkedin_api_payload(
            post["draft_id"],
            drafts_dir=self.drafts,
            environ={"LINKEDIN_ACCESS_TOKEN": fake_tok, "LINKEDIN_PERSON_URN": "urn:li:person:test123"},
        )
        self.assertTrue(ready["ok"])
        self.assertEqual(ready["mode"], "official_api_ready")
        self.assertTrue(ready["requires_approval"])
        self.assertEqual(ready["payload_preview"]["author"], "urn:li:person:test123")
        self.assertNotIn(fake_tok, str(ready))

    def test_permissions_and_mission_engine_dry_run(self) -> None:
        reg = build_default_registry()
        for nm, want_tier in (
            ("social.research_topics", "readonly"),
            ("social.draft", "reversible_local"),
            ("social.prepare_payload", "readonly"),
            ("social.publish", "public_publish"),
        ):
            sp = reg.get(nm)
            self.assertIsNotNone(sp)
            dec = permission_policy.classify_skill_permission(nm, {"topic": "x", "draft_id": "sd-1"}, declared_tier=sp.permission_tier)
            self.assertEqual(dec.tier, want_tier)
        self.assertTrue(
            permission_policy.classify_skill_permission("social.publish", {"draft_id": "sd-1"}, declared_tier="readonly").requires_approval
        )

        me = MissionEngine(store=TaskStateStore(self.root / "m.sqlite"), registry=reg, memory=self.mem)
        m = me.create_and_plan(
            "linkedin draft dry run",
            explicit_steps=[{"step_id": "sd1", "skill": "social.draft", "params": {"topic": "Aero 3.0", "generate_graphic": True, "image_provider": "pillow"}}],
            replay=True,
        )
        out = me.run_mission(m["task_id"], dry_run=True)
        self.assertEqual(out["status"], "COMPLETED")
        self.assertEqual(out["side_effects_attempted"], 0)


if __name__ == "__main__":
    unittest.main()
