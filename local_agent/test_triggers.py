"""Unit tests for local_agent.triggers (fail-closed standing policy, file watcher, scheduler, tray)."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

from local_agent import triggers
from local_agent.skill_registry import SkillRegistry


class TriggersTests(unittest.TestCase):
    def test_standing_policy_missing_or_corrupt_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "standing_policy.json"
            pol = triggers.load_standing_policy(missing)
            self.assertFalse(pol["enabled"])
            self.assertFalse(pol["exists"])
            self.assertEqual(pol["rules"], [])

            dec = triggers.evaluate_standing_policy(pol, skill="files.list", tier="readonly")
            self.assertFalse(dec["allowed"])
            self.assertTrue(dec["require_approval"])

            bad = Path(td) / "bad.json"
            bad.write_text("{not-json", encoding="utf-8")
            pol_bad = triggers.load_standing_policy(bad)
            self.assertFalse(pol_bad["enabled"])
            self.assertEqual(pol_bad["rules"], [])
            self.assertTrue(pol_bad["errors"])

    def test_standing_policy_rejects_high_tier_empty_scope_and_expiry(self) -> None:
        now = 1_700_000_000.0
        for bad_tier in ("external_comms", "public_publish", "job_submit", "financial_destructive", "admin"):
            with self.subTest(bad_tier=bad_tier):
                pol = {
                    "enabled": True,
                    "rules": [
                        {
                            "id": "r1",
                            "enabled": True,
                            "scope": {"skills": ["*"]},
                            "max_tier": bad_tier,
                            "rate_limit_per_hour": 5,
                        }
                    ],
                }
                ok, msg, norm = triggers.validate_standing_policy(pol, now_ts=now)
                self.assertFalse(ok)
                self.assertIn("exceeds allowed cap", msg)
                self.assertEqual(norm["rules"], [])

        # Save refuses high-tier escalation without writing the file.
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "standing_policy.json"
            saved, err = triggers.save_standing_policy(
                {
                    "enabled": True,
                    "rules": [
                        {
                            "id": "escalate",
                            "enabled": True,
                            "scope": {"skills": ["email.send"]},
                            "max_tier": "external_comms",
                        }
                    ],
                },
                out,
                now_ts=now,
            )
            self.assertFalse(saved)
            self.assertFalse(out.exists())
            self.assertIn("external_comms", err)

        # Empty scope rejected.
        ok_empty, _msg, norm_empty = triggers.validate_standing_policy(
            {
                "enabled": True,
                "rules": [{"id": "empty", "enabled": True, "scope": {}, "max_tier": "readonly"}],
            },
            now_ts=now,
        )
        self.assertFalse(ok_empty)
        self.assertEqual(norm_empty["rules"], [])

        # Expired rule (expires_at and created_at+ttl_s) rejected.
        ok_exp, _msg, norm_exp = triggers.validate_standing_policy(
            {
                "enabled": True,
                "rules": [
                    {
                        "id": "expired_ts",
                        "enabled": True,
                        "scope": {"skills": ["files.list"]},
                        "max_tier": "readonly",
                        "expires_at": now - 10.0,
                    },
                    {
                        "id": "expired_ttl",
                        "enabled": True,
                        "scope": {"skills": ["files.list"]},
                        "max_tier": "readonly",
                        "created_at": now - 100.0,
                        "ttl_s": 50.0,
                    },
                ],
            },
            now_ts=now,
        )
        self.assertFalse(ok_exp)
        self.assertEqual(norm_exp["rules"], [])

    def test_evaluate_standing_policy_scope_rate_limit_and_spoof_defense(self) -> None:
        now = 1_700_000_000.0
        allowed_dir = Path("D:/safe_inbox")
        pol = {
            "enabled": True,
            "rules": [
                {
                    "id": "read_docs",
                    "enabled": True,
                    "scope": {"skills": ["files.list", "office.*"], "folders": [str(allowed_dir)]},
                    "max_tier": "readonly",
                    "expires_at": now + 600.0,
                    "rate_limit_per_hour": 2,
                }
            ],
        }
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "standing_policy.json"
            ok, msg = triggers.save_standing_policy(pol, out, now_ts=now)
            self.assertTrue(ok, msg)
            loaded = triggers.load_standing_policy(out, now_ts=now)
            self.assertTrue(loaded["enabled"])
            self.assertEqual(len(loaded["rules"]), 1)

        with mock.patch("local_agent.triggers.is_protected_path", return_value=(False, "")), \
             mock.patch("local_agent.permission_policy.is_protected_path", return_value=(False, "")):
            # Allowed within scope + folder + rate limit.
            d_ok = triggers.evaluate_standing_policy(
                loaded,
                skill="office.pdf_read",
                tier="readonly",
                target_path=allowed_dir / "report.pdf",
                now_ts=now,
                recent_timestamps={"read_docs": [now - 60]},
            )
            self.assertTrue(d_ok["allowed"])
            self.assertFalse(d_ok["require_approval"])
            self.assertEqual(d_ok["rule_id"], "read_docs")
            self.assertEqual(d_ok["rate_remaining"], 0)

            # Prefix confusion blocked (D:/safe_inbox_other is NOT inside D:/safe_inbox).
            d_prefix = triggers.evaluate_standing_policy(
                loaded,
                skill="office.pdf_read",
                tier="readonly",
                target_path=Path("D:/safe_inbox_other/report.pdf"),
                now_ts=now,
            )
            self.assertFalse(d_prefix["allowed"])

            # Windows case-insensitive folder match succeeds; traversal fails closed.
            d_case = triggers.evaluate_standing_policy(
                loaded,
                skill="office.pdf_read",
                tier="readonly",
                target_path=Path("d:/SAFE_INBOX/sub/report.pdf"),
                now_ts=now,
            )
            self.assertTrue(d_case["allowed"])
            d_trav = triggers.evaluate_standing_policy(
                loaded,
                skill="office.pdf_read",
                tier="readonly",
                target_path=Path("D:/safe_inbox/../other/report.pdf"),
                now_ts=now,
            )
            self.assertFalse(d_trav["allowed"])

            # Invalid rule id and secret filename echoes are scrubbed.
            _ok_bad, bad_msg, _norm_bad = triggers.validate_standing_policy(
                {
                    "enabled": True,
                    "rules": [{"id": "bad token=sk-1234567890abcdefghijklmnop", "enabled": True, "scope": {"skills": ["files.list"]}, "max_tier": "readonly"}],  # secret-scan: allow
                },
                now_ts=now,
            )
            self.assertNotIn("sk-1234567890abcdefghijklmnop", bad_msg)  # secret-scan: allow
            d_sec = triggers.evaluate_standing_policy(
                loaded,
                skill="office.pdf_read",
                tier="readonly",
                target_path=allowed_dir / ".env.sk-1234567890abcdefghijklmnop",  # secret-scan: allow
                now_ts=now,
            )
            self.assertFalse(d_sec["allowed"])
            self.assertNotIn("sk-1234567890abcdefghijklmnop", d_sec["reason"])  # secret-scan: allow

            # Rate limit exceeded.
            d_rl = triggers.evaluate_standing_policy(
                loaded,
                skill="office.pdf_read",
                tier="readonly",
                target_path=allowed_dir / "report.pdf",
                now_ts=now,
                recent_timestamps={"read_docs": [now - 10, now - 20]},
            )
            self.assertFalse(d_rl["allowed"])
            self.assertIn("rate limit", d_rl["reason"].lower())

            # Tier spoof defense: caller claims email.send is readonly -> still refused!
            d_spoof = triggers.evaluate_standing_policy(
                loaded,
                skill="email.send",
                tier="readonly",
                target_path=allowed_dir / "msg.txt",
                now_ts=now,
            )
            self.assertFalse(d_spoof["allowed"])
            self.assertTrue(d_spoof["require_approval"])

    def test_file_trigger_filters_protected_secret_temp_and_debounces(self) -> None:
        now = 1_700_000_000.0
        inbox = Path("D:/watch_inbox")
        pol = {
            "enabled": True,
            "rules": [
                {
                    "id": "watch_pdfs",
                    "enabled": True,
                    "scope": {"skills": ["office.pdf_read"], "folders": [str(inbox)]},
                    "max_tier": "readonly",
                    "rate_limit_per_hour": 5,
                }
            ],
        }
        launched: list[dict] = []
        rules = [
            {
                "id": "pdf_in",
                "patterns": ["*.pdf"],
                "skill": "office.pdf_read",
                "tier": "readonly",
                "goal_template": "Summarize {name}",
            },
            {
                "id": "email_high",
                "patterns": ["*.txt"],
                "skill": "email.send",
                "tier": "external_comms",
                "goal_template": "Email {name}",
            },
        ]
        with mock.patch("local_agent.triggers.probe_watchdog", return_value=False):
            watcher = triggers.FileTriggerWatcher(
                inbox,
                rules,
                policy=pol,
                debounce_s=0.5,
                on_mission=launched.append,
            )
            self.assertEqual(watcher.backend, "polling")

        # Real protected/secret/temp paths skipped without mocking away is_protected_path.
        self.assertEqual(watcher.handle_event("created", inbox / "dl.crdownload", now_ts=now)["reason"], "temp_extension")
        self.assertEqual(watcher.handle_event("created", inbox / "partial.part", now_ts=now)["reason"], "temp_extension")
        self.assertEqual(watcher.handle_event("created", inbox / "work.tmp", now_ts=now)["reason"], "temp_extension")
        self.assertEqual(watcher.handle_event("created", inbox / ".env", now_ts=now)["reason"], "secret_file")
        self.assertEqual(watcher.handle_event("created", inbox / "google_token.json", now_ts=now)["reason"], "secret_file")
        self.assertEqual(watcher.handle_event("created", Path("C:/Users/demo/.ssh/config"), now_ts=now)["reason"], "protected_path")

        with mock.patch("local_agent.triggers.is_protected_path", return_value=(False, "")), \
             mock.patch("local_agent.permission_policy.is_protected_path", return_value=(False, "")):
            # Debounce burst -> single queued item, flushed only once quiet >= 0.5s.
            self.assertEqual(watcher.handle_event("created", inbox / "bill.pdf", now_ts=now)["reason"], "queued")
            self.assertEqual(watcher.handle_event("modified", inbox / "bill.pdf", now_ts=now + 0.2)["reason"], "debounced")
            self.assertEqual(watcher.flush_pending(now_ts=now + 0.4), [])
            emitted = watcher.flush_pending(now_ts=now + 0.7)
            self.assertEqual(len(emitted), 1)
            self.assertTrue(emitted[0]["auto_approved"])
            self.assertEqual(emitted[0]["status"], "ready")
            self.assertEqual(len(launched), 1)

            # High-tier rule never executes on_mission.
            watcher.handle_event("created", inbox / "note.txt", now_ts=now + 1.0)
            hi = watcher.flush_pending(now_ts=now + 1.6)
            self.assertEqual(len(hi), 1)
            self.assertFalse(hi[0]["auto_approved"])
            self.assertTrue(hi[0]["require_approval"])
            self.assertEqual(hi[0]["status"], "awaiting_approval")
            self.assertEqual(len(launched), 1)

        # Honest 'unavailable' status when watchdog absent and polling fallback disabled.
        with mock.patch("local_agent.triggers.probe_watchdog", return_value=False):
            unavail = triggers.FileTriggerWatcher(inbox, rules, allow_polling_fallback=False)
            self.assertEqual(unavail.backend, "unavailable")
            self.assertFalse(unavail.start()["ok"])

    def test_scheduler_interval_and_cron_tick_persists_state(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            state_file = Path(td) / "trigger_state.json"
            launched: list[dict] = []
            now_dt = datetime(2026, 12, 20, 9, 30, 0)  # Sunday (cron dow=0)
            now_ts = now_dt.timestamp()
            pol = {
                "enabled": True,
                "rules": [
                    {
                        "id": "allow_status",
                        "enabled": True,
                        "scope": {"skills": ["desktop.system_status"]},
                        "max_tier": "readonly",
                        "rate_limit_per_hour": 10,
                    }
                ],
            }
            rules = [
                {"id": "hourly_check", "interval_s": 3600, "skill": "desktop.system_status", "tier": "readonly", "goal": "Check RAM"},
                {"id": "sunday_cron", "cron": "30 9 * * 0", "skill": "desktop.system_status", "tier": "readonly", "goal": "Sunday brief"},
                {"id": "blocked_send", "interval_s": 60, "skill": "email.send", "tier": "external_comms", "goal": "Auto email"},
            ]
            sched = triggers.TriggerScheduler(rules, mission_launcher=launched.append, policy=pol, state_path=state_file)
            first = sched.tick(now_ts=now_ts)
            self.assertEqual(len(first), 3)
            self.assertEqual(len(launched), 2)
            by_id = {p["rule_id"]: p for p in first}
            self.assertEqual(by_id["hourly_check"]["status"], "launched")
            self.assertEqual(by_id["sunday_cron"]["status"], "launched")
            self.assertEqual(by_id["blocked_send"]["status"], "awaiting_approval")

            # Same minute tick skips both interval and cron rules already executed.
            second = sched.tick(now_ts=now_ts + 15)
            self.assertEqual(second, [])

            # Reloaded scheduler reads persisted last_run/run_count.
            saved_state = json.loads(state_file.read_text(encoding="utf-8"))
            self.assertEqual(saved_state["rules"]["hourly_check"]["run_count"], 1)
            self.assertEqual(saved_state["rules"]["sunday_cron"]["run_count"], 1)
            sched2 = triggers.TriggerScheduler(rules, mission_launcher=launched.append, policy=pol, state_path=state_file)
            self.assertEqual(sched2.tick(now_ts=now_ts + 30), [])

            # Next hour triggers interval_s rule again (cron no longer matches 10:30).
            later = sched2.tick(now_ts=now_ts + 3600)
            later_ids = {p["rule_id"] for p in later}
            self.assertIn("hourly_check", later_ids)
            self.assertNotIn("sunday_cron", later_ids)
            self.assertEqual(sched2.state["hourly_check"]["run_count"], 2)

    def test_tray_autostart_command_does_not_mutate_os(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fake_lnk = Path(td) / "Aero Tray.lnk"
            cmd = triggers.build_tray_startup_command(repo_root=Path("D:/aero-public"), aero_home=Path(td))
            self.assertEqual(cmd["aero_command"], "aero tray")
            self.assertEqual(cmd["working_directory"], str(Path("D:/aero-public")))
            self.assertEqual(cmd["aero_home"], td)

            desc = triggers.describe_tray_autostart(repo_root=Path("D:/aero-public"), aero_home=Path(td), lnk_path=fake_lnk)
            self.assertFalse(desc["installed"])
            self.assertFalse(fake_lnk.exists())

            preview = triggers.install_tray_autostart(
                repo_root=Path("D:/aero-public"),
                aero_home=Path(td),
                lnk_path=fake_lnk,
            )
            self.assertTrue(preview["ok"])
            self.assertTrue(preview["dry_run"])
            self.assertFalse(preview["applied"])
            self.assertFalse(fake_lnk.exists())

    def test_build_trigger_skill_specs_register_and_run_readonly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pol_path = Path(td) / "standing_policy.json"
            st_path = Path(td) / "trigger_state.json"
            reg = SkillRegistry()
            for spec in triggers.build_trigger_skill_specs(policy_path=pol_path, state_path=st_path):
                reg.register(spec)

            for name in ("triggers.status", "triggers.policy_show"):
                sp = reg.get(name)
                self.assertIsNotNone(sp)
                self.assertEqual(sp.permission_tier, "readonly")
                self.assertTrue(sp.idempotent)

            st_res = reg.execute("triggers.status", {}, {})
            self.assertTrue(st_res["ok"])
            self.assertFalse(st_res["policy_enabled"])
            self.assertIn(st_res["backend"], {"watchdog", "polling"})

            pol_res = reg.execute("triggers.policy_show", {}, {})
            self.assertTrue(pol_res["ok"])
            self.assertFalse(pol_res["policy"]["enabled"])


if __name__ == "__main__":
    unittest.main()
