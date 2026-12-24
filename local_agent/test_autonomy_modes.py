"""Comprehensive 17-case regression suite for Aero 3.0 Safety Modes & Autonomy Control System."""

from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from aero_core.safety.killswitch import KillSwitch

from local_agent import autonomy_modes, cli, dashboard, desktop_action, policy_engine, tray
from local_agent.memory import MemoryStore
from local_agent.mission_engine import MissionEngine
from local_agent.router import IntentRouter
from local_agent.skill_registry import SkillSpec, build_default_registry
from local_agent.task_state import TaskStateStore


class TestSafetyModesAndAutonomy(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.cfg_path = self.root / "autonomy_mode.json"
        self.mgr = autonomy_modes.AutonomyModeManager(config_path=self.cfg_path)
        self.store = TaskStateStore(self.root / "missions.sqlite")
        self.mem = MemoryStore(path=self.root / "mem.sqlite")
        self.reg = build_default_registry()
        self.calls: list[str] = []
        self.reg.register(
            SkillSpec(
                name="test.read_a",
                group="desktop",
                description="safe read A",
                input_schema={},
                output_schema={},
                permission_tier="readonly",
                requires_online=False,
                resource_class="light",
                idempotent=True,
                timeout_s=10.0,
                verifier="result_ok",
                handler=lambda p, c: (self.calls.append("read_a"), {"ok": True, "val": "a", "evidence": {"val": "a"}})[1],
            )
        )
        self.reg.register(
            SkillSpec(
                name="test.read_b",
                group="desktop",
                description="safe read B",
                input_schema={},
                output_schema={},
                permission_tier="readonly",
                requires_online=False,
                resource_class="light",
                idempotent=True,
                timeout_s=10.0,
                verifier="result_ok",
                handler=lambda p, c: (self.calls.append("read_b"), {"ok": True, "val": "b", "evidence": {"val": "b"}})[1],
            )
        )
        self.reg.register(
            SkillSpec(
                name="test.low_ui",
                group="desktop",
                description="reversible local click",
                input_schema={},
                output_schema={},
                permission_tier="reversible_local",
                requires_online=False,
                resource_class="light",
                idempotent=True,
                timeout_s=10.0,
                verifier="result_ok",
                handler=lambda p, c: (self.calls.append("low_ui"), {"ok": True, "evidence": {"clicked": True}})[1],
            )
        )
        self.engine = MissionEngine(store=self.store, registry=self.reg, memory=self.mem)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    # 1. Safe mode blocks unapproved mutations.
    def test_01_safe_mode_blocks_unapproved_mutations(self) -> None:
        dec = autonomy_modes.evaluate_mode_policy(
            mode="safe", action_or_skill="test.low_ui", permission_tier="reversible_local"
        )
        self.assertTrue(dec.requires_approval)
        self.assertFalse(dec.allowed)
        ro = autonomy_modes.evaluate_mode_policy(
            mode="safe", action_or_skill="test.read_a", permission_tier="readonly"
        )
        self.assertTrue(ro.allowed)
        m = self.engine.create_and_plan("low ui", explicit_steps=[{"step_id": "s1", "skill": "test.low_ui", "params": {}}])
        res = self.engine.run_mission(m["task_id"], autonomy_mode="safe")
        self.assertEqual(res["status"], "WAITING_APPROVAL")
        self.assertEqual(self.calls, [])

    # 2. Review mode pauses at checkpoints.
    def test_02_review_mode_pauses_at_checkpoints(self) -> None:
        dec = autonomy_modes.evaluate_mode_policy(
            mode="review", action_or_skill="files.edit", permission_tier="reversible_local"
        )
        self.assertTrue(dec.requires_approval)
        self.assertEqual(dec.risk_class, autonomy_modes.ActionRiskClass.MEDIUM_RISK)
        dec_low = autonomy_modes.evaluate_mode_policy(
            mode="review", action_or_skill="click", permission_tier="reversible_local", extra_confirm_prompts=True
        )
        self.assertTrue(dec_low.requires_approval)
        self.assertTrue(dec_low.group_checkpoint)

    # 3. Auto executes safe reversible actions.
    def test_03_auto_executes_safe_reversible_actions(self) -> None:
        m = self.engine.create_and_plan(
            "auto low",
            explicit_steps=[{"step_id": "s1", "skill": "test.low_ui", "params": {}}],
        )
        res = self.engine.run_mission(m["task_id"], autonomy_mode="auto")
        self.assertEqual(res["status"], "COMPLETED")
        self.assertEqual(self.calls, ["low_ui"])

    # 4. Turbo batches independent safe actions.
    def test_04_turbo_batches_independent_safe_actions(self) -> None:
        m = self.engine.create_and_plan(
            "turbo reads",
            explicit_steps=[
                {"step_id": "a", "skill": "test.read_a", "params": {}},
                {"step_id": "b", "skill": "test.read_b", "params": {}},
            ],
        )
        with mock.patch("local_agent.resources.assess_resource_pressure", return_value={"level": "normal", "reasons": []}):
            res = self.engine.run_mission(m["task_id"], autonomy_mode="turbo")
        self.assertEqual(res["status"], "COMPLETED")
        self.assertEqual(set(self.calls), {"read_a", "read_b"})

    # 5. Turbo cannot bypass critical approvals.
    def test_05_turbo_cannot_bypass_critical_approvals(self) -> None:
        for sk in ("email.send", "jobs.submit", "social.publish", "files.delete"):
            with self.subTest(skill=sk):
                dec = autonomy_modes.evaluate_mode_policy(
                    mode="turbo", action_or_skill=sk, extra_confirm_prompts=False, approved=False
                )
                self.assertFalse(dec.allowed)
                self.assertTrue(dec.requires_approval)
        m = self.engine.create_and_plan(
            "send mail",
            explicit_steps=[{"step_id": "em1", "skill": "email.send", "params": {"to": "x@example.com"}}],
        )
        res = self.engine.run_mission(m["task_id"], autonomy_mode="turbo")
        self.assertEqual(res["status"], "WAITING_APPROVAL")

    # 6. Safety controls remain enforced in every mode.
    def test_06_safety_controls_enforced_in_every_mode(self) -> None:
        res_g = self.mgr.set_extra_confirm_prompts(False, actor="test")
        self.assertTrue(res_g["ok"])
        self.assertTrue(res_g["mandatory_invariants_enforced"])
        sn = self.mgr.snapshot()
        self.assertTrue(sn["guardrails_locked"])
        self.assertGreaterEqual(len(sn["mandatory_invariants"]), 10)
        pe = policy_engine.CentralPolicyEngine(killswitch=KillSwitch())
        for mode in autonomy_modes.VALID_AUTONOMY_MODES:
            act = desktop_action.DesktopAction(
                action_id=f"a_{mode}",
                session_id="s1",
                origin="voice",
                verb="click",
                params={"path": str(Path.home() / ".ssh" / "id_rsa")},
                risk_level=desktop_action.RiskLevel.REVERSIBLE_LOCAL,
            )
            pd = pe.evaluate(act, autonomy_mode=mode, extra_confirm_prompts=False)
            self.assertFalse(pd.allowed, mode)
            self.assertEqual(pd.status, "blocked_policy", mode)

    # 7. Mode switching during active missions.
    def test_07_mode_switching_during_active_missions(self) -> None:
        self.mgr.set_mode("auto", scope="session", confirm_relaxed=True)
        m = self.engine.create_and_plan(
            "switch mid",
            explicit_steps=[
                {"step_id": "r1", "skill": "test.read_a", "params": {}},
                {"step_id": "u1", "skill": "test.low_ui", "params": {}, "depends_on": ["r1"]},
            ],
        )
        # Switch to safe before execution -> read completes, mutation pauses; switching back to auto must NOT auto-approve paused step!
        self.mgr.set_mode("safe", scope="session", confirm_relaxed=True)
        res1 = self.engine.run_mission(m["task_id"], mode_manager=self.mgr)
        self.assertEqual(res1["status"], "WAITING_APPROVAL")
        self.assertEqual(self.calls, ["read_a"])
        self.mgr.set_mode("auto", scope="session", confirm_relaxed=True)
        res2 = self.engine.run_mission(m["task_id"], mode_manager=self.mgr)
        self.assertEqual(res2["status"], "WAITING_APPROVAL")
        self.assertEqual(self.calls, ["read_a"])

    # 8. Mode persistence and restart recovery.
    def test_08_mode_persistence_and_restart_recovery(self) -> None:
        self.assertEqual(self.mgr.effective_mode, "review")
        self.mgr.set_mode("safe", scope="default", confirm_relaxed=True)
        self.mgr.set_mode("turbo", scope="session", confirm_relaxed=True)
        self.mgr.set_mode("auto", scope="task", confirm_relaxed=True)
        self.assertEqual(self.mgr.effective_mode, "auto")
        self.mgr.clear_task_mode()
        self.assertEqual(self.mgr.effective_mode, "turbo")
        # Fresh manager simulating app restart restores default ('safe'), NOT transient session/task ('turbo').
        restarted = autonomy_modes.AutonomyModeManager(config_path=self.cfg_path)
        self.assertEqual(restarted.effective_mode, "safe")

    # 9. Expired approval token rejected.
    def test_09_expired_approval_token(self) -> None:
        pe = policy_engine.CentralPolicyEngine(killswitch=KillSwitch(), default_ttl_s=15.0)
        act = desktop_action.DesktopAction(
            action_id="exp1",
            session_id="s1",
            origin="cli",
            verb="click",
            risk_level=desktop_action.RiskLevel.EXTERNAL_COMMS,
        )
        req = pe.request_approval(act, reason="send")
        ok_t, raw_tok, _ = pe.mint_approval_token(req.request_id, local_actor="local_cli")
        self.assertTrue(ok_t)
        pe._requests[req.request_id].expires_ts = time.time() - 5.0
        signed = desktop_action.DesktopAction(
            action_id="exp1",
            session_id="s1",
            origin="cli",
            verb="click",
            risk_level=desktop_action.RiskLevel.EXTERNAL_COMMS,
            approval_token=raw_tok,
        )
        dec = pe.evaluate(signed, consume_approval=True)
        self.assertFalse(dec.allowed)
        self.assertIn("expired", dec.reason.lower())

    # 10. Modified approval parameters rejected.
    def test_10_modified_approval_parameters(self) -> None:
        pe = policy_engine.CentralPolicyEngine(killswitch=KillSwitch())
        act_orig = desktop_action.DesktopAction(
            action_id="mod1",
            session_id="s1",
            origin="cli",
            verb="type",
            params={"text": "hello"},
            risk_level=desktop_action.RiskLevel.EXTERNAL_COMMS,
        )
        req = pe.request_approval(act_orig, reason="msg")
        ok_t, raw_tok, _ = pe.mint_approval_token(req.request_id, local_actor="local_dashboard")
        self.assertTrue(ok_t)
        act_tampered = desktop_action.DesktopAction(
            action_id="mod1",
            session_id="s1",
            origin="cli",
            verb="type",
            params={"text": "evil payload"},
            risk_level=desktop_action.RiskLevel.EXTERNAL_COMMS,
            approval_token=raw_tok,
        )
        dec = pe.evaluate(act_tampered, consume_approval=True)
        self.assertFalse(dec.allowed)
        self.assertIn("mismatch", dec.reason.lower())

    # 11. MCP external self-approval attempt blocked.
    def test_11_mcp_external_self_approval_blocked(self) -> None:
        pe = policy_engine.CentralPolicyEngine(killswitch=KillSwitch())
        act = desktop_action.DesktopAction(
            action_id="mcp1",
            session_id="s1",
            origin="mcp_external",
            verb="click",
            risk_level=desktop_action.RiskLevel.EXTERNAL_COMMS,
        )
        req = pe.request_approval(act, reason="external attempt")
        ok_t, raw_tok, why = pe.mint_approval_token(req.request_id, local_actor="mcp_external")
        self.assertFalse(ok_t)
        self.assertEqual(raw_tok, "")
        self.assertIn("local human", why.lower())

    # 12. KillSwitch in Turbo mode halts mutating actions.
    def test_12_killswitch_in_turbo_mode(self) -> None:
        ks = KillSwitch()
        ks.trigger("Esc x2")
        dec = autonomy_modes.evaluate_mode_policy(
            mode="turbo", action_or_skill="test.low_ui", permission_tier="reversible_local", killswitch_stopped=True
        )
        self.assertTrue(dec.blocked)
        self.assertFalse(dec.allowed)
        m = self.engine.create_and_plan("ks turbo", explicit_steps=[{"step_id": "u", "skill": "test.low_ui", "params": {}}])
        res = self.engine.run_mission(m["task_id"], autonomy_mode="turbo", killswitch=ks)
        self.assertEqual(res["status"], "CANCELLED")
        self.assertEqual(self.calls, [])

    # 13. Resource-constrained Turbo fallback reduces concurrency.
    def test_13_resource_constrained_turbo_fallback(self) -> None:
        norm = autonomy_modes.compute_turbo_concurrency({"level": "normal"})
        cons = autonomy_modes.compute_turbo_concurrency({"level": "constrained", "reasons": ["ram_high"]})
        crit = autonomy_modes.compute_turbo_concurrency({"level": "critical", "reasons": ["commit_low"]})
        self.assertEqual(norm["max_readonly_workers"], 3)
        self.assertTrue(norm["batch_enabled"])
        self.assertEqual(cons["max_readonly_workers"], 1)
        self.assertFalse(cons["batch_enabled"])
        self.assertTrue(crit["pause_heavy"])

    # 14. Voice mode switching & relaxation confirmation flag.
    def test_14_voice_mode_switching(self) -> None:
        r = IntentRouter(memory=self.mem)
        for utt, exp_tgt, exp_conf in (
            ("Aero safe mode on.", "mode_safe", False),
            ("Aero request review mode.", "mode_review", False),
            ("Aero auto mode.", "mode_auto", True),
            ("Aero turbo mode.", "mode_turbo", True),
            ("Aero stop automation.", "stop_automation", False),
        ):
            with self.subTest(utt=utt):
                its = r.route(utt)
                self.assertEqual(len(its), 1)
                self.assertEqual(its[0].kind, "control")
                self.assertEqual(its[0].target, exp_tgt)
                self.assertEqual(its[0].confirm, exp_conf)

    # 15. Dashboard, Tray, and CLI state consistency + approval edit/batch-safe routes.
    def test_15_dashboard_and_cli_state_consistency(self) -> None:
        autonomy_modes.reset_default_mode_manager()
        orig_mgr = autonomy_modes.get_mode_manager(self.cfg_path)
        with (
            mock.patch.object(autonomy_modes, "_DEFAULT_MANAGER", orig_mgr),
            mock.patch.object(cli, "main", wraps=cli.main),
        ):
            rc = cli.main(["mode", "safe", "--json"])
            self.assertEqual(rc, 0)
            self.assertEqual(orig_mgr.effective_mode, "safe")

            # Relaxing without --yes fails closed in non-TTY.
            with mock.patch("sys.stdin.isatty", return_value=False):
                rc_rel = cli.main(["mode", "turbo", "--json"])
                self.assertEqual(rc_rel, 2)
                self.assertEqual(orig_mgr.effective_mode, "safe")

            menu_items = tray.build_menu_items({"standby_running": False, "pending_approvals": 0, "active_timers": 0, "playbooks": []})
            self.assertTrue(any("Mode: Safe" in it["label"] and "●" in it["label"] for it in menu_items))

            # Queue one safe & one critical approval in MemoryStore.
            _, id_safe = self.mem.queue_approval("voice", json.dumps({"kind": "click", "target": "ok_btn"}), "Click OK", app_context="Notepad")
            _, id_crit = self.mem.queue_approval("voice", json.dumps({"kind": "send_message", "target": "rahul", "args": {"text": "hi"}}), "Send WA", app_context="WhatsApp")

            srv, url, tok = dashboard.create_dashboard_server(port=0, memory=self.mem)
            base = url.split("/?")[0]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                # Relaxation via dashboard requires confirm_relaxed.
                req_no_c = urllib.request.Request(
                    f"{base}/api/autonomy/mode",
                    method="POST",
                    data=json.dumps({"mode": "turbo", "scope": "session", "confirm_relaxed": False}).encode("utf-8"),
                    headers={"X-Aero-Token": tok, "Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req_no_c, timeout=5) as resp:
                    d_nc = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(d_nc["needs_confirmation"])
                self.assertEqual(orig_mgr.effective_mode, "safe")

                # Approve selected safe rejects critical!
                req_bs = urllib.request.Request(
                    f"{base}/api/approvals/approve-safe",
                    method="POST",
                    data=json.dumps({"ids": [id_safe, id_crit]}).encode("utf-8"),
                    headers={"X-Aero-Token": tok, "Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req_bs, timeout=5) as resp:
                    d_bs = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(d_bs["approved"], [id_safe])
                self.assertEqual(len(d_bs["rejected"]), 1)

                # Tampered hash on critical approval rejected (409).
                req_tamper = urllib.request.Request(
                    f"{base}/api/approvals/{id_crit}/approve",
                    method="POST",
                    data=json.dumps({"expected_sha256": "0" * 64}).encode("utf-8"),
                    headers={"X-Aero-Token": tok, "Content-Type": "application/json"},
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx_409:
                    urllib.request.urlopen(req_tamper, timeout=5)
                self.assertEqual(ctx_409.exception.code, 409)
                ctx_409.exception.close()
            finally:
                srv.shutdown()
                srv.server_close()
                autonomy_modes.reset_default_mode_manager()

    # 16. Unknown action fails closed.
    def test_16_unknown_action_fails_closed(self) -> None:
        dec = autonomy_modes.evaluate_mode_policy(
            mode="turbo", action_or_skill="mystery.unclassified_op", known=False
        )
        self.assertTrue(dec.blocked)
        self.assertFalse(dec.allowed)
        self.assertEqual(dec.risk_class, autonomy_modes.ActionRiskClass.CRITICAL)
        dec2 = autonomy_modes.evaluate_mode_policy(mode="turbo", action_or_skill="totally_unknown_verb_xyz")
        self.assertFalse(dec2.allowed)
        self.assertEqual(dec2.risk_class, autonomy_modes.ActionRiskClass.CRITICAL)

    # 17. No unauthorized email or job submission in any mode.
    def test_17_no_unauthorized_email_or_job_submission(self) -> None:
        for mode in autonomy_modes.VALID_AUTONOMY_MODES:
            for sk in ("email.send", "gmail.send_draft", "jobs.submit", "jobs.apply_submit"):
                with self.subTest(mode=mode, skill=sk):
                    dec = autonomy_modes.evaluate_mode_policy(mode=mode, action_or_skill=sk, approved=False)
                    self.assertFalse(dec.allowed)
                    self.assertTrue(dec.requires_approval)
                    self.assertTrue(dec.data_leaves_machine)


if __name__ == "__main__":
    unittest.main()
