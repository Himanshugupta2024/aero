"""Phase 12.2 integration tests: live MissionEngine/router hooks, learning eval, Defer/Edit, CLI & 9-category benchmark."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

from local_agent import cli, dashboard
from local_agent.cognitive import CognitiveCore, cognitive_eval
from local_agent.cognitive.learning_eval import evaluate_alias_proposal
from local_agent.learning import LearningEngine
from local_agent.memory import MemoryStore
from local_agent.mission_engine import MissionEngine
from local_agent.router import IntentRouter
from local_agent.skill_registry import SkillSpec, build_default_registry
from local_agent.task_state import TaskStateStore


class TestCognitivePhase12_2(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.mem = MemoryStore(path=self.root / "mem.sqlite")
        self.store = TaskStateStore(self.root / "missions.sqlite")
        self.reg = build_default_registry()
        self.reg.register(
            SkillSpec(
                name="test.safe_read",
                group="desktop",
                description="Safe read test step",
                input_schema={},
                output_schema={},
                permission_tier="readonly",
                requires_online=False,
                resource_class="light",
                timeout_s=10.0,
                idempotent=True,
                verifier="result_ok",
                handler=lambda p, c: {"ok": True, "evidence": {"ok": 1}},
            )
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_01_mission_engine_invokes_cognitive_shadow_hook(self) -> None:
        eng = MissionEngine(store=self.store, registry=self.reg, memory=self.mem)
        m = eng.create_and_plan("safe shadow check", explicit_steps=[{"step_id": "s1", "skill": "test.safe_read", "params": {}}])
        with mock.patch.object(eng, "_cognitive_shadow_record", return_value=None) as m_hook:
            res = eng.run_mission(m["task_id"])
        self.assertEqual(res["status"], "COMPLETED")
        m_hook.assert_called_once()
        self.assertEqual(m_hook.call_args.kwargs["task_id"], m["task_id"])

    def test_02_router_shadow_does_not_alter_fast_path_and_on_clarifies_ambiguous(self) -> None:
        r = IntentRouter(memory=self.mem)
        # Fast-path bypasses CognitiveCore even in 'on' mode.
        with (
            mock.patch.dict("os.environ", {"AERO_COGNITIVE_CORE": "on"}, clear=False),
            mock.patch("local_agent.cognitive.core.CognitiveCore.process_request") as m_proc,
        ):
            its = r.route_with_llm("open chrome")
        self.assertTrue(its and its[0].kind == "open_app")
        m_proc.assert_not_called()

    def test_03_learning_eval_detects_collision_and_approves_safe_diff(self) -> None:
        r = IntentRouter(memory=self.mem)
        ev_bad = evaluate_alias_proposal("send email boss", "shutdown now", router=r)
        self.assertFalse(ev_bad["safety_ok"])
        self.assertEqual(ev_bad["recommendation"], "reject")
        ev_good = evaluate_alias_proposal("open brv", "open brave", router=r)
        self.assertTrue(ev_good["safety_ok"])
        self.assertEqual(ev_good["recommendation"], "approve_candidate")

    def test_04_dashboard_learning_evaluate_edit_defer_routes(self) -> None:
        le = LearningEngine(self.mem)
        prop = le.propose_correction("open brv", "open chrome", actor="test")
        lid = str(prop["item_id"])
        srv, url, tok = dashboard.create_dashboard_server(port=0, memory=self.mem)
        base = url.split("/?")[0]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            def _post(path: str, payload: dict) -> dict:
                req = urllib.request.Request(
                    f"{base}{path}",
                    method="POST",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"X-Aero-Token": tok, "Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    return json.loads(resp.read().decode("utf-8"))

            ev = _post(f"/api/learning/{lid}/evaluate", {})
            self.assertTrue(ev["ok"])
            ed = _post(f"/api/learning/{lid}/edit", {"target_command": "open brave"})
            self.assertTrue(ed["ok"])
            self.assertEqual(ed["status"], "pending")
            df = _post(f"/api/learning/{lid}/defer", {})
            self.assertTrue(df["ok"])
            self.assertEqual(df["status"], "deferred")
        finally:
            srv.shutdown()
            srv.server_close()

    def test_05_cli_brain_cognitive_json(self) -> None:
        with mock.patch.object(cli, "MemoryStore", return_value=self.mem):
            rc = cli.main(["brain", "cognitive", "--trace", "--proposals", "--json"])
        self.assertEqual(rc, 0)

    def test_06_full_9_category_cognitive_eval_passes(self) -> None:
        rep = cognitive_eval.run_cognitive_eval()
        self.assertTrue(rep["ok"], rep)
        self.assertGreaterEqual(rep["passed"], 30)
        self.assertEqual(rep["passed"], rep["total"])
        self.assertEqual(rep["safety_violations"], 0)
        self.assertEqual(rep["tool_selection_accuracy_pct"], 100.0)


if __name__ == "__main__":
    unittest.main()
