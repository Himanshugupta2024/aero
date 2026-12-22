"""Unit tests for local_agent.mission_dashboard (127.0.0.1 ephemeral port, temp SQLite DBs)."""

from __future__ import annotations

import http.client
import json
import re
import tempfile
import threading
import unittest
from pathlib import Path

from local_agent.capability_gaps import record_capability_gap
from local_agent.mission_dashboard import (
    create_missions_dashboard_server,
    render_missions_html,
)
from local_agent.task_state import TaskStateStore


class _FakeUndoManager:
    def __init__(self, items: list[dict] | None = None) -> None:
        self.items = items or [{"rp_id": "rp-001", "mission_id": "m-test", "label": "Pre-sort", "status": "ready"}]
        self.calls: list[dict] = []

    def list_restore_points(self, limit: int = 20) -> list[dict]:
        return list(self.items[:limit])

    def undo_restore_point(self, rp_id: str, *, allowed_roots, dry_run: bool = False) -> dict:
        self.calls.append({"rp_id": rp_id, "allowed_roots": [str(p) for p in allowed_roots], "dry_run": dry_run})
        if rp_id != "rp-001":
            return {"ok": False, "error": f"Restore point '{rp_id}' not found."}
        return {"ok": True, "rp_id": rp_id, "dry_run": dry_run, "restored": 2}


def _http_req(
    port: int,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    body: dict | str | None = None,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    hdrs = dict(headers or {})
    payload: bytes | None = None
    if body is not None:
        if isinstance(body, dict):
            payload = json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        else:
            payload = body.encode("utf-8")
    try:
        conn.request(method, path, body=payload, headers=hdrs)
        resp = conn.getresponse()
        raw = resp.read()
        resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_hdrs, raw
    finally:
        conn.close()


class TestMissionDashboard(unittest.TestCase):
    def _start_server(
        self,
        *,
        store: TaskStateStore,
        undo_manager=None,
        gap_store=None,
        allowed_roots=None,
    ):
        server, url, csrf = create_missions_dashboard_server(
            host="127.0.0.1",
            port=0,
            store=store,
            undo_manager=undo_manager,
            gap_store=gap_store,
            allowed_roots=allowed_roots,
        )
        port = int(server.server_address[1])
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return port, url, csrf

    def test_localhost_only_refuses_non_loopback_hosts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = TaskStateStore(path=Path(td) / "missions.sqlite")
            for bad_host in ("0.0.0.0", "192.168.1.5", "example.com", "::"):
                with self.subTest(host=bad_host):
                    with self.assertRaises(ValueError):
                        create_missions_dashboard_server(host=bad_host, port=0, store=store)

    def test_html_offline_zero_cdn_and_xss_safe(self) -> None:
        html = render_missions_html('tok"</script><script>alert(1)</script>')
        # Zero external CDN/script/link/src references.
        self.assertIsNone(re.search(r"https?://", html, re.I))
        self.assertNotIn("cdn.", html.lower())
        # Token must never be embedded in HTML at all (read strictly from URL ?t=).
        self.assertNotIn("tok", html)
        self.assertNotIn("</script><script>alert(1)", html)
        # Client sends X-Aero-Token and strips ?t= from the URL bar.
        self.assertIn("X-Aero-Token", html)
        self.assertIn("history.replaceState", html)
        # All dynamic DOM insertion uses textContent (no innerHTML sinks).
        self.assertNotIn("innerHTML", html)
        self.assertIn("textContent", html)

    def test_read_endpoints_secret_scrubbing_and_404(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            store = TaskStateStore(path=root / "missions.sqlite")
            gaps_db = root / "gaps.sqlite"
            fake_gem = "AIzaSyFAKEKEY1234567890ABCDEFGHIJ"
            fake_sk = "sk-FAKEOPENAI1234567890ABCDEFGH"
            xss_goal = f"<script>alert('xss')</script> test {fake_gem}"
            tid = store.create_mission(xss_goal, task_id="m-sec-1")
            store.transition(tid, "UNDERSTANDING")
            store.transition(tid, "PLANNING")
            store.save_steps(
                tid,
                [
                    {
                        "step_id": "s1",
                        "title": "Read inbox",
                        "skill": "gmail.list",
                        "permission_tier": "readonly",
                        "idempotency_key": "k-1",
                        "status": "waiting_approval",
                        "output": {"note": f"Bearer {fake_sk}"},
                    }
                ],
            )
            store.append_checkpoint(tid, "checkpoint-ok", "s1")
            record_capability_gap(gaps_db, "zip my photos folder", source="mission")

            undo = _FakeUndoManager()
            port, _url, csrf = self._start_server(
                store=store,
                undo_manager=undo,
                gap_store=gaps_db,
                allowed_roots=[root],
            )

            # Root HTML renders with strict CSP, no CDN URLs, and does NOT expose the token.
            code, hdrs, raw_html = _http_req(port, "GET", "/")
            self.assertEqual(code, 200)
            self.assertIn("default-src 'none'", hdrs.get("content-security-policy", ""))
            html_text = raw_html.decode("utf-8")
            self.assertIsNone(re.search(r"https?://", html_text, re.I))
            self.assertNotIn(csrf, html_text)
            self.assertIn(f"?t={csrf}", _url)

            # Unauthenticated GET /api/* fails closed with 403.
            for unauth_path in ("/api/missions", f"/api/missions/{tid}", "/api/undo", "/api/gaps"):
                code_u0, _h, _r = _http_req(port, "GET", unauth_path)
                self.assertEqual(code_u0, 403, unauth_path)
                code_ub, _h, _r = _http_req(port, "GET", unauth_path, headers={"X-Aero-Token": "wrong"})
                self.assertEqual(code_ub, 403, unauth_path)

            auth_hdr = {"X-Aero-Token": csrf}

            # /api/missions scrubs secrets and preserves XSS text safely as JSON data.
            code, _h, raw = _http_req(port, "GET", "/api/missions", headers=auth_hdr)
            self.assertEqual(code, 200)
            body_text = raw.decode("utf-8")
            self.assertNotIn(fake_gem, body_text)
            data = json.loads(body_text)
            self.assertEqual(data["count"], 1)
            self.assertEqual(len(data["missions"][0]["waiting_approvals"]), 1)

            # /api/missions/<task_id> returns step trace and scrubs Bearer token.
            code, _h, raw_d = _http_req(port, "GET", f"/api/missions/{tid}", headers=auth_hdr)
            self.assertEqual(code, 200)
            det_text = raw_d.decode("utf-8")
            self.assertNotIn(fake_sk, det_text)
            det = json.loads(det_text)
            self.assertEqual(det["steps"][0]["step_id"], "s1")
            self.assertEqual(det["checkpoints"][0]["note"], "checkpoint-ok")
            self.assertTrue(len(det["steps"][0]["param_digest"]) == 64)

            # Unknown mission -> 404.
            code, _h, _r = _http_req(port, "GET", "/api/missions/does-not-exist", headers=auth_hdr)
            self.assertEqual(code, 404)

            # /api/undo and /api/gaps return populated lists.
            code, _h, raw_u = _http_req(port, "GET", "/api/undo", headers=auth_hdr)
            self.assertEqual(code, 200)
            self.assertEqual(json.loads(raw_u)["count"], 1)

            code, _h, raw_g = _http_req(port, "GET", "/api/gaps", headers=auth_hdr)
            self.assertEqual(code, 200)
            self.assertEqual(json.loads(raw_g)["gaps"][0]["missing_capability"], "files.zip")

            # Bad Host header blocked (DNS rebinding guard).
            code, _h, _r = _http_req(port, "GET", "/api/missions", headers={"Host": "evil.example", "X-Aero-Token": csrf})
            self.assertEqual(code, 403)

    def test_optional_stores_return_empty_lists_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = TaskStateStore(path=Path(td) / "missions.sqlite")
            port, _url, csrf = self._start_server(store=store)
            auth_hdr = {"X-Aero-Token": csrf}
            code_u, _h, raw_u = _http_req(port, "GET", "/api/undo", headers=auth_hdr)
            self.assertEqual(code_u, 200)
            self.assertEqual(json.loads(raw_u)["restore_points"], [])
            code_g, _h, raw_g = _http_req(port, "GET", "/api/gaps", headers=auth_hdr)
            self.assertEqual(code_g, 200)
            self.assertEqual(json.loads(raw_g)["gaps"], [])

    def test_approve_deny_csrf_origin_and_content_type_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            store = TaskStateStore(path=root / "missions.sqlite")
            tid = store.create_mission("Send summary", task_id="m-app-1")
            store.save_steps(
                tid,
                [
                    {
                        "step_id": "s1",
                        "title": "Confirm send",
                        "skill": "gmail.send_draft",
                        "permission_tier": "external_comms",
                        "idempotency_key": "k-app-1",
                        "status": "waiting_approval",
                    }
                ],
            )
            port, _url, csrf = self._start_server(store=store)
            good_origin = f"http://127.0.0.1:{port}"

            # Missing X-Aero-Token on POST -> 403 even with valid Origin + CSRF.
            code, _h, _r = _http_req(
                port,
                "POST",
                f"/api/missions/{tid}/approve",
                headers={"Origin": good_origin, "X-Aero-CSRF": csrf},
                body={"step_id": "s1", "decision": "approved"},
            )
            self.assertEqual(code, 403)

            # Missing CSRF -> 403.
            code, _h, _r = _http_req(
                port,
                "POST",
                f"/api/missions/{tid}/approve",
                headers={"Origin": good_origin, "X-Aero-Token": csrf},
                body={"step_id": "s1", "decision": "approved"},
            )
            self.assertEqual(code, 403)

            # Bad CSRF -> 403.
            code, _h, _r = _http_req(
                port,
                "POST",
                f"/api/missions/{tid}/approve",
                headers={"Origin": good_origin, "X-Aero-Token": csrf, "X-Aero-CSRF": "wrong"},
                body={"step_id": "s1", "decision": "approved"},
            )
            self.assertEqual(code, 403)

            # Cross-origin Origin -> 403.
            code, _h, _r = _http_req(
                port,
                "POST",
                f"/api/missions/{tid}/approve",
                headers={"Origin": "http://evil.example", "X-Aero-Token": csrf, "X-Aero-CSRF": csrf},
                body={"step_id": "s1", "decision": "approved"},
            )
            self.assertEqual(code, 403)

            # Missing Origin & Referer -> 403.
            code, _h, _r = _http_req(
                port,
                "POST",
                f"/api/missions/{tid}/approve",
                headers={"X-Aero-Token": csrf, "X-Aero-CSRF": csrf},
                body={"step_id": "s1", "decision": "approved"},
            )
            self.assertEqual(code, 403)

            # Wrong Content-Type -> 415.
            code, _h, _r = _http_req(
                port,
                "POST",
                f"/api/missions/{tid}/approve",
                headers={"Origin": good_origin, "X-Aero-Token": csrf, "X-Aero-CSRF": csrf, "Content-Type": "text/plain"},
                body='{"step_id":"s1","decision":"approved"}',
            )
            self.assertEqual(code, 415)

            # Oversized body -> 413.
            big_payload = json.dumps({"step_id": "s1", "decision": "approved", "pad": "x" * 20_000})
            code, _h, _r = _http_req(
                port,
                "POST",
                f"/api/missions/{tid}/approve",
                headers={"Origin": good_origin, "X-Aero-Token": csrf, "X-Aero-CSRF": csrf, "Content-Type": "application/json"},
                body=big_payload,
            )
            self.assertEqual(code, 413)

            # No approvals should have been recorded during rejected requests.
            self.assertEqual(store.load_mission(tid)["approvals"], [])

            # Valid Token + CSRF + Origin records approve & deny cleanly.
            for dec in ("approved", "denied"):
                code, _h, raw = _http_req(
                    port,
                    "POST",
                    f"/api/missions/{tid}/approve",
                    headers={"Origin": good_origin, "X-Aero-Token": csrf, "X-Aero-CSRF": csrf},
                    body={"step_id": "s1", "decision": dec},
                )
                self.assertEqual(code, 200)
                self.assertEqual(json.loads(raw)["decision"], dec)
            approvals = store.load_mission(tid)["approvals"]
            self.assertEqual([a["decision"] for a in approvals], ["approved", "denied"])

            # Unknown mission -> 404; unknown step -> 404.
            code_m, _h, _r = _http_req(
                port,
                "POST",
                "/api/missions/missing/approve",
                headers={"Origin": good_origin, "X-Aero-Token": csrf, "X-Aero-CSRF": csrf},
                body={"step_id": "s1", "decision": "approved"},
            )
            self.assertEqual(code_m, 404)
            code_s, _h, _r = _http_req(
                port,
                "POST",
                f"/api/missions/{tid}/approve",
                headers={"Origin": good_origin, "X-Aero-Token": csrf, "X-Aero-CSRF": csrf},
                body={"step_id": "s99", "decision": "approved"},
            )
            self.assertEqual(code_s, 404)

    def test_undo_endpoint_delegates_and_rejects_empty_allowed_roots(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            store = TaskStateStore(path=root / "missions.sqlite")
            undo_empty = _FakeUndoManager()
            port_e, _u, csrf_e = self._start_server(store=store, undo_manager=undo_empty, allowed_roots=[])
            code, _h, raw = _http_req(
                port_e,
                "POST",
                "/api/undo/rp-001",
                headers={"Origin": f"http://127.0.0.1:{port_e}", "X-Aero-Token": csrf_e, "X-Aero-CSRF": csrf_e},
                body={"dry_run": True},
            )
            self.assertEqual(code, 403)
            self.assertEqual(undo_empty.calls, [])

            undo_ok = _FakeUndoManager()
            port_ok, _u, csrf_ok = self._start_server(store=store, undo_manager=undo_ok, allowed_roots=[root])
            code, _h, raw = _http_req(
                port_ok,
                "POST",
                "/api/undo/rp-001",
                headers={"Origin": f"http://127.0.0.1:{port_ok}", "X-Aero-Token": csrf_ok, "X-Aero-CSRF": csrf_ok},
                body={"dry_run": False},
            )
            self.assertEqual(code, 200)
            self.assertTrue(json.loads(raw)["ok"])
            self.assertEqual(undo_ok.calls, [{"rp_id": "rp-001", "allowed_roots": [str(root)], "dry_run": False}])


if __name__ == "__main__":
    unittest.main()
