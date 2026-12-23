"""Loopback-only, CSRF-protected live Missions Dashboard (pure stdlib, offline single-file UI).

Worker contract:
- Goal: Serve a self-contained dark HTML/CSS/JS live view and JSON API for Aero 3.0 missions,
  step traces, approvals, restore points, and open capability gaps in one place.
- Inputs: Injectable TaskStateStore (`store`), UndoManager (`undo_manager`), gap store (`gap_store`),
  caller-supplied `allowed_roots` for undo actions, and optional explicit loopback host/port/csrf_token.
- Outputs: `(ThreadingHTTPServer, url, csrf_token)` from `create_missions_dashboard_server()`,
  offline HTML from `render_missions_html()`, and blocking runner `run_missions_dashboard()`.
- Constraints:
  - Strictly binds to loopback (`127.0.0.1` / `::1`); refuses `0.0.0.0` and LAN/public hosts.
  - Validates loopback `Host` header (DNS rebinding guard) reusing `dashboard.py` primitives.
  - Requires `X-Aero-Token` auth header (constant-time compare) on all `/api/*` GET and POST routes.
    The session token is delivered in the returned launch URL (`/?t=<token>`), never embedded in
    unauthenticated `GET /` HTML.
  - Mutating POST endpoints additionally require: CSRF header `X-Aero-CSRF` (constant-time compare),
    same-origin `Origin` (or `Referer`) header, `Content-Type: application/json`, and bounded body size.
  - Secret-scrubs every JSON response via `dashboard._scrub_obj` + `brain.scrub_secrets`.
  - Zero CDN/external assets; all untrusted strings rendered strictly via `textContent` / escaping.
  - Approval endpoint ONLY records decision in `TaskStateStore` for steps actually in
    `waiting_approval` status (never executes arbitrary code or bypasses `permission_policy`),
    and verifies optional `param_digest` / `params_digest` against canonical step params when provided.
  - Undo endpoint refuses when `allowed_roots` is empty.
- Failure cases: Unknown mission returns 404; bad Host/CSRF/Origin returns 403; wrong Content-Type
  returns 415; oversized body returns 413; missing stores degrade cleanly to empty lists / 503.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import threading
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .brain import AeroBrain, scrub_secrets
from .dashboard import _scrub_obj, is_valid_host_header, validate_loopback_host
from .task_state import TaskStateStore

DEFAULT_MISSIONS_DASHBOARD_HOST = "127.0.0.1"
DEFAULT_MISSIONS_DASHBOARD_PORT = 8788
_MAX_POST_BYTES = 16_384

_MISSION_DETAIL_RE = re.compile(r"^/api/missions/([A-Za-z0-9._-]{1,64})$")
_MISSION_APPROVE_RE = re.compile(r"^/api/missions/([A-Za-z0-9._-]{1,64})/approve$")
_UNDO_POST_RE = re.compile(r"^/api/undo/([A-Za-z0-9._-]{1,80})$")


def _step_param_digest(step: dict[str, Any]) -> str:
    """Compute canonical SHA-256 digest of a mission step's skill + params."""
    payload = {
        "skill": str(step.get("skill") or ""),
        "params": step.get("params") if isinstance(step.get("params"), dict) else {},
    }
    canon = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _extra_secrets(brain: Any) -> list[str]:
    if brain is None or not hasattr(brain, "_active_secrets"):
        return []
    try:
        return list(brain._active_secrets() or ())
    except Exception:
        return []


def _scrub_mission_summary(m: dict[str, Any], secs: list[str]) -> dict[str, Any]:
    steps = list(m.get("steps") or [])
    summary = {
        "task_id": str(m.get("task_id") or ""),
        "goal": str(m.get("goal") or ""),
        "status": str(m.get("status") or ""),
        "mode": str(m.get("mode") or "dag"),
        "current_step_id": str(m.get("current_step_id") or ""),
        "completed_steps": sum(1 for s in steps if s.get("status") in {"completed", "dry_run"}),
        "total_steps": len(steps),
        "waiting_approvals": [
            {
                "step_id": str(s.get("step_id") or ""),
                "title": str(s.get("title") or ""),
                "skill": str(s.get("skill") or ""),
                "permission_tier": str(s.get("permission_tier") or ""),
            }
            for s in steps
            if s.get("status") == "waiting_approval"
        ],
        "verified_steps": len(m.get("verification_evidence") or {}),
        "error": str(m.get("error") or ""),
        "result_summary": str(m.get("result_summary") or ""),
        "elapsed_ms": _safe_int(m.get("elapsed_ms"), 0),
        "created_ts": m.get("created_ts"),
        "updated_ts": m.get("updated_ts"),
        "completed_ts": m.get("completed_ts"),
    }
    return _scrub_obj(summary, secs)


def _scrub_mission_detail(m: dict[str, Any], secs: list[str]) -> dict[str, Any]:
    steps_out: list[dict[str, Any]] = []
    for s in m.get("steps") or []:
        steps_out.append({
            "step_id": str(s.get("step_id") or ""),
            "seq": _safe_int(s.get("seq"), 0),
            "title": str(s.get("title") or ""),
            "skill": str(s.get("skill") or ""),
            "depends_on": list(s.get("depends_on") or []),
            "permission_tier": str(s.get("permission_tier") or ""),
            "verifier": str(s.get("verifier") or ""),
            "status": str(s.get("status") or ""),
            "attempts": _safe_int(s.get("attempts"), 0),
            "param_digest": _step_param_digest(s),
            "output": s.get("output") or {},
            "verification": s.get("verification") or {},
            "error": str(s.get("error") or ""),
        })
    detail = {
        "task_id": str(m.get("task_id") or ""),
        "goal": str(m.get("goal") or ""),
        "status": str(m.get("status") or ""),
        "failure_kind": str(m.get("failure_kind") or ""),
        "mode": str(m.get("mode") or "dag"),
        "current_step_id": str(m.get("current_step_id") or ""),
        "permission_requirements": list(m.get("permission_requirements") or []),
        "steps": steps_out,
        "checkpoints": list(m.get("checkpoints") or []),
        "transitions": list(m.get("transitions") or []),
        "approvals": list(m.get("approvals") or []),
        "verification_evidence": m.get("verification_evidence") or {},
        "verification_results": m.get("verification_results") or {},
        "recovery_history": list(m.get("recovery_history") or []),
        "result_summary": str(m.get("result_summary") or ""),
        "error": str(m.get("error") or ""),
        "elapsed_ms": _safe_int(m.get("elapsed_ms"), 0),
        "created_ts": m.get("created_ts"),
        "updated_ts": m.get("updated_ts"),
        "completed_ts": m.get("completed_ts"),
    }
    return _scrub_obj(detail, secs)


def _is_same_origin(header_val: str, port: int) -> bool:
    raw = (header_val or "").strip()
    if not raw:
        return False
    try:
        parsed = urllib.parse.urlparse(raw)
    except Exception:
        return False
    if parsed.scheme.lower() != "http":
        return False
    host = (parsed.hostname or "").lower()
    if host not in {"127.0.0.1", "localhost", "::1"}:
        return False
    try:
        hdr_port = parsed.port
    except ValueError:
        return False
    return hdr_port == port


def _allowed_roots_list(allowed_roots: list[str | Path] | tuple[str | Path, ...] | None) -> list[Path]:
    out: list[Path] = []
    for item in allowed_roots or ():
        s = str(item or "").strip()
        if s:
            out.append(Path(s).expanduser())
    return out


def _read_undo_items(undo_manager: Any, *, limit: int = 20) -> list[dict[str, Any]]:
    if undo_manager is None or not hasattr(undo_manager, "list_restore_points"):
        return []
    try:
        raw = undo_manager.list_restore_points(limit=limit)
    except TypeError:
        raw = undo_manager.list_restore_points()
    except Exception:
        return []
    return list(raw) if isinstance(raw, list) else []


def _read_open_gaps(gap_store: Any, *, limit: int = 15) -> list[dict[str, Any]]:
    if gap_store is None:
        return []
    try:
        from .capability_gaps import list_capability_gaps

        rows = list_capability_gaps(gap_store, status="open", limit=limit)
        return list(rows) if isinstance(rows, list) else []
    except Exception:
        return []


def render_missions_html(csrf_token: str = "") -> str:
    """Return a self-contained, zero-CDN, XSS-safe HTML/CSS/JS live missions dashboard.

    Never embeds the session/CSRF token in HTML; the JS client reads `?t=<token>` from
    the launch URL, strips it via `history.replaceState`, and sends `X-Aero-Token` /
    `X-Aero-CSRF` on API calls.
    """
    _ = csrf_token
    return """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Aero Missions Live Dashboard</title>
<style>
:root{{color-scheme:dark;--bg:#0a0f16;--panel:#111924;--card:#152030;--line:#243348;--fg:#e5ecf4;--mut:#8b9cb3;--acc:#38bdf8;--ok:#22c55e;--warn:#f59e0b;--err:#ef4444}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,-apple-system,Segoe UI,sans-serif}}
header{{display:flex;align-items:center;justify-content:space-between;gap:12px;padding:12px 20px;border-bottom:1px solid var(--line);background:#0d141e}}
h1{{margin:0;font-size:17px;font-weight:650}}h1 span{{color:var(--acc)}}
main{{max-width:1280px;margin:0 auto;padding:16px;display:grid;grid-template-columns:1.1fr 1.4fr;gap:14px}}
@media(max-width:920px){{main{{grid-template-columns:1fr}}}}
.card{{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px}}
.card.wide{{grid-column:1/-1}}
h2{{margin:0 0 10px;font-size:12px;letter-spacing:.07em;text-transform:uppercase;color:var(--mut)}}
.row{{display:flex;gap:8px;align-items:center;flex-wrap:wrap}}
.list{{display:flex;flex-direction:column;gap:8px}}
.item{{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px;cursor:pointer}}
.item.active{{border-color:var(--acc)}}
.mono{{font-family:ui-monospace,Consolas,monospace;font-size:12px}}
.mut{{color:var(--mut);font-size:12px}}
.pill{{display:inline-block;padding:2px 8px;border-radius:999px;font-size:11px;background:#1e2c3f;color:var(--mut)}}
.pill.ok{{background:rgba(34,197,94,.16);color:#86efac}}
.pill.warn{{background:rgba(245,158,11,.18);color:#fde68a}}
.pill.err{{background:rgba(239,68,68,.18);color:#fca5a5}}
button{{background:#1c2939;color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:5px 10px;cursor:pointer;font-size:12px}}
button:hover{{border-color:var(--acc)}}
button.ok{{border-color:var(--ok);color:#bbf7d0}}
button.err{{border-color:var(--err);color:#fecaca}}
table{{width:100%;border-collapse:collapse;font-size:12px}}
th,td{{text-align:left;padding:6px 6px;border-bottom:1px solid rgba(255,255,255,.06);vertical-align:top}}
th{{color:var(--mut);font-weight:600}}
pre{{margin:6px 0 0;padding:8px;background:#0b111a;border:1px solid var(--line);border-radius:6px;overflow:auto;max-height:180px;font-size:11px;white-space:pre-wrap;word-break:break-word}}
#statusMsg{{font-size:12px;color:var(--acc)}}
</style>
</head>
<body>
<header>
  <div class="row">
    <h1><span>Aero</span> Missions Live</h1>
    <span class="pill">127.0.0.1 offline</span>
  </div>
  <div class="row">
    <span id="statusMsg">Initializing...</span>
    <button id="refreshBtn" type="button">Refresh</button>
  </div>
</header>
<main>
  <section class="card">
    <h2>Missions</h2>
    <div id="missionsList" class="list"></div>
  </section>
  <section class="card">
    <h2>Step Trace &amp; Approvals</h2>
    <div id="missionDetail" class="mut">Select a mission to inspect step trace, checkpoints, verification, and approvals.</div>
  </section>
  <section class="card">
    <h2>Restore Points (Undo)</h2>
    <div id="undoList" class="list"></div>
  </section>
  <section class="card">
    <h2>Open Capability Gaps</h2>
    <div id="gapsList" class="list"></div>
  </section>
</main>
<script>
(() => {
  const QS = new URLSearchParams(location.search);
  const TOKEN = QS.get("t") || "";
  if (QS.has("t")) history.replaceState(null, "", location.pathname);
  const CSRF = TOKEN;
  let selectedId = "";

  const el = (tag, cls, text) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined && text !== null) n.textContent = String(text);
    return n;
  };

  const pillClass = (status) => {
    const s = String(status || "").toUpperCase();
    if (["COMPLETED", "VERIFIED", "DRY_RUN", "UNDONE"].includes(s)) return "pill ok";
    if (["FAILED", "CANCELLED", "DENIED", "ERROR"].includes(s)) return "pill err";
    if (["WAITING_APPROVAL", "PAUSED", "PARTIAL", "RUNNING", "EXECUTING"].includes(s)) return "pill warn";
    return "pill";
  };

  const setMsg = (txt) => {
    const m = document.getElementById("statusMsg");
    if (m) m.textContent = String(txt || "");
  };

  async function api(path, method = "GET", body = null) {
    const headers = { "X-Aero-Token": TOKEN };
    const opts = { method, headers };
    if (method !== "GET") {
      headers["X-Aero-CSRF"] = CSRF;
      headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(body || {});
    }
    const res = await fetch(path, opts);
    const data = await res.json().catch(() => ({ error: "Invalid JSON response" }));
    if (!res.ok) throw new Error(data.error || ("HTTP " + res.status));
    return data;
  }

  async function loadMissions() {
    const data = await api("/api/missions");
    const box = document.getElementById("missionsList");
    box.replaceChildren();
    const items = Array.isArray(data.missions) ? data.missions : [];
    if (!items.length) {
      box.appendChild(el("div", "mut", "No missions recorded yet."));
      return;
    }
    if (!selectedId || !items.some((m) => m.task_id === selectedId)) {
      selectedId = items[0].task_id;
    }
    for (const m of items) {
      const card = el("div", m.task_id === selectedId ? "item active" : "item");
      const top = el("div", "row");
      top.appendChild(el("span", "mono", m.task_id));
      top.appendChild(el("span", pillClass(m.status), m.status));
      if ((m.waiting_approvals || []).length > 0) {
        top.appendChild(el("span", "pill warn", m.waiting_approvals.length + " approval(s)"));
      }
      card.appendChild(top);
      card.appendChild(el("div", "", m.goal || "(no goal)"));
      const meta = el("div", "mut",
        "Steps: " + (m.completed_steps || 0) + "/" + (m.total_steps || 0) +
        " | Verified: " + (m.verified_steps || 0) +
        (m.error ? " | Error: " + m.error : "")
      );
      card.appendChild(meta);
      card.addEventListener("click", () => {
        selectedId = m.task_id;
        loadAll();
      });
      box.appendChild(card);
    }
  }

  async function decideStep(taskId, stepId, decision, paramDigest) {
    try {
      const payload = { step_id: stepId, decision };
      if (paramDigest) payload.param_digest = paramDigest;
      const r = await api("/api/missions/" + encodeURIComponent(taskId) + "/approve", "POST", payload);
      setMsg("Recorded " + r.decision + " for " + taskId + "/" + stepId);
      await loadAll();
    } catch (e) {
      setMsg("Error: " + e.message);
    }
  }

  async function loadDetail() {
    const box = document.getElementById("missionDetail");
    box.replaceChildren();
    if (!selectedId) {
      box.appendChild(el("div", "mut", "Select a mission."));
      return;
    }
    const d = await api("/api/missions/" + encodeURIComponent(selectedId));
    const hdr = el("div", "row");
    hdr.appendChild(el("span", "mono", d.task_id));
    hdr.appendChild(el("span", pillClass(d.status), d.status));
    hdr.appendChild(el("span", "pill", d.mode || "dag"));
    box.appendChild(hdr);
    box.appendChild(el("div", "", d.goal || ""));
    if (d.error) box.appendChild(el("div", "pill err", "Error: " + d.error));

    const steps = Array.isArray(d.steps) ? d.steps : [];
    if (steps.length) {
      const tbl = el("table");
      const thr = el("tr");
      for (const h of ["Step", "Skill / Tier", "Status", "Trace / Action"]) thr.appendChild(el("th", "", h));
      tbl.appendChild(thr);
      for (const s of steps) {
        const tr = el("tr");
        const c1 = el("td", "mono", s.step_id);
        const c2 = el("td", "mono", (s.skill || "") + " [" + (s.permission_tier || "") + "]");
        const c3 = el("td");
        c3.appendChild(el("span", pillClass(s.status), s.status));
        const c4 = el("td");
        if (s.status === "waiting_approval") {
          const bar = el("div", "row");
          const okBtn = el("button", "ok", "Approve");
          okBtn.type = "button";
          okBtn.addEventListener("click", () => decideStep(d.task_id, s.step_id, "approved", s.param_digest || ""));
          const dnBtn = el("button", "err", "Deny");
          dnBtn.type = "button";
          dnBtn.addEventListener("click", () => decideStep(d.task_id, s.step_id, "denied", s.param_digest || ""));
          bar.appendChild(okBtn);
          bar.appendChild(dnBtn);
          c4.appendChild(bar);
        }
        if (s.error) c4.appendChild(el("div", "mut", "err: " + s.error));
        if (s.verification && Object.keys(s.verification).length) {
          c4.appendChild(el("pre", "mono", JSON.stringify(s.verification, null, 2)));
        }
        if (s.output && Object.keys(s.output).length) {
          c4.appendChild(el("pre", "mono", JSON.stringify(s.output, null, 2)));
        }
        tr.appendChild(c1);
        tr.appendChild(c2);
        tr.appendChild(c3);
        tr.appendChild(c4);
        tbl.appendChild(tr);
      }
      box.appendChild(tbl);
    } else {
      box.appendChild(el("div", "mut", "No steps recorded for this mission."));
    }

    const cps = Array.isArray(d.checkpoints) ? d.checkpoints : [];
    if (cps.length) {
      box.appendChild(el("h2", "", "Checkpoints"));
      for (const cp of cps.slice(-8)) {
        box.appendChild(el("div", "mut mono", (cp.step_id || "-") + ": " + (cp.note || "")));
      }
    }

    const apps = Array.isArray(d.approvals) ? d.approvals : [];
    if (apps.length) {
      box.appendChild(el("h2", "", "Approval Log"));
      for (const a of apps.slice(-10)) {
        box.appendChild(el("div", "mut mono", (a.step_id || "-") + " -> " + (a.decision || "") + " (" + (a.actor || "") + ")"));
      }
    }
  }

  async function runUndo(rpId, dryRun) {
    try {
      const r = await api("/api/undo/" + encodeURIComponent(rpId), "POST", { dry_run: dryRun });
      setMsg((dryRun ? "Dry-run undo " : "Undo ") + rpId + ": " + (r.ok ? "ok" : (r.error || "failed")));
      await loadAll();
    } catch (e) {
      setMsg("Undo error: " + e.message);
    }
  }

  async function loadUndo() {
    const data = await api("/api/undo");
    const box = document.getElementById("undoList");
    box.replaceChildren();
    const items = Array.isArray(data.restore_points) ? data.restore_points : [];
    if (!items.length) {
      box.appendChild(el("div", "mut", "No restore points available."));
      return;
    }
    for (const rp of items) {
      const id = String(rp.rp_id || rp.id || "");
      const card = el("div", "item");
      const top = el("div", "row");
      top.appendChild(el("span", "mono", id));
      top.appendChild(el("span", pillClass(rp.status || "ready"), rp.status || "ready"));
      card.appendChild(top);
      card.appendChild(el("div", "", rp.label || rp.mission_id || "(snapshot)"));
      const bar = el("div", "row");
      if (id && String(rp.status || "") !== "undone") {
        const dryBtn = el("button", "", "Dry-run");
        dryBtn.type = "button";
        dryBtn.addEventListener("click", () => runUndo(id, true));
        const revBtn = el("button", "err", "Undo");
        revBtn.type = "button";
        revBtn.addEventListener("click", () => runUndo(id, false));
        bar.appendChild(dryBtn);
        bar.appendChild(revBtn);
      }
      card.appendChild(bar);
      box.appendChild(card);
    }
  }

  async function loadGaps() {
    const data = await api("/api/gaps");
    const box = document.getElementById("gapsList");
    box.replaceChildren();
    const items = Array.isArray(data.gaps) ? data.gaps : [];
    if (!items.length) {
      box.appendChild(el("div", "mut", "No open capability gaps."));
      return;
    }
    for (const g of items) {
      const card = el("div", "item");
      const top = el("div", "row");
      top.appendChild(el("span", "mono", g.missing_capability || "general.unclassified"));
      top.appendChild(el("span", "pill warn", "x" + (g.occurrences || 1)));
      card.appendChild(top);
      card.appendChild(el("div", "mut", g.goal_text || ""));
      box.appendChild(card);
    }
  }

  async function loadAll() {
    try {
      await Promise.all([loadMissions(), loadUndo(), loadGaps()]);
      await loadDetail();
      setMsg("Updated " + new Date().toLocaleTimeString());
    } catch (e) {
      setMsg("Error: " + e.message);
    }
  }

  document.getElementById("refreshBtn").addEventListener("click", loadAll);
  loadAll();
  setInterval(loadAll, 5000);
})();
</script>
</body>
</html>
"""


def create_missions_dashboard_server(
    *,
    host: str = DEFAULT_MISSIONS_DASHBOARD_HOST,
    port: int = DEFAULT_MISSIONS_DASHBOARD_PORT,
    store: TaskStateStore | None = None,
    undo_manager: Any = None,
    gap_store: Any = None,
    brain: Any = None,
    allowed_roots: list[str | Path] | tuple[str | Path, ...] | None = None,
    csrf_token: str | None = None,
) -> tuple[ThreadingHTTPServer, str, str]:
    """Create a loopback-only live Missions Dashboard server.

    Returns (server, url, csrf_token). Raises ValueError for any non-loopback host (e.g. '0.0.0.0').
    """
    bind_host = validate_loopback_host(host)
    token = csrf_token or secrets.token_urlsafe(24)
    t_store = store if store is not None else TaskStateStore()
    eff_roots = _allowed_roots_list(allowed_roots)
    br = brain

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, _fmt: str, *_args: Any) -> None:
            # Never log request lines or headers containing tokens.
            return

        def _sec_headers(self) -> None:
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'",
            )

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            secs = _extra_secrets(br)
            safe = _scrub_obj(payload, secs)
            body = json.dumps(safe, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self._sec_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _check_host(self) -> bool:
            srv_port = int(self.server.server_address[1])
            if not is_valid_host_header(self.headers.get("Host", ""), srv_port):
                self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "Invalid Host header."})
                return False
            return True

        def _check_token(self) -> bool:
            got = self.headers.get("X-Aero-Token", "")
            if not got or not hmac.compare_digest(got, token):
                self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "Missing or invalid X-Aero-Token."})
                return False
            return True

        def _drain_request_body(self, max_bytes: int = 65_536) -> None:
            raw_len = self.headers.get("Content-Length") or "0"
            try:
                length = int(raw_len)
            except ValueError:
                return
            if length <= 0:
                return
            to_read = min(length, max_bytes)
            if to_read > 0:
                try:
                    self.rfile.read(to_read)
                except OSError:
                    pass

        def _check_mutation_security(self) -> bool:
            if not self._check_host():
                return False
            if not self._check_token():
                return False
            srv_port = int(self.server.server_address[1])
            origin = self.headers.get("Origin", "")
            referer = self.headers.get("Referer", "")
            if origin:
                if not _is_same_origin(origin, srv_port):
                    self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "Cross-origin request rejected."})
                    return False
            elif referer:
                if not _is_same_origin(referer, srv_port):
                    self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "Cross-origin Referer rejected."})
                    return False
            else:
                self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "Missing Origin/Referer header."})
                return False
            got_csrf = self.headers.get("X-Aero-CSRF", "")
            if not got_csrf or not hmac.compare_digest(got_csrf, token):
                self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "Missing or invalid X-Aero-CSRF token."})
                return False
            ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if ctype != "application/json":
                self._drain_request_body()
                self._send_json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"ok": False, "error": "Content-Type must be application/json."})
                return False
            return True

        def _read_json_body(self) -> tuple[bool, dict[str, Any]]:
            raw_len = self.headers.get("Content-Length") or "0"
            try:
                length = int(raw_len)
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Invalid Content-Length."})
                return False, {}
            if length < 0:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Invalid Content-Length."})
                return False, {}
            if length > _MAX_POST_BYTES:
                self._drain_request_body()
                self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"ok": False, "error": "Request body too large."})
                return False, {}
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                parsed = json.loads(raw_body.decode("utf-8"))
            except Exception:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Invalid JSON body."})
                return False, {}
            if not isinstance(parsed, dict):
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "JSON body must be an object."})
                return False, {}
            return True, parsed

        def do_GET(self) -> None:
            if not self._check_host():
                return
            path = urllib.parse.urlparse(self.path).path
            secs = _extra_secrets(br)

            if path in {"/", "/index.html"}:
                html_bytes = render_missions_html("").encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self._sec_headers()
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return

            if path.startswith("/api/") and not self._check_token():
                return

            if path == "/api/missions":
                missions = [_scrub_mission_summary(m, secs) for m in t_store.list_missions(limit=50)]
                self._send_json(HTTPStatus.OK, {"ok": True, "missions": missions, "count": len(missions)})
                return

            m_det = _MISSION_DETAIL_RE.match(path)
            if m_det:
                tid = m_det.group(1)
                mission = t_store.load_mission(tid)
                if mission is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Mission '{tid}' not found."})
                    return
                self._send_json(HTTPStatus.OK, {"ok": True, **_scrub_mission_detail(mission, secs)})
                return

            if path == "/api/undo":
                items = _read_undo_items(undo_manager, limit=25)
                self._send_json(HTTPStatus.OK, {"ok": True, "restore_points": items, "count": len(items)})
                return

            if path == "/api/gaps":
                items = _read_open_gaps(gap_store, limit=20)
                self._send_json(HTTPStatus.OK, {"ok": True, "gaps": items, "count": len(items)})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found."})

        def do_POST(self) -> None:
            if not self._check_mutation_security():
                return
            ok_body, body = self._read_json_body()
            if not ok_body:
                return
            path = urllib.parse.urlparse(self.path).path

            m_app = _MISSION_APPROVE_RE.match(path)
            if m_app:
                tid = m_app.group(1)
                step_id = str(body.get("step_id") or "").strip()
                decision = str(body.get("decision") or "").strip().lower()
                if not step_id or not re.match(r"^[A-Za-z0-9._-]{1,64}$", step_id):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Valid 'step_id' is required."})
                    return
                if decision not in {"approved", "denied"}:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Decision must be 'approved' or 'denied'."})
                    return
                mission = t_store.load_mission(tid)
                if mission is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Mission '{tid}' not found."})
                    return
                steps_by_id = {str(s.get("step_id") or ""): s for s in mission.get("steps") or []}
                target_step = steps_by_id.get(step_id)
                if target_step is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Step '{step_id}' not found in mission '{tid}'."})
                    return
                cur_status = str(target_step.get("status") or "")
                if cur_status != "waiting_approval":
                    self._send_json(
                        HTTPStatus.CONFLICT,
                        {"ok": False, "error": f"Step '{step_id}' is not awaiting approval (status={cur_status!r})."},
                    )
                    return
                expected_digest = _step_param_digest(target_step)
                provided_digest = body.get("param_digest")
                if provided_digest is None and "params_digest" in body:
                    provided_digest = body.get("params_digest")
                if provided_digest is not None:
                    got_digest = str(provided_digest).strip().lower()
                    if not got_digest or not hmac.compare_digest(got_digest, expected_digest):
                        self._send_json(
                            HTTPStatus.CONFLICT,
                            {"ok": False, "error": "Approval param_digest mismatch (step parameters changed)."},
                        )
                        return
                from .task_state import compute_approval_digest

                skill_name = str(target_step.get("skill") or "")
                bound_digest = compute_approval_digest(skill_name, target_step.get("params"))
                t_store.record_approval(
                    tid,
                    step_id,
                    decision,
                    actor="mission_dashboard",
                    params_sha256=bound_digest,
                    skill=skill_name,
                )
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "task_id": tid,
                        "step_id": step_id,
                        "decision": decision,
                        "param_digest": expected_digest,
                        "actor": "mission_dashboard",
                        "message": f"Recorded {decision} for {tid}/{step_id} (no arbitrary execution triggered).",
                    },
                )
                return

            m_undo = _UNDO_POST_RE.match(path)
            if m_undo:
                rp_id = m_undo.group(1)
                if undo_manager is None or not hasattr(undo_manager, "undo_restore_point"):
                    self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"ok": False, "error": "Undo manager unavailable."})
                    return
                if not eff_roots:
                    self._send_json(
                        HTTPStatus.FORBIDDEN,
                        {"ok": False, "error": "Refused undo: server allowed_roots is empty."},
                    )
                    return
                raw_dry = body.get("dry_run", True)
                if not isinstance(raw_dry, bool):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "'dry_run' must be a boolean."})
                    return
                try:
                    res = undo_manager.undo_restore_point(rp_id, allowed_roots=eff_roots, dry_run=raw_dry)
                except Exception as exc:
                    self._send_json(
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                        {"ok": False, "error": scrub_secrets(f"Undo failed: {type(exc).__name__}")},
                    )
                    return
                if not isinstance(res, dict):
                    res = {"ok": bool(res), "rp_id": rp_id, "dry_run": raw_dry}
                code = HTTPStatus.OK if res.get("ok") else HTTPStatus.CONFLICT
                self._send_json(code, res)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found."})

    server = ThreadingHTTPServer((bind_host, int(port)), _Handler)
    actual_port = int(server.server_address[1])
    url = f"http://{bind_host}:{actual_port}/?t={token}"
    return server, url, token


def run_missions_dashboard(
    *,
    host: str = DEFAULT_MISSIONS_DASHBOARD_HOST,
    port: int = DEFAULT_MISSIONS_DASHBOARD_PORT,
    store: TaskStateStore | None = None,
    undo_manager: Any = None,
    gap_store: Any = None,
    allowed_roots: list[str | Path] | tuple[str | Path, ...] | None = None,
    open_browser: bool = True,
) -> int:
    """Run the loopback-only live Missions Dashboard until Ctrl+C."""
    server, url, _csrf = create_missions_dashboard_server(
        host=host,
        port=port,
        store=store,
        undo_manager=undo_manager,
        gap_store=gap_store,
        allowed_roots=allowed_roots,
    )
    print(f"Aero Missions Live Dashboard (loopback only, Ctrl+C to stop):\n  {url}", flush=True)
    if open_browser:
        threading.Timer(0.3, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nMissions dashboard stopped.", flush=True)
    finally:
        server.server_close()
    return 0
