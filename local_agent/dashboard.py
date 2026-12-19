"""Loopback-only, token-gated Control Dashboard for Aero 3.0 Phase 4A.

Zero extra dependencies (pure stdlib ThreadingHTTPServer + inline dark HTML/CSS/JS).
Never binds to non-loopback addresses, never logs tokens, and scrubs all secrets.
"""

from __future__ import annotations

import hmac
import json
import re
import secrets
import threading
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

from . import health_ptt, mic_config, resources, voice_metrics
from .brain import DEFAULT_HOME_DIR, AeroBrain, scrub_secrets
from .memory import MemoryStore
from .playbooks import intent_from_action_dict
from .trace_replay import builtin_regression_traces, replay_traces

DEFAULT_DASHBOARD_HOST = "127.0.0.1"
DEFAULT_DASHBOARD_PORT = 8787
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_APPROVAL_PATH_RE = re.compile(r"^/api/approvals/([A-Za-z0-9._-]{1,64})/(approve|deny)$")
_MISSION_PATH_RE = re.compile(r"^/api/missions/([A-Za-z0-9._-]{1,64})/(pause|resume|cancel|approve)$")
_CRED_PATH_RE = re.compile(r"^/api/credentials/([A-Za-z0-9._-]{4,80})/(revoke|delete)$")
_MAX_POST_BYTES = 16_384


def validate_loopback_host(host: str) -> str:
    """Refuse non-loopback bind hosts to prevent accidental LAN/public exposure."""
    norm = (host or "").strip().lower().strip("[]")
    if norm not in _LOOPBACK_HOSTS:
        raise ValueError(f"Dashboard must bind strictly to loopback (got {host!r}).")
    return "127.0.0.1" if norm == "localhost" else norm


def is_valid_host_header(host_header: str, port: int) -> bool:
    """Block DNS rebinding by accepting only loopback Host headers."""
    raw = (host_header or "").strip().lower()
    if not raw:
        return False
    allowed = {
        "127.0.0.1",
        "localhost",
        "[::1]",
        f"127.0.0.1:{port}",
        f"localhost:{port}",
        f"[::1]:{port}",
    }
    return raw in allowed


def _scrub_obj(obj: Any, extra_secrets: list[str]) -> Any:
    if isinstance(obj, str):
        return scrub_secrets(obj, extra_secrets)
    if isinstance(obj, list):
        return [_scrub_obj(x, extra_secrets) for x in obj]
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            ks = str(k)
            if ks.lower() in {"api_key", "key_value", "secret", "password", "token", "authorization"}:
                out[ks] = "***"
            else:
                out[ks] = _scrub_obj(v, extra_secrets)
        return out
    return obj


def collect_dashboard_status(
    *,
    brain: AeroBrain | None = None,
    memory: MemoryStore | None = None,
    live_mcp: bool = False,
) -> dict[str, Any]:
    """Assemble sanitized telemetry snapshot for GET /api/status."""
    br = brain or AeroBrain()
    mem = memory or MemoryStore()
    secs = br._active_secrets()
    cfg = br.load_config()
    snap = resources.get_resource_snapshot()
    gpu = resources.probe_gpu_process_memory(timeout_s=2.0, limit=12)
    ollama = resources.probe_ollama_models_info(cfg.get("ollama_url", resources.DEFAULT_OLLAMA_GENERATE_URL))
    mic = mic_config.inspect_input_selection()
    lat = voice_metrics.summarize_voice_latency(DEFAULT_HOME_DIR / "utterances.jsonl", limit=50)
    mcp_h = health_ptt.check_mcp_health(live_probe=live_mcp, timeout_s=15.0)
    approvals = mem.list_approvals(status="pending", limit=25)
    failures = mem.list_audit(limit=10, ok=False)
    cal_today = mem.list_calendar_events(limit=20)
    job_stats = mem.job_application_stats()
    missions_list: list[dict[str, Any]] = []
    artifacts_list: list[dict[str, Any]] = []
    cred_status: dict[str, Any] = {"available": False, "auto_fill_enabled": False, "vault_entry_count": 0, "bindings": []}
    try:
        from .credential_vault import CredentialVaultService

        vst = CredentialVaultService().status()
        cred_status = {
            "available": bool(vst.get("available")),
            "auto_fill_enabled": bool(vst.get("auto_fill_enabled")),
            "vault_entry_count": int(vst.get("vault_entry_count") or 0),
            "bindings": mem.list_credential_bindings(include_disabled=True),
        }
    except Exception:
        pass
    try:
        from .artifact_store import ArtifactStore
        from .task_state import TaskStateStore

        t_store = TaskStateStore()
        missions_list = t_store.list_missions(limit=10)
        artifacts_list = ArtifactStore(db_path=t_store.path).list_artifacts(limit=20)
    except Exception:
        missions_list = []
        artifacts_list = []
    payload: dict[str, Any] = {
        "resources": {
            "summary": resources.format_resource_summary(snap),
            "ram_avail_mb": snap.ram_avail_mb,
            "ram_total_mb": snap.ram_total_mb,
            "ram_used_pct": round(snap.ram_used_pct, 1),
            "commit_avail_mb": snap.commit_avail_mb,
            "vram_free_mb": snap.vram_free_mb,
            "vram_total_mb": snap.vram_total_mb,
            "gpu_processes": gpu,
        },
        "ollama": ollama,
        "brain": {
            "summary": br.status_summary(),
            "mode": str(cfg.get("mode") or "auto"),
            "chain": br.provider_chain(),
            "cooldowns": br.active_cooldowns(),
            "ollama_model": cfg.get("ollama_model", resources.DEFAULT_OLLAMA_MODEL),
        },
        "mic": {
            "device": mic.get("resolved_label") or mic.get("requested") or "default",
            "hostapi": mic.get("resolved_host") or "",
            "samplerate": mic.get("resolved_native_rate") or 0,
            "variants": len(mic.get("variants") or []),
            "fallback_active": bool(mic.get("fallback_to_default")),
            "reason": "",
        },
        "voice_latency": lat,
        "mcp": mcp_h,
        "approvals": approvals,
        "recent_failures": failures,
        "calendar_upcoming": len(cal_today),
        "jobs": job_stats,
        "credentials": cred_status,
        "missions": [
            {
                "task_id": m.get("task_id", ""),
                "goal": str(m.get("goal") or "")[:90],
                "status": m.get("status", ""),
                "current_step_id": m.get("current_step_id", ""),
                "current_app": next((str(s.get("skill") or "").split(".")[0] for s in (m.get("steps") or []) if s.get("step_id") == m.get("current_step_id")), ""),
                "running_steps_list": [str(s.get("step_id")) for s in (m.get("steps") or []) if s.get("status") == "running"],
                "current_provider": br.provider_chain()[0] if br.provider_chain() else "none",
                "completed_steps": sum(1 for s in (m.get("steps") or []) if s.get("status") in {"completed", "dry_run"}),
                "total_steps": len(m.get("steps") or []),
                "completed_steps_list": [str(s.get("step_id")) for s in (m.get("steps") or []) if s.get("status") in {"completed", "dry_run"}],
                "pending_steps_list": [str(s.get("step_id")) for s in (m.get("steps") or []) if s.get("status") in {"pending", "waiting_approval"}],
                "waiting_approvals_list": [str(s.get("step_id")) for s in (m.get("steps") or []) if s.get("status") == "waiting_approval"],
                "pending_approvals": sum(1 for s in (m.get("steps") or []) if s.get("status") == "waiting_approval"),
                "verification_status": (
                    f"{len(m.get('verification_evidence') or {})}/{len(m.get('steps') or [])} verified"
                ),
                "error": str(m.get("error") or "")[:90],
                "recovery_count": len(m.get("recovery_history") or []),
                "elapsed_ms": int(m.get("elapsed_ms") or 0),
                "resource_usage": m.get("resource_usage") or {},
                "verified_steps": len(m.get("verification_evidence") or {}),
            }
            for m in missions_list
        ],
        "artifacts": [
            {
                "artifact_id": a.get("artifact_id", ""),
                "task_id": a.get("task_id", ""),
                "step_id": a.get("step_id", ""),
                "kind": a.get("kind", ""),
                "source_app": a.get("source_app", ""),
                "title": str(a.get("title") or "")[:64],
                "file_path": str(a.get("file_path") or "")[:120],
                "verified": bool(a.get("verified")),
                "parents": list(a.get("parents") or []),
                "size_bytes": int(a.get("size_bytes") or 0),
            }
            for a in artifacts_list
        ],
    }
    return _scrub_obj(payload, secs)


_HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Aero Control Dashboard</title>
<style>
:root{color-scheme:dark;--bg:#0b1017;--card:#131b26;--line:#233042;--fg:#e6edf5;--mut:#8b9bb0;--acc:#38bdf8;--ok:#22c55e;--warn:#f59e0b;--err:#ef4444}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,-apple-system,Segoe UI,sans-serif}
header{display:flex;align-items:center;justify-content:space-between;padding:14px 20px;border-bottom:1px solid var(--line);background:#0f1621}
h1{font-size:17px;margin:0;font-weight:650}h1 span{color:var(--acc)}
main{max-width:1180px;margin:0 auto;padding:18px;display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px}
.card.wide{grid-column:1/-1}
.card h2{font-size:13px;text-transform:uppercase;letter-spacing:.06em;color:var(--mut);margin:0 0 10px}
.kv{display:flex;justify-content:space-between;gap:10px;padding:4px 0;border-bottom:1px solid rgba(255,255,255,.04)}
.kv:last-child{border-bottom:none}.mono{font-family:ui-monospace,Consolas,monospace;font-size:12px}
table{width:100%;border-collapse:collapse;font-size:12px}th,td{text-align:left;padding:6px 4px;border-bottom:1px solid rgba(255,255,255,.06)}
th{color:var(--mut);font-weight:600}
button{background:#1c2939;color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:6px 11px;cursor:pointer;font-size:12px}
button:hover{border-color:var(--acc)}button.ok{border-color:var(--ok);color:#bbf7d0}button.err{border-color:var(--err);color:#fecaca}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
.pill{display:inline-block;padding:2px 7px;border-radius:99px;font-size:11px;background:#1d2837;color:var(--mut)}
.pill.ok{background:rgba(34,197,94,.16);color:#86efac}.pill.err{background:rgba(239,68,68,.18);color:#fca5a5}.pill.warn{background:rgba(245,158,11,.18);color:#fde68a}
#msg{color:var(--acc);font-size:12px;margin-left:10px}
.empty{color:var(--mut);font-size:12px}
</style>
</head>
<body>
<header>
  <h1><span>Aero</span> Control Dashboard <span class="pill">127.0.0.1</span></h1>
  <div class="row">
    <span id="msg">Loading...</span>
    <button onclick="refresh()">Refresh</button>
    <button onclick="runReplay()">Run Trace Replay</button>
    <button onclick="probeMcp()">Probe MCP</button>
    <button onclick="unloadOllama()">Unload Ollama</button>
  </div>
</header>
<main>
  <section class="card"><h2>Resources &amp; Ollama</h2><div id="res"></div></section>
  <section class="card"><h2>AI Providers &amp; Routing</h2><div id="brain"></div></section>
  <section class="card"><h2>Mic, Voice &amp; Personal OS</h2><div id="voice"></div></section>
  <section class="card wide"><h2>GPU Process Memory (Windows PDH)</h2><div id="gpu"></div></section>
  <section class="card wide"><h2>Approval Inbox</h2><div id="approvals"></div></section>
  <section class="card wide"><h2>Active Missions (Aero 3.0)</h2><div id="missions"></div></section>
  <section class="card wide"><h2>Generated Artifacts &amp; Lineage</h2><div id="artifacts"></div></section>
  <section class="card wide"><h2>Authorized Credentials (Vault Metadata Only)</h2><div id="creds"></div></section>
  <section class="card"><h2>MCP Servers</h2><div id="mcp"></div></section>
  <section class="card"><h2>Recent Failures</h2><div id="fails"></div></section>
  <section class="card wide" id="replayBox" style="display:none"><h2>Offline Trace Replay (0 Side Effects)</h2><div id="replayOut"></div></section>
</main>
<script>
const QS = new URLSearchParams(location.search);
const TOKEN = QS.get("t") || "";
if (QS.has("t")) history.replaceState(null, "", location.pathname);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const api = async (path, method="GET") => {
  const r = await fetch(path, {method, headers: {"X-Aero-Token": TOKEN}});
  const d = await r.json().catch(() => ({error: "Invalid JSON"}));
  if (!r.ok) throw new Error(d.error || ("HTTP " + r.status));
  return d;
};
const setMsg = (t) => { document.getElementById("msg").textContent = t; };
const kv = (k, v) => `<div class="kv"><span>${esc(k)}</span><span class="mono">${esc(v)}</span></div>`;

async function refresh() {
  try {
    const d = await api("/api/status");
    const r = d.resources, ol = d.ollama, br = d.brain, mic = d.mic, lat = d.voice_latency;
    document.getElementById("res").innerHTML =
      kv("Summary", r.summary) +
      kv("Ollama", ol.ok ? ("loaded: " + ((ol.loaded||[]).map(m=>m.name).join(", ") || "none")) : ("offline ("+(ol.reason||"")+")")) +
      kv("Installed", (ol.installed||[]).map(m=>`${m.name} (${m.size_mb}MB)`).join(", ") || "none");
    const cds = Object.entries(br.cooldowns||{}).map(([k,v])=>`${k}: ${Math.round(v)}s`).join(", ") || "none";
    document.getElementById("brain").innerHTML =
      kv("Status", br.summary) + kv("Mode", br.mode) +
      kv("Chain", (br.chain||[]).join(" -> ")) + kv("Cooldowns", cds);
    document.getElementById("voice").innerHTML =
      kv("Mic", `${mic.device} (${mic.hostapi} ${mic.samplerate}Hz, v=${mic.variants})`) +
      kv("STT p50/p95", `${lat.stt_p50_ms||0} / ${lat.stt_p95_ms||0} ms`) +
      kv("Total p50/p95", `${lat.total_p50_ms||0} / ${lat.total_p95_ms||0} ms (n=${lat.count||0})`) +
      kv("Calendar / Jobs", `events=${d.calendar_upcoming} | jobs=${d.jobs.total||0} (due=${d.jobs.due_followups||0})`);

    const procs = (r.gpu_processes && r.gpu_processes.processes) || [];
    document.getElementById("gpu").innerHTML = procs.length
      ? `<table><tr><th>PID</th><th>Dedicated MB</th><th>Shared MB</th><th>LUID</th></tr>${procs.map(p=>`<tr><td class="mono">${esc(p.pid)}</td><td>${esc(p.dedicated_mb)}</td><td>${esc(p.shared_mb)}</td><td class="mono">${esc(p.luid)}</td></tr>`).join("")}</table>`
      : `<div class="empty">PDH GPU counters unavailable or idle.</div>`;

    const apps = d.approvals || [];
    document.getElementById("approvals").innerHTML = apps.length
      ? `<table><tr><th>ID</th><th>Source</th><th>Summary</th><th>Action</th></tr>${apps.map(a=>`<tr><td class="mono">${esc(a.id)}</td><td>${esc(a.source)}</td><td>${esc(a.summary)}</td><td class="row"><button class="ok" onclick="decide('${esc(a.id)}','approve')">Approve</button><button class="err" onclick="decide('${esc(a.id)}','deny')">Deny</button></td></tr>`).join("")}</table>`
      : `<div class="empty">No pending approvals.</div>`;

    const m = d.mcp || {};
    document.getElementById("mcp").innerHTML =
      kv("Totals", `${m.total||0} total (${m.healthy||0} healthy, ${m.degraded||0} degraded, ${m.disabled||0} disabled)`) +
      (m.servers||[]).slice(0,8).map(s=>`<div class="kv"><span class="mono">${esc(s.name)}</span><span class="pill ${s.status==='healthy'?'ok':(s.status==='error'?'err':'warn')}">${esc(s.status)}</span></div>`).join("");

    const ms = d.missions || [];
    document.getElementById("missions").innerHTML = ms.length
      ? `<table><tr><th>ID</th><th>Goal</th><th>Status</th><th>App / Step</th><th>Verify / Prov</th><th>Errors / Rec</th><th>Controls</th></tr>${ms.map(x=>`<tr><td class="mono">${esc(x.task_id)}</td><td>${esc(x.goal)}</td><td><span class="pill ${x.status==='COMPLETED'?'ok':(x.status==='FAILED'||x.status==='CANCELLED'?'err':'warn')}">${esc(x.status)}</span></td><td class="mono">${esc(x.current_app||'-')} · ${esc(x.current_step_id||'-')} · done:[${esc((x.completed_steps_list||[]).join(','))}] pend:[${esc((x.pending_steps_list||[]).join(','))}]</td><td class="mono">${esc(x.verification_status||'0/0')} · ${esc(x.current_provider||'-')}</td><td class="mono">${esc(x.error||'none')} (rec=${x.recovery_count||0})</td><td class="row"><button onclick="missionAct('${esc(x.task_id)}','pause')">Pause</button><button onclick="missionAct('${esc(x.task_id)}','resume')">Resume</button><button class="ok" onclick="missionAct('${esc(x.task_id)}','approve')">Approve</button><button class="err" onclick="missionAct('${esc(x.task_id)}','cancel')">Cancel</button></td></tr>`).join("")}</table>`
      : `<div class="empty">No Aero 3.0 missions yet (run 'aero task \"&lt;goal&gt;\"').</div>`;

    const arts = d.artifacts || [];
    document.getElementById("artifacts").innerHTML = arts.length
      ? `<table><tr><th>ID</th><th>Mission</th><th>Kind</th><th>Title / Source</th><th>Parents</th><th>Status</th></tr>${arts.map(a=>`<tr><td class="mono">${esc(a.artifact_id)}</td><td class="mono">${esc(a.task_id)}</td><td><span class="pill">${esc(a.kind)}</span></td><td>${esc(a.title)} <span class="mono">(${esc(a.source_app)})</span></td><td class="mono">${esc((a.parents||[]).join(',')||'-')}</td><td><span class="pill ${a.verified?'ok':'err'}">${a.verified?'verified':'unverified'}</span></td></tr>`).join("")}</table>`
      : `<div class="empty">No artifacts registered yet.</div>`;

    const cr = d.credentials || {};
    const cbs = cr.bindings || [];
    const afOn = Boolean(cr.auto_fill_enabled);
    document.getElementById("creds").innerHTML =
      `<div class="row" style="margin-bottom:8px"><span class="pill ${cr.available?'ok':'err'}">Vault: ${cr.available?'ready':'unavailable'}</span><span class="pill ${afOn?'warn':'ok'}">Auto-fill: ${afOn?'ON':'OFF'}</span><span class="pill">Entries: ${esc(cr.vault_entry_count||0)}</span><button class="${afOn?'err':'ok'}" onclick="credToggle('${afOn?'disable':'enable'}')">${afOn?'Disable All Auto-Fill':'Enable Auto-Fill'}</button></div>` +
      (cbs.length
        ? `<table><tr><th>ID</th><th>Target</th><th>Origin / Exe</th><th>Stored</th><th>Remember</th><th>Risk</th><th>Controls</th></tr>${cbs.map(b=>`<tr><td class="mono">${esc(b.binding_id)}</td><td>${esc(b.display_name)} (${esc(b.target_kind)})</td><td class="mono">${esc(b.exact_origin||b.exe_path||'-')}</td><td>${b.vault_stored?'yes':'no'}</td><td><span class="pill ${b.remember_authorized&&!b.disabled?'warn':'ok'}">${b.disabled?'revoked':(b.remember_authorized?'active':'off')}</span></td><td>${esc(b.risk_tier)}</td><td class="row"><button onclick="credAct('${esc(b.binding_id)}','revoke')">Revoke</button><button class="err" onclick="credAct('${esc(b.binding_id)}','delete')">Remove</button></td></tr>`).join("")}</table>`
        : `<div class="empty">No authorized credentials stored. Secrets are never shown here.</div>`);

    const fails = d.recent_failures || [];
    document.getElementById("fails").innerHTML = fails.length
      ? fails.map(f=>`<div class="kv"><span class="mono">${esc(f.action)}</span><span class="mono">${esc(String(f.detail||"").slice(0,70))}</span></div>`).join("")
      : `<div class="empty">No recent failures.</div>`;
    setMsg("Updated " + new Date().toLocaleTimeString());
  } catch (e) { setMsg("Error: " + e.message); }
}
async function decide(id, dec) {
  try { const r = await api(`/api/approvals/${encodeURIComponent(id)}/${dec}`, "POST"); setMsg(r.message || dec); refresh(); }
  catch (e) { setMsg("Error: " + e.message); }
}
async function missionAct(id, act) {
  try { const r = await api(`/api/missions/${encodeURIComponent(id)}/${act}`, "POST"); setMsg(`${id} -> ${r.status || act}`); refresh(); }
  catch (e) { setMsg("Error: " + e.message); }
}
async function credAct(id, act) {
  try { const r = await api(`/api/credentials/${encodeURIComponent(id)}/${act}`, "POST"); setMsg(r.message || act); refresh(); }
  catch (e) { setMsg("Error: " + e.message); }
}
async function credToggle(act) {
  try { const r = await api(`/api/credentials/autofill/${act}`, "POST"); setMsg(`Auto-fill -> ${r.auto_fill_enabled ? 'ON' : 'OFF'}`); refresh(); }
  catch (e) { setMsg("Error: " + e.message); }
}
async function runReplay() {
  setMsg("Running offline replay...");
  try {
    const r = await api("/api/replay", "POST");
    document.getElementById("replayBox").style.display = "block";
    document.getElementById("replayOut").innerHTML =
      kv("Result", `${r.passed}/${r.total} passed | side_effects=${r.side_effects_attempted} | false_vision=${r.false_vision_count} | contamination=${r.contamination_count}`) +
      `<table><tr><th>Case</th><th>Category</th><th>Status</th><th>Detail</th></tr>${(r.cases||[]).map(c=>`<tr><td class="mono">${esc(c.id)}</td><td>${esc(c.category)}</td><td><span class="pill ${c.ok?'ok':'err'}">${esc(c.status)}</span></td><td>${esc(c.detail)}</td></tr>`).join("")}</table>`;
    setMsg("Replay done");
  } catch (e) { setMsg("Error: " + e.message); }
}
async function probeMcp() {
  setMsg("Probing MCP servers...");
  try { const r = await api("/api/mcp/probe", "POST"); setMsg(`MCP probe: ${r.healthy}/${r.total} healthy`); refresh(); }
  catch (e) { setMsg("Error: " + e.message); }
}
async function unloadOllama() {
  try { const r = await api("/api/ollama/unload", "POST"); setMsg(r.ok ? "Ollama model unloaded." : "Unload returned false."); refresh(); }
  catch (e) { setMsg("Error: " + e.message); }
}
refresh();
</script>
</body>
</html>
"""


def create_dashboard_server(
    *,
    host: str = DEFAULT_DASHBOARD_HOST,
    port: int = DEFAULT_DASHBOARD_PORT,
    token: str | None = None,
    brain: AeroBrain | None = None,
    memory: MemoryStore | None = None,
    status_fn: Callable[[bool], dict[str, Any]] | None = None,
    replay_fn: Callable[[], dict[str, Any]] | None = None,
    unload_fn: Callable[[str], bool] | None = None,
) -> tuple[ThreadingHTTPServer, str, str]:
    """Create a loopback-only dashboard HTTP server; returns (server, url_with_token, token)."""
    bind_host = validate_loopback_host(host)
    session_token = token or secrets.token_urlsafe(24)
    br = brain or AeroBrain()
    mem = memory or MemoryStore()

    get_status = status_fn or (lambda live_mcp=False: collect_dashboard_status(brain=br, memory=mem, live_mcp=live_mcp))
    do_replay = replay_fn or (lambda: replay_traces(builtin_regression_traces()))
    do_unload = unload_fn or (lambda model: resources.unload_ollama(model=model))

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, _fmt: str, *_args: Any) -> None:
            # Never log request URLs containing ?t=<token>.
            return

        def _sec_headers(self) -> None:
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'",
            )

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            safe = _scrub_obj(payload, br._active_secrets())
            body = json.dumps(safe, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self._sec_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _check_host_and_token(self, *, require_token: bool) -> bool:
            srv_port = int(self.server.server_address[1])
            if not is_valid_host_header(self.headers.get("Host", ""), srv_port):
                self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "Invalid Host header."})
                return False
            if require_token:
                got = self.headers.get("X-Aero-Token", "")
                if not got or not hmac.compare_digest(got, session_token):
                    self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "Missing or invalid X-Aero-Token."})
                    return False
            return True

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path in {"/", "/index.html"}:
                if not self._check_host_and_token(require_token=False):
                    return
                body = _HTML_TEMPLATE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self._sec_headers()
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed.path == "/api/status":
                if not self._check_host_and_token(require_token=True):
                    return
                try:
                    self._send_json(HTTPStatus.OK, get_status(False))
                except Exception as exc:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": f"Status failed: {type(exc).__name__}"})
                return
            if not self._check_host_and_token(require_token=True):
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found."})

        def do_POST(self) -> None:
            if not self._check_host_and_token(require_token=True):
                return
            length = int(self.headers.get("Content-Length") or "0")
            if length > _MAX_POST_BYTES:
                self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"ok": False, "error": "Body too large."})
                return
            if length > 0:
                _ = self.rfile.read(length)
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/api/replay":
                self._send_json(HTTPStatus.OK, do_replay())
                return
            if parsed.path == "/api/ollama/unload":
                model = br.load_config().get("ollama_model", resources.DEFAULT_OLLAMA_MODEL)
                ok = bool(do_unload(model))
                self._send_json(HTTPStatus.OK, {"ok": ok, "model": model})
                return
            if parsed.path == "/api/mcp/probe":
                self._send_json(HTTPStatus.OK, health_ptt.check_mcp_health(live_probe=True, timeout_s=15.0))
                return
            if parsed.path in {"/api/credentials/autofill/disable", "/api/credentials/autofill/enable"}:
                from .credential_vault import set_auto_fill_enabled

                want = parsed.path.endswith("/enable")
                ok, msg = set_auto_fill_enabled(want)
                mem.log_audit(source="dashboard", action="credential_autofill_toggle", target="global", permission="reversible", ok=ok, verifier="result_ok", detail=f"auto_fill_enabled={want}")
                self._send_json(HTTPStatus.OK if ok else HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": ok, "auto_fill_enabled": want, "message": msg})
                return
            mc = _CRED_PATH_RE.match(parsed.path)
            if mc:
                bid, verb = mc.group(1), mc.group(2)
                from .credential_vault import CredentialVaultService

                if verb == "revoke":
                    ok, msg = mem.revoke_credential_permission(bid)
                    mem.log_audit(source="dashboard", action="credential_revoke", target=bid, permission="reversible", ok=ok, verifier="result_ok", detail="revoked_from_dashboard")
                    self._send_json(HTTPStatus.OK if ok else HTTPStatus.NOT_FOUND, {"ok": ok, "binding_id": bid, "message": msg})
                    return
                secret_deleted = False
                try:
                    secret_deleted = CredentialVaultService().delete(bid)
                except Exception:
                    secret_deleted = False
                ok, msg = mem.delete_credential_binding(bid)
                mem.log_audit(source="dashboard", action="credential_delete", target=bid, permission="sensitive", ok=ok, verifier="result_ok", detail=f"secret_deleted={secret_deleted}")
                self._send_json(HTTPStatus.OK if ok else HTTPStatus.NOT_FOUND, {"ok": ok, "binding_id": bid, "secret_deleted": secret_deleted, "message": f"{msg} (secret_deleted={secret_deleted})"})
                return
            m = _APPROVAL_PATH_RE.match(parsed.path)
            if m:
                aid, verb = m.group(1), m.group(2)
                dec = "approved" if verb == "approve" else "denied"
                existing = mem.get_approval(aid)
                if not existing:
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Approval '{aid}' not found."})
                    return
                try:
                    raw_act = json.loads(str(existing.get("action_json") or "{}"))
                except Exception:
                    raw_act = {}
                if dec == "approved" and intent_from_action_dict(raw_act) is None:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Disallowed approval payload."})
                    return
                ok, _item, msg = mem.claim_approval(aid, dec)
                if ok:
                    note = f"Approval {aid} marked {dec}."
                    if dec == "approved" and str(raw_act.get("kind") or "") == "send_message":
                        note += " Send manually in WhatsApp (never auto-sent)."
                    self._send_json(HTTPStatus.OK, {"ok": True, "id": aid, "status": dec, "message": note})
                else:
                    self._send_json(HTTPStatus.CONFLICT, {"ok": False, "error": msg})
                return
            mm = _MISSION_PATH_RE.match(parsed.path)
            if mm:
                tid, verb = mm.group(1), mm.group(2)
                from .mission_engine import MissionEngine

                eng = MissionEngine(memory=mem, brain=br)
                try:
                    if verb == "pause":
                        res = eng.pause(tid)
                    elif verb == "cancel":
                        res = eng.cancel(tid)
                    elif verb == "approve":
                        res = eng.approve_step(tid)
                    else:
                        res = eng.run_mission(tid)
                except ValueError as exc:
                    self._send_json(HTTPStatus.CONFLICT, {"ok": False, "error": str(exc)})
                    return
                ok_m = "error" not in res or bool(res.get("ok")) or res.get("status") in {"PAUSED", "CANCELLED", "WAITING_APPROVAL", "COMPLETED", "PARTIAL"}
                self._send_json(HTTPStatus.OK if ok_m else HTTPStatus.CONFLICT, res)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found."})

    server = ThreadingHTTPServer((bind_host, int(port)), _Handler)
    actual_port = int(server.server_address[1])
    url = f"http://{bind_host}:{actual_port}/?t={session_token}"
    return server, url, session_token


def run_dashboard(
    *,
    host: str = DEFAULT_DASHBOARD_HOST,
    port: int = DEFAULT_DASHBOARD_PORT,
    open_browser: bool = True,
) -> int:
    """Run the loopback dashboard until Ctrl+C."""
    server, url, _tok = create_dashboard_server(host=host, port=port)
    print(f"Aero Control Dashboard (loopback only, Ctrl+C to stop):\n  {url}", flush=True)
    if open_browser:
        threading.Timer(0.3, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDashboard stopped.", flush=True)
    finally:
        server.server_close()
    return 0
