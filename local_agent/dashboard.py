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
import time
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

from aero_core.safety.killswitch import KillSwitch

from . import command_center, health_ptt, mic_config, resources, voice_metrics
from .brain import DEFAULT_HOME_DIR, AeroBrain, scrub_secrets
from .memory import MemoryStore, is_sensitive_memory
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


def _collect_autonomy_snapshot(
    *,
    pressure: dict[str, Any] | None = None,
    pending_approvals: int = 0,
    missions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    try:
        from .autonomy_modes import compute_turbo_concurrency, get_mode_manager

        sn = get_mode_manager().snapshot()
        sn["turbo_concurrency"] = compute_turbo_concurrency(pressure)
        sn["pending_approvals"] = int(pending_approvals)
        active_m = next((m for m in (missions or []) if m.get("status") not in {"COMPLETED", "CANCELLED"}), None)
        sn["active_mission_status"] = str(active_m.get("status") or "IDLE") if active_m else "IDLE"
        sn["active_mission_id"] = str(active_m.get("task_id") or "") if active_m else ""
        return sn
    except Exception:
        return {"effective_mode": "review", "effective_label": "Request Review", "effective_short": "REVIEW", "guardrails_locked": True, "extra_confirm_prompts": True, "mandatory_invariants": [], "history": [], "last_blocked": None, "pending_approvals": int(pending_approvals), "active_mission_status": "IDLE"}


def _enrich_approval_safe(item: dict[str, Any]) -> dict[str, Any]:
    try:
        from .autonomy_modes import enrich_approval_item

        return enrich_approval_item(item)
    except Exception:
        return item


def _scrub_obj(obj: Any, extra_secrets: list[str]) -> Any:
    from .redaction import redact_obj

    secs = tuple(extra_secrets or ())
    clean = redact_obj(obj, extra_secrets=secs)
    if isinstance(clean, str):
        return scrub_secrets(clean, extra_secrets)
    if isinstance(clean, list):
        return [_scrub_obj(x, extra_secrets) for x in clean]
    if isinstance(clean, dict):
        out: dict[str, Any] = {}
        for k, v in clean.items():
            ks = str(k)
            if ks.lower() in {"api_key", "key_value", "secret", "password", "token", "authorization"}:
                out[ks] = "***"
            else:
                out[ks] = _scrub_obj(v, extra_secrets)
        return out
    return clean


_LOGO_SVG_PATH = Path(__file__).resolve().parent.parent / "assets" / "aero-logo.svg"


def _get_handoff_status_safe() -> dict[str, Any]:
    try:
        from .gemini_handoff import get_shared_gemini_handoff

        return get_shared_gemini_handoff().current_status()
    except Exception:
        return {"provider": "Gemini", "state": "IDLE", "browser_connected": False}


_VOICE_DIAG_CACHE: tuple[float, dict[str, Any]] | None = None


def _get_runtime_ops_snapshots() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Read-only snapshots for ProcessSupervisor, ResourceBudget, and 30s-cached voice diagnostics."""
    global _VOICE_DIAG_CACHE
    sup_snap: dict[str, Any] = {"healthy": True, "roles": {}, "orphans": [], "stale": []}
    budget_snap: dict[str, Any] = {"pressure_level": "unknown", "limits": {}, "active": {}}
    vd_snap: dict[str, Any] = {"rows_analyzed": 0, "bottleneck_stage": None, "language_breakdown": {}}
    try:
        from .process_supervisor import ProcessSupervisor

        sup_snap = ProcessSupervisor().inspect_all(prune_orphans=False)
    except Exception:
        pass
    try:
        from .resource_budget import get_shared_resource_budget

        budget_snap = get_shared_resource_budget().snapshot()
    except Exception:
        pass
    now_m = time.monotonic()
    if _VOICE_DIAG_CACHE is not None and (now_m - _VOICE_DIAG_CACHE[0]) < 30.0:
        vd_snap = dict(_VOICE_DIAG_CACHE[1])
    else:
        try:
            from .voice_diagnostics import run_readonly_voice_report

            vd_snap = run_readonly_voice_report(limit=100, include_mic_probe=False)
            _VOICE_DIAG_CACHE = (now_m, dict(vd_snap))
        except Exception:
            pass
    return sup_snap, budget_snap, vd_snap


def _read_live_voice_state() -> dict[str, Any]:
    try:
        from .desktop_state import read_desktop_state

        st = read_desktop_state()
        if isinstance(st, dict):
            out: dict[str, Any] = {
                "state": str(st.get("state") or "idle"),
                "label": str(st.get("label") or "Standby OFF"),
                "color": str(st.get("color") or "#64748b"),
                "standby_running": bool(st.get("standby_running")),
                "egress_provider": str(st.get("egress_provider") or ""),
                "age_s": st.get("age_s"),
            }
            for k in (
                "capture_state",
                "capture_fps",
                "dropped_frames",
                "cloud_sharing",
                "foreground_app",
                "selected_window",
                "perception_fps",
                "suppression_ratio",
                "frame_age_ms",
                "audio_level_dbfs",
            ):
                if k in st:
                    out[k] = st[k]
            return out
    except Exception:
        pass
    return {"state": "idle", "label": "Standby OFF", "color": "#64748b", "standby_running": False, "egress_provider": "", "age_s": None}


def load_chat_history_rows(
    path: Path | None = None,
    *,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """Tail utterances.jsonl newest-first for the Chat & History tab (zero disk mutation, scrubbed)."""
    src = path or (DEFAULT_HOME_DIR / "utterances.jsonl")
    if not src.is_file():
        return []
    cap = max(1, min(100, int(limit)))
    try:
        size = src.stat().st_size
        with src.open("rb") as fh:
            if size > 262_144:
                fh.seek(size - 262_144)
                fh.readline()
            lines = fh.read().decode("utf-8", errors="replace").splitlines()
    except Exception:
        return []

    out: list[dict[str, Any]] = []
    for line in reversed(lines):
        if len(out) >= cap:
            break
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        raw_utt = str(obj.get("utterance") or obj.get("raw_text") or "").strip()
        raw_msg = str(obj.get("message") or "").strip()
        norm_utt = str(obj.get("normalized_text") or "").strip()
        app_lbl = str(obj.get("app") or "").strip()
        if is_sensitive_memory(raw_utt, f"{raw_msg} {app_lbl}"):
            raw_utt = "[sensitive content redacted]"
            norm_utt = ""
            raw_msg = "[sensitive content redacted]"
        else:
            raw_utt = scrub_secrets(raw_utt)[:240]
            norm_utt = scrub_secrets(norm_utt)[:160]
            raw_msg = scrub_secrets(raw_msg)[:400]
        routed = obj.get("routed") if isinstance(obj.get("routed"), list) else []
        routed_label = ""
        if routed and isinstance(routed[0], dict):
            rk = str(routed[0].get("kind") or "").strip()
            rt = str(routed[0].get("target") or "").strip()
            routed_label = scrub_secrets(f"{rk}({rt[:32]})" if rt else rk)[:64]
        metrics = obj.get("metrics") if isinstance(obj.get("metrics"), dict) else {}
        out.append(
            {
                "dt": str(obj.get("dt") or "")[:19],
                "source": str(obj.get("source") or "voice")[:20],
                "utterance": raw_utt,
                "normalized_text": norm_utt,
                "reply": raw_msg,
                "app": scrub_secrets(app_lbl)[:48],
                "status": str(obj.get("status") or ("ok" if obj.get("ok") else "failed"))[:24],
                "ok": bool(obj.get("ok")),
                "provider": str(metrics.get("stt_provider") or obj.get("stt_provider") or "")[:20],
                "routed_label": routed_label,
                "stt_ms": metrics.get("stt_ms"),
                "route_ms": metrics.get("route_ms"),
                "exec_ms": metrics.get("exec_ms"),
            }
        )
    return out


_DEFAULT_STATUS_CACHE = command_center.StatusCache(max_trends=60)


def collect_dashboard_status(
    *,
    brain: AeroBrain | None = None,
    memory: MemoryStore | None = None,
    live_mcp: bool = False,
    force: bool = False,
    session_since_ts: float | None = None,
    status_cache: command_center.StatusCache | None = None,
) -> dict[str, Any]:
    """Assemble sanitized telemetry snapshot for GET /api/status using TTL caching."""
    br = brain or AeroBrain()
    mem = memory or MemoryStore()
    cache = status_cache if status_cache is not None else _DEFAULT_STATUS_CACHE
    secs = br._active_secrets()
    cfg = br.load_config()
    snap = resources.get_resource_snapshot(cache_ttl_s=0.0 if force else 3.0)
    pressure = resources.assess_resource_pressure(snap)
    cache.record_resource_sample(
        ram_used_pct=snap.ram_used_pct,
        commit_avail_mb=snap.commit_avail_mb,
        vram_free_mb=snap.vram_free_mb,
        cpu_pct=pressure.get("cpu_pct"),
    )
    gpu, _ = cache.get_or_compute(
        "gpu_pdh",
        15.0,
        lambda: resources.probe_gpu_process_memory(timeout_s=2.0, limit=12),
        force=force,
    )
    ollama, _ = cache.get_or_compute(
        "ollama_info",
        15.0,
        lambda: resources.probe_ollama_models_info(cfg.get("ollama_url", resources.DEFAULT_OLLAMA_GENERATE_URL)),
        force=force,
    )
    if force:
        command_center.rescan_audio_devices_readonly()
    mic, _ = cache.get_or_compute(
        "mic_info",
        15.0,
        lambda: mic_config.inspect_input_selection(),
        force=force,
    )
    available_mics, _ = cache.get_or_compute(
        "mic_devices",
        15.0,
        lambda: mic_config.list_input_devices(),
        force=force,
    )
    ch_idx = mic.get("resolved_index")
    if ch_idx is None:
        vars_list = mic.get("variants") or []
        if vars_list and isinstance(vars_list[0], dict):
            ch_idx = vars_list[0].get("index")
    mic_ch, _ = cache.get_or_compute(
        "mic_channels",
        30.0,
        lambda: command_center.probe_mic_channels_readonly(ch_idx),
        force=force,
    )
    try:
        from .runner_stt import load_voice_settings

        v_settings = load_voice_settings()
    except Exception:
        v_settings = {"stt_provider": "auto", "stt_language": "auto"}
    utt_path = DEFAULT_HOME_DIR / "utterances.jsonl"
    voice_perf = voice_metrics.summarize_voice_sessions(utt_path, session_since_ts=session_since_ts, limit=50)
    lat = voice_perf["historical"]
    utt_rows = command_center.read_recent_utterances(utt_path, limit=60)
    if live_mcp:
        mcp_h = health_ptt.check_mcp_health(live_probe=True, timeout_s=15.0)
    else:
        mcp_h, _ = cache.get_or_compute(
            "mcp_static",
            15.0,
            lambda: health_ptt.check_mcp_health(live_probe=False, timeout_s=15.0),
            force=force,
        )
    approvals = mem.list_approvals(status="pending", limit=25)
    failures = mem.list_audit(limit=15, ok=False)
    chat_history = load_chat_history_rows(limit=50)
    voice_state = _read_live_voice_state()
    errors_list, cmd_hist_list = command_center.classify_error_events(failures, utt_rows, pressure=pressure, limit=25)
    voice_health = command_center.build_voice_health(mic, voice_state, lat, channels=mic_ch)
    from .status_contracts import classify_dashboard_connectivity, classify_voice_worker_state

    mic_ok_val: bool | None = bool(mic.get("online")) if "online" in mic else (None if not mic.get("device") else ("offline" not in str(mic.get("device") or "").lower()))
    voice_worker = classify_voice_worker_state(voice_state, mic_available=mic_ok_val)
    dashboard_state = classify_dashboard_connectivity(0.0, connected=True)
    vision_snap = command_center.build_vision_snapshot(voice_state)
    provider_diag = command_center.build_provider_diagnostics(br, ollama, lat)
    episodes_rows: list[dict[str, str]] = []
    try:
        for cmd_s, out_s, app_s in reversed(mem.recent_episodes(limit=40)):
            if is_sensitive_memory(str(cmd_s), f"{out_s} {app_s}"):
                continue
            episodes_rows.append(
                {
                    "command": scrub_secrets(str(cmd_s or ""))[:140],
                    "outcome": scrub_secrets(str(out_s or ""))[:220],
                    "app": scrub_secrets(str(app_s or ""))[:48],
                }
            )
    except Exception:
        episodes_rows = []
    cal_today = mem.list_calendar_events(limit=20)
    job_stats = mem.job_application_stats()
    job_daily_summary: dict[str, Any] = {}
    try:
        from .job_assistant import build_daily_job_summary

        job_daily_summary = build_daily_job_summary(mem)
    except Exception:
        job_daily_summary = {}
    autoapply_snap: dict[str, Any] = {}
    try:
        from .auto_apply_engine import build_auto_apply_reports

        autoapply_snap = build_auto_apply_reports(mem)
    except Exception:
        autoapply_snap = {}
    coding_proj: dict[str, Any] = {}
    try:
        from .dev_copilot import get_active_project

        ap = get_active_project(mem)
        if ap:
            coding_proj = ap
    except Exception:
        coding_proj = {}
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
    cognitive_snap: dict[str, Any] = {"mode": "shadow", "active": False, "trace_count": 0, "pending_learning_count": 0}
    learning_queue_items: list[dict[str, Any]] = []
    try:
        from .cognitive import get_shared_core
        from .learning import LearningEngine
        from .skill_registry import build_default_registry

        global _COG_RUNTIME_REGISTRY
        try:
            _COG_RUNTIME_REGISTRY
        except NameError:
            _COG_RUNTIME_REGISTRY = build_default_registry()
        c_core = get_shared_core(memory=mem, registry=_COG_RUNTIME_REGISTRY)
        cognitive_snap = c_core.get_status_snapshot()
        rq = LearningEngine(mem).review_queue(scan_habits_now=False)
        for grp, kind_lbl in (
            ("pending_aliases", "alias"),
            ("pending_failures", "failure"),
            ("pending_patterns", "pattern"),
            ("pending_preferences", "preference"),
        ):
            for it in (rq.get(grp) or [])[:5]:
                if isinstance(it, dict) and it.get("item_id"):
                    learning_queue_items.append(
                        {
                            "item_id": str(it["item_id"]),
                            "kind": kind_lbl,
                            "summary": scrub_secrets(
                                str(
                                    it.get("source_phrase")
                                    or it.get("command")
                                    or it.get("suggested_name")
                                    or it.get("pref_key")
                                    or it["item_id"]
                                )
                            )[:110],
                            "detail": scrub_secrets(
                                str(it.get("target_command") or it.get("error_detail") or it.get("reason") or "")
                            )[:140],
                            "status": str(it.get("status") or "pending"),
                        }
                    )
        cognitive_snap["pending_learning_count"] = len(learning_queue_items)
    except Exception:
        pass
    sup_snap, budget_snap, vd_snap = _get_runtime_ops_snapshots()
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
            "pressure": pressure,
            "trends": cache.get_trends(),
        },
        "ollama": ollama,
        "brain": {
            "summary": br.status_summary(),
            "mode": str(cfg.get("mode") or "auto"),
            "chain": br.provider_chain(),
            "cooldowns": br.active_cooldowns(),
            "ollama_model": cfg.get("ollama_model", resources.DEFAULT_OLLAMA_MODEL),
        },
        "providers": provider_diag,
        "mic": {
            "requested": (
                ""
                if str(mic.get("requested") or "").strip().lower() in {"", "default", "system", "auto"}
                else str(mic.get("requested") or "").strip()
            ),
            "device": mic.get("resolved_label") or mic.get("requested") or "default",
            "hostapi": mic.get("resolved_host") or "",
            "samplerate": mic.get("resolved_native_rate") or 0,
            "channels": mic_ch,
            "variants": len(mic.get("variants") or []),
            "fallback_active": bool(mic.get("fallback_to_default")),
            "reason": "",
        },
        "available_mics": [
            {
                "name": str(d.get("name") or ""),
                "host": str(d.get("host") or ""),
                "rate": int(d.get("rate") or 0),
                "channels": int(d.get("channels") or 0),
                "index": int(d.get("index") or 0),
            }
            for d in (available_mics or [])
            if isinstance(d, dict) and d.get("name")
        ],
        "voice_settings": {
            "stt_provider": str(v_settings.get("stt_provider") or "auto"),
            "stt_language": str(v_settings.get("stt_language") or "auto"),
        },
        "voice_state": voice_state,
        "voice_worker": voice_worker,
        "dashboard_state": dashboard_state,
        "voice_health": voice_health,
        "voice_perf": voice_perf,
        "voice_latency": lat,
        "vision": vision_snap,
        "errors": errors_list,
        "command_history": cmd_hist_list,
        "mcp": mcp_h,
        "autonomy": _collect_autonomy_snapshot(pressure=pressure, pending_approvals=len(approvals), missions=missions_list),
        "approvals": [_enrich_approval_safe(a) for a in approvals],
        "cognitive": cognitive_snap,
        "gemini_handoff": _get_handoff_status_safe(),
        "supervisor": sup_snap,
        "resource_budget": budget_snap,
        "voice_diagnostics": vd_snap,
        "learning_queue": learning_queue_items[:12],
        "recent_failures": failures,
        "chat_history": chat_history,
        "episodes": episodes_rows,
        "calendar_upcoming": len(cal_today),
        "jobs": job_stats,
        "job_tracker_summary": job_daily_summary,
        "autoapply": autoapply_snap,
        "active_coding_project": coding_proj,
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
                "dry_run_steps": sum(1 for s in (m.get("steps") or []) if s.get("status") == "dry_run"),
                "verification_status": (
                    f"{sum(1 for s in (m.get('steps') or []) if s.get('status') == 'dry_run')}/{len(m.get('steps') or [])} dry-run"
                    if (
                        len(m.get("steps") or []) > 0
                        and sum(1 for s in (m.get("steps") or []) if s.get("status") == "dry_run") == len(m.get("steps") or [])
                    )
                    else f"{len(m.get('verification_evidence') or {})}/{len(m.get('steps') or [])} verified"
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


from .command_center_ui import COMMAND_CENTER_HTML as _HTML_TEMPLATE


def _scoped_killswitch(global_ks: KillSwitch, local_ks: KillSwitch) -> Any:
    """Read-only combined view so global emergency stop or per-mission cancel halts runs."""

    class _CombinedKillSwitch:
        @property
        def stopped(self) -> bool:
            return bool(global_ks.stopped or local_ks.stopped)

        @property
        def reason(self) -> str | None:
            return global_ks.reason if global_ks.stopped else local_ks.reason

        def trigger(self, reason: str) -> None:
            local_ks.trigger(reason)

        def reset(self) -> None:
            # Never clear global emergency stop implicitly from a mission resume.
            local_ks.reset()

    return _CombinedKillSwitch()


def create_dashboard_server(
    *,
    host: str = DEFAULT_DASHBOARD_HOST,
    port: int = DEFAULT_DASHBOARD_PORT,
    token: str | None = None,
    brain: AeroBrain | None = None,
    memory: MemoryStore | None = None,
    killswitch: KillSwitch | None = None,
    status_fn: Callable[[bool], dict[str, Any]] | None = None,
    replay_fn: Callable[[], dict[str, Any]] | None = None,
    unload_fn: Callable[[str], bool] | None = None,
    app_hooks: dict[str, Callable[..., Any]] | None = None,
    session_since_ts: float | None = None,
    status_cache: command_center.StatusCache | None = None,
) -> tuple[ThreadingHTTPServer, str, str]:
    """Create a loopback-only dashboard HTTP server; returns (server, url_with_token, token)."""
    bind_host = validate_loopback_host(host)
    session_token = token or secrets.token_urlsafe(24)
    br = brain or AeroBrain()
    mem = memory or MemoryStore()
    dash_ks = killswitch if killswitch is not None else KillSwitch()
    ks_lock = threading.Lock()
    mission_ks_map: dict[str, KillSwitch] = {}

    def _get_mission_ks(task_id: str) -> KillSwitch:
        with ks_lock:
            mks = mission_ks_map.get(task_id)
            if mks is None:
                mks = KillSwitch()
                mission_ks_map[task_id] = mks
            return mks

    get_status = status_fn or (
        lambda live_mcp=False, force=False: collect_dashboard_status(
            brain=br,
            memory=mem,
            live_mcp=live_mcp,
            force=force,
            session_since_ts=session_since_ts,
            status_cache=status_cache,
        )
    )
    active_cache = status_cache if status_cache is not None else _DEFAULT_STATUS_CACHE
    do_replay = replay_fn or (lambda: replay_traces(builtin_regression_traces()))
    do_unload = unload_fn or (lambda model: resources.unload_ollama(model=model))
    hooks = dict(app_hooks or {})

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, _fmt: str, *_args: Any) -> None:
            # Never log request URLs containing ?t=<token>.
            return

        def _sec_headers(self) -> None:
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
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
            if parsed.path == "/aero-logo.svg":
                if not self._check_host_and_token(require_token=False):
                    return
                if not _LOGO_SVG_PATH.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Logo asset missing."})
                    return
                body = _LOGO_SVG_PATH.read_bytes()
                self.send_response(HTTPStatus.OK)
                self._sec_headers()
                self.send_header("Content-Type", "image/svg+xml; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed.path == "/api/status":
                if not self._check_host_and_token(require_token=True):
                    return
                try:
                    qs = urllib.parse.parse_qs(parsed.query or "")
                    force = str((qs.get("force") or ["0"])[0]) in {"1", "true", "yes"}
                    if status_fn is not None:
                        snap = dict(get_status(False))
                    else:
                        snap = dict(get_status(False, force=force))
                    if "voice_status" in hooks:
                        from .status_contracts import classify_voice_worker_state

                        vs = hooks["voice_status"]()
                        snap["voice_state"] = vs
                        mic_prev = snap.get("mic") if isinstance(snap.get("mic"), dict) else {}
                        mic_ok_live: bool | None = bool(mic_prev.get("online")) if "online" in mic_prev else (None if not mic_prev.get("device") else ("offline" not in str(mic_prev.get("device") or "").lower()))
                        snap["voice_worker"] = classify_voice_worker_state(vs, mic_available=mic_ok_live)
                        snap["dashboard_state"] = "CONNECTED"
                        if isinstance(snap.get("voice_health"), dict):
                            live_mic = str(vs.get("active_mic") or "").strip()
                            live_eng = str(vs.get("wake_engine") or "").strip()
                            live_ws = str(vs.get("wake_state") or "").strip()
                            is_on = bool(vs.get("running") or vs.get("standby_running"))
                            snap["voice_health"] = {
                                **snap["voice_health"],
                                "standby_running": is_on,
                                "device": live_mic if (is_on and live_mic) else snap["voice_health"].get("device"),
                                "wake_engine": live_eng or snap["voice_health"].get("wake_engine"),
                                "audio_level_dbfs": vs.get("audio_level_dbfs") if isinstance(vs.get("audio_level_dbfs"), (int, float)) else snap["voice_health"].get("audio_level_dbfs"),
                                "state_label": str(vs.get("label") or snap["voice_health"].get("state_label") or ""),
                                "state_key": str(vs.get("state") or snap["voice_health"].get("state_key") or ""),
                                "wake_state": live_ws if (is_on and live_ws) else ("active_standby" if is_on else "stopped"),
                            }
                    self._send_json(HTTPStatus.OK, snap)
                except Exception as exc:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": f"Status failed: {type(exc).__name__}"})
                return
            if parsed.path == "/api/autoapply/status":
                if not self._check_host_and_token(require_token=True):
                    return
                from .auto_apply_engine import build_auto_apply_reports

                self._send_json(HTTPStatus.OK, build_auto_apply_reports(mem))
                return
            if parsed.path == "/api/autonomy/status":
                if not self._check_host_and_token(require_token=True):
                    return
                snap_p = resources.get_resource_snapshot(cache_ttl_s=3.0)
                pr = resources.assess_resource_pressure(snap_p)
                aprs = mem.list_approvals(status="pending", limit=25)
                self._send_json(HTTPStatus.OK, _collect_autonomy_snapshot(pressure=pr, pending_approvals=len(aprs)))
                return
            if not self._check_host_and_token(require_token=True):
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found."})

        def do_POST(self) -> None:
            if not self._check_host_and_token(require_token=True):
                return
            srv_port = int(self.server.server_address[1])
            for hdr_name in ("Origin", "Referer"):
                raw_orig = (self.headers.get(hdr_name) or "").strip()
                if raw_orig:
                    orig_p = urllib.parse.urlparse(raw_orig)
                    if orig_p.scheme not in {"http", "https"} or not is_valid_host_header(orig_p.netloc, srv_port):
                        self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": f"Invalid {hdr_name} header."})
                        return
            length = int(self.headers.get("Content-Length") or "0")
            ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if (length > 0 or ctype) and ctype != "application/json":
                self._send_json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"ok": False, "error": "Content-Type must be application/json."})
                return
            if length > _MAX_POST_BYTES:
                self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"ok": False, "error": "Body too large."})
                return
            raw_body = self.rfile.read(length) if length > 0 else b""
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/api/autoapply/policy":
                from .auto_apply_policy import save_auto_apply_policy

                try:
                    updates = json.loads(raw_body.decode("utf-8")) if raw_body else {}
                except Exception:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Invalid JSON body."})
                    return
                res = save_auto_apply_policy(updates)
                ok_p = bool(res.get("ok"))
                mem.log_audit(source="dashboard", action="autoapply_policy_save", target="global", permission="sensitive", ok=ok_p, verifier="result_ok", detail=str(res.get("policy_hash") or res.get("error") or ""))
                self._send_json(HTTPStatus.OK if ok_p else HTTPStatus.BAD_REQUEST, res)
                return
            if parsed.path in {"/api/autoapply/pause", "/api/autoapply/resume", "/api/autoapply/disable"}:
                from .auto_apply_policy import disable_auto_apply, set_auto_apply_paused

                if parsed.path.endswith("/disable"):
                    res = disable_auto_apply()
                    msg = "AutoApply disabled immediately."
                elif parsed.path.endswith("/pause"):
                    res = set_auto_apply_paused(True)
                    msg = "AutoApply paused."
                else:
                    res = set_auto_apply_paused(False)
                    msg = "AutoApply resumed."
                mem.log_audit(source="dashboard", action="autoapply_toggle", target=parsed.path.rsplit("/", 1)[-1], permission="reversible", ok=bool(res.get("ok")), verifier="result_ok", detail=msg)
                self._send_json(HTTPStatus.OK if res.get("ok") else HTTPStatus.INTERNAL_SERVER_ERROR, {**res, "message": msg})
                return
            if parsed.path == "/api/autoapply/run":
                from .auto_apply_engine import run_auto_apply_cycle

                try:
                    req_obj = json.loads(raw_body.decode("utf-8")) if raw_body else {}
                except Exception:
                    req_obj = {}
                dry = bool(req_obj.get("dry_run", True)) if isinstance(req_obj, dict) else True
                jobs = mem.list_discovered_jobs(limit=50)
                res = run_auto_apply_cycle(jobs, memory=mem, dry_run=dry)
                self._send_json(HTTPStatus.OK, res)
                return
            if parsed.path == "/api/replay":
                self._send_json(HTTPStatus.OK, do_replay())
                return
            if parsed.path == "/api/autonomy/mode":
                from .autonomy_modes import get_mode_manager, normalize_mode

                try:
                    req_m = json.loads(raw_body.decode("utf-8")) if raw_body else {}
                except Exception:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Invalid JSON body."})
                    return
                if not isinstance(req_m, dict):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Body must be a JSON object."})
                    return
                try:
                    norm_m = normalize_mode(str(req_m.get("mode") or ""))
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                    return
                scope = str(req_m.get("scope") or "session").strip().lower()
                if scope not in {"task", "session", "default"}:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Scope must be task, session, or default."})
                    return
                confirm_rel = bool(req_m.get("confirm_relaxed", False))
                mgr = get_mode_manager()
                res_m = mgr.set_mode(norm_m, scope=scope, actor="dashboard", reason="dashboard_mode_switch", confirm_relaxed=confirm_rel)
                if res_m.get("needs_confirmation"):
                    self._send_json(HTTPStatus.OK, {**res_m, "autonomy": mgr.snapshot()})
                    return
                ok_m = bool(res_m.get("ok"))
                mem.log_audit(source="dashboard", action="autonomy_mode_set", target=norm_m, permission="reversible", ok=ok_m, verifier="result_ok", detail=f"scope={scope}")
                self._send_json(HTTPStatus.OK if ok_m else HTTPStatus.INTERNAL_SERVER_ERROR, {**res_m, "autonomy": mgr.snapshot()})
                return
            if parsed.path == "/api/autonomy/guardrails":
                from .autonomy_modes import get_mode_manager

                try:
                    req_g = json.loads(raw_body.decode("utf-8")) if raw_body else {}
                except Exception:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Invalid JSON body."})
                    return
                if not isinstance(req_g, dict) or not isinstance(req_g.get("extra_confirm_prompts"), bool):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Boolean 'extra_confirm_prompts' required."})
                    return
                mgr = get_mode_manager()
                res_g = mgr.set_extra_confirm_prompts(bool(req_g["extra_confirm_prompts"]), actor="dashboard")
                mem.log_audit(source="dashboard", action="guardrails_extra_confirm", target="global", permission="reversible", ok=bool(res_g.get("ok")), verifier="result_ok", detail=f"extra_confirm={req_g['extra_confirm_prompts']}")
                self._send_json(HTTPStatus.OK if res_g.get("ok") else HTTPStatus.INTERNAL_SERVER_ERROR, {**res_g, "autonomy": mgr.snapshot()})
                return
            if parsed.path == "/api/handoff/cancel":
                from .gemini_handoff import get_shared_gemini_handoff

                self._send_json(HTTPStatus.OK, get_shared_gemini_handoff().cancel())
                return
            if parsed.path == "/api/handoff/edit":
                try:
                    req_h = json.loads(raw_body.decode("utf-8")) if raw_body else {}
                except Exception:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Invalid JSON body."})
                    return
                from .gemini_handoff import get_shared_gemini_handoff

                out_h = get_shared_gemini_handoff().edit_prompt(str((req_h or {}).get("prompt") or ""))
                self._send_json(HTTPStatus.OK if out_h.get("ok") else HTTPStatus.CONFLICT, out_h)
                return
            if parsed.path == "/api/approvals/approve-safe":
                from .autonomy_modes import ActionRiskClass, enrich_approval_item

                try:
                    req_b = json.loads(raw_body.decode("utf-8")) if raw_body else {}
                except Exception:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Invalid JSON body."})
                    return
                ids = req_b.get("ids") if isinstance(req_b, dict) else None
                if not isinstance(ids, list) or not ids:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Non-empty 'ids' list required."})
                    return
                approved_ids: list[str] = []
                rejected_ids: list[dict[str, str]] = []
                for raw_id in ids[:25]:
                    aid_b = str(raw_id or "").strip()
                    ex_b = mem.get_approval(aid_b)
                    if not ex_b:
                        rejected_ids.append({"id": aid_b, "reason": "not_found_or_expired"})
                        continue
                    enr = enrich_approval_item(ex_b)
                    if not enr.get("safe_batch_eligible") or enr.get("risk_class") not in {ActionRiskClass.READ_ONLY.value, ActionRiskClass.LOW_RISK.value}:
                        rejected_ids.append({"id": aid_b, "reason": f"not_safe_batch ({enr.get('risk_class')})"})
                        continue
                    ok_c, _it, msg_c = mem.claim_approval(aid_b, "approved")
                    if ok_c:
                        approved_ids.append(aid_b)
                    else:
                        rejected_ids.append({"id": aid_b, "reason": msg_c})
                self._send_json(HTTPStatus.OK, {"ok": True, "approved": approved_ids, "rejected": rejected_ids, "message": f"Approved {len(approved_ids)} safe step(s); skipped {len(rejected_ids)} gated/expired."})
                return
            m_edit = re.match(r"^/api/approvals/([A-Za-z0-9._-]{1,64})/edit$", parsed.path)
            if m_edit:
                aid_e = m_edit.group(1)
                try:
                    req_e = json.loads(raw_body.decode("utf-8")) if raw_body else {}
                except Exception:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Invalid JSON body."})
                    return
                new_payload = req_e.get("action") if isinstance(req_e, dict) else None
                if not isinstance(new_payload, dict) or intent_from_action_dict(new_payload) is None:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Edited action payload is disallowed or invalid."})
                    return
                ok_e, upd_item, msg_e = mem.update_approval_action(aid_e, new_payload, summary=str(req_e.get("summary") or ""))
                if not ok_e or upd_item is None:
                    self._send_json(HTTPStatus.CONFLICT, {"ok": False, "error": msg_e})
                    return
                self._send_json(HTTPStatus.OK, {"ok": True, "approval": _enrich_approval_safe(upd_item), "message": "Action updated. Fresh approval is still required before execution."})
                return
            if parsed.path == "/api/ollama/unload":
                model = br.load_config().get("ollama_model", resources.DEFAULT_OLLAMA_MODEL)
                ok = bool(do_unload(model))
                self._send_json(HTTPStatus.OK, {"ok": ok, "model": model})
                return
            if parsed.path == "/api/mcp/probe":
                self._send_json(HTTPStatus.OK, health_ptt.check_mcp_health(live_probe=True, timeout_s=15.0))
                return
            if parsed.path in {"/api/voice/start", "/api/voice/stop", "/api/bar/open", "/api/app/shutdown"}:
                hook_key = {
                    "/api/voice/start": "voice_start",
                    "/api/voice/stop": "voice_stop",
                    "/api/bar/open": "open_bar",
                    "/api/app/shutdown": "shutdown",
                }[parsed.path]
                fn = hooks.get(hook_key)
                if fn is None:
                    self._send_json(HTTPStatus.NOT_IMPLEMENTED, {"ok": False, "error": "Available in Aero Desktop App mode."})
                    return
                res_h = fn()
                self._send_json(HTTPStatus.OK if res_h.get("ok", True) else HTTPStatus.INTERNAL_SERVER_ERROR, res_h)
                return
            if parsed.path == "/api/voice/config":
                try:
                    req_vc = json.loads(raw_body.decode("utf-8")) if raw_body else {}
                except Exception:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Invalid JSON body."})
                    return
                if not isinstance(req_vc, dict):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Body must be a JSON object."})
                    return
                from .runner_stt import VALID_STT_LANGUAGES, VALID_STT_PROVIDERS, save_voice_settings

                changed: list[str] = []
                restart_required = False
                if "device" in req_vc:
                    raw_dev = req_vc.get("device")
                    if not isinstance(raw_dev, str) or len(raw_dev) > 160:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Invalid microphone selector."})
                        return
                    dev_sel = " ".join(raw_dev.split()).strip()
                    if dev_sel.lower() in {"", "default", "system", "auto", "reset"}:
                        target_dev = ""
                    else:
                        command_center.rescan_audio_devices_readonly()
                        listed_names = {str(d.get("name") or "").strip().lower() for d in mic_config.list_input_devices()}
                        cur_req = mic_config.load_preferred_mic().strip().lower()
                        if dev_sel.lower() not in listed_names and dev_sel.lower() != cur_req:
                            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"Unknown microphone device '{dev_sel}'."})
                            return
                        target_dev = dev_sel
                    prev_dev = mic_config.load_preferred_mic().strip()
                    mic_config.save_preferred_mic(target_dev)
                    active_cache.invalidate("mic_info", "mic_devices", "mic_channels")
                    if target_dev != prev_dev:
                        restart_required = True
                    changed.append(f"mic={target_dev or 'default'}")
                stt_updates: dict[str, str] = {}
                if "stt_provider" in req_vc:
                    sp = str(req_vc.get("stt_provider") or "").strip().lower()
                    if sp not in VALID_STT_PROVIDERS:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"Invalid stt_provider '{sp}'."})
                        return
                    stt_updates["stt_provider"] = sp
                    changed.append(f"stt_provider={sp}")
                if "stt_language" in req_vc:
                    sl = str(req_vc.get("stt_language") or "").strip().lower()
                    if sl not in VALID_STT_LANGUAGES:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"Invalid stt_language '{sl}'."})
                        return
                    stt_updates["stt_language"] = sl
                    changed.append(f"stt_language={sl}")
                if stt_updates:
                    save_voice_settings(stt_updates)
                if not changed:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "No valid voice config fields supplied."})
                    return
                mem.log_audit(
                    source="dashboard",
                    action="voice_config_save",
                    target="voice",
                    permission="reversible",
                    ok=True,
                    verifier="result_ok",
                    detail=", ".join(changed),
                )
                msg = f"Saved ({', '.join(changed)})."
                if restart_required:
                    msg += " Stop & Start Standby to switch active microphone."
                self._send_json(HTTPStatus.OK, {"ok": True, "restart_required": restart_required, "changed": changed, "message": msg})
                return
            if parsed.path == "/api/brain/keys":
                from .brain import save_env_key

                try:
                    req_k = json.loads(raw_body.decode("utf-8")) if raw_body else {}
                except Exception:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Invalid JSON body."})
                    return
                if not isinstance(req_k, dict):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Body must be a JSON object."})
                    return
                prov_k = str(req_k.get("provider") or "").strip().lower()
                if prov_k not in {"groq", "gemini", "openrouter", "openai"}:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Provider must be groq, gemini, openrouter, or openai."})
                    return
                api_key_val = str(req_k.get("api_key") or "")
                try:
                    var_name, _dst = save_env_key(
                        prov_k,
                        api_key_val,
                        env_path=br.env_path,
                        environ=br.environ,
                        allow_custom=False,
                    )
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": scrub_secrets(str(exc))[:180]})
                    return
                except Exception as exc:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": f"Failed to save key ({type(exc).__name__})."})
                    return
                br.clear_all_cooldowns()
                mem.log_audit(
                    source="dashboard",
                    action="brain_key_save",
                    target=prov_k,
                    permission="sensitive",
                    ok=True,
                    verifier="result_ok",
                    detail=f"var={var_name}",
                )
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "provider": prov_k,
                        "configured": True,
                        "message": f"Connected {prov_k.title()} API key (saved locally to .env; never shown again).",
                    },
                )
                return
            if parsed.path == "/api/brain/keys/remove":
                from .brain import remove_env_key

                try:
                    req_kr = json.loads(raw_body.decode("utf-8")) if raw_body else {}
                except Exception:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Invalid JSON body."})
                    return
                if not isinstance(req_kr, dict):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Body must be a JSON object."})
                    return
                prov_kr = str(req_kr.get("provider") or "").strip().lower()
                if prov_kr not in {"groq", "gemini", "openrouter", "openai"}:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Provider must be groq, gemini, openrouter, or openai."})
                    return
                try:
                    removed, var_name = remove_env_key(prov_kr, env_path=br.env_path, environ=br.environ)
                except Exception as exc:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": f"Failed to remove key ({type(exc).__name__})."})
                    return
                mem.log_audit(
                    source="dashboard",
                    action="brain_key_remove",
                    target=prov_kr,
                    permission="sensitive",
                    ok=True,
                    verifier="result_ok",
                    detail=f"var={var_name} removed={removed}",
                )
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "provider": prov_kr,
                        "removed": bool(removed),
                        "message": (
                            f"Removed {prov_kr.title()} API key from .env."
                            if removed
                            else f"No saved {prov_kr.title()} API key found."
                        ),
                    },
                )
                return
            if parsed.path == "/api/brain/cooldowns/clear":
                cleared = br.clear_all_cooldowns()
                mem.log_audit(
                    source="dashboard",
                    action="brain_cooldowns_clear",
                    target="brain",
                    permission="reversible",
                    ok=True,
                    verifier="result_ok",
                    detail=f"cleared={cleared}",
                )
                self._send_json(HTTPStatus.OK, {"ok": True, "cleared": cleared, "message": f"Cleared {cleared} active cooldown entries."})
                return
            if parsed.path == "/api/brain/config":
                from .brain import VALID_MODES

                try:
                    req_br = json.loads(raw_body.decode("utf-8")) if raw_body else {}
                except Exception:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Invalid JSON body."})
                    return
                if not isinstance(req_br, dict):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Body must be a JSON object."})
                    return
                cur_cfg = br.load_config()
                changed_br: list[str] = []
                if "mode" in req_br:
                    m_val = str(req_br.get("mode") or "").strip().lower()
                    if m_val not in VALID_MODES:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"Invalid mode '{m_val}'."})
                        return
                    cur_cfg["mode"] = m_val
                    if m_val in {"gemini", "openrouter", "groq", "openai"}:
                        cur_cfg["cloud_first"] = m_val
                    changed_br.append(f"mode={m_val}")
                _model_id_re = re.compile(r"^[A-Za-z0-9._:/-]{1,100}$")
                for field_key in ("groq_model", "gemini_model", "openrouter_model", "openai_model", "ollama_model"):
                    if field_key in req_br and req_br.get(field_key) is not None:
                        mv = str(req_br.get(field_key) or "").strip()
                        if not mv:
                            continue
                        if not _model_id_re.match(mv):
                            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"Invalid model ID for {field_key}."})
                            return
                        cur_cfg[field_key] = mv
                        changed_br.append(f"{field_key}={mv}")
                if not changed_br:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "No valid AI config fields supplied."})
                    return
                br.save_config(cur_cfg)
                mem.log_audit(
                    source="dashboard",
                    action="brain_config_save",
                    target="brain",
                    permission="reversible",
                    ok=True,
                    verifier="result_ok",
                    detail=", ".join(changed_br)[:140],
                )
                self._send_json(HTTPStatus.OK, {"ok": True, "changed": changed_br, "message": f"Saved AI settings ({', '.join(changed_br)})."})
                return
            if parsed.path == "/api/command":
                try:
                    req_cmd = json.loads(raw_body.decode("utf-8")) if raw_body else {}
                except Exception:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Invalid JSON body."})
                    return
                if not isinstance(req_cmd, dict):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Body must be a JSON object."})
                    return
                fn_cmd = hooks.get("run_command")
                if fn_cmd is None:
                    cmd_str = str(req_cmd.get("command") or "").strip()
                    if not cmd_str:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Missing command."})
                        return
                    from .router import IntentRouter

                    its = IntentRouter(memory=mem).route(cmd_str)
                    plan = "; ".join(f"{i.kind}({i.target})" for i in its) if its else "No matching intent."
                    self._send_json(HTTPStatus.OK, {"ok": bool(its), "dry_run": True, "plan": plan, "message": f"Preview: {plan}"})
                    return
                res_c = fn_cmd(req_cmd)
                self._send_json(HTTPStatus.OK, res_c)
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
                try:
                    req_ap = json.loads(raw_body.decode("utf-8")) if raw_body else {}
                except Exception:
                    req_ap = {}
                if dec == "approved":
                    exp_sha = str((req_ap or {}).get("expected_sha256") or "").strip().lower() if isinstance(req_ap, dict) else ""
                    if exp_sha:
                        from .autonomy_modes import compute_approval_action_hash

                        actual_sha = compute_approval_action_hash(raw_act if isinstance(raw_act, dict) else {})
                        if not hmac.compare_digest(exp_sha, actual_sha):
                            self._send_json(HTTPStatus.CONFLICT, {"ok": False, "error": "Approval payload was modified (hash mismatch). Refresh and review again."})
                            return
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
            if parsed.path.startswith("/api/learning/"):
                parts_l = [p for p in parsed.path.split("/") if p]
                if len(parts_l) == 4 and parts_l[3] in {"approve", "reject", "defer", "edit", "evaluate"}:
                    lid = parts_l[2].strip().upper()
                    verb_l = parts_l[3]
                    if not re.match(r"^(?:AL|PT|FL|PR|FB)-\d{1,8}$", lid):
                        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Invalid learning item ID."})
                        return
                    from .learning import LearningEngine

                    l_eng = LearningEngine(mem)
                    if verb_l == "approve":
                        l_res = l_eng.approve_item(lid, actor="dashboard")
                    elif verb_l == "reject":
                        l_res = l_eng.reject_item(lid, actor="dashboard")
                    elif verb_l == "defer":
                        l_res = l_eng.defer_item(lid, actor="dashboard")
                    elif verb_l == "edit":
                        try:
                            eb = json.loads(raw_body.decode("utf-8")) if raw_body else {}
                        except Exception:
                            eb = {}
                        new_tgt = str((eb or {}).get("target_command") or "").strip()
                        l_res = l_eng.edit_alias_item(lid, new_tgt, actor="dashboard")
                    else:
                        from .cognitive.learning_eval import evaluate_alias_proposal
                        from .router import IntentRouter

                        row_hit = next((x for x in l_eng.list_corrections(limit=200) if x.get("item_id") == lid), None)
                        if row_hit is None:
                            l_res = {"ok": False, "error": f"Evaluation currently supports alias proposals (AL-N); '{lid}' not found."}
                        else:
                            l_res = evaluate_alias_proposal(
                                str(row_hit.get("source_phrase") or ""),
                                str(row_hit.get("target_command") or ""),
                                router=IntentRouter(memory=mem),
                            )
                    self._send_json(HTTPStatus.OK if l_res.get("ok") else HTTPStatus.CONFLICT, l_res)
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Unknown learning endpoint."})
                return
            mm = _MISSION_PATH_RE.match(parsed.path)
            if mm:
                tid, verb = mm.group(1), mm.group(2)
                from .mission_engine import MissionEngine

                eng = MissionEngine(memory=mem, brain=br)
                mks = _get_mission_ks(tid)
                run_ks = _scoped_killswitch(dash_ks, mks)
                try:
                    if verb == "pause":
                        mks.trigger(f"dashboard pause {tid}")
                        res = eng.pause(tid)
                    elif verb == "cancel":
                        mks.trigger(f"dashboard cancel {tid}")
                        res = eng.cancel(tid)
                    elif verb == "approve":
                        if dash_ks.stopped:
                            self._send_json(HTTPStatus.CONFLICT, {"ok": False, "error": "Dashboard killswitch active; cannot approve/run mission."})
                            return
                        mks.reset()
                        res = eng.approve_step(tid, killswitch=run_ks)
                    else:
                        if dash_ks.stopped:
                            self._send_json(HTTPStatus.CONFLICT, {"ok": False, "error": "Dashboard killswitch active; cannot resume mission."})
                            return
                        mks.reset()
                        res = eng.run_mission(tid, killswitch=run_ks)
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
