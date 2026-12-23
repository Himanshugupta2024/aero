"""Unified read-only Mission Trace, Run-Log filtering, JSONL rotation & replay export.

Reuses existing `TaskStateStore`, `runs/mission_telemetry.jsonl`, `redaction`,
and `permission_policy`. Zero duplicate tables and zero LLM calls.
"""

from __future__ import annotations

import json
import os
from collections import deque
from pathlib import Path
from typing import Any

from .brain import scrub_secrets
from .permission_policy import is_protected_path
from .redaction import redact_text

_MAX_TAIL_LINES = 5000
_DEFAULT_MAX_LOG_BYTES = 5_000_000
_DEFAULT_KEEP_BACKUPS = 3


def _scrub_any(val: Any, secrets: tuple[str, ...] | list[str] = ()) -> Any:
    from .redaction import redact_obj

    secs = tuple(secrets or ())
    if isinstance(val, str):
        return scrub_secrets(redact_text(val, extra_secrets=secs, max_chars=240), list(secs))
    if isinstance(val, dict):
        items = list(val.items())[:24]
        red = redact_obj(dict(items), extra_secrets=secs)
        return {str(k): _scrub_any(v, secs) for k, v in red.items()}
    if isinstance(val, list):
        return [_scrub_any(x, secs) for x in val[:24]]
    return val


def _read_jsonl_tail(
    path: Path | None,
    *,
    max_lines: int = _MAX_TAIL_LINES,
) -> tuple[list[dict[str, Any]], int, bool]:
    """Return (parsed_records, skipped_corrupt_lines, file_missing)."""
    if path is None or not Path(path).is_file():
        return [], 0, True
    dq: deque[str] = deque(maxlen=max(1, int(max_lines)))
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        for ln in fh:
            s = ln.strip()
            if s:
                dq.append(s)
    records: list[dict[str, Any]] = []
    skipped = 0
    for s in dq:
        try:
            obj = json.loads(s)
        except Exception:
            skipped += 1
            continue
        if isinstance(obj, dict):
            records.append(obj)
        else:
            skipped += 1
    return records, skipped, False


def _is_error_event(rec: dict[str, Any]) -> bool:
    if str(rec.get("error_cat") or "").strip():
        return True
    extra = rec.get("extra") if isinstance(rec.get("extra"), dict) else {}
    sc = extra.get("status_code")
    if isinstance(sc, int) and sc >= 400:
        return True
    if str(rec.get("status") or "").lower() in {"failed", "error", "blocked", "unknown"}:
        return True
    return False


def _event_elapsed_ms(rec: dict[str, Any]) -> float | None:
    clocks = rec.get("clocks") if isinstance(rec.get("clocks"), dict) else {}
    total_ms = clocks.get("total")
    if isinstance(total_ms, (int, float)) and not isinstance(total_ms, bool) and total_ms >= 0:
        return round(float(total_ms), 2)
    # Real ActionTiming.to_dict() emits raw marks at top level; legacy fixtures nest them in clocks.
    pairs = (
        ("request_t", "feedback_t"),
        ("request_t", "line_done_t"),
        ("frame_t", "feedback_t"),
        ("frame_t", "dispatched_t"),
    )
    for src in (rec, clocks):
        for k_start, k_end in pairs:
            a = src.get(k_start)
            b = src.get(k_end)
            if (
                isinstance(a, (int, float)) and not isinstance(a, bool)
                and isinstance(b, (int, float)) and not isinstance(b, bool)
                and b >= a
            ):
                return round((float(b) - float(a)) * 1000.0, 2)
    return None


def filter_run_log(
    path: Path | None,
    *,
    mission_id: str = "",
    role: str = "",
    errors_only: bool = False,
    limit: int = 50,
    secrets: tuple[str, ...] | list[str] = (),
) -> dict[str, Any]:
    """Filter a JSONL run/telemetry log by mission_id, role, and error status (secret-scrubbed)."""
    records, skipped, missing = _read_jsonl_tail(path)
    if missing:
        return {
            "ok": False,
            "path": str(path or ""),
            "events": [],
            "lines": [],
            "matched": 0,
            "skipped_lines": 0,
            "missing": True,
        }
    mid_q = str(mission_id or "").strip().lower()
    role_q = str(role or "").strip().lower()
    matched: list[dict[str, Any]] = []
    for rec in records:
        if mid_q and str(rec.get("task_id") or "").strip().lower() != mid_q:
            continue
        if role_q and str(rec.get("role") or "").strip().lower() != role_q:
            continue
        if errors_only and not _is_error_event(rec):
            continue
        matched.append(_scrub_any(rec, secrets))
    lim = max(1, min(500, int(limit)))
    tail = matched[-lim:]
    lines = [json.dumps(ev, ensure_ascii=False, separators=(",", ":")) for ev in tail]
    return {
        "ok": True,
        "path": str(path),
        "events": tail,
        "lines": lines,
        "matched": len(matched),
        "skipped_lines": skipped,
        "missing": False,
    }


def build_mission_trace(
    task_id: str,
    *,
    store: Any,
    telemetry_path: Path | None = None,
    artifact_store: Any = None,
    role_filter: str = "",
    errors_only: bool = False,
    secrets: tuple[str, ...] | list[str] = (),
) -> dict[str, Any] | None:
    """Merge TaskStateStore mission rows with mission_telemetry.jsonl into a chronological trace."""
    tid = str(task_id or "").strip()
    if not tid:
        rows = store.list_missions(limit=1)
        mission = rows[0] if rows else None
    else:
        mission = store.load_mission(tid, artifact_store=artifact_store)
    if mission is None:
        return None
    real_tid = str(mission.get("task_id") or "")

    records, skipped, missing = _read_jsonl_tail(telemetry_path)
    role_q = str(role_filter or "").strip().lower()
    mission_events: list[dict[str, Any]] = []
    by_step: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        if str(rec.get("task_id") or "").strip() != real_tid:
            continue
        r_val = str(rec.get("role") or "").strip().lower()
        if role_q and r_val != role_q:
            continue
        is_err = _is_error_event(rec)
        if errors_only and not is_err:
            continue
        clean_ev = {
            "index": rec.get("index"),
            "turn": rec.get("turn"),
            "step_id": str(rec.get("step_id") or ""),
            "role": r_val,
            "command": _scrub_any(str(rec.get("command") or ""), secrets),
            "provider": str(rec.get("provider") or ""),
            "model": str(rec.get("model") or ""),
            "error_cat": str(rec.get("error_cat") or ""),
            "is_error": is_err,
            "elapsed_ms": _event_elapsed_ms(rec),
            "extra": _scrub_any(rec.get("extra") if isinstance(rec.get("extra"), dict) else {}, secrets),
        }
        mission_events.append(clean_ev)
        by_step.setdefault(clean_ev["step_id"], []).append(clean_ev)

    approvals_by_step: dict[str, list[dict[str, Any]]] = {}
    for ap in list(mission.get("approvals") or []):
        approvals_by_step.setdefault(str(ap.get("step_id") or ""), []).append(_scrub_any(ap, secrets))

    role_counts: dict[str, int] = {}
    error_count = 0
    for ev in mission_events:
        role_counts[ev["role"]] = role_counts.get(ev["role"], 0) + 1
        if ev["is_error"]:
            error_count += 1

    steps_out: list[dict[str, Any]] = []
    for s in list(mission.get("steps") or []):
        sid = str(s.get("step_id") or "")
        evs = by_step.get(sid, [])
        if (role_q or errors_only) and not evs:
            if errors_only and str(s.get("status") or "").lower() not in {"failed", "error", "abandoned", "unknown"}:
                continue
            if role_q:
                continue
        decide_evs = [e for e in evs if e["role"] == "decide"]
        brain_evs = [e for e in evs if e["role"] == "brain"]
        motor_evs = [e for e in evs if e["role"] == "motor"]
        verify_evs = [e for e in evs if e["role"] == "verify"]
        ver_raw = s.get("verification") if isinstance(s.get("verification"), dict) else {}
        steps_out.append({
            "step_id": sid,
            "seq": int(s.get("seq") or 0),
            "title": _scrub_any(str(s.get("title") or ""), secrets),
            "skill": str(s.get("skill") or ""),
            "permission_tier": str(s.get("permission_tier") or ""),
            "status": str(s.get("status") or ""),
            "attempts": int(s.get("attempts") or 0),
            "error": _scrub_any(str(s.get("error") or ""), secrets),
            "decide": decide_evs,
            "brain": brain_evs,
            "execution": motor_evs,
            "verify_events": verify_evs,
            "verification": _scrub_any(ver_raw, secrets),
            "approvals": approvals_by_step.get(sid, []),
        })

    # Include mission-level events whose step_id wasn't attached to a step row (e.g. planner/plan).
    known_sids = {str(s.get("step_id") or "") for s in list(mission.get("steps") or [])}
    planner_events = [e for e in mission_events if e["step_id"] not in known_sids]

    return {
        "mission": {
            "task_id": real_tid,
            "goal": _scrub_any(str(mission.get("goal") or ""), secrets),
            "status": str(mission.get("status") or ""),
            "mode": str(mission.get("mode") or "dag"),
            "elapsed_ms": int(mission.get("elapsed_ms") or 0),
            "failure_kind": str(mission.get("failure_kind") or ""),
            "error": _scrub_any(str(mission.get("error") or ""), secrets),
        },
        "telemetry_missing": missing,
        "telemetry_path": str(telemetry_path or ""),
        "skipped_lines": skipped,
        "planner_events": planner_events,
        "steps": steps_out,
        "checkpoints": _scrub_any(list(mission.get("checkpoints") or []), secrets),
        "summary_metrics": {
            "total_steps": len(list(mission.get("steps") or [])),
            "shown_steps": len(steps_out),
            "total_events": len(mission_events),
            "error_events": error_count,
            "roles": role_counts,
        },
    }


def format_mission_trace(trace: dict[str, Any]) -> str:
    """Compact human-readable timeline merging plan, decide, brain, exec, and verify."""
    m = trace["mission"]
    sm = trace["summary_metrics"]
    lines = [
        f"Mission Trace: {m['task_id']} [{m['status']}] mode={m['mode']} elapsed={m['elapsed_ms']}ms",
        f"Goal: {m['goal']}",
        f"Telemetry: events={sm['total_events']} errors={sm['error_events']} skipped={trace['skipped_lines']}"
        + (" (telemetry file missing — showing SQLite steps only)" if trace["telemetry_missing"] else ""),
    ]
    if m.get("error"):
        lines.append(f"Error: {m['error']}")

    if trace["planner_events"]:
        lines.append("\n[Planner / Mission Events]")
        for ev in trace["planner_events"]:
            prov = f"{ev['provider']}:{ev['model']}" if ev["model"] else (ev["provider"] or "-")
            ms = f"{ev['elapsed_ms']:.1f}ms" if ev["elapsed_ms"] is not None else "-"
            err = f" err={ev['error_cat']}" if ev["error_cat"] else ""
            lines.append(f"  {ev['step_id'] or '-'} [{ev['role']}] {ev['command']} | {prov} | {ms}{err}")

    lines.append("\n[Steps]")
    if not trace["steps"]:
        lines.append("  (no matching steps)")
    for s in trace["steps"]:
        lines.append(f"  {s['step_id']} [{s['status']}] {s['skill']} (tier={s['permission_tier']}, attempts={s['attempts']})")
        for dv in s["decide"]:
            ex = dv.get("extra") or {}
            tier_tag = f"/{ex['tier']}" if ex.get("tier") else ""
            lines.append(
                f"    decide : risky={ex.get('risky')} level={ex.get('level') or '-'} reason={ex.get('reason_code') or '-'}{tier_tag}"
            )
        for bv in s["brain"]:
            prov = f"{bv['provider']}:{bv['model']}" if bv["model"] else (bv["provider"] or "-")
            ms = f"{bv['elapsed_ms']:.1f}ms" if bv["elapsed_ms"] is not None else "-"
            err = f" err={bv['error_cat']}" if bv["error_cat"] else ""
            lines.append(f"    brain  : {prov} ({ms}){err}")
        for ap in s["approvals"]:
            lines.append(f"    approve: {ap.get('decision') or ap.get('status') or '-'} ({ap.get('reason') or ''})")
        ver = s.get("verification") or {}
        if ver:
            v_ok = ver.get("ok")
            v_tag = "ok" if v_ok is True else ("fail" if v_ok is False else str(ver.get("verdict") or "unknown"))
            v_note = str(ver.get("reason") or ver.get("evidence") or "")[:100]
            lines.append(f"    verify : {v_tag} {v_note}".rstrip())
        if s.get("error"):
            lines.append(f"    error  : {s['error']}")
    return "\n".join(lines)


def rotate_jsonl_if_needed(
    path: Path,
    *,
    max_bytes: int = _DEFAULT_MAX_LOG_BYTES,
    keep_backups: int = _DEFAULT_KEEP_BACKUPS,
) -> dict[str, Any]:
    """Rotate JSONL file when it exceeds max_bytes, keeping at most keep_backups archives."""
    p = Path(path)
    if not p.is_file():
        return {"rotated": False, "reason": "missing", "path": str(p)}
    size = p.stat().st_size
    limit = max(1024, int(max_bytes))
    keep = max(1, min(10, int(keep_backups)))
    if size < limit:
        return {"rotated": False, "size_bytes": size, "max_bytes": limit, "path": str(p)}
    # Drop oldest backup, shift .N-1 -> .N, move active -> .1
    oldest = p.with_suffix(f"{p.suffix}.{keep}")
    if oldest.exists():
        oldest.unlink()
    for idx in range(keep - 1, 0, -1):
        src = p.with_suffix(f"{p.suffix}.{idx}")
        dst = p.with_suffix(f"{p.suffix}.{idx + 1}")
        if src.exists():
            os.replace(src, dst)
    first_bak = p.with_suffix(f"{p.suffix}.1")
    os.replace(p, first_bak)
    return {"rotated": True, "size_bytes": size, "backup": str(first_bak), "path": str(p)}


def export_mission_replay_fixture(
    task_id: str,
    out_path: Path,
    *,
    store: Any,
    telemetry_path: Path | None = None,
    secrets: tuple[str, ...] | list[str] = (),
) -> dict[str, Any]:
    """Export a secret-scrubbed, zero-side-effect replay fixture JSON from a mission."""
    dst = Path(out_path).expanduser()
    blocked, why = is_protected_path(dst)
    if blocked:
        return {"ok": False, "error": f"Refused protected output path: {why}"}
    trace = build_mission_trace(task_id, store=store, telemetry_path=telemetry_path, secrets=secrets)
    if trace is None:
        return {"ok": False, "error": f"Mission '{task_id or 'latest'}' not found."}
    fixture = {
        "schema": "aero_replay_fixture_v1",
        "mode": "offline_replay_reference",
        "side_effects_allowed": False,
        "mission": trace["mission"],
        "steps": [
            {
                "step_id": s["step_id"],
                "skill": s["skill"],
                "permission_tier": s["permission_tier"],
                "status": s["status"],
                "error": s["error"],
                "decide": s["decide"],
                "verification": s["verification"],
            }
            for s in trace["steps"]
        ],
        "summary_metrics": trace["summary_metrics"],
    }
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(fixture, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"ok": True, "path": str(dst), "task_id": trace["mission"]["task_id"], "steps": len(fixture["steps"])}
