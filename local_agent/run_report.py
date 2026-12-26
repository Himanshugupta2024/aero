"""Read-only deterministic run/morning report builder from Aero's SQLite mission ledger.

Mirrors Debt Crew's factual reporter discipline (zero LLM, zero network calls):
- Uses only actual SQLite counts rendered as digits (no invented stats).
- Surfaces every rejected reason code, every abandoned/UNKNOWN item, and every
  waiting_approval ("needs you") item.
- Scrubs error details and skips corrupt legacy JSON rows gracefully.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

from .audit import scrub_audit_detail


def _safe_loads(raw: Any, default: Any, corrupt_counter: list[int]) -> Any:
    if raw is None or raw == "":
        return default
    if isinstance(raw, (dict, list)):
        return raw
    try:
        return json.loads(str(raw))
    except Exception:
        corrupt_counter[0] += 1
        return default


def build_run_report(
    db_path_or_store: Path | str | Any,
    *,
    since_ts: float | None = None,
    task_id: str = "",
    limit: int = 100,
) -> dict[str, Any]:
    """Read missions + mission_steps (read-only) and return factual digest counters."""
    db_path = Path(db_path_or_store.path) if hasattr(db_path_or_store, "path") else Path(db_path_or_store)
    now_ts = time.time()
    eff_since = (now_ts - 86400.0) if (since_ts is None and not task_id) else (float(since_ts) if since_ts is not None else 0.0)
    cap = max(1, min(500, int(limit or 100)))

    facts: dict[str, Any] = {
        "generated_ts": round(now_ts, 3),
        "since_ts": round(eff_since, 3),
        "runs": 0,
        "runs_by_status": {},
        "verified_steps": 0,
        "rejected_steps": 0,
        "rejected_by_reason": {},
        "repair_rescues": 0,
        "abandoned_unknown": [],
        "needs_you_items": [],
        "resumed_or_checkpointed": 0,
        "diff_files_total": 0,
        "diff_lines_total": 0,
        "corrupt_rows": 0,
        "missions": [],
    }
    if not db_path.is_file():
        return facts

    corrupt = [0]
    conn: sqlite3.Connection | None = None
    try:
        # Read-only URI mode ensures report generation never mutates the ledger.
        uri = f"file:{db_path.as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        tables = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if "missions" not in tables or "mission_steps" not in tables:
            return facts

        if task_id:
            m_rows = conn.execute("SELECT * FROM missions WHERE task_id = ? LIMIT ?", (str(task_id), cap)).fetchall()
        else:
            m_rows = conn.execute(
                "SELECT * FROM missions WHERE updated_ts >= ? ORDER BY updated_ts DESC LIMIT ?",
                (eff_since, cap),
            ).fetchall()

        status_counts: dict[str, int] = {}
        reason_counts: dict[str, int] = {}

        for m in m_rows:
            tid = str(m["task_id"])
            m_status = str(m["status"] or "UNKNOWN").upper()
            status_counts[m_status] = status_counts.get(m_status, 0) + 1
            facts["runs"] += 1
            checkpoints = _safe_loads(m["checkpoints_json"], [], corrupt)
            if isinstance(checkpoints, list) and checkpoints:
                facts["resumed_or_checkpointed"] += 1

            s_rows = conn.execute(
                "SELECT step_id, title, skill, status, attempts, output_json, verification_json, error FROM mission_steps WHERE task_id = ? ORDER BY seq ASC",
                (tid,),
            ).fetchall()

            m_verified = 0
            m_failed = 0
            m_abandoned = 0
            for sr in s_rows:
                sid = str(sr["step_id"])
                st_status = str(sr["status"] or "").lower()
                ver = _safe_loads(sr["verification_json"], {}, corrupt)
                ev = ver.get("evidence") if isinstance(ver, dict) and isinstance(ver.get("evidence"), dict) else {}
                out = _safe_loads(sr["output_json"], {}, corrupt)
                if not isinstance(out, dict):
                    out = {}
                err_txt = scrub_audit_detail(str(sr["error"] or (ver.get("reason") if isinstance(ver, dict) else "") or ""), max_chars=200)

                if ev.get("changed_files"):
                    try:
                        facts["diff_files_total"] += int(ev["changed_files"])
                    except (TypeError, ValueError):
                        pass
                if ev.get("total_lines"):
                    try:
                        facts["diff_lines_total"] += int(ev["total_lines"])
                    except (TypeError, ValueError):
                        pass
                if ev.get("repair_rescued") is True:
                    facts["repair_rescues"] += 1

                if st_status in {"verified", "completed"}:
                    facts["verified_steps"] += 1
                    m_verified += 1
                elif st_status == "abandoned":
                    m_abandoned += 1
                    facts["abandoned_unknown"].append({
                        "task_id": tid,
                        "step_id": sid,
                        "skill": str(sr["skill"] or ""),
                        "error": err_txt or "UNKNOWN outcome (manual check required)",
                    })
                elif st_status == "waiting_approval":
                    facts["needs_you_items"].append({
                        "task_id": tid,
                        "step_id": sid,
                        "skill": str(sr["skill"] or ""),
                        "reason": err_txt or "Approval required",
                    })
                elif st_status == "failed":
                    m_failed += 1
                    facts["rejected_steps"] += 1
                    rc = str(ev.get("reason_code") or "EXEC_FAILED").upper()
                    reason_counts[rc] = reason_counts.get(rc, 0) + 1

            facts["missions"].append({
                "task_id": tid,
                "goal": scrub_audit_detail(str(m["goal"] or ""), max_chars=120),
                "status": m_status,
                "verified_steps": m_verified,
                "failed_steps": m_failed,
                "abandoned_steps": m_abandoned,
                "summary": scrub_audit_detail(str(m["result_summary"] or ""), max_chars=160),
            })

        facts["runs_by_status"] = status_counts
        facts["rejected_by_reason"] = reason_counts
        facts["corrupt_rows"] = corrupt[0]
        return facts
    except sqlite3.Error:
        facts["corrupt_rows"] = corrupt[0] + 1
        return facts
    finally:
        if conn is not None:
            conn.close()


def format_run_report_markdown(facts: dict[str, Any]) -> str:
    """Render deterministic Markdown summary using only digits from facts."""
    lines = [
        "# Aero Mission Run Report",
        "",
        f"- Runs: {int(facts.get('runs', 0))}",
        f"- Verified steps: {int(facts.get('verified_steps', 0))}",
        f"- Rejected steps: {int(facts.get('rejected_steps', 0))}",
        f"- Repair rescues: {int(facts.get('repair_rescues', 0))}",
        f"- Checkpointed missions: {int(facts.get('resumed_or_checkpointed', 0))}",
        f"- Diff totals: {int(facts.get('diff_files_total', 0))} file(s), {int(facts.get('diff_lines_total', 0))} line(s)",
        f"- Corrupt JSON rows skipped: {int(facts.get('corrupt_rows', 0))}",
    ]
    rej = facts.get("rejected_by_reason") or {}
    if rej:
        lines.append("")
        lines.append("## Rejections by Reason")
        for k in sorted(rej):
            lines.append(f"- `{k}`: {int(rej[k])}")

    ab = facts.get("abandoned_unknown") or []
    if ab:
        lines.append("")
        lines.append("## Abandoned / UNKNOWN (Manual Reconciliation Required)")
        for item in ab:
            lines.append(f"- `{item['task_id']}/{item['step_id']}` ({item['skill']}): {item['error']}")

    ny = facts.get("needs_you_items") or []
    if ny:
        lines.append("")
        lines.append("## Needs You (Waiting Approval)")
        for item in ny:
            lines.append(f"- `{item['task_id']}/{item['step_id']}` ({item['skill']}): {item['reason']}")

    return "\n".join(lines)
