"""Persistent SQLite mission/step state machine and idempotency ledger for Aero 3.0.

Stored separately at C:\\Users\\User\\.aero\\missions.sqlite so existing memory.sqlite
remains completely untouched and rollback is trivial.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from .audit import scrub_audit_detail
from .brain import DEFAULT_HOME_DIR, scrub_secrets

DEFAULT_MISSIONS_DB_PATH = DEFAULT_HOME_DIR / "missions.sqlite"

MISSION_STATES: tuple[str, ...] = (
    "CREATED",
    "UNDERSTANDING",
    "CLARIFICATION",
    "PLANNING",
    "VALIDATION",
    "WAITING_APPROVAL",
    "EXECUTING",
    "VERIFYING",
    "PAUSED",
    "COMPLETED",
    "PARTIAL",
    "FAILED",
    "CANCELLED",
)

ALLOWED_TRANSITIONS: dict[str, frozenset[str]] = {
    "CREATED": frozenset({"UNDERSTANDING", "CANCELLED", "FAILED"}),
    "UNDERSTANDING": frozenset({"CLARIFICATION", "PLANNING", "FAILED", "CANCELLED"}),
    "CLARIFICATION": frozenset({"UNDERSTANDING", "PLANNING", "CANCELLED", "PAUSED"}),
    "PLANNING": frozenset({"VALIDATION", "FAILED", "CANCELLED"}),
    "VALIDATION": frozenset({"WAITING_APPROVAL", "EXECUTING", "PAUSED", "COMPLETED", "FAILED", "CANCELLED"}),
    "WAITING_APPROVAL": frozenset({"EXECUTING", "PAUSED", "CANCELLED", "FAILED"}),
    "EXECUTING": frozenset({"VERIFYING", "WAITING_APPROVAL", "PAUSED", "PARTIAL", "FAILED", "CANCELLED", "COMPLETED"}),
    "VERIFYING": frozenset({"EXECUTING", "WAITING_APPROVAL", "COMPLETED", "PARTIAL", "FAILED", "CANCELLED"}),
    "PAUSED": frozenset({"EXECUTING", "WAITING_APPROVAL", "CANCELLED"}),
    "PARTIAL": frozenset({"EXECUTING", "WAITING_APPROVAL", "CANCELLED", "COMPLETED"}),
    "COMPLETED": frozenset(),
    "FAILED": frozenset({"EXECUTING"}),
    "CANCELLED": frozenset(),
}


def _scrub_json_value(obj: Any) -> Any:
    """Recursively scrub secrets from JSON values without truncating or corrupting JSON syntax."""
    if isinstance(obj, str):
        return scrub_secrets(obj)
    if isinstance(obj, dict):
        return {str(k): _scrub_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_scrub_json_value(v) for v in obj]
    if isinstance(obj, (bool, int, float)) or obj is None:
        return obj
    if isinstance(obj, Path):
        return scrub_secrets(str(obj))
    return scrub_secrets(str(obj))


def _safe_json(obj: Any, *, validate: bool = True) -> str:
    """Serialize obj to strictly valid UTF-8 JSON with recursive secret scrubbing (NEVER slices JSON)."""
    cleaned = _scrub_json_value(obj)
    try:
        raw = json.dumps(cleaned, ensure_ascii=False, allow_nan=False)
    except Exception:
        # Handle NaN/Inf or unusual objects deterministically while keeping valid JSON.
        raw = json.dumps(cleaned, ensure_ascii=False, default=str)
        raw = raw.replace("NaN", "null").replace("Infinity", "null").replace("-Infinity", "null")
    if validate:
        json.loads(raw)
    return raw


def _is_artifact_ref(obj: Any) -> bool:
    return isinstance(obj, dict) and obj.get("__aero_artifact__") is True and bool(obj.get("artifact_id"))


def compute_approval_digest(skill: str, params: dict[str, Any] | None) -> str:
    """Bind mission step approvals deterministically to skill + canonical JSON params."""
    canon = json.dumps(params or {}, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    payload = f"{str(skill or '').strip()}|{canon}"
    return hashlib.sha256(payload.encode("utf-8", errors="replace")).hexdigest()


def _load_json(raw: str, default: Any) -> Any:
    try:
        val = json.loads(raw or "")
        return val
    except Exception:
        return default


class TaskStateStore:
    """Thread-safe SQLite store for Aero 3.0 missions, steps, checkpoints, and idempotency keys."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path is not None else DEFAULT_MISSIONS_DB_PATH
        self._lock = threading.Lock()
        self._ensure_schema()

    @contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _ensure_schema(self) -> None:
        with self._lock, self._db() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS missions (
                    task_id TEXT PRIMARY KEY,
                    goal TEXT NOT NULL,
                    structured_goal_json TEXT NOT NULL DEFAULT '{}',
                    status TEXT NOT NULL,
                    required_inputs_json TEXT NOT NULL DEFAULT '[]',
                    plan_json TEXT NOT NULL DEFAULT '[]',
                    selected_skills_json TEXT NOT NULL DEFAULT '[]',
                    current_step_id TEXT NOT NULL DEFAULT '',
                    approvals_json TEXT NOT NULL DEFAULT '[]',
                    checkpoints_json TEXT NOT NULL DEFAULT '[]',
                    results_json TEXT NOT NULL DEFAULT '{}',
                    verification_evidence_json TEXT NOT NULL DEFAULT '{}',
                    recovery_history_json TEXT NOT NULL DEFAULT '[]',
                    resource_usage_json TEXT NOT NULL DEFAULT '{}',
                    elapsed_ms INTEGER NOT NULL DEFAULT 0,
                    result_summary TEXT NOT NULL DEFAULT '',
                    error TEXT NOT NULL DEFAULT '',
                    created_ts REAL NOT NULL,
                    updated_ts REAL NOT NULL,
                    completed_ts REAL,
                    expires_ts REAL,
                    transitions_json TEXT NOT NULL DEFAULT '[]',
                    replay_mode INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS mission_steps (
                    task_id TEXT NOT NULL,
                    step_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    title TEXT NOT NULL,
                    skill TEXT NOT NULL,
                    params_json TEXT NOT NULL DEFAULT '{}',
                    depends_on_json TEXT NOT NULL DEFAULT '[]',
                    permission_tier TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL,
                    verifier TEXT NOT NULL DEFAULT 'result_ok',
                    expect_json TEXT NOT NULL DEFAULT '{}',
                    max_retries INTEGER NOT NULL DEFAULT 1,
                    timeout_s REAL NOT NULL DEFAULT 30.0,
                    status TEXT NOT NULL DEFAULT 'pending',
                    attempts INTEGER NOT NULL DEFAULT 0,
                    output_json TEXT NOT NULL DEFAULT '{}',
                    verification_json TEXT NOT NULL DEFAULT '{}',
                    error TEXT NOT NULL DEFAULT '',
                    updated_ts REAL NOT NULL,
                    PRIMARY KEY (task_id, step_id)
                );
                CREATE TABLE IF NOT EXISTS executed_keys (
                    idempotency_key TEXT PRIMARY KEY,
                    task_id TEXT NOT NULL,
                    step_id TEXT NOT NULL,
                    output_json TEXT NOT NULL DEFAULT '{}',
                    verified_ts REAL NOT NULL,
                    state TEXT NOT NULL DEFAULT 'verified'
                );
                """
            )
            # Safe additive migration for existing missions.sqlite files.
            existing_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(missions)").fetchall()}
            for col_name, col_def in (
                ("completed_ts", "REAL"),
                ("expires_ts", "REAL"),
                ("transitions_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("failure_kind", "TEXT NOT NULL DEFAULT ''"),
                ("mode", "TEXT NOT NULL DEFAULT 'dag'"),
                ("decision_history_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("reflections_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("consecutive_failures", "INTEGER NOT NULL DEFAULT 0"),
                ("loop_state_json", "TEXT NOT NULL DEFAULT '{}'"),
            ):
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE missions ADD COLUMN {col_name} {col_def}")
            ek_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(executed_keys)").fetchall()}
            if "state" not in ek_cols:
                conn.execute("ALTER TABLE executed_keys ADD COLUMN state TEXT NOT NULL DEFAULT 'verified'")
            ms_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(mission_steps)").fetchall()}
            if "approval_digest" not in ms_cols:
                conn.execute("ALTER TABLE mission_steps ADD COLUMN approval_digest TEXT NOT NULL DEFAULT ''")

    def create_mission(
        self,
        goal: str,
        *,
        task_id: str | None = None,
        replay_mode: bool = False,
        ttl_s: float = 86400.0,
        mode: str = "dag",
    ) -> str:
        tid = (task_id or f"m-{uuid.uuid4().hex[:8]}").strip()
        now = time.time()
        expires = now + max(1.0, float(ttl_s))
        clean_goal = scrub_audit_detail(" ".join((goal or "").split()).strip(), max_chars=500)
        eff_mode = "agentic" if str(mode or "dag").strip().lower() == "agentic" else "dag"
        init_trans = [{"from": "", "to": "CREATED", "ts": round(now, 3)}]
        with self._lock, self._db() as conn:
            conn.execute(
                "INSERT INTO missions(task_id, goal, status, created_ts, updated_ts, expires_ts, transitions_json, replay_mode, mode) "
                "VALUES(?, ?, 'CREATED', ?, ?, ?, ?, ?, ?)",
                (tid, clean_goal, now, now, expires, _safe_json(init_trans), 1 if replay_mode else 0, eff_mode),
            )
        return tid

    def expire_stale_missions(self, *, now: float | None = None) -> int:
        """Mark stale non-terminal missions past expires_ts as FAILED cleanly."""
        cur_ts = time.time() if now is None else float(now)
        terminal = ("COMPLETED", "FAILED", "CANCELLED")
        count = 0
        with self._lock, self._db() as conn:
            rows = conn.execute(
                "SELECT task_id, status, transitions_json FROM missions "
                "WHERE expires_ts IS NOT NULL AND expires_ts > 0 AND expires_ts < ? "
                "AND status NOT IN (?, ?, ?)",
                (cur_ts, *terminal),
            ).fetchall()
            for r in rows:
                trans = _load_json(str(r["transitions_json"]), [])
                if not isinstance(trans, list):
                    trans = []
                trans.append({"from": str(r["status"]), "to": "FAILED", "ts": round(cur_ts, 3), "note": "expired"})
                conn.execute(
                    "UPDATE missions SET status='FAILED', failure_kind='expired', error='Mission expired (TTL exceeded).', "
                    "result_summary='Mission expired before completion.', completed_ts=?, updated_ts=?, transitions_json=? "
                    "WHERE task_id=?",
                    (cur_ts, cur_ts, _safe_json(trans[-50:]), str(r["task_id"])),
                )
                count += 1
        return count

    def _encode_payload(
        self,
        task_id: str,
        obj: Any,
        *,
        label: str,
        step_id: str = "",
        artifact_store: Any = None,
        parent_ids: list[str] | tuple[str, ...] = (),
        threshold: int = 7500,
    ) -> str:
        """Return valid inline JSON, or offload large payloads to ArtifactStore and store a valid pointer envelope."""
        encoded = _safe_json(obj)
        if len(encoded) <= threshold or artifact_store is None or _is_artifact_ref(obj):
            return encoded
        try:
            saved = artifact_store.save_inline_artifact(
                task_id,
                _scrub_json_value(obj),
                kind="json",
                step_id=step_id,
                source_app="task_state",
                title=label,
                parent_ids=parent_ids,
                allow_protected_override=bool(self.path != DEFAULT_MISSIONS_DB_PATH),
            )
            art = saved.get("artifact") if isinstance(saved, dict) else None
            if saved.get("ok") and isinstance(art, dict) and art.get("artifact_id"):
                env = {
                    "__aero_artifact__": True,
                    "artifact_id": str(art["artifact_id"]),
                    "sha256": str(art.get("sha256") or ""),
                    "size_bytes": int(art.get("size_bytes") or 0),
                    "label": label[:80],
                    "preview": scrub_audit_detail(encoded, max_chars=240),
                }
                return _safe_json(env)
        except Exception:
            pass
        # Fallback: NEVER truncate serialized JSON; keep full valid JSON inline in SQLite TEXT.
        return encoded

    def _hydrate_payload(self, val: Any, *, artifact_store: Any = None) -> Any:
        if not _is_artifact_ref(val) or artifact_store is None:
            return val
        aid = str(val["artifact_id"])
        expected_sha = str(val.get("sha256") or "")
        try:
            loaded = artifact_store.load_artifact_content(aid, fenced=False)
            if loaded.get("ok"):
                art = loaded.get("artifact") or {}
                if expected_sha and art.get("sha256") and str(art["sha256"]) != expected_sha:
                    return val
                return loaded.get("content")
        except Exception:
            pass
        return val

    def transition(
        self,
        task_id: str,
        new_status: str,
        *,
        error: str = "",
        summary: str = "",
        failure_kind: str = "",
    ) -> bool:
        want = (new_status or "").strip().upper()
        if want not in MISSION_STATES:
            raise ValueError(f"Unknown mission status '{new_status}'.")
        now = time.time()
        with self._lock, self._db() as conn:
            row = conn.execute("SELECT status, transitions_json, failure_kind FROM missions WHERE task_id=?", (task_id,)).fetchone()
            if row is None:
                return False
            cur = str(row["status"])
            cur_fkind = str(row["failure_kind"] or "") if "failure_kind" in set(row.keys()) else ""
            if cur == want:
                return True
            if want not in ALLOWED_TRANSITIONS.get(cur, frozenset()):
                raise ValueError(f"Invalid mission transition {cur} -> {want}")
            if cur == "FAILED" and want == "EXECUTING" and cur_fkind in {"validation", "expired"}:
                raise ValueError(f"Cannot resume mission '{task_id}' after {cur_fkind} failure.")
            trans = _load_json(str(row["transitions_json"]), [])
            if not isinstance(trans, list):
                trans = []
            trans.append({"from": cur, "to": want, "ts": round(now, 3)})
            done_ts = now if want in {"COMPLETED", "FAILED", "CANCELLED"} else None
            eff_fkind = failure_kind.strip().lower() if want == "FAILED" else ("" if want == "EXECUTING" else cur_fkind)
            if want == "FAILED" and not eff_fkind and cur == "VALIDATION":
                eff_fkind = "validation"
            conn.execute(
                "UPDATE missions SET status=?, failure_kind=?, error=?, result_summary=?, updated_ts=?, "
                "completed_ts=COALESCE(?, completed_ts), transitions_json=? WHERE task_id=?",
                (
                    want,
                    eff_fkind,
                    scrub_audit_detail(error, max_chars=400) if error else "",
                    scrub_audit_detail(summary, max_chars=500) if summary else "",
                    now,
                    done_ts,
                    _safe_json(trans[-60:]),
                    task_id,
                ),
            )
        return True

    def update_mission(self, task_id: str, *, artifact_store: Any = None, **fields: Any) -> None:
        json_map = {
            "structured_goal": "structured_goal_json",
            "required_inputs": "required_inputs_json",
            "plan": "plan_json",
            "selected_skills": "selected_skills_json",
            "approvals": "approvals_json",
            "checkpoints": "checkpoints_json",
            "results": "results_json",
            "verification_evidence": "verification_evidence_json",
            "recovery_history": "recovery_history_json",
            "resource_usage": "resource_usage_json",
            "decision_history": "decision_history_json",
            "reflections": "reflections_json",
            "loop_state": "loop_state_json",
        }
        cols: list[str] = ["updated_ts=?"]
        vals: list[Any] = [time.time()]
        for k, v in fields.items():
            if k in json_map:
                cols.append(f"{json_map[k]}=?")
                if k == "results" and artifact_store is not None and isinstance(v, dict):
                    compact: dict[str, Any] = {}
                    for sk, sv in v.items():
                        enc_s = _safe_json(sv)
                        if len(enc_s) > 7500 and not _is_artifact_ref(sv):
                            compact[sk] = json.loads(
                                self._encode_payload(task_id, sv, label=f"result_{sk}", step_id=str(sk), artifact_store=artifact_store)
                            )
                        else:
                            compact[sk] = sv
                    vals.append(_safe_json(compact))
                else:
                    vals.append(_safe_json(v))
            elif k in {"current_step_id", "result_summary", "error", "failure_kind"}:
                cols.append(f"{k}=?")
                vals.append(scrub_audit_detail(str(v or ""), max_chars=500))
            elif k == "elapsed_ms":
                cols.append("elapsed_ms=?")
                vals.append(max(0, int(v or 0)))
            elif k == "consecutive_failures":
                cols.append("consecutive_failures=?")
                vals.append(max(0, int(v or 0)))
            elif k == "mode":
                cols.append("mode=?")
                vals.append("agentic" if str(v or "dag").strip().lower() == "agentic" else "dag")
        vals.append(task_id)
        with self._lock, self._db() as conn:
            conn.execute(f"UPDATE missions SET {', '.join(cols)} WHERE task_id=?", tuple(vals))

    def save_steps(self, task_id: str, steps: list[dict[str, Any]]) -> None:
        now = time.time()
        with self._lock, self._db() as conn:
            conn.execute("DELETE FROM mission_steps WHERE task_id=?", (task_id,))
            for seq, st in enumerate(steps, start=1):
                conn.execute(
                    """
                    INSERT INTO mission_steps(
                        task_id, step_id, seq, title, skill, params_json, depends_on_json,
                        permission_tier, idempotency_key, verifier, expect_json, max_retries,
                        timeout_s, status, attempts, output_json, verification_json, error, updated_ts
                    ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        task_id,
                        str(st["step_id"]),
                        seq,
                        scrub_audit_detail(str(st.get("title") or st["step_id"]), max_chars=140),
                        str(st["skill"]),
                        _safe_json(st.get("params") or {}),
                        _safe_json(list(st.get("depends_on") or [])),
                        str(st.get("permission_tier") or "financial_destructive"),
                        str(st["idempotency_key"]),
                        str(st.get("verifier") or "result_ok"),
                        _safe_json(st.get("expect") or {}),
                        int(st.get("max_retries", 1)),
                        float(st.get("timeout_s", 30.0)),
                        str(st.get("status") or "pending"),
                        int(st.get("attempts") or 0),
                        _safe_json(st.get("output") or {}),
                        _safe_json(st.get("verification") or {}),
                        scrub_audit_detail(str(st.get("error") or ""), max_chars=300),
                        now,
                    ),
                )

    def append_step(self, task_id: str, st: dict[str, Any]) -> None:
        """Append or replace a single mission_steps row without deleting prior checkpoints."""
        now = time.time()
        with self._lock, self._db() as conn:
            row = conn.execute("SELECT COALESCE(MAX(seq), 0) FROM mission_steps WHERE task_id=?", (task_id,)).fetchone()
            seq = int(st.get("seq") or ((row[0] if row else 0) + 1))
            conn.execute(
                """
                INSERT OR REPLACE INTO mission_steps(
                    task_id, step_id, seq, title, skill, params_json, depends_on_json,
                    permission_tier, idempotency_key, verifier, expect_json, max_retries,
                    timeout_s, status, attempts, output_json, verification_json, error, updated_ts
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    str(st["step_id"]),
                    seq,
                    scrub_audit_detail(str(st.get("title") or st["step_id"]), max_chars=140),
                    str(st["skill"]),
                    _safe_json(st.get("params") or {}),
                    _safe_json(list(st.get("depends_on") or [])),
                    str(st.get("permission_tier") or "financial_destructive"),
                    str(st["idempotency_key"]),
                    str(st.get("verifier") or "result_ok"),
                    _safe_json(st.get("expect") or {}),
                    int(st.get("max_retries", 0)),
                    float(st.get("timeout_s", 30.0)),
                    str(st.get("status") or "pending"),
                    int(st.get("attempts") or 0),
                    _safe_json(st.get("output") or {}),
                    _safe_json(st.get("verification") or {}),
                    scrub_audit_detail(str(st.get("error") or ""), max_chars=300),
                    now,
                ),
            )

    def update_step(
        self,
        task_id: str,
        step_id: str,
        *,
        status: str,
        attempts: int,
        output: dict[str, Any] | None = None,
        verification: dict[str, Any] | None = None,
        error: str = "",
        artifact_store: Any = None,
        parent_ids: list[str] | tuple[str, ...] = (),
    ) -> None:
        out_json = self._encode_payload(
            task_id,
            output or {},
            label=f"step_output_{step_id}",
            step_id=step_id,
            artifact_store=artifact_store,
            parent_ids=parent_ids,
        )
        with self._lock, self._db() as conn:
            conn.execute(
                """
                UPDATE mission_steps
                SET status=?, attempts=?, output_json=?, verification_json=?, error=?, updated_ts=?
                WHERE task_id=? AND step_id=?
                """,
                (
                    str(status),
                    int(attempts),
                    out_json,
                    _safe_json(verification or {}),
                    scrub_audit_detail(error, max_chars=300),
                    time.time(),
                    task_id,
                    step_id,
                ),
            )

    def complete_step_atomic(
        self,
        task_id: str,
        step_id: str,
        *,
        attempts: int,
        output: dict[str, Any],
        verification: dict[str, Any],
        idempotency_key: str = "",
        record_idempotency: bool = False,
        artifact_store: Any = None,
        parent_ids: list[str] | tuple[str, ...] = (),
    ) -> None:
        """Atomically persist verified step completion AND idempotency ledger record in one transaction."""
        out_json = self._encode_payload(
            task_id,
            output or {},
            label=f"step_output_{step_id}",
            step_id=step_id,
            artifact_store=artifact_store,
            parent_ids=parent_ids,
        )
        now = time.time()
        with self._lock, self._db() as conn:
            conn.execute(
                """
                UPDATE mission_steps
                SET status='completed', attempts=?, output_json=?, verification_json=?, error='', updated_ts=?
                WHERE task_id=? AND step_id=?
                """,
                (int(attempts), out_json, _safe_json(verification or {}), now, task_id, step_id),
            )
            if record_idempotency and idempotency_key:
                conn.execute(
                    "INSERT OR REPLACE INTO executed_keys(idempotency_key, task_id, step_id, output_json, verified_ts, state) "
                    "VALUES(?, ?, ?, ?, ?, 'verified')",
                    (idempotency_key, task_id, step_id, out_json, now),
                )

    def mark_inflight_key(self, idempotency_key: str, task_id: str, step_id: str) -> None:
        """Record an in-flight non-idempotent side effect BEFORE invocation to detect crash windows."""
        with self._lock, self._db() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO executed_keys(idempotency_key, task_id, step_id, output_json, verified_ts, state) "
                "VALUES(?, ?, ?, '{}', ?, 'in_flight')",
                (idempotency_key, task_id, step_id, time.time()),
            )

    def clear_inflight_key(self, idempotency_key: str) -> None:
        """Clear an in-flight marker only when an execution cleanly failed before committing side effects."""
        with self._lock, self._db() as conn:
            conn.execute("DELETE FROM executed_keys WHERE idempotency_key=? AND state='in_flight'", (idempotency_key,))

    def has_executed_key(self, idempotency_key: str, *, artifact_store: Any = None) -> dict[str, Any] | None:
        with self._lock, self._db() as conn:
            row = conn.execute(
                "SELECT task_id, step_id, output_json, verified_ts, state FROM executed_keys WHERE idempotency_key=?",
                (idempotency_key,),
            ).fetchone()
        if row is None:
            return None
        rkeys = set(row.keys())
        raw_out = _load_json(str(row["output_json"]), {})
        return {
            "task_id": str(row["task_id"]),
            "step_id": str(row["step_id"]),
            "output": self._hydrate_payload(raw_out, artifact_store=artifact_store),
            "verified_ts": float(row["verified_ts"]),
            "state": str(row["state"] or "verified") if "state" in rkeys else "verified",
        }

    def record_executed_key(self, idempotency_key: str, task_id: str, step_id: str, output: dict[str, Any], *, artifact_store: Any = None) -> None:
        out_json = self._encode_payload(
            task_id,
            output or {},
            label=f"idem_{step_id}",
            step_id=step_id,
            artifact_store=artifact_store,
        )
        with self._lock, self._db() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO executed_keys(idempotency_key, task_id, step_id, output_json, verified_ts, state) "
                "VALUES(?, ?, ?, ?, ?, 'verified')",
                (idempotency_key, task_id, step_id, out_json, time.time()),
            )

    def append_checkpoint(self, task_id: str, note: str, step_id: str = "") -> None:
        m = self.load_mission(task_id)
        if m is None:
            return
        cps = list(m.get("checkpoints") or [])
        cps.append({"ts": round(time.time(), 3), "step_id": step_id, "note": scrub_audit_detail(note, max_chars=160)})
        self.update_mission(task_id, checkpoints=cps[-30:])

    def record_approval(
        self,
        task_id: str,
        step_id: str,
        decision: str,
        *,
        actor: str = "cli",
        params_sha256: str = "",
        skill: str = "",
    ) -> None:
        m = self.load_mission(task_id)
        if m is None:
            return
        apps = list(m.get("approvals") or [])
        rec: dict[str, Any] = {
            "step_id": step_id,
            "decision": decision,
            "actor": actor,
            "ts": round(time.time(), 3),
        }
        digest = str(params_sha256 or "").strip().lower()
        if digest:
            rec["params_sha256"] = digest
        if skill:
            rec["skill"] = str(skill).strip()
        apps.append(rec)
        self.update_mission(task_id, approvals=apps[-40:])

    def has_bound_approval(self, task_id: str, step_id: str, skill: str, params: dict[str, Any] | None) -> bool:
        """Return True ONLY when an approved record matches step_id AND sha256(skill|canonical_params)."""
        m = self.load_mission(task_id, hydrate_artifacts=False)
        if m is None:
            return False
        want = compute_approval_digest(skill, params)
        for app in reversed(list(m.get("approvals") or [])):
            if str(app.get("step_id") or "") != str(step_id):
                continue
            if str(app.get("decision") or "").lower() != "approved":
                continue
            stored = str(app.get("params_sha256") or "").strip().lower()
            if not stored:
                return False
            if hmac.compare_digest(stored, want):
                return True
        return False

    def load_mission(self, task_id: str, *, artifact_store: Any = None, hydrate_artifacts: bool = True) -> dict[str, Any] | None:
        with self._lock, self._db() as conn:
            m = conn.execute("SELECT * FROM missions WHERE task_id=?", (task_id,)).fetchone()
            if m is None:
                return None
            step_rows = conn.execute(
                "SELECT * FROM mission_steps WHERE task_id=? ORDER BY seq ASC",
                (task_id,),
            ).fetchall()
        art_store = artifact_store if hydrate_artifacts else None
        steps = [
            {
                "step_id": str(r["step_id"]),
                "seq": int(r["seq"]),
                "title": str(r["title"]),
                "skill": str(r["skill"]),
                "params": _load_json(str(r["params_json"]), {}),
                "depends_on": _load_json(str(r["depends_on_json"]), []),
                "permission_tier": str(r["permission_tier"]),
                "idempotency_key": str(r["idempotency_key"]),
                "verifier": str(r["verifier"]),
                "expect": _load_json(str(r["expect_json"]), {}),
                "max_retries": int(r["max_retries"]),
                "timeout_s": float(r["timeout_s"]),
                "status": str(r["status"]),
                "attempts": int(r["attempts"]),
                "output": self._hydrate_payload(_load_json(str(r["output_json"]), {}), artifact_store=art_store),
                "verification": _load_json(str(r["verification_json"]), {}),
                "error": str(r["error"]),
            }
            for r in step_rows
        ]
        raw_results = _load_json(str(m["results_json"]), {})
        if isinstance(raw_results, dict) and art_store is not None:
            results_map = {k: self._hydrate_payload(v, artifact_store=art_store) for k, v in raw_results.items()}
        else:
            results_map = raw_results if isinstance(raw_results, dict) else {}
        completed_ids = [s["step_id"] for s in steps if s["status"] in {"completed", "dry_run"}]
        pending_ids = [s["step_id"] for s in steps if s["status"] not in {"completed", "dry_run", "failed"}]
        perm_reqs = sorted({s["permission_tier"] for s in steps})
        ver_results = {s["step_id"]: s["verification"] for s in steps if s.get("verification")}
        m_keys = set(m.keys())
        return {
            "task_id": str(m["task_id"]),
            "goal": str(m["goal"]),
            "structured_goal": _load_json(str(m["structured_goal_json"]), {}),
            "status": str(m["status"]),
            "failure_kind": str(m["failure_kind"] or "") if "failure_kind" in m_keys else "",
            "required_inputs": _load_json(str(m["required_inputs_json"]), []),
            "plan": _load_json(str(m["plan_json"]), []),
            "selected_skills": _load_json(str(m["selected_skills_json"]), []),
            "current_step_id": str(m["current_step_id"]),
            "completed_steps": completed_ids,
            "pending_steps": pending_ids,
            "permission_requirements": perm_reqs,
            "verification_results": ver_results,
            "approvals": _load_json(str(m["approvals_json"]), []),
            "checkpoints": _load_json(str(m["checkpoints_json"]), []),
            "transitions": _load_json(str(m["transitions_json"]), []) if "transitions_json" in m_keys else [],
            "results": results_map,
            "verification_evidence": _load_json(str(m["verification_evidence_json"]), {}),
            "recovery_history": _load_json(str(m["recovery_history_json"]), []),
            "resource_usage": _load_json(str(m["resource_usage_json"]), {}),
            "elapsed_ms": int(m["elapsed_ms"]),
            "result_summary": str(m["result_summary"]),
            "error": str(m["error"]),
            "created_ts": float(m["created_ts"]),
            "updated_ts": float(m["updated_ts"]),
            "completed_ts": float(m["completed_ts"]) if ("completed_ts" in m_keys and m["completed_ts"] is not None) else None,
            "expires_ts": float(m["expires_ts"]) if ("expires_ts" in m_keys and m["expires_ts"] is not None) else None,
            "replay_mode": bool(m["replay_mode"]),
            "mode": str(m["mode"] or "dag") if "mode" in m_keys else "dag",
            "decision_history": _load_json(str(m["decision_history_json"]), []) if "decision_history_json" in m_keys else [],
            "reflections": _load_json(str(m["reflections_json"]), []) if "reflections_json" in m_keys else [],
            "consecutive_failures": int(m["consecutive_failures"] or 0) if "consecutive_failures" in m_keys else 0,
            "loop_state": _load_json(str(m["loop_state_json"]), {}) if "loop_state_json" in m_keys else {},
            "steps": steps,
        }

    def list_missions(self, *, status: str = "", limit: int = 20) -> list[dict[str, Any]]:
        cap = max(1, min(100, int(limit)))
        with self._lock, self._db() as conn:
            if status:
                rows = conn.execute(
                    "SELECT task_id FROM missions WHERE status=? ORDER BY updated_ts DESC LIMIT ?",
                    (status.strip().upper(), cap),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT task_id FROM missions ORDER BY updated_ts DESC LIMIT ?",
                    (cap,),
                ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = self.load_mission(str(r["task_id"]))
            if item is not None:
                out.append(item)
        return out
