"""Persistent local SQLite memory worker for facts, custom voice macros, and episodic context."""

from __future__ import annotations

import contextlib
import difflib
import json
import re
import sqlite3
import threading
import time
from collections.abc import Iterator
from pathlib import Path

from .audit import PERMISSION_LEVELS, _KV_SECRET_RE, classify_action_permission, scrub_audit_detail
from .brain import DEFAULT_HOME_DIR, _SECRET_RE, scrub_secrets

DEFAULT_MEMORY_PATH = DEFAULT_HOME_DIR / "memory.sqlite"

_SENSITIVE_KEY_RE = re.compile(
    r"\b(?:password|passcode|passphrase|pin|otp|cvv|secret|api[\s_-]*key|token|bearer)\b",
    re.I,
)
_NORM_WS = re.compile(r"\s+")


def _norm_key(text: str) -> str:
    s = _NORM_WS.sub(" ", (text or "").replace("’", "'").strip().lower())
    s = re.sub(r"^(?:my|mera|meri|mere|the|that|ki)\s+", "", s).strip(" .,:;?!'\"")
    return s[:80]


def _norm_project_name(text: str) -> str:
    return _NORM_WS.sub(" ", (text or "").replace("’", "'").strip().lower()).strip(" .,:;?!'\"")[:80]


def _as_str_list(items: list[str] | tuple[str, ...] | str | None, *, max_items: int = 50, max_len: int = 300) -> list[str]:
    if items is None:
        return []
    raw_items = [items] if isinstance(items, str) else list(items)
    out: list[str] = []
    for item in raw_items:
        s = _NORM_WS.sub(" ", str(item or "").strip())
        if s:
            out.append(s[:max_len])
    return out[-max_items:]


def _decode_str_list(raw: object) -> list[str]:
    try:
        parsed = json.loads(str(raw or "[]"))
        return [str(x) for x in parsed] if isinstance(parsed, list) else []
    except Exception:
        return []


def _like_escape(token: str) -> str:
    return token.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def is_sensitive_memory(key: str, value: str) -> bool:
    """Block secrets, passwords, OTPs, and API keys from entering plain memory."""
    return bool(_SENSITIVE_KEY_RE.search(key or "") or _SECRET_RE.search(value or ""))


class MemoryStore:
    """Thread-safe local SQLite memory store for user facts, macros, and recent task episodes."""

    def __init__(self, path: Path | None = None, *, max_episodes: int = 200) -> None:
        self.path = path or DEFAULT_MEMORY_PATH
        self.max_episodes = max(20, int(max_episodes))
        self._lock = threading.Lock()
        self._ensure_schema()

    @contextlib.contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.path), timeout=5.0)
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            with conn:
                yield conn
        finally:
            conn.close()

    def _ensure_schema(self) -> None:
        with self._lock:
            try:
                with self._db() as conn:
                    conn.execute(
                        "CREATE TABLE IF NOT EXISTS facts ("
                        "key TEXT PRIMARY KEY, "
                        "value TEXT NOT NULL, "
                        "category TEXT NOT NULL DEFAULT 'fact', "
                        "updated_at REAL NOT NULL)"
                    )
                    conn.execute(
                        "CREATE TABLE IF NOT EXISTS episodes ("
                        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                        "ts REAL NOT NULL, "
                        "command TEXT NOT NULL, "
                        "outcome TEXT NOT NULL, "
                        "app TEXT NOT NULL DEFAULT '')"
                    )
                    conn.execute(
                        "CREATE TABLE IF NOT EXISTS mission_summaries ("
                        "task_id TEXT PRIMARY KEY, "
                        "goal TEXT NOT NULL, "
                        "mode TEXT NOT NULL DEFAULT 'dag', "
                        "status TEXT NOT NULL, "
                        "summary TEXT NOT NULL DEFAULT '', "
                        "skills_json TEXT NOT NULL DEFAULT '[]', "
                        "plan_json TEXT NOT NULL DEFAULT '[]', "
                        "created_ts REAL NOT NULL)"
                    )
                    # Phase 4 additive columns on facts for source trust, confidence, TTL decay, tags & derivation.
                    fact_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(facts)").fetchall()}
                    for col_name, col_def in (
                        ("source", "TEXT NOT NULL DEFAULT 'user_stated'"),
                        ("confidence", "REAL NOT NULL DEFAULT 1.0"),
                        ("expires_at", "REAL"),
                        ("tags_json", "TEXT NOT NULL DEFAULT '[]'"),
                        ("derived_from", "TEXT NOT NULL DEFAULT ''"),
                    ):
                        if col_name not in fact_cols:
                            conn.execute(f"ALTER TABLE facts ADD COLUMN {col_name} {col_def}")
                    # Wave D additive correlation columns on episodes.
                    ep_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(episodes)").fetchall()}
                    for col_name, col_def in (
                        ("turn_id", "TEXT NOT NULL DEFAULT ''"),
                        ("task_id", "TEXT NOT NULL DEFAULT ''"),
                    ):
                        if col_name not in ep_cols:
                            conn.execute(f"ALTER TABLE episodes ADD COLUMN {col_name} {col_def}")
                    # Optional SQLite FTS5 index across facts, episodes, and mission summaries.
                    try:
                        conn.execute(
                            "CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts "
                            "USING fts5(layer, ref_id UNINDEXED, title, body, tokenize='unicode61')"
                        )
                        fts_cnt = int(conn.execute("SELECT COUNT(*) FROM memory_fts").fetchone()[0])
                        if fts_cnt == 0:
                            for fk, fv, fc in conn.execute("SELECT key, value, category FROM facts").fetchall():
                                conn.execute(
                                    "INSERT INTO memory_fts(layer, ref_id, title, body) VALUES('fact', ?, ?, ?)",
                                    (str(fk), f"{fk} ({fc})", str(fv)),
                                )
                            for eid, ec, eo, ea in conn.execute("SELECT id, command, outcome, app FROM episodes ORDER BY id DESC LIMIT 200").fetchall():
                                conn.execute(
                                    "INSERT INTO memory_fts(layer, ref_id, title, body) VALUES('episode', ?, ?, ?)",
                                    (str(eid), str(ec), f"{eo} {ea}"),
                                )
                    except sqlite3.OperationalError:
                        pass
                    conn.execute(
                        "CREATE TABLE IF NOT EXISTS timers ("
                        "timer_id TEXT PRIMARY KEY, "
                        "fire_at REAL NOT NULL, "
                        "seconds INTEGER NOT NULL, "
                        "message TEXT NOT NULL)"
                    )
                    conn.execute(
                        "CREATE TABLE IF NOT EXISTS approvals ("
                        "id TEXT PRIMARY KEY, "
                        "source TEXT NOT NULL, "
                        "action_json TEXT NOT NULL, "
                        "summary TEXT NOT NULL, "
                        "created_at REAL NOT NULL, "
                        "expires_at REAL NOT NULL, "
                        "status TEXT NOT NULL, "
                        "decided_at REAL, "
                        "app_context TEXT NOT NULL DEFAULT '')"
                    )
                    conn.execute(
                        "CREATE TABLE IF NOT EXISTS playbook_runs ("
                        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                        "playbook TEXT NOT NULL, "
                        "ts REAL NOT NULL, "
                        "ok INTEGER NOT NULL, "
                        "summary TEXT NOT NULL, "
                        "steps_json TEXT NOT NULL)"
                    )
                    conn.execute(
                        "CREATE TABLE IF NOT EXISTS action_audit ("
                        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                        "ts REAL NOT NULL, "
                        "source TEXT NOT NULL DEFAULT '', "
                        "action TEXT NOT NULL, "
                        "target TEXT NOT NULL DEFAULT '', "
                        "permission TEXT NOT NULL, "
                        "ok INTEGER NOT NULL, "
                        "verifier TEXT NOT NULL DEFAULT '', "
                        "model_used TEXT NOT NULL DEFAULT '', "
                        "duration_ms INTEGER NOT NULL DEFAULT 0, "
                        "detail TEXT NOT NULL DEFAULT '')"
                    )
                    conn.execute(
                        "CREATE INDEX IF NOT EXISTS idx_action_audit_ts ON action_audit(ts DESC)"
                    )
                    # Wave D additive correlation columns on action_audit.
                    aud_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(action_audit)").fetchall()}
                    for col_name, col_def in (
                        ("turn_id", "TEXT NOT NULL DEFAULT ''"),
                        ("task_id", "TEXT NOT NULL DEFAULT ''"),
                    ):
                        if col_name not in aud_cols:
                            conn.execute(f"ALTER TABLE action_audit ADD COLUMN {col_name} {col_def}")
                    conn.execute(
                        "CREATE TABLE IF NOT EXISTS projects ("
                        "name TEXT PRIMARY KEY, "
                        "path TEXT NOT NULL DEFAULT '', "
                        "summary TEXT NOT NULL DEFAULT '', "
                        "last_task TEXT NOT NULL DEFAULT '', "
                        "next_step TEXT NOT NULL DEFAULT '', "
                        "decisions TEXT NOT NULL DEFAULT '[]', "
                        "failures TEXT NOT NULL DEFAULT '[]', "
                        "updated_ts REAL NOT NULL)"
                    )
                    # Aero v0.4 additive self-learning schema (non-destructive, approval-gated).
                    conn.execute(
                        "CREATE TABLE IF NOT EXISTS learned_aliases ("
                        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                        "source_phrase TEXT NOT NULL, "
                        "normalized_phrase TEXT NOT NULL, "
                        "target_command TEXT NOT NULL, "
                        "source TEXT NOT NULL DEFAULT 'correction', "
                        "status TEXT NOT NULL DEFAULT 'pending', "
                        "confidence REAL NOT NULL DEFAULT 0.0, "
                        "hit_count INTEGER NOT NULL DEFAULT 0, "
                        "reason TEXT NOT NULL DEFAULT '', "
                        "safety_status TEXT NOT NULL DEFAULT 'safe', "
                        "created_at REAL NOT NULL, "
                        "decided_at REAL, "
                        "rolled_back_at REAL, "
                        "UNIQUE(normalized_phrase, target_command))"
                    )
                    conn.execute(
                        "CREATE INDEX IF NOT EXISTS idx_learned_aliases_norm ON learned_aliases(normalized_phrase, status)"
                    )
                    conn.execute(
                        "CREATE TABLE IF NOT EXISTS learning_patterns ("
                        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                        "pattern_key TEXT NOT NULL UNIQUE, "
                        "sequence_json TEXT NOT NULL, "
                        "count INTEGER NOT NULL DEFAULT 0, "
                        "suggested_macro TEXT NOT NULL DEFAULT '', "
                        "macro_key TEXT NOT NULL DEFAULT '', "
                        "status TEXT NOT NULL DEFAULT 'pending', "
                        "created_at REAL NOT NULL, "
                        "decided_at REAL, "
                        "rolled_back_at REAL, "
                        "description TEXT NOT NULL DEFAULT '', "
                        "workflow_group TEXT NOT NULL DEFAULT 'general', "
                        "last_seen_at REAL, "
                        "exec_count INTEGER NOT NULL DEFAULT 0, "
                        "success_count INTEGER NOT NULL DEFAULT 0, "
                        "failure_count INTEGER NOT NULL DEFAULT 0, "
                        "last_exec_at REAL, "
                        "last_outcome TEXT NOT NULL DEFAULT '', "
                        "outdated_reason TEXT NOT NULL DEFAULT '', "
                        "suggested_update_json TEXT NOT NULL DEFAULT '', "
                        "source_macro_key TEXT NOT NULL DEFAULT '')"
                    )
                    # Idempotent Phase 3 additive migrations for pre-existing learning_patterns tables.
                    existing_pat_cols = {
                        str(r[1]) for r in conn.execute("PRAGMA table_info(learning_patterns)").fetchall()
                    }
                    pattern_migrations = (
                        ("description", "TEXT NOT NULL DEFAULT ''"),
                        ("workflow_group", "TEXT NOT NULL DEFAULT 'general'"),
                        ("last_seen_at", "REAL"),
                        ("exec_count", "INTEGER NOT NULL DEFAULT 0"),
                        ("success_count", "INTEGER NOT NULL DEFAULT 0"),
                        ("failure_count", "INTEGER NOT NULL DEFAULT 0"),
                        ("last_exec_at", "REAL"),
                        ("last_outcome", "TEXT NOT NULL DEFAULT ''"),
                        ("outdated_reason", "TEXT NOT NULL DEFAULT ''"),
                        ("suggested_update_json", "TEXT NOT NULL DEFAULT ''"),
                        ("source_macro_key", "TEXT NOT NULL DEFAULT ''"),
                    )
                    for col_name, col_def in pattern_migrations:
                        if col_name not in existing_pat_cols:
                            conn.execute(f"ALTER TABLE learning_patterns ADD COLUMN {col_name} {col_def}")
                    conn.execute(
                        "UPDATE learning_patterns SET last_seen_at=created_at WHERE last_seen_at IS NULL"
                    )
                    conn.execute(
                        "CREATE INDEX IF NOT EXISTS idx_learning_patterns_macro ON learning_patterns(macro_key, status)"
                    )
                    conn.execute(
                        "CREATE TABLE IF NOT EXISTS learning_failures ("
                        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                        "error_hash TEXT NOT NULL UNIQUE, "
                        "command TEXT NOT NULL, "
                        "error_category TEXT NOT NULL, "
                        "error_detail TEXT NOT NULL, "
                        "recovery_command TEXT NOT NULL DEFAULT '', "
                        "recovery_verified INTEGER NOT NULL DEFAULT 0, "
                        "occurrences INTEGER NOT NULL DEFAULT 1, "
                        "status TEXT NOT NULL DEFAULT 'pending', "
                        "last_seen_at REAL NOT NULL, "
                        "verified_at REAL, "
                        "decided_at REAL, "
                        "rolled_back_at REAL, "
                        "task_name TEXT NOT NULL DEFAULT '', "
                        "group_key TEXT NOT NULL DEFAULT '', "
                        "context_json TEXT NOT NULL DEFAULT '{}', "
                        "first_seen_at REAL, "
                        "origin TEXT NOT NULL DEFAULT 'executor', "
                        "success_count INTEGER NOT NULL DEFAULT 0, "
                        "failure_count INTEGER NOT NULL DEFAULT 0, "
                        "confidence REAL NOT NULL DEFAULT 0.0, "
                        "solutions_json TEXT NOT NULL DEFAULT '[]', "
                        "last_outcome TEXT NOT NULL DEFAULT '', "
                        "rollback_json TEXT NOT NULL DEFAULT '{}')"
                    )
                    lf_cols = {
                        str(r[1]) for r in conn.execute("PRAGMA table_info(learning_failures)").fetchall()
                    }
                    for col_name, col_def in (
                        ("skill", "TEXT NOT NULL DEFAULT ''"),
                        ("param_shape_json", "TEXT NOT NULL DEFAULT '{}'"),
                        ("verifier_result", "TEXT NOT NULL DEFAULT ''"),
                        ("guard_action", "TEXT NOT NULL DEFAULT 'warn'"),
                        ("alternative_skill", "TEXT NOT NULL DEFAULT ''"),
                        ("origin_trust", "TEXT NOT NULL DEFAULT 'structured'"),
                    ):
                        if col_name not in lf_cols:
                            conn.execute(f"ALTER TABLE learning_failures ADD COLUMN {col_name} {col_def}")
                    # Idempotent Phase 2 additive migrations for pre-existing learning_failures tables.
                    existing_cols = {
                        str(r[1]) for r in conn.execute("PRAGMA table_info(learning_failures)").fetchall()
                    }
                    failure_migrations = (
                        ("task_name", "TEXT NOT NULL DEFAULT ''"),
                        ("group_key", "TEXT NOT NULL DEFAULT ''"),
                        ("context_json", "TEXT NOT NULL DEFAULT '{}'"),
                        ("first_seen_at", "REAL"),
                        ("origin", "TEXT NOT NULL DEFAULT 'executor'"),
                        ("success_count", "INTEGER NOT NULL DEFAULT 0"),
                        ("failure_count", "INTEGER NOT NULL DEFAULT 0"),
                        ("confidence", "REAL NOT NULL DEFAULT 0.0"),
                        ("solutions_json", "TEXT NOT NULL DEFAULT '[]'"),
                        ("last_outcome", "TEXT NOT NULL DEFAULT ''"),
                        ("rollback_json", "TEXT NOT NULL DEFAULT '{}'"),
                    )
                    for col_name, col_def in failure_migrations:
                        if col_name not in existing_cols:
                            conn.execute(f"ALTER TABLE learning_failures ADD COLUMN {col_name} {col_def}")
                    conn.execute(
                        "UPDATE learning_failures SET first_seen_at=last_seen_at WHERE first_seen_at IS NULL"
                    )
                    conn.execute(
                        "CREATE INDEX IF NOT EXISTS idx_learning_failures_group ON learning_failures(group_key, status)"
                    )
                    conn.execute(
                        "CREATE INDEX IF NOT EXISTS idx_learning_failures_task ON learning_failures(task_name, error_category)"
                    )
                    conn.execute(
                        "CREATE TABLE IF NOT EXISTS learning_preferences ("
                        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                        "pref_type TEXT NOT NULL, "
                        "pref_key TEXT NOT NULL, "
                        "pref_value TEXT NOT NULL, "
                        "source TEXT NOT NULL DEFAULT 'user', "
                        "status TEXT NOT NULL DEFAULT 'pending', "
                        "created_at REAL NOT NULL, "
                        "decided_at REAL, "
                        "rolled_back_at REAL, "
                        "description TEXT NOT NULL DEFAULT '', "
                        "reason TEXT NOT NULL DEFAULT '', "
                        "updated_at REAL, "
                        "hit_count INTEGER NOT NULL DEFAULT 0, "
                        "rollback_json TEXT NOT NULL DEFAULT '{}', "
                        "UNIQUE(pref_type, pref_key))"
                    )
                    existing_pref_cols = {
                        str(r[1]) for r in conn.execute("PRAGMA table_info(learning_preferences)").fetchall()
                    }
                    for col_name, col_def in (
                        ("description", "TEXT NOT NULL DEFAULT ''"),
                        ("reason", "TEXT NOT NULL DEFAULT ''"),
                        ("updated_at", "REAL"),
                        ("hit_count", "INTEGER NOT NULL DEFAULT 0"),
                        ("rollback_json", "TEXT NOT NULL DEFAULT '{}'"),
                    ):
                        if col_name not in existing_pref_cols:
                            conn.execute(f"ALTER TABLE learning_preferences ADD COLUMN {col_name} {col_def}")
                    conn.execute(
                        "UPDATE learning_preferences SET updated_at=created_at WHERE updated_at IS NULL"
                    )
                    conn.execute(
                        "CREATE TABLE IF NOT EXISTS learning_feedback ("
                        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                        "ts REAL NOT NULL, "
                        "task_text TEXT NOT NULL, "
                        "outcome TEXT NOT NULL DEFAULT '', "
                        "rating INTEGER NOT NULL, "
                        "note TEXT NOT NULL DEFAULT '', "
                        "app TEXT NOT NULL DEFAULT '', "
                        "item_ref TEXT NOT NULL DEFAULT '', "
                        "status TEXT NOT NULL DEFAULT 'pending', "
                        "decided_at REAL, "
                        "rolled_back_at REAL, "
                        "category TEXT NOT NULL DEFAULT 'general', "
                        "rollback_json TEXT NOT NULL DEFAULT '{}')"
                    )
                    existing_fb_cols = {
                        str(r[1]) for r in conn.execute("PRAGMA table_info(learning_feedback)").fetchall()
                    }
                    for col_name, col_def in (
                        ("category", "TEXT NOT NULL DEFAULT 'general'"),
                        ("rollback_json", "TEXT NOT NULL DEFAULT '{}'"),
                    ):
                        if col_name not in existing_fb_cols:
                            conn.execute(f"ALTER TABLE learning_feedback ADD COLUMN {col_name} {col_def}")
                    conn.execute(
                        "CREATE INDEX IF NOT EXISTS idx_learning_feedback_ref ON learning_feedback(item_ref, rating)"
                    )
                    conn.execute(
                        "CREATE TABLE IF NOT EXISTS learning_events ("
                        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                        "ts REAL NOT NULL, "
                        "item_type TEXT NOT NULL, "
                        "item_id TEXT NOT NULL, "
                        "event TEXT NOT NULL, "
                        "actor TEXT NOT NULL DEFAULT 'cli', "
                        "before_json TEXT NOT NULL DEFAULT '{}', "
                        "after_json TEXT NOT NULL DEFAULT '{}', "
                        "detail TEXT NOT NULL DEFAULT '')"
                    )
                    conn.execute(
                        "CREATE INDEX IF NOT EXISTS idx_learning_events_item ON learning_events(item_type, item_id, ts DESC)"
                    )
                    # Aero v0.5 additive watch/activity history table (non-destructive, zero cookies/passwords).
                    conn.execute(
                        "CREATE TABLE IF NOT EXISTS watch_history ("
                        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                        "kind TEXT NOT NULL, "
                        "title TEXT NOT NULL, "
                        "target TEXT NOT NULL, "
                        "position_sec INTEGER NOT NULL DEFAULT 0, "
                        "app TEXT NOT NULL DEFAULT '', "
                        "ts REAL NOT NULL)"
                    )
                    conn.execute(
                        "CREATE INDEX IF NOT EXISTS idx_watch_history_kind_ts ON watch_history(kind, ts DESC)"
                    )
                    # Aero 3.0 Phase 4A: local Smart Calendar + Job Application Tracker (manual apply only).
                    conn.execute(
                        "CREATE TABLE IF NOT EXISTS calendar_events ("
                        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                        "title TEXT NOT NULL, "
                        "start_ts REAL NOT NULL, "
                        "end_ts REAL NOT NULL, "
                        "location TEXT NOT NULL DEFAULT '', "
                        "notes TEXT NOT NULL DEFAULT '', "
                        "status TEXT NOT NULL DEFAULT 'scheduled', "
                        "created_ts REAL NOT NULL)"
                    )
                    conn.execute(
                        "CREATE INDEX IF NOT EXISTS idx_calendar_events_start ON calendar_events(start_ts ASC, status)"
                    )
                    conn.execute(
                        "CREATE TABLE IF NOT EXISTS job_applications ("
                        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                        "company TEXT NOT NULL, "
                        "role TEXT NOT NULL, "
                        "location TEXT NOT NULL DEFAULT '', "
                        "platform TEXT NOT NULL DEFAULT '', "
                        "url TEXT NOT NULL DEFAULT '', "
                        "status TEXT NOT NULL DEFAULT 'shortlisted', "
                        "applied_ts REAL, "
                        "next_followup_ts REAL, "
                        "notes TEXT NOT NULL DEFAULT '', "
                        "updated_ts REAL NOT NULL)"
                    )
                    conn.execute(
                        "CREATE INDEX IF NOT EXISTS idx_job_applications_status ON job_applications(status, next_followup_ts)"
                    )
                    # Safe additive migration for resume_version, email_status, dedupe_key, application_state, confirmation_id, cover_letter_path, answers_json.
                    ja_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(job_applications)").fetchall()}
                    for col_name, col_def in (
                        ("resume_version", "TEXT NOT NULL DEFAULT ''"),
                        ("email_status", "TEXT NOT NULL DEFAULT 'none'"),
                        ("dedupe_key", "TEXT NOT NULL DEFAULT ''"),
                        ("application_state", "TEXT NOT NULL DEFAULT 'none'"),
                        ("confirmation_id", "TEXT NOT NULL DEFAULT ''"),
                        ("cover_letter_path", "TEXT NOT NULL DEFAULT ''"),
                        ("answers_json", "TEXT NOT NULL DEFAULT '{}'"),
                    ):
                        if col_name not in ja_cols:
                            conn.execute(f"ALTER TABLE job_applications ADD COLUMN {col_name} {col_def}")
                    conn.execute(
                        "CREATE TABLE IF NOT EXISTS application_audit_log ("
                        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                        "ts REAL NOT NULL, "
                        "day_key TEXT NOT NULL, "
                        "job_id INTEGER, "
                        "dedupe_key TEXT NOT NULL DEFAULT '', "
                        "company TEXT NOT NULL DEFAULT '', "
                        "role TEXT NOT NULL DEFAULT '', "
                        "channel TEXT NOT NULL DEFAULT '', "
                        "source TEXT NOT NULL DEFAULT '', "
                        "url TEXT NOT NULL DEFAULT '', "
                        "state TEXT NOT NULL, "
                        "resume_version TEXT NOT NULL DEFAULT '', "
                        "cover_letter_path TEXT NOT NULL DEFAULT '', "
                        "recipient TEXT NOT NULL DEFAULT '', "
                        "confirmation_id TEXT NOT NULL DEFAULT '', "
                        "message_id TEXT NOT NULL DEFAULT '', "
                        "policy_hash TEXT NOT NULL DEFAULT '', "
                        "error_detail TEXT NOT NULL DEFAULT '', "
                        "evidence_json TEXT NOT NULL DEFAULT '{}')"
                    )
                    conn.execute(
                        "CREATE INDEX IF NOT EXISTS idx_app_audit_day_state ON application_audit_log(day_key, state, ts DESC)"
                    )
                    conn.execute(
                        "CREATE TABLE IF NOT EXISTS discovered_jobs ("
                        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                        "dedupe_key TEXT UNIQUE NOT NULL, "
                        "title TEXT NOT NULL, "
                        "company TEXT NOT NULL DEFAULT '', "
                        "location TEXT NOT NULL DEFAULT '', "
                        "experience TEXT NOT NULL DEFAULT '', "
                        "salary TEXT NOT NULL DEFAULT '', "
                        "est_monthly_inr INTEGER, "
                        "required_skills_json TEXT NOT NULL DEFAULT '[]', "
                        "date_posted TEXT NOT NULL DEFAULT '', "
                        "url TEXT NOT NULL DEFAULT '', "
                        "application_method TEXT NOT NULL DEFAULT 'manual_portal', "
                        "source TEXT NOT NULL DEFAULT 'user_url', "
                        "category TEXT NOT NULL DEFAULT 'general', "
                        "description TEXT NOT NULL DEFAULT '', "
                        "match_score REAL NOT NULL DEFAULT 0.0, "
                        "missing_skills_json TEXT NOT NULL DEFAULT '[]', "
                        "scam_flags_json TEXT NOT NULL DEFAULT '[]', "
                        "recommendation_reason TEXT NOT NULL DEFAULT '', "
                        "discovered_ts REAL NOT NULL)"
                    )
                    conn.execute(
                        "CREATE INDEX IF NOT EXISTS idx_discovered_jobs_score ON discovered_jobs(match_score DESC, discovered_ts DESC)"
                    )
                    conn.execute(
                        "CREATE TABLE IF NOT EXISTS credential_bindings ("
                        "binding_id TEXT PRIMARY KEY, "
                        "target_kind TEXT NOT NULL, "
                        "display_name TEXT NOT NULL, "
                        "exact_origin TEXT NOT NULL DEFAULT '', "
                        "login_host TEXT NOT NULL DEFAULT '', "
                        "approved_subdomains_json TEXT NOT NULL DEFAULT '[]', "
                        "exe_path TEXT NOT NULL DEFAULT '', "
                        "exe_sha256 TEXT NOT NULL DEFAULT '', "
                        "form_fingerprint TEXT NOT NULL DEFAULT '', "
                        "vault_stored INTEGER NOT NULL DEFAULT 0, "
                        "remember_authorized INTEGER NOT NULL DEFAULT 0, "
                        "risk_tier TEXT NOT NULL DEFAULT 'standard', "
                        "disabled INTEGER NOT NULL DEFAULT 0, "
                        "created_at REAL NOT NULL, "
                        "last_used_at REAL, "
                        "last_verified_at REAL)"
                    )
                    conn.execute(
                        "CREATE INDEX IF NOT EXISTS idx_cred_bindings_kind_host ON credential_bindings(target_kind, login_host, disabled)"
                    )
                    # Additive capability-gap log schema (Item 1).
                    from .capability_gaps import ensure_gap_schema

                    ensure_gap_schema(conn)
            except Exception:
                pass

    def queue_approval(
        self,
        source: str,
        action_json: str,
        summary: str,
        *,
        ttl_s: float = 3600.0,
        app_context: str = "",
    ) -> tuple[bool, str]:
        """Enqueue a pending confirmation item with TTL and secret blocking."""
        import uuid

        src = _NORM_WS.sub(" ", (source or "aero").strip())[:60] or "aero"
        sum_clean = _NORM_WS.sub(" ", (summary or "").strip())[:240]
        raw_action = (action_json or "").strip()
        if not sum_clean or not raw_action:
            return False, "Missing approval summary or action payload."
        if is_sensitive_memory(sum_clean, raw_action):
            return False, "Refused to queue secret or credential in approval inbox."
        aid = uuid.uuid4().hex[:8]
        now = time.time()
        exp = now + max(10.0, min(86400.0, float(ttl_s)))
        app_clean = _NORM_WS.sub(" ", (app_context or "").strip())[:80]
        with self._lock:
            try:
                with self._db() as conn:
                    conn.execute(
                        "INSERT INTO approvals(id, source, action_json, summary, created_at, expires_at, status, app_context) "
                        "VALUES(?, ?, ?, ?, ?, ?, 'pending', ?)",
                        (aid, src, scrub_secrets(raw_action)[:4000], scrub_secrets(sum_clean), now, exp, app_clean),
                    )
            except Exception as exc:
                return False, f"Approval queue write failed: {exc}"
        return True, aid

    def expire_stale_approvals(self, *, now: float | None = None) -> int:
        ts = time.time() if now is None else float(now)
        with self._lock:
            try:
                with self._db() as conn:
                    cur = conn.execute(
                        "UPDATE approvals SET status='expired', decided_at=? WHERE status='pending' AND expires_at<=?",
                        (ts, ts),
                    )
                    return int(cur.rowcount or 0)
            except Exception:
                return 0

    def list_approvals(self, *, status: str = "pending", include_expired: bool = False, limit: int = 50) -> list[dict[str, object]]:
        self.expire_stale_approvals()
        with self._lock:
            try:
                with self._db() as conn:
                    if include_expired or status == "all":
                        rows = conn.execute(
                            "SELECT id, source, action_json, summary, created_at, expires_at, status, decided_at, app_context "
                            "FROM approvals ORDER BY created_at DESC LIMIT ?",
                            (max(1, min(200, int(limit))),),
                        ).fetchall()
                    else:
                        rows = conn.execute(
                            "SELECT id, source, action_json, summary, created_at, expires_at, status, decided_at, app_context "
                            "FROM approvals WHERE status=? ORDER BY created_at ASC LIMIT ?",
                            (status, max(1, min(200, int(limit)))),
                        ).fetchall()
                return [
                    {
                        "id": str(r[0]),
                        "source": str(r[1]),
                        "action_json": str(r[2]),
                        "summary": str(r[3]),
                        "created_at": float(r[4]),
                        "expires_at": float(r[5]),
                        "status": str(r[6]),
                        "decided_at": float(r[7]) if r[7] is not None else None,
                        "app_context": str(r[8]),
                    }
                    for r in rows
                ]
            except Exception:
                return []

    def get_approval(self, approval_id: str) -> dict[str, object] | None:
        self.expire_stale_approvals()
        aid = (approval_id or "").strip()
        if not aid:
            return None
        with self._lock:
            try:
                with self._db() as conn:
                    r = conn.execute(
                        "SELECT id, source, action_json, summary, created_at, expires_at, status, decided_at, app_context "
                        "FROM approvals WHERE id=?",
                        (aid,),
                    ).fetchone()
                if not r:
                    return None
                return {
                    "id": str(r[0]),
                    "source": str(r[1]),
                    "action_json": str(r[2]),
                    "summary": str(r[3]),
                    "created_at": float(r[4]),
                    "expires_at": float(r[5]),
                    "status": str(r[6]),
                    "decided_at": float(r[7]) if r[7] is not None else None,
                    "app_context": str(r[8]),
                }
            except Exception:
                return None

    def claim_approval(self, approval_id: str, decision: str) -> tuple[bool, dict[str, object] | None, str]:
        """Atomically transition a non-expired pending approval to 'approved' or 'denied' (single-consume)."""
        aid = (approval_id or "").strip()
        dec = (decision or "").strip().lower()
        if dec not in {"approved", "denied"}:
            return False, None, f"Invalid decision '{decision}'."
        now = time.time()
        with self._lock:
            try:
                with self._db() as conn:
                    conn.execute(
                        "UPDATE approvals SET status='expired', decided_at=? WHERE status='pending' AND expires_at<=?",
                        (now, now),
                    )
                    cur = conn.execute(
                        "UPDATE approvals SET status=?, decided_at=? WHERE id=? AND status='pending' AND expires_at>?",
                        (dec, now, aid, now),
                    )
                    if (cur.rowcount or 0) != 1:
                        row = conn.execute("SELECT status FROM approvals WHERE id=?", (aid,)).fetchone()
                        if not row:
                            return False, None, f"Approval '{aid}' not found."
                        return False, None, f"Approval '{aid}' is already {row[0]}."
                    r = conn.execute(
                        "SELECT id, source, action_json, summary, created_at, expires_at, status, decided_at, app_context "
                        "FROM approvals WHERE id=?",
                        (aid,),
                    ).fetchone()
                item = {
                    "id": str(r[0]),
                    "source": str(r[1]),
                    "action_json": str(r[2]),
                    "summary": str(r[3]),
                    "created_at": float(r[4]),
                    "expires_at": float(r[5]),
                    "status": str(r[6]),
                    "decided_at": float(r[7]) if r[7] is not None else None,
                    "app_context": str(r[8]),
                }
                return True, item, dec
            except Exception as exc:
                return False, None, f"Approval update failed: {exc}"

    def update_approval_action(
        self,
        approval_id: str,
        new_action_payload: dict[str, object],
        *,
        summary: str = "",
    ) -> tuple[bool, dict[str, object] | None, str]:
        """Update a pending non-expired approval's exact action payload (remains pending; requires fresh approval)."""
        import json as _json

        aid = (approval_id or "").strip()
        if not aid or not isinstance(new_action_payload, dict):
            return False, None, "Invalid approval edit request."
        now = time.time()
        raw_action = scrub_secrets(_json.dumps(new_action_payload, ensure_ascii=False, sort_keys=True))[:4000]
        sum_clean = scrub_secrets(" ".join((summary or "").split()).strip())[:240]
        with self._lock:
            try:
                with self._db() as conn:
                    conn.execute(
                        "UPDATE approvals SET status='expired', decided_at=? WHERE status='pending' AND expires_at<=?",
                        (now, now),
                    )
                    if sum_clean:
                        cur = conn.execute(
                            "UPDATE approvals SET action_json=?, summary=? WHERE id=? AND status='pending' AND expires_at>?",
                            (raw_action, sum_clean, aid, now),
                        )
                    else:
                        cur = conn.execute(
                            "UPDATE approvals SET action_json=? WHERE id=? AND status='pending' AND expires_at>?",
                            (raw_action, aid, now),
                        )
                    if (cur.rowcount or 0) != 1:
                        row = conn.execute("SELECT status FROM approvals WHERE id=?", (aid,)).fetchone()
                        if not row:
                            return False, None, f"Approval '{aid}' not found."
                        return False, None, f"Approval '{aid}' is {row[0]} and cannot be edited."
                    r = conn.execute(
                        "SELECT id, source, action_json, summary, created_at, expires_at, status, decided_at, app_context "
                        "FROM approvals WHERE id=?",
                        (aid,),
                    ).fetchone()
                return True, {
                    "id": str(r[0]),
                    "source": str(r[1]),
                    "action_json": str(r[2]),
                    "summary": str(r[3]),
                    "created_at": float(r[4]),
                    "expires_at": float(r[5]),
                    "status": str(r[6]),
                    "decided_at": float(r[7]) if r[7] is not None else None,
                    "app_context": str(r[8]),
                }, "updated"
            except Exception as exc:
                return False, None, f"Approval edit failed: {exc}"

    def log_playbook_run(self, playbook: str, ok: bool, summary: str, steps: list[dict[str, object]]) -> None:
        import json

        name = _norm_key(playbook) or "unknown"
        with self._lock:
            try:
                with self._db() as conn:
                    conn.execute(
                        "INSERT INTO playbook_runs(playbook, ts, ok, summary, steps_json) VALUES(?, ?, ?, ?, ?)",
                        (name, time.time(), 1 if ok else 0, scrub_secrets((summary or "")[:240]), json.dumps(steps, ensure_ascii=False)[:6000]),
                    )
                    conn.execute(
                        "DELETE FROM playbook_runs WHERE id NOT IN (SELECT id FROM playbook_runs ORDER BY id DESC LIMIT 100)"
                    )
            except Exception:
                pass

    def recent_playbook_runs(self, limit: int = 20) -> list[dict[str, object]]:
        import json

        with self._lock:
            try:
                with self._db() as conn:
                    rows = conn.execute(
                        "SELECT id, playbook, ts, ok, summary, steps_json FROM playbook_runs ORDER BY id DESC LIMIT ?",
                        (max(1, min(100, int(limit))),),
                    ).fetchall()
                out: list[dict[str, object]] = []
                for r in rows:
                    try:
                        steps = json.loads(str(r[5]))
                    except Exception:
                        steps = []
                    out.append({
                        "id": int(r[0]),
                        "playbook": str(r[1]),
                        "ts": float(r[2]),
                        "ok": bool(r[3]),
                        "summary": str(r[4]),
                        "steps": steps,
                    })
                return out
            except Exception:
                return []

    def save_timer(self, timer_id: str, fire_at: float, seconds: int, message: str) -> None:
        tid = (timer_id or "").strip()
        if not tid:
            return
        with self._lock:
            try:
                with self._db() as conn:
                    conn.execute(
                        "INSERT INTO timers(timer_id, fire_at, seconds, message) VALUES(?, ?, ?, ?) "
                        "ON CONFLICT(timer_id) DO UPDATE SET fire_at=excluded.fire_at, seconds=excluded.seconds, message=excluded.message",
                        (tid, float(fire_at), int(seconds), scrub_secrets((message or "")[:240])),
                    )
            except Exception:
                pass

    def delete_timer(self, timer_id: str) -> None:
        tid = (timer_id or "").strip()
        if not tid:
            return
        with self._lock:
            try:
                with self._db() as conn:
                    conn.execute("DELETE FROM timers WHERE timer_id=?", (tid,))
            except Exception:
                pass

    def list_timers(self) -> list[tuple[str, float, int, str]]:
        with self._lock:
            try:
                with self._db() as conn:
                    rows = conn.execute(
                        "SELECT timer_id, fire_at, seconds, message FROM timers ORDER BY fire_at ASC"
                    ).fetchall()
                return [(str(tid), float(fa), int(sec), str(msg)) for tid, fa, sec, msg in rows]
            except Exception:
                return []

    def remember_fact(self, key: str, value: str, *, category: str = "fact", source: str = "user_stated", confidence: float | None = None, ttl_s: float | None = None, derived_from: str = "") -> tuple[bool, str]:
        from .memory_writer import write_fact

        return write_fact(
            self,
            key,
            value,
            category=category,
            source=source,
            confidence=confidence,
            ttl_s=ttl_s,
            derived_from=derived_from,
        )

    def save_macro(self, trigger: str, actions_text: str) -> tuple[bool, str]:
        t = _norm_key(trigger)
        act = _NORM_WS.sub(" ", (actions_text or "").strip())
        if not t or not act:
            return False, "Missing shortcut trigger or command."
        if t in {"exit", "quit", "voice", "standby", "shutdown", "restart", "go to sleep", "stop listening"}:
            return False, f"Cannot override reserved command '{t}'."
        return self.remember_fact(t, act, category="macro")

    def resolve_macro(self, text: str) -> tuple[str, str] | None:
        t = _norm_key(text)
        if not t:
            return None
        with self._lock:
            try:
                with self._db() as conn:
                    row = conn.execute(
                        "SELECT key, value FROM facts WHERE category='macro' AND key=?",
                        (t,),
                    ).fetchone()
                    if row:
                        return str(row[0]), str(row[1])
            except Exception:
                return None
        return None

    def recall_fact(self, query: str) -> tuple[str, str, str] | None:
        """Return (key, value, category) matching query cleanly, else None."""
        q = _norm_key(query)
        if not q:
            return None
        with self._lock:
            try:
                with self._db() as conn:
                    rows = conn.execute(
                        "SELECT key, value, category FROM facts ORDER BY updated_at DESC"
                    ).fetchall()
            except Exception:
                return None
        if not rows:
            return None
        for k, v, cat in rows:
            if k == q:
                return str(k), str(v), str(cat)
        for k, v, cat in rows:
            if q in k or k in q:
                return str(k), str(v), str(cat)
        keys = [str(r[0]) for r in rows]
        close = difflib.get_close_matches(q, keys, n=1, cutoff=0.72)
        if close:
            for k, v, cat in rows:
                if k == close[0]:
                    return str(k), str(v), str(cat)
        return None

    def list_facts(self, *, category: str | None = None, limit: int = 20) -> list[tuple[str, str, str]]:
        with self._lock:
            try:
                with self._db() as conn:
                    if category:
                        rows = conn.execute(
                            "SELECT key, value, category FROM facts WHERE category=? ORDER BY updated_at DESC LIMIT ?",
                            (category, max(1, int(limit))),
                        ).fetchall()
                    else:
                        rows = conn.execute(
                            "SELECT key, value, category FROM facts ORDER BY updated_at DESC LIMIT ?",
                            (max(1, int(limit)),),
                        ).fetchall()
                return [(str(k), str(v), str(c)) for k, v, c in rows]
            except Exception:
                return []

    def forget(self, target: str) -> tuple[bool, str]:
        from .memory_writer import forget_with_derived

        ok, msg, _counts = forget_with_derived(self, target, actor="memory")
        return ok, msg

    def log_episode(
        self,
        command: str,
        outcome: str,
        *,
        app: str = "",
        turn_id: str = "",
        task_id: str = "",
    ) -> None:
        raw_cmd = _NORM_WS.sub(" ", (command or "").strip())[:140]
        raw_out = _NORM_WS.sub(" ", (outcome or "").strip())[:160]
        cmd = scrub_secrets(raw_cmd)[:140]
        out = scrub_secrets(raw_out)[:160]
        app_clean = _NORM_WS.sub(" ", (app or "").strip())[:60]
        tid_turn = scrub_secrets(str(turn_id or "").strip())[:32]
        tid_task = scrub_secrets(str(task_id or "").strip())[:64]
        if not cmd or not out:
            return
        low = cmd.lower()
        if low.startswith(("set key ", "save key ")) or is_sensitive_memory(raw_cmd, raw_out):
            return
        now = time.time()
        with self._lock:
            try:
                with self._db() as conn:
                    cur = conn.execute(
                        "INSERT INTO episodes(ts, command, outcome, app, turn_id, task_id) VALUES(?, ?, ?, ?, ?, ?)",
                        (now, cmd, out, app_clean, tid_turn, tid_task),
                    )
                    eid = int(cur.lastrowid or 0)
                    try:
                        conn.execute("DELETE FROM memory_fts WHERE layer='episode' AND ref_id=?", (str(eid),))
                        conn.execute(
                            "INSERT INTO memory_fts(layer, ref_id, title, body) VALUES('episode', ?, ?, ?)",
                            (str(eid), cmd, f"{out} {app_clean}"),
                        )
                    except sqlite3.OperationalError:
                        pass
                    conn.execute(
                        "DELETE FROM episodes WHERE id NOT IN (SELECT id FROM episodes ORDER BY id DESC LIMIT ?)",
                        (self.max_episodes,),
                    )
            except Exception:
                pass

    def recent_episodes(
        self,
        limit: int = 4,
        *,
        app: str = "",
        days: float | None = None,
        include_ts: bool = False,
    ) -> list[tuple[str, ...]]:
        """Return recent episodes; backward-compatible (command, outcome, app) tuples by default."""
        clauses: list[str] = []
        params: list[object] = []
        app_q = str(app or "").strip().lower()
        if app_q:
            clauses.append("LOWER(app) LIKE ? ESCAPE '\\'")
            params.append(f"%{_like_escape(app_q)}%")
        if days is not None:
            cutoff = time.time() - max(0.0, float(days)) * 86400.0
            clauses.append("ts >= ?")
            params.append(cutoff)
        where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        sel_cols = "ts, command, outcome, app" if include_ts else "command, outcome, app"
        params.append(max(1, int(limit)))
        with self._lock:
            try:
                with self._db() as conn:
                    rows = conn.execute(
                        f"SELECT {sel_cols} FROM episodes{where_sql} ORDER BY id DESC LIMIT ?",
                        tuple(params),
                    ).fetchall()
                if include_ts:
                    return [(float(ts), str(c), str(o), str(a)) for ts, c, o, a in reversed(rows)]
                return [(str(c), str(o), str(a)) for c, o, a in reversed(rows)]
            except Exception:
                return []

    def memory_stats(self) -> dict[str, object]:
        """Read-only storage metrics: DB size, table row counts, FTS5 status & expired-TTL facts."""
        tables = ("facts", "episodes", "mission_summaries", "projects", "learning_failures", "learning_patterns")
        counts: dict[str, int] = {t: 0 for t in tables}
        fts5_ok = False
        expired_ttl = 0
        size_bytes = self.path.stat().st_size if self.path.is_file() else 0
        now_ts = time.time()
        with self._lock:
            try:
                with self._db() as conn:
                    existing = {
                        str(r[0])
                        for r in conn.execute("SELECT name FROM sqlite_master WHERE type IN ('table', 'view')").fetchall()
                    }
                    for t in tables:
                        if t in existing:
                            counts[t] = int(conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0])
                    fts5_ok = "memory_fts" in existing
                    if "facts" in existing:
                        fcols = {str(r[1]) for r in conn.execute("PRAGMA table_info(facts)").fetchall()}
                        if {"source", "expires_at"}.issubset(fcols):
                            expired_ttl = int(
                                conn.execute(
                                    "SELECT COUNT(*) FROM facts WHERE source != 'user_stated' AND expires_at IS NOT NULL AND expires_at <= ?",
                                    (now_ts,),
                                ).fetchone()[0]
                            )
            except Exception:
                pass
        return {
            "path": str(self.path),
            "db_size_bytes": int(size_bytes),
            "counts": counts,
            "fts5_available": fts5_ok,
            "expired_ttl_facts": expired_ttl,
        }

    def record_watch(
        self,
        kind: str,
        title: str,
        target: str,
        *,
        position_sec: int = 0,
        app: str = "",
        ts: float | None = None,
    ) -> bool:
        """Record or refresh a watched video, opened media file, site, or project entry safely."""
        k = (kind or "video").strip().lower()
        if k not in {"video", "file", "site", "project"}:
            return False
        raw_title = _NORM_WS.sub(" ", (title or "").strip())[:180]
        raw_target = (target or "").strip()[:1000]
        if not raw_target:
            return False
        if k == "video" and not raw_target.lower().startswith(("http://", "https://")) and not Path(raw_target).suffix:
            return False
        if is_sensitive_memory(raw_title, raw_target):
            return False
        clean_title = scrub_secrets(raw_title or raw_target)[:180]
        clean_target = scrub_secrets(raw_target)[:1000]
        clean_app = _NORM_WS.sub(" ", (app or "").strip())[:60]
        pos = max(0, int(position_sec or 0))
        now = float(ts) if ts is not None else time.time()
        with self._lock:
            try:
                with self._db() as conn:
                    prev = conn.execute(
                        "SELECT id, ts FROM watch_history WHERE kind=? AND target=? ORDER BY ts DESC LIMIT 1",
                        (k, clean_target),
                    ).fetchone()
                    if prev and (now - float(prev[1])) <= 1800.0:
                        conn.execute(
                            "UPDATE watch_history SET title=?, position_sec=?, app=?, ts=? WHERE id=?",
                            (clean_title, pos, clean_app, now, int(prev[0])),
                        )
                    else:
                        conn.execute(
                            "INSERT INTO watch_history(kind, title, target, position_sec, app, ts) VALUES(?, ?, ?, ?, ?, ?)",
                            (k, clean_title, clean_target, pos, clean_app, now),
                        )
                    conn.execute(
                        "DELETE FROM watch_history WHERE id NOT IN (SELECT id FROM watch_history ORDER BY ts DESC LIMIT 500)"
                    )
                return True
            except Exception:
                return False

    def list_watch_history(self, *, kind: str = "", limit: int = 15) -> list[dict[str, object]]:
        """List recent watch/activity history entries newest first."""
        k = (kind or "").strip().lower()
        cap = max(1, min(100, int(limit)))
        with self._lock:
            try:
                with self._db() as conn:
                    if k:
                        rows = conn.execute(
                            "SELECT id, kind, title, target, position_sec, app, ts FROM watch_history "
                            "WHERE kind=? ORDER BY ts DESC LIMIT ?",
                            (k, cap),
                        ).fetchall()
                    else:
                        rows = conn.execute(
                            "SELECT id, kind, title, target, position_sec, app, ts FROM watch_history "
                            "ORDER BY ts DESC LIMIT ?",
                            (cap,),
                        ).fetchall()
                return [
                    {
                        "id": int(r[0]),
                        "kind": str(r[1]),
                        "title": str(r[2]),
                        "target": str(r[3]),
                        "position_sec": int(r[4] or 0),
                        "app": str(r[5]),
                        "ts": float(r[6]),
                    }
                    for r in rows
                ]
            except Exception:
                return []

    def get_latest_watch(
        self,
        *,
        kind: str = "video",
        day_offset: int | None = None,
        query: str = "",
        now_ts: float | None = None,
    ) -> dict[str, object] | None:
        """Return newest watch entry matching kind/query, preferring local calendar day when day_offset is set."""
        import datetime as _dt

        k = (kind or "").strip().lower()
        q_low = " ".join((query or "").lower().split()).strip()
        rows = self.list_watch_history(kind=k, limit=100)
        if not rows and k == "video":
            rows = self.list_watch_history(kind="file", limit=100)
        if q_low:
            rows = [r for r in rows if q_low in str(r["title"]).lower() or q_low in str(r["target"]).lower()]
        if not rows:
            return None
        if day_offset is not None:
            ref = _dt.datetime.fromtimestamp(now_ts if now_ts is not None else time.time()).astimezone()
            target_day = (ref.date() - _dt.timedelta(days=max(0, int(day_offset))))
            day_hits = [
                r for r in rows
                if _dt.datetime.fromtimestamp(float(r["ts"])).astimezone().date() == target_day
            ]
            if day_hits:
                return {**day_hits[0], "exact_day": True}
            return {**rows[0], "exact_day": False}
        return {**rows[0], "exact_day": True}

    def format_context(self, query: str = "", *, fact_limit: int = 6, ep_limit: int = 3) -> str:
        """Build a compact prompt-ready memory summary (user facts, shortcuts, and recent episodes)."""
        lines: list[str] = []
        facts = self.list_facts(category="fact", limit=24)
        if facts:
            q_words = {w for w in re.findall(r"[a-z0-9]{3,}", (query or "").lower())}
            scored = sorted(
                facts,
                key=lambda item: (len(q_words & set(re.findall(r"[a-z0-9]{3,}", f"{item[0]} {item[1]}".lower()))),),
                reverse=True,
            )
            chosen = scored[:fact_limit]
            lines.append("Saved memory: " + "; ".join(f"{k}={v}" for k, v, _ in chosen))
        macros = self.list_facts(category="macro", limit=4)
        if macros:
            lines.append("Shortcuts: " + "; ".join(f"{k}->{v}" for k, v, _ in macros))
        eps = self.recent_episodes(limit=ep_limit)
        if eps:
            lines.append("Past history: " + " | ".join(f"{c} -> {o}" for c, o, _ in eps))
        joined = "\n".join(lines)
        return joined[:450] if len(joined) > 450 else joined

    def log_audit(
        self,
        source: str = "",
        action: str = "",
        target: str = "",
        permission: str = "",
        ok: bool = True,
        verifier: str = "",
        model_used: str = "",
        duration_ms: int = 0,
        detail: str = "",
        *,
        ts: float | None = None,
        turn_id: str = "",
        task_id: str = "",
        max_audit_rows: int = 2000,
    ) -> int:
        """Append a secret-scrubbed entry to action_audit and return its row id."""
        act = scrub_audit_detail(_NORM_WS.sub(" ", (action or "").strip()), max_chars=80) or "unknown"
        tgt = scrub_audit_detail(_NORM_WS.sub(" ", (target or "").strip()), max_chars=240)
        perm = (permission or "").strip().lower()
        if perm not in PERMISSION_LEVELS:
            perm = classify_action_permission(act, target or "")
        src = scrub_audit_detail(_NORM_WS.sub(" ", (source or "aero").strip()), max_chars=60) or "aero"
        ver = scrub_audit_detail(_NORM_WS.sub(" ", (verifier or "").strip()), max_chars=120)
        mod = scrub_audit_detail(_NORM_WS.sub(" ", (model_used or "").strip()), max_chars=80)
        det = scrub_audit_detail(detail, max_chars=500)
        tid_turn = scrub_audit_detail(str(turn_id or "").strip(), max_chars=32)
        tid_task = scrub_audit_detail(str(task_id or "").strip(), max_chars=64)
        dur = max(0, int(duration_ms or 0))
        now = time.time() if ts is None else float(ts)
        with self._lock:
            try:
                with self._db() as conn:
                    cur = conn.execute(
                        "INSERT INTO action_audit(ts, source, action, target, permission, ok, verifier, model_used, duration_ms, detail, turn_id, task_id) "
                        "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (now, src, act, tgt, perm, 1 if ok else 0, ver, mod, dur, det, tid_turn, tid_task),
                    )
                    row_id = int(cur.lastrowid or 0)
                    keep = max(0, int(max_audit_rows))
                    if keep > 0 and row_id > keep and (row_id % 200 == 0):
                        conn.execute(
                            "DELETE FROM action_audit WHERE id NOT IN ("
                            "SELECT id FROM action_audit ORDER BY id DESC LIMIT ?"
                            ")",
                            (keep,),
                        )
                    return row_id
            except Exception:
                return 0

    def list_audit(
        self,
        limit: int = 30,
        action: str | None = None,
        ok: bool | None = None,
        permission: str | None = None,
        *,
        offset: int = 0,
    ) -> list[dict[str, object]]:
        """Query action_audit rows newest-first with optional filters and offset pagination."""
        clauses: list[str] = []
        params: list[object] = []
        if action:
            clauses.append("action=?")
            params.append(str(action).strip())
        if ok is not None:
            clauses.append("ok=?")
            params.append(1 if ok else 0)
        if permission:
            clauses.append("permission=?")
            params.append(str(permission).strip().lower())
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        lim = max(1, min(500, int(limit)))
        off = max(0, int(offset))
        sql = (
            "SELECT id, ts, source, action, target, permission, ok, verifier, model_used, duration_ms, detail, turn_id, task_id "
            f"FROM action_audit{where} ORDER BY id DESC LIMIT ? OFFSET ?"
        )
        params.extend([lim, off])
        with self._lock:
            try:
                with self._db() as conn:
                    rows = conn.execute(sql, params).fetchall()
                return [
                    {
                        "id": int(r[0]),
                        "ts": float(r[1]),
                        "source": str(r[2]),
                        "action": str(r[3]),
                        "target": str(r[4]),
                        "permission": str(r[5]),
                        "ok": bool(r[6]),
                        "verifier": str(r[7]),
                        "model_used": str(r[8]),
                        "duration_ms": int(r[9]),
                        "detail": str(r[10]),
                        "turn_id": str(r[11] or ""),
                        "task_id": str(r[12] or ""),
                    }
                    for r in rows
                ]
            except Exception:
                return []

    def prune_audit(self, keep_last: int = 2000) -> int:
        """Delete oldest action_audit rows beyond keep_last and return deleted count."""
        keep = max(0, int(keep_last))
        with self._lock:
            try:
                with self._db() as conn:
                    if keep == 0:
                        cur = conn.execute("DELETE FROM action_audit")
                    else:
                        cur = conn.execute(
                            "DELETE FROM action_audit WHERE id NOT IN ("
                            "SELECT id FROM action_audit ORDER BY id DESC LIMIT ?"
                            ")",
                            (keep,),
                        )
                    return int(cur.rowcount or 0)
            except Exception:
                return 0

    def upsert_project(
        self,
        name: str,
        *,
        path: str = "",
        summary: str = "",
        last_task: str = "",
        next_step: str = "",
        decisions: list[str] | tuple[str, ...] | str | None = None,
        failures: list[str] | tuple[str, ...] | str | None = None,
    ) -> tuple[bool, str]:
        """Insert or partially update persistent project context while blocking secrets."""
        proj = _norm_project_name(name)
        if not proj:
            return False, "Missing project name."
        p_clean = (path or "").strip()[:260]
        sum_clean = _NORM_WS.sub(" ", (summary or "").strip())[:500]
        task_clean = _NORM_WS.sub(" ", (last_task or "").strip())[:300]
        next_clean = _NORM_WS.sub(" ", (next_step or "").strip())[:300]
        dec_list = None if decisions is None else _as_str_list(decisions)
        fail_list = None if failures is None else _as_str_list(failures)

        value_blob = "\n".join(
            [p_clean, sum_clean, task_clean, next_clean, *(dec_list or []), *(fail_list or [])]
        )
        if is_sensitive_memory(proj, value_blob) or _KV_SECRET_RE.search(value_blob):
            return False, "Refused to store secret or credential in project memory."

        now = time.time()
        with self._lock:
            try:
                with self._db() as conn:
                    existing = conn.execute(
                        "SELECT path, summary, last_task, next_step, decisions, failures FROM projects WHERE name=?",
                        (proj,),
                    ).fetchone()
                    if existing:
                        p_final = p_clean or str(existing[0])
                        sum_final = sum_clean or str(existing[1])
                        task_final = task_clean or str(existing[2])
                        next_final = next_clean or str(existing[3])
                        dec_final = _decode_str_list(existing[4]) if dec_list is None else dec_list
                        fail_final = _decode_str_list(existing[5]) if fail_list is None else fail_list
                    else:
                        p_final = p_clean
                        sum_final = sum_clean
                        task_final = task_clean
                        next_final = next_clean
                        dec_final = dec_list or []
                        fail_final = fail_list or []
                    conn.execute(
                        "INSERT INTO projects(name, path, summary, last_task, next_step, decisions, failures, updated_ts) "
                        "VALUES(?, ?, ?, ?, ?, ?, ?, ?) "
                        "ON CONFLICT(name) DO UPDATE SET "
                        "path=excluded.path, summary=excluded.summary, last_task=excluded.last_task, "
                        "next_step=excluded.next_step, decisions=excluded.decisions, "
                        "failures=excluded.failures, updated_ts=excluded.updated_ts",
                        (
                            proj,
                            p_final,
                            sum_final,
                            task_final,
                            next_final,
                            json.dumps(dec_final, ensure_ascii=False),
                            json.dumps(fail_final, ensure_ascii=False),
                            now,
                        ),
                    )
                return True, f"Saved project '{proj}'."
            except Exception as exc:
                return False, f"Project save failed: {exc}"

    def get_project(self, name: str) -> dict[str, object] | None:
        """Fetch a single project checkpoint by name."""
        proj = _norm_project_name(name)
        if not proj:
            return None
        with self._lock:
            try:
                with self._db() as conn:
                    r = conn.execute(
                        "SELECT name, path, summary, last_task, next_step, decisions, failures, updated_ts "
                        "FROM projects WHERE name=?",
                        (proj,),
                    ).fetchone()
                if not r:
                    return None
                return {
                    "name": str(r[0]),
                    "path": str(r[1]),
                    "summary": str(r[2]),
                    "last_task": str(r[3]),
                    "next_step": str(r[4]),
                    "decisions": _decode_str_list(r[5]),
                    "failures": _decode_str_list(r[6]),
                    "updated_ts": float(r[7]),
                }
            except Exception:
                return None

    def list_projects(self, limit: int = 20) -> list[dict[str, object]]:
        """List saved projects ordered by most recently updated."""
        with self._lock:
            try:
                with self._db() as conn:
                    rows = conn.execute(
                        "SELECT name, path, summary, last_task, next_step, decisions, failures, updated_ts "
                        "FROM projects ORDER BY updated_ts DESC LIMIT ?",
                        (max(1, min(200, int(limit))),),
                    ).fetchall()
                return [
                    {
                        "name": str(r[0]),
                        "path": str(r[1]),
                        "summary": str(r[2]),
                        "last_task": str(r[3]),
                        "next_step": str(r[4]),
                        "decisions": _decode_str_list(r[5]),
                        "failures": _decode_str_list(r[6]),
                        "updated_ts": float(r[7]),
                    }
                    for r in rows
                ]
            except Exception:
                return []

    def delete_project(self, name: str) -> tuple[bool, str]:
        """Delete a project checkpoint by name."""
        proj = _norm_project_name(name)
        if not proj:
            return False, "Specify a project name to delete."
        with self._lock:
            try:
                with self._db() as conn:
                    cur = conn.execute("DELETE FROM projects WHERE name=?", (proj,))
                    if (cur.rowcount or 0) > 0:
                        return True, f"Deleted project '{proj}'."
                    return False, f"No project matching '{proj}'."
            except Exception as exc:
                return False, f"Project delete failed: {exc}"

    def search_memory(self, query: str, limit: int = 12) -> list[dict[str, object]]:
        """Search facts, macros, episodes, projects, and action_audit with SQLite LIKE tokens."""
        raw_q = _NORM_WS.sub(" ", (query or "").strip()).lower()
        if not raw_q:
            return []
        tokens = list(dict.fromkeys(re.findall(r"[a-z0-9\u0900-\u097f_.-]{2,}", raw_q)))[:8]
        if not tokens:
            tokens = [raw_q]
        lim = max(1, min(100, int(limit)))
        scan_lim = max(24, lim * 4)
        likes = [f"%{_like_escape(tok)}%" for tok in tokens]
        kind_bonus = {"fact": 0.35, "macro": 0.3, "project": 0.4, "episode": 0.15, "audit": 0.1}

        def _where_like(cols: tuple[str, ...]) -> tuple[str, list[str]]:
            parts: list[str] = []
            params: list[str] = []
            for pat in likes:
                for col in cols:
                    parts.append(f"LOWER({col}) LIKE ? ESCAPE '\\'")
                    params.append(pat)
            return " OR ".join(parts), params

        def _score(key_text: str, body_text: str, kind: str) -> float:
            key_low = key_text.lower()
            full_low = f"{key_low} {body_text.lower()}"
            tok_hits = sum(1 for tok in tokens if tok in full_low)
            if tok_hits == 0:
                return 0.0
            key_hits = sum(1 for tok in tokens if tok in key_low)
            exact_key = 1.5 if raw_q == key_low else (0.8 if raw_q in key_low else 0.0)
            exact_body = 0.6 if raw_q in full_low else 0.0
            return tok_hits * 1.0 + key_hits * 0.6 + exact_key + exact_body + kind_bonus.get(kind, 0.0)

        hits: list[tuple[float, float, dict[str, object]]] = []
        with self._lock:
            try:
                with self._db() as conn:
                    w, p = _where_like(("key", "value"))
                    for k, v, cat, ts in conn.execute(
                        f"SELECT key, value, category, updated_at FROM facts WHERE {w} ORDER BY updated_at DESC LIMIT ?",
                        (*p, scan_lim),
                    ).fetchall():
                        kind = "macro" if str(cat) == "macro" else "fact"
                        key_s, val_s, ts_f = str(k), str(v), float(ts)
                        sc = _score(key_s, val_s, kind)
                        if sc > 0:
                            hits.append((sc, ts_f, {"kind": kind, "key": key_s, "text": val_s, "ts": ts_f}))

                    w, p = _where_like(("name", "path", "summary", "last_task", "next_step", "decisions", "failures"))
                    for name, path, summary, last_task, next_step, decs, fails, ts in conn.execute(
                        f"SELECT name, path, summary, last_task, next_step, decisions, failures, updated_ts FROM projects WHERE {w} ORDER BY updated_ts DESC LIMIT ?",
                        (*p, scan_lim),
                    ).fetchall():
                        key_s, ts_f = str(name), float(ts)
                        parts = [str(summary), str(last_task), str(next_step), str(path), *_decode_str_list(decs), *_decode_str_list(fails)]
                        body = " | ".join(x for x in parts if x)
                        sc = _score(key_s, body, "project")
                        if sc > 0:
                            hits.append((sc, ts_f, {"kind": "project", "key": key_s, "text": body[:300], "ts": ts_f}))

                    w, p = _where_like(("command", "outcome", "app"))
                    for eid, ts, cmd, out, app in conn.execute(
                        f"SELECT id, ts, command, outcome, app FROM episodes WHERE {w} ORDER BY id DESC LIMIT ?",
                        (*p, scan_lim),
                    ).fetchall():
                        key_s, body, ts_f = str(app) or f"episode:{eid}", f"{cmd} -> {out}", float(ts)
                        sc = _score(key_s, body, "episode")
                        if sc > 0:
                            hits.append((sc, ts_f, {"kind": "episode", "key": key_s, "text": body[:300], "ts": ts_f}))

                    w, p = _where_like(("action", "target", "detail", "source"))
                    for ts, act, tgt, perm, ok, det in conn.execute(
                        f"SELECT ts, action, target, permission, ok, detail FROM action_audit WHERE {w} ORDER BY id DESC LIMIT ?",
                        (*p, scan_lim),
                    ).fetchall():
                        key_s, ts_f = str(act), float(ts)
                        parts = [str(tgt), str(det), f"ok={bool(ok)}", str(perm)]
                        body = " | ".join(x for x in parts if x)
                        sc = _score(key_s, body, "audit")
                        if sc > 0:
                            hits.append((sc, ts_f, {"kind": "audit", "key": key_s, "text": body[:300], "ts": ts_f}))
            except Exception:
                return []

        hits.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in hits[:lim]]

    # --- Aero 3.0 Phase 4A: Smart Local Calendar ---
    def add_calendar_event(
        self,
        title: str,
        start_ts: float,
        end_ts: float,
        *,
        location: str = "",
        notes: str = "",
    ) -> tuple[bool, int | None, str]:
        clean_title = scrub_secrets(_NORM_WS.sub(" ", (title or "").strip()))[:160]
        if not clean_title:
            return False, None, "Event title is required."
        if float(end_ts) <= float(start_ts):
            return False, None, "Event end time must be after start time."
        clean_loc = scrub_secrets(_NORM_WS.sub(" ", (location or "").strip()))[:160]
        clean_notes = scrub_secrets((notes or "").strip())[:500]
        now = time.time()
        with self._lock:
            try:
                with self._db() as conn:
                    cur = conn.execute(
                        "INSERT INTO calendar_events(title, start_ts, end_ts, location, notes, status, created_ts) "
                        "VALUES(?, ?, ?, ?, ?, 'scheduled', ?)",
                        (clean_title, float(start_ts), float(end_ts), clean_loc, clean_notes, now),
                    )
                    eid = int(cur.lastrowid or 0)
                return True, eid, f"Added calendar event #{eid}: {clean_title}"
            except Exception as exc:
                return False, None, f"Calendar save failed: {type(exc).__name__}"

    def list_calendar_events(
        self,
        *,
        start_ts: float | None = None,
        end_ts: float | None = None,
        include_done: bool = False,
        limit: int = 50,
    ) -> list[dict[str, object]]:
        clauses: list[str] = []
        params: list[object] = []
        if start_ts is not None:
            clauses.append("end_ts > ?")
            params.append(float(start_ts))
        if end_ts is not None:
            clauses.append("start_ts < ?")
            params.append(float(end_ts))
        if not include_done:
            clauses.append("status = 'scheduled'")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        lim = max(1, min(200, int(limit)))
        with self._lock:
            try:
                with self._db() as conn:
                    rows = conn.execute(
                        f"SELECT id, title, start_ts, end_ts, location, notes, status, created_ts "
                        f"FROM calendar_events {where} ORDER BY start_ts ASC LIMIT ?",
                        (*params, lim),
                    ).fetchall()
                return [
                    {
                        "id": int(r[0]),
                        "title": str(r[1]),
                        "start_ts": float(r[2]),
                        "end_ts": float(r[3]),
                        "location": str(r[4]),
                        "notes": str(r[5]),
                        "status": str(r[6]),
                        "created_ts": float(r[7]),
                    }
                    for r in rows
                ]
            except Exception:
                return []

    def update_calendar_event_status(self, event_id: int, status: str) -> tuple[bool, str]:
        st = (status or "").strip().lower()
        if st not in {"scheduled", "done", "cancelled"}:
            return False, f"Invalid calendar status '{status}'."
        with self._lock:
            try:
                with self._db() as conn:
                    cur = conn.execute(
                        "UPDATE calendar_events SET status=? WHERE id=?",
                        (st, int(event_id)),
                    )
                    if (cur.rowcount or 0) != 1:
                        return False, f"Calendar event #{event_id} not found."
                return True, f"Calendar event #{event_id} marked {st}."
            except Exception as exc:
                return False, f"Calendar update failed: {type(exc).__name__}"

    # --- Aero 3.0 Phase 4A: Job Application Tracker (manual apply only) ---
    _JOB_STATUSES = frozenset({
        "discovered",
        "shortlisted",
        "resume_ready",
        "awaiting_approval",
        "submitted",
        "followup_due",
        "interview_scheduled",
        "rejected",
        "offer_received",
        # Legacy aliases preserved for backward compatibility:
        "applied",
        "interview",
        "offer",
        "withdrawn",
    })
    _SUBMITTED_EQUIV_STATUSES = frozenset({"submitted", "applied", "followup_due", "interview", "interview_scheduled", "offer", "offer_received"})

    @staticmethod
    def _validate_job_url(url: str) -> tuple[bool, str]:
        u = (url or "").strip()
        if not u:
            return True, ""
        low = u.lower()
        if not low.startswith("https://"):
            return False, "Only https:// job URLs (or blank) are allowed."
        return True, u[:400]

    def upsert_job_application(
        self,
        company: str,
        role: str,
        *,
        location: str = "",
        platform: str = "",
        url: str = "",
        status: str = "shortlisted",
        next_followup_ts: float | None = None,
        notes: str = "",
        resume_version: str = "",
        email_status: str = "",
        dedupe_key: str = "",
        prevent_duplicate_submission: bool = True,
    ) -> tuple[bool, int | None, str]:
        comp = scrub_secrets(_NORM_WS.sub(" ", (company or "").strip()))[:120]
        r_txt = scrub_secrets(_NORM_WS.sub(" ", (role or "").strip()))[:160]
        if not comp or not r_txt:
            return False, None, "Both company and role are required."
        st = (status or "shortlisted").strip().lower()
        if st not in self._JOB_STATUSES:
            return False, None, f"Invalid job status '{status}'. Allowed: {', '.join(sorted(self._JOB_STATUSES))}."
        ok_u, clean_url = self._validate_job_url(url)
        if not ok_u:
            return False, None, clean_url
        clean_loc = scrub_secrets(_NORM_WS.sub(" ", (location or "").strip()))[:120]
        clean_plat = _NORM_WS.sub(" ", (platform or "").strip().lower())[:40]
        clean_notes = scrub_secrets((notes or "").strip())[:500]
        clean_rv = scrub_secrets((resume_version or "").strip())[:120]
        clean_es = scrub_secrets((email_status or "none").strip().lower())[:40] or "none"
        clean_dk = (dedupe_key or "").strip()[:64]
        now = time.time()
        applied_ts = now if st in self._SUBMITTED_EQUIV_STATUSES else None
        with self._lock:
            try:
                with self._db() as conn:
                    existing = None
                    if clean_dk:
                        existing = conn.execute(
                            "SELECT id, applied_ts, status, resume_version, email_status FROM job_applications WHERE dedupe_key=? LIMIT 1",
                            (clean_dk,),
                        ).fetchone()
                    if existing is None:
                        existing = conn.execute(
                            "SELECT id, applied_ts, status, resume_version, email_status FROM job_applications WHERE LOWER(company)=LOWER(?) AND LOWER(role)=LOWER(?) LIMIT 1",
                            (comp, r_txt),
                        ).fetchone()
                    if existing:
                        jid = int(existing[0])
                        prev_st = str(existing[2] or "")
                        if prevent_duplicate_submission and st in {"submitted", "applied"} and prev_st in self._SUBMITTED_EQUIV_STATUSES:
                            return False, jid, f"Duplicate application prevented: job #{jid} ({comp} — {r_txt}) is already '{prev_st}'."
                        eff_applied = existing[1] if existing[1] is not None else applied_ts
                        eff_rv = clean_rv or str(existing[3] or "")
                        eff_es = clean_es if email_status else str(existing[4] or "none")
                        conn.execute(
                            "UPDATE job_applications SET location=?, platform=?, url=?, status=?, applied_ts=?, "
                            "next_followup_ts=?, notes=?, resume_version=?, email_status=?, dedupe_key=COALESCE(NULLIF(?, ''), dedupe_key), updated_ts=? WHERE id=?",
                            (clean_loc, clean_plat, clean_url, st, eff_applied, next_followup_ts, clean_notes, eff_rv, eff_es, clean_dk, now, jid),
                        )
                        return True, jid, f"Updated job #{jid}: {comp} — {r_txt} ({st})"
                    cur = conn.execute(
                        "INSERT INTO job_applications(company, role, location, platform, url, status, applied_ts, next_followup_ts, notes, resume_version, email_status, dedupe_key, updated_ts) "
                        "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (comp, r_txt, clean_loc, clean_plat, clean_url, st, applied_ts, next_followup_ts, clean_notes, clean_rv, clean_es, clean_dk, now),
                    )
                    jid = int(cur.lastrowid or 0)
                    return True, jid, f"Tracked job #{jid}: {comp} — {r_txt} ({st})"
            except Exception as exc:
                return False, None, f"Job tracker save failed: {type(exc).__name__}"

    def update_job_status(
        self,
        job_id: int,
        status: str,
        *,
        next_followup_ts: float | None = None,
        notes: str | None = None,
        resume_version: str | None = None,
        email_status: str | None = None,
    ) -> tuple[bool, str]:
        st = (status or "").strip().lower()
        if st not in self._JOB_STATUSES:
            return False, f"Invalid job status '{status}'."
        now = time.time()
        with self._lock:
            try:
                with self._db() as conn:
                    row = conn.execute(
                        "SELECT applied_ts, next_followup_ts, notes, resume_version, email_status FROM job_applications WHERE id=?",
                        (int(job_id),),
                    ).fetchone()
                    if not row:
                        return False, f"Job application #{job_id} not found."
                    eff_applied = row[0] if row[0] is not None else (now if st in self._SUBMITTED_EQUIV_STATUSES else None)
                    eff_fu = row[1] if next_followup_ts is None else float(next_followup_ts)
                    eff_notes = str(row[2]) if notes is None else scrub_secrets(notes.strip())[:500]
                    eff_rv = str(row[3] or "") if resume_version is None else scrub_secrets(resume_version.strip())[:120]
                    eff_es = str(row[4] or "none") if email_status is None else scrub_secrets(email_status.strip().lower())[:40]
                    conn.execute(
                        "UPDATE job_applications SET status=?, applied_ts=?, next_followup_ts=?, notes=?, resume_version=?, email_status=?, updated_ts=? WHERE id=?",
                        (st, eff_applied, eff_fu, eff_notes, eff_rv, eff_es, now, int(job_id)),
                    )
                return True, f"Job #{job_id} updated to {st}."
            except Exception as exc:
                return False, f"Job update failed: {type(exc).__name__}"

    def list_job_applications(
        self,
        *,
        status: str | None = None,
        due_before: float | None = None,
        limit: int = 50,
    ) -> list[dict[str, object]]:
        clauses: list[str] = []
        params: list[object] = []
        if status:
            clauses.append("status = ?")
            params.append(status.strip().lower())
        if due_before is not None:
            clauses.append("next_followup_ts IS NOT NULL AND next_followup_ts <= ? AND status NOT IN ('rejected','withdrawn','offer','offer_received')")
            params.append(float(due_before))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        lim = max(1, min(200, int(limit)))
        with self._lock:
            try:
                with self._db() as conn:
                    rows = conn.execute(
                        f"SELECT id, company, role, location, platform, url, status, applied_ts, next_followup_ts, notes, updated_ts, resume_version, email_status, dedupe_key "
                        f"FROM job_applications {where} ORDER BY updated_ts DESC LIMIT ?",
                        (*params, lim),
                    ).fetchall()
                return [
                    {
                        "id": int(r[0]),
                        "company": str(r[1]),
                        "role": str(r[2]),
                        "location": str(r[3]),
                        "platform": str(r[4]),
                        "url": str(r[5]),
                        "status": str(r[6]),
                        "applied_ts": float(r[7]) if r[7] is not None else None,
                        "next_followup_ts": float(r[8]) if r[8] is not None else None,
                        "notes": str(r[9]),
                        "updated_ts": float(r[10]),
                        "resume_version": str(r[11] or ""),
                        "email_status": str(r[12] or "none"),
                        "dedupe_key": str(r[13] or ""),
                    }
                    for r in rows
                ]
            except Exception:
                return []

    def upsert_discovered_job(self, job: dict[str, object]) -> tuple[bool, int | None, str]:
        """Persist a scored, deduplicated discovered job record cleanly."""
        dk = str(job.get("dedupe_key") or "").strip()[:64]
        title = scrub_secrets(str(job.get("title") or "").strip())[:160]
        if not dk or not title:
            return False, None, "dedupe_key and title are required."
        now = time.time()
        with self._lock:
            try:
                with self._db() as conn:
                    conn.execute(
                        """
                        INSERT INTO discovered_jobs(
                            dedupe_key, title, company, location, experience, salary, est_monthly_inr,
                            required_skills_json, date_posted, url, application_method, source, category,
                            description, match_score, missing_skills_json, scam_flags_json,
                            recommendation_reason, discovered_ts
                        ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(dedupe_key) DO UPDATE SET
                            match_score=excluded.match_score,
                            missing_skills_json=excluded.missing_skills_json,
                            scam_flags_json=excluded.scam_flags_json,
                            recommendation_reason=excluded.recommendation_reason,
                            salary=COALESCE(NULLIF(excluded.salary, ''), discovered_jobs.salary),
                            discovered_ts=excluded.discovered_ts
                        """,
                        (
                            dk,
                            title,
                            scrub_secrets(str(job.get("company") or ""))[:120],
                            scrub_secrets(str(job.get("location") or ""))[:120],
                            scrub_secrets(str(job.get("experience") or ""))[:80],
                            scrub_secrets(str(job.get("salary") or ""))[:80],
                            int(job["est_monthly_inr"]) if job.get("est_monthly_inr") is not None else None,
                            json.dumps(list(job.get("required_skills") or []), ensure_ascii=False),
                            str(job.get("date_posted") or "")[:40],
                            str(job.get("url") or "")[:400],
                            str(job.get("application_method") or "manual_portal")[:40],
                            str(job.get("source") or "user_url")[:40],
                            str(job.get("category") or "general")[:40],
                            scrub_secrets(str(job.get("description") or ""))[:4000],
                            float(job.get("match_score") or 0.0),
                            json.dumps(list(job.get("missing_skills") or []), ensure_ascii=False),
                            json.dumps(list(job.get("scam_flags") or []), ensure_ascii=False),
                            scrub_secrets(str(job.get("recommendation_reason") or ""))[:400],
                            float(job.get("discovered_ts") or now),
                        ),
                    )
                    row = conn.execute("SELECT id FROM discovered_jobs WHERE dedupe_key=?", (dk,)).fetchone()
                    jid = int(row[0]) if row else None
                return True, jid, f"Saved discovered job #{jid}: {title}"
            except Exception as exc:
                return False, None, f"Discovered job save failed: {type(exc).__name__}"

    def list_discovered_jobs(self, *, category: str = "", limit: int = 50) -> list[dict[str, object]]:
        clauses: list[str] = []
        params: list[object] = []
        if category:
            clauses.append("category = ?")
            params.append(category.strip().lower())
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        lim = max(1, min(200, int(limit)))
        with self._lock:
            try:
                with self._db() as conn:
                    rows = conn.execute(
                        f"SELECT id, dedupe_key, title, company, location, experience, salary, est_monthly_inr, "
                        f"required_skills_json, date_posted, url, application_method, source, category, description, "
                        f"match_score, missing_skills_json, scam_flags_json, recommendation_reason, discovered_ts "
                        f"FROM discovered_jobs {where} ORDER BY match_score DESC, discovered_ts DESC LIMIT ?",
                        (*params, lim),
                    ).fetchall()
                return [
                    {
                        "id": int(r[0]),
                        "dedupe_key": str(r[1]),
                        "title": str(r[2]),
                        "company": str(r[3]),
                        "location": str(r[4]),
                        "experience": str(r[5]),
                        "salary": str(r[6]),
                        "est_monthly_inr": int(r[7]) if r[7] is not None else None,
                        "required_skills": json.loads(str(r[8] or "[]")),
                        "date_posted": str(r[9]),
                        "url": str(r[10]),
                        "application_method": str(r[11]),
                        "source": str(r[12]),
                        "category": str(r[13]),
                        "description": str(r[14]),
                        "match_score": float(r[15]),
                        "missing_skills": json.loads(str(r[16] or "[]")),
                        "scam_flags": json.loads(str(r[17] or "[]")),
                        "recommendation_reason": str(r[18]),
                        "discovered_ts": float(r[19]),
                    }
                    for r in rows
                ]
            except Exception:
                return []

    def job_application_stats(self, *, now_ts: float | None = None) -> dict[str, int]:
        now = time.time() if now_ts is None else float(now_ts)
        counts: dict[str, int] = {"total": 0, "due_followups": 0, "discovered_total": 0}
        for s in sorted(self._JOB_STATUSES):
            counts[s] = 0
        with self._lock:
            try:
                with self._db() as conn:
                    for st, cnt in conn.execute("SELECT status, COUNT(*) FROM job_applications GROUP BY status").fetchall():
                        key = str(st)
                        c = int(cnt)
                        counts[key] = c
                        counts["total"] += c
                    due = conn.execute(
                        "SELECT COUNT(*) FROM job_applications WHERE next_followup_ts IS NOT NULL AND next_followup_ts <= ? "
                        "AND status NOT IN ('rejected','withdrawn','offer','offer_received')",
                        (now,),
                    ).fetchone()
                    counts["due_followups"] = int(due[0] or 0) if due else 0
                    disc = conn.execute("SELECT COUNT(*) FROM discovered_jobs").fetchone()
                    counts["discovered_total"] = int(disc[0] or 0) if disc else 0
            except Exception:
                pass
        return counts

    # --- Permanent AutoApply Application Audit Log & Reporting ---

    _APP_AUDIT_STATES = frozenset({
        "discovered",
        "shortlisted",
        "prepared",
        "submitted",
        "delivered",
        "confirmed",
        "failed",
        "blocked_policy",
        "blocked_security",
        "blocked_scam",
        "skipped_duplicate",
        "skipped_filter",
        "daily_cap_reached",
        "interview_scheduled",
    })

    def has_applied_dedupe_key(self, dedupe_key: str, *, company: str = "", role: str = "") -> bool:
        """True if this job already has a submitted/delivered/confirmed application (never double-apply)."""
        dk = (dedupe_key or "").strip()
        with self._lock:
            try:
                with self._db() as conn:
                    if dk:
                        r1 = conn.execute(
                            "SELECT 1 FROM application_audit_log WHERE dedupe_key=? AND state IN ('submitted','delivered','confirmed') LIMIT 1",
                            (dk,),
                        ).fetchone()
                        if r1:
                            return True
                        r2 = conn.execute(
                            "SELECT 1 FROM job_applications WHERE dedupe_key=? AND status IN ('submitted','applied','followup_due','interview','interview_scheduled','offer','offer_received') LIMIT 1",
                            (dk,),
                        ).fetchone()
                        if r2:
                            return True
                    if company.strip() and role.strip():
                        r3 = conn.execute(
                            "SELECT 1 FROM job_applications WHERE LOWER(company)=LOWER(?) AND LOWER(role)=LOWER(?) "
                            "AND status IN ('submitted','applied','followup_due','interview','interview_scheduled','offer','offer_received') LIMIT 1",
                            (company.strip(), role.strip()),
                        ).fetchone()
                        if r3:
                            return True
                return False
            except Exception:
                return False

    def log_application_audit(
        self,
        *,
        state: str,
        company: str = "",
        role: str = "",
        dedupe_key: str = "",
        job_id: int | None = None,
        channel: str = "",
        source: str = "",
        url: str = "",
        resume_version: str = "",
        cover_letter_path: str = "",
        recipient: str = "",
        confirmation_id: str = "",
        message_id: str = "",
        policy_hash: str = "",
        error_detail: str = "",
        evidence: dict[str, object] | None = None,
        ts: float | None = None,
    ) -> tuple[bool, int | None]:
        """Append one permanent, secret-scrubbed record to application_audit_log."""
        st = (state or "").strip().lower()
        if st not in self._APP_AUDIT_STATES:
            return False, None
        now = time.time() if ts is None else float(ts)
        day_key = time.strftime("%Y-%m-%d", time.localtime(now))
        safe_ev = json.dumps(
            {str(k): (scrub_secrets(v)[:240] if isinstance(v, str) else v) for k, v in (evidence or {}).items()},
            ensure_ascii=False,
        )[:1500]
        with self._lock:
            try:
                with self._db() as conn:
                    cur = conn.execute(
                        "INSERT INTO application_audit_log("
                        "ts, day_key, job_id, dedupe_key, company, role, channel, source, url, state, "
                        "resume_version, cover_letter_path, recipient, confirmation_id, message_id, "
                        "policy_hash, error_detail, evidence_json"
                        ") VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (
                            now,
                            day_key,
                            int(job_id) if job_id is not None else None,
                            str(dedupe_key or "")[:64],
                            scrub_secrets(str(company or ""))[:120],
                            scrub_secrets(str(role or ""))[:160],
                            str(channel or "")[:40],
                            str(source or "")[:40],
                            scrub_secrets(str(url or ""))[:400],
                            st,
                            scrub_secrets(str(resume_version or ""))[:120],
                            scrub_secrets(str(cover_letter_path or ""))[:300],
                            scrub_secrets(str(recipient or ""))[:160],
                            scrub_secrets(str(confirmation_id or ""))[:120],
                            scrub_secrets(str(message_id or ""))[:160],
                            str(policy_hash or "")[:32],
                            scrub_secrets(str(error_detail or ""))[:400],
                            safe_ev,
                        ),
                    )
                    return True, int(cur.lastrowid or 0)
            except Exception:
                return False, None

    def list_application_audit(
        self,
        *,
        limit: int = 50,
        day_key: str = "",
        state: str = "",
    ) -> list[dict[str, object]]:
        clauses: list[str] = []
        params: list[object] = []
        if day_key:
            clauses.append("day_key = ?")
            params.append(day_key.strip()[:16])
        if state:
            clauses.append("state = ?")
            params.append(state.strip().lower())
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        lim = max(1, min(300, int(limit)))
        with self._lock:
            try:
                with self._db() as conn:
                    rows = conn.execute(
                        f"SELECT id, ts, day_key, job_id, dedupe_key, company, role, channel, source, url, state, "
                        f"resume_version, cover_letter_path, recipient, confirmation_id, message_id, "
                        f"policy_hash, error_detail, evidence_json FROM application_audit_log {where} "
                        f"ORDER BY ts DESC, id DESC LIMIT ?",
                        (*params, lim),
                    ).fetchall()
                return [
                    {
                        "id": int(r[0]),
                        "ts": float(r[1]),
                        "day_key": str(r[2]),
                        "job_id": int(r[3]) if r[3] is not None else None,
                        "dedupe_key": str(r[4]),
                        "company": str(r[5]),
                        "role": str(r[6]),
                        "channel": str(r[7]),
                        "source": str(r[8]),
                        "url": str(r[9]),
                        "state": str(r[10]),
                        "resume_version": str(r[11]),
                        "cover_letter_path": str(r[12]),
                        "recipient": str(r[13]),
                        "confirmation_id": str(r[14]),
                        "message_id": str(r[15]),
                        "policy_hash": str(r[16]),
                        "error_detail": str(r[17]),
                        "evidence": json.loads(str(r[18] or "{}")),
                    }
                    for r in rows
                ]
            except Exception:
                return []

    def count_applications_sent_today(self, *, day_key: str = "") -> int:
        """Persistent daily counter across submitted/delivered/confirmed distinct dedupe_keys."""
        dk = (day_key or time.strftime("%Y-%m-%d", time.localtime())).strip()
        with self._lock:
            try:
                with self._db() as conn:
                    row = conn.execute(
                        "SELECT COUNT(DISTINCT COALESCE(NULLIF(dedupe_key,''), CAST(id AS TEXT))) "
                        "FROM application_audit_log WHERE day_key=? AND state IN ('submitted','delivered','confirmed')",
                        (dk,),
                    ).fetchone()
                return int(row[0] or 0) if row else 0
            except Exception:
                return 0

    def update_job_application_meta(
        self,
        job_id: int,
        *,
        application_state: str | None = None,
        confirmation_id: str | None = None,
        cover_letter_path: str | None = None,
        answers_json: str | None = None,
    ) -> tuple[bool, str]:
        sets: list[str] = ["updated_ts=?"]
        vals: list[object] = [time.time()]
        if application_state is not None:
            sets.append("application_state=?")
            vals.append(str(application_state).strip().lower()[:40])
        if confirmation_id is not None:
            sets.append("confirmation_id=?")
            vals.append(scrub_secrets(str(confirmation_id).strip())[:120])
        if cover_letter_path is not None:
            sets.append("cover_letter_path=?")
            vals.append(scrub_secrets(str(cover_letter_path).strip())[:300])
        if answers_json is not None:
            sets.append("answers_json=?")
            vals.append(scrub_secrets(str(answers_json))[:4000])
        vals.append(int(job_id))
        with self._lock:
            try:
                with self._db() as conn:
                    cur = conn.execute(
                        f"UPDATE job_applications SET {', '.join(sets)} WHERE id=?",
                        tuple(vals),
                    )
                    if cur.rowcount == 0:
                        return False, f"Job application #{job_id} not found."
                return True, f"Updated metadata for job #{job_id}."
            except Exception as exc:
                return False, f"Job metadata update failed: {type(exc).__name__}"

    def build_application_metrics(self, *, now_ts: float | None = None) -> dict[str, object]:
        """Aggregate funnel KPIs plus daily (today) and weekly (last 7 days) reports."""
        now = time.time() if now_ts is None else float(now_ts)
        today_key = time.strftime("%Y-%m-%d", time.localtime(now))
        week_start = now - 7 * 86400.0
        base_stats = self.job_application_stats(now_ts=now)

        def _window_counts(conn: sqlite3.Connection, where_sql: str, params: tuple[object, ...]) -> dict[str, int]:
            rows = conn.execute(
                f"SELECT state, channel, COUNT(*) FROM application_audit_log {where_sql} GROUP BY state, channel",
                params,
            ).fetchall()
            out = {
                "prepared": 0,
                "submitted": 0,
                "delivered": 0,
                "confirmed": 0,
                "recruiter_emails_sent": 0,
                "failed": 0,
                "blocked_policy": 0,
                "blocked_security": 0,
                "blocked_scam": 0,
                "skipped_duplicate": 0,
                "interviews": 0,
            }
            for st_raw, ch_raw, cnt_raw in rows:
                st = str(st_raw)
                ch = str(ch_raw)
                c = int(cnt_raw)
                if st in out:
                    out[st] += c
                if st == "interview_scheduled":
                    out["interviews"] += c
                if ch == "recruiter_email" and st in {"submitted", "delivered", "confirmed"}:
                    out["recruiter_emails_sent"] += c
            return out

        with self._lock:
            try:
                with self._db() as conn:
                    all_w = _window_counts(conn, "", ())
                    day_w = _window_counts(conn, "WHERE day_key=?", (today_key,))
                    wk_w = _window_counts(conn, "WHERE ts >= ?", (week_start,))
                    disc_day = int((conn.execute("SELECT COUNT(*) FROM discovered_jobs WHERE discovered_ts >= ?", (now - 86400.0,)).fetchone() or (0,))[0] or 0)
                    disc_wk = int((conn.execute("SELECT COUNT(*) FROM discovered_jobs WHERE discovered_ts >= ?", (week_start,)).fetchone() or (0,))[0] or 0)
            except Exception:
                all_w = {"prepared": 0, "submitted": 0, "delivered": 0, "confirmed": 0, "recruiter_emails_sent": 0, "failed": 0, "blocked_policy": 0, "blocked_security": 0, "blocked_scam": 0, "skipped_duplicate": 0, "interviews": 0}
                day_w = dict(all_w)
                wk_w = dict(all_w)
                disc_day = 0
                disc_wk = 0

        submitted_total = max(
            all_w["submitted"] + all_w["delivered"] + all_w["confirmed"],
            base_stats.get("submitted", 0) + base_stats.get("applied", 0),
        )
        interviews_total = max(
            all_w["interviews"],
            base_stats.get("interview_scheduled", 0) + base_stats.get("interview", 0),
        )
        return {
            "jobs_discovered": int(base_stats.get("discovered_total", 0)),
            "jobs_shortlisted": int(base_stats.get("shortlisted", 0)),
            "applications_prepared": max(all_w["prepared"], base_stats.get("resume_ready", 0)),
            "applications_submitted": submitted_total,
            "applications_delivered": all_w["delivered"],
            "applications_confirmed": all_w["confirmed"],
            "recruiter_emails_sent": all_w["recruiter_emails_sent"],
            "failed_applications": all_w["failed"],
            "blocked_policy": all_w["blocked_policy"],
            "blocked_security": all_w["blocked_security"],
            "blocked_scam": all_w["blocked_scam"],
            "interview_invitations": interviews_total,
            "due_followups": int(base_stats.get("due_followups", 0)),
            "submitted_today": self.count_applications_sent_today(day_key=today_key),
            "daily_report": {"day": today_key, "discovered": disc_day, **day_w},
            "weekly_report": {"window_days": 7, "discovered": disc_wk, **wk_w},
        }

    # --- Metadata-only credential bindings (ZERO secrets ever stored here) ---

    @staticmethod
    def _row_to_cred_binding(r: tuple[object, ...]) -> dict[str, object]:
        return {
            "binding_id": str(r[0]),
            "target_kind": str(r[1]),
            "display_name": str(r[2]),
            "exact_origin": str(r[3]),
            "login_host": str(r[4]),
            "approved_subdomains": _decode_str_list(r[5]),
            "exe_path": str(r[6]),
            "exe_sha256": str(r[7]),
            "form_fingerprint": str(r[8]),
            "vault_stored": bool(r[9]),
            "remember_authorized": bool(r[10]),
            "risk_tier": str(r[11]),
            "disabled": bool(r[12]),
            "created_at": float(r[13]),
            "last_used_at": float(r[14]) if r[14] is not None else None,
            "last_verified_at": float(r[15]) if r[15] is not None else None,
        }

    def upsert_credential_binding(
        self,
        *,
        binding_id: str,
        target_kind: str,
        display_name: str,
        exact_origin: str = "",
        login_host: str = "",
        approved_subdomains: list[str] | tuple[str, ...] | None = None,
        exe_path: str = "",
        exe_sha256: str = "",
        form_fingerprint: str = "",
        vault_stored: bool = False,
        remember_authorized: bool = False,
        risk_tier: str = "standard",
        disabled: bool = False,
    ) -> tuple[bool, str]:
        """Store non-secret credential binding & authorization metadata (never accepts secrets)."""
        bid = str(binding_id or "").strip()
        kind = str(target_kind or "").strip().lower()
        name = _NORM_WS.sub(" ", str(display_name or "").strip())[:100]
        tier = str(risk_tier or "standard").strip().lower()
        if not bid or not re.fullmatch(r"[A-Za-z0-9._-]{4,80}", bid):
            return False, "Invalid binding_id."
        if kind not in {"web", "desktop"}:
            return False, "target_kind must be 'web' or 'desktop'."
        if not name:
            return False, "Missing display_name."
        if tier not in {"standard", "high_risk"}:
            return False, "Invalid risk_tier."
        if "*" in exact_origin or "*" in login_host:
            return False, "Wildcard domains are prohibited."
        # High-risk targets can NEVER store persistent silent auto-fill permission.
        rem_flag = 1 if (remember_authorized and vault_stored and tier == "standard") else 0
        subs_clean = [str(s).strip().lower() for s in (approved_subdomains or ()) if str(s).strip() and "*" not in str(s)]
        blob_check = " ".join((name, exact_origin, login_host, exe_path, form_fingerprint))
        if _SECRET_RE.search(blob_check):
            return False, "Refused secret-like value in credential binding metadata."
        now = time.time()
        with self._lock:
            try:
                with self._db() as conn:
                    conn.execute(
                        "INSERT INTO credential_bindings("
                        "binding_id, target_kind, display_name, exact_origin, login_host, approved_subdomains_json, "
                        "exe_path, exe_sha256, form_fingerprint, vault_stored, remember_authorized, risk_tier, "
                        "disabled, created_at"
                        ") VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                        "ON CONFLICT(binding_id) DO UPDATE SET "
                        "display_name=excluded.display_name, exact_origin=excluded.exact_origin, "
                        "login_host=excluded.login_host, approved_subdomains_json=excluded.approved_subdomains_json, "
                        "exe_path=excluded.exe_path, exe_sha256=excluded.exe_sha256, "
                        "form_fingerprint=excluded.form_fingerprint, vault_stored=excluded.vault_stored, "
                        "remember_authorized=excluded.remember_authorized, risk_tier=excluded.risk_tier, "
                        "disabled=excluded.disabled",
                        (
                            bid,
                            kind,
                            name,
                            str(exact_origin or "").strip().lower().rstrip("/"),
                            str(login_host or "").strip().lower().rstrip("."),
                            json.dumps(subs_clean),
                            str(exe_path or "").strip()[:500],
                            str(exe_sha256 or "").strip().lower()[:64],
                            str(form_fingerprint or "").strip().lower()[:64],
                            1 if vault_stored else 0,
                            rem_flag,
                            tier,
                            1 if disabled else 0,
                            now,
                        ),
                    )
                return True, bid
            except Exception as exc:
                return False, f"Credential binding write failed: {type(exc).__name__}"

    def get_credential_binding(self, binding_id: str) -> dict[str, object] | None:
        bid = str(binding_id or "").strip()
        if not bid:
            return None
        with self._lock:
            try:
                with self._db() as conn:
                    r = conn.execute(
                        "SELECT binding_id, target_kind, display_name, exact_origin, login_host, "
                        "approved_subdomains_json, exe_path, exe_sha256, form_fingerprint, vault_stored, "
                        "remember_authorized, risk_tier, disabled, created_at, last_used_at, last_verified_at "
                        "FROM credential_bindings WHERE binding_id=?",
                        (bid,),
                    ).fetchone()
                return self._row_to_cred_binding(r) if r else None
            except Exception:
                return None

    def list_credential_bindings(self, *, target_kind: str = "", include_disabled: bool = True) -> list[dict[str, object]]:
        clauses: list[str] = []
        params: list[object] = []
        if target_kind:
            clauses.append("target_kind=?")
            params.append(target_kind.strip().lower())
        if not include_disabled:
            clauses.append("disabled=0")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            try:
                with self._db() as conn:
                    rows = conn.execute(
                        "SELECT binding_id, target_kind, display_name, exact_origin, login_host, "
                        "approved_subdomains_json, exe_path, exe_sha256, form_fingerprint, vault_stored, "
                        "remember_authorized, risk_tier, disabled, created_at, last_used_at, last_verified_at "
                        f"FROM credential_bindings {where} ORDER BY created_at DESC",
                        tuple(params),
                    ).fetchall()
                return [self._row_to_cred_binding(r) for r in rows]
            except Exception:
                return []

    def find_web_credential_binding(self, url_or_origin: str, *, include_disabled: bool = False) -> dict[str, object] | None:
        """Find an exact web binding matching url_or_origin (no wildcard matching)."""
        from urllib.parse import urlparse

        raw = str(url_or_origin or "").strip()
        if not raw:
            return None
        parsed = urlparse(raw)
        host = (parsed.hostname or "").lower().rstrip(".")
        scheme = (parsed.scheme or "").lower()
        port_s = f":{parsed.port}" if parsed.port else ""
        origin = f"{scheme}://{host}{port_s}" if scheme and host else ""
        for item in self.list_credential_bindings(target_kind="web", include_disabled=include_disabled):
            exp_origin = str(item.get("exact_origin") or "").lower().rstrip("/")
            exp_host = str(item.get("login_host") or "").lower().rstrip(".")
            subs = {str(s).lower().rstrip(".") for s in (item.get("approved_subdomains") or ())}  # type: ignore[union-attr]
            if origin and origin == exp_origin:
                return item
            if host and scheme == urlparse(exp_origin).scheme and parsed.port == urlparse(exp_origin).port and (host == exp_host or host in subs):
                return item
        return None

    def revoke_credential_permission(self, binding_id: str) -> tuple[bool, str]:
        """Revoke remembered auto-fill permission without deleting the vault secret."""
        bid = str(binding_id or "").strip()
        with self._lock:
            try:
                with self._db() as conn:
                    cur = conn.execute(
                        "UPDATE credential_bindings SET remember_authorized=0, disabled=1 WHERE binding_id=?",
                        (bid,),
                    )
                    if not cur.rowcount:
                        return False, f"Binding '{bid}' not found."
                return True, f"Revoked remembered permission for '{bid}'."
            except Exception as exc:
                return False, f"Revoke failed: {type(exc).__name__}"

    def delete_credential_binding(self, binding_id: str) -> tuple[bool, str]:
        bid = str(binding_id or "").strip()
        with self._lock:
            try:
                with self._db() as conn:
                    cur = conn.execute("DELETE FROM credential_bindings WHERE binding_id=?", (bid,))
                    if not cur.rowcount:
                        return False, f"Binding '{bid}' not found."
                return True, f"Removed binding '{bid}'."
            except Exception as exc:
                return False, f"Delete failed: {type(exc).__name__}"

    def touch_credential_binding(self, binding_id: str, *, verified: bool = False) -> None:
        now = time.time()
        with self._lock:
            try:
                with self._db() as conn:
                    if verified:
                        conn.execute(
                            "UPDATE credential_bindings SET last_used_at=?, last_verified_at=? WHERE binding_id=?",
                            (now, now, str(binding_id or "").strip()),
                        )
                    else:
                        conn.execute(
                            "UPDATE credential_bindings SET last_used_at=? WHERE binding_id=?",
                            (now, str(binding_id or "").strip()),
                        )
            except Exception:
                pass
