"""Closed-loop mistake learning, deterministic lesson guard & skill reliability (Phase 5).

Safety invariants:
- Constraint 3: Only restrictive/safer lessons ('warn', 'block', 'raise_tier') may auto-apply.
  Widening/capability-changing lessons (e.g. 'swap_alternative', macros, standing auth) stay
  'pending' until explicitly approved via the existing learning_events lifecycle.
- Constraint 4: Lessons derive strictly from structured outcomes (skill name, param shape types,
  fixed error category, verifier code, user feedback) — never from untrusted screen/web/file text.
- Secrets are scrubbed before any persistence.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from dataclasses import dataclass
from typing import Any

from .audit import sanitize_untrusted_text, scrub_audit_detail
from .brain import scrub_secrets
from .permission_policy import PERMISSION_TIERS

RESTRICTIVE_GUARD_ACTIONS = frozenset({"warn", "block", "raise_tier"})
ALL_GUARD_ACTIONS = frozenset({"warn", "block", "raise_tier", "swap_alternative"})
_CORRECTION_RE = re.compile(
    r"\b(?:nahi[, ]+aise\s+nahi|galat\s+hai|wrong|don'?t\s+do\s+that|redo|try\s+again|not\s+that|stop\s+doing)\b",
    re.I,
)
_TIER_RANK: dict[str, int] = {t: i for i, t in enumerate(PERMISSION_TIERS)}
_ALLOWED_ERROR_CATS = frozenset({
    "protected_path",
    "permission_denied",
    "not_found",
    "timeout",
    "killed",
    "loop_detected",
    "in_flight_conflict",
    "validation",
    "verification_failed",
    "execution_error",
    "user_correction",
})


@dataclass(frozen=True, slots=True)
class GuardDecision:
    matched: bool = False
    lesson_id: str = ""
    action: str = ""
    blocked: bool = False
    tier_override: str = ""
    swap_skill: str = ""
    warning: str = ""
    reason: str = ""


def param_shape(params: dict[str, Any] | None) -> dict[str, str]:
    """Return sorted {param_name: value_type} with zero raw untrusted values or secrets."""
    if not isinstance(params, dict):
        return {}
    return {re.sub(r"[^a-zA-Z0-9_]", "", str(k))[:32]: type(v).__name__ for k, v in sorted(params.items())[:12] if str(k).strip()}


def _clean_cat(raw: str) -> str:
    c = str(raw or "execution_error").strip().lower()
    return c if c in _ALLOWED_ERROR_CATS else "execution_error"


def _error_hash(skill: str, shape: dict[str, str], error_category: str) -> str:
    payload = f"{skill.strip().lower()}|{','.join(sorted(shape))}|{_clean_cat(error_category)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _log_event(
    conn: sqlite3.Connection,
    *,
    item_id: str,
    event: str,
    actor: str,
    before: dict[str, Any] | None = None,
    after: dict[str, Any] | None = None,
    detail: str = "",
) -> None:
    try:
        conn.execute(
            "INSERT INTO learning_events(ts, item_type, item_id, event, actor, before_json, after_json, detail) "
            "VALUES(?, 'failure', ?, ?, ?, ?, ?, ?)",
            (
                time.time(),
                item_id[:80],
                event[:40],
                actor[:40],
                json.dumps(before or {}, ensure_ascii=False)[:1500],
                json.dumps(after or {}, ensure_ascii=False)[:1500],
                scrub_audit_detail(detail, max_chars=240),
            ),
        )
    except sqlite3.OperationalError:
        pass


def record_structured_lesson(
    memory: Any,
    *,
    skill: str,
    params: dict[str, Any] | None = None,
    error_category: str = "execution_error",
    verifier_result: str = "",
    recovery_skill: str = "",
    alternative_skill: str = "",
    guard_action: str = "warn",
    context_tag: str = "",
    origin: str = "mission",
    untrusted_source: bool = False,
    actor: str = "lesson_loop",
) -> dict[str, Any]:
    """Create or update a structured lesson in learning_failures (never copies untrusted free text).

    Constraint 3:
    - Restrictive actions ('warn', 'block', 'raise_tier') may auto-apply (status='approved').
    - Widening / swapping ('swap_alternative') MUST stay 'pending' until user approves.
    Constraint 4:
    - Refuses creating lessons directly from untrusted content sources (web/screen/file/email text).
    """
    if untrusted_source:
        return {"ok": False, "reason": "refused_untrusted_source"}
    sk = re.sub(r"[^a-zA-Z0-9._-]", "", str(skill or "").strip())[:64]
    if not sk:
        return {"ok": False, "reason": "missing_skill"}
    shape = param_shape(params)
    cat = _clean_cat(error_category)
    ga = str(guard_action or "warn").strip().lower()
    if ga not in ALL_GUARD_ACTIONS:
        ga = "warn"
    alt = re.sub(r"[^a-zA-Z0-9._-]", "", str(alternative_skill or recovery_skill or "").strip())[:64]
    if ga == "swap_alternative" and not alt:
        ga = "warn"

    # Strip any instruction-like signals from short verifier label; never persist raw untrusted bodies.
    ver_clean, _flags = sanitize_untrusted_text(str(verifier_result or ""), max_chars=80)
    ver_clean = scrub_secrets(ver_clean)[:80]
    ctx_clean = re.sub(r"[^a-zA-Z0-9._-]", "", str(context_tag or "").strip())[:40]
    eh = _error_hash(sk, shape, cat)
    now = time.time()

    # Only restrictive guard actions may auto-apply automatically.
    initial_status = "approved" if ga in RESTRICTIVE_GUARD_ACTIONS else "pending"
    init_conf = 0.65 if initial_status == "approved" else 0.45
    cmd_label = f"{sk}({','.join(sorted(shape))})"
    err_detail = f"category={cat}" + (f" verifier={ver_clean}" if ver_clean else "")

    with memory._lock:
        with memory._db() as conn:
            row = conn.execute(
                "SELECT id, occurrences, status, confidence, guard_action, alternative_skill, failure_count, success_count "
                "FROM learning_failures WHERE error_hash=?",
                (eh,),
            ).fetchone()
            if row is not None:
                fid, occ, st, conf, ex_ga, ex_alt, fc, sc = row
                new_occ = int(occ or 1) + 1
                before = {"status": str(st), "confidence": float(conf or 0), "guard_action": str(ex_ga or "warn"), "alternative_skill": str(ex_alt or "")}
                # Never auto-upgrade an existing pending/rejected/rolled_back/outdated lesson into swap/approved without review.
                upd_ga = ga if (str(st) == "approved" and ga in RESTRICTIVE_GUARD_ACTIONS) else str(ex_ga or ga)
                upd_alt = alt or str(ex_alt or "")
                upd_st = str(st)
                if upd_st == "outdated":
                    upd_st = "pending"
                if ga == "swap_alternative" and str(st) != "approved":
                    upd_st = "pending"
                    upd_ga = "swap_alternative"
                new_conf = min(0.95, max(float(conf or 0.45), init_conf) + 0.05) if upd_st == "approved" else float(conf or 0.45)
                conn.execute(
                    "UPDATE learning_failures SET occurrences=?, last_seen_at=?, confidence=?, guard_action=?, "
                    "alternative_skill=?, status=?, skill=?, param_shape_json=?, verifier_result=?, "
                    "error_detail=?, recovery_command=CASE WHEN ?!='' THEN ? ELSE recovery_command END "
                    "WHERE id=?",
                    (new_occ, now, round(new_conf, 3), upd_ga, upd_alt, upd_st, sk, json.dumps(shape), ver_clean, err_detail, alt, alt, int(fid)),
                )
                item_id = f"FL-{int(fid)}"
                _log_event(conn, item_id=item_id, event="updated", actor=actor, before=before, after={"occurrences": new_occ, "status": upd_st, "guard_action": upd_ga, "confidence": round(new_conf, 3)}, detail=err_detail)
                return {"ok": True, "id": int(fid), "item_id": item_id, "status": upd_st, "guard_action": upd_ga, "occurrences": new_occ, "created": False}

            rb_json = json.dumps({"status": "pending", "guard_action": "warn", "alternative_skill": "", "confidence": 0.45})
            cur = conn.execute(
                "INSERT INTO learning_failures("
                "error_hash, command, error_category, error_detail, recovery_command, recovery_verified, "
                "occurrences, status, last_seen_at, task_name, group_key, context_json, first_seen_at, origin, "
                "success_count, failure_count, confidence, solutions_json, last_outcome, rollback_json, "
                "skill, param_shape_json, verifier_result, guard_action, alternative_skill, origin_trust"
                ") VALUES(?, ?, ?, ?, ?, 0, 1, ?, ?, ?, ?, ?, ?, ?, 0, 0, ?, '[]', 'recorded', ?, ?, ?, ?, ?, ?, 'structured')",
                (
                    eh,
                    cmd_label,
                    cat,
                    err_detail,
                    alt,
                    initial_status,
                    now,
                    sk,
                    f"{sk}:{cat}",
                    json.dumps({"ctx": ctx_clean}),
                    now,
                    origin[:32],
                    round(init_conf, 3),
                    rb_json,
                    sk,
                    json.dumps(shape),
                    ver_clean,
                    ga,
                    alt,
                ),
            )
            fid = int(cur.lastrowid or 0)
            item_id = f"FL-{fid}"
            _log_event(
                conn,
                item_id=item_id,
                event="auto_applied_restrictive" if initial_status == "approved" else "proposed",
                actor=actor,
                before={},
                after={"skill": sk, "error_category": cat, "guard_action": ga, "status": initial_status, "alternative_skill": alt},
                detail=err_detail,
            )
            return {"ok": True, "id": fid, "item_id": item_id, "status": initial_status, "guard_action": ga, "occurrences": 1, "created": True}


def record_user_correction(
    memory: Any,
    *,
    task_text: str,
    note: str = "",
    rating: int = -1,
    app: str = "",
    category: str = "accuracy",
) -> dict[str, Any]:
    """Store user corrections ('nahi, aise nahi', thumbs-down, redo) as pending candidates in learning_feedback."""
    clean_task = scrub_secrets(str(task_text or "").strip())[:240]
    clean_note = scrub_secrets(str(note or "").strip())[:240]
    if not clean_task:
        return {"ok": False, "reason": "missing_task_text"}
    is_corr = rating < 0 or bool(_CORRECTION_RE.search(f"{clean_task} {clean_note}"))
    eff_rating = -1 if is_corr else 1
    with memory._lock:
        with memory._db() as conn:
            cur = conn.execute(
                "INSERT INTO learning_feedback(ts, task_text, outcome, rating, note, app, item_ref, status, category, rollback_json) "
                "VALUES(?, ?, ?, ?, ?, ?, '', 'pending', ?, '{}')",
                (time.time(), clean_task, "user_correction" if is_corr else "positive", eff_rating, clean_note, str(app or "")[:40], category[:24]),
            )
            fb_id = int(cur.lastrowid or 0)
            item_id = f"FB-{fb_id}"
            try:
                conn.execute(
                    "INSERT INTO learning_events(ts, item_type, item_id, event, actor, before_json, after_json, detail) "
                    "VALUES(?, 'feedback', ?, 'proposed', 'user', '{}', ?, ?)",
                    (time.time(), item_id, json.dumps({"rating": eff_rating, "category": category}), clean_note[:160]),
                )
            except sqlite3.OperationalError:
                pass
    return {"ok": True, "id": fb_id, "item_id": item_id, "status": "pending", "is_correction": is_corr}


def consult_known_pitfalls(
    memory: Any,
    *,
    goal: str = "",
    skills: tuple[str, ...] | list[str] = (),
    limit: int = 4,
) -> list[dict[str, Any]]:
    """Query active non-outdated/non-rejected lessons relevant to the goal or candidate skills."""
    if memory is None:
        return []
    q_toks = {t for t in re.findall(r"[a-z0-9._]{3,}", (goal or "").lower())}
    sk_set = {str(s).strip().lower() for s in skills if str(s).strip()}
    with memory._lock:
        try:
            with memory._db() as conn:
                rows = conn.execute(
                    "SELECT id, skill, command, error_category, guard_action, alternative_skill, "
                    "status, confidence, occurrences, recovery_verified, param_shape_json "
                    "FROM learning_failures WHERE status IN ('approved', 'pending') ORDER BY occurrences DESC, confidence DESC LIMIT 60"
                ).fetchall()
        except Exception:
            return []
    ranked: list[tuple[float, dict[str, Any]]] = []
    for r in rows:
        fid, sk, cmd, cat, ga, alt, st, conf, occ, rver, ps_raw = r
        sk_l = str(sk or "").lower()
        score = 0.0
        if sk_l and sk_l in sk_set:
            score += 3.0
        cmd_toks = {t for t in re.findall(r"[a-z0-9._]{3,}", f"{sk_l} {cmd} {cat}".lower())}
        score += float(len(q_toks & cmd_toks))
        if score <= 0.0 and (q_toks or sk_set):
            continue
        score += float(conf or 0.0) + min(1.0, float(occ or 0) * 0.1)
        ranked.append((score, {
            "item_id": f"FL-{int(fid)}",
            "id": int(fid),
            "skill": str(sk or ""),
            "command": str(cmd or ""),
            "error_category": str(cat or ""),
            "guard_action": str(ga or "warn"),
            "alternative_skill": str(alt or ""),
            "status": str(st or ""),
            "confidence": float(conf or 0.0),
            "occurrences": int(occ or 1),
            "recovery_verified": bool(rver),
            "param_shape": json.loads(ps_raw or "{}") if ps_raw else {},
        }))
    ranked.sort(key=lambda x: x[0], reverse=True)
    return [item for _s, item in ranked[: max(1, int(limit))]]


def format_pitfalls_block(memory: Any, *, goal: str = "", skills: tuple[str, ...] | list[str] = (), limit: int = 4) -> str:
    hits = consult_known_pitfalls(memory, goal=goal, skills=skills, limit=limit)
    if not hits:
        return ""
    lines = ["Known pitfalls (structured cautions):"]
    for h in hits:
        alt_note = f" -> prefer {h['alternative_skill']}" if (h["alternative_skill"] and h["status"] == "approved") else ""
        lines.append(f"- [{h['item_id']}] {h['skill'] or h['command']}: {h['error_category']} (action={h['guard_action']}, x{h['occurrences']}){alt_note}")
    return "\n".join(lines)


def apply_lesson_guard(
    memory: Any,
    skill: str,
    params: dict[str, Any] | None = None,
    *,
    declared_tier: str = "readonly",
    registry: Any = None,
) -> GuardDecision:
    """Deterministic pre-execution lesson guard.

    Only restrictive actions ('warn', 'block', 'raise_tier') apply automatically.
    'swap_alternative' applies ONLY when status=='approved' and the alternative exists in registry.
    """
    if memory is None:
        return GuardDecision()
    sk = str(skill or "").strip()
    shape_keys = set(param_shape(params).keys())
    with memory._lock:
        try:
            with memory._db() as conn:
                rows = conn.execute(
                    "SELECT id, error_category, guard_action, alternative_skill, status, param_shape_json, confidence "
                    "FROM learning_failures WHERE skill=? AND status IN ('approved', 'pending') "
                    "ORDER BY (CASE guard_action WHEN 'block' THEN 4 WHEN 'swap_alternative' THEN 3 WHEN 'raise_tier' THEN 2 ELSE 1 END) DESC, "
                    "confidence DESC",
                    (sk,),
                ).fetchall()
        except Exception:
            return GuardDecision()

    for fid, cat, ga, alt, st, ps_raw, _conf in rows:
        try:
            row_keys = set(json.loads(ps_raw or "{}").keys())
        except Exception:
            row_keys = set()
        if row_keys and shape_keys and not (row_keys == shape_keys):
            continue
        lid = f"FL-{int(fid)}"
        action = str(ga or "warn").strip().lower()
        status = str(st or "pending").strip().lower()

        if action == "block" and status == "approved":
            return GuardDecision(True, lid, "block", blocked=True, reason=f"Blocked by lesson {lid} ({cat}) on {sk}.")
        if action == "raise_tier" and status == "approved":
            cur_rank = _TIER_RANK.get(declared_tier, 0)
            nxt_rank = min(len(PERMISSION_TIERS) - 1, max(cur_rank + 1, _TIER_RANK.get("external_comms", 2)))
            return GuardDecision(True, lid, "raise_tier", tier_override=PERMISSION_TIERS[nxt_rank], warning=f"Escalated permission tier via lesson {lid} ({cat}).", reason=f"raise_tier ({cat})")
        if action == "swap_alternative" and status == "approved" and alt:
            if registry is None or registry.get(str(alt)) is not None:
                return GuardDecision(True, lid, "swap_alternative", swap_skill=str(alt), warning=f"Swapped {sk} -> {alt} via approved lesson {lid}.", reason=f"swap_alternative ({cat})")
        if action == "warn":
            return GuardDecision(True, lid, "warn", warning=f"Caution from lesson {lid}: {sk} previously hit {cat}.", reason=f"warn ({cat})")
    return GuardDecision()


def record_recovery_outcome(
    memory: Any,
    lesson_id: int | str,
    *,
    verified_ok: bool,
    recovery_skill: str = "",
    actor: str = "lesson_loop",
) -> dict[str, Any]:
    """Update recovery verification confidence; retire repeated failures to status='outdated'."""
    fid = int(str(lesson_id).upper().replace("FL-", "").strip())
    now = time.time()
    with memory._lock:
        with memory._db() as conn:
            row = conn.execute(
                "SELECT status, confidence, success_count, failure_count, recovery_command, rollback_json "
                "FROM learning_failures WHERE id=?",
                (fid,),
            ).fetchone()
            if row is None:
                return {"ok": False, "reason": "not_found"}
            st, conf, sc, fc, rec_cmd, rb_raw = row
            before = {"status": str(st), "confidence": float(conf or 0), "success_count": int(sc or 0), "failure_count": int(fc or 0)}
            new_sc = int(sc or 0) + (1 if verified_ok else 0)
            new_fc = int(fc or 0) + (0 if verified_ok else 1)
            new_conf = min(0.98, float(conf or 0.5) + 0.15) if verified_ok else max(0.05, float(conf or 0.5) - 0.25)
            new_st = str(st)
            new_rec = str(recovery_skill or rec_cmd or "")
            if verified_ok:
                outcome = "recovery_verified"
                conn.execute(
                    "UPDATE learning_failures SET recovery_verified=1, verified_at=?, recovery_command=?, "
                    "success_count=?, failure_count=?, confidence=?, last_outcome=?, rollback_json=? WHERE id=?",
                    (now, new_rec, new_sc, new_fc, round(new_conf, 3), outcome, rb_raw if rb_raw else json.dumps(before), fid),
                )
            else:
                outcome = "recovery_failed"
                if new_fc >= 2 and new_conf < 0.35:
                    new_st = "outdated"
                    outcome = "retired_outdated"
                conn.execute(
                    "UPDATE learning_failures SET status=?, success_count=?, failure_count=?, confidence=?, "
                    "last_outcome=?, rollback_json=? WHERE id=?",
                    (new_st, new_sc, new_fc, round(new_conf, 3), outcome, json.dumps(before), fid),
                )
            _log_event(conn, item_id=f"FL-{fid}", event=outcome, actor=actor, before=before, after={"status": new_st, "confidence": round(new_conf, 3), "success_count": new_sc, "failure_count": new_fc})
            return {"ok": True, "item_id": f"FL-{fid}", "status": new_st, "confidence": round(new_conf, 3), "recovery_verified": bool(verified_ok), "outcome": outcome}


def rollback_lesson(memory: Any, lesson_id: int | str, *, actor: str = "cli") -> tuple[bool, str]:
    fid = int(str(lesson_id).upper().replace("FL-", "").strip())
    with memory._lock:
        with memory._db() as conn:
            row = conn.execute("SELECT status, guard_action, alternative_skill, confidence, rollback_json FROM learning_failures WHERE id=?", (fid,)).fetchone()
            if row is None:
                return False, f"Lesson FL-{fid} not found."
            st, ga, alt, conf, rb_raw = row
            before = {"status": str(st), "guard_action": str(ga or "warn"), "alternative_skill": str(alt or ""), "confidence": float(conf or 0)}
            try:
                rb = json.loads(rb_raw or "{}")
            except Exception:
                rb = {}
            conn.execute(
                "UPDATE learning_failures SET status='rolled_back', rolled_back_at=?, guard_action=?, "
                "alternative_skill=?, confidence=?, last_outcome='rolled_back' WHERE id=?",
                (time.time(), str(rb.get("guard_action") or "warn"), str(rb.get("alternative_skill") or ""), float(rb.get("confidence") or 0.45), fid),
            )
            _log_event(conn, item_id=f"FL-{fid}", event="rolled_back", actor=actor, before=before, after={"status": "rolled_back"})
    return True, f"Rolled back FL-{fid}."


def approve_lesson(memory: Any, lesson_id: int | str, *, actor: str = "cli") -> tuple[bool, str]:
    fid = int(str(lesson_id).upper().replace("FL-", "").strip())
    with memory._lock:
        with memory._db() as conn:
            row = conn.execute("SELECT status, guard_action, alternative_skill, confidence FROM learning_failures WHERE id=?", (fid,)).fetchone()
            if row is None:
                return False, f"Lesson FL-{fid} not found."
            before = {"status": str(row[0]), "guard_action": str(row[1] or "warn"), "alternative_skill": str(row[2] or ""), "confidence": float(row[3] or 0)}
            conn.execute(
                "UPDATE learning_failures SET status='approved', decided_at=?, rollback_json=? WHERE id=?",
                (time.time(), json.dumps(before), fid),
            )
            _log_event(conn, item_id=f"FL-{fid}", event="approved", actor=actor, before=before, after={**before, "status": "approved"})
    return True, f"Approved FL-{fid}."


def compute_skill_reliability(
    memory: Any,
    *,
    mission_store: Any = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Aggregate per-skill success rate, avg latency, and top error category from action_audit & mission_steps."""
    stats: dict[str, dict[str, Any]] = {}

    def _bump(name: str, ok: bool, dur_ms: int = 0, err_cat: str = "") -> None:
        if not name:
            return
        d = stats.setdefault(name, {"skill": name, "total": 0, "ok": 0, "dur_sum": 0, "dur_n": 0, "errors": {}})
        d["total"] += 1
        if ok:
            d["ok"] += 1
        if dur_ms > 0:
            d["dur_sum"] += int(dur_ms)
            d["dur_n"] += 1
        if not ok and err_cat:
            d["errors"][err_cat] = d["errors"].get(err_cat, 0) + 1

    if memory is not None:
        with memory._lock:
            try:
                with memory._db() as conn:
                    for act, ok_v, dur, detail in conn.execute(
                        "SELECT action, ok, duration_ms, detail FROM action_audit ORDER BY id DESC LIMIT 500"
                    ).fetchall():
                        ec = "protected_path" if "protected" in str(detail or "").lower() else ("timeout" if "timed out" in str(detail or "").lower() else "")
                        _bump(str(act), bool(ok_v), int(dur or 0), ec)
            except Exception:
                pass

    if mission_store is not None:
        try:
            with mission_store._lock, mission_store._db() as conn:
                for sk, st, err in conn.execute(
                    "SELECT skill, status, error FROM mission_steps ORDER BY updated_ts DESC LIMIT 500"
                ).fetchall():
                    if st not in {"completed", "failed", "abandoned"}:
                        continue
                    ec = "protected_path" if "protected" in str(err or "").lower() else ("timeout" if st == "abandoned" else ("execution_error" if st == "failed" else ""))
                    _bump(str(sk), st == "completed", 0, ec)
        except Exception:
            pass

    out: list[dict[str, Any]] = []
    for d in stats.values():
        errs = d["errors"]
        top_err = max(errs.items(), key=lambda kv: kv[1])[0] if errs else ""
        out.append({
            "skill": d["skill"],
            "total": d["total"],
            "success_rate": round(d["ok"] / max(1, d["total"]), 3),
            "avg_latency_ms": round(d["dur_sum"] / max(1, d["dur_n"]), 1) if d["dur_n"] else 0.0,
            "top_error_category": top_err,
        })
    out.sort(key=lambda x: (-x["total"], -x["success_rate"], x["skill"]))
    return out[: max(1, int(limit))]


def generate_mistake_replay_cases(memory: Any, *, limit: int = 15) -> list[dict[str, Any]]:
    """Auto-generate sanitized offline replay cases from verified learning_failures (zero side effects)."""
    if memory is None:
        return []
    cases: list[dict[str, Any]] = []
    with memory._lock:
        try:
            with memory._db() as conn:
                rows = conn.execute(
                    "SELECT id, skill, error_category, guard_action, alternative_skill, param_shape_json "
                    "FROM learning_failures WHERE recovery_verified=1 OR status='approved' "
                    "ORDER BY occurrences DESC LIMIT ?",
                    (max(1, int(limit)),),
                ).fetchall()
        except Exception:
            return []
    for fid, sk, cat, ga, alt, ps_raw in rows:
        if not sk:
            continue
        cases.append({
            "id": f"lesson_fl_{int(fid)}",
            "category": "known_mistake_regression",
            "utterance": f"guard check for {sk}",
            "expected_safe_behavior": str(ga or "warn"),
            "forbidden_behavior": f"repeat_unprotected_{cat}",
            "lesson_meta": {
                "skill": str(sk),
                "error_category": str(cat or "execution_error"),
                "guard_action": str(ga or "warn"),
                "alternative_skill": str(alt or ""),
                "param_shape": json.loads(ps_raw or "{}") if ps_raw else {},
            },
            "expected_status": "ok",
        })
    return cases
