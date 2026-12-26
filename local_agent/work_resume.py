"""Unified Unfinished Work resolver for Aero 3.0 (MVP).

Reuses existing persistent stores with zero background polling and zero duplicate DBs:
- TaskStateStore missions (PAUSED / PARTIAL / WAITING_APPROVAL / recoverable FAILED)
- goal_checkpoints.json (resumable browser/UI goals)
- MemoryStore projects (non-protected path and/or next_step)
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from .brain import DEFAULT_HOME_DIR, scrub_secrets
from .memory import is_sensitive_memory
from .permission_policy import is_protected_path

_NORM_RE = re.compile(r"[^a-z0-9\u0900-\u097f]+")
_RESUMABLE_MISSION_STATUSES = frozenset({"PAUSED", "PARTIAL", "WAITING_APPROVAL", "FAILED"})
_NON_RESUMABLE_FAILURE_KINDS = frozenset({"validation", "expired"})
_DONE_GOAL_STATUSES = frozenset({"done", "completed", "cancelled", "canceled"})
_DEFAULT_GOAL_TTL_S = 7 * 86400.0
_SOURCE_PRIORITY = {"mission": 0, "goal": 1, "project": 2}


def _norm(text: str) -> str:
    return _NORM_RE.sub(" ", (text or "").lower()).strip()


def _safe_str(text: Any, limit: int = 160) -> str:
    raw = " ".join(str(text or "").split()).strip()
    if not raw:
        return ""
    if is_sensitive_memory("work_resume", raw):
        return "[redacted]"
    return scrub_secrets(raw)[:limit]


def _default_checkpoint_path(memory: Any = None) -> Path:
    mem_p = getattr(memory, "path", None)
    if mem_p:
        return Path(mem_p).parent / "goal_checkpoints.json"
    return DEFAULT_HOME_DIR / "goal_checkpoints.json"


def _load_goal_checkpoints(ckpt_path: Path, *, now: float, ttl_s: float) -> list[dict[str, Any]]:
    if not ckpt_path.is_file():
        return []
    try:
        raw = json.loads(ckpt_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    if not isinstance(raw, dict):
        return []
    out: list[dict[str, Any]] = []
    for ck_id, entry in raw.items():
        if not isinstance(entry, dict):
            continue
        st = str(entry.get("status") or "").strip().lower()
        if st in _DONE_GOAL_STATUSES:
            continue
        upd = float(entry.get("updated_ts") or 0.0)
        if upd > 0 and ttl_s > 0 and (now - upd) > ttl_s:
            continue
        goal = str(entry.get("goal") or "").strip()
        if not goal or is_sensitive_memory("goal", goal):
            continue
        cid = str(entry.get("checkpoint_id") or ck_id).strip()[:64]
        out.append(
            {
                "id": f"goal:{cid}",
                "raw_id": cid,
                "source": "goal",
                "title": _safe_str(goal, 120),
                "status": st or "paused",
                "target": _safe_str(goal, 200),
                "next_step": _safe_str(entry.get("reason") or "Continue saved goal checkpoint", 160),
                "completed_count": len(entry.get("completed_steps") or []),
                "updated_ts": upd,
                "safe_to_auto_resume": not bool(entry.get("pending_user_approval")),
            }
        )
    return out


def list_unfinished_work(
    *,
    memory: Any = None,
    mission_store: Any = None,
    checkpoint_path: Path | None = None,
    query: str = "",
    limit: int = 5,
    now: float | None = None,
    goal_ttl_s: float = _DEFAULT_GOAL_TTL_S,
) -> list[dict[str, Any]]:
    """Collect, filter, scrub, and rank unfinished work items across Aero's existing stores."""
    cur_ts = time.time() if now is None else float(now)
    items: list[dict[str, Any]] = []

    # 1. Resumable MissionEngine tasks
    store = mission_store
    if store is None:
        try:
            from .task_state import TaskStateStore

            store = TaskStateStore()
        except Exception:
            store = None
    if store is not None and hasattr(store, "list_missions"):
        try:
            missions = store.list_missions(limit=25)
        except Exception:
            missions = []
        for m in missions or []:
            if not isinstance(m, dict):
                continue
            st = str(m.get("status") or "").strip().upper()
            if st not in _RESUMABLE_MISSION_STATUSES:
                continue
            fkind = str(m.get("failure_kind") or "").strip().lower()
            if st == "FAILED" and fkind in _NON_RESUMABLE_FAILURE_KINDS:
                continue
            exp = float(m.get("expires_ts") or 0.0)
            if exp > 0 and cur_ts >= exp:
                continue
            tid = str(m.get("task_id") or "").strip()
            goal = str(m.get("goal") or "").strip()
            if not tid or not goal or is_sensitive_memory("mission", goal):
                continue
            steps = m.get("steps") or []
            done_n = sum(1 for s in steps if isinstance(s, dict) and s.get("status") in {"completed", "dry_run"})
            nxt = ""
            for s in steps:
                if isinstance(s, dict) and s.get("status") not in {"completed", "dry_run"}:
                    nxt = str(s.get("title") or s.get("skill") or "")
                    break
            items.append(
                {
                    "id": f"mission:{tid}",
                    "raw_id": tid,
                    "source": "mission",
                    "title": _safe_str(goal, 120),
                    "status": st,
                    "target": tid,
                    "next_step": _safe_str(nxt or m.get("result_summary") or "Resume pending mission steps", 160),
                    "completed_count": done_n,
                    "total_steps": len(steps),
                    "updated_ts": float(m.get("updated_ts") or m.get("created_ts") or 0.0),
                    "safe_to_auto_resume": st != "WAITING_APPROVAL",
                }
            )

    # 2. Resumable goal checkpoints
    ck_path = Path(checkpoint_path) if checkpoint_path is not None else _default_checkpoint_path(memory)
    items.extend(_load_goal_checkpoints(ck_path, now=cur_ts, ttl_s=goal_ttl_s))

    # 3. Saved projects with non-protected path and/or next_step
    if memory is not None and hasattr(memory, "list_projects"):
        try:
            projects = memory.list_projects(limit=20)
        except Exception:
            projects = []
        for p in projects or []:
            if not isinstance(p, dict):
                continue
            name = str(p.get("name") or "").strip()
            raw_path = str(p.get("path") or "").strip()
            nxt = str(p.get("next_step") or "").strip()
            last_t = str(p.get("last_task") or "").strip()
            if not name or (not raw_path and not nxt):
                continue
            safe_path = ""
            if raw_path:
                if raw_path.lower().startswith(("http://", "https://")):
                    safe_path = raw_path
                else:
                    is_prot, _ = is_protected_path(raw_path)
                    if is_prot:
                        continue
                    safe_path = raw_path
            items.append(
                {
                    "id": f"project:{name}",
                    "raw_id": name,
                    "source": "project",
                    "title": _safe_str(f"Project {name}", 120),
                    "status": "saved",
                    "target": safe_path,
                    "last_task": _safe_str(last_t, 120),
                    "next_step": _safe_str(nxt, 160),
                    "updated_ts": float(p.get("updated_ts") or 0.0),
                    "safe_to_auto_resume": bool(safe_path),
                }
            )

    # Optional query filtering
    q_norm = _norm(query)
    if q_norm:
        q_words = set(q_norm.split())
        scored: list[tuple[float, dict[str, Any]]] = []
        for it in items:
            hay = _norm(
                " ".join(
                    str(it.get(k) or "")
                    for k in ("raw_id", "title", "target", "last_task", "next_step", "source")
                )
            )
            if not hay:
                continue
            if q_norm in hay:
                sc = 1.0
            else:
                h_words = set(hay.split())
                overlap = len(q_words & h_words) / max(1, len(q_words))
                sc = overlap if overlap >= 0.5 else 0.0
            if sc > 0:
                scored.append((sc, it))
        scored.sort(key=lambda pair: (-pair[0], -float(pair[1].get("updated_ts") or 0.0), _SOURCE_PRIORITY.get(str(pair[1].get("source")), 9)))
        items = [pair[1] for pair in scored]
    else:
        items.sort(key=lambda it: (-float(it.get("updated_ts") or 0.0), _SOURCE_PRIORITY.get(str(it.get("source")), 9)))

    return items[: max(1, min(20, int(limit)))]


def resolve_unfinished_work(
    *,
    memory: Any = None,
    mission_store: Any = None,
    checkpoint_path: Path | None = None,
    query: str = "",
    limit: int = 3,
    now: float | None = None,
) -> dict[str, Any]:
    """Return single unambiguous unfinished item, ambiguous shortlist (<=3), or none."""
    cands = list_unfinished_work(
        memory=memory,
        mission_store=mission_store,
        checkpoint_path=checkpoint_path,
        query=query,
        limit=max(1, min(5, int(limit))),
        now=now,
    )
    if not cands:
        return {"status": "none", "candidates": []}
    if len(cands) == 1:
        return {"status": "single", "item": cands[0], "candidates": cands}
    # If caller passed a specific exact query matching one item's id/title strongly, pick it cleanly.
    q_norm = _norm(query)
    if q_norm:
        exact = [c for c in cands if q_norm == _norm(str(c.get("raw_id") or "")) or q_norm == _norm(str(c.get("title") or ""))]
        if len(exact) == 1:
            return {"status": "single", "item": exact[0], "candidates": cands[:3]}
    return {"status": "ambiguous", "candidates": cands[:3]}


def format_choices_prompt(candidates: list[dict[str, Any]], *, lang: str = "en") -> str:
    """Format a compact numbered prompt for choosing among 2-3 unfinished items."""
    parts = [f"{i + 1}. {c.get('title') or c.get('raw_id')} [{c.get('source')}:{c.get('status')}]" for i, c in enumerate(candidates[:3])]
    listing = " | ".join(parts)
    if lang == "hi":
        return f"कई अधूरे काम मिले — कौन सा खोलकर पूरा करूँ? {listing}"
    if lang == "hinglish":
        return f"Kai adhure kaam mile — kaunsa open karke pura karoon? {listing}"
    return f"Found multiple unfinished tasks — which one should I reopen and finish? {listing}"
