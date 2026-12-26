"""Unified, privacy-safe read-only ContextBundle wrapping Aero's existing memory layers."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from ..brain import scrub_secrets
from ..memory import is_sensitive_memory


@dataclass(slots=True)
class ContextBundle:
    """Four-layer context snapshot isolated per task with freshness & provenance."""

    working_task: dict[str, Any] | None = None
    active_app: str = ""
    open_apps: tuple[str, ...] = ()
    foreground_title: str = ""
    foreground_sensitive: bool = False
    unfinished_work: list[dict[str, Any]] = field(default_factory=list)
    episodic_hits: list[dict[str, Any]] = field(default_factory=list)
    semantic_facts: list[dict[str, Any]] = field(default_factory=list)
    procedural_hints: list[dict[str, Any]] = field(default_factory=list)
    resource_pressure: dict[str, Any] = field(default_factory=lambda: {"level": "normal", "reasons": []})
    contradictions: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    captured_ts: float = field(default_factory=time.time)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "active_app": self.active_app,
            "open_apps": list(self.open_apps)[:8],
            "foreground_sensitive": self.foreground_sensitive,
            "has_working_task": self.working_task is not None,
            "unfinished_count": len(self.unfinished_work),
            "episodic_count": len(self.episodic_hits),
            "semantic_count": len(self.semantic_facts),
            "procedural_count": len(self.procedural_hints),
            "pressure_level": str(self.resource_pressure.get("level") or "normal"),
            "contradictions": list(self.contradictions)[:3],
            "sources": list(self.sources)[:8],
        }


def _safe_text(val: Any, limit: int = 120) -> str:
    raw = " ".join(str(val or "").split()).strip()
    if not raw or is_sensitive_memory("ctx", raw):
        return ""
    return scrub_secrets(raw)[:limit]


def _extract_working_task(context_mgr: Any, *, now_ts: float) -> dict[str, Any] | None:
    if context_mgr is None or not hasattr(context_mgr, "get_active_task"):
        return None
    try:
        raw = context_mgr.get_active_task()
    except Exception:
        return None
    if raw is None:
        return None
    if isinstance(raw, dict):
        if str(raw.get("task_status") or "active").lower() in {"expired", "cancelled", "closed"}:
            return None
        exp = float(raw.get("expires_at_ts") or 0.0)
        if exp > 0 and now_ts >= exp:
            return None
        return {
            "task_id": str(raw.get("active_task_id") or raw.get("task_id") or ""),
            "task_type": str(raw.get("active_task_type") or ""),
            "intent": _safe_text(raw.get("previous_user_intent") or "", 140),
            "entities": dict(raw.get("entities") or {}),
            "window_contexts": dict(raw.get("window_contexts") or {}),
        }
    # Dataclass ActiveTaskContext
    exp_dc = float(getattr(raw, "expires_at", 0.0) or 0.0)
    if exp_dc > 0 and now_ts >= exp_dc:
        return None
    return {
        "task_id": str(getattr(raw, "task_id", "") or ""),
        "task_type": str(getattr(raw, "task_type", "") or ""),
        "intent": _safe_text(getattr(raw, "previous_request", "") or "", 140),
        "entities": {"last_app": str(getattr(raw, "active_app", "") or "")},
        "window_contexts": {},
    }


def _detect_contradictions(facts: list[dict[str, Any]]) -> list[str]:
    seen: dict[str, str] = {}
    out: list[str] = []
    for f in facts:
        k = str(f.get("key") or "").strip().lower()
        v = str(f.get("value") or "").strip()
        if not k or not v:
            continue
        if k in seen and seen[k].lower() != v.lower():
            out.append(f"Conflicting values for preference '{k}'.")
        else:
            seen[k] = v
    return out[:5]


def build_context_bundle(
    query: str,
    *,
    context_mgr: Any = None,
    memory: Any = None,
    mission_store: Any = None,
    screen_title: str = "",
    screen_sensitive: bool = False,
    open_apps: list[str] | tuple[str, ...] = (),
    active_app_hint: str = "",
    pressure: dict[str, Any] | None = None,
    include_unfinished: bool = False,
    now_ts: float | None = None,
) -> ContextBundle:
    """Gather relevant, fresh, non-sensitive context without cross-task contamination."""
    ts = time.time() if now_ts is None else float(now_ts)
    sources: list[str] = []

    wt = _extract_working_task(context_mgr, now_ts=ts)
    if wt is not None:
        sources.append("working_context")

    clean_open = tuple(
        dict.fromkeys(_safe_text(a, 40) for a in (open_apps or ()) if _safe_text(a, 40))
    )
    if clean_open:
        sources.append("open_windows")

    safe_title = "" if screen_sensitive else _safe_text(screen_title, 120)
    if safe_title:
        sources.append("screen_title")
    elif screen_sensitive:
        sources.append("screen_redacted")

    # Determine active app preferring explicit hint -> non-expired working context -> screen title.
    active_app = _safe_text(active_app_hint, 40)
    if not active_app and wt is not None:
        ents = wt.get("entities") or {}
        active_app = _safe_text(ents.get("last_app") or "", 40)
    if not active_app and safe_title:
        tl = safe_title.lower()
        for app_tok in ("spotify", "brave", "chrome", "edge", "antigravity", "vscode", "vlc", "notepad"):
            if app_tok in tl:
                active_app = app_tok
                break

    # Retrieve semantic/episodic/procedural hints safely (read-only, bounded).
    sem_facts: list[dict[str, Any]] = []
    epi_hits: list[dict[str, Any]] = []
    proc_hints: list[dict[str, Any]] = []
    if memory is not None:
        if hasattr(memory, "list_facts"):
            try:
                for row in (memory.list_facts(limit=12) or []):
                    if not isinstance(row, dict):
                        continue
                    k = _safe_text(row.get("key") or "", 48)
                    v = _safe_text(row.get("value") or "", 100)
                    if k and v:
                        sem_facts.append({"key": k, "value": v, "source": str(row.get("source") or "memory")})
                if sem_facts:
                    sources.append("semantic_memory")
            except Exception:
                pass
        if query and hasattr(memory, "search_memories"):
            try:
                for row in (memory.search_memories(query, limit=4) or []):
                    if not isinstance(row, dict):
                        continue
                    txt = _safe_text(row.get("summary") or row.get("text") or row.get("value") or "", 140)
                    if txt:
                        epi_hits.append({"text": txt, "source": str(row.get("source") or "episodic")})
                if epi_hits:
                    sources.append("episodic_memory")
            except Exception:
                pass
        if hasattr(memory, "list_macros"):
            try:
                for row in (memory.list_macros(limit=5) or []):
                    if isinstance(row, dict) and row.get("key"):
                        proc_hints.append({"name": _safe_text(row.get("key"), 40), "source": "macro"})
                if proc_hints:
                    sources.append("procedural_memory")
            except Exception:
                pass

    unfinished: list[dict[str, Any]] = []
    if include_unfinished and (memory is not None or mission_store is not None):
        try:
            from ..work_resume import list_unfinished_work

            unfinished = list_unfinished_work(
                memory=memory,
                mission_store=mission_store,
                query="",
                limit=5,
                now=ts,
            )
            if unfinished:
                sources.append("unfinished_work")
        except Exception:
            unfinished = []

    if pressure is None:
        try:
            from ..resources import assess_resource_pressure

            pressure = assess_resource_pressure()
        except Exception:
            pressure = {"level": "normal", "reasons": []}
    sources.append("resources")

    return ContextBundle(
        working_task=wt,
        active_app=active_app.lower(),
        open_apps=clean_open,
        foreground_title=safe_title,
        foreground_sensitive=bool(screen_sensitive),
        unfinished_work=unfinished,
        episodic_hits=epi_hits,
        semantic_facts=sem_facts,
        procedural_hints=proc_hints,
        resource_pressure=dict(pressure) if isinstance(pressure, dict) else {"level": "normal", "reasons": []},
        contradictions=_detect_contradictions(sem_facts),
        sources=sources,
        captured_ts=ts,
    )
