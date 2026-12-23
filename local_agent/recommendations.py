"""Read-only proactive workflow recommendations for Aero P4.

Mines existing episodes, scrubbed utterances.jsonl, and pending Approval Inbox items.
Strictly suggestion-only and approval-gated — never auto-creates macros, aliases, or playbooks.
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

from .brain import DEFAULT_HOME_DIR, scrub_secrets
from .memory import MemoryStore

DEFAULT_UTTERANCES_PATH = DEFAULT_HOME_DIR / "utterances.jsonl"
_NORM_WS = re.compile(r"\s+")
_MAX_TAIL_BYTES = 131_072


def _norm_phrase(text: str) -> str:
    clean = scrub_secrets(_NORM_WS.sub(" ", (text or "").strip().lower())).strip(" .!?,।")
    return clean[:90]


def _recent_not_understood(path: Path, *, days: int = 14, now: float | None = None) -> list[tuple[str, int]]:
    if not path.is_file():
        return []
    cur = time.time() if now is None else float(now)
    cutoff = cur - (max(1, int(days)) * 86400.0)
    try:
        size = path.stat().st_size
        with path.open("rb") as fh:
            if size > _MAX_TAIL_BYTES:
                fh.seek(size - _MAX_TAIL_BYTES)
                fh.readline()
            lines = fh.read().decode("utf-8", errors="replace").splitlines()
    except Exception:
        return []

    counts: Counter[str] = Counter()
    for line in lines:
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        ts = float(obj.get("ts") or 0.0)
        if ts > 0 and ts < cutoff:
            continue
        if str(obj.get("status") or "").lower() != "not_understood":
            continue
        raw = str(obj.get("normalized_text") or obj.get("utterance") or "").strip()
        key = _norm_phrase(raw)
        if len(key.split()) < 2 or "***" in key:
            continue
        counts[key] += 1
    return [(k, c) for k, c in counts.most_common(6) if c >= 2]


def _repeated_episode_pairs(memory: MemoryStore, *, min_count: int = 3, limit_eps: int = 120) -> list[tuple[tuple[str, str], int]]:
    eps = memory.recent_episodes(limit=limit_eps)
    if len(eps) < 2:
        return []
    seq_cmds = [_norm_phrase(cmd) for cmd, out, _app in eps if (cmd or "").strip() and "fail" not in (out or "").lower() and "err" not in (out or "").lower()]
    seq_cmds = [c for c in seq_cmds if len(c) >= 3 and "***" not in c]
    counts: Counter[tuple[str, str]] = Counter()
    for i in range(len(seq_cmds) - 1):
        pair = (seq_cmds[i], seq_cmds[i + 1])
        if pair[0] != pair[1]:
            counts[pair] += 1
    return [(p, c) for p, c in counts.most_common(4) if c >= max(2, int(min_count))]


def generate_recommendations(
    *,
    memory: MemoryStore | None = None,
    utterances_path: Path | None = None,
    gap_store: Any = None,
    limit: int = 3,
    min_habit_count: int = 3,
    now: float | None = None,
) -> list[dict[str, Any]]:
    """Return top-N read-only, approval-gated workflow suggestions (never mutates DB)."""
    mem = memory or MemoryStore()
    u_path = utterances_path or DEFAULT_UTTERANCES_PATH
    cap = max(1, min(10, int(limit)))
    cards: list[dict[str, Any]] = []

    try:
        pending_app = mem.list_approvals(status="pending", limit=20)
    except Exception:
        pending_app = []
    if pending_app:
        cards.append({
            "id": "pending-approvals",
            "kind": "approvals",
            "score": 100 + len(pending_app),
            "title": f"{len(pending_app)} pending approval(s) in Inbox",
            "reason": "Actions are paused until you approve or deny them.",
            "command_hint": "aero inbox list",
            "approval_required": True,
        })

    for (a, b), count in _repeated_episode_pairs(mem, min_count=min_habit_count):
        cards.append({
            "id": f"habit:{a[:20]}>{b[:20]}",
            "kind": "macro_suggestion",
            "score": 60 + count * 5,
            "title": f"Save repeated workflow ({count}x)",
            "reason": f"'{a[:36]}' -> '{b[:36]}' ran together {count} times.",
            "command_hint": "aero learn habits --scan",
            "approval_required": True,
        })

    for phrase, count in _recent_not_understood(u_path, days=14, now=now):
        cards.append({
            "id": f"alias:{phrase[:28]}",
            "kind": "alias_review",
            "score": 40 + count * 4,
            "title": f"Unrecognized phrase repeated ({count}x)",
            "reason": f"'{phrase[:48]}' was not understood {count} times recently.",
            "command_hint": "aero learn corrections",
            "approval_required": True,
        })

    try:
        from .capability_gaps import list_capability_gaps

        gaps = list_capability_gaps(gap_store if gap_store is not None else mem, status="open", limit=10)
    except Exception:
        gaps = []
    for g in gaps:
        occ = int(g.get("occurrences") or 0)
        if occ < 2:
            continue
        cap_slug = str(g.get("missing_capability") or "general.unknown")
        cards.append({
            "id": f"gap:{cap_slug[:32]}",
            "kind": "capability_gap",
            "score": 35 + occ * 3,
            "title": f"Recurring missing skill: {cap_slug} ({occ}x)",
            "reason": f"Open capability gap hit {occ} times; review before proposing a skill.",
            "command_hint": "aero gaps list",
            "approval_required": True,
        })

    cards.sort(key=lambda c: (-int(c["score"]), str(c["id"])))
    return cards[:cap]
