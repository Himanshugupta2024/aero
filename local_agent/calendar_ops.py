"""Smart Local Calendar helpers (English/Hinglish date parsing + conflict detection)."""

from __future__ import annotations

import datetime as dt
import re
from typing import Any

from .memory import MemoryStore

_DATE_ISO_RE = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
_TIME_24_RE = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\s*(am|pm)?\b", re.I)
_TIME_12_RE = re.compile(r"\b(1[0-2]|0?[1-9])\s*(am|pm|baje)\b", re.I)
_DUR_HR_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:h|hr|hrs|hour|hours|ghante|ghanta)\b", re.I)
_DUR_MIN_RE = re.compile(r"\b(\d+)\s*(?:m|min|mins|minute|minutes|minit)\b", re.I)


def parse_event_when(
    text: str,
    *,
    now_dt: dt.datetime | None = None,
    default_duration_min: int = 60,
) -> tuple[float | None, float | None, str]:
    """Parse English/Hinglish event time into (start_ts, end_ts, error_msg)."""
    raw = " ".join((text or "").strip().split())
    if not raw:
        return None, None, "Missing event date/time."
    base = now_dt or dt.datetime.now()
    low = raw.lower()

    # Day selection
    target_date = base.date()
    m_iso = _DATE_ISO_RE.search(low)
    if m_iso:
        try:
            target_date = dt.date(int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3)))
        except ValueError:
            return None, None, f"Invalid calendar date '{m_iso.group(0)}'."
    elif re.search(r"\b(?:parso|day after tomorrow)\b", low):
        target_date = base.date() + dt.timedelta(days=2)
    elif re.search(r"\b(?:tomorrow|kal)\b", low):
        target_date = base.date() + dt.timedelta(days=1)

    # Time selection
    hour = 0
    minute = 0
    found_time = False
    m24 = _TIME_24_RE.search(low)
    if m24:
        hour = int(m24.group(1))
        minute = int(m24.group(2))
        mer = (m24.group(3) or "").lower()
        if mer == "pm" and hour < 12:
            hour += 12
        elif mer == "am" and hour == 12:
            hour = 0
        found_time = True
    else:
        m12 = _TIME_12_RE.search(low)
        if m12:
            hour = int(m12.group(1))
            mer = m12.group(2).lower()
            if mer == "pm" and hour < 12:
                hour += 12
            elif mer == "am" and hour == 12:
                hour = 0
            elif mer == "baje":
                if any(w in low for w in ("shaam", "sham", "raat", "evening", "night")) and hour < 12:
                    hour += 12
                elif hour < 7 and "subah" not in low and "morning" not in low:
                    hour += 12
            found_time = True
    if not found_time:
        return None, None, f"Could not find a time in '{raw}' (try e.g. 'tomorrow 10am' or '2026-12-20 14:30')."

    # Duration
    dur_min = max(15, int(default_duration_min))
    mh = _DUR_HR_RE.search(low)
    mm = _DUR_MIN_RE.search(low)
    if mh:
        dur_min = max(15, int(round(float(mh.group(1)) * 60.0)))
    elif mm:
        dur_min = max(15, int(mm.group(1)))

    start_dt = dt.datetime.combine(target_date, dt.time(hour=hour, minute=minute))
    end_dt = start_dt + dt.timedelta(minutes=dur_min)
    return start_dt.timestamp(), end_dt.timestamp(), ""


def detect_conflicts(
    memory: MemoryStore,
    start_ts: float,
    end_ts: float,
    *,
    exclude_id: int | None = None,
) -> list[dict[str, object]]:
    """Return scheduled events overlapping [start_ts, end_ts) (back-to-back events do NOT conflict)."""
    events = memory.list_calendar_events(
        start_ts=start_ts - 86400.0,
        end_ts=end_ts + 86400.0,
        include_done=False,
        limit=100,
    )
    out: list[dict[str, object]] = []
    for ev in events:
        if str(ev.get("status")) != "scheduled":
            continue
        if exclude_id is not None and int(ev.get("id") or 0) == int(exclude_id):
            continue
        es = float(ev.get("start_ts") or 0.0)
        ee = float(ev.get("end_ts") or 0.0)
        if es < end_ts and start_ts < ee:
            out.append(ev)
    return out


def find_all_conflicts(memory: MemoryStore, *, days: int = 14) -> list[tuple[dict[str, object], dict[str, object]]]:
    """Return overlapping pairs among upcoming scheduled events."""
    now = dt.datetime.now().timestamp()
    events = [
        e
        for e in memory.list_calendar_events(start_ts=now - 3600.0, end_ts=now + days * 86400.0, include_done=False, limit=100)
        if str(e.get("status")) == "scheduled"
    ]
    events.sort(key=lambda e: float(e.get("start_ts") or 0.0))
    pairs: list[tuple[dict[str, object], dict[str, object]]] = []
    for i in range(len(events)):
        for j in range(i + 1, len(events)):
            if float(events[j]["start_ts"]) < float(events[i]["end_ts"]):
                pairs.append((events[i], events[j]))
            else:
                break
    return pairs


def today_bounds(now_dt: dt.datetime | None = None) -> tuple[float, float]:
    now = now_dt or dt.datetime.now()
    start = dt.datetime.combine(now.date(), dt.time.min)
    end = start + dt.timedelta(days=1)
    return start.timestamp(), end.timestamp()


def format_events(events: list[dict[str, Any]], *, empty_msg: str = "No calendar events found.") -> str:
    if not events:
        return empty_msg
    lines: list[str] = []
    for ev in events:
        st = dt.datetime.fromtimestamp(float(ev["start_ts"]))
        en = dt.datetime.fromtimestamp(float(ev["end_ts"]))
        loc = f" @ {ev['location']}" if ev.get("location") else ""
        lines.append(
            f"  [#{ev['id']}] {st.strftime('%Y-%m-%d %H:%M')}-{en.strftime('%H:%M')}  {ev['title']}{loc} ({ev['status']})"
        )
    return "\n".join(lines)
