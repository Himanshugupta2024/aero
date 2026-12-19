"""Read-only Morning Briefing worker for Aero Phase 9.2 (Pillar A)."""

from __future__ import annotations

import datetime as dt
import json
import re
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from pathlib import Path
from typing import Any

from .brain import DEFAULT_HOME_DIR, scrub_secrets
from .memory import MemoryStore

DEFAULT_BRIEFING_CONFIG_PATH = DEFAULT_HOME_DIR / "briefing.json"
DEFAULT_BRIEFINGS_DIR = DEFAULT_HOME_DIR / "briefings"

_WMO_CODES = {
    0: "clear sky",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "foggy",
    48: "foggy",
    51: "light drizzle",
    53: "drizzle",
    61: "light rain",
    63: "rain",
    65: "heavy rain",
    80: "rain showers",
    95: "thunderstorm",
}


def load_briefing_config(path: Path | None = None) -> dict[str, Any]:
    """Load optional ~/.aero/briefing.json (city, lat, lon, ics_url) without raising."""
    target = path or DEFAULT_BRIEFING_CONFIG_PATH
    if not target.is_file():
        return {}
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _is_https_url(url: str) -> bool:
    return (url or "").strip().lower().startswith("https://")


def _fetch_open_meteo(lat: float, lon: float, city: str = "", *, timeout_s: float = 2.5) -> dict[str, Any] | None:
    """Fetch current weather from free no-key open-meteo.com API."""
    params = urllib.parse.urlencode(
        {
            "latitude": f"{float(lat):.4f}",
            "longitude": f"{float(lon):.4f}",
            "current": "temperature_2m,weather_code",
            "timezone": "auto",
        }
    )
    url = f"https://api.open-meteo.com/v1/forecast?{params}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Aero/1.0"})
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            if int(getattr(resp, "status", 200)) >= 400:
                return None
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        cur = data.get("current") or {}
        if "temperature_2m" not in cur:
            return None
        code = int(cur.get("weather_code", -1))
        return {
            "city": (city or "").strip(),
            "temp_c": round(float(cur["temperature_2m"]), 1),
            "condition": _WMO_CODES.get(code, f"code {code}"),
        }
    except Exception:
        return None


def parse_ics_today(ics_text: str, today: dt.date) -> list[dict[str, str]]:
    """Minimal stdlib VEVENT parser returning today's events sorted by start time."""
    if not ics_text:
        return []
    # Unfold folded ICS lines (CRLF + space/tab).
    unfolded = re.sub(r"\r?\n[ \t]", "", ics_text)
    today_compact = today.strftime("%Y%m%d")
    events: list[dict[str, str]] = []
    for block in unfolded.split("BEGIN:VEVENT")[1:]:
        body = block.split("END:VEVENT", 1)[0]
        summary = ""
        dtstart = ""
        for raw_line in body.splitlines():
            line = raw_line.strip()
            if line.startswith("SUMMARY:"):
                summary = line.split(":", 1)[1].strip()
            elif line.startswith("DTSTART"):
                val = line.split(":", 1)[1].strip() if ":" in line else ""
                if val.startswith(today_compact):
                    dtstart = val
        if dtstart and summary:
            hhmm = "all-day"
            if "T" in dtstart and len(dtstart) >= 13:
                tpart = dtstart.split("T", 1)[1]
                hhmm = f"{tpart[0:2]}:{tpart[2:4]}"
            events.append({"start": hhmm, "title": scrub_secrets(summary)[:80]})
    events.sort(key=lambda e: e["start"])
    return events[:10]


def _fetch_ics_events(ics_url: str, today: dt.date, *, timeout_s: float = 2.5) -> list[dict[str, str]]:
    if not _is_https_url(ics_url):
        return []
    try:
        req = urllib.request.Request(ics_url.strip(), headers={"User-Agent": "Aero/1.0"})
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            if int(getattr(resp, "status", 200)) >= 400:
                return []
            raw = resp.read(256_000).decode("utf-8", errors="ignore")
        return parse_ics_today(raw, today)
    except Exception:
        return []


def _recent_downloads(downloads_dir: Path | None = None, *, hours: int = 24) -> list[str]:
    folder = downloads_dir or (Path.home() / "Downloads")
    if not folder.is_dir():
        return []
    cutoff = time.time() - (hours * 3600.0)
    hits: list[tuple[float, str]] = []
    try:
        for p in folder.iterdir():
            if not p.is_file() or p.name.startswith("."):
                continue
            low = p.name.lower()
            if low.endswith((".pem", ".key", ".pfx")) or low == ".env":
                continue
            try:
                mt = p.stat().st_mtime
            except OSError:
                continue
            if mt >= cutoff:
                hits.append((mt, p.name))
    except OSError:
        return []
    hits.sort(reverse=True)
    return [name for _, name in hits[:5]]


def _format_spoken_summary(data: dict[str, Any], *, lang: str = "en", max_chars: int = 220) -> str:
    lcode = (lang or "en").strip().lower()
    t_str = data["time"]
    n_timers = len(data["timers"])
    n_app = len(data["approvals"])
    n_ev = len(data["events"])
    n_due_jobs = int(data.get("due_job_followups") or 0)
    n_dl = len(data["recent_downloads"])
    weather = data.get("weather")

    parts: list[str] = []
    if lcode == "hi":
        from .user_config import morning_greeting

        parts.append(morning_greeting(t_str, lang="hi"))
        if weather:
            loc = f"{weather['city']} में " if weather.get("city") else ""
            parts.append(f"{loc}{weather['temp_c']} डिग्री।")
        if n_ev:
            parts.append(f"आज {n_ev} कैलेंडर इवेंट हैं।")
        if n_due_jobs:
            parts.append(f"{n_due_jobs} जॉब फॉलो-अप बकाया हैं।")
        if n_app:
            parts.append(f"{n_app} अप्रूवल पेंडिंग हैं।")
        elif n_timers:
            parts.append(f"{n_timers} रिमाइंडर सेट हैं।")
        else:
            parts.append("कोई पेंडिंग रिमाइंडर नहीं है।")
    elif lcode == "hinglish":
        from .user_config import morning_greeting

        parts.append(morning_greeting(t_str, lang="hinglish"))
        if weather:
            loc = f"{weather['city']} me " if weather.get("city") else ""
            parts.append(f"Weather {loc}{weather['temp_c']}C, {weather['condition']}.")
        if n_ev:
            parts.append(f"Aaj {n_ev} calendar event(s) hain.")
        if n_due_jobs:
            parts.append(f"{n_due_jobs} job follow-up(s) due hain.")
        if n_app:
            parts.append(f"{n_app} pending approval hai.")
        elif n_timers:
            parts.append(f"{n_timers} reminder set hain.")
        else:
            parts.append("Aaj koi pending reminder nahi hai.")
        if n_dl:
            parts.append(f"Downloads me {n_dl} nayi file.")
    else:
        from .user_config import morning_greeting

        parts.append(morning_greeting(t_str, lang="en"))
        if weather:
            loc = f" in {weather['city']}" if weather.get("city") else ""
            parts.append(f"Weather{loc}: {weather['temp_c']}C, {weather['condition']}.")
        if n_ev:
            parts.append(f"{n_ev} calendar event(s) today.")
        if n_due_jobs:
            parts.append(f"{n_due_jobs} job follow-up(s) due.")
        if n_app:
            parts.append(f"{n_app} pending approval(s).")
        elif n_timers:
            parts.append(f"{n_timers} active reminder(s).")
        else:
            parts.append("No pending reminders.")
        if n_dl:
            parts.append(f"{n_dl} new download(s).")

    out = " ".join(parts).strip()
    return out if len(out) <= max_chars else out[: max_chars - 3].rstrip() + "..."


def _render_markdown(data: dict[str, Any]) -> str:
    lines = [
        f"# Aero Morning Briefing — {data['date']} ({data['time']})",
        "",
        f"> {data['spoken_summary']}",
        "",
    ]
    w = data.get("weather")
    if w:
        lines.append(f"- **Weather:** {w.get('city') or 'Configured location'} — {w['temp_c']}°C, {w['condition']}")
    lines.append(f"- **Pending approvals:** {len(data['approvals'])}")
    for ap in data["approvals"][:5]:
        lines.append(f"  - `[{ap['id']}]` {ap['summary']}")
    lines.append(f"- **Active reminders:** {len(data['timers'])}")
    for tm in data["timers"][:5]:
        lines.append(f"  - {tm['due']} — {tm['message']}")
    lines.append(f"- **Calendar events today:** {len(data['events'])}")
    for ev in data["events"][:5]:
        lines.append(f"  - `{ev['start']}` {ev['title']}")
    due_jobs = int(data.get("due_job_followups") or 0)
    if due_jobs:
        lines.append(f"- **Overdue job follow-ups:** {due_jobs}")
    lines.append(f"- **Recent downloads (24h):** {len(data['recent_downloads'])}")
    for fn in data["recent_downloads"]:
        lines.append(f"  - `{fn}`")
    return "\n".join(lines) + "\n"


def build_briefing(
    *,
    memory: MemoryStore | None = None,
    config_path: Path | None = None,
    briefings_dir: Path | None = None,
    downloads_dir: Path | None = None,
    lang: str = "en",
    save: bool = True,
    now_dt: dt.datetime | None = None,
    timeout_s: float = 2.5,
) -> dict[str, Any]:
    """Assemble a concise, strictly read-only briefing in <5s (gracefully omits offline sources)."""
    mem = memory or MemoryStore()
    cfg = load_briefing_config(config_path)
    now = now_dt or dt.datetime.now()

    timers_raw = mem.list_timers()
    timers = [
        {
            "id": tid,
            "due": dt.datetime.fromtimestamp(fa).strftime("%H:%M"),
            "message": msg,
        }
        for tid, fa, _sec, msg in timers_raw
    ]
    approvals_raw = mem.list_approvals(status="pending", limit=20)
    approvals = [{"id": a["id"], "source": a["source"], "summary": a["summary"]} for a in approvals_raw]
    recent_dl = _recent_downloads(downloads_dir)

    weather: dict[str, Any] | None = None
    events: list[dict[str, str]] = []
    futs: dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        if cfg.get("lat") is not None and cfg.get("lon") is not None:
            futs["weather"] = pool.submit(
                _fetch_open_meteo,
                float(cfg["lat"]),
                float(cfg["lon"]),
                str(cfg.get("city") or ""),
                timeout_s=timeout_s,
            )
        ics_url = str(cfg.get("ics_url") or "").strip()
        if ics_url:
            futs["events"] = pool.submit(_fetch_ics_events, ics_url, now.date(), timeout_s=timeout_s)
        for key, fut in futs.items():
            try:
                val = fut.result(timeout=timeout_s + 0.3)
                if key == "weather":
                    weather = val
                elif key == "events" and isinstance(val, list):
                    events = val
            except (FuturesTimeout, Exception):
                pass

    # Merge local SQLite calendar events with optional external ICS (deduped by HH:MM + lower title).
    day_start = dt.datetime.combine(now.date(), dt.time.min).timestamp()
    day_end = day_start + 86400.0
    local_events_raw = mem.list_calendar_events(start_ts=day_start, end_ts=day_end, include_done=False, limit=25)
    merged_events: list[dict[str, str]] = []
    seen_ev: set[tuple[str, str]] = set()
    for ev in local_events_raw:
        hhmm = dt.datetime.fromtimestamp(float(ev["start_ts"])).strftime("%H:%M")
        title = str(ev["title"])
        key = (hhmm, title.strip().lower())
        if key not in seen_ev:
            seen_ev.add(key)
            merged_events.append({"start": hhmm, "title": title})
    for ev in events:
        hhmm = str(ev.get("start") or "")
        title = str(ev.get("title") or "")
        key = (hhmm, title.strip().lower())
        if key not in seen_ev:
            seen_ev.add(key)
            merged_events.append({"start": hhmm, "title": title})
    merged_events.sort(key=lambda e: e["start"])
    job_stats = mem.job_application_stats(now_ts=now.timestamp())

    data: dict[str, Any] = {
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M"),
        "lang": (lang or "en").strip().lower(),
        "weather": weather,
        "events": merged_events[:15],
        "due_job_followups": int(job_stats.get("due_followups") or 0),
        "timers": timers,
        "approvals": approvals,
        "recent_downloads": recent_dl,
        "saved_path": "",
    }
    data["spoken_summary"] = _format_spoken_summary(data, lang=data["lang"])
    md = _render_markdown(data)
    data["markdown"] = md
    if save:
        out_dir = briefings_dir or DEFAULT_BRIEFINGS_DIR
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / f"{data['date']}.md"
            out_path.write_text(md, encoding="utf-8")
            data["saved_path"] = str(out_path)
        except OSError:
            pass
    return data
