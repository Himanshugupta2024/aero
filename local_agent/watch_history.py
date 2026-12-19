"""Watch & activity resume helper (exact timestamp via CDP + read-only Chrome History fallback).

Worker contract:
- Goal: Snapshot active videos/media files and resume yesterday's or last watched video.
- Inputs: MemoryStore, optional day_offset (1=yesterday), optional title query.
- Outputs: Structured dict with ok/source/title/target/position_sec/exact_day/note.
- Constraints: Strictly http(s) URLs or existing local media files; temp-copied read-only History DB;
  never reads cookies, passwords, or Login Data.
- Failure cases: No matching entry returns ok=False with clear explanation.
"""

from __future__ import annotations

import datetime as _dt
import os
import shutil
import sqlite3
import tempfile
import time
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from .memory import MemoryStore

VIDEO_EXTS = frozenset({".mp4", ".mkv", ".webm", ".avi", ".mov", ".m4v", ".wmv"})
_CHROME_EPOCH_OFFSET_US = 11644473600 * 1_000_000


def _unix_to_chrome_us(ts: float) -> int:
    return int(ts * 1_000_000) + _CHROME_EPOCH_OFFSET_US


def _chrome_us_to_unix(chrome_us: int) -> float:
    return (float(chrome_us) - _CHROME_EPOCH_OFFSET_US) / 1_000_000.0


def format_resume_url(url: str, position_sec: int = 0) -> str:
    """Append/update YouTube &t=<sec>s when position_sec >= 5; preserve safe http(s) URLs otherwise."""
    raw = (url or "").strip()
    if not raw.lower().startswith(("http://", "https://")):
        return raw
    pos = max(0, int(position_sec or 0))
    if pos < 5:
        return raw
    try:
        parsed = urlparse(raw)
        host = (parsed.hostname or "").lower()
        if "youtube.com" not in host and "youtu.be" not in host:
            return raw
        params = [(k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=True) if k.lower() != "t"]
        params.append(("t", f"{pos}s"))
        return urlunparse(parsed._replace(query=urlencode(params)))
    except Exception:
        return raw


def _default_chrome_history_paths() -> list[Path]:
    if os.name != "nt":
        return []
    local = os.environ.get("LOCALAPPDATA") or ""
    if not local:
        return []
    ud = Path(local) / "Google" / "Chrome" / "User Data"
    if not ud.is_dir():
        return []
    cands: list[Path] = []
    for name in ("Default",):
        h = ud / name / "History"
        if h.is_file():
            cands.append(h)
    for prof in sorted(ud.glob("Profile *")):
        h = prof / "History"
        if h.is_file():
            cands.append(h)
    cands.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return cands[:4]


def read_chrome_history_videos(
    *,
    history_paths: list[Path] | None = None,
    since_ts: float | None = None,
    until_ts: float | None = None,
    query: str = "",
    max_items: int = 10,
) -> list[dict[str, Any]]:
    """Read-only temp-copied lookup of YouTube watch URLs from Chrome History (URL+title only, no cookies)."""
    paths = list(history_paths) if history_paths is not None else _default_chrome_history_paths()
    if not paths:
        return []
    q_low = " ".join((query or "").lower().split()).strip()
    out: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    since_us = _unix_to_chrome_us(since_ts) if since_ts is not None else 0
    until_us = _unix_to_chrome_us(until_ts) if until_ts is not None else _unix_to_chrome_us(time.time() + 3600)

    for src in paths:
        if not src.is_file():
            continue
        try:
            with tempfile.TemporaryDirectory() as td:
                dst = Path(td) / "History"
                shutil.copy2(src, dst)
                conn = sqlite3.connect(str(dst), timeout=2.0)
                try:
                    rows = conn.execute(
                        "SELECT url, title, last_visit_time FROM urls "
                        "WHERE (url LIKE '%youtube.com/watch%' OR url LIKE '%youtu.be/%') "
                        "AND last_visit_time >= ? AND last_visit_time <= ? "
                        "ORDER BY last_visit_time DESC LIMIT 80",
                        (since_us, until_us),
                    ).fetchall()
                finally:
                    conn.close()
        except Exception:
            continue
        for raw_url, raw_title, lvt in rows:
            u = str(raw_url or "").strip()
            t = " ".join(str(raw_title or "").split()).strip()
            if not u.lower().startswith(("http://", "https://")) or u in seen_urls:
                continue
            if q_low and q_low not in t.lower() and q_low not in u.lower():
                continue
            seen_urls.add(u)
            out.append(
                {
                    "kind": "video",
                    "title": t or u,
                    "target": u,
                    "position_sec": 0,
                    "app": "chrome_history",
                    "ts": _chrome_us_to_unix(int(lvt)),
                }
            )
            if len(out) >= max_items:
                break
        if len(out) >= max_items:
            break
    out.sort(key=lambda r: float(r["ts"]), reverse=True)
    return out[:max_items]


def resolve_resume_video(
    memory: MemoryStore,
    *,
    day_offset: int | None = None,
    query: str = "",
    history_paths: list[Path] | None = None,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Find best video/media file to resume (watch_history first, Chrome History URL-only fallback)."""
    hit = memory.get_latest_watch(kind="video", day_offset=day_offset, query=query, now_ts=now_ts)
    if hit and hit.get("exact_day", True):
        tgt = str(hit["target"])
        pos = int(hit.get("position_sec") or 0)
        is_web = tgt.lower().startswith(("http://", "https://"))
        if is_web or (Path(tgt).is_file() and Path(tgt).suffix.lower() in VIDEO_EXTS):
            return {
                "ok": True,
                "source": "watch_history",
                "kind": str(hit["kind"]),
                "title": str(hit["title"]),
                "target": format_resume_url(tgt, pos) if is_web else tgt,
                "raw_target": tgt,
                "position_sec": pos,
                "exact_day": True,
                "note": f"at {pos}s" if pos >= 5 else "from Aero watch history",
            }

    # Try read-only Chrome History fallback (URL + title only, no exact second timestamp).
    since_ts: float | None = None
    until_ts: float | None = None
    if day_offset is not None:
        ref = _dt.datetime.fromtimestamp(now_ts if now_ts is not None else time.time()).astimezone()
        day = ref.date() - _dt.timedelta(days=max(0, int(day_offset)))
        start_dt = _dt.datetime.combine(day, _dt.time.min).astimezone()
        end_dt = _dt.datetime.combine(day, _dt.time.max).astimezone()
        since_ts, until_ts = start_dt.timestamp(), end_dt.timestamp()
    hist_hits = read_chrome_history_videos(
        history_paths=history_paths,
        since_ts=since_ts,
        until_ts=until_ts,
        query=query,
        max_items=5,
    )
    if hist_hits:
        best = hist_hits[0]
        return {
            "ok": True,
            "source": "chrome_history",
            "kind": "video",
            "title": str(best["title"]),
            "target": str(best["target"]),
            "raw_target": str(best["target"]),
            "position_sec": 0,
            "exact_day": True if day_offset is not None else True,
            "note": "from Chrome History (URL only; use Aero Debug Chrome for exact second resume)",
        }

    # Fall back to newest entry even if from a different day.
    if hit:
        tgt = str(hit["target"])
        pos = int(hit.get("position_sec") or 0)
        is_web = tgt.lower().startswith(("http://", "https://"))
        if is_web or (Path(tgt).is_file() and Path(tgt).suffix.lower() in VIDEO_EXTS):
            return {
                "ok": True,
                "source": "watch_history",
                "kind": str(hit["kind"]),
                "title": str(hit["title"]),
                "target": format_resume_url(tgt, pos) if is_web else tgt,
                "raw_target": tgt,
                "position_sec": pos,
                "exact_day": False,
                "note": "no video found for yesterday; resuming most recent saved video",
            }

    return {
        "ok": False,
        "source": "",
        "error": "No recently watched video found in Aero watch history or Chrome History.",
    }
