"""Universal Media Agent for Aero 3.0 Phase 3 (Skill 3).

Reuses AppIndex (VLC path & extensions), watch_history, and MemoryStore.
Resolves exact + fuzzy local matches, asks when multiple candidates tie/compete,
logs playback history, supports media-key/VLC start-time controls, and keeps
streaming strictly on visible safe HTTPS browser pages (zero DRM bypass).
"""

from __future__ import annotations

import difflib
import os
import re
import subprocess
import webbrowser
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

from .app_index import AppIndex
from .permission_policy import is_protected_path
from .watch_history import VIDEO_EXTS, resolve_resume_video

MEDIA_EXTS = VIDEO_EXTS | frozenset({".mp3", ".m4a", ".wav", ".flac", ".ogg", ".opus"})
STREAMING_BASES: dict[str, str] = {
    "youtube": "https://www.youtube.com/results?search_query=",
    "spotify": "https://open.spotify.com/search/",
    "netflix": "https://www.netflix.com/search?q=",
    "prime": "https://www.primevideo.com/search/ref=atv_nb_sr?phrase=",
    "hotstar": "https://www.hotstar.com/in/explore?search_query=",
}
_MEDIA_VK: dict[str, int] = {
    "play": 0xB3,
    "pause": 0xB3,
    "resume": 0xB3,
    "play_pause": 0xB3,
    "stop": 0xB2,
    "next": 0xB0,
    "prev": 0xB1,
    "mute": 0xAD,
}
_NORM_RE = re.compile(r"[^a-z0-9]+")
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def default_media_dirs() -> list[Path]:
    from .user_config import extra_media_dirs

    home = Path.home()
    cands = [home / "Videos", home / "Music", home / "Downloads", *extra_media_dirs()]
    out: list[Path] = []
    seen: set[str] = set()
    for p in cands:
        key = str(p).lower()
        if key in seen or not p.is_dir():
            continue
        is_prot, _ = is_protected_path(p)
        if not is_prot:
            seen.add(key)
            out.append(p)
    return out


def _norm_tokens(text: str) -> str:
    return _NORM_RE.sub(" ", (text or "").lower()).strip()


def search_media(
    query: str,
    *,
    directories: list[Path | str] | None = None,
    max_results: int = 8,
    max_depth: int = 2,
) -> dict[str, Any]:
    """Search configured media directories with exact + fuzzy matching and ambiguity detection."""
    q_raw = " ".join((query or "").split()).strip()
    q_norm = _norm_tokens(q_raw)
    if not q_norm:
        return {"ok": False, "status": "invalid", "error": "Missing media query.", "candidates": []}

    roots: list[Path] = []
    for raw_d in (directories if directories is not None else default_media_dirs()):
        dp = Path(raw_d)
        is_prot, _ = is_protected_path(dp)
        if not is_prot and dp.is_dir():
            roots.append(dp)

    scored: list[tuple[float, str, dict[str, Any]]] = []
    q_words = set(q_norm.split())
    for root in roots:
        root_parts = len(root.parts)
        for cur_dir, dirnames, filenames in os.walk(root):
            cur_p = Path(cur_dir)
            if len(cur_p.parts) - root_parts >= max_depth:
                dirnames[:] = []
            for fn in filenames:
                fp = cur_p / fn
                if fp.suffix.lower() not in MEDIA_EXTS:
                    continue
                stem_norm = _norm_tokens(fp.stem)
                if not stem_norm:
                    continue
                if stem_norm == q_norm:
                    score = 1.0
                elif q_norm in stem_norm:
                    score = 0.88 + min(0.08, len(q_norm) / max(1, len(stem_norm)) * 0.08)
                else:
                    s_words = set(stem_norm.split())
                    overlap = len(q_words & s_words) / max(1, len(q_words))
                    seq = difflib.SequenceMatcher(None, q_norm, stem_norm).ratio()
                    score = max(seq * 0.82, overlap * 0.85)
                if score >= 0.48:
                    scored.append((round(score, 3), str(fp), {"name": fp.name, "path": str(fp), "ext": fp.suffix.lower(), "score": round(score, 3)}))

    scored.sort(key=lambda x: (-x[0], x[1].lower()))
    cands = [item[2] for item in scored[: max(1, min(20, int(max_results)))]]
    if not cands:
        return {"ok": False, "status": "not_found", "query": q_raw, "candidates": [], "message": f"No local media matching '{q_raw}'."}

    top_s = cands[0]["score"]
    if len(cands) >= 2 and (cands[1]["score"] >= top_s - 0.12 and cands[1]["score"] >= 0.60):
        return {
            "ok": True,
            "status": "ambiguous",
            "query": q_raw,
            "candidates": cands[:5],
            "needs_choice": True,
            "message": f"Found {len(cands)} matches for '{q_raw}' — choose one: " + "; ".join(f"{i+1}. {c['name']}" for i, c in enumerate(cands[:4])),
        }
    return {
        "ok": True,
        "status": "exact" if top_s >= 0.99 else "single",
        "query": q_raw,
        "best": cands[0],
        "candidates": cands,
        "needs_choice": False,
        "message": f"Matched '{cands[0]['name']}'.",
    }


def open_media_file(
    file_path: str | Path,
    *,
    start_sec: int = 0,
    memory: Any = None,
    app_index: AppIndex | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Open a verified local media file in VLC (with optional --start-time) or default player."""
    is_prot, why = is_protected_path(file_path)
    if is_prot:
        return {"ok": False, "error": why}
    fp = Path(file_path)
    if not fp.is_file() or fp.suffix.lower() not in MEDIA_EXTS:
        return {"ok": False, "error": f"Invalid or unsupported media file: {fp}"}

    idx = app_index or AppIndex()
    vlc = idx.resolve_vlc_exe()
    pos = max(0, int(start_sec or 0))
    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "player": "vlc" if vlc else "default",
            "path": str(fp),
            "start_sec": pos,
            "message": f"Would open '{fp.name}' in {'VLC' if vlc else 'default player'}" + (f" at {pos}s." if pos else "."),
        }

    try:
        if vlc:
            cmd = [vlc, str(fp)]
            if pos >= 5:
                cmd.insert(1, f"--start-time={pos}")
            subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=_NO_WINDOW)
            player = "vlc"
        else:
            os.startfile(str(fp))  # noqa: S606 - validated local media file
            player = "default"
    except Exception as exc:
        return {"ok": False, "error": f"Could not launch player: {type(exc).__name__}"}

    if memory is not None and hasattr(memory, "record_watch"):
        try:
            memory.record_watch("file", fp.stem, str(fp), position_sec=pos, app=player)
        except Exception:
            pass
    return {"ok": True, "player": player, "path": str(fp), "start_sec": pos, "message": f"Playing '{fp.name}' in {player.upper()}."}


def control_playback(action: str, *, seek_sec: int = 0, dry_run: bool = False) -> dict[str, Any]:
    """Send safe OS media control keys (play/pause/resume/stop/next/prev/mute; honest seek limit)."""
    act = (action or "").strip().lower()
    if act == "seek":
        return {
            "ok": False,
            "status": "unsupported_live_seek",
            "message": "Exact live seeking requires VLC --start-time on launch or VLC RC/arrow keys in the active player window.",
            "requested_sec": int(seek_sec or 0),
        }
    vk = _MEDIA_VK.get(act)
    if vk is None:
        return {"ok": False, "error": f"Unsupported playback action '{action}'."}
    if dry_run:
        return {"ok": True, "dry_run": True, "action": act, "vk": vk, "message": f"Would send media key '{act}'."}
    if os.name != "nt":
        return {"ok": False, "error": "Media keys require Windows."}
    try:
        import ctypes

        u32 = ctypes.windll.user32
        u32.keybd_event(vk, 0, 0, 0)
        u32.keybd_event(vk, 0, 2, 0)
    except Exception as exc:
        return {"ok": False, "error": f"Media key dispatch failed: {type(exc).__name__}"}
    return {"ok": True, "action": act, "message": f"Sent media control '{act}'."}


def resume_last_movie(*, memory: Any = None, query: str = "", dry_run: bool = False) -> dict[str, Any]:
    """Resume last watched local movie/file or YouTube video via watch_history."""
    res = resolve_resume_video(memory=memory, query=query)
    if not res.get("ok"):
        return res
    tgt = str(res.get("target") or "")
    pos = int(res.get("position_sec") or 0)
    if res.get("source") == "file" or (tgt and Path(tgt).is_file()):
        return open_media_file(tgt, start_sec=pos, memory=memory, dry_run=dry_run)
    if tgt.lower().startswith(("http://", "https://")):
        if not dry_run:
            webbrowser.open_new_tab(tgt)
        return {"ok": True, "source": "web", "actual_url": tgt, "position_sec": pos, "message": f"{'Would resume' if dry_run else 'Resumed'} '{res.get('title') or tgt}'."}
    return {"ok": False, "error": f"Unsupported resume target: {tgt}"}


def open_streaming_search(service: str, query: str, *, dry_run: bool = False) -> dict[str, Any]:
    """Open safe HTTPS streaming search URL (retains manual login; never bypasses DRM)."""
    svc = (service or "youtube").strip().lower()
    base = STREAMING_BASES.get(svc)
    if base is None:
        return {"ok": False, "error": f"Unsupported streaming service '{service}'."}
    clean_q = " ".join((query or "").split()).strip()
    if not clean_q:
        return {"ok": False, "error": "Missing search query."}
    url = base + quote_plus(clean_q)
    if not dry_run:
        webbrowser.open_new_tab(url)
    return {
        "ok": True,
        "service": svc,
        "actual_url": url,
        "drm_note": "Visible browser only — manual sign-in retained, zero DRM bypass.",
        "message": f"{'Would open' if dry_run else 'Opened'} {svc.title()} search for '{clean_q}'.",
    }
