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


def _send_tagged_vk(vk: int) -> None:
    """Dispatch a single VK tap via SendInput tagged with OUR_TAG."""
    from aero_core.act.windows import WindowsBackend

    backend = WindowsBackend()
    inputs = backend._vk_inputs(int(vk), up=False) + backend._vk_inputs(int(vk), up=True)
    backend._dispatch(inputs)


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
        _send_tagged_vk(vk)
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


SUPPORTED_LOCAL_PLAYERS: dict[str, dict[str, Any]] = {
    "vlc": {
        "label": "VLC",
        "procs": frozenset({"vlc.exe"}),
        "idle_titles": frozenset({"vlc media player", "vlc"}),
        "suffix_re": re.compile(r"\s*[-–—]\s*vlc(?:\s+media\s+player)?$", re.I),
        "pause_vk": 0x20,  # Space
        "stop_vk": 0x53,   # S (VLC stop)
    },
    "windows media player": {
        "label": "Windows Media Player",
        "procs": frozenset({"wmplayer.exe", "microsoft.media.player.exe", "video.ui.exe"}),
        "idle_titles": frozenset({"windows media player", "media player", "movies & tv", "films & tv"}),
        "suffix_re": re.compile(r"\s*[-–—]\s*(?:(?:windows\s+)?media\s+player|movies\s*&\s*tv|films\s*&\s*tv)$", re.I),
        "pause_vk": 0x20,
        "stop_vk": 0xB2,
    },
    "mpv": {
        "label": "mpv",
        "procs": frozenset({"mpv.exe"}),
        "idle_titles": frozenset({"mpv", "no file - mpv"}),
        "suffix_re": re.compile(r"\s*[-–—]\s*mpv$", re.I),
        "pause_vk": 0x20,
        "stop_vk": 0xB2,
    },
    "potplayer": {
        "label": "PotPlayer",
        "procs": frozenset({"potplayermini64.exe", "potplayermini.exe", "potplayer64.exe"}),
        "idle_titles": frozenset({"potplayer"}),
        "suffix_re": re.compile(r"\s*[-–—]\s*potplayer.*$", re.I),
        "pause_vk": 0x20,
        "stop_vk": 0xB2,
    },
}

_PLAYER_ALIASES: dict[str, str] = {
    "vlc": "vlc",
    "vlc media player": "vlc",
    "vlc player": "vlc",
    "windows media player": "windows media player",
    "wmp": "windows media player",
    "media player": "windows media player",
    "mpv": "mpv",
    "potplayer": "potplayer",
}


def normalize_local_player(player: str) -> str:
    clean = " ".join((player or "").lower().split()).strip()
    return _PLAYER_ALIASES.get(clean, "")


def find_local_player_window(
    player: str = "",
    *,
    windows: list[dict[str, Any]] | None = None,
) -> tuple[str | None, dict[str, Any] | None]:
    """Find a visible running local media player window (never launches a new instance)."""
    from .window_reuse import list_visible_windows

    wlist = list_visible_windows() if windows is None else windows
    pkey = normalize_local_player(player)
    candidates = [pkey] if pkey else list(SUPPORTED_LOCAL_PLAYERS.keys())
    for key in candidates:
        spec = SUPPORTED_LOCAL_PLAYERS[key]
        procs = spec["procs"]
        for w in wlist:
            proc = str(w.get("proc") or "").lower()
            if proc in procs:
                return key, dict(w)
    return None, None


def extract_loaded_media_title(player_key: str, window_title: str) -> str:
    """Return loaded media title from player window title, or '' when idle/no media loaded."""
    spec = SUPPORTED_LOCAL_PLAYERS.get(normalize_local_player(player_key))
    raw = " ".join((window_title or "").split()).strip()
    if not spec or not raw:
        return ""
    if raw.lower() in spec["idle_titles"]:
        return ""
    stripped = spec["suffix_re"].sub("", raw).strip(" -–—")
    if not stripped or stripped.lower() in spec["idle_titles"]:
        return ""
    return stripped


def _default_window_rect(hwnd: int) -> tuple[int, int, int, int] | None:
    if os.name != "nt" or not hwnd:
        return None
    try:
        import ctypes
        from ctypes import wintypes

        rect = wintypes.RECT()
        if not ctypes.windll.user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            return None
        w = int(rect.right - rect.left)
        h = int(rect.bottom - rect.top)
        if w < 120 or h < 120:
            return None
        # Trim window chrome & bottom seek bar so frame diff tracks actual video content.
        margin_x = min(40, max(8, w // 12))
        top_m = min(64, max(30, h // 10))
        bot_m = min(96, max(48, h // 6))
        rw = max(40, w - 2 * margin_x)
        rh = max(40, h - top_m - bot_m)
        return (int(rect.left) + margin_x, int(rect.top) + top_m, rw, rh)
    except Exception:
        return None


def _default_tap_vk(vk: int) -> bool:
    if os.name != "nt":
        return False
    try:
        _send_tagged_vk(vk)
        return True
    except Exception:
        return False


def _measure_motion(
    rect: tuple[int, int, int, int] | None,
    *,
    capture_fn: Any,
    diff_fn: Any,
    sleep_fn: Any,
    sample_gap_s: float = 0.25,
) -> float | None:
    if capture_fn is None or diff_fn is None:
        return None
    try:
        f1 = capture_fn(rect)
        if f1 is None:
            return None
        sleep_fn(sample_gap_s)
        f2 = capture_fn(rect)
        if f2 is None:
            return None
        return float(diff_fn(f1, f2))
    except Exception:
        return None


def control_local_player(
    action: str,
    *,
    player: str = "",
    windows: list[dict[str, Any]] | None = None,
    focus_fn: Any = None,
    key_fn: Any = None,
    get_rect_fn: Any = None,
    capture_fn: Any = None,
    diff_fn: Any = None,
    sleep_fn: Any = None,
    wait_s: float = 0.45,
) -> dict[str, Any]:
    """Focus and control an already-running local player (VLC/WMP/mpv/PotPlayer) with honest verification.

    Never opens YouTube, a browser, or a duplicate player instance.
    Never infers playback is active merely because the player window exists.
    """
    import time as _time

    act = (action or "resume").strip().lower()
    if act == "play":
        act = "resume"
    if act not in {"resume", "pause", "stop"}:
        return {"ok": False, "status": "unsupported_action", "verified": False, "message": f"Unsupported local player action '{action}'."}

    req_key = normalize_local_player(player)
    req_label = SUPPORTED_LOCAL_PLAYERS[req_key]["label"] if req_key else "VLC or a local media player"

    pkey, win = find_local_player_window(req_key, windows=windows)
    if pkey is None or win is None:
        return {
            "ok": False,
            "status": "player_not_running",
            "verified": False,
            "player": req_key or "",
            "needs_media_choice": True,
            "message": f"{req_label} is not running right now. Which video or movie would you like me to open?",
        }

    spec = SUPPORTED_LOCAL_PLAYERS[pkey]
    label = spec["label"]
    media_title = extract_loaded_media_title(pkey, str(win.get("title") or ""))
    if not media_title:
        return {
            "ok": False,
            "status": "no_media_loaded",
            "verified": False,
            "player": pkey,
            "needs_media_choice": True,
            "message": f"{label} is open, but no video is loaded right now. Which video would you like me to play in {label}?",
        }

    hwnd = int(win.get("hwnd") or 0)
    do_sleep = sleep_fn or _time.sleep
    do_focus = focus_fn
    if do_focus is None:
        from .window_reuse import focus_and_restore

        do_focus = focus_and_restore
    do_key = key_fn or _default_tap_vk
    do_rect = get_rect_fn or _default_window_rect

    if not do_focus(hwnd):
        return {
            "ok": False,
            "status": "focus_failed",
            "verified": False,
            "player": pkey,
            "media_title": media_title,
            "message": f"Found '{media_title}' in {label}, but could not bring {label} to the foreground.",
        }
    do_sleep(0.15)
    rect = do_rect(hwnd)

    motion_threshold = 1.2
    before_mad = _measure_motion(rect, capture_fn=capture_fn, diff_fn=diff_fn, sleep_fn=do_sleep, sample_gap_s=0.25)

    # Avoid blindly toggling Space into the opposite state when we can already observe playback motion.
    if act == "resume" and before_mad is not None and before_mad >= motion_threshold:
        return {
            "ok": True,
            "status": "already_playing",
            "verified": True,
            "player": pkey,
            "media_title": media_title,
            "before_motion": round(before_mad, 3),
            "message": f"'{media_title}' appears to already be playing in {label}.",
        }
    if act == "pause" and before_mad is not None and before_mad < 0.35:
        return {
            "ok": True,
            "status": "already_paused",
            "verified": True,
            "player": pkey,
            "media_title": media_title,
            "before_motion": round(before_mad, 3),
            "message": f"'{media_title}' appears to already be paused in {label}.",
        }

    vk = int(spec["stop_vk"] if act == "stop" else spec["pause_vk"])
    if not do_key(vk):
        return {
            "ok": False,
            "status": "key_failed",
            "verified": False,
            "player": pkey,
            "media_title": media_title,
            "message": f"Could not send playback control key to {label}.",
        }

    do_sleep(wait_s)
    after_mad = _measure_motion(rect, capture_fn=capture_fn, diff_fn=diff_fn, sleep_fn=do_sleep, sample_gap_s=0.25)

    if act == "resume":
        if after_mad is not None and after_mad >= motion_threshold:
            return {
                "ok": True,
                "status": "resumed",
                "verified": True,
                "player": pkey,
                "media_title": media_title,
                "after_motion": round(after_mad, 3),
                "message": f"Resumed '{media_title}' in {label}.",
            }
        return {
            "ok": False,
            "status": "unverified_playback",
            "verified": False,
            "player": pkey,
            "media_title": media_title,
            "after_motion": round(after_mad, 3) if after_mad is not None else None,
            "message": f"Sent Space to {label} for '{media_title}', but I could not verify that playback resumed. Please check {label}.",
        }

    if act == "pause":
        if after_mad is not None and after_mad < motion_threshold:
            return {
                "ok": True,
                "status": "paused",
                "verified": True,
                "player": pkey,
                "media_title": media_title,
                "after_motion": round(after_mad, 3),
                "message": f"Paused '{media_title}' in {label}.",
            }
        return {
            "ok": False,
            "status": "unverified_pause",
            "verified": False,
            "player": pkey,
            "media_title": media_title,
            "after_motion": round(after_mad, 3) if after_mad is not None else None,
            "message": f"Sent Space to {label} for '{media_title}', but I could not verify that playback paused. Please check {label}.",
        }

    return {
        "ok": True if (after_mad is not None and after_mad < motion_threshold) else False,
        "status": "stopped" if (after_mad is not None and after_mad < motion_threshold) else "unverified_stop",
        "verified": bool(after_mad is not None and after_mad < motion_threshold),
        "player": pkey,
        "media_title": media_title,
        "after_motion": round(after_mad, 3) if after_mad is not None else None,
        "message": (
            f"Stopped '{media_title}' in {label}."
            if (after_mad is not None and after_mad < motion_threshold)
            else f"Sent stop command to {label} for '{media_title}', but could not confirm it stopped."
        ),
    }


def detect_active_media_player(
    *,
    windows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Detect visible running local media players for Priority-3 context disambiguation.

    Never launches any player and never guesses when multiple players have loaded media.
    """
    from .window_reuse import list_visible_windows

    wlist = list_visible_windows() if windows is None else windows
    candidates: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for key, spec in SUPPORTED_LOCAL_PLAYERS.items():
        procs = spec["procs"]
        for w in wlist:
            proc = str(w.get("proc") or "").lower()
            if proc not in procs:
                continue
            title = str(w.get("title") or "")
            media_title = extract_loaded_media_title(key, title)
            if key not in seen_keys:
                seen_keys.add(key)
                candidates.append({
                    "player": key,
                    "title": title,
                    "media_title": media_title,
                    "has_media": bool(media_title),
                    "hwnd": w.get("hwnd"),
                })
            break

    loaded = [c for c in candidates if c["has_media"]]
    if len(loaded) == 1:
        pick = loaded[0]
        return {
            "found": True,
            "ambiguous": False,
            "player": pick["player"],
            "media_title": pick["media_title"],
            "candidates": candidates,
        }
    if len(loaded) > 1:
        return {
            "found": False,
            "ambiguous": True,
            "player": "",
            "media_title": "",
            "candidates": loaded,
        }
    if len(candidates) == 1:
        pick = candidates[0]
        return {
            "found": True,
            "ambiguous": False,
            "player": pick["player"],
            "media_title": "",
            "candidates": candidates,
        }
    return {
        "found": False,
        "ambiguous": len(candidates) > 1,
        "player": "",
        "media_title": "",
        "candidates": candidates,
    }


SUPPORTED_BROWSER_PLAYERS: dict[str, dict[str, Any]] = {
    "chrome": {"label": "Google Chrome", "procs": frozenset({"chrome.exe"})},
    "edge": {"label": "Microsoft Edge", "procs": frozenset({"msedge.exe"})},
    "brave": {"label": "Brave", "procs": frozenset({"brave.exe"})},
}

_BROWSER_ALIASES: dict[str, str] = {
    "chrome": "chrome",
    "google chrome": "chrome",
    "crome": "chrome",
    "krome": "chrome",
    "edge": "edge",
    "microsoft edge": "edge",
    "msedge": "edge",
    "brave": "brave",
    "brave browser": "brave",
    "browser": "browser",
}


def normalize_browser_player(player: str) -> str:
    clean = " ".join((player or "").lower().split()).strip()
    return _BROWSER_ALIASES.get(clean, "")


def control_browser_media(
    action: str,
    *,
    browser: str = "browser",
    windows: list[dict[str, Any]] | None = None,
    focus_fn: Any = None,
    cdp_resume_fn: Any = None,
    cdp_pause_fn: Any = None,
    key_fn: Any = None,
    get_rect_fn: Any = None,
    capture_fn: Any = None,
    diff_fn: Any = None,
    sleep_fn: Any = None,
    wait_s: float = 0.45,
) -> dict[str, Any]:
    """Focus an already-open browser media tab (Chrome/Edge/Brave) and resume/pause safely.

    Order: loopback CDP (verified state) -> VK_MEDIA_PLAY_PAUSE + optional frame motion check.
    Never opens Google search, never spawns a new tab, never claims verified playback without proof.
    """
    import time as _time

    from .window_reuse import find_media_browser_window, focus_and_restore, list_visible_windows

    act = (action or "resume").strip().lower()
    if act == "play":
        act = "resume"
    if act not in {"resume", "pause"}:
        return {"ok": False, "status": "unsupported_action", "verified": False, "message": f"Unsupported browser media action '{action}'."}

    bkey = normalize_browser_player(browser) or "browser"
    if bkey == "browser":
        b_label = "your browser"
        procs: frozenset[str] = frozenset().union(*(s["procs"] for s in SUPPORTED_BROWSER_PLAYERS.values()))
    else:
        spec = SUPPORTED_BROWSER_PLAYERS[bkey]
        b_label = str(spec["label"])
        procs = spec["procs"]

    wlist = list_visible_windows() if windows is None else windows
    win = find_media_browser_window(browser_procs=procs, windows=wlist)
    # When the user explicitly named a browser (e.g. "in chrome"), fall back to the most recent
    # visible window of that browser even if the tab title isn't in _MEDIA_TITLE_RE (never typing Space!).
    if win is None and bkey != "browser":
        for w in wlist:
            if str(w.get("proc") or "").lower() in procs and int(w.get("hwnd") or 0):
                win = {**w, "tab": str(w.get("title") or b_label)}
                break
    if win is None:
        return {
            "ok": False,
            "status": "browser_not_running",
            "verified": False,
            "player": bkey,
            "message": f"{b_label} is not open with a movie or video tab right now.",
        }

    hwnd = int(win.get("hwnd") or 0)
    tab_title = str(win.get("tab") or win.get("title") or b_label).strip()[:70]
    do_focus = focus_fn or focus_and_restore
    do_sleep = sleep_fn or _time.sleep
    if not do_focus(hwnd):
        return {
            "ok": False,
            "status": "focus_failed",
            "verified": False,
            "player": bkey,
            "media_title": tab_title,
            "message": f"Found '{tab_title}' in {b_label}, but could not bring {b_label} to the foreground.",
        }
    do_sleep(0.15)

    # Path A: Verified loopback CDP HTML5 playback control (zero DRM bypass).
    try:
        if act == "resume":
            fn_r = cdp_resume_fn
            if fn_r is None:
                from .cdp_client import check_media_cdp

                fn_r = lambda: check_media_cdp(resume=True)  # noqa: E731
            info = fn_r()
            if isinstance(info, dict) and info.get("hasMedia"):
                m_lbl = str(info.get("title") or tab_title)[:70]
                if info.get("playing"):
                    return {"ok": True, "status": "already_playing", "verified": True, "player": bkey, "media_title": m_lbl, "message": f"'{m_lbl}' is already playing in {b_label}."}
                if info.get("resumed"):
                    return {"ok": True, "status": "resumed", "verified": True, "player": bkey, "media_title": m_lbl, "message": f"Resumed '{m_lbl}' in {b_label}."}
        else:
            fn_p = cdp_pause_fn
            if fn_p is None:
                from .cdp_client import pause_media_cdp

                fn_p = pause_media_cdp
            info = fn_p()
            if isinstance(info, dict) and info.get("hasMedia"):
                m_lbl = str(info.get("title") or tab_title)[:70]
                if not info.get("wasPlaying") and not info.get("playing"):
                    return {"ok": True, "status": "already_paused", "verified": True, "player": bkey, "media_title": m_lbl, "message": f"'{m_lbl}' is already paused in {b_label}."}
                if info.get("paused") and not info.get("playing"):
                    return {"ok": True, "status": "paused", "verified": True, "player": bkey, "media_title": m_lbl, "message": f"Paused '{m_lbl}' in {b_label}."}
    except Exception:
        pass

    # Path B: Safe VK_MEDIA_PLAY_PAUSE (never Space — avoids typing into address/search boxes).
    do_rect = get_rect_fn or _default_window_rect
    rect = do_rect(hwnd)
    motion_threshold = 1.2
    before_mad = _measure_motion(rect, capture_fn=capture_fn, diff_fn=diff_fn, sleep_fn=do_sleep, sample_gap_s=0.25)
    if act == "resume" and before_mad is not None and before_mad >= motion_threshold:
        return {"ok": True, "status": "already_playing", "verified": True, "player": bkey, "media_title": tab_title, "before_motion": round(before_mad, 3), "message": f"'{tab_title}' appears to already be playing in {b_label}."}
    if act == "pause" and before_mad is not None and before_mad < 0.35:
        return {"ok": True, "status": "already_paused", "verified": True, "player": bkey, "media_title": tab_title, "before_motion": round(before_mad, 3), "message": f"'{tab_title}' appears to already be paused in {b_label}."}

    do_key = key_fn or _default_tap_vk
    if not do_key(_MEDIA_VK["play_pause"]):
        return {"ok": False, "status": "key_failed", "verified": False, "player": bkey, "media_title": tab_title, "message": f"Could not send media play/pause key to {b_label}."}

    do_sleep(wait_s)
    after_mad = _measure_motion(rect, capture_fn=capture_fn, diff_fn=diff_fn, sleep_fn=do_sleep, sample_gap_s=0.25)
    if act == "resume":
        if after_mad is not None and after_mad >= motion_threshold:
            return {"ok": True, "status": "resumed", "verified": True, "player": bkey, "media_title": tab_title, "after_motion": round(after_mad, 3), "message": f"Resumed '{tab_title}' in {b_label}."}
        return {"ok": True, "status": "unverified_playback", "verified": False, "player": bkey, "media_title": tab_title, "after_motion": round(after_mad, 3) if after_mad is not None else None, "message": f"Focused {b_label} ('{tab_title}') and sent media play/pause, but could not verify playback resumed."}
    if after_mad is not None and after_mad < motion_threshold:
        return {"ok": True, "status": "paused", "verified": True, "player": bkey, "media_title": tab_title, "after_motion": round(after_mad, 3), "message": f"Paused '{tab_title}' in {b_label}."}
    return {"ok": True, "status": "unverified_pause", "verified": False, "player": bkey, "media_title": tab_title, "after_motion": round(after_mad, 3) if after_mad is not None else None, "message": f"Focused {b_label} ('{tab_title}') and sent media play/pause, but could not verify playback paused."}
