"""User-specific Aero runtime configuration loader (`~/.aero/user.json`).

Keeps the public codebase free of hardcoded personal names, custom wake words,
Chrome profile names, or machine-specific media directories. Everything falls
back cleanly to neutral defaults when `~/.aero/user.json` is absent.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

DEFAULT_WAKE_PHRASE = "Hey Aero"
_CACHE: dict[str, tuple[tuple[int, int] | None, dict[str, Any]]] = {}


def default_user_config_path() -> Path:
    env_p = os.environ.get("AERO_USER_CONFIG", "").strip()
    if env_p:
        return Path(env_p).expanduser()
    return Path.home() / ".aero" / "user.json"


def _normalize_media_dirs(raw: Any) -> list[str]:
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        s = str(item or "").strip()
        if not s:
            continue
        norm = os.path.normcase(os.path.normpath(s))
        if norm not in seen:
            seen.add(norm)
            out.append(s)
    return out


def _normalize_aliases(raw: Any) -> list[str]:
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        s = " ".join(str(item or "").split()).strip()
        if not s:
            continue
        low = s.lower()
        if low not in seen:
            seen.add(low)
            out.append(s)
    return out


def load_user_config(path: Path | None = None) -> dict[str, Any]:
    """Load user preferences from `~/.aero/user.json` with safe neutral defaults."""
    cfg_path = Path(path).expanduser() if path is not None else default_user_config_path()
    key = str(cfg_path)
    try:
        if cfg_path.is_file():
            st = cfg_path.stat()
            cache_sig: tuple[int, int] | None = (st.st_mtime_ns, st.st_size)
        else:
            cache_sig = None
    except OSError:
        cache_sig = None

    cached = _CACHE.get(key)
    if cached is not None and cached[0] == cache_sig:
        return dict(cached[1])

    data: dict[str, Any] = {}
    if cache_sig is not None:
        try:
            loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
        except (OSError, ValueError):
            data = {}

    wake_phrase = " ".join(str(data.get("wake_phrase") or DEFAULT_WAKE_PHRASE).split()).strip() or DEFAULT_WAKE_PHRASE
    cfg: dict[str, Any] = {
        "user_name": " ".join(str(data.get("user_name") or "").split()).strip(),
        "wake_phrase": wake_phrase,
        "wake_aliases": _normalize_aliases(data.get("wake_aliases")),
        "chrome_profile": " ".join(str(data.get("chrome_profile") or "").split()).strip(),
        "extra_media_dirs": _normalize_media_dirs(data.get("extra_media_dirs")),
        "screenshot_auto_send": data.get("screenshot_auto_send") is True,
    }
    _CACHE[key] = (cache_sig, cfg)
    return dict(cfg)


def user_name(path: Path | None = None) -> str:
    return str(load_user_config(path).get("user_name") or "")


def wake_phrase(path: Path | None = None) -> str:
    return str(load_user_config(path).get("wake_phrase") or DEFAULT_WAKE_PHRASE)


def wake_aliases(path: Path | None = None) -> list[str]:
    return list(load_user_config(path).get("wake_aliases") or [])


def chrome_profile(path: Path | None = None) -> str:
    return str(load_user_config(path).get("chrome_profile") or "")


def screenshot_auto_send(path: Path | None = None) -> bool:
    """Strict opt-in flag for CDP-verified screenshot auto-send (default False)."""
    return load_user_config(path).get("screenshot_auto_send") is True


def extra_media_dirs(path: Path | None = None) -> list[Path]:
    """Return existing extra media directories configured by the user."""
    out: list[Path] = []
    for raw in load_user_config(path).get("extra_media_dirs") or []:
        p = Path(raw).expanduser()
        if p.is_dir():
            out.append(p)
    return out


def standby_status(path: Path | None = None) -> str:
    return f"Standby: {wake_phrase(path)}"


def listening_reply(lang: str = "en", path: Path | None = None) -> str:
    name = user_name(path)
    if lang == "hi":
        return f"हाँ {name}, सुन रहा हूँ।" if name else "हाँ, सुन रहा हूँ।"
    if lang == "hinglish":
        return f"Haan {name}, sun raha hoon." if name else "Haan, sun raha hoon."
    return f"Yes {name}, listening." if name else "Yes, listening."


def greeting_reply(lang: str = "en", path: Path | None = None) -> str:
    name = user_name(path)
    if lang == "hi":
        return f"हाँ {name}, बताइए क्या करना है?" if name else "हाँ, बताइए क्या करना है?"
    if lang == "hinglish":
        return f"Haan {name}, bolo kya karna hai?" if name else "Haan, bolo kya karna hai?"
    return f"Hey {name}, how can I help?" if name else "Hey, how can I help?"


def sleep_reply(lang: str = "en", path: Path | None = None) -> str:
    wp = wake_phrase(path)
    if lang == "hi":
        return f"सोने जा रहा हूँ, जगाने के लिए {wp} बोलें।"
    if lang == "hinglish":
        return f"Ab standby par ja raha hoon, wapas bulane ke liye {wp} bolein."
    return f"Going to sleep. Say {wp} to wake me."


def morning_greeting(time_str: str, lang: str = "en", path: Path | None = None) -> str:
    name = user_name(path)
    if lang == "hi":
        return f"नमस्ते {name}, अभी समय {time_str} है।" if name else f"नमस्ते, अभी समय {time_str} है।"
    if lang == "hinglish":
        return f"Good morning {name}, abhi time {time_str} hai." if name else f"Good morning, abhi time {time_str} hai."
    return f"Good morning {name}, it is {time_str}." if name else f"Good morning, it is {time_str}."


def stt_vocab_prompt(path: Path | None = None) -> str:
    wp = wake_phrase(path)
    prof = chrome_profile(path)
    name = user_name(path)
    parts = [wp]
    if prof:
        parts.append(f"Open Chrome, {prof} profile")
    else:
        parts.append("Open Chrome")
    if name:
        parts.append(name)
    parts.append(
        "Antigravity IDE, Chrome, VS Code, WhatsApp, Brave, Edge, Spotify, Telegram, "
        "Notepad, VLC, YouTube, LinkedIn, Naukri, Indeed, AutoCAD, Excel, Power BI, Python, SQL, "
        "AutoApply, Gemini, ChatGPT, screenshot, screen shot, स्क्रीनशॉट, save locally, send mat karo, "
        "open karo, band karo, scroll karo, message bhejo."
    )
    return ". ".join(parts)


def custom_wake_regexes(path: Path | None = None) -> list[re.Pattern[str]]:
    """Build case-insensitive regexes for the user's configured wake phrase, aliases, and optional name."""
    cfg = load_user_config(path)
    phrases: list[str] = []
    wp = str(cfg.get("wake_phrase") or "").strip()
    if wp and wp.lower() not in {"hey aero", "ok aero", "okay aero", "hi aero", "aero"}:
        phrases.append(wp)
    for alias in cfg.get("wake_aliases") or []:
        if alias and alias.lower() not in {p.lower() for p in phrases}:
            phrases.append(alias)
    name = str(cfg.get("user_name") or "").strip()
    if name:
        # Also allow "Aero, <user_name> here" naturally when user sets user_name.
        name_esc = re.escape(name.split()[0])
        phrases_re = [
            re.compile(
                r"^\s*(?:(?:hey|hi|hello|ok|okay|please|bhai|yaar|so|haan|listen)[,\s.!?;:-]+)*"
                r"(?:aero|arrow|airo|ayro|airoo|aro|era|ero|eros|hi\s*ro|iro)\b[,\s.!?;:-]+"
                r"(?:i\s+am\s+|i['’]?m\s+|this\s+is\s+|my\s+name\s+is\s+)?"
                + name_esc
                + r"(?:[,\s.!?;:-]+(?:is\s+)?(?:here|hear|hair|year|speaking|online|ready|back|present|hai|ji|yahan)\b)?"
                r"(?:[,\s.!?;:-]*(?:please|now)\b)?[,\s.!?;:-]*(.*)$",
                re.I,
            )
        ]
    else:
        phrases_re = []
    for p in phrases:
        tokens = [re.escape(tok) for tok in re.split(r"[\s,.;:!?-]+", p) if tok]
        if not tokens:
            continue
        body = r"[,\s.!?;:-]+".join(tokens)
        phrases_re.append(
            re.compile(
                r"^\s*(?:(?:hey|hi|hello|ok|okay|please|so|haan|listen)[,\s.!?;:-]+)*"
                + body
                + r"(?:[,\s.!?;:-]*(?:please|now)\b)?[,\s.!?;:-]*(.*)$",
                re.I,
            )
        )
    return phrases_re
