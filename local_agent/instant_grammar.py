"""~1 ms multilingual (EN / Hinglish / HI) exact-match instant command grammar.

Runs ahead of IntentRouter's heavy normalization/regex stack for safe, single-step,
unambiguous commands. Any compound cue, risky verb, secret term, unknown app, or
browser-only shortcut without a known browser active immediately returns None so
the full router + policy engine handles it unchanged.
"""

from __future__ import annotations

import re
from typing import Any

from aero_core import instant as _core_instant

from .models import Intent

# Strictly bail out on compound cues, punctuation, risky/irreversible verbs, or secret inputs.
_BAILOUT_RE = re.compile(
    r"[,;!?]|\n|\b(?:"
    r"and|then|after|before|also|plus|aur|phir|fir|uske\s+baad|"
    r"delete|remove|trash|format|wipe|kill|shutdown|restart|reboot|"
    r"send|bhejo|bhej|email|mail|whatsapp|message|msg|reply|dm|"
    r"pay|payment|transfer|buy|order|submit|checkout|book|"
    r"password|passcode|otp|pin|cvv|secret|token|api[_\s]?key|"
    r"install|uninstall|run|exec|command|powershell|cmd|bash|sudo|admin|"
    r"chatgpt|gemini|claude|youtube|google|search|find\s+file|record|draft"
    r")\b",
    re.I,
)

_EXACT_LOCAL_SCREENSHOT: frozenset[str] = frozenset(
    {
        "screenshot",
        "screenshot lo",
        "screen shot lo",
        "screenshot le lo",
        "screen shot le lo",
        "take screenshot",
        "take a screenshot",
        "grab screenshot",
        "grab a screenshot",
        "capture screen",
        "capture current screen",
        "current screen capture karo",
        "save screenshot locally",
        "save screenshot local",
        "bas screenshot lena hai",
        "sirf screenshot lena hai",
        "स्क्रीनशॉट लो",
        "स्क्रीनशॉट ले लो",
        "स्क्रीनशॉट लेना है",
        "स्क्रीन शॉट लो",
        "स्क्रीन शॉट ले लो",
        "स्क्रीन शॉट लेना है",
    }
)

_EXACT_CONTROL: dict[str, tuple[str, str]] = {
    "stop listening": ("control", "exit_voice"),
    "go to sleep": ("control", "sleep_voice"),
    "sleep mode": ("control", "sleep_voice"),
    "pause listening": ("control", "sleep_voice"),
    "so jao": ("control", "sleep_voice"),
    "sunna band karo": ("control", "sleep_voice"),
    "सुनना बंद करो": ("control", "sleep_voice"),
    "lock": ("control", "lock"),
    "lock pc": ("control", "lock"),
    "lock screen": ("control", "lock"),
    "screen lock karo": ("control", "lock"),
    "pc lock karo": ("control", "lock"),
}

_EXACT_SYSINFO: dict[str, str] = {
    "time": "time",
    "what time is it": "time",
    "current time": "time",
    "samay kya hua hai": "time",
    "kitne baje hain": "time",
    "date": "date",
    "what date is it": "date",
    "today date": "date",
    "aaj ki date": "date",
    "battery": "battery",
    "battery status": "battery",
    "battery kitni hai": "battery",
}

_EXACT_BRIGHTNESS: dict[str, str] = {
    "brightness up": "up",
    "increase brightness": "up",
    "brightness badhao": "up",
    "brightness down": "down",
    "decrease brightness": "down",
    "brightness kam karo": "down",
}

_EXACT_MEDIA: dict[str, str] = {
    "play": "play_pause",
    "pause": "play_pause",
    "play pause": "play_pause",
    "next track": "next",
    "next song": "next",
    "previous track": "prev",
    "prev track": "prev",
    "previous song": "prev",
}

_EXACT_HOTKEY: dict[str, str] = {
    "show desktop": "cmd+d",
    "minimize all": "cmd+d",
    "copy": "control+c",
    "copy karo": "control+c",
    "paste": "control+v",
    "paste karo": "control+v",
    "save": "control+s",
    "save karo": "control+s",
}

_DEVANAGARI_APP_ALIASES: dict[str, str] = {
    "क्रोम": "chrome",
    "नोटपैड": "notepad",
    "कैलकुलेटर": "calculator",
    "स्पॉटिफाई": "spotify",
    "वीएलसी": "vlc",
    "ब्रेव": "brave",
    "एज": "edge",
}

_EXACT_VOLUME: dict[str, tuple[str, dict[str, Any]]] = {
    "mute": ("mute", {}),
    "unmute": ("mute", {}),
    "volume mute": ("mute", {}),
    "mute volume": ("mute", {}),
    "awaz band": ("mute", {}),
    "awaz band karo": ("mute", {}),
    "aawaz band karo": ("mute", {}),
    "awaaz band karo": ("mute", {}),
    "sound band karo": ("mute", {}),
    "volume band karo": ("mute", {}),
    "आवाज बंद करो": ("mute", {}),
    "आवाज़ बंद करो": ("mute", {}),
    "म्यूट": ("mute", {}),
    "volume up": ("up", {"steps": 4}),
    "increase volume": ("up", {"steps": 4}),
    "louder": ("up", {"steps": 4}),
    "awaz badhao": ("up", {"steps": 4}),
    "aawaz badhao": ("up", {"steps": 4}),
    "awaaz badhao": ("up", {"steps": 4}),
    "volume badhao": ("up", {"steps": 4}),
    "sound badhao": ("up", {"steps": 4}),
    "awaz tez karo": ("up", {"steps": 4}),
    "आवाज बढ़ाओ": ("up", {"steps": 4}),
    "आवाज़ बढ़ाओ": ("up", {"steps": 4}),
    "volume down": ("down", {"steps": 4}),
    "decrease volume": ("down", {"steps": 4}),
    "quieter": ("down", {"steps": 4}),
    "awaz kam karo": ("down", {"steps": 4}),
    "aawaz kam karo": ("down", {"steps": 4}),
    "awaaz kam karo": ("down", {"steps": 4}),
    "volume kam karo": ("down", {"steps": 4}),
    "sound kam karo": ("down", {"steps": 4}),
    "awaz dheere karo": ("down", {"steps": 4}),
    "आवाज कम करो": ("down", {"steps": 4}),
    "आवाज़ कम करो": ("down", {"steps": 4}),
}

_EXACT_SCROLL: dict[str, int] = {
    "scroll down": -4,
    "neeche scroll karo": -4,
    "niche scroll karo": -4,
    "नीचे स्क्रॉल करो": -4,
    "scroll up": 4,
    "upar scroll karo": 4,
    "ऊपर स्क्रॉल करो": 4,
    "page down": -10,
    "page up": 10,
}

_VOL_SET_RE = re.compile(
    r"^(?:(?:set\s+)?volume(?:\s+(?:to|at))?|aawaz|awaaz|awaz|आवाज|आवाज़)\s+(\d{1,3})\s*(?:%|percent|per\s*cent|pratishat)?(?:\s+karo|\s+kar\s+do)?$",
    re.I,
)
_SCROLL_N_RE = re.compile(r"^scroll\s+(up|down)\s+(\d{1,2})$", re.I)
_OPEN_EN_RE = re.compile(r"^open\s+(?:the\s+|my\s+)?([a-z0-9][a-z0-9 ._-]{1,36})$", re.I)
_OPEN_HI_RE = re.compile(r"^([a-z0-9][a-z0-9 ._-]{1,36})\s+(?:kholo|khol\s+do|open\s+karo|chalu\s+karo|खोलो)$", re.I)
_OPEN_DEV_RE = re.compile(r"^([\u0900-\u097f]{2,24})\s+(?:खोलो|खोल\s+दो|ओपन\s+करो|चलाओ)$")
_WS_RE = re.compile(r"\s+")
_CORE_FAST_CUE = re.compile(
    r"^(?:(?:next|previous|prev)\s+tab|zoom\s+(?:in|out)|go\s+(?:back|forward)|(?:reload|refresh)(?:\s+(?:(?:the|this)\s+)?page)?|(?:open\s+)?(?:a\s+)?new\s+tab|find(?:\s+(?:on|in)\s+(?:this\s+|the\s+)?page)?|(?:open|show)\s+(?:the\s+)?find(?:\s+bar)?|undo(?:\s+(?:that|it|this))?)$",
    re.I,
)

# Normalize aero_core's macOS-default chord tokens to Windows parse_combo-friendly lowercase.
_KEY_NORMALIZE: dict[str, str] = {
    "command": "cmd",
    "option": "alt",
}


def _resolve_known_app(app_index: Any, raw_name: str) -> Any | None:
    if app_index is None:
        return None
    q = _WS_RE.sub(" ", raw_name.strip().lower()).removesuffix(".exe").strip()
    if not q:
        return None
    # O(1) dictionary fast path before falling back to resolve_app().
    entries = getattr(app_index, "entries", None)
    if isinstance(entries, dict) and q in entries:
        return entries[q]
    fn = getattr(app_index, "resolve_app", None)
    if callable(fn):
        return fn(q)
    return None


def match_instant_grammar(
    text: str,
    *,
    app_index: Any = None,
    active_app: str = "",
) -> list[Intent] | None:
    """Return a single safe Intent in sub-millisecond time, or None to use full IntentRouter."""
    if not isinstance(text, str):
        return None
    raw = text.strip()
    if not raw or len(raw) > 80:
        return None
    stripped = raw.rstrip(".।")
    if not stripped:
        return None
    # Never intercept quoted text, URLs, paths, or compound/risky utterances.
    if any(ch in stripped for ch in ('"', "'", "\\", ":", "@")):
        return None
    if _BAILOUT_RE.search(stripped):
        return None

    low = _WS_RE.sub(" ", stripped.lower()).strip()

    if low in _EXACT_LOCAL_SCREENSHOT:
        return [
            Intent(
                "take_screenshot",
                target="local",
                args={"destination": "local", "share": False, "upload": False, "send_external": False},
                raw_text=raw,
            )
        ]

    if low in {"open camera", "camera kholo", "camera open karo"}:
        entry = _resolve_known_app(app_index, "camera") if app_index is not None else None
        launch = str(entry.launch_target) if (entry is not None and getattr(entry, "launch_target", "")) else "microsoft.windows.camera:"
        name = str(entry.name) if (entry is not None and getattr(entry, "name", "")) else "Camera"
        return [Intent("open_app", target=name, args={"launch_target": launch}, raw_text=raw)]

    ctrl = _EXACT_CONTROL.get(low)
    if ctrl is not None:
        return [Intent(ctrl[0], target=ctrl[1], raw_text=raw)]

    sys_metric = _EXACT_SYSINFO.get(low)
    if sys_metric is not None:
        return [Intent("system_info", target=sys_metric, raw_text=raw)]

    bri_dir = _EXACT_BRIGHTNESS.get(low)
    if bri_dir is not None:
        return [Intent("brightness", target=bri_dir, raw_text=raw)]

    med_key = _EXACT_MEDIA.get(low)
    if med_key is not None:
        return [Intent("media_key", target=med_key, raw_text=raw)]

    hk = _EXACT_HOTKEY.get(low)
    if hk is not None:
        return [Intent("hotkey", target=hk, raw_text=raw)]

    vol = _EXACT_VOLUME.get(low)
    if vol is not None:
        return [Intent("volume", target=vol[0], args=dict(vol[1]), raw_text=raw)]

    m_vset = _VOL_SET_RE.match(low)
    if m_vset:
        lvl = int(m_vset.group(1))
        if 0 <= lvl <= 100:
            return [Intent("volume", target="set", args={"level": lvl}, raw_text=raw)]
        return None

    dy_exact = _EXACT_SCROLL.get(low)
    if dy_exact is not None:
        return [Intent("scroll", args={"dy": dy_exact}, raw_text=raw)]

    m_scr = _SCROLL_N_RE.match(low)
    if m_scr:
        n = int(m_scr.group(2))
        if 1 <= n <= 30:
            sign = 1 if m_scr.group(1).lower() == "up" else -1
            return [Intent("scroll", args={"dy": sign * n}, raw_text=raw)]
        return None

    # Delegate exact navigation/tab/zoom/undo shortcuts to aero_core.instant (browser-guarded).
    if _CORE_FAST_CUE.match(low):
        core_q = "reload the page" if low in {"reload page", "refresh page"} else low
        ci = _core_instant.match(core_q, platform="windows", app=active_app or None)
        if ci is not None and ci.kind == "press" and ci.keys:
            combo = "+".join(_KEY_NORMALIZE.get(k, k) for k in ci.keys)
            return [Intent("hotkey", target=combo, raw_text=raw)]
        return None

    m_dev = _OPEN_DEV_RE.match(stripped)
    if m_dev and app_index is not None:
        alias = _DEVANAGARI_APP_ALIASES.get(m_dev.group(1).strip())
        if alias:
            entry = _resolve_known_app(app_index, alias)
            if entry is not None and getattr(entry, "name", "") and getattr(entry, "launch_target", ""):
                return [
                    Intent(
                        "open_app",
                        target=str(entry.name),
                        args={"launch_target": str(entry.launch_target)},
                        raw_text=raw,
                    )
                ]

    m_open = _OPEN_EN_RE.match(low) or _OPEN_HI_RE.match(low)
    if m_open and app_index is not None:
        candidate = m_open.group(1).strip()
        if candidate not in {"new tab", "tab", "window", "it", "this", "that", "file", "folder"}:
            entry = _resolve_known_app(app_index, candidate)
            if entry is not None and getattr(entry, "name", "") and getattr(entry, "launch_target", ""):
                return [
                    Intent(
                        "open_app",
                        target=str(entry.name),
                        args={"launch_target": str(entry.launch_target)},
                        raw_text=raw,
                    )
                ]

    return None
