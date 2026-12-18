"""Devanagari-to-Hinglish romanizer and Hinglish command aliases.

Adapted from AryaBandhu/jiwa (MIT License):
- https://github.com/AryaBandhu/jiwa/blob/main/app/hinglish.js
- https://github.com/AryaBandhu/jiwa/blob/main/app/jiwa-commands.js
"""

from __future__ import annotations

import re
import unicodedata

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097f]")
_DEVANAGARI_RUN_RE = re.compile(r"[\u0900-\u097f\u200c\u200d]+")
_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९।॥", "0123456789..")

_CONSONANTS: dict[str, str] = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "n",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "ळ": "l", "व": "v",
    "श": "sh", "ष": "sh", "स": "s", "ह": "h",
}

_NUKTA: dict[str, str] = {
    "क": "q", "ख": "kh", "ग": "gh", "ज": "z",
    "ड": "r", "ढ": "rh", "फ": "f", "य": "y",
}

_VOWELS: dict[str, str] = {
    "अ": "a", "आ": "A", "इ": "i", "ई": "I", "उ": "u", "ऊ": "U",
    "ऋ": "ri", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au",
    "ऑ": "o", "ऍ": "e", "ऎ": "e", "ऒ": "o",
}

_SIGNS: dict[str, str] = {
    "ा": "A", "ि": "i", "ी": "I", "ु": "u", "ू": "U",
    "ृ": "ri", "े": "e", "ै": "ai", "ो": "o", "ौ": "au",
    "ॉ": "o", "ॅ": "e", "ॆ": "e", "ॊ": "o",
}

_VIRAMA = "्"
_DOT = "़"
_NASALS = frozenset({"ं", "ँ"})
_VISARGA = "ः"
_LABIAL_RE = re.compile(r"^(?:p|ph|b|bh|m|f)$")


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


_WORDS: dict[str, str] = {
    _nfc(k): v
    for k, v in {
        "है": "hai", "हैं": "hain", "मैं": "main", "में": "mein",
        "नहीं": "nahi", "नही": "nahi", "हूँ": "hoon", "हूं": "hoon",
        "हाँ": "haan", "हां": "haan", "क्या": "kya", "यह": "yeh",
        "वह": "woh", "ये": "ye", "वो": "wo", "और": "aur", "भी": "bhi",
        "ही": "hi", "तो": "to", "कि": "ki", "की": "ki", "के": "ke",
        "का": "ka", "को": "ko", "से": "se", "पर": "par", "अब": "ab",
        "अभी": "abhi", "सब": "sab", "कुछ": "kuch", "ठीक": "theek",
        "आप": "aap", "हम": "hum", "तुम": "tum", "मुझे": "mujhe",
        "मेरा": "mera", "मेरी": "meri", "मेरे": "mere", "आपका": "aapka",
        "आपको": "aapko", "कर": "kar", "करो": "karo", "रहा": "raha",
        "रही": "rahi", "रहे": "rahe", "हो": "ho", "होगा": "hoga",
        "था": "tha", "थी": "thi", "थे": "the", "एक": "ek",
        "यहाँ": "yahan", "वहाँ": "wahan", "यहां": "yahan", "वहां": "wahan",
        "कहाँ": "kahan", "कहां": "kahan", "कैसे": "kaise", "क्यों": "kyon",
        "जी": "ji", "ना": "na", "न": "na", "लेकिन": "lekin", "क्योंकि": "kyonki",
        "अपना": "apna", "सही": "sahi", "बहुत": "bahut", "थोड़ा": "thoda",
        "पहले": "pehle", "फिर": "phir", "बाद": "baad", "चलो": "chalo",
        "देखो": "dekho", "बताओ": "batao", "बोलो": "bolo", "खोलो": "kholo",
        "खोल": "khol", "दो": "do", "हुआ": "hua", "हुई": "hui", "हुए": "hue",
        "वाला": "wala", "वाली": "wali", "वाले": "wale", "समझ": "samajh",
        "क्लिक": "click", "स्क्रीन": "screen", "यूट्यूब": "YouTube",
        "सर्च": "search", "वीडियो": "video", "बटन": "button", "ओपन": "open",
        "टाइप": "type", "ब्राउज़र": "browser", "ब्राउजर": "browser",
        "क्रोम": "Chrome", "विंडो": "window", "गूगल": "Google",
        "सेटिंग्स": "settings", "सेटिंग": "setting", "फ़ाइल": "file",
        "फाइल": "file", "फोल्डर": "folder", "ऐप": "app", "लिंक": "link",
        "पेज": "page", "टैब": "tab", "मैसेज": "message", "ईमेल": "email",
        "ओके": "okay", "सॉरी": "sorry", "प्लीज़": "please", "प्लीज": "please",
        "टास्क": "task", "माउस": "mouse", "कीबोर्ड": "keyboard",
        "डाउनलोड": "download", "अपलोड": "upload", "चैनल": "channel",
        "ऑप्शन": "option", "बॉक्स": "box", "एरर": "error",
        "इंटरनेट": "internet", "वेबसाइट": "website", "अकाउंट": "account",
        "डेस्कटॉप": "desktop", "कैलकुलेटर": "calculator",
    }.items()
}

# Exact Hinglish/Hindi spoken shortcuts adapted from AryaBandhu/jiwa (MIT).
JIWA_EXACT_ALIASES: dict[str, str] = {
    "neeche karo": "scroll down",
    "niche karo": "scroll down",
    "upar karo": "scroll up",
    "neeche scroll karo": "scroll down",
    "niche scroll karo": "scroll down",
    "scroll down karo": "scroll down",
    "upar scroll karo": "scroll up",
    "scroll up karo": "scroll up",
    "agla tab": "next tab",
    "pichla tab": "previous tab",
    "naya tab": "new tab",
    "left click": "click",
    "left click karo": "click",
    "click karo": "click",
    "right click karo": "right click",
    "double click karo": "double click",
    "desktop dikhao": "show desktop",
    "desktop dikha do": "show desktop",
    "desktop dikhado": "show desktop",
    "desktop pe jao": "show desktop",
    "desktop par jao": "show desktop",
    "sab minimize karo": "show desktop",
    "sab minimise karo": "show desktop",
    "sabhi minimize karo": "show desktop",
    "sab window minimize karo": "show desktop",
    "sabhi window minimize karo": "show desktop",
    "sab windows minimize karo": "show desktop",
    "saari windows minimize karo": "show desktop",
    "sari windows minimize karo": "show desktop",
    "saare windows minimize karo": "show desktop",
    "minimize all": "show desktop",
    "minimize all windows": "show desktop",
    "minimize everything": "show desktop",
    "go to desktop": "show desktop",
    "go to the desktop": "show desktop",
}

_WIN_D_RE = re.compile(
    r"^(?:windows|window|win)(?:\s*\+\s*|\s+)d(?:\s+key|\s+button)?\s+(?:dabao|daba\s+do|daba\s+de|dabado|press\s+karo|press\s+kar\s+do|press\s+kar\s+de)$",
    re.I,
)


def _parse_word(word: str) -> list[dict]:
    units: list[dict] = []
    for ch in word:
        last = units[-1] if units else None
        if ch in _CONSONANTS:
            units.append({"raw": ch, "c": _CONSONANTS[ch], "v": "a*", "initial": False, "nasal": False, "anusvara": False, "visarga": False})
        elif ch in _VOWELS:
            units.append({"raw": ch, "c": "", "v": _VOWELS[ch], "initial": True, "nasal": False, "anusvara": False, "visarga": False})
        elif ch == _DOT and last and last.get("raw") in _NUKTA:
            last["c"] = _NUKTA[last["raw"]]
        elif ch in _SIGNS and last and last["c"]:
            last["v"] = _SIGNS[ch]
        elif ch == _VIRAMA and last and last["c"]:
            last["v"] = ""
        elif ch in _NASALS and last:
            last["nasal"] = True
            last["anusvara"] = ch == "ं"
        elif ch == _VISARGA and last:
            last["visarga"] = True
    return units


def _drop_schwa(units: list[dict]) -> None:
    """Drop inherent trailing/medial 'a' so 'करना' romanizes to 'karna'."""
    n = len(units)
    if n > 1 and units[-1]["v"] == "a*" and not units[-1]["nasal"]:
        units[-1]["v"] = ""
    for i in range(n - 2, 0, -1):
        u = units[i]
        if u["v"] != "a*" or u["nasal"] or not u["c"]:
            continue
        if units[i - 1]["v"] != "" and units[i + 1]["c"] and units[i + 1]["v"] != "":
            u["v"] = ""


def _spell(units: list[dict]) -> str:
    out: list[str] = []
    n = len(units)
    for i, u in enumerate(units):
        nxt = units[i + 1] if i + 1 < n else None
        end = i == n - 1
        closed = bool(nxt and nxt["v"] == "")
        c = u["c"]
        if c == "v" and u["v"] not in {"i", "I", "u", "U", "ri"}:
            c = "w"
        v = "a" if u["v"] == "a*" else u["v"]
        if v == "A":
            v = "aa" if (u["initial"] or closed or (u["nasal"] and end)) else "a"
        elif v == "I":
            v = "ee" if closed else "i"
        elif v == "U":
            v = "oo" if (closed or (u["nasal"] and end)) else "u"
        nasal = ""
        if u["nasal"]:
            if v == "e" and end:
                v = "ei"
            nasal = "m" if (u["anusvara"] and nxt and _LABIAL_RE.match(nxt["c"])) else "n"
        glide = "y" if (v.endswith("i") and nxt and nxt["initial"] and nxt["v"] in {"e", "A", "a"}) else ""
        out.append(f"{c}{v}{nasal}{'h' if u['visarga'] else ''}{glide}")
    return "".join(out)


def romanize_word(word: str) -> str:
    """Romanize a single Devanagari word into Hinglish."""
    norm = _nfc(word).replace("\u200c", "").replace("\u200d", "")
    if norm in _WORDS:
        return _WORDS[norm]
    units = _parse_word(norm)
    if not units:
        return ""
    _drop_schwa(units)
    return _spell(units)


def romanize(text: str) -> str:
    """Convert Devanagari text to natural Latin-letter Hinglish (leaves English untouched)."""
    if not isinstance(text, str) or not _DEVANAGARI_RE.search(text):
        return text
    s = _nfc(text).translate(_DEVANAGARI_DIGITS)
    return _DEVANAGARI_RUN_RE.sub(lambda m: romanize_word(m.group(0)), s)


def apply_jiwa_phrase_aliases(text: str) -> str:
    """Map common Hinglish shortcut phrases from Jiwa onto Aero canonical commands."""
    s = (text or "").strip()
    if not s:
        return s
    low = s.lower()
    if low in JIWA_EXACT_ALIASES:
        return JIWA_EXACT_ALIASES[low]
    if _WIN_D_RE.match(low):
        return "show desktop"
    return s
