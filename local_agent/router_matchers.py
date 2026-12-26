"""Standalone deterministic intent matchers extracted from IntentRouter."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any
from urllib.parse import quote_plus

from .models import Intent
from .router_lexicon import (
    _AI_SITE_ALT,
    _DEVANAGARI_WORD_RE,
    _EXIT_VOICE_RE,
    _SLEEP_VOICE_RE,
    _SPOKEN_SECRET_RE,
    _STRONG_HINGLISH_RE,
    _WEAK_HINGLISH_RE,
    _clean_image_subject,
    normalize_spoken,
)

if TYPE_CHECKING:
    from .memory import MemoryStore


def detect_reply_language(text: str) -> str:
    """Detect whether the user spoke/wrote in Hindi ('hi'), Hinglish ('hinglish'), or English ('en')."""
    s = (text or "").strip()
    if not s:
        return "en"
    if _DEVANAGARI_WORD_RE.search(s):
        return "hi"
    if _STRONG_HINGLISH_RE.search(s) or len(_WEAK_HINGLISH_RE.findall(s)) >= 2:
        return "hinglish"
    return "en"


def redact_spoken_secrets(text: str) -> str:
    """Redact natural-speech credentials and inline API tokens before logging or cloud routing."""
    from .brain import scrub_secrets

    def _mask_match(m: re.Match[str]) -> str:
        if m.group(1):
            return f"{m.group(1)} is ***"
        if m.group(2):
            return f"{m.group(2)} *** hai"
        if m.group(4):
            return f"{m.group(4)} ***"
        return f"{m.group(6)} ***"

    out = _SPOKEN_SECRET_RE.sub(_mask_match, text or "")
    out = re.sub(r"(?i)\b((?:enter|type|fill|put|input)\s+(?:a\s+|my\s+|the\s+)?(?:password|passwd|passcode|pin|otp|cvv))\s+\S+", r"\1 ***", out)
    return scrub_secrets(out)


def _match_mic_config(text: str) -> Intent | None:
    """Match microphone listing, active-mic query, and earbud/device switching commands."""
    s = " ".join((text or "").replace("’", "'").split()).strip(" .,!?;:")
    if not s:
        return None
    low = s.lower()

    if re.match(
        r"^(?:list|show|available|check)\s+(?:my\s+|all\s+)?(?:mic|mics|microphones?)$|"
        r"^(?:mere|all)?\s*(?:mic|mics|microphones?)\s+(?:dikhao|list\s+karo)$",
        low,
    ):
        return Intent("mic_config", target="list", raw_text=s)

    if re.match(
        r"^(?:which|what)(?:\s+is|\s+are|'s)?\s+(?:my\s+|the\s+)?(?:active\s+|current\s+)?(?:mic|microphone|input\s+device)(?:\s+am\s+i\s+using|\s+are\s+you\s+using|\s+is\s+active)?$|"
        r"^(?:kaun\s+sa|konsa)\s+mic\s+(?:use\s+ho\s+raha\s+hai|chal\s+raha\s+hai|hai)$|"
        r"^mic\s+status$",
        low,
    ):
        return Intent("mic_config", target="status", raw_text=s)

    if re.match(r"^(?:use|switch(?:\s+to)?|set)\s+(?:the\s+|my\s+)?(?:default|system|auto)\s+(?:mic|microphone)$|^reset\s+(?:mic|microphone)$|^default\s+mic\s+(?:use\s+karo|lagao|set\s+karo)$", low):
        return Intent("mic_config", target="reset", raw_text=s)

    m_set = re.match(
        r"^(?:use|switch(?:\s+(?:mic|microphone))?\s+to|change\s+(?:mic|microphone)\s+to|set\s+(?:mic|microphone)(?:\s+to)?|select\s+(?:mic|microphone))\s+(?:my\s+|the\s+)?(.+?)(?:\s+(?:mic|microphone))?$",
        s,
        re.I,
    ) or re.match(
        r"^(?:my\s+)?(earbuds?|buds|bluetooth(?:\s+mic)?|headset|realme\s+buds[^\s]*|laptop\s+mic|intel\s+mic)\s+(?:mic\s+)?(?:use\s+karo|lagao|connect\s+karo|set\s+karo)$",
        s,
        re.I,
    )
    if m_set:
        dev = m_set.group(1).strip()
        if any(k in low for k in ("mic", "microphone", "earbud", "buds", "headset", "bluetooth", "realme", "intel")):
            # Avoid stealing "use gemini" / "use groq" / "use ollama" / "use chrome"
            if dev.lower() not in {"gemini", "groq", "ollama", "openrouter", "auto", "local", "offline", "chrome", "brave", "edge"}:
                return Intent("mic_config", target="set", args={"device": dev}, raw_text=s)
    return None


def _match_brain_config(text: str) -> Intent | None:
    s = (text or "").strip()
    if not s:
        return None
    m_key = re.match(
        r"^(?:(?:set|save|add)\s+(?:key\s+)?(gemini|groq|openrouter|openai)\s+(?:key\s+)?|"
        r"(?:set|save|add)\s+(?:api\s+)?key\s+(?:for\s+)?(gemini|groq|openrouter|openai)\s+)(\S+)$",
        s,
        re.I,
    )
    if m_key:
        prov = (m_key.group(1) or m_key.group(2)).lower()
        key_val = m_key.group(3).strip()
        return Intent(
            "brain_config",
            target="set_key",
            args={"provider": prov, "key": key_val},
            raw_text=f"set key {prov} ***",
        )

    low = normalize_spoken(s).lower()
    if low in {"which ai", "which brain", "active brain", "brain status", "ai status", "model status"}:
        return Intent("brain_config", target="status", raw_text=s)

    m_use = re.match(
        r"^(?:use|switch(?:\s+ai|\s+brain)?\s+to|connect(?:\s+to)?)\s+"
        r"(auto|gemini|groq|openrouter|ollama|local(?:\s+ollama)?|offline)"
        r"(?:\s+(?:model\s+)?([a-z0-9._:/-]+))?$",
        low,
        re.I,
    )
    if m_use:
        raw_mode = m_use.group(1).lower()
        mode = "ollama" if raw_mode.startswith(("local", "offline")) else raw_mode
        model = (m_use.group(2) or "").strip()
        if model in {"ai", "brain", "mode", "model"}:
            model = ""
        return Intent(
            "brain_config",
            target="mode",
            args={"mode": mode, "model": model},
            raw_text=s,
        )
    return None


def _match_autonomy_mode(text: str) -> Intent | None:
    """Match explicit voice commands for Aero Safety Modes & Autonomy Control."""
    s = " ".join((text or "").replace("’", "'").split()).strip(" .!?,।;:")
    if not s:
        return None
    low = re.sub(r"^(?:hey\s+aero|aero|please|plz|kindly)[,\s]+", "", s, flags=re.I).strip().lower()
    if re.match(r"^(?:stop\s+automation|pause\s+automation|halt\s+automation|automation\s+band\s+karo|automation\s+rok\s+do)$", low):
        return Intent("control", target="stop_automation", raw_text=s)
    if re.match(r"^(?:mode\s+status|which\s+(?:safety\s+|autonomy\s+)?mode|current\s+(?:safety\s+|autonomy\s+)?mode|autonomy\s+status)$", low):
        return Intent("control", target="mode_status", raw_text=s)
    if re.match(r"^(?:switch\s+(?:to\s+)?|turn\s+(?:on\s+)?|enable\s+|set\s+)?safe\s+mode(?:\s+(?:on|karo|kar\s+do|enable))?$", low):
        return Intent("control", target="mode_safe", raw_text=s)
    if re.match(r"^(?:switch\s+(?:to\s+)?|turn\s+(?:on\s+)?|enable\s+|set\s+)?(?:request\s+)?review\s+mode(?:\s+(?:on|karo|kar\s+do|enable))?$", low):
        return Intent("control", target="mode_review", raw_text=s)
    if re.match(r"^(?:switch\s+(?:to\s+)?|turn\s+(?:on\s+)?|enable\s+|set\s+)?auto(?:nomous)?\s+mode(?:\s+(?:on|karo|kar\s+do|enable))?$", low):
        return Intent("control", target="mode_auto", confirm=True, raw_text=s)
    if re.match(r"^(?:switch\s+(?:to\s+)?|turn\s+(?:on\s+)?|enable\s+|set\s+)?turbo\s+mode(?:\s+(?:on|karo|kar\s+do|enable))?$", low):
        return Intent("control", target="mode_turbo", confirm=True, raw_text=s)
    return None


def _match_screen_qa(text: str) -> Intent | None:
    s = (text or "").strip()
    if not s:
        return None
    # Collapse Whisper duplicate word glitches like "screen, screen par kya chal raha hai, batao"
    norm = re.sub(r"[,\s]+", " ", s).strip(" .!?।;:")
    norm = re.sub(r"\b(screen|page|window)\s+\1\b", r"\1", norm, flags=re.I)
    low = norm.lower()
    low_core = re.sub(r"^(?:(?:please|plz|kindly|zara|hey\s+aero|aero)\s+)+", "", low).strip()
    low_core = re.sub(r"\s+(?:batao|bata\s+do|batado|bata|bolo|please|plz)$", "", low_core).strip()

    m_ask = re.match(r"^(?:ask\s+screen|screen\s+qa)[:,\s]+(.+)$", norm, re.I)
    if m_ask:
        return Intent("screen_qa", target="question", args={"prompt": m_ask.group(1).strip()}, raw_text=s)

    # Check specific conversational screen-message / contextual reply-draft requests FIRST
    # (prevents "message"/"लिखना" from being misrouted to outbound WhatsApp send or file editing).
    has_screen_ctx = bool(
        re.search(
            r"(?:\b(?:screen|window|page|display|antigravity|anti\s*gravity|response|reply|above|ismein|is\s+mein|isme|isko|iska)\b|"
            r"स्क्रीन|अंटी\s*क्रेविटी|अंटी\s*ग्रेविटी|एंटी\s*ग्रेविटी|रिस्पॉंस|रिप्लाई|ऊपर|उपर|इसमें|इस\s+में|इसी\s+पर)",
            s,
            re.I,
        )
    )
    wants_reply_draft = bool(
        re.search(
            r"(?:\b(?:what\s+(?:should|do|can)\s+i\s+(?:write|reply|send|say)|next\s+(?:mein?|me|में)\s+(?:kya|क्या)\s+(?:write|likh|reply|send)|"
            r"kya\s+(?:likhna|likhoon|likhun|reply\s+karna|write\s+karna|send\s+karna)\s*(?:chahiye|hai)?|"
            r"draft\s+(?:a\s+)?reply|suggest\s+(?:a\s+)?reply|reply\s+suggest|"
            r"ask\s+anything\b.{0,40}\b(?:likh(?:kar|ke)?|likkar|write|type|send)|"
            r"(?:usme|isme|is\s+mein|us\s+mein)\s+(?:likh(?:kar|ke)?|likkar|write|type)\s+(?:kar\s*ke\s+)?(?:send|reply|bhej)|"
            r"behalf\s+par\s+(?:likh|write|reply|send))\b|"
            r"क्या\s+(?:लिखना|लिखूं|लिखूँ|रिप्लाई|राइट)\s*(?:चाहिए)?|"
            r"(?:नेक्स्ट|next)\s+में\s+क्या\s+(?:write|लिख|send|रिप्लाई))",
            s,
            re.I,
        )
    )
    if wants_reply_draft and has_screen_ctx:
        return Intent("screen_qa", target="draft_reply", args={"prompt": s}, raw_text=s)

    wants_msg_read = bool(
        re.search(
            r"(?:\b(?:read\s+(?:the\s+)?(?:message|msg|response|reply)(?:\s+above)?|"
            r"(?:upper|upar)\s+(?:wala|ka)?\s*(?:message|msg|response)|"
            r"kya\s+(?:message|msg|response|reply)\s+(?:kiya|aaya|aya|likha)\s+hai|"
            r"what\s+(?:did|message|response)\s+.+\b(?:say|send|reply|write)|"
            r"message\s+pura\s+read\s+karo)\b|"
            r"(?:message|मैसेज|संदेश)\s+(?:पुरा|पूरा)?\s*(?:read|पढ़ो|पढ़)|"
            r"क्या\s+(?:message|मैसेज|संदेश|रिस्पॉंस|रिप्लाई)\s+(?:किया|आया|लिखा|लिखे)\s*(?:है|हैं)?|"
            r"(?:ऊपर|उपर)\s+का\s+(?:message|मैसेज|संदेश|रिस्पॉंस))",
            s,
            re.I,
        )
    )
    if wants_msg_read and not re.search(r"\b(?:whatsapp|rahul|akash|mummy|papa|bhai|ko\s+message\s+bhejo|send\s+(?:a\s+)?message\s+to)\b", low):
        return Intent("screen_qa", target="read_message", args={"prompt": s}, raw_text=s)

    if has_screen_ctx and re.search(
        r"(?:स्क्रीन\s+(?:देख|देखो|देखे|पढ़ो|पढो|बताओ|(?:पर|पे|में)\s+क्या\s+(?:चल|दिख|लिखा|आ|हो))|"
        r"screen\s+(?:par|pe|me|mein)\s+(?:kya\s+(?:chal|dikh|aa|response)|(?:dikh|dekh)\s*(?:raha|rha|ra)?))",
        s,
        re.I,
    ):
        # Preserve the exact user request (including compound "what's on screen AND what should I reply?").
        tgt = "draft_reply" if wants_reply_draft else ("explain" if re.search(r"\b(?:analyz|analys|review|explain|samjh)\w*", low) else "read")
        return Intent("screen_qa", target=tgt, args={"prompt": s}, raw_text=s)

    if re.match(
        r"^(?:(?:read|scan|see|view|look\s+at|check|review)\s+(?:(?:the|my|this)\s+)?(?:(?:text|content)\s+(?:(?:currently|now)\s+)?(?:(?:displayed|shown|visible)\s+)?on\s+(?:(?:the|my|this)\s+)?)?(?:(?:current|active|visible)\s+)?screen(?:\s+(?:and|aur)\s+(?:review|check|explain|summarize|analyze|analyse)\s+.+)?|"
        r"(?:review|check|analyze|analyse)\s+(?:(?:the|my|this)\s+)?(?:code|coding)(?:\s+on\s+(?:the|my|this)\s+screen)?|"
        r"(?:(?:is|ye|yeh|the|my|this)\s+)?(?:(?:current|active|visible)\s+)?screen\s+(?:ko\s+)?(?:read|scan|review|check)(?:\s+(?:karo|kar\s+do))?|"
        r"what(?:'s|\s+is)\s+(?:happening|going\s+on|shown|showing|visible|displayed)?\s*(?:on\s+)?(?:(?:the|my|this)\s+)?(?:(?:current|active|visible)\s+)?screen|"
        r"(?:(?:mere|meri|is|my|the)\s+)?screen\s+(?:par|pe|mein|me)\s+kya\s+(?:(?:likha|chal\s+raha|dikh\s+raha|dikha|aa\s+raha|ho\s+raha)\s+)?hai|"
        r"(?:(?:mera|meri|my|the)\s+)?screen\s+(?:dekho|dekh|check\s+karo|batao)|"
        r"(?:(?:mera|meri|my|the)\s+)?(?:code|coding)\s+(?:review|check)\s+(?:karo|kar\s+do)|"
        r"screen\s+(?:padho|padh\s+do|read\s+karo))$",
        low_core,
    ):
        target_mode = "explain" if re.search(r"\b(?:review|analyze|analyse|check\s+(?:the|my)\s+cod)\b", low_core) else "read"
        return Intent("screen_qa", target=target_mode, args={"prompt": s}, raw_text=s)

    if re.match(
        r"^(?:(?:explain|fix|solve|debug)\s+(?:this|the)\s+(?:error|bug|issue|popup)|"
        r"what(?:'s|\s+is)\s+(?:this|the)\s+error|why\s+did\s+this\s+fail|"
        r"(?:check|tell\s+me|see|find\s+out|investigate|batao|dekho)\s+why\b.+|"
        r"why\s+(?:is|are|did|does|am)\b.*?\b(?:not\s+working|crash(?:ing)?|auto[-\s]?crash|fail(?:ing)?|broken|error|issue|problem|freeze|stuck)\b.*|"
        r"(?:ye|yeh)\s+error\s+(?:kya\s+hai|samjhao)|error\s+samjhao)$",
        low_core,
    ):
        return Intent("screen_qa", target="explain", args={"prompt": f"{s}. Explain the root cause and how to fix it concisely."}, raw_text=s)

    if re.match(
        r"^(?:summarize|summarise|summary\s+of|explain)\s+(?:(?:this|the|my|current)\s+)?(?:screen|page|window|screen\s+content)$|"
        r"^(?:(?:is|ye|yeh|my|the|current)\s+)?(?:screen|page)\s+(?:ko\s+)?(?:samjhao|samjha\s+do|explain(?:\s+karo|\s+kar\s+do)?|summarize(?:\s+karo|\s+kar\s+do)?)$",
        low_core,
    ):
        mode = "explain" if "explain" in low_core or "samjh" in low_core else "summarize"
        prompt_txt = (
            "Explain what is shown on the current screen clearly and concisely."
            if mode == "explain"
            else "Summarize the main content shown on screen concisely."
        )
        return Intent("screen_qa", target=mode, args={"prompt": prompt_txt}, raw_text=s)
    return None


def _match_clipboard_ai(text: str) -> Intent | None:
    s = (text or "").strip()
    paste = bool(re.search(r"\b(?:and\s+)?paste(?:\s+it)?$", s, re.I))
    core = re.sub(r"\s*,?\s*(?:and\s+)?paste(?:\s+it)?$", "", s, flags=re.I).strip()
    low = core.lower()

    if re.match(r"^(?:summarize|summarise)\s+(?:my\s+|the\s+)?clipboard$|^clipboard\s+(?:summary|summarize\s+karo)$", low):
        return Intent("clipboard_ai", target="summarize", args={"paste": paste}, raw_text=s)

    if re.match(r"^(?:fix|correct|improve|proofread)\s+(?:my\s+|the\s+)?(?:clipboard\s+)?(?:grammar|spelling|writing|text)(?:\s+in\s+clipboard)?$|^grammar\s+(?:fix|sahi)\s+karo$", low):
        return Intent("clipboard_ai", target="grammar", args={"paste": paste}, raw_text=s)

    m_tr = re.match(
        r"^translate\s+(?:my\s+|the\s+)?clipboard(?:\s+(?:to|into|in)\s+([a-z]+))?$",
        low,
    ) or re.match(r"^(hindi|english|hinglish)\s+(?:me|mein)\s+translate\s+karo$", low)
    if m_tr:
        lang = (m_tr.group(1) or "hindi").strip().lower()
        return Intent("clipboard_ai", target="translate", args={"lang": lang, "paste": paste}, raw_text=s)

    if re.match(
        r"^(?:draft\s+(?:a\s+)?reply|write\s+(?:a\s+)?reply|reply\s+to\s+(?:this|clipboard))(?:\s+message)?$|"
        r"^(?:iska|clipboard\s+ka)\s+reply\s+(?:likho|banao)$",
        low,
    ):
        return Intent("clipboard_ai", target="reply", args={"paste": paste}, raw_text=s)
    return None


def _match_find_file(text: str) -> Intent | None:
    s = (text or "").strip()
    m = re.match(
        r"^(?:open|show|find|launch|kholo)\s+(?:my\s+)?(?:the\s+)?(latest|last|newest|recent)\s+(screenshot|screenshots|download|downloads|file|pdf|resume|image|photo)$",
        s,
        re.I,
    )
    if not m:
        m_hin = re.match(r"^(latest|last|newest|recent)\s+(screenshot|download|pdf|resume|file)\s+(?:kholo|open\s+karo)$", s, re.I)
        if m_hin:
            kind_tok = m_hin.group(2).lower()
            folder = "screenshots" if "screenshot" in kind_tok else ("downloads" if "download" in kind_tok else "all")
            ext = "pdf" if kind_tok in {"pdf", "resume"} else ""
            kw = "resume" if kind_tok == "resume" else ""
            return Intent("find_file", target=kind_tok, args={"folder": folder, "ext": ext, "keywords": kw}, raw_text=s)
    else:
        kind_tok = m.group(2).lower().rstrip("s")
        folder = "screenshots" if kind_tok == "screenshot" else ("downloads" if kind_tok == "download" else "all")
        ext = "pdf" if kind_tok in {"pdf", "resume"} else ("image" if kind_tok in {"image", "photo"} else "")
        kw = "resume" if kind_tok == "resume" else ""
        return Intent("find_file", target=kind_tok, args={"folder": folder, "ext": ext, "keywords": kw}, raw_text=s)

    m_kw = re.match(
        r"^(?:open|find)\s+(?:my\s+)?(?:(?:latest|last|recent)\s+)?(.+?)\s+(pdf|docx?|xlsx?|csv|pptx?|txt)\b(?:\s+file)?$",
        s,
        re.I,
    )
    if m_kw:
        kw = m_kw.group(1).strip()
        ext = m_kw.group(2).lower()
        return Intent("find_file", target=f"{kw}.{ext}", args={"folder": "all", "ext": ext, "keywords": kw}, raw_text=s)
    return None


_NUM_WORD_MAP: dict[str, int] = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
}


def _parse_badge_number(raw: str) -> int | None:
    s = " ".join((raw or "").lower().replace("-", " ").split())
    if s.isdigit():
        n = int(s)
        return n if 1 <= n <= 48 else None
    if s in _NUM_WORD_MAP:
        return _NUM_WORD_MAP[s]
    parts = s.split()
    if len(parts) == 2 and parts[0] in {"twenty", "thirty", "forty"} and parts[1] in _NUM_WORD_MAP:
        n = _NUM_WORD_MAP[parts[0]] + _NUM_WORD_MAP[parts[1]]
        return n if 1 <= n <= 48 else None
    return None


def _match_ui_numbers(text: str) -> Intent | None:
    """Match 'show numbers' / 'numbers dikhao' / 'hide numbers' / 'click 3' / '3 pe click karo'."""
    s = " ".join((text or "").replace("’", "'").split()).strip(" .!?,।")
    if not s:
        return None
    low = s.lower()
    if re.match(r"^(?:show\s+(?:the\s+)?numbers|numbers?\s+dikhao|number\s+dikha\s+do|नंबर\s+दिखाओ|नम्बर्स?\s+दिखाओ)$", low):
        return Intent("ui_numbers", target="show", raw_text=s)
    if re.match(r"^(?:hide\s+(?:the\s+)?numbers|clear\s+numbers|numbers?\s+hatao|number\s+hata\s+do|नंबर\s+हटाओ)$", low):
        return Intent("ui_numbers", target="hide", raw_text=s)
    m_c = re.match(r"^click\s+(?:number\s+|badge\s+)?(\d{1,2}|[a-z]+(?:[\s-][a-z]+)?)$", low)
    if m_c:
        num = _parse_badge_number(m_c.group(1))
        if num is not None:
            return Intent("ui_numbers", target="click", args={"num": num}, raw_text=s)
    m_hi = re.match(r"^(\d{1,2})\s+(?:pe|par|number\s+pe|number\s+par)\s+click(?:\s+karo|\s+kar\s+do)?$", low)
    if m_hi:
        num = _parse_badge_number(m_hi.group(1))
        if num is not None:
            return Intent("ui_numbers", target="click", args={"num": num}, raw_text=s)
    return None


def _match_email_draft(text: str) -> Intent | None:
    """Match smart email drafting requests (draft only, never auto-send)."""
    s = " ".join((text or "").replace("’", "'").split()).strip(" .!?,।")
    if not s:
        return None
    low = s.lower()
    use_gmail = "gmail" in low

    m_en = re.match(
        r"^(?:draft|compose|write)\s+(?:an?\s+)?(?:gmail|e-?mail|mail)\s+(?:to|for)\s+([a-z0-9@._+\-]+)(?:\s+(?:subject|sub)\s+[\"']?([^\"']+?)[\"']?)?(?:\s+(?:about|regarding|for|saying|body|:|-)\s+(.+))?$",
        s,
        re.I,
    )
    if m_en:
        to_t = m_en.group(1).strip()
        subj = (m_en.group(2) or "").strip()
        topic = (m_en.group(3) or "").strip()
        if to_t and (subj or topic):
            return Intent("email_draft", target=to_t, args={"subject": subj, "topic": topic, "mode": "gmail" if use_gmail else "mailto"}, raw_text=s)

    m_hi = re.match(
        r"^([a-z0-9@._+\-]+)\s+ko\s+(?:gmail|e-?mail|mail)\s+(?:draft|likho|banao|karo|bhejo)(?:\s+(?:about|ke\s+baare\s+me|regarding|:|-))?\s+(.+)$",
        s,
        re.I,
    )
    if m_hi:
        to_t = m_hi.group(1).strip()
        topic = m_hi.group(2).strip()
        if to_t and topic:
            return Intent("email_draft", target=to_t, args={"subject": "", "topic": topic, "mode": "gmail" if use_gmail else "mailto"}, raw_text=s)
    return None


_CAL_LIST_RE = re.compile(
    r"\b(?:what(?:'s| is) on my calendar|today(?:'s)? schedule|show (?:my )?calendar|calendar (?:dikhao|batao)|aaj ka schedule|schedule batao)\b",
    re.I,
)

_CAL_CONFLICTS_RE = re.compile(r"\b(?:calendar conflicts?|schedule conflicts?|conflict check)\b", re.I)

_CAL_ADD_RE = re.compile(
    r"^(?:add (?:a )?(?:calendar event|event|meeting)|schedule (?:a )?(?:meeting|event|call))\s+(.+)$",
    re.I,
)

_CAL_ADD_HI_RE = re.compile(
    r"^(.+?)\s+(?:calendar (?:me|mein) add karo|meeting add karo|event add karo)$",
    re.I,
)

_MISSION_CTRL_RE = re.compile(
    r"^(?:aero[, ]+)?(mission status|task status|pause mission|resume mission|cancel mission|mission pause|mission resume|mission cancel)(?:\s+([a-z0-9_-]{3,24}))?$",
    re.I,
)

_MISSION_START_RE = re.compile(
    r"^(?:aero[, ]+)?(?:"
    r"task\s+(.+)"
    r"|(?:prepare|create|draft|write)\s+(?:a\s+)?linkedin\s+post\s+about\s+(.+)"
    r"|(?:inspect|check)\s+(?:my\s+)?([a-z0-9_.\-\\: ]+?)\s+project\s+and\s+fix\s+(.+)"
    r"|find\s+(?:five|\d+|suitable)\s+.+\b(?:jobs?|roles?)\b.+"
    r"|.+autocad.+fresher.+jobs?.+"
    r"|.+jobs?.+cover\s+letter.+"
    r")$",
    re.I,
)


def _match_mission_op(text: str) -> Intent | None:
    s = (text or "").strip().strip(".!?,।")
    if not s:
        return None
    mc = _MISSION_CTRL_RE.match(s)
    if mc:
        phrase = mc.group(1).lower()
        tid = (mc.group(2) or "").strip()
        op = "status"
        if "pause" in phrase:
            op = "pause"
        elif "resume" in phrase:
            op = "resume"
        elif "cancel" in phrase:
            op = "cancel"
        return Intent("mission_op", target=tid or "latest", args={"op": op, "task_id": tid}, raw_text=s)
    ms = _MISSION_START_RE.match(s)
    if ms:
        # Preserve original spoken request verbatim (strip only optional leading wake word).
        goal = re.sub(r"^aero[, ]+", "", s, flags=re.I).strip()
        if goal.lower().startswith("task "):
            goal = goal[5:].strip()
        if goal:
            return Intent("mission_op", target=goal[:240], args={"op": "start", "goal": goal}, raw_text=s)
    # Hinglish/English coding & career mission phrases (never auto-sends/submits/commits).
    s_clean = re.sub(r"^(?:hey\s+aero|aero)[,\s]+", "", s, flags=re.I).strip()
    low_c = s_clean.lower()
    if re.search(r"\b(?:antigravity|vs\s*code|cursor)\b", low_c) and re.search(r"\b(?:code\s+likho|write\s+code|coding\s+karo|edit\s+code|bug\s+fix)\b", low_c):
        return Intent("mission_op", target=s_clean[:240], args={"op": "start", "goal": s_clean, "domain": "coding"}, raw_text=s)
    if re.search(r"\b(?:project|code)\b", low_c) and re.search(r"\b(?:bug\s+find|bug\s+fix|fix\s+karo|debug\s+karo)\b", low_c):
        return Intent("mission_op", target=s_clean[:240], args={"op": "start", "goal": s_clean, "domain": "coding"}, raw_text=s)
    if re.search(r"\btests?\s+run\s+karo\b", low_c) and re.search(r"\b(?:errors?\s+(?:solve|fix)|fix\s+karo|solve\s+karo)\b", low_c):
        return Intent("mission_op", target=s_clean[:240], args={"op": "start", "goal": s_clean, "domain": "coding"}, raw_text=s)
    if re.search(r"\b(?:is\s+job\s+ke\s+liye|this\s+job)\b", low_c) and re.search(r"\bresume\s+(?:customize|tailor|update|banao)\b", low_c):
        return Intent("mission_op", target=s_clean[:240], args={"op": "start", "goal": s_clean, "domain": "ats_resume"}, raw_text=s)
    if re.search(r"\brecruiter\b", low_c) and re.search(r"\b(?:email|mail)\s+(?:draft|likho|prepare)\b", low_c):
        return Intent("mission_op", target=s_clean[:240], args={"op": "start", "goal": s_clean, "domain": "recruiter_email"}, raw_text=s)
    if re.search(r"\b(?:mera\s+)?application\s+tracker\b", low_c) and re.search(r"\b(?:dikhao|show|batao|status|summary|open)\b", low_c):
        return Intent("mission_op", target="job_tracker_summary", args={"op": "start", "goal": "show job application tracker summary", "domain": "job_tracker"}, raw_text=s)
    return None


def _match_calendar_op(text: str) -> Intent | None:
    s = (text or "").strip().strip(".!?,।")
    if not s:
        return None
    if _CAL_CONFLICTS_RE.search(s):
        return Intent("calendar_op", target="conflicts", args={"op": "conflicts"}, raw_text=s)
    if _CAL_LIST_RE.search(s):
        return Intent("calendar_op", target="today", args={"op": "today"}, raw_text=s)
    m_en = _CAL_ADD_RE.match(s)
    if m_en:
        return Intent("calendar_op", target=m_en.group(1).strip(), args={"op": "add", "spec": m_en.group(1).strip()}, raw_text=s)
    m_hi = _CAL_ADD_HI_RE.match(s)
    if m_hi:
        return Intent("calendar_op", target=m_hi.group(1).strip(), args={"op": "add", "spec": m_hi.group(1).strip()}, raw_text=s)
    return None


_BROWSER_NAV_CLAUSE_RE = re.compile(
    r"^(?:.*?\b(?:chrome|google\s+chrome|brave|edge|microsoft\s+edge|firefox|linkedin|linked\s+in|linkdin|lindin|naukri|indeed)\b.*?"
    r"\b(?:open(?:\s+karo|\s+kar\s+do)?|launch(?:\s+karo)?|start(?:\s+karo)?|kholo|khol\s+do|kolo|jao)\b"
    r"(?:\s*(?:,|;|and|aur|or|then|phir)\s*)+)",
    re.I,
)
_SKILL_ROLE_TITLES: dict[str, list[str]] = {
    "autocad": ["AutoCAD Designer", "CAD Drafter", "AutoCAD Draftsman"],
    "cad": ["CAD Designer", "CAD Drafter", "AutoCAD Draftsman"],
    "solar": ["Solar Design Engineer", "Solar PV Designer"],
    "solar pv": ["Solar PV Designer", "Solar Design Engineer"],
    "power bi": ["Power BI Analyst", "Data Analyst", "BI Developer"],
    "sql": ["SQL Analyst", "Data Analyst", "MIS Analyst"],
    "excel": ["MIS Analyst", "Data Analyst", "Excel Analyst"],
    "python": ["Python Developer", "Junior Software Engineer", "Data Analyst"],
    "embedded": ["Embedded Systems Engineer", "Junior Firmware Engineer"],
    "iot": ["IoT Engineer", "Embedded Systems Engineer"],
}
_EMP_TYPE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("internship", re.compile(r"\binternships?\b", re.I)),
    ("part-time", re.compile(r"\bpart[\s-]*time\b", re.I)),
    ("contract", re.compile(r"\bcontract(?:ual)?\b", re.I)),
    ("remote", re.compile(r"\b(?:remote|work\s+from\s+home|wfh)\b", re.I)),
    ("full-time", re.compile(r"\bfull[\s-]*time\b", re.I)),
)


def sanitize_job_role_query(raw_text: str) -> str:
    """Strip browser navigation clauses, Hinglish fillers, and action verbs from a job query."""
    s = " ".join((raw_text or "").replace("’", "'").split()).strip(" .!?,।;:")
    if not s:
        return ""
    s = _BROWSER_NAV_CLAUSE_RE.sub("", s).strip(" .!?,।;:")
    s = re.sub(
        r"\b(?:chrome|google\s+chrome|brave|edge|microsoft\s+edge|firefox|linkedin|naukri|indeed)\s+(?:browser\s+)?(?:mein|me|in|par|pe)\b",
        " ",
        s,
        flags=re.I,
    )
    s = re.sub(r"\b(?:link(?:din|edn|edin)|linkedin|naukri|indeed)\s+(?:open(?:\s+karo)?|kholo|khol\s+do|launch|start)\b", " ", s, flags=re.I)
    s = re.sub(r"^(?:(?:open|launch|start|go\s+to|find|search(?:\s+for)?|mere\s+liye|please|plz|kindly|zara|aur|or|and|then)\s+)+", "", s, flags=re.I)
    s = re.sub(
        r"\s+(?:ke\s+liye\s+)?(?:jobs?|openings?|roles?|vacanc(?:y|ies)|internships?)(?:\s+(?:find|search|dhundo|dhundho|dhoondho|dikhao|nikalo)(?:\s+karo|\s+kar\s+do)?)?.*$",
        "",
        s,
        flags=re.I,
    )
    s = re.sub(r"\s+(?:ke\s+liye|for\s+me|please|plz|karo|kholo|open|aur|or|and)\s*$", "", s, flags=re.I)
    s = " ".join(s.split()).strip(" .!?,।;:-")
    # Guard against residual multi-clause navigation strings ever becoming portal search keywords.
    if re.search(r"\b(?:open\s+karo|kholo|khol\s+do)\b", s, re.I):
        return ""
    return s[:80]


def _extract_browser_hint(text: str) -> str:
    low = (text or "").lower()
    for name, pat in (
        ("chrome", r"\b(?:google\s+chrome|chrome)\b"),
        ("brave", r"\bbrave\b"),
        ("edge", r"\b(?:microsoft\s+edge|edge)\b"),
        ("firefox", r"\bfirefox\b"),
    ):
        if re.search(pat, low):
            return name
    return ""


def _expand_job_titles_and_skills(role: str, raw_text: str) -> tuple[list[str], list[str]]:
    """Derive clean searchable job titles and canonical skills from role text + job_profiles."""
    clean_r = " ".join((role or "").split()).strip()
    skills: list[str] = []
    try:
        from .job_discovery import extract_required_skills

        skills = extract_required_skills(f"{clean_r} {raw_text}")
    except Exception:
        skills = []
    display_skills = [
        "AutoCAD" if sk == "autocad" else ("SQL" if sk == "sql" else ("Power BI" if sk == "power bi" else ("CAD" if sk == "cad" else sk.title())))
        for sk in skills
    ]
    low_r = clean_r.lower()
    titles: list[str] = []
    if low_r in _SKILL_ROLE_TITLES:
        titles.extend(_SKILL_ROLE_TITLES[low_r])
    for sk in skills:
        for t in _SKILL_ROLE_TITLES.get(sk, ()):
            if t not in titles:
                titles.append(t)
    if not titles:
        try:
            from .job_profiles import match_job_profile

            mp = match_job_profile(clean_r)
            if mp is not None:
                for t in (mp[1].get("roles") or [])[:3]:
                    ts = str(t).strip()
                    if ts and ts not in titles:
                        titles.append(ts)
        except Exception:
            pass
    if clean_r and all(clean_r.lower() != t.lower() for t in titles) and len(clean_r.split()) >= 2:
        titles.insert(0, clean_r.title() if clean_r.islower() else clean_r)
    if not titles and clean_r:
        titles.append(clean_r.title() if clean_r.islower() else clean_r)
    return titles[:4], display_skills[:8]


def _extract_job_constraints(text: str) -> dict[str, str]:
    s = str(text or "")
    exp = ""
    if re.search(r"\b(?:fresher|entry[\s-]*level|graduate)\b", s, re.I):
        exp = "fresher"
    else:
        m_exp = re.search(r"\b(\d+(?:\s*-\s*\d+)?\s*(?:\+)?\s*(?:years?|yrs?))\b", s, re.I)
        if m_exp:
            exp = " ".join(m_exp.group(1).split())
    sal = ""
    m_sal = re.search(r"(?:₹|rs\.?|inr)\s*([\d,]+(?:\.\d+)?(?:\s*-\s*[\d,]+(?:\.\d+)?)?\s*(?:lpa|lakhs?|lacs?|/\s*mo(?:nth)?|per\s+month|monthly|pm)?)", s, re.I)
    if m_sal:
        sal = " ".join(m_sal.group(0).split())
    emp_type = ""
    for label, pat in _EMP_TYPE_PATTERNS:
        if pat.search(s):
            emp_type = label
            break
    return {"experience": exp, "salary": sal, "employment_type": emp_type}


def extract_structured_job_intent(
    role: str,
    *,
    raw_text: str = "",
    location: str = "",
    platforms: list[str] | None = None,
    apply_requested: bool = False,
    shortlist: bool = True,
    browser_hint: str = "",
) -> dict[str, Any]:
    """Build normalized structured job-search intent dict (never stores raw command as keyword)."""
    clean_role = sanitize_job_role_query(role) or sanitize_job_role_query(raw_text)
    job_titles, skills = _expand_job_titles_and_skills(clean_role, raw_text or role)
    cons = _extract_job_constraints(raw_text or role)
    browser = (browser_hint or _extract_browser_hint(raw_text)).strip().lower()
    plats = [str(p).strip().lower() for p in (platforms or ["linkedin", "naukri", "indeed"]) if str(p).strip()]
    if not plats:
        plats = ["linkedin", "naukri", "indeed"]
    loc = " ".join(str(location or "").split()).strip()
    return {
        "browser": browser,
        "platforms": plats,
        "query": clean_role,
        "job_titles": job_titles,
        "skills": skills,
        "location": loc,
        "experience": cons["experience"],
        "salary": cons["salary"],
        "employment_type": cons["employment_type"],
        "search": True,
        "search_only": not bool(apply_requested or shortlist),
        "shortlist": bool(shortlist),
        "apply_requested": bool(apply_requested),
        "final_submission": "manual_approval_required",
    }


def _match_job_search(text: str) -> Intent | None:
    """Match job search & shortlist requests across LinkedIn, Naukri, and Indeed (manual apply only)."""
    s = " ".join((text or "").replace("’", "'").split()).strip(" .!?,।")
    if not s:
        return None
    low = s.lower()
    if not re.search(r"\b(?:jobs?|roles?|vacanc(?:y|ies)|openings?|internships?)\b", low):
        return None
    # Never swallow a compound browser-navigation + job-search command into one raw keyword.
    if _BROWSER_NAV_CLAUSE_RE.search(s):
        return None

    plats: list[str] = []
    for p in ("linkedin", "naukri", "indeed"):
        if p in low:
            plats.append(p)
    if not plats:
        # Allow natural Hinglish end-verb forms ("mere liye Data Analyst jobs find karo", "AutoCAD jobs dikhao").
        if not (
            re.match(r"^(?:find|search|look\s+for|show)\b", low)
            or re.search(r"\b(?:find|search|dhundo|dhundho|dhoondho|dhund\s+ho|dhund\s+do|doon\s+do|dikhao|nikalo)(?:\s*(?:karo|kar\s+do))?(?:$|\s+[a-z ]{2,24}\s+(?:mein|me|may|par|pe)\b)", low)
            or re.search(r"\bmere\s+liye\b", low)
        ):
            return None
        plats = ["linkedin", "naukri", "indeed"]

    # Strip common Whisper STT lead-in glitches (e.g. "Openas now find AutoCAD job in LinkedIn").
    s_job = re.sub(r"^(?:(?:open\s*as|openas|openers|now|please|plz|kindly|zara|hey\s+aero|aero)\s+)+", "", s, flags=re.I).strip()
    apply_requested = bool(
        re.search(
            r"\b(?:(?:and|aur|or)\s+)?(?:also\s+)?(?:(?:agr|agar)\s+(?:mile|mil\s+jaye)\s+to\s+)?(?:auto[\s-]?)?apply"
            r"(?:\s+(?:it|them|for\s+it|to\s+it|now|automatically|auto|karo|kar\s+do|karna))?\b",
            s_job,
            re.I,
        )
    )
    s_clean = re.sub(
        r",?\s*(?:(?:and|aur|or)\s+)?(?:also\s+)?(?:(?:agr|agar)\s+(?:mile|mil\s+jaye)\s+to\s+)?(?:auto[\s-]?)?apply"
        r"(?:\s+(?:it|them|for\s+it|to\s+it|now|automatically|auto|karo|kar\s+do|karna))?"
        r"(?:\s+(?:jobs?|openings?|roles?|internships?)(?:\s+(?:on|in)\s+(?:linkedin|naukri|indeed))?)?\s*$",
        "",
        s_job,
        flags=re.I,
    ).strip(" ,.")
    s_clean = re.sub(
        r"\s+(?:with\s+(?:₹|rs\.?|inr)\s*[\d,.\-\s]+(?:lpa|lakhs?|lacs?|/\s*mo(?:nth)?|per\s+month|monthly|pm)?|"
        r"salary\s+(?:₹|rs\.?|inr)?\s*[\d,.\-\s]+(?:lpa|lakhs?|lacs?|/\s*mo(?:nth)?|per\s+month|monthly|pm)?)"
        r"(?:\s+(?:full[\s-]*time|part[\s-]*time|contract(?:ual)?|remote|wfh))?\s*$",
        "",
        s_clean,
        flags=re.I,
    ).strip(" ,.")
    s_clean = re.sub(r"\s+(?:full[\s-]*time|part[\s-]*time|contract(?:ual)?|remote|wfh)\s*$", "", s_clean, flags=re.I).strip(" ,.")
    s_clean = re.sub(
        r",?\s*(?:and\s+)?(?:(?:filter|shortlist)(?:\s+them)?\s+)?without\s+(?:auto[\s-]?)?applying(?:\s+automatically)?\s*$",
        "",
        s_clean,
        flags=re.I,
    ).strip(" ,.")
    if re.search(r"\b(?:jobs?|openings?|roles?|internships?)\s+(?:for|of)\b", s_clean, re.I):
        s_clean = re.sub(r"\s+(?:jobs?|openings?|roles?|internships?)\s+(?:on|in)\s+(?:linkedin|naukri|indeed)\s*$", "", s_clean, flags=re.I).strip(" ,.")
    m_plat_for = re.match(
        r"^(?:.*?\b)?(?:(?:find|search)\s+)?(?:on|in)\s+(?:linkedin|naukri|indeed)\s+"
        r"(?:(?:a|some)\s+)?(?:jobs?|openings?|roles?|internships?)\s+(?:for|of)\s+(.+?)"
        r"(?:\s+(?:in|at)\s+([a-z][a-z ]{1,24}))?$",
        s_clean,
        re.I,
    )
    _KNOWN_JOB_CITIES_RE = re.compile(
        r"\b(mohali|chandigarh|panchkula|zirakpur|noida|gurgaon|gurugram|new\s+delhi|delhi|"
        r"mumbai|pune|bangalore|bengaluru|hyderabad|chennai|kolkata|jaipur|indore|ahmedabad|kochi|remote)\b",
        re.I,
    )
    m_hinglish_loc = re.match(
        r"^(?:mere\s+liye\s+)?([a-z][a-z ]{1,24}?)\s+ke\s+(?:aas[\s-]*paas|pass|paas|around|near)\s+(.+?)\s+(?:jobs?|openings?|roles?|internships?)(?:\s+(?:find|search|dhundo|dhundho|dhoondho|dhund\s+ho|dhund\s+do|doon\s+do|dikhao|nikalo)(?:\s+karo|\s+kar\s+do)?)?$",
        s_clean,
        re.I,
    )
    m_hinglish_mein = re.match(
        r"^(?:mere\s+liye\s+)?([a-z][a-z ]{1,24}?)\s+(?:mein|me|may|par|pe)\s+(.+?)\s+(?:jobs?|openings?|roles?|internships?)(?:\s+(?:find|search|dhundo|dhundho|dhoondho|dhund\s+ho|dhund\s+do|doon\s+do|dikhao|nikalo)(?:\s+karo|\s+kar\s+do)?)?$",
        s_clean,
        re.I,
    )
    if m_hinglish_mein and m_hinglish_mein.group(1).strip().lower() in {"linkedin", "naukri", "indeed"}:
        m_hinglish_mein = None
    m_hinglish_role = re.match(
        r"^(?:mere\s+liye\s+)?(.+?)\s+(?:ke\s+liye\s+)?(?:jobs?|openings?|roles?|internships?)(?:\s+(?:in|at)\s+([a-z ]{2,24}))?\s+(?:find|search|dhundo|dhundho|dhoondho|dhund\s+ho|dhund\s+do|doon\s+do|dikhao|nikalo)(?:\s+karo|\s+kar\s+do)?(?:\s+([a-z][a-z ]{1,24}?)\s+(?:mein|me|may|par|pe))?$",
        s_clean,
        re.I,
    ) or re.match(
        r"^(?:mere\s+liye\s+)(.+?)\s+(?:ke\s+liye\s+)?(?:jobs?|openings?|roles?|internships?)(?:\s+(?:in|at)\s+([a-z ]{2,24}))?(?:\s+(?:find|search|dhundo|dhundho|dhoondho|dhund\s+ho|dhund\s+do|doon\s+do|dikhao|nikalo)(?:\s+karo|\s+kar\s+do)?)?(?:\s+([a-z][a-z ]{1,24}?)\s+(?:mein|me|may|par|pe))?$",
        s_clean,
        re.I,
    )
    m_hi = re.match(
        r"^(?:linkedin|naukri|indeed)(?:\s+(?:par|pe|mein|me))?\s+(.+?)\s+(?:jobs?|openings?|internships?)(?:\s+(?:in|at)\s+([a-z ]{2,24}))?(?:\s+(?:find|search|dhundho|dhoondho|batao|dikhao|nikalo|apply))?(?:\s+karo|\s+kar\s+do)?$",
        s_clean,
        re.I,
    )
    if m_hi:
        m_hinglish_role = None
    m_rel = (
        re.match(
            r"^(?:find|search(?:\s+for)?|look\s+for|show)\s+(?:a\s+|some\s+)?(?:jobs?|openings?|roles?|internships?)[,:]?\s+(?:related\s+to\s+|for\s+|in\s+)?(.+?)(?:\s+related)?(?:\s+(?:in|at)\s+([a-z ]{2,24}))?(?:\s+(?:on|in)\s+(?:linkedin|naukri|indeed))?$",
            s_clean,
            re.I,
        )
        if re.search(r"\brelated\b", s_clean, re.I)
        else None
    )
    m_en = re.match(
        r"^(?:find|search(?:\s+for)?|look\s+for|show)\s+(.+?)\s+(?:jobs?|openings?|internships?)(?:\s+(?:in|at)\s+([a-z ]{2,24}))?(?:\s+(?:on|in)\s+(?:(?:linkedin|naukri|indeed)(?:\s*(?:,|and)\s*(?:linkedin|naukri|indeed))*))?$",
        s_clean,
        re.I,
    )
    m_simple = re.match(
        r"^(.+?)\s+(?:jobs?|openings?|internships?)\s+(?:on|in)\s+(?:linkedin|naukri|indeed)$",
        s_clean,
        re.I,
    )
    m = m_plat_for or m_hi or m_en or m_simple or m_rel
    if m_plat_for:
        role = m_plat_for.group(1).strip(" ,.")
        explicit_loc = (m_plat_for.group(2) or "").strip()
        if not explicit_loc:
            prefix_part = s_clean[: s_clean.lower().find("linkedin" if "linkedin" in s_clean.lower() else ("naukri" if "naukri" in s_clean.lower() else "indeed"))]
            m_city = _KNOWN_JOB_CITIES_RE.search(prefix_part)
            if m_city:
                explicit_loc = m_city.group(1).strip().title()
        m_pre_extracted = True
    elif m_hinglish_loc:
        explicit_loc = m_hinglish_loc.group(1).strip()
        role = m_hinglish_loc.group(2).strip(" ,.")
        m = None
        m_pre_extracted = True
    elif m_hinglish_mein:
        explicit_loc = m_hinglish_mein.group(1).strip()
        role = m_hinglish_mein.group(2).strip(" ,.")
        m = None
        m_pre_extracted = True
    elif m_hinglish_role:
        role = m_hinglish_role.group(1).strip(" ,.")
        explicit_loc = (m_hinglish_role.group(2) or (m_hinglish_role.group(3) if m_hinglish_role.lastindex and m_hinglish_role.lastindex >= 3 else "") or "").strip()
        m = None
        m_pre_extracted = True
    else:
        m_pre_extracted = False
    if not m and not m_pre_extracted:
        # Role-less job request ("find jobs for me in LinkedIn") -> ask role cleanly instead of failing.
        if plats and re.search(r"\b(?:find|search|look\s+for|dhundho|dhoondho|show)\b", low):
            p_lbl = ", ".join(p.title() for p in plats)
            return Intent(
                "ask_user",
                target=f"Which job role should I search on {p_lbl}?",
                args={"slot": "job_role", "original_text": f"find jobs on {','.join(plats)}"},
                raw_text=s,
            )
        return None
    if not m_pre_extracted and m is not None:
        role = (m.group(1) or "").strip(" ,.")
        explicit_loc = (m.group(2) if m.lastindex and m.lastindex >= 2 and m.group(2) else "").strip()
    role = re.sub(r"\s+related$", "", role, flags=re.I).strip()
    role = re.sub(r"\s+(?:on|in)\s+(?:linkedin|naukri|indeed).*$", "", role, flags=re.I).strip()
    role = re.sub(r"^(?:a|an|the|some|good|new|related\s+to)\s+", "", role, flags=re.I).strip()
    if not m_pre_extracted:
        explicit_loc = re.sub(r"\s+(?:on|in)\s+(?:linkedin|naukri|indeed).*$", "", explicit_loc, flags=re.I).strip()
    else:
        explicit_loc = re.sub(r"\s+(?:on|in)\s+(?:linkedin|naukri|indeed).*$", "", explicit_loc, flags=re.I).strip()
    if explicit_loc.lower() in {"linkedin", "naukri", "indeed"}:
        explicit_loc = ""
    role = sanitize_job_role_query(role)
    # Never treat bare continuation / apply filler words as a job role title.
    _bad_role = {"a", "the", "me", "my", "some", "good", "job", "jobs", "related", "aur", "more", "or", "apply", "also", "bhi", "bhi apply", "also apply"}
    if not role or role.lower() in _bad_role or re.match(r"^(?:(?:also|bhi)\s+)?apply(?:\s+(?:also|bhi|jobs?|karo))?$", role, re.I):
        if plats and re.search(r"\b(?:apply|jobs?|find|search|dikhao)\b", low):
            p_lbl = ", ".join(p.title() for p in plats)
            return Intent(
                "ask_user",
                target=f"Which job role should I search on {p_lbl}?",
                args={"slot": "job_role", "original_text": f"find jobs on {','.join(plats)}"},
                raw_text=s,
            )
        return None
    if re.search(r"\b(?:step\s+by\s+step|all\s+theory|explain|tutorial|how\s+to)\b", role, re.I):
        p_lbl = ", ".join(p.title() for p in plats)
        return Intent(
            "ask_user",
            target=f"Which job role should I search on {p_lbl}?",
            args={"slot": "job_role", "original_text": f"find jobs on {','.join(plats)}"},
            raw_text=s,
        )
    suggested_loc = False
    if explicit_loc:
        loc = explicit_loc
    else:
        # Use verified candidate_profile city transparently instead of silently substituting 'India'.
        loc = ""
        try:
            from .job_assistant import load_candidate_profile

            raw_city = str(load_candidate_profile().get("city") or "").strip()
            if raw_city:
                loc = raw_city.split(",", 1)[0].strip()
                suggested_loc = bool(loc)
        except Exception:
            loc = ""
    job_intent = extract_structured_job_intent(
        role,
        raw_text=s,
        location=loc,
        platforms=plats,
        apply_requested=apply_requested,
        shortlist=True,
    )
    return Intent(
        "job_search",
        target=role,
        args={
            "location": loc,
            "platforms": plats,
            "suggested_location": suggested_loc,
            "location_missing": not bool(loc),
            "apply_requested": apply_requested,
            "job_titles": job_intent["job_titles"],
            "skills": job_intent["skills"],
            "experience": job_intent["experience"],
            "salary": job_intent["salary"],
            "employment_type": job_intent["employment_type"],
            "browser": job_intent["browser"],
            "shortlist": job_intent["shortlist"],
            "search_only": job_intent["search_only"],
            "final_submission": job_intent["final_submission"],
            "job_intent": job_intent,
        },
        raw_text=s,
    )


def _match_spotify_song(text: str, *, reply_lang: str = "en", app_index: Any = None) -> Intent | None:
    """Handle Spotify song/playlist prompts and raw song titles without Hindi word-map corruption."""
    raw = " ".join((text or "").replace("’", "'").split()).strip(" .!?,।;:")
    if not raw:
        return None
    raw_no_now = re.sub(r"^(?:now|ab|abhi)\s+", "", raw, flags=re.I).strip()
    low = raw_no_now.lower()
    lang = reply_lang if reply_lang in {"hi", "hinglish", "en"} else "en"
    if re.match(
        r"^(?:(?:open|launch|start)\s+spotify\s+(?:and|aur|then)\s+(?:play|bajao|chalao)(?:\s+(?:a|any|some|koi))?(?:\s+(?:song|music|track|playlist|gaana|gana))?|"
        r"play\s+(?:(?:a|any|some|my|the)\s+)?(?:song|music|track|playlist)\s+(?:on|in)\s+spotify|"
        r"spotify\s+(?:kholo|open\s+karo)\s+(?:aur|and)\s+(?:(?:koi|ek)\s+)?(?:gaana|gana|song|music|playlist)\s+(?:bajao|chalao|play\s+karo)|"
        r"spotify\s+(?:par|pe|me|mein)\s+(?:(?:koi|ek)\s+)?(?:gaana|gana|song|music|playlist)\s+(?:bajao|chalao|play\s+karo))$",
        low,
    ):
        msg = {
            "hi": "Spotify पर कौन सा गाना या प्लेलिस्ट चलाऊँ?",
            "hinglish": "Spotify par kaunsa gaana ya playlist play karoon?",
            "en": "Which song or playlist should I play on Spotify?",
        }[lang]
        return Intent("ask_user", target=msg, args={"slot": "spotify_song", "original_text": "play on spotify"}, raw_text=raw)

    # Explicit playlist requests stay on Spotify app adapter (never redirect to YouTube).
    m_pl = re.match(
        r"^(?:play|open|start)\s+(?:the\s+|my\s+)?(.+?)\s+playlist(?:\s+(?:on|in)\s+spotify)?$",
        raw_no_now,
        re.I,
    )
    if not m_pl:
        m_pl = re.match(
            r"^(?:play|open|start)\s+(?:the\s+|my\s+)?playlist\s+(?:called\s+|named\s+)?(.+?)(?:\s+(?:on|in)\s+spotify)?$",
            raw_no_now,
            re.I,
        )
    if m_pl:
        pl_name = m_pl.group(1).strip(" .!?,।\"'")
        on_spotify = bool(re.search(r"\b(?:on|in)\s+spotify$", raw_no_now, re.I))
        if pl_name and pl_name.lower() not in {"a", "any", "some", "my", "the", "koi", "ek", "spotify"}:
            return Intent(
                "app_action",
                target=pl_name,
                args={
                    "app": "spotify",
                    "verb": "click",
                    "postcondition": "playback_started",
                    "is_playlist": True,
                    "explicit_app": "spotify" if on_spotify else "",
                },
                raw_text=raw,
            )

    # Match BEFORE normalize_spoken/hindi_to_hinglish so titles like "तारे जमीन पर" stay intact!
    m_play = re.match(r"^(?:play|search)\s+(.+?)\s+(?:on|in)\s+spotify$", raw_no_now, re.I)
    if m_play:
        q = m_play.group(1).strip(" .!?,।")
        if q and q.lower() not in {"a song", "song", "music", "track", "a track", "playlist", "a playlist"}:
            has_app = False
            try:
                has_app = app_index is not None and app_index.resolve_app("spotify") is not None
            except Exception:
                has_app = False
            url = f"spotify:search:{quote_plus(q)}" if has_app else f"https://open.spotify.com/search/{quote_plus(q)}"
            return Intent("open_url", target=url, args={"label": f"Spotify: {q}"}, raw_text=raw)
    return None


def _match_job_workflow(
    text: str,
    reply_lang: str = "en",
    *,
    has_active_job_context: bool = False,
    stale_job_context: dict[str, Any] | None = None,
) -> list[Intent] | None:
    """Deterministic job shortlist / filter / continuation / honesty intents (zero LLM needed)."""
    s = " ".join((text or "").replace("’", "'").split()).strip(" .!?,।;:")
    if not s:
        return None
    low = s.lower()
    low_jw = re.sub(r"\b(?:linked\s+in|link(?:din|edn|edin|dln)|linkedln|lindin|linkd\s+in)\b", "linkedin", low)
    lang = reply_lang if reply_lang in {"hi", "hinglish", "en"} else "en"
    _is_cont_phrase = bool(
        re.match(
            r"^(?:(?:previous|last|old|purana|purani)\s+(?:job\s+)?search\s+(?:continue(?:\s+karo|\s+kar\s+do)?|chalu\s+karo|kholo)|"
            r"continue\s+(?:the\s+|my\s+)?(?:previous|last|old)\s+(?:job\s+)?search|"
            r"search\s+continue(?:\s+karo|\s+kar\s+do)?|jobs?\s+(?:dekho|dikhao|show\s+karo))$",
            low_jw,
        )
    )
    _is_apply_followup = bool(
        re.match(
            r"^(?:apply\s+(?:karo|kar\s+do)(?:\s+(?:jo\s+jo|jo\s+bhi|jo\s+suitable|saare|sabhi)\s+(?:mile|mil\s+jaye|h[ai]n))?|"
            r"(?:jo\s+jo|jo\s+suitable|jo\s+bhi)\s+(?:mile|mil\s+jaye)\s+apply(?:\s+karo|\s+kar\s+do)?|"
            r"(?:(?:linkedin|naukri|indeed)\s+(?:par|pe|mein|me|also|bhi)?\s*)?(?:also\s+|bhi\s+)?apply(?:\s+(?:to|for))?(?:\s+(?:all|suitable|matching|found|these))?(?:\s+jobs?)?(?:\s+(?:on|in)\s+(?:linkedin|naukri|indeed))?(?:\s+(?:karo|kar\s+do))?|"
            r"(?:linkedin|naukri|indeed)\s+(?:par|pe|mein|me)\s+(?:jobs?\s+)?apply(?:\s+karo|\s+kar\s+do)?)$",
            low_jw,
        )
    )

    # Context-aware job follow-ups ONLY when an active non-expired job workflow exists!
    if has_active_job_context:
        _plat_m = re.search(r"\b(linkedin|naukri|indeed)\b", low_jw)
        _plat_arg = {"platform": _plat_m.group(1)} if _plat_m else {}
        if _is_apply_followup:
            return [Intent("job_workflow", target="prepare_suitable", args={**_plat_arg, "final_submission": "manual_approval_required"}, raw_text=s)]
        if _is_cont_phrase:
            return [Intent("job_workflow", target="show_shortlist", args=_plat_arg, raw_text=s)]
        if re.match(
            r"^(?:is\s+job\s+(?:ke\s+liye|par|pe)\s+apply(?:\s+karo|\s+kar\s+do)?)$",
            low_jw,
        ):
            return [Intent("job_workflow", target="prepare_selected", raw_text=s)]
        if re.match(
            r"^(?:aur\s+jobs?(?:\s+find\s+karo|\s+dikhao|\s+search\s+karo|\s+batao)?|"
            r"(?:next|agle|agla)\s+jobs?(?:\s+dikhao|\s+dekho|\s+kholo|\s+batao)?|"
            r"find\s+more\s+jobs?|more\s+jobs?|show\s+more\s+jobs?)$",
            low_jw,
        ):
            return [Intent("job_workflow", target="find_more", raw_text=s)]
        if re.match(
            r"^(?:next\s+page(?:\s+dekho|\s+kholo|\s+dikhao)?|"
            r"agla\s+page(?:\s+dekho|\s+kholo|\s+dikhao)?|"
            r"show\s+next\s+page|go\s+to\s+next\s+page)$",
            low_jw,
        ):
            return [Intent("job_workflow", target="next_page", raw_text=s)]
        m_only_loc = re.match(
            r"^(?:sirf|only|bas)\s+([a-z][a-z ]{1,24}?)(?:\s+(?:ki|ka|ke|mein|me|location))?\s+(?:jobs?|roles?|openings?)(?:\s+(?:dikhao|show\s+karo|filter\s+karo|chahiye))?$|"
            r"^([a-z][a-z ]{1,24}?)\s+(?:only|wali)\s+(?:jobs?|roles?|openings?)(?:\s+(?:dikhao|show\s+karo))?$",
            low_jw,
        )
        if m_only_loc:
            city = (m_only_loc.group(1) or m_only_loc.group(2) or "").strip()
            if city and city not in {"fresher", "entry", "remote", "full time", "part time", "autocad", "cad", "python", "all", "suitable"}:
                return [Intent("job_workflow", target="change_location", args={"location": city.title()}, raw_text=s)]
        if re.match(
            r"^(?:salary\s+(?:bhi\s+)?(?:kitni\s+hai|check(?:\s+karo|\s+kar\s+do)?|batao|dikhao)|"
            r"(?:check\s+)?salary(?:\s+too|\s+also)?|"
            r"what(?:'s|\s+is)\s+(?:the\s+)?salary|package\s+(?:bhi\s+)?(?:kitna\s+hai|batao|check\s+karo)|pay\s+kitna\s+hai)$",
            low_jw,
        ):
            return [Intent("job_workflow", target="check_salary", raw_text=s)]
        if re.match(
            r"^(?:ye\s+job\s+save(?:\s+kar\s+do|\s+karo)?|is\s+job\s+ko\s+save(?:\s+kar\s+do|\s+karo)?|save\s+this\s+job)$",
            low_jw,
        ):
            return [Intent("job_workflow", target="save_job", raw_text=s)]
    elif _is_cont_phrase or _is_apply_followup:
        # Stale/expired context -> ask before reusing it!
        if isinstance(stale_job_context, dict) and (stale_job_context.get("role") or stale_job_context.get("keywords")):
            _sr = str(stale_job_context.get("role") or stale_job_context.get("keywords") or "").title()
            _sl = str(stale_job_context.get("location") or "").title()
            _sp = str(stale_job_context.get("platform") or stale_job_context.get("active_platform") or "linkedin").title()
            _lbl = f"{_sr}/{_sl}" if _sl else _sr
            q = (
                f"{_sp} par {_lbl} search continue karun?"
                if lang in {"hinglish", "hi"}
                else f"Continue your previous {_lbl} search on {_sp}?"
            )
            return [Intent("ask_user", target=q, args={"slot": "job_continue_stale", "stale_workflow_id": str(stale_job_context.get("workflow_id") or "")}, raw_text=s)]
        if _is_apply_followup or _is_cont_phrase or "jobs" in low_jw:
            q_no = (
                "Kaunsi job role aur location search karoon? (e.g., LinkedIn par AutoCAD Mohali)"
                if lang in {"hinglish", "hi"}
                else "Which job role and location should I search first (e.g., AutoCAD in Mohali on LinkedIn)?"
            )
            return [Intent("ask_user", target=q_no, args={"slot": "job_role", "original_text": s}, raw_text=s)]

    # "All fresher jobs" -> clarify filter vs single job selection (NEVER blanket auto-apply).
    if re.match(r"^(?:all|sabhi|saare|sare)\s+fresher(?:\s+(?:jobs?|roles?|openings?))?$", low):
        msg = {
            "hi": "मैं सभी जॉब्स पर ऑटो-अप्लाई नहीं कर सकता। क्या शॉर्टलिस्ट को fresher जॉब्स के लिए फ़िल्टर करूँ, या कोई एक जॉब नंबर बताइए जिसे खोलूँ?",
            "hinglish": "Main saari jobs par auto-apply nahi kar sakta. Kya shortlist ko fresher jobs ke liye filter karoon, ya koi ek job number batao jise khol kar review karoon?",
            "en": "I can't auto-apply to all jobs for account safety. Should I filter the shortlist for fresher roles, or pick one specific job number to open and prepare?",
        }[lang]
        return [Intent("ask_user", target=msg, args={"slot": "job_select", "original_text": s}, raw_text=s)]

    if re.match(r"^(?:filter|show\s+only|only)\s+fresher(?:\s+(?:jobs?|roles?|openings?))?$|^fresher\s+(?:jobs?|roles?)\s+(?:filter(?:\s+karo)?|dikhao|show\s+karo)$", low):
        return [Intent("job_workflow", target="filter_exp", args={"experience_level": "fresher"}, raw_text=s)]

    if re.match(r"^(?:show|list|view|review|open)\s+(?:the\s+|my\s+|current\s+)?shortlist(?:ed\s+jobs?)?$|^shortlist\s+(?:dikhao|batao|show\s+karo)$", low):
        return [Intent("job_workflow", target="show_shortlist", raw_text=s)]

    m_sel = re.match(r"^(?:open|select|review|apply\s+to)\s+(?:shortlisted\s+)?job\s*(?:#|number\s+|no\.?\s*)?(\d{1,2})$", low)
    if m_sel:
        return [Intent("job_workflow", target="open_job", args={"index": int(m_sel.group(1))}, raw_text=s)]

    m_loc = re.match(r"^change\s+(?:the\s+)?(?:job\s+)?location\s+to\s+([a-z][a-z ]{1,30})$", low)
    if m_loc:
        return [Intent("job_workflow", target="change_location", args={"location": m_loc.group(1).strip().title()}, raw_text=s)]

    m_role = re.match(r"^change\s+(?:the\s+)?(?:job\s+)?role\s+to\s+([a-z0-9][a-z0-9 +#.-]{1,36})$", low)
    if m_role:
        return [Intent("job_workflow", target="change_role", args={"role": m_role.group(1).strip()}, raw_text=s)]

    if re.match(r"^(?:cancel|stop|abort)\s+(?:the\s+|current\s+)?(?:job\s+)?(?:application|applying|job\s+search)$", low):
        return [Intent("job_workflow", target="cancel", raw_text=s)]
    if re.match(
        r"^(?:(?:show|check|get|open|view)\s+)?(?:auto[\s-]?apply|job\s+auto[\s-]?apply)\s+(?:status|report|stats|summary)(?:\s+(?:dikhao|batao))?$"
        r"|^auto[\s-]?apply\s+(?:ka\s+)?(?:status|report)\s*(?:dikhao|batao)?$",
        low,
    ):
        return [Intent("job_workflow", target="autoapply_status", raw_text=s)]
    if re.match(
        r"^(?:run|start|execute|trigger)\s+(?:my\s+|the\s+)?(?:authorized\s+)?(?:job\s+)?auto[\s-]?apply(?:\s+cycle|\s+pipeline|\s+now)?$"
        r"|^(?:job\s+)?auto[\s-]?apply\s+(?:run\s+karo|chalao|shuru\s+karo|start\s+karo)$",
        low,
    ):
        return [Intent("job_workflow", target="autoapply_run", raw_text=s)]
    return None


def _match_job_prefill(text: str) -> Intent | None:
    """Match manual-submit-safe job application pre-fill requests."""
    s = " ".join((text or "").replace("’", "'").split()).strip(" .!?,।")
    if not s:
        return None
    low = s.lower()
    if re.search(r"\b(?:prefill|pre-fill|fill(?:\s+out)?)\b", low) and re.search(r"\b(?:job|application|easy\s+apply|form)\b", low):
        plat = "naukri" if "naukri" in low else ("indeed" if "indeed" in low else "linkedin")
        return Intent("job_prefill", target=plat, args={"platform": plat}, raw_text=s)
    if re.match(r"^(?:apply\s+(?:for|to)\s+this\s+job|is\s+job\s+(?:par|pe|ke\s+liye)\s+apply\s+karo)$", low):
        return Intent("job_prefill", target="linkedin", args={"platform": "linkedin"}, raw_text=s)
    return None


_LOCAL_PLAYER_ALT = r"vlc(?:\s+media\s+player|\s+player)?|windows\s+media\s+player|wmp|media\s+player|mpv|potplayer"

_LOCAL_PLAYER_NAME_RE = re.compile(rf"\b({_LOCAL_PLAYER_ALT})\b", re.I)

_BROWSER_MEDIA_ALT = r"(?:google\s+)?chrome|crome|krome|(?:microsoft\s+)?edge|msedge|brave(?:\s+browser)?|browser"

_BROWSER_MEDIA_NORM_RE = re.compile(rf"\b({_BROWSER_MEDIA_ALT})\b", re.I)

_ONLINE_MEDIA_RE = re.compile(r"\b(?:youtube|yt|google|spotify|netflix|hotstar|prime|online|internet|web|search(?:\s+for)?|dhundho|dhoondho)\b", re.I)


def _norm_browser_token(raw: str) -> str:
    low = " ".join((raw or "").lower().split()).strip()
    if low in {"chrome", "google chrome", "crome", "krome"}:
        return "chrome"
    if low in {"edge", "microsoft edge", "msedge"}:
        return "edge"
    if low in {"brave", "brave browser"}:
        return "brave"
    return "browser"


def _match_local_media_control(text: str, *, active_player_fn: Any = None) -> Intent | None:
    """Prioritize explicit local players (VLC, WMP, mpv, PotPlayer), paused browser media, and active player over search."""
    s = " ".join((text or "").replace("’", "'").split()).strip(" .!?,।")
    if not s:
        return None
    s_clean = re.sub(
        r"^(?:(?:can|could|would)\s+you|please|plz|kindly|zara|hey\s+aero|aero|now|ab|abhi|phir|fir|to|aur)\s+",
        "",
        s,
        flags=re.I,
    ).strip()
    s_clean = re.sub(r"^(?:now|ab|abhi)\s+", "", s_clean, flags=re.I).strip()
    low = s_clean.lower()

    # Keep explicit search/YouTube/Spotify/streaming queries out of active-player control.
    if re.search(r"\b(?:search(?:\s+for)?|dhundho|dhoondho|find|youtube|yt|spotify|netflix|hotstar|prime)\b", low):
        return None

    # Browser paused/already-open media control (English + Hinglish):
    # - "now resume my movie in chrome" / "play my paused movie in chrome" / "pause movie in chrome"
    # - "chrome me movie pause hai play karo" / "chrome open karke usse play kar do"
    # - "mai pale/pehle se hi play kiya hua hu to chrome open kar ke usse play kar do"
    m_b_token = _BROWSER_MEDIA_NORM_RE.search(low)
    if m_b_token and not _LOCAL_PLAYER_NAME_RE.search(low):
        b_name = _norm_browser_token(m_b_token.group(1))
        has_search_verb = bool(re.search(r"\b(?:search|google|find|browse|visit|login|sign\s+in|jobs?|linkedin|naukri|indeed)\b", low))
        if not has_search_verb:
            is_b_pause = bool(
                re.match(
                    rf"^(?:pause|roko)\s+(?:my\s+|the\s+|this\s+)?(?:movie|video|film|show|episode|media|playback|usse|use|isko|ise)\s+(?:in|on|me|mein|par)\s+(?:{_BROWSER_MEDIA_ALT})$",
                    low,
                )
                or re.match(
                    rf"^(?:{_BROWSER_MEDIA_ALT})\s+(?:me|mein|par|pe)\s+(?:movie|video|film|playback|media|usse|use|isko|ise)\s+(?:pause|roko)(?:\s+karo|\s+kar\s+do)?$",
                    low,
                )
                or re.match(rf"^(?:pause|roko)\s+(?:in|on)\s+(?:{_BROWSER_MEDIA_ALT})$", low)
            )
            is_b_resume = bool(
                re.match(
                    rf"^(?:continue|resume|unpause|play)\s+(?:my\s+|the\s+|this\s+)?(?:paused\s+)?(?:movie|video|film|show|episode|playback|media)\s+(?:in|on|me|mein|par)\s+(?:{_BROWSER_MEDIA_ALT})$",
                    low,
                )
                or re.match(
                    rf"^(?:{_BROWSER_MEDIA_ALT})\s+(?:me|mein|par|pe)\s+(?:(?:my|the|mera|meri)\s+)?(?:movie|video|film|playback|media)?\s*(?:paused?\s+(?:hai|he|tha|thi)\s+)?(?:play|resume|unpause|continue|chalao|chalu(?:\s+karo|\s+kar\s+do)?|chala\s+do|play\s+kar(?:\s*do|o)?)$",
                    low,
                )
                or re.match(
                    rf"^(?:{_BROWSER_MEDIA_ALT})\s+(?:open\s+kar\s*ke|khol\s*ke|khol\s*kar)\s+(?:(?:my|the|mera|meri|wo|woh|usse|use|isko|ise|movie|video|film)\s+)*(?:play|resume|unpause|continue|chalao|chalu)(?:\s+karo|\s+kar\s+do|\s+do)?$",
                    low,
                )
                or (
                    re.search(r"\b(?:pehle|pale|pahle|phle|already)\s+(?:se(?:\s+hi)?|played|paused|open)\b", low)
                    and re.search(r"\b(?:play|resume|unpause|continue|chalu|chalao)\b", low)
                )
                or re.match(rf"^(?:resume|unpause|continue)\s+(?:in|on)\s+(?:{_BROWSER_MEDIA_ALT})$", low)
            )
            if is_b_pause:
                return Intent("local_media_control", target="pause", args={"player": b_name}, raw_text=s)
            if is_b_resume:
                return Intent("local_media_control", target="resume", args={"player": b_name}, raw_text=s)

    if _ONLINE_MEDIA_RE.search(low) or "browser" in low:
        return None

    m_player = _LOCAL_PLAYER_NAME_RE.search(low)
    if m_player:
        raw_p = " ".join(m_player.group(1).lower().split())
        if raw_p.startswith("vlc"):
            player = "vlc"
        elif raw_p in {"wmp", "media player", "windows media player"}:
            player = "windows media player"
        else:
            player = raw_p
        # Preserve open_app / close_app routes ("open vlc", "close vlc", "vlc kholo", "vlc band karo").
        if re.match(rf"^(?:open|launch|start|close|exit|quit|kill)\s+(?:{_LOCAL_PLAYER_ALT})$", low) or re.match(
            rf"^(?:{_LOCAL_PLAYER_ALT})\s+(?:kholo|open\s+karo|band\s+karo|close\s+karo)$", low
        ):
            return None
        if re.search(r"\b(?:pause|roko|ruk\s+ja|hold)\b", low):
            return Intent("local_media_control", target="pause", args={"player": player}, raw_text=s)
        if re.search(r"\b(?:stop)\b", low):
            return Intent("local_media_control", target="stop", args={"player": player}, raw_text=s)
        if re.search(r"\b(?:play|resume|continue|unpause|chalao|chalu(?:\s+karo)?|chala\s+do|bajao|start\s+again)\b", low):
            return Intent("local_media_control", target="resume", args={"player": player}, raw_text=s)
        return None

    # Generic active-video pause/continue/resume (English/Hinglish) — detect verified player first!
    # Keep "play my movie/video" out of here so resolve_media() can still match local files first.
    is_pause_generic = bool(
        re.match(
            r"^(?:pause\s+(?:my\s+|the\s+|this\s+)?(?:video|movie|playback|media)|"
            r"(?:video|movie|playback)\s+(?:pause|roko)(?:\s+karo|\s+kar\s+do)?)$",
            low,
        )
    )
    is_resume_generic = bool(
        re.match(
            r"^(?:(?:video|movie|playback)\s+(?:continue|resume|unpause)(?:\s+karo|\s+kar\s+do)?|"
            r"(?:continue|resume|unpause)\s+(?:my\s+|the\s+|this\s+)?(?:video|movie|playback))$",
            low,
        )
    )
    if is_pause_generic or is_resume_generic:
        act = "pause" if is_pause_generic else "resume"
        det: dict[str, Any] = {}
        try:
            if callable(active_player_fn):
                det = active_player_fn() or {}
            else:
                from .media_agent import detect_active_media_player

                det = detect_active_media_player()
        except Exception:
            det = {}
        if det.get("ambiguous"):
            cands = ", ".join(str(c.get("player") or "").upper() for c in (det.get("candidates") or []) if c.get("player"))
            return Intent(
                "ask_user",
                target=f"Multiple media players are open ({cands}). Which one should I {act}?",
                args={"slot": "media_player", "original_text": s},
                raw_text=s,
            )
        detected_player = str(det.get("player") or "")
        if detected_player or is_resume_generic:
            return Intent("local_media_control", target=act, args={"player": detected_player}, raw_text=s)
        return Intent("media_key", target="play_pause", raw_text=s)
    return None


def _match_resume_video(text: str) -> Intent | None:
    """Match 'resume yesterday's video' / 'kal jo video dekh rahe the wo chalao' / 'last watched video'."""
    s = " ".join((text or "").replace("’", "'").split()).strip(" .!?,।")
    if not s:
        return None
    s_clean = re.sub(r"^(?:can\s+you|could\s+you|please|plz|kindly|zara|hey\s+aero|aero)\s+", "", s, flags=re.I).strip()
    low = s_clean.lower()
    # Yesterday Hindi/Hinglish/English video resume
    if re.search(r"\b(?:kal|yesterday)\b", low) and re.search(r"\b(?:video|movie|episode|lecture|song|tutorial)\b", low):
        if re.search(r"\b(?:resume|continue|play|open|watch|dekh|chalao|chalu|kholo|batao)\b", low):
            return Intent("resume_media", target="video", args={"day_offset": 1, "query": ""}, raw_text=s)
    if re.match(
        r"^(?:resume|continue|play|reopen|open)\s+(?:my\s+|the\s+)?(?:last|previous|recent|pichl[ae])\s+(?:watched\s+)?(?:video|movie|episode|lecture)$",
        low,
    ) or re.match(
        r"^(?:my\s+|the\s+)?(?:last|previous|recent)\s+(?:watched\s+)?(?:video|movie|episode|lecture)\s+(?:resume|continue|play|chalao|chalu\s+karo)$",
        low,
    ) or re.match(
        r"^(?:pichl[ae]|last)\s+(?:wala\s+)?(?:video|movie|episode)\s+(?:chalao|chalu\s+karo|play\s+karo|kholo|resume\s+karo)$",
        low,
    ):
        return Intent("resume_media", target="video", args={"day_offset": None, "query": ""}, raw_text=s)
    return None


def _match_resume_work(text: str) -> Intent | None:
    """Match HI/Hinglish/EN 'reopen and finish my unfinished work' (never hijacks media/movie resume)."""
    s = " ".join((text or "").replace("’", "'").split()).strip(" .!?,।")
    if not s:
        return None
    low = re.sub(r"^(?:(?:can|could|would)\s+you|please|plz|kindly|zara|hey\s+aero|aero|now|ab|abhi)\s+", "", s, flags=re.I).strip().lower()
    # Keep media/video/movie playback owned by _match_local_media_control / _match_resume_video.
    if re.search(r"\b(?:movie|video|film|song|gaana|gana|music|episode|youtube|vlc|spotify|netflix|hotstar|prime)\b|मूवी|वीडियो|गाना", low):
        return None

    # 1. Hindi Devanagari: "जो काम छोड़ दिया था उसे खोल कर पूरा करो" / "अधूरा काम पूरा करो"
    hi_match = bool(
        re.search(r"(?:जो\s+काम|अधूरा\s+काम|पिछला\s+काम|छोड़ा\s+हुआ\s+काम)", low)
        and re.search(r"(?:खोल|पूरा|कंप्लीट|कम्प्लीट|जारी|चालू|शुरू|रिज़्यूम|रेज़्यूम|करो|कर\s+दो|करदे)", low)
    )
    # 2. Hinglish: "jo kaam (maine) chhod diya tha use open karke pura karo" / "mera adhura kaam pura karo"
    hinglish_match = bool(
        (
            re.search(r"\b(?:jo\s+kaam|adhura\s+kaam|adhure\s+kaam|pichla\s+kaam|baki\s+kaam|baaki\s+kaam|chhod(?:a|e)?\s+(?:diya|hua))\b", low)
            and re.search(r"\b(?:open|khol|pura|poora|complete|finish|continue|resume|chalu|karo|kar\s+do|karde|karna)\b", low)
        )
        or re.search(
            r"\b(?:mera|meri)\s+(?:kaam|work|task|mission)\s+(?:open\s+kar\s*ke|khol\s*ke|khol\s*kar)\s+(?:pura|poora|complete|finish)\s*(?:karo|kar\s+do|karde)?\b",
            low,
        )
    )
    # 3. English: "finish what I was working on" / "reopen and finish my unfinished work" / "resume my unfinished task"
    en_match = bool(
        re.match(
            r"^(?:reopen\s+and\s+)?(?:finish|complete|resume|continue)\s+(?:my\s+|the\s+)?(?:unfinished|pending|incomplete|paused|abandoned|left(?:\s+over)?)\s+(?:work|task|mission|job|project)(?:\s+(.+))?$",
            low,
        )
        or re.match(r"^(?:reopen\s+and\s+)?(?:finish|complete)\s+what\s+i\s+(?:was\s+working\s+on|left(?:\s+unfinished)?)$", low)
        or re.match(r"^(?:reopen|open)\s+and\s+(?:finish|complete)\s+(?:my|the)\s+(?:work|task|mission|project)(?:\s+(.+))?$", low)
    )
    if not (hi_match or hinglish_match or en_match):
        return None
    hint = ""
    m_named = re.search(r"\b(?:project|mission|task)\s+([a-z0-9._-]{2,40})\b", low)
    if m_named:
        hint = m_named.group(1).strip()
    return Intent("resume_work", target=hint, args={"finish": True}, raw_text=s)


def _match_site_search(text: str) -> Intent | None:
    """Match universal cross-site search ('search X on amazon', 'flipkart par X search karo')."""
    from .site_search import SITE_ALIASES, SITE_SEARCH_MAP

    s = " ".join((text or "").replace("’", "'").split()).strip(" .!?,।")
    if not s:
        return None
    s_clean = re.sub(r"^(?:can\s+you|could\s+you|please|plz|kindly|zara|hey\s+aero|aero)\s+", "", s, flags=re.I).strip()
    known_sites = sorted(set(SITE_SEARCH_MAP.keys()) | set(SITE_ALIASES.keys()), key=len, reverse=True)
    site_alt = "|".join(re.escape(k) for k in known_sites)
    # Exclude google/youtube handled by dedicated existing routes if query is bare, or allow explicit "on <site>"
    m_en = re.match(rf"^(?:search|find|look\s+for|dhundho|dhoondho)\s+(.+?)\s+(?:on|in)\s+({site_alt})$", s_clean, re.I)
    m_hi = re.match(rf"^({site_alt})\s+(?:par|pe|me|mein)\s+(.+?)\s+(?:search|find|dhundho|dhoondho|dikhao|khojo)(?:\s+karo|\s+kar\s+do)?$", s_clean, re.I)
    m_bare = re.match(
        r"^(.+?)\s+(?:on|in)\s+(amazon|flipkart|myntra|internshala|github|stackoverflow|wikipedia|reddit|maps)$",
        s_clean,
        re.I,
    )
    if m_en:
        query, site = m_en.group(1).strip(), m_en.group(2).strip()
    elif m_hi:
        site, query = m_hi.group(1).strip(), m_hi.group(2).strip()
    elif m_bare and not re.match(r"^(?:open|close|go\s+to|login|sign\s+in|generate|create|make|write|draft)\b", m_bare.group(1).strip(), re.I):
        query, site = m_bare.group(1).strip(), m_bare.group(2).strip()
    else:
        return None
    query = re.sub(r"^(?:for|about)\s+", "", query, flags=re.I).strip()
    if not query or len(query) < 2:
        return None
    low_q = query.lower()
    # Let dedicated job_search handle job queries on linkedin/naukri/indeed
    if site.lower() in {"linkedin", "naukri", "indeed"} and re.search(r"\b(?:jobs?|roles?|vacanc(?:y|ies)|openings?|internships?)\b", low_q):
        return None
    return Intent("site_search", target=site.lower(), args={"site": site.lower(), "query": query}, raw_text=s)


_IDE_RELAY_EXTERNAL_EXCLUDE_RE = re.compile(
    r"\b(?:whatsapp|email|gmail|mail|linkedin|twitter|x\.com|instagram|insta|"
    r"direct\s+message|dm|social|slack|telegram|teams|discord|sms)\b",
    re.I,
)

_IDE_RELAY_AG_RE = re.compile(
    r"(?:\banti\s*gravit(?:y|a)\b|\bantigravit(?:y|a)\b|\bide\b|अंटी\s*क्रेविटी|अंटी\s*ग्रेविटी|एंटी\s*ग्रेविटी|आंटी\s*ग्रेविटी)",
    re.I,
)

_IDE_RELAY_READ_RE = re.compile(
    r"\b(?:latest|last|recent|pichl[ae]|upper|upar|output|result|response|message|msg|"
    r"padho|padh|read|check|dekho|dekh|aaya|aya)\b|"
    r"पढ़ो|पढ़|आउटपुट|रिजल्ट|रिज़ल्ट|रिस्पॉंस|रिप्लाई|मैसेज",
    re.I,
)

_IDE_RELAY_ACTION_RE = re.compile(
    r"\b(?:response\s+(?:likh|draft|type|write|bhej|send)|"
    r"reply\s+(?:likh|draft|type|write|bhej|send|karo|kar\s+do|de|do)|"
    r"jawab\s+(?:likh|draft|type|write|bhej|send|de|do)|"
    r"draft(?:\s+(?:a|the|its|uska|iska)?\s*(?:reply|response|answer|message|prompt))?|"
    r"likh(?:o|na|kar|ke|\s+do|\s+kar)|"
    r"write\s+(?:a|the|its|back|reply|response|answer)|"
    r"type\s+(?:it|a|the|reply|response|back|in|into|mein)|"
    r"send\s+(?:it|kar\s*do|karo|kar\s+de|reply|response|back|now|directly|in|into|mein)|"
    r"bhej(?:o|\s+do|\s+de|\s+dena)|"
    r"submit(?:\s+(?:it|reply|response|kar\s*do|karo|now))?)\b|"
    r"लिखो|लिख\s+दो|जवाब|ड्राफ्ट|भेज\s+दो|भेजो|सेंड\s+कर\s+दो|सेंड\s+करो",
    re.I,
)

_IDE_RELAY_OPEN_RE = re.compile(
    r"\b(?:kholo|khol\s+do|khol\s+kar|open(?:\s+karo|\s+kar\s+do)?|launch|start|switch\s+to|focus)\b|खोलो|खोल\s+दो",
    re.I,
)

_IDE_RELAY_SEND_CUE_RE = re.compile(
    r"\b(?:send\s+kar\s*do|send\s+karo|send\s+kar\s+de|send\s+it|send\s+now|send\s+back|send\s+directly|"
    r"bhej\s+do|bhej\s+de|bhej\s+dena|bhejo|submit(?:\s+it|\s+kar\s*do|\s+karo|\s+now)?)\b|"
    r"भेज\s+दो|भेजो|सेंड\s+कर\s+दो|सेंड\s+करो",
    re.I,
)

_IDE_RELAY_SEND_NEG_RE = re.compile(
    r"\b(?:mat\s+bhej\w*|nahi\s+bhej\w*|na\s+bhej\w*|don'?t\s+send|do\s+not\s+send|never\s+send|"
    r"without\s+sending|no\s+send|only\s+draft|draft\s+only|sirf\s+draft|sirf\s+likh\w*|"
    r"just\s+draft|bina\s+bhej\w*|(?:what|should|can|kya)\s+(?:i\s+|to\s+)?(?:send|bhej\w*)|"
    r"draft\s+dikhak\w*|dikha\s*kar|pehle\s+dikha\w*|show\s+(?:the\s+|my\s+)?draft\s+first|"
    r"confirm\s+kar\s*ke|puchh?\s*kar|poochh?\s*kar|ask\s+(?:me\s+)?before\s+sending)\b|"
    r"मत\s+भेजो|नहीं\s+भेजो|सिर्फ\s+ड्राफ्ट|केवल\s+ड्राफ्ट|पहले\s+दिखाओ|दिखा\s*कर|कन्फर्म\s+करके|पूछ\s*कर",
    re.I,
)


def _match_ide_relay(text: str, *, allow_implicit_antigravity: bool = False) -> Intent | None:
    """Match compound Antigravity IDE read -> contextual draft -> optional explicit send requests.

    Hard-excludes all external messaging/social platforms (email, WhatsApp, Gmail, LinkedIn, etc.).
    """
    raw = " ".join((text or "").replace("’", "'").split()).strip(" .!?,।")
    if not raw:
        return None
    norm = normalize_spoken(raw) or raw
    low = norm.lower()
    combined = f"{raw} {low}"

    if _IDE_RELAY_EXTERNAL_EXCLUDE_RE.search(low):
        return None
    # Never hijack screenshot/image handoff commands into text-only IDE reply drafts.
    if re.search(r"\b(?:screenshot|screen\s+shot|ss|image|photo|pic)\b|स्क्रीनशॉट|स्क्रीन\s+शॉट", low):
        return None
    # Do not hijack pure code-editing requests unless user also asks to read/check latest output/response.
    if re.search(r"\b(?:code\s+likho|write\s+code|coding\s+karo|edit\s+code|fix\s+the\s+bug)\b", low) and not re.search(
        r"\b(?:latest|last|output|result|response|padho|read)\b", low
    ):
        return None

    has_ag = bool(_IDE_RELAY_AG_RE.search(raw) or _IDE_RELAY_AG_RE.search(low))
    if not has_ag and allow_implicit_antigravity:
        # Handle short contextual follow-ups ("uska reply likho", "reply send karo") strictly without external targets.
        if re.match(r"^(?:uska\s+)?(?:reply|response|jawab)\s+(?:likho|likh\s+do|draft\s+karo|banao)$", low):
            return Intent(
                "ide_relay",
                target="draft",
                args={
                    "app": "antigravity",
                    "open_if_needed": False,
                    "explicit_send": False,
                    "project_hint": "",
                    "reply_instruction": redact_spoken_secrets(raw),
                },
                raw_text=raw,
            )
        if re.match(r"^(?:uska\s+)?(?:reply|response|jawab)\s+(?:send\s+karo|send\s+kar\s+do|bhej\s+do|bhejo)$", low):
            return Intent(
                "ide_relay",
                target="send",
                args={
                    "app": "antigravity",
                    "open_if_needed": False,
                    "explicit_send": True,
                    "project_hint": "",
                    "reply_instruction": redact_spoken_secrets(raw),
                },
                raw_text=raw,
            )
    if not has_ag and not allow_implicit_antigravity:
        return None
    if not _IDE_RELAY_READ_RE.search(combined):
        return None
    if not _IDE_RELAY_ACTION_RE.search(combined):
        return None

    open_if_needed = bool(_IDE_RELAY_OPEN_RE.search(combined))
    explicit_send = bool(_IDE_RELAY_SEND_CUE_RE.search(combined) and not _IDE_RELAY_SEND_NEG_RE.search(combined))
    project_hint = ""
    m_proj = re.search(r"\b(?:project|repo|workspace)\s+([a-z0-9._-]{2,40})\b", raw, re.I)
    if not m_proj:
        m_proj = re.search(r"\b([a-z0-9._-]{2,40})\s+(?:project|repo|workspace)\b", raw, re.I)
    if m_proj:
        cand = m_proj.group(1).strip()
        if cand.lower() not in {"the", "this", "my", "active", "current", "open", "antigravity", "ide"}:
            project_hint = cand

    return Intent(
        "ide_relay",
        target="send" if explicit_send else "draft",
        args={
            "app": "antigravity",
            "open_if_needed": open_if_needed,
            "explicit_send": explicit_send,
            "project_hint": project_hint,
            "reply_instruction": redact_spoken_secrets(raw),
        },
        raw_text=raw,
    )


def _match_ide_inspect(text: str) -> Intent | None:
    """Route Antigravity IDE activity, latest agent message, and terminal output to ide.activity_inspect.

    Explicit Git/commit/branch/diff/repository-status requests stay on dev.status.
    Outbound WhatsApp/email commands stay on messaging routes.
    """
    raw = " ".join((text or "").replace("’", "'").split()).strip(" .!?,।")
    if not raw:
        return None
    if _match_ide_relay(raw) is not None:
        return None
    norm = normalize_spoken(raw) or raw
    low = norm.lower()

    # Never hijack explicit Git / repo status queries.
    if re.search(r"\b(?:git|commits?|branch(?:es)?|diffs?|repository|repo\s+status|git\s+status)\b", low):
        return None
    # Never hijack explicit WhatsApp/email messaging, coding-write missions, or app launch/close commands.
    if re.search(r"\b(?:whatsapp|email|gmail|send\s+(?:a\s+)?message\s+to|ko\s+message\s+bhejo|ko\s+hello\s+bhejo)\b", low):
        return None
    if re.search(r"\b(?:code\s+likho|write\s+code|coding\s+karo|edit\s+code|bug\s+fix(?:\s+karo)?|fix\s+the\s+bug)\b", low):
        return None
    if re.match(r"^(?:open|launch|start|close|exit|quit|focus|switch\s+to)\s+anti\s*gravity\b", low):
        return None
    if re.search(r"\banti\s*gravity\s+khol\w*\b", low):
        return None

    # Ignore 'antigravity' when it appears solely inside a filesystem path (e.g. .gemini\antigravity\...).
    low_no_paths = re.sub(r"(?:[a-z]:)?[\\/][^\s,;]+", " ", low)
    ag_pat = r"\banti\s*gravit(?:y|a)\b|अंटी\s*क्रेविटी|अंटी\s*ग्रेविटी|एंटी\s*ग्रेविटी|आंटी\s*ग्रेविटी"
    raw_no_paths = re.sub(r"(?:[a-zA-Z]:)?[\\/][^\s,;]+", " ", raw)
    has_ag = bool(re.search(ag_pat, raw_no_paths, re.I) or re.search(r"\banti\s*gravit(?:y|a)\b", low_no_paths))
    has_terminal = bool(re.search(r"\b(?:terminal|console|shell)\b", low) and re.search(r"\b(?:output|error|log|result|aaya|aya|kya|show|read|check|batao|bata|dikhao)\b", low))
    has_last_msg = bool(
        re.search(
            r"\b(?:last|latest|recent|pichl[ae]|upper|upar)\s+(?:agent\s+|ai\s+)?(?:message|msg|response|reply|output|result)\b|"
            r"\b(?:last|latest)\s+message\s+(?:ka|ki|ke)\s+(?:output|response|summary|result)\b|"
            r"\b(?:latest|last)\s+(?:response|reply|output|result)\s+(?:read|padho|samjhao|batao|bata|show|check)\b",
            low,
        )
    )
    has_process_q = bool(
        re.search(
            r"\b(?:kya\s+process|kya\s+task|task\s+execute|coding\s+complete|complete\s+hui|"
            r"running\s+hai|pending\s+hai|abhi\s+running|still\s+running|kya\s+chal\s+raha|"
            r"kya\s+ho\s+raha|kya\s+kar\s+raha|kya\s+changes|kya\s+fix|changes\s+kiye|fix\s+kiya)\b",
            low,
        )
    )
    # Explicit "read message above / is message ka reply" without Antigravity/IDE cues stay on screen_qa!
    if has_ag and (has_terminal or has_last_msg or has_process_q or re.search(r"\b(?:status|process|task|output|message|response|reply|read|padho|samjhao|batao|check|coding|code|changes?|fix(?:ed|es)?|result|complete|pending|running|file|files|current|tab|open(?:ed)?)\b", low)):
        if has_terminal:
            mode = "terminal"
        elif has_last_msg or re.search(r"\b(?:message|response|reply|output)\b", low):
            mode = "last_message"
        elif re.search(r"\b(?:changes?|fix(?:ed|es)?|badlav|modified)\b", low):
            mode = "changes"
        else:
            mode = "activity"
        return Intent("ide_inspect", target=mode, args={"app": "antigravity", "mode": mode, "allow_cloud": False}, raw_text=raw)

    if has_terminal:
        return Intent("ide_inspect", target="terminal", args={"app": "antigravity", "mode": "terminal", "allow_cloud": False}, raw_text=raw)
    if has_last_msg:
        return Intent("ide_inspect", target="last_message", args={"app": "antigravity", "mode": "last_message", "allow_cloud": False}, raw_text=raw)
    if has_process_q and re.search(r"\b(?:process|task\s+execute|coding\s+complete|complete\s+hui|pending\s+hai|running\s+hai)\b", low):
        return Intent("ide_inspect", target="activity", args={"app": "antigravity", "mode": "activity", "allow_cloud": False}, raw_text=raw)
    return None


def _match_dev_copilot(text: str) -> Intent | None:
    """Match coding project switching, explicit Git/repo status summaries, and VS Code error jumps."""
    raw = " ".join((text or "").replace("’", "'").split()).strip(" .!?,।")
    if not raw:
        return None
    s = normalize_spoken(raw) or raw
    low = s.lower()
    m_sw = re.match(r"^(?:switch\s+(?:active\s+)?project\s+to|work\s+on\s+project|open\s+project)\s+([a-z0-9._ -]{2,32})$", s, re.I)
    if m_sw:
        return Intent("dev_project", target=m_sw.group(1).strip().lower(), raw_text=raw)
    if re.match(r"^(?:which|what(?:'s| is))\s+(?:my\s+)?active\s+project$", low):
        return Intent("dev_project", target="", raw_text=raw)
    if re.match(r"^(?:open\s+(?:this\s+|the\s+)?error\s+in\s+vs\s*code|jump\s+to\s+(?:this\s+)?error(?:\s+line)?)$", low):
        return Intent("dev_open_error", target="", raw_text=raw)
    # Only route to Git status when the user explicitly asks about Git, commits, branches, diffs, or repo status.
    if re.search(r"\b(?:git|commits?|branch(?:es)?|diffs?|repository|repo\s+status|git\s+status|git\s+log)\b", low):
        hint = "antigravity" if re.search(r"\banti\s*gravity\b", low) else ""
        return Intent("dev_status", target="changes", args={"project_hint": hint}, raw_text=raw)
    return None


def _match_office_ops(text: str) -> Intent | None:
    """Match Office & PDF creation/read/merge commands."""
    s = " ".join((text or "").replace("’", "'").split()).strip(" .!?,।")
    if not s:
        return None
    low = s.lower()

    m_pptx = re.match(
        r"^(?:create|make|build|generate)\s+(?:a\s+)?(?:ppt|pptx|powerpoint|presentation|slides?|deck)(?:\s+(?:on|about|for|titled|called)\s+(.+))?$",
        s,
        re.I,
    ) or re.match(r"^(.+?)\s+(?:ka|ki|par|pe)\s+(?:ppt|presentation|slides?)\s+(?:banao|bana\s+do)$", s, re.I)
    if m_pptx:
        topic = (m_pptx.group(1) or "Presentation").strip(" '\"`")
        return Intent("office_ops", target="pptx", args={"title": topic}, raw_text=s)

    m_docx = re.match(
        r"^(?:create|make|write|generate)\s+(?:a\s+)?(?:word\s+doc(?:ument)?|docx?|document)(?:\s+(?:on|about|for|titled|called)\s+(.+))?$",
        s,
        re.I,
    ) or re.match(r"^(?:(.+?)\s+(?:ka|ki|par|pe)\s+)?(?:word\s+(?:doc(?:ument)?|report|file)|docx?)\s+(?:banao|bana\s+do)$", s, re.I)
    if m_docx:
        topic = (m_docx.group(1) or "Document").strip(" '\"`")
        return Intent("office_ops", target="docx", args={"title": topic}, raw_text=s)

    m_xlsx = re.match(
        r"^(?:create|make|build|generate)\s+(?:an?\s+)?(?:excel(?:\s+(?:sheet|file|workbook|tracker|report))?|xlsx|spreadsheet)(?:\s+(?:on|about|for|titled|called)\s+(.+))?$",
        s,
        re.I,
    ) or re.match(r"^(?:(.+?)\s+(?:ka|ki|par|pe)\s+)?(?:excel(?:\s+(?:sheet|file|workbook|tracker|report))?|xlsx|spreadsheet)\s+(?:banao|bana\s+do)$", s, re.I)
    if m_xlsx:
        topic = (m_xlsx.group(1) or "Report").strip(" '\"`")
        return Intent("office_ops", target="xlsx", args={"title": topic}, raw_text=s)

    m_pr = re.match(r"^(?:read|summarize|extract)\s+(?:the\s+)?pdf\s+(.+)$", s, re.I)
    if m_pr:
        p = m_pr.group(1).strip(" '\"`")
        if p:
            return Intent("office_ops", target="pdf_read", args={"path": p}, raw_text=s)

    m_pm = re.match(r"^merge\s+pdfs?\s+(.+?)\s+(?:and|with|,)\s+(.+)$", low)
    if m_pm:
        a = m_pm.group(1).strip(" '\"`")
        b = m_pm.group(2).strip(" '\"`")
        if a and b:
            return Intent("office_ops", target="pdf_merge", args={"paths": [a, b]}, confirm=True, raw_text=s)
    return None


def _match_news(text: str) -> Intent | None:
    """Match live news requests (English, Hinglish, Hindi/Whisper typos) -> built-in Google News RSS."""
    raw = " ".join((text or "").replace("’", "'").split()).strip(" .!?,।")
    if not raw:
        return None
    low = raw.lower()
    lang = detect_reply_language(raw)

    # Devanagari news variants including Whisper typos (निवज / नूज / न्यूज / न्यूज़ / समाचार / खबर)
    if re.search(r"(?:न्यूज़|न्यूज|निवज|नूज|समाचार|खबर|खबरें|खबरे|ताजा\s+खबर|ताज़ा\s+खबर)", raw):
        if not re.search(r"\b(?:open|chrome|youtube|website|app)\b", low):
            topic = ""
            m_t = re.search(r"(?:के\s+बारे\s+में|पर|की|का|के)\s+(.+?)\s+(?:न्यूज़|न्यूज|निवज|नूज|समाचार|खबर)", raw)
            if m_t:
                cand = m_t.group(1).strip()
                if cand and cand not in {"आज", "ताजा", "ताज़ा", "अभी", "लेटेस्ट", "मुझे", "मेरेको"}:
                    topic = cand
            return Intent("news", target=topic, args={"lang": "hi", "limit": 5}, confirm=False, raw_text=raw)

    # Strip leading polite Hindi/English filler before checking Latin news phrasing.
    s = re.sub(r"^(?:(?:please|tell me|show me|give me|read|what(?:'s| is| are)|mujhe|mereko|zara|bhai)\s+)+", "", low).strip()
    s = re.sub(r"\s+(?:batao|bata do|sunao|dikhao|padho|kya hai|kya chal raha hai|please)$", "", s).strip()

    if re.match(
        r"^(?:(?:the|today(?:'s)?|todays|aaj\s+k[iae]|latest|top|breaking|taja|taaza|current|india(?:'s)?)\s+)*(?:news|headlines|samachar|khabar|khabrein|nooj|newz)(?:\s+(?:today|aaj|now|in\s+hindi|hindi\s+mein|hindi\s+me))?$",
        s,
    ):
        q_lang = "hi" if re.search(r"\b(?:in\s+hindi|hindi\s+mein|hindi\s+me)\b", low) else lang
        return Intent("news", target="", args={"lang": q_lang, "limit": 5}, confirm=False, raw_text=raw)

    m_topic = re.match(
        r"^(?:(?:the|today(?:'s)?|latest|top|breaking|taja|taaza)\s+)*(?:news|headlines|samachar|khabar)\s+(?:on|about|for|of|regarding|par)\s+(.+)$",
        s,
    ) or re.match(r"^([a-z0-9][a-z0-9 '&.\-]{1,40})\s+(?:news|headlines|samachar)$", s)
    if m_topic:
        topic = m_topic.group(1).strip()
        if topic and topic not in {"today", "aaj", "latest", "top", "breaking", "my", "the", "india", "hindi"}:
            return Intent("news", target=topic, args={"lang": lang, "limit": 5}, confirm=False, raw_text=raw)
    return None


def _match_file_ops(text: str) -> Intent | None:
    """Match safe local file/folder organization commands (sort, mkdir, move, copy, rename, trash, undo)."""
    s = " ".join((text or "").replace("’", "'").split()).strip(" .!?")
    if not s:
        return None
    low = s.lower()

    if re.match(
        r"^(?:undo\s+(?:the\s+)?(?:last\s+)?file(?:\s+(?:action|move|sort|change|op))?|"
        r"pichla\s+file\s+(?:action|move)\s+undo\s+karo)$",
        low,
    ):
        return Intent("file_ops", target="undo", confirm=True, raw_text=s)

    m_sort = re.match(
        r"^(?:sort|organize|organise|clean\s+up)\s+(?:my\s+|the\s+)?(downloads?|desktop|documents|docs)$|"
        r"^(downloads?|desktop|documents|docs)\s+(?:sort|organize|organise)\s+(?:karo|kar\s+do)$",
        low,
    )
    if m_sort:
        fld = (m_sort.group(1) or m_sort.group(2) or "downloads").strip().lower()
        return Intent("file_ops", target="sort", args={"folder": fld}, confirm=True, raw_text=s)

    # Named mkdir only (bare "new folder" / "create folder" remains Ctrl+Shift+N Explorer hotkey).
    m_mk = re.match(
        r"^(?:create|make|new)\s+(?:a\s+)?folder\s+(?:called\s+|named\s+)?(.+?)(?:\s+in\s+(downloads?|desktop|documents|docs))?$",
        s,
        re.I,
    ) or re.match(
        r"^(?:downloads?|desktop|documents|docs)\s+(?:me|mein)\s+(.+?)\s+folder\s+(?:banao|bana\s+do)$",
        s,
        re.I,
    )
    if m_mk:
        if " in " in s.lower() and m_mk.lastindex and m_mk.lastindex >= 2:
            name = (m_mk.group(1) or "").strip(" '\"`")
            fld = (m_mk.group(2) or "downloads").strip().lower()
        else:
            name = (m_mk.group(1) or "").strip(" '\"`")
            fld = "downloads"
            m_in = re.match(r"^(downloads?|desktop|documents|docs)\s+(?:me|mein)\s+", s, re.I)
            if m_in:
                fld = m_in.group(1).lower()
        if name and name.lower() not in {"a", "new", "here"}:
            return Intent("file_ops", target="mkdir", args={"name": name, "folder": fld}, raw_text=s)

    m_ren = re.match(r"^rename\s+(?:file\s+|folder\s+)?[\"']?(.+?)[\"']?\s+(?:to|as)\s+[\"']?(.+?)[\"']?$", s, re.I)
    if m_ren:
        src = m_ren.group(1).strip()
        new_name = m_ren.group(2).strip()
        if src and new_name:
            return Intent("file_ops", target="rename", args={"src": src, "name": new_name}, confirm=True, raw_text=s)

    m_mv = re.match(r"^(move|copy)\s+(?:file\s+|folder\s+)?[\"']?(.+?)[\"']?\s+(?:to|into)\s+[\"']?(.+?)[\"']?$", s, re.I)
    if m_mv:
        act = m_mv.group(1).lower()
        src = m_mv.group(2).strip()
        dst = m_mv.group(3).strip()
        if src and dst and not re.search(r"\b(?:mouse|cursor|pointer|recycle\s*bin|trash)\b", f"{src} {dst}", re.I):
            if not (act == "move" and dst.lower() in {"center", "centre", "left", "right", "top", "bottom"}):
                return Intent("file_ops", target=act, args={"src": src, "dst": dst}, confirm=True, raw_text=s)

    m_tr = re.match(
        r"^(?:delete\s+(?:file|folder)|trash(?:\s+file|\s+folder)?|move(?:\s+file|\s+folder)?)\s+[\"']?(.+?)[\"']?(?:\s+to\s+(?:the\s+)?(?:recycle\s*bin|trash))?$",
        s,
        re.I,
    )
    if m_tr and (low.startswith(("delete file ", "delete folder ", "trash ")) or "recycle" in low or low.endswith(" to trash")):
        src = m_tr.group(1).strip()
        if src:
            return Intent("file_ops", target="trash", args={"src": src}, confirm=True, raw_text=s)

    return None


def _match_memory_intent(text: str, memory: MemoryStore) -> Intent | None:
    """Match explicit remember, custom shortcut/macro, recall, or forget commands."""
    s = " ".join((text or "").replace("’", "'").split()).strip(" .!?")
    if not s:
        return None
    low = s.lower()

    if low in {
        "what do you remember",
        "show memory",
        "list memory",
        "my memory",
        "show saved memory",
        "tumhe kya yaad hai",
        "kya kya yaad hai",
        "meri memory dikhao",
    }:
        return Intent("memory", target="list", raw_text=s)

    if re.match(r"^(?:clear|wipe|reset)\s+(?:all\s+)?(?:my\s+)?memory$|^sab\s+memory\s+bhool\s+jao$", low):
        return Intent("memory", target="forget", args={"key": "all"}, confirm=True, raw_text=s)

    m_fgt = re.match(r"^(?:forget|delete\s+memory|remove\s+memory|bhool\s+jao)\s+(?:that\s+)?(?:my\s+)?(.+)$", s, re.I)
    if m_fgt:
        return Intent("memory", target="forget", args={"key": m_fgt.group(1).strip()}, raw_text=s)

    m_mac = re.match(
        r"^(?:(?:save|add|create)\s+)?(?:shortcut|macro)\s+[\"']?(.+?)[\"']?\s*(?:=|->|:|\bmeans\b|\bdoes\b)\s*(.+)$",
        s,
        re.I,
    ) or re.match(
        r"^(?:when|whenever)\s+i\s+say\s+[\"']?(.+?)[\"']?\s*(?:,|\bthen\b|->|:|\brun\b|\bdo\b)\s+(.+)$",
        s,
        re.I,
    )
    if m_mac:
        trig = m_mac.group(1).strip().strip("'\"")
        acts = m_mac.group(2).strip()
        if trig and acts:
            return Intent("memory", target="macro", args={"trigger": trig, "actions": acts}, raw_text=s)

    m_rem = re.match(
        r"^(?:remember(?:\s+that)?|save\s+(?:to|in)\s+memory(?:\s+that)?|yaad\s+rakh(?:na|o)(?:\s+ki)?)\s+(.+?)\s+(?:is|=|:)\s+(.+)$",
        s,
        re.I,
    ) or re.match(
        r"^(?:yaad\s+rakh(?:na|o)(?:\s+ki)?)\s+(?:mera|meri|mere|my)?\s*([a-z0-9 _-]{2,32}?)\s+(.+?)\s+hai$",
        s,
        re.I,
    )
    if m_rem:
        k = m_rem.group(1).strip()
        v = m_rem.group(2).strip()
        if k and v:
            return Intent("memory", target="set", args={"key": k, "value": v}, raw_text=s)

    m_rec_exp = re.match(
        r"^(?:do\s+you\s+remember|recall|from\s+memory|what\s+did\s+i\s+(?:tell|ask)\s+you\s+about)\s+(?:my\s+)?(.+)$",
        s,
        re.I,
    )
    if m_rec_exp:
        return Intent("memory", target="get", args={"key": m_rec_exp.group(1).strip()}, raw_text=s)

    m_rec_my = re.match(
        r"^(?:what(?:'s|\s+is)|tell\s+me)\s+(?:my|the)\s+([a-z0-9 _-]{2,40})$|"
        r"^(?:mera|meri|mere)\s+([a-z0-9 _-]{2,40})\s+kya\s+hai$",
        low,
    )
    if m_rec_my:
        q_key = (m_rec_my.group(1) or m_rec_my.group(2) or "").strip()
        if q_key and q_key not in {"time", "date", "battery", "battery level", "current time", "today date"}:
            if memory.recall_fact(q_key) is not None:
                return Intent("memory", target="get", args={"key": q_key}, raw_text=s)

    return None


_AI_WEB_SITES: dict[str, tuple[str, str]] = {
    "gemini": ("https://gemini.google.com/app", "Google Gemini"),
    "google gemini": ("https://gemini.google.com/app", "Google Gemini"),
    "gemini ai": ("https://gemini.google.com/app", "Google Gemini"),
    "nano banana": ("https://gemini.google.com/app", "Google Gemini (Nano Banana)"),
    "nanobanana": ("https://gemini.google.com/app", "Google Gemini (Nano Banana)"),
    "chatgpt": ("https://chatgpt.com/", "ChatGPT"),
    "chat gpt": ("https://chatgpt.com/", "ChatGPT"),
    "openai chatgpt": ("https://chatgpt.com/", "ChatGPT"),
    "gpt": ("https://chatgpt.com/", "ChatGPT"),
    "claude": ("https://claude.ai/", "Claude"),
    "claude ai": ("https://claude.ai/", "Claude"),
    "perplexity": ("https://www.perplexity.ai/", "Perplexity"),
    "perplexity ai": ("https://www.perplexity.ai/", "Perplexity"),
    "copilot": ("https://copilot.microsoft.com/", "Microsoft Copilot"),
    "grok": ("https://grok.com/", "Grok"),
    "meta ai": ("https://www.meta.ai/", "Meta AI"),
}


def _resolve_ai_site(name: str) -> tuple[str, str, str] | None:
    low = " ".join((name or "").lower().split()).strip(" .!?,")
    if low in _AI_WEB_SITES:
        url, label = _AI_WEB_SITES[low]
        norm_key = "gemini" if "gemini" in low or "nano" in low else ("chatgpt" if "gpt" in low else low)
        return norm_key, url, label
    return None


_AI_PROMPT_SECRET_RE = re.compile(r"\b(?:password|passcode|passphrase|otp|pin|cvv|api[_ -]?key|access[_ -]?token|secret\s+key)\b", re.I)


def _match_ai_web_task(text: str, reply_lang: str = "en") -> list[Intent] | None:
    """Deterministic zero-cost routing for Gemini (Nano Banana), ChatGPT, Claude, Perplexity, and Copilot."""
    s = " ".join((text or "").replace("’", "'").split()).strip(" .!?,;:")
    if not s:
        return None
    s_clean = re.sub(r"^(?:can\s+you|could\s+you|please|plz|kindly|zara|hey\s+aero|aero)\s+", "", s, flags=re.I).strip()
    low = s_clean.lower()
    lang = reply_lang if reply_lang in {"hi", "hinglish", "en"} else "en"

    # 1) Open AI web app by name / alias ("open nano banana", "open chat gpt", "gemini kholo")
    m_open = re.match(rf"^(?:open|launch|start|go\s+to)\s+({_AI_SITE_ALT})$", low) or re.match(rf"^({_AI_SITE_ALT})\s+(?:kholo|open\s+karo|chalu\s+karo)$", low)
    if m_open:
        hit = _resolve_ai_site(m_open.group(1))
        if hit:
            _key, url, label = hit
            return [Intent("open_url", target=url, args={"label": label}, raw_text=s)]

    # 2) Image generation requests on Gemini / Nano Banana / ChatGPT / etc.
    img_patterns = (
        rf"^(?:generate|create|make|draw|banao|bana\s+do)\s+(?:an?\s+)?(?:(.+?)\s+)?(?:images?|pictures?|pics?|photos?|art)\s+(?:on|in|using|with|via|par|pe|se)\s+({_AI_SITE_ALT})$",
        rf"^(?:generate|create|make|draw)\s+(?:an?\s+)?(?:images?|pictures?|pics?|photos?|art)\s+(?:of|for|about)\s+(.+?)\s+(?:on|in|using|with|via|par|pe)\s+({_AI_SITE_ALT})$",
        rf"^use\s+({_AI_SITE_ALT})\s+(?:for|to)\s+(?:generat(?:e|ing)|creat(?:e|ing)|mak(?:e|ing))\s+(?:an?\s+)?(?:(.+?)\s+)?(?:images?|pictures?|pics?|photos?|art)(?:\s+(?:of|for)\s+(.+))?$",
        rf"^({_AI_SITE_ALT})\s+(?:par|pe|me|mein|se)\s+(?:(.+?)\s+)?(?:ki\s+|ka\s+)?(?:images?|pictures?|pics?|photos?)\s+(?:banao|bana\s+do|generate\s+karo|create\s+karo)$",
    )
    site_raw = ""
    subj_raw = ""
    matched_img = False
    for idx, pat in enumerate(img_patterns):
        m = re.match(pat, s_clean, re.I)
        if not m:
            continue
        matched_img = True
        if idx in (0, 1):
            subj_raw, site_raw = m.group(1) or "", m.group(2) or ""
        elif idx == 2:
            site_raw = m.group(1) or ""
            subj_raw = m.group(3) or m.group(2) or ""
        else:
            site_raw, subj_raw = m.group(1) or "", m.group(2) or ""
        break
    # Handle generic "generate image on <site>" (order check already captures empty group 1)
    if matched_img:
        hit = _resolve_ai_site(site_raw)
        if hit:
            norm_key, url, label = hit
            subject = _clean_image_subject(subj_raw)
            if not subject or subject.lower() in {"a", "an", "the", "image", "picture", "pic", "photo", "for", "to"}:
                q_map = {
                    "hi": f"{label} पर किस चीज़ की इमेज बनानी है?",
                    "hinglish": f"{label} par kis cheez ki image banani hai?",
                    "en": f"What should the image on {label} show?",
                }
                return [Intent("ask_user", target=q_map[lang], args={"slot": "image_prompt", "original_text": f"generate image on {norm_key}"}, raw_text=s)]
            prompt_txt = f"Generate an image of {subject}"
            if _SPOKEN_SECRET_RE.search(prompt_txt) or _AI_PROMPT_SECRET_RE.search(prompt_txt):
                return [Intent("answer", target="For your safety, I never send passwords, PINs, or OTPs to external AI websites.", raw_text=redact_spoken_secrets(s))]
            return [Intent("open_url", target=url, args={"label": label, "copy_prompt": prompt_txt, "web_ai_prompt": prompt_txt}, raw_text=s)]

    # 3) Ask / prompt / general generate-on AI website ("ask chatgpt <q>", "generate logo on google gemini", "gemini par resume banao")
    m_gen = re.match(
        rf"^(generate|create|make|design|write|draft|explain)\s+(.+?)\s+(?:on|in|using|with|via)\s+({_AI_SITE_ALT})$",
        s_clean,
        re.I,
    ) or re.match(
        rf"^({_AI_SITE_ALT})\s+(?:par|pe|me|mein|se)\s+(.+?)\s+(banao|bana\s+do|likho|likhwao|generate\s+karo|create\s+karo)$",
        s_clean,
        re.I,
    )
    if m_gen:
        from .site_search import normalize_web_ai_prompt

        if re.match(rf"^(?:{_AI_SITE_ALT})\b", s_clean, re.I):
            site_raw, task_raw, verb_raw = m_gen.group(1), m_gen.group(2), m_gen.group(3)
        else:
            verb_raw, task_raw, site_raw = m_gen.group(1), m_gen.group(2), m_gen.group(3)
        hit = _resolve_ai_site(site_raw)
        if hit and task_raw.strip():
            _norm_key, url, label = hit
            prompt_txt = normalize_web_ai_prompt(task_raw, verb=verb_raw)
            if _SPOKEN_SECRET_RE.search(prompt_txt) or _AI_PROMPT_SECRET_RE.search(prompt_txt):
                return [Intent("answer", target="For your safety, I never send passwords, PINs, or OTPs to external AI websites.", raw_text=redact_spoken_secrets(s))]
            return [Intent("open_url", target=url, args={"label": label, "copy_prompt": prompt_txt, "web_ai_prompt": prompt_txt}, raw_text=s)]

    m_ask = re.match(rf"^(?:ask|query|prompt)\s+({_AI_SITE_ALT})\s+(.+)$", s_clean, re.I) or re.match(
        rf"^({_AI_SITE_ALT})\s+(?:par|pe|se)\s+(?:pucho|poocho|search\s+karo)\s+(.+)$",
        s_clean,
        re.I,
    )
    if not m_ask:
        m_ask = re.match(r"^(perplexity)\s+search\s+(.+)$", s_clean, re.I)
    if m_ask:
        hit = _resolve_ai_site(m_ask.group(1))
        q = (m_ask.group(2) or "").strip(" .!?,")
        if hit and q:
            if _SPOKEN_SECRET_RE.search(q) or _AI_PROMPT_SECRET_RE.search(q):
                return [Intent("answer", target="For your safety, I never send passwords, PINs, or OTPs to external AI websites.", raw_text=redact_spoken_secrets(s))]
            norm_key, url, label = hit
            if norm_key == "perplexity":
                return [Intent("open_url", target=f"https://www.perplexity.ai/search?q={quote_plus(q)}", args={"label": f"Perplexity: {q[:28]}"}, raw_text=s)]
            return [Intent("open_url", target=url, args={"label": label, "copy_prompt": q, "web_ai_prompt": q}, raw_text=s)]

    return None


_LOCAL_SS_NEGATE_RE = re.compile(
    r"(?:\b(?:send|share|upload|bhej\w*)\s+(?:mat|nahi|nahin|na|no|not)(?:\s+(?:karna|karo|kar))?\b|"
    r"\b(?:mat|nahi|nahin)\s+(?:karna|karo|bhej\w*|send|share|upload)\b|"
    r"\b(?:don'?t|do\s+not|no|without)\s+(?:send|share|sharing|upload|uploading|email|whatsapp)\b|"
    r"\b(?:kahi|kahin)\s+(?:nahi|mat)\b|"
    r"\b(?:save|store|rakh\w*)\s+local(?:ly)?\b|\blocal(?:ly)?\s+(?:save|rakh\w*)\b|"
    r"\b(?:bas|sirf|only|just)\s+(?:a\s+|ek\s+)?(?:screenshot|screen\s+shot|ss|capture)\b|"
    r"(?:नहीं\s*(?:करना|भेजना|शेयर)|मत\s*(?:भेज|कर|शेयर)|कहीं\s*नहीं|(?:बस|सिर्फ)\s*(?:स्क्रीन|स्क्रीम|सक्रीन|सक्रिम)\s*(?:शॉट|सोट|सॉट)|लोकल(?:ली)?\s*सेव))",
    re.I,
)
_LOCAL_SS_MENTION_RE = re.compile(
    r"(?:\b(?:screenshot|screen\s*shot|screnshot|screen\s*sot|skreem\s*sot|skreenshop|ss)\b|(?:स्क्रीन|स्क्रीम|स्क्रिम|सक्रीन|सक्रिम)\s*(?:शॉट|सोट|सॉट|शॉप)|\bcurrent\s+screen\s+capture\b|\bcapture\s+(?:the\s+|my\s+|this\s+)?(?:current\s+)?screen\b)",
    re.I,
)
_LOCAL_SS_VERB_RE = re.compile(
    r"(?:\b(?:take|grab|capture|save|snap|lo|le\s*lo|lelo|lena|leni|le\s*lena|le\s*lay\w*|lelay\w*|karo|kar\s+do|kheench\w*|nikal\w*)\b|"
    r"(?:ले\s*लो|लेलो|लो|लेना|लेनी|खींच\w*|कैप्चर|सेव))",
    re.I,
)
_LOCAL_SS_POS_DEST_RE = re.compile(
    r"\b(?:whatsapp|email|gmail|mail|telegram|slack|discord|teams|chatgpt|gemini|claude)\b",
    re.I,
)
_LOCAL_SS_POS_SEND_RE = re.compile(
    r"\b(?:send|share|upload|bhejo|bhej\s+do|dalo|daal\s+do|forward)\b",
    re.I,
)


def _is_local_screenshot_negation(text: str) -> bool:
    raw = (text or "").strip()
    if not raw:
        return False
    norm = normalize_spoken(raw, romanize_unknown=True)
    return bool(_LOCAL_SS_NEGATE_RE.search(raw) or _LOCAL_SS_NEGATE_RE.search(norm))


def _match_local_screenshot(
    text: str,
    *,
    reply_lang: str = "en",
    allow_bare_local: bool = False,
) -> Intent | None:
    """Match local-only current-screen capture (never sends, shares, or uploads externally)."""
    raw = (text or "").strip()
    if not raw:
        return None
    norm = normalize_spoken(raw, romanize_unknown=True)
    low = re.sub(r"\s+", " ", norm.lower()).strip(" .!?,।")
    negated = _is_local_screenshot_negation(raw)

    if allow_bare_local and re.fullmatch(
        r"(?:save\s+locally|save\s+local|locally\s+save|local\s+save|send\s+mat\s+karna|share\s+mat\s+karna|don'?t\s+send|nahi\s+bhejna|nahi\s+karna)",
        low,
    ):
        return Intent(
            "take_screenshot",
            target="local",
            args={"destination": "local", "share": False, "upload": False, "send_external": False},
            confirm=False,
            raw_text=raw,
        )

    has_ss = bool(_LOCAL_SS_MENTION_RE.search(raw) or _LOCAL_SS_MENTION_RE.search(low))
    if not has_ss:
        return None
    # Never hijack explicit find/open saved screenshots queries.
    if re.search(r"\b(?:latest|last|recent|find|search|dikhao|kholo|open\s+(?:the\s+|my\s+)?(?:latest|last|saved)?)\b", low) and not negated:
        if re.search(r"\b(?:latest|last|recent|saved|purana|purani|find|folder|screenshots)\b", low):
            return None
    has_verb = bool(_LOCAL_SS_VERB_RE.search(raw) or _LOCAL_SS_VERB_RE.search(low))
    if not has_verb and not negated:
        return None
    # Preserve explicit outbound send/share requests UNLESS negated (e.g. "send mat karna", "nahi karna").
    if not negated and (_LOCAL_SS_POS_DEST_RE.search(low) or _LOCAL_SS_POS_SEND_RE.search(low)):
        return None
    return Intent(
        "take_screenshot",
        target="local",
        args={"destination": "local", "share": False, "upload": False, "send_external": False},
        confirm=False,
        raw_text=raw,
    )


def _match_screenshot_to_ai(
    text: str,
    *,
    last_ai_site: str = "",
    last_app: str = "",
    reply_lang: str = "en",
) -> Intent | None:
    """Match 'take screenshot and send/share to ChatGPT/Gemini/Claude/Antigravity' (always confirm=True)."""
    raw = (text or "").strip()
    if not raw:
        return None
    norm = normalize_spoken(raw, romanize_unknown=True)
    low = re.sub(r"\s+", " ", norm.lower()).strip(" .!?,।")
    if not re.search(r"\b(?:screenshot|screen\s+shot|ss)\b", low):
        return None
    if not re.search(r"\b(?:send|sent|share|upload|attach|bhejo|bhej\s+do|dalo|daal\s+do|dikhao|de\s+do)\b", low):
        return None
    # Leave WhatsApp/email/team-chat sends to their dedicated outbound messaging flows.
    if re.search(r"\b(?:whatsapp|email|gmail|mail|telegram|slack|discord|teams)\b", low):
        return None

    reuse_last = bool(re.search(r"\b(?:this|that|last|saved|ye|yeh|iska|us)\s+screenshot\b|\bthis\s+draft\b|\bthe\s+screenshot\b", low))

    # Recognize local Antigravity IDE handoff (kept separate from _AI_WEB_SITES).
    if re.search(r"\banti[\s-]*gravit(?:y|a)(?:\s+ide)?\b|अंटी\s*ग्रेविटी|एंटी\s*ग्रेविटी", low) or (
        "this draft" in low and "antigravity" in (last_app or "").lower()
    ):
        return Intent(
            "screenshot_to_ai",
            target="antigravity",
            args={"label": "Antigravity IDE", "source": "screenshot", "reuse_last": reuse_last},
            confirm=True,
            raw_text=raw,
        )

    # Prefer an explicit AI site mentioned in the utterance.
    site_key = ""
    for cand in sorted(_AI_WEB_SITES.keys(), key=len, reverse=True):
        if re.search(rf"\b{re.escape(cand)}\b", low):
            hit = _resolve_ai_site(cand)
            if hit is not None:
                site_key = hit[0]
                break
    # Allow pronoun binding ('usko', 'isko', 'it') only when a fresh AI tab context exists.
    if not site_key and last_ai_site and re.search(r"\b(?:usko|isko|use|ise|ussi|usi|it|there)\b", low):
        hit = _resolve_ai_site(last_ai_site)
        if hit is not None:
            site_key = hit[0]
    if not site_key:
        return None
    hit_final = _resolve_ai_site(site_key)
    if hit_final is None:
        return None
    norm_key, url, label = hit_final
    return Intent(
        "screenshot_to_ai",
        target=norm_key,
        args={"url": url, "label": label, "source": "screenshot", "reuse_last": reuse_last},
        confirm=True,
        raw_text=raw,
    )


def _match_clipped_fragment(
    text: str,
    *,
    active_title: str = "",
    reply_lang: str = "en",
) -> Intent | None:
    """Catch obvious 1-2 word clipped STT fragments (e.g. 'in karo') without wasting an LLM call."""
    norm = normalize_spoken(text or "").strip(" .!?,।")
    low = norm.lower()
    if not re.fullmatch(r"(?:in|on|out|to|for)\s+(?:karo|kar\s+do|do)", low):
        return None
    lang = reply_lang if reply_lang in {"hi", "hinglish", "en"} else "en"
    t_low = (active_title or "").lower()
    on_browser = any(k in t_low for k in ("chrome", "edge", "brave", "firefox", "google search", "chatgpt", "sign in", "login"))
    if on_browser:
        msg = {
            "hi": "क्या लॉगिन/साइन इन करना था, या कुछ और खोलना था?",
            "hinglish": "Login ya sign in karna tha, ya kuch aur?",
            "en": "Did you mean sign in / login, or something else?",
        }[lang]
    else:
        msg = {
            "hi": "आवाज़ कट गई थी — कृपया पूरी कमांड दोबारा बोलें।",
            "hinglish": "Awaaz kat gayi thi — please poori command dobara bolo.",
            "en": "The start got cut off — please repeat the full command.",
        }[lang]
    return Intent("ask_user", target=msg, args={"slot": "detail", "original_text": (text or "").strip()}, raw_text=(text or "").strip())


def _match_recording_task(self_router: Any, text: str) -> list[Intent] | None:
    """Deterministic zero-cost Windows 11 Camera (video/photo) and Xbox Game Bar screen-recording routes."""
    s = " ".join((text or "").replace("’", "'").split()).strip(" .!?,;:")
    if not s:
        return None
    s_clean = re.sub(r"^(?:can\s+you|could\s+you|please|plz|kindly|zara|hey\s+aero|aero)\s+", "", s, flags=re.I).strip()
    low = s_clean.lower()

    # Stop screen recording (never needs confirm).
    if re.match(r"^(?:stop|end|cancel)\s+screen\s+record(?:ing)?$|^screen\s+record(?:ing)?\s+(?:band|stop|rok)\s*(?:karo|kar\s+do)?$", low):
        return [Intent("hotkey", target="cmd+option+r", confirm=False, raw_text=s)]

    # Start screen recording via Xbox Game Bar (Win+Alt+R, privacy confirm=True).
    if re.match(r"^(?:start\s+screen\s+record(?:ing)?|record\s+(?:my\s+|the\s+)?screen|screen\s+record(?:ing)?(?:\s+(?:karo|kar\s+do|shuru\s+karo|start\s+karo))?)$", low):
        return [Intent("hotkey", target="cmd+option+r", confirm=True, raw_text=s)]

    def _camera_open_intent() -> Intent:
        entry = self_router.app_index.resolve_app("camera")
        if entry is not None:
            return Intent(
                "open_app",
                target=entry.name,
                args={"launch_target": entry.launch_target, "source": entry.source},
                raw_text=s,
            )
        return Intent(
            "open_app",
            target="Camera",
            args={"launch_target": "microsoft.windows.camera:", "source": "builtin"},
            raw_text=s,
        )

    # Start camera video recording (opens Camera, switches to video mode, asks Yes/No confirm before recording!).
    if re.match(
        r"^(?:(?:start|begin)\s+(?:a\s+)?(?:video|camera)\s+record(?:ing)?|record\s+(?:a\s+)?video|shoot\s+(?:a\s+)?video|"
        r"video\s+(?:record|shoot|recording)(?:\s+(?:karo|kar\s+do|karni\s+hai|karna\s+hai|shuru\s+karo|start\s+karo))?)$",
        low,
    ):
        return [
            _camera_open_intent(),
            Intent("wait_ms", args={"ms": 1200}, raw_text=s),
            Intent("click_target", target="Switch to video mode", args={"button": "left", "count": 1}, raw_text=s),
            Intent("click_target", target="Take video", args={"button": "left", "count": 1}, confirm=True, raw_text=s),
        ]

    # Photo / selfie (opens Camera ready to shoot, never triggers shutter silently).
    if re.match(r"^(?:take|click|capture)\s+(?:a\s+)?(?:photo|picture|pic|selfie)$|^(?:photo|pic|selfie)\s+(?:khicho|kheecho|lo|le\s+lo|lena\s+hai)$", low):
        return [_camera_open_intent()]

    return None


_JOB_PORTAL_URLS: dict[str, tuple[str, str]] = {
    "linkedin": ("https://www.linkedin.com/jobs/", "LinkedIn"),
    "naukri": ("https://www.naukri.com/", "Naukri"),
    "indeed": ("https://in.indeed.com/", "Indeed"),
}

_GREETING_ACK_RE = re.compile(
    r"^(?:hi+|hlo+|hy|hey|hello+|halo|hallo|helo|namaste|namaskar|नमस्ते|नमस्कार|हैलो|हेलो|हाय|हे)(?:\s+(?:aero|aro|arrow))?$",
    re.I,
)


def _match_reply_lang_pref(text: str) -> Intent | None:
    """Match explicit requests like 'Mujhe Hindi mein jawab do' or 'Reply in English'."""
    s = " ".join((text or "").replace("’", "'").split()).strip(" .!?,।")
    if not s:
        return None
    low = s.lower()
    m = re.match(
        r"^(?:(?:mujhe|please|plz)\s+)?(hindi|hinglish|english|angrezi)\s+(?:mein|me)\s+"
        r"(?:jawab|reply|baat|answer|bolo|batao)(?:\s+(?:do|karo|dena|karna|dijiye))?$",
        low,
    ) or re.match(
        r"^(?:please\s+)?(?:reply|speak|answer|talk|respond)(?:\s+to\s+me)?\s+in\s+(hindi|hinglish|english)$",
        low,
    )
    if not m:
        return None
    raw_l = m.group(1)
    code = "hi" if raw_l == "hindi" else ("en" if raw_l in {"english", "angrezi"} else raw_l)
    msg_map = {
        "hi": "ठीक है, अब मैं हिंदी में जवाब दूँगा।",
        "hinglish": "Theek hai, ab main Hinglish mein jawab doonga.",
        "en": "Okay, I will reply in English.",
    }
    return Intent("answer", target=msg_map[code], args={"set_reply_lang": code}, raw_text=s)


def _match_compound_control_priority(parts: list[str], raw_text: str) -> list[Intent] | None:
    """Ensure explicit sleep/exit controls win cleanly over mixed incomplete clauses."""
    if len(parts) < 2:
        return None
    for part in parts:
        p = " ".join((part or "").split()).strip(" .!?,।")
        if not p:
            continue
        low_p = p.lower()
        if _SLEEP_VOICE_RE.match(p) and low_p not in {"stop listening"} and "band" not in low_p and "rok" not in low_p:
            return [Intent("control", target="sleep_voice", raw_text=raw_text)]
        if _EXIT_VOICE_RE.match(p):
            return [Intent("control", target="exit_voice", raw_text=raw_text)]
    return None


def _match_greeting_or_job_portal(text: str, reply_lang: str = "en") -> list[Intent] | None:
    """Handle phonetic greetings ('halo'/'hello') and standalone/role-less job portal requests."""
    s = " ".join((text or "").replace("’", "'").split()).strip(" .!?,।;:")
    if not s:
        return None
    s_clean = re.sub(r"^(?:can\s+you|could\s+you|please|plz|kindly|zara|hey\s+aero|aero)\s+", "", s, flags=re.I).strip()
    low = s_clean.lower()
    lang = reply_lang if reply_lang in {"hi", "hinglish", "en"} else "en"

    if _GREETING_ACK_RE.match(low):
        from .user_config import greeting_reply

        return [Intent("answer", target=greeting_reply(lang), raw_text=s)]

    # Standalone / repeated open LinkedIn / Naukri / Indeed (handles Devanagari-normalized 'aap phir from linkedin kholo').
    s_nav = re.sub(r"^(?:(?:aap|tum|bhai|yaar|zara|please|plz)\s+)+", "", low).strip()
    m_open = (
        re.match(r"^(?:re-?open|open|launch|start|go\s+to)\s+(linkedin|naukri|indeed)(?:\s+again)?$", s_nav)
        or re.match(r"^(?:(?:phir\s+(?:se|from)|dobara|wapas|again)\s+)?(linkedin|naukri|indeed)\s+(?:kholo|khol\s+do|open(?:\s+karo|\s+kar\s+do)?|chalu\s+karo)$", s_nav)
    )
    if m_open:
        plat = m_open.group(1)
        url, label = _JOB_PORTAL_URLS[plat]
        return [Intent("open_url", target=url, args={"label": label}, raw_text=s)]

    # Incomplete / role-less job search ("open LinkedIn and find jobs for me", "find jobs in LinkedIn, my LinkedIn profile").
    low_job = re.sub(r"[, ]+\bmy\s+(?:linkedin|naukri|indeed)\s+profile\b$", "", low).strip(" ,.")
    if re.match(
        r"^(?:(?:open|go\s+to)\s+(?:linkedin|naukri|indeed)\s+(?:and|aur|then)\s+)?"
        r"(?:find|search(?:\s+for)?|look\s+for|show|dhundho|dhoondho)?\s*"
        r"(?:a\s+|some\s+|good\s+|new\s+)?(?:jobs?|openings?|internships?|roles?)"
        r"(?:\s+(?:for\s+me|mere\s+liye|(?:on|in)\s+(?:linkedin|naukri|indeed)|(?:in|at)\s+[a-z ]{2,24}|par|pe|dhundho|dhoondho|search\s+karo|batao|dikhao|nikalo))*$",
        low_job,
    ) or re.match(
        r"^(?:linkedin|naukri|indeed)\s+(?:par|pe|mein|me)\s+(?:jobs?|openings?|internships?)(?:\s+(?:dhundho|dhoondho|search\s+karo|batao|dikhao|find\s+karo))?$",
        low_job,
    ):
        plats = [p for p in ("linkedin", "naukri", "indeed") if p in low] or ["linkedin"]
        plat_lbl = "/".join(p.title() for p in plats)
        q_map = {
            "hi": f"{plat_lbl} पर किस रोल और शहर की जॉब ढूँढूँ?",
            "hinglish": f"{plat_lbl} par kis role aur city ki jobs dhoondhun?",
            "en": f"Which job role and city should I search on {plat_lbl}?",
        }
        return [
            Intent(
                "ask_user",
                target=q_map[lang],
                args={"slot": "job_role", "original_text": f"find jobs on {','.join(plats)}"},
                raw_text=s,
            )
        ]
    return None
