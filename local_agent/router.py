"""Intent Router worker: fast rule/fuzzy classifier with compound step splitting."""

from __future__ import annotations

import ast
import json
import operator
import re
import unicodedata
import urllib.request
from collections import deque
from pathlib import Path
from urllib.parse import quote_plus

from aero_core.act.keys import parse_combo

from .app_index import AppIndex
from .brain import AeroBrain
from .context_state import ConversationContext
from .hinglish import apply_jiwa_phrase_aliases
from .intent_schema import (
    ALLOWED_LLM_TOOLS as _CANONICAL_ALLOWED_LLM_TOOLS,
    EXECUTABLE_LEGACY_KINDS as _CANONICAL_EXECUTABLE_KINDS,
    READONLY_PRE_CLARIFY_KINDS as _CANONICAL_READONLY_PRE_CLARIFY,
    CanonicalRoute,
    ClarificationRequest,
    RoutingEnvelope,
    canonical_from_intent,
)
from .memory import MemoryStore
from .models import Intent
from .multilingual_aliases import (
    GENERAL_HINDI_MAP_NFC as _HINDI_WORD_MAP,
    WAKE_HINDI_MAP_NFC as _WAKE_HINDI_WORD_MAP,
)
from .screen_find import get_foreground_title, get_screen_context, read_screen_text

_POLITE_PREFIX = re.compile(
    r"^(?:please\s+|(?:hey|hi|hello)\s+aero[,\s]+|aero[,\s]+(?!band\s+(?:karo?|kar\s+do)\b|exit\b|quit\b|close\b|stop\b)|jarvis[,\s]+|"
    r"ok(?:ay)?[,\s]+|alright[,\s]+|well[,\s]+|and\s+(?:now|then)[,\s]+|so\s+now[,\s]+|now[,\s]+|accha[,\s]+|achha[,\s]+|"
    r"can you\s+|could you\s+|would you\s+|will you\s+|just\s+|kindly\s+|"
    r"zara\s+|kripya\s+|bhai\s+|yaar\s+|ek\s+kaam\s+karo[,\s]+)+",
    re.I,
)
_TRAILING_PLEASE = re.compile(r"\s+(?:please|now)[.!?,]*$", re.I)
_WHISPER_TAG_ONLY = re.compile(r"^\s*(?:\[[^\]]+\]|\([^)]+\)|\*[^*]+\*|[♪♫\s.,!?;:\-–—]+)\s*$")
_DEVANAGARI_WORD_RE = re.compile(r"[\u0900-\u097f]+")
_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९।", "0123456789.")


_STRONG_HINGLISH_RE = re.compile(
    r"\b(?:karo|kholo|bhejo|samjhao|padho|batao|likho|chalao|kitna|kitni|kaise|kyun|kya|"
    r"nahi|haan|mujhe|mera|meri|mere|band|awaz|dikhao|banao|dilana|mein|hain|sakte|aap|tum|chahiye)\b",
    re.I,
)
_WEAK_HINGLISH_RE = re.compile(
    r"\b(?:bhai|yaar|kar|khol|bhej|chala|hai|ko|ka|ki|ke|se|par|pe|rakh|jao|baad)\b",
    re.I,
)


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


def _is_devanagari_char(ch: str) -> bool:
    return "\u0900" <= ch <= "\u097f"


def hindi_to_hinglish(text: str, *, wake_mode: bool = False) -> str:
    """Convert Devanagari digits and recognized Hindi command/app words into conservative Hinglish tokens.

    `wake_mode=True` enables wake-phrase-only phonetic overrides ('मैं'->'i am', 'हूँ'->'here')
    strictly inside `match_wake_phrase()`.
    """
    if not text:
        return ""
    s = unicodedata.normalize("NFC", text.translate(_DEVANAGARI_DIGITS))
    if not _DEVANAGARI_WORD_RE.search(s):
        return s
    wmap = _WAKE_HINDI_WORD_MAP if wake_mode else _HINDI_WORD_MAP

    def _repl(match: re.Match[str]) -> str:
        word = match.group(0)
        return wmap.get(word, word)

    return _DEVANAGARI_WORD_RE.sub(_repl, s)

# Short Whisper silence hallucinations should not trigger unintended UI clicks.
_NOISE_HALLUCINATIONS = {
    "thank you",
    "thank you very much",
    "thank you so much",
    "thanks",
    "thanks a lot",
    "thanks very much",
    "thank you for your time",
    "thanks for watching",
    "thank you for watching",
    "you're welcome",
    "you",
    "you know",
    "i see",
    "bye",
    "bye bye",
    "bye-bye",
    "goodbye",
    "see you",
    "see you next time",
    "subscribe",
    "like and subscribe",
    "ok",
    "okay",
    "all right",
    "alright",
    "yeah",
    "yep",
    "yup",
    "uh-huh",
    "uh huh",
    "hmm",
    "mm",
    "mmm",
    "mhm",
    "uh",
    "uhh",
    "um",
    "umm",
    "ah",
    "eh",
    "huh",
    "shh",
    "gracias",
    "merci",
    "danke",
    "ben",
    "subtitles by",
    "blank_audio",
    "silence",
    "music",
    "applause",
    "laughter",
    "inaudible",
    "foreign",
}

_VOWELS = frozenset("aeiouy")
_KNOWN_SHORT_ACRONYMS = frozenset(
    {
        "wt",
        "cmd",
        "vlc",
        "ms",
        "vs",
        "pc",
        "tv",
        "pdf",
        "obs",
        "ctrl",
        "esc",
        "alt",
        "fn",
        "xy",
        "ok",
        "id",
        "os",
        "ui",
        "ai",
        "3d",
        "7z",
    }
)
_FILLER_NOISE_PHRASES = frozenset(
    {
        "uh huh",
        "mm hmm",
        "la la",
        "la la la",
        "blah",
        "blah blah",
        "ha ha",
        "haha",
        "hehe",
        "pff",
        "pfft",
        "brr",
        "brrr",
        "grr",
        "grrr",
        "tss",
        "psst",
        "hmph",
        "oh",
        "eh",
        "ah",
        "uh",
        "um",
        "yeah",
        "yea",
        "yep",
        "nope",
        "yes",
        "no",
        "well",
        "so",
        "the",
        "and",
        "it",
        "is",
        "in",
        "on",
        "at",
        "to",
        "for",
        "of",
        "hey",
        "hi",
        "right",
        "wait",
        "what",
        "who",
        "why",
        "how",
    }
)

_WORD_NUMS: dict[str, int] = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}

_PLACEHOLDER_CONTACTS = frozenset(
    {
        "contact",
        "someone",
        "somebody",
        "person",
        "friend",
        "user",
        "recipient",
        "name",
        "open",
        "close",
        "quit",
        "stop",
        "start",
        "launch",
        "kholo",
        "band",
        "chalu",
        "par",
        "pe",
        "app",
        "to",
        "for",
        "across",
    }
)

_STEP_VERBS = (
    r"open|reopen|restart|relaunch|launch|start|close|quit|switch|focus|type|write|likho|search|youtube|google|"
    r"find|prepare|draft|create|read|summarize|summarise|explain|inspect|fix|generate|show|list|"
    r"press|play|go\s+to|scroll|volume|brightness|mute|unmute|click|(?:double|right)[\s-]+click|"
    r"check|set|adjust|fill|enter|remind|schedule|wait|pause|resume|next|prev|previous|"
    r"send|message|msg|whatsapp|email|mail"
)
_VERB_COMMA = re.compile(
    rf"\b(open|launch|start|close|quit|play|pause|type|write|likho|message|whatsapp|email)\s*,(?!\s*(?:{_STEP_VERBS})\b)\s*",
    re.I,
)
_HINGLISH_KARKE_SPLIT_RE = re.compile(
    r"\b(khol|open|launch|start|chala|band|likh|type|click|press|search|ja|dekh)\s*"
    r"(?:kar(?:\s*ke)?|ke)(?:\s+ke\s+baad)?\b"
    r"(?!\s*(?:do|de|dena|diya|lo|le|lena|raha|rahi|rahe)\b)(?=\s+\S)",
    re.I,
)
_CHAIN_SPLIT_RE = re.compile(
    rf"\s*(?:;\s*|\s*,\s*then\s+|\s+(?:then|aur|phir|uske\s+baad)\s+|"
    rf"\s*(?:,\s*)?and\s+(?=(?:{_STEP_VERBS}|(?:linkedin|naukri|indeed)\s+(?:par|pe|mein|me))\b)|"
    rf"\s*,\s+(?=(?:{_STEP_VERBS})\b))",
    re.I,
)

_EXIT_VOICE_RE = re.compile(
    r"^(?:exit|egj[iu]t|egz[iu]t|ek\s*j[iu]t|quit|close|stop)\s+(?:voice|listening|aero|arrow|airo|agent)$|"
    r"^(?:aero|arrow|airo)\s+(?:exit|quit|close|stop|band\s+karo?|band\s+kar\s+do)$|"
    r"^stop listening$|^(?:voice|listening|sunna)\s+(?:band\s+karo|band\s+kar\s+do|rok\s+do)$",
    re.I,
)

_SLEEP_VOICE_RE = re.compile(
    r"^(?:(?:go\s+(?:back\s+)?to\s+|goto\s+)?sleep(?:\s+(?:aero|voice|mode|now))?|"
    r"sleep\s+(?:aero|voice|mode|now)|"
    r"(?:go\s+(?:to\s+)?|enter\s+)?stand\s*by(?:\s+mode)?|"
    r"so\s+jao|sleep\s+karo|standby\s+karo|"
    r"stop\s+listening|(?:voice|listening|sunna)\s+(?:band\s+karo|band\s+kar\s+do|rok\s+do))$",
    re.I,
)

_WAKE_PHRASE_RE = re.compile(
    r"^\s*(?:"
    r"(?:hey|hi|hello|ok|okay|yo|listen|please|suno)[,\s.!?;:-]+"
    r"(?:aero|arrow|airo|ayro|airoo|aro|era|ero|eros|hi\s*ro|iro)\b"
    r"|aero[,\s.!?;:-]+(?!(?:band|close|stop|exit|quit|sleep|off|shutdown|restart|ruko|bas|chup)\b)(?=\S)"
    r")(?:[,\s.!?;:-]*(?:please|now)\b)?[,\s.!?;:-]*(.*)$",
    re.I,
)

_VISION_COMMAND_RE = re.compile(
    r"^(?:"
    r"vision(?:\s+task)?[:,\s]+\S|"
    r"screen[:,\s]+\S|"
    r"drag\s+\S|"
    r"hover\s+\S|"
    r"look\s+at\s+\S|"
    r"find\s+.+?\s+on\s+(?:(?:the|my)\s+)?screen\b"
    r")",
    re.I,
)

_HOTKEY_MAP: list[tuple[re.Pattern[str], str, bool]] = [
    (re.compile(r"^(?:next|switch)\s+tab$", re.I), "control+tab", False),
    (re.compile(r"^(?:prev|previous)\s+tab$", re.I), "control+shift+tab", False),
    (re.compile(r"^(?:open\s+)?(?:a\s+)?new\s+tab$", re.I), "control+t", False),
    (re.compile(r"^close\s+(?:(?:this|the|current|active)\s+)*tab$", re.I), "control+w", False),
    (re.compile(r"^reopen\s+(?:closed\s+|last\s+)?tab$", re.I), "control+shift+t", False),
    (re.compile(r"^(?:open\s+)?(?:a\s+)?new\s+window$", re.I), "control+n", False),
    (re.compile(r"^(?:open\s+)?(?:new\s+)?incognito(?:\s+window)?$", re.I), "control+shift+n", False),
    (re.compile(r"^(?:open\s+)?(?:browser\s+)downloads$", re.I), "control+j", False),
    (re.compile(r"^(?:open\s+)?history$", re.I), "control+h", False),
    (re.compile(r"^(?:focus\s+)?address\s+bar$", re.I), "control+l", False),
    (re.compile(r"^(?:fullscreen|full\s+screen|exit\s+fullscreen)$", re.I), "f11", False),
    (re.compile(r"^(?:reload|refresh)(?:\s+(?:the|this)\s+page)?$", re.I), "control+r", False),
    (re.compile(r"^go\s+back$", re.I), "option+left", False),
    (re.compile(r"^go\s+forward$", re.I), "option+right", False),
    (re.compile(r"^zoom\s+in$", re.I), "control+=", False),
    (re.compile(r"^zoom\s+out$", re.I), "control+-", False),
    (re.compile(r"^reset\s+zoom$", re.I), "control+0", False),
    (re.compile(r"^(?:select\s+all)$", re.I), "control+a", False),
    (re.compile(r"^(?:copy|copy\s+that)$", re.I), "control+c", False),
    (re.compile(r"^(?:paste|paste\s+it|paste\s+that)$", re.I), "control+v", False),
    (re.compile(r"^(?:cut)$", re.I), "control+x", False),
    (re.compile(r"^(?:undo)$", re.I), "control+z", False),
    (re.compile(r"^(?:redo)$", re.I), "control+y", False),
    (re.compile(r"^(?:save|save\s+file)$", re.I), "control+s", False),
    (re.compile(r"^(?:find|search\s+page)$", re.I), "control+f", False),
    (re.compile(r"^(?:switch|change)\s+(?:window|app)$", re.I), "option+tab", False),
    (re.compile(r"^(?:prev|previous)\s+(?:window|app)$", re.I), "option+shift+tab", False),
    (re.compile(r"^(?:task\s+view|show\s+all\s+windows|all\s+windows)$", re.I), "cmd+tab", False),
    (re.compile(r"^(?:minimize|minimise)(?:\s+(?:this\s+|the\s+)?window)?$", re.I), "cmd+down", False),
    (re.compile(r"^(?:maximize|maximise)(?:\s+(?:this\s+|the\s+)?window)?$", re.I), "cmd+up", False),
    (re.compile(r"^snap(?:\s+(?:this\s+|the\s+)?window)?\s+(?:to\s+)?(?:the\s+)?left$", re.I), "cmd+left", False),
    (re.compile(r"^snap(?:\s+(?:this\s+|the\s+)?window)?\s+(?:to\s+)?(?:the\s+)?right$", re.I), "cmd+right", False),
    (re.compile(r"^(?:create|make|new)\s+(?:a\s+)?folder$", re.I), "control+shift+n", False),
    (re.compile(r"^(?:show\s+desktop|minimize\s+all)$", re.I), "cmd+d", False),
    (re.compile(r"^(?:(?:take\s+(?:a\s+)?|grab\s+(?:a\s+)?)?(?:screenshot|screen\s+shot|capture(?:\s+(?:this|screen|desktop))?)|snip(?:\s+screen)?|ss)$", re.I), "cmd+shift+s", False),
    (re.compile(r"^(?:emoji|emoji\s+panel|open\s+emoji)$", re.I), "cmd+.", False),
    (re.compile(r"^(?:open\s+)?start(?:\s+menu)?$", re.I), "cmd", False),
    (re.compile(r"^close\s+(?:this(?:\s+(?:window|app))?|the\s+(?:window|app)|window|app|active\s+window)$", re.I), "option+f4", True),
]

_SAFE_LLM_HOTKEYS = frozenset(
    {
        "control+t", "control+w", "control+shift+t", "control+n", "control+r",
        "control+c", "control+v", "control+x", "control+z", "control+y",
        "control+s", "control+f", "control+l", "control+a",
        "control+tab", "control+shift+tab", "option+left", "option+right",
        "cmd+d", "return", "escape",
    }
)

_SECRET_FIELD_RE = re.compile(
    r"\b(?:password|passwd|passcode|pin|otp|cvv|secret|api[\s_-]*key|token)\b",
    re.I,
)
_SPOKEN_SECRET_RE = re.compile(
    r"(?i)\b(password|passwd|passcode|pin|otp|cvv|api[\s_-]*key|token)\s+(?:is|hai|equals?|=|:)\s*\S+"
)
_ENTER_SECRET_CMD_RE = re.compile(
    r"(?i)\b(?:enter|type|fill|put|use|input)\s+(?:a\s+|my\s+|the\s+)?(?:password|passwd|passcode|pin|otp|cvv)\b"
)
_COMPOUND_SHUTDOWN_RE = re.compile(
    r"(?i)(?:\b(?:shut\s*down|shutdown|power\s+off|turn\s+off)\b.{0,30}\b(?:pc|computer|laptop|system)\b|"
    r"\b(?:close|band\s+karo|sab\s+band)\b.{0,40}\b(?:shut\s*down|shutdown|power\s+off|band\s+kar)\b|"
    r"^(?:shutdown|shut\s+down|shutdown\s+pc|turn\s+off\s+computer|shut\s+down\s+my\s+(?:pc|laptop|computer))$)"
)
_COMPOUND_RESTART_RE = re.compile(
    r"(?i)(?:\b(?:restart|reboot)\b.{0,25}\b(?:pc|computer|laptop|system)\b|"
    r"\bclose\b.{0,30}\b(?:restart|reboot)\b|"
    r"^(?:restart|restart\s+pc|reboot|reboot\s+pc|restart\s+my\s+(?:pc|laptop|computer))$)"
)
_WAIT_HOLD_RE = re.compile(
    r"^(?:wait(?:[\s,]+wait)?|hold\s+on|one\s+sec(?:ond)?|just\s+a\s+sec(?:ond)?|ek\s+second|ek\s+minute|ruko(?:[\s,]+ruko)?|ruk\s+jao)$",
    re.I,
)
_STANDALONE_CMD_START_RE = re.compile(
    r"^(?:open|close|focus|launch|start|switch\s+to|set|play|mute|unmute|read|summarize|shut\s*down|shutdown|restart|reboot|go\s+to|search|find|lock|snap|scroll|click|volume|brightness)\b",
    re.I,
)
_VAGUE_CLARIFY_RE = re.compile(
    r"^(?:what\s+(?:would|do)\s+you\s+(?:like|want)\s+me\s+to\s+do|how\s+can\s+i\s+help|could\s+you\s+clarify(?:\s+what\s+you'd\s+like\s+me\s+to\s+do)?|please\s+clarify|can\s+you\s+repeat)\s*[.?!]*$",
    re.I,
)


def redact_spoken_secrets(text: str) -> str:
    """Redact natural-speech credentials and inline API tokens before logging or cloud routing."""
    from .brain import scrub_secrets

    out = _SPOKEN_SECRET_RE.sub(lambda m: f"{m.group(1)} is ***", text or "")
    out = re.sub(r"(?i)\b((?:enter|type|fill|put|input)\s+(?:a\s+|my\s+|the\s+)?(?:password|passwd|passcode|pin|otp|cvv))\s+\S+", r"\1 ***", out)
    return scrub_secrets(out)


_STANDALONE_HINGLISH_END_RE = re.compile(
    r"\b(?:kholo|khol\s+do|band\s+karo|band\s+kar\s+do|open\s+karo|chalu\s+karo|chalao|padho|samjhao|bhejo|bhej\s+do|dikhao|dhoondho|dhundho)\s*$",
    re.I,
)


def is_standalone_command(text: str) -> bool:
    """True when text looks like a fresh self-contained command rather than a short clarify slot answer."""
    s = " ".join((text or "").replace("’", "'").split()).strip(" .!?,।")
    return len(s.split()) >= 2 and bool(_STANDALONE_CMD_START_RE.match(s) or _STANDALONE_HINGLISH_END_RE.search(s))


def is_vague_clarify_question(question: str) -> bool:
    """True when an LLM ask_user question is too generic or bundles multiple questions to merge safely."""
    q = " ".join((question or "").split()).strip()
    if not q:
        return True
    if _VAGUE_CLARIFY_RE.match(q):
        return True
    if q.count("?") >= 2:
        return True
    if re.search(r"\b(?:saath\s+hi|also\s+tell\s+me|and\s+(?:also\s+)?which|aur\s+kis)\b", q, re.I) and "?" in q:
        return True
    return False


def match_wake_phrase(text: str) -> tuple[bool, str]:
    """Match configured wake phrase (or default 'Hey Aero') and return (matched, trailing_command)."""
    from .user_config import custom_wake_regexes

    s = hindi_to_hinglish(text or "", wake_mode=True)
    s = " ".join(s.replace("’", "'").split())
    for pat in (*custom_wake_regexes(), _WAKE_PHRASE_RE):
        m = pat.match(s)
        if m:
            trailing = (m.group(1) or "").strip(" .,!?;:-")
            return True, trailing
    return False, ""


_BARGE_IN_STOP_RE = re.compile(
    r"^(?:(?:hey|ok|okay|hi)[\s,]+)?(?:aero|aro|arrow|airo|ero)[\s,]+(?:stop|halt|cancel|abort|quiet|hush|shut\s*up|ruko|ruk\s+jao|bas|chup)$"
    r"|^(?:stop|cancel|abort|ruko|ruk\s+jao)[\s,]+(?:aero|aro|arrow|airo|ero)$"
    r"|^(?:एरो|ऐरो|अरो)[\s,]*(?:स्टॉप|रुको|रुक\s+जाओ|कैंसल|बस|चुप)$",
    re.I,
)


def is_barge_in_stop(text: str) -> bool:
    """Return True for explicit 'Aero stop' barge-in phrases in English, Hinglish, or Hindi."""
    raw = " ".join((text or "").replace("’", "'").split()).strip(" .,!?;:-")
    if not raw:
        return False
    if _BARGE_IN_STOP_RE.match(raw):
        return True
    s = normalize_spoken(raw)
    return bool(s and _BARGE_IN_STOP_RE.match(s))


def is_sleep_phrase(text: str) -> bool:
    """Return True when transcript instructs Active voice mode to return to Standby."""
    s = normalize_spoken(text)
    return bool(s and _SLEEP_VOICE_RE.match(s))


_CONFIRM_YES_RE = re.compile(
    r"^(?:yes|yeah|yep|yup|ok|okay|sure|confirm|send(?:\s+it|\s+now)?|go\s+ahead|do\s+it|"
    r"yes\s+send(?:\s+it)?|ok\s+send(?:\s+it)?|"
    r"haan|ha|han|hanji|haanji|ji(?:\s+haan)?|bilkul|bhejo|bhej\s+do|kar\s+do|theek\s+hai|thik\s+hai|"
    r"haan\s+bhej\s+do|हाँ(?:\s+भेज\s+दो)?|हां(?:\s+भेज\s+दो)?|जी(?:\s+हाँ)?|बिल्कुल|भेजो|भेज\s+दो|कर\s+दो|ठीक\s+है)$",
    re.I,
)
_CONFIRM_NO_RE = re.compile(
    r"^(?:no|nope|nah|cancel(?:\s+it)?|stop|abort|don'?t|do\s+not(?:\s+send)?|never\s*mind|skip|"
    r"nahi|na|naa|mat\s+bhejo|mat\s+karo|rehne\s+do|rehna\s+do|cancel\s+karo|band\s+karo|"
    r"नहीं|ना|मत\s+भेजो|रहने\s+दो|रुक\s+जाओ|कैंसल)$",
    re.I,
)
_FOLLOWUP_NO_RE = re.compile(
    r"^(?:no(?:\s+(?:thanks|thank\s+you|that'?s\s+all))?|nope|nah|nothing(?:\s+else)?|"
    r"that'?s\s+(?:all|it)|that\s+is\s+(?:all|it)|all\s+good|i'?m\s+(?:good|done)|done|"
    r"no\s+more(?:\s+tasks?)?|not\s+now|maybe\s+later|"
    r"nahi|nahin|na|naa|bas(?:\s+itna(?:\s+hi)?)?|kuch\s+nahi|aur\s+kuch\s+nahi|koi\s+kaam\s+nahi|"
    r"theek\s+hai\s+bas|thik\s+hai\s+bas|shukriya\s+bas|rehne\s+do|chhod\s+do|"
    r"नहीं|ना|बस(?:\s+इतना(?:\s+ही)?)?|कुछ\s+नहीं|और\s+कुछ\s+नहीं|कोई\s+काम\s+नहीं|ठीक\s+है\s+बस|धन्यवाद\s+बस)$",
    re.I,
)
_FOLLOWUP_ACTIONS = frozenset(
    {
        "open_folder",
        "open_app",
        "open_url",
        "mcp_call",
        "goal_task",
        "find_file",
        "screen_qa",
        "clipboard_ai",
        "file_ops",
        "confirmed_send",
        "briefing",
        "playbook",
    }
)


def is_followup_decline(text: str) -> bool:
    """Return True when the user answers a follow-up prompt with a pure 'no / nothing else / bas'."""
    raw = " ".join((text or "").replace("’", "'").split()).strip(" .,!?;:-")
    return bool(raw and _FOLLOWUP_NO_RE.match(raw))


def build_followup_prompt(
    action_taken: str,
    reply_lang: str = "en",
    *,
    ok: bool = True,
) -> str | None:
    """Return a concise context-aware follow-up question after meaningful tasks, or None to stay quiet."""
    if not ok or action_taken not in _FOLLOWUP_ACTIONS:
        return None
    lang = reply_lang if reply_lang in {"hi", "hinglish", "en"} else "en"
    if action_taken == "open_folder":
        return {
            "hi": "क्या इसमें से कोई फ़ाइल चलानी है या आगे कोई और काम है?",
            "hinglish": "Kya isme se koi file chalani hai ya aage koi aur kaam hai?",
            "en": "Want to open a file inside or do anything else next?",
        }[lang]
    if action_taken == "mcp_call":
        return {
            "hi": "क्या इस पर और जानकारी चाहिए या कोई और काम है?",
            "hinglish": "Is par aur jaankari chahiye ya koi aur kaam hai?",
            "en": "Need more details on this or anything else next?",
        }[lang]
    if action_taken in {"screen_qa", "clipboard_ai", "find_file", "briefing"}:
        return {
            "hi": "क्या आगे कुछ और करना है?",
            "hinglish": "Aage kuch aur karna hai?",
            "en": "Anything else you'd like me to do?",
        }[lang]
    return {
        "hi": "आगे कोई और काम है?",
        "hinglish": "Aage koi aur kaam hai?",
        "en": "Anything else I should do next?",
    }[lang]


def match_send_confirmation(text: str) -> str | None:
    """Classify a pending-send confirmation reply as 'yes', 'no', or None (unrelated)."""
    raw = " ".join((text or "").replace("’", "'").split()).strip(" .,!?;:-")
    if not raw:
        return None
    if _CONFIRM_NO_RE.match(raw):
        return "no"
    if _CONFIRM_YES_RE.match(raw):
        return "yes"
    return None


def normalize_spoken(text: str) -> str:
    s = hindi_to_hinglish(text or "")
    s = " ".join(s.replace("’", "'").split())
    s = re.sub(r"\b(?:o\s+pin\s*(?:colo|karo)|opin\s*(?:colo|karo))\b", "open karo", s, flags=re.I)
    s = re.sub(r"(?:\bek\s+jit|एक\s+jit|\bekjit|\begjut|\begjit|\begzit)\s+(?=(?:aero|arrow|airo|voice|agent)\b)", "exit ", s, flags=re.I)
    s = _VERB_COMMA.sub(r"\1 ", s)
    s = s.strip(" .,!?;:")
    s = _POLITE_PREFIX.sub("", s).strip()
    s = _TRAILING_PLEASE.sub("", s).strip(" .,!?;:")
    s = apply_jiwa_phrase_aliases(s)
    return s


_PROMPT_ECHO_RE = re.compile(
    r"(?:go\s+to\s+sleep[, ]+open\s+karo[, ]+band\s+karo|open\s+karo[, ]+band\s+karo[, ]+message\s+bhejo|"
    r"open\s+chrome[, ]+work\s+profile[, ]+close\s+chrome|awaz\s+kam\s+karo[, ]+niche\s+scroll\s+karo)",
    re.I,
)


_CONTINUATION_RE = re.compile(
    r"^(?:continue|go\s+on|keep\s+going|continue\s+(?:your\s+)?(?:answer|reply|response)|"
    r"finish\s+(?:your\s+)?(?:answer|reply|response)|tell\s+me\s+the\s+rest|"
    r"aage\s+(?:batao|bataiye|bolo|jawab\s+do|ka\s+batao)|batao\s+aage(?:\s+jawab\s+do)?(?:\s+kya\s+hai)?|"
    r"poora\s+jawab\s+do|pura\s+jawab\s+do|baaki\s+batao|baki\s+batao|"
    r"आगे\s*(?:बताओ|बताइए|बोलो|जवाब\s*दो|क्या\s*है)|"
    r"बताओ\s*आगे(?:\s*जवाब\s*दो)?(?:\s*क्या\s*है)?|"
    r"पूरा\s*जवाब\s*दो|बाकी\s*(?:बताओ|जवाब\s*दो))$",
    re.I,
)


def is_continuation_request(text: str) -> bool:
    """True when the user asks Aero to continue a cut-off answer (does not match media/project commands)."""
    s = re.sub(r"[\s,.!?।]+", " ", (text or "").strip()).strip()
    if not s:
        return False
    return bool(_CONTINUATION_RE.match(s))


def _collapse_repeated_noise_phrase(low: str) -> str:
    tokens = re.findall(r"[a-zA-Z'\-]+|[\u0900-\u097F]+", low)
    if len(tokens) >= 2 and len(set(tokens)) == 1:
        return tokens[0]
    # Also collapse repeated 2-word chunks such as "thank you thank you".
    if len(tokens) >= 4 and len(tokens) % 2 == 0 and tokens[:2] == tokens[2:4] and all(
        tokens[i : i + 2] == tokens[:2] for i in range(0, len(tokens), 2)
    ):
        return " ".join(tokens[:2])
    return " ".join(tokens)


def is_noise_hallucination(text: str) -> bool:
    if not text or _WHISPER_TAG_ONLY.match(text):
        return True
    if _PROMPT_ECHO_RE.search(text):
        return True
    low = normalize_spoken(text).lower()
    if not low or len(low) < 2:
        return True
    if low in _NOISE_HALLUCINATIONS:
        return True
    collapsed = _collapse_repeated_noise_phrase(low)
    return bool(collapsed in _NOISE_HALLUCINATIONS)


def is_unclear_transcript(text: str) -> bool:
    """True when transcript lacks English/Hindi command characters or looks like noise."""
    raw = (text or "").strip()
    if not raw or _WHISPER_TAG_ONLY.match(raw):
        return True

    ascii_letters = sum(1 for ch in raw if "a" <= ch.lower() <= "z")
    hi_letters = sum(1 for ch in raw if _is_devanagari_char(ch) and ch.isalpha())
    other_non_latin = sum(
        1
        for ch in raw
        if ord(ch) > 127
        and ch.isalpha()
        and not _is_devanagari_char(ch)
        and not unicodedata.name(ch, "").startswith("LATIN")
    )
    non_ascii_latin = sum(
        1
        for ch in raw
        if ord(ch) > 127
        and ch.isalpha()
        and unicodedata.name(ch, "").startswith("LATIN")
    )

    if ascii_letters == 0 and hi_letters == 0:
        return True
    if other_non_latin >= 2:
        return True
    if other_non_latin > 0 and other_non_latin >= (ascii_letters + hi_letters):
        return True
    if non_ascii_latin >= 1 and hi_letters == 0:
        return True

    cleaned = normalize_spoken(raw)
    if not cleaned or len(cleaned) < 2:
        return True

    low = cleaned.lower()
    if low in _NOISE_HALLUCINATIONS or low in _FILLER_NOISE_PHRASES:
        return True

    alpha_words = re.findall(r"[a-z\u0900-\u097f]+", low)
    alnum_tokens = re.findall(r"[a-z0-9\u0900-\u097f]+", low)
    if not alpha_words or not alnum_tokens:
        return True

    ascii_words = [w for w in alpha_words if w.isascii()]
    if ascii_words and hi_letters == 0:
        if all(len(w) == 1 for w in ascii_words):
            return True
        if all(len(w) >= 3 and len(set(w)) == 1 for w in ascii_words):
            return True
        if all(not any(v in w for v in _VOWELS) and w not in _KNOWN_SHORT_ACRONYMS for w in ascii_words):
            return True

    return False


_CORRUPTED_CLARIFY_ELLIPSIS_RE = re.compile(r"(?:\.{3}|…)\s*$")
_VALID_SHORT_CLARIFY_RE = re.compile(
    r"^(?:yes|yeah|yep|haan|ha|no|nope|nahi|ok|okay|cancel|stop|skip|resume|continue|pause|back|"
    r"one|two|three|four|five|six|first|second|third|fourth|fifth|\d+|"
    r"pdf|doc|docx|xlsx|pptx|csv|txt|ide|app)$",
    re.I,
)


def is_corrupted_clarify_reply(text: str) -> bool:
    """True when a reply during pending_clarify looks like truncated/garbled STT noise."""
    raw = (text or "").strip()
    if not raw:
        return True
    stripped = raw.strip(" .!?।…")
    if not stripped:
        return True
    if _VALID_SHORT_CLARIFY_RE.match(stripped):
        return False
    if is_unclear_transcript(raw):
        return True
    # Trailing ellipsis on a short fragment like "Jawab it..." indicates cut-off / low-confidence STT.
    words = stripped.split()
    if _CORRUPTED_CLARIFY_ELLIPSIS_RE.search(raw) and len(words) <= 3:
        return True
    # Known garbled stub patterns (e.g., "Jawab it", broken trailing pronoun-only filler).
    if re.match(r"^(?:jawab|java|jawa|uh+|um+|hmm+|er+|ah+)\s+(?:it|this|that)?$", stripped, re.I):
        return True
    return False


_SAFE_AST_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}


def _eval_ast_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        val = _eval_ast_node(node.operand)
        return val if isinstance(node.op, ast.UAdd) else -val
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_AST_OPS:
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Pow) and (abs(right) > 100 or abs(left) > 1e6):
            raise ValueError("exponent too large")
        return float(_SAFE_AST_OPS[type(node.op)](left, right))
    raise ValueError("unsupported expression")


def _format_number(val: float) -> str:
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return f"{val:.4f}".rstrip("0").rstrip(".")


def _eval_quick_math(text: str) -> str | None:
    """Safely evaluate basic arithmetic and percentage queries without eval()."""
    s = (text or "").strip()
    if not s or len(s) > 120:
        return None
    s = re.sub(r"^(?:what(?:'s|\s+is)|whats|calculate|compute|solve|find|how\s+much\s+is)\s+", "", s, flags=re.I)
    s = re.sub(r"\s+(?:kitna\s+(?:hai|hota\s+hai|hoga)|kya\s+hoga)[?!.]*$", "", s, flags=re.I).strip(" ?!.")

    m_hin_pct = re.match(r"^(\d+(?:\.\d+)?)\s+(?:ka|ke|of)\s+(\d+(?:\.\d+)?)\s*(?:%|percent|pct)$", s, re.I)
    if m_hin_pct:
        base, pct = float(m_hin_pct.group(1)), float(m_hin_pct.group(2))
        return f"{_format_number(pct)}% of {_format_number(base)} is {_format_number(base * pct / 100.0)}"

    m_pct = re.match(r"^(\d+(?:\.\d+)?)\s*(?:%|percent|pct)\s+of\s+(\d+(?:\.\d+)?)$", s, re.I)
    if m_pct:
        pct, base = float(m_pct.group(1)), float(m_pct.group(2))
        return f"{_format_number(pct)}% of {_format_number(base)} is {_format_number(base * pct / 100.0)}"

    expr = s.replace("×", "*").replace("÷", "/").replace(",", "")
    expr = re.sub(r"\bplus\b", "+", expr, flags=re.I)
    expr = re.sub(r"\bminus\b", "-", expr, flags=re.I)
    expr = re.sub(r"\b(?:times|multiplied\s+by|into)\b", "*", expr, flags=re.I)
    expr = re.sub(r"\bdivided\s+by\b", "/", expr, flags=re.I)
    if not re.match(r"^[\d\s.+\-*/()%]+$", expr) or not re.search(r"[+\-*/%]", expr):
        return None
    if re.search(r"\d\s+/\s+\d.*\d/\d", expr):
        return None
    try:
        tree = ast.parse(expr, mode="eval")
        res = _eval_ast_node(tree)
    except Exception:
        return None
    return _format_number(res)


_ALLOWED_LLM_TOOLS = _CANONICAL_ALLOWED_LLM_TOOLS
_BAD_ANSWER_PLACEHOLDERS = frozenset({
    "concise", "reply", "answer", "response", "text",
    "short reply", "helpful reply", "1-2 sentence reply", "none",
})
_FAST_PATH_KINDS = frozenset({
    "open_app", "close_app", "focus_app", "open_folder", "open_url",
    "volume", "brightness", "media_key", "local_media_control", "scroll", "hotkey", "system_info",
    "control", "answer", "type_text", "site_search", "job_search", "screen_qa", "resume_media", "ide_inspect", "ide_relay",
})

# Authoritative executable intent kinds derived from intent_schema.INTENT_SPECS.
# 'ask_user' and 'none' are strictly runner-level metadata and NEVER executable.
EXECUTABLE_INTENT_KINDS = _CANONICAL_EXECUTABLE_KINDS


_READONLY_PRE_CLARIFY_KINDS = _CANONICAL_READONLY_PRE_CLARIFY


def split_executable_and_clarify(intents: list[Intent]) -> tuple[list[Intent], Intent | None, list[str]]:
    """Validate intents before dispatch: separate ask_user metadata and reject unknown kinds.

    If a mixed list contains ask_user, only safe read-only intents are allowed to execute
    before prompting the user for clarification (prevents accidental side effects).
    """
    executable: list[Intent] = []
    ask_it: Intent | None = None
    rejected: list[str] = []
    for it in intents or []:
        k = (it.kind or "").strip().lower()
        if k == "ask_user":
            if ask_it is None:
                ask_it = it
            continue
        if k == "none" or not k:
            continue
        if k not in EXECUTABLE_INTENT_KINDS:
            rejected.append(k)
            continue
        executable.append(it)
    if ask_it is not None:
        safe_ro = [it for it in executable if it.kind in _READONLY_PRE_CLARIFY_KINDS]
        return safe_ro, ask_it, rejected
    return executable, ask_it, rejected


def _coerce_plan_step(item: object) -> dict[str, str] | None:
    """Validate and normalize one LLM step from {action, params} or legacy {tool, arg, extra}."""
    if not isinstance(item, dict):
        return None
    raw_action = item.get("action") if "action" in item else item.get("tool")
    if not isinstance(raw_action, str):
        return None
    action = raw_action.strip().lower()
    if action not in _ALLOWED_LLM_TOOLS:
        return None
    if action == "none":
        return {"tool": "none", "arg": "", "extra": ""}

    if "params" in item:
        params = item.get("params")
        if not isinstance(params, dict):
            return None

        def _p(*keys: str) -> str:
            for k in keys:
                if k in params and params[k] is not None:
                    v = params[k]
                    if isinstance(v, (dict, list)):
                        return ""
                    return str(v).strip()
            return ""

        if action in {"open_app"}:
            arg, extra = _p("app", "name", "target"), _p("profile", "browser_profile", "extra")
        elif action in {"close_app", "focus_app"}:
            arg, extra = _p("app", "name", "target"), ""
        elif action in {"open_folder", "play_media", "open_url", "youtube_search", "google_search"}:
            arg, extra = _p("target", "query", "url", "folder", "name", "media"), ""
        elif action in {"volume", "brightness"}:
            arg, extra = _p("level", "value", "action", "direction", "target"), ""
        elif action == "media_key":
            arg, extra = _p("key", "action", "target"), ""
        elif action == "scroll":
            arg, extra = _p("direction", "target"), ""
        elif action == "hotkey":
            arg, extra = _p("combo", "hotkey", "key", "keys", "target"), ""
        elif action == "click_target":
            arg, extra = _p("label", "target", "name"), ""
        elif action == "fill_field":
            arg, extra = _p("field", "label", "target"), _p("text", "value")
        elif action == "type_text":
            arg, extra = _p("text", "value", "target"), ""
        elif action == "send_message":
            arg, extra = _p("to", "recipient", "contact", "name", "target"), _p("text", "message", "body")
        elif action == "screen_qa":
            arg = _p("question", "prompt", "mode", "target")
            extra = _p("extra")
        elif action == "clipboard_ai":
            arg = _p("task", "mode", "action", "target")
            lang = _p("lang", "language", "extra")
            if params.get("paste") is True and "paste" not in lang.lower():
                lang = f"{lang} paste".strip()
            extra = lang
        elif action == "find_file":
            arg = _p("keywords", "query", "folder", "target")
            extra = _p("ext", "extension")
        elif action == "system_info":
            arg, extra = _p("metric", "target"), ""
        elif action == "memory":
            op = _p("op", "mode").lower()
            k = _p("key", "target")
            v = _p("value", "text", "extra")
            arg = f"get:{k}" if (op == "get" and k and not k.startswith("get:")) else k
            extra = "" if op == "get" else v
        elif action == "goal_task":
            arg, extra = _p("goal", "task", "target"), _p("context", "extra")
        elif action == "mcp_call":
            srv = _p("server")
            tname = _p("tool")
            raw_mcp_args = params.get("args")
            if raw_mcp_args is None:
                raw_mcp_args = {}
            if not srv or not tname or not isinstance(raw_mcp_args, dict):
                return None
            arg, extra = f"{srv}:{tname}", json.dumps(raw_mcp_args, ensure_ascii=False)
        elif action == "answer":
            arg, extra = _p("text", "reply", "answer", "target"), ""
        elif action == "ask_user":
            arg, extra = _p("question", "prompt", "text", "target"), _p("slot", "missing", "extra")
        elif action == "lock":
            arg, extra = "", ""
        elif action == "ide_inspect":
            arg, extra = _p("mode", "target") or "activity", ""
        elif action == "ide_relay":
            arg = _p("mode", "target") or "draft"
            extra = _p("project_hint", "project", "extra")
        else:
            arg, extra = _p("target", "arg"), _p("extra")
    else:
        raw_arg = item.get("arg", "")
        raw_extra = item.get("extra", "")
        if isinstance(raw_arg, (dict, list)) or isinstance(raw_extra, (dict, list)):
            return None
        arg = str(raw_arg or "").strip()
        extra = str(raw_extra or "").strip()

    # Action-specific schema validation so malformed values trigger safe fallback to the old router.
    if action in {"open_app", "close_app", "focus_app", "open_folder", "play_media", "open_url", "youtube_search", "google_search", "click_target", "type_text", "goal_task", "ask_user"} and not arg:
        return None
    if action in {"fill_field", "send_message"} and (not arg or not extra):
        return None
    if action == "fill_field" and _SECRET_FIELD_RE.search(arg):
        return None
    if action == "send_message" and arg.strip(" .!\"'<>").lower() in _PLACEHOLDER_CONTACTS:
        return None
    if action == "media_key" and arg.lower() not in {"play_pause", "next", "prev", "stop"}:
        return None
    if action == "volume":
        if not (re.match(r"^\d{1,3}\s*%?$", arg) or arg.lower() in {"up", "down", "mute"}):
            return None
    if action == "brightness":
        if not (re.match(r"^\d{1,3}\s*%?$", arg) or arg.lower() in {"up", "down"}):
            return None
    if action == "scroll" and arg.lower() not in {"up", "down"}:
        return None
    if action == "hotkey" and arg.lower() not in _SAFE_LLM_HOTKEYS:
        return None
    if action == "system_info" and arg.lower() not in {"time", "date", "battery"}:
        return None
    if action == "mcp_call" and ":" not in arg:
        return None
    if action == "answer":
        ans = (arg or extra).lower().strip(" .!\"'<>")
        if not ans or ans in _BAD_ANSWER_PLACEHOLDERS:
            return None
    return {"tool": action, "arg": arg, "extra": extra}


def validate_llm_plan(obj: object) -> tuple[bool, list[dict[str, str]]]:
    """Validate structured JSON plan ({steps: [{action, params}]} or single/legacy) against strict schema."""
    if not isinstance(obj, dict):
        return False, []
    if "steps" in obj:
        raw_steps = obj.get("steps")
        if not isinstance(raw_steps, list) or not raw_steps or len(raw_steps) > 10:
            return False, []
        out: list[dict[str, str]] = []
        for entry in raw_steps:
            norm = _coerce_plan_step(entry)
            if norm is None or norm["tool"] == "none":
                return False, []
            out.append(norm)
        return True, out
    norm = _coerce_plan_step(obj)
    if norm is None or norm["tool"] == "none":
        return False, []
    return True, [norm]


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


def normalize_pair(text: str) -> tuple[str, str]:
    """Return (original_preserved, normalized_hinglish) without altering uncertain names."""
    orig = " ".join((text or "").split()).strip()
    return orig, normalize_spoken(orig)


_CANONICAL_LABEL_MAP: dict[str, str] = {
    "open_app": "open_app",
    "close_app": "close_app",
    "site_search": "browser_search",
    "job_search": "job_search",
    "send_message": "message_contact",
}


def canonical_intent_label(intent: Intent) -> str:
    """Map an internal Aero Intent to the canonical v3 voice classification label (read-only)."""
    k = (intent.kind or "").strip().lower()
    if k in _CANONICAL_LABEL_MAP:
        return _CANONICAL_LABEL_MAP[k]
    if k == "open_url":
        return "browser_open_url"
    if k == "screen_qa":
        return "explain_screen" if intent.target in {"explain", "summarize"} else "read_screen"
    if k == "control":
        if intent.target == "sleep_voice":
            return "sleep"
        if intent.target == "exit_voice":
            return "stop_listening"
    return k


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
        r"^(?:(?:read|scan|see|view|look\s+at|check|review)\s+(?:(?:the|my|this)\s+)?(?:(?:current|active|visible)\s+)?screen(?:\s+(?:and|aur)\s+(?:review|check|explain|summarize|analyze|analyse)\s+.+)?|"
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


_ORDINAL_CLICK_GOAL_RE = re.compile(
    r"\b(?:first|second|third|1st|2nd|3rd|pehla|pehle|pehli|dusra|dusri|teesra)\s+"
    r"(?:trending|video|song|track|result|link|post|item|reel|short|mail|email)\b",
    re.I,
)


_YOUTUBE_UI_SPLIT_RE = re.compile(
    r"\b(youtube)\s+(?:par|pe|me|mein)\s+(.+)$",
    re.I,
)


def _split_youtube_action_clauses(parts: list[str]) -> list[str]:
    out: list[str] = []
    for part in parts:
        m = _YOUTUBE_UI_SPLIT_RE.match(part)
        if m:
            tail = m.group(2).strip()
            if _ORDINAL_CLICK_GOAL_RE.search(tail) or re.search(r"\b(?:click|scroll)\b", tail, re.I):
                out.append(m.group(1).strip())
                out.append(tail)
                continue
        out.append(part)
    return out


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


def _match_job_search(text: str) -> Intent | None:
    """Match job search & shortlist requests across LinkedIn, Naukri, and Indeed (manual apply only)."""
    s = " ".join((text or "").replace("’", "'").split()).strip(" .!?,।")
    if not s:
        return None
    low = s.lower()
    if not re.search(r"\b(?:jobs?|roles?|vacanc(?:y|ies)|openings?|internships?)\b", low):
        return None

    plats: list[str] = []
    for p in ("linkedin", "naukri", "indeed"):
        if p in low:
            plats.append(p)
    if not plats:
        # Allow natural Hinglish end-verb forms ("mere liye Data Analyst jobs find karo", "Mohali ke aas-paas AutoCAD Designer jobs search karo").
        if not (
            re.match(r"^(?:find|search|look\s+for|show)\b", low)
            or re.search(r"\b(?:find|search|dhundo|dhundho|dhoondho|dhund\s+ho|dhund\s+do|doon\s+do|nikalo)\s*(?:karo|kar\s+do)?$", low)
            or re.search(r"\bmere\s+liye\b", low)
        ):
            return None
        plats = ["linkedin", "naukri", "indeed"]

    # Strip common Whisper STT lead-in glitches (e.g. "Openas now find AutoCAD job in LinkedIn").
    s_job = re.sub(r"^(?:(?:open\s*as|openas|openers|now|please|plz|kindly|zara|hey\s+aero|aero)\s+)+", "", s, flags=re.I).strip()
    apply_requested = bool(
        re.search(
            r"\b(?:and\s+)?(?:also\s+)?(?:auto[\s-]?)?apply(?:\s+(?:it|them|for\s+it|to\s+it|now|automatically|auto))?\b",
            s_job,
            re.I,
        )
    )
    s_clean = re.sub(
        r",?\s*(?:and\s+)?(?:also\s+)?(?:auto[\s-]?)?apply(?:\s+(?:it|them|for\s+it|to\s+it|now|automatically|auto))?"
        r"(?:\s+(?:jobs?|openings?|roles?|internships?)\s+(?:on|in)\s+(?:linkedin|naukri|indeed))?\s*$",
        "",
        s_job,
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
        r"^(?:mere\s+liye\s+)?(.+?)\s+(?:jobs?|openings?|roles?|internships?)(?:\s+(?:in|at)\s+([a-z ]{2,24}))?\s+(?:find|search|dhundo|dhundho|dhoondho|dhund\s+ho|dhund\s+do|doon\s+do|dikhao|nikalo)(?:\s+karo|\s+kar\s+do)?$",
        s_clean,
        re.I,
    ) or re.match(
        r"^(?:mere\s+liye\s+)(.+?)\s+(?:jobs?|openings?|roles?|internships?)(?:\s+(?:in|at)\s+([a-z ]{2,24}))?(?:\s+(?:find|search|dhundo|dhundho|dhoondho|dhund\s+ho|dhund\s+do|doon\s+do|dikhao|nikalo)(?:\s+karo|\s+kar\s+do)?)?$",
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
        explicit_loc = (m_hinglish_role.group(2) or "").strip()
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
    if not role or role.lower() in {"a", "the", "me", "my", "some", "good", "job", "jobs", "related"}:
        return None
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
    return Intent(
        "job_search",
        target=role,
        args={
            "location": loc,
            "platforms": plats,
            "suggested_location": suggested_loc,
            "location_missing": not bool(loc),
            "apply_requested": apply_requested,
        },
        raw_text=s,
    )


def _match_spotify_song(text: str, *, reply_lang: str = "en", app_index: Any = None) -> Intent | None:
    """Handle Spotify song prompts and raw song titles without Hindi word-map corruption."""
    raw = " ".join((text or "").replace("’", "'").split()).strip(" .!?,।;:")
    if not raw:
        return None
    low = raw.lower()
    lang = reply_lang if reply_lang in {"hi", "hinglish", "en"} else "en"
    if re.match(
        r"^(?:(?:open|launch|start)\s+spotify\s+(?:and|aur|then)\s+(?:play|bajao|chalao)(?:\s+(?:a|any|some|koi))?(?:\s+(?:song|music|track|gaana|gana))?|"
        r"play\s+(?:a|any|some)\s+(?:song|music|track)\s+on\s+spotify|"
        r"spotify\s+(?:kholo|open\s+karo)\s+(?:aur|and)\s+(?:(?:koi|ek)\s+)?(?:gaana|gana|song)\s+(?:bajao|chalao|play\s+karo)|"
        r"spotify\s+(?:par|pe)\s+(?:(?:koi|ek)\s+)?(?:gaana|gana|song)\s+(?:bajao|chalao|play\s+karo))$",
        low,
    ):
        msg = {
            "hi": "Spotify पर कौन सा गाना चलाऊँ?",
            "hinglish": "Spotify par kaunsa gaana play karoon?",
            "en": "Which song would you like me to play on Spotify?",
        }[lang]
        return Intent("ask_user", target=msg, args={"slot": "spotify_song", "original_text": "play on spotify"}, raw_text=raw)

    # Match BEFORE normalize_spoken/hindi_to_hinglish so titles like "तारे जमीन पर" stay intact!
    m_play = re.match(r"^(?:play|search)\s+(.+?)\s+on\s+spotify$", raw, re.I)
    if m_play:
        q = m_play.group(1).strip(" .!?,।")
        if q and q.lower() not in {"a song", "song", "music", "track", "a track"}:
            has_app = False
            try:
                has_app = app_index is not None and app_index.resolve_app("spotify") is not None
            except Exception:
                has_app = False
            url = f"spotify:search:{quote_plus(q)}" if has_app else f"https://open.spotify.com/search/{quote_plus(q)}"
            return Intent("open_url", target=url, args={"label": f"Spotify: {q}"}, raw_text=raw)
    return None


def _match_job_workflow(text: str, reply_lang: str = "en") -> list[Intent] | None:
    """Deterministic job shortlist / filter / cancel / honesty intents (zero LLM needed)."""
    s = " ".join((text or "").replace("’", "'").split()).strip(" .!?,।;:")
    if not s:
        return None
    low = s.lower()
    lang = reply_lang if reply_lang in {"hi", "hinglish", "en"} else "en"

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
_ONLINE_MEDIA_RE = re.compile(r"\b(?:youtube|yt|google|spotify|netflix|hotstar|prime|online|internet|web|browser|search(?:\s+for)?|dhundho|dhoondho)\b", re.I)


def _match_local_media_control(text: str, *, active_player_fn: Any = None) -> Intent | None:
    """Prioritize explicit local players (VLC, WMP, mpv, PotPlayer) and verified active player over YouTube/web search."""
    s = " ".join((text or "").replace("’", "'").split()).strip(" .!?,।")
    if not s:
        return None
    s_clean = re.sub(r"^(?:(?:can|could|would)\s+you|please|plz|kindly|zara|hey\s+aero|aero|abhi)\s+", "", s, flags=re.I).strip()
    low = s_clean.lower()
    if _ONLINE_MEDIA_RE.search(low):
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
    r"(?:\banti\s*gravity\b|\bantigravity\b|\bide\b|अंटी\s*क्रेविटी|अंटी\s*ग्रेविटी|एंटी\s*ग्रेविटी|आंटी\s*ग्रेविटी)",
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
    has_ag = bool(re.search(r"(?:\banti\s*gravity\b|अंटी\s*क्रेविटी|अंटी\s*ग्रेविटी|एंटी\s*ग्रेविटी|आंटी\s*ग्रेविटी)", raw, re.I) and re.search(r"\banti\s*gravity\b|अंटी\s*क्रेविटी|अंटी\s*ग्रेविटी|एंटी\s*ग्रेविटी|आंटी\s*ग्रेविटी", re.sub(r"(?:[a-zA-Z]:)?[\\/][^\s,;]+", " ", raw), re.I) or re.search(r"\banti\s*gravity\b", low_no_paths))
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


_SCREEN_CONTEXT_CUE_RE = re.compile(
    r"\b(?:this|that|here|current(?:ly)?|screen|page|window|error|bug|issue|crash(?:ing)?|fail(?:ing)?|"
    r"fix|debug|check|explain|summarize|read|what(?:'s|\s+is)\s+on|continue|resume|working\s+on|"
    r"isko|ise|isme|ye|yeh|yahan|dekho|dekh|padho|samjhao|batao)\b|"
    r"(?:देखो|पढ़ो|समझाओ|स्क्रीन|इसको|यह|ये|यहाँ|एरर)",
    re.I,
)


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
_AI_SITE_ALT = r"(?:google\s+gemini|gemini\s+ai|openai\s+chatgpt|chat\s*gpt|chatgpt|nano\s*banana|nanobanana|claude\s+ai|perplexity\s+ai|meta\s+ai|gemini|claude|perplexity|copilot|grok|gpt)"


def _resolve_ai_site(name: str) -> tuple[str, str, str] | None:
    low = " ".join((name or "").lower().split()).strip(" .!?,")
    if low in _AI_WEB_SITES:
        url, label = _AI_WEB_SITES[low]
        norm_key = "gemini" if "gemini" in low or "nano" in low else ("chatgpt" if "gpt" in low else low)
        return norm_key, url, label
    return None


def _clean_image_subject(raw: str) -> str:
    s = " ".join((raw or "").split()).strip(" .!?,:;\"'")
    s = re.sub(r"^(?:a|an|the|some|ek|koi)\s+", "", s, flags=re.I).strip()
    s = re.sub(r"\s+(?:ki|ka|ke|for|to|please|plz)$", "", s, flags=re.I).strip()
    # Collapse Whisper duplicate artifacts like "Nature of Nature" -> "Nature".
    m_dup = re.match(r"^([a-z0-9 ]{2,24})\s+of\s+\1$", s, re.I)
    if m_dup:
        s = m_dup.group(1).strip()
    return s[:160]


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


def _match_recording_task(self_router: IntentRouter, text: str) -> list[Intent] | None:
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
_SITE_IN_BROWSER_URLS: dict[str, tuple[str, str]] = {
    "linkedin": ("https://www.linkedin.com/", "LinkedIn"),
    "naukri": ("https://www.naukri.com/", "Naukri"),
    "indeed": ("https://in.indeed.com/", "Indeed"),
    "youtube": ("https://www.youtube.com/", "YouTube"),
    "google": ("https://www.google.com/", "Google"),
    "github": ("https://github.com/", "GitHub"),
    "chatgpt": ("https://chatgpt.com/", "ChatGPT"),
    "gemini": ("https://gemini.google.com/", "Gemini"),
    "gmail": ("https://mail.google.com/", "Gmail"),
    "claude": ("https://claude.ai/", "Claude"),
    "perplexity": ("https://www.perplexity.ai/", "Perplexity"),
}
_BROWSER_ALIASES: dict[str, tuple[str, str]] = {
    "chrome": ("Google Chrome", "google chrome"),
    "google chrome": ("Google Chrome", "google chrome"),
    "edge": ("Microsoft Edge", "microsoft edge"),
    "microsoft edge": ("Microsoft Edge", "microsoft edge"),
    "brave": ("Brave", "brave"),
}
_BARE_MSG_BODY_TOKENS = frozenset(
    {"", "message", "msg", "ek message", "ek msg", "a message", "whatsapp", "text", "sandesh", "संदेश", "मैसेज"}
)
_GREETING_ACK_RE = re.compile(r"^(?:hello|halo|hallo|helo|namaste|नमस्ते|हैलो|हेलो)(?:\s+(?:aero|aro|arrow))?$", re.I)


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


def _match_clarify_slot(text: str, reply_lang: str = "en") -> Intent | None:
    """Ask a concise clarifying question for incomplete commands instead of failing silently."""
    s = " ".join((text or "").replace("’", "'").split()).strip(" .!?")
    if not s:
        return None
    low = s.lower()
    lang = reply_lang if reply_lang in {"hi", "hinglish", "en"} else "en"

    def _q(hi: str, hinglish: str, en: str, slot: str) -> Intent:
        msg = {"hi": hi, "hinglish": hinglish, "en": en}[lang]
        return Intent("ask_user", target=msg, args={"slot": slot, "original_text": s}, raw_text=s)

    if re.match(r"^(?:send\s+(?:a\s+)?(?:whatsapp\s+|text\s+)?(?:message|msg)|(?:whatsapp\s+)?(?:message|msg)\s+(?:bhejo|bhej\s+do|karo|kar\s+do)|whatsapp\s+message)$", low):
        return _q("किसको और क्या मैसेज भेजना है?", "Kisko aur kya message bhejna hai?", "Who should I message, and what should I say?", "message")
    if re.match(r"^(?:set\s+(?:a\s+)?(?:timer|reminder)|remind\s+me|(?:timer|reminder)\s+(?:lagao|laga\s+do|set\s+karo))$", low):
        return _q("कितने मिनट का टाइमर या रिमाइंडर लगाऊँ?", "Kitne minute ka timer ya reminder lagaoon?", "For how many minutes, and what should I remind you?", "timer")
    if re.match(r"^(?:(?:google|youtube)\s+(?:par|pe)\s+)?(?:search(?:\s+karo|\s+kar\s+do)?|khojo)$|^google\s+search$|^youtube\s+search$", low):
        return _q("क्या सर्च करना है?", "Kya search karna hai?", "What would you like me to search for?", "search")
    if re.match(r"^(?:open\s+folder|folder\s+(?:kholo|open\s+karo))$", low):
        return _q("कौन सा फ़ोल्डर खोलूँ?", "Kaunsa folder kholoon?", "Which folder should I open?", "folder")
    if re.match(r"^(?:summarize|summarise)\s+(?:a\s+|the\s+|my\s+)?(?:file|pdf|doc|document)$|^(?:file|pdf)\s+summarize\s+karo$", low):
        return _q("कौन सी फ़ाइल समराइज़ करूँ?", "Kaunsi file summarize karoon?", "Which file should I summarize?", "file")
    return None


def combine_clarification_reply(
    original_text: str,
    slot: str,
    reply_text: str,
    *,
    app_index: AppIndex | None = None,
) -> str:
    """Merge a user's follow-up answer with the original incomplete request for clean re-routing."""
    orig = " ".join((original_text or "").split()).strip()
    rep = " ".join((reply_text or "").split()).strip(" .!?")
    if not rep:
        return orig
    low_rep = rep.lower()
    if slot == "message":
        if re.match(r"^(?:message|msg|send|whatsapp)\b", low_rep):
            return rep
        # Never prepend "message " onto standalone or screen-reading/Devanagari requests.
        if (
            _match_screen_qa(rep) is not None
            or re.search(r"(?:स्क्रीन|देखो|पढ़ो|रिस्पॉंस|रिप्लाई|\b(?:screen|window|read|explain|summarize|open|close|response|reply)\b)", rep, re.I)
            or len(rep.split()) >= 7
        ):
            return rep
        return f"message {rep}"
    if slot == "timer":
        if re.match(r"^(?:set\s+timer|remind\s+me)\b", low_rep):
            return rep
        if rep.isdigit():
            return f"set timer {rep} minutes"
        return f"set timer {rep}"
    if slot in {"spotify_song", "song", "music"} or (slot == "search" and "spotify" in orig.lower()):
        return f"play {rep} on spotify"
    if slot == "search":
        if "youtube" in orig.lower():
            return f"youtube {rep}"
        return f"search {rep}"
    if slot == "folder":
        return rep if "folder" in low_rep else f"open {rep} folder"
    if slot in {"file", "app"}:
        if re.match(r"^(?:open|find|summarize|launch|focus|switch\s+to)\b", low_rep):
            return rep
        # Strip trailing type hints like ", IDE" or " app" before checking installed apps.
        app_cand = re.sub(r"(?:,\s*|\s+)(?:ide|app|application|software|editor|program)\s*$", "", rep, flags=re.I).strip(" ,")
        if app_index is not None and app_cand:
            resolved_app = app_index.resolve_app(app_cand)
            if resolved_app is not None:
                return f"open {resolved_app.name}"
        if app_cand and re.fullmatch(r"anti[\s-]*gravity", app_cand, re.I):
            return "open Antigravity"
        # Preserve explicit PDF/document requests without unconditionally appending " pdf".
        if re.search(r"\b(?:pdf|docx?|xlsx?|pptx?|csv|txt)\b", low_rep) or re.search(r"\.[a-z0-9]{2,5}\b", low_rep):
            return f"open {rep}"
        return f"open {app_cand or rep}"
    if slot == "image_prompt":
        m_site = re.search(rf"\bon\s+({_AI_SITE_ALT})\b", orig, re.I)
        site = m_site.group(1) if m_site else "gemini"
        subj = _clean_image_subject(rep)
        return f"generate image of {subj} on {site}"
    if slot == "ui_number":
        num_words = {
            "one": "1", "first": "1", "pehla": "1", "pehle": "1", "ek": "1",
            "two": "2", "second": "2", "doosra": "2", "dusra": "2", "do": "2",
            "three": "3", "third": "3", "teesra": "3", "tisra": "3", "teen": "3",
            "four": "4", "fourth": "4", "chautha": "4", "chaar": "4",
            "five": "5", "fifth": "5", "paanch": "5", "panch": "5",
            "six": "6", "sixth": "6", "chhah": "6", "chhe": "6",
        }
        tok = low_rep.removeprefix("click ").removeprefix("number ").strip()
        if tok.isdigit():
            return f"click {tok}"
        if tok in num_words:
            return f"click {num_words[tok]}"
        return f"click {tok}"
    if slot == "message_body":
        header = re.sub(r"^(?:message|msg|whatsapp)\s+", "", orig, flags=re.I).strip()
        return f"message {header}: {rep}" if header else f"message {rep}"
    if slot == "job_select":
        num_words = {
            "one": "1", "first": "1", "pehla": "1",
            "two": "2", "second": "2", "doosra": "2", "dusra": "2",
            "three": "3", "third": "3", "teesra": "3",
            "four": "4", "fourth": "4",
            "five": "5", "fifth": "5",
        }
        tok = re.sub(r"^(?:open|select|job|number|#)\s+", "", low_rep).strip()
        if tok.isdigit():
            return f"open job {tok}"
        if tok in num_words:
            return f"open job {num_words[tok]}"
        if "fresher" in low_rep:
            return "all fresher jobs"
        if re.search(r"\b(?:cancel|stop|none|no)\b", low_rep):
            return "cancel application"
        return rep
    if slot == "job_role":
        m_plat = re.search(r"\bon\s+([a-z,]+)\b", orig, re.I)
        plat = (m_plat.group(1) if m_plat else "linkedin").split(",")[0]
        if re.search(r"\b(?:jobs?|openings?|roles?|internships?)\b", low_rep) and re.search(
            r"\b(?:find|search|linkedin|naukri|indeed|for|apply)\b", low_rep
        ):
            return rep
        m_loc = re.match(r"^(.+?)\s+(?:in|at)\s+([a-z ]{2,24})$", rep, re.I)
        if m_loc:
            return f"find {m_loc.group(1).strip()} jobs in {m_loc.group(2).strip()} on {plat}"
        role = re.sub(r"\s+(?:jobs?|openings?|internships?)$", "", rep, flags=re.I).strip()
        return f"find {role} jobs on {plat}"
    if slot in {"", "detail"}:
        # Never concatenate unrelated free-form text onto a vague multi-slot prompt.
        return rep
    return f"{orig} {rep}".strip()


def needs_screen_ocr_context(text: str) -> bool:
    """Return True when the utterance references visible work/errors/screen elements."""
    return bool(_SCREEN_CONTEXT_CUE_RE.search(text or ""))


class IntentRouter:
    """Routes voice/text commands into deterministic OS actions, multi-brain AI tools, or vision fallback."""

    def __init__(
        self,
        app_index: AppIndex | None = None,
        brain: AeroBrain | None = None,
        memory: MemoryStore | None = None,
    ) -> None:
        self.app_index = app_index or AppIndex()
        self.brain = brain or AeroBrain()
        self.memory = memory or MemoryStore()
        self._history: deque[tuple[str, str]] = deque(maxlen=4)
        self._recent_actions: deque[str] = deque(maxlen=6)
        self.last_reply_lang: str = "en"
        self.last_llm_unavailable: bool = False
        self.last_llm_error: str = ""
        self.last_app: str = ""
        self._last_app_fresh: bool = False
        self.last_folder: str = ""
        self.last_file: str = ""
        self.active_project: str = ""
        self.context: ConversationContext = ConversationContext()

    def remember_context(self, intents: list[Intent], *, ok: bool = True) -> None:
        """Track last opened app/folder/media/file/search/shortlist so follow-up pronouns resolve accurately."""
        if not ok:
            return
        for it in intents:
            k = it.kind
            t = (it.target or "").strip()
            if k != "wait_ms":
                self._recent_actions.append(f"{k}({t[:40]})" if t else k)
            if k in {"job_search", "site_search", "play_media", "email_draft", "office_ops", "open_folder", "open_url"}:
                # Unrelated task clears IDE freshness so stale Antigravity context isn't reused.
                if not (k == "open_url" and "antigravity" in t.lower()):
                    self._last_app_fresh = False
            if k in {"open_app", "focus_app"} and t:
                self.last_app = t
                self.context.last_app = t
                self._last_app_fresh = True
                if any(p in t.lower() for p in ("vlc", "mpv", "potplayer", "media player")):
                    self.context.last_player = "vlc" if "vlc" in t.lower() else t.lower()
            elif k == "ide_inspect":
                self.last_app = "Antigravity"
                self.context.last_app = "Antigravity"
                self._last_app_fresh = True
            elif k == "close_app" and t:
                if self.last_app and t.lower() in self.last_app.lower():
                    self.last_app = ""
                    self.context.last_app = ""
                    self._last_app_fresh = False
            elif k == "local_media_control":
                pl = str(it.args.get("player") or "").strip().lower()
                if pl:
                    self.context.last_player = pl
            elif k == "open_folder" and t:
                self.last_folder = t
                self.context.last_folder = t
            elif k == "play_media" and t:
                self.last_file = t
                self.context.last_file = t
                self.context.last_player = "vlc"
                p = Path(t)
                if p.parent.is_dir():
                    self.last_folder = str(p.parent)
                    self.context.last_folder = str(p.parent)
            elif k == "find_file" and t and ("\\" in t or "/" in t):
                self.last_file = t
                self.context.last_file = t
            elif k == "job_search" and t:
                self.context.last_search = {
                    "kind": "job_search",
                    "query": t,
                    "location": str(it.args.get("location") or ""),
                    "platforms": list(it.args.get("platforms") or ["linkedin"]),
                }
            elif k == "site_search" and t:
                self.context.last_search = {
                    "kind": "site_search",
                    "site": str(it.args.get("site") or t),
                    "query": str(it.args.get("query") or ""),
                }
            elif k == "mission_op" and it.args.get("op") == "start" and t:
                self.context.active_mission_id = t[:40]
            elif k == "open_url" and t:
                self.context.last_url = t

    def _next_media_in_last_folder(self) -> str | None:
        if not self.last_folder or not Path(self.last_folder).is_dir():
            return None
        exts = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".m4v", ".mp3", ".wav", ".flac", ".m4a"}
        try:
            files = sorted(
                (p for p in Path(self.last_folder).iterdir() if p.is_file() and p.suffix.lower() in exts),
                key=lambda p: p.name.lower(),
            )
        except OSError:
            return None
        if not files:
            return None
        if self.last_file:
            cur_name = Path(self.last_file).name.lower()
            for i, f in enumerate(files):
                if f.name.lower() == cur_name:
                    return str(files[i + 1]) if i + 1 < len(files) else None
        return str(files[0])

    def _match_open_and_check(self, text: str) -> list[Intent] | None:
        """Split compound 'open <app> and check' into ordered launch/verify/inspect steps."""
        raw = " ".join((text or "").replace("’", "'").split()).strip(" .!?,।")
        if not raw:
            return None
        m = re.match(
            r"^(?:open|launch|start|focus|switch\s+to)\s+(.+?)"
            r"(?:,\s*|\s+(?:and|aur|then|phir)\s+)"
            r"(?:check(?:\s+(?:it|this|that|result|status|output|latest(?:\s+response|\s+result)?|karo|kar\s+do))?|"
            r"see(?:\s+what\s+happened)?|dekho|batao|inspect(?:\s+it)?)$",
            raw,
            re.I,
        )
        if not m:
            return None
        app_raw = m.group(1).strip(" ,")
        app_cand = re.sub(r"(?:,\s*|\s+)(?:ide|app|application|software|editor|program)\s*$", "", app_raw, flags=re.I).strip(" ,")
        app = self.app_index.resolve_app(app_cand) if app_cand else None
        if app is None:
            return None
        steps: list[Intent] = [
            Intent(
                "open_app",
                target=app.name,
                args={"launch_target": app.launch_target, "source": app.source, "verify_window": True},
                raw_text=raw,
            ),
            Intent("wait_ms", target="800", args={"ms": 800}, raw_text="wait"),
        ]
        if "antigravity" in app.name.lower():
            steps.append(
                Intent(
                    "ide_inspect",
                    target="last_message",
                    args={"app": "antigravity", "mode": "last_message", "allow_cloud": False},
                    raw_text=raw,
                )
            )
        else:
            steps.append(Intent("screen_qa", target="read", args={"allow_cloud": False}, raw_text=raw))
        return steps

    def _match_contextual_result_inspect(self, text: str) -> Intent | None:
        """Resolve 'isme/iska/uska last result' strictly when recent app context is unambiguous and fresh."""
        raw = " ".join((text or "").replace("’", "'").split()).strip(" .!?,।")
        if not raw:
            return None
        low = raw.lower()
        rom_match = bool(
            re.search(
                r"\b(?:isme|is\s+mein|is\s+me|iska|iski|ispe|usme|us\s+mein|uska|uski|usi\s+ki)\b",
                low,
            )
            and re.search(
                r"\b(?:last|latest|recent|result|output|status|kya\s+hua|kya\s+aaya|kya\s+aya|response|reply|message)\b",
                low,
            )
        )
        hi_latest_result = bool(
            re.search(
                r"(?:लास्ट.*?(?:रिजल्ट|रिज़ल्ट|आउटपुट|जवाब|रिप्लाई|कमांड).*?(?:क्या\s+आया|क्या\s+हुआ|बताओ|दिखाओ|चेक))|"
                r"(?:(?:इसमें|इसके|उसमें|उसके|उसका|इसका).*?(?:लास्ट|लेटेस्ट|रिजल्ट|रिज़ल्ट|आउटपुट|क्या\s+हुआ|क्या\s+आया))",
                raw,
            )
        )
        if not (rom_match or hi_latest_result):
            return None
        # Only bind to Antigravity when context is explicitly fresh & unambiguous (never stale after app switch).
        last_low = (self.last_app or "").strip().lower()
        if self._last_app_fresh and "antigravity" in last_low:
            mode = "terminal" if re.search(r"\b(?:terminal|console|shell)\b|टर्मिनल", raw, re.I) else "last_message"
            return Intent(
                "ide_inspect",
                target=mode,
                args={"app": "antigravity", "mode": mode, "allow_cloud": False},
                raw_text=raw,
            )
        return None

    def _match_context_pronoun(self, text: str) -> Intent | None:
        s = " ".join((text or "").replace("’", "'").split()).strip(" .!?")
        if not s:
            return None
        low = s.lower()
        lang = self.last_reply_lang if self.last_reply_lang in {"hi", "hinglish", "en"} else "en"

        if re.match(r"^(?:resume|continue)\s+(?:it|that|this)$|^(?:isko|ise)\s+(?:resume|continue|chalu)\s*(?:karo|kar\s+do)?$", low):
            if self.context.last_player:
                return Intent("local_media_control", target="resume", args={"player": self.context.last_player}, raw_text=s)
            if self.context.active_mission_id:
                return Intent("mission_op", target="latest", args={"op": "resume", "task_id": ""}, raw_text=s)
            if self.context.last_file and Path(self.context.last_file).is_file():
                return Intent(
                    "play_media",
                    target=self.context.last_file,
                    args={"player_exe": self.app_index.resolve_vlc_exe(), "label": Path(self.context.last_file).name},
                    raw_text=s,
                )
            q = {"hi": "क्या रिज़्यूम करूँ — कोई वीडियो, गाना या मिशन?", "hinglish": "Kya resume karoon — koi video, song ya mission?", "en": "What should I resume — media playback or a paused mission?"}[lang]
            return Intent("ask_user", target=q, args={"slot": "detail", "original_text": s}, raw_text=s)

        if re.match(r"^(?:read\s+(?:this|it|that)|(?:isko|ise|yeh|ye)\s+(?:padho|padh\s+do|read\s+karo))$", low):
            return Intent("screen_qa", target="read", args={"prompt": s}, raw_text=s)

        if re.match(r"^(?:find|search|show)\s+more\s+(?:like\s+(?:this|that)|similar)(?:\s+ones?)?$|^aur\s+(?:aise|is\s+jaisa)\s+(?:dikhao|dhoondho|dhundho)$", low):
            ls = self.context.last_search or {}
            if ls.get("kind") == "job_search" and ls.get("query"):
                return Intent(
                    "job_search",
                    target=str(ls["query"]),
                    args={"location": str(ls.get("location") or ""), "platforms": list(ls.get("platforms") or ["linkedin"]), "more_like_last": True},
                    raw_text=s,
                )
            if ls.get("kind") == "site_search" and ls.get("site") and ls.get("query"):
                return Intent(
                    "site_search",
                    target=str(ls["site"]),
                    args={"site": str(ls["site"]), "query": str(ls["query"]), "more_like_last": True},
                    raw_text=s,
                )
            q = {"hi": "किस चीज़ के जैसे और परिणाम ढूँढूँ?", "hinglish": "Kis cheez ke jaise aur results dhoondhun?", "en": "What previous search or job role should I find more like?"}[lang]
            return Intent("ask_user", target=q, args={"slot": "search", "original_text": s}, raw_text=s)

        m_apply_ord = re.match(
            r"^(?:apply|prepare|open)\s+(?:to\s+|for\s+)?(?:the\s+)?(first|second|third|fourth|fifth|1st|2nd|3rd|4th|5th|pehla|pehli|dusra|dusri|doosra|teesra|teesri|[1-5])(?:\s+one|\s+job|\s+wala)?$",
            low,
        )
        if m_apply_ord:
            ord_map = {
                "first": 1, "1st": 1, "pehla": 1, "pehli": 1, "1": 1,
                "second": 2, "2nd": 2, "dusra": 2, "dusri": 2, "doosra": 2, "2": 2,
                "third": 3, "3rd": 3, "teesra": 3, "teesri": 3, "3": 3,
                "fourth": 4, "4th": 4, "4": 4,
                "fifth": 5, "5th": 5, "5": 5,
            }
            n = ord_map.get(m_apply_ord.group(1), 0)
            if n and (self.context.last_shortlist or (self.context.last_search or {}).get("kind") == "job_search"):
                return Intent("job_workflow", target=f"select:{n}", args={"op": "select", "index": n, "manual_submit": True}, raw_text=s)
            q = {"hi": "अभी कोई जॉब शॉर्टलिस्ट नहीं खुली है। पहले कौन सी जॉब ढूँढूँ?", "hinglish": "Abhi koi job shortlist active nahi hai. Pehle kaunsi jobs dhoondhun?", "en": "No active job shortlist found. Which role should I search first?"}[lang]
            return Intent("ask_user", target=q, args={"slot": "job_role", "original_text": s}, raw_text=s)

        if re.match(r"^(?:close\s+(?:it|that|this(?:\s+app)?)|(?:isko|ise|isey)\s+(?:close|band)\s*(?:karo|kar\s+do)?|इसे\s+बंद\s+करो)$", low):
            if self.last_app:
                app = self.app_index.resolve_app(self.last_app)
                if app:
                    procs = self.app_index.resolve_process_names(app)
                    if procs:
                        return Intent("close_app", target=app.name, args={"process_names": procs}, raw_text=s)
            q = {"hi": "कौन सा ऐप बंद करूँ?", "hinglish": "Kaunsa app band karoon?", "en": "Which app should I close?"}[lang]
            return Intent("ask_user", target=q, args={"slot": "detail", "original_text": "close"}, raw_text=s)

        if re.match(r"^(?:reopen|open\s+last|wapas\s+kholo)\s+folder$|^folder\s+wapas\s+kholo$|^last\s+folder\s+(?:kholo|open\s+karo)$", low):
            if self.last_folder and Path(self.last_folder).is_dir():
                return Intent("open_folder", target=self.last_folder, raw_text=s)
            q = {"hi": "कौन सा फ़ोल्डर खोलूँ?", "hinglish": "Kaunsa folder kholoon?", "en": "Which folder should I open?"}[lang]
            return Intent("ask_user", target=q, args={"slot": "folder", "original_text": "open folder"}, raw_text=s)

        if re.match(r"^(?:next|agla)\s+episode(?:\s+(?:chalao|chala\s+do|play(?:\s+karo)?))?$", low):
            nxt = self._next_media_in_last_folder()
            if nxt:
                return Intent(
                    "play_media",
                    target=nxt,
                    args={"player_exe": self.app_index.resolve_vlc_exe(), "label": Path(nxt).name},
                    raw_text=s,
                )

        m_proj = re.match(
            r"^(?:continue|resume)\s+(?:my\s+|the\s+)?(?:project\s+(.+?)|(.+?)\s+project|work|my\s+work)$|"
            r"^(?:mera|meri)\s+(?:(.+?)\s+project|project|kaam)\s+(?:continue|resume)\s+(?:karo|kar\s+do)$",
            low,
        )
        if m_proj:
            req_name = (m_proj.group(1) or m_proj.group(2) or m_proj.group(3) or "").strip()
            req_name = re.sub(r"\s+from\s+where.*$", "", req_name, flags=re.I).strip()
            proj = self.memory.get_project(req_name) if req_name else None
            if proj is None and not req_name:
                rows = self.memory.list_projects(limit=1)
                proj = rows[0] if rows else None
            if proj:
                self.active_project = str(proj.get("name") or "")
                last_t = str(proj.get("last_task") or "").strip() or "none saved"
                nxt_s = str(proj.get("next_step") or "").strip() or "continue where you left off"
                msg = {
                    "hi": f"प्रोजेक्ट '{self.active_project}': पिछला काम '{last_t}' था। अगला कदम: {nxt_s}।",
                    "hinglish": f"Project '{self.active_project}': pichla kaam '{last_t}' tha. Next step: {nxt_s}.",
                    "en": f"Project '{self.active_project}': last task was '{last_t}'. Next step: {nxt_s}.",
                }[lang]
                return Intent("answer", target=msg, raw_text=s)
            if req_name:
                q = {
                    "hi": f"'{req_name}' प्रोजेक्ट सेव नहीं मिला। क्या इसे अभी नया सेव करूँ या क्या काम करना है?",
                    "hinglish": f"'{req_name}' project saved nahi mila. Kya aage kya kaam karna hai batayein?",
                    "en": f"No saved checkpoint for project '{req_name}'. What would you like to work on next?",
                }[lang]
                return Intent("ask_user", target=q, args={"slot": "detail", "original_text": s}, raw_text=s)
        return None

    def remember(self, user_text: str, outcome: str, *, app: str = "") -> None:
        u = " ".join((user_text or "").split())[:120]
        o = " ".join((outcome or "").split())[:140]
        if u and not u.lower().startswith(("set key ", "save key ")):
            self._history.append((u, o))
            self.memory.log_episode(u, o, app=app)

    def _build_llm_context(self, query: str = "") -> str:
        parts: list[str] = []
        fg_is_sensitive = False
        try:
            from .visual_target import is_sensitive_window

            fg_title, labels = get_screen_context(max_labels=12, timeout_s=0.9)
            if fg_title and is_sensitive_window(fg_title):
                fg_is_sensitive = True
                parts.append("Active window: [sensitive window redacted]")
            else:
                if fg_title:
                    parts.append(f"Active window: {fg_title[:70]}")
                if labels:
                    parts.append("Visible controls: " + ", ".join(labels[:10]))
        except Exception:
            pass
        if needs_screen_ocr_context(query) and not fg_is_sensitive:
            try:
                from .visual_target import is_sensitive_window

                _t, ocr_txt = read_screen_text(max_chars=900, timeout_s=1.8)
                if _t and is_sensitive_window(_t):
                    fg_is_sensitive = True
                elif ocr_txt:
                    from .audit import fence_untrusted_text

                    fenced_ocr = fence_untrusted_text("SCREEN_OCR", ocr_txt, max_chars=900)
                    parts.append(fenced_ocr)
            except Exception:
                pass
        mem_ctx = self.memory.format_context(query, fact_limit=5, ep_limit=3)
        if mem_ctx:
            parts.append(mem_ctx)
        try:
            from .learning import LearningEngine

            learn_ctx = LearningEngine(self.memory).format_approved_context(max_chars=220)
            if learn_ctx:
                parts.append(learn_ctx)
        except Exception:
            pass
        if self._history:
            hist = " | ".join(f"{u} -> {o}" for u, o in self._history)
            parts.append(f"Session turns: {hist[:220]}")
        ctx_bits = []
        if self.last_app:
            ctx_bits.append(f"last_app={self.last_app}")
        if self.last_folder:
            ctx_bits.append(f"last_folder={self.last_folder}")
        if self.last_file:
            ctx_bits.append(f"last_file={Path(self.last_file).name}")
        if self.active_project:
            ctx_bits.append(f"active_project={self.active_project}")
        if ctx_bits:
            parts.append("Session context: " + ", ".join(ctx_bits))
        if self._recent_actions:
            parts.append("Recent actions executed: " + ", ".join(self._recent_actions))
        try:
            from .mcp_client import compact_tool_prompt

            mcp_ctx = compact_tool_prompt(max_chars=1000)
            if mcp_ctx:
                parts.append("MCP tools (cached):\n" + mcp_ctx)
        except Exception:
            pass
        return "\n".join(parts)

    def route(self, text: str, *, _macro_depth: int = 0) -> list[Intent]:
        self.last_reply_lang = detect_reply_language(text)
        if _macro_depth == 0:
            self.last_llm_unavailable = False
            self.last_llm_error = ""
        woke, trailing_cmd = match_wake_phrase(text)
        if woke:
            if not trailing_cmd:
                return [Intent("control", target="wake_voice", raw_text="wake")]
            text = trailing_cmd

        brain_cfg = _match_brain_config(text)
        if brain_cfg is not None:
            return [brain_cfg]

        sp_it = _match_spotify_song(text, reply_lang=self.last_reply_lang, app_index=self.app_index)
        if sp_it is not None:
            return [sp_it]

        mem_it = _match_memory_intent(text, self.memory)
        if mem_it is not None:
            return [mem_it]

        ag_ctx = bool(self._last_app_fresh and "antigravity" in (self.last_app or "").lower())
        ide_relay_raw = _match_ide_relay(text, allow_implicit_antigravity=ag_ctx)
        if ide_relay_raw is not None:
            return [ide_relay_raw]

        ide_raw = _match_ide_inspect(text)
        if ide_raw is not None:
            return [ide_raw]

        open_chk = self._match_open_and_check(text)
        if open_chk is not None:
            return open_chk

        ctx_res = self._match_contextual_result_inspect(text)
        if ctx_res is not None:
            return [ctx_res]

        dc_raw = _match_dev_copilot(text)
        if dc_raw is not None:
            return [dc_raw]

        # Match conversational screen-message & reply-draft requests on RAW text so Devanagari stays intact.
        sq_raw = _match_screen_qa(text)
        if sq_raw is not None:
            return [sq_raw]

        if is_unclear_transcript(text):
            return []
        cleaned = normalize_spoken(text)
        if not cleaned or is_unclear_transcript(cleaned):
            return []
        ctrl_prio = _match_compound_control_priority(self._split_compound(cleaned), cleaned)
        if ctrl_prio is not None:
            return ctrl_prio

        # Custom voice shortcut/macro & approved learned alias expansion (guarded against recursive cycles)
        if _macro_depth == 0:
            macro_hit = self.memory.resolve_macro(cleaned)
            if macro_hit is not None:
                expanded = self.route(macro_hit[1], _macro_depth=1)
                return [Intent(it.kind, target=it.target, args={**it.args, "macro_key": macro_hit[0]}, confirm=it.confirm, raw_text=it.raw_text) for it in expanded]
            try:
                from .learning import LearningEngine

                alias_hit = LearningEngine(self.memory).resolve_approved_alias(cleaned)
                if alias_hit is not None:
                    return self.route(alias_hit[1], _macro_depth=1)
            except Exception:
                pass
            # Explicit user correction/feedback proposals (always saved as pending — never auto-approved).
            m_corr = re.match(
                r"^(?:no[, ]+\s*i\s+meant|galat\s+tha[, ]+\s*(?:mera\s+matlab)?)\s+(.+)$",
                cleaned,
                re.I,
            )
            if m_corr and self._history:
                target_cmd = m_corr.group(1).strip(" .!?")
                prev_utt = self._history[-1][0]
                return [
                    Intent(
                        "learn",
                        target="propose_correction",
                        args={"source": prev_utt, "target": target_cmd},
                        raw_text=cleaned,
                    )
                ]
            if re.match(r"^(?:good\s+job|nice\s+work|well\s+done|shabash|bahut\s+badhiya)$", cleaned, re.I) and self._history:
                return [
                    Intent(
                        "learn",
                        target="feedback",
                        args={"rating": 1, "task": self._history[-1][0], "outcome": self._history[-1][1]},
                        raw_text=cleaned,
                    )
                ]
            if re.match(r"^(?:that\s+was\s+wrong|wrong\s+action|galat\s+hua|yeh\s+galat\s+tha)$", cleaned, re.I) and self._history:
                return [
                    Intent(
                        "learn",
                        target="feedback",
                        args={"rating": -1, "task": self._history[-1][0], "outcome": self._history[-1][1]},
                        raw_text=cleaned,
                    )
                ]

        jw_it = _match_job_workflow(cleaned, reply_lang=self.last_reply_lang)
        if jw_it is not None:
            return jw_it
        parts_jb = self._split_compound(cleaned)
        starts_with_app_open = len(parts_jb) > 1 and bool(
            re.search(
                r"\b(?:kholo|kholu|kolo|khol\s+do|open\s+karo|launch\s+karo|start\s+karo)\s*$",
                parts_jb[0].strip(),
                re.I,
            )
        )
        if (
            not starts_with_app_open
            and re.search(r"\b(?:linkedin|naukri|indeed)\b", cleaned, re.I)
            and not re.match(r"^(?:open|close|launch|start|quit)\b", cleaned, re.I)
        ):
            jb_direct = _match_job_search(text)
            if jb_direct is not None and jb_direct.kind == "job_search":
                return [jb_direct]

        # Deterministic honesty guard (must precede 'auto ...' goal_task prefix!).
        if re.search(
            r"\b(?:why\s+manually|auto[- ]?apply|apply\s+automatically|bulk\s+apply|apply\s+(?:to\s+)?all|khud\s+apply\s+karo)\b",
            cleaned.lower(),
        ):
            msg = (
                "अकाउंट सेफ्टी और CAPTCHA की वजह से मैं खुद से ऑटो-अप्लाई या बल्क-अप्लाई नहीं करता। एक जॉब खोलकर बोलो 'prefill this job' — मैं फॉर्म भर दूँगा, सबमिट आप खुद करें।"
                if self.last_reply_lang == "hi"
                else (
                    "Account safety aur CAPTCHA risk ki wajah se main auto-apply ya bulk-apply nahi karta. Koi ek job khol kar bolo 'prefill this job' — main form bhar dunga, final submit aap khud review karke karo."
                    if self.last_reply_lang == "hinglish"
                    else "I don't auto-submit or bulk-apply to jobs because it risks account bans and misses screening questions or CAPTCHAs. Open one listing and say 'prefill this job', and I'll fill the draft for you to review and submit."
                )
            )
            return [Intent("answer", target=msg, raw_text=cleaned)]

        # Explicit closed-loop long-task prefix ("goal ...", "auto ...", "step by step ...", "long task ...")
        m_goal = re.match(r"^(?:goal|auto|long\s+task|step\s+by\s+step)[:,\s]+(.+)$", cleaned, re.I)
        if m_goal:
            g = m_goal.group(1).strip()
            if g:
                return [Intent("goal_task", target=g, args={"max_turns": 12}, raw_text=cleaned)]

        if _SLEEP_VOICE_RE.match(cleaned) and cleaned.lower() not in {"stop listening"} and "band" not in cleaned.lower() and "rok" not in cleaned.lower():
            return [Intent("control", target="sleep_voice", raw_text=cleaned)]

        if _EXIT_VOICE_RE.match(cleaned):
            return [Intent("control", target="exit_voice", raw_text=cleaned)]

        if _WAIT_HOLD_RE.match(cleaned.lower()):
            msg = "ठीक है, रुक रहा हूँ।" if self.last_reply_lang == "hi" else ("Theek hai, ruk raha hoon." if self.last_reply_lang == "hinglish" else "Okay, waiting. Say a command whenever you're ready.")
            return [Intent("answer", target=msg, raw_text=redact_spoken_secrets(cleaned))]
        if _SPOKEN_SECRET_RE.search(cleaned) or _ENTER_SECRET_CMD_RE.search(cleaned):
            msg = "सुरक्षा के लिए मैं पासवर्ड, PIN या OTP टाइप या स्टोर नहीं करता।" if self.last_reply_lang == "hi" else ("Safety ke liye main password, PIN ya OTP type ya store nahi karta." if self.last_reply_lang == "hinglish" else "For your safety, I never enter, store, or forward passwords, PINs, or OTPs.")
            return [Intent("answer", target=msg, raw_text=redact_spoken_secrets(cleaned))]
        miss_fast = _match_mission_op(cleaned)
        if miss_fast is not None:
            return [miss_fast]
        has_compound = len(self._split_compound(cleaned)) > 1
        if not has_compound:
            js_fast = _match_job_search(cleaned)
            if js_fast is not None and js_fast.kind == "job_search":
                return [js_fast]
        cal_fast = _match_calendar_op(cleaned)
        if cal_fast is not None:
            return [cal_fast]
        ai_web = _match_ai_web_task(cleaned, reply_lang=self.last_reply_lang)
        if ai_web is not None:
            return ai_web
        rec_it = _match_recording_task(self, cleaned)
        if rec_it is not None:
            return rec_it
        gj_it = _match_greeting_or_job_portal(cleaned, reply_lang=self.last_reply_lang)
        if gj_it is not None:
            return gj_it
        if _COMPOUND_SHUTDOWN_RE.search(cleaned):
            return [Intent("control", target="shutdown", confirm=True, raw_text=cleaned)]
        if _COMPOUND_RESTART_RE.search(cleaned):
            return [Intent("control", target="restart", confirm=True, raw_text=cleaned)]
        if cleaned.lower() in {"lock screen", "lock pc", "lock computer", "lock windows", "screen lock karo", "pc lock karo"}:
            return [Intent("control", target="lock", raw_text=cleaned)]
        if cleaned.lower() in {"mute voice", "mute assistant", "silent mode", "stop speaking", "bolna band karo", "chup ho jao"}:
            return [Intent("control", target="tts_off", raw_text=cleaned)]
        if cleaned.lower() in {"unmute voice", "unmute assistant", "speak replies", "assistant voice on", "bolna shuru karo", "awaz shuru karo"}:
            return [Intent("control", target="tts_on", raw_text=cleaned)]

        # Split compound "open X and type Y" / "crome open kar ke work profile khol kar youtube par video chalo" safely.
        parts = self._split_compound(cleaned)
        if len(parts) > 1:
            sub_lists: list[list[Intent]] = []
            for idx, part in enumerate(parts):
                if re.match(r"^(?:prepare|make|create|save|build|organize|organise)\s+(?:a\s+|the\s+)?(?:job\s+)?shortlist$", part.strip(), re.I):
                    # Attach shortlist flag cleanly to a preceding job_search in the same compound command.
                    attached = False
                    for prev_i in range(len(sub_lists) - 1, -1, -1):
                        prev_sub = sub_lists[prev_i]
                        for j, pit in enumerate(prev_sub):
                            if pit.kind == "job_search":
                                prev_sub[j] = Intent(
                                    pit.kind,
                                    target=pit.target,
                                    args={**pit.args, "shortlist": True},
                                    confirm=pit.confirm,
                                    raw_text=cleaned,
                                )
                                attached = True
                                break
                        if attached:
                            break
                    if attached:
                        continue
                sub = self._route_single(part)
                if not sub or any(i.kind == "vision_task" for i in sub):
                    if len(parts) == 2:
                        folder_chain = self._resolve_folder_chain(parts[0], parts[1], raw_text=cleaned)
                        if folder_chain:
                            return folder_chain
                    if sub_lists:
                        tail = ", ".join(parts[idx:])
                        if _ORDINAL_CLICK_GOAL_RE.search(tail) or re.search(r"\b(?:click|scroll)\b", tail, re.I):
                            return self._build_hybrid_prefix_goal(parts, cleaned)
                    return self._vision_or_empty(cleaned)
                sub_lists.append(sub)

            if len(sub_lists) == 2 and len(sub_lists[0]) == 1 and len(sub_lists[1]) == 1:
                first, second = sub_lists[0][0], sub_lists[1][0]
                if first.kind == "open_app" and "vlc" in first.target.lower() and second.kind == "play_media":
                    return [second]
                if first.kind == "open_folder" and second.kind == "open_folder":
                    try:
                        p1, p2 = Path(first.target).resolve(), Path(second.target).resolve()
                        if p2 == p1 or p2.is_relative_to(p1):
                            return [second]
                    except OSError:
                        pass
                    if re.match(r"^(?:go\s+to|navigate\s+to)\b", parts[0], re.I):
                        folder_chain = self._resolve_folder_chain(parts[0], parts[1], raw_text=cleaned)
                        if folder_chain:
                            return folder_chain
                if first.kind == "open_folder" and second.kind == "play_media":
                    folder_media = self.app_index.resolve_media(parts[1].removeprefix("play ").strip(), folder=first.target)
                    if folder_media:
                        second = Intent(
                            "play_media",
                            target=folder_media,
                            args={"player_exe": self.app_index.resolve_vlc_exe(), "label": Path(folder_media).name},
                            raw_text=parts[1],
                        )
                    return [first, Intent("wait_ms", args={"ms": 400}, raw_text=parts[0]), second]

            merged = self._merge_browser_steps(sub_lists)
            intents: list[Intent] = []
            for idx, sub in enumerate(merged):
                intents.extend(sub)
                if idx < len(merged) - 1 and any(i.kind in {"open_app", "open_url", "open_folder"} for i in sub):
                    intents.append(Intent("wait_ms", args={"ms": 1100}, raw_text=cleaned))
            return intents

        return self._route_single(cleaned)

    def _explorer_base_dirs(self) -> list[str]:
        try:
            title = get_foreground_title()
        except Exception:
            return []
        hit = self.app_index.explorer_dir_from_title(title)
        return [hit] if hit else []

    def _strip_folder_nav_clause(self, clause: str) -> str:
        s = (clause or "").strip(" ,.!?;:")
        s = re.sub(
            r"^(?:go\s+to|open(?:\s+up)?|launch|enter|navigate\s+to|switch\s+to|kholo|khol(?:\s+do)?|jao)\s+",
            "",
            s,
            flags=re.I,
        ).strip()
        s = re.sub(
            r"\s+(?:kholo|khol(?:\s+do)?|open(?:\s+karo?)?|me|mein\s+jao|jao|par\s+jao)$",
            "",
            s,
            flags=re.I,
        ).strip()
        s = re.sub(r"\s+folders?$", "", s, flags=re.I).strip()
        return s

    def _resolve_folder_chain(self, part_a: str, part_b: str, *, raw_text: str) -> list[Intent]:
        """Resolve 2-part folder navigation like 'Go to demon school, open Seizan 3 folder'."""
        joined_low = f"{part_a} {part_b}".lower()
        if not (
            re.search(r"\bfolders?\b", joined_low)
            or re.match(r"^(?:go\s+to|open|enter|navigate\s+to)\b", part_a.strip(), re.I)
        ):
            return []
        # Never hijack obvious multi-app or browser/UI commands.
        if re.search(r"\b(?:chrome|brave|edge|firefox|notepad|whatsapp|youtube|profile|click|scroll|type|message|play)\b", joined_low):
            return []
        clean_a = self._strip_folder_nav_clause(part_a)
        clean_b = self._strip_folder_nav_clause(part_b)
        if not clean_a or not clean_b:
            return []
        base_dirs = self._explorer_base_dirs()

        # Case 1: parent directory exists and child is a real subfolder inside it.
        dir_a = self.app_index.resolve_folder(clean_a, search_subdirs=True, base_dirs=base_dirs)
        if dir_a:
            child = self.app_index.resolve_folder(
                clean_b,
                search_subdirs=True,
                base_dirs=[dir_a],
                include_default_roots=False,
            )
            if child:
                try:
                    if Path(child).resolve().is_relative_to(Path(dir_a).resolve()):
                        return [Intent("open_folder", target=child, raw_text=raw_text)]
                except OSError:
                    pass

        # Case 2: combined phrase names one folder (e.g. 'Welcome to Demon School ... S03').
        combined = self.app_index.resolve_folder(f"{clean_a} {clean_b}", search_subdirs=True, base_dirs=base_dirs)
        if combined:
            return [Intent("open_folder", target=combined, raw_text=raw_text)]
        return []

    def _is_browser_open(self, intent: Intent) -> str | None:
        if intent.kind != "open_app":
            return None
        return (
            self.app_index.canonical_browser(str(intent.args.get("browser") or ""))
            or self.app_index.canonical_browser(str(intent.args.get("launch_target") or ""))
            or self.app_index.canonical_browser(intent.target)
        )

    def _merge_browser_steps(self, sub_lists: list[list[Intent]]) -> list[list[Intent]]:
        """Collapse adjacent browser launch + Chrome profile + open_url steps into one clean launch."""
        out: list[list[Intent]] = []
        i = 0
        while i < len(sub_lists):
            cur = sub_lists[i]
            if len(cur) == 1 and cur[0].kind == "open_app":
                c0 = cur[0]
                b0 = self._is_browser_open(c0)
                if b0 and i + 1 < len(sub_lists) and len(sub_lists[i + 1]) == 1:
                    nxt = sub_lists[i + 1][0]
                    if nxt.kind == "open_app" and nxt.args.get("profile_dir") and not c0.args.get("profile_dir"):
                        sub_lists[i + 1] = [nxt]
                        i += 1
                        continue
                    if nxt.kind == "open_url":
                        browser_exe = (
                            str(c0.args.get("browser_exe") or "")
                            or self.app_index.resolve_browser_exe(str(c0.args.get("launch_target") or ""))
                            or self.app_index.resolve_browser_exe(b0)
                        )
                        merged_args = dict(nxt.args)
                        merged_args["browser"] = c0.args.get("browser") or c0.target
                        if browser_exe:
                            merged_args["browser_exe"] = browser_exe
                        if c0.args.get("profile_dir"):
                            merged_args["profile_dir"] = c0.args["profile_dir"]
                            merged_args["profile_name"] = c0.args.get("profile_name", "")
                        out.append([Intent("open_url", target=nxt.target, args=merged_args, raw_text=nxt.raw_text)])
                        i += 2
                        continue
            out.append(cur)
            i += 1
        return out

    def _chrome_profile_intent(self, raw_profile_query: str, raw_text: str) -> Intent | None:
        hit = self.app_index.resolve_chrome_profile(raw_profile_query)
        chrome_exe = self.app_index.resolve_browser_exe("google chrome")
        if hit is None or not chrome_exe:
            return None
        pdir, disp = hit
        return Intent(
            "open_app",
            target=f"Google Chrome ({disp})",
            args={
                "launch_target": chrome_exe,
                "source": "chrome_profile",
                "browser": "Google Chrome",
                "browser_exe": chrome_exe,
                "profile_dir": pdir,
                "profile_name": disp,
            },
            raw_text=raw_text,
        )

    def _build_hybrid_prefix_goal(self, parts: list[str], cleaned: str) -> list[Intent]:
        """Run leading deterministic clauses and hand remaining dynamic UI clauses to goal_task."""
        prefix_subs: list[list[Intent]] = []
        split_idx = 0
        for idx, part in enumerate(parts):
            sub = self._route_single(part)
            if not sub or any(i.kind == "vision_task" for i in sub):
                break
            prefix_subs.append(sub)
            split_idx = idx + 1
        if not prefix_subs or split_idx >= len(parts):
            return []
        merged = self._merge_browser_steps(prefix_subs)
        hybrid_out: list[Intent] = []
        for sub in merged:
            hybrid_out.extend(sub)
            if any(i.kind in {"open_app", "open_url", "open_folder"} for i in sub):
                hybrid_out.append(Intent("wait_ms", args={"ms": 1400}, raw_text=cleaned))
        tail_goal = ", ".join(parts[split_idx:])
        hybrid_out.append(
            Intent("goal_task", target=tail_goal, args={"max_turns": 12, "context": cleaned}, raw_text=cleaned)
        )
        return hybrid_out

    def _match_open_site_in_browser(self, text: str) -> Intent | None:
        from .app_index import WEBSITE_SHORTCUTS

        s = " ".join((text or "").replace("’", "'").split()).strip(" .!?,।")
        low = s.lower()
        site_map: dict[str, tuple[str, str]] = {
            k: (v, k.title()) for k, v in WEBSITE_SHORTCUTS.items()
        }
        site_map.update(_SITE_IN_BROWSER_URLS)
        sites_alt = "|".join(re.escape(k) for k in sorted(site_map.keys(), key=len, reverse=True))
        browsers_alt = "|".join(sorted(_BROWSER_ALIASES.keys(), key=len, reverse=True))

        # Ambiguous generic "open linkedin in browser" when multiple browsers are installed.
        m_amb = re.match(rf"^(?:open|launch|go\s+to)\s+({sites_alt})\s+(?:in|on|with)\s+(?:a\s+|the\s+)?browser$", low)
        if m_amb:
            installed = [disp for disp, q in (("Chrome", "google chrome"), ("Edge", "microsoft edge"), ("Brave", "brave")) if self.app_index.resolve_browser_exe(q)]
            if len(installed) >= 2:
                s_lbl = site_map[m_amb.group(1)][1]
                return Intent(
                    "ask_user",
                    target=f"Which browser should I open {s_lbl} in — {', '.join(installed)}?",
                    args={"slot": "browser", "original_text": f"open {m_amb.group(1)}"},
                    raw_text=s,
                )

        m_prep = (
            re.match(rf"^(?:open|launch|go\s+to)\s+({sites_alt})\s+(?:in|on|with)\s+({browsers_alt})(?:\s+browser)?$", low)
            or re.match(rf"^({browsers_alt})(?:\s+browser)?\s+(?:mein|me|in|par|pe)\s+({sites_alt})\s+(?:kholo|khol\s+do|open(?:\s+karo|\s+kar\s+do)?)$", low)
            or re.match(rf"^({sites_alt})\s+(?:ko\s+)?({browsers_alt})(?:\s+browser)?\s+(?:mein|me|in|par|pe)\s+(?:kholo|khol\s+do|open(?:\s+karo|\s+kar\s+do)?)$", low)
        )
        m = m_prep or re.match(rf"^(?:open|launch)\s+(?:in\s+)?({sites_alt})\s+({browsers_alt})(?:\s+browser)?(?:\s+(?:karo|kholo))?$", low)
        if not m:
            return None
        g1, g2 = m.group(1), m.group(2)
        if g1 in site_map:
            site_k, br_k = g1, g2
        else:
            br_k, site_k = g1, g2
        # Never mistake app names like "launch Google Chrome" or "open Microsoft Edge" for site-in-browser.
        if not m_prep and (site_k, br_k) in {("google", "chrome"), ("microsoft", "edge")}:
            return None
        url, label = site_map[site_k]
        b_disp, b_query = _BROWSER_ALIASES[br_k]
        b_exe = self.app_index.resolve_browser_exe(b_query)
        args: dict[str, Any] = {"label": label, "browser": b_disp}
        if b_exe:
            args["browser_exe"] = b_exe
        return Intent("open_url", target=url, args=args, raw_text=s)

    def _fast_path(self, text: str) -> list[Intent]:
        """Exact short deterministic commands that skip LLM latency (<1 ms)."""
        sp_raw = _match_spotify_song(text, reply_lang=self.last_reply_lang, app_index=self.app_index)
        if sp_raw is not None:
            return [sp_raw]
        cleaned = normalize_spoken(text)
        if not cleaned or is_unclear_transcript(cleaned):
            return []
        low = cleaned.lower().strip()
        ctrl_prio = _match_compound_control_priority(self._split_compound(cleaned), cleaned)
        if ctrl_prio is not None:
            return ctrl_prio
        if _SLEEP_VOICE_RE.match(cleaned) and low not in {"stop listening"} and "band" not in low and "rok" not in low:
            return [Intent("control", target="sleep_voice", raw_text=cleaned)]
        if _EXIT_VOICE_RE.match(cleaned):
            return [Intent("control", target="exit_voice", raw_text=cleaned)]
        rl_it = _match_reply_lang_pref(cleaned)
        if rl_it is not None:
            self.last_reply_lang = str(rl_it.args.get("set_reply_lang") or self.last_reply_lang)
            return [rl_it]
        sb_it = self._match_open_site_in_browser(cleaned)
        if sb_it is not None:
            return [sb_it]
        ag_ctx = bool(self._last_app_fresh and "antigravity" in (self.last_app or "").lower())
        ide_relay_fast = _match_ide_relay(text, allow_implicit_antigravity=ag_ctx)
        if ide_relay_fast is not None:
            return [ide_relay_fast]
        sq_it = _match_screen_qa(cleaned)
        if sq_it is not None and sq_it.target in {"read", "read_message", "draft_reply", "explain", "summarize"}:
            return [sq_it]
        if _WAIT_HOLD_RE.match(low):
            msg = "ठीक है, रुक रहा हूँ।" if self.last_reply_lang == "hi" else ("Theek hai, ruk raha hoon." if self.last_reply_lang == "hinglish" else "Okay, waiting. Say a command whenever you're ready.")
            return [Intent("answer", target=msg, raw_text=redact_spoken_secrets(cleaned))]
        if _SPOKEN_SECRET_RE.search(cleaned) or _ENTER_SECRET_CMD_RE.search(cleaned):
            msg = "सुरक्षा के लिए मैं पासवर्ड, PIN या OTP टाइप या स्टोर नहीं करता।" if self.last_reply_lang == "hi" else ("Safety ke liye main password, PIN ya OTP type ya store nahi karta." if self.last_reply_lang == "hinglish" else "For your safety, I never enter, store, or forward passwords, PINs, or OTPs.")
            return [Intent("answer", target=msg, raw_text=redact_spoken_secrets(cleaned))]
        jw_fast = _match_job_workflow(cleaned, reply_lang=self.last_reply_lang)
        if jw_fast is not None:
            return jw_fast
        # Deterministic honesty guard: never promise silent auto-submit or bulk job applications.
        if re.search(
            r"\b(?:why\s+manually|auto[- ]?apply|apply\s+automatically|bulk\s+apply|apply\s+(?:to\s+)?all|khud\s+apply\s+karo)\b",
            low,
        ):
            msg = (
                "अकाउंट सेफ्टी और CAPTCHA की वजह से मैं खुद से ऑटो-अप्लाई या बल्क-अप्लाई नहीं करता। एक जॉब खोलकर बोलो 'prefill this job' — मैं फॉर्म भर दूँगा, सबमिट आप खुद करें।"
                if self.last_reply_lang == "hi"
                else (
                    "Account safety aur CAPTCHA risk ki wajah se main auto-apply ya bulk-apply nahi karta. Koi ek job khol kar bolo 'prefill this job' — main form bhar dunga, final submit aap khud review karke karo."
                    if self.last_reply_lang == "hinglish"
                    else "I don't auto-submit or bulk-apply to jobs because it risks account bans and misses screening questions or CAPTCHAs. Open one listing and say 'prefill this job', and I'll fill the draft for you to review and submit."
                )
            )
            return [Intent("answer", target=msg, raw_text=cleaned)]
        js_fast = _match_job_search(cleaned)
        if js_fast is not None and js_fast.kind == "job_search":
            return [js_fast]
        cal_fast = _match_calendar_op(cleaned)
        if cal_fast is not None:
            return [cal_fast]
        ai_web = _match_ai_web_task(cleaned, reply_lang=self.last_reply_lang)
        if ai_web is not None:
            return ai_web
        rec_it = _match_recording_task(self, cleaned)
        if rec_it is not None:
            return rec_it
        gj_it = _match_greeting_or_job_portal(cleaned, reply_lang=self.last_reply_lang)
        if gj_it is not None:
            return gj_it
        if _COMPOUND_SHUTDOWN_RE.search(cleaned):
            return [Intent("control", target="shutdown", confirm=True, raw_text=cleaned)]
        if _COMPOUND_RESTART_RE.search(cleaned):
            return [Intent("control", target="restart", confirm=True, raw_text=cleaned)]
        if low in {"lock screen", "lock pc", "lock computer", "lock windows", "screen lock karo", "pc lock karo"}:
            return [Intent("control", target="lock", raw_text=cleaned)]
        if low in {"mute voice", "mute assistant", "silent mode", "stop speaking", "bolna band karo", "chup ho jao"}:
            return [Intent("control", target="tts_off", raw_text=cleaned)]
        if low in {"unmute voice", "unmute assistant", "speak replies", "assistant voice on", "bolna shuru karo", "awaz shuru karo"}:
            return [Intent("control", target="tts_on", raw_text=cleaned)]

        # Only short single-clause exact commands bypass the LLM; everything else goes LLM-first.
        if len(cleaned.split()) > 5 or len(self._split_compound(cleaned)) > 1:
            return []
        if re.search(r"\b(?:and|aur|karke|kar\s+ke|kholkar|then|profile|why|how|check|explain|what\s+is)\b", low):
            return []
        if _DEVANAGARI_WORD_RE.search(text or "") and len(cleaned.split()) > 3:
            return []
        # Never fast-path conversational "write code" / "write prompt" into literal typing.
        if re.match(r"^(?:write|type)\s+", low) and not re.search(r"['\"]", cleaned):
            return []
        # Never fast-path Hinglish WhatsApp/message sentences or YouTube UI click goals.
        if _ORDINAL_CLICK_GOAL_RE.search(low) or "message" in low or "whatsapp" in low:
            if not re.match(r"^(?:open|close|focus)\s+whatsapp$", low):
                return []
        sub = self._route_single(cleaned)
        if len(sub) == 1 and sub[0].kind in _FAST_PATH_KINDS:
            if sub[0].kind == "answer" and not re.match(r"^(?:calculate|calc|\d)", low):
                return []
            return sub
        return []

    def route_with_llm(self, text: str, *, llm_url: str = "http://127.0.0.1:11434/api/chat", model: str = "qwen3.5:2b") -> list[Intent]:
        """LLM-first routing with lossless raw-text preservation and consistent Priority 0-6 ordering."""
        orig_text = redact_spoken_secrets(text or "")
        self.last_reply_lang = detect_reply_language(text)
        self.last_llm_unavailable = False
        self.last_llm_error = ""
        woke, trailing_cmd = match_wake_phrase(text)
        if woke:
            if not trailing_cmd:
                return [Intent("control", target="wake_voice", raw_text="wake")]
            text = trailing_cmd
            orig_text = redact_spoken_secrets(text)

        # Priority 0: Safety, session controls, brain config (never shadowed by macros/LLM).
        brain_cfg = _match_brain_config(text)
        if brain_cfg is not None:
            return [brain_cfg]
        if is_unclear_transcript(text):
            return []
        cleaned = normalize_spoken(text)
        if not cleaned or is_unclear_transcript(cleaned):
            return []
        ctrl_prio = _match_compound_control_priority(self._split_compound(cleaned), orig_text)
        if ctrl_prio is not None:
            return ctrl_prio

        # Exact user-approved macros & learned aliases run before general regex/LLM (cannot override Priority 0).
        macro_hit = self.memory.resolve_macro(cleaned)
        if macro_hit is not None:
            expanded = self.route(macro_hit[1], _macro_depth=1)
            return [Intent(it.kind, target=it.target, args={**it.args, "macro_key": macro_hit[0]}, confirm=it.confirm, raw_text=it.raw_text) for it in expanded]
        try:
            from .learning import LearningEngine

            alias_hit = LearningEngine(self.memory).resolve_approved_alias(cleaned)
            if alias_hit is not None:
                return self.route(alias_hit[1], _macro_depth=1)
        except Exception:
            pass
        if self._history and re.match(r"^(?:no[, ]+\s*i\s+meant|galat\s+tha[, ]+\s*(?:mera\s+matlab)?)\s+.+$", cleaned, re.I):
            return self.route(text)

        # Priority 1-2: Deterministic domain matchers preserving raw Devanagari text.
        sp_it = _match_spotify_song(text, reply_lang=self.last_reply_lang, app_index=self.app_index)
        if sp_it is not None:
            return [sp_it]
        mem_it = _match_memory_intent(text, self.memory)
        if mem_it is not None:
            return [mem_it]
        ag_ctx = bool(self._last_app_fresh and "antigravity" in (self.last_app or "").lower())
        ide_relay_it = _match_ide_relay(text, allow_implicit_antigravity=ag_ctx)
        if ide_relay_it is not None:
            return [ide_relay_it]
        ide_it = _match_ide_inspect(text)
        if ide_it is not None:
            return [ide_it]
        sq_raw = _match_screen_qa(text)
        if sq_raw is not None:
            return [sq_raw]
        dc_it = _match_dev_copilot(text)
        if dc_it is not None:
            return [dc_it]
        office_it = _match_office_ops(text)
        if office_it is not None:
            return [office_it]
        em_it = _match_email_draft(text)
        if em_it is not None:
            return [em_it]
        miss_it = _match_mission_op(cleaned)
        if miss_it is not None:
            return [miss_it]
        jw_it = _match_job_workflow(cleaned, reply_lang=self.last_reply_lang)
        if jw_it is not None:
            return jw_it
        jb_it = (
            _match_job_search(text)
            if (
                len(self._split_compound(cleaned)) == 1
                or (
                    re.search(r"\b(?:linkedin|naukri|indeed)\b", cleaned, re.I)
                    and not re.match(r"^(?:open|close|launch|start|quit)\b", cleaned, re.I)
                )
            )
            else None
        )
        if jb_it is not None:
            return [jb_it]
        jbp_it = _match_job_prefill(text)
        if jbp_it is not None:
            return [jbp_it]
        lmc_it = _match_local_media_control(cleaned)
        if lmc_it is not None:
            return [lmc_it]
        rv_it = _match_resume_video(cleaned)
        if rv_it is not None:
            return [rv_it]
        ss_it = _match_site_search(cleaned)
        if ss_it is not None:
            return [ss_it]
        cal_it = _match_calendar_op(cleaned)
        if cal_it is not None:
            return [cal_it]
        ui_num_it = _match_ui_numbers(cleaned)
        if ui_num_it is not None:
            return [ui_num_it]
        news_it = _match_news(cleaned)
        if news_it is not None:
            return [news_it]
        file_it = _match_file_ops(cleaned)
        if file_it is not None:
            return [file_it]

        fast = self._fast_path(text)
        if fast:
            return fast

        if len(cleaned.split()) < 2:
            return self.route(text)

        raw_clean = " ".join((text or "").replace("’", "'").split()).strip(" .,!?;:")
        raw_clean = _POLITE_PREFIX.sub("", raw_clean).strip()
        raw_clean = _TRAILING_PLEASE.sub("", raw_clean).strip(" .,!?;:")
        llm_text = redact_spoken_secrets(raw_clean if (_DEVANAGARI_WORD_RE.search(text or "") and raw_clean) else cleaned)
        ctx = self._build_llm_context(llm_text)
        reply_lang = self.last_reply_lang
        system_msg = self._llm_system_prompt(reply_lang=reply_lang)
        prompt = f"{ctx}\nReply language: {reply_lang}\nUser request: {llm_text}" if ctx else f"Reply language: {reply_lang}\nUser request: {llm_text}"
        picked, _used = self.brain.ask_json(
            prompt,
            system=system_msg,
            max_tokens=700,
            timeout_s=6.0,
            ollama_fn=lambda: self._ollama_classify(prompt, llm_url=llm_url, model=model, reply_lang=reply_lang),
        )
        ok_schema, plan_steps = validate_llm_plan(picked)
        if ok_schema:
            resolved = self._resolve_llm_pick({"steps": plan_steps}, raw_text=orig_text)
            if resolved:
                return resolved
        # Schema invalid, empty, or LLM unavailable -> fall back safely to deterministic router,
        # then hybrid prefix+goal chaining for compound commands whose leading clause is deterministic.
        fallback = self.route(text)
        if fallback:
            return fallback
        parts = self._split_compound(cleaned)
        if len(parts) > 1:
            hyb = self._build_hybrid_prefix_goal(parts, orig_text)
            if hyb:
                return hyb
        if picked is None and getattr(self.brain, "last_all_failed", False):
            self.last_llm_unavailable = True
            fmt_fn = getattr(self.brain, "format_unavailable_reason", None)
            self.last_llm_error = (
                str(fmt_fn(reply_lang)) if callable(fmt_fn) else str(_used or "All AI providers unavailable.")
            )
        return []

    def resolve(
        self,
        text: str,
        *,
        use_llm: bool = False,
        llm_url: str = "http://127.0.0.1:11434/api/chat",
        model: str = "qwen3.5:2b",
    ) -> RoutingEnvelope:
        """Canonical routing API returning a secret-scrubbed RoutingEnvelope with full diagnostics."""
        orig = redact_spoken_secrets(" ".join((text or "").split()).strip())
        norm = redact_spoken_secrets(normalize_spoken(text or ""))
        lang = detect_reply_language(text or "")
        raw_intents = (
            self.route_with_llm(text, llm_url=llm_url, model=model)
            if use_llm
            else self.route(text)
        )
        exec_intents, ask_it, rejected = split_executable_and_clarify(raw_intents)
        ctx_snap = self.context.snapshot()
        cands = tuple(
            {"kind": it.kind, "target": it.target[:80], "confirm": bool(it.confirm)}
            for it in raw_intents[:6]
        )
        routes_list: list[CanonicalRoute] = []
        for it in exec_intents:
            k = it.kind
            if k == "control":
                reason = "priority_0_control"
                conf = 0.99
            elif k == "local_media_control" and it.args.get("player"):
                reason = f"priority_1_explicit_or_verified_player:{it.args.get('player')}"
                conf = 0.95
            elif k == "job_search":
                reason = "priority_1_job_search_service"
                conf = 0.95
            elif k == "site_search":
                reason = f"priority_1_explicit_site_search:{it.args.get('site') or it.target}"
                conf = 0.92
            elif k == "ide_relay":
                reason = f"priority_1_ide_relay:{it.target}"
                conf = 0.96
            elif k == "ide_inspect":
                reason = f"priority_1_ide_inspect:{it.target}"
                conf = 0.95
            elif k == "screen_qa":
                reason = f"priority_2_screen_context:{it.target}"
                conf = 0.92
            elif k == "media_key":
                reason = "priority_3_generic_media_key_unverified"
                conf = 0.60
            else:
                reason = "deterministic_llm_route" if use_llm else "deterministic_route"
                conf = 0.85
            routes_list.append(
                canonical_from_intent(
                    it,
                    original_user_text=orig,
                    normalized_text=norm,
                    language=lang,
                    routing_reason=reason,
                    confidence=conf,
                    conversation_context=ctx_snap,
                    candidate_intents=cands,
                )
            )
        clar_req: ClarificationRequest | None = None
        if ask_it is not None:
            clar_req = ClarificationRequest(
                question=str(ask_it.target or "Could you clarify?"),
                slot=str(ask_it.args.get("slot") or "detail"),
                original_task=str(ask_it.args.get("original_text") or orig),
                context_snapshot=ctx_snap,
            )
        env_reason = (
            routes_list[0].routing_reason
            if routes_list
            else (
                "priority_6_clarification"
                if clar_req is not None
                else ("ai_unavailable" if self.last_llm_unavailable else "no_match")
            )
        )
        return RoutingEnvelope(
            routes=tuple(routes_list),
            clarification=clar_req,
            rejected=tuple(rejected),
            original_user_text=orig,
            normalized_text=norm,
            language=lang,
            routing_reason=env_reason,
            candidate_intents=cands,
            llm_unavailable=bool(self.last_llm_unavailable),
            llm_error=str(self.last_llm_error or ""),
        )

    def _llm_system_prompt(self, reply_lang: str = "en") -> str:
        if reply_lang == "hi":
            lang_rule = "For tool='answer', write your actual 1-2 sentence reply naturally in Hindi (Devanagari script)."
        elif reply_lang == "hinglish":
            lang_rule = "For tool='answer', write your actual 1-2 sentence reply in natural Indian Hinglish (spoken Hindi in Roman letters, e.g. 'Haan, main bilkul madad kar sakta hoon')."
        else:
            lang_rule = "For tool='answer', write your actual 1-2 sentence reply concisely in natural English."
        mcp_line = ""
        try:
            from .mcp_client import compact_tool_prompt

            if compact_tool_prompt(max_chars=1000):
                mcp_line = (
                    " Use mcp_call ONLY for listed cached MCP tools with "
                    'params={"server":"<server>","tool":"<tool>","args":{...}}. '
                    "When calling mcp_call, emit ONLY the mcp_call step(s) — NEVER emit a guessed 'answer' step before the tool runs."
                )
        except Exception:
            mcp_line = ""
        return (
            "You are Aero, a smart Windows desktop assistant with memory. The user may speak English, Hindi (Devanagari), or Hinglish. "
            "Return a structured JSON plan: {\"steps\":[{\"action\":\"<action>\",\"params\":{...}}]} (1-10 steps). "
            "Allowed actions ONLY: open_app, close_app, focus_app, open_folder, play_media, open_url, "
            "youtube_search, google_search, media_key, volume, brightness, click_target, fill_field, scroll, hotkey, "
            "type_text, send_message, screen_qa, ide_inspect, ide_relay, clipboard_ai, find_file, system_info, memory, goal_task, mcp_call, answer, ask_user, lock, none. "
            "Use ask_user (params={\"question\":\"<1 short clarifying question>\",\"slot\":\"message|timer|search|folder|file|detail\"}) whenever a request is missing a required target/detail or is ambiguous — NEVER guess blindly. "
            "Use ide_inspect for read-only inspection of Antigravity IDE activity, latest agent response/result, or terminal output (params={\"mode\":\"activity|last_message|terminal|changes\"}). "
            "Use ide_relay when the user asks to open/read Antigravity IDE's latest output/result, write/draft a contextual reply, and optionally send it back into Antigravity ONLY (never email/WhatsApp/social; params={\"mode\":\"draft|send\",\"project_hint\":\"\"}). "
            "Use screen_qa when user asks about text/errors/content visible on screen (params={\"mode\":\"summarize|explain|read|question\",\"question\":\"...\"}). "
            "Use clipboard_ai when user asks to summarize/translate/fix grammar/draft reply for copied text (params={\"task\":\"summarize|grammar|translate|reply\",\"lang\":\"hindi\",\"paste\":false}). "
            "Use find_file to open latest downloads, screenshots, PDFs or named files (params={\"query\":\"latest download\",\"ext\":\"pdf\"}). "
            "Use memory with params={\"op\":\"set\",\"key\":\"...\",\"value\":\"...\"} or {\"op\":\"get\",\"key\":\"...\"}. "
            "Use goal_task with params={\"goal\":\"<multi-step dynamic UI/browser goal>\"} when observing newly loaded pages across turns. "
            "Use media_key with params={\"key\":\"play_pause|next|prev|stop\"}; volume/brightness with params={\"level\":\"up|down|mute|0-100\"}; "
            "scroll with params={\"direction\":\"up|down\"}; system_info with params={\"metric\":\"time|date|battery\"}; "
            "hotkey with params={\"combo\":\"control+t|control+w|control+c|control+v|control+z|control+s|control+f|control+r|cmd+d|cmd+down|cmd+up|cmd+left|cmd+right|cmd+shift+s|control+shift+n|option+tab|f11\"}; "
            "click_target with params={\"label\":\"<visible UI label>\"}; fill_field with params={\"field\":\"...\",\"text\":\"...\"}; "
            "send_message with params={\"to\":\"<person or phone>\",\"text\":\"<message body>\"} (NEVER output placeholder 'contact'). "
            "For Chrome profiles, use open_app with params={\"app\":\"chrome\",\"profile\":\"Work\"}. "
            "For navigating to a folder or season subfolder (e.g. 'go to demon school, open season 3 folder'), emit ONE open_folder step with the combined name (params={\"folder\":\"demon school season 3\"}). "
            "For multi-step Hinglish ('chrome open karke work profile kholkar youtube par pehle video par click karo'), emit ordered steps."
            f"{mcp_line} "
            f"{lang_rule} (NEVER output placeholder words like 'concise' or 'reply'.) "
            "Return {\"steps\":[{\"action\":\"none\",\"params\":{}}]} for unintelligible noise or garbled speech fragments with no clear actionable intent (do NOT invent fake clarifying questions for nonsensical transcripts)."
        )

    def _ollama_classify(
        self,
        text: str,
        *,
        llm_url: str,
        model: str,
        reply_lang: str | None = None,
    ) -> dict | None:
        lang = reply_lang or self.last_reply_lang or "en"
        system_msg = self._llm_system_prompt(reply_lang=lang)
        body = json.dumps(
            {
                "model": model,
                "messages": [{"role": "system", "content": system_msg}, {"role": "user", "content": text}],
                "stream": False,
                "think": False,
                "format": "json",
                "keep_alive": "5m",
                "options": {"temperature": 0.1, "num_predict": 450, "num_ctx": 1024},
            }
        ).encode("utf-8")
        req = urllib.request.Request(llm_url, data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=6.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            raw = data.get("message", {}).get("content", "")
            obj = json.loads(raw) if isinstance(raw, str) else raw
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None

    def _resolve_llm_pick(self, picked: dict, *, raw_text: str) -> list[Intent]:
        steps = picked.get("steps")
        if isinstance(steps, list) and steps:
            if (
                len(steps) == 2
                and all(isinstance(s, dict) and str(s.get("tool") or "").strip().lower() == "open_folder" for s in steps)
            ):
                arg_a = str(steps[0].get("arg") or "").strip()
                arg_b = str(steps[1].get("arg") or "").strip()
                if arg_a and arg_b:
                    chained = self._resolve_folder_chain(f"open {arg_a}", f"open {arg_b} folder", raw_text=raw_text)
                    if chained:
                        return chained
            out_lists: list[list[Intent]] = []
            # Never allow a guessed LLM answer anywhere in a plan that calls an external MCP tool.
            has_mcp = any(
                isinstance(s, dict) and str(s.get("tool") or "").strip().lower() == "mcp_call"
                for s in steps[:10]
            )
            hotkeys_seen = 0
            explicit_hotkey = bool(re.search(r"\b(?:press|hotkey|shortcut)\b", raw_text or "", re.I))
            for item in steps[:10]:
                if not isinstance(item, dict):
                    continue
                t_name = str(item.get("tool") or "").strip().lower()
                if t_name == "hotkey":
                    if not explicit_hotkey and hotkeys_seen >= 1:
                        continue
                    hotkeys_seen += 1
                if has_mcp and t_name == "answer":
                    continue
                sub = self._resolve_single_llm_pick(item, raw_text=raw_text)
                if not sub:
                    return []
                out_lists.append(sub)
            out: list[Intent] = []
            merged = self._merge_browser_steps(out_lists)
            # v0.5: when opening a known AI web site followed by a goal_task, seed copy_prompt so failure never wastes the prompt.
            from .site_search import is_ai_web_url

            for idx, sub in enumerate(merged):
                if idx + 1 < len(merged):
                    cur0 = sub[0] if sub else None
                    nxt0 = merged[idx + 1][0] if merged[idx + 1] else None
                    if (
                        cur0 is not None
                        and nxt0 is not None
                        and cur0.kind == "open_url"
                        and nxt0.kind == "goal_task"
                        and is_ai_web_url(cur0.target)
                        and not cur0.args.get("copy_prompt")
                        and nxt0.target
                    ):
                        cur0.args["copy_prompt"] = nxt0.target[:300]
                        cur0.args["web_ai_prompt"] = nxt0.target[:300]
                out.extend(sub)
                if idx < len(merged) - 1 and any(s.kind in {"open_app", "open_url", "open_folder"} for s in sub):
                    out.append(Intent("wait_ms", args={"ms": 1100}, raw_text=raw_text))
            return out
        return self._resolve_single_llm_pick(picked, raw_text=raw_text)

    def _resolve_single_llm_pick(self, picked: dict, *, raw_text: str) -> list[Intent]:
        tool = str(picked.get("tool") or "").strip().lower()
        arg = str(picked.get("arg") or "").strip()
        extra = str(picked.get("extra") or "").strip()
        if not tool or tool == "none":
            return []
        if tool == "open_app" and arg:
            prof = extra.strip()
            if prof and self.app_index.canonical_browser(arg) == "google chrome":
                prof_it = self._chrome_profile_intent(prof, raw_text)
                if prof_it is not None:
                    return [prof_it]
            return self._route_single(f"open {arg}")
        if tool == "close_app" and arg:
            return self._route_single(f"close {arg}")
        if tool == "focus_app" and arg:
            return self._route_single(f"switch to {arg}")
        if tool == "open_folder" and arg:
            folder = self.app_index.resolve_folder(arg, search_subdirs=True, base_dirs=self._explorer_base_dirs())
            return [Intent("open_folder", target=folder, raw_text=raw_text)] if folder else []
        if tool == "play_media" and arg:
            return self._route_single(f"play {arg}")
        if tool == "open_url" and arg:
            url = self.app_index.resolve_url(arg)
            if not url:
                from .site_search import resolve_ai_web_app

                ai_hit = resolve_ai_web_app(arg)
                if ai_hit:
                    url = ai_hit[1]
            return [Intent("open_url", target=url, args={"label": arg}, raw_text=raw_text)] if url else []
        if tool == "youtube_search" and arg:
            return self._route_single(f"youtube {arg}")
        if tool == "google_search" and arg:
            return self._route_single(f"search {arg}")
        if tool == "media_key" and arg in {"play_pause", "next", "prev", "stop"}:
            return [Intent("media_key", target=arg, raw_text=raw_text)]
        if tool == "volume":
            m_pct = re.match(r"^(\d{1,3})\s*%?$", arg)
            if m_pct:
                return [Intent("volume", target="set", args={"level": max(0, min(100, int(m_pct.group(1))))}, raw_text=raw_text)]
            if arg.lower() in {"up", "down", "mute"}:
                a = arg.lower()
                return [Intent("volume", target=a, args={"steps": 4} if a != "mute" else {}, raw_text=raw_text)]
        if tool == "brightness":
            m_pct = re.match(r"^(\d{1,3})\s*%?$", arg)
            if m_pct:
                return [Intent("brightness", target="set", args={"level": max(0, min(100, int(m_pct.group(1))))}, raw_text=raw_text)]
            if arg.lower() in {"up", "down"}:
                return [Intent("brightness", target=arg.lower(), raw_text=raw_text)]
        if tool == "click_target" and arg:
            return [Intent("click_target", target=arg, args={"button": "left", "count": 1}, raw_text=raw_text)]
        if tool == "fill_field" and arg and extra:
            if _SECRET_FIELD_RE.search(arg):
                return [Intent("answer", target="For your safety, I never enter passwords, PINs, or OTPs.", raw_text=redact_spoken_secrets(raw_text))]
            return [Intent("fill_field", target=arg, args={"text": extra}, raw_text=raw_text)]
        if tool == "scroll" and arg.lower() in {"up", "down"}:
            return [Intent("scroll", args={"dy": 4 if arg.lower() == "up" else -4}, raw_text=raw_text)]
        if tool == "hotkey" and arg.lower() in _SAFE_LLM_HOTKEYS:
            return [Intent("hotkey", target=arg.lower(), raw_text=raw_text)]
        if tool == "type_text" and arg:
            _GEN_WRITE_NOUNS = {
                "code", "prompt", "script", "email", "letter", "essay", "story", "poem",
                "paragraph", "summary", "caption", "function", "program", "query", "sql",
                "regex", "report", "bio", "resume", "presentation", "slides", "ppt", "post", "tweet",
            }
            low_raw = (raw_text or "").lower().strip()
            if arg.strip().lower() in _GEN_WRITE_NOUNS and not re.search(r"['\"]", raw_text or "") and (
                re.search(r"\b(?:write|can\s+you\s+write|could\s+you\s+write|generate|draft)\b", low_raw)
                and not low_raw.startswith("type ")
            ):
                return []
            return [Intent("type_text", target=arg, raw_text=raw_text)]
        if tool == "system_info" and arg.lower() in {"time", "date", "battery"}:
            return [Intent("system_info", target=arg.lower(), raw_text=raw_text)]
        if tool == "answer":
            ans_text = arg or extra
            if not ans_text:
                return []
            low_ans = ans_text.lower().strip(" .!\"'<>")
            if low_ans in {"concise", "reply", "answer", "response", "text", "short reply", "helpful reply", "1-2 sentence reply", "none"}:
                return []
            return [Intent("answer", target=ans_text[:280], raw_text=raw_text)]
        if tool == "send_message" and arg and extra:
            clean_arg = arg.strip(" .!\"'<>")
            if clean_arg.lower() in _PLACEHOLDER_CONTACTS:
                return []
            return [Intent("send_message", target=clean_arg, args={"text": extra, "channel": "whatsapp"}, raw_text=raw_text)]
        if tool == "screen_qa":
            prompt_q = arg or extra or raw_text
            mode = arg.lower() if arg.lower() in {"summarize", "explain", "read"} else "question"
            return [Intent("screen_qa", target=mode, args={"prompt": prompt_q}, raw_text=raw_text)]
        if tool == "clipboard_ai":
            task = arg.lower() if arg.lower() in {"summarize", "grammar", "translate", "reply"} else "summarize"
            lang = extra.lower() if extra and extra.lower() != "paste" else "hindi"
            return [Intent("clipboard_ai", target=task, args={"lang": lang, "paste": "paste" in extra.lower()}, raw_text=raw_text)]
        if tool == "find_file" and (arg or extra):
            low_a = arg.lower()
            folder = "screenshots" if "screenshot" in low_a else ("downloads" if "download" in low_a else "all")
            kw = "" if folder != "all" else arg
            return [Intent("find_file", target=arg or extra, args={"folder": folder, "ext": extra.lower().lstrip("."), "keywords": kw}, raw_text=raw_text)]
        if tool == "memory":
            if arg.lower().startswith("get:"):
                return [Intent("memory", target="get", args={"key": arg[4:].strip()}, raw_text=raw_text)]
            if arg and extra:
                return [Intent("memory", target="set", args={"key": arg, "value": extra}, raw_text=raw_text)]
            if arg:
                return [Intent("memory", target="get", args={"key": arg}, raw_text=raw_text)]
        if tool == "goal_task" and (arg or raw_text):
            return [Intent("goal_task", target=arg or raw_text, args={"max_turns": 12, "context": extra}, raw_text=raw_text)]
        if tool == "mcp_call" and ":" in arg:
            server, tname = arg.split(":", 1)
            server, tname = server.strip(), tname.strip()
            if not server or not tname:
                return []
            try:
                parsed_args = json.loads(extra) if extra else {}
            except Exception:
                return []
            if not isinstance(parsed_args, dict):
                return []
            return [
                Intent(
                    "mcp_call",
                    target=f"{server}.{tname}",
                    args={"server": server, "tool": tname, "args": parsed_args},
                    raw_text=raw_text,
                )
            ]
        if tool == "ide_inspect":
            m = arg.lower() if arg.lower() in {"activity", "last_message", "terminal", "changes"} else "activity"
            return [Intent("ide_inspect", target=m, args={"app": "antigravity", "mode": m, "allow_cloud": False}, raw_text=raw_text)]
        if tool == "ide_relay":
            ag_ctx = bool(self._last_app_fresh and "antigravity" in (self.last_app or "").lower())
            det = _match_ide_relay(raw_text, allow_implicit_antigravity=ag_ctx)
            if det is not None:
                return [det]
            # Never allow LLM alone to escalate into explicit_send=True or external comms.
            if _IDE_RELAY_EXTERNAL_EXCLUDE_RE.search((raw_text or "").lower()):
                return []
            return [
                Intent(
                    "ide_relay",
                    target="draft",
                    args={
                        "app": "antigravity",
                        "open_if_needed": bool(_IDE_RELAY_OPEN_RE.search(raw_text or "")),
                        "explicit_send": False,
                        "project_hint": extra,
                        "reply_instruction": redact_spoken_secrets(raw_text),
                    },
                    raw_text=raw_text,
                )
            ]
        if tool == "ask_user" and arg:
            return [Intent("ask_user", target=arg[:240], args={"slot": extra or "detail", "original_text": raw_text}, raw_text=raw_text)]
        if tool == "lock":
            return [Intent("control", target="lock", raw_text=raw_text)]
        return []

    def _vision_or_empty(self, text: str) -> list[Intent]:
        low = text.lower().strip()
        if not _VISION_COMMAND_RE.match(low):
            return []
        target = re.sub(r"^vision(?:\s+task)?[:,\s]+", "", text, flags=re.I).strip() if re.match(r"^vision\b", low) else text
        if not target:
            return []
        return [Intent("vision_task", target=target, raw_text=text)]

    def _split_compound(self, text: str) -> list[str]:
        norm_hi = _HINGLISH_KARKE_SPLIT_RE.sub(r"\1 ;", text)
        parts = [p.strip(" ,") for p in _CHAIN_SPLIT_RE.split(norm_hi) if p and p.strip(" ,")]
        parts = _split_youtube_action_clauses(parts)
        if len(parts) <= 1 or len(parts) > 12:
            return [text]
        return parts

    def _route_single(self, text: str) -> list[Intent]:
        low = text.lower().strip()

        rl_it = _match_reply_lang_pref(text)
        if rl_it is not None:
            self.last_reply_lang = str(rl_it.args.get("set_reply_lang") or self.last_reply_lang)
            return [rl_it]
        sb_it = self._match_open_site_in_browser(text)
        if sb_it is not None:
            return [sb_it]
        gj_single = _match_greeting_or_job_portal(text, reply_lang=self.last_reply_lang)
        if gj_single is not None:
            return gj_single

        ag_ctx = bool(self._last_app_fresh and "antigravity" in (self.last_app or "").lower())
        ide_relay_s = _match_ide_relay(text, allow_implicit_antigravity=ag_ctx)
        if ide_relay_s is not None:
            return [ide_relay_s]

        for matcher in (_match_brain_config, _match_mic_config, _match_ide_inspect, _match_screen_qa, _match_clipboard_ai, _match_email_draft, _match_job_search, _match_job_prefill, _match_local_media_control, _match_resume_video, _match_site_search, _match_dev_copilot, _match_office_ops, _match_ui_numbers, _match_news, _match_file_ops, _match_find_file):
            hit = matcher(text)
            if hit is not None:
                return [hit]

        clarify = _match_clarify_slot(text, reply_lang=self.last_reply_lang)
        if clarify is not None:
            return [clarify]

        ctx_pron = self._match_context_pronoun(text)
        if ctx_pron is not None:
            return [ctx_pron]

        if re.match(
            r"^(?:what\s+(?:all\s+)?(?:things\s+)?can\s+you\s+do|which\s+(?:of\s+the\s+)?things\s+(?:can\s+you\s+do|you\s+have\s+to\s+do)|"
            r"what\s+are\s+your\s+features|(?:(?:aap|tum)\s+)?(?:kya\s+)+kar\s+sakte\s+ho)$",
            low,
        ):
            caps = {
                "hi": "मैं ऐप खोल या बंद कर सकता हूँ, आवाज़ और ब्राइटनेस सेट कर सकता हूँ, स्क्रीन पढ़ या एरर समझा सकता हूँ, क्लिपबोर्ड समरी या अनुवाद कर सकता हूँ, और व्हाट्सएप मैसेज लिख सकता हूँ।",
                "hinglish": "Main apps khol ya band kar sakta hoon, volume aur brightness set kar sakta hoon, screen padh ya error samjha sakta hoon, clipboard summarize ya translate kar sakta hoon, latest download khol sakta hoon, aur WhatsApp message draft kar sakta hoon.",
                "en": "I can open or close apps, control volume and brightness, click UI buttons, read or explain your screen, summarize or translate clipboard text, open latest downloads or screenshots, calculate math, set timers, and draft WhatsApp messages.",
            }
            return [Intent("answer", target=caps.get(self.last_reply_lang, caps["en"]), raw_text=text)]

        if re.match(r"^(?:kaise\s+ho|kya\s+haal(?:\s+hai)?|(?:aap|tum)\s+kaise\s+ho)$", low):
            hi_map = {
                "hi": "मैं बिल्कुल ठीक हूँ! बताइए आज क्या काम करूँ?",
                "hinglish": "Main bilkul theek hoon! Bataiye kya kaam hai?",
                "en": "I am doing great! Tell me what you want to do.",
            }
            return [Intent("answer", target=hi_map.get(self.last_reply_lang, hi_map["en"]), raw_text=text)]

        if re.match(
            r"^(?:(?:can\s+you\s+)?talk\s+(?:with|to)\s+me|let'?s\s+talk|(?:kya\s+)?(?:(?:tum|aap)\s+)?(?:mere\s+se|mujhse)\s+baat\s+kar\s+sakte\s+ho|mujhse\s+baat\s+karo|mere\s+se\s+baat\s+karo)$",
            low,
        ):
            talk_map = {
                "hi": "हाँ बिल्कुल, मैं सुन रहा हूँ। बताइए क्या बात करनी है या क्या काम करूँ?",
                "hinglish": "Haan bilkul, main sun raha hoon! Batao kya baat karni hai ya kya kaam karoon?",
                "en": "Yes, I am listening! What would you like to talk about or do?",
            }
            return [Intent("answer", target=talk_map.get(self.last_reply_lang, talk_map["en"]), raw_text=text)]

        math_ans = _eval_quick_math(text)
        if math_ans is not None:
            return [Intent("answer", target=math_ans, raw_text=text)]

        # Add contact: "add contact rahul 919876543210"
        m_contact = re.match(r"^(?:add|save)\s+contact\s+([a-z][a-z0-9 ]{0,24}?)\s+([+\d().\-\s@a-zA-Z0-9_]+)$", text, re.I)
        if m_contact:
            return [
                Intent(
                    "add_contact",
                    target=m_contact.group(1).strip(),
                    args={"value": m_contact.group(2).strip()},
                    raw_text=text,
                )
            ]

        # Messaging: WhatsApp / Email (English + Hinglish patterns)
        _NAME_CLS = r"[a-z\u0900-\u097f][a-z0-9\u0900-\u097f ]{0,24}?"
        _SHORT_NAME_CLS = r"[a-z\u0900-\u097f][a-z0-9\u0900-\u097f]{1,20}"
        _CONTACT_FILLER = r"(?:(?:my\s+)?(?:contact|friend|person)\s+)?"
        for pat in (
            rf"^(?:whatsapp\s+(?:par|pe)\s+){_CONTACT_FILLER}({_NAME_CLS})\s+ko\s+(?:message|whatsapp|msg)\s+(?:karo|kar\s+do|bhejo|bhej\s+do|likho|send\s+karo)(?:\s+(?:that|ki|:|-))?\s+(.+)$",
            rf"^(?:whatsapp\s+(?:par|pe)\s+){_CONTACT_FILLER}({_NAME_CLS})\s+ko\s+(.+?)\s+(?:bhejo|bhej\s+do|message\s+karo|whatsapp\s+karo)$",
            rf"^(?:send\s+(?:a\s+)?(?:whatsapp\s+|text\s+)?message\s+(?:to|across|for)|message\s+(?:to|across)|whatsapp\s+to)\s+{_CONTACT_FILLER}({_NAME_CLS})\s*(?::|-|\bthat\b|\bsaying\b)\s+(.+)$",
            rf"^(?:whatsapp|message|msg|text|dm)\s+{_CONTACT_FILLER}({_NAME_CLS})\s*(?::|-|\bthat\b|\bsaying\b|\bko\b)\s+(.+)$",
            rf"^({_NAME_CLS})\s+ko\s+(?:message|whatsapp|msg)\s+(?:karo|kar\s+do|bhejo|bhej\s+do|likho|send\s+karo)(?:\s+(?:that|ki|:|-))?\s+(.+)$",
            rf"^({_NAME_CLS})\s+ko\s+(.+?)\s+(?:bhejo|bhej\s+do|message\s+karo|whatsapp\s+karo)$",
            rf"^(?:send\s+(?:a\s+)?(?:whatsapp\s+|text\s+)?message\s+(?:to|across|for)|message\s+(?:to|across)|whatsapp\s+to)\s+{_CONTACT_FILLER}({_SHORT_NAME_CLS})[.,:\s]+(.+)$",
            rf"^(?:whatsapp|message)\s+{_CONTACT_FILLER}({_SHORT_NAME_CLS})[.,:\s]+(.+)$",
        ):
            m_msg = re.match(pat, text, re.I)
            if m_msg:
                tgt = m_msg.group(1).strip()
                msg_body = m_msg.group(2).strip()
                if tgt.lower() in _PLACEHOLDER_CONTACTS:
                    continue
                if msg_body.lower().strip(" .!?।") in _BARE_MSG_BODY_TOKENS:
                    q_map = {
                        "hi": f"{tgt} को क्या मैसेज भेजना है?",
                        "hinglish": f"{tgt} ko kya message bhejna hai?",
                        "en": f"What message should I draft for {tgt}?",
                    }
                    lang_k = self.last_reply_lang if self.last_reply_lang in q_map else "en"
                    return [
                        Intent(
                            "ask_user",
                            target=q_map[lang_k],
                            args={"slot": "message_body", "original_text": f"message {tgt}"},
                            raw_text=text,
                        )
                    ]
                if re.search(r"\b(?:open|close|band|kholo|chalao|chalu)\s*(?:karo|kar\s+do)?$", f"{tgt} {msg_body}", re.I) and ":" not in text and " to " not in f" {low} " and " ko " not in f" {low} ":
                    continue
                return [
                    Intent(
                        "send_message",
                        target=tgt,
                        args={"text": msg_body, "channel": "whatsapp"},
                        raw_text=text,
                    )
                ]

        m_rev_msg = re.match(
            rf"^(?:(?:now|please|plz|zara)\s+)?send\s+(.+?)\s+(?:whatsapp\s+|text\s+)?(?:message|msg)\s+(?:to|for)\s+{_CONTACT_FILLER}({_SHORT_NAME_CLS})$",
            text,
            re.I,
        )
        if m_rev_msg:
            msg_body = m_rev_msg.group(1).strip()
            tgt = m_rev_msg.group(2).strip()
            if tgt.lower() not in _PLACEHOLDER_CONTACTS and msg_body:
                return [
                    Intent(
                        "send_message",
                        target=tgt,
                        args={"text": msg_body, "channel": "whatsapp"},
                        raw_text=text,
                    )
                ]

        m_mail = re.match(r"^(?:email|mail)\s+([a-z0-9@._-]+)\s*(?::|-|\bthat\b)?\s+(.+)$", text, re.I)
        if m_mail:
            return [
                Intent(
                    "send_message",
                    target=m_mail.group(1).strip(),
                    args={"text": m_mail.group(2).strip(), "channel": "email"},
                    raw_text=text,
                )
            ]

        # UIA field fill: "fill email with a@b.com" / "enter hello in the search box" / "type hi into note"
        m_fill = re.match(
            r"^(?:fill(?:\s+in)?\s+(?:the\s+)?(.+?)\s+(?:with|to|=)\s+(.+)|"
            r"set\s+(?:the\s+)?(.+?(?:field|box|input|search|email|name|subject|url|bar))\s+(?:to|with|=)\s+(.+))$",
            text,
            re.I,
        )
        if m_fill:
            fld = (m_fill.group(1) or m_fill.group(3) or "").strip()
            val = (m_fill.group(2) or m_fill.group(4) or "").strip().strip("'\"")
            if fld and val:
                return [Intent("fill_field", target=fld, args={"text": val}, raw_text=text)]

        m_enter = re.match(
            r"^(?:enter|type|write|put)\s+(.+?)\s+(?:into(?:\s+the)?|in\s+the)\s+(.+)$",
            text,
            re.I,
        )
        if m_enter and len(m_enter.group(2).strip().split()) <= 5:
            val = m_enter.group(1).strip().strip("'\"")
            fld = m_enter.group(2).strip()
            if fld and val:
                return [Intent("fill_field", target=fld, args={"text": val}, raw_text=text)]

        # Timers, reminders, and Windows Task Scheduler
        m_timer = re.match(
            r"^(?:remind\s+me\s+in|set\s+(?:a\s+)?timer(?:\s+for)?)\s+(\d{1,4})\s*(seconds?|secs?|minutes?|mins?|hours?|hrs?)(?:\s+(?:to|for|that|:|-))?\s*(.*)$",
            text,
            re.I,
        )
        if not m_timer:
            m_timer_hi = re.match(
                r"^(\d{1,4})\s*(seconds?|minutes?|mins?|hours?)\s+baad\s+(?:yaad\s+dilana|remind\s+karna)\s*(.*)$",
                text,
                re.I,
            )
            m_timer = m_timer_hi
        if m_timer:
            n = int(m_timer.group(1))
            unit = m_timer.group(2).lower()
            mult = 3600 if unit.startswith(("hour", "hr")) else (60 if unit.startswith("min") else 1)
            msg = (m_timer.group(3) or "Timer finished").strip()
            return [Intent("schedule", target="timer", args={"seconds": n * mult, "message": msg}, raw_text=text)]

        m_sched = re.match(
            r"^(?:schedule\s+daily(?:\s+at)?|every\s+day\s+at)\s+(\d{1,2}(?::\d{2})?(?:\s*(?:am|pm))?)\s+(?:to\s+)?(.+)$",
            text,
            re.I,
        )
        if m_sched:
            return [
                Intent(
                    "schedule",
                    target="daily",
                    args={"time": m_sched.group(1).strip(), "task": m_sched.group(2).strip()},
                    confirm=True,
                    raw_text=text,
                )
            ]
        if low in {"list reminders", "show reminders", "my reminders", "list timers", "list schedules", "show schedules", "my schedules"}:
            return [Intent("schedule", target="list", raw_text=text)]
        if low in {
            "clear reminders",
            "clear all reminders",
            "cancel reminders",
            "cancel all reminders",
            "clear timers",
            "clear all timers",
            "cancel timers",
            "cancel all timers",
        }:
            return [Intent("schedule", target="clear_timers", raw_text=text)]
        m_del_sched = re.match(r"^(?:delete|remove|cancel)\s+schedule\s+(.+)$", text, re.I)
        if m_del_sched:
            return [Intent("schedule", target="delete", args={"name": m_del_sched.group(1).strip()}, confirm=True, raw_text=text)]

        # Wait step inside multi-step chains: "wait 2 seconds"
        m_wait = re.match(r"^wait\s+(\d{1,3})\s*(seconds?|secs?|ms)?$", low)
        if m_wait:
            val = int(m_wait.group(1))
            unit = m_wait.group(2) or "s"
            ms = val if unit == "ms" else val * 1000
            return [Intent("wait_ms", args={"ms": max(100, min(15000, ms))}, raw_text=text)]

        # System info queries (time / date / battery — instant 0ms local read)
        if re.match(r"^(?:what\s+time(?:\s+is\s+it)?|what(?:'s|\s+is)\s+(?:the\s+)?(?:current\s+)?time|tell\s+me\s+(?:the\s+)?time|(?:check|show)\s+(?:the\s+)?(?:current\s+)?time|current\s+time|time|kitna\s+baja(?:\s+hai)?|time\s+kya\s+hua(?:\s+hai)?|(?:time|samay)\s+batao)$", low):
            return [Intent("system_info", target="time", raw_text=text)]
        if re.match(r"^(?:what(?:'s|\s+is)\s+(?:today'?s\s+|the\s+)?date|(?:check|show)\s+(?:today'?s\s+|the\s+)?date|today'?s\s+date|date\s+today|date|aaj\s+ki\s+(?:date|tarikh)(?:\s+kya\s+hai)?)$", low):
            return [Intent("system_info", target="date", raw_text=text)]
        if re.match(r"^(?:what(?:'s|\s+is)\s+(?:my\s+|the\s+)?battery(?:\s+(?:level|percent(?:age)?|status))?|(?:check|show)\s+battery(?:\s+(?:level|status))?|battery(?:\s+(?:level|status|percentage|kitni\s+hai))?)$", low):
            return [Intent("system_info", target="battery", raw_text=text)]

        # Media playback & brightness controls
        if low in {
            "pause", "pause video", "pause music", "pause media",
            "resume", "resume video", "resume music", "play pause",
            "pause karo", "video roko", "gaana roko", "music roko", "song roko",
        }:
            return [Intent("media_key", target="play_pause", raw_text=text)]
        if low in {"next song", "next track", "next video", "next music", "agla song", "agla gaana", "agla video", "next song chalao"}:
            return [Intent("media_key", target="next", raw_text=text)]
        if low in {"previous song", "prev song", "previous track", "previous video", "prev track", "pichla gaana", "pichla song", "pichla video", "prev song chalao"}:
            return [Intent("media_key", target="prev", raw_text=text)]
        if low in {"stop media", "stop music", "stop video"}:
            return [Intent("media_key", target="stop", raw_text=text)]
        m_bset = re.match(
            r"^(?:set|adjust|change|make|put|keep)?\s*(?:the\s+|screen\s+)?brightness(?:\s+level)?\s*(?:to|at|on|par|=)?\s*(\d{1,3})\s*(?:%|percent|per\s+cent)?(?:\s*(?:kar\s+do|karo|rakh\s+do))?$",
            low,
        )
        if m_bset:
            return [Intent("brightness", target="set", args={"level": max(0, min(100, int(m_bset.group(1))))}, raw_text=text)]
        if re.match(r"^(?:(?:set|make)\s+)?(?:full|max(?:imum)?)\s+brightness$|^brightness\s+(?:to\s+|at\s+|par\s+)?(?:full|max(?:imum)?)(?:\s*(?:kar\s+do|karo))?$", low):
            return [Intent("brightness", target="set", args={"level": 100}, raw_text=text)]
        if re.match(r"^(?:(?:set|make)\s+)?(?:min(?:imum)?|low(?:est)?)\s+brightness$|^brightness\s+(?:to\s+|at\s+|par\s+)?(?:min(?:imum)?|lowest)(?:\s*(?:kar\s+do|karo))?$", low):
            return [Intent("brightness", target="set", args={"level": 10}, raw_text=text)]
        if re.match(r"^(?:(?:set|make)\s+)?half\s+brightness$|^brightness\s+(?:to\s+|at\s+|par\s+)?half(?:\s*(?:kar\s+do|karo))?$", low):
            return [Intent("brightness", target="set", args={"level": 50}, raw_text=text)]
        if re.match(
            r"^(?:brightness\s+up|increase\s+(?:the\s+)?brightness|raise\s+(?:the\s+)?brightness|brighter|"
            r"brightness\s+(?:badhao|up\s+karo|zyada\s+karo|karo\s+up))$",
            low,
        ):
            return [Intent("brightness", target="up", raw_text=text)]
        if re.match(
            r"^(?:brightness\s+down|decrease\s+(?:the\s+)?brightness|lower\s+(?:the\s+)?brightness|dimmer|"
            r"brightness\s+(?:kam\s+karo|kam\s+kar\s+do|down\s+karo))$",
            low,
        ):
            return [Intent("brightness", target="down", raw_text=text)]

        # Switch / focus running application window
        m_focus = re.match(r"^(?:switch\s+to|focus(?:\s+on)?|bring\s+to\s+front)\s+(.+)$", text, re.I)
        if m_focus:
            app = self.app_index.resolve_app(m_focus.group(1).strip())
            if app:
                procs = self.app_index.resolve_process_names(app)
                if procs:
                    return [Intent("focus_app", target=app.name, args={"process_names": procs}, raw_text=text)]

        # Volume controls
        m_vset = re.match(
            r"^(?:set|adjust|change|make|put|keep)?\s*(?:the\s+|system\s+)?(?:volume|sound|audio|awaz)(?:\s+level)?\s*(?:to|at|on|par|=)?\s*(\d{1,3})\s*(?:%|percent|per\s+cent)?(?:\s*(?:kar\s+do|karo|set\s+karo|rakh\s+do|rakh\s+lo|rakho))?$",
            low,
        )
        if m_vset:
            return [Intent("volume", target="set", args={"level": max(0, min(100, int(m_vset.group(1))))}, raw_text=text)]
        if low in {
            "mute", "unmute", "mute audio", "mute sound", "mute volume", "toggle mute",
            "turn off sound", "sound off", "awaz mute karo", "awaz band karo",
            "volume mute karo", "volume band karo", "sound band karo", "mute kar do",
        }:
            return [Intent("volume", target="mute", raw_text=text)]
        if re.match(
            r"^(?:volume\s+up|increase\s+(?:the\s+)?volume|raise\s+(?:the\s+)?volume|"
            r"turn\s+up\s+(?:the\s+)?volume|sound\s+up|louder|"
            r"(?:awaz|volume|sound)\s+(?:(?:thodi|thoda|zara|jara|slightly|a\s+bit|little)\s+)?(?:badhao|badha\s+do|up\s+karo|zyada\s+karo))$",
            low,
        ):
            return [Intent("volume", target="up", args={"steps": 4}, raw_text=text)]
        if re.match(
            r"^(?:volume\s+down|decrease\s+(?:the\s+)?volume|lower\s+(?:the\s+)?volume|"
            r"reduce\s+(?:the\s+)?volume|turn\s+down\s+(?:the\s+)?volume|sound\s+down|quieter|"
            r"(?:awaz|volume|sound)\s+(?:(?:thodi|thoda|zara|jara|slightly|a\s+bit|little)\s+)?(?:kam\s+karo|kam\s+kar\s+do|down\s+karo))$",
            low,
        ):
            return [Intent("volume", target="down", args={"steps": 4}, raw_text=text)]

        # Scroll (English & Hinglish)
        m = re.match(
            r"^scroll\s+(up|down)(?:\s+(\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten))?$",
            low,
        )
        if m:
            raw_n = m.group(2)
            notches = _WORD_NUMS[raw_n] if raw_n in _WORD_NUMS else (int(raw_n) if raw_n else 4)
            dy = -notches if m.group(1) == "down" else notches
            return [Intent("scroll", args={"dy": dy}, raw_text=text)]
        if re.match(r"^(?:niche|neeche|down)\s+scroll(?:\s+(?:karo|kar\s+do))?$|^scroll\s+(?:niche|neeche|down)\s+(?:karo|kar\s+do)$", low):
            return [Intent("scroll", args={"dy": -4}, raw_text=text)]
        if re.match(r"^(?:upar|oopar|up)\s+scroll(?:\s+(?:karo|kar\s+do))?$|^scroll\s+(?:upar|oopar|up)\s+(?:karo|kar\s+do)$", low):
            return [Intent("scroll", args={"dy": 4}, raw_text=text)]
        if low in {"page down", "scroll down a page"}:
            return [Intent("scroll", args={"dy": -10}, raw_text=text)]
        if low in {"page up", "scroll up a page"}:
            return [Intent("scroll", args={"dy": 10}, raw_text=text)]
        # Embedded conversational scroll phrases (e.g. "ye same screen par isko scroll up karo")
        if not re.search(r"\b(?:what|how|why|mean|explain|define|matlab|kya\s+hai)\b", low) and not re.search(
            r"\b(?:and|aur)\s+(?:open|click|close|type|search|play|send)\b", low
        ):
            m_emb = re.search(
                r"\bscroll\s+(up|down|niche|neeche|upar|oopar)\s*(?:karo|kar\s+do|kar\s+de|thoda|a\s+bit|please)?\b"
                r"|\b(niche|neeche|upar|oopar|up|down)\s+scroll\s*(?:karo|kar\s+do|kar\s+de)?\b"
                r"|स्क्रॉल\s*(अप|ऊपर|डाउन|नीचे)|(ऊपर|नीचे)\s*स्क्रॉल",
                low,
            )
            if m_emb:
                dir_tok = next((g for g in m_emb.groups() if g), "")
                is_up = dir_tok in {"up", "upar", "oopar", "अप", "ऊपर"}
                return [Intent("scroll", args={"dy": 4 if is_up else -4}, raw_text=text)]

        # Common Hinglish browser/navigation shortcuts (must run before generic band karo / kholo)
        if low in {"new tab kholo", "naya tab kholo", "new tab open karo"}:
            return [Intent("hotkey", target="control+t", raw_text=text)]
        if low in {"tab band karo", "this tab band karo", "yeh tab band karo"}:
            return [Intent("hotkey", target="control+w", raw_text=text)]
        if low in {"next tab par jao", "agla tab kholo"}:
            return [Intent("hotkey", target="control+tab", raw_text=text)]
        if low in {"back jao", "piche jao", "wapas jao"}:
            return [Intent("hotkey", target="option+left", raw_text=text)]
        if low in {"refresh karo", "reload karo", "page reload karo", "page refresh karo"}:
            return [Intent("hotkey", target="control+r", raw_text=text)]
        if low in {"copy karo", "copy kar lo"}:
            return [Intent("hotkey", target="control+c", raw_text=text)]
        if low in {"paste karo", "paste kar do"}:
            return [Intent("hotkey", target="control+v", raw_text=text)]
        if low in {"undo karo", "undo kar do"}:
            return [Intent("hotkey", target="control+z", raw_text=text)]
        if low in {"save karo", "save kar do"}:
            return [Intent("hotkey", target="control+s", raw_text=text)]
        if low in {"screenshot lo", "screenshot le lo"}:
            return [Intent("hotkey", target="cmd+shift+s", raw_text=text)]

        # Hotkeys table
        for pattern, combo, confirm in _HOTKEY_MAP:
            if pattern.match(text):
                return [Intent("hotkey", target=combo, confirm=confirm, raw_text=text)]

        # Explicit "press <key>" or Hinglish "<key> press karo" (translate Windows key names cleanly)
        m = re.match(r"^(?:press\s+(?:the\s+)?(.+?)(?:\s+keys?)?|(.+?)\s+press\s+(?:karo|kar\s+do))$", text, re.I)
        if m:
            raw_combo = (m.group(1) or m.group(2) or "").strip().lower()
            for pat, repl in (
                (r"\bpage\s+up\b", "pageup"),
                (r"\bpage\s+down\b", "pagedown"),
                (r"\barrow\s+left\b", "left"),
                (r"\barrow\s+right\b", "right"),
                (r"\barrow\s+up\b", "up"),
                (r"\barrow\s+down\b", "down"),
                (r"\bwindows\b", "cmd"),
                (r"\bwin\b", "cmd"),
                (r"\bctrl\b", "control"),
                (r"\balt\b", "option"),
                (r"\benter\b", "return"),
                (r"\besc\b", "escape"),
            ):
                raw_combo = re.sub(pat, repl, raw_combo)
            keys = parse_combo("+".join(raw_combo.replace("+", " ").split()))
            if keys:
                return [Intent("hotkey", target="+".join(keys), raw_text=text)]

        # Close/quit an app gracefully (must precede bare resolve_app so "close chrome" never opens Chrome)
        close_target = None
        m_close = re.match(r"^(?:close|quit|exit|kill|stop)\s+(?:the\s+)?(.+?)(?:\s+app)?$", text, re.I)
        if m_close:
            close_target = m_close.group(1).strip()
        else:
            m_close_hi = re.match(r"^(.+?)\s+(?:band\s+(?:karo?|kar\s+do)|close\s+(?:karo?|kar\s+do))$", text, re.I)
            if m_close_hi:
                close_target = m_close_hi.group(1).strip()
        if close_target:
            app = self.app_index.resolve_app(close_target)
            if app:
                procs = self.app_index.resolve_process_names(app)
                if procs:
                    return [Intent("close_app", target=app.name, args={"process_names": procs}, raw_text=text)]
            return []

        # Direct mouse move / glide commands (smoothly moves real cursor + pointer ring)
        m = re.match(
            r"^move(?:\s+(?:the\s+)?(?:mouse|cursor|pointer))?(?:\s+to)?(?:\s+the)?\s+"
            r"(center|centre|left|right|top|bottom)$",
            low,
        )
        if m:
            return [Intent("move", target=m.group(1).replace("centre", "center"), raw_text=text)]

        m = re.match(r"^move(?:\s+(?:the\s+)?(?:mouse|cursor|pointer))?(?:\s+to)?\s+(\d{1,4})[\s,]+(\d{1,4})$", low)
        if m:
            return [Intent("move", target="xy", args={"x": int(m.group(1)), "y": int(m.group(2))}, raw_text=text)]

        # Direct mouse actions at current cursor or local UIA/OCR target
        m = re.match(r"^(?:(left|double|right)[\s-]+)?click(?:\s+(?:here|now))?$", low)
        if m:
            kind = m.group(1) or "left"
            return [
                Intent(
                    "click",
                    args={"button": "right" if kind == "right" else "left", "count": 2 if kind == "double" else 1},
                    raw_text=text,
                )
            ]

        m_ct = re.match(
            r"^(?:(left|double|right)[\s-]+)?click(?:\s+(?:on|at))?\s+(.+)$",
            text,
            re.I,
        )
        if not m_ct:
            m_ct_hi = re.match(
                r"^(.+?)\s+(?:par|pe)\s+(?:(left|double|right)[\s-]+)?click(?:\s+(?:karo|kar\s+do))?$",
                text,
                re.I,
            )
            if m_ct_hi:
                kind = (m_ct_hi.group(2) or "left").lower()
                target = m_ct_hi.group(1).strip().strip("'\"")
                if target and not _ORDINAL_CLICK_GOAL_RE.search(target):
                    return [
                        Intent(
                            "click_target",
                            target=target,
                            args={"button": "right" if kind == "right" else "left", "count": 2 if kind == "double" else 1},
                            raw_text=text,
                        )
                    ]
        if m_ct:
            kind = (m_ct.group(1) or "left").lower()
            target = m_ct.group(2).strip().strip("'\"")
            if target and target.lower() not in {"here", "now"} and not _ORDINAL_CLICK_GOAL_RE.search(target):
                return [
                    Intent(
                        "click_target",
                        target=target,
                        args={"button": "right" if kind == "right" else "left", "count": 2 if kind == "double" else 1},
                        raw_text=text,
                    )
                ]

        # Direct dictation: "type hello world" / "write ..." / "likho ..." / "hello likho"
        m = re.match(r"^(?:type|write|likho)\s+(.+)$", text, re.I)
        if m:
            payload = m.group(1).strip()
            quoted = len(payload) >= 2 and payload[0] == payload[-1] and payload[0] in {"'", '"'}
            if not quoted and text.lower().startswith("write ") and re.match(
                r"^(?:(?:a|an|me\s+a|me\s+an)\s+)?(?:prompt|paragraph|essay|story|poem|code|script|email|letter|summary|caption|function|program|query|sql|regex|report|resume|bio|slides?|presentation|ppt|post|tweet)\b",
                payload,
                re.I,
            ):
                payload = ""
            if payload:
                if quoted:
                    payload = payload[1:-1]
                return [Intent("type_text", target=payload, raw_text=text)]

        m_hi_type = re.match(r"^(.+?)\s+(?:likho|likh\s+do|type\s+karo|type\s+kar\s+do)$", text, re.I)
        if m_hi_type:
            payload = m_hi_type.group(1).strip()
            # Never literally dictate meta-requests like "Uska reply likho" or "Iska jawab likho".
            if re.search(r"\b(?:uska|iska|reply|jawab|response|email|mail|message|post)\b", payload, re.I):
                return [Intent("ask_user", target="Which app/conversation should I draft the reply for (e.g., 'Antigravity ka reply likho')?", args={"slot": "detail", "original_text": text}, raw_text=text)]
            if len(payload) >= 2 and payload[0] == payload[-1] and payload[0] in {"'", '"'}:
                payload = payload[1:-1]
            if payload:
                return [Intent("type_text", target=payload, raw_text=text)]

        # Chrome Profile routes: "work profile khol", "open chrome browser, work profile", "chrome me work profile"
        if "profile" in low and not any(bad in low for bad in ("instagram", "facebook", "linkedin", "twitter", "github", "snapchat", "settings")):
            for pat in (
                r"^(?:open|launch|start|use|switch(?:\s+to)?|kholo|khol|chalao)?\s*(?:(?:google\s+)?chrome(?:\s+browser)?|crome|krome)\s*(?:,\s*|\s+(?:with|in|using|on|me|mein|par)\s+)(.+?)\s+profile(?:\s+(?:kholo|khol(?:\s+do)?|open(?:\s+karo?)?|chala(?:o)?))?$",
                r"^(?:open|launch|start|use|switch(?:\s+to)?|kholo|khol|chalao)?\s*(?:(?:google\s+)?chrome(?:\s+browser)?|crome|krome)?\s*(?:me|mein|par|with|in)?\s*(.+?)(?:'s)?\s+(?:chrome\s+)?profile(?:\s+(?:kholo|khol(?:\s+do)?|open(?:\s+karo?)?|chala(?:o)?))?$",
                r"^(?:open|launch|start|kholo|khol)\s+profile\s+(.+?)(?:\s+(?:in|with|on)\s+(?:google\s+)?chrome)?$",
            ):
                m_prof = re.match(pat, text, re.I)
                if m_prof:
                    cand_prof = re.sub(r"\b(?:my|the|chrome|browser|crome|krome|open|kholo|khol|ka|ki|ke|with|in|using)\b", " ", m_prof.group(1), flags=re.I)
                    cand_prof = " ".join(cand_prof.replace(",", " ").split())
                    if cand_prof:
                        prof_it = self._chrome_profile_intent(cand_prof, text)
                        if prof_it is not None:
                            return [prof_it]

        # Hinglish open/launch suffixes first so "youtube chala do" / "google kholo" / "Chrome, Kholu" work cleanly.
        m_hi = re.match(
            r"^(.+?)[,\s]+(?:kholo|kholu|kolo|khol(?:\s+(?:do|karo?|le))?|chala(?:o)?(?:\s+do)?|chalo|open(?:\s+(?:karo?|do))?|start(?:\s+karo?)?|launch(?:\s+karo?)?)$",
            text,
            re.I,
        )
        if m_hi:
            hi_target = m_hi.group(1).strip(" ,")
            explicit_folder = bool(re.search(r"\bfolders?$", hi_target, re.I))
            hi_folder_q = re.sub(r"\s+folders?$", "", hi_target, flags=re.I).strip()
            folder = self.app_index.resolve_folder(
                hi_folder_q,
                search_subdirs=explicit_folder,
                base_dirs=self._explorer_base_dirs() if explicit_folder else None,
            )
            if folder:
                return [Intent("open_folder", target=folder, raw_text=text)]
            if explicit_folder:
                return []
            url = self.app_index.resolve_url(hi_target)
            if url:
                return [Intent("open_url", target=url, args={"label": hi_target}, raw_text=text)]
            app = self.app_index.resolve_app(hi_target)
            if app:
                return [
                    Intent(
                        "open_app",
                        target=app.name,
                        args={"launch_target": app.launch_target, "source": app.source},
                        raw_text=text,
                    )
                ]

        # Direct website shortcut or domain URL before YouTube/Google prefix search rules
        # (so "youtube music" / "google maps" open directly rather than running a search).
        direct_url = self.app_index.resolve_url(text)
        if direct_url:
            return [Intent("open_url", target=direct_url, args={"label": text}, raw_text=text)]

        # YouTube / Google search (English & Hinglish — check Hinglish/suffix forms BEFORE greedy `youtube <query>`)
        m = re.match(
            r"^youtube\s+(?:par|pe|me|mein)\s+(.+?)\s+(?:chalao|chala\s+do|chalo|search(?:\s+karo?)?|play(?:\s+karo?)?|lagao|laga\s+do|bajao|baja\s+do|dikhao|dikha\s+do)$",
            text,
            re.I,
        )
        m_via_prefix = False
        if not m:
            m = re.match(r"^(?:search|play|find|watch)\s+(.+?)\s+(?:on|in)\s+youtube$", text, re.I)
        if not m:
            m = re.match(r"^(?:search\s+(?:on\s+)?youtube(?:\s+for)?|youtube(?:\s+search)?)\s+(.+)$", text, re.I)
            m_via_prefix = m is not None
        if m:
            query = m.group(1).strip()
            if m_via_prefix and re.match(r"^(?:par|pe|me|mein)\b", query, re.I) and (
                _ORDINAL_CLICK_GOAL_RE.search(query) or re.search(r"\b(?:click|scroll)\b", query, re.I)
            ):
                query = ""
            if query:
                if query.lower() in {"video", "videos", "koi video", "a video", "youtube", "youtube video"}:
                    return [Intent("open_url", target="https://www.youtube.com", args={"label": "YouTube"}, raw_text=text)]
                url = f"https://www.youtube.com/results?search_query={quote_plus(query)}"
                return [Intent("open_url", target=url, args={"label": f"YouTube: {query}"}, raw_text=text)]

        m = re.match(r"^(?:play|search)\s+(.+?)\s+on\s+spotify$", text, re.I)
        if m:
            q = m.group(1).strip()
            return [Intent("open_url", target=f"spotify:search:{quote_plus(q)}", args={"label": f"Spotify: {q}"}, raw_text=text)]

        m = re.match(r"^play\s+(.+)$", text, re.I)
        if m:
            play_target = m.group(1).strip()
            # Explicit local player names always stay on local player control (never open a second instance or YouTube).
            pm_local = _LOCAL_PLAYER_NAME_RE.search(play_target)
            if pm_local:
                rp = " ".join(pm_local.group(1).lower().split())
                p_name = "vlc" if rp.startswith("vlc") else ("windows media player" if rp in {"wmp", "media player", "windows media player"} else rp)
                return [Intent("local_media_control", target="resume", args={"player": p_name}, raw_text=text)]
            local_media = self.app_index.resolve_media(play_target)
            if local_media:
                return [
                    Intent(
                        "play_media",
                        target=local_media,
                        args={"player_exe": self.app_index.resolve_vlc_exe(), "label": Path(local_media).name},
                        raw_text=text,
                    )
                ]
            if play_target.lower() in {"video", "my video", "the video", "this video", "movie", "my movie", "the movie"}:
                return [Intent("local_media_control", target="resume", args={"player": ""}, raw_text=text)]
            yt_url = self.app_index.resolve_url(play_target)
            if yt_url in {"https://music.youtube.com", "https://www.youtube.com"}:
                return [Intent("open_url", target=yt_url, args={"label": play_target}, raw_text=text)]
            # Phase 7 search fallback gate: do NOT silently convert ambiguous 'play X' into YouTube search
            # unless the user signaled music/song/video/online media intent.
            if re.search(
                r"\b(?:songs?|music|track|gaana|gana|playlist|album|lofi|lo-fi|remix|bhajan|podcast|trailer|video|videos|youtube|spotify|by\s+\w+)\b",
                play_target,
                re.I,
            ):
                url = f"https://www.youtube.com/results?search_query={quote_plus(play_target)}"
                return [Intent("open_url", target=url, args={"label": f"YouTube: {play_target}", "verify_video": True}, raw_text=text)]
            q_msg = (
                f"'{play_target}' लोकल मीडिया में नहीं मिला। क्या इसे YouTube पर सर्च करूँ?"
                if self.last_reply_lang == "hi"
                else (
                    f"'{play_target}' local media mein nahi mila — kya YouTube par search karoon?"
                    if self.last_reply_lang == "hinglish"
                    else f"I didn't find '{play_target}' in local media — should I search for it on YouTube?"
                )
            )
            return [
                Intent(
                    "ask_user",
                    target=q_msg,
                    args={"slot": "search", "original_text": f"youtube {play_target}"},
                    raw_text=text,
                )
            ]

        m = re.match(
            r"^(?:search(?:\s+(?:on\s+)?google)?(?:\s+for)?|google(?:\s+search)?(?:\s+for)?)\s+(.+)$",
            text,
            re.I,
        )
        if not m:
            m = re.match(r"^(?:google\s+(?:par|pe)\s+)?(.+?)\s+(?:search\s+karo|search\s+kar\s+do)$", text, re.I)
        if m:
            query = m.group(1).strip()
            url = f"https://www.google.com/search?q={quote_plus(query)}"
            return [Intent("open_url", target=url, args={"label": f"Google: {query}"}, raw_text=text)]

        # "go to <site|app|folder>"
        m = re.match(r"^go\s+to\s+(.+)$", text, re.I)
        if m:
            gt = m.group(1).strip()
            url = self.app_index.resolve_url(gt)
            if url:
                return [Intent("open_url", target=url, args={"label": gt}, raw_text=text)]
            app = self.app_index.resolve_app(gt)
            if app:
                procs = self.app_index.resolve_process_names(app)
                if procs:
                    return [Intent("focus_app", target=app.name, args={"process_names": procs}, raw_text=text)]
            folder = self.app_index.resolve_folder(gt, search_subdirs=True, base_dirs=self._explorer_base_dirs())
            if folder:
                return [Intent("open_folder", target=folder, raw_text=text)]

        # Restart / relaunch an app deterministically: close + open (zero LLM calls).
        m_restart = re.match(r"^(?:restart|relaunch)\s+(?:the\s+)?(.+?)(?:\s+app)?$", text, re.I)
        if not m_restart:
            m_restart = re.match(r"^(.+?)\s+restart(?:\s+(?:karo?|kar\s+do))?$", text, re.I)
        if m_restart:
            r_target = m_restart.group(1).strip()
            app = self.app_index.resolve_app(r_target)
            if app:
                procs = self.app_index.resolve_process_names(app)
                out_restart: list[Intent] = []
                if procs:
                    out_restart.append(Intent("close_app", target=app.name, args={"process_names": procs}, raw_text=text))
                out_restart.append(
                    Intent(
                        "open_app",
                        target=app.name,
                        args={"launch_target": app.launch_target, "source": app.source},
                        raw_text=text,
                    )
                )
                return out_restart

        # Open Folder / URL / App (English & Hinglish prefix variations)
        target_name = None
        m = re.match(r"^(?:reopen|open(?:\s+up)?|launch|start(?:\s+up)?|run|bring\s+up|pull\s+up|kholo|chalao)\s+(.+)$", text, re.I)
        if m:
            target_name = m.group(1).strip()

        if target_name:
            explicit_folder = bool(re.search(r"\bfolders?$", target_name, re.I))
            folder = self.app_index.resolve_folder(
                target_name,
                search_subdirs=explicit_folder,
                base_dirs=self._explorer_base_dirs() if explicit_folder else None,
            )
            if folder:
                return [Intent("open_folder", target=folder, raw_text=text)]
            if explicit_folder:
                return []
            url = self.app_index.resolve_url(target_name)
            if url:
                return [Intent("open_url", target=url, args={"label": target_name}, raw_text=text)]

            app = self.app_index.resolve_app(target_name)
            if app:
                return [
                    Intent(
                        "open_app",
                        target=app.name,
                        args={"launch_target": app.launch_target, "source": app.source},
                        raw_text=text,
                    )
                ]
            if not re.search(r"\b(?:screenshot|download|pdf|docx?|xlsx?|csv|pptx?|txt|file|resume)\b", target_name, re.I):
                local_media = self.app_index.resolve_media(target_name)
                if local_media:
                    return [
                        Intent(
                            "play_media",
                            target=local_media,
                            args={"player_exe": self.app_index.resolve_vlc_exe(), "label": Path(local_media).name},
                            raw_text=text,
                        )
                    ]
                sub_folder = self.app_index.resolve_folder(
                    target_name,
                    search_subdirs=True,
                    base_dirs=self._explorer_base_dirs(),
                )
                if sub_folder:
                    return [Intent("open_folder", target=sub_folder, raw_text=text)]
            # Uncertain "<unknown> <browser>" like "Open London Chrome" -> clarify safely instead of guessing or launching.
            if re.search(r"\b(?:chrome|edge|brave|firefox)\b", target_name, re.I):
                return [
                    Intent(
                        "ask_user",
                        target=f"I didn't recognize '{target_name}' — did you mean to open Google Chrome, or open a specific website in it?",
                        args={"slot": "open_target", "original_text": text},
                        raw_text=text,
                    )
                ]

        # Explicit visual/screen commands take priority over bare <=3-word fuzzy app matching.
        if low in {"vision", "screen", "vision task"}:
            return []
        if _VISION_COMMAND_RE.match(low):
            return self._vision_or_empty(text)

        # Never treat negative/destructive/exit verb phrases as bare app-open shortcuts.
        first_word = low.split()[0] if low.split() else ""
        if first_word in {"close", "quit", "exit", "egjut", "egjit", "egzit", "ekjit", "kill", "stop", "delete", "remove", "uninstall", "disable", "block"} or re.match(r"^ek\s*j[iu]t\b", low):
            return []

        # Bare "<name> folder" shortcut (e.g. "Video folder.", "Demon School Season 3 folder")
        m_bare_folder = re.match(
            r"^(?!create\b|new\b|make\b|delete\b|trash\b|rename\b|move\b|copy\b|close\b|sort\b|organize\b|organise\b)(.+?)\s+folders?$",
            text,
            re.I,
        )
        if m_bare_folder and len(text.split()) <= 6:
            bf_hit = self.app_index.resolve_folder(
                m_bare_folder.group(1).strip(),
                search_subdirs=True,
                base_dirs=self._explorer_base_dirs(),
            )
            if bf_hit:
                return [Intent("open_folder", target=bf_hit, raw_text=text)]

        # Even bare single app/site name ("notepad", "nodepad", "chrome", "youtube") — never self-launch Aero from bare noise.
        if len(text.split()) <= 3:
            direct_app = self.app_index.resolve_app(text)
            if direct_app and direct_app.name.strip().lower() not in {"aero", "freefall"}:
                return [
                    Intent(
                        "open_app",
                        target=direct_app.name,
                        args={"launch_target": direct_app.launch_target, "source": direct_app.source},
                        raw_text=text,
                    )
                ]
            direct_url = self.app_index.resolve_url(text)
            if direct_url:
                return [Intent("open_url", target=direct_url, args={"label": text}, raw_text=text)]

        return self._vision_or_empty(text)
