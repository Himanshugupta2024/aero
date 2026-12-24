"""Compiled regex patterns, constant tables, and pure text normalization for IntentRouter."""

from __future__ import annotations

import re
import unicodedata

from .hinglish import apply_jiwa_phrase_aliases
from .multilingual_aliases import (
    GENERAL_HINDI_MAP_NFC as _HINDI_WORD_MAP,
    WAKE_HINDI_MAP_NFC as _WAKE_HINDI_WORD_MAP,
)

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


def hindi_to_hinglish(text: str, *, wake_mode: bool = False, romanize_unknown: bool = False) -> str:
    """Convert Devanagari digits and recognized Hindi command/app words into conservative Hinglish tokens.

    `wake_mode=True` enables wake-phrase-only phonetic overrides ('मैं'->'i am', 'हूँ'->'here')
    strictly inside `match_wake_phrase()`.
    `romanize_unknown=True` falls back to `hinglish.romanize()` for unmapped Devanagari words
    (intended strictly for deterministic matchers / profile fuzzy-matching, never raw LLM display).
    """
    if not text:
        return ""
    s = unicodedata.normalize("NFC", text.translate(_DEVANAGARI_DIGITS))
    if not _DEVANAGARI_WORD_RE.search(s):
        return s
    wmap = _WAKE_HINDI_WORD_MAP if wake_mode else _HINDI_WORD_MAP
    rom_fn = None
    if romanize_unknown and not wake_mode:
        from .hinglish import romanize_word

        rom_fn = romanize_word

    def _repl(match: re.Match[str]) -> str:
        word = match.group(0)
        if word in wmap:
            return wmap[word]
        if rom_fn is not None:
            return rom_fn(word) or word
        return word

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
    r"find|prepare|draft|create|read|summarize|summarise|explain|inspect|fix|generate|show|list|dikhao|dhundo|dhundho|dhoondho|apply|"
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
    rf"\s*(?:;\s*|\s*,\s*then\s+|\s+(?:(?:and\s+)?then|aur|phir|fir|uske\s+baad)\s+|"
    rf"\s*(?:,\s*)?(?:and|or)\s+(?=(?:{_STEP_VERBS}|(?:linkedin|naukri|indeed)\s+(?:par|pe|mein|me))\b)|"
    rf"\s*,\s+(?=(?:{_STEP_VERBS}|(?:autocad|cad|python|solar|java|react)\s+jobs?)\b))",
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
    r"(?i)(?:"
    r"\b(password|passwd|passcode|pin|otp|cvv|api[\s_-]*key|token)\s+(?:is|hai|equals?|=|:)\s*\S+"
    r"|\b(password|passwd|passcode|pin|otp|cvv|api[\s_-]*key|token)\s+([A-Za-z0-9@#$_-]*\d[A-Za-z0-9@#$_-]{2,}|[^\s.,;!?]{4,})\s+(?:hai|he|h)\b"
    r"|\b(otp|pin|cvv|passcode)\s+(\d{3,8})\b"
    r"|(पासवर्ड|ओटीपी|पिन|सीवीवी|टोकन)\s+(?:है\s+)?([A-Za-z0-9०-९@#$_-]{3,})(?:\s+है)?"
    r")"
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


_STANDALONE_HINGLISH_END_RE = re.compile(
    r"\b(?:kholo|khol\s+do|band\s+karo|band\s+kar\s+do|open\s+karo|chalu\s+karo|chalao|padho|samjhao|bhejo|bhej\s+do|dikhao|dhoondho|dhundho)\s*$",
    re.I,
)


_BARGE_IN_STOP_RE = re.compile(
    r"^(?:(?:hey|ok|okay|hi)[\s,]+)?(?:aero|aro|arrow|airo|ero)[\s,]+(?:stop|halt|cancel|abort|quiet|hush|shut\s*up|ruko|ruk\s+jao|bas|chup)$"
    r"|^(?:stop|cancel|abort|ruko|ruk\s+jao)[\s,]+(?:aero|aro|arrow|airo|ero)$"
    r"|^(?:एरो|ऐरो|अरो)[\s,]*(?:स्टॉप|रुको|रुक\s+जाओ|कैंसल|बस|चुप)$",
    re.I,
)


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
        "dual_browser_search",
        "browser_window_action",
    }
)


def normalize_spoken(text: str, *, romanize_unknown: bool = False) -> str:
    s = hindi_to_hinglish(text or "", romanize_unknown=romanize_unknown)
    s = " ".join(s.replace("’", "'").split())
    s = re.sub(r"\bchat\s+(?:gpt|gekriti|jekriti|jekiti|g\s*p\s*t)\b", "chatgpt", s, flags=re.I)
    s = re.sub(r"\b(?:o\s+pin\s*(?:colo|karo)|opin\s*(?:colo|karo))\b", "open karo", s, flags=re.I)
    s = re.sub(r"(?:\bek\s+jit|एक\s+jit|\bekjit|\begjut|\begjit|\begzit)\s+(?=(?:aero|arrow|airo|voice|agent)\b)", "exit ", s, flags=re.I)
    s = re.sub(r"\b(?:serch|serach|seach|sarch|srch|sreach)\b", "search", s, flags=re.I)
    s = re.sub(r"\b(?:linked\s+in|link(?:din|edn|edin|dln)|linkedln|lindin|linkd\s+in)\b", "linkedin", s, flags=re.I)
    s = re.sub(r"\baytocad\b", "autocad", s, flags=re.I)
    s = re.sub(r"\b(karo|kholo|khol\s+do|chalo|chalao|dekho|batao)\s+or\s+", r"\1 aur ", s, flags=re.I)
    s = re.sub(r"\b((?:floating\s+)?control)\s+ball\b", r"\1 bar", s, flags=re.I)
    s = _VERB_COMMA.sub(r"\1 ", s)
    s = s.strip(" .,!?;:")
    s = _POLITE_PREFIX.sub("", s).strip()
    s = _TRAILING_PLEASE.sub("", s).strip(" .,!?;:")
    s = apply_jiwa_phrase_aliases(s)
    return s


_BAD_ANSWER_PLACEHOLDERS = frozenset({
    "concise", "reply", "answer", "response", "text",
    "short reply", "helpful reply", "1-2 sentence reply", "none",
})


_AI_SITE_ALT = r"(?:google\s+gemini|gemini\s+ai|openai\s+chatgpt|chat\s*gpt|chatgpt|nano\s*banana|nanobanana|claude\s+ai|perplexity\s+ai|meta\s+ai|gemini|claude|perplexity|copilot|grok|gpt)"


def _clean_image_subject(raw: str) -> str:
    s = " ".join((raw or "").split()).strip(" .!?,:;\"'")
    s = re.sub(r"^(?:a|an|the|some|ek|koi)\s+", "", s, flags=re.I).strip()
    s = re.sub(r"\s+(?:ki|ka|ke|for|to|please|plz)$", "", s, flags=re.I).strip()
    # Collapse Whisper duplicate artifacts like "Nature of Nature" -> "Nature".
    m_dup = re.match(r"^([a-z0-9 ]{2,24})\s+of\s+\1$", s, re.I)
    if m_dup:
        s = m_dup.group(1).strip()
    return s[:160]
