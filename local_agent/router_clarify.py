"""Clarification prompt helpers, transcript sanity checks, and LLM plan-step coercion."""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from .intent_schema import (
    ALLOWED_LLM_TOOLS as _ALLOWED_LLM_TOOLS,
    EXECUTABLE_LEGACY_KINDS as EXECUTABLE_INTENT_KINDS,
    READONLY_PRE_CLARIFY_KINDS as _READONLY_PRE_CLARIFY_KINDS,
)
from .models import Intent
from .router_lexicon import (
    _AI_SITE_ALT,
    _BAD_ANSWER_PLACEHOLDERS,
    _FILLER_NOISE_PHRASES,
    _FOLLOWUP_ACTIONS,
    _KNOWN_SHORT_ACRONYMS,
    _NOISE_HALLUCINATIONS,
    _PLACEHOLDER_CONTACTS,
    _SAFE_LLM_HOTKEYS,
    _SECRET_FIELD_RE,
    _VOWELS,
    _WHISPER_TAG_ONLY,
    _clean_image_subject,
    normalize_spoken,
)

if TYPE_CHECKING:
    from .app_index import AppIndex


def _is_devanagari_char(ch: str) -> bool:
    return "\u0900" <= ch <= "\u097f"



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



_DANGLING_FRAGMENT_END_RE = re.compile(
    r"\b(?:the|a|an|is|are|was|were|to|of|in|on|at|for|with|by|and|or|but|from|into|that|this|which|my|your|our|aur|ya|phir)\s*$",
    re.I,
)
_COMPLETE_DANGLING_OK_RE = re.compile(
    r"^(?:yes|no|ok|okay|stop|cancel|pause|resume|mute|unmute|lock|back|home|"
    r"(?:volume|brightness|scroll|turn)\s+(?:up|down)|"
    r"(?:zoom|log|sign)\s+(?:in|out)|"
    r"(?:turn|switch)\s+(?:on|off)|"
    r"go\s+back|stand\s+by|what\s+is\s+(?:this|that))$",
    re.I,
)


def is_incomplete_fragment(text: str) -> bool:
    """True when a speech hypothesis ends mid-clause (e.g. 'Sidebar is the', 'Set alarm at', 'Open screen by')."""
    raw = " ".join((text or "").replace("’", "'").split()).strip(" .!?।,…")
    if not raw:
        return True
    if raw.endswith("...") or (text or "").strip().endswith(("...", "…")):
        words = raw.split()
        if len(words) <= 4:
            return True
    if _COMPLETE_DANGLING_OK_RE.match(raw):
        return False
    words = raw.split()
    if len(words) >= 2 and _DANGLING_FRAGMENT_END_RE.search(raw):
        return True
    if len(words) >= 2 and words[0].lower() in {"and", "or", "but", "aur"} and len(words) <= 3:
        return True
    return False


def split_executable_and_clarify(intents: list[Intent]) -> tuple[list[Intent], Intent | None, list[str]]:
    """Validate intents before dispatch: separate ask_user metadata and reject unknown kinds.

    If a mixed list contains ask_user, only safe read-only intents are allowed to execute
    before prompting the user for clarification — except explicit-browser `open_url` clauses
    in a multi-browser request marked `allow_pre_clarify=True` when asking about a separate
    ambiguous website slot.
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
        ask_slot = str(ask_it.args.get("slot") or "").strip().lower()
        safe_ro = [
            it
            for it in executable
            if it.kind in _READONLY_PRE_CLARIFY_KINDS
            or (
                ask_slot in {"website", "browser_website"}
                and it.kind == "open_url"
                and bool(it.args.get("allow_pre_clarify"))
                and bool(it.args.get("browser"))
            )
        ]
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
        elif action == "take_screenshot":
            arg, extra = _p("destination", "target") or "local", ""
        elif action == "screenshot_to_ai":
            arg = _p("site", "app", "destination", "target") or "chatgpt"
            extra = _p("prompt", "question", "extra")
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
    if action == "screenshot_to_ai":
        from .router_matchers import _resolve_ai_site

        if _resolve_ai_site(arg) is None:
            return None
    if action == "mcp_call" and ":" not in arg:
        return None
    if action == "answer":
        ans = (arg or extra).lower().strip(" .!\"'<>")
        if not ans or ans in _BAD_ANSWER_PLACEHOLDERS:
            return None
    return {"tool": action, "arg": arg, "extra": extra}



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
    if re.match(
        r"^(?:(?:take|grab|capture)\s+(?:a\s+)?(?:screenshot|screen\s+shot|ss)\s+(?:and\s+)?(?:send|share|upload)(?:\s+it)?|"
        r"(?:send|share)\s+(?:a\s+)?(?:screenshot|screen\s+shot|ss)|"
        r"(?:screenshot|ss)\s+(?:lekar\s+|leke\s+)?(?:bhejo|bhej\s+do|send\s+karo|share\s+karo))$",
        low,
    ) and not re.search(r"\b(?:mat|nahi|don'?t|without|local|locally|bas|sirf|only|just)\b", low):
        return _q(
            "स्क्रीनशॉट कहाँ भेजना है — ChatGPT, Gemini, WhatsApp, या ईमेल?",
            "Screenshot kahan bhejna hai — ChatGPT, Gemini, WhatsApp, ya email?",
            "Send the screenshot where — ChatGPT, Gemini, WhatsApp, or email?",
            "screenshot_dest",
        )
    # "Open a website in Brave" / "Brave me koi website kholo" -> preserve resolved_application for multi-turn answer.
    _b_disp_map = {
        "chrome": "Google Chrome",
        "google chrome": "Google Chrome",
        "brave": "Brave",
        "edge": "Microsoft Edge",
        "microsoft edge": "Microsoft Edge",
        "firefox": "Firefox",
    }
    m_web_en = re.match(
        r"^(?:open|launch|go\s+to)\s+(?:a\s+|some\s+|any\s+)?(?:website|site|webpage|web\s+page|url)\s+(?:in|on|with)\s+(google\s+chrome|microsoft\s+edge|chrome|brave|edge|firefox)(?:\s+browser)?$",
        low,
    )
    m_web_hi = re.match(
        r"^(google\s+chrome|microsoft\s+edge|chrome|brave|edge|firefox)(?:\s+browser)?\s+(?:mein|me|par|pe)\s+(?:koi\s+|ek\s+)?(?:website|site|webpage)\s+(?:kholo|khol\s+do|open(?:\s+karo)?)$",
        low,
    )
    m_web = m_web_en or m_web_hi
    if m_web:
        b_disp = _b_disp_map[re.sub(r"\s+", " ", m_web.group(1)).strip()]
        msg = {
            "hi": f"{b_disp} में कौन-सी वेबसाइट खोलनी है?",
            "hinglish": f"{b_disp} mein kaunsi website kholni hai?",
            "en": f"Which website should I open in {b_disp}?",
        }[lang]
        return Intent(
            "ask_user",
            target=msg,
            args={
                "slot": "website",
                "original_text": s,
                "resolved_application": b_disp,
                "missing_slots": ["website"],
            },
            raw_text=s,
        )
    return None



_BARE_WAKE_REPLIES = frozenset(
    {"aero", "hey aero", "hi aero", "ok aero", "okay aero", "hello aero", "arrow", "airo", "एरो", "एयरो", "ऐरो"}
)


def combine_clarification_reply(
    original_text: str,
    slot: str,
    reply_text: str,
    *,
    app_index: AppIndex | None = None,
    screen_qa_matcher: Callable[[str], Any] | None = None,
    resolved_application: str = "",
) -> str:
    """Merge a user's follow-up answer with the original incomplete request for clean re-routing."""
    orig = " ".join((original_text or "").split()).strip()
    rep = " ".join((reply_text or "").split()).strip(" .!?।")
    if not rep:
        return orig
    low_rep = rep.lower()
    if low_rep.strip(" ,.!।?") in _BARE_WAKE_REPLIES:
        return orig
    if slot in {"website", "browser_website", "open_target"}:
        # Preserve an already-resolved browser (e.g. "Brave") across single/multi-turn replies.
        br = (resolved_application or "").strip()
        if not br:
            m_br = re.search(r"\b(?:google\s+chrome|microsoft\s+edge|chrome|brave|edge|firefox)\b", orig, re.I)
            if m_br:
                b_tok = " ".join(m_br.group(0).lower().split())
                br = {
                    "chrome": "Google Chrome",
                    "google chrome": "Google Chrome",
                    "brave": "Brave",
                    "edge": "Microsoft Edge",
                    "microsoft edge": "Microsoft Edge",
                    "firefox": "Firefox",
                }.get(b_tok, m_br.group(0).title())
        if re.match(r"^(?:open|launch|go\s+to)\s+.+\s+(?:in|on|with)\s+(?:google\s+chrome|microsoft\s+edge|chrome|brave|edge|firefox)\b", low_rep):
            return rep
        if re.match(r"^(?:close|quit|stop|lock|mute|unmute|set\s+volume|volume|brightness|read\s+screen|take\s+screenshot)\b", low_rep):
            return rep
        # Never fold an unrelated standalone desktop-app command (e.g. "open notepad") into the pending browser.
        m_app_cmd = re.match(r"^(?:open|launch|start)\s+([a-z0-9][a-z0-9 _'-]{1,36})$", low_rep)
        if m_app_cmd:
            cand_app = m_app_cmd.group(1).strip()
            if "." not in cand_app and (
                cand_app in {"notepad", "calculator", "calc", "spotify", "explorer", "file explorer", "settings", "task manager", "terminal", "cmd", "powershell", "paint", "vscode", "vs code", "antigravity", "vlc", "whatsapp", "telegram"}
                or (app_index is not None and app_index.resolve_app(cand_app) is not None)
            ):
                return rep
        cleaned_site = re.sub(r"^(?:open|launch|go\s+to|website|site|it(?:'s|\s+is))\s+", "", rep, flags=re.I).strip(" .!?।")
        if not cleaned_site:
            return orig
        if br:
            return f"open {cleaned_site} in {br}"
        return f"open {cleaned_site}"
    if slot == "message":
        if re.match(r"^(?:message|msg|send|whatsapp)\b", low_rep):
            return rep
        # Never prepend "message " onto standalone or screen-reading/Devanagari requests.
        if (
            (screen_qa_matcher is not None and screen_qa_matcher(rep) is not None)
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
        # Do not turn a bare app/word reply into "open <app>" when the pending file question asks to convert/edit a file.
        if slot == "file" and re.search(r"\b(?:convert|make\s+it|export|rename)\b|\.[a-z0-9]{2,5}\b", orig, re.I) and not re.search(r"\.[a-z0-9]{2,5}\b", low_rep):
            return f"{orig} {rep}".strip()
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
    if slot == "screenshot_dest":
        from .router_matchers import _is_local_screenshot_negation, _resolve_ai_site

        if (
            _is_local_screenshot_negation(rep)
            or re.search(
                r"(?:\b(?:nahi|nahin|mat|no|not|none|nowhere|don'?t|dont|without|only|just|bas|sirf|local|locally|save|skip|cancel)\b|"
                r"नहीं|मत|कहीं\s*नहीं|बस|सिर्फ|लोकल|सेव)",
                rep,
                re.I,
            )
        ):
            return "save screenshot locally"
        cleaned_dest = re.sub(
            r"^(?:(?:please|just)\s+)?(?:(?:send|sent|share|upload|attach)(?:\s+(?:it|this|the\s+screenshot|screenshot))?\s+)?(?:to|on|in|into|par|pe|ko)\s+",
            "",
            low_rep,
            flags=re.I,
        ).strip(" .!?।")
        if re.fullmatch(r"anti[\s-]*gravit(?:y|a)(?:\s+ide)?", cleaned_dest):
            return "take screenshot and send to antigravity"
        ai_hit = _resolve_ai_site(cleaned_dest)
        if ai_hit is not None:
            return f"take screenshot and send to {ai_hit[0]}"
        if re.search(r"\b(?:whatsapp|email|gmail|mail)\b", low_rep):
            return f"take screenshot and send on {cleaned_dest or rep}"
        if len(rep.split()) >= 5 or re.search(r"(?:screenshot|screen|chat\s*gpt|chatgpt|gemini|claude)", rep, re.I):
            return rep
        return f"take screenshot and send to {cleaned_dest or rep}"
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
