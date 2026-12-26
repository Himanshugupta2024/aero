"""Intent Router worker: fast rule/fuzzy classifier with compound step splitting."""

from __future__ import annotations

import ast
import json
import operator
import re
import urllib.request
from collections import deque
from pathlib import Path
from urllib.parse import quote_plus

from aero_core.act.keys import parse_combo

from .app_index import AppIndex
from .brain import AeroBrain
from .context_state import ConversationContext, ConversationContextManager
from .instant_grammar import match_instant_grammar
from .screen_context_resolver import (
    ObservationCategory,
    ObservationPolicy,
    ScreenContextResolver,
    classify_observation_policy,
)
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
from .screen_find import get_foreground_title, get_screen_context, read_screen_text
from .router_clarify import (
    _CORRUPTED_CLARIFY_ELLIPSIS_RE,
    _VALID_SHORT_CLARIFY_RE,
    _coerce_plan_step,
    _is_devanagari_char,
    _match_clarify_slot,
    build_followup_prompt,
    combine_clarification_reply as _combine_clarification_reply,
    is_corrupted_clarify_reply,
    is_unclear_transcript,
    split_executable_and_clarify,
)
from .router_lexicon import (
    _BAD_ANSWER_PLACEHOLDERS,
    _BARGE_IN_STOP_RE,
    _CHAIN_SPLIT_RE,
    _COMPOUND_RESTART_RE,
    _COMPOUND_SHUTDOWN_RE,
    _CONFIRM_NO_RE,
    _CONFIRM_YES_RE,
    _DEVANAGARI_DIGITS,
    _DEVANAGARI_WORD_RE,
    _ENTER_SECRET_CMD_RE,
    _EXIT_VOICE_RE,
    _FILLER_NOISE_PHRASES,
    _FOLLOWUP_ACTIONS,
    _FOLLOWUP_NO_RE,
    _HINGLISH_KARKE_SPLIT_RE,
    _HOTKEY_MAP,
    _KNOWN_SHORT_ACRONYMS,
    _NOISE_HALLUCINATIONS,
    _PLACEHOLDER_CONTACTS,
    _POLITE_PREFIX,
    _SAFE_LLM_HOTKEYS,
    _SECRET_FIELD_RE,
    _SLEEP_VOICE_RE,
    _SPOKEN_SECRET_RE,
    _STANDALONE_CMD_START_RE,
    _STANDALONE_HINGLISH_END_RE,
    _STEP_VERBS,
    _TRAILING_PLEASE,
    _VAGUE_CLARIFY_RE,
    _VERB_COMMA,
    _VISION_COMMAND_RE,
    _VOWELS,
    _WAIT_HOLD_RE,
    _WAKE_PHRASE_RE,
    _WHISPER_TAG_ONLY,
    _WORD_NUMS,
    hindi_to_hinglish,
    normalize_spoken,
)
from .router_matchers import (
    _IDE_RELAY_EXTERNAL_EXCLUDE_RE,
    _IDE_RELAY_OPEN_RE,
    _LOCAL_PLAYER_NAME_RE,
    _match_ai_web_task,
    _match_autonomy_mode,
    _match_brain_config,
    _match_calendar_op,
    _match_clipboard_ai,
    _match_clipped_fragment,
    _match_compound_control_priority,
    _match_dev_copilot,
    _match_email_draft,
    _match_file_ops,
    _match_find_file,
    _match_greeting_or_job_portal,
    _match_ide_inspect,
    _match_ide_relay,
    _match_job_prefill,
    _match_job_search,
    _match_job_workflow,
    _match_local_media_control,
    _match_local_screenshot,
    _match_memory_intent,
    _match_mic_config,
    _match_mission_op,
    _match_news,
    _match_office_ops,
    _match_recording_task,
    _match_reply_lang_pref,
    _match_resume_video,
    _match_resume_work,
    _match_screen_qa,
    _match_screenshot_to_ai,
    _match_site_search,
    _match_spotify_song,
    _match_ui_numbers,
    detect_reply_language,
    redact_spoken_secrets,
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


def is_followup_decline(text: str) -> bool:
    """Return True when the user answers a follow-up prompt with a pure 'no / nothing else / bas'."""
    raw = " ".join((text or "").replace("’", "'").split()).strip(" .,!?;:-")
    return bool(raw and _FOLLOWUP_NO_RE.match(raw))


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
_FAST_PATH_KINDS = frozenset({
    "open_app", "close_app", "focus_app", "open_folder", "open_url",
    "volume", "brightness", "media_key", "local_media_control", "scroll", "hotkey", "system_info",
    "control", "answer", "type_text", "site_search", "job_search", "screen_qa", "resume_media", "resume_work", "ide_inspect", "ide_relay",
})

# Authoritative executable intent kinds derived from intent_schema.INTENT_SPECS.
# 'ask_user' and 'none' are strictly runner-level metadata and NEVER executable.
EXECUTABLE_INTENT_KINDS = _CANONICAL_EXECUTABLE_KINDS


_READONLY_PRE_CLARIFY_KINDS = _CANONICAL_READONLY_PRE_CLARIFY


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


_SCREEN_CONTEXT_CUE_RE = re.compile(
    r"\b(?:this|that|here|current(?:ly)?|screen|page|window|error|bug|issue|crash(?:ing)?|fail(?:ing)?|"
    r"fix|debug|check|explain|summarize|read|what(?:'s|\s+is)\s+on|continue|"
    r"resume\s+(?:where|from|working|the\s+(?:task|session|video|download|call)|my\s+(?:task|session|video|download|work))|"
    r"working\s+on|isko|ise|isme|ye|yeh|yahan|dekho|dekh|padho|samjhao|batao)\b|"
    r"(?:देखो|पढ़ो|समझाओ|स्क्रीन|इसको|यह|ये|यहाँ|एरर)",
    re.I,
)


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
    "hotstar": ("https://www.hotstar.com/", "JioHotstar"),
    "jiohotstar": ("https://www.hotstar.com/", "JioHotstar"),
    "jio hotstar": ("https://www.hotstar.com/", "JioHotstar"),
}
# Narrow Whisper phonetic variants strictly scoped to browser site matching (never global text mutation).
_SITE_PHONETIC_ALIASES: dict[str, str] = {
    "you tube": "youtube",
    "youtoob": "youtube",
    "yutub": "youtube",
    "yutoob": "youtube",
    "jio hot star": "jiohotstar",
    "geohot star": "jiohotstar",
    "geohot start": "jiohotstar",
    "geo hot star": "jiohotstar",
    "geo hot start": "jiohotstar",
    "jio hot start": "jiohotstar",
    "jiwo hot stail": "jiohotstar",
    "jiwo hot istayal": "jiohotstar",
    "jiwo hot style": "jiohotstar",
    "jiyo ho to istaar": "jiohotstar",
    "jiyo hot star": "jiohotstar",
}
_BROWSER_ALIASES: dict[str, tuple[str, str]] = {
    "chrome": ("Google Chrome", "google chrome"),
    "google chrome": ("Google Chrome", "google chrome"),
    "edge": ("Microsoft Edge", "microsoft edge"),
    "microsoft edge": ("Microsoft Edge", "microsoft edge"),
    "brave": ("Brave", "brave"),
    "firefox": ("Firefox", "firefox"),
    "mozilla firefox": ("Firefox", "firefox"),
}
_BARE_DIRECT_APP_BLOCKLIST = frozenset({
    "send", "now send", "open", "close", "play", "search", "find", "show",
    "read", "save", "share", "upload", "run", "start", "stop", "resume", "continue",
})
_BARE_MSG_BODY_TOKENS = frozenset(
    {"", "message", "msg", "ek message", "ek msg", "a message", "whatsapp", "text", "sandesh", "संदेश", "मैसेज"}
)


def combine_clarification_reply(
    original_text: str,
    slot: str,
    reply_text: str,
    *,
    app_index: AppIndex | None = None,
    resolved_application: str = "",
) -> str:
    """Merge a user's follow-up answer with the original incomplete request for clean re-routing."""
    return _combine_clarification_reply(
        original_text,
        slot,
        reply_text,
        app_index=app_index,
        screen_qa_matcher=_match_screen_qa,
        resolved_application=resolved_application,
    )


_SCREEN_UIA_CUE_RE = re.compile(
    r"(?:\b(?:screen|window|tab|button|click|tap|press|link|menu|dialog|popup|modal|field|input|box|form|"
    r"select|scroll|fill|type|submit|save\s+button|error|bug|warning|traceback|visible|shown|showing|"
    r"displayed|page|read|explain|summarize|summarise|describe|review|inspect|check\s+this|"
    r"this|that|it|here|there|above|below|currently)\b|"
    r"स्क्रीन|विंडो|टैब|बटन|क्लिक|यह|ये|इसको|उसको|यहाँ|वहाँ|एरर|दिख)",
    re.I,
)


def needs_screen_ocr_context(text: str) -> bool:
    """Return True when the utterance references visible work/errors/screen elements."""
    return bool(_SCREEN_CONTEXT_CUE_RE.search(text or ""))


def needs_screen_uia_context(text: str, *, has_active_task: bool = False) -> bool:
    """Return True only when UIA element labels could plausibly help route `text`."""
    if has_active_task or needs_screen_ocr_context(text):
        return True
    return bool(_SCREEN_UIA_CUE_RE.search(text or ""))


class IntentRouter:
    """Routes voice/text commands into deterministic OS actions, multi-brain AI tools, or vision fallback."""

    def __init__(
        self,
        app_index: AppIndex | None = None,
        brain: AeroBrain | None = None,
        memory: MemoryStore | None = None,
        screen_resolver: ScreenContextResolver | None = None,
    ) -> None:
        self.app_index = app_index or AppIndex()
        self.brain = brain or AeroBrain()
        self.memory = memory or MemoryStore()
        self._screen_resolver = screen_resolver
        self._history: deque[tuple[str, str]] = deque(maxlen=4)
        self._recent_actions: deque[str] = deque(maxlen=6)
        self.last_reply_lang: str = "en"
        self.last_llm_unavailable: bool = False
        self.last_llm_error: str = ""
        self.last_observation_policy: ObservationPolicy | None = None
        self.last_resolve_ms: float = 0.0
        self.last_app: str = ""
        self._last_app_fresh: bool = False
        self.last_folder: str = ""
        self.last_file: str = ""
        self.active_project: str = ""
        self.context: ConversationContext = ConversationContext()
        # Co-locate persistent context beside MemoryStore so tests stay strictly isolated in temp dirs.
        _mem_p = getattr(self.memory, "path", None)
        _ctx_p = (Path(_mem_p).parent / "conversation_context.json") if _mem_p else None
        self.context_mgr = ConversationContextManager(path=_ctx_p)

    def _get_screen_resolver(self) -> ScreenContextResolver:
        if self._screen_resolver is None:
            self._screen_resolver = ScreenContextResolver()
        return self._screen_resolver

    def _observe_screen(self, *, allow_ocr: bool = False, force_refresh: bool = False):
        import time as _t

        t0 = _t.perf_counter()
        snap = self._get_screen_resolver().resolve(
            allow_ocr=allow_ocr,
            force_refresh=force_refresh,
            conversation_context=self.context,
            last_known_app=self.last_app,
        )
        self.last_resolve_ms = (_t.perf_counter() - t0) * 1000.0
        return snap

    def record_outcome(self, intents: list[Intent], result: Any, *, raw_text: str = "") -> None:
        """Persist evidence-backed outcome status into ConversationContext & ActiveTaskContext."""
        if not intents or result is None:
            return
        data = dict(getattr(result, "data", None) or {})
        action_taken = str(getattr(result, "action_taken", "") or "")
        msg = str(getattr(result, "message", "") or "")
        ver = bool(getattr(result, "verified", False))
        ok = bool(getattr(result, "ok", False))
        out_status = str(data.get("outcome_status") or "").upper()
        if not out_status:
            if action_taken in {"spotify_search_opened", "youtube_search_opened"}:
                out_status = "URL_OPENED"
            elif action_taken == "video_play":
                out_status = "PLAYBACK_STARTED" if ver else "PAGE_LOADED"
            elif action_taken == "open_url":
                out_status = "URL_OPENED"
            elif action_taken == "open_app":
                out_status = "APP_OPENED"
            else:
                out_status = "ACTION_VERIFIED" if (ok and ver) else ("FAILED" if not ok else "UNKNOWN")
        primary = intents[-1]
        app_id = str(data.get("app_identity") or primary.args.get("app") or self.last_app or "")
        target_lbl = str(data.get("target_label") or primary.target or "")
        self.context.record_verified_action(
            app=app_id,
            action=primary.kind,
            target=target_lbl,
            outcome_status=out_status,
            detail=msg,
            verified=ver,
        )
        # Update shared persisted ConversationContextManager across Voice/PTT/CLI/Bar/Dashboard.
        try:
            ents_u: dict[str, Any] = {}
            params_u: dict[str, Any] = {}
            t_type = ""
            if primary.kind == "job_search":
                t_type = "job_search"
                params_u = {"role": primary.target, "location": primary.args.get("location") or "", "platforms": primary.args.get("platforms") or []}
                ents_u["last_platform"] = (primary.args.get("platforms") or ["linkedin"])[0]
            elif primary.kind in {"open_app", "focus_app"}:
                t_type = "app_session"
                ents_u["last_app"] = primary.target
                if any(b in (primary.target or "").lower() for b in ("chrome", "brave", "edge", "firefox")):
                    ents_u["last_browser"] = primary.target
                for src_k, dst_k in (("hwnd", "last_hwnd"), ("pid", "last_pid")):
                    if data.get(src_k):
                        ents_u[dst_k] = int(data[src_k])
                ents_u["last_action"] = primary.kind
                ents_u["last_result"] = msg[:160]
                if data.get("last_search"):
                    ents_u["last_search"] = str(data["last_search"])
            elif primary.kind == "dual_browser_search" and isinstance(data.get("results"), dict):
                for b_k, b_res in data["results"].items():
                    if isinstance(b_res, dict) and b_res.get("ok"):
                        self.context_mgr.set_window_context(
                            b_k,
                            app=b_k.title(),
                            hwnd=int(b_res.get("hwnd") or 0),
                            pid=int(b_res.get("pid") or 0),
                            last_action="dual_browser_search",
                            last_search=str(b_res.get("query") or ""),
                            last_url=str(b_res.get("url") or ""),
                            last_result=msg[:160],
                        )
            elif primary.kind == "find_file":
                t_type = "file_search"
                fp = str(data.get("file_path") or data.get("path") or "")
                if fp:
                    ents_u["last_file"] = fp
            elif primary.kind == "take_screenshot":
                t_type = "screenshot"
                sp = str(data.get("path") or data.get("screenshot_path") or "latest_screenshot")
                ents_u["last_screenshot"] = sp
            elif primary.kind == "office_ops":
                t_type = "excel_report" if "excel" in (primary.target or "").lower() or "xlsx" in msg.lower() else "office_ops"
                fp = str(data.get("path") or data.get("file_path") or primary.target or "")
                if fp:
                    ents_u["last_report"] = fp
                    params_u["file_path"] = fp
            if primary.kind not in {"ide_relay", "wait_ms"}:
                self.context_mgr.clear_pending_confirmation()
            if t_type and ok:
                self.context_mgr.create_task(
                    task_type=t_type,
                    user_intent=raw_text or primary.raw_text or primary.target,
                    assistant_action=msg,
                    task_parameters=params_u,
                    entities=ents_u,
                )
                if primary.kind in {"open_app", "focus_app"}:
                    wk = "antigravity" if "antigravity" in (primary.target or "").lower() else (primary.target or "").lower()
                    self.context_mgr.set_window_context(
                        wk,
                        app=primary.target,
                        hwnd=int(data.get("hwnd") or 0),
                        pid=int(data.get("pid") or 0),
                        last_action=primary.kind,
                        last_result=msg[:160],
                    )
        except Exception:
            pass
        if primary.kind == "open_url" and "spotify" in (primary.target or "").lower():
            self.last_app = "Spotify"
            self.context.last_app = "Spotify"
            self._last_app_fresh = True
            self.context.set_active_task(
                task_id=f"spotify-{len(self._history)}",
                previous_request=raw_text or primary.raw_text or primary.target,
                resolved_intent="spotify_play",
                active_app="spotify",
                target_query=str(primary.args.get("label") or "").removeprefix("Spotify:").strip(),
                last_action_status=out_status,
                last_action_result=msg,
                ttl_s=120.0,
            )
        elif primary.kind == "app_action" and app_id:
            self.last_app = app_id.capitalize() if app_id.islower() else app_id
            self.context.last_app = self.last_app
            self._last_app_fresh = True
            self.context.set_active_task(
                task_id=f"{app_id}-{len(self._history)}",
                previous_request=raw_text or primary.raw_text or target_lbl,
                resolved_intent=str(primary.args.get("postcondition") or "app_action"),
                active_app=app_id.lower(),
                target_query=target_lbl,
                last_verified_target=target_lbl if ver else "",
                last_action_status=out_status,
                last_action_result=msg,
                ttl_s=120.0,
            )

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
                at_cur = self.context.get_active_task()
                if at_cur is not None and at_cur.active_app and (at_cur.active_app in t.lower() or t.lower() in at_cur.active_app):
                    self.context.clear_active_task()
            elif k == "ask_user" and str(it.args.get("slot") or "") == "spotify_song":
                self.context.set_active_task(
                    task_id=f"spotify-{len(self._history)}",
                    previous_request=it.raw_text or str(it.args.get("original_text") or "play on spotify"),
                    resolved_intent="spotify_play",
                    active_app="spotify",
                    pending_clarification=t,
                    ttl_s=120.0,
                )
            elif k == "open_url" and t and ("spotify:search:" in t.lower() or "open.spotify.com" in t.lower()):
                self.context.last_url = t
                self.last_app = "Spotify"
                self.context.last_app = "Spotify"
                self._last_app_fresh = True
                self.context.set_active_task(
                    task_id=f"spotify-{len(self._history)}",
                    previous_request=it.raw_text or t,
                    resolved_intent="spotify_play",
                    active_app="spotify",
                    target_query=str(it.args.get("label") or "").removeprefix("Spotify:").strip(),
                    last_action_status="URL_OPENED",
                    last_action_result="Spotify search opened. Playback has not started yet.",
                    ttl_s=120.0,
                )
            elif k == "open_url" and t:
                self.context.last_url = t
                if "youtube.com" in t.lower() or "google.com" in t.lower():
                    at_cur = self.context.get_active_task()
                    if at_cur is not None and at_cur.active_app == "spotify":
                        self.context.clear_active_task()
                    exp_b = str(it.args.get("browser") or "chrome").lower()
                    self.context.set_active_task(
                        task_id=f"web-{len(self._history)}",
                        previous_request=it.raw_text or t,
                        resolved_intent="browser_navigate",
                        active_app=exp_b,
                        target_query=str(it.args.get("label") or t),
                        last_action_status="URL_OPENED",
                        ttl_s=120.0,
                    )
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
            if k in {"job_search", "email_draft", "office_ops", "open_folder", "play_media"}:
                at_cur = self.context.get_active_task()
                if at_cur is not None and at_cur.active_app == "spotify":
                    self.context.clear_active_task()

    def _last_ai_site(self) -> str:
        """Return normalized AI site key from recent context (e.g. 'chatgpt', 'gemini') or ''."""
        last_u = str(getattr(self.context, "last_url", "") or "").lower()
        for needle, key in (
            ("chatgpt.com", "chatgpt"),
            ("gemini.google.com", "gemini"),
            ("claude.ai", "claude"),
            ("perplexity.ai", "perplexity"),
            ("copilot.microsoft.com", "copilot"),
            ("grok.com", "grok"),
        ):
            if needle in last_u:
                return key
        for act in reversed(self._recent_actions):
            low_a = act.lower()
            if "chatgpt" in low_a:
                return "chatgpt"
            if "gemini" in low_a:
                return "gemini"
            if "claude" in low_a:
                return "claude"
        return ""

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
            # Fall back to live foreground HWND only when unambiguous, non-sensitive,
            # and never a Windows shell host (Quick Settings, Start Menu, DWM, etc.).
            _SHELL_PROCS = {
                "shellhost.exe",
                "shellexperiencehost.exe",
                "searchhost.exe",
                "startmenuexperiencehost.exe",
                "applicationframehost.exe",
                "lockapp.exe",
                "dwm.exe",
                "textinputhost.exe",
            }
            snap = self._observe_screen(allow_ocr=False)
            if (
                snap.hwnd > 0
                and bool(snap.window_title)
                and not snap.sensitive
                and snap.capture_state not in {"blocked_sensitive", "paused_pressure"}
                and snap.app_identity not in {"", "none", "generic"}
                and snap.process_name
                and snap.process_name.lower() not in _SHELL_PROCS
            ):
                return Intent(
                    "close_app",
                    target=snap.app_identity,
                    args={"process_names": [snap.process_name], "hwnd": snap.hwnd, "source": "live_foreground"},
                    raw_text=s,
                )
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

    def _resolve_follow_up_or_screen_intent(self, text: str, policy: ObservationPolicy) -> Intent | None:
        """Resolve Category B/C screen-dependent & follow-up requests against active context + fresh HWND."""
        raw = " ".join((text or "").replace("’", "'").split()).strip(" .!?,।;:")
        if not raw:
            return None
        raw_no_now = re.sub(r"^(?:now|ab|abhi)\s+", "", raw, flags=re.I).strip()
        low = raw_no_now.lower()
        lang = self.last_reply_lang if self.last_reply_lang in {"hi", "hinglish", "en"} else "en"
        active_task = self.context.get_active_task()

        # 1. Explicit "continue the previous task" / "continue there"
        if re.match(r"^(?:continue|resume)\s+(?:the\s+)?(?:previous|last)\s+(?:task|action|work)$|^continue\s+there$|^use\s+the\s+previous\s+app(?:lication)?$", low):
            if active_task is not None:
                prev_app = active_task.active_app or "generic"
                prev_tgt = active_task.target_query or active_task.last_verified_target
                if prev_tgt:
                    return Intent(
                        "app_action",
                        target=prev_tgt,
                        args={
                            "app": prev_app,
                            "verb": "click",
                            "postcondition": "playback_started" if prev_app == "spotify" else "action_verified",
                            "resumed_task_id": active_task.task_id,
                        },
                        raw_text=raw,
                    )
                msg = f"Continuing previous task in {prev_app}: {active_task.previous_request}"
                return Intent("answer", target=msg, args={"resumed_task_id": active_task.task_id, "active_app": prev_app}, raw_text=raw)
            q = {
                "hi": "पिछले काम का संदर्भ समाप्त हो गया है। अब क्या करूँ?",
                "hinglish": "Pichle task ka context expire ho gaya hai. Ab kya karoon?",
                "en": "The previous task context has expired. What would you like me to do?",
            }[lang]
            return Intent("ask_user", target=q, args={"slot": "detail", "original_text": raw}, raw_text=raw)

        # 2. Generic ordinal result/option/folder follow-up:
        # e.g. "open the second result" or "No, open second, this video folder."
        ord_clean = re.sub(r"^(?:no|nahi|now)[,\s]+", "", raw, flags=re.I).strip()
        ord_clean = re.sub(r"\s*,\s*", " ", ord_clean).lower()
        m_ord = re.match(
            r"^(?:open|select|choose|pick|click)\s+(?:the\s+)?(first|second|third|fourth|fifth|1st|2nd|3rd|4th|5th|[1-5])"
            r"(?:\s+(?:this|the|my|in\s+this|in\s+the))?\s+(?:[a-z]+\s+)?(result|option|item|link|playlist|one|folder|video|file|movie|document|track|song)$",
            ord_clean,
        )
        if m_ord:
            ord_map = {
                "first": 1, "1st": 1, "1": 1,
                "second": 2, "2nd": 2, "2": 2,
                "third": 3, "3rd": 3, "3": 3,
                "fourth": 4, "4th": 4, "4": 4,
                "fifth": 5, "5th": 5, "5": 5,
            }
            n = ord_map.get(m_ord.group(1), 0)
            self.context.expire()
            if n and self.context.last_result_items and len(self.context.last_result_items) >= n:
                chosen = self.context.last_result_items[n - 1]
                r_app = self.context.last_result_app or (active_task.active_app if active_task else "chrome")
                lbl = str(chosen.get("title") or chosen.get("label") or f"result {n}")
                url = str(chosen.get("url") or "")
                post = "navigation" if r_app in {"chrome", "edge"} else "item_selected"
                return Intent(
                    "app_action",
                    target=lbl,
                    args={"app": r_app, "verb": "click", "postcondition": post, "result_index": n, "url": url, "explicit_app": r_app},
                    raw_text=raw,
                )
            # No stored result list -> observe fresh screen for visible selectable controls.
            snap = self._observe_screen(allow_ocr=True)
            if snap.sensitive or snap.capture_state == "blocked_sensitive":
                return Intent("ask_user", target="Screen reading is blocked for this sensitive window.", args={"slot": "detail", "original_text": raw}, raw_text=raw)
            if snap.capture_state == "paused_pressure":
                return Intent("ask_user", target="Screen perception is paused due to critical resource pressure.", args={"slot": "detail", "original_text": raw}, raw_text=raw)
            if n and len(snap.visible_controls) >= n:
                ctrl = snap.visible_controls[n - 1]
                lbl = str(ctrl.get("label") or ctrl.get("name") or f"option {n}")
                return Intent(
                    "app_action",
                    target=lbl,
                    args={"app": snap.app_identity, "verb": "click", "postcondition": "item_selected", "result_index": n},
                    raw_text=raw,
                )
            if self.context.last_shortlist:
                return None  # Let existing job_workflow matcher handle job shortlists.
            return Intent("ask_user", target=f"I couldn't find option #{n} on the current screen. Which item should I select?", args={"slot": "detail", "original_text": raw}, raw_text=raw)

        # 3. "open that file" / "open the document I am viewing"
        if re.match(r"^(?:open\s+(?:that|this)\s+(?:file|document)|open\s+the\s+(?:document|file)\s+i(?:'m|\s+am)\s+viewing)$", low):
            if self.last_file and Path(self.last_file).exists():
                return Intent("find_file", target=self.last_file, args={"path": self.last_file, "source": "context_last_file"}, raw_text=raw)
            snap = self._observe_screen(allow_ocr=False)
            if snap.sensitive or snap.capture_state == "blocked_sensitive":
                return Intent("ask_user", target="Screen reading is blocked for this sensitive window.", args={"slot": "detail", "original_text": raw}, raw_text=raw)
            for ctrl in snap.visible_controls:
                if ctrl.get("selected") and ctrl.get("label"):
                    lbl = str(ctrl["label"]).strip()
                    return Intent(
                        "app_action",
                        target=lbl,
                        args={"app": snap.app_identity, "verb": "open", "postcondition": "file_opened", "hwnd": snap.hwnd},
                        raw_text=raw,
                    )
            return Intent("ask_user", target="Which file would you like me to open?", args={"slot": "file", "original_text": raw}, raw_text=raw)

        # 4. Spotify-context follow-up: "Now play only music." / "Only Music." / "Play <playlist>."
        if re.search(r"\b(?:on|in)\s+youtube\b", low):
            return None
        if re.search(r"\b(?:vlc|mpv|potplayer|windows\s+media\s+player|wmp)\b", low):
            return None
        is_play_fu = re.match(r"^play\s+(.+)$", raw_no_now, re.I)
        is_only_fu = re.match(r"^(only\s+.+)$", raw_no_now, re.I)
        is_bare_clarify_fu = (
            active_task is not None
            and active_task.active_app == "spotify"
            and bool(active_task.pending_clarification)
            and len(raw_no_now.split()) <= 4
            and not re.match(r"^(?:open|close|volume|brightness|lock|exit|sleep|search|google|youtube)\b", low)
        )
        if is_play_fu or is_only_fu or is_bare_clarify_fu:
            query = (is_play_fu.group(1) if is_play_fu else (is_only_fu.group(1) if is_only_fu else raw_no_now)).strip(" .!?,।\"'")
            if query and query.lower() not in {"video", "my video", "the video", "this video", "movie", "my movie", "the movie"}:
                if active_task is not None and active_task.active_app == "spotify":
                    return Intent(
                        "app_action",
                        target=query,
                        args={"app": "spotify", "verb": "click", "postcondition": "playback_started", "is_playlist": True, "explicit_app": "spotify"},
                        raw_text=raw,
                    )
                if policy.needs_fresh_screen:
                    snap = self._observe_screen(allow_ocr=False)
                    if not snap.sensitive and snap.app_identity == "spotify":
                        return Intent(
                            "app_action",
                            target=query,
                            args={"app": "spotify", "verb": "click", "postcondition": "playback_started", "is_playlist": True, "explicit_app": "spotify"},
                            raw_text=raw,
                        )
        return None

    def _read_live_watcher_context(
        self,
        *,
        fg_title: str = "",
        fg_proc: str = "",
        max_age_s: float = 6.0,
    ) -> tuple[bool, bool, str]:
        """Return (sensitive_blocked, has_text, fenced_snippet) from shared LiveVisionDaemon."""
        try:
            from .audit import fence_untrusted_text
            from .live_watcher import get_shared_watcher
            from .visual_target import is_sensitive_window

            if (fg_title or fg_proc) and is_sensitive_window(fg_title, process_name=fg_proc):
                return True, False, ""
            sw = get_shared_watcher()
            if sw is None or not sw.is_running or sw.is_paused:
                return False, False, ""
            wsnap = sw.get_latest_context(max_age_s=max_age_s)
            if not wsnap.get("ok"):
                return False, False, ""
            ev = wsnap.get("event")
            if not isinstance(ev, dict):
                return False, False, ""
            w_title = str(ev.get("title") or "").strip()
            w_proc = str(ev.get("proc") or "").strip()
            w_src = str(ev.get("source") or "cache").strip()
            w_plain = str(ev.get("plain_text") or "").strip()
            if w_src == "blocked_sensitive" or (
                (w_title or w_proc) and is_sensitive_window(w_title, process_name=w_proc)
            ):
                if (
                    not fg_title
                    or w_title.lower() == fg_title.lower()
                    or (fg_proc and w_proc.lower() == fg_proc.lower())
                ):
                    return True, False, ""
                return False, False, ""
            if fg_title and w_title:
                ft, wt = fg_title.lower(), w_title.lower()
                if wt != ft and wt not in ft and ft not in wt:
                    return False, False, ""
            if not w_plain:
                return False, False, ""
            return False, True, fence_untrusted_text(f"LIVE_WATCH_{w_src.upper()}", w_plain, max_chars=900)
        except Exception:
            return False, False, ""

    def _has_active_job_context(self) -> bool:
        try:
            from .job_assistant import load_active_job_context

            return bool(load_active_job_context())
        except Exception:
            return False

    def _load_stale_job_context(self) -> dict[str, Any]:
        try:
            from .job_assistant import load_stale_job_context

            return dict(load_stale_job_context() or {})
        except Exception:
            return {}

    def _build_llm_context(self, query: str = "") -> str:
        parts: list[str] = []
        if self._screen_resolver is not None:
            try:
                snap = self._observe_screen(allow_ocr=needs_screen_ocr_context(query))
                if snap.hwnd > 0 or snap.sensitive:
                    parts.append(snap.to_prompt_summary(max_chars=950))
                if not snap.sensitive and (
                    snap.capture_state in {"unavailable", "idle"} or not str(getattr(snap, "ocr_text", "") or "").strip()
                ):
                    w_sens, w_has, w_fenced = self._read_live_watcher_context(
                        fg_title=str(getattr(snap, "title", "") or ""),
                        fg_proc=str(getattr(snap, "process_name", "") or ""),
                    )
                    if w_sens:
                        parts.append("Active window: [sensitive window redacted]")
                    elif w_has and w_fenced:
                        parts.append(w_fenced)
            except Exception:
                pass
        else:
            fg_is_sensitive = False
            fg_title = ""
            fg_proc = ""
            live_watch_has_text = False
            try:
                from .screen_context import _get_foreground_process_name
                from .visual_target import is_sensitive_window

                fg_proc = _get_foreground_process_name()
                q_low = (query or "").lower()
                is_local_ss_q = any(
                    tok in q_low
                    for tok in ("screenshot", "screen shot", "screen sot", "skreem sot", "स्क्रीनशॉट", "स्क्रीन शॉट", "स्क्रीनशॉप", "स्क्रीम सोट", "स्क्रीम शॉट", "स्क्रीन सोट", "स्क्रीन सॉट")
                )
                has_task = bool(getattr(self, "context", None) is not None and self.context.get_active_task() is not None)
                use_uia = (not is_local_ss_q) and needs_screen_uia_context(query, has_active_task=has_task)
                fg_title, labels = get_screen_context(max_labels=12, timeout_s=0.9) if use_uia else (get_foreground_title(), [])
                if (fg_title or fg_proc) and is_sensitive_window(fg_title, process_name=fg_proc):
                    fg_is_sensitive = True
                    parts.append("Active window: [sensitive window redacted]")
                else:
                    if fg_title:
                        parts.append(f"Active window: {fg_title[:70]}")
                    if labels:
                        parts.append("Visible controls: " + ", ".join(labels[:10]))
                    w_sens, w_has, w_fenced = self._read_live_watcher_context(fg_title=fg_title, fg_proc=fg_proc)
                    if w_sens:
                        fg_is_sensitive = True
                        parts.append("Active window: [sensitive window redacted]")
                    elif w_has and w_fenced:
                        live_watch_has_text = True
                        parts.append(w_fenced)
            except Exception:
                pass
            if needs_screen_ocr_context(query) and not fg_is_sensitive and not live_watch_has_text:
                try:
                    from .screen_context import _get_foreground_process_name
                    from .visual_target import is_sensitive_window

                    _t, ocr_txt = read_screen_text(max_chars=900, timeout_s=1.8)
                    _proc = _get_foreground_process_name() or fg_proc
                    if (_t or _proc) and is_sensitive_window(_t, process_name=_proc):
                        fg_is_sensitive = True
                    elif ocr_txt:
                        from .audit import fence_untrusted_text

                        parts.append(fence_untrusted_text("SCREEN_OCR", ocr_txt, max_chars=900))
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
        try:
            ctx_sum = self.context_mgr.format_prompt_summary()
            if ctx_sum:
                parts.append(ctx_sum)
        except Exception:
            pass
        try:
            from .job_assistant import load_active_job_context

            jctx = load_active_job_context()
            if jctx:
                parts.append(
                    f"Active job workflow: id={jctx.get('workflow_id') or '-'}, "
                    f"platform={jctx.get('active_platform') or 'linkedin'}, "
                    f"role={jctx.get('role') or ''}, location={jctx.get('location') or ''}, "
                    f"state={jctx.get('workflow_state') or ''}, "
                    f"shortlisted={len(jctx.get('shortlisted_listings') or jctx.get('listings') or [])}"
                )
        except Exception:
            pass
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

    def route(self, text: str, *, _macro_depth: int = 0, _skip_early_fu: bool = False) -> list[Intent]:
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

        mode_cmd = _match_autonomy_mode(text)
        if mode_cmd is not None:
            return [mode_cmd]

        # Single resolve_followup() call per route() invocation; cached and reused below.
        cached_fu = None if _skip_early_fu else self.context_mgr.resolve_followup(text, app_index=self.app_index)
        if cached_fu is not None and cached_fu[0].kind in {"browser_window_action", "ide_relay", "ask_user"}:
            return cached_fu

        active_app = self.last_app if getattr(self, "_last_app_fresh", False) else ""
        instant_hits = match_instant_grammar(text, app_index=self.app_index, active_app=active_app)
        if instant_hits is not None:
            self.last_resolve_ms = 0.0
            return instant_hits

        self.last_resolve_ms = 0.0
        self.last_observation_policy = classify_observation_policy(
            text,
            has_active_task=self.context.get_active_task() is not None,
            has_pending_clarify=self.context.pending_clarify is not None,
        )

        sp_it = _match_spotify_song(text, reply_lang=self.last_reply_lang, app_index=self.app_index)
        if sp_it is not None:
            if sp_it.kind == "ask_user" and sp_it.args.get("slot") == "spotify_song":
                self.context.set_active_task(
                    task_id=f"spotify-{len(self._history)}",
                    previous_request=sp_it.raw_text or "play on spotify",
                    resolved_intent="spotify_play",
                    active_app="spotify",
                    pending_clarification=sp_it.target,
                    ttl_s=120.0,
                )
            return [sp_it]

        if self.last_observation_policy.category in {ObservationCategory.FOLLOW_UP, ObservationCategory.SCREEN_DEPENDENT}:
            fu_it = self._resolve_follow_up_or_screen_intent(text, self.last_observation_policy)
            if fu_it is not None:
                return [fu_it]

        mem_it = _match_memory_intent(text, self.memory)
        if mem_it is not None:
            return [mem_it]

        # Dual side-by-side browser search: "Ek side Chrome kholo, ek side Brave; Chrome me X search karo, Brave me Y search karo"
        _raw_l = " ".join((text or "").split()).lower()
        if ("ek side" in _raw_l or "left" in _raw_l) and ("chrome" in _raw_l and "brave" in _raw_l) and "search" in _raw_l:
            from urllib.parse import quote_plus as _qp

            m_c = re.search(r"\bchrome\s+(?:mein|me|par|pe)\s+(.+?)\s+search(?:\s+karo|\s+kar\s+do)?(?=\s*(?:,|;|$))", text, re.I)
            m_b = re.search(r"\bbrave\s+(?:mein|me|par|pe)\s+(.+?)\s+search(?:\s+karo|\s+kar\s+do)?(?=\s*(?:,|;|$))", text, re.I)
            if m_c and m_b:
                cq, bq = m_c.group(1).strip(), m_b.group(1).strip()
                c_side = "right" if re.search(r"right\s+chrome|chrome\s+(?:on\s+)?right", _raw_l) else "left"
                b_side = "left" if c_side == "right" else "right"
                return [
                    Intent(
                        "dual_browser_search",
                        target="chrome+brave",
                        args={
                            "tasks": [
                                {"browser": "chrome", "side": c_side, "query": cq, "url": f"https://www.google.com/search?q={_qp(cq)}"},
                                {"browser": "brave", "side": b_side, "query": bq, "url": f"https://www.google.com/search?q={_qp(bq)}"},
                            ]
                        },
                        raw_text=text,
                    )
                ]

        ag_ctx = bool(
            (self._last_app_fresh and "antigravity" in (self.last_app or "").lower())
            or (
                (self.context_mgr.get_active_task() or {}).get("entities", {}).get("last_app", "").lower().find("antigravity") >= 0
            )
        )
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

        # Check explicit screenshot intents BEFORE screen_qa so "jo screen par dikh raha hai uska screenshot le lo"
        # captures locally instead of being treated as screen_qa("read").
        ss_ai_raw = _match_screenshot_to_ai(text, last_ai_site=self._last_ai_site(), last_app=self.last_app, reply_lang=self.last_reply_lang)
        if ss_ai_raw is not None:
            if ss_ai_raw.args.get("reuse_last"):
                _cm_t = self.context_mgr.get_active_task() if getattr(self, "context_mgr", None) is not None else None
                _cm_ents = _cm_t.get("entities") if isinstance(_cm_t, dict) else getattr(_cm_t, "entities", None)
                _ls = str((_cm_ents or {}).get("last_screenshot") or "")
                if _ls:
                    ss_ai_raw.args["last_screenshot"] = _ls
            return [ss_ai_raw]

        ss_local_raw = _match_local_screenshot(text, reply_lang=self.last_reply_lang)
        if ss_local_raw is not None:
            return [ss_local_raw]

        # Match conversational screen-message & reply-draft requests on RAW text so Devanagari stays intact.
        sq_raw = _match_screen_qa(text)
        if sq_raw is not None:
            return [sq_raw]

        # Keep "take screenshot and send" intact before compound-splitting on " and ".
        ss_clar_raw = _match_clarify_slot(normalize_spoken(text, romanize_unknown=True), reply_lang=self.last_reply_lang)
        if ss_clar_raw is not None and ss_clar_raw.args.get("slot") in {"screenshot_dest", "website"}:
            return [ss_clar_raw]

        mb_raw = self._match_multi_browser_compound(text)
        if mb_raw is not None:
            return mb_raw

        sbs_raw = self._match_side_by_side_snap(text)
        if sbs_raw is not None:
            return sbs_raw

        gj_pre = _match_greeting_or_job_portal(text, reply_lang=self.last_reply_lang)
        if gj_pre is not None and len(gj_pre) == 1 and gj_pre[0].kind == "answer":
            return gj_pre

        if is_unclear_transcript(text):
            return []
        cleaned = normalize_spoken(text)
        if not cleaned or is_unclear_transcript(cleaned):
            return []
        ctrl_prio = _match_compound_control_priority(self._split_compound(cleaned), cleaned)
        if ctrl_prio is not None:
            return ctrl_prio
        # Keep Hinglish browser-media resume phrases ('chrome open kar ke usse play kar do')
        # from being split at 'kar ke' into a stray LLM google_search call.
        lmc_pre = _match_local_media_control(cleaned)
        if lmc_pre is not None and lmc_pre.args.get("player") in {"chrome", "edge", "brave", "browser"}:
            return [lmc_pre]
        rw_pre = _match_resume_work(text)
        if rw_pre is not None:
            return [rw_pre]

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

        # Deterministic honesty guard (must precede job_search AND 'auto ...' goal_task prefix!).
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

        has_job_ctx = self._has_active_job_context()
        stale_job_ctx = {} if has_job_ctx else self._load_stale_job_context()
        if has_job_ctx:
            jw_it = _match_job_workflow(cleaned, reply_lang=self.last_reply_lang, has_active_job_context=True)
            if jw_it is not None:
                return jw_it
        if cached_fu is not None:
            return cached_fu
        if not has_job_ctx:
            jw_it = _match_job_workflow(
                cleaned,
                reply_lang=self.last_reply_lang,
                has_active_job_context=False,
                stale_job_context=stale_job_ctx or None,
            )
            if jw_it is not None:
                return jw_it
        parts_jb = self._split_compound(cleaned)
        starts_with_app_open = len(parts_jb) > 1 and bool(
            re.search(
                r"\b(?:kholo|kholu|kolo|khol\s+do|open\s+karo|launch\s+karo|start\s+karo)\s*$",
                parts_jb[0].strip(),
                re.I,
            )
            or re.search(
                r"\b(?:open\s+karo|kholo)\s+(?:linkedin|naukri|indeed|chrome|brave|edge|firefox)\s*$",
                parts_jb[0].strip(),
                re.I,
            )
        )
        if (
            not starts_with_app_open
            and re.search(r"\b(?:linkedin|naukri|indeed)\b", cleaned, re.I)
            and not re.match(r"^(?:open|close|launch|start|quit)\b", cleaned, re.I)
        ):
            jb_direct = _match_job_search(cleaned)
            if jb_direct is not None and jb_direct.kind in {"job_search", "ask_user"}:
                return [jb_direct]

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
                if not sub:
                    sub_jw = _match_job_workflow(
                        part,
                        reply_lang=self.last_reply_lang,
                        has_active_job_context=has_job_ctx,
                        stale_job_context=stale_job_ctx or None,
                    )
                    if sub_jw is not None:
                        sub = sub_jw
                if not sub or any(i.kind == "vision_task" for i in sub):
                    if len(parts) == 2:
                        folder_chain = self._resolve_folder_chain(parts[0], parts[1], raw_text=cleaned)
                        if folder_chain:
                            return folder_chain
                    if sub_lists:
                        tail = ", ".join(parts[idx:])
                        if _ORDINAL_CLICK_GOAL_RE.search(tail) or re.search(r"\b(?:click|scroll)\b", tail, re.I):
                            return self._build_hybrid_prefix_goal(parts, cleaned)
                        # Preserve read-only screen_qa + trailing clarify-slot (e.g. "see my screen and then open folder").
                        if idx == len(parts) - 1 and all(
                            i.kind == "screen_qa" for prev in sub_lists for i in prev
                        ):
                            tail_cl = _match_clarify_slot(part, reply_lang=self.last_reply_lang)
                            if tail_cl is not None and tail_cl.args.get("slot") == "folder":
                                out_ro = [i for prev in sub_lists for i in prev]
                                out_ro.append(tail_cl)
                                return out_ro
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
            # Propagate explicit browser & job portal from an earlier open_url clause into a default-platforms job_search clause.
            _portal_ctx: list[str] = []
            _browser_ctx = ""
            for _sub in merged:
                for _k, _it in enumerate(_sub):
                    if _it.kind == "open_url":
                        _lbl = str(_it.args.get("label") or "").strip().lower()
                        if _lbl in {"linkedin", "naukri", "indeed"} and _lbl not in _portal_ctx:
                            _portal_ctx.append(_lbl)
                        _br_s = str(_it.args.get("browser") or "").strip().lower()
                        if _br_s and not _browser_ctx:
                            _browser_ctx = "chrome" if "chrome" in _br_s else ("edge" if "edge" in _br_s else ("brave" if "brave" in _br_s else ("firefox" if "firefox" in _br_s else _br_s)))
                    elif _it.kind == "job_workflow" and _portal_ctx and not _it.args.get("platform"):
                        _sub[_k] = Intent(
                            _it.kind,
                            target=_it.target,
                            args={**_it.args, "platform": _portal_ctx[0]},
                            confirm=_it.confirm,
                            raw_text=_it.raw_text,
                        )
                    elif _it.kind == "job_search" and (_portal_ctx or _browser_ctx):
                        _plats = [str(p).lower() for p in (_it.args.get("platforms") or [])]
                        _raw_l = str(_it.raw_text or "").lower()
                        _new_args = dict(_it.args)
                        if _portal_ctx and set(_plats) == {"linkedin", "naukri", "indeed"} and not any(
                            p in _raw_l for p in ("linkedin", "naukri", "indeed")
                        ):
                            _new_args["platforms"] = list(_portal_ctx)
                        if _browser_ctx and not _new_args.get("browser"):
                            _new_args["browser"] = _browser_ctx
                        if isinstance(_new_args.get("job_intent"), dict):
                            _ji = dict(_new_args["job_intent"])
                            _ji["platforms"] = list(_new_args.get("platforms") or _ji.get("platforms") or [])
                            _ji["browser"] = str(_new_args.get("browser") or _ji.get("browser") or "")
                            _new_args["job_intent"] = _ji
                        _sub[_k] = Intent(
                            _it.kind,
                            target=_it.target,
                            args=_new_args,
                            confirm=_it.confirm,
                            raw_text=_it.raw_text,
                        )
            intents: list[Intent] = []
            for idx, sub in enumerate(merged):
                intents.extend(sub)
                if idx < len(merged) - 1 and any(i.kind in {"open_app", "open_url", "open_folder"} for i in sub):
                    intents.append(Intent("wait_ms", args={"ms": 1100}, raw_text=cleaned))
            return intents

        single_out = self._route_single(cleaned)
        return [
            Intent(it.kind, target=it.target, args=it.args, confirm=it.confirm, raw_text=text)
            if it.raw_text == cleaned
            else it
            for it in single_out
        ]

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

    def _normalize_browser_clause(self, text: str) -> str:
        """Scoped normalization for browser/site clauses without altering global text."""
        raw_s = " ".join((text or "").replace("’", "'").split()).strip(" .!?,।")
        s = normalize_spoken(raw_s, romanize_unknown=True)
        # Whisper sometimes splits Hindi 'खोलो' into 'को लो' / 'ko lo' or English 'colo' in browser commands.
        s = re.sub(r"\b(?:ko\s+lo|kholu)\b", "kholo", s, flags=re.I)
        s = re.sub(r"\bcolo\b(?=\s+(?:chrome|brave|edge|firefox|google|microsoft|browser)\b)", "kholo", s, flags=re.I)
        s = re.sub(r"^(?:tum|aap|you)\s+", "", s, flags=re.I).strip()
        s = re.sub(r"\s+(?:mein|me|in|par|pe)\s+(?:tum|aap|you)\s+", " mein ", s, flags=re.I)
        # Fold verified phonetic site variants ONLY when browser context is present.
        low = s.lower()
        if re.search(r"\b(?:chrome|brave|edge|firefox|browser)\b", low):
            for ph, canon in sorted(_SITE_PHONETIC_ALIASES.items(), key=lambda kv: len(kv[0]), reverse=True):
                if ph in low:
                    low = re.sub(rf"\b{re.escape(ph)}\b", canon, low)
        return " ".join(low.split()).strip(" .!?,।")

    def _match_side_by_side_snap(self, text: str) -> list[Intent] | None:
        """Snap two explicit apps/browsers left & right ('one side chrome and one side brave', 'chrome and brave side by side')."""
        raw = " ".join((text or "").replace("’", "'").split()).strip(" .!?,।")
        if not raw:
            return None
        s = normalize_spoken(raw, romanize_unknown=True)
        low = re.sub(r"\s+", " ", s.lower()).strip(" .!?,।")
        m = (
            re.match(
                r"^(?:(?:this\s+is|put|snap|keep|tile|open|place)\s+)?(?:one\s+side|ek\s+side|ek\s+site|left\s+side)\s+([a-z0-9 ]{2,28}?)\s+(?:and|aur|,)\s+(?:one\s+side|other\s+side|dusri\s+side|ek\s+side|ek\s+site|right\s+side)\s+([a-z0-9 ]{2,28}?)(?:\s+(?:kholo|rakho|open\s+karo|karo))?$",
                low,
            )
            or re.match(
                r"^(?:(?:put|snap|tile|arrange|keep|open)\s+)?([a-z0-9 ]{2,28}?)\s+(?:and|aur)\s+([a-z0-9 ]{2,28}?)\s+(?:ko\s+)?side[\s-]+by[\s-]+side(?:\s+(?:kholo|rakho|snap\s+karo|karo))?$",
                low,
            )
        )
        if not m:
            return None
        c1, c2 = m.group(1).strip(), m.group(2).strip()
        a1 = self.app_index.resolve_app(c1)
        a2 = self.app_index.resolve_app(c2)
        if a1 is None or a2 is None or a1.name.lower() == a2.name.lower():
            return None
        return [
            Intent("open_app", target=a1.name, args={"launch_target": a1.launch_target, "source": a1.source}, raw_text=raw),
            Intent("wait_ms", args={"ms": 300}, raw_text=raw),
            Intent("hotkey", target="cmd+left", args={"side": "left"}, raw_text=raw),
            Intent("wait_ms", args={"ms": 250}, raw_text=raw),
            Intent("open_app", target=a2.name, args={"launch_target": a2.launch_target, "source": a2.source}, raw_text=raw),
            Intent("wait_ms", args={"ms": 300}, raw_text=raw),
            Intent("hotkey", target="cmd+right", args={"side": "right"}, raw_text=raw),
        ]

    def _match_multi_browser_compound(self, text: str) -> list[Intent] | None:
        """Split compound multi-browser utterances preserving each clause's exact site-to-browser binding.

        If one clause has an unknown/ambiguous website and another is clear, preserves the clear
        browser intent (`allow_pre_clarify=True`) and emits `ask_user` only for the ambiguous target.
        """
        raw = " ".join((text or "").replace("’", "'").split()).strip(" .!?,।")
        if not raw:
            return None
        norm = normalize_spoken(raw, romanize_unknown=True)
        parts = self._split_compound(norm)
        if len(parts) < 2:
            return None
        matched_clauses: list[Intent] = []
        valid_urls: list[Intent] = []
        clarifies: list[Intent] = []
        for part in parts:
            it = self._match_open_site_in_browser(part, allow_unknown_site=True)
            if it is None:
                return None
            matched_clauses.append(it)
            if it.kind == "open_url":
                valid_urls.append(it)
            elif it.kind == "ask_user":
                clarifies.append(it)
        if len(matched_clauses) < 2:
            return None
        if clarifies and valid_urls:
            out: list[Intent] = []
            for idx, v in enumerate(valid_urls):
                out.append(Intent(v.kind, target=v.target, args={**v.args, "allow_pre_clarify": True}, confirm=v.confirm, raw_text=v.raw_text))
                if idx < len(valid_urls) - 1:
                    out.append(Intent("wait_ms", args={"ms": 600}, raw_text=raw))
            out.append(clarifies[0])
            return out
        if clarifies:
            return [clarifies[0]]
        out_all: list[Intent] = []
        for idx, v in enumerate(valid_urls):
            out_all.append(v)
            if idx < len(valid_urls) - 1:
                out_all.append(Intent("wait_ms", args={"ms": 600}, raw_text=raw))
        return out_all

    def _match_open_site_in_browser(self, text: str, *, allow_unknown_site: bool = False) -> Intent | None:
        from .app_index import WEBSITE_SHORTCUTS

        raw_s = " ".join((text or "").replace("’", "'").split()).strip(" .!?,।")
        low = self._normalize_browser_clause(raw_s)
        if not low:
            return None
        site_map: dict[str, tuple[str, str]] = {
            k: (v, k.title()) for k, v in WEBSITE_SHORTCUTS.items()
        }
        site_map.update(_SITE_IN_BROWSER_URLS)
        sites_alt = "|".join(re.escape(k) for k in sorted(site_map.keys(), key=len, reverse=True))
        browsers_alt = "|".join(sorted(_BROWSER_ALIASES.keys(), key=len, reverse=True))

        # Ambiguous generic "open linkedin in browser" when multiple browsers are installed.
        m_amb = re.match(rf"^(?:open|launch|go\s+to)\s+({sites_alt})\s+(?:in|on|with)\s+(?:a\s+|the\s+)?browser$", low)
        if m_amb:
            installed = [disp for disp, q in (("Chrome", "google chrome"), ("Edge", "microsoft edge"), ("Brave", "brave"), ("Firefox", "firefox")) if self.app_index.resolve_browser_exe(q)]
            if len(installed) >= 2:
                s_lbl = site_map[m_amb.group(1)][1]
                return Intent(
                    "ask_user",
                    target=f"Which browser should I open {s_lbl} in — {', '.join(installed)}?",
                    args={"slot": "browser", "original_text": f"open {m_amb.group(1)}", "resolved_target": s_lbl, "missing_slots": ["browser"]},
                    raw_text=raw_s,
                )

        prof_clause = r"(?:\s+([a-z0-9 _'-]{1,28}?)\s+profile\s+(?:mein|me|in|par|pe))?"
        m_prof = re.match(
            rf"^({browsers_alt})(?:\s+browser)?\s+(?:mein|me|in|par|pe){prof_clause}\s+({sites_alt})\s+(?:kholo|khol\s+do|open(?:\s+karo|\s+kar\s+do)?)$",
            low,
        )
        if m_prof:
            br_k, prof_raw, site_k = m_prof.group(1), (m_prof.group(2) or "").strip(), m_prof.group(3)
            url, label = site_map[site_k]
            b_disp, b_query = _BROWSER_ALIASES[br_k]
            b_exe = self.app_index.resolve_browser_exe(b_query)
            args_p: dict[str, Any] = {"label": label, "browser": b_disp}
            if b_exe:
                args_p["browser_exe"] = b_exe
            if prof_raw:
                prof_hit = self.app_index.resolve_browser_profile(b_query, prof_raw)
                if prof_hit is not None:
                    args_p["profile_dir"], args_p["profile_name"] = prof_hit
                else:
                    args_p["profile_query"] = prof_raw
            return Intent("open_url", target=url, args=args_p, raw_text=raw_s)

        m_prep = (
            re.match(rf"^(?:open|launch|go\s+to)\s+({sites_alt})\s+(?:in|on|with)\s+({browsers_alt})(?:\s+browser)?$", low)
            or re.match(rf"^({browsers_alt})(?:\s+browser)?\s+(?:mein|me|in|par|pe)\s+(?:open(?:\s+karo|\s+kar\s+do)?|kholo|khol\s+do)\s+({sites_alt})$", low)
            or re.match(rf"^({browsers_alt})(?:\s+browser)?\s+(?:mein|me|in|par|pe)\s+({sites_alt})\s+(?:kholo|khol\s+do|open(?:\s+karo|\s+kar\s+do)?)$", low)
            or re.match(rf"^({sites_alt})\s+(?:ko\s+)?({browsers_alt})(?:\s+browser)?\s+(?:mein|me|in|par|pe)\s+(?:kholo|khol\s+do|open(?:\s+karo|\s+kar\s+do)?)$", low)
            or re.match(rf"^({sites_alt})\s+(?:kholo|khol\s+do|open(?:\s+karo)?)\s+({browsers_alt})(?:\s+browser)?\s+(?:mein|me|par|pe)$", low)
        )
        m = m_prep or re.match(rf"^(?:open|launch)\s+(?:in\s+)?({sites_alt})\s+({browsers_alt})(?:\s+browser)?(?:\s+(?:karo|kholo))?$", low)
        if not m:
            # Explicit unknown website in explicit browser -> preserve browser & ask for spelling/URL/search term.
            m_unk = (
                re.match(rf"^(?:open|launch|go\s+to)\s+([a-z0-9][a-z0-9 .'-]{{1,40}}?)\s+(?:in|on|with)\s+({browsers_alt})(?:\s+browser)?$", low)
                or re.match(rf"^({browsers_alt})(?:\s+browser)?\s+(?:mein|me|in|par|pe)\s+([a-z0-9][a-z0-9 .'-]{{1,40}}?)\s+(?:kholo|khol\s+do|open(?:\s+karo)?)$", low)
                or re.match(rf"^([a-z0-9][a-z0-9 .'-]{{1,40}}?)\s+(?:kholo|khol\s+do|open(?:\s+karo)?)\s+({browsers_alt})(?:\s+browser)?\s+(?:mein|me|par|pe)$", low)
            )
            if m_unk and (allow_unknown_site or m_unk.group(1) not in _BROWSER_ALIASES or m_unk.group(2) in _BROWSER_ALIASES):
                u1, u2 = m_unk.group(1).strip(), m_unk.group(2).strip()
                if u1 in _BROWSER_ALIASES:
                    br_k, site_raw = u1, u2
                else:
                    site_raw, br_k = u1, u2
                if site_raw in {"website", "site", "a website", "a site", "some website", "any website", "koi website", "ek website", "webpage", "url"}:
                    b_disp, _ = _BROWSER_ALIASES[br_k]
                    return Intent(
                        "ask_user",
                        target=f"Which website should I open in {b_disp}?",
                        args={"slot": "website", "original_text": raw_s, "resolved_application": b_disp, "missing_slots": ["website"]},
                        raw_text=raw_s,
                    )
                if re.match(r"^(?:https?://)?[a-z0-9.-]+\.[a-z]{2,}(?:/.*)?$", site_raw):
                    url = site_raw if site_raw.startswith(("http://", "https://")) else f"https://{site_raw}"
                    b_disp, b_query = _BROWSER_ALIASES[br_k]
                    b_exe = self.app_index.resolve_browser_exe(b_query)
                    args_u: dict[str, Any] = {"label": site_raw, "browser": b_disp}
                    if b_exe:
                        args_u["browser_exe"] = b_exe
                    return Intent("open_url", target=url, args=args_u, raw_text=raw_s)
                if site_raw not in _BROWSER_ALIASES and not re.search(r"\b(?:tab|window|history|bookmarks|downloads|settings|incognito)\b", site_raw):
                    b_disp, _ = _BROWSER_ALIASES[br_k]
                    return Intent(
                        "ask_user",
                        target=f"I didn't recognize '{site_raw}' for {b_disp} — please confirm the spelling, URL, or search term.",
                        args={"slot": "website", "original_text": raw_s, "resolved_application": b_disp, "missing_slots": ["website"]},
                        raw_text=raw_s,
                    )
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
        return Intent("open_url", target=url, args=args, raw_text=raw_s)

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
        # Keep Hinglish browser-media resume phrases ('chrome open kar ke usse play kar do')
        # from being split at 'kar ke' into a stray LLM google_search call.
        lmc_pre = _match_local_media_control(cleaned)
        if lmc_pre is not None and lmc_pre.args.get("player") in {"chrome", "edge", "brave", "browser"}:
            return [lmc_pre]
        rw_pre = _match_resume_work(text)
        if rw_pre is not None:
            return [rw_pre]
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
        jw_fast = _match_job_workflow(cleaned, reply_lang=self.last_reply_lang, has_active_job_context=self._has_active_job_context())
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

        mode_cmd = _match_autonomy_mode(text)
        if mode_cmd is not None:
            return [mode_cmd]
        # Single resolve_followup() call per route_with_llm() invocation; cached and reused below.
        cached_fu_llm = self.context_mgr.resolve_followup(text, app_index=self.app_index)
        if cached_fu_llm is not None and cached_fu_llm[0].kind in {"browser_window_action", "ide_relay", "ask_user"}:
            return cached_fu_llm

        active_app = self.last_app if getattr(self, "_last_app_fresh", False) else ""
        instant_hits = match_instant_grammar(text, app_index=self.app_index, active_app=active_app)
        if instant_hits is not None:
            self.last_resolve_ms = 0.0
            return instant_hits
        if is_unclear_transcript(text):
            return []
        cleaned = normalize_spoken(text)
        if not cleaned or is_unclear_transcript(cleaned):
            return []
        norm_rom = normalize_spoken(text, romanize_unknown=True)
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
        self.last_resolve_ms = 0.0
        self.last_observation_policy = classify_observation_policy(
            text,
            has_active_task=self.context.get_active_task() is not None,
            has_pending_clarify=self.context.pending_clarify is not None,
        )

        sp_it = _match_spotify_song(text, reply_lang=self.last_reply_lang, app_index=self.app_index)
        if sp_it is not None:
            if sp_it.kind == "ask_user" and sp_it.args.get("slot") == "spotify_song":
                self.context.set_active_task(
                    task_id=f"spotify-{len(self._history)}",
                    previous_request=sp_it.raw_text or "play on spotify",
                    resolved_intent="spotify_play",
                    active_app="spotify",
                    pending_clarification=sp_it.target,
                    ttl_s=120.0,
                )
            return [sp_it]

        if self.last_observation_policy.category in {ObservationCategory.FOLLOW_UP, ObservationCategory.SCREEN_DEPENDENT}:
            fu_it = self._resolve_follow_up_or_screen_intent(text, self.last_observation_policy)
            if fu_it is not None:
                return [fu_it]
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
        ss_ai_it = _match_screenshot_to_ai(text, last_ai_site=self._last_ai_site(), last_app=self.last_app, reply_lang=self.last_reply_lang)
        if ss_ai_it is not None:
            if ss_ai_it.args.get("reuse_last"):
                _cm_t = self.context_mgr.get_active_task() if getattr(self, "context_mgr", None) is not None else None
                _cm_ents = _cm_t.get("entities") if isinstance(_cm_t, dict) else getattr(_cm_t, "entities", None)
                _ls = str((_cm_ents or {}).get("last_screenshot") or "")
                if _ls:
                    ss_ai_it.args["last_screenshot"] = _ls
            return [ss_ai_it]
        ss_local_it = _match_local_screenshot(text, reply_lang=self.last_reply_lang)
        if ss_local_it is not None:
            return [ss_local_it]
        sq_raw = _match_screen_qa(text)
        if sq_raw is not None:
            return [sq_raw]
        ss_clar_it = _match_clarify_slot(norm_rom, reply_lang=self.last_reply_lang)
        if ss_clar_it is not None and ss_clar_it.args.get("slot") in {"screenshot_dest", "website"}:
            return [ss_clar_it]
        mb_llm_it = self._match_multi_browser_compound(text)
        if mb_llm_it is not None:
            return mb_llm_it
        sbs_llm_it = self._match_side_by_side_snap(text)
        if sbs_llm_it is not None:
            return sbs_llm_it
        # Compound read-only screen check + bare "open folder" clarify (avoid 4 wasted LLM calls).
        parts_sc = self._split_compound(cleaned)
        if len(parts_sc) == 2:
            sc_p0 = _match_screen_qa(parts_sc[0])
            cl_p1 = _match_clarify_slot(parts_sc[1], reply_lang=self.last_reply_lang)
            if sc_p0 is not None and cl_p1 is not None and cl_p1.args.get("slot") == "folder":
                return [sc_p0, cl_p1]
        sb_llm_it = self._match_open_site_in_browser(text)
        if sb_llm_it is not None:
            return [sb_llm_it]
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
        has_job_ctx_llm = self._has_active_job_context()
        stale_job_ctx_llm = {} if has_job_ctx_llm else self._load_stale_job_context()
        if has_job_ctx_llm:
            jw_it = _match_job_workflow(cleaned, reply_lang=self.last_reply_lang, has_active_job_context=True)
            if jw_it is not None:
                return jw_it
        if cached_fu_llm is not None:
            return cached_fu_llm
        if not has_job_ctx_llm:
            jw_it = _match_job_workflow(
                cleaned,
                reply_lang=self.last_reply_lang,
                has_active_job_context=False,
                stale_job_context=stale_job_ctx_llm or None,
            )
            if jw_it is not None:
                return jw_it
        _parts_llm_jb = self._split_compound(cleaned)
        _starts_app_open_llm = len(_parts_llm_jb) > 1 and bool(
            re.search(
                r"\b(?:kholo|kholu|kolo|khol\s+do|open\s+karo|launch\s+karo|start\s+karo)\s*$",
                _parts_llm_jb[0].strip(),
                re.I,
            )
        )
        if _starts_app_open_llm and re.search(r"\b(?:jobs?|roles?|vacanc(?:y|ies)|openings?|internships?)\b", cleaned, re.I):
            comp_jb = self.route(cleaned, _skip_early_fu=True)
            if comp_jb and any(i.kind == "job_search" for i in comp_jb):
                return comp_jb
        jb_it = (
            _match_job_search(cleaned)
            if (len(_parts_llm_jb) == 1 and not _starts_app_open_llm)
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

        fg_title_hint = ""
        try:
            from .screen_find import get_foreground_title

            fg_title_hint = get_foreground_title()
        except Exception:
            fg_title_hint = ""
        clip_it = _match_clipped_fragment(text, active_title=fg_title_hint, reply_lang=self.last_reply_lang)
        if clip_it is not None:
            return [clip_it]

        raw_clean = " ".join((text or "").replace("’", "'").split()).strip(" .,!?;:")
        raw_clean = _POLITE_PREFIX.sub("", raw_clean).strip()
        raw_clean = _TRAILING_PLEASE.sub("", raw_clean).strip(" .,!?;:")
        # Phase 12.2 / 3.1 Wave 3: consult CognitiveCore strictly on ambiguous/unmatched turns
        # with the cached production 146-skill registry (0 ms fast-paths already returned above).
        try:
            from .cognitive import CognitiveMode, get_shared_core, resolve_cognitive_mode

            _cog_mode = resolve_cognitive_mode()
            if _cog_mode != CognitiveMode.OFF:
                _cog_reg = getattr(self, "_cog_registry", None)
                if _cog_reg is None:
                    from .skill_registry import build_default_registry

                    _cog_reg = build_default_registry()
                    self._cog_registry = _cog_reg
                _cog_core = get_shared_core(memory=self.memory, registry=_cog_reg)
                _cog_res = _cog_core.process_request(
                    raw_clean or cleaned,
                    allow_model=False,
                    router_action="none",
                    router_disagreement="router_unmatched_ambiguous",
                )
                _cog_dec = _cog_res.get("decision")
                if _cog_mode == CognitiveMode.ON and _cog_dec is not None and _cog_dec.needs_clarification and _cog_dec.clarification_question:
                    return [Intent("ask_user", target=_cog_dec.clarification_question, args={"slot": "detail", "original_text": raw_clean or cleaned}, raw_text=text)]
        except Exception:
            pass
        llm_text = redact_spoken_secrets(raw_clean if (_DEVANAGARI_WORD_RE.search(text or "") and raw_clean) else cleaned)
        ctx = self._build_llm_context(llm_text)
        reply_lang = self.last_reply_lang
        system_msg = self._llm_system_prompt(reply_lang=reply_lang)
        prompt = f"{ctx}\nReply language: {reply_lang}\nUser request: {llm_text}" if ctx else f"Reply language: {reply_lang}\nUser request: {llm_text}"
        def _ollama_cb() -> dict | None:
            res = self._ollama_classify(prompt, llm_url=llm_url, model=model, reply_lang=reply_lang)
            _ollama_cb.last_error = str(getattr(self, "_last_ollama_error", "") or "")  # type: ignore[attr-defined]
            return res

        _ollama_cb.last_error = ""  # type: ignore[attr-defined]
        picked, _used = self.brain.ask_json(
            prompt,
            system=system_msg,
            max_tokens=700,
            timeout_s=6.0,
            ollama_fn=_ollama_cb,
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
            "type_text, send_message, screen_qa, take_screenshot, screenshot_to_ai, ide_inspect, ide_relay, clipboard_ai, find_file, system_info, memory, goal_task, mcp_call, answer, ask_user, lock, none. "
            "Use take_screenshot (params={\"destination\":\"local\"}) whenever the user wants to capture/save the current screen locally without sending/sharing. "
            "Use ask_user (params={\"question\":\"<1 short clarifying question>\",\"slot\":\"message|screenshot_dest|timer|search|folder|file|detail\"}) whenever a request is missing a required target/detail or is ambiguous — NEVER guess blindly. "
            "Use screenshot_to_ai when the user asks to take a screenshot and send/share it to ChatGPT, Gemini, or Claude (params={\"site\":\"chatgpt|gemini|claude\",\"prompt\":\"\"}); NEVER use send_message for AI websites. "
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
            "Never use google_search for desktop, browser-window, or media-playback commands (e.g., 'open Chrome', 'resume/play/pause movie', 'pehle se play kiya hua'). Prefer media_key, focus_app, or ask_user. "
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
        self._last_ollama_error = ""
        body = json.dumps(
            {
                "model": model,
                "messages": [{"role": "system", "content": system_msg}, {"role": "user", "content": text}],
                "stream": False,
                "think": False,
                "format": "json",
                "keep_alive": "5m",
                "options": {"temperature": 0.1, "num_predict": 450, "num_ctx": 2048},
            }
        ).encode("utf-8")
        req = urllib.request.Request(llm_url, data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=18.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            raw = data.get("message", {}).get("content", "")
            obj = json.loads(raw) if isinstance(raw, str) else raw
            if not isinstance(obj, dict):
                self._last_ollama_error = "invalid JSON output"
                return None
            return obj
        except TimeoutError:
            self._last_ollama_error = "timeout"
            return None
        except json.JSONDecodeError:
            self._last_ollama_error = "invalid JSON output"
            return None
        except Exception as exc:
            self._last_ollama_error = f"unreachable ({type(exc).__name__})"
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

    @staticmethod
    def _is_explicit_web_search_request(raw_text: str) -> bool:
        """Allow LLM-emitted google_search only when user clearly wants web/info search (never desktop/media commands)."""
        low = " ".join((raw_text or "").lower().split()).strip()
        if not low:
            return False
        explicit_search = bool(
            re.search(
                r"\b(?:search|google|look\s+up|lookup|who\s+is|what\s+is|what\s+are|where\s+is|when\s+is|"
                r"how\s+to|meaning\s+of|define|price\s+of|weather|news|dhundho|dhoondho|khojo|kya\s+hai|kaise)\b",
                low,
            )
        )
        desktop_or_media = bool(
            re.search(
                r"\b(?:chrome\s+open|open\s+chrome|khol\s*ke|open\s+kar\s*ke|resume|unpause|pause|pehle\s+se|pale\s+se|"
                r"already\s+play|already\s+open|usse\s+play|use\s+play|isko\s+play|movie\s+pause|video\s+pause|kar\s+do|chalu\s+kar)\b",
                low,
            )
        )
        if desktop_or_media and not re.search(r"\b(?:search|google|dhundho|dhoondho|khojo)\b", low):
            return False
        return explicit_search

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
            if not self._is_explicit_web_search_request(raw_text):
                lang = self.last_reply_lang
                q = (
                    "क्या मैं इसे Google पर सर्च करूँ या किसी खुले हुए ऐप/वीडियो को चलाना है?"
                    if lang == "hi"
                    else (
                        "Kya main ise Google par search karoon, ya kisi open app/video ko resume/control karna hai?"
                        if lang == "hinglish"
                        else "Did you want me to search Google for that, or control an already-open app or video?"
                    )
                )
                return [Intent("ask_user", target=q, args={"slot": "detail", "original_text": raw_text}, raw_text=raw_text)]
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
        if tool == "take_screenshot":
            return [Intent("take_screenshot", target="local", args={"destination": "local"}, raw_text=raw_text)]
        if tool == "screenshot_to_ai":
            from .router_matchers import _resolve_ai_site

            hit_ai = _resolve_ai_site(arg)
            if hit_ai is None:
                return []
            norm_k, url_ai, lbl_ai = hit_ai
            return [
                Intent(
                    "screenshot_to_ai",
                    target=norm_k,
                    args={"url": url_ai, "label": lbl_ai, "source": "screenshot"},
                    confirm=True,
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
            r"^(?:set|adjust|change|make|put|keep)?\s*(?:the\s+|system\s+)?(?:volume|sound|audio|aawaz|awaaz|awaz)(?:\s+level)?\s*(?:to|at|on|par|=)?\s*(\d{1,3})\s*(?:%|percent|per\s+cent)?(?:\s*(?:kar\s+do|karo|set\s+karo|rakh\s+do|rakh\s+lo|rakho))?$",
            low,
        )
        if m_vset:
            return [Intent("volume", target="set", args={"level": max(0, min(100, int(m_vset.group(1))))}, raw_text=text)]
        if low in {
            "mute", "unmute", "mute audio", "mute sound", "mute volume", "toggle mute",
            "turn off sound", "sound off", "awaz mute karo", "awaz band karo",
            "aawaz mute karo", "aawaz band karo", "awaaz mute karo", "awaaz band karo",
            "volume mute karo", "volume band karo", "sound band karo", "mute kar do",
        }:
            return [Intent("volume", target="mute", raw_text=text)]
        if re.match(
            r"^(?:volume\s+up|increase\s+(?:the\s+)?volume|raise\s+(?:the\s+)?volume|"
            r"turn\s+up\s+(?:the\s+)?volume|sound\s+up|louder|"
            r"(?:aawaz|awaaz|awaz|volume|sound)\s+(?:(?:thodi|thoda|zara|jara|slightly|a\s+bit|little)\s+)?(?:badhao|badha\s+do|up\s+karo|zyada\s+karo))$",
            low,
        ):
            return [Intent("volume", target="up", args={"steps": 4}, raw_text=text)]
        if re.match(
            r"^(?:volume\s+down|decrease\s+(?:the\s+)?volume|lower\s+(?:the\s+)?volume|"
            r"reduce\s+(?:the\s+)?volume|turn\s+down\s+(?:the\s+)?volume|sound\s+down|quieter|"
            r"(?:aawaz|awaaz|awaz|volume|sound)\s+(?:(?:thodi|thoda|zara|jara|slightly|a\s+bit|little)\s+)?(?:kam\s+karo|kam\s+kar\s+do|down\s+karo))$",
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
            return [
                Intent(
                    "take_screenshot",
                    target="local",
                    args={"destination": "local", "share": False, "upload": False, "send_external": False},
                    raw_text=text,
                )
            ]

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

        # Deterministic fullscreen toggle (EN / Hindi / Hinglish / mixed normalized STT like 'फूल screen par kar do')
        if re.search(r"(?:\bfull\b|(?:फूल|फुल))\s*-?\s*(?:\bscreen\b|स्क्रीन)", text, re.I) and re.search(
            r"(?:\b(?:kar\s*do|karo|on|enable|make|put|switch|exit|band|hatao|off|toggle)\b|कर\s*दो|करो|हटाओ|बंद)",
            text,
            re.I,
        ):
            return [Intent("hotkey", target="f11", raw_text=text)]

        # Close/quit an app gracefully (must precede bare resolve_app so "close chrome" never opens Chrome)
        close_target = None
        m_close = re.match(r"^(?:close|quit|exit|kill|stop)\s+(?:the\s+)?(.+?)(?:\s+app)?$", text, re.I)
        if m_close:
            close_target = m_close.group(1).strip()
        else:
            m_close_hi = re.match(
                r"^(.+?)\s+(?:(?:ko|को)\s+)?(?:band\s+(?:karo?|kar\s+do)|बंद\s+(?:करो|कर\s+दो)|close\s+(?:karo?|kar\s+do))$",
                text,
                re.I,
            )
            if m_close_hi:
                close_target = m_close_hi.group(1).strip()
        if close_target:
            ct_low = close_target.lower().strip(" .!?,।")
            if re.search(r"(?:ब्रेब|ब्रेव|\bbreb\b|\bbrave\b)", ct_low):
                close_target = "brave"
            elif re.search(r"(?:क्रोम|\bchrome\b)", ct_low):
                close_target = "chrome"
            elif re.search(r"(?:एज|\bedge\b)", ct_low):
                close_target = "edge"
            elif ct_low in {"browser", "ब्राउजर"} and (self.last_app or "").lower() in {"brave", "google chrome", "chrome", "microsoft edge", "edge", "firefox"}:
                close_target = self.last_app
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

        m = re.match(r"^(?:now\s+)?play\s+(.+)$", text, re.I)
        if m:
            play_target = m.group(1).strip()
            # Explicit local player names always stay on local player control (never open a second instance or YouTube).
            pm_local = _LOCAL_PLAYER_NAME_RE.search(play_target)
            if pm_local:
                rp = " ".join(pm_local.group(1).lower().split())
                p_name = "vlc" if rp.startswith("vlc") else ("windows media player" if rp in {"wmp", "media player", "windows media player"} else rp)
                return [Intent("local_media_control", target="resume", args={"player": p_name}, raw_text=text)]
            # Never redirect Spotify-context / playlist requests to YouTube!
            at_play = self.context.get_active_task()
            if (at_play is not None and at_play.active_app == "spotify") or re.search(r"\bplaylist\b", play_target, re.I):
                clean_pl = re.sub(r"^(?:the\s+|my\s+)|(?:\s+playlist)$", "", play_target, flags=re.I).strip()
                return [
                    Intent(
                        "app_action",
                        target=clean_pl or play_target,
                        args={"app": "spotify", "verb": "click", "postcondition": "playback_started", "is_playlist": True, "explicit_app": "spotify"},
                        raw_text=text,
                    )
                ]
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
            pt_low = play_target.lower().strip()
            m_pt_browser = re.match(
                r"^(?:the\s+|my\s+|this\s+)?(?:paused\s+)?(?:video|movie|film|playback|media)\s+(?:in|on)\s+((?:google\s+)?chrome|crome|krome|(?:microsoft\s+)?edge|msedge|brave(?:\s+browser)?|browser)$",
                pt_low,
            )
            if m_pt_browser:
                b_raw = " ".join(m_pt_browser.group(1).split())
                b_norm = "chrome" if b_raw in {"chrome", "google chrome", "crome", "krome"} else ("edge" if "edge" in b_raw else ("brave" if "brave" in b_raw else "browser"))
                return [Intent("local_media_control", target="resume", args={"player": b_norm}, raw_text=text)]
            if pt_low in {"video", "my video", "the video", "this video", "movie", "my movie", "the movie", "paused movie", "paused video"}:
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

        # Guard against "google chrome me ..." / "google docs ..." being swallowed by bare "google <search>".
        _is_google_product_cmd = bool(
            re.match(
                r"^google\s+chrome\s+(?:me|mein|par|pe|open|kholo|launch|start|close|band|and|aur|or)\b",
                text,
                re.I,
            )
        )
        m = None if _is_google_product_cmd else re.match(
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
            # Uncertain "<unknown> <browser>" like "Open FooBar in Brave" -> name the ACTUAL browser, never hardcode Chrome.
            m_bref = re.search(r"\b(google\s+chrome|microsoft\s+edge|chrome|edge|brave|firefox)\b", target_name, re.I)
            if m_bref:
                b_key = " ".join(m_bref.group(1).lower().split())
                b_disp = _BROWSER_ALIASES.get(b_key, (m_bref.group(1).title(), b_key))[0]
                m_comp = re.match(
                    r"^(?:google\s+chrome|microsoft\s+edge|chrome|edge|brave|firefox)\s+(?:and|aur|then|phir)\s+(.+)$",
                    target_name,
                    re.I,
                )
                if m_comp:
                    rest_clause = m_comp.group(1).strip()
                    prompt_txt = f"I heard {b_disp}, but didn't understand '{rest_clause}' — which site or search term should I open?"
                else:
                    prompt_txt = f"I didn't recognize '{target_name}' for {b_disp} — please confirm the spelling, URL, or search term."
                return [
                    Intent(
                        "ask_user",
                        target=prompt_txt,
                        args={"slot": "website", "original_text": text, "resolved_application": b_disp, "missing_slots": ["website"]},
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

        # Even bare single app/site name ("notepad", "nodepad", "chrome", "youtube") — never self-launch Aero or verb-only phrases like "send" -> "Send to OneNote".
        if len(text.split()) <= 3 and low not in _BARE_DIRECT_APP_BLOCKLIST:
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
