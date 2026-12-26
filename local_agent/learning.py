"""Aero v0.4 Safe Self-Learning Engine (persistent, approval-gated, rollback-safe).

Reuses MemoryStore's existing SQLite database via additive tables only.
Never modifies model weights, safety policies, permissions, protected paths,
MCP configurations, or executable code.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

from .audit import (
    _KV_SECRET_RE,
    classify_action_permission,
    sanitize_untrusted_text,
    scrub_audit_detail,
)
from .brain import DEFAULT_HOME_DIR, _SECRET_RE, scrub_secrets
from .memory import MemoryStore, _norm_key, is_sensitive_memory

_MAX_TEXT_LEN = 200
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

_RESERVED_TRIGGERS = frozenset({
    "exit",
    "quit",
    "voice",
    "standby",
    "shutdown",
    "restart",
    "reboot",
    "go to sleep",
    "stop listening",
    "lock",
    "aero band karo",
    "exit aero",
})

_DANGEROUS_CMD_RE = re.compile(
    r"(?:\b(?:powershell|pwsh|cmd(?:\.exe)?|bash|sh|regedit|reg\s+add|netsh|sc\s+delete|bcdedit|"
    r"rm\s+-rf|rmdir\s+/s|del\s+/[fqsa]|erase\s+/[fqsa]|format\s+[a-z]:|diskpart|cipher|icacls|"
    r"takeown|shutdown|restart|reboot|kill|taskkill|stop-process|remove-item|invoke-expression|iex|"
    r"curl\b.*\|\s*(?:sh|bash|iex)|wget\b|python\s+-c|node\s+-e|eval\s*\(|exec\s*\(|"
    r"file_ops\s*:\s*trash|trash\b|delete\s+file|delete\s+folder|whatsapp\s+send|auto[- ]?send|"
    r"send\s+message|message\s+\S+|forget\s+all|clear\s+memory|mcp\.json|mcp_config\.json|"
    r"modify\s+policy|disable\s+safety|bypass\s+approval|chmod\s+777)\b)",
    re.I,
)

_PROTECTED_PATH_RE = re.compile(
    r"(?:\.aero\b|\.freefall\b|\.ssh\b|\.aws\b|\.gnupg\b|\.gemini[\\/]config\b|"
    r"appdata\b|c:[\\/]windows\b|system32\b|\.env\b|id_rsa\b|brain\.json\b|"
    r"memory\.sqlite\b|mic\.json\b|voice\.json\b|contacts\.json\b|mcp\.json\b|\.py\b)",
    re.I,
)

_VALID_PREF_TYPES = frozenset({"language", "app", "workflow", "voice", "model"})
_VALID_FEEDBACK_CATEGORIES = frozenset({"accuracy", "speed", "style", "safety", "workflow", "general"})
_VALID_LANG_VALUES = frozenset({"en", "hi", "hinglish"})
_VALID_VOICE_KEYS = frozenset({"ptt_enabled", "double_space", "speak_replies", "mic"})
_VALID_MODEL_MODES = frozenset({"auto", "groq", "gemini", "openrouter", "ollama"})
_SKIP_HABIT_WORDS = frozenset({"ok", "okay", "yes", "no", "hi", "hello", "hey", "thanks", "thank you", "haan", "nahi", "stop", "exit", "quit", "go to sleep", "wake"})

_UNTRUSTED_ORIGINS = frozenset({
    "web", "webpage", "browser", "internet", "mcp", "mcp_call", "ocr",
    "screen", "screen_ocr", "email", "clipboard", "rss", "youtube",
    "untrusted", "external",
})
_ALLOWED_FAILURE_CONTEXT_KEYS = frozenset({
    "source", "app", "permission", "plan_id", "step_id", "action",
    "err_type", "status_code", "verifier",
})
_URL_SECRET_PARAM_RE = re.compile(
    r"([?&](?:api[_-]?key|key|token|access[_-]?token|auth|secret|password|sig|signature)=)([^&\s'\"]+)",
    re.I,
)
_URL_BASIC_AUTH_RE = re.compile(r"(https?://)([^/\s:@]+):([^/\s@]+)@", re.I)
_SENSITIVE_PATH_SEG_RE = re.compile(
    r"(?:[A-Za-z]:\\|/|~\\|~/)[^\s'\"]*(?:\.env\b|\.ssh\b|\.aws\b|\.gnupg\b|\.pem\b|\.key\b|\.p12\b|\.pfx\b|"
    r"id_rsa\b|id_ed25519\b|credentials(?:\.json)?\b|brain\.json\b|mcp_config\.json\b|mcp\.json\b)",
    re.I,
)
_SKIP_CRED_CMD_RE = re.compile(r"^(?:set|save|add|update)\s+(?:api[\s_-]*)?key\b", re.I)
_MAX_SOLUTIONS_PER_FAILURE = 10
_PRIVATE_HABIT_RE = re.compile(
    r"\b(?:message|send\s+message|whatsapp|email|e-mail|mail|sms|dm|call|bhejo|otp|password|"
    r"passcode|token|secret|api[\s_-]*key|credential|login|bank|upi|pay|purchase|checkout)\b",
    re.I,
)
_HABIT_FILLER_LEAD_RE = re.compile(r"^(?:please|plz|zara|kindly|hey\s+aero|aero)\s+", re.I)
_HABIT_SYNONYM_MAP: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^google\s+chrome$"), "chrome"),
    (re.compile(r"^vs\s+code$|^visual\s+studio\s+code$"), "vscode"),
    (re.compile(r"^anti[\s-]+gravity$"), "antigravity"),
)


def _canonicalize_habit_step(cmd: str) -> str:
    """Normalize filler words and common app aliases so similar workflows group cleanly."""
    s = _HABIT_FILLER_LEAD_RE.sub("", _norm_key(cmd)).strip(" .!?,")
    s = re.sub(r"\s+(?:kholo|open\s+karo|chalu\s+karo|start\s+karo)$", "", s).strip()
    if s and not s.startswith(("open ", "close ", "focus ", "set ", "play ", "volume ", "brightness ", "scroll ", "find ", "read ", "summarize ")):
        if re.search(r"\b(?:kholo|open\s+karo|chalu\s+karo)\b", (cmd or "").lower()):
            s = f"open {s}"
    for pat, repl in _HABIT_SYNONYM_MAP:
        s = pat.sub(repl, s)
    if s.startswith("open "):
        rest = s[5:].strip()
        for pat, repl in _HABIT_SYNONYM_MAP:
            rest = pat.sub(repl, rest)
        s = f"open {rest}"
    return s


_HABIT_VERB_TO_ACTION: dict[str, str] = {
    "open": "open_app",
    "launch": "open_app",
    "start": "open_app",
    "close": "close_app",
    "focus": "focus_app",
    "switch": "focus_app",
    "play": "play_media",
    "pause": "media_key",
    "resume": "media_key",
    "next": "media_key",
    "previous": "media_key",
    "mute": "volume",
    "unmute": "volume",
    "volume": "volume",
    "brightness": "brightness",
    "scroll": "scroll",
    "find": "find_file",
    "read": "screen_qa",
    "summarize": "clipboard_ai",
    "time": "system_info",
    "battery": "system_info",
    "weather": "system_info",
    "news": "search",
    "search": "search",
    "sort": "file_ops",
    "mkdir": "file_ops",
    "copy": "file_ops",
    "move": "file_ops",
    "rename": "file_ops",
    "press": "hotkey",
    "hotkey": "hotkey",
}


def _is_safe_habit_step(cmd: str) -> tuple[bool, str, str]:
    """Reject secrets, private comms, destructive commands, and sensitive actions from habit learning."""
    raw = _clean_line(cmd, max_len=160)
    norm = _norm_key(raw)
    if not norm or len(norm) < 3 or norm in _SKIP_HABIT_WORDS or norm in _RESERVED_TRIGGERS:
        return False, "", "Skipped short, conversational, or reserved step."
    if _PRIVATE_HABIT_RE.search(raw):
        return False, "", "Rejected private communication or sensitive content from habit learning."
    if is_sensitive_memory("habit", raw):
        return False, "", "Rejected secret or credential pattern from habit learning."
    ok_c, clean_c, err_c = validate_target_command(raw)
    if not ok_c:
        return False, "", err_c
    head_src = _HABIT_FILLER_LEAD_RE.sub("", clean_c).strip().lower()
    parts = head_src.split()
    head = parts[0] if parts else ""
    if head == "set" and len(parts) >= 2 and parts[1] in {"volume", "brightness"}:
        mapped_act = parts[1]
    else:
        mapped_act = _HABIT_VERB_TO_ACTION.get(head, head)
    if classify_action_permission(mapped_act, clean_c) == "sensitive":
        return False, "", f"Rejected sensitive action '{head}' from automatic habit learning."
    return True, clean_c, ""


def _classify_workflow_group(steps: list[str]) -> str:
    joined = " ".join(s.lower() for s in steps)
    if any(k in joined for k in ("vscode", "vs code", "antigravity", "terminal", "git", "pycharm", "cursor", "github", "coding")):
        return "coding"
    if any(k in joined for k in ("spotify", "music", "youtube", "vlc", "play ", "volume", "song", "pause", "media")):
        return "media"
    if any(k in joined for k in ("downloads", "documents", "folder", "file", "sort", "mkdir", "copy", "move", "rename")):
        return "files"
    if any(k in joined for k in ("chrome", "edge", "brave", "firefox", "browser", "http://", "https://", "search")):
        return "browsing"
    if any(k in joined for k in ("brightness", "battery", "time", "wifi", "bluetooth", "mute", "screenshot")):
        return "system"
    if any(k in joined for k in ("notepad", "calculator", "excel", "word", "ppt", "pdf", "notes", "calendar", "timer")):
        return "productivity"
    return "general"


def _suggest_macro_name(steps: list[str], taken: set[str], fallback_seed: str) -> str:
    tokens: list[str] = []
    seen: set[str] = set()
    for step in steps[:3]:
        words = [w for w in re.findall(r"[a-z0-9]+", _canonicalize_habit_step(step).lower()) if w not in {"the", "a", "an", "to", "my", "karo", "kholo"}]
        for w in words[:2]:
            if w == "open" and "open" in seen:
                continue
            if w not in seen:
                tokens.append(w)
                seen.add(w)
            if len(tokens) >= 4:
                break
        if len(tokens) >= 4:
            break
    base = "_".join(tokens)[:32].strip("_") or f"habit_{fallback_seed[:6]}"
    if base in _RESERVED_TRIGGERS or len(base) < 3:
        base = f"workflow_{fallback_seed[:6]}"
    cand = base
    n = 2
    while cand in taken or cand in _RESERVED_TRIGGERS:
        cand = f"{base[:28]}_{n}"
        n += 1
    return cand


def _describe_workflow(steps: list[str], group: str) -> str:
    lbl = group if group != "general" else "daily"
    return f"Repeated {lbl} workflow: " + " -> ".join(steps)[:155]


def _parse_macro_steps(raw_value: str) -> list[str]:
    parts = [p.strip() for p in re.split(r"\s+(?:and|then|aur|;)\s+|;", str(raw_value or ""), flags=re.I) if p.strip()]
    return parts


def _step_overlap_ratio(a: list[str], b: list[str]) -> float:
    sa = {_canonicalize_habit_step(s) for s in a if s}
    sb = {_canonicalize_habit_step(s) for s in b if s}
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / max(1, min(len(sa), len(sb)))


def _hydrate_pattern_row(d: dict[str, Any]) -> dict[str, Any]:
    out = dict(d)
    out["item_id"] = format_item_id("pattern", int(out["id"]))
    try:
        out["sequence"] = json.loads(str(out.get("sequence_json") or "[]"))
    except Exception:
        out["sequence"] = []
    raw_upd = str(out.get("suggested_update_json") or "").strip()
    try:
        upd = json.loads(raw_upd) if raw_upd else []
        out["suggested_update"] = upd if isinstance(upd, list) else []
    except Exception:
        out["suggested_update"] = []
    ec = int(out.get("exec_count") or 0)
    sc = int(out.get("success_count") or 0)
    fc = int(out.get("failure_count") or 0)
    out["exec_count"] = ec
    out["success_count"] = sc
    out["failure_count"] = fc
    out["success_rate"] = round(sc / ec, 3) if ec > 0 else None
    out["outdated_reason"] = str(out.get("outdated_reason") or "")
    out["outdated"] = bool(out["outdated_reason"])
    out["workflow_group"] = str(out.get("workflow_group") or "general")
    out["description"] = str(out.get("description") or "")
    if out.get("last_seen_at") is None:
        out["last_seen_at"] = out.get("created_at")
    return out

_ID_PREFIX_TO_TYPE = {
    "AL": "alias",
    "PT": "pattern",
    "FL": "failure",
    "PR": "preference",
    "FB": "feedback",
}
_TYPE_TO_TABLE = {
    "alias": "learned_aliases",
    "pattern": "learning_patterns",
    "failure": "learning_failures",
    "preference": "learning_preferences",
    "feedback": "learning_feedback",
}
_TYPE_TO_PREFIX = {v: k for k, v in _ID_PREFIX_TO_TYPE.items()}


def _clean_line(text: str, *, max_len: int = _MAX_TEXT_LEN) -> str:
    return " ".join((text or "").replace("\u2019", "'").split()).strip()[:max_len]


def _classify_error_category(detail: str) -> str:
    low = (detail or "").lower()
    if any(w in low for w in ("timeout", "timed out", "deadline")):
        return "timeout"
    if any(w in low for w in ("429", "rate limit", "quota", "too many requests")):
        return "rate_limit"
    if any(w in low for w in ("bot detection", "tls fingerprint", "captcha", "blocked")):
        return "bot_blocked"
    if any(w in low for w in ("permission", "denied", "refused", "protected", "access", "unauthorized")):
        return "permission"
    if any(w in low for w in ("not found", "missing", "no matching", "could not find", "expired")):
        return "not_found"
    if any(w in low for w in ("json", "parse", "invalid", "syntax", "schema")):
        return "parse_error"
    if any(w in low for w in ("network", "connection", "dns", "urlopen", "offline", "refused connection")):
        return "network"
    return "unknown"


def _error_hash(command: str, category: str) -> str:
    seed = f"{_norm_key(command)}|{category.strip().lower()}".encode("utf-8")
    return hashlib.sha256(seed).hexdigest()[:16]


def _is_trusted_origin(origin: str) -> bool:
    return (origin or "cli").strip().lower() not in _UNTRUSTED_ORIGINS


def redact_failure_text(text: str, *, max_chars: int = 240) -> str:
    """Collapse text to one line and redact secrets, URL credentials, and sensitive paths before truncation."""
    single = _clean_line(str(text or ""), max_len=max(max_chars * 4, 800))
    if not single:
        return ""
    scrubbed = scrub_audit_detail(single, max_chars=max(max_chars * 4, 800))
    scrubbed = _URL_SECRET_PARAM_RE.sub(r"\1***", scrubbed)
    scrubbed = _URL_BASIC_AUTH_RE.sub(r"\1***:***@", scrubbed)
    scrubbed = _SENSITIVE_PATH_SEG_RE.sub("[REDACTED_PATH]", scrubbed)
    return scrubbed[: max(1, int(max_chars))]


def sanitize_failure_payload(
    command: str,
    error_detail: str,
    *,
    task_name: str = "",
    context: dict[str, Any] | None = None,
) -> tuple[bool, str, str, str, dict[str, str], str]:
    """Scrub secrets and enforce allowlisted metadata-only context (never raw file/web contents)."""
    raw_cmd = _clean_line(command, max_len=240)
    if not raw_cmd:
        return False, "", "", "", {}, "Skipped empty failure record."
    if _SKIP_CRED_CMD_RE.match(raw_cmd):
        return False, "", "", "", {}, "Skipped credential-setting command from failure log."
    clean_task = redact_failure_text(task_name, max_chars=60).lower().replace(" ", "_")
    clean_cmd = redact_failure_text(raw_cmd, max_chars=160)
    clean_det = redact_failure_text(error_detail, max_chars=240)
    clean_ctx: dict[str, str] = {}
    if isinstance(context, dict):
        for k, v in context.items():
            kl = str(k or "").strip().lower()
            if kl not in _ALLOWED_FAILURE_CONTEXT_KEYS or v is None:
                continue
            val = redact_failure_text(str(v), max_chars=80)
            if val:
                clean_ctx[kl] = val
    return True, clean_task, clean_cmd, clean_det, clean_ctx, ""


def normalize_error_template(detail: str) -> str:
    """Normalize dynamic URLs, paths, quotes, and numbers so similar errors cluster together."""
    s = redact_failure_text(detail, max_chars=240).lower()
    s = re.sub(r"https?://\S+", "<url>", s)
    s = re.sub(r"(?:[a-z]:\\|/)[^\s'\"]+", "<path>", s)
    s = re.sub(r"['\"][^'\"]{1,80}['\"]", "<q>", s)
    s = re.sub(r"\b[0-9a-f]{8,}\b", "<n>", s)
    s = re.sub(r"\b\d+\b", "<n>", s)
    s = re.sub(r"[^a-z0-9<>\s_-]+", " ", s)
    return _clean_line(s, max_len=120)


def compute_failure_group_key(task_name: str, category: str, error_detail: str) -> str:
    """Compute a stable clustering hash across similar failures sharing task/category/template."""
    task = (task_name or "general").strip().lower()[:60] or "general"
    cat = (category or "unknown").strip().lower()[:32] or "unknown"
    tpl = normalize_error_template(error_detail)
    seed = f"{task}|{cat}|{tpl}".encode("utf-8")
    return hashlib.sha256(seed).hexdigest()[:16]


def compute_fix_confidence(success_count: int, failure_count: int, *, verified: bool) -> float:
    """Deterministic Laplace-smoothed confidence weighted by verification evidence (0.0 if unverified)."""
    s = max(0, int(success_count or 0))
    f = max(0, int(failure_count or 0))
    if not verified or s <= 0:
        return 0.0
    rate = (s + 1) / (s + f + 2)
    evidence = 0.65 + 0.35 * min(1.0, s / 4.0)
    return round(min(0.99, max(0.0, rate * evidence)), 3)


def _decode_json_dict(raw: object) -> dict[str, Any]:
    try:
        parsed = json.loads(str(raw or "{}"))
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _decode_solutions(raw: object) -> list[dict[str, Any]]:
    try:
        parsed = json.loads(str(raw or "[]"))
        return [dict(x) for x in parsed if isinstance(x, dict)] if isinstance(parsed, list) else []
    except Exception:
        return []


def _solution_permission(cmd: str) -> str:
    low = (cmd or "").strip().lower()
    head = low.split()[0] if low.split() else ""
    return classify_action_permission(head, cmd)


def _pick_top_solution(solutions: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not solutions:
        return None
    active = [s for s in solutions if str(s.get("status") or "pending") not in {"rejected", "rolled_back"}]
    pool = active or solutions
    return max(
        pool,
        key=lambda s: (
            1 if str(s.get("status")) == "approved" else 0,
            1 if bool(s.get("verified")) else 0,
            float(s.get("confidence") or 0.0),
            int(s.get("success_count") or 0),
            -int(s.get("failure_count") or 0),
            float(s.get("last_tried_at") or 0.0),
        ),
    )


def _failure_rollback_snapshot(row: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "status",
        "recovery_command",
        "recovery_verified",
        "verified_at",
        "decided_at",
        "rolled_back_at",
        "success_count",
        "failure_count",
        "confidence",
        "solutions_json",
        "last_outcome",
    )
    return {k: row.get(k) for k in keys}


def _hydrate_failure_row(d: dict[str, Any]) -> dict[str, Any]:
    out = dict(d)
    out["item_id"] = format_item_id("failure", int(out["id"]))
    out["recovery_verified"] = bool(out.get("recovery_verified"))
    out["context"] = _decode_json_dict(out.get("context_json"))
    sols = _decode_solutions(out.get("solutions_json"))
    for s in sols:
        cmd = str(s.get("fix_command") or "")
        perm = _solution_permission(cmd)
        s["permission"] = perm
        s["requires_approval"] = perm != "readonly"
        s["verified"] = bool(s.get("verified"))
        s["success_count"] = int(s.get("success_count") or 0)
        s["failure_count"] = int(s.get("failure_count") or 0)
        s["confidence"] = float(s.get("confidence") or 0.0)
    out["solutions"] = sols
    out["success_count"] = int(out.get("success_count") or 0)
    out["failure_count"] = int(out.get("failure_count") or 0)
    out["confidence"] = float(out.get("confidence") or 0.0)
    rec = str(out.get("recovery_command") or "").strip()
    out["permission"] = _solution_permission(rec) if rec else ""
    out["requires_approval"] = bool(rec and out["permission"] != "readonly")
    rb_raw = str(out.get("rollback_json") or "{}").strip()
    out["rollback_available"] = bool(rb_raw and rb_raw != "{}")
    if out.get("first_seen_at") is None:
        out["first_seen_at"] = out.get("last_seen_at")
    return out


def _pattern_key(steps: list[str]) -> str:
    seed = " || ".join(_norm_key(s) for s in steps).encode("utf-8")
    return hashlib.sha256(seed).hexdigest()[:16]


def parse_item_id(raw_id: str) -> tuple[str | None, int | None]:
    """Parse typed learning IDs such as 'AL-1', 'PT-2', 'FL-3', 'PR-4', 'FB-5'."""
    s = (raw_id or "").strip().upper()
    m = re.match(r"^(AL|PT|FL|PR|FB)-(\d+)$", s)
    if not m:
        return None, None
    return _ID_PREFIX_TO_TYPE[m.group(1)], int(m.group(2))


def format_item_id(item_type: str, row_id: int) -> str:
    return f"{_TYPE_TO_PREFIX[item_type]}-{int(row_id)}"


def _validate_safe_text(raw: str, *, label: str = "input", allow_empty: bool = False) -> tuple[bool, str, str]:
    """Reject control bytes, oversized inputs, secrets, and prompt-injection payloads."""
    s = str(raw or "")
    if _CTRL_RE.search(s):
        return False, "", f"Rejected {label}: contains invalid control characters."
    cleaned = _clean_line(s, max_len=_MAX_TEXT_LEN + 1)
    if not cleaned:
        if allow_empty:
            return True, "", ""
        return False, "", f"Missing {label}."
    if len(cleaned) > _MAX_TEXT_LEN:
        return False, "", f"Rejected {label}: exceeds {_MAX_TEXT_LEN} characters."
    if is_sensitive_memory(label, cleaned) or _KV_SECRET_RE.search(cleaned) or _SECRET_RE.search(cleaned):
        return False, "", f"Rejected {label}: contains secret, password, OTP, or API key pattern."
    _sanitized, flags = sanitize_untrusted_text(cleaned, max_chars=_MAX_TEXT_LEN)
    if flags:
        return False, "", f"Rejected {label}: blocked prompt-injection pattern ({flags[0]})."
    return True, scrub_audit_detail(cleaned, max_chars=_MAX_TEXT_LEN), ""


def validate_target_command(cmd: str) -> tuple[bool, str, str]:
    """Ensure a learned alias, macro, or recovery command cannot invoke destructive/protected actions."""
    ok, clean, reason = _validate_safe_text(cmd, label="command")
    if not ok:
        return False, "", reason
    low = clean.lower()
    if low in _RESERVED_TRIGGERS:
        return False, "", f"Rejected command: '{clean}' is a reserved control command."
    if _DANGEROUS_CMD_RE.search(clean):
        return False, "", f"Rejected destructive or sensitive command: '{clean}'."
    if _PROTECTED_PATH_RE.search(clean):
        return False, "", f"Rejected command touching protected path or code: '{clean}'."
    # Check first verb against fail-closed permission classifier for obvious sensitive intents.
    head = low.split()[0] if low.split() else ""
    if head in {"delete", "trash", "format", "shutdown", "restart", "reboot", "send_message", "shell", "powershell", "cmd", "exec"}:
        return False, "", f"Rejected sensitive command verb '{head}'."
    if classify_action_permission(head, clean) == "sensitive" and head in {"pay", "purchase", "submit", "publish", "memory:forget", "memory:delete", "memory:clear", "schedule_daily", "schedule:daily"}:
        return False, "", f"Rejected sensitive action '{head}'."
    return True, clean, ""


def validate_source_phrase(phrase: str) -> tuple[bool, str, str]:
    """Ensure an alias trigger phrase is safe, non-reserved, and non-empty."""
    ok, clean, reason = _validate_safe_text(phrase, label="source phrase")
    if not ok:
        return False, "", reason
    norm = _norm_key(clean)
    if not norm or len(norm) < 2:
        return False, "", "Source phrase is too short."
    if norm in _RESERVED_TRIGGERS:
        return False, "", f"Cannot override reserved command '{norm}'."
    return True, clean, ""


def _validate_preference(pref_type: str, pref_key: str, pref_value: str) -> tuple[bool, str, str, str, str]:
    ptype = (pref_type or "").strip().lower()
    if ptype not in _VALID_PREF_TYPES:
        return False, "", "", "", f"Unsupported preference type '{ptype}'. Allowed: {', '.join(sorted(_VALID_PREF_TYPES))}."
    ok_k, clean_k, err_k = _validate_safe_text(pref_key, label="preference key")
    if not ok_k:
        return False, "", "", "", err_k
    ok_v, clean_v, err_v = _validate_safe_text(pref_value, label="preference value")
    if not ok_v:
        return False, "", "", "", err_v
    key_norm = _norm_key(clean_k)
    val_low = clean_v.lower()
    if ptype == "language" and val_low not in _VALID_LANG_VALUES:
        return False, "", "", "", f"Invalid language preference '{clean_v}'. Allowed: en, hi, hinglish."
    if ptype == "voice" and key_norm not in _VALID_VOICE_KEYS:
        return False, "", "", "", f"Invalid voice preference key '{key_norm}'. Allowed: {', '.join(sorted(_VALID_VOICE_KEYS))}."
    if ptype == "model":
        if key_norm == "mode" and val_low not in _VALID_MODEL_MODES:
            return False, "", "", "", f"Invalid model mode '{clean_v}'. Allowed: {', '.join(sorted(_VALID_MODEL_MODES))}."
    if ptype == "workflow":
        ok_w, clean_v, err_w = validate_target_command(clean_v)
        if not ok_w:
            return False, "", "", "", err_w
    return True, ptype, key_norm, clean_v, ""


def _is_failed_outcome(outcome: str) -> bool:
    low = (outcome or "").lower()
    return any(tok in low for tok in ("fail", "error", "blocked", "refused", "cancelled", "denied", "not understood", "could not", "timeout", "stale"))


class LearningEngine:
    """Thread-safe approval-gated self-learning engine backed by MemoryStore's SQLite DB."""

    def __init__(self, memory: MemoryStore | None = None, *, utterances_path: Path | None = None) -> None:
        self.memory = memory or MemoryStore()
        self.utterances_path = utterances_path or (DEFAULT_HOME_DIR / "utterances.jsonl")

    def _log_event(
        self,
        item_type: str,
        item_id: str,
        event: str,
        *,
        actor: str = "cli",
        before: dict[str, Any] | None = None,
        after: dict[str, Any] | None = None,
        detail: str = "",
        mirror_audit: bool = True,
    ) -> None:
        now = time.time()
        b_json = scrub_secrets(json.dumps(before or {}, ensure_ascii=False))[:2000]
        a_json = scrub_secrets(json.dumps(after or {}, ensure_ascii=False))[:2000]
        det = scrub_audit_detail(detail, max_chars=300)
        with self.memory._lock:
            try:
                with self.memory._db() as conn:
                    conn.execute(
                        "INSERT INTO learning_events(ts, item_type, item_id, event, actor, before_json, after_json, detail) "
                        "VALUES(?, ?, ?, ?, ?, ?, ?, ?)",
                        (now, item_type, item_id, event, actor[:40], b_json, a_json, det),
                    )
            except Exception:
                pass
        if mirror_audit:
            # Mirror into existing action_audit log for unified audit visibility.
            self.memory.log_audit(
                source="learning",
                action=f"learn:{event}",
                target=f"{item_type}:{item_id}",
                permission="reversible" if event in {"proposed", "rejected", "verified", "blocked", "recurred"} else "sensitive",
                ok=event not in {"blocked", "fix_failed", "demoted"},
                verifier=event,
                detail=det,
            )

    def _row_dict(self, conn, item_type: str, row_id: int) -> dict[str, Any] | None:
        table = _TYPE_TO_TABLE[item_type]
        cur = conn.execute(f"SELECT * FROM {table} WHERE id=?", (int(row_id),))
        row = cur.fetchone()
        if row is None:
            return None
        cols = [d[0] for d in cur.description]
        data = dict(zip(cols, row))
        data["item_id"] = format_item_id(item_type, int(data["id"]))
        return data

    # ── 1. Correction Learning ───────────────────────────────────────────────

    def propose_correction(
        self,
        source_phrase: str,
        target_command: str,
        *,
        source: str = "correction",
        reason: str = "",
        confidence: float = 0.8,
        actor: str = "cli",
    ) -> dict[str, Any]:
        ok_s, clean_s, err_s = validate_source_phrase(source_phrase)
        if not ok_s:
            self._log_event("alias", "AL-0", "blocked", actor=actor, detail=err_s)
            return {"ok": False, "error": err_s, "blocked": True}
        ok_t, clean_t, err_t = validate_target_command(target_command)
        if not ok_t:
            self._log_event("alias", "AL-0", "blocked", actor=actor, detail=err_t)
            return {"ok": False, "error": err_t, "blocked": True}

        norm = _norm_key(clean_s)
        clean_reason = scrub_audit_detail(_clean_line(reason, max_len=160), max_chars=160)
        if norm == _norm_key(clean_t):
            return {"ok": False, "error": "Source phrase and target command are identical."}

        now = time.time()
        with self.memory._lock:
            with self.memory._db() as conn:
                existing = conn.execute(
                    "SELECT id, status, hit_count FROM learned_aliases WHERE normalized_phrase=? AND target_command=?",
                    (norm, clean_t),
                ).fetchone()
                if existing:
                    row_id, st, hits = int(existing[0]), str(existing[1]), int(existing[2])
                    conn.execute(
                        "UPDATE learned_aliases SET hit_count=? WHERE id=?",
                        (hits + 1, row_id),
                    )
                    data = self._row_dict(conn, "alias", row_id)
                    dup_flag = True
                else:
                    cur = conn.execute(
                        "INSERT INTO learned_aliases(source_phrase, normalized_phrase, target_command, source, status, confidence, hit_count, reason, safety_status, created_at) "
                        "VALUES(?, ?, ?, ?, 'pending', ?, 1, ?, 'safe', ?)",
                        (clean_s, norm, clean_t, _clean_line(source, max_len=32), max(0.0, min(1.0, float(confidence))), clean_reason, now),
                    )
                    row_id = int(cur.lastrowid)
                    data = self._row_dict(conn, "alias", row_id)
                    dup_flag = False
                    st = "pending"

        item_id = format_item_id("alias", row_id)
        if not dup_flag:
            self._log_event("alias", item_id, "proposed", actor=actor, after=data, detail=f"{norm} -> {clean_t}")
        return {"ok": True, "item_id": item_id, "duplicate": dup_flag, "status": st, "item": data}

    def list_corrections(self, *, status: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        params: list[Any] = []
        where = ""
        if status:
            where = " WHERE status=?"
            params.append(status.strip().lower())
        params.append(max(1, min(200, int(limit))))
        with self.memory._lock:
            with self.memory._db() as conn:
                cur = conn.execute(f"SELECT * FROM learned_aliases{where} ORDER BY id DESC LIMIT ?", params)
                cols = [d[0] for d in cur.description]
                out = []
                for row in cur.fetchall():
                    d = dict(zip(cols, row))
                    d["item_id"] = format_item_id("alias", int(d["id"]))
                    out.append(d)
                return out

    def resolve_approved_alias(self, text: str) -> tuple[str, str] | None:
        """Resolve an exact approved alias (never pending/rejected/rolled_back)."""
        norm = _norm_key(text)
        if not norm:
            return None
        with self.memory._lock:
            try:
                with self.memory._db() as conn:
                    row = conn.execute(
                        "SELECT id, normalized_phrase, target_command, hit_count FROM learned_aliases "
                        "WHERE normalized_phrase=? AND status='approved' ORDER BY decided_at DESC LIMIT 1",
                        (norm,),
                    ).fetchone()
                    if not row:
                        return None
                    row_id, np, target, hits = int(row[0]), str(row[1]), str(row[2]), int(row[3])
                    # Defense-in-depth re-check before ever returning a target command.
                    ok_t, clean_t, _ = validate_target_command(target)
                    if not ok_t:
                        return None
                    conn.execute("UPDATE learned_aliases SET hit_count=? WHERE id=?", (hits + 1, row_id))
                    return np, clean_t
            except Exception:
                return None

    def get_correction_detail(self, item_id: str) -> dict[str, Any]:
        itype, row_id = parse_item_id(item_id)
        if itype != "alias" or row_id is None:
            return {"ok": False, "error": f"Provide a valid alias ID like 'AL-1' (got '{item_id}')."}
        aid_str = format_item_id("alias", row_id)
        with self.memory._lock:
            with self.memory._db() as conn:
                row = self._row_dict(conn, "alias", row_id)
                if row is None:
                    return {"ok": False, "error": f"Correction '{aid_str}' not found."}
                ev_cur = conn.execute(
                    "SELECT ts, event, actor, detail FROM learning_events WHERE item_type='alias' AND item_id=? ORDER BY id DESC LIMIT 20",
                    (aid_str,),
                )
                events = [{"ts": float(r[0]), "event": str(r[1]), "actor": str(r[2]), "detail": str(r[3])} for r in ev_cur.fetchall()]
        return {"ok": True, "item_id": aid_str, "item": row, "events": events}

    def edit_correction(
        self,
        item_id: str,
        *,
        source_phrase: str | None = None,
        target_command: str | None = None,
        actor: str = "cli",
    ) -> dict[str, Any]:
        itype, row_id = parse_item_id(item_id)
        if itype != "alias" or row_id is None:
            return {"ok": False, "error": f"Provide a valid alias ID like 'AL-1' (got '{item_id}')."}
        blocked_err = ""
        with self.memory._lock:
            with self.memory._db() as conn:
                before = self._row_dict(conn, "alias", row_id)
                if before is None:
                    return {"ok": False, "error": f"Correction '{item_id}' not found."}
                raw_s = str(before.get("source_phrase") or "") if source_phrase is None else source_phrase
                raw_t = str(before.get("target_command") or "") if target_command is None else target_command
                ok_s, clean_s, err_s = validate_source_phrase(raw_s)
                if not ok_s:
                    blocked_err = err_s
                else:
                    ok_t, clean_t, err_t = validate_target_command(raw_t)
                    if not ok_t:
                        blocked_err = err_t
                    else:
                        norm_s = _norm_key(clean_s)
                        if norm_s == _norm_key(clean_t):
                            return {"ok": False, "error": "Source phrase and target command are identical."}
                        conn.execute(
                            "UPDATE learned_aliases SET source_phrase=?, normalized_phrase=?, target_command=?, status='pending', decided_at=NULL WHERE id=?",
                            (clean_s, norm_s, clean_t, row_id),
                        )
                        after = self._row_dict(conn, "alias", row_id)
        if blocked_err:
            self._log_event("alias", item_id, "blocked", actor=actor, detail=blocked_err)
            return {"ok": False, "error": blocked_err, "blocked": True}
        aid_str = format_item_id("alias", row_id)
        self._log_event("alias", aid_str, "edited", actor=actor, before=before, after=after, detail=f"{norm_s} -> {clean_t}")
        return {"ok": True, "item_id": aid_str, "status": "pending", "item": after}

    def delete_correction(self, item_id: str, *, actor: str = "cli") -> dict[str, Any]:
        itype, row_id = parse_item_id(item_id)
        if itype != "alias" or row_id is None:
            return {"ok": False, "error": f"Provide a valid alias ID like 'AL-1' (got '{item_id}')."}
        with self.memory._lock:
            with self.memory._db() as conn:
                before = self._row_dict(conn, "alias", row_id)
                if before is None:
                    return {"ok": False, "error": f"Correction '{item_id}' not found."}
                conn.execute("DELETE FROM learned_aliases WHERE id=?", (row_id,))
        aid_str = format_item_id("alias", row_id)
        self._log_event("alias", aid_str, "deleted", actor=actor, before=before, after={}, detail=f"Deleted {aid_str}")
        return {"ok": True, "item_id": aid_str, "deleted": True}

    # ── 2. Habit Detection (Phase 3: safe filtering, 2-4 step grouping, drift & stats) ─

    def scan_habits(self, *, min_count: int = 3, max_episodes: int = 200, actor: str = "cli") -> dict[str, Any]:
        """Detect repeated 2-4 step safe, non-sensitive command sequences (>= min_count)."""
        threshold = max(2, int(min_count))
        eps = self.memory.recent_episodes(limit=max(10, min(500, int(max_episodes))))
        cmds: list[str] = []
        canon_cmds: list[str] = []
        for c, o, _app in eps:
            if _is_failed_outcome(o):
                continue
            ok_c, clean_c, _ = _is_safe_habit_step(c)
            if not ok_c:
                continue
            canon = _canonicalize_habit_step(clean_c)
            if not canon or len(canon) < 3:
                continue
            cmds.append(clean_c)
            canon_cmds.append(canon)

        counts: Counter[tuple[str, ...]] = Counter()
        display_map: dict[tuple[str, ...], list[str]] = {}
        for win in (2, 3, 4):
            for i in range(len(cmds) - win + 1):
                c_seq = tuple(canon_cmds[i : i + win])
                # Skip sequences that loop back onto an already-included step (prevents wrap-around noise).
                if len(set(c_seq)) < len(c_seq):
                    continue
                counts[c_seq] += 1
                if c_seq not in display_map:
                    display_map[c_seq] = cmds[i : i + win]

        frequent = {k: v for k, v in counts.items() if v >= threshold}
        # Suppress redundant shorter sub-sequences AND cyclic rotations covered by an earlier/stronger workflow.
        pruned: dict[tuple[str, ...], int] = {}
        first_seen_order = {k: idx for idx, k in enumerate(display_map)}
        for seq_k, cnt in frequent.items():
            subsumed = False
            for other_k, other_cnt in frequent.items():
                if other_k == seq_k:
                    continue
                if len(other_k) == len(seq_k) and other_cnt >= cnt:
                    doubled = other_k + other_k
                    is_rot = any(doubled[off : off + len(seq_k)] == seq_k for off in range(1, len(other_k)))
                    if is_rot and (other_cnt > cnt or first_seen_order[other_k] < first_seen_order[seq_k]):
                        subsumed = True
                        break
                if len(other_k) <= len(seq_k) or other_cnt < cnt:
                    continue
                for off in range(len(other_k) - len(seq_k) + 1):
                    if other_k[off : off + len(seq_k)] == seq_k:
                        subsumed = True
                        break
                if not subsumed and other_cnt > cnt:
                    doubled = other_k + other_k
                    if any(doubled[off : off + len(seq_k)] == seq_k for off in range(len(other_k))):
                        subsumed = True
                if subsumed:
                    break
            if not subsumed:
                pruned[seq_k] = cnt

        created = 0
        updated = 0
        outdated_flagged = 0
        pending_audits: list[tuple[str, str, str]] = []
        now = time.time()
        existing_macros = {k: _parse_macro_steps(v) for k, v, _cat in self.memory.list_facts(category="macro", limit=100)}
        taken_names = set(existing_macros.keys())
        with self.memory._lock:
            with self.memory._db() as conn:
                for (sname, mkey) in conn.execute("SELECT suggested_macro, macro_key FROM learning_patterns").fetchall():
                    if sname:
                        taken_names.add(_norm_key(str(sname)))
                    if mkey:
                        taken_names.add(_norm_key(str(mkey)))

                approved_rows = conn.execute(
                    "SELECT id, macro_key, sequence_json, workflow_group, outdated_reason, suggested_update_json "
                    "FROM learning_patterns WHERE status='approved'"
                ).fetchall()

                for key_t, cnt in sorted(pruned.items(), key=lambda kv: (-kv[1], -len(kv[0]))):
                    steps = display_map.get(key_t, list(key_t))
                    pkey = _pattern_key(list(key_t))
                    seq_json = json.dumps(steps, ensure_ascii=False)
                    wgroup = _classify_workflow_group(steps)
                    desc = _describe_workflow(steps, wgroup)
                    existing = conn.execute(
                        "SELECT id, count, status FROM learning_patterns WHERE pattern_key=?",
                        (pkey,),
                    ).fetchone()
                    if existing:
                        pid, old_cnt, _st = int(existing[0]), int(existing[1]), str(existing[2])
                        if cnt != old_cnt:
                            conn.execute(
                                "UPDATE learning_patterns SET count=?, last_seen_at=? WHERE id=?",
                                (cnt, now, pid),
                            )
                            updated += 1
                        continue

                    # Check drift against existing approved habit macros before creating a brand-new pattern.
                    matched_approved_id: int | None = None
                    matched_macro_key = ""
                    for ap_id, ap_mkey, ap_seq_raw, ap_grp, _ap_reason, _ap_upd in approved_rows:
                        try:
                            ap_steps = json.loads(str(ap_seq_raw or "[]"))
                        except Exception:
                            ap_steps = []
                        if not ap_steps:
                            continue
                        ap_canon = [_canonicalize_habit_step(str(s)) for s in ap_steps]
                        if ap_canon == list(key_t):
                            continue
                        ov = _step_overlap_ratio(steps, ap_steps)
                        same_open = bool(ap_canon and key_t and ap_canon[0] == key_t[0] and str(ap_grp or "") == wgroup and wgroup != "general")
                        if ov >= 0.5 or same_open:
                            matched_approved_id = int(ap_id)
                            matched_macro_key = str(ap_mkey or "")
                            break

                    if matched_approved_id is not None:
                        conn.execute(
                            "UPDATE learning_patterns SET outdated_reason='workflow_changed', "
                            "suggested_update_json=?, last_seen_at=? WHERE id=?",
                            (seq_json, now, matched_approved_id),
                        )
                        outdated_flagged += 1
                        pending_audits.append((format_item_id("pattern", matched_approved_id), "outdated", f"Macro '{matched_macro_key}' drift -> {' -> '.join(steps)}"))
                        continue

                    # Also check drift against user-saved manual macros in facts(category='macro').
                    src_macro_key = ""
                    outdated_r = ""
                    sug_upd_json = ""
                    for mk, msteps in existing_macros.items():
                        if not msteps:
                            continue
                        m_canon = [_canonicalize_habit_step(s) for s in msteps]
                        if m_canon == list(key_t):
                            continue
                        if _step_overlap_ratio(steps, msteps) >= 0.5:
                            src_macro_key = mk
                            outdated_r = "workflow_changed"
                            sug_upd_json = seq_json
                            outdated_flagged += 1
                            break

                    sug_name = src_macro_key if src_macro_key else _suggest_macro_name(steps, taken_names, pkey)
                    taken_names.add(sug_name)
                    cur = conn.execute(
                        "INSERT INTO learning_patterns("
                        "pattern_key, sequence_json, count, suggested_macro, status, created_at, "
                        "last_seen_at, description, workflow_group, outdated_reason, suggested_update_json, source_macro_key"
                        ") VALUES(?, ?, ?, ?, 'pending', ?, ?, ?, ?, ?, ?, ?)",
                        (pkey, seq_json, cnt, sug_name, now, now, desc, wgroup, outdated_r, sug_upd_json, src_macro_key),
                    )
                    pid = int(cur.lastrowid)
                    created += 1
                    item_id = format_item_id("pattern", pid)
                    pending_audits.append((item_id, "proposed", f"[{wgroup}] {sug_name}: {' -> '.join(steps)} (x{cnt})"))

        for item_id, ev, detail in pending_audits:
            self.memory.log_audit(
                source="learning",
                action=f"learn:{ev}",
                target=f"pattern:{item_id}",
                permission="reversible",
                ok=True,
                verifier="habit_scan",
                detail=detail,
            )
            if ev == "outdated":
                self._log_event("pattern", item_id, "outdated", actor=actor, detail=detail, mirror_audit=False)
        return {
            "ok": True,
            "created": created,
            "updated": updated,
            "outdated_flagged": outdated_flagged,
            "patterns": self.list_patterns(),
        }

    def list_patterns(self, *, status: str | None = None, outdated_only: bool = False, limit: int = 50) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if status:
            clauses.append("status=?")
            params.append(status.strip().lower())
        if outdated_only:
            clauses.append("outdated_reason!=''")
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, min(200, int(limit))))
        with self.memory._lock:
            with self.memory._db() as conn:
                cur = conn.execute(f"SELECT * FROM learning_patterns{where} ORDER BY count DESC, id DESC LIMIT ?", params)
                cols = [d[0] for d in cur.description]
                return [_hydrate_pattern_row(dict(zip(cols, row))) for row in cur.fetchall()]

    def get_habit_detail(self, item_id: str) -> dict[str, Any]:
        itype, row_id = parse_item_id(item_id)
        if itype != "pattern" or row_id is None:
            return {"ok": False, "error": f"Provide a valid habit ID like 'PT-1' (got '{item_id}')."}
        pid_str = format_item_id("pattern", row_id)
        with self.memory._lock:
            with self.memory._db() as conn:
                row = self._row_dict(conn, "pattern", row_id)
                if row is None:
                    return {"ok": False, "error": f"Habit '{pid_str}' not found."}
                ev_cur = conn.execute(
                    "SELECT ts, event, actor, detail FROM learning_events WHERE item_type='pattern' AND item_id=? ORDER BY id DESC LIMIT 20",
                    (pid_str,),
                )
                events = [
                    {"ts": float(r[0]), "event": str(r[1]), "actor": str(r[2]), "detail": str(r[3])}
                    for r in ev_cur.fetchall()
                ]
        hyd = _hydrate_pattern_row(row)
        mkey = str(hyd.get("macro_key") or hyd.get("source_macro_key") or "").strip()
        macro_hit = self.memory.resolve_macro(mkey) if mkey else None
        return {
            "ok": True,
            "item_id": pid_str,
            "item": hyd,
            "macro_exists": macro_hit is not None,
            "macro_current_value": macro_hit[1] if macro_hit is not None else "",
            "events": events,
        }

    def edit_habit(
        self,
        item_id: str,
        *,
        name: str | None = None,
        description: str | None = None,
        steps: list[str] | None = None,
        actor: str = "cli",
    ) -> dict[str, Any]:
        """Edit a proposed habit's name, description, or steps (re-validates every step; never auto-approves)."""
        itype, row_id = parse_item_id(item_id)
        if itype != "pattern" or row_id is None:
            return {"ok": False, "error": f"Provide a valid habit ID like 'PT-1' (got '{item_id}')."}
        clean_name: str | None = None
        if name is not None:
            ok_n, n_val, err_n = validate_source_phrase(name)
            if not ok_n:
                return {"ok": False, "error": err_n, "blocked": True}
            clean_name = _norm_key(n_val).replace(" ", "_")[:40]
            if not clean_name or clean_name in _RESERVED_TRIGGERS:
                return {"ok": False, "error": f"Invalid or reserved macro name '{name}'."}
        clean_desc: str | None = None
        if description is not None:
            ok_d, d_val, err_d = _validate_safe_text(description, label="description", allow_empty=True)
            if not ok_d:
                return {"ok": False, "error": err_d, "blocked": True}
            clean_desc = d_val
        clean_steps: list[str] | None = None
        if steps is not None:
            if not steps or len(steps) > 12:
                return {"ok": False, "error": "Provide between 1 and 12 steps."}
            validated_steps: list[str] = []
            for st in steps:
                ok_s, cs, err_s = _is_safe_habit_step(st)
                if not ok_s:
                    self._log_event("pattern", item_id, "blocked", actor=actor, detail=err_s)
                    return {"ok": False, "error": err_s, "blocked": True}
                validated_steps.append(cs)
            clean_steps = validated_steps

        with self.memory._lock:
            with self.memory._db() as conn:
                before = self._row_dict(conn, "pattern", row_id)
                if before is None:
                    return {"ok": False, "error": f"Habit '{item_id}' not found."}
                new_name = clean_name if clean_name is not None else str(before.get("suggested_macro") or "")
                new_desc = clean_desc if clean_desc is not None else str(before.get("description") or "")
                new_seq = clean_steps if clean_steps is not None else json.loads(str(before.get("sequence_json") or "[]"))
                new_grp = _classify_workflow_group(new_seq)
                conn.execute(
                    "UPDATE learning_patterns SET suggested_macro=?, description=?, sequence_json=?, "
                    "workflow_group=?, status='pending', decided_at=NULL WHERE id=?",
                    (new_name, new_desc, json.dumps(new_seq, ensure_ascii=False), new_grp, row_id),
                )
                after = self._row_dict(conn, "pattern", row_id)
        pid_str = format_item_id("pattern", row_id)
        self._log_event("pattern", pid_str, "edited", actor=actor, before=before, after=after, detail=f"Edited {pid_str}: {new_name}")
        return {"ok": True, "item_id": pid_str, "status": "pending", "item": _hydrate_pattern_row(after) if after else {}}

    def delete_habit(self, item_id: str, *, actor: str = "cli") -> dict[str, Any]:
        """Delete a habit suggestion (and remove its owned macro if unmodified) while preserving audit history."""
        itype, row_id = parse_item_id(item_id)
        if itype != "pattern" or row_id is None:
            return {"ok": False, "error": f"Provide a valid habit ID like 'PT-1' (got '{item_id}')."}
        removed_macro = ""
        with self.memory._lock:
            with self.memory._db() as conn:
                before = self._row_dict(conn, "pattern", row_id)
                if before is None:
                    return {"ok": False, "error": f"Habit '{item_id}' not found."}
                mkey = str(before.get("macro_key") or "").strip()
                if mkey:
                    seq = json.loads(str(before.get("sequence_json") or "[]"))
                    expected_val = " and ".join(str(s) for s in seq)
                    cur_m = conn.execute("SELECT value FROM facts WHERE category='macro' AND key=?", (mkey,)).fetchone()
                    if cur_m and str(cur_m[0]) == expected_val:
                        conn.execute("DELETE FROM facts WHERE category='macro' AND key=?", (mkey,))
                        removed_macro = mkey
                conn.execute("DELETE FROM learning_patterns WHERE id=?", (row_id,))
        pid_str = format_item_id("pattern", row_id)
        det = f"Deleted {pid_str}" + (f" (removed macro '{removed_macro}')" if removed_macro else "")
        self._log_event("pattern", pid_str, "deleted", actor=actor, before=before, after={}, detail=det)
        return {"ok": True, "item_id": pid_str, "deleted": True, "removed_macro": removed_macro}

    def record_habit_execution(self, macro_key: str, *, ok: bool, detail: str = "", actor: str = "executor") -> dict[str, Any]:
        """Track execution frequency/success/failure for an approved habit macro and flag failure drift."""
        mk = _norm_key(macro_key)
        if not mk:
            return {"ok": False, "error": "Missing macro key."}
        now = time.time()
        clean_det = redact_failure_text(detail or ("ok" if ok else "failed"), max_chars=160)
        flagged_outdated = False
        pid_str = ""
        with self.memory._lock:
            with self.memory._db() as conn:
                row = conn.execute(
                    "SELECT id, exec_count, success_count, failure_count, outdated_reason "
                    "FROM learning_patterns WHERE (macro_key=? OR suggested_macro=?) AND status='approved' "
                    "ORDER BY decided_at DESC LIMIT 1",
                    (mk, mk),
                ).fetchone()
                if row is None:
                    return {"ok": False, "error": f"No approved habit mapped to macro '{mk}'."}
                pid, ec, sc, fc, cur_reason = int(row[0]), int(row[1]), int(row[2]), int(row[3]), str(row[4] or "")
                new_ec = ec + 1
                new_sc = sc + (1 if ok else 0)
                new_fc = fc + (0 if ok else 1)
                new_reason = cur_reason
                if (not ok) and new_fc >= 2 and new_fc >= new_sc:
                    new_reason = "repeated_failures"
                    flagged_outdated = (cur_reason != "repeated_failures")
                conn.execute(
                    "UPDATE learning_patterns SET exec_count=?, success_count=?, failure_count=?, "
                    "last_exec_at=?, last_outcome=?, outdated_reason=? WHERE id=?",
                    (new_ec, new_sc, new_fc, now, clean_det, new_reason, pid),
                )
                after = self._row_dict(conn, "pattern", pid)
                pid_str = format_item_id("pattern", pid)
        if flagged_outdated:
            self._log_event("pattern", pid_str, "outdated", actor=actor, detail=f"Macro '{mk}' hit repeated failures ({new_fc}F/{new_sc}S): {clean_det}")
        return {
            "ok": True,
            "item_id": pid_str,
            "macro_key": mk,
            "exec_count": new_ec,
            "success_count": new_sc,
            "failure_count": new_fc,
            "outdated_flagged": flagged_outdated,
            "item": _hydrate_pattern_row(after) if after else {},
        }

    def habit_stats(self) -> dict[str, Any]:
        """Aggregate habit macro frequency/success/failure rates plus existing playbook_runs stats."""
        rows = self.list_patterns(limit=200)
        counts = {"total": len(rows), "pending": 0, "approved": 0, "rejected": 0, "rolled_back": 0, "outdated": 0}
        items: list[dict[str, Any]] = []
        for r in rows:
            st = str(r.get("status") or "")
            if st in counts:
                counts[st] += 1
            if r.get("outdated"):
                counts["outdated"] += 1
            if st == "approved" or r["exec_count"] > 0 or r.get("outdated"):
                items.append({
                    "item_id": r["item_id"],
                    "macro_key": r.get("macro_key") or r.get("suggested_macro") or "",
                    "workflow_group": r.get("workflow_group") or "general",
                    "status": st,
                    "occurrences": int(r.get("count") or 0),
                    "exec_count": r["exec_count"],
                    "success_count": r["success_count"],
                    "failure_count": r["failure_count"],
                    "success_rate": r["success_rate"],
                    "outdated_reason": r["outdated_reason"],
                })
        pb_runs = self.memory.recent_playbook_runs(limit=100)
        pb_agg: dict[str, dict[str, Any]] = {}
        for pr in pb_runs:
            name = str(pr.get("playbook") or "unknown")
            ent = pb_agg.setdefault(name, {"playbook": name, "runs": 0, "successes": 0, "failures": 0})
            ent["runs"] += 1
            if pr.get("ok"):
                ent["successes"] += 1
            else:
                ent["failures"] += 1
        return {"counts": counts, "habits": items, "playbooks": list(pb_agg.values())}

    # ── 3. Failure Learning (Phase 2: grouped, scored, approval- & verification-gated) ─

    def record_failure(
        self,
        command: str,
        error_detail: str,
        *,
        category: str = "",
        actor: str = "executor",
        task_name: str = "",
        context: dict[str, Any] | None = None,
        origin: str = "",
        mirror_audit: bool = True,
    ) -> dict[str, Any]:
        ok_p, clean_task, clean_cmd, clean_det, clean_ctx, err_p = sanitize_failure_payload(
            command, error_detail, task_name=task_name, context=context
        )
        if not ok_p:
            return {"ok": False, "error": err_p}
        eff_origin = _clean_line(origin or actor or "executor", max_len=32).lower() or "executor"
        cat = (category or "").strip().lower() or _classify_error_category(clean_det)
        ehash = _error_hash(clean_cmd, cat)
        gkey = compute_failure_group_key(clean_task, cat, clean_det)
        ctx_json = json.dumps(clean_ctx, ensure_ascii=False)[:1000]
        now = time.time()
        with self.memory._lock:
            with self.memory._db() as conn:
                existing = conn.execute(
                    "SELECT id, occurrences, task_name, context_json FROM learning_failures WHERE error_hash=?",
                    (ehash,),
                ).fetchone()
                if existing:
                    fid, occ = int(existing[0]), int(existing[1])
                    new_occ = occ + 1
                    merged_task = clean_task or str(existing[2] or "")
                    merged_ctx = _decode_json_dict(existing[3])
                    merged_ctx.update(clean_ctx)
                    conn.execute(
                        "UPDATE learning_failures SET occurrences=?, error_detail=?, last_seen_at=?, "
                        "task_name=?, group_key=?, context_json=?, origin=? WHERE id=?",
                        (new_occ, clean_det, now, merged_task, gkey, json.dumps(merged_ctx, ensure_ascii=False)[:1000], eff_origin, fid),
                    )
                    dup = True
                    data = self._row_dict(conn, "failure", fid)
                else:
                    new_occ = 1
                    cur = conn.execute(
                        "INSERT INTO learning_failures("
                        "error_hash, command, error_category, error_detail, occurrences, status, "
                        "last_seen_at, first_seen_at, task_name, group_key, context_json, origin"
                        ") VALUES(?, ?, ?, ?, 1, 'pending', ?, ?, ?, ?, ?, ?)",
                        (ehash, clean_cmd, cat, clean_det, now, now, clean_task, gkey, ctx_json, eff_origin),
                    )
                    fid = int(cur.lastrowid)
                    dup = False
                    data = self._row_dict(conn, "failure", fid)
                sim_row = conn.execute(
                    "SELECT COUNT(*) FROM learning_failures WHERE group_key=? AND id!=?",
                    (gkey, fid),
                ).fetchone()
                similar_count = int(sim_row[0]) if sim_row else 0
        hydrated = _hydrate_failure_row(data) if data else {}
        item_id = format_item_id("failure", fid)
        if not dup:
            self._log_event("failure", item_id, "proposed", actor=actor, after=hydrated, detail=f"{cat}: {clean_cmd[:80]}", mirror_audit=mirror_audit)
        elif new_occ == 2:
            self._log_event("failure", item_id, "recurred", actor=actor, detail=f"Recurring {cat} (x{new_occ}): {clean_cmd[:80]}", mirror_audit=mirror_audit)
        suggested = self.find_verified_solutions(
            task_name=clean_task, command=clean_cmd, error_detail=clean_det, category=cat, limit=3
        )
        return {
            "ok": True,
            "item_id": item_id,
            "duplicate": dup,
            "recurring": new_occ >= 2,
            "similar_count": similar_count,
            "suggested_solutions": suggested,
            "item": hydrated,
        }

    def propose_recovery(
        self,
        item_id: str,
        recovery_command: str,
        *,
        actor: str = "cli",
        origin: str = "cli",
    ) -> dict[str, Any]:
        itype, row_id = parse_item_id(item_id)
        if itype != "failure" or row_id is None:
            return {"ok": False, "error": "Provide a valid failure ID like 'FL-1'."}
        eff_origin = _clean_line(origin or actor or "cli", max_len=32).lower()
        if not _is_trusted_origin(eff_origin):
            err = f"Rejected recovery proposal from untrusted origin '{eff_origin}'."
            self._log_event("failure", item_id, "blocked", actor=actor, detail=err)
            return {"ok": False, "error": err, "blocked": True}
        ok_r, clean_r, err_r = validate_target_command(recovery_command)
        if not ok_r:
            self._log_event("failure", item_id, "blocked", actor=actor, detail=err_r)
            return {"ok": False, "error": err_r, "blocked": True}
        now = time.time()
        perm = _solution_permission(clean_r)
        with self.memory._lock:
            with self.memory._db() as conn:
                before = self._row_dict(conn, "failure", row_id)
                if before is None:
                    return {"ok": False, "error": f"Failure '{item_id}' not found."}
                snap = json.dumps(_failure_rollback_snapshot(before), ensure_ascii=False)[:6000]
                sols = _decode_solutions(before.get("solutions_json"))
                norm_r = _norm_key(clean_r)
                found = next((s for s in sols if _norm_key(str(s.get("fix_command") or "")) == norm_r), None)
                if found is not None:
                    found["fix_command"] = clean_r
                    found["origin"] = eff_origin
                    found["verified"] = False
                    found["status"] = "pending"
                    found["confidence"] = 0.0
                    found["last_outcome"] = "proposed"
                    found["last_tried_at"] = now
                    found["requires_approval"] = perm != "readonly"
                else:
                    sols.append({
                        "fix_command": clean_r,
                        "origin": eff_origin,
                        "verified": False,
                        "success_count": 0,
                        "failure_count": 0,
                        "confidence": 0.0,
                        "status": "pending",
                        "last_outcome": "proposed",
                        "last_tried_at": now,
                        "requires_approval": perm != "readonly",
                        "rollback_hint": "rule_only" if perm == "readonly" else "manual_or_rule_revert",
                    })
                if len(sols) > _MAX_SOLUTIONS_PER_FAILURE:
                    sols = sols[-_MAX_SOLUTIONS_PER_FAILURE:]
                conn.execute(
                    "UPDATE learning_failures SET recovery_command=?, recovery_verified=0, verified_at=NULL, "
                    "status='pending', confidence=0.0, solutions_json=?, last_outcome='proposed', rollback_json=? WHERE id=?",
                    (clean_r, json.dumps(sols, ensure_ascii=False)[:6000], snap, row_id),
                )
                after = self._row_dict(conn, "failure", row_id)
        fid_str = format_item_id("failure", row_id)
        hyd = _hydrate_failure_row(after) if after else {}
        self._log_event("failure", fid_str, "proposed", actor=actor, before=before, after=after, detail=f"recovery={clean_r} (origin={eff_origin}, perm={perm})")
        return {"ok": True, "item_id": fid_str, "requires_approval": perm != "readonly", "permission": perm, "item": hyd}

    def record_fix_attempt(
        self,
        item_id: str,
        fix_command: str = "",
        *,
        ok: bool,
        outcome: str = "",
        origin: str = "cli",
        actor: str = "cli",
        verified_by: str = "",
    ) -> dict[str, Any]:
        """Record a fix verification attempt, update S/F counts and confidence, and auto-demote failing fixes."""
        itype, row_id = parse_item_id(item_id)
        if itype != "failure" or row_id is None:
            return {"ok": False, "error": "Provide a valid failure ID like 'FL-1'."}
        eff_origin = _clean_line(origin or actor or "cli", max_len=32).lower()
        if not _is_trusted_origin(eff_origin):
            err = f"Rejected fix attempt from untrusted origin '{eff_origin}'."
            self._log_event("failure", item_id, "blocked", actor=actor, detail=err)
            return {"ok": False, "error": err, "blocked": True}
        clean_out = redact_failure_text(outcome or ("verified ok" if ok else "fix failed"), max_chars=160)
        now = time.time()
        demoted = False
        with self.memory._lock:
            with self.memory._db() as conn:
                before = self._row_dict(conn, "failure", row_id)
                if before is None:
                    return {"ok": False, "error": f"Failure '{item_id}' not found."}
                target_cmd = (fix_command or str(before.get("recovery_command") or "")).strip()
                if not target_cmd:
                    return {"ok": False, "error": f"No recovery command proposed for '{item_id}'."}
                ok_r, clean_r, err_r = validate_target_command(target_cmd)
                if not ok_r:
                    return {"ok": False, "error": err_r, "blocked": True}
                perm = _solution_permission(clean_r)
                snap = json.dumps(_failure_rollback_snapshot(before), ensure_ascii=False)[:6000]
                sols = _decode_solutions(before.get("solutions_json"))
                norm_r = _norm_key(clean_r)
                entry = next((s for s in sols if _norm_key(str(s.get("fix_command") or "")) == norm_r), None)
                if entry is None:
                    entry = {
                        "fix_command": clean_r,
                        "origin": eff_origin,
                        "verified": False,
                        "success_count": 0,
                        "failure_count": 0,
                        "confidence": 0.0,
                        "status": "pending",
                        "last_outcome": "",
                        "last_tried_at": now,
                        "requires_approval": perm != "readonly",
                        "rollback_hint": "rule_only" if perm == "readonly" else "manual_or_rule_revert",
                    }
                    sols.append(entry)
                if not _is_trusted_origin(str(entry.get("origin") or eff_origin)):
                    return {"ok": False, "error": "Cannot verify solution from untrusted origin.", "blocked": True}

                succ = int(entry.get("success_count") or 0)
                fail = int(entry.get("failure_count") or 0)
                was_verified = bool(entry.get("verified"))
                was_status = str(entry.get("status") or "pending")
                if ok:
                    succ += 1
                    entry["verified"] = True
                    entry["verified_at"] = now
                    if verified_by:
                        entry["verified_by"] = _clean_line(verified_by, max_len=40)
                else:
                    fail += 1
                entry["success_count"] = succ
                entry["failure_count"] = fail
                entry["confidence"] = compute_fix_confidence(succ, fail, verified=bool(entry.get("verified")))
                entry["last_outcome"] = clean_out
                entry["last_tried_at"] = now
                entry["requires_approval"] = perm != "readonly"
                if (not ok) and (was_verified or was_status == "approved"):
                    if (fail >= 2 and fail > succ) or (succ > 0 and entry["confidence"] < 0.35):
                        entry["verified"] = False
                        entry["status"] = "pending"
                        entry["confidence"] = 0.0
                        demoted = True
                if len(sols) > _MAX_SOLUTIONS_PER_FAILURE:
                    sols = sols[-_MAX_SOLUTIONS_PER_FAILURE:]

                top = _pick_top_solution(sols) or entry
                row_status = str(before.get("status") or "pending")
                if demoted and _norm_key(str(before.get("recovery_command") or "")) == norm_r:
                    row_status = "pending"
                row_verified = 1 if top.get("verified") else 0
                row_ver_at = now if (ok and _norm_key(str(top.get("fix_command") or "")) == norm_r) else (before.get("verified_at") if row_verified else None)
                conn.execute(
                    "UPDATE learning_failures SET recovery_command=?, recovery_verified=?, verified_at=?, "
                    "success_count=?, failure_count=?, confidence=?, solutions_json=?, last_outcome=?, "
                    "status=?, rollback_json=? WHERE id=?",
                    (
                        str(top.get("fix_command") or clean_r),
                        row_verified,
                        row_ver_at,
                        int(top.get("success_count") or 0),
                        int(top.get("failure_count") or 0),
                        float(top.get("confidence") or 0.0),
                        json.dumps(sols, ensure_ascii=False)[:6000],
                        clean_out,
                        row_status,
                        snap,
                        row_id,
                    ),
                )
                after = self._row_dict(conn, "failure", row_id)
        fid_str = format_item_id("failure", row_id)
        ev = "demoted" if demoted else ("verified" if ok else "fix_failed")
        self._log_event("failure", fid_str, ev, actor=actor, before=before, after=after, detail=f"{ev} fix='{clean_r}' ({clean_out})")
        return {
            "ok": True,
            "item_id": fid_str,
            "verified": bool(entry.get("verified")),
            "demoted": demoted,
            "requires_approval": perm != "readonly",
            "confidence": float(entry.get("confidence") or 0.0),
            "solution": dict(entry),
            "item": _hydrate_failure_row(after) if after else {},
        }

    def verify_recovery(self, item_id: str, *, actor: str = "cli", outcome: str = "Manually verified via CLI") -> dict[str, Any]:
        return self.record_fix_attempt(
            item_id,
            ok=True,
            outcome=outcome,
            origin=actor,
            actor=actor,
            verified_by=actor,
        )

    def find_similar_failures(
        self,
        task_name: str = "",
        *,
        category: str = "",
        error_detail: str = "",
        group_key: str = "",
        exclude_id: int | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        gkey = (group_key or "").strip() or compute_failure_group_key(task_name, category, error_detail)
        params: list[Any] = [gkey]
        extra = ""
        if exclude_id is not None:
            extra = " AND id!=?"
            params.append(int(exclude_id))
        params.append(max(1, min(50, int(limit))))
        with self.memory._lock:
            with self.memory._db() as conn:
                cur = conn.execute(
                    f"SELECT * FROM learning_failures WHERE group_key=?{extra} ORDER BY occurrences DESC, last_seen_at DESC LIMIT ?",
                    params,
                )
                cols = [d[0] for d in cur.description]
                return [_hydrate_failure_row(dict(zip(cols, r))) for r in cur.fetchall()]

    def find_verified_solutions(
        self,
        *,
        task_name: str = "",
        command: str = "",
        error_detail: str = "",
        category: str = "",
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """Search verified, safe, non-rejected solutions matching exact error_hash first, then group_key."""
        cat = (category or "").strip().lower() or _classify_error_category(error_detail)
        ehash = _error_hash(command, cat) if command else ""
        gkey = compute_failure_group_key(task_name, cat, error_detail) if (task_name or error_detail) else ""
        if not ehash and not gkey:
            return []
        clauses: list[str] = []
        params: list[Any] = []
        if ehash:
            clauses.append("error_hash=?")
            params.append(ehash)
        if gkey:
            clauses.append("group_key=?")
            params.append(gkey)
        with self.memory._lock:
            with self.memory._db() as conn:
                cur = conn.execute(
                    f"SELECT * FROM learning_failures WHERE ({' OR '.join(clauses)}) AND status NOT IN ('rejected', 'rolled_back') LIMIT 50",
                    params,
                )
                cols = [d[0] for d in cur.description]
                rows = [_hydrate_failure_row(dict(zip(cols, r))) for r in cur.fetchall()]
        candidates: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for row in rows:
            match_type = "exact" if (ehash and row.get("error_hash") == ehash) else "similar"
            sols = list(row.get("solutions") or [])
            # Back-compat for legacy rows that only have recovery_command + recovery_verified=1.
            if not sols and row.get("recovery_command") and row.get("recovery_verified"):
                sols = [{
                    "fix_command": str(row["recovery_command"]),
                    "origin": str(row.get("origin") or "cli"),
                    "verified": True,
                    "success_count": max(1, int(row.get("success_count") or 1)),
                    "failure_count": int(row.get("failure_count") or 0),
                    "confidence": float(row.get("confidence") or compute_fix_confidence(1, 0, verified=True)),
                    "status": str(row.get("status") or "pending"),
                    "last_outcome": str(row.get("last_outcome") or ""),
                }]
            for sol in sols:
                if not sol.get("verified") or str(sol.get("status") or "pending") in {"rejected", "rolled_back"}:
                    continue
                if not _is_trusted_origin(str(sol.get("origin") or "cli")):
                    continue
                cmd = str(sol.get("fix_command") or "").strip()
                ok_t, clean_t, _ = validate_target_command(cmd)
                if not ok_t:
                    continue
                key = (row["item_id"], _norm_key(clean_t))
                if key in seen:
                    continue
                seen.add(key)
                perm = _solution_permission(clean_t)
                candidates.append({
                    "item_id": row["item_id"],
                    "command": row["command"],
                    "task_name": row.get("task_name") or "",
                    "match_type": match_type,
                    "fix_command": clean_t,
                    "approved": (str(sol.get("status")) == "approved" or str(row.get("status")) == "approved"),
                    "status": str(sol.get("status") or row.get("status") or "pending"),
                    "success_count": int(sol.get("success_count") or 0),
                    "failure_count": int(sol.get("failure_count") or 0),
                    "confidence": float(sol.get("confidence") or 0.0),
                    "permission": perm,
                    "requires_approval": perm != "readonly",
                    "last_outcome": str(sol.get("last_outcome") or ""),
                })
        candidates.sort(
            key=lambda c: (
                1 if c["match_type"] == "exact" else 0,
                1 if c["approved"] else 0,
                float(c["confidence"]),
                int(c["success_count"]),
                -int(c["failure_count"]),
            ),
            reverse=True,
        )
        return candidates[: max(1, min(20, int(limit)))]

    def get_failure_detail(self, item_id: str) -> dict[str, Any]:
        itype, row_id = parse_item_id(item_id)
        if itype != "failure" or row_id is None:
            return {"ok": False, "error": f"Provide a valid failure ID like 'FL-1' (got '{item_id}')."}
        fid_str = format_item_id("failure", row_id)
        with self.memory._lock:
            with self.memory._db() as conn:
                row = self._row_dict(conn, "failure", row_id)
                if row is None:
                    return {"ok": False, "error": f"Failure '{fid_str}' not found."}
                ev_cur = conn.execute(
                    "SELECT ts, event, actor, detail FROM learning_events WHERE item_type='failure' AND item_id=? ORDER BY id DESC LIMIT 20",
                    (fid_str,),
                )
                events = [
                    {"ts": float(r[0]), "event": str(r[1]), "actor": str(r[2]), "detail": str(r[3])}
                    for r in ev_cur.fetchall()
                ]
        hyd = _hydrate_failure_row(row)
        similar = self.find_similar_failures(
            group_key=str(hyd.get("group_key") or ""),
            exclude_id=row_id,
            limit=10,
        )
        verified_sols = self.find_verified_solutions(
            task_name=str(hyd.get("task_name") or ""),
            command=str(hyd.get("command") or ""),
            error_detail=str(hyd.get("error_detail") or ""),
            category=str(hyd.get("error_category") or ""),
            limit=5,
        )
        return {
            "ok": True,
            "item_id": fid_str,
            "item": hyd,
            "similar_failures": similar,
            "verified_solutions": verified_sols,
            "events": events,
            "rollback_available": bool(hyd.get("rollback_available")),
        }

    def list_failures(self, *, status: str | None = None, recurring_only: bool = False, limit: int = 50) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if status:
            clauses.append("status=?")
            params.append(status.strip().lower())
        if recurring_only:
            clauses.append("occurrences>=2")
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, min(200, int(limit))))
        with self.memory._lock:
            with self.memory._db() as conn:
                cur = conn.execute(f"SELECT * FROM learning_failures{where} ORDER BY last_seen_at DESC, id DESC LIMIT ?", params)
                cols = [d[0] for d in cur.description]
                rows = [dict(zip(cols, r)) for r in cur.fetchall()]
                gcounts: dict[str, int] = {}
                for gk, cnt in conn.execute("SELECT group_key, COUNT(*) FROM learning_failures WHERE group_key!='' GROUP BY group_key").fetchall():
                    gcounts[str(gk)] = int(cnt)
        out = []
        for d in rows:
            hyd = _hydrate_failure_row(d)
            gk = str(hyd.get("group_key") or "")
            hyd["group_size"] = gcounts.get(gk, 1) if gk else 1
            out.append(hyd)
        return out

    # ── 4. Preference Learning (Phase 4: safe lookup, edit, delete, snapshot rollback) ─

    def _pref_snapshot(self, row: dict[str, Any]) -> str:
        snap = {
            "pref_value": row.get("pref_value"),
            "description": row.get("description") or "",
            "reason": row.get("reason") or "",
            "status": row.get("status") or "pending",
            "decided_at": row.get("decided_at"),
            "rolled_back_at": row.get("rolled_back_at"),
        }
        return json.dumps(snap, ensure_ascii=False)[:2000]

    def _fb_snapshot(self, row: dict[str, Any]) -> str:
        snap = {
            "status": row.get("status") or "pending",
            "decided_at": row.get("decided_at"),
            "rolled_back_at": row.get("rolled_back_at"),
        }
        return json.dumps(snap, ensure_ascii=False)[:1000]

    def propose_preference(
        self,
        pref_type: str,
        pref_key: str,
        pref_value: str,
        *,
        source: str = "user",
        description: str = "",
        reason: str = "",
        actor: str = "cli",
    ) -> dict[str, Any]:
        ok_p, ptype, pkey, pval, err_p = _validate_preference(pref_type, pref_key, pref_value)
        if not ok_p:
            self._log_event("preference", "PR-0", "blocked", actor=actor, detail=err_p)
            return {"ok": False, "error": err_p, "blocked": True}
        ok_d, clean_d, err_d = _validate_safe_text(description, label="description", allow_empty=True)
        if not ok_d:
            self._log_event("preference", "PR-0", "blocked", actor=actor, detail=err_d)
            return {"ok": False, "error": err_d, "blocked": True}
        ok_r, clean_r, err_r = _validate_safe_text(reason, label="reason", allow_empty=True)
        if not ok_r:
            self._log_event("preference", "PR-0", "blocked", actor=actor, detail=err_r)
            return {"ok": False, "error": err_r, "blocked": True}
        now = time.time()
        with self.memory._lock:
            with self.memory._db() as conn:
                existing = conn.execute(
                    "SELECT id, pref_value, status FROM learning_preferences WHERE pref_type=? AND pref_key=?",
                    (ptype, pkey),
                ).fetchone()
                if existing:
                    pid = int(existing[0])
                    before = self._row_dict(conn, "preference", pid)
                    if str(existing[1]) == pval and str(existing[2]) in {"pending", "approved"} and not clean_d and not clean_r:
                        return {"ok": True, "item_id": format_item_id("preference", pid), "duplicate": True, "item": before}
                    snap = self._pref_snapshot(before or {})
                    conn.execute(
                        "UPDATE learning_preferences SET pref_value=?, description=?, reason=?, status='pending', "
                        "decided_at=NULL, rolled_back_at=NULL, updated_at=?, rollback_json=? WHERE id=?",
                        (
                            pval,
                            clean_d or str((before or {}).get("description") or ""),
                            clean_r or str((before or {}).get("reason") or ""),
                            now,
                            snap,
                            pid,
                        ),
                    )
                    after = self._row_dict(conn, "preference", pid)
                else:
                    before = None
                    cur = conn.execute(
                        "INSERT INTO learning_preferences(pref_type, pref_key, pref_value, source, status, created_at, updated_at, description, reason) "
                        "VALUES(?, ?, ?, ?, 'pending', ?, ?, ?, ?)",
                        (ptype, pkey, pval, _clean_line(source, max_len=32), now, now, clean_d, clean_r),
                    )
                    pid = int(cur.lastrowid)
                    after = self._row_dict(conn, "preference", pid)
        pid_str = format_item_id("preference", pid)
        self._log_event("preference", pid_str, "proposed", actor=actor, before=before, after=after, detail=f"{ptype}:{pkey}={pval}")
        return {"ok": True, "item_id": pid_str, "duplicate": False, "item": after}

    def list_preferences(self, *, status: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        params: list[Any] = []
        where = ""
        if status:
            where = " WHERE status=?"
            params.append(status.strip().lower())
        params.append(max(1, min(200, int(limit))))
        with self.memory._lock:
            with self.memory._db() as conn:
                cur = conn.execute(f"SELECT * FROM learning_preferences{where} ORDER BY id DESC LIMIT ?", params)
                cols = [d[0] for d in cur.description]
                out = []
                for row in cur.fetchall():
                    d = dict(zip(cols, row))
                    d["item_id"] = format_item_id("preference", int(d["id"]))
                    d["hit_count"] = int(d.get("hit_count") or 0)
                    rb = str(d.get("rollback_json") or "{}").strip()
                    d["rollback_available"] = bool(rb and rb != "{}")
                    out.append(d)
                return out

    def get_approved_preference(self, pref_type: str, pref_key: str) -> str | None:
        """Return an approved preference value (re-validated; never pending/rejected/rolled_back)."""
        pt = (pref_type or "").strip().lower()
        pk = _norm_key(pref_key)
        if not pt or not pk:
            return None
        with self.memory._lock:
            try:
                with self.memory._db() as conn:
                    row = conn.execute(
                        "SELECT id, pref_value, hit_count FROM learning_preferences "
                        "WHERE pref_type=? AND pref_key=? AND status='approved' LIMIT 1",
                        (pt, pk),
                    ).fetchone()
                    if not row:
                        return None
                    pid, pval, hits = int(row[0]), str(row[1]), int(row[2] or 0)
                    ok_p, _, _, clean_v, _ = _validate_preference(pt, pk, pval)
                    if not ok_p:
                        return None
                    conn.execute("UPDATE learning_preferences SET hit_count=? WHERE id=?", (hits + 1, pid))
                    return clean_v
            except Exception:
                return None

    def resolve_approved_preferences(self) -> dict[str, dict[str, str]]:
        """Return approved preferences grouped by type -> {key: value} without side effects."""
        out: dict[str, dict[str, str]] = {}
        for p in self.list_preferences(status="approved", limit=200):
            pt = str(p.get("pref_type") or "")
            pk = str(p.get("pref_key") or "")
            pv = str(p.get("pref_value") or "")
            ok_p, _, _, clean_v, _ = _validate_preference(pt, pk, pv)
            if ok_p:
                out.setdefault(pt, {})[pk] = clean_v
        return out

    def get_preference_detail(self, item_id: str) -> dict[str, Any]:
        itype, row_id = parse_item_id(item_id)
        if itype != "preference" or row_id is None:
            return {"ok": False, "error": f"Provide a valid preference ID like 'PR-1' (got '{item_id}')."}
        pid_str = format_item_id("preference", row_id)
        with self.memory._lock:
            with self.memory._db() as conn:
                row = self._row_dict(conn, "preference", row_id)
                if row is None:
                    return {"ok": False, "error": f"Preference '{pid_str}' not found."}
                ev_cur = conn.execute(
                    "SELECT ts, event, actor, detail FROM learning_events WHERE item_type='preference' AND item_id=? ORDER BY id DESC LIMIT 20",
                    (pid_str,),
                )
                events = [{"ts": float(r[0]), "event": str(r[1]), "actor": str(r[2]), "detail": str(r[3])} for r in ev_cur.fetchall()]
        rb = str(row.get("rollback_json") or "{}").strip()
        row["rollback_available"] = bool(rb and rb != "{}")
        return {"ok": True, "item_id": pid_str, "item": row, "events": events, "rollback_available": row["rollback_available"]}

    def edit_preference(
        self,
        item_id: str,
        *,
        value: str | None = None,
        description: str | None = None,
        reason: str | None = None,
        actor: str = "cli",
    ) -> dict[str, Any]:
        itype, row_id = parse_item_id(item_id)
        if itype != "preference" or row_id is None:
            return {"ok": False, "error": f"Provide a valid preference ID like 'PR-1' (got '{item_id}')."}
        now = time.time()
        blocked_err = ""
        with self.memory._lock:
            with self.memory._db() as conn:
                before = self._row_dict(conn, "preference", row_id)
                if before is None:
                    return {"ok": False, "error": f"Preference '{item_id}' not found."}
                pt = str(before.get("pref_type") or "")
                pk = str(before.get("pref_key") or "")
                new_val = str(before.get("pref_value") or "") if value is None else value
                ok_p, _, _, clean_v, err_p = _validate_preference(pt, pk, new_val)
                if not ok_p:
                    blocked_err = err_p
                else:
                    ok_d, clean_d, err_d = _validate_safe_text(str(before.get("description") or "") if description is None else description, label="description", allow_empty=True)
                    if not ok_d:
                        return {"ok": False, "error": err_d, "blocked": True}
                    ok_r, clean_r, err_r = _validate_safe_text(str(before.get("reason") or "") if reason is None else reason, label="reason", allow_empty=True)
                    if not ok_r:
                        return {"ok": False, "error": err_r, "blocked": True}
                    snap = self._pref_snapshot(before)
                    conn.execute(
                        "UPDATE learning_preferences SET pref_value=?, description=?, reason=?, status='pending', "
                        "decided_at=NULL, updated_at=?, rollback_json=? WHERE id=?",
                        (clean_v, clean_d, clean_r, now, snap, row_id),
                    )
                    after = self._row_dict(conn, "preference", row_id)
        if blocked_err:
            self._log_event("preference", item_id, "blocked", actor=actor, detail=blocked_err)
            return {"ok": False, "error": blocked_err, "blocked": True}
        pid_str = format_item_id("preference", row_id)
        self._log_event("preference", pid_str, "edited", actor=actor, before=before, after=after, detail=f"Edited {pt}.{pk}={clean_v}")
        return {"ok": True, "item_id": pid_str, "status": "pending", "item": after}

    def delete_preference(self, item_id: str, *, actor: str = "cli") -> dict[str, Any]:
        itype, row_id = parse_item_id(item_id)
        if itype != "preference" or row_id is None:
            return {"ok": False, "error": f"Provide a valid preference ID like 'PR-1' (got '{item_id}')."}
        with self.memory._lock:
            with self.memory._db() as conn:
                before = self._row_dict(conn, "preference", row_id)
                if before is None:
                    return {"ok": False, "error": f"Preference '{item_id}' not found."}
                conn.execute("DELETE FROM learning_preferences WHERE id=?", (row_id,))
        pid_str = format_item_id("preference", row_id)
        self._log_event("preference", pid_str, "deleted", actor=actor, before=before, after={}, detail=f"Deleted {pid_str}")
        return {"ok": True, "item_id": pid_str, "deleted": True}

    # ── 5. Feedback Learning (Phase 4: categories, ref warnings, stats & rollback) ─

    def record_feedback(
        self,
        rating: int,
        task_text: str,
        *,
        outcome: str = "",
        note: str = "",
        app: str = "",
        item_ref: str = "",
        category: str = "general",
        actor: str = "cli",
    ) -> dict[str, Any]:
        r_val = 1 if int(rating) > 0 else -1
        ok_t, clean_t, err_t = _validate_safe_text(task_text, label="feedback task")
        if not ok_t:
            self._log_event("feedback", "FB-0", "blocked", actor=actor, detail=err_t)
            return {"ok": False, "error": err_t, "blocked": True}
        ok_n, clean_n, err_n = _validate_safe_text(note, label="feedback note", allow_empty=True)
        if not ok_n:
            self._log_event("feedback", "FB-0", "blocked", actor=actor, detail=err_n)
            return {"ok": False, "error": err_n, "blocked": True}
        cat = (category or "general").strip().lower()
        if cat not in _VALID_FEEDBACK_CATEGORIES:
            return {"ok": False, "error": f"Unsupported feedback category '{cat}'. Allowed: {', '.join(sorted(_VALID_FEEDBACK_CATEGORIES))}."}
        clean_ref = _clean_line(item_ref, max_len=24).upper()
        if clean_ref:
            ref_t, ref_id = parse_item_id(clean_ref)
            if ref_t is None or ref_id is None:
                return {"ok": False, "error": f"Invalid item_ref '{item_ref}'. Use AL-N, PT-N, FL-N, PR-N, or FB-N."}
            clean_ref = format_item_id(ref_t, ref_id)
        clean_out = redact_failure_text(outcome, max_chars=140)
        clean_app = redact_failure_text(app, max_chars=60)
        now = time.time()
        with self.memory._lock:
            with self.memory._db() as conn:
                cur = conn.execute(
                    "INSERT INTO learning_feedback(ts, task_text, outcome, rating, note, app, item_ref, status, category) "
                    "VALUES(?, ?, ?, ?, ?, ?, ?, 'pending', ?)",
                    (now, clean_t, clean_out, r_val, clean_n, clean_app, clean_ref, cat),
                )
                fid = int(cur.lastrowid)
                after = self._row_dict(conn, "feedback", fid)
        fid_str = format_item_id("feedback", fid)
        self._log_event("feedback", fid_str, "proposed", actor=actor, after=after, detail=f"rating={r_val:+d} [{cat}] {clean_t[:60]}")
        review_warning = ""
        if r_val < 0 and clean_ref:
            # Surface a non-mutating review warning in the audit log; never silently alter the referenced item.
            review_warning = f"Negative feedback linked to {clean_ref}; review recommended (item unchanged)."
            ref_t, _ = parse_item_id(clean_ref)
            if ref_t:
                self._log_event(ref_t, clean_ref, "needs_review", actor=actor, detail=f"Linked negative feedback {fid_str}: {clean_t[:60]}", mirror_audit=False)
        return {"ok": True, "item_id": fid_str, "review_warning": review_warning, "item": after}

    def record_user_correction(
        self,
        phrase: str,
        *,
        last_command: str = "",
        last_outcome: str = "",
        app: str = "",
        turn_id: str = "",
        actor: str = "voice",
    ) -> dict[str, Any]:
        """Record a negative voice/CLI follow-up ('galat', 'wrong', 'redo') as pending feedback (never auto-mutates)."""
        task_txt = (last_command or phrase or "").strip()[:160]
        note_bits = [f"user_correction='{str(phrase or '').strip()[:80]}'"]
        if turn_id:
            note_bits.append(f"turn_id={str(turn_id).strip()[:32]}")
        return self.record_feedback(
            -1,
            task_txt,
            outcome=last_outcome,
            note=" ".join(note_bits),
            app=app,
            category="accuracy",
            actor=actor,
        )

    def export_pattern_playbook_draft(
        self,
        item_id: str,
        *,
        playbooks_dir: Path | None = None,
        approve: bool = False,
    ) -> dict[str, Any]:
        """Convert a safe PT-N habit into a reviewable WorkflowRecorder-compatible draft playbook JSON."""
        from .workflow_recorder import WorkflowRecorder, approve_and_save_playbook

        itype, row_id = parse_item_id(item_id)
        if itype != "pattern" or row_id is None:
            return {"ok": False, "error": f"Expected pattern ID 'PT-N' (got '{item_id}')."}
        with self.memory._lock:
            with self.memory._db() as conn:
                row = self._row_dict(conn, "pattern", row_id)
        if row is None:
            return {"ok": False, "error": f"Pattern '{item_id}' not found."}
        seq = json.loads(str(row.get("sequence_json") or "[]"))
        rec = WorkflowRecorder()
        rec.start()
        for raw_step in seq:
            step_s = str(raw_step or "").strip()
            ok_s, clean_s, err_s = _is_safe_habit_step(step_s)
            if not ok_s:
                return {"ok": False, "error": err_s, "blocked": True}
            low_s = clean_s.lower()
            if low_s.startswith("open "):
                rec.record_action("open_app", {"app": clean_s[5:].strip()})
            elif "scroll down" in low_s:
                rec.record_action("scroll", {"dy": -4})
            elif "scroll up" in low_s:
                rec.record_action("scroll", {"dy": 4})
            else:
                rec.record_action("goal_task", {"goal": clean_s})
        rec.stop()
        pb_name = str(row.get("source_macro_key") or row.get("suggested_macro") or f"habit_{row_id}")
        draft = rec.build_draft_playbook(
            pb_name,
            description=str(row.get("description") or f"Promoted from {item_id}"),
            triggers=[pb_name.replace("_", " ")],
        )
        if not approve:
            return {"ok": True, "saved": False, "draft": draft, "message": "Draft ready (user approval required to save)."}
        ok_save, msg_save, path_save = approve_and_save_playbook(
            draft,
            approved_by_user=True,
            playbooks_dir=playbooks_dir,
        )
        return {
            "ok": ok_save,
            "saved": ok_save,
            "draft": draft,
            "path": str(path_save) if path_save else "",
            "message": msg_save,
        }

    def list_feedback(self, *, status: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        params: list[Any] = []
        where = ""
        if status:
            where = " WHERE status=?"
            params.append(status.strip().lower())
        params.append(max(1, min(200, int(limit))))
        with self.memory._lock:
            with self.memory._db() as conn:
                cur = conn.execute(f"SELECT * FROM learning_feedback{where} ORDER BY id DESC LIMIT ?", params)
                cols = [d[0] for d in cur.description]
                out = []
                for row in cur.fetchall():
                    d = dict(zip(cols, row))
                    d["item_id"] = format_item_id("feedback", int(d["id"]))
                    d["category"] = str(d.get("category") or "general")
                    rb = str(d.get("rollback_json") or "{}").strip()
                    d["rollback_available"] = bool(rb and rb != "{}")
                    out.append(d)
                return out

    def get_feedback_detail(self, item_id: str) -> dict[str, Any]:
        itype, row_id = parse_item_id(item_id)
        if itype != "feedback" or row_id is None:
            return {"ok": False, "error": f"Provide a valid feedback ID like 'FB-1' (got '{item_id}')."}
        fid_str = format_item_id("feedback", row_id)
        with self.memory._lock:
            with self.memory._db() as conn:
                row = self._row_dict(conn, "feedback", row_id)
                if row is None:
                    return {"ok": False, "error": f"Feedback '{fid_str}' not found."}
                ev_cur = conn.execute(
                    "SELECT ts, event, actor, detail FROM learning_events WHERE item_type='feedback' AND item_id=? ORDER BY id DESC LIMIT 20",
                    (fid_str,),
                )
                events = [{"ts": float(r[0]), "event": str(r[1]), "actor": str(r[2]), "detail": str(r[3])} for r in ev_cur.fetchall()]
        rb = str(row.get("rollback_json") or "{}").strip()
        row["rollback_available"] = bool(rb and rb != "{}")
        row["category"] = str(row.get("category") or "general")
        return {"ok": True, "item_id": fid_str, "item": row, "events": events, "rollback_available": row["rollback_available"]}

    def feedback_stats(self) -> dict[str, Any]:
        rows = self.list_feedback(limit=200)
        totals = {"total": len(rows), "positive": 0, "negative": 0, "pending": 0, "approved": 0, "rejected": 0, "rolled_back": 0}
        by_cat: Counter[str] = Counter()
        neg_tasks: Counter[str] = Counter()
        flagged_refs: Counter[str] = Counter()
        for r in rows:
            st = str(r.get("status") or "")
            if st in totals:
                totals[st] += 1
            by_cat[str(r.get("category") or "general")] += 1
            if int(r.get("rating") or 0) > 0:
                totals["positive"] += 1
            else:
                totals["negative"] += 1
                tk = _norm_key(str(r.get("task_text") or ""))
                if tk:
                    neg_tasks[tk] += 1
                ref = str(r.get("item_ref") or "").strip()
                if ref:
                    flagged_refs[ref] += 1
        recurring_disliked = [{"task": k, "negative_count": v} for k, v in neg_tasks.most_common(10) if v >= 2]
        refs = [{"item_ref": k, "negative_count": v} for k, v in flagged_refs.most_common(10)]
        return {
            "totals": totals,
            "by_category": dict(by_cat),
            "recurring_disliked": recurring_disliked,
            "flagged_refs": refs,
        }

    def format_approved_context(self, *, max_chars: int = 240) -> str:
        """Compact summary of approved preferences + feedback only (never pending/rejected)."""
        parts: list[str] = []
        prefs = self.list_preferences(status="approved", limit=8)
        if prefs:
            p_txt = "; ".join(f"{p['pref_type']}.{p['pref_key']}={p['pref_value']}" for p in prefs)
            parts.append(f"Approved preferences: {p_txt}")
        fbs = self.list_feedback(status="approved", limit=6)
        if fbs:
            pos = [f["task_text"][:32] for f in fbs if int(f["rating"]) > 0][:2]
            neg = [f["task_text"][:32] for f in fbs if int(f["rating"]) < 0][:2]
            fb_bits = []
            if pos:
                fb_bits.append("liked: " + ", ".join(pos))
            if neg:
                fb_bits.append("avoid: " + ", ".join(neg))
            if fb_bits:
                parts.append("Approved feedback: " + "; ".join(fb_bits))
        joined = " | ".join(parts)
        return joined[:max_chars] if len(joined) > max_chars else joined

    # ── 6. Unified Approve / Reject / Undo / Status / Review / Export ────────

    def approve_item(self, item_id: str, *, actor: str = "cli") -> dict[str, Any]:
        itype, row_id = parse_item_id(item_id)
        if itype is None or row_id is None:
            return {"ok": False, "error": f"Invalid learning ID '{item_id}'. Use AL-N, PT-N, FL-N, PR-N, or FB-N."}
        now = time.time()
        macro_saved_key = ""
        with self.memory._lock:
            with self.memory._db() as conn:
                before = self._row_dict(conn, itype, row_id)
                if before is None:
                    return {"ok": False, "error": f"Item '{item_id}' not found."}
                if str(before.get("status")) == "approved":
                    has_pending_update = (
                        itype == "pattern" and bool(str(before.get("suggested_update_json") or "").strip())
                    )
                    if not has_pending_update:
                        return {"ok": True, "item_id": before["item_id"], "status": "approved", "item": before, "message": "Already approved."}

                if itype == "alias":
                    ok_s, _, err_s = validate_source_phrase(str(before.get("source_phrase") or ""))
                    ok_t, _, err_t = validate_target_command(str(before.get("target_command") or ""))
                    if not (ok_s and ok_t):
                        return {"ok": False, "error": err_s or err_t, "blocked": True}
                    conn.execute("UPDATE learned_aliases SET status='approved', decided_at=?, rolled_back_at=NULL WHERE id=?", (now, row_id))

                elif itype == "pattern":
                    raw_upd = str(before.get("suggested_update_json") or "").strip()
                    if raw_upd:
                        seq = json.loads(raw_upd)
                    else:
                        seq = json.loads(str(before.get("sequence_json") or "[]"))
                    for s in seq:
                        ok_s, _, err_s = _is_safe_habit_step(str(s))
                        if not ok_s:
                            return {"ok": False, "error": err_s, "blocked": True}
                    trig = str(before.get("source_macro_key") or before.get("suggested_macro") or f"habit_{row_id}")
                    macro_saved_key = _norm_key(trig)
                    new_grp = _classify_workflow_group([str(s) for s in seq])
                    new_desc = str(before.get("description") or "") or _describe_workflow([str(s) for s in seq], new_grp)
                    conn.execute(
                        "UPDATE learning_patterns SET status='approved', macro_key=?, sequence_json=?, "
                        "workflow_group=?, description=?, outdated_reason='', suggested_update_json='', "
                        "decided_at=?, rolled_back_at=NULL WHERE id=?",
                        (macro_saved_key, json.dumps(seq, ensure_ascii=False), new_grp, new_desc, now, row_id),
                    )

                elif itype == "failure":
                    rec = str(before.get("recovery_command") or "").strip()
                    if not rec:
                        return {"ok": False, "error": f"Cannot approve '{item_id}': no recovery command proposed."}
                    if not int(before.get("recovery_verified") or 0):
                        return {"ok": False, "error": f"Cannot approve '{item_id}': recovery command is NOT verified yet."}
                    if not _is_trusted_origin(str(before.get("origin") or "cli")):
                        # Check individual solution origin too before refusing.
                        sols_chk = _decode_solutions(before.get("solutions_json"))
                        match_chk = next((s for s in sols_chk if _norm_key(str(s.get("fix_command") or "")) == _norm_key(rec)), None)
                        if match_chk is None or not _is_trusted_origin(str(match_chk.get("origin") or "untrusted")):
                            return {"ok": False, "error": f"Cannot approve '{item_id}': recovery origin is untrusted.", "blocked": True}
                    ok_r, _, err_r = validate_target_command(rec)
                    if not ok_r:
                        return {"ok": False, "error": err_r, "blocked": True}
                    snap = json.dumps(_failure_rollback_snapshot(before), ensure_ascii=False)[:6000]
                    sols = _decode_solutions(before.get("solutions_json"))
                    for s in sols:
                        if _norm_key(str(s.get("fix_command") or "")) == _norm_key(rec):
                            if not _is_trusted_origin(str(s.get("origin") or "cli")):
                                return {"ok": False, "error": f"Cannot approve '{item_id}': solution origin is untrusted.", "blocked": True}
                            s["status"] = "approved"
                    conn.execute(
                        "UPDATE learning_failures SET status='approved', decided_at=?, rolled_back_at=NULL, solutions_json=?, rollback_json=? WHERE id=?",
                        (now, json.dumps(sols, ensure_ascii=False)[:6000], snap, row_id),
                    )

                elif itype == "preference":
                    ok_p, _, _, _, err_p = _validate_preference(
                        str(before.get("pref_type") or ""),
                        str(before.get("pref_key") or ""),
                        str(before.get("pref_value") or ""),
                    )
                    if not ok_p:
                        return {"ok": False, "error": err_p, "blocked": True}
                    snap = self._pref_snapshot(before)
                    conn.execute(
                        "UPDATE learning_preferences SET status='approved', decided_at=?, rolled_back_at=NULL, updated_at=?, rollback_json=? WHERE id=?",
                        (now, now, snap, row_id),
                    )

                elif itype == "feedback":
                    snap = self._fb_snapshot(before)
                    conn.execute(
                        "UPDATE learning_feedback SET status='approved', decided_at=?, rolled_back_at=NULL, rollback_json=? WHERE id=?",
                        (now, snap, row_id),
                    )

                after = self._row_dict(conn, itype, row_id)

        if itype == "pattern" and macro_saved_key and after is not None:
            seq = json.loads(str(after.get("sequence_json") or "[]"))
            ok_m, msg_m = self.memory.save_macro(macro_saved_key, " and ".join(str(s) for s in seq))
            if not ok_m:
                # Roll back pattern approval cleanly if macro save refused.
                with self.memory._lock:
                    with self.memory._db() as conn:
                        conn.execute("UPDATE learning_patterns SET status='pending', macro_key='', decided_at=NULL WHERE id=?", (row_id,))
                return {"ok": False, "error": msg_m}

        fid_str = format_item_id(itype, row_id)
        self._log_event(itype, fid_str, "approved", actor=actor, before=before, after=after, detail=f"Approved {fid_str}")
        return {"ok": True, "item_id": fid_str, "status": "approved", "item": after}

    def defer_item(self, item_id: str, *, actor: str = "cli") -> dict[str, Any]:
        """Defer a learning proposal out of the active pending queue without deleting or approving it."""
        itype, row_id = parse_item_id(item_id)
        if itype is None or row_id is None:
            return {"ok": False, "error": f"Invalid learning ID '{item_id}'."}
        table = _TYPE_TO_TABLE[itype]
        now = time.time()
        with self.memory._lock:
            with self.memory._db() as conn:
                before = self._row_dict(conn, itype, row_id)
                if before is None:
                    return {"ok": False, "error": f"Item '{item_id}' not found."}
                if str(before.get("status")) == "approved":
                    return {"ok": False, "error": f"Item '{item_id}' is already approved; use undo/reject instead."}
                conn.execute(f"UPDATE {table} SET status='deferred', decided_at=? WHERE id=?", (now, row_id))
                after = self._row_dict(conn, itype, row_id)
        self._log_event(itype, item_id, "deferred", actor=actor, detail="Deferred out of active inbox.")
        return {"ok": True, "item_id": item_id, "status": "deferred", "item": after, "message": f"Deferred {item_id}."}

    def edit_alias_item(self, item_id: str, target_command: str, *, actor: str = "cli") -> dict[str, Any]:
        """Update a pending/deferred alias proposal's target command; stays pending for fresh approval."""
        itype, row_id = parse_item_id(item_id)
        if itype != "alias" or row_id is None:
            return {"ok": False, "error": "Only alias proposals (AL-N) support target editing."}
        ok_t, clean_t, err_t = validate_target_command(target_command)
        if not ok_t:
            return {"ok": False, "error": err_t, "blocked": True}
        with self.memory._lock:
            with self.memory._db() as conn:
                before = self._row_dict(conn, itype, row_id)
                if before is None:
                    return {"ok": False, "error": f"Item '{item_id}' not found."}
                conn.execute(
                    "UPDATE learned_aliases SET target_command=?, status='pending', decided_at=NULL WHERE id=?",
                    (clean_t, row_id),
                )
                after = self._row_dict(conn, itype, row_id)
        self._log_event("alias", item_id, "edited", actor=actor, detail=f"Updated target command to '{clean_t[:80]}' (remains pending).")
        return {"ok": True, "item_id": item_id, "status": "pending", "item": after, "message": f"Updated {item_id} (still pending approval)."}

    def reject_item(self, item_id: str, *, actor: str = "cli") -> dict[str, Any]:
        itype, row_id = parse_item_id(item_id)
        if itype is None or row_id is None:
            return {"ok": False, "error": f"Invalid learning ID '{item_id}'."}
        table = _TYPE_TO_TABLE[itype]
        now = time.time()
        with self.memory._lock:
            with self.memory._db() as conn:
                before = self._row_dict(conn, itype, row_id)
                if before is None:
                    return {"ok": False, "error": f"Item '{item_id}' not found."}
                if itype == "failure":
                    snap = json.dumps(_failure_rollback_snapshot(before), ensure_ascii=False)[:6000]
                    sols = _decode_solutions(before.get("solutions_json"))
                    rec = str(before.get("recovery_command") or "").strip()
                    for s in sols:
                        if rec and _norm_key(str(s.get("fix_command") or "")) == _norm_key(rec):
                            s["status"] = "rejected"
                    conn.execute(
                        "UPDATE learning_failures SET status='rejected', decided_at=?, solutions_json=?, rollback_json=? WHERE id=?",
                        (now, json.dumps(sols, ensure_ascii=False)[:6000], snap, row_id),
                    )
                elif itype == "preference":
                    conn.execute(
                        "UPDATE learning_preferences SET status='rejected', decided_at=?, updated_at=?, rollback_json=? WHERE id=?",
                        (now, now, self._pref_snapshot(before), row_id),
                    )
                elif itype == "feedback":
                    conn.execute(
                        "UPDATE learning_feedback SET status='rejected', decided_at=?, rollback_json=? WHERE id=?",
                        (now, self._fb_snapshot(before), row_id),
                    )
                else:
                    conn.execute(f"UPDATE {table} SET status='rejected', decided_at=? WHERE id=?", (now, row_id))
                after = self._row_dict(conn, itype, row_id)
        fid_str = format_item_id(itype, row_id)
        self._log_event(itype, fid_str, "rejected", actor=actor, before=before, after=after, detail=f"Rejected {fid_str}")
        return {"ok": True, "item_id": fid_str, "status": "rejected", "item": _hydrate_failure_row(after) if (itype == "failure" and after) else after}

    def undo_item(self, item_id: str, *, actor: str = "cli") -> dict[str, Any]:
        """Roll back an approved/rejected learning item safely, restoring failure snapshot or removing macro."""
        itype, row_id = parse_item_id(item_id)
        if itype is None or row_id is None:
            return {"ok": False, "error": f"Invalid learning ID '{item_id}'."}
        table = _TYPE_TO_TABLE[itype]
        now = time.time()
        removed_macro = ""
        restored_from_snapshot = False
        os_rollback_note = ""
        with self.memory._lock:
            with self.memory._db() as conn:
                before = self._row_dict(conn, itype, row_id)
                if before is None:
                    return {"ok": False, "error": f"Item '{item_id}' not found."}
                if itype == "pattern" and before.get("macro_key"):
                    mkey = str(before["macro_key"])
                    seq = json.loads(str(before.get("sequence_json") or "[]"))
                    expected_val = " and ".join(str(s) for s in seq)
                    cur_m = conn.execute("SELECT value FROM facts WHERE category='macro' AND key=?", (mkey,)).fetchone()
                    if cur_m and str(cur_m[0]) == expected_val:
                        conn.execute("DELETE FROM facts WHERE category='macro' AND key=?", (mkey,))
                        removed_macro = mkey
                if itype == "failure":
                    snap = _decode_json_dict(before.get("rollback_json"))
                    if snap and "status" in snap:
                        conn.execute(
                            "UPDATE learning_failures SET status=?, recovery_command=?, recovery_verified=?, "
                            "verified_at=?, decided_at=?, rolled_back_at=?, success_count=?, failure_count=?, "
                            "confidence=?, solutions_json=?, last_outcome=?, rollback_json='{}' WHERE id=?",
                            (
                                str(snap.get("status") or "pending"),
                                str(snap.get("recovery_command") or ""),
                                1 if snap.get("recovery_verified") else 0,
                                snap.get("verified_at"),
                                snap.get("decided_at"),
                                now,
                                int(snap.get("success_count") or 0),
                                int(snap.get("failure_count") or 0),
                                float(snap.get("confidence") or 0.0),
                                str(snap.get("solutions_json") or "[]"),
                                str(snap.get("last_outcome") or ""),
                                row_id,
                            ),
                        )
                        restored_from_snapshot = True
                    else:
                        conn.execute("UPDATE learning_failures SET status='rolled_back', rolled_back_at=? WHERE id=?", (now, row_id))
                    os_rollback_note = "Rule state reverted; any external OS/app action already run is not automatically undone."
                elif itype == "preference":
                    snap = _decode_json_dict(before.get("rollback_json"))
                    if snap and "status" in snap:
                        conn.execute(
                            "UPDATE learning_preferences SET pref_value=?, description=?, reason=?, status=?, "
                            "decided_at=?, rolled_back_at=?, updated_at=?, rollback_json='{}' WHERE id=?",
                            (
                                str(snap.get("pref_value") or before.get("pref_value") or ""),
                                str(snap.get("description") or ""),
                                str(snap.get("reason") or ""),
                                str(snap.get("status") or "pending"),
                                snap.get("decided_at"),
                                now,
                                now,
                                row_id,
                            ),
                        )
                        restored_from_snapshot = True
                    else:
                        conn.execute("UPDATE learning_preferences SET status='rolled_back', rolled_back_at=?, updated_at=? WHERE id=?", (now, now, row_id))
                elif itype == "feedback":
                    snap = _decode_json_dict(before.get("rollback_json"))
                    if snap and "status" in snap:
                        conn.execute(
                            "UPDATE learning_feedback SET status=?, decided_at=?, rolled_back_at=?, rollback_json='{}' WHERE id=?",
                            (str(snap.get("status") or "pending"), snap.get("decided_at"), now, row_id),
                        )
                        restored_from_snapshot = True
                    else:
                        conn.execute("UPDATE learning_feedback SET status='rolled_back', rolled_back_at=? WHERE id=?", (now, row_id))
                else:
                    conn.execute(f"UPDATE {table} SET status='rolled_back', rolled_back_at=? WHERE id=?", (now, row_id))
                after = self._row_dict(conn, itype, row_id)
        fid_str = format_item_id(itype, row_id)
        final_status = str(after.get("status") if after else "rolled_back")
        det = f"Rolled back {fid_str}"
        if removed_macro:
            det += f" (removed macro '{removed_macro}')"
        elif restored_from_snapshot:
            det += f" (restored prior state={final_status})"
        self._log_event(itype, fid_str, "rolled_back", actor=actor, before=before, after=after, detail=det)
        return {
            "ok": True,
            "item_id": fid_str,
            "status": final_status,
            "removed_macro": removed_macro,
            "restored_from_snapshot": restored_from_snapshot,
            "os_rollback_note": os_rollback_note,
            "item": _hydrate_failure_row(after) if (itype == "failure" and after) else after,
        }

    def status_summary(self) -> dict[str, Any]:
        summary: dict[str, Any] = {}
        with self.memory._lock:
            with self.memory._db() as conn:
                for itype, table in _TYPE_TO_TABLE.items():
                    counts = {"pending": 0, "approved": 0, "rejected": 0, "rolled_back": 0}
                    for st, cnt in conn.execute(f"SELECT status, COUNT(*) FROM {table} GROUP BY status").fetchall():
                        key = str(st)
                        if key in counts:
                            counts[key] = int(cnt)
                    summary[itype] = counts
                ev_cnt = conn.execute("SELECT COUNT(*) FROM learning_events").fetchone()
                summary["audit_events"] = int(ev_cnt[0]) if ev_cnt else 0
                out_h = conn.execute("SELECT COUNT(*) FROM learning_patterns WHERE outdated_reason!=''").fetchone()
                rec_f = conn.execute("SELECT COUNT(*) FROM learning_failures WHERE occurrences>=2").fetchone()
                ver_f = conn.execute("SELECT COUNT(*) FROM learning_failures WHERE recovery_verified=1").fetchone()
                summary["outdated_habits"] = int(out_h[0]) if out_h else 0
                summary["recurring_failures"] = int(rec_f[0]) if rec_f else 0
                summary["verified_fixes"] = int(ver_f[0]) if ver_f else 0
        return summary

    def resolve_runtime_defaults(self) -> dict[str, Any]:
        """Return safe, approved, re-validated runtime defaults (never touches secrets or security policies)."""
        grouped = self.resolve_approved_preferences()
        out: dict[str, Any] = {}
        mode = grouped.get("model", {}).get("mode", "").lower()
        if mode in _VALID_MODEL_MODES:
            out["model_mode"] = mode
        lang = grouped.get("language", {}).get("default", "").lower()
        if lang in _VALID_LANG_VALUES:
            out["language"] = lang
        voice_grp = grouped.get("voice", {})
        for vkey in ("speak_replies", "ptt_enabled", "double_space"):
            if vkey in voice_grp:
                lv = voice_grp[vkey].strip().lower()
                if lv in {"1", "true", "on", "yes"}:
                    out[vkey] = True
                elif lv in {"0", "false", "off", "no"}:
                    out[vkey] = False
        return out

    def _scan_utterance_misses(self, *, limit: int = 10) -> list[dict[str, str]]:
        if not self.utterances_path.is_file():
            return []
        misses: list[dict[str, str]] = []
        seen: set[str] = set()
        try:
            lines = self.utterances_path.read_text(encoding="utf-8", errors="ignore").splitlines()[-150:]
            for line in reversed(lines):
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if rec.get("status") not in {"not_understood", "unclear"}:
                    continue
                utt = _clean_line(str(rec.get("utterance") or ""), max_len=120)
                if not utt or utt.lower() in seen or is_sensitive_memory("utterance", utt):
                    continue
                seen.add(utt.lower())
                misses.append({"dt": str(rec.get("dt") or ""), "status": str(rec.get("status") or ""), "utterance": scrub_secrets(utt)})
                if len(misses) >= limit:
                    break
        except Exception:
            return []
        return misses

    def review_queue(self, *, scan_habits_now: bool = True) -> dict[str, Any]:
        if scan_habits_now:
            self.scan_habits()
        fb_st = self.feedback_stats()
        return {
            "status": self.status_summary(),
            "pending_aliases": self.list_corrections(status="pending", limit=25),
            "pending_patterns": self.list_patterns(status="pending", limit=25),
            "outdated_habits": self.list_patterns(outdated_only=True, limit=25),
            "pending_failures": self.list_failures(status="pending", limit=25),
            "recurring_failures": self.list_failures(recurring_only=True, limit=25),
            "pending_preferences": self.list_preferences(status="pending", limit=25),
            "pending_feedback": self.list_feedback(status="pending", limit=25),
            "feedback_warnings": {
                "recurring_disliked": fb_st["recurring_disliked"],
                "flagged_refs": fb_st["flagged_refs"],
            },
            "recent_missed_utterances": self._scan_utterance_misses(limit=10),
        }

    def export_learning(self, out_path: str | Path | None = None) -> dict[str, Any]:
        payload = {
            "version": "0.4.0",
            "exported_at": time.time(),
            "status": self.status_summary(),
            "learned_aliases": self.list_corrections(limit=200),
            "learning_patterns": self.list_patterns(limit=200),
            "learning_failures": self.list_failures(limit=200),
            "learning_preferences": self.list_preferences(limit=200),
            "learning_feedback": self.list_feedback(limit=200),
        }
        with self.memory._lock:
            with self.memory._db() as conn:
                cur = conn.execute("SELECT * FROM learning_events ORDER BY id DESC LIMIT 200")
                cols = [d[0] for d in cur.description]
                payload["learning_events"] = [dict(zip(cols, r)) for r in cur.fetchall()]
        safe_json = scrub_secrets(json.dumps(payload, indent=2, ensure_ascii=False))
        if out_path is not None and str(out_path).strip():
            dest = Path(str(out_path)).expanduser().resolve()
            low = str(dest).lower()
            for bad in (".ssh", ".aws", ".gnupg", ".gemini\\config", "c:\\windows", ".env", "memory.sqlite", ".py"):
                if bad in low and not str(dest).lower().endswith(".json"):
                    return {"ok": False, "error": f"Refused export path '{dest}'."}
                if bad in low and bad != ".py":
                    return {"ok": False, "error": f"Refused export path '{dest}'."}
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(safe_json + "\n", encoding="utf-8")
            return {"ok": True, "path": str(dest), "data": json.loads(safe_json)}
        return {"ok": True, "path": "", "data": json.loads(safe_json)}
