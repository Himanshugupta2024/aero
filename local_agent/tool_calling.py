"""Native tool-calling schema builders, validation, and top-k skill retrieval (Phase 6).

Supports OpenAI-compatible (Groq, Ollama) and Gemini functionDeclaration schemas with
deterministic name encoding ('files.list' <-> 'files__list') so dotted skill names
always satisfy provider identifier rules.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .skill_registry import validate_skill_inputs

TOOL_RETRIEVAL_THRESHOLD = 100
DEFAULT_TOP_K_SKILLS = 16

_SCHEMA_TYPE_MAP: dict[str, dict[str, Any]] = {
    "str": {"type": "string"},
    "string": {"type": "string"},
    "path": {"type": "string"},
    "int": {"type": "integer"},
    "integer": {"type": "integer"},
    "float": {"type": "number"},
    "number": {"type": "number"},
    "bool": {"type": "boolean"},
    "boolean": {"type": "boolean"},
    "list": {"type": "array", "items": {"type": "string"}},
    "dict": {"type": "object"},
}

_GROUP_KEYWORDS: dict[str, frozenset[str]] = {
    "files": frozenset({
        "file", "files", "folder", "folders", "dir", "directory",
        "download", "downloads", "document", "documents", "organize", "sort",
        "largest", "big", "move", "copy", "rename", "trash", "delete",
        "read", "write", "save", "list", "stat", "disk",
        "zip", "unzip", "extract", "archive", "duplicate", "duplicates",
        "modified", "newest", "oldest", "recent", "count", "extension",
        "screenshot", "screenshots", "pdf", "csv", "invoice",
        "banao", "mkdir", "badi", "bada", "sabse", "dhoondho", "dhundho",
        "hatao", "mitao", "sajao", "phail", "fail", "fayal", "pholdar",
    }),
    "desktop": frozenset({
        "open", "app", "close", "focus", "window", "windows", "notepad", "chrome", "vscode",
        "type", "click", "scroll", "hotkey", "shortcut", "volume", "mute", "unmute",
        "brightness", "clipboard", "screen", "media", "play", "pause", "next", "prev",
        "awaaz", "aawaz", "awaz", "sound", "kholo", "khol", "band", "kam", "badhao", "tez",
    }),
    "coding": frozenset({"code", "coding", "bug", "fix", "test", "tests", "repo", "project", "branch", "worktree", "diff", "commit", "ide", "antigravity", "lint", "python"}),
    "git": frozenset({"git", "repo", "commit", "branch", "diff", "status", "log"}),
    "browser": frozenset({"browser", "url", "web", "website", "page", "login", "auth", "chrome", "tab"}),
    "jobs": frozenset({"job", "jobs", "resume", "ats", "linkedin", "naukri", "indeed", "apply", "autoapply", "recruiter", "cover", "shortlist", "career", "naukri"}),
    "email": frozenset({"email", "mail", "gmail", "inbox", "reply", "recipient", "draft"}),
    "office": frozenset({"pdf", "doc", "docx", "word", "ppt", "pptx", "slide", "excel", "xlsx", "report", "image", "banner", "canva"}),
    "research": frozenset({"research", "news", "headline", "social", "post", "chatgpt", "topic", "summary"}),
    "calendar": frozenset({"calendar", "event", "meeting", "schedule", "today", "tomorrow", "aaj", "kal"}),
    "data": frozenset({"csv", "xlsx", "table", "data", "summary", "stats"}),
    "mcp": frozenset({"mcp", "server", "servers"}),
    "undo": frozenset({"undo", "revert", "rollback", "restore", "wapas"}),
}

_HINGLISH_SYNONYMS: dict[str, tuple[str, ...]] = {
    "awaz": ("volume", "audio", "sound"),
    "aawaz": ("volume", "audio", "sound"),
    "awaaz": ("volume", "audio", "sound"),
    "sound": ("volume", "audio"),
    "kam": ("down", "decrease", "lower"),
    "dheere": ("down", "decrease"),
    "ghatao": ("down", "decrease"),
    "badhao": ("up", "increase"),
    "tez": ("up", "increase"),
    "band": ("close", "mute"),
    "kholo": ("open", "launch"),
    "khol": ("open", "launch"),
    "chalao": ("open", "play"),
    "banao": ("mkdir", "create", "new"),
    "bana": ("mkdir", "create"),
    "banado": ("mkdir", "create"),
    "badi": ("largest", "biggest"),
    "bari": ("largest", "biggest"),
    "bada": ("largest", "biggest"),
    "bade": ("largest", "biggest"),
    "sabse": ("largest", "top"),
    "dhoondho": ("find", "search", "list"),
    "dhundho": ("find", "search", "list"),
    "khojo": ("find", "search"),
    "dikhao": ("list", "find", "show"),
    "batao": ("list", "show", "status"),
    "hatao": ("trash", "delete", "remove"),
    "mitao": ("trash", "delete"),
    "saaf": ("trash", "delete", "sort"),
    "sajao": ("sort", "organize"),
    "vyavasthit": ("sort", "organize"),
    "wapas": ("undo", "revert", "restore"),
    "fayal": ("file", "files"),
    "fail": ("file", "files"),
    "phail": ("file", "files"),
    "pholdar": ("folder", "directory"),
    "daunalod": ("downloads", "download"),
    "daunlod": ("downloads", "download"),
    "duplikeet": ("duplicate", "duplicates"),
    "jodo": ("zip", "archive"),
    "sankuchit": ("zip", "compress"),
    "sort": ("sort", "organize"),
    "organize": ("sort", "organize"),
    "delete": ("trash", "delete"),
    "create": ("mkdir", "create"),
    "folders": ("folder", "mkdir"),
    "folder": ("folder", "directory"),
    "ss": ("screenshot",),
    "timer": ("timer", "reminder", "alarm"),
}

_TOKEN_RE = re.compile(r"[a-z0-9_]{2,}")


def encode_tool_name(skill_name: str) -> str:
    """Encode dotted SkillRegistry names safely for Gemini/OpenAI function identifiers."""
    clean = re.sub(r"[^a-zA-Z0-9._-]", "_", str(skill_name or "").strip())
    return clean.replace(".", "__")[:64]


def decode_tool_name(tool_name: str, *, allowed_names: set[str] | None = None) -> str:
    raw = str(tool_name or "").strip()
    if allowed_names and raw in allowed_names:
        return raw
    dotted = raw.replace("__", ".")
    if allowed_names and dotted in allowed_names:
        return dotted
    return dotted if "__" in raw else raw


def skill_to_json_schema(spec: dict[str, Any]) -> dict[str, Any]:
    props: dict[str, Any] = {}
    p_desc = spec.get("param_descriptions") or {}
    for k, tname in (spec.get("input_schema") or {}).items():
        base = dict(_SCHEMA_TYPE_MAP.get(str(tname).lower(), {"type": "string"}))
        desc = str(p_desc.get(str(k)) or "").strip()
        if desc:
            base["description"] = desc[:160]
        props[str(k)] = base
    req = [str(r) for r in (spec.get("required_inputs") or []) if str(r) in props]
    schema: dict[str, Any] = {"type": "object", "properties": props}
    if req:
        schema["required"] = req
    return schema


def build_openai_tools(specs: list[dict[str, Any]], *, include_control: bool = True) -> list[dict[str, Any]]:
    """Build OpenAI-compatible tools array (Groq & Ollama /api/chat)."""
    tools: list[dict[str, Any]] = []
    for sp in specs:
        tools.append({
            "type": "function",
            "function": {
                "name": encode_tool_name(sp["name"]),
                "description": f"[{sp.get('permission_tier', 'readonly')}] {str(sp.get('description') or sp['name'])[:180]}",
                "parameters": skill_to_json_schema(sp),
            },
        })
    if include_control:
        tools.append({
            "type": "function",
            "function": {
                "name": "aero__done",
                "description": "Finish only after verified evidence satisfies the goal.",
                "parameters": {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]},
            },
        })
        tools.append({
            "type": "function",
            "function": {
                "name": "aero__ask_user",
                "description": "Ask the user for clarification or approval when blocked.",
                "parameters": {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]},
            },
        })
    return tools


def build_gemini_tools(specs: list[dict[str, Any]], *, include_control: bool = True) -> list[dict[str, Any]]:
    """Build Gemini functionDeclarations payload."""
    decls: list[dict[str, Any]] = []
    for sp in specs:
        decls.append({
            "name": encode_tool_name(sp["name"]),
            "description": f"[{sp.get('permission_tier', 'readonly')}] {str(sp.get('description') or sp['name'])[:180]}",
            "parameters": skill_to_json_schema(sp),
        })
    if include_control:
        decls.append({
            "name": "aero__done",
            "description": "Finish only after verified evidence satisfies the goal.",
            "parameters": {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]},
        })
        decls.append({
            "name": "aero__ask_user",
            "description": "Ask the user for clarification or approval when blocked.",
            "parameters": {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]},
        })
    return [{"functionDeclarations": decls}] if decls else []


def _expand_query_tokens(query: str) -> set[str]:
    """Normalize EN / Romanized Hinglish / Devanagari queries into expanded ASCII retrieval tokens."""
    raw = str(query or "")
    norm = raw.lower()
    if any("\u0900" <= ch <= "\u097f" for ch in raw):
        try:
            from .router_lexicon import hindi_to_hinglish

            norm = f"{norm} {hindi_to_hinglish(raw, romanize_unknown=True).lower()}"
        except Exception:
            pass
    base_toks = set(_TOKEN_RE.findall(norm))
    expanded = set(base_toks)
    for tok in base_toks:
        syns = _HINGLISH_SYNONYMS.get(tok)
        if syns:
            expanded.update(syns)
    return expanded


def retrieve_top_k_skills(
    query: str,
    registry: Any,
    *,
    k: int = DEFAULT_TOP_K_SKILLS,
    threshold: int = TOOL_RETRIEVAL_THRESHOLD,
    always_include: tuple[str, ...] = ("files.list", "files.read", "files.write", "desktop.open_app"),
) -> list[dict[str, Any]]:
    """Return all skills when registry <= threshold, else top-k most relevant skills."""
    all_specs = list(registry.list_specs()) if registry is not None else []
    if len(all_specs) <= threshold:
        return all_specs
    q_toks = _expand_query_tokens(query)
    boosted_groups = {
        grp
        for grp, words in _GROUP_KEYWORDS.items()
        if q_toks & words
    }
    scored: list[tuple[float, dict[str, Any]]] = []
    for sp in all_specs:
        name = str(sp.get("name") or "")
        grp = str(sp.get("group") or "")
        desc = str(sp.get("description") or "")
        arg_keys = " ".join((sp.get("input_schema") or {}).keys())
        name_toks = set(_TOKEN_RE.findall(name.replace(".", " ").replace("_", " ").lower()))
        bag = set(_TOKEN_RE.findall(f"{name.replace('.', ' ')} {grp} {desc} {arg_keys}".lower()))
        score = float(len(q_toks & bag)) * 2.0
        # Exact skill-verb match tie-break ensures e.g. files.mkdir / desktop.volume / files.apply_sort rank first.
        exact_name_hits = len(q_toks & (name_toks - {grp.lower()}))
        if exact_name_hits:
            score += 1.5 * float(exact_name_hits)
        if grp in boosted_groups:
            score += 2.5
            # Prefer native '<group>.*' skills over helper namespaces parked in the same group.
            if name.startswith(f"{grp}."):
                score += 0.2
        if name in always_include:
            score += 0.35
        if sp.get("permission_tier") == "readonly":
            score += 0.1
        scored.append((score, sp))
    scored.sort(key=lambda x: (-x[0], str(x[1].get("name") or "")))
    cap = max(1, min(32, int(k)))
    return [sp for _s, sp in scored[:cap]]


def normalize_tool_call_to_decision(
    fn_name: str,
    raw_args: Any,
    *,
    allowed_names: set[str],
) -> dict[str, Any] | None:
    """Convert a native provider function call into Aero's canonical agentic decision dict."""
    if isinstance(raw_args, str):
        try:
            args_d = json.loads(raw_args) if raw_args.strip() else {}
        except Exception:
            return None
    elif isinstance(raw_args, dict):
        args_d = dict(raw_args)
    else:
        return None

    low_fn = str(fn_name or "").strip().lower()
    if low_fn == "aero__done":
        return {"decision": "done", "summary": str(args_d.get("summary") or "Completed.")}
    if low_fn == "aero__ask_user":
        return {"decision": "ask_user", "question": str(args_d.get("question") or "Clarification needed.")}
    skill_name = decode_tool_name(fn_name, allowed_names=allowed_names)
    if skill_name not in allowed_names:
        return None
    return {"decision": "call", "skill": skill_name, "params": args_d, "reason": f"tool_call:{skill_name}"}


def validate_decision_schema(
    obj: Any,
    *,
    registry: Any = None,
    allowed_names: set[str] | None = None,
) -> tuple[bool, str]:
    if not isinstance(obj, dict):
        return False, "Decision must be a JSON object."
    dec = str(obj.get("decision") or "").strip().lower()
    if dec == "done":
        if not str(obj.get("summary") or "").strip():
            return False, "Decision 'done' requires non-empty 'summary'."
        return True, "ok"
    if dec == "ask_user":
        if not str(obj.get("question") or "").strip():
            return False, "Decision 'ask_user' requires non-empty 'question'."
        return True, "ok"
    if dec != "call":
        return False, f"Decision must be 'call', 'done', or 'ask_user' (got '{dec}')."
    sk = str(obj.get("skill") or "").strip()
    if not sk:
        return False, "Decision 'call' requires non-empty 'skill'."
    if allowed_names is not None and sk not in allowed_names:
        return False, f"Skill '{sk}' is not in the allowed registry."
    params = obj.get("params")
    if params is None:
        params = {}
    if not isinstance(params, dict):
        return False, "Decision 'params' must be an object."
    if registry is not None:
        sp = registry.get(sk)
        if sp is None:
            return False, f"Unregistered skill '{sk}'."
        return validate_skill_inputs(sp, params)
    return True, "ok"
