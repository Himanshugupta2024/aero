"""Universal website search URL builder & Web-AI task helpers (India-first, zero deps).

Worker contract:
- Goal: Build direct search URLs for known sites and extract safe prompts for Web-AI apps.
- Inputs: (site, query) or natural voice text.
- Outputs: Structured dicts with ok/site/url/mode.
- Constraints: http(s) URLs only, URL-encoded queries, never submits login/payment forms.
- Failure cases: Unknown domain returns Google site-search URL or ok=False.
"""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import quote_plus, urlparse

SITE_SEARCH_MAP: dict[str, str] = {
    "youtube": "https://www.youtube.com/results?search_query={q}",
    "google": "https://www.google.com/search?q={q}",
    "amazon": "https://www.amazon.in/s?k={q}",
    "flipkart": "https://www.flipkart.com/search?q={q}",
    "myntra": "https://www.myntra.com/{q_slug}",
    "github": "https://github.com/search?q={q}&type=repositories",
    "stackoverflow": "https://stackoverflow.com/search?q={q}",
    "linkedin": "https://www.linkedin.com/jobs/search/?keywords={q}",
    "naukri": "https://www.naukri.com/{q_slug}-jobs",
    "internshala": "https://internshala.com/internships/keywords-{q_slug}/",
    "indeed": "https://in.indeed.com/jobs?q={q}",
    "wikipedia": "https://en.wikipedia.org/w/index.php?search={q}",
    "reddit": "https://www.reddit.com/search/?q={q}",
    "maps": "https://www.google.com/maps/search/{q}",
}

SITE_ALIASES: dict[str, str] = {
    "yt": "youtube",
    "you tube": "youtube",
    "google maps": "maps",
    "amazon.in": "amazon",
    "amazon india": "amazon",
    "flipkart.com": "flipkart",
    "myntra.com": "myntra",
    "git hub": "github",
    "github.com": "github",
    "stack overflow": "stackoverflow",
    "stackoverflow.com": "stackoverflow",
    "linked in": "linkedin",
    "linkedin.com": "linkedin",
    "naukri.com": "naukri",
    "internshala.com": "internshala",
    "in.indeed.com": "indeed",
    "indeed.com": "indeed",
    "wiki": "wikipedia",
    "wikipedia.org": "wikipedia",
    "reddit.com": "reddit",
    "google.com": "google",
    "youtube.com": "youtube",
}

KNOWN_AI_WEB_APPS: dict[str, str] = {
    "gemini": "https://gemini.google.com",
    "google gemini": "https://gemini.google.com",
    "gemini ai": "https://gemini.google.com",
    "chatgpt": "https://chatgpt.com",
    "chat gpt": "https://chatgpt.com",
    "chatgpt web": "https://chatgpt.com",
    "openai chatgpt": "https://chatgpt.com",
    "claude": "https://claude.ai",
    "claude ai": "https://claude.ai",
    "anthropic claude": "https://claude.ai",
    "perplexity": "https://www.perplexity.ai",
    "perplexity ai": "https://www.perplexity.ai",
    "copilot": "https://copilot.microsoft.com",
    "bing copilot": "https://copilot.microsoft.com",
    "microsoft copilot": "https://copilot.microsoft.com",
    "grok": "https://grok.com",
    "meta ai": "https://www.meta.ai",
    "notebooklm": "https://notebooklm.google.com",
    "notebook lm": "https://notebooklm.google.com",
    "canva": "https://www.canva.com",
}

_AI_HOST_SUBSTRS = (
    "gemini.google.com",
    "chatgpt.com",
    "claude.ai",
    "perplexity.ai",
    "copilot.microsoft.com",
    "grok.com",
    "meta.ai",
)


def _slugify(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return s[:64] or "search"


def normalize_site_key(site: str) -> str:
    raw = " ".join((site or "").lower().split()).strip(" .,-/")
    if not raw:
        return ""
    if raw in SITE_SEARCH_MAP:
        return raw
    if raw in SITE_ALIASES:
        return SITE_ALIASES[raw]
    bare = re.sub(r"^(?:https?://)?(?:www\.)?", "", raw).strip("/")
    bare = re.sub(r"\s+(?:site|website|app|page)$", "", bare).strip()
    if bare in SITE_ALIASES:
        return SITE_ALIASES[bare]
    head = bare.split(".")[0]
    if head in SITE_SEARCH_MAP:
        return head
    return bare


def is_ai_web_url(url: str) -> bool:
    try:
        host = (urlparse(url or "").hostname or "").lower()
    except Exception:
        return False
    return any(h in host for h in _AI_HOST_SUBSTRS)


def resolve_ai_web_app(name: str) -> tuple[str, str] | None:
    """Resolve an AI web app name/alias to (canonical_label, url) or None."""
    q = " ".join((name or "").lower().split()).strip(" .,!?;:")
    q = re.sub(r"^(?:the|my|on|in|using)\s+", "", q).strip()
    q = re.sub(r"\s+(?:site|website|web|app|page|browser)$", "", q).strip()
    if q in KNOWN_AI_WEB_APPS:
        return q, KNOWN_AI_WEB_APPS[q]
    stripped = re.sub(r"^(?:google|openai|anthropic|microsoft)\s+", "", q).strip()
    if stripped in KNOWN_AI_WEB_APPS:
        return stripped, KNOWN_AI_WEB_APPS[stripped]
    return None


def build_site_search_url(site: str, query: str) -> dict[str, Any]:
    """Build a direct safe search URL for a known site, or Google site: fallback for a domain."""
    q_clean = " ".join((query or "").split()).strip()
    if not q_clean:
        return {"ok": False, "site": site, "url": "", "mode": "", "error": "Missing search query."}
    key = normalize_site_key(site)
    if not key:
        return {"ok": False, "site": "", "url": "", "mode": "", "error": "Missing website name."}
    tmpl = SITE_SEARCH_MAP.get(key)
    if tmpl:
        url = tmpl.format(q=quote_plus(q_clean), q_slug=_slugify(q_clean))
        return {"ok": True, "site": key, "query": q_clean, "url": url, "mode": "direct_url"}
    # Domain fallback (e.g. "docs.python.org") -> safe Google site-scoped query
    if re.match(r"^[a-z0-9.-]+\.[a-z]{2,}$", key):
        g_url = f"https://www.google.com/search?q={quote_plus(f'site:{key} {q_clean}')}"
        return {"ok": True, "site": key, "query": q_clean, "url": g_url, "mode": "google_site_fallback"}
    return {
        "ok": False,
        "site": key,
        "query": q_clean,
        "url": "",
        "mode": "cdp_search",
        "error": f"No direct search template for '{site}'.",
    }


def normalize_web_ai_prompt(raw_task: str, *, verb: str = "") -> str:
    """Turn a terse extracted phrase (e.g. 'car image') into a clean prompt."""
    body = " ".join((raw_task or "").split()).strip(" .,!?;:")
    if not body:
        return ""
    v = (verb or "").strip().lower()
    if v in {"generate", "create", "draw", "make", "banao", "bana"}:
        if not re.match(r"^(?:generate|create|draw|make)\b", body, re.I):
            return f"Generate {body}"
    elif v in {"write", "draft", "likho", "likhwao"}:
        if not re.match(r"^(?:write|draft)\b", body, re.I):
            return f"Write {body}"
    return body
