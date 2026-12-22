"""Built-in Google News RSS reader (zero deps, no confirmation prompt, no hallucination)."""

from __future__ import annotations

import re
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any
from urllib.parse import quote_plus

_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Aero/0.3"}
_SOURCE_SPLIT_RE = re.compile(r"\s+[-–—]\s+([^–—-]{2,48})$")


def build_google_news_url(query: str = "", *, lang: str = "en") -> str:
    """Return Google News India RSS URL for Hindi or English headlines / topic search."""
    q = " ".join((query or "").split()).strip()
    is_hi = (lang or "").lower().startswith("hi")
    params = "hl=hi&gl=IN&ceid=IN:hi" if is_hi else "hl=en-IN&gl=IN&ceid=IN:en"
    if q:
        return f"https://news.google.com/rss/search?q={quote_plus(q)}&{params}"
    return f"https://news.google.com/rss?{params}"


_MAX_RSS_BYTES = 2 * 1024 * 1024
_XML_UNSAFE_RE = re.compile(rb"<!(?:DOCTYPE|ENTITY)\b", re.I)


def parse_google_news_xml(raw_xml: bytes | str, *, limit: int = 5) -> list[dict[str, str]]:
    """Parse RSS XML bytes/text into concise headline dicts with size and XXE/DOCTYPE guards."""
    cap = max(1, min(10, int(limit or 5)))
    data = raw_xml.encode("utf-8") if isinstance(raw_xml, str) else raw_xml
    if len(data) > _MAX_RSS_BYTES:
        raise ValueError("RSS feed exceeded 2MB safety cap.")
    if _XML_UNSAFE_RE.search(data):
        raise ValueError("Unsafe XML declaration (DOCTYPE/ENTITY) rejected.")
    root = ET.fromstring(data)
    items: list[dict[str, str]] = []
    for node in root.findall("./channel/item"):
        title_raw = " ".join((node.findtext("title") or "").split()).strip()
        if not title_raw:
            continue
        source = " ".join((node.findtext("source") or "").split()).strip()
        title = title_raw
        m = _SOURCE_SPLIT_RE.search(title_raw)
        if m:
            if not source:
                source = m.group(1).strip()
            title = title_raw[: m.start()].strip()
        link = (node.findtext("link") or "").strip()
        pub = (node.findtext("pubDate") or "").strip()
        items.append({"title": title, "source": source, "link": link, "published": pub})
        if len(items) >= cap:
            break
    return items


def fetch_google_news_rss(
    query: str = "",
    *,
    lang: str = "en",
    limit: int = 5,
    timeout_s: float = 8.0,
) -> dict[str, Any]:
    """Fetch live top headlines from Google News India RSS without external MCP or API keys."""
    url = build_google_news_url(query, lang=lang)
    try:
        req = urllib.request.Request(url, headers=_HEADERS)
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read()
        items = parse_google_news_xml(raw, limit=limit)
    except Exception as exc:
        return {"ok": False, "query": query, "lang": lang, "items": [], "error": f"Could not fetch live news: {exc}"}
    if not items:
        return {"ok": False, "query": query, "lang": lang, "items": [], "error": "No news headlines found for that query."}
    return {"ok": True, "query": query, "lang": lang, "items": items, "error": ""}


def format_news_summary(result: dict[str, Any], *, lang: str = "en") -> str:
    """Format RSS result as a concise numbered list suitable for terminal and TTS."""
    if not result.get("ok"):
        return str(result.get("error") or "Could not fetch live news right now.")
    items = result.get("items") or []
    q = str(result.get("query") or "").strip()
    is_hi = (lang or "").lower().startswith("hi")
    is_hinglish = (lang or "").lower() == "hinglish"
    if q:
        head = f"'{q}' की ताज़ा खबरें:" if is_hi else (f"'{q}' ki taza news:" if is_hinglish else f"Latest news on '{q}':")
    else:
        head = "आज की मुख्य खबरें:" if is_hi else ("Aaj ki top news:" if is_hinglish else "Top headlines:")
    parts = [head]
    for idx, it in enumerate(items, start=1):
        src = f" ({it['source']})" if it.get("source") else ""
        parts.append(f"{idx}) {it['title']}{src}")
    return " ".join(parts)
