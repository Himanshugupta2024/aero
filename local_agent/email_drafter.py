"""Smart Email Drafter (subject + AI body + mailto/Gmail compose — draft only, never auto-send)."""

from __future__ import annotations

import re
import os
import webbrowser
from typing import Any
from urllib.parse import quote

from .app_index import ContactStore
from .audit import _KV_SECRET_RE
from .brain import scrub_secrets
from .memory import is_sensitive_memory

_EMAIL_ADDR_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")
_MAX_MAILTO_LEN = 1900


def is_valid_email(addr: str) -> bool:
    return bool(_EMAIL_ADDR_RE.match((addr or "").strip()))


def resolve_recipient(target: str, *, contact_store: ContactStore | None = None) -> tuple[str, str]:
    """Resolve recipient email address from literal email or saved ContactStore."""
    raw = (target or "").strip()
    if not raw:
        return "", "Missing recipient email or contact name."
    if is_valid_email(raw):
        return raw, ""
    store = contact_store or ContactStore()
    match = store.resolve(raw)
    if match and is_valid_email(match[1]):
        return match[1], ""
    return "", f"No valid email saved for '{raw}'. Save it with: aero contacts add {raw} user@example.com"


_TRAILING_STOPWORDS = frozenset({"to", "for", "of", "the", "due", "and", "or", "in", "on", "at", "with", "about", "a", "an", "by", "from"})


def _fallback_subject(topic: str) -> str:
    clean = " ".join((topic or "").split()).strip(" .!?,।:")
    if not clean:
        return "Quick note"
    words = clean.split()[:7]
    while len(words) > 2 and words[-1].lower().strip(".,;:") in _TRAILING_STOPWORDS:
        words.pop()
    subj = " ".join(words)
    return subj[:1].upper() + subj[1:]


def draft_email_content(
    to_addr: str,
    topic_or_body: str,
    *,
    subject: str = "",
    brain=None,
    reply_lang: str = "en",
) -> dict[str, str]:
    """Build clean email subject + body (uses AI only when topic phrasing is provided)."""
    raw_subj = " ".join((subject or "").split()).strip()
    raw_text = (topic_or_body or "").strip()

    if raw_subj and raw_text and brain is None:
        return {"subject": scrub_secrets(raw_subj)[:140], "body": scrub_secrets(raw_text)[:3000]}

    # Use AI drafting when available and user didn't already supply an exact finished subject+body.
    if brain is not None and not (raw_subj and len(raw_text) >= 60):
        lang_hint = (
            "Write politely in Hindi (Devanagari)."
            if reply_lang == "hi"
            else ("Write politely in clear natural English." if reply_lang != "hinglish" else "Write politely in clear simple English (or Hinglish only if asked).")
        )
        prompt = (
            f"Recipient: {to_addr}\n"
            f"User instruction / message: {raw_text or raw_subj}\n"
            f"Explicit subject (if any): {raw_subj or '(generate a short concise subject)'}\n"
            f"{lang_hint}\n"
            'Return strict JSON ONLY: {"subject":"...","body":"..."}. '
            "Keep body concise (3-6 lines), professional, with no fake signatures or placeholder brackets like [Name] unless necessary."
        )
        try:
            obj, _used = brain.ask_json(prompt, system="Draft clean emails as strict JSON only.", max_tokens=360)
            if isinstance(obj, dict):
                ai_subj = str(obj.get("subject") or raw_subj or "").strip()
                ai_body = str(obj.get("body") or raw_text or "").strip()
                if ai_subj and ai_body:
                    return {
                        "subject": scrub_secrets(ai_subj)[:140],
                        "body": scrub_secrets(ai_body)[:3000],
                    }
        except Exception:
            pass

    final_subj = raw_subj or _fallback_subject(raw_text)
    final_body = raw_text or f"Hi,\n\nWriting regarding {final_subj}.\n\nBest regards,"
    return {"subject": scrub_secrets(final_subj)[:140], "body": scrub_secrets(final_body)[:3000]}


def build_mailto_url(to_addr: str, subject: str, body: str) -> str:
    """Build RFC-safe mailto: URI bounded below Windows ShellExecute limits."""
    safe_to = (to_addr or "").strip()
    enc_subj = quote((subject or "").strip(), safe="")
    prefix = f"mailto:{safe_to}?subject={enc_subj}&body="
    rem = max(80, _MAX_MAILTO_LEN - len(prefix))
    enc_body = quote((body or "").strip(), safe="")
    if len(enc_body) > rem:
        # Trim raw text iteratively so we never break a percent-encoded triplet (%XX).
        trimmed = (body or "").strip()
        while trimmed and len(quote(trimmed, safe="")) > rem:
            trimmed = trimmed[:-20]
        enc_body = quote(trimmed.rstrip(), safe="")
    return prefix + enc_body


def build_gmail_compose_url(to_addr: str, subject: str, body: str) -> str:
    """Build Gmail web compose URL (opens draft for manual review; never auto-sends)."""
    return (
        "https://mail.google.com/mail/?view=cm&fs=1"
        f"&to={quote((to_addr or '').strip(), safe='')}"
        f"&su={quote((subject or '').strip(), safe='')}"
        f"&body={quote((body or '').strip()[:1500], safe='')}"
    )


def open_email_draft(
    to_target: str,
    topic_or_body: str,
    *,
    subject: str = "",
    mode: str = "mailto",
    brain=None,
    dry_run: bool = False,
    reply_lang: str = "en",
    contact_store: ContactStore | None = None,
) -> dict[str, Any]:
    """Create and optionally open an email draft (NEVER auto-sends)."""
    combined_input = f"{subject} {topic_or_body}"
    if is_sensitive_memory("", combined_input) or _KV_SECRET_RE.search(combined_input):
        return {
            "ok": False,
            "error": "Refused to put secrets, passwords, OTPs, or API keys in an email draft.",
        }
    to_addr, err = resolve_recipient(to_target, contact_store=contact_store)
    if err or not to_addr:
        return {"ok": False, "error": err or "Invalid recipient."}

    draft = draft_email_content(
        to_addr,
        topic_or_body,
        subject=subject,
        brain=brain,
        reply_lang=reply_lang,
    )
    use_mode = "gmail" if (mode or "").strip().lower() == "gmail" else "mailto"
    url = (
        build_gmail_compose_url(to_addr, draft["subject"], draft["body"])
        if use_mode == "gmail"
        else build_mailto_url(to_addr, draft["subject"], draft["body"])
    )
    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "mode": use_mode,
            "to": to_addr,
            "subject": draft["subject"],
            "body": draft["body"],
            "url": url,
            "message": f"Would open {use_mode} draft to {to_addr} (Subject: '{draft['subject']}'). Review and send manually.",
        }

    try:
        if use_mode == "gmail":
            if not webbrowser.open_new_tab(url):
                return {"ok": False, "error": "Could not open Gmail compose tab in browser."}
        else:
            os.startfile(url)  # noqa: S606 - validated mailto: URI only
    except Exception as exc:
        return {"ok": False, "error": f"Could not open email draft: {exc}"}

    label = "Gmail compose draft" if use_mode == "gmail" else "email draft"
    return {
        "ok": True,
        "mode": use_mode,
        "to": to_addr,
        "subject": draft["subject"],
        "body": draft["body"],
        "url": url,
        "message": f"Opened {label} for {to_addr} (Subject: '{draft['subject']}'). Review and click Send manually.",
    }
