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


def _safe_mail_path(raw_path: str) -> tuple[bool, str]:
    from .permission_policy import is_protected_path

    is_prot, why = is_protected_path(raw_path)
    return (not is_prot), why


def classify_and_summarize_message(
    raw_text: str,
    *,
    sender: str = "",
    subject: str = "",
) -> dict[str, Any]:
    """Classify, scrub, fence, and extract action items from an authorized message body."""
    from .audit import fence_untrusted_text, sanitize_untrusted_text

    clean_body, flags = sanitize_untrusted_text(scrub_secrets(raw_text or ""), max_chars=2500)
    clean_subj = scrub_secrets(" ".join((subject or "").split()).strip())[:140]
    clean_sender = scrub_secrets(" ".join((sender or "").split()).strip())[:120]
    low = f"{clean_subj} {clean_body}".lower()

    if any(tok in low for tok in ("urgent", "asap", "deadline", "interview", "offer", "final notice")):
        category = "urgent"
    elif any(tok in low for tok in ("please ", "kindly ", "reply", "confirm", "send ", "review", "schedule", "follow up")):
        category = "action"
    elif any(tok in low for tok in ("unsubscribe", "newsletter", "digest", "promotion")):
        category = "newsletter"
    else:
        category = "fyi"

    action_items: list[str] = []
    for ln in clean_body.splitlines():
        s = ln.strip()
        if s and re.search(r"\b(?:please|kindly|need to|action:|todo:|deadline|reply by|send)\b", s, re.I):
            action_items.append(s[:120])
        if len(action_items) >= 5:
            break

    return {
        "sender": clean_sender,
        "subject": clean_subj,
        "category": category,
        "summary": (clean_body.splitlines()[0][:180] if clean_body.splitlines() else clean_subj),
        "action_items": action_items,
        "fenced_preview": fence_untrusted_text("EMAIL", clean_body[:800], max_chars=800),
        "safety_flags": flags,
    }


def parse_local_eml(path: str) -> dict[str, Any]:
    """Read a local .eml or .txt message safely (refuses protected dirs & secrets)."""
    from email import policy
    from email.parser import BytesParser
    from pathlib import Path

    ok_p, why = _safe_mail_path(path)
    if not ok_p:
        return {"ok": False, "error": why}
    p = Path(path)
    if not p.is_file() or p.suffix.lower() not in {".eml", ".txt"}:
        return {"ok": False, "error": f"Expected readable .eml or .txt file: {path}"}
    try:
        if p.suffix.lower() == ".eml":
            msg = BytesParser(policy=policy.default).parsebytes(p.read_bytes())
            sender = str(msg.get("From") or "")
            subject = str(msg.get("Subject") or "")
            part = msg.get_body(preferencelist=("plain", "html"))
            body = part.get_content() if part is not None else ""
        else:
            sender = ""
            subject = p.stem
            body = p.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:
        return {"ok": False, "error": f"Failed to parse message: {type(exc).__name__}"}
    info = classify_and_summarize_message(str(body), sender=sender, subject=subject)
    return {"ok": True, "path": str(p), **info}


def list_authorized_inbox(*, source_dir: str = "", limit: int = 15) -> dict[str, Any]:
    """Local authorized inbox adapter (.eml/.txt folder only — zero MFA/auth bypass)."""
    from pathlib import Path

    if not source_dir:
        return {
            "ok": True,
            "mode": "local_unconfigured",
            "items": [],
            "count": 0,
            "summary": "No authorized local mailbox folder configured (supply source_dir containing .eml/.txt exports).",
        }
    ok_p, why = _safe_mail_path(source_dir)
    if not ok_p:
        return {"ok": False, "error": why}
    d = Path(source_dir)
    if not d.is_dir():
        return {"ok": False, "error": f"Inbox directory not found: {source_dir}"}
    files = sorted(
        [p for p in d.iterdir() if p.is_file() and p.suffix.lower() in {".eml", ".txt"}],
        key=lambda x: x.stat().st_mtime,
        reverse=True,
    )[: max(1, min(50, int(limit)))]
    items = [res for f in files if (res := parse_local_eml(str(f))).get("ok")]
    return {"ok": True, "mode": "local_folder", "items": items, "count": len(items)}


def search_correspondence(messages: list[dict[str, Any]], query: str) -> list[dict[str, Any]]:
    q = (query or "").strip().lower()
    if not q:
        return []
    return [
        m for m in messages
        if isinstance(m, dict) and q in f"{m.get('sender','')} {m.get('subject','')} {m.get('summary','')}".lower()
    ]


def prepare_draft_attachments(paths: list[str] | tuple[str, ...]) -> dict[str, Any]:
    """Validate safe readable non-secret local attachment files."""
    from pathlib import Path

    valid: list[str] = []
    rejected: list[str] = []
    for raw in paths or ():
        s = str(raw or "").strip()
        if not s:
            continue
        ok_p, why = _safe_mail_path(s)
        if not ok_p:
            rejected.append(f"{s} ({why})")
            continue
        p = Path(s)
        if not p.is_file():
            rejected.append(f"{s} (not found)")
            continue
        valid.append(str(p.resolve(strict=False)))
    return {"ok": not rejected, "attachments": valid, "rejected": rejected}


def extract_followup_items(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        if m.get("category") in {"urgent", "action"} or m.get("action_items"):
            out.append({
                "subject": str(m.get("subject") or "Follow-up")[:100],
                "sender": str(m.get("sender") or "")[:80],
                "action": str((m.get("action_items") or ["Review and reply"])[0])[:120],
            })
    return out
