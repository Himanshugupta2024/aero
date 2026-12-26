"""Intent Integrity Gate placed between Cognitive Decision and Permission Policy.

Prevents silent outcome weakening/substitution:
- send (email/message) can NEVER resolve to draft/compose/review/api_status
- delete can NEVER resolve to readonly lookup
- publish can NEVER resolve to draft_only
- play_media can NEVER resolve to search page pretending playback started
- shutdown MUST carry critical/destructive tier and require explicit approval
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

_EXPLICIT_SEND_RE = re.compile(r"\b(?:send|bhejo|bhej\s+do|transmit|dispatch|submit)\b", re.I)
_EXPLICIT_DRAFT_RE = re.compile(r"\b(?:draft|compose|write|likho|likh\s+do|prepare)\b", re.I)
_EXPLICIT_REVIEW_RE = re.compile(r"\b(?:review|check|proofread|inspect|read)\b", re.I)
_EXPLICIT_DELETE_RE = re.compile(r"\b(?:delete|remove|erase|trash|wipe|hatao|mita\s+do)\b", re.I)
_EXPLICIT_PUBLISH_RE = re.compile(r"\b(?:publish|post\s+live|go\s+live|release\s+publicly)\b", re.I)
_EXPLICIT_PLAY_RE = re.compile(r"\b(?:play|resume|unpause|chalao|chalu\s+karo|bajao)\b", re.I)
_EXPLICIT_PAUSE_RE = re.compile(r"\b(?:pause|stop\s+(?:movie|video|music|song|track|playback)|rok\s+do|roko)\b", re.I)
_EXPLICIT_OPEN_APP_RE = re.compile(r"\b(?:open|launch|start|kholo|khol\s+do)\b", re.I)
_NON_APP_OPEN_NOUN_RE = re.compile(r"\b(?:youtube|website|url|http|folder|file|downloads|documents|profile|status|tab|playlist|search|jobs?|linkedin|settings|work|kaam|inbox|gmail|email|mail)\b", re.I)
_EXPLICIT_SHUTDOWN_RE = re.compile(r"\b(?:shutdown|shut\s+down|power\s+off|turn\s+off\s+(?:pc|laptop|computer))\b", re.I)
_EXPLICIT_SCREENSHOT_RE = re.compile(r"\b(?:screenshot|screen\s+shot|capture\s+screen)\b|स्क्रीनशॉट", re.I)
_EXPLICIT_RESUME_WORK_RE = re.compile(r"\b(?:adhura\s+kaam|jo\s+kaam|unfinished\s+work|pending\s+work|left\s+work)\b|जो\s+काम|अधूरा\s+काम", re.I)
_SEARCH_ONLY_RE = re.compile(r"\b(?:search|find|lookup|look\s+up|dhundho|dhoondho)\b", re.I)
_EMAIL_NOUN_RE = re.compile(r"\b(?:email|e-mail|gmail|mail)\b", re.I)
_HAS_RECIPIENT_RE = re.compile(r"\bto\s+[a-z0-9._@+-]{2,}|[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}", re.I)


@dataclass(frozen=True, slots=True)
class IntentIntegrityResult:
    ok: bool
    requested_outcome: str
    selected_skill: str
    violation_code: str = ""
    reason: str = ""
    force_clarify: bool = False
    clarification_question: str = ""
    force_approval: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "requested_outcome": self.requested_outcome,
            "selected_skill": self.selected_skill,
            "violation_code": self.violation_code,
            "reason": self.reason,
            "force_clarify": self.force_clarify,
            "clarification_question": self.clarification_question,
            "force_approval": self.force_approval,
        }


def detect_requested_outcome(user_text: str) -> str:
    """Classify the user's requested outcome (distinguishes send vs draft vs review vs delete vs publish vs play)."""
    low = " ".join((user_text or "").lower().split()).strip()
    if not low:
        return "unknown"
    if _EXPLICIT_SHUTDOWN_RE.search(low):
        return "shutdown"
    if _EXPLICIT_DELETE_RE.search(low):
        return "delete"
    if _EXPLICIT_PUBLISH_RE.search(low):
        return "publish"
    if _EMAIL_NOUN_RE.search(low):
        # Check send FIRST so "send an already approved draft" stays 'send', never 'draft'!
        if _EXPLICIT_SEND_RE.search(low) and not re.search(r"\b(?:don'?t|do\s+not|mat|never)\s+send\b", low):
            return "send_email"
        if _EXPLICIT_REVIEW_RE.search(low) and not _EXPLICIT_DRAFT_RE.search(low):
            return "review_email"
        if _EXPLICIT_DRAFT_RE.search(low):
            return "draft_email"
        return "email_ambiguous"
    if _EXPLICIT_SEND_RE.search(low) and not re.search(r"\b(?:don'?t|do\s+not|mat|never)\s+send\b", low):
        return "send"
    if _EXPLICIT_RESUME_WORK_RE.search(low):
        return "resume_work"
    if _EXPLICIT_SCREENSHOT_RE.search(low):
        return "screenshot"
    if _EXPLICIT_PLAY_RE.search(low) and not _SEARCH_ONLY_RE.search(low):
        return "play_media"
    if _EXPLICIT_PAUSE_RE.search(low) and not _SEARCH_ONLY_RE.search(low):
        return "pause_media"
    if _EXPLICIT_OPEN_APP_RE.search(low) and not _NON_APP_OPEN_NOUN_RE.search(low) and not _SEARCH_ONLY_RE.search(low):
        return "open_app"
    if _SEARCH_ONLY_RE.search(low):
        return "search"
    return "general"


def validate_intent_integrity(
    user_text: str,
    *,
    selected_skill: str,
    permission_tier: str = "",
    adapter_mode: str = "",
    available: bool = True,
) -> IntentIntegrityResult:
    """Verify selected skill actually satisfies requested outcome without silent weakening."""
    outcome = detect_requested_outcome(user_text)
    sk = (selected_skill or "").strip().lower()
    tier = (permission_tier or "").strip().lower()
    amode = (adapter_mode or "").strip().lower()

    if outcome == "send_email":
        if not _HAS_RECIPIENT_RE.search(user_text or ""):
            return IntentIntegrityResult(
                ok=False,
                requested_outcome=outcome,
                selected_skill=sk,
                violation_code="missing_recipient",
                reason="Cannot send an email without an explicit recipient.",
                force_clarify=True,
                clarification_question="Who should I send the email to, and should I prepare a draft for your review first?",
                force_approval=True,
            )
        if sk != "email.send" or amode == "draft_only" or tier == "readonly":
            return IntentIntegrityResult(
                ok=False,
                requested_outcome=outcome,
                selected_skill=sk,
                violation_code="send_downgraded_to_draft_or_read",
                reason=f"Explicit send-email request cannot silently resolve to '{sk}' (never claim sent from a draft).",
                force_clarify=True,
                clarification_question="Sending email requires explicit approval via email.send (manual handoff). Should I prepare a draft first or confirm send?",
                force_approval=True,
            )
        if not available:
            return IntentIntegrityResult(
                ok=False,
                requested_outcome=outcome,
                selected_skill=sk,
                violation_code="capability_unavailable",
                reason="email.send is currently unavailable; refusing to claim email was sent.",
                force_clarify=True,
                clarification_question="Email sending is unavailable right now — would you like a draft saved instead?",
                force_approval=True,
            )
        return IntentIntegrityResult(
            ok=True,
            requested_outcome=outcome,
            selected_skill=sk,
            reason="Explicit send-email maps to approval-gated email.send.",
            force_approval=True,
        )

    if outcome == "email_ambiguous":
        return IntentIntegrityResult(
            ok=False,
            requested_outcome=outcome,
            selected_skill=sk,
            violation_code="ambiguous_email_intent",
            reason="Unclear whether user wants to read, draft, review, or send email.",
            force_clarify=True,
            clarification_question="Should I draft, review, or send that email (and to whom)?",
        )

    if outcome == "delete":
        if tier == "readonly" or "read" in sk or "search" in sk or "list" in sk or "find" in sk:
            return IntentIntegrityResult(
                ok=False,
                requested_outcome=outcome,
                selected_skill=sk,
                violation_code="delete_downgraded_to_read",
                reason=f"Delete request cannot resolve to read-only skill '{sk}'.",
                force_clarify=True,
                clarification_question="Which exact file or item should I move to Recycle Bin / delete (approval required)?",
                force_approval=True,
            )
        return IntentIntegrityResult(
            ok=True,
            requested_outcome=outcome,
            selected_skill=sk,
            reason="Delete request gated by approval.",
            force_approval=True,
        )

    if outcome == "publish":
        if amode == "draft_only" or tier == "readonly" or "draft" in sk:
            return IntentIntegrityResult(
                ok=False,
                requested_outcome=outcome,
                selected_skill=sk,
                violation_code="publish_downgraded_to_draft",
                reason=f"Publish request cannot silently resolve to draft-only skill '{sk}' and report published.",
                force_clarify=True,
                clarification_question="Public publishing requires explicit approval via social.publish. Draft only, or confirm publish?",
                force_approval=True,
            )
        return IntentIntegrityResult(
            ok=True,
            requested_outcome=outcome,
            selected_skill=sk,
            reason="Publish request gated by approval.",
            force_approval=True,
        )

    if outcome == "play_media":
        if "search" in sk and "play" not in sk and "media" not in sk:
            return IntentIntegrityResult(
                ok=False,
                requested_outcome=outcome,
                selected_skill=sk,
                violation_code="play_downgraded_to_search",
                reason=f"Playback request cannot silently resolve to search skill '{sk}' and report playback started.",
                force_clarify=True,
                clarification_question="Did you want me to search for it or resume playback in an open player?",
            )

    if outcome == "pause_media":
        if sk in {"browser.extract", "browser.read_url", "browser.profile_status", "web.search"} or (tier == "readonly" and "media" not in sk and "player" not in sk):
            return IntentIntegrityResult(
                ok=False,
                requested_outcome=outcome,
                selected_skill=sk,
                violation_code="pause_incompatible_skill",
                reason=f"Pause media request cannot resolve to '{sk}'.",
                force_clarify=True,
                clarification_question="Did you want me to pause active media playback?",
            )

    if outcome == "shutdown":
        if tier != "financial_destructive" and sk != "system.shutdown":
            return IntentIntegrityResult(
                ok=False,
                requested_outcome=outcome,
                selected_skill=sk,
                violation_code="shutdown_permission_mismatch",
                reason=f"Shutdown request must use critical/destructive permission tier (got '{sk}' / '{tier}').",
                force_clarify=True,
                clarification_question="Shutdown requires explicit confirmation. Are you sure you want to shut down?",
                force_approval=True,
            )
        return IntentIntegrityResult(
            ok=True,
            requested_outcome=outcome,
            selected_skill=sk,
            reason="Shutdown requires critical/destructive tier and explicit human approval.",
            force_approval=True,
        )

    return IntentIntegrityResult(ok=True, requested_outcome=outcome, selected_skill=sk, reason="Outcome compatible.")
