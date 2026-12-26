"""Aero 3.1 — Approval-gated Gemini Auto-Paste, Verified Send & Response Reading.

Reuses existing local_agent.cdp_client helpers (loopback-only CDP, auth/CAPTCHA guard,
password/secret refusal) and local_agent.autonomy_modes.compute_approval_action_hash.
No duplicate browser automation framework is created.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable
from urllib.parse import urlparse

from .brain import scrub_secrets
from .cdp_client import (
    DEFAULT_CDP_PORT,
    _PASSWORD_RE,
    _cdp_eval,
    _is_loopback_cdp_ws_url,
    _pick_target,
    detect_form_fields_and_auth,
    probe_cdp,
)

GEMINI_ORIGIN = "https://gemini.google.com"
GEMINI_HOST = "gemini.google.com"
GEMINI_APP_URL = "https://gemini.google.com/app"

HANDOFF_STATES: tuple[str, ...] = (
    "URL_OPENED",
    "COMPOSER_LOCATED",
    "PROMPT_INSERTED",
    "PROMPT_VERIFIED",
    "AWAITING_SEND_APPROVAL",
    "SEND_APPROVED",
    "SENT",
    "RESPONSE_GENERATING",
    "RESPONSE_RECEIVED",
    "UNKNOWN",
    "FAILED",
    "CANCELLED",
)

_DEFAULT_APPROVAL_TTL_S = 180.0


def _prompt_hash(text: str) -> str:
    norm = " ".join((text or "").replace("\r\n", "\n").split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _norm_text(text: str) -> str:
    return " ".join((text or "").replace("\r\n", "\n").split()).strip()


def _origin_of(url: str) -> str:
    try:
        p = urlparse(str(url or ""))
        if not p.scheme or not p.hostname:
            return ""
        return f"{p.scheme.lower()}://{p.hostname.lower()}"
    except Exception:
        return ""


def _host_of(url: str) -> str:
    try:
        return (urlparse(str(url or "")).hostname or "").lower()
    except Exception:
        return ""


@dataclass(slots=True)
class ApprovalToken:
    """Single-use approval token bound to prompt hash, destination origin, tab ID, and expiry."""

    token: str
    prompt_hash: str
    origin: str
    tab_id: str
    expires_ts: float
    used: bool = False


@dataclass(slots=True)
class GeminiHandoffSession:
    """Tracked state for one approval-gated external Gemini handoff."""

    handoff_id: str
    provider: str = "Gemini"
    state: str = "URL_OPENED"
    destination_url: str = GEMINI_APP_URL
    origin: str = GEMINI_ORIGIN
    tab_id: str = ""
    conversation_id: str = ""
    prompt_text: str = ""
    prompt_hash: str = ""
    prompt_inserted: bool = False
    prompt_verified: bool = False
    browser_connected: bool = False
    fallback_clipboard: bool = False
    send_status: str = "not_sent"
    response_status: str = "idle"
    response_text: str = ""
    source_url: str = ""
    task_id: str = ""
    failure_reason: str = ""
    recovery_hint: str = ""
    approval: ApprovalToken | None = None
    history: list[str] = field(default_factory=list)
    updated_ts: float = field(default_factory=time.time)

    def transition(self, new_state: str, *, reason: str = "") -> None:
        if new_state not in HANDOFF_STATES:
            raise ValueError(f"Unknown handoff state '{new_state}'.")
        self.state = new_state
        self.history.append(new_state)
        self.updated_ts = time.time()
        if reason:
            self.failure_reason = scrub_secrets(reason)[:220]

    def to_public_dict(self) -> dict[str, Any]:
        """Privacy-safe UI/API payload (NEVER exposes the raw secret approval token)."""
        now = time.time()
        apr_status = "none"
        expires_in_s = 0
        if self.approval is not None:
            if self.approval.used:
                apr_status = "used"
            elif now >= self.approval.expires_ts:
                apr_status = "expired"
            else:
                apr_status = "awaiting"
                expires_in_s = max(0, int(round(self.approval.expires_ts - now)))
        return {
            "handoff_id": self.handoff_id,
            "provider": self.provider,
            "state": self.state,
            "browser_connected": self.browser_connected,
            "fallback_clipboard": self.fallback_clipboard,
            "destination": self.destination_url,
            "origin": self.origin,
            "tab_id": self.tab_id,
            "prompt_preview": scrub_secrets(self.prompt_text)[:280],
            "prompt_chars": len(self.prompt_text),
            "prompt_fingerprint": self.prompt_hash[:16] if self.prompt_hash else "",
            "prompt_inserted": self.prompt_inserted,
            "prompt_verified": self.prompt_verified,
            "approval_status": apr_status,
            "approval_expires_in_s": expires_in_s,
            "send_status": self.send_status,
            "response_status": self.response_status,
            "response_text": scrub_secrets(self.response_text)[:4000],
            "source_url": self.source_url,
            "task_id": self.task_id,
            "failure_reason": self.failure_reason,
            "recovery_hint": self.recovery_hint,
            "history": list(self.history)[-16:],
            "updated_ts": round(self.updated_ts, 3),
        }


class GeminiHandoffController:
    """Safe loopback-CDP handoff coordinator: Auto-Paste -> Verify -> Human Approve -> Send -> Read."""

    def __init__(
        self,
        *,
        port: int = DEFAULT_CDP_PORT,
        approval_ttl_s: float = _DEFAULT_APPROVAL_TTL_S,
        probe_fn: Callable[..., list[dict[str, Any]] | None] = probe_cdp,
        eval_fn: Callable[..., tuple[bool, Any, str]] = _cdp_eval,
        auth_probe_fn: Callable[..., dict[str, Any]] = detect_form_fields_and_auth,
        clipboard_fn: Callable[[str], bool] | None = None,
        clock_fn: Callable[[], float] = time.time,
    ) -> None:
        self.port = int(port)
        self.approval_ttl_s = max(10.0, float(approval_ttl_s))
        self._probe = probe_fn
        self._eval = eval_fn
        self._auth_probe = auth_probe_fn
        self._clipboard = clipboard_fn
        self._clock = clock_fn
        self._lock = threading.Lock()
        self._session: GeminiHandoffSession | None = None

    def current_status(self) -> dict[str, Any]:
        with self._lock:
            if self._session is None:
                return {
                    "handoff_id": "",
                    "provider": "Gemini",
                    "state": "IDLE",
                    "browser_connected": False,
                    "fallback_clipboard": False,
                    "destination": GEMINI_APP_URL,
                    "origin": GEMINI_ORIGIN,
                    "tab_id": "",
                    "prompt_preview": "",
                    "prompt_chars": 0,
                    "prompt_fingerprint": "",
                    "prompt_inserted": False,
                    "prompt_verified": False,
                    "approval_status": "none",
                    "approval_expires_in_s": 0,
                    "send_status": "not_sent",
                    "response_status": "idle",
                    "response_text": "",
                    "source_url": "",
                    "task_id": "",
                    "failure_reason": "",
                    "recovery_hint": "Launch dedicated loopback Chrome CDP profile (:9222) for verified auto-paste.",
                    "history": [],
                }
            return self._session.to_public_dict()

    def _mint_token(self, sess: GeminiHandoffSession) -> ApprovalToken:
        return ApprovalToken(
            token=secrets.token_urlsafe(24),
            prompt_hash=sess.prompt_hash,
            origin=sess.origin,
            tab_id=sess.tab_id,
            expires_ts=self._clock() + self.approval_ttl_s,
            used=False,
        )

    def _parse_json_eval(self, ws_url: str, js: str, *, timeout_s: float = 3.0) -> tuple[bool, dict[str, Any], str]:
        if not _is_loopback_cdp_ws_url(ws_url):
            return False, {}, "Refused non-loopback CDP websocket URL."
        ok, val, err = self._eval(ws_url, js, timeout_s=timeout_s)
        if not ok:
            return False, {}, str(err or "cdp_eval_failed")
        if isinstance(val, dict):
            return True, val, ""
        try:
            parsed = json.loads(val) if isinstance(val, str) else {}
            if not isinstance(parsed, dict):
                return False, {}, "invalid_cdp_payload"
            return True, parsed, ""
        except Exception:
            return False, {}, "invalid_cdp_json"

    def prepare_handoff(
        self,
        prompt: str,
        *,
        destination_url: str = GEMINI_APP_URL,
        task_id: str = "",
    ) -> dict[str, Any]:
        """Steps 1–8: Open check -> Verify origin -> Single composer -> Insert -> Read back -> Mint approval."""
        clean_prompt = str(prompt or "").strip()
        sess = GeminiHandoffSession(
            handoff_id=f"gh-{uuid.uuid4().hex[:8]}",
            destination_url=destination_url,
            origin=_origin_of(destination_url) or GEMINI_ORIGIN,
            prompt_text=clean_prompt,
            prompt_hash=_prompt_hash(clean_prompt),
            task_id=task_id,
            source_url=destination_url,
        )
        sess.history.append("URL_OPENED")

        if not clean_prompt:
            sess.transition("FAILED", reason="missing_prompt_text")
            sess.recovery_hint = "Provide non-empty prompt text."
            with self._lock:
                self._session = sess
            return {"ok": False, **sess.to_public_dict()}

        if _PASSWORD_RE.search(clean_prompt):
            sess.transition("FAILED", reason="secret_detected_in_prompt")
            sess.recovery_hint = "Remove passwords, OTPs, cookies, or API keys before sending to external AI."
            with self._lock:
                self._session = sess
            return {"ok": False, **sess.to_public_dict()}

        if _host_of(destination_url) != GEMINI_HOST:
            sess.transition("FAILED", reason="wrong_destination_domain")
            sess.recovery_hint = "Only https://gemini.google.com is permitted for Gemini handoff."
            with self._lock:
                self._session = sess
            return {"ok": False, **sess.to_public_dict()}

        targets = self._probe(port=self.port, timeout_s=0.3)
        if not targets:
            sess.browser_connected = False
            sess.fallback_clipboard = True
            copied = bool(self._clipboard(clean_prompt)) if self._clipboard is not None else False
            sess.transition("FAILED", reason="cdp_unavailable")
            sess.recovery_hint = (
                "Chrome CDP :9222 is unavailable. Launch the dedicated loopback debug profile; "
                + ("prompt copied for manual Ctrl+V fallback." if copied else "use clipboard/manual paste fallback.")
            )
            with self._lock:
                self._session = sess
            return {"ok": False, "fallback": "clipboard_manual_paste", "copied": copied, **sess.to_public_dict()}

        sess.browser_connected = True
        target = _pick_target(targets, GEMINI_HOST)
        if target is None:
            sess.transition("FAILED", reason="gemini_tab_not_found")
            sess.recovery_hint = "Open https://gemini.google.com/app in the dedicated Chrome profile and retry."
            with self._lock:
                self._session = sess
            return {"ok": False, **sess.to_public_dict()}

        tab_url = str(target.get("url") or "")
        if _host_of(tab_url) != GEMINI_HOST:
            sess.transition("FAILED", reason="wrong_browser_domain")
            sess.recovery_hint = "Active tab is not gemini.google.com. Switch to Gemini and retry."
            with self._lock:
                self._session = sess
            return {"ok": False, **sess.to_public_dict()}

        ws_url = str(target.get("webSocketDebuggerUrl") or "")
        if not _is_loopback_cdp_ws_url(ws_url):
            sess.transition("FAILED", reason="non_loopback_cdp_refused")
            sess.recovery_hint = "CDP endpoint must be loopback-only (127.0.0.1 / localhost)."
            with self._lock:
                self._session = sess
            return {"ok": False, **sess.to_public_dict()}

        sess.tab_id = str(target.get("id") or target.get("targetId") or "")
        sess.source_url = tab_url or destination_url

        # Never bypass OTP/MFA/CAPTCHA or sign-in walls.
        auth = self._auth_probe(url_hint=GEMINI_HOST, port=self.port) or {}
        if auth.get("captcha"):
            sess.transition("FAILED", reason="captcha_detected")
            sess.recovery_hint = "Complete the CAPTCHA manually in Chrome, then retry."
            with self._lock:
                self._session = sess
            return {"ok": False, "needs_user": True, **sess.to_public_dict()}
        if auth.get("auth_wall"):
            sess.transition("FAILED", reason="sign_in_required")
            sess.recovery_hint = "Sign in to Gemini manually in Chrome, then retry."
            with self._lock:
                self._session = sess
            return {"ok": False, "needs_user": True, **sess.to_public_dict()}

        # Verify page loaded & locate EXACTLY ONE valid prompt composer (no blind coords or Enter key).
        loc_js = (
            "(() => {"
            "const ready = document.readyState === 'complete' || document.readyState === 'interactive';"
            "const isGemini = location.hostname === 'gemini.google.com';"
            "const els = Array.from(document.querySelectorAll('[contenteditable=\"true\"][role=\"textbox\"], rich-textarea [contenteditable=\"true\"], textarea'))"
            ".filter(el => { const r = el.getBoundingClientRect(); return r && r.width > 80 && r.height > 20; });"
            "return JSON.stringify({ready, isGemini, composer_count: els.length, conversation_id: location.pathname});"
            "})()"
        )
        ok_l, info_l, err_l = self._parse_json_eval(ws_url, loc_js)
        if not ok_l:
            sess.transition("FAILED", reason=f"page_probe_failed:{err_l}")
            sess.recovery_hint = "Reload Gemini in the dedicated Chrome window and retry."
            with self._lock:
                self._session = sess
            return {"ok": False, **sess.to_public_dict()}
        if not info_l.get("ready") or not info_l.get("isGemini"):
            sess.transition("FAILED", reason="gemini_page_not_loaded")
            sess.recovery_hint = "Wait for Gemini to finish loading, then retry."
            with self._lock:
                self._session = sess
            return {"ok": False, **sess.to_public_dict()}

        cnt = int(info_l.get("composer_count") or 0)
        if cnt == 0:
            sess.transition("FAILED", reason="composer_missing")
            sess.recovery_hint = "Ensure the Gemini chat input box is visible and retry."
            with self._lock:
                self._session = sess
            return {"ok": False, **sess.to_public_dict()}
        if cnt > 1:
            sess.transition("FAILED", reason="multiple_composers_detected")
            sess.recovery_hint = "Close duplicate/modal editors so exactly one prompt composer is visible."
            with self._lock:
                self._session = sess
            return {"ok": False, **sess.to_public_dict()}

        sess.conversation_id = str(info_l.get("conversation_id") or "")
        sess.transition("COMPOSER_LOCATED")

        # Insert prompt WITHOUT pressing Enter or clicking Send, then read back verbatim.
        safe_txt = json.dumps(clean_prompt)
        ins_js = (
            "(() => {"
            "const els = Array.from(document.querySelectorAll('[contenteditable=\"true\"][role=\"textbox\"], rich-textarea [contenteditable=\"true\"], textarea'))"
            ".filter(el => { const r = el.getBoundingClientRect(); return r && r.width > 80 && r.height > 20; });"
            "if (els.length !== 1) return JSON.stringify({ok: false, error: 'composer_count_changed'});"
            "const box = els[0]; box.focus();"
            f"if (box.isContentEditable) {{ box.textContent = {safe_txt}; box.dispatchEvent(new InputEvent('input', {{bubbles:true, inputType:'insertText'}})); }}"
            f"else {{ box.value = {safe_txt}; box.dispatchEvent(new Event('input', {{bubbles:true}})); box.dispatchEvent(new Event('change', {{bubbles:true}})); }}"
            "const readback = box.isContentEditable ? (box.textContent || '') : (box.value || '');"
            "return JSON.stringify({ok: true, inserted: true, readback});"
            "})()"
        )
        ok_i, info_i, err_i = self._parse_json_eval(ws_url, ins_js)
        if not ok_i or not info_i.get("ok"):
            sess.transition("FAILED", reason=f"insert_failed:{err_i or info_i.get('error')}")
            sess.recovery_hint = "Copy prompt manually via clipboard fallback."
            with self._lock:
                self._session = sess
            return {"ok": False, **sess.to_public_dict()}

        sess.prompt_inserted = True
        sess.transition("PROMPT_INSERTED")

        if _norm_text(str(info_i.get("readback") or "")) != _norm_text(clean_prompt):
            sess.prompt_verified = False
            sess.transition("FAILED", reason="prompt_mismatch_after_insert")
            sess.recovery_hint = "Composer text did not match the requested prompt. Nothing was sent; edit or retry."
            with self._lock:
                self._session = sess
            return {"ok": False, **sess.to_public_dict()}

        sess.prompt_verified = True
        sess.transition("PROMPT_VERIFIED")
        sess.approval = self._mint_token(sess)
        sess.transition("AWAITING_SEND_APPROVAL")
        with self._lock:
            self._session = sess
        return {"ok": True, **sess.to_public_dict()}

    def edit_prompt(self, new_prompt: str) -> dict[str, Any]:
        """Invalidate any prior approval token when the prompt text changes."""
        clean = str(new_prompt or "").strip()
        if not clean:
            return {"ok": False, "error": "Prompt text cannot be empty."}
        if _PASSWORD_RE.search(clean):
            return {"ok": False, "error": "Refused secret/password/OTP text in prompt."}
        with self._lock:
            sess = self._session
            if sess is None:
                return {"ok": False, "error": "No active Gemini handoff."}
            sess.prompt_text = clean
            sess.prompt_hash = _prompt_hash(clean)
            sess.prompt_inserted = False
            sess.prompt_verified = False
            sess.approval = None
            sess.transition("AWAITING_SEND_APPROVAL", reason="prompt_edited_approval_invalidated")
            return {"ok": True, **sess.to_public_dict()}

    def cancel(self) -> dict[str, Any]:
        """Cancel active handoff and invalidate approval token."""
        with self._lock:
            sess = self._session
            if sess is None:
                return {"ok": True, "state": "CANCELLED"}
            if sess.approval is not None:
                sess.approval.used = True
            sess.transition("CANCELLED", reason="cancelled_by_user")
            return {"ok": True, **sess.to_public_dict()}

    def approve_and_send(
        self,
        *,
        approval_token: str | None,
        prompt_text: str | None = None,
        tab_id: str | None = None,
        origin: str | None = None,
        autonomy_mode: str = "review",
    ) -> dict[str, Any]:
        """Explicit single-use approval gate. Turbo Mode NEVER bypasses approval."""
        # autonomy_mode is intentionally ignored for external send gating.
        _ = autonomy_mode
        with self._lock:
            sess = self._session
            if sess is None or sess.state in {"CANCELLED", "FAILED"}:
                return {"ok": False, "error": "No active handoff awaiting approval.", "state": sess.state if sess else "FAILED"}
            apr = sess.approval
            if not approval_token or apr is None:
                return {"ok": False, "error": "approval_missing", "state": sess.state}
            if apr.used:
                return {"ok": False, "error": "approval_token_reused", "state": sess.state}
            if self._clock() >= apr.expires_ts:
                return {"ok": False, "error": "approval_expired", "state": sess.state}
            if not secrets.compare_digest(str(approval_token), apr.token):
                return {"ok": False, "error": "approval_token_invalid", "state": sess.state}
            check_prompt = sess.prompt_text if prompt_text is None else str(prompt_text)
            if _prompt_hash(check_prompt) != apr.prompt_hash:
                apr.used = True
                return {"ok": False, "error": "prompt_changed_after_approval", "state": sess.state}
            if tab_id is not None and str(tab_id) != apr.tab_id:
                apr.used = True
                return {"ok": False, "error": "wrong_tab_after_approval", "state": sess.state}
            if origin is not None and _origin_of(origin) != apr.origin:
                apr.used = True
                return {"ok": False, "error": "wrong_origin_after_approval", "state": sess.state}
            if not sess.prompt_verified:
                return {"ok": False, "error": "prompt_not_verified_in_composer", "state": sess.state}

            # Consume single-use token BEFORE clicking Send so no retry/race can double-send!
            apr.used = True
            sess.transition("SEND_APPROVED")
            ws_target_tab = sess.tab_id

        targets = self._probe(port=self.port, timeout_s=0.3) or []
        target = next((t for t in targets if str(t.get("id") or t.get("targetId") or "") == ws_target_tab), None)
        if target is None or _host_of(str(target.get("url") or "")) != GEMINI_HOST:
            with self._lock:
                sess.transition("FAILED", reason="tab_missing_or_wrong_domain_at_send")
                return {"ok": False, **sess.to_public_dict()}

        ws_url = str(target.get("webSocketDebuggerUrl") or "")
        send_js = (
            "(() => {"
            "const btn = Array.from(document.querySelectorAll('button,[role=\"button\"]')).find(b => {"
            "  const l = ((b.getAttribute('aria-label') || b.innerText || '')).toLowerCase().trim();"
            "  return /send\\s+message|send\\s+prompt|^send$|^submit$/.test(l) && !b.disabled;"
            "});"
            "if (!btn) return JSON.stringify({ok: false, error: 'send_button_missing'});"
            "btn.click();"
            "return JSON.stringify({ok: true, sent: true, conversation_id: location.pathname});"
            "})()"
        )
        ok_s, info_s, err_s = self._parse_json_eval(ws_url, send_js, timeout_s=4.0)
        with self._lock:
            if not ok_s:
                # Uncertain after attempting send -> UNKNOWN (NEVER auto-retry!).
                sess.send_status = "unknown"
                sess.transition("UNKNOWN", reason=f"send_timeout_or_error:{err_s}")
                sess.recovery_hint = "Inspect the Gemini tab manually before retrying to avoid duplicate submission."
                return {"ok": False, **sess.to_public_dict()}
            if not info_s.get("ok"):
                sess.send_status = "failed"
                sess.transition("FAILED", reason=str(info_s.get("error") or "send_failed"))
                return {"ok": False, **sess.to_public_dict()}
            sess.send_status = "sent"
            sess.conversation_id = str(info_s.get("conversation_id") or sess.conversation_id)
            sess.transition("SENT")
            return {"ok": True, **sess.to_public_dict()}

    def read_response(self, *, expected_conversation_id: str | None = None) -> dict[str, Any]:
        """Read completed response strictly from the active Gemini conversation (rejects stale conversations)."""
        with self._lock:
            sess = self._session
            if sess is None or sess.state not in {"SENT", "RESPONSE_GENERATING"}:
                return {"ok": False, "error": "No sent Gemini prompt awaiting response.", "state": sess.state if sess else "FAILED"}
            target_tab = sess.tab_id
            exp_conv = expected_conversation_id if expected_conversation_id is not None else sess.conversation_id

        targets = self._probe(port=self.port, timeout_s=0.3) or []
        target = next((t for t in targets if str(t.get("id") or t.get("targetId") or "") == target_tab), None)
        if target is None or _host_of(str(target.get("url") or "")) != GEMINI_HOST:
            with self._lock:
                sess.transition("UNKNOWN", reason="tab_unavailable_during_response_read")
                return {"ok": False, **sess.to_public_dict()}

        ws_url = str(target.get("webSocketDebuggerUrl") or "")
        read_js = (
            "(() => {"
            "const conv = location.pathname;"
            "const busy = !!document.querySelector('button[aria-label*=\"Stop\" i]');"
            "const nodes = Array.from(document.querySelectorAll('model-response, .model-response-text, [data-message-author-role=\"assistant\"]'));"
            "const text = nodes.length ? (nodes[nodes.length - 1].innerText || '').trim() : '';"
            "return JSON.stringify({conversation_id: conv, generating: busy, text, url: location.href});"
            "})()"
        )
        ok_r, info_r, err_r = self._parse_json_eval(ws_url, read_js, timeout_s=4.0)
        with self._lock:
            if not ok_r:
                sess.response_status = "unknown"
                sess.transition("UNKNOWN", reason=f"response_read_failed:{err_r}")
                return {"ok": False, **sess.to_public_dict()}
            got_conv = str(info_r.get("conversation_id") or "")
            if exp_conv and got_conv and got_conv != exp_conv:
                sess.response_status = "stale_rejected"
                sess.transition("UNKNOWN", reason=f"stale_conversation_mismatch:{got_conv}")
                sess.recovery_hint = "Switch back to the conversation created for this prompt before reading the response."
                return {"ok": False, **sess.to_public_dict()}
            if info_r.get("generating"):
                sess.response_status = "generating"
                sess.transition("RESPONSE_GENERATING")
                return {"ok": True, **sess.to_public_dict()}
            txt = scrub_secrets(str(info_r.get("text") or "").strip())
            if not txt:
                sess.response_status = "empty"
                sess.transition("UNKNOWN", reason="empty_response_text")
                return {"ok": False, **sess.to_public_dict()}
            sess.response_text = txt[:4000]
            sess.source_url = str(info_r.get("url") or sess.source_url)
            sess.response_status = "received"
            sess.transition("RESPONSE_RECEIVED")
            return {"ok": True, **sess.to_public_dict()}


_SHARED_HANDOFF = GeminiHandoffController()


def get_shared_gemini_handoff() -> GeminiHandoffController:
    return _SHARED_HANDOFF
