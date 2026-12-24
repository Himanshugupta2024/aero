"""Centralized, non-bypassable policy & local-human approval-token runtime (Layer 4).

Invariants:
- External MCP callers (`origin="mcp_external"`) and LLMs may ONLY enqueue
  approval requests via `request_approval()`; they can NEVER call
  `mint_approval_token()` or pass raw `approved=True`.
- Approval tokens are single-use, TTL-bounded, and cryptographically bound to
  `canonical_action_sha256(action)` so mutating target/params invalidates them.
- Persistent KillSwitch and sensitive-window (title + process exe) checks run
  before every mutating action.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import threading
import time
from dataclasses import dataclass
from typing import Any

from aero_core.safety.killswitch import KillSwitch

from .desktop_action import DesktopAction, RiskLevel, canonical_action_sha256
from .permission_policy import APPROVAL_REQUIRED_TIERS, is_protected_path
from .redaction import redact_text
from .visual_target import is_sensitive_window


@dataclass(frozen=True, slots=True)
class PolicyDecision:
    allowed: bool
    status: str  # "allow" | "blocked_policy" | "approval_required" | "killswitch_active" | "blocked_sensitive"
    error_code: str
    reason: str
    canonical_sha256: str = ""


@dataclass(slots=True)
class ApprovalRequestRecord:
    request_id: str
    canonical_sha256: str
    action_verb: str
    origin: str
    risk_level: str
    reason: str
    created_ts: float
    expires_ts: float
    status: str = "pending_local_user"  # "pending_local_user" | "approved" | "denied" | "expired"
    token_hash: str = ""
    token_consumed: bool = False


class CentralPolicyEngine:
    """Authoritative gate combining KillSwitch, sensitivity, protected paths, and hash-bound approvals."""

    def __init__(self, killswitch: KillSwitch | None = None, *, default_ttl_s: float = 300.0) -> None:
        self.killswitch = killswitch if killswitch is not None else KillSwitch()
        self.default_ttl_s = max(15.0, float(default_ttl_s))
        self._lock = threading.Lock()
        self._requests: dict[str, ApprovalRequestRecord] = {}
        self._tokens: dict[str, str] = {}  # sha256(raw_token) -> request_id

    @staticmethod
    def _hash_token(raw_token: str) -> str:
        return hashlib.sha256((raw_token or "").encode("utf-8")).hexdigest()

    def request_approval(self, action: DesktopAction, *, reason: str = "", ttl_s: float | None = None) -> ApprovalRequestRecord:
        """Create a pending local-human approval request (NEVER approves or executes)."""
        now = time.time()
        ttl = self.default_ttl_s if ttl_s is None else max(15.0, min(1800.0, float(ttl_s)))
        rid = f"apr_{secrets.token_hex(8)}"
        digest = canonical_action_sha256(action)
        rec = ApprovalRequestRecord(
            request_id=rid,
            canonical_sha256=digest,
            action_verb=action.verb,
            origin=action.origin,
            risk_level=action.risk_level.value,
            reason=redact_text(reason or f"{action.verb} requires human approval", max_chars=240),
            created_ts=now,
            expires_ts=now + ttl,
        )
        with self._lock:
            self._requests[rid] = rec
        return rec

    def mint_approval_token(self, request_id: str, *, local_actor: str) -> tuple[bool, str, str]:
        """Mint a single-use SHA-256-bound approval token for a verified LOCAL human actor only."""
        actor = (local_actor or "").strip().lower()
        if actor not in {"local_cli", "local_dashboard", "local_quick_bar", "telegram_allowlisted"}:
            return False, "", "Only verified local human channels may mint approval tokens."
        now = time.time()
        with self._lock:
            rec = self._requests.get(request_id)
            if rec is None:
                return False, "", f"Unknown approval request '{request_id}'."
            if rec.status != "pending_local_user":
                return False, "", f"Approval '{request_id}' is already '{rec.status}'."
            if now > rec.expires_ts:
                rec.status = "expired"
                return False, "", f"Approval '{request_id}' has expired."
            raw_tok = f"aero_apr_{secrets.token_urlsafe(24)}"
            tok_h = self._hash_token(raw_tok)
            rec.status = "approved"
            rec.token_hash = tok_h
            self._tokens[tok_h] = request_id
            return True, raw_tok, "ok"

    def deny_approval(self, request_id: str) -> bool:
        with self._lock:
            rec = self._requests.get(request_id)
            if rec is None or rec.status != "pending_local_user":
                return False
            rec.status = "denied"
            return True

    def _consume_token(self, raw_token: str, canonical_sha256: str) -> tuple[bool, str]:
        if not raw_token:
            return False, "missing_token"
        tok_h = self._hash_token(raw_token)
        now = time.time()
        with self._lock:
            rid = self._tokens.get(tok_h)
            if not rid:
                return False, "unknown_token"
            rec = self._requests.get(rid)
            if rec is None or rec.status != "approved" or rec.token_consumed:
                return False, "token_already_used"
            if now > rec.expires_ts:
                rec.status = "expired"
                return False, "token_expired"
            if not hmac.compare_digest(rec.canonical_sha256, canonical_sha256):
                return False, "action_hash_mismatch"
            rec.token_consumed = True
            return True, "ok"

    def evaluate(
        self,
        action: DesktopAction,
        *,
        live_title: str = "",
        live_process_exe: str = "",
        consume_approval: bool = False,
        autonomy_mode: str | None = None,
        extra_confirm_prompts: bool | None = None,
    ) -> PolicyDecision:
        """Authoritatively allow or refuse a DesktopAction (fail-closed)."""
        digest = canonical_action_sha256(action)
        if action.verb != "wait_for" and action.risk_level != RiskLevel.READONLY and self.killswitch.stopped:
            return PolicyDecision(
                allowed=False,
                status="killswitch_active",
                error_code="-32003",
                reason=f"Kill switch active ({redact_text(self.killswitch.reason or 'Esc x2')}).",
                canonical_sha256=digest,
            )

        proc_name = live_process_exe.replace("\\", "/").rsplit("/", 1)[-1] if live_process_exe else ""
        if is_sensitive_window(live_title, process_name=proc_name):
            return PolicyDecision(
                allowed=False,
                status="blocked_sensitive",
                error_code="-32004",
                reason="Sensitive window detected (auth/password/OTP/banking).",
                canonical_sha256=digest,
            )

        from .permission_policy import _extract_path_candidates

        for cand_path in _extract_path_candidates(dict(action.params or {})):
            prot, why = is_protected_path(cand_path)
            if prot:
                return PolicyDecision(
                    allowed=False,
                    status="blocked_policy",
                    error_code="-32001",
                    reason=f"Protected path blocked: {why}",
                    canonical_sha256=digest,
                )

        tier = action.risk_level.value
        needs_token = tier in APPROVAL_REQUIRED_TIERS
        mode_reason = ""
        if autonomy_mode is not None:
            from .autonomy_modes import evaluate_mode_policy

            m_dec = evaluate_mode_policy(
                mode=autonomy_mode,
                action_or_skill=action.verb,
                params=dict(action.params or {}),
                permission_tier=tier,
                known=(action.verb in {"click", "double_click", "right_click", "type", "fill", "hotkey", "scroll", "drag", "focus", "open_app", "close_app", "wait_for"}),
                extra_confirm_prompts=True if extra_confirm_prompts is None else bool(extra_confirm_prompts),
                approved=False,
            )
            if m_dec.blocked:
                return PolicyDecision(
                    allowed=False,
                    status="blocked_policy",
                    error_code="-32001",
                    reason=m_dec.reason,
                    canonical_sha256=digest,
                )
            if m_dec.requires_approval:
                needs_token = True
                mode_reason = m_dec.reason

        if needs_token:
            if not action.approval_token:
                return PolicyDecision(
                    allowed=False,
                    status="approval_required",
                    error_code="-32002",
                    reason=mode_reason or f"Risk tier '{tier}' requires a local human approval token.",
                    canonical_sha256=digest,
                )
            if consume_approval:
                ok_t, why_t = self._consume_token(action.approval_token, digest)
            else:
                tok_h = self._hash_token(action.approval_token)
                with self._lock:
                    rid = self._tokens.get(tok_h)
                    rec = self._requests.get(rid) if rid else None
                    ok_t = bool(
                        rec
                        and rec.status == "approved"
                        and not rec.token_consumed
                        and time.time() <= rec.expires_ts
                        and hmac.compare_digest(rec.canonical_sha256, digest)
                    )
                    why_t = "ok" if ok_t else "invalid_or_mismatched_token"
            if not ok_t:
                return PolicyDecision(
                    allowed=False,
                    status="blocked_policy",
                    error_code="-32002",
                    reason=f"Approval token rejected ({why_t}).",
                    canonical_sha256=digest,
                )

        return PolicyDecision(
            allowed=True,
            status="allow",
            error_code="",
            reason="ok",
            canonical_sha256=digest,
        )

    def pending_requests(self) -> list[dict[str, Any]]:
        now = time.time()
        out: list[dict[str, Any]] = []
        with self._lock:
            for rec in self._requests.values():
                if rec.status == "pending_local_user" and now <= rec.expires_ts:
                    out.append({
                        "request_id": rec.request_id,
                        "action_verb": rec.action_verb,
                        "origin": rec.origin,
                        "risk_level": rec.risk_level,
                        "reason": rec.reason,
                        "canonical_sha256": rec.canonical_sha256,
                        "expires_ts": rec.expires_ts,
                    })
        return out
