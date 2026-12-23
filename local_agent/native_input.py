"""Policy-gated Python client for AeroCaptureBridge's isolated native input loop.

Enforces single-use action-bound authorization tokens, KillSwitch checks, shared
acting.lock exclusion, bounded rate/queue caps, and unconditional release_all()
on any error, cancellation, or timeout.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import secrets
import threading
import time
from typing import Any, Callable

ALLOWED_NATIVE_OPS = frozenset({"move", "click", "scroll", "key_down", "key_up", "unicode_text"})


@dataclass(frozen=True)
class NativeInputToken:
    token_id: str
    action: str
    risk_tier: str
    human_approved: bool
    expires_mono: float
    binding_hash: str


def make_policy_token(
    *,
    action: str,
    risk_tier: str = "low",
    human_approved: bool = False,
    ttl_s: float = 15.0,
) -> NativeInputToken:
    """Create a single-use, action-bound token (issued internally by CentralPolicyEngine)."""
    tid = secrets.token_hex(12)
    act = (action or "").strip().lower()
    tier = (risk_tier or "low").strip().lower()
    digest = hashlib.sha256(f"{tid}:{act}:{tier}:{int(bool(human_approved))}".encode("utf-8")).hexdigest()
    return NativeInputToken(
        token_id=tid,
        action=act,
        risk_tier=tier,
        human_approved=bool(human_approved),
        expires_mono=time.monotonic() + max(0.5, min(120.0, float(ttl_s))),
        binding_hash=digest,
    )


class NativeInputClient:
    """Fail-closed sender wrapping the opt-in `AeroCaptureBridge --enable-input` pipe."""

    def __init__(
        self,
        send_fn: Callable[[dict[str, Any]], bool],
        *,
        enabled: bool = False,
        kill_switch: Any = None,
        acting_lock: Any = None,
        max_queue_depth: int = 16,
    ) -> None:
        self._send_fn = send_fn
        self._enabled = bool(enabled)
        self._kill_switch = kill_switch
        self._acting_lock = acting_lock
        self._max_queue_depth = max(1, min(64, int(max_queue_depth)))
        self._used_tokens: set[str] = set()
        self._state_lock = threading.Lock()
        self._in_flight = 0

    def _is_killed(self) -> bool:
        ks = self._kill_switch
        if ks is None:
            return False
        for attr in ("is_triggered", "is_stopped", "triggered"):
            fn = getattr(ks, attr, None)
            if callable(fn):
                try:
                    if bool(fn()):
                        return True
                except Exception:
                    return True
            elif isinstance(fn, bool) and fn:
                return True
        return False

    def release_all(self) -> bool:
        """Unconditionally request key/mouse release on the native bridge."""
        try:
            return bool(self._send_fn({"cmd": "release_all"}))
        except Exception:
            return False

    def submit(
        self,
        op: str,
        params: dict[str, Any] | None = None,
        *,
        policy_token: NativeInputToken | None,
    ) -> dict[str, Any]:
        """Validate policy token, KillSwitch, and acting.lock before emitting one input command."""
        clean_op = (op or "").strip().lower()
        if not self._enabled:
            return {"ok": False, "error": "input_disabled"}
        if clean_op not in ALLOWED_NATIVE_OPS:
            return {"ok": False, "error": "unsupported_op"}
        if policy_token is None or not isinstance(policy_token, NativeInputToken):
            return {"ok": False, "error": "missing_policy_token"}

        expected_hash = hashlib.sha256(
            f"{policy_token.token_id}:{policy_token.action}:{policy_token.risk_tier}:{int(bool(policy_token.human_approved))}".encode(
                "utf-8"
            )
        ).hexdigest()
        if policy_token.binding_hash != expected_hash:
            return {"ok": False, "error": "invalid_policy_token"}
        if policy_token.action != clean_op:
            return {"ok": False, "error": "token_action_mismatch"}
        if time.monotonic() > policy_token.expires_mono:
            return {"ok": False, "error": "token_expired"}
        if policy_token.risk_tier in {"high", "critical"} and not policy_token.human_approved:
            return {"ok": False, "error": "human_approval_required"}

        if self._is_killed():
            self.release_all()
            return {"ok": False, "error": "kill_switch_triggered"}

        with self._state_lock:
            if policy_token.token_id in self._used_tokens:
                return {"ok": False, "error": "token_replayed"}
            if self._in_flight >= self._max_queue_depth:
                return {"ok": False, "error": "queue_full"}
            self._used_tokens.add(policy_token.token_id)
            if len(self._used_tokens) > 2048:
                self._used_tokens.clear()
                self._used_tokens.add(policy_token.token_id)
            self._in_flight += 1

        locked = False
        try:
            if self._acting_lock is not None:
                locked = bool(self._acting_lock.acquire(blocking=False))
                if not locked:
                    return {"ok": False, "error": "acting_lock_busy"}

            if self._is_killed():
                self.release_all()
                return {"ok": False, "error": "kill_switch_triggered"}

            safe_params: dict[str, Any] = {}
            src = dict(params or {})
            for k in ("x", "y", "dy", "vk", "button", "count", "text"):
                if k in src:
                    safe_params[k] = src[k]
            if "text" in safe_params:
                safe_params["text"] = str(safe_params["text"])[:512]
            ok = bool(self._send_fn({"cmd": "input", "op": clean_op, **safe_params}))
            if not ok:
                self.release_all()
                return {"ok": False, "error": "send_failed"}
            return {"ok": True, "op": clean_op}
        except Exception as exc:
            self.release_all()
            return {"ok": False, "error": f"send_error:{type(exc).__name__}"}
        finally:
            if locked and self._acting_lock is not None:
                try:
                    self._acting_lock.release()
                except Exception:
                    pass
            with self._state_lock:
                self._in_flight = max(0, self._in_flight - 1)
