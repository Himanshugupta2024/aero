"""Fail-closed phone approvals via the official Telegram Bot API.

Zero mandatory new dependencies (uses ``httpx`` when available, with stdlib
``urllib.request`` fallback).

Safety guarantees:
- Configuration comes strictly from ``TELEGRAM_BOT_TOKEN`` and
  ``TELEGRAM_ALLOWED_CHAT_IDS`` (comma-separated integer IDs).
- Fail-closed: if token is missing or allowlist is empty, ``telegram_status()``
  reports ``configured=False`` and every send/poll operation refuses cleanly.
- Never logs, prints, or returns the bot token (even inside HTTP errors/reprs).
- Inline keyboard approvals use single-use cryptographically random nonces
  (``secrets.token_hex(8)``) with expiry and strict ``from.id`` + ``chat.id``
  allowlist verification.
- Never broadcasts, never includes raw secrets/file contents in prompts, and
  NEVER auto-approves on timeout, error, or malformed callback.
"""

from __future__ import annotations

import json
import logging
import os
import re
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping

from .audit import scrub_audit_detail
from .brain import scrub_secrets
from .skill_registry import SkillSpec

try:
    import httpx  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - stdlib fallback handles missing httpx
    httpx = None

logger = logging.getLogger(__name__)

TELEGRAM_API_BASE = "https://api.telegram.org"

_INT_ID_RE = re.compile(r"^-?[1-9]\d*$")
_TOKEN_INVALID_CHARS_RE = re.compile(r"[\s/?#\\]")
_TG_TOKEN_RE = re.compile(r"\b\d{6,15}:[A-Za-z0-9_\-]{20,80}\b")
_TG_BOT_URL_RE = re.compile(r"(?i)/bot[^/\s]+/")
_CTRL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
_CALLBACK_DATA_RE = re.compile(r"^(ap|dn):([0-9a-f]{16})$")

_DEFAULT_TIMEOUT_S = 15.0
_DEFAULT_TTL_S = 300.0
_MAX_TTL_S = 3600.0
_MAX_CONSUMED_HISTORY = 1000
_MAX_MSG_CHARS = 1200
_MAX_NOTE_CHARS = 800

SETUP_HINT = (
    "Set TELEGRAM_BOT_TOKEN (from @BotFather) and TELEGRAM_ALLOWED_CHAT_IDS "
    "(comma-separated integer chat IDs authorized to approve/deny). "
    "Aero fails closed when either is missing or empty, never broadcasts, "
    "and denies by default on timeout."
)


def _redact_token(text: Any, token: str = "") -> str:
    """Scrub Telegram bot tokens, URL bot segments, and general secrets."""
    raw = str(text or "")
    tok = (token or "").strip()
    if tok:
        raw = raw.replace(tok, "***")
    raw = _TG_BOT_URL_RE.sub("/bot***/", raw)
    raw = _TG_TOKEN_RE.sub("***", raw)
    return scrub_audit_detail(scrub_secrets(raw), max_chars=400)


def _is_valid_token(raw: str) -> bool:
    clean = (raw or "").strip()
    return bool(clean) and not _TOKEN_INVALID_CHARS_RE.search(clean) and not _CTRL_CHAR_RE.search(clean)


def _is_exact_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _parse_allowed_chat_ids(raw: str) -> tuple[frozenset[int], int]:
    ids: set[int] = set()
    invalid_count = 0
    for part in (raw or "").split(","):
        token = part.strip()
        if not token:
            continue
        if _INT_ID_RE.match(token):
            ids.add(int(token))
        else:
            invalid_count += 1
    return frozenset(ids), invalid_count


def _safe_field(value: Any, *, max_chars: int = 80, token: str = "") -> str:
    clean = _CTRL_CHAR_RE.sub(" ", str(value or ""))
    clean = " ".join(clean.split()).strip()
    redacted = _redact_token(clean, token=token) if token else scrub_audit_detail(scrub_secrets(clean), max_chars=max_chars)
    return redacted[:max_chars]


def summarize_params_shape(params: Any) -> str:
    """Summarize param keys and types only — NEVER raw values, secrets, or file contents."""
    if isinstance(params, Mapping):
        parts: list[str] = []
        for k, v in sorted(params.items(), key=lambda kv: str(kv[0])):
            sk = _safe_field(k, max_chars=32)
            if isinstance(v, bool):
                vt = "bool"
            elif isinstance(v, int):
                vt = "int"
            elif isinstance(v, float):
                vt = "float"
            elif isinstance(v, str):
                vt = f"str({len(v)}c)"
            elif isinstance(v, (list, tuple)):
                vt = f"list({len(v)})"
            elif isinstance(v, Mapping):
                vt = f"dict({len(v)})"
            elif v is None:
                vt = "none"
            else:
                vt = type(v).__name__
            parts.append(f"{sk}:{vt}")
            if len(parts) >= 12:
                parts.append("...")
                break
        return ", ".join(parts) if parts else "(none)"
    if isinstance(params, (list, tuple)):
        items = [_safe_field(x, max_chars=32) for x in params[:12]]
        return ", ".join(items) if items else "(none)"
    return _safe_field(params, max_chars=240) if params else "(none)"


def telegram_status(environ: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Inspect TELEGRAM_BOT_TOKEN & TELEGRAM_ALLOWED_CHAT_IDS readiness without leaking values."""
    env = os.environ if environ is None else environ
    raw_token = (env.get("TELEGRAM_BOT_TOKEN") or "").strip()
    token_ok = _is_valid_token(raw_token)
    raw_chats = env.get("TELEGRAM_ALLOWED_CHAT_IDS") or ""
    allowed_ids, invalid_count = _parse_allowed_chat_ids(raw_chats)

    missing: list[str] = []
    if not token_ok:
        missing.append("TELEGRAM_BOT_TOKEN")
    if not allowed_ids:
        missing.append("TELEGRAM_ALLOWED_CHAT_IDS")

    configured = bool(token_ok and allowed_ids)
    return {
        "ok": configured,
        "configured": configured,
        "token_set": token_ok,
        "allowlist_count": len(allowed_ids),
        "invalid_chat_id_count": invalid_count,
        "missing": missing,
        "setup_hint": SETUP_HINT,
    }


@dataclass(slots=True)
class _PendingApproval:
    nonce: str
    mission_id: str
    step_id: str
    skill: str
    tier: str
    created_at: float
    expires_at: float
    message_ids: dict[int, int] = field(default_factory=dict)


class TelegramApprovalBridge:
    """Fail-closed Telegram inline-keyboard approval bridge with anti-replay nonces."""

    def __init__(
        self,
        *,
        token: str | None = None,
        allowed_chat_ids: Iterable[int] | None = None,
        environ: Mapping[str, str] | None = None,
        http_post: Callable[[str, dict[str, Any]], Any] | None = None,
        http_get: Callable[[str, dict[str, Any] | None], Any] | None = None,
        clock: Callable[[], float] | None = None,
        timeout_s: float = _DEFAULT_TIMEOUT_S,
        min_note_interval_s: float = 1.0,
    ) -> None:
        env = os.environ if environ is None else environ
        raw_tok = (env.get("TELEGRAM_BOT_TOKEN") or "").strip() if token is None else str(token).strip()
        self._token = raw_tok if _is_valid_token(raw_tok) else ""
        if allowed_chat_ids is None:
            parsed, bad_count = _parse_allowed_chat_ids(env.get("TELEGRAM_ALLOWED_CHAT_IDS") or "")
            self._allowed_chat_ids = parsed
            self._invalid_chat_id_count = bad_count
        else:
            valid = {int(c) for c in allowed_chat_ids if _is_exact_int(c)}
            self._allowed_chat_ids = frozenset(valid)
            self._invalid_chat_id_count = 0

        self._http_post = http_post
        self._http_get = http_get
        self._clock = clock or time.time
        self._timeout_s = max(1.0, float(timeout_s))
        self._min_note_interval_s = max(0.0, float(min_note_interval_s))
        self._lock = threading.Lock()
        self._pending: dict[str, _PendingApproval] = {}
        self._consumed_order: deque[str] = deque()
        self._consumed_set: set[str] = set()
        self._last_note_ts: float = 0.0

    def __repr__(self) -> str:
        with self._lock:
            pending_count = len(self._pending)
        return (
            f"<TelegramApprovalBridge configured={self.is_configured} "
            f"allowed_chats={len(self._allowed_chat_ids)} pending={pending_count}>"
        )

    @property
    def is_configured(self) -> bool:
        return bool(self._token and self._allowed_chat_ids)

    def status(self) -> dict[str, Any]:
        missing: list[str] = []
        if not self._token:
            missing.append("TELEGRAM_BOT_TOKEN")
        if not self._allowed_chat_ids:
            missing.append("TELEGRAM_ALLOWED_CHAT_IDS")
        cfg = self.is_configured
        return {
            "ok": cfg,
            "configured": cfg,
            "token_set": bool(self._token),
            "allowlist_count": len(self._allowed_chat_ids),
            "invalid_chat_id_count": self._invalid_chat_id_count,
            "missing": missing,
            "setup_hint": SETUP_HINT,
        }

    def _unconfigured(self, **extra: Any) -> dict[str, Any]:
        st = self.status()
        out: dict[str, Any] = {
            "ok": False,
            "configured": False,
            "error": f"Telegram approval bridge not configured (missing: {', '.join(st['missing'])}).",
            "missing": st["missing"],
            "setup_hint": SETUP_HINT,
        }
        out.update(extra)
        return out

    def _parse_api_result(self, raw_resp: Any) -> tuple[bool, Any, str]:
        payload: Any = raw_resp
        if not isinstance(raw_resp, Mapping) and hasattr(raw_resp, "json"):
            try:
                payload = raw_resp.json()
            except Exception as exc:
                return False, None, _redact_token(f"Malformed Telegram response: {type(exc).__name__}", self._token)
        if not isinstance(payload, Mapping):
            return False, None, "Malformed Telegram API response."
        if payload.get("ok") is True:
            return True, payload.get("result"), ""
        desc = _redact_token(payload.get("description") or "Telegram API error.", self._token)
        return False, None, desc

    def _call_post(self, method: str, body: dict[str, Any]) -> tuple[bool, Any, str]:
        url = f"{TELEGRAM_API_BASE}/bot{self._token}/{method}"
        try:
            if self._http_post is not None:
                raw_resp = self._http_post(url, body)
                return self._parse_api_result(raw_resp)
            if httpx is not None:
                resp = httpx.post(url, json=body, timeout=self._timeout_s)
                return self._parse_api_result(resp)
            data = json.dumps(body).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self._timeout_s) as r:
                    raw = json.loads(r.read().decode("utf-8", errors="replace"))
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace") if exc.fp is not None else ""
                try:
                    raw = json.loads(err_body)
                except Exception:
                    return False, None, _redact_token(f"Telegram HTTP {exc.code}", self._token)
            return self._parse_api_result(raw)
        except Exception as exc:
            msg = _redact_token(f"Telegram {method} failed: {type(exc).__name__}: {exc}", self._token)
            return False, None, msg

    def _call_get(self, method: str, params: dict[str, Any] | None = None) -> tuple[bool, Any, str]:
        url = f"{TELEGRAM_API_BASE}/bot{self._token}/{method}"
        try:
            if self._http_get is not None:
                raw_resp = self._http_get(url, params)
                return self._parse_api_result(raw_resp)
            if httpx is not None:
                resp = httpx.get(url, params=params, timeout=self._timeout_s)
                return self._parse_api_result(resp)
            full_url = url
            if params:
                clean_p = {k: (json.dumps(v) if isinstance(v, (list, dict)) else str(v)) for k, v in params.items() if v is not None}
                full_url = f"{url}?{urllib.parse.urlencode(clean_p)}"
            req = urllib.request.Request(full_url, method="GET")
            try:
                with urllib.request.urlopen(req, timeout=self._timeout_s) as r:
                    raw = json.loads(r.read().decode("utf-8", errors="replace"))
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace") if exc.fp is not None else ""
                try:
                    raw = json.loads(err_body)
                except Exception:
                    return False, None, _redact_token(f"Telegram HTTP {exc.code}", self._token)
            return self._parse_api_result(raw)
        except Exception as exc:
            msg = _redact_token(f"Telegram {method} failed: {type(exc).__name__}: {exc}", self._token)
            return False, None, msg

    def _mark_consumed_locked(self, nonce: str) -> None:
        if nonce in self._consumed_set:
            return
        self._consumed_set.add(nonce)
        self._consumed_order.append(nonce)
        while len(self._consumed_order) > _MAX_CONSUMED_HISTORY:
            old = self._consumed_order.popleft()
            self._consumed_set.discard(old)

    def _prune_expired_locked(self, now_ts: float) -> None:
        expired = [k for k, v in self._pending.items() if now_ts > v.expires_at]
        for k in expired:
            self._pending.pop(k, None)

    def request_approval(
        self,
        mission_id: str,
        step_id: str,
        skill: str,
        tier: str,
        params_shape: Any,
        *,
        reason: str = "",
        ttl_s: float = _DEFAULT_TTL_S,
    ) -> dict[str, Any]:
        """Send an inline Approve/Deny request strictly to allowlisted chat IDs."""
        if not self.is_configured:
            return self._unconfigured(sent_count=0)

        try:
            ttl = float(ttl_s)
        except (TypeError, ValueError):
            return {"ok": False, "configured": True, "sent_count": 0, "error": "ttl_s must be a positive number."}
        if ttl <= 0:
            return {"ok": False, "configured": True, "sent_count": 0, "error": "ttl_s must be positive."}
        ttl = min(ttl, _MAX_TTL_S)

        safe_mission = _safe_field(mission_id, max_chars=64, token=self._token) or "mission"
        safe_step = _safe_field(step_id, max_chars=64, token=self._token) or "step"
        safe_skill = _safe_field(skill, max_chars=64, token=self._token) or "unknown"
        safe_tier = _safe_field(tier, max_chars=40, token=self._token) or "unknown"
        shape_txt = _redact_token(summarize_params_shape(params_shape), token=self._token)[:300]
        safe_reason = _redact_token(_CTRL_CHAR_RE.sub(" ", str(reason or "")).strip(), token=self._token)[:300]

        lines = [
            "Aero Approval Request",
            f"Mission: {safe_mission}",
            f"Step: {safe_step}",
            f"Skill: {safe_skill} ({safe_tier})",
            f"Params: {shape_txt}",
        ]
        if safe_reason:
            lines.append(f"Reason: {safe_reason}")
        lines.append(f"Expires in {int(round(ttl))}s. No response = Deny.")
        text = "\n".join(lines)[:_MAX_MSG_CHARS]

        nonce = secrets.token_hex(8)
        reply_markup = {
            "inline_keyboard": [
                [
                    {"text": "Approve", "callback_data": f"ap:{nonce}"},
                    {"text": "Deny", "callback_data": f"dn:{nonce}"},
                ]
            ]
        }

        message_ids: dict[int, int] = {}
        failed_count = 0
        last_err = ""
        for chat_id in sorted(self._allowed_chat_ids):
            ok, result, err = self._call_post(
                "sendMessage",
                {
                    "chat_id": chat_id,
                    "text": text,
                    "reply_markup": reply_markup,
                    "disable_web_page_preview": True,
                },
            )
            if ok:
                if isinstance(result, Mapping) and _is_exact_int(result.get("message_id")):
                    message_ids[chat_id] = int(result["message_id"])
                else:
                    message_ids[chat_id] = 0
            else:
                failed_count += 1
                last_err = err

        if not message_ids:
            return {
                "ok": False,
                "configured": True,
                "sent_count": 0,
                "failed_count": failed_count,
                "error": last_err or "Failed to deliver approval request to allowlisted chats.",
            }

        now_ts = float(self._clock())
        expires_at = now_ts + ttl
        with self._lock:
            self._prune_expired_locked(now_ts)
            self._pending[nonce] = _PendingApproval(
                nonce=nonce,
                mission_id=safe_mission,
                step_id=safe_step,
                skill=safe_skill,
                tier=safe_tier,
                created_at=now_ts,
                expires_at=expires_at,
                message_ids=message_ids,
            )

        return {
            "ok": True,
            "configured": True,
            "nonce": nonce,
            "expires_at": expires_at,
            "sent_count": len(message_ids),
            "failed_count": failed_count,
        }

    def poll_updates(self, offset: int | None = None, *, timeout_s: int = 0) -> dict[str, Any]:
        """Poll getUpdates and strictly validate callback_query decisions."""
        if not self.is_configured:
            return self._unconfigured(decisions=[], next_offset=offset)

        params: dict[str, Any] = {
            "allowed_updates": ["callback_query"],
            "timeout": max(0, min(30, int(timeout_s))),
        }
        if offset is not None:
            params["offset"] = int(offset)

        ok, result, err = self._call_get("getUpdates", params)
        if not ok:
            return {"ok": False, "configured": True, "decisions": [], "next_offset": offset, "error": err}
        if not isinstance(result, list):
            return {
                "ok": False,
                "configured": True,
                "decisions": [],
                "next_offset": offset,
                "error": "Malformed getUpdates result.",
            }

        next_offset = offset
        decisions: list[dict[str, Any]] = []
        now_ts = float(self._clock())

        for upd in result:
            if not isinstance(upd, Mapping):
                continue
            uid = upd.get("update_id")
            if _is_exact_int(uid):
                cand_next = int(uid) + 1
                next_offset = cand_next if next_offset is None else max(next_offset, cand_next)

            cb = upd.get("callback_query")
            if not isinstance(cb, Mapping):
                continue
            cb_id = _safe_field(cb.get("id") or "", max_chars=80, token=self._token)
            from_obj = cb.get("from") if isinstance(cb.get("from"), Mapping) else {}
            msg_obj = cb.get("message") if isinstance(cb.get("message"), Mapping) else {}
            chat_obj = msg_obj.get("chat") if isinstance(msg_obj.get("chat"), Mapping) else {}
            from_id = from_obj.get("id")
            chat_id = chat_obj.get("id")
            msg_id = msg_obj.get("message_id")

            # Strict allowlist check on BOTH from.id AND chat.id (fail-closed if missing/non-int).
            if (
                not _is_exact_int(from_id)
                or not _is_exact_int(chat_id)
                or int(from_id) not in self._allowed_chat_ids
                or int(chat_id) not in self._allowed_chat_ids
            ):
                logger.warning("Rejected unauthorized Telegram approval callback.")
                decisions.append({"decision": "unauthorized", "nonce": "", "callback_query_id": cb_id})
                continue

            raw_data = str(cb.get("data") or "")
            match = _CALLBACK_DATA_RE.match(raw_data)
            if not match:
                decisions.append({"decision": "not_found", "nonce": "", "callback_query_id": cb_id})
                continue

            verb, nonce = match.group(1), match.group(2)
            with self._lock:
                if nonce in self._consumed_set:
                    decisions.append({"decision": "replay", "nonce": nonce, "callback_query_id": cb_id})
                    continue

                pending = self._pending.get(nonce)
                if pending is None:
                    decisions.append({"decision": "not_found", "nonce": nonce, "callback_query_id": cb_id})
                    continue

                if now_ts > pending.expires_at:
                    self._pending.pop(nonce, None)
                    decisions.append({
                        "decision": "expired",
                        "nonce": nonce,
                        "callback_query_id": cb_id,
                        "mission_id": pending.mission_id,
                        "step_id": pending.step_id,
                        "skill": pending.skill,
                        "tier": pending.tier,
                    })
                    continue

                expected_mid = pending.message_ids.get(int(chat_id))
                if expected_mid and _is_exact_int(msg_id) and int(msg_id) != expected_mid:
                    decisions.append({"decision": "unauthorized", "nonce": nonce, "callback_query_id": cb_id})
                    continue

                # Valid, authorized, unexpired, single-use tap: consume atomically.
                self._pending.pop(nonce, None)
                self._mark_consumed_locked(nonce)
                decision = "approved" if verb == "ap" else "denied"
                decisions.append({
                    "decision": decision,
                    "nonce": nonce,
                    "callback_query_id": cb_id,
                    "mission_id": pending.mission_id,
                    "step_id": pending.step_id,
                    "skill": pending.skill,
                    "tier": pending.tier,
                    "from_id": int(from_id),
                })

        with self._lock:
            self._prune_expired_locked(now_ts)

        return {
            "ok": True,
            "configured": True,
            "decisions": decisions,
            "next_offset": next_offset,
        }

    def answer_callback(self, callback_query_id: str, text: str = "", *, show_alert: bool = False) -> dict[str, Any]:
        """Acknowledge a Telegram callback_query with scrubbed short feedback."""
        if not self.is_configured:
            return self._unconfigured()
        cb_id = str(callback_query_id or "").strip()
        if not cb_id or _CTRL_CHAR_RE.search(cb_id):
            return {"ok": False, "configured": True, "error": "Invalid callback_query_id."}
        safe_txt = _redact_token(_CTRL_CHAR_RE.sub(" ", str(text or "")).strip(), token=self._token)[:180]
        ok, _res, err = self._call_post(
            "answerCallbackQuery",
            {"callback_query_id": cb_id, "text": safe_txt, "show_alert": bool(show_alert)},
        )
        return {"ok": ok, "configured": True, **({"error": err} if err else {})}

    def send_status_note(self, text: str, *, force: bool = False) -> dict[str, Any]:
        """Send a scrubbed, rate-limited status note strictly to allowlisted chats."""
        if not self.is_configured:
            return self._unconfigured(sent_count=0)
        safe_txt = _redact_token(str(text or "").strip(), token=self._token)[:_MAX_NOTE_CHARS]
        if not safe_txt:
            return {"ok": False, "configured": True, "sent_count": 0, "error": "Status note text is empty."}

        now_ts = float(self._clock())
        with self._lock:
            if not force and self._last_note_ts > 0 and (now_ts - self._last_note_ts) < self._min_note_interval_s:
                return {"ok": False, "configured": True, "sent_count": 0, "rate_limited": True, "error": "Rate limited."}
            self._last_note_ts = now_ts

        sent_count = 0
        failed_count = 0
        last_err = ""
        for chat_id in sorted(self._allowed_chat_ids):
            ok, _res, err = self._call_post(
                "sendMessage",
                {"chat_id": chat_id, "text": safe_txt, "disable_web_page_preview": True},
            )
            if ok:
                sent_count += 1
            else:
                failed_count += 1
                last_err = err
        return {
            "ok": sent_count > 0,
            "configured": True,
            "sent_count": sent_count,
            "failed_count": failed_count,
            **({"error": last_err} if last_err and sent_count == 0 else {}),
        }


def make_approve_fn(
    bridge: TelegramApprovalBridge,
    *,
    ttl_s: float = _DEFAULT_TTL_S,
    poll_interval_s: float = 1.0,
    max_polls: int | None = None,
    sleep_fn: Callable[[float], Any] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> Callable[[dict[str, Any]], bool]:
    """Return a MissionEngine-compatible approve_fn(req) -> bool (fail-closed False on timeout/error)."""

    def _approve(req: dict[str, Any]) -> bool:
        try:
            if not isinstance(req, Mapping) or not bridge.is_configured:
                return False
            mission_id = str(req.get("task_id") or req.get("mission_id") or "")
            step_id = str(req.get("step_id") or "")
            skill = str(req.get("skill") or "")
            tier = str(req.get("permission_tier") or req.get("tier") or "")
            reason = str(req.get("reason") or "")
            params_shape = req.get("params_shape") if "params_shape" in req else summarize_params_shape(req.get("params"))

            sent = bridge.request_approval(
                mission_id,
                step_id,
                skill,
                tier,
                params_shape,
                reason=reason,
                ttl_s=ttl_s,
            )
            if not sent.get("ok"):
                return False
            nonce = str(sent.get("nonce") or "")
            if not nonce:
                return False

            deadline = float(clock()) + max(0.0, float(ttl_s))
            offset: int | None = None
            polls = 0
            while True:
                if max_polls is not None and polls >= max_polls:
                    return False
                if float(clock()) >= deadline:
                    return False
                polls += 1
                polled = bridge.poll_updates(offset=offset)
                if not polled.get("ok"):
                    if not polled.get("configured", True):
                        return False
                else:
                    offset = polled.get("next_offset", offset)
                    for dec in polled.get("decisions") or ():
                        d_kind = dec.get("decision")
                        d_nonce = dec.get("nonce")
                        cb_id = str(dec.get("callback_query_id") or "")
                        if d_kind == "unauthorized":
                            if cb_id:
                                bridge.answer_callback(cb_id, "Unauthorized.", show_alert=True)
                            continue
                        if d_nonce != nonce:
                            continue
                        if d_kind == "approved":
                            if cb_id:
                                bridge.answer_callback(cb_id, "Approved.")
                            return True
                        if d_kind == "denied":
                            if cb_id:
                                bridge.answer_callback(cb_id, "Denied.")
                            return False
                        if d_kind in {"expired", "replay"}:
                            if cb_id:
                                bridge.answer_callback(cb_id, f"Request {d_kind}.")
                            return False
                remaining = deadline - float(clock())
                if remaining <= 0:
                    return False
                if max_polls is not None and polls >= max_polls:
                    return False
                sleep_fn(min(max(0.0, float(poll_interval_s)), remaining))
        except Exception:
            return False

    return _approve


def _adapt_telegram_status(_params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    return telegram_status()


def build_telegram_skill_specs() -> list[SkillSpec]:
    """Return readonly Telegram status SkillSpec (never adds an approval-bypass skill)."""
    return [
        SkillSpec(
            "telegram.status",
            "desktop",
            "Check Telegram approval bridge env readiness (never exposes bot token)",
            {},
            {"configured": "bool", "token_set": "bool", "allowlist_count": "int", "setup_hint": "str"},
            "readonly",
            False,
            "light",
            5.0,
            True,
            "result_ok",
            _adapt_telegram_status,
        ),
    ]
