"""Unified canonical secret & PII redaction helper for Aero 2.0.

Merges patterns from local_agent/brain.py, aero_core/redact.py, audit.py,
mcp_client.py, and telegram_approval.py so callers share one scrubber.
"""

from __future__ import annotations

import re
from typing import Any

_PROVIDER_TOKEN_RE = re.compile(
    r"(?:"
    r"sk-[A-Za-z0-9\-_]{16,}|"
    r"gsk_[A-Za-z0-9]{16,}|"
    r"AIza[0-9A-Za-z\-_]{20,}|"
    r"AQ\.[0-9A-Za-z\-_.]{16,}|"
    r"ghp_[0-9A-Za-z]{20,}|github_pat_[0-9A-Za-z_]{20,}|gho_[0-9A-Za-z]{20,}|"
    r"xox[abprs]-[0-9A-Za-z\-]{10,}|"
    r"tvly-[0-9A-Za-z\-_]{16,}|fc-[0-9A-Za-z\-_]{16,}|pplx-[0-9A-Za-z\-_]{16,}|"
    r"vck_[0-9A-Za-z\-_]{16,}|"
    r"eyJ[A-Za-z0-9\-_]{10,}\.[A-Za-z0-9\-_]{10,}\.[A-Za-z0-9\-_]{10,}|"
    r"\b\d{6,15}:[A-Za-z0-9_-]{20,80}\b"
    r")",
    re.I,
)
_TELEGRAM_PATH_RE = re.compile(r"(/bot)\d{6,15}:[A-Za-z0-9_-]{20,80}(/)", re.I)
_AUTH_HEADER_RE = re.compile(
    r"(?i)\b(authorization\s*[:=]\s*(?:bearer|basic|token|apikey)\s+)([^\s,;\"']+)"
)
_BEARER_RE = re.compile(r"(?i)\b(bearer\s+)[0-9A-Za-z\-._~+/]+=*")
_URL_CRED_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.\-]*://)([^/\s:@]+):([^/\s@]+)@")
_QUERY_SECRET_RE = re.compile(
    r"(?i)([?&](?:api[_-]?key|key|token|access_token|sig|signature|accountkey)=)([^&\s\"']+)"
)
_HEADER_FLAG_RE = re.compile(r"(--header(?:=|\s+))(\"[^\"]*\"|'[^']*'|\S+)", re.I)
_KV_RE = re.compile(
    r'(?i)\b(password|passwd|passcode|passphrase|private_key|api[\s_-]*key|secret|token|cookie|otp|cvv|pin|aadhaar|pan|ssn|credit_card|x-goog-api-key)\s*([:=])\s*(?:"[^"]*"|\'[^\']*\'|[^\s,;)]+)'
)
_SENSITIVE_DICT_KEYS = frozenset({
    "key", "api_key", "apikey", "token", "access_token", "refresh_token",
    "secret", "password", "passwd", "passcode", "passphrase", "private_key",
    "authorization", "cookie", "header", "headers", "otp", "cvv", "pin",
    "aadhaar", "credit_card",
})


def redact_text(text: str, extra_secrets: tuple[str, ...] = (), *, max_chars: int = 0) -> str:
    """Scrub known API keys, JWTs, URL creds, Telegram tokens, headers, and inline secret KV pairs."""
    out = str(text or "")
    for sec in extra_secrets:
        if sec and len(sec) >= 6:
            out = out.replace(sec, "***")
    out = _TELEGRAM_PATH_RE.sub(r"\1***\2", out)
    out = _URL_CRED_RE.sub(r"\1***:***@", out)
    out = _QUERY_SECRET_RE.sub(r"\1***", out)
    out = _AUTH_HEADER_RE.sub(r"\1***", out)
    out = _BEARER_RE.sub(r"\1***", out)
    out = _HEADER_FLAG_RE.sub(r"\1***", out)
    out = _KV_RE.sub(r"\1\2***", out)
    out = _PROVIDER_TOKEN_RE.sub("***", out)
    if max_chars > 0 and len(out) > max_chars:
        out = out[:max_chars]
    return out


def redact_obj(value: Any, extra_secrets: tuple[str, ...] = ()) -> Any:
    """Recursively redact strings and sensitive keys inside JSON-like structures."""
    if isinstance(value, str):
        return redact_text(value, extra_secrets)
    if isinstance(value, dict):
        return {
            str(k): ("***" if str(k).lower() in _SENSITIVE_DICT_KEYS else redact_obj(v, extra_secrets))
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact_obj(item, extra_secrets) for item in value]
    return value
