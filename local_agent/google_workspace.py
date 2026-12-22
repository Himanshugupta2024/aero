"""Official Gmail v1 & Google Calendar v3 REST integration for Aero.

Zero mandatory new dependencies (uses ``httpx`` when available, with stdlib
``urllib.request`` fallback). Initial interactive OAuth2 consent can optionally
use ``google-auth`` + ``google-auth-oauthlib`` to generate ``google_token.json``
under ``AERO_HOME``.

Safety guarantees:
- Least-privilege scopes only (``gmail.readonly``, ``gmail.compose``,
  ``calendar.readonly``, ``calendar.events``).
- Never prints, logs, or returns OAuth tokens, refresh tokens, or client secrets.
- Honest unconfigured status (never fakes connectivity or scrapes webmail).
- Scrubs secrets and fences untrusted email/calendar content against prompt injection.
- ``gmail_create_draft`` creates drafts only (never calls ``/send``).
- ``gmail_send_draft`` strictly refuses unless ``approved is True``.
"""

from __future__ import annotations

import base64
import datetime as dt
import html
import importlib.util
import json
import logging
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Mapping

from .atomic_config import atomic_write_json
from .audit import _KV_SECRET_RE, fence_untrusted_text, sanitize_untrusted_text, scrub_audit_detail
from .brain import DEFAULT_HOME_DIR, scrub_secrets
from .email_drafter import _OUTBOUND_SECRET_RE, verify_recipient
from .memory import is_sensitive_memory
from .skill_registry import SkillSpec

try:
    import httpx  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - stdlib fallback handles missing httpx
    httpx = None

logger = logging.getLogger(__name__)

GMAIL_API_BASE = "https://gmail.googleapis.com/gmail/v1/users/me"
GCAL_API_BASE = "https://www.googleapis.com/calendar/v3/calendars/primary"
GOOGLE_TOKEN_URI = "https://oauth2.googleapis.com/token"

SCOPE_GMAIL_READONLY = "https://www.googleapis.com/auth/gmail.readonly"
SCOPE_GMAIL_COMPOSE = "https://www.googleapis.com/auth/gmail.compose"
SCOPE_CALENDAR_READONLY = "https://www.googleapis.com/auth/calendar.readonly"
SCOPE_CALENDAR_EVENTS = "https://www.googleapis.com/auth/calendar.events"

ALLOWED_SCOPES: tuple[str, ...] = (
    SCOPE_GMAIL_READONLY,
    SCOPE_GMAIL_COMPOSE,
    SCOPE_CALENDAR_READONLY,
    SCOPE_CALENDAR_EVENTS,
)
_ALLOWED_SCOPES_SET: frozenset[str] = frozenset(ALLOWED_SCOPES)
_ALLOWED_TOKEN_URIS: frozenset[str] = frozenset({GOOGLE_TOKEN_URI})

_GOOGLE_ID_RE = re.compile(r"^[A-Za-z0-9_\-]{1,128}$")
_CTRL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
_CRLF_OR_NULL_RE = re.compile(r"[\r\n\x00]")
_HTML_BLOCK_RE = re.compile(r"(?is)<(script|style)[^>]*>.*?</\1>")
_HTML_TAG_RE = re.compile(r"(?s)<[^>]+>")
_MAX_RAW_BODY_CHARS = 20000
_MAX_FENCED_BODY_CHARS = 4000
_MAX_HEADER_CHARS = 240
_DEFAULT_TIMEOUT_S = 15.0
_TOKEN_EXPIRY_LEEWAY_S = 60.0

SETUP_HINT = (
    "Configure Google OAuth locally under AERO_HOME (default ~/.aero): "
    "1) In Google Cloud Console, enable Gmail API and Google Calendar API, and create a Desktop OAuth client. "
    "2) Save the client JSON to AERO_HOME/google_credentials.json (or set GOOGLE_CREDENTIALS_PATH). "
    "3) Optionally install `pip install google-auth google-auth-oauthlib` to run a one-time local consent flow "
    "using ONLY least-privilege scopes: "
    f"{', '.join(ALLOWED_SCOPES)}. "
    "4) Save the resulting token JSON (with access_token, refresh_token, scopes, expiry) to "
    "AERO_HOME/google_token.json (or set GOOGLE_TOKEN_PATH). "
    "Note: Aero never scrapes Gmail/Calendar and never auto-sends drafts."
)


def _aero_home(environ: Mapping[str, str] | None = None) -> Path:
    env = os.environ if environ is None else environ
    raw = (env.get("AERO_HOME") or "").strip()
    if raw:
        return Path(raw).expanduser()
    return DEFAULT_HOME_DIR


def _resolve_oauth_paths(
    *,
    environ: Mapping[str, str] | None = None,
    token_path: Path | str | None = None,
    credentials_path: Path | str | None = None,
) -> tuple[Path, Path]:
    env = os.environ if environ is None else environ
    home = _aero_home(env)
    tok_raw = str(token_path).strip() if token_path is not None else (env.get("GOOGLE_TOKEN_PATH") or "").strip()
    cred_raw = (
        str(credentials_path).strip()
        if credentials_path is not None
        else (env.get("GOOGLE_CREDENTIALS_PATH") or "").strip()
    )
    tok_p = Path(tok_raw).expanduser() if tok_raw else (home / "google_token.json")
    cred_p = Path(cred_raw).expanduser() if cred_raw else (home / "google_credentials.json")
    return tok_p, cred_p


def _has_optional_google_auth() -> bool:
    try:
        return (
            importlib.util.find_spec("google.oauth2") is not None
            and importlib.util.find_spec("google_auth_oauthlib") is not None
        )
    except (ModuleNotFoundError, ValueError):
        return False


def _extract_scopes(data: Mapping[str, Any]) -> list[str]:
    raw_scopes = data.get("scopes")
    if isinstance(raw_scopes, (list, tuple)):
        items = [str(s).strip() for s in raw_scopes if str(s).strip()]
    else:
        raw_scope = data.get("scope")
        items = [s.strip() for s in str(raw_scope).split() if s.strip()] if isinstance(raw_scope, str) else []
    # Deduplicate while preserving deterministic order.
    return sorted(set(items))


def _sanitize_scope_for_display(scope: str) -> str:
    clean = _CTRL_CHAR_RE.sub("", str(scope or "")).strip()
    return scrub_secrets(clean)[:120]


def _parse_iso_datetime(raw: str, field_name: str = "timestamp") -> tuple[dt.datetime | None, str]:
    text = str(raw or "").strip()
    if not text:
        return None, f"Missing {field_name}."
    if _CTRL_CHAR_RE.search(text):
        return None, f"Invalid control characters in {field_name}."
    if "T" not in text and "t" not in text and " " not in text:
        return None, f"{field_name} must be a full ISO-8601 date-time (e.g. '2026-12-21T10:00:00+05:30')."
    normalized = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
    try:
        parsed = dt.datetime.fromisoformat(normalized)
    except ValueError:
        return None, f"Invalid ISO-8601 {field_name}: '{scrub_audit_detail(text, max_chars=80)}'."
    if parsed.tzinfo is None:
        parsed = parsed.astimezone()
    return parsed, ""


def _parse_expiry_epoch(data: Mapping[str, Any]) -> float | None:
    raw_epoch = data.get("expires_at")
    if isinstance(raw_epoch, (int, float)) and not isinstance(raw_epoch, bool):
        return float(raw_epoch)
    raw_expiry = data.get("expiry")
    if isinstance(raw_expiry, str) and raw_expiry.strip():
        parsed, err = _parse_iso_datetime(raw_expiry, "expiry")
        if not err and parsed is not None:
            return parsed.timestamp()
    return None


def _safe_header(value: Any, *, max_chars: int = _MAX_HEADER_CHARS, extra_secrets: tuple[str, ...] = ()) -> str:
    clean = _CTRL_CHAR_RE.sub(" ", str(value or ""))
    clean = " ".join(clean.split()).strip()
    if extra_secrets:
        clean = scrub_secrets(clean, extra=extra_secrets)
    return scrub_audit_detail(clean, max_chars=max_chars)


def _scrub_text(value: Any, *, max_chars: int = _MAX_RAW_BODY_CHARS, extra_secrets: tuple[str, ...] = ()) -> str:
    text = str(value or "")
    if extra_secrets:
        text = scrub_secrets(text, extra=extra_secrets)
    return scrub_audit_detail(text, max_chars=max_chars)


def _contains_outbound_secret(text: str) -> bool:
    return bool(is_sensitive_memory("", text) or _KV_SECRET_RE.search(text) or _OUTBOUND_SECRET_RE.search(text))


def _unconfigured_result(status: dict[str, Any], **extra: Any) -> dict[str, Any]:
    missing = status.get("missing") or []
    if status.get("error"):
        err = str(status["error"])
    elif missing:
        err = f"Google OAuth not configured (missing: {', '.join(missing)})."
    else:
        err = "Google OAuth is not ready with least-privilege scopes."
    out: dict[str, Any] = {
        "ok": False,
        "configured": bool(status.get("configured", False)),
        "connected": False,
        "error": err,
        "missing": list(missing),
        "setup_hint": str(status.get("setup_hint") or SETUP_HINT),
    }
    out.update(extra)
    return out


def google_oauth_status(
    *,
    environ: Mapping[str, str] | None = None,
    token_path: Path | str | None = None,
    credentials_path: Path | str | None = None,
) -> dict[str, Any]:
    """Inspect local Google OAuth token/client readiness without leaking secret values."""
    tok_p, cred_p = _resolve_oauth_paths(
        environ=environ,
        token_path=token_path,
        credentials_path=credentials_path,
    )
    cred_exists = cred_p.is_file()
    tok_exists = tok_p.is_file()
    opt_lib = _has_optional_google_auth()

    missing: list[str] = []
    if not cred_exists:
        missing.append("google_credentials.json")
    if not tok_exists:
        missing.append("google_token.json")

    base: dict[str, Any] = {
        "ok": False,
        "configured": False,
        "connected": False,
        "state": "not_configured",
        "token_path": str(tok_p),
        "credentials_path": str(cred_p),
        "token_file_exists": tok_exists,
        "credentials_file_exists": cred_exists,
        "allowed_scopes": list(ALLOWED_SCOPES),
        "granted_scopes": [],
        "excess_scopes": [],
        "scopes_ok": False,
        "has_refresh_token": False,
        "token_expired": None,
        "optional_google_auth_installed": opt_lib,
        "missing": missing,
        "setup_hint": SETUP_HINT,
    }

    if not tok_exists:
        return base

    try:
        raw_text = tok_p.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except Exception:
        base["state"] = "invalid_token_file"
        base["error"] = "google_token.json could not be parsed as valid JSON."
        return base

    if not isinstance(data, dict):
        base["state"] = "invalid_token_file"
        base["error"] = "google_token.json must contain a JSON object."
        return base

    raw_scopes = _extract_scopes(data)
    excess = [s for s in raw_scopes if s not in _ALLOWED_SCOPES_SET]
    granted_safe = [_sanitize_scope_for_display(s) for s in raw_scopes if s in _ALLOWED_SCOPES_SET]
    excess_safe = [_sanitize_scope_for_display(s) for s in excess]
    scopes_ok = bool(granted_safe) and not excess

    has_access = bool(str(data.get("access_token") or data.get("token") or "").strip())
    has_refresh = bool(str(data.get("refresh_token") or "").strip())
    expiry_ts = _parse_expiry_epoch(data)
    token_expired = (expiry_ts <= dt.datetime.now(dt.timezone.utc).timestamp() + _TOKEN_EXPIRY_LEEWAY_S) if expiry_ts is not None else None

    base["granted_scopes"] = granted_safe
    base["excess_scopes"] = excess_safe
    base["scopes_ok"] = scopes_ok
    base["has_refresh_token"] = has_refresh
    base["token_expired"] = token_expired

    if excess:
        base["configured"] = True
        base["state"] = "excess_scopes_blocked"
        base["error"] = (
            "google_token.json contains disallowed broad scope(s): "
            f"{', '.join(excess_safe)}. Re-authorize with least-privilege scopes only."
        )
        return base

    if not scopes_ok:
        base["configured"] = True
        base["state"] = "missing_scopes"
        base["error"] = (
            "google_token.json is missing required least-privilege scope metadata. "
            f"Expected subset of: {', '.join(ALLOWED_SCOPES)}."
        )
        return base

    if not (has_access or has_refresh):
        base["state"] = "incomplete_token"
        base["error"] = "google_token.json has neither access_token nor refresh_token."
        return base

    base["ok"] = True
    base["configured"] = True
    # Local file inspection cannot prove live connectivity without calling Google APIs.
    base["connected"] = False
    base["state"] = "configured_unverified"
    return base


def _read_client_secret_pair(token_data: Mapping[str, Any], cred_path: Path) -> tuple[str, str]:
    cid = str(token_data.get("client_id") or "").strip()
    csec = str(token_data.get("client_secret") or "").strip()
    if cid and csec:
        return cid, csec
    if not cred_path.is_file():
        return cid, csec
    try:
        cred_json = json.loads(cred_path.read_text(encoding="utf-8"))
    except Exception:
        return cid, csec
    if isinstance(cred_json, dict):
        block = cred_json.get("installed") or cred_json.get("web") or cred_json
        if isinstance(block, dict):
            cid = cid or str(block.get("client_id") or "").strip()
            csec = csec or str(block.get("client_secret") or "").strip()
    return cid, csec


def _http_request(
    method: str,
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    params: Any = None,
    json_body: Mapping[str, Any] | None = None,
    form_data: Mapping[str, str] | None = None,
    timeout: float = _DEFAULT_TIMEOUT_S,
    http_client: Any = None,
) -> tuple[int, Any, str]:
    """Execute an HTTPS request via injected client, httpx, or stdlib urllib."""
    req_headers = dict(headers or {})
    if http_client is not None:
        resp = http_client.request(
            method,
            url,
            headers=req_headers,
            params=params,
            json=json_body,
            data=form_data,
            timeout=timeout,
        )
        status_code = int(getattr(resp, "status_code", 0))
        raw_text = str(getattr(resp, "text", "") or "")
        try:
            payload = resp.json()
        except Exception:
            payload = None
        return status_code, payload, raw_text

    if httpx is not None:
        resp = httpx.request(
            method,
            url,
            headers=req_headers,
            params=params,
            json=json_body,
            data=form_data,
            timeout=timeout,
        )
        status_code = int(resp.status_code)
        raw_text = resp.text or ""
        try:
            payload = resp.json()
        except Exception:
            payload = None
        return status_code, payload, raw_text

    # Stdlib urllib fallback (zero extra dependencies).
    full_url = url
    if params:
        pairs = list(params.items()) if isinstance(params, Mapping) else list(params)
        query = urllib.parse.urlencode([(k, str(v)) for k, v in pairs if v is not None])
        if query:
            full_url = f"{url}?{query}"

    body_bytes: bytes | None = None
    if form_data is not None:
        body_bytes = urllib.parse.urlencode(dict(form_data)).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/x-www-form-urlencoded")
    elif json_body is not None:
        body_bytes = json.dumps(dict(json_body)).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")

    req = urllib.request.Request(full_url, data=body_bytes, headers=req_headers, method=method.upper())
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            status_code = int(r.getcode() or 200)
            raw_text = r.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        status_code = int(exc.code)
        raw_text = exc.read().decode("utf-8", errors="replace") if exc.fp is not None else ""
    try:
        payload = json.loads(raw_text) if raw_text else None
    except Exception:
        payload = None
    return status_code, payload, raw_text


def _ensure_authorized_token(
    required_scopes: tuple[str, ...],
    *,
    environ: Mapping[str, str] | None = None,
    token_path: Path | str | None = None,
    credentials_path: Path | str | None = None,
    http_client: Any = None,
) -> tuple[str | None, tuple[str, ...], dict[str, Any] | None]:
    """Validate OAuth config/scopes, refresh token if expired, and return (access_token, secret_tuple, err_dict)."""
    status = google_oauth_status(
        environ=environ,
        token_path=token_path,
        credentials_path=credentials_path,
    )
    if not status.get("ok"):
        return None, (), _unconfigured_result(status)

    granted = set(status.get("granted_scopes") or ())
    if not any(sc in granted for sc in required_scopes):
        return (
            None,
            (),
            {
                "ok": False,
                "configured": True,
                "connected": False,
                "error": (
                    "OAuth token lacks required least-privilege scope "
                    f"({', '.join(required_scopes)})."
                ),
                "setup_hint": SETUP_HINT,
            },
        )

    tok_p, cred_p = _resolve_oauth_paths(
        environ=environ,
        token_path=token_path,
        credentials_path=credentials_path,
    )
    try:
        data = json.loads(tok_p.read_text(encoding="utf-8"))
    except Exception:
        return None, (), _unconfigured_result(status, error="Failed to read google_token.json.")

    access_token = str(data.get("access_token") or data.get("token") or "").strip()
    refresh_token = str(data.get("refresh_token") or "").strip()
    client_id, client_secret = _read_client_secret_pair(data, cred_p)
    known_secrets = tuple(s for s in (access_token, refresh_token, client_secret) if len(s) >= 4)

    expiry_ts = _parse_expiry_epoch(data)
    now_ts = dt.datetime.now(dt.timezone.utc).timestamp()
    needs_refresh = (not access_token) or (expiry_ts is not None and expiry_ts <= now_ts + _TOKEN_EXPIRY_LEEWAY_S)

    if not needs_refresh:
        return access_token, known_secrets, None

    if not refresh_token:
        return (
            None,
            known_secrets,
            {
                "ok": False,
                "configured": True,
                "connected": False,
                "error": "OAuth access token is expired and no refresh_token is stored.",
                "setup_hint": SETUP_HINT,
            },
        )

    if not (client_id and client_secret):
        return (
            None,
            known_secrets,
            {
                "ok": False,
                "configured": True,
                "connected": False,
                "error": "Cannot refresh OAuth token: client_id/client_secret missing from token or google_credentials.json.",
                "setup_hint": SETUP_HINT,
            },
        )

    token_uri = str(data.get("token_uri") or GOOGLE_TOKEN_URI).strip()
    if token_uri not in _ALLOWED_TOKEN_URIS:
        return (
            None,
            known_secrets,
            {
                "ok": False,
                "configured": True,
                "connected": False,
                "error": "Refused untrusted OAuth token_uri (must be https://oauth2.googleapis.com/token).",
                "setup_hint": SETUP_HINT,
            },
        )

    try:
        code, payload, _raw = _http_request(
            "POST",
            token_uri,
            form_data={
                "client_id": client_id,
                "client_secret": client_secret,
                "refresh_token": refresh_token,
                "grant_type": "refresh_token",
            },
            timeout=_DEFAULT_TIMEOUT_S,
            http_client=http_client,
        )
    except Exception as exc:
        err_msg = _scrub_text(f"OAuth token refresh failed: {type(exc).__name__}", max_chars=240, extra_secrets=known_secrets)
        return None, known_secrets, {"ok": False, "configured": True, "connected": False, "error": err_msg}

    if code != 200 or not isinstance(payload, dict) or not str(payload.get("access_token") or "").strip():
        return (
            None,
            known_secrets,
            {
                "ok": False,
                "configured": True,
                "connected": False,
                "error": f"OAuth token refresh rejected (HTTP {code}). Re-authorize under AERO_HOME.",
                "setup_hint": SETUP_HINT,
            },
        )

    new_access = str(payload["access_token"]).strip()
    expires_in = payload.get("expires_in")
    new_expiry_ts = now_ts + (float(expires_in) if isinstance(expires_in, (int, float)) else 3600.0)
    updated = dict(data)
    updated["access_token"] = new_access
    if "token" in updated:
        updated["token"] = new_access
    updated["expires_at"] = new_expiry_ts
    updated["expiry"] = dt.datetime.fromtimestamp(new_expiry_ts, tz=dt.timezone.utc).isoformat()
    if payload.get("scope"):
        refreshed_scopes = _extract_scopes({"scope": payload["scope"]})
        if any(s not in _ALLOWED_SCOPES_SET for s in refreshed_scopes):
            all_sec = tuple(s for s in (*known_secrets, new_access) if len(s) >= 4)
            return (
                None,
                all_sec,
                {
                    "ok": False,
                    "configured": True,
                    "connected": False,
                    "error": "Refreshed token returned disallowed broad scope(s); refused.",
                },
            )
        updated["scopes"] = refreshed_scopes

    ok_save, save_err = atomic_write_json(tok_p, updated, keep_backup=False)
    if not ok_save:
        logger.warning(
            "Could not persist refreshed Google OAuth token: %s",
            _scrub_text(save_err, max_chars=160, extra_secrets=(*known_secrets, new_access)),
        )

    all_secrets = tuple(s for s in (*known_secrets, new_access) if len(s) >= 4)
    return new_access, all_secrets, None


def _api_call(
    method: str,
    url: str,
    *,
    access_token: str,
    secrets: tuple[str, ...],
    params: Any = None,
    json_body: Mapping[str, Any] | None = None,
    http_client: Any = None,
) -> tuple[bool, int, Any, str]:
    headers = {"Authorization": f"Bearer {access_token}"}
    try:
        code, payload, raw = _http_request(
            method,
            url,
            headers=headers,
            params=params,
            json_body=json_body,
            timeout=_DEFAULT_TIMEOUT_S,
            http_client=http_client,
        )
    except Exception as exc:
        msg = _scrub_text(f"Google API request failed: {type(exc).__name__}", max_chars=240, extra_secrets=secrets)
        return False, 0, None, msg
    if 200 <= code < 300:
        return True, code, payload, ""
    detail = ""
    if isinstance(payload, dict):
        err_obj = payload.get("error")
        if isinstance(err_obj, dict):
            detail = str(err_obj.get("message") or "")
        elif isinstance(err_obj, str):
            detail = err_obj
    if not detail:
        detail = raw[:200]
    safe_detail = _scrub_text(detail, max_chars=240, extra_secrets=secrets)
    return False, code, payload, f"Google API HTTP {code}: {safe_detail}" if safe_detail else f"Google API HTTP {code}."


def _validate_google_id(raw_id: str, label: str = "message_id") -> tuple[str, str]:
    clean = str(raw_id or "").strip()
    if not _GOOGLE_ID_RE.match(clean):
        return "", f"Invalid {label}."
    return clean, ""


def _decode_base64url(encoded: str) -> str:
    raw = str(encoded or "").strip()
    if not raw:
        return ""
    padded = raw + "=" * (-len(raw) % 4)
    try:
        data = base64.urlsafe_b64decode(padded.encode("ascii"))
    except Exception:
        return ""
    return data.decode("utf-8", errors="replace")


def _strip_html(text: str) -> str:
    cleaned = _HTML_BLOCK_RE.sub(" ", text or "")
    cleaned = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</li>", "\n", cleaned)
    cleaned = _HTML_TAG_RE.sub("", cleaned)
    return html.unescape(cleaned)


def _extract_gmail_body(payload: Mapping[str, Any] | None) -> str:
    if not isinstance(payload, Mapping):
        return ""
    plain_parts: list[str] = []
    html_parts: list[str] = []

    def _walk(node: Mapping[str, Any]) -> None:
        mime = str(node.get("mimeType") or "").lower()
        body = node.get("body")
        data = str(body.get("data") or "") if isinstance(body, Mapping) else ""
        if mime == "text/plain" and data:
            plain_parts.append(_decode_base64url(data))
        elif mime == "text/html" and data:
            html_parts.append(_strip_html(_decode_base64url(data)))
        elif not mime and data:
            plain_parts.append(_decode_base64url(data))
        parts = node.get("parts")
        if isinstance(parts, list):
            for child in parts:
                if isinstance(child, Mapping):
                    _walk(child)

    _walk(payload)
    joined = "\n".join(plain_parts).strip() or "\n".join(html_parts).strip()
    return joined[:_MAX_RAW_BODY_CHARS]


def _extract_headers(payload: Mapping[str, Any] | None, *, extra_secrets: tuple[str, ...] = ()) -> dict[str, str]:
    headers: dict[str, str] = {}
    if not isinstance(payload, Mapping):
        return headers
    raw_list = payload.get("headers")
    if not isinstance(raw_list, list):
        return headers
    wanted = {"from", "to", "subject", "date", "message-id"}
    for entry in raw_list:
        if not isinstance(entry, Mapping):
            continue
        name = str(entry.get("name") or "").strip().lower()
        if name in wanted and name not in headers:
            headers[name] = _safe_header(entry.get("value") or "", extra_secrets=extra_secrets)
    return headers


def gmail_list_messages(
    query: str = "",
    max_results: int = 10,
    *,
    environ: Mapping[str, str] | None = None,
    token_path: Path | str | None = None,
    credentials_path: Path | str | None = None,
    http_client: Any = None,
) -> dict[str, Any]:
    """List Gmail messages (read-only), scrubbing secrets and fencing untrusted snippets."""
    raw_q = str(query or "")
    if _CRLF_OR_NULL_RE.search(raw_q):
        return {"ok": False, "items": [], "count": 0, "error": "Query contains forbidden control/newline characters."}
    clean_q = raw_q.strip()[:300]
    limit = max(1, min(50, int(max_results)))

    token, secrets, err = _ensure_authorized_token(
        (SCOPE_GMAIL_READONLY,),
        environ=environ,
        token_path=token_path,
        credentials_path=credentials_path,
        http_client=http_client,
    )
    if err or not token:
        return {**(err or {}), "items": [], "count": 0}

    params: dict[str, Any] = {"maxResults": limit}
    if clean_q:
        params["q"] = clean_q
    ok, _code, payload, api_err = _api_call(
        "GET",
        f"{GMAIL_API_BASE}/messages",
        access_token=token,
        secrets=secrets,
        params=params,
        http_client=http_client,
    )
    if not ok:
        return {"ok": False, "configured": True, "items": [], "count": 0, "error": api_err}

    stubs = payload.get("messages") if isinstance(payload, dict) else []
    if not isinstance(stubs, list):
        stubs = []

    items: list[dict[str, Any]] = []
    for stub in stubs[:limit]:
        if not isinstance(stub, Mapping):
            continue
        mid, id_err = _validate_google_id(str(stub.get("id") or ""))
        if id_err:
            continue
        tid = str(stub.get("threadId") or "").strip()
        m_ok, _m_code, msg_payload, _m_err = _api_call(
            "GET",
            f"{GMAIL_API_BASE}/messages/{mid}",
            access_token=token,
            secrets=secrets,
            params=[("format", "metadata"), ("metadataHeaders", "From"), ("metadataHeaders", "To"), ("metadataHeaders", "Subject"), ("metadataHeaders", "Date")],
            http_client=http_client,
        )
        if not m_ok or not isinstance(msg_payload, Mapping):
            items.append({
                "id": mid,
                "thread_id": tid,
                "from": "",
                "subject": "",
                "date": "",
                "fenced_snippet": "",
                "safety_flags": [],
            })
            continue
        hdrs = _extract_headers(msg_payload.get("payload") if isinstance(msg_payload.get("payload"), Mapping) else None, extra_secrets=secrets)
        raw_snippet = _scrub_text(msg_payload.get("snippet") or "", max_chars=500, extra_secrets=secrets)
        _, flags = sanitize_untrusted_text(raw_snippet, max_chars=500)
        items.append({
            "id": mid,
            "thread_id": str(msg_payload.get("threadId") or tid).strip(),
            "from": hdrs.get("from", ""),
            "to": hdrs.get("to", ""),
            "subject": hdrs.get("subject", ""),
            "date": hdrs.get("date", ""),
            "fenced_snippet": fence_untrusted_text("GMAIL", raw_snippet, max_chars=500),
            "safety_flags": flags,
        })

    return {
        "ok": True,
        "configured": True,
        "connected": True,
        "query": clean_q,
        "items": items,
        "count": len(items),
    }


def gmail_get_message(
    message_id: str,
    *,
    environ: Mapping[str, str] | None = None,
    token_path: Path | str | None = None,
    credentials_path: Path | str | None = None,
    http_client: Any = None,
) -> dict[str, Any]:
    """Fetch a single Gmail message (read-only), returning CRLF-safe headers and fenced scrubbed body."""
    mid, id_err = _validate_google_id(message_id, "message_id")
    if id_err:
        return {"ok": False, "error": id_err}

    token, secrets, err = _ensure_authorized_token(
        (SCOPE_GMAIL_READONLY,),
        environ=environ,
        token_path=token_path,
        credentials_path=credentials_path,
        http_client=http_client,
    )
    if err or not token:
        return err or {"ok": False, "configured": False, "error": "Google OAuth not configured."}

    ok, _code, payload, api_err = _api_call(
        "GET",
        f"{GMAIL_API_BASE}/messages/{mid}",
        access_token=token,
        secrets=secrets,
        params={"format": "full"},
        http_client=http_client,
    )
    if not ok or not isinstance(payload, Mapping):
        return {"ok": False, "configured": True, "error": api_err or "Failed to load Gmail message."}

    msg_payload = payload.get("payload") if isinstance(payload.get("payload"), Mapping) else None
    hdrs = _extract_headers(msg_payload, extra_secrets=secrets)
    raw_body = _extract_gmail_body(msg_payload) or str(payload.get("snippet") or "")
    scrubbed_body = _scrub_text(raw_body, max_chars=_MAX_FENCED_BODY_CHARS, extra_secrets=secrets)
    _, flags = sanitize_untrusted_text(scrubbed_body, max_chars=_MAX_FENCED_BODY_CHARS)
    label_ids = [
        _safe_header(lbl, max_chars=48, extra_secrets=secrets)
        for lbl in (payload.get("labelIds") or ())
        if isinstance(lbl, str)
    ]

    return {
        "ok": True,
        "configured": True,
        "connected": True,
        "id": mid,
        "thread_id": str(payload.get("threadId") or "").strip(),
        "headers": hdrs,
        "from": hdrs.get("from", ""),
        "to": hdrs.get("to", ""),
        "subject": hdrs.get("subject", ""),
        "date": hdrs.get("date", ""),
        "label_ids": label_ids,
        "fenced_body": fence_untrusted_text("GMAIL", scrubbed_body, max_chars=_MAX_FENCED_BODY_CHARS),
        "safety_flags": flags,
    }


def _validate_draft_fields(to: str, subject: str, body: str) -> tuple[dict[str, str] | None, str]:
    raw_to = str(to or "")
    raw_subject = str(subject or "")
    raw_body = str(body or "")

    if _CRLF_OR_NULL_RE.search(raw_to):
        return None, "Recipient contains forbidden CRLF or null characters."
    if _CRLF_OR_NULL_RE.search(raw_subject):
        return None, "Subject contains forbidden CRLF or null characters."
    if "\x00" in raw_body:
        return None, "Body contains forbidden null characters."

    rec = verify_recipient(raw_to)
    if not rec.get("ok"):
        return None, str(rec.get("error") or "Invalid recipient.")
    clean_to = str(rec["email"])
    if _CRLF_OR_NULL_RE.search(clean_to):
        return None, "Resolved recipient contains forbidden CRLF or null characters."

    clean_subject = raw_subject.strip()[:200]
    if not clean_subject:
        return None, "Subject is required."
    clean_body = raw_body[:10000]
    if _contains_outbound_secret(f"{clean_subject}\n{clean_body}"):
        return None, "Refused to put secrets, passwords, OTPs, or API keys in a Gmail draft."

    return {"to": clean_to, "subject": clean_subject, "body": clean_body}, ""


def gmail_create_draft(
    to: str,
    subject: str,
    body: str,
    *,
    environ: Mapping[str, str] | None = None,
    token_path: Path | str | None = None,
    credentials_path: Path | str | None = None,
    http_client: Any = None,
) -> dict[str, Any]:
    """Create a Gmail draft ONLY (never calls /send)."""
    fields, v_err = _validate_draft_fields(to, subject, body)
    if v_err or not fields:
        return {"ok": False, "sent": False, "error": v_err or "Invalid draft input."}

    token, secrets, err = _ensure_authorized_token(
        (SCOPE_GMAIL_COMPOSE,),
        environ=environ,
        token_path=token_path,
        credentials_path=credentials_path,
        http_client=http_client,
    )
    if err or not token:
        return {**(err or {}), "sent": False}

    msg = EmailMessage()
    msg["To"] = fields["to"]
    msg["Subject"] = fields["subject"]
    msg.set_content(fields["body"], charset="utf-8")
    raw_b64 = base64.urlsafe_b64encode(msg.as_bytes()).decode("ascii").rstrip("=")

    ok, _code, payload, api_err = _api_call(
        "POST",
        f"{GMAIL_API_BASE}/drafts",
        access_token=token,
        secrets=secrets,
        json_body={"message": {"raw": raw_b64}},
        http_client=http_client,
    )
    if not ok or not isinstance(payload, Mapping):
        return {"ok": False, "configured": True, "sent": False, "error": api_err or "Failed to create Gmail draft."}

    draft_id = str(payload.get("id") or "").strip()
    msg_obj = payload.get("message") if isinstance(payload.get("message"), Mapping) else {}
    message_id = str(msg_obj.get("id") or "").strip()
    if not draft_id:
        return {
            "ok": False,
            "configured": True,
            "sent": False,
            "error": "Gmail API returned no draft id — draft creation unconfirmed.",
        }

    return {
        "ok": True,
        "configured": True,
        "connected": True,
        "sent": False,
        "draft_id": draft_id,
        "message_id": message_id,
        "to": fields["to"],
        "subject": fields["subject"],
        "note": "Draft created only (never sent). Explicit user approval is required to call gmail_send_draft.",
    }


def gmail_send_draft(
    draft_id: str,
    *,
    approved: bool = False,
    environ: Mapping[str, str] | None = None,
    token_path: Path | str | None = None,
    credentials_path: Path | str | None = None,
    http_client: Any = None,
) -> dict[str, Any]:
    """Send an existing Gmail draft ONLY when ``approved is True`` (explicit approval gate)."""
    if approved is not True:
        logger.warning(
            "Blocked gmail_send_draft: sending an email draft requires explicit user approval (approved=True)."
        )
        return {
            "ok": False,
            "sent": False,
            "state": "awaiting_approval",
            "error": "Sending a Gmail draft requires explicit user approval (approved=True). Draft was NOT sent.",
        }

    did, id_err = _validate_google_id(draft_id, "draft_id")
    if id_err:
        return {"ok": False, "sent": False, "error": id_err}

    token, secrets, err = _ensure_authorized_token(
        (SCOPE_GMAIL_COMPOSE,),
        environ=environ,
        token_path=token_path,
        credentials_path=credentials_path,
        http_client=http_client,
    )
    if err or not token:
        return {**(err or {}), "sent": False}

    logger.info("Sending explicitly approved Gmail draft id=%s.", did)
    ok, _code, payload, api_err = _api_call(
        "POST",
        f"{GMAIL_API_BASE}/drafts/send",
        access_token=token,
        secrets=secrets,
        json_body={"id": did},
        http_client=http_client,
    )
    if not ok or not isinstance(payload, Mapping):
        return {"ok": False, "configured": True, "sent": False, "state": "api_error", "error": api_err or "Draft send failed."}

    msg_id = str(payload.get("id") or "").strip()
    if not msg_id:
        return {
            "ok": False,
            "configured": True,
            "sent": False,
            "state": "unconfirmed",
            "error": "Gmail API returned no sent message id — do not assume sent.",
        }

    return {
        "ok": True,
        "configured": True,
        "connected": True,
        "sent": True,
        "state": "submitted",
        "draft_id": did,
        "message_id": msg_id,
        "thread_id": str(payload.get("threadId") or "").strip(),
    }


def calendar_list_events(
    time_min: str = "",
    time_max: str = "",
    max_results: int = 15,
    *,
    environ: Mapping[str, str] | None = None,
    token_path: Path | str | None = None,
    credentials_path: Path | str | None = None,
    http_client: Any = None,
) -> dict[str, Any]:
    """List events from primary Google Calendar (read-only), scrubbing and fencing descriptions."""
    min_dt: dt.datetime | None = None
    max_dt: dt.datetime | None = None
    if str(time_min or "").strip():
        min_dt, e_min = _parse_iso_datetime(time_min, "time_min")
        if e_min:
            return {"ok": False, "items": [], "count": 0, "error": e_min}
    if str(time_max or "").strip():
        max_dt, e_max = _parse_iso_datetime(time_max, "time_max")
        if e_max:
            return {"ok": False, "items": [], "count": 0, "error": e_max}
    if min_dt is not None and max_dt is not None and min_dt >= max_dt:
        return {"ok": False, "items": [], "count": 0, "error": "time_min must be strictly before time_max."}

    limit = max(1, min(50, int(max_results)))
    token, secrets, err = _ensure_authorized_token(
        (SCOPE_CALENDAR_READONLY, SCOPE_CALENDAR_EVENTS),
        environ=environ,
        token_path=token_path,
        credentials_path=credentials_path,
        http_client=http_client,
    )
    if err or not token:
        return {**(err or {}), "items": [], "count": 0}

    params: dict[str, Any] = {
        "singleEvents": "true",
        "orderBy": "startTime",
        "maxResults": limit,
    }
    if min_dt is not None:
        params["timeMin"] = min_dt.isoformat()
    if max_dt is not None:
        params["timeMax"] = max_dt.isoformat()

    ok, _code, payload, api_err = _api_call(
        "GET",
        f"{GCAL_API_BASE}/events",
        access_token=token,
        secrets=secrets,
        params=params,
        http_client=http_client,
    )
    if not ok or not isinstance(payload, Mapping):
        return {"ok": False, "configured": True, "items": [], "count": 0, "error": api_err or "Failed to list calendar events."}

    raw_items = payload.get("items")
    if not isinstance(raw_items, list):
        raw_items = []

    items: list[dict[str, Any]] = []
    for ev in raw_items[:limit]:
        if not isinstance(ev, Mapping):
            continue
        st = ev.get("start") if isinstance(ev.get("start"), Mapping) else {}
        en = ev.get("end") if isinstance(ev.get("end"), Mapping) else {}
        desc_scrubbed = _scrub_text(ev.get("description") or "", max_chars=800, extra_secrets=secrets)
        _, flags = sanitize_untrusted_text(desc_scrubbed, max_chars=800)
        html_link = str(ev.get("htmlLink") or "").strip()
        if not html_link.startswith("https://"):
            html_link = ""
        items.append({
            "id": str(ev.get("id") or "").strip(),
            "summary": _safe_header(ev.get("summary") or "", max_chars=200, extra_secrets=secrets),
            "start": str(st.get("dateTime") or st.get("date") or "").strip(),
            "end": str(en.get("dateTime") or en.get("date") or "").strip(),
            "location": _safe_header(ev.get("location") or "", max_chars=200, extra_secrets=secrets),
            "status": _safe_header(ev.get("status") or "", max_chars=40, extra_secrets=secrets),
            "html_link": html_link,
            "fenced_description": fence_untrusted_text("GCAL", desc_scrubbed, max_chars=800) if desc_scrubbed else "",
            "safety_flags": flags,
        })

    return {
        "ok": True,
        "configured": True,
        "connected": True,
        "items": items,
        "count": len(items),
    }


def _validate_event_fields(
    summary: str,
    start_iso: str,
    end_iso: str,
    description: str = "",
    location: str = "",
) -> tuple[dict[str, str] | None, str]:
    raw_summary = str(summary or "")
    raw_location = str(location or "")
    if _CRLF_OR_NULL_RE.search(raw_summary):
        return None, "Event summary contains forbidden control/newline characters."
    if _CRLF_OR_NULL_RE.search(raw_location):
        return None, "Event location contains forbidden control/newline characters."
    clean_summary = _safe_header(raw_summary, max_chars=200)
    if not clean_summary:
        return None, "Event summary is required."

    start_dt, s_err = _parse_iso_datetime(start_iso, "start_iso")
    if s_err or start_dt is None:
        return None, s_err or "Invalid start_iso."
    end_dt, e_err = _parse_iso_datetime(end_iso, "end_iso")
    if e_err or end_dt is None:
        return None, e_err or "Invalid end_iso."
    if start_dt >= end_dt:
        return None, "Event start_iso must be strictly before end_iso."

    return {
        "summary": clean_summary,
        "start_iso": start_dt.isoformat(),
        "end_iso": end_dt.isoformat(),
        "description": _scrub_text(description or "", max_chars=2000),
        "location": _safe_header(raw_location, max_chars=200),
    }, ""


def calendar_create_event(
    summary: str,
    start_iso: str,
    end_iso: str,
    description: str = "",
    location: str = "",
    *,
    environ: Mapping[str, str] | None = None,
    token_path: Path | str | None = None,
    credentials_path: Path | str | None = None,
    http_client: Any = None,
) -> dict[str, Any]:
    """Create an event on primary Google Calendar after validating ISO timestamps and scrubbing secrets."""
    fields, v_err = _validate_event_fields(summary, start_iso, end_iso, description, location)
    if v_err or not fields:
        return {"ok": False, "error": v_err or "Invalid calendar event input."}

    token, secrets, err = _ensure_authorized_token(
        (SCOPE_CALENDAR_EVENTS,),
        environ=environ,
        token_path=token_path,
        credentials_path=credentials_path,
        http_client=http_client,
    )
    if err or not token:
        return err or {"ok": False, "configured": False, "error": "Google OAuth not configured."}

    body: dict[str, Any] = {
        "summary": fields["summary"],
        "start": {"dateTime": fields["start_iso"]},
        "end": {"dateTime": fields["end_iso"]},
    }
    if fields["description"]:
        body["description"] = fields["description"]
    if fields["location"]:
        body["location"] = fields["location"]

    ok, _code, payload, api_err = _api_call(
        "POST",
        f"{GCAL_API_BASE}/events",
        access_token=token,
        secrets=secrets,
        json_body=body,
        http_client=http_client,
    )
    if not ok or not isinstance(payload, Mapping):
        return {"ok": False, "configured": True, "error": api_err or "Failed to create calendar event."}

    event_id = str(payload.get("id") or "").strip()
    if not event_id:
        return {"ok": False, "configured": True, "error": "Calendar API returned no event id — creation unconfirmed."}
    html_link = str(payload.get("htmlLink") or "").strip()
    if not html_link.startswith("https://"):
        html_link = ""

    return {
        "ok": True,
        "configured": True,
        "connected": True,
        "event_id": event_id,
        "summary": fields["summary"],
        "start": fields["start_iso"],
        "end": fields["end_iso"],
        "location": fields["location"],
        "html_link": html_link,
    }


def _adapt_gmail_status(_params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    return google_oauth_status()


def _adapt_gmail_list(params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    return gmail_list_messages(
        query=str(params.get("query") or ""),
        max_results=int(params.get("max_results") or 10),
    )


def _adapt_gmail_read(params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    return gmail_get_message(str(params["message_id"]))


def _adapt_gmail_draft(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    if ctx.get("dry_run"):
        fields, err = _validate_draft_fields(
            str(params.get("to") or ""),
            str(params.get("subject") or ""),
            str(params.get("body") or ""),
        )
        if err or not fields:
            return {"ok": False, "dry_run": True, "sent": False, "error": err or "Invalid draft input."}
        return {"ok": True, "dry_run": True, "sent": False, "to": fields["to"], "subject": fields["subject"]}
    return gmail_create_draft(
        str(params["to"]),
        str(params["subject"]),
        str(params["body"]),
    )


def _adapt_gmail_send_draft(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    if ctx.get("dry_run"):
        return {
            "ok": False,
            "dry_run": True,
            "sent": False,
            "state": "dry_run_blocked",
            "error": "Dry run: Gmail draft send skipped.",
        }
    approved = (params.get("approved") is True) and (ctx.get("approved") is not False)
    return gmail_send_draft(str(params["draft_id"]), approved=approved)


def _adapt_gcal_list(params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    return calendar_list_events(
        time_min=str(params.get("time_min") or ""),
        time_max=str(params.get("time_max") or ""),
        max_results=int(params.get("max_results") or 15),
    )


def _adapt_gcal_create_event(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    if ctx.get("dry_run"):
        fields, err = _validate_event_fields(
            str(params.get("summary") or ""),
            str(params.get("start_iso") or ""),
            str(params.get("end_iso") or ""),
            str(params.get("description") or ""),
            str(params.get("location") or ""),
        )
        if err or not fields:
            return {"ok": False, "dry_run": True, "error": err or "Invalid event input."}
        return {
            "ok": True,
            "dry_run": True,
            "summary": fields["summary"],
            "start": fields["start_iso"],
            "end": fields["end_iso"],
        }
    approved = (params.get("approved") is True) and (ctx.get("approved") is not False)
    if not approved:
        return {
            "ok": False,
            "state": "approval_required",
            "needs_user": True,
            "error": "Explicit approval (approved=True) is required before creating a Google Calendar event.",
        }
    return calendar_create_event(
        str(params["summary"]),
        str(params["start_iso"]),
        str(params["end_iso"]),
        description=str(params.get("description") or ""),
        location=str(params.get("location") or ""),
    )


def build_google_skill_specs() -> list[SkillSpec]:
    """Return typed SkillSpecs for Gmail & Google Calendar (ready to register in SkillRegistry)."""
    return [
        SkillSpec(
            "gmail.status",
            "email",
            "Check Google Workspace OAuth readiness and least-privilege scopes (never leaks tokens)",
            {},
            {"configured": "bool", "connected": "bool", "scopes_ok": "bool", "setup_hint": "str"},
            "readonly",
            False,
            "light",
            5.0,
            True,
            "result_ok",
            _adapt_gmail_status,
        ),
        SkillSpec(
            "gmail.list",
            "email",
            "List Gmail messages read-only with secret scrubbing and prompt-injection fencing",
            {"query": "str", "max_results": "int"},
            {"items": "list", "count": "int"},
            "readonly",
            True,
            "light",
            20.0,
            True,
            "result_ok",
            _adapt_gmail_list,
        ),
        SkillSpec(
            "gmail.read",
            "email",
            "Read a single Gmail message with CRLF-safe headers, secret scrubbing, and untrusted fencing",
            {"message_id": "str"},
            {"headers": "dict", "fenced_body": "str", "safety_flags": "list"},
            "readonly",
            True,
            "light",
            15.0,
            True,
            "result_ok",
            _adapt_gmail_read,
            ("message_id",),
        ),
        SkillSpec(
            "gmail.draft",
            "email",
            "Create a Gmail draft ONLY (blocks CRLF/secrets, never sends)",
            {"to": "str", "subject": "str", "body": "str"},
            {"draft_id": "str", "sent": "bool"},
            "reversible_local",
            True,
            "light",
            15.0,
            False,
            "result_ok",
            _adapt_gmail_draft,
            ("to", "subject", "body"),
            adapter_mode="draft_only",
        ),
        SkillSpec(
            "gmail.send_draft",
            "email",
            "Send an existing Gmail draft ONLY with explicit approval (approved=True)",
            {"draft_id": "str", "approved": "bool"},
            {"sent": "bool", "message_id": "str", "state": "str"},
            "external_comms",
            True,
            "light",
            15.0,
            False,
            "result_ok",
            _adapt_gmail_send_draft,
            ("draft_id",),
            adapter_mode="gated_manual_handoff",
        ),
        SkillSpec(
            "gcal.list",
            "calendar",
            "List primary Google Calendar events read-only with scrubbed, fenced descriptions",
            {"time_min": "str", "time_max": "str", "max_results": "int"},
            {"items": "list", "count": "int"},
            "readonly",
            True,
            "light",
            15.0,
            True,
            "result_ok",
            _adapt_gcal_list,
        ),
        SkillSpec(
            "gcal.create_event",
            "calendar",
            "Create a Google Calendar event after ISO timestamp validation and secret scrubbing",
            {"summary": "str", "start_iso": "str", "end_iso": "str", "description": "str", "location": "str"},
            {"event_id": "str", "start": "str", "end": "str"},
            "external_comms",
            True,
            "light",
            15.0,
            False,
            "result_ok",
            _adapt_gcal_create_event,
            ("summary", "start_iso", "end_iso"),
            adapter_mode="gated_manual_handoff",
        ),
    ]
