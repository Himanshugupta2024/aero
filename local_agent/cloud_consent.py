"""Deny-by-default cloud vision consent store for Aero.

Stores only consent metadata and SHA-256 hashes of issued tokens under
`%AERO_HOME%/cloud_consent.json` (or `~/.aero/cloud_consent.json`).
API keys and raw consent tokens are NEVER persisted to disk.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import secrets
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

_SCHEMA_VERSION = 1
_MAX_STORE_BYTES = 65_536
_DEFAULT_TTL_S = 86400.0
_TOKEN_PREFIX = "aero_cc_"
_LOCK = threading.Lock()


def default_consent_path() -> Path:
    """Resolve the consent JSON path dynamically from AERO_HOME or ~/.aero."""
    base = Path(os.environ.get("AERO_HOME") or (Path.home() / ".aero"))
    return base / "cloud_consent.json"


def _resolve_path(path: Path | None) -> Path:
    return Path(path) if path is not None else default_consent_path()


def _norm_provider(provider: str) -> str:
    return str(provider or "").strip().lower()


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _empty_store() -> dict[str, Any]:
    return {"version": _SCHEMA_VERSION, "providers": {}}


def _sanitize_record(rec: Any) -> dict[str, Any] | None:
    if not isinstance(rec, dict):
        return None
    granted = rec.get("granted") is True
    token_sha256 = rec.get("token_sha256")
    if not isinstance(token_sha256, str):
        token_sha256 = ""
    token_sha256 = token_sha256.strip().lower()
    if len(token_sha256) != 64 or any(c not in "0123456789abcdef" for c in token_sha256):
        token_sha256 = ""
    try:
        issued_raw = rec.get("issued_at", 0.0)
        issued_at = 0.0 if isinstance(issued_raw, bool) else float(issued_raw or 0.0)
        if not math.isfinite(issued_at):
            issued_at = 0.0
    except (TypeError, ValueError):
        issued_at = 0.0
    try:
        exp_raw = rec.get("expires_at", 0.0)
        expires_at = 0.0 if isinstance(exp_raw, bool) else float(exp_raw or 0.0)
        if not math.isfinite(expires_at):
            expires_at = 0.0
    except (TypeError, ValueError):
        expires_at = 0.0
    return {
        "granted": granted,
        "token_sha256": token_sha256,
        "issued_at": issued_at,
        "expires_at": expires_at,
    }


def _load_store(dst: Path) -> dict[str, Any]:
    if not dst.is_file():
        return _empty_store()
    try:
        if dst.stat().st_size > _MAX_STORE_BYTES:
            return _empty_store()
        raw = json.loads(dst.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return _empty_store()
        raw_providers = raw.get("providers")
        if not isinstance(raw_providers, dict):
            return _empty_store()
        clean_providers: dict[str, dict[str, Any]] = {}
        for k, v in raw_providers.items():
            prov = _norm_provider(k)
            if not prov:
                continue
            sanitized = _sanitize_record(v)
            if sanitized is not None:
                clean_providers[prov] = sanitized
        return {"version": _SCHEMA_VERSION, "providers": clean_providers}
    except Exception:
        return _empty_store()


def _atomic_write_store(dst: Path, store: dict[str, Any]) -> bool:
    clean_providers: dict[str, dict[str, Any]] = {}
    for k, v in (store.get("providers") or {}).items():
        prov = _norm_provider(k)
        sanitized = _sanitize_record(v) if prov else None
        if sanitized is not None:
            clean_providers[prov] = sanitized
    payload = {"version": _SCHEMA_VERSION, "providers": clean_providers}
    tmp_name = ""
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False)
        fd, tmp_name = tempfile.mkstemp(prefix=".aero_cc_", suffix=".tmp", dir=str(dst.parent))
        if os.name != "nt" and hasattr(os, "fchmod"):
            try:
                os.fchmod(fd, 0o600)
            except OSError:
                pass
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(raw)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        if os.name != "nt":
            try:
                os.chmod(tmp_name, 0o600)
            except OSError:
                pass
        os.replace(tmp_name, dst)
        tmp_name = ""
        if os.name != "nt":
            try:
                os.chmod(dst, 0o600)
            except OSError:
                pass
        return True
    except Exception:
        if tmp_name:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
        return False


def _provider_status(provider: str, rec: dict[str, Any] | None, now: float) -> dict[str, Any]:
    if rec is None:
        return {
            "provider": provider,
            "granted": False,
            "active": False,
            "expired": False,
            "issued_at": 0.0,
            "expires_at": 0.0,
            "remaining_s": 0.0,
        }
    has_hash = bool(rec.get("token_sha256"))
    issued_at = float(rec.get("issued_at") or 0.0)
    expires_at = float(rec.get("expires_at") or 0.0)
    raw_granted = rec.get("granted") is True
    active = raw_granted and has_hash and math.isfinite(expires_at) and (now < expires_at)
    expired = raw_granted and (not math.isfinite(expires_at) or now >= expires_at)
    return {
        "provider": provider,
        "granted": active,
        "active": active,
        "expired": expired,
        "issued_at": issued_at,
        "expires_at": expires_at,
        "remaining_s": round(max(0.0, expires_at - now), 3) if active else 0.0,
    }


def consent_status(provider: str | None = None, *, path: Path | None = None) -> dict[str, Any]:
    """Return deny-by-default consent status without exposing raw tokens, hashes, or API keys."""
    dst = _resolve_path(path)
    now = time.time()
    with _LOCK:
        store = _load_store(dst)
    providers = store["providers"]
    if provider is not None:
        prov = _norm_provider(provider)
        return _provider_status(prov, providers.get(prov), now)
    return {
        "version": _SCHEMA_VERSION,
        "default_policy": "deny",
        "path": str(dst),
        "providers": {name: _provider_status(name, rec, now) for name, rec in sorted(providers.items())},
    }


def grant_consent(
    provider: str,
    *,
    ttl_s: float = _DEFAULT_TTL_S,
    path: Path | None = None,
) -> dict[str, Any]:
    """Issue a new per-provider consent token and persist only its SHA-256 hash."""
    prov = _norm_provider(provider)
    if not prov:
        return {"ok": False, "error": "provider_required"}
    if isinstance(ttl_s, bool):
        return {"ok": False, "error": "invalid_ttl"}
    try:
        ttl = float(ttl_s)
    except (TypeError, ValueError):
        return {"ok": False, "error": "invalid_ttl"}
    if not math.isfinite(ttl) or ttl <= 0.0:
        return {"ok": False, "error": "invalid_ttl"}

    dst = _resolve_path(path)
    now = time.time()
    expires_at = round(now + ttl, 6)
    token = f"{_TOKEN_PREFIX}{secrets.token_urlsafe(24)}"
    token_hash = _hash_token(token)

    with _LOCK:
        store = _load_store(dst)
        store["providers"][prov] = {
            "granted": True,
            "token_sha256": token_hash,
            "issued_at": round(now, 6),
            "expires_at": expires_at,
        }
        if not _atomic_write_store(dst, store):
            return {"ok": False, "error": "consent_write_failed"}

    return {
        "ok": True,
        "provider": prov,
        "token": token,
        "expires_at": expires_at,
    }


def revoke_consent(provider: str, *, path: Path | None = None) -> dict[str, Any]:
    """Revoke consent for a provider and clear its stored token hash."""
    prov = _norm_provider(provider)
    if not prov:
        return {"ok": False, "error": "provider_required"}
    dst = _resolve_path(path)
    now = time.time()
    with _LOCK:
        store = _load_store(dst)
        existed = prov in store["providers"]
        if not existed:
            return {"ok": True, "provider": prov, "revoked": False, "granted": False}
        store["providers"][prov] = {
            "granted": False,
            "token_sha256": "",
            "issued_at": round(now, 6),
            "expires_at": 0.0,
        }
        if not _atomic_write_store(dst, store):
            return {"ok": False, "error": "consent_write_failed"}
    return {"ok": True, "provider": prov, "revoked": True, "granted": False}


def verify_consent_token(provider: str, token: str, *, path: Path | None = None) -> bool:
    """Verify a consent token in constant time against the persisted SHA-256 hash and expiry."""
    prov = _norm_provider(provider)
    tok = str(token or "").strip()
    if not prov or not tok:
        return False
    dst = _resolve_path(path)
    with _LOCK:
        store = _load_store(dst)
    rec = store["providers"].get(prov)
    if not isinstance(rec, dict):
        return False
    if rec.get("granted") is not True:
        return False
    stored_hash = rec.get("token_sha256")
    if not isinstance(stored_hash, str) or len(stored_hash) != 64:
        return False
    exp_raw = rec.get("expires_at")
    if isinstance(exp_raw, bool):
        return False
    try:
        expires_at = float(exp_raw)
    except (TypeError, ValueError):
        return False
    if not math.isfinite(expires_at) or time.time() >= expires_at:
        return False
    candidate_hash = _hash_token(tok)
    return hmac.compare_digest(candidate_hash, stored_hash.lower())
