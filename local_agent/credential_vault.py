"""Windows Credential Manager vault adapter and target-binding helpers for Aero.

Security invariants:
- Secrets live ONLY inside Windows Credential Manager (never SQLite, JSON, YAML, .env,
  logs, screenshots, artifacts, transcripts, or LLM prompts).
- Fails closed whenever win32cred is unavailable or returns an error (zero file fallback).
- Secret values are exposed solely through a context-managed handle that zeroes mutable
  bytearray buffers on exit (note: CPython str objects are immutable and cannot be
  guaranteed overwritten before GC).
- Global auto-fill toggle defaults strictly to False.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlparse

from .atomic_config import atomic_write_json
from .brain import DEFAULT_HOME_DIR

VAULT_PREFIX = "Aero:v1:"
MAX_CREDENTIAL_BLOB_BYTES = 2400  # Below Windows CRED_MAX_CREDENTIAL_BLOB_SIZE (2560).
DEFAULT_VAULT_CONFIG_PATH = DEFAULT_HOME_DIR / "brain.json"
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_CRED_TYPE_GENERIC = 1
_CRED_PERSIST_LOCAL_MACHINE = 2
_ERROR_NOT_FOUND = 1168

_HIGH_RISK_HOST_RE = re.compile(
    r"(?:\b(?:bank|banking|netbanking|upi|paytm|phonepe|gpay|paypal|stripe|razorpay|"
    r"checkout|billing|wallet|metamask|coinbase|binance|zerodha|groww|upstox|"
    r"1password|bitwarden|keepass|lastpass|dashlane|nordpass|recovery|security|account)\b|"
    r"(?:^|\.)(?:hdfcbank|icicibank|sbi|onlinesbi|axisbank|kotak|citibank|chase|wellsfargo)\.)",
    re.I,
)
_HIGH_RISK_NAME_RE = re.compile(
    r"(?:\b(?:bank|banking|net\s*banking|upi|payment|checkout|credit\s*card|debit\s*card|"
    r"wallet|crypto|metamask|1password|bitwarden|keepass|lastpass|dashlane|password\s*manager|"
    r"authenticator|2fa|recovery|broker|trading|demat)\b)",
    re.I,
)
_SAFE_SUBDOMAIN_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)+$")


class VaultError(RuntimeError):
    """Base credential-vault error (messages never contain secret values)."""


class VaultUnavailableError(VaultError):
    """Raised when Windows Credential Manager is unavailable (fail closed)."""


class VaultBindingError(VaultError):
    """Raised when an origin, domain, or desktop executable binding is invalid."""


class CredentialSecretHandle:
    """Transient context manager exposing a credential strictly inside a local fill block.

    Zeroes its mutable bytearray buffer on __exit__. Never serialize, log, or return it.
    Note: CPython str values derived transiently for API calls are immutable and cannot
    be guaranteed zeroed before garbage collection.
    """

    __slots__ = ("_username", "_secret_buf", "_closed")

    def __init__(self, username: str, secret_bytes: bytes | bytearray) -> None:
        self._username = str(username or "")
        self._secret_buf = bytearray(secret_bytes)
        self._closed = False

    @property
    def username(self) -> str:
        if self._closed:
            raise VaultError("Credential handle is already closed.")
        return self._username

    def secret_bytes(self) -> bytearray:
        if self._closed:
            raise VaultError("Credential handle is already closed.")
        return self._secret_buf

    def secret_text_ephemeral(self) -> str:
        """Decode password strictly for an immediate single sink call (never store/log)."""
        if self._closed:
            raise VaultError("Credential handle is already closed.")
        return self._secret_buf.decode("utf-8")

    def close(self) -> None:
        if not self._closed:
            for i in range(len(self._secret_buf)):
                self._secret_buf[i] = 0
            self._secret_buf.clear()
            self._username = ""
            self._closed = True

    def __enter__(self) -> "CredentialSecretHandle":
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()

    def __repr__(self) -> str:
        return "<CredentialSecretHandle ***>"

    def __str__(self) -> str:
        return "<CredentialSecretHandle ***>"


class VaultBackend(Protocol):
    def available(self) -> tuple[bool, str]: ...
    def write_secret(self, target_name: str, username: str, secret_buf: bytes | bytearray) -> None: ...
    def read_secret(self, target_name: str) -> CredentialSecretHandle | None: ...
    def delete_secret(self, target_name: str) -> bool: ...
    def list_targets(self, prefix: str = VAULT_PREFIX) -> list[str]: ...


def target_name_for(binding_id: str) -> str:
    """Return opaque Windows Credential Manager target name for a binding_id."""
    bid = str(binding_id or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9._-]{4,80}", bid):
        raise VaultBindingError("Invalid credential binding_id format.")
    return f"{VAULT_PREFIX}{bid}"


def normalize_approved_subdomains(items: list[str] | tuple[str, ...] | None) -> list[str]:
    """Validate explicit non-wildcard hostnames (rejects '*', leading dots, schemes, paths)."""
    out: list[str] = []
    seen: set[str] = set()
    for raw in items or ():
        host = str(raw or "").strip().lower().rstrip(".")
        if not host or "*" in host or "/" in host or ":" in host or "@" in host or host.startswith("."):
            raise VaultBindingError(f"Invalid subdomain entry (no wildcards/schemes allowed): {raw!r}")
        if host not in _LOOPBACK_HOSTS and not _SAFE_SUBDOMAIN_RE.match(host):
            raise VaultBindingError(f"Malformed hostname in approved_subdomains: {raw!r}")
        if host not in seen:
            seen.add(host)
            out.append(host)
    return out


def validate_web_binding(
    exact_origin: str,
    login_host: str = "",
    approved_subdomains: list[str] | tuple[str, ...] | None = None,
    *,
    allow_loopback_test: bool = False,
) -> tuple[str, str, list[str]]:
    """Validate exact HTTPS origin, exact login host, and explicit non-wildcard subdomain allowlist."""
    raw_origin = str(exact_origin or "").strip()
    if not raw_origin or "*" in raw_origin:
        raise VaultBindingError("Exact origin is required and cannot contain wildcards.")
    parsed = urlparse(raw_origin)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower().rstrip(".")
    if not host or parsed.username or parsed.password:
        raise VaultBindingError("Origin must contain a valid hostname without userinfo.")
    if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
        raise VaultBindingError("Origin must be scheme://host[:port] with no path/query/fragment.")
    if scheme != "https":
        if not (allow_loopback_test and scheme == "http" and host in _LOOPBACK_HOSTS):
            raise VaultBindingError(f"Only HTTPS origins are allowed for credential binding (got '{scheme}').")
    if "*" in host:
        raise VaultBindingError("Wildcard hosts are prohibited.")
    port_suffix = f":{parsed.port}" if parsed.port else ""
    norm_origin = f"{scheme}://{host}{port_suffix}"

    subs = normalize_approved_subdomains(approved_subdomains)
    norm_login_host = (login_host or host).strip().lower().rstrip(".")
    if "*" in norm_login_host or "/" in norm_login_host or "@" in norm_login_host:
        raise VaultBindingError("Invalid login_host (no wildcards allowed).")
    if norm_login_host != host and norm_login_host not in subs:
        raise VaultBindingError(
            f"login_host '{norm_login_host}' must match origin host '{host}' or be in approved_subdomains."
        )
    return norm_origin, norm_login_host, subs


def url_matches_binding(
    current_url: str,
    binding: dict[str, Any],
    *,
    allow_loopback_test: bool = False,
) -> tuple[bool, str]:
    """Verify live page URL strictly matches bound HTTPS origin & login host."""
    raw = str(current_url or "").strip()
    if not raw:
        return False, "Missing current page URL."
    parsed = urlparse(raw)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower().rstrip(".")
    if not host or parsed.username or parsed.password:
        return False, "Invalid current page URL."
    if scheme != "https":
        if not (allow_loopback_test and scheme == "http" and host in _LOOPBACK_HOSTS):
            return False, f"Refused non-HTTPS login page ({scheme})."
    port_suffix = f":{parsed.port}" if parsed.port else ""
    cur_origin = f"{scheme}://{host}{port_suffix}"
    exp_origin = str(binding.get("exact_origin") or "").strip().lower().rstrip("/")
    exp_login_host = str(binding.get("login_host") or "").strip().lower().rstrip(".")
    raw_subs = binding.get("approved_subdomains")
    if isinstance(raw_subs, str):
        try:
            raw_subs = json.loads(raw_subs)
        except Exception:
            raw_subs = []
    subs = {str(s).strip().lower().rstrip(".") for s in (raw_subs or ()) if str(s).strip()}
    if cur_origin == exp_origin:
        return True, "Matched exact origin."
    exp_parsed = urlparse(exp_origin)
    if scheme == exp_parsed.scheme and parsed.port == exp_parsed.port and (host == exp_login_host or host in subs):
        return True, f"Matched approved login host '{host}'."
    return False, f"Unexpected origin '{cur_origin}' (expected '{exp_origin}' or approved login host)."


def compute_form_fingerprint(
    action_origin: str,
    username_selector: str,
    password_selector: str,
    field_names: list[str] | tuple[str, ...] = (),
) -> str:
    """Compute opaque fingerprint of login form structure to detect tampering/changes."""
    payload = {
        "action_origin": str(action_origin or "").strip().lower().rstrip("/"),
        "u": str(username_selector or "").strip().lower(),
        "p": str(password_selector or "").strip().lower(),
        "f": sorted(str(x or "").strip().lower() for x in field_names if str(x or "").strip())[:16],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def is_high_risk_target(display_name: str = "", url_or_origin: str = "", exe_path: str = "") -> bool:
    """Return True for banking, payment, password manager, wallet, or recovery targets."""
    host = ""
    if url_or_origin:
        parsed = urlparse(url_or_origin)
        host = (parsed.hostname or url_or_origin).lower()
    if host and _HIGH_RISK_HOST_RE.search(host):
        return True
    blob = f"{display_name or ''} {Path(exe_path).name if exe_path else ''}"
    return bool(_HIGH_RISK_NAME_RE.search(blob))


def new_binding_id(prefix: str = "cred") -> str:
    clean = re.sub(r"[^a-z0-9]", "", (prefix or "cred").lower())[:12] or "cred"
    return f"{clean}-{uuid.uuid4().hex[:16]}"


class WindowsCredentialVault:
    """Direct win32cred backend for Windows Credential Manager (fails closed)."""

    def _import_win32cred(self):
        if os.name != "nt":
            raise VaultUnavailableError("Windows Credential Manager requires Windows.")
        try:
            import win32cred  # type: ignore[import-untyped]
        except Exception as exc:
            raise VaultUnavailableError(
                f"win32cred is unavailable ({type(exc).__name__}). Fail-closed: no file fallback."
            ) from exc
        return win32cred

    def available(self) -> tuple[bool, str]:
        try:
            wc = self._import_win32cred()
            _ = wc.CredEnumerate(f"{VAULT_PREFIX}*", 0)
            return True, "Windows Credential Manager available."
        except Exception as exc:
            win_err = getattr(exc, "winerror", None)
            if win_err == _ERROR_NOT_FOUND:
                return True, "Windows Credential Manager available (0 Aero entries)."
            return False, f"Windows Credential Manager unavailable: {type(exc).__name__}"

    def write_secret(self, target_name: str, username: str, secret_buf: bytes | bytearray) -> None:
        if not target_name.startswith(VAULT_PREFIX):
            raise VaultBindingError("Target name must use Aero vault namespace.")
        raw = bytes(secret_buf)
        if not raw:
            raise VaultError("Refusing to store an empty password.")
        if len(raw) > MAX_CREDENTIAL_BLOB_BYTES:
            raise VaultError("Credential exceeds Windows Credential Manager size limit.")
        wc = self._import_win32cred()
        # pywin32 CredWrite expects unicode str for CredentialBlob (encodes to UTF-16LE internally);
        # CredRead returns UTF-16LE bytes.
        cred_text = raw.decode("utf-8")
        if len(cred_text.encode("utf-16-le")) > 2560:
            raise VaultError("Encoded credential exceeds Windows Credential Manager 2560-byte limit.")
        cred = {
            "Type": _CRED_TYPE_GENERIC,
            "TargetName": target_name,
            "UserName": str(username or ""),
            "CredentialBlob": cred_text,
            "Persist": _CRED_PERSIST_LOCAL_MACHINE,
            "Comment": "Aero managed credential metadata-only target",
        }
        try:
            wc.CredWrite(cred, 0)
        except Exception as exc:
            raise VaultUnavailableError(f"Failed to write to Windows Credential Manager: {type(exc).__name__}") from exc
        finally:
            del cred_text
            cred["CredentialBlob"] = ""

    def read_secret(self, target_name: str) -> CredentialSecretHandle | None:
        if not target_name.startswith(VAULT_PREFIX):
            raise VaultBindingError("Target name must use Aero vault namespace.")
        wc = self._import_win32cred()
        try:
            data = wc.CredRead(target_name, _CRED_TYPE_GENERIC, 0)
        except Exception as exc:
            if getattr(exc, "winerror", None) == _ERROR_NOT_FOUND:
                return None
            raise VaultUnavailableError(f"Failed to read Windows Credential Manager: {type(exc).__name__}") from exc
        if not data:
            return None
        blob = data.get("CredentialBlob") or b""
        if isinstance(blob, str):
            raw_utf8 = bytearray(blob.encode("utf-8"))
        else:
            try:
                raw_utf8 = bytearray(bytes(blob).decode("utf-16-le").encode("utf-8"))
            except Exception as exc:
                raise VaultError("Corrupted credential blob encoding.") from exc
        return CredentialSecretHandle(str(data.get("UserName") or ""), raw_utf8)

    def delete_secret(self, target_name: str) -> bool:
        if not target_name.startswith(VAULT_PREFIX):
            raise VaultBindingError("Target name must use Aero vault namespace.")
        wc = self._import_win32cred()
        try:
            wc.CredDelete(target_name, _CRED_TYPE_GENERIC, 0)
            return True
        except Exception as exc:
            if getattr(exc, "winerror", None) == _ERROR_NOT_FOUND:
                return False
            raise VaultUnavailableError(f"Failed to delete from Windows Credential Manager: {type(exc).__name__}") from exc

    def list_targets(self, prefix: str = VAULT_PREFIX) -> list[str]:
        wc = self._import_win32cred()
        try:
            items = wc.CredEnumerate(f"{prefix}*", 0) or []
        except Exception as exc:
            if getattr(exc, "winerror", None) == _ERROR_NOT_FOUND:
                return []
            raise VaultUnavailableError(f"Failed to enumerate Windows Credential Manager: {type(exc).__name__}") from exc
        return sorted(str(it.get("TargetName") or "") for it in items if str(it.get("TargetName") or "").startswith(prefix))


class CredentialVaultService:
    """High-level facade combining a VaultBackend with strict metadata-only guarantees."""

    def __init__(self, backend: VaultBackend | None = None) -> None:
        self.backend: VaultBackend = backend or WindowsCredentialVault()

    def status(self, config_path: Path | None = None) -> dict[str, Any]:
        ok, msg = self.backend.available()
        count = 0
        if ok:
            try:
                count = len(self.backend.list_targets(VAULT_PREFIX))
            except VaultError as exc:
                return {
                    "ok": False,
                    "backend": type(self.backend).__name__,
                    "available": False,
                    "vault_entry_count": 0,
                    "auto_fill_enabled": load_auto_fill_enabled(config_path),
                    "message": str(exc),
                }
        return {
            "ok": ok,
            "backend": type(self.backend).__name__,
            "available": ok,
            "vault_entry_count": count,
            "auto_fill_enabled": load_auto_fill_enabled(config_path),
            "message": msg,
        }

    def store(self, binding_id: str, username: str, secret_buf: bytes | bytearray) -> str:
        tname = target_name_for(binding_id)
        self.backend.write_secret(tname, username, secret_buf)
        return tname

    def open_secret(self, binding_id: str) -> CredentialSecretHandle | None:
        return self.backend.read_secret(target_name_for(binding_id))

    def exists(self, binding_id: str) -> bool:
        handle = self.open_secret(binding_id)
        if handle is None:
            return False
        with handle:
            return True

    def delete(self, binding_id: str) -> bool:
        return self.backend.delete_secret(target_name_for(binding_id))

    def self_test(self) -> dict[str, Any]:
        """Run a disposable synthetic write/read/delete round-trip without exposing values."""
        ok, msg = self.backend.available()
        if not ok:
            return {"ok": False, "available": False, "error": msg}
        probe_id = f"selftest-{uuid.uuid4().hex[:12]}"
        tname = target_name_for(probe_id)
        token_buf = bytearray(f"probe-{secrets.token_hex(12)}".encode("utf-8"))
        matched = False
        cleaned = False
        try:
            self.backend.write_secret(tname, "selftest", token_buf)
            handle = self.backend.read_secret(tname)
            if handle is not None:
                with handle:
                    matched = bytes(handle.secret_bytes()) == bytes(token_buf)
        except VaultError as exc:
            return {"ok": False, "available": True, "roundtrip_ok": False, "error": str(exc)}
        finally:
            for i in range(len(token_buf)):
                token_buf[i] = 0
            try:
                cleaned = self.backend.delete_secret(tname)
            except Exception:
                cleaned = False
        return {
            "ok": bool(matched and cleaned),
            "available": True,
            "roundtrip_ok": matched,
            "cleanup_ok": cleaned,
            "backend": type(self.backend).__name__,
        }


def _read_config_dict(config_path: Path | None = None) -> dict[str, Any]:
    path = Path(config_path) if config_path is not None else DEFAULT_VAULT_CONFIG_PATH
    try:
        if path.is_file():
            raw = json.loads(path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else {}
    except Exception:
        pass
    return {}


def load_auto_fill_enabled(config_path: Path | None = None) -> bool:
    """Global kill-switch for automatic credential filling (strictly defaults to False)."""
    cfg = _read_config_dict(config_path)
    creds = cfg.get("credentials")
    if isinstance(creds, dict):
        return bool(creds.get("auto_fill_enabled", False))
    return False


def set_auto_fill_enabled(enabled: bool, config_path: Path | None = None) -> tuple[bool, str]:
    """Persist credentials.auto_fill_enabled atomically in brain.json (no secrets ever stored)."""
    path = Path(config_path) if config_path is not None else DEFAULT_VAULT_CONFIG_PATH
    cfg = _read_config_dict(path)
    creds = cfg.get("credentials")
    if not isinstance(creds, dict):
        creds = {}
    creds["auto_fill_enabled"] = bool(enabled)
    cfg["credentials"] = creds
    return atomic_write_json(path, cfg)
