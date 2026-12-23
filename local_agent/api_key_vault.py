"""Windows Credential Manager storage for Aero LLM provider API keys.

Reuses `WindowsCredentialVault` (`win32cred`) from `credential_vault.py` under the
separate `Aero:v1:apikey:<ENV_VAR>` namespace so provider keys do not have to sit
in plaintext `~/.aero/.env`. Never prints, logs, or returns raw key values in status
or migration payloads.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .atomic_config import atomic_write_text
from .brain import (
    KEY_MAP,
    _is_allowed_custom_env_var,
    parse_dotenv,
)
from .credential_vault import (
    VAULT_PREFIX,
    VaultBackend,
    VaultBindingError,
    VaultError,
    WindowsCredentialVault,
)

API_KEY_TARGET_PREFIX = f"{VAULT_PREFIX}apikey:"
_BUILTIN_ENV_VARS = frozenset(KEY_MAP.values())


def _default_vault(vault: VaultBackend | None) -> VaultBackend:
    return vault if vault is not None else WindowsCredentialVault()


def _is_allowed_api_env_var(env_var: str) -> bool:
    name = (env_var or "").strip()
    return bool(name and (name in _BUILTIN_ENV_VARS or _is_allowed_custom_env_var(name)))


def vault_target_for_env(env_var: str) -> str:
    """Return the Credential Manager target name for an allowed provider API env var."""
    name = (env_var or "").strip()
    if not _is_allowed_api_env_var(name):
        raise VaultBindingError(f"Disallowed API key env var name: {name!r}")
    return f"{API_KEY_TARGET_PREFIX}{name}"


def read_vault_key(env_var: str, *, vault: VaultBackend | None = None) -> str:
    """Read a stored API key from Credential Manager, returning '' when absent/unavailable."""
    if not _is_allowed_api_env_var(env_var):
        return ""
    if vault is None and os.name != "nt":
        return ""
    backend = _default_vault(vault)
    try:
        handle = backend.read_secret(vault_target_for_env(env_var))
        if handle is None:
            return ""
        with handle:
            return handle.secret_text_ephemeral().strip()
    except VaultError:
        return ""


def write_vault_key(env_var: str, value: str, *, vault: VaultBackend | None = None) -> str:
    """Write an API key to Credential Manager and verify exact round-trip readback."""
    target = vault_target_for_env(env_var)
    clean_val = (value or "").strip().strip("'\"")
    if not clean_val or any(ch.isspace() for ch in clean_val):
        raise VaultError("API key cannot be empty or contain spaces.")
    if not clean_val.isascii() or any(ord(ch) < 33 or ord(ch) > 126 for ch in clean_val):
        raise VaultError("API key must contain printable ASCII characters only.")
    backend = _default_vault(vault)
    buf = bytearray(clean_val.encode("utf-8"))
    try:
        backend.write_secret(target, env_var.strip(), buf)
    finally:
        for i in range(len(buf)):
            buf[i] = 0
    readback = read_vault_key(env_var, vault=backend)
    if readback != clean_val:
        raise VaultError(f"Credential Manager readback mismatch for {env_var}.")
    return target


def delete_vault_key(env_var: str, *, vault: VaultBackend | None = None) -> bool:
    """Remove an API key from Credential Manager if present."""
    backend = _default_vault(vault)
    return bool(backend.delete_secret(vault_target_for_env(env_var)))


def _find_env_backups(env_path: Path) -> list[str]:
    parent = env_path.parent
    if not parent.exists():
        return []
    return sorted(
        p.name
        for p in parent.iterdir()
        if p.is_file() and (p.name == f"{env_path.name}.bak" or p.name.startswith(f"{env_path.name}.") and p.name.endswith(".bak"))
    )


def _allowed_key_vars_for_brain(brain: Any, parsed_env: dict[str, str]) -> set[str]:
    allowed = set(_BUILTIN_ENV_VARS)
    try:
        for info in brain._custom_providers_map().values():
            ev = str(info.get("api_key_env") or "").strip()
            if _is_allowed_api_env_var(ev):
                allowed.add(ev)
    except Exception:
        pass
    for k in parsed_env:
        if _is_allowed_api_env_var(k):
            allowed.add(k)
    return allowed


def vault_status(brain: Any, *, vault: VaultBackend | None = None) -> dict[str, Any]:
    """Return secret-free status of Windows Credential Manager API key storage."""
    backend = _default_vault(vault)
    ok, reason = backend.available()
    vault_keys: list[str] = []
    if ok:
        try:
            for t in backend.list_targets(API_KEY_TARGET_PREFIX):
                if t.startswith(API_KEY_TARGET_PREFIX):
                    vault_keys.append(t[len(API_KEY_TARGET_PREFIX) :])
        except VaultError:
            pass
    env_path = Path(brain.env_path)
    parsed = parse_dotenv(env_path.read_text(encoding="utf-8")) if env_path.exists() else {}
    allowed = _allowed_key_vars_for_brain(brain, parsed)
    env_plaintext_keys = sorted(k for k, v in parsed.items() if k in allowed and v.strip())
    return {
        "available": bool(ok),
        "reason": reason,
        "key_store_env": (brain.environ.get("AERO_KEY_STORE") or "").strip().lower() or "auto",
        "vault_keys": sorted(set(vault_keys)),
        "env_plaintext_keys": env_plaintext_keys,
        "env_path": str(env_path),
        "env_backup_files": _find_env_backups(env_path),
    }


def migrate_env_keys_to_vault(
    brain: Any,
    *,
    vault: VaultBackend | None = None,
    purge_backups: bool = False,
) -> dict[str, Any]:
    """Migrate plaintext API keys from `.env` into Credential Manager after readback verification."""
    backend = _default_vault(vault)
    ok, reason = backend.available()
    if not ok:
        return {"ok": False, "error": f"Vault unavailable: {reason}", "migrated": [], "errors": [], "env_backups_remaining": _find_env_backups(Path(brain.env_path))}

    env_path = Path(brain.env_path)
    if not env_path.exists():
        backups = _find_env_backups(env_path)
        purged: list[str] = []
        if purge_backups:
            for name in backups:
                bp = env_path.parent / name
                if bp.is_file() and not bp.is_symlink():
                    bp.unlink()
                    purged.append(name)
        return {
            "ok": True,
            "migrated": [],
            "errors": [],
            "purged_backups": purged,
            "env_backups_remaining": _find_env_backups(env_path),
        }

    raw_text = env_path.read_text(encoding="utf-8")
    parsed = parse_dotenv(raw_text)
    allowed = _allowed_key_vars_for_brain(brain, parsed)
    migrated: list[str] = []
    errors: list[str] = []

    for key_name, val in sorted(parsed.items()):
        if key_name not in allowed or not val.strip():
            continue
        try:
            write_vault_key(key_name, val, vault=backend)
            migrated.append(key_name)
        except VaultError as exc:
            errors.append(f"{key_name}: {exc}")

    # Rewrite .env removing ONLY keys verified in Credential Manager (keep_backup=False avoids creating fresh plaintext .bak).
    migrated_set = set(migrated)
    if migrated_set:
        kept_lines: list[str] = []
        for line in raw_text.splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("#") and "=" in stripped:
                raw_k = stripped.split("=", 1)[0].strip()
                if raw_k.lower().startswith("export "):
                    raw_k = raw_k[7:].strip()
                if raw_k in migrated_set:
                    continue
            kept_lines.append(line)
        new_content = ("\n".join(kept_lines) + "\n") if kept_lines else ""
        ok_w, err_w = atomic_write_text(env_path, new_content, keep_backup=False)
        if not ok_w:
            errors.append(f".env rewrite failed: {err_w}")

    purged = []
    if purge_backups and not errors:
        for name in _find_env_backups(env_path):
            bp = env_path.parent / name
            if bp.is_file() and not bp.is_symlink():
                bp.unlink()
                purged.append(name)

    return {
        "ok": len(errors) == 0,
        "migrated": migrated,
        "errors": errors,
        "purged_backups": purged,
        "env_backups_remaining": _find_env_backups(env_path),
    }
