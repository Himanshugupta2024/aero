"""Safe, backup-first MCP connector for coding-agent clients (Aero 3.0 Phase 2).

Supports:
- Codex CLI (`~/.codex/config.toml` -> `[mcp_servers.aero]`)
- Claude Code (`~/.claude.json` or `.mcp.json` -> `mcpServers.aero`)
- Cursor (`~/.cursor/mcp.json` or `.cursor/mcp.json` -> `mcpServers.aero`)
- Antigravity (`~/.gemini/config/mcp_config.json` -> `mcpServers.aero`)
- OpenCode (`~/.config/opencode/opencode.json` -> `mcp.servers.aero`, array command)

Safety rules:
- Preview/dry-run by default; disk writes require explicit `apply=True`.
- Creates timestamped `.bak` copy before modifying any existing file.
- Atomic write (`temp + os.replace`); preserves unrelated MCP servers and keys.
- Never writes plaintext secrets or API keys into client configs.
- Reports unavailable clients honestly; never claims live client testing.
"""

from __future__ import annotations

import difflib
import json
import os
import re
import sys
import tempfile
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ENTRY_NAME = "aero"
SUPPORTED_CLIENTS = ("codex", "claude-code", "cursor", "antigravity", "opencode")


@dataclass(frozen=True, slots=True)
class ClientSpec:
    name: str
    fmt: str  # "toml" | "json_mcpServers" | "json_opencode"
    rel_config: str
    rel_detect_dir: str
    project_rel_config: str = ""


CLIENT_SPECS: dict[str, ClientSpec] = {
    "codex": ClientSpec("codex", "toml", ".codex/config.toml", ".codex", ".codex/config.toml"),
    "claude-code": ClientSpec("claude-code", "json_mcpServers", ".claude.json", ".claude", ".mcp.json"),
    "cursor": ClientSpec("cursor", "json_mcpServers", ".cursor/mcp.json", ".cursor", ".cursor/mcp.json"),
    "antigravity": ClientSpec("antigravity", "json_mcpServers", ".gemini/config/mcp_config.json", ".gemini/antigravity", ""),
    "opencode": ClientSpec("opencode", "json_opencode", ".config/opencode/opencode.json", ".config/opencode", "opencode.json"),
}


def build_aero_command(*, python_exe: str | None = None, repo_root: Path | None = None) -> tuple[str, list[str], str]:
    py = python_exe or sys.executable
    root = str((repo_root or Path(__file__).resolve().parent.parent).resolve(strict=False))
    return py, ["-m", "local_agent.mcp_desktop_server"], root


def resolve_client_paths(
    client: str,
    *,
    home_dir: Path | None = None,
    project_dir: Path | None = None,
) -> tuple[ClientSpec, Path, bool]:
    key = (client or "").strip().lower()
    if key not in CLIENT_SPECS:
        raise ValueError(f"Unsupported client '{client}'. Supported: {', '.join(SUPPORTED_CLIENTS)}")
    spec = CLIENT_SPECS[key]
    home = Path(home_dir) if home_dir is not None else Path.home()
    if project_dir is not None and spec.project_rel_config:
        cfg = Path(project_dir) / spec.project_rel_config
        installed = Path(project_dir).exists()
    else:
        cfg = home / spec.rel_config
        installed = cfg.exists() or (home / spec.rel_detect_dir).exists()
    return spec, cfg, installed


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".aero_conn_", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _backup_file(path: Path) -> str:
    if not path.is_file():
        return ""
    stamp = time.strftime("%Y%m%d_%H%M%S")
    bak = path.with_name(f"{path.name}.{stamp}.aero.bak")
    idx = 1
    while bak.exists():
        bak = path.with_name(f"{path.name}.{stamp}_{idx}.aero.bak")
        idx += 1
    bak.write_bytes(path.read_bytes())
    return str(bak)


def _unified_diff(old_text: str, new_text: str, path: Path) -> str:
    lines = difflib.unified_diff(
        old_text.splitlines(keepends=True),
        new_text.splitlines(keepends=True),
        fromfile=f"{path} (before)",
        tofile=f"{path} (after)",
    )
    return "".join(lines)


def _toml_entry_block(python_exe: str, args: list[str], cwd: str) -> str:
    args_lit = ", ".join(json.dumps(a) for a in args)
    return (
        f"[mcp_servers.{ENTRY_NAME}]\n"
        f"command = {json.dumps(python_exe)}\n"
        f"args = [{args_lit}]\n"
        f"cwd = {json.dumps(cwd)}\n"
    )


def _strip_toml_section(text: str, header: str) -> str:
    # Remove only exact `[mcp_servers.aero]` section up to the next TOML table header.
    pat = re.compile(rf"(?m)^\[{re.escape(header)}\]\s*\r?\n(?:(?!\[).*(?:\r?\n|$))*")
    return pat.sub("", text).rstrip() + ("\n" if text.strip() else "")


def _render_json_update(spec: ClientSpec, old_text: str, python_exe: str, args: list[str], cwd: str, *, remove: bool) -> tuple[dict[str, Any], str, bool]:
    if old_text.strip():
        data = json.loads(old_text)
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object in config file.")
    else:
        data = {}

    if spec.fmt == "json_mcpServers":
        servers = data.setdefault("mcpServers", {})
        if not isinstance(servers, dict):
            raise ValueError("'mcpServers' is not a JSON object.")
        if remove:
            changed = ENTRY_NAME in servers
            servers.pop(ENTRY_NAME, None)
        else:
            desired = {"command": python_exe, "args": args, "cwd": cwd}
            changed = servers.get(ENTRY_NAME) != desired
            servers[ENTRY_NAME] = desired
    elif spec.fmt == "json_opencode":
        mcp_obj = data.setdefault("mcp", {})
        if not isinstance(mcp_obj, dict):
            raise ValueError("'mcp' is not a JSON object.")
        servers = mcp_obj.setdefault("servers", {})
        if not isinstance(servers, dict):
            raise ValueError("'mcp.servers' is not a JSON object.")
        if remove:
            changed = ENTRY_NAME in servers
            servers.pop(ENTRY_NAME, None)
        else:
            desired = {"type": "local", "command": [python_exe, *args]}
            changed = servers.get(ENTRY_NAME) != desired
            servers[ENTRY_NAME] = desired
    else:
        raise ValueError(f"Unsupported JSON format: {spec.fmt}")

    rendered = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    return data, rendered, changed


def _entry_present(spec: ClientSpec, text: str) -> tuple[bool, Any]:
    if not text.strip():
        return False, None
    try:
        if spec.fmt == "toml":
            parsed = tomllib.loads(text)
            entry = (parsed.get("mcp_servers") or {}).get(ENTRY_NAME)
            return entry is not None, entry
        parsed = json.loads(text)
        if spec.fmt == "json_mcpServers":
            entry = (parsed.get("mcpServers") or {}).get(ENTRY_NAME)
            return entry is not None, entry
        if spec.fmt == "json_opencode":
            entry = ((parsed.get("mcp") or {}).get("servers") or {}).get(ENTRY_NAME)
            return entry is not None, entry
    except Exception:
        return False, None
    return False, None


def status_clients(
    *,
    home_dir: Path | None = None,
    project_dir: Path | None = None,
    repo_root: Path | None = None,
) -> list[dict[str, Any]]:
    expected_root = str((repo_root or Path(__file__).resolve().parent.parent).resolve(strict=False)).lower()
    out: list[dict[str, Any]] = []
    for name in SUPPORTED_CLIENTS:
        spec, cfg, installed = resolve_client_paths(name, home_dir=home_dir, project_dir=project_dir)
        exists = cfg.is_file()
        present = False
        stale_path = False
        parse_error = ""
        if exists:
            raw = cfg.read_text(encoding="utf-8", errors="replace")
            try:
                if spec.fmt == "toml":
                    tomllib.loads(raw)
                else:
                    json.loads(raw)
            except Exception as exc:
                parse_error = f"{type(exc).__name__}"
            present, entry = _entry_present(spec, raw)
            if present and isinstance(entry, dict):
                cwd_val = str(entry.get("cwd") or "").lower()
                if cwd_val and cwd_val != expected_root:
                    stale_path = True
        out.append({
            "client": name,
            "installed": installed,
            "config_path": str(cfg),
            "config_exists": exists,
            "connected": present,
            "stale_cwd": stale_path,
            "parse_error": parse_error,
            "live_client_tested": False,
        })
    return out


def connect_client(
    client: str,
    *,
    apply: bool = False,
    home_dir: Path | None = None,
    project_dir: Path | None = None,
    python_exe: str | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Preview (default) or apply idempotent backup-first Aero MCP registration."""
    spec, cfg, installed = resolve_client_paths(client, home_dir=home_dir, project_dir=project_dir)
    if not installed and not apply:
        return {
            "ok": True,
            "client": spec.name,
            "status": "not_installed",
            "config_path": str(cfg),
            "applied": False,
            "changed": False,
            "diff": "",
            "backup_path": "",
            "live_client_tested": False,
        }
    py, args, cwd = build_aero_command(python_exe=python_exe, repo_root=repo_root)
    old_text = cfg.read_text(encoding="utf-8") if cfg.is_file() else ""
    try:
        if spec.fmt == "toml":
            if old_text.strip():
                tomllib.loads(old_text)
            block = _toml_entry_block(py, args, cwd)
            stripped = _strip_toml_section(old_text, f"mcp_servers.{ENTRY_NAME}")
            new_text = (stripped.rstrip() + "\n\n" + block) if stripped.strip() else block
            tomllib.loads(new_text)
            present_before, old_entry = _entry_present(spec, old_text)
            parsed_new = tomllib.loads(new_text)
            new_entry = (parsed_new.get("mcp_servers") or {}).get(ENTRY_NAME)
            changed = (not present_before) or (old_entry != new_entry)
            if not changed:
                new_text = old_text
        else:
            _data, new_text, changed = _render_json_update(spec, old_text, py, args, cwd, remove=False)
    except Exception as exc:
        return {
            "ok": False,
            "client": spec.name,
            "status": "parse_error",
            "config_path": str(cfg),
            "applied": False,
            "changed": False,
            "error": f"Refused to modify unparseable config: {type(exc).__name__}",
        }

    diff = _unified_diff(old_text, new_text, cfg) if changed else ""
    backup_path = ""
    if apply and changed:
        backup_path = _backup_file(cfg)
        _atomic_write_text(cfg, new_text)
    return {
        "ok": True,
        "client": spec.name,
        "status": "connected" if (apply or not changed) else "preview",
        "config_path": str(cfg),
        "installed": installed,
        "applied": bool(apply and changed),
        "changed": changed,
        "diff": diff,
        "backup_path": backup_path,
        "live_client_tested": False,
    }


def remove_client(
    client: str,
    *,
    apply: bool = False,
    home_dir: Path | None = None,
    project_dir: Path | None = None,
) -> dict[str, Any]:
    """Preview (default) or remove ONLY the `aero` entry while preserving all other servers."""
    spec, cfg, installed = resolve_client_paths(client, home_dir=home_dir, project_dir=project_dir)
    if not cfg.is_file():
        return {
            "ok": True,
            "client": spec.name,
            "status": "not_present",
            "config_path": str(cfg),
            "applied": False,
            "changed": False,
            "diff": "",
            "backup_path": "",
        }
    old_text = cfg.read_text(encoding="utf-8")
    try:
        if spec.fmt == "toml":
            tomllib.loads(old_text)
            present_before, _ = _entry_present(spec, old_text)
            new_text = _strip_toml_section(old_text, f"mcp_servers.{ENTRY_NAME}") if present_before else old_text
            if new_text.strip():
                tomllib.loads(new_text)
            changed = present_before
        else:
            _data, new_text, changed = _render_json_update(spec, old_text, "", [], "", remove=True)
    except Exception as exc:
        return {
            "ok": False,
            "client": spec.name,
            "status": "parse_error",
            "config_path": str(cfg),
            "applied": False,
            "changed": False,
            "error": f"Refused to modify unparseable config: {type(exc).__name__}",
        }

    diff = _unified_diff(old_text, new_text, cfg) if changed else ""
    backup_path = ""
    if apply and changed:
        backup_path = _backup_file(cfg)
        _atomic_write_text(cfg, new_text)
    return {
        "ok": True,
        "client": spec.name,
        "status": "removed" if (apply and changed) else ("not_present" if not changed else "preview_remove"),
        "config_path": str(cfg),
        "installed": installed,
        "applied": bool(apply and changed),
        "changed": changed,
        "diff": diff,
        "backup_path": backup_path,
    }


def rollback_backup(backup_path: Path | str, target_path: Path | str) -> tuple[bool, str]:
    """Restore a `.aero.bak` snapshot atomically."""
    bak = Path(backup_path)
    tgt = Path(target_path)
    if not bak.is_file():
        return False, f"Backup not found: {bak}"
    if not bak.name.endswith(".aero.bak"):
        return False, "Refused rollback from non-.aero.bak file."
    _atomic_write_text(tgt, bak.read_text(encoding="utf-8"))
    return True, f"Restored {tgt} from {bak.name}"
