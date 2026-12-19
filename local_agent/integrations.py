"""Zero-OAuth, zero-secret local app integrations registry for Aero P4.

Probes installed desktop tools & MCP server NAMES only (never prints env vars, args, or tokens),
and constructs safe validated deep-link targets without shell execution.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus, urlparse

from .app_index import AppIndex
from .brain import DEFAULT_HOME_DIR
from .dev_copilot import _is_safe_repo_path

DEFAULT_MCP_CONFIG_PATH = DEFAULT_HOME_DIR / "mcp.json"
_UNSAFE_SHELL_RE = re.compile(r"[;&|`$<>]")

INTEGRATIONS: dict[str, dict[str, Any]] = {
    "vscode": {
        "name": "VS Code",
        "mode": "local_app",
        "auth_required": False,
        "app_query": "visual studio code",
        "notes": "Opens safe active project folder (blocks ~/.aero, .ssh, AppData).",
    },
    "chrome": {
        "name": "Google Chrome",
        "mode": "local_app_cdp",
        "auth_required": False,
        "app_query": "google chrome",
        "notes": "Uses existing profile / CDP when active; never bypasses login/CAPTCHA.",
    },
    "whatsapp": {
        "name": "WhatsApp Desktop",
        "mode": "local_app_draft",
        "auth_required": False,
        "app_query": "whatsapp",
        "notes": "Draft-only — user reviews and sends manually.",
    },
    "spotify": {
        "name": "Spotify",
        "mode": "uri_or_web",
        "auth_required": False,
        "app_query": "spotify",
        "web_base": "https://open.spotify.com/search/",
        "notes": "Uses Spotify app if installed, else safe HTTPS web search.",
    },
    "explorer": {
        "name": "Windows Explorer",
        "mode": "local_folder",
        "auth_required": False,
        "notes": "Quick access to Downloads, Documents, Desktop, Videos, or safe repo path.",
    },
    "github": {
        "name": "GitHub",
        "mode": "https_link",
        "auth_required": False,
        "web_base": "https://github.com/search?q=",
        "notes": "HTTPS deep-link only (zero token exposure).",
    },
    "notion": {
        "name": "Notion",
        "mode": "https_link",
        "auth_required": False,
        "web_base": "https://www.notion.so/",
        "notes": "HTTPS workspace link only.",
    },
    "linear": {
        "name": "Linear",
        "mode": "https_link",
        "auth_required": False,
        "web_base": "https://linear.app/",
        "notes": "HTTPS workspace link only.",
    },
}


def _safe_https_url(url: str) -> bool:
    try:
        p = urlparse((url or "").strip())
        return p.scheme == "https" and bool(p.netloc) and not _UNSAFE_SHELL_RE.search(url)
    except Exception:
        return False


def _read_mcp_server_names(mcp_path: Path) -> list[dict[str, Any]]:
    """Read ONLY server names & enabled flags — never returns args, env, headers, or tokens."""
    if not mcp_path.is_file():
        return []
    try:
        raw = json.loads(mcp_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    servers = raw.get("mcpServers") if isinstance(raw, dict) else None
    if not isinstance(servers, dict):
        return []
    out: list[dict[str, Any]] = []
    for name, spec in sorted(servers.items()):
        if not isinstance(name, str) or not name.strip():
            continue
        disabled = bool(spec.get("disabled", False)) if isinstance(spec, dict) else False
        out.append({"name": name.strip()[:48], "enabled": not disabled})
    return out


def probe_integrations(
    *,
    app_index: AppIndex | None = None,
    mcp_config_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Inspect local availability of dedicated integrations without exposing secrets."""
    idx = app_index or AppIndex()
    rows: list[dict[str, Any]] = []
    for key, meta in INTEGRATIONS.items():
        if key == "explorer":
            installed = os.name == "nt"
        elif meta["mode"] == "https_link":
            installed = True
        else:
            q = str(meta.get("app_query") or key)
            hit = idx.resolve_app(q)
            installed = hit is not None
        rows.append({
            "id": key,
            "name": meta["name"],
            "installed": installed,
            "mode": meta["mode"],
            "auth_required": bool(meta["auth_required"]),
            "notes": meta["notes"],
        })

    mcp_servers = _read_mcp_server_names(mcp_config_path or DEFAULT_MCP_CONFIG_PATH)
    enabled_names = [s["name"] for s in mcp_servers if s["enabled"]]
    rows.append({
        "id": "mcp",
        "name": f"MCP Servers ({len(enabled_names)} enabled)",
        "installed": bool(enabled_names),
        "mode": "stdio_mcp",
        "auth_required": False,
        "notes": ", ".join(enabled_names[:8]) if enabled_names else "No enabled MCP servers configured.",
    })
    return rows


def build_integration_target(
    name: str,
    query: str = "",
    *,
    project_path: str = "",
    app_index: AppIndex | None = None,
) -> dict[str, Any]:
    """Build a safe launch target for an integration without executing it."""
    key = (name or "").strip().lower()
    if key not in INTEGRATIONS:
        return {"ok": False, "error": f"Unknown integration '{name}'. Available: {', '.join(sorted(INTEGRATIONS.keys()))}"}
    clean_q = " ".join((query or "").split()).strip()
    if _UNSAFE_SHELL_RE.search(clean_q):
        return {"ok": False, "error": "Unsafe characters rejected in integration query."}

    if key == "vscode":
        target_path = project_path.strip()
        if target_path:
            p = Path(target_path)
            if not _is_safe_repo_path(p) or not p.exists():
                return {"ok": False, "error": f"Refused or missing project path: {target_path}"}
            return {"ok": True, "launch_kind": "app_path", "target": str(p.resolve(strict=False)), "app": "visual studio code", "message": f"Open {p.name} in VS Code."}
        return {"ok": True, "launch_kind": "open_app", "target": "visual studio code", "message": "Open VS Code."}

    if key == "explorer":
        folder_map = {
            "downloads": Path.home() / "Downloads",
            "documents": Path.home() / "Documents",
            "desktop": Path.home() / "Desktop",
            "videos": Path.home() / "Videos",
        }
        if clean_q.lower() in folder_map:
            fp = folder_map[clean_q.lower()]
            return {"ok": True, "launch_kind": "open_folder", "target": str(fp), "message": f"Open {fp.name} folder."}
        if project_path.strip():
            p = Path(project_path.strip())
            if not _is_safe_repo_path(p) or not p.is_dir():
                return {"ok": False, "error": f"Refused or missing folder: {project_path}"}
            return {"ok": True, "launch_kind": "open_folder", "target": str(p.resolve(strict=False)), "message": f"Open {p.name} folder."}
        return {"ok": True, "launch_kind": "open_folder", "target": str(Path.home() / "Downloads"), "message": "Open Downloads folder."}

    if key == "spotify":
        idx = app_index or AppIndex()
        if clean_q:
            if idx.resolve_app("spotify") is not None:
                return {"ok": True, "launch_kind": "open_url", "target": f"spotify:search:{quote_plus(clean_q)}", "message": f"Search Spotify app for '{clean_q}'."}
            url = f"https://open.spotify.com/search/{quote_plus(clean_q)}"
            return {"ok": True, "launch_kind": "open_url", "target": url, "message": f"Open Spotify web search for '{clean_q}'."}
        return {"ok": True, "launch_kind": "open_app", "target": "spotify", "message": "Open Spotify."}

    if key in {"chrome", "whatsapp"}:
        return {"ok": True, "launch_kind": "open_app", "target": str(INTEGRATIONS[key]["app_query"]), "message": f"Open {INTEGRATIONS[key]['name']}."}

    base = str(INTEGRATIONS[key]["web_base"])
    url = (base + quote_plus(clean_q)) if (key == "github" and clean_q) else base
    if not _safe_https_url(url):
        return {"ok": False, "error": f"Rejected unsafe URL: {url}"}
    return {"ok": True, "launch_kind": "open_url", "target": url, "message": f"Open {INTEGRATIONS[key]['name']}."}
