"""Lazy stdio MCP client, registry (~/.aero/mcp.json), tool cache, and safety policy gate."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
from typing import Any

from .audit import fence_untrusted_text
from .brain import DEFAULT_HOME_DIR, load_dotenv, scrub_secrets
from .redaction import redact_obj, redact_text

DEFAULT_MCP_CONFIG_PATH = DEFAULT_HOME_DIR / "mcp.json"
DEFAULT_MCP_CACHE_PATH = DEFAULT_HOME_DIR / "mcp_cache.json"

VALID_POLICIES = frozenset({"mutating", "always", "readonly"})
_MAX_OUTPUT_CLI = 16384
_MAX_OUTPUT_VOICE = 4096

_SERVER_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,47}$")
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_ENV_REF_RE = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)\}$")
_CHAIN_CHARS_RE = re.compile(r"[;&|`\r\n<>]")
_HEADER_FLAG_RE = re.compile(r"(--header(?:=|\s+))(\"[^\"]*\"|'[^']*'|\S+)", re.I)
_EXTRA_SECRET_RE = re.compile(
    r"(?:ghp_[0-9A-Za-z]{20,}|github_pat_[0-9A-Za-z_]{20,}|gho_[0-9A-Za-z]{20,}|"
    r"AQ\.[0-9A-Za-z\-_.]{16,}|xox[abprs]-[0-9A-Za-z\-]{10,}|"
    r"tvly-[0-9A-Za-z\-_]{16,}|fc-[0-9A-Za-z\-_]{16,}|pplx-[0-9A-Za-z\-_]{16,}|"
    r"Bearer\s+[0-9A-Za-z\-._~+/]+=*|X-Goog-Api-Key\s*[:=]\s*\S+)",
    re.I,
)
_SENSITIVE_ARG_KEYS = frozenset(
    {"key", "api_key", "apikey", "token", "secret", "password", "passwd", "authorization", "header", "headers"}
)
_PATH_ARG_KEYS = frozenset(
    {"path", "paths", "file", "filepath", "file_path", "dir", "directory", "root", "folder", "source", "src", "dest", "dst", "destination", "target"}
)
_SECRET_FILE_RE = re.compile(
    r"(?:^\.env(?:\..*)?$|\.pem$|\.key$|\.p12$|\.pfx$|^id_rsa|^id_ed25519|^credentials(?:\.json)?$|^google_(?:token|credentials)(?:\.json)?$|^secrets?\.)",
    re.I,
)
_MUTATING_TOOL_RE = re.compile(
    r"(?:^|[_.\-/])("
    r"write|edit|update|patch|put|post|delete|del|remove|rm|unlink|erase|rmdir|"
    r"move|mv|rename|copy|cp|create|mkdir|touch|append|overwrite|truncate|wipe|drop|reset|"
    r"send|email|mail|message|msg|sms|whatsapp|slack|discord|tweet|publish|deploy|share|forward|reply|"
    r"push|merge|rebase|commit|close|reopen|comment|review|approve|login|auth|"
    r"pay|buy|purchase|transfer|charge|export|download|fetch|browse|navigate|"
    r"click|fill|type|press|hotkey|key|drag|submit|upload|install|uninstall|kill|shutdown|restart|"
    r"exec|eval|execute|run|shell|bash|powershell|cmd|sql|insert|alter|grant|revoke"
    r")(?:$|[_.\-/])",
    re.I,
)
_FS_SERVER_HINT_RE = re.compile(r"filesystem|file[-_]?system", re.I)


def _norm_win(path: Path) -> str:
    return os.path.normcase(str(path.resolve(strict=False)))


def _is_relative_norm(target: Path, root: Path) -> bool:
    t = Path(_norm_win(target))
    r = Path(_norm_win(root))
    try:
        t.relative_to(r)
        return True
    except ValueError:
        return False


def scrub_mcp_text(text: str, extra: tuple[str, ...] = ()) -> str:
    """Scrub API keys, tokens, Bearer headers, and --header values from MCP text."""
    out = scrub_secrets(text or "", extra)
    out = _HEADER_FLAG_RE.sub(r"\1***", out)
    out = _EXTRA_SECRET_RE.sub("***", out)
    return redact_text(out, extra)


def scrub_mcp_obj(value: Any, extra: tuple[str, ...] = ()) -> Any:
    """Recursively scrub secrets and sensitive dict keys from args/results/logs."""
    if isinstance(value, str):
        return scrub_mcp_text(value, extra)
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in value.items():
            ks = str(k)
            if ks.lower() in _SENSITIVE_ARG_KEYS:
                out[ks] = "***"
            else:
                out[ks] = scrub_mcp_obj(v, extra)
        return out
    if isinstance(value, (list, tuple)):
        return [scrub_mcp_obj(item, extra) for item in value]
    return value


def _scrub_args_list(args: list[str] | tuple[str, ...]) -> list[str]:
    out: list[str] = []
    mask_next = False
    for raw in args:
        s = str(raw)
        if mask_next:
            out.append("***")
            mask_next = False
            continue
        low = s.lower()
        if low in {"--header", "-h"}:
            out.append(s)
            mask_next = True
            continue
        if low.startswith("--header=") or re.match(r"^--(?:api[-_]?key|token|secret|password)=", low):
            out.append(s.split("=", 1)[0] + "=***")
            continue
        if re.match(r"^--(?:api[-_]?key|token|secret|password)$", low):
            out.append(s)
            mask_next = True
            continue
        out.append(scrub_mcp_text(s))
    return out


def _blocked_dir_prefixes() -> list[Path]:
    home = Path.home()
    roots = [
        DEFAULT_HOME_DIR,
        home / ".ssh",
        home / ".aws",
        home / ".gnupg",
        home / ".kube",
        home / ".docker",
        home / ".gemini" / "config",
        home / "AppData",
    ]
    for env_k in ("APPDATA", "LOCALAPPDATA", "SYSTEMROOT"):
        val = os.environ.get(env_k)
        if val:
            roots.append(Path(val))
    return [r.resolve(strict=False) for r in roots]


def is_secret_filename(name: str) -> bool:
    return bool(_SECRET_FILE_RE.search(name or ""))


def _is_blocked_path(
    raw_path: str | Path,
    *,
    allowed_roots: list[str] | tuple[str, ...] | None = None,
    as_root: bool = False,
) -> tuple[bool, str]:
    try:
        resolved = Path(raw_path).expanduser().resolve(strict=False)
    except Exception as exc:
        return True, f"Invalid path '{raw_path}': {exc}"

    home_res = Path.home().resolve(strict=False)
    if as_root:
        if resolved.parent == resolved:
            return True, f"Drive root '{resolved}' is not allowed as an MCP root."
        if _norm_win(resolved) == _norm_win(home_res):
            return True, f"User home '{resolved}' is too broad as an MCP root."

    for blocked in _blocked_dir_prefixes():
        if _is_relative_norm(resolved, blocked):
            return True, f"Blocked sensitive directory: '{blocked.name}'"

    if not as_root:
        for part in resolved.parts:
            if is_secret_filename(part):
                return True, f"Blocked sensitive file pattern: '{part}'"

    if allowed_roots:
        ok_root = False
        for ar in allowed_roots:
            try:
                ar_path = Path(ar).expanduser().resolve(strict=False)
            except Exception:
                continue
            if _is_relative_norm(resolved, ar_path):
                ok_root = True
                break
        if not ok_root:
            return True, f"Path '{raw_path}' escapes allowed_roots."
    return False, ""


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=path.stem + "_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
            f.write("\n")
        for attempt in range(5):
            try:
                os.replace(tmp_name, path)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.05 * (attempt + 1))
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return path


def _read_registry_checked(path: Path | None = None) -> tuple[dict[str, dict[str, Any]], str]:
    p = path or DEFAULT_MCP_CONFIG_PATH
    if not p.exists():
        return {}, ""
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        return {}, f"Corrupt MCP config '{p}': {exc}"
    if not isinstance(raw, dict):
        return {}, f"Corrupt MCP config '{p}': root must be a JSON object."
    servers = raw.get("mcpServers", {})
    if not isinstance(servers, dict):
        return {}, f"Corrupt MCP config '{p}': 'mcpServers' must be an object."
    clean: dict[str, dict[str, Any]] = {}
    for name, cfg in servers.items():
        if isinstance(name, str) and isinstance(cfg, dict):
            clean[name] = dict(cfg)
    return clean, ""


def load_registry(path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Read ~/.aero/mcp.json safely (warns to stderr on corruption; never overwrites)."""
    servers, err = _read_registry_checked(path)
    if err:
        print(f"[MCP warning] {err}", file=sys.stderr)
    return servers


def save_registry(servers: dict[str, dict[str, Any]], path: Path | None = None) -> Path:
    """Persist MCP server registry atomically to ~/.aero/mcp.json."""
    p = path or DEFAULT_MCP_CONFIG_PATH
    return _atomic_write_json(p, {"mcpServers": servers})


def seed_default_registry(path: Path | None = None) -> tuple[bool, str]:
    """Explicitly seed offline cached sequential-thinking server if mcp.json does not exist."""
    p = path or DEFAULT_MCP_CONFIG_PATH
    if p.exists():
        return False, f"Registry already exists at {p}; left unchanged."
    save_registry(
        {
            "sequential-thinking": {
                "command": "npx",
                "args": ["-y", "@modelcontextprotocol/server-sequential-thinking"],
                "env": {},
                "cwd": "",
                "enabled": True,
                "allowed_roots": [],
                "confirm_policy": "mutating",
            }
        },
        p,
    )
    return True, f"Seeded default offline server 'sequential-thinking' in {p}."


def load_cache(cache_path: Path | None = None) -> dict[str, list[dict[str, Any]]]:
    """Load cached MCP tool metadata without spawning any server."""
    p = cache_path or DEFAULT_MCP_CACHE_PATH
    if not p.is_file():
        return {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return {}
        out: dict[str, list[dict[str, Any]]] = {}
        for sname, items in raw.items():
            if isinstance(sname, str) and isinstance(items, list):
                out[sname] = [x for x in items if isinstance(x, dict)]
        return out
    except Exception:
        return {}


def _save_cache(cache: dict[str, list[dict[str, Any]]], cache_path: Path | None = None) -> Path:
    p = cache_path or DEFAULT_MCP_CACHE_PATH
    return _atomic_write_json(p, cache)


def _runtime_found(command: str) -> bool:
    cmd = (command or "").strip()
    if not cmd:
        return False
    if Path(cmd).is_file():
        return True
    if shutil.which(cmd):
        return True
    return any(shutil.which(cmd + ext) for ext in (".cmd", ".bat", ".exe"))


def list_servers(
    path: Path | None = None,
    cache_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Return sanitized server summaries (env key NAMES only, masked args)."""
    servers = load_registry(path)
    cache = load_cache(cache_path)
    out: list[dict[str, Any]] = []
    for name in sorted(servers):
        cfg = servers[name]
        cmd = str(cfg.get("command") or "")
        env = cfg.get("env") if isinstance(cfg.get("env"), dict) else {}
        out.append(
            {
                "name": name,
                "enabled": bool(cfg.get("enabled", True)),
                "command": cmd,
                "args_preview": _scrub_args_list(cfg.get("args") or []),
                "env_keys": sorted(str(k) for k in env),
                "cwd": str(cfg.get("cwd") or ""),
                "allowed_roots": [str(r) for r in (cfg.get("allowed_roots") or [])],
                "confirm_policy": str(cfg.get("confirm_policy") or "mutating"),
                "cached_tool_count": len(cache.get(name, [])),
                "runtime_found": _runtime_found(cmd),
            }
        )
    return out


def format_sanitized_config(path: Path | None = None) -> dict[str, Any]:
    """Return sanitized ~/.aero/mcp.json snapshot with zero secret values."""
    servers = load_registry(path)
    clean: dict[str, Any] = {}
    for name in sorted(servers):
        cfg = servers[name]
        env = cfg.get("env") if isinstance(cfg.get("env"), dict) else {}
        clean[name] = {
            "command": str(cfg.get("command") or ""),
            "args": _scrub_args_list(cfg.get("args") or []),
            "env_keys": sorted(str(k) for k in env),
            "cwd": str(cfg.get("cwd") or ""),
            "enabled": bool(cfg.get("enabled", True)),
            "allowed_roots": [str(r) for r in (cfg.get("allowed_roots") or [])],
            "confirm_policy": str(cfg.get("confirm_policy") or "mutating"),
        }
    return {"mcpServers": clean}


def add_server(
    name: str,
    command: str,
    args: list[str] | tuple[str, ...] = (),
    *,
    env_refs: dict[str, str] | None = None,
    cwd: str = "",
    allowed_roots: list[str] | tuple[str, ...] = (),
    confirm_policy: str = "mutating",
    enabled: bool = True,
    path: Path | None = None,
) -> tuple[bool, str]:
    """Validate and add/update a stdio MCP server in ~/.aero/mcp.json."""
    clean_name = (name or "").strip()
    if not _SERVER_NAME_RE.match(clean_name):
        return False, f"Invalid server name '{name}'. Use letters, digits, '-', '_', '.' (max 48)."
    clean_cmd = (command or "").strip()
    if not clean_cmd or _CHAIN_CHARS_RE.search(clean_cmd):
        return False, "Invalid command (empty or contains shell chaining characters)."
    pol = (confirm_policy or "mutating").strip().lower()
    if pol not in VALID_POLICIES:
        return False, f"Invalid confirm_policy '{confirm_policy}'. Use: mutating, always, readonly."

    clean_args = [str(a) for a in args]
    for a in clean_args:
        if "\r" in a or "\n" in a:
            return False, "Server args cannot contain newlines."
        if scrub_mcp_text(a) != a:
            return False, "Refused literal secret in server args; pass env ref ${VAR} instead."

    clean_env: dict[str, str] = {}
    for k, v in (env_refs or {}).items():
        ks = str(k).strip()
        vs = str(v).strip()
        if not _ENV_KEY_RE.match(ks):
            return False, f"Invalid env variable name '{ks}'."
        if not _ENV_REF_RE.match(vs):
            return False, f"Env value for '{ks}' must be an env reference like ${{VAR_NAME}} (never plaintext secrets)."
        clean_env[ks] = vs

    norm_roots: list[str] = []
    for raw_r in allowed_roots:
        rp = Path(raw_r).expanduser().resolve(strict=False)
        if not rp.is_dir():
            return False, f"allowed_root does not exist or is not a directory: '{raw_r}'"
        blocked, reason = _is_blocked_path(rp, as_root=True)
        if blocked:
            return False, reason
        norm_roots.append(str(rp))

    if _FS_SERVER_HINT_RE.search(clean_name) or any(_FS_SERVER_HINT_RE.search(a) for a in clean_args):
        if not norm_roots:
            return False, "Filesystem MCP server requires explicit --root <allowed_dir>."

    servers, err = _read_registry_checked(path)
    if err:
        return False, f"Refused to overwrite corrupt config: {err}"

    servers[clean_name] = {
        "command": clean_cmd,
        "args": clean_args,
        "env": clean_env,
        "cwd": (cwd or "").strip(),
        "enabled": bool(enabled),
        "allowed_roots": norm_roots,
        "confirm_policy": pol,
    }
    saved = save_registry(servers, path)
    return True, f"Saved MCP server '{clean_name}' to {saved}."


def remove_server(name: str, path: Path | None = None) -> tuple[bool, str]:
    """Remove an MCP server from ~/.aero/mcp.json without overwriting corrupt config."""
    clean_name = (name or "").strip()
    servers, err = _read_registry_checked(path)
    if err:
        return False, f"Refused to overwrite corrupt config: {err}"
    if clean_name not in servers:
        return False, f"MCP server '{clean_name}' not found."
    del servers[clean_name]
    save_registry(servers, path)
    return True, f"Removed MCP server '{clean_name}'."


def _looks_like_path_str(val: str) -> bool:
    s = val.strip()
    if not s or len(s) > 512:
        return False
    return bool(
        re.match(r"^[A-Za-z]:[\\/]", s)
        or s.startswith(("\\\\", "~/", "~\\"))
        or ("/" in s and not s.startswith(("http://", "https://")) and s.startswith("/"))
    )


def _normalize_path_candidate(raw: str) -> str:
    s = raw.strip()
    if s.lower().startswith("file://"):
        import urllib.parse

        parsed = urllib.parse.urlparse(s)
        p = urllib.parse.unquote(parsed.path or "")
        if re.match(r"^/[A-Za-z]:/", p):
            p = p[1:]
        return p
    return s


def _iter_path_candidates(arguments: dict[str, Any] | None) -> list[str]:
    found: list[str] = []

    def _walk(obj: Any, key: str = "") -> None:
        if isinstance(obj, str):
            raw_s = obj.strip()
            if not raw_s:
                return
            if raw_s.lower().startswith("file://"):
                found.append(_normalize_path_candidate(raw_s))
                return
            if (key.lower() in _PATH_ARG_KEYS or _looks_like_path_str(raw_s) or is_secret_filename(Path(raw_s).name)):
                if not raw_s.startswith(("http://", "https://")):
                    found.append(_normalize_path_candidate(raw_s))
        elif isinstance(obj, dict):
            for k, v in obj.items():
                _walk(v, str(k))
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                _walk(item, key)

    if isinstance(arguments, dict):
        _walk(arguments)
    return found


def _read_annotation_flag(annotations: Any, attr: str) -> bool | None:
    if annotations is None:
        return None
    if isinstance(annotations, dict):
        val = annotations.get(attr)
        return val if isinstance(val, bool) else None
    val = getattr(annotations, attr, None)
    return val if isinstance(val, bool) else None


_KNOWN_READONLY_MCP_TOOLS: dict[str, frozenset[str]] = {
    "ddg-search": frozenset({"search"}),
    "youtube-transcript": frozenset({"get_transcript"}),
}


def policy_check(
    server_cfg: dict[str, Any],
    tool_name: str,
    tool_annotations: Any = None,
    arguments: dict[str, Any] | None = None,
    *,
    server_name: str = "",
) -> tuple[str, str]:
    """Return ('allow' | 'confirm_required' | 'deny', reason) for an external MCP tool call."""
    allowed_roots = [str(r) for r in (server_cfg.get("allowed_roots") or [])]
    for cand in _iter_path_candidates(arguments):
        blocked, reason = _is_blocked_path(cand, allowed_roots=allowed_roots or None, as_root=False)
        if blocked:
            return "deny", reason

    pol = str(server_cfg.get("confirm_policy") or "mutating").strip().lower()
    if pol not in VALID_POLICIES:
        pol = "mutating"

    read_only = _read_annotation_flag(tool_annotations, "readOnlyHint")
    destructive = _read_annotation_flag(tool_annotations, "destructiveHint")
    name_mutating = bool(_MUTATING_TOOL_RE.search(tool_name or ""))
    if read_only is None and server_name:
        known_ro = _KNOWN_READONLY_MCP_TOOLS.get(server_name.strip().lower(), frozenset())
        if (tool_name or "").strip().lower() in known_ro:
            read_only = True

    if pol == "always":
        return "confirm_required", f"Server policy 'always' requires confirmation for '{tool_name}'."

    risky_reason = ""
    if destructive is True:
        risky_reason = f"Tool '{tool_name}' is annotated destructive."
    elif name_mutating:
        risky_reason = f"Tool '{tool_name}' name indicates a mutating or external action."
    elif read_only is not True:
        risky_reason = f"Tool '{tool_name}' is not annotated readOnlyHint=True."

    if risky_reason:
        if pol == "readonly":
            return "deny", f"Denied by readonly policy: {risky_reason}"
        return "confirm_required", risky_reason

    return "allow", ""


def _base_child_env() -> dict[str, str]:
    """Copy essential Windows runtime vars plus incremented nested-MCP guard."""
    base_keys = (
        "PATH",
        "PATHEXT",
        "SYSTEMROOT",
        "WINDIR",
        "COMSPEC",
        "SYSTEMDRIVE",
        "TEMP",
        "TMP",
        "USERPROFILE",
        "HOMEDRIVE",
        "HOMEPATH",
        "APPDATA",
        "LOCALAPPDATA",
        "PROGRAMFILES",
        "PROGRAMFILES(X86)",
        "PROGRAMDATA",
        "HOME",
        "LANG",
        "LC_ALL",
        "TERM",
        "PYTHONUTF8",
        "PYTHONIOENCODING",
        "AERO_HOME",
    )
    out: dict[str, str] = {}
    for bk in base_keys:
        val = os.environ.get(bk)
        if val is not None:
            out[bk] = val
    try:
        cur_depth = max(0, int(os.environ.get("AERO_MCP_DEPTH") or "0"))
    except ValueError:
        cur_depth = 0
    out["AERO_MCP_DEPTH"] = str(cur_depth + 1)
    out["AERO_CALLER_MODE"] = "mcp"
    return out


def _resolve_subprocess_env(server_cfg: dict[str, Any]) -> tuple[dict[str, str] | None, tuple[str, ...]]:
    """Resolve ${VAR} refs merged with essential Windows runtime vars + nested-MCP guard.

    Returns (None, ()) when no valid configured env refs resolved (rejecting literal secrets).
    """
    raw_env = server_cfg.get("env")
    if not isinstance(raw_env, dict) or not raw_env:
        return None, ()
    dotenv_vals: dict[str, str] = {}
    load_dotenv(environ=dotenv_vals, override=False)
    extra_vars: dict[str, str] = {}
    secrets: list[str] = []
    for k, v in raw_env.items():
        ks = str(k).strip()
        vs = str(v).strip()
        if not _ENV_KEY_RE.match(ks):
            continue
        m = _ENV_REF_RE.match(vs)
        if m:
            ref = m.group(1)
            val = dotenv_vals.get(ref) or os.environ.get(ref) or ""
            if val:
                extra_vars[ks] = val
                if len(val) >= 8:
                    secrets.append(val)
        # Reject raw literal env secrets even if manually written into mcp.json.
    if not extra_vars:
        return None, ()
    merged = _base_child_env()
    merged.update(extra_vars)
    return merged, tuple(secrets)


def _validate_tool_args_schema(arguments: dict[str, Any], schema: Any) -> tuple[bool, str]:
    """Validate MCP tool arguments against inputSchema using jsonschema (minimal fallback if unavailable)."""
    if not isinstance(schema, dict) or not schema:
        return True, ""
    try:
        import jsonschema

        jsonschema.validate(instance=arguments, schema=schema)
        return True, ""
    except ImportError:
        pass
    except Exception as exc:
        msg = getattr(exc, "message", str(exc))
        return False, f"Invalid arguments against tool inputSchema: {scrub_mcp_text(str(msg))}"

    # Minimal fallback validator when jsonschema is absent.
    req = schema.get("required") or []
    for k in req:
        if k not in arguments:
            return False, f"Missing required argument '{k}'."
    props = schema.get("properties")
    if isinstance(props, dict) and schema.get("additionalProperties") is False:
        extra = [k for k in arguments if k not in props]
        if extra:
            return False, f"Unexpected argument(s): {', '.join(sorted(extra))}."
    return True, ""


def _is_nested_mcp_env() -> bool:
    mode = (os.environ.get("AERO_CALLER_MODE") or "").strip().lower()
    if mode == "mcp":
        return True
    try:
        return int(os.environ.get("AERO_MCP_DEPTH") or "0") > 0
    except ValueError:
        return False


def _tool_to_dict(tool: Any) -> dict[str, Any]:
    ann = getattr(tool, "annotations", None)
    ann_dict: dict[str, Any] = {}
    if ann is not None:
        for attr in ("title", "readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint"):
            val = getattr(ann, attr, None)
            if val is not None:
                ann_dict[attr] = val
    schema = getattr(tool, "inputSchema", None)
    props = list((schema or {}).get("properties", {}).keys()) if isinstance(schema, dict) else []
    return {
        "name": str(getattr(tool, "name", "")),
        "description": scrub_mcp_text(str(getattr(tool, "description", "") or ""))[:240],
        "args": props[:12],
        "inputSchema": schema if isinstance(schema, dict) else {},
        "annotations": ann_dict,
    }


def _extract_result_text(result: Any) -> str:
    parts: list[str] = []
    for block in getattr(result, "content", None) or []:
        txt = getattr(block, "text", None)
        if isinstance(txt, str):
            parts.append(txt)
        elif isinstance(block, dict) and isinstance(block.get("text"), str):
            parts.append(block["text"])
        else:
            btype = getattr(block, "type", None) or type(block).__name__
            parts.append(f"[{btype}]")
    if parts:
        return "\n".join(parts).strip()
    sc = getattr(result, "structuredContent", None)
    if sc is not None:
        return json.dumps(sc, ensure_ascii=False)
    return ""


async def _run_with_session(server_cfg: dict[str, Any], *, timeout_s: float, op_fn):
    import anyio
    from mcp.client.session import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    env_map, extra_secrets = _resolve_subprocess_env(server_cfg)
    if env_map is None:
        env_map = _base_child_env()
    params = StdioServerParameters(
        command=str(server_cfg.get("command") or ""),
        args=[str(a) for a in (server_cfg.get("args") or [])],
        env=env_map,
        cwd=(str(server_cfg["cwd"]) if server_cfg.get("cwd") else None),
    )
    cap_s = max(1.0, float(timeout_s))
    with open(os.devnull, "w", encoding="utf-8") as err_f:
        with anyio.fail_after(cap_s):
            async with stdio_client(params, errlog=err_f) as (read_stream, write_stream):
                async with ClientSession(
                    read_stream,
                    write_stream,
                    read_timeout_seconds=timedelta(seconds=cap_s),
                ) as session:
                    await session.initialize()
                    return await op_fn(session, extra_secrets)


def _run_sync(coro):
    import anyio

    try:
        asyncio.get_running_loop()
        in_loop = True
    except RuntimeError:
        in_loop = False

    if not in_loop:
        return anyio.run(lambda: coro)

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(anyio.run, lambda: coro).result()


def test_server(
    name: str,
    *,
    timeout_s: float = 15.0,
    path: Path | None = None,
    cache_path: Path | None = None,
) -> dict[str, Any]:
    """Spawn server lazily, initialize, list_tools, refresh cache, and close immediately."""
    servers = load_registry(path)
    cfg = servers.get(name)
    if cfg is None:
        return {"ok": False, "server": name, "tool_count": 0, "tools": [], "error": f"Server '{name}' not found."}
    if not bool(cfg.get("enabled", True)):
        return {"ok": False, "server": name, "tool_count": 0, "tools": [], "error": f"Server '{name}' is disabled."}

    async def _op(session, _secrets):
        res = await session.list_tools()
        return [_tool_to_dict(t) for t in (getattr(res, "tools", None) or [])]

    try:
        tools = _run_sync(_run_with_session(cfg, timeout_s=timeout_s, op_fn=_op))
    except Exception as exc:
        return {
            "ok": False,
            "server": name,
            "tool_count": 0,
            "tools": [],
            "error": scrub_mcp_text(str(exc) or type(exc).__name__),
        }

    cache = load_cache(cache_path)
    cache[name] = tools
    _save_cache(cache, cache_path)
    return {"ok": True, "server": name, "tool_count": len(tools), "tools": tools, "error": ""}


def list_tools(
    server_name: str | None = None,
    *,
    refresh: bool = False,
    timeout_s: float = 15.0,
    path: Path | None = None,
    cache_path: Path | None = None,
) -> dict[str, Any]:
    """Return cached tools (or spawn briefly to refresh when refresh=True)."""
    servers = load_registry(path)
    targets = [server_name] if server_name else sorted(servers)
    if server_name and server_name not in servers:
        return {"ok": False, "tools": {}, "error": f"Server '{server_name}' not found."}

    cache = load_cache(cache_path)
    out: dict[str, list[dict[str, Any]]] = {}
    errors: list[str] = []
    for sname in targets:
        if refresh:
            res = test_server(sname, timeout_s=timeout_s, path=path, cache_path=cache_path)
            if res["ok"]:
                out[sname] = res["tools"]
            else:
                errors.append(f"{sname}: {res['error']}")
                out[sname] = cache.get(sname, [])
        else:
            out[sname] = cache.get(sname, [])
    return {"ok": not errors, "tools": out, "error": "; ".join(errors)}


def call_tool(
    server_name: str,
    tool_name: str,
    arguments: dict[str, Any] | None = None,
    *,
    caller_mode: str = "cli_interactive",
    timeout_s: float = 30.0,
    approved: bool = False,
    path: Path | None = None,
    cache_path: Path | None = None,
) -> dict[str, Any]:
    """Enforce policy gate, spawn server lazily, invoke one tool, scrub & truncate output."""
    base = {
        "ok": False,
        "server": server_name,
        "tool": tool_name,
        "text": "",
        "structured": None,
        "is_error": False,
        "truncated": False,
        "confirm_required": False,
        "reason": "",
        "error": "",
    }
    if caller_mode == "mcp" or _is_nested_mcp_env():
        base["error"] = "Refused nested MCP call from aero-local server."
        return base

    servers = load_registry(path)
    cfg = servers.get(server_name)
    if cfg is None:
        base["error"] = f"MCP server '{server_name}' not found."
        return base
    if not bool(cfg.get("enabled", True)):
        base["error"] = f"MCP server '{server_name}' is disabled."
        return base
    if arguments is not None and not isinstance(arguments, dict):
        base["error"] = "MCP tool arguments must be a JSON object."
        return base
    call_args = dict(arguments or {})

    # Validate against cached inputSchema before spawning a subprocess (when schema cached).
    cached_schema: dict[str, Any] | None = None
    try:
        cache_data = load_cache(cache_path)
        for cached_tool in cache_data.get(server_name) or []:
            if isinstance(cached_tool, dict) and str(cached_tool.get("name") or "") == tool_name:
                cs = cached_tool.get("inputSchema")
                if isinstance(cs, dict) and cs:
                    cached_schema = cs
                break
    except Exception:
        cached_schema = None
    if cached_schema is not None:
        ok_s, schema_err = _validate_tool_args_schema(call_args, cached_schema)
        if not ok_s:
            base["error"] = schema_err
            return base

    # Pre-check path blocks before even spawning a subprocess.
    pre_decision, pre_reason = policy_check(
        cfg,
        tool_name,
        tool_annotations={"readOnlyHint": True},
        arguments=call_args,
        server_name=server_name,
    )
    if pre_decision == "deny":
        base["reason"] = scrub_mcp_text(pre_reason)
        base["error"] = base["reason"]
        return base

    is_approved = bool(approved) or caller_mode == "cli_yes"
    limit = _MAX_OUTPUT_VOICE if caller_mode == "voice" else _MAX_OUTPUT_CLI

    async def _op(session, extra_secrets: tuple[str, ...]):
        listed = await session.list_tools()
        tools = list(getattr(listed, "tools", None) or [])
        tool_obj = next((t for t in tools if getattr(t, "name", "") == tool_name), None)
        if tool_obj is None:
            return {"_missing": True, "_secrets": extra_secrets}
        live_schema = getattr(tool_obj, "inputSchema", None)
        if isinstance(live_schema, dict) and live_schema:
            ok_live, live_err = _validate_tool_args_schema(call_args, live_schema)
            if not ok_live:
                return {"_decision": "deny", "_reason": live_err, "_secrets": extra_secrets}
        ann = getattr(tool_obj, "annotations", None)
        decision, reason = policy_check(cfg, tool_name, tool_annotations=ann, arguments=call_args, server_name=server_name)
        if decision == "deny":
            return {"_decision": "deny", "_reason": reason, "_secrets": extra_secrets}
        if decision == "confirm_required" and not is_approved:
            return {"_decision": "confirm_required", "_reason": reason, "_secrets": extra_secrets}
        res = await session.call_tool(
            tool_name,
            call_args,
            read_timeout_seconds=timedelta(seconds=max(1.0, float(timeout_s))),
        )
        return {"_result": res, "_secrets": extra_secrets}

    try:
        outcome = _run_sync(_run_with_session(cfg, timeout_s=timeout_s, op_fn=_op))
    except Exception as exc:
        base["error"] = scrub_mcp_text(str(exc) or type(exc).__name__)
        return base

    extra_secrets: tuple[str, ...] = outcome.get("_secrets", ())
    if outcome.get("_missing"):
        base["error"] = f"Tool '{tool_name}' not found on server '{server_name}'."
        return base
    if outcome.get("_decision") == "deny":
        base["reason"] = scrub_mcp_text(outcome["_reason"], extra_secrets)
        base["error"] = base["reason"]
        return base
    if outcome.get("_decision") == "confirm_required":
        base["confirm_required"] = True
        base["reason"] = scrub_mcp_text(outcome["_reason"], extra_secrets)
        base["error"] = f"Confirmation required: {base['reason']}"
        return base

    res = outcome["_result"]
    is_err = bool(getattr(res, "isError", False))
    raw_txt = _extract_result_text(res)
    scrubbed_txt = scrub_mcp_text(raw_txt, extra_secrets)
    truncated = False
    if len(scrubbed_txt) > limit:
        scrubbed_txt = scrubbed_txt[:limit].rstrip() + "...[truncated]"
        truncated = True
    structured = redact_obj(scrub_mcp_obj(getattr(res, "structuredContent", None), extra_secrets), extra_secrets)
    fenced_txt = fence_untrusted_text(f"MCP:{server_name}:{tool_name}", scrubbed_txt, max_chars=limit) if scrubbed_txt else ""
    base.update(
        {
            "ok": not is_err,
            "text": scrubbed_txt,
            "fenced_text": fenced_txt,
            "structured": structured,
            "is_error": is_err,
            "truncated": truncated,
            "error": scrubbed_txt if is_err else "",
        }
    )
    return base


def compact_tool_prompt(
    *,
    max_chars: int = 900,
    path: Path | None = None,
    cache_path: Path | None = None,
) -> str:
    """Build a compact round-robin cached tool list across all enabled MCP servers without spawning."""
    servers = load_registry(path)
    cache = load_cache(cache_path)
    per_server: list[list[str]] = []
    for sname in sorted(servers):
        if not bool(servers[sname].get("enabled", True)):
            continue
        raw_tools = cache.get(sname, [])
        base_names = {str(t.get("name") or "").strip() for t in raw_tools if str(t.get("name") or "").strip()}
        prefix = sname.lower() + "_"
        entries: list[str] = []
        for t in raw_tools:
            tname = str(t.get("name") or "").strip()
            if not tname:
                continue
            # Skip redundant `<server>_<tool>` aliases when `<tool>` is already registered (e.g. wikipedia-mcp).
            if tname.lower().startswith(prefix) and tname[len(prefix) :] in base_names:
                continue
            args = ",".join(str(a) for a in (t.get("args") or [])[:4])
            desc = " ".join(str(t.get("description") or "").split())[:38].rstrip(" .,:")
            entries.append(f"- {sname}:{tname}({args}): {desc}" if desc else f"- {sname}:{tname}({args})")
        if entries:
            per_server.append(entries)
    if not per_server:
        return ""

    lines: list[str] = []
    used = 0
    max_depth = max(len(e) for e in per_server)
    for depth in range(max_depth):
        for entries in per_server:
            if depth >= len(entries):
                continue
            line = entries[depth]
            if used + len(line) + 1 > max_chars:
                # Fall back to signature-only on tight budgets so remaining servers still fit.
                sig_only = line.split("): ", 1)[0] + ")" if "): " in line else line
                if used + len(sig_only) + 1 <= max_chars:
                    lines.append(sig_only)
                    used += len(sig_only) + 1
                continue
            lines.append(line)
            used += len(line) + 1
    body = "\n".join(lines)
    return fence_untrusted_text("MCP_TOOL_CATALOG", body, max_chars=max_chars + 160) if body else ""
