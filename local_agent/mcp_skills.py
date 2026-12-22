"""Safe external MCP tool execution with per-server/per-tool allowlists.

Reuses ``local_agent.mcp_client``, ``local_agent.permission_policy``,
``local_agent.audit``, and ``local_agent.brain`` without duplicating domain logic.

Safety guarantees:
- Fail-closed default allowlist (``AERO_HOME/mcp_allowlist.json``):
  ``enabled=False, servers={}``.
- Strictly rejects undeclared servers, undeclared tools, wildcard ``*`` entries,
  generic shell/exec tool names, and tier downgrades below authoritative
  ``permission_policy`` / tool-name floors.
- Blocks protected paths and secret filenames inside tool arguments.
- Enforces strict ``approved is True`` gate for every tier in
  ``APPROVAL_REQUIRED_TIERS``.
- ``_adapt_mcp_call`` ALWAYS forces ``approved=False`` so untrusted LLM params
  can never self-approve high-tier MCP calls.
- Scrubs secret-looking argument keys before logging, scrubs output secrets,
  and wraps all MCP tool output with ``audit.fence_untrusted_text``.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Mapping

from . import mcp_client
from .audit import fence_untrusted_text, sanitize_untrusted_text, scrub_audit_detail
from .brain import DEFAULT_HOME_DIR, scrub_secrets
from .permission_policy import (
    APPROVAL_REQUIRED_TIERS,
    PERMISSION_TIERS,
    _TIER_RANK,
    _max_tier,
    classify_skill_permission,
    is_protected_path,
)
from .skill_registry import SkillSpec

logger = logging.getLogger(__name__)

_TOOL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-]{0,63}$")
_ARG_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-]{0,63}$")
_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")

_BLOCKED_EXEC_TOKENS: frozenset[str] = frozenset({
    "shell",
    "bash",
    "sh",
    "zsh",
    "powershell",
    "pwsh",
    "cmd",
    "exec",
    "execute",
    "eval",
    "subprocess",
    "spawn",
    "terminal",
})
_BLOCKED_EXEC_NORMALIZED: frozenset[str] = frozenset({
    "run_command",
    "run_shell",
    "run_script",
    "run_cmd",
    "system",
    "cmd_exe",
})

_EXTERNAL_COMMS_TOKENS: frozenset[str] = frozenset({
    "send",
    "email",
    "mail",
    "message",
    "msg",
    "sms",
    "whatsapp",
    "slack",
    "discord",
    "dm",
    "notify",
})
_PUBLIC_PUBLISH_TOKENS: frozenset[str] = frozenset({"publish", "tweet", "post"})
_JOB_SUBMIT_TOKENS: frozenset[str] = frozenset({"submit"})
_DESTRUCTIVE_TOKENS: frozenset[str] = frozenset({
    "delete",
    "del",
    "remove",
    "rm",
    "unlink",
    "erase",
    "rmdir",
    "truncate",
    "wipe",
    "drop",
    "deploy",
    "push",
    "force",
})
_REVERSIBLE_TOKENS: frozenset[str] = frozenset({
    "write",
    "edit",
    "update",
    "patch",
    "put",
    "create",
    "mkdir",
    "touch",
    "move",
    "mv",
    "rename",
    "copy",
    "cp",
    "append",
    "overwrite",
    "upload",
    "comment",
})

_EXTRA_SECRET_KEY_SUBSTRINGS: tuple[str, ...] = (
    "secret",
    "token",
    "password",
    "passwd",
    "passcode",
    "api_key",
    "apikey",
    "auth",
    "credential",
    "private_key",
    "cookie",
    "otp",
    "cvv",
    "ssn",
)
_PATH_KEY_SUBSTRINGS: tuple[str, ...] = (
    "path",
    "file",
    "dir",
    "folder",
    "root",
    "dest",
    "dst",
    "src",
    "target",
    "out",
)
_MAX_OUTPUT_CHARS = 8000
_DEFAULT_MAX_CALLS = 10


def _aero_home() -> Path:
    raw = (os.environ.get("AERO_HOME") or "").strip()
    if raw:
        return Path(raw).expanduser()
    return DEFAULT_HOME_DIR


def default_allowlist_path() -> Path:
    return _aero_home() / "mcp_allowlist.json"


def _tool_tokens(tool_name: str) -> set[str]:
    return {tok for tok in _TOKEN_SPLIT_RE.split((tool_name or "").lower()) if tok}


def _is_blocked_exec_tool(tool_name: str) -> bool:
    low = (tool_name or "").strip().lower()
    if not low:
        return True
    norm = "_".join(t for t in _TOKEN_SPLIT_RE.split(low) if t)
    if norm in _BLOCKED_EXEC_NORMALIZED or low in _BLOCKED_EXEC_TOKENS:
        return True
    return bool(_tool_tokens(low) & _BLOCKED_EXEC_TOKENS)


def _tool_name_tier_floor(tool_name: str) -> str:
    tokens = _tool_tokens(tool_name)
    tier = "readonly"
    if tokens & _REVERSIBLE_TOKENS:
        tier = _max_tier(tier, "reversible_local")
    if tokens & _EXTERNAL_COMMS_TOKENS:
        tier = _max_tier(tier, "external_comms")
    if tokens & _PUBLIC_PUBLISH_TOKENS:
        tier = _max_tier(tier, "public_publish")
    if tokens & _JOB_SUBMIT_TOKENS:
        tier = _max_tier(tier, "job_submit")
    if tokens & _DESTRUCTIVE_TOKENS:
        tier = _max_tier(tier, "financial_destructive")
    return tier


def _is_secret_key(key: str) -> bool:
    kl = str(key or "").strip().lower()
    if kl in mcp_client._SENSITIVE_ARG_KEYS:
        return True
    return any(sub in kl for sub in _EXTRA_SECRET_KEY_SUBSTRINGS)


def redact_arguments(arguments: Any) -> Any:
    """Recursively redact secret-looking keys and secret patterns before logging/preview."""
    if isinstance(arguments, str):
        return scrub_audit_detail(mcp_client.scrub_mcp_text(arguments), max_chars=240)
    if isinstance(arguments, Mapping):
        out: dict[str, Any] = {}
        for k, v in arguments.items():
            ks = str(k)
            if _is_secret_key(ks):
                out[ks] = "***"
            else:
                out[ks] = redact_arguments(v)
        return out
    if isinstance(arguments, (list, tuple)):
        return [redact_arguments(item) for item in arguments]
    return arguments


def _collect_arg_path_candidates(arguments: Mapping[str, Any] | None) -> list[str]:
    if not isinstance(arguments, Mapping):
        return []
    found = list(mcp_client._iter_path_candidates(dict(arguments)))

    def _walk(obj: Any, key: str = "") -> None:
        if isinstance(obj, str):
            s = obj.strip()
            if not s or s.startswith(("http://", "https://")):
                return
            kl = key.lower()
            if any(sub in kl for sub in _PATH_KEY_SUBSTRINGS):
                found.append(s)
            elif mcp_client.is_secret_filename(Path(s).name):
                found.append(s)
        elif isinstance(obj, Mapping):
            for k, v in obj.items():
                _walk(v, str(k))
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                _walk(item, key)

    _walk(arguments)
    # Preserve order while deduplicating.
    seen: set[str] = set()
    uniq: list[str] = []
    for item in found:
        if item not in seen:
            seen.add(item)
            uniq.append(item)
    return uniq


def load_mcp_allowlist(path: Path | str | None = None) -> dict[str, Any]:
    """Load and validate mcp_allowlist.json (fail-closed default: enabled=False, servers={})."""
    target = Path(path).expanduser() if path is not None else default_allowlist_path()
    base: dict[str, Any] = {
        "enabled": False,
        "servers": {},
        "rejected": [],
        "source_path": str(target),
        "error": "",
    }
    if not target.is_file():
        return base

    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except Exception:
        base["error"] = "Invalid JSON in mcp_allowlist.json (failing closed)."
        return base

    if not isinstance(raw, dict):
        base["error"] = "mcp_allowlist.json root must be a JSON object (failing closed)."
        return base

    enabled = raw.get("enabled") is True
    raw_servers = raw.get("servers")
    if raw_servers is None:
        raw_servers = {}
    if not isinstance(raw_servers, dict):
        base["error"] = "mcp_allowlist.json 'servers' must be an object (failing closed)."
        return base

    clean_servers: dict[str, dict[str, Any]] = {}
    rejected: list[str] = []

    for sname, scfg in raw_servers.items():
        if not isinstance(sname, str) or "*" in sname or not mcp_client._SERVER_NAME_RE.match(sname):
            rejected.append(f"server:{sname}")
            continue
        if not isinstance(scfg, dict):
            rejected.append(f"server:{sname}:invalid_config")
            continue
        raw_tools = scfg.get("tools")
        if not isinstance(raw_tools, dict):
            rejected.append(f"server:{sname}:invalid_tools")
            continue

        clean_tools: dict[str, dict[str, Any]] = {}
        for tname, tcfg in raw_tools.items():
            if not isinstance(tname, str) or "*" in tname or not _TOOL_NAME_RE.match(tname):
                rejected.append(f"{sname}.{tname}:invalid_or_wildcard")
                continue
            if _is_blocked_exec_tool(tname):
                rejected.append(f"{sname}.{tname}:blocked_exec_tool")
                continue
            if not isinstance(tcfg, dict):
                rejected.append(f"{sname}.{tname}:invalid_tool_config")
                continue
            raw_tier = str(tcfg.get("tier") or "").strip().lower()
            if raw_tier not in PERMISSION_TIERS:
                rejected.append(f"{sname}.{tname}:invalid_tier")
                continue

            floor = _tool_name_tier_floor(tname)
            if _TIER_RANK[raw_tier] < _TIER_RANK[floor]:
                rejected.append(f"{sname}.{tname}:tier_downgrade({raw_tier}<{floor})")
                continue

            raw_max = tcfg.get("max_calls_per_mission", _DEFAULT_MAX_CALLS)
            if isinstance(raw_max, bool) or not isinstance(raw_max, int) or raw_max < 1:
                rejected.append(f"{sname}.{tname}:invalid_max_calls")
                continue

            allowed_keys: list[str] | None = None
            if "allowed_arg_keys" in tcfg:
                raw_keys = tcfg["allowed_arg_keys"]
                if not isinstance(raw_keys, list) or any(
                    not isinstance(k, str) or "*" in k or not _ARG_KEY_RE.match(k) for k in raw_keys
                ):
                    rejected.append(f"{sname}.{tname}:invalid_allowed_arg_keys")
                    continue
                allowed_keys = list(dict.fromkeys(raw_keys))

            entry: dict[str, Any] = {
                "tier": raw_tier,
                "max_calls_per_mission": raw_max,
            }
            if allowed_keys is not None:
                entry["allowed_arg_keys"] = allowed_keys
            clean_tools[tname] = entry

        clean_servers[sname] = {
            "enabled": scfg.get("enabled") is True,
            "tools": clean_tools,
        }

    base["enabled"] = enabled
    base["servers"] = clean_servers
    base["rejected"] = rejected
    return base


def _deny(reason: str, *, tier: str = "financial_destructive") -> dict[str, Any]:
    return {
        "allowed": False,
        "tier": tier,
        "requires_approval": True,
        "blocked": True,
        "reason": reason,
        "max_calls_per_mission": 0,
    }


def evaluate_mcp_call(
    policy: Mapping[str, Any] | None,
    server: str,
    tool: str,
    arguments: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fail-closed allowlist, argument-path, and permission-tier evaluation for an MCP tool call."""
    if not isinstance(policy, Mapping) or policy.get("enabled") is not True:
        return _deny("MCP allowlist is disabled or missing (fail-closed).")

    srv = str(server or "").strip()
    tl = str(tool or "").strip()
    if not srv or "*" in srv or not mcp_client._SERVER_NAME_RE.match(srv):
        return _deny(f"Invalid or wildcard MCP server name '{srv}'.")
    if not tl or "*" in tl or not _TOOL_NAME_RE.match(tl):
        return _deny(f"Invalid or wildcard MCP tool name '{tl}'.")
    if _is_blocked_exec_tool(tl):
        return _deny(f"Generic shell/exec MCP tool '{tl}' is strictly forbidden.")

    servers = policy.get("servers")
    if not isinstance(servers, Mapping) or srv not in servers:
        return _deny(f"MCP server '{srv}' is not declared in mcp_allowlist.json.")
    scfg = servers[srv]
    if not isinstance(scfg, Mapping) or scfg.get("enabled") is not True:
        return _deny(f"MCP server '{srv}' is disabled in mcp_allowlist.json.")

    tools = scfg.get("tools")
    if not isinstance(tools, Mapping) or tl not in tools:
        return _deny(f"MCP tool '{srv}.{tl}' is not allowlisted.")
    tcfg = tools[tl]
    if not isinstance(tcfg, Mapping):
        return _deny(f"MCP tool '{srv}.{tl}' has invalid allowlist entry.")

    declared_tier = str(tcfg.get("tier") or "").strip().lower()
    if declared_tier not in PERMISSION_TIERS:
        return _deny(f"MCP tool '{srv}.{tl}' has invalid permission tier '{declared_tier}'.")

    if arguments is not None and not isinstance(arguments, Mapping):
        return _deny("MCP tool arguments must be a JSON object.")
    args_dict = dict(arguments or {})

    if "allowed_arg_keys" in tcfg:
        raw_ak = tcfg["allowed_arg_keys"]
        if not isinstance(raw_ak, (list, tuple)) or any(not isinstance(k, str) or "*" in k for k in raw_ak):
            return _deny(f"MCP tool '{srv}.{tl}' has invalid/wildcard allowed_arg_keys.")
        allowed_keys = set(raw_ak)
        disallowed = sorted(str(k) for k in args_dict if str(k) not in allowed_keys)
        if disallowed:
            return _deny(f"MCP tool '{srv}.{tl}' rejected undeclared argument key(s): {', '.join(disallowed)}.")

    # Protected-path and secret-filename checks across all path-like/secret arguments.
    for cand in _collect_arg_path_candidates(args_dict):
        prot, why = is_protected_path(cand)
        if prot:
            return _deny(why)
        try:
            parts = Path(cand).expanduser().parts
        except Exception:
            return _deny(f"Invalid path argument '{scrub_audit_detail(cand, max_chars=80)}'.")
        for part in parts:
            if mcp_client.is_secret_filename(part):
                return _deny(f"Blocked secret filename pattern: '{part}'.")

    # Authoritative floor from tool name and permission_policy (refuses downgrades).
    name_floor = _tool_name_tier_floor(tl)
    if _TIER_RANK[declared_tier] < _TIER_RANK[name_floor]:
        return _deny(
            f"Tier downgrade refused for '{srv}.{tl}': declared '{declared_tier}' < required '{name_floor}'.",
            tier=name_floor,
        )

    pol_dec = classify_skill_permission(
        f"mcp.{srv}.{tl}",
        args_dict,
        declared_tier=declared_tier,
    )
    if pol_dec.blocked:
        return _deny(pol_dec.reason, tier=pol_dec.tier)

    auth_tier = _max_tier(declared_tier, _max_tier(name_floor, pol_dec.tier))
    if _TIER_RANK[declared_tier] < _TIER_RANK[auth_tier]:
        return _deny(
            f"Tier downgrade refused for '{srv}.{tl}': declared '{declared_tier}' < authoritative '{auth_tier}'.",
            tier=auth_tier,
        )

    raw_max = tcfg.get("max_calls_per_mission", _DEFAULT_MAX_CALLS)
    max_calls = int(raw_max) if (isinstance(raw_max, int) and not isinstance(raw_max, bool) and raw_max >= 1) else _DEFAULT_MAX_CALLS
    return {
        "allowed": True,
        "tier": auth_tier,
        "requires_approval": auth_tier in APPROVAL_REQUIRED_TIERS,
        "blocked": False,
        "reason": f"Allowlisted '{srv}.{tl}' at tier '{auth_tier}'.",
        "max_calls_per_mission": max_calls,
    }


def _extract_output_text(res: Any) -> tuple[bool, str, bool, str]:
    if isinstance(res, Mapping):
        ok = bool(res.get("ok", False))
        truncated = bool(res.get("truncated", False))
        err = str(res.get("error") or "")
        text = str(res.get("text") or "")
        if not text and res.get("structured") is not None:
            try:
                text = json.dumps(res["structured"], ensure_ascii=False)
            except Exception:
                text = str(res["structured"])
        return ok, text, truncated, err
    return True, str(res or ""), False, ""


def call_mcp_tool_safe(
    server: str,
    tool: str,
    arguments: Mapping[str, Any] | None = None,
    *,
    policy: Mapping[str, Any] | None = None,
    allowlist_path: Path | str | None = None,
    client: Any = None,
    approved: bool = False,
    dry_run: bool = False,
    timeout_s: float = 15.0,
    mission_call_count: int = 0,
) -> dict[str, Any]:
    """Execute an allowlisted external MCP tool with strict policy, approval, scrubbing, and fencing."""
    active_policy = load_mcp_allowlist(allowlist_path) if policy is None else policy
    args_dict = dict(arguments) if isinstance(arguments, Mapping) else arguments
    decision = evaluate_mcp_call(active_policy, server, tool, args_dict)
    tier = decision["tier"]
    req_approval = bool(decision["requires_approval"])

    if not decision["allowed"] or decision["blocked"]:
        logger.warning(
            "Blocked MCP call server=%s tool=%s reason=%s args=%s",
            scrub_audit_detail(str(server), max_chars=48),
            scrub_audit_detail(str(tool), max_chars=64),
            scrub_audit_detail(str(decision["reason"]), max_chars=160),
            redact_arguments(args_dict if isinstance(args_dict, Mapping) else {}),
        )
        return {
            "ok": False,
            "server": str(server),
            "tool": str(tool),
            "allowed": False,
            "blocked": True,
            "tier": tier,
            "requires_approval": req_approval,
            "fenced_output": "",
            "safety_flags": [],
            "reason": decision["reason"],
            "error": decision["reason"],
        }

    if int(mission_call_count) >= int(decision["max_calls_per_mission"]):
        msg = f"MCP call cap reached for '{server}.{tool}' ({decision['max_calls_per_mission']}/mission)."
        return {
            "ok": False,
            "server": str(server),
            "tool": str(tool),
            "allowed": False,
            "blocked": True,
            "tier": tier,
            "requires_approval": req_approval,
            "fenced_output": "",
            "safety_flags": [],
            "error": msg,
        }

    if dry_run:
        note = "approval would be required before live call" if req_approval else "dry-run validated"
        return {
            "ok": True,
            "dry_run": True,
            "server": str(server),
            "tool": str(tool),
            "allowed": True,
            "blocked": False,
            "tier": tier,
            "requires_approval": req_approval,
            "args_preview": redact_arguments(dict(args_dict or {})),
            "fenced_output": "",
            "safety_flags": [],
            "message": f"Dry run: would call MCP tool '{server}.{tool}' at tier '{tier}' ({note}).",
        }

    if req_approval and approved is not True:
        logger.warning(
            "MCP call awaiting approval server=%s tool=%s tier=%s args=%s",
            server,
            tool,
            tier,
            redact_arguments(dict(args_dict or {})),
        )
        return {
            "ok": False,
            "server": str(server),
            "tool": str(tool),
            "allowed": True,
            "blocked": False,
            "tier": tier,
            "requires_approval": True,
            "state": "awaiting_approval",
            "fenced_output": "",
            "safety_flags": [],
            "error": f"Explicit approval required for MCP tool '{server}.{tool}' ({tier}).",
        }

    cap_timeout = max(1.0, min(60.0, float(timeout_s)))
    call_args = dict(args_dict or {})
    try:
        if client is not None:
            if callable(client):
                raw_res = client(server, tool, call_args, timeout_s=cap_timeout)
            else:
                raw_res = client.call_tool(server, tool, call_args, timeout_s=cap_timeout, approved=approved)
        else:
            raw_res = mcp_client.call_tool(
                server,
                tool,
                call_args,
                caller_mode="mission",
                timeout_s=cap_timeout,
                approved=approved,
            )
    except Exception as exc:
        err_msg = scrub_audit_detail(mcp_client.scrub_mcp_text(f"MCP call failed: {type(exc).__name__}: {exc}"), max_chars=240)
        return {
            "ok": False,
            "server": str(server),
            "tool": str(tool),
            "allowed": True,
            "blocked": False,
            "tier": tier,
            "requires_approval": req_approval,
            "fenced_output": "",
            "safety_flags": [],
            "error": err_msg,
        }

    ok, raw_text, truncated, raw_err = _extract_output_text(raw_res)
    scrubbed_text = scrub_audit_detail(
        mcp_client.scrub_mcp_text(scrub_secrets(raw_text)),
        max_chars=_MAX_OUTPUT_CHARS,
    )
    _, flags = sanitize_untrusted_text(scrubbed_text, max_chars=_MAX_OUTPUT_CHARS)
    fenced = fence_untrusted_text(f"MCP {server}.{tool}", scrubbed_text, max_chars=_MAX_OUTPUT_CHARS)
    scrubbed_err = scrub_audit_detail(mcp_client.scrub_mcp_text(scrub_secrets(raw_err)), max_chars=240) if raw_err else ""

    return {
        "ok": ok,
        "server": str(server),
        "tool": str(tool),
        "allowed": True,
        "blocked": False,
        "tier": tier,
        "requires_approval": req_approval,
        "fenced_output": fenced,
        "safety_flags": flags,
        "truncated": truncated,
        "error": scrubbed_err,
    }


def _build_allowlist_status(allowlist_path: Path | str | None = None) -> dict[str, Any]:
    pol = load_mcp_allowlist(allowlist_path)
    server_summary: dict[str, Any] = {}
    for sname, scfg in sorted((pol.get("servers") or {}).items()):
        tools = scfg.get("tools") or {}
        server_summary[sname] = {
            "enabled": bool(scfg.get("enabled")),
            "tools": {tname: str(tcfg.get("tier") or "") for tname, tcfg in sorted(tools.items())},
        }
    return {
        "ok": True,
        "enabled": bool(pol.get("enabled")),
        "server_count": len(server_summary),
        "servers": server_summary,
        "rejected_count": len(pol.get("rejected") or ()),
        "rejected": list(pol.get("rejected") or ())[:20],
        "source_path": str(pol.get("source_path") or ""),
        "error": str(pol.get("error") or ""),
    }


def compute_mcp_approval_digest(server: str, tool: str, arguments: Mapping[str, Any] | None) -> str:
    """Canonical SHA-256 digest binding explicit mission approval to exact MCP server/tool/arguments."""
    canon = json.dumps(dict(arguments or {}), sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    payload = f"mcp.call|{str(server or '').strip().lower()}|{str(tool or '').strip().lower()}|{canon}"
    return hashlib.sha256(payload.encode("utf-8", errors="replace")).hexdigest()


def build_mcp_skill_specs(allowlist_path: Path | str | None = None) -> list[SkillSpec]:
    """Return typed SkillSpecs for allowlisted external MCP access (no LLM self-approval)."""

    def _adapt_status(_params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
        return _build_allowlist_status(allowlist_path)

    def _adapt_call(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        # Hard safety rule: NEVER read approval flags from untrusted LLM `params`.
        # Allow high-tier calls ONLY when MissionEngine supplies explicit hash-bound approval in `ctx`.
        srv = str(params["server"])
        tl = str(params["tool"])
        args_map = params.get("arguments") if isinstance(params.get("arguments"), Mapping) else {}
        ctx_approved = False
        if isinstance(ctx, Mapping) and ctx.get("mission_mcp_approved") is True:
            supplied_digest = str(ctx.get("mission_mcp_approval_digest") or "").strip().lower()
            expected_digest = compute_mcp_approval_digest(srv, tl, args_map)
            if supplied_digest and hmac.compare_digest(supplied_digest, expected_digest):
                ctx_approved = True
        return call_mcp_tool_safe(
            srv,
            tl,
            args_map,
            policy=ctx.get("mcp_policy"),
            allowlist_path=allowlist_path,
            client=ctx.get("mcp_client"),
            approved=ctx_approved,
            dry_run=bool(ctx.get("dry_run", False)),
            timeout_s=float(params.get("timeout_s") or 15.0),
            mission_call_count=int(ctx.get("mission_call_count") or 0),
        )

    return [
        SkillSpec(
            "mcp.allowlist_status",
            "mcp",
            "Inspect MCP per-server/per-tool allowlist status (fail-closed, zero secrets)",
            {},
            {"enabled": "bool", "server_count": "int", "servers": "dict", "rejected_count": "int"},
            "readonly",
            False,
            "light",
            5.0,
            True,
            "result_ok",
            _adapt_status,
        ),
        SkillSpec(
            "mcp.call",
            "mcp",
            "Call an allowlisted external MCP tool (authoritative tier gate + fenced output; never self-approves)",
            {"server": "str", "tool": "str", "arguments": "dict", "timeout_s": "float"},
            {"fenced_output": "str", "safety_flags": "list", "tier": "str"},
            "external_comms",
            True,
            "light",
            30.0,
            False,
            "result_ok",
            _adapt_call,
            ("server", "tool"),
            adapter_mode="gated_manual_handoff",
        ),
    ]
