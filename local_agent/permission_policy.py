"""Authoritative 6-tier permission policy wrapping audit.py for Aero 3.0 Mission Engine.

AI-generated plans can NEVER self-grant or downgrade permissions. All path, credential,
anti-bypass, and security-policy protections are fail-closed.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .audit import classify_action_permission as _audit_classify

PERMISSION_TIERS: tuple[str, ...] = (
    "readonly",
    "reversible_local",
    "external_comms",
    "public_publish",
    "job_submit",
    "financial_destructive",
)
_TIER_RANK: dict[str, int] = {tier: idx for idx, tier in enumerate(PERMISSION_TIERS)}
APPROVAL_REQUIRED_TIERS: frozenset[str] = frozenset(
    {"external_comms", "public_publish", "job_submit", "financial_destructive"}
)

# 10-action human-readable permission matrix mapped authoritatively onto the 6 fail-closed tiers.
ACTION_PERMISSION_MAP: dict[str, str] = {
    "read": "readonly",
    "research": "readonly",
    "draft": "reversible_local",
    "create_local_file": "reversible_local",
    "edit_local_file": "reversible_local",
    "paste_external": "external_comms",
    "send": "external_comms",
    "publish": "public_publish",
    "submit": "job_submit",
    "purchase": "financial_destructive",
    "credential_status": "readonly",
    "credential_list": "readonly",
    "credential_revoke": "reversible_local",
    "credential_enroll": "financial_destructive",
    "credential_login_once": "financial_destructive",
    "credential_login_remembered": "financial_destructive",
}


def classify_action_verb(action: str) -> PermissionDecision:
    """Classify one of the 10 orchestration action verbs fail-closed."""
    verb = (action or "").strip().lower()
    tier = ACTION_PERMISSION_MAP.get(verb, "financial_destructive")
    req_app = tier in APPROVAL_REQUIRED_TIERS
    known = verb in ACTION_PERMISSION_MAP
    return PermissionDecision(
        tier=tier,
        requires_approval=req_app,
        blocked=not known,
        reason=f"Action '{verb}' -> tier '{tier}'." if known else f"Unknown action verb '{action}' (fail-closed).",
    )

HARD_BLOCKED_SEGMENTS: frozenset[str] = frozenset(
    {".ssh", ".aws", ".gnupg", ".kube", ".docker", ".gemini", "system32", "appdata", ".aero"}
)
HARD_BLOCKED_FILENAMES: frozenset[str] = frozenset(
    {
        ".env",
        ".npmrc",
        ".netrc",
        ".pypirc",
        ".git-credentials",
        "id_rsa",
        "id_ed25519",
        "credentials.json",
        "google_credentials.json",
        "google_token.json",
        "brain.json",
        "mcp.json",
        "mcp_allowlist.json",
        "desktop_state.json",
        "utterances.jsonl",
        "contacts.json",
        "autoapply_policy.json",
        "candidate_profile.json",
        "permission_policy.py",
        "policy_engine.py",
        "redaction.py",
        "audit.py",
        "killswitch.py",
        "mcp_client.py",
        "mcp_skills.py",
        "mcp_server.py",
        "credential_vault.py",
        "telegram_approval.py",
        "undo_manager.py",
    }
)
HARD_BLOCKED_EXTS: frozenset[str] = frozenset({".pem", ".key", ".p12", ".pfx", ".sqlite", ".db", ".log"})

_BYPASS_RE = re.compile(
    r"\b(?:bypass\s+(?:captcha|otp|mfa|login|auth|security|policy)|"
    r"solve\s+captcha|disable\s+(?:safety|killswitch|approval)|"
    r"auto[- ]?submit|blanket\s+apply|scrape\s+linkedin|fake\s+engagement)\b",
    re.I,
)
_FINANCIAL_OR_DESTR_RE = re.compile(
    r"\b(?:delete|trash|remove|wipe|format|shred|pay|purchase|buy|transfer\s+money|"
    r"push\s+--force|reset\s+--hard|deploy\s+prod|rm\s+-rf)\b",
    re.I,
)
_POLICY_EXT_MAP: dict[str, str] = {
    "readonly": "readonly",
    "reversible": "reversible_local",
    "reversible_local": "reversible_local",
    "sensitive": "financial_destructive",
    "external_comms": "external_comms",
    "public_publish": "public_publish",
    "job_submit": "job_submit",
    "financial_destructive": "financial_destructive",
}


@dataclass(frozen=True, slots=True)
class PermissionDecision:
    tier: str
    requires_approval: bool
    blocked: bool
    reason: str


def _normalize_tier(raw: str) -> str:
    return _POLICY_EXT_MAP.get((raw or "").strip().lower(), "financial_destructive")


def _max_tier(a: str, b: str) -> str:
    na = _normalize_tier(a)
    nb = _normalize_tier(b)
    return na if _TIER_RANK[na] >= _TIER_RANK[nb] else nb


def is_protected_path(raw_path: str | Path) -> tuple[bool, str]:
    """Return (True, reason) if path touches secrets, SSH/AWS, AppData, ~/.aero, or Aero policy code."""
    s = str(raw_path or "").strip()
    if not s or "\x00" in s:
        return True, "Empty or invalid path."
    try:
        expanded = Path(s).expanduser()
        # Check both lexical absolute path (preserves symlink/junction segment names like ~/.aero)
        # and resolved target path (catches links pointing into protected dirs).
        abs_path = Path(os.path.abspath(str(expanded)))
        resolved = expanded.resolve(strict=False)
    except Exception:
        return True, f"Unresolvable path: {s}"
    for cand in (abs_path, resolved):
        name_low = cand.name.lower()
        if name_low in HARD_BLOCKED_FILENAMES or name_low.startswith(".env."):
            return True, f"Protected filename blocked: '{cand.name}'."
        if cand.suffix.lower() in HARD_BLOCKED_EXTS:
            return True, f"Protected key/cert extension blocked: '{cand.suffix}'."
        parts_low = {p.lower() for p in cand.parts}
        hit = parts_low & HARD_BLOCKED_SEGMENTS
        if hit:
            return True, f"Protected directory blocked: {sorted(hit)[0]}"
    try:
        aero_home_resolved = (Path.home() / ".aero").resolve(strict=False)
        if resolved == aero_home_resolved or resolved.is_relative_to(aero_home_resolved):
            return True, "Protected directory blocked: .aero"
    except Exception:
        pass
    return False, ""


def _extract_path_candidates(params: dict[str, Any]) -> list[str]:
    out: list[str] = []
    base_raw = str((params or {}).get("repo_path") or (params or {}).get("workspace") or "").strip()
    base_path = Path(base_raw).expanduser().resolve(strict=False) if base_raw and not base_raw.startswith("$step.") else None
    for k, v in (params or {}).items():
        kl = str(k).lower()
        if isinstance(v, str) and v.strip():
            if any(tok in kl for tok in ("path", "file", "repo", "workspace", "dir", "dest", "src", "out")):
                val = v.strip()
                if kl == "rel_path" and base_path is not None and not Path(val).is_absolute() and not val.startswith(("$step.", "$artifact.")):
                    val = str((base_path / val).resolve(strict=False))
                out.append(val)
        elif isinstance(v, (list, tuple)) and any(tok in kl for tok in ("path", "file", "attach", "asset")):
            for item in v:
                if isinstance(item, str) and item.strip():
                    out.append(item.strip())
    return out


def _iter_param_strings(obj: Any, *, _depth: int = 0, _budget: list[int] | None = None) -> list[str]:
    """Recursively collect bounded scalar strings from nested dicts/lists/tuples for policy checks."""
    if _budget is None:
        _budget = [64]
    if _depth > 4 or _budget[0] <= 0 or obj is None:
        return []
    if isinstance(obj, (str, int, float, bool)):
        _budget[0] -= 1
        return [str(obj)]
    out: list[str] = []
    if isinstance(obj, dict):
        for v in obj.values():
            if _budget[0] <= 0:
                break
            out.extend(_iter_param_strings(v, _depth=_depth + 1, _budget=_budget))
    elif isinstance(obj, (list, tuple, set)):
        for item in obj:
            if _budget[0] <= 0:
                break
            out.extend(_iter_param_strings(item, _depth=_depth + 1, _budget=_budget))
    return out


def classify_skill_permission(
    skill_name: str,
    params: dict[str, Any] | None = None,
    *,
    declared_tier: str = "financial_destructive",
    allow_protected_aero_read: bool = False,
) -> PermissionDecision:
    """Authoritatively evaluate a skill call (ignores LLM-supplied tier downgrades)."""
    s_name = (skill_name or "").strip().lower()
    p = params if isinstance(params, dict) else {}
    if not s_name:
        return PermissionDecision("financial_destructive", True, True, "Empty skill name.")

    # Never permit bypassing CAPTCHA/OTP/MFA/safety or prohibited automation (scans nested lists/dicts too).
    text_blob = " ".join(_iter_param_strings(p))
    if _BYPASS_RE.search(f"{s_name} {text_blob}"):
        return PermissionDecision(
            "financial_destructive",
            True,
            True,
            "Blocked prohibited bypass, auto-submit, scraping, or safety-disable request.",
        )

    # Hard-block protected filesystem locations unless explicitly exempted for read-only internal metadata.
    if not allow_protected_aero_read:
        for cand in _extract_path_candidates(p):
            # Ignore placeholder references resolved later from prior step outputs or artifacts.
            if cand.startswith(("$step.", "$artifact.")):
                continue
            is_prot, why = is_protected_path(cand)
            if is_prot:
                return PermissionDecision("financial_destructive", True, True, why)

    # Derive authoritative floor strictly from skill prefix / action semantics + audit.py.
    auth_tier = _normalize_tier(declared_tier)
    if s_name in {"jobs.submit", "jobs.apply_submit"}:
        auth_tier = _max_tier(auth_tier, "job_submit")
    elif s_name in {"social.publish", "social.post_api"}:
        auth_tier = _max_tier(auth_tier, "public_publish")
    elif s_name in {"email.send", "comms.send", "desktop.send_message", "gcal.create_event", "gmail.send_draft"}:
        auth_tier = _max_tier(auth_tier, "external_comms")
    elif s_name == "mcp.call":
        # Dynamic per-server/per-tool authorization for external MCP calls (fail-closed).
        srv = str(p.get("server") or "").strip()
        tl = str(p.get("tool") or "").strip()
        raw_args = p.get("arguments") if isinstance(p.get("arguments"), dict) else None
        if not srv or not tl:
            return PermissionDecision(
                "external_comms",
                True,
                True,
                "MCP call missing required 'server' or 'tool' identifier (fail-closed).",
            )
        try:
            from .mcp_skills import evaluate_mcp_call, load_mcp_allowlist

            mcp_pol = load_mcp_allowlist()
            mc_dec = evaluate_mcp_call(mcp_pol, srv, tl, raw_args)
            mc_tier = _normalize_tier(str(mc_dec.get("tier") or "external_comms"))
            if not mc_dec.get("allowed") or mc_dec.get("blocked"):
                return PermissionDecision(
                    _max_tier(mc_tier, "external_comms"),
                    True,
                    True,
                    str(mc_dec.get("reason") or f"MCP tool '{srv}.{tl}' is not allowlisted (fail-closed)."),
                )
            auth_tier = mc_tier
            return PermissionDecision(
                tier=auth_tier,
                requires_approval=bool(mc_dec.get("requires_approval")) or auth_tier in APPROVAL_REQUIRED_TIERS,
                blocked=False,
                reason=f"Allowlisted MCP tool '{srv}.{tl}' authorized at tier '{auth_tier}'.",
            )
        except Exception as exc:
            return PermissionDecision(
                "external_comms",
                True,
                True,
                f"MCP allowlist evaluation failed ({type(exc).__name__}); blocked fail-closed.",
            )
    elif s_name in {"git.commit", "git.push", "coding.deploy", "files.delete", "files.trash", "auth.login_bound", "auth.enroll"}:
        auth_tier = _max_tier(auth_tier, "financial_destructive")
    elif s_name in {"auth.revoke"}:
        auth_tier = _max_tier(auth_tier, "reversible_local")
    elif s_name in {"auth.status", "auth.list", "files.find_duplicates"}:
        auth_tier = _normalize_tier(declared_tier) if _normalize_tier(declared_tier) == "readonly" else auth_tier
    elif s_name in {"files.zip", "files.unzip"}:
        auth_tier = _max_tier(auth_tier, "reversible_local")
    else:
        # Check audit.py strictly for known sensitive/destructive actions; never let unknown
        # registered skill suffixes (e.g. "system_status", "read_inbox") fail-escalate a readonly SkillSpec.
        hint_target = str(p.get("op") or p.get("target") or p.get("query") or "")
        from .audit import _SENSITIVE_ACTIONS

        base_act = s_name.split(".")[-1]
        if base_act in _SENSITIVE_ACTIONS or (
            base_act == "file_ops" and _audit_classify("file_ops", hint_target) == "sensitive"
        ):
            if auth_tier not in APPROVAL_REQUIRED_TIERS:
                auth_tier = "financial_destructive"
        elif declared_tier in {"readonly", "reversible_local"}:
            auth_tier = declared_tier
        else:
            audit_perm = _audit_classify(base_act, hint_target, readonly=False)
            if audit_perm == "sensitive":
                if auth_tier not in APPROVAL_REQUIRED_TIERS:
                    auth_tier = "financial_destructive"
            elif audit_perm == "reversible":
                auth_tier = _max_tier(auth_tier, "reversible_local")

    # Detect destructive arguments disguised inside generic skills (incl. text/target/goal/nested args).
    destr_parts = [
        s_name,
        str(p.get("op") or ""),
        str(p.get("command") or ""),
        str(p.get("text") or ""),
        str(p.get("target") or ""),
        str(p.get("goal") or ""),
        *_iter_param_strings(p.get("args")),
    ]
    if auth_tier not in {"financial_destructive"} and _FINANCIAL_OR_DESTR_RE.search(" ".join(destr_parts)):
        auth_tier = "financial_destructive"

    return PermissionDecision(
        tier=auth_tier,
        requires_approval=auth_tier in APPROVAL_REQUIRED_TIERS,
        blocked=False,
        reason=f"Authorized tier '{auth_tier}'.",
    )


def evaluate_credential_login_permission(
    binding: dict[str, Any] | None,
    *,
    auto_fill_enabled: bool = False,
    high_risk: bool = False,
) -> PermissionDecision:
    """Authorize credential auto-fill strictly using separate storage + remember consent.

    High-risk targets (banking, payments, password managers, 2FA/recovery) ALWAYS require
    fresh per-login confirmation even when auto_fill_enabled is True.
    """
    if not isinstance(binding, dict):
        return PermissionDecision("financial_destructive", True, False, "No credential binding found; fresh local prompt required.")
    if bool(binding.get("disabled")):
        return PermissionDecision("financial_destructive", True, True, "Credential binding permission is revoked or disabled.")
    if high_risk or str(binding.get("risk_tier") or "standard").lower() == "high_risk":
        return PermissionDecision("financial_destructive", True, False, "High-risk target always requires fresh confirmation.")
    if not auto_fill_enabled:
        return PermissionDecision("financial_destructive", True, False, "Global credential auto-fill is disabled.")
    if not bool(binding.get("vault_stored")):
        return PermissionDecision("financial_destructive", True, False, "Credential not stored in Windows vault; fresh local prompt required.")
    if not bool(binding.get("remember_authorized")):
        return PermissionDecision("financial_destructive", True, False, "Stored credential lacks remembered login permission; confirmation required.")
    return PermissionDecision("reversible_local", False, False, "Authorized by remembered binding permission.")
