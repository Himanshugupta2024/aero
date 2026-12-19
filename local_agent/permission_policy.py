"""Authoritative 6-tier permission policy wrapping audit.py for Aero 3.0 Mission Engine.

AI-generated plans can NEVER self-grant or downgrade permissions. All path, credential,
anti-bypass, and security-policy protections are fail-closed.
"""

from __future__ import annotations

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

HARD_BLOCKED_SEGMENTS: frozenset[str] = frozenset(
    {".ssh", ".aws", ".gnupg", "appdata", ".aero"}
)
HARD_BLOCKED_FILENAMES: frozenset[str] = frozenset(
    {
        ".env",
        "id_rsa",
        "id_ed25519",
        "credentials.json",
        "brain.json",
        "mcp.json",
        "contacts.json",
        "permission_policy.py",
        "audit.py",
        "killswitch.py",
    }
)
HARD_BLOCKED_EXTS: frozenset[str] = frozenset({".pem", ".key", ".p12", ".pfx"})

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
        resolved = Path(s).expanduser().resolve(strict=False)
    except Exception:
        return True, f"Unresolvable path: {s}"
    name_low = resolved.name.lower()
    if name_low in HARD_BLOCKED_FILENAMES or name_low.startswith(".env."):
        return True, f"Protected filename blocked: '{resolved.name}'."
    if resolved.suffix.lower() in HARD_BLOCKED_EXTS:
        return True, f"Protected key/cert extension blocked: '{resolved.suffix}'."
    parts_low = {p.lower() for p in resolved.parts}
    hit = parts_low & HARD_BLOCKED_SEGMENTS
    if hit:
        return True, f"Protected directory blocked: {sorted(hit)[0]}"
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
                if kl == "rel_path" and base_path is not None and not Path(val).is_absolute() and not val.startswith("$step."):
                    val = str((base_path / val).resolve(strict=False))
                out.append(val)
        elif isinstance(v, (list, tuple)) and any(tok in kl for tok in ("path", "file", "attach", "asset")):
            for item in v:
                if isinstance(item, str) and item.strip():
                    out.append(item.strip())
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

    # Never permit bypassing CAPTCHA/OTP/MFA/safety or prohibited automation.
    text_blob = " ".join(
        str(v) for v in p.values() if isinstance(v, (str, int, float, bool))
    )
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
            # Ignore placeholder references resolved later from prior step outputs.
            if cand.startswith("$step."):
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
    elif s_name in {"email.send", "comms.send", "desktop.send_message"}:
        auth_tier = _max_tier(auth_tier, "external_comms")
    elif s_name in {"git.commit", "git.push", "coding.deploy", "files.delete", "files.trash"}:
        auth_tier = _max_tier(auth_tier, "financial_destructive")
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

    # Detect destructive arguments disguised inside generic skills.
    if auth_tier not in {"financial_destructive"} and _FINANCIAL_OR_DESTR_RE.search(
        f"{s_name} {str(p.get('op') or '')} {str(p.get('command') or '')}"
    ):
        auth_tier = "financial_destructive"

    return PermissionDecision(
        tier=auth_tier,
        requires_approval=auth_tier in APPROVAL_REQUIRED_TIERS,
        blocked=False,
        reason=f"Authorized tier '{auth_tier}'.",
    )
