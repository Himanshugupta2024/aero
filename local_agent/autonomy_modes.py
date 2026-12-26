"""Centralized Safety Modes & Autonomy Control System for Aero 3.0.

Single source of truth for execution autonomy modes (`safe`, `review`, `auto`, `turbo`),
5-class contextual risk mapping, mode-based policy matrix, resource-aware Turbo
concurrency, mode persistence (persistent default + session + temporary task scope),
and approval metadata enrichment.

Security invariants:
- Reuses `permission_policy.py` and `CentralPolicyEngine` (zero duplicate policy engines).
- Critical protections (credentials, OTP/CAPTCHA, sensitive windows, protected paths,
  secret redaction, central permission policy, hash-bound approval tokens, external
  send/publish/submit, payment/destructive operations, KillSwitch, MCP self-approval
  prevention) are PERMANENTLY enforced in every mode — even in Turbo or when optional
  extra confirmation prompts are turned OFF.
- Unknown or unclassified actions fail closed as CRITICAL + blocked.
- Never modifies `brain.json` or LLM provider/model settings.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from .atomic_config import atomic_write_json
from .brain import DEFAULT_HOME_DIR
from .permission_policy import (
    APPROVAL_REQUIRED_TIERS,
    PermissionDecision,
    classify_skill_permission,
)
from .redaction import redact_text

DEFAULT_MODE_CONFIG_PATH = DEFAULT_HOME_DIR / "autonomy_mode.json"


class AutonomyMode(str, Enum):
    SAFE = "safe"
    REVIEW = "review"
    AUTO = "auto"
    TURBO = "turbo"


class ActionRiskClass(str, Enum):
    READ_ONLY = "read_only"
    LOW_RISK = "low_risk"
    MEDIUM_RISK = "medium_risk"
    HIGH_RISK = "high_risk"
    CRITICAL = "critical"


MODE_ORDER: dict[str, int] = {
    AutonomyMode.SAFE.value: 0,
    AutonomyMode.REVIEW.value: 1,
    AutonomyMode.AUTO.value: 2,
    AutonomyMode.TURBO.value: 3,
}

VALID_AUTONOMY_MODES: tuple[str, ...] = ("safe", "review", "auto", "turbo")
DEFAULT_AUTONOMY_MODE: str = AutonomyMode.REVIEW.value

MODE_LABELS: dict[str, str] = {
    "safe": "Safe Mode",
    "review": "Request Review",
    "auto": "Auto Mode",
    "turbo": "Turbo Mode",
}

MODE_SHORT_LABELS: dict[str, str] = {
    "safe": "SAFE",
    "review": "REVIEW",
    "auto": "AUTO",
    "turbo": "TURBO",
}

# Permanently enforced security invariants that CANNOT be disabled in any mode.
MANDATORY_INVARIANTS: tuple[str, ...] = (
    "Credential and password protection",
    "OTP and CAPTCHA restrictions",
    "Sensitive-window capture restrictions",
    "Protected-path restrictions",
    "Secret redaction",
    "Central permission policy (CentralPolicyEngine)",
    "Hash-bound single-use approval tokens",
    "External send, publish, and submit approval",
    "Payment, purchase, and destructive-operation approval",
    "KillSwitch and emergency interruption (Esc x2)",
    "MCP external self-approval prevention",
)

# Action hints used strictly to separate reversible local UI navigation (LOW_RISK)
# from file/config/mission mutations (MEDIUM_RISK), destructive ops (HIGH_RISK),
# and irreversible external ops (CRITICAL). Unknown actions always fail closed.
_MEDIUM_RISK_PREFIXES = (
    "files.write",
    "files.edit",
    "files.create",
    "files.move",
    "files.rename",
    "files.copy",
    "files.mkdir",
    "files.zip",
    "files.unzip",
    "files.sort",
    "files.apply_sort",
    "office.edit",
    "office.write",
    "office.create",
    "coding.edit",
    "coding.write",
    "coding.apply",
    "docs.edit",
    "pdf.fill",
    "mission.update",
    "mission.edit",
    "config.set",
)
_HIGH_RISK_PREFIXES = (
    "files.delete",
    "files.trash",
    "files.remove",
    "git.commit",
    "git.push",
    "coding.deploy",
    "system.setting",
    "system.install",
    "script.run",
    "shell.run",
    "exec.script",
    "upload.",
)
_CRITICAL_PREFIXES = (
    "email.send",
    "gmail.send",
    "comms.send",
    "desktop.send_message",
    "social.publish",
    "social.post",
    "jobs.submit",
    "jobs.apply_submit",
    "payment.",
    "purchase.",
    "auth.enroll",
    "auth.login",
    "credential_enroll",
    "credential_login",
)
_READ_ONLY_VERBS = frozenset({
    "read",
    "research",
    "search",
    "find",
    "list",
    "status",
    "inspect",
    "observe",
    "wait_for",
    "scroll",
    "open_app",
    "open_url",
    "open_folder",
    "focus",
    "focus_app",
    "system_info",
    "screen_qa",
    "ide_inspect",
    "find_file",
    "answer",
    "credential_status",
    "credential_list",
})
_LOW_RISK_VERBS = frozenset({
    "click",
    "double_click",
    "right_click",
    "hover",
    "hotkey",
    "type",
    "type_text",
    "fill",
    "fill_field",
    "drag",
    "draft",
    "volume",
    "brightness",
    "media_key",
    "local_media_control",
    "move",
    "take_screenshot",
    "clipboard_ai",
    "credential_revoke",
})
_MEDIUM_RISK_VERBS = frozenset({
    "file_ops",
    "create_local_file",
    "edit_local_file",
    "write_file",
    "edit_file",
    "move_file",
    "rename_file",
    "copy_file",
    "mkdir",
    "zip",
    "unzip",
    "mission_update",
    "pref_change",
})
_HIGH_RISK_VERBS = frozenset({
    "delete",
    "trash",
    "remove",
    "close_app",
    "run_script",
    "shell_exec",
    "install_software",
    "system_settings",
    "deploy",
    "git_push",
    "git_commit",
    "upload_external",
})
_CRITICAL_VERBS = frozenset({
    "send",
    "send_message",
    "email_send",
    "gmail_send_draft",
    "paste_external",
    "publish",
    "submit",
    "job_submit",
    "purchase",
    "payment",
    "pay",
    "credential_enroll",
    "credential_login_once",
    "credential_login_remembered",
    "shutdown",
    "restart",
})


def normalize_mode(raw: str | AutonomyMode | None) -> str:
    """Validate and normalize mode name; raises ValueError on unknown modes."""
    if isinstance(raw, AutonomyMode):
        return raw.value
    s = str(raw or "").strip().lower()
    aliases = {
        "safe mode": "safe",
        "request review": "review",
        "request_review": "review",
        "review mode": "review",
        "auto mode": "auto",
        "turbo mode": "turbo",
    }
    norm = aliases.get(s, s)
    if norm not in VALID_AUTONOMY_MODES:
        raise ValueError(f"Unsupported autonomy mode '{raw}'. Choose: safe, review, auto, or turbo.")
    return norm


def is_less_restrictive(from_mode: str, to_mode: str) -> bool:
    """True when moving to a more autonomous (less restrictive) mode."""
    try:
        return MODE_ORDER[normalize_mode(to_mode)] > MODE_ORDER[normalize_mode(from_mode)]
    except ValueError:
        return False


def classify_action_risk(
    action_or_skill: str,
    params: dict[str, Any] | None = None,
    *,
    permission_tier: str = "",
    known: bool = True,
) -> tuple[ActionRiskClass, bool, bool, str]:
    """Map an action/skill + context onto the 5 fail-closed risk classes.

    Returns (risk_class, reversible, data_leaves_machine, reason).
    Unknown or unclassified actions fail closed as (CRITICAL, False, True, ...).
    """
    raw = (action_or_skill or "").strip().lower()
    p = params if isinstance(params, dict) else {}
    if not raw or not known:
        return (
            ActionRiskClass.CRITICAL,
            False,
            True,
            f"Unknown or unclassified action '{action_or_skill or '<empty>'}' fails closed as CRITICAL.",
        )

    base = raw.rsplit(".", 1)[-1]
    tier = (permission_tier or "").strip().lower()
    leaves = False
    if raw.startswith(_CRITICAL_PREFIXES) or base in _CRITICAL_VERBS or tier in {
        "external_comms",
        "public_publish",
        "job_submit",
    }:
        leaves = raw.startswith(("email.", "gmail.", "comms.", "social.", "jobs.", "upload.")) or base in {
            "send", "send_message", "email_send", "gmail_send_draft", "paste_external", "publish", "submit", "job_submit",
        }
        return (
            ActionRiskClass.CRITICAL,
            False,
            leaves,
            f"Action '{raw}' is CRITICAL (external/irreversible/account-sensitive).",
        )

    if raw.startswith(_HIGH_RISK_PREFIXES) or base in _HIGH_RISK_VERBS:
        leaves = raw.startswith(("upload.", "git.push", "coding.deploy")) or base in {"git_push", "upload_external", "deploy"}
        return (
            ActionRiskClass.HIGH_RISK,
            False,
            leaves,
            f"Action '{raw}' is HIGH_RISK (destructive, system-level, or external transmission).",
        )

    if tier == "financial_destructive":
        op = str(p.get("op") or "").strip().lower()
        if any(tok in f"{raw} {op}" for tok in ("pay", "purchase", "buy", "submit", "send", "publish", "enroll", "login", "shutdown", "restart")):
            return (ActionRiskClass.CRITICAL, False, "send" in raw or "submit" in raw or "publish" in raw, f"Tier financial_destructive on '{raw}' escalated to CRITICAL.")
        return (ActionRiskClass.HIGH_RISK, False, False, f"Tier financial_destructive on '{raw}' classified as HIGH_RISK.")

    if raw.startswith(_MEDIUM_RISK_PREFIXES) or base in _MEDIUM_RISK_VERBS:
        op = str(p.get("op") or "").strip().lower()
        if op in {"delete", "trash", "remove", "rm", "wipe"}:
            return (ActionRiskClass.HIGH_RISK, False, False, f"Destructive file op '{op}' classified as HIGH_RISK.")
        if op in {"list", "find", "search", "read", "stat", "inspect", "find_duplicates"}:
            return (ActionRiskClass.READ_ONLY, True, False, f"Read-only file op '{op}'.")
        return (ActionRiskClass.MEDIUM_RISK, True, False, f"Action '{raw}' modifies local files, preferences, or mission state.")

    if tier == "readonly" or base in _READ_ONLY_VERBS:
        return (ActionRiskClass.READ_ONLY, True, False, f"Action '{raw}' is read-only observation/navigation.")

    if raw == "mcp.call":
        # Dynamic MCP classification delegates strictly to permission_policy (fail-closed).
        dec = classify_skill_permission(raw, p, declared_tier=tier or "external_comms")
        if dec.blocked or dec.tier in APPROVAL_REQUIRED_TIERS:
            return (ActionRiskClass.CRITICAL, False, True, dec.reason)
        if dec.tier == "readonly":
            return (ActionRiskClass.READ_ONLY, True, False, dec.reason)
        return (ActionRiskClass.MEDIUM_RISK, True, False, dec.reason)

    if tier == "reversible_local" or base in _LOW_RISK_VERBS:
        return (ActionRiskClass.LOW_RISK, True, False, f"Action '{raw}' is low-risk reversible local operation.")

    # Fail closed for anything not explicitly classified above.
    return (
        ActionRiskClass.CRITICAL,
        False,
        True,
        f"Unclassified action '{raw}' fails closed as CRITICAL.",
    )


@dataclass(frozen=True, slots=True)
class ModePolicyDecision:
    decision: str  # "allow" | "approval_required" | "blocked"
    allowed: bool
    requires_approval: bool
    blocked: bool
    mode: str
    risk_class: ActionRiskClass
    reversible: bool
    data_leaves_machine: bool
    group_checkpoint: bool
    reason: str


def evaluate_mode_policy(
    *,
    mode: str | AutonomyMode,
    action_or_skill: str,
    params: dict[str, Any] | None = None,
    permission_tier: str = "",
    known: bool = True,
    target_app: str = "",
    sensitive_data: bool = False,
    approved: bool = False,
    killswitch_stopped: bool = False,
    extra_confirm_prompts: bool = True,
    budget_ok: bool = True,
    budget_reason: str = "",
    policy_decision: PermissionDecision | None = None,
) -> ModePolicyDecision:
    """Centralized mode-based policy decision matrix (single authoritative evaluation).

    Mandatory protections (KillSwitch, blocked policy decisions, sensitive data,
    HIGH_RISK, CRITICAL, unknown actions) can NEVER be relaxed by mode or optional
    confirmation toggles.
    """
    eff_mode = normalize_mode(mode)
    risk, reversible, leaves, risk_reason = classify_action_risk(
        action_or_skill,
        params,
        permission_tier=permission_tier or (policy_decision.tier if policy_decision else ""),
        known=known,
    )
    if sensitive_data and risk in {ActionRiskClass.READ_ONLY, ActionRiskClass.LOW_RISK, ActionRiskClass.MEDIUM_RISK}:
        risk = ActionRiskClass.HIGH_RISK
        leaves = True
        risk_reason = f"Sensitive data context escalated '{action_or_skill}' to HIGH_RISK."

    if killswitch_stopped and risk != ActionRiskClass.READ_ONLY:
        return ModePolicyDecision(
            decision="blocked",
            allowed=False,
            requires_approval=False,
            blocked=True,
            mode=eff_mode,
            risk_class=risk,
            reversible=reversible,
            data_leaves_machine=leaves,
            group_checkpoint=False,
            reason="Blocked: KillSwitch / emergency stop is active.",
        )

    if not budget_ok and risk != ActionRiskClass.READ_ONLY:
        return ModePolicyDecision(
            decision="blocked",
            allowed=False,
            requires_approval=False,
            blocked=True,
            mode=eff_mode,
            risk_class=risk,
            reversible=reversible,
            data_leaves_machine=leaves,
            group_checkpoint=False,
            reason=f"Blocked: execution budget exhausted ({redact_text(budget_reason or 'limit reached')[:120]}).",
        )

    if not known:
        return ModePolicyDecision(
            decision="blocked",
            allowed=False,
            requires_approval=True,
            blocked=True,
            mode=eff_mode,
            risk_class=ActionRiskClass.CRITICAL,
            reversible=False,
            data_leaves_machine=True,
            group_checkpoint=False,
            reason=risk_reason,
        )

    if policy_decision is not None and policy_decision.blocked:
        return ModePolicyDecision(
            decision="blocked",
            allowed=False,
            requires_approval=True,
            blocked=True,
            mode=eff_mode,
            risk_class=risk,
            reversible=False,
            data_leaves_machine=leaves,
            group_checkpoint=False,
            reason=policy_decision.reason,
        )

    # Mandatory approval floor: CRITICAL, HIGH_RISK, and policy-gated tiers ALWAYS need explicit approval
    # regardless of mode (including TURBO) and regardless of extra_confirm_prompts.
    must_approve = (
        risk in {ActionRiskClass.CRITICAL, ActionRiskClass.HIGH_RISK}
        or (policy_decision is not None and policy_decision.requires_approval)
    )
    if must_approve:
        if approved:
            return ModePolicyDecision(
                decision="allow",
                allowed=True,
                requires_approval=False,
                blocked=False,
                mode=eff_mode,
                risk_class=risk,
                reversible=reversible,
                data_leaves_machine=leaves,
                group_checkpoint=False,
                reason=f"Approved {risk.value} action '{action_or_skill}' in {MODE_LABELS[eff_mode]}.",
            )
        return ModePolicyDecision(
            decision="approval_required",
            allowed=False,
            requires_approval=True,
            blocked=False,
            mode=eff_mode,
            risk_class=risk,
            reversible=reversible,
            data_leaves_machine=leaves,
            group_checkpoint=False,
            reason=f"{MODE_LABELS[eff_mode]}: {risk.value} action '{action_or_skill}' requires mandatory human approval.",
        )

    # Mode matrix for READ_ONLY, LOW_RISK, MEDIUM_RISK:
    if eff_mode == AutonomyMode.SAFE.value:
        if risk == ActionRiskClass.READ_ONLY:
            return ModePolicyDecision("allow", True, False, False, eff_mode, risk, True, False, False, f"Safe Mode allows read-only '{action_or_skill}'.")
        if approved:
            return ModePolicyDecision("allow", True, False, False, eff_mode, risk, reversible, leaves, False, f"Safe Mode executing approved '{action_or_skill}'.")
        return ModePolicyDecision(
            "approval_required",
            False,
            True,
            False,
            eff_mode,
            risk,
            reversible,
            leaves,
            False,
            f"Safe Mode pauses before state-changing {risk.value} action '{action_or_skill}'.",
        )

    if eff_mode == AutonomyMode.REVIEW.value:
        if risk == ActionRiskClass.READ_ONLY:
            return ModePolicyDecision("allow", True, False, False, eff_mode, risk, True, False, False, f"Request Review allows read-only '{action_or_skill}'.")
        if risk == ActionRiskClass.LOW_RISK and reversible and not extra_confirm_prompts:
            return ModePolicyDecision("allow", True, False, False, eff_mode, risk, True, False, True, f"Request Review allows reversible low-risk '{action_or_skill}'.")
        if approved:
            return ModePolicyDecision("allow", True, False, False, eff_mode, risk, reversible, leaves, False, f"Request Review executing approved '{action_or_skill}'.")
        return ModePolicyDecision(
            "approval_required",
            False,
            True,
            False,
            eff_mode,
            risk,
            reversible,
            leaves,
            risk == ActionRiskClass.LOW_RISK,
            f"Request Review checkpoint before {risk.value} action '{action_or_skill}'.",
        )

    if eff_mode == AutonomyMode.AUTO.value:
        if risk in {ActionRiskClass.READ_ONLY, ActionRiskClass.LOW_RISK} and reversible:
            return ModePolicyDecision("allow", True, False, False, eff_mode, risk, True, False, False, f"Auto Mode allows reversible {risk.value} '{action_or_skill}'.")
        if approved:
            return ModePolicyDecision("allow", True, False, False, eff_mode, risk, reversible, leaves, False, f"Auto Mode executing approved '{action_or_skill}'.")
        return ModePolicyDecision(
            "approval_required",
            False,
            True,
            False,
            eff_mode,
            risk,
            reversible,
            leaves,
            False,
            f"Auto Mode requires approval before {risk.value} action '{action_or_skill}'.",
        )

    # TURBO mode: optimizes READ_ONLY and reversible LOW_RISK actions (never bypasses MEDIUM/HIGH/CRITICAL).
    if risk in {ActionRiskClass.READ_ONLY, ActionRiskClass.LOW_RISK} and reversible:
        return ModePolicyDecision("allow", True, False, False, eff_mode, risk, True, False, False, f"Turbo Mode fast-path allows reversible {risk.value} '{action_or_skill}'.")
    if approved:
        return ModePolicyDecision("allow", True, False, False, eff_mode, risk, reversible, leaves, False, f"Turbo Mode executing approved '{action_or_skill}'.")
    return ModePolicyDecision(
        "approval_required",
        False,
        True,
        False,
        eff_mode,
        risk,
        reversible,
        leaves,
        False,
        f"Turbo Mode preserves approval gate for {risk.value} action '{action_or_skill}'.",
    )


def compute_turbo_concurrency(
    pressure: dict[str, Any] | None = None,
    *,
    requested_workers: int = 3,
) -> dict[str, Any]:
    """Scale Turbo read-only parallelism strictly using ResourceManager pressure."""
    pr = pressure if isinstance(pressure, dict) else {}
    level = str(pr.get("level") or "normal").strip().lower()
    reasons = [str(r) for r in (pr.get("reasons") or [])[:4]]
    cap = max(1, min(4, int(requested_workers)))
    if level == "critical":
        return {
            "level": "critical",
            "max_readonly_workers": 1,
            "batch_enabled": False,
            "pause_heavy": True,
            "prefer_deterministic": True,
            "reason": ", ".join(reasons) or "critical_resource_pressure",
            "recovery_condition": "Free RAM/commit memory above critical thresholds (unload Ollama / close heavy apps) and reduce concurrent model processes.",
        }
    if level == "constrained":
        return {
            "level": "constrained",
            "max_readonly_workers": 1,
            "batch_enabled": False,
            "pause_heavy": False,
            "prefer_deterministic": True,
            "reason": ", ".join(reasons) or "constrained_resource_pressure",
            "recovery_condition": "Restore commit/RAM headroom (e.g. unload Ollama or run <=1 local model process) to re-enable parallel read-only batching.",
        }
    return {
        "level": "normal",
        "max_readonly_workers": cap,
        "batch_enabled": True,
        "pause_heavy": False,
        "prefer_deterministic": True,
        "reason": "resources_normal",
        "recovery_condition": "None — resources sufficient for parallel read-only batching.",
    }


def compute_approval_action_hash(action_payload: dict[str, Any]) -> str:
    """Deterministic SHA-256 digest binding approvals to exact action + params."""
    raw = json.dumps(action_payload or {}, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def enrich_approval_item(item: dict[str, Any]) -> dict[str, Any]:
    """Attach structured risk, target, egress, reversibility, and hash metadata to an approval row."""
    raw_json = str(item.get("action_json") or "{}")
    try:
        payload = json.loads(raw_json) if raw_json else {}
    except Exception:
        payload = {}
    if not isinstance(payload, dict):
        payload = {}
    kind = str(payload.get("kind") or payload.get("action") or payload.get("skill") or "").strip()
    target = str(payload.get("target") or item.get("app_context") or "").strip()
    params = payload.get("args") if isinstance(payload.get("args"), dict) else (payload.get("params") if isinstance(payload.get("params"), dict) else {})
    known = bool(kind)
    risk, reversible, leaves, reason = classify_action_risk(kind, params, known=known)
    now = time.time()
    exp = float(item.get("expires_at") or 0.0)
    expired = bool(exp > 0 and now >= exp)
    digest = compute_approval_action_hash(payload) if payload else ""
    safe_params = {
        str(k): redact_text(str(v), max_chars=80)
        for k, v in list(params.items())[:8]
        if not any(sk in str(k).lower() for sk in ("key", "token", "pass", "secret", "auth", "cookie", "otp", "bearer", "credential"))
    }
    return {
        **item,
        "kind": kind or "unknown",
        "target": redact_text(target, max_chars=80) or "desktop",
        "exact_operation": redact_text(f"{kind}({target})" if target else (kind or "unknown"), max_chars=120),
        "risk_class": risk.value,
        "reversible": bool(reversible),
        "data_leaves_machine": bool(leaves),
        "approval_reason": redact_text(str(item.get("summary") or reason), max_chars=180),
        "canonical_sha256": digest,
        "safe_params": safe_params,
        "expired": expired,
        "safe_batch_eligible": risk in {ActionRiskClass.READ_ONLY, ActionRiskClass.LOW_RISK} and bool(reversible) and not bool(leaves) and not expired,
    }


@dataclass
class AutonomyModeManager:
    """Thread-safe manager for persistent default, session, and temporary task autonomy modes."""

    config_path: Path = field(default_factory=lambda: DEFAULT_MODE_CONFIG_PATH)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _default_mode: str = field(default=DEFAULT_AUTONOMY_MODE, init=False)
    _session_mode: str | None = field(default=None, init=False)
    _task_mode: str | None = field(default=None, init=False)
    _extra_confirm_prompts: bool = field(default=True, init=False)
    _history: list[dict[str, Any]] = field(default_factory=list, init=False)
    _last_blocked: dict[str, Any] | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self._load_disk()

    def _load_disk(self) -> None:
        p = self.config_path
        if not p.is_file():
            return
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                dm = str(raw.get("default_mode") or DEFAULT_AUTONOMY_MODE).strip().lower()
                if dm in VALID_AUTONOMY_MODES:
                    self._default_mode = dm
                if isinstance(raw.get("extra_confirm_prompts"), bool):
                    self._extra_confirm_prompts = raw["extra_confirm_prompts"]
                hist = raw.get("history")
                if isinstance(hist, list):
                    self._history = [h for h in hist[-30:] if isinstance(h, dict)]
        except Exception:
            # Fail safely back to DEFAULT_AUTONOMY_MODE ('review').
            self._default_mode = DEFAULT_AUTONOMY_MODE
            self._extra_confirm_prompts = True

    def _save_disk_locked(self) -> tuple[bool, str]:
        payload = {
            "default_mode": self._default_mode,
            "extra_confirm_prompts": bool(self._extra_confirm_prompts),
            "history": self._history[-30:],
        }
        return atomic_write_json(
            self.config_path,
            payload,
            validator=lambda d: (isinstance(d, dict) and d.get("default_mode") in VALID_AUTONOMY_MODES, "Invalid autonomy mode config."),
            keep_backup=True,
        )

    @property
    def effective_mode(self) -> str:
        with self._lock:
            return self._task_mode or self._session_mode or self._default_mode

    @property
    def extra_confirm_prompts(self) -> bool:
        with self._lock:
            return bool(self._extra_confirm_prompts)

    def reload_from_disk(self) -> None:
        with self._lock:
            self._load_disk()

    def set_mode(
        self,
        mode: str | AutonomyMode,
        *,
        scope: str = "session",  # "task" | "session" | "default"
        actor: str = "user",
        reason: str = "",
        confirm_relaxed: bool = True,
    ) -> dict[str, Any]:
        target = normalize_mode(mode)
        sc = (scope or "session").strip().lower()
        if sc not in {"task", "session", "default"}:
            raise ValueError(f"Invalid scope '{scope}' (choose task, session, or default).")
        cur = self.effective_mode
        relaxing = is_less_restrictive(cur, target)
        if relaxing and not confirm_relaxed:
            return {
                "ok": False,
                "needs_confirmation": True,
                "from_mode": cur,
                "to_mode": target,
                "scope": sc,
                "message": f"Confirm switching from {MODE_LABELS[cur]} to less restrictive {MODE_LABELS[target]}.",
            }
        entry = {
            "ts": round(time.time(), 1),
            "from": cur,
            "to": target,
            "scope": sc,
            "actor": redact_text(actor, max_chars=32),
            "reason": redact_text(reason, max_chars=120),
        }
        with self._lock:
            if sc == "task":
                self._task_mode = target
            elif sc == "session":
                self._session_mode = target
            else:
                self._default_mode = target
                self._session_mode = target
            self._history.append(entry)
            self._history = self._history[-30:]
            if sc == "default":
                ok_w, err_w = self._save_disk_locked()
                if not ok_w:
                    return {"ok": False, "error": f"Failed to persist default mode: {err_w}"}
        return {
            "ok": True,
            "needs_confirmation": False,
            "mode": target,
            "scope": sc,
            "from_mode": cur,
            "effective_mode": self.effective_mode,
            "message": f"Switched to {MODE_LABELS[target]} ({sc}). Mandatory safety invariants stay ON.",
        }

    def clear_task_mode(self) -> None:
        with self._lock:
            self._task_mode = None

    def set_extra_confirm_prompts(self, enabled: bool, *, actor: str = "user") -> dict[str, Any]:
        """Toggle OPTIONAL extra low-risk confirmation prompts (mandatory security never changes)."""
        with self._lock:
            self._extra_confirm_prompts = bool(enabled)
            self._history.append({
                "ts": round(time.time(), 1),
                "from": self._task_mode or self._session_mode or self._default_mode,
                "to": f"extra_confirm={'on' if enabled else 'off'}",
                "scope": "guardrails",
                "actor": redact_text(actor, max_chars=32),
                "reason": "optional_prompts_only",
            })
            self._history = self._history[-30:]
            ok_w, err_w = self._save_disk_locked()
            if not ok_w:
                return {"ok": False, "error": err_w}
        return {
            "ok": True,
            "extra_confirm_prompts": bool(enabled),
            "mandatory_invariants_enforced": True,
            "message": (
                "Optional extra confirmations turned ON."
                if enabled
                else "Optional extra confirmations turned OFF. Mandatory security protections remain permanently ON."
            ),
        }

    def record_blocked(self, action: str, risk_class: str, reason: str, *, mode: str = "") -> None:
        with self._lock:
            self._last_blocked = {
                "ts": round(time.time(), 1),
                "action": redact_text(action, max_chars=80),
                "risk_class": str(risk_class or "critical"),
                "mode": mode or self._task_mode or self._session_mode or self._default_mode,
                "reason": redact_text(reason, max_chars=180),
            }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            eff = self._task_mode or self._session_mode or self._default_mode
            return {
                "effective_mode": eff,
                "effective_label": MODE_LABELS[eff],
                "effective_short": MODE_SHORT_LABELS[eff],
                "default_mode": self._default_mode,
                "session_mode": self._session_mode or self._default_mode,
                "task_mode": self._task_mode,
                "extra_confirm_prompts": bool(self._extra_confirm_prompts),
                "guardrails_locked": True,
                "mandatory_invariants": list(MANDATORY_INVARIANTS),
                "history": list(reversed(self._history[-15:])),
                "last_blocked": dict(self._last_blocked) if self._last_blocked else None,
            }


_DEFAULT_MANAGER: AutonomyModeManager | None = None
_DEFAULT_MANAGER_LOCK = threading.Lock()


def get_mode_manager(config_path: Path | None = None) -> AutonomyModeManager:
    global _DEFAULT_MANAGER
    if config_path is not None:
        return AutonomyModeManager(config_path=config_path)
    with _DEFAULT_MANAGER_LOCK:
        if _DEFAULT_MANAGER is None:
            _DEFAULT_MANAGER = AutonomyModeManager()
        return _DEFAULT_MANAGER


def reset_default_mode_manager() -> None:
    """Reset singleton cache (for isolated tests)."""
    global _DEFAULT_MANAGER
    with _DEFAULT_MANAGER_LOCK:
        _DEFAULT_MANAGER = None
