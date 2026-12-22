"""Event triggers, fail-closed standing_policy.json, scheduler runner, and tray auto-start helper.

Safety invariants:
- `standing_policy.json` defaults fail-closed (`enabled=False`, `rules=[]`).
- Standing policies are strictly capped at `readonly` and `reversible_local`; rules requesting
  `external_comms`, `public_publish`, `job_submit`, or `financial_destructive` are rejected.
- File triggers skip `is_protected_path()`, secret filenames, and temp download extensions.
- Neither `FileTriggerWatcher` nor `TriggerScheduler` executes unapproved high-tier skills.
- Tray auto-start never modifies Windows Startup unless `install_tray_autostart(..., apply=True)`.
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
import sys
import threading
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from .atomic_config import atomic_write_json
from .audit import scrub_audit_detail
from .brain import DEFAULT_HOME_DIR
from .permission_policy import (
    APPROVAL_REQUIRED_TIERS,
    HARD_BLOCKED_EXTS,
    HARD_BLOCKED_FILENAMES,
    classify_skill_permission,
    is_protected_path,
)

ALLOWED_STANDING_TIERS: tuple[str, ...] = ("readonly", "reversible_local")
_TIER_RANK: dict[str, int] = {"readonly": 0, "reversible_local": 1}

TEMP_EXTENSIONS: frozenset[str] = frozenset({
    ".tmp",
    ".crdownload",
    ".part",
    ".partial",
    ".swp",
    ".download",
})
EXTRA_SECRET_FILENAMES: frozenset[str] = frozenset({
    "secrets.json",
    "token.json",
    "google_token.json",
    "google_credentials.json",
    "cookies.sqlite",
    ".netrc",
    "id_dsa",
    "id_ecdsa",
})
EXTRA_SECRET_EXTS: frozenset[str] = frozenset({".kdbx", ".jks", ".keystore", ".ovpn"})

_RULE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_HHMM_RE = re.compile(r"^(\d{1,2}):(\d{2})$")


def _default_aero_home() -> Path:
    env_home = (os.environ.get("AERO_HOME") or "").strip()
    return Path(env_home) if env_home else DEFAULT_HOME_DIR


def standing_policy_path(path: Path | str | None = None) -> Path:
    return Path(path) if path is not None else (_default_aero_home() / "standing_policy.json")


def trigger_state_path(path: Path | str | None = None) -> Path:
    return Path(path) if path is not None else (_default_aero_home() / "trigger_state.json")


def default_standing_policy() -> dict[str, Any]:
    return {"version": 1, "enabled": False, "rules": []}


def _is_secret_filename(raw_path: str | Path) -> tuple[bool, str]:
    p = Path(str(raw_path or ""))
    name_low = p.name.lower()
    if name_low in HARD_BLOCKED_FILENAMES or name_low in EXTRA_SECRET_FILENAMES or name_low.startswith(".env."):
        return True, f"Secret filename skipped: '{scrub_audit_detail(p.name, max_chars=80)}'."
    suf = p.suffix.lower()
    if suf in HARD_BLOCKED_EXTS or suf in EXTRA_SECRET_EXTS:
        return True, f"Secret extension skipped: '{scrub_audit_detail(suf, max_chars=24)}'."
    return False, ""


def _parse_ts(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        val = float(value)
        return val if val >= 0 else None
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        try:
            iso = s[:-1] + "+00:00" if s.endswith("Z") else s
            return datetime.fromisoformat(iso).timestamp()
        except ValueError:
            return None
    return None


def _normalize_str_list(raw: Any, *, max_items: int = 32) -> list[str]:
    if raw is None:
        return []
    if not isinstance(raw, (list, tuple)):
        return []
    out: list[str] = []
    for item in raw:
        s = str(item or "").strip()
        if s:
            out.append(s)
        if len(out) >= max_items:
            break
    return out


def _validate_rule(raw: Any, *, now_ts: float) -> tuple[dict[str, Any] | None, str]:
    if not isinstance(raw, dict):
        return None, "Rule must be a JSON object."
    rid = str(raw.get("id") or "").strip()
    if not _RULE_ID_RE.match(rid):
        return None, f"Invalid rule id '{scrub_audit_detail(rid, max_chars=64)}'."

    max_tier = str(raw.get("max_tier") or "").strip().lower()
    if max_tier in APPROVAL_REQUIRED_TIERS or max_tier not in ALLOWED_STANDING_TIERS:
        return (
            None,
            f"Rule '{rid}' rejected: max_tier '{max_tier or 'empty'}' exceeds allowed cap ({', '.join(ALLOWED_STANDING_TIERS)}).",
        )

    scope_raw = raw.get("scope")
    if not isinstance(scope_raw, dict):
        return None, f"Rule '{rid}' rejected: scope must be an object with skills and/or folders."
    skills = _normalize_str_list(scope_raw.get("skills"))
    folders = _normalize_str_list(scope_raw.get("folders"))
    if not skills and not folders:
        return None, f"Rule '{rid}' rejected: empty scope (must specify skills and/or folders)."

    rl_raw = raw.get("rate_limit_per_hour", 10)
    if isinstance(rl_raw, bool) or not isinstance(rl_raw, int) or rl_raw < 1 or rl_raw > 3600:
        return None, f"Rule '{rid}' rejected: rate_limit_per_hour must be an integer 1..3600."

    expires_at: float | None = None
    if raw.get("expires_at") is not None:
        expires_at = _parse_ts(raw.get("expires_at"))
        if expires_at is None:
            return None, f"Rule '{rid}' rejected: invalid expires_at."

    ttl_s: float | None = None
    if raw.get("ttl_s") is not None:
        t_raw = raw.get("ttl_s")
        if isinstance(t_raw, bool) or not isinstance(t_raw, (int, float)) or float(t_raw) <= 0:
            return None, f"Rule '{rid}' rejected: ttl_s must be a positive number."
        ttl_s = float(t_raw)
        created_ts = _parse_ts(raw.get("created_at"))
        if created_ts is not None:
            ttl_exp = created_ts + ttl_s
            expires_at = ttl_exp if expires_at is None else min(expires_at, ttl_exp)
        elif expires_at is None:
            return None, f"Rule '{rid}' rejected: ttl_s requires created_at or expires_at."

    if expires_at is not None and now_ts > expires_at:
        return None, f"Rule '{rid}' rejected: expired."

    enabled = raw.get("enabled") is True
    norm: dict[str, Any] = {
        "id": rid,
        "enabled": enabled,
        "max_tier": max_tier,
        "scope": {"skills": skills, "folders": folders},
        "rate_limit_per_hour": rl_raw,
    }
    if expires_at is not None:
        norm["expires_at"] = expires_at
    if ttl_s is not None:
        norm["ttl_s"] = ttl_s
    if raw.get("created_at") is not None:
        c_ts = _parse_ts(raw.get("created_at"))
        if c_ts is not None:
            norm["created_at"] = c_ts
    return norm, ""


def validate_standing_policy(
    payload: Any,
    *,
    now_ts: float | None = None,
) -> tuple[bool, str, dict[str, Any]]:
    """Validate standing policy fail-closed; rejects high-tier escalation, empty scopes, and expired rules."""
    now = time.time() if now_ts is None else float(now_ts)
    if not isinstance(payload, dict):
        return False, "standing_policy.json must be a JSON object.", default_standing_policy()
    enabled = payload.get("enabled") is True
    raw_rules = payload.get("rules", [])
    if not isinstance(raw_rules, list):
        return False, "standing_policy.json 'rules' must be a list.", default_standing_policy()

    valid_rules: list[dict[str, Any]] = []
    rejected: list[str] = []
    seen_ids: set[str] = set()
    for item in raw_rules:
        norm, err = _validate_rule(item, now_ts=now)
        if err:
            rejected.append(err)
            continue
        assert norm is not None
        if norm["id"] in seen_ids:
            rejected.append(f"Duplicate rule id '{norm['id']}'.")
            continue
        seen_ids.add(norm["id"])
        valid_rules.append(norm)

    normalized = {
        "version": 1,
        "enabled": enabled,
        "rules": valid_rules,
        "rejected_rules": rejected,
    }
    if rejected:
        return False, "; ".join(rejected), normalized
    return True, "ok", normalized


def load_standing_policy(
    path: Path | str | None = None,
    *,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Load standing_policy.json fail-closed (missing/corrupt => enabled=False, rules=[])."""
    target = standing_policy_path(path)
    if not target.is_file():
        return {
            **default_standing_policy(),
            "rejected_rules": [],
            "errors": [],
            "exists": False,
            "source_path": str(target),
        }
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except Exception as exc:
        return {
            **default_standing_policy(),
            "rejected_rules": [],
            "errors": [f"Invalid standing_policy.json: {type(exc).__name__}"],
            "exists": True,
            "source_path": str(target),
        }
    ok, msg, norm = validate_standing_policy(raw, now_ts=now_ts)
    norm["errors"] = [] if ok else [msg]
    norm["exists"] = True
    norm["source_path"] = str(target)
    return norm


def save_standing_policy(
    policy: dict[str, Any],
    path: Path | str | None = None,
    *,
    now_ts: float | None = None,
) -> tuple[bool, str]:
    """Validate strictly and write standing_policy.json atomically (refuses invalid/high-tier rules)."""
    ok, msg, norm = validate_standing_policy(policy, now_ts=now_ts)
    if not ok:
        return False, msg
    to_write = {
        "version": 1,
        "enabled": bool(norm["enabled"]),
        "rules": norm["rules"],
    }
    target = standing_policy_path(path)
    return atomic_write_json(target, to_write, keep_backup=True)


def _path_in_folders(target_path: str | Path, folders: list[str]) -> bool:
    if not target_path or not folders:
        return False
    try:
        resolved_target = Path(os.path.normcase(str(Path(target_path).expanduser().resolve(strict=False))))
    except Exception:
        return False
    for folder in folders:
        try:
            base = Path(os.path.normcase(str(Path(folder).expanduser().resolve(strict=False))))
            resolved_target.relative_to(base)
            return True
        except Exception:
            continue
    return False


def _recent_count(recent_timestamps: Any, rule_id: str, now: float) -> int:
    if recent_timestamps is None:
        return 0
    window_start = now - 3600.0
    if isinstance(recent_timestamps, dict):
        seq = recent_timestamps.get(rule_id) or []
    elif isinstance(recent_timestamps, (list, tuple)):
        seq = recent_timestamps
    else:
        return 0
    return sum(1 for ts in seq if isinstance(ts, (int, float)) and float(ts) >= window_start)


def evaluate_standing_policy(
    policy: dict[str, Any] | None,
    *,
    skill: str,
    tier: str,
    target_path: str | Path = "",
    now_ts: float | None = None,
    recent_timestamps: Any = None,
) -> dict[str, Any]:
    """Decide fail-closed whether a standing policy rule permits a low-tier trigger without fresh approval."""
    now = time.time() if now_ts is None else float(now_ts)
    skill_norm = str(skill or "").strip().lower()
    tier_norm = str(tier or "").strip().lower()
    tgt_str = str(target_path or "").strip()

    if tier_norm in APPROVAL_REQUIRED_TIERS or tier_norm not in ALLOWED_STANDING_TIERS:
        return {
            "allowed": False,
            "require_approval": True,
            "rule_id": "",
            "tier": tier_norm or "financial_destructive",
            "rate_remaining": None,
            "reason": f"Tier '{tier_norm}' cannot be auto-approved by standing policy.",
        }

    # Authoritative check prevents callers from spoofing a high-tier skill as readonly.
    perm_params = {"path": tgt_str} if tgt_str else {}
    auth = classify_skill_permission(skill_norm, perm_params, declared_tier=tier_norm)
    if auth.blocked:
        return {
            "allowed": False,
            "require_approval": True,
            "rule_id": "",
            "tier": auth.tier,
            "rate_remaining": None,
            "reason": auth.reason,
        }
    if auth.tier in APPROVAL_REQUIRED_TIERS or auth.tier not in ALLOWED_STANDING_TIERS:
        return {
            "allowed": False,
            "require_approval": True,
            "rule_id": "",
            "tier": auth.tier,
            "rate_remaining": None,
            "reason": f"Authoritative tier '{auth.tier}' requires explicit approval.",
        }

    if tgt_str:
        sec, sec_why = _is_secret_filename(tgt_str)
        if sec:
            return {
                "allowed": False,
                "require_approval": True,
                "rule_id": "",
                "tier": auth.tier,
                "rate_remaining": None,
                "reason": scrub_audit_detail(sec_why, max_chars=160),
            }
        prot, prot_why = is_protected_path(tgt_str)
        if prot:
            return {
                "allowed": False,
                "require_approval": True,
                "rule_id": "",
                "tier": auth.tier,
                "rate_remaining": None,
                "reason": prot_why,
            }

    if not isinstance(policy, dict) or policy.get("enabled") is not True:
        return {
            "allowed": False,
            "require_approval": True,
            "rule_id": "",
            "tier": auth.tier,
            "rate_remaining": None,
            "reason": "Standing policy is disabled (fail-closed).",
        }

    for raw_rule in policy.get("rules") or []:
        norm, err = _validate_rule(raw_rule, now_ts=now)
        if err or norm is None or norm["enabled"] is not True:
            continue
        if _TIER_RANK[auth.tier] > _TIER_RANK[norm["max_tier"]]:
            continue
        scope = norm["scope"]
        skill_pats: list[str] = scope["skills"]
        folder_pats: list[str] = scope["folders"]
        if skill_pats and not any(fnmatch.fnmatchcase(skill_norm, pat.lower()) for pat in skill_pats):
            continue
        if folder_pats and not _path_in_folders(tgt_str, folder_pats):
            continue

        used = _recent_count(recent_timestamps, norm["id"], now)
        limit = int(norm["rate_limit_per_hour"])
        if used >= limit:
            return {
                "allowed": False,
                "require_approval": True,
                "rule_id": norm["id"],
                "tier": auth.tier,
                "rate_remaining": 0,
                "reason": f"Standing rule '{norm['id']}' rate limit exceeded ({used}/{limit} in last hour).",
            }
        return {
            "allowed": True,
            "require_approval": False,
            "rule_id": norm["id"],
            "tier": auth.tier,
            "rate_remaining": limit - used - 1,
            "reason": f"Matched standing rule '{norm['id']}' (max_tier={norm['max_tier']}).",
        }

    return {
        "allowed": False,
        "require_approval": True,
        "rule_id": "",
        "tier": auth.tier,
        "rate_remaining": None,
        "reason": "No active standing policy rule matches this skill/scope.",
    }


def probe_watchdog() -> bool:
    """Return True if optional `watchdog` package is importable."""
    try:
        import watchdog  # noqa: F401
        return True
    except Exception:
        return False


def should_ignore_file_event(path: str | Path) -> tuple[bool, str]:
    """Skip temp extensions, secret filenames, and protected paths before matching trigger rules."""
    raw = str(path or "").strip()
    if not raw or "\x00" in raw:
        return True, "empty_or_invalid"
    p = Path(raw)
    if p.suffix.lower() in TEMP_EXTENSIONS:
        return True, "temp_extension"
    sec, _why = _is_secret_filename(p)
    if sec:
        return True, "secret_file"
    prot, _pwhy = is_protected_path(p)
    if prot:
        return True, "protected_path"
    return False, ""


class FileTriggerWatcher:
    """Debounced file-event trigger mapper with optional watchdog backend and polling fallback."""

    def __init__(
        self,
        watch_dir: Path | str,
        rules: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
        *,
        policy: dict[str, Any] | None = None,
        debounce_s: float = 0.5,
        poll_interval_s: float = 1.0,
        use_watchdog: bool = True,
        allow_polling_fallback: bool = True,
        on_mission: Callable[[dict[str, Any]], Any] | None = None,
    ) -> None:
        self.watch_dir = Path(watch_dir)
        self.rules = [dict(r) for r in rules if isinstance(r, dict)]
        self.policy = policy if isinstance(policy, dict) else default_standing_policy()
        self.debounce_s = max(0.0, float(debounce_s))
        self.poll_interval_s = max(0.05, float(poll_interval_s))
        self.on_mission = on_mission
        self._lock = threading.Lock()
        self._pending: dict[str, tuple[str, Path, float]] = {}
        self._snapshot: dict[str, tuple[int, int]] = {}
        self._recent_hits: dict[str, list[float]] = {}
        self._observer: Any = None
        self._stop_event = threading.Event()
        self._poll_thread: threading.Thread | None = None
        self.last_error = ""

        if use_watchdog and probe_watchdog():
            self.backend = "watchdog"
        elif allow_polling_fallback:
            self.backend = "polling"
        else:
            self.backend = "unavailable"
            self.last_error = "watchdog is not installed and polling fallback is disabled."

    def status(self) -> dict[str, Any]:
        running = bool(
            (self._observer is not None and getattr(self._observer, "is_alive", lambda: False)())
            or (self._poll_thread is not None and self._poll_thread.is_alive())
        )
        return {
            "backend": self.backend,
            "watchdog_available": probe_watchdog(),
            "watch_dir": str(self.watch_dir),
            "running": running,
            "rules_count": len(self.rules),
            "pending_events": len(self._pending),
            "last_error": self.last_error,
        }

    def _build_payloads(self, event_type: str, file_path: Path, now: float) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        name = file_path.name
        ev_low = event_type.strip().lower()
        for rule in self.rules:
            if rule.get("enabled", True) is not True:
                continue
            allowed_evs = [str(e).strip().lower() for e in (rule.get("event_types") or ["created", "modified"])]
            if ev_low not in allowed_evs:
                continue
            patterns = [str(pt).strip() for pt in (rule.get("patterns") or ["*"]) if str(pt).strip()]
            if not any(fnmatch.fnmatchcase(name.lower(), pt.lower()) for pt in patterns):
                continue
            skill = str(rule.get("skill") or "").strip().lower()
            tier = str(rule.get("tier") or "financial_destructive").strip().lower()
            decision = evaluate_standing_policy(
                self.policy,
                skill=skill,
                tier=tier,
                target_path=file_path,
                now_ts=now,
                recent_timestamps=self._recent_hits,
            )
            if decision["allowed"] and decision["rule_id"]:
                hits = self._recent_hits.setdefault(decision["rule_id"], [])
                hits[:] = [t for t in hits if t >= now - 3600.0]
                hits.append(now)

            tmpl = str(rule.get("goal_template") or "Handle {event_type} file {name}")
            goal = scrub_audit_detail(
                tmpl.format(name=name, path=str(file_path), event_type=ev_low),
                max_chars=240,
            )
            payload = {
                "trigger_type": "file_event",
                "rule_id": str(rule.get("id") or ""),
                "event_type": ev_low,
                "path": str(file_path),
                "skill": skill,
                "tier": decision["tier"],
                "goal": goal,
                "auto_approved": bool(decision["allowed"]),
                "require_approval": bool(decision["require_approval"]),
                "policy_rule_id": decision["rule_id"],
                "policy_reason": decision["reason"],
                "status": "ready" if decision["allowed"] else "awaiting_approval",
                "ts": now,
            }
            out.append(payload)
            if self.on_mission is not None and decision["allowed"]:
                self.on_mission(payload)
        return out

    def handle_event(self, event_type: str, file_path: str | Path, *, now_ts: float | None = None) -> dict[str, Any]:
        """Validate, filter, and debounce a single file event; emits immediately only if debounce_s == 0."""
        now = time.time() if now_ts is None else float(now_ts)
        p = Path(str(file_path or ""))
        ignored, why = should_ignore_file_event(p)
        if ignored:
            return {"accepted": False, "emitted": False, "reason": why, "payloads": []}
        try:
            key = str(p.expanduser().resolve(strict=False)).lower()
        except Exception:
            return {"accepted": False, "emitted": False, "reason": "unresolvable_path", "payloads": []}
        if self.debounce_s <= 0.0:
            payloads = self._build_payloads(event_type, p, now)
            return {"accepted": True, "emitted": bool(payloads), "reason": "emitted", "payloads": payloads}
        with self._lock:
            already_pending = key in self._pending
            self._pending[key] = (str(event_type).strip().lower(), p, now)
        return {
            "accepted": True,
            "emitted": False,
            "reason": "debounced" if already_pending else "queued",
            "payloads": [],
        }

    def flush_pending(self, *, now_ts: float | None = None) -> list[dict[str, Any]]:
        """Emit queued events that have remained quiet for at least `debounce_s` seconds."""
        now = time.time() if now_ts is None else float(now_ts)
        ready: list[tuple[str, Path]] = []
        with self._lock:
            for key, (ev_type, path_obj, last_ts) in list(self._pending.items()):
                if (now - last_ts) >= self.debounce_s:
                    ready.append((ev_type, path_obj))
                    self._pending.pop(key, None)
        emitted: list[dict[str, Any]] = []
        for ev_type, path_obj in ready:
            emitted.extend(self._build_payloads(ev_type, path_obj, now))
        return emitted

    def poll_once(self, *, now_ts: float | None = None) -> list[dict[str, Any]]:
        """Scan `watch_dir` once for created/modified files, enqueue filtered events, and flush debounced."""
        now = time.time() if now_ts is None else float(now_ts)
        if not self.watch_dir.is_dir():
            self.last_error = f"Watch directory does not exist: {self.watch_dir}"
            return []
        seen_now: dict[str, tuple[int, int]] = {}
        try:
            entries = sorted(self.watch_dir.iterdir(), key=lambda x: x.name)
        except OSError as exc:
            self.last_error = f"Watch scan failed: {type(exc).__name__}"
            return []

        for entry in entries:
            if not entry.is_file():
                continue
            ignored, _why = should_ignore_file_event(entry)
            if ignored:
                continue
            try:
                st = entry.stat()
            except OSError:
                continue
            key = str(entry.resolve(strict=False)).lower()
            sig = (int(st.st_size), int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9))))
            seen_now[key] = sig
            prev = self._snapshot.get(key)
            if prev is None:
                self.handle_event("created", entry, now_ts=now)
            elif prev != sig:
                self.handle_event("modified", entry, now_ts=now)
        self._snapshot = seen_now
        return self.flush_pending(now_ts=now)

    def start(self) -> dict[str, Any]:
        """Start background watching using watchdog when available, or polling fallback."""
        if self.backend == "unavailable":
            return {"ok": False, "backend": self.backend, "error": self.last_error}
        if not self.watch_dir.is_dir():
            self.last_error = f"Watch directory does not exist: {self.watch_dir}"
            return {"ok": False, "backend": self.backend, "error": self.last_error}

        if self.backend == "watchdog":
            try:
                from watchdog.events import FileSystemEventHandler
                from watchdog.observers import Observer

                watcher_ref = self

                class _Handler(FileSystemEventHandler):
                    def on_created(self, event: Any) -> None:
                        if not getattr(event, "is_directory", False):
                            watcher_ref.handle_event("created", event.src_path)

                    def on_modified(self, event: Any) -> None:
                        if not getattr(event, "is_directory", False):
                            watcher_ref.handle_event("modified", event.src_path)

                obs = Observer()
                obs.schedule(_Handler(), str(self.watch_dir), recursive=False)
                obs.start()
                self._observer = obs
                return {"ok": True, "backend": "watchdog", "watch_dir": str(self.watch_dir)}
            except Exception as exc:
                self.last_error = f"watchdog start failed: {type(exc).__name__}"
                self.backend = "polling"

        self._stop_event.clear()

        def _loop() -> None:
            while not self._stop_event.is_set():
                self.poll_once()
                self._stop_event.wait(self.poll_interval_s)

        t = threading.Thread(target=_loop, name="aero-file-trigger", daemon=True)
        t.start()
        self._poll_thread = t
        return {"ok": True, "backend": "polling", "watch_dir": str(self.watch_dir)}

    def stop(self, timeout_s: float = 2.0) -> None:
        self._stop_event.set()
        if self._observer is not None:
            try:
                self._observer.stop()
                self._observer.join(timeout=timeout_s)
            except Exception:
                pass
            self._observer = None
        if self._poll_thread is not None:
            self._poll_thread.join(timeout=timeout_s)
            self._poll_thread = None


def _parse_cron_field(field: str, min_val: int, max_val: int) -> set[int] | None:
    vals: set[int] = set()
    for part in (field or "").split(","):
        tok = part.strip()
        if not tok:
            return None
        step = 1
        if "/" in tok:
            base, step_s = tok.split("/", 1)
            if not step_s.isdigit() or int(step_s) < 1:
                return None
            step = int(step_s)
        else:
            base = tok
        if base == "*":
            lo, hi = min_val, max_val
        elif "-" in base:
            a, b = base.split("-", 1)
            if not (a.isdigit() and b.isdigit()):
                return None
            lo, hi = int(a), int(b)
        elif base.isdigit():
            lo = hi = int(base)
        else:
            return None
        if lo < min_val or hi > max_val or lo > hi:
            return None
        vals.update(range(lo, hi + 1, step))
    return vals or None


def cron_matches(expr: str, dt: datetime) -> bool:
    """Return True if a 5-field cron expression ('min hour dom mon dow') matches `dt`."""
    fields = str(expr or "").strip().split()
    if len(fields) != 5:
        return False
    mins = _parse_cron_field(fields[0], 0, 59)
    hours = _parse_cron_field(fields[1], 0, 23)
    doms = _parse_cron_field(fields[2], 1, 31)
    mons = _parse_cron_field(fields[3], 1, 12)
    dows = _parse_cron_field(fields[4], 0, 6)
    if None in (mins, hours, doms, mons, dows):
        return False
    # Cron uses 0=Sunday..6=Saturday; Python weekday() uses 0=Monday..6=Sunday.
    cron_dow = (dt.weekday() + 1) % 7
    assert mins and hours and doms and mons and dows
    return (
        dt.minute in mins
        and dt.hour in hours
        and dt.day in doms
        and dt.month in mons
        and cron_dow in dows
    )


def _rule_cron_expr(rule: dict[str, Any]) -> str:
    cron_expr = str(rule.get("cron") or "").strip()
    if cron_expr:
        return cron_expr
    hhmm = str(rule.get("hhmm") or "").strip()
    m = _HHMM_RE.match(hhmm)
    if m:
        hh, mm = int(m.group(1)), int(m.group(2))
        if 0 <= hh <= 23 and 0 <= mm <= 59:
            return f"{mm} {hh} * * *"
    return ""


class TriggerScheduler:
    """Interval/cron-to-mission runner with atomic state persistence and fail-closed policy gating."""

    def __init__(
        self,
        rules: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
        *,
        mission_launcher: Callable[[dict[str, Any]], Any] | None = None,
        policy: dict[str, Any] | None = None,
        state_path: Path | str | None = None,
    ) -> None:
        self.rules = [dict(r) for r in rules if isinstance(r, dict)]
        self.mission_launcher = mission_launcher
        self.policy = policy if isinstance(policy, dict) else default_standing_policy()
        self.state_path = Path(state_path) if state_path is not None else trigger_state_path()
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._recent_hits: dict[str, list[float]] = {}
        self.state: dict[str, dict[str, Any]] = self._load_state()

    def _load_state(self) -> dict[str, dict[str, Any]]:
        if not self.state_path.is_file():
            return {}
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("rules"), dict):
                return {str(k): dict(v) for k, v in raw["rules"].items() if isinstance(v, dict)}
        except Exception:
            pass
        return {}

    def _save_state(self) -> tuple[bool, str]:
        return atomic_write_json(
            self.state_path,
            {"version": 1, "rules": self.state},
            keep_backup=False,
        )

    def _is_due(self, rule: dict[str, Any], st: dict[str, Any], now: float) -> tuple[bool, str]:
        interval = rule.get("interval_s")
        if interval is not None and not isinstance(interval, bool):
            try:
                iv = float(interval)
            except (TypeError, ValueError):
                return False, ""
            if iv <= 0:
                return False, ""
            last_ts = st.get("last_run_ts")
            if last_ts is None or (now - float(last_ts)) >= iv:
                return True, f"interval:{int(now)}"
            return False, ""

        expr = _rule_cron_expr(rule)
        if expr:
            dt = datetime.fromtimestamp(now)
            minute_key = dt.strftime("%Y-%m-%dT%H:%M")
            if st.get("last_run_minute") == minute_key:
                return False, ""
            if cron_matches(expr, dt):
                return True, minute_key
        return False, ""

    def tick(self, *, now_ts: float | None = None) -> list[dict[str, Any]]:
        """Evaluate due rules once, invoke mission_launcher only when policy-approved, and save state."""
        now = time.time() if now_ts is None else float(now_ts)
        emitted: list[dict[str, Any]] = []
        changed = False
        with self._lock:
            for rule in self.rules:
                if rule.get("enabled", True) is not True:
                    continue
                rid = str(rule.get("id") or "").strip()
                if not rid:
                    continue
                st = self.state.setdefault(rid, {"last_run_ts": None, "last_run_minute": "", "run_count": 0})
                due, marker = self._is_due(rule, st, now)
                if not due:
                    continue

                skill = str(rule.get("skill") or "").strip().lower()
                tier = str(rule.get("tier") or "financial_destructive").strip().lower()
                target_path = str(rule.get("target_path") or "").strip()
                decision = evaluate_standing_policy(
                    self.policy,
                    skill=skill,
                    tier=tier,
                    target_path=target_path,
                    now_ts=now,
                    recent_timestamps=self._recent_hits,
                )
                if decision["allowed"] and decision["rule_id"]:
                    hits = self._recent_hits.setdefault(decision["rule_id"], [])
                    hits[:] = [t for t in hits if t >= now - 3600.0]
                    hits.append(now)

                goal = scrub_audit_detail(str(rule.get("goal") or f"Scheduled trigger {rid}"), max_chars=240)
                payload: dict[str, Any] = {
                    "trigger_type": "schedule",
                    "rule_id": rid,
                    "skill": skill,
                    "tier": decision["tier"],
                    "goal": goal,
                    "params": dict(rule.get("params") or {}) if isinstance(rule.get("params"), dict) else {},
                    "auto_approved": bool(decision["allowed"]),
                    "require_approval": bool(decision["require_approval"]),
                    "policy_rule_id": decision["rule_id"],
                    "policy_reason": decision["reason"],
                    "status": "launched" if decision["allowed"] else "awaiting_approval",
                    "ts": now,
                }
                if decision["allowed"] and self.mission_launcher is not None:
                    try:
                        payload["launch_result"] = self.mission_launcher(payload)
                    except Exception as exc:
                        payload["status"] = "launch_error"
                        payload["error"] = scrub_audit_detail(f"{type(exc).__name__}: {exc}", max_chars=200)

                st["last_run_ts"] = now
                if marker and not marker.startswith("interval:"):
                    st["last_run_minute"] = marker
                st["run_count"] = int(st.get("run_count") or 0) + 1
                changed = True
                emitted.append(payload)

            if changed:
                self._save_state()
        return emitted

    def start(self, *, poll_s: float = 15.0) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        step = max(0.05, float(poll_s))

        def _loop() -> None:
            while not self._stop_event.is_set():
                self.tick()
                self._stop_event.wait(step)

        t = threading.Thread(target=_loop, name="aero-trigger-scheduler", daemon=True)
        t.start()
        self._thread = t

    def stop(self, timeout_s: float = 2.0) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)
            self._thread = None


def _default_tray_lnk_path() -> Path:
    appdata = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
    return Path(appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup" / "Aero Tray.lnk"


def build_tray_startup_command(
    *,
    repo_root: Path | str | None = None,
    aero_home: Path | str | None = None,
    python_exe: Path | str | None = None,
) -> dict[str, Any]:
    """Build a safe Windows Startup command for `aero tray` without mutating the OS."""
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parent.parent
    home = Path(aero_home) if aero_home is not None else _default_aero_home()
    py = str(python_exe or sys.executable)
    aero_cmd = root / "Aero.cmd"
    if aero_cmd.is_file():
        target = str(aero_cmd)
        args = "tray"
    else:
        target = py
        args = "-m local_agent.cli tray"
    return {
        "target_path": target,
        "arguments": args,
        "working_directory": str(root),
        "aero_home": str(home),
        "aero_command": "aero tray",
        "command_line": f'"{target}" {args}',
    }


def describe_tray_autostart(
    *,
    repo_root: Path | str | None = None,
    aero_home: Path | str | None = None,
    lnk_path: Path | str | None = None,
) -> dict[str, Any]:
    """Read-only description of Windows Startup tray auto-launch state (never mutates OS)."""
    lnk = Path(lnk_path) if lnk_path is not None else _default_tray_lnk_path()
    cmd = build_tray_startup_command(repo_root=repo_root, aero_home=aero_home)
    return {
        "platform": sys.platform,
        "supported": os.name == "nt",
        "shortcut_path": str(lnk),
        "installed": lnk.is_file(),
        "command": cmd,
        "note": "Use install_tray_autostart(..., apply=True) to create the Startup shortcut explicitly.",
    }


def install_tray_autostart(
    *,
    repo_root: Path | str | None = None,
    aero_home: Path | str | None = None,
    lnk_path: Path | str | None = None,
    apply: bool = False,
) -> dict[str, Any]:
    """Preview (default apply=False) or explicitly install a minimized Windows Startup shortcut for Aero Tray."""
    info = describe_tray_autostart(repo_root=repo_root, aero_home=aero_home, lnk_path=lnk_path)
    if not apply:
        return {
            "ok": True,
            "applied": False,
            "dry_run": True,
            **info,
            "message": f"Dry-run: would create '{info['shortcut_path']}' -> {info['command']['command_line']}",
        }
    if os.name != "nt":
        return {"ok": False, "applied": False, "error": "Windows Startup shortcuts are only supported on Windows."}
    lnk = Path(info["shortcut_path"])
    cmd = info["command"]
    lnk.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["AERO_SC_LNK"] = str(lnk)
    env["AERO_SC_TARGET"] = str(cmd["target_path"])
    env["AERO_SC_ARGS"] = str(cmd["arguments"])
    env["AERO_SC_WORKDIR"] = str(cmd["working_directory"])
    env["AERO_SC_DESC"] = "Aero Local Assistant Tray"
    ps = (
        "$ws = New-Object -ComObject WScript.Shell; "
        "$sc = $ws.CreateShortcut($env:AERO_SC_LNK); "
        "$sc.TargetPath = $env:AERO_SC_TARGET; "
        "$sc.Arguments = $env:AERO_SC_ARGS; "
        "$sc.WorkingDirectory = $env:AERO_SC_WORKDIR; "
        "$sc.WindowStyle = 7; "
        "$sc.Description = $env:AERO_SC_DESC; "
        "$sc.Save()"
    )
    from aero_core.safety.procs import run_tracked

    rc, out_s, err_s = run_tracked(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps],
        timeout=10.0,
        env=env,
    )
    if rc != 0:
        return {"ok": False, "applied": False, "error": scrub_audit_detail((err_s or out_s or f"exit {rc}").strip())}
    return {
        "ok": True,
        "applied": True,
        **info,
        "installed": lnk.is_file(),
        "message": f"Installed Aero Tray startup shortcut: {lnk}",
    }


def build_trigger_skill_specs(
    *,
    policy_path: Path | str | None = None,
    state_path: Path | str | None = None,
) -> tuple[Any, ...]:
    """Return ready-to-wire readonly SkillSpecs (`triggers.status`, `triggers.policy_show`)."""
    from .skill_registry import SkillSpec

    def _adapt_status(_params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
        pol = load_standing_policy(policy_path)
        sp = Path(state_path) if state_path is not None else trigger_state_path()
        state_rules = 0
        if sp.is_file():
            try:
                raw_st = json.loads(sp.read_text(encoding="utf-8"))
                state_rules = len((raw_st or {}).get("rules") or {}) if isinstance(raw_st, dict) else 0
            except Exception:
                state_rules = 0
        wd_ok = probe_watchdog()
        return {
            "ok": True,
            "watchdog_available": wd_ok,
            "backend": "watchdog" if wd_ok else "polling",
            "policy_enabled": bool(pol.get("enabled")),
            "active_rules_count": sum(1 for r in pol.get("rules") or [] if r.get("enabled") is True),
            "rejected_rules_count": len(pol.get("rejected_rules") or []),
            "scheduler_rules_tracked": state_rules,
            "tray_autostart": describe_tray_autostart(),
        }

    def _adapt_policy_show(_params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
        pol = load_standing_policy(policy_path)
        return {
            "ok": True,
            "policy": pol,
            "message": (
                f"standing_policy enabled={pol['enabled']}, "
                f"{len(pol['rules'])} valid rule(s), {len(pol['rejected_rules'])} rejected."
            ),
        }

    return (
        SkillSpec(
            name="triggers.status",
            group="desktop",
            description="Inspect trigger watcher backend, standing policy summary, and tray auto-start state (read-only)",
            input_schema={},
            output_schema={
                "watchdog_available": "bool",
                "backend": "str",
                "policy_enabled": "bool",
                "active_rules_count": "int",
                "rejected_rules_count": "int",
                "tray_autostart": "dict",
            },
            permission_tier="readonly",
            requires_online=False,
            resource_class="light",
            timeout_s=5.0,
            idempotent=True,
            verifier="result_ok",
            handler=_adapt_status,
            required_inputs=(),
            adapter_mode="live",
        ),
        SkillSpec(
            name="triggers.policy_show",
            group="desktop",
            description="Read and validate standing_policy.json fail-closed without mutating state",
            input_schema={},
            output_schema={"policy": "dict", "message": "str"},
            permission_tier="readonly",
            requires_online=False,
            resource_class="light",
            timeout_s=5.0,
            idempotent=True,
            verifier="result_ok",
            handler=_adapt_policy_show,
            required_inputs=(),
            adapter_mode="live",
        ),
    )
