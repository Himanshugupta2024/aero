"""One-time standing authorization policy for Aero's Automatic Job Application Engine.

Safety invariants:
- Fail-closed defaults in public repo: enabled=False, standing_auth_enabled=False, zero personal PII.
- LinkedIn, Indeed, and Naukri require explicit official API authorization — never enabled by default
  for unauthorized bots, scraping, or account automation.
- Scam rejection and verified-facts-only generation can NEVER be disabled via policy edits.
- Immediate Pause / Disable toggles take effect before the very next submission attempt.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .atomic_config import atomic_write_json
from .brain import DEFAULT_HOME_DIR

DEFAULT_AUTO_APPLY_POLICY_PATH = DEFAULT_HOME_DIR / "autoapply_policy.json"

ALL_CHANNELS: tuple[str, ...] = (
    "recruiter_email",
    "company_career_page",
    "naukri_neo_official",
    "linkedin_official_api",
    "indeed_official_api",
)
# Channels eligible for standing auto-submit once the user explicitly enables authorization & credentials.
_DEFAULT_ALLOWED_CHANNELS: tuple[str, ...] = (
    "recruiter_email",
    "company_career_page",
)
_DEFAULT_PROFILE_IDS: tuple[str, ...] = (
    "data_analytics",
    "solar_autocad",
    "electronics_embedded",
    "ai_software",
)
_BLOCKED_POLICY_KEY_RE = re.compile(r"(?:password|passwd|secret|token|otp|pin|api[_-]?key|smtp_pass)", re.I)

# Generic, PII-free, fail-closed defaults safe for the public repository.
DEFAULT_POLICY: dict[str, Any] = {
    "enabled": False,
    "paused": False,
    "standing_auth_enabled": False,
    "authorized_at": 0.0,
    "authorization_note": "",
    "min_match_score": 65.0,
    "max_daily_applications": 10,
    "min_monthly_salary_inr": 0,
    "max_monthly_salary_inr": 0,
    "min_exp_years": 0.0,
    "max_exp_years": 2.0,
    "locations": [],
    "relocation_allowed": False,
    "job_profiles": list(_DEFAULT_PROFILE_IDS),
    "allowed_channels": list(_DEFAULT_ALLOWED_CHANNELS),
    "allowed_domains": [],
    "official_api_authorized": {
        "naukri_neo_official": False,
        "linkedin_official_api": False,
        "indeed_official_api": False,
    },
    "excluded_companies": [],
    "excluded_job_types": ["commission only", "unpaid", "mlm", "network marketing", "registration fee"],
    "reject_scams": True,
    "require_verified_facts_only": True,
    "allow_unknown_salary": True,
    "updated_ts": 0.0,
}


def _clean_str_list(val: Any, *, lower: bool = True, max_items: int = 40, max_len: int = 80) -> list[str]:
    if isinstance(val, str):
        items = [x.strip() for x in re.split(r"[,;\n]+", val) if x.strip()]
    elif isinstance(val, (list, tuple, set)):
        items = [str(x).strip() for x in val if str(x).strip()]
    else:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for it in items:
        s = " ".join(it.split()).strip()[:max_len]
        if lower:
            s = s.lower()
        k = s.lower()
        if s and k not in seen:
            seen.add(k)
            out.append(s)
        if len(out) >= max_items:
            break
    return out


def _as_bool(val: Any, default: bool = False) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    s = str(val or "").strip().lower()
    if s in {"1", "true", "yes", "y", "on", "enabled"}:
        return True
    if s in {"0", "false", "no", "n", "off", "disabled"}:
        return False
    return default


def _clone_default_policy() -> dict[str, Any]:
    out = dict(DEFAULT_POLICY)
    out["locations"] = []
    out["job_profiles"] = list(_DEFAULT_PROFILE_IDS)
    out["allowed_channels"] = list(_DEFAULT_ALLOWED_CHANNELS)
    out["allowed_domains"] = []
    out["official_api_authorized"] = dict(DEFAULT_POLICY["official_api_authorized"])
    out["excluded_companies"] = []
    out["excluded_job_types"] = list(DEFAULT_POLICY["excluded_job_types"])
    return out


def load_auto_apply_policy(path: Path | None = None) -> dict[str, Any]:
    """Load AutoApply standing authorization policy merged over fail-closed defaults."""
    p = Path(path) if path is not None else DEFAULT_AUTO_APPLY_POLICY_PATH
    out = _clone_default_policy()
    if not p.is_file():
        return out
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return out
    if not isinstance(raw, dict):
        return out
    _apply_updates_inplace(out, raw)
    # Hard safety invariants cannot be bypassed even by hand-editing the JSON file.
    out["reject_scams"] = True
    out["require_verified_facts_only"] = True
    return out


def _apply_updates_inplace(policy: dict[str, Any], updates: dict[str, Any]) -> tuple[bool, str]:
    for raw_k, val in updates.items():
        k = str(raw_k).strip().lower()
        if _BLOCKED_POLICY_KEY_RE.search(k):
            return False, f"Refused secret key '{k}' in AutoApply policy (use environment/vault credentials only)."
        if k == "enabled":
            policy["enabled"] = _as_bool(val, bool(policy["enabled"]))
        elif k == "paused":
            policy["paused"] = _as_bool(val, bool(policy["paused"]))
        elif k == "standing_auth_enabled":
            new_sa = _as_bool(val, bool(policy["standing_auth_enabled"]))
            policy["standing_auth_enabled"] = new_sa
            if new_sa and not float(policy.get("authorized_at") or 0.0):
                policy["authorized_at"] = round(time.time(), 3)
        elif k == "authorization_note":
            policy["authorization_note"] = " ".join(str(val or "").split())[:240]
        elif k == "min_match_score":
            try:
                num = float(val)
            except (TypeError, ValueError):
                return False, "min_match_score must be a number between 0 and 100."
            policy["min_match_score"] = round(max(0.0, min(100.0, num)), 1)
        elif k == "max_daily_applications":
            try:
                num = int(float(val))
            except (TypeError, ValueError):
                return False, "max_daily_applications must be an integer between 1 and 100."
            policy["max_daily_applications"] = max(1, min(100, num))
        elif k in {"min_monthly_salary_inr", "max_monthly_salary_inr"}:
            try:
                num = int(float(str(val).replace(",", "").strip() or 0))
            except (TypeError, ValueError):
                return False, f"{k} must be a non-negative integer."
            policy[k] = max(0, num)
        elif k in {"min_exp_years", "max_exp_years"}:
            try:
                num = float(val)
            except (TypeError, ValueError):
                return False, f"{k} must be a non-negative number."
            policy[k] = round(max(0.0, min(30.0, num)), 1)
        elif k == "relocation_allowed":
            policy["relocation_allowed"] = _as_bool(val, bool(policy["relocation_allowed"]))
        elif k == "allow_unknown_salary":
            policy["allow_unknown_salary"] = _as_bool(val, True)
        elif k == "locations":
            policy["locations"] = _clean_str_list(val, lower=False, max_items=30, max_len=60)
        elif k == "job_profiles":
            policy["job_profiles"] = _clean_str_list(val, lower=True, max_items=20, max_len=50)
        elif k == "allowed_channels":
            chans = [c for c in _clean_str_list(val, lower=True, max_items=10, max_len=40) if c in ALL_CHANNELS]
            policy["allowed_channels"] = chans
        elif k == "allowed_domains":
            doms = []
            for d in _clean_str_list(val, lower=True, max_items=50, max_len=120):
                d_clean = d.removeprefix("https://").removeprefix("http://").split("/", 1)[0].lstrip(".")
                if d_clean and "." in d_clean:
                    doms.append(d_clean)
            policy["allowed_domains"] = doms
        elif k == "official_api_authorized":
            if not isinstance(val, dict):
                return False, "official_api_authorized must be an object."
            cur = dict(policy.get("official_api_authorized") or {})
            for ok_k, ok_v in val.items():
                ck = str(ok_k).strip().lower()
                if ck in {"naukri_neo_official", "linkedin_official_api", "indeed_official_api"}:
                    cur[ck] = _as_bool(ok_v, False)
            policy["official_api_authorized"] = cur
        elif k == "excluded_companies":
            policy["excluded_companies"] = _clean_str_list(val, lower=True, max_items=100, max_len=80)
        elif k == "excluded_job_types":
            policy["excluded_job_types"] = _clean_str_list(val, lower=True, max_items=50, max_len=60)
        elif k == "reject_scams":
            if not _as_bool(val, True):
                return False, "Safety lock: reject_scams cannot be disabled."
            policy["reject_scams"] = True
        elif k == "require_verified_facts_only":
            if not _as_bool(val, True):
                return False, "Safety lock: require_verified_facts_only cannot be disabled."
            policy["require_verified_facts_only"] = True
        elif k in {"authorized_at", "updated_ts"}:
            continue
        else:
            return False, f"Unknown AutoApply policy field '{raw_k}'."
    if policy["max_monthly_salary_inr"] and policy["min_monthly_salary_inr"] > policy["max_monthly_salary_inr"]:
        return False, "min_monthly_salary_inr cannot exceed max_monthly_salary_inr."
    if policy["min_exp_years"] > policy["max_exp_years"]:
        return False, "min_exp_years cannot exceed max_exp_years."
    return True, ""


def save_auto_apply_policy(updates: dict[str, Any], *, path: Path | None = None) -> dict[str, Any]:
    """Validate and atomically persist AutoApply standing authorization policy."""
    if not isinstance(updates, dict):
        return {"ok": False, "error": "Policy updates must be a dict."}
    p = Path(path) if path is not None else DEFAULT_AUTO_APPLY_POLICY_PATH
    policy = load_auto_apply_policy(p)
    ok_u, err = _apply_updates_inplace(policy, updates)
    if not ok_u:
        return {"ok": False, "error": err}
    policy["reject_scams"] = True
    policy["require_verified_facts_only"] = True
    policy["updated_ts"] = round(time.time(), 3)
    ok_w, msg = atomic_write_json(p, policy)
    if not ok_w:
        return {"ok": False, "error": msg}
    return {"ok": True, "path": str(p), "policy": policy, "policy_hash": policy_digest(policy)}


def set_auto_apply_paused(paused: bool, *, path: Path | None = None) -> dict[str, Any]:
    """Pause or resume AutoApply immediately without erasing standing preferences."""
    return save_auto_apply_policy({"paused": bool(paused)}, path=path)


def disable_auto_apply(*, path: Path | None = None) -> dict[str, Any]:
    """Emergency disable: turns off enabled AND standing_auth_enabled immediately."""
    return save_auto_apply_policy({"enabled": False, "paused": False, "standing_auth_enabled": False}, path=path)


def policy_digest(policy: dict[str, Any]) -> str:
    """Short stable SHA-256 hash of non-secret policy settings for permanent audit logs."""
    stable = {k: v for k, v in sorted((policy or {}).items()) if k != "updated_ts"}
    blob = json.dumps(stable, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def normalize_channel(raw_channel: str, source: str = "") -> str:
    """Map raw job source/application_method strings onto canonical execution channel names."""
    c = (raw_channel or source or "").strip().lower()
    s = (source or "").strip().lower()
    if c in ALL_CHANNELS:
        return c
    if "recruiter_email" in c or c == "email" or s == "recruiter_email":
        return "recruiter_email"
    if "naukri" in c or "naukri" in s:
        return "naukri_neo_official"
    if "linkedin" in c or "linkedin" in s:
        return "linkedin_official_api"
    if "indeed" in c or "indeed" in s:
        return "indeed_official_api"
    if c in {"company_career_page", "career_portal", "portal_api", "ats_api"} or s == "company_career_page":
        return "company_career_page"
    return c or "user_url"


def _url_domain(url: str) -> str:
    try:
        host = (urlparse(url or "").netloc or "").lower().split(":", 1)[0]
        return host.removeprefix("www.")
    except Exception:
        return ""


def _domain_matches(host: str, allowlist: list[str]) -> bool:
    h = (host or "").lower().removeprefix("www.")
    if not h:
        return False
    for raw in allowlist:
        d = raw.lower().removeprefix("www.")
        if h == d or h.endswith("." + d):
            return True
    return False


def evaluate_job_against_policy(
    job: dict[str, Any],
    policy: dict[str, Any],
    *,
    submitted_today: int = 0,
    already_applied: bool = False,
) -> tuple[bool, str, list[str]]:
    """Return (eligible_for_auto_submit, decision_code, reasons[]) strictly fail-closed."""
    reasons: list[str] = []
    if not bool(policy.get("enabled")):
        return False, "policy_disabled", ["AutoApply policy is disabled."]
    if bool(policy.get("paused")):
        return False, "policy_paused", ["AutoApply is paused."]
    if not bool(policy.get("standing_auth_enabled")):
        return False, "standing_auth_disabled", ["One-time standing authorization is not enabled."]
    if already_applied:
        return False, "skipped_duplicate", ["Duplicate application prevented (already tracked/submitted)."]

    max_daily = int(policy.get("max_daily_applications") or 10)
    if int(submitted_today) >= max_daily:
        return False, "daily_cap_reached", [f"Daily application cap reached ({submitted_today}/{max_daily})."]

    scam_flags = list(job.get("scam_flags") or [])
    if scam_flags:
        return False, "blocked_scam", [f"Rejected suspicious/scam listing: {', '.join(scam_flags)}"]

    # Excluded company check
    company = str(job.get("company") or "").strip().lower()
    for exc in policy.get("excluded_companies") or []:
        if exc and exc in company:
            return False, "skipped_filter", [f"Company matches excluded list ('{exc}')."]

    # Excluded job type / description red-flag keywords
    blob = f"{job.get('title') or ''} {job.get('description') or ''} {job.get('application_method') or ''}".lower()
    for exc_t in policy.get("excluded_job_types") or []:
        if exc_t and exc_t in blob:
            return False, "skipped_filter", [f"Job matches excluded type/term ('{exc_t}')."]

    # Job profile filter
    allowed_profs = {str(p).lower() for p in (policy.get("job_profiles") or []) if str(p).strip()}
    job_cat = str(job.get("category") or "general").strip().lower()
    if allowed_profs and job_cat not in allowed_profs:
        return False, "skipped_filter", [f"Job profile '{job_cat}' not in enabled profiles ({', '.join(sorted(allowed_profs))})."]

    # Match score filter
    min_score = float(policy.get("min_match_score") or 0.0)
    score = float(job.get("match_score") or 0.0)
    if score < min_score:
        return False, "skipped_filter", [f"Match score {score:.1f} is below minimum {min_score:.1f}."]

    # Experience filter
    mexp = job.get("min_exp_years")
    if mexp is not None:
        min_e = float(policy.get("min_exp_years") or 0.0)
        max_e = float(policy.get("max_exp_years") or 30.0)
        if float(mexp) < min_e or float(mexp) > max_e:
            return False, "skipped_filter", [f"Experience requirement ({mexp} yr) outside [{min_e}, {max_e}]."]

    # Salary filter (monthly INR)
    est_mo = job.get("est_monthly_inr")
    min_sal = int(policy.get("min_monthly_salary_inr") or 0)
    max_sal = int(policy.get("max_monthly_salary_inr") or 0)
    if est_mo is None:
        if (min_sal > 0 or max_sal > 0) and not bool(policy.get("allow_unknown_salary", True)):
            return False, "skipped_filter", ["Unpublished salary rejected by policy (allow_unknown_salary=False)."]
    else:
        if min_sal > 0 and int(est_mo) < min_sal:
            return False, "skipped_filter", [f"Published salary ~₹{int(est_mo):,}/mo below minimum ₹{min_sal:,}/mo."]
        if max_sal > 0 and int(est_mo) > max_sal * 2:
            # Avoid silently dropping realistic slightly-above-band offers while blocking senior outliers.
            reasons.append(f"Salary ~₹{int(est_mo):,}/mo exceeds 2x target max ₹{max_sal:,}/mo — verify seniority.")

    # Location filter
    locs = [str(x).strip().lower() for x in (policy.get("locations") or []) if str(x).strip()]
    job_loc = str(job.get("location") or "").strip().lower()
    reloc = bool(policy.get("relocation_allowed"))
    if locs and job_loc and "remote" not in job_loc and "anywhere" not in job_loc:
        if not any(loc in job_loc for loc in locs) and not reloc:
            return False, "skipped_filter", [f"Location '{job.get('location')}' outside preferred list and relocation is disabled."]

    # Channel & platform authorization check
    channel = normalize_channel(str(job.get("application_method") or ""), str(job.get("source") or ""))
    allowed_chans = {str(c).lower() for c in (policy.get("allowed_channels") or [])}
    if channel not in allowed_chans:
        return False, "blocked_policy", [f"Channel '{channel}' is not enabled in AutoApply allowed_channels."]

    official_map = policy.get("official_api_authorized") or {}
    if channel in {"naukri_neo_official", "linkedin_official_api", "indeed_official_api"}:
        if not bool(official_map.get(channel)):
            return False, "blocked_policy", [f"Official API authorization not enabled for '{channel}' (bots/scraping blocked)."]

    if channel == "company_career_page":
        if not bool(job.get("automation_permitted")):
            return False, "blocked_policy", ["Company career portal does not declare permitted automation (manual apply required)."]
        dom_allow = list(policy.get("allowed_domains") or [])
        host = _url_domain(str(job.get("url") or ""))
        if dom_allow and not _domain_matches(host, dom_allow):
            return False, "blocked_policy", [f"Portal domain '{host or 'missing'}' is not in allowed_domains."]

    if channel == "recruiter_email":
        rec_email = str(job.get("recruiter_email") or "").strip()
        if not rec_email:
            return False, "skipped_filter", ["Missing verified recruiter email address."]

    return True, "eligible", reasons or [f"Eligible under standing AutoApply policy (channel={channel}, score={score:.1f})."]
