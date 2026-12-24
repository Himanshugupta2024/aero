"""Policy-gated Job Discovery Engine for Aero Career Automation.

Respects platform Terms of Service:
- LinkedIn & Indeed: NO unauthorized scraping, website automation, or auto-submit.
  Only official integrations (when explicitly authorized) or user-supplied links/text.
- Naukri: official features only when accessible; NEVER impersonates an official integration.
- Company career pages, public feeds, recruiter emails, and user-provided URLs are supported.
- Untrusted job descriptions are secret-scrubbed and fenced; scam indicators are surfaced clearly.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from .audit import fence_untrusted_text, scrub_audit_detail
from .brain import scrub_secrets
from .job_profiles import load_job_profiles, match_job_profile

# Authoritative per-platform policy matrix.
PLATFORM_POLICY: dict[str, dict[str, Any]] = {
    "linkedin": {
        "scraping_allowed": False,
        "automation_allowed": False,
        "auto_submit_allowed": False,
        "official_api_only": True,
        "impersonation_blocked": True,
        "note": "LinkedIn scraping/automation/auto-submit prohibited without official API authorization.",
    },
    "indeed": {
        "scraping_allowed": False,
        "automation_allowed": False,
        "auto_submit_allowed": False,
        "official_api_only": True,
        "impersonation_blocked": True,
        "note": "Indeed scraping/automation/auto-submit prohibited without official API authorization.",
    },
    "naukri": {
        "scraping_allowed": False,
        "automation_allowed": False,
        "auto_submit_allowed": False,
        "official_api_only": True,
        "impersonation_blocked": True,
        "note": "Naukri official features only when accessible; Aero never impersonates an official integration.",
    },
    "company_career_page": {
        "scraping_allowed": False,
        "automation_allowed": False,
        "auto_submit_allowed": False,
        "official_api_only": False,
        "impersonation_blocked": True,
        "note": "Permitted public/user-supplied employer career pages (manual application review).",
    },
    "recruiter_email": {
        "scraping_allowed": False,
        "automation_allowed": False,
        "auto_submit_allowed": False,
        "official_api_only": False,
        "impersonation_blocked": True,
        "note": "User-supplied or authorized local recruiter email (manual reply approval required).",
    },
    "user_url": {
        "scraping_allowed": False,
        "automation_allowed": False,
        "auto_submit_allowed": False,
        "official_api_only": False,
        "impersonation_blocked": True,
        "note": "User-provided job link/description (read-only analysis).",
    },
}

_SCAM_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("upfront_fee", re.compile(r"\b(?:registration\s+fee|security\s+deposit|training\s+fee|pay\s+(?:rs\.?|₹|inr|\$)\s*\d+|refundable\s+deposit|processing\s+fee|laptop\s+fee)\b", re.I)),
    ("chat_only_interview", re.compile(r"\b(?:telegram\s+only|whatsapp\s+only|contact\s+on\s+whatsapp\s+only|interview\s+(?:via|on)\s+(?:telegram|whatsapp))\b", re.I)),
    ("otp_or_bank_request", re.compile(r"\b(?:send\s+otp|share\s+otp|bank\s+details\s+before|aadhaar\s+copy\s+now|pan\s+card\s+fee|upi\s+transfer)\b", re.I)),
    ("unrealistic_pay", re.compile(r"\b(?:earn\s+(?:rs\.?|₹)\s*(?:5000|10000|15000)\s*(?:daily|per\s+day)|guaranteed\s+job\s+without\s+interview|easy\s+typing\s+job\s+earn)\b", re.I)),
    ("urgent_pressure", re.compile(r"\b(?:limited\s+seats\s+pay\s+now|apply\s+in\s+10\s+minutes\s+or\s+forfeit|pay\s+immediately)\b", re.I)),
)

_TRACKING_PARAMS = frozenset({"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content", "ref", "trk", "trkinfo", "trackingid", "fbclid", "gclid"})
_SKILL_VOCAB = (
    "excel", "sql", "power bi", "tableau", "python", "pandas", "numpy", "data analysis",
    "mis", "reporting", "dashboard", "solar", "solar pv", "autocad", "cad", "pvsyst",
    "electrical design", "embedded", "iot", "electronics", "firmware", "microcontroller",
    "esp32", "arduino", "pcb", "javascript", "typescript", "react", "html", "css",
    "git", "api", "fastapi", "django", "ai", "automation", "machine learning",
)
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_EXP_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:\+|-\s*\d+)?\s*(?:years?|yrs?)\b", re.I)
_ANNUAL_SAL_RE = re.compile(r"(?:₹|rs\.?|inr)\s*(\d+(?:\.\d+)?)\s*(?:-\s*(\d+(?:\.\d+)?))?\s*(lpa|lakhs?|lacs?)", re.I)
_MONTHLY_SAL_RE = re.compile(r"(?:₹|rs\.?|inr)\s*([\d,]+)(?:\s*[-–]\s*(?:₹|rs\.?|inr)?\s*([\d,]+))?\s*(?:/\s*mo(?:nth)?|per\s+month|pm|monthly)", re.I)


def check_platform_action(
    platform: str,
    action: str,
    *,
    official_api_authorized: bool = False,
    standing_auth_enabled: bool = False,
    automation_permitted: bool = False,
) -> dict[str, Any]:
    """Authoritative Terms-of-Service gate blocking unauthorized scraping/automation/auto-submit."""
    plat = (platform or "user_url").strip().lower()
    act = (action or "").strip().lower()
    pol = PLATFORM_POLICY.get(plat) or {
        "scraping_allowed": False,
        "automation_allowed": False,
        "auto_submit_allowed": False,
        "official_api_only": True,
        "impersonation_blocked": True,
        "note": "Unknown external platform defaults to restricted (read-only/manual).",
    }
    if act in {"scrape", "scraping", "crawl"}:
        return {"allowed": False, "platform": plat, "action": act, "reason": f"Blocked: {pol['note']}"}
    if act in {"auto_submit", "submit", "apply_auto"}:
        # LinkedIn, Indeed, Naukri remain strictly blocked unless official partner API is authorized.
        if plat in {"linkedin", "indeed", "naukri"}:
            if official_api_authorized and standing_auth_enabled:
                return {"allowed": True, "platform": plat, "action": act, "reason": f"Permitted via officially authorized '{plat}' API under standing authorization."}
            return {"allowed": False, "platform": plat, "action": act, "reason": f"Blocked: {pol['note']}"}
        if plat == "recruiter_email" and standing_auth_enabled:
            return {"allowed": True, "platform": plat, "action": act, "reason": "Permitted via authorized recruiter email integration under standing authorization."}
        if plat == "company_career_page" and standing_auth_enabled and automation_permitted:
            return {"allowed": True, "platform": plat, "action": act, "reason": "Permitted on company career portal with explicit automation permission under standing authorization."}
        return {"allowed": False, "platform": plat, "action": act, "reason": "Blocked: auto-submit requires enabled standing authorization and a permitted channel/API."}
    if act in {"automate_ui", "bot_browse", "interact"}:
        allowed = bool(pol.get("automation_allowed") and official_api_authorized)
        return {"allowed": allowed, "platform": plat, "action": act, "reason": "Allowed via official API." if allowed else f"Blocked: {pol['note']}"}
    if act in {"impersonate_official"}:
        return {"allowed": False, "platform": plat, "action": act, "reason": "Blocked: never impersonate an official integration."}
    if act in {"official_api_query"}:
        if official_api_authorized:
            return {"allowed": True, "platform": plat, "action": act, "reason": "Official API explicitly authorized."}
        return {"allowed": False, "platform": plat, "action": act, "reason": f"Official API authorization required for '{plat}'."}
    return {"allowed": True, "platform": plat, "action": act, "reason": "Permitted read-only/manual workflow."}


def canonicalize_job_url(url: str) -> str:
    """Strip tracking query params & normalize scheme/host for reliable deduplication."""
    raw = str(url or "").strip()
    if not raw:
        return ""
    p = urlparse(raw)
    if p.scheme.lower() not in {"http", "https"} or not p.netloc:
        return ""
    kept = [(k, v) for k, v in parse_qsl(p.query, keep_blank_values=False) if k.lower() not in _TRACKING_PARAMS]
    kept.sort()
    return urlunparse((p.scheme.lower(), p.netloc.lower(), p.path.rstrip("/") or "/", "", urlencode(kept), ""))


def _norm_tok(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def make_job_dedupe_key(job: dict[str, Any]) -> str:
    """Deterministic dedupe key from canonical URL or normalized (company, title, location)."""
    curl = canonicalize_job_url(str(job.get("url") or ""))
    if curl:
        return "url:" + hashlib.sha256(curl.encode("utf-8")).hexdigest()[:24]
    sig = f"{_norm_tok(str(job.get('company') or ''))}|{_norm_tok(str(job.get('title') or ''))}|{_norm_tok(str(job.get('location') or ''))}"
    return "sig:" + hashlib.sha256(sig.encode("utf-8")).hexdigest()[:24]


def detect_scam_indicators(job: dict[str, Any]) -> list[str]:
    """Flag suspicious/scam patterns in a job listing (never executes embedded instructions)."""
    blob = " ".join(str(job.get(k) or "") for k in ("title", "company", "description", "salary", "application_method"))
    flags = [name for name, pat in _SCAM_PATTERNS if pat.search(blob)]
    if not str(job.get("company") or "").strip():
        flags.append("missing_company")
    rec_mail = _EMAIL_RE.search(blob)
    if rec_mail and any(dom in rec_mail.group(0).lower() for dom in ("@gmail.com", "@yahoo.com", "@hotmail.com", "@outlook.com")) and ("upfront_fee" in flags or "otp_or_bank_request" in flags or "chat_only_interview" in flags):
        flags.append("free_mail_with_risk_signal")
    return sorted(set(flags))


def extract_required_skills(text: str) -> list[str]:
    low = (text or "").lower()
    return [sk for sk in _SKILL_VOCAB if re.search(rf"(?<![a-z0-9]){re.escape(sk)}(?![a-z0-9])", low)]


def parse_monthly_salary_inr(salary_text: str) -> int | None:
    """Best-effort monthly INR extraction (returns None when unpublished or ambiguous)."""
    s = str(salary_text or "")
    m_mo = _MONTHLY_SAL_RE.search(s)
    if m_mo:
        try:
            lo = int(m_mo.group(1).replace(",", ""))
            hi = int(m_mo.group(2).replace(",", "")) if m_mo.group(2) else lo
            return (lo + hi) // 2
        except ValueError:
            pass
    m_ann = _ANNUAL_SAL_RE.search(s)
    if m_ann:
        try:
            lo = float(m_ann.group(1))
            hi = float(m_ann.group(2)) if m_ann.group(2) else lo
            return int((((lo + hi) / 2.0) * 100_000) / 12.0)
        except ValueError:
            pass
    return None


def parse_min_experience_years(exp_text: str) -> float | None:
    low = (exp_text or "").lower()
    if not low.strip():
        return None
    if any(tok in low for tok in ("fresher", "entry level", "entry-level", "0-1", "0 year", "graduate")):
        return 0.0
    m = _EXP_RE.search(low)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            return None
    return None


def _verified_candidate_skills(profile: dict[str, Any]) -> tuple[set[str], set[str]]:
    """Return (verified_skills_set, verified_domains_set) strictly from saved profile."""
    raw_skills = str(profile.get("skills") or "")
    skills = {s.strip().lower() for s in re.split(r"[,;/|\n]+", raw_skills) if s.strip()}
    raw_domains = str(profile.get("resume_verified_domains") or "")
    domains = {d.strip().lower() for d in re.split(r"[,;/|\n]+", raw_domains) if d.strip()}
    return skills, domains


def score_and_enrich_job(
    raw_job: dict[str, Any],
    *,
    profile: dict[str, Any] | None = None,
    profiles: dict[str, dict[str, Any]] | None = None,
    target_role: str = "",
) -> dict[str, Any]:
    """Normalize, scrub, score truthfully, detect scams, and attach recommendation reasons."""
    prof = profile or {}
    cand_skills, verified_domains = _verified_candidate_skills(prof)
    profs = profiles if profiles is not None else load_job_profiles()

    title = scrub_secrets(" ".join(str(raw_job.get("title") or "").split()))[:160]
    company = scrub_secrets(" ".join(str(raw_job.get("company") or "").split()))[:120]
    location = scrub_secrets(" ".join(str(raw_job.get("location") or "").split()))[:120]
    exp_req = scrub_secrets(" ".join(str(raw_job.get("experience") or raw_job.get("experience_requirement") or "").split()))[:80]
    salary = scrub_secrets(" ".join(str(raw_job.get("salary") or "").split()))[:80]
    date_posted = str(raw_job.get("date_posted") or "").strip()[:40]
    url = canonicalize_job_url(str(raw_job.get("url") or ""))
    source = str(raw_job.get("source") or raw_job.get("platform") or "user_url").strip().lower()[:40]
    app_method = str(raw_job.get("application_method") or "manual_portal").strip().lower()[:40]
    desc = scrub_secrets(str(raw_job.get("description") or "").strip())[:6000]

    req_skills = [str(s).strip().lower() for s in (raw_job.get("required_skills") or []) if str(s).strip()]
    if not req_skills:
        req_skills = extract_required_skills(f"{title}\n{desc}")

    matched_prof = match_job_profile(f"{title} {' '.join(req_skills)}", profiles=profs)
    category = str(raw_job.get("category") or (matched_prof[0] if matched_prof else "general")).strip().lower()
    prof_spec = profs.get(category) or {}

    # Gate solar/AutoCAD claims strictly on resume_verified_domains or explicit verified skills!
    domain_gated_ok = True
    if prof_spec.get("requires_resume_verification"):
        has_domain = any(tok in verified_domains or tok in cand_skills for tok in ("solar", "solar pv", "autocad", "cad"))
        if not has_domain:
            domain_gated_ok = False

    matched_skills: list[str] = []
    missing_skills: list[str] = []
    for sk in req_skills:
        if any(sk == cs or (len(sk) >= 3 and sk in cs) or (len(cs) >= 3 and cs in sk) for cs in cand_skills):
            matched_skills.append(sk)
        else:
            missing_skills.append(sk)

    reasons: list[str] = []
    score_role = 0.0
    score_skills = 0.0
    score_location = 0.0
    score_experience = 0.0
    score_salary = 0.0

    # Role match (explicit target_role or profile category)
    role_toks = [t for t in re.findall(r"[a-z0-9]+", str(target_role or "").lower()) if len(t) >= 3]
    title_low = title.lower()
    if role_toks:
        role_hits = [t for t in role_toks if t in title_low]
        if role_hits:
            score_role = round(25.0 * (len(role_hits) / len(role_toks)), 1)
            reasons.append(f"Role match ({target_role}: {', '.join(role_hits[:3])})")
        elif any(t in desc.lower() for t in role_toks):
            score_role = 10.0
            reasons.append(f"Role keyword '{target_role}' mentioned in description")
    elif matched_prof:
        score_role = 20.0
        reasons.append(f"Matches profile category '{category}'")

    # Skills fit
    if req_skills and cand_skills:
        ratio = len(matched_skills) / len(req_skills)
        score_skills = round(ratio * (40.0 if role_toks else 65.0), 1)
        if matched_skills:
            reasons.append(f"Matches verified skill(s): {', '.join(matched_skills[:5])}")
        if missing_skills:
            reasons.append(f"Missing skill(s): {', '.join(missing_skills[:4])}")
    elif not role_toks and matched_prof and score_role == 0.0:
        score_skills = 20.0

    # Location fit
    pref_city = str(prof.get("city") or "").split(",", 1)[0].strip().lower()
    reloc = str(prof.get("relocation_allowed") or "").strip().lower() in {"true", "yes", "1", "allowed"}
    if pref_city and pref_city in location.lower():
        score_location = 20.0
        reasons.append(f"Matches preferred base location ({pref_city.title()})")
    elif reloc and location:
        score_location = 10.0
        reasons.append("Relocation allowed by candidate preferences")

    # Experience fit
    min_exp_yrs = parse_min_experience_years(exp_req)
    cand_exp_raw = str(prof.get("years_exp") or "").strip()
    cand_exp_yrs: float | None = None
    m_ce = re.search(r"(\d+(?:\.\d+)?)", cand_exp_raw)
    if m_ce:
        cand_exp_yrs = float(m_ce.group(1))
    elif "fresher" in cand_exp_raw.lower():
        cand_exp_yrs = 0.0
    if min_exp_yrs is not None and cand_exp_yrs is not None:
        if min_exp_yrs <= cand_exp_yrs + 1.0:
            score_experience = 15.0
            reasons.append(f"Experience fit ({exp_req} vs candidate {cand_exp_yrs:g} yr)")
        elif min_exp_yrs <= cand_exp_yrs + 2.0:
            score_experience = 5.0
            reasons.append(f"Experience stretch ({exp_req} vs candidate {cand_exp_yrs:g} yr)")
        else:
            score_experience = -15.0
            reasons.append(f"Experience gap ({exp_req} vs candidate {cand_exp_yrs:g} yr)")

    # Salary fit (monthly INR take-home preference)
    est_mo = parse_monthly_salary_inr(salary)
    min_sal_raw = str(prof.get("monthly_take_home_min_inr") or "").replace(",", "").strip()
    if est_mo is not None and min_sal_raw.isdigit():
        if est_mo >= int(min_sal_raw):
            score_salary = 15.0
            reasons.append(f"Published salary (~₹{est_mo:,}/mo) meets minimum target")
        else:
            score_salary = -10.0
            reasons.append(f"Published salary (~₹{est_mo:,}/mo) is below target ₹{int(min_sal_raw):,}/mo")

    score = score_role + score_skills + score_location + score_experience + score_salary

    if not domain_gated_ok:
        score = min(score, 35.0)
        reasons.append("Solar/AutoCAD domain requires resume verification before prioritizing")

    scam_flags = detect_scam_indicators({
        "title": title, "company": company, "description": desc, "salary": salary, "application_method": app_method,
    })
    if scam_flags:
        score = max(0.0, score - 40.0)
        reasons.append(f"CAUTION — suspicious indicator(s): {', '.join(scam_flags)}")

    if not reasons:
        reasons.append("Added for manual review (populate candidate_profile.json for sharper fit scoring)")

    rec = {
        "dedupe_key": make_job_dedupe_key({"url": url, "company": company, "title": title, "location": location}),
        "title": title,
        "company": company,
        "location": location,
        "experience": exp_req,
        "min_exp_years": min_exp_yrs,
        "salary": salary,
        "est_monthly_inr": est_mo,
        "required_skills": req_skills,
        "date_posted": date_posted,
        "url": url,
        "application_method": app_method,
        "source": source,
        "category": category,
        "description": desc,
        "description_fenced": fence_untrusted_text("JOB_DESC", desc, max_chars=2400) if desc else "",
        "match_score": round(max(0.0, min(100.0, score)), 1),
        "score_breakdown": {
            "role": score_role,
            "skills": score_skills,
            "location": score_location,
            "experience": score_experience,
            "salary": score_salary,
        },
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "scam_flags": scam_flags,
        "recommendation_reason": "; ".join(reasons),
        "discovered_ts": float(raw_job.get("discovered_ts") or time.time()),
    }
    return rec


def deduplicate_and_rank_jobs(
    jobs: list[dict[str, Any]],
    *,
    category: str = "",
    location: str = "",
    min_salary_inr: int | None = None,
    max_exp_years: float | None = None,
    hide_scams: bool = False,
) -> list[dict[str, Any]]:
    """Deduplicate by dedupe_key, filter safely, and rank by scam-free status -> fit -> recency."""
    by_key: dict[str, dict[str, Any]] = {}
    for j in jobs:
        if not isinstance(j, dict):
            continue
        k = str(j.get("dedupe_key") or make_job_dedupe_key(j))
        prev = by_key.get(k)
        if prev is None or float(j.get("match_score") or 0) > float(prev.get("match_score") or 0):
            by_key[k] = j

    out: list[dict[str, Any]] = []
    cat_l = category.strip().lower()
    loc_l = location.strip().lower()
    for j in by_key.values():
        if hide_scams and j.get("scam_flags"):
            continue
        if cat_l and str(j.get("category") or "").lower() != cat_l:
            continue
        if loc_l and loc_l not in str(j.get("location") or "").lower():
            continue
        if min_salary_inr is not None:
            est = j.get("est_monthly_inr")
            if est is None or int(est) < int(min_salary_inr):
                continue
        if max_exp_years is not None:
            mexp = j.get("min_exp_years")
            if mexp is not None and float(mexp) > float(max_exp_years):
                continue
        out.append(j)

    out.sort(
        key=lambda x: (
            1 if x.get("scam_flags") else 0,
            -float(x.get("match_score") or 0.0),
            "" if not x.get("date_posted") else "0",
            -float(x.get("discovered_ts") or 0.0),
            str(x.get("date_posted") or ""),
        )
    )
    return out


def ingest_recruiter_email(
    email_text: str,
    *,
    sender: str = "",
    subject: str = "",
    profile: dict[str, Any] | None = None,
    memory: Any = None,
) -> dict[str, Any]:
    """Parse a user-supplied/local recruiter email into a scored, policy-safe job lead."""
    body = scrub_secrets(str(email_text or "").strip())
    if not body:
        return {"ok": False, "error": "Empty recruiter email text."}
    url_m = re.search(r"https://[^\s)>\"']+", body)
    title = subject.strip() or body.splitlines()[0][:80]
    company = sender.split("@", 1)[1].split(".", 1)[0].title() if "@" in sender else ""
    rec = score_and_enrich_job(
        {
            "title": title,
            "company": company,
            "location": "",
            "url": url_m.group(0) if url_m else "",
            "source": "recruiter_email",
            "application_method": "recruiter_email",
            "description": body,
        },
        profile=profile,
    )
    if memory is not None and hasattr(memory, "upsert_discovered_job"):
        memory.upsert_discovered_job(rec)
    return {"ok": True, "job": rec}


def ingest_user_job(
    raw_job: dict[str, Any],
    *,
    profile: dict[str, Any] | None = None,
    memory: Any = None,
) -> dict[str, Any]:
    """Score, validate against platform policy, and persist one job lead."""
    src = str(raw_job.get("source") or raw_job.get("platform") or "user_url").strip().lower()
    pol = check_platform_action(src, "read_user_provided")
    if not pol["allowed"]:
        return {"ok": False, "error": pol["reason"]}
    rec = score_and_enrich_job(raw_job, profile=profile)
    if memory is not None and hasattr(memory, "upsert_discovered_job"):
        ok, jid, msg = memory.upsert_discovered_job(rec)
        return {"ok": ok, "job_id": jid, "job": rec, "message": msg}
    return {"ok": True, "job": rec}
