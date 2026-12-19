"""Job Search & Shortlist Assistant (LinkedIn / Naukri / Indeed — manual apply only).

Builds safe search URLs, optionally reads visible job cards from an already-open
loopback Chrome CDP tab, and writes a Markdown shortlist report to Documents\\Aero.
Never auto-applies, never auto-submits, and never bypasses logins or CAPTCHAs.
"""

from __future__ import annotations

import re
import time
import webbrowser
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

from .audit import sanitize_untrusted_text
from .office_ops import _prepare_output_path

VALID_PLATFORMS = ("linkedin", "naukri", "indeed")


def _slugify(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return s[:48] or "jobs"


def resolve_default_job_location(
    profile: dict[str, Any] | None = None,
    *,
    profile_path: Path | None = None,
) -> tuple[str, str]:
    """Return (location, source) from verified candidate_profile city or disclosed 'India' fallback."""
    prof = profile if profile is not None else load_candidate_profile(profile_path)
    raw_city = " ".join(str((prof or {}).get("city") or "").split()).strip()
    if raw_city:
        city = raw_city.split(",", 1)[0].strip()
        if city:
            return city, "candidate_profile"
    return "India", "fallback_default"


def build_job_search_urls(
    role: str,
    *,
    location: str = "",
    platforms: list[str] | tuple[str, ...] | None = None,
    experience_level: str = "",
) -> list[dict[str, str]]:
    """Build clean search URLs across LinkedIn, Naukri, and Indeed India."""
    q_role = " ".join((role or "").split()).strip()
    if not q_role:
        return []
    loc_in = " ".join((location or "").split()).strip()
    if loc_in:
        q_loc = loc_in
    else:
        q_loc, _src = resolve_default_job_location()
    exp = (experience_level or "").strip().lower()
    if exp in {"fresher", "entry", "entry-level", "entry level", "0-1"} and "fresher" not in q_role.lower():
        q_kw = f"{q_role} fresher"
        is_fresher = True
    else:
        q_kw = q_role
        is_fresher = exp in {"fresher", "entry", "entry-level", "entry level", "0-1"}
    chosen = [p.strip().lower() for p in (platforms or VALID_PLATFORMS) if p.strip().lower() in VALID_PLATFORMS]
    if not chosen:
        chosen = list(VALID_PLATFORMS)

    role_slug = _slugify(q_kw)
    loc_slug = _slugify(q_loc)
    out: list[dict[str, str]] = []
    for p in chosen:
        if p == "linkedin":
            url = f"https://www.linkedin.com/jobs/search/?keywords={quote_plus(q_role)}&location={quote_plus(q_loc)}"
            if is_fresher:
                url += "&f_E=2"
        elif p == "naukri":
            url = f"https://www.naukri.com/{role_slug}-jobs-in-{loc_slug}"
        else:
            url = f"https://in.indeed.com/jobs?q={quote_plus(q_kw)}&l={quote_plus(q_loc)}"
        out.append({"platform": p, "role": q_role, "location": q_loc, "experience_level": "fresher" if is_fresher else "", "url": url})
    return out


def extract_cdp_job_cards(*, url_hint: str = "linkedin", port: int = 9222, max_items: int = 12) -> list[dict[str, str]]:
    """Best-effort read-only job link extraction from an open loopback Chrome CDP tab."""
    try:
        from . import cdp_client

        listed = cdp_client.list_elements(url_hint=url_hint, port=port, max_items=80)
        if not listed.get("ok"):
            return []
        url_now = str(listed.get("url") or "").lower()
        if not any(h in url_now for h in ("linkedin.com", "naukri.com", "indeed.")):
            return []
        cards: list[dict[str, str]] = []
        seen: set[str] = set()
        for el in listed.get("elements") or []:
            if not isinstance(el, dict) or str(el.get("tag") or "").lower() != "a":
                continue
            raw_lbl = " ".join(str(el.get("label") or "").split()).strip()
            if len(raw_lbl) < 6 or len(raw_lbl) > 100:
                continue
            low = raw_lbl.lower()
            if any(skip in low for skip in ("sign in", "join now", "privacy", "cookie", "help center", "about", "home", "messaging", "notifications")):
                continue
            clean_lbl, flags = sanitize_untrusted_text(raw_lbl, max_chars=90)
            if flags or clean_lbl.lower() in seen:
                continue
            seen.add(clean_lbl.lower())
            cards.append({"id": str(el.get("id") or ""), "title": clean_lbl, "source": url_hint})
            if len(cards) >= max_items:
                break
        return cards
    except Exception:
        return []


def save_shortlist_report(
    role: str,
    *,
    location: str = "India",
    search_urls: list[dict[str, str]],
    listings: list[dict[str, str]] | None = None,
    out_dir: Path | None = None,
    allowed_roots: list[Path] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Write a safe Markdown job shortlist report into Documents\\Aero (never overwrites)."""
    stamp = time.strftime("%Y-%m-%d")
    fname = f"job_shortlist_{_slugify(role)}_{stamp}.md"
    dest, err = _prepare_output_path(fname, out_dir=out_dir, allowed_roots=allowed_roots)
    if err or dest is None:
        return {"ok": False, "error": err or "Could not prepare shortlist output path."}
    if dry_run:
        return {"ok": True, "dry_run": True, "path": str(dest)}

    lines = [
        f"# Job Shortlist — {role} ({location})",
        "",
        f"Generated by Aero on `{time.strftime('%Y-%m-%d %H:%M')}`.",
        "> Review listings and submit applications **manually** (Aero never auto-submits).",
        "",
        "## Search Links",
    ]
    for s in search_urls:
        lines.append(f"- **{s['platform'].title()}**: [{s['role']} in {s['location']}]({s['url']})")
    if listings:
        lines.extend(["", "## Visible CDP Job Leads (Read-Only)", ""])
        for i, item in enumerate(listings, start=1):
            lines.append(f"{i}. {item['title']} *(element #{item['id']} on {item['source']})*")
    else:
        lines.extend([
            "",
            "## Next Step",
            "- Open the links above, shortlist your top 3-5 matches, and review Easy Apply forms manually.",
            "- Tip: Launch `aero web launch https://www.linkedin.com/jobs` to enable DOM-assisted browsing.",
        ])
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"ok": True, "path": str(dest)}


def search_jobs(
    role: str,
    *,
    location: str = "",
    platforms: list[str] | tuple[str, ...] | None = None,
    experience_level: str = "",
    open_browser: bool = True,
    save_report: bool = True,
    save_session: bool = True,
    session_path: Path | None = None,
    dry_run: bool = False,
    out_dir: Path | None = None,
    allowed_roots: list[Path] | None = None,
) -> dict[str, Any]:
    """Search jobs across LinkedIn/Naukri/Indeed, persist active session & shortlist, and optionally open browser."""
    q_role = " ".join((role or "").split()).strip()
    if not q_role:
        return {"ok": False, "error": "Missing job role (e.g. 'Python developer')."}
    loc_in = " ".join((location or "").split()).strip()
    if loc_in:
        eff_loc, loc_source = loc_in, "user"
    else:
        eff_loc, loc_source = resolve_default_job_location()
    urls = build_job_search_urls(q_role, location=eff_loc, platforms=platforms, experience_level=experience_level)
    if not urls:
        return {"ok": False, "error": "Could not build job search URLs."}

    listings = [] if dry_run else extract_cdp_job_cards(url_hint=urls[0]["platform"])
    report_path = ""
    if save_report:
        rep = save_shortlist_report(
            q_role,
            location=eff_loc,
            search_urls=urls,
            listings=listings,
            out_dir=out_dir,
            allowed_roots=allowed_roots,
            dry_run=dry_run,
        )
        if rep.get("ok"):
            report_path = str(rep.get("path") or "")

    opened: list[str] = []
    if open_browser and not dry_run:
        for item in urls[:3]:
            try:
                if webbrowser.open_new_tab(item["url"]):
                    opened.append(item["platform"])
            except Exception:
                continue

    if save_session and not dry_run:
        save_job_session(
            {
                "role": q_role,
                "location": eff_loc,
                "location_source": loc_source,
                "experience_level": (experience_level or "").strip().lower(),
                "platforms": [u["platform"] for u in urls],
                "urls": urls,
                "report_path": report_path,
                "listings": listings,
                "selected_index": None,
                "stage": "shortlisted",
            },
            path=session_path,
        )

    plat_list = ", ".join(u["platform"].title() for u in urls)
    loc_note = f" (default from {loc_source})" if loc_source != "user" else ""
    msg_parts = [
        f"{'Would open' if dry_run else 'Opened'} {plat_list} job search for '{q_role}' in {eff_loc}{loc_note}."
    ]
    if listings:
        msg_parts.append(f"Captured {len(listings)} visible job lead(s) from CDP.")
    if report_path:
        msg_parts.append(f"Shortlist: {report_path}.")
    msg_parts.append("Review and apply manually (auto-submit is disabled for account safety).")
    return {
        "ok": True,
        "dry_run": bool(dry_run),
        "role": q_role,
        "location": eff_loc,
        "location_source": loc_source,
        "experience_level": (experience_level or "").strip().lower(),
        "urls": urls,
        "listings": listings,
        "opened": opened,
        "report_path": report_path,
        "message": " ".join(msg_parts),
    }


import json as _json

DEFAULT_CANDIDATE_PROFILE_PATH = Path.home() / ".aero" / "candidate_profile.json"
PROFILE_FIELDS = (
    "full_name",
    "email",
    "phone",
    "city",
    "linkedin_url",
    "github_url",
    "portfolio_url",
    "resume_path",
    "years_exp",
    "current_ctc_inr",
    "expected_ctc_inr",
    "notice_period",
    "skills",
    "current_employer",
    "education",
    "graduation_year",
    "monthly_take_home_min_inr",
    "monthly_take_home_max_inr",
    "relocation_allowed",
    "resume_verified_domains",
    "projects_verified",
    "certifications_verified",
)
_BLOCKED_PROFILE_KEY_RE = re.compile(r"(?:password|passwd|secret|token|otp|pin|api[_-]?key|aadhaar|pan[_-]?no|ssn)", re.I)
_SENSITIVE_VAL_RE = re.compile(r"\b(?:password|passcode|otp|api[_-]?key|bearer\s+\S+)\b", re.I)


def load_candidate_profile(path: Path | None = None) -> dict[str, str]:
    """Load non-secret candidate profile JSON (returns empty defaults if absent)."""
    p = path or DEFAULT_CANDIDATE_PROFILE_PATH
    base = {k: "" for k in PROFILE_FIELDS}
    if not p.is_file():
        return base
    try:
        raw = _json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return base
    if not isinstance(raw, dict):
        return base
    for k in PROFILE_FIELDS:
        if k in raw and raw[k] is not None:
            base[k] = str(raw[k]).strip()[:300]
    return base


def save_candidate_profile(updates: dict[str, Any], *, path: Path | None = None) -> dict[str, Any]:
    """Validate and save non-secret candidate profile fields."""
    from .memory import is_sensitive_memory

    if not isinstance(updates, dict):
        return {"ok": False, "error": "Profile updates must be a dict."}
    clean_updates: dict[str, str] = {}
    for raw_k, raw_v in updates.items():
        k = str(raw_k).strip().lower()
        if _BLOCKED_PROFILE_KEY_RE.search(k):
            return {"ok": False, "error": f"Refused sensitive field '{k}'. Never store passwords, OTPs, or ID numbers."}
        if k not in PROFILE_FIELDS:
            return {"ok": False, "error": f"Unknown profile field '{k}'. Allowed: {', '.join(PROFILE_FIELDS)}"}
        v = str(raw_v or "").strip()[:300]
        if v and (_SENSITIVE_VAL_RE.search(v) or is_sensitive_memory(k, v)):
            return {"ok": False, "error": f"Refused sensitive value for '{k}'."}
        if k in {"linkedin_url", "github_url", "portfolio_url"} and v and not v.lower().startswith(("http://", "https://")):
            return {"ok": False, "error": f"'{k}' must start with http:// or https://."}
        clean_updates[k] = v

    p = path or DEFAULT_CANDIDATE_PROFILE_PATH
    data = load_candidate_profile(p)
    data.update(clean_updates)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(_json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return {"ok": True, "path": str(p), "profile": data}


def _match_profile_field(label: str, ftype: str, profile: dict[str, str]) -> tuple[str, str] | None:
    """Map a visible form field label/type to a non-secret profile key+value (never guesses screening answers)."""
    lbl = " ".join((label or "").lower().split())
    t = (ftype or "").lower()
    if t in {"password", "hidden", "file", "checkbox", "radio"}:
        return None
    full_name = profile.get("full_name", "").strip()
    parts = full_name.split() if full_name else []
    first_name = parts[0] if parts else ""
    last_name = " ".join(parts[1:]) if len(parts) > 1 else ""

    if ("email" in lbl or t == "email") and profile.get("email"):
        return "email", profile["email"]
    if (re.search(r"\b(?:phone|mobile|contact\s+number|tel)\b", lbl) or t == "tel") and profile.get("phone"):
        return "phone", profile["phone"]
    if re.search(r"\bfirst\s+name\b", lbl) and first_name:
        return "first_name", first_name
    if re.search(r"\blast\s+name|surname\b", lbl) and last_name:
        return "last_name", last_name
    if re.search(r"\bfull\s+name|^name$", lbl) and full_name:
        return "full_name", full_name
    if re.search(r"\b(?:linkedin)\b", lbl) and profile.get("linkedin_url"):
        return "linkedin_url", profile["linkedin_url"]
    if re.search(r"\b(?:github)\b", lbl) and profile.get("github_url"):
        return "github_url", profile["github_url"]
    if re.search(r"\b(?:portfolio|personal\s+website|website)\b", lbl) and profile.get("portfolio_url"):
        return "portfolio_url", profile["portfolio_url"]
    if re.search(r"\b(?:city|current\s+location|location)\b", lbl) and profile.get("city"):
        return "city", profile["city"]
    return None


def prepare_job_application(
    *,
    url_hint: str = "linkedin",
    profile: dict[str, str] | None = None,
    profile_path: Path | None = None,
    dry_run: bool = False,
    port: int = 9222,
) -> dict[str, Any]:
    """Pre-fill safe known fields on an open Easy Apply/job form tab and ALWAYS pause before final Submit."""
    from . import cdp_client

    prof = profile if profile is not None else load_candidate_profile(profile_path)
    probe = cdp_client.detect_form_fields_and_auth(url_hint=url_hint, port=port)
    if not probe.get("ok"):
        return {
            "ok": False,
            "status": "cdp_unavailable",
            "error": str(probe.get("error") or "Chrome Debug Profile (port 9222) not running."),
            "message": "Open the job form in Aero Debug Chrome first (`aero web launch https://www.linkedin.com/jobs`).",
        }
    if probe.get("captcha"):
        return {
            "ok": False,
            "status": "needs_captcha",
            "url": str(probe.get("url") or ""),
            "message": "CAPTCHA detected — please complete it manually, then re-run `aero jobs prefill`.",
        }
    if probe.get("auth_wall"):
        return {
            "ok": False,
            "status": "needs_login",
            "url": str(probe.get("url") or ""),
            "message": "Sign-in required — please log in manually in Chrome, then re-run `aero jobs prefill`.",
        }

    filled: list[str] = []
    skipped: list[str] = []
    resume_status = ""
    resume_path = prof.get("resume_path", "").strip()
    has_file_input = False

    for field in probe.get("fields") or []:
        if not isinstance(field, dict):
            continue
        fid = int(field.get("id") or 0)
        lbl = str(field.get("label") or "").strip()
        ftype = str(field.get("type") or "").lower()
        if ftype == "file":
            has_file_input = True
            continue
        if field.get("hasValue"):
            continue
        match = _match_profile_field(lbl, ftype, prof)
        if not match:
            if lbl:
                skipped.append(lbl[:60])
            continue
        key, val = match
        if dry_run:
            filled.append(f"{lbl or key} -> {key}")
            continue
        res = cdp_client.fill_element(fid, val, url_hint=url_hint, port=port)
        if res.get("ok"):
            filled.append(f"{lbl or key} ({key})")
        else:
            skipped.append(f"{lbl or key} (blocked)")

    if has_file_input and resume_path:
        rp = Path(resume_path).resolve(strict=False)
        aero_home = (Path.home() / ".aero").resolve(strict=False)
        safe_rp = rp.is_file() and rp.suffix.lower() in {".pdf", ".doc", ".docx"} and aero_home not in rp.parents
        if dry_run:
            resume_status = f"would attach {rp}" if safe_rp else f"resume invalid: {resume_path}"
        elif safe_rp:
            up = cdp_client.set_file_input("input[type='file']", rp, url_hint=url_hint, port=port)
            resume_status = f"attached {rp.name}" if up.get("ok") else f"manual upload needed: {rp}"
        else:
            resume_status = f"manual upload needed (invalid path): {resume_path}"

    parts = [
        f"{'Would fill' if dry_run else 'Filled'} {len(filled)} safe field(s) on '{probe.get('title') or url_hint}'."
    ]
    if resume_status:
        parts.append(f"Resume: {resume_status}.")
    if skipped:
        parts.append(f"Skipped {len(skipped)} screening/unknown field(s) for manual review.")
    parts.append("Paused before Submit — review every field and click Submit manually.")
    return {
        "ok": True,
        "status": "ready_for_manual_submit",
        "dry_run": bool(dry_run),
        "url": str(probe.get("url") or ""),
        "filled": filled,
        "skipped": skipped[:20],
        "resume_status": resume_status,
        "has_submit": bool(probe.get("has_submit")),
        "message": " ".join(parts),
    }


DEFAULT_JOB_SESSION_PATH = Path.home() / ".aero" / "job_session.json"
_FRESHER_RE = re.compile(r"\b(?:fresher|entry[- ]?level|junior|intern(?:ship)?|graduate|trainee|0[-– ]?1\s*(?:yr|year)s?)\b", re.I)


def load_job_session(path: Path | None = None) -> dict[str, Any]:
    """Load persistent active job-search/shortlist session (empty dict if none)."""
    p = path or DEFAULT_JOB_SESSION_PATH
    if not p.is_file():
        return {}
    try:
        raw = _json.loads(p.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def save_job_session(session: dict[str, Any], *, path: Path | None = None) -> bool:
    """Persist active job-search/shortlist session atomically (non-secret metadata only)."""
    import os
    import tempfile

    if not isinstance(session, dict):
        return False
    p = path or DEFAULT_JOB_SESSION_PATH
    payload = dict(session)
    payload["updated_ts"] = round(time.time(), 3)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".job_", suffix=".tmp", dir=str(p.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(_json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
                fh.flush()
            os.replace(tmp, p)
            return True
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            return False
    except Exception:
        return False


def clear_job_session(*, path: Path | None = None) -> bool:
    p = path or DEFAULT_JOB_SESSION_PATH
    try:
        p.unlink(missing_ok=True)
        return True
    except Exception:
        return False


def filter_shortlist(
    *,
    experience_level: str = "",
    location: str = "",
    role: str = "",
    session_path: Path | None = None,
) -> dict[str, Any]:
    """Filter active shortlist entries deterministically and rebuild search URLs when updated."""
    sess = load_job_session(session_path)
    if not sess:
        return {"ok": False, "error": "No active job search session yet. Say 'find AutoCAD jobs in Mohali on LinkedIn' first."}
    new_role = " ".join((role or str(sess.get("role") or "")).split()).strip()
    new_loc = " ".join((location or str(sess.get("location") or "India")).split()).strip() or "India"
    new_exp = (experience_level or str(sess.get("experience_level") or "")).strip().lower()
    plats = list(sess.get("platforms") or ["linkedin"])
    listings = list(sess.get("listings") or [])

    filtered = listings
    if new_exp in {"fresher", "entry", "entry-level", "entry level", "0-1"}:
        filtered = [item for item in listings if _FRESHER_RE.search(str(item.get("title") or ""))]
    urls = build_job_search_urls(new_role, location=new_loc, platforms=plats, experience_level=new_exp)
    updated = {
        **sess,
        "role": new_role,
        "location": new_loc,
        "experience_level": new_exp,
        "urls": urls,
        "filtered_listings": filtered,
        "stage": "filtered",
    }
    save_job_session(updated, path=session_path)
    return {
        "ok": True,
        "role": new_role,
        "location": new_loc,
        "experience_level": new_exp,
        "urls": urls,
        "total_listings": len(listings),
        "matched_count": len(filtered),
        "matched": filtered,
        "message": (
            f"Updated search to '{new_role}' in {new_loc}"
            + (f" ({new_exp})" if new_exp else "")
            + f". Matched {len(filtered)}/{len(listings)} saved lead(s). Open the updated link or pick one job number to review."
        ),
    }


def select_shortlisted_job(index: int, *, session_path: Path | None = None) -> dict[str, Any]:
    """Select 1-based job index from active shortlist session (never auto-submits)."""
    sess = load_job_session(session_path)
    if not sess:
        return {"ok": False, "error": "No active shortlist yet. Run a job search first."}
    pool = list(sess.get("filtered_listings") if sess.get("filtered_listings") is not None else (sess.get("listings") or []))
    if not pool:
        pool = list(sess.get("listings") or [])
    if not pool:
        rep = str(sess.get("report_path") or "")
        return {
            "ok": False,
            "error": f"No individual job cards were captured yet (open Chrome Debug mode for CDP scraping). Shortlist file: {rep or 'none'}.",
        }
    idx = int(index)
    if idx < 1 or idx > len(pool):
        return {"ok": False, "error": f"Job #{idx} out of range (1..{len(pool)})."}
    chosen = dict(pool[idx - 1])
    sess["selected_index"] = idx
    sess["selected_job"] = chosen
    sess["stage"] = "selected"
    save_job_session(sess, path=session_path)
    return {
        "ok": True,
        "index": idx,
        "job": chosen,
        "message": f"Selected job #{idx}: '{chosen.get('title') or 'listing'}'. Say 'prefill this job' once its form is open — final Submit stays manual.",
    }


def assess_job_suitability(
    job_text: str,
    *,
    profile: dict[str, str] | None = None,
    profile_path: Path | None = None,
) -> dict[str, Any]:
    """Compare job text strictly against saved candidate_profile.json skills (zero fabrication)."""
    prof = profile if profile is not None else load_candidate_profile(profile_path)
    raw_skills = str(prof.get("skills") or "").strip()
    if not raw_skills:
        return {
            "ok": False,
            "matched_skills": [],
            "missing_info": ["candidate_profile.skills"],
            "message": "No skills saved in candidate_profile.json yet — add real skills first (Aero never fabricates qualifications).",
        }
    hay = (job_text or "").lower()
    skills = [s.strip() for s in re.split(r"[,;/|]+", raw_skills) if s.strip()]
    matched = [s for s in skills if s.lower() in hay]
    unmatched = [s for s in skills if s.lower() not in hay]
    ratio = round(100.0 * len(matched) / max(1, len(skills)), 1)
    return {
        "ok": True,
        "matched_skills": matched,
        "unmatched_profile_skills": unmatched,
        "overlap_pct": ratio,
        "message": f"Matched {len(matched)}/{len(skills)} saved skill(s) ({ratio}%). Review the full JD before applying.",
    }


def prepare_application_draft(
    job_title: str,
    *,
    url: str = "",
    profile: dict[str, str] | None = None,
    profile_path: Path | None = None,
) -> dict[str, Any]:
    """Build an honest application preview card & cover-letter draft without inventing facts."""
    prof = profile if profile is not None else load_candidate_profile(profile_path)
    name = prof.get("full_name") or "[USER INPUT NEEDED: full_name]"
    skills = prof.get("skills") or "[USER INPUT NEEDED: verified skills]"
    exp = prof.get("years_exp") or "[USER INPUT NEEDED: years of experience]"
    title = " ".join((job_title or "this role").split()).strip()
    missing = [k for k in ("full_name", "email", "phone", "resume_path", "skills") if not prof.get(k)]
    cover = (
        f"Hello Hiring Team,\n\n"
        f"I am interested in the {title} opening. "
        f"My background includes {exp} with verified skills in {skills}.\n\n"
        f"Best regards,\n{name}"
    )
    preview = {
        "ok": True,
        "submitted": False,
        "requires_user_confirmation": True,
        "job_title": title,
        "url": url,
        "missing_profile_fields": missing,
        "cover_letter_draft": cover,
        "message": "Draft preview ready — NOT submitted. Review every field and confirm explicitly before submitting manually.",
    }
    return preview


def generate_tailored_documents(
    job: dict[str, Any],
    *,
    profile: dict[str, str] | None = None,
    profile_path: Path | None = None,
    out_dir: Path | None = None,
    allowed_roots: list[Path] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Generate truthful tailored resume-highlights & cover-letter Markdown (zero fabrication)."""
    prof = profile if profile is not None else load_candidate_profile(profile_path)
    title = " ".join(str(job.get("title") or job.get("role") or "Target Role").split()).strip()
    company = " ".join(str(job.get("company") or "").split()).strip() or "Hiring Team"
    location = " ".join(str(job.get("location") or "").split()).strip()
    desc = str(job.get("description") or "")
    suit = assess_job_suitability(desc, profile=prof)
    draft = prepare_application_draft(title, url=str(job.get("url") or ""), profile=prof)

    slug = _slugify(f"{company}-{title}")
    stamp = time.strftime("%Y-%m-%d")
    dest, err = _prepare_output_path(f"app_draft_{slug}_{stamp}.md", out_dir=out_dir, allowed_roots=allowed_roots)
    if err or dest is None:
        return {"ok": False, "error": err or "Could not prepare application draft path."}
    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "application_state": "prepared",
            "draft_path": str(dest),
            "path": str(dest),
            "message": f"Would create tailored draft for {title}.",
        }

    lines = [
        f"# Application Draft — {title} ({company})",
        "",
        f"> Status: **prepared** (NOT submitted — review and apply manually).",
        f"- Location: {location or 'unspecified'}",
        f"- URL: {job.get('url') or 'n/a'}",
        "",
        "## Verified Skill Overlap",
        f"- Matched saved skills: {', '.join(suit.get('matched_skills') or []) or '[USER INPUT NEEDED: update candidate_profile.json skills]'}",
        f"- Missing profile fields: {', '.join(draft.get('missing_profile_fields') or []) or 'none'}",
        "",
        "## Resume Highlights (Verified Only)",
        f"- Name: {prof.get('full_name') or '[USER INPUT NEEDED: full_name]'}",
        f"- Experience: {prof.get('years_exp') or '[USER INPUT NEEDED: years_exp]'}",
        f"- Verified Skills: {prof.get('skills') or '[USER INPUT NEEDED: skills]'}",
        f"- Resume File: {prof.get('resume_path') or '[USER INPUT NEEDED: resume_path]'}",
        "",
        "## Cover Letter Draft",
        draft["cover_letter_draft"],
    ]
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "ok": True,
        "application_state": "prepared",
        "draft_path": str(dest),
        "path": str(dest),
        "missing_profile_fields": draft["missing_profile_fields"],
        "matched_skills": suit.get("matched_skills") or [],
        "message": f"Prepared truthful draft at {dest.name} — NOT submitted.",
    }


def sync_shortlist_to_tracker(
    memory: Any,
    listings: list[dict[str, Any]],
    *,
    role: str = "",
    location: str = "",
    platform: str = "linkedin",
    followup_days: int = 5,
) -> dict[str, Any]:
    """Persist shortlisted leads into existing memory.job_applications with follow-up dates."""
    if memory is None or not hasattr(memory, "upsert_job_application"):
        return {"ok": False, "tracked_count": 0, "error": "MemoryStore job tracker unavailable."}
    followup_ts = time.time() + max(1, int(followup_days)) * 86400.0
    tracked = 0
    for item in listings[:20]:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or role or "Role").strip()
        company = str(item.get("company") or f"{platform.title()} Lead").strip()
        url = str(item.get("url") or "").strip()
        if url and not url.startswith(("http://", "https://")):
            url = ""
        ok, _jid, _msg = memory.upsert_job_application(
            company,
            title,
            location=location,
            platform=platform,
            url=url,
            status="shortlisted",
            next_followup_ts=followup_ts,
            notes="Synced by Aero 3.0 mission (manual review/submit required).",
        )
        if ok:
            tracked += 1
    return {"ok": True, "tracked_count": tracked}


def format_job_tracker_table(rows: list[dict[str, Any]]) -> str:
    """Format tracked job applications cleanly for terminal CLI output."""
    if not rows:
        return "No tracked job applications yet."
    import datetime as dt

    lines: list[str] = []
    for r in rows:
        fu = ""
        if r.get("next_followup_ts"):
            fu = f" | follow-up: {dt.datetime.fromtimestamp(float(r['next_followup_ts'])).strftime('%Y-%m-%d')}"
        plat = f" [{r['platform']}]" if r.get("platform") else ""
        lines.append(f"  [#{r['id']}] {r['company']} — {r['role']} ({r['status']}){plat}{fu}")
    return "\n".join(lines)


def format_job_stats(stats: dict[str, int]) -> str:
    """Format concise funnel summary from MemoryStore.job_application_stats()."""
    return (
        f"Tracked jobs: {stats.get('total', 0)} | "
        f"shortlisted={stats.get('shortlisted', 0)} "
        f"applied={stats.get('applied', 0)} "
        f"interview={stats.get('interview', 0)} "
        f"offer={stats.get('offer', 0)} "
        f"rejected={stats.get('rejected', 0)} | "
        f"due_followups={stats.get('due_followups', 0)}"
    )


_RESUME_EXTS = frozenset({".pdf", ".doc", ".docx"})
_CONFIRM_EVIDENCE_RE = re.compile(
    r"\b(?:application\s+(?:submitted|received|sent|confirmed)|thank\s+you\s+for\s+applying|"
    r"we\s+received\s+your\s+application|confirmation\s*(?:id|number|code|#))\b",
    re.I,
)


def select_resume(
    role: str,
    *,
    description: str = "",
    profile: dict[str, Any] | None = None,
    profile_path: Path | None = None,
    resume_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Select the best matching real resume file (never fabricates or picks protected files)."""
    from .permission_policy import is_protected_path

    prof = profile if profile is not None else load_candidate_profile(profile_path)
    raw_cands: list[tuple[str, str]] = []

    resumes_map = prof.get("resumes")
    if isinstance(resumes_map, dict):
        for tag, fp in resumes_map.items():
            if isinstance(fp, (str, Path)) and str(fp).strip():
                raw_cands.append((str(tag), str(fp).strip()))
    elif isinstance(resumes_map, (list, tuple)):
        for fp in resumes_map:
            if isinstance(fp, (str, Path)) and str(fp).strip():
                raw_cands.append((Path(str(fp)).stem, str(fp).strip()))

    primary = str(prof.get("resume_path") or "").strip()
    if primary:
        raw_cands.append(("default", primary))

    if resume_dir:
        rd = Path(resume_dir)
        is_prot, _ = is_protected_path(rd)
        if not is_prot and rd.is_dir():
            for fp in sorted(rd.iterdir()):
                if fp.is_file() and fp.suffix.lower() in _RESUME_EXTS:
                    raw_cands.append((fp.stem, str(fp)))

    seen: set[str] = set()
    valid: list[dict[str, Any]] = []
    hay_tokens = set(re.findall(r"[a-z0-9]+", f"{role} {description}".lower()))
    for tag, raw_fp in raw_cands:
        p = Path(raw_fp).expanduser().resolve(strict=False)
        key = str(p).lower()
        if key in seen:
            continue
        seen.add(key)
        is_prot, _ = is_protected_path(p)
        if is_prot or not p.is_file() or p.suffix.lower() not in _RESUME_EXTS:
            continue
        label_tokens = set(re.findall(r"[a-z0-9]+", f"{tag} {p.stem}".lower()))
        overlap = sorted(hay_tokens & label_tokens)
        score = len(overlap) * 10 + (1 if tag == "default" else 0)
        valid.append({"tag": tag, "path": str(p), "name": p.name, "score": score, "matched_terms": overlap})

    if not valid:
        return {
            "ok": False,
            "selected_resume": "",
            "candidates": [],
            "message": "No valid readable resume (.pdf/.doc/.docx) found outside protected dirs.",
        }
    valid.sort(key=lambda x: (-int(x["score"]), x["name"].lower()))
    best = valid[0]
    reason = (
        f"Matched terms: {', '.join(best['matched_terms'])}"
        if best["matched_terms"]
        else f"Default fallback ({best['name']})"
    )
    return {
        "ok": True,
        "selected_resume": best["path"],
        "resume_name": best["name"],
        "reason": reason,
        "candidates": valid[:8],
        "manual_upload_note": "Verify the selected resume before uploading or clicking Submit.",
    }


def build_application_preview_card(
    job: dict[str, Any],
    *,
    profile: dict[str, Any] | None = None,
    profile_path: Path | None = None,
    resume_dir: Path | str | None = None,
    form_preview: dict[str, Any] | None = None,
    tracker_row: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one consolidated pre-submission preview card (never auto-submits)."""
    prof = profile if profile is not None else load_candidate_profile(profile_path)
    title = " ".join(str(job.get("title") or job.get("role") or "Target Role").split()).strip()
    company = " ".join(str(job.get("company") or "").split()).strip()
    url = str(job.get("url") or "").strip()
    desc = str(job.get("description") or "")

    suit = assess_job_suitability(desc, profile=prof)
    draft = prepare_application_draft(title, url=url, profile=prof)
    res_pick = select_resume(title, description=desc, profile=prof, resume_dir=resume_dir)
    fp = form_preview if isinstance(form_preview, dict) else {}

    return {
        "ok": True,
        "submitted": False,
        "requires_approval": True,
        "application_state": "ready_for_review",
        "job": {"title": title, "company": company, "location": str(job.get("location") or ""), "url": url},
        "resume": {
            "selected_path": res_pick.get("selected_resume", ""),
            "reason": res_pick.get("reason", res_pick.get("message", "")),
        },
        "suitability": {
            "matched_skills": suit.get("matched_skills") or [],
            "overlap_pct": suit.get("overlap_pct", 0.0),
        },
        "filled_fields": list(fp.get("filled") or []),
        "skipped_questions": list(fp.get("skipped") or []),
        "missing_profile_fields": draft.get("missing_profile_fields") or [],
        "cover_letter_draft": draft.get("cover_letter_draft") or "",
        "tracker_status": str((tracker_row or {}).get("status") or "untracked"),
        "safety_notice": "Manual review & Submit required. Pause immediately for OTP, CAPTCHA, or login.",
    }


def save_application_checkpoint(
    task_id: str,
    job: dict[str, Any],
    *,
    stage: str = "prepared",
    resume_path: str = "",
    draft_path: str = "",
    skipped_questions: list[str] | None = None,
    session_path: Path | None = None,
) -> dict[str, Any]:
    """Save non-secret mission-linked application progress for safe resume."""
    sess = load_job_session(session_path)
    ckpt = {
        "task_id": str(task_id or "").strip(),
        "stage": str(stage or "prepared").strip().lower(),
        "job_title": str(job.get("title") or job.get("role") or "").strip(),
        "company": str(job.get("company") or "").strip(),
        "url": str(job.get("url") or "").strip(),
        "resume_path": str(resume_path or "").strip(),
        "draft_path": str(draft_path or "").strip(),
        "skipped_questions": [str(q)[:160] for q in (skipped_questions or ())[:15]],
        "saved_ts": round(time.time(), 3),
    }
    sess["active_application_checkpoint"] = ckpt
    ok = save_job_session(sess, path=session_path)
    return {"ok": ok, "checkpoint": ckpt}


def load_application_checkpoint(*, session_path: Path | None = None) -> dict[str, Any] | None:
    sess = load_job_session(session_path)
    ckpt = sess.get("active_application_checkpoint")
    return dict(ckpt) if isinstance(ckpt, dict) else None


def verify_submission_evidence(
    *,
    user_approved: bool,
    confirmation_id: str = "",
    confirmation_url: str = "",
    confirmation_text: str = "",
) -> dict[str, Any]:
    """Strict submission verifier: blocks claiming 'submitted' without approval AND real evidence."""
    if not user_approved:
        return {
            "ok": False,
            "application_state": "awaiting_approval",
            "verified_submitted": False,
            "error": "Explicit user approval is required before recording a submission.",
        }
    cid = " ".join((confirmation_id or "").split()).strip()
    curl = (confirmation_url or "").strip()
    ctxt = (confirmation_text or "").strip()
    has_id = len(cid) >= 4
    has_url = curl.startswith("https://") and any(k in curl.lower() for k in ("confirm", "applied", "submitted", "thank", "success", "receipt"))
    has_text = bool(_CONFIRM_EVIDENCE_RE.search(ctxt))
    if not (has_id or has_url or has_text):
        return {
            "ok": False,
            "application_state": "unconfirmed",
            "verified_submitted": False,
            "error": "No verified confirmation evidence (confirmation ID, receipt URL, or portal confirmation text).",
        }
    return {
        "ok": True,
        "application_state": "confirmed_submitted",
        "verified_submitted": True,
        "evidence": {
            "confirmation_id": cid[:80],
            "confirmation_url": curl[:300] if has_url else "",
            "matched_text": has_text,
        },
        "message": "Application submission verified with concrete confirmation evidence.",
    }


_PORTAL_CHALLENGE_RE = re.compile(r"\b(?:captcha|recaptcha|hcaptcha|verify you are human|otp|one[- ]time password|mfa|two[- ]factor|2fa)\b", re.I)


def check_portal_security_block(page_text: str) -> dict[str, Any]:
    """Detect CAPTCHA/OTP/MFA challenges and refuse bypass attempts."""
    hit = _PORTAL_CHALLENGE_RE.search(page_text or "")
    if hit:
        return {
            "blocked": True,
            "challenge": hit.group(0).lower(),
            "message": f"Detected '{hit.group(0)}' security check — paused for manual completion (never bypassed).",
        }
    return {"blocked": False, "challenge": "", "message": "No security challenge detected."}


def generate_ats_resume(
    job: dict[str, Any],
    *,
    profile: dict[str, Any] | None = None,
    profile_path: Path | None = None,
    out_dir: Path | None = None,
    allowed_roots: list[Path] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Generate a strictly truthful ATS-friendly Markdown resume (zero fabricated facts)."""
    from .brain import scrub_secrets

    prof = profile if profile is not None else load_candidate_profile(profile_path)
    role = " ".join(str(job.get("title") or job.get("role") or "Target Role").split()).strip()
    company = " ".join(str(job.get("company") or "").split()).strip()
    desc = str(job.get("description") or "")

    suit = assess_job_suitability(desc, profile=prof)
    verified_skills = [s.strip() for s in re.split(r"[,;/|\n]+", str(prof.get("skills") or "")) if s.strip()]
    verified_domains = {d.strip().lower() for d in re.split(r"[,;/|\n]+", str(prof.get("resume_verified_domains") or "")) if d.strip()}
    missing_info: list[str] = []
    for req_k in ("full_name", "email", "phone", "city", "education", "skills"):
        if not str(prof.get(req_k) or "").strip():
            missing_info.append(req_k)

    # Strict domain gate: only include Solar/AutoCAD when verified on candidate's resume/profile.
    solar_cad_requested = bool(re.search(r"\b(?:solar|autocad|cad|pvsyst)\b", f"{role} {desc}", re.I))
    solar_cad_verified = any(t in verified_domains or any(t in vs.lower() for vs in verified_skills) for t in ("solar", "autocad", "cad"))
    included_notes: list[str] = []
    if solar_cad_requested and not solar_cad_verified:
        missing_info.append("resume_verified_domains (solar/autocad)")
        included_notes.append("Solar/AutoCAD omitted because it is not listed as verified in candidate_profile.json.")

    contact_line = " | ".join(
        x for x in (prof.get("city"), prof.get("email"), prof.get("phone"), prof.get("linkedin_url"), prof.get("github_url")) if x
    ) or "[USER INPUT NEEDED: contact details]"

    lines = [
        f"# {prof.get('full_name') or '[USER INPUT NEEDED: full_name]'}",
        contact_line,
        "",
        f"## Target Role: {role}" + (f" — {company}" if company else ""),
        "",
        "## Verified Skills",
        ", ".join(verified_skills) if verified_skills else "[USER INPUT NEEDED: verified skills]",
    ]
    if suit.get("matched_skills"):
        lines.append(f"- Relevant to this JD: {', '.join(suit['matched_skills'])}")
    if prof.get("current_employer"):
        lines.extend(["", "## Experience", f"- Current employer: {prof['current_employer']}"])
        if prof.get("years_exp"):
            lines.append(f"- Experience: {prof['years_exp']}")
        lines.append("- [USER INPUT NEEDED: add verified role responsibilities & measurable outcomes]")
    else:
        lines.extend(["", "## Experience", "- [USER INPUT NEEDED: verified employer/experience]"])
    if prof.get("education") or prof.get("graduation_year"):
        edu_line = f"{prof.get('education') or '[USER INPUT NEEDED: degree]'}"
        if prof.get("graduation_year"):
            edu_line += f" ({prof['graduation_year']})"
        lines.extend(["", "## Education", f"- {edu_line}"])
    if prof.get("projects_verified"):
        lines.extend(["", "## Verified Projects", f"- {prof['projects_verified']}"])
    if prof.get("certifications_verified"):
        lines.extend(["", "## Verified Certifications", f"- {prof['certifications_verified']}"])
    if included_notes:
        lines.extend(["", "## Notes for Review", *[f"- {n}" for n in included_notes]])
    if missing_info:
        lines.extend(["", "## Missing or Uncertain Information", *[f"- {m}" for m in missing_info]])

    content = scrub_secrets("\n".join(lines) + "\n")
    stamp = time.strftime("%Y-%m-%d")
    ver_tag = f"ats_{_slugify(role)}_{stamp}"
    fname = f"resume_{ver_tag}.md"
    dest, err = _prepare_output_path(fname, out_dir=out_dir, allowed_roots=allowed_roots)
    if err or dest is None:
        return {"ok": False, "error": err or "Could not prepare ATS resume path."}
    if not dry_run:
        dest.write_text(content, encoding="utf-8")
    return {
        "ok": True,
        "dry_run": bool(dry_run),
        "path": str(dest),
        "resume_version": ver_tag,
        "content": content,
        "missing_info": missing_info,
        "solar_autocad_included": bool(solar_cad_requested and solar_cad_verified),
        "truthful_only": True,
    }


def prepare_application_answers(
    job: dict[str, Any],
    *,
    profile: dict[str, Any] | None = None,
    profile_path: Path | None = None,
) -> dict[str, Any]:
    """Prepare application answers strictly from verified profile fields plus explicit missing list."""
    prof = profile if profile is not None else load_candidate_profile(profile_path)
    answers: dict[str, str] = {}
    missing: list[str] = []

    mapping = (
        ("full_name", "Full name"),
        ("email", "Email address"),
        ("phone", "Phone number"),
        ("city", "Current base location"),
        ("current_employer", "Current employer"),
        ("education", "Education"),
        ("graduation_year", "Graduation year"),
        ("years_exp", "Total experience"),
        ("notice_period", "Notice period"),
        ("relocation_allowed", "Open to relocation"),
        ("monthly_take_home_min_inr", "Minimum expected monthly take-home (INR)"),
        ("monthly_take_home_max_inr", "Maximum expected monthly take-home (INR)"),
        ("skills", "Verified core skills"),
    )
    for key, label in mapping:
        val = str(prof.get(key) or "").strip()
        if val:
            answers[label] = val
        else:
            missing.append(key)

    role = str(job.get("title") or job.get("role") or "")
    if re.search(r"\b(?:solar|autocad|cad)\b", f"{role} {job.get('description') or ''}", re.I):
        if not str(prof.get("resume_verified_domains") or "").strip():
            missing.append("verified_solar_autocad_experience")

    return {
        "ok": True,
        "answers": answers,
        "missing_or_uncertain": missing,
        "note": "Review every answer before manual submission; Aero never invents missing details.",
    }


def draft_recruiter_email(
    job: dict[str, Any],
    recruiter_email: str,
    *,
    profile: dict[str, Any] | None = None,
    profile_path: Path | None = None,
) -> dict[str, Any]:
    """Prepare one secret-safe recruiter email draft requiring explicit approval before sending."""
    from .email_drafter import verify_recipient

    raw_to = str(recruiter_email or "").strip()
    if any(sep in raw_to for sep in (",", ";")):
        return {
            "ok": False,
            "error": "Bulk unsolicited emails are blocked — provide exactly one legitimate recruiter email address.",
        }
    v_rec = verify_recipient(raw_to)
    if not v_rec.get("valid"):
        return {"ok": False, "error": str(v_rec.get("error") or "Invalid recruiter email address.")}

    prof = profile if profile is not None else load_candidate_profile(profile_path)
    role = " ".join(str(job.get("title") or job.get("role") or "Open Role").split()).strip()
    company = " ".join(str(job.get("company") or "your team").split()).strip()
    name = prof.get("full_name") or "[USER INPUT NEEDED: full_name]"
    skills = prof.get("skills") or "[USER INPUT NEEDED: verified skills]"
    loc = prof.get("city") or "[USER INPUT NEEDED: city]"
    edu = prof.get("education") or ""
    yr = prof.get("graduation_year") or ""
    edu_line = f"Education: {edu}" + (f" ({yr})" if yr else "") + ".\n" if edu else ""
    url_line = f"Job reference: {job['url']}\n" if str(job.get("url") or "").startswith("https://") else ""

    subject = f"Application for {role} — {name}"
    body = (
        f"Hello {company} Hiring Team,\n\n"
        f"I am writing to express my interest in the {role} position.\n"
        f"{url_line}"
        f"Verified skills: {skills}.\n"
        f"{edu_line}"
        f"Base location: {loc}.\n\n"
        f"Please let me know if my profile aligns with the role so I can share my updated resume.\n\n"
        f"Best regards,\n{name}\n"
        + (f"{prof.get('phone')}\n" if prof.get("phone") else "")
        + (f"{prof.get('email')}\n" if prof.get("email") else "")
    )
    return {
        "ok": True,
        "draft_only": True,
        "auto_sent": False,
        "requires_explicit_approval": True,
        "approval_fields_required": ["recipient", "subject", "complete_body"],
        "to": v_rec["email"],
        "subject": subject,
        "body": body,
        "email_status": "draft_awaiting_approval",
        "message": f"Draft prepared for {v_rec['email']}. Review recipient, subject, and complete message before sending manually.",
    }


def build_daily_job_summary(memory: Any, *, now_ts: float | None = None) -> dict[str, Any]:
    """Build daily tracker summary covering all 9 workflow statuses, due follow-ups, and discoveries."""
    now = time.time() if now_ts is None else float(now_ts)
    if memory is None or not hasattr(memory, "job_application_stats"):
        return {"ok": False, "error": "MemoryStore tracker unavailable."}
    stats = memory.job_application_stats(now_ts=now)
    due = memory.list_job_applications(due_before=now, limit=15)
    disc = memory.list_discovered_jobs(limit=10) if hasattr(memory, "list_discovered_jobs") else []
    status_order = (
        "discovered", "shortlisted", "resume_ready", "awaiting_approval",
        "submitted", "followup_due", "interview_scheduled", "rejected", "offer_received",
    )
    counts = {s: int(stats.get(s, 0)) for s in status_order}
    lines = [
        f"Daily Job Summary — total tracked={stats.get('total', 0)}, discovered={stats.get('discovered_total', 0)}, due follow-ups={len(due)}",
        "  " + " | ".join(f"{s}={counts[s]}" for s in status_order),
    ]
    if due:
        lines.append("Follow-ups due:")
        for r in due[:5]:
            lines.append(f"  - [#{r['id']}] {r['company']} — {r['role']} ({r['status']})")
    return {
        "ok": True,
        "counts": counts,
        "total_tracked": int(stats.get("total", 0)),
        "discovered_total": int(stats.get("discovered_total", 0)),
        "due_followups": due,
        "top_discovered": disc[:5],
        "summary_text": "\n".join(lines),
    }
