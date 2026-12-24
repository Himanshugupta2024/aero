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
    job_titles: list[str] | tuple[str, ...] | None = None,
) -> list[dict[str, str]]:
    """Build clean sanitized search URLs across LinkedIn, Naukri, and Indeed India."""
    from .router_matchers import sanitize_job_role_query

    raw_pick = str(job_titles[0]).strip() if (job_titles and str(job_titles[0]).strip()) else role
    q_role = sanitize_job_role_query(raw_pick) or sanitize_job_role_query(role)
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

    # Portal-specific clean search strings (LinkedIn supports OR titles; Naukri/Indeed stay concise).
    title_list = [sanitize_job_role_query(str(t)) for t in (job_titles or []) if sanitize_job_role_query(str(t))]
    li_kw = " OR ".join(f'"{t}"' for t in title_list[:3]) if len(title_list) >= 2 else q_role
    naukri_slug = _slugify(q_kw)
    loc_slug = _slugify(q_loc)
    out: list[dict[str, str]] = []
    for p in chosen:
        if p == "linkedin":
            url = f"https://www.linkedin.com/jobs/search/?keywords={quote_plus(li_kw)}&location={quote_plus(q_loc)}"
            if is_fresher:
                url += "&f_E=2"
            portal_query = li_kw
        elif p == "naukri":
            url = f"https://www.naukri.com/{naukri_slug}-jobs-in-{loc_slug}"
            portal_query = q_kw
        else:
            url = f"https://in.indeed.com/jobs?q={quote_plus(q_kw)}&l={quote_plus(q_loc)}"
            portal_query = q_kw
        out.append({
            "platform": p,
            "role": q_role,
            "query": portal_query,
            "location": q_loc,
            "experience_level": "fresher" if is_fresher else "",
            "url": url,
        })
    return out


_GENERIC_ROLE_WORDS = frozenset({"job", "jobs", "role", "roles", "engineer", "designer", "developer", "executive", "manager", "assistant", "analyst", "associate", "trainee", "get", "senior", "junior"})


def filter_rank_and_dedupe_job_leads(
    raw_leads: list[dict[str, Any]],
    *,
    role: str,
    skills: list[str] | tuple[str, ...] | None = None,
    job_titles: list[str] | tuple[str, ...] | None = None,
    location: str = "",
    max_exp_years: float | None = None,
    min_salary_inr: int | None = None,
    profile: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Filter irrelevant portal leads, preserve exact location, deduplicate across portals, and rank."""
    from .job_discovery import deduplicate_and_rank_jobs, score_and_enrich_job

    prof = profile if profile is not None else load_candidate_profile()
    tokens: set[str] = set()
    for src in (role, *(skills or ()), *(job_titles or ())):
        for tok in re.findall(r"[a-z0-9]+", str(src or "").lower()):
            if len(tok) >= 3 and tok not in _GENERIC_ROLE_WORDS:
                tokens.add(tok)
    loc_l = " ".join((location or "").lower().split()).strip()
    enriched: list[dict[str, Any]] = []
    rejected = 0
    for item in raw_leads or []:
        if not isinstance(item, dict):
            continue
        blob = " ".join(str(item.get(k) or "") for k in ("title", "description", "skills")).lower()
        if tokens and not any(re.search(rf"(?<![a-z0-9]){re.escape(t)}(?![a-z0-9])", blob) for t in tokens):
            rejected += 1
            continue
        item_loc = str(item.get("location") or "").lower().strip()
        if loc_l and loc_l != "india" and item_loc and loc_l not in item_loc:
            rejected += 1
            continue
        rec = score_and_enrich_job(item, profile=prof, target_role=role)
        dom_hit = sum(1 for t in tokens if re.search(rf"(?<![a-z0-9]){re.escape(t)}(?![a-z0-9])", f"{rec['title']} {rec['description']}".lower()))
        rel_label = "high" if dom_hit >= 1 and (not tokens or dom_hit >= min(2, len(tokens))) else ("medium" if dom_hit >= 1 else "low")
        rec["relevance"] = rel_label
        rec["application_url"] = rec.get("url", "")
        rec["source_portal"] = rec.get("source", "")
        rec["experience_requirement"] = rec.get("experience", "") or "Not disclosed"
        rec["salary_disclosed"] = rec.get("salary", "") or "Not disclosed"
        rec["company_display"] = rec.get("company", "") or "Not disclosed"
        rec["skills_match"] = list(rec.get("matched_skills") or [])
        rec["domain_relevance"] = f"{rel_label} ({', '.join(sorted(tokens)[:4])})" if tokens else rel_label
        enriched.append(rec)
    # Merge duplicates across portals keeping best match_score and richest disclosed metadata.
    merged_by_key: dict[str, dict[str, Any]] = {}
    for rec in enriched:
        k = str(rec.get("dedupe_key") or "")
        prev = merged_by_key.get(k)
        if prev is None:
            merged_by_key[k] = rec
        else:
            winner, loser = (rec, prev) if float(rec.get("match_score") or 0) > float(prev.get("match_score") or 0) else (prev, rec)
            for fk in ("experience", "experience_requirement", "salary", "salary_disclosed", "company", "company_display", "location"):
                cur_v = str(winner.get(fk) or "").strip()
                alt_v = str(loser.get(fk) or "").strip()
                if (not cur_v or cur_v == "Not disclosed") and alt_v and alt_v != "Not disclosed":
                    winner[fk] = alt_v
            if len(str(loser.get("description") or "")) > len(str(winner.get("description") or "")):
                winner["description"] = loser["description"]
                winner["source"] = loser.get("source") or winner.get("source")
                winner["source_portal"] = loser.get("source_portal") or winner.get("source_portal")
            winner["missing_skills"] = sorted(set(winner.get("missing_skills") or []) | set(loser.get("missing_skills") or []))
            winner["matched_skills"] = sorted(set(winner.get("matched_skills") or []) | set(loser.get("matched_skills") or []))
            winner["skills_match"] = list(winner["matched_skills"])
            merged_by_key[k] = winner
    # Location was already enforced for disclosed item_loc above; pass location="" so
    # read-only CDP link cards without a parsed location string are not falsely wiped.
    ranked = deduplicate_and_rank_jobs(
        list(merged_by_key.values()),
        location="",
        min_salary_inr=min_salary_inr,
        max_exp_years=max_exp_years,
    )
    return ranked, rejected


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
            # Parse structured "Title | Company | Location" or "Title · Company · Location" labels cleanly.
            parts_c = [pt.strip() for pt in re.split(r"\s*[|·•]\s*", clean_lbl) if pt.strip()]
            c_title = parts_c[0] if parts_c else clean_lbl
            c_comp = parts_c[1] if len(parts_c) >= 2 else ""
            c_loc = parts_c[2] if len(parts_c) >= 3 else ""
            raw_href = str(el.get("href") or el.get("url") or "").strip()
            c_url = raw_href if raw_href.startswith(("https://", "http://")) else ""
            cards.append({
                "id": str(el.get("id") or ""),
                "title": c_title,
                "company": c_comp,
                "location": c_loc,
                "url": c_url,
                "source": url_hint,
            })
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
            comp = str(item.get("company_display") or item.get("company") or "Not disclosed")
            loc_i = str(item.get("location") or "Not disclosed")
            sal_i = str(item.get("salary_disclosed") or item.get("salary") or "Not disclosed")
            src_i = str(item.get("source_portal") or item.get("source") or "portal")
            url_i = str(item.get("application_url") or item.get("url") or "")
            score_i = item.get("match_score")
            why_i = str(item.get("recommendation_reason") or "").strip()
            link_part = f" — [Open]({url_i})" if url_i else ""
            score_part = f" · Score: {score_i}/100" if score_i is not None else ""
            lines.append(f"{i}. **{item['title']}** · {comp} · {loc_i} · Salary: {sal_i}{score_part} *({src_i})*{link_part}")
            if why_i:
                lines.append(f"   - Why shortlisted: {why_i}")
    else:
        lines.extend([
            "",
            "## Next Step",
            "- Open the links above, shortlist your top 3-5 matches, and review Easy Apply forms manually.",
            "- Tip: Launch `aero web launch https://www.linkedin.com/jobs` to enable DOM-assisted browsing.",
        ])
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"ok": True, "path": str(dest)}


JOB_WORKFLOW_STATES = frozenset({
    "SEARCH_STARTED",
    "SEARCH_RESULTS_FOUND",
    "LISTINGS_INSPECTED",
    "JOBS_SHORTLISTED",
    "APPLICATION_PREPARED",
    "AWAITING_USER_APPROVAL",
    "SUBMITTED",
    "SUBMISSION_VERIFIED",
    "FAILED",
    "BLOCKED",
})
DEFAULT_JOB_CONTEXT_TTL_S = 3600.0


def inspect_cdp_job_listings(
    *,
    url_hint: str = "linkedin",
    port: int = 9222,
    max_cards: int = 12,
    inspect_details: bool = False,
    max_detail_opens: int = 3,
) -> dict[str, Any]:
    """Read-only Chrome CDP job card + optional listing detail inspection.

    Respects login walls, CAPTCHAs, and portal restrictions — never bypasses gates.
    """
    from . import cdp_client

    targets = cdp_client.probe_cdp(port=port)
    if not targets:
        return {
            "ok": False,
            "state": "BLOCKED",
            "reason": "cdp_unavailable",
            "collected": [],
            "inspected": [],
            "message": "Chrome CDP (port 9222) is not running — launch Aero Debug Chrome to inspect live listings.",
        }
    auth_probe = cdp_client.detect_form_fields_and_auth(url_hint=url_hint, port=port)
    if auth_probe.get("captcha"):
        return {
            "ok": False,
            "state": "BLOCKED",
            "reason": "captcha_detected",
            "collected": [],
            "inspected": [],
            "message": "CAPTCHA detected on portal — solve manually before inspecting listings.",
        }
    if auth_probe.get("auth_wall"):
        return {
            "ok": False,
            "state": "BLOCKED",
            "reason": "login_required",
            "collected": [],
            "inspected": [],
            "message": "Portal sign-in required — log in manually in Chrome before inspecting listings.",
        }

    cards = extract_cdp_job_cards(url_hint=url_hint, port=port, max_items=max_cards)
    if not cards:
        return {
            "ok": False,
            "state": "SEARCH_STARTED",
            "reason": "no_cards_visible",
            "collected": [],
            "inspected": [],
            "message": "No individual job cards visible on the active Chrome tab.",
        }

    inspected: list[dict[str, Any]] = []
    if inspect_details:
        for card in cards[: max(0, min(5, int(max_detail_opens)))]:
            item = dict(card)
            url_c = str(card.get("url") or "").strip()
            if url_c and url_c.startswith(("https://", "http://")):
                nav = cdp_client.navigate(url_c, url_hint=url_hint, port=port)
                if nav.get("ok"):
                    page = cdp_client.read_page(url_hint=url_hint, port=port)
                    if page.get("ok"):
                        p_txt = str(page.get("text") or "")[:3000]
                        sec = check_portal_security_block(p_txt)
                        if sec.get("blocked"):
                            return {
                                "ok": False,
                                "state": "BLOCKED",
                                "reason": "captcha_detected" if "captcha" in str(sec.get("challenge") or "") else "security_challenge",
                                "collected": cards,
                                "inspected": inspected,
                                "message": str(sec.get("message") or "Portal security challenge detected — paused."),
                            }
                        item["description"] = p_txt
                        item["inspected"] = True
                        m_exp = re.search(r"(\d+(?:\s*[-–to]+\s*\d+)?\s*\+?\s*(?:years?|yrs?)|fresher|entry[\s-]*level)", p_txt, re.I)
                        if m_exp and not item.get("experience"):
                            item["experience"] = " ".join(m_exp.group(1).split())
                        m_sal = re.search(r"(?:₹|rs\.?|inr)\s*[\d,]+(?:\.\d+)?(?:\s*-\s*[\d,]+(?:\.\d+)?)?\s*(?:lpa|lakhs?|lacs?|/\s*mo(?:nth)?|per\s+month|monthly|pm)?", p_txt, re.I)
                        if m_sal and not item.get("salary"):
                            item["salary"] = " ".join(m_sal.group(0).split())
            inspected.append(item)
    else:
        inspected = [dict(c) for c in cards]

    return {
        "ok": True,
        "state": "LISTINGS_INSPECTED" if any(c.get("inspected") for c in inspected) else "SEARCH_RESULTS_FOUND",
        "reason": "ok",
        "collected": cards,
        "inspected": inspected,
        "message": f"Collected {len(cards)} card(s); inspected {sum(1 for c in inspected if c.get('inspected'))} detail page(s).",
    }


def _next_page_search_url(platform: str, role: str, location: str, page: int, *, experience_level: str = "") -> str:
    p = (platform or "linkedin").strip().lower()
    pg = max(1, int(page))
    role_slug = _slugify(role)
    loc_slug = _slugify(location)
    if p == "linkedin":
        base = f"https://www.linkedin.com/jobs/search/?keywords={quote_plus(role)}&location={quote_plus(location)}"
        if experience_level in {"fresher", "entry", "entry-level", "entry level", "0-1"}:
            base += "&f_E=2"
        return f"{base}&start={(pg - 1) * 25}" if pg > 1 else base
    if p == "naukri":
        return f"https://www.naukri.com/{role_slug}-jobs-in-{loc_slug}-{pg}" if pg > 1 else f"https://www.naukri.com/{role_slug}-jobs-in-{loc_slug}"
    return f"https://in.indeed.com/jobs?q={quote_plus(role)}&l={quote_plus(location)}&start={(pg - 1) * 10}" if pg > 1 else f"https://in.indeed.com/jobs?q={quote_plus(role)}&l={quote_plus(location)}"


def search_jobs(
    role: str,
    *,
    location: str = "",
    platforms: list[str] | tuple[str, ...] | None = None,
    experience_level: str = "",
    job_titles: list[str] | tuple[str, ...] | None = None,
    skills: list[str] | tuple[str, ...] | None = None,
    raw_leads: list[dict[str, Any]] | None = None,
    original_request: str = "",
    open_browser: bool = True,
    save_report: bool = True,
    save_session: bool = True,
    session_path: Path | None = None,
    dry_run: bool = False,
    out_dir: Path | None = None,
    allowed_roots: list[Path] | None = None,
    page: int = 1,
    inspect_details: bool = False,
    cdp_wait_s: float = 6.0,
) -> dict[str, Any]:
    """Search jobs across LinkedIn/Naukri/Indeed with clean queries, relevance filtering & honest states."""
    import uuid
    from .router_matchers import sanitize_job_role_query

    q_role = sanitize_job_role_query(role) or (
        sanitize_job_role_query(str(job_titles[0])) if (job_titles and str(job_titles[0]).strip()) else ""
    )
    if not q_role:
        return {"ok": False, "workflow_state": "FAILED", "error": "Missing clean job role (e.g. 'AutoCAD Designer' or 'Python developer')."}
    loc_in = " ".join((location or "").split()).strip()
    if loc_in:
        eff_loc, loc_source = loc_in, "user"
    else:
        eff_loc, loc_source = resolve_default_job_location()
    urls = build_job_search_urls(
        q_role,
        location=eff_loc,
        platforms=platforms,
        experience_level=experience_level,
        job_titles=job_titles,
    )
    if not urls:
        return {"ok": False, "workflow_state": "FAILED", "error": "Could not build job search URLs."}

    workflow_id = f"jw-{uuid.uuid4().hex[:8]}"
    inspect_meta: dict[str, Any] = {"state": "SEARCH_STARTED", "reason": "dry_run" if dry_run else ""}
    opened: list[str] = []
    cdp_log: dict[str, Any] = {
        "connected": False,
        "port": 9222,
        "user_data_dir": "",
        "tab_url": "",
        "tab_title": "",
        "cards_found": 0,
        "reason": "",
    }
    forced_status = ""
    next_step = ""
    if raw_leads is not None:
        inspected = list(raw_leads)
        inspect_meta = {"ok": bool(inspected), "state": "LISTINGS_INSPECTED" if inspected else "SEARCH_STARTED", "reason": "supplied"}
        cdp_log["reason"] = "supplied"
    elif dry_run:
        inspected = []
        cdp_log["reason"] = "dry_run"
    else:
        import logging as _log
        from . import cdp_client

        _cfg = cdp_client.browser_cdp_config("chrome")
        _port = int(_cfg["port"])
        _prof = Path(str(_cfg["user_data_dir"]))
        cdp_log["port"] = _port
        cdp_log["user_data_dir"] = str(_prof)
        _url0 = urls[0]["url"]
        _hint0 = urls[0]["platform"]
        targets = cdp_client.probe_cdp(port=_port)
        cdp_launched = False
        if not targets and open_browser:
            _ok_l, _msg_l, _proc_l = cdp_client.launch_debug_chrome(_url0, port=_port, profile_dir=_prof)
            if _ok_l:
                cdp_launched = True
                opened.append(_hint0)
            else:
                cdp_log["reason"] = f"launch_failed: {_msg_l}"
        elif targets:
            opened.append(_hint0)
        # Poll briefly for CDP connect & results load (never hang if open_browser=False and CDP is down).
        deadline = time.monotonic() + (max(0.0, float(cdp_wait_s)) if (cdp_launched or targets) else 0.0)
        inspected = []
        while True:
            if not targets:
                targets = cdp_client.probe_cdp(port=_port)
            if targets:
                cdp_log["connected"] = True
                _picked = next((t for t in targets if _hint0 in str(t.get("url") or "").lower()), targets[0])
                cdp_log["tab_url"] = str(_picked.get("url") or "")
                cdp_log["tab_title"] = str(_picked.get("title") or "")
                auth_p = cdp_client.detect_form_fields_and_auth(url_hint=_hint0, port=_port)
                if auth_p.get("url"):
                    cdp_log["tab_url"] = str(auth_p["url"])
                if auth_p.get("title"):
                    cdp_log["tab_title"] = str(auth_p["title"])
                if auth_p.get("captcha"):
                    forced_status = "needs_input"
                    cdp_log["reason"] = "captcha_detected"
                    next_step = "Solve the CAPTCHA manually in Debug Chrome, then run the search again."
                    inspect_meta = {"ok": False, "state": "BLOCKED", "reason": "captcha_detected"}
                    break
                if auth_p.get("auth_wall"):
                    forced_status = "needs_input"
                    cdp_log["reason"] = "login_required"
                    next_step = f"Sign in to {_hint0.title()} manually in Debug Chrome, then run the search again."
                    inspect_meta = {"ok": False, "state": "BLOCKED", "reason": "login_required"}
                    break
                cdp_cards = extract_cdp_job_cards(url_hint=_hint0, port=_port)
                cdp_log["cards_found"] = len(cdp_cards)
                if cdp_cards:
                    inspected = cdp_cards
                    cdp_log["reason"] = "cdp_cards"
                    inspect_meta = {"ok": True, "state": "SEARCH_RESULTS_FOUND", "reason": "cdp_cards"}
                    break
                cdp_log["reason"] = "no_cards_visible"
            else:
                cdp_log["reason"] = cdp_log["reason"] or "cdp_unavailable"
            if time.monotonic() >= deadline:
                break
            time.sleep(0.5)
        if not inspected and not forced_status:
            inspect_meta = {"ok": False, "state": "SEARCH_STARTED", "reason": cdp_log["reason"] or "no_cdp_listings"}
        _log.getLogger(__name__).info(
            "job_search CDP connected=%s port=%s tab=%s cards=%s reason=%s",
            cdp_log["connected"], cdp_log["port"], cdp_log["tab_url"], cdp_log["cards_found"], cdp_log["reason"],
        )

    listings, rejected_count = filter_rank_and_dedupe_job_leads(
        inspected,
        role=q_role,
        skills=skills,
        job_titles=job_titles,
        location=eff_loc,
    )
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

    if open_browser and not dry_run and not opened:
        for item in urls[:3]:
            try:
                if webbrowser.open_new_tab(item["url"]):
                    opened.append(item["platform"])
            except Exception:
                continue

    if listings:
        workflow_state = "JOBS_SHORTLISTED"
        stage = "shortlisted"
    elif inspected:
        workflow_state = "LISTINGS_INSPECTED"
        stage = "no_relevant_matches"
    else:
        workflow_state = str(inspect_meta.get("state") or "SEARCH_STARTED")
        stage = "search_opened_no_leads"

    now_ts = round(time.time(), 3)
    if save_session and not dry_run:
        prev_sess = load_job_session(session_path)
        prev_wfs = dict(prev_sess.get("workflows") or {}) if isinstance(prev_sess.get("workflows"), dict) else {}
        wf_rec = {
            "workflow_id": workflow_id,
            "conversation_id": "default",
            "active_task_id": workflow_id,
            "original_request": original_request or role,
            "platform": urls[0]["platform"],
            "active_platform": urls[0]["platform"],
            "platforms": [u["platform"] for u in urls],
            "keywords": q_role,
            "search_keywords": q_role,
            "role": q_role,
            "job_titles": list(job_titles or [q_role]),
            "skills": list(skills or []),
            "location": eff_loc,
            "location_source": loc_source,
            "experience_level": (experience_level or "").strip().lower(),
            "experience_constraints": (experience_level or "").strip().lower(),
            "page": max(1, int(page)),
            "urls": urls,
            "report_path": report_path,
            "collected_listings": inspected[:30],
            "inspected_jobs": [c for c in inspected if isinstance(c, dict) and (c.get("inspected") or c.get("description"))][:20],
            "inspected_listings": [c for c in inspected if isinstance(c, dict) and (c.get("inspected") or c.get("description"))][:20],
            "listings": listings,
            "shortlisted_jobs": listings,
            "shortlisted_listings": listings,
            "rejected_count": rejected_count,
            "prepared_applications": [],
            "completed_steps": ["search_opened"] if opened else ["urls_prepared"],
            "pending_user_approval": False,
            "pending_approvals": [],
            "cumulative_llm_calls": 0,
            "saved_jobs": [],
            "selected_index": None,
            "workflow_state": workflow_state,
            "stage": stage,
            "created_ts": now_ts,
            "expires_at_ts": round(now_ts + DEFAULT_JOB_CONTEXT_TTL_S, 3),
        }
        prev_wfs[workflow_id] = wf_rec
        # Keep at most 8 simultaneous workflows in memory/disk.
        if len(prev_wfs) > 8:
            oldest_k = sorted(prev_wfs.keys(), key=lambda k: float((prev_wfs[k] or {}).get("created_ts") or 0.0))[0]
            prev_wfs.pop(oldest_k, None)
        wf_to_save = {**wf_rec, "active_workflow_id": workflow_id, "workflows": prev_wfs}
        save_job_session(wf_to_save, path=session_path)

    plat_list = ", ".join(u["platform"].title() for u in urls)
    loc_note = f" (default from {loc_source})" if loc_source != "user" else ""
    phase_status = {
        "opened": bool(opened or dry_run),
        "inspected": bool(inspected),
        "prepared": False,
        "submitted": False,
    }
    search_status = forced_status or ("ok" if (dry_run or bool(inspected)) else "partial")
    search_ok = bool(not forced_status and (dry_run or bool(inspected)))
    if not next_step:
        if forced_status == "needs_input":
            next_step = "Complete the portal prompt in Debug Chrome and run the search again."
        elif search_status == "partial":
            next_step = (
                "Wait for job listings to finish loading in Debug Chrome (port 9222), then run the search again."
                if cdp_log["connected"]
                else "Open Debug Chrome (port 9222), sign in to the portal, and run the search again."
            )
        elif listings:
            next_step = "Pick one shortlisted job number to prepare your application (auto-submit is disabled)."
    msg_parts = [
        f"{'Would open' if dry_run else 'Opened'} {plat_list} job search for '{q_role}' in {eff_loc}{loc_note} [state={workflow_state}, status={search_status}]."
    ]
    if forced_status == "needs_input":
        msg_parts.append(next_step)
    elif listings:
        msg_parts.append(f"Matched {len(listings)} relevant job(s) (filtered out {rejected_count} irrelevant).")
    elif inspected:
        msg_parts.append(f"0 relevant matches found ({rejected_count} unrelated result(s) filtered out).")
    else:
        msg_parts.append(f"0 live listings inspected yet — not a completed shortlist. {next_step}")
    if report_path:
        msg_parts.append(f"Report: {report_path}.")
    msg_parts.append("Review and apply manually (auto-submit is disabled for account safety).")
    return {
        "ok": search_ok,
        "status": search_status,
        "next_step": next_step,
        "cdp_log": cdp_log,
        "phase_status": phase_status,
        "dry_run": bool(dry_run),
        "workflow_id": workflow_id,
        "workflow_state": workflow_state,
        "stage": stage,
        "role": q_role,
        "location": eff_loc,
        "location_source": loc_source,
        "experience_level": (experience_level or "").strip().lower(),
        "urls": urls,
        "listings": listings,
        "collected_count": len(inspected),
        "inspected_count": len(inspected),
        "relevant_count": len(listings),
        "rejected_count": rejected_count,
        "opened": opened,
        "report_path": report_path,
        "final_submission": "manual_approval_required",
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


def load_active_job_context(
    *,
    session_path: Path | None = None,
    now_ts: float | None = None,
    workflow_id: str = "",
) -> dict[str, Any]:
    """Return active non-expired structured job workflow context (or {} if absent/expired)."""
    sess = load_job_session(session_path)
    if not sess:
        return {}
    if workflow_id and isinstance(sess.get("workflows"), dict):
        picked = sess["workflows"].get(workflow_id)
        if not isinstance(picked, dict):
            return {}
        sess = dict(picked)
    now = time.time() if now_ts is None else float(now_ts)
    exp = float(sess.get("expires_at_ts") or 0.0)
    if exp > 0.0 and now > exp:
        return {}
    if exp <= 0.0:
        upd = float(sess.get("updated_ts") or 0.0)
        if upd > 0.0 and (now - upd) > DEFAULT_JOB_CONTEXT_TTL_S:
            return {}
    if not (sess.get("role") or sess.get("search_keywords") or sess.get("keywords")):
        return {}
    # Normalize legacy flat job_session.json schema to full workflow state contract.
    plats = list(sess.get("platforms") or ["linkedin"])
    plat = str(sess.get("platform") or sess.get("active_platform") or plats[0] or "linkedin")
    kws = str(sess.get("keywords") or sess.get("search_keywords") or sess.get("role") or "")
    insp = list(sess.get("inspected_jobs") if sess.get("inspected_jobs") is not None else (sess.get("inspected_listings") or []))
    short = list(sess.get("shortlisted_jobs") if sess.get("shortlisted_jobs") is not None else (sess.get("shortlisted_listings") or sess.get("listings") or []))
    wf_id = str(sess.get("workflow_id") or sess.get("active_workflow_id") or "job-legacy")
    sess.setdefault("workflow_id", wf_id)
    sess.setdefault("conversation_id", "default")
    sess.setdefault("active_task_id", wf_id)
    sess["platform"] = plat
    sess["active_platform"] = plat
    sess["keywords"] = kws
    sess["search_keywords"] = kws
    sess["inspected_jobs"] = insp
    sess["inspected_listings"] = insp
    sess["shortlisted_jobs"] = short
    sess["shortlisted_listings"] = short
    sess.setdefault("prepared_applications", [])
    sess.setdefault("completed_steps", [])
    sess.setdefault("pending_approvals", [])
    sess.setdefault("pending_user_approval", bool(sess.get("pending_approvals")))
    sess.setdefault("cumulative_llm_calls", 0)
    return sess


def load_stale_job_context(*, session_path: Path | None = None, now_ts: float | None = None) -> dict[str, Any]:
    """Return the most recent expired job search context so Aero can ask before reusing it."""
    sess = load_job_session(session_path)
    if not sess or not (sess.get("role") or sess.get("search_keywords") or sess.get("keywords")):
        return {}
    now = time.time() if now_ts is None else float(now_ts)
    exp = float(sess.get("expires_at_ts") or 0.0)
    is_expired = (exp > 0.0 and now > exp)
    if not is_expired and exp <= 0.0:
        upd = float(sess.get("updated_ts") or 0.0)
        is_expired = (upd > 0.0 and (now - upd) > DEFAULT_JOB_CONTEXT_TTL_S)
    if not is_expired:
        return {}
    plats = list(sess.get("platforms") or ["linkedin"])
    return {
        "workflow_id": str(sess.get("workflow_id") or sess.get("active_workflow_id") or "job-stale"),
        "role": str(sess.get("role") or sess.get("keywords") or sess.get("search_keywords") or ""),
        "location": str(sess.get("location") or ""),
        "platform": str(sess.get("platform") or sess.get("active_platform") or plats[0] or "linkedin"),
        "updated_ts": float(sess.get("updated_ts") or 0.0),
    }


def list_job_workflows(*, session_path: Path | None = None) -> list[dict[str, Any]]:
    """List saved simultaneous job workflows (newest first)."""
    sess = load_job_session(session_path)
    wfs = sess.get("workflows")
    if isinstance(wfs, dict) and wfs:
        items = [dict(v) for v in wfs.values() if isinstance(v, dict)]
        items.sort(key=lambda x: float(x.get("created_ts") or x.get("updated_ts") or 0.0), reverse=True)
        return items
    return [sess] if sess.get("role") else []


def prepare_suitable_applications(
    *,
    session_path: Path | None = None,
    selected_only: bool = False,
    platform: str = "",
) -> dict[str, Any]:
    """Prepare approval-gated applications from active job context (never bulk/auto-submits)."""
    ctx = load_active_job_context(session_path=session_path)
    if not ctx:
        return {
            "ok": False,
            "workflow_state": "FAILED",
            "inspected_count": 0,
            "prepared_count": 0,
            "error": "No active job search context. Run a job search first.",
        }
    eff_plat = (platform or str(ctx.get("platform") or ctx.get("active_platform") or "linkedin")).strip().lower()
    if eff_plat in VALID_PLATFORMS:
        ctx["platform"] = eff_plat
        ctx["active_platform"] = eff_plat
    pool = list(ctx.get("shortlisted_jobs") or ctx.get("shortlisted_listings") or ctx.get("filtered_listings") or ctx.get("listings") or [])
    if selected_only:
        sel = ctx.get("selected_job")
        if not isinstance(sel, dict):
            return {
                "ok": False,
                "status": "needs_input",
                "phase_status": {
                    "opened": True,
                    "inspected": bool(ctx.get("inspected_jobs") or ctx.get("inspected_listings")),
                    "prepared": False,
                    "submitted": False,
                },
                "workflow_id": str(ctx.get("workflow_id") or ""),
                "platform": eff_plat,
                "keywords": str(ctx.get("keywords") or ctx.get("role") or ""),
                "location": str(ctx.get("location") or ""),
                "workflow_state": "JOBS_SHORTLISTED" if pool else str(ctx.get("workflow_state") or "SEARCH_STARTED"),
                "inspected_count": len(ctx.get("inspected_jobs") or ctx.get("inspected_listings") or []),
                "prepared_count": 0,
                "pending_user_approval": False,
                "pending_approvals": [],
                "final_submission": "manual_approval_required",
                "message": "No specific job is selected yet — pick one shortlisted job number before preparing the application (bulk-apply is disabled).",
            }
        pool = [dict(sel)]
    inspected_n = len(ctx.get("inspected_jobs") or ctx.get("inspected_listings") or [])
    if not pool:
        wf_state = str(ctx.get("workflow_state") or "SEARCH_STARTED")
        if wf_state in {"COMPLETED", "JOBS_SHORTLISTED", "SUBMISSION_VERIFIED"}:
            wf_state = "SEARCH_STARTED"
        return {
            "ok": False,
            "workflow_id": str(ctx.get("workflow_id") or ""),
            "conversation_id": str(ctx.get("conversation_id") or "default"),
            "active_task_id": str(ctx.get("active_task_id") or ctx.get("workflow_id") or ""),
            "platform": eff_plat,
            "keywords": str(ctx.get("keywords") or ctx.get("role") or ""),
            "location": str(ctx.get("location") or ""),
            "workflow_state": wf_state,
            "inspected_count": inspected_n,
            "prepared_count": 0,
            "pending_user_approval": False,
            "pending_approvals": [],
            "cumulative_llm_calls": int(ctx.get("cumulative_llm_calls") or 0),
            "final_submission": "manual_approval_required",
            "message": (
                f"Active search '{ctx.get('role')}' in {ctx.get('location')} ({eff_plat}) "
                f"has {inspected_n} inspected listing(s) and 0 shortlisted jobs — not a completed shortlist. "
                f"Open listings in Chrome CDP first; refusing to fabricate or bulk-apply."
            ),
        }
    prepared: list[dict[str, Any]] = []
    approvals: list[dict[str, Any]] = []
    for i, item in enumerate(pool[:5], start=1):
        rec = {
            "index": i,
            "role": str(item.get("title") or "Untitled role"),
            "company": str(item.get("company_display") or item.get("company") or "Not disclosed"),
            "location": str(item.get("location") or ctx.get("location") or "Not disclosed"),
            "application_url": str(item.get("application_url") or item.get("url") or ""),
            "source_portal": str(item.get("source_portal") or item.get("source") or eff_plat),
            "salary": str(item.get("salary_disclosed") or item.get("salary") or "Not disclosed"),
            "status": "AWAITING_USER_APPROVAL",
        }
        prepared.append(rec)
        approvals.append({"index": i, "role": rec["role"], "company": rec["company"], "application_url": rec["application_url"], "approval_required": True})

    steps_done = list(ctx.get("completed_steps") or [])
    if "applications_prepared" not in steps_done:
        steps_done.append("applications_prepared")
    ctx["prepared_applications"] = prepared
    ctx["pending_approvals"] = approvals
    ctx["pending_user_approval"] = True
    ctx["completed_steps"] = steps_done
    ctx["workflow_state"] = "AWAITING_USER_APPROVAL"
    sess_all = load_job_session(session_path)
    if isinstance(sess_all.get("workflows"), dict) and ctx.get("workflow_id"):
        sess_all["workflows"][ctx["workflow_id"]] = dict(ctx)
        sess_all["platform"] = eff_plat
        sess_all["active_platform"] = eff_plat
        sess_all["prepared_applications"] = prepared
        sess_all["pending_approvals"] = approvals
        sess_all["pending_user_approval"] = True
        sess_all["completed_steps"] = steps_done
        sess_all["workflow_state"] = "AWAITING_USER_APPROVAL"
        save_job_session(sess_all, path=session_path)
    else:
        save_job_session(ctx, path=session_path)

    preview = "; ".join(f"#{r['index']} {r['role']} @ {r['company']} ({r['location']})" for r in prepared[:3])
    return {
        "ok": True,
        "status": "needs_input",
        "phase_status": {
            "opened": True,
            "inspected": inspected_n > 0,
            "prepared": True,
            "submitted": False,
        },
        "workflow_id": str(ctx.get("workflow_id") or ""),
        "conversation_id": str(ctx.get("conversation_id") or "default"),
        "active_task_id": str(ctx.get("active_task_id") or ctx.get("workflow_id") or ""),
        "platform": eff_plat,
        "keywords": str(ctx.get("keywords") or ctx.get("role") or ""),
        "location": str(ctx.get("location") or ""),
        "workflow_state": "AWAITING_USER_APPROVAL",
        "inspected_count": inspected_n,
        "prepared_count": len(prepared),
        "prepared_applications": prepared,
        "completed_steps": steps_done,
        "pending_user_approval": True,
        "pending_approvals": approvals,
        "cumulative_llm_calls": int(ctx.get("cumulative_llm_calls") or 0),
        "final_submission": "manual_approval_required",
        "message": (
            f"Prepared {len(prepared)} suitable application(s) for '{ctx.get('role')}' in {ctx.get('location')} ({eff_plat}): {preview}. "
            f"Explicit user approval is required before external submission (never auto-submitted; OTP/CAPTCHA/login never bypassed)."
        ),
    }


def get_active_job_salary(*, session_path: Path | None = None) -> dict[str, Any]:
    ctx = load_active_job_context(session_path=session_path)
    if not ctx:
        return {"ok": False, "error": "No active job search context."}
    target = ctx.get("selected_job") if isinstance(ctx.get("selected_job"), dict) else None
    if target is None:
        pool = list(ctx.get("shortlisted_listings") or ctx.get("listings") or [])
        target = pool[0] if pool else None
    if target is None:
        return {"ok": True, "salary": "Not disclosed", "message": f"No inspected listings yet for '{ctx.get('role')}' — salary not disclosed."}
    sal = str(target.get("salary_disclosed") or target.get("salary") or "Not disclosed")
    return {
        "ok": True,
        "title": str(target.get("title") or ""),
        "salary": sal,
        "message": f"Salary for '{target.get('title') or 'listing'}': {sal}.",
    }


def save_active_job_listing(*, session_path: Path | None = None) -> dict[str, Any]:
    ctx = load_active_job_context(session_path=session_path)
    if not ctx:
        return {"ok": False, "error": "No active job search context."}
    target = ctx.get("selected_job") if isinstance(ctx.get("selected_job"), dict) else None
    if target is None:
        pool = list(ctx.get("shortlisted_listings") or ctx.get("listings") or [])
        target = pool[0] if pool else None
    if target is None:
        return {"ok": False, "error": "No inspected listing selected to save yet."}
    saved = list(ctx.get("saved_jobs") or [])
    if not any(s.get("url") == target.get("url") and s.get("title") == target.get("title") for s in saved if isinstance(s, dict)):
        saved.append(dict(target))
    ctx["saved_jobs"] = saved
    save_job_session(ctx, path=session_path)
    return {"ok": True, "saved_count": len(saved), "message": f"Saved '{target.get('title') or 'job'}' to your job workflow ({len(saved)} saved)."}


def advance_job_search_page(*, session_path: Path | None = None) -> dict[str, Any]:
    ctx = load_active_job_context(session_path=session_path)
    if not ctx:
        return {"ok": False, "error": "No active job search context."}
    next_pg = int(ctx.get("page") or 1) + 1
    plat = str(ctx.get("active_platform") or "linkedin")
    role = str(ctx.get("role") or ctx.get("search_keywords") or "")
    loc = str(ctx.get("location") or "Mohali")
    exp = str(ctx.get("experience_level") or "")
    next_url = _next_page_search_url(plat, role, loc, next_pg, experience_level=exp)
    ctx["page"] = next_pg
    ctx["next_page_url"] = next_url
    save_job_session(ctx, path=session_path)
    return {
        "ok": True,
        "page": next_pg,
        "platform": plat,
        "url": next_url,
        "message": f"Moving to {plat.title()} page {next_pg} for '{role}' in {loc}.",
    }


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
            "status": "needs_input",
            "phase_status": {"opened": True, "inspected": True, "prepared": True, "submitted": False},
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
            "status": "needs_input",
            "phase_status": {"opened": True, "inspected": True, "prepared": True, "submitted": False},
            "application_state": "unconfirmed",
            "verified_submitted": False,
            "error": "No verified confirmation evidence (confirmation ID, receipt URL, or portal confirmation text).",
        }
    return {
        "ok": True,
        "status": "ok",
        "phase_status": {"opened": True, "inspected": True, "prepared": True, "submitted": True},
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
