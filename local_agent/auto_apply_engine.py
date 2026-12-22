"""Automatic Job Application Engine for Aero.

Pipeline:
  1. Policy Gate (enabled, not paused, standing authorization active)
  2. Discover from permitted/authorized feeds, official APIs, and recruiter emails
  3. Deduplicate, scam-check, score truthfully, and filter by AutoApplyPolicy
  4. Prepare tailored ATS resume, cover letter, truthful answers, and resume version
  5. Execute via platform-specific adapter (zero per-item prompt when standing auth permits it)
  6. Record permanent application_audit_log + update job_applications tracker + reports
"""

from __future__ import annotations

import json
import re
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Callable

from .auto_apply_adapters import BaseChannelAdapter, build_default_adapters
from .auto_apply_policy import (
    DEFAULT_AUTO_APPLY_POLICY_PATH,
    evaluate_job_against_policy,
    load_auto_apply_policy,
    normalize_channel,
    policy_digest,
)
from .brain import scrub_secrets
from .email_drafter import list_authorized_inbox
from .job_assistant import (
    draft_recruiter_email,
    generate_ats_resume,
    generate_tailored_documents,
    load_candidate_profile,
    prepare_application_answers,
    select_resume,
)
from .job_discovery import (
    check_platform_action,
    deduplicate_and_rank_jobs,
    ingest_recruiter_email,
    score_and_enrich_job,
)
from .job_profiles import load_job_profiles

_MAX_FEED_BYTES = 2 * 1024 * 1024
_INTERVIEW_RE = re.compile(
    r"\b(?:interview\s+(?:invite|invitation|scheduled|slot|call|round)|shortlisted\s+for\s+(?:an?\s+)?interview|"
    r"schedule\s+(?:a\s+)?(?:call|interview|meeting)|technical\s+round|hr\s+round)\b",
    re.I,
)
_EMAIL_EXTRACT_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def _fetch_https_text(url: str, *, timeout_s: float = 12.0) -> str:
    raw_u = str(url or "").strip()
    if not raw_u.lower().startswith("https://"):
        raise ValueError("Only https:// job feeds are permitted.")
    req = urllib.request.Request(raw_u, headers={"User-Agent": "AeroJobAssistant/1.0 (+authorized-feed)"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = resp.read(_MAX_FEED_BYTES + 1)
    if len(data) > _MAX_FEED_BYTES:
        raise ValueError("Feed exceeded 2MB safety cap.")
    return data.decode("utf-8", errors="replace")


def _strip_tags(text: str) -> str:
    return " ".join(re.sub(r"<[^>]+>", " ", text or "").split()).strip()


_XML_UNSAFE_RE = re.compile(rb"<!(?:DOCTYPE|ENTITY)\b", re.I)


def parse_rss_job_feed(xml_text: str, *, source: str = "company_career_page", company_default: str = "") -> list[dict[str, Any]]:
    """Parse permitted RSS/Atom job feed XML into normalized raw job dicts (size & XXE guarded)."""
    raw_bytes = (xml_text or "").encode("utf-8", errors="replace")
    if len(raw_bytes) > _MAX_FEED_BYTES:
        raise ValueError("Job feed exceeded 2MB safety cap.")
    if _XML_UNSAFE_RE.search(raw_bytes):
        raise ValueError("Unsafe XML declaration (DOCTYPE/ENTITY) rejected.")
    root = ET.fromstring(raw_bytes)
    jobs: list[dict[str, Any]] = []
    # Support RSS <item> and Atom <entry>
    for node in list(root.findall(".//item")) + list(root.findall(".//{http://www.w3.org/2005/Atom}entry")):
        title = (
            node.findtext("title")
            or node.findtext("{http://www.w3.org/2005/Atom}title")
            or ""
        ).strip()
        link = (node.findtext("link") or "").strip()
        if not link:
            lk = node.find("{http://www.w3.org/2005/Atom}link")
            if lk is not None:
                link = str(lk.attrib.get("href") or "").strip()
        desc = _strip_tags(
            node.findtext("description")
            or node.findtext("{http://www.w3.org/2005/Atom}summary")
            or node.findtext("{http://www.w3.org/2005/Atom}content")
            or ""
        )
        pub = (
            node.findtext("pubDate")
            or node.findtext("{http://www.w3.org/2005/Atom}updated")
            or ""
        ).strip()
        if not title:
            continue
        em = _EMAIL_EXTRACT_RE.search(desc)
        jobs.append({
            "title": title,
            "company": company_default,
            "url": link,
            "description": desc,
            "date_posted": pub[:40],
            "source": source,
            "application_method": "recruiter_email" if em and source == "recruiter_email" else source,
            "recruiter_email": em.group(0) if em else "",
        })
    return jobs


def parse_json_job_feed(payload: Any, *, source: str = "company_career_page", company_default: str = "") -> list[dict[str, Any]]:
    """Parse structured public/ATS JSON job feeds (supports list, {jobs:[...]}, or {data:[...]})."""
    data = json.loads(payload) if isinstance(payload, str) else payload
    if isinstance(data, dict):
        items = data.get("jobs") or data.get("data") or data.get("openings") or []
    elif isinstance(data, list):
        items = data
    else:
        return []
    out: list[dict[str, Any]] = []
    for it in items:
        if not isinstance(it, dict):
            continue
        loc = it.get("location")
        if isinstance(loc, dict):
            loc = loc.get("name") or ""
        desc = _strip_tags(str(it.get("description") or it.get("content") or ""))
        em = str(it.get("recruiter_email") or "").strip()
        if not em:
            hit = _EMAIL_EXTRACT_RE.search(desc)
            if hit:
                em = hit.group(0)
        out.append({
            "title": str(it.get("title") or it.get("role") or "").strip(),
            "company": str(it.get("company") or company_default).strip(),
            "location": str(loc or "").strip(),
            "experience": str(it.get("experience") or it.get("experience_requirement") or "").strip(),
            "salary": str(it.get("salary") or "").strip(),
            "date_posted": str(it.get("date_posted") or it.get("updated_at") or "").strip()[:40],
            "url": str(it.get("url") or it.get("absolute_url") or it.get("hostedUrl") or "").strip(),
            "source": str(it.get("source") or source).strip().lower(),
            "application_method": str(it.get("application_method") or source).strip().lower(),
            "automation_permitted": bool(it.get("automation_permitted", False)),
            "recruiter_email": em,
            "description": desc,
        })
    return [x for x in out if x["title"]]


def discover_from_authorized_sources(
    sources: list[dict[str, Any]],
    *,
    profile: dict[str, Any] | None = None,
    profiles: dict[str, dict[str, Any]] | None = None,
    memory: Any = None,
    fetcher: Callable[[str], str] | None = None,
    inbox_reader: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Pull, score, deduplicate, and persist jobs strictly from authorized/permitted sources."""
    prof = profile if profile is not None else load_candidate_profile()
    profs = profiles if profiles is not None else load_job_profiles()
    fetch = fetcher or _fetch_https_text
    read_inbox = inbox_reader or list_authorized_inbox
    raw_jobs: list[dict[str, Any]] = []
    source_errors: list[str] = []

    for src_cfg in sources or ():
        if not isinstance(src_cfg, dict):
            continue
        stype = str(src_cfg.get("source_type") or "").strip().lower()
        plat = str(src_cfg.get("platform") or src_cfg.get("source") or "company_career_page").strip().lower()
        official_ok = bool(src_cfg.get("official_api_authorized", False))

        if stype == "inline":
            for j in src_cfg.get("jobs") or ():
                if isinstance(j, dict):
                    raw_jobs.append(dict(j))
            continue

        if stype == "official_api":
            gate = check_platform_action(plat, "official_api_query", official_api_authorized=official_ok)
            if not gate["allowed"]:
                source_errors.append(f"{plat}: {gate['reason']}")
                continue
            client = src_cfg.get("client")
            if client is None:
                source_errors.append(f"{plat}: no official API client attached.")
                continue
            try:
                resp = client.search_jobs(src_cfg.get("query") or {})
                raw_jobs.extend(parse_json_job_feed(resp, source=plat, company_default=str(src_cfg.get("company") or "")))
            except Exception as exc:
                source_errors.append(scrub_secrets(f"{plat}: {type(exc).__name__}"))
            continue

        if stype in {"json_feed", "rss_feed"}:
            if plat in {"linkedin", "indeed", "naukri"} and not official_ok:
                source_errors.append(f"{plat}: scraping/unofficial feeds blocked.")
                continue
            url = str(src_cfg.get("url") or "").strip()
            try:
                body = fetch(url)
                if stype == "rss_feed":
                    raw_jobs.extend(parse_rss_job_feed(body, source=plat, company_default=str(src_cfg.get("company") or "")))
                else:
                    raw_jobs.extend(parse_json_job_feed(body, source=plat, company_default=str(src_cfg.get("company") or "")))
            except Exception as exc:
                source_errors.append(scrub_secrets(f"{url}: {type(exc).__name__}: {exc}")[:200])
            continue

        if stype == "recruiter_email":
            try:
                box = read_inbox(source_dir=str(src_cfg.get("source_dir") or ""), limit=int(src_cfg.get("limit") or 20))
                for item in (box or {}).get("items") or ():
                    if not isinstance(item, dict):
                        continue
                    ing = ingest_recruiter_email(
                        str(item.get("body") or item.get("summary") or ""),
                        sender=str(item.get("sender") or ""),
                        subject=str(item.get("subject") or ""),
                        profile=prof,
                        memory=None,
                    )
                    if ing.get("ok") and isinstance(ing.get("job"), dict):
                        j_rec = ing["job"]
                        # Keep verified sender email as recruiter_email for authorized replies.
                        m_em = _EMAIL_EXTRACT_RE.search(str(item.get("sender") or ""))
                        if m_em:
                            j_rec["recruiter_email"] = m_em.group(0)
                        raw_jobs.append(j_rec)
            except Exception as exc:
                source_errors.append(scrub_secrets(f"recruiter_email: {type(exc).__name__}"))
            continue

        source_errors.append(f"Unsupported source_type '{stype}'.")

    enriched: list[dict[str, Any]] = []
    for raw in raw_jobs:
        rec = score_and_enrich_job(raw, profile=prof, profiles=profs)
        # Preserve execution metadata that score_and_enrich_job doesn't model explicitly.
        if raw.get("automation_permitted"):
            rec["automation_permitted"] = True
        if raw.get("recruiter_email"):
            rec["recruiter_email"] = str(raw["recruiter_email"]).strip()
        elif raw.get("source") == "recruiter_email":
            m_em = _EMAIL_EXTRACT_RE.search(str(raw.get("description") or ""))
            if m_em:
                rec["recruiter_email"] = m_em.group(0)
        enriched.append(rec)

    ranked = deduplicate_and_rank_jobs(enriched)
    persisted = 0
    if memory is not None and hasattr(memory, "upsert_discovered_job"):
        for rec in ranked:
            ok, _jid, _msg = memory.upsert_discovered_job(rec)
            if ok:
                persisted += 1
    return {
        "ok": True,
        "discovered_count": len(ranked),
        "persisted_count": persisted,
        "jobs": ranked,
        "source_errors": source_errors,
    }


def prepare_application_package(
    job: dict[str, Any],
    *,
    profile: dict[str, Any] | None = None,
    out_dir: Path | None = None,
    allowed_roots: list[Path] | None = None,
    resume_dir: Path | str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Generate tailored ATS resume, cover letter, truthful answers, and resume selection."""
    prof = profile if profile is not None else load_candidate_profile()
    ats = generate_ats_resume(job, profile=prof, out_dir=out_dir, allowed_roots=allowed_roots, dry_run=dry_run)
    docs = generate_tailored_documents(job, profile=prof, out_dir=out_dir, allowed_roots=allowed_roots, dry_run=dry_run)
    ans = prepare_application_answers(job, profile=prof)
    res_pick = select_resume(
        str(job.get("title") or ""),
        description=str(job.get("description") or ""),
        profile=prof,
        resume_dir=resume_dir,
    )
    selected_resume = str(res_pick.get("selected_resume") or "") if res_pick.get("ok") else str(ats.get("path") or "")
    email_subj = ""
    email_body = ""
    rec_email = str(job.get("recruiter_email") or "").strip()
    if rec_email:
        em_draft = draft_recruiter_email(job, rec_email, profile=prof)
        if em_draft.get("ok"):
            email_subj = str(em_draft.get("subject") or "")
            email_body = str(em_draft.get("body") or "")
    return {
        "ok": bool(ats.get("ok") and docs.get("ok")),
        "state": "prepared",
        "resume_version": str(ats.get("resume_version") or ""),
        "ats_resume_path": str(ats.get("path") or ""),
        "selected_resume": selected_resume,
        "cover_letter_path": str(docs.get("draft_path") or ""),
        "cover_letter": str(docs.get("message") or "") if dry_run else (
            Path(str(docs.get("draft_path"))).read_text(encoding="utf-8", errors="replace")
            if docs.get("draft_path") and Path(str(docs.get("draft_path"))).is_file()
            else ""
        ),
        "answers": dict(ans.get("answers") or {}),
        "missing_info": list(dict.fromkeys(list(ats.get("missing_info") or []) + list(ans.get("missing_or_uncertain") or []))),
        "recruiter_email": rec_email,
        "email_subject": email_subj,
        "email_body": email_body,
    }


def run_auto_apply_cycle(
    jobs: list[dict[str, Any]],
    *,
    policy: dict[str, Any] | None = None,
    policy_path: Path | None = None,
    profile: dict[str, Any] | None = None,
    memory: Any = None,
    adapters: dict[str, BaseChannelAdapter] | None = None,
    out_dir: Path | None = None,
    allowed_roots: list[Path] | None = None,
    resume_dir: Path | str | None = None,
    dry_run: bool = False,
    stop_event: Any = None,
) -> dict[str, Any]:
    """Execute one autonomous policy-gated AutoApply cycle over ranked job dicts."""
    prof = profile if profile is not None else load_candidate_profile()
    ad_map = adapters if adapters is not None else build_default_adapters()
    pol_path = Path(policy_path) if policy_path is not None else DEFAULT_AUTO_APPLY_POLICY_PATH

    def _current_policy() -> dict[str, Any]:
        # Re-read policy file before each application when no explicit override dict is passed,
        # so immediate Pause/Disable takes effect mid-batch!
        return dict(policy) if policy is not None else load_auto_apply_policy(pol_path)

    pol0 = _current_policy()
    p_hash = policy_digest(pol0)
    results: list[dict[str, Any]] = []
    counts = {
        "prepared": 0,
        "submitted": 0,
        "delivered": 0,
        "confirmed": 0,
        "failed": 0,
        "blocked_policy": 0,
        "blocked_security": 0,
        "blocked_scam": 0,
        "skipped_duplicate": 0,
        "skipped_filter": 0,
        "daily_cap_reached": 0,
    }

    sent_today = int(memory.count_applications_sent_today()) if (memory is not None and hasattr(memory, "count_applications_sent_today")) else 0

    for raw_job in jobs or ():
        if stop_event is not None and getattr(stop_event, "is_set", lambda: False)():
            results.append({"ok": False, "state": "paused", "reason": "Stop signal received."})
            break
        pol = _current_policy()
        p_hash = policy_digest(pol)
        if not bool(pol.get("enabled")):
            results.append({"ok": False, "state": "policy_disabled", "reason": "AutoApply policy disabled."})
            break
        if bool(pol.get("paused")):
            results.append({"ok": False, "state": "policy_paused", "reason": "AutoApply paused — halted before next job."})
            break

        job = dict(raw_job)
        if "dedupe_key" not in job or "match_score" not in job:
            enriched = score_and_enrich_job(job, profile=prof)
            if job.get("automation_permitted"):
                enriched["automation_permitted"] = True
            if job.get("recruiter_email"):
                enriched["recruiter_email"] = job["recruiter_email"]
            job = enriched

        dk = str(job.get("dedupe_key") or "")
        comp = str(job.get("company") or "")
        role = str(job.get("title") or "")
        url = str(job.get("url") or "")
        src = str(job.get("source") or "user_url")
        channel = normalize_channel(str(job.get("application_method") or ""), src)

        already = bool(
            memory is not None
            and hasattr(memory, "has_applied_dedupe_key")
            and memory.has_applied_dedupe_key(dk, company=comp, role=role)
        )
        ok_pol, code, reasons = evaluate_job_against_policy(
            job,
            pol,
            submitted_today=sent_today,
            already_applied=already,
        )
        if not ok_pol:
            if code in counts:
                counts[code] += 1
            if memory is not None and hasattr(memory, "log_application_audit") and code in {
                "blocked_policy", "blocked_scam", "skipped_duplicate", "skipped_filter", "daily_cap_reached",
            }:
                memory.log_application_audit(
                    state=code, company=comp, role=role, dedupe_key=dk, channel=channel, source=src,
                    url=url, policy_hash=p_hash, error_detail="; ".join(reasons),
                )
            results.append({"ok": False, "title": role, "company": comp, "channel": channel, "state": code, "reasons": reasons})
            if code == "daily_cap_reached":
                break
            continue

        # Prepare truthful application package first and record permanent 'prepared' state.
        pkg = prepare_application_package(
            job, profile=prof, out_dir=out_dir, allowed_roots=allowed_roots, resume_dir=resume_dir, dry_run=dry_run
        )
        counts["prepared"] += 1
        job_id: int | None = None
        if memory is not None and hasattr(memory, "upsert_job_application") and not dry_run:
            _ok_t, job_id, _m = memory.upsert_job_application(
                comp or "Unknown Employer",
                role or "Role",
                location=str(job.get("location") or ""),
                platform=channel,
                url=url if url.lower().startswith("https://") else "",
                status="resume_ready",
                resume_version=pkg["resume_version"],
                email_status="draft_ready" if channel == "recruiter_email" else "none",
                dedupe_key=dk,
                notes=f"AutoApply prepared package ({pkg['resume_version']}).",
            )
            if job_id is not None and hasattr(memory, "update_job_application_meta"):
                memory.update_job_application_meta(
                    job_id,
                    application_state="prepared",
                    cover_letter_path=pkg["cover_letter_path"],
                    answers_json=json.dumps(pkg["answers"], ensure_ascii=False),
                )
        if memory is not None and hasattr(memory, "log_application_audit") and not dry_run:
            memory.log_application_audit(
                state="prepared", job_id=job_id, company=comp, role=role, dedupe_key=dk,
                channel=channel, source=src, url=url, resume_version=pkg["resume_version"],
                cover_letter_path=pkg["cover_letter_path"], recipient=pkg["recruiter_email"],
                policy_hash=p_hash, evidence={"missing_info": pkg["missing_info"]},
            )

        if dry_run:
            results.append({
                "ok": True, "dry_run": True, "title": role, "company": comp, "channel": channel,
                "state": "prepared", "resume_version": pkg["resume_version"], "reasons": reasons,
            })
            continue

        # Re-check policy immediately before submitting (guards against mid-package Pause/Disable).
        pol_now = _current_policy()
        if not bool(pol_now.get("enabled")) or bool(pol_now.get("paused")) or not bool(pol_now.get("standing_auth_enabled")):
            results.append({"ok": False, "title": role, "company": comp, "channel": channel, "state": "policy_paused", "reasons": ["Paused/disabled right before submit."]})
            break

        adapter = ad_map.get(channel)
        if adapter is None:
            counts["blocked_policy"] += 1
            if memory is not None and hasattr(memory, "log_application_audit"):
                memory.log_application_audit(
                    state="blocked_policy", job_id=job_id, company=comp, role=role, dedupe_key=dk,
                    channel=channel, source=src, url=url, policy_hash=p_hash, error_detail=f"No adapter registered for '{channel}'.",
                )
            results.append({"ok": False, "title": role, "company": comp, "channel": channel, "state": "blocked_policy", "reasons": [f"No adapter for '{channel}'."]})
            continue

        official_ok = bool((pol_now.get("official_api_authorized") or {}).get(channel, False))
        ares = adapter.submit(
            job,
            pkg,
            standing_auth_enabled=bool(pol_now.get("standing_auth_enabled")),
            official_api_authorized=official_ok,
        )
        st = ares.state
        if st in counts:
            counts[st] += 1
        if ares.ok and st in {"submitted", "delivered", "confirmed"}:
            sent_today += 1
            if memory is not None and hasattr(memory, "upsert_job_application"):
                ok_u, ujid, _ = memory.upsert_job_application(
                    comp or "Unknown Employer",
                    role or "Role",
                    location=str(job.get("location") or ""),
                    platform=channel,
                    url=url if url.lower().startswith("https://") else "",
                    status="submitted",
                    next_followup_ts=time.time() + 5 * 86400.0,
                    resume_version=pkg["resume_version"],
                    email_status=st if channel == "recruiter_email" else "none",
                    dedupe_key=dk,
                    notes=f"AutoApply {st} via {channel} (ref={ares.confirmation_id or ares.message_id or 'pending'}).",
                )
                target_id = ujid if ujid is not None else job_id
                if ok_u and target_id is not None and hasattr(memory, "update_job_application_meta"):
                    memory.update_job_application_meta(
                        target_id,
                        application_state=st,
                        confirmation_id=ares.confirmation_id or ares.message_id,
                        cover_letter_path=pkg["cover_letter_path"],
                        answers_json=json.dumps(pkg["answers"], ensure_ascii=False),
                    )
        elif job_id is not None and memory is not None and hasattr(memory, "update_job_application_meta"):
            memory.update_job_application_meta(job_id, application_state=st)

        if memory is not None and hasattr(memory, "log_application_audit"):
            memory.log_application_audit(
                state=st,
                job_id=job_id,
                company=comp,
                role=role,
                dedupe_key=dk,
                channel=channel,
                source=src,
                url=url,
                resume_version=pkg["resume_version"],
                cover_letter_path=pkg["cover_letter_path"],
                recipient=pkg["recruiter_email"],
                confirmation_id=ares.confirmation_id,
                message_id=ares.message_id,
                policy_hash=p_hash,
                error_detail=ares.error,
                evidence=ares.evidence,
            )
        results.append({
            "ok": ares.ok,
            "title": role,
            "company": comp,
            "channel": channel,
            "state": st,
            "confirmation_id": ares.confirmation_id,
            "message_id": ares.message_id,
            "delivery_verified": ares.delivery_verified,
            "requires_manual_action": ares.requires_manual_action,
            "error": ares.error,
        })

    return {
        "ok": True,
        "dry_run": bool(dry_run),
        "policy_hash": p_hash,
        "submitted_today": sent_today,
        "counts": counts,
        "results": results,
    }


def process_recruiter_reply_for_interview(
    message: dict[str, Any],
    *,
    memory: Any,
    job_id: int | None = None,
) -> dict[str, Any]:
    """Detect interview invitations in authorized recruiter correspondence (never auto-replies)."""
    subj = str(message.get("subject") or "")
    body = str(message.get("body") or message.get("summary") or "")
    sender = str(message.get("sender") or "")
    if not _INTERVIEW_RE.search(f"{subj}\n{body}"):
        return {"ok": True, "is_interview_invite": False, "updated": False}
    comp = sender.split("@", 1)[1].split(".", 1)[0].title() if "@" in sender else "Employer"
    updated = False
    if memory is not None:
        if job_id is not None and hasattr(memory, "update_job_status"):
            ok_u, _ = memory.update_job_status(job_id, "interview_scheduled", email_status="interview_invite", notes=scrub_secrets(f"Interview invite: {subj}")[:400])
            updated = bool(ok_u)
        if hasattr(memory, "log_application_audit"):
            memory.log_application_audit(
                state="interview_scheduled",
                job_id=job_id,
                company=comp,
                role=subj[:120],
                channel="recruiter_email",
                source="recruiter_email",
                recipient=sender,
                evidence={"subject": subj[:140]},
            )
    return {
        "ok": True,
        "is_interview_invite": True,
        "updated": updated,
        "subject": subj[:140],
        "sender": sender[:120],
        "note": "Interview invitation recorded — review calendar and respond manually.",
    }


def build_auto_apply_reports(memory: Any, *, policy_path: Path | None = None, now_ts: float | None = None) -> dict[str, Any]:
    """Build combined dashboard/CLI KPIs, daily/weekly reports, and active adapter status."""
    pol = load_auto_apply_policy(policy_path)
    metrics = memory.build_application_metrics(now_ts=now_ts) if (memory is not None and hasattr(memory, "build_application_metrics")) else {}
    ad_status = {k: v.capability_status() for k, v in build_default_adapters().items()}
    return {
        "ok": True,
        "policy": pol,
        "policy_hash": policy_digest(pol),
        "metrics": metrics,
        "adapters": ad_status,
    }
