"""Email draft, watch-resume, and job search/tracking CLI command handlers."""

from __future__ import annotations

import argparse
import os
from typing import Any


def _cmd_email(args: argparse.Namespace, *, cli_mod: Any = None) -> int:
    _cli = cli_mod
    if _cli is None:
        from . import cli as _cli
    from .email_drafter import open_email_draft

    to_target = str(args.to or "").strip()
    body_text = " ".join(args.body or []).strip()
    subj = str(getattr(args, "subject", "") or "").strip()
    if not body_text and not subj:
        _cli._emit(json_mode=args.json, ok=False, command="email", status="usage_error", error='Usage: aero email <to> "<topic or message>" [--subject "..."] [--gmail]')
        return 2
    brain = None if (args.no_llm or args.dry_run) else _cli._make_brain(args)
    res = open_email_draft(
        to_target,
        body_text,
        subject=subj,
        mode="gmail" if getattr(args, "gmail", False) else "mailto",
        brain=brain,
        dry_run=bool(args.dry_run),
    )
    ok = bool(res.get("ok"))
    status = "dry_run" if (ok and args.dry_run) else ("ok" if ok else "error")
    _cli._emit(json_mode=args.json, ok=ok, command="email", status=status, data=res, human_text=str(res.get("message") or ""), error=None if ok else str(res.get("error") or ""))
    return 0 if ok else 1


def _cmd_resume(args: argparse.Namespace, *, cli_mod: Any = None) -> int:
    _cli = cli_mod
    if _cli is None:
        from . import cli as _cli
    import webbrowser
    from .watch_history import resolve_resume_video

    mem = _cli.MemoryStore()
    act = str(getattr(args, "action", "video") or "video").strip().lower()
    if act == "list":
        rows = mem.list_watch_history(limit=max(1, min(100, int(getattr(args, "limit", 15)))))
        lines = [
            f"  [{r['id']}] ({r['kind']}, {r['position_sec']}s) {r['title']} -> {r['target']}"
            for r in rows
        ]
        human = "\n".join(lines) if lines else "No watch history recorded yet."
        _cli._emit(json_mode=args.json, ok=True, command="resume", status="ok", data={"items": rows}, human_text=human)
        return 0
    day_off = 1 if getattr(args, "yesterday", False) else None
    q = str(getattr(args, "query", "") or "").strip()
    res = resolve_resume_video(mem, day_offset=day_off, query=q)
    if not res.get("ok"):
        _cli._emit(json_mode=args.json, ok=False, command="resume", status="not_found", data=res, error=str(res.get("error") or "No video found."))
        return 1
    tgt = str(res["target"])
    if not args.dry_run:
        try:
            if tgt.lower().startswith(("http://", "https://")):
                webbrowser.open_new_tab(tgt)
            else:
                os.startfile(tgt)  # noqa: S606
        except Exception as exc:
            _cli._emit(json_mode=args.json, ok=False, command="resume", status="error", data=res, error=str(exc))
            return 1
    verb = "Would resume" if args.dry_run else "Resumed"
    human = f"{verb} '{res['title']}' ({res.get('note', '')}) -> {tgt}"
    _cli._emit(json_mode=args.json, ok=True, command="resume", status="dry_run" if args.dry_run else "ok", data=res, human_text=human)
    return 0


def _cmd_jobs(args: argparse.Namespace, *, cli_mod: Any = None) -> int:
    _cli = cli_mod
    if _cli is None:
        from . import cli as _cli
    from .job_assistant import load_candidate_profile, prepare_job_application, save_candidate_profile, search_jobs

    toks = [str(t) for t in (args.role or [])]
    first = toks[0].strip().lower() if toks else ""
    if first == "profile":
        sub = toks[1].strip().lower() if len(toks) > 1 else "show"
        if sub == "show":
            prof = load_candidate_profile()
            lines = [f"  {k}: {v or '(not set)'}" for k, v in prof.items()]
            _cli._emit(json_mode=args.json, ok=True, command="jobs", status="ok", data={"profile": prof}, human_text="\n".join(lines))
            return 0
        if sub == "init":
            prof = load_candidate_profile()
            res = save_candidate_profile({k: v for k, v in prof.items()})
            _cli._emit(json_mode=args.json, ok=bool(res.get("ok")), command="jobs", status="ok" if res.get("ok") else "error", data=res, human_text=f"Initialized profile: {res.get('path')}" if res.get("ok") else None, error=None if res.get("ok") else str(res.get("error")))
            return 0 if res.get("ok") else 1
        if sub == "set":
            updates: dict[str, str] = {}
            for pair in toks[2:]:
                if "=" not in pair:
                    _cli._emit(json_mode=args.json, ok=False, command="jobs", status="usage_error", error="Usage: aero jobs profile set key=value ...")
                    return 2
                k, v = pair.split("=", 1)
                updates[k.strip()] = v.strip()
            if not updates:
                _cli._emit(json_mode=args.json, ok=False, command="jobs", status="usage_error", error="Usage: aero jobs profile set key=value ...")
                return 2
            res = save_candidate_profile(updates)
            _cli._emit(json_mode=args.json, ok=bool(res.get("ok")), command="jobs", status="ok" if res.get("ok") else "blocked", data=res, human_text=f"Updated profile ({', '.join(updates.keys())})." if res.get("ok") else None, error=None if res.get("ok") else str(res.get("error")))
            return 0 if res.get("ok") else 1
        _cli._emit(json_mode=args.json, ok=False, command="jobs", status="usage_error", error="Usage: aero jobs profile [show|init|set key=value]")
        return 2

    if first == "prefill":
        raw_p = str(getattr(args, "platform", "") or "").strip()
        hint = (raw_p.split(",")[0].strip().lower() if raw_p else (toks[1].strip().lower() if len(toks) > 1 else "linkedin"))
        res = prepare_job_application(url_hint=hint, dry_run=bool(args.dry_run))
        ok = bool(res.get("ok"))
        st = "dry_run" if (ok and args.dry_run) else str(res.get("status") or ("ok" if ok else "error"))
        _cli._emit(json_mode=args.json, ok=ok, command="jobs", status=st, data=res, human_text=str(res.get("message") or ""), error=None if ok else str(res.get("message") or res.get("error") or ""))
        return 0 if ok else 1

    if first == "autoapply":
        from .auto_apply_engine import build_auto_apply_reports, run_auto_apply_cycle
        from .auto_apply_policy import disable_auto_apply, load_auto_apply_policy, save_auto_apply_policy, set_auto_apply_paused

        mem = _cli.MemoryStore()
        sub = toks[1].strip().lower() if len(toks) > 1 else "status"
        if sub in {"status", "report"}:
            rep = build_auto_apply_reports(mem)
            m = rep.get("metrics") or {}
            p = rep.get("policy") or {}
            txt = (
                f"AutoApply: enabled={p.get('enabled')} paused={p.get('paused')} standing_auth={p.get('standing_auth_enabled')} "
                f"cap={m.get('submitted_today', 0)}/{p.get('max_daily_applications', 10)}\n"
                f"  discovered={m.get('jobs_discovered', 0)} shortlisted={m.get('jobs_shortlisted', 0)} "
                f"prepared={m.get('applications_prepared', 0)} submitted={m.get('applications_submitted', 0)} "
                f"delivered={m.get('applications_delivered', 0)} confirmed={m.get('applications_confirmed', 0)} "
                f"recruiter_emails={m.get('recruiter_emails_sent', 0)} failed={m.get('failed_applications', 0)} "
                f"interviews={m.get('interview_invitations', 0)}"
            )
            _cli._emit(json_mode=args.json, ok=True, command="jobs", status="ok", data=rep, human_text=txt)
            return 0
        if sub == "policy":
            pol = load_auto_apply_policy()
            lines = [f"  {k}: {v}" for k, v in pol.items()]
            _cli._emit(json_mode=args.json, ok=True, command="jobs", status="ok", data={"policy": pol}, human_text="\n".join(lines))
            return 0
        if sub == "set":
            updates: dict[str, Any] = {}
            for pair in toks[2:]:
                if "=" not in pair:
                    _cli._emit(json_mode=args.json, ok=False, command="jobs", status="usage_error", error="Usage: aero jobs autoapply set key=value ...")
                    return 2
                k, v = pair.split("=", 1)
                updates[k.strip()] = v.strip()
            if not updates:
                _cli._emit(json_mode=args.json, ok=False, command="jobs", status="usage_error", error="Usage: aero jobs autoapply set key=value ...")
                return 2
            res = save_auto_apply_policy(updates)
            _cli._emit(json_mode=args.json, ok=bool(res.get("ok")), command="jobs", status="ok" if res.get("ok") else "blocked", data=res, human_text=f"Updated AutoApply policy (hash={res.get('policy_hash')})." if res.get("ok") else None, error=None if res.get("ok") else str(res.get("error")))
            return 0 if res.get("ok") else 1
        if sub == "enable":
            res = save_auto_apply_policy({"enabled": True, "paused": False, "standing_auth_enabled": True})
            _cli._emit(json_mode=args.json, ok=bool(res.get("ok")), command="jobs", status="ok" if res.get("ok") else "error", data=res, human_text="AutoApply enabled with standing authorization on permitted channels." if res.get("ok") else None, error=None if res.get("ok") else str(res.get("error")))
            return 0 if res.get("ok") else 1
        if sub == "pause":
            res = set_auto_apply_paused(True)
            _cli._emit(json_mode=args.json, ok=bool(res.get("ok")), command="jobs", status="ok" if res.get("ok") else "error", data=res, human_text="AutoApply paused immediately.")
            return 0 if res.get("ok") else 1
        if sub == "resume":
            res = set_auto_apply_paused(False)
            _cli._emit(json_mode=args.json, ok=bool(res.get("ok")), command="jobs", status="ok" if res.get("ok") else "error", data=res, human_text="AutoApply resumed.")
            return 0 if res.get("ok") else 1
        if sub == "disable":
            res = disable_auto_apply()
            _cli._emit(json_mode=args.json, ok=bool(res.get("ok")), command="jobs", status="ok" if res.get("ok") else "error", data=res, human_text="AutoApply disabled immediately.")
            return 0 if res.get("ok") else 1
        if sub == "audit":
            rows = mem.list_application_audit(limit=50)
            lines = [f"  [{r['day_key']}] {r['state']} {r['company']} — {r['role']} ({r['channel']}) ref={r['confirmation_id'] or r['message_id'] or '-'}" for r in rows]
            _cli._emit(json_mode=args.json, ok=True, command="jobs", status="ok", data={"audit": rows}, human_text="\n".join(lines) if lines else "No application audit entries yet.")
            return 0
        if sub == "run":
            jobs = mem.list_discovered_jobs(limit=50)
            res = run_auto_apply_cycle(jobs, memory=mem, dry_run=bool(args.dry_run))
            c = res.get("counts") or {}
            txt = f"AutoApply cycle ({'dry-run' if args.dry_run else 'live'}): prepared={c.get('prepared', 0)} submitted={c.get('submitted', 0)} delivered={c.get('delivered', 0)} confirmed={c.get('confirmed', 0)} failed={c.get('failed', 0)} blocked_policy={c.get('blocked_policy', 0)} blocked_scam={c.get('blocked_scam', 0)}"
            _cli._emit(json_mode=args.json, ok=True, command="jobs", status="dry_run" if args.dry_run else "ok", data=res, human_text=txt)
            return 0
        _cli._emit(json_mode=args.json, ok=False, command="jobs", status="usage_error", error="Usage: aero jobs autoapply [status|policy|set key=val|enable|pause|resume|disable|run|audit|report]")
        return 2

    if first == "track":
        import datetime as _dt
        from .job_assistant import format_job_stats, format_job_tracker_table

        mem = _cli.MemoryStore()
        sub = toks[1].strip().lower() if len(toks) > 1 else "list"
        raw_fu = str(getattr(args, "followup", "") or "").strip()
        fu_ts: float | None = None
        if raw_fu:
            try:
                fu_ts = _dt.datetime.strptime(raw_fu, "%Y-%m-%d").timestamp()
            except ValueError:
                _cli._emit(json_mode=args.json, ok=False, command="jobs", status="usage_error", error="Invalid --followup date (use YYYY-MM-DD).")
                return 2
        if sub == "stats":
            st = mem.job_application_stats()
            _cli._emit(json_mode=args.json, ok=True, command="jobs", status="ok", data=st, human_text=format_job_stats(st))
            return 0
        if sub == "followup":
            due_rows = mem.list_job_applications(due_before=_dt.datetime.now().timestamp(), limit=50)
            _cli._emit(json_mode=args.json, ok=True, command="jobs", status="ok", data={"applications": due_rows}, human_text=format_job_tracker_table(due_rows) if due_rows else "No overdue job follow-ups.")
            return 0
        if sub == "add":
            comp = str(getattr(args, "company", "") or "").strip()
            r_txt = " ".join(toks[2:]).strip()
            if not comp or not r_txt:
                _cli._emit(json_mode=args.json, ok=False, command="jobs", status="usage_error", error="Usage: aero jobs track add <role> --company <name> [--status shortlisted] [--url https://...] [--followup YYYY-MM-DD]")
                return 2
            st_val = str(getattr(args, "status", "") or "shortlisted").strip().lower()
            plat_val = str(getattr(args, "platform", "") or "").strip()
            ok, jid, msg = mem.upsert_job_application(
                comp,
                r_txt,
                location=str(getattr(args, "location", "") or ""),
                platform=plat_val,
                url=str(getattr(args, "url", "") or ""),
                status=st_val,
                next_followup_ts=fu_ts,
                notes=str(getattr(args, "notes", "") or ""),
            )
            _cli._emit(json_mode=args.json, ok=ok, command="jobs", status="ok" if ok else "error", data={"id": jid, "message": msg}, human_text=msg if ok else None, error=None if ok else msg)
            return 0 if ok else 1
        if sub == "update":
            if len(toks) < 3 or not toks[2].isdigit():
                _cli._emit(json_mode=args.json, ok=False, command="jobs", status="usage_error", error="Usage: aero jobs track update <id> --status <status> [--followup YYYY-MM-DD] [--notes ...]")
                return 2
            st_val = str(getattr(args, "status", "") or "").strip().lower()
            if not st_val:
                _cli._emit(json_mode=args.json, ok=False, command="jobs", status="usage_error", error="Pass --status (shortlisted|applied|interview|offer|rejected|withdrawn).")
                return 2
            notes_arg = str(getattr(args, "notes", "") or "")
            ok, msg = mem.update_job_status(int(toks[2]), st_val, next_followup_ts=fu_ts, notes=notes_arg if notes_arg else None)
            _cli._emit(json_mode=args.json, ok=ok, command="jobs", status="ok" if ok else "error", data={"id": int(toks[2]), "status": st_val}, human_text=msg if ok else None, error=None if ok else msg)
            return 0 if ok else 1
        if sub == "list":
            st_flt = str(getattr(args, "status", "") or "").strip().lower() or None
            rows = mem.list_job_applications(status=st_flt, limit=50)
            _cli._emit(json_mode=args.json, ok=True, command="jobs", status="ok", data={"applications": rows}, human_text=format_job_tracker_table(rows))
            return 0
        _cli._emit(json_mode=args.json, ok=False, command="jobs", status="usage_error", error="Usage: aero jobs track [list|add|update|followup|stats]")
        return 2

    role = " ".join(toks).strip()
    loc = str(getattr(args, "location", "India") or "India").strip()
    raw_p = str(getattr(args, "platform", "") or "").strip()
    plats = [p.strip().lower() for p in raw_p.split(",") if p.strip()] if raw_p else None
    res = search_jobs(
        role,
        location=loc,
        platforms=plats,
        open_browser=not bool(getattr(args, "no_open", False)),
        save_report=not bool(getattr(args, "no_save", False)),
        dry_run=bool(args.dry_run),
    )
    ok = bool(res.get("ok"))
    if ok and bool(getattr(args, "track", False)) and not args.dry_run:
        mem = _cli.MemoryStore()
        for entry in (res.get("urls") or [])[:5]:
            if isinstance(entry, dict) and entry.get("url"):
                mem.upsert_job_application(
                    f"{entry.get('platform', 'search').title()} Search",
                    role,
                    location=loc,
                    platform=str(entry.get("platform") or ""),
                    url=str(entry.get("url") or ""),
                    status="shortlisted",
                )
    status = "dry_run" if (ok and args.dry_run) else ("ok" if ok else "error")
    _cli._emit(json_mode=args.json, ok=ok, command="jobs", status=status, data=res, human_text=str(res.get("message") or ""), error=None if ok else str(res.get("error") or ""))
    return 0 if ok else 1
