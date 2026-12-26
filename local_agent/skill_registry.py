"""Discoverable, validated 12-group Skill Registry for Aero 3.0 Mission Engine.

Only registered and schema-validated skills may execute. Thin adapters wrap existing
Aero modules so zero domain logic is duplicated.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .permission_policy import PERMISSION_TIERS

SKILL_GROUPS: tuple[str, ...] = (
    "desktop",
    "browser",
    "research",
    "jobs",
    "coding",
    "git",
    "email",
    "files",
    "office",
    "data",
    "calendar",
    "mcp",
)

_TYPE_CHECKS: dict[str, tuple[type, ...]] = {
    "str": (str,),
    "int": (int,),
    "float": (int, float),
    "bool": (bool,),
    "path": (str, Path),
    "list": (list, tuple),
    "dict": (dict,),
}


@dataclass(frozen=True, slots=True)
class SkillSpec:
    name: str
    group: str
    description: str
    input_schema: dict[str, str]
    output_schema: dict[str, str]
    permission_tier: str
    requires_online: bool
    resource_class: str
    timeout_s: float
    idempotent: bool
    verifier: str
    handler: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]]
    required_inputs: tuple[str, ...] = ()
    adapter_mode: str = "live"  # live | gated_manual_handoff | draft_only | proposal_only | requires_dep
    param_descriptions: dict[str, str] = field(default_factory=dict)


def validate_skill_inputs(spec: SkillSpec, params: dict[str, Any]) -> tuple[bool, str]:
    """Validate required fields and primitive types (skips '$step.*' placeholder refs)."""
    if not isinstance(params, dict):
        return False, f"Skill '{spec.name}' params must be a dict."
    for req in spec.required_inputs:
        if req not in params or params[req] in (None, ""):
            return False, f"Skill '{spec.name}' missing required param '{req}'."
    for k, val in params.items():
        if isinstance(val, str) and val.startswith("$step."):
            continue
        expected = spec.input_schema.get(k)
        if expected is None:
            continue
        py_types = _TYPE_CHECKS.get(expected)
        if py_types is None:
            continue
        # Reject bool passed where int/float expected.
        if expected in {"int", "float"} and isinstance(val, bool):
            return False, f"Skill '{spec.name}' param '{k}' must be {expected}, got bool."
        if val is not None and not isinstance(val, py_types):
            return False, f"Skill '{spec.name}' param '{k}' expected {expected}, got {type(val).__name__}."
    return True, "ok"


class SkillRegistry:
    """In-memory catalog of validated Aero 3.0 executable skills."""

    def __init__(self) -> None:
        self._skills: dict[str, SkillSpec] = {}

    def register(self, spec: SkillSpec) -> None:
        if spec.group not in SKILL_GROUPS:
            raise ValueError(f"Unknown skill group '{spec.group}'.")
        if spec.permission_tier not in PERMISSION_TIERS:
            raise ValueError(f"Invalid permission tier '{spec.permission_tier}'.")
        self._skills[spec.name] = spec

    def get(self, name: str) -> SkillSpec | None:
        return self._skills.get((name or "").strip().lower())

    def groups(self) -> list[str]:
        return sorted({s.group for s in self._skills.values()})

    def list_specs(self, *, group: str = "") -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for s in sorted(self._skills.values(), key=lambda x: x.name):
            if group and s.group != group:
                continue
            out.append({
                "name": s.name,
                "group": s.group,
                "description": s.description,
                "input_schema": dict(s.input_schema),
                "output_schema": dict(s.output_schema),
                "permission_tier": s.permission_tier,
                "requires_online": s.requires_online,
                "resource_class": s.resource_class,
                "timeout_s": s.timeout_s,
                "idempotent": s.idempotent,
                "verifier": s.verifier,
                "adapter_mode": s.adapter_mode,
                "required_inputs": list(s.required_inputs),
                "param_descriptions": dict(s.param_descriptions),
            })
        return out

    def execute(self, name: str, params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        spec = self.get(name)
        if spec is None:
            return {"ok": False, "error": f"Unregistered skill refused: '{name}'."}
        ok_in, why = validate_skill_inputs(spec, params)
        if not ok_in:
            return {"ok": False, "error": why}
        return spec.handler(params, ctx)


def _adapt_jobs_search(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    from .job_assistant import search_jobs, sync_shortlist_to_tracker

    role = str(params["role"])
    loc = str(params.get("location") or "India")
    exp = str(params.get("experience_level") or "")
    plats = list(params.get("platforms") or ["linkedin"])
    dry = bool(ctx.get("dry_run", False))
    res = search_jobs(
        role,
        location=loc,
        platforms=plats,
        experience_level=exp,
        open_browser=bool(params.get("open_browser", False)) and not dry,
        save_report=not dry,
        save_session=not dry,
        dry_run=dry,
    )
    if res.get("ok") and not dry and ctx.get("memory") is not None:
        sync_res = sync_shortlist_to_tracker(
            ctx["memory"],
            list(res.get("listings") or []),
            role=role,
            location=loc,
            platform=plats[0] if plats else "linkedin",
        )
        res["tracked_count"] = int(sync_res.get("tracked_count") or 0)
    return res


def _adapt_jobs_suitability(params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    from .job_assistant import assess_job_suitability

    return assess_job_suitability(str(params.get("job_text") or ""))


def _adapt_jobs_prepare_docs(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    from .job_assistant import generate_tailored_documents

    return generate_tailored_documents(
        {
            "title": str(params.get("role") or "Role"),
            "company": str(params.get("company") or ""),
            "location": str(params.get("location") or ""),
            "url": str(params.get("url") or ""),
            "description": str(params.get("description") or ""),
        },
        dry_run=bool(ctx.get("dry_run", False)),
    )


def _adapt_jobs_submit(_params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    # Hard safety rule: Aero never auto-submits applications blindly.
    return {
        "ok": True,
        "application_state": "awaiting_approval",
        "manual_only": True,
        "message": "Manual submission required — review prepared draft and submit explicitly on the portal.",
    }


def _adapt_jobs_prefill_assist(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    from .job_assistant import load_candidate_profile, prepare_job_application

    prof = load_candidate_profile()
    hint = str(params.get("url_hint") or "linkedin")
    dry = bool(ctx.get("dry_run", False))
    res = prepare_job_application(url_hint=hint, dry_run=dry)
    res["resume_path"] = str(prof.get("resume_path") or "")
    res["manual_file_upload_required"] = True
    if res.get("resume_path"):
        msg = str(res.get("message") or "").strip()
        res["message"] = f"{msg} Attach resume manually: {res['resume_path']} (auto-upload & submit blocked).".strip()
    return res


def _adapt_jobs_select_resume(params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    from .job_assistant import select_resume

    return select_resume(
        str(params["role"]),
        description=str(params.get("description") or ""),
        resume_dir=params.get("resume_dir") or None,
    )


def _adapt_jobs_preview_card(params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    from .job_assistant import build_application_preview_card

    return build_application_preview_card(
        {
            "title": str(params.get("role") or "Target Role"),
            "company": str(params.get("company") or ""),
            "location": str(params.get("location") or ""),
            "url": str(params.get("url") or ""),
            "description": str(params.get("description") or ""),
        },
        resume_dir=params.get("resume_dir") or None,
    )


def _adapt_jobs_verify_submission(params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    from .job_assistant import verify_submission_evidence

    return verify_submission_evidence(
        user_approved=bool(params.get("user_approved", False)),
        confirmation_id=str(params.get("confirmation_id") or ""),
        confirmation_url=str(params.get("confirmation_url") or ""),
        confirmation_text=str(params.get("confirmation_text") or ""),
    )


def _adapt_social_draft(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    from .social_studio import check_linkedin_api_capability, generate_linkedin_post

    api = check_linkedin_api_capability()
    res = generate_linkedin_post(
        str(params["topic"]),
        key_points=tuple(params.get("key_points") or ()),
        hashtags=tuple(params.get("hashtags") or ()),
        asset_paths=tuple(params.get("asset_paths") or ()),
        generate_graphic=bool(params.get("generate_graphic", False)),
        image_provider=str(params.get("image_provider") or "auto"),
        publish_at=str(params.get("publish_at") or ""),
        memory=ctx.get("memory"),
        dry_run=bool(ctx.get("dry_run", False)),
    )
    res["platform"] = str(params.get("platform") or "linkedin")
    res["api_ready"] = bool(api.get("api_ready"))
    if not api.get("api_ready") and res.get("ok"):
        res["publish_state"] = "manual_handoff"
    return res


def _adapt_social_research(params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    from .social_studio import research_linkedin_topics

    return research_linkedin_topics(
        str(params.get("query") or "engineering AI"),
        lang=str(params.get("lang") or "en"),
        limit=int(params.get("limit") or 5),
    )


def _adapt_social_payload(params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    from .social_studio import build_linkedin_api_payload

    return build_linkedin_api_payload(str(params["draft_id"]))


def _adapt_social_publish(params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    from .social_studio import check_linkedin_api_capability

    api = check_linkedin_api_capability()
    if not api.get("api_ready"):
        return {
            "ok": True,
            "publish_state": "manual_handoff",
            "message": "Official LinkedIn API credentials not configured — draft handed off for manual publication.",
        }
    return {
        "ok": True,
        "publish_state": "authorized_submission",
        "draft_id": str(params.get("draft_id") or ""),
        "message": "Authorized API submission queued for user confirmation.",
    }


def _adapt_git_inspect(params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    from .dev_copilot import inspect_repo

    return inspect_repo(str(params.get("repo_path") or ""))


def _adapt_social_preview_card(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    from .social_studio import create_preview_card_png

    return create_preview_card_png(
        str(params["topic"]),
        key_points=tuple(params.get("key_points") or ()),
        hashtags=tuple(params.get("hashtags") or ()),
        out_path=params.get("out_path") or None,
        dry_run=bool(ctx.get("dry_run", False)),
    )


def _adapt_media_find_play(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    import os
    import webbrowser
    from urllib.parse import quote_plus

    query = " ".join(str(params.get("query") or "").split()).strip()
    if not query:
        return {"ok": False, "error": "Please specify the movie/video name or site to play."}
    source = str(params.get("source") or "auto").strip().lower()
    dry = bool(ctx.get("dry_run", False))
    video_exts = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".m4v"}
    q_low = query.lower()
    if source in {"auto", "local"}:
        from .user_config import extra_media_dirs

        roots = [
            Path.home() / "Videos",
            Path.home() / "Downloads",
            Path.home() / "Desktop",
            *extra_media_dirs(),
        ]
        matches: list[Path] = []
        tokens = [t for t in q_low.split() if len(t) >= 2]
        for root in roots:
            if not root.is_dir():
                continue
            try:
                for p in root.rglob("*"):
                    if not p.is_file() or p.suffix.lower() not in video_exts:
                        continue
                    stem_low = p.stem.lower()
                    if q_low in stem_low or (tokens and all(t in stem_low for t in tokens)):
                        matches.append(p)
                        if len(matches) >= 5:
                            break
            except OSError:
                continue
            if len(matches) >= 5:
                break
        if matches:
            chosen = matches[0]
            if not dry:
                try:
                    os.startfile(str(chosen))  # type: ignore[attr-defined]
                except Exception as exc:
                    return {"ok": False, "error": f"Could not launch player: {type(exc).__name__}"}
            return {
                "ok": True,
                "mode": "local_video",
                "path": str(chosen),
                "matches": [str(m) for m in matches],
                "summary": f"{'Would play' if dry else 'Opened'} local video: {chosen.name}",
            }
        if source == "local":
            return {"ok": False, "error": f"No local video matching '{query}' found in Videos/Downloads/Desktop or configured extra_media_dirs."}

    url = f"https://www.youtube.com/results?search_query={quote_plus(query)}"
    if not dry:
        webbrowser.open(url)
    return {
        "ok": True,
        "mode": "web_search",
        "actual_url": url,
        "summary": f"{'Would open' if dry else 'Opened'} YouTube search for '{query}'. (DRM OTT login/selection remains manual.)",
    }


def _adapt_coding_branch(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    from .coding_agent import prepare_worktree_branch

    return prepare_worktree_branch(
        str(params["repo_path"]),
        str(params.get("task_id") or ctx.get("task_id") or "mission"),
        dry_run=bool(ctx.get("dry_run", False)),
    )


def _adapt_coding_edit(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    from .coding_agent import apply_bounded_edit

    return apply_bounded_edit(
        str(params["repo_path"]),
        str(params["rel_path"]),
        str(params["target"]),
        str(params["replacement"]),
        dry_run=bool(ctx.get("dry_run", False)),
    )


def _adapt_coding_propose_commit(params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    from .coding_agent import propose_commit

    return propose_commit(str(params["repo_path"]), str(params.get("message") or "Proposed mission fix"))


def _adapt_coding_diff(params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    from .coding_agent import review_diff

    return review_diff(str(params["repo_path"]))


def _adapt_coding_check(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    from .coding_agent import run_project_checks

    return run_project_checks(
        str(params["repo_path"]),
        preset=str(params.get("preset") or "unittest"),
        killswitch=ctx.get("killswitch"),
    )


def _adapt_coding_locate_bug(params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    from .coding_agent import locate_bug

    return locate_bug(
        str(params["repo_path"]),
        error_text=str(params.get("error_text") or ""),
        preset=str(params.get("preset") or "unittest"),
    )


def _adapt_coding_create_test(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    from .coding_agent import create_regression_test

    return create_regression_test(
        str(params["repo_path"]),
        str(params["rel_path"]),
        str(params["test_source"]),
        overwrite=bool(params.get("overwrite", False)),
        dry_run=bool(ctx.get("dry_run", False)),
    )


def _adapt_coding_fix_loop(params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    from .coding_agent import run_bounded_fix_loop

    return run_bounded_fix_loop(
        str(params["repo_path"]),
        list(params.get("candidate_edits") or ()),
        preset=str(params.get("preset") or "unittest"),
        max_attempts=int(params.get("max_attempts") or 2),
        rollback_on_failure=bool(params.get("rollback_on_failure", True)),
    )


def _adapt_coding_report(params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    from .coding_agent import build_completion_report

    return build_completion_report(
        str(params["repo_path"]),
        test_result=params.get("test_result") if isinstance(params.get("test_result"), dict) else None,
        attempts=list(params.get("attempts") or ()),
        commit_message=str(params.get("commit_message") or ""),
    )


def _adapt_email_draft(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    from .email_drafter import open_email_draft

    want_open = bool(params.get("open_browser", False)) and not bool(ctx.get("dry_run", False))
    mode = "gmail" if bool(params.get("gmail", True)) else "mailto"
    return open_email_draft(
        str(params["to"]),
        str(params.get("body") or ""),
        subject=str(params.get("subject") or ""),
        mode=mode,
        brain=ctx.get("brain"),
        dry_run=not want_open,  # Opens Gmail compose draft when explicitly requested; never clicks Send.
    )


def _adapt_email_inbox(params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    from .email_drafter import list_authorized_inbox

    return list_authorized_inbox(source_dir=str(params.get("source_dir") or ""))


def _adapt_email_verify_recipient(params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    from .email_drafter import verify_recipient

    return verify_recipient(str(params["to"]))


def _adapt_email_api_status(_params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    from .email_drafter import check_gmail_api_capability

    return check_gmail_api_capability()


def _adapt_email_verify_sent(params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    from .email_drafter import verify_sent_evidence

    return verify_sent_evidence(
        user_approved=bool(params.get("user_approved", False)),
        message_id=str(params.get("message_id") or ""),
        sent_folder_ids=tuple(params.get("sent_folder_ids") or ()),
        sent_log_text=str(params.get("sent_log_text") or ""),
    )


def _adapt_email_sync_followups(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    from .email_drafter import sync_followups_to_calendar

    return sync_followups_to_calendar(
        ctx.get("memory"),
        list(params.get("messages") or ()),
        when=str(params.get("when") or "tomorrow 10am"),
    )


def _adapt_files_sort_preview(params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    from .file_ops import plan_sort_folder

    return plan_sort_folder(str(params.get("folder") or "downloads"))


def _adapt_office_read(params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    from .office_studio import read_document_text

    return read_document_text(str(params["path"]))


def _adapt_data_table(params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    from .office_studio import read_table_summary

    return read_table_summary(str(params["path"]))


def _adapt_calendar_list(_params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    mem = ctx.get("memory")
    if mem is None:
        return {"ok": False, "error": "MemoryStore unavailable."}
    events = mem.list_calendar_events(limit=20)
    return {"ok": True, "items": events, "count": len(events), "summary": f"{len(events)} calendar event(s)."}


def _adapt_research_news(params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    from .news import fetch_google_news_rss

    res = fetch_google_news_rss(
        query=str(params.get("query") or "technology"),
        lang=str(params.get("lang") or "en"),
        limit=max(1, min(15, int(params.get("limit") or 5))),
    )
    items = list(res.get("items") or [])
    return {
        "ok": bool(res.get("ok")),
        "items": items,
        "count": len(items),
        "error": str(res.get("error") or ""),
    }


def _adapt_desktop_info(params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    from .resources import format_resource_summary

    return {"ok": True, "summary": format_resource_summary(), "metric": str(params.get("metric") or "resources")}


def _adapt_screen_read_message(_params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    from .screen_context import read_visible_message

    return read_visible_message()


def _adapt_screen_explain_message(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    from .screen_context import explain_visible_message

    return explain_visible_message(
        str(params.get("question") or "Explain the visible message on screen."),
        brain=ctx.get("brain"),
        reply_lang=str(params.get("reply_lang") or "en"),
    )


def _adapt_screen_draft_reply(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    from .screen_context import draft_contextual_reply

    return draft_contextual_reply(
        str(params.get("request") or "Draft a reply to the visible message."),
        brain=ctx.get("brain"),
        reply_lang=str(params.get("reply_lang") or "en"),
    )


def _adapt_screen_prepare_paste(params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    from .screen_context import prepare_paste

    return prepare_paste(
        str(params.get("draft_text") or ""),
        active_window=str(params.get("active_window") or ""),
        confirmed=False,  # Mission skill prepares preview only; never auto-pastes or auto-sends.
    )


def _adapt_browser_probe(params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    from .cdp_client import read_page

    page = read_page(url_hint=str(params.get("url_hint") or ""))
    if not page.get("ok"):
        return {"ok": False, "error": str(page.get("error") or "Chrome Debug Profile not running.")}
    return {"ok": True, "actual_url": str(page.get("url") or ""), "summary": str(page.get("title") or "")}


def _adapt_media_search(params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    from .media_agent import search_media

    dirs = [Path(d) for d in params.get("directories") or ()] if params.get("directories") else None
    return search_media(str(params["query"]), directories=dirs)


def _adapt_media_control(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    from .media_agent import control_playback

    return control_playback(str(params["action"]), seek_sec=int(params.get("seek_sec") or 0), dry_run=bool(ctx.get("dry_run", False)))


def _adapt_local_player_control(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    from .media_agent import control_local_player
    from .screen_find import frame_mad, mean_abs_diff

    if ctx.get("dry_run"):
        return {
            "ok": True,
            "dry_run": True,
            "status": "dry_run",
            "player": str(params.get("player") or ""),
            "action": str(params.get("action") or "resume"),
            "message": f"Would {params.get('action') or 'resume'} local player '{params.get('player') or 'auto'}'.",
        }
    return control_local_player(
        str(params.get("action") or "resume"),
        player=str(params.get("player") or ""),
        capture_fn=frame_mad,
        diff_fn=mean_abs_diff,
    )


def _adapt_media_resume(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    from .media_agent import resume_last_movie

    return resume_last_movie(memory=ctx.get("memory"), query=str(params.get("query") or ""), dry_run=bool(ctx.get("dry_run", False)))


def _adapt_image_providers(_params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    from .image_gen import check_image_providers

    return check_image_providers()


def _adapt_image_generate(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    from .image_gen import generate_image

    return generate_image(
        str(params["prompt"]),
        provider=str(params.get("provider") or "auto"),
        output_dir=params.get("output_dir") or None,
        size=str(params.get("size") or "1200x630"),
        key_points=tuple(params.get("key_points") or ()),
        hashtags=tuple(params.get("hashtags") or ()),
        dry_run=bool(ctx.get("dry_run", False)),
    )


def _adapt_image_edit(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    from .image_gen import edit_image

    return edit_image(
        str(params["path"]),
        str(params["operation"]),
        params=dict(params.get("params") or {}),
        output_dir=params.get("output_dir") or None,
        dry_run=bool(ctx.get("dry_run", False)),
    )


def _adapt_image_history(params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    from .image_gen import list_generated_images

    items = list_generated_images(limit=int(params.get("limit") or 20))
    return {"ok": True, "items": items, "count": len(items)}


def _adapt_office_xlsx_analysis(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    from .office_ops import create_xlsx_analysis, extract_table_rows_from_text

    headers = list(params.get("headers") or [])
    rows = list(params.get("rows") or [])
    src_text = str(params.get("source_text") or "").strip()
    numeric_extracted: bool | None = None
    if not rows and src_text:
        ext_h, ext_r, numeric_extracted = extract_table_rows_from_text(src_text)
        headers = headers or ext_h
        rows = ext_r
    out = create_xlsx_analysis(
        str(params.get("title") or "Aero Analysis"),
        headers or ["Metric", "Value"],
        rows,
        chart_type=str(params.get("chart_type") or "bar"),
        filename=str(params.get("filename") or ""),
        out_dir=Path(params["out_dir"]) if params.get("out_dir") else None,
        dry_run=bool(ctx.get("dry_run", False)),
    )
    if numeric_extracted is False and out.get("ok"):
        out["numeric_extracted"] = False
        out["note"] = "Qualitative findings extracted from research text (no numeric series invented)."
    elif numeric_extracted is True and out.get("ok"):
        out["numeric_extracted"] = True
    return out


def _adapt_office_pptx_from_data(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    from .office_ops import create_pptx_from_data

    return create_pptx_from_data(
        str(params.get("title") or "Aero Presentation"),
        xlsx_path=str(params.get("xlsx_path") or ""),
        source_text=str(params.get("source_text") or ""),
        slides=list(params.get("slides") or ()) if params.get("slides") else None,
        image_paths=tuple(params.get("image_paths") or ()),
        filename=str(params.get("filename") or ""),
        out_dir=Path(params["out_dir"]) if params.get("out_dir") else None,
        dry_run=bool(ctx.get("dry_run", False)),
    )


def _adapt_office_docx_from_artifact(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    from .office_ops import create_docx_from_artifact

    return create_docx_from_artifact(
        str(params.get("title") or "Aero Report"),
        source_path=str(params.get("source_path") or ""),
        source_text=str(params.get("source_text") or ""),
        sources=tuple(params.get("sources") or ()),
        filename=str(params.get("filename") or ""),
        out_dir=Path(params["out_dir"]) if params.get("out_dir") else None,
        dry_run=bool(ctx.get("dry_run", False)),
    )


def _adapt_office_pdf_report(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    from .office_ops import create_pdf_report

    return create_pdf_report(
        str(params.get("title") or "Aero Report"),
        sections=list(params.get("sections") or ()) if params.get("sections") else None,
        source_text=str(params.get("source_text") or ""),
        sources=tuple(params.get("sources") or ()),
        filename=str(params.get("filename") or ""),
        out_dir=Path(params["out_dir"]) if params.get("out_dir") else None,
        dry_run=bool(ctx.get("dry_run", False)),
    )


def _adapt_chatgpt_or_fallback(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    from .cdp_client import read_web_ai_response
    from .news import fetch_google_news_rss

    query = str(params.get("prompt") or params.get("query") or "").strip()
    if not query:
        return {"ok": False, "error": "Research prompt/query is required."}
    if bool(params.get("prefer_chatgpt_cdp", True)):
        cap = read_web_ai_response(url_hint="chatgpt.com", stability_polls=2, timeout_s=4.0)
        if cap.get("ok") and cap.get("response_text"):
            return {
                "ok": True,
                "source_used": "chatgpt_cdp",
                "title": f"ChatGPT Research: {query[:60]}",
                "response_text": cap["response_text"],
                "actual_url": str(cap.get("actual_url") or ""),
                "summary": f"Captured {cap.get('char_count', 0)} chars from ChatGPT CDP.",
            }
        if cap.get("auth_required"):
            return {
                "ok": False,
                "auth_required": True,
                "source_used": "chatgpt_cdp",
                "error": str(cap.get("error") or "ChatGPT requires manual login/CAPTCHA."),
            }
    br = ctx.get("brain")
    if br is not None and hasattr(br, "ask_text"):
        rep = br.ask_text(query, system="Provide concise structured research findings with key facts and bullet points.", max_tokens=600)
        if rep.ok and rep.text.strip():
            return {
                "ok": True,
                "source_used": f"ai_api:{rep.provider}",
                "title": f"Research: {query[:60]}",
                "response_text": rep.text.strip(),
                "summary": f"Research completed via {rep.provider} (ChatGPT web CDP unavailable).",
            }
    rss = fetch_google_news_rss(query=query, limit=5)
    if rss.get("ok"):
        items = list(rss.get("items") or [])
        txt = "\n".join(f"- {it['title']} ({it.get('source','')})" for it in items)
        return {
            "ok": True,
            "source_used": "google_news_rss",
            "title": f"RSS Research: {query[:60]}",
            "items": items,
            "response_text": txt,
            "summary": f"Collected {len(items)} RSS headline(s) (ChatGPT/AI API unavailable).",
        }
    return {"ok": False, "error": "ChatGPT CDP, AI APIs, and RSS fallback were all unavailable."}


def _adapt_canva_asset(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    import os
    from .image_gen import generate_image

    prompt = str(params.get("prompt") or params.get("title") or "").strip()
    if not prompt:
        return {"ok": False, "error": "Asset prompt/title is required."}
    has_key = bool((os.environ.get("CANVA_API_KEY") or "").strip())
    if has_key:
        return {
            "ok": False,
            "mode": "manual_handoff",
            "error": "Canva Connect OAuth export adapter not authorized yet — use manual Canva export or Pillow fallback.",
        }
    img = generate_image(
        prompt,
        provider="pillow",
        output_dir=params.get("out_dir") or None,
        key_points=tuple(params.get("key_points") or ()),
        dry_run=bool(ctx.get("dry_run", False)),
    )
    img["mode"] = "manual_handoff_pillow_fallback"
    img["canva_api_ready"] = False
    img["note"] = "CANVA_API_KEY not configured — rendered offline Pillow banner fallback."
    return img


def _adapt_artifact_resolve(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    from .artifact_store import ArtifactStore

    store = ctx.get("artifact_store") or ArtifactStore()
    art = store.resolve_artifact(
        str(params.get("query") or ""),
        kind=str(params.get("kind") or ""),
        task_id=str(params.get("task_id") or ""),
        verified_only=True,
    )
    if art is None:
        return {"ok": False, "error": f"No verified artifact matched '{params.get('query') or params.get('kind')}'."}
    return {
        "ok": True,
        "artifact_id": art["artifact_id"],
        "path": art.get("file_path") or "",
        "kind": art["kind"],
        "title": art["title"],
        "summary": f"Resolved artifact {art['artifact_id']} ({art['kind']}): {art['title']}",
    }


def _adapt_mcp_list(_params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    from .integrations import _read_mcp_server_names, DEFAULT_MCP_CONFIG_PATH

    srvs = _read_mcp_server_names(DEFAULT_MCP_CONFIG_PATH)
    return {"ok": True, "items": srvs, "count": len(srvs)}


def _adapt_auth_status(_params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    from .credential_vault import CredentialVaultService
    from .memory import MemoryStore

    st = CredentialVaultService().status()
    mem = ctx.get("memory") or MemoryStore()
    bindings = mem.list_credential_bindings(include_disabled=True)
    return {
        "ok": bool(st.get("ok")),
        "available": bool(st.get("available")),
        "auto_fill_enabled": bool(st.get("auto_fill_enabled")),
        "vault_entry_count": int(st.get("vault_entry_count") or 0),
        "count": len(bindings),
        "summary": f"Vault available={st.get('available')} entries={st.get('vault_entry_count')} auto_fill={st.get('auto_fill_enabled')}",
    }


def _adapt_auth_revoke(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    from .credential_vault import CredentialVaultService
    from .memory import MemoryStore

    bid = str(params.get("binding_id") or "").strip()
    if not bid:
        return {"ok": False, "error": "Missing binding_id."}
    mem = ctx.get("memory") or MemoryStore()
    ok, msg = mem.revoke_credential_permission(bid)
    deleted_secret = False
    if ok and bool(params.get("delete_secret", False)):
        try:
            deleted_secret = CredentialVaultService().delete(bid)
        except Exception:
            deleted_secret = False
    return {"ok": ok, "message": msg, "secret_deleted": deleted_secret, "binding_id": bid}


def _adapt_ide_activity_inspect(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    from .ide_inspector import inspect_antigravity_ide

    if ctx.get("dry_run"):
        return {"ok": True, "dry_run": True, "read_only": True, "message": "Replay: Antigravity IDE inspection skipped."}
    return inspect_antigravity_ide(
        mode=str(params.get("mode") or "activity"),
        brain=ctx.get("brain"),
        allow_cloud=False,
        reply_lang=str(params.get("reply_lang") or "hinglish"),
    )


def _adapt_ide_read_last_response(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    from .ide_relay import read_last_response

    if ctx.get("dry_run"):
        return {
            "ok": True,
            "dry_run": True,
            "state": "idle",
            "text": "",
            "content_hash": "",
            "truncated": False,
            "source": "none",
            "confidence": 0.0,
            "ts": 0.0,
            "hard_needs_human": False,
            "hard_flags": [],
            "soft_flags": [],
            "summary": "Replay: IDE read_last_response skipped (zero side effects).",
            "message": "Replay: IDE read_last_response skipped.",
        }
    pinned = params.get("pinned_hwnd")
    return read_last_response(
        project_title_pattern=str(params.get("project_title_pattern") or ""),
        pinned_hwnd=int(pinned) if pinned not in (None, "", 0) else None,
        idle_timeout_s=float(params.get("idle_timeout_s", 8.0)),
        allow_clipboard_copy=bool(params.get("allow_clipboard_copy", False)),
        max_chars=int(params.get("max_chars", 32000)),
        killswitch=ctx.get("killswitch"),
    )


def _adapt_ide_draft_next_prompt(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    from .ide_relay_review import draft_next_prompt

    if ctx.get("dry_run"):
        return {
            "ok": True,
            "dry_run": True,
            "draft_only": True,
            "verdict": "proceed",
            "issues": [],
            "draft_prompt": "",
            "needs_human": False,
            "reasons": [],
            "soft_flags": [],
            "summary": "Replay: IDE draft_next_prompt skipped (zero side effects).",
            "message": "Replay: IDE draft_next_prompt skipped.",
        }
    last_resp = params.get("last_response")
    if isinstance(last_resp, str):
        resp_in: Any = last_resp
    elif isinstance(last_resp, dict):
        resp_in = last_resp
    else:
        resp_in = str(params.get("response_text") or "")
    pstate = params.get("project_state") if isinstance(params.get("project_state"), dict) else None
    return draft_next_prompt(
        resp_in,
        project_name=str(params.get("project_name") or ""),
        project_state=pstate,
        last_prompt=str(params.get("last_prompt") or ""),
        user_instruction=str(params.get("user_instruction") or ""),
        memory=ctx.get("memory"),
        brain=ctx.get("brain"),
        use_llm=bool(params.get("use_llm", True)),
        reply_mode=str(params.get("reply_mode") or "relay"),
    )


def _adapt_ide_type_and_send(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    from .ide_relay import send_ide_reply

    pinned = params.get("pinned_hwnd")
    try:
        hwnd = int(pinned) if pinned not in (None, "", 0) else 0
    except (TypeError, ValueError):
        hwnd = 0
    text = str(params.get("text") or "").strip()
    draft_hash = str(params.get("draft_hash") or "").strip()
    explicit_send = bool(params.get("explicit_send", False))
    expected_title = str(params.get("expected_title") or "").strip()
    if ctx.get("dry_run"):
        return {
            "ok": True,
            "dry_run": True,
            "state": "blocked" if not explicit_send else "dry_run",
            "verified": False,
            "typed": False,
            "submitted": False,
            "hwnd": hwnd,
            "conversation_title": expected_title,
            "error": "",
            "summary": "Replay: IDE type_and_send skipped (zero side effects).",
        }
    if hwnd <= 0 or not text or not draft_hash:
        return {
            "ok": False,
            "state": "blocked",
            "verified": True,
            "typed": False,
            "submitted": False,
            "hwnd": hwnd,
            "conversation_title": expected_title,
            "error": "pinned_hwnd, text, and draft_hash are all required for ide.type_and_send.",
        }
    if not explicit_send:
        return {
            "ok": False,
            "state": "blocked",
            "verified": True,
            "typed": False,
            "submitted": False,
            "hwnd": hwnd,
            "conversation_title": expected_title,
            "error": "explicit_send=True is required before typing/sending into Antigravity IDE.",
        }
    return send_ide_reply(
        hwnd,
        text,
        draft_hash=draft_hash,
        explicit_send=True,
        expected_title=expected_title,
        killswitch=ctx.get("killswitch"),
    )


def _adapt_ide_verify_submitted(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    from .ide_relay import verify_ide_submission

    pinned = params.get("pinned_hwnd")
    try:
        hwnd = int(pinned) if pinned not in (None, "", 0) else 0
    except (TypeError, ValueError):
        hwnd = 0
    text = str(params.get("text") or "").strip()
    if ctx.get("dry_run"):
        return {
            "ok": True,
            "dry_run": True,
            "verified": False,
            "hwnd": hwnd,
            "summary": "Replay: IDE verify_submitted skipped (zero side effects).",
        }
    if hwnd <= 0 or not text:
        return {"ok": False, "verified": False, "hwnd": hwnd, "error": "pinned_hwnd and text are required."}
    kwargs: dict[str, Any] = {}
    if params.get("prev_user_turn_count") is not None:
        kwargs["prev_user_turn_count"] = int(params["prev_user_turn_count"])
    if params.get("expected_title"):
        kwargs["expected_title"] = str(params["expected_title"])
    if ctx.get("killswitch") is not None:
        kwargs["killswitch"] = ctx["killswitch"]
    return verify_ide_submission(hwnd, text, **kwargs)


def _adapt_coding_detect_project(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    from .coding_agent import detect_active_ide_and_project

    return detect_active_ide_and_project(memory=ctx.get("memory"), project_hint=str(params.get("project_hint") or ""))


def _adapt_coding_inspect_project(params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    from .coding_agent import inspect_project_context

    return inspect_project_context(str(params["repo_path"]))


def _adapt_coding_plan(params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    from .coding_agent import build_coding_plan, inspect_project_context

    ctx_p = inspect_project_context(str(params["repo_path"]))
    if not ctx_p.get("ok"):
        return ctx_p
    return build_coding_plan(str(params["request"]), ctx_p, target_files=list(params.get("target_files") or ()))


def _adapt_coding_worktree(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    from .coding_agent import prepare_git_worktree

    return prepare_git_worktree(
        str(params["repo_path"]),
        str(params.get("task_id") or ctx.get("task_id") or "mission"),
        dry_run=bool(ctx.get("dry_run", False)),
    )


def _adapt_jobs_profiles(_params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    from .job_profiles import load_job_profiles

    profs = load_job_profiles()
    return {"ok": True, "profiles": profs, "count": len(profs)}


def _adapt_jobs_discover(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    from .job_assistant import load_candidate_profile
    from .job_discovery import deduplicate_and_rank_jobs, score_and_enrich_job

    prof = load_candidate_profile()
    mem = ctx.get("memory")
    raw_items = list(params.get("jobs") or [])
    if raw_items:
        enriched = [score_and_enrich_job(j, profile=prof) for j in raw_items if isinstance(j, dict)]
        if mem is not None and hasattr(mem, "upsert_discovered_job") and not ctx.get("dry_run"):
            for rec in enriched:
                mem.upsert_discovered_job(rec)
    elif mem is not None and hasattr(mem, "list_discovered_jobs"):
        enriched = mem.list_discovered_jobs(limit=100)
    else:
        enriched = []
    ranked = deduplicate_and_rank_jobs(
        enriched,
        category=str(params.get("category") or ""),
        location=str(params.get("location") or ""),
        min_salary_inr=int(params["min_salary_inr"]) if params.get("min_salary_inr") is not None else None,
        max_exp_years=float(params["max_exp_years"]) if params.get("max_exp_years") is not None else None,
        hide_scams=bool(params.get("hide_scams", False)),
    )
    return {"ok": True, "jobs": ranked[:30], "count": len(ranked)}


def _adapt_jobs_ats_resume(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    from .job_assistant import generate_ats_resume

    job = dict(params.get("job") or {"title": str(params.get("role") or "Target Role"), "company": str(params.get("company") or ""), "description": str(params.get("description") or "")})
    return generate_ats_resume(job, dry_run=bool(ctx.get("dry_run", False)))


def _adapt_jobs_answers(params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    from .job_assistant import prepare_application_answers

    job = dict(params.get("job") or {"title": str(params.get("role") or ""), "description": str(params.get("description") or "")})
    return prepare_application_answers(job)


def _adapt_jobs_recruiter_email(params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    from .job_assistant import draft_recruiter_email

    job = dict(params.get("job") or {"title": str(params.get("role") or "Open Role"), "company": str(params.get("company") or ""), "url": str(params.get("url") or "")})
    return draft_recruiter_email(job, str(params.get("recruiter_email") or ""))


def _adapt_jobs_tracker_summary(_params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    from .job_assistant import build_daily_job_summary

    res = build_daily_job_summary(ctx.get("memory"))
    if res.get("ok"):
        res["summary"] = str(res.get("summary_text") or "")
        res["count"] = int(res.get("total_tracked") or 0)
    return res


def _adapt_jobs_check_policy(params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    from .job_discovery import check_platform_action

    res = check_platform_action(
        str(params.get("platform") or "user_url"),
        str(params.get("action") or "read_user_provided"),
        official_api_authorized=bool(params.get("official_api_authorized", False)),
        standing_auth_enabled=bool(params.get("standing_auth_enabled", False)),
        automation_permitted=bool(params.get("automation_permitted", False)),
    )
    return {"ok": True, **res}


def _adapt_jobs_autoapply_status(_params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    from .auto_apply_engine import build_auto_apply_reports

    rep = build_auto_apply_reports(ctx.get("memory"))
    m = rep.get("metrics") or {}
    rep["summary"] = f"discovered={m.get('jobs_discovered', 0)}, prepared={m.get('applications_prepared', 0)}, submitted={m.get('applications_submitted', 0)}"
    return rep


def _adapt_jobs_autoapply_run(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    from .auto_apply_engine import run_auto_apply_cycle

    mem = ctx.get("memory")
    jobs = list(params.get("jobs") or []) if isinstance(params.get("jobs"), list) else (
        mem.list_discovered_jobs(limit=50) if (mem is not None and hasattr(mem, "list_discovered_jobs")) else []
    )
    dry = bool(ctx.get("dry_run") or params.get("dry_run", False))
    return run_auto_apply_cycle(jobs, memory=mem, dry_run=dry)


def _adapt_auth_login_bound(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    from .login_flow import attempt_web_login
    from .memory import MemoryStore

    if ctx.get("dry_run"):
        return {"ok": True, "authenticated": False, "dry_run": True, "message": "Replay: login skipped (zero side effects)."}
    return attempt_web_login(
        display_name=str(params.get("display_name") or "").strip(),
        url_hint=str(params.get("url_hint") or "").strip(),
        memory=ctx.get("memory") or MemoryStore(),
        allow_prompt=False,  # Mission engine pauses instead of spawning unsolicited GUI prompts.
    )


def build_default_registry() -> SkillRegistry:
    """Register validated Aero 3.0 skills across all 12 required capability groups."""
    reg = SkillRegistry()
    specs = (
        SkillSpec(
            "desktop.system_status", "desktop", "Read host RAM/VRAM headroom", {"metric": "str"}, {"summary": "str"}, "readonly", False, "light", 5.0, True, "result_ok", _adapt_desktop_info,
            param_descriptions={"metric": "Optional metric focus ('ram', 'vram', 'cpu', or 'all')."},
        ),
        SkillSpec(
            "desktop.send_message", "desktop", "Send message (approval-gated draft)", {"to": "str", "text": "str"}, {"message": "str"}, "external_comms", True, "light", 15.0, False, "result_ok", lambda p, _c: {"ok": False, "status": "manual_handoff", "needs_user": True, "manual_only": True, "message": f"Draft queued for {p.get('to')} (manual send required)."}, ("to", "text"), adapter_mode="gated_manual_handoff",
            param_descriptions={"to": "Recipient name or contact.", "text": "Message body text to draft for manual confirmation."},
        ),
        SkillSpec(
            "desktop.media_play", "desktop", "Play local movie/video file or open YouTube search", {"query": "str", "source": "str"}, {"mode": "str", "summary": "str"}, "reversible_local", False, "light", 10.0, True, "result_ok", _adapt_media_find_play, ("query",),
            param_descriptions={"query": "Song, movie, or video title to play.", "source": "Optional source ('local' or 'youtube')."},
        ),
        SkillSpec("screen.read_message", "desktop", "Read visible message block locally via WinRT OCR", {}, {"message": "str", "evidence": "str"}, "readonly", False, "light", 8.0, True, "result_ok", _adapt_screen_read_message),
        SkillSpec("ide.activity_inspect", "coding", "Read-only Antigravity IDE activity, latest message, and terminal inspector", {"mode": "str", "reply_lang": "str"}, {"summary": "str", "full_text": "str", "execution_status": "str"}, "readonly", False, "light", 10.0, True, "result_ok", _adapt_ide_activity_inspect),
        SkillSpec("ide.read_last_response", "coding", "Read-only IDE Prompt Relay reader returning latest idle assistant response (waits for idle, splits hard/soft gates, enforces window binding, redacts secrets)", {"project_title_pattern": "str", "pinned_hwnd": "int", "idle_timeout_s": "float", "allow_clipboard_copy": "bool", "max_chars": "int"}, {"state": "str", "text": "str", "truncated": "bool", "source": "str", "confidence": "float", "ts": "float", "summary": "str", "soft_flags": "list", "hard_flags": "list"}, "readonly", False, "light", 15.0, True, "result_ok", _adapt_ide_read_last_response),
        SkillSpec("ide.draft_next_prompt", "coding", "Draft-only IDE Prompt Relay reviewer using review_rules.toml + project state + fenced memory (never sends or types)", {"last_response": "dict", "response_text": "str", "project_name": "str", "project_state": "dict", "last_prompt": "str", "user_instruction": "str", "use_llm": "bool", "reply_mode": "str"}, {"verdict": "str", "issues": "list", "draft_prompt": "str", "needs_human": "bool", "reasons": "list", "soft_flags": "list"}, "readonly", False, "light", 20.0, True, "result_ok", _adapt_ide_draft_next_prompt, adapter_mode="draft_only"),
        SkillSpec("ide.type_and_send", "coding", "Gated Antigravity IDE-only chat typer/submitter requiring pinned_hwnd, draft_hash, and explicit_send=True (never touches email/WhatsApp/social)", {"pinned_hwnd": "int", "text": "str", "draft_hash": "str", "explicit_send": "bool", "expected_title": "str"}, {"state": "str", "verified": "bool", "typed": "bool", "submitted": "bool", "hwnd": "int", "conversation_title": "str", "error": "str"}, "reversible_local", False, "light", 20.0, False, "result_ok", _adapt_ide_type_and_send, ("pinned_hwnd", "text", "draft_hash", "explicit_send"), adapter_mode="gated_manual_handoff"),
        SkillSpec("ide.verify_submitted", "coding", "Read-only verifier checking that a submitted message appeared in the pinned Antigravity IDE conversation", {"pinned_hwnd": "int", "text": "str", "prev_user_turn_count": "int", "expected_title": "str"}, {"verified": "bool", "hwnd": "int", "error": "str"}, "readonly", False, "light", 10.0, True, "result_ok", _adapt_ide_verify_submitted, ("pinned_hwnd", "text")),
        SkillSpec("screen.explain_message", "desktop", "Explain visible screen response (sensitive-window guarded)", {"question": "str", "reply_lang": "str"}, {"message": "str", "evidence": "str"}, "readonly", False, "light", 15.0, True, "result_ok", _adapt_screen_explain_message),
        SkillSpec("screen.draft_reply", "desktop", "Draft contextual reply to visible message (never sends)", {"request": "str", "reply_lang": "str"}, {"draft_text": "str", "message": "str"}, "readonly", False, "light", 15.0, True, "result_ok", _adapt_screen_draft_reply, adapter_mode="draft_only"),
        SkillSpec("screen.prepare_paste", "desktop", "Prepare paste preview requiring explicit confirmation", {"draft_text": "str", "active_window": "str"}, {"message": "str"}, "reversible_local", False, "light", 5.0, True, "result_ok", _adapt_screen_prepare_paste, ("draft_text",), adapter_mode="gated_manual_handoff"),
        SkillSpec(
            "desktop.media_search", "desktop", "Exact+fuzzy local media search with ambiguity detection", {"query": "str", "directories": "list"}, {"status": "str", "candidates": "list"}, "readonly", False, "light", 10.0, True, "result_ok", _adapt_media_search, ("query",),
            param_descriptions={"query": "Movie, song, or video filename/title query.", "directories": "Optional list of folder paths to search."},
        ),
        SkillSpec(
            "desktop.media_control", "desktop", "Safe OS media playback keys (play/pause/resume/stop/next/prev/mute)", {"action": "str", "seek_sec": "int"}, {"action": "str", "message": "str"}, "reversible_local", False, "light", 5.0, True, "result_ok", _adapt_media_control, ("action",),
            param_descriptions={"action": "Playback action: play, pause, resume, stop, next, prev, or mute.", "seek_sec": "Optional seek offset in seconds."},
        ),
        SkillSpec(
            "desktop.local_player_control", "desktop", "Focus and control running local player (VLC/WMP/mpv/PotPlayer) with frame-diff verification", {"action": "str", "player": "str"}, {"status": "str", "verified": "bool", "message": "str"}, "reversible_local", False, "light", 8.0, True, "result_ok", _adapt_local_player_control, ("action",),
            param_descriptions={"action": "Playback action (play/pause/stop/next/prev/mute).", "player": "Optional player name ('vlc', 'wmp', 'mpv', 'potplayer')."},
        ),
        SkillSpec(
            "desktop.media_resume", "desktop", "Resume last watched local movie/video via watch history", {"query": "str"}, {"message": "str"}, "reversible_local", False, "light", 10.0, True, "result_ok", _adapt_media_resume,
            param_descriptions={"query": "Optional title substring to pick from watch history."},
        ),
        SkillSpec("browser.read_url", "browser", "Inspect actual URL via Chrome CDP", {"url_hint": "str"}, {"actual_url": "str"}, "readonly", True, "light", 10.0, True, "browser_url", _adapt_browser_probe),
        SkillSpec("research.headlines", "research", "Fetch topic headlines via Google News RSS", {"query": "str", "lang": "str", "limit": "int"}, {"items": "list", "count": "int"}, "readonly", True, "light", 12.0, True, "result_ok", _adapt_research_news),
        SkillSpec("jobs.search", "jobs", "Search permitted job portals & sync tracker", {"role": "str", "location": "str", "experience_level": "str", "platforms": "list", "open_browser": "bool"}, {"urls": "list", "listings": "list", "report_path": "str", "tracked_count": "int"}, "readonly", True, "light", 20.0, True, "job_shortlist", _adapt_jobs_search, ("role",)),
        SkillSpec("jobs.suitability", "jobs", "Compare JD against verified profile skills", {"job_text": "str"}, {"matched_skills": "list"}, "readonly", False, "light", 5.0, True, "result_ok", _adapt_jobs_suitability, ("job_text",)),
        SkillSpec("jobs.prepare_docs", "jobs", "Generate tailored truthful resume/cover drafts", {"role": "str", "company": "str", "location": "str", "url": "str", "description": "str"}, {"path": "str", "application_state": "str"}, "reversible_local", False, "light", 15.0, True, "application_state", _adapt_jobs_prepare_docs, ("role",)),
        SkillSpec("jobs.prefill_assist", "jobs", "Prefill basic CDP job form fields (manual resume upload & submit)", {"url_hint": "str"}, {"resume_path": "str", "message": "str"}, "reversible_local", True, "light", 15.0, True, "result_ok", _adapt_jobs_prefill_assist),
        SkillSpec("jobs.select_resume", "jobs", "Select best matching real resume file (.pdf/.doc/.docx)", {"role": "str", "description": "str", "resume_dir": "path"}, {"selected_resume": "str", "reason": "str"}, "readonly", False, "light", 5.0, True, "result_ok", _adapt_jobs_select_resume, ("role",)),
        SkillSpec("jobs.preview_card", "jobs", "Build consolidated pre-submission preview card (never auto-submits)", {"role": "str", "company": "str", "location": "str", "url": "str", "description": "str", "resume_dir": "path"}, {"application_state": "str", "requires_approval": "bool"}, "readonly", False, "light", 10.0, True, "result_ok", _adapt_jobs_preview_card, ("role",), adapter_mode="proposal_only"),
        SkillSpec("jobs.verify_submission", "jobs", "Verify concrete application submission evidence", {"user_approved": "bool", "confirmation_id": "str", "confirmation_url": "str", "confirmation_text": "str"}, {"verified_submitted": "bool", "application_state": "str"}, "readonly", False, "light", 5.0, True, "result_ok", _adapt_jobs_verify_submission),
        SkillSpec("jobs.submit", "jobs", "Submit job application (always manual/approval-gated)", {"job_id": "str"}, {"application_state": "str"}, "job_submit", True, "light", 20.0, False, "application_state", _adapt_jobs_submit, adapter_mode="gated_manual_handoff"),
        SkillSpec("coding.branch", "coding", "Create/switch isolated aero/<task_id> branch", {"repo_path": "path", "task_id": "str"}, {"branch": "str", "path": "str"}, "reversible_local", False, "light", 12.0, True, "git_diff_and_tests", _adapt_coding_branch, ("repo_path",)),
        SkillSpec("coding.edit", "coding", "Apply bounded exact single-match edit inside workspace", {"repo_path": "path", "rel_path": "str", "target": "str", "replacement": "str"}, {"path": "str", "changed_files": "list"}, "reversible_local", False, "light", 10.0, False, "file_exists", _adapt_coding_edit, ("repo_path", "rel_path", "target", "replacement")),
        SkillSpec("coding.check", "coding", "Run project test/lint suite safely", {"repo_path": "path", "preset": "str"}, {"tests_exit_code": "int", "changed_files": "list"}, "readonly", False, "heavy", 60.0, True, "git_diff_and_tests", _adapt_coding_check, ("repo_path",)),
        SkillSpec("coding.diff", "coding", "Inspect git status and diff summary", {"repo_path": "path"}, {"diff_stat": "str", "changed_files": "list"}, "readonly", False, "light", 10.0, True, "git_diff_and_tests", _adapt_coding_diff, ("repo_path",)),
        SkillSpec("coding.locate_bug", "coding", "Locate failing file:line via dev_copilot extractor", {"repo_path": "path", "error_text": "str", "preset": "str"}, {"found": "bool", "location": "dict"}, "readonly", False, "light", 60.0, True, "result_ok", _adapt_coding_locate_bug, ("repo_path",)),
        SkillSpec("coding.create_test", "coding", "Create py_compile-validated regression test in workspace", {"repo_path": "path", "rel_path": "str", "test_source": "str", "overwrite": "bool"}, {"path": "str", "syntax_ok": "bool"}, "reversible_local", False, "light", 10.0, False, "file_exists", _adapt_coding_create_test, ("repo_path", "rel_path", "test_source")),
        SkillSpec("coding.fix_loop", "coding", "Bounded max-2-attempt edit -> test -> rollback loop", {"repo_path": "path", "candidate_edits": "list", "preset": "str", "max_attempts": "int", "rollback_on_failure": "bool"}, {"verified_fixed": "bool", "tests_exit_code": "int", "attempts": "list"}, "reversible_local", False, "heavy", 120.0, False, "git_diff_and_tests", _adapt_coding_fix_loop, ("repo_path", "candidate_edits")),
        SkillSpec("coding.report", "coding", "Structured verified completion report (never claims fixed without exit 0)", {"repo_path": "path", "test_result": "dict", "attempts": "list", "commit_message": "str"}, {"verified_fixed": "bool", "status": "str"}, "readonly", False, "light", 10.0, True, "result_ok", _adapt_coding_report, ("repo_path",), adapter_mode="proposal_only"),
        SkillSpec("coding.propose_commit", "coding", "Prepare approval-gated commit proposal (never commits)", {"repo_path": "path", "message": "str"}, {"summary": "str", "changed_files": "list"}, "readonly", False, "light", 10.0, True, "result_ok", _adapt_coding_propose_commit, ("repo_path", "message"), adapter_mode="proposal_only"),
        SkillSpec("git.inspect", "git", "Read-only git branch & commit inspection", {"repo_path": "path"}, {"branch": "str", "recent_commits": "list"}, "readonly", False, "light", 8.0, True, "git_diff_and_tests", _adapt_git_inspect),
        SkillSpec("git.commit", "git", "Commit approved workspace edits (manual/gated)", {"repo_path": "path", "message": "str"}, {"summary": "str"}, "financial_destructive", False, "light", 15.0, False, "result_ok", lambda p, _c: {"ok": False, "status": "manual_handoff", "needs_user": True, "manual_only": True, "summary": f"Commit requires explicit user execution: {p.get('message')}"}, ("repo_path", "message"), adapter_mode="gated_manual_handoff"),
        SkillSpec("email.draft", "email", "Prepare secret-safe email / Gmail compose draft (no auto-send)", {"to": "str", "body": "str", "subject": "str", "gmail": "bool", "open_browser": "bool"}, {"subject": "str", "body": "str", "message": "str"}, "reversible_local", False, "light", 15.0, True, "result_ok", _adapt_email_draft, ("to",), adapter_mode="draft_only"),
        SkillSpec("email.read_inbox", "email", "Read authorized local .eml/text mailbox", {"source_dir": "path"}, {"items": "list", "count": "int"}, "readonly", False, "light", 10.0, True, "result_ok", _adapt_email_inbox),
        SkillSpec("email.verify_recipient", "email", "Validate recipient email/contact safely (blocks CRLF/invalid domain)", {"to": "str"}, {"valid": "bool", "email": "str"}, "readonly", False, "light", 5.0, True, "result_ok", _adapt_email_verify_recipient, ("to",)),
        SkillSpec("email.api_status", "email", "Check Gmail OAuth credentials readiness (no secrets leaked)", {}, {"api_ready": "bool", "mode": "str"}, "readonly", False, "light", 5.0, True, "result_ok", _adapt_email_api_status),
        SkillSpec("email.verify_sent", "email", "Verify Sent-folder evidence for a message_id", {"user_approved": "bool", "message_id": "str", "sent_folder_ids": "list", "sent_log_text": "str"}, {"verified_sent": "bool", "state": "str"}, "readonly", False, "light", 5.0, True, "result_ok", _adapt_email_verify_sent),
        SkillSpec("email.sync_followups", "email", "Create local calendar reminders from actionable email follow-ups", {"messages": "list", "when": "str"}, {"added_count": "int"}, "reversible_local", False, "light", 10.0, False, "result_ok", _adapt_email_sync_followups, ("messages",)),
        SkillSpec("email.send", "email", "Send email (always manual/approval-gated)", {"to": "str", "subject": "str", "body": "str"}, {"message": "str"}, "external_comms", True, "light", 15.0, False, "result_ok", lambda p, _c: {"ok": False, "status": "manual_handoff", "needs_user": True, "manual_only": True, "message": f"Email send gated for {p.get('to')} (manual send required)."}, ("to",), adapter_mode="gated_manual_handoff"),
        SkillSpec(
            "files.plan_sort", "files", "Preview safe folder sort plan (dry-run)", {"folder": "str"}, {"moves": "list"}, "readonly", False, "light", 10.0, True, "result_ok", _adapt_files_sort_preview,
            param_descriptions={"folder": "Folder alias ('downloads', 'documents', 'desktop') or full Windows path to preview."},
        ),
        SkillSpec("office.read_doc", "office", "Read DOCX/PPTX/PDF/text safely", {"path": "path"}, {"text": "str"}, "readonly", False, "light", 15.0, True, "result_ok", _adapt_office_read, ("path",)),
        SkillSpec("office.xlsx_analysis", "office", "Create Excel analysis workbook with formulas & native chart", {"title": "str", "headers": "list", "rows": "list", "source_text": "str", "chart_type": "str", "filename": "str", "out_dir": "path"}, {"path": "str", "formula_count": "int", "chart_count": "int"}, "reversible_local", False, "light", 20.0, False, "file_exists", _adapt_office_xlsx_analysis, ("title",)),
        SkillSpec("office.pptx_from_data", "office", "Create 16:9 PPTX from Excel/research/image artifacts", {"title": "str", "xlsx_path": "path", "source_text": "str", "slides": "list", "image_paths": "list", "filename": "str", "out_dir": "path"}, {"path": "str", "slides": "int"}, "reversible_local", False, "light", 20.0, False, "file_exists", _adapt_office_pptx_from_data, ("title",)),
        SkillSpec("office.docx_from_artifact", "office", "Create structured DOCX report from saved artifact", {"title": "str", "source_path": "path", "source_text": "str", "sources": "list", "filename": "str", "out_dir": "path"}, {"path": "str"}, "reversible_local", False, "light", 20.0, False, "file_exists", _adapt_office_docx_from_artifact, ("title",)),
        SkillSpec("office.pdf_report", "office", "Create zero-dep multi-page PDF report", {"title": "str", "sections": "list", "source_text": "str", "sources": "list", "filename": "str", "out_dir": "path"}, {"path": "str", "pages": "int"}, "reversible_local", False, "light", 20.0, False, "file_exists", _adapt_office_pdf_report, ("title",)),
        SkillSpec("research.chatgpt_or_fallback", "research", "Capture ChatGPT CDP response or fallback cleanly to AI API / RSS", {"prompt": "str", "prefer_chatgpt_cdp": "bool"}, {"response_text": "str", "source_used": "str"}, "readonly", True, "light", 25.0, True, "result_ok", _adapt_chatgpt_or_fallback, ("prompt",)),
        SkillSpec("canva.create_asset", "office", "Create Canva asset (manual handoff — Connect OAuth adapter not wired; Pillow banner fallback when CANVA_API_KEY unset)", {"prompt": "str", "key_points": "list", "out_dir": "path"}, {"path": "str", "mode": "str"}, "reversible_local", False, "light", 15.0, False, "file_exists", _adapt_canva_asset, ("prompt",), adapter_mode="gated_manual_handoff"),
        SkillSpec("artifacts.resolve", "files", "Resolve verified artifact across missions ('earlier report')", {"query": "str", "kind": "str", "task_id": "str"}, {"artifact_id": "str", "path": "str"}, "readonly", False, "light", 5.0, True, "result_ok", _adapt_artifact_resolve),
        SkillSpec("image.providers", "office", "Check image generation providers & RAM/VRAM gate (no secrets)", {}, {"providers": "dict", "local_diffusion_allowed": "bool"}, "readonly", False, "light", 5.0, True, "result_ok", _adapt_image_providers),
        SkillSpec("image.generate", "office", "Generate image via authorized cloud API or honest Pillow banner fallback", {"prompt": "str", "provider": "str", "output_dir": "path", "size": "str", "key_points": "list", "hashtags": "list"}, {"path": "str", "mode": "str", "size": "int"}, "reversible_local", True, "light", 45.0, False, "file_exists", _adapt_image_generate, ("prompt",)),
        SkillSpec("image.edit", "office", "Apply safe Pillow image edit (resize/crop/text_overlay/grayscale/rotate)", {"path": "path", "operation": "str", "params": "dict", "output_dir": "path"}, {"path": "str", "dimensions": "str"}, "reversible_local", False, "light", 15.0, False, "file_exists", _adapt_image_edit, ("path", "operation")),
        SkillSpec("image.history", "office", "List recent image generation prompts & metadata", {"limit": "int"}, {"items": "list", "count": "int"}, "readonly", False, "light", 5.0, True, "result_ok", _adapt_image_history),
        SkillSpec("data.table_summary", "data", "Summarize CSV/XLSX table safely", {"path": "path"}, {"summary": "str"}, "readonly", False, "light", 15.0, True, "result_ok", _adapt_data_table, ("path",)),
        SkillSpec("calendar.list", "calendar", "List upcoming local calendar events", {}, {"items": "list", "count": "int"}, "readonly", False, "light", 5.0, True, "result_ok", _adapt_calendar_list),
        SkillSpec("mcp.list_servers", "mcp", "List enabled MCP server names (no secrets)", {}, {"items": "list", "count": "int"}, "readonly", False, "light", 5.0, True, "result_ok", _adapt_mcp_list),
        SkillSpec("social.research_topics", "research", "Research LinkedIn post topics via public Google News RSS", {"query": "str", "lang": "str", "limit": "int"}, {"topics": "list", "count": "int"}, "readonly", True, "light", 12.0, True, "result_ok", _adapt_social_research),
        SkillSpec("social.draft", "research", "Create social post draft + optional graphic + calendar note", {"topic": "str", "platform": "str", "key_points": "list", "hashtags": "list", "asset_paths": "list", "generate_graphic": "bool", "image_provider": "str", "publish_at": "str"}, {"draft_path": "str", "publish_state": "str"}, "reversible_local", False, "light", 25.0, True, "publish_state", _adapt_social_draft, ("topic",), adapter_mode="draft_only"),
        SkillSpec("social.prepare_payload", "research", "Build official LinkedIn API payload preview (no post, no secret leak)", {"draft_id": "str"}, {"mode": "str", "payload_preview": "dict"}, "readonly", False, "light", 5.0, True, "result_ok", _adapt_social_payload, ("draft_id",), adapter_mode="proposal_only"),
        SkillSpec("social.preview_card", "research", "Generate offline PNG preview card via Pillow", {"topic": "str", "key_points": "list", "hashtags": "list", "out_path": "path"}, {"path": "str", "size": "int"}, "reversible_local", False, "light", 10.0, True, "file_exists", _adapt_social_preview_card, ("topic",)),
        SkillSpec("social.publish", "research", "Publish via official API only (gated)", {"draft_id": "str"}, {"publish_state": "str"}, "public_publish", True, "light", 15.0, False, "publish_state", _adapt_social_publish, adapter_mode="gated_manual_handoff"),
        SkillSpec("auth.status", "browser", "Check Windows Credential Manager status & metadata bindings (never secrets)", {}, {"ok": "bool", "available": "bool", "auto_fill_enabled": "bool", "vault_entry_count": "int"}, "readonly", False, "light", 5.0, True, "result_ok", _adapt_auth_status),
        SkillSpec("auth.revoke", "browser", "Revoke remembered auto-fill permission for a binding_id", {"binding_id": "str", "delete_secret": "bool"}, {"ok": "bool", "message": "str"}, "reversible_local", False, "light", 5.0, True, "result_ok", _adapt_auth_revoke, ("binding_id",)),
        SkillSpec("auth.login_bound", "browser", "Attempt verified HTTPS web login via Windows vault binding (never accepts password strings)", {"display_name": "str", "url_hint": "str"}, {"ok": "bool", "authenticated": "bool", "mode": "str"}, "financial_destructive", True, "light", 30.0, False, "login_state", _adapt_auth_login_bound, ("display_name",), adapter_mode="gated_manual_handoff"),
        SkillSpec("coding.detect_project", "coding", "Detect active IDE window and linked safe project", {"project_hint": "str"}, {"ide": "str", "project": "dict"}, "readonly", False, "light", 6.0, True, "result_ok", _adapt_coding_detect_project),
        SkillSpec("coding.inspect_project", "coding", "Inspect project structure, languages, manifests, and recommended checks", {"repo_path": "path"}, {"languages": "dict", "recommended_checks": "list"}, "readonly", False, "light", 10.0, True, "result_ok", _adapt_coding_inspect_project, ("repo_path",)),
        SkillSpec("coding.plan", "coding", "Build scoped, risk-classified coding plan for English/Hinglish requests", {"repo_path": "path", "request": "str", "target_files": "list"}, {"steps": "list", "requires_approval": "bool"}, "readonly", False, "light", 10.0, True, "result_ok", _adapt_coding_plan, ("repo_path", "request"), adapter_mode="proposal_only"),
        SkillSpec("coding.worktree", "coding", "Create isolated git worktree on aero/<task_id> branch", {"repo_path": "path", "task_id": "str"}, {"branch": "str", "worktree_path": "str"}, "reversible_local", False, "light", 15.0, True, "result_ok", _adapt_coding_worktree, ("repo_path",)),
        SkillSpec("jobs.profiles", "jobs", "List configurable job-search profiles (Profiles A-D)", {}, {"profiles": "dict", "count": "int"}, "readonly", False, "light", 5.0, True, "result_ok", _adapt_jobs_profiles),
        SkillSpec("jobs.discover", "jobs", "Deduplicate, scam-check, filter, and rank discovered jobs truthfully", {"jobs": "list", "category": "str", "location": "str", "min_salary_inr": "int", "max_exp_years": "float", "hide_scams": "bool"}, {"jobs": "list", "count": "int"}, "readonly", False, "light", 15.0, True, "result_ok", _adapt_jobs_discover),
        SkillSpec("jobs.ats_resume", "jobs", "Generate strictly truthful ATS Markdown resume tailored to JD", {"role": "str", "company": "str", "description": "str", "job": "dict"}, {"path": "str", "resume_version": "str", "missing_info": "list"}, "reversible_local", False, "light", 15.0, True, "file_exists", _adapt_jobs_ats_resume, adapter_mode="draft_only"),
        SkillSpec("jobs.answers", "jobs", "Prepare verified application answers with explicit missing list", {"role": "str", "description": "str", "job": "dict"}, {"answers": "dict", "missing_or_uncertain": "list"}, "readonly", False, "light", 5.0, True, "result_ok", _adapt_jobs_answers, adapter_mode="proposal_only"),
        SkillSpec("jobs.recruiter_email", "jobs", "Draft single-recipient recruiter email (explicit approval required to send)", {"recruiter_email": "str", "role": "str", "company": "str", "url": "str", "job": "dict"}, {"to": "str", "subject": "str", "body": "str"}, "reversible_local", False, "light", 10.0, True, "result_ok", _adapt_jobs_recruiter_email, ("recruiter_email",), adapter_mode="draft_only"),
        SkillSpec("jobs.tracker_summary", "jobs", "Build daily 9-status job tracker summary and due follow-ups", {}, {"counts": "dict", "total_tracked": "int", "summary_text": "str"}, "readonly", False, "light", 5.0, True, "result_ok", _adapt_jobs_tracker_summary),
        SkillSpec("jobs.check_policy", "jobs", "Check platform ToS automation/scraping restriction", {"platform": "str", "action": "str", "official_api_authorized": "bool"}, {"allowed": "bool", "reason": "str"}, "readonly", False, "light", 5.0, True, "result_ok", _adapt_jobs_check_policy, ("platform", "action")),
        SkillSpec("jobs.autoapply_status", "jobs", "Show AutoApply policy, adapter readiness, daily/weekly metrics", {}, {"policy": "dict", "metrics": "dict", "adapters": "dict"}, "readonly", False, "light", 5.0, True, "result_ok", _adapt_jobs_autoapply_status),
        SkillSpec("jobs.autoapply_run", "jobs", "Run standing-authorized AutoApply cycle on permitted channels only", {"jobs": "list", "dry_run": "bool"}, {"counts": "dict", "results": "list"}, "job_submit", True, "light", 60.0, False, "result_ok", _adapt_jobs_autoapply_run, adapter_mode="gated_manual_handoff"),
    )
    from . import pc_skills

    pc_specs = (
        SkillSpec(
            "files.list", "files", "List non-protected files/folders in a directory",
            {"path": "path", "pattern": "str", "recursive": "bool", "max_results": "int"},
            {"items": "list", "count": "int"}, "readonly", False, "light", 10.0, True, "result_ok",
            pc_skills.skill_files_list,
            param_descriptions={
                "path": "Folder alias ('downloads', 'documents', 'desktop', 'pictures', 'videos'), '~/Downloads', or full Windows path. Defaults to 'downloads'.",
                "pattern": "Glob filter such as '*.pdf' or '*'. Defaults to '*'.",
                "recursive": "True to include subdirectories, False for top-level only (default False).",
                "max_results": "Maximum number of entries to return (1-500, default 100).",
            },
        ),
        SkillSpec(
            "files.stat", "files", "Inspect metadata (size, mtime, type) of a file or folder",
            {"path": "path"}, {"size_bytes": "int", "is_dir": "bool"}, "readonly", False, "light", 5.0, True, "result_ok",
            pc_skills.skill_files_stat, ("path",),
            param_descriptions={
                "path": "File or folder path (alias like 'downloads', '~/Downloads/file.pdf', or full Windows path).",
            },
        ),
        SkillSpec(
            "files.find_largest", "files", "Find the top_n largest non-protected files across a directory/drive",
            {"path": "path", "top_n": "int", "scan_limit": "int", "max_seconds": "float"},
            {"items": "list", "count": "int", "scanned_count": "int", "truncated": "bool"}, "readonly", False, "light", 20.0, True, "largest_files_result",
            pc_skills.skill_files_find_largest,
            param_descriptions={
                "path": "Root directory to scan: alias ('downloads', 'documents', 'desktop', 'pictures', 'videos'), '~/Downloads', or full Windows path (e.g. 'D:\\').",
                "top_n": "How many largest files to return (1-50, default 5). Example: 5 for '5 largest files'.",
                "scan_limit": "Maximum total files to inspect before stopping (default 50000, floor max(top_n, 100), cap 100000). NOT the number of results to return.",
                "max_seconds": "Scan time cap in seconds (1-30, default 15.0).",
            },
        ),
        SkillSpec(
            "files.read", "files", "Read bounded UTF-8 text file (secret-scrubbed, fenced)",
            {"path": "path", "max_chars": "int"}, {"content": "str", "size_bytes": "int"}, "readonly", False, "light", 5.0, True, "result_ok",
            pc_skills.skill_files_read, ("path",),
            param_descriptions={
                "path": "UTF-8 text file path (e.g. '~/Documents/notes.txt' or 'D:\\proj\\README.md').",
                "max_chars": "Max characters to return (64-24000, default 8000).",
            },
        ),
        SkillSpec(
            "files.write", "files", "Atomically write UTF-8 text file inside an allowed non-protected path",
            {"path": "path", "content": "str", "overwrite": "bool"}, {"path": "str", "size": "int"}, "reversible_local", False, "light", 5.0, False, "file_written_nonempty",
            pc_skills.skill_files_write, ("path", "content"),
            param_descriptions={
                "path": "Destination file path (e.g. '~/Documents/summary.md').",
                "content": "Full UTF-8 text content to write.",
                "overwrite": "Set True to replace an existing file (default False).",
            },
        ),
        SkillSpec(
            "files.mkdir", "files", "Create a directory inside an allowed non-protected path",
            {"path": "path"}, {"path": "str"}, "reversible_local", False, "light", 5.0, True, "dir_exists",
            pc_skills.skill_files_mkdir, ("path",),
            param_descriptions={
                "path": "Directory path to create (e.g. '~/Documents/Reports').",
            },
        ),
        SkillSpec(
            "files.copy", "files", "Copy a file safely without overwriting by default",
            {"src": "path", "dst": "path", "overwrite": "bool"}, {"src": "str", "dst": "str"}, "reversible_local", False, "light", 15.0, False, "file_moved_or_copied",
            pc_skills.skill_files_copy, ("src", "dst"),
            param_descriptions={
                "src": "Existing source file path (e.g. '~/Downloads/report.pdf').",
                "dst": "Destination file or folder path (e.g. '~/Documents/report.pdf').",
                "overwrite": "Set True to overwrite destination if it exists (default False).",
            },
        ),
        SkillSpec(
            "files.move", "files", "Move a file or folder safely with an undo record",
            {"src": "path", "dst": "path"}, {"src": "str", "dst": "str"}, "reversible_local", False, "light", 15.0, False, "file_moved_or_copied",
            pc_skills.skill_files_move, ("src", "dst"),
            param_descriptions={
                "src": "Existing source file or folder path.",
                "dst": "Destination file or folder path (auto-renamed if destination exists).",
            },
        ),
        SkillSpec(
            "files.rename", "files", "Rename a file or folder in place with an undo record",
            {"src": "path", "new_name": "str"}, {"src": "str", "dst": "str"}, "reversible_local", False, "light", 10.0, False, "file_moved_or_copied",
            pc_skills.skill_files_rename, ("src", "new_name"),
            param_descriptions={
                "src": "Existing file or folder path to rename.",
                "new_name": "New basename only with extension, no slashes (e.g. 'invoice_2026.pdf').",
            },
        ),
        SkillSpec(
            "files.trash", "files", "Move a file or folder to Recycle Bin via send2trash (never permanent delete)",
            {"path": "path"}, {"src": "str", "recycle_bin": "bool"}, "reversible_local", False, "light", 10.0, False, "file_trashed",
            pc_skills.skill_files_trash, ("path",),
            param_descriptions={
                "path": "File or folder path to send to Recycle Bin (e.g. '~/Downloads/old.zip').",
            },
        ),
        SkillSpec(
            "files.apply_sort", "files", "Organize top-level files into category subfolders with an undo record",
            {"folder": "str"}, {"folder": "str", "moved": "int", "destinations": "list"}, "reversible_local", False, "light", 20.0, False, "folder_sorted",
            pc_skills.skill_files_apply_sort,
            param_descriptions={
                "folder": "Folder alias ('downloads', 'documents', 'desktop') or full Windows path to organize (default 'downloads').",
            },
        ),
        SkillSpec(
            "files.zip", "files", "Create a CRC-checked zip archive from a source path or directory (skips secrets and symlinks)",
            {"src": "path", "dst": "path", "max_bytes": "int", "max_entries": "int"},
            {"path": "str", "entries": "int", "bytes": "int", "skipped": "int"}, "reversible_local", False, "light", 30.0, False, "zip_archive",
            pc_skills.skill_files_zip, ("src", "dst"),
            param_descriptions={
                "src": "Existing file or folder path to compress (alias like 'documents', '~/Documents/Reports', or full Windows path).",
                "dst": "Output .zip file path (e.g. '~/Documents/reports.zip').",
                "max_bytes": "Optional uncompressed byte limit for the archive.",
                "max_entries": "Optional maximum number of archived file entries.",
            },
        ),
        SkillSpec(
            "files.unzip", "files", "Extract a zip archive to a target directory safely (zip-slip, symlink, and zip-bomb guarded)",
            {"src": "path", "dst": "path", "max_bytes": "int", "max_entries": "int", "max_ratio": "float"},
            {"dst": "str", "extracted": "int", "bytes": "int", "skipped": "int"}, "reversible_local", False, "light", 30.0, False, "unzip_output",
            pc_skills.skill_files_unzip, ("src", "dst"),
            param_descriptions={
                "src": "Existing .zip archive file path (e.g. '~/Downloads/archive.zip').",
                "dst": "Destination directory path for extracted contents (e.g. '~/Downloads/extracted').",
                "max_bytes": "Optional total uncompressed extraction byte limit.",
                "max_entries": "Optional maximum number of archive entries allowed.",
                "max_ratio": "Optional maximum uncompressed-to-compressed ratio guard.",
            },
        ),
        SkillSpec(
            "files.find_duplicates", "files", "Find duplicate files using size and SHA-256 content hash (read-only, never deletes)",
            {"path": "path", "recursive": "bool", "max_files": "int", "max_bytes_per_file": "int"},
            {"root": "str", "scanned": "int", "groups": "list"}, "readonly", False, "light", 30.0, True, "duplicate_report",
            pc_skills.skill_files_find_duplicates, ("path",),
            param_descriptions={
                "path": "Directory path to scan for identical content (alias like 'downloads' or full Windows path).",
                "recursive": "True to scan nested folders, False for top-level only (default True).",
                "max_files": "Optional cap on total regular files inspected (default 5000).",
                "max_bytes_per_file": "Optional maximum per-file byte limit for hashing.",
            },
        ),
        SkillSpec(
            "desktop.open_app", "desktop", "Launch or focus an installed application",
            {"app": "str"}, {"window_title": "str", "matched": "bool"}, "reversible_local", False, "light", 10.0, True, "window_present",
            pc_skills.skill_desktop_open_app, ("app",),
            param_descriptions={
                "app": "Application name to open or focus (e.g. 'Google Chrome', 'Notepad', 'Antigravity', 'VLC').",
            },
        ),
        SkillSpec(
            "desktop.focus_app", "desktop", "Bring an already-open application window to the foreground",
            {"app": "str"}, {"window_title": "str", "matched": "bool"}, "reversible_local", False, "light", 6.0, True, "window_present",
            pc_skills.skill_desktop_focus_app, ("app",),
            param_descriptions={
                "app": "Running application or window title substring to focus (e.g. 'Chrome', 'VS Code').",
            },
        ),
        SkillSpec(
            "desktop.close_app", "desktop", "Close an application window cleanly",
            {"app": "str"}, {"message": "str"}, "reversible_local", False, "light", 8.0, False, "result_ok",
            pc_skills.skill_desktop_close_app, ("app",),
            param_descriptions={
                "app": "Running application name to close cleanly (e.g. 'Notepad').",
            },
        ),
        SkillSpec(
            "desktop.open_folder", "desktop", "Open a non-protected folder in Windows File Explorer",
            {"path": "path"}, {"path": "str", "message": "str"}, "reversible_local", False, "light", 8.0, True, "result_ok",
            pc_skills.skill_desktop_open_folder, ("path",),
            param_descriptions={
                "path": "Folder alias ('downloads', 'documents', 'desktop', 'pictures', 'videos'), '~/Downloads', or full Windows path.",
            },
        ),
        SkillSpec(
            "desktop.hotkey", "desktop", "Send a safe keyboard shortcut combo to the active window",
            {"combo": "str"}, {"message": "str"}, "reversible_local", False, "light", 5.0, False, "result_ok",
            pc_skills.skill_desktop_hotkey, ("combo",),
            param_descriptions={
                "combo": "Plus-separated shortcut combo (e.g. 'ctrl+s', 'ctrl+c', 'alt+tab'). Dangerous combos like ctrl+alt+del are blocked.",
            },
        ),
        SkillSpec(
            "desktop.type_text", "desktop", "Type plain text into the active non-sensitive window",
            {"text": "str"}, {"message": "str"}, "reversible_local", False, "light", 10.0, False, "result_ok",
            pc_skills.skill_desktop_type_text, ("text",),
            param_descriptions={
                "text": "Plain text to type into the currently focused non-sensitive field. Never enter passwords or OTPs.",
            },
        ),
        SkillSpec(
            "desktop.fill_field", "desktop", "Fill a non-secret named UI input field",
            {"field": "str", "text": "str"}, {"message": "str"}, "reversible_local", False, "light", 10.0, False, "result_ok",
            pc_skills.skill_desktop_fill_field, ("field",),
            param_descriptions={
                "field": "Visible UI label of the non-secret field (e.g. 'Search', 'Subject'). Password/OTP/PIN fields are refused.",
                "text": "Text value to enter into the field.",
            },
        ),
        SkillSpec(
            "desktop.scroll", "desktop", "Scroll the active window vertically or horizontally",
            {"direction": "str"}, {"message": "str"}, "reversible_local", False, "light", 5.0, False, "result_ok",
            pc_skills.skill_desktop_scroll,
            param_descriptions={
                "direction": "Scroll direction: 'up', 'down', 'left', or 'right' (default 'down').",
            },
        ),
        SkillSpec(
            "desktop.click_target", "desktop", "Click a visible UIA/OCR target label on screen",
            {"target": "str"}, {"message": "str"}, "reversible_local", False, "light", 10.0, False, "result_ok",
            pc_skills.skill_desktop_click_target, ("target",),
            param_descriptions={
                "target": "Exact visible button, link, or tab label to click (e.g. 'Downloads', 'Refresh').",
            },
        ),
        SkillSpec(
            "desktop.window_list", "desktop", "List visible top-level windows (sensitive titles masked)",
            {}, {"items": "list", "count": "int"}, "readonly", False, "light", 5.0, True, "result_ok",
            pc_skills.skill_desktop_window_list,
        ),
        SkillSpec(
            "desktop.clipboard_read", "desktop", "Read secret-scrubbed plain text from the clipboard",
            {}, {"content": "str"}, "readonly", False, "light", 4.0, True, "result_ok",
            pc_skills.skill_desktop_clipboard_read,
        ),
        SkillSpec(
            "desktop.clipboard_write", "desktop", "Write bounded plain text to the clipboard",
            {"text": "str"}, {"count": "int"}, "reversible_local", False, "light", 4.0, True, "result_ok",
            pc_skills.skill_desktop_clipboard_write, ("text",),
            param_descriptions={
                "text": "Plain text to copy to the system clipboard (max 16000 chars).",
            },
        ),
        SkillSpec(
            "desktop.volume", "desktop", "Get, set, step, mute, or unmute system volume (pycaw on Windows)",
            {"level": "int", "direction": "str", "step": "int"}, {"level": "int", "muted": "bool"}, "reversible_local", False, "light", 5.0, True, "volume_changed",
            pc_skills.skill_desktop_volume,
            param_descriptions={
                "level": "Absolute volume percentage 0-100 (e.g. 30). Omit when using direction='up'/'down'/'mute'/'unmute'/'get'.",
                "direction": "Relative or state action: 'get', 'up', 'down', 'mute', or 'unmute'.",
                "step": "Percent step size when direction is 'up' or 'down' (default 10).",
            },
        ),
        SkillSpec(
            "desktop.brightness", "desktop", "Adjust display brightness via WMI",
            {"level": "int", "direction": "str"}, {"message": "str"}, "reversible_local", False, "light", 8.0, True, "result_ok",
            pc_skills.skill_desktop_brightness,
            param_descriptions={
                "level": "Absolute display brightness percentage 5-100 (e.g. 60).",
                "direction": "Relative action when level is omitted: 'set', 'up', or 'down'.",
            },
        ),
    )
    for sp in specs + pc_specs:
        reg.register(sp)

    # Roadmap Items 1-12 modular skill packs (additive, thin adapters).
    from .browser_skills import build_browser_skill_specs
    from .capability_gaps import build_gap_skill_specs
    from .doc_edit_skills import build_doc_edit_skill_specs
    from .file_search_index import build_file_search_skill_specs
    from .google_workspace import build_google_skill_specs
    from .mcp_skills import build_mcp_skill_specs
    from .skill_proposals import build_proposal_skill_specs
    from .telegram_approval import build_telegram_skill_specs
    from .triggers import build_trigger_skill_specs
    from .undo_manager import build_undo_skill_specs
    from .vision_fallback import build_vision_skill_specs

    for pack in (
        build_gap_skill_specs(),
        build_vision_skill_specs(),
        build_browser_skill_specs(),
        build_google_skill_specs(),
        build_trigger_skill_specs(),
        build_telegram_skill_specs(),
        build_file_search_skill_specs(),
        build_doc_edit_skill_specs(),
        build_undo_skill_specs(),
        build_mcp_skill_specs(),
        build_proposal_skill_specs(),
    ):
        for sp in pack:
            reg.register(sp)
    # Phase 12.5: Register real-backed core desktop/safety skills in the production registry
    # (deduplicated; zero stubs; shutdown stays gated_manual_handoff + financial_destructive).
    from .cognitive.capability_intel import register_core_cognitive_skills

    register_core_cognitive_skills(reg)
    return reg


def probe_skill_adapters(
    *,
    registry: SkillRegistry | None = None,
    memory: Any = None,
    live: bool = False,
) -> list[dict[str, Any]]:
    """Report honest readiness for every registered skill (never claims available from registration alone)."""
    import shutil
    from .cdp_client import probe_cdp
    from .job_assistant import load_candidate_profile
    from .social_studio import check_linkedin_api_capability

    reg = registry or build_default_registry()
    cdp_ok = False
    try:
        cdp_ok = bool(probe_cdp(timeout_s=0.25))
    except Exception:
        cdp_ok = False
    prof = load_candidate_profile()
    prof_ready = bool(prof.get("full_name") and prof.get("skills"))
    li_api = check_linkedin_api_capability()
    git_ok = bool(shutil.which("git"))
    try:
        import PIL.Image  # noqa: F401
        pil_ok = True
    except Exception:
        pil_ok = False

    # Inspect verified mission executions if TaskStateStore exists (never invent timestamps or evidence).
    verified_skills: dict[str, dict[str, Any]] = {}
    try:
        from .task_state import TaskStateStore

        for m in TaskStateStore().list_missions(limit=50):
            m_ts = m.get("completed_ts") or m.get("updated_ts") or m.get("created_ts")
            cp_by_step = {
                str(cp.get("step_id") or ""): cp.get("ts")
                for cp in (m.get("checkpoints") or [])
                if isinstance(cp, dict) and cp.get("step_id") and cp.get("ts") is not None
            }
            for st in m.get("steps") or []:
                ver = st.get("verification") or {}
                if st.get("status") == "completed" and ver.get("ok"):
                    sn = str(st.get("skill") or "")
                    sid = str(st.get("step_id") or "")
                    if sn and sn not in verified_skills:
                        verified_skills[sn] = {
                            "task_id": str(m.get("task_id") or ""),
                            "verified_at": cp_by_step.get(sid) or st.get("finished_at") or st.get("completed_at") or m_ts,
                            "evidence_keys": sorted(str(k) for k in ver.keys()),
                        }
    except Exception:
        pass

    rows: list[dict[str, Any]] = []
    for sp in reg.list_specs():
        name = sp["name"]
        mode = sp["adapter_mode"]
        configured = True
        reachable = True
        note = ""
        if name in {"browser.read_url", "browser.extract", "browser.fill", "browser.click", "jobs.prefill_assist"}:
            configured = cdp_ok
            reachable = cdp_ok
            note = "Chrome CDP :9222 connected" if cdp_ok else "Launch dedicated Chrome debug profile (:9222)"
        elif name == "browser.profile_status":
            configured = True
            reachable = True
            note = "Read-only dedicated Chrome profile inspector"
        elif name.startswith(("gmail.", "gcal.")):
            from .google_workspace import google_oauth_status

            gst = google_oauth_status()
            configured = bool(gst.get("configured") and gst.get("scopes_ok"))
            reachable = False
            note = str(gst.get("error") or ("Configured (unverified)" if gst.get("ok") else (gst.get("setup_hint") or "OAuth not configured")))[:120]
        elif name.startswith("triggers."):
            from .triggers import probe_watchdog

            wd = probe_watchdog()
            configured = True
            reachable = True
            note = "watchdog active" if wd else "watchdog not installed (polling fallback)"
        elif name == "telegram.status":
            from .telegram_approval import telegram_status

            tst = telegram_status()
            configured = bool(tst.get("configured"))
            reachable = False
            note = "Bot token & allowlist configured" if configured else str(tst.get("setup_hint") or "Unconfigured (fail-closed)")[:120]
        elif name in {"office.capabilities", "office.pptx_edit", "pdf.merge", "pdf.split", "pdf.fill_form", "pdf.ocr"}:
            from .doc_edit_skills import pdf_capabilities

            pcap = pdf_capabilities()
            caps = pcap.get("capabilities") if isinstance(pcap.get("capabilities"), dict) else pcap
            if name == "office.capabilities":
                configured = True
                reachable = True
                note = f"ocr_ready={bool(pcap.get('ocr_ready'))}"
            elif name == "office.pptx_edit":
                configured = bool(caps.get("python_pptx"))
                reachable = configured
                note = "python-pptx available" if configured else "Missing python-pptx"
            elif name == "pdf.ocr":
                configured = bool(pcap.get("ocr_ready"))
                reachable = configured
                note = "Local Tesseract OCR ready" if configured else "Missing pytesseract/tesseract/pymupdf/PIL"
            else:
                configured = bool(caps.get("pypdf"))
                reachable = configured
                note = "pypdf available" if configured else "Missing pypdf"
        elif name == "mcp.allowlist_status":
            from .mcp_skills import load_mcp_allowlist

            pol = load_mcp_allowlist()
            configured = bool(pol.get("enabled"))
            reachable = True
            note = f"allowlist enabled={configured}, servers={len(pol.get('servers') or {})}"
        elif name == "mcp.call":
            from .mcp_skills import load_mcp_allowlist

            pol = load_mcp_allowlist()
            configured = bool(pol.get("enabled") and pol.get("servers"))
            reachable = False
            note = "Fail-closed MCP allowlist active" if configured else "mcp_allowlist.json disabled/empty"
        elif name in {"desktop.vision_locate", "desktop.vision_click"}:
            configured = pil_ok
            reachable = False
            note = "UIA/OCR + guarded SoM vision (Pillow ready)" if pil_ok else "UIA/OCR only (Pillow unavailable)"
        elif name in {"skills.propose", "skills.list_proposals"}:
            configured = True
            reachable = True
            note = "Draft-only proposal store (never auto-applies or executes)"
        elif name in {"jobs.suitability", "jobs.prepare_docs", "jobs.select_resume", "jobs.preview_card", "jobs.verify_submission"}:
            configured = prof_ready if name != "jobs.verify_submission" else True
            reachable = True
            note = "candidate_profile.json ready" if configured else "Set skills in candidate_profile.json"
        elif name in {"coding.branch", "coding.edit", "coding.diff", "coding.locate_bug", "coding.create_test", "coding.fix_loop", "coding.report", "coding.propose_commit", "git.inspect"}:
            configured = git_ok
            reachable = git_ok
            note = "git CLI available" if git_ok else "git not found on PATH"
        elif name == "social.publish":
            configured = bool(li_api.get("api_ready"))
            reachable = False
            note = "Official API configured" if configured else "Manual handoff (no LinkedIn API token)"
        elif name == "social.preview_card":
            configured = pil_ok
            reachable = pil_ok
            note = "Pillow offline renderer ready" if pil_ok else "Pillow not installed"
        elif name == "social.research_topics":
            configured = True
            reachable = False
            note = "Public Google News RSS only (zero LinkedIn scraping)"
        elif name == "social.prepare_payload":
            configured = True
            reachable = True
            note = "Official API payload preview (manual_handoff while token unset)" if not li_api.get("api_ready") else "Official API env vars present (approval required)"
        elif name in {"image.providers", "image.history"}:
            configured = True
            reachable = True
            note = "Local provider/ledger inspector (zero secret values)"
        elif name == "image.generate":
            from .image_gen import check_image_providers

            ip = check_image_providers()
            cloud_on = [k for k, v in ip["providers"].items() if v.get("kind") == "cloud" and v.get("configured")]
            configured = bool(cloud_on or pil_ok)
            reachable = pil_ok
            note = f"Cloud keys: {', '.join(cloud_on) or 'none'} | Pillow card fallback: {'on' if pil_ok else 'off'}"
        elif name == "image.edit":
            configured = pil_ok
            reachable = pil_ok
            note = "Pillow offline image editor ready" if pil_ok else "Pillow not installed"
        elif name == "email.read_inbox":
            configured = True
            reachable = True
            note = "Local .eml/text directory reader (Gmail OAuth checked via email.api_status)"
        elif name == "email.api_status":
            from .email_drafter import check_gmail_api_capability

            gm = check_gmail_api_capability()
            configured = bool(gm.get("api_ready"))
            reachable = True
            note = str(gm.get("note") or "")
        elif name in {"email.verify_recipient", "email.verify_sent", "email.sync_followups"}:
            configured = True
            reachable = True
            note = "Local verification / calendar sync helper (never auto-sends)"
        elif name == "mcp.list_servers":
            if live:
                try:
                    from .health_ptt import check_mcp_health

                    mh = check_mcp_health(live_probe=True, timeout_s=15.0)
                    reachable = bool(mh.get("healthy", 0) == mh.get("total", 0) and mh.get("total", 0) > 0)
                    note = f"{mh.get('healthy', 0)}/{mh.get('total', 0)} live healthy"
                except Exception as exc:
                    reachable = False
                    note = type(exc).__name__
            else:
                note = "Cached MCP registry (pass --live to probe)"
        elif name == "research.headlines":
            if live:
                out = reg.execute(name, {"query": "technology", "limit": 1}, {})
                reachable = bool(out.get("ok"))
                note = "RSS live ok" if reachable else str(out.get("error") or "RSS unreachable")[:80]
            else:
                note = "Google News RSS adapter (online; pass --live to probe)"
        elif name == "desktop.screenshot":
            import importlib.util

            mss_ok = importlib.util.find_spec("mss") is not None
            configured = bool(pil_ok or mss_ok)
            reachable = configured
            note = "Local sensitive-window-guarded screenshot (WGC/MSS/PIL)" if configured else "No local capture backend (install pillow or mss)"
        elif name == "desktop.resume_work":
            configured = True
            reachable = True
            note = "Local unfinished-work scanner (work_resume.list_unfinished_work)"
        elif mode == "gated_manual_handoff":
            reachable = False
            note = "Manual confirmation / handoff only (never auto-executes)"

        v_meta = verified_skills.get(name)
        rows.append({
            "name": name,
            "group": sp["group"],
            "permission_tier": sp["permission_tier"],
            "adapter_mode": mode,
            "implemented": True,
            "configured": configured,
            "reachable": reachable,
            "verified_e2e": v_meta is not None,
            "verified_task_id": v_meta["task_id"] if v_meta else "",
            "verified_at": v_meta["verified_at"] if v_meta else None,
            "verified_evidence_keys": v_meta["evidence_keys"] if v_meta else [],
            "note": note,
        })
    return rows
