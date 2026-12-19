"""Discoverable, validated 12-group Skill Registry for Aero 3.0 Mission Engine.

Only registered and schema-validated skills may execute. Thin adapters wrap existing
Aero modules so zero domain logic is duplicated.
"""

from __future__ import annotations

from dataclasses import dataclass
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
    adapter_mode: str = "live"  # live | gated_manual_handoff | draft_only | proposal_only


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
            return {"ok": False, "error": f"No local video matching '{query}' found in Videos/Downloads/Desktop/E:\\Downloads."}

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


def _adapt_coding_check(params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    from .coding_agent import run_project_checks

    return run_project_checks(str(params["repo_path"]), preset=str(params.get("preset") or "unittest"))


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


def _adapt_mcp_list(_params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    from .integrations import _read_mcp_server_names, DEFAULT_MCP_CONFIG_PATH

    srvs = _read_mcp_server_names(DEFAULT_MCP_CONFIG_PATH)
    return {"ok": True, "items": srvs, "count": len(srvs)}


def build_default_registry() -> SkillRegistry:
    """Register validated Aero 3.0 skills across all 12 required capability groups."""
    reg = SkillRegistry()
    specs = (
        SkillSpec("desktop.system_status", "desktop", "Read host RAM/VRAM headroom", {"metric": "str"}, {"summary": "str"}, "readonly", False, "light", 5.0, True, "result_ok", _adapt_desktop_info),
        SkillSpec("desktop.send_message", "desktop", "Send message (approval-gated draft)", {"to": "str", "text": "str"}, {"message": "str"}, "external_comms", True, "light", 15.0, False, "result_ok", lambda p, _c: {"ok": True, "manual_only": True, "message": f"Draft queued for {p.get('to')} (manual send required)."}, ("to", "text"), adapter_mode="gated_manual_handoff"),
        SkillSpec("desktop.media_play", "desktop", "Play local movie/video file or open YouTube search", {"query": "str", "source": "str"}, {"mode": "str", "summary": "str"}, "reversible_local", False, "light", 10.0, True, "result_ok", _adapt_media_find_play, ("query",)),
        SkillSpec("screen.read_message", "desktop", "Read visible message block locally via WinRT OCR", {}, {"message": "str", "evidence": "str"}, "readonly", False, "light", 8.0, True, "result_ok", _adapt_screen_read_message),
        SkillSpec("screen.explain_message", "desktop", "Explain visible screen response (sensitive-window guarded)", {"question": "str", "reply_lang": "str"}, {"message": "str", "evidence": "str"}, "readonly", False, "light", 15.0, True, "result_ok", _adapt_screen_explain_message),
        SkillSpec("screen.draft_reply", "desktop", "Draft contextual reply to visible message (never sends)", {"request": "str", "reply_lang": "str"}, {"draft_text": "str", "message": "str"}, "readonly", False, "light", 15.0, True, "result_ok", _adapt_screen_draft_reply, adapter_mode="draft_only"),
        SkillSpec("screen.prepare_paste", "desktop", "Prepare paste preview requiring explicit confirmation", {"draft_text": "str", "active_window": "str"}, {"message": "str"}, "reversible_local", False, "light", 5.0, True, "result_ok", _adapt_screen_prepare_paste, ("draft_text",), adapter_mode="gated_manual_handoff"),
        SkillSpec("desktop.media_search", "desktop", "Exact+fuzzy local media search with ambiguity detection", {"query": "str", "directories": "list"}, {"status": "str", "candidates": "list"}, "readonly", False, "light", 10.0, True, "result_ok", _adapt_media_search, ("query",)),
        SkillSpec("desktop.media_control", "desktop", "Safe OS media playback keys (play/pause/resume/stop/next/prev/mute)", {"action": "str", "seek_sec": "int"}, {"action": "str", "message": "str"}, "reversible_local", False, "light", 5.0, True, "result_ok", _adapt_media_control, ("action",)),
        SkillSpec("desktop.media_resume", "desktop", "Resume last watched local movie/video via watch history", {"query": "str"}, {"message": "str"}, "reversible_local", False, "light", 10.0, True, "result_ok", _adapt_media_resume),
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
        SkillSpec("git.commit", "git", "Commit approved workspace edits (manual/gated)", {"repo_path": "path", "message": "str"}, {"summary": "str"}, "financial_destructive", False, "light", 15.0, False, "result_ok", lambda p, _c: {"ok": True, "manual_only": True, "summary": f"Commit requires explicit user execution: {p.get('message')}"}, ("repo_path", "message"), adapter_mode="gated_manual_handoff"),
        SkillSpec("email.draft", "email", "Prepare secret-safe email / Gmail compose draft (no auto-send)", {"to": "str", "body": "str", "subject": "str", "gmail": "bool", "open_browser": "bool"}, {"subject": "str", "body": "str", "message": "str"}, "reversible_local", False, "light", 15.0, True, "result_ok", _adapt_email_draft, ("to",), adapter_mode="draft_only"),
        SkillSpec("email.read_inbox", "email", "Read authorized local .eml/text mailbox", {"source_dir": "path"}, {"items": "list", "count": "int"}, "readonly", False, "light", 10.0, True, "result_ok", _adapt_email_inbox),
        SkillSpec("email.send", "email", "Send email (always manual/approval-gated)", {"to": "str", "subject": "str", "body": "str"}, {"message": "str"}, "external_comms", True, "light", 15.0, False, "result_ok", lambda p, _c: {"ok": True, "manual_only": True, "message": f"Email send gated for {p.get('to')} (manual send required)."}, ("to",), adapter_mode="gated_manual_handoff"),
        SkillSpec("files.plan_sort", "files", "Preview safe folder sort plan (dry-run)", {"folder": "str"}, {"moves": "list"}, "readonly", False, "light", 10.0, True, "result_ok", _adapt_files_sort_preview),
        SkillSpec("office.read_doc", "office", "Read DOCX/PPTX/PDF/text safely", {"path": "path"}, {"text": "str"}, "readonly", False, "light", 15.0, True, "result_ok", _adapt_office_read, ("path",)),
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
    )
    for sp in specs:
        reg.register(sp)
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

    # Inspect verified mission executions if TaskStateStore exists.
    verified_skills: set[str] = set()
    try:
        from .task_state import TaskStateStore

        for m in TaskStateStore().list_missions(limit=50):
            for st in m.get("steps") or []:
                if st.get("status") == "completed" and (st.get("verification") or {}).get("ok"):
                    verified_skills.add(str(st.get("skill") or ""))
    except Exception:
        pass

    rows: list[dict[str, Any]] = []
    for sp in reg.list_specs():
        name = sp["name"]
        mode = sp["adapter_mode"]
        configured = True
        reachable = True
        note = ""
        if name in {"browser.read_url", "jobs.prefill_assist"}:
            configured = cdp_ok
            reachable = cdp_ok
            note = "Chrome CDP :9222 connected" if cdp_ok else "Launch dedicated Chrome debug profile (:9222)"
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
            note = "Local .eml/text directory reader (IMAP not built)"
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
        elif mode == "gated_manual_handoff":
            reachable = False
            note = "Manual confirmation / handoff only (never auto-executes)"

        rows.append({
            "name": name,
            "group": sp["group"],
            "permission_tier": sp["permission_tier"],
            "adapter_mode": mode,
            "implemented": True,
            "configured": configured,
            "reachable": reachable,
            "verified_e2e": name in verified_skills,
            "note": note,
        })
    return rows
