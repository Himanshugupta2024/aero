"""Social Media & Publishing Draft Studio for Aero 3.0.

Prepares drafts, captions, hashtags, asset validations, and optional publishing calendar
reminders. Prefers official authorized APIs only; never scrapes or posts via prohibited
LinkedIn browser automation, and never publishes without explicit approval.
"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any

from .atomic_config import atomic_write_json, atomic_write_text
from .audit import scrub_audit_detail
from .brain import DEFAULT_HOME_DIR
from .permission_policy import is_protected_path

DEFAULT_DRAFTS_DIR = DEFAULT_HOME_DIR / "social_drafts"
PUBLISH_STATES = ("draft", "manual_handoff", "authorized_submission", "confirmed_publication")


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")[:36] or "post"


def check_linkedin_api_capability(environ: dict[str, str] | None = None) -> dict[str, Any]:
    """Inspect presence of official LinkedIn API env vars without printing secret values."""
    env = os.environ if environ is None else environ
    has_token = bool((env.get("LINKEDIN_ACCESS_TOKEN") or "").strip())
    has_urn = bool((env.get("LINKEDIN_PERSON_URN") or "").strip())
    ready = has_token and has_urn
    return {
        "ok": True,
        "api_ready": ready,
        "mode": "official_api" if ready else "manual_handoff",
        "missing": [k for k, ok in (("LINKEDIN_ACCESS_TOKEN", has_token), ("LINKEDIN_PERSON_URN", has_urn)) if not ok],
    }


def _validate_assets(asset_paths: tuple[str, ...] | list[str]) -> tuple[list[str], list[str]]:
    valid: list[str] = []
    rejected: list[str] = []
    for raw in asset_paths:
        s = str(raw or "").strip()
        if not s:
            continue
        is_prot, why = is_protected_path(s)
        if is_prot:
            rejected.append(f"{s} ({why})")
            continue
        p = Path(s)
        if not p.is_file():
            rejected.append(f"{s} (not found)")
            continue
        valid.append(str(p.resolve(strict=False)))
    return valid, rejected


def create_social_draft(
    topic: str,
    *,
    platform: str = "linkedin",
    key_points: tuple[str, ...] | list[str] = (),
    hashtags: tuple[str, ...] | list[str] = (),
    asset_paths: tuple[str, ...] | list[str] = (),
    publish_at: str = "",
    drafts_dir: Path | None = None,
    memory: Any = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Save a structured social post draft + Markdown preview (never publishes automatically)."""
    clean_topic = scrub_audit_detail(" ".join((topic or "").split()).strip(), max_chars=180)
    if not clean_topic:
        return {"ok": False, "error": "Post topic is required."}
    plat = (platform or "linkedin").strip().lower()[:24]
    valid_assets, rejected_assets = _validate_assets(asset_paths)
    if rejected_assets:
        return {"ok": False, "error": f"Rejected unsafe or missing asset(s): {rejected_assets[0]}"}

    tags = [t if t.startswith("#") else f"#{re.sub(r'[^A-Za-z0-9_]', '', t)}" for t in hashtags if str(t).strip()]
    if not tags:
        tags = ["#Engineering", "#Projects", "#BuildInPublic"]
    pts = [scrub_audit_detail(str(p).strip(), max_chars=160) for p in key_points if str(p).strip()]
    if not pts:
        pts = [f"What I built: {clean_topic}", "Key technical lesson learned", "Next milestone / feedback welcome"]

    draft_id = f"sd-{uuid.uuid4().hex[:8]}"
    body_lines = [clean_topic, "", *[f"- {p}" for p in pts], "", " ".join(tags[:8])]
    caption = "\n".join(body_lines)
    base_dir = drafts_dir or DEFAULT_DRAFTS_DIR
    json_path = base_dir / f"{draft_id}_{_slug(clean_topic)}.json"
    md_path = base_dir / f"{draft_id}_{_slug(clean_topic)}.md"

    payload = {
        "draft_id": draft_id,
        "platform": plat,
        "topic": clean_topic,
        "caption": caption,
        "hashtags": tags[:8],
        "assets": valid_assets,
        "publish_at": publish_at,
        "publish_state": "draft",
        "created_ts": round(time.time(), 3),
        "post_url": "",
    }
    if dry_run:
        return {"ok": True, "dry_run": True, "draft_id": draft_id, "publish_state": "draft", "draft_path": str(md_path), "caption": caption}

    ok_j, err_j = atomic_write_json(json_path, payload, keep_backup=False)
    if not ok_j:
        return {"ok": False, "error": err_j}
    md_txt = f"# {plat.title()} Post Draft — {clean_topic}\n\n> Status: **draft** (manual approval required before publishing)\n\n{caption}\n"
    if valid_assets:
        md_txt += "\n## Assets\n" + "\n".join(f"- {a}" for a in valid_assets) + "\n"
    ok_m, err_m = atomic_write_text(md_path, md_txt, keep_backup=False)
    if not ok_m:
        return {"ok": False, "error": err_m}

    cal_note = ""
    if publish_at and memory is not None and hasattr(memory, "add_calendar_event"):
        try:
            from .calendar_ops import parse_event_when

            st_ts, en_ts, p_err = parse_event_when(publish_at)
            if not p_err and st_ts is not None:
                memory.add_calendar_event(f"Review/publish {plat} draft: {clean_topic[:50]}", st_ts, en_ts or (st_ts + 1800))
                cal_note = f"Reminder added for {publish_at}."
        except Exception:
            pass

    return {
        "ok": True,
        "draft_id": draft_id,
        "platform": plat,
        "publish_state": "draft",
        "draft_path": str(md_path),
        "json_path": str(json_path),
        "caption": caption,
        "message": f"Saved {plat.title()} draft '{draft_id}'. {cal_note} Review and approve before publishing.".strip(),
    }


def list_social_drafts(*, drafts_dir: Path | None = None, limit: int = 20) -> list[dict[str, Any]]:
    base_dir = drafts_dir or DEFAULT_DRAFTS_DIR
    if not base_dir.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for p in sorted(base_dir.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True)[: max(1, int(limit))]:
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(obj, dict):
                out.append(obj)
        except Exception:
            continue
    return out


def record_publish_outcome(
    draft_id: str,
    new_state: str,
    *,
    post_url: str = "",
    approved: bool = False,
    drafts_dir: Path | None = None,
) -> dict[str, Any]:
    """Advance draft lifecycle honestly (blocks transition past draft without explicit approval)."""
    st = (new_state or "").strip().lower()
    if st not in PUBLISH_STATES:
        return {"ok": False, "error": f"Invalid publish state '{new_state}'."}
    if st in {"authorized_submission", "confirmed_publication"} and not approved:
        return {"ok": False, "error": "Explicit approval required before recording submission or publication."}
    if st == "confirmed_publication" and not (post_url or "").startswith("https://"):
        return {"ok": False, "error": "Confirmed publication requires an HTTPS post_url."}
    base_dir = drafts_dir or DEFAULT_DRAFTS_DIR
    matches = list(base_dir.glob(f"{draft_id}_*.json")) if base_dir.is_dir() else []
    if not matches:
        return {"ok": False, "error": f"Draft '{draft_id}' not found."}
    jp = matches[0]
    try:
        data = json.loads(jp.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"ok": False, "error": f"Corrupt draft file: {exc}"}
    data["publish_state"] = st
    data["post_url"] = post_url if post_url.startswith("https://") else data.get("post_url", "")
    data["updated_ts"] = round(time.time(), 3)
    ok_w, err_w = atomic_write_json(jp, data, keep_backup=True)
    if not ok_w:
        return {"ok": False, "error": err_w}
    return {"ok": True, "draft_id": draft_id, "publish_state": st, "post_url": data["post_url"]}


def create_preview_card_png(
    topic: str,
    *,
    key_points: tuple[str, ...] | list[str] = (),
    hashtags: tuple[str, ...] | list[str] = (),
    out_path: str | Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Render a clean offline 1200x630 LinkedIn preview card PNG via Pillow (0 VRAM, no paid API)."""
    clean_topic = scrub_audit_detail(" ".join((topic or "").split()).strip(), max_chars=110)
    if not clean_topic:
        return {"ok": False, "error": "Topic required to generate preview card."}
    default_dir = Path.home() / "Documents" / "Aero" / "social_assets"
    target = Path(out_path) if out_path else (default_dir / f"card_{_slug(clean_topic)}_{int(time.time())}.png")
    is_prot, why = is_protected_path(target)
    if is_prot:
        return {"ok": False, "error": f"Refused protected output path: {why}"}
    if dry_run:
        return {"ok": True, "dry_run": True, "path": str(target), "size": 0}
    try:
        import textwrap
        from PIL import Image, ImageDraw, ImageFont
    except Exception as exc:
        return {"ok": False, "error": f"Pillow unavailable: {type(exc).__name__}"}

    w, h = 1200, 630
    img = Image.new("RGB", (w, h), (11, 16, 23))
    draw = ImageDraw.Draw(img)
    # Subtle dark gradient backdrop + accent rail.
    for y in range(h):
        c_r = 11 + int(10 * y / h)
        c_g = 16 + int(18 * y / h)
        c_b = 23 + int(28 * y / h)
        draw.line([(0, y), (w, y)], fill=(c_r, c_g, c_b))
    draw.rectangle([(64, 64), (74, h - 64)], fill=(56, 189, 248))
    draw.rectangle([(0, 0), (w, 8)], fill=(56, 189, 248))

    def _font(sz: int) -> Any:
        for cand in (r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\segoeui.ttf"):
            if Path(cand).is_file():
                try:
                    return ImageFont.truetype(cand, sz)
                except Exception:
                    pass
        return ImageFont.load_default()

    f_tag = _font(22)
    f_title = _font(46)
    f_body = _font(26)
    f_foot = _font(22)
    draw.text((104, 78), "AERO 3.0  ·  PROJECT SHOWCASE DRAFT", fill=(56, 189, 248), font=f_tag)
    y_cur = 136
    for ln in textwrap.wrap(clean_topic, width=30)[:3]:
        draw.text((104, y_cur), ln, fill=(235, 242, 250), font=f_title)
        y_cur += 60
    y_cur += 22
    pts = [scrub_audit_detail(str(p).strip(), max_chars=72) for p in key_points if str(p).strip()][:3]
    for pt in pts:
        draw.ellipse([(106, y_cur + 11), (118, y_cur + 23)], fill=(34, 197, 94))
        draw.text((134, y_cur), pt, fill=(195, 210, 226), font=f_body)
        y_cur += 46
    tags_txt = "  ".join(t if str(t).startswith("#") else f"#{t}" for t in (hashtags or ("#Engineering", "#AI", "#BuildInPublic"))[:5])
    draw.text((104, h - 102), tags_txt[:70], fill=(139, 155, 176), font=f_foot)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        img.save(target, format="PNG")
        return {"ok": True, "path": str(target.resolve()), "size": int(target.stat().st_size), "summary": f"Generated preview card PNG: {target.name}"}
    except Exception as exc:
        return {"ok": False, "error": f"Failed saving PNG card: {type(exc).__name__}"}


def research_linkedin_topics(
    query: str = "engineering AI",
    *,
    lang: str = "en",
    limit: int = 5,
    rss_fetcher: Any = None,
) -> dict[str, Any]:
    """Research LinkedIn post topics via Google News RSS (zero LinkedIn scraping)."""
    from .news import fetch_google_news_rss

    clean_q = scrub_audit_detail(" ".join((query or "").split()).strip(), max_chars=120) or "engineering"
    cap = max(1, min(10, int(limit or 5)))
    fetcher = rss_fetcher or fetch_google_news_rss
    res = fetcher(query=clean_q, lang=lang, limit=cap)
    if not res.get("ok"):
        return {
            "ok": False,
            "query": clean_q,
            "topics": [],
            "error": scrub_audit_detail(str(res.get("error") or "No RSS headlines returned."), max_chars=240),
        }
    items = list(res.get("items") or [])[:cap]
    topics: list[dict[str, str]] = []
    for it in items:
        title = scrub_audit_detail(str(it.get("title") or "").strip(), max_chars=160)
        if not title:
            continue
        topics.append(
            {
                "title": title,
                "source": scrub_audit_detail(str(it.get("source") or "").strip(), max_chars=60),
                "link": str(it.get("link") or "").strip()[:300],
            }
        )
    words = [re.sub(r"[^A-Za-z0-9]", "", w) for w in clean_q.split() if len(w) >= 2]
    tags = [f"#{w.title()}" for w in words[:3] if w]
    for extra in ("#Engineering", "#TechTrends"):
        if extra not in tags:
            tags.append(extra)
    return {
        "ok": bool(topics),
        "query": clean_q,
        "topics": topics,
        "count": len(topics),
        "suggested_hashtags": tags[:5],
        "source_note": "Public Google News RSS only — zero LinkedIn scraping.",
    }


def generate_linkedin_post(
    topic: str,
    *,
    key_points: tuple[str, ...] | list[str] = (),
    hashtags: tuple[str, ...] | list[str] = (),
    asset_paths: tuple[str, ...] | list[str] = (),
    generate_graphic: bool = False,
    image_provider: str = "auto",
    publish_at: str = "",
    drafts_dir: Path | None = None,
    asset_out_dir: Path | None = None,
    ledger_path: Path | None = None,
    memory: Any = None,
    environ: dict[str, str] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Create a LinkedIn post draft with optional image_gen supporting graphic attachment."""
    assets = list(asset_paths or ())
    graphic_info: dict[str, Any] = {}
    if generate_graphic:
        from .image_gen import generate_image

        g = generate_image(
            topic,
            provider=image_provider,
            output_dir=asset_out_dir,
            key_points=key_points,
            hashtags=hashtags,
            dry_run=dry_run,
            environ=environ,
            ledger_path=ledger_path,
        )
        graphic_info = g
        if g.get("ok") and g.get("path") and not dry_run:
            assets.append(str(g["path"]))

    draft = create_social_draft(
        topic,
        platform="linkedin",
        key_points=key_points,
        hashtags=hashtags,
        asset_paths=assets,
        publish_at=publish_at,
        drafts_dir=drafts_dir,
        memory=memory,
        dry_run=dry_run,
    )
    if graphic_info:
        draft["graphic"] = {
            "ok": bool(graphic_info.get("ok")),
            "provider": str(graphic_info.get("provider") or ""),
            "mode": str(graphic_info.get("mode") or ("dry_run" if dry_run else "")),
            "path": str(graphic_info.get("path") or ""),
            "error": str(graphic_info.get("error") or ""),
        }
    return draft


def build_linkedin_api_payload(
    draft_id: str,
    *,
    drafts_dir: Path | None = None,
    environ: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build official LinkedIn Posts API payload (never exposes token, never posts automatically)."""
    base_dir = drafts_dir or DEFAULT_DRAFTS_DIR
    did = "".join(ch for ch in (draft_id or "").strip() if ch.isalnum() or ch in "-_")
    if not did:
        return {"ok": False, "error": "draft_id is required."}
    matches = list(base_dir.glob(f"{did}_*.json")) if base_dir.is_dir() else []
    if not matches:
        return {"ok": False, "error": f"Draft '{did}' not found."}
    try:
        data = json.loads(matches[0].read_text(encoding="utf-8"))
    except Exception as exc:
        return {"ok": False, "error": f"Corrupt draft file: {type(exc).__name__}"}

    env = os.environ if environ is None else environ
    cap = check_linkedin_api_capability(environ=env)
    author_urn = (env.get("LINKEDIN_PERSON_URN") or "").strip()
    commentary = str(data.get("caption") or "").strip()
    payload = {
        "author": author_urn or "urn:li:person:<LINKEDIN_PERSON_URN_REQUIRED>",
        "commentary": commentary,
        "visibility": "PUBLIC",
        "distribution": {"feedDistribution": "MAIN_FEED"},
        "lifecycleState": "PUBLISHED",
    }
    if not cap["api_ready"]:
        return {
            "ok": True,
            "draft_id": did,
            "mode": "manual_handoff",
            "publish_state": "manual_handoff",
            "can_publish_via_api": False,
            "requires_approval": True,
            "missing": cap["missing"],
            "payload_preview": payload,
            "manual_instructions": "Official LinkedIn API env vars missing — copy draft caption/assets and post manually in LinkedIn.",
        }
    return {
        "ok": True,
        "draft_id": did,
        "mode": "official_api_ready",
        "publish_state": str(data.get("publish_state") or "draft"),
        "can_publish_via_api": True,
        "requires_approval": True,
        "missing": [],
        "payload_preview": payload,
        "manual_instructions": "Explicit user approval required before submitting payload to official LinkedIn Posts API.",
    }
