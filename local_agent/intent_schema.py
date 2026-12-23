"""Canonical intent schema & single source-of-truth registry for Aero routing.

Design invariants:
- `ask_user` and `none` are strictly control metadata (`ClarificationRequest`),
  NEVER executable intents and NEVER present in `INTENT_SPECS`.
- All four legacy registries (executor kinds, LLM tools, planner actions,
  skill aliases) derive from `INTENT_SPECS`.
- Original user transcript is always preserved alongside normalized text.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .models import Intent

PERMISSION_LEVELS = frozenset({
    "readonly",
    "reversible_local",
    "sensitive",
    "external_confirmed",
    "blocked",
})

EXECUTION_MODES = frozenset({"direct", "mission", "dry_run", "control"})


@dataclass(frozen=True)
class IntentSpec:
    """Single canonical definition for one executable Aero intent kind."""

    canonical_id: str          # e.g. "media.control"
    legacy_kind: str           # e.g. "local_media_control"
    permission_level: str = "readonly"
    verifier: str = "result_ok"
    allow_in_llm: bool = True
    allow_in_planner: bool = True
    readonly_pre_clarify: bool = False
    description: str = ""


@dataclass(frozen=True)
class ClarificationRequest:
    """Non-executable control metadata requesting one missing detail from the user."""

    question: str
    slot: str = "detail"
    original_task: str = ""
    mission_id: str = ""
    expires_in_s: float = 30.0
    context_snapshot: dict[str, Any] = field(default_factory=dict)

    def to_legacy_intent(self, raw_text: str = "") -> Intent:
        return Intent(
            "ask_user",
            target=self.question[:240],
            args={
                "slot": self.slot or "detail",
                "original_text": self.original_task or raw_text,
                **({"mission_id": self.mission_id} if self.mission_id else {}),
            },
            raw_text=raw_text or self.original_task,
        )


@dataclass(frozen=True)
class CanonicalRoute:
    """Validated canonical routing contract emitted before execution."""

    intent: str
    action: str
    target_application: str = ""
    target_entity: str = ""
    original_user_text: str = ""
    normalized_text: str = ""
    language: str = "en"
    extracted_parameters: dict[str, Any] = field(default_factory=dict)
    conversation_context: dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.0
    requires_clarification: bool = False
    permission_level: str = "readonly"
    execution_mode: str = "direct"
    routing_reason: str = ""
    candidate_intents: tuple[dict[str, Any], ...] = ()
    confirm: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "intent": self.intent,
            "action": self.action,
            "target_application": self.target_application,
            "target_entity": self.target_entity,
            "original_user_text": self.original_user_text,
            "normalized_text": self.normalized_text,
            "language": self.language,
            "extracted_parameters": dict(self.extracted_parameters),
            "conversation_context": dict(self.conversation_context),
            "confidence": round(float(self.confidence), 3),
            "requires_clarification": bool(self.requires_clarification),
            "permission_level": self.permission_level,
            "execution_mode": self.execution_mode,
            "routing_reason": self.routing_reason,
            "candidate_intents": list(self.candidate_intents),
            "confirm": bool(self.confirm),
        }

    def to_legacy_intent(self) -> Intent:
        spec = INTENT_BY_CANONICAL.get(self.intent) or INTENT_BY_LEGACY.get(self.intent)
        kind = spec.legacy_kind if spec else self.intent
        return Intent(
            kind,
            target=self.target_entity,
            args=dict(self.extracted_parameters),
            confirm=self.confirm,
            raw_text=self.original_user_text or self.normalized_text,
        )


@dataclass(frozen=True)
class RoutingEnvelope:
    """Complete output of one unified router pass (executable steps + control metadata)."""

    routes: tuple[CanonicalRoute, ...] = ()
    clarification: ClarificationRequest | None = None
    rejected: tuple[str, ...] = ()
    original_user_text: str = ""
    normalized_text: str = ""
    language: str = "en"
    routing_reason: str = ""
    candidate_intents: tuple[dict[str, Any], ...] = ()
    llm_unavailable: bool = False
    llm_error: str = ""

    def to_legacy_intents(self) -> list[Intent]:
        out = [r.to_legacy_intent() for r in self.routes]
        if self.clarification is not None and not out:
            out.append(self.clarification.to_legacy_intent(raw_text=self.original_user_text))
        elif self.clarification is not None and out:
            out.append(self.clarification.to_legacy_intent(raw_text=self.original_user_text))
        return out

    def to_debug_dict(self) -> dict[str, Any]:
        primary = self.routes[0] if self.routes else None
        return {
            "original_transcript": self.original_user_text,
            "normalized_transcript": self.normalized_text,
            "language": self.language,
            "candidate_intents": list(self.candidate_intents),
            "selected_intent": primary.intent if primary else ("clarification" if self.clarification else "none"),
            "selected_action": primary.action if primary else ("ask_user" if self.clarification else ""),
            "selected_target_application": primary.target_application if primary else "",
            "selected_target_entity": primary.target_entity if primary else "",
            "routing_reason": self.routing_reason or (primary.routing_reason if primary else ""),
            "confidence": round(primary.confidence, 3) if primary else 0.0,
            "requires_clarification": self.clarification is not None,
            "clarification": (
                {
                    "question": self.clarification.question,
                    "slot": self.clarification.slot,
                    "original_task": self.clarification.original_task,
                }
                if self.clarification is not None
                else None
            ),
            "rejected_intents": list(self.rejected),
            "steps": [r.to_dict() for r in self.routes],
            "llm_unavailable": self.llm_unavailable,
            "llm_error": self.llm_error,
        }


# Single source of truth for all 49 executable Aero intent kinds.
INTENT_SPECS: tuple[IntentSpec, ...] = (
    IntentSpec("control.wait", "wait_ms", "readonly", "result_ok", False, True, False, "Pause briefly between chained steps"),
    IntentSpec("app.open", "open_app", "reversible_local", "result_ok", True, True, False, "Launch a local desktop app"),
    IntentSpec("app.close", "close_app", "reversible_local", "result_ok", True, True, False, "Close a running desktop app"),
    IntentSpec("app.focus", "focus_app", "readonly", "result_ok", True, True, False, "Focus/switch to a running window"),
    IntentSpec("file.open_folder", "open_folder", "readonly", "result_ok", True, True, False, "Open a local folder in Explorer"),
    IntentSpec("media.play_file", "play_media", "reversible_local", "result_ok", True, True, False, "Play a verified local media file"),
    IntentSpec("browser.open_url", "open_url", "reversible_local", "browser_url", True, True, False, "Open an explicit URL or website"),
    IntentSpec("browser.search", "site_search", "reversible_local", "browser_url", True, True, False, "Search a specific website when requested"),
    IntentSpec("input.hotkey", "hotkey", "reversible_local", "result_ok", True, True, False, "Press a safe keyboard shortcut"),
    IntentSpec("input.type_text", "type_text", "reversible_local", "result_ok", True, True, False, "Type literal dictated text"),
    IntentSpec("input.fill_field", "fill_field", "reversible_local", "result_ok", True, True, False, "Fill a non-secret UI field"),
    IntentSpec("input.scroll", "scroll", "readonly", "result_ok", True, True, False, "Scroll active window up or down"),
    IntentSpec("input.click", "click", "reversible_local", "result_ok", False, False, False, "Click at current cursor"),
    IntentSpec("input.click_target", "click_target", "reversible_local", "result_ok", True, True, False, "Click a visible UIA/OCR target"),
    IntentSpec("input.move", "move", "readonly", "result_ok", False, False, False, "Move mouse pointer"),
    IntentSpec("system.volume", "volume", "reversible_local", "result_ok", True, True, False, "Adjust or mute system volume"),
    IntentSpec("media.control", "local_media_control", "reversible_local", "result_ok", True, True, False, "Control a verified local media player (VLC/WMP/mpv)"),
    IntentSpec("media.key", "media_key", "reversible_local", "result_ok", True, True, False, "Send generic OS media key (unverified playback)"),
    IntentSpec("media.resume", "resume_media", "reversible_local", "result_ok", True, True, False, "Resume last watched video/movie from history"),
    IntentSpec("system.brightness", "brightness", "reversible_local", "result_ok", True, True, False, "Adjust screen brightness"),
    IntentSpec("contact.add", "add_contact", "reversible_local", "result_ok", False, False, False, "Save a local WhatsApp/email contact"),
    IntentSpec("comm.send_message", "send_message", "external_confirmed", "result_ok", True, True, False, "Draft WhatsApp/email message (confirm before send)"),
    IntentSpec("comm.email_draft", "email_draft", "external_confirmed", "result_ok", True, True, False, "Draft Gmail/mailto email (manual send only)"),
    IntentSpec("control.session", "control", "sensitive", "result_ok", False, False, False, "Wake/sleep/exit/lock/TTS/shutdown control"),
    IntentSpec("vision.task", "vision_task", "sensitive", "result_ok", False, False, False, "Visual desktop task"),
    IntentSpec("system.info", "system_info", "readonly", "result_ok", True, True, True, "Read local time, date, or battery"),
    IntentSpec("answer.direct", "answer", "readonly", "result_ok", True, True, True, "Direct spoken/text reply"),
    IntentSpec("screen.qa", "screen_qa", "readonly", "result_ok", True, True, True, "Read/explain screen or draft contextual reply"),
    IntentSpec("clipboard.ai", "clipboard_ai", "reversible_local", "result_ok", True, True, False, "Summarize/translate/fix clipboard text"),
    IntentSpec("file.find", "find_file", "readonly", "result_ok", True, True, True, "Find/open latest local download/screenshot/file"),
    IntentSpec("file.ops", "file_ops", "reversible_local", "result_ok", True, True, False, "Safe local file operations"),
    IntentSpec("config.brain", "brain_config", "sensitive", "result_ok", False, False, False, "Switch AI provider/model (no secret emission)"),
    IntentSpec("config.mic", "mic_config", "reversible_local", "result_ok", False, False, False, "Inspect or switch microphone input"),
    IntentSpec("memory.op", "memory", "reversible_local", "result_ok", True, True, False, "Get/set local SQLite memory fact"),
    IntentSpec("mission.goal", "goal_task", "sensitive", "result_ok", True, True, False, "Run closed-loop multi-turn UI goal"),
    IntentSpec("mission.op", "mission_op", "reversible_local", "result_ok", True, True, False, "Start/status/pause/resume/cancel mission"),
    IntentSpec("schedule.op", "schedule", "reversible_local", "result_ok", True, True, False, "Set/list timers, reminders, or schedules"),
    IntentSpec("calendar.op", "calendar_op", "reversible_local", "result_ok", True, True, False, "List/add/check conflicts on local calendar"),
    IntentSpec("mcp.call", "mcp_call", "sensitive", "result_ok", True, True, False, "Invoke an allowlisted external MCP tool"),
    IntentSpec("news.fetch", "news", "readonly", "result_ok", True, True, False, "Fetch live headlines via Google News RSS"),
    IntentSpec("ui.numbers", "ui_numbers", "readonly", "result_ok", False, False, False, "Numbered overlay click helper"),
    IntentSpec("office.ops", "office_ops", "reversible_local", "file_exists", True, True, False, "Create/read/summarize local Office/PDF files"),
    IntentSpec("learn.op", "learn", "reversible_local", "result_ok", False, False, False, "Propose/review safe user corrections & feedback"),
    IntentSpec("job.search", "job_search", "readonly", "job_shortlist", True, True, False, "Search jobs on LinkedIn/Naukri/Indeed & shortlist"),
    IntentSpec("job.prefill", "job_prefill", "external_confirmed", "application_state", True, True, False, "Prefill single job form (never auto-submit)"),
    IntentSpec("job.workflow", "job_workflow", "reversible_local", "job_shortlist", True, True, False, "Filter/select/draft cover letter for job shortlist"),
    IntentSpec("dev.project", "dev_project", "readonly", "result_ok", True, True, False, "Inspect/open registered coding project"),
    IntentSpec("dev.status", "dev_status", "readonly", "result_ok", True, True, True, "Read-only Git status/diff/commit summary"),
    IntentSpec("dev.open_error", "dev_open_error", "readonly", "result_ok", True, True, False, "Open file/line referenced by an error"),
    IntentSpec("ide.activity_inspect", "ide_inspect", "readonly", "result_ok", True, False, True, "Read-only inspection of Antigravity IDE activity, latest agent message, or terminal output"),
    IntentSpec("ide.relay", "ide_relay", "reversible_local", "result_ok", True, True, False, "Read latest Antigravity IDE output, draft contextual reply, and send only when explicitly requested"),
    IntentSpec("app.action", "app_action", "reversible_local", "result_ok", True, True, False, "Context-aware action executed through app adapter & closed-loop verifier"),
    IntentSpec("screen.capture_local", "take_screenshot", "reversible_local", "file_exists", True, True, True, "Capture current non-sensitive screen and save locally (no send/upload)"),
    IntentSpec("screen.share_to_ai", "screenshot_to_ai", "external_confirmed", "result_ok", True, False, False, "Capture non-sensitive screen to clipboard and focus ChatGPT/Gemini/Claude tab for manual paste & send (confirm required)"),
)

INTENT_BY_CANONICAL: dict[str, IntentSpec] = {s.canonical_id: s for s in INTENT_SPECS}
INTENT_BY_LEGACY: dict[str, IntentSpec] = {s.legacy_kind: s for s in INTENT_SPECS}

# Derived sets replacing disconnected hardcoded frozensets.
EXECUTABLE_LEGACY_KINDS: frozenset[str] = frozenset(s.legacy_kind for s in INTENT_SPECS)
READONLY_PRE_CLARIFY_KINDS: frozenset[str] = frozenset(s.legacy_kind for s in INTENT_SPECS if s.readonly_pre_clarify)
LLM_EXTRA_ALIASES: frozenset[str] = frozenset({"youtube_search", "google_search", "lock", "ask_user", "none"})
ALLOWED_LLM_TOOLS: frozenset[str] = frozenset(
    s.legacy_kind for s in INTENT_SPECS if s.allow_in_llm
) | LLM_EXTRA_ALIASES
PLANNER_ALLOWED_ACTIONS: frozenset[str] = frozenset(s.legacy_kind for s in INTENT_SPECS if s.allow_in_planner)

# Maps canonical IDs to skill_registry prefixes for discoverability/debug reports.
SKILL_DOMAIN_MAP: dict[str, str] = {
    "job.search": "jobs.search",
    "job.prefill": "jobs.prefill_assist",
    "job.workflow": "jobs.suitability",
    "media.control": "desktop.local_player_control",
    "media.play_file": "desktop.media_play",
    "media.resume": "desktop.media_resume",
    "screen.qa": "screen.read_message",
    "comm.email_draft": "email.draft",
    "comm.send_message": "desktop.send_message",
    "office.ops": "office.read_doc",
    "news.fetch": "research.headlines",
    "calendar.op": "calendar.list",
    "dev.status": "git.inspect",
    "ide.activity_inspect": "ide.activity_inspect",
    "ide.relay": "ide.type_and_send",
    "mission.op": "mission.engine",
}


def canonical_from_intent(
    intent: Intent,
    *,
    original_user_text: str = "",
    normalized_text: str = "",
    language: str = "en",
    routing_reason: str = "",
    confidence: float = 0.8,
    conversation_context: dict[str, Any] | None = None,
    candidate_intents: tuple[dict[str, Any], ...] = (),
    execution_mode: str = "direct",
) -> CanonicalRoute:
    """Upgrade a legacy Intent into a validated CanonicalRoute."""
    spec = INTENT_BY_LEGACY.get((intent.kind or "").strip().lower())
    canonical_id = spec.canonical_id if spec else (intent.kind or "").strip().lower()
    perm = spec.permission_level if spec else "blocked"
    target_app = ""
    args = dict(intent.args or {})
    if canonical_id == "media.control":
        target_app = str(args.get("player") or "")
    elif canonical_id in {"app.open", "app.close", "app.focus"}:
        target_app = str(intent.target or "")
    elif canonical_id == "job.search":
        plats = args.get("platforms") or []
        target_app = ",".join(str(p) for p in plats) if isinstance(plats, list) else str(plats)
    elif canonical_id == "browser.search":
        target_app = str(args.get("site") or intent.target or "")
    elif canonical_id == "comm.send_message":
        target_app = str(args.get("channel") or "whatsapp")
    elif canonical_id == "comm.email_draft":
        target_app = str(args.get("mode") or "mailto")
    elif canonical_id == "browser.open_url":
        target_app = str(args.get("browser") or "")
    elif canonical_id == "ide.relay":
        target_app = str(args.get("app") or "antigravity")
    elif canonical_id == "app.action":
        target_app = str(args.get("app") or "")
    elif canonical_id == "mission.op":
        execution_mode = "mission"
    elif canonical_id == "control.session":
        execution_mode = "control"

    action = canonical_id.split(".")[-1]
    if canonical_id in {"media.control", "media.key", "screen.qa", "clipboard.ai", "mission.op", "job.workflow", "calendar.op", "control.session", "system.volume", "system.brightness", "system.info", "office.ops", "file.ops", "schedule.op", "memory.op", "learn.op", "brain_config", "mic_config"}:
        action = str(args.get("op") or intent.target or action)
    return CanonicalRoute(
        intent=canonical_id,
        action=action,
        target_application=target_app,
        target_entity=str(intent.target or ""),
        original_user_text=original_user_text or intent.raw_text,
        normalized_text=normalized_text,
        language=language,
        extracted_parameters=args,
        conversation_context=dict(conversation_context or {}),
        confidence=confidence,
        requires_clarification=False,
        permission_level=perm,
        execution_mode=execution_mode,
        routing_reason=routing_reason,
        candidate_intents=candidate_intents,
        confirm=bool(intent.confirm),
    )
