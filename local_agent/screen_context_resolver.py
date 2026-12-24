"""Shared Screen-Aware Context Resolver & Observation Policy for Aero 3.0 (Phase 10).

Provides one reusable, fail-closed context layer across voice, CLI, executor,
and application adapters:
- Reuses existing HWND metadata (`live_capture._inspect_hwnd_meta`),
  UIA/OCR (`screen_find`), sensitivity checks (`visual_target.is_sensitive_window`),
  and host pressure checks (`resources.assess_resource_pressure`).
- Prefers structured UIA controls; uses OCR only when UIA is incomplete and
  never under critical resource pressure.
- Never captures sensitive windows and never persists raw screenshots or
  sensitive text.
- Re-verifies foreground HWND and process identity before mutating actions.
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

from . import resources
from .audit import fence_untrusted_text
from .desktop_action import WindowBinding
from .redaction import redact_text
from .visual_target import is_sensitive_window

_IGNORED_OVERLAY_TITLES = frozenset({"aerooverlay", "aeropointer", "aeronumbers", "aero control bar"})


class OutcomeStatus(str, Enum):
    """Explicit, evidence-backed outcomes distinguishing launch from completion."""

    APP_OPENED = "APP_OPENED"
    URL_OPENED = "URL_OPENED"
    PAGE_LOADED = "PAGE_LOADED"
    TARGET_VERIFIED = "TARGET_VERIFIED"
    SEARCH_RESULTS_VISIBLE = "SEARCH_RESULTS_VISIBLE"
    ITEM_SELECTED = "ITEM_SELECTED"
    PLAYBACK_STARTED = "PLAYBACK_STARTED"
    FILE_OPENED = "FILE_OPENED"
    FILE_SAVED = "FILE_SAVED"
    ACTION_VERIFIED = "ACTION_VERIFIED"
    BLOCKED = "BLOCKED"
    FAILED = "FAILED"
    UNKNOWN = "UNKNOWN"


class ObservationCategory(str, Enum):
    """Routing observation policy deciding whether fresh screen context is required."""

    CONTEXT_FREE = "A_CONTEXT_FREE"
    SCREEN_DEPENDENT = "B_SCREEN_DEPENDENT"
    FOLLOW_UP = "C_FOLLOW_UP"
    EXPLICIT_APP = "D_EXPLICIT_APP"


@dataclass(frozen=True, slots=True)
class ObservationPolicy:
    category: ObservationCategory
    needs_fresh_screen: bool
    explicit_app: str = ""
    reason: str = ""
    allow_ocr: bool = False


@dataclass(frozen=True, slots=True)
class ScreenContextSnapshot:
    """Structured, secret-scrubbed snapshot bound to a single HWND and process."""

    hwnd: int
    process_exe: str
    process_name: str
    window_title: str
    app_identity: str
    capture_target: dict[str, Any]
    uia_available: bool
    ocr_available: bool
    visible_labels: tuple[str, ...]
    visible_controls: tuple[dict[str, Any], ...]
    capture_state: str  # "idle" | "uia_only" | "ocr_fallback" | "blocked_sensitive" | "paused_pressure" | "unavailable" | "cached"
    observed_at_mono: float
    freshness_ms: float
    max_age_ms: float
    sensitive: bool
    pressure_level: str
    recent_verified_actions: tuple[dict[str, Any], ...] = ()
    last_known_app: str = ""
    last_task_context: dict[str, Any] = field(default_factory=dict)
    window_rect: tuple[int, int, int, int] | None = None
    ocr_text: str = ""

    def is_fresh(self, now_mono: float | None = None, *, max_age_ms: float | None = None) -> bool:
        if self.observed_at_mono <= 0:
            return False
        now = time.monotonic() if now_mono is None else float(now_mono)
        limit = self.max_age_ms if max_age_ms is None else float(max_age_ms)
        return (now - self.observed_at_mono) * 1000.0 <= max(0.0, limit)

    def matches_live_window(self, live_hwnd: int, live_process_exe: str = "") -> tuple[bool, str]:
        if self.hwnd <= 0 or int(live_hwnd) != int(self.hwnd):
            return False, "hwnd_changed"
        if self.process_exe and live_process_exe:
            if os.path.normcase(self.process_exe) != os.path.normcase(live_process_exe):
                return False, "process_mismatch"
        return True, "ok"

    def to_window_binding(self, *, monitor_dpi: int = 96, captured_seq: int = 0) -> WindowBinding:
        rect = self.window_rect or (0, 0, 1, 1)
        return WindowBinding(
            hwnd=int(self.hwnd),
            process_exe=self.process_exe or self.process_name,
            title_fingerprint=WindowBinding.title_hash(self.window_title),
            rect_screen=(int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3])),
            monitor_dpi=int(monitor_dpi),
            captured_seq=int(captured_seq),
            captured_at_mono=self.observed_at_mono,
        )

    def to_prompt_summary(self, *, max_chars: int = 900) -> str:
        """Secret-safe, fenced summary suitable for LLM fallback (never includes raw images)."""
        if self.sensitive:
            return f"Active window: [sensitive window redacted] | app={self.app_identity}"
        parts = [
            f"Active window: {redact_text(self.window_title, max_chars=80)} (app={self.app_identity}, proc={self.process_name or 'unknown'})"
        ]
        if self.visible_labels:
            parts.append("Visible controls: " + ", ".join(redact_text(x, max_chars=48) for x in self.visible_labels[:12]))
        if self.ocr_text:
            parts.append(fence_untrusted_text("SCREEN_OCR", redact_text(self.ocr_text, max_chars=600), max_chars=600))
        if self.last_task_context:
            prev_q = redact_text(str(self.last_task_context.get("previous_request") or ""), max_chars=80)
            prev_app = redact_text(str(self.last_task_context.get("active_app") or ""), max_chars=32)
            if prev_q or prev_app:
                parts.append(f"Active task: app={prev_app} prev={prev_q}")
        out = "\n".join(parts)
        return out[:max_chars]

    def to_dict(self) -> dict[str, Any]:
        """Sanitized metadata snapshot (no raw screenshots or sensitive text)."""
        return {
            "hwnd": self.hwnd,
            "process_name": self.process_name,
            "window_title": "[redacted]" if self.sensitive else redact_text(self.window_title, max_chars=120),
            "app_identity": self.app_identity,
            "capture_state": self.capture_state,
            "uia_available": self.uia_available,
            "ocr_available": self.ocr_available,
            "visible_label_count": len(self.visible_labels),
            "freshness_ms": round(self.freshness_ms, 2),
            "max_age_ms": round(self.max_age_ms, 2),
            "sensitive": self.sensitive,
            "pressure_level": self.pressure_level,
            "last_known_app": self.last_known_app,
            "recent_verified_count": len(self.recent_verified_actions),
        }


_APP_ID_RULES: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("spotify", ("spotify.exe",), ("spotify",)),
    ("antigravity", ("antigravity ide.exe", "antigravity.exe"), ("antigravity",)),
    ("vscode", ("code.exe", "code - insiders.exe"), ("visual studio code", "vs code")),
    ("chrome", ("chrome.exe",), ("google chrome",)),
    ("brave", ("brave.exe",), ("brave",)),
    ("firefox", ("firefox.exe",), ("mozilla firefox", "firefox")),
    ("edge", ("msedge.exe",), ("microsoft edge",)),
    ("notepad", ("notepad.exe",), ("notepad",)),
    ("explorer", ("explorer.exe",), ("file explorer", "windows explorer")),
    ("office", ("winword.exe", "excel.exe", "powerpnt.exe"), ("microsoft word", "microsoft excel", "microsoft powerpoint", " - word", " - excel", " - powerpoint")),
)


def identify_app_identity(process_name: str, window_title: str = "") -> str:
    """Map executable basename and window title to a canonical adapter identity."""
    proc = os.path.basename(str(process_name or "")).lower()
    title = str(window_title or "").lower()
    for app_id, procs, title_hints in _APP_ID_RULES:
        if proc in procs:
            return app_id
    for app_id, _procs, title_hints in _APP_ID_RULES:
        if any(h in title for h in title_hints):
            return app_id
    if proc:
        return os.path.splitext(proc)[0]
    return "generic"


_CONTEXT_FREE_RE = re.compile(
    r"^(?:(?:set|change|make)\s+)?volume\b|"
    r"^(?:mute|unmute)(?:\s+volume)?$|"
    r"^(?:set\s+)?brightness\b|"
    r"^(?:lock\s+(?:my\s+|the\s+)?(?:screen|pc|computer|laptop)|sleep\s+(?:pc|computer))$|"
    r"^(?:open|launch|start)\s+(?:the\s+)?(?:calculator|calc|notepad|cmd|terminal|powershell|task\s+manager|paint|settings)$|"
    r"^(?:start|set)\s+(?:a\s+)?(?:timer|alarm)\b|"
    r"^(?:what\s+time\s+is\s+it|what(?:'s|\s+is)\s+today(?:'s)?\s+date|check\s+battery)$",
    re.I,
)

_EXPLICIT_APP_RE = re.compile(
    r"\b(?:on|in|using|via|from|par|pe|me|mein)\s+"
    r"(spotify|youtube(?:\s+music)?|chrome|google\s+chrome|brave|firefox|edge|microsoft\s+edge|"
    r"excel|word|powerpoint|notepad|vs\s*code|vscode|antigravity|file\s+explorer|explorer|vlc)\b",
    re.I,
)

_SCREEN_DEPENDENT_RE = re.compile(
    r"\b(?:click|tap|press|select|choose|pick)\s+(?:that|this|the|first|second|third|fourth|fifth|1st|2nd|3rd|4th|5th)\b|"
    r"\b(?:visible|on\s+(?:the\s+|my\s+)?screen|currently\s+(?:selected|open|playing|viewing)|"
    r"latest\s+(?:response|reply|message)|open\s+(?:the\s+)?(?:document|file|tab)\s+i(?:'m|\s+am)\s+viewing|"
    r"close\s+(?:the\s+)?(?:open|current|this|active)\s+tab|in\s+(?:the\s+)?same\s+app(?:lication)?|"
    r"read\s+(?:the\s+)?(?:screen|latest\s+response|message)|draft\s+(?:a\s+)?reply)\b|"
    r"(?:स्क्रीन\s+पर|अभी\s+खुला|यहाँ\s+दिख|पहला\s+वाला|दूसरा\s+वाला)",
    re.I,
)

_FOLLOW_UP_RE = re.compile(
    r"^(?:(?:no|nahi|now)[,\s]+)*(?:play\s+(?:only\s+)?\S|"
    r"open\s+(?:that|this|it|(?:the\s+)?(?:first|second|third|fourth|fifth|1st|2nd|3rd|4th|5th))(?:[,\s]+(?:this|the|my|in\s+this|in\s+the))?(?:\s+(?:one|file|document|result|option|item|link|tab|playlist|folder|video|movie|track|song)){0,2}|"
    r"select\s+(?:the\s+)?(?:first|second|third|fourth|fifth|1st|2nd|3rd|4th|5th)(?:\s+(?:one|result|option|item|link|playlist|folder|video|file)){0,2}|"
    r"choose\s+(?:the\s+)?(?:first|second|third|fourth|fifth|1st|2nd|3rd|4th|5th)(?:\s+(?:one|result|option|item|link|playlist|folder|video|file)){0,2}|"
    r"do\s+the\s+same|close\s+(?:it|that|this(?:\s+app)?)|"
    r"continue(?:\s+(?:there|the\s+previous\s+task|it|that))?|"
    r"resume(?:\s+(?:it|that|this|the\s+previous\s+task))?|"
    r"use\s+the\s+previous\s+app(?:lication)?|"
    r"(?:isko|ise|isey|yeh|ye)\s+(?:open|close|band|play|chalao|padho)|"
    r"only\s+.+)$",
    re.I,
)


def _normalize_explicit_app(raw: str) -> str:
    low = " ".join((raw or "").lower().split())
    if "spotify" in low:
        return "spotify"
    if "youtube" in low:
        return "youtube"
    if "chrome" in low:
        return "chrome"
    if "brave" in low:
        return "brave"
    if "firefox" in low:
        return "firefox"
    if "edge" in low:
        return "edge"
    if "antigravity" in low:
        return "antigravity"
    if "vs code" in low or "vscode" in low:
        return "vscode"
    if "notepad" in low:
        return "notepad"
    if "explorer" in low:
        return "explorer"
    if low in {"excel", "word", "powerpoint"}:
        return "office"
    if "vlc" in low:
        return "vlc"
    return low


def classify_observation_policy(
    text: str,
    *,
    has_active_task: bool = False,
    has_pending_clarify: bool = False,
) -> ObservationPolicy:
    """Fast (<0.1 ms, zero I/O) classification of whether a command needs screen observation."""
    s = " ".join((text or "").replace("’", "'").split()).strip(" .!?,।;:")
    if not s:
        return ObservationPolicy(ObservationCategory.CONTEXT_FREE, False, reason="empty")

    # Category D: explicit application target overrides defaults and generic fallbacks.
    m_exp = _EXPLICIT_APP_RE.search(s)
    if m_exp:
        app = _normalize_explicit_app(m_exp.group(1))
        need_scr = bool(_SCREEN_DEPENDENT_RE.search(s) or re.search(r"\bplaylist\b", s, re.I))
        return ObservationPolicy(
            ObservationCategory.EXPLICIT_APP,
            needs_fresh_screen=need_scr,
            explicit_app=app,
            reason=f"explicit_app:{app}",
            allow_ocr=need_scr,
        )

    # Category A: unambiguous context-free deterministic commands stay zero-capture fast.
    if _CONTEXT_FREE_RE.match(s):
        return ObservationPolicy(ObservationCategory.CONTEXT_FREE, False, reason="deterministic_context_free")

    # Category B: screen-dependent phrasing always requests a fresh snapshot (UIA-first, OCR fallback).
    if _SCREEN_DEPENDENT_RE.search(s) or re.search(r"\bplaylist\b", s, re.I):
        return ObservationPolicy(
            ObservationCategory.SCREEN_DEPENDENT,
            needs_fresh_screen=True,
            reason="screen_dependent_cue",
            allow_ocr=True,
        )

    # Category C: follow-ups and pronoun references resolve against active context + foreground app.
    if _FOLLOW_UP_RE.match(s) or (has_pending_clarify and len(s.split()) <= 5) or (has_active_task and re.match(r"^(?:now\s+)?play\b", s, re.I)):
        return ObservationPolicy(
            ObservationCategory.FOLLOW_UP,
            needs_fresh_screen=True,
            reason="follow_up_or_active_task",
            allow_ocr=True,
        )

    return ObservationPolicy(ObservationCategory.CONTEXT_FREE, False, reason="default_no_capture")


def _default_foreground_hwnd() -> int:
    if os.name != "nt":
        return 0
    try:
        import ctypes

        return int(ctypes.windll.user32.GetForegroundWindow())
    except Exception:
        return 0


def _default_hwnd_inspector(hwnd: int) -> tuple[bool, str, str, tuple[int, int, int, int] | None, bool]:
    from .live_capture import _inspect_hwnd_meta

    return _inspect_hwnd_meta(hwnd)


def _default_uia_probe(hwnd: int) -> tuple[bool, list[str], list[dict[str, Any]]]:
    """Query foreground UIA controls cleanly via existing screen_find helper."""
    try:
        from .screen_find import get_screen_context, list_numbered_uia_targets

        _title, labels = get_screen_context(max_labels=16, timeout_s=1.0)
        fg_num, items = list_numbered_uia_targets(max_items=24, timeout_s=1.2)
        controls = items if (fg_num == hwnd and items) else []
        if not labels and controls:
            labels = [f"{c.get('label', '')} ({c.get('control_type', '')})" for c in controls[:16] if c.get("label")]
        return bool(labels or controls), labels, controls
    except Exception:
        return False, [], []


def _default_ocr_probe() -> tuple[bool, str]:
    try:
        from .screen_find import read_screen_text

        _title, txt = read_screen_text(max_chars=1800, timeout_s=2.0)
        return bool(txt), str(txt or "")
    except Exception:
        return False, ""


class ScreenContextResolver:
    """Reusable, cached, fail-closed screen context resolver for Windows desktop apps."""

    def __init__(
        self,
        *,
        max_age_ms: float = 2500.0,
        foreground_hwnd_fn: Callable[[], int] | None = None,
        hwnd_inspector_fn: Callable[[int], tuple[bool, str, str, tuple[int, int, int, int] | None, bool]] | None = None,
        uia_probe_fn: Callable[[int], tuple[bool, list[str], list[dict[str, Any]]]] | None = None,
        ocr_probe_fn: Callable[[], tuple[bool, str]] | None = None,
        pressure_fn: Callable[[], dict[str, Any]] | None = None,
        sensitive_fn: Callable[..., bool] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.max_age_ms = max(200.0, float(max_age_ms))
        self._fg_hwnd_fn = foreground_hwnd_fn or _default_foreground_hwnd
        self._hwnd_inspector_fn = hwnd_inspector_fn or _default_hwnd_inspector
        self._uia_probe_fn = uia_probe_fn or _default_uia_probe
        self._ocr_probe_fn = ocr_probe_fn or _default_ocr_probe
        self._pressure_fn = pressure_fn or resources.assess_resource_pressure
        self._sensitive_fn = sensitive_fn or is_sensitive_window
        self._clock = clock
        self._cached: ScreenContextSnapshot | None = None
        self.last_overhead_ms: float = 0.0
        self.resolve_count: int = 0
        self.cache_hits: int = 0

    def invalidate(self) -> None:
        self._cached = None

    def last_snapshot(self) -> ScreenContextSnapshot | None:
        return self._cached

    def _safe_pressure(self) -> str:
        try:
            info = self._pressure_fn()
            return str(info.get("level") or "normal").lower()
        except Exception:
            return "normal"

    def _live_window_meta(self, target_hwnd: int | None = None) -> tuple[int, bool, str, str, tuple[int, int, int, int] | None]:
        hwnd = int(target_hwnd) if target_hwnd is not None else int(self._fg_hwnd_fn() or 0)
        if hwnd <= 0:
            return 0, False, "", "", None
        exists, title, proc, rect_wh, minimized = self._hwnd_inspector_fn(hwnd)
        if not exists or minimized:
            return hwnd, False, str(title or ""), str(proc or ""), None
        if str(title or "").strip().lower() in _IGNORED_OVERLAY_TITLES:
            return hwnd, False, str(title or ""), str(proc or ""), None
        rect_ltrb = None
        if rect_wh is not None and len(rect_wh) == 4:
            l, t, w, h = (int(v) for v in rect_wh)
            if w > 0 and h > 0:
                rect_ltrb = (l, t, l + w, t + h)
        return hwnd, True, str(title or ""), str(proc or ""), rect_ltrb

    def resolve(
        self,
        *,
        hwnd: int | None = None,
        allow_ocr: bool = False,
        force_refresh: bool = False,
        conversation_context: Any = None,
        last_known_app: str = "",
    ) -> ScreenContextSnapshot:
        """Produce a fresh or cached-valid ScreenContextSnapshot bound to the live HWND."""
        t0 = time.perf_counter()
        self.resolve_count += 1
        now = self._clock()
        live_hwnd, valid, title, proc_raw, rect_ltrb = self._live_window_meta(hwnd)
        proc_name = os.path.basename(proc_raw).lower() if proc_raw else ""
        proc_exe = proc_raw if ("\\" in proc_raw or "/" in proc_raw) else proc_name
        app_id = identify_app_identity(proc_name, title)
        recent_acts: tuple[dict[str, Any], ...] = ()
        task_ctx: dict[str, Any] = {}
        eff_last_app = last_known_app
        if conversation_context is not None:
            if not eff_last_app:
                eff_last_app = str(getattr(conversation_context, "last_app", "") or "")
            raw_acts = getattr(conversation_context, "recent_verified_actions", ()) or ()
            recent_acts = tuple(dict(x) for x in list(raw_acts)[-8:] if isinstance(x, dict))
            get_task = getattr(conversation_context, "get_active_task", None)
            at = get_task(now=now) if callable(get_task) else getattr(conversation_context, "active_task", None)
            if at is not None and hasattr(at, "to_dict"):
                task_ctx = at.to_dict()

        if not valid or live_hwnd <= 0:
            snap = ScreenContextSnapshot(
                hwnd=live_hwnd,
                process_exe="",
                process_name="",
                window_title="",
                app_identity="none",
                capture_target={},
                uia_available=False,
                ocr_available=False,
                visible_labels=(),
                visible_controls=(),
                capture_state="unavailable",
                observed_at_mono=now,
                freshness_ms=0.0,
                max_age_ms=self.max_age_ms,
                sensitive=False,
                pressure_level=self._safe_pressure(),
                recent_verified_actions=recent_acts,
                last_known_app=eff_last_app,
                last_task_context=task_ctx,
            )
            self._cached = snap
            self.last_overhead_ms = (time.perf_counter() - t0) * 1000.0
            return snap

        # Mandatory fail-closed privacy boundary: NEVER probe UIA/OCR or capture sensitive windows!
        if bool(self._sensitive_fn(title, process_name=proc_name)):
            snap = ScreenContextSnapshot(
                hwnd=live_hwnd,
                process_exe=proc_exe,
                process_name=proc_name,
                window_title="[sensitive window redacted]",
                app_identity=app_id,
                capture_target={"kind": "window", "hwnd": live_hwnd, "blocked": True},
                uia_available=False,
                ocr_available=False,
                visible_labels=(),
                visible_controls=(),
                capture_state="blocked_sensitive",
                observed_at_mono=now,
                freshness_ms=0.0,
                max_age_ms=self.max_age_ms,
                sensitive=True,
                pressure_level=self._safe_pressure(),
                recent_verified_actions=recent_acts,
                last_known_app=eff_last_app,
                last_task_context=task_ctx,
                window_rect=rect_ltrb,
            )
            self._cached = snap
            self.last_overhead_ms = (time.perf_counter() - t0) * 1000.0
            return snap

        # Reuse cached snapshot only if fresh, same HWND, same process, and OCR requirement satisfied.
        if not force_refresh and self._cached is not None:
            c = self._cached
            same_ok, _why = c.matches_live_window(live_hwnd, proc_exe)
            ocr_ok = (not allow_ocr) or c.ocr_available or bool(c.visible_labels)
            if (
                same_ok
                and not c.sensitive
                and c.window_title == title
                and c.capture_state in {"uia_only", "ocr_fallback", "cached"}
                and c.is_fresh(now)
                and ocr_ok
            ):
                self.cache_hits += 1
                age_ms = (now - c.observed_at_mono) * 1000.0
                snap = ScreenContextSnapshot(
                    hwnd=c.hwnd,
                    process_exe=c.process_exe,
                    process_name=c.process_name,
                    window_title=c.window_title,
                    app_identity=c.app_identity,
                    capture_target=dict(c.capture_target),
                    uia_available=c.uia_available,
                    ocr_available=c.ocr_available,
                    visible_labels=c.visible_labels,
                    visible_controls=c.visible_controls,
                    capture_state="cached",
                    observed_at_mono=c.observed_at_mono,
                    freshness_ms=age_ms,
                    max_age_ms=self.max_age_ms,
                    sensitive=False,
                    pressure_level=c.pressure_level,
                    recent_verified_actions=recent_acts,
                    last_known_app=eff_last_app,
                    last_task_context=task_ctx,
                    window_rect=rect_ltrb or c.window_rect,
                    ocr_text=c.ocr_text,
                )
                self.last_overhead_ms = (time.perf_counter() - t0) * 1000.0
                return snap

        pressure_lvl = self._safe_pressure()
        uia_ok, labels, controls = False, [], []
        if pressure_lvl != "critical":
            try:
                uia_ok, raw_labels, raw_controls = self._uia_probe_fn(live_hwnd)
                labels = [redact_text(str(x), max_chars=80) for x in (raw_labels or [])[:24]]
                controls = [dict(c) for c in (raw_controls or [])[:24] if isinstance(c, dict)]
            except Exception:
                uia_ok, labels, controls = False, [], []

        ocr_ok = False
        ocr_text = ""
        capture_state = "uia_only" if uia_ok else "unavailable"
        if pressure_lvl == "critical":
            capture_state = "paused_pressure"
        elif allow_ocr and (not uia_ok or len(labels) < 2):
            try:
                ocr_ok, raw_ocr = self._ocr_probe_fn()
                if ocr_ok and raw_ocr:
                    # Re-check sensitivity on extracted OCR text before keeping in transient snapshot.
                    if bool(self._sensitive_fn(raw_ocr[:400], process_name=proc_name)):
                        snap = ScreenContextSnapshot(
                            hwnd=live_hwnd,
                            process_exe=proc_exe,
                            process_name=proc_name,
                            window_title="[sensitive window redacted]",
                            app_identity=app_id,
                            capture_target={"kind": "window", "hwnd": live_hwnd, "blocked": True},
                            uia_available=False,
                            ocr_available=False,
                            visible_labels=(),
                            visible_controls=(),
                            capture_state="blocked_sensitive",
                            observed_at_mono=now,
                            freshness_ms=0.0,
                            max_age_ms=self.max_age_ms,
                            sensitive=True,
                            pressure_level=pressure_lvl,
                            recent_verified_actions=recent_acts,
                            last_known_app=eff_last_app,
                            last_task_context=task_ctx,
                            window_rect=rect_ltrb,
                        )
                        self._cached = snap
                        self.last_overhead_ms = (time.perf_counter() - t0) * 1000.0
                        return snap
                    ocr_text = redact_text(raw_ocr, max_chars=1800)
                    capture_state = "ocr_fallback"
            except Exception:
                ocr_ok = False

        snap = ScreenContextSnapshot(
            hwnd=live_hwnd,
            process_exe=proc_exe,
            process_name=proc_name,
            window_title=title,
            app_identity=app_id,
            capture_target={"kind": "window", "hwnd": live_hwnd, "app_identity": app_id},
            uia_available=uia_ok,
            ocr_available=ocr_ok,
            visible_labels=tuple(labels),
            visible_controls=tuple(controls),
            capture_state=capture_state,
            observed_at_mono=now,
            freshness_ms=0.0,
            max_age_ms=self.max_age_ms,
            sensitive=False,
            pressure_level=pressure_lvl,
            recent_verified_actions=recent_acts,
            last_known_app=eff_last_app,
            last_task_context=task_ctx,
            window_rect=rect_ltrb,
            ocr_text=ocr_text,
        )
        self._cached = snap
        self.last_overhead_ms = (time.perf_counter() - t0) * 1000.0
        return snap

    def verify_binding_before_act(
        self,
        snapshot: ScreenContextSnapshot,
        *,
        max_age_ms: float | None = None,
    ) -> tuple[bool, str]:
        """Re-verify freshness, non-sensitivity, and live foreground HWND/process before acting."""
        now = self._clock()
        if snapshot.sensitive:
            return False, "sensitive_window"
        if not snapshot.is_fresh(now, max_age_ms=max_age_ms):
            return False, "stale_snapshot"
        live_hwnd, valid, live_title, live_proc, _rect = self._live_window_meta(None)
        if not valid:
            return False, "no_live_foreground_window"
        live_proc_name = os.path.basename(live_proc).lower() if live_proc else ""
        if bool(self._sensitive_fn(live_title, process_name=live_proc_name)):
            return False, "live_window_sensitive"
        return snapshot.matches_live_window(live_hwnd, live_proc)
