"""Unified Aero Desktop MCP Server (MCP 1.x, stdio transport).

Exposes the 13 canonical `aero.*` tools, paginated resources, reusable prompts,
progress notifications, cancellation cleanup, strict JSON-Schema validation
(`additionalProperties: false`), and real JSON-RPC error codes (-32001..-32006)
backed by `DesktopAction`, `CentralPolicyEngine`, `KillSwitch`, `acting.lock`,
`LiveVision`, and `verification_engine`.

Security invariants:
- External MCP callers can NEVER self-approve or call `mint_approval_token()`.
- KillSwitch (Esc x2) is NEVER cleared by MCP calls.
- Sensitive windows (title + process exe) are blocked BEFORE and AFTER capture.
- Stale coordinates/window bindings are rejected (-32005).
- Uncertain side-effecting timeouts return -32006 and are never auto-retried.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

import anyio
import jsonschema
import mcp.types as types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
from mcp.shared.exceptions import McpError

from aero_core.safety import acting as _acting_lock
from aero_core.safety.killswitch import KillSwitch

from . import desktop_state, live_capture, live_vision, live_watcher, resources
from .audit import fence_untrusted_text
from .desktop_action import (
    DesktopAction,
    DesktopTarget,
    RiskLevel,
    TargetKind,
    WindowBinding,
    canonical_action_sha256,
    norm_to_virtual_screen_px,
    validate_target_freshness,
)
from .policy_engine import CentralPolicyEngine
from .redaction import redact_obj, redact_text
from .visual_target import is_sensitive_window

SERVER_NAME = "aero-desktop"
SERVER_VERSION = "1.0.0"

# Explicit JSON-RPC error codes required by Aero 3.0 Phase 2 spec.
ERR_POLICY_BLOCKED = -32001
ERR_APPROVAL_REQUIRED = -32002
ERR_KILLSWITCH_ACTIVE = -32003
ERR_SENSITIVE_WINDOW = -32004
ERR_STALE_TARGET = -32005
ERR_UNKNOWN_TIMEOUT = -32006

DEFAULT_PAGE_SIZE = 5
_RISK_VALUES = [r.value for r in RiskLevel]
_ACT_VERBS = [
    "click", "double_click", "right_click", "type", "fill",
    "hotkey", "scroll", "focus", "open_app", "close_app",
]


def _err(code: int, message: str) -> McpError:
    return McpError(types.ErrorData(code=int(code), message=redact_text(message, max_chars=400)))


def _slice_page(items: list[Any], cursor: str | None, page_size: int = DEFAULT_PAGE_SIZE) -> tuple[list[Any], str | None]:
    start = 0
    if cursor is not None and str(cursor).strip() != "":
        try:
            start = int(str(cursor).strip())
        except ValueError as exc:
            raise _err(types.INVALID_PARAMS, f"Invalid pagination cursor: {cursor!r}") from exc
        if start < 0:
            raise _err(types.INVALID_PARAMS, "Pagination cursor must be non-negative.")
    size = max(1, min(50, int(page_size)))
    page = items[start : start + size]
    nxt = str(start + size) if (start + size) < len(items) else None
    return page, nxt


def _monitor_dpi_for_hwnd(hwnd: int) -> int:
    """Resolve actual per-monitor DPI via Win32 shcore (falls back safely to 96)."""
    if not hwnd:
        return 96
    try:
        import ctypes

        user32 = ctypes.windll.user32
        shcore = ctypes.windll.shcore
        hmon = user32.MonitorFromWindow(int(hwnd), 2)
        if not hmon:
            return 96
        dx = ctypes.c_uint(96)
        dy = ctypes.c_uint(96)
        hr = shcore.GetDpiForMonitor(hmon, 0, ctypes.byref(dx), ctypes.byref(dy))
        if hr == 0 and 48 <= int(dx.value) <= 480:
            return int(dx.value)
    except Exception:
        pass
    return 96


def _desktop_action_to_intent(action: DesktopAction):
    """Translate a validated DesktopAction into an executable local_agent Intent."""
    from .models import Intent

    p = dict(action.params or {})
    verb = action.verb
    if verb in {"click", "double_click", "right_click"}:
        button = "right" if verb == "right_click" else str(p.get("button") or "left")
        count = 2 if verb == "double_click" else max(1, min(3, int(p.get("count", 1))))
        tgt_label = ""
        if action.target is not None:
            if action.target.uia_selector:
                tgt_label = str(action.target.uia_selector.get("name") or action.target.uia_selector.get("automation_id") or "")
            elif action.target.ocr_query:
                tgt_label = action.target.ocr_query
            elif action.target.norm_xy is not None:
                px, py = norm_to_virtual_screen_px(action.target.norm_xy, action.target.binding.rect_screen)
                return Intent("click_xy", target=f"{px},{py}", args={"x": px, "y": py, "button": button, "count": count}, raw_text=f"{verb} ({px},{py})")
        tgt_label = tgt_label or str(p.get("query") or p.get("label") or "")
        if not tgt_label:
            raise ValueError(f"Action '{verb}' requires a target selector, query, or norm_xy.")
        return Intent("click_target", target=tgt_label, args={"button": button, "count": count}, raw_text=f"{verb} {tgt_label}")
    if verb == "fill":
        fld = str(p.get("field") or (action.target.uia_selector.get("name") if action.target and action.target.uia_selector else "") or "")
        if not fld:
            raise ValueError("Action 'fill' requires params.field or target.uia_selector.name.")
        return Intent("fill_field", target=fld, args={"text": str(p.get("text") or "")}, raw_text=f"fill {fld}")
    if verb == "type":
        return Intent("type_text", target=str(p.get("text") or ""), args={"text": str(p.get("text") or "")}, raw_text="type_text")
    if verb == "hotkey":
        combo = str(p.get("combo") or "").strip().lower()
        if not combo:
            raise ValueError("Action 'hotkey' requires params.combo.")
        return Intent("hotkey", target=combo, raw_text=f"hotkey {combo}")
    if verb == "scroll":
        direction = str(p.get("direction") or "down").strip().lower()
        amount = max(1, min(15, int(p.get("amount", 4))))
        dy = amount if direction == "up" else (-amount if direction == "down" else 0)
        return Intent("scroll", target=direction, args={"dy": dy, "amount": amount}, raw_text=f"scroll {direction}")
    if verb in {"open_app", "focus_app", "focus", "close_app"}:
        name = str(p.get("name") or p.get("app") or "").strip()
        if not name:
            raise ValueError(f"Action '{verb}' requires params.name.")
        kind = "open_app" if verb == "open_app" else ("close_app" if verb == "close_app" else "focus_app")
        return Intent(kind, target=name, raw_text=f"{kind} {name}")
    raise ValueError(f"Unsupported DesktopAction verb: {verb}")


def attach_live_executor(rt: DesktopRuntime, executor: Any | None = None) -> DesktopRuntime:
    """Attach WindowsExecutor (sharing the runtime KillSwitch) so aero.desktop.act works safely live."""
    from .executor import WindowsExecutor, _GOAL_IRREVERSIBLE_RE, _PASSWORD_FIELD_RE

    ex_holder: dict[str, Any] = {"ex": executor}

    def _get_ex():
        if ex_holder["ex"] is None:
            ex_holder["ex"] = WindowsExecutor(overlay=None, killswitch=rt.policy.killswitch)
        return ex_holder["ex"]

    def _run_action(action: DesktopAction) -> dict[str, Any]:
        intent = _desktop_action_to_intent(action)
        # Defense-in-depth: refuse password fields and unapproved irreversible clicks directly in adapter.
        if intent.kind == "fill_field" and _PASSWORD_FIELD_RE.search(intent.target or ""):
            return {"status": "blocked_policy", "held_inputs_released": True, "verification": {"verified": False, "reason": "password_field_blocked"}}
        if intent.kind == "click_target" and action.risk_level in {RiskLevel.READONLY, RiskLevel.REVERSIBLE_LOCAL}:
            if _GOAL_IRREVERSIBLE_RE.search(intent.target or ""):
                return {"status": "approval_required", "held_inputs_released": True, "verification": {"verified": False, "reason": "irreversible_label"}}
        ex = _get_ex()
        with contextlib.redirect_stdout(sys.stderr):
            if intent.kind == "click_xy":
                res = ex._click_at(int(intent.args["x"]), int(intent.args["y"]), str(intent.args["button"]), int(intent.args["count"]))
            else:
                res = ex.run_one(intent)
        return {
            "status": "ok" if res.ok else "failed",
            "held_inputs_released": True,
            "verification": {"verified": bool(getattr(res, "verified", False)), "message": redact_text(str(res.message or ""), rt.extra_secrets, max_chars=240)},
        }

    rt.execute_action_fn = _run_action
    return rt


@dataclass
class DesktopRuntime:
    """Injectable runtime dependencies for production and isolated tests."""

    policy: CentralPolicyEngine = field(default_factory=CentralPolicyEngine)
    session_id: str = field(default_factory=lambda: f"mcp_{uuid.uuid4().hex[:10]}")
    paused: bool = False
    pause_reason: str = ""
    active_mission_id: str = ""
    capture_state: str = "off"
    extra_secrets: tuple[str, ...] = ()
    # Optional injected hooks (default to real safe local helpers).
    foreground_fn: Callable[[], dict[str, Any]] | None = None
    windows_fn: Callable[[], list[dict[str, Any]]] | None = None
    uia_fn: Callable[[int], list[str]] | None = None
    ocr_fn: Callable[[int], str] | None = None
    execute_action_fn: Callable[[DesktopAction], dict[str, Any]] | None = None
    verify_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None
    annotate_fn: Callable[[int, list[dict[str, Any]], float], dict[str, Any]] | None = None
    observations_fn: Callable[[int], list[dict[str, Any]]] | None = None
    skills_fn: Callable[[], list[dict[str, Any]]] | None = None
    missions_fn: Callable[[], list[dict[str, Any]]] | None = None
    acting_lock_cm: Callable[[], Any] = _acting_lock.acting
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _busy_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _worker_busy: bool = field(default=False, repr=False)
    _last_annotations: list[dict[str, Any]] = field(default_factory=list, repr=False)
    _cancelled_ops: int = 0
    watcher: Any = None
    watcher_factory: Callable[[], Any] | None = None

    def get_watcher(self) -> Any:
        with self._lock:
            if self.watcher is not None:
                return self.watcher
            if self.watcher_factory is not None:
                self.watcher = self.watcher_factory()
                return self.watcher
            self.watcher = live_watcher.LiveVisionDaemon(killswitch=self.policy.killswitch)
            return self.watcher

    def stop_watcher(self) -> dict[str, Any]:
        with self._lock:
            w = self.watcher
            self.capture_state = "off"
        if w is None:
            return {"stopped": True, "running": False}
        res = w.stop()
        return dict(res) if isinstance(res, dict) else {"stopped": True}

    def scrub(self, obj: Any) -> Any:
        return redact_obj(obj, self.extra_secrets)

    def get_foreground(self) -> dict[str, Any]:
        if self.foreground_fn is not None:
            return dict(self.foreground_fn())
        from .executor import _foreground_info
        from .screen_find import get_window_rect
        from .window_reuse import get_process_exe_path

        hwnd, title = _foreground_info()
        exe = ""
        rect = (0, 0, 0, 0)
        if hwnd:
            try:
                exe = get_process_exe_path(hwnd) or ""
            except Exception:
                exe = ""
            try:
                r = get_window_rect(hwnd)
                if r and len(r) == 4:
                    rect = (int(r[0]), int(r[1]), int(r[0]) + int(r[2]), int(r[1]) + int(r[3]))
            except Exception:
                rect = (0, 0, 0, 0)
        return {
            "hwnd": int(hwnd or 0),
            "title": str(title or ""),
            "process_exe": exe,
            "rect_screen": rect,
            "monitor_dpi": _monitor_dpi_for_hwnd(int(hwnd or 0)),
        }

    def list_windows(self) -> list[dict[str, Any]]:
        if self.windows_fn is not None:
            return list(self.windows_fn())
        return live_capture.list_capture_targets()

    def read_uia(self, hwnd: int) -> list[str]:
        if self.uia_fn is not None:
            return list(self.uia_fn(hwnd))
        from .screen_find import get_screen_context

        _t, labels = get_screen_context(max_labels=20)
        return list(labels or [])

    def read_ocr(self, hwnd: int, max_chars: int = 1600) -> str:
        if self.ocr_fn is not None:
            return str(self.ocr_fn(hwnd))
        from .screen_context import extract_screen_text

        res = extract_screen_text(max_chars=max_chars, timeout_s=2.5, allow_sensitive=False)
        return str(res.get("text") or "") if res.get("ok") else ""

    def list_observations(self, limit: int = 5) -> list[dict[str, Any]]:
        if self.observations_fn is not None:
            return list(self.observations_fn(limit))
        try:
            from .memory import MemoryStore

            return live_vision.recall_vision_observations(MemoryStore(), limit=limit)
        except Exception:
            return []

    def list_skills(self) -> list[dict[str, Any]]:
        if self.skills_fn is not None:
            return list(self.skills_fn())
        try:
            from .skill_registry import build_default_registry

            reg = build_default_registry()
            return [
                {"name": s.name, "group": s.group, "permission_tier": s.permission_tier}
                for s in reg.list_skills()
            ]
        except Exception:
            return []

    def list_missions(self) -> list[dict[str, Any]]:
        if self.missions_fn is not None:
            return list(self.missions_fn())
        try:
            from .task_state import TaskStateStore

            return TaskStateStore().list_missions(limit=15)
        except Exception:
            return []

    def publish_status(self, label: str, *, state: str, capture: dict[str, Any] | None = None) -> None:
        with contextlib.suppress(Exception):
            desktop_state.publish_desktop_state(label, "#38bdf8", state=state, capture=capture)


def _tool_definitions() -> list[types.Tool]:
    target_schema = {
        "type": "object",
        "additionalProperties": False,
        "required": ["kind", "hwnd", "process_exe", "title_fingerprint", "rect_screen"],
        "properties": {
            "kind": {"type": "string", "enum": [k.value for k in TargetKind]},
            "hwnd": {"type": "integer", "minimum": 1},
            "process_exe": {"type": "string", "minLength": 1, "maxLength": 260},
            "title_fingerprint": {"type": "string", "minLength": 4, "maxLength": 64},
            "rect_screen": {
                "type": "array",
                "items": {"type": "integer"},
                "minItems": 4,
                "maxItems": 4,
            },
            "monitor_dpi": {"type": "integer", "minimum": 48, "maximum": 480, "default": 96},
            "captured_seq": {"type": "integer", "minimum": 0, "default": 0},
            "captured_at_mono": {"type": "number", "minimum": 0, "default": 0},
            "uia_selector": {"type": "object", "additionalProperties": {"type": "string"}},
            "ocr_query": {"type": "string", "maxLength": 200},
            "norm_xy": {
                "type": "array",
                "items": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                "minItems": 2,
                "maxItems": 2,
            },
            "som_mark_id": {"type": "integer", "minimum": 0},
        },
    }

    return [
        types.Tool(
            name="aero.desktop.observe",
            description="Inspect non-sensitive foreground window binding, UIA labels, optional WinRT OCR (fenced), and paginated window list.",
            inputSchema={
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "include_uia": {"type": "boolean", "default": True},
                    "include_ocr": {"type": "boolean", "default": False},
                    "max_chars": {"type": "integer", "minimum": 100, "maximum": 4000, "default": 1200},
                    "include_windows": {"type": "boolean", "default": True},
                    "cursor": {"type": "string"},
                },
            },
            annotations=types.ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False),
        ),
        types.Tool(
            name="aero.desktop.act",
            description="Execute a policy-checked DesktopAction with freshness validation, acting.lock, and single-use SHA-256-bound approval token for risky tiers.",
            inputSchema={
                "type": "object",
                "additionalProperties": False,
                "required": ["verb"],
                "properties": {
                    "action_id": {"type": "string", "minLength": 1, "maxLength": 80},
                    "verb": {"type": "string", "enum": _ACT_VERBS},
                    "risk_level": {"type": "string", "enum": _RISK_VALUES, "default": "reversible_local"},
                    "params": {"type": "object"},
                    "target": target_schema,
                    "timeout_s": {"type": "number", "minimum": 0.2, "maximum": 30.0, "default": 10.0},
                    "approval_token": {"type": "string", "maxLength": 200},
                },
            },
            annotations=types.ToolAnnotations(readOnlyHint=False, destructiveHint=True, openWorldHint=True),
        ),
        types.Tool(
            name="aero.desktop.wait_for",
            description="Wait with progress notifications until a foreground window title, UIA label, or OCR substring matches (bounded <= 30s).",
            inputSchema={
                "type": "object",
                "additionalProperties": False,
                "required": ["condition", "value"],
                "properties": {
                    "condition": {"type": "string", "enum": ["window_title", "uia_label", "ocr_text"]},
                    "value": {"type": "string", "minLength": 1, "maxLength": 200},
                    "timeout_s": {"type": "number", "minimum": 0.1, "maximum": 30.0, "default": 5.0},
                    "poll_interval_s": {"type": "number", "minimum": 0.05, "maximum": 2.0, "default": 0.25},
                },
            },
            annotations=types.ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False),
        ),
        types.Tool(
            name="aero.desktop.verify",
            description="Independently verify assertions against the active non-sensitive window (title, process, UIA, or OCR).",
            inputSchema={
                "type": "object",
                "additionalProperties": False,
                "required": ["assertions"],
                "properties": {
                    "action_id": {"type": "string", "maxLength": 80},
                    "assertions": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 12,
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["kind", "value"],
                            "properties": {
                                "kind": {"type": "string", "enum": ["title_contains", "proc_is", "uia_contains", "ocr_contains"]},
                                "value": {"type": "string", "minLength": 1, "maxLength": 200},
                            },
                        },
                    },
                },
            },
            annotations=types.ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False),
        ),
        types.Tool(
            name="aero.desktop.annotate",
            description="Show non-activating visual annotation marks for the user (click-through, TTL <= 15s, blocked on sensitive windows).",
            inputSchema={
                "type": "object",
                "additionalProperties": False,
                "required": ["hwnd", "marks"],
                "properties": {
                    "hwnd": {"type": "integer", "minimum": 1},
                    "ttl_s": {"type": "number", "minimum": 0.5, "maximum": 15.0, "default": 4.0},
                    "marks": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 12,
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["label"],
                            "properties": {
                                "label": {"type": "string", "minLength": 1, "maxLength": 48},
                                "color": {"type": "string", "pattern": "^#[0-9A-Fa-f]{6}$", "default": "#38bdf8"},
                                "box": {
                                    "type": "array",
                                    "items": {"type": "integer"},
                                    "minItems": 4,
                                    "maxItems": 4,
                                },
                            },
                        },
                    },
                },
            },
            annotations=types.ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False),
        ),
        types.Tool(
            name="aero.session.status",
            description="Return live Aero MCP session status, KillSwitch state, resource pressure, pause state, and pending approval count.",
            inputSchema={"type": "object", "additionalProperties": False, "properties": {}},
            annotations=types.ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False),
        ),
        types.Tool(
            name="aero.session.pause",
            description="Pause MCP-driven desktop actions until resumed.",
            inputSchema={
                "type": "object",
                "additionalProperties": False,
                "properties": {"reason": {"type": "string", "maxLength": 160}},
            },
            annotations=types.ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False),
        ),
        types.Tool(
            name="aero.session.resume",
            description="Resume a paused MCP session (refuses if Esc x2 KillSwitch is active).",
            inputSchema={"type": "object", "additionalProperties": False, "properties": {}},
            annotations=types.ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False),
        ),
        types.Tool(
            name="aero.session.stop",
            description="Engage emergency KillSwitch and write stop.signal to halt active desktop automation.",
            inputSchema={
                "type": "object",
                "additionalProperties": False,
                "properties": {"reason": {"type": "string", "maxLength": 160}},
            },
            annotations=types.ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False),
        ),
        types.Tool(
            name="aero.approval.request",
            description="Enqueue a pending local-human approval request for a risky DesktopAction (NEVER approves or executes).",
            inputSchema={
                "type": "object",
                "additionalProperties": False,
                "required": ["verb", "risk_level", "reason"],
                "properties": {
                    "verb": {"type": "string", "enum": _ACT_VERBS},
                    "risk_level": {"type": "string", "enum": [r for r in _RISK_VALUES if r not in {"readonly", "reversible_local"}]},
                    "reason": {"type": "string", "minLength": 1, "maxLength": 240},
                    "params": {"type": "object"},
                    "target": target_schema,
                    "ttl_s": {"type": "number", "minimum": 15.0, "maximum": 1800.0, "default": 300.0},
                },
            },
            annotations=types.ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False),
        ),
        types.Tool(
            name="aero.desktop.watch_start",
            description="Start continuous background screen watching (pixel diff + UIA/OCR deltas + optional local Ollama or opt-in Gemini Live).",
            inputSchema={
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "hwnd": {"type": "integer", "minimum": 0},
                    "monitor_index": {"type": "integer", "minimum": 0, "default": 0},
                    "title_hint": {"type": "string", "maxLength": 160},
                    "mode": {
                        "type": "string",
                        "enum": ["local_diff", "ollama_filter", "gemini_live"],
                        "default": "local_diff",
                    },
                    "fps": {"type": "number", "minimum": 1.0, "maximum": 30.0, "default": 6.0},
                    "backend": {"type": "string", "enum": ["auto", "wgc", "mss"], "default": "auto"},
                    "ollama_filter": {"type": "boolean", "default": False},
                    "cloud_sharing": {"type": "boolean", "default": False},
                    "consent_token": {"type": "string", "maxLength": 200},
                    "remember": {"type": "boolean", "default": False},
                    "keywords": {
                        "type": "array",
                        "maxItems": 20,
                        "items": {"type": "string", "minLength": 1, "maxLength": 64},
                    },
                    "rules": {
                        "type": "array",
                        "maxItems": 12,
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["name"],
                            "properties": {
                                "name": {"type": "string", "minLength": 1, "maxLength": 64},
                                "keywords": {
                                    "type": "array",
                                    "maxItems": 20,
                                    "items": {"type": "string", "minLength": 1, "maxLength": 64},
                                },
                                "cooldown_s": {"type": "number", "minimum": 1.0, "maximum": 300.0},
                                "notify_on_popup": {"type": "boolean"},
                            },
                        },
                    },
                },
            },
            annotations=types.ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False),
        ),
        types.Tool(
            name="aero.desktop.watch_stop",
            description="Stop continuous background screen watching and release capture resources.",
            inputSchema={
                "type": "object",
                "additionalProperties": False,
                "properties": {},
            },
            annotations=types.ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False),
        ),
        types.Tool(
            name="aero.desktop.watch_latest",
            description="Read the latest scrubbed live-watch perception snapshot, recent change events, and triggered alerts.",
            inputSchema={
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "max_age_s": {"type": "number", "minimum": 0.5, "maximum": 120.0, "default": 10.0},
                    "event_limit": {"type": "integer", "minimum": 0, "maximum": 20, "default": 5},
                    "alert_limit": {"type": "integer", "minimum": 0, "maximum": 20, "default": 5},
                },
            },
            annotations=types.ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False),
        ),
    ]


def _proc_basename(exe: str) -> str:
    return (exe or "").replace("\\", "/").rsplit("/", 1)[-1]


def _build_desktop_action(
    rt: DesktopRuntime,
    arguments: dict[str, Any],
    *,
    action_id: str | None = None,
) -> DesktopAction:
    tgt_raw = arguments.get("target")
    target: DesktopTarget | None = None
    if isinstance(tgt_raw, dict):
        rect = tuple(int(v) for v in tgt_raw["rect_screen"])
        bind = WindowBinding(
            hwnd=int(tgt_raw["hwnd"]),
            process_exe=str(tgt_raw["process_exe"]),
            title_fingerprint=str(tgt_raw["title_fingerprint"]),
            rect_screen=(rect[0], rect[1], rect[2], rect[3]),
            monitor_dpi=int(tgt_raw.get("monitor_dpi", 96)),
            captured_seq=int(tgt_raw.get("captured_seq", 0)),
            captured_at_mono=float(tgt_raw.get("captured_at_mono", 0.0)),
        )
        nxy = tuple(float(v) for v in tgt_raw["norm_xy"]) if tgt_raw.get("norm_xy") is not None else None
        target = DesktopTarget(
            kind=TargetKind(str(tgt_raw["kind"])),
            binding=bind,
            uia_selector=dict(tgt_raw["uia_selector"]) if tgt_raw.get("uia_selector") else None,
            ocr_query=str(tgt_raw.get("ocr_query") or ""),
            norm_xy=(nxy[0], nxy[1]) if nxy else None,
            som_mark_id=int(tgt_raw["som_mark_id"]) if tgt_raw.get("som_mark_id") is not None else None,
        )
    risk = RiskLevel(str(arguments.get("risk_level") or "reversible_local"))
    return DesktopAction(
        action_id=action_id or str(arguments.get("action_id") or f"act_{uuid.uuid4().hex[:10]}"),
        session_id=rt.session_id,
        origin="mcp_external",
        verb=str(arguments["verb"]),
        target=target,
        params=dict(arguments.get("params") or {}),
        timeout_s=float(arguments.get("timeout_s", 10.0)),
        max_retries=0,
        risk_level=risk,
        approval_token=str(arguments["approval_token"]) if arguments.get("approval_token") else None,
    )


def _check_fg_not_sensitive(rt: DesktopRuntime, fg: dict[str, Any], label: str) -> None:
    title = str(fg.get("title") or "")
    proc = _proc_basename(str(fg.get("process_exe") or ""))
    if is_sensitive_window(title, process_name=proc):
        raise _err(ERR_SENSITIVE_WINDOW, f"Sensitive window blocked ({label}).")


async def _send_progress(server: Server, progress: float, total: float, message: str) -> None:
    try:
        req_ctx = server.request_context
    except LookupError:
        return
    meta = getattr(req_ctx, "meta", None)
    token = getattr(meta, "progressToken", None) if meta is not None else None
    if token is None:
        return
    with contextlib.suppress(Exception):
        await req_ctx.session.send_progress_notification(
            progress_token=token,
            progress=float(progress),
            total=float(total),
            message=redact_text(message, max_chars=120),
        )


def _resources_catalog() -> list[types.Resource]:
    return [
        types.Resource(uri="aero://session/status", name="Session Status", description="Live Aero MCP session, KillSwitch, pressure, and pending approval count.", mimeType="application/json"),
        types.Resource(uri="aero://desktop/windows", name="Non-Sensitive Windows", description="Enumerated non-sensitive desktop windows with HWND and process metadata.", mimeType="application/json"),
        types.Resource(uri="aero://desktop/observations/recent", name="Recent Screen Observations", description="Opt-in scrubbed live-vision episodes stored in local SQLite memory.", mimeType="application/json"),
        types.Resource(uri="aero://missions/active", name="Missions", description="Recent Aero mission summaries and states.", mimeType="application/json"),
        types.Resource(uri="aero://approvals/pending", name="Pending Approvals", description="Read-only list of actions awaiting local human approval.", mimeType="application/json"),
        types.Resource(uri="aero://capabilities/skills", name="Skill Registry", description="Registered Aero skills and authoritative permission tiers.", mimeType="application/json"),
    ]


def _prompts_catalog() -> list[types.Prompt]:
    return [
        types.Prompt(
            name="desktop_observe_act_verify",
            description="Closed-loop Observe -> Locate (UIA->Win32->OCR) -> Act -> Verify desktop workflow.",
            arguments=[types.PromptArgument(name="goal", description="Target desktop task", required=True)],
        ),
        types.Prompt(
            name="ide_relay_review_reply",
            description="Inspect bound Antigravity IDE chat output and draft a reply without auto-sending.",
            arguments=[types.PromptArgument(name="project", description="Project window hint", required=False)],
        ),
        types.Prompt(
            name="safe_approval_handoff",
            description="Enqueue a risky action via aero.approval.request and pause for local human review.",
            arguments=[types.PromptArgument(name="action_summary", description="Summary of risky action", required=True)],
        ),
    ]


def _encode_tool_name(canonical: str, name_style: str) -> str:
    return canonical.replace(".", "_") if name_style == "underscore" else canonical


def create_desktop_mcp_server(
    runtime: DesktopRuntime | None = None,
    *,
    page_size: int = DEFAULT_PAGE_SIZE,
    name_style: str = "dotted",
) -> Server:
    """Create the unified MCP 1.x `aero.*` server with explicit -32001..-32006 errors.

    Set `name_style="underscore"` for hosts (e.g., Gemini/Antigravity) that require
    tool names matching `^[a-zA-Z0-9_-]+$`.
    """
    style = "underscore" if str(name_style).strip().lower() == "underscore" else "dotted"
    rt = runtime if runtime is not None else DesktopRuntime()
    server = Server(SERVER_NAME)
    canonical_tools = _tool_definitions()
    canon_by_exposed: dict[str, str] = {}
    tools: list[types.Tool] = []
    for t in canonical_tools:
        exposed = _encode_tool_name(t.name, style)
        canon_by_exposed[exposed] = t.name
        tools.append(t if exposed == t.name else t.model_copy(update={"name": exposed}))
    tools_by_name = {t.name: t for t in tools}

    async def _handle_list_tools(req: types.ListToolsRequest) -> types.ServerResult:
        cursor = req.params.cursor if req.params is not None else None
        page, nxt = _slice_page(tools, cursor, page_size=max(page_size, 20) if cursor is None else page_size)
        return types.ServerResult(types.ListToolsResult(tools=page, nextCursor=nxt))

    async def _handle_list_resources(req: types.ListResourcesRequest) -> types.ServerResult:
        cursor = req.params.cursor if req.params is not None else None
        page, nxt = _slice_page(_resources_catalog(), cursor, page_size=page_size)
        return types.ServerResult(types.ListResourcesResult(resources=page, nextCursor=nxt))

    async def _handle_read_resource(req: types.ReadResourceRequest) -> types.ServerResult:
        uri = str(req.params.uri)
        if uri == "aero://session/status":
            data = _build_session_status(rt)
        elif uri == "aero://desktop/windows":
            data = {"windows": rt.scrub(rt.list_windows())}
        elif uri == "aero://desktop/observations/recent":
            data = {"observations": rt.scrub(rt.list_observations(limit=10))}
        elif uri == "aero://missions/active":
            data = {"missions": rt.scrub(rt.list_missions())}
        elif uri == "aero://approvals/pending":
            data = {"pending": rt.scrub(rt.policy.pending_requests())}
        elif uri == "aero://capabilities/skills":
            data = {"skills": rt.scrub(rt.list_skills())}
        else:
            raise _err(types.INVALID_PARAMS, f"Unknown resource URI: {uri}")
        return types.ServerResult(
            types.ReadResourceResult(
                contents=[
                    types.TextResourceContents(
                        uri=req.params.uri,
                        mimeType="application/json",
                        text=json.dumps(data, ensure_ascii=False),
                    )
                ]
            )
        )

    async def _handle_list_prompts(req: types.ListPromptsRequest) -> types.ServerResult:
        cursor = req.params.cursor if req.params is not None else None
        page, nxt = _slice_page(_prompts_catalog(), cursor, page_size=page_size)
        return types.ServerResult(types.ListPromptsResult(prompts=page, nextCursor=nxt))

    async def _handle_get_prompt(req: types.GetPromptRequest) -> types.ServerResult:
        name = req.params.name
        args = dict(req.params.arguments or {})
        if name == "desktop_observe_act_verify":
            goal = redact_text(str(args.get("goal") or ""), max_chars=200)
            msg = (
                f"Goal: {goal}\n"
                "1. Call aero.desktop.observe first.\n"
                "2. Prefer UIA selectors over OCR or normalized coords; pass the fresh binding.\n"
                "3. Call aero.desktop.act (if approval_required, call aero.approval.request and stop).\n"
                "4. Always verify outcomes using aero.desktop.verify."
            )
        elif name == "ide_relay_review_reply":
            proj = redact_text(str(args.get("project") or "active IDE"), max_chars=100)
            msg = (
                f"Inspect {proj} via aero.desktop.observe/verify. Distinguish chat output from terminal output. "
                "Draft a contextual reply for human review; never send without local user approval."
            )
        elif name == "safe_approval_handoff":
            summ = redact_text(str(args.get("action_summary") or ""), max_chars=200)
            msg = (
                f"Action requires human authorization: {summ}\n"
                "Call aero.approval.request and report request_id + canonical_sha256 to the user. "
                "Do not attempt to approve or bypass this gate."
            )
        else:
            raise _err(types.INVALID_PARAMS, f"Unknown prompt: {name}")
        return types.ServerResult(
            types.GetPromptResult(
                description=name,
                messages=[types.PromptMessage(role="user", content=types.TextContent(type="text", text=msg))],
            )
        )

    async def _handle_call_tool(req: types.CallToolRequest) -> types.ServerResult:
        exposed_name = req.params.name
        arguments = dict(req.params.arguments or {})
        tool = tools_by_name.get(exposed_name)
        canonical_name = canon_by_exposed.get(exposed_name, "")
        if tool is None or not canonical_name:
            raise _err(types.INVALID_PARAMS, f"Unknown tool: {exposed_name}")
        try:
            jsonschema.validate(instance=arguments, schema=tool.inputSchema)
        except jsonschema.ValidationError as exc:
            raise _err(types.INVALID_PARAMS, f"Invalid arguments for '{exposed_name}': {exc.message}") from exc

        try:
            result = await _dispatch_tool(server, rt, canonical_name, arguments, page_size=page_size)
        except anyio.get_cancelled_exc_class():
            rt._cancelled_ops += 1
            with anyio.move_on_after(3.0, shield=True):
                rt.publish_status("MCP Cancelled", state="idle")
            raise
        safe_result = rt.scrub(result)
        return types.ServerResult(
            types.CallToolResult(
                content=[types.TextContent(type="text", text=json.dumps(safe_result, ensure_ascii=False))],
                structuredContent=safe_result,
                isError=False,
            )
        )

    server.request_handlers[types.ListToolsRequest] = _handle_list_tools
    server.request_handlers[types.ListResourcesRequest] = _handle_list_resources
    server.request_handlers[types.ReadResourceRequest] = _handle_read_resource
    server.request_handlers[types.ListPromptsRequest] = _handle_list_prompts
    server.request_handlers[types.GetPromptRequest] = _handle_get_prompt
    server.request_handlers[types.CallToolRequest] = _handle_call_tool
    return server


def _build_session_status(rt: DesktopRuntime) -> dict[str, Any]:
    try:
        pressure = resources.assess_resource_pressure()
        p_lvl = str(pressure.get("level") or "unknown")
    except Exception:
        p_lvl = "unknown"
    capture_state = rt.capture_state
    cloud_sharing = False
    watch_events_seen = 0
    watch_target_proc = ""
    watcher = rt.watcher
    if watcher is not None:
        try:
            w_st = watcher.status() or {}
            if w_st.get("running"):
                capture_state = "paused" if w_st.get("paused") else "watching"
            cloud_sharing = bool(w_st.get("cloud_sharing", False))
            watch_events_seen = int(w_st.get("events_seen", 0) or 0)
            watch_target_proc = redact_text(str(w_st.get("target_process", "") or ""), max_chars=80)
        except Exception:
            pass
    return {
        "server": SERVER_NAME,
        "version": SERVER_VERSION,
        "session_id": rt.session_id,
        "paused": rt.paused,
        "pause_reason": redact_text(rt.pause_reason, max_chars=120),
        "killswitch_stopped": rt.policy.killswitch.stopped,
        "killswitch_reason": redact_text(str(rt.policy.killswitch.reason or ""), max_chars=120),
        "capture_state": capture_state,
        "pressure_level": p_lvl,
        "active_mission_id": rt.active_mission_id,
        "pending_approvals_count": len(rt.policy.pending_requests()),
        "cancelled_ops": rt._cancelled_ops,
        "cloud_sharing": cloud_sharing,
        "watch_events_seen": watch_events_seen,
        "watch_target_proc": watch_target_proc,
    }


async def _dispatch_tool(
    server: Server,
    rt: DesktopRuntime,
    tool_name: str,
    args: dict[str, Any],
    *,
    page_size: int = DEFAULT_PAGE_SIZE,
) -> dict[str, Any]:
    if tool_name == "aero.session.status":
        return _build_session_status(rt)

    if tool_name == "aero.session.pause":
        with rt._lock:
            rt.paused = True
            rt.pause_reason = str(args.get("reason") or "mcp_pause")[:160]
        rt.publish_status("MCP Paused", state="waiting")
        return {"paused": True, "reason": rt.pause_reason, "session_id": rt.session_id}

    if tool_name == "aero.session.resume":
        if rt.policy.killswitch.stopped:
            raise _err(ERR_KILLSWITCH_ACTIVE, "Cannot resume while Esc x2 KillSwitch is active. Clear locally first.")
        with rt._lock:
            rt.paused = False
            rt.pause_reason = ""
        rt.publish_status("Aero Ready", state="idle")
        return {"resumed": True, "paused": False, "session_id": rt.session_id}

    if tool_name == "aero.session.stop":
        why = str(args.get("reason") or "mcp_stop")[:160]
        rt.policy.killswitch.trigger(why)
        with contextlib.suppress(Exception):
            desktop_state.request_remote_stop(reason=why)
        with rt._lock:
            rt.paused = True
            rt.pause_reason = why
        rt.publish_status("STOPPED (MCP)", state="stopped")
        return {"stopped": True, "killswitch_stopped": True, "reason": why}

    if tool_name == "aero.approval.request":
        action = _build_desktop_action(rt, args)
        rec = rt.policy.request_approval(action, reason=str(args["reason"]), ttl_s=float(args.get("ttl_s", 300.0)))
        return {
            "request_id": rec.request_id,
            "status": rec.status,
            "canonical_sha256": rec.canonical_sha256,
            "risk_level": rec.risk_level,
            "expires_ts": rec.expires_ts,
            "note": "Await local human approval in Aero UI/CLI/Telegram. External MCP clients cannot approve.",
        }

    if tool_name == "aero.desktop.observe":
        await _send_progress(server, 1, 3, "Checking foreground window sensitivity")
        fg = rt.get_foreground()
        _check_fg_not_sensitive(rt, fg, "observe_pre")
        hwnd = int(fg.get("hwnd") or 0)
        title = str(fg.get("title") or "")
        exe = str(fg.get("process_exe") or "")
        rect = tuple(int(v) for v in (fg.get("rect_screen") or (0, 0, 0, 0)))
        uia_labels: list[str] = []
        ocr_fenced = ""
        if args.get("include_uia", True) and hwnd > 0:
            await _send_progress(server, 2, 3, "Reading UIA labels")
            uia_labels = [redact_text(x, rt.extra_secrets, max_chars=120) for x in rt.read_uia(hwnd)]
        if args.get("include_ocr", False) and hwnd > 0:
            raw_ocr = rt.read_ocr(hwnd, max_chars=int(args.get("max_chars", 1200)))
            ocr_fenced = fence_untrusted_text("MCP_DESKTOP_OCR", redact_text(raw_ocr, rt.extra_secrets), max_chars=int(args.get("max_chars", 1200)))
        # Post-capture TOCTOU check.
        fg_post = rt.get_foreground()
        _check_fg_not_sensitive(rt, fg_post, "observe_post")
        win_page: list[dict[str, Any]] = []
        next_cursor: str | None = None
        if args.get("include_windows", True):
            win_page, next_cursor = _slice_page(rt.list_windows(), args.get("cursor"), page_size=page_size)
        await _send_progress(server, 3, 3, "Observe complete")
        return {
            "binding": {
                "hwnd": hwnd,
                "process_exe": exe,
                "title_fingerprint": WindowBinding.title_hash(title),
                "rect_screen": list(rect),
                "monitor_dpi": int(fg.get("monitor_dpi", 96)),
                "captured_seq": int(time.monotonic() * 1000) % 1_000_000_000,
                "captured_at_mono": time.monotonic(),
            },
            "foreground_title": redact_text(title, rt.extra_secrets, max_chars=160),
            "uia_labels": uia_labels,
            "ocr_fenced": ocr_fenced,
            "windows": win_page,
            "nextCursor": next_cursor,
            "sensitive_blocked": False,
        }

    if tool_name == "aero.desktop.act":
        if rt.policy.killswitch.stopped:
            raise _err(ERR_KILLSWITCH_ACTIVE, f"KillSwitch active ({redact_text(str(rt.policy.killswitch.reason or 'Esc x2'))}). Clear locally first.")
        if rt.paused:
            raise _err(ERR_POLICY_BLOCKED, "Session is paused. Resume before calling aero.desktop.act.")
        action = _build_desktop_action(rt, args)
        fg = rt.get_foreground()
        dec = rt.policy.evaluate(
            action,
            live_title=str(fg.get("title") or ""),
            live_process_exe=str(fg.get("process_exe") or ""),
            consume_approval=False,
        )
        if not dec.allowed:
            code = int(dec.error_code) if dec.error_code.lstrip("-").isdigit() else ERR_POLICY_BLOCKED
            raise _err(code, dec.reason)

        if action.target is not None:
            rect = tuple(int(v) for v in (fg.get("rect_screen") or (0, 0, 0, 0)))
            ok_fresh, fresh_why = validate_target_freshness(
                action.target,
                live_hwnd=int(fg.get("hwnd") or 0),
                live_process_exe=str(fg.get("process_exe") or ""),
                live_rect_screen=(rect[0], rect[1], rect[2], rect[3]),
                live_monitor_dpi=int(fg.get("monitor_dpi", 96)),
            )
            if not ok_fresh:
                raise _err(ERR_STALE_TARGET, f"Stale window/target binding ({fresh_why}). Re-observe before acting.")
            if action.target.norm_xy is not None:
                norm_to_virtual_screen_px(action.target.norm_xy, (rect[0], rect[1], rect[2], rect[3]))

        # Consume single-use approval token only after freshness checks pass.
        if action.risk_level not in {RiskLevel.READONLY, RiskLevel.REVERSIBLE_LOCAL}:
            dec_consume = rt.policy.evaluate(
                action,
                live_title=str(fg.get("title") or ""),
                live_process_exe=str(fg.get("process_exe") or ""),
                consume_approval=True,
            )
            if not dec_consume.allowed:
                code = int(dec_consume.error_code) if dec_consume.error_code.lstrip("-").isdigit() else ERR_APPROVAL_REQUIRED
                raise _err(code, dec_consume.reason)

        if rt.execute_action_fn is None:
            raise _err(ERR_POLICY_BLOCKED, "Live desktop executor backend is not attached to this MCP server instance.")
        with rt._busy_lock:
            if rt._worker_busy:
                raise _err(ERR_KILLSWITCH_ACTIVE, "Previous desktop action worker is still running after timeout; wait before sending new input.")
            rt._worker_busy = True

        exec_fn = rt.execute_action_fn
        lock_cm = rt.acting_lock_cm

        def _run_locked() -> dict[str, Any]:
            try:
                with lock_cm():
                    return exec_fn(action)
            finally:
                with rt._busy_lock:
                    rt._worker_busy = False

        try:
            t0 = time.perf_counter()
            with anyio.fail_after(action.timeout_s):
                exec_out = await asyncio.to_thread(_run_locked)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        except TimeoutError as exc:
            # Do NOT release acting.lock early: _run_locked holds it until the worker thread actually exits.
            raise _err(ERR_UNKNOWN_TIMEOUT, f"Action '{action.action_id}' timed out — outcome UNKNOWN (do not auto-retry).") from exc
        except _acting_lock.AgentActing as exc:
            raise _err(ERR_KILLSWITCH_ACTIVE, str(exc)) from exc

        return {
            "action_id": action.action_id,
            "canonical_sha256": canonical_action_sha256(action),
            "status": str(exec_out.get("status") or "ok"),
            "held_inputs_released": bool(exec_out.get("held_inputs_released", True)),
            "verification": dict(exec_out.get("verification") or {"verified": False}),
            "latency_ms": elapsed_ms,
        }

    if tool_name == "aero.desktop.wait_for":
        cond = str(args["condition"])
        want = str(args["value"]).lower()
        timeout_s = float(args.get("timeout_s", 5.0))
        poll_s = float(args.get("poll_interval_s", 0.25))
        t0 = time.monotonic()
        deadline = t0 + timeout_s
        attempts = 0
        while True:
            attempts += 1
            fg = rt.get_foreground()
            _check_fg_not_sensitive(rt, fg, "wait_for")
            matched = False
            evidence = ""
            if cond == "window_title":
                title = str(fg.get("title") or "")
                matched = want in title.lower()
                evidence = redact_text(title, rt.extra_secrets, max_chars=120)
            elif cond == "uia_label":
                labels = rt.read_uia(int(fg.get("hwnd") or 0))
                hit = next((x for x in labels if want in x.lower()), "")
                matched = bool(hit)
                evidence = redact_text(hit, rt.extra_secrets, max_chars=120)
            elif cond == "ocr_text":
                txt = rt.read_ocr(int(fg.get("hwnd") or 0), max_chars=1600)
                matched = want in txt.lower()
                evidence = "ocr_match" if matched else ""
            elapsed = round((time.monotonic() - t0) * 1000.0, 2)
            await _send_progress(server, min(timeout_s, time.monotonic() - t0), timeout_s, f"Polling {cond} (#{attempts})")
            if matched:
                return {"matched": True, "condition": cond, "elapsed_ms": elapsed, "attempts": attempts, "evidence": evidence}
            if time.monotonic() >= deadline:
                return {"matched": False, "condition": cond, "elapsed_ms": elapsed, "attempts": attempts, "evidence": ""}
            await anyio.sleep(min(poll_s, max(0.01, deadline - time.monotonic())))

    if tool_name == "aero.desktop.verify":
        fg = rt.get_foreground()
        _check_fg_not_sensitive(rt, fg, "verify")
        if rt.verify_fn is not None:
            return dict(rt.verify_fn(args))
        assertions = list(args["assertions"])
        hwnd = int(fg.get("hwnd") or 0)
        title = str(fg.get("title") or "")
        proc = _proc_basename(str(fg.get("process_exe") or ""))
        uia_cache: list[str] | None = None
        ocr_cache: str | None = None
        checks: list[dict[str, Any]] = []
        for idx, item in enumerate(assertions, start=1):
            await _send_progress(server, idx, len(assertions), f"Checking {item['kind']}")
            kind = str(item["kind"])
            val = str(item["value"]).lower()
            ok_chk = False
            if kind == "title_contains":
                ok_chk = val in title.lower()
            elif kind == "proc_is":
                ok_chk = proc.lower() == val or str(fg.get("process_exe") or "").lower().endswith(val)
            elif kind == "uia_contains":
                if uia_cache is None:
                    uia_cache = rt.read_uia(hwnd)
                ok_chk = any(val in x.lower() for x in uia_cache)
            elif kind == "ocr_contains":
                if ocr_cache is None:
                    ocr_cache = rt.read_ocr(hwnd)
                ok_chk = val in ocr_cache.lower()
            checks.append({"kind": kind, "value": item["value"], "ok": ok_chk})
        return {
            "action_id": str(args.get("action_id") or ""),
            "verified": all(c["ok"] for c in checks),
            "checks": checks,
            "hwnd": hwnd,
        }

    if tool_name == "aero.desktop.annotate":
        fg = rt.get_foreground()
        _check_fg_not_sensitive(rt, fg, "annotate")
        hwnd = int(args["hwnd"])
        ttl_s = float(args.get("ttl_s", 4.0))
        marks = list(args["marks"])
        if rt.annotate_fn is not None:
            return dict(rt.annotate_fn(hwnd, marks, ttl_s))
        ov_id = f"ann_{uuid.uuid4().hex[:8]}"
        rt._last_annotations = marks
        rt.publish_status(f"Annotating ({len(marks)})", state="acting")
        return {"overlay_id": ov_id, "hwnd": hwnd, "shown": True, "mark_count": len(marks), "ttl_s": ttl_s}

    if tool_name == "aero.desktop.watch_start":
        if rt.policy.killswitch.stopped:
            raise _err(ERR_KILLSWITCH_ACTIVE, "Cannot start screen watch while Esc x2 KillSwitch is active.")
        if rt.paused:
            raise _err(ERR_POLICY_BLOCKED, "Session is paused. Resume before starting screen watch.")
        hwnd_req = int(args.get("hwnd") or 0)
        mon_req = int(args.get("monitor_index") or 0)
        title_hint = str(args.get("title_hint") or "").strip()
        if title_hint and is_sensitive_window(title=title_hint):
            raise _err(ERR_SENSITIVE_WINDOW, f"Target window is sensitive: {title_hint}")
        target = None
        if hwnd_req or mon_req or title_hint:
            ok_t, target, target_err = live_watcher.resolve_capture_target(
                hwnd=hwnd_req,
                monitor_index=mon_req,
                title_hint=title_hint,
            )
            if not ok_t or target is None:
                if "sensitive" in str(target_err).lower():
                    raise _err(ERR_SENSITIVE_WINDOW, f"Target window is sensitive: {target_err}")
                raise _err(types.INVALID_PARAMS, f"Could not resolve capture target: {target_err}")
            if is_sensitive_window(title=str(target.expected_title_substr or ""), process_name=str(target.expected_proc or "")):
                raise _err(ERR_SENSITIVE_WINDOW, "Resolved capture target is sensitive; watch blocked.")
        else:
            fg = rt.get_foreground()
            fg_title = str(fg.get("title") or "")
            fg_exe = str(fg.get("process_exe") or "")
            if is_sensitive_window(title=fg_title, process_name=fg_exe):
                raise _err(ERR_SENSITIVE_WINDOW, "Foreground window is sensitive; watch blocked.")

        rules: list[live_watcher.WatchRule] = []
        raw_kw = [str(k).strip() for k in (args.get("keywords") or []) if str(k).strip()]
        if raw_kw:
            rules.append(live_watcher.WatchRule(name="keywords", keywords=tuple(raw_kw)))
        for raw_r in args.get("rules") or []:
            if not isinstance(raw_r, dict):
                continue
            r_name = str(raw_r.get("name") or "").strip()
            if not r_name:
                continue
            rules.append(
                live_watcher.WatchRule(
                    name=r_name,
                    keywords=tuple(str(k).strip() for k in (raw_r.get("keywords") or []) if str(k).strip()),
                    cooldown_s=float(raw_r.get("cooldown_s") or 12.0),
                    popup_only=bool(raw_r.get("notify_on_popup", False)),
                )
            )
        w = rt.get_watcher()
        res = await asyncio.to_thread(
            w.start,
            target,
            mode=str(args.get("mode") or "local_diff"),
            fps=float(args.get("fps") or 6.0),
            backend=str(args.get("backend") or "auto"),
            perceive=True,
            remember=bool(args.get("remember", False)),
            ollama_filter=bool(args.get("ollama_filter", False)),
            cloud_sharing=bool(args.get("cloud_sharing", False)),
            consent_token=str(args.get("consent_token") or ""),
            rules=rules or None,
        )
        if not res.get("ok"):
            err_msg = str(res.get("error") or res.get("blocked_reason") or "Failed to start watch")
            if "sensitive" in err_msg.lower():
                raise _err(ERR_SENSITIVE_WINDOW, err_msg)
            raise _err(ERR_POLICY_BLOCKED, err_msg)
        with rt._lock:
            rt.capture_state = "watching"
        cloud_on = bool(res.get("cloud_sharing", False))
        lp_info = res.get("live_provider") if isinstance(res.get("live_provider"), dict) else {}
        rt.publish_status(
            "Watching Screen",
            state="observing",
            capture={
                "state": "cloud_sharing" if cloud_on else str(res.get("capture_state") or "running"),
                "fps": float(args.get("fps") or 6.0),
                "dropped_frames": int(res.get("dropped_frames") or 0),
                "cloud_sharing": cloud_on,
                "egress_provider": str(lp_info.get("provider") or "") if cloud_on else "",
            },
        )
        return rt.scrub(res)

    if tool_name == "aero.desktop.watch_stop":
        res = await asyncio.to_thread(rt.stop_watcher)
        rt.publish_status(
            "Aero Ready",
            state="idle",
            capture={
                "state": "off",
                "fps": 0.0,
                "dropped_frames": int(res.get("dropped_frames") or 0),
                "cloud_sharing": False,
                "egress_provider": "",
            },
        )
        return rt.scrub(res)

    if tool_name == "aero.desktop.watch_latest":
        watcher = rt.watcher
        if watcher is None:
            return {
                "watching": False,
                "stale": True,
                "events": [],
                "alerts": [],
                "status": {"running": False},
            }
        max_age_s = float(args.get("max_age_s") or 10.0)
        ev_limit = int(args.get("event_limit") if args.get("event_limit") is not None else 5)
        al_limit = int(args.get("alert_limit") if args.get("alert_limit") is not None else 5)
        ctx = watcher.get_latest_context(max_age_s=max_age_s)
        ev_ctx = dict(ctx.get("event") or {}) if isinstance(ctx.get("event"), dict) else {}
        ev_title = str(ev_ctx.get("title") or ctx.get("title") or "")
        ev_proc = str(ev_ctx.get("proc") or ctx.get("process_exe") or "")
        if (
            ctx.get("sensitive")
            or ev_ctx.get("source") == "blocked_sensitive"
            or is_sensitive_window(title=ev_title, process_name=ev_proc)
        ):
            raise _err(ERR_SENSITIVE_WINDOW, "Live watch context blocked because target is a sensitive window.")
        events = watcher.recent_events(limit=ev_limit) if ev_limit > 0 else []
        alerts = watcher.recent_alerts(limit=al_limit) if al_limit > 0 else []
        for ev in events:
            if isinstance(ev, dict) and ev.get("summary"):
                ev["summary"] = fence_untrusted_text("live_watch", redact_text(str(ev["summary"]), rt.extra_secrets, max_chars=400))
            if isinstance(ev, dict) and ev.get("plain_text"):
                ev["plain_text"] = fence_untrusted_text("live_watch", redact_text(str(ev["plain_text"]), rt.extra_secrets, max_chars=600))
        if ev_ctx.get("plain_text"):
            ev_ctx["plain_text"] = fence_untrusted_text("live_watch", redact_text(str(ev_ctx["plain_text"]), rt.extra_secrets, max_chars=1800))
            ctx["event"] = ev_ctx
        if ctx.get("ocr_text"):
            ctx["ocr_text"] = fence_untrusted_text("ocr", redact_text(str(ctx["ocr_text"]), rt.extra_secrets, max_chars=1800))
        if ctx.get("uia_labels"):
            ctx["uia_labels"] = [
                fence_untrusted_text("uia", redact_text(str(lbl), rt.extra_secrets, max_chars=120))
                for lbl in list(ctx.get("uia_labels") or [])[:25]
            ]
        return rt.scrub(
            {
                "watching": bool((watcher.status() or {}).get("running", False)),
                "latest": ctx,
                "events": events,
                "alerts": alerts,
                "status": watcher.status(),
            }
        )

    raise _err(types.INVALID_PARAMS, f"Unhandled tool: {tool_name}")


async def _serve_stdio(*, name_style: str = "dotted") -> int:
    rt = attach_live_executor(DesktopRuntime())
    server = create_desktop_mcp_server(runtime=rt, name_style=name_style)
    init_opts = server.create_initialization_options()
    try:
        async with stdio_server() as (read_stream, write_stream):
            await server.run(read_stream, write_stream, init_opts)
    finally:
        with contextlib.suppress(Exception):
            rt.stop_watcher()
    return 0


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--name-style", choices=("dotted", "underscore"), default="dotted")
    ns, _unknown = parser.parse_known_args(argv)
    # Do NOT redirect stdout around stdio_server(): JSON-RPC frames travel on real stdout.
    # Stray prints inside tool dispatch are redirected to stderr inside _run_action().
    return asyncio.run(_serve_stdio(name_style=ns.name_style))


if __name__ == "__main__":
    raise SystemExit(main())
