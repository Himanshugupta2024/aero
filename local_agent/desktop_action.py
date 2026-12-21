"""Unified DesktopAction contract for Aero 2.0 (Layer 5 boundary).

Every mutating desktop operation across voice, CLI, MissionEngine, and MCP
can normalize into DesktopAction with explicit target binding, freshness
checks, mixed-DPI coordinate conversion, and evidence-backed results.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal


class TargetKind(str, Enum):
    UIA = "uia"        # Priority 1: AutomationId / Name / ControlType
    WIN32 = "win32"    # Priority 2: HWND / process_exe / rect
    OCR = "ocr"        # Priority 3: text span + bbox + capture seq
    VISUAL = "visual"  # Priority 4: SoM mark or normalized [0..1] window-relative point


class RiskLevel(str, Enum):
    READONLY = "readonly"
    REVERSIBLE_LOCAL = "reversible_local"
    EXTERNAL_COMMS = "external_comms"
    PUBLIC_PUBLISH = "public_publish"
    JOB_SUBMIT = "job_submit"
    FINANCIAL_DESTRUCTIVE = "financial_destructive"


VALID_VERBS = frozenset({
    "click", "double_click", "right_click", "type", "fill", "hotkey",
    "scroll", "drag", "focus", "open_app", "close_app", "wait_for",
})
VALID_ORIGINS = frozenset({"voice", "cli", "mission", "mcp_external"})


@dataclass(frozen=True, slots=True)
class WindowBinding:
    hwnd: int
    process_exe: str
    title_fingerprint: str
    rect_screen: tuple[int, int, int, int]  # (left, top, right, bottom) virtual-screen px
    monitor_dpi: int = 96
    captured_seq: int = 0
    captured_at_mono: float = 0.0

    @classmethod
    def title_hash(cls, title: str) -> str:
        return hashlib.sha256((title or "").strip().lower().encode("utf-8", "replace")).hexdigest()[:16]


@dataclass(frozen=True, slots=True)
class DesktopTarget:
    kind: TargetKind
    binding: WindowBinding
    uia_selector: dict[str, str] | None = None
    ocr_query: str = ""
    norm_xy: tuple[float, float] | None = None  # window-relative [0.0, 1.0]
    som_mark_id: int | None = None


@dataclass(frozen=True, slots=True)
class DesktopAction:
    action_id: str
    session_id: str
    origin: Literal["voice", "cli", "mission", "mcp_external"]
    verb: str
    target: DesktopTarget | None = None
    params: dict[str, Any] = field(default_factory=dict)
    preconditions: tuple[str, ...] = ("killswitch_clear", "not_sensitive_window", "target_fresh")
    expected_postconditions: tuple[str, ...] = ()
    timeout_s: float = 10.0
    max_retries: int = 0
    risk_level: RiskLevel = RiskLevel.REVERSIBLE_LOCAL
    approval_token: str | None = None

    def canonical_payload(self) -> dict[str, Any]:
        """Deterministic JSON-safe dict used for SHA-256 human approval token binding."""
        tgt = None
        if self.target is not None:
            b = self.target.binding
            tgt = {
                "kind": self.target.kind.value,
                "hwnd": int(b.hwnd),
                "process_exe": (b.process_exe or "").lower(),
                "title_fingerprint": b.title_fingerprint,
                "rect_screen": list(b.rect_screen),
                "monitor_dpi": int(b.monitor_dpi),
                "uia_selector": dict(sorted((self.target.uia_selector or {}).items())) if self.target.uia_selector else None,
                "ocr_query": self.target.ocr_query,
                "norm_xy": [round(float(self.target.norm_xy[0]), 4), round(float(self.target.norm_xy[1]), 4)] if self.target.norm_xy else None,
                "som_mark_id": self.target.som_mark_id,
            }
        return {
            "session_id": self.session_id,
            "origin": self.origin,
            "verb": self.verb,
            "risk_level": self.risk_level.value,
            "target": tgt,
            "params": self.params,
        }


@dataclass(slots=True)
class DesktopActionResult:
    action_id: str
    status: Literal[
        "ok", "failed", "blocked_policy", "approval_required",
        "stale_target", "interrupted", "unknown_timeout", "dry_run",
    ]
    resolution_tier: TargetKind | None = None
    held_inputs_released: bool = True
    precondition_checks: dict[str, bool] = field(default_factory=dict)
    verification: dict[str, Any] = field(default_factory=dict)
    latency_ms: dict[str, float] = field(default_factory=dict)
    error_code: str = ""
    error: str = ""


def canonical_action_sha256(action: DesktopAction) -> str:
    raw = json.dumps(action.canonical_payload(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def validate_target_freshness(
    target: DesktopTarget | None,
    *,
    live_hwnd: int,
    live_process_exe: str,
    live_rect_screen: tuple[int, int, int, int],
    live_monitor_dpi: int = 96,
    max_age_ms: float = 2000.0,
    rect_tol_px: int = 2,
    now_mono: float | None = None,
) -> tuple[bool, str]:
    """Fail-closed freshness validator preventing blind reuse of stale screen coordinates."""
    if target is None:
        return True, "no_target"
    b = target.binding
    if b.hwnd <= 0 or int(live_hwnd) != int(b.hwnd):
        return False, "hwnd_changed"
    if b.process_exe and live_process_exe:
        if b.process_exe.strip().lower() != live_process_exe.strip().lower():
            return False, "process_mismatch"
    if int(live_monitor_dpi) != int(b.monitor_dpi):
        return False, "dpi_changed"
    for a, c in zip(b.rect_screen, live_rect_screen):
        if abs(int(a) - int(c)) > rect_tol_px:
            return False, "window_rect_changed"
    if target.kind in {TargetKind.OCR, TargetKind.VISUAL}:
        now = time.monotonic() if now_mono is None else float(now_mono)
        if b.captured_at_mono <= 0:
            return False, "missing_capture_timestamp"
        age_ms = (now - b.captured_at_mono) * 1000.0
        if age_ms > float(max_age_ms):
            return False, f"stale_frame:{int(age_ms)}ms"
    return True, "fresh"


def norm_to_virtual_screen_px(
    norm_xy: tuple[float, float],
    rect_screen: tuple[int, int, int, int],
) -> tuple[int, int]:
    """Convert window-relative [0.0, 1.0] coordinates into virtual-screen physical pixels (strict bounds)."""
    nx, ny = float(norm_xy[0]), float(norm_xy[1])
    if not (math.isfinite(nx) and math.isfinite(ny)):
        raise ValueError("Normalized coordinates must be finite.")
    if not (0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0):
        raise ValueError(f"Normalized coordinates out of [0, 1]: ({nx}, {ny})")
    left, top, right, bottom = (int(v) for v in rect_screen)
    w = right - left
    h = bottom - top
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid window rect: {rect_screen}")
    px = left + int(round(nx * (w - 1)))
    py = top + int(round(ny * (h - 1)))
    return px, py
