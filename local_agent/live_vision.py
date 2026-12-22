"""Adaptive local-only Live Vision Pipeline for Aero 3.0 Phase 8.

Features:
- Lightweight 64x36 grayscale ROI change detection (PIL only; zero cv2/numpy deps).
- Resource-Manager-driven adaptive FPS & critical AI auto-pause (never kills user processes).
- Sensitive-window protection, stale-frame rejection, UIA-first + WinRT OCR fallback hook.
- KillSwitch (Esc x2) & pause/stop teardown in <500ms.
"""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .audit import fence_untrusted_text, sanitize_untrusted_text, scrub_audit_detail
from .brain import scrub_secrets
from .frame_change_gate import ChangeGate, GateConfig, downscale_for_ai
from .live_capture import (
    CapturedFrame,
    CaptureTarget,
    LatestFrameBuffer,
    _PasswordRectCache,
    apply_privacy_mask,
)
from . import resources
from .visual_target import is_sensitive_window

_FENCE_LINE_RE = re.compile(r"^\[/?UNTRUSTED\b.*\]$|^\[FLAGS:.*\]$", re.I)
_SENSITIVE_TEXT_RE = re.compile(
    r"\b(?:otp|one[- ]time\s+password|cvv|passcode|passphrase|password|passwd|pin\s*[:=])\b",
    re.I,
)
_VISION_APP = "live_vision"
_VISION_PREFIX = "vision:"


@dataclass(slots=True)
class VisionTuning:
    capture_fps: float = 12.0
    idle_ai_fps: float = 1.0
    active_ai_fps: float = 3.0
    max_buffered_frames: int = 2
    max_frame_age_ms: float = 750.0
    change_threshold: float = 0.04
    heartbeat_interval_s: float = 4.0
    max_ai_image_edge: int = 1280
    thumb_size: tuple[int, int] = (160, 90)


@dataclass(slots=True)
class ChangeEvent:
    seq: int
    ts_mono: float
    hwnd: int
    proc: str
    title: str
    change_score: float
    roi_box: tuple[int, int, int, int] | None
    source: str  # "none" | "uia" | "ocr" | "blocked_sensitive" | "paused_critical"
    popup_detected: bool = False
    fenced_text: str = ""
    plain_text: str = ""
    perception_ms: float = 0.0
    pressure_level: str = "normal"
    blacked_out: bool = False
    privacy_reason: str = ""
    gate_reason: str = ""
    region_change_ratio: float = 0.0
    phash_distance: float = 0.0
    frame_delivery_latency_ms: float = 0.0
    gate_processing_ms: float = 0.0
    baseline_reset: bool = False
    capture_ts_mono: float = 0.0
    delivery_ts_mono: float = 0.0
    is_cached_heartbeat: bool = False


def _compute_thumb_and_diff(
    img: Any,
    prev_bytes: bytes | None,
    *,
    thumb_size: tuple[int, int] = (64, 36),
    pixel_delta_thresh: int = 16,
) -> tuple[bytes | None, float, tuple[int, int, int, int] | None]:
    """Compute (thumb_bytes, normalized_change_score, roi_box_norm) via PIL grayscale thumbnail."""
    if img is None or not hasattr(img, "convert"):
        return prev_bytes, 0.0, None
    tw, th = thumb_size
    gray = img.convert("L").resize((tw, th))
    cur = gray.tobytes()
    if prev_bytes is None or len(prev_bytes) != len(cur):
        return cur, 1.0, (0, 0, tw, th)
    changed = 0
    min_x, min_y = tw, th
    max_x, max_y = -1, -1
    for idx, (a, b) in enumerate(zip(prev_bytes, cur)):
        if abs(a - b) >= pixel_delta_thresh:
            changed += 1
            y, x = divmod(idx, tw)
            if x < min_x:
                min_x = x
            if x > max_x:
                max_x = x
            if y < min_y:
                min_y = y
            if y > max_y:
                max_y = y
    score = round(changed / float(len(cur)), 4)
    roi = (min_x, min_y, max_x + 1, max_y + 1) if max_x >= 0 else None
    return cur, score, roi


def _looks_like_popup(text: str) -> bool:
    low = (text or "").lower()
    return any(
        tok in low
        for tok in ("permission denied", "accept all", "error:", "exception", "unhandled", "confirm", "allow access", "sign in required")
    )


def choose_adaptive_rates(
    pressure: dict[str, Any],
    *,
    active_task: bool = False,
    tuning: VisionTuning | None = None,
) -> dict[str, Any]:
    """Map Resource Manager pressure level to bounded capture/AI sampling targets."""
    t = tuning or VisionTuning()
    lvl = str(pressure.get("level") or "normal").lower()
    if lvl == "critical":
        return {"level": "critical", "capture_fps": 2.0, "ai_fps": 0.0, "max_frames": 1, "max_image_edge": 640, "ai_paused": True}
    if lvl == "constrained":
        return {
            "level": "constrained",
            "capture_fps": min(6.0, max(4.0, t.capture_fps * 0.5)),
            "ai_fps": 1.0 if active_task else 0.5,
            "max_frames": 1,
            "max_image_edge": min(960, t.max_ai_image_edge),
            "ai_paused": False,
        }
    return {
        "level": "normal",
        "capture_fps": t.capture_fps,
        "ai_fps": t.active_ai_fps if active_task else t.idle_ai_fps,
        "max_frames": t.max_buffered_frames,
        "max_image_edge": t.max_ai_image_edge,
        "ai_paused": False,
    }


class LiveVisionPipeline:
    """Bounded local-only perception loop connecting Capture -> UIA/OCR -> ChangeEvents."""

    def __init__(
        self,
        buffer: LatestFrameBuffer,
        target: CaptureTarget | None = None,
        *,
        tuning: VisionTuning | None = None,
        uia_probe_fn: Callable[[int], dict[str, Any]] | None = None,
        ocr_fn: Callable[[], dict[str, Any]] | None = None,
        pressure_fn: Callable[[], dict[str, Any]] | None = None,
        measurement_mode: str = "live_desktop",
        private_mode: bool = False,
        frame_guard: Any = None,
        password_rects_fn: Callable[[int], list[dict[str, int]] | None] | None = None,
        rect_refresh_s: float = 0.5,
        rect_max_age_s: float = 2.0,
        mask_pad: int = 4,
        change_gate: ChangeGate | None = None,
        hwnd_check_fn: Callable[[int], tuple[bool, str, str, tuple[int, int, int, int] | None, bool]] | None = None,
    ) -> None:
        self.buffer = buffer
        self.target = target
        self.tuning = tuning or VisionTuning()
        self.change_gate = change_gate or ChangeGate(
            GateConfig(
                thumb_size=self.tuning.thumb_size,
                change_threshold=self.tuning.change_threshold,
                heartbeat_interval_s=self.tuning.heartbeat_interval_s,
                max_frame_age_ms=self.tuning.max_frame_age_ms,
                max_image_edge=self.tuning.max_ai_image_edge,
            )
        )
        self._uia_probe_fn = uia_probe_fn
        self._ocr_fn = ocr_fn
        self._pressure_fn = pressure_fn or resources.assess_resource_pressure
        self._hwnd_check_fn = hwnd_check_fn
        self.measurement_mode = measurement_mode
        self._private_mode = bool(private_mode)
        self._frame_guard = frame_guard
        self._password_rects_fn = password_rects_fn
        self._rect_refresh_s = float(rect_refresh_s)
        self._rect_max_age_s = float(rect_max_age_s)
        self._mask_pad = int(mask_pad)
        self._rect_cache = _PasswordRectCache()
        self._prev_thumb: bytes | None = None
        self._prev_pressure_level = "normal"
        self._last_ai_mono = 0.0
        self._last_event: ChangeEvent | None = None
        self._session_start_mono = time.monotonic()
        self._ai_ticks = 0
        self._diff_ms_total = 0.0
        self._diff_count = 0
        self._sensitive_blocks = 0
        self._privacy_blackouts = 0
        self._last_privacy_reason = ""
        self._window_mismatches = 0
        self._paused_critical_ticks = 0
        self._last_perception_ms = 0.0
        self._last_delivery_latency_ms = 0.0
        self._last_safe_meta: dict[str, Any] | None = None
        self._consumer_deliveries = 0
        self._active_task = False

    def request_post_action(self) -> None:
        """Bypass duplicate suppression once so the next fresh frame verifies an action."""
        self.change_gate.request_post_action()

    def notify_uia_change(self, tag: str = "") -> None:
        """Request semantic observation on UIA change even with minor pixel delta."""
        self.change_gate.notify_uia_change(tag)

    def set_active_task(self, active: bool) -> None:
        self._active_task = bool(active)

    def reset_state(self) -> None:
        self._prev_thumb = None
        self._last_event = None
        self._session_start_mono = time.monotonic()
        self._last_delivery_latency_ms = 0.0
        self._last_safe_meta = None
        self._consumer_deliveries = 0
        self._rect_cache.invalidate()
        self._last_privacy_reason = ""
        self.change_gate.reset()
        self.buffer.clear()

    def last_event(self) -> ChangeEvent | None:
        return self._last_event

    def step(
        self,
        *,
        killswitch: Any = None,
        force_perceive: bool = False,
        post_action: bool = False,
        deliver_only: bool = False,
        now_mono: float | None = None,
    ) -> ChangeEvent | None:
        """Process at most one latest buffered frame (non-blocking, ChangeGate-filtered, fail-closed)."""
        if killswitch is not None and bool(getattr(killswitch, "stopped", False)):
            self._last_safe_meta = None
            self.buffer.clear()
            return None
        now = time.monotonic() if now_mono is None else now_mono
        pressure = self._pressure_fn()
        rates = choose_adaptive_rates(pressure, active_task=self._active_task, tuning=self.tuning)
        self._prev_pressure_level = rates["level"]
        self.buffer.set_max_frames(rates["max_frames"])

        frame: CapturedFrame | None = self.buffer.pop_latest(max_age_ms=self.tuning.max_frame_age_ms, now_mono=now)
        if frame is None:
            # Timer/poll-driven heartbeat using ONLY last safe metadata (zero new pixels fabricated).
            if rates["ai_paused"] or self._last_safe_meta is None:
                return None
            if not self.change_gate.is_heartbeat_due(now):
                return None
            meta = self._last_safe_meta
            hb_hwnd = int(meta["hwnd"])
            hb_proc = str(meta["proc"])
            hb_title = str(meta["title"])
            if self._hwnd_check_fn is not None and hb_hwnd > 0:
                exists, live_title, live_proc, _box, _min = self._hwnd_check_fn(hb_hwnd)
                if not exists:
                    self._last_safe_meta = None
                    return None
                hb_title = str(live_title or hb_title)
                hb_proc = str(live_proc or hb_proc)
            if is_sensitive_window(hb_title, process_name=hb_proc):
                self._sensitive_blocks += 1
                self._last_safe_meta = None
                self.change_gate.record_sensitive_block()
                self.buffer.clear()
                ev_blk = ChangeEvent(
                    seq=int(meta["seq"]), ts_mono=now, hwnd=hb_hwnd, proc=hb_proc, title="",
                    change_score=0.0, roi_box=None, source="blocked_sensitive", pressure_level=rates["level"],
                    gate_reason="sensitive_blocked", baseline_reset=True,
                    capture_ts_mono=float(meta["capture_ts_mono"]), delivery_ts_mono=now,
                    is_cached_heartbeat=True,
                )
                self._last_event = ev_blk
                return ev_blk
            if self._hwnd_check_fn is not None and hb_hwnd > 0 and self.target is not None and self.target.kind == "window":
                if self.target.expected_proc and hb_proc and hb_proc.lower() != self.target.expected_proc.lower():
                    self._window_mismatches += 1
                    self._last_safe_meta = None
                    return None
                if self.target.expected_title_substr and hb_title and self.target.expected_title_substr.lower() not in hb_title.lower():
                    self._window_mismatches += 1
                    self._last_safe_meta = None
                    return None
            hb_dec = self.change_gate.emit_heartbeat(now_mono=now)
            if hb_dec is None:
                return None
            cap_ts = float(meta["capture_ts_mono"])
            deliv_lat_ms = max(0.0, (now - cap_ts) * 1000.0) if cap_ts > 0 else 0.0
            self._last_delivery_latency_ms = deliv_lat_ms
            self._consumer_deliveries += 1
            ev_hb = ChangeEvent(
                seq=int(meta["seq"]),
                ts_mono=now,
                hwnd=hb_hwnd,
                proc=hb_proc,
                title=hb_title[:80],
                change_score=0.0,
                roi_box=None,
                source="heartbeat",
                pressure_level=rates["level"],
                gate_reason="heartbeat",
                frame_delivery_latency_ms=round(deliv_lat_ms, 2),
                gate_processing_ms=hb_dec.processing_ms,
                capture_ts_mono=cap_ts,
                delivery_ts_mono=now,
                is_cached_heartbeat=True,
            )
            self._last_event = ev_hb
            return ev_hb
        try:
            # Strict safety checks before reading pixels or running AI/OCR.
            if is_sensitive_window(frame.title, process_name=frame.proc):
                self._sensitive_blocks += 1
                self._prev_thumb = None
                self._last_safe_meta = None
                self.change_gate.record_sensitive_block()
                self.buffer.clear()
                ev = ChangeEvent(
                    seq=frame.seq, ts_mono=now, hwnd=frame.hwnd, proc=frame.proc, title="",
                    change_score=0.0, roi_box=None, source="blocked_sensitive", pressure_level=rates["level"],
                    gate_reason="sensitive_blocked", baseline_reset=True,
                )
                self._last_event = ev
                return ev

            if self.target is not None and self.target.kind == "window":
                if self.target.hwnd and frame.hwnd and int(frame.hwnd) != int(self.target.hwnd):
                    self._window_mismatches += 1
                    return None
                if self.target.expected_proc and frame.proc and frame.proc.lower() != self.target.expected_proc.lower():
                    self._window_mismatches += 1
                    return None

            if frame.blacked_out:
                self._privacy_blackouts += 1
                self._sensitive_blocks += 1
                self._prev_thumb = None
                self._last_safe_meta = None
                self.change_gate.record_sensitive_block()
                self.buffer.clear()
                self._last_privacy_reason = frame.privacy_reason or "blacked_out"
                ev = ChangeEvent(
                    seq=frame.seq, ts_mono=now, hwnd=frame.hwnd, proc=frame.proc, title="",
                    change_score=0.0, roi_box=None, source="blocked_sensitive", pressure_level=rates["level"],
                    blacked_out=True, privacy_reason=self._last_privacy_reason,
                    gate_reason="sensitive_blocked", baseline_reset=True,
                )
                self._last_event = ev
                return ev

            is_private = bool(self._private_mode or (self.target is not None and self.target.private_mode))
            if is_private or self._frame_guard is not None or self._password_rects_fn is not None:
                raw_img = frame.image
                if raw_img is not None:
                    masked_img, blacked_out, _mcount, p_reason = apply_privacy_mask(
                        raw_img,
                        hwnd=frame.hwnd,
                        origin=(frame.origin_x, frame.origin_y),
                        scale=frame.mask_scale,
                        pad=self._mask_pad,
                        private_mode=is_private,
                        password_rects_fn=self._password_rects_fn,
                        frame_guard=self._frame_guard,
                        rect_cache=self._rect_cache,
                        rect_refresh_s=self._rect_refresh_s,
                        rect_max_age_s=self._rect_max_age_s,
                        now_mono=now,
                    )
                    frame.image = masked_img
                    if masked_img is not raw_img and hasattr(raw_img, "close"):
                        try:
                            raw_img.close()
                        except Exception:
                            pass
                    if blacked_out:
                        self._privacy_blackouts += 1
                        self._sensitive_blocks += 1
                        self._prev_thumb = None
                        self._last_safe_meta = None
                        self._last_privacy_reason = p_reason
                        ev = ChangeEvent(
                            seq=frame.seq, ts_mono=now, hwnd=frame.hwnd, proc=frame.proc, title="",
                            change_score=0.0, roi_box=None, source="blocked_sensitive", pressure_level=rates["level"],
                            blacked_out=True, privacy_reason=p_reason,
                        )
                        self._last_event = ev
                        return ev
                    self._last_privacy_reason = ""
                elif is_private or self._frame_guard is not None:
                    self._privacy_blackouts += 1
                    self._sensitive_blocks += 1
                    self._prev_thumb = None
                    self._last_privacy_reason = "frame_missing"
                    ev = ChangeEvent(
                        seq=frame.seq, ts_mono=now, hwnd=frame.hwnd, proc=frame.proc, title="",
                        change_score=0.0, roi_box=None, source="blocked_sensitive", pressure_level=rates["level"],
                        blacked_out=True, privacy_reason="frame_missing",
                    )
                    self._last_event = ev
                    return ev

            # Evaluate frame through Freefall-inspired ChangeGate (160x90 thumb + tile ratio + dHash + hysteresis).
            min_interval = (1.0 / max(0.1, float(rates["ai_fps"]))) if not rates["ai_paused"] else 1e9
            t_d0 = time.perf_counter()
            img_for_gate = downscale_for_ai(frame.image, max_edge=int(rates.get("max_image_edge", self.tuning.max_ai_image_edge)))
            gate_dec = self.change_gate.evaluate(
                seq=frame.seq,
                ts_mono=frame.ts_mono,
                image=img_for_gate,
                width=frame.width,
                height=frame.height,
                hwnd=frame.hwnd,
                proc=frame.proc,
                title=frame.title,
                sensitive=False,
                resource_paused=bool(rates["ai_paused"]),
                force_post_action=bool(force_perceive or post_action),
                min_interval_s=min_interval,
                now_mono=now,
            )
            if img_for_gate is not frame.image and hasattr(img_for_gate, "close"):
                try:
                    img_for_gate.close()
                except Exception:
                    pass
            self._diff_ms_total += (time.perf_counter() - t_d0) * 1000.0
            self._diff_count += 1
            self._last_delivery_latency_ms = gate_dec.delivery_latency_ms
            score = gate_dec.change_score
            roi = gate_dec.roi_box

            if rates["ai_paused"] or gate_dec.reason == "resource_paused":
                self._paused_critical_ticks += 1
                ev = ChangeEvent(
                    seq=frame.seq, ts_mono=now, hwnd=frame.hwnd, proc=frame.proc, title=frame.title[:80],
                    change_score=score, roi_box=roi, source="paused_critical", pressure_level=rates["level"],
                    gate_reason="resource_paused", region_change_ratio=gate_dec.region_change_ratio,
                    phash_distance=gate_dec.phash_distance, frame_delivery_latency_ms=gate_dec.delivery_latency_ms,
                    gate_processing_ms=gate_dec.processing_ms, baseline_reset=gate_dec.baseline_reset,
                )
                self._last_event = ev
                return ev

            if not gate_dec.accepted:
                if deliver_only:
                    return None
                ev = ChangeEvent(
                    seq=frame.seq, ts_mono=now, hwnd=frame.hwnd, proc=frame.proc, title=frame.title[:80],
                    change_score=score, roi_box=roi, source="none", pressure_level=rates["level"],
                    gate_reason="", region_change_ratio=gate_dec.region_change_ratio,
                    phash_distance=gate_dec.phash_distance, frame_delivery_latency_ms=gate_dec.delivery_latency_ms,
                    gate_processing_ms=gate_dec.processing_ms, baseline_reset=gate_dec.baseline_reset,
                )
                self._last_event = ev
                return ev

            t_p0 = time.perf_counter()
            source = "none"
            raw_text = ""
            if self._uia_probe_fn is not None and frame.hwnd:
                pr = self._uia_probe_fn(frame.hwnd) or {}
                if pr.get("ok") and str(pr.get("text") or "").strip():
                    source = "uia"
                    raw_text = str(pr.get("text") or "")[:1200]
            if not raw_text and self._ocr_fn is not None:
                ocr_r = self._ocr_fn() or {}
                if ocr_r.get("ok") and str(ocr_r.get("text") or "").strip():
                    source = "ocr"
                    raw_text = str(ocr_r.get("text") or "")[:1200]
            fenced = fence_untrusted_text(f"live_vision:{source}", raw_text) if raw_text else ""
            p_ms = round((time.perf_counter() - t_p0) * 1000.0, 2)
            self._last_ai_mono = now
            self._ai_ticks += 1
            self._consumer_deliveries += 1
            self._last_perception_ms = p_ms
            # Retain lightweight safe metadata ONLY (zero raw pixels) for idle cached heartbeats.
            self._last_safe_meta = {
                "seq": int(frame.seq),
                "capture_ts_mono": float(frame.ts_mono),
                "hwnd": int(frame.hwnd),
                "proc": str(frame.proc),
                "title": str(frame.title),
            }

            ev = ChangeEvent(
                seq=frame.seq,
                ts_mono=now,
                hwnd=frame.hwnd,
                proc=frame.proc,
                title=frame.title[:80],
                change_score=score,
                roi_box=roi,
                source=source,
                popup_detected=_looks_like_popup(raw_text),
                fenced_text=fenced,
                plain_text=raw_text,
                perception_ms=p_ms,
                pressure_level=rates["level"],
                gate_reason=gate_dec.reason,
                region_change_ratio=gate_dec.region_change_ratio,
                phash_distance=gate_dec.phash_distance,
                frame_delivery_latency_ms=gate_dec.delivery_latency_ms,
                gate_processing_ms=gate_dec.processing_ms,
                baseline_reset=gate_dec.baseline_reset,
                capture_ts_mono=float(frame.ts_mono),
                delivery_ts_mono=now,
                is_cached_heartbeat=False,
            )
            self._last_event = ev
            return ev
        finally:
            frame.release()

    def snapshot_metrics(self) -> dict[str, Any]:
        buf_stats = self.buffer.stats()
        gate_stats = self.change_gate.snapshot_metrics()
        elapsed = max(0.001, time.monotonic() - self._session_start_mono)
        cap_fps = round(buf_stats["captured_count"] / elapsed, 2)
        deliv_fps = round(gate_stats["change_gate_accepted"] / elapsed, 2)
        avg_diff = round(self._diff_ms_total / self._diff_count, 3) if self._diff_count else 0.0
        return {
            "measurement_mode": self.measurement_mode,
            "pressure_level": self._prev_pressure_level,
            "active_task": self._active_task,
            "ai_ticks": self._ai_ticks,
            "perception_consumer_callbacks": self._consumer_deliveries,
            "diff_avg_ms": avg_diff,
            "last_perception_ms": self._last_perception_ms,
            "perception_inference_latency_ms": self._last_perception_ms,
            "frame_delivery_latency_ms": round(self._last_delivery_latency_ms, 2),
            "capture_fps": cap_fps,
            "perception_delivery_fps": deliv_fps,
            "native_frames_received": buf_stats["captured_count"],
            "native_frames_dropped": buf_stats["dropped_count"],
            "sensitive_blocks": self._sensitive_blocks,
            "privacy_blackouts": self._privacy_blackouts,
            "last_privacy_reason": self._last_privacy_reason,
            "window_mismatches": self._window_mismatches,
            "paused_critical_ticks": self._paused_critical_ticks,
            **gate_stats,
            **buf_stats,
        }


def _strip_untrusted_fence(text: str) -> str:
    lines = [ln for ln in str(text or "").splitlines() if not _FENCE_LINE_RE.match(ln.strip())]
    return "\n".join(lines).strip()


def record_vision_observation(
    memory: Any,
    event: ChangeEvent | None,
    *,
    state: dict[str, Any] | None = None,
    min_interval_s: float = 15.0,
    popup_debounce_s: float = 3.0,
    max_summary_chars: int = 180,
    now_mono: float | None = None,
) -> tuple[bool, str, int | None]:
    """Persist a privacy-gated, scrubbed, throttled visual observation summary into SQLite episodes.

    Never stores raw frames, screenshots, fence markers, sensitive windows, or secrets.
    """
    if memory is None:
        return False, "no_memory", None
    if event is None:
        return False, "no_event", None
    if event.source not in {"uia", "ocr"}:
        return False, f"ignored_source:{event.source}", None
    if str(event.pressure_level or "").lower() == "critical":
        return False, "paused_critical", None
    if getattr(event, "blacked_out", False):
        return False, "blocked_sensitive", None
    if is_sensitive_window(event.title, process_name=event.proc):
        return False, "blocked_sensitive", None

    raw = event.plain_text if event.plain_text else _strip_untrusted_fence(event.fenced_text)
    if not str(raw or "").strip():
        return False, "empty_text", None

    from . import memory_writer
    from .memory import is_sensitive_memory

    if is_sensitive_memory(event.title, raw) or _SENSITIVE_TEXT_RE.search(raw):
        return False, "blocked_sensitive", None

    cleaned, _flags = sanitize_untrusted_text(raw, max_chars=400)
    scrubbed = scrub_audit_detail(cleaned, max_chars=400)
    summary = re.sub(r"\s+", " ", scrubbed).strip()
    if not summary:
        return False, "empty_text", None
    cap = max(40, min(300, int(max_summary_chars)))
    if len(summary) > cap:
        summary = summary[: cap - 1].rstrip() + "…"

    proc_lbl = scrub_secrets(re.sub(r"\s+", " ", (event.proc or "desktop").strip()))[:40] or "desktop"
    title_lbl = scrub_secrets(re.sub(r"\s+", " ", (event.title or "").strip()))[:60]
    cmd = f"{_VISION_PREFIX}{proc_lbl}:{title_lbl}" if title_lbl else f"{_VISION_PREFIX}{proc_lbl}"
    now = time.monotonic() if now_mono is None else float(now_mono)
    digest = hashlib.sha1(summary.lower().encode("utf-8", "replace")).hexdigest()[:12]
    dedup_key = (int(event.hwnd or 0), proc_lbl.lower(), title_lbl.lower(), digest)

    if state is not None:
        if state.get("last_key") == dedup_key:
            return False, "duplicate", None
        last_ts = float(state.get("last_write_mono", -1e9))
        cooldown = float(popup_debounce_s) if event.popup_detected else float(min_interval_s)
        if (now - last_ts) < cooldown:
            return False, "throttled", None

    try:
        row_id = memory_writer.write_episode(memory, cmd, summary, app=_VISION_APP)
    except Exception:
        return False, "write_failed", None
    if row_id is None:
        return False, "write_failed", None
    if state is not None:
        state["last_key"] = dedup_key
        state["last_write_mono"] = now
    return True, "stored", row_id


def recall_vision_observations(
    memory: Any,
    query: str = "",
    *,
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Retrieve recent scrubbed live-vision observations using existing FTS5 / episode storage."""
    if memory is None:
        return []
    from . import memory_writer

    cap = max(1, min(20, int(limit or 5)))
    q = str(query or "").strip()
    out: list[dict[str, Any]] = []
    if q:
        for it in memory_writer.retrieve_relevant(memory, q, limit=30):
            title = str(it.get("title") or "")
            if it.get("layer") == "episode" and title.lower().startswith(_VISION_PREFIX):
                out.append({
                    "id": str(it.get("id") or ""),
                    "title": scrub_secrets(title),
                    "body": scrub_secrets(str(it.get("body") or "")),
                    "app": _VISION_APP,
                    "source": str(it.get("source") or "tool_verified"),
                    "score": float(it.get("score") or 0.0),
                })
                if len(out) >= cap:
                    return out
        q_toks = set(re.findall(r"[a-z0-9_]{3,}", q.lower()))
        if not out and q_toks:
            for cmd, body, app in reversed(memory.recent_episodes(limit=80)):
                if (app or "").lower() != _VISION_APP and not (cmd or "").lower().startswith(_VISION_PREFIX):
                    continue
                hay = set(re.findall(r"[a-z0-9_]{3,}", f"{cmd} {body}".lower()))
                ov = len(q_toks & hay)
                if ov > 0:
                    out.append({
                        "id": "",
                        "title": scrub_secrets(str(cmd)),
                        "body": scrub_secrets(str(body)),
                        "app": _VISION_APP,
                        "source": "tool_verified",
                        "score": float(ov),
                    })
                    if len(out) >= cap:
                        break
        return out

    for cmd, body, app in reversed(memory.recent_episodes(limit=min(200, max(20, cap * 8)))):
        if (app or "").lower() != _VISION_APP and not (cmd or "").lower().startswith(_VISION_PREFIX):
            continue
        out.append({
            "id": "",
            "title": scrub_secrets(str(cmd)),
            "body": scrub_secrets(str(body)),
            "app": _VISION_APP,
            "source": "tool_verified",
            "score": 0.0,
        })
        if len(out) >= cap:
            break
    return out
