"""Freefall-inspired ChangeGate for Aero 3.0 continuous changed-frame streaming (Phase 8.3).

Combines lightweight pure-PIL visual signals (no numpy/cv2 dependency):
- Downscaled grayscale thumbnail (default 160x90)
- Tile-based changed-region ratio (8x5 = 40 tiles) ignoring tiny caret/clock shimmer
- 64-bit perceptual difference hash (dHash) for layout shifts
- Window identity (HWND/proc/title) & resolution-change baseline reset
- Configurable threshold with hysteresis, periodic heartbeat, UIA event trigger,
  and one-shot post-action forced observation bypass.

Event acceptance reasons:
- initial_frame
- visual_change
- major_layout_change
- window_change
- uia_change
- post_action
- heartbeat
- sensitive_blocked
- resource_paused
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

ACCEPTED_REASONS = frozenset({
    "initial_frame",
    "visual_change",
    "major_layout_change",
    "window_change",
    "uia_change",
    "post_action",
    "heartbeat",
    "sensitive_blocked",
    "resource_paused",
})


@dataclass(slots=True)
class GateConfig:
    thumb_size: tuple[int, int] = (160, 90)
    tile_grid: tuple[int, int] = (8, 5)
    pixel_delta_thresh: int = 16
    change_threshold: float = 0.04
    exit_threshold: float = 0.025  # Hysteresis lower bound to suppress borderline jitter
    region_threshold: float = 0.025  # Fraction of 40 tiles changed (1 tile = 0.025)
    tile_active_pixel_ratio: float = 0.12  # Tile must change >=12% pixels to ignore caret/clock noise
    major_layout_threshold: float = 0.30
    major_dhash_distance: float = 0.28  # >=18/64 bits flipped -> major layout shift
    noise_ignore_fraction: float = 0.008  # <0.8% total pixel delta w/ 0 active tiles = noise
    heartbeat_interval_s: float = 4.0  # Idle heartbeat 3-5s
    min_delivery_interval_s: float = 1.0  # Active steady-state delivery cap (~1 FPS)
    burst_min_interval_s: float = 0.25  # Short burst floor for major layout / window shifts
    max_frame_age_ms: float = 750.0
    max_image_edge: int = 1280


@dataclass(slots=True)
class GateDecision:
    accepted: bool
    reason: str  # Accepted reason from ACCEPTED_REASONS or suppression/rejection tag
    change_score: float = 0.0
    pixel_change_ratio: float = 0.0
    region_change_ratio: float = 0.0
    phash_distance: float = 0.0
    roi_box: tuple[int, int, int, int] | None = None
    baseline_reset: bool = False
    processing_ms: float = 0.0
    delivery_latency_ms: float = 0.0
    active_tiles: int = 0


def _compute_dhash64(gray_img: Any) -> int:
    """Compute 64-bit horizontal gradient difference hash (9x8 grayscale PIL image)."""
    small = gray_img.resize((9, 8))
    px = small.tobytes()
    bits = 0
    bit_idx = 0
    for y in range(8):
        row = y * 9
        for x in range(8):
            if px[row + x] > px[row + x + 1]:
                bits |= 1 << bit_idx
            bit_idx += 1
    return bits


def _hamming_norm(h1: int, h2: int) -> float:
    return (h1 ^ h2).bit_count() / 64.0


def _analyze_frame(
    img: Any,
    prev_bytes: bytes | None,
    prev_hash: int | None,
    cfg: GateConfig,
) -> tuple[bytes | None, int | None, float, float, float, int, tuple[int, int, int, int] | None]:
    """Return (thumb_bytes, dhash, pixel_ratio, region_ratio, phash_dist, active_tiles, roi_box)."""
    if img is None or not hasattr(img, "convert"):
        return prev_bytes, prev_hash, 0.0, 0.0, 0.0, 0, None
    tw, th = max(16, int(cfg.thumb_size[0])), max(16, int(cfg.thumb_size[1]))
    gx, gy = max(1, int(cfg.tile_grid[0])), max(1, int(cfg.tile_grid[1]))
    gray = img.convert("L").resize((tw, th))
    cur = gray.tobytes()
    cur_hash = _compute_dhash64(gray)
    if prev_bytes is None or len(prev_bytes) != len(cur) or prev_hash is None:
        return cur, cur_hash, 1.0, 1.0, 1.0, gx * gy, (0, 0, tw, th)

    thresh = max(1, int(cfg.pixel_delta_thresh))
    tile_w = max(1, tw // gx)
    tile_h = max(1, th // gy)
    tile_changed = [0] * (gx * gy)
    tile_totals = [0] * (gx * gy)
    changed = 0
    min_x, min_y = tw, th
    max_x, max_y = -1, -1

    for idx, (a, b) in enumerate(zip(prev_bytes, cur)):
        y, x = divmod(idx, tw)
        tx = min(gx - 1, x // tile_w)
        ty = min(gy - 1, y // tile_h)
        t_idx = ty * gx + tx
        tile_totals[t_idx] += 1
        if abs(a - b) >= thresh:
            changed += 1
            tile_changed[t_idx] += 1
            if x < min_x:
                min_x = x
            if x > max_x:
                max_x = x
            if y < min_y:
                min_y = y
            if y > max_y:
                max_y = y

    total_px = float(len(cur))
    pixel_ratio = changed / total_px
    active_tiles = 0
    for c_cnt, tot in zip(tile_changed, tile_totals):
        if tot > 0 and (c_cnt / float(tot)) >= cfg.tile_active_pixel_ratio:
            active_tiles += 1
    region_ratio = active_tiles / float(gx * gy)
    phash_dist = _hamming_norm(prev_hash, cur_hash)
    roi = (min_x, min_y, max_x + 1, max_y + 1) if max_x >= 0 else None
    return cur, cur_hash, round(pixel_ratio, 4), round(region_ratio, 4), round(phash_dist, 4), active_tiles, roi


def downscale_for_ai(img: Any, *, max_edge: int = 1280) -> Any:
    """Return img resized only when its longest edge exceeds max_edge (avoids full copies)."""
    if img is None or not hasattr(img, "size"):
        return img
    w, h = img.size
    lim = max(160, min(1920, int(max_edge)))
    if max(w, h) <= lim or max(w, h) <= 0:
        return img
    scale = lim / float(max(w, h))
    return img.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))))


class ChangeGate:
    """Stateful, thread-safe-friendly gate deciding which captured frames reach perception."""

    def __init__(self, config: GateConfig | None = None) -> None:
        self.config = config or GateConfig()
        self._prev_thumb: bytes | None = None
        self._prev_hash: int | None = None
        self._prev_window: tuple[int, str, str] | None = None  # (hwnd, proc_low, title)
        self._prev_dims: tuple[int, int] = (0, 0)
        self._last_seq: int = 0
        self._last_accepted_mono: float = 0.0
        self._in_change_state: bool = False
        self._post_action_pending: bool = False
        self._uia_change_pending: bool = False
        self._uia_change_tag: str = ""

        # Session telemetry
        self.accepted_count: int = 0
        self.suppressed_count: int = 0
        self.heartbeat_count: int = 0
        self.heartbeat_from_cache_count: int = 0
        self.post_action_count: int = 0
        self.uia_triggered_count: int = 0
        self.window_change_count: int = 0
        self.resize_reset_count: int = 0
        self.out_of_order_count: int = 0
        self.stale_discarded_count: int = 0
        self.sensitive_blocked_count: int = 0
        self.resource_paused_count: int = 0
        self.last_change_score: float = 0.0
        self.last_processing_ms: float = 0.0
        self._proc_ms_total: float = 0.0
        self._eval_count: int = 0
        self._reason_counts: dict[str, int] = {}

    def request_post_action(self) -> None:
        """Bypass ordinary duplicate suppression once for the next fresh non-sensitive frame."""
        self._post_action_pending = True

    def notify_uia_change(self, tag: str = "") -> None:
        """Trigger one semantic observation even without major pixel difference."""
        self._uia_change_pending = True
        self._uia_change_tag = str(tag or "")[:64]

    def reset_baseline(self) -> None:
        """Clear comparison baseline (used on resize, sensitive transition, or session restart)."""
        self._prev_thumb = None
        self._prev_hash = None
        self._prev_dims = (0, 0)
        self._in_change_state = False

    def reset_stats(self) -> None:
        self.accepted_count = 0
        self.suppressed_count = 0
        self.heartbeat_count = 0
        self.heartbeat_from_cache_count = 0
        self.post_action_count = 0
        self.uia_triggered_count = 0
        self.window_change_count = 0
        self.resize_reset_count = 0
        self.out_of_order_count = 0
        self.stale_discarded_count = 0
        self.sensitive_blocked_count = 0
        self.resource_paused_count = 0
        self.last_change_score = 0.0
        self.last_processing_ms = 0.0
        self._proc_ms_total = 0.0
        self._eval_count = 0
        self._reason_counts.clear()

    def reset(self) -> None:
        self.reset_baseline()
        self._prev_window = None
        self._last_seq = 0
        self._last_accepted_mono = 0.0
        self._post_action_pending = False
        self._uia_change_pending = False
        self._uia_change_tag = ""
        self.reset_stats()

    def is_heartbeat_due(self, now_mono: float | None = None) -> bool:
        """True when a safe baseline exists and heartbeat_interval_s has elapsed since last accept."""
        if self.config.heartbeat_interval_s <= 0:
            return False
        if self._prev_window is None or self._prev_thumb is None or self._last_accepted_mono <= 0:
            return False
        now = time.monotonic() if now_mono is None else float(now_mono)
        return (now - self._last_accepted_mono) >= self.config.heartbeat_interval_s

    def emit_heartbeat(self, now_mono: float | None = None) -> GateDecision | None:
        """Emit a cached-frame heartbeat without advancing seq or fabricating new visual content.

        Caller MUST re-verify sensitive-window status, KillSwitch, and window identity first.
        """
        t0 = time.perf_counter()
        now = time.monotonic() if now_mono is None else float(now_mono)
        if not self.is_heartbeat_due(now):
            return None
        self.heartbeat_from_cache_count += 1
        return self._finish(
            t0,
            accepted=True,
            reason="heartbeat",
            score=0.0,
            pixel_ratio=0.0,
            region_ratio=0.0,
            phash_dist=0.0,
            roi=None,
            baseline_reset=False,
            delivery_latency_ms=0.0,
            active_tiles=0,
            now_mono=now,
        )

    def record_sensitive_block(self) -> GateDecision:
        """Reset visual baseline on sensitive-window transition and record block telemetry."""
        self.reset_baseline()
        self.sensitive_blocked_count += 1
        self._reason_counts["sensitive_blocked"] = self._reason_counts.get("sensitive_blocked", 0) + 1
        return GateDecision(accepted=False, reason="sensitive_blocked", baseline_reset=True)

    def _finish(
        self,
        t0: float,
        *,
        accepted: bool,
        reason: str,
        score: float = 0.0,
        pixel_ratio: float = 0.0,
        region_ratio: float = 0.0,
        phash_dist: float = 0.0,
        roi: tuple[int, int, int, int] | None = None,
        baseline_reset: bool = False,
        delivery_latency_ms: float = 0.0,
        active_tiles: int = 0,
        now_mono: float = 0.0,
    ) -> GateDecision:
        p_ms = (time.perf_counter() - t0) * 1000.0
        self.last_processing_ms = round(p_ms, 3)
        self._proc_ms_total += p_ms
        self._eval_count += 1
        self.last_change_score = round(score, 4)
        self._reason_counts[reason] = self._reason_counts.get(reason, 0) + 1
        if accepted:
            self.accepted_count += 1
            if now_mono > 0:
                self._last_accepted_mono = now_mono
            if reason == "heartbeat":
                self.heartbeat_count += 1
            elif reason == "post_action":
                self.post_action_count += 1
            elif reason == "uia_change":
                self.uia_triggered_count += 1
            elif reason == "window_change":
                self.window_change_count += 1
        else:
            if reason not in {"out_of_order", "stale_frame", "sensitive_blocked", "resource_paused"}:
                self.suppressed_count += 1
        return GateDecision(
            accepted=accepted,
            reason=reason,
            change_score=round(score, 4),
            pixel_change_ratio=round(pixel_ratio, 4),
            region_change_ratio=round(region_ratio, 4),
            phash_distance=round(phash_dist, 4),
            roi_box=roi,
            baseline_reset=baseline_reset,
            processing_ms=round(p_ms, 3),
            delivery_latency_ms=round(delivery_latency_ms, 2),
            active_tiles=active_tiles,
        )

    def evaluate(
        self,
        *,
        seq: int,
        ts_mono: float,
        image: Any,
        width: int,
        height: int,
        hwnd: int = 0,
        proc: str = "",
        title: str = "",
        sensitive: bool = False,
        resource_paused: bool = False,
        force_post_action: bool = False,
        min_interval_s: float | None = None,
        now_mono: float | None = None,
    ) -> GateDecision:
        """Evaluate one timestamped frame and return an explicit acceptance/suppression decision."""
        t0 = time.perf_counter()
        now = time.monotonic() if now_mono is None else float(now_mono)
        delivery_lat_ms = max(0.0, (now - float(ts_mono)) * 1000.0) if ts_mono > 0 else 0.0

        if sensitive:
            self.reset_baseline()
            self.sensitive_blocked_count += 1
            return self._finish(
                t0,
                accepted=False,
                reason="sensitive_blocked",
                baseline_reset=True,
                delivery_latency_ms=delivery_lat_ms,
            )

        if seq > 0 and self._last_seq > 0 and seq <= self._last_seq:
            self.out_of_order_count += 1
            return self._finish(
                t0,
                accepted=False,
                reason="out_of_order",
                delivery_latency_ms=delivery_lat_ms,
            )

        if self.config.max_frame_age_ms > 0 and delivery_lat_ms > self.config.max_frame_age_ms:
            self.stale_discarded_count += 1
            return self._finish(
                t0,
                accepted=False,
                reason="stale_frame",
                delivery_latency_ms=delivery_lat_ms,
            )

        self._last_seq = max(self._last_seq, int(seq))
        cur_win = (int(hwnd or 0), str(proc or "").strip().lower(), str(title or "").strip())
        cur_dims = (max(0, int(width or 0)), max(0, int(height or 0)))

        window_changed = self._prev_window is not None and (
            cur_win[0] != self._prev_window[0]
            or cur_win[1] != self._prev_window[1]
            or (cur_win[2] and self._prev_window[2] and cur_win[2] != self._prev_window[2])
        )
        resized = self._prev_dims != (0, 0) and cur_dims != (0, 0) and cur_dims != self._prev_dims

        baseline_reset = False
        if resized:
            self.resize_reset_count += 1
            self._prev_thumb = None
            self._prev_hash = None
            baseline_reset = True

        prev_b = None if (window_changed or resized) else self._prev_thumb
        prev_h = None if (window_changed or resized) else self._prev_hash

        thumb, dhash, px_ratio, reg_ratio, ph_dist, active_tiles, roi = _analyze_frame(
            image, prev_b, prev_h, self.config
        )
        # Combined score favors real visual changes while keeping single-pixel noise suppressed.
        combined = round(max(px_ratio, reg_ratio * 1.25, ph_dist * 0.9 if active_tiles > 0 else 0.0), 4)
        is_initial = self._prev_window is None

        # Update baseline state immediately when initial/window/resize occurs, or when change accepted.
        self._prev_window = cur_win
        self._prev_dims = cur_dims

        post_act = bool(force_post_action or self._post_action_pending)
        uia_trig = bool(self._uia_change_pending)

        if resource_paused:
            self._prev_thumb = thumb
            self._prev_hash = dhash
            self.resource_paused_count += 1
            return self._finish(
                t0,
                accepted=False,
                reason="resource_paused",
                score=combined,
                pixel_ratio=px_ratio,
                region_ratio=reg_ratio,
                phash_dist=ph_dist,
                roi=roi,
                baseline_reset=baseline_reset,
                delivery_latency_ms=delivery_lat_ms,
                active_tiles=active_tiles,
            )

        elapsed_since_accept = (now - self._last_accepted_mono) if self._last_accepted_mono > 0 else 1e9
        steady_min = self.config.min_delivery_interval_s if min_interval_s is None else float(min_interval_s)

        # Priority 1: Forced post-action verification bypasses ordinary duplicate suppression once.
        if post_act:
            self._post_action_pending = False
            self._uia_change_pending = False
            self._prev_thumb = thumb
            self._prev_hash = dhash
            self._in_change_state = False
            return self._finish(
                t0, accepted=True, reason="post_action", score=combined,
                pixel_ratio=px_ratio, region_ratio=reg_ratio, phash_dist=ph_dist,
                roi=roi, baseline_reset=baseline_reset,
                delivery_latency_ms=delivery_lat_ms, active_tiles=active_tiles, now_mono=now,
            )

        # Priority 2: First frame of session always accepted.
        if is_initial:
            self._prev_thumb = thumb
            self._prev_hash = dhash
            return self._finish(
                t0, accepted=True, reason="initial_frame", score=1.0,
                pixel_ratio=1.0, region_ratio=1.0, phash_dist=1.0,
                roi=roi, baseline_reset=True,
                delivery_latency_ms=delivery_lat_ms, active_tiles=active_tiles, now_mono=now,
            )

        # Priority 3: Window identity change (HWND/process/title).
        if window_changed:
            self._uia_change_pending = False
            self._prev_thumb = thumb
            self._prev_hash = dhash
            self._in_change_state = False
            return self._finish(
                t0, accepted=True, reason="window_change", score=combined,
                pixel_ratio=px_ratio, region_ratio=reg_ratio, phash_dist=ph_dist,
                roi=roi, baseline_reset=True,
                delivery_latency_ms=delivery_lat_ms, active_tiles=active_tiles, now_mono=now,
            )

        # Priority 4: Resize resets comparison baseline cleanly.
        if resized:
            self._prev_thumb = thumb
            self._prev_hash = dhash
            self._in_change_state = False
            return self._finish(
                t0, accepted=True, reason="major_layout_change", score=combined,
                pixel_ratio=px_ratio, region_ratio=reg_ratio, phash_dist=ph_dist,
                roi=roi, baseline_reset=True,
                delivery_latency_ms=delivery_lat_ms, active_tiles=active_tiles, now_mono=now,
            )

        # Priority 5: Semantic UIA event triggers observation even with minimal pixel change.
        if uia_trig:
            self._uia_change_pending = False
            self._prev_thumb = thumb
            self._prev_hash = dhash
            return self._finish(
                t0, accepted=True, reason="uia_change", score=combined,
                pixel_ratio=px_ratio, region_ratio=reg_ratio, phash_dist=ph_dist,
                roi=roi, delivery_latency_ms=delivery_lat_ms, active_tiles=active_tiles, now_mono=now,
            )

        # Suppress tiny noise / blinking caret / clock shimmer (0 active tiles & small delta).
        is_noise = (
            px_ratio < self.config.noise_ignore_fraction
            and active_tiles == 0
            and ph_dist < 0.08
        )
        if not is_noise:
            # Major layout transition (allows short burst interval).
            if px_ratio >= self.config.major_layout_threshold or (ph_dist >= self.config.major_dhash_distance and active_tiles >= 2):
                if elapsed_since_accept >= self.config.burst_min_interval_s:
                    self._prev_thumb = thumb
                    self._prev_hash = dhash
                    self._in_change_state = True
                    return self._finish(
                        t0, accepted=True, reason="major_layout_change", score=combined,
                        pixel_ratio=px_ratio, region_ratio=reg_ratio, phash_dist=ph_dist,
                        roi=roi, delivery_latency_ms=delivery_lat_ms, active_tiles=active_tiles, now_mono=now,
                    )

            # Significant visual or localized text/region change with hysteresis.
            enter_hit = (
                combined >= self.config.change_threshold
                or reg_ratio >= self.config.region_threshold
            )
            stay_hit = self._in_change_state and combined >= self.config.exit_threshold
            if enter_hit or stay_hit:
                if elapsed_since_accept >= steady_min:
                    self._prev_thumb = thumb
                    self._prev_hash = dhash
                    self._in_change_state = True
                    return self._finish(
                        t0, accepted=True, reason="visual_change", score=combined,
                        pixel_ratio=px_ratio, region_ratio=reg_ratio, phash_dist=ph_dist,
                        roi=roi, delivery_latency_ms=delivery_lat_ms, active_tiles=active_tiles, now_mono=now,
                    )
                return self._finish(
                    t0, accepted=False, reason="rate_limited", score=combined,
                    pixel_ratio=px_ratio, region_ratio=reg_ratio, phash_dist=ph_dist,
                    roi=roi, delivery_latency_ms=delivery_lat_ms, active_tiles=active_tiles,
                )

        # Hysteresis exit when frame settles back below exit_threshold.
        if combined < self.config.exit_threshold:
            self._in_change_state = False

        # Priority 6: Periodic idle heartbeat frame so consumers verify liveness.
        if self.config.heartbeat_interval_s > 0 and elapsed_since_accept >= self.config.heartbeat_interval_s:
            self._prev_thumb = thumb
            self._prev_hash = dhash
            return self._finish(
                t0, accepted=True, reason="heartbeat", score=combined,
                pixel_ratio=px_ratio, region_ratio=reg_ratio, phash_dist=ph_dist,
                roi=roi, delivery_latency_ms=delivery_lat_ms, active_tiles=active_tiles, now_mono=now,
            )

        sup_reason = "noise_suppressed" if (is_noise and px_ratio > 0) else "duplicate_suppressed"
        return self._finish(
            t0, accepted=False, reason=sup_reason, score=combined,
            pixel_ratio=px_ratio, region_ratio=reg_ratio, phash_dist=ph_dist,
            roi=roi, delivery_latency_ms=delivery_lat_ms, active_tiles=active_tiles,
        )

    def snapshot_metrics(self) -> dict[str, Any]:
        total_gated = self.accepted_count + self.suppressed_count
        sup_ratio = round(self.suppressed_count / float(total_gated), 4) if total_gated > 0 else 0.0
        avg_ms = round(self._proc_ms_total / self._eval_count, 3) if self._eval_count else 0.0
        return {
            "change_gate_accepted": self.accepted_count,
            "change_gate_suppressed": self.suppressed_count,
            "suppression_ratio": sup_ratio,
            "heartbeat_frames": self.heartbeat_count,
            "heartbeat_from_cache": self.heartbeat_from_cache_count,
            "post_action_frames": self.post_action_count,
            "uia_triggered_frames": self.uia_triggered_count,
            "window_changes": self.window_change_count,
            "resize_resets": self.resize_reset_count,
            "gate_out_of_order_rejected": self.out_of_order_count,
            "gate_stale_discarded": self.stale_discarded_count,
            "gate_sensitive_blocked": self.sensitive_blocked_count,
            "gate_resource_paused": self.resource_paused_count,
            "frame_change_score": self.last_change_score,
            "change_gate_processing_ms": avg_ms,
            "reason_counts": dict(self._reason_counts),
        }
