"""Visual targeting fusion, ambiguity detection, sensitive-window guard, and post-click verification.

Worker contract:
- Goal: Fuse UIA + OCR candidates, catch duplicate/ambiguous controls before clicking,
  guard cloud-vision icon fallback against sensitive windows, and verify click outcomes.
- Inputs: Candidate dicts from screen_find collectors, foreground window title, MAD snapshots, optional AeroBrain.
- Outputs: TargetDecision ('hit' | 'ambiguous' | 'miss'), VisualCandidate, or verification tuple.
- Constraints: Pure analysis + optional read-only single-shot vision query; NEVER clicks or posts OS input;
  NEVER captures/sends cloud screenshots for password/login/OTP/banking windows.
- Failure cases: Missing PIL/mss or malformed vision JSON degrades cleanly to miss/unmeasurable.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from PIL import Image

_SENSITIVE_WINDOW_RE = re.compile(
    r"(?:\bpassword\b|\bpasswd\b|\bpasscode\b|\bpassphrase\b|\b1password\b|\bbitwarden\b|\bkeepass\b|\blastpass\b|"
    r"\bsign\s+in\b|\blog\s+in\b|\blogin\b|\botp\b|\b2fa\b|\bmfa\b|\btwo[- ]factor\b|\bauthenticator\b|"
    r"\bupi\b|\bnet\s*banking\b|\bbanking\b|\bbank\s+account\b|\bhdfc\b|\bicici\b|\bsbi\b|"
    r"\bpaytm\b|\bphonepe\b|\bgpay\b|\baadhaar\b|\bcheckout\b|\bpayment\b|\bcredit\s+card\b|\bdebit\s+card\b|\bcvv\b|"
    r"\.env\b|\bsecret\b|\bapi[\s_-]*key\b|\baccess[\s_-]*token\b|\bprivate\s+key\b|"
    r"\bwallet\b|\bseed\s+phrase\b|\brecovery\s+phrase\b|\bincognito\b|\binprivate\b|\bmetamask\b)",
    re.I,
)

_SENSITIVE_PROCESS_RE = re.compile(
    r"(?:keepass|1password|bitwarden|lastpass|dashlane|enpass|authy)",
    re.I,
)


@dataclass(slots=True)
class VisualCandidate:
    x: int
    y: int
    w: int
    h: int
    label: str
    source: str  # "uia" | "ocr" | "fused" | "vision"
    score: float
    control_type: str = ""
    uia_agree: bool = False
    ocr_agree: bool = False

    @property
    def area(self) -> int:
        return max(1, int(self.w) * int(self.h))


@dataclass(slots=True)
class TargetDecision:
    status: str  # "hit" | "ambiguous" | "miss"
    best: VisualCandidate | None
    candidates: list[VisualCandidate]
    reason: str = ""


def _dist(a: VisualCandidate, b: VisualCandidate) -> float:
    return math.hypot(float(a.x - b.x), float(a.y - b.y))


def _to_candidate(item: dict[str, Any] | VisualCandidate, default_source: str) -> VisualCandidate | None:
    if isinstance(item, VisualCandidate):
        return item
    if not isinstance(item, dict):
        return None
    try:
        x = int(item["x"])
        y = int(item["y"])
        w = max(8, int(item.get("w") or 24))
        h = max(8, int(item.get("h") or 24))
        score = float(item.get("score") or 0.0)
    except (KeyError, TypeError, ValueError):
        return None
    if score <= 0.0:
        return None
    src = str(item.get("source") or default_source).strip().lower()
    lbl = " ".join(str(item.get("label") or "").split()).strip()
    ct = str(item.get("control_type") or item.get("type") or "").strip()
    return VisualCandidate(
        x=x,
        y=y,
        w=w,
        h=h,
        label=lbl,
        source=src,
        score=min(1.0, score),
        control_type=ct,
        uia_agree=(src in {"uia", "fused"}),
        ocr_agree=(src in {"ocr", "fused"}),
    )


def _dedupe_same_source(items: list[VisualCandidate], *, dist_px: float = 24.0) -> list[VisualCandidate]:
    ordered = sorted(items, key=lambda c: (c.score, -c.area), reverse=True)
    kept: list[VisualCandidate] = []
    for cand in ordered:
        if any(_dist(cand, ex) <= dist_px for ex in kept):
            continue
        kept.append(cand)
    return kept


def fuse_candidates(
    uia_cands: list[dict[str, Any] | VisualCandidate],
    ocr_cands: list[dict[str, Any] | VisualCandidate],
    *,
    merge_dist_px: float = 28.0,
    fusion_boost: float = 0.10,
    max_items: int = 12,
) -> list[VisualCandidate]:
    """Merge UIA + OCR candidates, boosting score when both agree within merge_dist_px."""
    u_list = _dedupe_same_source(
        [c for raw in (uia_cands or []) if (c := _to_candidate(raw, "uia")) is not None]
    )
    o_list = _dedupe_same_source(
        [c for raw in (ocr_cands or []) if (c := _to_candidate(raw, "ocr")) is not None]
    )
    fused: list[VisualCandidate] = []
    used_ocr: set[int] = set()

    for u in u_list:
        best_idx = -1
        best_d = merge_dist_px + 1.0
        for oi, o in enumerate(o_list):
            if oi in used_ocr:
                continue
            d = _dist(u, o)
            if d <= merge_dist_px and d < best_d:
                best_d = d
                best_idx = oi
        if best_idx >= 0:
            used_ocr.add(best_idx)
            o = o_list[best_idx]
            fused.append(
                VisualCandidate(
                    x=u.x,
                    y=u.y,
                    w=min(u.w, o.w) if u.w and o.w else max(u.w, o.w),
                    h=min(u.h, o.h) if u.h and o.h else max(u.h, o.h),
                    label=u.label or o.label,
                    source="fused",
                    score=min(1.0, max(u.score, o.score) + fusion_boost),
                    control_type=u.control_type,
                    uia_agree=True,
                    ocr_agree=True,
                )
            )
        else:
            fused.append(u)

    for oi, o in enumerate(o_list):
        if oi not in used_ocr:
            fused.append(o)

    fused.sort(key=lambda c: (round(c.score, 4), int(c.uia_agree and c.ocr_agree), -c.area), reverse=True)
    return fused[: max(1, int(max_items))]


def detect_ambiguity(
    candidates: list[VisualCandidate],
    *,
    min_score: float = 0.72,
    score_gap: float = 0.08,
    min_sep_px: float = 36.0,
    max_choices: int = 6,
) -> list[VisualCandidate]:
    """Return top ambiguous choices when >= 2 spatially distinct candidates score within score_gap."""
    if len(candidates) < 2:
        return []
    top = candidates[0]
    if top.score < min_score:
        return []
    floor = top.score - score_gap
    distinct: list[VisualCandidate] = [top]
    for cand in candidates[1:]:
        if cand.score < floor:
            break
        if all(_dist(cand, ex) > min_sep_px for ex in distinct):
            distinct.append(cand)
            if len(distinct) >= max(2, int(max_choices)):
                break
    return distinct if len(distinct) >= 2 else []


def decide_target(
    uia_cands: list[dict[str, Any] | VisualCandidate],
    ocr_cands: list[dict[str, Any] | VisualCandidate],
    *,
    min_score: float = 0.55,
    ambiguity_min_score: float = 0.72,
    score_gap: float = 0.08,
    min_sep_px: float = 36.0,
) -> TargetDecision:
    """Fuse UIA + OCR lists and classify into 'hit', 'ambiguous', or 'miss'."""
    fused = fuse_candidates(uia_cands, ocr_cands)
    usable = [c for c in fused if c.score >= min_score]
    if not usable:
        return TargetDecision("miss", None, [], reason="no_candidate_above_threshold")
    ambig = detect_ambiguity(
        usable,
        min_score=ambiguity_min_score,
        score_gap=score_gap,
        min_sep_px=min_sep_px,
    )
    if ambig:
        ambig.sort(key=lambda c: (c.y // 24, c.x))
        return TargetDecision("ambiguous", None, ambig, reason=f"{len(ambig)}_similar_controls")
    return TargetDecision("hit", usable[0], usable, reason=usable[0].source)


def is_sensitive_window(title: str, process_name: str = "") -> bool:
    """Block capture/cloud-vision for auth, password manager, OTP, banking, UPI, or secret windows."""
    if process_name and _SENSITIVE_PROCESS_RE.search(process_name):
        return True
    return bool(_SENSITIVE_WINDOW_RE.search(title or ""))


def scale_normalized_point(
    nx: float,
    ny: float,
    roi_rect: tuple[int, int, int, int],
) -> tuple[int, int] | None:
    """Map normalized 0..1000 coordinates into absolute screen pixel coordinates."""
    left, top, width, height = roi_rect
    if width <= 0 or height <= 0:
        return None
    if not (0.0 <= nx <= 1000.0 and 0.0 <= ny <= 1000.0):
        return None
    px = int(round(left + (nx / 1000.0) * width))
    py = int(round(top + (ny / 1000.0) * height))
    return px, py


def mask_password_rects(
    img: Image.Image,
    rects: list[dict[str, int]],
    *,
    origin: tuple[int, int] = (0, 0),
    scale: float = 1.0,
    pad: int = 4,
) -> Image.Image:
    """Draw solid #000000 over translated/scaled password rects on a copy of img (never mutates img)."""
    from PIL import Image as _Image, ImageDraw

    out = img.copy()
    if not rects:
        return out
    w_img, h_img = out.size
    if w_img <= 0 or h_img <= 0:
        return out
    try:
        ox = int(origin[0])
        oy = int(origin[1])
        s = float(scale)
        p = max(0, int(pad))
    except (IndexError, TypeError, ValueError):
        s = -1.0
        ox = oy = p = 0
    if not math.isfinite(s) or s <= 0.0:
        # Fail closed on invalid scale rather than risking misaligned password masking.
        if out.mode == "RGBA":
            return _Image.new("RGBA", out.size, (0, 0, 0, 255))
        if out.mode in {"1", "L", "I", "F", "P"}:
            return _Image.new(out.mode, out.size, 0)
        return _Image.new("RGB", out.size, (0, 0, 0))

    fill: Any = 0 if out.mode in {"1", "L", "I", "F", "P"} else "#000000"
    draw = ImageDraw.Draw(out)
    for rect in rects:
        if not isinstance(rect, dict):
            continue
        try:
            rx = int(rect["x"])
            ry = int(rect["y"])
            rw = int(rect["w"])
            rh = int(rect["h"])
        except (KeyError, TypeError, ValueError):
            continue
        if rw <= 0 or rh <= 0:
            continue
        raw_x0 = int(math.floor((rx - ox) * s)) - p
        raw_y0 = int(math.floor((ry - oy) * s)) - p
        raw_x1 = int(math.ceil((rx - ox + rw) * s)) + p
        raw_y1 = int(math.ceil((ry - oy + rh) * s)) + p
        if raw_x1 < 0 or raw_y1 < 0 or raw_x0 >= w_img or raw_y0 >= h_img:
            continue
        x0 = max(0, raw_x0)
        y0 = max(0, raw_y0)
        x1 = min(w_img - 1, raw_x1)
        y1 = min(h_img - 1, raw_y1)
        if x1 >= x0 and y1 >= y0:
            draw.rectangle((x0, y0, x1, y1), fill=fill)
    return out


def locate_icon_via_vision(
    query: str,
    *,
    brain: Any,
    fg_title: str,
    process_name: str = "",
    roi_rect: tuple[int, int, int, int] | None = None,
    capture_fn: Any = None,
    min_confidence: float = 0.65,
    timeout_s: float = 10.0,
) -> VisualCandidate | None:
    """Single-shot guarded vision lookup for icon-only targets (blocked on sensitive windows)."""
    q = " ".join((query or "").split()).strip()
    if not q or brain is None:
        return None
    if is_sensitive_window(fg_title, process_name=process_name):
        return None
    if capture_fn is None:
        from .screen_find import capture_roi_png

        capture_fn = capture_roi_png
    try:
        png_bytes, used_rect = capture_fn(roi_rect, max_width=960)
    except Exception:
        return None
    if not png_bytes or not used_rect:
        return None

    system = (
        "You are a precise UI element locator. Given a screenshot and a target description, "
        "locate the single best clickable control center using normalized coordinates (0 to 1000). "
        "Return JSON ONLY: {\"found\": true|false, \"x\": 0..1000, \"y\": 0..1000, \"confidence\": 0.0..1.0, \"label\": \"short name\"}."
    )
    prompt = f"Locate clickable target: {q}"
    try:
        parsed, _prov = brain.ask_json(
            prompt,
            system=system,
            image_png=png_bytes,
            max_tokens=140,
            timeout_s=timeout_s,
            task_type="vision",
        )
    except Exception:
        return None
    if not isinstance(parsed, dict) or not parsed.get("found"):
        return None
    try:
        nx = float(parsed.get("x"))
        ny = float(parsed.get("y"))
        conf = float(parsed.get("confidence") or 0.0)
    except (TypeError, ValueError):
        return None
    if conf < min_confidence:
        return None
    scaled = scale_normalized_point(nx, ny, used_rect)
    if scaled is None:
        return None
    lbl = " ".join(str(parsed.get("label") or q).split()).strip()[:60]
    return VisualCandidate(
        x=scaled[0],
        y=scaled[1],
        w=32,
        h=32,
        label=lbl,
        source="vision",
        score=min(1.0, conf),
        control_type="icon",
        uia_agree=False,
        ocr_agree=False,
    )


def verify_click_outcome(
    *,
    before_hwnd: int,
    after_hwnd: int,
    before_mad: Any,
    after_mad: Any,
    min_diff: float = 1.5,
) -> tuple[bool, str, float]:
    """Verify whether a click caused a foreground window switch or visible ROI pixel change."""
    if before_hwnd and after_hwnd and after_hwnd != before_hwnd:
        return True, "window_changed", 0.0
    if before_mad is None or after_mad is None:
        return False, "unmeasurable", 0.0
    try:
        from .screen_find import mean_abs_diff

        diff = float(mean_abs_diff(before_mad, after_mad))
    except Exception:
        return False, "unmeasurable", 0.0
    if diff >= min_diff:
        return True, "pixels_changed", diff
    return False, "no_change", diff
