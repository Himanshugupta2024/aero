"""Voice telemetry, headset echo-safety detection, and p50/p95 latency summary helpers.

Worker contract:
- Goal: Detect headset microphones for echo-safe mid-TTS barge-in, capture per-stage voice turn
  latencies, format compact [Perf] lines, and summarize p50/p95 metrics from utterances.jsonl.
- Inputs: Mic label string, monotonic timings, JSONL log path.
- Outputs: Boolean echo-gate decision, VoiceTurnMetrics dict, formatted line, summary dict.
- Constraints: Pure stdlib, zero side effects, tolerates legacy/corrupt JSONL lines without metrics.
- Failure cases: Missing file returns count=0 cleanly.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_HEADSET_MIC_RE = re.compile(
    r"(?:headset|headphone|earbud|buds|airpod|bluetooth|hands-free|\bbt\b|wh-\d|wf-\d)",
    re.I,
)


def is_headset_mic(label: str) -> bool:
    """Return True when active microphone label appears to be a live headset/earbud/Bluetooth device."""
    raw = str(label or "")
    # Never treat a fallback laptop mic whose label mentions an offline saved headset as a headset.
    cleaned = re.sub(r"\(\s*saved mic[^)]*\)", " ", raw, flags=re.I)
    if re.search(r"\b(?:offline|missing|fallback)\b", cleaned, re.I):
        return False
    return bool(_HEADSET_MIC_RE.search(cleaned))


def should_enable_tts_barge_in(mode: str, mic_label: str) -> bool:
    """Resolve barge_in_during_tts ('auto' | 'on' | 'off') against active microphone type."""
    m = (mode or "auto").strip().lower()
    if m in {"1", "on", "true", "yes"}:
        return True
    if m in {"0", "off", "false", "no"}:
        return False
    return is_headset_mic(mic_label)


@dataclass(slots=True)
class VoiceTurnMetrics:
    stt_ms: int = 0
    stt_provider: str = ""
    route_ms: int = 0
    exec_ms: int = 0
    tts_first_audio_ms: int = 0
    total_to_audio_ms: int = 0
    barge_in: bool = False
    sentences: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "stt_ms": max(0, int(self.stt_ms)),
            "stt_provider": str(self.stt_provider or ""),
            "route_ms": max(0, int(self.route_ms)),
            "exec_ms": max(0, int(self.exec_ms)),
            "tts_first_audio_ms": max(0, int(self.tts_first_audio_ms)),
            "total_to_audio_ms": max(0, int(self.total_to_audio_ms)),
            "barge_in": bool(self.barge_in),
            "sentences": max(0, int(self.sentences)),
        }


def format_metrics_line(m: VoiceTurnMetrics | dict[str, Any]) -> str:
    """Format one compact human-readable latency line for terminal diagnostics."""
    d = m.to_dict() if isinstance(m, VoiceTurnMetrics) else dict(m or {})
    prov = f"({d.get('stt_provider')})" if d.get("stt_provider") else ""
    bi = " barge_in=1" if d.get("barge_in") else ""
    return (
        f"[Perf] stt={int(d.get('stt_ms', 0))}ms{prov} "
        f"route={int(d.get('route_ms', 0))}ms "
        f"exec={int(d.get('exec_ms', 0))}ms "
        f"tts_1st={int(d.get('tts_first_audio_ms', 0))}ms "
        f"total={int(d.get('total_to_audio_ms', 0))}ms{bi}"
    )


def _percentile(values: list[int], pct: float) -> int:
    if not values:
        return 0
    xs = sorted(values)
    idx = min(len(xs) - 1, max(0, math.ceil((pct / 100.0) * len(xs)) - 1))
    return int(xs[idx])


def summarize_voice_latency(path: Path, *, limit: int = 50) -> dict[str, Any]:
    """Read last `limit` utterances.jsonl records carrying metrics and compute p50/p95 stats."""
    empty = {
        "count": 0,
        "stt_p50_ms": 0,
        "stt_p95_ms": 0,
        "route_p50_ms": 0,
        "exec_p50_ms": 0,
        "tts_first_p50_ms": 0,
        "total_p50_ms": 0,
        "total_p95_ms": 0,
        "barge_in_count": 0,
        "providers": {},
    }
    if not path or not path.is_file():
        return empty
    cap = max(1, min(500, int(limit)))
    dq: deque[dict[str, Any]] = deque(maxlen=cap)
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except Exception:
                    continue
                met = obj.get("metrics") if isinstance(obj, dict) else None
                if isinstance(met, dict):
                    dq.append(met)
    except OSError:
        return empty
    if not dq:
        return empty

    stt_vals: list[int] = []
    route_vals: list[int] = []
    exec_vals: list[int] = []
    tts_vals: list[int] = []
    total_vals: list[int] = []
    barge_in_count = 0
    providers: Counter[str] = Counter()

    for m in dq:
        try:
            stt_vals.append(max(0, int(m.get("stt_ms") or 0)))
            route_vals.append(max(0, int(m.get("route_ms") or 0)))
            exec_vals.append(max(0, int(m.get("exec_ms") or 0)))
            tts_vals.append(max(0, int(m.get("tts_first_audio_ms") or 0)))
            total_vals.append(max(0, int(m.get("total_to_audio_ms") or 0)))
            if m.get("barge_in"):
                barge_in_count += 1
            pv = str(m.get("stt_provider") or "").strip().lower()
            if pv:
                providers[pv] += 1
        except (TypeError, ValueError):
            continue

    if not total_vals:
        return empty
    return {
        "count": len(total_vals),
        "stt_p50_ms": _percentile(stt_vals, 50),
        "stt_p95_ms": _percentile(stt_vals, 95),
        "route_p50_ms": _percentile(route_vals, 50),
        "exec_p50_ms": _percentile(exec_vals, 50),
        "tts_first_p50_ms": _percentile(tts_vals, 50),
        "total_p50_ms": _percentile(total_vals, 50),
        "total_p95_ms": _percentile(total_vals, 95),
        "barge_in_count": barge_in_count,
        "providers": dict(providers),
    }
