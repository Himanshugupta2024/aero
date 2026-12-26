"""Aero 3.1 Wave 6 — Read-Only Voice Latency & Hinglish Diagnostics.

Strictly read-only over scrubbed utterances.jsonl rows:
- Never records microphone audio.
- Never silently switches microphone devices.
- Never fabricates missing latency samples or confidence scores.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from .brain import DEFAULT_HOME_DIR

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097f]")
_HINGLISH_MARKERS = re.compile(
    r"\b(?:karo|kholo|bhejo|dekho|chalo|mera|meri|uska|usse|kaise|kyu|nahi|bas|pehle|pale|aur|fir|phir|abhi|hua|kar|le|lo)\b",
    re.I,
)
_STAGE_FIELDS: tuple[str, ...] = (
    "wake_ms",
    "vad_ms",
    "stt_ms",
    "route_ms",
    "exec_ms",
    "verify_ms",
    "tts_first_ms",
    "total_ms",
)
_STAGE_FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "wake_ms": ("wake_ms", "wake_inference_ms"),
    "vad_ms": ("vad_ms", "vad_silence_end_ms"),
    "stt_ms": ("stt_ms",),
    "route_ms": ("route_ms",),
    "exec_ms": ("exec_ms",),
    "verify_ms": ("verify_ms",),
    "tts_first_ms": ("tts_first_ms", "tts_first_audio_ms"),
    "total_ms": ("total_ms", "total_to_audio_ms"),
}
_BOTTLENECK_HINTS: dict[str, str] = {
    "stt_ms": "Check Groq/network reachability and Whisper server load; avoid starting extra local models under constrained memory.",
    "route_ms": "Frequent LLM fallback slows routing; promote repeated Hinglish commands to deterministic aliases after review.",
    "exec_ms": "Inspect UIA/COM timeouts or browser window focus delays in the Error Center.",
    "vad_ms": "Review VAD hang-over/endpointing threshold if turns wait too long after speech stops.",
    "tts_first_ms": "Check Edge-TTS cooldowns or network latency before switching voice engines.",
    "wake_ms": "Verify sherpa-onnx wake engine is active and CPU pressure is not spiking.",
    "verify_ms": "Check whether slow postcondition probes can reuse cached window snapshots.",
    "total_ms": "Inspect the slowest individual stage (stt_ms / route_ms / exec_ms).",
}


def _pct(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, math.ceil((p / 100.0) * len(s)) - 1))
    return round(s[idx], 1)


def _detect_lang_bucket(text: str) -> str:
    raw = str(text or "")
    if _DEVANAGARI_RE.search(raw):
        return "hindi"
    if _HINGLISH_MARKERS.search(raw):
        return "hinglish"
    if raw.strip():
        return "english"
    return "unknown"


def analyze_utterance_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute honest p50/p95 stage latencies, bottleneck stage & language failure rates (zero transcript leakage)."""
    stage_vals: dict[str, list[float]] = {k: [] for k in _STAGE_FIELDS}
    lang_totals: Counter[str] = Counter()
    lang_failures: Counter[str] = Counter()
    status_counts: Counter[str] = Counter()
    stt_providers: Counter[str] = Counter()

    for r in rows or []:
        if not isinstance(r, dict):
            continue
        utt = str(r.get("utterance") or r.get("normalized_text") or "")
        lang = _detect_lang_bucket(utt)
        st = str(r.get("status") or ("ok" if r.get("ok", True) else "failed")).lower()
        ok = bool(r.get("ok", True)) and st not in {"not_understood", "unclear", "error", "failed", "ai_unavailable"}
        lang_totals[lang] += 1
        if not ok:
            lang_failures[lang] += 1
        status_counts[st] += 1
        metrics_d = r.get("metrics") if isinstance(r.get("metrics"), dict) else {}
        prov = str(r.get("stt_provider") or metrics_d.get("stt_provider") or "").strip().lower()
        if prov:
            stt_providers[prov] += 1

        lat = r.get("latency") if isinstance(r.get("latency"), dict) else (metrics_d or r)
        for sf in _STAGE_FIELDS:
            v = None
            for key in _STAGE_FIELD_ALIASES.get(sf, (sf,)):
                cand = lat.get(key)
                if cand is None and lat is not r:
                    cand = r.get(key)
                if cand is not None:
                    v = cand
                    break
            if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0:
                stage_vals[sf].append(float(v))

    stages: dict[str, dict[str, Any]] = {}
    bottleneck = ""
    bottleneck_p95 = -1.0
    for sf in _STAGE_FIELDS:
        vals = stage_vals[sf]
        p50 = _pct(vals, 50)
        p95 = _pct(vals, 95)
        stages[sf] = {"n": len(vals), "p50_ms": p50, "p95_ms": p95}
        if sf != "total_ms" and p95 is not None and p95 > bottleneck_p95:
            bottleneck_p95 = p95
            bottleneck = sf

    lang_breakdown = {
        lg: {
            "total": int(lang_totals[lg]),
            "failures": int(lang_failures[lg]),
            "failure_rate_pct": round(lang_failures[lg] / max(1, lang_totals[lg]) * 100.0, 1),
        }
        for lg in sorted(lang_totals.keys())
    }
    return {
        "rows_analyzed": len(rows or []),
        "stages": stages,
        "bottleneck_stage": bottleneck or None,
        "bottleneck_p95_ms": round(bottleneck_p95, 1) if bottleneck_p95 >= 0 else None,
        "recommendation": _BOTTLENECK_HINTS.get(bottleneck, "Insufficient latency samples to pinpoint a bottleneck."),
        "language_breakdown": lang_breakdown,
        "status_counts": dict(status_counts),
        "stt_providers": dict(stt_providers),
        "live_mic_recorded": False,
    }


def run_readonly_voice_report(
    *,
    path: Path | None = None,
    limit: int = 100,
    include_mic_probe: bool = True,
) -> dict[str, Any]:
    """Tail utterances.jsonl read-only and pair metrics with non-recording mic availability."""
    src = path or (DEFAULT_HOME_DIR / "utterances.jsonl")
    rows: list[dict[str, Any]] = []
    if src.is_file():
        try:
            lines = src.read_text(encoding="utf-8", errors="ignore").splitlines()[-max(1, int(limit)):]
            for ln in lines:
                if ln.strip():
                    obj = json.loads(ln)
                    if isinstance(obj, dict):
                        rows.append(obj)
        except Exception:
            rows = []
    rep = analyze_utterance_rows(rows)
    rep["source_exists"] = src.is_file()
    if include_mic_probe:
        from .cognitive.live_validation import probe_microphone_readonly

        rep["microphone"] = probe_microphone_readonly()
    return rep
