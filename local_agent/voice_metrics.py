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
    intent_to_action_ms: int = 0
    llm_calls: int = 0
    audio_duration_s: float = 0.0
    stt_confidence: float | None = None
    llm_ms: int = 0
    verify_ms: int = 0
    model_used: str = ""
    verified: bool | None = None
    fallback_reason: str = ""
    audio_callback_delay_ms: float = 0.0
    audio_chunk_queue_depth: int = 0
    wake_inference_ms: float = 0.0
    wake_detection_latency_ms: float = 0.0
    vad_silence_end_ms: int = 0
    plan_ms: int = 0
    wake_to_ready_ms: int = 0
    device_reconnect_count: int = 0
    dropped_audio_chunks: int = 0
    wake_source: str = ""
    barge_in_cancel_ms: int = 0
    partial_to_final_ms: int = 0
    norm_ms: int = 0
    clarify_ms: int = 0
    obs_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "stt_ms": max(0, int(self.stt_ms)),
            "stt_provider": str(self.stt_provider or ""),
            "route_ms": max(0, int(self.route_ms)),
            "llm_ms": max(0, int(self.llm_ms)),
            "exec_ms": max(0, int(self.exec_ms)),
            "verify_ms": max(0, int(self.verify_ms)),
            "tts_first_audio_ms": max(0, int(self.tts_first_audio_ms)),
            "total_to_audio_ms": max(0, int(self.total_to_audio_ms)),
            "intent_to_action_ms": max(0, int(self.intent_to_action_ms)),
            "llm_calls": max(0, int(self.llm_calls)),
            "audio_duration_s": round(max(0.0, float(self.audio_duration_s)), 2),
            "stt_confidence": self.stt_confidence if self.stt_confidence is None else round(float(self.stt_confidence), 3),
            "barge_in": bool(self.barge_in),
            "sentences": max(0, int(self.sentences)),
        }
        if self.model_used:
            out["model_used"] = str(self.model_used)[:80]
        if self.verified is not None:
            out["verified"] = bool(self.verified)
        if self.fallback_reason:
            out["fallback_reason"] = str(self.fallback_reason)[:140]
        if self.audio_callback_delay_ms > 0:
            out["audio_callback_delay_ms"] = round(float(self.audio_callback_delay_ms), 2)
        if self.audio_chunk_queue_depth > 0:
            out["audio_chunk_queue_depth"] = max(0, int(self.audio_chunk_queue_depth))
        if self.wake_inference_ms > 0:
            out["wake_inference_ms"] = round(float(self.wake_inference_ms), 2)
        if self.wake_detection_latency_ms > 0:
            out["wake_detection_latency_ms"] = round(float(self.wake_detection_latency_ms), 2)
        if self.vad_silence_end_ms > 0:
            out["vad_silence_end_ms"] = max(0, int(self.vad_silence_end_ms))
        if self.plan_ms > 0:
            out["plan_ms"] = max(0, int(self.plan_ms))
        if self.wake_to_ready_ms > 0:
            out["wake_to_ready_ms"] = max(0, int(self.wake_to_ready_ms))
        if self.device_reconnect_count > 0:
            out["device_reconnect_count"] = max(0, int(self.device_reconnect_count))
        if self.dropped_audio_chunks > 0:
            out["dropped_audio_chunks"] = max(0, int(self.dropped_audio_chunks))
        if self.wake_source:
            out["wake_source"] = str(self.wake_source)[:24]
        for _k in ("barge_in_cancel_ms", "partial_to_final_ms", "norm_ms", "clarify_ms", "obs_ms"):
            _v = int(getattr(self, _k) or 0)
            if _v > 0:
                out[_k] = max(0, _v)
        return out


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


def summarize_voice_latency(path: Path, *, limit: int = 50, since_ts: float | None = None) -> dict[str, Any]:
    """Read last `limit` utterances.jsonl records carrying metrics and compute p50/p95 stats."""
    empty = {
        "count": 0,
        "stt_p50_ms": 0,
        "stt_p95_ms": 0,
        "route_p50_ms": 0,
        "route_p95_ms": 0,
        "llm_p50_ms": 0,
        "llm_p95_ms": 0,
        "exec_p50_ms": 0,
        "exec_p95_ms": 0,
        "verify_p50_ms": 0,
        "verify_p95_ms": 0,
        "intent_to_action_p50_ms": 0,
        "intent_to_action_p95_ms": 0,
        "tts_first_p50_ms": 0,
        "tts_first_p95_ms": 0,
        "total_p50_ms": 0,
        "total_p95_ms": 0,
        "barge_in_count": 0,
        "fallback_count": 0,
        "fallback_reasons": {},
        "verification_failed_count": 0,
        "providers": {},
        "stt_by_provider": {},
        "wake_det_p50_ms": 0,
        "wake_det_p95_ms": 0,
        "wake_inf_p50_ms": 0,
        "wake_inf_p95_ms": 0,
        "vad_p50_ms": 0,
        "vad_p95_ms": 0,
        "dropped_chunks_total": 0,
        "last_ts": 0.0,
        "last_wake_ts": 0.0,
        "last_wake_ms": 0.0,
        "last_wake_source": "",
        "last_stt_provider": "",
        "last_model_used": "",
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
                if not isinstance(obj, dict):
                    continue
                if since_ts is not None and float(obj.get("ts") or 0.0) < float(since_ts):
                    continue
                met = obj.get("metrics")
                if isinstance(met, dict):
                    dq.append({"_ts": float(obj.get("ts") or 0.0), **met})
    except OSError:
        return empty
    if not dq:
        return empty

    stt_vals: list[int] = []
    wake_det_vals: list[int] = []
    wake_inf_vals: list[int] = []
    vad_vals: list[int] = []
    dropped_chunks_total = 0
    last_ts = 0.0
    last_wake_ts = 0.0
    last_wake_ms = 0.0
    last_wake_source = ""
    last_stt_provider = ""
    last_model_used = ""
    route_vals: list[int] = []
    llm_vals: list[int] = []
    exec_vals: list[int] = []
    verify_vals: list[int] = []
    ita_vals: list[int] = []
    tts_vals: list[int] = []
    total_vals: list[int] = []
    barge_in_count = 0
    fallback_count = 0
    fallback_reasons: Counter[str] = Counter()
    verification_failed_count = 0
    providers: Counter[str] = Counter()
    stt_by_provider: dict[str, list[int]] = {}

    for m in dq:
        try:
            stt_v = max(0, int(m.get("stt_ms") or 0))
            stt_vals.append(stt_v)
            wd_v = max(0, int(round(float(m.get("wake_detection_latency_ms") or 0))))
            if wd_v > 0:
                wake_det_vals.append(wd_v)
            wi_v = max(0, int(round(float(m.get("wake_inference_ms") or 0))))
            if wi_v > 0:
                wake_inf_vals.append(wi_v)
            vad_v = max(0, int(round(float(m.get("vad_silence_end_ms") or 0))))
            if vad_v > 0:
                vad_vals.append(vad_v)
            rec_ts = float(m.get("_ts") or 0.0)
            if rec_ts > last_ts:
                last_ts = rec_ts
            ws = str(m.get("wake_source") or "").strip()
            if ws or wd_v > 0 or wi_v > 0:
                if rec_ts >= last_wake_ts:
                    last_wake_ts = rec_ts
                    last_wake_ms = float(m.get("wake_detection_latency_ms") or m.get("wake_inference_ms") or 0.0)
                    last_wake_source = ws[:24]
            if m.get("stt_provider"):
                last_stt_provider = str(m.get("stt_provider"))[:32]
            if m.get("model_used"):
                last_model_used = str(m.get("model_used"))[:80]
            dropped_chunks_total += max(0, int(m.get("dropped_audio_chunks") or 0))
            route_vals.append(max(0, int(m.get("route_ms") or 0)))
            llm_v = max(0, int(m.get("llm_ms") or 0))
            if llm_v > 0:
                llm_vals.append(llm_v)
            exec_vals.append(max(0, int(m.get("exec_ms") or 0)))
            ver_v = max(0, int(m.get("verify_ms") or 0))
            if ver_v > 0:
                verify_vals.append(ver_v)
            ita_v = max(0, int(m.get("intent_to_action_ms") or 0))
            if ita_v > 0:
                ita_vals.append(ita_v)
            tts_vals.append(max(0, int(m.get("tts_first_audio_ms") or 0)))
            total_vals.append(max(0, int(m.get("total_to_audio_ms") or 0)))
            if m.get("barge_in"):
                barge_in_count += 1
            fb = str(m.get("fallback_reason") or "").strip()
            if fb:
                fallback_count += 1
                fallback_reasons[fb[:80]] += 1
            if m.get("verified") is False:
                verification_failed_count += 1
            pv = str(m.get("stt_provider") or "").strip().lower()
            if pv:
                providers[pv] += 1
                if stt_v > 0:
                    stt_by_provider.setdefault(pv, []).append(stt_v)
        except (TypeError, ValueError):
            continue

    if not total_vals:
        return empty
    stt_prov_stats = {
        pv: {"count": len(xs), "p50_ms": _percentile(xs, 50), "p95_ms": _percentile(xs, 95)}
        for pv, xs in sorted(stt_by_provider.items())
    }
    return {
        "count": len(total_vals),
        "stt_p50_ms": _percentile(stt_vals, 50),
        "stt_p95_ms": _percentile(stt_vals, 95),
        "route_p50_ms": _percentile(route_vals, 50),
        "route_p95_ms": _percentile(route_vals, 95),
        "llm_p50_ms": _percentile(llm_vals, 50),
        "llm_p95_ms": _percentile(llm_vals, 95),
        "exec_p50_ms": _percentile(exec_vals, 50),
        "exec_p95_ms": _percentile(exec_vals, 95),
        "verify_p50_ms": _percentile(verify_vals, 50),
        "verify_p95_ms": _percentile(verify_vals, 95),
        "intent_to_action_p50_ms": _percentile(ita_vals, 50),
        "intent_to_action_p95_ms": _percentile(ita_vals, 95),
        "tts_first_p50_ms": _percentile(tts_vals, 50),
        "tts_first_p95_ms": _percentile(tts_vals, 95),
        "total_p50_ms": _percentile(total_vals, 50),
        "total_p95_ms": _percentile(total_vals, 95),
        "barge_in_count": barge_in_count,
        "fallback_count": fallback_count,
        "fallback_reasons": dict(fallback_reasons),
        "verification_failed_count": verification_failed_count,
        "providers": dict(providers),
        "stt_by_provider": stt_prov_stats,
        "wake_det_p50_ms": _percentile(wake_det_vals, 50),
        "wake_det_p95_ms": _percentile(wake_det_vals, 95),
        "wake_inf_p50_ms": _percentile(wake_inf_vals, 50),
        "wake_inf_p95_ms": _percentile(wake_inf_vals, 95),
        "vad_p50_ms": _percentile(vad_vals, 50),
        "vad_p95_ms": _percentile(vad_vals, 95),
        "dropped_chunks_total": dropped_chunks_total,
        "last_ts": last_ts,
        "last_wake_ts": last_wake_ts,
        "last_wake_ms": round(last_wake_ms, 1),
        "last_wake_source": last_wake_source,
        "last_stt_provider": last_stt_provider,
        "last_model_used": last_model_used,
    }


def summarize_voice_sessions(
    path: Path,
    *,
    session_since_ts: float | None = None,
    limit: int = 50,
) -> dict[str, Any]:
    """Return both historical and current-session voice latency summaries."""
    hist = summarize_voice_latency(path, limit=limit)
    sess = summarize_voice_latency(path, limit=limit, since_ts=session_since_ts) if session_since_ts else {
        **summarize_voice_latency(Path("__nonexistent__"), limit=1),
        "count": 0,
    }
    return {
        "historical": hist,
        "session": sess,
        "session_since_ts": session_since_ts,
        "last_measurement_ts": float(hist.get("last_ts") or 0.0) or None,
    }
