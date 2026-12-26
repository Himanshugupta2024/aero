"""Pure-stdlib Command Center telemetry, TTL caching, and 7-category Error Center helpers.

Worker contract:
- Goal: Assemble honest live/cached/historical diagnostics for Aero's Command Center dashboard
  without running expensive probes on every 2.5 s poll or exposing secrets/raw transcripts.
- Inputs: Existing Aero snapshots (resources, ollama, mcp, mic, audit, utterances, desktop_state, brain).
- Outputs: Sanitized dicts ready for JSON serialization in /api/status.
- Constraints: Zero extra dependencies, zero network/subprocess side effects inside pure helpers,
  strict secret redaction via redaction.redact_text(), never invents LIVE status when capture is off.
- Failure cases: Missing/corrupt JSONL rows skipped cleanly; empty datasets return safe defaults.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

from .redaction import redact_text

_GREETING_ONLY_RE = re.compile(
    r"^(?:hi+|hlo+|hy|hey|hello+|halo|hallo|helo|namaste|namaskar|नमस्ते|नमस्कार|हैलो|हेलो|हाय|हे)(?:\s+(?:aero|aro|arrow))?$",
    re.I,
)


def _is_greeting(text: str) -> bool:
    s = " ".join((text or "").replace("’", "'").split()).strip(" .!?,।;:")
    return bool(s and _GREETING_ONLY_RE.match(s))


class StatusCache:
    """Thread-safe TTL cache + bounded in-memory ring buffer for resource trend sparklines."""

    def __init__(self, *, max_trends: int = 60) -> None:
        self._lock = threading.Lock()
        self._entries: dict[str, tuple[float, Any]] = {}
        self._trends: deque[dict[str, Any]] = deque(maxlen=max(5, int(max_trends)))
        self._last_trend_ts: float = 0.0

    def get_or_compute(
        self,
        key: str,
        ttl_s: float,
        fn: Callable[[], Any],
        *,
        force: bool = False,
        now_mono: float | None = None,
    ) -> tuple[Any, bool]:
        """Return (value, was_cached). Recomputes when missing, expired, or force=True."""
        t = time.monotonic() if now_mono is None else float(now_mono)
        if not force and ttl_s > 0:
            with self._lock:
                hit = self._entries.get(key)
                if hit is not None and (t - hit[0]) < ttl_s:
                    return hit[1], True
        val = fn()
        with self._lock:
            self._entries[key] = (t, val)
        return val, False

    def record_resource_sample(
        self,
        *,
        ram_used_pct: float,
        commit_avail_mb: int,
        vram_free_mb: int | None,
        cpu_pct: float | None,
        min_interval_s: float = 2.0,
        now_ts: float | None = None,
    ) -> None:
        ts = time.time() if now_ts is None else float(now_ts)
        with self._lock:
            if self._last_trend_ts and (ts - self._last_trend_ts) < min_interval_s:
                return
            self._last_trend_ts = ts
            self._trends.append(
                {
                    "ts": round(ts, 1),
                    "ram_used_pct": round(float(ram_used_pct or 0.0), 1),
                    "commit_avail_mb": max(0, int(commit_avail_mb or 0)),
                    "vram_free_mb": None if vram_free_mb is None else max(0, int(vram_free_mb)),
                    "cpu_pct": None if cpu_pct is None else round(max(0.0, min(100.0, float(cpu_pct))), 1),
                }
            )

    def get_trends(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._trends)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._trends.clear()
            self._last_trend_ts = 0.0

    def invalidate(self, *keys: str) -> None:
        with self._lock:
            for k in keys:
                self._entries.pop(k, None)


def read_recent_utterances(path: Path, *, limit: int = 60) -> list[dict[str, Any]]:
    """Read tail of utterances.jsonl safely, tolerating corrupt/legacy lines."""
    if not path or not path.is_file():
        return []
    cap = max(1, min(300, int(limit)))
    dq: deque[dict[str, Any]] = deque(maxlen=cap)
    try:
        with path.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except Exception:
                    continue
                if isinstance(obj, dict):
                    dq.append(obj)
    except OSError:
        return []
    return list(dq)


_SENSITIVE_UTTERANCE_RE = re.compile(
    r"\b(?:password|passwd|passcode|otp|pin|cvv|secret|api[\s_-]*key|bearer|token|aadhaar|pan\s+card|credit\s+card)\b",
    re.I,
)


def _safe_utterance_label(text: str, *, max_len: int = 64) -> str:
    """Return a privacy-safe redacted preview — hides likely sensitive transcripts completely."""
    raw = " ".join((text or "").split()).strip()
    if not raw:
        return ""
    if _SENSITIVE_UTTERANCE_RE.search(raw):
        return "[redacted sensitive utterance]"
    return redact_text(raw)[:max_len]


def _classify_error_category(action: str, detail: str, status: str = "") -> str:
    blob = f"{action} {detail} {status}".lower()
    if any(k in blob for k in ("permission", "denied", "blocked", "approval", "policy", "killswitch", "forbidden", "unauthorized", "sensitive_window")):
        return "permission_denial"
    if any(k in blob for k in ("stt", "transcrib", "whisper", "microphone", "mic_unavailable", "audio_capture")):
        return "stt_failure"
    if any(k in blob for k in ("llm", "api", "429", "rate_limit", "quota", "getaddrinfo", "connecterror", "11001", "timeout", "ai_unavailable", "ollama", "invalid json")):
        return "llm_api_error"
    if any(k in blob for k in ("pressure", "oom", "memory", "vram", "commit", "critical")):
        return "resource_pressure"
    if any(k in blob for k in ("focus", "foreground", "not_foreground", "window_binding", "hwnd", "com_worker", "uia_find", "window")):
        return "window_focus_failure"
    if any(k in blob for k in ("verif", "postcondition", "mismatch", "not_verified")):
        return "verification_failure"
    if any(k in blob for k in ("unrecognized", "not understood", "not_understood", "unclear", "no_match", "unknown_intent")):
        return "unrecognized_utterance"
    return "llm_api_error" if "error" in blob else "verification_failure"


_RECOVERY_MAP: dict[str, dict[str, str]] = {
    "stt_failure": {
        "label": "Check Mic & STT",
        "action": "switch_view:voice",
        "hint": "Reconnect your headset or run 'aero mic status'. If offline, wait for DNS recovery or use local Whisper.",
    },
    "unrecognized_utterance": {
        "label": "Preview Command",
        "action": "focus_cmd",
        "hint": "Try phrasing with an explicit verb (e.g. 'open chrome and search ...') or test it in Quick Command Preview.",
    },
    "llm_api_error": {
        "label": "Check AI Providers",
        "action": "switch_view:vision",
        "hint": "Verify internet/rate-limit cooldowns or wait for the fallback chain to reach local Ollama.",
    },
    "resource_pressure": {
        "label": "Unload Ollama",
        "action": "unload_ollama",
        "hint": "Free RAM/VRAM by unloading unused Ollama models or closing heavy background apps.",
    },
    "window_focus_failure": {
        "label": "Open Target & Retry",
        "action": "switch_view:missions",
        "hint": "Bring the target app window to the foreground (not minimized/sensitive) and retry the step.",
    },
    "verification_failure": {
        "label": "Inspect Mission",
        "action": "switch_view:missions",
        "hint": "Inspect mission step evidence before retrying; avoid re-running actions that may have caused side effects.",
    },
    "permission_denial": {
        "label": "Review Approvals",
        "action": "switch_view:security",
        "hint": "Safety policy blocked this action. Review pending approvals or grant consent explicitly if intended.",
    },
}


def classify_error_events(
    audit_rows: list[dict[str, Any]],
    utterance_rows: list[dict[str, Any]],
    pressure: dict[str, Any] | None = None,
    *,
    limit: int = 25,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (operational_errors, command_history) strictly separated & secret-scrubbed."""
    errors: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []

    if isinstance(pressure, dict) and str(pressure.get("level") or "").lower() in {"constrained", "critical"}:
        lvl = str(pressure["level"]).lower()
        reasons = ", ".join(str(r) for r in (pressure.get("reasons") or [])[:3]) or lvl
        rec = _RECOVERY_MAP["resource_pressure"]
        errors.append(
            {
                "id": f"pressure:{lvl}",
                "ts": round(time.time(), 1),
                "category": "resource_pressure",
                "severity": "danger" if lvl == "critical" else "warning",
                "source": "resources",
                "summary": redact_text(f"Host resource pressure is {lvl.upper()} ({reasons})")[:140],
                "recovery_label": rec["label"],
                "recovery_action": rec["action"],
                "recovery_hint": rec["hint"],
            }
        )

    for row in reversed(utterance_rows or []):
        if not isinstance(row, dict):
            continue
        utt = str(row.get("utterance") or "")
        status = str(row.get("status") or "").lower()
        ok = bool(row.get("ok", True))
        msg = str(row.get("message") or "")
        fb = str(row.get("fallback_reason") or "")
        ts = float(row.get("ts") or 0.0)
        is_greet = _is_greeting(utt)
        safe_utt = _safe_utterance_label(utt)

        if not is_greet:
            history.append(
                {
                    "ts": ts,
                    "text": safe_utt or "(voice turn)",
                    "status": status or ("ok" if ok else "failed"),
                    "ok": ok,
                    "stt_provider": str(row.get("stt_provider") or ""),
                    "source": str(row.get("source") or "voice"),
                }
            )
        if is_greet:
            continue
        if (not ok) or fb or status in {"error", "failed", "unclear", "not_understood", "ai_unavailable", "blocked", "denied"}:
            cat = _classify_error_category(status, f"{msg} {fb}", status)
            rec = _RECOVERY_MAP[cat]
            sev = "warning" if cat in {"unrecognized_utterance", "resource_pressure"} else "danger"
            detail = redact_text(fb or msg or status)[:140]
            if _SENSITIVE_UTTERANCE_RE.search(utt):
                summary = f"{cat.replace('_', ' ').title()}: [redacted sensitive utterance]"
            elif safe_utt and cat == "unrecognized_utterance":
                summary = f"Unrecognized command: '{safe_utt}'"
            else:
                summary = detail or f"{cat.replace('_', ' ').title()}"
            errors.append(
                {
                    "id": f"utt:{row.get('turn_id') or ts}",
                    "ts": ts,
                    "category": cat,
                    "severity": sev,
                    "source": str(row.get("source") or "voice"),
                    "summary": redact_text(summary)[:140],
                    "recovery_label": rec["label"],
                    "recovery_action": rec["action"],
                    "recovery_hint": rec["hint"],
                }
            )

    for row in audit_rows or []:
        if not isinstance(row, dict):
            continue
        action = str(row.get("action") or "")
        detail = str(row.get("detail") or "")
        if _is_greeting(detail):
            continue
        cat = _classify_error_category(action, detail)
        rec = _RECOVERY_MAP[cat]
        errors.append(
            {
                "id": f"aud:{row.get('id') or row.get('ts') or action}",
                "ts": float(row.get("ts") or 0.0),
                "category": cat,
                "severity": "danger" if cat in {"permission_denial", "verification_failure"} else "warning",
                "source": str(row.get("source") or "audit"),
                "summary": redact_text(f"{action}: {detail}" if detail else action)[:140],
                "recovery_label": rec["label"],
                "recovery_action": rec["action"],
                "recovery_hint": rec["hint"],
            }
        )

    errors.sort(key=lambda e: float(e.get("ts") or 0.0), reverse=True)
    history.sort(key=lambda h: float(h.get("ts") or 0.0), reverse=True)
    return errors[:limit], history[:limit]


def rescan_audio_devices_readonly() -> bool:
    """Refresh PortAudio's cached device list (call only in processes without active audio streams)."""
    try:
        import sounddevice as sd

        sd._terminate()
        sd._initialize()
        return True
    except Exception:
        return False


def probe_mic_channels_readonly(device_index: int | None) -> int | None:
    """Read-only PortAudio metadata check for input channel count (never opens an audio stream)."""
    if device_index is None:
        return None
    try:
        import sounddevice as sd

        info = sd.query_devices(int(device_index))
        ch = info.get("max_input_channels") if isinstance(info, dict) else None
        return int(ch) if ch is not None else None
    except Exception:
        return None


def build_voice_health(
    mic_info: dict[str, Any],
    voice_state: dict[str, Any],
    lat_hist: dict[str, Any],
    *,
    channels: int | None = None,
) -> dict[str, Any]:
    """Assemble Voice Health Center payload with honest live/cached/historical status."""
    requested = str(mic_info.get("requested") or "").strip()
    live_active_mic = str(voice_state.get("active_mic") or "").strip()
    resolved = live_active_mic if (bool(voice_state.get("running") or voice_state.get("standby_running")) and live_active_mic) else str(mic_info.get("resolved_label") or requested or "default").strip()
    fallback = bool(mic_info.get("fallback_to_default"))
    conn_state = "fallback_active" if fallback else ("connected" if resolved and resolved != "default" else "unknown")
    live_wake_eng = str(voice_state.get("wake_engine") or "").strip().lower()
    wake_raw = live_wake_eng or (os.environ.get("AERO_WAKE_ENGINE") or "").strip().lower()
    if wake_raw in {"sherpa", "sherpa-onnx", "sherpa_onnx", "kws"}:
        wake_mode = "sherpa"
    elif wake_raw == "legacy":
        wake_mode = "legacy"
    elif wake_raw == "error":
        wake_mode = "error"
    else:
        wake_dir = Path(os.environ.get("AERO_HOME") or (Path.home() / ".aero")) / "wake"
        has_sherpa = False
        try:
            if wake_dir.is_dir():
                has_sherpa = any(wake_dir.rglob("tokens.txt")) or any(wake_dir.rglob("*.onnx"))
        except OSError:
            has_sherpa = False
        wake_mode = "sherpa" if has_sherpa else "legacy"
    running = bool(voice_state.get("running") or voice_state.get("standby_running"))
    audio_lvl = voice_state.get("audio_level_dbfs")
    live_ws = str(voice_state.get("wake_state") or "").strip().lower()
    wake_state_out = live_ws if (running and live_ws) else ("active_standby" if running else "stopped")
    return {
        "requested_mic": requested or resolved,
        "device": resolved,
        "active_mic_live": live_active_mic,
        "connection_state": conn_state,
        "fallback_active": fallback,
        "hostapi": str(mic_info.get("resolved_host") or ""),
        "samplerate": int(mic_info.get("resolved_native_rate") or 0),
        "channels": channels,
        "variants": len(mic_info.get("variants") or []),
        "audio_level_dbfs": audio_lvl if isinstance(audio_lvl, (int, float)) else None,
        "wake_engine": wake_mode,
        "wake_state": wake_state_out,
        "stt_provider": str(lat_hist.get("last_stt_provider") or ""),
        "last_wake_ts": float(lat_hist.get("last_wake_ts") or 0.0) or None,
        "last_wake_ms": float(lat_hist.get("last_wake_ms") or 0.0) or None,
        "last_wake_source": str(lat_hist.get("last_wake_source") or ""),
        "standby_running": running,
        "state_label": str(voice_state.get("label") or ("Standby ON" if running else "Standby OFF")),
        "state_key": str(voice_state.get("state") or ("idle" if running else "stopped")),
    }


def build_vision_snapshot(desktop_state: dict[str, Any] | None) -> dict[str, Any]:
    """Build honest Desktop & Live Vision privacy card — never reports LIVE when capture is stopped."""
    st = desktop_state if isinstance(desktop_state, dict) else {}
    raw_cap = str(st.get("capture_state") or "off").strip().lower()
    is_active = raw_cap in {"active", "running", "capturing", "live"}
    cap_fps = float(st.get("capture_fps") or 0.0) if is_active else 0.0
    perc_fps = st.get("perception_fps") if is_active else None
    supp = st.get("suppression_ratio") if is_active else None
    frame_age = st.get("frame_age_ms") if is_active else None
    return {
        "capture_state": raw_cap if is_active else "off",
        "is_live": is_active,
        "foreground_app": str(st.get("foreground_app") or ""),
        "selected_window": str(st.get("selected_window") or ""),
        "capture_fps": round(cap_fps, 1),
        "perception_fps": round(float(perc_fps), 2) if isinstance(perc_fps, (int, float)) else None,
        "suppression_ratio": round(float(supp), 1) if isinstance(supp, (int, float)) else None,
        "frame_age_ms": int(round(float(frame_age))) if isinstance(frame_age, (int, float)) else None,
        "dropped_frames": max(0, int(st.get("dropped_frames") or 0)),
        "cloud_sharing": bool(st.get("cloud_sharing", False)) if is_active else False,
        "egress_provider": redact_text(str(st.get("egress_provider") or ""))[:48] if is_active else "",
    }


def build_provider_diagnostics(
    brain: Any,
    ollama_info: dict[str, Any],
    lat_hist: dict[str, Any],
) -> dict[str, Any]:
    """Return safe AI provider diagnostics with zero API keys, tokens, or auth headers."""
    cfg = brain.load_config() if hasattr(brain, "load_config") else {}
    chain = list(brain.provider_chain()) if hasattr(brain, "provider_chain") else []
    cooldowns = dict(brain.active_cooldowns()) if hasattr(brain, "active_cooldowns") else {}
    primary = chain[0] if chain else "none"
    model_map = {
        "groq": str(cfg.get("groq_model") or ""),
        "gemini": str(cfg.get("gemini_model") or ""),
        "openrouter": str(cfg.get("openrouter_model") or ""),
        "openai": str(cfg.get("openai_model") or ""),
        "ollama": str(cfg.get("ollama_model") or ""),
    }
    primary_model = model_map.get(primary, "")
    last_err = str(getattr(brain, "last_error", "") or "")
    if last_err:
        last_err = redact_text(last_err)[:120]
    fb_reasons = dict(lat_hist.get("fallback_reasons") or {})
    rate_limit_hits = sum(
        int(cnt)
        for reason, cnt in fb_reasons.items()
        if any(k in str(reason).lower() for k in ("429", "quota", "rate"))
    )
    active_prov = primary
    for p in chain:
        if p not in cooldowns:
            active_prov = p
            break
    keys_configured: dict[str, bool] = {}
    for _kp in ("groq", "gemini", "openrouter", "openai"):
        try:
            keys_configured[_kp] = bool(brain.get_key(_kp)) if hasattr(brain, "get_key") else False
        except Exception:
            keys_configured[_kp] = False
    return {
        "mode": str(cfg.get("mode") or "auto"),
        "primary_provider": primary,
        "primary_model": primary_model,
        "active_provider": active_prov,
        "active_model": model_map.get(active_prov, ""),
        "models": model_map,
        "keys_configured": keys_configured,
        "chain": chain,
        "cooldowns": {str(k): int(v) for k, v in cooldowns.items()},
        "last_request_provider": str(getattr(brain, "last_provider", "") or active_prov),
        "last_request_latency_ms": int(lat_hist.get("llm_p50_ms") or 0),
        "last_error": last_err,
        "rate_limit_hits": rate_limit_hits,
        "ollama_ok": bool(ollama_info.get("ok")),
        "ollama_reason": redact_text(str(ollama_info.get("reason") or ""))[:80],
        "ollama_loaded": [str(m.get("name") or "") for m in (ollama_info.get("loaded") or []) if isinstance(m, dict)],
        "ollama_installed_count": len(ollama_info.get("installed") or []),
    }
