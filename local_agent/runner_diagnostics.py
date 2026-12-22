"""Read-only microphone, PCM/VAD, and STT-readiness diagnostics for runner."""

from __future__ import annotations

import array
import math
import re
import urllib.request
from typing import Any

from aero_core.audio.vad import EnergyVAD, rms_dbfs
from aero_core.config import load_config

from .brain import AeroBrain
from .mic_config import (
    inspect_input_selection,
    list_input_devices,
    load_preferred_mic,
    resolve_input_device,
)
from .runner_stt import make_voice_vad, vad_threshold_db

_WHISPER_BASE_URL = "http://127.0.0.1:8178/v1"


def _run_mic_check() -> None:
    """Capture 0.8s PCM on the active/preferred mic and report level vs VAD threshold."""
    rate = 16000
    duration_s = 0.8
    frames = int(rate * duration_s)
    mic_idx, mic_label = resolve_input_device(load_preferred_mic())
    thresh_db = vad_threshold_db(make_voice_vad(rate=rate))
    devs = list_input_devices()
    if devs:
        print("[Mic] Available inputs: " + " | ".join(f"[{d['index']}] {d['name']}" for d in devs[:6]), flush=True)
    print(f"[Mic] Sampling {duration_s:.1f}s on {mic_label}...", flush=True)
    try:
        import sounddevice as sd

        with sd.RawInputStream(device=mic_idx, samplerate=rate, channels=1, dtype="int16") as stream:
            data, _ = stream.read(frames)
        pcm = bytes(data)
    except Exception as exc:
        print(f"[Mic] {mic_label} | Error: {exc}", flush=True)
        return

    samples = array.array("h")
    samples.frombytes(pcm[: len(pcm) // 2 * 2])
    rms_db = rms_dbfs(pcm)
    peak_amp = max((abs(x) for x in samples), default=0)
    peak_db = 20 * math.log10(peak_amp / 32768.0) if peak_amp > 0 else -120.0
    status = "Ready" if peak_db >= thresh_db else "Quiet/Far mic"
    print(
        f"[Mic] {mic_label} | rms_dbfs={rms_db:.1f} dBFS | peak_dbfs={peak_db:.1f} dBFS | "
        f"VAD threshold={thresh_db:.1f} dBFS | Status: {status}",
        flush=True,
    )


def analyze_pcm_diagnostics(
    pcm: bytes,
    *,
    rate: int = 16000,
    chunk_ms: int = 20,
    vad: EnergyVAD | None = None,
) -> dict[str, Any]:
    """Compute RMS/peak, noise-floor percentiles, clipping count, and VAD trigger metrics (in-memory only)."""
    samples = array.array("h")
    samples.frombytes(pcm[: len(pcm) // 2 * 2])
    total_samples = len(samples)
    clip_count = sum(1 for x in samples if abs(x) >= 32760)
    peak_amp = max((abs(x) for x in samples), default=0)
    peak_db = 20.0 * math.log10(peak_amp / 32768.0) if peak_amp > 0 else -120.0
    rms_db = rms_dbfs(pcm) if total_samples else -120.0

    v = vad if vad is not None else make_voice_vad(rate=rate)
    chunk_bytes = max(2, int(rate * chunk_ms / 1000) * 2)
    frame_dbs: list[float] = []
    vad_starts = 0
    vad_ends = 0
    max_utt_hits = 0
    dropped_empty = 0
    for i in range(0, len(pcm), chunk_bytes):
        chunk = pcm[i : i + chunk_bytes]
        if len(chunk) < 2:
            dropped_empty += 1
            continue
        frame_dbs.append(rms_dbfs(chunk))
        evs = v.feed(chunk, emit_speech=False)
        for ev in evs:
            if ev.kind == "start":
                vad_starts += 1
            elif ev.kind == "end":
                vad_ends += 1
                if (len(ev.pcm) / 2 / max(1, rate)) >= float(v.max_utterance_s):
                    max_utt_hits += 1
    frame_dbs.sort()

    def _pct(p: float) -> float:
        if not frame_dbs:
            return -120.0
        idx = min(len(frame_dbs) - 1, max(0, int(round(p * (len(frame_dbs) - 1)))))
        return round(frame_dbs[idx], 1)

    thresh_db = vad_threshold_db(v)
    return {
        "duration_s": round(total_samples / max(1, rate), 2),
        "sample_rate": rate,
        "total_frames": len(frame_dbs),
        "dropped_empty_chunks": dropped_empty,
        "rms_dbfs": round(rms_db, 1),
        "peak_dbfs": round(peak_db, 1),
        "p10_db": _pct(0.10),
        "p50_db": _pct(0.50),
        "p90_db": _pct(0.90),
        "clipping_samples": clip_count,
        "clipping_pct": round((100.0 * clip_count / max(1, total_samples)), 3),
        "vad_threshold_db": round(thresh_db, 1),
        "vad_min_db": float(v.min_db),
        "vad_margin_db": float(v.margin_db),
        "vad_start_ms": int(v.start_ms),
        "vad_hangover_ms": int(v.hangover_ms),
        "vad_max_utterance_s": float(v.max_utterance_s),
        "vad_starts": vad_starts,
        "vad_ends": vad_ends,
        "max_utterance_hits": max_utt_hits,
    }


def _probe_whisper_local_status(base_url: str, *, timeout_s: float = 0.8) -> bool:
    """Check local Whisper HTTP reachability without sending audio."""
    base = (base_url or _WHISPER_BASE_URL).rstrip("/")
    origin = re.sub(r"/v\d+$", "", base)
    for url in (f"{base}/models", f"{origin}/"):
        try:
            with urllib.request.urlopen(url, timeout=timeout_s) as resp:
                if int(getattr(resp, "status", 200)) < 500:
                    return True
        except Exception:
            continue
    return False


def run_voice_diagnose(
    *,
    duration_s: float = 3.0,
    rate: int = 16000,
    brain: AeroBrain | None = None,
    pcm_override: bytes | None = None,
    json_mode: bool = False,
) -> dict[str, Any]:
    """Read-only hardware, VAD, and STT-readiness diagnosis (never changes thresholds or saves audio)."""
    dur = max(0.5, min(10.0, float(duration_s)))
    mic_info = inspect_input_selection(load_preferred_mic(), rate=rate) if pcm_override is None else {
        "requested": "mock",
        "resolved_index": None,
        "resolved_label": "mock",
        "resolved_host": "mock",
        "resolved_native_rate": rate,
        "fallback_to_default": False,
        "variants": [],
    }
    b = brain if brain is not None else AeroBrain()
    cfg_b = b.load_config()
    cfg_local = load_config()
    whisper_url = cfg_local.base_url_unchecked("whisper-local") or _WHISPER_BASE_URL
    stt_status = {
        "mode": cfg_b.get("mode", "auto"),
        "stt_language": cfg_local.stt_language or "auto",
        "groq_key_set": bool(b.get_key("groq")),
        "gemini_key_set": bool(b.get_key("gemini")),
        "local_whisper_ready": False if pcm_override is not None else _probe_whisper_local_status(whisper_url),
        "raw_audio_saved": False,
    }
    fallback_warning = ""
    pcm = b""
    capture_err = ""
    if pcm_override is not None:
        pcm = pcm_override
    else:
        frames = int(rate * dur)
        try:
            import sounddevice as sd

            try:
                with sd.RawInputStream(device=mic_info["resolved_index"], samplerate=rate, channels=1, dtype="int16") as stream:
                    data, _ = stream.read(frames)
                pcm = bytes(data)
            except Exception as exc:
                if mic_info["resolved_index"] is None:
                    raise
                fallback_warning = (
                    f"Failed to open IN[{mic_info['resolved_index']}] ({type(exc).__name__}); "
                    "fell back to OS default input for this measurement."
                )
                with sd.RawInputStream(device=None, samplerate=rate, channels=1, dtype="int16") as stream:
                    data, _ = stream.read(frames)
                pcm = bytes(data)
        except Exception as exc:
            capture_err = f"{type(exc).__name__}: {exc}"

    audio_stats = analyze_pcm_diagnostics(pcm, rate=rate) if pcm else {}
    hints: list[str] = []
    if mic_info.get("fallback_to_default") or fallback_warning:
        hints.append("Preferred mic fell back to OS default — check Bluetooth connection or run `aero mic list`.")
    if audio_stats:
        if audio_stats["clipping_samples"] > 0:
            hints.append(f"Clipping detected ({audio_stats['clipping_samples']} samples, {audio_stats['clipping_pct']}%) — lower mic gain.")
        if audio_stats["p50_db"] >= audio_stats["vad_threshold_db"]:
            hints.append("Median noise floor meets/exceeds VAD threshold — room/headset noise may trigger standby.")
        if audio_stats["peak_dbfs"] < audio_stats["vad_threshold_db"]:
            hints.append("Peak stayed below VAD threshold during sample (normal in silence; re-run while speaking to verify trigger).")
        if mic_info.get("resolved_native_rate") not in {0, rate}:
            hints.append(
                f"Active API reports native {mic_info['resolved_native_rate']} Hz (resampled to {rate} Hz). "
                "Inspect variants for native 16000 Hz host APIs."
            )
    if stt_status["mode"] != "ollama" and not stt_status["groq_key_set"] and not stt_status["gemini_key_set"]:
        hints.append("No cloud STT key active — relying on local Whisper (higher latency).")
    if not stt_status["local_whisper_ready"] and pcm_override is None:
        hints.append("Local Whisper server did not respond on loopback.")

    report: dict[str, Any] = {
        "mic": mic_info,
        "fallback_warning": fallback_warning,
        "capture_error": capture_err,
        "audio": audio_stats,
        "stt": stt_status,
        "hints": hints,
        "thresholds_modified": False,
    }
    if not json_mode:
        lines = [
            f"[Voice Diagnose] Mic: {mic_info['resolved_label']} (host={mic_info['resolved_host'] or '?'}, native={mic_info['resolved_native_rate']} Hz)",
            f"  Requested: {mic_info['requested']} | Fallback to default: {mic_info['fallback_to_default']}",
        ]
        if fallback_warning:
            lines.append(f"  WARNING: {fallback_warning}")
        if capture_err:
            lines.append(f"  Capture error: {capture_err}")
        for v in mic_info.get("variants") or []:
            lines.append(
                f"  Variant IN[{v['index']}] {v['host']} native={v['native_rate']} Hz 16k_ok={v['supports_target_rate']} ({v['rate_check']})"
            )
        if audio_stats:
            lines.append(
                f"  Audio ({audio_stats['duration_s']}s): rms={audio_stats['rms_dbfs']} dBFS | peak={audio_stats['peak_dbfs']} dBFS | "
                f"p10/p50/p90={audio_stats['p10_db']}/{audio_stats['p50_db']}/{audio_stats['p90_db']} dBFS | "
                f"clip={audio_stats['clipping_samples']} ({audio_stats['clipping_pct']}%)"
            )
            lines.append(
                f"  VAD (read-only): thresh={audio_stats['vad_threshold_db']} dBFS "
                f"(min={audio_stats['vad_min_db']}, margin={audio_stats['vad_margin_db']}, "
                f"start={audio_stats['vad_start_ms']}ms, hangover={audio_stats['vad_hangover_ms']}ms, "
                f"max={audio_stats['vad_max_utterance_s']}s) | starts={audio_stats['vad_starts']} ends={audio_stats['vad_ends']}"
            )
        lines.append(
            f"  STT: mode={stt_status['mode']} | lang={stt_status['stt_language']} | "
            f"groq={'SET' if stt_status['groq_key_set'] else 'off'} | "
            f"gemini={'SET' if stt_status['gemini_key_set'] else 'off'} | "
            f"local_whisper={'up' if stt_status['local_whisper_ready'] else 'down'} | raw_audio_saved=False"
        )
        for h in hints:
            lines.append(f"  Hint: {h}")
        print("\n".join(lines), flush=True)
    return report
