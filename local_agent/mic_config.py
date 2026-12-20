"""Persistent microphone input device selection and live PCM stream helpers."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

from .atomic_config import atomic_write_json
from .brain import DEFAULT_HOME_DIR

DEFAULT_MIC_CONFIG_PATH = DEFAULT_HOME_DIR / "mic.json"
_DEFAULT_CHUNK_MS = 20

# MME works reliably at 16 kHz across both Intel Smart Array and Bluetooth Hands-Free earbuds on Windows,
# whereas WASAPI rejected 16 kHz on the Intel array (-9997) in local testing.
_HOST_PRIORITY: dict[str, int] = {
    "mme": 3,
    "windows directsound": 2,
    "windows wasapi": 1,
    "windows wdm-ks": 0,
}

_ALIAS_TOKENS: dict[str, tuple[str, ...]] = {
    "earbud": ("buds", "earbud", "earbuds", "realme", "airpods", "tws", "headset", "bluetooth"),
    "earbuds": ("buds", "earbud", "earbuds", "realme", "airpods", "tws", "headset", "bluetooth"),
    "buds": ("buds", "realme", "earbud", "headset"),
    "bluetooth": ("buds", "headset", "bluetooth", "hands-free", "realme", "airpods"),
    "headset": ("headset", "buds", "realme", "airpods", "hands-free"),
    "laptop": ("microphone array", "intel", "realtek"),
    "intel": ("microphone array", "intel"),
    "internal": ("microphone array", "intel", "realtek"),
    "builtin": ("microphone array", "intel", "realtek"),
}


def load_preferred_mic(path: Path | None = None) -> str:
    """Read saved preferred mic selector string ('' or 'default' means OS default)."""
    p = path or DEFAULT_MIC_CONFIG_PATH
    if not p.is_file():
        return ""
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return str(data.get("device") or "").strip()
    except Exception:
        pass
    return ""


def save_preferred_mic(spec: str, path: Path | None = None) -> Path:
    """Persist preferred microphone selector ('' or 'default' resets to OS default)."""
    p = path or DEFAULT_MIC_CONFIG_PATH
    val = " ".join((spec or "").split()).strip()
    if val.lower() in {"default", "system", "auto", "reset"}:
        val = ""
    ok_w, err_w = atomic_write_json(
        p,
        {"device": val},
        validator=lambda d: (isinstance(d, dict) and isinstance(d.get("device"), str), "Invalid mic config."),
        keep_backup=True,
    )
    if not ok_w:
        raise OSError(err_w)
    return p


def _query_raw_inputs() -> list[dict[str, Any]]:
    try:
        import sounddevice as sd
    except Exception:
        return []
    out: list[dict[str, Any]] = []
    try:
        devs = sd.query_devices()
        for idx, d in enumerate(devs):
            if int(d.get("max_input_channels") or 0) <= 0:
                continue
            host_name = ""
            try:
                host_name = str(sd.query_hostapis(d["hostapi"]).get("name") or "")
            except Exception:
                host_name = ""
            out.append(
                {
                    "index": int(idx),
                    "name": str(d.get("name") or "").strip(),
                    "host": host_name,
                    "rate": int(d.get("default_samplerate") or 16000),
                    "channels": int(d.get("max_input_channels") or 1),
                }
            )
    except Exception:
        return []
    return out


def list_input_devices(*, devices: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Return user-friendly deduplicated input mics (preferring MME -> DirectSound -> WASAPI)."""
    raw = _query_raw_inputs() if devices is None else list(devices)
    filtered = [
        d
        for d in raw
        if d.get("name")
        and "sound mapper" not in d["name"].lower()
        and "primary sound capture" not in d["name"].lower()
        and "stereo mix" not in d["name"].lower()
        and "pc speaker" not in d["name"].lower()
        and _HOST_PRIORITY.get(str(d.get("host") or "").lower(), 0) >= 1
    ]
    if not filtered:
        filtered = [d for d in raw if d.get("name")]

    by_key: dict[str, dict[str, Any]] = {}
    for d in filtered:
        name_low = " ".join(d["name"].lower().split())
        # Collapse truncated MME names (e.g. 'Microphone Array (Intel® Smart ') with matching full names,
        # while keeping distinct headsets like 'Headset (Bluetooth Earbuds)' vs 'Headset (M423SP)' separate.
        is_trunc = "(" in name_low and ")" not in name_low
        matched_key: str | None = None
        if name_low in by_key:
            matched_key = name_low
        else:
            for existing_key in by_key:
                ex_trunc = "(" in existing_key and ")" not in existing_key
                if is_trunc and existing_key.startswith(name_low):
                    matched_key = existing_key
                    break
                if ex_trunc and name_low.startswith(existing_key):
                    matched_key = existing_key
                    break
        prio = _HOST_PRIORITY.get(str(d.get("host") or "").lower(), 0)
        if matched_key is None:
            by_key[name_low] = d
        elif prio > _HOST_PRIORITY.get(str(by_key[matched_key].get("host") or "").lower(), 0):
            by_key[matched_key] = d
    return sorted(by_key.values(), key=lambda x: int(x["index"]))


def _default_input_label() -> str:
    try:
        import sounddevice as sd

        dev = sd.query_devices(kind="input")
        if isinstance(dev, dict) and dev.get("name"):
            idx = dev.get("index")
            if idx is None and sd.default.device:
                idx = sd.default.device[0]
            return f"IN[{idx}] {dev['name']}"
    except Exception as exc:
        return f"default input unavailable ({exc})"
    return "default input"


def resolve_input_device(
    spec: str | None = None,
    *,
    devices: list[dict[str, Any]] | None = None,
    allow_fallback: bool = True,
) -> tuple[int | None, str]:
    """Resolve saved/requested mic selector to (device_index_or_None, readable_label)."""
    clean = " ".join((spec or "").split()).strip()
    if not clean or clean.lower() in {"default", "system", "auto", "reset"}:
        return None, _default_input_label()

    raw = _query_raw_inputs() if devices is None else list(devices)
    if clean.isdigit():
        target_idx = int(clean)
        for d in raw:
            if int(d["index"]) == target_idx:
                return target_idx, f"IN[{target_idx}] {d['name']}"
        return (None, f"{_default_input_label()} (saved mic {target_idx} missing)") if allow_fallback else (None, "")

    low = clean.lower()
    # Friendly alias tokens for earbuds / bluetooth / built-in laptop mic
    alias_key = re.sub(r"\b(?:my|the|mic|microphone)\b", " ", low).strip()
    alias_key = " ".join(alias_key.split())
    wanted_tokens = _ALIAS_TOKENS.get(alias_key)

    candidates: list[tuple[int, int, int, dict[str, Any]]] = []
    for d in raw:
        name_low = str(d.get("name") or "").lower()
        host_low = str(d.get("host") or "").lower()
        if not name_low or "sound mapper" in name_low or "primary sound capture" in name_low:
            continue
        if "stereo mix" in name_low or "pc speaker" in name_low:
            continue
        # Exclude phantom/unusable Windows WDM-KS Bluetooth endpoints (e.g. disconnected IN[35]) from name matching.
        if "wdm-ks" in host_low:
            continue
        prio = _HOST_PRIORITY.get(host_low, 0)
        score = 0
        if low in name_low or (alias_key and len(alias_key) >= 2 and alias_key in name_low):
            score = 3
        elif wanted_tokens and any(tok in name_low for tok in wanted_tokens):
            score = 2
        else:
            q_words = [w for w in re.findall(r"[a-z0-9]{2,}", alias_key or low)]
            if q_words and all(w in name_low for w in q_words):
                score = 2
            elif q_words and any(w in name_low for w in q_words):
                score = 1
        if score > 0:
            candidates.append((score, prio, -int(d["index"]), d))

    if candidates:
        candidates.sort(reverse=True)
        best = candidates[0][3]
        return int(best["index"]), f"IN[{best['index']}] {best['name']}"

    # Truthful diagnostic when only phantom Windows WDM-KS Bluetooth endpoints exist.
    wdm_matches = [
        d for d in raw
        if "wdm-ks" in str(d.get("host") or "").lower()
        and (
            low in str(d.get("name") or "").lower()
            or (alias_key and len(alias_key) >= 2 and alias_key in str(d.get("name") or "").lower())
            or (wanted_tokens and any(tok in str(d.get("name") or "").lower() for tok in wanted_tokens))
        )
    ]
    if wdm_matches:
        return (
            (None, f"{_default_input_label()} (saved mic '{clean}' offline; WDM-KS phantom only — reconnect Bluetooth HFP/Audio)")
            if allow_fallback
            else (None, "")
        )
    return (None, f"{_default_input_label()} (saved mic '{clean}' offline)") if allow_fallback else (None, "")


def recheck_preferred_mic(spec: str | None = None, *, devices: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Re-enumerate PortAudio devices read-only to report whether the preferred mic is back online (no VAD change)."""
    pref = load_preferred_mic() if spec is None else " ".join((spec or "").split()).strip()
    raw = _query_raw_inputs() if devices is None else list(devices)
    idx, label = resolve_input_device(pref, devices=raw if devices is not None else None, allow_fallback=True)
    online = bool(pref) and idx is not None
    wdm_only = "wdm-ks phantom only" in label.lower()
    reason = (
        "online"
        if online
        else ("wdm_ks_phantom_only: reconnect Bluetooth headset audio/HFP" if wdm_only else ("default" if not pref else "offline"))
    )
    return {
        "preferred": pref or "default",
        "online": online,
        "wdm_ks_only": wdm_only,
        "resolved_index": idx,
        "resolved_label": label,
        "reason": reason,
    }


def probe_device_settings(device: int | None, rate: int = 16000, channels: int = 1) -> tuple[bool, str]:
    """Check whether a sounddevice input accepts the requested format without opening a stream."""
    try:
        import sounddevice as sd

        sd.check_input_settings(device=device, channels=channels, dtype="int16", samplerate=rate)
        return True, "ok"
    except Exception as exc:
        return False, type(exc).__name__


def inspect_input_selection(
    spec: str | None = None,
    *,
    devices: list[dict[str, Any]] | None = None,
    rate: int = 16000,
) -> dict[str, Any]:
    """Inspect active/preferred mic resolution, host-API variants, fallback status, and 16 kHz support."""
    clean = " ".join((spec or "").split()).strip()
    raw = _query_raw_inputs() if devices is None else list(devices)
    idx, label = resolve_input_device(clean, devices=raw if devices is not None else None)
    fallback_used = bool(clean) and (
        "(saved mic" in label.lower() or (idx is None and clean.lower() not in {"default", "system", "auto", "reset"})
    )
    selected: dict[str, Any] | None = None
    if idx is not None:
        selected = next((d for d in raw if int(d["index"]) == int(idx)), None)
    elif devices is None:
        try:
            import sounddevice as sd

            dev = sd.query_devices(kind="input")
            if isinstance(dev, dict):
                d_idx = dev.get("index")
                if d_idx is None and sd.default.device:
                    d_idx = sd.default.device[0]
                if d_idx is not None:
                    selected = next((d for d in raw if int(d["index"]) == int(d_idx)), None)
        except Exception:
            selected = None

    variants: list[dict[str, Any]] = []
    match_key = (selected.get("name", "") if selected else clean).lower()
    base_name = match_key.split("(", 1)[0].strip() if "(" in match_key else match_key
    for d in raw:
        dn = str(d.get("name") or "").lower()
        if not dn:
            continue
        if (match_key and (match_key in dn or dn in match_key)) or (
            len(base_name) >= 5 and base_name in dn and "(" in match_key and ")" in dn
            and match_key[match_key.find("(") + 1 : match_key.find(")")].split()[0] in dn
        ):
            ok_16k, why_16k = probe_device_settings(int(d["index"]), rate=rate) if devices is None else (True, "mock")
            variants.append(
                {
                    "index": int(d["index"]),
                    "name": d["name"],
                    "host": d.get("host", ""),
                    "native_rate": int(d.get("rate") or 0),
                    "supports_target_rate": ok_16k,
                    "rate_check": why_16k,
                }
            )
    return {
        "requested": clean or "default",
        "resolved_index": idx,
        "resolved_label": label,
        "resolved_host": (selected or {}).get("host", ""),
        "resolved_native_rate": int((selected or {}).get("rate") or 0),
        "fallback_to_default": fallback_used,
        "variants": variants,
    }


def run_mic_test(*, spec: str | None = None, duration_s: float = 0.6, rate: int = 16000) -> dict[str, Any]:
    """Verify the selected mic format and capture a short silent RMS probe (saves no audio)."""
    import math
    import struct

    pref = load_preferred_mic() if spec is None else spec
    idx, label = resolve_input_device(pref)
    ok_fmt, fmt_why = probe_device_settings(idx, rate=rate, channels=1)
    used_idx = idx
    used_label = label
    fallback_used = bool(pref) and ("(saved mic" in label.lower() or (idx is None and pref.lower() not in {"default", "system", "auto", "reset"}))
    if not ok_fmt and idx is not None:
        used_idx = None
        used_label = _default_input_label()
        fallback_used = True
        ok_fmt, fmt_why = probe_device_settings(None, rate=rate, channels=1)
    if not ok_fmt:
        return {
            "ok": False,
            "requested": pref or "default",
            "device": used_label,
            "index": used_idx,
            "fallback_used": fallback_used,
            "error": f"Input format check failed ({fmt_why}).",
        }
    try:
        import sounddevice as sd
        import time as _time

        chunks: list[bytes] = []
        target_bytes = max(3200, int(rate * max(0.2, min(2.0, float(duration_s)))) * 2)

        def _cb(indata, _frames, _t, _status) -> None:
            chunks.append(bytes(indata))

        with sd.RawInputStream(device=used_idx, samplerate=rate, channels=1, dtype="int16", blocksize=rate // 50, callback=_cb):
            deadline = _time.monotonic() + max(0.25, min(2.5, float(duration_s) + 0.15))
            while sum(len(c) for c in chunks) < target_bytes and _time.monotonic() < deadline:
                _time.sleep(0.03)
        raw_bytes = b"".join(chunks)[:target_bytes]
        n = len(raw_bytes) // 2
        if n <= 0:
            rms_db = -96.0
            peak_db = -96.0
            clipped_pct = 0.0
            speech_s = 0.0
        else:
            samples = struct.unpack(f"<{n}h", raw_bytes[: n * 2])
            mean_sq = sum(s * s for s in samples) / n
            rms = math.sqrt(mean_sq) / 32768.0
            rms_db = round(20.0 * math.log10(max(rms, 1e-5)), 1)
            peak = max(abs(s) for s in samples) / 32768.0
            peak_db = round(20.0 * math.log10(max(peak, 1e-5)), 1)
            clipped_pct = round(100.0 * sum(1 for s in samples if abs(s) >= 32760) / n, 2)
            # Estimate speech activity across 20 ms frames without storing any audio.
            frame_n = max(160, rate // 50)
            speech_frames = 0
            for off in range(0, n - frame_n + 1, frame_n):
                seg = samples[off : off + frame_n]
                f_rms = math.sqrt(sum(v * v for v in seg) / frame_n) / 32768.0
                if 20.0 * math.log10(max(f_rms, 1e-5)) >= -42.0:
                    speech_frames += 1
            speech_s = round(speech_frames * (frame_n / float(rate)), 2)
    except Exception as exc:
        return {
            "ok": False,
            "requested": pref or "default",
            "device": used_label,
            "index": used_idx,
            "fallback_used": fallback_used,
            "error": f"Capture test failed ({type(exc).__name__}).",
        }
    return {
        "ok": True,
        "requested": pref or "default",
        "device": used_label,
        "index": used_idx,
        "rate": rate,
        "channels": 1,
        "duration_s": round(float(duration_s), 2),
        "rms_dbfs": rms_db,
        "peak_dbfs": peak_db,
        "clipped_pct": clipped_pct,
        "speech_detected_s": speech_s,
        "fallback_used": fallback_used,
    }


async def mic_chunks_for_device(
    device: int | None = None,
    rate: int = 16000,
    chunk_ms: int = _DEFAULT_CHUNK_MS,
    on_fallback: Callable[[str], None] | None = None,
) -> AsyncIterator[tuple[bytes, int]]:
    """Stream live mono PCM16 frames from device (probing first and naming the actual fallback device)."""
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError("live mic needs the voice extra: pip install sounddevice") from exc

    loop = asyncio.get_running_loop()
    # Bounded ~5s buffer at 20 ms chunks; drop oldest on stall to avoid unbounded memory growth.
    q: asyncio.Queue[bytes] = asyncio.Queue(maxsize=250)

    def _enqueue(chunk: bytes) -> None:
        if q.full():
            try:
                q.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            q.put_nowait(chunk)
        except asyncio.QueueFull:
            pass

    def cb(indata, frames, t, status):
        try:
            loop.call_soon_threadsafe(_enqueue, bytes(indata))
        except RuntimeError:
            # Event loop already closed during teardown.
            pass

    blocksize = rate * chunk_ms // 1000
    chosen = device
    stream_ctx = None
    open_err_name = ""
    if chosen is not None:
        ok_fmt, fmt_why = probe_device_settings(chosen, rate=rate, channels=1)
        if not ok_fmt:
            open_err_name = fmt_why
    if not open_err_name:
        try:
            stream_ctx = sd.RawInputStream(
                device=chosen, samplerate=rate, channels=1, dtype="int16", blocksize=blocksize, callback=cb
            )
            stream_ctx.__enter__()
        except Exception as exc:
            if chosen is None:
                raise
            open_err_name = type(exc).__name__
            stream_ctx = None

    if stream_ctx is None:
        fb_label = _default_input_label()
        msg = f"Failed to open mic IN[{chosen}] ({open_err_name}); falling back to OS default {fb_label}."
        print(f"[Mic] Warning: {msg}", flush=True)
        if on_fallback is not None:
            try:
                on_fallback(msg)
            except Exception:
                pass
        chosen = None
        stream_ctx = sd.RawInputStream(
            device=None, samplerate=rate, channels=1, dtype="int16", blocksize=blocksize, callback=cb
        )
        stream_ctx.__enter__()

    try:
        while True:
            yield await q.get(), rate
    finally:
        try:
            stream_ctx.__exit__(None, None, None)
        except Exception:
            pass
