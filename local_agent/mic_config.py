"""Persistent microphone input device selection and live PCM stream helpers."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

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
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"device": val}, indent=2) + "\n", encoding="utf-8")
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
        # while keeping distinct headsets like 'Headset (realme Buds Air7)' vs 'Headset (M423SP)' separate.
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
        if not name_low or "sound mapper" in name_low or "primary sound capture" in name_low:
            continue
        if "stereo mix" in name_low or "pc speaker" in name_low:
            continue
        prio = _HOST_PRIORITY.get(str(d.get("host") or "").lower(), 0)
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

    return (None, f"{_default_input_label()} (saved mic '{clean}' offline)") if allow_fallback else (None, "")


async def mic_chunks_for_device(
    device: int | None = None,
    rate: int = 16000,
    chunk_ms: int = _DEFAULT_CHUNK_MS,
) -> AsyncIterator[tuple[bytes, int]]:
    """Stream live mono PCM16 frames from device (falling back to OS default if disconnected)."""
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError("live mic needs the voice extra: pip install sounddevice") from exc

    loop = asyncio.get_running_loop()
    q: asyncio.Queue[bytes] = asyncio.Queue()

    def cb(indata, frames, t, status):
        loop.call_soon_threadsafe(q.put_nowait, bytes(indata))

    blocksize = rate * chunk_ms // 1000
    chosen = device
    try:
        stream_ctx = sd.RawInputStream(
            device=chosen, samplerate=rate, channels=1, dtype="int16", blocksize=blocksize, callback=cb
        )
        stream_ctx.__enter__()
    except Exception:
        if chosen is None:
            raise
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
