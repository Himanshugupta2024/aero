"""Continuous local Whisper + deterministic router + Aero hybrid runner."""

from __future__ import annotations

import argparse
import array
import asyncio
import dataclasses
import hashlib
import inspect
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any

# Allow direct invocation (e.g., Windows Task Scheduler without cmd /c wrapper).
if __package__ in (None, ""):
    _pkg_root = str(Path(__file__).resolve().parent.parent)
    if _pkg_root not in sys.path:
        sys.path.insert(0, _pkg_root)
    __package__ = "local_agent"

from aero_core.act.interrupt import UserInputMonitor
from aero_core.audio.sources import mic_chunks
from aero_core.audio.stt import LocalWhisper
from aero_core.audio.utterance import clean_transcript, heard_speech, is_stop
from aero_core.audio.vad import EnergyVAD, rms_dbfs
from aero_core.config import load_config
from aero_core.safety.killswitch import KillSwitch

from .brain import AeroBrain, DEFAULT_HOME_DIR, scrub_secrets
from .executor import WindowsExecutor
from .mic_config import (
    inspect_input_selection,
    list_input_devices,
    load_preferred_mic,
    mic_chunks_for_device,
    resolve_input_device,
    save_preferred_mic,
)
from .models import Intent
from .overlay import OverlayUI
from .router import (
    IntentRouter,
    build_followup_prompt,
    combine_clarification_reply,
    detect_reply_language,
    is_barge_in_stop,
    is_continuation_request,
    is_corrupted_clarify_reply,
    is_followup_decline,
    is_noise_hallucination,
    is_sleep_phrase,
    is_standalone_command,
    is_unclear_transcript,
    is_vague_clarify_question,
    match_send_confirmation,
    match_wake_phrase,
    redact_spoken_secrets,
)
from .scheduler import ScheduleManager
from .screen_find import get_foreground_title
from .speaker import Speaker, format_speech_text

_WHISPER_BASE_URL = "http://127.0.0.1:8178/v1"
_OLLAMA_GENERATE_URL = "http://127.0.0.1:11434/api/generate"
DEFAULT_UTTERANCE_LOG = DEFAULT_HOME_DIR / "utterances.jsonl"
_MIN_AUDIO_S = 0.35

_SECRET_CMD_MASK_RE = re.compile(
    r"\b((?:set|save|add)\s+(?:(?:api\s+)?key\s+(?:for\s+)?)?(?:gemini|groq|openrouter|openai)(?:\s+key)?)\s+\S+",
    re.I,
)


def _scrub_log_text(text: str, *, brain: AeroBrain | None = None) -> str:
    secrets = brain._active_secrets() if brain is not None else []
    masked = _SECRET_CMD_MASK_RE.sub(r"\1 ***", redact_spoken_secrets(text or ""))
    return scrub_secrets(masked, secrets)


def log_utterance(
    text: str,
    *,
    source: str,
    intents: list[Intent] | None = None,
    ok: bool,
    status: str,
    message: str = "",
    reply_lang: str = "",
    app: str = "",
    path: Path | None = None,
    brain: AeroBrain | None = None,
    metrics: dict[str, Any] | None = None,
    turn_id: str = "",
    raw_text: str = "",
    normalized_text: str = "",
    stt_provider: str = "",
    model_used: str = "",
    fallback_reason: str = "",
    verified: bool | None = None,
    permission: str = "",
) -> None:
    """Append one scrubbed utterance + routing + outcome record to JSONL for offline regression tests."""
    clean_text = " ".join((text or "").split()).strip()
    if not clean_text:
        return
    target_path = path if path is not None else DEFAULT_UTTERANCE_LOG
    routed = [
        {
            "kind": it.kind,
            "target": _scrub_log_text(it.target, brain=brain)[:120],
            "confirm": bool(it.confirm),
        }
        for it in (intents or [])
    ]
    rec: dict[str, Any] = {
        "ts": round(time.time(), 3),
        "dt": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source": source,
        "utterance": _scrub_log_text(clean_text, brain=brain)[:300],
        "reply_lang": reply_lang or detect_reply_language(clean_text),
        "routed": routed,
        "ok": bool(ok),
        "status": status,
        "app": " ".join((app or "").split())[:80],
        "message": _scrub_log_text(" ".join((message or "").split()), brain=brain)[:200],
    }
    if turn_id:
        rec["turn_id"] = str(turn_id)[:32]
    clean_raw = " ".join((raw_text or "").split()).strip()
    if clean_raw and clean_raw != clean_text:
        rec["raw_text"] = _scrub_log_text(clean_raw, brain=brain)[:300]
    clean_norm = " ".join((normalized_text or "").split()).strip()
    if clean_norm and clean_norm != clean_text:
        rec["normalized_text"] = _scrub_log_text(clean_norm, brain=brain)[:300]
    if stt_provider:
        rec["stt_provider"] = str(stt_provider)[:24]
    if model_used:
        rec["model_used"] = _scrub_log_text(str(model_used), brain=brain)[:80]
    if fallback_reason:
        rec["fallback_reason"] = _scrub_log_text(str(fallback_reason), brain=brain)[:140]
    if verified is not None:
        rec["verified"] = bool(verified)
    if permission:
        rec["permission"] = str(permission)[:24]
    if isinstance(metrics, dict) and metrics:
        rec["metrics"] = metrics
    try:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        with open(target_path, "a", encoding="utf-8", errors="ignore") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except OSError:
        pass

# Tuned to reject quiet room noise/distant voices while keeping normal close-mic speech responsive.
# Set AERO_NOISE_MODE=strict for crowded/TV rooms.
_VAD_MIN_DB = -51.0
_VAD_MARGIN_DB = 10.0
_VAD_START_MS = 120
_VAD_HANGOVER_MS = 500
_VAD_NOISE_DB = -60.0
_VAD_MAX_UTTERANCE_S = 25.0
_DEFAULT_IDLE_SLEEP_S = 120.0


def _active_noise_mode() -> str:
    raw = (os.environ.get("AERO_NOISE_MODE") or "normal").strip().lower()
    return "strict" if raw in {"strict", "noisy", "high"} else "normal"


def is_likely_primary_speech(
    pcm: bytes,
    rate: int,
    *,
    noise_db: float = _VAD_NOISE_DB,
    noise_mode: str | None = None,
) -> tuple[bool, str]:
    """Reject background noise / distant room chatter using SNR, voiced frame count, and level checks."""
    mode = noise_mode or _active_noise_mode()
    min_snr = 15.0 if mode == "strict" else 10.0
    abs_floor = -44.0 if mode == "strict" else -51.0
    min_voiced_frames = 6 if mode == "strict" else 5
    step = max(2, int(rate * 0.03) * 2)
    frames = [rms_dbfs(pcm[i : i + step]) for i in range(0, len(pcm), step) if len(pcm[i : i + step]) >= 2]
    if not frames:
        return False, "empty"
    thresh = max(abs_floor, noise_db + min_snr)
    voiced = [db for db in frames if db >= thresh]
    peak_db = max(frames)
    if peak_db < thresh:
        return False, f"low_snr(peak={peak_db:.1f}<{thresh:.1f})"
    if len(voiced) < min_voiced_frames:
        return False, f"short_voiced({len(voiced)}<{min_voiced_frames})"
    # Reject flat steady hum/fan buzz (speech modulates over syllables; keep safe for synthetic tests >= -48 dBFS).
    sorted_f = sorted(frames)
    median_db = sorted_f[len(sorted_f) // 2]
    if (peak_db - median_db) < 1.5 and (mode == "strict" or peak_db < -48.0):
        return False, f"steady_noise(spread={peak_db - median_db:.1f})"
    return True, "ok"


_VOICE_MUTEX_NAME = "Local\\AeroVoiceStandbyMutex"


def acquire_voice_mutex(name: str = _VOICE_MUTEX_NAME) -> int | None:
    """Acquire a named Win32 single-instance mutex; returns handle or None if already running."""
    if os.name != "nt":
        return -1
    try:
        import ctypes

        k32 = ctypes.windll.kernel32
        k32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_bool, ctypes.c_wchar_p]
        k32.CreateMutexW.restype = ctypes.c_void_p
        k32.GetLastError.argtypes = []
        k32.GetLastError.restype = ctypes.c_uint32
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        k32.SetLastError(0)
        h = k32.CreateMutexW(None, False, name)
        if not h:
            return None
        if int(k32.GetLastError()) == 183:  # ERROR_ALREADY_EXISTS
            k32.CloseHandle(h)
            return None
        return int(h)
    except Exception:
        return -1


def release_voice_mutex(handle: int | None) -> None:
    """Release a handle returned by acquire_voice_mutex."""
    if os.name != "nt" or handle is None or handle <= 0:
        return
    try:
        import ctypes

        k32 = ctypes.windll.kernel32
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        k32.CloseHandle(ctypes.c_void_p(handle))
    except Exception:
        pass


def _probe_http(url: str, timeout: float = 0.8) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return int(getattr(resp, "status", 200)) < 400
    except Exception:
        return False


from .user_config import (
    listening_reply as _listening_reply,
    sleep_reply as _sleep_reply,
    wake_phrase as _wake_phrase_hint,
)

_DEFAULT_WHISPER_PROMPT = (
    "Hey Aero. Chrome, WhatsApp, Antigravity, VS Code, Brave, Edge, Spotify, "
    "Telegram, Notepad, VLC, YouTube, LinkedIn, Gemini, ChatGPT."
)


def _build_whisper_prompt(
    base_prompt: str | None = None,
    *,
    contacts_path: Path | None = None,
    max_chars: int = 420,
) -> str:
    """Build Whisper Hinglish prompt combining base app vocabulary and saved contact names/aliases."""
    from .app_index import ContactStore
    from .user_config import stt_vocab_prompt

    prompt = (base_prompt or os.environ.get("WHISPER_PROMPT") or stt_vocab_prompt() or _DEFAULT_WHISPER_PROMPT).strip()
    extra: list[str] = []
    seen = {tok.lower() for tok in re.findall(r"[A-Za-z0-9]+", prompt)}
    try:
        entries = ContactStore(contacts_path).load_entries() if contacts_path is not None else ContactStore().load_entries()
        for name, info in entries.items():
            for cand in [name, *(info.get("aliases") or [])]:
                clean = " ".join(str(cand).split()).strip()
                if not clean:
                    continue
                key = clean.lower()
                if key not in seen:
                    seen.add(key)
                    extra.append(clean.title() if clean.islower() else clean)
    except Exception:
        pass
    if extra:
        joined = prompt.rstrip(". ") + ". Contacts: " + ", ".join(extra) + "."
        if len(joined) <= max_chars:
            prompt = joined
        else:
            trimmed = prompt.rstrip(". ") + ". Contacts: "
            kept: list[str] = []
            for item in extra:
                cand_s = trimmed + ", ".join(kept + [item]) + "."
                if len(cand_s) > max_chars:
                    break
                kept.append(item)
            if kept:
                prompt = trimmed + ", ".join(kept) + "."
    return prompt[:max_chars]


def ensure_local_servers(
    *,
    aero_home: Path | None = None,
    whisper_prompt: str | None = None,
    wait_s: float = 10.0,
    include_ollama: bool = True,
) -> tuple[bool, bool]:
    """Start detached local Whisper STT and Ollama servers if offline; wait briefly for Whisper."""
    home = aero_home or Path(os.environ.get("AERO_HOME") or DEFAULT_HOME_DIR)
    if aero_home is None and not (home / "whisper.cpp").exists():
        repo_fallback = Path(__file__).resolve().parent.parent
        if (repo_fallback / "whisper.cpp").exists():
            home = repo_fallback
    flags = (
        getattr(subprocess, "CREATE_NO_WINDOW", 0)
        | getattr(subprocess, "DETACHED_PROCESS", 0)
        | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    )
    prompt = _build_whisper_prompt(whisper_prompt)
    try:
        stt_lang = (load_config().stt_language or "").strip()
    except Exception:
        stt_lang = ""

    w_ok = _probe_http("http://127.0.0.1:8178/", timeout=0.8)
    if not w_ok:
        w_exe = home / "whisper.cpp" / "Release" / "whisper-server.exe"
        models_dir = home / "whisper.cpp" / "models"
        w_mod_en = models_dir / "ggml-small.en.bin"
        w_mod_multi = models_dir / "ggml-small-q5_1.bin"
        base_mod = models_dir / "ggml-base.bin"
        pref_w_mod = (os.environ.get("AERO_WHISPER_MODEL") or "auto").strip().lower()
        if pref_w_mod in {"base", "fast"} and base_mod.is_file():
            w_mod = base_mod
        elif stt_lang.startswith("en") and w_mod_en.is_file():
            w_mod = w_mod_en
        elif w_mod_multi.is_file():
            w_mod = w_mod_multi
        else:
            w_mod = base_mod
        if w_exe.is_file() and w_mod.is_file():
            from .resources import get_resource_snapshot, preflight_local_server

            # Prefer lighter ggml-base.bin when RAM/commit headroom is tight.
            snap_w = get_resource_snapshot(cache_ttl_s=2.0)
            if (
                base_mod.is_file()
                and w_mod != base_mod
                and snap_w.ram_total_mb > 0
                and (snap_w.ram_avail_mb < 3500 or (0 < snap_w.commit_avail_mb < 1500))
            ):
                w_mod = base_mod
            ok_pf, pf_why, _pf_meta = preflight_local_server("whisper", model_path=w_mod, snap=snap_w)
            if not ok_pf:
                print(f"[Preflight] Skipped whisper-server: {pf_why}", flush=True)
            else:
                # Measured on i5-11320H: base.bin is fastest at -t 6 (1536ms vs 1943ms), small-q5_1 at -t 4 (9477ms vs 10590ms).
                w_threads = "6" if w_mod.name == "ggml-base.bin" else "4"
                with (
                    open(home / "whisper.log", "w", encoding="utf-8", errors="ignore") as out_f,
                    open(home / "whisper.err.log", "w", encoding="utf-8", errors="ignore") as err_f,
                ):
                    subprocess.Popen(
                        [
                            str(w_exe),
                            "--host", "127.0.0.1",
                            "--port", "8178",
                            "--inference-path", "/v1/audio/transcriptions",
                            "-t", w_threads,
                            "-l", stt_lang or "auto",
                            "-sns",
                            "--prompt", prompt,
                            "-m", str(w_mod),
                        ],
                        cwd=str(w_exe.parent),
                        stdin=subprocess.DEVNULL,
                        stdout=out_f,
                        stderr=err_f,
                        close_fds=True,
                        creationflags=flags,
                    )
                deadline = time.monotonic() + max(0.0, wait_s)
                while time.monotonic() < deadline:
                    if _probe_http("http://127.0.0.1:8178/", timeout=0.6):
                        w_ok = True
                        break
                    time.sleep(0.25)

    if not include_ollama:
        return w_ok, False
    o_ok = _probe_http("http://127.0.0.1:11434/api/tags", timeout=0.8)
    if not o_ok:
        local_app = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        o_exe = Path(local_app) / "Programs" / "Ollama" / "ollama.exe"
        if o_exe.is_file():
            from .resources import preflight_local_server

            try:
                _b_cfg = AeroBrain().load_config()
                _o_model = str(_b_cfg.get("ollama_model") or "qwen3.5:2b")
                _o_url = str(_b_cfg.get("ollama_url") or "http://127.0.0.1:11434/api/chat")
            except Exception:
                _o_model = "qwen3.5:2b"
                _o_url = "http://127.0.0.1:11434/api/chat"
            ok_po, po_why, _po_meta = preflight_local_server("ollama", model_name=_o_model, ollama_url=_o_url)
            if not ok_po:
                print(f"[Preflight] Skipped ollama serve: {po_why}", flush=True)
            else:
                with (
                    open(home / "ollama.log", "w", encoding="utf-8", errors="ignore") as out_f,
                    open(home / "ollama.err.log", "w", encoding="utf-8", errors="ignore") as err_f,
                ):
                    subprocess.Popen(
                        [str(o_exe), "serve"],
                        cwd=str(home),
                        stdin=subprocess.DEVNULL,
                        stdout=out_f,
                        stderr=err_f,
                        close_fds=True,
                        creationflags=flags,
                    )
                o_ok = True
    return w_ok, o_ok


def startup_shortcut_path() -> Path:
    """Windows Startup folder shortcut path for minimized Standby auto-launch."""
    appdata = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
    return Path(appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup" / "Aero Standby.lnk"


def install_startup_shortcut(*, aero_home: Path | None = None, lnk_path: Path | None = None) -> tuple[bool, str]:
    """Create minimized Startup .lnk launching Aero.cmd --startup on Windows login."""
    home = aero_home or Path(os.environ.get("AERO_HOME") or DEFAULT_HOME_DIR)
    aero_cmd = home / "Aero.cmd"
    if not aero_cmd.exists():
        home = Path(__file__).resolve().parent.parent
        aero_cmd = home / "Aero.cmd"
    if not aero_cmd.exists():
        return False, f"Launcher not found: {aero_cmd}"
    lnk = lnk_path or startup_shortcut_path()
    lnk.parent.mkdir(parents=True, exist_ok=True)
    ps = (
        f"$ws = New-Object -ComObject WScript.Shell; "
        f"$sc = $ws.CreateShortcut({json.dumps(str(lnk))}); "
        f"$sc.TargetPath = {json.dumps(str(aero_cmd))}; "
        f"$sc.Arguments = '--startup'; "
        f"$sc.WorkingDirectory = {json.dumps(str(home))}; "
        f"$sc.WindowStyle = 7; "
        f"$sc.Description = {json.dumps(f'Aero Local Voice Assistant (Standby: say {_wake_phrase_hint()})')}; "
        f"$sc.Save()"
    )
    from aero_core.safety.procs import run_tracked

    rc, out_s, err_s = run_tracked(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps],
        timeout=10.0,
    )
    if rc != 0:
        return False, (err_s or out_s or f"exit {rc}").strip()
    return True, f"Installed minimized startup shortcut: {lnk}"


def remove_startup_shortcut(*, lnk_path: Path | None = None) -> tuple[bool, str]:
    """Remove the Windows Startup shortcut if present."""
    lnk = lnk_path or startup_shortcut_path()
    if not lnk.exists():
        return False, f"No startup shortcut at {lnk}"
    lnk.unlink()
    return True, f"Removed startup shortcut: {lnk}"


def warm_ollama_async(
    *,
    generate_url: str = _OLLAMA_GENERATE_URL,
    model: str = "qwen3.5:2b",
    brain: AeroBrain | None = None,
) -> None:
    """Preload the local Ollama fallback model non-blocking only when no cloud key is active."""
    if os.environ.get("AERO_NO_WARMUP") == "1":
        return
    if brain is not None and brain.has_active_cloud_key():
        return

    def _preload() -> None:
        body = json.dumps(
            {
                "model": model,
                "prompt": "",
                "keep_alive": "5m",
                "options": {"num_ctx": 2048},
            }
        ).encode("utf-8")
        req = urllib.request.Request(generate_url, data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=25.0) as resp:
                resp.read()
        except Exception:
            pass

    threading.Thread(target=_preload, name="aero-ollama-warm", daemon=True).start()


def make_voice_vad(rate: int = 16000) -> EnergyVAD:
    """Create EnergyVAD tuned to reject ambient hum/distant voices while keeping close-mic speech fast."""
    strict = _active_noise_mode() == "strict"
    return EnergyVAD(
        rate=rate,
        margin_db=13.0 if strict else _VAD_MARGIN_DB,
        min_db=-44.0 if strict else _VAD_MIN_DB,
        start_ms=150 if strict else _VAD_START_MS,
        hangover_ms=_VAD_HANGOVER_MS,
        max_utterance_s=_VAD_MAX_UTTERANCE_S,
        noise_db=_VAD_NOISE_DB,
    )


def vad_threshold_db(vad: EnergyVAD) -> float:
    """Current effective dBFS trigger threshold of an EnergyVAD instance."""
    return max(vad.min_db, vad.noise_db + vad.margin_db)


def reset_vad(vad: EnergyVAD, *, baseline_noise_db: float | None = None) -> None:
    """Reset VAD utterance buffers/counters cleanly so each new utterance starts fresh."""
    vad._active = False
    vad._voiced_samples = 0
    vad._silent_samples = 0
    vad._steady_samples = 0
    vad._steady_lo = 0.0
    vad._steady_hi = 0.0
    vad._peak_db = -120.0
    vad._buf = bytearray()
    vad._pre = []
    if baseline_noise_db is not None:
        vad.noise_db = baseline_noise_db


_BRIEFING_VOICE_RE = re.compile(
    r"^(?:good\s+morning(?:\s+aero)?|morning\s+briefing|daily\s+briefing|my\s+briefing|"
    r"subah\s+ki\s+briefing|aaj\s+ki\s+briefing|briefing\s+(?:batao|sunao|do)|"
    r"सुबह\s+की\s+ब्रीफिंग|आज\s+की\s+ब्रीफिंग|ब्रीफिंग\s+(?:बताओ|सुनाओ|दो))$",
    re.I,
)


def _is_briefing_phrase(text: str) -> bool:
    clean = " ".join((text or "").replace("’", "'").split()).strip(" .,!?;:-")
    return bool(clean and _BRIEFING_VOICE_RE.match(clean))


def _active_input_device_label() -> str:
    """Return active or preferred input device label without raising."""
    _, lbl = resolve_input_device(load_preferred_mic())
    return lbl


def _drain_chunk_queue(chunk_q: asyncio.Queue[tuple[str, Any]]) -> tuple[bool, BaseException | None]:
    """Drain queued audio chunks while preserving EOF or stream error signals."""
    saw_eof = False
    stream_err: BaseException | None = None
    while not chunk_q.empty():
        kind, payload = chunk_q.get_nowait()
        if kind == "eof":
            saw_eof = True
        elif kind == "error" and stream_err is None:
            stream_err = payload
    return saw_eof, stream_err


def _print_plan(intents) -> None:
    for idx, it in enumerate(intents, 1):
        print(f"  [{idx}] {it.describe()}" + (" (confirm required)" if it.confirm else ""))


def _not_understood_hint(text: str) -> str:
    return (
        f"[Not understood] '{text}' — try 'open <app/folder>', 'read screen', 'explain this error', "
        "'summarize clipboard', 'open latest download', 'message <name> <text>', or 'which ai'"
    )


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


async def _run_text(
    text: str,
    *,
    dry_run: bool,
    use_overlay: bool,
    router: IntentRouter | None = None,
    use_llm: bool = True,
    overlay: OverlayUI | None = None,
    scheduler: ScheduleManager | None = None,
    interactive: bool = False,
    utterance_log: Path | None = None,
) -> int:
    router = router or IntentRouter()
    src = "dry" if dry_run else ("repl" if interactive else "text")
    if dry_run or not use_llm:
        intents = router.route(text)
    else:
        from .executor import fast_open_app_intent

        fast_it = fast_open_app_intent(text, getattr(router, "app_index", None), raw_text=text)
        intents = [fast_it] if fast_it is not None else await asyncio.to_thread(router.route_with_llm, text)
    if not intents:
        if getattr(router, "last_llm_unavailable", False):
            err_msg = str(getattr(router, "last_llm_error", "") or "All AI providers are currently unavailable.")
            print(f"[AI unavailable] {err_msg}")
            log_utterance(
                text,
                source=src,
                intents=[],
                ok=False,
                status="ai_unavailable",
                message=err_msg,
                reply_lang=router.last_reply_lang,
                app=get_foreground_title(),
                path=utterance_log,
                brain=router.brain,
            )
            return 1
        print(_not_understood_hint(text))
        log_utterance(
            text,
            source=src,
            intents=[],
            ok=False,
            status="not_understood",
            reply_lang=router.last_reply_lang,
            app=get_foreground_title(),
            path=utterance_log,
            brain=router.brain,
        )
        return 1
    if dry_run:
        print(f"Dry-run plan for {text!r}:")
        _print_plan(intents)
        log_utterance(
            text,
            source="dry",
            intents=intents,
            ok=True,
            status="dry_run",
            reply_lang=router.last_reply_lang,
            app=get_foreground_title(),
            path=utterance_log,
            brain=router.brain,
        )
        return 0

    ks = KillSwitch()
    own_overlay = overlay is None
    overlay_obj = overlay if overlay is not None else OverlayUI(enabled=use_overlay).start()
    own_sched = scheduler is None
    sched_obj = scheduler if scheduler is not None else ScheduleManager()
    monitor = UserInputMonitor(ks).start()
    try:
        executor = WindowsExecutor(
            overlay=overlay_obj,
            killswitch=ks,
            scheduler=sched_obj,
            brain=router.brain,
            memory=router.memory,
        )
        print(f"Plan: {', '.join(i.describe() for i in intents)}")
        results = await asyncio.to_thread(executor.run_all, intents, reply_lang=router.last_reply_lang)
        for res in results:
            tag = "OK" if res.ok else "FAIL"
            print(f"  [{tag}] {res.message}")
        if interactive and any(r.action_taken == "await_send_confirm" for r in results):
            try:
                ans = (await asyncio.to_thread(input, "[confirm] Send WhatsApp message now? [y/N]: ")).strip().lower()
            except (EOFError, KeyboardInterrupt):
                ans = ""
            if ans in {"y", "yes", "haan", "ha"}:
                send_it = next((i for i in intents if i.kind == "send_message"), None)
                c_res = await asyncio.to_thread(
                    executor.confirm_whatsapp_send,
                    send_it.target if send_it else "",
                    reply_lang=router.last_reply_lang,
                )
                results.append(c_res)
                print(f"  [{'OK' if c_res.ok else 'FAIL'}] {c_res.message}")
            else:
                print("  [OK] Kept draft in WhatsApp (not sent).")
        fg_now = get_foreground_title()
        all_ok = all(r.ok for r in results) if results else False
        last_msg = results[-1].message if results else ""
        if results:
            router.remember(text, last_msg, app=fg_now)
        log_utterance(
            text,
            source=src,
            intents=intents,
            ok=all_ok,
            status="ok" if all_ok else "exec_failed",
            message=last_msg,
            reply_lang=router.last_reply_lang,
            app=fg_now,
            path=utterance_log,
            brain=router.brain,
        )
        if own_overlay and overlay_obj.enabled:
            await asyncio.sleep(0.75)
        return 0 if all(r.ok for r in results) else 1
    finally:
        monitor.stop()
        if own_sched:
            sched_obj.clear_timers()
        if own_overlay:
            overlay_obj.stop()
        elif overlay_obj.enabled:
            overlay_obj.show_status("Aero Ready", "#38bdf8")


_MID_TTS_STOP_RE = re.compile(
    r"^(?:stop(?:\s+speaking|\s+talking)?|ruko|ruk\s+jao|bas(?:\s+karo)?|chup(?:\s+ho\s+jao)?|"
    r"cancel|quiet|enough|shut\s+up|hold\s+on|wait|रुको|बस(?:\s+करो)?|चुप(?:\s+हो\s+जाओ)?)$",
    re.I,
)


def format_stt_error_tag(err: str) -> str:
    """Extract a safe, secret-free error tag (status/class only) for STT fallback logging."""
    low = (err or "").lower()
    if "quota" in low:
        return "quota"
    m = re.search(r"\b(?:http\s*)?([45]\d{2})\b", low)
    if m:
        return f"http_{m.group(1)}"
    if any(tok in low for tok in ("readtimeout", "connecttimeout", "timeoutexception", "pooltimeout", "timeout", "timed out")):
        return "timeout"
    if any(tok in low for tok in ("connecterror", "getaddrinfo", "dns", "sslerror", "ssl", "connection", "network")):
        return "network"
    if any(tok in low for tok in ("jsondecodeerror", "invalid json", "json decode")):
        return "invalid_json"
    if "empty" in low or "no text returned" in low:
        return "empty_output"
    if "unavailable" in low or "no api key" in low:
        return "unavailable"
    return "error"


_STT_SAFE_EXC_CLASS_RE = re.compile(
    r"\b(ReadTimeout|ConnectTimeout|WriteTimeout|PoolTimeout|TimeoutException|"
    r"ConnectError|RemoteProtocolError|NetworkError|SSLError|JSONDecodeError|"
    r"HTTPStatusError|RequestError|OSError|URLError|TimeoutError|ValueError)\b"
)


def _format_stt_error_detail(err: str, tag: str) -> str:
    """Return a sanitized exception class or HTTP status code (never raw body or secrets)."""
    raw = err or ""
    m_cls = _STT_SAFE_EXC_CLASS_RE.search(raw)
    if m_cls:
        return m_cls.group(1)
    m_http = re.search(r"(?i)\bhttp\s*([45]\d{2})\b", raw)
    if m_http and tag != f"http_{m_http.group(1)}":
        return f"HTTP {m_http.group(1)}"
    return ""


def _stt_cooldown_seconds(tag: str, err: str = "") -> float:
    """Return STT-only cooldown duration for a sanitized error tag (honoring Retry-After text on 429)."""
    if tag == "http_429":
        parsed = AeroBrain._parse_retry_after_s(err)
        if parsed is not None:
            return parsed
        return 60.0
    if tag == "quota":
        return 300.0
    if tag == "http_404":
        return 180.0
    if tag in {"http_401", "http_403"}:
        return 60.0
    if tag in {"invalid_json", "empty_output", "timeout", "network", "http_400"} or tag.startswith("http_5"):
        return 30.0
    return 0.0


class HybridSTT:
    """Bilingual (English/Hindi/Hinglish) Groq + Gemini STT with automatic local Whisper fallback."""

    def __init__(self, brain: AeroBrain, fallback: LocalWhisper) -> None:
        self.brain = brain
        self.fallback = fallback
        self.last_provider: str = ""
        self.last_fallback_reason: str = ""
        self.last_error_by_provider: dict[str, str] = {}
        self.last_retry_used: bool = False
        self._groq_cooldown_until = 0.0
        self._gemini_cooldown_until = 0.0
        self._last_err_log_ts: dict[str, tuple[str, float]] = {}

    def _note_stt_fallback(self, provider: str, err: str) -> str:
        tag = format_stt_error_tag(err)
        detail = _format_stt_error_detail(err, tag)
        self.last_error_by_provider[provider] = tag
        self.last_fallback_reason = f"{provider}:{tag}"
        now = time.monotonic()
        prev = self._last_err_log_ts.get(provider)
        log_key = f"{tag}:{detail}" if detail else tag
        if prev is None or prev[0] != log_key or (now - prev[1]) >= 15.0:
            self._last_err_log_ts[provider] = (log_key, now)
            suffix = f" ({detail})" if detail else ""
            print(f"[STT fallback] {provider} -> {tag}{suffix}; trying next backend.", flush=True)
        return tag

    @staticmethod
    def _needs_hi_retry(text: str, pcm: bytes, rate: int) -> bool:
        s = (text or "").strip()
        if not s or (len(pcm) / 2 / max(1, rate)) < 0.8:
            return False
        other_non_latin = sum(
            1 for ch in s if ord(ch) > 127 and ch.isalpha() and not ("\u0900" <= ch <= "\u097f")
        )
        ascii_n = sum(1 for ch in s if "a" <= ch.lower() <= "z")
        hi_n = sum(1 for ch in s if "\u0900" <= ch <= "\u097f" and ch.isalpha())
        if other_non_latin >= 2 and other_non_latin >= ascii_n and hi_n == 0:
            return True
        if is_unclear_transcript(s) and (other_non_latin > 0 or len(s.split()) >= 2):
            return True
        return False

    async def _call_groq_once(self, pcm: bytes, rate: int, *, language: str = "") -> Any:
        fn = self.brain.transcribe_audio_groq
        if language and "language" in inspect.signature(fn).parameters:
            return await asyncio.to_thread(fn, pcm, rate, language=language)
        return await asyncio.to_thread(fn, pcm, rate)

    async def transcribe(self, pcm: bytes, rate: int, *, local_only: bool = False) -> str:
        self.last_fallback_reason = ""
        self.last_retry_used = False
        if local_only:
            self.last_provider = "local"
            return await self.fallback.transcribe(pcm, rate)
        cfg = self.brain.load_config()
        try:
            default_lang = (load_config().stt_language or "").strip()
        except Exception:
            default_lang = ""
        now = time.monotonic()
        if cfg["mode"] != "ollama":
            if now >= self._groq_cooldown_until and self.brain.get_key("groq"):
                rep = await self._call_groq_once(pcm, rate, language=default_lang)
                if rep.ok:
                    self.last_provider = "groq"
                    self.last_error_by_provider.pop("groq", None)
                    txt = rep.text
                    if self._needs_hi_retry(txt, pcm, rate) and "language" in inspect.signature(self.brain.transcribe_audio_groq).parameters:
                        self.last_retry_used = True
                        rep2 = await self._call_groq_once(pcm, rate, language="hi")
                        if rep2.ok and rep2.text and not is_unclear_transcript(rep2.text):
                            return rep2.text
                    return txt
                tag = self._note_stt_fallback("groq", rep.error)
                cd_s = _stt_cooldown_seconds(tag, rep.error)
                if cd_s > 0.0:
                    self._groq_cooldown_until = now + cd_s
            elif now < self._groq_cooldown_until and self.brain.get_key("groq"):
                self.last_fallback_reason = "groq:cooldown"
            if now >= self._gemini_cooldown_until and self.brain.get_key("gemini"):
                rep = await asyncio.to_thread(self.brain.transcribe_audio, pcm, rate)
                if rep.ok:
                    self.last_provider = "gemini"
                    self.last_error_by_provider.pop("gemini", None)
                    return rep.text
                tag = self._note_stt_fallback("gemini", rep.error)
                cd_s = _stt_cooldown_seconds(tag, rep.error)
                if cd_s > 0.0:
                    self._gemini_cooldown_until = now + cd_s
            elif now < self._gemini_cooldown_until and self.brain.get_key("gemini"):
                self.last_fallback_reason = self.last_fallback_reason or "gemini:cooldown"
        self.last_provider = "local"
        return await self.fallback.transcribe(pcm, rate)


DEFAULT_VOICE_CONFIG_PATH = DEFAULT_HOME_DIR / "voice.json"


def load_voice_settings(path: Path | None = None) -> dict[str, Any]:
    """Read optional ~/.aero/voice.json preferences (PTT on, Double-Space opt-in, echo-safe barge-in auto)."""
    p = path or DEFAULT_VOICE_CONFIG_PATH
    raw_bi = os.environ.get("AERO_TTS_BARGE_IN", "auto").strip().lower()
    out: dict[str, Any] = {
        "ptt_enabled": os.environ.get("AERO_PTT", "1").strip().lower() not in {"0", "off", "false", "no"},
        "double_space": os.environ.get("AERO_DOUBLE_SPACE", "0").strip().lower() in {"1", "on", "true", "yes"},
        "barge_in_during_tts": raw_bi if raw_bi in {"auto", "on", "off"} else "auto",
        "show_latency": os.environ.get("AERO_VOICE_METRICS", "0").strip().lower() in {"1", "on", "true", "yes"},
        "duplicate_app_window_s": max(0.0, float(os.environ.get("AERO_DUP_APP_WINDOW_S", "3.0") or 3.0)),
    }
    if p.is_file():
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                if isinstance(raw.get("ptt_enabled"), bool):
                    out["ptt_enabled"] = raw["ptt_enabled"]
                if isinstance(raw.get("double_space"), bool):
                    out["double_space"] = raw["double_space"]
                if isinstance(raw.get("barge_in_during_tts"), str) and raw["barge_in_during_tts"].strip().lower() in {"auto", "on", "off"}:
                    out["barge_in_during_tts"] = raw["barge_in_during_tts"].strip().lower()
                if isinstance(raw.get("show_latency"), bool):
                    out["show_latency"] = raw["show_latency"]
                if isinstance(raw.get("duplicate_app_window_s"), (int, float)):
                    out["duplicate_app_window_s"] = max(0.0, float(raw["duplicate_app_window_s"]))
        except Exception:
            pass
    return out


def apply_learned_voice_defaults(
    v_settings: dict[str, bool],
    *,
    memory: Any = None,
    env: dict[str, str] | None = None,
) -> dict[str, bool]:
    """Overlay approved voice preferences without overriding explicit env vars or disabling safety."""
    merged = dict(v_settings)
    cur_env = os.environ if env is None else env
    try:
        from .learning import LearningEngine

        eng = LearningEngine(memory) if memory is not None else LearningEngine()
        defs = eng.resolve_runtime_defaults()
        if "ptt_enabled" in defs and "AERO_PTT" not in cur_env:
            merged["ptt_enabled"] = bool(defs["ptt_enabled"])
        if "double_space" in defs and "AERO_DOUBLE_SPACE" not in cur_env:
            merged["double_space"] = bool(defs["double_space"])
        if "speak_replies" in defs and "AERO_TTS" not in cur_env:
            merged["speak_replies"] = bool(defs["speak_replies"])
    except Exception:
        pass
    return merged


def match_tab_choice(text: str) -> str | None:
    """Classify a voice reply to 'play existing tab or open new tab?' -> 'reuse' | 'new_tab' | 'cancel' | None."""
    low = " ".join((text or "").lower().replace("’", "'").split()).strip(" .!?,।")
    if not low:
        return None
    if re.search(r"\b(?:new\s+tab|naya\s+tab|naye\s+tab|alag\s+tab|dusre\s+tab|doosre\s+tab|open\s+new|another\s+tab)\b", low) or "नया टैब" in low or "नए टैब" in low or "अलग टैब" in low:
        return "new_tab"
    if re.search(r"\b(?:existing|same\s+tab|current\s+tab|resume|isko|isiko|isey|ise|yehi|yahi|wahi|purane|purana|play\s+this|play\s+that|continue)\b", low) or "इसे" in low or "यही" in low or "वही" in low or "पुराने" in low:
        return "reuse"
    if re.search(r"\b(?:cancel|stop|no|nahi|rehne\s+do|mat\s+karo|leave\s+it)\b", low) or "नहीं" in low or "रद्द" in low or "रहने दो" in low:
        return "cancel"
    return None


_WHISPER_OFFLINE_MSG = "Local Whisper (:8178) offline — press Ctrl+Alt+Space or run /doctor."


def _is_local_whisper_offline_error(exc: Exception) -> bool:
    """True when local Whisper loopback server is unreachable (connection refused/timeout)."""
    msg = str(exc or "").lower()
    if "no local whisper server" in msg or "local whisper (:8178) offline" in msg:
        return True
    cause = getattr(exc, "__cause__", None)
    if isinstance(exc, ConnectionError) or isinstance(cause, ConnectionError):
        return True
    return any(tok in type(cause or exc).__name__.lower() for tok in ("connecterror", "connecttimeout"))


def _format_stt_error_for_cli(exc: Exception) -> str:
    """Map Mac-specific core STT messages to actionable Windows/Aero CLI text."""
    if _is_local_whisper_offline_error(exc):
        return _WHISPER_OFFLINE_MSG
    return str(exc)


async def _run_voice(
    *,
    use_overlay: bool,
    standby: bool = False,
    audio_source=None,
    stt=None,
    router: IntentRouter | None = None,
    executor: WindowsExecutor | None = None,
    vad: EnergyVAD | None = None,
    use_llm: bool = True,
    use_tts: bool | None = None,
    speaker: Speaker | None = None,
    overlay: OverlayUI | None = None,
    scheduler: ScheduleManager | None = None,
    interactive: bool = False,
    utterance_log: Path | None = None,
    idle_sleep_s: float = _DEFAULT_IDLE_SLEEP_S,
    ptt_enabled: bool | None = None,
    double_space: bool | None = None,
    whisper_ready: bool | None = None,
    wake_engine: Any = None,
) -> int:
    cfg = load_config()
    whisper_url = cfg.base_url_unchecked("whisper-local") or _WHISPER_BASE_URL
    router = router or IntentRouter()
    if stt is None:
        local_stt = LocalWhisper("", whisper_url, language=cfg.stt_language)
        stt = HybridSTT(brain=router.brain, fallback=local_stt)
    ks = executor.killswitch if executor is not None else KillSwitch()
    own_overlay = executor is None and overlay is None
    own_sched = executor is None and scheduler is None

    loop = asyncio.get_running_loop()
    chunk_q: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
    active = not standby
    monitor: UserInputMonitor | None = None

    def _post_reminder(msg: str) -> None:
        try:
            loop.call_soon_threadsafe(chunk_q.put_nowait, ("reminder", msg))
        except RuntimeError:
            pass

    def _post_ptt_wake() -> None:
        try:
            loop.call_soon_threadsafe(chunk_q.put_nowait, ("ptt_wake", None))
        except RuntimeError:
            pass

    def _post_double_space() -> None:
        try:
            loop.call_soon_threadsafe(chunk_q.put_nowait, ("double_space_toggle", None))
        except RuntimeError:
            pass

    if executor is None:
        overlay_obj = overlay if overlay is not None else OverlayUI(enabled=use_overlay).start()
        sched_obj = scheduler if scheduler is not None else ScheduleManager(on_reminder=_post_reminder, memory=router.memory)
        prev_cb = sched_obj.on_reminder
        sched_obj.on_reminder = _post_reminder
        if scheduler is None:
            sched_obj.restore_timers()
        executor = WindowsExecutor(
            overlay=overlay_obj,
            killswitch=ks,
            scheduler=sched_obj,
            brain=router.brain,
            memory=router.memory,
        )
    else:
        overlay_obj = executor.overlay if executor.overlay is not None else OverlayUI(enabled=False)
        sched_obj = getattr(executor, "scheduler", None)
        prev_cb = getattr(sched_obj, "on_reminder", None)
    overlay = overlay_obj
    remote_stop_live = audio_source is None
    if remote_stop_live and hasattr(overlay, "state_path") and getattr(overlay, "state_path", None) is None:
        from .desktop_state import DEFAULT_DESKTOP_STATE_PATH

        overlay.state_path = DEFAULT_DESKTOP_STATE_PATH
    last_stop_poll_ts = 0.0

    speaker_enabled = use_tts if use_tts is not None else (audio_source is None)
    own_speaker = speaker is None
    speaker_obj = speaker if speaker is not None else Speaker(enabled=speaker_enabled)
    if speaker_obj.enabled:
        speaker_obj.start()
    prev_notify_fn = getattr(executor, "notify_fn", None)
    attached_notify = False
    if hasattr(executor, "notify_fn") and prev_notify_fn is None and speaker_obj.enabled:
        def _notify_sync(msg: str, lang: str = "en") -> None:
            if not speaker_obj.enabled or ks.stopped:
                return
            spoken = format_speech_text(msg, max_chars=220)
            if not spoken:
                return
            say_kw: dict[str, Any] = {"clean": False}
            if "lang" in inspect.signature(speaker_obj.say_sync).parameters:
                say_kw["lang"] = lang
            speaker_obj.say_sync(spoken, **say_kw)

        executor.notify_fn = _notify_sync
        attached_notify = True
    if audio_source is None:
        warm_ollama_async(brain=router.brain)

    def _wake_loop() -> None:
        try:
            loop.call_soon_threadsafe(chunk_q.put_nowait, ("kill", None))
        except RuntimeError:
            pass

    def _on_kill() -> None:
        if active_cancel_evt is not None:
            active_cancel_evt.set()
        speaker_obj.cancel()
        _set_ov_state("blocked", "Stopped (Esc x2)", fallback_color="#ef4444")
        _wake_loop()

    def _start_active_monitor() -> None:
        nonlocal monitor
        if monitor is None:
            monitor = UserInputMonitor(ks, on_kill=_on_kill).start()

    def _stop_active_monitor() -> None:
        nonlocal monitor
        if monitor is not None:
            monitor.stop()
            monitor = None

    def _reset_killswitch() -> None:
        ks._stopped.clear()
        ks.reason = None
        ks._last_esc = None

    pending_send: dict[str, Any] | None = None
    pending_ide_send: dict[str, Any] | None = None
    pending_confirm: dict[str, Any] | None = None
    pending_followup: dict[str, Any] | None = None
    pending_clarify: dict[str, Any] | None = None
    paused_clarify: dict[str, Any] | None = None
    last_clarify_slot: str = ""
    pending_tab_choice: dict[str, Any] | None = None
    turn_seq = 0
    turn_gen = 0
    active_cancel_evt: threading.Event | None = None
    consumed_turn_ids: set[str] = set()
    recent_barge_fp: tuple[str, float] = ("", 0.0)
    last_standby_log_ts = 0.0
    standby_suppressed = 0
    local_whisper_ready = True if whisper_ready is None else bool(whisper_ready)
    local_whisper_retry_backoff_s = 30.0 if (standby and not local_whisper_ready) else 5.0
    local_whisper_retry_at = (time.monotonic() + 30.0) if (standby and not local_whisper_ready) else 0.0
    stt_err_last_msg = ""
    stt_err_last_ts = 0.0
    stt_err_suppressed = 0
    stt_err_backoff_s = 0.5
    follow_up_enabled = os.environ.get("AERO_FOLLOWUP", "1").strip().lower() not in {"0", "off", "false", "no"}
    try:
        max_noise_streak = max(1, int(os.environ.get("AERO_MAX_CONSECUTIVE_NOISE", "3")))
    except ValueError:
        max_noise_streak = 3
    noise_streak = 0
    last_active_ts = time.monotonic()
    from .audio_pipeline import AudioChunk as _WakeAudioChunk
    from .wake_engine import SherpaOnnxWakeEngine, WakeState as _WakeState, resolve_wake_engine_mode

    wake_mode = resolve_wake_engine_mode()
    wake_engine_obj: Any = wake_engine
    if wake_engine_obj is None and standby and wake_mode == "sherpa":
        wake_auto_gain = os.environ.get("AERO_WAKE_AUTO_GAIN", "1").strip().lower() not in {"0", "off", "false", "no"}
        wake_engine_obj = SherpaOnnxWakeEngine(
            mic_identity=_active_input_device_label(),
            auto_gain=wake_auto_gain,
        )
    wake_engine_active = False
    wake_engine_failed = False
    wake_seq = 0
    if standby and wake_engine_obj is not None:
        if wake_engine_obj.start():
            wake_engine_active = True
            print(f"[Wake] Streaming local engine active: {wake_engine_obj.get_status().engine} (no Whisper in standby).", flush=True)
        else:
            wake_engine_failed = True
            w_err = wake_engine_obj.get_status().error
            print(
                f"[Wake] Warning: streaming wake engine failed ({w_err}). "
                "Push-to-Talk (Ctrl+Alt+Space) remains ready; NOT falling back to slow Whisper standby.",
                flush=True,
            )

    def _set_ov_state(state: str, detail: str = "", *, fallback_text: str = "", fallback_color: str = "#38bdf8") -> None:
        fn = getattr(overlay, "set_state", None)
        if callable(fn):
            try:
                fn(state, detail)
                return
            except Exception:
                pass
        if fallback_text or detail:
            overlay.show_status(fallback_text or detail, fallback_color)

    def _bump_turn_gen() -> tuple[int, threading.Event]:
        nonlocal turn_gen, active_cancel_evt
        if active_cancel_evt is not None:
            active_cancel_evt.set()
        turn_gen += 1
        active_cancel_evt = threading.Event()
        return turn_gen, active_cancel_evt

    def _is_turn_stale(my_gen: int, my_cancel: threading.Event | None) -> bool:
        return bool(my_gen != turn_gen or ks.stopped or (my_cancel is not None and my_cancel.is_set()))

    def _new_turn_id() -> str:
        nonlocal turn_seq
        turn_seq += 1
        return f"t{turn_seq}-{uuid.uuid4().hex[:6]}"

    def _idle_status() -> tuple[str, str]:
        if standby and not active:
            if wake_engine_failed:
                return "Wake off · PTT: Ctrl+Alt+Space", "#f59e0b"
            if wake_engine_active:
                return f"Wake ready: {_wake_phrase_hint()}", "#64748b"
            if not local_whisper_ready:
                return "Whisper off · PTT: Ctrl+Alt+Space", "#f59e0b"
            return f"Standby: {_wake_phrase_hint()}", "#64748b"
        if pending_send is not None and time.monotonic() <= float(pending_send.get("expires", 0.0)):
            return "Confirm send? Say Yes/No", "#f59e0b"
        if pending_ide_send is not None and time.monotonic() <= float(pending_ide_send.get("expires", 0.0)):
            return "Confirm IDE send? Say Yes/No", "#f59e0b"
        if pending_confirm is not None and time.monotonic() <= float(pending_confirm.get("expires", 0.0)):
            return "Confirm? Say Yes/No", "#f59e0b"
        if pending_clarify is not None and time.monotonic() <= float(pending_clarify.get("expires", 0.0)):
            return "Waiting for your reply...", "#38bdf8"
        if pending_tab_choice is not None and time.monotonic() <= float(pending_tab_choice.get("expires", 0.0)):
            return "Play existing or new tab?", "#f59e0b"
        return "Listening...", "#38bdf8"

    prev_sigint = None
    installed_sigint = False
    if threading.current_thread() is threading.main_thread():
        def _on_sigint(_signum, _frame) -> None:
            if ks.stopped:
                if installed_sigint:
                    signal.signal(signal.SIGINT, prev_sigint)
                raise KeyboardInterrupt
            try:
                loop.call_soon_threadsafe(ks.trigger, "Ctrl+C")
                loop.call_soon_threadsafe(chunk_q.put_nowait, ("kill", None))
            except RuntimeError:
                raise KeyboardInterrupt

        try:
            prev_sigint = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGINT, _on_sigint)
            installed_sigint = True
        except ValueError:
            installed_sigint = False

    if active:
        _start_active_monitor()
    vad = vad or make_voice_vad(rate=16000)

    v_settings = apply_learned_voice_defaults(load_voice_settings(), memory=getattr(router, "memory", None))
    ptt_listener = None
    ptt_active_label = ""
    use_ptt = v_settings["ptt_enabled"] if ptt_enabled is None else bool(ptt_enabled)
    if standby and audio_source is None and use_ptt:
        from .health_ptt import GlobalPushToTalk

        cand_ptt = GlobalPushToTalk(on_trigger=_post_ptt_wake)
        ptt_ok, ptt_msg = cand_ptt.start()
        if ptt_ok:
            ptt_listener = cand_ptt
            ptt_active_label = cand_ptt.label
        elif ptt_msg:
            print(f"[PTT] Warning: {ptt_msg} Continuing with wake word.", file=sys.stderr, flush=True)

    ds_watcher = None
    use_ds = v_settings["double_space"] if double_space is None else bool(double_space)
    if standby and audio_source is None and use_ds:
        from .double_space import WindowsSpaceWatcher

        cand_ds = WindowsSpaceWatcher(on_double=_post_double_space)
        ds_ok, ds_msg = cand_ds.start()
        if ds_ok:
            ds_watcher = cand_ds
        elif ds_msg:
            print(f"[DoubleSpace] Warning: {ds_msg}", file=sys.stderr, flush=True)

    mic_label = _active_input_device_label()
    init_thresh = vad_threshold_db(vad)
    lang_label = cfg.stt_language or "auto"
    from .resources import format_resource_summary
    from .speaker import get_default_output_info, is_bt_hfp_output_conflict
    from .terminal_ui import TerminalMicMeter, render_startup_banner

    mic_meter = TerminalMicMeter()
    out_info = get_default_output_info()
    out_label = str(out_info.get("name") or "unknown")
    bt_out_conflict = is_bt_hfp_output_conflict(mic_label, out_label)

    def _aero_build_stamp() -> str:
        try:
            here = Path(__file__).resolve().parent
            mt = max(
                (here / fn).stat().st_mtime
                for fn in ("runner.py", "router.py", "brain.py", "mic_config.py", "job_assistant.py")
                if (here / fn).is_file()
            )
            return time.strftime("%Y-%m-%d %H:%M", time.localtime(mt))
        except Exception:
            return "unknown"

    build_stamp = _aero_build_stamp()

    if standby:
        extras = [
            f"Build: {build_stamp}",
            f"Mic: {mic_label}",
            f"Out: {out_label}",
            f"VAD threshold: {init_thresh:.1f} dBFS (min={vad.min_db:.1f}, margin={vad.margin_db:.1f} dB) | STT lang: {lang_label} | Voice: {'on' if speaker_obj.enabled else 'off'}",
            f"Wake word : '{_wake_phrase_hint()}' (or '{_wake_phrase_hint()} open Chrome')",
        ]
        if bt_out_conflict:
            extras.append("Audio: BT mic + Headphones share device (switch output to Realtek if silent).")
        if "(saved mic" in mic_label.lower():
            extras.append("Mic notice: saved mic offline -> using fallback. Reconnect headset & say 'use earbud mic' (or run 'aero mic status').")
        if ptt_active_label:
            extras.append(f"Push-to-Talk: {ptt_active_label} (press anytime to wake)")
        if ds_watcher is not None:
            extras.append("Double-Space: tap Space twice quickly to toggle Standby/Active")
        extras.append("Sleep/Quit: 'go to sleep' / 'stop listening' / Esc x2 | 'exit aero' or Ctrl+C")
        if standby and wake_engine_failed:
            tip = (
                "Aero Standby Degraded (Wake engine unavailable)",
                "Push-to-Talk (Ctrl+Alt+Space) remains ready (no slow Whisper standby).",
                "Check sherpa-onnx install & model files, or set AERO_WAKE_ENGINE=legacy.",
            )
        elif standby and wake_engine_active:
            tip = (
                "Aero Standby Ready (sherpa-onnx streaming wake -> Hybrid STT)",
                f"Say '{_wake_phrase_hint()}' or press Ctrl+Alt+Space to wake.",
                "Live mic wave below shows real-time audio level entering Aero.",
            )
        elif standby and not local_whisper_ready:
            tip = (
                "Aero Standby Degraded (Local Whisper :8178 offline)",
                "Wake phrase paused until Whisper recovers (auto-retries when headroom allows).",
                "Press Ctrl+Alt+Space (Push-to-Talk) for cloud STT, or run /doctor.",
            )
        else:
            tip = (
                "Aero Standby Ready (Local Whisper pre-wake -> Hybrid STT)",
                f"Say '{_wake_phrase_hint()}' or press Ctrl+Alt+Space to wake.",
                "Run 'aero' then /keys to add/remove API keys or custom multimodal models.",
            )
        print(
            render_startup_banner(
                router.brain,
                resource_line=format_resource_summary(),
                subtitle="Standby",
                extra_lines=extras,
                tip_override=tip,
            ),
            flush=True,
        )
    else:
        extras = [
            f"Build: {build_stamp}",
            f"Mic: {mic_label}",
            f"VAD threshold: {init_thresh:.1f} dBFS (min={vad.min_db:.1f}, margin={vad.margin_db:.1f} dB) | STT lang: {lang_label} | Voice: {'on' if speaker_obj.enabled else 'off'}",
            "Speak naturally: 'open chrome', 'set brightness 50%', 'message rahul hi', 'mute voice'",
            "Stop/Quit: 'stop listening', 'exit voice', or press Esc twice",
        ]
        tip = (
            "Aero Voice Ready (Whisper + Multi-Brain Router)",
            "Listening continuously — speak in English, Hinglish, or Hindi.",
            "Run 'aero' then /keys to add/remove API keys or custom multimodal models.",
        )
        print(
            render_startup_banner(
                router.brain,
                resource_line=format_resource_summary(),
                subtitle="Voice",
                extra_lines=extras,
                tip_override=tip,
            ),
            flush=True,
        )
    idle_txt, idle_col = _idle_status()
    overlay.show_status(idle_txt, idle_col)

    from .voice_metrics import VoiceTurnMetrics, format_metrics_line, should_enable_tts_barge_in

    barge_in_enabled = should_enable_tts_barge_in(str(v_settings.get("barge_in_during_tts", "auto")), mic_label)
    show_latency = bool(v_settings.get("show_latency", False))
    if executor is not None and hasattr(executor, "dup_suppress_s"):
        executor.dup_suppress_s = float(v_settings.get("duplicate_app_window_s", 3.0))

    def _on_mic_fallback(msg: str) -> None:
        nonlocal mic_label, barge_in_enabled
        mic_label = msg if "IN[" in msg else "OS default input (fallback)"
        # Disable auto mid-TTS barge-in whenever we fall back to built-in speaker/mic to prevent self-echo.
        if str(v_settings.get("barge_in_during_tts", "auto")).strip().lower() not in {"1", "on", "true", "yes"}:
            barge_in_enabled = False
        overlay.show_status("Mic fell back — barge-in off", "#f59e0b")

    if audio_source is not None:
        stream = audio_source
    else:
        _init_mic_idx, _init_mic_lbl = resolve_input_device(load_preferred_mic())
        stream = mic_chunks_for_device(device=_init_mic_idx, rate=16000, on_fallback=_on_mic_fallback)
    discard_audio = False
    baseline_noise_db = vad.noise_db
    stream_eof = False
    stream_err: BaseException | None = None
    last_rate = 16000
    last_tts_metrics: dict[str, Any] = {"first_audio_ms": 0, "first_audio_ts": 0.0, "barge_in": False, "interrupted_cmd": ""}
    last_wake_meta: dict[str, Any] = {"source": "", "inference_ms": 0.0, "detection_latency_ms": 0.0}
    last_tts_err_logged = ""

    def _reset_tts_metrics() -> None:
        last_tts_metrics["first_audio_ms"] = 0
        last_tts_metrics["first_audio_ts"] = 0.0
        last_tts_metrics["barge_in"] = False
        last_tts_metrics["interrupted_cmd"] = ""

    def _set_wake_meta(source: str, inference_ms: float = 0.0, detection_latency_ms: float = 0.0) -> None:
        last_wake_meta["source"] = source
        last_wake_meta["inference_ms"] = float(inference_ms or 0.0)
        last_wake_meta["detection_latency_ms"] = float(detection_latency_ms or 0.0)

    def _drain_audio_chunks_only() -> None:
        """Drop stale queued PCM chunks while preserving control events (eof/error/kill/reminder/ptt)."""
        kept: list[tuple[str, Any]] = []
        while True:
            try:
                it = chunk_q.get_nowait()
            except asyncio.QueueEmpty:
                break
            if it[0] != "chunk":
                kept.append(it)
        for it in kept:
            chunk_q.put_nowait(it)

    async def _watch_mid_tts_barge_in(stop_evt: asyncio.Event, *, grace_s: float = 0.45) -> tuple[bool, str]:
        """Watch mic stream during TTS playback with startup grace and +8 dB / 320 ms speech gate."""
        if not barge_in_enabled:
            await stop_evt.wait()
            return False, ""
        # Drop stale buffered PCM chunks captured before speech began without swallowing control events.
        _drain_audio_chunks_only()
        if grace_s > 0.0:
            try:
                await asyncio.wait_for(stop_evt.wait(), timeout=grace_s)
                return False, ""
            except asyncio.TimeoutError:
                pass
            _drain_audio_chunks_only()
        b_vad = make_voice_vad(rate=last_rate)
        b_vad.noise_db = baseline_noise_db
        b_vad.min_db = float(getattr(vad, "min_db", -54.0)) + 8.0
        b_vad.margin_db = float(getattr(vad, "margin_db", 8.0)) + 6.0
        b_vad.start_ms = max(320, int(getattr(b_vad, "start_ms", 120)))
        has_local_arg = "local_only" in inspect.signature(stt.transcribe).parameters
        cancelled_early = False
        while not stop_evt.is_set() and not ks.stopped:
            try:
                q_kind, q_pay = await asyncio.wait_for(chunk_q.get(), timeout=0.06)
            except asyncio.TimeoutError:
                continue
            if q_kind in {"kill", "eof", "error", "ptt_wake", "double_space_toggle", "reminder"}:
                chunk_q.put_nowait((q_kind, q_pay))
                return (q_kind != "reminder"), ""
            if q_kind != "chunk":
                continue
            pcm_c, rate_c = q_pay
            for ev_b in b_vad.feed(pcm_c, emit_speech=False):
                if ev_b.kind == "start" and not cancelled_early:
                    # Immediately hush active TTS on sustained headset speech (don't wait for 7.4s local Whisper).
                    speaker_obj.cancel()
                    cancelled_early = True
                    continue
                if ev_b.kind != "end":
                    continue
                if (len(ev_b.pcm) / 2 / max(1, rate_c)) < 0.25 or not heard_speech(ev_b.pcm, rate_c):
                    continue
                try:
                    raw_b = await (stt.transcribe(ev_b.pcm, rate_c, local_only=True) if has_local_arg else stt.transcribe(ev_b.pcm, rate_c))
                except Exception:
                    if cancelled_early:
                        return True, ""
                    continue
                t_b = clean_transcript(raw_b).strip(" .!?।")
                if not t_b or is_noise_hallucination(t_b) or is_unclear_transcript(t_b):
                    if cancelled_early:
                        return True, ""
                    continue
                if _MID_TTS_STOP_RE.match(t_b) or is_barge_in_stop(t_b):
                    speaker_obj.cancel()
                    print(f"\n[Barge-in] Interrupted speech ('{t_b}').", flush=True)
                    return True, ""
                if len(t_b.split()) >= 1:
                    speaker_obj.cancel()
                    print(f"\n[Barge-in] Switching to '{t_b}'.", flush=True)
                    return True, t_b
        return cancelled_early, ""

    async def _say_reply(msg: str, *, lang: str = "auto", allow_barge_in: bool = True) -> None:
        nonlocal discard_audio, last_tts_err_logged
        _reset_tts_metrics()
        if not speaker_obj.enabled or ks.stopped:
            return
        spoken = format_speech_text(msg, max_chars=360)
        if not spoken:
            return
        overlay.show_status("Speaking...", "#22c55e")
        t_tts0 = time.monotonic()

        def _on_first() -> None:
            if last_tts_metrics["first_audio_ms"] == 0:
                now_m = time.monotonic()
                last_tts_metrics["first_audio_ms"] = int((now_m - t_tts0) * 1000)
                last_tts_metrics["first_audio_ts"] = now_m

        if hasattr(speaker_obj, "say_streaming"):
            call_fn = speaker_obj.say_streaming
            say_kw: dict[str, Any] = {"clean": False, "lang": lang, "on_first_audio": _on_first}
        else:
            call_fn = speaker_obj.say_sync
            say_kw = {"clean": False}
            if "lang" in inspect.signature(speaker_obj.say_sync).parameters:
                say_kw["lang"] = lang
            _on_first()

        prev_discard = discard_audio
        stop_watch = asyncio.Event()
        watch_task: asyncio.Task[tuple[bool, str]] | None = None
        if allow_barge_in and barge_in_enabled:
            discard_audio = False
            watch_task = asyncio.create_task(_watch_mid_tts_barge_in(stop_watch), name="aero-tts-barge-watch")

        try:
            spoke = await asyncio.to_thread(call_fn, spoken, **say_kw)
        finally:
            stop_watch.set()
            barge_hit, new_cmd = False, ""
            if watch_task is not None:
                try:
                    barge_hit, new_cmd = await asyncio.wait_for(watch_task, timeout=0.6)
                except Exception:
                    watch_task.cancel()
            discard_audio = prev_discard

        if barge_hit:
            last_tts_metrics["barge_in"] = True
            last_tts_metrics["interrupted_cmd"] = new_cmd
            if new_cmd:
                chunk_q.put_nowait(("injected_text", new_cmd))
            return
        sp_err = str(getattr(speaker_obj, "last_error", "") or "")
        if not spoke and not ks.stopped and sp_err and sp_err != last_tts_err_logged:
            last_tts_err_logged = sp_err
            print(f"[TTS error] {sp_err}", flush=True)
        elif spoke:
            last_tts_err_logged = ""
        if spoke and not ks.stopped:
            # Keep mic paused briefly so room echo from speakers cannot retrigger VAD.
            await asyncio.sleep(0.28)

    async def _pump_audio() -> None:
        try:
            async for pcm, rate in stream:
                if discard_audio:
                    continue
                await chunk_q.put(("chunk", (pcm, rate)))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await chunk_q.put(("error", exc))
        finally:
            await chunk_q.put(("eof", None))

    def _enter_standby_state() -> None:
        nonlocal active, noise_streak, pending_send, pending_ide_send, pending_confirm, pending_followup, pending_clarify, paused_clarify, pending_tab_choice, last_clarify_slot
        _stop_active_monitor()
        active = False
        noise_streak = 0
        pending_send = None
        pending_ide_send = None
        pending_confirm = None
        pending_followup = None
        pending_clarify = None
        paused_clarify = None
        last_clarify_slot = ""
        pending_tab_choice = None
        _reset_killswitch()
        if wake_engine_obj is not None and wake_engine_active:
            wake_engine_obj.reset_after_detection()
            wake_engine_obj.resume()
        idle_txt, idle_col = _idle_status()
        overlay.show_status(idle_txt, idle_col)

    def _drain_into_flags() -> None:
        nonlocal stream_eof, stream_err
        # Preserve queued mid-TTS barge-in handoff commands and control events while draining stale PCM chunks.
        kept: list[tuple[str, Any]] = []
        while True:
            try:
                it = chunk_q.get_nowait()
            except asyncio.QueueEmpty:
                break
            if it[0] == "eof":
                stream_eof = True
            elif it[0] == "error":
                if stream_err is None:
                    stream_err = it[1]
            elif it[0] == "injected_text":
                kept.append(it)
        for it in kept:
            chunk_q.put_nowait(it)

    async def _handle_utterance(audio: bytes, rate: int, *, injected_text: str = "") -> str:
        nonlocal discard_audio, active, noise_streak, pending_send, pending_ide_send, pending_confirm, pending_followup, pending_clarify, paused_clarify, pending_tab_choice, last_clarify_slot, last_active_ts
        nonlocal recent_barge_fp, last_standby_log_ts, standby_suppressed
        nonlocal local_whisper_ready, local_whisper_retry_at, local_whisper_retry_backoff_s
        nonlocal stt_err_last_msg, stt_err_last_ts, stt_err_suppressed, stt_err_backoff_s
        turn_id = _new_turn_id()
        my_gen, my_cancel = _bump_turn_gen()
        t_turn0 = time.monotonic()
        stt_ms = 0
        stt_prov = ""
        stt_fallback = ""
        route_ms = 0
        llm_ms = 0
        exec_ms = 0
        verify_ms = 0
        turn_llm_calls = 0
        turn_model_used = ""
        raw = ""
        _reset_tts_metrics()
        turn_wake_source = str(last_wake_meta.get("source") or "")
        turn_wake_inf_ms = float(last_wake_meta.get("inference_ms") or 0.0)
        turn_wake_det_ms = float(last_wake_meta.get("detection_latency_ms") or 0.0)
        _set_wake_meta("", 0.0, 0.0)
        if injected_text:
            fp_b = hashlib.sha1(" ".join(injected_text.lower().split()).encode("utf-8", "ignore")).hexdigest()[:12]
            if fp_b == recent_barge_fp[0] and (t_turn0 - recent_barge_fp[1]) < 1.5:
                return "duplicate"
            recent_barge_fp = (fp_b, t_turn0)
        if not injected_text:
            dur_s = len(audio) / 2 / rate
            ok_primary, primary_why = is_likely_primary_speech(audio, rate, noise_db=baseline_noise_db)
            if dur_s < _MIN_AUDIO_S or not heard_speech(audio, rate) or not ok_primary:
                if active:
                    print(f"[Mic] (ignored noise/distant audio: {dur_s:.2f}s, {primary_why})", flush=True)
                reset_vad(vad, baseline_noise_db=baseline_noise_db)
                idle_txt, idle_col = _idle_status()
                overlay.show_status(idle_txt, idle_col)
                return "noise"

        # Pause/discard incoming mic audio during Whisper STT and command execution.
        discard_audio = True
        rearm_listening = False
        try:
            if injected_text:
                raw = injected_text
                stt_prov = "barge_in"
            else:
                if standby and not active and not local_whisper_ready:
                    now_retry = time.monotonic()
                    if now_retry < local_whisper_retry_at:
                        reset_vad(vad, baseline_noise_db=baseline_noise_db)
                        idle_txt, idle_col = _idle_status()
                        overlay.show_status(idle_txt, idle_col)
                        return "whisper_offline"
                    if audio_source is None:
                        w_retry_ok, _o_retry_ok = await asyncio.to_thread(
                            ensure_local_servers,
                            wait_s=4.0,
                            include_ollama=False,
                        )
                        if w_retry_ok:
                            local_whisper_ready = True
                            local_whisper_retry_at = 0.0
                            local_whisper_retry_backoff_s = 5.0
                            stt_err_backoff_s = 0.5
                            stt_err_last_msg = ""
                            stt_err_suppressed = 0
                            print("[Whisper] Local Whisper (:8178) recovered — wake phrase active.", flush=True)
                            idle_txt, idle_col = _idle_status()
                            overlay.show_status(idle_txt, idle_col)
                        else:
                            local_whisper_retry_at = now_retry + local_whisper_retry_backoff_s
                            local_whisper_retry_backoff_s = min(60.0, local_whisper_retry_backoff_s * 2.0)
                            reset_vad(vad, baseline_noise_db=baseline_noise_db)
                            idle_txt, idle_col = _idle_status()
                            overlay.show_status(idle_txt, idle_col)
                            return "whisper_offline"
                if active:
                    _set_ov_state("thinking", "Transcribing...", fallback_color="#a855f7")
                t_stt0 = time.monotonic()
                try:
                    # Keep standby pre-wake ambient speech strictly local (zero cloud STT upload before wake phrase).
                    if standby and not active and "local_only" in inspect.signature(stt.transcribe).parameters:
                        raw = await stt.transcribe(audio, rate, local_only=True)
                    else:
                        raw = await stt.transcribe(audio, rate)
                except Exception as exc:
                    err_msg = _format_stt_error_for_cli(exc)
                    offline_whisper = _is_local_whisper_offline_error(exc)
                    now_err = time.monotonic()
                    dedup_window_s = 30.0 if offline_whisper else 15.0
                    if err_msg == stt_err_last_msg and (now_err - stt_err_last_ts) < dedup_window_s:
                        stt_err_suppressed += 1
                    else:
                        sup_note = f" (suppressed {stt_err_suppressed} similar)" if stt_err_suppressed else ""
                        print(f"[STT error] {err_msg}{sup_note}", flush=True)
                        stt_err_last_msg = err_msg
                        stt_err_last_ts = now_err
                        stt_err_suppressed = 0
                    if offline_whisper and standby and not active:
                        local_whisper_ready = False
                        local_whisper_retry_at = now_err + local_whisper_retry_backoff_s
                        local_whisper_retry_backoff_s = min(60.0, local_whisper_retry_backoff_s * 2.0)
                        _set_ov_state("failed", "Whisper off · PTT ready", fallback_color="#f59e0b")
                        rearm_listening = True
                        return "error"
                    _set_ov_state("failed", "Whisper server offline?" if offline_whisper else "STT error", fallback_color="#ef4444")
                    if standby and not active:
                        await asyncio.sleep(stt_err_backoff_s)
                        stt_err_backoff_s = min(15.0, max(2.0, stt_err_backoff_s * 2.5))
                        rearm_listening = True
                    return "error"
                if standby and not active and not local_whisper_ready:
                    local_whisper_ready = True
                    local_whisper_retry_at = 0.0
                    local_whisper_retry_backoff_s = 5.0
                    print("[Whisper] Local Whisper (:8178) recovered — wake phrase active.", flush=True)
                stt_err_backoff_s = 0.5
                stt_err_last_msg = ""
                stt_err_suppressed = 0
                stt_ms = int((time.monotonic() - t_stt0) * 1000)
                stt_prov = str(getattr(stt, "last_provider", "") or "")
                stt_fallback = str(getattr(stt, "last_fallback_reason", "") or "")
                if _is_turn_stale(my_gen, my_cancel):
                    rearm_listening = True
                    return "cancelled"

            text = clean_transcript(raw)
            reply_lang = detect_reply_language(text)
            voice_src = "standby" if standby else "voice"

            def _build_metrics(
                *,
                barge_in: bool = False,
                sentences: int = 0,
                verified_val: bool | None = None,
            ) -> dict[str, Any]:
                first_ts = float(last_tts_metrics.get("first_audio_ts") or 0.0)
                total_ms = int(((first_ts if first_ts > t_turn0 else time.monotonic()) - t_turn0) * 1000)
                fb_r = stt_fallback or str(getattr(stt, "last_fallback_reason", "") or "")
                return VoiceTurnMetrics(
                    stt_ms=stt_ms,
                    stt_provider=stt_prov,
                    route_ms=route_ms,
                    llm_ms=llm_ms,
                    exec_ms=exec_ms,
                    verify_ms=verify_ms,
                    tts_first_audio_ms=int(last_tts_metrics.get("first_audio_ms") or 0),
                    total_to_audio_ms=total_ms,
                    intent_to_action_ms=exec_ms,
                    llm_calls=turn_llm_calls,
                    audio_duration_s=round(len(audio) / max(1.0, float(rate) * 2.0), 2),
                    stt_confidence=None,  # Never invent confidence when provider omits it.
                    barge_in=barge_in,
                    sentences=sentences,
                    model_used=turn_model_used,
                    verified=verified_val,
                    fallback_reason=fb_r,
                    wake_inference_ms=turn_wake_inf_ms,
                    wake_detection_latency_ms=turn_wake_det_ms,
                    wake_source=turn_wake_source,
                ).to_dict()

            def _log_v(
                status: str,
                *,
                intents: list[Intent] | None = None,
                ok: bool = True,
                msg: str = "",
                lang: str = "",
                app_title: str = "",
                metrics: dict[str, Any] | None = None,
                verified_val: bool | None = None,
            ) -> None:
                from .router import normalize_spoken as _norm_sp

                eff_metrics = metrics if metrics is not None else _build_metrics(verified_val=verified_val)
                log_utterance(
                    text,
                    source=voice_src,
                    intents=intents,
                    ok=ok,
                    status=status,
                    message=msg,
                    reply_lang=lang,
                    app=app_title,
                    path=utterance_log,
                    brain=router.brain,
                    metrics=eff_metrics,
                    turn_id=turn_id,
                    raw_text=raw,
                    normalized_text=_norm_sp(text),
                    stt_provider=stt_prov,
                    model_used=turn_model_used,
                    fallback_reason=stt_fallback or str(getattr(stt, "last_fallback_reason", "") or ""),
                    verified=verified_val,
                )

            if turn_id in consumed_turn_ids:
                return "duplicate"
            consumed_turn_ids.add(turn_id)
            if len(consumed_turn_ids) > 128:
                consumed_turn_ids.clear()

            if is_barge_in_stop(text):
                speaker_obj.cancel()
                pending_send = None
                pending_ide_send = None
                pending_confirm = None
                pending_followup = None
                pending_clarify = None
                pending_tab_choice = None
                ks.trigger("Aero stop")
                print(f"\n[Barge-in] '{text}' — cancelled speech and pending actions.", flush=True)
                overlay.show_status("Stopped (Aero stop)", "#ef4444")
                _log_v("barge_in_stop", intents=[Intent("control", target="stop", raw_text=text)], ok=True, msg="Stopped.", lang=detect_reply_language(text))
                _reset_killswitch()
                rearm_listening = True
                return "barge_in_stop"

            if pending_send is not None and time.monotonic() > float(pending_send.get("expires", 0.0)):
                pending_send = None
            if pending_ide_send is not None and time.monotonic() > float(pending_ide_send.get("expires", 0.0)):
                pending_ide_send = None
            if pending_confirm is not None and time.monotonic() > float(pending_confirm.get("expires", 0.0)):
                pending_confirm = None
            if pending_followup is not None and time.monotonic() > float(pending_followup.get("expires", 0.0)):
                pending_followup = None
            if pending_clarify is not None and time.monotonic() > float(pending_clarify.get("expires", 0.0)):
                pending_clarify = None
            if paused_clarify is not None and (time.monotonic() - float(paused_clarify.get("paused_at", 0.0))) > 300.0:
                paused_clarify = None
            if pending_tab_choice is not None and time.monotonic() > float(pending_tab_choice.get("expires", 0.0)):
                pending_tab_choice = None

            if pending_tab_choice is not None and active and pending_send is None and pending_ide_send is None and pending_confirm is None:
                choice = match_tab_choice(text)
                if choice is not None:
                    cur_tc = pending_tab_choice
                    pending_tab_choice = None
                    tc_lang = str(cur_tc.get("lang") or "en")
                    if choice == "cancel":
                        c_msg = "ठीक है, रद्द कर दिया।" if tc_lang == "hi" else ("Theek hai, cancel kar diya." if tc_lang == "hinglish" else "Cancelled.")
                        print(f"\n[TabChoice] Cancelled: '{text}'", flush=True)
                        _log_v("tab_choice_cancelled", intents=[], ok=True, msg=c_msg, lang=tc_lang)
                        await _say_reply(c_msg, lang=tc_lang)
                        rearm_listening = True
                        return "ok"
                    orig_it = cur_tc["intent"]
                    retry_it = dataclasses.replace(orig_it, args={**orig_it.args, "tab_choice": choice, "caller_mode": "voice"})
                    print(f"\n[TabChoice] '{text}' -> {choice}", flush=True)
                    tc_kw: dict[str, Any] = {}
                    if "reply_lang" in inspect.signature(executor.run_all).parameters:
                        tc_kw["reply_lang"] = tc_lang
                    tc_res = (await asyncio.to_thread(executor.run_all, [retry_it], **tc_kw))[0]
                    print(f"  -> {tc_res.message}", flush=True)
                    _log_v("tab_choice_resolved", intents=[retry_it], ok=tc_res.ok, msg=tc_res.message, lang=tc_lang)
                    await _say_reply(tc_res.message, lang=tc_lang)
                    rearm_listening = True
                    return "ok"
                pending_tab_choice = None

            if pending_followup is not None and active and pending_send is None and pending_ide_send is None and pending_confirm is None:
                if is_followup_decline(text):
                    f_lang = str(pending_followup.get("lang") or "en")
                    pending_followup = None
                    if f_lang == "hi":
                        ack = "ठीक है, ज़रूरत हो तो बुला लेना।"
                    elif f_lang == "hinglish":
                        ack = "Theek hai, zaroorat ho to bula lena."
                    else:
                        ack = "Alright, call me whenever you need me."
                    print(f"\n[Heard] {text} -> {ack}", flush=True)
                    _log_v("followup_done", intents=[], ok=True, msg=ack, lang=f_lang)
                    await _say_reply(ack, lang=f_lang)
                    if standby:
                        _enter_standby_state()
                        rearm_listening = True
                        return "sleep"
                    rearm_listening = True
                    return "ok"
                pending_followup = None

            if pending_confirm is not None and active:
                decision_c = match_send_confirmation(text)
                if decision_c == "yes":
                    cur_c = pending_confirm
                    pending_confirm = None
                    print(f"\n[Heard] {text} -> Confirmed '{cur_c['text']}'", flush=True)
                    exec_intents = [dataclasses.replace(i, confirm=False) for i in cur_c["intents"]]
                    run_kw_c: dict[str, Any] = {}
                    if "reply_lang" in inspect.signature(executor.run_all).parameters:
                        run_kw_c["reply_lang"] = cur_c["lang"]
                    c_results = await asyncio.to_thread(executor.run_all, exec_intents, **run_kw_c)
                    c_msg = c_results[-1].message if c_results else "Done."
                    c_ok = all(r.ok for r in c_results) if c_results else False
                    for r_c in c_results:
                        print(f"  -> {r_c.message}", flush=True)
                    fg_now = get_foreground_title()
                    router.remember(cur_c["text"], c_msg, app=fg_now)
                    _log_v(
                        "confirmed_action" if c_ok else "confirm_action_failed",
                        intents=exec_intents,
                        ok=c_ok,
                        msg=c_msg,
                        lang=cur_c["lang"],
                        app_title=fg_now,
                    )
                    await _say_reply(c_msg, lang=cur_c["lang"])
                    rearm_listening = True
                    return "ok"
                if decision_c == "no":
                    cur_c = pending_confirm
                    pending_confirm = None
                    print(f"\n[Heard] {text} -> Cancelled '{cur_c['text']}'", flush=True)
                    if cur_c["lang"] == "hi":
                        c_msg = "ठीक है, रद्द कर दिया।"
                    elif cur_c["lang"] == "hinglish":
                        c_msg = "Theek hai, cancel kar diya."
                    else:
                        c_msg = "Cancelled."
                    print(f"  -> {c_msg}", flush=True)
                    fg_now = get_foreground_title()
                    router.remember(text, c_msg, app=fg_now)
                    _log_v("cancelled_action", intents=[], ok=True, msg=c_msg, lang=cur_c["lang"], app_title=fg_now)
                    await _say_reply(c_msg, lang=cur_c["lang"])
                    rearm_listening = True
                    return "ok"
                # Unrelated command clears pending confirmation and routes normally.
                pending_confirm = None

            if pending_send is not None and active:
                decision = match_send_confirmation(text)
                if decision == "yes":
                    cur = pending_send
                    pending_send = None
                    print(f"\n[Heard] {text} -> Confirmed WhatsApp send to '{cur['target']}'", flush=True)
                    confirm_fn = getattr(executor, "confirm_whatsapp_send", None)
                    if callable(confirm_fn):
                        c_res = await asyncio.to_thread(confirm_fn, cur["target"], reply_lang=cur["lang"])
                    else:
                        c_res = (await asyncio.to_thread(executor.run_all, [Intent("hotkey", target="return", raw_text=text)]))[0]
                    print(f"  -> {c_res.message}", flush=True)
                    fg_now = get_foreground_title()
                    router.remember(text, c_res.message, app=fg_now)
                    _log_v(
                        "confirmed_send" if c_res.ok else "confirm_send_failed",
                        intents=[Intent("confirm_send", target=cur["target"], raw_text=text)],
                        ok=c_res.ok,
                        msg=c_res.message,
                        lang=cur["lang"],
                        app_title=fg_now,
                    )
                    await _say_reply(c_res.message, lang=cur["lang"])
                    rearm_listening = True
                    return "ok"
                if decision == "no":
                    cur = pending_send
                    pending_send = None
                    print(f"\n[Heard] {text} -> Cancelled WhatsApp send (draft kept)", flush=True)
                    if cur["lang"] == "hi":
                        c_msg = "ठीक है, मैसेज नहीं भेजा।"
                    elif cur["lang"] == "hinglish":
                        c_msg = "Theek hai, cancel kar diya. Draft WhatsApp me rakha hai."
                    else:
                        c_msg = "Cancelled. Draft kept in WhatsApp."
                    print(f"  -> {c_msg}", flush=True)
                    fg_now = get_foreground_title()
                    router.remember(text, c_msg, app=fg_now)
                    _log_v(
                        "cancelled_send",
                        intents=[Intent("cancel_send", target=cur["target"], raw_text=text)],
                        ok=True,
                        msg=c_msg,
                        lang=cur["lang"],
                        app_title=fg_now,
                    )
                    await _say_reply(c_msg, lang=cur["lang"])
                    rearm_listening = True
                    return "ok"
                # Any unrelated command clears pending send and continues normal routing.
                pending_send = None

            if pending_ide_send is not None and active:
                decision_ide = match_send_confirmation(text)
                if decision_ide == "yes":
                    cur_ide = pending_ide_send
                    pending_ide_send = None
                    print(f"\n[Heard] {text} -> Confirmed Antigravity IDE send ('{cur_ide.get('conversation_title', '')}')", flush=True)
                    confirm_ide_fn = getattr(executor, "confirm_ide_send", None)
                    if callable(confirm_ide_fn):
                        c_res = await asyncio.to_thread(confirm_ide_fn, cur_ide, reply_lang=cur_ide["lang"])
                        c_ok = bool(c_res.ok)
                        c_msg = str(c_res.message)
                    else:
                        c_ok = False
                        c_msg = "IDE send confirmation handler unavailable; draft left unsent in Antigravity."
                    print(f"  -> {c_msg}", flush=True)
                    fg_now = get_foreground_title()
                    router.remember(text, c_msg, app=fg_now)
                    _log_v(
                        "confirmed_ide_send" if c_ok else "confirm_ide_send_failed",
                        intents=[Intent("confirm_ide_send", target=str(cur_ide.get("conversation_title") or ""), raw_text=text)],
                        ok=c_ok,
                        msg=c_msg,
                        lang=cur_ide["lang"],
                        app_title=fg_now,
                    )
                    await _say_reply(c_msg, lang=cur_ide["lang"])
                    rearm_listening = True
                    return "ok"
                if decision_ide == "no":
                    cur_ide = pending_ide_send
                    pending_ide_send = None
                    print(f"\n[Heard] {text} -> Cancelled Antigravity IDE send (draft kept)", flush=True)
                    if cur_ide["lang"] == "hi":
                        c_msg = "ठीक है, Antigravity में मैसेज नहीं भेजा। ड्राफ्ट रद्द कर दिया (चैट में टाइप नहीं किया)।"
                    elif cur_ide["lang"] == "hinglish":
                        c_msg = "Theek hai, cancel kar diya. Draft discard kar diya (Antigravity chat me type nahi kiya)."
                    else:
                        c_msg = "Cancelled. Draft discarded (not typed into Antigravity chat)."
                    print(f"  -> {c_msg}", flush=True)
                    fg_now = get_foreground_title()
                    router.remember(text, c_msg, app=fg_now)
                    _log_v(
                        "cancelled_ide_send",
                        intents=[Intent("cancel_ide_send", target=str(cur_ide.get("conversation_title") or ""), raw_text=text)],
                        ok=True,
                        msg=c_msg,
                        lang=cur_ide["lang"],
                        app_title=fg_now,
                    )
                    await _say_reply(c_msg, lang=cur_ide["lang"])
                    rearm_listening = True
                    return "ok"
                # Any unrelated command clears pending IDE send and continues normal routing.
                pending_ide_send = None

            if is_noise_hallucination(text) and not (pending_clarify is not None and text.strip(" .!?।").isdigit()):
                if active and raw and not raw.strip().startswith("["):
                    print(f"[Mic] (ignored noise/silence: {raw.strip()!r})", flush=True)
                if (
                    standby
                    and active
                    and pending_send is None
                    and pending_ide_send is None
                    and pending_confirm is None
                    and pending_clarify is None
                    and pending_tab_choice is None
                ):
                    noise_streak += 1
                    if noise_streak >= max_noise_streak:
                        _enter_standby_state()
                        print(
                            f"[Standby] Auto-paused after {max_noise_streak} consecutive noise/silence turns.",
                            flush=True,
                        )
                        rearm_listening = False
                        return "noise_standby"
                rearm_listening = True
                return "noise"

            noise_streak = 0

            if (
                active
                and pending_send is None
                and pending_ide_send is None
                and pending_confirm is None
                and pending_clarify is None
                and paused_clarify is None
                and pending_tab_choice is None
                and is_continuation_request(text)
                and callable(getattr(executor, "has_truncated_reply", None))
                and callable(getattr(executor, "continue_truncated_reply", None))
                and executor.has_truncated_reply()
            ):
                cont_lang = detect_reply_language(text)
                print(f"\n[Heard] {text} -> Continuing truncated screen_qa reply", flush=True)
                c_res = await asyncio.to_thread(executor.continue_truncated_reply, reply_lang=cont_lang)
                c_ok = bool(c_res.ok)
                c_msg = str(c_res.message)
                print(f"  -> {c_msg}", flush=True)
                fg_now = get_foreground_title()
                router.remember(text, c_msg, app=fg_now)
                _log_v(
                    "screen_qa_continue" if c_ok else "screen_qa_continue_failed",
                    intents=[Intent("screen_qa_continue", target="continue", raw_text=text)],
                    ok=c_ok,
                    msg=c_msg,
                    lang=cont_lang,
                    app_title=fg_now,
                )
                await _say_reply(c_msg, lang=cont_lang)
                rearm_listening = True
                return "ok"

            if active and pending_clarify is None and paused_clarify is not None:
                if re.match(r"^(?:resume|continue(?:\s+(?:the\s+)?previous(?:\s+task)?)?|pehle\s+wala(?:\s+task)?|wapas\s+pehle\s+wala)$", text.strip(" .!?।"), re.I):
                    restored = dict(paused_clarify)
                    paused_clarify = None
                    restored["expires"] = time.monotonic() + 45.0
                    pending_clarify = restored
                    q_res = str(restored.get("question") or f"Resuming '{restored.get('original_text')}'")
                    print(f"[Clarify] Resumed paused task: {q_res}", flush=True)
                    await _say_reply(q_res, lang=str(restored.get("lang") or reply_lang or "en"))
                    rearm_listening = True
                    return "clarify_prompted"

            if pending_clarify is not None and active and pending_send is None and pending_ide_send is None and pending_confirm is None:
                cur_cl = pending_clarify
                pending_clarify = None
                cl_lang = str(cur_cl.get("lang") or "en")
                cl_slot = str(cur_cl.get("slot") or "detail")
                last_clarify_slot = cl_slot
                if cur_cl.get("origin_turn_id") == turn_id or (
                    cur_cl.get("consumed_reply") and text.strip().lower() == str(cur_cl.get("consumed_reply")).strip().lower()
                ):
                    rearm_listening = True
                    return "duplicate"
                if is_followup_decline(text) or is_stop(text):
                    c_ack = "ठीक है, रद्द कर दिया।" if cl_lang == "hi" else ("Theek hai, cancel kar diya." if cl_lang == "hinglish" else "Okay, cancelled.")
                    print(f"\n[Clarify] Cancelled: '{text}'", flush=True)
                    _log_v("clarify_cancelled", intents=[], ok=True, msg=c_ack, lang=cl_lang)
                    await _say_reply(c_ack, lang=cl_lang)
                    rearm_listening = True
                    return "ok"
                if is_sleep_phrase(text):
                    last_clarify_slot = ""
                    if standby:
                        _enter_standby_state()
                        _log_v("sleep", intents=[Intent("control", target="sleep_voice", raw_text=text)], ok=True, lang=cl_lang)
                        rearm_listening = True
                        return "sleep"
                    c_ack = "Okay, cancelled."
                    _log_v("clarify_cancelled", intents=[], ok=True, msg=c_ack, lang=cl_lang)
                    rearm_listening = True
                    return "ok"
                if is_corrupted_clarify_reply(text) and not (cl_slot in {"ui_number", "timer"} and text.strip(" .!?।").isdigit()):
                    pending_clarify = cur_cl
                    rep_q = str(cur_cl.get("question") or "").strip()
                    rep_msg = (
                        f"साफ़ सुनाई नहीं दिया — कृपया दोबारा बताएं। {rep_q}".strip()
                        if cl_lang == "hi"
                        else (f"Saaf sunai nahi diya — please repeat karo. {rep_q}".strip() if cl_lang == "hinglish" else f"I didn't catch that clearly — could you repeat? {rep_q}".strip())
                    )
                    print(f"[Unclear] Preserved pending clarify on corrupted STT: '{text}'", flush=True)
                    _log_v("clarify_repeat", intents=[], ok=True, msg=rep_msg, lang=cl_lang)
                    await _say_reply(rep_msg, lang=cl_lang)
                    rearm_listening = True
                    return "clarify_repeat"
                woke_cl, trailing_cl = match_wake_phrase(text)
                if woke_cl:
                    if not trailing_cl:
                        last_clarify_slot = ""
                        await _say_reply(_listening_reply(cl_lang), lang=cl_lang)
                        rearm_listening = True
                        return "wake"
                    text = trailing_cl
                # Only merge into typed, specific slots; never glue free-form text onto stale 'detail' prompts.
                _MERGEABLE_SLOTS = {
                    "message", "message_body", "timer", "search", "spotify_song", "song", "music",
                    "folder", "file", "image_prompt", "ui_number", "job_role", "job_select", "app", "contact",
                }
                if cl_slot not in _MERGEABLE_SLOTS or is_standalone_command(text):
                    # Preserve active clarification on unroutable Devanagari background chatter (e.g. room speech).
                    if (
                        not is_standalone_command(text)
                        and re.search(r"[\u0900-\u097F]", text)
                        and not router.route(text)
                    ):
                        pending_clarify = cur_cl
                        print(f"[Unclear] Ignored non-command background speech during clarify: '{text}'", flush=True)
                        _log_v("clarify_repeat", intents=[], ok=True, msg="Ignored non-command background speech during clarify.", lang=cl_lang)
                        rearm_listening = True
                        return "clarify_repeat"
                    # Preserve paused clarification context cleanly (never discard silently & never merge transcripts!).
                    paused_clarify = {**cur_cl, "paused_at": time.monotonic()}
                    print(f"\n[Clarify] Paused '{cur_cl.get('original_text', '')[:45]}' -> switched to standalone command: '{text}' (say 'resume' to continue)", flush=True)
                else:
                    combined = combine_clarification_reply(
                        str(cur_cl.get("original_text") or ""),
                        cl_slot,
                        text,
                        app_index=router.app_index,
                    )
                    if combined and combined != str(cur_cl.get("original_text") or ""):
                        print(f"\n[Clarify] Combined '{text}' -> '{combined}'", flush=True)
                        text = combined

            raw_lang = detect_reply_language(text)
            woke, trailing = match_wake_phrase(text)
            if standby and not active:
                if not woke:
                    now_sb = time.monotonic()
                    if (now_sb - last_standby_log_ts) >= 10.0:
                        extra = f" (+{standby_suppressed} suppressed)" if standby_suppressed else ""
                        print(f"[Standby] Ignored '{text[:60]}' (waiting for '{_wake_phrase_hint()}'){extra}", flush=True)
                        last_standby_log_ts = now_sb
                        standby_suppressed = 0
                    else:
                        standby_suppressed += 1
                    rearm_listening = True
                    return "standby_ignore"
                active = True
                last_active_ts = time.monotonic()
                _start_active_monitor()
                print(f"\n[Wake] Activated by '{text}'!", flush=True)
                overlay.show_status("Active — Listening...", "#22c55e")
                if not trailing:
                    wake_ack = (
                        _listening_reply("hi")
                        if raw_lang == "hi"
                        else _listening_reply(raw_lang)
                    )
                    await _say_reply(wake_ack, lang=raw_lang)
                    rearm_listening = True
                    return "wake"
                text = trailing

            if active and woke:
                last_active_ts = time.monotonic()
                if not trailing:
                    wake_ack = (
                        _listening_reply("hi")
                        if raw_lang == "hi"
                        else _listening_reply(raw_lang)
                    )
                    await _say_reply(wake_ack, lang=raw_lang)
                    rearm_listening = True
                    return "wake"
                text = trailing

            reply_lang = detect_reply_language(text)
            print(f"\n[Heard] {text}", flush=True)
            if standby and active and is_sleep_phrase(text):
                _enter_standby_state()
                print(f"[Standby] Returning to sleep — say '{_wake_phrase_hint()}' to wake.", flush=True)
                slp_msg = (
                    _sleep_reply("hi")
                    if reply_lang == "hi"
                    else _sleep_reply(reply_lang)
                )
                _log_v("sleep", intents=[Intent("control", target="sleep_voice", raw_text=text)], ok=True, msg=slp_msg, lang=reply_lang)
                await _say_reply(slp_msg, lang=reply_lang)
                rearm_listening = True
                return "sleep"

            if is_stop(text):
                pending_ide_send = None
                print("[Stop] Cancelled.", flush=True)
                _log_v("stop", intents=[], ok=True, lang=reply_lang)
                rearm_listening = True
                return "stop"

            if is_unclear_transcript(text):
                print(f"[Unclear] Heard '{text}' — please repeat in English/Hinglish/Hindi", flush=True)
                overlay.show_status("Unclear — repeat please", "#f59e0b")
                _log_v("unclear", intents=[], ok=False, lang=reply_lang, app_title=get_foreground_title())
                await _say_reply("Didn't catch that. Please repeat.", lang="en")
                rearm_listening = True
                return "unclear"

            if _is_briefing_phrase(text):
                from .briefing import build_briefing

                overlay.show_status("Preparing briefing...", "#38bdf8")
                b_data = await asyncio.to_thread(build_briefing, memory=router.memory, lang=reply_lang, save=True)
                b_msg = str(b_data.get("spoken_summary") or "Briefing ready.")
                print(f"  -> {b_msg}", flush=True)
                _log_v("briefing", intents=[Intent("briefing", target=reply_lang, raw_text=text)], ok=True, msg=b_msg, lang=reply_lang)
                await _say_reply(b_msg, lang=reply_lang)
                rearm_listening = True
                return "ok"

            from .playbooks import match_playbook, run_playbook

            pb = match_playbook(text)
            if pb is not None:
                overlay.show_status(f"Playbook: {pb['name'][:22]}", "#38bdf8")
                pb_res = await asyncio.to_thread(
                    run_playbook,
                    pb,
                    executor=executor,
                    memory=router.memory,
                    reply_lang=reply_lang,
                    app_context=get_foreground_title(),
                )
                pb_msg = str(pb_res.get("summary") or f"Playbook '{pb['name']}' finished.")
                print(f"  -> {pb_msg}", flush=True)
                _log_v(
                    "playbook",
                    intents=[Intent("playbook", target=pb["name"], raw_text=text)],
                    ok=bool(pb_res.get("ok")),
                    msg=pb_msg,
                    lang=reply_lang,
                )
                await _say_reply(pb_msg, lang=reply_lang)
                rearm_listening = True
                return "ok"

            t_route0 = time.monotonic()
            if use_llm:
                _set_ov_state("thinking", "Thinking...", fallback_color="#38bdf8")
                from .executor import fast_open_app_intent

                fast_it = fast_open_app_intent(text, getattr(router, "app_index", None), raw_text=text)
                if fast_it is not None:
                    intents = [fast_it]
                else:
                    if hasattr(router, "brain") and router.brain is not None:
                        router.brain.last_call_count = 0
                    intents = await asyncio.to_thread(router.route_with_llm, text)
                    turn_llm_calls += int(getattr(getattr(router, "brain", None), "last_call_count", 0) or 0)
                    turn_model_used = str(getattr(router, "last_model_used", "") or getattr(getattr(router, "brain", None), "last_model_used", "") or "")
                    if turn_llm_calls > 0:
                        llm_ms = int((time.monotonic() - t_route0) * 1000)
            else:
                intents = router.route(text)
            route_ms = int((time.monotonic() - t_route0) * 1000)
            if _is_turn_stale(my_gen, my_cancel):
                print("[Cancel] Dropped stale routed response (interrupted/Esc x2).", flush=True)
                _log_v("cancelled_stale", intents=intents, ok=False, msg="Dropped stale routed response.", lang=reply_lang)
                rearm_listening = True
                return "cancelled"
            from .router import split_executable_and_clarify

            exec_intents, trailing_ask, rejected_kinds = split_executable_and_clarify(intents)
            if rejected_kinds:
                print(f"[Validator] Rejected unsupported intent(s): {', '.join(rejected_kinds)}", flush=True)
            if trailing_ask is not None and not exec_intents:
                ask_it = trailing_ask
                question = ask_it.target.strip()
                cur_slot = str(ask_it.args.get("slot") or "detail")
                if is_vague_clarify_question(question) or (last_clarify_slot and last_clarify_slot == cur_slot):
                    pending_clarify = None
                    last_clarify_slot = ""
                    hint_msg = (
                        "समझ नहीं आया — कृपया पूरी कमांड एक साथ बोलें।"
                        if reply_lang == "hi"
                        else ("Samajh nahi aaya — poori command ek saath bol do." if reply_lang == "hinglish" else "Still unclear — please say the full command in one sentence.")
                    )
                    print(f"[Ask] {hint_msg}", flush=True)
                    overlay.show_status("Say full command in one sentence", "#f59e0b")
                    question = hint_msg
                else:
                    pending_clarify = {
                        "origin_turn_id": turn_id,
                        "created_at": time.monotonic(),
                        "question": question,
                        "original_text": str(ask_it.args.get("original_text") or text),
                        "slot": cur_slot,
                        "lang": reply_lang,
                        "expires": time.monotonic() + 30.0,
                    }
                    print(f"[Ask] {question}", flush=True)
                    overlay.show_status("Waiting for your reply...", "#38bdf8")
                last_active_ts = time.monotonic()
                _log_v("clarify_prompted", intents=[ask_it], ok=True, msg=question, lang=reply_lang, app_title=get_foreground_title())
                await _say_reply(question, lang=reply_lang)
                rearm_listening = True
                return "clarify_prompted"
            intents = exec_intents
            last_clarify_slot = ""
            if not intents:
                if getattr(router, "last_llm_unavailable", False):
                    err_msg = str(getattr(router, "last_llm_error", "") or "All AI providers are currently unavailable.")
                    print(f"[AI unavailable] {err_msg}", flush=True)
                    _set_ov_state("failed", "AI providers unavailable", fallback_color="#ef4444")
                    _log_v("ai_unavailable", intents=[], ok=False, msg=err_msg, lang=reply_lang, app_title=get_foreground_title())
                    await _say_reply(err_msg, lang=reply_lang)
                    rearm_listening = True
                    return "ai_unavailable"
                print(_not_understood_hint(text), flush=True)
                _set_ov_state("waiting", "Not understood — try open/play/ask", fallback_color="#f59e0b")
                _log_v("not_understood", intents=[], ok=False, lang=reply_lang, app_title=get_foreground_title())
                if len(text.split()) >= 2:
                    nu_msg = (
                        "समझ नहीं आया, कृपया दोबारा बोलें।"
                        if reply_lang == "hi"
                        else (f"Samajh nahi aaya {text[:35]}" if reply_lang == "hinglish" else f"Didn't understand {text[:45]}")
                    )
                    await _say_reply(nu_msg, lang=reply_lang)
                rearm_listening = True
                return "not_understood"

            if any(i.confirm for i in intents):
                if standby:
                    pending_confirm = {
                        "origin_turn_id": turn_id,
                        "intents": list(intents),
                        "text": text,
                        "expires": time.monotonic() + 25.0,
                        "lang": reply_lang,
                    }
                    print(f"[Confirm] '{text}' — say yes to confirm or no to cancel.", flush=True)
                    _set_ov_state("confirmation_required", "Confirm? Say Yes/No", fallback_color="#f59e0b")
                    _log_v("confirm_prompted", intents=intents, ok=True, lang=reply_lang, app_title=get_foreground_title())
                    if reply_lang == "hi":
                        conf_msg = f"क्या '{text[:40]}' चला दूँ? हाँ या नहीं बोलें।"
                    elif reply_lang == "hinglish":
                        conf_msg = f"'{text[:40]}' chala doon? Haan ya naa bolein."
                    else:
                        conf_msg = f"Confirm '{text[:40]}'? Say yes to run or no to cancel."
                    await _say_reply(conf_msg, lang=reply_lang)
                    rearm_listening = True
                    return "confirm_prompted"
                print(f"[Confirm required] Run '{text}' from Aero> prompt to confirm [y/N].", flush=True)
                _set_ov_state("confirmation_required", "Confirm needed at Aero> prompt", fallback_color="#f59e0b")
                _log_v("confirm_blocked", intents=intents, ok=False, lang=reply_lang, app_title=get_foreground_title())
                conf_msg = (
                    "कृपया टर्मिनल में कन्फर्म करें।"
                    if reply_lang == "hi"
                    else ("Please terminal me confirm karein." if reply_lang == "hinglish" else "Please confirm in the terminal.")
                )
                await _say_reply(conf_msg, lang=reply_lang)
                rearm_listening = True
                return "confirm_blocked"

            if _is_turn_stale(my_gen, my_cancel):
                print("[Cancel] Aborted before execution (interrupted/Esc x2).", flush=True)
                _log_v("cancelled_stale", intents=intents, ok=False, msg="Aborted before execution.", lang=reply_lang)
                rearm_listening = True
                return "cancelled"
            _set_ov_state("acting", f"Heard: {text[:30]}", fallback_color="#38bdf8")
            # Mark MCP calls and open_url as voice-sourced so confirmations never block on terminal input().
            exec_intents = [
                dataclasses.replace(i, args={**i.args, "caller_mode": "voice"})
                if (i.kind in {"mcp_call", "open_url"} and not i.args.get("caller_mode"))
                else i
                for i in intents
            ]
            _print_plan(exec_intents)
            run_kw: dict[str, Any] = {}
            if "reply_lang" in inspect.signature(executor.run_all).parameters:
                run_kw["reply_lang"] = reply_lang
            t_exec0 = time.monotonic()
            results = await asyncio.to_thread(executor.run_all, exec_intents, **run_kw)
            exec_ms = int((time.monotonic() - t_exec0) * 1000)
            turn_llm_calls += int(getattr(getattr(router, "brain", None), "last_call_count", 0) or 0)
            last_active_ts = time.monotonic()
            for res in results:
                print(f"  -> {res.message}", flush=True)
                if res.action_taken == "tts_off":
                    speaker_obj.cancel()
                    speaker_obj.enabled = False
                elif res.action_taken == "tts_on":
                    speaker_obj.enabled = True
                    speaker_obj.start()
            if standby and active and any(r.action_taken == "sleep_voice" for r in results) and not ks.stopped:
                _enter_standby_state()
                _log_v("sleep", intents=intents, ok=True, msg="Going to sleep.", lang=reply_lang)
                await _say_reply(_sleep_reply("en"))
                rearm_listening = True
                return "sleep"
            if any(r.action_taken in {"exit_voice", "sleep_voice"} for r in results) or ks.stopped:
                _log_v(
                    "stopped" if ks.stopped else "exit",
                    intents=intents,
                    ok=not ks.stopped,
                    msg=ks.reason if ks.stopped else "Voice paused.",
                    lang=reply_lang,
                )
                if standby and ks.stopped and ks.reason != "Ctrl+C":
                    _enter_standby_state()
                    print("\n[Safety] Stopped active mode — back in Standby.", flush=True)
                    await _say_reply("Stopped. Standing by.")
                    rearm_listening = True
                    return "sleep"
                if not ks.stopped:
                    await _say_reply("Voice paused.")
                return "exit"
            if results:
                meaningful = [r for r in results if r.action_taken != "wait_ms"]
                chosen = (meaningful[-1] if meaningful else results[-1])
                if chosen.action_taken == "await_tab_choice":
                    url_it = next((i for i in reversed(exec_intents) if i.kind == "open_url"), None)
                    if url_it is not None:
                        pending_tab_choice = {
                            "intent": url_it,
                            "expires": time.monotonic() + 25.0,
                            "lang": reply_lang,
                        }
                if chosen.action_taken == "await_target_choice":
                    pending_clarify = {
                        "origin_turn_id": turn_id,
                        "created_at": time.monotonic(),
                        "original_text": "click",
                        "slot": "ui_number",
                        "expires": time.monotonic() + 20.0,
                        "lang": reply_lang,
                    }
                elif chosen.action_taken == "mission_clarify":
                    pending_clarify = {
                        "origin_turn_id": turn_id,
                        "created_at": time.monotonic(),
                        "question": chosen.message,
                        "original_text": text,
                        "slot": "detail",
                        "expires": time.monotonic() + 45.0,
                        "lang": reply_lang,
                    }
                if chosen.action_taken == "await_send_confirm":
                    send_it = next((i for i in reversed(intents) if i.kind == "send_message"), None)
                    pending_send = {
                        "origin_turn_id": turn_id,
                        "target": send_it.target if send_it else "",
                        "text": str(send_it.args.get("text") or "") if send_it else "",
                        "expires": time.monotonic() + 25.0,
                        "lang": reply_lang,
                    }
                if chosen.action_taken == "await_ide_send_confirm":
                    ide_data = dict(chosen.data) if isinstance(getattr(chosen, "data", None), dict) else {}
                    pending_ide_send = {
                        "origin_turn_id": turn_id,
                        "pinned_hwnd": ide_data.get("pinned_hwnd"),
                        "conversation_title": str(ide_data.get("conversation_title") or ""),
                        "expected_win_title": str(ide_data.get("expected_win_title") or ""),
                        "conversation_fingerprint": str(ide_data.get("conversation_fingerprint") or ""),
                        "draft_text": str(ide_data.get("draft_text") or ""),
                        "draft_hash": str(ide_data.get("draft_hash") or ""),
                        "origin_text": str(ide_data.get("origin_text") or text),
                        "expires": time.monotonic() + 45.0,
                        "lang": reply_lang,
                    }
                fg_now = get_foreground_title()
                all_ok = all(r.ok for r in results) if results else False
                if hasattr(router, "remember_context"):
                    router.remember_context(intents, ok=all_ok)
                router.remember(text, chosen.message, app=fg_now)
                if chosen.action_taken != "tts_off":
                    speak_msg = chosen.message
                    if trailing_ask is not None and all_ok:
                        q_tail = trailing_ask.target.strip()
                        if q_tail and not is_vague_clarify_question(q_tail):
                            pending_clarify = {
                                "origin_turn_id": turn_id,
                                "created_at": time.monotonic(),
                                "question": q_tail,
                                "original_text": str(trailing_ask.args.get("original_text") or text),
                                "slot": str(trailing_ask.args.get("slot") or "detail"),
                                "context": chosen.message[:300],
                                "lang": reply_lang,
                                "expires": time.monotonic() + 35.0,
                            }
                            print(f"[Ask] {q_tail}", flush=True)
                            speak_msg = f"{chosen.message} {q_tail}"
                    await _say_reply(speak_msg, lang=reply_lang)
                turn_metrics = _build_metrics(
                    barge_in=bool(last_tts_metrics.get("barge_in")),
                    sentences=1 if chosen.action_taken == "tts_off" else max(1, len(chosen.message.split(". "))),
                    verified_val=bool(getattr(chosen, "verified", all_ok)),
                )
                if show_latency:
                    print(format_metrics_line(turn_metrics), flush=True)
                _set_ov_state(
                    "completed" if all_ok else "failed",
                    chosen.message[:48],
                    fallback_color="#22c55e" if all_ok else "#ef4444",
                )
                _log_v(
                    "ok" if all_ok else "exec_failed",
                    intents=intents,
                    ok=all_ok,
                    msg=chosen.message,
                    lang=reply_lang,
                    app_title=fg_now,
                    metrics=turn_metrics,
                    verified_val=bool(getattr(chosen, "verified", all_ok)),
                )
                if follow_up_enabled and not last_tts_metrics.get("barge_in") and chosen.action_taken not in {"await_send_confirm", "await_ide_send_confirm", "await_tab_choice", "await_target_choice"}:
                    fq = build_followup_prompt(chosen.action_taken, reply_lang, ok=all_ok)
                    if fq and not ks.stopped:
                        pending_followup = {"lang": reply_lang, "expires": time.monotonic() + 20.0}
                        print(f"[Follow-up] {fq}", flush=True)
                        await _say_reply(fq, lang=reply_lang)
                if any(r.action_taken == "mic_changed" for r in results):
                    rearm_listening = False
                    return "mic_changed"
            rearm_listening = True
            return "ok"
        finally:
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            _drain_into_flags()
            reset_vad(vad, baseline_noise_db=baseline_noise_db)
            discard_audio = False
            if rearm_listening and not ks.stopped:
                idle_txt, idle_col = _idle_status()
                overlay.show_status(idle_txt, idle_col)

    pump_task = asyncio.create_task(_pump_audio(), name="aero-mic-pump")
    try:
        exit_requested = False
        while not stream_eof and not exit_requested:
            if ks.stopped:
                if standby and ks.reason != "Ctrl+C":
                    _enter_standby_state()
                    _drain_into_flags()
                    reset_vad(vad, baseline_noise_db=baseline_noise_db)
                    print("\n[Safety] Stopped active mode — back in Standby.", flush=True)
                else:
                    break
            kind, payload = await chunk_q.get()
            if remote_stop_live:
                now_rs = time.monotonic()
                if now_rs - last_stop_poll_ts >= 0.3:
                    last_stop_poll_ts = now_rs
                    from .desktop_state import consume_remote_stop

                    remote_reason = consume_remote_stop()
                    if remote_reason:
                        ks.trigger(remote_reason)
                        _on_kill()
                        continue
            if kind == "ptt_wake":
                if standby:
                    speaker_obj.cancel()
                    last_active_ts = time.monotonic()
                    noise_streak = 0
                    if not active:
                        active = True
                        if wake_engine_obj is not None and wake_engine_active:
                            wake_engine_obj.pause()
                        _set_wake_meta("ptt")
                        _start_active_monitor()
                        print(f"\n[PTT] Activated ({ptt_active_label or 'Ctrl+Alt+Space'})", flush=True)
                        overlay.show_status("Active — Push-to-Talk", "#22c55e")
                continue
            if kind == "double_space_toggle":
                if standby:
                    speaker_obj.cancel()
                    if active:
                        _enter_standby_state()
                        print("\n[DoubleSpace] Returned to Standby.", flush=True)
                    else:
                        active = True
                        noise_streak = 0
                        if wake_engine_obj is not None and wake_engine_active:
                            wake_engine_obj.pause()
                        _set_wake_meta("doublespace")
                        last_active_ts = time.monotonic()
                        _start_active_monitor()
                        print("\n[DoubleSpace] Activated listening.", flush=True)
                        overlay.show_status("Active — Double-Space", "#22c55e")
                continue
            if kind == "kill":
                if standby and ks.reason != "Ctrl+C":
                    _enter_standby_state()
                    discard_audio = True
                    _drain_into_flags()
                    reset_vad(vad, baseline_noise_db=baseline_noise_db)
                    discard_audio = False
                    print("\n[Safety] Stopped active mode — back in Standby.", flush=True)
                    await _say_reply("Stopped. Standing by.")
                    continue
                break
            if kind == "reminder":
                discard_audio = True
                try:
                    print(f"\n[Reminder] {payload}", flush=True)
                    overlay.show_status(f"Reminder: {str(payload)[:28]}", "#f59e0b")
                    await _say_reply(f"Reminder: {payload}")
                finally:
                    _drain_chunk_queue(chunk_q)
                    reset_vad(vad, baseline_noise_db=baseline_noise_db)
                    discard_audio = False
                    if not ks.stopped:
                        idle_txt, idle_col = _idle_status()
                        overlay.show_status(idle_txt, idle_col)
                continue
            if kind == "injected_text":
                st_inj = await _handle_utterance(b"", last_rate, injected_text=str(payload or ""))
                if st_inj == "exit":
                    exit_requested = True
                    break
                continue
            if kind == "eof":
                for ev in vad.flush():
                    if ev.kind == "end":
                        if await _handle_utterance(ev.pcm, last_rate) == "exit":
                            exit_requested = True
                            break
                break
            if kind == "error":
                raise payload

            pcm, rate = payload
            last_rate = rate
            if ks.stopped:
                continue
            _meter_lbl = "ACTIVE" if active else ("WAKE:off" if wake_engine_failed else ("WAKE:sherpa" if wake_engine_active else "STANDBY"))
            mic_meter.update(rms_dbfs(pcm), label=_meter_lbl)
            if standby and not active and (wake_engine_active or wake_engine_failed):
                # Phase 9 streaming wake path: never run Whisper/cloud STT while in standby.
                if wake_engine_failed:
                    continue
                wake_seq += 1
                w_ev = wake_engine_obj.process_audio_chunk(
                    _WakeAudioChunk(pcm=pcm, rate=rate, channels=1, ts=time.monotonic(), seq=wake_seq)
                )
                if w_ev is not None:
                    active = True
                    last_active_ts = time.monotonic()
                    wake_engine_obj.pause()
                    _set_wake_meta("sherpa", w_ev.inference_ms, w_ev.detection_latency_ms)
                    _start_active_monitor()
                    reset_vad(vad, baseline_noise_db=baseline_noise_db)
                    mic_meter.clear_line()
                    print(
                        f"\n[Wake] Activated by {w_ev.engine} ({w_ev.phrase}, inf={w_ev.inference_ms:.1f}ms, det={w_ev.detection_latency_ms:.1f}ms)",
                        flush=True,
                    )
                    _set_ov_state("listening", "Wake detected — listening...", fallback_color="#22c55e")
                elif wake_engine_obj.get_status().state == _WakeState.ERROR.value:
                    wake_engine_active = False
                    wake_engine_failed = True
                    mic_meter.clear_line()
                    print(
                        "[Wake] Warning: streaming wake engine entered ERROR state. Push-to-Talk remains ready; NOT falling back to Whisper standby.",
                        flush=True,
                    )
                    idle_txt, idle_col = _idle_status()
                    overlay.show_status(idle_txt, idle_col)
                continue
            if (
                standby
                and active
                and idle_sleep_s > 0
                and not vad._active
                and pending_send is None
                and pending_ide_send is None
                and pending_confirm is None
                and pending_followup is None
                and pending_clarify is None
                and pending_tab_choice is None
                and (time.monotonic() - last_active_ts) >= idle_sleep_s
            ):
                _enter_standby_state()
                print(f"\n[Standby] Auto-paused after {int(idle_sleep_s)}s idle — say '{_wake_phrase_hint()}' to wake.", flush=True)
                overlay.show_status(f"Standby: {_wake_phrase_hint()}", "#64748b")

            for ev in vad.feed(pcm, emit_speech=False):
                if ev.kind == "start":
                    baseline_noise_db = vad.noise_db
                    if active:
                        mic_meter.clear_line()
                        print("[Mic] Hearing...", flush=True)
                        overlay.show_status("Hearing speech...", "#f59e0b")
                elif ev.kind == "end":
                    mic_meter.clear_line()
                    status = await _handle_utterance(ev.pcm, rate)
                    if status == "exit":
                        exit_requested = True
                        break
                    if status == "mic_changed" and audio_source is None:
                        pump_task.cancel()
                        await asyncio.gather(pump_task, return_exceptions=True)
                        if hasattr(stream, "aclose"):
                            try:
                                await stream.aclose()
                            except Exception:
                                pass
                        _drain_chunk_queue(chunk_q)
                        stream_err = None
                        stream_eof = False
                        reset_vad(vad, baseline_noise_db=vad.noise_db)
                        new_idx, new_lbl = resolve_input_device(load_preferred_mic())
                        mic_label = new_lbl
                        barge_in_enabled = should_enable_tts_barge_in(
                            str(v_settings.get("barge_in_during_tts", "auto")),
                            mic_label,
                        )
                        stream = mic_chunks_for_device(device=new_idx, rate=16000, on_fallback=_on_mic_fallback)
                        pump_task = asyncio.create_task(_pump_audio(), name="aero-mic-pump")
                        print(
                            f"[Mic] Switched live input -> {new_lbl} (barge-in={'on' if barge_in_enabled else 'off'})",
                            flush=True,
                        )
                        overlay.show_status(f"Mic: {new_lbl[:28]}", "#22c55e")
                        break
                    if stream_err is not None:
                        raise stream_err
                    if stream_eof:
                        break
        if ks.stopped:
            reason = "Esc x2" if ks.reason == "Esc pressed twice" else (ks.reason or "stopped")
            overlay.show_status(f"Stopped ({reason})", "#ef4444")
            print(f"\nVoice stopped ({reason}).", flush=True)
        if stream_err is not None:
            raise stream_err
    except KeyboardInterrupt:
        print("\nVoice stopped.", flush=True)
    finally:
        if installed_sigint:
            try:
                signal.signal(signal.SIGINT, prev_sigint)
            except ValueError:
                pass
        pump_task.cancel()
        await asyncio.gather(pump_task, return_exceptions=True)
        if hasattr(stream, "aclose"):
            try:
                await stream.aclose()
            except Exception:
                pass
        if ptt_listener is not None:
            ptt_listener.stop()
        if ds_watcher is not None:
            ds_watcher.stop()
        mic_meter.clear_line()
        if wake_engine_obj is not None:
            try:
                wake_engine_obj.stop()
            except Exception:
                pass
        _stop_active_monitor()
        if sched_obj is not None:
            if own_sched:
                sched_obj.clear_timers()
            else:
                sched_obj.on_reminder = prev_cb
        if attached_notify:
            executor.notify_fn = prev_notify_fn
        if own_speaker:
            speaker_obj.stop()
        if own_overlay:
            overlay.stop()
    return 0


async def _run_repl(*, use_overlay: bool, use_tts: bool = True) -> int:
    router = IntentRouter()
    warm_ollama_async(brain=router.brain)
    repl_overlay = OverlayUI(enabled=use_overlay).start()
    repl_speaker = Speaker(enabled=use_tts)

    def _on_repl_reminder(msg: str) -> None:
        print(f"\n[Reminder] {msg}\nAero> ", end="", flush=True)
        repl_overlay.show_status(f"Reminder: {msg[:28]}", "#f59e0b")
        if repl_speaker.enabled:
            repl_speaker.say_sync(f"Reminder: {msg}", clean=False)

    repl_scheduler = ScheduleManager(on_reminder=_on_repl_reminder)
    print(f"\nAero Hybrid Agent Ready ({router.brain.status_summary()}).")
    print(f"- standby      : Wake-word Standby mode (say '{_wake_phrase_hint()}' to activate)")
    print("- voice        : Continuous mic mode immediately (Whisper + Multi-Brain Router)")
    print("- mic / contacts / memory: Check mic level, saved WhatsApp contacts, or Aero memory")
    print("- AI brains    : 'which ai', 'use gemini|openrouter|ollama|auto', 'set key openrouter <KEY>'")
    print("- Smart tasks  : 'read screen', 'explain this error', 'summarize clipboard', 'open latest download', '18% of 2450'")
    print("- Memory/Long  : 'remember my <k> is <v>', 'when I say <phrase>, <actions>', 'goal <multi-step workflow>'")
    print("- <task> / dry : Run task (e.g. open spotify, snap left, fix grammar) or 'dry <task>'")
    print("- Safety       : Esc twice stops actions. Shutdown/Close window ask [y/N]. Type exit to quit.\n")

    try:
        while True:
            try:
                line = input("Aero> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
            if not line:
                continue
            low = line.lower()
            if low in {"exit", "quit"}:
                return 0
            if low in {"standby", "wake"}:
                await _run_voice(
                    use_overlay=use_overlay,
                    standby=True,
                    router=router,
                    use_tts=use_tts,
                    overlay=repl_overlay,
                    scheduler=repl_scheduler,
                )
                repl_scheduler.on_reminder = _on_repl_reminder
                repl_overlay.show_status("Aero Ready", "#38bdf8")
                continue
            if low == "voice":
                await _run_voice(
                    use_overlay=use_overlay,
                    standby=False,
                    router=router,
                    use_tts=use_tts,
                    overlay=repl_overlay,
                    scheduler=repl_scheduler,
                )
                repl_scheduler.on_reminder = _on_repl_reminder
                repl_overlay.show_status("Aero Ready", "#38bdf8")
                continue
            if low == "mic":
                await asyncio.to_thread(_run_mic_check)
                continue
            if low in {"mics", "mic list"}:
                devs = list_input_devices()
                cur_idx, cur_lbl = resolve_input_device(load_preferred_mic())
                print(f"  Active: {cur_lbl}")
                for d in devs:
                    mark = " *" if cur_idx == d["index"] else ""
                    print(f"  IN[{d['index']}] ({d['host']}) {d['name']}{mark}")
                print("  Switch: 'use earbud mic', 'use laptop mic', 'use mic <index>', or 'use default mic'")
                continue
            if low == "mic reset":
                save_preferred_mic("")
                print(f"  Mic reset to OS default: {_active_input_device_label()}")
                continue
            if low in {"ai", "brain"}:
                print(f"  {router.brain.status_summary()}")
                continue
            if low == "contacts":
                from .app_index import ContactStore

                saved = ContactStore().load()
                if not saved:
                    print(f"No contacts yet. Save one: add contact rahul 919876543210 ({ContactStore().path})")
                else:
                    for k, v in saved.items():
                        print(f"  {k}: {v}")
                continue
            if low in {"memory", "mem"}:
                items = router.memory.list_facts(limit=25)
                if not items:
                    print(f"No memory saved yet ({router.memory.path}). Try: remember my email is you@example.com")
                else:
                    print(f"Memory ({router.memory.path}):")
                    for k, v, cat in items:
                        tag = "macro" if cat == "macro" else "fact"
                        print(f"  [{tag}] {k}: {v}")
                continue
            if low.startswith("dry "):
                await _run_text(line[4:].strip(), dry_run=True, use_overlay=False, router=router, use_llm=False)
                continue
            if low.startswith("live "):
                await _run_text(
                    line[5:].strip(),
                    dry_run=False,
                    use_overlay=use_overlay,
                    router=router,
                    overlay=repl_overlay,
                    scheduler=repl_scheduler,
                    interactive=True,
                )
                continue
            await _run_text(
                line,
                dry_run=False,
                use_overlay=use_overlay,
                router=router,
                overlay=repl_overlay,
                scheduler=repl_scheduler,
                interactive=True,
            )
    finally:
        repl_scheduler.clear_timers()
        repl_speaker.stop()
        repl_overlay.stop()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Aero Local Windows Voice Agent")
    parser.add_argument("--standby", action="store_true", help=f"Listen in Standby until '{_wake_phrase_hint()}'")
    parser.add_argument("--startup", action="store_true", help="Launched from Windows Startup (exit quietly if already active)")
    parser.add_argument("--no-menu", action="store_true", help="Skip interactive arrow-key Home menu on Standby launch")
    parser.add_argument("--ensure-servers", action="store_true", help="Ensure local Whisper and Ollama servers are running")
    parser.add_argument("--install-startup", action="store_true", help="Add minimized Aero Standby shortcut to Windows Startup")
    parser.add_argument("--remove-startup", action="store_true", help="Remove Aero Standby shortcut from Windows Startup")
    parser.add_argument("--voice", action="store_true", help="Run continuous microphone voice loop immediately")
    parser.add_argument("--repl", action="store_true", help="Run interactive Aero> terminal loop")
    parser.add_argument("--text", help="Run a single text command")
    parser.add_argument("--dry-run", action="store_true", help="Preview parsed plan without executing")
    parser.add_argument("--no-overlay", action="store_true", help="Disable floating status & pointer overlay")
    parser.add_argument("--no-speak", action="store_true", help="Disable spoken agent replies in voice mode")
    parser.add_argument("--mcp", action="store_true", help="Run stdio MCP server (aero-local)")
    parser.add_argument("--print-mcp", action="store_true", help="Print stdio MCP config JSON snippet")
    args = parser.parse_args(argv)

    use_overlay = not args.no_overlay
    use_tts = not args.no_speak
    quick_edit_disabled = False
    try:
        if args.print_mcp:
            from .mcp_server import mcp_config_snippet

            print(json.dumps(mcp_config_snippet(), indent=2))
            return 0
        if args.mcp:
            from .mcp_server import main as mcp_main

            return mcp_main()
        if args.install_startup:
            ok, msg = install_startup_shortcut()
            print(msg)
            return 0 if ok else 1
        if args.remove_startup:
            ok, msg = remove_startup_shortcut()
            print(msg)
            return 0 if ok else 1
        if args.standby or args.voice or args.repl:
            from .terminal_ui import disable_quick_edit_mode

            quick_edit_disabled = disable_quick_edit_mode()
        if args.standby:
            show_menu = (
                not args.startup
                and not args.no_menu
                and os.environ.get("AERO_NO_MENU", "").strip().lower() not in {"1", "true", "yes"}
                and getattr(sys.stdin, "isatty", lambda: False)()
                and getattr(sys.stdout, "isatty", lambda: False)()
            )
            if show_menu:
                from .resources import format_resource_summary
                from .terminal_ui import run_home_menu

                probe_h = acquire_voice_mutex()
                already_running = probe_h is None
                if probe_h is not None:
                    release_voice_mutex(probe_h)
                choice = run_home_menu(
                    AeroBrain(),
                    resource_line=format_resource_summary(),
                    standby_running=already_running,
                )
                if choice == "exit":
                    return 0
                if choice == "cli":
                    from .cli import main as cli_main

                    return cli_main([])
                if choice == "bar":
                    from .cli import main as cli_main

                    return cli_main(["bar"])
                if choice == "dashboard":
                    from .cli import main as cli_main

                    return cli_main(["dashboard"])
                if choice == "mic":
                    from .cli import main as cli_main

                    return cli_main(["mic", "status"])
                if choice == "doctor":
                    from .cli import main as cli_main

                    rc_d = cli_main(["doctor"])
                    cli_main(["eval"])
                    return rc_d
                if choice == "voice":
                    mutex_h = acquire_voice_mutex()
                    if mutex_h is None:
                        print("[Aero] Another Aero voice/standby listener is already active.")
                        return 1
                    try:
                        w_ok = None
                        if args.ensure_servers:
                            w_ok, _o_ok = ensure_local_servers()
                        return asyncio.run(_run_voice(use_overlay=use_overlay, use_tts=use_tts, standby=False, whisper_ready=w_ok))
                    finally:
                        release_voice_mutex(mutex_h)
                # choice == "standby" falls through into normal Standby launch below.

            mutex_h = acquire_voice_mutex()
            if mutex_h is None:
                if args.startup:
                    print("[Aero] Standby already running in background; skipping duplicate startup.")
                    return 0
                if args.ensure_servers:
                    ensure_local_servers()
                print(f"\n[Aero] Standby listener is already running (say '{_wake_phrase_hint()}' anytime).")
                print("[Aero] Opening interactive Aero> text prompt in this window...")
                return asyncio.run(_run_repl(use_overlay=False, use_tts=False))
            try:
                w_ok = None
                if args.ensure_servers:
                    w_ok, _o_ok = ensure_local_servers()
                return asyncio.run(_run_voice(use_overlay=use_overlay, use_tts=use_tts, standby=True, whisper_ready=w_ok))
            finally:
                release_voice_mutex(mutex_h)
        w_ok = None
        if args.ensure_servers:
            w_ok, _o_ok = ensure_local_servers()
        if args.voice:
            mutex_h = acquire_voice_mutex()
            if mutex_h is None:
                print("[Aero] Another Aero voice/standby listener is already active.")
                return 1
            try:
                return asyncio.run(_run_voice(use_overlay=use_overlay, use_tts=use_tts, standby=False, whisper_ready=w_ok))
            finally:
                release_voice_mutex(mutex_h)
        if args.repl:
            return asyncio.run(_run_repl(use_overlay=use_overlay, use_tts=use_tts))
        if args.text:
            return asyncio.run(_run_text(args.text, dry_run=args.dry_run, use_overlay=use_overlay))
    except KeyboardInterrupt:
        print("\nStopped.")
        return 0
    finally:
        if quick_edit_disabled:
            from .terminal_ui import restore_console_input_mode

            restore_console_input_mode()
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
