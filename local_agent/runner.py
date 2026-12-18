"""Continuous local Whisper + deterministic router + Aero hybrid runner."""

from __future__ import annotations

import argparse
import array
import asyncio
import dataclasses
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
from .mic_config import list_input_devices, load_preferred_mic, mic_chunks_for_device, resolve_input_device, save_preferred_mic
from .models import Intent
from .overlay import OverlayUI
from .router import (
    IntentRouter,
    build_followup_prompt,
    combine_clarification_reply,
    detect_reply_language,
    is_barge_in_stop,
    is_followup_decline,
    is_noise_hallucination,
    is_sleep_phrase,
    is_unclear_transcript,
    match_send_confirmation,
    match_wake_phrase,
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
    masked = _SECRET_CMD_MASK_RE.sub(r"\1 ***", text or "")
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
    rec = {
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


_DEFAULT_WHISPER_PROMPT = (
    "Aero, Himanshu here. Open Chrome, Himanshu profile, Close Chrome, Open Antigravity, "
    "Open WhatsApp, Close WhatsApp, VS Code, Brave, Edge, Spotify, Telegram, Notepad, VLC, YouTube, "
    "brightness 50%, volume 60%, go to sleep, open karo, band karo, awaz kam karo, niche scroll karo, "
    "message bhejo."
)


def _build_whisper_prompt(
    base_prompt: str | None = None,
    *,
    contacts_path: Path | None = None,
    max_chars: int = 420,
) -> str:
    """Build Whisper Hinglish prompt combining base app vocabulary and saved contact names/aliases."""
    from .app_index import ContactStore

    prompt = (base_prompt or os.environ.get("WHISPER_PROMPT") or _DEFAULT_WHISPER_PROMPT).strip()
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
) -> tuple[bool, bool]:
    """Start detached local Whisper STT and Ollama servers if offline; wait briefly for Whisper."""
    home = aero_home or Path(__file__).resolve().parent.parent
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
        if stt_lang.startswith("en") and w_mod_en.is_file():
            w_mod = w_mod_en
        elif w_mod_multi.is_file():
            w_mod = w_mod_multi
        else:
            w_mod = models_dir / "ggml-base.bin"
        if w_exe.is_file() and w_mod.is_file():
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
                        "-t", "4",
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

    o_ok = _probe_http("http://127.0.0.1:11434/api/tags", timeout=0.8)
    if not o_ok:
        local_app = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        o_exe = Path(local_app) / "Programs" / "Ollama" / "ollama.exe"
        if o_exe.is_file():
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
    home = aero_home or Path(__file__).resolve().parent.parent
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
        f"$sc.Description = {json.dumps('Aero Local Voice Assistant (Standby: say Aero, Himanshu here)')}; "
        f"$sc.Save()"
    )
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps],
        capture_output=True,
        text=True,
        timeout=10.0,
    )
    if proc.returncode != 0:
        return False, (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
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
        intents = await asyncio.to_thread(router.route_with_llm, text)
    if not intents:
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


class HybridSTT:
    """Bilingual (English/Hindi/Hinglish) Groq + Gemini STT with automatic local Whisper fallback."""

    def __init__(self, brain: AeroBrain, fallback: LocalWhisper) -> None:
        self.brain = brain
        self.fallback = fallback
        self._groq_cooldown_until = 0.0
        self._gemini_cooldown_until = 0.0

    async def transcribe(self, pcm: bytes, rate: int, *, local_only: bool = False) -> str:
        if local_only:
            return await self.fallback.transcribe(pcm, rate)
        cfg = self.brain.load_config()
        now = time.monotonic()
        if cfg["mode"] != "ollama":
            if now >= self._groq_cooldown_until and self.brain.get_key("groq"):
                rep = await asyncio.to_thread(self.brain.transcribe_audio_groq, pcm, rate)
                if rep.ok:
                    return rep.text
                if "429" in rep.error or "quota" in rep.error.lower() or "401" in rep.error:
                    self._groq_cooldown_until = now + (300.0 if "quota" in rep.error.lower() else 60.0)
            if now >= self._gemini_cooldown_until and self.brain.get_key("gemini"):
                rep = await asyncio.to_thread(self.brain.transcribe_audio, pcm, rate)
                if rep.ok:
                    return rep.text
                if "429" in rep.error or "quota" in rep.error.lower() or "401" in rep.error:
                    self._gemini_cooldown_until = now + (300.0 if "quota" in rep.error.lower() else 60.0)
        return await self.fallback.transcribe(pcm, rate)


DEFAULT_VOICE_CONFIG_PATH = DEFAULT_HOME_DIR / "voice.json"


def load_voice_settings(path: Path | None = None) -> dict[str, bool]:
    """Read optional ~/.aero/voice.json preferences (PTT on by default, Double-Space opt-in)."""
    p = path or DEFAULT_VOICE_CONFIG_PATH
    out = {
        "ptt_enabled": os.environ.get("AERO_PTT", "1").strip().lower() not in {"0", "off", "false", "no"},
        "double_space": os.environ.get("AERO_DOUBLE_SPACE", "0").strip().lower() in {"1", "on", "true", "yes"},
    }
    if p.is_file():
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                if isinstance(raw.get("ptt_enabled"), bool):
                    out["ptt_enabled"] = raw["ptt_enabled"]
                if isinstance(raw.get("double_space"), bool):
                    out["double_space"] = raw["double_space"]
        except Exception:
            pass
    return out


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

    speaker_enabled = use_tts if use_tts is not None else (audio_source is None)
    own_speaker = speaker is None
    speaker_obj = speaker if speaker is not None else Speaker(enabled=speaker_enabled)
    if speaker_obj.enabled:
        speaker_obj.start()
    if audio_source is None:
        warm_ollama_async(brain=router.brain)

    def _wake_loop() -> None:
        try:
            loop.call_soon_threadsafe(chunk_q.put_nowait, ("kill", None))
        except RuntimeError:
            pass

    def _on_kill() -> None:
        speaker_obj.cancel()
        overlay.show_status("Stopped (Esc x2)", "#ef4444")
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
    pending_confirm: dict[str, Any] | None = None
    pending_followup: dict[str, Any] | None = None
    pending_clarify: dict[str, Any] | None = None
    pending_tab_choice: dict[str, Any] | None = None
    follow_up_enabled = os.environ.get("AERO_FOLLOWUP", "1").strip().lower() not in {"0", "off", "false", "no"}
    last_active_ts = time.monotonic()

    def _idle_status() -> tuple[str, str]:
        if standby and not active:
            return "Standby: Aero, Himanshu here", "#64748b"
        if pending_send is not None and time.monotonic() <= float(pending_send.get("expires", 0.0)):
            return "Confirm send? Say Yes/No", "#f59e0b"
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

    v_settings = load_voice_settings()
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
    from .terminal_ui import render_startup_banner

    if standby:
        extras = [
            f"Mic: {mic_label}",
            f"VAD threshold: {init_thresh:.1f} dBFS (min={vad.min_db:.1f}, margin={vad.margin_db:.1f} dB) | STT lang: {lang_label} | Voice: {'on' if speaker_obj.enabled else 'off'}",
            "Wake word : 'Aero, Himanshu here' (or 'Aero, Himanshu here open Chrome')",
        ]
        if ptt_active_label:
            extras.append(f"Push-to-Talk: {ptt_active_label} (press anytime to wake)")
        if ds_watcher is not None:
            extras.append("Double-Space: tap Space twice quickly to toggle Standby/Active")
        extras.append("Sleep/Quit: 'go to sleep' / 'stop listening' / Esc x2 | 'exit aero' or Ctrl+C")
        tip = (
            "Aero Standby Ready (Local Whisper pre-wake -> Hybrid STT)",
            "Say 'Aero, Himanshu here' or press Ctrl+Alt+Space to wake.",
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

    if audio_source is not None:
        stream = audio_source
    else:
        _init_mic_idx, _init_mic_lbl = resolve_input_device(load_preferred_mic())
        stream = mic_chunks_for_device(device=_init_mic_idx, rate=16000)
    discard_audio = False
    baseline_noise_db = vad.noise_db
    stream_eof = False
    stream_err: BaseException | None = None
    last_rate = 16000

    async def _say_reply(msg: str, *, lang: str = "auto") -> None:
        if not speaker_obj.enabled or ks.stopped:
            return
        spoken = format_speech_text(msg, max_chars=220)
        if not spoken:
            return
        overlay.show_status("Speaking...", "#22c55e")
        say_kw: dict[str, Any] = {"clean": False}
        if "lang" in inspect.signature(speaker_obj.say_sync).parameters:
            say_kw["lang"] = lang
        spoke = await asyncio.to_thread(speaker_obj.say_sync, spoken, **say_kw)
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
        nonlocal active, pending_send, pending_confirm, pending_followup, pending_clarify, pending_tab_choice
        _stop_active_monitor()
        active = False
        pending_send = None
        pending_confirm = None
        pending_followup = None
        pending_clarify = None
        pending_tab_choice = None
        _reset_killswitch()
        overlay.show_status("Standby: Aero, Himanshu here", "#64748b")

    def _drain_into_flags() -> None:
        nonlocal stream_eof, stream_err
        eof, err = _drain_chunk_queue(chunk_q)
        if eof:
            stream_eof = True
        if err is not None and stream_err is None:
            stream_err = err

    async def _handle_utterance(audio: bytes, rate: int) -> str:
        nonlocal discard_audio, active, pending_send, pending_confirm, pending_followup, pending_clarify, pending_tab_choice, last_active_ts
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
            if active:
                overlay.show_status("Transcribing...", "#a855f7")
            try:
                # Keep standby pre-wake ambient speech strictly local (zero cloud STT upload before wake phrase).
                if standby and not active and "local_only" in inspect.signature(stt.transcribe).parameters:
                    raw = await stt.transcribe(audio, rate, local_only=True)
                else:
                    raw = await stt.transcribe(audio, rate)
            except Exception as exc:
                print(f"[STT error] {exc}", flush=True)
                overlay.show_status("Whisper server offline?", "#ef4444")
                if standby and not active:
                    await asyncio.sleep(0.5)
                    rearm_listening = True
                return "error"

            text = clean_transcript(raw)
            voice_src = "standby" if standby else "voice"

            def _log_v(
                status: str,
                *,
                intents: list[Intent] | None = None,
                ok: bool = True,
                msg: str = "",
                lang: str = "",
                app_title: str = "",
            ) -> None:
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
                )

            if is_barge_in_stop(text):
                speaker_obj.cancel()
                pending_send = None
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
            if pending_confirm is not None and time.monotonic() > float(pending_confirm.get("expires", 0.0)):
                pending_confirm = None
            if pending_followup is not None and time.monotonic() > float(pending_followup.get("expires", 0.0)):
                pending_followup = None
            if pending_clarify is not None and time.monotonic() > float(pending_clarify.get("expires", 0.0)):
                pending_clarify = None
            if pending_tab_choice is not None and time.monotonic() > float(pending_tab_choice.get("expires", 0.0)):
                pending_tab_choice = None

            if pending_tab_choice is not None and active and pending_send is None and pending_confirm is None:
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

            if pending_followup is not None and active and pending_send is None and pending_confirm is None:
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

            if is_noise_hallucination(text) and not (pending_clarify is not None and text.strip(" .!?।").isdigit()):
                if active and raw and not raw.strip().startswith("["):
                    print(f"[Mic] (ignored noise/silence: {raw.strip()!r})", flush=True)
                rearm_listening = True
                return "noise"

            if pending_clarify is not None and active and pending_send is None and pending_confirm is None:
                cur_cl = pending_clarify
                pending_clarify = None
                cl_lang = str(cur_cl.get("lang") or "en")
                if is_followup_decline(text) or is_stop(text):
                    c_ack = "ठीक है, रद्द कर दिया।" if cl_lang == "hi" else ("Theek hai, cancel kar diya." if cl_lang == "hinglish" else "Okay, cancelled.")
                    print(f"\n[Clarify] Cancelled: '{text}'", flush=True)
                    _log_v("clarify_cancelled", intents=[], ok=True, msg=c_ack, lang=cl_lang)
                    await _say_reply(c_ack, lang=cl_lang)
                    rearm_listening = True
                    return "ok"
                if standby and is_sleep_phrase(text):
                    _enter_standby_state()
                    _log_v("sleep", intents=[Intent("control", target="sleep_voice", raw_text=text)], ok=True, lang=cl_lang)
                    rearm_listening = True
                    return "sleep"
                combined = combine_clarification_reply(str(cur_cl.get("original_text") or ""), str(cur_cl.get("slot") or "detail"), text)
                print(f"\n[Clarify] Combined '{text}' -> '{combined}'", flush=True)
                text = combined

            raw_lang = detect_reply_language(text)
            woke, trailing = match_wake_phrase(text)
            if standby and not active:
                if not woke:
                    print(f"[Standby] Ignored '{text}' (waiting for 'Aero, Himanshu here')", flush=True)
                    rearm_listening = True
                    return "standby_ignore"
                active = True
                last_active_ts = time.monotonic()
                _start_active_monitor()
                print(f"\n[Wake] Activated by '{text}'!", flush=True)
                overlay.show_status("Active — Listening...", "#22c55e")
                if not trailing:
                    wake_ack = (
                        "हाँ हिमांशु, सुन रहा हूँ।"
                        if raw_lang == "hi"
                        else ("Haan Himanshu, sun raha hoon." if raw_lang == "hinglish" else "Yes Himanshu, listening.")
                    )
                    await _say_reply(wake_ack, lang=raw_lang)
                    rearm_listening = True
                    return "wake"
                text = trailing

            if active and woke:
                last_active_ts = time.monotonic()
                if not trailing:
                    wake_ack = (
                        "हाँ हिमांशु, सुन रहा हूँ।"
                        if raw_lang == "hi"
                        else ("Haan Himanshu, sun raha hoon." if raw_lang == "hinglish" else "Yes Himanshu, listening.")
                    )
                    await _say_reply(wake_ack, lang=raw_lang)
                    rearm_listening = True
                    return "wake"
                text = trailing

            reply_lang = detect_reply_language(text)
            print(f"\n[Heard] {text}", flush=True)
            if standby and active and is_sleep_phrase(text):
                _enter_standby_state()
                print("[Standby] Returning to sleep — say 'Aero, Himanshu here' to wake.", flush=True)
                slp_msg = (
                    "सोने जा रहा हूँ, जगाने के लिए एरो हिमांशु हियर बोलें।"
                    if reply_lang == "hi"
                    else ("Ab standby par ja raha hoon, wapas bulane ke liye Aero, Himanshu here bolein." if reply_lang == "hinglish" else "Going to sleep. Say Aero, Himanshu here to wake me.")
                )
                _log_v("sleep", intents=[Intent("control", target="sleep_voice", raw_text=text)], ok=True, msg=slp_msg, lang=reply_lang)
                await _say_reply(slp_msg, lang=reply_lang)
                rearm_listening = True
                return "sleep"

            if is_stop(text):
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

            intents = await asyncio.to_thread(router.route_with_llm, text) if use_llm else router.route(text)
            if len(intents) == 1 and intents[0].kind == "ask_user":
                ask_it = intents[0]
                question = ask_it.target.strip()
                pending_clarify = {
                    "question": question,
                    "original_text": str(ask_it.args.get("original_text") or text),
                    "slot": str(ask_it.args.get("slot") or "detail"),
                    "lang": reply_lang,
                    "expires": time.monotonic() + 30.0,
                }
                last_active_ts = time.monotonic()
                print(f"[Ask] {question}", flush=True)
                overlay.show_status("Waiting for your reply...", "#38bdf8")
                _log_v("clarify_prompted", intents=intents, ok=True, msg=question, lang=reply_lang, app_title=get_foreground_title())
                await _say_reply(question, lang=reply_lang)
                rearm_listening = True
                return "clarify_prompted"
            if not intents:
                print(_not_understood_hint(text), flush=True)
                overlay.show_status("Not understood — try open/play/ask", "#f59e0b")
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
                        "intents": list(intents),
                        "text": text,
                        "expires": time.monotonic() + 25.0,
                        "lang": reply_lang,
                    }
                    print(f"[Confirm] '{text}' — say yes to confirm or no to cancel.", flush=True)
                    overlay.show_status("Confirm? Say Yes/No", "#f59e0b")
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
                overlay.show_status("Confirm needed at Aero> prompt", "#f59e0b")
                _log_v("confirm_blocked", intents=intents, ok=False, lang=reply_lang, app_title=get_foreground_title())
                conf_msg = (
                    "कृपया टर्मिनल में कन्फर्म करें।"
                    if reply_lang == "hi"
                    else ("Please terminal me confirm karein." if reply_lang == "hinglish" else "Please confirm in the terminal.")
                )
                await _say_reply(conf_msg, lang=reply_lang)
                rearm_listening = True
                return "confirm_blocked"

            overlay.show_status(f"Heard: {text[:30]}", "#38bdf8")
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
            results = await asyncio.to_thread(executor.run_all, exec_intents, **run_kw)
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
                await _say_reply("Going to sleep. Say Aero, Himanshu here to wake me.")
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
                if chosen.action_taken == "await_send_confirm":
                    send_it = next((i for i in reversed(intents) if i.kind == "send_message"), None)
                    pending_send = {
                        "target": send_it.target if send_it else "",
                        "text": str(send_it.args.get("text") or "") if send_it else "",
                        "expires": time.monotonic() + 25.0,
                        "lang": reply_lang,
                    }
                fg_now = get_foreground_title()
                all_ok = all(r.ok for r in results) if results else False
                if hasattr(router, "remember_context"):
                    router.remember_context(intents, ok=all_ok)
                router.remember(text, chosen.message, app=fg_now)
                _log_v(
                    "ok" if all_ok else "exec_failed",
                    intents=intents,
                    ok=all_ok,
                    msg=chosen.message,
                    lang=reply_lang,
                    app_title=fg_now,
                )
                if chosen.action_taken != "tts_off":
                    await _say_reply(chosen.message, lang=reply_lang)
                if follow_up_enabled and chosen.action_taken not in {"await_send_confirm", "await_tab_choice"}:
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
            if kind == "ptt_wake":
                if standby:
                    speaker_obj.cancel()
                    last_active_ts = time.monotonic()
                    if not active:
                        active = True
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
            if (
                standby
                and active
                and idle_sleep_s > 0
                and not vad._active
                and pending_send is None
                and pending_confirm is None
                and pending_followup is None
                and pending_clarify is None
                and pending_tab_choice is None
                and (time.monotonic() - last_active_ts) >= idle_sleep_s
            ):
                _enter_standby_state()
                print(f"\n[Standby] Auto-paused after {int(idle_sleep_s)}s idle — say 'Aero, Himanshu here' to wake.", flush=True)
                overlay.show_status("Standby: Aero, Himanshu here", "#64748b")

            for ev in vad.feed(pcm, emit_speech=False):
                if ev.kind == "start":
                    baseline_noise_db = vad.noise_db
                    if active:
                        print("[Mic] Hearing...", flush=True)
                        overlay.show_status("Hearing speech...", "#f59e0b")
                elif ev.kind == "end":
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
                        stream = mic_chunks_for_device(device=new_idx, rate=16000)
                        pump_task = asyncio.create_task(_pump_audio(), name="aero-mic-pump")
                        print(f"[Mic] Switched live input -> {new_lbl}", flush=True)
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
        _stop_active_monitor()
        if sched_obj is not None:
            if own_sched:
                sched_obj.clear_timers()
            else:
                sched_obj.on_reminder = prev_cb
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
    print("- standby      : Wake-word Standby mode (say 'Aero, Himanshu here' to activate)")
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
    parser.add_argument("--standby", action="store_true", help="Listen in Standby until 'Aero, Himanshu here'")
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
                if choice == "voice":
                    mutex_h = acquire_voice_mutex()
                    if mutex_h is None:
                        print("[Aero] Another Aero voice/standby listener is already active.")
                        return 1
                    try:
                        if args.ensure_servers:
                            ensure_local_servers()
                        return asyncio.run(_run_voice(use_overlay=use_overlay, use_tts=use_tts, standby=False))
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
                print("\n[Aero] Standby listener is already running (say 'Aero, Himanshu here' anytime).")
                print("[Aero] Opening interactive Aero> text prompt in this window...")
                return asyncio.run(_run_repl(use_overlay=False, use_tts=False))
            try:
                if args.ensure_servers:
                    ensure_local_servers()
                return asyncio.run(_run_voice(use_overlay=use_overlay, use_tts=use_tts, standby=True))
            finally:
                release_voice_mutex(mutex_h)
        if args.ensure_servers:
            ensure_local_servers()
        if args.voice:
            mutex_h = acquire_voice_mutex()
            if mutex_h is None:
                print("[Aero] Another Aero voice/standby listener is already active.")
                return 1
            try:
                return asyncio.run(_run_voice(use_overlay=use_overlay, use_tts=use_tts, standby=False))
            finally:
                release_voice_mutex(mutex_h)
        if args.repl:
            return asyncio.run(_run_repl(use_overlay=use_overlay, use_tts=use_tts))
        if args.text:
            return asyncio.run(_run_text(args.text, dry_run=args.dry_run, use_overlay=use_overlay))
    except KeyboardInterrupt:
        print("\nStopped.")
        return 0
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
