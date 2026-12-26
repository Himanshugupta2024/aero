"""Continuous local Whisper + deterministic router + Aero hybrid runner."""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import hashlib
import inspect
import json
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
from .context_state import build_pending_clarify_task
from .executor import WindowsExecutor
from .mic_config import (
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
from .router_clarify import is_incomplete_fragment
from .scheduler import ScheduleManager
from .screen_find import get_foreground_title
from .speaker import Speaker, format_speech_text
from .runner_diagnostics import (
    _WHISPER_BASE_URL,
    _probe_whisper_local_status,
    _run_mic_check,
    analyze_pcm_diagnostics,
    run_voice_diagnose,
)
from .runner_servers import (
    _DEFAULT_WHISPER_PROMPT,
    _OLLAMA_GENERATE_URL,
    _VOICE_MUTEX_NAME,
    _build_whisper_prompt,
    _ensure_local_servers_impl,
    _probe_http,
    acquire_voice_mutex,
    install_startup_shortcut,
    release_voice_mutex,
    remove_startup_shortcut,
    startup_shortcut_path,
    warm_ollama_async,
)
from .runner_stt import (
    DEFAULT_VOICE_CONFIG_PATH,
    HybridSTT,
    _STT_SAFE_EXC_CLASS_RE,
    _VAD_HANGOVER_MS,
    _VAD_MARGIN_DB,
    _VAD_MAX_UTTERANCE_S,
    _VAD_MIN_DB,
    _VAD_NOISE_DB,
    _VAD_START_MS,
    _active_noise_mode,
    _format_stt_error_detail,
    _stt_cooldown_seconds,
    apply_learned_voice_defaults,
    format_stt_error_tag,
    is_likely_primary_speech,
    load_voice_settings,
    make_voice_vad,
    reset_vad,
    vad_threshold_db,
)
from .user_config import (
    listening_reply as _listening_reply,
    sleep_reply as _sleep_reply,
    wake_phrase as _wake_phrase_hint,
)

DEFAULT_UTTERANCE_LOG = DEFAULT_HOME_DIR / "utterances.jsonl"
_MIN_AUDIO_S = 0.35

_SECRET_CMD_MASK_RE = re.compile(
    r"\b((?:set|save|add)\s+(?:(?:api\s+)?key\s+(?:for\s+)?)?(?:gemini|groq|openrouter|openai)(?:\s+key)?)\s+\S+",
    re.I,
)


def _scrub_log_text(text: str, *, brain: AeroBrain | None = None) -> str:
    from .redaction import redact_text

    secrets = tuple(brain._active_secrets() if brain is not None else ())
    masked = _SECRET_CMD_MASK_RE.sub(r"\1 ***", redact_spoken_secrets(text or ""))
    return scrub_secrets(redact_text(masked, extra_secrets=secrets), list(secrets))


def _scrub_log_obj(value: Any, *, brain: AeroBrain | None = None) -> Any:
    from .redaction import redact_obj

    secrets = tuple(brain._active_secrets() if brain is not None else ())
    clean = redact_obj(value, extra_secrets=secrets)
    if isinstance(clean, str):
        return _scrub_log_text(clean, brain=brain)
    if isinstance(clean, dict):
        return {str(k): _scrub_log_obj(v, brain=brain) for k, v in clean.items()}
    if isinstance(clean, list):
        return [_scrub_log_obj(v, brain=brain) for v in clean]
    return clean


_NEGATIVE_CORRECTION_RE = re.compile(
    r"^(?:that\s+was\s+wrong|wrong(?:\s+action|\s+result)?|no[,\s]+wrong|redo(?:\s+that|\s+it)?|"
    r"galat(?:\s+tha|\s+hai|\s+kiya)?|nahi\s+yeh\s+nahi|dobara\s+karo|"
    r"गलत(?:\s+था|\s+है|\s+किया)?|नहीं\s+यह\s+नहीं)$",
    re.I,
)


def is_negative_correction(text: str) -> bool:
    """True for explicit short negative feedback follow-ups ('galat', 'wrong', 'redo')."""
    clean = " ".join((text or "").split()).strip(" .!?,।")
    return bool(clean and _NEGATIVE_CORRECTION_RE.match(clean))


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
    task_id: str = "",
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
        "app": _scrub_log_text(" ".join((app or "").split()), brain=brain)[:80],
        "message": _scrub_log_text(" ".join((message or "").split()), brain=brain)[:200],
    }
    if turn_id:
        rec["turn_id"] = str(turn_id)[:32]
    if task_id:
        rec["task_id"] = _scrub_log_text(str(task_id), brain=brain)[:64]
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
        rec["metrics"] = _scrub_log_obj(metrics, brain=brain)
    try:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        if target_path.is_file() and target_path.stat().st_size >= 5_000_000:
            from .mission_trace import rotate_jsonl_if_needed

            rotate_jsonl_if_needed(target_path, max_bytes=5_000_000, keep_backups=3)
        with open(target_path, "a", encoding="utf-8", errors="ignore") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except OSError:
        pass

_DEFAULT_IDLE_SLEEP_S = 120.0


def ensure_local_servers(
    *,
    aero_home: Path | None = None,
    whisper_prompt: str | None = None,
    wait_s: float = 10.0,
    include_ollama: bool = True,
) -> tuple[bool, bool]:
    """Start detached local Whisper STT and Ollama servers if offline; wait briefly for Whisper."""
    return _ensure_local_servers_impl(
        aero_home=aero_home,
        whisper_prompt=whisper_prompt,
        wait_s=wait_s,
        include_ollama=include_ollama,
        _probe_http_fn=_probe_http,
        _load_config_fn=load_config,
    )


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
        cli_turn_id = f"cli-{int(time.time() * 1000)}"
        run_kw_cli: dict[str, Any] = {"reply_lang": router.last_reply_lang}
        if "turn_id" in inspect.signature(executor.run_all).parameters:
            run_kw_cli["turn_id"] = cli_turn_id
        results = await asyncio.to_thread(executor.run_all, intents, **run_kw_cli)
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
            turn_id=cli_turn_id,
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
    watch: bool = False,
    watch_mode: str = "local_diff",
    watch_keywords: str = "",
    watch_ollama: bool = False,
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

    # Track whether desktop automation is actively running so genuine physical user input
    # pauses/cancels it without killing idle listening or TTS barge-in.
    automation_active = threading.Event()
    last_takeover_ts = 0.0

    def _on_user_input(kind: str, _keycode: int | None, _at: float) -> None:
        nonlocal last_takeover_ts
        if not automation_active.is_set():
            return
        if kind not in {"key_down", "mouse_down", "mouse_drag"}:
            return
        now_t = time.monotonic()
        if (now_t - last_takeover_ts) < 0.25:
            return
        last_takeover_ts = now_t
        ks.trigger(f"User takeover ({kind})")
        if active_cancel_evt is not None:
            active_cancel_evt.set()
        speaker_obj.cancel()
        _set_ov_state("blocked", "Paused (user input)", fallback_color="#f59e0b")
        _wake_loop()

    def _start_active_monitor() -> None:
        nonlocal monitor
        if monitor is None:
            monitor = UserInputMonitor(ks, on_user_input=_on_user_input, on_kill=_on_kill).start()

    def _stop_active_monitor() -> None:
        nonlocal monitor
        if monitor is not None:
            monitor.stop()
            monitor = None

    watch_enabled = bool(watch) or os.environ.get("AERO_LIVE_WATCH", "").strip().lower() in {"1", "true", "yes", "on"}
    live_watcher_obj = None
    if watch_enabled and audio_source is None:
        try:
            from .live_capture import CaptureTarget
            from .live_watcher import LiveVisionDaemon, set_shared_watcher

            def _on_watch_alert(alert: dict[str, Any]) -> None:
                msg = str(alert.get("summary") or "").strip()
                if msg:
                    print(f"\n[WatchAlert:{alert.get('rule', 'rule')}] {msg}", flush=True)
                    overlay.show_status(f"Alert: {msg[:32]}", "#f59e0b")

            live_watcher_obj = LiveVisionDaemon(
                killswitch=ks,
                memory_store=getattr(router, "memory", None),
                publish_state=False,
                on_alert=_on_watch_alert,
            )
            kw_rules = [k.strip() for k in str(watch_keywords or "").split(",") if k.strip()]
            w_res = live_watcher_obj.start(
                CaptureTarget(kind="monitor", monitor_index=1),
                mode=watch_mode,
                fps=4.0,
                perceive=True,
                remember=False,
                ollama_filter=bool(watch_ollama),
                rules=kw_rules or None,
            )
            if w_res.get("ok"):
                set_shared_watcher(live_watcher_obj)
                if not active:
                    live_watcher_obj.pause()
            else:
                live_watcher_obj = None
        except Exception as w_exc:
            print(f"[LiveWatch] Disabled: {type(w_exc).__name__}: {w_exc}", file=sys.stderr, flush=True)
            live_watcher_obj = None

    def _reset_killswitch() -> None:
        ks.reset()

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
    last_tts_metrics: dict[str, Any] = {
        "first_audio_ms": 0,
        "first_audio_ts": 0.0,
        "barge_in": False,
        "interrupted_cmd": "",
        "barge_in_cancel_ms": 0,
        "partial_to_final_ms": 0,
    }
    last_vad_silence_ms: int = 0
    conversation_id: str = f"conv-{uuid.uuid4().hex[:8]}"
    last_wake_meta: dict[str, Any] = {"source": "", "inference_ms": 0.0, "detection_latency_ms": 0.0}
    last_tts_err_logged = ""

    def _reset_tts_metrics() -> None:
        last_tts_metrics["first_audio_ms"] = 0
        last_tts_metrics["first_audio_ts"] = 0.0
        last_tts_metrics["barge_in"] = False
        last_tts_metrics["interrupted_cmd"] = ""
        last_tts_metrics["barge_in_cancel_ms"] = 0
        last_tts_metrics["partial_to_final_ms"] = 0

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

    async def _watch_mid_tts_barge_in(
        stop_evt: asyncio.Event,
        *,
        grace_s: float = 0.45,
        early_cancel_evt: asyncio.Event | None = None,
    ) -> tuple[bool, str]:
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
        early_deadline = 0.0
        t_start_ts = 0.0
        while (not stop_evt.is_set() or (cancelled_early and time.monotonic() < early_deadline)) and not ks.stopped:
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
                    # Immediately hush active TTS on sustained headset speech, then keep capturing
                    # until end-of-utterance so the barge-in command is not lost when TTS exits early.
                    t_c0 = time.monotonic()
                    speaker_obj.cancel()
                    last_tts_metrics["barge_in_cancel_ms"] = max(1, int((time.monotonic() - t_c0) * 1000))
                    t_start_ts = t_c0
                    cancelled_early = True
                    early_deadline = time.monotonic() + 2.5
                    if early_cancel_evt is not None:
                        early_cancel_evt.set()
                    continue
                if ev_b.kind != "end":
                    continue
                dur_b = len(ev_b.pcm) / 2 / max(1, rate_c)
                ok_pb, _why_pb = is_likely_primary_speech(ev_b.pcm, rate_c, noise_db=baseline_noise_db)
                if dur_b < 0.25 or not heard_speech(ev_b.pcm, rate_c) or not ok_pb:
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
                # Never execute a partial/dangling speech fragment (e.g. "Sidebar is the") as a final command.
                # Keep TTS cancelled and let the main VAD capture the user's complete follow-up instruction.
                if is_incomplete_fragment(t_b):
                    speaker_obj.cancel()
                    print(f"\n[Barge-in] Cancelled TTS on partial fragment '{t_b}' — listening for full command.", flush=True)
                    return True, ""
                if len(t_b.split()) >= 1:
                    speaker_obj.cancel()
                    if t_start_ts > 0.0:
                        last_tts_metrics["partial_to_final_ms"] = max(1, int((time.monotonic() - t_start_ts) * 1000))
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
        early_cancel_evt = asyncio.Event()
        watch_task: asyncio.Task[tuple[bool, str]] | None = None
        if allow_barge_in and barge_in_enabled:
            discard_audio = False
            watch_task = asyncio.create_task(
                _watch_mid_tts_barge_in(stop_watch, early_cancel_evt=early_cancel_evt),
                name="aero-tts-barge-watch",
            )

        try:
            spoke = await asyncio.to_thread(call_fn, spoken, **say_kw)
        finally:
            stop_watch.set()
            barge_hit, new_cmd = False, ""
            if watch_task is not None:
                wait_t = 3.0 if early_cancel_evt.is_set() else 0.6
                try:
                    barge_hit, new_cmd = await asyncio.wait_for(watch_task, timeout=wait_t)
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
        if not spoke and not ks.stopped and sp_err and sp_err != "edge_tts_cooldown" and sp_err != last_tts_err_logged:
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
        if live_watcher_obj is not None:
            live_watcher_obj.pause()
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
        norm_ms = 0
        clarify_ms = 0
        obs_ms = 0
        turn_llm_calls = 0
        turn_model_used = ""
        raw = ""
        turn_barge_cancel_ms = int(last_tts_metrics.get("barge_in_cancel_ms") or 0)
        turn_partial_to_final_ms = int(last_tts_metrics.get("partial_to_final_ms") or 0)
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

            t_norm0 = time.monotonic()
            text = clean_transcript(raw)
            reply_lang = detect_reply_language(text)
            norm_ms = int((time.monotonic() - t_norm0) * 1000)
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
                    vad_silence_end_ms=last_vad_silence_ms,
                    barge_in_cancel_ms=turn_barge_cancel_ms,
                    partial_to_final_ms=turn_partial_to_final_ms,
                    norm_ms=norm_ms,
                    clarify_ms=clarify_ms,
                    obs_ms=obs_ms,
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

            if is_negative_correction(text) and getattr(router, "_history", None):
                try:
                    from .learning import LearningEngine

                    last_cmd, last_out = router._history[-1]
                    LearningEngine(router.memory).record_user_correction(
                        text,
                        last_command=last_cmd,
                        last_outcome=last_out,
                        app=get_foreground_title(),
                        turn_id=turn_id,
                        actor="voice",
                    )
                except Exception:
                    pass
                print("[Feedback] Noted correction for review (no rule auto-changed).", flush=True)
                _log_v("user_correction", intents=[], ok=True, msg="Recorded pending negative feedback.", lang=detect_reply_language(text))
                rearm_listening = True
                return "user_correction"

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
                    automation_active.set()
                    try:
                        tc_res = (await asyncio.to_thread(executor.run_all, [retry_it], **tc_kw))[0]
                    finally:
                        automation_active.clear()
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
                    automation_active.set()
                    try:
                        c_results = await asyncio.to_thread(executor.run_all, exec_intents, **run_kw_c)
                    finally:
                        automation_active.clear()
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
                t_cl0 = time.monotonic()
                _MERGEABLE_SLOTS = {
                    "message", "message_body", "screenshot_dest", "timer", "search", "spotify_song", "song", "music",
                    "folder", "file", "image_prompt", "ui_number", "job_role", "job_select", "app", "contact",
                    "website", "browser_website", "open_target", "browser",
                }
                _has_browser_hi_cue = bool(
                    re.search(r"(?:क्रोम|ख्रोम|ब्रेव|ब्राउ[जज़]र|प्राउ[जज़]र|यूट[ू्]?य?ूब|हॉटस्टार|जियो|खोल)", text)
                )
                if cl_slot not in _MERGEABLE_SLOTS or is_standalone_command(text):
                    # Preserve active clarification on unroutable Devanagari background chatter,
                    # but NEVER drop replies carrying explicit browser/site/open cues.
                    if (
                        not is_standalone_command(text)
                        and not _has_browser_hi_cue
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
                        resolved_application=str(cur_cl.get("resolved_application") or ""),
                    )
                    if combined and combined != str(cur_cl.get("original_text") or "") and combined != text:
                        print(f"\n[Clarify] Combined '{text}' -> '{combined}'", flush=True)
                        text = combined
                    elif combined == text and combined != str(cur_cl.get("original_text") or ""):
                        print(f"\n[Clarify] Standalone reply: '{text}'", flush=True)
                clarify_ms = int((time.monotonic() - t_cl0) * 1000)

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
                if live_watcher_obj is not None:
                    live_watcher_obj.resume()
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
            obs_ms = int(round(float(getattr(router, "last_resolve_ms", 0.0) or 0.0)))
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
                same_slot_specific = (
                    cur_slot in {"website", "browser_website", "open_target"}
                    and last_clarify_slot == cur_slot
                    and bool(ask_it.args.get("resolved_application"))
                    and "spelling" in question.lower()
                )
                if is_vague_clarify_question(question) or (last_clarify_slot and last_clarify_slot == cur_slot and not same_slot_specific):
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
                    pending_clarify = build_pending_clarify_task(
                        conversation_id=conversation_id,
                        task_id=turn_id,
                        original_request=str(ask_it.args.get("original_text") or text),
                        question=question,
                        slot=cur_slot,
                        lang=reply_lang,
                        resolved_application=str(ask_it.args.get("resolved_application") or ""),
                        resolved_target=str(ask_it.args.get("resolved_target") or ""),
                        missing_slots=list(ask_it.args.get("missing_slots") or [cur_slot]),
                        last_transcript=text,
                        ttl_s=30.0,
                    )
                    if cur_slot == "spotify_song" and hasattr(router, "context"):
                        router.context.set_active_task(
                            task_id=f"spotify-{turn_id}",
                            previous_request=str(ask_it.args.get("original_text") or text),
                            resolved_intent="spotify_play",
                            active_app="spotify",
                            pending_clarification=question,
                            ttl_s=120.0,
                        )
                    print(f"[Ask] {question}", flush=True)
                    overlay.show_status("Waiting for your reply...", "#38bdf8")
                last_active_ts = time.monotonic()
                await _say_reply(question, lang=reply_lang)
                _log_v("clarify_prompted", intents=[ask_it], ok=True, msg=question, lang=reply_lang, app_title=get_foreground_title())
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
                _clip_s = round(len(audio) / max(1.0, float(rate) * 2.0), 2) if audio else 0.0
                if turn_wake_source == "ptt" and 0.0 < _clip_s < 1.1:
                    print(
                        f"[Mic hint] Short clip ({_clip_s:.2f}s) on {mic_label} — speak slightly after Ctrl+Alt+Space or check Bluetooth HFP mic warmup.",
                        flush=True,
                    )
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
            _ra_params = inspect.signature(executor.run_all).parameters
            if "reply_lang" in _ra_params:
                run_kw["reply_lang"] = reply_lang
            if "turn_id" in _ra_params:
                run_kw["turn_id"] = turn_id
            t_exec0 = time.monotonic()
            automation_active.set()
            try:
                results = await asyncio.to_thread(executor.run_all, exec_intents, **run_kw)
            finally:
                automation_active.clear()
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
                if hasattr(router, "record_outcome"):
                    router.record_outcome(intents, chosen, raw_text=text)
                router.remember(text, chosen.message, app=fg_now)
                if chosen.action_taken != "tts_off":
                    speak_msg = chosen.message
                    if trailing_ask is not None and all_ok:
                        q_tail = trailing_ask.target.strip()
                        if q_tail and not is_vague_clarify_question(q_tail):
                            pending_clarify = build_pending_clarify_task(
                                conversation_id=conversation_id,
                                task_id=turn_id,
                                original_request=str(trailing_ask.args.get("original_text") or text),
                                question=q_tail,
                                slot=str(trailing_ask.args.get("slot") or "detail"),
                                lang=reply_lang,
                                resolved_application=str(trailing_ask.args.get("resolved_application") or ""),
                                resolved_target=str(trailing_ask.args.get("resolved_target") or ""),
                                missing_slots=list(trailing_ask.args.get("missing_slots") or [str(trailing_ask.args.get("slot") or "detail")]),
                                last_transcript=text,
                                ttl_s=35.0,
                                extra={"context": chosen.message[:300]},
                            )
                            if str(trailing_ask.args.get("slot") or "") == "spotify_song" and hasattr(router, "context"):
                                router.context.set_active_task(
                                    task_id=f"spotify-{turn_id}",
                                    previous_request=str(trailing_ask.args.get("original_text") or text),
                                    resolved_intent="spotify_play",
                                    active_app="spotify",
                                    pending_clarification=q_tail,
                                    ttl_s=120.0,
                                )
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
                        if live_watcher_obj is not None:
                            live_watcher_obj.resume()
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
                        if live_watcher_obj is not None:
                            live_watcher_obj.resume()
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
            cur_dbfs = rms_dbfs(pcm)
            _meter_lbl = "ACTIVE" if active else ("WAKE:off" if wake_engine_failed else ("WAKE:sherpa" if wake_engine_active else "STANDBY"))
            mic_meter.update(cur_dbfs, label=_meter_lbl)
            _ov_state_path = getattr(overlay, "state_path", None)
            _now_vpub = time.monotonic()
            if _ov_state_path is not None and (_now_vpub - locals().get("_last_vpub_ts", 0.0)) >= 0.75:
                _last_vpub_ts = _now_vpub
                try:
                    from .desktop_state import publish_desktop_state as _pub_ds

                    _idle_lbl, _idle_c = _idle_status()
                    _w_eng = "error" if wake_engine_failed else ("sherpa" if wake_engine_active else "legacy")
                    _w_st = "active" if active else ("error" if wake_engine_failed else ("standby" if standby else "paused"))
                    _pub_ds(
                        _idle_lbl,
                        _idle_c,
                        path=_ov_state_path,
                        state=("listening" if active else "idle"),
                        voice={
                            "active_mic": str(mic_label or ""),
                            "wake_engine": _w_eng,
                            "wake_state": _w_st,
                            "audio_level_dbfs": round(float(cur_dbfs), 1),
                        },
                    )
                except Exception:
                    pass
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
                    if live_watcher_obj is not None:
                        live_watcher_obj.resume()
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
                    last_vad_silence_ms = int((getattr(vad, "_silent_samples", 0) / max(1, rate)) * 1000)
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
        if live_watcher_obj is not None:
            try:
                from .live_watcher import set_shared_watcher

                set_shared_watcher(None)
            except Exception:
                pass
            live_watcher_obj.stop()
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
    parser.add_argument("--watch", action="store_true", help="Enable background real-time LiveVisionDaemon screen watching during voice/standby")
    parser.add_argument("--watch-mode", default="local_diff", choices=("local_diff", "gemini_live"), help="Screen watch backend mode")
    parser.add_argument("--watch-keywords", default="", help="Comma-separated watch alert keywords")
    parser.add_argument("--ollama-filter", action="store_true", help="Run local Ollama semantic delta filter on watch changes")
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
                        return asyncio.run(_run_voice(use_overlay=use_overlay, use_tts=use_tts, standby=False, whisper_ready=w_ok, watch=args.watch, watch_mode=args.watch_mode, watch_keywords=args.watch_keywords, watch_ollama=args.ollama_filter))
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
                return asyncio.run(_run_voice(use_overlay=use_overlay, use_tts=use_tts, standby=True, whisper_ready=w_ok, watch=args.watch, watch_mode=args.watch_mode, watch_keywords=args.watch_keywords, watch_ollama=args.ollama_filter))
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
                return asyncio.run(_run_voice(use_overlay=use_overlay, use_tts=use_tts, standby=False, whisper_ready=w_ok, watch=args.watch, watch_mode=args.watch_mode, watch_keywords=args.watch_keywords, watch_ollama=args.ollama_filter))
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
