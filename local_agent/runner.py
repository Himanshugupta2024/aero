"""Continuous local Whisper + deterministic router + Aero hybrid runner."""

from __future__ import annotations

import argparse
import array
import asyncio
import json
import math
import os
import signal
import sys
import threading
import urllib.request
from typing import Any

from freefall.act.interrupt import UserInputMonitor
from freefall.audio.sources import mic_chunks
from freefall.audio.stt import LocalWhisper
from freefall.audio.utterance import clean_transcript, heard_speech, is_stop
from freefall.audio.vad import EnergyVAD, rms_dbfs
from freefall.config import load_config
from freefall.safety.killswitch import KillSwitch

from .executor import WindowsExecutor
from .overlay import OverlayUI
from .router import IntentRouter, is_noise_hallucination, is_unclear_transcript
from .scheduler import ScheduleManager
from .speaker import Speaker, format_speech_text

_WHISPER_BASE_URL = "http://127.0.0.1:8178/v1"
_OLLAMA_GENERATE_URL = "http://127.0.0.1:11434/api/generate"
_MIN_AUDIO_S = 0.35

# Tuned for quiet laptop/headset mics (~ -60 dBFS ambient) while rejecting <90ms clicks and capping at 10s for CPU Whisper.
_VAD_MIN_DB = -53.0
_VAD_MARGIN_DB = 8.0
_VAD_START_MS = 90
_VAD_HANGOVER_MS = 500
_VAD_NOISE_DB = -60.0
_VAD_MAX_UTTERANCE_S = 10.0


def warm_ollama_async(
    *,
    generate_url: str = _OLLAMA_GENERATE_URL,
    model: str = "qwen3.5:2b",
) -> None:
    """Preload the local Ollama fallback model non-blocking so voice fallback stays fast."""
    if os.environ.get("AERO_NO_WARMUP") == "1" or os.environ.get("FREEFALL_NO_WARMUP") == "1":
        return

    def _preload() -> None:
        body = json.dumps({"model": model, "prompt": "", "keep_alive": "30m"}).encode("utf-8")
        req = urllib.request.Request(generate_url, data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=25.0) as resp:
                resp.read()
        except Exception:
            pass

    threading.Thread(target=_preload, name="aero-ollama-warm", daemon=True).start()


def make_voice_vad(rate: int = 16000) -> EnergyVAD:
    """Create EnergyVAD tuned for quiet laptop microphones and bounded CPU STT latency."""
    return EnergyVAD(
        rate=rate,
        margin_db=_VAD_MARGIN_DB,
        min_db=_VAD_MIN_DB,
        start_ms=_VAD_START_MS,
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


def _active_input_device_label() -> str:
    """Return active OS default input device label via sounddevice without raising."""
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
    return "unknown input device"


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
        f"[Not understood] '{text}' — try 'open <app/folder>', 'play <movie/song>', "
        "'message <name> <text>', 'pause', 'brightness up', or prefix 'vision <task>'"
    )


def _run_mic_check() -> None:
    """Capture 0.8s PCM via sounddevice.RawInputStream and report level vs VAD threshold."""
    rate = 16000
    duration_s = 0.8
    frames = int(rate * duration_s)
    mic_label = _active_input_device_label()
    thresh_db = vad_threshold_db(make_voice_vad(rate=rate))
    print(f"[Mic] Sampling {duration_s:.1f}s on {mic_label}...", flush=True)
    try:
        import sounddevice as sd

        with sd.RawInputStream(samplerate=rate, channels=1, dtype="int16") as stream:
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
) -> int:
    router = router or IntentRouter()
    if dry_run or not use_llm:
        intents = router.route(text)
    else:
        intents = await asyncio.to_thread(router.route_with_llm, text)
    if not intents:
        print(_not_understood_hint(text))
        return 1
    if dry_run:
        print(f"Dry-run plan for {text!r}:")
        _print_plan(intents)
        return 0

    ks = KillSwitch()
    own_overlay = overlay is None
    overlay_obj = overlay if overlay is not None else OverlayUI(enabled=use_overlay).start()
    own_sched = scheduler is None
    sched_obj = scheduler if scheduler is not None else ScheduleManager()
    monitor = UserInputMonitor(ks).start()
    try:
        executor = WindowsExecutor(overlay=overlay_obj, killswitch=ks, scheduler=sched_obj)
        print(f"Plan: {', '.join(i.describe() for i in intents)}")
        results = await asyncio.to_thread(executor.run_all, intents)
        for res in results:
            tag = "OK" if res.ok else "FAIL"
            print(f"  [{tag}] {res.message}")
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
            overlay_obj.show_status("Aero Companion Ready", "#38bdf8")


async def _run_voice(
    *,
    use_overlay: bool,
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
) -> int:
    cfg = load_config()
    whisper_url = cfg.base_url_unchecked("whisper-local") or _WHISPER_BASE_URL
    stt = stt if stt is not None else LocalWhisper("", whisper_url, language=cfg.stt_language)
    router = router or IntentRouter()
    ks = executor.killswitch if executor is not None else KillSwitch()
    own_overlay = executor is None and overlay is None
    own_sched = executor is None and scheduler is None

    loop = asyncio.get_running_loop()
    chunk_q: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

    def _post_reminder(msg: str) -> None:
        try:
            loop.call_soon_threadsafe(chunk_q.put_nowait, ("reminder", msg))
        except RuntimeError:
            pass

    if executor is None:
        overlay_obj = overlay if overlay is not None else OverlayUI(enabled=use_overlay).start()
        sched_obj = scheduler if scheduler is not None else ScheduleManager(on_reminder=_post_reminder)
        prev_cb = sched_obj.on_reminder
        sched_obj.on_reminder = _post_reminder
        executor = WindowsExecutor(overlay=overlay_obj, killswitch=ks, scheduler=sched_obj)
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
        warm_ollama_async()

    def _wake_loop() -> None:
        try:
            loop.call_soon_threadsafe(chunk_q.put_nowait, ("kill", None))
        except RuntimeError:
            pass

    def _on_kill() -> None:
        speaker_obj.cancel()
        overlay.show_status("Stopped (Esc x2)", "#ef4444")
        _wake_loop()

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

    monitor = UserInputMonitor(ks, on_kill=_on_kill).start()
    vad = vad or make_voice_vad(rate=16000)

    mic_label = _active_input_device_label()
    init_thresh = vad_threshold_db(vad)
    lang_label = cfg.stt_language or "auto"
    print("Aero Local Voice Ready (100% Offline Whisper + Fast Windows Router).")
    print(
        f"- Mic: {mic_label} | VAD threshold: {init_thresh:.1f} dBFS "
        f"(min_db={vad.min_db:.1f}, margin={vad.margin_db:.1f} dB) | STT lang: {lang_label}"
        f" | Voice reply: {'on' if speaker_obj.enabled else 'off'}"
    )
    print(
        "- Speak naturally: 'open chrome', 'set brightness 50%', 'set volume 60%', "
        "'click submit', 'message rahul hi', 'mute voice'"
    )
    print("- Say 'stop listening' or 'exit voice', or press Esc twice to quit.")
    overlay.show_status("Listening...", "#38bdf8")

    stream = audio_source if audio_source is not None else mic_chunks(rate=16000)
    discard_audio = False
    baseline_noise_db = vad.noise_db
    stream_eof = False
    stream_err: BaseException | None = None
    last_rate = 16000

    async def _say_reply(msg: str) -> None:
        if not speaker_obj.enabled or ks.stopped:
            return
        spoken = format_speech_text(msg)
        if not spoken:
            return
        overlay.show_status("Speaking...", "#22c55e")
        spoke = await asyncio.to_thread(speaker_obj.say_sync, spoken, clean=False)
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

    async def _handle_utterance(audio: bytes, rate: int) -> str:
        nonlocal discard_audio, stream_eof, stream_err
        dur_s = len(audio) / 2 / rate
        if dur_s < _MIN_AUDIO_S or not heard_speech(audio, rate):
            print(f"[Mic] (ignored short/quiet audio: {dur_s:.2f}s)", flush=True)
            reset_vad(vad, baseline_noise_db=baseline_noise_db)
            overlay.show_status("Listening...", "#38bdf8")
            return "noise"

        # Pause/discard incoming mic audio during Whisper STT and command execution.
        discard_audio = True
        rearm_listening = False
        try:
            overlay.show_status("Transcribing...", "#a855f7")
            try:
                raw = await stt.transcribe(audio, rate)
            except Exception as exc:
                print(f"[STT error] {exc}", flush=True)
                overlay.show_status("Whisper server offline?", "#ef4444")
                return "error"

            text = clean_transcript(raw)
            if is_noise_hallucination(text):
                if raw and not raw.strip().startswith("["):
                    print(f"[Mic] (ignored noise/silence: {raw.strip()!r})", flush=True)
                rearm_listening = True
                return "noise"

            print(f"\n[Heard] {text}", flush=True)
            if is_stop(text):
                print("[Stop] Cancelled.", flush=True)
                rearm_listening = True
                return "stop"

            if is_unclear_transcript(text):
                print(f"[Unclear] Heard '{text}' — please repeat in English/Hinglish", flush=True)
                overlay.show_status("Unclear — repeat in English/Hinglish", "#f59e0b")
                await _say_reply("Didn't catch that. Please repeat.")
                return "unclear"

            intents = await asyncio.to_thread(router.route_with_llm, text) if use_llm else router.route(text)
            if not intents:
                print(_not_understood_hint(text), flush=True)
                overlay.show_status("Not understood — try open/play/ask", "#f59e0b")
                if len(text.split()) >= 2:
                    await _say_reply(f"Didn't understand {text[:45]}")
                return "not_understood"

            if any(i.confirm for i in intents):
                print(f"[Confirm required] Run '{text}' from Aero> prompt to confirm [y/N].", flush=True)
                overlay.show_status("Confirm needed at Aero> prompt", "#f59e0b")
                await _say_reply("Please confirm in the terminal.")
                return "confirm_blocked"

            overlay.show_status(f"Heard: {text[:30]}", "#38bdf8")
            _print_plan(intents)
            results = await asyncio.to_thread(executor.run_all, intents)
            for res in results:
                print(f"  -> {res.message}", flush=True)
                if res.action_taken == "tts_off":
                    speaker_obj.cancel()
                    speaker_obj.enabled = False
                elif res.action_taken == "tts_on":
                    speaker_obj.enabled = True
                    speaker_obj.start()
            if any(r.action_taken == "exit_voice" for r in results) or ks.stopped:
                if not ks.stopped:
                    await _say_reply("Voice paused.")
                return "exit"
            if results:
                meaningful = [r for r in results if r.action_taken != "wait_ms"]
                chosen = (meaningful[-1] if meaningful else results[-1])
                if chosen.action_taken != "tts_off":
                    await _say_reply(chosen.message)
            rearm_listening = True
            return "ok"
        finally:
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            eof, err = _drain_chunk_queue(chunk_q)
            if eof:
                stream_eof = True
            if err is not None and stream_err is None:
                stream_err = err
            reset_vad(vad, baseline_noise_db=baseline_noise_db)
            discard_audio = False
            if rearm_listening and not ks.stopped:
                overlay.show_status("Listening...", "#38bdf8")

    pump_task = asyncio.create_task(_pump_audio(), name="aero-mic-pump")
    try:
        exit_requested = False
        while not ks.stopped and not stream_eof and not exit_requested:
            kind, payload = await chunk_q.get()
            if kind == "kill":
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
                        overlay.show_status("Listening...", "#38bdf8")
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
                break

            for ev in vad.feed(pcm, emit_speech=False):
                if ev.kind == "start":
                    baseline_noise_db = vad.noise_db
                    print("[Mic] Hearing...", flush=True)
                    overlay.show_status("Hearing speech...", "#f59e0b")
                elif ev.kind == "end":
                    status = await _handle_utterance(ev.pcm, rate)
                    if status == "exit":
                        exit_requested = True
                        break
                    if stream_err is not None:
                        raise stream_err
                    if stream_eof or ks.stopped:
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
        monitor.stop()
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
    warm_ollama_async()
    repl_overlay = OverlayUI(enabled=use_overlay).start()
    repl_speaker = Speaker(enabled=use_tts)

    def _on_repl_reminder(msg: str) -> None:
        print(f"\n[Reminder] {msg}\nAero> ", end="", flush=True)
        repl_overlay.show_status(f"Reminder: {msg[:28]}", "#f59e0b")
        if repl_speaker.enabled:
            repl_speaker.say_sync(f"Reminder: {msg}", clean=False)

    repl_scheduler = ScheduleManager(on_reminder=_on_repl_reminder)
    print("\nAero Hybrid Local Agent Ready (100% Free & Offline).")
    print("- voice        : Continuous mic mode (Whisper + Fast Windows Router + Status Pill)")
    print("- mic          : Test active microphone level")
    print("- contacts     : List saved contacts (or 'add contact <name> <phone>')")
    print("- <task>       : Run directly (e.g. open spotify, set brightness 50%, remind me in 1 minute stretch)")
    print("- dry <task>   : Preview parsed plan only (no actions)")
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
            if low == "voice":
                await _run_voice(
                    use_overlay=use_overlay,
                    router=router,
                    use_tts=use_tts,
                    overlay=repl_overlay,
                    scheduler=repl_scheduler,
                )
                repl_scheduler.on_reminder = _on_repl_reminder
                repl_overlay.show_status("Aero Companion Ready", "#38bdf8")
                continue
            if low == "mic":
                await asyncio.to_thread(_run_mic_check)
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
                )
                continue
            await _run_text(
                line,
                dry_run=False,
                use_overlay=use_overlay,
                router=router,
                overlay=repl_overlay,
                scheduler=repl_scheduler,
            )
    finally:
        repl_scheduler.clear_timers()
        repl_speaker.stop()
        repl_overlay.stop()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Aero Local Windows Voice Agent")
    parser.add_argument("--voice", action="store_true", help="Run continuous microphone voice loop")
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
        if args.voice:
            return asyncio.run(_run_voice(use_overlay=use_overlay, use_tts=use_tts))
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
