"""Offline Windows SAPI text-to-speech speaker with instant cancel."""

from __future__ import annotations

import asyncio
import ctypes
import os
import queue
import re
import tempfile
import threading
import time
from typing import Callable

try:
    import edge_tts  # type: ignore
except Exception:
    edge_tts = None  # type: ignore


_SVS_ASYNC = 1
_SVS_PURGE = 2

_PATH_RE = re.compile(r"[A-Za-z]:\\[^\s]+")
_URL_RE = re.compile(r"https?://\S+", re.I)
_WS_RE = re.compile(r"\s+")


_DEVANAGARI_RE = re.compile(r"[\u0900-\u097f]")
_HINGLISH_TTS_RE = re.compile(
    r"\b(?:karo|kholo|khol|band|bhejo|samjhao|padho|batao|likho|chalao|kitna|kaise|haan|nahi|hai|hain|hua|hui|rah|raha|rahi|hoon|kar|diya|di|gaya|gayi|chahiye|sakta|sakte)\b",
    re.I,
)


def pick_neural_voice(text: str, lang_hint: str = "auto") -> str:
    """Select natural Indian Edge Neural voice matching Devanagari Hindi, Hinglish, or English."""
    lang = (lang_hint or "auto").lower()
    if lang == "auto":
        if _DEVANAGARI_RE.search(text or ""):
            lang = "hi"
        elif _HINGLISH_TTS_RE.search(text or ""):
            lang = "hinglish"
        else:
            lang = "en"
    if lang in {"hi", "hinglish"}:
        return "hi-IN-SwaraNeural"
    return "en-IN-NeerjaNeural"


def _mci(cmd: str) -> tuple[int, str]:
    buf = ctypes.create_unicode_buffer(256)
    rc = int(ctypes.windll.winmm.mciSendStringW(cmd, buf, 255, None))
    return rc, buf.value.strip()


def format_speech_text(text: str, *, max_chars: int = 140) -> str:
    """Turn an executor/router status line into concise spoken English."""
    s = (text or "").strip()
    if not s:
        return ""
    if s.startswith("[Unclear]"):
        return "Didn't catch that. Please repeat."
    if s.startswith("[Not understood]"):
        s = s[len("[Not understood]") :].strip()
        if " — try " in s:
            s = s.split(" — try ", 1)[0].strip()
        s = s.strip(" .'\"")
        s = "Didn't understand " + s if s else "Didn't understand that."
    elif s.startswith("[ERR]"):
        s = "Error: " + s[len("[ERR]") :].strip()
    else:
        for prefix in ("[OK]", "[WARN]", "->"):
            if s.startswith(prefix):
                s = s[len(prefix) :].strip()
    s = _PATH_RE.sub("", s)
    s = _URL_RE.sub("link", s)
    s = s.replace("%", " percent")
    s = re.sub(r"\([^)]{0,60}\)", "", s)
    s = _WS_RE.sub(" ", s).strip(" .,:;-'\"")
    if not s:
        return ""
    if len(s) > max_chars:
        cut = s[:max_chars].rsplit(" ", 1)[0].strip()
        s = cut or s[:max_chars].strip()
    return s


class Speaker:
    """Thread-safe offline Windows SAPI.SpVoice wrapper running on one STA thread."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        rate: int = 1,
        volume: int = 100,
        voice_factory: Callable[[], object] | None = None,
        use_neural: bool = True,
    ) -> None:
        self.enabled = bool(enabled)
        self._rate = int(rate)
        self._volume = max(0, min(100, int(volume)))
        self._voice_factory = voice_factory
        self._use_neural = bool(use_neural) and (voice_factory is None) and (edge_tts is not None)
        self._neural_cooldown_until = 0.0
        self._q: queue.Queue[tuple[str, float, threading.Event, str] | None] = queue.Queue()
        self._cancel_evt = threading.Event()
        self._stop_evt = threading.Event()
        self._ready_evt = threading.Event()
        self._available = False
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        return self._available

    def start(self) -> None:
        """Start the dedicated COM STA speech worker thread (idempotent)."""
        if not self.enabled:
            return
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_evt.clear()
            self._ready_evt.clear()
            self._thread = threading.Thread(target=self._worker, name="aero-tts", daemon=True)
            self._thread.start()
        self._ready_evt.wait(timeout=2.0)

    def _default_voice_factory(self) -> object:
        import win32com.client  # type: ignore

        voice = win32com.client.Dispatch("SAPI.SpVoice")
        voice.Rate = self._rate
        voice.Volume = self._volume
        return voice

    def _speak_neural_sync(self, text: str, *, timeout_s: float, lang: str = "auto") -> bool:
        """Synthesize Hindi/Hinglish/English via Edge Neural TTS and play via Win32 MCI with instant cancel."""
        if not self._use_neural or edge_tts is None:
            return False
        if time.monotonic() < self._neural_cooldown_until:
            return False
        voice_name = pick_neural_voice(text, lang)
        fd, mp3_path = tempfile.mkstemp(prefix="aero_tts_", suffix=".mp3")
        os.close(fd)
        alias = f"aero_tts_{threading.get_ident()}"
        opened = False
        try:
            async def _gen() -> None:
                comm = edge_tts.Communicate(text, voice_name, rate="+8%")
                await asyncio.wait_for(comm.save(mp3_path), timeout=min(5.0, float(timeout_s)))

            asyncio.run(_gen())
            if self._stop_evt.is_set() or self._cancel_evt.is_set():
                return False
            if not os.path.exists(mp3_path) or os.path.getsize(mp3_path) < 128:
                self._neural_cooldown_until = time.monotonic() + 120.0
                return False
            self._neural_cooldown_until = 0.0
            rc, _ = _mci(f'open "{mp3_path}" type mpegvideo alias {alias}')
            if rc != 0:
                return False
            opened = True
            _mci(f"setaudio {alias} volume to {self._volume * 10}")
            rc_p, _ = _mci(f"play {alias}")
            if rc_p != 0:
                return False
            deadline = time.monotonic() + max(1.0, float(timeout_s))
            while not self._stop_evt.is_set() and not self._cancel_evt.is_set():
                if time.monotonic() >= deadline:
                    break
                _, mode = _mci(f"status {alias} mode")
                if mode.lower() != "playing":
                    return True
                time.sleep(0.04)
            return True
        except Exception:
            if not (self._stop_evt.is_set() or self._cancel_evt.is_set()):
                self._neural_cooldown_until = time.monotonic() + 120.0
            return False
        finally:
            if opened:
                _mci(f"stop {alias}")
                _mci(f"close {alias}")
            try:
                if os.path.exists(mp3_path):
                    os.remove(mp3_path)
            except OSError:
                pass

    def _worker(self) -> None:
        pythoncom = None
        if self._voice_factory is None:
            try:
                import pythoncom as _pythoncom  # type: ignore

                pythoncom = _pythoncom
                pythoncom.CoInitialize()
            except Exception:
                pythoncom = None

        voice = None
        try:
            factory = self._voice_factory or self._default_voice_factory
            voice = factory()
        except Exception:
            voice = None
            if pythoncom is not None:
                try:
                    pythoncom.CoUninitialize()
                except Exception:
                    pass
                pythoncom = None

        # Decouple Edge Neural TTS from SAPI init: keep worker alive if either backend works.
        self._available = (voice is not None) or self._use_neural
        self._ready_evt.set()
        if not self._available:
            return

        try:
            while not self._stop_evt.is_set():
                try:
                    item = self._q.get(timeout=0.2)
                except queue.Empty:
                    if pythoncom is not None:
                        try:
                            pythoncom.PumpWaitingMessages()
                        except Exception:
                            pass
                    continue
                if item is None:
                    break
                text, timeout_s, done_evt, lang = item
                try:
                    self._cancel_evt.clear()
                    if text and self.enabled and not self._stop_evt.is_set():
                        if self._speak_neural_sync(text, timeout_s=timeout_s, lang=lang):
                            continue
                        if voice is None or _DEVANAGARI_RE.search(text):
                            # Local SAPI unavailable or lacks a hi-IN voice; avoid stalling.
                            continue
                        voice.Speak(text, _SVS_ASYNC | _SVS_PURGE)
                        deadline = time.monotonic() + max(0.5, float(timeout_s))
                        timed_out = False
                        while not self._stop_evt.is_set() and not self._cancel_evt.is_set():
                            if time.monotonic() >= deadline:
                                timed_out = True
                                break
                            if pythoncom is not None:
                                try:
                                    pythoncom.PumpWaitingMessages()
                                except Exception:
                                    pass
                            try:
                                if bool(voice.WaitUntilDone(40)):
                                    break
                            except Exception:
                                break
                        if timed_out or self._cancel_evt.is_set() or self._stop_evt.is_set():
                            try:
                                voice.Speak("", _SVS_PURGE)
                            except Exception:
                                pass
                except Exception:
                    pass
                finally:
                    done_evt.set()
        finally:
            if voice is not None:
                try:
                    voice.Speak("", _SVS_PURGE)
                except Exception:
                    pass
            if pythoncom is not None:
                try:
                    pythoncom.CoUninitialize()
                except Exception:
                    pass

    def say_sync(self, text: str, *, timeout_s: float = 10.0, clean: bool = True, lang: str = "auto") -> bool:
        """Speak text synchronously and return True if spoken without cancellation."""
        if not self.enabled or self._stop_evt.is_set():
            return False
        spoken = format_speech_text(text, max_chars=220) if clean else (text or "").strip()
        if not spoken:
            return False
        self.start()
        if not self._available:
            return False
        done_evt = threading.Event()
        self._cancel_evt.clear()
        self._q.put((spoken, timeout_s, done_evt, lang))
        done_evt.wait(timeout=max(1.0, float(timeout_s) + 1.0))
        return not self._cancel_evt.is_set()

    def cancel(self) -> None:
        """Interrupt active speech and clear any queued utterances."""
        self._cancel_evt.set()
        while True:
            try:
                item = self._q.get_nowait()
            except queue.Empty:
                break
            if item is not None:
                item[2].set()

    def stop(self) -> None:
        """Shut down the background SAPI STA thread cleanly."""
        self._stop_evt.set()
        self.cancel()
        self._q.put(None)
        th = self._thread
        if th is not None and th.is_alive() and threading.current_thread() is not th:
            th.join(timeout=1.0)
        self._thread = None
