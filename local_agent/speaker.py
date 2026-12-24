"""Offline Windows SAPI text-to-speech speaker with instant cancel."""

from __future__ import annotations

import asyncio
import ctypes
import inspect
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
    fn = ctypes.windll.winmm.mciSendStringW
    fn.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint, ctypes.c_void_p]
    fn.restype = ctypes.c_uint
    rc = int(fn(cmd, buf, 255, None))
    return rc, buf.value.strip()


def _mci_error_text(rc: int) -> str:
    """Return human-readable WinMM MCI error description for a non-zero return code."""
    if rc == 0:
        return ""
    try:
        buf = ctypes.create_unicode_buffer(256)
        fn = ctypes.windll.winmm.mciGetErrorStringW
        fn.argtypes = [ctypes.c_uint, ctypes.c_wchar_p, ctypes.c_uint]
        fn.restype = ctypes.c_int
        if fn(int(rc), buf, 255):
            return buf.value.strip()
    except Exception:
        pass
    return f"mci_err_{rc}"


def get_default_output_info() -> dict[str, object]:
    """Inspect active OS default audio output device read-only (no stream opened)."""
    try:
        import sounddevice as sd

        dev = sd.query_devices(kind="output")
        if not isinstance(dev, dict):
            return {"index": None, "name": "unknown", "host": "", "rate": 0, "channels": 0, "is_bluetooth_a2dp": False}
        idx = dev.get("index")
        if idx is None and sd.default.device and len(sd.default.device) > 1:
            idx = sd.default.device[1]
        name = str(dev.get("name") or "unknown").strip()
        host = ""
        try:
            host = str(sd.query_hostapis(dev["hostapi"]).get("name") or "")
        except Exception:
            host = ""
        low = name.lower()
        is_a2dp = "headphones" in low and not any(tok in low for tok in ("realtek", "speakers"))
        return {
            "index": int(idx) if idx is not None else None,
            "name": name,
            "host": host,
            "rate": int(dev.get("default_samplerate") or 0),
            "channels": int(dev.get("max_output_channels") or 0),
            "is_bluetooth_a2dp": is_a2dp,
        }
    except Exception as exc:
        return {"index": None, "name": f"unavailable ({type(exc).__name__})", "host": "", "rate": 0, "channels": 0, "is_bluetooth_a2dp": False}


def _extract_bt_device_name(label: str) -> str:
    raw = re.sub(r"\(\s*saved mic[^)]*\)", "", str(label or ""), flags=re.I)
    m = re.search(r"\(([^()]{3,})\)", raw)
    return " ".join((m.group(1) if m else "").lower().split())


def is_bt_hfp_output_conflict(input_label: str, output_label: str) -> bool:
    """True when active input is a BT Headset/HFP mic and output is A2DP Headphones on the same device."""
    in_raw = re.sub(r"\(\s*saved mic[^)]*\)", "", str(input_label or ""), flags=re.I).lower()
    out_raw = str(output_label or "").lower()
    if not any(tok in in_raw for tok in ("headset", "hands-free", "hfp")):
        return False
    if "headphones" not in out_raw:
        return False
    in_dev = _extract_bt_device_name(input_label)
    out_dev = _extract_bt_device_name(output_label)
    return bool(in_dev and out_dev and (in_dev == out_dev or in_dev in out_dev or out_dev in in_dev))


_ABBREV_RE = re.compile(r"(?:\b(?:mr|mrs|ms|dr|prof|sr|jr|st|vs|etc|e\.g|i\.e|no))\.$", re.I)


def split_speech_sentences(text: str, *, max_chunk_chars: int = 140) -> list[str]:
    """Split a reply into natural speakable chunks without breaking abbreviations or decimals."""
    raw = _WS_RE.sub(" ", (text or "").replace("\r", "\n")).strip()
    if not raw:
        return []
    cap = max(40, int(max_chunk_chars))
    parts: list[str] = []
    for block in re.split(r"\n+", raw):
        blk = block.strip()
        if not blk:
            continue
        # Split on sentence-ending punctuation followed by whitespace (supports Devanagari danda '।').
        tokens = re.split(r"(?<=[.!?।;])\s+", blk)
        buf = ""
        for tok in tokens:
            t = tok.strip()
            if not t:
                continue
            if not buf:
                buf = t
                continue
            if _ABBREV_RE.search(buf) or (len(t) < 18 and len(buf) + 1 + len(t) <= cap):
                buf = f"{buf} {t}"
            else:
                parts.append(buf)
                buf = t
        if buf:
            parts.append(buf)

    # Merge ultra-short leading/trailing fragments and word-wrap oversized clauses.
    chunks: list[str] = []
    for p in parts:
        if len(p) <= cap:
            if chunks and len(p) < 18 and len(chunks[-1]) + 1 + len(p) <= cap:
                chunks[-1] = f"{chunks[-1]} {p}"
            else:
                chunks.append(p)
            continue
        rem = p
        while len(rem) > cap:
            cut = rem[:cap].rsplit(" ", 1)[0].strip()
            if not cut:
                cut = rem[:cap].strip()
            chunks.append(cut)
            rem = rem[len(cut) :].strip()
        if rem:
            chunks.append(rem)
    return [c for c in chunks if c]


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


def _env_truthy(name: str) -> bool:
    return str(os.environ.get(name, "") or "").strip().lower() in {"1", "true", "yes", "on"}


def _neural_tts_allowed(*, local_only: bool = False) -> bool:
    """True unless local-only mode or missing required cloud TTS consent disables edge_tts."""
    if local_only or _env_truthy("AERO_TTS_LOCAL_ONLY"):
        return False
    if _env_truthy("AERO_TTS_REQUIRE_CONSENT"):
        try:
            from . import cloud_consent

            return bool(
                cloud_consent.consent_status("tts").get("granted")
                or cloud_consent.consent_status("edge_tts").get("granted")
            )
        except Exception:
            return False
    return True


def select_preferred_sapi_voice(voice: object) -> str:
    """Prefer Windows OneCore/SAPI en-IN voices (Heera/Ravi) before US David/Zira.

    Returns the selected voice description/name, or '' if unchanged/unavailable.
    """
    if voice is None:
        return ""
    try:
        tokens = voice.GetVoices()  # type: ignore[attr-defined]
        count = int(tokens.Count)
    except Exception:
        return ""
    ranked: list[tuple[int, object, str]] = []
    for i in range(count):
        try:
            tok = tokens.Item(i)
            desc = str(tok.GetDescription() or "").strip()
        except Exception:
            continue
        low = desc.lower()
        score = 0
        if "heera" in low:
            score = 100
        elif "ravi" in low:
            score = 95
        elif "india" in low or "en-in" in low or "hi-in" in low:
            score = 80
        elif "english" in low:
            score = 20
        if score > 0:
            ranked.append((score, tok, desc))
    if not ranked:
        return ""
    ranked.sort(key=lambda item: -item[0])
    best_score, best_tok, best_desc = ranked[0]
    if best_score < 80:
        return ""
    try:
        voice.Voice = best_tok  # type: ignore[attr-defined]
        return best_desc
    except Exception:
        return ""


class Speaker:
    """Thread-safe offline Windows SAPI.SpVoice wrapper with opt-in Edge Neural TTS."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        rate: int = 1,
        volume: int = 100,
        voice_factory: Callable[[], object] | None = None,
        use_neural: bool = True,
        local_only: bool = False,
    ) -> None:
        self.enabled = bool(enabled)
        self._rate = int(rate)
        self._volume = max(0, min(100, int(volume)))
        self._voice_factory = voice_factory
        self._local_only = bool(local_only) or _env_truthy("AERO_TTS_LOCAL_ONLY")
        self._use_neural = bool(use_neural) and (voice_factory is None) and (edge_tts is not None) and _neural_tts_allowed(local_only=self._local_only)
        self._neural_cooldown_until = 0.0
        self.last_error: str = ""
        self.last_backend: str = ""
        self.last_voice: str = ""
        self.cloud_egress_used: bool = False
        self.dropped_offline_devanagari: bool = False
        self._q: queue.Queue[tuple[str, float, threading.Event, str, int, threading.Event] | None] = queue.Queue()
        self._cancel_evt = threading.Event()
        self._gen_lock = threading.Lock()
        self._utterance_gen = 0
        self._stop_evt = threading.Event()
        self._ready_evt = threading.Event()
        self._available = False
        self._speaking = False
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._async_loop: asyncio.AbstractEventLoop | None = None
        self._async_thread: threading.Thread | None = None
        self._async_lock = threading.Lock()

    def _ensure_async_loop(self) -> asyncio.AbstractEventLoop:
        """Return a reusable dedicated asyncio event loop for Edge Neural TTS (avoids asyncio.run per chunk)."""
        with self._async_lock:
            if self._async_loop is not None and not self._async_loop.is_closed() and self._async_thread is not None and self._async_thread.is_alive():
                return self._async_loop
            ready = threading.Event()
            holder: dict[str, asyncio.AbstractEventLoop] = {}

            def _loop_main() -> None:
                lp = asyncio.new_event_loop()
                asyncio.set_event_loop(lp)
                holder["loop"] = lp
                ready.set()
                try:
                    lp.run_forever()
                finally:
                    try:
                        pending = asyncio.all_tasks(lp)
                        for task in pending:
                            task.cancel()
                        if pending:
                            lp.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                    except Exception:
                        pass
                    lp.close()

            th = threading.Thread(target=_loop_main, name="aero-tts-loop", daemon=True)
            th.start()
            ready.wait(timeout=2.0)
            self._async_thread = th
            self._async_loop = holder["loop"]
            return self._async_loop

    @property
    def is_speaking(self) -> bool:
        return self._speaking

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
        picked = select_preferred_sapi_voice(voice)
        if picked:
            self.last_voice = picked
        return voice

    def _begin_utterance(self) -> tuple[int, threading.Event]:
        """Allocate a fresh generation + cancel event so prior cancel() calls cannot be erased."""
        with self._gen_lock:
            self._utterance_gen += 1
            gen = self._utterance_gen
            evt = threading.Event()
            self._cancel_evt = evt
            return gen, evt

    def _is_cancelled(self, gen: int | None = None, evt: threading.Event | None = None) -> bool:
        if self._stop_evt.is_set():
            return True
        if evt is not None and evt.is_set():
            return True
        if gen is not None:
            with self._gen_lock:
                if gen != self._utterance_gen:
                    return True
        elif self._cancel_evt.is_set():
            return True
        return False

    def _synth_neural_mp3(
        self,
        text: str,
        *,
        timeout_s: float,
        lang: str = "auto",
        cancel_evt: threading.Event | None = None,
    ) -> str | None:
        """Synthesize text via Edge Neural TTS to a temp MP3 file; return path or None."""
        if not self._use_neural or not _neural_tts_allowed(local_only=self._local_only) or edge_tts is None:
            return None
        if time.monotonic() < self._neural_cooldown_until:
            self.last_error = "edge_tts_cooldown"
            return None
        if self._is_cancelled(evt=cancel_evt):
            return None
        voice_name = pick_neural_voice(text, lang)
        self.cloud_egress_used = True
        self.last_backend = "edge_tts_cloud"
        self.last_voice = voice_name
        fd, mp3_path = tempfile.mkstemp(prefix="aero_tts_", suffix=".mp3")
        os.close(fd)
        try:
            async def _gen() -> None:
                comm = edge_tts.Communicate(text, voice_name, rate="+8%")
                await asyncio.wait_for(comm.save(mp3_path), timeout=min(5.0, float(timeout_s)))

            loop = self._ensure_async_loop()
            fut = asyncio.run_coroutine_threadsafe(_gen(), loop)
            fut.result(timeout=min(6.0, float(timeout_s) + 1.0))
            if self._is_cancelled(evt=cancel_evt):
                try:
                    os.remove(mp3_path)
                except OSError:
                    pass
                return None
            if not os.path.exists(mp3_path) or os.path.getsize(mp3_path) < 128:
                self._neural_cooldown_until = time.monotonic() + 25.0
                self.last_error = f"edge_tts_empty_mp3 ({voice_name})"
                try:
                    os.remove(mp3_path)
                except OSError:
                    pass
                return None
            self._neural_cooldown_until = 0.0
            return mp3_path
        except Exception as exc:
            if not self._is_cancelled(evt=cancel_evt):
                self._neural_cooldown_until = time.monotonic() + 25.0
                self.last_error = f"edge_tts_{type(exc).__name__} ({voice_name})"
            try:
                if os.path.exists(mp3_path):
                    os.remove(mp3_path)
            except OSError:
                pass
            return None

    def _play_mp3_sync(
        self,
        mp3_path: str,
        *,
        timeout_s: float,
        on_start: Callable[[], None] | None = None,
        cancel_evt: threading.Event | None = None,
    ) -> bool:
        """Play an MP3 file via Win32 MCI with 40ms cancel polling and guaranteed cleanup."""
        alias = f"aero_tts_{threading.get_ident()}"
        opened = False
        try:
            if self._is_cancelled(evt=cancel_evt):
                return False
            rc, _ = _mci(f'open "{mp3_path}" type mpegvideo alias {alias}')
            if rc != 0:
                self.last_error = f"mci_open_rc={rc} ({_mci_error_text(rc)})"
                return False
            opened = True
            _mci(f"setaudio {alias} volume to {self._volume * 10}")
            rc_p, _ = _mci(f"play {alias}")
            if rc_p != 0:
                self.last_error = f"mci_play_rc={rc_p} ({_mci_error_text(rc_p)})"
                return False
            self.last_error = ""
            self._speaking = True
            if on_start is not None:
                try:
                    on_start()
                except Exception:
                    pass
            deadline = time.monotonic() + max(1.0, float(timeout_s))
            while not self._is_cancelled(evt=cancel_evt):
                if time.monotonic() >= deadline:
                    break
                _, mode = _mci(f"status {alias} mode")
                if mode.lower() != "playing":
                    return True
                time.sleep(0.04)
            return not self._is_cancelled(evt=cancel_evt)
        except Exception as exc:
            self.last_error = f"mci_exc_{type(exc).__name__}"
            return False
        finally:
            self._speaking = False
            if opened:
                _mci(f"stop {alias}")
                _mci(f"close {alias}")
            try:
                if os.path.exists(mp3_path):
                    os.remove(mp3_path)
            except OSError:
                pass

    @staticmethod
    def _accepts_kwarg(fn: object, name: str) -> bool:
        target = getattr(fn, "side_effect", None)
        cand = target if callable(target) else fn
        try:
            params = inspect.signature(cand).parameters  # type: ignore[arg-type]
        except Exception:
            return False
        return name in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    def _call_synth_neural(
        self,
        text: str,
        *,
        timeout_s: float,
        lang: str = "auto",
        cancel_evt: threading.Event | None = None,
    ) -> str | None:
        kw: dict[str, object] = {"timeout_s": timeout_s, "lang": lang}
        if cancel_evt is not None and self._accepts_kwarg(self._synth_neural_mp3, "cancel_evt"):
            kw["cancel_evt"] = cancel_evt
        return self._synth_neural_mp3(text, **kw)  # type: ignore[arg-type]

    def _call_play_mp3(
        self,
        mp3_path: str,
        *,
        timeout_s: float,
        on_start: Callable[[], None] | None = None,
        cancel_evt: threading.Event | None = None,
    ) -> bool:
        kw: dict[str, object] = {"timeout_s": timeout_s}
        if on_start is not None:
            kw["on_start"] = on_start
        if cancel_evt is not None and self._accepts_kwarg(self._play_mp3_sync, "cancel_evt"):
            kw["cancel_evt"] = cancel_evt
        return self._play_mp3_sync(mp3_path, **kw)  # type: ignore[arg-type]

    def _speak_neural_sync(
        self,
        text: str,
        *,
        timeout_s: float,
        lang: str = "auto",
        cancel_evt: threading.Event | None = None,
    ) -> bool:
        """Synthesize Hindi/Hinglish/English via Edge Neural TTS and play via Win32 MCI with instant cancel."""
        mp3_path = self._call_synth_neural(text, timeout_s=timeout_s, lang=lang, cancel_evt=cancel_evt)
        if not mp3_path:
            return False
        return self._call_play_mp3(mp3_path, timeout_s=timeout_s, cancel_evt=cancel_evt)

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
                text, timeout_s, done_evt, lang, gen, cancel_evt = item
                try:
                    if text and self.enabled and not self._is_cancelled(gen=gen, evt=cancel_evt):
                        self.dropped_offline_devanagari = False
                        if self._speak_neural_sync(text, timeout_s=timeout_s, lang=lang, cancel_evt=cancel_evt):
                            self.last_backend = "edge_tts_cloud"
                            continue
                        if voice is None or _DEVANAGARI_RE.search(text) or self._is_cancelled(gen=gen, evt=cancel_evt):
                            # Local SAPI unavailable, lacks a hi-IN voice, or cancelled; emit warning + status flag.
                            if not self._is_cancelled(gen=gen, evt=cancel_evt):
                                if _DEVANAGARI_RE.search(text):
                                    self.dropped_offline_devanagari = True
                                    self.last_backend = "dropped_offline_hi"
                                    self.last_error = f"{self.last_error}; no_local_hi_voice" if self.last_error else "no_local_hi_voice"
                                    print("[TTS warn] Offline Hindi/Devanagari reply cannot be spoken without a local hi-IN voice (text shown only).", flush=True)
                                elif not self.last_error:
                                    self.last_error = "sapi_unavailable_or_no_hi_voice"
                            continue
                        self.last_backend = "sapi_local"
                        self.cloud_egress_used = False
                        self.last_error = ""
                        voice.Speak(text, _SVS_ASYNC | _SVS_PURGE)
                        self._speaking = True
                        deadline = time.monotonic() + max(0.5, float(timeout_s))
                        timed_out = False
                        while not self._is_cancelled(gen=gen, evt=cancel_evt):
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
                        self._speaking = False
                        if timed_out or self._is_cancelled(gen=gen, evt=cancel_evt):
                            try:
                                voice.Speak("", _SVS_PURGE)
                            except Exception:
                                pass
                except Exception as exc:
                    self.last_error = f"sapi_exc_{type(exc).__name__}"
                finally:
                    self._speaking = False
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
        gen, cancel_evt = self._begin_utterance()
        self._q.put((spoken, timeout_s, done_evt, lang, gen, cancel_evt))
        done_evt.wait(timeout=max(1.0, float(timeout_s) + 1.0))
        return not self._is_cancelled(gen=gen, evt=cancel_evt)

    def _call_say_sync(self, text: str, *, timeout_s: float, lang: str = "auto") -> bool:
        kw: dict[str, object] = {"timeout_s": timeout_s, "clean": False}
        if "lang" in inspect.signature(self.say_sync).parameters:
            kw["lang"] = lang
        return self.say_sync(text, **kw)  # type: ignore[arg-type]

    def say_streaming(
        self,
        text: str,
        *,
        timeout_s: float = 15.0,
        clean: bool = True,
        lang: str = "auto",
        on_first_audio: Callable[[], None] | None = None,
    ) -> bool:
        """Stream multi-sentence replies with 1-chunk Edge Neural prefetch and instant cancel."""
        if not self.enabled or self._stop_evt.is_set():
            return False
        spoken = format_speech_text(text, max_chars=360) if clean else (text or "").strip()
        if not spoken:
            return False
        chunks = split_speech_sentences(spoken, max_chunk_chars=140)
        if not chunks:
            return False
        first_fired = {"done": False}

        def _fire_first() -> None:
            if not first_fired["done"]:
                first_fired["done"] = True
                if on_first_audio is not None:
                    try:
                        on_first_audio()
                    except Exception:
                        pass

        # Fast path for single short sentence (zero prefetch thread overhead).
        if len(chunks) == 1:
            if self._use_neural and time.monotonic() >= self._neural_cooldown_until:
                gen, cancel_evt = self._begin_utterance()
                mp3 = self._call_synth_neural(chunks[0], timeout_s=min(8.0, float(timeout_s)), lang=lang, cancel_evt=cancel_evt)
                if mp3:
                    if self._call_play_mp3(mp3, timeout_s=timeout_s, on_start=_fire_first, cancel_evt=cancel_evt):
                        return True
                    if self._is_cancelled(gen=gen, evt=cancel_evt):
                        return False
                    # Neural playback failed (e.g., MCI error) — fall through to SAPI if not Devanagari.
                if self._is_cancelled(gen=gen, evt=cancel_evt):
                    return False
            _fire_first()
            return self._call_say_sync(chunks[0], timeout_s=timeout_s, lang=lang)

        # Pipelined multi-sentence Edge Neural synthesis (bounded to 1 prefetched MP3 chunk).
        if self._use_neural and time.monotonic() >= self._neural_cooldown_until:
            gen, cancel_evt = self._begin_utterance()
            pref_q: queue.Queue[tuple[str, str | None] | None] = queue.Queue(maxsize=1)

            def _prefetch() -> None:
                try:
                    for ch in chunks:
                        if self._is_cancelled(gen=gen, evt=cancel_evt):
                            break
                        mp3_p = self._call_synth_neural(ch, timeout_s=min(8.0, float(timeout_s)), lang=lang, cancel_evt=cancel_evt)
                        while not self._is_cancelled(gen=gen, evt=cancel_evt):
                            try:
                                pref_q.put((ch, mp3_p), timeout=0.05)
                                break
                            except queue.Full:
                                continue
                        else:
                            if mp3_p and os.path.exists(mp3_p):
                                try:
                                    os.remove(mp3_p)
                                except OSError:
                                    pass
                            break
                finally:
                    while True:
                        try:
                            pref_q.put(None, timeout=0.05)
                            break
                        except queue.Full:
                            if self._is_cancelled(gen=gen, evt=cancel_evt):
                                break

            th = threading.Thread(target=_prefetch, name="aero-tts-prefetch", daemon=True)
            th.start()
            all_ok = True
            try:
                while not self._is_cancelled(gen=gen, evt=cancel_evt):
                    try:
                        item = pref_q.get(timeout=min(8.0, max(1.0, float(timeout_s))))
                    except queue.Empty:
                        all_ok = False
                        break
                    if item is None:
                        break
                    ch_txt, mp3_p = item
                    if mp3_p:
                        played = self._call_play_mp3(mp3_p, timeout_s=timeout_s, on_start=_fire_first, cancel_evt=cancel_evt)
                        if not played:
                            all_ok = False
                            break
                    else:
                        _fire_first()
                        if not self._call_say_sync(ch_txt, timeout_s=timeout_s, lang=lang):
                            all_ok = False
                            break
            finally:
                for _attempt in range(2):
                    while True:
                        try:
                            leftover = pref_q.get_nowait()
                        except queue.Empty:
                            break
                        if leftover is not None and leftover[1] and os.path.exists(leftover[1]):
                            try:
                                os.remove(leftover[1])
                            except OSError:
                                pass
                    if _attempt == 0:
                        th.join(timeout=0.5)
            return all_ok and not self._is_cancelled(gen=gen, evt=cancel_evt)

        # Offline SAPI fallback: stream chunk-by-chunk with instant cancel between/during sentences.
        gen, cancel_evt = self._begin_utterance()
        for ch in chunks:
            if self._is_cancelled(gen=gen, evt=cancel_evt):
                return False
            _fire_first()
            if not self._call_say_sync(ch, timeout_s=timeout_s, lang=lang):
                return False
        return True

    def cancel(self) -> None:
        """Interrupt active speech and clear any queued utterances."""
        with self._gen_lock:
            self._utterance_gen += 1
            self._cancel_evt.set()
        while True:
            try:
                item = self._q.get_nowait()
            except queue.Empty:
                break
            if item is not None:
                item[5].set()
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
        with self._async_lock:
            lp = self._async_loop
            ath = self._async_thread
            self._async_loop = None
            self._async_thread = None
        if lp is not None and not lp.is_closed():
            try:
                lp.call_soon_threadsafe(lp.stop)
            except RuntimeError:
                pass
        if ath is not None and ath.is_alive() and threading.current_thread() is not ath:
            ath.join(timeout=1.0)
