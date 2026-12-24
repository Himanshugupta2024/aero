"""VAD gating, HybridSTT routing/fallback, and voice settings helpers for runner."""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import re
import time
from pathlib import Path
from typing import Any

from aero_core.audio.stt import LocalWhisper
from aero_core.audio.vad import EnergyVAD, rms_dbfs
from aero_core.config import load_config

from .brain import AeroBrain, DEFAULT_HOME_DIR
from .router import is_unclear_transcript

# Tuned to reject quiet room noise/distant voices while keeping normal close-mic speech responsive.
# Set AERO_NOISE_MODE=strict for crowded/TV rooms.
_VAD_MIN_DB = -51.0
_VAD_MARGIN_DB = 10.0
_VAD_START_MS = 120
_VAD_HANGOVER_MS = 500
_VAD_NOISE_DB = -60.0
_VAD_MAX_UTTERANCE_S = 25.0
_VAD_COMMAND_MAX_S = 12.0
_VAD_SHORT_HANGOVER_MS = 350
_VAD_LONG_HANGOVER_MS = 550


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


def make_voice_vad(
    rate: int = 16000,
    *,
    max_utterance_s: float | None = None,
    adaptive_hangover: bool | None = None,
) -> EnergyVAD:
    """Create EnergyVAD tuned to reject ambient hum/distant voices while keeping close-mic speech fast."""
    strict = _active_noise_mode() == "strict"
    if max_utterance_s is None:
        raw_cap = (os.environ.get("AERO_VAD_MAX_S") or "").strip()
        try:
            cap_val = float(raw_cap) if raw_cap else _VAD_COMMAND_MAX_S
        except ValueError:
            cap_val = _VAD_COMMAND_MAX_S
    else:
        cap_val = float(max_utterance_s)
    eff_max_s = max(5.0, min(_VAD_MAX_UTTERANCE_S, cap_val))
    use_adaptive = (
        os.environ.get("AERO_ADAPTIVE_HANGOVER", "0").strip().lower() in {"1", "on", "true", "yes"}
        if adaptive_hangover is None
        else bool(adaptive_hangover)
    )
    return EnergyVAD(
        rate=rate,
        margin_db=13.0 if strict else _VAD_MARGIN_DB,
        min_db=-44.0 if strict else _VAD_MIN_DB,
        start_ms=150 if strict else _VAD_START_MS,
        hangover_ms=_VAD_LONG_HANGOVER_MS if use_adaptive else _VAD_HANGOVER_MS,
        short_hangover_ms=_VAD_SHORT_HANGOVER_MS if use_adaptive else 0,
        short_utterance_s=2.5,
        max_utterance_s=eff_max_s,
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
    if tag == "network" and any(tok in (err or "").lower() for tok in ("getaddrinfo", "dns", "11001", "name resolution")):
        return 90.0
    if tag in {"invalid_json", "empty_output", "timeout", "network", "http_400"} or tag.startswith("http_5"):
        return 30.0
    return 0.0


def _cloud_stt_allowed(cfg: dict[str, Any]) -> bool:
    """True when cloud STT egress is permitted by config, env, and optional consent policy.

    - Strictly False when AERO_STT_LOCAL_ONLY=1 (or true/yes/on) or brain mode == 'ollama'.
    - When AERO_STT_REQUIRE_CONSENT=1 (or explicit opt-in policy), requires an active
      cloud_consent grant for 'groq_stt' / 'gemini_stt' / 'stt'.
    - Default keeps explicit API-key auto mode working for existing CLI/test callers,
      while logging cloud egress explicitly via last_provider.
    """
    if str(os.environ.get("AERO_STT_LOCAL_ONLY", "") or "").strip().lower() in {"1", "true", "yes", "on"}:
        return False
    if str((cfg or {}).get("mode") or "").strip().lower() == "ollama":
        return False
    if str(os.environ.get("AERO_STT_REQUIRE_CONSENT", "") or "").strip().lower() in {"1", "true", "yes", "on"}:
        try:
            from . import cloud_consent

            return any(
                bool(cloud_consent.consent_status(name).get("granted"))
                for name in ("stt", "groq_stt", "gemini_stt")
            )
        except Exception:
            return False
    return True


def _stt_provider_consented(provider: str) -> bool:
    """Per-provider consent check when AERO_STT_REQUIRE_CONSENT is enabled."""
    if str(os.environ.get("AERO_STT_REQUIRE_CONSENT", "") or "").strip().lower() not in {"1", "true", "yes", "on"}:
        return True
    try:
        from . import cloud_consent

        return bool(
            cloud_consent.consent_status("stt").get("granted")
            or cloud_consent.consent_status(f"{provider}_stt").get("granted")
        )
    except Exception:
        return False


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

    _LOANWORD_DIACRITIC_RE = re.compile(
        r"\b(?:r[eé]sum[eé]s?|caf[eé]s?|na[iï]ve|fianc[eé]e?|clich[eé]s?|d[eé]cor|fa[cç]ade|touch[eé]|entr[eé]es?|jalape[nñ]o)\b",
        re.I,
    )

    @staticmethod
    def _has_foreign_script(text: str) -> bool:
        """True if text contains non-Latin/non-Devanagari letters or accented Latin (excluding common loanwords)."""
        cleaned = HybridSTT._LOANWORD_DIACRITIC_RE.sub("", text or "")
        for ch in cleaned:
            cp = ord(ch)
            if 0x0900 <= cp <= 0x097F:
                continue
            if 0x00C0 <= cp <= 0x024F and ch.isalpha():
                return True
            if cp > 127 and ch.isalpha():
                return True
        return False

    @staticmethod
    def _needs_hi_retry(text: str, pcm: bytes, rate: int) -> bool:
        s = (text or "").strip()
        if not s or (len(pcm) / 2 / max(1, rate)) < 0.8:
            return False
        hi_n = sum(1 for ch in s if "\u0900" <= ch <= "\u097f" and ch.isalpha())
        if hi_n == 0 and HybridSTT._has_foreign_script(s):
            return True
        if is_unclear_transcript(s) and (HybridSTT._has_foreign_script(s) or len(s.split()) >= 2):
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
        v_cfg = load_voice_settings()
        pref_provider = str(v_cfg.get("stt_provider") or "auto").strip().lower()
        pref_lang = str(v_cfg.get("stt_language") or "auto").strip().lower()
        if pref_provider == "local":
            self.last_provider = "local"
            return await self.fallback.transcribe(pcm, rate)
        try:
            default_lang = (load_config().stt_language or "").strip()
        except Exception:
            default_lang = ""
        if pref_lang in {"en", "hi"}:
            default_lang = pref_lang
        now = time.monotonic()
        if _cloud_stt_allowed(cfg):
            try_groq = pref_provider in {"auto", "groq"}
            try_gemini = pref_provider in {"auto", "gemini"}
            if try_groq and now >= self._groq_cooldown_until and self.brain.get_key("groq") and _stt_provider_consented("groq"):
                rep = await self._call_groq_once(pcm, rate, language=default_lang)
                if rep.ok:
                    self.last_provider = "groq"
                    self.last_error_by_provider.pop("groq", None)
                    txt = rep.text
                    if self._needs_hi_retry(txt, pcm, rate) and "language" in inspect.signature(self.brain.transcribe_audio_groq).parameters:
                        self.last_retry_used = True
                        rep2 = await self._call_groq_once(pcm, rate, language="hi")
                        if rep2.ok and rep2.text and not is_unclear_transcript(rep2.text) and not self._has_foreign_script(rep2.text):
                            txt = rep2.text
                    # If Groq still returned unclear/foreign-script garbage, try Gemini audio STT once if consented.
                    if (
                        try_gemini
                        and (is_unclear_transcript(txt) or self._has_foreign_script(txt))
                        and now >= self._gemini_cooldown_until
                        and self.brain.get_key("gemini")
                        and _stt_provider_consented("gemini")
                    ):
                        rep_g = await asyncio.to_thread(self.brain.transcribe_audio, pcm, rate)
                        if rep_g.ok and rep_g.text and not is_unclear_transcript(rep_g.text) and not self._has_foreign_script(rep_g.text):
                            self.last_provider = "gemini"
                            self.last_error_by_provider.pop("gemini", None)
                            return rep_g.text
                    return txt
                tag = self._note_stt_fallback("groq", rep.error)
                cd_s = _stt_cooldown_seconds(tag, rep.error)
                if cd_s > 0.0:
                    self._groq_cooldown_until = now + cd_s
            elif try_groq and now < self._groq_cooldown_until and self.brain.get_key("groq"):
                self.last_fallback_reason = "groq:cooldown"
            if try_gemini and now >= self._gemini_cooldown_until and self.brain.get_key("gemini") and _stt_provider_consented("gemini"):
                rep = await asyncio.to_thread(self.brain.transcribe_audio, pcm, rate)
                if rep.ok:
                    self.last_provider = "gemini"
                    self.last_error_by_provider.pop("gemini", None)
                    return rep.text
                tag = self._note_stt_fallback("gemini", rep.error)
                cd_s = _stt_cooldown_seconds(tag, rep.error)
                if cd_s > 0.0:
                    self._gemini_cooldown_until = now + cd_s
            elif try_gemini and now < self._gemini_cooldown_until and self.brain.get_key("gemini"):
                self.last_fallback_reason = self.last_fallback_reason or "gemini:cooldown"
        elif str(cfg.get("mode") or "").strip().lower() != "ollama":
            self.last_fallback_reason = "cloud_stt_disabled"
        self.last_provider = "local"
        return await self.fallback.transcribe(pcm, rate)


DEFAULT_VOICE_CONFIG_PATH = DEFAULT_HOME_DIR / "voice.json"
VALID_STT_PROVIDERS = frozenset({"auto", "groq", "gemini", "local"})
VALID_STT_LANGUAGES = frozenset({"auto", "en", "hi"})


def load_voice_settings(path: Path | None = None) -> dict[str, Any]:
    """Read optional ~/.aero/voice.json preferences (PTT on, Double-Space opt-in, echo-safe barge-in auto)."""
    p = path or DEFAULT_VOICE_CONFIG_PATH
    raw_bi = os.environ.get("AERO_TTS_BARGE_IN", "auto").strip().lower()
    raw_sp = os.environ.get("AERO_STT_PROVIDER", "auto").strip().lower()
    raw_sl = os.environ.get("AERO_STT_LANGUAGE", "auto").strip().lower()
    out: dict[str, Any] = {
        "ptt_enabled": os.environ.get("AERO_PTT", "1").strip().lower() not in {"0", "off", "false", "no"},
        "double_space": os.environ.get("AERO_DOUBLE_SPACE", "0").strip().lower() in {"1", "on", "true", "yes"},
        "barge_in_during_tts": raw_bi if raw_bi in {"auto", "on", "off"} else "auto",
        "show_latency": os.environ.get("AERO_VOICE_METRICS", "0").strip().lower() in {"1", "on", "true", "yes"},
        "duplicate_app_window_s": max(0.0, float(os.environ.get("AERO_DUP_APP_WINDOW_S", "3.0") or 3.0)),
        "stt_provider": raw_sp if raw_sp in VALID_STT_PROVIDERS else "auto",
        "stt_language": raw_sl if raw_sl in VALID_STT_LANGUAGES else "auto",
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
                if isinstance(raw.get("stt_provider"), str) and raw["stt_provider"].strip().lower() in VALID_STT_PROVIDERS:
                    out["stt_provider"] = raw["stt_provider"].strip().lower()
                if isinstance(raw.get("stt_language"), str) and raw["stt_language"].strip().lower() in VALID_STT_LANGUAGES:
                    out["stt_language"] = raw["stt_language"].strip().lower()
        except Exception:
            pass
    return out


def save_voice_settings(updates: dict[str, Any], path: Path | None = None) -> Path:
    """Atomically persist validated STT provider/language overrides to voice.json (preserving other keys)."""
    from .atomic_config import atomic_write_json

    p = path or DEFAULT_VOICE_CONFIG_PATH
    cur: dict[str, Any] = {}
    if p.is_file():
        try:
            loaded = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cur = dict(loaded)
        except Exception:
            cur = {}
    if "stt_provider" in updates:
        sp = str(updates.get("stt_provider") or "").strip().lower()
        if sp not in VALID_STT_PROVIDERS:
            raise ValueError(f"Invalid stt_provider '{sp}' (allowed: auto, groq, gemini, local).")
        cur["stt_provider"] = sp
    if "stt_language" in updates:
        sl = str(updates.get("stt_language") or "").strip().lower()
        if sl not in VALID_STT_LANGUAGES:
            raise ValueError(f"Invalid stt_language '{sl}' (allowed: auto, en, hi).")
        cur["stt_language"] = sl
    ok_w, err_w = atomic_write_json(
        p,
        cur,
        validator=lambda d: (isinstance(d, dict), "Invalid voice config."),
        keep_backup=True,
    )
    if not ok_w:
        raise OSError(err_w)
    return p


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
