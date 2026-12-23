"""Phase 9 WakeWordEngine abstraction, state machine, refractory gate, and Sherpa-ONNX adapter.

- Keeps standby wake detection strictly local and independent from Whisper STT.
- Lazy-imports `sherpa_onnx` only when SherpaOnnxWakeEngine is started without a mock factory.
- Feature flag: AERO_WAKE_ENGINE=legacy (default rollback) | sherpa.
- Never silently switches back to slow full-Whisper standby if the wake engine fails to initialize.
"""

from __future__ import annotations

import array
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable

from .audio_pipeline import AudioChunk, PreRollRingBuffer

def _resolve_home_dir() -> Path:
    raw = (os.environ.get("AERO_HOME") or "").strip()
    return Path(raw) if raw else (Path.home() / ".aero")


DEFAULT_HOME_DIR = _resolve_home_dir()


class WakeState(str, Enum):
    STANDBY = "STANDBY"
    WAKE_CANDIDATE = "WAKE_CANDIDATE"
    AWAKE = "AWAKE"
    COMMAND_LISTENING = "COMMAND_LISTENING"
    TRANSCRIBING = "TRANSCRIBING"
    THINKING = "THINKING"
    ACTING = "ACTING"
    PAUSED = "PAUSED"
    MIC_UNAVAILABLE = "MIC_UNAVAILABLE"
    ERROR = "ERROR"


# Exact SentencePiece BPE tokens verified against sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01/bpe.model.
# Keeping pre-encoded tokens removes any runtime dependency on `sentencepiece` or `pypinyin`.
DEFAULT_SHERPA_KEYWORDS: tuple[str, ...] = (
    "\u2581HE Y \u2581A ER O @HEY_AERO",
    "\u2581HE Y \u2581A R ROW @HEY_ARROW",
    "\u2581HE Y \u2581E RO @HEY_ERO",
    "\u2581HE Y \u2581A IR O @HEY_AIRO",
    "\u2581HE Y \u2581A IR \u2581OH @HEY_AIR_OH",
)

DEFAULT_SHERPA_MODEL_DIR = DEFAULT_HOME_DIR / "wake" / "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"


def resolve_wake_engine_mode() -> str:
    """Return configured wake engine mode ('legacy' default | 'sherpa')."""
    raw = (os.environ.get("AERO_WAKE_ENGINE") or "legacy").strip().lower()
    if raw in {"sherpa", "sherpa-onnx", "sherpa_onnx", "kws"}:
        return "sherpa"
    return "legacy"


def write_default_aero_keywords(out_path: Path) -> Path:
    """Write verified 'Hey Aero' BPE keywords file for sherpa-onnx GigaSpeech 3.3M KWS."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(DEFAULT_SHERPA_KEYWORDS) + "\n", encoding="utf-8")
    return out_path


@dataclass(slots=True, frozen=True)
class WakeEvent:
    phrase: str
    score: float
    ts: float
    inference_ms: float
    detection_latency_ms: float
    pre_roll_pcm: bytes
    rate: int
    engine: str
    candidate_windows: int = 1


@dataclass(slots=True)
class WakeGate:
    """Hysteresis + Wyoming-style refractory gate preventing double-triggers and noise chatter."""

    min_score: float = 0.5
    confirm_windows: int = 1
    refractory_s: float = 3.0
    _consecutive: int = 0
    _refractory_until: float = 0.0
    rejections: int = 0
    false_accepts: int = 0

    def is_refractory(self, now: float) -> bool:
        return now < self._refractory_until

    def reset_candidates(self) -> None:
        self._consecutive = 0

    def mark_triggered(self, now: float) -> None:
        self._consecutive = 0
        self._refractory_until = now + max(0.0, float(self.refractory_s))

    def evaluate(self, *, matched: bool, score: float, now: float) -> tuple[bool, str]:
        """Return (fire_wake, reason)."""
        if self.is_refractory(now):
            if matched:
                self.rejections += 1
                return False, "refractory"
            return False, "idle"
        if not matched or score < self.min_score:
            if matched and score < self.min_score:
                self.rejections += 1
            self._consecutive = 0
            return False, "below_threshold" if matched else "no_match"
        self._consecutive += 1
        if self._consecutive < max(1, int(self.confirm_windows)):
            return False, "candidate"
        self.mark_triggered(now)
        return True, "triggered"


@dataclass(slots=True)
class WakeStatus:
    engine: str
    model: str
    state: str
    last_score: float = 0.0
    mic_identity: str = ""
    sample_rate: int = 16000
    channels: int = 1
    last_detection_ts: float = 0.0
    wake_to_detection_ms: float = 0.0
    last_inference_ms: float = 0.0
    false_accepts: int = 0
    rejections: int = 0
    refractory_active: bool = False
    error: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "engine": self.engine,
            "model": self.model,
            "state": self.state,
            "last_score": round(float(self.last_score), 4),
            "mic_identity": self.mic_identity,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "last_detection_ts": round(float(self.last_detection_ts), 3),
            "wake_to_detection_ms": round(float(self.wake_to_detection_ms), 2),
            "last_inference_ms": round(float(self.last_inference_ms), 2),
            "false_accepts": int(self.false_accepts),
            "rejections": int(self.rejections),
            "refractory_active": bool(self.refractory_active),
            "error": self.error,
            **self.extra,
        }


class WakeWordEngine(ABC):
    """Unified streaming wake-word engine interface."""

    @abstractmethod
    def start(self) -> bool:
        """Initialize model resources; return True when ready in STANDBY."""

    @abstractmethod
    def stop(self) -> None:
        """Release model/stream resources idempotently."""

    @abstractmethod
    def pause(self) -> None:
        """Pause wake detection while a command or TTS reply is active."""

    @abstractmethod
    def resume(self) -> None:
        """Re-arm wake detection back into STANDBY."""

    @abstractmethod
    def process_audio_chunk(self, chunk: AudioChunk) -> WakeEvent | None:
        """Consume one mono 16 kHz PCM16 chunk; emit at most one WakeEvent per phrase."""

    @abstractmethod
    def get_status(self) -> WakeStatus:
        """Return current telemetry snapshot."""

    @abstractmethod
    def reset_after_detection(self) -> None:
        """Clear internal streaming buffers/candidate state after firing a wake event."""


def _pcm16_to_floats(pcm: bytes) -> list[float]:
    usable = (len(pcm) // 2) * 2
    if usable <= 0:
        return []
    s = array.array("h")
    s.frombytes(pcm[:usable])
    return [v / 32768.0 for v in s]


class SherpaOnnxWakeEngine(WakeWordEngine):
    """Streaming local sherpa-onnx Zipformer KeywordSpotter (INT8, 1 CPU thread by default)."""

    def __init__(
        self,
        *,
        model_dir: Path | None = None,
        keywords_file: Path | None = None,
        num_threads: int = 1,
        keywords_score: float = 3.5,
        keywords_threshold: float = 0.015,
        refractory_s: float = 3.0,
        confirm_windows: int = 1,
        pre_roll_s: float = 1.8,
        mic_identity: str = "",
        auto_gain: bool = False,
        max_gain: float = 6.0,
        idle_reset_s: float = 4.0,
        debug: bool | None = None,
        spotter_factory: Callable[..., Any] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.model_dir = Path(model_dir) if model_dir is not None else DEFAULT_SHERPA_MODEL_DIR
        self.keywords_file = Path(keywords_file) if keywords_file is not None else (self.model_dir / "aero_keywords.txt")
        self.num_threads = max(1, int(num_threads))
        self.keywords_score = float(keywords_score)
        self.keywords_threshold = float(keywords_threshold)
        self.mic_identity = mic_identity
        self.auto_gain = bool(auto_gain)
        self.max_gain = max(1.0, min(12.0, float(max_gain)))
        self.idle_reset_s = max(0.0, float(idle_reset_s))
        env_dbg = (os.environ.get("AERO_WAKE_DEBUG") or "").strip().lower() in {"1", "true", "on", "yes"}
        self.debug = env_dbg if debug is None else bool(debug)
        self._spotter_factory = spotter_factory
        self._clock = clock

        self._gate = WakeGate(min_score=0.5, confirm_windows=confirm_windows, refractory_s=refractory_s)
        self._pre_roll = PreRollRingBuffer(max_duration_s=pre_roll_s)
        self._state: WakeState = WakeState.PAUSED
        self._spotter: Any = None
        self._stream: Any = None
        self._last_error: str = ""
        self._last_score: float = 0.0
        self._last_det_ts: float = 0.0
        self._last_det_ms: float = 0.0
        self._last_inf_ms: float = 0.0
        self._sample_rate: int = 16000
        self._channels: int = 1
        self._agc_gain: float = 1.0
        self._last_voiced_ts: float = 0.0
        self._speech_seen_since_reset: bool = False
        self._speech_end_ts: float = 0.0

    def _resolve_model_files(self) -> tuple[Path, Path, Path, Path]:
        tokens = self.model_dir / "tokens.txt"
        # Prefer INT8 quantized files (~5.01 MB total, fastest CPU load & 1.88% 1-core RTF).
        for enc_pat, dec_pat, joi_pat in (
            ("encoder-*.int8.onnx", "decoder-*.int8.onnx", "joiner-*.int8.onnx"),
            ("encoder-*.onnx", "decoder-*.onnx", "joiner-*.onnx"),
        ):
            enc = sorted(self.model_dir.glob(enc_pat))
            dec = sorted(self.model_dir.glob(dec_pat))
            joi = sorted(self.model_dir.glob(joi_pat))
            if tokens.is_file() and enc and dec and joi:
                return tokens, enc[0], dec[0], joi[0]
        raise FileNotFoundError(f"sherpa-onnx KWS model files missing under {self.model_dir}")

    def start(self) -> bool:
        self._last_error = ""
        if self._spotter is not None:
            self._state = WakeState.STANDBY
            return True
        try:
            if self._spotter_factory is not None:
                kw_path = self.keywords_file
                self._spotter = self._spotter_factory(
                    keywords_file=str(kw_path),
                    num_threads=self.num_threads,
                    keywords_score=self.keywords_score,
                    keywords_threshold=self.keywords_threshold,
                )
            else:
                tokens, enc, dec, joi = self._resolve_model_files()
                if not self.keywords_file.is_file():
                    write_default_aero_keywords(self.keywords_file)
                import sherpa_onnx

                self._spotter = sherpa_onnx.KeywordSpotter(
                    tokens=str(tokens),
                    encoder=str(enc),
                    decoder=str(dec),
                    joiner=str(joi),
                    num_threads=self.num_threads,
                    keywords_file=str(self.keywords_file),
                    keywords_score=self.keywords_score,
                    keywords_threshold=self.keywords_threshold,
                    provider="cpu",
                )
            self._stream = self._spotter.create_stream()
            self._state = WakeState.STANDBY
            return True
        except Exception as exc:
            self._spotter = None
            self._stream = None
            self._last_error = f"{type(exc).__name__}: {exc}"
            self._state = WakeState.ERROR
            return False

    def stop(self) -> None:
        self._stream = None
        self._spotter = None
        self._pre_roll.clear()
        self._gate.reset_candidates()
        if self._state != WakeState.ERROR:
            self._state = WakeState.PAUSED

    def pause(self) -> None:
        if self._state not in (WakeState.ERROR, WakeState.MIC_UNAVAILABLE):
            self._state = WakeState.PAUSED
        self._gate.reset_candidates()

    def resume(self) -> None:
        if self._spotter is not None:
            self._state = WakeState.STANDBY
            self._gate.reset_candidates()

    def set_state(self, state: WakeState) -> None:
        self._state = state

    def record_false_accept(self) -> None:
        self._gate.false_accepts += 1

    def reset_after_detection(self) -> None:
        self._gate.reset_candidates()
        self._pre_roll.clear()
        if self._spotter is not None and self._stream is not None:
            try:
                self._spotter.reset_stream(self._stream)
            except Exception:
                self._stream = self._spotter.create_stream()

    def _apply_soft_agc(self, samples: list[float], now: float) -> list[float]:
        """Boost quiet headset speech gently without amplifying room silence into static."""
        if not samples:
            return samples
        peak = max(abs(x) for x in samples)
        rms = (sum(x * x for x in samples) / len(samples)) ** 0.5
        # -54 dBFS ~ 0.0020 RMS; only treat chunks above ambient floor as speech candidates.
        is_voiced = rms >= 0.0020
        if is_voiced:
            self._last_voiced_ts = now
            self._speech_seen_since_reset = True
        if not self.auto_gain or not is_voiced:
            # Relax gain slowly toward 1.0 during silence so background hiss isn't amplified.
            self._agc_gain = 1.0 + (self._agc_gain - 1.0) * 0.85
            return samples
        target_peak = 0.35  # ~ -9 dBFS, safely inside sherpa-onnx Zipformer sweet spot
        desired = min(self.max_gain, max(1.0, target_peak / max(peak, 1e-4)))
        alpha = 0.35 if desired < self._agc_gain else 0.25
        self._agc_gain += (desired - self._agc_gain) * alpha
        g = self._agc_gain
        if g <= 1.05:
            return samples
        return [max(-1.0, min(1.0, x * g)) for x in samples]

    def process_audio_chunk(self, chunk: AudioChunk) -> WakeEvent | None:
        if self._state not in (WakeState.STANDBY, WakeState.WAKE_CANDIDATE):
            return None
        if self._spotter is None or self._stream is None or not chunk.pcm:
            return None

        self._sample_rate = int(chunk.rate)
        self._channels = int(chunk.channels)
        self._pre_roll.push(chunk)
        now = self._clock()
        samples = _pcm16_to_floats(chunk.pcm)
        if not samples:
            return None
        samples = self._apply_soft_agc(samples, now)

        # Reset decoder state after sustained silence following speech so prior misses cannot block next wake.
        if (
            self.idle_reset_s > 0.0
            and self._speech_seen_since_reset
            and (now - self._last_voiced_ts) >= self.idle_reset_s
        ):
            self._speech_seen_since_reset = False
            try:
                self._spotter.reset_stream(self._stream)
            except Exception:
                self._stream = self._spotter.create_stream()

        t0 = time.perf_counter()
        hit_phrase = ""
        try:
            self._stream.accept_waveform(self._sample_rate, samples)
            while self._spotter.is_ready(self._stream):
                self._spotter.decode_stream(self._stream)
                raw_res = self._spotter.get_result(self._stream)
                if raw_res:
                    hit_phrase = str(raw_res).strip()
                    self._spotter.reset_stream(self._stream)
                    break
        except Exception as exc:
            self._last_error = f"{type(exc).__name__}: {exc}"
            self._state = WakeState.ERROR
            return None
        inf_ms = (time.perf_counter() - t0) * 1000.0
        self._last_inf_ms = inf_ms

        matched = bool(hit_phrase)
        score = 1.0 if matched else 0.0
        self._last_score = score
        fired, reason = self._gate.evaluate(matched=matched, score=score, now=now)
        if reason == "candidate":
            self._state = WakeState.WAKE_CANDIDATE
            return None
        if not fired:
            if self.debug and matched:
                print(f"[Wake Debug] rejected phrase={hit_phrase} reason={reason} inf={inf_ms:.1f}ms", flush=True)
            if self._state == WakeState.WAKE_CANDIDATE:
                self._state = WakeState.STANDBY
            return None
        if self.debug:
            print(f"[Wake Debug] triggered phrase={hit_phrase} inf={inf_ms:.1f}ms", flush=True)

        det_ms = max(0.0, (now - float(chunk.ts)) * 1000.0) if chunk.ts > 0 else inf_ms
        pre_roll_pcm = self._pre_roll.snapshot_pcm()
        self._last_det_ts = now
        self._last_det_ms = det_ms
        self._state = WakeState.AWAKE
        self.reset_after_detection()
        return WakeEvent(
            phrase=hit_phrase,
            score=score,
            ts=now,
            inference_ms=round(inf_ms, 2),
            detection_latency_ms=round(det_ms, 2),
            pre_roll_pcm=pre_roll_pcm,
            rate=self._sample_rate,
            engine="sherpa-onnx",
            candidate_windows=max(1, self._gate.confirm_windows),
        )

    def get_status(self) -> WakeStatus:
        return WakeStatus(
            engine="sherpa-onnx",
            model=self.model_dir.name,
            state=self._state.value,
            last_score=self._last_score,
            mic_identity=self.mic_identity,
            sample_rate=self._sample_rate,
            channels=self._channels,
            last_detection_ts=self._last_det_ts,
            wake_to_detection_ms=self._last_det_ms,
            last_inference_ms=self._last_inf_ms,
            false_accepts=self._gate.false_accepts,
            rejections=self._gate.rejections,
            refractory_active=self._gate.is_refractory(self._clock()),
            error=self._last_error,
            extra={
                "num_threads": self.num_threads,
                "keywords_score": self.keywords_score,
                "keywords_threshold": self.keywords_threshold,
                "pre_roll_duration_s": self._pre_roll.duration_s,
            },
        )
