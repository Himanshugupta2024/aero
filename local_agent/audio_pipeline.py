"""Single-owner audio capture, safe multichannel handling, streaming resampler, and pre-roll ring buffer.

Pure stdlib (no numpy/scipy/sounddevice required at import time).
Never writes raw microphone audio to disk.
"""

from __future__ import annotations

import array
import asyncio
import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable


class MicUnavailableError(RuntimeError):
    """Raised when an explicitly requested microphone device is offline or cannot be opened."""


@dataclass(slots=True, frozen=True)
class AudioChunk:
    pcm: bytes
    rate: int
    channels: int
    ts: float
    seq: int


def select_channel_mono(pcm: bytes, channels: int, mode: str = "ch0") -> bytes:
    """Convert interleaved PCM16 audio to mono safely without blind averaging.

    Modes:
    - "ch0" (default): select channel 0 (avoids phase cancellation across mic arrays).
    - "ch<N>": select explicit zero-based channel index N.
    - "average": explicit opt-in arithmetic mean across all channels.
    """
    ch = max(1, int(channels))
    usable = (len(pcm) // (2 * ch)) * (2 * ch)
    if usable <= 0:
        return b""
    data = pcm[:usable]
    if ch == 1:
        return data
    samples = array.array("h")
    samples.frombytes(data)
    m = (mode or "ch0").strip().lower()
    if m == "average":
        out = array.array(
            "h",
            (max(-32768, min(32767, sum(samples[i : i + ch]) // ch)) for i in range(0, len(samples), ch)),
        )
        return out.tobytes()
    ch_idx = 0
    if m.startswith("ch") and m[2:].isdigit():
        ch_idx = int(m[2:])
    if ch_idx < 0 or ch_idx >= ch:
        raise ValueError(f"Requested channel {ch_idx} out of range for {ch}-channel stream.")
    return samples[ch_idx::ch].tobytes()


class StreamingResampler:
    """Stateful streaming PCM16 mono resampler preserving fractional phase across chunks.

    Skips processing completely when src_rate == dst_rate so audio is never re-resampled.
    Applies a lightweight 3-tap box anti-alias filter when downsampling non-integer ratios
    (e.g., 44100 Hz -> 16000 Hz) to reduce aliasing without external DSP dependencies.
    """

    def __init__(self, src_rate: int, dst_rate: int = 16000) -> None:
        if src_rate <= 0 or dst_rate <= 0:
            raise ValueError("Sample rates must be positive integers.")
        self.src_rate = int(src_rate)
        self.dst_rate = int(dst_rate)
        self._step = float(self.src_rate) / float(self.dst_rate)
        self._phase = 0.0
        self._prev_tail = 0

    def reset(self) -> None:
        self._phase = 0.0
        self._prev_tail = 0

    def process(self, pcm: bytes) -> bytes:
        if not pcm:
            return b""
        usable = (len(pcm) // 2) * 2
        if usable <= 0:
            return b""
        if self.src_rate == self.dst_rate:
            return pcm[:usable]
        src = array.array("h")
        src.frombytes(pcm[:usable])
        n_in = len(src)
        if n_in == 0:
            return b""

        # Lightweight 3-tap smoothing before downsampling to suppress high-frequency aliasing.
        if self.src_rate > self.dst_rate:
            filtered = array.array("h", [0]) * n_in
            prev = self._prev_tail
            for i in range(n_in):
                nxt = src[i + 1] if i + 1 < n_in else src[i]
                filtered[i] = (prev + 2 * src[i] + nxt) >> 2
                prev = src[i]
            self._prev_tail = int(src[-1])
            work = filtered
        else:
            work = src

        out = array.array("h")
        pos = self._phase
        while pos < n_in:
            j = int(pos)
            frac = pos - j
            a = work[j]
            b = work[j + 1] if j + 1 < n_in else a
            val = int(a + (b - a) * frac)
            out.append(max(-32768, min(32767, val)))
            pos += self._step
        self._phase = pos - n_in
        return out.tobytes()


class PreRollRingBuffer:
    """Bounded in-memory circular buffer retaining recent mono PCM16 chunks for wake handoff."""

    def __init__(self, *, max_duration_s: float = 1.8) -> None:
        self.max_duration_s = max(0.2, min(5.0, float(max_duration_s)))
        self._chunks: deque[AudioChunk] = deque()
        self._total_duration_s = 0.0
        self._total_bytes = 0

    @staticmethod
    def _chunk_dur_s(chunk: AudioChunk) -> float:
        denom = max(1, int(chunk.rate) * max(1, int(chunk.channels)) * 2)
        return len(chunk.pcm) / float(denom)

    def push(self, chunk: AudioChunk) -> None:
        if not chunk.pcm:
            return
        dur = self._chunk_dur_s(chunk)
        self._chunks.append(chunk)
        self._total_duration_s += dur
        self._total_bytes += len(chunk.pcm)
        while self._chunks and self._total_duration_s > self.max_duration_s + 1e-6:
            old = self._chunks.popleft()
            self._total_duration_s = max(0.0, self._total_duration_s - self._chunk_dur_s(old))
            self._total_bytes = max(0, self._total_bytes - len(old.pcm))

    def snapshot(self) -> list[AudioChunk]:
        return list(self._chunks)

    def snapshot_pcm(self) -> bytes:
        return b"".join(c.pcm for c in self._chunks)

    def clear(self) -> None:
        self._chunks.clear()
        self._total_duration_s = 0.0
        self._total_bytes = 0

    @property
    def duration_s(self) -> float:
        return round(self._total_duration_s, 4)

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    def __len__(self) -> int:
        return len(self._chunks)


def resolve_capture_device(
    requested_spec: str,
    *,
    resolver: Callable[..., tuple[int | None, str]],
    explicit_device_required: bool = True,
    allow_fallback: bool = False,
) -> tuple[int | None, str, bool]:
    """Resolve microphone device without silent substitution when explicit_device_required=True.

    Returns (device_index_or_None, readable_label, fallback_used).
    Raises MicUnavailableError("mic_unavailable") if explicit device is missing and allow_fallback=False.
    """
    clean = " ".join((requested_spec or "").split()).strip()
    is_explicit = bool(clean) and clean.lower() not in {"default", "system", "auto", "reset"}
    idx, label = resolver(clean, allow_fallback=True if (not is_explicit or allow_fallback) else False)
    if is_explicit and idx is None:
        if explicit_device_required and not allow_fallback:
            raise MicUnavailableError(f"mic_unavailable: requested device '{clean}' is offline")
        return None, label or f"OS default fallback (requested '{clean}' offline)", True
    fallback_used = is_explicit and "(saved mic" in str(label or "").lower()
    if fallback_used and explicit_device_required and not allow_fallback:
        raise MicUnavailableError(f"mic_unavailable: requested device '{clean}' is offline")
    return idx, label, fallback_used


class SingleOwnerMicCapture:
    """Bounded single-owner audio queue with stale-chunk dropping, timestamps, and sequence IDs.

    Works with an injectable `stream_factory` for deterministic unit testing and wraps
    `sounddevice.RawInputStream` on Windows when started live.
    """

    def __init__(
        self,
        *,
        requested_device: str = "",
        target_rate: int = 16000,
        chunk_ms: int = 20,
        channel_mode: str = "ch0",
        queue_maxsize: int = 100,
        pre_roll_s: float = 1.8,
        explicit_device_required: bool = True,
        allow_fallback: bool = False,
        resolver: Callable[..., tuple[int | None, str]] | None = None,
        stream_factory: Callable[..., Any] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.requested_device = requested_device
        self.target_rate = int(target_rate)
        self.chunk_ms = max(10, int(chunk_ms))
        self.channel_mode = channel_mode
        self.queue_maxsize = max(2, int(queue_maxsize))
        self.explicit_device_required = bool(explicit_device_required)
        self.allow_fallback = bool(allow_fallback)
        self._resolver = resolver
        self._stream_factory = stream_factory
        self._clock = clock

        self.pre_roll = PreRollRingBuffer(max_duration_s=pre_roll_s)
        self._queue: asyncio.Queue[AudioChunk] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stream_ctx: Any = None
        self._resampler: StreamingResampler | None = None

        self.active_device_index: int | None = None
        self.active_device_label: str = ""
        self.capture_rate: int = int(target_rate)
        self.capture_channels: int = 1
        self.fallback_used: bool = False
        self.running: bool = False
        self.seq: int = 0
        self.dropped_chunks: int = 0
        self.reconnect_count: int = 0
        self.last_callback_delay_ms: float = 0.0
        self.last_error: str = ""

    def _enqueue_from_callback(self, raw_pcm: bytes, src_rate: int, src_channels: int, cb_ts: float) -> None:
        mono = select_channel_mono(raw_pcm, src_channels, self.channel_mode)
        if not mono:
            return
        if self._resampler is None or self._resampler.src_rate != src_rate:
            self._resampler = StreamingResampler(src_rate, self.target_rate)
        pcm_out = self._resampler.process(mono)
        if not pcm_out:
            return
        self.seq += 1
        chunk = AudioChunk(
            pcm=pcm_out,
            rate=self.target_rate,
            channels=1,
            ts=cb_ts,
            seq=self.seq,
        )
        self.pre_roll.push(chunk)
        q = self._queue
        if q is None:
            return
        if q.full():
            try:
                q.get_nowait()
                self.dropped_chunks += 1
            except asyncio.QueueEmpty:
                pass
        try:
            q.put_nowait(chunk)
        except asyncio.QueueFull:
            self.dropped_chunks += 1

    def ingest_raw_pcm(self, raw_pcm: bytes, *, src_rate: int | None = None, src_channels: int | None = None) -> None:
        """Feed raw PCM directly (thread-safe when called from a PortAudio callback or tests)."""
        ts = self._clock()
        sr = int(src_rate or self.capture_rate)
        ch = int(src_channels or self.capture_channels)
        loop = self._loop
        if loop is not None and loop.is_running():
            def _deliver() -> None:
                self.last_callback_delay_ms = round(max(0.0, (self._clock() - ts) * 1000.0), 2)
                self._enqueue_from_callback(raw_pcm, sr, ch, ts)

            try:
                loop.call_soon_threadsafe(_deliver)
            except RuntimeError:
                pass
            return
        self._enqueue_from_callback(raw_pcm, sr, ch, ts)

    def start(self, *, loop: asyncio.AbstractEventLoop | None = None, src_rate: int | None = None, src_channels: int = 1) -> None:
        if self.running:
            return
        self.last_error = ""
        self._loop = loop
        self._queue = asyncio.Queue(maxsize=self.queue_maxsize)
        self.capture_rate = int(src_rate or self.target_rate)
        self.capture_channels = max(1, int(src_channels))
        self._resampler = StreamingResampler(self.capture_rate, self.target_rate)

        resolver = self._resolver
        if resolver is None:
            from .mic_config import resolve_input_device

            resolver = resolve_input_device
        try:
            idx, lbl, fb_used = resolve_capture_device(
                self.requested_device,
                resolver=resolver,
                explicit_device_required=self.explicit_device_required,
                allow_fallback=self.allow_fallback,
            )
        except MicUnavailableError as exc:
            self.last_error = str(exc)
            raise

        self.active_device_index = idx
        self.active_device_label = lbl
        self.fallback_used = fb_used

        blocksize = max(1, self.capture_rate * self.chunk_ms // 1000)

        def _cb(indata: bytes, _frames: int, _time_info: Any, _status: Any) -> None:
            self.ingest_raw_pcm(bytes(indata), src_rate=self.capture_rate, src_channels=self.capture_channels)

        factory = self._stream_factory
        if factory is None:
            import sounddevice as sd

            factory = lambda **kw: sd.RawInputStream(**kw)
        self._stream_ctx = factory(
            device=idx,
            samplerate=self.capture_rate,
            channels=self.capture_channels,
            dtype="int16",
            blocksize=blocksize,
            callback=_cb,
        )
        self._stream_ctx.__enter__()
        self.running = True

    def stop(self) -> None:
        ctx = self._stream_ctx
        self._stream_ctx = None
        self.running = False
        if ctx is not None:
            try:
                ctx.__exit__(None, None, None)
            except Exception:
                pass
        self._queue = None
        self._loop = None

    def reconnect(self, *, requested_device: str | None = None, loop: asyncio.AbstractEventLoop | None = None, src_rate: int | None = None, src_channels: int = 1) -> None:
        """Close the previous stream cleanly and reopen exactly one stream owner."""
        target_loop = loop or self._loop
        self.stop()
        if requested_device is not None:
            self.requested_device = requested_device
        self.start(loop=target_loop, src_rate=src_rate or self.capture_rate, src_channels=src_channels)
        self.reconnect_count += 1

    async def get_chunk(self) -> AudioChunk:
        if self._queue is None:
            raise RuntimeError("Capture stream is not started.")
        return await self._queue.get()

    def get_chunk_nowait(self) -> AudioChunk | None:
        if self._queue is None or self._queue.empty():
            return None
        try:
            return self._queue.get_nowait()
        except asyncio.QueueEmpty:
            return None

    def status(self) -> dict[str, Any]:
        return {
            "running": self.running,
            "requested_device": self.requested_device or "default",
            "active_device_index": self.active_device_index,
            "active_device_label": self.active_device_label,
            "fallback_used": self.fallback_used,
            "capture_rate": self.capture_rate,
            "capture_channels": self.capture_channels,
            "target_rate": self.target_rate,
            "channel_mode": self.channel_mode,
            "queue_depth": self._queue.qsize() if self._queue is not None else 0,
            "queue_maxsize": self.queue_maxsize,
            "dropped_chunks": self.dropped_chunks,
            "reconnect_count": self.reconnect_count,
            "last_callback_delay_ms": self.last_callback_delay_ms,
            "pre_roll_duration_s": self.pre_roll.duration_s,
            "last_error": self.last_error,
        }
