"""Opt-in LiveVisionProvider interface separating local capture from cloud video streaming.

Default is LocalOnlyVisionProvider (zero off-host traffic).
OpenAiGptLiveProvider (GPT-Live-1.2 WebRTC POST /v1/live/sessions) stays hard-disabled
until explicit user opt-in consent_token + OPENAI_API_KEY backend configuration are supplied.
"""

from __future__ import annotations

import asyncio
import base64
from collections import deque
import json
import os
import threading
import time
from typing import Any, Callable, Protocol

from .brain import scrub_secrets
from .cloud_consent import verify_consent_token
from .redaction import redact_text
from .visual_target import is_sensitive_window

_GEMINI_LIVE_WS_BASE = (
    "wss://generativelanguage.googleapis.com/ws/"
    "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
)
_DEFAULT_GEMINI_LIVE_MODEL = "models/gemini-2.0-flash-exp"
_DEFAULT_OLLAMA_CHAT_URL = "http://127.0.0.1:11434/api/chat"



class LiveVisionProvider(Protocol):
    def connect(self, *, consent_token: str = "", target_label: str = "", process_name: str = "") -> dict[str, Any]: ...
    def send_frame(self, frame_jpeg: bytes, *, window_title: str = "", process_name: str = "") -> dict[str, Any]: ...
    def send_audio_chunk(self, pcm: bytes) -> dict[str, Any]: ...
    def disconnect(self) -> None: ...
    def status(self) -> dict[str, Any]: ...


class LocalOnlyVisionProvider:
    """Default zero-cost, zero-egress local perception provider."""

    def __init__(self) -> None:
        self._connected = False
        self._target_label = ""

    def connect(self, *, consent_token: str = "", target_label: str = "", process_name: str = "") -> dict[str, Any]:
        self._connected = True
        self._target_label = str(target_label or "")[:80]
        return {"ok": True, "provider": "local_only", "cloud_sharing": False}

    def send_frame(self, frame_jpeg: bytes, *, window_title: str = "", process_name: str = "") -> dict[str, Any]:
        if is_sensitive_window(window_title, process_name=process_name):
            return {"ok": False, "blocked": True, "reason": "sensitive_window", "cloud_sharing": False}
        return {"ok": True, "sent_bytes": 0, "cloud_sharing": False}

    def send_audio_chunk(self, pcm: bytes) -> dict[str, Any]:
        return {"ok": True, "sent_bytes": 0, "cloud_sharing": False}

    def disconnect(self) -> None:
        self._connected = False

    def status(self) -> dict[str, Any]:
        return {"provider": "local_only", "connected": self._connected, "cloud_sharing": False, "target": self._target_label}


class OpenAiGptLiveProvider:
    """Disabled-by-default GPT-Live-1.2 WebRTC backend adapter (POST /v1/live/sessions).

    API keys remain strictly server-side; never transmits without separate cloud consent.
    """

    PROVIDER_NAME = "openai_gpt_live_1_2"

    def __init__(self, *, cloud_sharing_enabled: bool = False, api_key: str | None = None) -> None:
        self.cloud_sharing_enabled = bool(cloud_sharing_enabled)
        self._api_key = api_key if api_key is not None else (os.environ.get("OPENAI_API_KEY") or "").strip()
        self._connected = False
        self._consent_verified = False

    def connect(self, *, consent_token: str = "", target_label: str = "", process_name: str = "") -> dict[str, Any]:
        if not self.cloud_sharing_enabled:
            return {"ok": False, "blocked": True, "reason": "cloud_sharing_disabled", "cloud_sharing": False}
        if not str(consent_token or "").strip():
            return {"ok": False, "blocked": True, "reason": "explicit_consent_required", "cloud_sharing": False}
        if not verify_consent_token(self.PROVIDER_NAME, consent_token):
            return {"ok": False, "blocked": True, "reason": "invalid_or_expired_consent_token", "cloud_sharing": False}
        if not self._api_key:
            return {"ok": False, "blocked": True, "reason": "openai_api_key_missing", "cloud_sharing": False}
        if is_sensitive_window(target_label, process_name=process_name):
            return {"ok": False, "blocked": True, "reason": "sensitive_window", "cloud_sharing": False}
        # Milestone 3 WebRTC SDP exchange is gated until Milestone 1+2 local capture pass live verification.
        return {"ok": False, "blocked": True, "reason": "milestone3_webrtc_not_enabled", "cloud_sharing": False}

    def send_frame(self, frame_jpeg: bytes, *, window_title: str = "", process_name: str = "") -> dict[str, Any]:
        if is_sensitive_window(window_title, process_name=process_name):
            return {"ok": False, "blocked": True, "reason": "sensitive_window", "cloud_sharing": False}
        if not (self._connected and self._consent_verified and self.cloud_sharing_enabled):
            return {"ok": False, "blocked": True, "reason": "not_connected_or_unconsented", "cloud_sharing": False}
        return {"ok": False, "blocked": True, "reason": "milestone3_webrtc_not_enabled", "cloud_sharing": False}

    def send_audio_chunk(self, pcm: bytes) -> dict[str, Any]:
        if not (self._connected and self._consent_verified and self.cloud_sharing_enabled):
            return {"ok": False, "blocked": True, "reason": "not_connected_or_unconsented", "cloud_sharing": False}
        return {"ok": False, "blocked": True, "reason": "milestone3_webrtc_not_enabled", "cloud_sharing": False}

    def disconnect(self) -> None:
        self._connected = False
        self._consent_verified = False

    def status(self) -> dict[str, Any]:
        return {
            "provider": "openai_gpt_live_1_2",
            "connected": self._connected,
            "cloud_sharing": False,
            "cloud_sharing_enabled": self.cloud_sharing_enabled,
            "api_key_configured": bool(self._api_key),
        }


class OllamaVisionFilterProvider:
    """Zero-cost local semantic screen filter backed by Ollama (default qwen3.5:2b)."""

    def __init__(
        self,
        *,
        model: str = "",
        ollama_url: str = _DEFAULT_OLLAMA_CHAT_URL,
        timeout_s: float = 2.5,
        post_fn: Callable[[str, dict[str, Any], float], dict[str, Any]] | None = None,
    ) -> None:
        self.model = (model or os.environ.get("AERO_OLLAMA_WATCH_MODEL") or "qwen3.5:2b").strip()
        self.ollama_url = (ollama_url or os.environ.get("AERO_OLLAMA_URL") or _DEFAULT_OLLAMA_CHAT_URL).strip()
        self.timeout_s = max(0.5, min(15.0, float(timeout_s)))
        self._post_fn = post_fn
        self._calls = 0
        self._errors = 0
        self._last_summary = ""

    def evaluate_delta(
        self,
        *,
        window_title: str,
        proc: str,
        text: str,
        rules_hint: str = "",
    ) -> dict[str, Any]:
        """Classify whether a scrubbed UIA/OCR screen delta warrants a user alert."""
        if is_sensitive_window(window_title, process_name=proc):
            return {"ok": False, "blocked": True, "alert": False, "reason": "sensitive_window", "cloud_sharing": False}
        clean_txt = scrub_secrets(str(text or "").strip())[:900]
        if not clean_txt:
            return {"ok": True, "alert": False, "summary": "", "reason": "empty_text", "cloud_sharing": False}

        prompt = (
            "You monitor a Windows screen delta. Reply ONLY with compact JSON: "
            '{"alert": true|false, "summary": "<=12 words"}. '
            "Set alert=true only for actionable errors, confirmations, trade alerts, or explicit watch matches.\n"
            f"Window: {window_title[:80]} ({proc[:32]})\n"
        )
        if rules_hint:
            prompt += f"Watch rules: {rules_hint[:160]}\n"
        prompt += f"Screen text:\n{clean_txt}"

        payload = {
            "model": self.model,
            "stream": False,
            "keep_alive": "10m",
            "options": {"temperature": 0.0, "num_predict": 64},
            "messages": [{"role": "user", "content": prompt}],
        }
        self._calls += 1
        try:
            if self._post_fn is not None:
                raw_resp = dict(self._post_fn(self.ollama_url, payload, self.timeout_s) or {})
            else:
                import httpx

                with httpx.Client(timeout=self.timeout_s) as client:
                    r = client.post(self.ollama_url, json=payload)
                    r.raise_for_status()
                    raw_resp = r.json() if hasattr(r, "json") else {}
            content = str(((raw_resp.get("message") or {}).get("content")) or raw_resp.get("response") or "").strip()
            parsed: dict[str, Any] = {}
            start = content.find("{")
            end = content.rfind("}")
            if start >= 0 and end > start:
                parsed = json.loads(content[start : end + 1])
            alert = bool(parsed.get("alert", False))
            summary = scrub_secrets(str(parsed.get("summary") or ""))[:140]
            self._last_summary = summary
            return {"ok": True, "alert": alert, "summary": summary, "model": self.model, "cloud_sharing": False}
        except Exception as exc:
            self._errors += 1
            return {
                "ok": False,
                "alert": False,
                "summary": "",
                "error": f"{type(exc).__name__}: {exc}"[:120],
                "cloud_sharing": False,
            }

    def status(self) -> dict[str, Any]:
        return {
            "provider": "ollama_local_filter",
            "model": self.model,
            "calls": self._calls,
            "errors": self._errors,
            "last_summary": self._last_summary,
            "cloud_sharing": False,
        }


class GeminiLiveVisionProvider:
    """Opt-in Gemini Multimodal Live WebSocket provider with single-slot frame coalescing.

    Disabled by default: requires explicit `cloud_sharing_enabled=True`, a valid issued
    `consent_token` from `cloud_consent`, valid `GEMINI_API_KEY`, and strict non-sensitive window checks.
    """

    PROVIDER_NAME = "gemini_live_ws"

    def __init__(
        self,
        *,
        cloud_sharing_enabled: bool = False,
        api_key: str | None = None,
        model: str = "",
        min_frame_interval_s: float = 1.0,
        ws_connect_fn: Callable[[str], Any] | None = None,
    ) -> None:
        self.cloud_sharing_enabled = bool(cloud_sharing_enabled)
        self._api_key = api_key if api_key is not None else (os.environ.get("GEMINI_API_KEY") or "").strip()
        self.model = str(model or os.environ.get("AERO_GEMINI_LIVE_MODEL") or _DEFAULT_GEMINI_LIVE_MODEL).strip()
        self.min_frame_interval_s = max(0.5, min(10.0, float(min_frame_interval_s)))
        self._ws_connect_fn = ws_connect_fn

        self._lock = threading.Lock()
        self._connected = False
        self._consent_verified = False
        self._target_label = ""
        self._pending_frame: tuple[bytes, str, str, float] | None = None
        self._pending_evt = threading.Event()
        self._stop_evt = threading.Event()
        self._sender_thread: threading.Thread | None = None

        self._frames_submitted = 0
        self._frames_coalesced = 0
        self._frames_sent = 0
        self._sensitive_blocks = 0
        self._bytes_sent = 0
        self._last_send_mono = 0.0
        self._last_error = ""
        self._responses: deque[str] = deque(maxlen=20)

    def _ws_url(self) -> str:
        return f"{_GEMINI_LIVE_WS_BASE}?key={self._api_key}"

    def _format_error(self, exc: BaseException) -> str:
        extras = (self._api_key,) if self._api_key else ()
        return redact_text(f"{type(exc).__name__}: {exc}", extras, max_chars=140)

    def connect(self, *, consent_token: str = "", target_label: str = "", process_name: str = "") -> dict[str, Any]:
        if not self.cloud_sharing_enabled:
            return {"ok": False, "blocked": True, "reason": "cloud_sharing_disabled", "cloud_sharing": False}
        if not str(consent_token or "").strip():
            return {"ok": False, "blocked": True, "reason": "explicit_consent_required", "cloud_sharing": False}
        if not verify_consent_token(self.PROVIDER_NAME, consent_token):
            return {"ok": False, "blocked": True, "reason": "invalid_or_expired_consent_token", "cloud_sharing": False}
        if not self._api_key:
            return {"ok": False, "blocked": True, "reason": "gemini_api_key_missing", "cloud_sharing": False}
        if is_sensitive_window(target_label, process_name=process_name):
            return {"ok": False, "blocked": True, "reason": "sensitive_window", "cloud_sharing": False}

        with self._lock:
            self._target_label = str(target_label or "")[:80]
            self._consent_verified = True
            self._connected = True
            self._stop_evt.clear()
            if self._sender_thread is None or not self._sender_thread.is_alive():
                self._sender_thread = threading.Thread(
                    target=self._run_sender_thread,
                    name="aero-gemini-live-ws",
                    daemon=True,
                )
                self._sender_thread.start()
        return {"ok": True, "provider": "gemini_live_ws", "model": self.model, "cloud_sharing": True}

    def send_frame(self, frame_jpeg: bytes, *, window_title: str = "", process_name: str = "") -> dict[str, Any]:
        """Submit a JPEG frame into the single-slot coalescer (drops superseded unread frames)."""
        if is_sensitive_window(window_title, process_name=process_name):
            with self._lock:
                self._sensitive_blocks += 1
                self._pending_frame = None
            return {"ok": False, "blocked": True, "reason": "sensitive_window", "cloud_sharing": False}
        if not (self._connected and self._consent_verified and self.cloud_sharing_enabled):
            return {"ok": False, "blocked": True, "reason": "not_connected_or_unconsented", "cloud_sharing": False}
        if not frame_jpeg:
            return {"ok": False, "reason": "empty_frame", "cloud_sharing": True}

        now = time.monotonic()
        with self._lock:
            self._frames_submitted += 1
            coalesced = self._pending_frame is not None
            if coalesced:
                self._frames_coalesced += 1
            self._pending_frame = (bytes(frame_jpeg), str(window_title or "")[:120], str(process_name or "")[:64], now)
            self._pending_evt.set()
            return {
                "ok": True,
                "queued": True,
                "coalesced_previous": coalesced,
                "pending_bytes": len(frame_jpeg),
                "cloud_sharing": True,
            }

    def send_audio_chunk(self, pcm: bytes) -> dict[str, Any]:
        if not (self._connected and self._consent_verified and self.cloud_sharing_enabled):
            return {"ok": False, "blocked": True, "reason": "not_connected_or_unconsented", "cloud_sharing": False}
        return {"ok": True, "sent_bytes": 0, "cloud_sharing": True, "note": "audio_mux_reserved"}

    def drain_next_frame_payload(self) -> tuple[str, dict[str, Any], int] | None:
        """Pop the latest coalesced frame and build a BidiGenerateContent realtime_input packet."""
        with self._lock:
            item = self._pending_frame
            self._pending_frame = None
            if self._pending_frame is None:
                self._pending_evt.clear()
        if item is None:
            return None
        frame_bytes, title, proc, ts_mono = item
        if is_sensitive_window(title, process_name=proc):
            with self._lock:
                self._sensitive_blocks += 1
            return None
        b64 = base64.b64encode(frame_bytes).decode("ascii")
        packet = {
            "realtime_input": {
                "media_chunks": [
                    {
                        "mime_type": "image/jpeg",
                        "data": b64,
                    }
                ]
            }
        }
        return title, packet, len(frame_bytes)

    async def _stream_loop(self) -> None:
        if self._ws_connect_fn is not None:
            ctx = self._ws_connect_fn(self._ws_url())
        else:
            import websockets

            ctx = websockets.connect(self._ws_url(), max_size=2 * 1024 * 1024, open_timeout=6.0)

        setup_msg = {
            "setup": {
                "model": self.model,
                "generation_config": {
                    "response_modalities": ["TEXT"],
                },
            }
        }
        try:
            async with ctx as ws:
                await ws.send(json.dumps(setup_msg))
                while not self._stop_evt.is_set() and self._connected:
                    wait_left = self.min_frame_interval_s - (time.monotonic() - self._last_send_mono)
                    if wait_left > 0:
                        await asyncio.sleep(min(0.25, wait_left))
                        continue
                    drained = self.drain_next_frame_payload()
                    if drained is None:
                        await asyncio.sleep(0.05)
                        continue
                    _title, packet, raw_len = drained
                    await ws.send(json.dumps(packet))
                    with self._lock:
                        self._last_send_mono = time.monotonic()
                        self._frames_sent += 1
                        self._bytes_sent += raw_len
        except Exception as exc:
            with self._lock:
                self._last_error = self._format_error(exc)

    def _run_sender_thread(self) -> None:
        loop = asyncio.new_event_loop()
        try:
            asyncio.set_event_loop(loop)
            loop.run_until_complete(self._stream_loop())
        except Exception as exc:
            with self._lock:
                self._last_error = self._format_error(exc)
        finally:
            try:
                loop.close()
            except Exception:
                pass

    def disconnect(self) -> None:
        with self._lock:
            self._connected = False
            self._consent_verified = False
            self._pending_frame = None
        self._stop_evt.set()
        self._pending_evt.set()
        th = self._sender_thread
        self._sender_thread = None
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=0.5)

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "provider": "gemini_live_ws",
                "model": self.model,
                "connected": self._connected,
                "cloud_sharing": bool(self._connected and self.cloud_sharing_enabled),
                "cloud_sharing_enabled": self.cloud_sharing_enabled,
                "api_key_configured": bool(self._api_key),
                "target": self._target_label,
                "frames_submitted": self._frames_submitted,
                "frames_coalesced": self._frames_coalesced,
                "frames_sent": self._frames_sent,
                "sensitive_blocks": self._sensitive_blocks,
                "bytes_sent": self._bytes_sent,
                "last_error": self._last_error,
            }
