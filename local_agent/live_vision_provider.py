"""Opt-in LiveVisionProvider interface separating local capture from cloud video streaming.

Default is LocalOnlyVisionProvider (zero off-host traffic).
OpenAiGptLiveProvider (GPT-Live-1.2 WebRTC POST /v1/live/sessions) stays hard-disabled
until explicit user opt-in consent_token + OPENAI_API_KEY backend configuration are supplied.
"""

from __future__ import annotations

import os
from typing import Any, Protocol

from .visual_target import is_sensitive_window


class LiveVisionProvider(Protocol):
    def connect(self, *, consent_token: str = "", target_label: str = "") -> dict[str, Any]: ...
    def send_frame(self, frame_jpeg: bytes, *, window_title: str = "") -> dict[str, Any]: ...
    def send_audio_chunk(self, pcm: bytes) -> dict[str, Any]: ...
    def disconnect(self) -> None: ...
    def status(self) -> dict[str, Any]: ...


class LocalOnlyVisionProvider:
    """Default zero-cost, zero-egress local perception provider."""

    def __init__(self) -> None:
        self._connected = False
        self._target_label = ""

    def connect(self, *, consent_token: str = "", target_label: str = "") -> dict[str, Any]:
        self._connected = True
        self._target_label = str(target_label or "")[:80]
        return {"ok": True, "provider": "local_only", "cloud_sharing": False}

    def send_frame(self, frame_jpeg: bytes, *, window_title: str = "") -> dict[str, Any]:
        if is_sensitive_window(window_title):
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

    def __init__(self, *, cloud_sharing_enabled: bool = False, api_key: str | None = None) -> None:
        self.cloud_sharing_enabled = bool(cloud_sharing_enabled)
        self._api_key = api_key if api_key is not None else (os.environ.get("OPENAI_API_KEY") or "").strip()
        self._connected = False
        self._consent_verified = False

    def connect(self, *, consent_token: str = "", target_label: str = "") -> dict[str, Any]:
        if not self.cloud_sharing_enabled:
            return {"ok": False, "blocked": True, "reason": "cloud_sharing_disabled", "cloud_sharing": False}
        if not str(consent_token or "").strip():
            return {"ok": False, "blocked": True, "reason": "explicit_consent_required", "cloud_sharing": False}
        if not self._api_key:
            return {"ok": False, "blocked": True, "reason": "openai_api_key_missing", "cloud_sharing": False}
        # Milestone 3 WebRTC SDP exchange is gated until Milestone 1+2 local capture pass live verification.
        return {"ok": False, "blocked": True, "reason": "milestone3_webrtc_not_enabled", "cloud_sharing": False}

    def send_frame(self, frame_jpeg: bytes, *, window_title: str = "") -> dict[str, Any]:
        if is_sensitive_window(window_title):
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
