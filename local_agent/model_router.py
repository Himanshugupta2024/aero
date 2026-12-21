"""6-role AI Model Router & Provider Telemetry Ledger for Aero 3.0.

Typed roles:
- SPEECH: STT (Groq -> Gemini -> local Whisper :8178) & TTS hints
- BRAIN:  Planning, coding, reasoning, summarization (reuses AeroBrain)
- VISION: Escalated VLM grounding ONLY when UIA/Win32/OCR fail
- DECIDE: Fast zero-cost offline risk/imperative check (reuses aero_core.decide.local)
- MOTOR:  Deterministic router/DesktopAction compilation (0 LLM calls)
- VERIFY: Deterministic verification_engine first; LLM only when unmeasurable

Zero duplicate HTTP clients: delegates model calls to `local_agent.brain.AeroBrain`
and offline heuristic decisions to `aero_core.decide.local`.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

from aero_core.decide import local as _local_decide

from .brain import AeroBrain, TASK_PROVIDER_ORDER
from .redaction import redact_text


class Role(str, Enum):
    SPEECH = "speech"
    BRAIN = "brain"
    VISION = "vision"
    DECIDE = "decide"
    MOTOR = "motor"
    VERIFY = "verify"


_ROLE_TO_TASK_TYPE: dict[Role, str] = {
    Role.SPEECH: "simple",
    Role.BRAIN: "general",
    Role.VISION: "vision",
    Role.DECIDE: "json",
    Role.MOTOR: "simple",
    Role.VERIFY: "json",
}

_MAX_LATENCY_SAMPLES = 200


@dataclass(slots=True)
class _ProviderStats:
    calls: int = 0
    successes: int = 0
    failures: int = 0
    rate_limits: int = 0
    ema_ms: float = 0.0
    latencies_ms: deque[float] = field(default_factory=lambda: deque(maxlen=_MAX_LATENCY_SAMPLES))
    last_error: str = ""
    last_ts: float = 0.0


class ProviderTelemetryLedger:
    """Thread-safe per-(role, provider) latency, error, and 429 quota ledger."""

    def __init__(self, *, ema_alpha: float = 0.25) -> None:
        self._alpha = max(0.05, min(0.9, float(ema_alpha)))
        self._lock = threading.Lock()
        self._stats: dict[tuple[str, str], _ProviderStats] = {}

    def record(
        self,
        role: Role | str,
        provider: str,
        *,
        ok: bool,
        latency_ms: float,
        rate_limited: bool = False,
        error: str = "",
    ) -> None:
        rk = role.value if isinstance(role, Role) else str(role or "brain").lower()
        pk = str(provider or "unknown").strip().lower()[:64]
        lat = max(0.0, float(latency_ms))
        now = time.time()
        with self._lock:
            st = self._stats.setdefault((rk, pk), _ProviderStats())
            st.calls += 1
            st.last_ts = now
            st.latencies_ms.append(lat)
            st.ema_ms = lat if st.ema_ms <= 0.0 else ((self._alpha * lat) + ((1.0 - self._alpha) * st.ema_ms))
            if ok:
                st.successes += 1
            else:
                st.failures += 1
                if rate_limited or "429" in (error or "") or "quota" in (error or "").lower():
                    st.rate_limits += 1
                st.last_error = redact_text(error, max_chars=120)

    def snapshot(self) -> dict[str, Any]:
        entries: list[dict[str, Any]] = []
        with self._lock:
            for (rk, pk), st in sorted(self._stats.items()):
                lats = sorted(st.latencies_ms)
                p50 = round(lats[len(lats) // 2], 1) if lats else 0.0
                p95 = round(lats[min(len(lats) - 1, int(len(lats) * 0.95))], 1) if lats else 0.0
                entries.append({
                    "role": rk,
                    "provider": pk,
                    "calls": st.calls,
                    "successes": st.successes,
                    "failures": st.failures,
                    "rate_limits": st.rate_limits,
                    "ema_ms": round(st.ema_ms, 1),
                    "p50_ms": p50,
                    "p95_ms": p95,
                    "last_error": st.last_error,
                })
        return {
            "entries": entries,
            "total_calls": sum(e["calls"] for e in entries),
            "total_failures": sum(e["failures"] for e in entries),
            "total_rate_limits": sum(e["rate_limits"] for e in entries),
        }


def should_escalate_to_vision(
    uia_labels: list[str] | tuple[str, ...] = (),
    ocr_text: str = "",
    *,
    target_query: str = "",
    force_vision: bool = False,
) -> tuple[bool, str]:
    """Gate expensive VLM calls: never escalate when UIA or OCR already covers the screen/target."""
    if force_vision:
        return True, "forced_by_caller"
    q = (target_query or "").strip().lower()
    if q:
        if any(q in str(lbl or "").lower() for lbl in uia_labels):
            return False, "resolved_by_uia"
        if q in str(ocr_text or "").lower():
            return False, "resolved_by_ocr"
        return True, "target_missing_in_uia_and_ocr"
    if any(str(lbl or "").strip() for lbl in uia_labels):
        return False, "uia_context_sufficient"
    if str(ocr_text or "").strip():
        return False, "ocr_context_sufficient"
    return True, "no_uia_or_ocr_text"


def decide_risk(label: str, context: str = "") -> dict[str, Any]:
    """Fast zero-network risk classifier reusing aero_core.decide.local multilingual regexes."""
    btn = (label or "").strip()
    ctx = (context or "").strip()
    norm_btn = _local_decide._INVISIBLE.sub("", btn)
    norm_ctx = _local_decide._INVISIBLE.sub("", ctx)
    conf_btn = norm_btn.lower().translate(_local_decide._LOOKALIKES)
    conf_ctx = norm_ctx.lower().translate(_local_decide._LOOKALIKES)

    def _is_risky(txt: str) -> bool:
        return bool(
            _local_decide.RISKY.search(txt)
            or _local_decide.RISKY_I18N.search(txt)
            or _local_decide.RISKY_I18N_PLAIN.search(txt)
        )

    btn_risky = _is_risky(norm_btn) or _is_risky(conf_btn)
    if _local_decide.BACKS_OUT.match(norm_btn) and not btn_risky:
        return {"risky": False, "level": "safe_backout", "reason": "backs_out_button", "llm_calls": 0}
    if btn_risky:
        return {"risky": True, "level": "high", "reason": "risky_button_label", "llm_calls": 0}
    if ctx and (_is_risky(norm_ctx) or _is_risky(conf_ctx)):
        return {"risky": True, "level": "high", "reason": "risky_dialog_context", "llm_calls": 0}
    if _local_decide.MILD.search(norm_btn):
        return {"risky": False, "level": "mild", "reason": "mild_action_label", "llm_calls": 0}
    return {"risky": False, "level": "low", "reason": "heuristic_clear", "llm_calls": 0}


def is_imperative_command(text: str) -> bool:
    """Fast zero-network check reusing aero_core.decide.local imperative cues."""
    s = _local_decide._INVISIBLE.sub("", (text or "").strip())
    return bool(
        _local_decide.IMPERATIVE.search(s)
        or _local_decide.IMPERATIVE_I18N.search(s)
        or _local_decide.IMPERATIVE_I18N_PLAIN.search(s)
    )


class RoleModelRouter:
    """Unified 6-role façade over AeroBrain + LocalDecider + telemetry ledger."""

    def __init__(
        self,
        brain: AeroBrain | None = None,
        *,
        ledger: ProviderTelemetryLedger | None = None,
    ) -> None:
        self.brain = brain if brain is not None else AeroBrain()
        self.ledger = ledger if ledger is not None else ProviderTelemetryLedger()

    def task_type_for(self, role: Role, override: str = "") -> str:
        if override and override in TASK_PROVIDER_ORDER:
            return override
        return _ROLE_TO_TASK_TYPE.get(role, "general")

    def provider_order(self, role: Role, *, task_type: str = "", for_vision: bool = False) -> list[str]:
        tt = self.task_type_for(role, task_type)
        return self.brain._provider_order(task_type=tt, allow_fallback=None, for_vision=for_vision or role == Role.VISION)

    def ask_role(
        self,
        role: Role,
        prompt: str,
        *,
        system: str = "",
        image_png: bytes | None = None,
        task_type: str = "",
        max_tokens: int = 420,
        timeout_s: float = 15.0,
        uia_labels: list[str] | tuple[str, ...] = (),
        ocr_text: str = "",
        force_vision: bool = False,
    ) -> dict[str, Any]:
        """Dispatch a role-typed call with automatic Vision escalation gating and telemetry."""
        if role == Role.MOTOR:
            return {"ok": False, "role": role.value, "skipped": True, "reason": "motor_is_deterministic", "text": ""}
        if role == Role.VISION:
            need_v, v_why = should_escalate_to_vision(uia_labels, ocr_text, force_vision=force_vision)
            if not need_v:
                self.ledger.record(role, "uia_ocr_shortcircuit", ok=True, latency_ms=0.0)
                return {"ok": True, "role": role.value, "skipped_vlm": True, "reason": v_why, "text": ""}

        tt = self.task_type_for(role, task_type)
        t0 = time.perf_counter()
        rep = self.brain.ask_text(
            prompt,
            system=system,
            image_png=image_png if role == Role.VISION else None,
            task_type=tt,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        prov_lbl = f"{rep.provider}:{rep.model}" if (rep.provider and rep.model) else (rep.provider or "none")
        self.ledger.record(
            role,
            prov_lbl,
            ok=rep.ok,
            latency_ms=elapsed_ms,
            rate_limited=("429" in (rep.error or "")),
            error=rep.error or "",
        )
        return {
            "ok": rep.ok,
            "role": role.value,
            "provider": rep.provider,
            "model": rep.model,
            "text": rep.text,
            "error": redact_text(rep.error or "", max_chars=200),
            "latency_ms": round(elapsed_ms, 1),
        }

    def status_snapshot(self) -> dict[str, Any]:
        cfg = self.brain.load_config()
        return {
            "mode": cfg.get("mode", "auto"),
            "cooldowns": self.brain.active_cooldowns(),
            "roles": {
                r.value: self.provider_order(r) if r != Role.MOTOR else ["deterministic_router"]
                for r in Role
            },
            "ledger": self.ledger.snapshot(),
        }
