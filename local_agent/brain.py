"""Multi-brain AI provider manager for Aero: Auto fallback, OpenRouter, Gemini, and Local Ollama."""

from __future__ import annotations

import atexit
import base64
import io
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
import uuid
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, MutableMapping

import httpx

from . import resources
from .atomic_config import atomic_write_json, atomic_write_text

def get_home_dir() -> Path:
    """Resolve Aero home dynamically from AERO_HOME (default ~/.aero)."""
    raw = (os.environ.get("AERO_HOME") or "").strip()
    return Path(raw) if raw else (Path.home() / ".aero")


DEFAULT_HOME_DIR = get_home_dir()
DEFAULT_ENV_PATH = DEFAULT_HOME_DIR / ".env"
DEFAULT_CONFIG_PATH = DEFAULT_HOME_DIR / "brain.json"

VALID_MODES = ("auto", "ollama", "gemini", "openrouter", "groq", "openai")
TASK_PROVIDER_ORDER: dict[str, tuple[str, ...]] = {
    "simple": ("groq", "gemini", "openrouter", "openai", "ollama"),
    "summarize": ("groq", "gemini", "openrouter", "openai", "ollama"),
    "coding": ("gemini", "groq", "openai", "openrouter", "ollama"),
    "reasoning": ("gemini", "openai", "openrouter", "groq", "ollama"),
    "vision": ("gemini", "openai", "openrouter", "ollama"),  # Groq chat is text-only
    "json": ("groq", "gemini", "openrouter", "openai", "ollama"),
    "general": ("gemini", "groq", "openrouter", "openai", "ollama"),
}
KEY_MAP = {
    "gemini": "GEMINI_API_KEY",
    "google": "GEMINI_API_KEY",
    "GEMINI_API_KEY": "GEMINI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "OPENROUTER_API_KEY": "OPENROUTER_API_KEY",
    "groq": "GROQ_API_KEY",
    "GROQ_API_KEY": "GROQ_API_KEY",
    "openai": "OPENAI_API_KEY",
    "OPENAI_API_KEY": "OPENAI_API_KEY",
}

DEFAULT_CONFIG: dict[str, str] = {
    "mode": "auto",
    "cloud_first": "gemini",
    "ollama_model": "qwen3.5:2b",
    "ollama_vlm_model": "",
    "gemini_model": "gemini-2.5-flash-lite",
    "openrouter_model": "openrouter/free",
    "groq_model": "qwen/qwen3.8-27b",
    "groq_stt_model": "whisper-large-v3-turbo",
    "openai_model": "gpt-4o-mini",
    "ollama_url": "http://127.0.0.1:11434/api/chat",
}
GROQ_CHAT_FALLBACK_MODELS: tuple[str, ...] = ("openai/gpt-oss-20b", "openai/gpt-oss-120b")

_GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"
_OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
_GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
_GROQ_STT_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
_OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"

# Backward-compatible export delegating canonical redaction to local_agent.redaction.
from .redaction import (
    _AUTH_HEADER_RE as _REDACT_AUTH_HEADER_RE,
    _BEARER_RE as _REDACT_BEARER_RE,
    _PROVIDER_TOKEN_RE as _REDACT_PROVIDER_TOKEN_RE,
    redact_text as _redact_text,
)

# Handle bare "--header Name: value" as well as quoted forms (used by memory.py & legacy callers).
_HEADER_FLAG_PAIR_RE = re.compile(
    r'(?i)--header(?:=|\s+)(?:"[^"]*"|\'[^\']*\'|[^\s:=]+[:=]\s*\S+|\S+)'
)


def _strip_global_i(pattern: str) -> str:
    return pattern.replace("(?i)", "")


_SECRET_RE = re.compile(
    "|".join(
        f"(?:{_strip_global_i(p.pattern)})"
        for p in (_HEADER_FLAG_PAIR_RE, _REDACT_AUTH_HEADER_RE, _REDACT_BEARER_RE, _REDACT_PROVIDER_TOKEN_RE)
    ),
    re.I,
)


@dataclass(slots=True)
class BrainReply:
    ok: bool
    text: str
    provider: str = ""
    model: str = ""
    error: str = ""
    last_task_type: str = ""
    last_model_used: str = ""
    truncated: bool = False
    finish_reason: str = ""


def parse_dotenv(text: str) -> dict[str, str]:
    """Parse simple KEY=VALUE lines from a .env file."""
    out: dict[str, str] = {}
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.lower().startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        key = k.strip()
        if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", key):
            continue
        val = v.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
            val = val[1:-1]
        out[key] = val
    return out


def load_dotenv(
    env_path: Path = DEFAULT_ENV_PATH,
    *,
    environ: MutableMapping[str, str] | None = None,
    override: bool = False,
) -> dict[str, str]:
    """Read entries from env_path and populate missing keys in environ."""
    env = os.environ if environ is None else environ
    if not env_path.exists():
        return {}
    try:
        parsed = parse_dotenv(env_path.read_text(encoding="utf-8"))
    except OSError:
        return {}
    for k, v in parsed.items():
        if v and (override or not env.get(k)):
            env[k] = v
    return parsed


def save_env_key(
    provider_or_var: str,
    value: str,
    *,
    env_path: Path = DEFAULT_ENV_PATH,
    environ: MutableMapping[str, str] | None = None,
    allow_custom: bool = False,
) -> tuple[str, Path]:
    """Persist an API key safely into ~/.aero/.env and update environ."""
    raw_name = (provider_or_var or "").strip()
    var_name = KEY_MAP.get(raw_name, "") or KEY_MAP.get(raw_name.lower(), "")
    if not var_name and allow_custom and _is_allowed_custom_env_var(raw_name):
        var_name = raw_name
    if not var_name:
        raise ValueError(f"Unknown key provider '{provider_or_var}'. Use gemini, groq, openrouter, or openai.")
    clean_val = (value or "").strip().strip("'\"")
    if not clean_val or any(ch.isspace() for ch in clean_val):
        raise ValueError("API key cannot be empty or contain spaces.")
    if not clean_val.isascii() or any(ord(ch) < 33 or ord(ch) > 126 for ch in clean_val):
        raise ValueError("API key must contain only printable ASCII characters (no Hindi/Unicode or control chars).")
    if not allow_custom:
        if len(clean_val) < 12:
            raise ValueError(f"API key for {var_name} looks too short ({len(clean_val)} chars).")
        if var_name == "OPENROUTER_API_KEY" and not clean_val.startswith("sk-or-"):
            raise ValueError("OpenRouter API keys start with 'sk-or-'. Please copy the full key from openrouter.ai/keys.")
        if var_name == "GROQ_API_KEY" and not clean_val.startswith("gsk_"):
            raise ValueError("Groq API keys start with 'gsk_'. Please copy the full key from console.groq.com/keys.")
        if var_name == "GEMINI_API_KEY" and not clean_val.startswith(("AIza", "AQ.")):
            raise ValueError("Gemini API keys start with 'AIza' or 'AQ.'. Please copy the full key from aistudio.google.com/apikey.")
        if var_name == "OPENAI_API_KEY" and not clean_val.startswith("sk-"):
            raise ValueError("OpenAI API keys start with 'sk-'. Please copy the full key from platform.openai.com/api-keys.")

    env_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    if env_path.exists():
        lines = env_path.read_text(encoding="utf-8").splitlines()

    updated = False
    new_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            k = stripped.split("=", 1)[0].strip()
            if k == var_name:
                new_lines.append(f"{var_name}={clean_val}")
                updated = True
                continue
        new_lines.append(line)
    if not updated:
        new_lines.append(f"{var_name}={clean_val}")

    def _validate_env_text(raw: str) -> tuple[bool, str]:
        return (True, "ok") if (raw.strip() == "" or "=" in raw) else (False, "Invalid .env format.")

    ok_w, err_w = atomic_write_text(env_path, "\n".join(new_lines) + "\n", validator=_validate_env_text, keep_backup=True)
    if not ok_w:
        raise OSError(err_w)
    env = os.environ if environ is None else environ
    env[var_name] = clean_val
    return var_name, env_path


_CUSTOM_NAME_RE = re.compile(r"^[a-z][a-z0-9_-]{1,24}$")
_CUSTOM_ENV_RE = re.compile(r"^[A-Z][A-Z0-9_]{1,55}(?:_API_KEY|_KEY|_TOKEN)$")
_CUSTOM_ENV_DENY_PREFIXES = (
    "AWS_",
    "AZURE_",
    "GITHUB_",
    "GH_",
    "TELEGRAM_",
    "STRIPE_",
    "DATABASE_",
    "POSTGRES_",
    "DB_",
)
_CUSTOM_ENV_DENY_EXACT = frozenset({"SECRET_KEY", "PRIVATE_KEY", "SESSION_TOKEN", "AUTH_TOKEN"})


def _is_allowed_custom_env_var(env_var: str) -> bool:
    name = (env_var or "").strip()
    if not _CUSTOM_ENV_RE.match(name):
        return False
    if name in _CUSTOM_ENV_DENY_EXACT:
        return False
    if name.startswith(_CUSTOM_ENV_DENY_PREFIXES):
        return False
    return True
_BUILTIN_PROVIDERS = frozenset({"auto", "ollama", "gemini", "groq", "openrouter", "openai"})


def _normalize_custom_base_url(url: str, *, protocol: str = "openai-compatible") -> str:
    clean = (url or "").strip().rstrip("/")
    low = clean.lower()
    if low.startswith("https://"):
        pass
    elif low.startswith(("http://127.0.0.1", "http://localhost", "http://[::1]")):
        pass
    else:
        raise ValueError("Custom API base URL must use https:// (or http://localhost / http://127.0.0.1 for local models).")
    if any(ch.isspace() for ch in clean):
        raise ValueError("Custom API base URL cannot contain whitespace.")
    proto = (protocol or "openai-compatible").strip().lower()
    if proto == "anthropic":
        if not low.endswith("/messages"):
            clean = f"{clean}/messages"
    elif not low.endswith("/chat/completions"):
        clean = f"{clean}/chat/completions"
    return clean


def remove_env_key(
    provider_or_var: str,
    *,
    env_path: Path = DEFAULT_ENV_PATH,
    environ: MutableMapping[str, str] | None = None,
) -> tuple[bool, str]:
    """Remove a built-in or custom API key from ~/.aero/.env and environ cleanly."""
    raw_name = (provider_or_var or "").strip()
    var_name = KEY_MAP.get(raw_name, "") or KEY_MAP.get(raw_name.lower(), "")
    if not var_name and _CUSTOM_ENV_RE.match(raw_name):
        var_name = raw_name
    if not var_name:
        raise ValueError(f"Unknown key provider or env var '{provider_or_var}'.")

    removed = False
    if env_path.exists():
        lines = env_path.read_text(encoding="utf-8").splitlines()
        new_lines: list[str] = []
        for line in lines:
            stripped = line.strip()
            if stripped and not stripped.startswith("#") and "=" in stripped:
                k = stripped.split("=", 1)[0].strip()
                if k == var_name:
                    removed = True
                    continue
            new_lines.append(line)
        if removed:
            content = ("\n".join(new_lines) + "\n") if new_lines else ""
            ok_w, err_w = atomic_write_text(env_path, content, keep_backup=True)
            if not ok_w:
                raise OSError(err_w)
    env = os.environ if environ is None else environ
    if var_name in env:
        env.pop(var_name, None)
        removed = True
    return removed, var_name


def scrub_secrets(text: str, extra: tuple[str, ...] = ()) -> str:
    """Remove API keys or known token patterns using canonical local_agent.redaction."""
    out = _HEADER_FLAG_PAIR_RE.sub("***", text or "")
    return _redact_text(out, extra)


def _pcm_to_wav(pcm: bytes, rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(rate or 16000))
        w.writeframes(pcm)
    return buf.getvalue()


def extract_json_object(raw: str) -> dict[str, Any] | None:
    """Parse a JSON dict from plain text or fenced markdown output."""
    txt = (raw or "").strip()
    if not txt:
        return None
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*", "", txt, flags=re.I)
        txt = re.sub(r"\s*```$", "", txt).strip()
    try:
        parsed = json.loads(txt)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        pass
    m = re.search(r"\{.*\}", txt, re.S)
    if not m:
        return None
    try:
        parsed = json.loads(m.group(0))
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


_HTTP_CLIENT: httpx.Client | None = None
_HTTP_CLIENT_LOCK = threading.Lock()


def _get_http_client() -> httpx.Client:
    """Return one shared keep-alive httpx.Client for all AeroBrain cloud/Ollama calls."""
    global _HTTP_CLIENT
    with _HTTP_CLIENT_LOCK:
        if _HTTP_CLIENT is None or _HTTP_CLIENT.is_closed:
            _HTTP_CLIENT = httpx.Client(
                follow_redirects=False,
                headers={"User-Agent": "Aero/1.0"},
                limits=httpx.Limits(max_connections=8, max_keepalive_connections=4),
            )
        return _HTTP_CLIENT


def close_http_client() -> None:
    """Close the shared httpx.Client cleanly at exit or in tests."""
    global _HTTP_CLIENT
    with _HTTP_CLIENT_LOCK:
        if _HTTP_CLIENT is not None:
            try:
                _HTTP_CLIENT.close()
            except Exception:
                pass
            _HTTP_CLIENT = None


atexit.register(close_http_client)


_TRANSIENT_RETRY_CODES = frozenset({429, 503})
_MAX_TRANSIENT_RETRY_SLEEP_S = 2.0


def _compute_ollama_num_ctx(prompt: str, system: str = "", tools: Any = None, *, base: int = 2048) -> int:
    """Estimate dynamic Ollama num_ctx from prompt+tools size.

    Keeps short prompts at 2048 tokens for low-RAM efficiency while scaling
    larger prompts/tool payloads into [4096, 16384] (capped at 8192 under low RAM).
    """
    chars = len(prompt or "") + len(system or "")
    if tools:
        try:
            chars += len(json.dumps(tools, ensure_ascii=False))
        except Exception:
            chars += 2048
    est_tokens = (chars // 3) + 512
    if est_tokens <= int(base):
        return int(base)
    cap = 16384
    try:
        snap = resources.get_resource_snapshot()
        if snap.ram_total_mb > 0 and snap.ram_avail_mb < 2200:
            cap = 8192
    except Exception:
        pass
    target = max(4096, est_tokens + 512)
    rounded = ((target + 1023) // 1024) * 1024
    return max(4096, min(cap, rounded))


def _parse_http_retry_after_header(value: str | None) -> float | None:
    """Parse HTTP Retry-After header (numeric seconds or HTTP-date)."""
    raw = (value or "").strip()
    if not raw:
        return None
    try:
        secs = float(raw)
        return max(0.0, min(3600.0, secs)) if secs >= 0 else None
    except ValueError:
        pass
    try:
        from email.utils import parsedate_to_datetime

        dt = parsedate_to_datetime(raw)
        if dt is None:
            return None
        delta = dt.timestamp() - time.time()
        return max(0.0, min(3600.0, delta))
    except Exception:
        return None


def _http_post_raw(
    url: str,
    headers: dict[str, str],
    body: bytes,
    *,
    timeout_s: float = 12.0,
    secrets: tuple[str, ...] = (),
) -> tuple[int, dict[str, Any] | None, str]:
    hdrs = {"User-Agent": "Aero/1.0", **headers}
    code = 0
    try:
        client = _get_http_client()
        resp = client.post(url, content=body, headers=hdrs, timeout=timeout_s)
        code = int(resp.status_code)
        raw = resp.text
        if code >= 400:
            ra_hdr = resp.headers.get("retry-after") if getattr(resp, "headers", None) else None
            ra_s = _parse_http_retry_after_header(ra_hdr)
            ra_note = f" [Retry-After: {ra_s:.1f}s]" if ra_s is not None else ""
            msg = scrub_secrets(f"HTTP {code}: {raw[:240] or resp.reason_phrase}{ra_note}", secrets)
            return code, None, msg
        return code, json.loads(raw), ""
    except json.JSONDecodeError:
        return code, None, "invalid JSON response"
    except httpx.HTTPStatusError as exc:
        code = int(exc.response.status_code)
        err_body = (exc.response.text or "")[:240]
        ra_hdr = exc.response.headers.get("retry-after") if getattr(exc.response, "headers", None) else None
        ra_s = _parse_http_retry_after_header(ra_hdr)
        ra_note = f" [Retry-After: {ra_s:.1f}s]" if ra_s is not None else ""
        msg = scrub_secrets(f"HTTP {code}: {err_body or exc.response.reason_phrase}{ra_note}", secrets)
        return code, None, msg
    except Exception as exc:
        return 0, None, scrub_secrets(f"{type(exc).__name__}: {exc}".strip(": "), secrets)


def _http_post_json(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    *,
    timeout_s: float = 12.0,
    secrets: tuple[str, ...] = (),
) -> tuple[int, dict[str, Any] | None, str]:
    return _http_post_raw(
        url, headers, json.dumps(payload).encode("utf-8"), timeout_s=timeout_s, secrets=secrets
    )


def _http_post_multipart(
    url: str,
    headers: dict[str, str],
    fields: dict[str, str],
    file_field: tuple[str, str, bytes, str],
    *,
    timeout_s: float = 12.0,
    secrets: tuple[str, ...] = (),
) -> tuple[int, dict[str, Any] | None, str]:
    boundary = f"----AeroForm{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    for k, v in fields.items():
        chunks.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode("utf-8")
        )
    fname, field_name, fbytes, mime = file_field
    chunks.append(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"{field_name}\"; filename=\"{fname}\"\r\n"
        f"Content-Type: {mime}\r\n\r\n".encode("utf-8")
    )
    chunks.append(fbytes)
    chunks.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    hdrs = {"Content-Type": f"multipart/form-data; boundary={boundary}", **headers}
    return _http_post_raw(url, hdrs, b"".join(chunks), timeout_s=timeout_s, secrets=secrets)


# Shared English/Hindi/Hinglish STT vocabulary hint across cloud (Groq) and local Whisper prompts.
STT_VOCAB_PROMPT = (
    "Hey Aero. Antigravity, Antigravity IDE, Open Chrome, Close Chrome, Open VS Code, Open WhatsApp, "
    "Close WhatsApp, Brave, Edge, Spotify, Telegram, Notepad, VLC, YouTube, LinkedIn, Naukri, Indeed, "
    "AutoCAD, Excel, Power BI, Python, SQL, AutoApply, data analyst, Gemini, ChatGPT, Claude, Perplexity, "
    "Camera, recording, brightness 50%, volume 60%, go to sleep, stop listening, open karo, band karo, "
    "awaz kam karo, niche scroll karo, message bhejo, screenshot, screen shot, स्क्रीनशॉट, send mat karo, local save, "
    "Excel report banao, Hindi mein jawab do, screen padho."
)


class AeroBrain:
    """Unified multi-provider brain supporting Gemini, OpenRouter, and local Ollama."""

    def __init__(
        self,
        *,
        env_path: Path | None = None,
        config_path: Path | None = None,
        environ: MutableMapping[str, str] | None = None,
        mode: str | None = None,
        model_override: str | None = None,
        on_llm_timing: Callable[[dict[str, Any]], None] | None = None,
        vault_backend: Any | None = None,
    ) -> None:
        self.environ: MutableMapping[str, str] = os.environ if environ is None else environ
        self._vault_backend = vault_backend
        env_home = (self.environ.get("AERO_HOME") or "").strip()
        home_dir = Path(env_home) if env_home else DEFAULT_HOME_DIR
        self.env_path = env_path or (home_dir / ".env" if env_home else DEFAULT_ENV_PATH)
        self.config_path = config_path or (home_dir / "brain.json" if env_home else DEFAULT_CONFIG_PATH)
        self._fixed_mode = mode if mode in VALID_MODES else None
        self._model_override = (model_override or "").strip() or None
        self._on_llm_timing = on_llm_timing
        self._state_lock = threading.RLock()
        self._cooldown_until: dict[str, float] = {}
        self._model_cooldown_until: dict[tuple[str, str], float] = {}
        self._last_attempts: list[tuple[str, str]] = []
        self.last_http_attempts: list[dict[str, Any]] = []
        self.last_all_failed: bool = False
        self.last_error_summary: str = ""
        self.last_call_count: int = 0
        self._telemetry_ledger: Any = None
        self._usage_stats: dict[str, Any] = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "estimated_cost_usd": 0.0,
            "by_provider": {},
        }
        load_dotenv(self.env_path, environ=self.environ, override=False)

    def _is_cooled_down(self, provider: str, model: str | None = None) -> bool:
        with self._state_lock:
            now = time.monotonic()
            if now < float(self._cooldown_until.get(provider, 0.0)):
                return True
            if model:
                return now < float(self._model_cooldown_until.get((provider, model), 0.0))
            return False

    def _cooldown_remaining_s(self, provider: str, model: str | None = None) -> int:
        with self._state_lock:
            until = float(self._cooldown_until.get(provider, 0.0))
            if model:
                until = max(until, float(self._model_cooldown_until.get((provider, model), 0.0)))
            return max(1, int(round(until - time.monotonic())))

    def _reset_attempts(self) -> None:
        with self._state_lock:
            self._last_attempts = []
            self.last_http_attempts = []

    def _append_attempt(self, provider: str, tag: str) -> None:
        with self._state_lock:
            self._last_attempts.append((provider, tag))

    def snapshot_attempts(self) -> list[tuple[str, str]]:
        """Return a thread-safe copy of the most recent provider attempt tags."""
        with self._state_lock:
            return list(self._last_attempts)

    def _snapshot_attempts(self) -> list[tuple[str, str]]:
        return self.snapshot_attempts()

    @staticmethod
    def _extract_inference_ms(provider: str, data: dict[str, Any] | None) -> float:
        if not isinstance(data, dict):
            return 0.0
        if provider == "ollama":
            eval_ns = data.get("eval_duration")
            prompt_ns = data.get("prompt_eval_duration")
            if isinstance(eval_ns, (int, float)) or isinstance(prompt_ns, (int, float)):
                return max(0.0, (float(eval_ns or 0.0) + float(prompt_ns or 0.0)) / 1_000_000.0)
            tot_ns = data.get("total_duration")
            if isinstance(tot_ns, (int, float)):
                return max(0.0, float(tot_ns) / 1_000_000.0)
        usage = data.get("usage")
        if isinstance(usage, dict):
            tot_s = usage.get("total_time")
            if isinstance(tot_s, (int, float)):
                return max(0.0, float(tot_s) * 1000.0)
            comp_s = usage.get("completion_time")
            prompt_s = usage.get("prompt_time")
            if isinstance(comp_s, (int, float)) or isinstance(prompt_s, (int, float)):
                return max(0.0, (float(comp_s or 0.0) + float(prompt_s or 0.0)) * 1000.0)
        return 0.0

    def _record_http_attempt(
        self,
        *,
        provider: str,
        model: str,
        status_code: int | None,
        error_cat: str,
        transport_ms: float,
        inference_ms: float,
    ) -> None:
        entry: dict[str, Any] = {
            "provider": str(provider),
            "model": str(model),
            "status_code": int(status_code) if status_code and int(status_code) > 0 else None,
            "error_cat": str(error_cat),
            "transport_ms": round(max(0.0, float(transport_ms)), 3),
            "inference_ms": round(max(0.0, float(inference_ms)), 3),
        }
        with self._state_lock:
            self.last_http_attempts.append(entry)
            cb = self._on_llm_timing
        if cb is not None:
            try:
                cb(dict(entry))
            except Exception:
                pass

    def attach_telemetry_ledger(self, ledger: Any) -> None:
        """Attach a ProviderTelemetryLedger for optional latency-aware auto ordering."""
        with self._state_lock:
            self._telemetry_ledger = ledger

    @staticmethod
    def _estimate_cost_usd(provider: str, model: str, prompt_tokens: int, completion_tokens: int) -> float:
        p = (provider or "").strip().lower()
        if p == "ollama" or p.startswith("custom:"):
            return 0.0
        # Conservative public list rates per 1M tokens (0 for free/local tiers).
        rates: dict[str, tuple[float, float]] = {
            "openai": (0.15, 0.60),
            "gemini": (0.10, 0.40),
            "groq": (0.05, 0.10),
            "openrouter": (0.0, 0.0) if "free" in (model or "").lower() else (0.15, 0.60),
        }
        in_rate, out_rate = rates.get(p, (0.0, 0.0))
        return ((max(0, prompt_tokens) * in_rate) + (max(0, completion_tokens) * out_rate)) / 1_000_000.0

    def _record_usage(self, provider: str, model: str, data: dict[str, Any] | None) -> None:
        if not isinstance(data, dict):
            return
        pt = ct = 0
        usage = data.get("usage")
        if isinstance(usage, dict):
            pt = int(usage.get("prompt_tokens") or 0)
            ct = int(usage.get("completion_tokens") or 0)
        um = data.get("usageMetadata")
        if isinstance(um, dict):
            pt = pt or int(um.get("promptTokenCount") or 0)
            ct = ct or int(um.get("candidatesTokenCount") or 0)
        if provider == "ollama":
            pt = pt or int(data.get("prompt_eval_count") or 0)
            ct = ct or int(data.get("eval_count") or 0)
        cost = self._estimate_cost_usd(provider, model, pt, ct)
        with self._state_lock:
            self._usage_stats["prompt_tokens"] += max(0, pt)
            self._usage_stats["completion_tokens"] += max(0, ct)
            self._usage_stats["total_tokens"] += max(0, pt) + max(0, ct)
            self._usage_stats["estimated_cost_usd"] = round(float(self._usage_stats["estimated_cost_usd"]) + cost, 8)
            bp = self._usage_stats["by_provider"].setdefault(
                provider, {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "estimated_cost_usd": 0.0}
            )
            bp["calls"] += 1
            bp["prompt_tokens"] += max(0, pt)
            bp["completion_tokens"] += max(0, ct)
            bp["estimated_cost_usd"] = round(float(bp["estimated_cost_usd"]) + cost, 8)

    def usage_snapshot(self) -> dict[str, Any]:
        """Return a thread-safe copy of per-session token and estimated-cost tracking."""
        with self._state_lock:
            return {
                "prompt_tokens": int(self._usage_stats["prompt_tokens"]),
                "completion_tokens": int(self._usage_stats["completion_tokens"]),
                "total_tokens": int(self._usage_stats["total_tokens"]),
                "estimated_cost_usd": float(self._usage_stats["estimated_cost_usd"]),
                "by_provider": {k: dict(v) for k, v in self._usage_stats["by_provider"].items()},
            }

    def _reorder_by_telemetry(self, chain: list[str]) -> list[str]:
        """Reorder healthy configured providers by EMA latency & error rate when ledger has data."""
        with self._state_lock:
            ledger = self._telemetry_ledger
        if ledger is None or len(chain) <= 1:
            return chain
        try:
            snap = ledger.snapshot()
            entries = snap.get("entries") or []
        except Exception:
            return chain
        if not entries:
            return chain
        stats_by_prov: dict[str, tuple[float, float, int]] = {}
        for e in entries:
            pv_raw = str(e.get("provider") or "").lower()
            pv = pv_raw if pv_raw.startswith("custom:") else pv_raw.split(":", 1)[0]
            calls = int(e.get("calls") or 0)
            if calls <= 0:
                continue
            err_rate = float(e.get("failures") or 0) / calls
            ema = float(e.get("ema_ms") or 0.0)
            prev = stats_by_prov.get(pv)
            if prev is None or calls > prev[2]:
                stats_by_prov[pv] = (err_rate, ema, calls)
        if not any(p in stats_by_prov for p in chain):
            return chain
        # Preserve original order for ties or providers with no ledger history; keep ollama last when cloud exists.
        non_ollama = [p for p in chain if p != "ollama"]
        has_ollama = "ollama" in chain
        idx_map = {p: i for i, p in enumerate(non_ollama)}

        def _score(p: str) -> tuple[int, float, int]:
            st = stats_by_prov.get(p)
            if st is None:
                return (1, 0.0, idx_map[p])
            err_rate, ema, _ = st
            if err_rate >= 0.5:
                return (2, ema, idx_map[p])
            return (0, ema, idx_map[p])

        reordered = sorted(non_ollama, key=_score)
        if has_ollama:
            reordered.append("ollama")
        return reordered

    def _post_json_timed(
        self,
        *,
        provider: str,
        model: str,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout_s: float = 12.0,
        secrets: tuple[str, ...] = (),
        retry_transient: bool = True,
    ) -> tuple[int, dict[str, Any] | None, str]:
        t0 = time.perf_counter()
        code, data, err = _http_post_json(url, headers, payload, timeout_s=timeout_s, secrets=secrets)
        if retry_transient and code in _TRANSIENT_RETRY_CODES:
            ra_s = self._parse_retry_after_s(err)
            # Only retry synchronously for short transient waits (cap at 2s).
            if ra_s is None or ra_s <= _MAX_TRANSIENT_RETRY_SLEEP_S:
                wait_s = min(_MAX_TRANSIENT_RETRY_SLEEP_S, 0.25 if ra_s is None else max(0.05, ra_s))
                time.sleep(wait_s)
                code, data, err = _http_post_json(url, headers, payload, timeout_s=timeout_s, secrets=secrets)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        inf_ms = self._extract_inference_ms(provider, data)
        # Emit disjoint transport (network/TTFT wait) vs server inference ms to match MissionEngine clocks.
        transport_ms = max(0.0, wall_ms - inf_ms)
        err_cat = "" if (not err and data is not None) else self.classify_provider_error(err or f"HTTP {code}")
        self._record_http_attempt(
            provider=provider,
            model=model,
            status_code=code if code and int(code) > 0 else None,
            error_cat=err_cat,
            transport_ms=transport_ms,
            inference_ms=inf_ms,
        )
        if not err and data is not None:
            self._record_usage(provider, model, data)
        return code, data, err

    @staticmethod
    def _groq_models(cfg: dict[str, str]) -> list[str]:
        primary = cfg["groq_model"]
        models = [primary]
        for alt in GROQ_CHAT_FALLBACK_MODELS:
            if alt and alt != primary and alt not in models:
                models.append(alt)
        return models

    @staticmethod
    def _parse_retry_after_s(error: str, retry_after_header: str | None = None) -> float | None:
        if retry_after_header is not None:
            hdr_val = _parse_http_retry_after_header(retry_after_header)
            if hdr_val is not None:
                return max(0.0, min(3600.0, hdr_val))
        txt = error or ""
        m_hdr = re.search(r"retry-after\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*s?\b", txt, re.I)
        if m_hdr:
            secs_h = float(m_hdr.group(1))
            if secs_h >= 0:
                return max(0.0, min(3600.0, secs_h))
        m_date = re.search(r"retry-after\s*[:=]\s*([A-Za-z]{3},\s+[^\]\r\n]+GMT)", txt, re.I)
        if m_date:
            hdr_dt = _parse_http_retry_after_header(m_date.group(1))
            if hdr_dt is not None:
                return max(0.0, min(3600.0, hdr_dt))
        m = re.search(r"try\s+again\s+in\s+(?:(\d+)h)?(?:(\d+)m)?(?:(\d+(?:\.\d+)?)s)?", txt, re.I)
        if not m or not any(m.groups()):
            return None
        hours = float(m.group(1) or 0)
        mins = float(m.group(2) or 0)
        secs = float(m.group(3) or 0)
        total = hours * 3600.0 + mins * 60.0 + secs
        if total <= 0:
            return None
        return max(30.0, min(3600.0, total))

    @staticmethod
    def classify_provider_error(error: str) -> str:
        """Classify a provider failure into a strict diagnostic category (404 != quota)."""
        low = (error or "").lower()
        if any(tok in low for tok in ("http 404", "model not found", "does not exist", "decommissioned")):
            return "model_not_found"
        if "http 401" in low or "http 403" in low:
            return "auth_rejected"
        if "quota" in low or "requests per day" in low or "rpd" in low or "http 402" in low or ("exceeded" in low and "429" in low):
            return "quota_exhausted"
        if "429" in low or "rate limit" in low:
            return "rate_limited"
        if any(
            tok in low
            for tok in (
                "0xc0000409",
                "cuda_host",
                "failed to allocate",
                "out of memory",
                "low ram",
                "low commit",
                "low vram",
                "llama-server startup failed",
            )
        ):
            return "ollama_oom"
        if "http 413" in low or "payload too large" in low or "request entity too large" in low:
            return "payload_too_large"
        if "http 400" in low:
            return "bad_request"
        if any(tok in low for tok in ("http 500", "http 502", "http 503", "http 504")):
            return "server_error"
        if any(tok in low for tok in ("no text returned", "empty ollama", "reasoning-only")):
            return "empty_output"
        if any(tok in low for tok in ("non-json", "invalid json", "json decode")):
            return "invalid_json"
        if any(tok in low for tok in ("timeout", "timed out", "connection", "unreachable", "refused")):
            return "ollama_unreachable"
        return "unknown"

    @staticmethod
    def _short_failure_tag(error: str) -> str:
        low = (error or "").lower()
        if "low ram" in low:
            return "Low RAM"
        if "low commit" in low:
            return "Low commit memory"
        if "low vram" in low:
            return "Low VRAM"
        if "not set" in low or "unavailable" in low:
            return "not configured"
        cat = AeroBrain.classify_provider_error(error)
        if cat == "model_not_found":
            return "model not found (HTTP 404)"
        if cat == "quota_exhausted":
            return "daily limit reached (HTTP 429)" if ("requests per day" in low or "rpd" in low) else "quota exhausted (HTTP 429)"
        if cat == "rate_limited":
            return "rate limited (HTTP 429)"
        if cat == "auth_rejected":
            return "auth/key rejected"
        if cat == "ollama_oom":
            return "out of memory (RAM/VRAM)"
        if cat == "payload_too_large":
            return "payload too large (HTTP 413)"
        if cat == "bad_request":
            return "bad request (HTTP 400)"
        if cat == "server_error":
            return "provider server error (HTTP 5xx)"
        if cat == "empty_output":
            return "empty output (reasoning-only/truncated)" if "reasoning-only" in low else "empty response"
        if cat == "invalid_json":
            return "invalid JSON output"
        if cat == "ollama_unreachable":
            return "timed out" if ("timeout" in low or "timed out" in low) else "unreachable"
        clean = " ".join((error or "failed").split())
        return clean[:80]

    def _compute_failure_cooldown_s(self, provider: str, error: str) -> float:
        err = error or ""
        low = err.lower()
        if "text-only" in low or "in cooldown" in low:
            return 0.0
        if provider == "ollama":
            cat = self.classify_provider_error(err)
            if cat == "ollama_oom":
                return 30.0
            if cat == "ollama_unreachable":
                return 20.0
            return 0.0
        if "http 401" in low or "http 403" in low or "http 404" in low:
            return 180.0
        if "http 429" in low or "http 402" in low or "quota" in low or "rate limit" in low:
            parsed = self._parse_retry_after_s(err)
            if parsed is not None:
                return parsed
            return 300.0 if ("quota" in low or "rpd" in low or "requests per day" in low or "http 402" in low) else 60.0
        if any(tok in low for tok in ("http 500", "http 502", "http 503", "http 504")):
            return 30.0
        if provider == "openrouter" and any(
            tok in low for tok in ("empty_output", "no text returned", "empty response", "empty openrouter")
        ):
            return 60.0
        return 0.0

    def _note_provider_failure(
        self,
        provider: str,
        error: str,
        *,
        model: str | None = None,
        exhausted: bool = False,
    ) -> None:
        dur = self._compute_failure_cooldown_s(provider, error)
        if dur <= 0.0:
            return
        until = time.monotonic() + dur
        cat = self.classify_provider_error(error)
        with self._state_lock:
            if model:
                self._model_cooldown_until[(provider, model)] = until
                if cat == "auth_rejected" or exhausted:
                    self._cooldown_until[provider] = until
            else:
                self._cooldown_until[provider] = until

    def _clear_cooldown(self, provider: str, *, model: str | None = None) -> None:
        with self._state_lock:
            self._cooldown_until.pop(provider, None)
            if model:
                self._model_cooldown_until.pop((provider, model), None)
            else:
                for key in [k for k in self._model_cooldown_until if k[0] == provider]:
                    self._model_cooldown_until.pop(key, None)

    def active_cooldowns(self) -> dict[str, int]:
        """Return {provider: remaining_seconds} for providers currently in cooldown."""
        now = time.monotonic()
        with self._state_lock:
            return {
                p: max(1, int(round(until - now)))
                for p, until in self._cooldown_until.items()
                if until > now
            }

    def clear_all_cooldowns(self) -> int:
        """Clear provider and per-model cooldowns explicitly; returns cleared entry count."""
        with self._state_lock:
            n = len(self._cooldown_until) + len(self._model_cooldown_until)
            self._cooldown_until.clear()
            self._model_cooldown_until.clear()
            return n

    def provider_health_summary(self) -> dict[str, Any]:
        """Return secret-free provider config, key presence, and active cooldowns."""
        cfg = self.load_config()
        cds = self.active_cooldowns()
        return {
            "mode": cfg["mode"],
            "cloud_first": cfg.get("cloud_first", ""),
            "providers": {
                "groq": {"configured": bool(self.get_key("groq")), "model": cfg["groq_model"], "fallbacks": list(GROQ_CHAT_FALLBACK_MODELS), "cooldown_s": cds.get("groq", 0)},
                "gemini": {"configured": bool(self.get_key("gemini")), "model": cfg["gemini_model"], "cooldown_s": cds.get("gemini", 0)},
                "openrouter": {"configured": bool(self.get_key("openrouter")), "model": cfg["openrouter_model"], "cooldown_s": cds.get("openrouter", 0)},
                "openai": {"configured": bool(self.get_key("openai")), "model": cfg["openai_model"], "cooldown_s": cds.get("openai", 0)},
                "ollama": {"configured": True, "model": cfg["ollama_model"], "vlm_model": cfg.get("ollama_vlm_model", ""), "url": cfg.get("ollama_url", DEFAULT_CONFIG["ollama_url"])},
            },
            "usage": self.usage_snapshot(),
        }

    def format_unavailable_reason(self, lang: str = "en") -> str:
        """Build an honest, secret-free user-facing message explaining why no AI provider answered."""
        parts = [f"{p}: {tag}" for p, tag in self.snapshot_attempts()]
        detail = "; ".join(parts) if parts else (self.last_error_summary or "no provider available")
        detail = scrub_secrets(detail, self._active_secrets())
        openrouter_missing = not self.get_key("openrouter")
        if lang == "hi":
            tip = "aero > /keys से मुफ़्त OpenRouter की जोड़ें या limit reset / VRAM खाली होने का इंतज़ार करें।" if openrouter_missing else "Limit reset होने या local Ollama चालू/VRAM खाली होने का इंतज़ार करें।"
            return f"अभी कोई AI मॉडल उपलब्ध नहीं है ({detail})। {tip}"
        if lang == "hinglish":
            tip = "aero > /keys se free OpenRouter key add karein ya limit reset / VRAM free hone ka wait karein." if openrouter_missing else "Limit reset hone ya local Ollama/VRAM free hone ka wait karein."
            return f"Abhi koi AI provider available nahi hai ({detail}). {tip}"
        tip = "Add a free OpenRouter key via `aero` -> `/keys`, wait for rate-limit reset, or check local Ollama/VRAM." if openrouter_missing else "Wait for rate-limit reset or check local Ollama/VRAM."
        return f"All AI providers are currently unavailable ({detail}). {tip}"

    def _load_raw_config_dict(self) -> dict[str, Any]:
        if not self.config_path.exists():
            return {}
        try:
            raw = json.loads(self.config_path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else {}
        except Exception:
            return {}

    def _sanitize_custom_providers(self, raw_map: Any) -> dict[str, dict[str, Any]]:
        if not isinstance(raw_map, dict):
            return {}
        out: dict[str, dict[str, Any]] = {}
        for name, item in raw_map.items():
            cname = str(name or "").strip().lower()
            if not _CUSTOM_NAME_RE.match(cname) or cname in _BUILTIN_PROVIDERS or not isinstance(item, dict):
                continue
            proto = str(item.get("protocol") or "openai-compatible").strip().lower()
            if proto not in {"openai-compatible", "anthropic"}:
                proto = "openai-compatible"
            try:
                base_url = _normalize_custom_base_url(str(item.get("base_url") or ""), protocol=proto)
            except ValueError:
                continue
            model = str(item.get("model") or "").strip()
            env_var = str(item.get("api_key_env") or "").strip()
            if not model or not _is_allowed_custom_env_var(env_var):
                continue
            entry_out: dict[str, Any] = {
                "name": cname,
                "base_url": base_url,
                "model": model,
                "api_key_env": env_var,
                "supports_vision": bool(item.get("supports_vision", False)),
                "enabled": bool(item.get("enabled", True)),
            }
            if proto != "openai-compatible":
                entry_out["protocol"] = proto
            out[cname] = entry_out
        return out

    def list_custom_providers(self) -> list[dict[str, Any]]:
        """Return configured OpenAI-compatible custom/multimodal providers with masked key status."""
        load_dotenv(self.env_path, environ=self.environ, override=False)
        raw_map = self._sanitize_custom_providers(self._load_raw_config_dict().get("custom_providers"))
        rows: list[dict[str, Any]] = []
        for cname, info in sorted(raw_map.items()):
            rows.append({**info, "key_set": bool((self.environ.get(info["api_key_env"]) or "").strip())})
        return rows

    def _custom_providers_map(self) -> dict[str, dict[str, Any]]:
        return self._sanitize_custom_providers(self._load_raw_config_dict().get("custom_providers"))

    def add_custom_provider(
        self,
        name: str,
        base_url: str,
        model: str,
        *,
        api_key_env: str = "",
        supports_vision: bool = False,
        api_key: str | None = None,
        protocol: str = "openai-compatible",
    ) -> dict[str, Any]:
        """Register an OpenAI-compatible or Anthropic BYO API endpoint (key stored in .env only)."""
        cname = (name or "").strip().lower()
        if not _CUSTOM_NAME_RE.match(cname) or cname in _BUILTIN_PROVIDERS:
            raise ValueError(f"Invalid custom provider name '{name}'. Use lowercase letters/digits/-/_ (not a built-in name).")
        proto = (protocol or "openai-compatible").strip().lower()
        if proto not in {"openai-compatible", "anthropic"}:
            raise ValueError(f"Unsupported protocol '{protocol}'. Choose 'openai-compatible' or 'anthropic'.")
        clean_url = _normalize_custom_base_url(base_url, protocol=proto)
        clean_model = (model or "").strip()
        if not clean_model or any(ch.isspace() for ch in clean_model):
            raise ValueError("Model name cannot be empty or contain spaces.")
        env_var = (api_key_env or f"{re.sub(r'[^A-Z0-9]+', '_', cname.upper())}_API_KEY").strip()
        if not _is_allowed_custom_env_var(env_var):
            raise ValueError(f"Disallowed or invalid env variable name '{env_var}'. Use a non-reserved UPPER_SNAKE_CASE *_API_KEY/_KEY/_TOKEN.")
        if api_key is not None and api_key.strip():
            save_env_key(env_var, api_key.strip(), env_path=self.env_path, environ=self.environ, allow_custom=True)

        raw = self._load_raw_config_dict()
        clean_cfg = dict(DEFAULT_CONFIG)
        for k, v in raw.items():
            if k in clean_cfg and isinstance(v, str) and v.strip():
                clean_cfg[k] = v.strip()
        if clean_cfg["mode"] not in VALID_MODES:
            clean_cfg["mode"] = "auto"
        custom_map = self._sanitize_custom_providers(raw.get("custom_providers"))
        entry: dict[str, Any] = {
            "name": cname,
            "base_url": clean_url,
            "model": clean_model,
            "api_key_env": env_var,
            "supports_vision": bool(supports_vision),
            "enabled": True,
        }
        if proto != "openai-compatible":
            entry["protocol"] = proto
        custom_map[cname] = entry
        out_payload: dict[str, Any] = {**clean_cfg, "custom_providers": custom_map}
        ok_w, err_w = atomic_write_json(
            self.config_path,
            out_payload,
            validator=lambda d: (isinstance(d, dict) and d.get("mode") in VALID_MODES, "Invalid brain config mode."),
            keep_backup=True,
        )
        if not ok_w:
            raise OSError(err_w)
        return entry

    def remove_custom_provider(self, name: str, *, delete_key: bool = False) -> tuple[bool, str]:
        """Remove a custom provider from brain.json (optionally removing its .env key too)."""
        cname = (name or "").strip().lower()
        raw = self._load_raw_config_dict()
        custom_map = self._sanitize_custom_providers(raw.get("custom_providers"))
        entry = custom_map.pop(cname, None)
        if entry is None:
            return False, f"Custom provider '{cname}' not found."
        clean_cfg = dict(DEFAULT_CONFIG)
        for k, v in raw.items():
            if k in clean_cfg and isinstance(v, str) and v.strip():
                clean_cfg[k] = v.strip()
        out_payload: dict[str, Any] = {**clean_cfg}
        if custom_map:
            out_payload["custom_providers"] = custom_map
        ok_w, err_w = atomic_write_json(
            self.config_path,
            out_payload,
            validator=lambda d: (isinstance(d, dict) and d.get("mode") in VALID_MODES, "Invalid brain config mode."),
            keep_backup=True,
        )
        if not ok_w:
            raise OSError(err_w)
        key_note = ""
        if delete_key:
            try:
                removed, var = remove_env_key(entry["api_key_env"], env_path=self.env_path, environ=self.environ)
                key_note = f" (removed {var})" if removed else ""
            except ValueError:
                pass
        return True, f"Removed custom provider '{cname}'{key_note}."

    def load_config(self) -> dict[str, str]:
        cfg = dict(DEFAULT_CONFIG)
        raw = self._load_raw_config_dict()
        for k, v in raw.items():
            if k in cfg and isinstance(v, str) and v.strip():
                cfg[k] = v.strip()
        if cfg["mode"] not in VALID_MODES:
            cfg["mode"] = "auto"
        if self._fixed_mode is not None:
            cfg["mode"] = self._fixed_mode
        if self._model_override is not None:
            target = cfg["mode"]
            if target == "auto":
                pref = cfg.get("cloud_first", "gemini")
                order = [pref] + [p for p in ("gemini", "groq", "openrouter", "openai") if p != pref]
                target = next((p for p in order if p in ("gemini", "groq", "openrouter", "openai") and self.get_key(p)), "ollama")
            key = f"{target}_model"
            if key in cfg:
                cfg[key] = self._model_override
        env_openai_model = (self.environ.get("OPENAI_MODEL") or "").strip()
        if env_openai_model and self._model_override is None and not raw.get("openai_model"):
            cfg["openai_model"] = env_openai_model
        return cfg

    def save_config(self, cfg: dict[str, str]) -> dict[str, str]:
        clean = dict(DEFAULT_CONFIG)
        for k, v in cfg.items():
            if k in clean and isinstance(v, str) and v.strip():
                clean[k] = v.strip()
        existing_custom = self._custom_providers_map()
        out_payload: dict[str, Any] = {**clean}
        if existing_custom:
            out_payload["custom_providers"] = existing_custom
        ok_w, err_w = atomic_write_json(
            self.config_path,
            out_payload,
            validator=lambda d: (isinstance(d, dict) and d.get("mode") in VALID_MODES, "Invalid brain config mode."),
            keep_backup=True,
        )
        if not ok_w:
            raise OSError(err_w)
        return clean

    def set_mode(self, mode: str, *, model: str | None = None) -> dict[str, str]:
        m = (mode or "").strip().lower()
        if m not in VALID_MODES:
            raise ValueError(f"Unsupported brain '{mode}'. Choose auto, gemini, groq, openrouter, openai, or ollama.")
        self._model_override = None
        cfg = self.load_config()
        cfg["mode"] = m
        if m in {"gemini", "openrouter", "groq", "openai"}:
            cfg["cloud_first"] = m
        if model and model.strip():
            key = f"{m}_model" if m in {"ollama", "gemini", "openrouter", "groq", "openai"} else ""
            if key:
                cfg[key] = model.strip()
        self._fixed_mode = None
        return self.save_config(cfg)

    def get_key(self, provider: str) -> str:
        raw_p = (provider or "").strip()
        var = KEY_MAP.get(raw_p, "") or KEY_MAP.get(raw_p.lower(), "")
        if not var:
            cp = self._custom_providers_map().get(raw_p.lower())
            if cp:
                var = str(cp.get("api_key_env") or "")
        if not var:
            return ""
        load_dotenv(self.env_path, environ=self.environ, override=False)
        val = (self.environ.get(var) or "").strip()
        if val:
            return val
        use_vault = (
            self._vault_backend is not None
            or self.environ is os.environ
            or (self.environ.get("AERO_KEY_STORE") or "").strip().lower() == "vault"
        )
        if use_vault:
            from .api_key_vault import read_vault_key

            return read_vault_key(var, vault=self._vault_backend)
        return ""

    def _active_secrets(self) -> tuple[str, ...]:
        vals = [self.get_key("gemini"), self.get_key("groq"), self.get_key("openrouter"), self.get_key("openai")]
        load_dotenv(self.env_path, environ=self.environ, override=False)
        for info in self._custom_providers_map().values():
            val = (self.environ.get(info["api_key_env"]) or "").strip()
            if val:
                vals.append(val)
        return tuple(v for v in vals if v)

    def has_active_cloud_key(self) -> bool:
        """Return True when active mode uses a cloud provider that has an API key configured."""
        cfg = self.load_config()
        mode = cfg["mode"]
        if mode == "ollama":
            return False
        if mode == "auto":
            if any(bool(self.get_key(p)) for p in ("gemini", "groq", "openrouter", "openai")):
                return True
            return any(bool(self.get_key(c)) for c, info in self._custom_providers_map().items() if info.get("enabled", True))
        return bool(self.get_key(mode))

    def _force_local(self) -> bool:
        return (self.environ.get("AERO_FORCE_LOCAL") or "").strip().lower() in {"1", "true", "yes"}

    def _provider_order(
        self,
        task_type: str = "general",
        *,
        allow_fallback: bool | None = None,
        for_vision: bool = False,
    ) -> list[str]:
        norm_task = (task_type or "general").strip().lower()
        if norm_task not in TASK_PROVIDER_ORDER:
            norm_task = "general"
        vision = for_vision or norm_task == "vision"
        cfg = self.load_config()
        mode = cfg["mode"]
        if mode == "ollama":
            return ["ollama"]
        if mode == "auto":
            custom_chain: list[str] = []
            for cname, info in self._custom_providers_map().items():
                if not info.get("enabled", True):
                    continue
                is_local = str(info.get("base_url") or "").lower().startswith(("http://127.0.0.1", "http://localhost", "http://[::1]"))
                if not (self.get_key(cname) or is_local):
                    continue
                if vision and not info.get("supports_vision", False):
                    continue
                custom_chain.append(f"custom:{cname}")

            if norm_task != "general":
                policy = TASK_PROVIDER_ORDER[norm_task]
                chain = [p for p in policy if p != "ollama" and self.get_key(p)]
                if vision:
                    chain = [p for p in chain if p != "groq"]
                chain.extend(custom_chain)
                chain.append("ollama")
                return self._reorder_by_telemetry(chain)
            pref = cfg.get("cloud_first", "gemini")
            base = list(TASK_PROVIDER_ORDER["general"][:-1])
            order = [pref] + [p for p in base if p != pref] if pref in base else base
            chain = [p for p in order if self.get_key(p)]
            if vision:
                # Groq chat is text-only; keep vision-capable keyed cloud providers ahead of local Ollama.
                chain = [p for p in chain if p != "groq"]
            chain.extend(custom_chain)
            chain.append("ollama")
            return self._reorder_by_telemetry(chain)
        fb = (mode == "auto") if allow_fallback is None else allow_fallback
        if vision and mode == "groq":
            vis_chain: list[str] = ["groq"]
            if allow_fallback is not False:
                for alt in ("gemini", "openai", "openrouter"):
                    if self.get_key(alt):
                        vis_chain.append(alt)
                vis_chain.append("ollama")
            return vis_chain
        return [mode, "ollama"] if fb else [mode]

    def provider_chain(
        self,
        *,
        allow_fallback: bool | None = None,
        for_vision: bool = False,
        task_type: str = "general",
    ) -> list[str]:
        return self._provider_order(task_type=task_type, allow_fallback=allow_fallback, for_vision=for_vision)

    def status_summary(self) -> str:
        cfg = self.load_config()
        mode = cfg["mode"]
        g_set = "SET" if self.get_key("gemini") else "missing"
        q_set = "SET" if self.get_key("groq") else "missing"
        o_set = "SET" if self.get_key("openrouter") else "missing"
        if mode == "ollama":
            head = f"Ollama {cfg['ollama_model']} (100% Free & Offline)"
        elif mode == "gemini":
            head = f"Gemini {cfg['gemini_model']}"
        elif mode == "groq":
            head = f"Groq {cfg['groq_model']} (STT: {cfg['groq_stt_model']})"
        elif mode == "openrouter":
            head = f"OpenRouter {cfg['openrouter_model']}"
        elif mode == "openai":
            head = f"OpenAI {cfg['openai_model']}"
        else:
            chain = self.provider_chain()
            primary = chain[0]
            if primary == "gemini":
                nxt = "Groq" if self.get_key("groq") else f"Ollama {cfg['ollama_model']}"
                head = f"Auto (Gemini {cfg['gemini_model']} -> {nxt})"
            elif primary == "groq":
                head = f"Auto (Groq {cfg['groq_model']} -> Ollama {cfg['ollama_model']})"
            elif primary == "openrouter":
                head = f"Auto (OpenRouter {cfg['openrouter_model']} -> Ollama {cfg['ollama_model']})"
            elif primary == "openai":
                head = f"Auto (OpenAI {cfg['openai_model']} -> Ollama {cfg['ollama_model']})"
            else:
                head = f"Auto (Local Ollama {cfg['ollama_model']})"
        extra_custom = ""
        c_list = self.list_custom_providers()
        if c_list:
            vis_n = sum(1 for c in c_list if c.get("supports_vision"))
            extra_custom = f", Custom={len(c_list)}" + (f" ({vis_n} vision)" if vis_n else "")
        cd = self.active_cooldowns()
        cd_part = f" | Cooldown: {', '.join(f'{p}({s}s)' for p, s in sorted(cd.items()))}" if cd else ""
        return f"{head} | Keys: Gemini={g_set}, Groq={q_set}, OpenRouter={o_set}{extra_custom}{cd_part}"

    def _call_gemini(
        self,
        prompt: str,
        *,
        cfg: dict[str, str],
        system: str = "",
        image_png: bytes | None = None,
        audio_wav: bytes | None = None,
        json_mode: bool = False,
        allow_empty: bool = False,
        temperature: float | None = None,
        max_tokens: int = 450,
        timeout_s: float = 12.0,
    ) -> BrainReply:
        key = self.get_key("gemini")
        model = cfg["gemini_model"].removeprefix("models/")
        if not key:
            return BrainReply(False, "", "gemini", model, "GEMINI_API_KEY not set")
        parts: list[dict[str, Any]] = []
        if image_png:
            parts.append({"inline_data": {"mime_type": "image/png", "data": base64.b64encode(image_png).decode("ascii")}})
        if audio_wav:
            parts.append({"inline_data": {"mime_type": "audio/wav", "data": base64.b64encode(audio_wav).decode("ascii")}})
        parts.append({"text": prompt})
        temp = (0.1 if json_mode else 0.2) if temperature is None else temperature
        gen: dict[str, Any] = {"maxOutputTokens": max_tokens, "temperature": temp}
        if "2." in model and "flash" in model:
            gen["thinkingConfig"] = {"thinkingBudget": 0}
        if json_mode:
            gen["responseMimeType"] = "application/json"
        payload: dict[str, Any] = {"contents": [{"role": "user", "parts": parts}], "generationConfig": gen}
        if system.strip():
            payload["systemInstruction"] = {"parts": [{"text": system.strip()}]}
        url = f"{_GEMINI_BASE}/models/{model}:generateContent"
        headers = {"x-goog-api-key": key, "Content-Type": "application/json"}
        code, data, err = self._post_json_timed(
            provider="gemini",
            model=model,
            url=url,
            headers=headers,
            payload=payload,
            timeout_s=timeout_s,
            secrets=self._active_secrets(),
        )
        if err or not data:
            return BrainReply(False, "", "gemini", model, err or f"HTTP {code}")
        cands = data.get("candidates") or []
        if not cands:
            return BrainReply(True, "", "gemini", model) if allow_empty else BrainReply(False, "", "gemini", model, "Empty Gemini response")
        res_parts = (cands[0].get("content") or {}).get("parts") or []
        txt = "".join(str(p.get("text", "")) for p in res_parts if isinstance(p, dict)).strip()
        finish_reason = str(cands[0].get("finishReason") or "")
        is_trunc = finish_reason.upper() == "MAX_TOKENS"
        if not txt and not allow_empty:
            return BrainReply(False, "", "gemini", model, "No text returned by Gemini", finish_reason=finish_reason)
        return BrainReply(True, txt, "gemini", model, truncated=is_trunc, finish_reason=finish_reason)

    def _call_openai_chat(
        self,
        *,
        provider: str,
        url: str,
        key: str,
        model: str,
        prompt: str,
        system: str = "",
        image_png: bytes | None = None,
        json_mode: bool = False,
        max_tokens: int = 450,
        timeout_s: float = 14.0,
        extra_headers: dict[str, str] | None = None,
        extra_payload: dict[str, Any] | None = None,
    ) -> BrainReply:
        if not key:
            return BrainReply(False, "", provider, model, f"{provider.upper()} API key not set")
        msgs: list[dict[str, Any]] = []
        if system.strip():
            msgs.append({"role": "system", "content": system.strip()})
        if image_png:
            b64 = base64.b64encode(image_png).decode("ascii")
            content: Any = [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            ]
        else:
            content = prompt
        msgs.append({"role": "user", "content": content})
        payload: dict[str, Any] = {
            "model": model,
            "messages": msgs,
            "max_tokens": max_tokens,
            "temperature": 0.1 if json_mode else 0.2,
            **(extra_payload or {}),
        }
        if json_mode and "response_format" not in payload:
            payload["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json", **(extra_headers or {})}
        secrets = self._active_secrets()
        code, data, err = self._post_json_timed(
            provider=provider,
            model=model,
            url=url,
            headers=headers,
            payload=payload,
            timeout_s=timeout_s,
            secrets=secrets,
        )
        low_err = (err or "").lower()
        if (
            json_mode
            and code == 400
            and "response_format" in payload
            and any(tok in low_err for tok in ("response_format", "response format", "json_object", "json mode"))
        ):
            retry_payload = {k: v for k, v in payload.items() if k != "response_format"}
            code, data, err = self._post_json_timed(
                provider=provider,
                model=model,
                url=url,
                headers=headers,
                payload=retry_payload,
                timeout_s=timeout_s,
                secrets=secrets,
            )
        if err or not data:
            return BrainReply(False, "", provider, model, err or f"HTTP {code}")
        choices = data.get("choices") or []
        if not choices:
            return BrainReply(False, "", provider, model, f"Empty {provider} response")
        msg_obj = choices[0].get("message") or {}
        raw_content = msg_obj.get("content", "")
        if isinstance(raw_content, list):
            txt = "".join(str(x.get("text", "")) for x in raw_content if isinstance(x, dict)).strip()
        else:
            txt = str(raw_content or "").strip()
        finish_reason = str(choices[0].get("finish_reason") or "")
        is_trunc = finish_reason.lower() == "length"
        if not txt:
            if msg_obj.get("reasoning") or is_trunc:
                return BrainReply(False, "", provider, model, f"No text returned by {provider} (reasoning-only/truncated)", finish_reason=finish_reason)
            return BrainReply(False, "", provider, model, f"No text returned by {provider}", finish_reason=finish_reason)
        return BrainReply(True, txt, provider, model, truncated=is_trunc, finish_reason=finish_reason)

    def _call_openai(
        self,
        prompt: str,
        *,
        cfg: dict[str, str],
        system: str = "",
        image_png: bytes | None = None,
        json_mode: bool = False,
        max_tokens: int = 450,
        timeout_s: float = 14.0,
    ) -> BrainReply:
        return self._call_openai_chat(
            provider="openai",
            url=_OPENAI_CHAT_URL,
            key=self.get_key("openai"),
            model=cfg.get("openai_model") or DEFAULT_CONFIG["openai_model"],
            prompt=prompt,
            system=system,
            image_png=image_png,
            json_mode=json_mode,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
        )

    def _call_openrouter(
        self,
        prompt: str,
        *,
        cfg: dict[str, str],
        system: str = "",
        image_png: bytes | None = None,
        json_mode: bool = False,
        max_tokens: int = 450,
        timeout_s: float = 14.0,
    ) -> BrainReply:
        or_model = cfg["openrouter_model"]
        or_tokens = max(max_tokens, 750) if or_model == "openrouter/free" else max_tokens
        return self._call_openai_chat(
            provider="openrouter",
            url=_OPENROUTER_URL,
            key=self.get_key("openrouter"),
            model=or_model,
            prompt=prompt,
            system=system,
            image_png=image_png,
            json_mode=json_mode,
            max_tokens=or_tokens,
            timeout_s=timeout_s,
            extra_headers={"HTTP-Referer": "https://github.com/Himanshugupta2024/aero", "X-Title": "Aero Windows Agent"},
        )

    def _call_groq(
        self,
        prompt: str,
        *,
        cfg: dict[str, str],
        system: str = "",
        image_png: bytes | None = None,
        json_mode: bool = False,
        max_tokens: int = 450,
        timeout_s: float = 12.0,
    ) -> BrainReply:
        if image_png:
            return BrainReply(False, "", "groq", cfg["groq_model"], "Groq chat model is text-only")
        primary = cfg["groq_model"]
        models_to_try = self._groq_models(cfg)
        available_models = [m for m in models_to_try if not self._is_cooled_down("groq", m)]
        if not available_models:
            rem = min(self._cooldown_remaining_s("groq", m) for m in models_to_try)
            return BrainReply(False, "", "groq", primary, f"groq in cooldown ({rem}s)")
        last_rep = BrainReply(False, "", "groq", primary, "Groq unavailable")
        for idx, model in enumerate(available_models):
            extra_payload: dict[str, Any] | None = None
            tokens = max_tokens
            if "qwen" in model:
                extra_payload = {"reasoning_effort": "none"}
            elif "gpt-oss" in model:
                extra_payload = {"reasoning_effort": "low"}
                tokens = max(max_tokens, 1024 if json_mode else 512)
            rep = self._call_openai_chat(
                provider="groq",
                url=_GROQ_CHAT_URL,
                key=self.get_key("groq"),
                model=model,
                prompt=prompt,
                system=system,
                json_mode=json_mode,
                max_tokens=tokens,
                timeout_s=timeout_s,
                extra_payload=extra_payload,
            )
            if rep.ok:
                self._clear_cooldown("groq", model=model)
                return rep
            last_rep = rep
            low_e = (rep.error or "").lower()
            if idx + 1 < len(available_models) and (
                any(
                    tok in low_e
                    for tok in (
                        "429",
                        "rate limit",
                        "quota",
                        "404",
                        "not found",
                        "decommissioned",
                        "reasoning-only",
                        "truncated",
                        "no text returned",
                        "empty response",
                    )
                )
                or ("400" in low_e and ("tool choice" in low_e or "tool_choice" in low_e))
            ):
                self._note_provider_failure("groq", rep.error, model=model)
                continue
            break
        return last_rep

    def _call_ollama(
        self,
        prompt: str,
        *,
        cfg: dict[str, str],
        system: str = "",
        image_png: bytes | None = None,
        json_mode: bool = False,
        schema: dict[str, Any] | None = None,
        max_tokens: int = 350,
        num_ctx: int | None = None,
        keep_alive: str = "5m",
        timeout_s: float = 18.0,
    ) -> BrainReply:
        model = cfg["ollama_model"]
        url = cfg.get("ollama_url", DEFAULT_CONFIG["ollama_url"])
        if image_png:
            vlm_model = (cfg.get("ollama_vlm_model") or "").strip()
            if not vlm_model:
                return BrainReply(False, "", "ollama", model, "local VLM not configured (set ollama_vlm_model)")
            can_vlm, vlm_why = resources.can_run_local_llm(
                min_ram_mb=2200,
                min_vram_mb=1800,
                ollama_url=url,
                target_model=vlm_model,
            )
            if not can_vlm:
                return BrainReply(False, "", "ollama", vlm_model, f"local VLM skipped ({vlm_why})")
            if vlm_model != model:
                try:
                    resources.unload_ollama(model=model, url=url)
                except Exception:
                    pass
            model = vlm_model
            keep_alive = "60s"
        msgs: list[dict[str, Any]] = []
        if system.strip():
            msgs.append({"role": "system", "content": system.strip()})
        u_msg: dict[str, Any] = {"role": "user", "content": prompt}
        if image_png:
            u_msg["images"] = [base64.b64encode(image_png).decode("ascii")]
        msgs.append(u_msg)
        payload: dict[str, Any] = {
            "model": model,
            "stream": False,
            "think": False,
            "keep_alive": keep_alive,
            "messages": msgs,
            "options": {
                "temperature": 0.1 if json_mode else 0.2,
                "num_predict": max_tokens,
                "num_ctx": int(num_ctx if num_ctx is not None else _compute_ollama_num_ctx(prompt, system)),
            },
        }
        if schema is not None:
            payload["format"] = schema
        elif json_mode:
            payload["format"] = "json"
        code, data, err = self._post_json_timed(
            provider="ollama",
            model=model,
            url=url,
            headers={"Content-Type": "application/json"},
            payload=payload,
            timeout_s=timeout_s,
            secrets=self._active_secrets(),
        )
        if err or not data:
            return BrainReply(False, "", "ollama", model, err or f"HTTP {code}")
        txt = str((data.get("message") or {}).get("content", "")).strip()
        done_reason = str(data.get("done_reason") or "")
        is_trunc = done_reason.lower() == "length"
        if not txt:
            return BrainReply(False, "", "ollama", model, "Empty Ollama response", finish_reason=done_reason)
        return BrainReply(True, txt, "ollama", model, truncated=is_trunc, finish_reason=done_reason)

    def _call_custom_provider(
        self,
        cname: str,
        prompt: str,
        *,
        system: str = "",
        image_png: bytes | None = None,
        json_mode: bool = False,
        max_tokens: int = 450,
        timeout_s: float = 14.0,
    ) -> BrainReply:
        info = self._custom_providers_map().get(cname)
        if not info:
            return BrainReply(False, "", f"custom:{cname}", "", f"Custom provider '{cname}' not configured")
        if image_png and not info.get("supports_vision", False):
            return BrainReply(False, "", f"custom:{cname}", info["model"], f"{cname} is text-only")
        url = str(info["base_url"])
        proto = str(info.get("protocol") or "openai-compatible").lower()
        is_local = url.lower().startswith(("http://127.0.0.1", "http://localhost", "http://[::1]"))
        key = self.get_key(cname) or ("local" if is_local else "")
        if proto == "anthropic":
            if not key or key == "local":
                return BrainReply(False, "", f"custom:{cname}", str(info["model"]), f"{cname.upper()} API key not set")
            content_blocks: list[dict[str, Any]] = []
            if image_png and info.get("supports_vision", False):
                content_blocks.append(
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": base64.b64encode(image_png).decode("ascii"),
                        },
                    }
                )
            content_blocks.append({"type": "text", "text": prompt})
            payload: dict[str, Any] = {
                "model": str(info["model"]),
                "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": content_blocks}],
            }
            if system.strip():
                payload["system"] = system.strip()
            headers = {
                "x-api-key": key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            }
            code, data, err = self._post_json_timed(
                provider=f"custom:{cname}",
                model=str(info["model"]),
                url=url,
                headers=headers,
                payload=payload,
                timeout_s=timeout_s,
                secrets=self._active_secrets(),
            )
            if err or not data:
                return BrainReply(False, "", f"custom:{cname}", str(info["model"]), err or f"HTTP {code}")
            blocks = data.get("content") or []
            txt = "".join(str(b.get("text", "")) for b in blocks if isinstance(b, dict) and b.get("type") == "text").strip()
            stop_reason = str(data.get("stop_reason") or "")
            if not txt:
                return BrainReply(False, "", f"custom:{cname}", str(info["model"]), "Empty Anthropic response", finish_reason=stop_reason)
            return BrainReply(True, txt, f"custom:{cname}", str(info["model"]), truncated=stop_reason == "max_tokens", finish_reason=stop_reason)
        return self._call_openai_chat(
            provider=f"custom:{cname}",
            url=url,
            key=key,
            model=str(info["model"]),
            prompt=prompt,
            system=system,
            image_png=image_png if info.get("supports_vision", False) else None,
            json_mode=json_mode,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
        )

    def ask_text(
        self,
        prompt: str,
        *,
        system: str = "",
        image_png: bytes | None = None,
        timeout_s: float = 15.0,
        max_tokens: int = 420,
        allow_fallback: bool | None = None,
        task_type: str = "general",
        cancel_evt: threading.Event | None = None,
    ) -> BrainReply:
        """Ask the configured AI brain for a concise natural-language reply with auto-fallback."""
        norm_task = (task_type or "general").strip().lower()
        if norm_task not in TASK_PROVIDER_ORDER:
            norm_task = "general"
        cfg = self.load_config()
        self._reset_attempts()
        self.last_all_failed = False
        self.last_error_summary = ""
        self.last_call_count = 0
        last_err = "No AI provider available"
        order = self._provider_order(task_type=norm_task, allow_fallback=allow_fallback, for_vision=bool(image_png))
        for prov in order:
            if cancel_evt is not None and cancel_evt.is_set():
                return BrainReply(False, "", error="cancelled", last_task_type=norm_task)
            if self._is_cooled_down(prov):
                rem = self._cooldown_remaining_s(prov)
                last_err = f"{prov} in cooldown ({rem}s)"
                self._append_attempt(prov, f"cooldown {rem}s")
                continue
            if prov == "groq":
                g_models = self._groq_models(cfg)
                if all(self._is_cooled_down("groq", m) for m in g_models):
                    rem = min(self._cooldown_remaining_s("groq", m) for m in g_models)
                    last_err = f"groq in cooldown ({rem}s)"
                    self._append_attempt("groq", f"cooldown {rem}s")
                    continue
                self.last_call_count += 1
                rep = self._call_groq(
                    prompt, cfg=cfg, system=system, image_png=image_png, max_tokens=max_tokens, timeout_s=timeout_s
                )
            elif prov == "gemini":
                self.last_call_count += 1
                rep = self._call_gemini(
                    prompt, cfg=cfg, system=system, image_png=image_png, max_tokens=max_tokens, timeout_s=timeout_s
                )
            elif prov == "openrouter":
                self.last_call_count += 1
                rep = self._call_openrouter(
                    prompt, cfg=cfg, system=system, image_png=image_png, max_tokens=max_tokens, timeout_s=timeout_s
                )
            elif prov == "openai":
                self.last_call_count += 1
                rep = self._call_openai(
                    prompt, cfg=cfg, system=system, image_png=image_png, max_tokens=max_tokens, timeout_s=timeout_s
                )
            elif prov.startswith("custom:"):
                self.last_call_count += 1
                rep = self._call_custom_provider(
                    prov.split(":", 1)[1],
                    prompt,
                    system=system,
                    image_png=image_png,
                    max_tokens=max_tokens,
                    timeout_s=timeout_s,
                )
            else:
                if cfg["mode"] != "ollama" and not self._force_local():
                    can_run, reason = resources.can_run_local_llm(
                        ollama_url=cfg.get("ollama_url", DEFAULT_CONFIG["ollama_url"]),
                        target_model=cfg["ollama_model"],
                    )
                    if not can_run:
                        last_err = f"ollama skipped ({reason}); set AERO_FORCE_LOCAL=1 to override"
                        self._append_attempt("ollama", f"{self._short_failure_tag(reason)}; set AERO_FORCE_LOCAL=1 to override")
                        continue
                self.last_call_count += 1
                rep = self._call_ollama(
                    prompt, cfg=cfg, system=system, image_png=image_png, max_tokens=max_tokens, timeout_s=max(timeout_s, 20.0)
                )
            if cancel_evt is not None and cancel_evt.is_set():
                return BrainReply(False, "", error="cancelled", last_task_type=norm_task)
            if rep.ok:
                self._clear_cooldown(prov, model=rep.model or None)
                rep.last_task_type = norm_task
                rep.last_model_used = f"{rep.provider}:{rep.model}" if (rep.provider and rep.model) else rep.model
                return rep
            self._note_provider_failure(prov, rep.error, model=rep.model or None, exhausted=True)
            self._append_attempt(prov, self._short_failure_tag(rep.error))
            last_err = rep.error or f"{prov} failed"
        if cfg["mode"] == "auto" and not self.get_key("openrouter"):
            self._append_attempt("openrouter", "key missing")
        self.last_all_failed = True
        summary = "; ".join(f"{p}={t}" for p, t in self.snapshot_attempts()) or last_err
        self.last_error_summary = scrub_secrets(summary, self._active_secrets())
        return BrainReply(False, "", error=scrub_secrets(self.last_error_summary, self._active_secrets()), last_task_type=norm_task)

    def ask(
        self,
        prompt: str,
        *,
        system: str = "",
        image_png: bytes | None = None,
        timeout_s: float = 15.0,
        max_tokens: int = 420,
        allow_fallback: bool | None = None,
        task_type: str = "general",
        cancel_evt: threading.Event | None = None,
    ) -> BrainReply:
        """Alias for ask_text with task-type routing."""
        return self.ask_text(
            prompt,
            system=system,
            image_png=image_png,
            timeout_s=timeout_s,
            max_tokens=max_tokens,
            allow_fallback=allow_fallback,
            task_type=task_type,
            cancel_evt=cancel_evt,
        )

    def ask_json(
        self,
        prompt: str,
        *,
        system: str = "",
        image_png: bytes | None = None,
        schema: dict[str, Any] | None = None,
        max_tokens: int = 700,
        timeout_s: float = 14.0,
        allow_fallback: bool | None = None,
        ollama_fn: Callable[[], dict[str, Any] | None] | None = None,
        task_type: str = "general",
        cancel_evt: threading.Event | None = None,
    ) -> tuple[dict[str, Any] | None, str]:
        """Request a structured JSON dict from the active brain (falls back to Ollama on error)."""
        norm_task = (task_type or "general").strip().lower()
        if norm_task not in TASK_PROVIDER_ORDER:
            norm_task = "general"
        cfg = self.load_config()
        self._reset_attempts()
        self.last_all_failed = False
        self.last_error_summary = ""
        self.last_call_count = 0
        last_err = ""
        order = self._provider_order(task_type=norm_task, allow_fallback=allow_fallback, for_vision=bool(image_png))
        for prov in order:
            if cancel_evt is not None and cancel_evt.is_set():
                return None, "cancelled"
            if self._is_cooled_down(prov):
                rem = self._cooldown_remaining_s(prov)
                last_err = f"{prov} in cooldown ({rem}s)"
                self._append_attempt(prov, f"cooldown {rem}s")
                continue
            if prov == "ollama":
                if cfg["mode"] != "ollama" and not self._force_local():
                    can_run, reason = resources.can_run_local_llm(
                        ollama_url=cfg.get("ollama_url", DEFAULT_CONFIG["ollama_url"]),
                        target_model=cfg["ollama_model"],
                    )
                    if not can_run:
                        last_err = f"ollama skipped ({reason}); set AERO_FORCE_LOCAL=1 to override"
                        self._append_attempt("ollama", f"{self._short_failure_tag(reason)}; set AERO_FORCE_LOCAL=1 to override")
                        continue
                if ollama_fn is not None and image_png is None:
                    self.last_call_count += 1
                    try:
                        obj = ollama_fn()
                    except Exception as exc:
                        self._append_attempt("ollama", f"unreachable ({type(exc).__name__})")
                        last_err = f"ollama unreachable ({type(exc).__name__})"
                        continue
                    if cancel_evt is not None and cancel_evt.is_set():
                        return None, "cancelled"
                    if isinstance(obj, dict):
                        self._clear_cooldown("ollama")
                        return obj, f"ollama:{cfg['ollama_model']}"
                    cb_err = str(
                        getattr(ollama_fn, "last_error", "")
                        or getattr(getattr(ollama_fn, "__self__", None), "_last_ollama_error", "")
                        or ""
                    ).strip() or "invalid JSON output"
                    self._append_attempt("ollama", cb_err)
                    last_err = f"ollama callback failed ({cb_err})"
                    continue
                self.last_call_count += 1
                rep = self._call_ollama(
                    prompt, cfg=cfg, system=system, image_png=image_png, json_mode=True, schema=schema, max_tokens=max_tokens, timeout_s=max(timeout_s, 35.0)
                )
            elif prov == "gemini":
                self.last_call_count += 1
                rep = self._call_gemini(
                    prompt, cfg=cfg, system=system, image_png=image_png, json_mode=True, max_tokens=max_tokens, timeout_s=timeout_s
                )
            elif prov == "groq":
                g_models = self._groq_models(cfg)
                if all(self._is_cooled_down("groq", m) for m in g_models):
                    rem = min(self._cooldown_remaining_s("groq", m) for m in g_models)
                    last_err = f"groq in cooldown ({rem}s)"
                    self._append_attempt("groq", f"cooldown {rem}s")
                    continue
                self.last_call_count += 1
                rep = self._call_groq(
                    prompt, cfg=cfg, system=system, image_png=image_png, json_mode=True, max_tokens=max_tokens, timeout_s=timeout_s
                )
            elif prov.startswith("custom:"):
                self.last_call_count += 1
                rep = self._call_custom_provider(
                    prov.split(":", 1)[1],
                    prompt,
                    system=system,
                    image_png=image_png,
                    json_mode=True,
                    max_tokens=max_tokens,
                    timeout_s=timeout_s,
                )
            elif prov == "openai":
                self.last_call_count += 1
                rep = self._call_openai(
                    prompt, cfg=cfg, system=system, image_png=image_png, json_mode=True, max_tokens=max_tokens, timeout_s=timeout_s
                )
            else:
                self.last_call_count += 1
                rep = self._call_openrouter(
                    prompt, cfg=cfg, system=system, image_png=image_png, json_mode=True, max_tokens=max_tokens, timeout_s=timeout_s
                )
            if cancel_evt is not None and cancel_evt.is_set():
                return None, "cancelled"
            if rep.ok:
                self._clear_cooldown(prov, model=rep.model or None)
                obj = extract_json_object(rep.text)
                if isinstance(obj, dict):
                    return obj, f"{rep.provider}:{rep.model}"
                self._append_attempt(prov, "invalid JSON output")
                last_err = f"{prov} returned non-JSON"
            else:
                self._note_provider_failure(prov, rep.error, model=rep.model or None, exhausted=True)
                self._append_attempt(prov, self._short_failure_tag(rep.error))
                last_err = rep.error or f"{prov} failed"
        if cfg["mode"] == "auto" and not self.get_key("openrouter"):
            self._append_attempt("openrouter", "key missing")
        self.last_all_failed = True
        summary = "; ".join(f"{p}={t}" for p, t in self.snapshot_attempts()) or last_err or "No AI provider available"
        self.last_error_summary = scrub_secrets(summary, self._active_secrets())
        return None, self.last_error_summary

    def transcribe_audio_groq(
        self,
        pcm: bytes,
        rate: int = 16000,
        *,
        timeout_s: float = 12.0,
        language: str = "",
    ) -> BrainReply:
        """Transcribe English/Hindi/Hinglish PCM16 audio via Groq Whisper (falls back to whisper-large-v3 on 429)."""
        cfg = self.load_config()
        key = self.get_key("groq")
        primary_model = cfg.get("groq_stt_model") or "whisper-large-v3-turbo"
        if cfg["mode"] == "ollama" or not key:
            return BrainReply(False, "", "groq", primary_model, "Groq STT unavailable")
        models_to_try = [primary_model]
        alt_model = "whisper-large-v3-turbo" if primary_model == "whisper-large-v3" else "whisper-large-v3"
        if alt_model != primary_model:
            models_to_try.append(alt_model)
        wav_bytes = _pcm_to_wav(pcm[: max(3200, int(rate) * 2 * 20)], rate)
        lang_hint = (language or "").strip().lower()
        last_err = ""
        last_model = primary_model
        try:
            from .user_config import stt_vocab_prompt

            vocab_prompt = stt_vocab_prompt() or STT_VOCAB_PROMPT
        except Exception:
            vocab_prompt = STT_VOCAB_PROMPT
        for idx, model in enumerate(models_to_try):
            last_model = model
            fields = {
                "model": model,
                "response_format": "json",
                "temperature": "0",
                "prompt": vocab_prompt,
            }
            if lang_hint and lang_hint not in {"auto", "detect"}:
                fields["language"] = lang_hint.split("-", 1)[0]
            code, data, err = _http_post_multipart(
                _GROQ_STT_URL,
                {"Authorization": f"Bearer {key}"},
                fields,
                ("audio.wav", "file", wav_bytes, "audio/wav"),
                timeout_s=timeout_s,
                secrets=self._active_secrets(),
            )
            if not err and data is not None:
                return BrainReply(True, str(data.get("text") or "").strip(), "groq", model)
            last_err = err or f"HTTP {code}"
            # Retry on secondary Groq Whisper model bucket only on HTTP 429 / quota exhaustion.
            if idx == 0 and len(models_to_try) > 1 and ("429" in last_err or "quota" in last_err.lower()):
                continue
            break
        return BrainReply(False, "", "groq", last_model, last_err)

    def ask_tool_call(
        self,
        prompt: str,
        *,
        specs: list[dict[str, Any]],
        system: str = "",
        validator_fn: Callable[[dict[str, Any]], tuple[bool, str]] | None = None,
        max_tokens: int = 400,
        timeout_s: float = 14.0,
        task_type: str = "general",
        cancel_evt: threading.Event | None = None,
    ) -> tuple[dict[str, Any] | None, str]:
        """Request a validated native tool/function call (Groq, Gemini, OpenRouter, custom, Ollama) with 1 repair retry fallback."""
        from .tool_calling import (
            build_gemini_tools,
            build_openai_tools,
            normalize_tool_call_to_decision,
        )

        allowed_names = {str(sp.get("name") or "") for sp in specs if sp.get("name")}
        cfg = self.load_config()
        norm_task = task_type if task_type in TASK_PROVIDER_ORDER else "general"
        order = self._provider_order(task_type=norm_task, allow_fallback=None, for_vision=False)
        oai_tools = build_openai_tools(specs, include_control=True)
        gem_tools = build_gemini_tools(specs, include_control=True)
        last_err = "no provider available"
        raw_bad: dict[str, Any] | None = None
        last_prov = ""
        saw_validation_fail = False

        def _validate_candidate(cand: dict[str, Any] | None) -> tuple[bool, str]:
            if not isinstance(cand, dict):
                return False, "No structured tool call or JSON object returned."
            if validator_fn is not None:
                return validator_fn(cand)
            return True, "ok"

        self._reset_attempts()
        self.last_all_failed = False
        self.last_error_summary = ""
        self.last_call_count = 0
        for prov in order:
            if cancel_evt is not None and cancel_evt.is_set():
                return None, "cancelled"
            if self._is_cooled_down(prov):
                rem = self._cooldown_remaining_s(prov)
                self._append_attempt(prov, f"cooldown {rem}s")
                continue
            last_prov = prov
            cand: dict[str, Any] | None = None
            model_used = prov
            if prov == "groq":
                key = self.get_key("groq")
                if not key:
                    continue
                models_to_try = self._groq_models(cfg)
                available_models = [m for m in models_to_try if not self._is_cooled_down("groq", m)]
                if not available_models:
                    rem = min(self._cooldown_remaining_s("groq", m) for m in models_to_try)
                    last_err = f"groq in cooldown ({rem}s)"
                    self._append_attempt("groq", f"cooldown {rem}s")
                    continue
                self.last_call_count += 1
                data = None
                err = ""
                code = 0
                won_model = ""
                for idx, model in enumerate(available_models):
                    model_used = f"groq:{model}"
                    msgs: list[dict[str, Any]] = []
                    if system.strip():
                        msgs.append({"role": "system", "content": system.strip()})
                    msgs.append({"role": "user", "content": prompt})
                    payload: dict[str, Any] = {
                        "model": model,
                        "messages": msgs,
                        "tools": oai_tools,
                        "tool_choice": "auto",
                        "max_tokens": max(max_tokens, 512) if "gpt-oss" in model else max_tokens,
                        "temperature": 0.1,
                    }
                    if "qwen" in model:
                        payload["reasoning_effort"] = "none"
                    elif "gpt-oss" in model:
                        payload["reasoning_effort"] = "low"
                    code, data, err = self._post_json_timed(
                        provider="groq",
                        model=model,
                        url=_GROQ_CHAT_URL,
                        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                        payload=payload,
                        timeout_s=timeout_s,
                        secrets=self._active_secrets(),
                    )
                    if cancel_evt is not None and cancel_evt.is_set():
                        return None, "cancelled"
                    if not err and data:
                        choice_peek = (data.get("choices") or [{}])[0]
                        msg_peek = choice_peek.get("message") or {}
                        tcs_peek = msg_peek.get("tool_calls") or []
                        raw_peek = msg_peek.get("content", "")
                        if isinstance(raw_peek, list):
                            txt_peek = "".join(str(x.get("text", "")) for x in raw_peek if isinstance(x, dict)).strip()
                        else:
                            txt_peek = str(raw_peek or "").strip()
                        if tcs_peek or txt_peek:
                            won_model = model
                            break
                        reason_peek = bool(msg_peek.get("reasoning")) or str(choice_peek.get("finish_reason") or "").lower() == "length"
                        err = "No text returned by groq (reasoning-only/truncated)" if reason_peek else "No text returned by groq"
                        data = None
                        if idx + 1 < len(available_models):
                            continue
                        break
                    fail_msg_inner = err or f"HTTP {code}"
                    if code and f"http {code}" not in fail_msg_inner.lower():
                        fail_msg_inner = f"HTTP {code}: {fail_msg_inner}"
                    fail_txt = fail_msg_inner.lower()
                    if idx + 1 < len(available_models) and (
                        any(
                            tok in fail_txt
                            for tok in ("429", "rate limit", "quota", "404", "not found", "decommissioned", "reasoning-only", "truncated", "empty")
                        )
                        or ("400" in fail_txt and ("tool choice" in fail_txt or "tool_choice" in fail_txt))
                    ):
                        self._note_provider_failure("groq", fail_msg_inner, model=model)
                        continue
                    break
                if err or not data:
                    last_err = err or f"HTTP {code}"
                    fail_msg = last_err if (f"http {code}" in last_err.lower() or not code) else f"HTTP {code}: {last_err}"
                    self._note_provider_failure("groq", fail_msg, model=model, exhausted=True)
                    self._append_attempt("groq", self._short_failure_tag(fail_msg))
                    continue
                self._clear_cooldown("groq", model=won_model or None)
                msg_obj = ((data.get("choices") or [{}])[0].get("message") or {})
                tcs = msg_obj.get("tool_calls") or []
                if tcs and isinstance(tcs[0], dict):
                    fn = tcs[0].get("function") or {}
                    cand = normalize_tool_call_to_decision(str(fn.get("name") or ""), fn.get("arguments"), allowed_names=allowed_names)
                elif msg_obj.get("content"):
                    cand = extract_json_object(str(msg_obj["content"]))
            elif prov == "gemini":
                key = self.get_key("gemini")
                if not key:
                    continue
                self.last_call_count += 1
                model = cfg["gemini_model"].removeprefix("models/")
                model_used = f"gemini:{model}"
                gen_cfg: dict[str, Any] = {"maxOutputTokens": max_tokens, "temperature": 0.1}
                if "2." in model and "flash" in model:
                    gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
                g_payload: dict[str, Any] = {
                    "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                    "tools": gem_tools,
                    "toolConfig": {"functionCallingConfig": {"mode": "AUTO"}},
                    "generationConfig": gen_cfg,
                }
                if system.strip():
                    g_payload["systemInstruction"] = {"parts": [{"text": system.strip()}]}
                code, data, err = self._post_json_timed(
                    provider="gemini",
                    model=model,
                    url=f"{_GEMINI_BASE}/models/{model}:generateContent",
                    headers={"x-goog-api-key": key, "Content-Type": "application/json"},
                    payload=g_payload,
                    timeout_s=timeout_s,
                    secrets=self._active_secrets(),
                )
                if cancel_evt is not None and cancel_evt.is_set():
                    return None, "cancelled"
                if err or not data:
                    last_err = err or f"HTTP {code}"
                    fail_msg = last_err if (f"http {code}" in last_err.lower() or not code) else f"HTTP {code}: {last_err}"
                    self._note_provider_failure("gemini", fail_msg)
                    self._append_attempt("gemini", self._short_failure_tag(fail_msg))
                    continue
                self._clear_cooldown("gemini", model=model)
                parts = (((data.get("candidates") or [{}])[0].get("content") or {}).get("parts") or [])
                fc = next((p.get("functionCall") for p in parts if isinstance(p, dict) and isinstance(p.get("functionCall"), dict)), None)
                if fc:
                    cand = normalize_tool_call_to_decision(str(fc.get("name") or ""), fc.get("args") or {}, allowed_names=allowed_names)
                else:
                    txt = "".join(str(p.get("text") or "") for p in parts if isinstance(p, dict)).strip()
                    cand = extract_json_object(txt) if txt else None
            elif prov == "ollama":
                o_url = cfg.get("ollama_url", DEFAULT_CONFIG["ollama_url"])
                o_origin = resources._ollama_origin(o_url)
                if not o_origin:
                    last_err = "ollama skipped (non-loopback url)"
                    self._append_attempt("ollama", "non-loopback url")
                    continue
                o_chat_url = f"{o_origin}/api/chat"
                o_model = cfg["ollama_model"]
                if cfg["mode"] != "ollama" and not self._force_local():
                    can_run, why = resources.can_run_local_llm(ollama_url=o_chat_url, target_model=o_model)
                    if not can_run:
                        last_err = f"ollama skipped ({why})"
                        self._append_attempt("ollama", self._short_failure_tag(why))
                        continue
                model_used = f"ollama:{o_model}"
                self.last_call_count += 1
                o_msgs: list[dict[str, Any]] = []
                if system.strip():
                    o_msgs.append({"role": "system", "content": system.strip()})
                o_msgs.append({"role": "user", "content": prompt})
                o_payload: dict[str, Any] = {
                    "model": o_model,
                    "stream": False,
                    "think": False,
                    "keep_alive": "5m",
                    "messages": o_msgs,
                    "tools": oai_tools,
                    "options": {"temperature": 0.1, "num_predict": max_tokens, "num_ctx": _compute_ollama_num_ctx(prompt, system, oai_tools)},
                }
                code, data, err = self._post_json_timed(
                    provider="ollama",
                    model=o_model,
                    url=o_chat_url,
                    headers={"Content-Type": "application/json"},
                    payload=o_payload,
                    timeout_s=timeout_s,
                )
                if cancel_evt is not None and cancel_evt.is_set():
                    return None, "cancelled"
                if err or not data:
                    last_err = err or f"HTTP {code}"
                    # Local-safe JSON fallback if Ollama lacks native tools; cooled cloud providers are skipped automatically.
                    # Always validate fallback output through validator_fn (never bypass validation).
                    if code == 400 or "does not support tools" in last_err.lower():
                        fb_cand, fb_prov = self.ask_json(prompt, system=system, max_tokens=max_tokens, timeout_s=timeout_s, task_type=norm_task, cancel_evt=cancel_evt)
                        ok_fb, fb_err = _validate_candidate(fb_cand)
                        if ok_fb and fb_cand is not None:
                            return fb_cand, f"{fb_prov}:json_fallback"
                        raw_bad = fb_cand
                        saw_validation_fail = True
                        last_err = fb_err
                        break
                    self._note_provider_failure(
                        "ollama",
                        last_err,
                        model=o_model,
                        exhausted=(self.classify_provider_error(last_err) == "ollama_oom"),
                    )
                    self._append_attempt("ollama", self._short_failure_tag(last_err))
                    continue
                self._clear_cooldown("ollama", model=o_model)
                msg_o = data.get("message") or {}
                tcs_o = msg_o.get("tool_calls") or []
                if tcs_o and isinstance(tcs_o[0], dict):
                    fn_o = tcs_o[0].get("function") or {}
                    cand = normalize_tool_call_to_decision(str(fn_o.get("name") or ""), fn_o.get("arguments"), allowed_names=allowed_names)
                elif msg_o.get("content"):
                    cand = extract_json_object(str(msg_o["content"]))
            elif prov in {"openrouter", "openai"} or prov.startswith("custom:"):
                if prov == "openrouter":
                    key = self.get_key("openrouter")
                    if not key:
                        continue
                    url = _OPENROUTER_URL
                    model = cfg["openrouter_model"]
                    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
                elif prov == "openai":
                    key = self.get_key("openai")
                    if not key:
                        continue
                    url = _OPENAI_CHAT_URL
                    model = cfg.get("openai_model") or DEFAULT_CONFIG["openai_model"]
                    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
                else:
                    cname = prov.split(":", 1)[1]
                    info = self._sanitize_custom_providers(self._load_raw_config_dict().get("custom_providers")).get(cname)
                    if not info or not info.get("enabled", True):
                        continue
                    url = str(info["base_url"])
                    is_local = url.lower().startswith(("http://127.0.0.1", "http://localhost", "http://[::1]"))
                    key = self.get_key(cname) or ("local" if is_local else "")
                    if not key:
                        continue
                    model = str(info["model"])
                    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
                model_used = f"{prov}:{model}"
                self.last_call_count += 1
                c_msgs: list[dict[str, Any]] = []
                if system.strip():
                    c_msgs.append({"role": "system", "content": system.strip()})
                c_msgs.append({"role": "user", "content": prompt})
                c_payload: dict[str, Any] = {
                    "model": model,
                    "messages": c_msgs,
                    "tools": oai_tools,
                    "tool_choice": "auto",
                    "max_tokens": max_tokens,
                    "temperature": 0.1,
                }
                code, data, err = self._post_json_timed(
                    provider=prov,
                    model=model,
                    url=url,
                    headers=headers,
                    payload=c_payload,
                    timeout_s=timeout_s,
                    secrets=self._active_secrets(),
                )
                if cancel_evt is not None and cancel_evt.is_set():
                    return None, "cancelled"
                if err or not data:
                    last_err = err or f"HTTP {code}"
                    fail_msg = last_err if (f"http {code}" in last_err.lower() or not code) else f"HTTP {code}: {last_err}"
                    self._note_provider_failure(prov, fail_msg, model=model)
                    self._append_attempt(prov, self._short_failure_tag(fail_msg))
                    continue
                self._clear_cooldown(prov, model=model)
                msg_c = ((data.get("choices") or [{}])[0].get("message") or {})
                tcs_c = msg_c.get("tool_calls") or []
                if tcs_c and isinstance(tcs_c[0], dict):
                    fn_c = tcs_c[0].get("function") or {}
                    cand = normalize_tool_call_to_decision(str(fn_c.get("name") or ""), fn_c.get("arguments"), allowed_names=allowed_names)
                elif msg_c.get("content"):
                    cand = extract_json_object(str(msg_c["content"]))
            else:
                continue

            ok_v, v_err = _validate_candidate(cand)
            if ok_v and cand is not None:
                return cand, f"{model_used}:native_tool"
            raw_bad = cand
            saw_validation_fail = True
            last_err = v_err
            self._append_attempt(prov, "invalid tool output")
            continue

        # Single repair retry fallback via JSON mode ONLY when a provider responded with invalid output.
        if saw_validation_fail:
            if cancel_evt is not None and cancel_evt.is_set():
                return None, "cancelled"
            repair_prompt = (
                f"{prompt}\n\n"
                f"Previous output was invalid ({last_err}). "
                f"Previous JSON: {json.dumps(raw_bad, ensure_ascii=False)[:400] if raw_bad else '(none)'}\n"
                "Fix it and return ONE valid JSON object ONLY."
            )
            repaired, rep_prov = self.ask_json(
                repair_prompt,
                system=system,
                max_tokens=max_tokens,
                timeout_s=timeout_s,
                task_type=norm_task,
                cancel_evt=cancel_evt,
            )
            ok_r, _r_err = _validate_candidate(repaired)
            if ok_r and repaired is not None:
                return repaired, f"{rep_prov}:repaired"
            self.last_all_failed = False
            self.last_error_summary = scrub_secrets(f"validation_failed:{last_err}", self._active_secrets())
            return None, f"validation_failed:{last_err}"
        self.last_all_failed = True
        self.last_error_summary = scrub_secrets("; ".join(f"{p}={t}" for p, t in self.snapshot_attempts()) or last_err, self._active_secrets())
        return None, last_err

    def transcribe_audio(self, pcm: bytes, rate: int = 16000, *, timeout_s: float = 10.0) -> BrainReply:
        """Transcribe English/Hindi/Hinglish PCM16 audio via Gemini Flash (offline mode skips cleanly)."""
        cfg = self.load_config()
        if cfg["mode"] == "ollama" or not self.get_key("gemini"):
            return BrainReply(False, "", error="Gemini STT unavailable")
        max_bytes = max(3200, int(rate) * 2 * 20)
        if len(pcm) > max_bytes:
            return BrainReply(False, "", "gemini", cfg["gemini_model"], "HTTP 413: audio clip exceeds 20s limit for Gemini STT")
        from .user_config import wake_phrase

        wp = wake_phrase()
        stt_prompt = (
            f"Transcribe this voice clip verbatim. The speaker talks to a Windows desktop assistant named Aero "
            f"(wake phrase: '{wp}') in English, Hindi, or mixed Hinglish. Return ONLY the exact spoken words: "
            "use natural Devanagari for pure Hindi sentences, English for English sentences, and clear Roman Hinglish "
            "or Devanagari+English app names for mixed Hinglish commands (e.g. 'WhatsApp open karo', 'Chrome band karo'). "
            "If there is only silence or noise, return an empty string."
        )
        return self._call_gemini(
            stt_prompt,
            cfg=cfg,
            audio_wav=_pcm_to_wav(pcm, rate),
            allow_empty=True,
            temperature=0.0,
            max_tokens=300,
            timeout_s=timeout_s,
        )
