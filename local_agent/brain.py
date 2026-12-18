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

DEFAULT_HOME_DIR = Path.home() / ".aero"
DEFAULT_ENV_PATH = DEFAULT_HOME_DIR / ".env"
DEFAULT_CONFIG_PATH = DEFAULT_HOME_DIR / "brain.json"

VALID_MODES = ("auto", "ollama", "gemini", "openrouter", "groq")
TASK_PROVIDER_ORDER: dict[str, tuple[str, ...]] = {
    "simple": ("groq", "gemini", "openrouter", "ollama"),
    "summarize": ("groq", "gemini", "openrouter", "ollama"),
    "coding": ("gemini", "groq", "openrouter", "ollama"),
    "reasoning": ("gemini", "openrouter", "groq", "ollama"),
    "vision": ("gemini", "openrouter", "ollama"),  # Groq chat is text-only
    "json": ("groq", "gemini", "openrouter", "ollama"),
    "general": ("gemini", "groq", "openrouter", "ollama"),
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
    "gemini_model": "gemini-2.5-flash-lite",
    "openrouter_model": "openrouter/free",
    "groq_model": "qwen/qwen3.8-27b",
    "groq_stt_model": "whisper-large-v3-turbo",
    "ollama_url": "http://127.0.0.1:11434/api/chat",
}

_GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"
_OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
_GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
_GROQ_STT_URL = "https://api.groq.com/openai/v1/audio/transcriptions"

_SECRET_RE = re.compile(
    r'(?i)(?:--header(?:=|\s+)(?:"[^"]*"|\'[^\']*\'|[^\s:=]+[:=]\s*\S+|\S+)'
    r'|X-Goog-Api-Key[:=]\s*(?:"[^"]*"|\'[^\']*\'|\S+)'
    r'|Bearer\s+(?:"[^"]*"|\'[^\']*\'|[^\s"\',;)]+))'
    r'|(?:AIza[0-9A-Za-z\-_]{18,}'
    r'|sk-or-v1-[0-9A-Za-z\-_]{16,}'
    r'|gsk_[0-9A-Za-z]{20,}'
    r'|sk-[0-9A-Za-z\-_]{18,}'
    r'|ghp_[0-9A-Za-z]{20,}'
    r'|github_pat_[0-9A-Za-z_]{20,}'
    r'|gho_[0-9A-Za-z]{20,}'
    r'|AQ\.[0-9A-Za-z\-_.]{12,}'
    r'|xox[abprs]-[0-9A-Za-z\-]{10,}'
    r'|tvly-[0-9A-Za-z\-_]{12,}'
    r'|fc-[0-9A-Za-z\-_]{12,}'
    r'|pplx-[0-9A-Za-z\-_]{12,})'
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
    if not var_name and allow_custom and re.match(r"^[A-Z][A-Z0-9_]{1,63}_(?:API_)?KEY$", raw_name):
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

    env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    env = os.environ if environ is None else environ
    env[var_name] = clean_val
    return var_name, env_path


_CUSTOM_NAME_RE = re.compile(r"^[a-z][a-z0-9_-]{1,24}$")
_CUSTOM_ENV_RE = re.compile(r"^[A-Z][A-Z0-9_]{1,63}$")
_BUILTIN_PROVIDERS = frozenset({"auto", "ollama", "gemini", "groq", "openrouter", "openai"})


def _normalize_custom_base_url(url: str) -> str:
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
    if not low.endswith("/chat/completions"):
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
            env_path.write_text(("\n".join(new_lines) + "\n") if new_lines else "", encoding="utf-8")
    env = os.environ if environ is None else environ
    if var_name in env:
        env.pop(var_name, None)
        removed = True
    return removed, var_name


def scrub_secrets(text: str, extra: tuple[str, ...] = ()) -> str:
    """Remove API keys or known token patterns from logs or spoken errors."""
    out = text or ""
    for secret in extra:
        s = (secret or "").strip()
        if len(s) >= 8:
            out = out.replace(s, "***")
    return _SECRET_RE.sub("***", out)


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


def _http_post_raw(
    url: str,
    headers: dict[str, str],
    body: bytes,
    *,
    timeout_s: float = 12.0,
    secrets: tuple[str, ...] = (),
) -> tuple[int, dict[str, Any] | None, str]:
    hdrs = {"User-Agent": "Aero/1.0", **headers}
    try:
        client = _get_http_client()
        resp = client.post(url, content=body, headers=hdrs, timeout=timeout_s)
        code = int(resp.status_code)
        raw = resp.text
        if code >= 400:
            msg = scrub_secrets(f"HTTP {code}: {raw[:240] or resp.reason_phrase}", secrets)
            return code, None, msg
        return code, json.loads(raw), ""
    except httpx.HTTPStatusError as exc:
        code = int(exc.response.status_code)
        err_body = (exc.response.text or "")[:240]
        msg = scrub_secrets(f"HTTP {code}: {err_body or exc.response.reason_phrase}", secrets)
        return code, None, msg
    except Exception as exc:
        return 0, None, scrub_secrets(str(exc), secrets)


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
    ) -> None:
        self.env_path = env_path or DEFAULT_ENV_PATH
        self.config_path = config_path or DEFAULT_CONFIG_PATH
        self.environ: MutableMapping[str, str] = os.environ if environ is None else environ
        self._fixed_mode = mode if mode in VALID_MODES else None
        self._model_override = (model_override or "").strip() or None
        self._cooldown_until: dict[str, float] = {}
        load_dotenv(self.env_path, environ=self.environ, override=False)

    def _is_cooled_down(self, provider: str) -> bool:
        return time.monotonic() < float(self._cooldown_until.get(provider, 0.0))

    def _note_provider_failure(self, provider: str, error: str) -> None:
        if provider == "ollama":
            return
        err = error or ""
        low = err.lower()
        if "text-only" in low:
            return
        dur = 0.0
        if "http 401" in low or "http 403" in low or "http 404" in low:
            dur = 180.0
        elif "http 429" in low or "quota" in low:
            dur = 300.0 if "quota" in low else 60.0
        if dur > 0.0:
            self._cooldown_until[provider] = time.monotonic() + dur

    def _clear_cooldown(self, provider: str) -> None:
        self._cooldown_until.pop(provider, None)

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
            try:
                base_url = _normalize_custom_base_url(str(item.get("base_url") or ""))
            except ValueError:
                continue
            model = str(item.get("model") or "").strip()
            env_var = str(item.get("api_key_env") or "").strip()
            if not model or not _CUSTOM_ENV_RE.match(env_var):
                continue
            out[cname] = {
                "name": cname,
                "base_url": base_url,
                "model": model,
                "api_key_env": env_var,
                "supports_vision": bool(item.get("supports_vision", False)),
                "enabled": bool(item.get("enabled", True)),
            }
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
    ) -> dict[str, Any]:
        """Register an OpenAI-compatible custom or multimodal API endpoint (key stored in .env only)."""
        cname = (name or "").strip().lower()
        if not _CUSTOM_NAME_RE.match(cname) or cname in _BUILTIN_PROVIDERS:
            raise ValueError(f"Invalid custom provider name '{name}'. Use lowercase letters/digits/-/_ (not a built-in name).")
        clean_url = _normalize_custom_base_url(base_url)
        clean_model = (model or "").strip()
        if not clean_model or any(ch.isspace() for ch in clean_model):
            raise ValueError("Model name cannot be empty or contain spaces.")
        env_var = (api_key_env or f"{re.sub(r'[^A-Z0-9]+', '_', cname.upper())}_API_KEY").strip()
        if not _CUSTOM_ENV_RE.match(env_var):
            raise ValueError(f"Invalid env variable name '{env_var}'. Use UPPER_SNAKE_CASE.")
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
        entry = {
            "name": cname,
            "base_url": clean_url,
            "model": clean_model,
            "api_key_env": env_var,
            "supports_vision": bool(supports_vision),
            "enabled": True,
        }
        custom_map[cname] = entry
        out_payload: dict[str, Any] = {**clean_cfg, "custom_providers": custom_map}
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        self.config_path.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")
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
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        self.config_path.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")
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
                order = [pref] + [p for p in ("gemini", "groq", "openrouter") if p != pref]
                target = next((p for p in order if p in ("gemini", "groq", "openrouter") and self.get_key(p)), "ollama")
            key = f"{target}_model"
            if key in cfg:
                cfg[key] = self._model_override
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
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        self.config_path.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")
        return clean

    def set_mode(self, mode: str, *, model: str | None = None) -> dict[str, str]:
        m = (mode or "").strip().lower()
        if m not in VALID_MODES:
            raise ValueError(f"Unsupported brain '{mode}'. Choose auto, gemini, groq, openrouter, or ollama.")
        self._model_override = None
        cfg = self.load_config()
        cfg["mode"] = m
        if m in {"gemini", "openrouter", "groq"}:
            cfg["cloud_first"] = m
        if model and model.strip():
            key = f"{m}_model" if m in {"ollama", "gemini", "openrouter", "groq"} else ""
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
        return (self.environ.get(var) or "").strip()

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
            if any(bool(self.get_key(p)) for p in ("gemini", "groq", "openrouter")):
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
                return chain
            pref = cfg.get("cloud_first", "gemini")
            base = list(TASK_PROVIDER_ORDER["general"][:3])
            order = [pref] + [p for p in base if p != pref] if pref in base else base
            chain = [p for p in order if self.get_key(p)]
            if vision:
                # Groq chat is text-only; keep vision-capable keyed cloud providers ahead of local Ollama.
                chain = [p for p in chain if p != "groq"]
            chain.extend(custom_chain)
            chain.append("ollama")
            return chain
        fb = (mode == "auto") if allow_fallback is None else allow_fallback
        if vision and mode == "groq":
            vis_chain: list[str] = ["groq"]
            if allow_fallback is not False:
                for alt in ("gemini", "openrouter"):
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
            else:
                head = f"Auto (Local Ollama {cfg['ollama_model']})"
        extra_custom = ""
        c_list = self.list_custom_providers()
        if c_list:
            vis_n = sum(1 for c in c_list if c.get("supports_vision"))
            extra_custom = f", Custom={len(c_list)}" + (f" ({vis_n} vision)" if vis_n else "")
        return f"{head} | Keys: Gemini={g_set}, Groq={q_set}, OpenRouter={o_set}{extra_custom}"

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
        code, data, err = _http_post_json(url, headers, payload, timeout_s=timeout_s, secrets=self._active_secrets())
        if err or not data:
            return BrainReply(False, "", "gemini", model, err or f"HTTP {code}")
        cands = data.get("candidates") or []
        if not cands:
            return BrainReply(True, "", "gemini", model) if allow_empty else BrainReply(False, "", "gemini", model, "Empty Gemini response")
        res_parts = (cands[0].get("content") or {}).get("parts") or []
        txt = "".join(str(p.get("text", "")) for p in res_parts if isinstance(p, dict)).strip()
        if not txt and not allow_empty:
            return BrainReply(False, "", "gemini", model, "No text returned by Gemini")
        return BrainReply(True, txt, "gemini", model)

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
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json", **(extra_headers or {})}
        code, data, err = _http_post_json(url, headers, payload, timeout_s=timeout_s, secrets=self._active_secrets())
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
        if not txt:
            return BrainReply(False, "", provider, model, f"No text returned by {provider}")
        return BrainReply(True, txt, provider, model)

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
        return self._call_openai_chat(
            provider="openrouter",
            url=_OPENROUTER_URL,
            key=self.get_key("openrouter"),
            model=cfg["openrouter_model"],
            prompt=prompt,
            system=system,
            image_png=image_png,
            json_mode=json_mode,
            max_tokens=max_tokens,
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
        model = cfg["groq_model"]
        extra_payload: dict[str, Any] | None = None
        tokens = max_tokens
        if "qwen" in model:
            extra_payload = {"reasoning_effort": "none"}
        elif "gpt-oss" in model:
            extra_payload = {"reasoning_effort": "low"}
            tokens = max(max_tokens, 512)
        return self._call_openai_chat(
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
        num_ctx: int = 2048,
        keep_alive: str = "5m",
        timeout_s: float = 18.0,
    ) -> BrainReply:
        model = cfg["ollama_model"]
        url = cfg.get("ollama_url", DEFAULT_CONFIG["ollama_url"])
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
                "num_ctx": int(num_ctx),
            },
        }
        if schema is not None:
            payload["format"] = schema
        elif json_mode:
            payload["format"] = "json"
        code, data, err = _http_post_json(
            url, {"Content-Type": "application/json"}, payload, timeout_s=timeout_s, secrets=self._active_secrets()
        )
        if err or not data:
            return BrainReply(False, "", "ollama", model, err or f"HTTP {code}")
        txt = str((data.get("message") or {}).get("content", "")).strip()
        if not txt:
            return BrainReply(False, "", "ollama", model, "Empty Ollama response")
        return BrainReply(True, txt, "ollama", model)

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
        is_local = url.lower().startswith(("http://127.0.0.1", "http://localhost", "http://[::1]"))
        key = self.get_key(cname) or ("local" if is_local else "")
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
    ) -> BrainReply:
        """Ask the configured AI brain for a concise natural-language reply with auto-fallback."""
        norm_task = (task_type or "general").strip().lower()
        if norm_task not in TASK_PROVIDER_ORDER:
            norm_task = "general"
        cfg = self.load_config()
        last_err = "No AI provider available"
        for prov in self._provider_order(task_type=norm_task, allow_fallback=allow_fallback, for_vision=bool(image_png)):
            if self._is_cooled_down(prov):
                last_err = f"{prov} in cooldown"
                continue
            if prov == "gemini":
                rep = self._call_gemini(
                    prompt, cfg=cfg, system=system, image_png=image_png, max_tokens=max_tokens, timeout_s=timeout_s
                )
            elif prov == "groq":
                rep = self._call_groq(
                    prompt, cfg=cfg, system=system, image_png=image_png, max_tokens=max_tokens, timeout_s=timeout_s
                )
            elif prov == "openrouter":
                rep = self._call_openrouter(
                    prompt, cfg=cfg, system=system, image_png=image_png, max_tokens=max_tokens, timeout_s=timeout_s
                )
            elif prov.startswith("custom:"):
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
                    can_run, reason = resources.can_run_local_llm()
                    if not can_run:
                        last_err = f"ollama skipped ({reason}); set AERO_FORCE_LOCAL=1 to override"
                        continue
                rep = self._call_ollama(
                    prompt, cfg=cfg, system=system, image_png=image_png, max_tokens=max_tokens, timeout_s=max(timeout_s, 20.0)
                )
            if rep.ok:
                self._clear_cooldown(prov)
                rep.last_task_type = norm_task
                rep.last_model_used = f"{rep.provider}:{rep.model}" if (rep.provider and rep.model) else rep.model
                return rep
            self._note_provider_failure(prov, rep.error)
            last_err = rep.error or f"{prov} failed"
        return BrainReply(False, "", error=scrub_secrets(last_err, self._active_secrets()), last_task_type=norm_task)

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
    ) -> tuple[dict[str, Any] | None, str]:
        """Request a structured JSON dict from the active brain (falls back to Ollama on error)."""
        norm_task = (task_type or "general").strip().lower()
        if norm_task not in TASK_PROVIDER_ORDER:
            norm_task = "general"
        cfg = self.load_config()
        last_err = ""
        for prov in self._provider_order(task_type=norm_task, allow_fallback=allow_fallback, for_vision=bool(image_png)):
            if self._is_cooled_down(prov):
                last_err = f"{prov} in cooldown"
                continue
            if prov == "ollama":
                if cfg["mode"] != "ollama" and not self._force_local():
                    can_run, reason = resources.can_run_local_llm()
                    if not can_run:
                        last_err = f"ollama skipped ({reason}); set AERO_FORCE_LOCAL=1 to override"
                        continue
                if ollama_fn is not None and image_png is None:
                    obj = ollama_fn()
                    if isinstance(obj, dict):
                        return obj, f"ollama:{cfg['ollama_model']}"
                    last_err = "ollama callback returned non-JSON"
                    continue
                rep = self._call_ollama(
                    prompt, cfg=cfg, system=system, image_png=image_png, json_mode=True, schema=schema, max_tokens=max_tokens, timeout_s=max(timeout_s, 35.0)
                )
            elif prov == "gemini":
                rep = self._call_gemini(
                    prompt, cfg=cfg, system=system, image_png=image_png, json_mode=True, max_tokens=max_tokens, timeout_s=timeout_s
                )
            elif prov == "groq":
                rep = self._call_groq(
                    prompt, cfg=cfg, system=system, image_png=image_png, json_mode=True, max_tokens=max_tokens, timeout_s=timeout_s
                )
            elif prov.startswith("custom:"):
                rep = self._call_custom_provider(
                    prov.split(":", 1)[1],
                    prompt,
                    system=system,
                    image_png=image_png,
                    json_mode=True,
                    max_tokens=max_tokens,
                    timeout_s=timeout_s,
                )
            else:
                rep = self._call_openrouter(
                    prompt, cfg=cfg, system=system, image_png=image_png, json_mode=True, max_tokens=max_tokens, timeout_s=timeout_s
                )
            if rep.ok:
                self._clear_cooldown(prov)
                obj = extract_json_object(rep.text)
                if isinstance(obj, dict):
                    return obj, f"{rep.provider}:{rep.model}"
                last_err = f"{prov} returned non-JSON"
            else:
                self._note_provider_failure(prov, rep.error)
                last_err = rep.error or f"{prov} failed"
        return None, scrub_secrets(last_err or "No AI provider available", self._active_secrets())

    def transcribe_audio_groq(self, pcm: bytes, rate: int = 16000, *, timeout_s: float = 12.0) -> BrainReply:
        """Transcribe English/Hindi/Hinglish PCM16 audio via Groq whisper-large-v3-turbo."""
        cfg = self.load_config()
        key = self.get_key("groq")
        model = cfg.get("groq_stt_model") or "whisper-large-v3-turbo"
        if cfg["mode"] == "ollama" or not key:
            return BrainReply(False, "", "groq", model, "Groq STT unavailable")
        fields = {
            "model": model,
            "response_format": "json",
            "temperature": "0",
            "prompt": (
                "Aero, Himanshu here. Open Chrome, Himanshu profile, Close Chrome, Open WhatsApp, Notepad, "
                "YouTube par video chalao, Chrome open karke Himanshu profile kholkar YouTube chalao, "
                "awaz kam karo, niche scroll karo, स्क्रीन पढ़ो."
            ),
        }
        code, data, err = _http_post_multipart(
            _GROQ_STT_URL,
            {"Authorization": f"Bearer {key}"},
            fields,
            ("audio.wav", "file", _pcm_to_wav(pcm, rate), "audio/wav"),
            timeout_s=timeout_s,
            secrets=self._active_secrets(),
        )
        if err or data is None:
            return BrainReply(False, "", "groq", model, err or f"HTTP {code}")
        return BrainReply(True, str(data.get("text") or "").strip(), "groq", model)

    def transcribe_audio(self, pcm: bytes, rate: int = 16000, *, timeout_s: float = 10.0) -> BrainReply:
        """Transcribe English/Hindi/Hinglish PCM16 audio via Gemini Flash (offline mode skips cleanly)."""
        cfg = self.load_config()
        if cfg["mode"] == "ollama" or not self.get_key("gemini"):
            return BrainReply(False, "", error="Gemini STT unavailable")
        stt_prompt = (
            "Transcribe this voice clip verbatim. The speaker talks to a Windows desktop assistant named Aero "
            "(wake phrase: 'Aero, Himanshu here') in English, Hindi, or mixed Hinglish. Return ONLY the exact spoken words: "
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
            max_tokens=160,
            timeout_s=timeout_s,
        )
