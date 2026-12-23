"""Unified Bring-Your-Own-API (BYO) presets, masked status, probing, and TOML export."""

from __future__ import annotations

import getpass
import sys
import time
from typing import Any

import httpx

from aero_core import config as core_config

from .brain import (
    AeroBrain,
    KEY_MAP,
    _BUILTIN_PROVIDERS,
    _CUSTOM_NAME_RE,
    _is_allowed_custom_env_var,
    _normalize_custom_base_url,
    load_dotenv,
    remove_env_key,
    save_env_key,
    scrub_secrets,
)

_REQUIRED_UNTRUSTED = frozenset({"base_urls", "keys", "key_envs", "provider", "allowed_providers"})
_ANTHROPIC_VERSION = "2023-06-01"

BYO_PRESETS: dict[str, dict[str, Any]] = {
    "openai": {
        "name": "openai",
        "base_url": core_config.DEFAULT_BASE_URLS["openai"],
        "default_model": "gpt-4o-mini",
        "api_key_env": "OPENAI_API_KEY",
        "protocol": "openai-compatible",
        "requires_key": True,
        "supports_vision": True,
        "local": False,
        "builtin": True,
    },
    "anthropic": {
        "name": "anthropic",
        "base_url": core_config.DEFAULT_BASE_URLS["anthropic"],
        "default_model": "claude-sonnet-4-20250514",
        "api_key_env": "ANTHROPIC_API_KEY",
        "protocol": "anthropic",
        "requires_key": True,
        "supports_vision": True,
        "local": False,
        "builtin": False,
    },
    "deepseek": {
        "name": "deepseek",
        "base_url": core_config.DEFAULT_BASE_URLS["deepseek"],
        "default_model": "deepseek-chat",
        "api_key_env": "DEEPSEEK_API_KEY",
        "protocol": "openai-compatible",
        "requires_key": True,
        "supports_vision": False,
        "local": False,
        "builtin": False,
    },
    "gemini": {
        "name": "gemini",
        "base_url": core_config.DEFAULT_BASE_URLS["gemini"],
        "default_model": "gemini-2.5-flash-lite",
        "api_key_env": "GEMINI_API_KEY",
        "protocol": "gemini",
        "requires_key": True,
        "supports_vision": True,
        "local": False,
        "builtin": True,
    },
    "groq": {
        "name": "groq",
        "base_url": "https://api.groq.com/openai/v1",
        "default_model": "qwen/qwen3.8-27b",
        "api_key_env": "GROQ_API_KEY",
        "protocol": "openai-compatible",
        "requires_key": True,
        "supports_vision": False,
        "local": False,
        "builtin": True,
    },
    "openrouter": {
        "name": "openrouter",
        "base_url": core_config.DEFAULT_BASE_URLS["openrouter"],
        "default_model": "openrouter/free",
        "api_key_env": "OPENROUTER_API_KEY",
        "protocol": "openai-compatible",
        "requires_key": True,
        "supports_vision": True,
        "local": False,
        "builtin": True,
    },
    "ollama": {
        "name": "ollama",
        "base_url": core_config.DEFAULT_BASE_URLS["ollama"],
        "default_model": "qwen3.5:2b",
        "api_key_env": "",
        "protocol": "ollama",
        "requires_key": False,
        "supports_vision": True,
        "local": True,
        "builtin": True,
    },
    "lmstudio": {
        "name": "lmstudio",
        "base_url": core_config.DEFAULT_BASE_URLS["lmstudio"],
        "default_model": "local-model",
        "api_key_env": "LMSTUDIO_API_KEY",
        "protocol": "openai-compatible",
        "requires_key": False,
        "supports_vision": False,
        "local": True,
        "builtin": False,
    },
    "vllm": {
        "name": "vllm",
        "base_url": core_config.DEFAULT_BASE_URLS["vllm"],
        "default_model": "local-model",
        "api_key_env": "VLLM_API_KEY",
        "protocol": "openai-compatible",
        "requires_key": False,
        "supports_vision": False,
        "local": True,
        "builtin": False,
    },
    "openai-compatible": {
        "name": "openai-compatible",
        "base_url": core_config.DEFAULT_BASE_URLS["openai-compatible"],
        "default_model": "local-model",
        "api_key_env": "OPENAI_COMPATIBLE_API_KEY",
        "protocol": "openai-compatible",
        "requires_key": False,
        "supports_vision": False,
        "local": True,
        "builtin": False,
    },
}


def verify_cwd_trust_guards() -> bool:
    """Confirm aero_core's working-directory untrusted key guard remains intact."""
    return _REQUIRED_UNTRUSTED.issubset(core_config.CWD_CONFIG_UNTRUSTED)


def list_byo_presets() -> list[dict[str, Any]]:
    """Return ordered BYO provider preset metadata (contains zero secrets)."""
    return [dict(BYO_PRESETS[k]) for k in sorted(BYO_PRESETS)]


def _is_loopback_url(url: str) -> bool:
    return (url or "").strip().lower().startswith(("http://127.0.0.1", "http://localhost", "http://[::1]"))


def _resolve_chat_url(base_url: str, protocol: str) -> str:
    clean = (base_url or "").strip().rstrip("/")
    low = clean.lower()
    if protocol == "anthropic":
        return clean if low.endswith("/messages") else f"{clean}/messages"
    if protocol == "gemini":
        return clean
    if protocol == "ollama":
        return clean if low.endswith("/chat/completions") else f"{clean}/chat/completions"
    return _normalize_custom_base_url(clean, protocol=protocol)


def _has_core_env_key(brain: AeroBrain, vendor: str) -> bool:
    env_names = core_config.DEFAULT_KEY_ENVS.get(vendor, ())
    if not env_names:
        return False
    load_dotenv(brain.env_path, environ=brain.environ, override=False)
    return any(bool((brain.environ.get(name) or "").strip()) for name in env_names)


def list_byo_providers(brain: AeroBrain) -> list[dict[str, Any]]:
    """Return a unified, secret-masked view of built-in, custom, and aero_core env providers."""
    load_dotenv(brain.env_path, environ=brain.environ, override=False)
    cfg = brain.load_config()
    custom_map = brain._custom_providers_map()
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()

    for name in ("groq", "gemini", "openrouter", "openai", "ollama"):
        preset = BYO_PRESETS[name]
        model_key = f"{name}_model"
        key_set = True if name == "ollama" else bool(brain.get_key(name))
        if not key_set:
            key_set = _has_core_env_key(brain, name)
        rows.append(
            {
                "name": name,
                "source": "builtin",
                "base_url": preset["base_url"],
                "model": cfg.get(model_key, preset["default_model"]),
                "api_key_env": preset["api_key_env"],
                "protocol": preset["protocol"],
                "requires_key": bool(preset["requires_key"]),
                "supports_vision": bool(preset["supports_vision"]),
                "key_set": key_set,
                "enabled": True,
            }
        )
        seen.add(name)

    for cname, info in sorted(custom_map.items()):
        preset = BYO_PRESETS.get(cname, {})
        env_var = str(info.get("api_key_env") or "")
        protocol = str(info.get("protocol") or preset.get("protocol") or "openai-compatible")
        key_set = bool((brain.environ.get(env_var) or "").strip()) if env_var else False
        rows.append(
            {
                "name": cname,
                "source": "custom",
                "base_url": str(info.get("base_url") or ""),
                "model": str(info.get("model") or ""),
                "api_key_env": env_var,
                "protocol": protocol,
                "requires_key": bool(preset.get("requires_key", not _is_loopback_url(str(info.get("base_url") or "")))),
                "supports_vision": bool(info.get("supports_vision", False)),
                "key_set": key_set,
                "enabled": bool(info.get("enabled", True)),
            }
        )
        seen.add(cname)

    for pname, preset in sorted(BYO_PRESETS.items()):
        if pname in seen or preset.get("builtin"):
            continue
        env_var = str(preset.get("api_key_env") or "")
        key_set = bool((brain.environ.get(env_var) or "").strip()) if env_var else False
        if key_set or _has_core_env_key(brain, pname):
            rows.append(
                {
                    "name": pname,
                    "source": "env",
                    "base_url": preset["base_url"],
                    "model": preset["default_model"],
                    "api_key_env": env_var,
                    "protocol": preset["protocol"],
                    "requires_key": bool(preset["requires_key"]),
                    "supports_vision": bool(preset["supports_vision"]),
                    "key_set": True,
                    "enabled": True,
                }
            )
    return rows


def configure_byo_provider(
    brain: AeroBrain,
    name: str,
    *,
    base_url: str = "",
    model: str = "",
    api_key_env: str = "",
    api_key: str = "",
    vision: bool | None = None,
    protocol: str = "",
) -> tuple[bool, str]:
    """Configure a built-in or custom BYO provider (storing secrets in .env only)."""
    cname = (name or "").strip().lower()
    if not cname or not _CUSTOM_NAME_RE.match(cname):
        return False, f"Invalid provider name '{name}'. Use lowercase letters, digits, '-' or '_'."
    preset = BYO_PRESETS.get(cname)

    # Built-in providers keep their native brain.py config path.
    if cname in _BUILTIN_PROVIDERS and cname != "auto":
        if api_key_env and api_key_env.strip() and api_key_env.strip() != KEY_MAP.get(cname, ""):
            return False, f"Built-in provider '{cname}' uses fixed env var '{KEY_MAP.get(cname, '')}'."
        if cname != "ollama" and api_key and api_key.strip():
            try:
                var_name, env_path = save_env_key(cname, api_key.strip(), env_path=brain.env_path, environ=brain.environ)
            except ValueError as exc:
                return False, str(exc)
            if model and model.strip() and cname in {"gemini", "groq", "openrouter"}:
                cfg = brain.load_config()
                cfg[f"{cname}_model"] = model.strip()
                brain.save_config(cfg)
            return True, f"Updated built-in provider '{cname}' key in {env_path.name} ({var_name})."
        if model and model.strip() and cname in {"ollama", "gemini", "groq", "openrouter"}:
            cfg = brain.load_config()
            cfg[f"{cname}_model"] = model.strip()
            brain.save_config(cfg)
            return True, f"Updated built-in provider '{cname}' model to '{model.strip()}'."
        if cname == "ollama":
            return True, f"Built-in local provider 'ollama' is ready ({brain.load_config().get('ollama_model')})."
        return False, f"Provide an API key or --model for built-in provider '{cname}'."

    eff_protocol = (protocol or (preset["protocol"] if preset else "openai-compatible")).strip().lower()
    if eff_protocol not in {"openai-compatible", "anthropic"}:
        return False, f"Unsupported BYO protocol '{eff_protocol}'. Choose 'openai-compatible' or 'anthropic'."
    eff_url = (base_url or (preset["base_url"] if preset else "")).strip()
    if not eff_url:
        return False, f"Missing --base-url for custom provider '{cname}'."
    eff_model = (model or (preset["default_model"] if preset else "")).strip()
    if not eff_model:
        return False, f"Missing --model for provider '{cname}'."
    eff_env = (api_key_env or (preset["api_key_env"] if preset else f"{cname.upper().replace('-', '_')}_API_KEY")).strip()
    if not _is_allowed_custom_env_var(eff_env):
        return False, f"Refused env variable name '{eff_env}' (must be an allowed *_API_KEY / *_KEY / *_TOKEN name)."
    eff_vision = bool(preset["supports_vision"]) if (vision is None and preset) else bool(vision)

    try:
        entry = brain.add_custom_provider(
            cname,
            eff_url,
            eff_model,
            api_key_env=eff_env,
            supports_vision=eff_vision,
            api_key=api_key.strip() if api_key and api_key.strip() else None,
            protocol=eff_protocol,
        )
    except ValueError as exc:
        return False, str(exc)
    key_state = "key saved in .env" if (api_key and api_key.strip()) else ("local/no-key" if _is_loopback_url(entry["base_url"]) else f"expects {entry['api_key_env']}")
    return True, f"Configured BYO provider '{entry['name']}' ({entry['model']}, {entry.get('protocol', eff_protocol)}, {key_state})."


def remove_byo_provider(brain: AeroBrain, name: str, *, delete_key: bool = False) -> tuple[bool, str]:
    """Remove a custom BYO provider (or only its key if built-in)."""
    cname = (name or "").strip().lower()
    if cname in _BUILTIN_PROVIDERS and cname != "auto":
        if not delete_key or cname == "ollama":
            return False, f"'{cname}' is a built-in provider; pass --delete-key to remove its stored key."
        try:
            removed, var = remove_env_key(cname, env_path=brain.env_path, environ=brain.environ)
        except ValueError as exc:
            return False, str(exc)
        return removed, (f"Removed {var} from {brain.env_path.name}." if removed else f"{var} was not set.")
    return brain.remove_custom_provider(cname, delete_key=delete_key)


def probe_byo_provider(brain: AeroBrain, name: str, *, timeout_s: float = 5.0) -> dict[str, Any]:
    """Send a minimal 1-token connectivity probe to a configured BYO provider over httpx."""
    cname = (name or "").strip().lower()
    load_dotenv(brain.env_path, environ=brain.environ, override=False)
    secrets = brain._active_secrets()

    custom = brain._custom_providers_map().get(cname)
    preset = BYO_PRESETS.get(cname)
    cfg = brain.load_config()

    if custom is not None:
        base_url = str(custom["base_url"])
        model = str(custom["model"])
        protocol = str(custom.get("protocol") or (preset["protocol"] if preset else "openai-compatible"))
        key = (brain.environ.get(str(custom["api_key_env"])) or "").strip()
    elif preset is not None:
        base_url = str(preset["base_url"])
        model = cfg.get(f"{cname}_model", str(preset["default_model"])) if cname in {"gemini", "groq", "openrouter", "ollama"} else str(preset["default_model"])
        protocol = str(preset["protocol"])
        key = brain.get_key(cname)
        if not key and preset.get("api_key_env"):
            key = (brain.environ.get(str(preset["api_key_env"])) or "").strip()
    else:
        return {"ok": False, "name": cname, "protocol": "", "latency_ms": 0.0, "status_code": 0, "error": f"Provider '{cname}' is not configured."}

    is_local = _is_loopback_url(base_url)
    if not key and not is_local and protocol != "ollama":
        return {"ok": False, "name": cname, "protocol": protocol, "model": model, "latency_ms": 0.0, "status_code": 0, "error": f"API key not set for '{cname}'."}

    t0 = time.perf_counter()
    try:
        if protocol == "anthropic":
            url = _resolve_chat_url(base_url, protocol)
            headers = {
                "x-api-key": key,
                "anthropic-version": _ANTHROPIC_VERSION,
                "content-type": "application/json",
            }
            payload: dict[str, Any] = {
                "model": model,
                "max_tokens": 8,
                "messages": [{"role": "user", "content": "Reply ok"}],
            }
            resp = httpx.post(url, headers=headers, json=payload, timeout=timeout_s)
        elif protocol == "gemini":
            url = f"{base_url.rstrip('/')}/models/{model}:generateContent"
            headers = {"x-goog-api-key": key, "content-type": "application/json"}
            payload = {"contents": [{"parts": [{"text": "Reply ok"}]}], "generationConfig": {"maxOutputTokens": 8}}
            resp = httpx.post(url, headers=headers, json=payload, timeout=timeout_s)
        else:
            url = _resolve_chat_url(base_url, "openai-compatible")
            headers = {"Authorization": f"Bearer {key or 'local'}", "content-type": "application/json"}
            payload = {
                "model": model,
                "max_tokens": 8,
                "messages": [{"role": "user", "content": "Reply ok"}],
            }
            resp = httpx.post(url, headers=headers, json=payload, timeout=timeout_s)
    except Exception as exc:
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "ok": False,
            "name": cname,
            "protocol": protocol,
            "model": model,
            "latency_ms": dt_ms,
            "status_code": 0,
            "error": scrub_secrets(str(exc), secrets)[:240],
        }

    dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    ok = 200 <= resp.status_code < 300
    err = "" if ok else scrub_secrets(f"HTTP {resp.status_code}: {resp.text[:220]}", secrets)
    return {
        "ok": ok,
        "name": cname,
        "protocol": protocol,
        "model": model,
        "latency_ms": dt_ms,
        "status_code": int(resp.status_code),
        "error": err,
    }


def export_aero_core_toml_snippet(brain: AeroBrain) -> str:
    """Export a non-secret TOML snippet referencing env-var names only (for ~/.config/aero/config.toml)."""
    rows = list_byo_providers(brain)
    lines = [
        "# Generated by `aero brain byo` — env-var names only, NEVER API keys.",
        "# Place in ~/.config/aero/config.toml (never commit secrets; ./aero_core.toml ignores base_urls/key_envs).",
        "",
        "[base_urls]",
    ]
    for r in rows:
        if r["source"] in {"custom", "env"} or r["name"] in {"openai", "openrouter", "gemini", "ollama"}:
            base = str(r["base_url"]).rstrip("/")
            for suffix in ("/chat/completions", "/messages"):
                if base.lower().endswith(suffix):
                    base = base[: -len(suffix)]
            lines.append(f'"{r["name"]}" = "{base}"')
    lines.append("")
    lines.append("[key_envs]")
    for r in rows:
        env_var = str(r.get("api_key_env") or "")
        if env_var and (r["key_set"] or r["source"] == "custom"):
            lines.append(f'"{r["name"]}" = ["{env_var}"]')
    return "\n".join(lines) + "\n"


def read_key_from_input(provider_name: str, *, use_stdin: bool = False, is_local: bool = False) -> str:
    """Read an API key from stdin or masked prompt without echoing it in CLI args."""
    if use_stdin:
        return sys.stdin.readline().strip()
    if is_local:
        return ""
    if getattr(sys.stdin, "isatty", lambda: False)():
        return getpass.getpass(f"Enter API key for {provider_name} (Enter to skip): ").strip()
    return ""
