"""Diagnostics, status, logs, offline trace replay, and resource CLI handlers."""

from __future__ import annotations

import argparse
import json
import os
import urllib.request
from collections import deque
from pathlib import Path
from typing import Any

from .brain import DEFAULT_HOME_DIR
from .runner import DEFAULT_UTTERANCE_LOG
from .version import AERO_VERSION

_WHISPER_PROBE_URL = "http://127.0.0.1:8178/"
_OLLAMA_PROBE_URL = "http://127.0.0.1:11434/api/tags"


def _cmd_replay(args: argparse.Namespace, *, cli_mod: Any = None) -> int:
    _cli = cli_mod
    if _cli is None:
        from . import cli as _cli
    from .trace_replay import (
        builtin_regression_traces,
        export_traces_from_jsonl,
        load_trace_file,
        replay_traces,
    )

    exp_from = str(getattr(args, "export_from", "") or "").strip()
    if exp_from:
        out_path = str(getattr(args, "out", "") or "").strip()
        if not out_path:
            _cli._emit(json_mode=args.json, ok=False, command="replay", status="usage_error", error="Pass --out <path> with --export-from.")
            return 2
        brain = _cli._make_brain(args)
        rep = export_traces_from_jsonl(
            Path(exp_from),
            Path(out_path),
            limit=int(getattr(args, "limit", 50) or 50),
            only_failures=bool(getattr(args, "only_failures", False)),
            secrets=brain._active_secrets(),
        )
        human = f"Exported {rep.get('exported', 0)} scrubbed trace(s) to {rep.get('path')}." if rep.get("ok") else str(rep.get("error"))
        _cli._emit(json_mode=args.json, ok=bool(rep.get("ok")), command="replay", status="ok" if rep.get("ok") else "error", data=rep, human_text=human, error=rep.get("error") or None)
        return 0 if rep.get("ok") else 1

    tf = str(getattr(args, "trace_file", "") or "").strip()
    cases = load_trace_file(Path(tf)) if tf else builtin_regression_traces()
    if not cases:
        _cli._emit(json_mode=args.json, ok=False, command="replay", status="empty", error="No replay cases found.")
        return 1
    summary = replay_traces(cases)
    lines = [f"Offline replay: {summary['passed']}/{summary['total']} passed | side_effects_attempted={summary['side_effects_attempted']}"]
    for c in summary["cases"]:
        mark = "PASS" if c["ok"] else "FAIL"
        lines.append(f"  [{mark}] {c['id']} ({c['category']}): {c['detail']}")
    _cli._emit(
        json_mode=args.json,
        ok=bool(summary["ok"]),
        command="replay",
        status="ok" if summary["ok"] else "failed",
        data=summary,
        human_text="\n".join(lines),
    )
    return 0 if summary["ok"] else 1


def _probe_doctor_environment() -> dict[str, Any]:
    """Collect local OCR, Indian TTS voice, voice-venv, and Python/sherpa-onnx diagnostics."""
    import shutil
    import subprocess
    import sys

    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    sherpa_installed = False
    try:
        import importlib.util

        sherpa_installed = importlib.util.find_spec("sherpa_onnx") is not None
    except Exception:
        sherpa_installed = False
    sherpa_note = (
        "Python 3.14 detected: sherpa-onnx wheels may be unavailable; use whisper.cpp :8178 or Python 3.11/3.12 voice-venv."
        if sys.version_info >= (3, 14) and not sherpa_installed
        else ("sherpa-onnx installed" if sherpa_installed else "sherpa-onnx not installed")
    )

    repo_root = Path(__file__).resolve().parent.parent
    voice_venv_dir = repo_root / "voice-venv"
    voice_venv_scripts = voice_venv_dir / ("Scripts" if os.name == "nt" else "bin")
    voice_venv_status = "absent"
    if voice_venv_dir.exists():
        voice_venv_status = "ok" if voice_venv_scripts.is_dir() else "broken_missing_scripts"

    tesseract_hin_available = False
    tesseract_langs: list[str] = []
    if shutil.which("tesseract"):
        try:
            tp = subprocess.run(
                ["tesseract", "--list-langs"],
                capture_output=True,
                text=True,
                timeout=3.0,
            )
            if tp.returncode == 0:
                tesseract_langs = [
                    ln.strip()
                    for ln in (tp.stdout or "").splitlines()
                    if ln.strip() and not ln.lower().startswith("list of available languages")
                ]
                tesseract_hin_available = "hin" in {ln.lower() for ln in tesseract_langs}
        except Exception:
            pass

    winrt_hi_in_available = False
    winrt_ocr_langs: list[str] = []
    onecore_en_in_voices: list[str] = []
    if os.name == "nt":
        ps_cmd = (
            "$ErrorActionPreference='SilentlyContinue'; "
            "[Windows.Media.Ocr.OcrEngine, Windows.Media.Ocr, ContentType=WindowsRuntime] | Out-Null; "
            "$langs = @([Windows.Media.Ocr.OcrEngine]::AvailableRecognizerLanguages | ForEach-Object { $_.LanguageTag }); "
            "$voices = @(Get-ChildItem 'HKLM:\\SOFTWARE\\Microsoft\\Speech_OneCore\\Voices\\Tokens' | "
            "ForEach-Object { (Get-ItemProperty $_.PsPath).'(default)' } | Where-Object { $_ -match 'India|en-IN|Heera|Ravi|Neerja|Prabhat' }); "
            "@{ocr_langs=$langs; en_in_voices=$voices} | ConvertTo-Json -Compress"
        )
        try:
            pp = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_cmd],
                capture_output=True,
                text=True,
                timeout=4.0,
            )
            if pp.returncode == 0 and (pp.stdout or "").strip():
                parsed = json.loads(pp.stdout.strip())
                if isinstance(parsed, dict):
                    raw_langs = parsed.get("ocr_langs") or []
                    if isinstance(raw_langs, str):
                        raw_langs = [raw_langs]
                    winrt_ocr_langs = [str(x) for x in raw_langs if x]
                    winrt_hi_in_available = any(x.lower().startswith("hi") for x in winrt_ocr_langs)
                    raw_voices = parsed.get("en_in_voices") or []
                    if isinstance(raw_voices, str):
                        raw_voices = [raw_voices]
                    onecore_en_in_voices = [str(x) for x in raw_voices if x]
        except Exception:
            pass

    return {
        "version": AERO_VERSION,
        "python_version": py_ver,
        "winrt_hi_in_ocr": winrt_hi_in_available,
        "winrt_ocr_languages": winrt_ocr_langs,
        "tesseract_hin": tesseract_hin_available,
        "tesseract_languages": tesseract_langs,
        "onecore_en_in_voices": onecore_en_in_voices,
        "voice_venv_status": voice_venv_status,
        "voice_venv_path": str(voice_venv_dir),
        "sherpa_onnx_installed": sherpa_installed,
        "sherpa_onnx_compat_note": sherpa_note,
    }


def _cmd_doctor(args: argparse.Namespace, *, cli_mod: Any = None) -> int:
    _cli = cli_mod
    if _cli is None:
        from . import cli as _cli
    import importlib.util

    brain = _cli._make_brain(args)
    cfg = brain.load_config()
    deep = bool(getattr(args, "deep", False))
    live_mcp = bool(getattr(args, "live", False))
    whisper_ok = _cli._probe_http(_cli._WHISPER_PROBE_URL)
    ollama_ok = _cli._probe_http(_cli._OLLAMA_PROBE_URL)
    aero_core_ok = importlib.util.find_spec("aero_core") is not None
    _, mic_lbl = _cli.resolve_input_device(_cli.load_preferred_mic())
    mutex_active = _cli._mutex_held()
    startup_lnk = _cli.startup_shortcut_path().is_file()
    cloud_active = brain.has_active_cloud_key()
    # Exit 3 only if Whisper :8178 is offline OR active ollama-only mode has :11434 down.
    critical_down = (not whisper_ok) or (cfg["mode"] == "ollama" and not ollama_ok)
    warnings: list[str] = []
    if not ollama_ok and cfg["mode"] == "auto":
        warnings.append("Ollama :11434 offline (using cloud fallback)." if cloud_active else "Ollama :11434 offline and no cloud key set.")
    from .doc_edit_skills import pdf_capabilities
    from .social_studio import check_linkedin_api_capability
    from .telegram_approval import telegram_status

    _pdf_caps = pdf_capabilities()
    _li_cap = check_linkedin_api_capability()
    _tg_cap = telegram_status()
    _canva_key_set = bool((os.environ.get("CANVA_API_KEY") or "").strip())
    _smtp_ready = all(bool((os.environ.get(k) or "").strip()) for k in ("AERO_SMTP_HOST", "AERO_SMTP_USER", "AERO_SMTP_PASSWORD"))
    _google_tok_present = (_cli.DEFAULT_HOME_DIR / "google_token.json").is_file()
    _ocr_missing = [k for k in ("pytesseract", "tesseract_binary", "pymupdf", "pillow") if not _pdf_caps["capabilities"].get(k)]
    feature_readiness: dict[str, Any] = {
        "pdf_ocr": {
            "ready": bool(_pdf_caps.get("ocr_ready")),
            "adapter_mode": "live" if _pdf_caps.get("ocr_ready") else "requires_dep",
            "missing": _ocr_missing,
        },
        "canva_create_asset": {
            "ready": False,
            "adapter_mode": "gated_manual_handoff",
            "api_key_set": _canva_key_set,
            "note": "Canva Connect OAuth export adapter not wired (manual handoff / Pillow fallback).",
        },
        "social_publish": {
            "ready": False,
            "adapter_mode": "gated_manual_handoff",
            "linkedin_env_set": bool(_li_cap.get("api_ready")),
            "missing": list(_li_cap.get("missing") or []),
            "note": "No live HTTP publish call wired (manual handoff / queued confirmation only).",
        },
        "google_workspace": {
            "ready": _google_tok_present,
            "token_present": _google_tok_present,
        },
        "smtp_recruiter_email": {
            "ready": _smtp_ready,
            "missing": [k for k in ("AERO_SMTP_HOST", "AERO_SMTP_USER", "AERO_SMTP_PASSWORD") if not (os.environ.get(k) or "").strip()],
        },
        "telegram_approval": {
            "ready": bool(_tg_cap.get("configured") or _tg_cap.get("ready")),
            "missing": list(_tg_cap.get("missing") or []),
        },
    }
    if not _pdf_caps.get("ocr_ready"):
        warnings.append(f"pdf.ocr unavailable (missing: {', '.join(_ocr_missing)}).")
    env_diag = _probe_doctor_environment()
    if env_diag["voice_venv_status"] == "broken_missing_scripts":
        warnings.append(f"Repo voice-venv looks broken (missing Scripts\\ directory): {env_diag['voice_venv_path']}.")
    if env_diag["python_version"].startswith("3.14") and not env_diag["sherpa_onnx_installed"]:
        warnings.append(env_diag["sherpa_onnx_compat_note"])

    data: dict[str, Any] = {
        "version": AERO_VERSION,
        "whisper_ok": whisper_ok,
        "ollama_ok": ollama_ok,
        "aero_core_ok": aero_core_ok,
        "brain_mode": cfg["mode"],
        "brain_summary": brain.status_summary(),
        "cloud_key_active": cloud_active,
        "keys_set": {p: bool(brain.get_key(p)) for p in ("gemini", "groq", "openrouter", "openai")},
        "mic": mic_lbl,
        "standby_running": mutex_active,
        "startup_shortcut": startup_lnk,
        "environment": env_diag,
        "feature_readiness": feature_readiness,
        "warnings": warnings,
    }
    lines = [
        f"Aero version      : {AERO_VERSION}",
        f"Whisper :8178     : {'OK' if whisper_ok else 'OFFLINE'}",
        f"Ollama  :11434    : {'OK' if ollama_ok else 'OFFLINE'}",
        f"aero_core         : {'OK' if aero_core_ok else 'MISSING'}",
        f"Brain             : {brain.status_summary()}",
        f"Preferred mic     : {mic_lbl}",
        f"Standby listener  : {'running' if mutex_active else 'stopped'}",
        f"Startup shortcut  : {'installed' if startup_lnk else 'absent'}",
        f"WinRT hi-IN OCR   : {'OK' if env_diag['winrt_hi_in_ocr'] else 'missing'} (langs={','.join(env_diag['winrt_ocr_languages']) or 'none'})",
        f"Tesseract hin     : {'OK' if env_diag['tesseract_hin'] else 'missing'}",
        f"OneCore en-IN TTS : {', '.join(env_diag['onecore_en_in_voices']) or 'none'}",
        f"voice-venv        : {env_diag['voice_venv_status']}",
        f"Python/sherpa     : {env_diag['python_version']} ({env_diag['sherpa_onnx_compat_note']})",
        f"pdf.ocr           : {'OK' if _pdf_caps.get('ocr_ready') else 'MISSING (' + ', '.join(_ocr_missing) + ')'}",
        f"canva.create_asset: manual_handoff (OAuth adapter not wired; key={'set' if _canva_key_set else 'unset'})",
        f"Google OAuth      : {'token present' if _google_tok_present else 'not configured'}",
        f"Recruiter SMTP    : {'configured' if _smtp_ready else 'not configured'}",
        f"Telegram approval : {'configured' if feature_readiness['telegram_approval']['ready'] else 'not configured'}",
    ]
    if deep:
        from . import resources
        from .health_ptt import check_mcp_health
        from .mic_config import inspect_input_selection
        from .voice_metrics import summarize_voice_latency

        snap = resources.get_resource_snapshot(cache_ttl_s=0.0, vram_ttl_s=0.0)
        gpu_procs = resources.probe_gpu_process_memory(limit=8)
        ollama_info = resources.probe_ollama_models_info(cfg.get("ollama_url", _cli._OLLAMA_PROBE_URL))
        mic_info = inspect_input_selection(_cli.load_preferred_mic())
        mcp_health = check_mcp_health(live_probe=live_mcp, timeout_s=15.0)
        latency = summarize_voice_latency(_cli.DEFAULT_UTTERANCE_LOG, limit=50)
        recent_failures: list[dict[str, Any]] = []
        try:
            mem = _cli.MemoryStore()
            for row in mem.list_audit(limit=5, ok=False):
                recent_failures.append(
                    {
                        "action": row.get("action"),
                        "target": _cli.scrub_secrets(str(row.get("target") or ""), brain._active_secrets())[:80],
                        "verifier": row.get("verifier"),
                        "detail": _cli.scrub_secrets(str(row.get("detail") or ""), brain._active_secrets())[:120],
                    }
                )
        except Exception:
            recent_failures = []
        from . import overlay as _overlay_mod

        _ptr_info = _overlay_mod.get_cursor_info()
        pressure = resources.assess_resource_pressure(snap)
        data["deep"] = {
            "measurement_mode": "live_runtime",
            "voice": {
                "active_mic": mic_info.get("resolved_label") or mic_lbl,
                "host": mic_info.get("resolved_host") or "",
                "native_rate_hz": mic_info.get("resolved_native_rate"),
                "whisper_ok": whisper_ok,
                "groq_key_set": bool(brain.get_key("groq")),
                "gemini_key_set": bool(brain.get_key("gemini")),
                "last_latency": latency,
            },
            "performance": {
                "ram_avail_mb": snap.ram_avail_mb,
                "ram_total_mb": snap.ram_total_mb,
                "commit_avail_mb": snap.commit_avail_mb,
                "vram_free_mb": snap.vram_free_mb,
                "vram_total_mb": snap.vram_total_mb,
                "cpu_pct": pressure.get("cpu_pct"),
                "pressure_level": pressure.get("level"),
                "low_resource_mode": pressure.get("low_resource_mode"),
                "model_mode": cfg["mode"],
                "provider_chain": brain.provider_chain(),
                "cooldowns": brain.active_cooldowns(),
            },
            "pointer": {
                "cursor_visible": bool(_ptr_info.get("cursor_visible", True)),
                "x": int(_ptr_info.get("x", 0)),
                "y": int(_ptr_info.get("y", 0)),
            },
            "execution": {
                "recent_failures": recent_failures,
                "feature_readiness": feature_readiness,
                "fallback_count": latency.get("fallback_count", 0),
                "verification_failed_count": latency.get("verification_failed_count", 0),
            },
            "mic": mic_info,
            "stt": {
                "whisper_ok": whisper_ok,
                "groq_key_set": bool(brain.get_key("groq")),
                "gemini_key_set": bool(brain.get_key("gemini")),
            },
            "providers": {
                "mode": cfg["mode"],
                "chain": brain.provider_chain(),
                "cooldowns": brain.active_cooldowns(),
            },
            "ollama": ollama_info,
            "resources": {
                "summary": resources.format_resource_summary(snap),
                "ram_avail_mb": snap.ram_avail_mb,
                "ram_total_mb": snap.ram_total_mb,
                "commit_avail_mb": snap.commit_avail_mb,
                "vram_free_mb": snap.vram_free_mb,
                "vram_total_mb": snap.vram_total_mb,
                "pressure": pressure,
                "gpu_processes": gpu_procs,
            },
            "mcp": mcp_health,
            "recent_failures": recent_failures,
            "voice_latency": latency,
        }
        lines.extend(
            [
                f"Resources         : {resources.format_resource_summary(snap)}",
                f"Pressure / CPU    : {pressure['level']} (low_resource={pressure['low_resource_mode']}, cpu={pressure['cpu_pct']}%, models={len(pressure['active_model_procs'])})",
                f"Provider chain    : {' -> '.join(brain.provider_chain())}",
                f"Cooldowns         : {brain.active_cooldowns() or 'none'}",
                f"Ollama loaded     : {[m['name'] for m in ollama_info.get('loaded', [])] or 'none'}",
                f"GPU procs (PDH)   : {len(gpu_procs.get('processes', []))} active (ok={gpu_procs.get('ok')})",
                f"Mic host/rate     : {mic_info.get('resolved_host') or '?'} / {mic_info.get('resolved_native_rate')} Hz (variants={len(mic_info.get('variants', []))})",
                f"Pointer           : visible={_ptr_info.get('cursor_visible')} pos=({_ptr_info.get('x')},{_ptr_info.get('y')})",
                f"MCP servers       : {len(mcp_health) if isinstance(mcp_health, list) else mcp_health.get('total', '?')} (live={live_mcp})",
                f"Voice latency p50 : stt={latency['stt_p50_ms']}ms route={latency['route_p50_ms']}ms tts1={latency['tts_first_p50_ms']}ms total={latency['total_p50_ms']}ms (n={latency['count']}, fallbacks={latency.get('fallback_count', 0)}, verify_fail={latency.get('verification_failed_count', 0)})",
                f"Recent failures   : {len(recent_failures)}",
            ]
        )
    lines.extend(f"WARN: {w}" for w in warnings)
    _cli._emit(
        json_mode=args.json,
        ok=not critical_down,
        command="doctor",
        status="ok" if not critical_down else "backend_offline",
        data=data,
        error="Critical local backend offline." if critical_down else None,
        human_text="\n".join(lines),
    )
    return 3 if critical_down else 0


def _last_utterance_info(path: Path = DEFAULT_UTTERANCE_LOG) -> dict[str, str]:
    if not path.is_file():
        return {}
    try:
        dq: deque[str] = deque(maxlen=1)
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            dq.extend(f)
        if dq:
            rec = json.loads(dq[0])
            return {"dt": str(rec.get("dt") or ""), "status": str(rec.get("status") or "")}
    except Exception:
        pass
    return {}


def _probe_port(host: str, port: int, timeout: float = 0.35) -> bool:
    import socket

    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _fetch_json_get(url: str, timeout: float = 1.0) -> dict[str, Any] | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            if int(getattr(resp, "status", 200)) >= 400:
                return None
            obj = json.loads(resp.read().decode("utf-8", errors="replace"))
            return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _memory_headroom() -> dict[str, float]:
    """Read RAM and pagefile/commit headroom via shared resources.get_resource_snapshot()."""
    from .resources import get_resource_snapshot

    snap = get_resource_snapshot(cache_ttl_s=0.0, vram_ttl_s=15.0)
    if snap.ram_total_mb <= 0:
        return {}
    return {
        "ram_free_mb": float(snap.ram_avail_mb),
        "ram_total_mb": float(snap.ram_total_mb),
        "commit_free_mb": float(snap.commit_avail_mb),
        "commit_total_mb": 0.0,
    }


def _vram_headroom() -> dict[str, Any]:
    """Read NVIDIA GPU VRAM via shared resources.get_resource_snapshot()."""
    from .resources import get_resource_snapshot

    snap = get_resource_snapshot(cache_ttl_s=5.0, vram_ttl_s=0.0)
    if snap.vram_total_mb is None or snap.vram_free_mb is None:
        return {}
    return {"gpu": "NVIDIA GPU", "vram_free_mb": int(snap.vram_free_mb), "vram_total_mb": int(snap.vram_total_mb)}


def _running_aero_processes() -> dict[str, int]:
    """Count relevant Aero/local-model processes via tasklist (zero extra deps)."""
    targets = {
        "whisper-server.exe": "whisper-server",
        "ollama.exe": "ollama",
        "llama-server.exe": "llama-server",
        "python.exe": "python",
    }
    counts: dict[str, int] = {v: 0 for v in targets.values()}
    if os.name != "nt":
        return counts
    import csv
    import io
    import subprocess

    try:
        proc = subprocess.run(["tasklist", "/FO", "CSV", "/NH"], capture_output=True, text=True, timeout=3.0)
        if proc.returncode != 0:
            return counts
        for row in csv.reader(io.StringIO(proc.stdout or "")):
            if not row:
                continue
            label = targets.get(row[0].strip().lower())
            if label:
                counts[label] += 1
    except Exception:
        pass
    return counts


def _collect_model_availability(home: Path = DEFAULT_HOME_DIR) -> dict[str, Any]:
    tags = _fetch_json_get("http://127.0.0.1:11434/api/tags", timeout=1.0)
    ps = _fetch_json_get("http://127.0.0.1:11434/api/ps", timeout=1.0)
    installed = [str(m.get("name") or "") for m in (tags.get("models") if tags else []) or [] if isinstance(m, dict) and m.get("name")]
    loaded = [str(m.get("name") or "") for m in (ps.get("models") if ps else []) or [] if isinstance(m, dict) and m.get("name")]
    models_dir = home / "whisper.cpp" / "models"
    whisper_models = sorted(p.name for p in models_dir.glob("ggml-*.bin")) if models_dir.is_dir() else []
    return {
        "ollama_installed": installed,
        "ollama_loaded": loaded,
        "whisper_models": whisper_models,
    }


def _cmd_status(args: argparse.Namespace, *, cli_mod: Any = None) -> int:
    _cli = cli_mod
    if _cli is None:
        from . import cli as _cli
    from . import cdp_client, resources
    from .health_ptt import check_mcp_health
    from .playbooks import load_playbooks

    brain = _cli._make_brain(args)
    mem = _cli.MemoryStore()
    facts = mem.list_facts(category="fact", limit=500)
    macros = mem.list_facts(category="macro", limit=500)
    contacts = _cli.ContactStore().load()
    schedules = _cli.ScheduleManager().list_daily_tasks()
    playbooks_map = load_playbooks()
    pending_approvals = mem.list_approvals(status="pending", limit=50)
    active_timers = mem.list_timers()
    cdp_targets = cdp_client.probe_cdp(timeout_s=0.15)
    cdp_up = cdp_targets is not None
    _, mic_lbl = _cli.resolve_input_device(_cli.load_preferred_mic())
    last_u = _cli._last_utterance_info()
    mutex_active = _cli._mutex_held()
    ports = {
        "whisper_8178": _cli._probe_http(_cli._WHISPER_PROBE_URL),
        "ollama_11434": _cli._probe_http(_cli._OLLAMA_PROBE_URL),
        "brain_ws_8765": _cli._probe_port("127.0.0.1", 8765),
        "cdp_9222": cdp_up,
    }
    procs = _cli._running_aero_processes()
    models = _cli._collect_model_availability()
    snap = resources.get_resource_snapshot()
    ram = (
        {
            "ram_free_mb": float(snap.ram_avail_mb),
            "ram_total_mb": float(snap.ram_total_mb),
            "commit_free_mb": float(snap.commit_avail_mb),
            "commit_total_mb": float(snap.ram_total_mb),
        }
        if snap.ram_total_mb > 0
        else _cli._memory_headroom()
    )
    vram = (
        {"gpu": "NVIDIA", "vram_free_mb": int(snap.vram_free_mb), "vram_total_mb": int(snap.vram_total_mb or 0)}
        if snap.vram_free_mb is not None
        else {}
    )
    res_summary = resources.format_resource_summary(snap)
    mcp_h = check_mcp_health(live_probe=False)
    mcp_counts = {k: mcp_h[k] for k in ("ok", "total", "healthy", "degraded", "disabled", "errors")}
    from .learning import LearningEngine
    from .runner import load_voice_settings
    v_cfg = load_voice_settings()
    learn_st = LearningEngine(mem).status_summary()
    learn_pending = sum(learn_st[k]["pending"] for k in ("alias", "pattern", "failure", "preference", "feedback"))
    data = {
        "brain": brain.status_summary(),
        "chain": brain.provider_chain(),
        "standby_running": mutex_active,
        "ptt_enabled": v_cfg["ptt_enabled"],
        "double_space": v_cfg["double_space"],
        "ports": ports,
        "processes": procs,
        "models": models,
        "memory_headroom": ram,
        "vram_headroom": vram,
        "resources": res_summary,
        "mcp_health": mcp_counts,
        "mic": mic_lbl,
        "memory_facts": len(facts),
        "macros": len(macros),
        "learning": {
            "pending": learn_pending,
            "outdated_habits": learn_st["outdated_habits"],
            "recurring_failures": learn_st["recurring_failures"],
            "verified_fixes": learn_st["verified_fixes"],
        },
        "playbooks": len(playbooks_map),
        "pending_approvals": len(pending_approvals),
        "active_timers": len(active_timers),
        "cdp_9222": cdp_up,
        "contacts": len(contacts),
        "schedules": len(schedules),
        "last_utterance": last_u,
    }
    port_str = (
        f"whisper:8178={'UP' if ports['whisper_8178'] else 'DOWN'} | "
        f"ollama:11434={'UP' if ports['ollama_11434'] else 'DOWN'} | "
        f"ws:8765={'UP' if ports['brain_ws_8765'] else 'down'} | "
        f"cdp:9222={'UP' if cdp_up else 'down'}"
    )
    proc_str = ", ".join(f"{k}={v}" for k, v in procs.items())
    ol_inst = ", ".join(models["ollama_installed"]) or "none"
    ol_load = ", ".join(models["ollama_loaded"]) or "none"
    w_mods = ", ".join(models["whisper_models"]) or "none"
    ram_str = (
        f"RAM free {ram['ram_free_mb']:.0f}/{ram['ram_total_mb']:.0f} MB | "
        f"Commit free {ram['commit_free_mb']:.0f}/{ram['commit_total_mb']:.0f} MB"
        if ram
        else "unavailable"
    )
    vram_str = (
        f"{vram['gpu']} free {vram['vram_free_mb']}/{vram['vram_total_mb']} MiB"
        if vram
        else "unavailable"
    )
    human = "\n".join(
        [
            f"Brain     : {brain.status_summary()}",
            f"Standby   : {'running' if mutex_active else 'stopped'}",
            f"Ports     : {port_str}",
            f"Processes : {proc_str}",
            f"Models    : ollama=[{ol_inst}] (loaded: {ol_load}) | whisper=[{w_mods}]",
            f"Headroom  : {ram_str}",
            f"VRAM      : {vram_str}",
            f"Resources : {res_summary}",
            f"MCP       : {mcp_h['total']} total ({mcp_h['healthy']} healthy, {mcp_h['degraded']} degraded, {mcp_h['disabled']} disabled, {mcp_h['errors']} errors)",
            f"Mic       : {mic_lbl}",
            f"Memory    : {len(facts)} facts, {len(macros)} macros",
            f"Learning  : {learn_pending} pending, {learn_st['outdated_habits']} outdated habits, {learn_st['recurring_failures']} recurring failures, {learn_st['verified_fixes']} verified fixes",
            f"AI OS     : {len(playbooks_map)} playbooks, {len(pending_approvals)} pending approvals, {len(active_timers)} timers",
            f"Contacts  : {len(contacts)}",
            f"Schedules : {len(schedules)}",
            f"Last log  : {last_u.get('dt', 'none')} ({last_u.get('status', '-')})",
        ]
    )
    _cli._emit(json_mode=args.json, ok=True, command="status", status="ok", data=data, human_text=human)
    return 0


def _cmd_logs(args: argparse.Namespace, *, cli_mod: Any = None) -> int:
    _cli = cli_mod
    if _cli is None:
        from . import cli as _cli
    if getattr(args, "latency", False):
        from .voice_metrics import summarize_voice_latency

        lim = max(1, min(500, int(args.lines) if int(args.lines) != 20 else 50))
        summary = summarize_voice_latency(_cli.DEFAULT_UTTERANCE_LOG, limit=lim)
        human = (
            f"Voice Latency Summary (n={summary['count']}, barge_in={summary['barge_in_count']}):\n"
            f"  STT p50/p95   : {summary['stt_p50_ms']} / {summary['stt_p95_ms']} ms\n"
            f"  Route p50     : {summary['route_p50_ms']} ms\n"
            f"  Exec p50      : {summary['exec_p50_ms']} ms\n"
            f"  TTS 1st p50   : {summary['tts_first_p50_ms']} ms\n"
            f"  Total p50/p95 : {summary['total_p50_ms']} / {summary['total_p95_ms']} ms\n"
            f"  Providers     : {summary['providers'] or 'none'}"
        )
        _cli._emit(json_mode=args.json, ok=True, command="logs", status="ok", data=summary, human_text=human)
        return 0
    n = max(1, min(500, int(args.lines)))
    src = args.source
    mission_filter = str(getattr(args, "mission", "") or "").strip()
    role_filter = str(getattr(args, "role", "") or "").strip()
    errors_only = bool(getattr(args, "errors_only", False))
    target: Path | None
    if src == "utterances":
        target = _cli.DEFAULT_UTTERANCE_LOG
    elif src == "whisper":
        target = _cli.DEFAULT_HOME_DIR / "whisper.err.log"
    elif src == "ollama":
        target = _cli.DEFAULT_HOME_DIR / "ollama.err.log"
    else:
        runs_dir = _cli.DEFAULT_HOME_DIR / "runs"
        pref = runs_dir / "mission_telemetry.jsonl"
        if (mission_filter or role_filter or errors_only) and pref.is_file():
            target = pref
        else:
            files = sorted(runs_dir.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True) if runs_dir.is_dir() else []
            target = files[0] if files else None
    if target is None or not target.is_file():
        _cli._emit(json_mode=args.json, ok=False, command="logs", status="not_found", error=f"No log file found for '{src}'.")
        return 1
    brain = _cli._make_brain(args)
    secrets = brain._active_secrets()
    if src == "runs" and (mission_filter or role_filter or errors_only):
        from .mission_trace import filter_run_log

        res = filter_run_log(
            target,
            mission_id=mission_filter,
            role=role_filter,
            errors_only=errors_only,
            limit=n,
            secrets=secrets,
        )
        _cli._emit(
            json_mode=args.json,
            ok=True,
            command="logs",
            status="ok",
            data={"source": src, **res},
            human_text="\n".join(res["lines"]) if res["lines"] else "No matching run-log events.",
        )
        return 0
    dq: deque[str] = deque(maxlen=n)
    with open(target, "r", encoding="utf-8", errors="ignore") as f:
        dq.extend(line.rstrip("\r\n") for line in f)
    lines = [_cli.scrub_secrets(ln, secrets) for ln in dq]
    _cli._emit(json_mode=args.json, ok=True, command="logs", status="ok", data={"source": src, "path": str(target), "lines": lines}, human_text="\n".join(lines))
    return 0


def _cmd_resources(args: argparse.Namespace, *, cli_mod: Any = None) -> int:
    _cli = cli_mod
    if _cli is None:
        from . import cli as _cli
    from . import resources

    snap = resources.get_resource_snapshot()
    summary = resources.format_resource_summary(snap)
    data: dict[str, Any] = {
        "ram_total_mb": snap.ram_total_mb,
        "ram_avail_mb": snap.ram_avail_mb,
        "ram_used_pct": snap.ram_used_pct,
        "commit_avail_mb": snap.commit_avail_mb,
        "vram_total_mb": snap.vram_total_mb,
        "vram_free_mb": snap.vram_free_mb,
        "ts": snap.ts,
        "summary": summary,
    }
    lines = [summary]
    ok = True
    if getattr(args, "unload", False):
        model = (getattr(args, "model", None) or "").strip() or _cli._active_model(_cli._make_brain(args), None)
        unloaded = bool(resources.unload_ollama(model=model))
        data["unload_model"] = model
        data["unloaded"] = unloaded
        ok = unloaded
        lines.append(f"Ollama unload ({model}): {'OK' if unloaded else 'failed'}")
    _cli._emit(
        json_mode=args.json,
        ok=ok,
        command="resources",
        status="ok" if ok else "error",
        data=data,
        error=None if ok else "Failed to unload Ollama model.",
        human_text="\n".join(lines),
    )
    return 0 if ok else 1
