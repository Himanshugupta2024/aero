"""Local Whisper/Ollama server lifecycle, Windows single-instance mutex, and Startup shortcut helpers."""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable

from aero_core.config import load_config

from .brain import AeroBrain, DEFAULT_HOME_DIR
from .user_config import wake_phrase as _wake_phrase_hint

_OLLAMA_GENERATE_URL = "http://127.0.0.1:11434/api/generate"
_VOICE_MUTEX_NAME = "Local\\AeroVoiceStandbyMutex"
_DEFAULT_WHISPER_PROMPT = (
    "Hey Aero. Chrome, WhatsApp, Antigravity, VS Code, Brave, Edge, Spotify, "
    "Telegram, Notepad, VLC, YouTube, LinkedIn, Gemini, ChatGPT."
)


def acquire_voice_mutex(name: str = _VOICE_MUTEX_NAME) -> int | None:
    """Acquire a named Win32 single-instance mutex; returns handle or None if already running."""
    if os.name != "nt":
        return -1
    try:
        import ctypes

        k32 = ctypes.windll.kernel32
        k32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_bool, ctypes.c_wchar_p]
        k32.CreateMutexW.restype = ctypes.c_void_p
        k32.GetLastError.argtypes = []
        k32.GetLastError.restype = ctypes.c_uint32
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        k32.SetLastError(0)
        h = k32.CreateMutexW(None, False, name)
        if not h:
            return None
        if int(k32.GetLastError()) == 183:  # ERROR_ALREADY_EXISTS
            k32.CloseHandle(h)
            return None
        return int(h)
    except Exception:
        return -1


def release_voice_mutex(handle: int | None) -> None:
    """Release a handle returned by acquire_voice_mutex."""
    if os.name != "nt" or handle is None or handle <= 0:
        return
    try:
        import ctypes

        k32 = ctypes.windll.kernel32
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        k32.CloseHandle(ctypes.c_void_p(handle))
    except Exception:
        pass


def _probe_http(url: str, timeout: float = 0.8) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return int(getattr(resp, "status", 200)) < 400
    except Exception:
        return False


def _build_whisper_prompt(
    base_prompt: str | None = None,
    *,
    contacts_path: Path | None = None,
    max_chars: int = 420,
) -> str:
    """Build Whisper Hinglish prompt combining base app vocabulary and saved contact names/aliases."""
    from .app_index import ContactStore
    from .user_config import stt_vocab_prompt

    prompt = (base_prompt or os.environ.get("WHISPER_PROMPT") or stt_vocab_prompt() or _DEFAULT_WHISPER_PROMPT).strip()
    extra: list[str] = []
    seen = {tok.lower() for tok in re.findall(r"[A-Za-z0-9]+", prompt)}
    try:
        entries = ContactStore(contacts_path).load_entries() if contacts_path is not None else ContactStore().load_entries()
        for name, info in entries.items():
            for cand in [name, *(info.get("aliases") or [])]:
                clean = " ".join(str(cand).split()).strip()
                if not clean:
                    continue
                key = clean.lower()
                if key not in seen:
                    seen.add(key)
                    extra.append(clean.title() if clean.islower() else clean)
    except Exception:
        pass
    if extra:
        joined = prompt.rstrip(". ") + ". Contacts: " + ", ".join(extra) + "."
        if len(joined) <= max_chars:
            prompt = joined
        else:
            trimmed = prompt.rstrip(". ") + ". Contacts: "
            kept: list[str] = []
            for item in extra:
                cand_s = trimmed + ", ".join(kept + [item]) + "."
                if len(cand_s) > max_chars:
                    break
                kept.append(item)
            if kept:
                prompt = trimmed + ", ".join(kept) + "."
    return prompt[:max_chars]


def _ensure_local_servers_impl(
    *,
    aero_home: Path | None = None,
    whisper_prompt: str | None = None,
    wait_s: float = 10.0,
    include_ollama: bool = True,
    _probe_http_fn: Callable[..., bool] | None = None,
    _load_config_fn: Callable[[], Any] | None = None,
) -> tuple[bool, bool]:
    """Start detached local Whisper STT and Ollama servers if offline; wait briefly for Whisper."""
    probe_fn = _probe_http_fn if _probe_http_fn is not None else _probe_http
    cfg_fn = _load_config_fn if _load_config_fn is not None else load_config
    home = aero_home or Path(os.environ.get("AERO_HOME") or DEFAULT_HOME_DIR)
    if aero_home is None and not (home / "whisper.cpp").exists():
        repo_fallback = Path(__file__).resolve().parent.parent
        if (repo_fallback / "whisper.cpp").exists():
            home = repo_fallback
    flags = (
        getattr(subprocess, "CREATE_NO_WINDOW", 0)
        | getattr(subprocess, "DETACHED_PROCESS", 0)
        | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    )
    prompt = _build_whisper_prompt(whisper_prompt)
    try:
        stt_lang = (cfg_fn().stt_language or "").strip()
    except Exception:
        stt_lang = ""

    w_ok = probe_fn("http://127.0.0.1:8178/", timeout=0.8)
    if not w_ok:
        w_exe = home / "whisper.cpp" / "Release" / "whisper-server.exe"
        models_dir = home / "whisper.cpp" / "models"
        w_mod_en = models_dir / "ggml-small.en.bin"
        w_mod_multi = models_dir / "ggml-small-q5_1.bin"
        base_mod = models_dir / "ggml-base.bin"
        pref_w_mod = (os.environ.get("AERO_WHISPER_MODEL") or "auto").strip().lower()
        if pref_w_mod in {"base", "fast"} and base_mod.is_file():
            w_mod = base_mod
        elif stt_lang.startswith("en") and w_mod_en.is_file():
            w_mod = w_mod_en
        elif w_mod_multi.is_file():
            w_mod = w_mod_multi
        else:
            w_mod = base_mod
        if w_exe.is_file() and w_mod.is_file():
            from .resources import get_resource_snapshot, preflight_local_server

            # Prefer lighter ggml-base.bin when RAM/commit headroom is tight.
            snap_w = get_resource_snapshot(cache_ttl_s=2.0)
            if (
                base_mod.is_file()
                and w_mod != base_mod
                and snap_w.ram_total_mb > 0
                and (snap_w.ram_avail_mb < 3500 or (0 < snap_w.commit_avail_mb < 1500))
            ):
                w_mod = base_mod
            ok_pf, pf_why, _pf_meta = preflight_local_server("whisper", model_path=w_mod, snap=snap_w)
            if not ok_pf:
                print(f"[Preflight] Skipped whisper-server: {pf_why}", flush=True)
            else:
                # Measured on i5-11320H: base.bin is fastest at -t 6 (1536ms vs 1943ms), small-q5_1 at -t 4 (9477ms vs 10590ms).
                w_threads = "6" if w_mod.name == "ggml-base.bin" else "4"
                with (
                    open(home / "whisper.log", "w", encoding="utf-8", errors="ignore") as out_f,
                    open(home / "whisper.err.log", "w", encoding="utf-8", errors="ignore") as err_f,
                ):
                    subprocess.Popen(
                        [
                            str(w_exe),
                            "--host", "127.0.0.1",
                            "--port", "8178",
                            "--inference-path", "/v1/audio/transcriptions",
                            "-t", w_threads,
                            "-l", stt_lang or "auto",
                            "-sns",
                            "--prompt", prompt,
                            "-m", str(w_mod),
                        ],
                        cwd=str(w_exe.parent),
                        stdin=subprocess.DEVNULL,
                        stdout=out_f,
                        stderr=err_f,
                        close_fds=True,
                        creationflags=flags,
                    )
                deadline = time.monotonic() + max(0.0, wait_s)
                while time.monotonic() < deadline:
                    if probe_fn("http://127.0.0.1:8178/", timeout=0.6):
                        w_ok = True
                        break
                    time.sleep(0.25)

    if not include_ollama:
        return w_ok, False
    o_ok = probe_fn("http://127.0.0.1:11434/api/tags", timeout=0.8)
    if not o_ok:
        local_app = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        o_exe = Path(local_app) / "Programs" / "Ollama" / "ollama.exe"
        if o_exe.is_file():
            from .resources import preflight_local_server

            try:
                _b_cfg = AeroBrain().load_config()
                _o_model = str(_b_cfg.get("ollama_model") or "qwen3.5:2b")
                _o_url = str(_b_cfg.get("ollama_url") or "http://127.0.0.1:11434/api/chat")
            except Exception:
                _o_model = "qwen3.5:2b"
                _o_url = "http://127.0.0.1:11434/api/chat"
            ok_po, po_why, _po_meta = preflight_local_server("ollama", model_name=_o_model, ollama_url=_o_url)
            if not ok_po:
                print(f"[Preflight] Skipped ollama serve: {po_why}", flush=True)
            else:
                with (
                    open(home / "ollama.log", "w", encoding="utf-8", errors="ignore") as out_f,
                    open(home / "ollama.err.log", "w", encoding="utf-8", errors="ignore") as err_f,
                ):
                    subprocess.Popen(
                        [str(o_exe), "serve"],
                        cwd=str(home),
                        stdin=subprocess.DEVNULL,
                        stdout=out_f,
                        stderr=err_f,
                        close_fds=True,
                        creationflags=flags,
                    )
                o_ok = True
    return w_ok, o_ok


def ensure_local_servers(
    *,
    aero_home: Path | None = None,
    whisper_prompt: str | None = None,
    wait_s: float = 10.0,
    include_ollama: bool = True,
) -> tuple[bool, bool]:
    """Start detached local Whisper STT and Ollama servers if offline; wait briefly for Whisper."""
    return _ensure_local_servers_impl(
        aero_home=aero_home,
        whisper_prompt=whisper_prompt,
        wait_s=wait_s,
        include_ollama=include_ollama,
    )


def startup_shortcut_path() -> Path:
    """Windows Startup folder shortcut path for minimized Standby auto-launch."""
    appdata = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
    return Path(appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup" / "Aero Standby.lnk"


def install_startup_shortcut(*, aero_home: Path | None = None, lnk_path: Path | None = None) -> tuple[bool, str]:
    """Create minimized Startup .lnk launching Aero.cmd --startup on Windows login."""
    home = aero_home or Path(os.environ.get("AERO_HOME") or DEFAULT_HOME_DIR)
    aero_cmd = home / "Aero.cmd"
    if not aero_cmd.exists():
        home = Path(__file__).resolve().parent.parent
        aero_cmd = home / "Aero.cmd"
    if not aero_cmd.exists():
        return False, f"Launcher not found: {aero_cmd}"
    lnk = lnk_path or startup_shortcut_path()
    lnk.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["AERO_SC_LNK"] = str(lnk)
    env["AERO_SC_TARGET"] = str(aero_cmd)
    env["AERO_SC_ARGS"] = "--startup"
    env["AERO_SC_WORKDIR"] = str(home)
    env["AERO_SC_DESC"] = f"Aero Local Voice Assistant (Standby: say {_wake_phrase_hint()})"
    ps = (
        "$ws = New-Object -ComObject WScript.Shell; "
        "$sc = $ws.CreateShortcut($env:AERO_SC_LNK); "
        "$sc.TargetPath = $env:AERO_SC_TARGET; "
        "$sc.Arguments = $env:AERO_SC_ARGS; "
        "$sc.WorkingDirectory = $env:AERO_SC_WORKDIR; "
        "$sc.WindowStyle = 7; "
        "$sc.Description = $env:AERO_SC_DESC; "
        "$sc.Save()"
    )
    from aero_core.safety.procs import run_tracked

    rc, out_s, err_s = run_tracked(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps],
        timeout=10.0,
        env=env,
    )
    if rc != 0:
        return False, (err_s or out_s or f"exit {rc}").strip()
    return True, f"Installed minimized startup shortcut: {lnk}"


def remove_startup_shortcut(*, lnk_path: Path | None = None) -> tuple[bool, str]:
    """Remove the Windows Startup shortcut if present."""
    lnk = lnk_path or startup_shortcut_path()
    if not lnk.exists():
        return False, f"No startup shortcut at {lnk}"
    lnk.unlink()
    return True, f"Removed startup shortcut: {lnk}"


def warm_ollama_async(
    *,
    generate_url: str = _OLLAMA_GENERATE_URL,
    model: str = "qwen3.5:2b",
    brain: AeroBrain | None = None,
) -> None:
    """Preload the local Ollama fallback model non-blocking only when no cloud key is active."""
    if os.environ.get("AERO_NO_WARMUP") == "1":
        return
    if brain is not None and brain.has_active_cloud_key():
        return

    def _preload() -> None:
        body = json.dumps(
            {
                "model": model,
                "prompt": "",
                "keep_alive": "5m",
                "options": {"num_ctx": 2048},
            }
        ).encode("utf-8")
        req = urllib.request.Request(generate_url, data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=25.0) as resp:
                resp.read()
        except Exception:
            pass

    threading.Thread(target=_preload, name="aero-ollama-warm", daemon=True).start()
