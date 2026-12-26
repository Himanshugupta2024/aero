"""Windowless Desktop App host for Aero (Edge/Chrome --app wrapper over loopback dashboard).

Reuses Aero's existing loopback-only dashboard, desktop_state telemetry, QuickBar command
executor, and runner standby process — zero new dependencies and zero black console window.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .brain import DEFAULT_HOME_DIR, scrub_secrets
from .desktop_state import DEFAULT_UTTERANCE_LOG_PATH, read_desktop_state, request_remote_stop
from .memory import is_sensitive_memory
from .redaction import redact_text

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_PROFILE_DIR = DEFAULT_HOME_DIR / "app-window-profile"
APP_LOG_PATH = DEFAULT_HOME_DIR / "runs" / "desktop_app.log"
_MAX_LOG_BYTES = 1_048_576
_MUTEX_NAME = "Local\\AeroDesktopApp_v1"


def _show_message(title: str, text: str, *, error: bool = False) -> None:
    if os.name != "nt":
        print(f"[{title}] {text}", file=sys.stderr if error else sys.stdout)
        return
    flags = 0x10 if error else 0x40  # MB_ICONERROR / MB_ICONINFORMATION
    try:
        ctypes.windll.user32.MessageBoxW(None, text[:900], title[:80], flags)
    except Exception:
        pass


def _append_log(line: str) -> None:
    try:
        APP_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        if APP_LOG_PATH.exists() and APP_LOG_PATH.stat().st_size > _MAX_LOG_BYTES:
            bak = APP_LOG_PATH.with_suffix(".log.1")
            APP_LOG_PATH.replace(bak)
        safe = redact_text(line.rstrip("\r\n"))
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        with APP_LOG_PATH.open("a", encoding="utf-8", errors="replace") as fh:
            fh.write(f"[{ts}] {safe}\n")
    except Exception:
        pass


def find_app_browser() -> tuple[str, str] | None:
    """Return (browser_name, exe_path) preferring Edge (built into Windows 10/11), then Chrome."""
    pf86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    pf = os.environ.get("ProgramFiles", r"C:\Program Files")
    local = os.environ.get("LOCALAPPDATA", "")
    candidates = [
        ("Microsoft Edge", os.path.join(pf86, "Microsoft", "Edge", "Application", "msedge.exe")),
        ("Microsoft Edge", os.path.join(pf, "Microsoft", "Edge", "Application", "msedge.exe")),
        ("Google Chrome", os.path.join(pf, "Google", "Chrome", "Application", "chrome.exe")),
        ("Google Chrome", os.path.join(pf86, "Google", "Chrome", "Application", "chrome.exe")),
    ]
    if local:
        candidates.append(("Google Chrome", os.path.join(local, "Google", "Chrome", "Application", "chrome.exe")))
    for name, path in candidates:
        if path and os.path.isfile(path):
            return name, path
    for cmd, name in (("msedge", "Microsoft Edge"), ("chrome", "Google Chrome")):
        hit = shutil.which(cmd)
        if hit:
            return name, hit
    return None


def _python_for_child(*, console: bool = True) -> str:
    exe = Path(sys.executable)
    if console and exe.name.lower() == "pythonw.exe":
        cand = exe.with_name("python.exe")
        if cand.is_file():
            return str(cand)
    if not console and exe.name.lower() == "python.exe":
        cand = exe.with_name("pythonw.exe")
        if cand.is_file():
            return str(cand)
    return str(exe)


class SingleInstanceLock:
    """Best-effort Windows named mutex ensuring only one Aero Desktop App instance owns voice."""

    def __init__(self, name: str = _MUTEX_NAME) -> None:
        self.name = name
        self._handle: int | None = None
        self.acquired = False

    def __enter__(self) -> "SingleInstanceLock":
        if os.name != "nt":
            self.acquired = True
            return self
        try:
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.CreateMutexW.restype = ctypes.c_void_p
            k32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_wchar_p]
            h = k32.CreateMutexW(None, 0, self.name)
            err = ctypes.get_last_error()
            if h:
                self._handle = int(h)
                self.acquired = err != 183  # ERROR_ALREADY_EXISTS
            else:
                self.acquired = True
        except Exception:
            self.acquired = True
        return self

    def __exit__(self, *_exc: object) -> None:
        if os.name == "nt" and self._handle:
            try:
                k32 = ctypes.WinDLL("kernel32", use_last_error=True)
                k32.CloseHandle.argtypes = [ctypes.c_void_p]
                k32.CloseHandle(self._handle)
            except Exception:
                pass
            self._handle = None


class VoiceStandbyController:
    """Manages one windowless background `local_agent.runner --standby --no-menu` child process."""

    def __init__(
        self,
        *,
        popen_fn: Callable[..., Any] = subprocess.Popen,
        stop_signal_fn: Callable[[str], Any] = request_remote_stop,
        log_fn: Callable[[str], None] = _append_log,
        supervisor: Any = None,
    ) -> None:
        self._popen = popen_fn
        self._stop_signal = stop_signal_fn
        self._log = log_fn
        self._supervisor = supervisor
        self._lock = threading.Lock()
        self._proc: Any = None
        self._started_ts: float = 0.0
        self._last_error: str = ""
        self._log_fh: Any = None

    def is_running(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    def status(self) -> dict[str, Any]:
        running = self.is_running()
        state = read_desktop_state() or {}
        with self._lock:
            pid = int(getattr(self._proc, "pid", 0) or 0) if running else 0
            err = self._last_error
            started = self._started_ts if running else 0.0
        return {
            "running": running or bool(state.get("standby_running")),
            "pid": pid,
            "uptime_s": round(max(0.0, time.time() - started), 1) if started else 0.0,
            "label": str(state.get("label") or ("STANDBY" if running else "Standby OFF")),
            "state": str(state.get("state") or ("idle" if running else "stopped")),
            "color": str(state.get("color") or ("#38bdf8" if running else "#64748b")),
            "egress_provider": str(state.get("egress_provider") or ""),
            "active_mic": str(state.get("active_mic") or ""),
            "wake_engine": str(state.get("wake_engine") or ""),
            "wake_state": str(state.get("wake_state") or ""),
            "audio_level_dbfs": state.get("audio_level_dbfs"),
            "last_error": redact_text(err)[:180] if err else "",
        }

    def start(self) -> dict[str, Any]:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return {"ok": True, "running": True, "pid": int(getattr(self._proc, "pid", 0) or 0), "message": "Voice standby is already running."}
            cmd = [
                _python_for_child(console=True),
                "-m",
                "local_agent.runner",
                "--ensure-servers",
                "--standby",
                "--no-menu",
            ]
            env = dict(os.environ)
            env.setdefault("PYTHONUTF8", "1")
            env.setdefault("PYTHONIOENCODING", "utf-8")
            env.setdefault("AERO_MIC_ASCII", "1")
            if not (env.get("AERO_WAKE_ENGINE") or "").strip():
                wake_dir = DEFAULT_HOME_DIR / "wake"
                has_sherpa = False
                try:
                    if wake_dir.is_dir():
                        has_sherpa = any(wake_dir.rglob("tokens.txt")) or any(wake_dir.rglob("*.onnx"))
                except OSError:
                    has_sherpa = False
                env["AERO_WAKE_ENGINE"] = "sherpa" if has_sherpa else "legacy"
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
            try:
                APP_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
                self._close_log_locked()
                self._log_fh = APP_LOG_PATH.open("a", encoding="utf-8", errors="replace")
                self._proc = self._popen(
                    cmd,
                    cwd=str(REPO_ROOT),
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=self._log_fh,
                    stderr=subprocess.STDOUT,
                    creationflags=flags,
                )
                self._started_ts = time.time()
                self._last_error = ""
                pid = int(getattr(self._proc, "pid", 0) or 0)
            except Exception as exc:
                self._last_error = f"{type(exc).__name__}: {exc}"
                self._close_log_locked()
                if self._supervisor is not None:
                    try:
                        self._supervisor.record_failure("voice_standby", self._last_error)
                    except Exception:
                        pass
                self._log(f"Voice standby failed to start: {self._last_error}")
                return {"ok": False, "running": False, "error": redact_text(self._last_error)[:180]}
        if self._supervisor is not None and pid > 0:
            try:
                self._supervisor.register("voice_standby", pid)
            except Exception:
                pass
        self._log(f"Started voice standby (pid={pid}).")
        return {"ok": True, "running": True, "pid": pid, "message": "Voice standby started."}

    def stop(self, *, timeout_s: float = 3.0) -> dict[str, Any]:
        with self._lock:
            proc = self._proc
            if proc is None or proc.poll() is not None:
                self._proc = None
                self._close_log_locked()
                return {"ok": True, "running": False, "message": "Voice standby is not running."}
        try:
            self._stop_signal("Aero Desktop App Stop")
        except Exception:
            pass
        try:
            proc.terminate()
        except Exception:
            pass
        try:
            proc.wait(timeout=timeout_s)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=1.5)
            except Exception:
                pass
        with self._lock:
            self._proc = None
            self._close_log_locked()
        if self._supervisor is not None:
            try:
                self._supervisor.mark_stopped("voice_standby")
            except Exception:
                pass
        self._log("Stopped voice standby.")
        return {"ok": True, "running": False, "message": "Voice standby stopped."}

    def _close_log_locked(self) -> None:
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except Exception:
                pass
            self._log_fh = None


def _build_browser_app_args(browser_exe: str, url: str, profile_dir: Path | None = None) -> list[str]:
    pdir = profile_dir or APP_PROFILE_DIR
    return [
        browser_exe,
        f"--app={url}",
        f"--user-data-dir={pdir}",
        "--window-size=1240,800",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-extensions",
        "--disable-sync",
    ]


def log_quick_command(
    command: str,
    result: dict[str, Any],
    *,
    dry_run: bool = False,
    exec_ms: int = 0,
    path: Path | None = None,
) -> bool:
    """Persist one live Quick Command turn into utterances.jsonl (scrubbed, never blocks UI)."""
    if dry_run:
        return False
    raw_cmd = " ".join(str(command or "").split()).strip()
    if not raw_cmd:
        return False
    raw_msg = " ".join(str(result.get("message") or result.get("error") or "").split()).strip()
    if is_sensitive_memory(raw_cmd, raw_msg):
        safe_cmd = "[sensitive content redacted]"
        safe_msg = "[sensitive content redacted]"
    else:
        safe_cmd = scrub_secrets(raw_cmd)[:240]
        safe_msg = scrub_secrets(raw_msg)[:400]
    ok = bool(result.get("ok", True))
    st_val = str(result.get("status") or ("ok" if ok else "failed")).strip().lower()
    rec = {
        "ts": round(time.time(), 3),
        "dt": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source": "quick_cmd",
        "utterance": safe_cmd,
        "raw_text": safe_cmd,
        "normalized_text": safe_cmd.lower(),
        "message": safe_msg,
        "ok": ok,
        "status": st_val,
        "next_step": scrub_secrets(str(result.get("next_step") or ""))[:240],
        "app": "Desktop App",
        "routed": [],
        "metrics": {"exec_ms": max(0, int(exec_ms))},
    }
    dst = path or DEFAULT_UTTERANCE_LOG_PATH
    try:
        import json as _json

        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open("a", encoding="utf-8") as fh:
            fh.write(_json.dumps(rec, ensure_ascii=False) + "\n")
        return True
    except Exception:
        return False


def _run_cmd_result_to_payload(res: dict[str, Any], *, dry: bool) -> dict[str, Any]:
    ok = bool(res.get("ok", True))
    st = str(res.get("status") or ("preview" if dry else ("ok" if ok else "failed"))).strip().lower()
    return {
        "ok": ok,
        "status": st,
        "next_step": str(res.get("next_step") or ""),
        "dry_run": dry,
        "message": str(res.get("message") or ""),
        "plan": str(res.get("plan") or ""),
        "needs_confirm": bool(res.get("needs_confirm")),
    }


class CommandIdempotencyGuard:
    """Short-window dedupe guard preventing double-clicks/duplicate event dispatch."""

    def __init__(self, window_s: float = 10.0) -> None:
        self.window_s = max(0.5, float(window_s))
        self._lock = threading.Lock()
        self._recent: dict[tuple[str, bool], tuple[float, dict[str, Any]]] = {}

    def check(self, command: str, *, dry_run: bool, now_mono: float | None = None) -> tuple[bool, float, dict[str, Any] | None]:
        key = (" ".join((command or "").lower().split()).strip(), bool(dry_run))
        now = time.monotonic() if now_mono is None else float(now_mono)
        with self._lock:
            hit = self._recent.get(key)
            if hit is not None:
                age = now - hit[0]
                if 0.0 <= age < self.window_s:
                    return True, age, dict(hit[1])
            return False, 0.0, None

    def record(self, command: str, *, dry_run: bool, result: dict[str, Any], now_mono: float | None = None) -> None:
        key = (" ".join((command or "").lower().split()).strip(), bool(dry_run))
        now = time.monotonic() if now_mono is None else float(now_mono)
        with self._lock:
            self._recent[key] = (now, dict(result))
            if len(self._recent) > 64:
                cutoff = now - self.window_s
                self._recent = {k: v for k, v in self._recent.items() if v[0] >= cutoff}


def _open_floating_bar() -> dict[str, Any]:
    try:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        subprocess.Popen(
            [_python_for_child(console=False), "-m", "local_agent.cli", "bar"],
            cwd=str(REPO_ROOT),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=flags,
        )
        return {"ok": True, "message": "Opened Floating Control Bar."}
    except Exception as exc:
        return {"ok": False, "error": redact_text(f"{type(exc).__name__}: {exc}")[:160]}


def run_desktop_app(argv: list[str] | None = None) -> int:
    """Launch Aero as a standalone chromeless desktop window backed by loopback dashboard.py."""
    args = list(sys.argv[1:] if argv is None else argv)
    start_voice = "--no-voice" not in args
    no_window = "--no-window" in args

    with SingleInstanceLock() as lock:
        if not lock.acquired:
            _show_message("Aero", "Aero Desktop App is already running.", error=False)
            return 0

        try:
            from .dashboard import create_dashboard_server
            from .process_supervisor import ProcessSupervisor
            from .quick_bar import QuickBarSession

            supervisor = ProcessSupervisor()
            supervisor.register("command_center", os.getpid(), meta={"mode": "desktop_app"})
            voice = VoiceStandbyController(supervisor=supervisor)
            session = QuickBarSession()
            cmd_guard = CommandIdempotencyGuard(window_s=10.0)
            shutdown_evt = threading.Event()

            def _run_cmd(payload: dict[str, Any]) -> dict[str, Any]:
                cmd_text = str(payload.get("command") or "").strip()
                dry = bool(payload.get("dry_run", True))
                force = bool(payload.get("force", False))
                if not cmd_text:
                    return {"ok": False, "error": "Enter a command."}
                if cmd_text.lower().strip(" .!?,।") in {"hey aero", "aero", "hi aero", "hello aero"}:
                    return {
                        "ok": True,
                        "status": "ok",
                        "dry_run": dry,
                        "message": "Quick Command is text-only (it doesn't wake the mic). Type a command directly here, or say 'Hey Aero' / press Ctrl+Alt+Space for voice.",
                        "plan": "",
                        "needs_confirm": False,
                    }
                if not force:
                    is_dup, age_s, prev_out = cmd_guard.check(cmd_text, dry_run=dry)
                    if is_dup and prev_out is not None:
                        prev_out["deduplicated"] = True
                        prev_out["message"] = f"[Duplicate skipped — already ran {age_s:.1f}s ago] " + str(prev_out.get("message") or "")
                        return prev_out
                t_start = time.perf_counter()
                res = session.run(cmd_text, dry_run=dry, use_llm=True)
                elapsed_ms = int(round((time.perf_counter() - t_start) * 1000.0))
                out = _run_cmd_result_to_payload(res, dry=dry)
                if not dry:
                    cmd_guard.record(cmd_text, dry_run=dry, result=out)
                log_quick_command(cmd_text, out, dry_run=dry, exec_ms=elapsed_ms)
                return out

            app_hooks: dict[str, Callable[..., Any]] = {
                "voice_status": voice.status,
                "voice_start": voice.start,
                "voice_stop": voice.stop,
                "run_command": _run_cmd,
                "open_bar": _open_floating_bar,
                "shutdown": lambda: (shutdown_evt.set(), {"ok": True, "message": "Shutting down Aero..."})[1],
            }

            session_started_ts = time.time()
            server, url, _tok = create_dashboard_server(
                host="127.0.0.1",
                port=0,
                app_hooks=app_hooks,
                session_since_ts=session_started_ts,
            )
            srv_thread = threading.Thread(target=server.serve_forever, daemon=True, name="aero-app-http")
            srv_thread.start()
            _append_log(f"Aero Desktop App server started on port {server.server_address[1]}.")

            if start_voice:
                voice.start()

            browser_proc: subprocess.Popen[Any] | None = None
            try:
                if not no_window:
                    found = find_app_browser()
                    if found is None:
                        _show_message(
                            "Aero Desktop App",
                            "Microsoft Edge or Google Chrome is required to open the Aero app window.",
                            error=True,
                        )
                        return 1
                    b_name, b_exe = found
                    APP_PROFILE_DIR.mkdir(parents=True, exist_ok=True)
                    _append_log(f"Launching {b_name} standalone app window.")
                    t0 = time.monotonic()
                    browser_proc = subprocess.Popen(
                        _build_browser_app_args(b_exe, url),
                        cwd=str(REPO_ROOT),
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    while not shutdown_evt.is_set():
                        rc = browser_proc.poll()
                        if rc is not None:
                            # If browser delegated to an existing profile and exited instantly, wait for Exit button.
                            if time.monotonic() - t0 < 2.0:
                                shutdown_evt.wait(timeout=0.5)
                                continue
                            break
                        shutdown_evt.wait(timeout=0.4)
                else:
                    shutdown_evt.wait()
            finally:
                if browser_proc is not None and browser_proc.poll() is None and shutdown_evt.is_set():
                    try:
                        browser_proc.terminate()
                    except Exception:
                        pass
                voice.stop()
                supervisor.mark_stopped("command_center")
                try:
                    server.shutdown()
                    server.server_close()
                except Exception:
                    pass
                _append_log("Aero Desktop App shut down cleanly.")
            return 0
        except Exception as exc:
            err = redact_text(f"{type(exc).__name__}: {exc}")
            _append_log(f"Fatal error: {err}")
            _show_message("Aero Desktop App Error", f"Aero failed to start:\n\n{err}\n\nLog: {APP_LOG_PATH}", error=True)
            return 1


def main() -> int:
    return run_desktop_app()


if __name__ == "__main__":
    raise SystemExit(main())
