"""MCP health monitor (read-only by default) and Win32 global Push-to-Talk hotkey."""

from __future__ import annotations

import ctypes
import os
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

from . import mcp_client

# Win32 hotkey constants
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000
VK_SPACE = 0x20
WM_HOTKEY = 0x0312
WM_QUIT = 0x0012
_PM_NOREMOVE = 0x0000
_ERROR_HOTKEY_ALREADY_REGISTERED = 1409

DEFAULT_HOTKEY_MODS = MOD_CONTROL | MOD_ALT | MOD_NOREPEAT
DEFAULT_HOTKEY_VK = VK_SPACE
DEFAULT_HOTKEY_ID = 0xAE01


class _POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


class _MSG(ctypes.Structure):
    _fields_ = [
        ("hwnd", ctypes.c_void_p),
        ("message", ctypes.c_uint),
        ("wParam", ctypes.c_size_t),
        ("lParam", ctypes.c_ssize_t),
        ("time", ctypes.c_uint),
        ("pt", _POINT),
    ]


def _check_runtime(command: str) -> bool:
    cmd = (command or "").strip()
    if not cmd:
        return False
    if Path(cmd).is_file():
        return True
    if shutil.which(cmd):
        return True
    if os.name == "nt":
        return any(shutil.which(cmd + ext) for ext in (".cmd", ".bat", ".exe"))
    return False


def _check_allowed_roots(raw_roots: Any) -> tuple[bool, list[str]]:
    if not raw_roots:
        return True, []
    if not isinstance(raw_roots, (list, tuple)):
        return False, ["<invalid allowed_roots>"]
    missing: list[str] = []
    for raw in raw_roots:
        s = str(raw or "").strip()
        if not s:
            missing.append("<empty>")
            continue
        try:
            exists = Path(s).expanduser().exists()
        except (OSError, ValueError):
            exists = False
        if not exists:
            missing.append(mcp_client.scrub_mcp_text(s))
    return (len(missing) == 0), missing


def check_mcp_health(
    *,
    config_path: Path | str | None = None,
    cache_path: Path | str | None = None,
    live_probe: bool = False,
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Inspect configured MCP servers without spawning subprocesses unless live_probe=True."""
    cfg_path = Path(config_path) if config_path is not None else None
    c_path = Path(cache_path) if cache_path is not None else None
    bounded_timeout = max(0.1, min(60.0, float(timeout_s)))

    registry = mcp_client.load_registry(cfg_path)
    try:
        tools_res = mcp_client.list_tools(refresh=False, path=cfg_path, cache_path=c_path)
        tools_map = tools_res.get("tools", {}) if isinstance(tools_res, dict) else {}
    except Exception:
        tools_map = {}

    servers_out: list[dict[str, Any]] = []
    for name in sorted(registry):
        raw_cfg = registry.get(name)
        cfg = raw_cfg if isinstance(raw_cfg, dict) else {}
        enabled = bool(cfg.get("enabled", True))
        raw_cmd = str(cfg.get("command") or "").strip()
        safe_cmd = mcp_client.scrub_mcp_text(raw_cmd)
        policy = str(cfg.get("confirm_policy") or "mutating").strip().lower()
        srv_tools = tools_map.get(name, []) if isinstance(tools_map, dict) else []
        cached_tools = len(srv_tools) if isinstance(srv_tools, list) else 0
        runtime_found = _check_runtime(raw_cmd)
        allowed_roots_ok, missing_roots = _check_allowed_roots(cfg.get("allowed_roots"))
        live_ok: bool | None = None
        issue = ""

        if not enabled:
            status = "disabled"
        elif not runtime_found:
            status = "missing_runtime"
            issue = f"Runtime not found: {safe_cmd or '<empty>'}"
            if live_probe:
                live_ok = False
        else:
            live_err = ""
            if live_probe:
                try:
                    res = mcp_client.test_server(
                        name,
                        timeout_s=bounded_timeout,
                        path=cfg_path,
                        cache_path=c_path,
                    )
                    if isinstance(res, dict) and res.get("ok"):
                        live_ok = True
                        if "tool_count" in res:
                            cached_tools = int(res.get("tool_count") or 0)
                    else:
                        live_ok = False
                        err_raw = res.get("error") if isinstance(res, dict) else "Live probe failed."
                        live_err = mcp_client.scrub_mcp_text(str(err_raw or "Live probe failed."))
                except Exception as exc:
                    live_ok = False
                    live_err = mcp_client.scrub_mcp_text(str(exc) or type(exc).__name__)

            if live_ok is False:
                status = "error"
                issue = live_err
            else:
                issues: list[str] = []
                if not allowed_roots_ok:
                    issues.append(f"Missing allowed_root(s): {', '.join(missing_roots)}")
                if policy not in mcp_client.VALID_POLICIES:
                    issues.append(f"Invalid confirm_policy: {mcp_client.scrub_mcp_text(policy)}")
                if cached_tools == 0:
                    issues.append(
                        "Live probe returned 0 tools."
                        if live_probe
                        else "No cached tools; run 'aero mcp test <name>'."
                    )
                if issues:
                    status = "degraded"
                    issue = "; ".join(issues)
                else:
                    status = "healthy"

        servers_out.append(
            {
                "name": name,
                "enabled": enabled,
                "command": safe_cmd,
                "runtime_found": runtime_found,
                "cached_tools": cached_tools,
                "confirm_policy": mcp_client.scrub_mcp_text(policy),
                "allowed_roots_ok": allowed_roots_ok,
                "live_ok": live_ok,
                "status": status,
                "issue": issue,
            }
        )

    healthy = sum(1 for s in servers_out if s["status"] == "healthy")
    degraded = sum(1 for s in servers_out if s["status"] == "degraded")
    disabled = sum(1 for s in servers_out if s["status"] == "disabled")
    errors = sum(1 for s in servers_out if s["status"] in {"missing_runtime", "error"})
    return {
        "ok": errors == 0,
        "total": len(servers_out),
        "healthy": healthy,
        "degraded": degraded,
        "disabled": disabled,
        "errors": errors,
        "servers": servers_out,
        "checked_ts": time.time(),
    }


def format_mcp_health(report: dict[str, Any]) -> str:
    """Format an MCP health report dictionary into concise terminal lines."""
    total = int(report.get("total", 0))
    healthy = int(report.get("healthy", 0))
    degraded = int(report.get("degraded", 0))
    disabled = int(report.get("disabled", 0))
    errors = int(report.get("errors", 0))
    lines = [
        f"MCP Health: {total} total | {healthy} healthy | {degraded} degraded | "
        f"{disabled} disabled | {errors} errors"
    ]
    servers = report.get("servers") or []
    if not servers:
        lines.append("  No MCP servers configured.")
        return "\n".join(lines)

    name_w = max(len("SERVER"), max(len(str(s.get("name", ""))) for s in servers))
    stat_w = max(len("STATUS"), max(len(str(s.get("status", ""))) for s in servers))
    lines.append(f"  {'SERVER':<{name_w}}  {'STATUS':<{stat_w}}  RT   TOOLS  POLICY    ROOTS  LIVE  ISSUE")
    for s in servers:
        rt = "ok" if s.get("runtime_found") else "miss"
        roots = "ok" if s.get("allowed_roots_ok") else "miss"
        live_val = s.get("live_ok")
        live = "-" if live_val is None else ("ok" if live_val else "fail")
        issue = str(s.get("issue") or "")
        lines.append(
            f"  {str(s.get('name', '')):<{name_w}}  "
            f"{str(s.get('status', '')):<{stat_w}}  "
            f"{rt:<4} {int(s.get('cached_tools', 0)):>5}  "
            f"{str(s.get('confirm_policy', 'mutating')):<9} "
            f"{roots:<6} {live:<5} {issue}".rstrip()
        )
    return "\n".join(lines)


def _configure_win32_sigs(user32: Any, kernel32: Any) -> None:
    sigs = (
        (user32, "PeekMessageW", [ctypes.POINTER(_MSG), ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint], ctypes.c_int),
        (user32, "GetMessageW", [ctypes.POINTER(_MSG), ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint], ctypes.c_int),
        (user32, "RegisterHotKey", [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint, ctypes.c_uint], ctypes.c_int),
        (user32, "UnregisterHotKey", [ctypes.c_void_p, ctypes.c_int], ctypes.c_int),
        (user32, "PostThreadMessageW", [ctypes.c_ulong, ctypes.c_uint, ctypes.c_size_t, ctypes.c_ssize_t], ctypes.c_int),
        (kernel32, "GetCurrentThreadId", [], ctypes.c_ulong),
    )
    for lib, name, argtypes, restype in sigs:
        fn = getattr(lib, name, None)
        if fn is None:
            continue
        try:
            fn.argtypes = argtypes
            fn.restype = restype
        except (AttributeError, TypeError):
            pass


class GlobalPushToTalk:
    """Pure Win32 ctypes RegisterHotKey listener on a lightweight daemon message-pump thread."""

    def __init__(
        self,
        on_trigger: Callable[[], Any],
        *,
        modifiers: int = DEFAULT_HOTKEY_MODS,
        vk: int = DEFAULT_HOTKEY_VK,
        hotkey_id: int = DEFAULT_HOTKEY_ID,
        label: str = "Ctrl+Alt+Space",
    ) -> None:
        self._on_trigger = on_trigger
        self.modifiers = int(modifiers)
        self.vk = int(vk)
        self.hotkey_id = int(hotkey_id)
        self.label = label
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._thread_id: int | None = None
        self._user32: Any = None
        self._registered = False
        self._start_error = ""
        self.last_error = ""

    @property
    def is_running(self) -> bool:
        return bool(self._thread is not None and self._thread.is_alive() and self._registered)

    def _invoke_trigger(self) -> None:
        try:
            self._on_trigger()
        except Exception as exc:
            self.last_error = mcp_client.scrub_mcp_text(str(exc) or type(exc).__name__)
            print(f"[PTT] on_trigger error: {self.last_error}", file=sys.stderr, flush=True)

    def _pump_loop(
        self,
        user32: Any,
        kernel32: Any,
        ready: threading.Event,
        outcome: dict[str, Any],
    ) -> None:
        msg = _MSG()
        registered = False
        try:
            # Ensure this thread owns a Win32 message queue before RegisterHotKey / PostThreadMessageW.
            user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, _PM_NOREMOVE)
            self._thread_id = int(kernel32.GetCurrentThreadId())
            if not user32.RegisterHotKey(None, self.hotkey_id, self.modifiers, self.vk):
                err_code = int(ctypes.get_last_error() or 0)
                if err_code == _ERROR_HOTKEY_ALREADY_REGISTERED:
                    outcome["error"] = f"Hotkey {self.label} is already in use (WinError {err_code})."
                else:
                    outcome["error"] = f"RegisterHotKey failed for {self.label} (WinError {err_code})."
                return
            registered = True
            self._registered = True
            outcome["ok"] = True
            ready.set()

            while not self._stop_event.is_set():
                res = int(user32.GetMessageW(ctypes.byref(msg), None, 0, 0))
                if res <= 0:
                    break
                if int(msg.message) == WM_HOTKEY and int(msg.wParam) == self.hotkey_id:
                    self._invoke_trigger()
        except Exception as exc:
            err_txt = mcp_client.scrub_mcp_text(str(exc) or type(exc).__name__)
            if not outcome["ok"]:
                outcome["error"] = err_txt
            self.last_error = err_txt
        finally:
            if registered:
                try:
                    user32.UnregisterHotKey(None, self.hotkey_id)
                except Exception:
                    pass
            self._registered = False
            self._thread_id = None
            ready.set()

    def start(self, *, ready_timeout_s: float = 2.0) -> tuple[bool, str]:
        """Register the global hotkey and start the message pump. Never raises."""
        with self._lock:
            if self.is_running:
                return True, f"Global PTT already listening ({self.label})."
            if os.name != "nt":
                return False, "Global push-to-talk is supported only on Windows."
            if not callable(self._on_trigger):
                return False, "Global push-to-talk callback is not callable."
            try:
                user32 = ctypes.WinDLL("user32", use_last_error=True)
                kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
                _configure_win32_sigs(user32, kernel32)
            except Exception as exc:
                return False, f"Win32 ctypes API unavailable: {exc}"

            self._stop_event.clear()
            self._registered = False
            self._start_error = ""
            self._thread_id = None
            self._user32 = user32
            ready = threading.Event()
            outcome: dict[str, Any] = {"ok": False, "error": ""}
            thread = threading.Thread(
                target=self._pump_loop,
                args=(user32, kernel32, ready, outcome),
                name="aero-global-ptt",
                daemon=True,
            )
            self._thread = thread
            try:
                thread.start()
            except Exception as exc:
                self._thread = None
                self._user32 = None
                return False, f"Failed to start PTT thread: {exc}"

        if not ready.wait(timeout=max(0.1, float(ready_timeout_s))):
            self.stop(timeout_s=0.5)
            return False, f"Timed out starting Global PTT ({self.label})."

        if not outcome["ok"]:
            self._start_error = str(outcome["error"] or "")
            thread.join(timeout=0.5)
            with self._lock:
                if self._thread is thread and not thread.is_alive():
                    self._thread = None
                    self._user32 = None
            return False, self._start_error or f"Failed to register hotkey {self.label}."

        return True, f"Global PTT listening ({self.label})."

    def stop(self, timeout_s: float = 2.0) -> bool:
        """Signal the message pump with WM_QUIT and join with a bounded timeout."""
        with self._lock:
            thread = self._thread
            tid = self._thread_id
            user32 = self._user32
            self._stop_event.set()
            if thread is None:
                self._registered = False
                self._thread_id = None
                self._user32 = None
                return True

        if tid and user32 is not None:
            try:
                user32.PostThreadMessageW(tid, WM_QUIT, 0, 0)
            except Exception:
                pass

        stopped = True
        if thread is not threading.current_thread():
            thread.join(timeout=max(0.1, float(timeout_s)))
            stopped = not thread.is_alive()

        with self._lock:
            if self._thread is thread and stopped:
                self._thread = None
                self._thread_id = None
                self._user32 = None
                self._registered = False
        return stopped

    def __enter__(self) -> "GlobalPushToTalk":
        self.start()
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.stop()
