"""Killswitch-aware subprocess execution with recursive process-tree termination.

Never invokes a shell (shell=False, list[str] argv only). Keeps CREATE_NO_WINDOW
on Windows and degrades gracefully on POSIX / non-psutil environments.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

try:
    import psutil  # type: ignore[import-untyped]
except Exception:  # pragma: no cover - optional fallback when psutil is absent
    psutil = None  # type: ignore[assignment]

_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
_DEFAULT_POLL_S = 0.25


def kill_tree(pid: int, *, grace_s: float = 0.3) -> bool:
    """Terminate a process and all descendants recursively (ignores already-exited PIDs)."""
    target_pid = int(pid or 0)
    if target_pid <= 0:
        return False
    killed_any = False

    if psutil is not None:
        try:
            parent = psutil.Process(target_pid)
        except Exception:
            return False
        try:
            children = parent.children(recursive=True)
        except Exception:
            children = []
        procs = list(reversed(children)) + [parent]
        for proc in procs:
            try:
                proc.terminate()
                killed_any = True
            except Exception:
                continue
        try:
            _gone, alive = psutil.wait_procs(procs, timeout=max(0.05, float(grace_s)))
        except Exception:
            alive = procs
        for proc in alive:
            try:
                proc.kill()
                killed_any = True
            except Exception:
                continue
        return killed_any

    # Fallback when psutil is not installed.
    if os.name == "nt":
        try:
            res = subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(target_pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3.0,
                check=False,
                creationflags=_CREATE_NO_WINDOW,
            )
            return res.returncode == 0
        except Exception:
            return False

    try:
        os.kill(target_pid, signal.SIGKILL)
        return True
    except ProcessLookupError:
        return False
    except Exception:
        return False


def _drain_after_kill(proc: subprocess.Popen[Any], *, text: bool) -> tuple[str, str]:
    try:
        out, err = proc.communicate(timeout=0.5)
    except Exception:
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
        try:
            proc.wait(timeout=0.2)
        except Exception:
            pass
        return "", ""
    if text:
        return str(out or ""), str(err or "")
    return (
        out.decode("utf-8", errors="replace") if isinstance(out, (bytes, bytearray)) else str(out or ""),
        err.decode("utf-8", errors="replace") if isinstance(err, (bytes, bytearray)) else str(err or ""),
    )


def run_tracked(
    cmd: Sequence[str],
    *,
    timeout: float,
    killswitch: Any = None,
    cwd: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    text: bool = True,
    encoding: str = "utf-8",
    errors: str = "replace",
    poll_s: float = _DEFAULT_POLL_S,
    on_tick: Callable[[], None] | None = None,
) -> tuple[int, str, str]:
    """Run an argument-list subprocess polled against deadline and killswitch.

    Returns (returncode, stdout, stderr). On abort, kills the entire process tree
    and appends 'killed (esc)' or 'killed (timeout)' to stderr.
    """
    if isinstance(cmd, (str, bytes)) or not cmd:
        raise ValueError("run_tracked requires a non-empty argument list (shell=False).")
    argv = [str(x) for x in cmd]

    if killswitch is not None and getattr(killswitch, "stopped", False) is True:
        return -15, "", "killed (esc)"

    eff_timeout = max(0.05, float(timeout))
    eff_poll = max(0.05, min(0.5, float(poll_s)))
    deadline = time.monotonic() + eff_timeout
    popen_kw: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "shell": False,
        "cwd": str(cwd) if cwd is not None else None,
        "env": dict(env) if env is not None else None,
        "creationflags": _CREATE_NO_WINDOW,
    }
    if text:
        popen_kw["text"] = True
        popen_kw["encoding"] = encoding
        popen_kw["errors"] = errors

    try:
        proc = subprocess.Popen(argv, **popen_kw)
    except FileNotFoundError as exc:
        return 127, "", f"Executable not found: {argv[0]} ({exc})"
    except Exception as exc:
        return 1, "", f"{type(exc).__name__}: {exc}"

    while True:
        if killswitch is not None and getattr(killswitch, "stopped", False) is True:
            kill_tree(proc.pid)
            out, err = _drain_after_kill(proc, text=text)
            msg = f"{err.rstrip()}\nkilled (esc)".lstrip() if err else "killed (esc)"
            return -15, out, msg

        rem = deadline - time.monotonic()
        if rem <= 0.0:
            kill_tree(proc.pid)
            out, err = _drain_after_kill(proc, text=text)
            msg = f"{err.rstrip()}\nkilled (timeout)".lstrip() if err else "killed (timeout)"
            return -9, out, msg

        slice_s = min(eff_poll, rem)
        try:
            out, err = proc.communicate(timeout=slice_s)
            if not text:
                out = out.decode("utf-8", errors="replace") if isinstance(out, (bytes, bytearray)) else str(out or "")
                err = err.decode("utf-8", errors="replace") if isinstance(err, (bytes, bytearray)) else str(err or "")
            return int(proc.returncode or 0), str(out or ""), str(err or "")
        except subprocess.TimeoutExpired:
            if on_tick is not None:
                try:
                    on_tick()
                except Exception:
                    pass
            continue
        except Exception as exc:
            kill_tree(proc.pid)
            return 1, "", f"{type(exc).__name__}: {exc}"


def is_windows() -> bool:
    return sys.platform == "win32"
