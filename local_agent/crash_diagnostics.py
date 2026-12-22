"""Opt-in local, privacy-safe crash diagnostics (zero network egress).

Writes secret-scrubbed crash reports to AERO_HOME/crashes/ (default ~/.aero/crashes/),
retaining at most MAX_CRASH_FILES files. Importing this module has no side effects.
"""

from __future__ import annotations

import faulthandler
import json
import os
import platform
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Callable, TextIO

from .redaction import redact_text
from .version import AERO_VERSION

MAX_CRASH_FILES = 10
_LOCK = threading.Lock()
_INSTALLED = False
_ORIG_EXCEPTHOOK: Callable[[type[BaseException], BaseException, Any], Any] | None = None
_FAULT_FH: TextIO | None = None
_ACTIVE_DIR: Path | None = None


def get_crash_dir() -> Path:
    """Resolve the local crash directory dynamically from AERO_HOME."""
    raw = (os.environ.get("AERO_HOME") or "").strip()
    base = Path(raw) if raw else (Path.home() / ".aero")
    return base / "crashes"


def _prune_crash_files(crash_dir: Path, *, max_files: int = MAX_CRASH_FILES) -> None:
    try:
        files = [
            p
            for p in crash_dir.iterdir()
            if p.is_file() and (p.name.startswith("crash_") or p.name.startswith("faulthandler_"))
        ]
        files.sort(key=lambda p: (p.stat().st_mtime_ns, p.name), reverse=True)
        for old in files[max(1, int(max_files)) :]:
            try:
                old.unlink()
            except OSError:
                pass
    except OSError:
        pass


def write_crash_report(
    exc_type: type[BaseException],
    exc_value: BaseException,
    exc_tb: Any,
    *,
    crash_dir: Path | None = None,
    context: str = "",
    extra_secrets: tuple[str, ...] = (),
) -> Path | None:
    """Write a secret-scrubbed crash JSON file locally and prune old files."""
    if exc_type is KeyboardInterrupt or isinstance(exc_value, KeyboardInterrupt):
        return None
    target_dir = crash_dir if crash_dir is not None else (_ACTIVE_DIR or get_crash_dir())
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(target_dir, 0o700)
        except OSError:
            pass
        tb_text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        payload: dict[str, Any] = {
            "ts": round(time.time(), 3),
            "version": AERO_VERSION,
            "python": platform.python_version(),
            "platform": sys.platform,
            "pid": os.getpid(),
            "context": redact_text(context, extra_secrets, max_chars=200),
            "exc_type": redact_text(getattr(exc_type, "__name__", str(exc_type)), extra_secrets, max_chars=120),
            "message": redact_text(str(exc_value), extra_secrets, max_chars=1000),
            "traceback": redact_text(tb_text, extra_secrets, max_chars=16000),
        }
        ts_ms = int(time.time() * 1000)
        out_path = target_dir / f"crash_{ts_ms}_{os.getpid()}.json"
        suffix = 1
        while out_path.exists():
            out_path = target_dir / f"crash_{ts_ms}_{os.getpid()}_{suffix}.json"
            suffix += 1
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        try:
            os.chmod(out_path, 0o600)
        except OSError:
            pass
        _prune_crash_files(target_dir, max_files=MAX_CRASH_FILES)
        return out_path
    except Exception:
        return None


def install_hooks(
    *,
    enable_faulthandler: bool = False,
    crash_dir: Path | None = None,
    context: str = "cli",
) -> None:
    """Install local secret-scrubbed sys.excepthook (+ optional faulthandler) idempotently."""
    global _INSTALLED, _ORIG_EXCEPTHOOK, _FAULT_FH, _ACTIVE_DIR
    with _LOCK:
        _ACTIVE_DIR = crash_dir
        if not _INSTALLED:
            _ORIG_EXCEPTHOOK = sys.excepthook

            def _hook(exc_type: type[BaseException], exc_value: BaseException, exc_tb: Any) -> None:
                write_crash_report(exc_type, exc_value, exc_tb, crash_dir=_ACTIVE_DIR, context=context)
                if _ORIG_EXCEPTHOOK is not None:
                    _ORIG_EXCEPTHOOK(exc_type, exc_value, exc_tb)

            sys.excepthook = _hook
            _INSTALLED = True

        if enable_faulthandler and _FAULT_FH is None:
            target_dir = crash_dir if crash_dir is not None else get_crash_dir()
            try:
                target_dir.mkdir(parents=True, exist_ok=True)
                fh_path = target_dir / f"faulthandler_{int(time.time() * 1000)}_{os.getpid()}.log"
                fh = open(fh_path, "a", encoding="utf-8")
                faulthandler.enable(file=fh, all_threads=False)
                _FAULT_FH = fh
                _prune_crash_files(target_dir, max_files=MAX_CRASH_FILES)
            except Exception:
                pass


def uninstall_hooks() -> None:
    """Restore original sys.excepthook and close any faulthandler log handle."""
    global _INSTALLED, _ORIG_EXCEPTHOOK, _FAULT_FH, _ACTIVE_DIR
    with _LOCK:
        if _FAULT_FH is not None:
            try:
                faulthandler.disable()
            except Exception:
                pass
            try:
                _FAULT_FH.close()
            except OSError:
                pass
            _FAULT_FH = None
        if _INSTALLED and _ORIG_EXCEPTHOOK is not None:
            sys.excepthook = _ORIG_EXCEPTHOOK
        _ORIG_EXCEPTHOOK = None
        _ACTIVE_DIR = None
        _INSTALLED = False
