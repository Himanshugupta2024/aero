"""Optional low-latency local screen recorder using ffmpeg (hardware encoder preferred).

Requires `ffmpeg` on PATH (`winget install Gyan.FFmpeg`) — never installs silently.
Strictly gated by explicit `confirmed=True`, sensitive-window checks before and during
recording, KillSwitch abort, and bounded max duration. Never uploads or shares recordings.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import shutil
import subprocess
import threading
import time
from typing import Any, Callable

from .artifact_store import default_artifacts_dir
from .permission_policy import is_protected_path

ENCODER_PRIORITY: tuple[str, ...] = ("h264_qsv", "h264_nvenc", "libx264")


def detect_ffmpeg(which_fn: Callable[[str], str | None] = shutil.which) -> str:
    return str(which_fn("ffmpeg") or "")


def select_best_encoder(ffmpeg_bin: str, *, run_fn: Callable[..., Any] = subprocess.run) -> str:
    """Probe available H.264 encoder in hardware-first priority order (qsv -> nvenc -> libx264)."""
    if not ffmpeg_bin:
        return "libx264"
    try:
        proc = run_fn(
            [ffmpeg_bin, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=4.0,
            check=False,
        )
        out = (getattr(proc, "stdout", "") or "") + "\n" + (getattr(proc, "stderr", "") or "")
    except Exception:
        return "libx264"
    for enc in ENCODER_PRIORITY:
        if enc in out:
            return enc
    return "libx264"


def build_ffmpeg_command(
    ffmpeg_bin: str,
    out_path: Path,
    *,
    encoder: str = "libx264",
    fps: int = 15,
    max_duration_s: float = 120.0,
) -> list[str]:
    eff_fps = max(5, min(60, int(fps)))
    eff_dur = max(1.0, min(600.0, float(max_duration_s)))
    enc_args: list[str]
    if encoder == "h264_qsv":
        enc_args = ["-c:v", "h264_qsv", "-global_quality", "24"]
    elif encoder == "h264_nvenc":
        enc_args = ["-c:v", "h264_nvenc", "-preset", "p1", "-cq", "26"]
    else:
        enc_args = ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "26"]
    return [
        ffmpeg_bin,
        "-y",
        "-f",
        "gdigrab",
        "-framerate",
        str(eff_fps),
        "-i",
        "desktop",
        "-t",
        f"{eff_dur:.1f}",
        *enc_args,
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_path),
    ]


class FastScreenRecorder:
    """Bounded local-only screen recorder with live sensitive-window and KillSwitch watch."""

    def __init__(
        self,
        *,
        out_dir: Path | None = None,
        killswitch: Any = None,
        sensitive_check_fn: Callable[[], tuple[bool, str]] | None = None,
        ffmpeg_bin: str | None = None,
        popen_fn: Callable[..., Any] = subprocess.Popen,
        encoder_probe_fn: Callable[[str], str] = select_best_encoder,
    ) -> None:
        self._out_dir = Path(out_dir) if out_dir is not None else (default_artifacts_dir() / "recordings")
        self._killswitch = killswitch
        self._sensitive_check_fn = sensitive_check_fn
        self._ffmpeg_bin = detect_ffmpeg() if ffmpeg_bin is None else str(ffmpeg_bin)
        self._popen_fn = popen_fn
        self._encoder_probe_fn = encoder_probe_fn
        self._lock = threading.Lock()
        self._proc: Any = None
        self._out_path: Path | None = None
        self._stop_evt = threading.Event()
        self._watch_thread: threading.Thread | None = None
        self._stop_reason = ""
        self._encoder = ""

    def _check_sensitive(self) -> tuple[bool, str]:
        if self._sensitive_check_fn is not None:
            return self._sensitive_check_fn()
        from .live_capture import has_sensitive_window_on_monitor

        return has_sensitive_window_on_monitor(1)

    def start(self, *, confirmed: bool = False, fps: int = 15, max_duration_s: float = 120.0) -> dict[str, Any]:
        if not confirmed:
            return {"ok": False, "reason": "confirm_required", "path": ""}
        if not self._ffmpeg_bin:
            return {
                "ok": False,
                "reason": "ffmpeg_missing",
                "hint": "Install ffmpeg via `winget install Gyan.FFmpeg` (free) or use Xbox Game Bar.",
                "path": "",
            }
        prot, prot_why = is_protected_path(self._out_dir)
        if prot:
            return {"ok": False, "reason": prot_why or "protected_path", "path": ""}
        sens_hit, sens_why = self._check_sensitive()
        if sens_hit:
            return {"ok": False, "reason": sens_why or "sensitive_window", "blocked": True, "path": ""}
        if self._killswitch is not None and bool(getattr(self._killswitch, "stopped", False)):
            return {"ok": False, "reason": "kill_switch_triggered", "path": ""}

        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return {"ok": False, "reason": "already_recording", "path": str(self._out_path or "")}
            self._out_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_path = self._out_dir / f"aero_rec_{stamp}.mp4"
            enc = self._encoder_probe_fn(self._ffmpeg_bin)
            cmd = build_ffmpeg_command(self._ffmpeg_bin, out_path, encoder=enc, fps=fps, max_duration_s=max_duration_s)
            try:
                proc = self._popen_fn(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except Exception as exc:
                return {"ok": False, "reason": f"spawn_failed:{type(exc).__name__}", "path": ""}
            self._proc = proc
            self._out_path = out_path
            self._encoder = enc
            self._stop_reason = ""
            self._stop_evt.clear()
            self._watch_thread = threading.Thread(target=self._watch_loop, name="aero-fast-rec-watch", daemon=True)
            self._watch_thread.start()
        return {"ok": True, "path": str(out_path), "encoder": enc, "fps": int(fps), "max_duration_s": float(max_duration_s), "cloud_upload": False}

    def _watch_loop(self) -> None:
        while not self._stop_evt.is_set():
            proc = self._proc
            if proc is None or proc.poll() is not None:
                break
            if self._killswitch is not None and bool(getattr(self._killswitch, "stopped", False)):
                self.stop(reason="kill_switch")
                break
            sens_hit, _ = self._check_sensitive()
            if sens_hit:
                self.stop(reason="sensitive_window")
                break
            self._stop_evt.wait(0.5)

    def stop(self, *, reason: str = "manual") -> dict[str, Any]:
        self._stop_evt.set()
        with self._lock:
            proc = self._proc
            out_path = self._out_path
            self._proc = None
            if not self._stop_reason:
                self._stop_reason = reason
            stop_reason = self._stop_reason
        if proc is not None and proc.poll() is None:
            try:
                if proc.stdin is not None:
                    proc.stdin.write(b"q\n")
                    proc.stdin.flush()
            except Exception:
                pass
            try:
                proc.wait(timeout=3.0)
            except Exception:
                try:
                    proc.terminate()
                    proc.wait(timeout=1.5)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
        wt = self._watch_thread
        if wt is not None and wt.is_alive() and wt is not threading.current_thread():
            wt.join(timeout=1.0)
        self._watch_thread = None
        exists = bool(out_path is not None and out_path.is_file())
        size_bytes = int(out_path.stat().st_size) if exists and out_path is not None else 0
        return {
            "ok": exists and size_bytes > 0,
            "reason": stop_reason,
            "path": str(out_path or ""),
            "size_bytes": size_bytes,
            "encoder": self._encoder,
            "cloud_upload": False,
        }
