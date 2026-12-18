"""Lightweight system resource probing, Ollama unloading, and heavy-task gating."""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
from dataclasses import dataclass
import os
import subprocess
import sys
import threading
import time
from typing import Iterator

import httpx

DEFAULT_OLLAMA_MODEL = "qwen3.5:2b"
DEFAULT_OLLAMA_GENERATE_URL = "http://127.0.0.1:11434/api/generate"

_CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0
_CACHE_LOCK = threading.Lock()
_SNAP_CACHE: ResourceSnapshot | None = None
_SNAP_CACHE_MONO: float = 0.0
_VRAM_CACHE: tuple[int | None, int | None] = (None, None)
_VRAM_CACHE_MONO: float = 0.0

_HEAVY_TASK_SEM = threading.BoundedSemaphore(1)
_HEAVY_TASK_TLS = threading.local()


@dataclass(slots=True, frozen=True)
class ResourceSnapshot:
    ram_total_mb: int
    ram_avail_mb: int
    ram_used_pct: float
    commit_avail_mb: int
    vram_total_mb: int | None
    vram_free_mb: int | None
    ts: float


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def clear_resource_cache() -> None:
    """Reset cached RAM and VRAM probes (mainly for unit tests)."""
    global _SNAP_CACHE, _SNAP_CACHE_MONO, _VRAM_CACHE, _VRAM_CACHE_MONO
    with _CACHE_LOCK:
        _SNAP_CACHE = None
        _SNAP_CACHE_MONO = 0.0
        _VRAM_CACHE = (None, None)
        _VRAM_CACHE_MONO = 0.0


def _probe_memory() -> tuple[int, int, float, int]:
    """Return (ram_total_mb, ram_avail_mb, ram_used_pct, commit_avail_mb)."""
    if sys.platform != "win32":
        return 0, 0, 0.0, 0
    windll = getattr(ctypes, "windll", None)
    if windll is None:
        return 0, 0, 0.0, 0
    try:
        stat = _MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        fn = windll.kernel32.GlobalMemoryStatusEx
        fn.argtypes = [ctypes.POINTER(_MEMORYSTATUSEX)]
        fn.restype = ctypes.c_int
        if not fn(ctypes.byref(stat)):
            return 0, 0, 0.0, 0
        total_mb = int(stat.ullTotalPhys // (1024 * 1024))
        avail_mb = int(stat.ullAvailPhys // (1024 * 1024))
        commit_mb = int(stat.ullAvailPageFile // (1024 * 1024))
        used_pct = (
            round((stat.ullTotalPhys - stat.ullAvailPhys) * 100.0 / stat.ullTotalPhys, 1)
            if stat.ullTotalPhys > 0
            else float(stat.dwMemoryLoad)
        )
        return total_mb, avail_mb, used_pct, commit_mb
    except Exception:
        return 0, 0, 0.0, 0


def _probe_vram_csv(timeout_s: float = 1.5) -> tuple[int | None, int | None]:
    """Probe first NVIDIA GPU memory via nvidia-smi CSV output."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
            creationflags=_CREATE_NO_WINDOW,
        )
        if proc.returncode != 0:
            return None, None
        for raw_line in (proc.stdout or "").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 2:
                return None, None
            total = int(float(parts[0]))
            free = int(float(parts[1]))
            if total < 0 or free < 0:
                return None, None
            return total, free
    except Exception:
        return None, None
    return None, None


def _get_vram_cached(vram_ttl_s: float = 15.0) -> tuple[int | None, int | None]:
    global _VRAM_CACHE, _VRAM_CACHE_MONO
    now_mono = time.monotonic()
    with _CACHE_LOCK:
        if vram_ttl_s > 0 and _VRAM_CACHE_MONO > 0 and (now_mono - _VRAM_CACHE_MONO) < vram_ttl_s:
            return _VRAM_CACHE
    val = _probe_vram_csv(timeout_s=1.5)
    with _CACHE_LOCK:
        _VRAM_CACHE = val
        _VRAM_CACHE_MONO = time.monotonic()
    return val


def get_resource_snapshot(cache_ttl_s: float = 10.0, vram_ttl_s: float = 15.0) -> ResourceSnapshot:
    """Return a cached snapshot of host RAM, commit headroom, and GPU VRAM."""
    global _SNAP_CACHE, _SNAP_CACHE_MONO
    now_mono = time.monotonic()
    with _CACHE_LOCK:
        if cache_ttl_s > 0 and _SNAP_CACHE is not None and (now_mono - _SNAP_CACHE_MONO) < cache_ttl_s:
            return _SNAP_CACHE

    ram_total, ram_avail, ram_used_pct, commit_avail = _probe_memory()
    vram_total, vram_free = _get_vram_cached(vram_ttl_s=vram_ttl_s)
    snap = ResourceSnapshot(
        ram_total_mb=ram_total,
        ram_avail_mb=ram_avail,
        ram_used_pct=ram_used_pct,
        commit_avail_mb=commit_avail,
        vram_total_mb=vram_total,
        vram_free_mb=vram_free,
        ts=time.time(),
    )
    with _CACHE_LOCK:
        _SNAP_CACHE = snap
        _SNAP_CACHE_MONO = time.monotonic()
    return snap


def can_run_local_llm(min_ram_mb: int = 1800, min_vram_mb: int = 1200) -> tuple[bool, str]:
    """Check whether host RAM, commit headroom, and VRAM allow local LLM execution."""
    snap = get_resource_snapshot()
    if snap.ram_total_mb > 0:
        if snap.ram_avail_mb < min_ram_mb:
            return False, f"Low RAM: {snap.ram_avail_mb} MB free < {min_ram_mb} MB required"
        commit_floor = min(min_ram_mb, 800)
        if 0 < snap.commit_avail_mb < commit_floor:
            return False, f"Low commit headroom: {snap.commit_avail_mb} MB free < {commit_floor} MB required"
    if snap.vram_free_mb is not None and snap.vram_free_mb < min_vram_mb:
        return False, f"Low VRAM: {snap.vram_free_mb} MB free < {min_vram_mb} MB required"
    if snap.ram_total_mb == 0 and snap.vram_free_mb is None:
        return True, "ok (resource probes unavailable)"
    vram_txt = f"{snap.vram_free_mb} MB" if snap.vram_free_mb is not None else "n/a"
    return True, f"ok (RAM {snap.ram_avail_mb} MB free, VRAM {vram_txt} free)"


def unload_ollama(
    model: str = DEFAULT_OLLAMA_MODEL,
    url: str = DEFAULT_OLLAMA_GENERATE_URL,
    timeout_s: float = 3.0,
) -> bool:
    """Request Ollama to unload a model immediately via keep_alive=0."""
    target_model = (model or "").strip() or DEFAULT_OLLAMA_MODEL
    payload = {"model": target_model, "keep_alive": 0, "stream": False}
    try:
        resp = httpx.post(url, json=payload, timeout=timeout_s)
        return 200 <= int(resp.status_code) < 300
    except Exception:
        return False


class HeavyTaskGuard:
    """Process-wide re-entrant Semaphore(1) guard preventing concurrent heavy local tasks."""

    def __init__(self, timeout_s: float | None = 30.0) -> None:
        self.timeout_s = timeout_s

    def _acquire_raw(self, timeout_s: float | None) -> bool:
        if timeout_s is None:
            return _HEAVY_TASK_SEM.acquire()
        return _HEAVY_TASK_SEM.acquire(timeout=max(0.0, float(timeout_s)))

    def _enter_slot(self, timeout_s: float | None) -> None:
        depth = int(getattr(_HEAVY_TASK_TLS, "depth", 0))
        if depth == 0 and not self._acquire_raw(timeout_s):
            raise TimeoutError("Heavy local task slot busy")
        _HEAVY_TASK_TLS.depth = depth + 1

    def _exit_slot(self) -> None:
        depth = int(getattr(_HEAVY_TASK_TLS, "depth", 0))
        if depth <= 0:
            return
        depth -= 1
        _HEAVY_TASK_TLS.depth = depth
        if depth == 0:
            _HEAVY_TASK_SEM.release()

    @contextmanager
    def acquire(self, timeout_s: float | None = None) -> Iterator[bool]:
        eff = self.timeout_s if timeout_s is None else timeout_s
        self._enter_slot(eff)
        try:
            yield True
        finally:
            self._exit_slot()

    def __enter__(self) -> HeavyTaskGuard:
        self._enter_slot(self.timeout_s)
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self._exit_slot()


def format_resource_summary(snap: ResourceSnapshot | None = None) -> str:
    """Return one concise status line for CLI status or dashboard."""
    cur = get_resource_snapshot() if snap is None else snap
    if cur.ram_total_mb > 0:
        ram_part = f"RAM: {cur.ram_avail_mb}/{cur.ram_total_mb} MB free ({cur.ram_used_pct:.1f}% used)"
        commit_part = f"Commit: {cur.commit_avail_mb} MB free"
    else:
        ram_part = "RAM: n/a"
        commit_part = "Commit: n/a"
    if cur.vram_total_mb is not None and cur.vram_free_mb is not None:
        vram_part = f"VRAM: {cur.vram_free_mb}/{cur.vram_total_mb} MB free"
    else:
        vram_part = "VRAM: n/a"
    return f"{ram_part} | {commit_part} | {vram_part}"
