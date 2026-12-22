"""Lightweight system resource probing, Ollama unloading, and heavy-task gating."""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
from dataclasses import dataclass, field
import ipaddress
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlparse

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


def get_commit_totals() -> tuple[int, int]:
    """Return exact (commit_total_mb, commit_avail_mb) from GlobalMemoryStatusEx (0, 0 if unavailable)."""
    if sys.platform != "win32":
        return 0, 0
    windll = getattr(ctypes, "windll", None)
    if windll is None:
        return 0, 0
    try:
        stat = _MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        fn = windll.kernel32.GlobalMemoryStatusEx
        fn.argtypes = [ctypes.POINTER(_MEMORYSTATUSEX)]
        fn.restype = ctypes.c_int
        if not fn(ctypes.byref(stat)):
            return 0, 0
        return (
            int(stat.ullTotalPageFile // (1024 * 1024)),
            int(stat.ullAvailPageFile // (1024 * 1024)),
        )
    except Exception:
        return 0, 0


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


def get_resource_snapshot(cache_ttl_s: float = 2.0, vram_ttl_s: float = 15.0) -> ResourceSnapshot:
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


def _normalize_ollama_model_tag(name: str) -> str:
    raw = (name or "").strip().lower()
    if not raw:
        return ""
    return raw[:-7] if raw.endswith(":latest") else raw


def _ollama_origin(ollama_url: str) -> str:
    """Return strictly loopback scheme://host[:port] for Ollama, or '' if non-loopback."""
    raw = (ollama_url or DEFAULT_OLLAMA_GENERATE_URL).strip()
    try:
        parsed = urlparse(raw)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            return ""
        host = parsed.hostname
        is_loop = True if host.lower() == "localhost" else ipaddress.ip_address(host).is_loopback
        if not is_loop:
            return ""
        port = f":{parsed.port}" if parsed.port else ""
        return f"{parsed.scheme}://{host}{port}"
    except Exception:
        return ""


def _ollama_ps_url(ollama_url: str) -> str:
    """Derive a strictly loopback /api/ps URL from an Ollama endpoint URL, or '' if non-loopback."""
    origin = _ollama_origin(ollama_url)
    return f"{origin}/api/ps" if origin else ""


_PDH_PID_RE = re.compile(r"pid_(\d+)_luid_(0x[0-9a-f]+_0x[0-9a-f]+)", re.I)


def parse_pdh_gpu_samples(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate Windows PDH GPU Process Memory samples into per-(PID, LUID) dedicated/shared MB."""
    buckets: dict[tuple[int, str], dict[str, Any]] = {}
    for row in samples or []:
        if not isinstance(row, dict):
            continue
        inst = str(row.get("InstanceName") or "")
        path = str(row.get("Path") or "").lower()
        try:
            val = float(row.get("CookedValue") or 0.0)
        except (TypeError, ValueError):
            continue
        m = _PDH_PID_RE.search(inst)
        if not m or val < 0:
            continue
        key = (int(m.group(1)), m.group(2).lower())
        entry = buckets.setdefault(
            key, {"pid": key[0], "luid": key[1], "dedicated_mb": 0.0, "shared_mb": 0.0}
        )
        if path.endswith("\\dedicated usage"):
            entry["dedicated_mb"] += val / (1024.0 * 1024.0)
        elif path.endswith("\\shared usage"):
            entry["shared_mb"] += val / (1024.0 * 1024.0)
    out = [
        {
            "pid": v["pid"],
            "luid": v["luid"],
            "dedicated_mb": round(v["dedicated_mb"], 1),
            "shared_mb": round(v["shared_mb"], 1),
        }
        for v in buckets.values()
        if v["dedicated_mb"] >= 1.0 or v["shared_mb"] >= 1.0
    ]
    out.sort(key=lambda x: (x["dedicated_mb"], x["shared_mb"]), reverse=True)
    return out


def probe_gpu_process_memory(timeout_s: float = 2.5, *, limit: int = 10) -> dict[str, Any]:
    """Query per-process Dedicated & Shared GPU VRAM via Windows PDH (on-demand only)."""
    if sys.platform != "win32":
        return {"ok": False, "source": "unavailable", "processes": [], "reason": "non-windows"}
    ps_cmd = (
        "$s = (Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage',"
        "'\\GPU Process Memory(*)\\Shared Usage' -ErrorAction SilentlyContinue).CounterSamples; "
        "if ($s) { $s | Select-Object InstanceName,Path,CookedValue | ConvertTo-Json -Compress }"
    )
    try:
        from aero_core.safety.procs import run_tracked

        rc, out_s, _err_s = run_tracked(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            timeout=max(0.5, min(6.0, float(timeout_s))),
        )
        if rc != 0 or not out_s.strip():
            return {"ok": False, "source": "pdh", "processes": [], "reason": "counters unavailable"}
        parsed = json.loads(out_s.strip())
        rows = parsed if isinstance(parsed, list) else ([parsed] if isinstance(parsed, dict) else [])
        agg = parse_pdh_gpu_samples(rows)[: max(1, min(30, int(limit)))]
        return {"ok": True, "source": "pdh", "processes": agg}
    except Exception as exc:
        return {"ok": False, "source": "pdh", "processes": [], "reason": type(exc).__name__}


def probe_ollama_models_info(ollama_url: str = DEFAULT_OLLAMA_GENERATE_URL, timeout_s: float = 0.8) -> dict[str, Any]:
    """Return loopback-only Ollama /api/ps loaded models and /api/tags installed sizes (never launches)."""
    origin = _ollama_origin(ollama_url)
    if not origin:
        return {"ok": False, "loaded": [], "installed": [], "reason": "non-loopback ollama url"}
    loaded: list[dict[str, Any]] = []
    installed: list[dict[str, Any]] = []
    err = ""
    try:
        with httpx.Client(trust_env=False, follow_redirects=False, timeout=timeout_s) as client:
            r_ps = client.get(f"{origin}/api/ps")
            if int(r_ps.status_code) < 400:
                data = r_ps.json()
                for m in (data.get("models") if isinstance(data, dict) else None) or []:
                    if isinstance(m, dict):
                        loaded.append(
                            {
                                "name": str(m.get("name") or m.get("model") or ""),
                                "size_mb": round(float(m.get("size") or 0) / (1024.0 * 1024.0), 1),
                                "size_vram_mb": round(float(m.get("size_vram") or 0) / (1024.0 * 1024.0), 1),
                            }
                        )
            else:
                err = f"/api/ps HTTP {r_ps.status_code}"
            r_tg = client.get(f"{origin}/api/tags")
            if int(r_tg.status_code) < 400:
                data = r_tg.json()
                for m in (data.get("models") if isinstance(data, dict) else None) or []:
                    if isinstance(m, dict):
                        installed.append(
                            {
                                "name": str(m.get("name") or m.get("model") or ""),
                                "size_mb": round(float(m.get("size") or 0) / (1024.0 * 1024.0), 1),
                            }
                        )
            elif not err:
                err = f"/api/tags HTTP {r_tg.status_code}"
        return {"ok": bool(not err or loaded or installed), "loaded": loaded, "installed": installed, "reason": err}
    except Exception as exc:
        return {"ok": False, "loaded": [], "installed": [], "reason": type(exc).__name__}


_VLM_PROJECTOR_HEADROOM_MB = 512
_VLM_MODEL_TAG_RE = re.compile(
    r"(?:^|[/:_-])("
    r"qwen3\.5"
    r"|vl\d*"
    r"|vision"
    r"|llava"
    r"|gemma3"
    r"|mm(?:proj)?"
    r"|projector"
    r")(?:$|[/:_.-])",
    re.IGNORECASE,
)


def _vlm_projector_headroom_mb(model_name: str) -> int:
    """Return extra multimodal projector headroom (MB) for VLM-capable model tags."""
    tag = _normalize_ollama_model_tag(model_name)
    if not tag:
        return 0
    return _VLM_PROJECTOR_HEADROOM_MB if _VLM_MODEL_TAG_RE.search(tag) else 0


def estimate_local_model_mb(
    model_name: str,
    *,
    ollama_info: dict[str, Any] | None = None,
    model_path: Path | None = None,
) -> dict[str, int]:
    """Estimate RAM/VRAM MB needed from /api/ps size_vram, /api/tags size, or file size * 1.25.

    Cold-load estimates include +512 MB projector headroom for VLM-capable model tags;
    already-loaded /api/ps entries retain their live measured footprint.
    """
    want = _normalize_ollama_model_tag(model_name)
    proj_mb = _vlm_projector_headroom_mb(want)
    if ollama_info and want:
        for entry in ollama_info.get("loaded") or []:
            if _normalize_ollama_model_tag(str(entry.get("name") or "")) == want:
                vram = max(0, int(round(float(entry.get("size_vram_mb") or 0))))
                tot = max(0, int(round(float(entry.get("size_mb") or vram))))
                return {"ram_mb": max(256, tot - vram + 256), "vram_mb": vram, "already_loaded": 1}
        for entry in ollama_info.get("installed") or []:
            if _normalize_ollama_model_tag(str(entry.get("name") or "")) == want:
                sz = int(round(float(entry.get("size_mb") or 0) * 1.25))
                return {
                    "ram_mb": max(1200, min(sz + 512, 8192)) + proj_mb,
                    "vram_mb": max(1024, sz) + proj_mb,
                    "already_loaded": 0,
                }
    if model_path is not None:
        try:
            if model_path.is_file():
                f_mb = int(round((model_path.stat().st_size / (1024.0 * 1024.0)) * 1.25))
                return {"ram_mb": max(512, f_mb + 256) + proj_mb, "vram_mb": 0, "already_loaded": 0}
        except OSError:
            pass
    return {"ram_mb": 1800 + proj_mb, "vram_mb": 1200 + proj_mb, "already_loaded": 0}


def preflight_local_server(
    kind: str,
    *,
    model_name: str = "",
    model_path: Path | None = None,
    ollama_url: str = "",
    min_commit_mb: int = 800,
    snap: ResourceSnapshot | None = None,
) -> tuple[bool, str, dict[str, Any]]:
    """Compare required RAM/commit/VRAM against live headroom before spawning a local server."""
    cur = get_resource_snapshot() if snap is None else snap
    norm_kind = (kind or "").strip().lower()
    if norm_kind == "whisper":
        est = estimate_local_model_mb("whisper", model_path=model_path)
        min_ram = max(512, est["ram_mb"])
        min_vram = 0
    else:
        info = probe_ollama_models_info(ollama_url) if ollama_url else None
        est = estimate_local_model_mb(model_name or DEFAULT_OLLAMA_MODEL, ollama_info=info)
        min_ram = max(1200, est["ram_mb"])
        min_vram = 0 if est.get("already_loaded") else max(1000, est["vram_mb"])

    details = {
        "kind": norm_kind,
        "needed_ram_mb": min_ram,
        "needed_vram_mb": min_vram,
        "needed_commit_mb": min_commit_mb,
        "avail_ram_mb": cur.ram_avail_mb,
        "avail_commit_mb": cur.commit_avail_mb,
        "avail_vram_mb": cur.vram_free_mb,
    }
    if cur.ram_total_mb > 0:
        if cur.ram_avail_mb < min_ram:
            return False, f"Low RAM for {norm_kind}: {cur.ram_avail_mb} MB free < {min_ram} MB needed", details
        if 0 < cur.commit_avail_mb < min_commit_mb:
            return False, f"Low commit headroom for {norm_kind}: {cur.commit_avail_mb} MB free < {min_commit_mb} MB needed", details
    if min_vram > 0 and cur.vram_free_mb is not None and cur.vram_free_mb < min_vram:
        return False, f"Low VRAM for {norm_kind}: {cur.vram_free_mb} MB free < {min_vram} MB needed", details
    return True, "ok", details


DEFAULT_UTTERANCE_MAX_LLM_CALLS = 3

BUDGET_PROFILES: dict[str, dict[str, float | int]] = {
    "quick": {"max_steps": 10, "max_seconds": 60.0, "max_llm_calls": 6, "max_retries": 1},
    "normal": {"max_steps": 40, "max_seconds": 600.0, "max_llm_calls": 30, "max_retries": 1},
    "long": {"max_steps": 120, "max_seconds": 3600.0, "max_llm_calls": 80, "max_retries": 2},
}


@dataclass(slots=True)
class ExecutionBudget:
    """Shared execution bounds (steps, wall-clock timeout, LLM calls, retries) for agent loops."""

    max_steps: int = 12
    max_seconds: float = 90.0
    max_llm_calls: int = 15
    max_retries: int = 1
    started_at: float = field(default_factory=time.monotonic)
    steps_used: int = 0
    llm_calls_used: int = 0

    @classmethod
    def from_profile(cls, name: str = "normal", **overrides: Any) -> "ExecutionBudget":
        key = str(name or "normal").strip().lower()
        if key not in BUDGET_PROFILES:
            allowed = ", ".join(BUDGET_PROFILES)
            raise ValueError(f"Unknown budget profile '{name}'. Allowed: {allowed}")
        cfg: dict[str, Any] = dict(BUDGET_PROFILES[key])
        for k, v in overrides.items():
            if v is not None:
                cfg[k] = v
        return cls(
            max_steps=int(cfg["max_steps"]),
            max_seconds=float(cfg["max_seconds"]),
            max_llm_calls=int(cfg["max_llm_calls"]),
            max_retries=int(cfg["max_retries"]),
            started_at=float(cfg.get("started_at", time.monotonic())),
            steps_used=int(cfg.get("steps_used", 0)),
            llm_calls_used=int(cfg.get("llm_calls_used", 0)),
        )

    def check(self, *, killswitch: Any = None) -> tuple[bool, str]:
        if killswitch is not None and getattr(killswitch, "stopped", False) is True:
            return False, "stopped"
        if (time.monotonic() - self.started_at) >= float(self.max_seconds):
            return False, f"timeout ({self.max_seconds:.0f}s)"
        if self.steps_used >= int(self.max_steps):
            return False, f"max_steps ({self.max_steps})"
        if self.llm_calls_used >= int(self.max_llm_calls):
            return False, f"max_llm_calls ({self.max_llm_calls})"
        return True, "ok"

    def check_step_only(self, *, killswitch: Any = None) -> tuple[bool, str]:
        if killswitch is not None and getattr(killswitch, "stopped", False) is True:
            return False, "stopped"
        if (time.monotonic() - self.started_at) >= float(self.max_seconds):
            return False, f"timeout ({self.max_seconds:.0f}s)"
        return True, "ok"

    def remaining_s(self) -> float:
        return max(0.0, float(self.max_seconds) - (time.monotonic() - self.started_at))


def probe_ollama_loaded_model(
    ollama_url: str,
    target_model: str,
    timeout_s: float = 0.8,
) -> tuple[bool, str]:
    """Return (True, reason) iff a healthy loopback Ollama already has target_model loaded in memory."""
    ps_url = _ollama_ps_url(ollama_url)
    if not ps_url:
        return False, "non-loopback ollama url"
    want = _normalize_ollama_model_tag(target_model)
    if not want:
        return False, "empty target model"
    try:
        with httpx.Client(trust_env=False, follow_redirects=False, timeout=timeout_s) as client:
            resp = client.get(ps_url)
        if int(resp.status_code) >= 400:
            return False, f"ollama /api/ps HTTP {resp.status_code}"
        data = resp.json()
        models = data.get("models") if isinstance(data, dict) else None
        if not isinstance(models, list) or not models:
            return False, "no model loaded"
        loaded_names: list[str] = []
        for entry in models:
            if not isinstance(entry, dict):
                continue
            cand_raw = str(entry.get("name") or entry.get("model") or "").strip()
            if not cand_raw:
                continue
            loaded_names.append(cand_raw)
            if _normalize_ollama_model_tag(cand_raw) == want:
                return True, f"already loaded ({cand_raw})"
        return False, f"different model loaded ({', '.join(loaded_names[:2]) or 'unknown'})"
    except Exception as exc:
        return False, f"ollama /api/ps unreachable ({type(exc).__name__})"


def can_run_local_llm(
    min_ram_mb: int = 1800,
    min_vram_mb: int = 1200,
    *,
    ollama_url: str = "",
    target_model: str = "",
) -> tuple[bool, str]:
    """Check host RAM, pressure, commit headroom, and VRAM using model-size estimates.

    Blocks when assess_resource_pressure reports 'critical' unless target_model is already
    loaded in /api/ps AND the hard RAM floor still passes (commit floor is also kept).
    Avoids the slow PDH PowerShell probe on the hot path.
    """
    snap = get_resource_snapshot()
    # Hard RAM floor is never waived even when a model is already resident.
    if snap.ram_total_mb > 0 and snap.ram_avail_mb < min_ram_mb:
        return False, f"Low RAM: {snap.ram_avail_mb} MB free < {min_ram_mb} MB required"

    pressure = assess_resource_pressure(snap)
    pressure_level = str(pressure.get("level") or "normal").strip().lower()
    pressure_reasons = [str(r) for r in (pressure.get("reasons") or []) if r]

    already_loaded = False
    loaded_why = ""
    need_loaded_probe = bool(
        ollama_url
        and target_model
        and (
            pressure_level == "critical"
            or (snap.vram_free_mb is not None and snap.vram_free_mb < min_vram_mb)
        )
    )
    if need_loaded_probe:
        already_loaded, loaded_why = probe_ollama_loaded_model(ollama_url, target_model)

    if pressure_level == "critical" and not already_loaded:
        why_txt = ", ".join(pressure_reasons) if pressure_reasons else "critical"
        extra = f" ({loaded_why})" if (ollama_url and target_model and loaded_why) else ""
        return False, f"Critical resource pressure: {why_txt}{extra}"

    eff_min_ram = min_ram_mb
    eff_min_vram = min_vram_mb
    commit_floor = min(min_ram_mb, 800)
    if target_model:
        # Check loaded/installed size only when not already known loaded.
        info: dict[str, Any] | None = None
        if ollama_url and not already_loaded:
            if not loaded_why:
                already_loaded, loaded_why = probe_ollama_loaded_model(ollama_url, target_model)
            if not already_loaded and "unreachable" not in loaded_why and "non-loopback" not in loaded_why:
                info = probe_ollama_models_info(ollama_url)
        est = estimate_local_model_mb(target_model, ollama_info=info)
        if not already_loaded:
            eff_min_ram = max(min_ram_mb, int(est["ram_mb"]))
            eff_min_vram = max(min_vram_mb, int(est["vram_mb"]))
            # Guard against Windows 0xc0000409 crashes when cold-loading multi-GB models under tight commit.
            commit_floor = max(1200, min(eff_min_ram, 2000))
        else:
            commit_floor = max(800, min(min_ram_mb, 1000))

    if snap.ram_total_mb > 0:
        if snap.ram_avail_mb < eff_min_ram:
            return False, f"Low RAM: {snap.ram_avail_mb} MB free < {eff_min_ram} MB required"
        if 0 < snap.commit_avail_mb < commit_floor:
            return False, f"Low commit headroom: {snap.commit_avail_mb} MB free < {commit_floor} MB required"
    if snap.vram_free_mb is not None and snap.vram_free_mb < eff_min_vram:
        if already_loaded:
            return True, f"ok (reusing {loaded_why}; VRAM {snap.vram_free_mb} MB free)"
        if ollama_url and target_model:
            return False, f"Low VRAM: {snap.vram_free_mb} MB free < {eff_min_vram} MB required ({loaded_why or 'not loaded'})"
        return False, f"Low VRAM: {snap.vram_free_mb} MB free < {eff_min_vram} MB required"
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


_CPU_PREV_TIMES: tuple[int, int, int] | None = None
_CPU_LOCK = threading.Lock()
_MODEL_PROC_NAMES = frozenset({"whisper-server.exe", "ollama.exe", "ollama_llama_server.exe", "llama-server.exe"})


class _FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", ctypes.c_ulong), ("dwHighDateTime", ctypes.c_ulong)]


def _ft_to_int(ft: _FILETIME) -> int:
    return (int(ft.dwHighDateTime) << 32) | int(ft.dwLowDateTime)


def probe_cpu_percent(sample_s: float = 0.05) -> float | None:
    """Read host CPU utilization % via Win32 GetSystemTimes (cached delta, zero subprocesses)."""
    global _CPU_PREV_TIMES
    if sys.platform != "win32":
        return None
    windll = getattr(ctypes, "windll", None)
    if windll is None:
        return None

    def _read_times() -> tuple[int, int, int] | None:
        idle, kernel, user = _FILETIME(), _FILETIME(), _FILETIME()
        if not windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
            return None
        return _ft_to_int(idle), _ft_to_int(kernel), _ft_to_int(user)

    try:
        with _CPU_LOCK:
            t1 = _CPU_PREV_TIMES
            if t1 is None:
                t1 = _read_times()
                if t1 is None:
                    return None
                if sample_s > 0:
                    time.sleep(min(0.25, float(sample_s)))
                t2 = _read_times()
            else:
                t2 = _read_times()
            if t2 is None:
                return None
            _CPU_PREV_TIMES = t2
        d_idle = t2[0] - t1[0]
        d_tot = (t2[1] - t1[1]) + (t2[2] - t1[2])
        if d_tot <= 0:
            return None
        busy = max(0.0, min(100.0, (1.0 - (d_idle / d_tot)) * 100.0))
        return round(busy, 1)
    except Exception:
        return None


class _PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", ctypes.c_ulong),
        ("cntUsage", ctypes.c_ulong),
        ("th32ProcessID", ctypes.c_ulong),
        ("th32DefaultHeapID", ctypes.c_size_t),
        ("th32ModuleID", ctypes.c_ulong),
        ("cntThreads", ctypes.c_ulong),
        ("th32ParentProcessID", ctypes.c_ulong),
        ("pcPriClassBase", ctypes.c_long),
        ("dwFlags", ctypes.c_ulong),
        ("szExeFile", ctypes.c_wchar * 260),
    ]


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def list_active_model_processes() -> list[dict[str, Any]]:
    """Read-only inventory of running local model server processes (never terminates anything)."""
    if sys.platform != "win32":
        return []
    windll = getattr(ctypes, "windll", None)
    if windll is None:
        return []
    TH32CS_SNAPPROCESS = 0x00000002
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    PROCESS_VM_READ = 0x0010
    INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
    k32 = windll.kernel32
    psapi = getattr(windll, "psapi", None)
    snap = k32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if not snap or snap == INVALID_HANDLE_VALUE:
        return []
    out: list[dict[str, Any]] = []
    try:
        pe = _PROCESSENTRY32W()
        pe.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
        if not k32.Process32FirstW(snap, ctypes.byref(pe)):
            return []
        while True:
            name = str(pe.szExeFile or "")
            if name.lower() in _MODEL_PROC_NAMES:
                pid = int(pe.th32ProcessID)
                rss_mb: float | None = None
                if psapi is not None:
                    h = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ, False, pid)
                    if h:
                        try:
                            pmc = _PROCESS_MEMORY_COUNTERS()
                            pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
                            if psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
                                rss_mb = round(pmc.WorkingSetSize / (1024.0 * 1024.0), 1)
                        finally:
                            k32.CloseHandle(h)
                out.append({"pid": pid, "name": name, "rss_mb": rss_mb})
            if not k32.Process32NextW(snap, ctypes.byref(pe)):
                break
    except Exception:
        return []
    finally:
        k32.CloseHandle(snap)
    return out


def assess_resource_pressure(
    snap: ResourceSnapshot | None = None,
    *,
    previous_level: str = "normal",
    cpu_pct: float | None = None,
    active_model_procs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Classify host pressure ('normal'|'constrained'|'critical') with recovery hysteresis.

    Read-only admission check: never kills user or model processes.
    """
    cur = get_resource_snapshot() if snap is None else snap
    eff_cpu = probe_cpu_percent() if cpu_pct is None else cpu_pct
    procs = list_active_model_processes() if active_model_procs is None else list(active_model_procs)
    prev = str(previous_level or "normal").strip().lower()
    reasons: list[str] = []

    crit = False
    const = False
    if cur.ram_total_mb > 0:
        if cur.ram_avail_mb < 1200:
            crit = True
            reasons.append(f"critical_ram:{cur.ram_avail_mb}MB")
        elif cur.ram_avail_mb < (3200 if prev in {"constrained", "critical"} else 2800):
            const = True
            reasons.append(f"low_ram:{cur.ram_avail_mb}MB")
        if 0 < cur.commit_avail_mb < 800:
            crit = True
            reasons.append(f"critical_commit:{cur.commit_avail_mb}MB")
        elif 0 < cur.commit_avail_mb < (1800 if prev in {"constrained", "critical"} else 1500):
            const = True
            reasons.append(f"low_commit:{cur.commit_avail_mb}MB")
    if cur.vram_free_mb is not None:
        if cur.vram_free_mb < 600:
            crit = True
            reasons.append(f"critical_vram:{cur.vram_free_mb}MB")
        elif cur.vram_free_mb < (1400 if prev in {"constrained", "critical"} else 1200):
            const = True
            reasons.append(f"low_vram:{cur.vram_free_mb}MB")
    if eff_cpu is not None and eff_cpu >= (75.0 if prev in {"constrained", "critical"} else 85.0):
        const = True
        reasons.append(f"high_cpu:{eff_cpu:.1f}%")
    if len(procs) >= 2:
        const = True
        reasons.append(f"multiple_model_procs:{len(procs)}")

    # Recovery hysteresis prevents flapping right at the critical threshold.
    if not crit and prev == "critical" and cur.ram_total_mb > 0:
        if cur.ram_avail_mb < 1600 or (0 < cur.commit_avail_mb < 1100):
            crit = True
            reasons.append("hysteresis_hold_critical")

    level = "critical" if crit else ("constrained" if const else "normal")
    return {
        "level": level,
        "allow_heavy_local": level == "normal",
        "low_resource_mode": level != "normal",
        "cpu_pct": eff_cpu,
        "ram_avail_mb": cur.ram_avail_mb,
        "commit_avail_mb": cur.commit_avail_mb,
        "vram_free_mb": cur.vram_free_mb,
        "active_model_procs": procs,
        "reasons": reasons,
    }
