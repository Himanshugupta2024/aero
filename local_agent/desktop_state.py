"""Shared desktop state, cross-process stop signal, timeline, and safe undo helpers for Aero P3.

Pure stdlib + existing Aero modules (zero tkinter, zero open TCP ports, zero extra deps).
"""

from __future__ import annotations

import json
import os
import secrets
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from .brain import DEFAULT_HOME_DIR, scrub_secrets
from .memory import MemoryStore
from .models import Intent
from .resources import ResourceSnapshot

DEFAULT_DESKTOP_STATE_PATH = DEFAULT_HOME_DIR / "desktop_state.json"
DEFAULT_STOP_SIGNAL_PATH = DEFAULT_HOME_DIR / "stop.signal"
DEFAULT_UTTERANCE_LOG_PATH = DEFAULT_HOME_DIR / "utterances.jsonl"

_ATOMIC_MAX_BYTES = 16_384
_CAPTURE_PRESERVE_MAX_AGE_S = 20.0
_CAPTURE_KEYS = ("capture_state", "capture_fps", "dropped_frames", "cloud_sharing", "egress_provider")
_VOICE_TELEMETRY_KEYS = ("active_mic", "wake_engine", "wake_state", "audio_level_dbfs")


def _clean_egress_provider(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    raw = " ".join(value.split()).strip()
    if not raw:
        return ""
    return scrub_secrets(raw)[:48]


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> bool:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps(payload, ensure_ascii=False)
        fd, tmp_name = tempfile.mkstemp(prefix=".aero_", suffix=".tmp", dir=str(path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(raw)
                fh.flush()
            os.replace(tmp_name, path)
            return True
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            return False
    except Exception:
        return False


def _standby_mutex_alive() -> bool:
    if os.name != "nt":
        return False
    try:
        from .tray import _standby_running

        return bool(_standby_running())
    except Exception:
        return False


def classify_status_state(label: str) -> str:
    """Map an OverlayUI status string to a compact P3/9-state badge key."""
    low = " ".join((label or "").lower().split()).strip()
    if not low:
        return "idle"
    if "blocked" in low:
        return "blocked"
    if "confirmation required" in low:
        return "confirmation_required"
    if "stopped" in low or "cancel" in low:
        return "stopped"
    if "thinking" in low:
        return "thinking"
    if "completed" in low:
        return "completed"
    if "waiting for user" in low or low in {"waiting", "waiting..."}:
        return "waiting"
    if any(tok in low for tok in ("unavailable", "offline", "failed", "error")):
        return "error"
    if any(tok in low for tok in ("confirm?", "confirm needed", "waiting for your reply", "which ")):
        return "confirm"
    if "speaking" in low:
        return "speaking"
    if "transcrib" in low:
        return "transcribing"
    if "standby" in low:
        return "standby"
    if any(tok in low for tok in ("listening", "push-to-talk", "double-space")):
        return "listening"
    if any(tok in low for tok in ("opening", "switching", "clicked", "playbook", "preparing", "heard:", "working", "running", "typing", "scrolling")):
        return "acting"
    return "idle"


def publish_desktop_state(
    label: str,
    color: str = "#38bdf8",
    *,
    path: Path | None = None,
    state: str = "",
    capture: dict[str, Any] | None = None,
    voice: dict[str, Any] | None = None,
) -> bool:
    """Atomically publish the latest Aero voice/overlay status for the floating Control Bar."""
    dst = path or DEFAULT_DESKTOP_STATE_PATH
    clean_label = scrub_secrets(" ".join((label or "").split()).strip())[:96]
    clean_color = (color or "#38bdf8").strip()
    if not (clean_color.startswith("#") and len(clean_color) == 7):
        clean_color = "#38bdf8"
    cur_ts = time.time()
    payload: dict[str, Any] = {
        "state": (state or classify_status_state(clean_label)).strip().lower()[:24],
        "label": clean_label or "Idle",
        "color": clean_color,
        "ts": round(cur_ts, 3),
        "pid": os.getpid(),
    }
    if isinstance(capture, dict):
        payload["capture_state"] = str(capture.get("state") or "off")[:24]
        payload["capture_fps"] = round(float(capture.get("fps") or 0.0), 1)
        payload["dropped_frames"] = int(capture.get("dropped_frames") or 0)
        payload["cloud_sharing"] = bool(capture.get("cloud_sharing", False))
        payload["egress_provider"] = _clean_egress_provider(capture.get("egress_provider"))
    else:
        payload["egress_provider"] = ""
        if dst.is_file():
            try:
                if dst.stat().st_size <= _ATOMIC_MAX_BYTES:
                    prev = json.loads(dst.read_text(encoding="utf-8"))
                    if isinstance(prev, dict) and any(k in prev for k in _CAPTURE_KEYS):
                        prev_ts = float(prev.get("ts") or 0.0)
                        if prev_ts > 0 and (cur_ts - prev_ts) <= _CAPTURE_PRESERVE_MAX_AGE_S:
                            if "capture_state" in prev:
                                payload["capture_state"] = str(prev.get("capture_state") or "off")[:24]
                            if "capture_fps" in prev:
                                payload["capture_fps"] = round(float(prev.get("capture_fps") or 0.0), 1)
                            if "dropped_frames" in prev:
                                payload["dropped_frames"] = int(prev.get("dropped_frames") or 0)
                            if "cloud_sharing" in prev:
                                payload["cloud_sharing"] = bool(prev.get("cloud_sharing", False))
                            payload["egress_provider"] = _clean_egress_provider(prev.get("egress_provider"))
            except Exception:
                pass
    if isinstance(voice, dict):
        am = scrub_secrets(" ".join(str(voice.get("active_mic") or "").split()).strip())[:96]
        if am:
            payload["active_mic"] = am
        we = str(voice.get("wake_engine") or "").strip().lower()[:24]
        if we:
            payload["wake_engine"] = we
        ws = str(voice.get("wake_state") or "").strip().lower()[:24]
        if ws:
            payload["wake_state"] = ws
        lvl = voice.get("audio_level_dbfs")
        if isinstance(lvl, (int, float)):
            payload["audio_level_dbfs"] = round(float(lvl), 1)
    elif dst.is_file():
        try:
            if dst.stat().st_size <= _ATOMIC_MAX_BYTES:
                prev_v = json.loads(dst.read_text(encoding="utf-8"))
                if isinstance(prev_v, dict) and (cur_ts - float(prev_v.get("ts") or 0.0)) <= 60.0:
                    for vk in _VOICE_TELEMETRY_KEYS:
                        if vk in prev_v:
                            payload[vk] = prev_v[vk]
        except Exception:
            pass
    return _atomic_write_json(dst, payload)


def read_desktop_state(
    *,
    path: Path | None = None,
    standby_alive: bool | None = None,
    stale_after_s: float = 20.0,
    now: float | None = None,
) -> dict[str, Any]:
    """Read live Aero status safely, degrading to Standby OFF when missing, corrupt, or stale."""
    src = path or DEFAULT_DESKTOP_STATE_PATH
    cur_ts = time.time() if now is None else float(now)
    alive = _standby_mutex_alive() if standby_alive is None else bool(standby_alive)
    fallback = {
        "state": "idle",
        "label": "Standby ON" if alive else "Standby OFF",
        "color": "#22c55e" if alive else "#64748b",
        "age_s": None,
        "standby_running": alive,
        "egress_provider": "",
    }
    if not src.is_file():
        return fallback
    try:
        if src.stat().st_size > _ATOMIC_MAX_BYTES:
            return fallback
        raw = json.loads(src.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return fallback
        ts = float(raw.get("ts") or 0.0)
        age = max(0.0, cur_ts - ts) if ts > 0 else stale_after_s + 1.0
        # If no live standby mutex is reported and state is stale, show Standby OFF cleanly.
        if age > stale_after_s and not alive:
            return {
                "state": "idle",
                "label": "Standby OFF",
                "color": "#64748b",
                "age_s": round(age, 1),
                "standby_running": False,
                "egress_provider": "",
            }
        label = str(raw.get("label") or "").strip()[:96] or fallback["label"]
        state = str(raw.get("state") or classify_status_state(label)).strip()[:24]
        color = str(raw.get("color") or fallback["color"]).strip()
        if not (color.startswith("#") and len(color) == 7):
            color = fallback["color"]
        out: dict[str, Any] = {
            "state": state,
            "label": label,
            "color": color,
            "age_s": round(age, 1),
            "standby_running": alive,
            "egress_provider": _clean_egress_provider(raw.get("egress_provider")),
        }
        if "capture_state" in raw:
            out["capture_state"] = str(raw.get("capture_state") or "off")[:24]
            out["capture_fps"] = round(float(raw.get("capture_fps") or 0.0), 1)
            out["dropped_frames"] = int(raw.get("dropped_frames") or 0)
            out["cloud_sharing"] = bool(raw.get("cloud_sharing", False))
        elif "cloud_sharing" in raw:
            out["cloud_sharing"] = bool(raw.get("cloud_sharing", False))
        for vk in _VOICE_TELEMETRY_KEYS:
            if vk in raw:
                out[vk] = raw[vk]
        return out
    except Exception:
        return fallback


def request_remote_stop(
    *,
    reason: str = "Control Bar Stop",
    path: Path | None = None,
) -> bool:
    """Write a short-lived stop signal consumed by a running Aero Standby voice loop."""
    dst = path or DEFAULT_STOP_SIGNAL_PATH
    payload = {
        "ts": round(time.time(), 3),
        "reason": scrub_secrets(" ".join((reason or "Control Bar Stop").split()).strip())[:80],
        "pid": os.getpid(),
    }
    return _atomic_write_json(dst, payload)


def consume_remote_stop(
    *,
    path: Path | None = None,
    max_age_s: float = 15.0,
    now: float | None = None,
) -> str | None:
    """Atomically consume a fresh remote stop signal; discards stale leftovers silently."""
    src = path or DEFAULT_STOP_SIGNAL_PATH
    if not src.is_file():
        return None
    cur_ts = time.time() if now is None else float(now)
    # Claim via atomic same-directory rename so concurrent consumers cannot double-read.
    claimed = src.with_name(f".{src.name}.{os.getpid()}.{threading.get_ident()}.{secrets.token_hex(4)}.consuming")
    try:
        os.replace(src, claimed)
    except OSError:
        return None
    try:
        raw_txt = claimed.read_text(encoding="utf-8")
    except Exception:
        return None
    finally:
        try:
            claimed.unlink(missing_ok=True)
        except Exception:
            pass
    try:
        raw = json.loads(raw_txt)
        if not isinstance(raw, dict):
            return None
        ts = float(raw.get("ts") or 0.0)
        if ts <= 0 or (cur_ts - ts) > max(1.0, float(max_age_s)):
            return None
        reason = str(raw.get("reason") or "Control Bar Stop").strip()[:80]
        return reason or "Control Bar Stop"
    except Exception:
        return None


def format_resource_pill(snap: ResourceSnapshot) -> tuple[str, str]:
    """Return compact (label, hex_color) pill text tuned for 16 GB RAM / 4 GB VRAM laptops."""
    if snap.ram_total_mb <= 0 and snap.vram_free_mb is None:
        return "RAM n/a", "#64748b"
    parts: list[str] = []
    level = 0  # 0=ok, 1=warn, 2=critical
    if snap.ram_total_mb > 0:
        ram_g = snap.ram_avail_mb / 1024.0
        parts.append(f"RAM {ram_g:.1f}G")
        if snap.ram_avail_mb < 1400:
            level = max(level, 2)
        elif snap.ram_avail_mb < 2200:
            level = max(level, 1)
    if snap.vram_free_mb is not None:
        vram_g = snap.vram_free_mb / 1024.0
        parts.append(f"VRAM {vram_g:.1f}G")
        if snap.vram_free_mb < 500:
            level = max(level, 2)
        elif snap.vram_free_mb < 900:
            level = max(level, 1)
    color = "#ef4444" if level == 2 else ("#f59e0b" if level == 1 else "#22c55e")
    return " · ".join(parts), color


def load_execution_timeline(
    limit: int = 12,
    *,
    path: Path | None = None,
) -> list[dict[str, Any]]:
    """Tail utterances.jsonl into compact newest-first timeline entries."""
    src = path or DEFAULT_UTTERANCE_LOG_PATH
    if not src.is_file():
        return []
    cap = max(1, min(50, int(limit)))
    try:
        # Read at most the tail 128 KB to keep UI polling instant on large logs.
        size = src.stat().st_size
        with src.open("rb") as fh:
            if size > 131_072:
                fh.seek(size - 131_072)
                fh.readline()  # drop partial first line
            lines = fh.read().decode("utf-8", errors="replace").splitlines()
    except Exception:
        return []

    out: list[dict[str, Any]] = []
    for line in reversed(lines):
        if len(out) >= cap:
            break
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        routed = obj.get("routed") if isinstance(obj.get("routed"), list) else []
        label = ""
        if routed and isinstance(routed[0], dict):
            rk = str(routed[0].get("kind") or "").strip()
            rt = str(routed[0].get("target") or "").strip()
            label = f"{rk}({rt[:24]})" if rt else rk
        if not label:
            label = str(obj.get("status") or "unknown")
        metrics = obj.get("metrics") if isinstance(obj.get("metrics"), dict) else {}
        dt_full = str(obj.get("dt") or "")
        hhmmss = dt_full.split(" ")[-1] if " " in dt_full else dt_full
        utt = str(obj.get("utterance") or obj.get("raw_text") or "").strip()
        norm_utt = str(obj.get("normalized_text") or "").strip()
        out.append({
            "dt": hhmmss[:8],
            "text": utt[:80],
            "normalized_text": norm_utt[:80],
            "label": label[:42],
            "ok": bool(obj.get("ok")),
            "status": str(obj.get("status") or ""),
            "message": str(obj.get("message") or "")[:90],
            "stt_ms": metrics.get("stt_ms"),
            "exec_ms": metrics.get("exec_ms"),
            "provider": str(metrics.get("stt_provider") or obj.get("stt_provider") or ""),
        })
    return out


def load_history_and_undo(
    *,
    memory: MemoryStore | None = None,
    undo_path: Path | None = None,
    limit: int = 12,
) -> dict[str, Any]:
    """Return recent episodes (marked non-reversible) plus safe file undo stack summary."""
    from .file_ops import _load_undo

    mem = memory or MemoryStore()
    cap = max(1, min(40, int(limit)))
    raw_eps = mem.recent_episodes(limit=cap)
    episodes = [
        {
            "command": str(cmd)[:80],
            "outcome": str(out)[:90],
            "app": str(app)[:40],
            "reversible": False,
        }
        for cmd, out, app in reversed(raw_eps)
    ]
    undo_stack_raw = _load_undo(undo_path)
    undo_items: list[dict[str, Any]] = []
    for entry in reversed(undo_stack_raw[-6:]):
        if not isinstance(entry, dict):
            continue
        moves = entry.get("moves") if isinstance(entry.get("moves"), list) else []
        created = entry.get("created") if isinstance(entry.get("created"), list) else []
        undo_items.append({
            "op": str(entry.get("op") or "file_op"),
            "ts": float(entry.get("ts") or 0.0),
            "count": len(moves) + len(created),
        })
    return {
        "episodes": episodes,
        "file_undo_stack": undo_items,
        "can_undo_file": bool(undo_items),
    }


def perform_safe_file_undo(
    *,
    dry_run: bool = False,
    undo_path: Path | None = None,
) -> dict[str, Any]:
    """Delegate strictly to file_ops.execute_file_op('undo') (move-back / Recycle Bin only)."""
    from .file_ops import execute_file_op

    return execute_file_op("undo", dry_run=dry_run, undo_path=undo_path)


def decide_inbox_approval(
    approval_id: str,
    decision: str,
    *,
    memory: MemoryStore | None = None,
    executor=None,
) -> dict[str, Any]:
    """Atomically claim and execute (if approved) one pending Approval Inbox item.

    Preserves single-consume semantics and never auto-sends WhatsApp drafts.
    """
    from .playbooks import intent_from_action_dict

    aid = (approval_id or "").strip()
    dec = (decision or "").strip().lower()
    if not aid:
        return {"ok": False, "status": "usage_error", "message": "Missing approval ID."}
    if dec not in {"approved", "denied"}:
        return {"ok": False, "status": "usage_error", "message": f"Invalid decision '{decision}'."}

    mem = memory or MemoryStore()
    ok_c, item, msg = mem.claim_approval(aid, dec)
    if not ok_c or item is None:
        return {"ok": False, "status": "error", "message": msg}
    if dec == "denied":
        return {"ok": True, "status": "denied", "approval_id": aid, "message": f"Denied approval '{aid}'."}

    try:
        action_dict = json.loads(str(item["action_json"]))
    except Exception:
        return {"ok": False, "status": "invalid", "approval_id": aid, "message": f"Corrupt action payload for '{aid}'."}
    it = intent_from_action_dict(action_dict)
    if not isinstance(it, Intent):
        return {"ok": False, "status": "invalid", "approval_id": aid, "message": f"Disallowed action payload for '{aid}'."}

    ex = executor
    if ex is None:
        from aero_core.safety.killswitch import KillSwitch

        from .brain import AeroBrain
        from .executor import WindowsExecutor

        ex = WindowsExecutor(overlay=None, killswitch=KillSwitch(), brain=AeroBrain(), memory=mem)

    res = ex.run_one(it)
    extra = " (Draft kept in WhatsApp — review and send manually.)" if getattr(res, "action_taken", "") == "await_send_confirm" else ""
    return {
        "ok": bool(res.ok),
        "status": "executed" if res.ok else "exec_failed",
        "approval_id": aid,
        "action_taken": str(getattr(res, "action_taken", "") or ""),
        "message": str(getattr(res, "message", "") or ("Executed." if res.ok else "Failed.")) + extra,
    }
