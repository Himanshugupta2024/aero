"""Lightweight floating desktop Control Bar (zero Electron bloat, stdlib tkinter).

P3 Aero Desktop Experience upgrades over the Jiwa-inspired quick bar:
- Live Standby/Mic status badge + RAM/VRAM resource pill
- Red Stop button (triggers local KillSwitch + cross-process stop.signal)
- Inline Approve / Cancel popup for confirm-gated commands & Approval Inbox items
- Collapsible drawer: Execution Timeline | Approval Inbox | Task History & Safe Undo
"""

from __future__ import annotations

import json
import os
import queue
import threading
import time
from pathlib import Path
from typing import Any, Callable

from .desktop_state import (
    decide_inbox_approval,
    format_resource_pill,
    load_execution_timeline,
    load_history_and_undo,
    perform_safe_file_undo,
    read_desktop_state,
    request_remote_stop,
)


def default_bar_state_path() -> Path:
    from .brain import DEFAULT_HOME_DIR

    return DEFAULT_HOME_DIR / "desktop_bar.json"


DEFAULT_BAR_H = 116
DEFAULT_PILL_W = 360
DEFAULT_PILL_H = 40
DEFAULT_LOGO_PATH = Path(__file__).resolve().parent / "assets" / "aero_orb.png"


def load_aero_logo_photo(size: int = 18, *, logo_path: Path | None = None):
    """Load and resize bundled aero_orb.png into a Tk PhotoImage (returns None if unavailable)."""
    p = Path(logo_path) if logo_path is not None else DEFAULT_LOGO_PATH
    if not p.is_file():
        return None
    try:
        from PIL import Image, ImageTk

        with Image.open(p) as raw_img:
            resized = raw_img.convert("RGBA").resize((int(size), int(size)), Image.Resampling.LANCZOS)
            return ImageTk.PhotoImage(resized)
    except Exception:
        return None


def border_color_for_state(
    state_key: str,
    *,
    busy: bool = False,
    confirm: bool = False,
) -> str:
    """Return Glacial Aurora accent border color for the bar's live state."""
    key = str(state_key or "").strip().lower()
    if confirm or key in {"confirm", "confirmation_required", "waiting"}:
        return "#f59e0b"
    if key in {"error", "blocked", "stopped", "failed"}:
        return "#ef4444"
    if key == "listening":
        return "#22c55e"
    if busy or key in {"thinking", "transcribing"}:
        return "#a855f7"
    if key in {"speaking", "acting", "completed"}:
        return "#38bdf8"
    return "#334155"


def should_refresh_file_sig(path: Path, prev_sig: tuple[int, int, int, int] | None) -> tuple[bool, tuple[int, int, int, int]]:
    """Return (changed, sig) for a SQLite file and its optional -wal sidecar (no DB query needed)."""
    try:
        st = path.stat() if path.is_file() else None
        wal = path.with_name(path.name + "-wal")
        wst = wal.stat() if wal.is_file() else None
        sig = (
            st.st_mtime_ns if st else 0,
            st.st_size if st else 0,
            wst.st_mtime_ns if wst else 0,
            wst.st_size if wst else 0,
        )
    except OSError:
        sig = (0, 0, 0, 0)
    return (prev_sig is None or sig != prev_sig), sig


def compute_popup_bounds(
    bar_x: int,
    bar_y: int,
    bar_w: int,
    bar_h: int,
    pop_w: int,
    pop_h: int,
    *,
    vx: int = 0,
    vy: int = 0,
    vw: int = 1280,
    vh: int = 720,
    pad: int = 12,
) -> tuple[int, int]:
    """Place confirm/undo popups near the bar's current anchor, clamped inside the virtual screen."""
    px = int(bar_x) + (int(bar_w) - int(pop_w)) // 2
    above_y = int(bar_y) - int(pop_h) - 10
    below_y = int(bar_y) + int(bar_h) + 10
    py = above_y if above_y >= int(vy) + int(pad) else below_y
    return clamp_position(px, py, int(pop_w), int(pop_h), vx=vx, vy=vy, vw=vw, vh=vh, pad=pad)


def enable_dpi_awareness() -> bool:
    """Enable sharp Per-Monitor v2 DPI scaling on Windows (safe no-op elsewhere)."""
    if os.name != "nt":
        return False
    try:
        import ctypes

        u32 = ctypes.windll.user32
        if hasattr(u32, "SetProcessDpiAwarenessContext"):
            # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
            if u32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
                return True
        if hasattr(u32, "SetProcessDPIAware"):
            return bool(u32.SetProcessDPIAware())
    except Exception:
        pass
    return False


def apply_window_corner_preference(root, *, corner_pref: int = 2) -> bool:
    """Request Windows 11 native rounded corners (DWMWCP_ROUND=2) safely (no-op on Win10/non-NT)."""
    if os.name != "nt":
        return False
    try:
        import ctypes
        from ctypes import wintypes

        root.update_idletasks()
        u32 = ctypes.WinDLL("user32", use_last_error=True)
        u32.GetParent.argtypes = [wintypes.HWND]
        u32.GetParent.restype = wintypes.HWND
        wid = int(root.winfo_id())
        hwnd = int(u32.GetParent(wid) or wid)
        dwmapi = ctypes.WinDLL("dwmapi", use_last_error=True)
        # DWMWA_WINDOW_CORNER_PREFERENCE = 33
        val = ctypes.c_int(int(corner_pref))
        hr = dwmapi.DwmSetWindowAttribute(wintypes.HWND(hwnd), ctypes.c_uint(33), ctypes.byref(val), ctypes.sizeof(val))
        return int(hr) == 0
    except Exception:
        return False


def _bind_hover(widget, *, bg_normal: str, bg_hover: str, fg_normal: str | None = None, fg_hover: str | None = None) -> None:
    def _on_enter(_e=None) -> None:
        try:
            widget.configure(bg=bg_hover, **({"fg": fg_hover} if fg_hover is not None else {}))
        except Exception:
            pass

    def _on_leave(_e=None) -> None:
        try:
            widget.configure(bg=bg_normal, **({"fg": fg_normal} if fg_normal is not None else {}))
        except Exception:
            pass

    widget.bind("<Enter>", _on_enter, add="+")
    widget.bind("<Leave>", _on_leave, add="+")


class QuickBarSession:
    """Persistent router/executor session so multi-turn context survives across bar commands."""

    def __init__(self, *, killswitch=None, memory=None, router=None, executor=None) -> None:
        self.killswitch = killswitch
        self.memory = memory
        self._router = router
        self._executor = executor
        self._pending_clarify: dict[str, Any] | None = None

    def ensure_router(self):
        if self._router is None:
            from .router import IntentRouter

            self._router = IntentRouter(memory=self.memory)
        return self._router

    def ensure_executor(self):
        if self._executor is None:
            r = self.ensure_router()
            self._executor = _make_executor(r, killswitch=self.killswitch)
        return self._executor

    def run(self, cmd: str, *, dry_run: bool = False, use_llm: bool = True) -> dict[str, Any]:
        r = self.ensure_router()
        eff_cmd = " ".join((cmd or "").split()).strip()
        if not eff_cmd:
            return {"ok": False, "message": "Enter a command."}
        if self._pending_clarify is not None:
            cl = self._pending_clarify
            self._pending_clarify = None
            if time.monotonic() <= float(cl.get("expires", 0.0)):
                low_c = eff_cmd.lower().strip(" .!?।")
                if low_c in {"cancel", "stop", "nevermind", "never mind", "nahi", "rehne do"}:
                    return {"ok": True, "message": "Cancelled pending question."}
                from .router import combine_clarification_reply

                eff_cmd = combine_clarification_reply(
                    str(cl.get("original_text") or ""),
                    str(cl.get("slot") or "detail"),
                    eff_cmd,
                    app_index=getattr(r, "app_index", None),
                    resolved_application=str(cl.get("resolved_application") or ""),
                )
        ex = None if dry_run else self.ensure_executor()
        res = execute_bar_command(eff_cmd, router=r, executor=ex, killswitch=self.killswitch, dry_run=dry_run, use_llm=use_llm)
        ask_meta = res.get("pending_clarify")
        if isinstance(ask_meta, dict):
            self._pending_clarify = {**ask_meta, "expires": time.monotonic() + 60.0}
        return res

    def run_confirmed(self, intents: list[Any], *, reply_lang: str = "en") -> dict[str, Any]:
        r = self.ensure_router()
        has_send = any(getattr(it, "kind", "") == "send_message" for it in intents)
        ex = _make_executor(r, killswitch=self.killswitch, confirm_fn=(None if has_send else (lambda _p: True)))
        return execute_confirmed_intents(intents, router=r, executor=ex, killswitch=self.killswitch, reply_lang=reply_lang)


def get_virtual_screen_bounds(fallback_w: int = 1280, fallback_h: int = 720) -> tuple[int, int, int, int]:
    """Return (vx, vy, vw, vh) covering all connected monitors on Windows (reusing overlay helper)."""
    fw = max(320, int(fallback_w or 1280))
    fh = max(240, int(fallback_h or 720))
    if os.name == "nt":
        try:
            from .overlay import get_virtual_screen_bounds as _ov_bounds

            vx, vy, vw, vh = _ov_bounds()
            if vw >= 320 and vh >= 240:
                return vx, vy, vw, vh
        except Exception:
            pass
    return 0, 0, fw, fh


def _apply_exclude_from_capture(root) -> bool:
    """Exclude Aero Control Bar HWND from screenshots/OCR unless AERO_HUD_VISIBLE_IN_CAPTURE=1."""
    if os.name != "nt" or os.environ.get("AERO_HUD_VISIBLE_IN_CAPTURE") == "1":
        return False
    try:
        import ctypes
        from ctypes import wintypes
        import sys

        root.update_idletasks()
        u32 = ctypes.WinDLL("user32", use_last_error=True)
        u32.GetParent.argtypes = [wintypes.HWND]
        u32.GetParent.restype = wintypes.HWND
        wid = int(root.winfo_id())
        hwnd = int(u32.GetParent(wid) or wid)
        from .overlay import _apply_display_affinity, format_affinity_warning

        ok, flag, err = _apply_display_affinity(hwnd)
        warn = format_affinity_warning(ok, flag, err)
        if warn:
            print(f"[quick_bar] {warn} hwnd={hwnd}", file=sys.stderr, flush=True)
        return ok
    except Exception:
        return False


def clamp_position(
    x: int,
    y: int,
    w: int,
    h: int,
    *,
    vx: int = 0,
    vy: int = 0,
    vw: int = 1280,
    vh: int = 720,
    pad: int = 8,
) -> tuple[int, int]:
    """Clamp window top-left (x, y) safely inside the virtual screen rectangle."""
    min_x = int(vx) + int(pad)
    min_y = int(vy) + int(pad)
    max_x = max(min_x, int(vx) + int(vw) - int(w) - int(pad))
    max_y = max(min_y, int(vy) + int(vh) - int(h) - int(pad))
    cx = min(max(int(x), min_x), max_x)
    cy = min(max(int(y), min_y), max_y)
    return cx, cy


def compute_anchored_bounds(
    anchor_x: int,
    anchor_y: int,
    w: int,
    h: int,
    *,
    vx: int = 0,
    vy: int = 0,
    vw: int = 1280,
    vh: int = 720,
    prev_h: int = 86,
    grow_up: bool | None = None,
    pad: int = 8,
    min_h: int = 64,
) -> tuple[int, int, int, int]:
    """Resize/expand the bar relative to its current dragged anchor without jumping to bottom-center."""
    clamped_w = min(max(260, int(w)), max(260, int(vw) - 24))
    clamped_h = min(max(int(min_h), int(h)), max(int(min_h), int(vh) - 24))
    mid_y = int(vy) + int(vh) // 2
    keep_bottom = (int(anchor_y) >= mid_y) if grow_up is None else bool(grow_up)
    if keep_bottom and clamped_h != int(prev_h):
        # Keep the bottom edge steady when anchored near the lower half of the screen.
        target_y = int(anchor_y) + int(prev_h) - clamped_h
    else:
        target_y = int(anchor_y)
    cx, cy = clamp_position(int(anchor_x), target_y, clamped_w, clamped_h, vx=vx, vy=vy, vw=vw, vh=vh, pad=pad)
    return cx, cy, clamped_w, clamped_h


def _format_geometry(w: int, h: int, x: int, y: int) -> str:
    # Signed formatting avoids invalid Tk strings like '580x86+-120+40' on left monitors.
    return f"{int(w)}x{int(h)}{int(x):+d}{int(y):+d}"


def load_bar_position(path: Path | None = None) -> tuple[int, int] | None:
    p = Path(path) if path is not None else default_bar_state_path()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("x"), (int, float)) and isinstance(data.get("y"), (int, float)):
            return int(data["x"]), int(data["y"])
    except Exception:
        pass
    return None


def save_bar_position(x: int, y: int, path: Path | None = None) -> bool:
    p = Path(path) if path is not None else default_bar_state_path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps({"x": int(x), "y": int(y)}, indent=2), encoding="utf-8")
        os.replace(tmp, p)
        return True
    except Exception:
        return False


def compute_bar_bounds(
    screen_w: int,
    screen_h: int,
    *,
    bar_w: int = 580,
    bar_h: int = 86,
    bottom_margin: int = 72,
) -> tuple[int, int, int, int]:
    """Compute bottom-center compact floating bar geometry clamped inside screen dimensions."""
    sw = max(320, int(screen_w or 1280))
    sh = max(240, int(screen_h or 720))
    w = min(max(300, int(bar_w)), sw - 24)
    h = min(max(64, int(bar_h)), sh - 24)
    x = max(12, (sw - w) // 2)
    y = max(12, sh - h - max(16, int(bottom_margin)))
    return x, y, w, h


def compute_expanded_bounds(
    screen_w: int,
    screen_h: int,
    *,
    bar_w: int = 640,
    bar_h: int = 340,
    bottom_margin: int = 56,
) -> tuple[int, int, int, int]:
    """Compute bottom-center expanded drawer geometry clamped inside laptop screens."""
    sw = max(360, int(screen_w or 1280))
    sh = max(300, int(screen_h or 720))
    w = min(max(420, int(bar_w)), sw - 24)
    h = min(max(220, int(bar_h)), sh - 40)
    x = max(12, (sw - w) // 2)
    y = max(16, sh - h - max(16, int(bottom_margin)))
    return x, y, w, h


def _make_executor(router, killswitch=None, *, confirm_fn=None):
    from aero_core.safety.killswitch import KillSwitch

    from .executor import WindowsExecutor

    ks = killswitch if killswitch is not None else KillSwitch()
    return WindowsExecutor(
        overlay=None,
        killswitch=ks,
        brain=getattr(router, "brain", None),
        memory=getattr(router, "memory", None),
        confirm_fn=confirm_fn,
    )


def execute_confirmed_intents(
    intents: list[Any],
    *,
    router=None,
    executor=None,
    killswitch=None,
    reply_lang: str = "en",
) -> dict[str, Any]:
    """Execute intents only after explicit user confirmation in the inline popup.

    Honors KillSwitch.stopped and keeps WhatsApp send_message draft-only.
    """
    if not intents:
        return {"ok": False, "message": "Nothing to execute."}
    ks = killswitch if killswitch is not None else getattr(executor, "killswitch", None)
    if ks is not None and ks.stopped:
        return {"ok": False, "stopped": True, "message": f"Stopped ({ks.reason or 'user cancelled'})."}

    has_send = any(getattr(it, "kind", "") == "send_message" for it in intents)
    ex = executor
    if ex is None:
        # Never bypass WhatsApp send confirmation; approve only the explicitly confirmed non-send step(s).
        ex = _make_executor(router, killswitch=ks, confirm_fn=(None if has_send else (lambda _p: True)))

    results = ex.run_all(intents, reply_lang=reply_lang)
    if not results:
        return {"ok": False, "message": "No action executed."}
    last = results[-1]
    all_ok = all(r.ok for r in results)
    extra = " (Draft kept — review and send manually.)" if getattr(last, "action_taken", "") == "await_send_confirm" else ""
    out: dict[str, Any] = {
        "ok": all_ok,
        "action_taken": str(getattr(last, "action_taken", "") or ""),
        "message": str(last.message) + extra,
    }
    if getattr(last, "data", None):
        out["data"] = last.data
    return out


def execute_bar_command(
    text: str,
    *,
    router=None,
    executor=None,
    killswitch=None,
    dry_run: bool = False,
    use_llm: bool = True,
    allow_confirm: bool = False,
) -> dict[str, Any]:
    """Route and optionally execute one command entered into the floating bar."""
    raw = " ".join((text or "").split()).strip()
    if not raw:
        return {"ok": False, "message": "Enter a command."}
    if router is None:
        from .router import IntentRouter

        router = IntentRouter()
    intents = router.route_with_llm(raw) if use_llm else router.route(raw)
    if not intents:
        return {"ok": False, "message": f"Didn't understand '{raw}'."}
    # Surface clarify metadata cleanly instead of executing ask_user or reporting an opaque failure.
    from .router_clarify import split_executable_and_clarify

    exec_its, ask_it, _rej = split_executable_and_clarify(intents)
    if ask_it is not None and not exec_its:
        return {
            "ok": True,
            "clarify_required": True,
            "pending_clarify": {
                "slot": str(ask_it.args.get("slot") or "detail"),
                "original_text": str(ask_it.args.get("original_text") or raw),
                "resolved_application": str(ask_it.args.get("resolved_application") or ""),
                "resolved_target": str(ask_it.args.get("resolved_target") or ""),
                "question": ask_it.target,
            },
            "reply_lang": getattr(router, "last_reply_lang", "en"),
            "message": ask_it.target,
        }
    plan = ", ".join(it.describe() for it in intents)
    if dry_run:
        return {"ok": True, "dry_run": True, "plan": plan, "message": f"Plan: {plan}"}
    reply_lang = getattr(router, "last_reply_lang", "en")
    if any(it.confirm for it in intents) and not allow_confirm:
        return {
            "ok": False,
            "confirm_required": True,
            "plan": plan,
            "pending_intents": intents,
            "reply_lang": reply_lang,
            "message": f"Confirm '{raw}' in terminal ('aero run \"{raw}\"').",
        }
    if allow_confirm and any(it.confirm for it in intents):
        return execute_confirmed_intents(intents, router=router, executor=executor, killswitch=killswitch, reply_lang=reply_lang)
    ex = executor if executor is not None else _make_executor(router, killswitch=killswitch)
    results = ex.run_all(intents, reply_lang=reply_lang)
    if not results:
        return {"ok": False, "message": "No action executed."}
    last = results[-1]
    all_ok = all(r.ok for r in results)
    out: dict[str, Any] = {
        "ok": all_ok,
        "plan": plan,
        "action_taken": str(getattr(last, "action_taken", "") or ""),
        "message": last.message,
        "reply_lang": reply_lang,
    }
    if getattr(last, "data", None):
        out["data"] = last.data
    return out


def run_quick_bar(
    *,
    dry_run: bool = False,
    use_llm: bool = True,
    on_submit: Callable[[str], dict[str, Any]] | None = None,
) -> int:
    """Launch the compact dark always-on-top Aero Control Bar (Enter runs, Esc closes)."""
    import tkinter as tk

    from aero_core.safety.killswitch import KillSwitch

    from .memory import MemoryStore
    from .resources import get_resource_snapshot

    enable_dpi_awareness()

    BG = "#0b1220"
    PANEL = "#0f172a"
    ENTRY_BG = "#162033"
    BTN_HOVER = "#26354f"
    BORDER_IDLE = "#334155"
    FG = "#f8fafc"
    MUTED = "#94a3b8"
    CYAN = "#38bdf8"
    GREEN = "#22c55e"
    VIOLET = "#a855f7"
    AMBER = "#f59e0b"
    RED = "#ef4444"
    PLACEHOLDER = "Ask Aero — e.g. open Brave, snap left, read screen…"

    root = tk.Tk()
    root.title("Aero Control Bar")
    root.overrideredirect(True)
    root.attributes("-topmost", True)
    try:
        root.attributes("-alpha", 0.96)
    except Exception:
        pass
    root.configure(bg=BG, highlightthickness=1, highlightbackground=BORDER_IDLE)

    sw = root.winfo_screenwidth()
    sh = root.winfo_screenheight()
    vx, vy, vw, vh = get_virtual_screen_bounds(sw, sh)
    def_x, def_y, cw, ch = compute_bar_bounds(sw, sh, bar_h=DEFAULT_BAR_H)
    saved_pos = load_bar_position()
    if saved_pos is not None:
        cx, cy = clamp_position(saved_pos[0], saved_pos[1], cw, ch, vx=vx, vy=vy, vw=vw, vh=vh)
    else:
        cx, cy = def_x, def_y
    root.geometry(_format_geometry(cw, ch, cx, cy))
    _apply_exclude_from_capture(root)
    apply_window_corner_preference(root, corner_pref=2)

    ks = KillSwitch()
    mem = MemoryStore()
    session = QuickBarSession(killswitch=ks, memory=mem)
    ui_q: queue.SimpleQueue[Callable[[], None]] = queue.SimpleQueue()
    state: dict[str, Any] = {
        "busy": False,
        "expanded": False,
        "minimized": False,
        "dry_run": bool(dry_run),
        "tab": "timeline",
        "alive": True,
        "res_busy": False,
        "hist": [],
        "hist_idx": -1,
        "after_ids": [],
        "pos": (cx, cy),
        "drag": None,
        "cur_h": ch,
        "grow_up": False,
        "last_summary": "",
        "last_full_text": "",
        "last_lang": "hinglish",
        "speaker": None,
        "egress_shown": False,
        "placeholder_on": True,
        "db_sig": None,
        "inbox_count": 0,
        "drawer_sig": None,
        "last_state_key": "idle",
        "confirm_active": False,
    }

    def _schedule(ms: int, fn: Callable[[], None]) -> None:
        if not state["alive"]:
            return
        try:
            aid = root.after(ms, fn)
            state["after_ids"].append(aid)
            if len(state["after_ids"]) > 32:
                state["after_ids"] = state["after_ids"][-16:]
        except Exception:
            pass

    def _reset_ks() -> None:
        ks.reset()

    def _dispatch_default(cmd: str) -> dict[str, Any]:
        return session.run(cmd, dry_run=bool(state["dry_run"]), use_llm=use_llm)

    dispatch = on_submit or _dispatch_default

    CRIMSON = "#e11d48"

    def _update_accent(state_key: str | None = None) -> None:
        if state_key is not None:
            state["last_state_key"] = state_key
        col = border_color_for_state(
            str(state["last_state_key"]),
            busy=bool(state["busy"]),
            confirm=bool(state["confirm_active"]),
        )
        try:
            root.configure(highlightbackground=col)
            accent_bar.configure(bg=CYAN if col == BORDER_IDLE else col)
        except Exception:
            pass

    accent_bar = tk.Frame(root, bg=CYAN, height=2)
    accent_bar.pack(fill="x")

    # ---- Row 1: Compact Draggable Control Header ----
    top = tk.Frame(root, bg=BG, cursor="fleur")
    top.pack(fill="x", padx=10, pady=(5, 0))

    grip = tk.Label(top, text="⋮⋮", bg=BG, fg=MUTED, font=("Segoe UI", 9, "bold"), cursor="fleur")
    grip.pack(side="left", padx=(0, 4))

    logo_img = load_aero_logo_photo(18)
    logo_win_img = load_aero_logo_photo(32)
    state["logo_img"] = logo_img
    state["logo_win_img"] = logo_win_img
    if logo_win_img is not None:
        try:
            root.iconphoto(False, logo_win_img)
        except Exception:
            pass
    if logo_img is not None:
        logo_lbl = tk.Label(top, image=logo_img, bg=BG, bd=0, cursor="fleur")
    else:
        logo_lbl = tk.Label(top, text="A", bg="#0ea5e9", fg="#050911", font=("Segoe UI", 8, "bold"), padx=4, pady=0, cursor="fleur")
    logo_lbl.pack(side="left", padx=(0, 5))

    close_btn = tk.Button(
        top,
        text="×",
        bg=ENTRY_BG,
        fg=MUTED,
        activebackground=RED,
        activeforeground="#ffffff",
        relief="flat",
        bd=0,
        padx=5,
        pady=0,
        font=("Segoe UI", 9, "bold"),
        cursor="hand2",
    )
    close_btn.pack(side="right", padx=(3, 0))
    _bind_hover(close_btn, bg_normal=ENTRY_BG, bg_hover="#7f1d1d", fg_normal=MUTED, fg_hover="#ffffff")

    min_btn = tk.Button(
        top,
        text="−",
        bg=ENTRY_BG,
        fg=FG,
        activebackground=BTN_HOVER,
        activeforeground=FG,
        relief="flat",
        bd=0,
        padx=5,
        pady=0,
        font=("Segoe UI", 9, "bold"),
        cursor="hand2",
    )
    min_btn.pack(side="right", padx=(3, 0))
    _bind_hover(min_btn, bg_normal=ENTRY_BG, bg_hover=BTN_HOVER)

    toggle_btn = tk.Button(
        top,
        text="▾",
        bg=ENTRY_BG,
        fg=FG,
        activebackground=BTN_HOVER,
        activeforeground=FG,
        relief="flat",
        bd=0,
        padx=6,
        pady=0,
        font=("Segoe UI", 8, "bold"),
        cursor="hand2",
    )
    toggle_btn.pack(side="right", padx=(3, 0))
    _bind_hover(toggle_btn, bg_normal=ENTRY_BG, bg_hover=BTN_HOVER)

    stop_btn = tk.Button(
        top,
        text="Stop",
        bg="#7f1d1d",
        fg="#fecaca",
        activebackground=RED,
        activeforeground="#ffffff",
        relief="flat",
        bd=0,
        padx=7,
        pady=0,
        font=("Segoe UI", 8, "bold"),
        cursor="hand2",
    )
    stop_btn.pack(side="right", padx=(3, 0))
    _bind_hover(stop_btn, bg_normal="#7f1d1d", bg_hover=RED, fg_normal="#fecaca", fg_hover="#ffffff")

    voice_btn = tk.Button(
        top,
        text="Voice",
        bg=ENTRY_BG,
        fg=CYAN,
        activebackground=BTN_HOVER,
        activeforeground=FG,
        relief="flat",
        bd=0,
        padx=6,
        pady=0,
        font=("Segoe UI", 8, "bold"),
        cursor="hand2",
    )
    voice_btn.pack(side="right", padx=(3, 0))
    _bind_hover(voice_btn, bg_normal=ENTRY_BG, bg_hover=BTN_HOVER)

    dry_btn = tk.Button(
        top,
        text="DRY" if state["dry_run"] else "LIVE",
        bg="#78350f" if state["dry_run"] else ENTRY_BG,
        fg="#fde68a" if state["dry_run"] else MUTED,
        activebackground=BTN_HOVER,
        activeforeground=FG,
        relief="flat",
        bd=0,
        padx=5,
        pady=0,
        font=("Segoe UI", 7, "bold"),
        cursor="hand2",
    )
    dry_btn.pack(side="right", padx=(3, 0))

    approvals_btn = tk.Button(
        top,
        text="Inbox 0",
        bg=ENTRY_BG,
        fg=MUTED,
        activebackground=BTN_HOVER,
        activeforeground=FG,
        relief="flat",
        bd=0,
        padx=6,
        pady=0,
        font=("Segoe UI", 8),
        cursor="hand2",
    )
    approvals_btn.pack(side="right")

    egress_lbl = tk.Label(
        top,
        text="",
        bg=CRIMSON,
        fg="#fff1f2",
        font=("Segoe UI", 8, "bold"),
        padx=5,
        pady=0,
        cursor="fleur",
    )

    state_dot = tk.Label(top, text="●", bg=BG, fg="#64748b", font=("Segoe UI", 9), cursor="fleur")
    state_dot.pack(side="left")

    state_lbl = tk.Label(
        top,
        text="Standby OFF" + (" [DRY]" if state["dry_run"] else ""),
        bg=BG,
        fg=MUTED,
        font=("Segoe UI", 8, "bold"),
        anchor="w",
        cursor="fleur",
    )
    state_lbl.pack(side="left", padx=(3, 6))

    # ---- Row 2: Command Entry with Placeholder ----
    entry = tk.Entry(
        root,
        bg=ENTRY_BG,
        fg=MUTED,
        insertbackground=CYAN,
        highlightthickness=1,
        highlightbackground="#223049",
        highlightcolor=CYAN,
        relief="flat",
        font=("Segoe UI", 11),
    )
    entry.insert(0, PLACEHOLDER)
    entry.pack(fill="x", padx=12, pady=(4, 2), ipady=2)

    def _clear_placeholder(_event=None) -> None:
        if state["placeholder_on"]:
            entry.delete(0, tk.END)
            entry.configure(fg=FG)
            state["placeholder_on"] = False

    def _restore_placeholder(_event=None) -> None:
        if not entry.get().strip() and not state["placeholder_on"]:
            entry.delete(0, tk.END)
            entry.insert(0, PLACEHOLDER)
            entry.configure(fg=MUTED)
            state["placeholder_on"] = True

    entry.bind("<FocusIn>", _clear_placeholder, add="+")
    entry.bind("<FocusOut>", _restore_placeholder, add="+")
    entry.bind("<<Paste>>", _clear_placeholder, add="+")
    entry.bind("<KeyPress>", lambda e: _clear_placeholder() if (state["placeholder_on"] and e.char and ord(e.char) >= 32) else None, add="+")

    # ---- Row 3: Wrapped Status Summary + Resource Pill + Quick View/Speak Actions ----
    status_row = tk.Frame(root, bg=BG)
    status_row.pack(fill="x", padx=12, pady=(1, 5))

    def _speak_summary() -> None:
        txt = str(state.get("last_summary") or status_var.get() or "").strip()
        if not txt:
            return
        lang = str(state.get("last_lang") or "hinglish")

        def _say_bg() -> None:
            try:
                spk = state.get("speaker")
                if spk is None:
                    from .speaker import VoiceSpeaker

                    spk = VoiceSpeaker(enabled=True)
                    spk.start()
                    state["speaker"] = spk
                spk.say_sync(txt, clean=True, lang=lang)
            except Exception:
                pass

        threading.Thread(target=_say_bg, name="aero-bar-tts", daemon=True).start()

    # Pack right-side action buttons FIRST so Tkinter reserves their width before wrapping status text.
    speak_btn = tk.Button(
        status_row,
        text="Speak",
        command=_speak_summary,
        bg=ENTRY_BG,
        fg=FG,
        relief="flat",
        bd=0,
        padx=6,
        pady=1,
        font=("Segoe UI", 7, "bold"),
        cursor="hand2",
    )
    speak_btn.pack(side="right", padx=(4, 0))

    view_full_btn = tk.Button(
        status_row,
        text="View Full",
        command=lambda: _set_tab("response"),
        bg=ENTRY_BG,
        fg=CYAN,
        relief="flat",
        bd=0,
        padx=6,
        pady=1,
        font=("Segoe UI", 7, "bold"),
        cursor="hand2",
    )
    view_full_btn.pack(side="right", padx=(6, 0))

    res_lbl = tk.Label(status_row, text="RAM …", bg=BG, fg=MUTED, font=("Segoe UI", 7), cursor="fleur")
    res_lbl.pack(side="right", padx=(6, 0))

    status_var = tk.StringVar(value="Enter = run · Drag ⋮⋮ · Ctrl+M = pill · Shift+Esc = close")
    status_lbl = tk.Label(
        status_row,
        textvariable=status_var,
        bg=BG,
        fg=CYAN,
        font=("Segoe UI", 8),
        anchor="w",
        justify="left",
        wraplength=max(200, cw - 240),
    )
    status_lbl.pack(side="left", fill="x", expand=True)

    def _sync_status_wrap(event=None) -> None:
        try:
            avail = int(event.width) if event is not None else int(status_row.winfo_width())
            btn_w = int(speak_btn.winfo_reqwidth()) + int(view_full_btn.winfo_reqwidth()) + int(res_lbl.winfo_reqwidth()) + 24
            if avail > 60:
                status_lbl.configure(wraplength=max(140, avail - btn_w))
        except Exception:
            pass

    status_row.bind("<Configure>", _sync_status_wrap)

    def _set_status(msg: str, color: str = CYAN) -> None:
        # Show readable summary preview on the compact bar while keeping FULL text intact in Response tab.
        clean = " ".join((msg or "").split())
        status_var.set((clean[:150] + "…") if len(clean) > 150 else clean)
        status_lbl.configure(fg=color)

    # ---- Collapsible Drawer (Hidden Until Expanded) ----
    drawer = tk.Frame(root, bg=PANEL, highlightthickness=1, highlightbackground="#1e293b")
    tab_bar = tk.Frame(drawer, bg=PANEL)
    tab_bar.pack(fill="x", padx=8, pady=(6, 4))
    content = tk.Frame(drawer, bg=PANEL)
    content.pack(fill="both", expand=True, padx=8, pady=(0, 8))

    tab_btns: dict[str, tk.Button] = {}

    def _style_tabs() -> None:
        for k, btn in tab_btns.items():
            active = state["tab"] == k
            btn.configure(bg=CYAN if active else ENTRY_BG, fg=BG if active else FG)

    def _clear_content() -> None:
        for w in content.winfo_children():
            w.destroy()

    def _open_confirm_popup(title: str, detail: str, on_approve: Callable[[], None], *, warning: str = "") -> None:
        dlg = tk.Toplevel(root)
        dlg.title(title)
        dlg.attributes("-topmost", True)
        dlg.configure(bg=BG, highlightthickness=1, highlightbackground=AMBER)
        dlg.resizable(False, False)
        dw, dh = 430, 175 if warning else 150
        nvx, nvy, nvw, nvh = get_virtual_screen_bounds(sw, sh)
        ax, ay = state["pos"]
        bar_w_cur = max(300, int(root.winfo_width() or cw))
        dx, dy = compute_popup_bounds(ax, ay, bar_w_cur, int(state["cur_h"]), dw, dh, vx=nvx, vy=nvy, vw=nvw, vh=nvh)
        dlg.geometry(_format_geometry(dw, dh, dx, dy))
        dlg.grab_set()
        state["confirm_active"] = True
        _update_accent()

        tk.Label(dlg, text=title, bg=BG, fg=AMBER, font=("Segoe UI", 10, "bold"), anchor="w").pack(fill="x", padx=14, pady=(12, 4))
        tk.Label(dlg, text=detail[:240], bg=BG, fg=FG, font=("Segoe UI", 9), justify="left", wraplength=400, anchor="w").pack(fill="x", padx=14)
        if warning:
            tk.Label(dlg, text=warning[:140], bg=BG, fg=RED, font=("Segoe UI", 8), justify="left", wraplength=400, anchor="w").pack(fill="x", padx=14, pady=(4, 0))

        btn_row = tk.Frame(dlg, bg=BG)
        btn_row.pack(fill="x", padx=14, pady=(14, 12))

        def _finish_dlg() -> None:
            state["confirm_active"] = False
            _update_accent()
            try:
                dlg.destroy()
            except Exception:
                pass

        def _cancel(_e=None) -> None:
            _finish_dlg()
            _set_status("Cancelled.", MUTED)

        def _approve() -> None:
            _finish_dlg()
            on_approve()

        tk.Button(btn_row, text="Cancel (Esc)", command=_cancel, bg=ENTRY_BG, fg=FG, relief="flat", padx=12, pady=4, cursor="hand2").pack(side="right", padx=(6, 0))
        tk.Button(btn_row, text="Approve & Run", command=_approve, bg="#166534", fg="#dcfce7", relief="flat", padx=12, pady=4, font=("Segoe UI", 9, "bold"), cursor="hand2").pack(side="right")
        dlg.bind("<Escape>", _cancel)
        dlg.protocol("WM_DELETE_WINDOW", _cancel)
        dlg.focus_force()

    def _run_bg(fn: Callable[[], dict[str, Any]], *, clear_entry: bool = False, refresh_after: bool = True) -> None:
        if state["busy"]:
            return
        state["busy"] = True
        _update_accent()
        _reset_ks()
        _set_status("Working…", VIOLET)

        def _worker() -> None:
            try:
                res = fn()
            except Exception as exc:
                res = {"ok": False, "message": str(exc)}

            def _done() -> None:
                if not state["alive"]:
                    return
                state["busy"] = False
                if res.get("confirm_required") and res.get("pending_intents"):
                    _set_status("Approval required — review popup.", AMBER)
                    intents_p = list(res["pending_intents"])
                    plan_txt = str(res.get("plan") or "")
                    rl = str(res.get("reply_lang") or "en")
                    _open_confirm_popup(
                        "Confirm Aero Action",
                        f"Plan: {plan_txt}",
                        lambda: _run_bg(
                            lambda: session.run_confirmed(intents_p, reply_lang=rl),
                            clear_entry=True,
                        ),
                        warning="High-impact or confirmed action. WhatsApp messages remain draft-only.",
                    )
                    return
                ok = bool(res.get("ok"))
                msg_str = str(res.get("message") or ("Done." if ok else "Failed."))
                data = res.get("data") if isinstance(res.get("data"), dict) else {}
                full_txt = str(data.get("full_text") or msg_str)
                summary_txt = str(data.get("summary") or msg_str)
                state["last_summary"] = summary_txt
                state["last_full_text"] = full_txt
                if res.get("reply_lang"):
                    state["last_lang"] = str(res["reply_lang"])
                _set_status(summary_txt, GREEN if ok else RED)
                _update_accent("completed" if ok else "error")
                if ok and clear_entry:
                    entry.delete(0, tk.END)
                    if root.focus_get() != entry:
                        _restore_placeholder()
                # Auto-expand scrollable Response tab for full structured reports or long outputs (no silent truncation).
                if data.get("full_text") or len(full_txt) > 150 or "\n" in full_txt:
                    state["tab"] = "response"
                    state["drawer_sig"] = None
                    if state["minimized"]:
                        _toggle_minimize(force=False)
                    if not state["expanded"]:
                        _toggle_drawer(force=True)
                    else:
                        _render_drawer(force=True)
                elif refresh_after and state["expanded"]:
                    _render_drawer(force=True)
                _refresh_inbox_badge(force=True)

            ui_q.put(_done)

        threading.Thread(target=_worker, name="aero-bar-worker", daemon=True).start()

    def _make_scrollable_frame() -> tk.Frame:
        wrap = tk.Frame(content, bg=PANEL)
        wrap.pack(fill="both", expand=True)
        canvas = tk.Canvas(wrap, bg=PANEL, highlightthickness=0, bd=0)
        sb = tk.Scrollbar(wrap, command=canvas.yview)
        inner = tk.Frame(canvas, bg=PANEL)
        inner.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
        win_id = canvas.create_window((0, 0), window=inner, anchor="nw")
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(win_id, width=e.width))
        canvas.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)

        def _on_wheel(ev) -> None:
            delta = int(-1 * (ev.delta / 120)) if getattr(ev, "delta", 0) else 0
            if delta:
                canvas.yview_scroll(delta, "units")

        canvas.bind("<MouseWheel>", _on_wheel)
        inner.bind("<MouseWheel>", _on_wheel)
        return inner

    def _render_timeline(rows: list[dict[str, Any]] | None = None) -> None:
        if rows is None:
            rows = load_execution_timeline(limit=18)
        if not rows:
            tk.Label(content, text="No recent voice/command events yet.", bg=PANEL, fg=MUTED, font=("Segoe UI", 9)).pack(anchor="w", pady=12)
            return
        inner = _make_scrollable_frame()
        for row in rows:
            line = tk.Frame(inner, bg=PANEL)
            line.pack(fill="x", pady=1)
            dot_col = GREEN if row["ok"] else RED
            tk.Label(line, text="●", bg=PANEL, fg=dot_col, font=("Segoe UI", 8)).pack(side="left")
            tk.Label(line, text=row["dt"] or "--:--:--", bg=PANEL, fg=MUTED, font=("Consolas", 8), width=8).pack(side="left", padx=(2, 4))
            lat_parts = []
            if row["stt_ms"] is not None:
                lat_parts.append(f"stt {row['stt_ms']}ms")
            if row["exec_ms"] is not None:
                lat_parts.append(f"exec {row['exec_ms']}ms")
            lat_txt = f"  [{' · '.join(lat_parts)}]" if lat_parts else ""
            raw_t = str(row.get("text") or "")
            norm_t = str(row.get("normalized_text") or "")
            norm_hint = f" ({norm_t[:22]})" if (norm_t and norm_t.lower() != raw_t.lower() and any(ord(c) > 127 for c in raw_t)) else ""
            summary = f"{raw_t[:30]}{norm_hint} → {row['label'][:24]}{lat_txt}"
            tk.Label(line, text=summary, bg=PANEL, fg=FG, font=("Segoe UI", 8), anchor="w").pack(side="left", fill="x", expand=True)

    def _render_approvals(rows: list[dict[str, Any]] | None = None) -> None:
        if rows is None:
            rows = mem.list_approvals(status="pending", limit=8)
        if not rows:
            tk.Label(content, text="Approval Inbox is empty.", bg=PANEL, fg=MUTED, font=("Segoe UI", 9)).pack(anchor="w", pady=12)
            return
        inner = _make_scrollable_frame()
        for item in rows:
            aid = str(item["id"])
            box = tk.Frame(inner, bg=ENTRY_BG)
            box.pack(fill="x", pady=2)
            tk.Label(
                box,
                text=f"[{aid}] {str(item['summary'])[:52]}",
                bg=ENTRY_BG,
                fg=FG,
                font=("Segoe UI", 8),
                anchor="w",
            ).pack(side="left", fill="x", expand=True, padx=6, pady=4)
            tk.Button(
                box,
                text="Deny",
                command=lambda a=aid: _run_bg(lambda: decide_inbox_approval(a, "denied", memory=mem)),
                bg="#7f1d1d",
                fg="#fecaca",
                relief="flat",
                padx=7,
                pady=2,
                font=("Segoe UI", 8),
                cursor="hand2",
            ).pack(side="right", padx=(2, 4), pady=3)
            tk.Button(
                box,
                text="Approve",
                command=lambda a=aid: _run_bg(lambda: decide_inbox_approval(a, "approved", memory=mem)),
                bg="#166534",
                fg="#dcfce7",
                relief="flat",
                padx=7,
                pady=2,
                font=("Segoe UI", 8, "bold"),
                cursor="hand2",
            ).pack(side="right", padx=(4, 2), pady=3)

    def _render_history(data: dict[str, Any] | None = None) -> None:
        if data is None:
            data = load_history_and_undo(memory=mem, limit=14)
        top_undo = data["file_undo_stack"][0] if data["file_undo_stack"] else None
        bar = tk.Frame(content, bg=ENTRY_BG)
        bar.pack(fill="x", pady=(0, 6))
        if top_undo:
            u_txt = f"Last reversible file op: {top_undo['op']} ({top_undo['count']} item(s))"
            tk.Label(bar, text=u_txt, bg=ENTRY_BG, fg=FG, font=("Segoe UI", 8), anchor="w").pack(side="left", padx=6, pady=4)

            def _confirm_undo() -> None:
                prev = perform_safe_file_undo(dry_run=True)
                _open_confirm_popup(
                    "Undo Last File Op",
                    str(prev.get("message") or "Undo last file operation?"),
                    lambda: _run_bg(lambda: perform_safe_file_undo(dry_run=False)),
                )

            tk.Button(
                bar,
                text="Undo Last File Op",
                command=_confirm_undo,
                bg="#1d4ed8",
                fg="#dbeafe",
                relief="flat",
                padx=8,
                pady=2,
                font=("Segoe UI", 8, "bold"),
                cursor="hand2",
            ).pack(side="right", padx=6, pady=3)
        else:
            tk.Label(bar, text="No reversible file ops recorded (app/web actions are not undoable).", bg=ENTRY_BG, fg=MUTED, font=("Segoe UI", 8), anchor="w").pack(side="left", padx=6, pady=4)

        eps = data["episodes"]
        if not eps:
            tk.Label(content, text="No recent episodes.", bg=PANEL, fg=MUTED, font=("Segoe UI", 8)).pack(anchor="w", pady=4)
            return
        inner = _make_scrollable_frame()
        for ep in eps:
            line = tk.Frame(inner, bg=PANEL)
            line.pack(fill="x", pady=1)
            txt = f"{ep['command'][:42]}  →  {ep['outcome'][:38]}  [not reversible]"
            tk.Label(line, text=txt, bg=PANEL, fg=MUTED, font=("Segoe UI", 8), anchor="w").pack(side="left", fill="x", expand=True)

    def _render_response() -> None:
        full_txt = str(state.get("last_full_text") or "").strip()
        toolbar = tk.Frame(content, bg=PANEL)
        toolbar.pack(fill="x", pady=(0, 4))
        info = f"{len(full_txt)} chars (full, untruncated)" if full_txt else "No command response yet."
        tk.Label(toolbar, text=info, bg=PANEL, fg=MUTED, font=("Segoe UI", 8), anchor="w").pack(side="left")

        def _copy_full() -> None:
            if not full_txt:
                return
            try:
                root.clipboard_clear()
                root.clipboard_append(full_txt)
                _set_status(f"Copied full output ({len(full_txt)} chars).", GREEN)
            except Exception:
                pass

        tk.Button(
            toolbar,
            text="Copy Full",
            command=_copy_full,
            bg=ENTRY_BG,
            fg=FG,
            relief="flat",
            padx=8,
            pady=2,
            font=("Segoe UI", 8),
            cursor="hand2",
        ).pack(side="right", padx=(4, 0))
        tk.Button(
            toolbar,
            text="Read Aloud",
            command=_speak_summary,
            bg="#1d4ed8",
            fg="#dbeafe",
            relief="flat",
            padx=8,
            pady=2,
            font=("Segoe UI", 8, "bold"),
            cursor="hand2",
        ).pack(side="right")

        box = tk.Frame(content, bg=ENTRY_BG)
        box.pack(fill="both", expand=True)
        sb = tk.Scrollbar(box)
        sb.pack(side="right", fill="y")
        txt_w = tk.Text(
            box,
            bg=ENTRY_BG,
            fg=FG,
            insertbackground=CYAN,
            relief="flat",
            wrap="word",
            font=("Consolas", 9),
            yscrollcommand=sb.set,
            padx=8,
            pady=6,
        )
        txt_w.pack(side="left", fill="both", expand=True)
        sb.configure(command=txt_w.yview)
        txt_w.insert("1.0", full_txt or "Run any command or ask about Antigravity IDE to inspect the full output here.")
        txt_w.configure(state="disabled")

    def _render_drawer(*, force: bool = False) -> None:
        if not state["expanded"] or not state["alive"]:
            return
        tab = str(state["tab"])
        _style_tabs()
        if tab == "response":
            sig = ("response", str(state.get("last_full_text") or ""))
            if not force and state.get("drawer_sig") == sig:
                return
            state["drawer_sig"] = sig
            _clear_content()
            _render_response()
        elif tab == "timeline":
            rows = load_execution_timeline(limit=18)
            sig = ("timeline", tuple((r.get("dt"), r.get("text"), r.get("label"), r.get("ok")) for r in rows))
            if not force and state.get("drawer_sig") == sig:
                return
            state["drawer_sig"] = sig
            _clear_content()
            _render_timeline(rows)
        elif tab == "approvals":
            rows = mem.list_approvals(status="pending", limit=8)
            sig = ("approvals", tuple((str(i.get("id")), str(i.get("summary"))) for i in rows))
            if not force and state.get("drawer_sig") == sig:
                return
            state["drawer_sig"] = sig
            _clear_content()
            _render_approvals(rows)
        else:
            data = load_history_and_undo(memory=mem, limit=14)
            sig = ("history", tuple((e["command"], e["outcome"]) for e in data["episodes"]), len(data["file_undo_stack"]))
            if not force and state.get("drawer_sig") == sig:
                return
            state["drawer_sig"] = sig
            _clear_content()
            _render_history(data)

    def _set_tab(tab_name: str) -> None:
        state["tab"] = tab_name
        state["drawer_sig"] = None
        if state["minimized"]:
            _toggle_minimize(force=False)
        if not state["expanded"]:
            _toggle_drawer(force=True)
        else:
            _render_drawer(force=True)

    for key, label in (("response", "Response"), ("timeline", "Timeline"), ("approvals", "Approvals"), ("history", "History & Undo")):
        btn = tk.Button(
            tab_bar,
            text=label,
            command=lambda k=key: _set_tab(k),
            bg=ENTRY_BG,
            fg=FG,
            relief="flat",
            padx=9,
            pady=2,
            font=("Segoe UI", 8, "bold"),
            cursor="hand2",
        )
        btn.pack(side="left", padx=(0, 4))
        tab_btns[key] = btn

    def _on_drag_start(event) -> None:
        state["drag"] = (int(event.x_root) - int(root.winfo_x()), int(event.y_root) - int(root.winfo_y()))

    def _on_drag_motion(event) -> None:
        drag = state.get("drag")
        if not drag:
            return
        dx_off, dy_off = drag
        w = max(300, int(root.winfo_width() or cw))
        h = max(64, int(root.winfo_height() or state["cur_h"]))
        nvx, nvy, nvw, nvh = get_virtual_screen_bounds(sw, sh)
        nx, ny = clamp_position(int(event.x_root) - dx_off, int(event.y_root) - dy_off, w, h, vx=nvx, vy=nvy, vw=nvw, vh=nvh)
        state["pos"] = (nx, ny)
        root.geometry(_format_geometry(w, h, nx, ny))

    def _on_drag_end(_event=None) -> None:
        if state.get("drag") is None:
            return
        state["drag"] = None
        px, py = state["pos"]
        save_bar_position(px, py)

    def _on_reset_pos(_event=None) -> None:
        if state["minimized"]:
            _toggle_minimize(force=False)
        rx, ry, rw, rh = compute_expanded_bounds(sw, sh) if state["expanded"] else compute_bar_bounds(sw, sh, bar_h=DEFAULT_BAR_H)
        state["pos"] = (rx, ry)
        state["cur_h"] = rh
        root.geometry(_format_geometry(rw, rh, rx, ry))
        save_bar_position(rx, ry)
        _set_status("Position reset to bottom-center.", MUTED)

    def _toggle_minimize(*, force: bool | None = None) -> None:
        want = (not state["minimized"]) if force is None else bool(force)
        if want == bool(state["minimized"]):
            return
        state["minimized"] = want
        nvx, nvy, nvw, nvh = get_virtual_screen_bounds(sw, sh)
        ax, ay = state["pos"]
        prev_h = int(state["cur_h"])
        if want:
            if state["expanded"]:
                drawer.pack_forget()
                state["expanded"] = False
                toggle_btn.configure(text="▾")
            entry.pack_forget()
            status_row.pack_forget()
            if state["egress_shown"]:
                egress_lbl.pack_forget()
                state["egress_shown"] = False
            toggle_btn.pack_forget()
            voice_btn.pack_forget()
            dry_btn.pack_forget()
            approvals_btn.pack_forget()
            min_btn.configure(text="□")
            nx, ny, nw, nh = compute_anchored_bounds(
                ax, ay, DEFAULT_PILL_W, DEFAULT_PILL_H, vx=nvx, vy=nvy, vw=nvw, vh=nvh, prev_h=prev_h, min_h=DEFAULT_PILL_H
            )
            state["pos"] = (nx, ny)
            state["cur_h"] = nh
            root.geometry(_format_geometry(nw, nh, nx, ny))
        else:
            min_btn.configure(text="−")
            toggle_btn.pack(side="right", padx=(3, 0), before=stop_btn)
            voice_btn.pack(side="right", padx=(3, 0), after=stop_btn)
            dry_btn.pack(side="right", padx=(3, 0), after=voice_btn)
            approvals_btn.pack(side="right", after=dry_btn)
            entry.pack(fill="x", padx=12, pady=(4, 2), ipady=2)
            status_row.pack(fill="x", padx=12, pady=(1, 5))
            _, _, rw, rh = compute_bar_bounds(sw, sh, bar_h=DEFAULT_BAR_H)
            nx, ny, nw, nh = compute_anchored_bounds(ax, ay, rw, rh, vx=nvx, vy=nvy, vw=nvw, vh=nvh, prev_h=prev_h)
            state["pos"] = (nx, ny)
            state["cur_h"] = nh
            root.geometry(_format_geometry(nw, nh, nx, ny))
            entry.focus_force()

    def _toggle_dry() -> None:
        state["dry_run"] = not bool(state["dry_run"])
        is_dry = bool(state["dry_run"])
        dry_btn.configure(
            text="DRY" if is_dry else "LIVE",
            bg="#78350f" if is_dry else ENTRY_BG,
            fg="#fde68a" if is_dry else MUTED,
        )
        _set_status("Dry-run ON (plans only, zero desktop actions)." if is_dry else "Live mode ON (executes commands).", AMBER if is_dry else GREEN)

    def _on_voice_btn() -> None:
        try:
            from .tray import _launch_aero_console, _standby_running

            if _standby_running():
                _set_status("Voice standby is already running — say 'Hey Aero'.", GREEN)
                return
            _launch_aero_console(["standby"])
            _set_status("Starting voice standby…", CYAN)
        except Exception as exc:
            _set_status(f"Voice launch failed: {exc}", RED)

    def _toggle_drawer(*, force: bool | None = None) -> None:
        if state["minimized"]:
            _toggle_minimize(force=False)
        want = (not state["expanded"]) if force is None else bool(force)
        state["expanded"] = want
        nvx, nvy, nvw, nvh = get_virtual_screen_bounds(sw, sh)
        ax, ay = state["pos"]
        prev_h = int(state["cur_h"])
        if want:
            grow_up = ay >= (nvy + nvh // 2)
            state["grow_up"] = grow_up
            _, _, ex_w, ex_h = compute_expanded_bounds(sw, sh)
            nx, ny, nw, nh = compute_anchored_bounds(
                ax, ay, ex_w, ex_h, vx=nvx, vy=nvy, vw=nvw, vh=nvh, prev_h=prev_h, grow_up=grow_up
            )
            state["pos"] = (nx, ny)
            state["cur_h"] = nh
            root.geometry(_format_geometry(nw, nh, nx, ny))
            drawer.pack(fill="both", expand=True, padx=10, pady=(2, 8))
            toggle_btn.configure(text="▴")
            _render_drawer(force=True)
        else:
            drawer.pack_forget()
            _, _, rw, rh = compute_bar_bounds(sw, sh, bar_h=DEFAULT_BAR_H)
            nx, ny, nw, nh = compute_anchored_bounds(
                ax, ay, rw, rh, vx=nvx, vy=nvy, vw=nvw, vh=nvh, prev_h=prev_h, grow_up=bool(state["grow_up"])
            )
            state["pos"] = (nx, ny)
            state["cur_h"] = nh
            root.geometry(_format_geometry(nw, nh, nx, ny))
            toggle_btn.configure(text="▾")

    def _refresh_inbox_badge(*, force: bool = False) -> None:
        db_p = Path(getattr(mem, "path", Path.home() / ".aero" / "memory.sqlite"))
        changed, sig = should_refresh_file_sig(db_p, state.get("db_sig"))
        if not force and not changed:
            return
        state["db_sig"] = sig
        try:
            n_app = len(mem.list_approvals(status="pending", limit=20))
        except Exception:
            n_app = 0
        if n_app != state.get("inbox_count"):
            state["inbox_count"] = n_app
            approvals_btn.configure(
                text=f"Inbox {n_app}",
                bg="#78350f" if n_app > 0 else ENTRY_BG,
                fg="#fde68a" if n_app > 0 else MUTED,
            )

    def _on_stop() -> None:
        ks.trigger("Control Bar Stop")
        request_remote_stop(reason="Control Bar Stop")
        spk = state.get("speaker")
        if spk is not None:
            try:
                spk.cancel()
            except Exception:
                pass
        _update_accent("stopped")
        _set_status("Stop sent — interrupting active Aero task & speech.", RED)

    def _on_enter(_event=None) -> None:
        if state["placeholder_on"]:
            return
        cmd = entry.get().strip()
        if not cmd or state["busy"]:
            return
        if not state["hist"] or state["hist"][-1] != cmd:
            state["hist"].append(cmd)
            if len(state["hist"]) > 30:
                state["hist"] = state["hist"][-30:]
        state["hist_idx"] = len(state["hist"])
        _run_bg(lambda: dispatch(cmd), clear_entry=True)

    def _on_clear_entry(_event=None) -> str:
        entry.delete(0, tk.END)
        state["placeholder_on"] = False
        entry.configure(fg=FG)
        return "break"

    def _on_escape(_event=None) -> str:
        if state["expanded"]:
            _toggle_drawer(force=False)
            return "break"
        if not state["placeholder_on"] and entry.get().strip():
            entry.delete(0, tk.END)
            return "break"
        _on_close()
        return "break"

    def _on_hist(delta: int) -> str:
        hist = state["hist"]
        if not hist:
            return "break"
        idx = max(0, min(len(hist), state["hist_idx"] + delta))
        state["hist_idx"] = idx
        state["placeholder_on"] = False
        entry.configure(fg=FG)
        entry.delete(0, tk.END)
        if idx < len(hist):
            entry.insert(0, hist[idx])
        return "break"

    def _on_close(_event=None) -> None:
        state["alive"] = False
        spk = state.get("speaker")
        if spk is not None:
            try:
                spk.stop()
            except Exception:
                pass
        for aid in state["after_ids"]:
            try:
                root.after_cancel(aid)
            except Exception:
                pass
        try:
            root.destroy()
        except Exception:
            pass

    def _poll_status() -> None:
        if not state["alive"]:
            return
        from .overlay import format_egress_badge

        snap = read_desktop_state()
        egress_txt = format_egress_badge(
            bool(snap.get("cloud_sharing", False)),
            str(snap.get("egress_provider") or ""),
            max_provider_len=16,
        )
        if egress_txt and not state["minimized"]:
            egress_lbl.configure(text=egress_txt)
            if not state["egress_shown"]:
                egress_lbl.pack(side="right", padx=(0, 6), after=approvals_btn)
                state["egress_shown"] = True
        elif state["egress_shown"]:
            egress_lbl.pack_forget()
            state["egress_shown"] = False
        lbl = str(snap.get("label") or "Standby OFF")
        col = str(snap.get("color") or MUTED)
        lbl_cap = 16 if egress_txt else 26
        state_dot.configure(fg=col)
        state_lbl.configure(text=(lbl[:lbl_cap] + (" [DRY]" if state["dry_run"] else "")), fg=col if snap.get("standby_running") else MUTED)
        if not state["busy"] and not state["confirm_active"]:
            _update_accent(str(snap.get("state") or "idle"))
        _refresh_inbox_badge()
        _schedule(750, _poll_status)

    def _poll_resources() -> None:
        if not state["alive"]:
            return
        if not state["res_busy"]:
            state["res_busy"] = True

            def _probe() -> None:
                try:
                    snap = get_resource_snapshot()
                    txt, col = format_resource_pill(snap)
                except Exception:
                    txt, col = "RAM n/a", MUTED

                def _apply() -> None:
                    state["res_busy"] = False
                    if state["alive"]:
                        res_lbl.configure(text=txt, fg=col)

                ui_q.put(_apply)

            threading.Thread(target=_probe, name="aero-bar-res", daemon=True).start()
        _schedule(3000, _poll_resources)

    def _drain_ui_queue() -> None:
        if not state["alive"]:
            return
        while True:
            try:
                cb = ui_q.get_nowait()
            except queue.Empty:
                break
            try:
                cb()
            except Exception:
                pass
        _schedule(40, _drain_ui_queue)

    def _poll_drawer() -> None:
        if not state["alive"]:
            return
        if state["expanded"] and not state["busy"] and state["tab"] != "response":
            _render_drawer()
        _schedule(2000, _poll_drawer)

    close_btn.configure(command=_on_close)
    min_btn.configure(command=_toggle_minimize)
    toggle_btn.configure(command=_toggle_drawer)
    stop_btn.configure(command=_on_stop)
    voice_btn.configure(command=_on_voice_btn)
    dry_btn.configure(command=_toggle_dry)
    approvals_btn.configure(command=lambda: _set_tab("approvals"))

    for drag_widget in (accent_bar, top, grip, logo_lbl, state_dot, state_lbl, res_lbl, egress_lbl):
        drag_widget.bind("<ButtonPress-1>", _on_drag_start)
        drag_widget.bind("<B1-Motion>", _on_drag_motion)
        drag_widget.bind("<ButtonRelease-1>", _on_drag_end)
    grip.bind("<Double-Button-1>", _on_reset_pos)
    logo_lbl.bind("<Double-Button-1>", _on_reset_pos)

    entry.bind("<Return>", _on_enter)
    entry.bind("<Up>", lambda _e: _on_hist(-1))
    entry.bind("<Down>", lambda _e: _on_hist(1))
    root.bind("<Escape>", _on_escape)
    entry.bind("<Escape>", _on_escape)
    root.bind("<Shift-Escape>", _on_close)
    entry.bind("<Shift-Escape>", _on_close)
    root.bind("<Control-d>", lambda _e: (_toggle_drawer(), "break")[1])
    root.bind("<Control-m>", lambda _e: (_toggle_minimize(), "break")[1])
    entry.bind("<Control-l>", _on_clear_entry)
    for _idx, _tname in enumerate(("response", "timeline", "approvals", "history"), 1):
        root.bind(f"<Control-Key-{_idx}>", lambda _e, tn=_tname: (_set_tab(tn), "break")[1])
    root.protocol("WM_DELETE_WINDOW", _on_close)

    entry.focus_force()
    _drain_ui_queue()
    _poll_status()
    _poll_resources()
    _poll_drawer()
    root.mainloop()
    return 0
