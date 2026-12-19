"""Lightweight floating desktop Control Bar (zero Electron bloat, stdlib tkinter).

P3 Aero Desktop Experience upgrades over the Jiwa-inspired quick bar:
- Live Standby/Mic status badge + RAM/VRAM resource pill
- Red Stop button (triggers local KillSwitch + cross-process stop.signal)
- Inline Approve / Cancel popup for confirm-gated commands & Approval Inbox items
- Collapsible drawer: Execution Timeline | Approval Inbox | Task History & Safe Undo
"""

from __future__ import annotations

import threading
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
    return {"ok": all_ok, "action_taken": str(getattr(last, "action_taken", "") or ""), "message": str(last.message) + extra}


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
    return {"ok": all_ok, "plan": plan, "message": last.message}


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

    BG = "#0f172a"
    PANEL = "#111c32"
    ENTRY_BG = "#1e293b"
    FG = "#f8fafc"
    MUTED = "#94a3b8"
    CYAN = "#38bdf8"
    GREEN = "#22c55e"
    AMBER = "#f59e0b"
    RED = "#ef4444"

    root = tk.Tk()
    root.title("Aero Control Bar")
    root.overrideredirect(True)
    root.attributes("-topmost", True)
    try:
        root.attributes("-alpha", 0.96)
    except Exception:
        pass
    root.configure(bg=BG, highlightthickness=1, highlightbackground=CYAN)

    sw = root.winfo_screenwidth()
    sh = root.winfo_screenheight()
    cx, cy, cw, ch = compute_bar_bounds(sw, sh)
    root.geometry(f"{cw}x{ch}+{cx}+{cy}")

    ks = KillSwitch()
    mem = MemoryStore()
    state = {
        "busy": False,
        "expanded": False,
        "tab": "timeline",
        "alive": True,
        "res_busy": False,
        "hist": [],
        "hist_idx": -1,
        "after_ids": [],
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
        ks._stopped.clear()
        ks.reason = None
        ks._last_esc = None

    def _dispatch_default(cmd: str) -> dict[str, Any]:
        return execute_bar_command(cmd, killswitch=ks, dry_run=dry_run, use_llm=use_llm)

    dispatch = on_submit or _dispatch_default

    # ---- Row 1: Compact Control Header ----
    top = tk.Frame(root, bg=BG)
    top.pack(fill="x", padx=10, pady=(6, 0))

    state_dot = tk.Label(top, text="●", bg=BG, fg="#64748b", font=("Segoe UI", 9))
    state_dot.pack(side="left")

    state_lbl = tk.Label(
        top,
        text="Standby OFF" + (" [DRY]" if dry_run else ""),
        bg=BG,
        fg=MUTED,
        font=("Segoe UI", 8, "bold"),
        anchor="w",
    )
    state_lbl.pack(side="left", padx=(3, 8))

    res_lbl = tk.Label(top, text="RAM …", bg=BG, fg=MUTED, font=("Segoe UI", 8))
    res_lbl.pack(side="left", padx=(0, 8))

    toggle_btn = tk.Button(
        top,
        text="▾",
        bg=ENTRY_BG,
        fg=FG,
        activebackground="#334155",
        activeforeground=FG,
        relief="flat",
        bd=0,
        padx=6,
        pady=0,
        font=("Segoe UI", 8, "bold"),
        cursor="hand2",
    )
    toggle_btn.pack(side="right", padx=(4, 0))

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
    stop_btn.pack(side="right", padx=(4, 0))

    approvals_btn = tk.Button(
        top,
        text="Inbox 0",
        bg=ENTRY_BG,
        fg=MUTED,
        activebackground="#334155",
        activeforeground=FG,
        relief="flat",
        bd=0,
        padx=6,
        pady=0,
        font=("Segoe UI", 8),
        cursor="hand2",
    )
    approvals_btn.pack(side="right")

    # ---- Row 2: Command Entry ----
    entry = tk.Entry(
        root,
        bg=ENTRY_BG,
        fg=FG,
        insertbackground=CYAN,
        relief="flat",
        font=("Segoe UI", 11),
    )
    entry.pack(fill="x", padx=12, pady=(4, 2), ipady=3)

    # ---- Row 3: Status Line ----
    status_var = tk.StringVar(value="Enter = run · Stop = interrupt · ▾ = timeline/approvals/undo · Esc = close")
    status_lbl = tk.Label(root, textvariable=status_var, bg=BG, fg=CYAN, font=("Segoe UI", 8), anchor="w")
    status_lbl.pack(fill="x", padx=12, pady=(0, 4))

    def _set_status(msg: str, color: str = CYAN) -> None:
        status_var.set((msg or "")[:115])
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
        dx = max(20, (sw - dw) // 2)
        dy = max(20, (sh - dh) // 2)
        dlg.geometry(f"{dw}x{dh}+{dx}+{dy}")
        dlg.grab_set()

        tk.Label(dlg, text=title, bg=BG, fg=AMBER, font=("Segoe UI", 10, "bold"), anchor="w").pack(fill="x", padx=14, pady=(12, 4))
        tk.Label(dlg, text=detail[:240], bg=BG, fg=FG, font=("Segoe UI", 9), justify="left", wraplength=400, anchor="w").pack(fill="x", padx=14)
        if warning:
            tk.Label(dlg, text=warning[:140], bg=BG, fg=RED, font=("Segoe UI", 8), justify="left", wraplength=400, anchor="w").pack(fill="x", padx=14, pady=(4, 0))

        btn_row = tk.Frame(dlg, bg=BG)
        btn_row.pack(fill="x", padx=14, pady=(14, 12))

        def _cancel(_e=None) -> None:
            dlg.destroy()
            _set_status("Cancelled.", MUTED)

        def _approve() -> None:
            dlg.destroy()
            on_approve()

        tk.Button(btn_row, text="Cancel (Esc)", command=_cancel, bg=ENTRY_BG, fg=FG, relief="flat", padx=12, pady=4, cursor="hand2").pack(side="right", padx=(6, 0))
        tk.Button(btn_row, text="Approve & Run", command=_approve, bg="#166534", fg="#dcfce7", relief="flat", padx=12, pady=4, font=("Segoe UI", 9, "bold"), cursor="hand2").pack(side="right")
        dlg.bind("<Escape>", _cancel)
        dlg.focus_force()

    def _run_bg(fn: Callable[[], dict[str, Any]], *, clear_entry: bool = False, refresh_after: bool = True) -> None:
        if state["busy"]:
            return
        state["busy"] = True
        _reset_ks()
        _set_status("Working…", AMBER)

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
                            lambda: execute_confirmed_intents(intents_p, killswitch=ks, reply_lang=rl),
                            clear_entry=True,
                        ),
                        warning="High-impact or confirmed action. WhatsApp messages remain draft-only.",
                    )
                    return
                ok = bool(res.get("ok"))
                _set_status(str(res.get("message") or ("Done." if ok else "Failed.")), GREEN if ok else RED)
                if ok and clear_entry:
                    entry.delete(0, tk.END)
                if refresh_after and state["expanded"]:
                    _render_drawer()
                _refresh_inbox_badge()

            try:
                root.after(0, _done)
            except Exception:
                pass

        threading.Thread(target=_worker, name="aero-bar-worker", daemon=True).start()

    def _render_timeline() -> None:
        rows = load_execution_timeline(limit=9)
        if not rows:
            tk.Label(content, text="No recent voice/command events yet.", bg=PANEL, fg=MUTED, font=("Segoe UI", 9)).pack(anchor="w", pady=12)
            return
        for row in rows:
            line = tk.Frame(content, bg=PANEL)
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
            summary = f"{row['text'][:34]} → {row['label'][:26]}{lat_txt}"
            tk.Label(line, text=summary, bg=PANEL, fg=FG, font=("Segoe UI", 8), anchor="w").pack(side="left", fill="x", expand=True)

    def _render_approvals() -> None:
        rows = mem.list_approvals(status="pending", limit=6)
        if not rows:
            tk.Label(content, text="Approval Inbox is empty.", bg=PANEL, fg=MUTED, font=("Segoe UI", 9)).pack(anchor="w", pady=12)
            return
        for item in rows:
            aid = str(item["id"])
            box = tk.Frame(content, bg=ENTRY_BG)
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

    def _render_history() -> None:
        data = load_history_and_undo(memory=mem, limit=7)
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
        for ep in eps:
            line = tk.Frame(content, bg=PANEL)
            line.pack(fill="x", pady=1)
            txt = f"{ep['command'][:38]}  →  {ep['outcome'][:36]}  [not reversible]"
            tk.Label(line, text=txt, bg=PANEL, fg=MUTED, font=("Segoe UI", 8), anchor="w").pack(side="left", fill="x", expand=True)

    def _render_drawer() -> None:
        if not state["expanded"] or not state["alive"]:
            return
        _style_tabs()
        _clear_content()
        if state["tab"] == "timeline":
            _render_timeline()
        elif state["tab"] == "approvals":
            _render_approvals()
        else:
            _render_history()

    def _set_tab(tab_name: str) -> None:
        state["tab"] = tab_name
        if not state["expanded"]:
            _toggle_drawer(force=True)
        else:
            _render_drawer()

    for key, label in (("timeline", "Timeline"), ("approvals", "Approvals"), ("history", "History & Undo")):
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

    def _toggle_drawer(*, force: bool | None = None) -> None:
        want = (not state["expanded"]) if force is None else bool(force)
        state["expanded"] = want
        if want:
            ex_x, ex_y, ex_w, ex_h = compute_expanded_bounds(sw, sh)
            root.geometry(f"{ex_w}x{ex_h}+{ex_x}+{ex_y}")
            drawer.pack(fill="both", expand=True, padx=10, pady=(2, 8))
            toggle_btn.configure(text="▴")
            _render_drawer()
        else:
            drawer.pack_forget()
            rx, ry, rw, rh = compute_bar_bounds(sw, sh)
            root.geometry(f"{rw}x{rh}+{rx}+{ry}")
            toggle_btn.configure(text="▾")

    def _refresh_inbox_badge() -> None:
        try:
            n_app = len(mem.list_approvals(status="pending", limit=20))
        except Exception:
            n_app = 0
        approvals_btn.configure(
            text=f"Inbox {n_app}",
            bg="#78350f" if n_app > 0 else ENTRY_BG,
            fg="#fde68a" if n_app > 0 else MUTED,
        )

    def _on_stop() -> None:
        ks.trigger("Control Bar Stop")
        request_remote_stop(reason="Control Bar Stop")
        _set_status("Stop sent — interrupting active Aero task & speech.", RED)

    def _on_enter(_event=None) -> None:
        cmd = entry.get().strip()
        if not cmd or state["busy"]:
            return
        if not state["hist"] or state["hist"][-1] != cmd:
            state["hist"].append(cmd)
            if len(state["hist"]) > 30:
                state["hist"] = state["hist"][-30:]
        state["hist_idx"] = len(state["hist"])
        _run_bg(lambda: dispatch(cmd), clear_entry=True)

    def _on_hist(delta: int) -> str:
        hist = state["hist"]
        if not hist:
            return "break"
        idx = max(0, min(len(hist), state["hist_idx"] + delta))
        state["hist_idx"] = idx
        entry.delete(0, tk.END)
        if idx < len(hist):
            entry.insert(0, hist[idx])
        return "break"

    def _on_close(_event=None) -> None:
        state["alive"] = False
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
        snap = read_desktop_state()
        lbl = str(snap.get("label") or "Standby OFF")
        col = str(snap.get("color") or MUTED)
        state_dot.configure(fg=col)
        state_lbl.configure(text=(lbl[:32] + (" [DRY]" if dry_run else "")), fg=col if snap.get("standby_running") else MUTED)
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

                try:
                    root.after(0, _apply)
                except Exception:
                    state["res_busy"] = False

            threading.Thread(target=_probe, name="aero-bar-res", daemon=True).start()
        _schedule(3000, _poll_resources)

    def _poll_drawer() -> None:
        if not state["alive"]:
            return
        if state["expanded"] and not state["busy"]:
            _render_drawer()
        _schedule(2000, _poll_drawer)

    toggle_btn.configure(command=_toggle_drawer)
    stop_btn.configure(command=_on_stop)
    approvals_btn.configure(command=lambda: _set_tab("approvals"))

    entry.bind("<Return>", _on_enter)
    entry.bind("<Up>", lambda _e: _on_hist(-1))
    entry.bind("<Down>", lambda _e: _on_hist(1))
    root.bind("<Escape>", _on_close)
    entry.bind("<Escape>", _on_close)
    root.protocol("WM_DELETE_WINDOW", _on_close)

    entry.focus_force()
    _poll_status()
    _poll_resources()
    _poll_drawer()
    root.mainloop()
    return 0
