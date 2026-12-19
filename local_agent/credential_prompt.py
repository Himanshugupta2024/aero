"""Local-only masked credential entry prompt with separated storage/permission consent.

Never invoked from voice/chat transcripts, never writes passwords to disk/logs, and
never sends credential input to STT or LLM providers.
"""

from __future__ import annotations

import getpass
import sys
from dataclasses import dataclass
from typing import Literal

from .credential_vault import CredentialSecretHandle

ConsentMode = Literal["allow_once", "allow_remember", "deny"]


@dataclass
class CredentialPromptResult:
    mode: ConsentMode
    username: str = ""
    secret_handle: CredentialSecretHandle | None = None
    store_in_vault: bool = False
    remember_permission: bool = False

    def __repr__(self) -> str:
        return (
            f"CredentialPromptResult(mode={self.mode!r}, store_in_vault={self.store_in_vault!r}, "
            f"remember_permission={self.remember_permission!r}, secret=***)"
        )

    def close(self) -> None:
        if self.secret_handle is not None:
            self.secret_handle.close()
            self.secret_handle = None


def prompt_credential_cli(
    *,
    display_name: str,
    target_desc: str,
    default_username: str = "",
    high_risk: bool = False,
    allow_store_prompt: bool = True,
) -> CredentialPromptResult:
    """Interactive terminal masked credential prompt via getpass (zero echo)."""
    if not sys.stdin or not sys.stdin.isatty():
        return CredentialPromptResult(mode="deny")
    print(f"\n[Aero Local Auth] Target: {display_name} ({target_desc})")
    print("  Local masked entry only — never recorded in voice transcripts or sent to AI.")
    if high_risk:
        print("  HIGH-RISK target: remembered auto-fill is disabled (one-time authorization only).")
    user_raw = input(f"  Username/Email [{default_username}]: ").strip() if allow_store_prompt else default_username
    username = user_raw or default_username
    pwd_raw = getpass.getpass("  Password (hidden): ")
    if not pwd_raw:
        return CredentialPromptResult(mode="deny")
    pwd_buf = bytearray(pwd_raw.encode("utf-8"))
    del pwd_raw

    if high_risk:
        choice = input("  Action: [1] Allow Once  [D] Deny: ").strip().lower()
        if choice == "1":
            return CredentialPromptResult(
                mode="allow_once",
                username=username,
                secret_handle=CredentialSecretHandle(username, pwd_buf),
                store_in_vault=False,
                remember_permission=False,
            )
        for i in range(len(pwd_buf)):
            pwd_buf[i] = 0
        return CredentialPromptResult(mode="deny")

    choice = input("  Action: [1] Allow Once  [2] Allow & Save/Remember  [D] Deny: ").strip().lower()
    if choice == "1":
        return CredentialPromptResult(
            mode="allow_once",
            username=username,
            secret_handle=CredentialSecretHandle(username, pwd_buf),
            store_in_vault=False,
            remember_permission=False,
        )
    if choice == "2":
        store_ans = input("    Store credential in Windows Credential Manager? [y/N]: ").strip().lower()
        store_ok = store_ans in {"y", "yes"}
        rem_ok = False
        if store_ok:
            rem_ans = input(f"    Authorize future automatic login for EXACT target '{target_desc}'? [y/N]: ").strip().lower()
            rem_ok = rem_ans in {"y", "yes"}
        return CredentialPromptResult(
            mode="allow_remember" if (store_ok and rem_ok) else "allow_once",
            username=username,
            secret_handle=CredentialSecretHandle(username, pwd_buf),
            store_in_vault=store_ok,
            remember_permission=rem_ok,
        )
    for i in range(len(pwd_buf)):
        pwd_buf[i] = 0
    return CredentialPromptResult(mode="deny")


def prompt_credential_gui(
    *,
    display_name: str,
    target_desc: str,
    default_username: str = "",
    high_risk: bool = False,
) -> CredentialPromptResult:
    """Local topmost tkinter masked credential dialog with separated consent checkboxes."""
    try:
        import tkinter as tk
    except Exception:
        return prompt_credential_cli(
            display_name=display_name,
            target_desc=target_desc,
            default_username=default_username,
            high_risk=high_risk,
        )

    outcome: dict[str, object] = {"mode": "deny"}
    root = tk.Tk()
    root.title("Aero — Secure Local Sign-In")
    root.configure(bg="#0f172a")
    root.resizable(False, False)
    root.attributes("-topmost", True)

    fg_main = "#e2e8f0"
    fg_muted = "#94a3b8"
    accent = "#38bdf8"

    frame = tk.Frame(root, bg="#0f172a", padx=18, pady=14)
    frame.pack(fill="both", expand=True)

    tk.Label(frame, text=f"Sign in to {display_name}", bg="#0f172a", fg=accent, font=("Segoe UI", 12, "bold")).pack(anchor="w")
    tk.Label(frame, text=f"Exact target: {target_desc}", bg="#0f172a", fg=fg_muted, font=("Segoe UI", 9)).pack(anchor="w", pady=(2, 6))
    tk.Label(
        frame,
        text="Local masked entry only. Never logged, spoken, or sent to any AI provider.",
        bg="#0f172a",
        fg="#94a3b8",
        font=("Segoe UI", 8),
    ).pack(anchor="w", pady=(0, 8))
    if high_risk:
        tk.Label(
            frame,
            text="High-risk target: fresh confirmation required every login.",
            bg="#0f172a",
            fg="#f59e0b",
            font=("Segoe UI", 8, "bold"),
        ).pack(anchor="w", pady=(0, 8))

    tk.Label(frame, text="Username / Email", bg="#0f172a", fg=fg_main, font=("Segoe UI", 9)).pack(anchor="w")
    user_var = tk.StringVar(value=default_username)
    user_entry = tk.Entry(frame, textvariable=user_var, width=40, bg="#1e293b", fg=fg_main, insertbackground=fg_main, relief="flat")
    user_entry.pack(fill="x", pady=(2, 8), ipady=4)

    tk.Label(frame, text="Password", bg="#0f172a", fg=fg_main, font=("Segoe UI", 9)).pack(anchor="w")
    pwd_var = tk.StringVar(value="")
    pwd_entry = tk.Entry(frame, textvariable=pwd_var, show="•", width=40, bg="#1e293b", fg=fg_main, insertbackground=fg_main, relief="flat")
    pwd_entry.pack(fill="x", pady=(2, 10), ipady=4)

    store_var = tk.BooleanVar(value=False)
    rem_var = tk.BooleanVar(value=False)

    def _sync_rem() -> None:
        if not store_var.get():
            rem_var.set(False)
            rem_chk.configure(state="disabled")
        elif not high_risk:
            rem_chk.configure(state="normal")

    store_chk = tk.Checkbutton(
        frame,
        text="Store credential in Windows Credential Manager",
        variable=store_var,
        command=_sync_rem,
        bg="#0f172a",
        fg=fg_main,
        selectcolor="#1e293b",
        activebackground="#0f172a",
        activeforeground=fg_main,
        font=("Segoe UI", 9),
    )
    rem_chk = tk.Checkbutton(
        frame,
        text="Authorize future automatic login for this exact target",
        variable=rem_var,
        state="disabled",
        bg="#0f172a",
        fg=fg_main,
        selectcolor="#1e293b",
        activebackground="#0f172a",
        activeforeground=fg_main,
        font=("Segoe UI", 9),
    )
    if not high_risk:
        store_chk.pack(anchor="w", pady=(0, 2))
        rem_chk.pack(anchor="w", pady=(0, 10))

    def _capture_and_close(mode_hint: ConsentMode) -> None:
        u = user_var.get().strip()
        p = pwd_var.get()
        store_flag = bool(store_var.get()) if (mode_hint == "allow_remember" and not high_risk) else False
        rem_flag = bool(rem_var.get() and store_flag) if not high_risk else False
        # Clear widget buffers immediately.
        pwd_var.set("")
        user_var.set("")
        pwd_entry.delete(0, tk.END)
        user_entry.delete(0, tk.END)
        if mode_hint == "deny" or not p:
            outcome["mode"] = "deny"
        else:
            buf = bytearray(p.encode("utf-8"))
            del p
            final_mode: ConsentMode = "allow_remember" if (store_flag and rem_flag) else "allow_once"
            outcome["mode"] = final_mode
            outcome["username"] = u
            outcome["handle"] = CredentialSecretHandle(u, buf)
            outcome["store"] = store_flag
            outcome["remember"] = rem_flag
        root.destroy()

    btn_row = tk.Frame(frame, bg="#0f172a")
    btn_row.pack(fill="x", pady=(6, 0))
    tk.Button(btn_row, text="Allow Once", command=lambda: _capture_and_close("allow_once"), bg="#334155", fg=fg_main, relief="flat", padx=12, pady=5).pack(side="left", padx=(0, 6))
    if not high_risk:
        tk.Button(btn_row, text="Allow & Remember", command=lambda: _capture_and_close("allow_remember"), bg="#0284c7", fg="white", relief="flat", padx=12, pady=5).pack(side="left", padx=(0, 6))
    tk.Button(btn_row, text="Deny", command=lambda: _capture_and_close("deny"), bg="#7f1d1d", fg="white", relief="flat", padx=12, pady=5).pack(side="right")

    root.protocol("WM_DELETE_WINDOW", lambda: _capture_and_close("deny"))
    if default_username:
        pwd_entry.focus_set()
    else:
        user_entry.focus_set()
    root.grab_set()
    root.mainloop()

    mode = outcome.get("mode", "deny")
    if mode == "deny":
        return CredentialPromptResult(mode="deny")
    return CredentialPromptResult(
        mode=mode,  # type: ignore[arg-type]
        username=str(outcome.get("username") or ""),
        secret_handle=outcome.get("handle"),  # type: ignore[arg-type]
        store_in_vault=bool(outcome.get("store")),
        remember_permission=bool(outcome.get("remember")),
    )


def prompt_credential_local(
    *,
    display_name: str,
    target_desc: str,
    default_username: str = "",
    high_risk: bool = False,
    prefer_gui: bool = True,
) -> CredentialPromptResult:
    """Open local masked GUI prompt when available, otherwise interactive CLI getpass."""
    if prefer_gui:
        return prompt_credential_gui(
            display_name=display_name,
            target_desc=target_desc,
            default_username=default_username,
            high_risk=high_risk,
        )
    return prompt_credential_cli(
        display_name=display_name,
        target_desc=target_desc,
        default_username=default_username,
        high_risk=high_risk,
    )
