"""Developer copilot and Antigravity IDE relay helpers extracted from local_agent.executor."""

from __future__ import annotations

import ctypes
import sys
import time
from typing import Any

from .app_index import AppIndex
from .models import ExecutionResult, Intent


def _ex_sym(name: str, default: Any = None) -> Any:
    mod = sys.modules.get(f"{__package__}.executor")
    if mod is None and default is None:
        from . import executor as mod
    return getattr(mod, name, default) if mod is not None else default


def _window_title_for_hwnd(hwnd: int) -> str:
    try:
        buf = ctypes.create_unicode_buffer(256)
        ctypes.windll.user32.GetWindowTextW(int(hwnd), buf, 256)
        return buf.value.strip()
    except Exception:
        return ""


def _proc_name_for_hwnd(hwnd: int) -> str:
    try:
        from .screen_find import _hwnd_title_and_proc

        _t, proc = _hwnd_title_and_proc(int(hwnd))
        return str(proc or "").strip().lower()
    except Exception:
        return ""


def dev_project(executor: Any, intent: Intent) -> ExecutionResult:
    """Switch or inspect active coding project."""
    from .dev_copilot import get_active_project, list_projects, set_active_project

    if executor.memory is None:
        return ExecutionResult(False, "Project tracking requires memory store.", verified=True)
    name = str(intent.target or "").strip().lower()
    path = str(intent.args.get("path") or "").strip()
    if name and path:
        res = set_active_project(executor.memory, name, path)
        return ExecutionResult(bool(res.get("ok")), f"Active project set to {res.get('name')} ({res.get('path')})." if res.get("ok") else str(res.get("error")), verified=bool(res.get("ok")), action_taken="dev_project")
    projs = list_projects(executor.memory)
    if name:
        hit = next((p for p in projs if name in p["name"].lower() or name in p["path"].lower()), None)
        if hit:
            res = set_active_project(executor.memory, hit["name"], hit["path"])
            return ExecutionResult(bool(res.get("ok")), f"Switched active project to {hit['name']} ({hit['path']})." if res.get("ok") else str(res.get("error")), verified=bool(res.get("ok")), action_taken="dev_project")
        return ExecutionResult(False, f"No saved project matching '{name}'. Use `aero dev project use <name> <path>`.", verified=True)
    active = get_active_project(executor.memory)
    if not active:
        return ExecutionResult(False, "No active project saved. Use `aero dev project use <name> <path>`.", verified=True)
    return ExecutionResult(True, f"Active project: {active['name']} ({active['path']}).", verified=True, action_taken="dev_project")


def dev_status(executor: Any, intent: Intent, *, reply_lang: str = "en") -> ExecutionResult:
    """Read-only git status, diff --stat, and recent commits summary for active/hinted project."""
    from .dev_copilot import get_active_project, list_projects, summarize_recent_changes

    hint = str(intent.args.get("project_hint") or "").strip().lower()
    repo_path: str | None = None
    if executor.memory is not None:
        if hint:
            projs = list_projects(executor.memory)
            hit = next((p for p in projs if hint in p["name"].lower() or hint in p["path"].lower()), None)
            if hit:
                repo_path = hit["path"]
        if repo_path is None:
            active = get_active_project(executor.memory)
            if active:
                repo_path = active["path"]
    res = summarize_recent_changes(repo_path, lang=reply_lang)
    if not res.get("ok"):
        err = str(res.get("error") or "No safe git repository available.")
        if reply_lang == "hi":
            msg = f"कोड बदलाव पढ़ने के लिए सुरक्षित git प्रोजेक्ट सेट करें (`aero dev project use <name> <path>`) — {err}"
        elif reply_lang == "hinglish":
            msg = f"Code changes dekhne ke liye safe git project set karein (`aero dev project use <name> <path>`) — {err}"
        else:
            msg = f"Set a safe git project first (`aero dev project use <name> <path>`) — {err}"
        return ExecutionResult(False, msg, verified=True, action_taken="dev_status")
    return ExecutionResult(True, str(res.get("summary") or "Git summary ready."), verified=True, action_taken="dev_status")


def ide_inspect(executor: Any, intent: Intent, *, reply_lang: str = "hinglish") -> ExecutionResult:
    """Strictly read-only Antigravity IDE inspection (local-only by default, zero mutations)."""
    from .ide_inspector import inspect_antigravity_ide

    mode = str(intent.args.get("mode") or intent.target or "activity").strip().lower()
    allow_cloud = bool(intent.args.get("allow_cloud", False))
    executor._status("Inspecting Antigravity IDE...", "#38bdf8")
    rep = inspect_antigravity_ide(
        mode=mode,
        brain=executor.brain,
        allow_cloud=allow_cloud,
        reply_lang=reply_lang,
    )
    ok = bool(rep.get("ok"))
    status_lbl = str(rep.get("execution_status") or "Unknown")
    executor._status(f"Antigravity: {status_lbl}", "#22c55e" if ok else "#f59e0b")
    return ExecutionResult(
        ok,
        str(rep.get("message") or "Antigravity IDE inspection finished."),
        verified=bool(ok or rep.get("blocked_sensitive")),
        action_taken="ide_inspect",
        data=rep,
    )


def format_ide_send_result(
    executor: Any,
    send_res: dict[str, Any],
    *,
    conv_title: str = "",
    reply_lang: str = "en",
) -> ExecutionResult:
    state = str(send_res.get("state") or ("sent_verified" if send_res.get("verified") else "failed")).strip().lower()
    err = str(send_res.get("error") or "").strip()
    target_lbl = str(send_res.get("conversation_title") or conv_title or "Antigravity").strip()[:60]
    if state == "sent_verified":
        msg = (
            f"Antigravity ({target_lbl}) में जवाब भेज दिया और वेरिफाई हो गया।"
            if reply_lang == "hi"
            else (
                f"Antigravity ({target_lbl}) mein reply bhej diya aur verify ho gaya."
                if reply_lang == "hinglish"
                else f"Sent and verified reply in Antigravity ({target_lbl})."
            )
        )
        executor._overlay_state("completed", "IDE reply verified", app="Antigravity IDE")
        executor._status("IDE reply sent & verified", "#22c55e")
        return ExecutionResult(True, msg, verified=True, action_taken="ide_relay_sent_verified", data=send_res)
    if state == "sent_unverified":
        msg = (
            f"Reply Antigravity ({target_lbl}) mein submit kiya gaya, lekin confirm nahi ho saka — chat check kar lo."
            if reply_lang == "hinglish"
            else f"Submitted reply in Antigravity ({target_lbl}), but could not verify it appeared — please check the chat."
        )
        executor._overlay_state("failed", "IDE reply unverified", app="Antigravity IDE")
        executor._status("IDE reply sent (unverified)", "#f59e0b")
        return ExecutionResult(False, msg, verified=False, action_taken="ide_relay_sent_unverified", data=send_res)
    if state == "typed_only":
        msg = f"Typed draft into Antigravity ({target_lbl}) but did not submit{f': {err}' if err else '.'}"
        executor._status("IDE draft typed only", "#f59e0b")
        return ExecutionResult(False, msg, verified=False, action_taken="ide_relay_typed_only", data=send_res)
    if state == "cancelled":
        executor._status("IDE send cancelled", "#f59e0b")
        return ExecutionResult(False, err or "IDE reply cancelled before sending.", verified=True, action_taken="ide_relay_cancelled", data=send_res)
    if state == "blocked":
        executor._status("IDE send blocked", "#ef4444")
        return ExecutionResult(False, f"Blocked sending to Antigravity: {err or 'safety check failed'}", verified=True, action_taken="ide_relay_blocked", data=send_res)
    executor._status("IDE send failed", "#ef4444")
    return ExecutionResult(False, f"Failed to send reply to Antigravity ({state}){f': {err}' if err else '.'}", verified=True, action_taken=f"ide_relay_{state}", data=send_res)


def ide_relay(executor: Any, intent: Intent, *, reply_lang: str = "en") -> ExecutionResult:
    """Antigravity IDE-only relay: open/focus -> verify foreground -> pin -> read -> guard -> draft -> gated send/verify."""
    from . import ide_relay as _ide_relay_mod
    from . import ide_relay_review
    from .screen_context import is_sensitive_window
    from .screen_find import probe_ide_chat_uia
    from .window_reuse import focus_and_restore

    if executor.killswitch.stopped:
        return ExecutionResult(False, "Stopped by user (Esc x2).", verified=True, action_taken="ide_relay_cancelled")

    from .ide_inspector import _ANTIGRAVITY_PROCS

    fg_info_fn = _ex_sym("_foreground_info")
    ide_procs = set(_ANTIGRAVITY_PROCS)
    open_if_needed = bool(intent.args.get("open_if_needed", False))
    explicit_send = bool(intent.args.get("explicit_send", False))
    project_hint = str(intent.args.get("project_hint") or "").strip()
    reply_instruction = str(intent.args.get("reply_instruction") or intent.raw_text or "").strip()

    # 1) Open/focus Antigravity if requested, then wait (bounded, killswitch-checked) for window + chat UIA readiness.
    hwnds = executor._find_app_hwnds(ide_procs)
    if not hwnds and open_if_needed:
        executor._status("Opening Antigravity...", "#38bdf8")
        idx = executor._app_index if executor._app_index is not None else _ex_sym("AppIndex", AppIndex)()
        executor._app_index = idx
        entry = idx.resolve_app("antigravity ide") or idx.resolve_app("antigravity")
        if entry is None:
            return ExecutionResult(
                False,
                "Antigravity IDE is not open and could not be resolved for launch.",
                verified=True,
                action_taken="ide_relay_not_found",
            )
        open_res = executor._open_app(
            Intent(
                "open_app",
                target=entry.name,
                args={"launch_target": entry.launch_target, "source": entry.source},
                raw_text=intent.raw_text,
            )
        )
        if not open_res.ok:
            return ExecutionResult(False, open_res.message, verified=True, action_taken="ide_relay_open_failed")
        ready_timeout_s = max(1.0, min(30.0, float(intent.args.get("ready_timeout_s", 15.0))))
        deadline = time.monotonic() + ready_timeout_s
        while time.monotonic() < deadline:
            if executor.killswitch.stopped:
                return ExecutionResult(False, "Stopped by user (Esc x2).", verified=True, action_taken="ide_relay_cancelled")
            ide_only_hwnds = executor._find_app_hwnds({"antigravity ide.exe"})
            hwnds = ide_only_hwnds or executor._find_app_hwnds(ide_procs)
            if hwnds:
                boot_title = executor._window_title_for_hwnd(int(hwnds[0]))
                boot_proc = _proc_name_for_hwnd(int(hwnds[0]))
                if is_sensitive_window(boot_title, process_name=boot_proc):
                    executor._overlay_state("blocked", "Sensitive window", app="Antigravity IDE")
                    executor._status("Sensitive window blocked", "#f59e0b")
                    return ExecutionResult(
                        False,
                        "Blocked Antigravity relay because the active window looks sensitive.",
                        verified=True,
                        action_taken="ide_relay_sensitive_blocked",
                    )
                try:
                    pr = probe_ide_chat_uia(hwnds[0])
                except Exception:
                    pr = {}
                if pr.get("ok") and pr.get("has_input_box"):
                    break
            time.sleep(0.35)

    if not hwnds:
        return ExecutionResult(
            False,
            "Antigravity IDE is not open (say 'Antigravity kholo' or open it first).",
            verified=True,
            action_taken="ide_relay_not_found",
        )

    # 2-3) Pin project/chat session; strictly prefer Antigravity IDE.exe when both exes run side-by-side.
    ide_only = executor._find_app_hwnds({"antigravity ide.exe"})
    if ide_only and len(hwnds) > len(ide_only) and "antigravity.exe" not in project_hint.lower():
        hwnds = ide_only
    ambiguous_target = False
    ambiguity_reason = ""
    fg_hwnd, _ = fg_info_fn()
    hwnd_titles = {int(h): executor._window_title_for_hwnd(int(h)) for h in hwnds}
    chosen_hwnd = int(fg_hwnd) if int(fg_hwnd) in hwnd_titles else int(hwnds[0])
    if len(hwnds) > 1:
        if project_hint:
            ph_low = project_hint.lower()
            matches = [int(h) for h in hwnds if ph_low in hwnd_titles.get(int(h), "").lower()]
            if len(matches) == 1:
                chosen_hwnd = matches[0]
            else:
                ambiguous_target = True
                ambiguity_reason = f"Multiple Antigravity windows are open ({len(hwnds)}); project '{project_hint}' matched {len(matches)}."
        else:
            ambiguous_target = True
            ambiguity_reason = f"Multiple Antigravity windows are open ({len(hwnds)}); please confirm target before sending."
    elif project_hint and project_hint.lower() not in hwnd_titles.get(chosen_hwnd, "").lower():
        ambiguous_target = True
        ambiguity_reason = f"Active Antigravity window does not match project '{project_hint}'."

    if ambiguous_target:
        executor._overlay_state("blocked", "Ambiguous IDE window", app="Antigravity IDE")
        executor._status("Ambiguous Antigravity window", "#f59e0b")
        return ExecutionResult(
            False,
            f"Stopped Antigravity relay (ambiguous): {ambiguity_reason}",
            verified=True,
            action_taken="ide_relay_ambiguous",
        )

    win_title = hwnd_titles.get(chosen_hwnd, "")
    win_proc = _proc_name_for_hwnd(chosen_hwnd)
    if is_sensitive_window(win_title, process_name=win_proc):
        executor._overlay_state("blocked", "Sensitive window", app="Antigravity IDE")
        executor._status("Sensitive window blocked", "#f59e0b")
        return ExecutionResult(
            False,
            "Blocked Antigravity relay because the active window looks sensitive.",
            verified=True,
            action_taken="ide_relay_sensitive_blocked",
        )

    # Ensure pinned Antigravity hwnd is foreground (never read/type into terminal/browser/other app or another IDE window).
    executor._overlay_state("acting", "Focusing Antigravity IDE", app="Antigravity IDE")
    if int(fg_info_fn()[0]) != chosen_hwnd:
        focus_and_restore(chosen_hwnd)
        deadline_fg = time.monotonic() + 1.0
        while time.monotonic() < deadline_fg:
            if int(fg_info_fn()[0]) == chosen_hwnd:
                break
            if executor.killswitch.stopped:
                return ExecutionResult(False, "Stopped by user (Esc x2).", verified=True, action_taken="ide_relay_cancelled")
            time.sleep(0.08)
    fg_now, fg_title = fg_info_fn()
    if int(fg_now) != chosen_hwnd:
        executor._overlay_state("blocked", "IDE focus failed", app="Antigravity IDE")
        return ExecutionResult(
            False,
            f"Could not bring pinned Antigravity IDE window (hwnd={chosen_hwnd}) to the foreground (active: '{fg_title[:50]}'). Refusing to read another window.",
            verified=True,
            action_taken="ide_relay_focus_failed",
        )
    win_title = hwnd_titles.get(chosen_hwnd, fg_title)
    win_proc = _proc_name_for_hwnd(chosen_hwnd)
    if is_sensitive_window(win_title, process_name=win_proc):
        executor._overlay_state("blocked", "Sensitive window", app="Antigravity IDE")
        return ExecutionResult(
            False,
            "Blocked Antigravity relay because the active window looks sensitive.",
            verified=True,
            action_taken="ide_relay_sensitive_blocked",
        )

    # 4) Read latest response from pinned Antigravity hwnd.
    executor._status("Reading Antigravity output...", "#38bdf8")
    read_res = _ide_relay_mod.read_last_response(
        pinned_hwnd=chosen_hwnd,
        idle_timeout_s=float(intent.args.get("idle_timeout_s", 8.0)),
        ensure_foreground=True,
        killswitch=executor.killswitch,
    )
    r_state = str(read_res.get("state") or ("idle" if read_res.get("ok") else "error")).strip().lower()
    r_proc = str(read_res.get("process") or "").strip().lower()
    if r_proc and r_proc not in ide_procs:
        executor._overlay_state("blocked", "Wrong process", app="Antigravity IDE")
        return ExecutionResult(
            False,
            f"Refusing to relay output from non-Antigravity process '{r_proc}'.",
            verified=True,
            action_taken="ide_relay_wrong_process",
            data=read_res,
        )

    # 5) Fail closed on terminal/stale/empty/sensitive/cancelled/ambiguous/hard_needs_human states.
    fail_states = {"terminal_detected", "stale", "empty", "sensitive_blocked", "cancelled", "busy", "timeout", "not_found", "ambiguous", "error"}
    resp_text = str(read_res.get("text") or "").strip()
    if (
        not read_res.get("ok")
        or r_state in fail_states
        or bool(read_res.get("hard_needs_human"))
        or bool(read_res.get("is_stale"))
        or (bool(read_res.get("terminal_like")) and not bool(read_res.get("chat_panel_verified")))
        or not resp_text
    ):
        why = str(read_res.get("summary") or "").strip()
        if not why:
            flags = list(read_res.get("hard_flags") or [])
            why = f"hard flags: {', '.join(str(f) for f in flags)}" if flags else f"state={r_state}"
        executor._overlay_state("blocked", f"IDE read: {r_state}", app="Antigravity IDE")
        executor._status(f"Antigravity read: {r_state}", "#f59e0b")
        return ExecutionResult(
            False,
            f"Stopped Antigravity relay ({r_state}): {why}. No reply drafted or sent.",
            verified=True,
            action_taken=f"ide_relay_{r_state}",
            data=read_res,
        )

    raw_conv_title = str(read_res.get("conversation_title") or "").strip()
    conv_fp = str(read_res.get("conversation_fingerprint") or "").strip()
    conv_title = raw_conv_title or (
        f"{win_title} (fingerprint-locked)" if (win_title and conv_fp) else win_title
    )

    # 6) Draft contextual reply addressing actual latest output.
    executor._overlay_state("thinking", "Drafting IDE reply", app="Antigravity IDE")
    executor._status("Drafting contextual reply...", "#a855f7")
    draft_res = ide_relay_review.draft_next_prompt(
        read_res,
        project_name=project_hint or win_title,
        user_instruction=reply_instruction,
        memory=executor.memory,
        brain=executor.brain,
        use_llm=True,
        reply_mode="contextual",
        reply_lang=reply_lang,
    )
    draft_text = str(draft_res.get("draft_prompt") or "").strip()
    draft_hash = str(draft_res.get("draft_hash") or "").strip()
    if not draft_res.get("ok") or not draft_text:
        llm_err = str(draft_res.get("llm_error") or draft_res.get("error") or "").strip()
        if not llm_err and getattr(executor.brain, "last_all_failed", False) and hasattr(executor.brain, "format_unavailable_reason"):
            llm_err = str(executor.brain.format_unavailable_reason(reply_lang))
        executor._overlay_state("failed", "IDE draft failed", app="Antigravity IDE")
        executor._status("IDE reply draft failed", "#ef4444")
        return ExecutionResult(
            False,
            f"Could not draft contextual reply for Antigravity: {llm_err or 'no draft produced'}",
            verified=True,
            action_taken="ide_relay_draft_failed",
            data=draft_res,
        )

    # 7) Mandatory 10-step confirm-before-send: NEVER auto-submit from initial utterance.
    pending_reasons: list[str] = ["confirm before sending"]
    if draft_res.get("needs_human"):
        r_list = [str(x) for x in (draft_res.get("reasons") or []) if str(x).strip()]
        pending_reasons.append("; ".join(r_list) if r_list else "review requires human confirmation")
    soft_flags = [str(x) for x in (draft_res.get("soft_flags") or []) if str(x).strip()]
    if soft_flags:
        pending_reasons.append(f"soft flags: {', '.join(soft_flags)}")
    if read_res.get("terminal_like") and not read_res.get("chat_panel_verified"):
        pending_reasons.append("output contains terminal-like cues")
    if read_res.get("used_fallback"):
        pending_reasons.append("used fallback read (chat panel not strictly verified)")
    if not draft_hash:
        pending_reasons.append("missing draft_hash")

    def _trim_wb(s: str, limit: int) -> str:
        t = " ".join((s or "").split()).strip()
        if len(t) <= limit:
            return t
        cut = t[: limit - 3].rsplit(" ", 1)[0].strip()
        return (cut if len(cut) >= limit // 2 else t[: limit - 3].strip()) + "..."

    resp_summary = _trim_wb(str(draft_res.get("done_summary") or read_res.get("summary") or ""), 280)
    # 8) Always show summary + draft and await explicit confirmation before typing/submitting.
    reason_note = "; ".join(pending_reasons)
    preview = _trim_wb(draft_text, 520)
    sum_part = f"Summary: {resp_summary} | " if resp_summary else ""
    msg = (
        f"Antigravity ({conv_title or 'chat'}) — {sum_part}Draft ready ({reason_note}): \"{preview}\" — send karun?"
        if reply_lang == "hinglish"
        else (
            f"Antigravity ({conv_title or 'chat'}) — {sum_part}ड्राफ्ट तैयार है ({reason_note}): \"{preview}\" — भेज दूँ?"
            if reply_lang == "hi"
            else f"Antigravity ({conv_title or 'chat'}) — {sum_part}Draft ready ({reason_note}): \"{preview}\" — send it?"
        )
    )
    executor._overlay_state("confirmation_required", "Confirm IDE reply", app="Antigravity IDE")
    executor._status("Awaiting IDE send confirm", "#f59e0b")
    return ExecutionResult(
        True,
        msg,
        verified=True,
        action_taken="await_ide_send_confirm",
        data={
            "pinned_hwnd": int(chosen_hwnd),
            "conversation_title": raw_conv_title,
            "expected_win_title": win_title,
            "conversation_fingerprint": conv_fp,
            "response_summary": resp_summary,
            "draft_text": draft_text,
            "draft_hash": draft_hash,
            "origin_text": str(intent.raw_text or ""),
            "reasons": pending_reasons,
            "source": str(read_res.get("source") or ""),
            "explicit_send_requested": explicit_send,
        },
    )


def confirm_ide_send(executor: Any, pending: dict[str, Any], *, reply_lang: str = "en") -> ExecutionResult:
    """Send a previously drafted Antigravity IDE reply after re-verifying exact hwnd, title, and draft_hash."""
    from . import ide_relay as _ide_relay_mod

    if executor.killswitch.stopped:
        return ExecutionResult(False, "Stopped by user (Esc x2).", verified=True, action_taken="ide_relay_cancelled")
    if not isinstance(pending, dict):
        return ExecutionResult(False, "No pending Antigravity draft to send.", verified=True, action_taken="ide_relay_blocked")
    try:
        hwnd = int(pending.get("pinned_hwnd") or 0)
    except (TypeError, ValueError):
        hwnd = 0
    draft_text = str(pending.get("draft_text") or "").strip()
    draft_hash = str(pending.get("draft_hash") or "").strip()
    expected_title = str(pending.get("conversation_title") or "").strip()
    expected_win_title = str(pending.get("expected_win_title") or "").strip()
    expected_fp = str(pending.get("conversation_fingerprint") or "").strip()
    if hwnd <= 0 or not draft_text or not draft_hash:
        return ExecutionResult(
            False,
            "Pending Antigravity draft is missing pinned_hwnd, draft_text, or draft_hash.",
            verified=True,
            action_taken="ide_relay_blocked",
        )
    send_res = _ide_relay_mod.send_ide_reply(
        hwnd,
        draft_text,
        draft_hash=draft_hash,
        explicit_send=True,
        expected_title=expected_title,
        expected_win_title=expected_win_title,
        expected_conversation_fingerprint=expected_fp,
        killswitch=executor.killswitch,
    )
    return executor._format_ide_send_result(send_res, conv_title=expected_title or expected_win_title, reply_lang=reply_lang)


def dev_open_error(executor: Any, intent: Intent) -> ExecutionResult:
    """Jump VS Code to the file:line from clipboard/provided error text."""
    from .dev_copilot import extract_error_location, get_active_project, open_in_vscode

    err_txt = str(intent.args.get("error_text") or intent.target or "").strip()
    if not err_txt:
        err_txt = _ex_sym("_read_clipboard_text")()
    repo_p = None
    if executor.memory is not None:
        act = get_active_project(executor.memory)
        if act:
            repo_p = act["path"]
    loc = extract_error_location(err_txt, repo_p)
    if not loc:
        return ExecutionResult(False, "Could not find a file:line location in the error text.", verified=True)
    res = open_in_vscode(loc["path"], int(loc["line"]))
    if not res.get("ok"):
        return ExecutionResult(False, str(res.get("error") or "Could not open VS Code."), verified=True)
    return ExecutionResult(True, f"Opened {res['path']}:{res['line']} in VS Code.", verified=True, action_taken="dev_open_error")
