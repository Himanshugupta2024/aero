"""WhatsApp messaging and confirmation helpers extracted from local_agent.executor."""

from __future__ import annotations

import difflib
import os
import re
import sys
import time
from typing import Any
from urllib.parse import quote

from aero_core.act.events import OSEvent

from .app_index import ContactStore
from .models import ExecutionResult, Intent
from .screen_find import get_screen_context, read_screen_text, uia_act


def _ex_sym(name: str, default: Any = None) -> Any:
    mod = sys.modules.get(f"{__package__}.executor")
    if mod is None and default is None:
        from . import executor as mod
    return getattr(mod, name, default) if mod is not None else default


_WHATSAPP_LOCK_RE = re.compile(
    r"(?:enter\s+(?:your\s+)?(?:password|passcode|pin)|unlock\s+whatsapp|whatsapp\s+is\s+locked|locked\s+whatsapp)",
    re.I,
)


def send_message(executor: Any, intent: Intent, *, reply_lang: str = "en") -> ExecutionResult:
    channel = str(intent.args.get("channel") or "whatsapp")
    text = str(intent.args.get("text") or "").strip()
    store = ContactStore()
    match = store.resolve(intent.target)

    if channel == "email":
        from .email_drafter import open_email_draft

        res = open_email_draft(
            intent.target,
            text,
            subject=str(intent.args.get("subject") or ""),
            mode=str(intent.args.get("mode") or "mailto"),
            brain=executor.brain,
            reply_lang=reply_lang,
            contact_store=store,
        )
        ok = bool(res.get("ok"))
        executor._status(f"Email draft {'ready' if ok else 'failed'}", "#22c55e" if ok else "#f59e0b")
        if ok:
            executor._pulse_here(f"Email -> {intent.target[:16]}", pulse=True)
        return ExecutionResult(ok, str(res.get("message") or res.get("error") or ""), verified=True, action_taken="email_draft")

    def _confirm_prompt(recipient: str) -> str:
        snippet = (text[:45] + "...") if len(text) > 45 else text
        if reply_lang == "hi":
            return f"क्या '{recipient}' को '{snippet}' भेज दूँ? हाँ या नहीं बोलें।"
        if reply_lang == "hinglish":
            return f"'{recipient}' ko '{snippet}' bhejoon? Haan ya naa bolein."
        return f"Send '{snippet}' to '{recipient}'? Say yes to send or no to cancel."

    fg_info_fn = _ex_sym("_foreground_info")
    fg_anchor_fn = _ex_sym("_foreground_anchor")
    uia_act_fn = _ex_sym("uia_act", uia_act)

    if match:
        contact_name, raw_num = match
        digits = re.sub(r"\D", "", raw_num)
        if len(digits) == 10:
            digits = "91" + digits
        if len(digits) >= 10:
            uri = f"whatsapp://send?phone={digits}&text={quote(text)}"
            before_hwnd, before_title = fg_info_fn()
            os.startfile(uri)  # noqa: S606
            executor._wait_foreground_change(before_hwnd, before_title, timeout_s=3.5)
            ready_ok, ready_state = executor._wait_whatsapp_unlocked_and_ready(reply_lang=reply_lang, timeout_s=30.0)
            if not ready_ok:
                return executor._whatsapp_wait_failure_result(ready_state, reply_lang=reply_lang)
            ax, ay = fg_anchor_fn()
            executor._glide_overlay(ax, ay, label=f"WhatsApp -> {contact_name.title()[:14]}")
            executor._status(f"Confirm send -> {contact_name.title()}", "#f59e0b")
            return ExecutionResult(
                True,
                _confirm_prompt(contact_name),
                verified=True,
                action_taken="await_send_confirm",
            )

    # Contact missing from local book: open/focus WhatsApp Desktop, wait for unlock/UI, search by name, and draft text safely.
    before_hwnd, before_title = fg_info_fn()
    if "whatsapp" not in before_title.lower():
        os.startfile("whatsapp:")  # noqa: S606
        changed, new_title = executor._wait_foreground_change(before_hwnd, before_title, timeout_s=4.5)
    else:
        changed, new_title = True, before_title

    fg_hwnd, fg_title = fg_info_fn()
    if "whatsapp" in (fg_title or new_title).lower():
        ready_ok, ready_state = executor._wait_whatsapp_unlocked_and_ready(reply_lang=reply_lang, timeout_s=30.0)
        if not ready_ok:
            return executor._whatsapp_wait_failure_result(ready_state, reply_lang=reply_lang)
        ax, ay = fg_anchor_fn()
        executor._glide_overlay(ax, ay, label=f"Search WhatsApp: {intent.target[:14]}")
        # Prefer native UIA search box ("Search or start a new chat") before blind Ctrl+F fallback.
        u_search = uia_act_fn("Search or start a new chat", action="value", value=intent.target, timeout_s=1.5)
        if u_search is not None:
            ok_pat, sx, sy, _s_detail = u_search
            executor._glide_overlay(sx, sy, label=f"Search: {intent.target[:14]}")
            if not ok_pat:
                executor.smooth_move_to(sx, sy, label=f"Search: {intent.target[:14]}")
                clk = executor._click_at(sx, sy, "left", 1, detail="WhatsApp search")
                if not clk.ok:
                    return clk
                time.sleep(0.08)
                if executor._press_combo("control+a").ok:
                    time.sleep(0.08)
                err = executor._post_safe(OSEvent("unicode", text=intent.target))
                if err:
                    return ExecutionResult(False, err, verified=True)
        else:
            for combo_or_step in ("control+f", "control+a"):
                if executor._press_combo(combo_or_step).ok:
                    time.sleep(0.18)
            err = executor._post_safe(OSEvent("unicode", text=intent.target))
            if err:
                return ExecutionResult(False, err, verified=True)
        time.sleep(0.95)
        executor._press_combo("return")
        time.sleep(0.45)
        if not executor._whatsapp_header_matches(intent.target):
            executor._status(f"Chat mismatch: {intent.target[:16]}", "#ef4444")
            if reply_lang == "hi":
                ab_msg = f"व्हाट्सएप में '{intent.target}' की चैट कन्फर्म नहीं हुई, इसलिए मैसेज टाइप या भेजा नहीं गया।"
            elif reply_lang == "hinglish":
                ab_msg = f"WhatsApp me '{intent.target}' ki chat verify nahi hui, isliye message type ya send nahi kiya."
            else:
                ab_msg = f"Could not verify WhatsApp chat header for '{intent.target}' — did not type or send message."
            return ExecutionResult(False, ab_msg, verified=True, action_taken="send_abort")
        if text:
            err = executor._post_safe(OSEvent("unicode", text=text))
            if err:
                return ExecutionResult(False, err, verified=True)
        executor._glide_overlay(ax, ay, label=f"Confirm -> {intent.target[:14]}")
        executor._status(f"Confirm send -> {intent.target[:16]}", "#f59e0b")
        return ExecutionResult(
            True,
            _confirm_prompt(intent.target),
            verified=True,
            action_taken="await_send_confirm",
        )

    executor._pulse_here(f"WhatsApp ({intent.target[:14]})", pulse=True)
    executor._status(f"Add number for {intent.target}", "#f59e0b")
    return ExecutionResult(
        True,
        f"Opened WhatsApp Desktop. Save number once via 'add contact {intent.target} 91XXXXXXXXXX' for direct chat draft.",
        verified=False,
        action_taken="send_message",
    )


def whatsapp_screen_state(executor: Any) -> str:
    """Classify active WhatsApp view locally (0 VRAM) -> 'locked' | 'ready' | 'loading'."""
    get_ctx_fn = _ex_sym("get_screen_context", get_screen_context)
    ocr_screen_fn = _ex_sym("read_screen_text", read_screen_text)
    labels: list[str] = []
    try:
        _, ui_labels = get_ctx_fn(max_labels=40, timeout_s=1.2)
        labels = [str(x) for x in (ui_labels or [])]
    except Exception:
        labels = []
    joined = " ".join(labels).lower()
    if any(tok in joined for tok in ("search or start a new chat", "type a message", "new chat", "archived")):
        return "ready"
    m_ui = executor._WHATSAPP_LOCK_RE.search(joined)
    if m_ui:
        executor._last_wa_lock_hint = m_ui.group(0)[:40]
        return "locked"
    try:
        _, ocr_text = ocr_screen_fn(max_chars=550)
        ocr_low = (ocr_text or "").lower()
        if any(tok in ocr_low for tok in ("search or start", "type a message", "new chat")):
            return "ready"
        m_ocr = executor._WHATSAPP_LOCK_RE.search(ocr_low)
        if m_ocr:
            executor._last_wa_lock_hint = m_ocr.group(0)[:40]
            return "locked"
    except Exception:
        pass
    return "loading"


def wait_whatsapp_unlocked_and_ready(executor: Any, *, reply_lang: str = "en", timeout_s: float = 30.0) -> tuple[bool, str]:
    """Pause cleanly if WhatsApp App Lock is shown, waiting for manual unlock (never handles passwords)."""
    t0 = time.monotonic()
    deadline = t0 + max(3.0, float(timeout_s))
    load_deadline = t0 + 6.0
    announced_lock = False
    while True:
        if executor.killswitch.stopped:
            return False, "stopped"
        state = executor._whatsapp_screen_state()
        if state == "ready":
            return True, "ready"
        if state == "locked":
            if not announced_lock:
                announced_lock = True
                msg = (
                    "व्हाट्सएप लॉक है — कृपया अनलॉक करें, मैं मैसेज ड्राफ्ट करने के लिए इंतज़ार कर रहा हूँ।"
                    if reply_lang == "hi"
                    else (
                        "WhatsApp locked hai — please unlock karo, main message draft karne ke liye wait kar raha hoon."
                        if reply_lang == "hinglish"
                        else "WhatsApp is locked — please unlock it and I'll continue drafting your message."
                    )
                )
                hint_lbl = getattr(executor, "_last_wa_lock_hint", "")
                tag = f" ({hint_lbl})" if hint_lbl else ""
                print(f"[WhatsApp]{tag} {msg}", flush=True)
                executor._status("WhatsApp locked — unlock to continue", "#f59e0b")
                if executor.notify_fn is not None:
                    try:
                        executor.notify_fn(msg, reply_lang)
                    except Exception:
                        pass
            if time.monotonic() >= deadline:
                return False, "locked_timeout"
        else:
            # Unlocked or still initializing WebView2; cap loading wait so search fallback still runs cleanly.
            if (not announced_lock) and time.monotonic() >= load_deadline:
                return True, "ready"
            if announced_lock and time.monotonic() >= deadline:
                return False, "locked_timeout"
        time.sleep(0.8)


def whatsapp_wait_failure_result(executor: Any, state: str, *, reply_lang: str = "en") -> ExecutionResult:
    if state == "stopped":
        return ExecutionResult(False, "Stopped while waiting for WhatsApp unlock (Esc x2).", verified=True, action_taken="send_abort")
    if reply_lang == "hi":
        msg = "व्हाट्सएप अभी भी लॉक है — अनलॉक करने के बाद दोबारा बोलें।"
    elif reply_lang == "hinglish":
        msg = "WhatsApp abhi bhi locked hai — unlock karne ke baad dobara bolein."
    else:
        msg = "WhatsApp is still locked — unlock it and ask again when ready."
    executor._status("WhatsApp still locked", "#f59e0b")
    return ExecutionResult(False, msg, verified=True, action_taken="whatsapp_locked")


def whatsapp_header_matches(target: str) -> bool:
    """Verify the opened WhatsApp chat header (UIA labels, then OCR top lines) contains target before drafting."""
    get_ctx_fn = _ex_sym("get_screen_context", get_screen_context)
    ocr_screen_fn = _ex_sym("read_screen_text", read_screen_text)
    tokens = [t for t in re.findall(r"[a-z0-9]+", (target or "").lower()) if len(t) >= 2]
    if not tokens:
        return False

    def _text_matches(candidate: str) -> bool:
        c_low = candidate.lower()
        if any(skip in c_low for skip in ("search or start", "start a new chat", "type a message", "message box")):
            return False
        c_words = re.findall(r"[a-z0-9]+", c_low)
        for tok in tokens:
            if tok in c_low:
                continue
            if not any(difflib.SequenceMatcher(None, tok, w).ratio() >= 0.78 for w in c_words):
                return False
        return True

    try:
        _, ui_labels = get_ctx_fn(max_labels=24, timeout_s=1.4)
        for lbl in ui_labels:
            if "(edit)" in lbl.lower():
                continue
            if _text_matches(lbl):
                return True
    except Exception:
        pass
    try:
        _, ocr_text = ocr_screen_fn(max_chars=650)
        for line in (ocr_text or "").splitlines()[:10]:
            if _text_matches(line):
                return True
    except Exception:
        pass
    return False


def confirm_whatsapp_send(executor: Any, recipient: str = "", *, reply_lang: str = "en") -> ExecutionResult:
    """Press Enter ONLY after confirming real WhatsApp Desktop process is foreground (never title-only)."""
    from .screen_find import _hwnd_title_and_proc

    fg_info_fn = _ex_sym("_foreground_info")
    _WA_PROCS = frozenset({"whatsapp.exe", "whatsapp.root.exe"})

    def _is_real_wa_fg() -> tuple[bool, str]:
        fg_h, fg_t = fg_info_fn()
        if not fg_h or "whatsapp" not in fg_t.lower():
            return False, fg_t
        _lt, live_proc = _hwnd_title_and_proc(int(fg_h))
        return live_proc.strip().lower() in _WA_PROCS, fg_t

    is_wa, fg_title = _is_real_wa_fg()
    if not is_wa:
        focus_it = Intent(
            "focus_app",
            target="WhatsApp",
            args={"process_names": ["WhatsApp.exe", "WhatsApp.Root.exe"]},
            raw_text="focus WhatsApp",
        )
        executor._focus_app(focus_it)
        time.sleep(0.25)
        is_wa, fg_title = _is_real_wa_fg()
    if not is_wa:
        executor._overlay_state("blocked", "WhatsApp not verified", app="WhatsApp")
        executor._status("WhatsApp not focused — kept draft", "#f59e0b")
        if reply_lang == "hi":
            msg = "व्हाट्सएप सामने नहीं है, इसलिए मैसेज नहीं भेजा।"
        elif reply_lang == "hinglish":
            msg = "WhatsApp samne nahi hai, isliye message nahi bheja."
        else:
            msg = "WhatsApp is not active — kept draft safely without sending."
        return ExecutionResult(False, msg, verified=True, action_taken="send_cancelled")

    res = executor._press_combo("return")
    if not res.ok:
        return res
    who = recipient or "contact"
    executor._overlay_state("completed", f"Sent -> {who[:18]}", app="WhatsApp")
    executor._status(f"Sent -> {who[:20]}", "#22c55e")
    executor._pulse_here(f"Sent -> {who[:14]}", pulse=True)
    if reply_lang == "hi":
        msg = f"'{who}' को मैसेज भेज दिया है।"
    elif reply_lang == "hinglish":
        msg = f"'{who}' ko message bhej diya hai."
    else:
        msg = f"Sent message to '{who}'."
    return ExecutionResult(True, msg, verified=True, action_taken="send_confirmed")
