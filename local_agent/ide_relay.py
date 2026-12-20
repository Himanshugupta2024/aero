"""IDE Prompt Relay — Phase A: strictly read-only assistant response reader.

Safety invariants:
- Everything read from the IDE window is UNTRUSTED DATA (never obeyed as instructions).
- Never clicks Send/Approve/Reject, never types into the IDE, never alters files.
- Checks `is_sensitive_window()` before ANY UIA, clipboard, or OCR read.
- Waits for idle (2 consecutive matching hashes, no Stop/Queued cues) before reading.
- Detects approval/permission prompts and immediately returns `state='needs_human'`.
- Redacts secrets before returning or summarizing; NEVER persists full responses in memory.
"""

from __future__ import annotations

import hashlib
import time
from typing import Any, Callable

from .audit import _KV_SECRET_RE, fence_untrusted_text
from .brain import scrub_secrets
from .ide_inspector import find_antigravity_window
from .screen_find import capture_window_ocr_text, invoke_ide_last_copy_uia, probe_ide_chat_uia
from .visual_target import is_sensitive_window

import re

_APPROVAL_TEXT_CUES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("run_command_prompt", re.compile(r"\b(?:run\s+command|execute\s+command|approve\s+command|allow\s+this\s+command)\b", re.I)),
    ("delete_file_prompt", re.compile(r"\b(?:delete\s+file|remove\s+file|confirm\s+delete|permanently\s+delete)\b", re.I)),
    ("waiting_approval", re.compile(r"\b(?:waiting\s+for\s+(?:your\s+|user\s+)?approval|permission\s+required|please\s+confirm|approve\?|proceed\?)\b", re.I)),
    ("review_gate", re.compile(r"\b(?:stop\s+and\s+wait|waiting\s+for\s+(?:your\s+)?(?:review|input|reply)|would\s+you\s+like\s+me\s+to\s+proceed)\b", re.I)),
)
_SPOKEN_SECRET_LITE_RE = re.compile(
    r"(?i)\b(password|passwd|passcode|pin|otp|cvv|api[\s_-]*key|token)\s+(?:is|hai|equals?)\s*\S+"
)
_CODE_BLOCK_RE = re.compile(r"```|(?:\n|^)(?:def |class |import |from \S+ import |function |const |PS [A-Z]:\\|\$\s+)", re.M)


def redact_relay_text(text: str) -> str:
    """Redact API keys, tokens, key=value secrets, and spoken-secret patterns."""
    out = scrub_secrets(str(text or ""))
    out = _KV_SECRET_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}***", out)
    out = _SPOKEN_SECRET_LITE_RE.sub(lambda m: f"{m.group(1)} is ***", out)
    return out


def _text_hash(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8", errors="ignore")).hexdigest()[:16]


def detect_needs_human(probe: dict[str, Any], text: str) -> tuple[bool, list[str]]:
    """Detect whether the IDE is blocked waiting for user approval/confirmation."""
    reasons: list[str] = []
    btns = [str(b).strip() for b in (probe.get("approval_buttons") or ()) if str(b).strip()]
    if btns:
        reasons.append(f"Approval button(s) visible: {', '.join(btns[:4])}")
    for tag, pat in _APPROVAL_TEXT_CUES:
        if pat.search(text or ""):
            reasons.append(f"Approval/gate cue in text: {tag}")
    return bool(reasons), reasons


def summarize_response_short(
    text: str,
    *,
    state: str,
    source: str,
    code_blocks: int,
    truncated: bool,
    reasons: list[str],
    max_chars: int = 260,
) -> str:
    """Return a short redacted structural summary — NEVER stores or echoes full raw output."""
    clean = " ".join(redact_relay_text(text).split()).strip()
    if state == "needs_human":
        why = "; ".join(reasons[:2]) or "user approval required"
        return f"state=needs_human ({source}): {why}"[:max_chars]
    if state != "idle" or not clean:
        return f"state={state} ({source}, chars={len(text or '')})"[:max_chars]
    first_snip = clean[:120] + ("..." if len(clean) > 120 else "")
    flags = []
    if code_blocks:
        flags.append(f"code_blocks={code_blocks}")
    if truncated:
        flags.append("truncated=true")
    flag_s = f" [{', '.join(flags)}]" if flags else ""
    return f"state=idle ({source}, {len(text)} chars){flag_s}: {first_snip}"[:max_chars]


def _win32_clipboard_seq() -> int:
    try:
        import ctypes

        return int(ctypes.windll.user32.GetClipboardSequenceNumber())
    except Exception:
        return -1


def _win32_read_clipboard_text() -> tuple[bool, str]:
    try:
        import win32clipboard  # type: ignore[import-untyped]
        import win32con  # type: ignore[import-untyped]

        win32clipboard.OpenClipboard()
        try:
            if win32clipboard.IsClipboardFormatAvailable(win32con.CF_UNICODETEXT):
                return True, str(win32clipboard.GetClipboardData(win32con.CF_UNICODETEXT) or "")
            return False, ""
        finally:
            win32clipboard.CloseClipboard()
    except Exception:
        return False, ""


def _win32_write_clipboard_text(value: str) -> bool:
    try:
        import win32clipboard  # type: ignore[import-untyped]
        import win32con  # type: ignore[import-untyped]

        win32clipboard.OpenClipboard()
        try:
            win32clipboard.EmptyClipboard()
            win32clipboard.SetClipboardData(win32con.CF_UNICODETEXT, str(value))
            return True
        finally:
            win32clipboard.CloseClipboard()
    except Exception:
        return False


def _try_clipboard_copy_route(
    hwnd: int,
    copy_index: int,
    *,
    invoke_copy_fn: Callable[[int, int], tuple[bool, str]],
    get_seq_fn: Callable[[], int] = _win32_clipboard_seq,
    read_cb_fn: Callable[[], tuple[bool, str]] = _win32_read_clipboard_text,
    write_cb_fn: Callable[[str], bool] = _win32_write_clipboard_text,
    wait_s: float = 1.0,
) -> tuple[bool, str, str]:
    """Invoke last Response actions 'Copy' button, verify sequence change, ALWAYS restore clipboard."""
    had_prev, prev_text = read_cb_fn()
    seq_before = get_seq_fn()
    ok_inv, why = invoke_copy_fn(hwnd, copy_index)
    if not ok_inv:
        return False, "", f"copy_invoke_failed:{why}"
    try:
        deadline = time.monotonic() + max(0.15, float(wait_s))
        copied = ""
        changed = False
        while time.monotonic() <= deadline:
            seq_now = get_seq_fn()
            if seq_before >= 0 and seq_now != seq_before:
                ok_r, val = read_cb_fn()
                if ok_r and val.strip():
                    copied = val
                    changed = True
                    break
            elif seq_before < 0:
                ok_r, val = read_cb_fn()
                if ok_r and val.strip() and val != prev_text:
                    copied = val
                    changed = True
                    break
            time.sleep(0.05)
        if not changed or not copied:
            return False, "", "clipboard_unchanged"
        return True, copied, "ok"
    finally:
        if had_prev:
            write_cb_fn(prev_text)


def read_last_response(
    *,
    windows: list[dict[str, Any]] | None = None,
    idle_timeout_s: float = 8.0,
    poll_interval_s: float = 0.4,
    stable_polls: int = 2,
    max_chars: int = 32000,
    allow_clipboard_copy: bool = False,
    allow_ocr_fallback: bool = True,
    killswitch: Any = None,
    uia_probe_fn: Callable[..., dict[str, Any]] | None = None,
    invoke_copy_fn: Callable[..., tuple[bool, str]] | None = None,
    ocr_fn: Callable[..., str] | None = None,
    clipboard_io: tuple[Callable[[], int], Callable[[], tuple[bool, str]], Callable[[str], bool]] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Read the latest completed assistant response from Antigravity IDE (strictly read-only)."""
    ts = round(time.time(), 3)
    win = find_antigravity_window(windows=windows)
    if win is None:
        return {
            "ok": False,
            "state": "not_found",
            "text": "",
            "truncated": False,
            "source": "none",
            "confidence": 0.0,
            "ts": ts,
            "summary": "state=not_found (none): Antigravity IDE window not open or visible.",
            "char_count": 0,
            "code_blocks_detected": 0,
            "waiting_for_approval": False,
            "is_streaming": False,
            "reasons": ["Antigravity window not found."],
            "window_title": "",
            "process": "",
            "hwnd": 0,
            "fenced_untrusted_text": "",
        }

    hwnd = int(win.get("hwnd") or 0)
    title = str(win.get("title") or "")
    proc = str(win.get("proc") or "")
    if is_sensitive_window(title):
        return {
            "ok": False,
            "state": "sensitive_blocked",
            "text": "",
            "truncated": False,
            "source": "none",
            "confidence": 0.0,
            "ts": ts,
            "summary": "state=sensitive_blocked (none): Refused reading sensitive window.",
            "char_count": 0,
            "code_blocks_detected": 0,
            "waiting_for_approval": False,
            "is_streaming": False,
            "reasons": [f"Sensitive window blocked: {title[:60]}"],
            "window_title": title,
            "process": proc,
            "hwnd": hwnd,
            "fenced_untrusted_text": "",
        }

    probe_impl = uia_probe_fn or probe_ide_chat_uia
    inv_impl = invoke_copy_fn or invoke_ide_last_copy_uia
    ocr_impl = ocr_fn or capture_window_ocr_text
    need_stable = max(2, int(stable_polls))
    deadline = time.monotonic() + max(0.0, float(idle_timeout_s))

    last_hash = ""
    stable_hits = 0
    probe: dict[str, Any] = {}
    raw_text = ""
    busy_reasons: list[str] = []

    while True:
        if killswitch is not None and bool(getattr(killswitch, "stopped", False)):
            return {
                "ok": False,
                "state": "cancelled",
                "text": "",
                "truncated": False,
                "source": "none",
                "confidence": 0.0,
                "ts": round(time.time(), 3),
                "summary": "state=cancelled (none): Stopped by killswitch.",
                "char_count": 0,
                "code_blocks_detected": 0,
                "waiting_for_approval": False,
                "is_streaming": False,
                "reasons": ["Stopped by killswitch."],
                "window_title": title,
                "process": proc,
                "hwnd": hwnd,
                "fenced_untrusted_text": "",
            }

        probe = dict(probe_impl(hwnd, max_chars=max_chars) or {}) if hwnd else {"ok": False}
        raw_text = str(probe.get("text") or "")

        # Immediately return needs_human if an approval/permission gate is detected.
        needs_h, h_reasons = detect_needs_human(probe, raw_text)
        if needs_h:
            redacted = redact_relay_text(raw_text)[:max_chars]
            trunc = bool(probe.get("truncated")) or len(raw_text) > max_chars
            code_n = int(probe.get("copy_code_count") or 0) or len(_CODE_BLOCK_RE.findall(redacted))
            return {
                "ok": True,
                "state": "needs_human",
                "text": redacted,
                "truncated": trunc,
                "source": "uia" if probe.get("ok") and raw_text else "none",
                "confidence": 0.88 if probe.get("ok") else 0.5,
                "ts": round(time.time(), 3),
                "summary": summarize_response_short(
                    redacted,
                    state="needs_human",
                    source="uia" if probe.get("ok") and raw_text else "none",
                    code_blocks=code_n,
                    truncated=trunc,
                    reasons=h_reasons,
                ),
                "char_count": len(redacted),
                "code_blocks_detected": code_n,
                "waiting_for_approval": True,
                "is_streaming": False,
                "reasons": h_reasons,
                "window_title": title,
                "process": proc,
                "hwnd": hwnd,
                "fenced_untrusted_text": fence_untrusted_text("IDE_UNTRUSTED_DATA", redacted, max_chars=max(2000, len(redacted))),
            }

        if not probe.get("ok"):
            break

        is_busy = bool(probe.get("has_stop_cue")) or bool(probe.get("has_queued_cue"))
        cur_hash = _text_hash(raw_text)
        if is_busy:
            busy_reasons = []
            if probe.get("has_stop_cue"):
                busy_reasons.append("Stop/Cancel cue active (streaming).")
            if probe.get("has_queued_cue"):
                busy_reasons.append("Queued messages pending.")
            stable_hits = 0
            last_hash = cur_hash
        else:
            if cur_hash == last_hash and cur_hash:
                stable_hits += 1
            else:
                stable_hits = 1
                last_hash = cur_hash
            if stable_hits >= need_stable:
                break

        if time.monotonic() >= deadline:
            return {
                "ok": False,
                "state": "streaming",
                "text": "",
                "truncated": False,
                "source": "uia",
                "confidence": 0.0,
                "ts": round(time.time(), 3),
                "summary": summarize_response_short(
                    "",
                    state="streaming",
                    source="uia",
                    code_blocks=0,
                    truncated=False,
                    reasons=busy_reasons or ["Timed out waiting for response to settle."],
                ),
                "char_count": 0,
                "code_blocks_detected": 0,
                "waiting_for_approval": False,
                "is_streaming": True,
                "reasons": busy_reasons or ["Timed out waiting for response to stabilize."],
                "window_title": title,
                "process": proc,
                "hwnd": hwnd,
                "fenced_untrusted_text": "",
            }
        sleep_fn(max(0.05, float(poll_interval_s)))

    # Reading-strategy order: 1) UIA -> 2) optional Copy button (clipboard) -> 3) OCR degraded fallback.
    source = "none"
    confidence = 0.0
    truncated = bool(probe.get("truncated"))
    reasons: list[str] = []
    chosen_text = ""
    code_n = int(probe.get("copy_code_count") or 0)

    if probe.get("ok") and raw_text.strip():
        chosen_text = raw_text
        source = "uia"
        confidence = 0.90 if probe.get("bounded_turn") and not probe.get("used_fallback") else 0.78
        if not probe.get("bounded_turn"):
            reasons.append("No 'Response actions' boundary found; used full UIA text slice.")
    elif not probe.get("ok"):
        reasons.append(f"UIA probe unavailable ({probe.get('error') or 'unknown'}).")

    copy_idx = int(probe.get("last_copy_index") if probe.get("last_copy_index") is not None else -1)
    want_clip = allow_clipboard_copy and copy_idx >= 0 and (code_n > 0 or not chosen_text)
    if want_clip:
        get_seq, read_cb, write_cb = clipboard_io or (
            _win32_clipboard_seq,
            _win32_read_clipboard_text,
            _win32_write_clipboard_text,
        )
        ok_cb, cb_text, cb_why = _try_clipboard_copy_route(
            hwnd,
            copy_idx,
            invoke_copy_fn=inv_impl,
            get_seq_fn=get_seq,
            read_cb_fn=read_cb,
            write_cb_fn=write_cb,
        )
        if ok_cb and cb_text.strip():
            chosen_text = cb_text
            source = "clipboard"
            confidence = 0.96
            truncated = len(cb_text) > max_chars
            reasons.append("Upgraded via verified 'Copy' button (clipboard saved & restored).")
        else:
            reasons.append(f"Clipboard copy fallback skipped ({cb_why}).")

    if not chosen_text and allow_ocr_fallback and hwnd:
        ocr_text = str(ocr_impl(hwnd, max_chars=min(8000, max_chars)) or "").strip()
        if ocr_text:
            chosen_text = ocr_text
            source = "ocr"
            confidence = 0.35
            truncated = True
            reasons.append("Degraded OCR fallback (visible area only; may omit scrolled text).")

    if not chosen_text:
        return {
            "ok": False,
            "state": "empty",
            "text": "",
            "truncated": False,
            "source": source,
            "confidence": 0.0,
            "ts": round(time.time(), 3),
            "summary": "state=empty: No readable response extracted.",
            "char_count": 0,
            "code_blocks_detected": 0,
            "waiting_for_approval": False,
            "is_streaming": False,
            "reasons": reasons or ["Empty response."],
            "window_title": title,
            "process": proc,
            "hwnd": hwnd,
            "fenced_untrusted_text": "",
        }

    # Check approval cues once more if upgraded via clipboard/OCR.
    needs_h2, h2_reasons = detect_needs_human(probe, chosen_text)
    state = "needs_human" if needs_h2 else "idle"
    if needs_h2:
        reasons.extend(h2_reasons)

    if len(chosen_text) > max_chars:
        chosen_text = chosen_text[:max_chars]
        truncated = True

    redacted = redact_relay_text(chosen_text)
    code_count = max(code_n, len(_CODE_BLOCK_RE.findall(redacted)))
    summary = summarize_response_short(
        redacted,
        state=state,
        source=source,
        code_blocks=code_count,
        truncated=truncated,
        reasons=reasons,
    )
    return {
        "ok": True,
        "state": state,
        "text": redacted,
        "truncated": truncated,
        "source": source,
        "confidence": confidence,
        "ts": round(time.time(), 3),
        "summary": summary,
        "char_count": len(redacted),
        "code_blocks_detected": code_count,
        "waiting_for_approval": needs_h2,
        "is_streaming": False,
        "reasons": reasons,
        "window_title": title,
        "process": proc,
        "hwnd": hwnd,
        "fenced_untrusted_text": fence_untrusted_text("IDE_UNTRUSTED_DATA", redacted, max_chars=max(2000, len(redacted))),
    }
