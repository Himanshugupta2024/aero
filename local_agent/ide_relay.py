"""IDE Prompt Relay — Phase A (hardened in Phase B): strictly read-only response reader.

Safety invariants:
- Everything read from the IDE window is UNTRUSTED DATA (never obeyed as instructions).
- Never clicks Send/Approve/Reject, never types into the IDE, never alters files.
- Checks `is_sensitive_window()` before ANY UIA, clipboard, or OCR read.
- Waits for idle (2 consecutive matching hashes, no Stop/Queued cues) before reading.
- Splits human gates cleanly:
  - hard (`hard_flags`, `state='needs_human'`): real UIA approval buttons, disabled input,
    or explicit gate/permission UI flag.
  - soft (`soft_flags`, does NOT block drafting): text cues ONLY in the trailing prose
    window (after stripping fenced code blocks and inline backticks) framed as a question
    or request to the user. Require one-click confirmation at send time.
- Project window binding: if zero or multiple matching Antigravity windows exist,
  returns `state='ambiguous'`, does nothing, and asks the user.
- `allow_clipboard_copy` stays strictly `False` by default (Copy-button route disabled).
- Redacts secrets before returning or summarizing; NEVER persists full responses in memory.
"""

from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path
from typing import Any, Callable

from .audit import _KV_SECRET_RE, fence_untrusted_text
from .brain import scrub_secrets
from .ide_inspector import _ANTIGRAVITY_PROCS, _IGNORED_TITLES
from .screen_find import capture_window_ocr_text, invoke_ide_last_copy_uia, probe_ide_chat_uia
from .visual_target import is_sensitive_window
from .window_reuse import list_visible_windows

DEFAULT_REVIEW_RULES_PATH = Path(__file__).resolve().parent / "review_rules.toml"

_SPOKEN_SECRET_LITE_RE = re.compile(
    r"(?i)\b(password|passwd|passcode|pin|otp|cvv|api[\s_-]*key|token)\s+(?:is|hai|equals?)\s*\S+"
)
_CODE_BLOCK_RE = re.compile(r"```|(?:\n|^)(?:def |class |import |from \S+ import |function |const |PS [A-Z]:\\|\$\s+)", re.M)
_FENCED_CODE_STRIP_RE = re.compile(r"```[\s\S]*?```|~~~[\s\S]*?~~~")
_INLINE_CODE_STRIP_RE = re.compile(r"`[^`\n]+`")

_DEFAULT_TRAILING_WINDOW = 320
_DEFAULT_ACTION_REQUEST_VERBS = (
    r"run\s+command",
    r"execute\s+command",
    r"approve\s+command",
    r"allow\s+this\s+command",
    r"delete\s+file",
    r"remove\s+file",
    r"confirm\s+delete",
    r"permanently\s+delete",
)
_DEFAULT_SOFT_GATE_PATTERNS = (
    r"\bwaiting\s+for\s+(?:your\s+|user\s+)?(?:approval|confirmation|review|input|reply)\b",
    r"\bpermission\s+required\b",
    r"\bplease\s+confirm\b",
    r"\bstop\s+and\s+wait\b",
    r"\bstopped\s+(?:after|for)\s+(?:step|phase|your\s+review)\b",
    r"\bwould\s+you\s+like\s+me\s+to\s+(?:proceed|continue|run|apply|commit|push|delete)\b",
    r"\bshall\s+i\s+(?:proceed|continue|run|apply|commit|push|delete)\b",
    r"\bshould\s+i\s+(?:proceed|continue|run|apply|commit|push|delete)\b",
    r"\breply\s+[`'\"]?[a-z0-9][a-z0-9 _-]{0,24}[`'\"]?\s+to\s+(?:proceed|continue|start|approve)\b",
)


def load_relay_rules(path: Path | None = None) -> dict[str, Any]:
    """Load `review_rules.toml` via Python stdlib `tomllib` (zero extra deps)."""
    import tomllib

    target = Path(path) if path is not None else DEFAULT_REVIEW_RULES_PATH
    with open(target, "rb") as fh:
        data = tomllib.load(fh)
    return data if isinstance(data, dict) else {}


def redact_relay_text(text: str) -> str:
    """Redact API keys, tokens, key=value secrets, and spoken-secret patterns."""
    out = scrub_secrets(str(text or ""))
    out = _KV_SECRET_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}***", out)
    out = _SPOKEN_SECRET_LITE_RE.sub(lambda m: f"{m.group(1)} is ***", out)
    return out


def _text_hash(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8", errors="ignore")).hexdigest()[:16]


def strip_code_spans(text: str) -> str:
    """Remove fenced code blocks and inline backticks so prose mentions don't cause false cues."""
    out = _FENCED_CODE_STRIP_RE.sub(" ", str(text or ""))
    out = _INLINE_CODE_STRIP_RE.sub(" ", out)
    return out


def _match_title_pattern(title: str, pattern: str) -> bool:
    pat = (pattern or "").strip()
    if not pat:
        return True
    if pat.startswith("re:"):
        try:
            return bool(re.search(pat[3:], title or "", re.I))
        except re.error:
            return False
    return pat.lower() in (title or "").lower()


def resolve_bound_ide_window(
    *,
    windows: list[dict[str, Any]] | None = None,
    project_title_pattern: str = "",
    pinned_hwnd: int | None = None,
) -> tuple[dict[str, Any] | None, str, str, list[str]]:
    """Resolve an unambiguous Antigravity window using optional project pattern / pinned hwnd.

    Returns (window_dict_or_none, status, reason, candidate_titles).
    status in {'ok', 'not_found', 'ambiguous'}.
    """
    wlist = list_visible_windows() if windows is None else list(windows)
    filtered = [
        dict(w)
        for w in wlist
        if str(w.get("title") or "").strip() not in _IGNORED_TITLES
        and "aero control bar" not in str(w.get("title") or "").strip().lower()
        and (
            str(w.get("proc") or "").strip().lower() in _ANTIGRAVITY_PROCS
            or "antigravity" in str(w.get("title") or "").strip().lower()
        )
    ]
    all_titles = [str(w.get("title") or "").strip() for w in filtered]

    if not filtered:
        if project_title_pattern or pinned_hwnd:
            return (
                None,
                "ambiguous",
                "No matching Antigravity IDE window is open for this project binding.",
                [],
            )
        return None, "not_found", "Antigravity window not found.", []

    if pinned_hwnd is not None and int(pinned_hwnd) > 0:
        hit = next((w for w in filtered if int(w.get("hwnd") or 0) == int(pinned_hwnd)), None)
        if hit is None:
            return (
                None,
                "ambiguous",
                f"Pinned window hwnd={int(pinned_hwnd)} is no longer open; please re-bind.",
                all_titles,
            )
        if project_title_pattern and not _match_title_pattern(str(hit.get("title") or ""), project_title_pattern):
            return (
                None,
                "ambiguous",
                f"Pinned window title '{hit.get('title')}' no longer matches project pattern '{project_title_pattern}'.",
                all_titles,
            )
        return hit, "ok", "Matched pinned Antigravity window.", [str(hit.get("title") or "")]

    if project_title_pattern:
        matched = [w for w in filtered if _match_title_pattern(str(w.get("title") or ""), project_title_pattern)]
        m_titles = [str(w.get("title") or "").strip() for w in matched]
        if len(matched) == 1:
            return matched[0], "ok", f"Matched project window pattern '{project_title_pattern}'.", m_titles
        if len(matched) == 0:
            return (
                None,
                "ambiguous",
                f"Zero Antigravity windows matched pattern '{project_title_pattern}'. Please confirm which window to use.",
                all_titles,
            )
        return (
            None,
            "ambiguous",
            f"Multiple ({len(matched)}) Antigravity windows matched '{project_title_pattern}'. Please select one window.",
            m_titles,
        )

    if len(filtered) > 1:
        return (
            None,
            "ambiguous",
            f"Multiple ({len(filtered)}) Antigravity windows are open with no project binding. Please specify a project/title pattern.",
            all_titles,
        )
    return filtered[0], "ok", "Matched single visible Antigravity window.", all_titles


def classify_human_gates(
    probe: dict[str, Any],
    text: str,
    *,
    rules: dict[str, Any] | None = None,
) -> tuple[list[str], list[str]]:
    """Split human gates into `(hard_flags, soft_flags)`.

    - `hard_flags`: real UIA approval buttons, disabled input box, or explicit gate UI.
    - `soft_flags`: text cues ONLY inside the trailing prose window (backticks/code stripped)
      framed as a question or direct request to the user.
    """
    hard_flags: list[str] = []
    soft_flags: list[str] = []

    btns = [str(b).strip() for b in (probe.get("approval_buttons") or ()) if str(b).strip()]
    if btns:
        hard_flags.append(f"Approval button(s) visible: {', '.join(btns[:4])}")
    if bool(probe.get("input_disabled")):
        hard_flags.append("Chat input is disabled (explicit gate/lock UI).")
    if bool(probe.get("explicit_gate_ui")):
        hard_flags.append("Explicit permission/gate UI detected.")

    cfg = rules if rules is not None else {}
    lim_cfg = cfg.get("limits") if isinstance(cfg.get("limits"), dict) else {}
    soft_cfg = cfg.get("soft_gate") if isinstance(cfg.get("soft_gate"), dict) else {}
    trail_chars = max(80, int(lim_cfg.get("trailing_window_chars", _DEFAULT_TRAILING_WINDOW)))
    verb_pats = list(soft_cfg.get("action_request_verbs") or _DEFAULT_ACTION_REQUEST_VERBS)
    gate_pats = list(soft_cfg.get("explicit_gate_patterns") or _DEFAULT_SOFT_GATE_PATTERNS)

    stripped_prose = strip_code_spans(text or "").strip()
    if not stripped_prose:
        return hard_flags, soft_flags

    trailing = stripped_prose[-trail_chars:]
    # Explicit direct gate requests in trailing prose.
    for pat_s in gate_pats:
        try:
            m = re.search(pat_s, trailing, re.I)
        except re.error:
            continue
        if m:
            snippet = " ".join(m.group(0).split())[:48]
            msg = f"Trailing gate cue: '{snippet}'"
            if msg not in soft_flags:
                soft_flags.append(msg)
            break

    # Action verbs like "run command" / "delete file" count ONLY in trailing prose
    # AND framed as a question or direct request to the user (never mid-prose explanations).
    for line in [ln.strip() for ln in trailing.splitlines() if ln.strip()][-4:]:
        is_req = bool(
            line.endswith("?")
            or re.search(
                r"\b(?:shall\s+i|should\s+i|would\s+you\s+like|do\s+you\s+want|can\s+i|may\s+i|please\s+(?:approve|confirm|allow))\b",
                line,
                re.I,
            )
        )
        if not is_req:
            continue
        for vp in verb_pats:
            try:
                if re.search(rf"\b(?:{vp})\b", line, re.I):
                    msg = f"Trailing action request: '{line[:60]}'"
                    if msg not in soft_flags:
                        soft_flags.append(msg)
                    break
            except re.error:
                continue

    return hard_flags, soft_flags


def detect_needs_human(probe: dict[str, Any], text: str) -> tuple[bool, list[str]]:
    """Backward-compatible wrapper returning `(has_hard_gate, hard_flags)`."""
    hard_flags, _soft_flags = classify_human_gates(probe, text)
    return bool(hard_flags), hard_flags


def summarize_response_short(
    text: str,
    *,
    state: str,
    source: str,
    code_blocks: int,
    truncated: bool,
    reasons: list[str],
    soft_flags: list[str] | None = None,
    max_chars: int = 260,
) -> str:
    """Return a short redacted structural summary — NEVER stores or echoes full raw output."""
    clean = " ".join(redact_relay_text(text).split()).strip()
    if state == "needs_human":
        why = "; ".join(reasons[:2]) or "hard UI approval required"
        return f"state=needs_human ({source}): {why}"[:max_chars]
    if state == "ambiguous":
        why = "; ".join(reasons[:2]) or "ambiguous IDE window"
        return f"state=ambiguous ({source}): {why}"[:max_chars]
    if state != "idle" or not clean:
        return f"state={state} ({source}, chars={len(text or '')})"[:max_chars]
    first_snip = clean[:110] + ("..." if len(clean) > 110 else "")
    flags = []
    if code_blocks:
        flags.append(f"code_blocks={code_blocks}")
    if truncated:
        flags.append("truncated=true")
    if soft_flags:
        flags.append(f"soft_flags={len(soft_flags)}")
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
    project_title_pattern: str = "",
    pinned_hwnd: int | None = None,
    project_binding: dict[str, Any] | None = None,
    idle_timeout_s: float = 8.0,
    poll_interval_s: float = 0.4,
    stable_polls: int = 2,
    max_chars: int = 32000,
    allow_clipboard_copy: bool = False,
    allow_ocr_fallback: bool = True,
    rules: dict[str, Any] | None = None,
    killswitch: Any = None,
    uia_probe_fn: Callable[..., dict[str, Any]] | None = None,
    invoke_copy_fn: Callable[..., tuple[bool, str]] | None = None,
    ocr_fn: Callable[..., str] | None = None,
    clipboard_io: tuple[Callable[[], int], Callable[[], tuple[bool, str]], Callable[[str], bool]] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Read the latest completed assistant response from Antigravity IDE (strictly read-only)."""
    ts = round(time.time(), 3)
    bind = project_binding if isinstance(project_binding, dict) else {}
    eff_pattern = str(project_title_pattern or bind.get("window_title_pattern") or bind.get("workspace_pattern") or "").strip()
    eff_hwnd = pinned_hwnd if pinned_hwnd is not None else (int(bind["pinned_hwnd"]) if bind.get("pinned_hwnd") else None)

    win, win_status, win_reason, cand_titles = resolve_bound_ide_window(
        windows=windows,
        project_title_pattern=eff_pattern,
        pinned_hwnd=eff_hwnd,
    )
    if win is None:
        return {
            "ok": False,
            "state": win_status,  # 'not_found' | 'ambiguous'
            "text": "",
            "content_hash": "",
            "truncated": False,
            "source": "none",
            "confidence": 0.0,
            "ts": ts,
            "summary": summarize_response_short(
                "",
                state=win_status,
                source="none",
                code_blocks=0,
                truncated=False,
                reasons=[win_reason],
            ),
            "char_count": 0,
            "code_blocks_detected": 0,
            "waiting_for_approval": False,
            "hard_needs_human": False,
            "hard_flags": [],
            "soft_flags": [],
            "is_streaming": False,
            "reasons": [win_reason],
            "candidate_titles": cand_titles,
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
            "content_hash": "",
            "truncated": False,
            "source": "none",
            "confidence": 0.0,
            "ts": ts,
            "summary": "state=sensitive_blocked (none): Refused reading sensitive window.",
            "char_count": 0,
            "code_blocks_detected": 0,
            "waiting_for_approval": False,
            "hard_needs_human": False,
            "hard_flags": [],
            "soft_flags": [],
            "is_streaming": False,
            "reasons": [f"Sensitive window blocked: {title[:60]}"],
            "candidate_titles": cand_titles,
            "window_title": title,
            "process": proc,
            "hwnd": hwnd,
            "fenced_untrusted_text": "",
        }

    probe_impl = uia_probe_fn or probe_ide_chat_uia
    inv_impl = invoke_copy_fn or invoke_ide_last_copy_uia
    ocr_impl = ocr_fn or capture_window_ocr_text
    loaded_rules = rules
    if loaded_rules is None:
        try:
            loaded_rules = load_relay_rules()
        except Exception:
            loaded_rules = {}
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
                "content_hash": "",
                "truncated": False,
                "source": "none",
                "confidence": 0.0,
                "ts": round(time.time(), 3),
                "summary": "state=cancelled (none): Stopped by killswitch.",
                "char_count": 0,
                "code_blocks_detected": 0,
                "waiting_for_approval": False,
                "hard_needs_human": False,
                "hard_flags": [],
                "soft_flags": [],
                "is_streaming": False,
                "reasons": ["Stopped by killswitch."],
                "candidate_titles": cand_titles,
                "window_title": title,
                "process": proc,
                "hwnd": hwnd,
                "fenced_untrusted_text": "",
            }

        probe = dict(probe_impl(hwnd, max_chars=max_chars) or {}) if hwnd else {"ok": False}
        raw_text = str(probe.get("text") or "")

        # Only HARD UI gates (approval buttons, disabled input, explicit gate UI) halt immediately.
        hard_flags, soft_flags = classify_human_gates(probe, raw_text, rules=loaded_rules)
        if hard_flags:
            redacted = redact_relay_text(raw_text)[:max_chars]
            trunc = bool(probe.get("truncated")) or len(raw_text) > max_chars
            code_n = int(probe.get("copy_code_count") or 0) or len(_CODE_BLOCK_RE.findall(redacted))
            return {
                "ok": True,
                "state": "needs_human",
                "text": redacted,
                "content_hash": _text_hash(redacted),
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
                    reasons=hard_flags,
                    soft_flags=soft_flags,
                ),
                "char_count": len(redacted),
                "code_blocks_detected": code_n,
                "waiting_for_approval": True,
                "hard_needs_human": True,
                "hard_flags": hard_flags,
                "soft_flags": soft_flags,
                "is_streaming": False,
                "reasons": hard_flags + soft_flags,
                "candidate_titles": cand_titles,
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
                "content_hash": "",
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
                "hard_needs_human": False,
                "hard_flags": [],
                "soft_flags": [],
                "is_streaming": True,
                "reasons": busy_reasons or ["Timed out waiting for response to stabilize."],
                "candidate_titles": cand_titles,
                "window_title": title,
                "process": proc,
                "hwnd": hwnd,
                "fenced_untrusted_text": "",
            }
        sleep_fn(max(0.05, float(poll_interval_s)))

    # Reading-strategy order: 1) UIA -> 2) opt-in Copy button (kept False by default) -> 3) OCR degraded fallback.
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
            "content_hash": "",
            "truncated": False,
            "source": source,
            "confidence": 0.0,
            "ts": round(time.time(), 3),
            "summary": "state=empty: No readable response extracted.",
            "char_count": 0,
            "code_blocks_detected": 0,
            "waiting_for_approval": False,
            "hard_needs_human": False,
            "hard_flags": [],
            "soft_flags": [],
            "is_streaming": False,
            "reasons": reasons or ["Empty response."],
            "candidate_titles": cand_titles,
            "window_title": title,
            "process": proc,
            "hwnd": hwnd,
            "fenced_untrusted_text": "",
        }

    # Re-evaluate hard vs soft gates on final chosen text.
    hard_flags, soft_flags = classify_human_gates(probe, chosen_text, rules=loaded_rules)
    state = "needs_human" if hard_flags else "idle"
    reasons.extend(hard_flags)
    reasons.extend(soft_flags)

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
        reasons=hard_flags,
        soft_flags=soft_flags,
    )
    return {
        "ok": True,
        "state": state,
        "text": redacted,
        "content_hash": _text_hash(redacted),
        "truncated": truncated,
        "source": source,
        "confidence": confidence,
        "ts": round(time.time(), 3),
        "summary": summary,
        "char_count": len(redacted),
        "code_blocks_detected": code_count,
        "waiting_for_approval": bool(hard_flags),
        "hard_needs_human": bool(hard_flags),
        "hard_flags": hard_flags,
        "soft_flags": soft_flags,
        "is_streaming": False,
        "reasons": reasons,
        "candidate_titles": cand_titles,
        "window_title": title,
        "process": proc,
        "hwnd": hwnd,
        "fenced_untrusted_text": fence_untrusted_text("IDE_UNTRUSTED_DATA", redacted, max_chars=max(2000, len(redacted))),
    }
