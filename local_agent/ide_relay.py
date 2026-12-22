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
from .ide_inspector import _ANTIGRAVITY_PROCS, _IGNORED_TITLES, _TERMINAL_CUE_RE
from .screen_find import (
    _hwnd_title_and_proc,
    capture_window_ocr_text,
    invoke_ide_last_copy_uia,
    probe_ide_chat_uia,
    restore_clipboard_state,
    snapshot_clipboard_state,
    write_ide_chat_input,
)
from .visual_target import is_sensitive_window
from .window_reuse import focus_and_restore, list_visible_windows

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


def _is_terminal_like(text: str) -> bool:
    """Return True when extracted text is predominantly terminal/shell output rather than chat prose."""
    lines = [ln.strip() for ln in str(text or "").splitlines() if ln.strip()]
    if not lines:
        return False
    hits = sum(1 for ln in lines if _TERMINAL_CUE_RE.search(ln))
    if hits >= 2:
        return True
    if hits >= 1 and len(lines) <= 4 and (hits / len(lines)) >= 0.5:
        return True
    return (hits / len(lines)) >= 0.35


def _get_foreground_hwnd() -> int:
    try:
        import ctypes

        return int(ctypes.windll.user32.GetForegroundWindow())
    except Exception:
        return 0


def resolve_bound_ide_window(
    *,
    windows: list[dict[str, Any]] | None = None,
    project_title_pattern: str = "",
    pinned_hwnd: int | None = None,
) -> tuple[dict[str, Any] | None, str, str, list[str]]:
    """Resolve an unambiguous Antigravity window strictly by process identity (never title-only).

    Returns (window_dict_or_none, status, reason, candidate_titles).
    status in {'ok', 'not_found', 'ambiguous'}.
    """
    wlist = list_visible_windows() if windows is None else list(windows)
    filtered: list[dict[str, Any]] = []
    for w in wlist:
        w_title = str(w.get("title") or "").strip()
        if w_title in _IGNORED_TITLES or "aero control bar" in w_title.lower():
            continue
        w_proc = str(w.get("proc") or "").strip().lower()
        if w_proc not in _ANTIGRAVITY_PROCS:
            continue
        w_hwnd = int(w.get("hwnd") or 0)
        if windows is None and w_hwnd > 0:
            # Re-verify live HWND process identity before trusting enumerated entry.
            _live_t, live_proc = _hwnd_title_and_proc(w_hwnd)
            if live_proc not in _ANTIGRAVITY_PROCS:
                continue
        filtered.append(dict(w))
    distinct_procs = {str(w.get("proc") or "").strip().lower() for w in filtered}
    if len(distinct_procs) > 1:
        # Side-by-side Antigravity IDE.exe (v2.10) vs Antigravity.exe (v2.42):
        # strictly prefer Antigravity IDE.exe unless the caller explicitly asked for
        # antigravity.exe via pattern or pinned its exact HWND.
        pat_low = (project_title_pattern or "").strip().lower()
        explicit_alt_pat = "antigravity.exe" in pat_low
        pinned_alt = (
            pinned_hwnd is not None
            and int(pinned_hwnd) > 0
            and any(
                int(w.get("hwnd") or 0) == int(pinned_hwnd)
                and str(w.get("proc") or "").strip().lower() == "antigravity.exe"
                for w in filtered
            )
        )
        if not explicit_alt_pat and not pinned_alt:
            ide_only = [w for w in filtered if str(w.get("proc") or "").strip().lower() == "antigravity ide.exe"]
            if ide_only:
                filtered = ide_only
                distinct_procs = {"antigravity ide.exe"}
    if len(distinct_procs) > 1:
        all_titles = [
            f"[{str(w.get('proc') or '').strip()}] {str(w.get('title') or '').strip()}"
            for w in filtered
        ]
    else:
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
    snip_limit = min(220, max(120, max_chars - 40))
    if len(clean) > snip_limit:
        cut = clean[:snip_limit].rsplit(" ", 1)[0].strip()
        first_snip = (cut if len(cut) >= int(snip_limit * 0.6) else clean[:snip_limit]) + "..."
    else:
        first_snip = clean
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
    use_win32_snap = read_cb_fn is _win32_read_clipboard_text and write_cb_fn is _win32_write_clipboard_text
    cb_snap = snapshot_clipboard_state() if use_win32_snap else None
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
        if cb_snap is not None and cb_snap.get("ok"):
            restore_clipboard_state(cb_snap)
        elif had_prev:
            write_cb_fn(prev_text)
        else:
            write_cb_fn("")


def compute_conversation_fingerprint(
    hwnd: int,
    *,
    proc: str = "",
    window_title: str = "",
    conversation_title: str = "",
    text: str = "",
    response_actions_count: int = 0,
) -> str:
    """Compute a stable conversation-identity anchor (protects empty conversation_title sessions)."""
    norm_txt = " ".join(str(text or "").split()).strip().lower()
    head = norm_txt[:160]
    tail = norm_txt[-160:] if len(norm_txt) > 160 else norm_txt
    payload = "|".join(
        (
            str(int(hwnd or 0)),
            str(proc or "").strip().lower(),
            str(window_title or "").strip().lower(),
            str(conversation_title or "").strip().lower(),
            str(int(response_actions_count or 0)),
            head,
            tail,
        )
    )
    return hashlib.sha256(payload.encode("utf-8", errors="ignore")).hexdigest()[:20]


def _empty_probe_fields(
    probe: dict[str, Any] | None = None,
    *,
    terminal_like: bool = False,
    is_stale: bool = False,
    used_fallback: bool | None = None,
    conversation_fingerprint: str = "",
) -> dict[str, Any]:
    p = probe if isinstance(probe, dict) else {}
    return {
        "has_input_box": bool(p.get("has_input_box")),
        "response_actions_count": int(p.get("response_actions_count") or 0),
        "user_turn_count": int(p.get("user_turn_count") or 0),
        "used_fallback": bool(p.get("used_fallback")) if used_fallback is None else bool(used_fallback),
        "conversation_title": str(p.get("conversation_title") or ""),
        "conversation_fingerprint": str(conversation_fingerprint or ""),
        "chat_panel_verified": bool(p.get("chat_panel_verified")),
        "terminal_like": bool(terminal_like),
        "is_stale": bool(is_stale),
    }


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
    baseline_hash: str = "",
    min_response_actions_count: int = 0,
    ensure_foreground: bool = True,
    rules: dict[str, Any] | None = None,
    killswitch: Any = None,
    uia_probe_fn: Callable[..., dict[str, Any]] | None = None,
    invoke_copy_fn: Callable[..., tuple[bool, str]] | None = None,
    ocr_fn: Callable[..., str] | None = None,
    clipboard_io: tuple[Callable[[], int], Callable[[], tuple[bool, str]], Callable[[str], bool]] | None = None,
    foreground_fn: Callable[[], int] | None = None,
    focus_fn: Callable[[int], bool] | None = None,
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
            **_empty_probe_fields(),
        }

    hwnd = int(win.get("hwnd") or 0)
    title = str(win.get("title") or "")
    proc = str(win.get("proc") or "")
    if is_sensitive_window(title, process_name=proc):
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
            **_empty_probe_fields(),
        }

    # Verify foreground matches pinned Antigravity HWND when using real Win32 helpers (or explicit foreground_fn).
    use_real_fg = (uia_probe_fn is None and ocr_fn is None) or (foreground_fn is not None)
    if ensure_foreground and use_real_fg and hwnd:
        fg_get = foreground_fn or _get_foreground_hwnd
        do_focus = focus_fn or focus_and_restore
        cur_fg = int(fg_get() or 0)
        if cur_fg != hwnd:
            do_focus(hwnd)
            sleep_fn(0.15)
            cur_fg = int(fg_get() or 0)
        if cur_fg != hwnd:
            why_fg = f"Target Antigravity window hwnd={hwnd} is not foreground (active={cur_fg}); refusing to read unrelated window."
            return {
                "ok": False,
                "state": "not_foreground",
                "text": "",
                "content_hash": "",
                "truncated": False,
                "source": "none",
                "confidence": 0.0,
                "ts": round(time.time(), 3),
                "summary": "state=not_foreground (none): Antigravity window is not in foreground.",
                "char_count": 0,
                "code_blocks_detected": 0,
                "waiting_for_approval": False,
                "hard_needs_human": False,
                "hard_flags": [],
                "soft_flags": [],
                "is_streaming": False,
                "reasons": [why_fg],
                "candidate_titles": cand_titles,
                "window_title": title,
                "process": proc,
                "hwnd": hwnd,
                "fenced_untrusted_text": "",
                **_empty_probe_fields(),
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
    eff_baseline = str(baseline_hash or "").strip()
    eff_min_ra = max(0, int(min_response_actions_count or 0))

    last_hash = ""
    stable_hits = 0
    probe: dict[str, Any] = {}
    raw_text = ""
    busy_reasons: list[str] = []
    last_err = ""
    same_err_hits = 0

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
                **_empty_probe_fields(probe),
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
                **_empty_probe_fields(probe, terminal_like=_is_terminal_like(redacted)),
            }

        if not probe.get("ok"):
            err = str(probe.get("error") or "unknown")
            if err == last_err:
                same_err_hits += 1
            else:
                last_err = err
                same_err_hits = 1
            # Retry transient/booting probe failures until idle_timeout_s; break early only on explicit non-booting errors.
            if err == "uia_unavailable" or (same_err_hits >= 3 and err not in {"root_null", "empty_uia_probe"}):
                break
            if time.monotonic() >= deadline:
                break
            sleep_fn(max(0.05, float(poll_interval_s)))
            continue

        last_err = ""
        same_err_hits = 0
        is_busy = bool(probe.get("has_stop_cue")) or bool(probe.get("has_queued_cue"))
        cur_hash = _text_hash(raw_text)
        cur_red_hash = _text_hash(redact_relay_text(raw_text[:max_chars])) if eff_baseline else ""
        cur_ra = int(probe.get("response_actions_count") or 0)
        still_stale = bool(
            (eff_baseline and cur_red_hash == eff_baseline)
            or (eff_min_ra > 0 and cur_ra < eff_min_ra)
        )
        if is_busy:
            busy_reasons = []
            if probe.get("has_stop_cue"):
                busy_reasons.append("Stop/Cancel cue active (streaming).")
            if probe.get("has_queued_cue"):
                busy_reasons.append("Queued messages pending.")
            stable_hits = 0
            last_hash = cur_hash
        elif still_stale and time.monotonic() < deadline:
            busy_reasons = ["Waiting for a newer response than baseline."]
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
            if still_stale:
                break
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
                **_empty_probe_fields(probe),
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
            **_empty_probe_fields(probe),
        }

    # Re-evaluate hard vs soft gates on final chosen text.
    hard_flags, soft_flags = classify_human_gates(probe, chosen_text, rules=loaded_rules)
    reasons.extend(hard_flags)
    reasons.extend(soft_flags)

    if len(chosen_text) > max_chars:
        chosen_text = chosen_text[:max_chars]
        truncated = True

    redacted = redact_relay_text(chosen_text)
    content_hash = _text_hash(redacted)
    term_like = _is_terminal_like(redacted)
    used_fb = bool(probe.get("used_fallback")) or source == "ocr"
    chat_verified = bool(probe.get("chat_panel_verified"))
    resp_actions_n = int(probe.get("response_actions_count") or 0)
    code_count = max(code_n, len(_CODE_BLOCK_RE.findall(redacted)))

    # Never mistake unverified terminal output for Antigravity chat output.
    if term_like and not chat_verified:
        t_msg = "Extracted text appears to be terminal output rather than verified Antigravity chat."
        reasons.append(t_msg)
        return {
            "ok": False,
            "state": "terminal_detected",
            "text": "",
            "content_hash": content_hash,
            "truncated": truncated,
            "source": source,
            "confidence": 0.0,
            "ts": round(time.time(), 3),
            "summary": f"state=terminal_detected ({source}): {t_msg}"[:260],
            "char_count": 0,
            "code_blocks_detected": code_count,
            "waiting_for_approval": False,
            "hard_needs_human": False,
            "hard_flags": hard_flags,
            "soft_flags": soft_flags,
            "is_streaming": False,
            "reasons": reasons,
            "candidate_titles": cand_titles,
            "window_title": title,
            "process": proc,
            "hwnd": hwnd,
            "fenced_untrusted_text": "",
            **_empty_probe_fields(probe, terminal_like=True, is_stale=False, used_fallback=used_fb),
        }

    # Stale response detection (matches previous baseline hash or below min response_actions_count).
    stale_reasons: list[str] = []
    if eff_baseline and content_hash == eff_baseline:
        stale_reasons.append("Response hash matches previous baseline (stale response).")
    if eff_min_ra > 0 and resp_actions_n < eff_min_ra:
        stale_reasons.append(f"Response actions count ({resp_actions_n}) < required ({eff_min_ra}).")
    if stale_reasons:
        reasons.extend(stale_reasons)
        return {
            "ok": False,
            "state": "stale",
            "text": redacted,
            "content_hash": content_hash,
            "truncated": truncated,
            "source": source,
            "confidence": confidence,
            "ts": round(time.time(), 3),
            "summary": f"state=stale ({source}): {stale_reasons[0]}"[:260],
            "char_count": len(redacted),
            "code_blocks_detected": code_count,
            "waiting_for_approval": False,
            "hard_needs_human": False,
            "hard_flags": hard_flags,
            "soft_flags": soft_flags,
            "is_streaming": False,
            "reasons": reasons,
            "candidate_titles": cand_titles,
            "window_title": title,
            "process": proc,
            "hwnd": hwnd,
            "fenced_untrusted_text": fence_untrusted_text("IDE_UNTRUSTED_DATA", redacted, max_chars=max(2000, len(redacted))),
            **_empty_probe_fields(probe, terminal_like=term_like, is_stale=True, used_fallback=used_fb),
        }

    state = "needs_human" if hard_flags else "idle"
    conv_fp = compute_conversation_fingerprint(
        hwnd,
        proc=proc,
        window_title=title,
        conversation_title=str(probe.get("conversation_title") or ""),
        text=redacted,
        response_actions_count=int(probe.get("response_actions_count") or 0),
    )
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
        "content_hash": content_hash,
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
        **_empty_probe_fields(
            probe,
            terminal_like=term_like,
            is_stale=False,
            used_fallback=used_fb,
            conversation_fingerprint=conv_fp,
        ),
    }


def verify_ide_submission(
    pinned_hwnd: int,
    text: str,
    *,
    prev_user_turn_count: int = 0,
    expected_title: str = "",
    expected_win_title: str = "",
    probe_fn: Callable[..., dict[str, Any]] | None = None,
    timeout_s: float = 3.0,
    poll_interval_s: float = 0.25,
    killswitch: Any = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Verify submitted message cleared the input and matches live window/conversation identity."""
    target_hwnd = int(pinned_hwnd or 0)
    use_real_probe = probe_fn is None
    probe_impl = probe_fn or probe_ide_chat_uia
    norm_prefix = " ".join(str(text or "").split()).strip()[:28].lower()
    exp_low = expected_title.strip().lower()
    exp_win_low = expected_win_title.strip().lower()
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    last_probe: dict[str, Any] = {}
    last_reason = "submit_not_confirmed"
    while True:
        if killswitch is not None and bool(getattr(killswitch, "stopped", False)):
            return {"verified": False, "cancelled": True, "reason": "killswitch", "probe": last_probe}
        last_probe = dict(probe_impl(target_hwnd) or {})
        if last_probe.get("ok"):
            live_win = ""
            live_proc = ""
            if use_real_probe:
                live_win, live_proc = _hwnd_title_and_proc(target_hwnd)
            raw_probe_hwnd = last_probe.get("hwnd")
            if raw_probe_hwnd not in (None, "", 0):
                try:
                    if int(raw_probe_hwnd) != target_hwnd:
                        return {"verified": False, "cancelled": False, "reason": "hwnd_mismatch", "probe": last_probe}
                except (TypeError, ValueError):
                    return {"verified": False, "cancelled": False, "reason": "hwnd_mismatch", "probe": last_probe}
            probe_proc = str(last_probe.get("process") or live_proc or "").strip().lower()
            if probe_proc and probe_proc not in _ANTIGRAVITY_PROCS:
                return {"verified": False, "cancelled": False, "reason": "process_mismatch", "probe": last_probe}
            conv_title = str(last_probe.get("conversation_title") or "").strip()
            # Never fall back to caller's expected_win_title — require live observed window_title.
            probe_win = str(last_probe.get("window_title") or live_win or "").strip()
            if use_real_probe and probe_win and is_sensitive_window(probe_win):
                return {"verified": False, "cancelled": False, "reason": "sensitive_blocked", "probe": last_probe}
            if exp_win_low:
                if not probe_win:
                    last_reason = "window_title_missing"
                    if time.monotonic() >= deadline:
                        return {"verified": False, "cancelled": False, "reason": last_reason, "probe": last_probe}
                    sleep_fn(max(0.05, float(poll_interval_s)))
                    continue
                if exp_win_low not in probe_win.lower():
                    return {"verified": False, "cancelled": False, "reason": "window_title_mismatch", "probe": last_probe}
            if exp_low:
                if conv_title:
                    if exp_low not in conv_title.lower():
                        return {"verified": False, "cancelled": False, "reason": "conversation_title_mismatch", "probe": last_probe}
                else:
                    if not probe_win:
                        last_reason = "window_title_missing"
                        if time.monotonic() >= deadline:
                            return {"verified": False, "cancelled": False, "reason": last_reason, "probe": last_probe}
                        sleep_fn(max(0.05, float(poll_interval_s)))
                        continue
                    if exp_low not in probe_win.lower():
                        return {"verified": False, "cancelled": False, "reason": "conversation_title_missing", "probe": last_probe}
            input_cleared = int(last_probe.get("input_value_len") or 0) == 0
            turn_adv = int(last_probe.get("user_turn_count") or 0) > int(prev_user_turn_count or 0)
            streaming = bool(last_probe.get("has_stop_cue"))
            probe_txt = " ".join(str(last_probe.get("text") or "").split()).lower()
            prefix_seen = bool(norm_prefix and norm_prefix in probe_txt)
            if not conv_title:
                # Without a conversation_title, require live window_title AND input_cleared AND visible prefix.
                if not probe_win:
                    last_reason = "window_title_missing"
                elif input_cleared and prefix_seen:
                    return {"verified": True, "cancelled": False, "reason": "ok_win_title_prefix", "probe": last_probe}
                else:
                    last_reason = "submit_not_confirmed"
            elif input_cleared and (turn_adv or prefix_seen or streaming):
                return {"verified": True, "cancelled": False, "reason": "ok", "probe": last_probe}
            else:
                last_reason = "submit_not_confirmed"
        if time.monotonic() >= deadline:
            return {"verified": False, "cancelled": False, "reason": last_reason, "probe": last_probe}
        sleep_fn(max(0.05, float(poll_interval_s)))


def send_ide_reply(
    pinned_hwnd: int,
    text: str,
    *,
    draft_hash: str = "",
    explicit_send: bool = False,
    expected_title: str = "",
    expected_win_title: str = "",
    expected_conversation_fingerprint: str = "",
    allow_replace: bool = False,
    killswitch: Any = None,
    write_fn: Callable[..., dict[str, Any]] | None = None,
    probe_fn: Callable[..., dict[str, Any]] | None = None,
    foreground_fn: Callable[[], int] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    verify_timeout_s: float = 3.0,
) -> dict[str, Any]:
    """Fail-closed Antigravity-only reply sender with post-submit verification.

    Returns exact honest state:
      {"ok", "state": "sent_verified"|"sent_unverified"|"typed_only"|"blocked"|"cancelled"|"failed",
       "verified", "typed", "submitted", "hwnd", "conversation_title", "error"}
    """
    target_hwnd = int(pinned_hwnd or 0)
    payload_text = str(text or "")

    def _out(
        ok: bool,
        state: str,
        *,
        verified: bool = False,
        typed: bool = False,
        submitted: bool = False,
        conv_title: str = "",
        error: str = "",
    ) -> dict[str, Any]:
        return {
            "ok": ok,
            "state": state,
            "verified": verified,
            "typed": typed,
            "submitted": submitted,
            "hwnd": target_hwnd,
            "conversation_title": conv_title,
            "error": error,
        }

    if killswitch is not None and bool(getattr(killswitch, "stopped", False)):
        return _out(False, "cancelled", error="killswitch")
    if explicit_send is not True:
        return _out(False, "blocked", error="explicit_send_required")
    if not payload_text.strip():
        return _out(False, "blocked", error="empty_text")
    if target_hwnd <= 0:
        return _out(False, "blocked", error="invalid_hwnd")
    if draft_hash:
        actual_hash = _text_hash(payload_text)
        if actual_hash != str(draft_hash).strip():
            return _out(False, "blocked", error="draft_hash_mismatch")

    use_real_win = write_fn is None
    win_title = ""
    live_proc = ""
    if use_real_win:
        win_title, live_proc = _hwnd_title_and_proc(target_hwnd)
        if live_proc not in _ANTIGRAVITY_PROCS:
            return _out(False, "blocked", error="process_mismatch")
        if is_sensitive_window(win_title, process_name=live_proc):
            return _out(False, "blocked", error="sensitive_blocked")

    if use_real_win or foreground_fn is not None:
        fg_get = foreground_fn or _get_foreground_hwnd
        if int(fg_get() or 0) != target_hwnd:
            return _out(False, "blocked", error="not_foreground")

    probe_impl = probe_fn or probe_ide_chat_uia
    pre = dict(probe_impl(target_hwnd) or {})
    conv_title = str(pre.get("conversation_title") or "")
    if not pre.get("ok"):
        return _out(False, "blocked", conv_title=conv_title, error=f"probe_failed:{pre.get('error') or 'unknown'}")

    eff_win_title = str(pre.get("window_title") or win_title or "").strip()
    eff_proc = str(pre.get("process") or live_proc or "").strip().lower()
    raw_pre_hwnd = pre.get("hwnd")
    if raw_pre_hwnd not in (None, "", 0):
        try:
            if int(raw_pre_hwnd) != target_hwnd:
                return _out(False, "blocked", conv_title=conv_title, error="hwnd_mismatch")
        except (TypeError, ValueError):
            return _out(False, "blocked", conv_title=conv_title, error="hwnd_mismatch")
    if eff_proc and eff_proc not in _ANTIGRAVITY_PROCS:
        return _out(False, "blocked", conv_title=conv_title, error="process_mismatch")
    if not conv_title and not eff_win_title:
        return _out(False, "blocked", conv_title=conv_title, error="window_title_missing")
    if expected_title:
        exp_low = expected_title.strip().lower()
        if conv_title:
            if exp_low not in conv_title.lower():
                return _out(False, "blocked", conv_title=conv_title, error="conversation_title_mismatch")
        elif not eff_win_title:
            return _out(False, "blocked", conv_title=conv_title, error="window_title_missing")
        elif exp_low not in eff_win_title.lower():
            return _out(False, "blocked", conv_title=conv_title, error="window_title_mismatch")
    if expected_win_title:
        if not eff_win_title:
            return _out(False, "blocked", conv_title=conv_title, error="window_title_missing")
        if expected_win_title.strip().lower() not in eff_win_title.lower():
            return _out(False, "blocked", conv_title=conv_title, error="window_title_mismatch")
    if expected_conversation_fingerprint:
        pre_redacted = redact_relay_text(str(pre.get("text") or ""))
        live_fp = compute_conversation_fingerprint(
            target_hwnd,
            proc=eff_proc,
            window_title=eff_win_title,
            conversation_title=conv_title,
            text=pre_redacted,
            response_actions_count=int(pre.get("response_actions_count") or 0),
        )
        if live_fp != str(expected_conversation_fingerprint).strip():
            return _out(False, "blocked", conv_title=conv_title, error="conversation_fingerprint_mismatch")

    if pre.get("approval_buttons") or pre.get("input_disabled") or pre.get("explicit_gate_ui"):
        return _out(False, "blocked", conv_title=conv_title, error="hard_needs_human")
    if pre.get("has_stop_cue") or pre.get("has_queued_cue"):
        return _out(False, "blocked", conv_title=conv_title, error="is_streaming")
    if not pre.get("has_input_box"):
        return _out(False, "blocked", conv_title=conv_title, error="no_input_box")
    if int(pre.get("input_value_len") or 0) > 0 and not allow_replace:
        return _out(False, "blocked", conv_title=conv_title, error="input_not_empty")

    if killswitch is not None and bool(getattr(killswitch, "stopped", False)):
        return _out(False, "cancelled", conv_title=conv_title, error="killswitch")

    prev_user_turns = int(pre.get("user_turn_count") or 0)
    writer = write_fn or write_ide_chat_input
    w_res = dict(writer(target_hwnd, payload_text, submit=True) or {})
    typed = bool(w_res.get("typed"))
    submitted = bool(w_res.get("submitted"))
    w_err = str(w_res.get("error") or "")

    if not w_res.get("ok"):
        if w_err in {"process_mismatch", "not_foreground", "sensitive_blocked", "window_minimized", "focus_lost"}:
            return _out(False, "blocked", typed=typed, submitted=submitted, conv_title=conv_title, error=w_err)
        return _out(False, "failed", typed=typed, submitted=submitted, conv_title=conv_title, error=w_err or "write_failed")

    if typed and not submitted:
        return _out(False, "typed_only", typed=True, submitted=False, conv_title=conv_title, error=w_err or "not_submitted")

    if submitted:
        v_res = verify_ide_submission(
            target_hwnd,
            payload_text,
            prev_user_turn_count=prev_user_turns,
            expected_title=expected_title,
            expected_win_title=expected_win_title or eff_win_title,
            probe_fn=probe_impl,
            timeout_s=verify_timeout_s,
            killswitch=killswitch,
            sleep_fn=sleep_fn,
        )
        if v_res.get("cancelled"):
            return _out(False, "cancelled", typed=typed, submitted=True, conv_title=conv_title, error="killswitch")
        if v_res.get("verified"):
            return _out(True, "sent_verified", verified=True, typed=typed, submitted=True, conv_title=conv_title)
        return _out(False, "sent_unverified", verified=False, typed=typed, submitted=True, conv_title=conv_title, error=str(v_res.get("reason") or "submit_not_confirmed"))

    return _out(False, "failed", typed=typed, submitted=submitted, conv_title=conv_title, error=w_err or "unknown_send_state")
