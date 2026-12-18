"""Zero-dependency true-color ANSI startup banner and interactive /keys wizard for Aero CLI."""

from __future__ import annotations

import getpass
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Callable, TextIO

from .brain import AeroBrain, remove_env_key, save_env_key

AERO_CLI_VERSION = "3.0"

PROVIDER_PORTALS: tuple[tuple[str, str, str, str], ...] = (
    ("gemini", "GEMINI_API_KEY", "https://aistudio.google.com/apikey", "free tier"),
    ("groq", "GROQ_API_KEY", "https://console.groq.com/keys", "free tier"),
    ("openrouter", "OPENROUTER_API_KEY", "https://openrouter.ai/keys", "free tier models"),
    ("openai", "OPENAI_API_KEY", "https://platform.openai.com/api-keys", "paid"),
)

# 12x12 pixel "A" logo (0 = transparent), rendered in 6 rows via upper half-block "▀".
_LOGO_PIXELS: tuple[tuple[tuple[int, int, int] | None, ...], ...] = (
    (None, None, None, None, None, (251, 146, 60), (249, 115, 22), None, None, None, None, None),
    (None, None, None, None, (250, 204, 21), (249, 115, 22), (239, 68, 68), (236, 72, 153), None, None, None, None),
    (None, None, None, (250, 204, 21), (234, 179, 8), (251, 146, 60), (236, 72, 153), (217, 70, 239), (192, 132, 252), None, None, None),
    (None, None, (163, 230, 53), (132, 204, 22), (234, 179, 8), None, None, (217, 70, 239), (168, 85, 247), (139, 92, 246), None, None),
    (None, None, (132, 204, 22), (74, 222, 128), (52, 211, 153), None, None, (168, 85, 247), (129, 140, 248), (99, 102, 241), None, None),
    (None, (74, 222, 128), (52, 211, 153), (45, 212, 191), None, None, None, None, (129, 140, 248), (99, 102, 241), (96, 165, 250), None),
    (None, (74, 222, 128), (52, 211, 153), (56, 189, 248), (59, 130, 246), (99, 102, 241), (129, 140, 248), (99, 102, 241), (96, 165, 250), (59, 130, 246), (56, 189, 248), None),
    (None, (52, 211, 153), (45, 212, 191), (56, 189, 248), None, None, None, None, (96, 165, 250), (59, 130, 246), (37, 99, 235), None),
    ((45, 212, 191), (56, 189, 248), (96, 165, 250), None, None, None, None, None, None, (59, 130, 246), (56, 189, 248), (96, 165, 250)),
    ((56, 189, 248), (96, 165, 250), (59, 130, 246), None, None, None, None, None, None, (37, 99, 235), (59, 130, 246), (56, 189, 248)),
    ((96, 165, 250), (59, 130, 246), None, None, None, None, None, None, None, None, (37, 99, 235), (59, 130, 246)),
    ((125, 211, 252), (56, 189, 248), None, None, None, None, None, None, None, None, (59, 130, 246), (96, 165, 250)),
)

_RESET = "\x1b[0m"
_BOLD_BLUE = "\x1b[1;38;2;96;165;250m"
_MUTED = "\x1b[38;2;148;163;184m"
_DIM = "\x1b[38;2;100;116;139m"
_WHITE_BOLD = "\x1b[1;38;2;241;245;249m"
_YELLOW_BAR = "\x1b[38;2;234;179;8m"
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_ENABLE_VT_PROCESSING = 0x0004
_STD_OUTPUT_HANDLE = -11


def enable_vt_mode() -> bool:
    """Enable Win32 ANSI virtual terminal processing on stdout; safe no-op elsewhere."""
    if os.name != "nt":
        return True
    try:
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetStdHandle.argtypes = [wintypes.DWORD]
        k32.GetStdHandle.restype = wintypes.HANDLE
        k32.GetConsoleMode.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        k32.GetConsoleMode.restype = wintypes.BOOL
        k32.SetConsoleMode.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        k32.SetConsoleMode.restype = wintypes.BOOL

        handle = k32.GetStdHandle(_STD_OUTPUT_HANDLE)
        if not handle or handle == wintypes.HANDLE(-1).value:
            return False
        mode = wintypes.DWORD(0)
        if not k32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        if mode.value & _ENABLE_VT_PROCESSING:
            return True
        return bool(k32.SetConsoleMode(handle, mode.value | _ENABLE_VT_PROCESSING))
    except Exception:
        return False


def should_use_truecolor(*, stream: TextIO | None = None) -> bool:
    """Return True when stdout supports 24-bit ANSI colors safely."""
    out = sys.stdout if stream is None else stream
    if not getattr(out, "isatty", lambda: False)():
        return False
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("TERM", "").strip().lower() == "dumb":
        return False
    if os.name != "nt":
        return True
    if enable_vt_mode():
        return True
    term_prog = os.environ.get("TERM_PROGRAM", "").strip().lower()
    colorterm = os.environ.get("COLORTERM", "").strip().lower()
    return bool(os.environ.get("WT_SESSION") or term_prog == "vscode" or colorterm in {"truecolor", "24bit"})


def _fg(rgb: tuple[int, int, int]) -> str:
    return f"\x1b[38;2;{rgb[0]};{rgb[1]};{rgb[2]}m"


def _bg(rgb: tuple[int, int, int]) -> str:
    return f"\x1b[48;2;{rgb[0]};{rgb[1]};{rgb[2]}m"


def _render_logo_rows() -> list[str]:
    rows: list[str] = []
    for r in range(0, len(_LOGO_PIXELS), 2):
        top_row = _LOGO_PIXELS[r]
        bot_row = _LOGO_PIXELS[r + 1] if r + 1 < len(_LOGO_PIXELS) else (None,) * len(top_row)
        parts: list[str] = []
        for top, bot in zip(top_row, bot_row):
            if top is None and bot is None:
                parts.append(" ")
            elif top is not None and bot is None:
                parts.append(f"{_fg(top)}▀{_RESET}")
            elif top is None and bot is not None:
                parts.append(f"{_fg(bot)}▄{_RESET}")
            else:
                assert top is not None and bot is not None
                if top == bot:
                    parts.append(f"{_fg(top)}█{_RESET}")
                else:
                    parts.append(f"{_fg(top)}{_bg(bot)}▀{_RESET}")
        rows.append("".join(parts))
    return rows


def _truncate(text: str, max_len: int) -> str:
    if max_len <= 4 or len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


def _compact_key_status(brain: AeroBrain) -> tuple[str, bool]:
    parts: list[str] = []
    any_cloud = False
    for name, _env, _url, _tier in PROVIDER_PORTALS:
        is_set = bool(brain.get_key(name))
        if is_set:
            any_cloud = True
        label = "OpenRouter" if name == "openrouter" else ("OpenAI" if name == "openai" else name.capitalize())
        parts.append(f"{label}={'SET' if is_set else 'off'}")
    custom = brain.list_custom_providers() if hasattr(brain, "list_custom_providers") else []
    if custom:
        vis_n = sum(1 for c in custom if c.get("supports_vision"))
        any_cloud = any_cloud or any(bool(c.get("key_set")) for c in custom)
        parts.append(f"Custom={len(custom)}" + (f"({vis_n}V)" if vis_n else ""))
    return " · ".join(parts), any_cloud


def _active_model_label(brain: AeroBrain) -> str:
    cfg = brain.load_config()
    mode = str(cfg.get("mode") or "auto").lower()
    chain = brain.provider_chain()
    names: list[str] = []
    for prov in chain[:3]:
        if prov == "gemini":
            names.append(f"Gemini {cfg.get('gemini_model', 'gemini-2.5-flash-lite')}")
        elif prov == "groq":
            names.append(f"Groq {cfg.get('groq_model', 'llama-3.3-70b-versatile')}")
        elif prov == "openrouter":
            names.append(f"OpenRouter {cfg.get('openrouter_model', '')}".strip())
        elif prov == "ollama":
            names.append(f"Ollama {cfg.get('ollama_model', 'qwen3.5:2b')}")
    if not names:
        return f"Mode: {mode}"
    return f"{mode.capitalize()}: " + " -> ".join(names)


def render_startup_banner(
    brain: AeroBrain,
    *,
    cwd: str | Path | None = None,
    resource_line: str | None = None,
    width: int | None = None,
    color: bool | None = None,
    tip_override: tuple[str, str, str] | None = None,
    subtitle: str | None = None,
    extra_lines: list[str] | None = None,
) -> str:
    """Render the Aero CLI startup banner with true-color half-block logo or plain ASCII fallback."""
    use_color = should_use_truecolor() if color is None else bool(color)
    term_w = int(width) if width is not None else shutil.get_terminal_size((96, 24)).columns
    cwd_str = str(cwd if cwd is not None else os.getcwd()).replace("\\", "/")
    key_str, any_cloud = _compact_key_status(brain)
    model_str = _active_model_label(brain)
    hw_str = (resource_line or "").strip()
    title_line = f"Aero CLI {AERO_CLI_VERSION}" + (f" · {subtitle}" if subtitle else "")

    if tip_override is not None:
        tip_title, tip_body, tip_hint = tip_override
    elif not any_cloud:
        tip_title = "Add a free Gemini or Groq API key"
        tip_body = "Run /keys to add/remove keys or custom multimodal APIs (~/.aero/.env)."
        tip_hint = "/keys to setup · /help for commands · /exit to quit"
    else:
        tip_title = f"Aero {AERO_CLI_VERSION} Ready"
        tip_body = "Press Ctrl+Alt+Space for Push-to-Talk, or type any task in English/Hinglish/Hindi."
        tip_hint = "/keys to manage/remove APIs · /clear to redraw · /exit to quit"

    info_lines = [
        title_line,
        key_str,
        model_str,
    ]
    if hw_str:
        info_lines.append(hw_str)
    info_lines.append(cwd_str)
    detail_lines = [ln for ln in (extra_lines or []) if str(ln).strip()]

    if not use_color or term_w < 52:
        plain_lines = [f"  [A]  {title_line}"]
        for ln in info_lines[1:]:
            plain_lines.append(f"       {_truncate(ln, max(20, term_w - 8))}")
        if detail_lines:
            plain_lines.append("")
            for ln in detail_lines:
                plain_lines.append(f"  - {_truncate(ln, max(20, term_w - 6))}")
        plain_lines.extend(
            [
                "",
                f"| {tip_title}",
                f"| {tip_body}",
                f"| {tip_hint}",
                "",
            ]
        )
        return "\n".join(plain_lines)

    logo_rows = _render_logo_rows()
    right_budget = max(28, term_w - 18)
    styled_info = [
        f"{_BOLD_BLUE}{_truncate(info_lines[0], right_budget)}{_RESET}",
        f"{_MUTED}{_truncate(info_lines[1], right_budget)}{_RESET}",
        f"{_MUTED}{_truncate(info_lines[2], right_budget)}{_RESET}",
    ]
    for extra in info_lines[3:]:
        styled_info.append(f"{_DIM}{_truncate(extra, right_budget)}{_RESET}")

    out_lines: list[str] = [""]
    total_rows = max(len(logo_rows), len(styled_info))
    for i in range(total_rows):
        left = logo_rows[i] if i < len(logo_rows) else " " * 12
        right = styled_info[i] if i < len(styled_info) else ""
        out_lines.append(f"  {left}   {right}" if right else f"  {left}")

    if detail_lines:
        out_lines.append("")
        for ln in detail_lines:
            out_lines.append(f"  {_DIM}-{_RESET} {_MUTED}{_truncate(ln, max(24, term_w - 6))}{_RESET}")

    bar = f"{_YELLOW_BAR}┃{_RESET}"
    out_lines.extend(
        [
            "",
            f"  {bar} {_WHITE_BOLD}{_truncate(tip_title, max(24, term_w - 6))}{_RESET}",
            f"  {bar} {_MUTED}{_truncate(tip_body, max(24, term_w - 6))}{_RESET}",
            f"  {bar} {_DIM}{_truncate(tip_hint, max(24, term_w - 6))}{_RESET}",
            "",
        ]
    )
    return "\n".join(out_lines)


def strip_ansi(text: str) -> str:
    """Remove ANSI CSI color sequences from text."""
    return _ANSI_RE.sub("", text or "")


def _read_nav_key() -> str:
    """Read one navigation token ('up'|'down'|'enter'|'esc'|'quit'|digit|'') via Windows msvcrt."""
    if os.name != "nt":
        return "quit"
    import msvcrt

    ch = msvcrt.getwch()
    if ch in ("\x00", "\xe0"):
        ch2 = msvcrt.getwch()
        if ch2 == "H":
            return "up"
        if ch2 == "P":
            return "down"
        return ""
    if ch == "\x1b":
        # Distinguish bare Esc from VT arrow sequences like "\x1b[A" / "\x1bOA".
        if msvcrt.kbhit():
            nxt = msvcrt.getwch()
            if nxt in ("[", "O") and msvcrt.kbhit():
                code = msvcrt.getwch()
                if code == "A":
                    return "up"
                if code == "B":
                    return "down"
            return ""
        return "esc"
    if ch in ("\r", "\n"):
        return "enter"
    if ch == "\x03":
        return "esc"
    low = ch.lower()
    if low in ("k", "w"):
        return "up"
    if low in ("j", "s"):
        return "down"
    if low == "q":
        return "quit"
    if ch.isdigit() and ch != "0":
        return ch
    return ""


def _can_use_arrow_menu() -> bool:
    return bool(
        os.name == "nt"
        and getattr(sys.stdin, "isatty", lambda: False)()
        and getattr(sys.stdout, "isatty", lambda: False)()
    )


def select_menu(
    title: str,
    options: list[tuple[str, str]],
    *,
    key_reader: Callable[[], str] | None = None,
    input_fn: Callable[[str], str] | None = None,
    print_fn: Callable[[str], Any] | None = None,
    color: bool | None = None,
    stream: TextIO | None = None,
) -> int | None:
    """Interactive Up/Down/Enter/Esc menu (pure stdlib msvcrt on Windows, numbered fallback otherwise)."""
    if not options:
        return None
    out = sys.stdout if stream is None else stream
    use_color = should_use_truecolor(stream=out) if color is None else bool(color)
    interactive = (key_reader is not None) or (input_fn is None and print_fn is None and _can_use_arrow_menu())

    if not interactive:
        pfn = print_fn or print
        ifn = input_fn or input
        pfn(f"\n{title}")
        for i, (label, detail) in enumerate(options, 1):
            tail = f"  ({detail})" if detail else ""
            pfn(f"  [{i}] {label}{tail}")
        try:
            raw = (ifn(f"Select 1-{len(options)} (Enter/q to cancel): ") or "").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return None
        if not raw or raw in {"q", "quit", "exit", "back"}:
            return None
        if raw.isdigit():
            idx = int(raw) - 1
            if 0 <= idx < len(options):
                return idx
        return None

    reader = key_reader or _read_nav_key
    idx = 0
    total_lines = len(options) + 2

    def _draw(first: bool = False) -> None:
        lines: list[str] = []
        hdr = f"  {_WHITE_BOLD}{title}{_RESET}" if use_color else f"  {title}"
        lines.append(hdr)
        for i, (label, detail) in enumerate(options):
            selected = i == idx
            if use_color:
                if selected:
                    lines.append(f"  {_BOLD_BLUE}❯ {label}{_RESET}  {_MUTED}{detail}{_RESET}" if detail else f"  {_BOLD_BLUE}❯ {label}{_RESET}")
                else:
                    lines.append(f"    {_MUTED}{label}{_RESET}  {_DIM}{detail}{_RESET}" if detail else f"    {_MUTED}{label}{_RESET}")
            else:
                mark = ">" if selected else " "
                lines.append(f"  {mark} {label}  ({detail})" if detail else f"  {mark} {label}")
        hint = "  ↑/↓ move · Enter select · 1-9 jump · Esc/q cancel"
        lines.append(f"{_DIM}{hint}{_RESET}" if use_color else hint)

        if print_fn is not None:
            print_fn("\n".join(lines))
            return
        if not first:
            out.write(f"\x1b[{total_lines}A")
        for ln in lines:
            out.write(f"\r\x1b[2K{ln}\n")
        out.flush()

    _draw(first=True)
    while True:
        tok = reader()
        if tok == "up":
            idx = (idx - 1) % len(options)
            _draw(first=False)
        elif tok == "down":
            idx = (idx + 1) % len(options)
            _draw(first=False)
        elif tok == "enter":
            return idx
        elif tok in {"esc", "quit"}:
            return None
        elif tok.isdigit():
            jump = int(tok) - 1
            if 0 <= jump < len(options):
                return jump


def _read_clipboard_text() -> str:
    """Read CF_UNICODETEXT from Windows clipboard safely (returns '' if unavailable)."""
    if os.name != "nt":
        return ""
    try:
        from .clipboard_history import _read_windows_clipboard

        return (_read_windows_clipboard() or "").strip()
    except Exception:
        return ""


def _read_masked_secret(
    prompt: str,
    *,
    key_fn: Callable[[], str] | None = None,
    clipboard_fn: Callable[[], str] | None = None,
    stream: TextIO | None = None,
) -> str:
    """Read a secret on Windows showing '*' per char and supporting Ctrl+V, Backspace, Esc, and right-click paste."""
    if key_fn is None and not _can_use_arrow_menu():
        return getpass.getpass(prompt)
    out = sys.stdout if stream is None else stream
    read_ch = key_fn
    if read_ch is None:
        import msvcrt

        read_ch = msvcrt.getwch
    get_clip = clipboard_fn or _read_clipboard_text

    out.write(prompt)
    out.flush()
    buf: list[str] = []
    while True:
        ch = read_ch()
        if ch in ("\r", "\n"):
            out.write("\n")
            out.flush()
            return "".join(buf)
        if ch == "\x03":  # Ctrl+C
            out.write("\n")
            out.flush()
            raise KeyboardInterrupt
        if ch == "\x1b":  # Esc (ignore bracketed-paste / VT escape sequences cleanly)
            if key_fn is None:
                import msvcrt

                if msvcrt.kbhit():
                    nxt = msvcrt.getwch()
                    # Consume CSI escape sequence (e.g. \x1b[200~ / \x1b[201~ / arrow keys) without cancelling.
                    if nxt == "[":
                        while msvcrt.kbhit():
                            c = msvcrt.getwch()
                            if c.isalpha() or c == "~":
                                break
                        continue
            out.write("\n")
            out.flush()
            return ""
        if ch in ("\x00", "\xe0"):  # Extended key (Shift+Insert = '\xe0R' or '\x00R')
            ch2 = read_ch()
            if ch2 == "R":  # Insert -> paste via Ctrl+V equivalent
                pasted = "".join(c for c in get_clip() if c not in ("\r", "\n"))
                if pasted:
                    buf.extend(pasted)
                    out.write("*" * len(pasted))
                    out.flush()
            continue
        if ch == "\x16":  # Ctrl+V paste from Windows clipboard!
            pasted = "".join(c for c in get_clip() if c not in ("\r", "\n"))
            if pasted:
                buf.extend(pasted)
                out.write("*" * len(pasted))
                out.flush()
            continue
        if ch in ("\x08", "\x7f"):  # Backspace
            if buf:
                buf.pop()
                out.write("\b \b")
                out.flush()
            continue
        if ord(ch) >= 32:
            buf.append(ch)
            out.write("*")
            out.flush()


def run_keys_wizard(
    brain: AeroBrain,
    *,
    input_fn: Callable[[str], str] | None = None,
    secret_fn: Callable[[str], str] | None = None,
    print_fn: Callable[[str], Any] | None = None,
    key_reader: Callable[[], str] | None = None,
) -> int:
    """Interactive hidden-input wizard (arrow-key menu on Windows TTY) to add/remove API keys or custom multimodal APIs."""
    pfn = print_fn or print
    use_arrows = key_reader is not None or (input_fn is None and print_fn is None and _can_use_arrow_menu())
    ifn = input_fn or input
    sfn = secret_fn or _read_masked_secret

    def _add_builtin(row: tuple[str, str, str, str]) -> bool:
        name, env_var, portal, tier = row
        pfn(f"\n  Get {name} key ({tier}): {portal}")
        try:
            raw_key = (sfn(f"  Paste {env_var} (* shown, Ctrl+V works, Enter to cancel): ") or "").strip()
        except (EOFError, KeyboardInterrupt):
            pfn("\n  Cancelled.")
            return False
        if not raw_key:
            pfn("  Cancelled — existing value unchanged.")
            return False
        try:
            var_name, env_path = save_env_key(name, raw_key, env_path=brain.env_path, environ=brain.environ)
        except ValueError as exc:
            pfn(f"  Could not save key: {exc}")
            return False
        pfn(f"  Saved {var_name} ({len(raw_key)} chars) to {env_path.name}.")
        return True

    def _add_custom() -> bool:
        try:
            cname = (ifn("  Provider short name (e.g. deepseek, qwenvl): ") or "").strip().lower()
            if not cname:
                pfn("  Cancelled.")
                return False
            base_url = (ifn("  OpenAI-compatible base URL (https://... or http://localhost:...): ") or "").strip()
            model = (ifn("  Model name (e.g. deepseek-chat, qwen/qwen2.5-vl-72b): ") or "").strip()
            vis_ans = (ifn("  Supports images / multimodal vision? [y/N]: ") or "").strip().lower()
            api_key = (sfn("  API key (* shown, Ctrl+V works; Enter to skip for local): ") or "").strip()
        except (EOFError, KeyboardInterrupt):
            pfn("\n  Cancelled.")
            return False
        try:
            entry = brain.add_custom_provider(
                cname,
                base_url,
                model,
                supports_vision=vis_ans in {"y", "yes", "haan", "ha"},
                api_key=api_key or None,
            )
        except ValueError as exc:
            pfn(f"  Could not add provider: {exc}")
            return False
        v_lbl = "vision+text" if entry["supports_vision"] else "text"
        pfn(f"  Added custom provider '{entry['name']}' ({entry['model']}, {v_lbl}) -> key env {entry['api_key_env']}.")
        return True

    def _remove_key_menu() -> bool:
        if use_arrows:
            key_opts: list[tuple[str, str, str]] = []
            for name, env_var, _portal, _tier in PROVIDER_PORTALS:
                if brain.get_key(name):
                    key_opts.append((f"Remove {name}", env_var, name))
            for c in (brain.list_custom_providers() if hasattr(brain, "list_custom_providers") else []):
                if c.get("key_set"):
                    key_opts.append((f"Remove {c['name']} key", c["api_key_env"], c["api_key_env"]))
            if not key_opts:
                pfn("\n  No saved API keys to remove.")
                return False
            pick = select_menu(
                "Remove which API key?",
                [(lbl, env_v) for lbl, env_v, _ in key_opts] + [("Back", "")],
                key_reader=key_reader,
                print_fn=print_fn,
            )
            if pick is None or pick >= len(key_opts):
                return False
            target = key_opts[pick][2]
        else:
            try:
                target = (ifn("  Provider or ENV_VAR to remove (Enter to cancel): ") or "").strip()
            except (EOFError, KeyboardInterrupt):
                pfn("\n  Cancelled.")
                return False
            if not target:
                pfn("  Cancelled.")
                return False
        try:
            removed, var_name = remove_env_key(target, env_path=brain.env_path, environ=brain.environ)
        except ValueError as exc:
            pfn(f"  Invalid name: {exc}")
            return False
        if removed:
            pfn(f"  Removed {var_name} from {brain.env_path.name}.")
            return True
        pfn(f"  {var_name} was not set.")
        return False

    def _remove_provider_menu() -> bool:
        custom_rows = brain.list_custom_providers() if hasattr(brain, "list_custom_providers") else []
        if use_arrows:
            if not custom_rows:
                pfn("\n  No custom providers configured.")
                return False
            pick = select_menu(
                "Remove which custom provider?",
                [(c["name"], f"{c['model']} ({'vision+text' if c.get('supports_vision') else 'text'})") for c in custom_rows]
                + [("Back", "")],
                key_reader=key_reader,
                print_fn=print_fn,
            )
            if pick is None or pick >= len(custom_rows):
                return False
            cname = custom_rows[pick]["name"]
        else:
            try:
                cname = (ifn("  Custom provider name to remove (Enter to cancel): ") or "").strip().lower()
            except (EOFError, KeyboardInterrupt):
                pfn("\n  Cancelled.")
                return False
            if not cname:
                pfn("  Cancelled.")
                return False
        try:
            del_k = (ifn("  Also remove its API key from .env? [y/N]: ") or "").strip().lower()
        except (EOFError, KeyboardInterrupt):
            pfn("\n  Cancelled.")
            return False
        ok, msg = brain.remove_custom_provider(cname, delete_key=del_k in {"y", "yes", "haan", "ha"})
        pfn(f"  {msg}")
        return ok

    if use_arrows:
        changes = 0
        while True:
            opts: list[tuple[str, str]] = []
            actions: list[tuple[str, Any]] = []
            for row in PROVIDER_PORTALS:
                name, env_var, _portal, tier = row
                st = "SET" if brain.get_key(name) else "missing"
                opts.append((f"{name.capitalize():<11} [{st}]", f"{env_var} · {tier}"))
                actions.append(("builtin", row))
            custom_rows = brain.list_custom_providers() if hasattr(brain, "list_custom_providers") else []
            opts.append(("Add Custom / Multimodal API", f"OpenAI-compatible · {len(custom_rows)} configured"))
            actions.append(("custom", None))
            opts.append(("Remove an API key", "Built-in or custom key from ~/.aero/.env"))
            actions.append(("remove_key", None))
            if custom_rows:
                opts.append(("Remove a custom provider", ", ".join(c["name"] for c in custom_rows[:3])))
                actions.append(("remove_provider", None))
            opts.append(("Done / Back", ""))
            actions.append(("done", None))
            pfn("")
            pick = select_menu(
                "API Keys & Multimodal Providers (saved privately in ~/.aero/.env)",
                opts,
                key_reader=key_reader,
                print_fn=print_fn,
            )
            if pick is None or actions[pick][0] == "done":
                break
            kind, payload = actions[pick]
            if kind == "builtin" and _add_builtin(payload):
                changes += 1
            elif kind == "custom" and _add_custom():
                changes += 1
            elif kind == "remove_key" and _remove_key_menu():
                changes += 1
            elif kind == "remove_provider" and _remove_provider_menu():
                changes += 1
        return changes

    # Numbered / typed fallback for pipes and injected input_fn tests.
    pfn("\nAPI & Multimodal Providers Manager (keys stored privately in ~/.aero/.env; input is hidden):")
    lookup: dict[str, tuple[str, str, str, str]] = {}
    for idx, row in enumerate(PROVIDER_PORTALS, 1):
        name, env_var, portal, tier = row
        status = "SET" if brain.get_key(name) else "missing"
        pfn(f"  [{idx}] {name:<11} {env_var:<19} [{status}]  ({tier})")
        lookup[str(idx)] = row
        lookup[name] = row
        lookup[env_var.lower()] = row

    custom_rows = brain.list_custom_providers() if hasattr(brain, "list_custom_providers") else []
    if custom_rows:
        pfn("  Custom / Multimodal APIs:")
        for c in custom_rows:
            mode_tag = "vision+text" if c.get("supports_vision") else "text"
            k_tag = "SET" if c.get("key_set") else "local/no-key"
            pfn(f"    - {c['name']:<10} model={c['model']}  [{mode_tag}]  [{k_tag}]  ({c['api_key_env']})")

    pfn("  [c] Add custom / multimodal OpenAI-compatible API (DeepSeek, Mistral, Qwen-VL, LM Studio, etc.)")
    pfn("  [r] Remove an API key (built-in or custom env var)")
    pfn("  [d] Remove a custom provider")
    pfn("  [q] Done")

    changes = 0
    while True:
        try:
            choice = (ifn("Select (1-4, c=custom, r=remove key, d=remove provider, q=done): ") or "").strip().lower()
        except (EOFError, KeyboardInterrupt):
            pfn("")
            break
        if not choice or choice in {"q", "quit", "exit", "done"}:
            break
        if choice in {"r", "remove", "rm", "del"}:
            if _remove_key_menu():
                changes += 1
            continue
        if choice in {"c", "custom", "add"}:
            if _add_custom():
                changes += 1
            continue
        if choice in {"d", "delete-provider", "del-provider"}:
            if _remove_provider_menu():
                changes += 1
            continue
        row = lookup.get(choice)
        if row is None:
            pfn("Invalid choice. Pick 1-4 (gemini, groq, openrouter, openai), c, r, d, or q.")
            continue
        if _add_builtin(row):
            changes += 1
    return changes


def run_home_menu(
    brain: AeroBrain,
    *,
    resource_line: str | None = None,
    standby_running: bool = False,
    key_reader: Callable[[], str] | None = None,
    input_fn: Callable[[str], str] | None = None,
    secret_fn: Callable[[str], str] | None = None,
    print_fn: Callable[[str], Any] | None = None,
    color: bool | None = None,
) -> str:
    """Interactive Aero launcher menu: returns 'standby'|'voice'|'cli'|'exit' (loops on API Keys)."""
    pfn = print_fn or print
    options = [
        ("Start Standby Voice", "already running — opens CLI instead" if standby_running else "Wake word · Ctrl+Alt+Space · Double-Space"),
        ("Start Continuous Voice", "Mic always active (English / Hinglish / Hindi)"),
        ("API Keys & Multimodal Models", "Add or remove Gemini, Groq, OpenRouter, custom vision APIs"),
        ("Open Aero CLI (REPL)", "Type tasks, /plan, /news, /office, /keys"),
        ("Exit", "Close this window"),
    ]
    while True:
        if print_fn is None and _can_use_arrow_menu():
            os.system("cls" if os.name == "nt" else "clear")
        pfn(
            render_startup_banner(
                brain,
                resource_line=resource_line,
                subtitle="Home",
                color=color,
                tip_override=(
                    "Use ↑ / ↓ arrows and Enter to choose",
                    "Pick 'API Keys & Multimodal Models' to add/remove keys or custom vision APIs.",
                    "Press Esc or q to exit.",
                ),
            )
        )
        pick = select_menu(
            "What would you like to do?",
            options,
            key_reader=key_reader,
            input_fn=input_fn,
            print_fn=print_fn,
            color=color,
        )
        if pick is None or pick == 4:
            return "exit"
        if pick == 2:
            run_keys_wizard(brain, input_fn=input_fn, secret_fn=secret_fn, print_fn=print_fn, key_reader=key_reader)
            continue
        if pick == 0:
            return "cli" if standby_running else "standby"
        if pick == 1:
            return "voice"
        if pick == 3:
            return "cli"
