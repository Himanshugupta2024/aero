"""Zero-dependency true-color ANSI startup banner and interactive /keys wizard for Aero CLI."""

from __future__ import annotations

import getpass
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Callable, TextIO

from .brain import AeroBrain, DEFAULT_CONFIG, remove_env_key, save_env_key
from .version import AERO_VERSION

AERO_CLI_VERSION = AERO_VERSION

PROVIDER_PORTALS: tuple[tuple[str, str, str, str], ...] = (
    ("gemini", "GEMINI_API_KEY", "https://aistudio.google.com/apikey", "free tier"),
    ("groq", "GROQ_API_KEY", "https://console.groq.com/keys", "free tier"),
    ("openrouter", "OPENROUTER_API_KEY", "https://openrouter.ai/keys", "free tier models"),
    ("openai", "OPENAI_API_KEY", "https://platform.openai.com/api-keys", "paid"),
)

# 12x12 Glacial Aurora Prism "A" logo (0 = transparent), rendered in 6 rows via upper half-block "▀".
# Palette matches local_agent/assets/aero_orb.png and aero_cursor.png:
# ice white (#e0f2fe) -> glacial cyan (#38bdf8) -> electric blue (#3b82f6) -> aurora violet (#a78bfa).
_LOGO_PIXELS: tuple[tuple[tuple[int, int, int] | None, ...], ...] = (
    (None, None, None, None, None, (224, 242, 254), (186, 230, 253), None, None, None, None, None),
    (None, None, None, None, (125, 211, 252), (224, 242, 254), (196, 181, 253), (167, 139, 250), None, None, None, None),
    (None, None, None, (56, 189, 248), (125, 211, 252), (186, 230, 253), (167, 139, 250), (139, 92, 246), (196, 181, 253), None, None, None),
    (None, None, (34, 211, 238), (56, 189, 248), None, None, None, None, (129, 140, 248), (167, 139, 250), None, None),
    (None, None, (6, 182, 212), (56, 189, 248), None, None, None, None, (99, 102, 241), (129, 140, 248), None, None),
    (None, (14, 165, 233), (34, 211, 238), None, None, (224, 242, 254), (186, 230, 253), None, None, (99, 102, 241), (129, 140, 248), None),
    (None, (2, 132, 199), (56, 189, 248), (125, 211, 252), (224, 242, 254), (240, 249, 255), (224, 242, 254), (186, 230, 253), (129, 140, 248), (99, 102, 241), (139, 92, 246), None),
    (None, (37, 99, 235), (56, 189, 248), None, None, None, None, None, None, (99, 102, 241), (124, 58, 237), None),
    ((59, 130, 246), (37, 99, 235), (56, 189, 248), None, None, None, None, None, None, (99, 102, 241), (109, 40, 217), (139, 92, 246)),
    ((56, 189, 248), (59, 130, 246), None, None, None, None, None, None, None, None, (99, 102, 241), (167, 139, 250)),
    ((125, 211, 252), (37, 99, 235), None, None, None, None, None, None, None, None, (79, 70, 229), (129, 140, 248)),
    ((186, 230, 253), (56, 189, 248), None, None, None, None, None, None, None, None, (99, 102, 241), (196, 181, 253)),
)

# Dedicated 8x12 mirror-symmetric compact prism "A" logo (4 rows) for Command Center header.
_LOGO_PIXELS_COMPACT: tuple[tuple[tuple[int, int, int] | None, ...], ...] = (
    (None, None, None, None, None, (224, 242, 254), (196, 181, 253), None, None, None, None, None),
    (None, None, None, None, (125, 211, 252), (186, 230, 253), (167, 139, 250), (139, 92, 246), None, None, None, None),
    (None, None, None, (56, 189, 248), (125, 211, 252), None, None, (129, 140, 248), (167, 139, 250), None, None, None),
    (None, None, (34, 211, 238), (56, 189, 248), None, None, None, None, (99, 102, 241), (129, 140, 248), None, None),
    (None, (14, 165, 233), (56, 189, 248), (186, 230, 253), (224, 242, 254), (240, 249, 255), (224, 242, 254), (186, 230, 253), (129, 140, 248), (99, 102, 241), (139, 92, 246), None),
    (None, (37, 99, 235), (56, 189, 248), None, None, None, None, None, None, (99, 102, 241), (124, 58, 237), None),
    ((56, 189, 248), (37, 99, 235), None, None, None, None, None, None, None, None, (79, 70, 229), (167, 139, 250)),
    ((186, 230, 253), (56, 189, 248), None, None, None, None, None, None, None, None, (99, 102, 241), (196, 181, 253)),
)

_RESET = "\x1b[0m"
_BOLD_BLUE = "\x1b[1;38;2;125;211;252m"
_ICE_BOLD = "\x1b[1;38;2;224;242;254m"
_MUTED = "\x1b[38;2;148;163;184m"
_DIM = "\x1b[38;2;100;116;139m"
_TRACK = "\x1b[38;2;51;65;85m"
_WHITE_BOLD = "\x1b[1;38;2;241;245;249m"
_YELLOW_BAR = "\x1b[38;2;56;189;248m"  # glacial cyan accent rail (matches orb/cursor identity)
_GREEN = "\x1b[38;2;34;197;94m"
_AMBER = "\x1b[38;2;245;158;11m"
_RED = "\x1b[38;2;239;68;68m"
_CYAN = "\x1b[38;2;56;189;248m"
_CYAN_BOLD = "\x1b[1;38;2;56;189;248m"
_VIOLET = "\x1b[38;2;167;139;250m"
_VIOLET_BOLD = "\x1b[1;38;2;167;139;250m"
_SLATE = "\x1b[38;2;56;74;98m"
_SEL_BG = "\x1b[48;2;14;42;68m"
_BADGE_BG = "\x1b[48;2;16;42;67m"
_GRAD_ACCENT: tuple[tuple[int, int, int], ...] = (
    (125, 211, 252),
    (56, 189, 248),
    (14, 165, 233),
    (59, 130, 246),
    (99, 102, 241),
    (139, 92, 246),
    (167, 139, 250),
)


def _supports_unicode(stream: TextIO | None = None) -> bool:
    """Return True when stdout encoding supports box-drawing & block glyphs safely."""
    out = sys.stdout if stream is None else stream
    enc = str(getattr(out, "encoding", "") or "utf-8").lower()
    if "utf" in enc:
        return True
    try:
        "┌─┐│└┘╭╮╰╯━┃█░●◐○▸›".encode(enc)
        return True
    except Exception:
        return False


def _glyphs(unicode_ok: bool) -> dict[str, str]:
    if unicode_ok:
        return {
            "fill": "█", "empty": "░", "dot_on": "●", "dot_warn": "◐", "dot_off": "○",
            "sel": "▸", "h": "─", "hh": "━", "v": "│", "tl": "╭", "tr": "╮", "bl": "╰", "br": "╯",
            "sep": "·", "arrow": "->", "diamond": "›",
        }
    return {
        "fill": "#", "empty": ".", "dot_on": "*", "dot_warn": "~", "dot_off": "o",
        "sel": ">", "h": "-", "hh": "=", "v": "|", "tl": "+", "tr": "+", "bl": "+", "br": "+",
        "sep": "|", "arrow": "->", "diamond": "*",
    }


def _gradient_rule(width: int, *, char: str = "━", use_color: bool = True) -> str:
    """Render a sleek horizontal cyan -> blue -> violet accent rule."""
    w = max(8, int(width))
    if not use_color:
        return char * w
    stops = _GRAD_ACCENT
    n_seg = len(stops) - 1
    out: list[str] = []
    for i in range(w):
        pos = (i / max(1, w - 1)) * n_seg
        idx = min(n_seg - 1, int(pos))
        t = pos - idx
        c0, c1 = stops[idx], stops[idx + 1]
        rgb = (
            int(round(c0[0] + (c1[0] - c0[0]) * t)),
            int(round(c0[1] + (c1[1] - c0[1]) * t)),
            int(round(c0[2] + (c1[2] - c0[2]) * t)),
        )
        out.append(f"{_fg(rgb)}{char}")
    out.append(_RESET)
    return "".join(out)


def _render_pixel_rows(grid: tuple[tuple[tuple[int, int, int] | None, ...], ...]) -> list[str]:
    rows: list[str] = []
    for r in range(0, len(grid), 2):
        top_row = grid[r]
        bot_row = grid[r + 1] if r + 1 < len(grid) else (None,) * len(top_row)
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


def _vis_len(text: str) -> int:
    return len(strip_ansi(text))


def _pad_vis(text: str, width: int) -> str:
    cur = _vis_len(text)
    if cur >= width:
        return text
    return text + (" " * (width - cur))


def _render_logo_rows_compact() -> list[str]:
    """Dedicated 4-row Glacial Aurora prism 'A' logo for Command Center header."""
    return _render_pixel_rows(_LOGO_PIXELS_COMPACT)


def _fmt_gb(mb: float) -> str:
    return f"{mb / 1024.0:.1f}G"


def _render_meter_bar(
    label: str,
    total_mb: int | None,
    avail_mb: int | None,
    *,
    bar_w: int = 12,
    use_color: bool = True,
    unicode_ok: bool = True,
) -> str:
    """Render an exact RAM/VRAM/Commit progress bar (never invents missing totals)."""
    g = _glyphs(unicode_ok)
    lbl = f"{label:<6}"
    if avail_mb is None or avail_mb < 0:
        return f"  {lbl} unavailable"
    if total_mb is None or total_mb <= 0:
        return f"  {lbl} free: {_fmt_gb(avail_mb)} (total unavailable)"
    tot = float(total_mb)
    free = max(0.0, min(tot, float(avail_mb)))
    used = max(0.0, tot - free)
    pct = round(used * 100.0 / tot, 1)
    filled = max(0, min(bar_w, int(round(pct * bar_w / 100.0))))
    bar_fill = g["fill"] * filled
    bar_empty = g["empty"] * (bar_w - filled)
    col = _GREEN if pct < 75.0 else (_AMBER if pct <= 88.0 else _RED)
    detail = f"{pct:5.1f}%  {_fmt_gb(used)} used / {_fmt_gb(free)} free ({_fmt_gb(tot)})"
    if use_color:
        return (
            f"  {_MUTED}{lbl}{_RESET} {col}{bar_fill}{_RESET}{_TRACK}{bar_empty}{_RESET} "
            f"{col}{pct:5.1f}%{_RESET}  {_DIM}{_fmt_gb(used)} used / {_fmt_gb(free)} free ({_fmt_gb(tot)}){_RESET}"
        )
    return f"  {lbl} [{bar_fill}{bar_empty}] {detail}"


def _format_provider_pills(brain: AeroBrain, *, use_color: bool, unicode_ok: bool) -> str:
    """Compact provider availability indicators (zero secret values)."""
    g = _glyphs(unicode_ok)
    cooldowns: dict[str, float] = {}
    if hasattr(brain, "provider_health_summary"):
        try:
            ph = brain.provider_health_summary()
            for pname, meta in (ph.get("providers") or {}).items():
                cd = float(meta.get("cooldown_s") or 0)
                if cd > 0:
                    cooldowns[pname] = cd
        except Exception:
            pass
    chain = brain.provider_chain() if hasattr(brain, "provider_chain") else []
    pills: list[str] = []
    for name, label in (("groq", "Groq"), ("gemini", "Gemini"), ("openrouter", "OpenRouter"), ("ollama", "Ollama (local)"), ("openai", "OpenAI")):
        is_on = True if name == "ollama" else bool(brain.get_key(name))
        cd = int(round(cooldowns.get(name, 0)))
        if not is_on:
            dot, txt, col = g["dot_off"], label, _DIM
        elif cd > 0:
            dot, txt, col = g["dot_warn"], f"{label} ({cd}s)", _AMBER
        elif name == "ollama":
            dot, txt, col = g["dot_on"], label, _VIOLET
        else:
            dot, txt, col = g["dot_on"], label, _GREEN
        if use_color:
            pills.append(f"{col}{dot} {txt}{_RESET}")
        else:
            pills.append(f"{dot} {txt}")
    if "ollama" not in chain and not use_color:
        return "  ".join(pills)
    return "  ".join(pills)
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_ENABLE_VT_PROCESSING = 0x0004
_ENABLE_QUICK_EDIT_MODE = 0x0040
_ENABLE_EXTENDED_FLAGS = 0x0080
_STD_INPUT_HANDLE = -10
_STD_OUTPUT_HANDLE = -11
_saved_console_input_mode: int | None = None


def disable_quick_edit_mode() -> bool:
    """Disable Win32 console QuickEdit selection so stray clicks cannot freeze Aero stdout."""
    global _saved_console_input_mode
    if os.name != "nt":
        return False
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

        handle = k32.GetStdHandle(_STD_INPUT_HANDLE)
        if not handle or handle == wintypes.HANDLE(-1).value:
            return False
        mode = wintypes.DWORD(0)
        if not k32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        # Microsoft requires ENABLE_EXTENDED_FLAGS when clearing ENABLE_QUICK_EDIT_MODE.
        new_mode = (mode.value | _ENABLE_EXTENDED_FLAGS) & ~_ENABLE_QUICK_EDIT_MODE
        if mode.value == new_mode:
            return True
        if _saved_console_input_mode is None:
            _saved_console_input_mode = int(mode.value)
        return bool(k32.SetConsoleMode(handle, new_mode))
    except Exception:
        return False


def restore_console_input_mode() -> bool:
    """Restore console input mode previously saved by disable_quick_edit_mode()."""
    global _saved_console_input_mode
    if os.name != "nt" or _saved_console_input_mode is None:
        return False
    saved = _saved_console_input_mode
    _saved_console_input_mode = None
    try:
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetStdHandle.argtypes = [wintypes.DWORD]
        k32.GetStdHandle.restype = wintypes.HANDLE
        k32.SetConsoleMode.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        k32.SetConsoleMode.restype = wintypes.BOOL

        handle = k32.GetStdHandle(_STD_INPUT_HANDLE)
        if not handle or handle == wintypes.HANDLE(-1).value:
            return False
        return bool(k32.SetConsoleMode(handle, saved))
    except Exception:
        return False


class TerminalMicMeter:
    """Flicker-free single-line live sound wave / dBFS meter for terminal standby & active listening."""

    _UNI_BARS = "▁▂▃▄▅▆▇█"
    _ASC_BARS = "._-=+*#@"

    def __init__(
        self,
        *,
        width: int = 16,
        min_interval_s: float = 0.12,
        stream: TextIO | None = None,
        use_color: bool | None = None,
        unicode_ok: bool | None = None,
        enabled: bool | None = None,
    ) -> None:
        from collections import deque as _deque

        self.width = max(6, int(width))
        self.min_interval_s = max(0.05, float(min_interval_s))
        self.stream = sys.stdout if stream is None else stream
        is_tty = bool(getattr(self.stream, "isatty", lambda: False)())
        self.enabled = is_tty if enabled is None else bool(enabled)
        self.use_color = should_use_truecolor(stream=self.stream) if use_color is None else bool(use_color)
        if unicode_ok is None:
            if os.environ.get("AERO_MIC_ASCII", "").strip() == "1":
                self.unicode_ok = False
            elif os.environ.get("AERO_MIC_UNICODE", "").strip() == "1":
                self.unicode_ok = True
            elif os.name == "nt" and not (
                os.environ.get("WT_SESSION") or os.environ.get("TERM_PROGRAM", "").strip().lower() == "vscode"
            ):
                # Classic Windows conhost fonts often lack U+2581..U+2587 (render [?] tofu boxes).
                self.unicode_ok = False
            else:
                self.unicode_ok = _supports_unicode(self.stream)
        else:
            self.unicode_ok = bool(unicode_ok)
        self._history = _deque([0] * self.width, maxlen=self.width)
        self._last_draw_ts = 0.0
        self._last_line_len = 0
        self._silent_since: float | None = None

    def _level_bucket(self, db: float) -> int:
        # Map [-72 dBFS .. -10 dBFS] -> [0 .. 7]
        clamped = max(-72.0, min(-10.0, float(db)))
        return int(round(((clamped + 72.0) / 62.0) * 7.0))

    def format_line(self, db: float, *, label: str = "STANDBY", now: float = 0.0) -> str:
        bucket = self._level_bucket(db)
        self._history.append(bucket)
        palette = self._UNI_BARS if self.unicode_ok else self._ASC_BARS
        wave = "".join(palette[max(0, min(7, b))] for b in self._history)
        if db <= -75.0:
            if self._silent_since is None:
                self._silent_since = now
        else:
            self._silent_since = None
        no_audio = self._silent_since is not None and (now - self._silent_since) >= 2.0
        tag = "NO AUDIO?" if no_audio else label
        raw_plain = f"[Mic] {wave} {db:5.1f} dBFS  {tag}"
        if not self.use_color:
            return raw_plain
        if no_audio:
            col = _AMBER
        elif db > -12.0:
            col = _RED
        elif db > -42.0:
            col = _GREEN
        elif db > -60.0:
            col = _CYAN
        else:
            col = _DIM
        return f"{_MUTED}[Mic]{_RESET} {col}{wave}{_RESET} {_DIM}{db:5.1f} dBFS{_RESET}  {col}{tag}{_RESET}"

    def update(self, db: float, *, label: str = "STANDBY", now: float | None = None) -> bool:
        if not self.enabled:
            return False
        import time as _time

        ts = _time.monotonic() if now is None else float(now)
        if (ts - self._last_draw_ts) < self.min_interval_s:
            return False
        self._last_draw_ts = ts
        line = self.format_line(db, label=label, now=ts)
        vis_len = _vis_len(line)
        pad = " " * max(0, self._last_line_len - vis_len)
        self._last_line_len = vis_len
        try:
            self.stream.write("\r" + line + pad)
            self.stream.flush()
            return True
        except Exception:
            return False

    def clear_line(self) -> None:
        if not self.enabled or self._last_line_len <= 0:
            return
        try:
            self.stream.write("\r" + (" " * self._last_line_len) + "\r")
            self.stream.flush()
        except Exception:
            pass
        self._last_line_len = 0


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
    return _render_pixel_rows(_LOGO_PIXELS)


def _truncate(text: str, max_len: int) -> str:
    if max_len <= 4 or len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


def _compact_key_status(brain: AeroBrain) -> tuple[str, bool]:
    parts: list[str] = []
    any_cloud = False
    cooldowns: dict[str, float] = {}
    if hasattr(brain, "provider_health_summary"):
        try:
            ph = brain.provider_health_summary()
            for pname, meta in (ph.get("providers") or {}).items():
                cd = float(meta.get("cooldown_s") or 0)
                if cd > 0:
                    cooldowns[pname] = cd
        except Exception:
            cooldowns = {}
    for name, _env, _url, _tier in PROVIDER_PORTALS:
        is_set = bool(brain.get_key(name))
        if is_set:
            any_cloud = True
        label = "OpenRouter" if name == "openrouter" else ("OpenAI" if name == "openai" else name.capitalize())
        cd = int(round(cooldowns.get(name, 0)))
        if is_set and cd > 0:
            parts.append(f"{label}=429({cd}s)")
        else:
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
    shown_ollama = False
    for prov in chain[:3]:
        if prov == "gemini":
            names.append(f"Gemini {cfg.get('gemini_model', 'gemini-2.5-flash-lite')}")
        elif prov == "groq":
            names.append(f"Groq {cfg.get('groq_model', DEFAULT_CONFIG['groq_model'])}")
        elif prov == "openrouter":
            names.append(f"OpenRouter {cfg.get('openrouter_model', '')}".strip())
        elif prov == "ollama":
            names.append(f"Ollama {cfg.get('ollama_model', 'qwen3.5:2b')} (local)")
            shown_ollama = True
    if not shown_ollama and "ollama" in chain:
        names.append("Ollama (local)")
    if not names:
        return f"Mode: {mode}"
    full = f"{mode.capitalize()}: " + " -> ".join(names)
    if len(full) <= 74:
        return full
    # Compact form so '-> Ollama (local)' is never truncated off narrow terminals.
    short_names = [
        ("OpenRouter" if p == "openrouter" else ("Ollama (local)" if p == "ollama" else p.capitalize()))
        for p in chain[:4]
    ]
    return f"{mode.capitalize()}: " + " -> ".join(short_names)


def _colorize_resource_line(hw_str: str, *, use_color: bool) -> str:
    """Color-code RAM usage % (green <75%, amber 75-88%, red >88%) without hiding text."""
    if not hw_str or not use_color:
        return hw_str
    m = re.search(r"(\d+(?:\.\d+)?)%\s*used", hw_str)
    if not m:
        return hw_str
    pct = float(m.group(1))
    col = _GREEN if pct < 75.0 else (_AMBER if pct <= 88.0 else _RED)
    return f"{col}{hw_str}{_RESET}"


def _fast_tcp_up(port: int, timeout_s: float = 0.05) -> bool:
    import socket

    try:
        with socket.create_connection(("127.0.0.1", int(port)), timeout=timeout_s):
            return True
    except OSError:
        return False


def _latest_build_stamp() -> str:
    import time as _time

    base = Path(__file__).resolve().parent
    names = ("runner.py", "router.py", "executor.py", "mission_engine.py", "terminal_ui.py")
    latest = 0.0
    for nm in names:
        fp = base / nm
        try:
            if fp.is_file():
                latest = max(latest, fp.stat().st_mtime)
        except OSError:
            pass
    return _time.strftime("%Y-%m-%d %H:%M", _time.localtime(latest)) if latest > 0 else "unknown"


def _latest_build_hhmm() -> str:
    stamp = _latest_build_stamp()
    return stamp.split(" ", 1)[1] if " " in stamp else "--:--"


def _pick_full_mic_name(mi: dict[str, Any]) -> str:
    """Prefer the longest non-WDM-KS device name (avoids MME's 31-char truncation)."""
    req = str(mi.get("resolved_label") or mi.get("requested") or "OS default").strip()
    m_idx = re.match(r"^(IN\[[^\]]+\])\s*", req)
    prefix = (m_idx.group(1) + " ") if m_idx else ""
    best = req
    for v in mi.get("variants") or []:
        if not isinstance(v, dict):
            continue
        host = str(v.get("host") or "").lower()
        if "wdm-ks" in host:
            continue
        nm = str(v.get("name") or "").strip()
        if nm and len(nm) > len(re.sub(r"^IN\[[^\]]+\]\s*", "", best)):
            best = prefix + nm
    return best


def _read_last_utterance_event() -> str:
    """Read last scrubbed event summary from utterances.jsonl (zero raw secrets)."""
    import json as _json
    import time as _time

    up = Path.home() / ".aero" / "utterances.jsonl"
    if not up.is_file():
        return "none"
    try:
        with up.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            sz = fh.tell()
            fh.seek(max(0, sz - 4096))
            tail = fh.read().decode("utf-8", errors="ignore").splitlines()
        for raw in reversed(tail):
            raw = raw.strip()
            if not raw:
                continue
            obj = _json.loads(raw)
            if isinstance(obj, dict):
                ts = float(obj.get("ts") or 0)
                hhmm = _time.strftime("%H:%M", _time.localtime(ts)) if ts > 0 else "--:--"
                st = str(obj.get("status") or "event")[:24]
                return f"{hhmm} {st}"
    except Exception:
        return "none"
    return "none"


def collect_home_pulse(
    brain: AeroBrain,
    *,
    tcp_probe: Callable[[int], bool] | None = None,
) -> dict[str, Any]:
    """Collect instant (<1s, zero HTTP, zero secrets) Home Command Center Live Pulse snapshot."""
    probe = tcp_probe or _fast_tcp_up
    whisper_up = bool(probe(8178))
    ollama_up = bool(probe(11434))

    double_space = False
    try:
        from .runner import load_voice_settings

        double_space = bool(load_voice_settings().get("double_space", False))
    except Exception:
        double_space = False

    mic_short = "OS default"
    mic_full = "OS default"
    mic_warn = ""
    try:
        from .mic_config import inspect_input_selection

        mi = inspect_input_selection()
        raw_lbl = str(mi.get("resolved_label") or mi.get("requested") or "default")
        req_name = str(mi.get("requested") or "").strip()
        mic_full = _pick_full_mic_name(mi)
        if "wdm-ks phantom only" in raw_lbl.lower() and req_name:
            mic_short = "IN[fallback] (BT WDM-KS)"
            mic_full = f"{mic_full} [BT WDM-KS offline]"
            mic_warn = f"Saved mic '{req_name[:28]}' offline (WDM-KS only) -> press 6 to check"
        elif mi.get("fallback_to_default"):
            mic_short = _truncate(raw_lbl.split("(", 1)[0].strip(), 26) + " (fallback)"
            mic_warn = "Saved mic unavailable — using OS fallback -> press 6 to check"
        else:
            mic_short = _truncate(raw_lbl, 28)
    except Exception:
        pass

    mcp_count = 0
    try:
        from .integrations import DEFAULT_MCP_CONFIG_PATH, _read_mcp_server_names

        mcp_count = sum(1 for s in _read_mcp_server_names(DEFAULT_MCP_CONFIG_PATH) if s.get("enabled"))
    except Exception:
        mcp_count = 0

    approvals_n = 0
    try:
        from .memory import MemoryStore

        approvals_n = len(MemoryStore().list_approvals(status="pending", limit=25))
    except Exception:
        approvals_n = 0

    missions_active = 0
    last_mission = "none"
    try:
        from .task_state import TaskStateStore

        ms = TaskStateStore().list_missions(limit=20)
        missions_active = sum(1 for m in ms if m.get("status") not in {"COMPLETED", "FAILED", "CANCELLED"})
        if ms:
            m0 = ms[0]
            last_mission = f"{m0.get('task_id', '?')} · {m0.get('status', '?')}"
    except Exception:
        pass

    job_label = ""
    try:
        from .job_assistant import load_job_session

        js = load_job_session()
        if js.get("role"):
            loc = str(js.get("location") or "").strip()
            job_label = f"{str(js['role'])[:20]}" + (f" ({loc[:16]})" if loc else "")
    except Exception:
        job_label = ""

    cfg = brain.load_config()
    chain = brain.provider_chain()
    active_ai = chain[0] if chain else "none"
    if active_ai == "groq":
        active_ai_lbl = f"Groq {cfg.get('groq_model', DEFAULT_CONFIG['groq_model'])}"
    elif active_ai == "gemini":
        active_ai_lbl = f"Gemini {cfg.get('gemini_model', 'gemini-2.5-flash-lite')}"
    elif active_ai == "openrouter":
        active_ai_lbl = f"OpenRouter {cfg.get('openrouter_model', '')}".strip()
    elif active_ai == "ollama":
        active_ai_lbl = f"Ollama {cfg.get('ollama_model', 'qwen3.5:2b')}"
    else:
        active_ai_lbl = active_ai

    ram_total_mb = ram_avail_mb = commit_total_mb = commit_avail_mb = 0
    vram_total_mb: int | None = None
    vram_free_mb: int | None = None
    try:
        from .resources import get_commit_totals, get_resource_snapshot

        snap = get_resource_snapshot()
        ram_total_mb = int(snap.ram_total_mb or 0)
        ram_avail_mb = int(snap.ram_avail_mb or 0)
        commit_avail_mb = int(snap.commit_avail_mb or 0)
        vram_total_mb = snap.vram_total_mb
        vram_free_mb = snap.vram_free_mb
        ct_mb, ca_mb = get_commit_totals()
        commit_total_mb = int(ct_mb or 0)
        if ca_mb > 0:
            commit_avail_mb = int(ca_mb)
    except Exception:
        pass

    any_cloud = any(bool(brain.get_key(name)) for name, _e, _u, _t in PROVIDER_PORTALS)
    attention = mic_warn or ("" if any_cloud else "No cloud API key set -> press 7 to add Gemini/Groq")

    live_line = (
        f"Live    : Mic {mic_short} · Whisper {'ON' if whisper_up else 'off'} "
        f"· Ollama {'ON' if ollama_up else 'off'} · MCP {mcp_count} cfg"
    )
    pend_parts = [f"{approvals_n} approval{'s' if approvals_n != 1 else ''}", f"{missions_active} active mission{'s' if missions_active != 1 else ''}"]
    if job_label:
        pend_parts.append(f"Jobs: {job_label}")
    pending_line = "Pending : " + " · ".join(pend_parts)
    build_stamp = _latest_build_stamp()
    return {
        "build": _latest_build_hhmm(),
        "build_stamp": build_stamp,
        "double_space": double_space,
        "whisper_up": whisper_up,
        "ollama_up": ollama_up,
        "ollama_model": str(cfg.get("ollama_model") or "qwen3.5:2b"),
        "mic_short": mic_short,
        "mic_full": mic_full,
        "active_ai": active_ai_lbl,
        "mcp_count": mcp_count,
        "approvals_n": approvals_n,
        "missions_active": missions_active,
        "last_mission": last_mission,
        "last_event": _read_last_utterance_event(),
        "job_label": job_label,
        "attention": attention,
        "live_line": live_line,
        "pending_line": pending_line,
        "ram_total_mb": ram_total_mb,
        "ram_avail_mb": ram_avail_mb,
        "vram_total_mb": vram_total_mb,
        "vram_free_mb": vram_free_mb,
        "commit_total_mb": commit_total_mb,
        "commit_avail_mb": commit_avail_mb,
    }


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
    show_tip_box = tip_override is None or bool(tip_override[0] or tip_override[1] or tip_override[2])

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
        if show_tip_box:
            plain_lines.extend(
                [
                    "",
                    f"| {tip_title}",
                    f"| {tip_body}",
                    f"| {tip_hint}",
                    "",
                ]
            )
        else:
            plain_lines.append("")
        return "\n".join(plain_lines)

    logo_rows = _render_logo_rows()
    right_budget = max(28, term_w - 19)
    # Styled title with cyan pill subtitle.
    title_trunc = _truncate(info_lines[0], right_budget)
    if subtitle and " · " in title_trunc:
        t_left, t_sub = title_trunc.split(" · ", 1)
        styled_title = f"{_ICE_BOLD}{t_left}{_RESET} {_DIM}·{_RESET} {_BADGE_BG}{_CYAN_BOLD}{t_sub}{_RESET}"
    else:
        styled_title = f"{_ICE_BOLD}{title_trunc}{_RESET}"
    # Colorize key status tokens without exposing secrets.
    ks_trunc = _truncate(info_lines[1], right_budget)
    ks_styled = (
        ks_trunc.replace("=SET", f"={_GREEN}SET{_RESET}{_MUTED}")
        .replace("=off", f"={_DIM}off{_RESET}{_MUTED}")
        .replace("=429(", f"={_AMBER}429(")
    )
    styled_info = [
        styled_title,
        f"{_MUTED}{ks_styled}{_RESET}",
        f"{_VIOLET}{_truncate(info_lines[2], right_budget)}{_RESET}",
    ]
    for idx_e, extra in enumerate(info_lines[3:]):
        trunc_e = _truncate(extra, right_budget)
        if hw_str and idx_e == 0:
            styled_info.append(_colorize_resource_line(trunc_e, use_color=True))
        else:
            styled_info.append(f"{_DIM}{trunc_e}{_RESET}")

    out_lines: list[str] = [""]
    total_rows = max(len(logo_rows), len(styled_info))
    for i in range(total_rows):
        left = logo_rows[i] if i < len(logo_rows) else " " * 12
        right = styled_info[i] if i < len(styled_info) else ""
        out_lines.append(f"  {left}   {right}" if right else f"  {left}")

    accent_w = max(36, min(term_w - 4, 88))
    if detail_lines:
        out_lines.append(f"  {_gradient_rule(accent_w, char='─', use_color=True)}")
        for ln in detail_lines:
            trunc_d = _truncate(ln, max(24, term_w - 6))
            if ":" in trunc_d:
                dk, dv = trunc_d.split(":", 1)
                low_v = dv.lower()
                v_col = _AMBER if ("offline" in low_v or "conflict" in low_v or "share device" in low_v or "error" in low_v or "paused" in low_v) else _MUTED
                out_lines.append(f"  {_CYAN}›{_RESET} {_DIM}{dk}:{_RESET}{v_col}{dv}{_RESET}")
            else:
                out_lines.append(f"  {_CYAN}›{_RESET} {_MUTED}{trunc_d}{_RESET}")

    if show_tip_box:
        bar = f"{_CYAN_BOLD}┃{_RESET}"
        out_lines.extend(
            [
                "",
                f"  {bar} {_ICE_BOLD}{_truncate(tip_title, max(24, term_w - 6))}{_RESET}",
                f"  {bar} {_MUTED}{_truncate(tip_body, max(24, term_w - 6))}{_RESET}",
                f"  {bar} {_DIM}{_truncate(tip_hint, max(24, term_w - 6))}{_RESET}",
                "",
            ]
        )
    else:
        out_lines.append("")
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
    if low == "r":
        return "refresh"
    if ch == "/":
        return "palette"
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
    numbered: bool = False,
    groups: dict[int, str] | None = None,
    exit_label: str = "cancel",
    extra_keys: set[str] | None = None,
) -> Any:
    """Interactive Up/Down/Enter/Esc menu (returns int index, None on cancel, or extra_key token)."""
    if not options:
        return None
    out = sys.stdout if stream is None else stream
    use_color = should_use_truecolor(stream=out) if color is None else bool(color)
    interactive = (key_reader is not None) or (input_fn is None and print_fn is None and _can_use_arrow_menu())
    label_w = max((len(lbl) for lbl, _d in options), default=12) + 2 if numbered else 0

    if not interactive:
        pfn = print_fn or print
        ifn = input_fn or input
        if title:
            pfn(f"\n{title}")
        for i, (label, detail) in enumerate(options):
            if groups and i in groups:
                pfn(f"  {groups[i]}")
            pad = f"{label:<{label_w}}" if numbered else label
            tail = f"  ({detail})" if detail else ""
            pfn(f"  [{i + 1}] {pad}{tail}")
        try:
            raw = (ifn(f"Select 1-{len(options)} (Enter/q to {exit_label}): ") or "").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return None
        if not raw or raw in {"q", "quit", "exit", "back"}:
            return None
        if raw == "r" and extra_keys and "refresh" in extra_keys:
            return "refresh"
        if raw.isdigit():
            idx = int(raw) - 1
            if 0 <= idx < len(options):
                return idx
        return None

    reader = key_reader or _read_nav_key
    idx = 0
    hdr_count = (1 if title else 0) + (len(groups) if groups else 0)
    total_lines = len(options) + hdr_count + 1 + (1 if groups else 0)

    def _draw(first: bool = False) -> None:
        lines: list[str] = []
        if title:
            lines.append(f"  {_WHITE_BOLD}{title}{_RESET}" if use_color else f"  {title}")
        for i, (label, detail) in enumerate(options):
            if groups and i in groups:
                if i > 0:
                    lines.append("")
                g_txt = f"  {groups[i]}"
                lines.append(f"{_CYAN}{g_txt}{_RESET}" if use_color else g_txt)
            elif groups and i == len(options) - 1 and label.strip().lower() == "exit":
                lines.append("")
            selected = i == idx
            num_prefix = f"{i + 1}  " if numbered else ""
            shown_lbl = f"{label:<{label_w}}" if numbered else label
            if use_color:
                if selected:
                    lines.append(
                        f"  {_BOLD_BLUE}❯ {num_prefix}{shown_lbl}{_RESET}{_MUTED}{detail}{_RESET}"
                        if detail
                        else f"  {_BOLD_BLUE}❯ {num_prefix}{shown_lbl}{_RESET}"
                    )
                else:
                    lines.append(
                        f"    {_DIM}{num_prefix}{_RESET}{_MUTED}{shown_lbl}{_RESET}{_DIM}{detail}{_RESET}"
                        if detail
                        else f"    {_DIM}{num_prefix}{_RESET}{_MUTED}{shown_lbl}{_RESET}"
                    )
            else:
                mark = ">" if selected else " "
                lines.append(f"  {mark} {num_prefix}{shown_lbl}{detail}" if detail else f"  {mark} {num_prefix}{label}")
        refresh_bit = " · r refresh" if (extra_keys and "refresh" in extra_keys) else ""
        hint = f"  ↑/↓ move · Enter select · 1-{min(9, len(options))} jump{refresh_bit} · Esc/q {exit_label}"
        if groups:
            lines.append("")
        lines.append(f"{_DIM}{hint}{_RESET}" if use_color else hint)

        if print_fn is not None:
            print_fn("\n".join(lines))
            return
        nonlocal total_lines
        if not first:
            out.write(f"\x1b[{total_lines}A")
        total_lines = len(lines)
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
        elif extra_keys and tok in extra_keys:
            return tok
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


_PALETTE_ALIASES: dict[str, str] = {
    "standby": "standby", "wake": "standby", "1": "standby",
    "voice": "voice", "mic-live": "voice", "2": "voice",
    "bar": "bar", "floating": "bar", "3": "bar",
    "cli": "cli", "repl": "cli", "4": "cli",
    "dash": "dashboard", "dashboard": "dashboard", "missions": "dashboard", "tasks": "dashboard", "5": "dashboard",
    "mic": "mic", "audio": "mic", "6": "mic",
    "keys": "keys", "api": "keys", "7": "keys",
    "doctor": "doctor", "eval": "doctor", "health": "doctor", "8": "doctor",
    "exit": "exit", "quit": "exit", "q": "exit", "9": "exit",
}


def _resolve_palette_command(raw: str) -> str | None:
    key = (raw or "").strip().lstrip("/").lower()
    if not key:
        return None
    if key in _PALETTE_ALIASES:
        return _PALETTE_ALIASES[key]
    for alias, target in _PALETTE_ALIASES.items():
        if len(alias) >= 3 and alias.startswith(key):
            return target
    return None


def _build_right_panel_lines(
    pulse: dict[str, Any],
    *,
    panel_w: int,
    use_color: bool,
    unicode_ok: bool,
) -> list[str]:
    """Render boxed right-side Live Status panel for wide (>=100 col) terminals."""
    import textwrap

    g = _glyphs(unicode_ok)
    inner = max(24, panel_w - 4)
    w_state = f"{g['dot_on']} UP" if pulse.get("whisper_up") else f"{g['dot_off']} off"
    o_mod = _truncate(str(pulse.get("ollama_model") or ""), 14)
    o_state = (f"{g['dot_on']} ON ({o_mod})" if o_mod else f"{g['dot_on']} ON") if pulse.get("ollama_up") else f"{g['dot_off']} off"
    mcp_lbl = f"{g['dot_on']} {int(pulse.get('mcp_count') or 0)} configured"
    mic_full = str(pulse.get("mic_full") or pulse.get("mic_short") or "OS default")
    active_ai = _truncate(str(pulse.get("active_ai") or "none"), inner - 14)
    pend_txt = f"{int(pulse.get('approvals_n') or 0)} appr {g['sep']} {int(pulse.get('missions_active') or 0)} active"
    job_txt = _truncate(str(pulse.get("job_label") or "none"), inner - 14)
    last_m = _truncate(str(pulse.get("last_mission") or "none"), inner - 14)
    last_ev = _truncate(str(pulse.get("last_event") or "none"), inner - 14)

    rows: list[tuple[str, str, str]] = [
        ("Whisper :8178", w_state, _GREEN if pulse.get("whisper_up") else _DIM),
        ("Ollama :11434", o_state, _GREEN if pulse.get("ollama_up") else _DIM),
        ("MCP Servers", mcp_lbl, _CYAN if pulse.get("mcp_count") else _DIM),
        ("Active AI", active_ai, _VIOLET),
        ("Pending", pend_txt, _AMBER if (pulse.get("approvals_n") or pulse.get("missions_active")) else _MUTED),
        ("Job Shortlist", job_txt, _MUTED),
        ("Last Mission", last_m, _GREEN if "COMPLETED" in last_m else _MUTED),
        ("Last Event", last_ev, _DIM),
    ]

    title_tag = " Live Status "
    top_fill = max(1, panel_w - 3 - len(title_tag))
    top_raw = f"{g['tl']}{g['h']}{title_tag}{g['h'] * top_fill}{g['tr']}"
    bot_raw = f"{g['bl']}{g['h'] * (panel_w - 2)}{g['br']}"
    lines: list[str] = [f"{_SLATE}{g['tl']}{g['h']}{_RESET}{_CYAN_BOLD}{title_tag}{_RESET}{_SLATE}{g['h'] * top_fill}{g['tr']}{_RESET}" if use_color else top_raw]

    def _box_line(content: str) -> str:
        padded = _pad_vis(content, inner)
        if use_color:
            return f"{_SLATE}{g['v']}{_RESET} {padded} {_SLATE}{g['v']}{_RESET}"
        return f"{g['v']} {padded} {g['v']}"

    for r_idx, (k, v, col) in enumerate(rows):
        if r_idx == 4:
            # Visual divider between runtime services and workspace activity.
            sep_line = f"{g['h'] * max(10, inner)}"
            lines.append(_box_line(f"{_SLATE}{sep_line}{_RESET}" if use_color else sep_line))
        k_s = f"{k:<13}"
        if use_color:
            lines.append(_box_line(f"{_DIM}{k_s}{_RESET} {col}{_truncate(v, inner - 14)}{_RESET}"))
        else:
            lines.append(_box_line(f"{k_s} {_truncate(v, inner - 14)}"))

    mic_wrapped = textwrap.wrap(mic_full, width=max(12, inner - 14))[:4] or ["OS default"]
    for mi_i, chunk in enumerate(mic_wrapped):
        k_s = f"{'Mic' if mi_i == 0 else '':<13}"
        col = _AMBER if "offline" in mic_full.lower() or "fallback" in mic_full.lower() else _MUTED
        if use_color:
            lines.append(_box_line(f"{_DIM}{k_s}{_RESET} {col}{chunk}{_RESET}"))
        else:
            lines.append(_box_line(f"{k_s} {chunk}"))

    lines.append(f"{_SLATE}{bot_raw}{_RESET}" if use_color else bot_raw)
    return lines


def render_command_center_frame(
    brain: AeroBrain,
    pulse: dict[str, Any],
    options: list[tuple[str, str]],
    groups: dict[int, str],
    selected_idx: int,
    *,
    width: int | None = None,
    color: bool | None = None,
    unicode_ok: bool | None = None,
    cwd: str | Path | None = None,
) -> str:
    """Render responsive Aero Command Center (two-column >=100 cols, single-column <100 cols)."""
    use_color = should_use_truecolor() if color is None else bool(color)
    uni_ok = _supports_unicode() if unicode_ok is None else bool(unicode_ok)
    g = _glyphs(uni_ok)
    term_w = int(width) if width is not None else shutil.get_terminal_size((100, 28)).columns
    two_col = term_w >= 112
    cwd_str = str(cwd if cwd is not None else os.getcwd()).replace("\\", "/")
    build_lbl = f"Build {pulse.get('build_stamp') or pulse.get('build') or 'unknown'}"
    pills = _format_provider_pills(brain, use_color=use_color, unicode_ok=uni_ok)
    cfg_mode = str(brain.load_config().get("mode") or "auto").capitalize()

    out: list[str] = []
    # 1. Header (dedicated 4-row Glacial Aurora prism logo + gradient accent rule).
    title_l = f"Aero Command Center {g['sep']} v{AERO_CLI_VERSION}"
    meta_l = f"{g['diamond']} {cfg_mode} {g['sep']} {cwd_str}"
    if use_color and term_w >= 58:
        logo = _render_logo_rows_compact()
        rb = max(32, term_w - 19)
        title_badge = f"{_ICE_BOLD}Aero Command Center{_RESET}  {_BADGE_BG}{_CYAN_BOLD} v{AERO_CLI_VERSION} {_RESET}"
        title_plain_len = len("Aero Command Center") + 2 + len(f" v{AERO_CLI_VERSION} ")
        gap_title = max(2, rb - title_plain_len - len(build_lbl))
        meta_clean = f"{cfg_mode} {g['sep']} {cwd_str}"
        hdr_rows = [
            title_badge + (" " * gap_title) + f"{_DIM}{build_lbl}{_RESET}",
            pills,
            f"{_CYAN}{g['diamond']}{_RESET} {_DIM}{_truncate(meta_clean, max(20, rb - 2))}{_RESET}",
            _gradient_rule(max(24, rb), char="─", use_color=True),
        ]
        out.append("")
        for i in range(4):
            out.append(f"  {logo[i]}   {hdr_rows[i]}" if hdr_rows[i] else f"  {logo[i]}")
    else:
        out.append(f"  [A]  {title_l}  ({build_lbl})")
        out.append(f"       {strip_ansi(pills)}")
        out.append(f"       {_truncate(meta_l, max(24, term_w - 8))}")

    out.append("")
    # 2. Exact Resource Bars (compact rounded card on wide color terminals; clean lines otherwise).
    bar_w = 14 if two_col else 10
    ram_ln = _render_meter_bar("RAM", pulse.get("ram_total_mb"), pulse.get("ram_avail_mb"), bar_w=bar_w, use_color=use_color, unicode_ok=uni_ok)
    vram_ln = _render_meter_bar("VRAM", pulse.get("vram_total_mb"), pulse.get("vram_free_mb"), bar_w=bar_w, use_color=use_color, unicode_ok=uni_ok)
    cmt_ln = _render_meter_bar("Commit", pulse.get("commit_total_mb"), pulse.get("commit_avail_mb"), bar_w=bar_w, use_color=use_color, unicode_ok=uni_ok)
    if use_color and uni_ok and two_col:
        res_w = max(56, term_w - 4)
        res_inner = res_w - 4
        r_tag = " System Health "
        r_fill = max(1, res_w - 3 - len(r_tag))
        out.append(f"  {_SLATE}{g['tl']}{g['h']}{_RESET}{_CYAN_BOLD}{r_tag}{_RESET}{_SLATE}{g['h'] * r_fill}{g['tr']}{_RESET}")
        for mln in (ram_ln, vram_ln, cmt_ln):
            out.append(f"  {_SLATE}{g['v']}{_RESET} {_pad_vis(mln[2:], res_inner)} {_SLATE}{g['v']}{_RESET}")
        out.append(f"  {_SLATE}{g['bl']}{g['h'] * (res_w - 2)}{g['br']}{_RESET}")
    else:
        out.append(ram_ln)
        out.append(vram_ln)
        out.append(cmt_ln)

    if pulse.get("attention"):
        att = f"! {pulse['attention']}"
        out.append(f"  {_AMBER}{_truncate(att, max(28, term_w - 4))}{_RESET}" if use_color else f"  {_truncate(att, max(28, term_w - 4))}")

    out.append("")
    # 3. Main Menu Lines
    if two_col:
        panel_w = min(44, max(36, term_w // 2 - 4))
        left_w = max(48, term_w - panel_w - 4)
        lbl_w = max((len(l) for l, _d in options), default=18) + 2
        desc_budget = max(12, left_w - lbl_w - 11)
        m_hdr_w = left_w - 2
        left_lines: list[str] = [f"  {_SLATE}{g['h'] * max(12, m_hdr_w - 2)}{_RESET}" if use_color else (g["h"] * m_hdr_w)]
        for i, (label, detail) in enumerate(options):
            if i in groups:
                if i > 0:
                    left_lines.append("")
                g_lbl = groups[i]
                g_rule = g["h"] * max(4, m_hdr_w - len(g_lbl) - 5)
                left_lines.append(f"  {_VIOLET_BOLD}{g_lbl}{_RESET} {_SLATE}{g_rule}{_RESET}" if use_color else f"  {g_lbl}")
            elif i == len(options) - 1 and label.strip().lower() == "exit":
                left_lines.append(f"  {_SLATE}{g['h'] * (left_w - 4)}{_RESET}" if use_color else f"  {g['h'] * (left_w - 4)}")
            short_d = _truncate(detail, desc_budget)
            shown_lbl = f"{label:<{lbl_w}}"
            if i == selected_idx:
                raw_row = f"  {g['sel']} {i + 1}  {shown_lbl}{short_d}"
                left_lines.append(
                    f"  {_SEL_BG}{_CYAN_BOLD}┃ {g['sel']} [{i + 1}] {_ICE_BOLD}{shown_lbl}{_RESET}{_SEL_BG}{_MUTED}{_pad_vis(short_d, desc_budget)} {_RESET}"
                    if use_color
                    else raw_row
                )
            else:
                if use_color:
                    left_lines.append(f"    {_DIM}[{i + 1}] {_RESET}{_MUTED}{shown_lbl}{_RESET}{_DIM}{short_d}{_RESET}")
                else:
                    left_lines.append(f"    {i + 1}  {shown_lbl}{short_d}")
        right_lines = _build_right_panel_lines(pulse, panel_w=panel_w, use_color=use_color, unicode_ok=uni_ok)
        max_rows = max(len(left_lines), len(right_lines))
        for ri in range(max_rows):
            lv = _pad_vis(left_lines[ri] if ri < len(left_lines) else "", left_w)
            rv = right_lines[ri] if ri < len(right_lines) else ""
            out.append(f"{lv}  {rv}" if rv else lv)
    else:
        lbl_w = max((len(l) for l, _d in options), default=16) + 2
        out.append(f"  {_SLATE}{g['h'] * max(20, term_w - 4)}{_RESET}" if use_color else f"  {g['h'] * max(20, term_w - 4)}")
        out.append(f"  {_MUTED}{_truncate(str(pulse.get('live_line') or ''), max(24, term_w - 4))}{_RESET}" if use_color else f"  {_truncate(str(pulse.get('live_line') or ''), max(24, term_w - 4))}")
        out.append(f"  {_DIM}{_truncate(str(pulse.get('pending_line') or ''), max(24, term_w - 4))}{_RESET}" if use_color else f"  {_truncate(str(pulse.get('pending_line') or ''), max(24, term_w - 4))}")
        for i, (label, detail) in enumerate(options):
            if i in groups:
                out.append("")
                out.append(f"  {_VIOLET_BOLD}{groups[i]}{_RESET}" if use_color else f"  {groups[i]}")
            elif i == len(options) - 1 and label.strip().lower() == "exit":
                out.append("")
            desc_b = max(8, term_w - lbl_w - 12)
            sd = _truncate(detail, desc_b)
            shown_lbl = f"{label:<{lbl_w}}"
            if i == selected_idx:
                out.append(
                    f"  {_SEL_BG}{_CYAN_BOLD}┃ {g['sel']} [{i + 1}] {_ICE_BOLD}{shown_lbl}{_RESET}{_SEL_BG}{_MUTED}{sd}{_RESET}"
                    if use_color
                    else f"  {g['sel']} {i + 1}  {shown_lbl}{sd}"
                )
            else:
                out.append(
                    f"    {_DIM}[{i + 1}] {_RESET}{_MUTED}{shown_lbl}{_RESET}{_DIM}{sd}{_RESET}"
                    if use_color
                    else f"    {i + 1}  {shown_lbl}{sd}"
                )

    out.append("")
    if use_color:
        nav_k = "↑/↓" if uni_ok else "up/dn"
        sep = f" {_SLATE}{g['sep']}{_RESET} "
        out.append(
            f"  {_CYAN}{nav_k}{_RESET} {_DIM}move{_RESET}{sep}"
            f"{_CYAN}Enter{_RESET} {_DIM}select{_RESET}{sep}"
            f"{_CYAN}1-9{_RESET} {_DIM}jump{_RESET}{sep}"
            f"{_CYAN}/{_RESET} {_DIM}palette{_RESET}{sep}"
            f"{_CYAN}r{_RESET} {_DIM}refresh{_RESET}{sep}"
            f"{_CYAN}Esc/q{_RESET} {_DIM}exit{_RESET}"
        )
    else:
        footer = f"  {('↑/↓' if uni_ok else 'up/dn')} move {g['sep']} Enter select {g['sep']} 1-9 jump {g['sep']} / palette {g['sep']} r refresh {g['sep']} Esc/q exit"
        out.append(footer)
    return "\n".join(out)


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
    pulse_fn: Callable[[AeroBrain], dict[str, Any]] | None = None,
    width: int | None = None,
    unicode_ok: bool | None = None,
    stream: TextIO | None = None,
) -> str:
    """Interactive Aero Command Center launcher (responsive, zero flicker, live bars, '/' palette)."""
    pfn = print_fn or print
    ifn = input_fn or input
    out = sys.stdout if stream is None else stream
    get_pulse = pulse_fn or collect_home_pulse
    interactive = (key_reader is not None) or (input_fn is None and print_fn is None and _can_use_arrow_menu())
    reader = key_reader or _read_nav_key

    def _build_opts(ds_on: bool) -> list[tuple[str, str]]:
        return [
            ("Start Standby Voice", "already running — opens CLI" if standby_running else f"Wake word {('·' if (unicode_ok if unicode_ok is not None else _supports_unicode(out)) else '|')} Double-Space: {'on' if ds_on else 'off'}"),
            ("Start Continuous Voice", "Mic active (EN / Hinglish / HI)"),
            ("Floating Control Bar", "Always-on-top mini bar + Stop"),
            ("Open Aero CLI (REPL)", "/task, /plan, /jobs, /news, /office"),
            ("Missions & Dashboard", "Tasks, artifacts & approvals"),
            ("Mic & Audio Check", "Switch mic, test dBFS, BT check"),
            ("API Keys & Multimodal Models", "Gemini, Groq, OpenRouter, VLM"),
            ("Doctor & Quick Eval", "Whisper, Ollama, MCP, cooldowns"),
            ("Exit", "Close this window"),
        ]

    groups = {0: "VOICE", 3: "WORKSPACE", 5: "SETUP & HEALTH"}

    while True:
        pulse = get_pulse(brain)
        options = _build_opts(bool(pulse.get("double_space")))
        if not interactive:
            frame = render_command_center_frame(
                brain, pulse, options, groups, 0, width=width, color=color, unicode_ok=unicode_ok
            )
            pfn(frame)
            try:
                raw = (ifn("Select 1-9, /command, r=refresh, or q=exit: ") or "").strip().lower()
            except (EOFError, KeyboardInterrupt):
                return "exit"
            if not raw or raw in {"q", "quit", "exit"}:
                return "exit"
            if raw == "r":
                continue
            if raw.startswith("/"):
                pal = _resolve_palette_command(raw)
                if pal == "keys":
                    run_keys_wizard(brain, input_fn=input_fn, secret_fn=secret_fn, print_fn=print_fn, key_reader=key_reader)
                    continue
                if pal is not None:
                    return "cli" if (pal == "standby" and standby_running) else pal
                continue
            if raw.isdigit():
                idx = int(raw) - 1
                if 0 <= idx < len(options):
                    if idx == 6:
                        run_keys_wizard(brain, input_fn=input_fn, secret_fn=secret_fn, print_fn=print_fn, key_reader=key_reader)
                        continue
                    return {0: "cli" if standby_running else "standby", 1: "voice", 2: "bar", 3: "cli", 4: "dashboard", 5: "mic", 7: "doctor", 8: "exit"}.get(idx, "exit")
            return "exit"

        idx = 0
        prev_lines = 0

        def _draw(first: bool = False) -> None:
            nonlocal prev_lines
            frame = render_command_center_frame(
                brain, pulse, options, groups, idx, width=width, color=color, unicode_ok=unicode_ok
            )
            if print_fn is not None:
                print_fn(frame)
                return
            lines = frame.split("\n")
            if first:
                if should_use_truecolor(stream=out):
                    out.write("\x1b[2J\x1b[H")
                    out.flush()
                else:
                    out.write("\x1b[2J\x1b[H")
                    out.flush()
            elif prev_lines > 0:
                out.write(f"\x1b[{prev_lines}A")
            for ln in lines:
                out.write(f"\r\x1b[2K{ln}\n")
            if len(lines) < prev_lines:
                for _ in range(prev_lines - len(lines)):
                    out.write("\r\x1b[2K\n")
            out.flush()
            prev_lines = max(prev_lines, len(lines))

        _draw(first=True)
        pick: int | None = None
        do_refresh = False
        while True:
            tok = reader()
            if tok == "up":
                idx = (idx - 1) % len(options)
                _draw(first=False)
            elif tok == "down":
                idx = (idx + 1) % len(options)
                _draw(first=False)
            elif tok == "enter":
                pick = idx
                break
            elif tok in {"esc", "quit"}:
                return "exit"
            elif tok == "refresh":
                do_refresh = True
                break
            elif tok == "palette":
                if print_fn is None:
                    out.write("\r\x1b[2K  ")
                    out.flush()
                try:
                    raw_pal = (ifn("/") or "").strip()
                except (EOFError, KeyboardInterrupt):
                    raw_pal = ""
                pal = _resolve_palette_command(raw_pal)
                if pal == "keys":
                    pick = 6
                    break
                if pal is not None:
                    return "cli" if (pal == "standby" and standby_running) else pal
                do_refresh = True
                break
            elif tok.isdigit():
                jump = int(tok) - 1
                if 0 <= jump < len(options):
                    pick = jump
                    break
        if do_refresh:
            continue
        if pick is None or pick == 8:
            return "exit"
        if pick == 6:
            run_keys_wizard(brain, input_fn=input_fn, secret_fn=secret_fn, print_fn=print_fn, key_reader=key_reader)
            continue
        return {
            0: "cli" if standby_running else "standby",
            1: "voice",
            2: "bar",
            3: "cli",
            4: "dashboard",
            5: "mic",
            7: "doctor",
        }.get(int(pick), "exit")
