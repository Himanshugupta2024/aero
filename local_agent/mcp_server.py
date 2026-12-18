"""Stdio MCP server exposing local Aero UIA, WinRT OCR, screen observation, and Windows automation."""

from __future__ import annotations

import ctypes
import io
import json
import sys
from ctypes import wintypes
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP, Image as McpImage

from freefall.safety.killswitch import KillSwitch

from .executor import WindowsExecutor, _foreground_info
from .models import Intent
from .router import IntentRouter

mcp = FastMCP("aero-local")

_ROUTER: IntentRouter | None = None
_EXECUTOR: WindowsExecutor | None = None


def _get_router() -> IntentRouter:
    global _ROUTER
    if _ROUTER is None:
        _ROUTER = IntentRouter()
    return _ROUTER


def _get_executor() -> WindowsExecutor:
    global _EXECUTOR
    if _EXECUTOR is None:
        r = _get_router()
        _EXECUTOR = WindowsExecutor(overlay=None, killswitch=KillSwitch(), brain=r.brain, memory=r.memory)
    return _EXECUTOR


@mcp.tool()
def desktop_observe(max_edge: int = 1280) -> list[Any]:
    """Capture current primary screen snapshot plus active foreground window title and cursor coordinates."""
    import mss
    from PIL import Image

    ctypes.windll.user32.SetProcessDPIAware()
    hwnd, title = _foreground_info()
    pt = wintypes.POINT()
    ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))

    mss_cls = getattr(mss, "MSS", mss.mss)
    with mss_cls() as sct:
        mon = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
        raw = sct.grab(mon)
        im = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")

    w, h = im.size
    cap = max(320, min(1920, int(max_edge)))
    if max(w, h) > cap:
        scale = cap / float(max(w, h))
        im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)

    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    meta = json.dumps(
        {
            "foreground_hwnd": hwnd,
            "foreground_title": title,
            "cursor": [int(pt.x), int(pt.y)],
            "capture_size": list(im.size),
            "screen_size": [w, h],
        }
    )
    return [meta, McpImage(data=buf.getvalue(), format="png")]


@mcp.tool()
def desktop_click(query: str, button: str = "left", count: int = 1) -> str:
    """Locate a UI button or label via warm Windows UIA or WinRT OCR and click/invoke it."""
    q = (query or "").strip()
    if not q:
        return "Missing target query."
    res = _get_executor().run_one(
        Intent("click_target", target=q, args={"button": button, "count": int(count)}, raw_text=f"click {q}")
    )
    return f"ok={res.ok} | {res.message}"


@mcp.tool()
def desktop_fill(field_label: str, text: str) -> str:
    """Set text into a named field/input using Windows UIA ValuePattern or click+paste fallback."""
    fld = (field_label or "").strip()
    if not fld:
        return "Missing field_label."
    res = _get_executor().run_one(Intent("fill_field", target=fld, args={"text": text}, raw_text=f"fill {fld}"))
    return f"ok={res.ok} | {res.message}"


@mcp.tool()
def desktop_run(command: str) -> str:
    """Parse and run a natural-language Windows automation command (destructive confirm=True actions refused over MCP)."""
    cmd = (command or "").strip()
    if not cmd:
        return "Missing command."
    intents = _get_router().route_with_llm(cmd)
    if not intents:
        return f"Not understood: {cmd!r}"
    if any(i.confirm for i in intents):
        return f"Refused over MCP (-32001): '{cmd}' requires local confirmation."
    results = _get_executor().run_all(intents)
    if results:
        _get_router().remember(cmd, results[-1].message)
    return " | ".join(f"{'OK' if r.ok else 'FAIL'}: {r.message}" for r in results)


@mcp.tool()
def desktop_info(metric: str = "battery") -> str:
    """Read instant local Windows system info: 'time', 'date', or 'battery'."""
    m = (metric or "battery").strip().lower()
    if m not in {"time", "date", "battery"}:
        return "Supported metrics: time, date, battery."
    res = _get_executor().run_one(Intent("system_info", target=m, raw_text=m))
    return res.message


@mcp.tool()
def desktop_schedule(action: str, time_hhmm: str = "", task_cmd: str = "") -> str:
    """Manage local Aero Windows Task Scheduler jobs: action='list' | 'daily' | 'delete'."""
    act = (action or "list").strip().lower()
    ex = _get_executor()
    if act == "list":
        res = ex.run_one(Intent("schedule", target="list", raw_text="list schedules"))
        return res.message
    if act == "daily":
        res = ex.run_one(Intent("schedule", target="daily", args={"time": time_hhmm, "task": task_cmd}, raw_text=task_cmd))
        return f"ok={res.ok} | {res.message}"
    if act == "delete":
        return "Refused over MCP (-32001): deleting scheduled tasks requires local confirmation."
    return "Supported actions: list, daily."


def mcp_config_snippet() -> dict[str, Any]:
    """Return copy-pasteable stdio mcpServers snippet pointing directly at voice-venv."""
    root = str(Path(__file__).resolve().parent.parent)
    return {
        "mcpServers": {
            "aero-local": {
                "command": sys.executable,
                "args": ["-m", "local_agent.mcp_server"],
                "cwd": root,
            }
        }
    }


def main() -> int:
    mcp.run(transport="stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
