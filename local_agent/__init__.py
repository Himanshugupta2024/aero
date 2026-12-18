"""Local deterministic + Aero hybrid Windows voice agent."""

from __future__ import annotations

import os


def enable_dpi_awareness() -> None:
    """Align Win32 GetSystemMetrics/SendInput with physical pixels (UIA, OCR, mss, overlay)."""
    if os.name != "nt":
        return
    try:
        import ctypes

        u32 = ctypes.windll.user32
        fn_ctx = getattr(u32, "SetProcessDpiAwarenessContext", None)
        if fn_ctx is not None:
            fn_ctx.argtypes = [ctypes.c_void_p]
            fn_ctx.restype = ctypes.c_bool
            if fn_ctx(ctypes.c_void_p(-4)):  # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
                return
    except Exception:
        pass
    try:
        import ctypes

        if ctypes.windll.shcore.SetProcessDpiAwareness(2) == 0:
            return
    except Exception:
        pass
    try:
        import ctypes

        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


enable_dpi_awareness()
