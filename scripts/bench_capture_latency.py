"""Disposable-window AWGC v3 capture latency benchmark (never captures real desktop).

Measures native D3D11 staging copy (`copy_ms`), C# 8x5 tile hash (`hash_ms`), CPU RGB
downscale (`downscale_ms`), pipe bandwidth (`ipc_mb_per_s`), and `used_warp` honestly,
separating unchanged-frame skips from full-frame transfers.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from local_agent.live_capture import CaptureTarget, WgcBridgeBackend, default_wgc_bridge_exe


def run_benchmark(duration_s: float = 6.0, fps: float = 12.0, changed_only: bool = True) -> dict:
    import tkinter as tk

    exe = default_wgc_bridge_exe()
    if not exe:
        return {"ok": False, "error": "AeroCaptureBridge.exe not built"}

    root = tk.Tk()
    root.title("Aero AWGC v3 Disposable Bench")
    root.geometry("640x400+120+120")
    canvas = tk.Canvas(root, width=640, height=400, bg="#0b1220", highlightthickness=0)
    canvas.pack(fill="both", expand=True)
    rect = canvas.create_rectangle(40, 140, 140, 240, fill="#38bdf8", outline="")
    label = canvas.create_text(320, 40, text="STATIC PHASE", fill="#e2e8f0", font=("Segoe UI", 16, "bold"))
    root.update_idletasks()
    root.update()

    hwnd = int(root.winfo_id())
    if sys.platform == "win32":
        import ctypes

        hwnd = int(ctypes.windll.user32.GetAncestor(hwnd, 2) or hwnd)

    backend = WgcBridgeBackend(
        bridge_exe=exe,
        max_width=1280,
        changed_only=changed_only,
        heartbeat_ms=2000,
        change_threshold=0.03,
    )
    target = CaptureTarget(kind="window", hwnd=hwnd, expected_proc="")
    if not backend.start(target, fps=fps):
        st = backend.stats()
        root.destroy()
        return {"ok": False, "error": st.get("last_error", "start_failed"), "stats": st}

    t0 = time.monotonic()
    pos_x = 40
    phase_change_s = duration_s * 0.5
    try:
        while (time.monotonic() - t0) < duration_s:
            elapsed = time.monotonic() - t0
            if elapsed < phase_change_s:
                # Repaint the identical static color so WGC emits compositor frames for the unchanged-gate test.
                canvas.itemconfig(rect, fill="#38bdf8")
            else:
                pos_x = 40 + int(((elapsed - phase_change_s) * 260.0) % 480)
                canvas.coords(rect, pos_x, 140, pos_x + 100, 240)
                canvas.itemconfig(label, text=f"MOVING PHASE t={elapsed:.1f}s")
            root.update_idletasks()
            root.update()
            # Drain latest buffered frame cleanly so credits keep flowing.
            f = backend.buffer.pop_latest(max_age_ms=2000.0)
            if f is not None:
                f.release()
            time.sleep(0.03)
    finally:
        stats = backend.stats()
        backend.stop()
        try:
            root.destroy()
        except Exception:
            pass

    return {"ok": True, "duration_s": round(duration_s, 2), "fps_target": fps, **stats}


if __name__ == "__main__":
    dur = float(sys.argv[1]) if len(sys.argv) > 1 else 6.0
    print(json.dumps(run_benchmark(duration_s=dur, fps=12.0, changed_only=True), indent=2))
