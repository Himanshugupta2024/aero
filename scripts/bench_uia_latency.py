"""Disposable-window warm latency benchmark: PowerShell STA vs direct COM UIA.

Never captures or inspects unrelated desktop windows — creates a throwaway tkinter
window with buttons and a masked Entry (`show='*'`).
"""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from local_agent import screen_find


def _pct(samples: list[float], p: float) -> float:
    if not samples:
        return 0.0
    s = sorted(samples)
    idx = min(len(s) - 1, int(round((len(s) - 1) * p)))
    return round(s[idx], 3)


def _measure_backend(backend: str, hwnd: int, iters: int = 30) -> dict:
    old = os.environ.get("AERO_UIA_BACKEND")
    os.environ["AERO_UIA_BACKEND"] = backend
    try:
        # Cold call (includes PS spawn or COM typelib load/init on first call).
        t_c0 = time.perf_counter()
        dump0 = screen_find._PS_BRIDGE.request({"op": "uia_hwnd_dump", "hwnd": hwnd}, timeout_s=5.0)
        cold_ms = round((time.perf_counter() - t_c0) * 1000.0, 3)

        dump_ms: list[float] = []
        pw_ms: list[float] = []
        pw_count = 0
        for _ in range(iters):
            t0 = time.perf_counter()
            screen_find._PS_BRIDGE.request({"op": "uia_hwnd_dump", "hwnd": hwnd}, timeout_s=3.0)
            dump_ms.append((time.perf_counter() - t0) * 1000.0)

            t1 = time.perf_counter()
            rects, ok, _err = screen_find.uia_password_rects_checked(hwnd=hwnd, timeout_s=3.0)
            pw_ms.append((time.perf_counter() - t1) * 1000.0)
            if ok:
                pw_count = len(rects)

        return {
            "backend": backend,
            "cold_dump_ms": cold_ms,
            "dump_count": len(dump0),
            "pw_count": pw_count,
            "dump_p50_ms": round(statistics.median(dump_ms), 3),
            "dump_p95_ms": _pct(dump_ms, 0.95),
            "pw_p50_ms": round(statistics.median(pw_ms), 3),
            "pw_p95_ms": _pct(pw_ms, 0.95),
        }
    finally:
        if old is None:
            os.environ.pop("AERO_UIA_BACKEND", None)
        else:
            os.environ["AERO_UIA_BACKEND"] = old


def main() -> None:
    ps_helper = (
        "Add-Type -AssemblyName System.Windows.Forms; "
        "$f = New-Object System.Windows.Forms.Form; "
        "$f.Text = 'Aero UIA Latency Bench'; $f.Width = 420; $f.Height = 290; $f.StartPosition = 'Manual'; $f.Left = 120; $f.Top = 120; "
        "for ($i=0; $i -lt 6; $i++) { $b = New-Object System.Windows.Forms.Button; $b.Text = \"Bench Button $i\"; $b.Left = 20; $b.Top = 16 + ($i*32); $b.Width = 160; $f.Controls.Add($b) }; "
        "$t = New-Object System.Windows.Forms.TextBox; $t.UseSystemPasswordChar = $true; $t.Text = 'bench-masked'; $t.Left = 200; $t.Top = 20; $t.Width = 180; $f.Controls.Add($t); "
        "$f.add_Shown({ [Console]::Out.WriteLine($f.Handle.ToInt64()); [Console]::Out.Flush() }); "
        "[System.Windows.Forms.Application]::Run($f)"
    )
    proc = subprocess.Popen(
        ["powershell", "-NoProfile", "-STA", "-Command", ps_helper],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        assert proc.stdout is not None
        hwnd = int(proc.stdout.readline().strip())
        # Small settle so UIA provider attaches cleanly for both backends.
        time.sleep(0.15)
        ps_res = _measure_backend("ps", hwnd, iters=30)
        com_res = _measure_backend("com", hwnd, iters=30)
        out = {
            "iters": 30,
            "ps": ps_res,
            "com": com_res,
            "speedup_cold": round(ps_res["cold_dump_ms"] / max(0.001, com_res["cold_dump_ms"]), 2),
            "speedup_dump_p50": round(ps_res["dump_p50_ms"] / max(0.001, com_res["dump_p50_ms"]), 2),
            "speedup_pw_p50": round(ps_res["pw_p50_ms"] / max(0.001, com_res["pw_p50_ms"]), 2),
        }
        print(json.dumps(out, indent=2))
    finally:
        screen_find._PS_BRIDGE.close()
        try:
            proc.terminate()
            proc.wait(timeout=2.0)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
