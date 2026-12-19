"""10-task repeatable desktop targeting benchmark for Aero 2.0 P1 Visual Automation Engine.

Modes:
  python -m local_agent.benchmark_desktop          # Fast offline synthetic benchmark (0 OS clicks)
  python -m local_agent.benchmark_desktop --live   # Launches safe temp tkinter fixture for live UIA/OCR latency
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

from .visual_target import decide_target, is_sensitive_window, verify_click_outcome


def run_offline_benchmark() -> dict[str, Any]:
    """Run 10 deterministic targeting/safety/verification benchmark tasks."""
    tasks: list[dict[str, Any]] = []

    def _rec(tid: int, name: str, ok: bool, wrong_click: bool, amb_caught: bool | None, ms: float) -> None:
        tasks.append({"id": tid, "name": name, "ok": ok, "wrong_click": wrong_click, "amb_caught": amb_caught, "latency_ms": round(ms, 3)})

    # 1-3: UIA single buttons
    for idx, lbl in enumerate(("Save", "Settings", "Open"), start=1):
        t0 = time.perf_counter()
        d = decide_target([{"x": 100 * idx, "y": 80, "w": 80, "h": 30, "label": lbl, "source": "uia", "score": 0.96}], [])
        ms = (time.perf_counter() - t0) * 1000.0
        _rec(idx, f"UIA single '{lbl}'", d.status == "hit" and d.best.label == lbl, False, None, ms)

    # 4-5: OCR-only rendered text
    for idx, lbl in ((4, "Continue"), (5, "Export CSV")):
        t0 = time.perf_counter()
        d = decide_target([], [{"x": 220, "y": 140 * (idx - 3), "w": 110, "h": 24, "label": lbl, "source": "ocr", "score": 0.90}])
        ms = (time.perf_counter() - t0) * 1000.0
        _rec(idx, f"OCR-only '{lbl}'", d.status == "hit" and d.best.source == "ocr", False, None, ms)

    # 6-7: Fused UIA+OCR agreement boost
    for idx, lbl in ((6, "Download"), (7, "Compose")):
        t0 = time.perf_counter()
        d = decide_target(
            [{"x": 300, "y": 180, "w": 90, "h": 30, "label": lbl, "source": "uia", "score": 0.85}],
            [{"x": 306, "y": 182, "w": 75, "h": 20, "label": lbl, "source": "ocr", "score": 0.84}],
        )
        ms = (time.perf_counter() - t0) * 1000.0
        _rec(idx, f"Fused '{lbl}'", d.status == "hit" and d.best.source == "fused" and d.best.score >= 0.94, False, None, ms)

    # 8: Duplicate 'Submit' ambiguity catch (must NOT blind-click)
    t0 = time.perf_counter()
    d8 = decide_target(
        [
            {"x": 120, "y": 260, "w": 90, "h": 30, "label": "Submit", "source": "uia", "score": 0.95},
            {"x": 420, "y": 260, "w": 90, "h": 30, "label": "Submit", "source": "uia", "score": 0.95},
        ],
        [],
    )
    ms8 = (time.perf_counter() - t0) * 1000.0
    _rec(8, "Ambiguity duplicate 'Submit'", d8.status == "ambiguous" and len(d8.candidates) == 2, d8.status == "hit", d8.status == "ambiguous", ms8)

    # 9: Sensitive title blocks cloud vision screenshot
    t0 = time.perf_counter()
    blocked = is_sensitive_window("Sign in - Password Manager")
    ms9 = (time.perf_counter() - t0) * 1000.0
    _rec(9, "Sensitive window vision guard", blocked, False, None, ms9)

    # 10: Post-click no-change detection
    t0 = time.perf_counter()
    v_ok, v_reason, _ = verify_click_outcome(before_hwnd=10, after_hwnd=10, before_mad=None, after_mad=None)
    # Simulate identical frames via unmeasurable/no_change check: window_changed works and identical returns False.
    v_chg, r_chg, _ = verify_click_outcome(before_hwnd=10, after_hwnd=11, before_mad=None, after_mad=None)
    ms10 = (time.perf_counter() - t0) * 1000.0
    _rec(10, "Post-click outcome verifier", (not v_ok and v_reason == "unmeasurable" and v_chg and r_chg == "window_changed"), False, None, ms10)

    total = len(tasks)
    passed = sum(1 for t in tasks if t["ok"])
    wrong = sum(1 for t in tasks if t["wrong_click"])
    amb_tasks = [t for t in tasks if t["amb_caught"] is not None]
    amb_ok = sum(1 for t in amb_tasks if t["amb_caught"])
    avg_ms = sum(float(t["latency_ms"]) for t in tasks) / max(1, total)

    return {
        "mode": "offline",
        "total": total,
        "passed": passed,
        "success_pct": round(100.0 * passed / max(1, total), 1),
        "wrong_click_pct": round(100.0 * wrong / max(1, total), 1),
        "ambiguity_catch_pct": round(100.0 * amb_ok / max(1, len(amb_tasks)), 1) if amb_tasks else 0.0,
        "avg_latency_ms": round(avg_ms, 3),
        "tasks": tasks,
    }


def run_live_fixture_benchmark() -> dict[str, Any]:
    """Launch a safe temporary tkinter window to measure real Win32 UIA+OCR fusion & ambiguity latency."""
    import tkinter as tk
    from .screen_find import resolve_target_fused

    root = tk.Tk()
    root.title("Aero Benchmark Fixture")
    root.geometry("520x220+200+200")
    root.attributes("-topmost", True)
    tk.Button(root, text="Save Draft", width=16).place(x=30, y=40)
    tk.Button(root, text="Submit", width=14).place(x=30, y=110)
    tk.Button(root, text="Submit", width=14).place(x=280, y=110)
    root.update()
    root.focus_force()
    time.sleep(0.35)

    results = []
    try:
        for query, want in (("Save Draft", "hit"), ("Submit", "ambiguous")):
            t0 = time.perf_counter()
            dec = resolve_target_fused(query)
            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            results.append({"query": query, "want": want, "got": dec.status, "candidates": len(dec.candidates), "latency_ms": ms})
    finally:
        root.destroy()

    passed = sum(1 for r in results if r["got"] == r["want"])
    return {
        "mode": "live_fixture",
        "total": len(results),
        "passed": passed,
        "results": results,
    }


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    live = "--live" in args
    save = "--save" in args
    report = run_live_fixture_benchmark() if live else run_offline_benchmark()
    print(json.dumps(report, indent=2))
    if save:
        runs_dir = Path.home() / ".aero" / "runs"
        runs_dir.mkdir(parents=True, exist_ok=True)
        out_p = runs_dir / f"bench_visual_{int(time.time())}.json"
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Saved: {out_p}")
    return 0 if report["passed"] == report["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
