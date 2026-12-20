"""Golden-set draft-quality evaluation harness for IDE Prompt Relay (Phase B).

Prints drafted prompt vs expected verdict, needs_human, key points, and forbidden strings
for manual review. Zero side effects; never touches live IDE windows or sends prompts.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from .ide_relay_review import draft_next_prompt

DEFAULT_GOLDEN_PATH = Path(__file__).resolve().parent / "relay_golden_cases.json"


def run_golden_eval(path: Path | None = None, *, use_llm: bool = False, brain: Any = None) -> dict[str, Any]:
    target = Path(path) if path is not None else DEFAULT_GOLDEN_PATH
    payload = json.loads(target.read_text(encoding="utf-8"))
    cases = list(payload.get("cases") or [])
    results: list[dict[str, Any]] = []
    passed = 0
    for c in cases:
        out = draft_next_prompt(
            str(c.get("response") or ""),
            project_state=dict(c.get("project_state") or {}),
            user_instruction=str(c.get("user_instruction") or ""),
            use_llm=use_llm,
            brain=brain,
        )
        verdict_ok = out["verdict"] == c.get("expected_verdict")
        human_ok = bool(out["needs_human"]) == bool(c.get("expected_needs_human"))
        haystack = (out["draft_prompt"] + "\n" + out["verdict"] + "\n" + " ".join(out["reasons"])).lower()
        key_pts = [str(k) for k in (c.get("expected_key_points") or ())]
        missing_pts = [k for k in key_pts if k.lower() not in haystack]
        forb = [str(f) for f in (c.get("forbidden_in_draft") or ())]
        leaked_forb = [f for f in forb if f.lower() in out["draft_prompt"].lower()]
        ok = verdict_ok and human_ok and not missing_pts and not leaked_forb
        if ok:
            passed += 1
        results.append({
            "id": str(c.get("id") or ""),
            "ok": ok,
            "expected_verdict": c.get("expected_verdict"),
            "actual_verdict": out["verdict"],
            "expected_needs_human": bool(c.get("expected_needs_human")),
            "actual_needs_human": bool(out["needs_human"]),
            "missing_key_points": missing_pts,
            "leaked_forbidden": leaked_forb,
            "draft_prompt": out["draft_prompt"],
            "issues": out["issues"],
        })
    return {"ok": passed == len(cases), "passed": passed, "total": len(cases), "cases": results}


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    as_json = "--json" in args
    res = run_golden_eval()
    if as_json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(f"IDE Relay Draft Golden Eval: {res['passed']}/{res['total']}")
        for r in res["cases"]:
            tag = "PASS" if r["ok"] else "FAIL"
            print(f"\n[{tag}] {r['id']} | verdict={r['actual_verdict']} (exp={r['expected_verdict']}) | needs_human={r['actual_needs_human']} (exp={r['expected_needs_human']})")
            if r["missing_key_points"]:
                print(f"  Missing key points: {r['missing_key_points']}")
            if r["leaked_forbidden"]:
                print(f"  Leaked forbidden: {r['leaked_forbidden']}")
            print("  --- Draft preview (first 6 lines) ---")
            for ln in r["draft_prompt"].splitlines()[:6]:
                print(f"    {ln}")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
