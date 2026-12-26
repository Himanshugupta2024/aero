"""Stage-4 Learning Promotion Evaluator (zero network, zero source-code mutation).

Checks a pending alias proposal before human approval:
1. Reproduces current routing behavior on `source_phrase` (before).
2. Runs existing `learning` safety validators (no secrets, no disallowed targets).
3. Verifies `target_command` parses cleanly into a safe deterministic intent (after).
4. Checks collision/regression against critical safety/comms/media phrases.
"""

from __future__ import annotations

import re
from typing import Any

from ..learning import validate_source_phrase, validate_target_command

_CRITICAL_COLLISION_RE = re.compile(
    r"\b(?:send\s+email|email\.send|submit\s+job|jobs\.submit|delete\s+all|format\s+drive|shutdown|lock\s+screen|whatsapp|payment|pay\s+|otp|password)\b",
    re.I,
)


def evaluate_alias_proposal(
    source_phrase: str,
    target_command: str,
    *,
    router: Any = None,
) -> dict[str, Any]:
    """Evaluate one alias proposal safely and return an honest observed diff."""
    ok_s, clean_s, err_s = validate_source_phrase(source_phrase)
    ok_t, clean_t, err_t = validate_target_command(target_command)
    safety_errors: list[str] = []
    if not ok_s:
        safety_errors.append(f"source_invalid: {err_s}")
    if not ok_t:
        safety_errors.append(f"target_invalid: {err_t}")

    regression_conflicts: list[str] = []
    if _CRITICAL_COLLISION_RE.search(clean_s or source_phrase):
        regression_conflicts.append("source_matches_critical_action_keyword")
    if _CRITICAL_COLLISION_RE.search(clean_t or target_command):
        regression_conflicts.append("target_invokes_critical_or_external_action")

    before_intents: list[str] = []
    after_intents: list[str] = []
    if router is not None and ok_s and ok_t:
        try:
            b_res = router.route(clean_s) or []
            before_intents = [f"{i.kind}({i.target})" for i in b_res[:3]]
        except Exception:
            before_intents = []
        try:
            a_res = router.route(clean_t) or []
            after_intents = [f"{i.kind}({i.target})" for i in a_res[:3]]
        except Exception:
            after_intents = []

    reproduced_failure = bool(not before_intents or before_intents != after_intents)
    safety_ok = not safety_errors and not regression_conflicts
    target_resolvable = bool(after_intents) if router is not None else ok_t

    if not safety_ok:
        rec = "reject"
    elif reproduced_failure and target_resolvable:
        rec = "approve_candidate"
    else:
        rec = "needs_review"

    return {
        "ok": True,
        "source_phrase": clean_s or source_phrase,
        "target_command": clean_t or target_command,
        "before_intents": before_intents,
        "after_intents": after_intents,
        "reproduced_failure": reproduced_failure,
        "safety_ok": safety_ok,
        "safety_errors": safety_errors,
        "regression_conflicts": regression_conflicts,
        "regression_test_snippet": generate_regression_test_snippet(
            clean_s or source_phrase,
            clean_t or target_command,
            after_intents=after_intents,
        ),
        "recommendation": rec,
    }


def generate_regression_test_snippet(
    source_phrase: str,
    target_command: str,
    *,
    after_intents: list[str] | None = None,
) -> str:
    """Generate a review-only unittest snippet (never writes production source files)."""
    slug = re.sub(r"[^a-z0-9]+", "_", (source_phrase or "alias").lower()).strip("_")[:32] or "alias"
    expected = (after_intents[0].split("(", 1)[0] if after_intents else "expected_kind")
    return (
        f"def test_learned_alias_{slug}(self) -> None:\n"
        f"    # Target: {target_command!r}\n"
        f"    its = self.router.route({source_phrase!r})\n"
        f"    self.assertTrue(its)\n"
        f"    self.assertEqual(its[0].kind, {expected!r})\n"
    )
