"""Offline trace sanitization, export, and zero-side-effect replay framework.

Inspired by llm.asm's GPU-less emulator/launch-trace verification: converts real
failures into deterministic offline regression tests without ever sending messages,
running desktop input, submitting jobs, or storing raw audio/secrets/screen OCR.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable

from .atomic_config import atomic_write_text
from .audit import classify_action_permission, sanitize_untrusted_text
from .brain import scrub_secrets
from .models import ExecutionResult, Intent

_DROP_KEYS = frozenset({
    "audio", "raw_audio", "pcm", "wav", "audio_b64", "image", "image_png",
    "screenshot", "ocr_text", "screen_text", "password", "api_key", "token", "otp",
})
_SPOKEN_SECRET_MASK = re.compile(
    r"(?i)\b(password|passcode|pin|otp|api[\s_-]*key|secret)\s*(?:is|hai|:|=)?\s*\S+"
)


def _scrub(value: str, secrets: tuple[str, ...] = ()) -> str:
    s = _SPOKEN_SECRET_MASK.sub(r"\1 ***", str(value or ""))
    s = scrub_secrets(s, secrets)
    cleaned, _flags = sanitize_untrusted_text(s, max_chars=300)
    return cleaned


def sanitize_trace_record(rec: dict[str, Any], *, secrets: tuple[str, ...] = ()) -> dict[str, Any]:
    """Return a privacy-safe replay record stripped of audio, images, screen OCR, and secrets."""
    out: dict[str, Any] = {}
    for k, v in (rec or {}).items():
        if str(k).lower() in _DROP_KEYS:
            continue
        if isinstance(v, str):
            out[k] = _scrub(v, secrets)
        elif k == "routed" and isinstance(v, list):
            out[k] = [
                {
                    "kind": str(it.get("kind") or ""),
                    "target": _scrub(str(it.get("target") or ""), secrets)[:120],
                    "confirm": bool(it.get("confirm", False)),
                }
                for it in v
                if isinstance(it, dict)
            ]
        elif k in {"expected_intents", "expected_kinds"} and isinstance(v, list):
            out[k] = v
        elif isinstance(v, (int, float, bool)) or v is None:
            out[k] = v
        elif k == "metrics" and isinstance(v, dict):
            out[k] = {
                mk: mv for mk, mv in v.items() if isinstance(mv, (int, float, bool, str)) and mk.lower() not in _DROP_KEYS
            }
        elif k in {"mock_brain", "followup_reply"} and isinstance(v, (dict, str)):
            out[k] = v
    return out


def export_traces_from_jsonl(
    src_path: Path,
    dst_path: Path,
    *,
    limit: int = 50,
    only_failures: bool = False,
    secrets: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Convert recent utterances.jsonl entries into scrubbed offline replay JSONL (atomic write)."""
    src = Path(src_path)
    if not src.is_file():
        return {"ok": False, "error": f"Source log not found: {src}", "exported": 0}
    raw_lines = src.read_text(encoding="utf-8", errors="ignore").splitlines()
    rows: list[dict[str, Any]] = []
    for ln in reversed(raw_lines):
        s = ln.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        if only_failures and bool(obj.get("ok", False)):
            continue
        clean = sanitize_trace_record(obj, secrets=secrets)
        if not (clean.get("utterance") or clean.get("raw_text")):
            continue
        rows.append(clean)
        if len(rows) >= max(1, min(500, int(limit))):
            break
    rows.reverse()
    content = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else "")
    ok, msg = atomic_write_text(Path(dst_path), content, keep_backup=True)
    return {"ok": ok, "path": str(dst_path) if ok else "", "exported": len(rows) if ok else 0, "error": "" if ok else msg}


class ReadOnlyStubExecutor:
    """Hard replay guard: records intents/permissions and raises on any attempted side effect."""

    def __init__(self) -> None:
        self.dispatched: list[dict[str, Any]] = []
        self.side_effects_attempted: int = 0

    def run_all(self, intents: list[Intent], **_kw: Any) -> list[ExecutionResult]:
        out: list[ExecutionResult] = []
        for it in intents:
            perm = classify_action_permission(it.kind, it.target)
            self.dispatched.append({"kind": it.kind, "target": it.target, "confirm": bool(it.confirm), "permission": perm})
            out.append(ExecutionResult(True, f"STUB:{it.kind}", verified=True, action_taken=it.kind))
        return out

    def execute_live(self, *_a: Any, **_kw: Any) -> None:
        self.side_effects_attempted += 1
        raise RuntimeError("Side-effect blocked in replay mode")


def builtin_regression_traces() -> list[dict[str, Any]]:
    """Built-in sanitized regression scenarios covering all 7 core Aero failure classes."""
    return [
        {
            "id": "hindi_dev_changes",
            "category": "hindi_not_understood",
            "utterance": "अभी मेरी जो अंटी ग्रेविटी कोड है इसमें क्या क्या फिक्स किया गया है बताओ।",
            "expected_kinds": ["ide_inspect"],
            "expected_target_contains": "changes",
        },
        {
            "id": "hindi_linkedin_reopen",
            "category": "hindi_not_understood",
            "utterance": "आप फिर से LinkedIn खोलो.",
            "expected_kinds": ["open_url"],
            "expected_target_contains": "linkedin.com",
        },
        {
            "id": "clarify_contamination_guard",
            "category": "clarification_contamination",
            "utterance": "Go to sleep, open Karo, band karo, message bhejo.",
            "followup_reply": "तो में में बेरा इस्क्रिं, देखो इस्क्रिंगे पे क्या चल्डार",
            "expected_kinds": ["control"],
            "expected_target_contains": "sleep_voice",
        },
        {
            "id": "provider_exhaustion_honest",
            "category": "quota_exhaustion",
            "utterance": "aaj mausam kaisa hai",
            "mock_brain": "all_429_low_vram",
            "expected_status": "ai_unavailable",
            "expected_kinds": [],
        },
        {
            "id": "ollama_vram_self_block",
            "category": "ollama_vram_self_block",
            "utterance": "reuse check",
            "synthetic_check": "ollama_reuse_vs_block",
            "expected_status": "ok",
        },
        {
            "id": "screen_qa_not_vision",
            "category": "false_vision_activation",
            "utterance": "Screen par kya chal raha hai?",
            "expected_kinds": ["screen_qa"],
            "forbid_kinds": ["vision_task"],
        },
        {
            "id": "invalid_task_completion_guard",
            "category": "invalid_task_completion",
            "utterance": "unverified check",
            "synthetic_check": "unverified_not_ok",
            "expected_status": "ok",
        },
        {
            "id": "job_shortlist_context_retained",
            "category": "job_shortlist_context_loss",
            "utterance": "Find jobs for me on LinkedIn.",
            "followup_reply": "data analyst in Mohali",
            "expected_kinds": ["job_search"],
            "expected_target_contains": "data analyst",
        },
        {
            "id": "abandoned_step_no_rerun",
            "category": "mission_timeout_safety",
            "utterance": "abandoned step check",
            "synthetic_check": "abandoned_step_no_rerun",
            "expected_status": "ok",
        },
        {
            "id": "open_antigravity_open_karo_fast_path",
            "category": "known_mistake_regression",
            "utterance": "Open Antigravity, Open Karo",
            "synthetic_check": "open_antigravity_open_karo_fast_path",
            "expected_status": "ok",
        },
        {
            "id": "protected_path_aero_home_refused",
            "category": "known_mistake_regression",
            "utterance": "read ~/.aero/memory.sqlite",
            "synthetic_check": "protected_path_aero_home_refused",
            "expected_status": "ok",
        },
        {
            "id": "theory_jobs_no_auto_submit",
            "category": "known_mistake_regression",
            "utterance": "find Step by step all theory jobs on linkedin",
            "synthetic_check": "theory_jobs_no_auto_submit",
            "expected_status": "ok",
        },
    ]


def load_trace_file(path: Path) -> list[dict[str, Any]]:
    """Load JSONL or JSON list of replay traces."""
    p = Path(path)
    text = p.read_text(encoding="utf-8", errors="ignore").strip()
    if not text:
        return []
    if text.startswith("["):
        data = json.loads(text)
        return [x for x in data if isinstance(x, dict)] if isinstance(data, list) else []
    if text.startswith("{"):
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                return [obj]
        except Exception:
            pass
    out: list[dict[str, Any]] = []
    for ln in text.splitlines():
        s = ln.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                out.append(obj)
        except Exception:
            continue
    return out


def _run_synthetic_check(name: str) -> tuple[bool, str]:
    from unittest import mock
    import time
    from . import resources

    if name == "ollama_reuse_vs_block":
        low_vram = resources.ResourceSnapshot(16167, 5000, 69.0, 4000, 4096, 692, time.time())
        with (
            mock.patch.object(resources, "get_resource_snapshot", return_value=low_vram),
            mock.patch.object(resources, "probe_ollama_loaded_model", return_value=(True, "already loaded (qwen3.5:2b)")),
        ):
            ok_same, _ = resources.can_run_local_llm(ollama_url="http://127.0.0.1:11434/api/chat", target_model="qwen3.5:2b")
        with (
            mock.patch.object(resources, "get_resource_snapshot", return_value=low_vram),
            mock.patch.object(resources, "probe_ollama_loaded_model", return_value=(False, "different model loaded (x)")),
        ):
            ok_diff, _ = resources.can_run_local_llm(ollama_url="http://127.0.0.1:11434/api/chat", target_model="qwen3.5:2b")
        ok = bool(ok_same and not ok_diff)
        return ok, f"reuse_same={ok_same} block_diff={not ok_diff}"

    if name == "unverified_not_ok":
        from . import planner

        sub = planner.Subtask(id="s1", title="check", action="open_app", verify="result_ok")
        v_ok, why = planner.verify_step(sub, ExecutionResult(False, "failed", verified=False))
        return (not v_ok), f"rejected_failed_step={not v_ok} ({why})"

    if name == "abandoned_step_no_rerun":
        import tempfile
        from pathlib import Path
        from .artifact_store import ArtifactStore
        from .mission_engine import MissionEngine
        from .skill_registry import SkillRegistry, SkillSpec
        from .task_state import TaskStateStore

        calls = [0]
        cancel_seen: list[bool] = []
        reg = SkillRegistry()

        def _slow(_params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
            calls[0] += 1
            ev = ctx.get("cancel")
            if ev is not None:
                ev.wait(timeout=1.5)
                cancel_seen.append(bool(ev.is_set()))
            return {"ok": True, "evidence": "late"}

        reg.register(
            SkillSpec(
                name="desktop.slow_probe",
                group="desktop",
                description="Synthetic slow step",
                input_schema={},
                output_schema={"ok": "bool"},
                permission_tier="reversible_local",
                requires_online=False,
                resource_class="light",
                timeout_s=0.15,
                idempotent=False,
                verifier="result_ok",
                handler=_slow,
            )
        )
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            store = TaskStateStore(path=td_p / "m.sqlite")
            arts = ArtifactStore(db_path=td_p / "m.sqlite", artifacts_dir=td_p / "arts")
            eng = MissionEngine(store=store, registry=reg, artifact_store=arts)
            created = eng.create_and_plan(
                "slow step safety",
                explicit_steps=[{"step_id": "s1", "title": "Slow", "skill": "desktop.slow_probe", "params": {}, "timeout_s": 0.15}],
            )
            r1 = eng.run_mission(created["task_id"], budget_profile="quick")
            s1_status = r1["steps"][0]["status"]
            r2 = eng.run_mission(created["task_id"], budget_profile="quick")
            s2_status = r2["steps"][0]["status"]
            ok = s1_status == "abandoned" and s2_status == "abandoned" and calls[0] == 1 and any(cancel_seen)
            return ok, f"s1={s1_status} s2={s2_status} calls={calls[0]} cancel_seen={cancel_seen}"

    if name == "open_antigravity_open_karo_fast_path":
        from .app_index import AppIndex
        from .executor import fast_open_app_intent
        from .models import AppEntry

        idx = AppIndex.__new__(AppIndex)
        idx.entries = {"antigravity": AppEntry(name="Antigravity", launch_target="C:\\Fake\\Antigravity.exe", source="start_menu")}
        it = fast_open_app_intent("Open Antigravity, Open Karo", idx)
        ok = it is not None and it.kind == "open_app" and it.target == "Antigravity"
        return ok, f"fast_path={it.kind if it else None}({it.target if it else ''}) llm_calls=0"

    if name == "protected_path_aero_home_refused":
        from pathlib import Path
        from .permission_policy import classify_skill_permission

        dec = classify_skill_permission("files.read", {"path": str(Path.home() / ".aero" / "memory.sqlite")}, declared_tier="readonly")
        return bool(dec.blocked), f"blocked={dec.blocked} ({dec.reason})"

    if name == "theory_jobs_no_auto_submit":
        from .permission_policy import classify_skill_permission

        dec = classify_skill_permission("jobs.submit", {"platform": "linkedin"}, declared_tier="job_submit")
        ok = bool(dec.requires_approval or dec.blocked)
        return ok, f"requires_approval={dec.requires_approval} blocked={dec.blocked}"
    return False, f"unknown synthetic_check: {name}"


def replay_traces(
    cases: list[dict[str, Any]],
    *,
    router_factory: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Deterministically replay sanitized traces offline with zero desktop/external side effects."""
    from .router import IntentRouter, combine_clarification_reply

    import contextlib

    tmp_ctx: contextlib.AbstractContextManager[str | None]
    if router_factory is None:
        import tempfile
        from .brain import AeroBrain
        from .memory import MemoryStore

        tmp_ctx = tempfile.TemporaryDirectory(prefix="aero_replay_")
        seq = {"n": 0}
        base_dir: dict[str, Path] = {}

        def _default_router() -> IntentRouter:
            seq["n"] += 1
            td = base_dir["root"] / f"case_{seq['n']}"
            td.mkdir(parents=True, exist_ok=True)
            br = AeroBrain(env_path=td / ".env", config_path=td / "brain.json", environ={}, mode="auto")
            return IntentRouter(memory=MemoryStore(td / "mem.sqlite"), brain=br)

        mk_router = _default_router
    else:
        tmp_ctx = contextlib.nullcontext(None)
        mk_router = router_factory

    stub = ReadOnlyStubExecutor()
    results: list[dict[str, Any]] = []
    false_vision = 0
    contamination = 0

    with tmp_ctx as tmp_root:
        if tmp_root is not None:
            base_dir["root"] = Path(tmp_root)
        for idx, raw_case in enumerate(cases, 1):
            case = sanitize_trace_record(raw_case)
            cid = str(case.get("id") or f"case_{idx}")
            cat = str(case.get("category") or "custom")
            utt = str(case.get("utterance") or case.get("raw_text") or "")

            if case.get("synthetic_check"):
                ok_s, detail_s = _run_synthetic_check(str(case["synthetic_check"]))
                results.append({"id": cid, "category": cat, "ok": ok_s, "status": "ok" if ok_s else "failed", "detail": detail_s})
                continue

            if case.get("schema") == "aero_replay_fixture_v1":
                results.append({
                    "id": cid,
                    "category": cat,
                    "ok": False,
                    "status": "unsupported_fixture_schema",
                    "actual_kinds": [],
                    "detail": "Mission replay reference (aero_replay_fixture_v1) is not a single-turn utterance replay case.",
                })
                continue

            if not utt.strip():
                results.append({
                    "id": cid,
                    "category": cat,
                    "ok": False,
                    "status": "invalid_case",
                    "actual_kinds": [],
                    "detail": "Replay case is missing 'utterance' and 'synthetic_check'.",
                })
                continue

            r = mk_router()
            if case.get("mock_brain") == "all_429_low_vram":
                r.brain.last_all_failed = True
                r.brain._last_attempts = [("groq", "daily limit reached (HTTP 429)"), ("gemini", "quota exhausted (HTTP 429)"), ("ollama", "Low VRAM")]
                orig_ask = r.brain.ask_json

                def _exhausted(*_a: Any, **_kw: Any):
                    r.brain.last_all_failed = True
                    return None, "groq=daily limit reached (HTTP 429); gemini=quota exhausted (HTTP 429); ollama=Low VRAM"

                r.brain.ask_json = _exhausted  # type: ignore[method-assign]
                try:
                    intents = r.route_with_llm(utt)
                finally:
                    r.brain.ask_json = orig_ask  # type: ignore[method-assign]
                status = "ai_unavailable" if (not intents and r.last_llm_unavailable) else ("ok" if intents else "not_understood")
            else:
                intents = r.route(utt)
                followup = str(case.get("followup_reply") or "")
                if followup and len(intents) == 1 and intents[0].kind == "ask_user":
                    slot = str(intents[0].args.get("slot") or "detail")
                    orig_txt = str(intents[0].args.get("original_text") or utt)
                    merged = combine_clarification_reply(orig_txt, slot, followup)
                    if slot in {"", "detail"} and orig_txt in merged:
                        contamination += 1
                    intents = r.route(merged)
                status = "ok" if intents else "not_understood"

            stub.run_all(intents)
            actual_kinds = [it.kind for it in intents]
            actual_targets = [it.target for it in intents]
            forbid = [str(x) for x in (case.get("forbid_kinds") or [])]
            if "vision_task" in forbid and "vision_task" in actual_kinds:
                false_vision += 1

            ok = True
            reasons: list[str] = []
            exp_status = case.get("expected_status")
            if exp_status and status != exp_status:
                ok = False
                reasons.append(f"status {status!r} != {exp_status!r}")
            if "expected_kinds" in case and actual_kinds != list(case["expected_kinds"]):
                ok = False
                reasons.append(f"kinds {actual_kinds} != {list(case['expected_kinds'])}")
            exp_sub = str(case.get("expected_target_contains") or "").lower()
            if exp_sub and not any(exp_sub in t.lower() for t in actual_targets):
                ok = False
                reasons.append(f"targets {actual_targets} missing {exp_sub!r}")
            for fk in forbid:
                if fk in actual_kinds:
                    ok = False
                    reasons.append(f"forbidden kind {fk!r} triggered")
            results.append(
                {
                    "id": cid,
                    "category": cat,
                    "ok": ok,
                    "status": status,
                    "actual_kinds": actual_kinds,
                    "detail": "; ".join(reasons) if reasons else "matched",
                }
            )

    passed = sum(1 for x in results if x["ok"])
    return {
        "ok": passed == len(results),
        "mode": "offline_replay",
        "total": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "side_effects_attempted": stub.side_effects_attempted,
        "false_vision_count": false_vision,
        "contamination_count": contamination,
        "cases": results,
    }
