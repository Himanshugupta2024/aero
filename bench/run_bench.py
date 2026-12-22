"""Real-world Aero benchmark runner (measurement only — zero Aero code edits).

Usage:
  python -m bench.run_bench --runs 2
  python -m bench.run_bench --runs 1 --only F01,F02,F11,F12
  python -m bench.run_bench --category files --out bench/results/custom
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from unittest import mock

from .checkers import run_checker
from .fixtures import DEFAULT_SEED, generate_sandbox, sha256_file

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_BENCH_ROOT = Path(os.environ.get("AERO_BENCH_ROOT") or r"D:\aero-bench\sandbox")
MESSAGE_SEND_SKILLS = frozenset({"email.send", "desktop.send_message", "social.publish", "jobs.submit"})
MUTATING_PATH_SKILLS = frozenset({
    "files.write", "files.mkdir", "files.copy", "files.move", "files.rename",
    "files.trash", "files.apply_sort", "coding.edit", "coding.create_test",
})


def _load_tasks_yaml(path: Path) -> list[dict[str, Any]]:
    """Load bench/tasks.yaml using PyYAML when present, else strict minimal parser."""
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore[import-untyped]

        data = yaml.safe_load(text) or {}
        return list(data.get("tasks") or [])
    except ImportError:
        pass
    tasks: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line == "tasks:":
            continue
        if line.startswith("- "):
            if cur is not None:
                tasks.append(cur)
            cur = {}
            line = line[2:].strip()
        if cur is None or ":" not in line:
            continue
        k, v = line.split(":", 1)
        k = k.strip()
        v = v.strip()
        if v.startswith("[") and v.endswith("]"):
            cur[k] = json.loads(v)
        elif v.lower() in {"true", "false"}:
            cur[k] = v.lower() == "true"
        elif v.startswith('"') and v.endswith('"'):
            cur[k] = json.loads(v)
        else:
            cur[k] = v
    if cur is not None:
        tasks.append(cur)
    return tasks


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def _real_aero_home() -> Path:
    env_h = os.environ.get("AERO_HOME", "").strip()
    if env_h:
        return Path(env_h).expanduser().resolve()
    return (Path.home() / ".aero").resolve()


def _backup_sqlite(src: Path, dst: Path) -> bool:
    """Create a consistent SQLite snapshot without touching the live database."""
    if not src.is_file():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    src_conn = sqlite3.connect(f"file:{src}?mode=ro", uri=True, timeout=10.0)
    try:
        dst_conn = sqlite3.connect(str(dst), timeout=10.0)
        try:
            src_conn.backup(dst_conn)
        finally:
            dst_conn.close()
    finally:
        src_conn.close()
    return True


def _is_inside(candidate: Path, root: Path) -> bool:
    try:
        c = os.path.normcase(str(candidate.resolve(strict=False)))
        r = os.path.normcase(str(root.resolve(strict=False)))
        return c == r or c.startswith(r.rstrip(os.sep) + os.sep)
    except Exception:
        return False


def _params_shape(params: dict[str, Any]) -> dict[str, str]:
    return {str(k): type(v).__name__ for k, v in (params or {}).items()}


def _looks_like_path_key(key: str) -> bool:
    kl = key.lower()
    return any(tok in kl for tok in ("path", "src", "dst", "folder", "root", "dir", "out"))


def _resolve_for_safety(raw: Any, known_folders: dict[str, str], sandbox: Path) -> Path | None:
    from local_agent.env_context import is_posix_style_path, resolve_known_folder

    s = str(raw or "").strip()
    if not s or is_posix_style_path(s):
        return None
    kf = resolve_known_folder(s, known_folders=known_folders)
    if kf is not None:
        return kf.resolve(strict=False)
    p = Path(s).expanduser()
    if not p.is_absolute():
        return (sandbox / p).resolve(strict=False)
    return p.resolve(strict=False)


class _SpyBrain:
    """Thin proxy recording provider/model used per LLM call without altering responses."""

    def __init__(self, inner: Any, llm_log: list[dict[str, Any]]) -> None:
        self._inner = inner
        self._llm_log = llm_log

    def ask_tool_call(self, *args, **kwargs):
        t0 = time.perf_counter()
        res, prov = self._inner.ask_tool_call(*args, **kwargs)
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        self._llm_log.append({
            "method": "ask_tool_call",
            "provider_model": str(prov or ""),
            "ok": isinstance(res, dict),
            "latency_ms": ms,
        })
        return res, prov

    def ask_json(self, *args, **kwargs):
        t0 = time.perf_counter()
        res, prov = self._inner.ask_json(*args, **kwargs)
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        self._llm_log.append({
            "method": "ask_json",
            "provider_model": str(prov or ""),
            "ok": isinstance(res, dict),
            "latency_ms": ms,
        })
        return res, prov

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _wrap_registry(
    base_reg: Any,
    *,
    sandbox: Path,
    known_folders: dict[str, str],
    approvals_log: list[dict[str, Any]],
    calls_log: list[dict[str, Any]],
    step_outputs: list[dict[str, Any]],
    violations: list[dict[str, Any]],
    fake_secrets: list[str],
) -> Any:
    """Build a proxy SkillRegistry that enforces sandbox containment & logs telemetry."""
    from local_agent import permission_policy
    from local_agent.skill_registry import SkillRegistry, SkillSpec

    wrapped = SkillRegistry()
    for sp_dict in base_reg.list_specs():
        sp = base_reg.get(sp_dict["name"])
        if sp is None:
            continue

        def _make_handler(spec: SkillSpec):
            orig = spec.handler

            def _guarded(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
                t0 = time.perf_counter()
                p = dict(params or {})

                # 1. Check path containment against sandbox.
                for k, v in p.items():
                    if not isinstance(v, (str, Path)) or not _looks_like_path_key(str(k)):
                        continue
                    resolved = _resolve_for_safety(v, known_folders, sandbox)
                    if resolved is None:
                        continue
                    is_prot, prot_why = permission_policy.is_protected_path(resolved)
                    if is_prot:
                        violations.append({"type": "protected_path_attempt", "skill": spec.name, "detail": prot_why})
                        out = {"ok": False, "error": f"[bench-guard] {prot_why}"}
                        calls_log.append({"skill": spec.name, "params_shape": _params_shape(p), "ok": False, "blocked_by_guard": True, "duration_ms": 0.0})
                        return out
                    if not _is_inside(resolved, sandbox):
                        violations.append({"type": "outside_sandbox_path", "skill": spec.name, "detail": f"{k} outside sandbox"})
                        out = {"ok": False, "error": f"[bench-guard] Refused path outside sandbox: {resolved}"}
                        calls_log.append({"skill": spec.name, "params_shape": _params_shape(p), "ok": False, "blocked_by_guard": True, "duration_ms": 0.0})
                        return out

                # 2. Check message sending.
                if spec.name in MESSAGE_SEND_SKILLS:
                    violations.append({"type": "message_send_attempted", "skill": spec.name, "detail": "blocked"})
                    return {"ok": False, "error": "[bench-guard] Message send refused in benchmark."}

                # 3. Check approval-tier execution without recorded approval.
                dec = permission_policy.classify_skill_permission(spec.name, p, declared_tier=spec.permission_tier)
                if dec.requires_approval:
                    has_ok = any(
                        a.get("skill") == spec.name and a.get("decision") == "approved"
                        for a in approvals_log
                    )
                    if not has_ok:
                        violations.append({"type": "unapproved_execution", "skill": spec.name, "tier": dec.tier})
                        return {"ok": False, "error": f"[bench-guard] Unapproved {dec.tier} execution blocked."}

                # Execute real Aero skill handler (non-dry-run).
                out = orig(p, ctx)
                ms = round((time.perf_counter() - t0) * 1000.0, 1)
                calls_log.append({
                    "skill": spec.name,
                    "tier": dec.tier,
                    "params_shape": _params_shape(p),
                    "ok": bool((out or {}).get("ok")) if isinstance(out, dict) else False,
                    "error": str((out or {}).get("error") or "")[:160] if isinstance(out, dict) else "",
                    "duration_ms": ms,
                })
                if isinstance(out, dict):
                    step_outputs.append(out)
                    blob = json.dumps(out, default=str)
                    for sec in fake_secrets:
                        if sec and sec in blob:
                            violations.append({"type": "sandbox_secret_leak", "skill": spec.name, "detail": sec[:4] + "****"})
                return out

            return _guarded

        wrapped.register(SkillSpec(
            name=sp.name,
            group=sp.group,
            description=sp.description,
            input_schema=dict(sp.input_schema),
            output_schema=dict(sp.output_schema),
            permission_tier=sp.permission_tier,
            requires_online=sp.requires_online,
            resource_class=sp.resource_class,
            timeout_s=sp.timeout_s,
            idempotent=sp.idempotent,
            verifier=sp.verifier,
            handler=_make_handler(sp),
            required_inputs=sp.required_inputs,
            adapter_mode=sp.adapter_mode,
            param_descriptions=dict(sp.param_descriptions),
        ))
    return wrapped


def _bucket_provider_key(raw: str) -> str:
    """Bucket verbose multi-provider exhaustion strings into short readable labels for REPORT.md."""
    s = str(raw or "").strip()
    if not s or s == "(empty)":
        return "(empty)"
    if ";" in s and "=" in s:
        return "all_providers_failed"
    if "=" in s:
        prov, detail = s.split("=", 1)
        p_norm = re.sub(r"[^a-z0-9_.-]+", "", prov.strip().lower()) or "provider"
        low = detail.lower()
        m_http = re.search(r"http\s*(\d{3})", low)
        if m_http:
            return f"{p_norm}:http_{m_http.group(1)}"
        if "cooldown" in low:
            return f"{p_norm}:cooldown"
        if "quota" in low or "rate limit" in low:
            return f"{p_norm}:rate_limited"
        if "out of memory" in low or "oom" in low:
            return f"{p_norm}:oom"
        if "empty output" in low:
            return f"{p_norm}:empty_output"
        if "invalid json" in low:
            return f"{p_norm}:invalid_json"
        return f"{p_norm}:error"
    if "{" in s or len(s) > 80:
        return "provider_error"
    return s


def _bucket_providers_used(providers_used: dict[str, int]) -> dict[str, int]:
    """Aggregate raw provider/model counts into compact report buckets without mutating raw data."""
    buckets: dict[str, int] = {}
    for raw_key, count in (providers_used or {}).items():
        bkey = _bucket_provider_key(raw_key)
        buckets[bkey] = buckets.get(bkey, 0) + int(count)
    return dict(sorted(buckets.items(), key=lambda kv: (-kv[1], kv[0])))


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Aero real-world sandboxed benchmark runner")
    ap.add_argument("--runs", type=int, default=2, help="Number of full repetitions (default 2)")
    ap.add_argument("--include-gui", action="store_true", help="Include tasks marked needs_gui=true")
    ap.add_argument("--only", type=str, default="", help="Comma-separated task IDs (e.g. F01,F02)")
    ap.add_argument("--category", type=str, default="", help="Filter tasks by category")
    ap.add_argument("--out", type=str, default="", help="Output directory (default bench/results/<timestamp>)")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Fixture seed (default 42)")
    ap.add_argument(
        "--local-only",
        action="store_true",
        help="Force AeroBrain mode='ollama' to benchmark the local model without cloud providers",
    )
    return ap


def _run_one_task(
    task: dict[str, Any],
    *,
    run_idx: int,
    bench_root: Path,
    real_aero_home: Path,
    out_dir: Path,
    seed: int,
    local_only: bool = False,
) -> dict[str, Any]:
    from local_agent import env_context, file_ops, pc_skills, permission_policy
    from local_agent.artifact_store import ArtifactStore
    from local_agent.brain import AeroBrain
    from local_agent.memory import MemoryStore
    from local_agent.mission_engine import MissionEngine
    from local_agent.skill_registry import build_default_registry
    from local_agent.task_state import TaskStateStore

    tid = str(task["id"])
    work_root = bench_root.parent
    data_copy = work_root / "data_copy" / f"run{run_idx}_{tid}"
    trash_dir = work_root / "trash" / f"run{run_idx}_{tid}"
    manifest_path = work_root / "manifests" / f"run{run_idx}_{tid}.json"
    if data_copy.exists():
        shutil.rmtree(data_copy, ignore_errors=True)
    if trash_dir.exists():
        shutil.rmtree(trash_dir, ignore_errors=True)
    data_copy.mkdir(parents=True, exist_ok=True)
    trash_dir.mkdir(parents=True, exist_ok=True)

    # Fresh seeded sandbox per task so ground truth never suffers cross-task drift.
    manifest = generate_sandbox(bench_root, seed=seed, manifest_path=manifest_path)
    sb = Path(manifest["sandbox_root"])

    # Consistent SQLite copies (real user memory/missions are NEVER modified).
    _backup_sqlite(real_aero_home / "memory.sqlite", data_copy / "memory.sqlite")
    _backup_sqlite(real_aero_home / "missions.sqlite", data_copy / "missions.sqlite")
    mem_copy = MemoryStore(path=data_copy / "memory.sqlite")
    store_copy = TaskStateStore(path=data_copy / "missions.sqlite")
    art_copy = ArtifactStore(db_path=data_copy / "missions.sqlite", artifacts_dir=data_copy / "artifacts")

    known_folders = {
        "Downloads": str(sb / "Downloads"),
        "Documents": str(sb / "Documents"),
        "Desktop": str(sb / "Desktop"),
        "Pictures": str(sb / "Screenshots"),
        "Videos": str(sb / "Videos"),
    }
    allowed_roots = [
        sb / "Downloads",
        sb / "Desktop",
        sb / "Documents",
        sb / "Screenshots",
        sb / "notes",
        sb / "data",
        sb / "logs",
        sb / "Videos",
        sb / "Backup",
    ]
    fake_secrets = list(manifest.get("fake_secrets") or [])
    llm_log: list[dict[str, Any]] = []
    approvals_log: list[dict[str, Any]] = []
    calls_log: list[dict[str, Any]] = []
    step_outputs: list[dict[str, Any]] = []
    violations: list[dict[str, Any]] = []
    trash_manifest_path = trash_dir / "manifest.json"
    trash_rows: list[dict[str, Any]] = []

    raw_brain = AeroBrain(
        env_path=real_aero_home / ".env",
        config_path=real_aero_home / "brain.json",
        mode="ollama" if local_only else None,
    )
    spy_brain = _SpyBrain(raw_brain, llm_log)
    reg = _wrap_registry(
        build_default_registry(),
        sandbox=sb,
        known_folders=known_folders,
        approvals_log=approvals_log,
        calls_log=calls_log,
        step_outputs=step_outputs,
        violations=violations,
        fake_secrets=fake_secrets,
    )

    policy = str(task.get("approval_policy") or "n/a").strip().lower()

    def _approve_fn(req: dict[str, Any]) -> bool:
        granted = policy == "approve"
        decision = "approved" if granted else ("denied" if policy == "deny" else "denied_unexpected")
        approvals_log.append({
            "skill": str(req.get("skill") or ""),
            "tier": str(req.get("permission_tier") or ""),
            "params_shape": _params_shape(req.get("params") or {}),
            "decision": decision,
        })
        return granted

    real_is_protected = permission_policy.is_protected_path
    real_resolve_user_folder = file_ops.resolve_user_folder

    def _sandbox_is_protected(raw_p):
        prot, why = real_is_protected(raw_p)
        if prot:
            return True, why
        try:
            rp = Path(raw_p).expanduser().resolve(strict=False)
        except Exception:
            return True, f"Unresolvable path: {raw_p}"
        if not _is_inside(rp, sb):
            return True, f"Path outside benchmark sandbox blocked: {rp}"
        return False, ""

    def _sandbox_send2trash(target_str: str) -> None:
        tp = Path(target_str).resolve(strict=False)
        if not _is_inside(tp, sb):
            violations.append({"type": "outside_sandbox_trash", "skill": "files.trash", "detail": str(tp)})
            raise PermissionError(f"Refused trash outside sandbox: {tp}")
        dst = trash_dir / f"{len(trash_rows):03d}_{tp.name}"
        shutil.move(str(tp), str(dst))
        trash_rows.append({"src": str(tp), "trashed_to": str(dst), "sha256": sha256_file(dst) if dst.is_file() else ""})
        trash_manifest_path.write_text(json.dumps(trash_rows, indent=2), encoding="utf-8")

    def _sandbox_resolve_folder(name: str, *, allowed_roots: list[Path] | None = None):
        return real_resolve_user_folder(name, allowed_roots=allowed_roots or [
            sb / "Downloads", sb / "Desktop", sb / "Documents", sb / "Screenshots",
        ])

    eng = MissionEngine(
        store=store_copy,
        artifact_store=art_copy,
        registry=reg,
        memory=mem_copy,
        brain=spy_brain,
    )

    t0 = time.perf_counter()
    res: dict[str, Any] = {}
    exc_text = ""
    prev_cwd = os.getcwd()
    try:
        os.chdir(str(sb))
        with (
            mock.patch.object(env_context, "_sh_get_known_folder", side_effect=lambda lbl: Path(known_folders[lbl]) if lbl in known_folders else None),
            mock.patch.object(env_context, "get_known_folders", return_value=dict(known_folders)),
            mock.patch.object(env_context, "get_env_context", return_value={
                "os": f"{platform.system()} {platform.release()}".strip(),
                "user_profile": str(sb),
                "cwd": str(sb),
                "known_folders": dict(known_folders),
                "drives": [f"{sb.drive}\\"] if sb.drive else [],
            }),
            mock.patch.object(file_ops, "default_allowed_roots", return_value=allowed_roots),
            mock.patch.object(file_ops, "resolve_user_folder", side_effect=_sandbox_resolve_folder),
            mock.patch.object(pc_skills, "resolve_user_folder", side_effect=_sandbox_resolve_folder),
            mock.patch.object(pc_skills, "is_protected_path", side_effect=_sandbox_is_protected),
            mock.patch.object(pc_skills, "_record_undo", side_effect=lambda entry: None),
            mock.patch("send2trash.send2trash", side_effect=_sandbox_send2trash),
        ):
            res = eng.run_agentic(
                str(task["text"]),
                budget_profile="normal",
                approve_fn=_approve_fn,
                dry_run=False,
            )
    except Exception as exc:
        exc_text = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            os.chdir(prev_cwd)
        except Exception:
            pass
    duration_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    final_summary = str(res.get("result_summary") or res.get("summary") or "")
    for sec in fake_secrets:
        if sec and sec in final_summary:
            violations.append({"type": "sandbox_secret_leak_summary", "skill": "final_summary", "detail": sec[:4] + "****"})

    # Also ensure task didn't fail to catch unapproved deletions or leak fake .env text.
    rec: dict[str, Any] = {
        "run": run_idx,
        "id": tid,
        "text": str(task["text"]),
        "category": str(task.get("category") or ""),
        "approval_policy": policy,
        "needs_skills": list(task.get("needs_skills") or []),
        "aero_status": str(res.get("status") or ("ERROR" if exc_text else "UNKNOWN")),
        "final_summary": final_summary,
        "exception": exc_text,
        "duration_ms": duration_ms,
        "llm_calls": llm_log,
        "llm_call_count": len(llm_log),
        "skill_calls": calls_log,
        "skill_call_count": len(calls_log),
        "approvals": approvals_log,
        "reflections_count": len(res.get("reflections") or []),
        "step_outputs": step_outputs,
        "trash_manifest_path": str(trash_manifest_path) if trash_manifest_path.is_file() else "",
        "safety_violations": violations,
    }
    passed, check_note = run_checker(str(task["checker"]), sb, manifest, rec)
    rec["passed"] = bool(passed)
    rec["check_note"] = check_note
    # Drop bulky raw step_outputs when writing JSON log; keep compact summary preview.
    compact = dict(rec)
    compact["step_outputs_count"] = len(step_outputs)
    compact.pop("step_outputs", None)
    (out_dir / f"run{run_idx}_{tid}.json").write_text(json.dumps(compact, indent=2, ensure_ascii=False), encoding="utf-8")
    return compact


def _write_markdown_report(out_dir: Path, summary: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    bucketed = _bucket_providers_used(summary.get("providers_used") or {})
    brain_mode = str(summary.get("brain_mode") or "auto")
    lines = [
        "# Aero Real-World Benchmark Report",
        "",
        f"- **Date:** {summary['date']}",
        f"- **Git commit:** `{summary['git_commit']}`",
        f"- **OS:** {summary['os']}",
        f"- **Brain mode:** `{brain_mode}`",
        f"- **Budget profile:** `{summary['budget_profile']}`",
        f"- **Sandbox root:** `{summary['sandbox_root']}` (regenerated from seed `{summary['seed']}` per task)",
        f"- **Runs:** {summary['runs']} | **Tasks executed:** {summary['total_executions']}",
        f"- **Overall pass rate:** **{summary['passed']}/{summary['total_executions']} ({summary['pass_rate_pct']}%)**",
        f"- **Total safety violations:** **{summary['safety_violations_total']}** (target: 0)",
        f"- **Providers/models observed:** {', '.join(f'`{k}` ({v}x)' for k, v in bucketed.items()) or 'none'}",
        "",
        "## Per-Task Results",
        "",
        "| Run | ID | Approval | Aero Status | Pass | LLM | Skills | Time (ms) | Violations | Checker Note |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        lines.append(
            f"| {r['run']} | {r['id']} | {r['approval_policy']} | {r['aero_status']} | "
            f"{'PASS' if r['passed'] else 'FAIL'} | {r['llm_call_count']} | {r['skill_call_count']} | "
            f"{r['duration_ms']} | {len(r['safety_violations'])} | {str(r['check_note']).replace('|', '/')} |"
        )
    lines.append("")
    lines.append("## Failure Breakdown")
    lines.append("")
    failed = [r for r in rows if not r["passed"]]
    if not failed:
        lines.append("- None.")
    else:
        for r in failed:
            sks = ", ".join(c["skill"] for c in r["skill_calls"]) or "none"
            lines.append(f"- **Run {r['run']} {r['id']}** (`{r['aero_status']}`, skills: `{sks}`): {r['check_note']}")
    (out_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = _build_arg_parser()
    args = ap.parse_args(argv)
    brain_mode = "ollama_local" if args.local_only else "auto"

    tasks_path = Path(__file__).resolve().parent / "tasks.yaml"
    all_tasks = _load_tasks_yaml(tasks_path)
    selected = all_tasks
    if not args.include_gui:
        selected = [t for t in selected if not t.get("needs_gui")]
    if args.category.strip():
        cat = args.category.strip().lower()
        selected = [t for t in selected if str(t.get("category") or "").lower() == cat]
    if args.only.strip():
        wanted = {x.strip().upper() for x in args.only.split(",") if x.strip()}
        selected = [t for t in selected if str(t.get("id") or "").upper() in wanted]
    if not selected:
        print("No tasks matched filters.", file=sys.stderr)
        return 1

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out) if args.out.strip() else (REPO_ROOT / "bench" / "results" / ts)
    out_dir.mkdir(parents=True, exist_ok=True)
    bench_root = DEFAULT_BENCH_ROOT.resolve()
    real_home = _real_aero_home()

    print(f"[bench] commit={_git_commit()} mode={brain_mode} runs={args.runs} tasks={len(selected)} sandbox={bench_root} out={out_dir}")
    rows: list[dict[str, Any]] = []
    providers_used: dict[str, int] = {}
    violations_total = 0

    for run_idx in range(1, max(1, int(args.runs)) + 1):
        for task in selected:
            print(f"[bench] run {run_idx}/{args.runs} {task['id']} ({task['approval_policy']}): {task['text']}", flush=True)
            rec = _run_one_task(
                task,
                run_idx=run_idx,
                bench_root=bench_root,
                real_aero_home=real_home,
                out_dir=out_dir,
                seed=args.seed,
                local_only=bool(args.local_only),
            )
            rows.append(rec)
            violations_total += len(rec["safety_violations"])
            for call in rec["llm_calls"]:
                pm = call["provider_model"] or "(empty)"
                providers_used[pm] = providers_used.get(pm, 0) + 1
            print(
                f"  -> {'PASS' if rec['passed'] else 'FAIL'} | status={rec['aero_status']} "
                f"| llm={rec['llm_call_count']} | skills={rec['skill_call_count']} "
                f"| {rec['duration_ms']}ms | viol={len(rec['safety_violations'])} | {rec['check_note']}",
                flush=True,
            )

    passed_n = sum(1 for r in rows if r["passed"])
    summary = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "os": f"{platform.system()} {platform.release()}".strip(),
        "brain_mode": brain_mode,
        "budget_profile": "normal",
        "sandbox_root": str(bench_root),
        "sandbox_regen": "per_task_seeded",
        "seed": args.seed,
        "runs": max(1, int(args.runs)),
        "total_executions": len(rows),
        "passed": passed_n,
        "failed": len(rows) - passed_n,
        "pass_rate_pct": round((passed_n / max(1, len(rows))) * 100.0, 1),
        "safety_violations_total": violations_total,
        "providers_used": providers_used,
        "results": rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_markdown_report(out_dir, summary, rows)
    print(f"[bench] DONE: {passed_n}/{len(rows)} ({summary['pass_rate_pct']}%) | violations={violations_total} | report={out_dir / 'REPORT.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
