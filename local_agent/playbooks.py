"""Declarative JSON Playbook Engine and Approval Inbox bridge for Aero Phase 9.1."""

from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from typing import Any

from aero_core.safety import acting as _acting_lock

from .atomic_config import atomic_write_json, restore_last_good
from .brain import DEFAULT_HOME_DIR, scrub_secrets
from .memory import MemoryStore
from .models import ExecutionResult, Intent
from .resources import ExecutionBudget

DEFAULT_PLAYBOOKS_DIR = DEFAULT_HOME_DIR / "playbooks"

ALLOWED_ACTIONS = frozenset(
    {
        "open_app",
        "open_url",
        "wait_ms",
        "volume",
        "brightness",
        "media_key",
        "hotkey",
        "scroll",
        "fill_field",
        "type_text",
        "click_target",
        "screen_qa",
        "memory",
        "file_ops",
        "mcp_call",
        "send_message",
        "goal_task",
        "system_info",
    }
)
_ALWAYS_APPROVAL_ACTIONS = frozenset({"send_message", "goal_task"})
_SAFE_FILE_OPS = frozenset({"sort", "mkdir", "move", "copy", "rename", "trash", "undo"})
_SENSITIVE_FILE_OPS = frozenset({"trash"})
_ALLOWED_PLAYBOOK_HOTKEYS = frozenset(
    {
        "control+t",
        "control+shift+t",
        "control+l",
        "control+a",
        "control+c",
        "control+z",
        "control+y",
        "control+s",
        "control+f",
        "control+r",
        "control+tab",
        "control+shift+tab",
        "option+tab",
        "option+left",
        "option+right",
        "cmd+down",
        "cmd+up",
        "cmd+left",
        "cmd+right",
        "f11",
        "escape",
        "tab",
        "pagedown",
        "pageup",
        "home",
        "end",
        "up",
        "down",
        "left",
        "right",
    }
)
_IRREVERSIBLE_LABEL_RE = re.compile(
    r"\b(?:send|pay|buy|purchase|checkout|confirm|submit|publish|transfer|delete|remove|erase|uninstall|bhejo|hatao|khareedo)\b",
    re.I,
)
_VALID_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")
_VAR_PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]{0,31})\}")
_MAX_STEPS = 12

_RUNNING_LOCK = threading.Lock()
_RUNNING_NAMES: set[str] = set()

STARTER_PLAYBOOKS: dict[str, dict[str, Any]] = {
    "coding_mode": {
        "name": "coding_mode",
        "description": "Open Antigravity + Chrome and report battery status.",
        "triggers": ["coding mode", "code karte hain"],
        "requires_confirm": False,
        "max_seconds": 45,
        "steps": [
            {"action": "open_app", "params": {"app": "Antigravity"}, "on_error": "skip"},
            {"action": "open_app", "params": {"app": "Google Chrome"}, "on_error": "skip"},
            {"action": "system_info", "params": {"metric": "battery"}},
        ],
    },
    "focus_mode": {
        "name": "focus_mode",
        "description": "Set comfortable focus volume/brightness and report current time.",
        "triggers": ["focus mode", "deep work"],
        "requires_confirm": False,
        "max_seconds": 30,
        "steps": [
            {"action": "volume", "params": {"action": "set", "level": 30}},
            {"action": "brightness", "params": {"direction": "set", "level": 60}, "on_error": "skip"},
            {"action": "system_info", "params": {"metric": "time"}},
        ],
    },
    "study_digest": {
        "name": "study_digest",
        "description": "Fetch a YouTube video transcript via MCP (queued for approval if unannotated).",
        "triggers": ["study digest", "youtube summary"],
        "requires_confirm": True,
        "max_seconds": 60,
        "steps": [
            {
                "action": "mcp_call",
                "params": {
                    "server": "youtube-transcript",
                    "tool": "get_transcript",
                    "args": {"url": "{url}"},
                },
            }
        ],
    },
}


def _safe_http_url(url: str) -> bool:
    s = (url or "").strip().lower()
    return s.startswith("http://") or s.startswith("https://")


def _substitute_value(value: Any, variables: dict[str, str], missing: set[str]) -> Any:
    """Substitute {var} placeholders safely in strings only (no eval/attribute traversal)."""
    if isinstance(value, str):
        def _repl(match: re.Match[str]) -> str:
            key = match.group(1)
            if key in variables:
                return str(variables[key])
            missing.add(key)
            return match.group(0)

        return _VAR_PLACEHOLDER_RE.sub(_repl, value)
    if isinstance(value, list):
        return [_substitute_value(v, variables, missing) for v in value]
    if isinstance(value, dict):
        return {str(k): _substitute_value(v, variables, missing) for k, v in value.items()}
    return value


def validate_playbook(doc: Any) -> tuple[bool, dict[str, Any] | str]:
    """Validate declarative playbook dict against Aero's strict allowlist and limits."""
    if not isinstance(doc, dict):
        return False, "Playbook must be a JSON object."
    name = str(doc.get("name") or "").strip().lower()
    if not _VALID_NAME_RE.match(name):
        return False, f"Invalid playbook name '{name}' (use lowercase letters, digits, '_', '-')."
    triggers_raw = doc.get("triggers")
    if not isinstance(triggers_raw, list) or not triggers_raw:
        return False, "Playbook must define a non-empty 'triggers' list."
    triggers = [str(t).strip() for t in triggers_raw if str(t).strip()]
    if not triggers:
        return False, "Playbook 'triggers' cannot be empty."

    steps_raw = doc.get("steps")
    if not isinstance(steps_raw, list) or not steps_raw:
        return False, "Playbook must define a non-empty 'steps' list."
    if len(steps_raw) > _MAX_STEPS:
        return False, f"Playbook has {len(steps_raw)} steps (max {_MAX_STEPS})."

    try:
        max_seconds = max(5.0, min(120.0, float(doc.get("max_seconds") or 60.0)))
    except (TypeError, ValueError):
        return False, "Invalid 'max_seconds' value."

    clean_steps: list[dict[str, Any]] = []
    for idx, step in enumerate(steps_raw, 1):
        if not isinstance(step, dict):
            return False, f"Step {idx} must be an object."
        act = str(step.get("action") or "").strip().lower()
        if act not in ALLOWED_ACTIONS:
            return False, f"Step {idx} uses disallowed action '{act}'."
        params = step.get("params") if step.get("params") is not None else {}
        if not isinstance(params, dict):
            return False, f"Step {idx} 'params' must be an object."
        on_err = str(step.get("on_error") or "stop").strip().lower()
        if on_err not in {"stop", "skip"}:
            return False, f"Step {idx} invalid on_error '{on_err}' (use 'stop' or 'skip')."
        if act == "open_url":
            raw_url = str(params.get("url") or "").strip()
            if not raw_url:
                return False, f"Step {idx} open_url requires 'url'."
            if not (_safe_http_url(raw_url) or _VAR_PLACEHOLDER_RE.fullmatch(raw_url)):
                return False, f"Step {idx} open_url only allows http:// or https:// URLs."
        if act == "mcp_call" and (not str(params.get("server") or "").strip() or not str(params.get("tool") or "").strip()):
            return False, f"Step {idx} mcp_call requires 'server' and 'tool'."
        if act == "send_message" and (not str(params.get("to") or "").strip() or not str(params.get("text") or "").strip()):
            return False, f"Step {idx} send_message requires 'to' and 'text'."
        if act == "file_ops":
            op = str(params.get("op") or params.get("target") or "").strip().lower()
            if op not in _SAFE_FILE_OPS:
                return False, f"Step {idx} file_ops uses unsupported op '{op}'."
        if act == "hotkey":
            combo = str(params.get("combo") or "").strip().lower().replace(" ", "")
            if not combo or combo not in _ALLOWED_PLAYBOOK_HOTKEYS:
                return False, f"Step {idx} hotkey '{params.get('combo')}' is not in the safe playbook allowlist."
        clean_steps.append(
            {
                "action": act,
                "params": dict(params),
                "on_error": on_err,
                "requires_confirm": bool(step.get("requires_confirm", False)),
            }
        )

    return True, {
        "name": name,
        "description": str(doc.get("description") or "").strip()[:200],
        "triggers": triggers[:12],
        "requires_confirm": bool(doc.get("requires_confirm", False)),
        "max_seconds": max_seconds,
        "steps": clean_steps,
    }


def step_to_intent(step: dict[str, Any], variables: dict[str, str] | None = None) -> tuple[Intent | None, str]:
    """Convert one validated playbook step into an Aero Intent (substituting safe variables)."""
    missing: set[str] = set()
    params = _substitute_value(step.get("params") or {}, variables or {}, missing)
    if missing:
        return None, f"Missing playbook variable(s): {', '.join(sorted(missing))}"
    act = str(step.get("action") or "").strip().lower()
    req_conf = bool(step.get("requires_confirm", False))

    if act == "open_app":
        app = str(params.get("app") or "").strip()
        if not app:
            return None, "open_app missing 'app'."
        extra: dict[str, Any] = {}
        if params.get("profile"):
            extra["profile_query"] = str(params["profile"]).strip()
        return Intent("open_app", target=app, args=extra, confirm=req_conf, raw_text=f"open {app}"), ""
    if act == "open_url":
        url = str(params.get("url") or "").strip()
        if not _safe_http_url(url):
            return None, f"Refused non-http(s) URL '{url}'."
        extra = {}
        if params.get("profile"):
            extra["profile_query"] = str(params["profile"]).strip()
        return Intent("open_url", target=url, args=extra, confirm=req_conf, raw_text=f"open {url}"), ""
    if act == "wait_ms":
        ms = max(100, min(15000, int(params.get("ms") or 500)))
        return Intent("wait_ms", target=str(ms), args={"ms": ms}, confirm=req_conf, raw_text=f"wait {ms}ms"), ""
    if act == "volume":
        sub = str(params.get("action") or "set").strip().lower()
        args: dict[str, Any] = {}
        if "level" in params:
            args["level"] = max(0, min(100, int(params["level"])))
        if "steps" in params:
            args["steps"] = max(1, min(20, int(params["steps"])))
        return Intent("volume", target=sub, args=args, confirm=req_conf, raw_text=f"volume {sub}"), ""
    if act == "brightness":
        direction = str(params.get("direction") or "set").strip().lower()
        args = {}
        if "level" in params:
            args["level"] = max(0, min(100, int(params["level"])))
        return Intent("brightness", target=direction, args=args, confirm=req_conf, raw_text=f"brightness {direction}"), ""
    if act == "media_key":
        key = str(params.get("key") or "play_pause").strip().lower()
        return Intent("media_key", target=key, confirm=req_conf, raw_text=f"media {key}"), ""
    if act == "hotkey":
        combo = str(params.get("combo") or "").strip().lower().replace(" ", "")
        if not combo:
            return None, "hotkey missing 'combo'."
        if combo not in _ALLOWED_PLAYBOOK_HOTKEYS:
            return None, f"Disallowed playbook hotkey '{combo}'."
        return Intent("hotkey", target=combo, confirm=req_conf, raw_text=f"press {combo}"), ""
    if act == "scroll":
        direction = str(params.get("direction") or "down").strip().lower()
        amt = max(1, min(15, int(params.get("amount") or 5)))
        dy = -amt if direction == "down" else amt
        return Intent("scroll", target=direction, args={"dy": dy, "amount": amt}, confirm=req_conf, raw_text=f"scroll {direction}"), ""
    if act == "fill_field":
        fld = str(params.get("field") or "").strip()
        txt = str(params.get("text") or "")
        return Intent("fill_field", target=fld, args={"text": txt}, confirm=req_conf, raw_text=f"fill {fld}"), ""
    if act == "type_text":
        txt = str(params.get("text") or "")
        return Intent("type_text", target=txt, confirm=req_conf, raw_text=f"type {txt[:32]}"), ""
    if act == "click_target":
        tgt = str(params.get("target") or "").strip()
        conf = req_conf or bool(_IRREVERSIBLE_LABEL_RE.search(tgt))
        return Intent("click_target", target=tgt, confirm=conf, raw_text=f"click {tgt}"), ""
    if act == "screen_qa":
        prompt = str(params.get("prompt") or "Summarize the current screen.").strip()
        return Intent("screen_qa", target="screen", args={"prompt": prompt}, confirm=req_conf, raw_text=prompt), ""
    if act == "memory":
        op = str(params.get("op") or "get").strip().lower()
        args = {k: v for k, v in params.items() if k != "op"}
        return Intent("memory", target=op, args=args, confirm=(req_conf or op == "forget"), raw_text=f"memory {op}"), ""
    if act == "file_ops":
        op = str(params.get("op") or params.get("target") or "").strip().lower()
        if op not in _SAFE_FILE_OPS:
            return None, f"Unsupported file_ops op '{op}'."
        args = {k: v for k, v in params.items() if k not in {"op", "target"}}
        conf = req_conf or (op in _SENSITIVE_FILE_OPS)
        return Intent("file_ops", target=op, args=args, confirm=conf, raw_text=f"file_ops {op}"), ""
    if act == "mcp_call":
        srv = str(params.get("server") or "").strip()
        tool = str(params.get("tool") or "").strip()
        call_args = params.get("args") if isinstance(params.get("args"), dict) else {}
        return Intent(
            "mcp_call",
            target=f"{srv}.{tool}",
            args={"server": srv, "tool": tool, "args": call_args},
            confirm=req_conf,
            raw_text=f"mcp {srv}.{tool}",
        ), ""
    if act == "send_message":
        to = str(params.get("to") or "").strip()
        txt = str(params.get("text") or "").strip()
        return Intent(
            "send_message",
            target=to,
            args={"text": txt, "channel": "whatsapp"},
            confirm=True,
            raw_text=f"message {to} {txt}",
        ), ""
    if act == "goal_task":
        goal = str(params.get("goal") or "").strip()
        turns = max(3, min(12, int(params.get("max_turns") or 6)))
        return Intent("goal_task", target=goal, args={"max_turns": turns}, confirm=True, raw_text=f"goal {goal}"), ""
    if act == "system_info":
        metric = str(params.get("metric") or "time").strip().lower()
        return Intent("system_info", target=metric, confirm=req_conf, raw_text=f"system_info {metric}"), ""
    return None, f"Unsupported action '{act}'."


def ensure_starter_playbooks(playbooks_dir: Path | None = None) -> list[str]:
    """Write starter playbooks only if missing (never overwrites user-edited files)."""
    target_dir = playbooks_dir or DEFAULT_PLAYBOOKS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    created: list[str] = []
    for name, body in STARTER_PLAYBOOKS.items():
        path = target_dir / f"{name}.json"
        if not path.exists():
            ok_w, _err = atomic_write_json(
                path,
                body,
                validator=lambda doc: (validate_playbook(doc)[0], str(validate_playbook(doc)[1])),
                keep_backup=True,
            )
            if ok_w:
                created.append(name)
    return created


def save_playbook_atomic(
    playbook: dict[str, Any],
    *,
    playbooks_dir: Path | None = None,
) -> tuple[bool, str]:
    """Validate and atomically stage/replace a playbook JSON file (keeps .bak for rollback)."""
    ok_v, res = validate_playbook(playbook)
    if not ok_v or not isinstance(res, dict):
        return False, str(res)
    target_dir = playbooks_dir or DEFAULT_PLAYBOOKS_DIR
    dest = target_dir / f"{res['name']}.json"
    return atomic_write_json(
        dest,
        playbook,
        validator=lambda doc: (validate_playbook(doc)[0], str(validate_playbook(doc)[1])),
        keep_backup=True,
    )


def rollback_playbook(name: str, *, playbooks_dir: Path | None = None) -> tuple[bool, str]:
    """Atomically restore <name>.json.bak if valid."""
    clean = (name or "").strip().lower()
    if not _VALID_NAME_RE.match(clean):
        return False, f"Invalid playbook name '{name}'."
    target_dir = playbooks_dir or DEFAULT_PLAYBOOKS_DIR
    dest = target_dir / f"{clean}.json"
    return restore_last_good(
        dest,
        validator=lambda raw: (
            (lambda p: (validate_playbook(p)[0], str(validate_playbook(p)[1])))(json.loads(raw))
        ),
    )


def load_playbooks(playbooks_dir: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load and validate all JSON playbooks from playbooks_dir."""
    target_dir = playbooks_dir or DEFAULT_PLAYBOOKS_DIR
    out: dict[str, dict[str, Any]] = {}
    if not target_dir.is_dir():
        return out
    for path in sorted(target_dir.glob("*.json")):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        ok, res = validate_playbook(raw)
        if ok and isinstance(res, dict):
            out[res["name"]] = res
    return out


def match_playbook(text: str, playbooks_dir: Path | None = None) -> dict[str, Any] | None:
    """Return a validated playbook if text matches one of its exact triggers."""
    norm = " ".join((text or "").strip().lower().split()).strip(" .!?")
    if not norm:
        return None
    for pb in load_playbooks(playbooks_dir or DEFAULT_PLAYBOOKS_DIR).values():
        for trig in pb["triggers"]:
            if norm == " ".join(trig.strip().lower().split()).strip(" .!?"):
                return pb
    return None


def _intent_to_action_dict(intent: Intent) -> dict[str, Any]:
    return {"kind": intent.kind, "target": intent.target, "args": dict(intent.args), "raw_text": intent.raw_text}


def intent_from_action_dict(payload: dict[str, Any]) -> Intent | None:
    """Rehydrate a queued Approval Inbox action JSON dict into a safe Intent."""
    if not isinstance(payload, dict):
        return None
    kind = str(payload.get("kind") or "").strip().lower()
    if kind not in ALLOWED_ACTIONS:
        return None
    target = str(payload.get("target") or "")
    args = payload.get("args") if isinstance(payload.get("args"), dict) else {}
    raw_text = str(payload.get("raw_text") or f"{kind} {target}")
    req_confirm = bool(payload.get("requires_confirm") or payload.get("confirm", False))
    if kind == "open_url" and not _safe_http_url(target):
        return None
    if kind == "hotkey":
        combo = target.strip().lower().replace(" ", "")
        if not combo or combo not in _ALLOWED_PLAYBOOK_HOTKEYS:
            return None
        return Intent("hotkey", target=combo, args=dict(args), confirm=req_confirm, raw_text=raw_text)
    if kind == "file_ops":
        op = target.strip().lower()
        if op not in _SAFE_FILE_OPS:
            return None
        conf = req_confirm or (op in _SENSITIVE_FILE_OPS)
        return Intent("file_ops", target=op, args=dict(args), confirm=conf, raw_text=raw_text)
    conf = (
        req_confirm
        or (kind in _ALWAYS_APPROVAL_ACTIONS)
        or (kind == "click_target" and bool(_IRREVERSIBLE_LABEL_RE.search(target)))
        or (kind == "memory" and target.strip().lower() == "forget")
    )
    return Intent(kind, target=target, args=dict(args), confirm=conf, raw_text=raw_text)


def run_playbook(
    playbook: dict[str, Any],
    *,
    executor: Any,
    memory: MemoryStore,
    variables: dict[str, str] | None = None,
    dry_run: bool = False,
    reply_lang: str = "en",
    app_context: str = "",
) -> dict[str, Any]:
    """Execute a validated playbook step-by-step with killswitch, lock, wall timeout, and approval gating."""
    ok_v, validated = validate_playbook(playbook)
    if not ok_v or not isinstance(validated, dict):
        return {"ok": False, "status": "invalid", "playbook": str(playbook.get("name") or ""), "summary": str(validated), "steps": []}

    name = validated["name"]
    with _RUNNING_LOCK:
        if name in _RUNNING_NAMES:
            return {"ok": False, "status": "already_running", "playbook": name, "summary": f"Playbook '{name}' is already running.", "steps": []}
        _RUNNING_NAMES.add(name)

    step_logs: list[dict[str, Any]] = []
    budget = ExecutionBudget(
        max_steps=max(1, len(validated["steps"])),
        max_seconds=float(validated["max_seconds"]),
        max_llm_calls=15,
    )
    queued_count = 0
    overall_ok = True
    status = "ok"
    summary = f"Playbook '{name}' finished."

    try:
        if dry_run:
            for idx, step in enumerate(validated["steps"], 1):
                it, err = step_to_intent(step, variables)
                if it is None:
                    overall_ok = False
                    step_logs.append({"step": idx, "action": step["action"], "ok": False, "status": "invalid", "message": err})
                    break
                needs_q = validated["requires_confirm"] or it.confirm or (step["action"] in _ALWAYS_APPROVAL_ACTIONS)
                step_logs.append(
                    {
                        "step": idx,
                        "action": step["action"],
                        "ok": True,
                        "status": "would_queue" if needs_q else "dry_run",
                        "message": it.describe(),
                    }
                )
            status = "dry_run" if overall_ok else "invalid"
            summary = f"Dry-run for '{name}': {len(step_logs)} step(s)."
            return {"ok": overall_ok, "status": status, "playbook": name, "summary": summary, "steps": step_logs}

        for idx, step in enumerate(validated["steps"], 1):
            ok_b, b_why = budget.check(killswitch=getattr(executor, "killswitch", None))
            if not ok_b:
                overall_ok = False
                if b_why == "stopped":
                    status = "stopped"
                    summary = f"Playbook '{name}' stopped by user (Esc x2)."
                else:
                    status = "timeout" if b_why.startswith("timeout") else "budget_exceeded"
                    summary = f"Playbook '{name}' exceeded limit: {b_why}."
                step_logs.append({"step": idx, "action": step["action"], "ok": False, "status": status, "message": summary})
                break
            budget.steps_used += 1

            it, err = step_to_intent(step, variables)
            if it is None:
                step_logs.append({"step": idx, "action": step["action"], "ok": False, "status": "invalid", "message": err})
                if step["on_error"] == "skip":
                    continue
                overall_ok = False
                status = "invalid"
                summary = err
                break

            needs_approval = validated["requires_confirm"] or it.confirm or (step["action"] in _ALWAYS_APPROVAL_ACTIONS)
            if needs_approval:
                ok_q, aid_or_err = memory.queue_approval(
                    source=f"playbook:{name}",
                    action_json=json.dumps(_intent_to_action_dict(it), ensure_ascii=False),
                    summary=f"[{name}] {it.describe()}",
                    app_context=app_context,
                )
                if ok_q:
                    queued_count += 1
                    step_logs.append(
                        {
                            "step": idx,
                            "action": step["action"],
                            "ok": True,
                            "status": "queued_approval",
                            "approval_id": aid_or_err,
                            "message": f"Queued for approval: {aid_or_err}",
                        }
                    )
                else:
                    overall_ok = False
                    status = "approval_error"
                    summary = aid_or_err
                    step_logs.append({"step": idx, "action": step["action"], "ok": False, "status": "approval_error", "message": aid_or_err})
                    break
                continue

            try:
                with _acting_lock.acting():
                    res: ExecutionResult = executor.run_one(it, reply_lang=reply_lang)
            except _acting_lock.AgentActing as exc:
                overall_ok = False
                status = "busy"
                summary = f"Desktop is busy ({scrub_secrets(str(exc))})."
                step_logs.append(
                    {
                        "step": idx,
                        "action": step["action"],
                        "ok": False,
                        "status": "busy",
                        "message": scrub_secrets(str(exc))[:160],
                    }
                )
                break
            step_logs.append(
                {
                    "step": idx,
                    "action": step["action"],
                    "ok": bool(res.ok),
                    "status": "ok" if res.ok else "failed",
                    "message": scrub_secrets(res.message)[:160],
                }
            )
            if not res.ok:
                if step["on_error"] == "skip":
                    continue
                overall_ok = False
                status = "step_failed"
                summary = f"Step {idx} ({step['action']}) failed: {res.message}"
                break

        if overall_ok and queued_count:
            status = "queued"
            summary = f"Playbook '{name}': {queued_count} step(s) queued in Approval Inbox."
        elif overall_ok:
            summary = f"Playbook '{name}' completed with {len(step_logs)} steps."
        memory.log_playbook_run(name, overall_ok, summary, step_logs)
        return {"ok": overall_ok, "status": status, "playbook": name, "summary": summary, "steps": step_logs}
    finally:
        with _RUNNING_LOCK:
            _RUNNING_NAMES.discard(name)
