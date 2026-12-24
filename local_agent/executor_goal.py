"""Goal-mode autonomous loop helpers extracted from local_agent.executor."""

from __future__ import annotations

import re
import sys
import time
from typing import Any

from .app_index import AppIndex
from .models import ExecutionResult, Intent
from .screen_find import (
    capture_screen_frame,
    capture_screen_png,
    crop_gray_roi,
    encode_png_from_image,
    frame_mad,
    get_foreground_rect,
    get_screen_context,
    mean_abs_diff,
    read_screen_text,
    read_text_from_image,
)


def _ex_sym(name: str, default: Any = None) -> Any:
    mod = sys.modules.get(f"{__package__}.executor")
    if mod is None and default is None:
        from . import executor as mod
    return getattr(mod, name, default) if mod is not None else default


_GOAL_SAFE_HOTKEYS = frozenset({
    "control+t",
    "control+w",
    "control+l",
    "control+a",
    "control+c",
    "control+v",
    "control+z",
    "control+s",
    "control+f",
    "control+r",
    "control+k",
    "cmd+d",
    "cmd+down",
    "cmd+up",
    "cmd+left",
    "cmd+right",
    "cmd+shift+s",
    "control+shift+n",
    "option+tab",
    "f11",
    "return",
    "escape",
    "space",
    "tab",
    "f",
    "pagedown",
    "pageup",
    "home",
    "end",
    "up",
    "down",
    "left",
    "right",
})

_GOAL_IRREVERSIBLE_RE = re.compile(
    r"\b(?:send(?:\s+(?:email|message|mail|whatsapp|now))?|pay(?:\s+now)?|payment|buy|purchase|"
    r"place\s+order|checkout|confirm(?:\s+purchase)?|submit|publish|transfer|"
    r"delete(?:\s+(?:account|file|forever))?|permanent\s+delete|remove|erase|uninstall|"
    r"shutdown|restart\s+pc|format(?:\s+drive)?|"
    r"bhejo|bhej\s+do|hatao|hata\s+do|mita\s+do|khareedo|kharido)\b",
    re.I,
)


def _goal_system_prompt(reply_lang: str = "en") -> str:
    lang_note = (
        " Write final done/ask_user/fail text in Hindi (Devanagari)."
        if reply_lang == "hi"
        else (" Write final done/ask_user/fail text in natural Hinglish." if reply_lang == "hinglish" else "")
    )
    return (
        "You are Aero's closed-loop Windows UI autonomous agent. Each turn you observe the active window, "
        "UIA elements, visible screen OCR text, and recent turn history, then choose ONE single next step toward Goal. "
        "Output strict JSON ONLY with keys: "
        '{"thought":"short reason","action":"<action>","target":"","text":"","profile":"","direction":"down","ms":900,"requires_confirmation":false}. '
        "Allowed actions: "
        "open_app (target=app name, optional profile=Chrome profile name); "
        "open_url (target=full URL, optional profile=Chrome profile name); "
        "cdp_click (target=numeric CDP element ID from 'CDP DOM elements' when active on Chrome); "
        "cdp_fill (target=numeric CDP element ID, text=string to fill; never passwords/OTPs); "
        "cdp_navigate (target=http(s) URL in active CDP Chrome tab); "
        "click_target (target=exact visible button/link/tab/video title copied verbatim from UIA elements or OCR); "
        "fill_field (target=visible input box label, text=string to type); "
        "type_text (text=string to type into focused input); "
        "hotkey (target=return|control+l|space|tab|pagedown|escape|f11|control+f|control+t|control+w|control+r|down|up); "
        "scroll (direction=down|up|left|right); "
        "wait_ms (ms=300..2500); "
        "clipboard_ai (target=summarize|grammar|translate|reply, text=language); "
        "screen_qa (text=question about current screen); "
        "remember (target=short key, text=value to save to persistent memory); "
        "done (text=concise 1-sentence verified outcome once goal is visibly complete); "
        "ask_user (text=question when login/OTP/payment/send/delete approval is required); "
        "fail (text=concise reason if impossible after alternatives). "
        "Never repeat the exact same failed or no-op action twice; instead scroll, pick a different visible label, or use open_url. "
        "Set requires_confirmation=true (or use ask_user) before any irreversible send, delete, purchase, or payment."
        f"{lang_note}"
    )


def goal_resolve_app(executor: Any, app_name: str, profile_hint: str = "") -> Intent | None:
    if executor._app_index is None:
        executor._app_index = _ex_sym("AppIndex", AppIndex)()
    entry = executor._app_index.resolve_app(app_name)
    if entry is None:
        return None
    target_label = entry.name or app_name
    args: dict[str, Any] = {
        "launch_target": entry.launch_target,
        "source": entry.source,
        "process_names": executor._app_index.resolve_process_names(entry),
    }
    if profile_hint and ("chrome" in app_name.lower() or "chrome" in target_label.lower()):
        prof = executor._app_index.resolve_chrome_profile(profile_hint)
        if prof is not None:
            p_dir, p_name = prof
            args["profile_dir"] = p_dir
            args["profile_name"] = p_name
            if entry.launch_target.lower().endswith(".exe"):
                args["browser_exe"] = entry.launch_target
    return Intent("open_app", target=target_label, args=args, raw_text=f"open {app_name}")


def goal_cdp_snapshot(fg_title: str) -> dict[str, Any] | None:
    """Return compact DOM snapshot when foreground is Chrome and loopback CDP (127.0.0.1:9222) is alive."""
    if "chrome" not in (fg_title or "").lower():
        return None
    try:
        from . import cdp_client

        targets = cdp_client.probe_cdp(timeout_s=0.2)
        if not targets:
            return None
        listed = cdp_client.list_elements(max_items=24)
        if not listed.get("ok"):
            return None
        return {
            "url": str(listed.get("url") or ""),
            "title": str(listed.get("title") or ""),
            "elements": list(listed.get("elements") or []),
        }
    except Exception:
        return None


def goal_exec_step(
    executor: Any,
    step: dict[str, Any],
    parent_intent: Intent,
    *,
    reply_lang: str = "en",
    cdp_active: bool = False,
) -> tuple[str, ExecutionResult]:
    act = str(step.get("action") or "").strip().lower()
    target = str(step.get("target") or "").strip()
    text = str(step.get("text") or "").strip()
    profile = str(step.get("profile") or "").strip()
    if step.get("requires_confirmation") or (
        act not in {"ask_user", "done", "fail"}
        and _GOAL_IRREVERSIBLE_RE.search(f"{act} {target} {text}")
    ):
        return (
            "ask_user",
            ExecutionResult(
                False,
                f"Paused before risky step ({act}): {target or text}. Please review and do it manually.",
                verified=True,
                action_taken="goal_confirm",
            ),
        )

    if act == "done":
        return ("done", ExecutionResult(True, text or target or f"Completed: {parent_intent.target}", verified=True, action_taken="goal_done"))
    if act == "ask_user":
        return ("ask_user", ExecutionResult(False, text or target or "Need your input to continue.", verified=True, action_taken="goal_ask"))
    if act == "fail":
        return ("fail", ExecutionResult(False, text or target or "Could not complete goal.", verified=True, action_taken="goal_fail"))

    if act == "open_app" and target:
        app_intent = executor._goal_resolve_app(target, profile_hint=profile)
        if app_intent is None:
            return ("step", ExecutionResult(False, f"Could not resolve app '{target}'", verified=True))
        return ("step", executor.run_one(app_intent, reply_lang=reply_lang))

    if act == "cdp_click" and target:
        from . import cdp_client

        try:
            eid = int(target.lstrip("#"))
        except ValueError:
            match = cdp_client.find_element_by_label(target, prefer_tags=frozenset({"button", "a"}))
            if match is None:
                return ("step", ExecutionResult(False, f"No CDP element matched '{target}'", verified=True, action_taken="cdp_click_miss"))
            eid = int(match["id"])
        res = cdp_client.click_element(eid)
        if res.get("confirm_required"):
            return (
                "ask_user",
                ExecutionResult(False, str(res.get("error") or "Blocked irreversible CDP click."), verified=True, action_taken="goal_confirm"),
            )
        ok = bool(res.get("ok"))
        lbl = str(res.get("label") or f"#{eid}")
        return ("step", ExecutionResult(ok, f"Clicked DOM element #{eid} '{lbl}'" if ok else str(res.get("error") or "CDP click failed"), verified=True, action_taken="cdp_click"))

    if act == "cdp_fill" and target:
        from . import cdp_client

        try:
            eid = int(target.lstrip("#"))
        except ValueError:
            match = cdp_client.find_element_by_label(target, prefer_tags=frozenset({"input", "textarea"}))
            if match is None:
                return ("step", ExecutionResult(False, f"No CDP input matched '{target}'", verified=True, action_taken="cdp_fill_miss"))
            eid = int(match["id"])
        res = cdp_client.fill_element(eid, text)
        if not res.get("ok") and "password/secret" in str(res.get("error") or "").lower():
            return (
                "ask_user",
                ExecutionResult(False, str(res.get("error")), verified=True, action_taken="goal_confirm"),
            )
        ok = bool(res.get("ok"))
        lbl = str(res.get("label") or f"#{eid}")
        return ("step", ExecutionResult(ok, f"Filled DOM element #{eid} '{lbl}'" if ok else str(res.get("error") or "CDP fill failed"), verified=True, action_taken="cdp_fill"))

    if act == "cdp_navigate" and target:
        from . import cdp_client

        res = cdp_client.navigate(target)
        ok = bool(res.get("ok"))
        return ("step", ExecutionResult(ok, f"Navigated CDP tab to {target}" if ok else str(res.get("error") or "CDP navigate failed"), verified=True, action_taken="cdp_navigate"))

    if act == "open_url" and target:
        url = target
        if re.match(r"^[a-z][a-z0-9+.-]*:", url, re.I):
            if not re.match(r"^https?://", url, re.I):
                return ("step", ExecutionResult(False, f"Blocked non-http(s) URL scheme in goal mode: '{url}'", verified=True))
        else:
            if " " in url or "." not in url:
                return ("step", ExecutionResult(False, f"Invalid URL target '{url}'", verified=True))
            url = f"https://{url}"
        # When CDP is active and no explicit normal Chrome profile is requested, navigate directly in-tab.
        if cdp_active and not profile:
            from . import cdp_client

            nav = cdp_client.navigate(url)
            if nav.get("ok"):
                return ("step", ExecutionResult(True, f"Navigated CDP tab to {url}", verified=True, action_taken="cdp_navigate"))
        u_args: dict[str, Any] = {"label": url[:40]}
        if profile:
            if executor._app_index is None:
                executor._app_index = _ex_sym("AppIndex", AppIndex)()
            prof = executor._app_index.resolve_chrome_profile(profile)
            if prof is not None:
                chrome_entry = executor._app_index.resolve_app("chrome")
                u_args["profile_dir"], u_args["profile_name"] = prof
                u_args["browser"] = "Chrome"
                if chrome_entry is not None and chrome_entry.launch_target.lower().endswith(".exe"):
                    u_args["browser_exe"] = chrome_entry.launch_target
        return ("step", executor.run_one(Intent("open_url", target=url, args=u_args, raw_text=url), reply_lang=reply_lang))

    if act == "click_target" and target:
        if cdp_active:
            from . import cdp_client

            dom_hit = cdp_client.find_element_by_label(target, prefer_tags=frozenset({"button", "a"}))
            if dom_hit is not None:
                c_res = cdp_client.click_element(int(dom_hit["id"]))
                if c_res.get("confirm_required"):
                    return (
                        "ask_user",
                        ExecutionResult(False, str(c_res.get("error") or "Blocked irreversible CDP click."), verified=True, action_taken="goal_confirm"),
                    )
                if c_res.get("ok"):
                    return ("step", ExecutionResult(True, f"Clicked DOM element #{dom_hit['id']} '{c_res.get('label', target)}'", verified=True, action_taken="cdp_click"))
        res = executor._click_target(Intent("click_target", target=target, raw_text=target), allow_vision_fallback=False)
        return ("step", res)

    if act == "fill_field" and target:
        if cdp_active:
            from . import cdp_client

            dom_hit = cdp_client.find_element_by_label(target, prefer_tags=frozenset({"input", "textarea"}))
            if dom_hit is not None:
                f_res = cdp_client.fill_element(int(dom_hit["id"]), text)
                if not f_res.get("ok") and "password/secret" in str(f_res.get("error") or "").lower():
                    return (
                        "ask_user",
                        ExecutionResult(False, str(f_res.get("error")), verified=True, action_taken="goal_confirm"),
                    )
                if f_res.get("ok"):
                    return ("step", ExecutionResult(True, f"Filled DOM element #{dom_hit['id']} '{f_res.get('label', target)}'", verified=True, action_taken="cdp_fill"))
        return ("step", executor._fill_field(Intent("fill_field", target=target, args={"text": text}, raw_text=target)))

    if act == "type_text" and text:
        return ("step", executor.run_one(Intent("type_text", target=text, raw_text=text), reply_lang=reply_lang))

    if act == "hotkey" and target:
        combo = target.lower().replace(" ", "")
        if combo not in _GOAL_SAFE_HOTKEYS:
            return ("step", ExecutionResult(False, f"Hotkey '{target}' is not allowed in autonomous goal mode", verified=True))
        return ("step", executor.run_one(Intent("hotkey", target=combo, raw_text=combo), reply_lang=reply_lang))

    if act == "scroll":
        direction = str(step.get("direction") or target or "down").strip().lower()
        if direction not in {"up", "down", "left", "right"}:
            direction = "down"
        dy_val = 5 if direction == "up" else (-5 if direction == "down" else 0)
        return ("step", executor.run_one(Intent("scroll", target=direction, args={"dy": dy_val, "amount": 5}, raw_text=f"scroll {direction}"), reply_lang=reply_lang))

    if act == "wait_ms":
        try:
            ms = max(250, min(2500, int(step.get("ms") or 900)))
        except (TypeError, ValueError):
            ms = 900
        return ("step", executor.run_one(Intent("wait_ms", target=str(ms), args={"ms": ms}), reply_lang=reply_lang))

    if act == "clipboard_ai":
        sub = target.lower() if target.lower() in {"summarize", "grammar", "translate", "reply"} else "summarize"
        return ("step", executor.run_one(Intent("clipboard_ai", target=sub, args={"lang": text or "english", "paste": False}), reply_lang=reply_lang))

    if act == "screen_qa":
        return ("step", executor.run_one(Intent("screen_qa", target="question", args={"prompt": text or target or parent_intent.target}), reply_lang=reply_lang))

    if act == "remember" and target and text:
        return ("step", executor._memory_op(Intent("memory", target="set", args={"key": target, "value": text}), reply_lang=reply_lang))

    return ("step", ExecutionResult(False, f"Unsupported or incomplete goal action: {act}", verified=True))


def run_goal(executor: Any, intent: Intent, *, reply_lang: str = "en") -> ExecutionResult:
    """Closed-loop Observe -> Plan -> Safety Check -> Act -> Verify execution with bounded time/call budget."""
    import hashlib
    import json
    import os
    import tempfile
    from pathlib import Path

    from .resources import DEFAULT_UTTERANCE_MAX_LLM_CALLS, ExecutionBudget

    goal = (intent.target or intent.raw_text or "").strip()
    if not goal:
        return ExecutionResult(False, "Empty goal task", verified=True)
    app_idx = executor._app_index if executor._app_index is not None else _ex_sym("AppIndex", AppIndex)()
    executor._app_index = app_idx
    _fast_open = _ex_sym("fast_open_app_intent")
    _is_filler = _ex_sym("_is_open_filler_only")
    fast_open = _fast_open(goal, app_idx, raw_text=intent.raw_text or goal)
    if fast_open is None and _is_filler(goal) and intent.raw_text:
        fast_open = _fast_open(intent.raw_text, app_idx, raw_text=intent.raw_text)
    if fast_open is not None:
        return executor._open_app(fast_open)

    # Deterministic 0-LLM shortcut for job-search/apply goals when an active job workflow exists.
    if intent.args.get("allow_job_shortcut", True) is not False:
        _g_low = goal.lower()
        if (
            re.search(r"\b(?:linkedin|linkdin|lindin|linked\s+in|naukri|indeed)\b", _g_low)
            and re.search(r"\b(?:jobs?|listings?|roles?|openings?)\b", _g_low)
            and re.search(r"\b(?:apply|shortlist|identify\s+suitable|prepare)\b", _g_low)
        ):
            try:
                from .job_assistant import load_active_job_context, prepare_suitable_applications

                _j_sess_path = intent.args.get("job_session_path")
                _j_ctx = load_active_job_context(session_path=Path(_j_sess_path) if _j_sess_path else None)
                if _j_ctx:
                    _plat = "naukri" if "naukri" in _g_low else ("indeed" if "indeed" in _g_low else "linkedin")
                    _j_res = prepare_suitable_applications(
                        session_path=Path(_j_sess_path) if _j_sess_path else None,
                        platform=_plat,
                    )
                    return ExecutionResult(
                        bool(_j_res.get("ok")),
                        str(_j_res.get("message") or _j_res.get("error") or ""),
                        verified=True,
                        action_taken="job_application_prepared" if _j_res.get("ok") else "job_workflow_needs_inspection",
                        data={
                            **_j_res,
                            "llm_calls_used": 0,
                            "shortcut": "deterministic_job_workflow",
                        },
                    )
            except Exception:
                pass

    # Resumable goal checkpoint store (isolated next to memory.path when available).
    _ckpt_arg = intent.args.get("checkpoint_path")
    _mem_p = getattr(getattr(executor, "memory", None), "path", None)
    _ckpt_path = Path(_ckpt_arg) if _ckpt_arg else ((Path(_mem_p).parent / "goal_checkpoints.json") if _mem_p else (Path.home() / ".aero" / "goal_checkpoints.json"))
    _ckpt_key = hashlib.sha256(goal.lower().encode("utf-8")).hexdigest()[:12]
    _ckpt_id = str(intent.args.get("checkpoint_id") or f"gk-{_ckpt_key}")

    def _read_ckpts() -> dict[str, Any]:
        try:
            if not _ckpt_path.is_file():
                return {}
            raw_c = json.loads(_ckpt_path.read_text(encoding="utf-8"))
            return raw_c if isinstance(raw_c, dict) else {}
        except Exception:
            return {}

    def _save_ckpt(status: str, *, extra_reason: str = "", pending_approval: dict[str, Any] | None = None) -> bool:
        try:
            from .brain import scrub_secrets as _scrub_ck

            all_c = _read_ckpts()
            all_c[_ckpt_id] = {
                "checkpoint_id": _ckpt_id,
                "goal": _scrub_ck(goal)[:240],
                "status": status,
                "reason": _scrub_ck(extra_reason)[:200],
                "completed_steps": list(completed_steps[-15:]),
                "history": [_scrub_ck(h)[:200] for h in history[-15:]],
                "actions_taken": int(actions_taken),
                "last_turn": int(last_completed_turn),
                "last_sig": last_sig,
                "prev_obs_sig": prev_obs_sig[:200],
                "cumulative_llm_calls": int(cumulative_llm_calls),
                "pending_user_approval": pending_approval,
                "llm_trace": list(llm_trace[-12:]),
                "updated_ts": round(time.time(), 3),
            }
            if len(all_c) > 8:
                oldest_k = sorted(all_c.keys(), key=lambda k: float((all_c[k] or {}).get("updated_ts") or 0.0))[0]
                all_c.pop(oldest_k, None)
            _ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(prefix=".gck_", suffix=".tmp", dir=str(_ckpt_path.parent))
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(json.dumps(all_c, ensure_ascii=False, indent=2) + "\n")
                    fh.flush()
                os.replace(tmp, _ckpt_path)
                return True
            except Exception:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                return False
        except Exception:
            return False

    try:
        max_turns = max(3, min(15, int(intent.args.get("max_turns") or 12)))
    except (TypeError, ValueError):
        max_turns = 12
    try:
        max_seconds = max(10.0, min(300.0, float(intent.args.get("max_seconds") or 90.0)))
    except (TypeError, ValueError):
        max_seconds = 90.0
    try:
        explicit_llm_cap = intent.args.get("max_llm_calls")
        max_llm_calls = (
            max(1, min(25, int(explicit_llm_cap)))
            if explicit_llm_cap is not None
            else DEFAULT_UTTERANCE_MAX_LLM_CALLS
        )
    except (TypeError, ValueError):
        max_llm_calls = DEFAULT_UTTERANCE_MAX_LLM_CALLS
    ub = getattr(executor, "_utterance_budget", None)
    if ub is not None and intent.args.get("max_llm_calls") is None:
        rem_u = max(0, int(ub.max_llm_calls) - int(ub.llm_calls_used))
        max_llm_calls = min(max_llm_calls, rem_u)
    budget = ExecutionBudget(max_steps=max_turns, max_seconds=max_seconds, max_llm_calls=max_llm_calls)
    context_hint = str(intent.args.get("context") or "").strip()[:240]
    mem_ctx = executor.memory.format_context(query=goal, fact_limit=5, ep_limit=2)

    history: list[str] = []
    completed_steps: list[dict[str, Any]] = []
    llm_trace: list[dict[str, Any]] = []
    llm_cache: dict[str, dict[str, Any]] = {}
    last_sig = ""
    prev_obs_sig = ""
    repeat_count = 0
    stuck_count = 0
    actions_taken = 0
    last_completed_turn = 0
    cumulative_llm_calls = 0
    pending_user_approval: dict[str, Any] | None = None
    resumed_from_checkpoint = False
    skipped_completed_count = 0
    completed_action_sigs: set[str] = set()
    _NON_REPEAT_RESUME_ACTS = frozenset({"open_url", "open_app", "cdp_navigate", "remember", "fill_field", "cdp_fill", "type_text"})
    last_step_ok = False
    last_step_verified = False
    last_screen_changed = True

    if intent.args.get("resume", False) or intent.args.get("checkpoint_id"):
        _saved = _read_ckpts().get(_ckpt_id)
        if isinstance(_saved, dict) and _saved.get("status") in {"paused_budget", "awaiting_approval", "in_progress"}:
            resumed_from_checkpoint = True
            history = list(_saved.get("history") or [])
            completed_steps = list(_saved.get("completed_steps") or [])
            for _cs in completed_steps:
                if isinstance(_cs, dict) and _cs.get("ok") and str(_cs.get("action") or "").lower() in _NON_REPEAT_RESUME_ACTS:
                    completed_action_sigs.add(f"{str(_cs.get('action') or '').lower()}:{str(_cs.get('target') or '').lower()}")
            actions_taken = int(_saved.get("actions_taken") or 0)
            last_completed_turn = int(_saved.get("last_turn") or 0)
            last_sig = str(_saved.get("last_sig") or "")
            prev_obs_sig = str(_saved.get("prev_obs_sig") or "")
            cumulative_llm_calls = int(_saved.get("cumulative_llm_calls") or 0)
            pending_user_approval = _saved.get("pending_user_approval") if isinstance(_saved.get("pending_user_approval"), dict) else None
            llm_trace = list(_saved.get("llm_trace") or [])
            if history:
                context_hint = (context_hint + " | Resumed after: " + history[-1][:140]).strip(" | ")[:240]

    get_ctx_fn = _ex_sym("get_screen_context", get_screen_context)
    get_rect_fn = _ex_sym("get_foreground_rect", get_foreground_rect)
    cap_frame_fn = _ex_sym("capture_screen_frame", capture_screen_frame)
    ocr_img_fn = _ex_sym("read_text_from_image", read_text_from_image)
    crop_roi_fn = _ex_sym("crop_gray_roi", crop_gray_roi)
    enc_png_fn = _ex_sym("encode_png_from_image", encode_png_from_image)
    ocr_screen_fn = _ex_sym("read_screen_text", read_screen_text)
    mad_fn = _ex_sym("frame_mad", frame_mad)
    cap_png_fn = _ex_sym("capture_screen_png", capture_screen_png)
    fg_info_fn = _ex_sym("_foreground_info")
    diff_fn = _ex_sym("mean_abs_diff", mean_abs_diff)
    sys_prompt_fn = _ex_sym("_goal_system_prompt", _goal_system_prompt)

    start_turn = last_completed_turn + 1
    end_turn = start_turn + max_turns
    for turn in range(start_turn, end_turn):
        ok_b, b_why = budget.check(killswitch=executor.killswitch)
        if not ok_b:
            if b_why == "stopped":
                executor._status("Goal stopped (Esc x2)", "#ef4444")
                return ExecutionResult(False, "Goal stopped by user (Esc x2)", verified=True)
            _save_ckpt("paused_budget", extra_reason=b_why, pending_approval=pending_user_approval)
            executor._status(f"Paused ({b_why})", "#f59e0b")
            return ExecutionResult(
                False,
                f"Paused goal '{goal}' after hitting budget limit ({b_why}). Actions taken: {actions_taken}. "
                f"Checkpoint saved ({_ckpt_id}); cumulative LLM calls: {cumulative_llm_calls}. Resume from checkpoint instead of restarting.",
                verified=True,
                action_taken="goal_budget_exceeded",
                data={
                    "status": "Paused",
                    "checkpoint_id": _ckpt_id,
                    "checkpoint_path": str(_ckpt_path),
                    "resumable": True,
                    "resumed_from_checkpoint": resumed_from_checkpoint,
                    "skipped_completed_count": skipped_completed_count,
                    "reason": b_why,
                    "actions_taken": actions_taken,
                    "completed_steps": list(completed_steps),
                    "turn_llm_calls": int(budget.llm_calls_used),
                    "cumulative_llm_calls": cumulative_llm_calls,
                    "pending_user_approval": pending_user_approval,
                    "llm_trace": list(llm_trace),
                },
            )

        executor._status(f"Goal {turn}/{max_turns}: observing...", "#38bdf8")
        fg_uia, ui_labels = get_ctx_fn(max_labels=14)
        from . import screen_context as _sc
        from .visual_target import is_sensitive_window as _is_sens

        if _is_sens(fg_uia) and not _sc._allow_local_only_brain(executor.brain):
            executor._status("Sensitive window protected", "#f59e0b")
            return ExecutionResult(
                False,
                f"Paused goal '{goal}': active window looks sensitive (auth/password/OTP/banking) — screenshot and OCR blocked from cloud AI.",
                verified=True,
                action_taken="goal_blocked_sensitive",
            )
        roi_rect = get_rect_fn()
        snap = cap_frame_fn()
        if snap is not None:
            snap_img, snap_ox, snap_oy = snap
            fg_ocr = fg_uia
            ocr_text = ocr_img_fn(snap_img, off_x=snap_ox, off_y=snap_oy, max_chars=2200)
            mad_before = crop_roi_fn(snap_img, roi_rect, off_x=snap_ox, off_y=snap_oy)
            need_png = (not _is_sens(fg_uia)) and (stuck_count >= 1 or (fg_uia in {"", "Desktop"} and not ui_labels and len(ocr_text) < 20))
            img_png = enc_png_fn(snap_img, max_width=960) if need_png else None
        else:
            fg_ocr, ocr_text = ocr_screen_fn(max_chars=2200)
            if _is_sens(fg_ocr) and not _sc._allow_local_only_brain(executor.brain):
                executor._status("Sensitive window protected", "#f59e0b")
                return ExecutionResult(
                    False,
                    f"Paused goal '{goal}': active window looks sensitive (auth/password/OTP/banking) — OCR blocked from cloud AI.",
                    verified=True,
                    action_taken="goal_blocked_sensitive",
                )
            mad_before = mad_fn(roi_rect)
            need_png = (not _is_sens(fg_uia or fg_ocr)) and (stuck_count >= 1 or ((fg_uia or fg_ocr or "Desktop") in {"", "Desktop"} and not ui_labels and len(ocr_text) < 20))
            img_png = cap_png_fn(max_width=960) if need_png else None
        fg = fg_uia or fg_ocr or "Desktop"
        cdp_snap = executor._goal_cdp_snapshot(fg)
        cdp_active = cdp_snap is not None
        cdp_sig = f"|{cdp_snap['url']}|{cdp_snap['title']}" if cdp_snap is not None else ""
        obs_sig = f"{fg}{cdp_sig}|{'/'.join(ui_labels[:6])}|{ocr_text[:140]}"
        if prev_obs_sig and obs_sig != prev_obs_sig:
            stuck_count = 0
        prev_obs_sig = obs_sig

        parts = [f"Goal: {goal}", f"Turn: {turn}/{max_turns}"]
        if context_hint and turn == 1:
            parts.append(f"Prior steps context: {context_hint}")
        if mem_ctx:
            parts.append(mem_ctx)
        parts.append(f"Foreground window: {fg}")
        if cdp_snap is not None:
            from .audit import fence_untrusted_text

            el_lines = [
                f"#{e['id']} [{e.get('tag', '')}] {str(e.get('label') or '').strip()}"
                for e in cdp_snap["elements"][:24]
                if str(e.get("label") or "").strip()
            ]
            dom_block = f"URL: {cdp_snap['url']}\nTitle: {cdp_snap['title']}\n" + "\n".join(el_lines)
            parts.append("CDP active — prefer cdp_click/cdp_fill/cdp_navigate with element #ID:")
            parts.append(fence_untrusted_text("CDP DOM", dom_block, max_chars=1800))
        parts.append("UIA elements: " + (", ".join(ui_labels) if ui_labels else "(none)"))
        from .audit import fence_untrusted_text
        from .brain import scrub_secrets as _scrub_goal

        parts.append("Visible screen text:\n" + (fence_untrusted_text("SCREEN_OCR", _scrub_goal(ocr_text), max_chars=2200) if ocr_text else "(no OCR text)"))
        if history:
            parts.append("Recent turns:\n" + "\n".join(history[-5:]))
        if repeat_count >= 1 or stuck_count >= 2:
            if "click" in last_sig:
                parts.append(
                    f"Recovery hint: No visible change near the click ({last_sig}). "
                    "Inspect the new screen for effects elsewhere. Do not repeat this click or assume it worked — try scrolling, another label, or cdp_click/open_url."
                )
            else:
                parts.append(
                    f"Recovery hint: Previous action '{last_sig}' made no visible change. "
                    "Do NOT repeat it — try scrolling, picking a different visible UIA/OCR label, or using open_url."
                )
        prompt = "\n".join(parts)

        executor._status(f"Goal {turn}/{end_turn - 1}: thinking...", "#a855f7")
        obs_hash = hashlib.sha256(f"{goal}|{obs_sig}".encode("utf-8")).hexdigest()[:16]
        deduped = False
        if obs_hash in llm_cache and last_step_ok and not last_screen_changed:
            parsed = dict(llm_cache[obs_hash])
            provider_used = "cache"
            deduped = True
            llm_trace.append({
                "turn": turn,
                "provider": "cache",
                "action": str(parsed.get("action") or ""),
                "obs_hash": obs_hash,
                "deduped": True,
                "step_llm_calls": 0,
                "cumulative_llm_calls": cumulative_llm_calls,
            })
        else:
            ok_llm, llm_why = budget.check(killswitch=executor.killswitch)
            if not ok_llm:
                if llm_why != "stopped":
                    _save_ckpt("paused_budget", extra_reason=llm_why, pending_approval=pending_user_approval)
                return ExecutionResult(
                    False,
                    "Goal stopped by user (Esc x2)" if llm_why == "stopped" else f"Stopped goal '{goal}' before LLM call ({llm_why}). Checkpoint saved ({_ckpt_id}).",
                    verified=True,
                    action_taken="goal_budget_exceeded" if llm_why != "stopped" else "goal_stopped",
                    data={"checkpoint_id": _ckpt_id, "resumable": llm_why != "stopped", "cumulative_llm_calls": cumulative_llm_calls, "completed_steps": list(completed_steps), "pending_user_approval": pending_user_approval, "llm_trace": list(llm_trace)} if llm_why != "stopped" else None,
                )
            budget.llm_calls_used += 1
            cumulative_llm_calls += 1
            if ub is not None:
                ub.llm_calls_used += 1
            parsed, provider_used = executor.brain.ask_json(
                prompt,
                system=sys_prompt_fn(reply_lang),
                image_png=img_png,
                max_tokens=500,
                timeout_s=min(30.0 if img_png else 16.0, max(3.0, budget.remaining_s())),
            )
            step_calls = 1
            if (not isinstance(parsed, dict) or not parsed.get("action")) and img_png is not None:
                ok_r, r_why = budget.check(killswitch=executor.killswitch)
                if not ok_r:
                    if r_why != "stopped":
                        _save_ckpt("paused_budget", extra_reason=r_why, pending_approval=pending_user_approval)
                    return ExecutionResult(
                        False,
                        "Goal stopped by user (Esc x2)" if r_why == "stopped" else f"Stopped goal '{goal}' before fallback call ({r_why}). Checkpoint saved ({_ckpt_id}).",
                        verified=True,
                        action_taken="goal_budget_exceeded" if r_why != "stopped" else "goal_stopped",
                        data={"checkpoint_id": _ckpt_id, "resumable": r_why != "stopped", "cumulative_llm_calls": cumulative_llm_calls, "completed_steps": list(completed_steps), "pending_user_approval": pending_user_approval, "llm_trace": list(llm_trace)} if r_why != "stopped" else None,
                    )
                budget.llm_calls_used += 1
                cumulative_llm_calls += 1
                step_calls += 1
                if ub is not None:
                    ub.llm_calls_used += 1
                # If vision fallback (Ollama/Gemini) timed out or failed, retry text-only via Groq using UIA/OCR + window title.
                parsed, provider_used = executor.brain.ask_json(
                    prompt + "\nNote: screenshot vision unavailable; choose next action using Foreground window, UIA elements, OCR, open_url, or hotkey.",
                    system=sys_prompt_fn(reply_lang),
                    image_png=None,
                    max_tokens=500,
                    timeout_s=min(16.0, max(3.0, budget.remaining_s())),
                )
            if isinstance(parsed, dict) and parsed.get("action"):
                llm_cache[obs_hash] = dict(parsed)
            llm_trace.append({
                "turn": turn,
                "provider": str(provider_used or ""),
                "action": str(parsed.get("action") or "") if isinstance(parsed, dict) else "",
                "obs_hash": obs_hash,
                "deduped": False,
                "step_llm_calls": step_calls,
                "cumulative_llm_calls": cumulative_llm_calls,
            })
        if not isinstance(parsed, dict) or not parsed.get("action"):
            executor._status("Goal planner unavailable", "#ef4444")
            if getattr(executor.brain, "last_all_failed", False) and hasattr(executor.brain, "format_unavailable_reason"):
                reason = str(executor.brain.format_unavailable_reason(reply_lang))
                return ExecutionResult(
                    False,
                    f"Goal planner failed: {reason}",
                    verified=True,
                    action_taken="goal_ai_unavailable",
                )
            return ExecutionResult(
                False,
                f"Goal planner failed ({provider_used}). Make sure Groq, OpenRouter, Gemini, or Ollama is running.",
                verified=True,
            )

        act = str(parsed.get("action") or "").strip().lower()
        sig = f"{act}:{parsed.get('target', '')}:{str(parsed.get('text', ''))[:32]}:{parsed.get('direction', '')}".lower()
        if sig == last_sig:
            repeat_count += 1
            if repeat_count >= 3:
                executor._status("Goal stuck (repeating)", "#f59e0b")
                return ExecutionResult(
                    False,
                    f"Stopped after repeating '{act}' {repeat_count} times without progress.",
                    verified=True,
                    action_taken="goal_stuck",
                )
        else:
            last_sig = sig
            repeat_count = 0

        if executor.killswitch.stopped:
            executor._status("Goal stopped (Esc x2)", "#ef4444")
            return ExecutionResult(False, "Goal stopped by user (Esc x2)", verified=True)

        # Resume safety: never repeat an already-completed non-idempotent step loaded from checkpoint.
        _resume_sig = f"{act}:{str(parsed.get('target') or '').lower()}"
        if resumed_from_checkpoint and act in _NON_REPEAT_RESUME_ACTS and _resume_sig in completed_action_sigs:
            skipped_completed_count += 1
            history.append(f"Turn {turn}: skipped already-completed {_resume_sig} from checkpoint")
            continue

        executor._status(f"Goal {turn}/{max_turns}: {act}...", "#38bdf8")
        budget.steps_used += 1
        status_kind, step_res = executor._goal_exec_step(parsed, intent, reply_lang=reply_lang, cdp_active=cdp_active)
        if status_kind == "done":
            executor._pulse_here("Goal done", pulse=True)
            has_evidence = actions_taken > 0 and last_step_verified
            if has_evidence:
                _save_ckpt("completed", extra_reason="verified_done", pending_approval=None)
                executor._overlay_state("completed", step_res.message[:36])
                executor._status(step_res.message[:36], "#22c55e")
                return ExecutionResult(
                    True,
                    step_res.message,
                    verified=True,
                    action_taken=step_res.action_taken or "goal_done",
                    data={
                        "checkpoint_id": _ckpt_id,
                        "resumed_from_checkpoint": resumed_from_checkpoint,
                        "completed_steps": list(completed_steps),
                        "cumulative_llm_calls": cumulative_llm_calls,
                        "pending_user_approval": pending_user_approval,
                        "llm_trace": list(llm_trace),
                    },
                )
            executor._overlay_state("waiting", "Goal unverified")
            executor._status("Goal done (unverified)", "#f59e0b")
            note = (
                f"{step_res.message} (unverified — no independent post-action evidence confirmed)"
                if actions_taken > 0
                else f"{step_res.message} (unverified — 0 actions executed; inspect screen before assuming done)"
            )
            return ExecutionResult(
                False,
                note,
                verified=False,
                action_taken="goal_done_unverified",
            )
        if status_kind == "ask_user":
            pending_user_approval = {
                "turn": turn,
                "action": act,
                "target": str(parsed.get("target") or "")[:120],
                "message": step_res.message[:200],
            }
            _save_ckpt("awaiting_approval", extra_reason="needs_confirmation", pending_approval=pending_user_approval)
            executor._status("Needs confirmation", "#f59e0b")
            return ExecutionResult(
                step_res.ok,
                step_res.message,
                verified=step_res.verified,
                action_taken=step_res.action_taken or "goal_ask",
                data={
                    "checkpoint_id": _ckpt_id,
                    "pending_user_approval": pending_user_approval,
                    "completed_steps": list(completed_steps),
                    "cumulative_llm_calls": cumulative_llm_calls,
                    "llm_trace": list(llm_trace),
                },
            )
        if status_kind == "fail":
            executor._status("Goal could not finish", "#ef4444")
            return step_res

        actions_taken += 1
        last_completed_turn = turn
        completed_steps.append({
            "turn": turn,
            "action": act,
            "target": str(parsed.get("target") or "")[:80],
            "ok": bool(step_res.ok),
            "deduped": deduped,
        })
        if step_res.ok and act in _NON_REPEAT_RESUME_ACTS:
            completed_action_sigs.add(_resume_sig)
        _save_ckpt("in_progress", pending_approval=pending_user_approval)
        if deduped and act in {"click_target", "scroll", "hotkey"}:
            # Avoid burning turns looping on an unchanged cached no-op action.
            _save_ckpt("paused_budget", extra_reason="duplicate_observation", pending_approval=pending_user_approval)
            return ExecutionResult(
                False,
                f"Stopped goal '{goal}' to avoid repeating an identical LLM call on an unchanged screen. Checkpoint saved ({_ckpt_id}).",
                verified=True,
                action_taken="goal_duplicate_obs_paused",
                data={
                    "checkpoint_id": _ckpt_id,
                    "resumable": True,
                    "completed_steps": list(completed_steps),
                    "cumulative_llm_calls": cumulative_llm_calls,
                    "pending_user_approval": pending_user_approval,
                    "llm_trace": list(llm_trace),
                },
            )
        if step_res.ok and act not in {"wait_ms", "remember"} and not executor.killswitch.stopped:
            time.sleep(0.35)
        fg_after_hwnd = 0
        try:
            fg_after_raw = fg_info_fn()
            fg_after_hwnd = int(fg_after_raw[0] or 0)
            fg_after = str(fg_after_raw[1] or "")
        except Exception:
            fg_after = ""
        mad_after = mad_fn(roi_rect)
        diff_val = diff_fn(mad_before, mad_after) if (mad_before is not None and mad_after is not None) else 0.0
        cdp_changed = False
        if act in {"cdp_navigate", "cdp_click", "cdp_fill"} and step_res.ok and cdp_snap is not None:
            cdp_after = executor._goal_cdp_snapshot(fg_after or fg)
            if cdp_after is not None:
                before_els = [(e.get("id"), e.get("tag"), e.get("label"), e.get("value")) for e in (cdp_snap.get("elements") or [])]
                after_els = [(e.get("id"), e.get("tag"), e.get("label"), e.get("value")) for e in (cdp_after.get("elements") or [])]
                cdp_changed = (
                    str(cdp_after.get("url") or "") != str(cdp_snap.get("url") or "")
                    or str(cdp_after.get("title") or "") != str(cdp_snap.get("title") or "")
                    or after_els != before_els
                )
        screen_changed = (
            bool(fg_after and fg_after != fg)
            or (fg_after_hwnd > 0 and diff_val >= 1.5)
            or diff_val >= 1.5
            or cdp_changed
        )
        if not step_res.ok or (
            mad_before is not None
            and mad_after is not None
            and not screen_changed
            and act in {"click_target", "hotkey", "scroll", "fill_field", "type_text"}
        ):
            stuck_count += 1
        elif screen_changed:
            stuck_count = max(0, stuck_count - 1)
        last_step_ok = bool(step_res.ok)
        last_step_verified = bool(step_res.ok and step_res.verified and screen_changed)
        last_screen_changed = bool(screen_changed)

        outcome_tag = "ok" if step_res.ok else "fail"
        no_change_note = ""
        if (
            step_res.ok
            and mad_before is not None
            and mad_after is not None
            and not screen_changed
            and act in {"click_target", "hotkey", "scroll", "fill_field", "type_text"}
        ):
            no_change_note = " — no visible change; do not repeat blindly"
        elif step_res.ok and fg_after and fg_after != fg and act not in {"open_app", "open_url", "cdp_navigate"}:
            no_change_note = " — foreground window changed; check the new screen"
        history.append(
            f"Turn {turn}: {act}({parsed.get('target') or parsed.get('text') or parsed.get('direction') or ''}) "
            f"-> {outcome_tag}: {step_res.message[:90]} (changed={screen_changed}{no_change_note})"
        )

    executor._status("Goal turn limit reached", "#f59e0b")
    return ExecutionResult(
        False,
        f"Reached max {max_turns} turns after {actions_taken} step(s) on '{goal}'. Last step: {history[-1] if history else 'none'}",
        verified=True,
        action_taken="goal_max_turns",
    )
