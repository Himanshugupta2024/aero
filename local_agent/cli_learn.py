"""Approval-gated self-learning CLI command handler (`aero learn`)."""

from __future__ import annotations

import argparse
import json
from typing import Any


def _cmd_learn(args: argparse.Namespace, *, cli_mod: Any = None) -> int:
    _cli = cli_mod
    if _cli is None:
        from . import cli as _cli
    from .learning import LearningEngine

    eng = LearningEngine(_cli.MemoryStore())
    act = str(args.action or "status").strip().lower()
    items = list(getattr(args, "items", None) or [])
    f_status = str(getattr(args, "filter_status", "") or "").strip().lower() or None

    if act == "status":
        from .lesson_loop import compute_skill_reliability

        st = eng.status_summary()
        rel = compute_skill_reliability(eng.memory, limit=10)
        st["skill_reliability"] = rel
        lines = [
            f"Aliases     : pending={st['alias']['pending']} approved={st['alias']['approved']} rejected={st['alias']['rejected']} rolled_back={st['alias']['rolled_back']}",
            f"Patterns    : pending={st['pattern']['pending']} approved={st['pattern']['approved']} rejected={st['pattern']['rejected']} rolled_back={st['pattern']['rolled_back']}",
            f"Failures    : pending={st['failure']['pending']} approved={st['failure']['approved']} rejected={st['failure']['rejected']} rolled_back={st['failure']['rolled_back']}",
            f"Preferences : pending={st['preference']['pending']} approved={st['preference']['approved']} rejected={st['preference']['rejected']} rolled_back={st['preference']['rolled_back']}",
            f"Feedback    : pending={st['feedback']['pending']} approved={st['feedback']['approved']} rejected={st['feedback']['rejected']} rolled_back={st['feedback']['rolled_back']}",
            f"Highlights  : outdated_habits={st['outdated_habits']} recurring_failures={st['recurring_failures']} verified_fixes={st['verified_fixes']}",
            f"Audit events: {st['audit_events']}",
        ]
        if rel:
            lines.append("Skill reliability:")
            for r in rel[:8]:
                err_s = f" err={r['top_error_category']}" if r["top_error_category"] else ""
                lines.append(f"  - {r['skill']:24s} ok={r['success_rate']*100:5.1f}% (n={r['total']}, avg={r['avg_latency_ms']}ms){err_s}")
        _cli._emit(json_mode=args.json, ok=True, command="learn", status="ok", data=st, human_text="\n".join(lines))
        return 0

    if act == "suggest":
        from .recommendations import generate_recommendations

        recs = generate_recommendations(memory=eng.memory, limit=int(getattr(args, "limit", 3) or 3))
        lines = [
            f"  [{r['kind']}] {r['title']} — {r['reason']} (run: {r['command_hint']})"
            for r in recs
        ] if recs else ["No proactive suggestions right now."]
        _cli._emit(json_mode=args.json, ok=True, command="learn", status="ok", data=recs, human_text="\n".join(lines))
        return 0

    if act in {"review", "pending"}:
        q = eng.review_queue(scan_habits_now=True)
        lines = ["Pending Learning Review Queue:"]
        for row in q["pending_aliases"]:
            lines.append(f"  [{row['item_id']}] alias: '{row['normalized_phrase']}' -> '{row['target_command']}' (hits={row['hit_count']})")
        for row in q["pending_patterns"]:
            lines.append(f"  [{row['item_id']}] pattern (x{row['count']}): {' -> '.join(row['sequence'])} [macro={row['suggested_macro']}]")
        for row in q["outdated_habits"]:
            lines.append(f"  [{row['item_id']}] OUTDATED habit ({row['outdated_reason']}): macro='{row.get('source_macro_key') or row['suggested_macro']}'")
        for row in q["pending_failures"]:
            ver = "verified" if row["recovery_verified"] else "unverified"
            lines.append(f"  [{row['item_id']}] failure ({row['error_category']} x{row['occurrences']}): {row['command']} | recovery='{row['recovery_command']}' ({ver})")
        for row in q["pending_preferences"]:
            lines.append(f"  [{row['item_id']}] pref {row['pref_type']}.{row['pref_key']} = {row['pref_value']}")
        for row in q["pending_feedback"]:
            lines.append(f"  [{row['item_id']}] feedback ({row['rating']:+d}): {row['task_text']}")
        fw = q.get("feedback_warnings") or {}
        for ref_w in fw.get("flagged_refs") or []:
            lines.append(f"  [WARN] negative feedback on {ref_w['item_ref']} (count={ref_w['negative_count']})")
        for dis in fw.get("recurring_disliked") or []:
            lines.append(f"  [WARN] recurring disliked task '{dis['task']}' ({dis['negative_count']} negative)")
        if len(lines) == 1:
            lines.append("  (No pending learning items.)")
        if q["recent_missed_utterances"]:
            lines.append("Recent missed/unclear voice utterances:")
            for m in q["recent_missed_utterances"][:5]:
                lines.append(f"  - [{m['status']}] {m['utterance']}")
        _cli._emit(json_mode=args.json, ok=True, command="learn", status="ok", data=q, human_text="\n".join(lines))
        return 0

    if act == "corrections":
        from .learning import parse_item_id

        prop = getattr(args, "propose", None)
        if prop is not None:
            if len(prop) < 2:
                _cli._emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error='Usage: aero learn corrections --propose "<heard>" "<target>"')
                return 2
            res = eng.propose_correction(prop[0], " ".join(prop[1:]))
            ok = bool(res.get("ok"))
            msg = f"Proposed {res.get('item_id')} ({res.get('status')}). Approve with: aero learn corrections approve {res.get('item_id')}" if ok else ""
            _cli._emit(json_mode=args.json, ok=ok, command="learn", status="ok" if ok else "blocked", data=res, error=None if ok else str(res.get("error") or ""), human_text=msg)
            return 0 if ok else 1

        sub = items[0].strip().lower() if items else ""
        if sub == "review":
            pending = eng.list_corrections(status="pending", limit=50)
            lines = ["Correction Review Queue:"] + [
                f"  [{r['item_id']}] '{r['normalized_phrase']}' -> '{r['target_command']}' (hits={r['hit_count']})" for r in pending
            ]
            if len(lines) == 1:
                lines.append("  (No pending corrections.)")
            _cli._emit(json_mode=args.json, ok=True, command="learn", status="ok", data={"items": pending}, human_text="\n".join(lines))
            return 0

        if sub == "show":
            if len(items) < 2:
                _cli._emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error="Usage: aero learn corrections show <AL-ID>")
                return 2
            det = eng.get_correction_detail(items[1])
            ok = bool(det.get("ok"))
            if not ok:
                _cli._emit(json_mode=args.json, ok=False, command="learn", status="error", data=det, error=str(det.get("error") or ""))
                return 1
            it = det["item"]
            lines = [
                f"[{it['item_id']}] ({it['status']}) '{it['normalized_phrase']}' -> '{it['target_command']}' (hits={it['hit_count']})",
                f"  Source : {it.get('source') or '-'} | Reason: {it.get('reason') or '-'}",
            ]
            if det["events"]:
                lines.append("  Audit history:")
                for ev in det["events"][:5]:
                    lines.append(f"    - {ev['event']} ({ev['actor']}): {ev['detail']}")
            _cli._emit(json_mode=args.json, ok=True, command="learn", status="ok", data=det, human_text="\n".join(lines))
            return 0

        if sub == "edit":
            if len(items) < 2:
                _cli._emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error="Usage: aero learn corrections edit <AL-ID> --value '<target>'")
                return 2
            res = eng.edit_correction(items[1], target_command=getattr(args, "value", None))
            ok = bool(res.get("ok"))
            msg = f"Updated {res.get('item_id')} (pending approval)." if ok else ""
            _cli._emit(json_mode=args.json, ok=ok, command="learn", status="ok" if ok else "error", data=res, error=None if ok else str(res.get("error") or ""), human_text=msg)
            return 0 if ok else 1

        if sub in {"approve", "reject", "undo", "delete"}:
            if len(items) < 2:
                _cli._emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error=f"Usage: aero learn corrections {sub} <AL-ID>")
                return 2
            al_id = items[1]
            itype, _row_id = parse_item_id(al_id)
            if itype != "alias":
                _cli._emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error=f"Expected an alias ID like 'AL-1' (got '{al_id}').")
                return 2
            if sub == "approve":
                res = eng.approve_item(al_id)
            elif sub == "reject":
                res = eng.reject_item(al_id)
            elif sub == "undo":
                res = eng.undo_item(al_id)
            else:
                res = eng.delete_correction(al_id)
            ok = bool(res.get("ok"))
            msg = f"{sub.title()}d {res.get('item_id')}." if ok else ""
            _cli._emit(json_mode=args.json, ok=ok, command="learn", status="ok" if ok else "error", data=res, error=None if ok else str(res.get("error") or ""), human_text=msg)
            return 0 if ok else 1

        if sub:
            _cli._emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error=f"Unknown corrections action '{sub}'. Use review|show|edit|approve|reject|undo|delete.")
            return 2

        rows = eng.list_corrections(status=f_status)
        lines = [f"[{r['item_id']}] ({r['status']}) '{r['normalized_phrase']}' -> '{r['target_command']}' (hits={r['hit_count']})" for r in rows] or ["No corrections logged."]
        _cli._emit(json_mode=args.json, ok=True, command="learn", status="ok", data={"items": rows}, human_text="\n".join(lines))
        return 0

    if act == "habits":
        from .learning import parse_item_id

        if getattr(args, "scan", False):
            res = eng.scan_habits()
            rows = res["patterns"]
            human = "\n".join(
                [f"Scanned habits: +{res['created']} new, {res['updated']} updated, {res.get('outdated_flagged', 0)} outdated."]
                + [
                    f"[{r['item_id']}] ({r['status']}) [{r.get('workflow_group', 'general')}] {r['suggested_macro']} x{r['count']}: "
                    f"{' -> '.join(r['sequence'])}" + (f" [OUTDATED: {r['outdated_reason']}]" if r.get("outdated") else "")
                    for r in rows
                ]
            )
            _cli._emit(json_mode=args.json, ok=True, command="learn", status="ok", data=res, human_text=human)
            return 0

        sub = items[0].strip().lower() if items else ""
        if sub == "review":
            pending = eng.list_patterns(status="pending", limit=50)
            outdated = eng.list_patterns(outdated_only=True, limit=50)
            seen_ids = {r["item_id"] for r in pending}
            review_rows = list(pending) + [r for r in outdated if r["item_id"] not in seen_ids]
            lines = ["Habit Learning Review Queue:"]
            for r in review_rows:
                tag = f" [OUTDATED: {r['outdated_reason']}]" if r.get("outdated") else ""
                lines.append(f"  [{r['item_id']}] ({r['status']}) [{r.get('workflow_group', 'general')}] macro='{r.get('source_macro_key') or r['suggested_macro']}' (x{r['count']}){tag}")
                if r.get("description"):
                    lines.append(f"    Description: {r['description']}")
                for idx, st in enumerate(r.get("sequence") or [], 1):
                    lines.append(f"    {idx}. {st}")
                if r.get("suggested_update"):
                    lines.append("    Proposed update:")
                    for idx, st in enumerate(r["suggested_update"], 1):
                        lines.append(f"      {idx}. {st}")
            if len(lines) == 1:
                lines.append("  (No pending or outdated habit suggestions.)")
            _cli._emit(json_mode=args.json, ok=True, command="learn", status="ok", data={"items": review_rows, "pending_count": len(pending), "outdated_count": len(outdated)}, human_text="\n".join(lines))
            return 0

        if sub == "stats":
            st = eng.habit_stats()
            c = st["counts"]
            lines = [
                f"Habits: total={c['total']} pending={c['pending']} approved={c['approved']} rejected={c['rejected']} outdated={c['outdated']}"
            ]
            for h in st["habits"]:
                sr = f"{h['success_rate'] * 100:.0f}%" if h["success_rate"] is not None else "n/a"
                flag = f" [OUTDATED: {h['outdated_reason']}]" if h["outdated_reason"] else ""
                lines.append(f"  [{h['item_id']}] {h['macro_key']} ({h['workflow_group']}): seen={h['occurrences']} runs={h['exec_count']} ok={h['success_count']} fail={h['failure_count']} rate={sr}{flag}")
            if st["playbooks"]:
                lines.append("Playbooks:")
                for p in st["playbooks"]:
                    lines.append(f"  {p['playbook']}: runs={p['runs']} ok={p['successes']} fail={p['failures']}")
            _cli._emit(json_mode=args.json, ok=True, command="learn", status="ok", data=st, human_text="\n".join(lines))
            return 0

        if sub == "show":
            if len(items) < 2:
                _cli._emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error="Usage: aero learn habits show <PT-ID>")
                return 2
            det = eng.get_habit_detail(items[1])
            ok = bool(det.get("ok"))
            if not ok:
                _cli._emit(json_mode=args.json, ok=False, command="learn", status="error", data=det, error=str(det.get("error") or ""))
                return 1
            it = det["item"]
            sr = f"{it['success_rate'] * 100:.0f}%" if it.get("success_rate") is not None else "n/a"
            lines = [
                f"[{it['item_id']}] ({it['status']}) [{it.get('workflow_group', 'general')}] name='{it['suggested_macro']}' x{it['count']}",
                f"  Description : {it.get('description') or '-'}",
                f"  Macro saved : {det['macro_exists']} ({det['macro_current_value'] or '-'})",
                f"  Execution   : runs={it['exec_count']} ok={it['success_count']} fail={it['failure_count']} rate={sr}",
                "  Steps:",
            ]
            for idx, st_txt in enumerate(it.get("sequence") or [], 1):
                lines.append(f"    {idx}. {st_txt}")
            if it.get("outdated"):
                lines.append(f"  Outdated    : {it['outdated_reason']}")
                for idx, st_txt in enumerate(it.get("suggested_update") or [], 1):
                    lines.append(f"    Update {idx}. {st_txt}")
            if det["events"]:
                lines.append("  Audit history:")
                for ev in det["events"][:5]:
                    lines.append(f"    - {ev['event']} ({ev['actor']}): {ev['detail']}")
            _cli._emit(json_mode=args.json, ok=True, command="learn", status="ok", data=det, human_text="\n".join(lines))
            return 0

        if sub == "edit":
            if len(items) < 2:
                _cli._emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error="Usage: aero learn habits edit <PT-ID> [--name N] [--desc D] [--steps 's1 ; s2']")
                return 2
            raw_steps = getattr(args, "steps", None)
            step_list = [s.strip() for s in str(raw_steps).split(";") if s.strip()] if raw_steps is not None else None
            res = eng.edit_habit(items[1], name=getattr(args, "name", None), description=getattr(args, "desc", None), steps=step_list)
            ok = bool(res.get("ok"))
            msg = f"Updated {res.get('item_id')} (pending approval)." if ok else ""
            _cli._emit(json_mode=args.json, ok=ok, command="learn", status="ok" if ok else "error", data=res, error=None if ok else str(res.get("error") or ""), human_text=msg)
            return 0 if ok else 1

        if sub in {"approve", "reject", "delete"}:
            if len(items) < 2:
                _cli._emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error=f"Usage: aero learn habits {sub} <PT-ID>")
                return 2
            pid = items[1]
            itype, _row_id = parse_item_id(pid)
            if itype != "pattern":
                _cli._emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error=f"Expected a habit ID like 'PT-1' (got '{pid}').")
                return 2
            if sub == "approve":
                res = eng.approve_item(pid)
                msg = f"Approved {res.get('item_id')} (macro saved; not auto-executed)." if res.get("ok") else ""
            elif sub == "reject":
                res = eng.reject_item(pid)
                msg = f"Rejected {res.get('item_id')}." if res.get("ok") else ""
            else:
                res = eng.delete_habit(pid)
                msg = f"Deleted {res.get('item_id')}." if res.get("ok") else ""
            ok = bool(res.get("ok"))
            _cli._emit(json_mode=args.json, ok=ok, command="learn", status="ok" if ok else "error", data=res, error=None if ok else str(res.get("error") or ""), human_text=msg)
            return 0 if ok else 1

        if sub:
            _cli._emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error=f"Unknown habits action '{sub}'. Use review|show|approve|reject|stats|edit|delete.")
            return 2

        rows = eng.list_patterns(status=f_status)
        lines = [
            f"[{r['item_id']}] ({r['status']}) [{r.get('workflow_group', 'general')}] {r['suggested_macro']} x{r['count']} "
            f"(runs={r['exec_count']}, S={r['success_count']}/F={r['failure_count']}): {' -> '.join(r['sequence'])}"
            + (f" [OUTDATED: {r['outdated_reason']}]" if r.get("outdated") else "")
            for r in rows
        ] or ["No habits detected yet. Run: aero learn habits --scan"]
        _cli._emit(json_mode=args.json, ok=True, command="learn", status="ok", data={"items": rows}, human_text="\n".join(lines))
        return 0

    if act == "patterns":
        if getattr(args, "scan", False):
            res = eng.scan_habits()
            rows = res["patterns"]
            human = "\n".join([f"Scanned habits: +{res['created']} new, {res['updated']} updated."] + [f"[{r['item_id']}] ({r['status']}) x{r['count']}: {' -> '.join(r['sequence'])}" for r in rows])
            _cli._emit(json_mode=args.json, ok=True, command="learn", status="ok", data=res, human_text=human)
            return 0
        rows = eng.list_patterns(status=f_status)
        lines = [f"[{r['item_id']}] ({r['status']}) x{r['count']}: {' -> '.join(r['sequence'])} [macro={r['suggested_macro']}]" for r in rows] or ["No habit patterns detected yet."]
        _cli._emit(json_mode=args.json, ok=True, command="learn", status="ok", data={"items": rows}, human_text="\n".join(lines))
        return 0

    if act == "failures":
        from .learning import parse_item_id

        rec = getattr(args, "recover", None)
        ver_id = str(getattr(args, "verify", "") or "").strip()
        if rec is not None:
            res = eng.propose_recovery(rec[0], rec[1])
            ok = bool(res.get("ok"))
            msg = f"Proposed recovery for {res.get('item_id')} (unverified). Verify before approving." if ok else ""
            _cli._emit(json_mode=args.json, ok=ok, command="learn", status="ok" if ok else "error", data=res, error=None if ok else str(res.get("error") or ""), human_text=msg)
            return 0 if ok else 1
        if ver_id:
            res = eng.verify_recovery(ver_id)
            ok = bool(res.get("ok"))
            msg = f"Verified recovery for {res.get('item_id')}. Approve with: aero learn failures approve {res.get('item_id')}" if ok else ""
            _cli._emit(json_mode=args.json, ok=ok, command="learn", status="ok" if ok else "error", data=res, error=None if ok else str(res.get("error") or ""), human_text=msg)
            return 0 if ok else 1

        sub = items[0].strip().lower() if items else ""
        if sub == "review":
            pending = eng.list_failures(status="pending", limit=50)
            recurring = eng.list_failures(recurring_only=True, limit=50)
            seen_ids = {r["item_id"] for r in pending}
            review_rows = list(pending) + [r for r in recurring if r["item_id"] not in seen_ids]
            lines = ["Failure Learning Review Queue:"]
            for r in review_rows:
                ver = "verified" if r["recovery_verified"] else "unverified"
                gate = " [approval needed]" if r.get("requires_approval") else ""
                task_lbl = f" task={r['task_name']}" if r.get("task_name") else ""
                lines.append(
                    f"  [{r['item_id']}] ({r['status']}) {r['error_category']} x{r['occurrences']}{task_lbl} "
                    f"(grp={r.get('group_size', 1)}): {r['command']} | fix='{r['recovery_command']}' "
                    f"({ver}, S={r['success_count']}/F={r['failure_count']}, conf={r['confidence']:.2f}){gate}"
                )
            if len(lines) == 1:
                lines.append("  (No pending or recurring failures to review.)")
            _cli._emit(json_mode=args.json, ok=True, command="learn", status="ok", data={"items": review_rows, "pending_count": len(pending), "recurring_count": len(recurring)}, human_text="\n".join(lines))
            return 0

        if sub == "show":
            if len(items) < 2:
                _cli._emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error="Usage: aero learn failures show <FL-ID>")
                return 2
            det = eng.get_failure_detail(items[1])
            ok = bool(det.get("ok"))
            if not ok:
                _cli._emit(json_mode=args.json, ok=False, command="learn", status="error", data=det, error=str(det.get("error") or ""))
                return 1
            it = det["item"]
            lines = [
                f"[{it['item_id']}] ({it['status']}) {it['error_category']} x{it['occurrences']} task={it.get('task_name') or '-'} origin={it.get('origin') or '-'}",
                f"  Command   : {it['command']}",
                f"  Error     : {it['error_detail']}",
                f"  Group key : {it.get('group_key') or '-'} (similar={len(det['similar_failures'])})",
                f"  Context   : {json.dumps(it.get('context') or {}, ensure_ascii=False)}",
                f"  Top fix   : '{it['recovery_command']}' (verified={it['recovery_verified']}, S={it['success_count']}/F={it['failure_count']}, conf={it['confidence']:.2f}, approval_required={it['requires_approval']})",
                f"  Rollback  : {'available' if det['rollback_available'] else 'none (rule-only)'}",
            ]
            if it.get("solutions"):
                lines.append("  Candidate solutions:")
                for s in it["solutions"]:
                    lines.append(f"    - '{s.get('fix_command')}' [{s.get('status')}] verified={s.get('verified')} S={s.get('success_count')}/F={s.get('failure_count')} conf={float(s.get('confidence') or 0.0):.2f} origin={s.get('origin')}")
            if det["events"]:
                lines.append("  Audit history:")
                for ev in det["events"][:5]:
                    lines.append(f"    - {ev['event']} ({ev['actor']}): {ev['detail']}")
            _cli._emit(json_mode=args.json, ok=True, command="learn", status="ok", data=det, human_text="\n".join(lines))
            return 0

        if sub in {"approve", "reject", "undo"}:
            if len(items) < 2:
                _cli._emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error=f"Usage: aero learn failures {sub} <FL-ID>")
                return 2
            fid = items[1]
            itype, _row_id = parse_item_id(fid)
            if itype != "failure":
                _cli._emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error=f"Expected a failure ID like 'FL-1' (got '{fid}').")
                return 2
            if sub == "approve":
                res = eng.approve_item(fid)
            elif sub == "reject":
                res = eng.reject_item(fid)
            else:
                res = eng.undo_item(fid)
            ok = bool(res.get("ok"))
            msg = f"{sub.title()}d {res.get('item_id')} ({res.get('status')})." if ok else ""
            if ok and sub == "undo" and res.get("os_rollback_note"):
                msg += f" {res['os_rollback_note']}"
            _cli._emit(json_mode=args.json, ok=ok, command="learn", status="ok" if ok else "error", data=res, error=None if ok else str(res.get("error") or ""), human_text=msg)
            return 0 if ok else 1

        if sub:
            _cli._emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error=f"Unknown failures action '{sub}'. Use review|show|approve|reject|undo.")
            return 2

        rows = eng.list_failures(status=f_status)
        lines = [
            f"[{r['item_id']}] ({r['status']}) {r['error_category']} x{r['occurrences']} (grp={r.get('group_size', 1)}): "
            f"{r['command']} | recovery='{r['recovery_command']}' "
            f"({'verified' if r['recovery_verified'] else 'unverified'}, S={r['success_count']}/F={r['failure_count']}, conf={r['confidence']:.2f})"
            for r in rows
        ] or ["No failures recorded."]
        _cli._emit(json_mode=args.json, ok=True, command="learn", status="ok", data={"items": rows}, human_text="\n".join(lines))
        return 0

    if act == "preferences":
        from .learning import parse_item_id

        prop = getattr(args, "propose", None)
        if prop is not None:
            if len(prop) < 3:
                _cli._emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error="Usage: aero learn preferences --propose <type> <key> <value>")
                return 2
            res = eng.propose_preference(
                prop[0], prop[1], " ".join(prop[2:]),
                description=str(getattr(args, "desc", None) or ""),
                reason=str(getattr(args, "note", "") or ""),
            )
            ok = bool(res.get("ok"))
            msg = f"Proposed preference {res.get('item_id')} (pending)." if ok else ""
            _cli._emit(json_mode=args.json, ok=ok, command="learn", status="ok" if ok else "blocked", data=res, error=None if ok else str(res.get("error") or ""), human_text=msg)
            return 0 if ok else 1

        sub = items[0].strip().lower() if items else ""
        if sub == "review":
            pending = eng.list_preferences(status="pending", limit=50)
            lines = ["Preference Review Queue:"]
            for r in pending:
                lines.append(f"  [{r['item_id']}] {r['pref_type']}.{r['pref_key']} = {r['pref_value']}" + (f" ({r['description']})" if r.get("description") else ""))
            if len(lines) == 1:
                lines.append("  (No pending preferences.)")
            _cli._emit(json_mode=args.json, ok=True, command="learn", status="ok", data={"items": pending}, human_text="\n".join(lines))
            return 0

        if sub == "show":
            if len(items) < 2:
                _cli._emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error="Usage: aero learn preferences show <PR-ID>")
                return 2
            det = eng.get_preference_detail(items[1])
            ok = bool(det.get("ok"))
            if not ok:
                _cli._emit(json_mode=args.json, ok=False, command="learn", status="error", data=det, error=str(det.get("error") or ""))
                return 1
            it = det["item"]
            lines = [
                f"[{it['item_id']}] ({it['status']}) {it['pref_type']}.{it['pref_key']} = {it['pref_value']}",
                f"  Description : {it.get('description') or '-'}",
                f"  Reason      : {it.get('reason') or '-'}",
                f"  Hits        : {it.get('hit_count', 0)} | Rollback: {'available' if det['rollback_available'] else 'none'}",
            ]
            if det["events"]:
                lines.append("  Audit history:")
                for ev in det["events"][:5]:
                    lines.append(f"    - {ev['event']} ({ev['actor']}): {ev['detail']}")
            _cli._emit(json_mode=args.json, ok=True, command="learn", status="ok", data=det, human_text="\n".join(lines))
            return 0

        if sub == "edit":
            if len(items) < 2:
                _cli._emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error="Usage: aero learn preferences edit <PR-ID> [--value V] [--desc D]")
                return 2
            res = eng.edit_preference(items[1], value=getattr(args, "value", None), description=getattr(args, "desc", None))
            ok = bool(res.get("ok"))
            msg = f"Updated {res.get('item_id')} (pending approval)." if ok else ""
            _cli._emit(json_mode=args.json, ok=ok, command="learn", status="ok" if ok else "error", data=res, error=None if ok else str(res.get("error") or ""), human_text=msg)
            return 0 if ok else 1

        if sub in {"approve", "reject", "undo", "delete"}:
            if len(items) < 2:
                _cli._emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error=f"Usage: aero learn preferences {sub} <PR-ID>")
                return 2
            pr_id = items[1]
            itype, _row_id = parse_item_id(pr_id)
            if itype != "preference":
                _cli._emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error=f"Expected a preference ID like 'PR-1' (got '{pr_id}').")
                return 2
            if sub == "approve":
                res = eng.approve_item(pr_id)
            elif sub == "reject":
                res = eng.reject_item(pr_id)
            elif sub == "undo":
                res = eng.undo_item(pr_id)
            else:
                res = eng.delete_preference(pr_id)
            ok = bool(res.get("ok"))
            msg = f"{sub.title()}d {res.get('item_id')}." if ok else ""
            _cli._emit(json_mode=args.json, ok=ok, command="learn", status="ok" if ok else "error", data=res, error=None if ok else str(res.get("error") or ""), human_text=msg)
            return 0 if ok else 1

        if sub:
            _cli._emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error=f"Unknown preferences action '{sub}'. Use review|show|edit|approve|reject|undo|delete.")
            return 2

        rows = eng.list_preferences(status=f_status)
        lines = [f"[{r['item_id']}] ({r['status']}) {r['pref_type']}.{r['pref_key']} = {r['pref_value']} (hits={r.get('hit_count', 0)})" for r in rows] or ["No preferences recorded."]
        _cli._emit(json_mode=args.json, ok=True, command="learn", status="ok", data={"items": rows}, human_text="\n".join(lines))
        return 0

    if act == "feedback":
        from .learning import parse_item_id

        rate = int(getattr(args, "rate", 0) or 0)
        task_txt = str(getattr(args, "task", "") or "").strip()
        if rate in {-1, 1} and task_txt:
            res = eng.record_feedback(
                rate, task_txt,
                note=str(getattr(args, "note", "") or ""),
                category=str(getattr(args, "category", "general") or "general"),
                item_ref=str(getattr(args, "ref", "") or ""),
            )
            ok = bool(res.get("ok"))
            warn = f" {res['review_warning']}" if res.get("review_warning") else ""
            msg = (f"Recorded feedback {res.get('item_id')} ({rate:+d}, pending).{warn}") if ok else ""
            _cli._emit(json_mode=args.json, ok=ok, command="learn", status="ok" if ok else "blocked", data=res, error=None if ok else str(res.get("error") or ""), human_text=msg)
            return 0 if ok else 1

        sub = items[0].strip().lower() if items else ""
        if sub == "review":
            pending = eng.list_feedback(status="pending", limit=50)
            st = eng.feedback_stats()
            lines = ["Feedback Review Queue:"]
            for r in pending:
                ref_tag = f" ref={r['item_ref']}" if r.get("item_ref") else ""
                lines.append(f"  [{r['item_id']}] ({r['rating']:+d}) [{r.get('category', 'general')}]{ref_tag} {r['task_text']} {r['note']}".strip())
            if st["recurring_disliked"]:
                lines.append("Recurring disliked tasks:")
                for item in st["recurring_disliked"]:
                    lines.append(f"  - {item['task']} ({item['negative_count']} negative)")
            if len(lines) == 1:
                lines.append("  (No pending feedback.)")
            _cli._emit(json_mode=args.json, ok=True, command="learn", status="ok", data={"items": pending, "stats": st}, human_text="\n".join(lines))
            return 0

        if sub == "stats":
            st = eng.feedback_stats()
            t = st["totals"]
            lines = [f"Feedback: total={t['total']} (+{t['positive']} / -{t['negative']}) pending={t['pending']} approved={t['approved']} rejected={t['rejected']}"]
            if st["by_category"]:
                lines.append("Categories: " + ", ".join(f"{k}={v}" for k, v in sorted(st["by_category"].items())))
            if st["flagged_refs"]:
                lines.append("Flagged refs: " + ", ".join(f"{x['item_ref']}({x['negative_count']}-)" for x in st["flagged_refs"]))
            _cli._emit(json_mode=args.json, ok=True, command="learn", status="ok", data=st, human_text="\n".join(lines))
            return 0

        if sub == "show":
            if len(items) < 2:
                _cli._emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error="Usage: aero learn feedback show <FB-ID>")
                return 2
            det = eng.get_feedback_detail(items[1])
            ok = bool(det.get("ok"))
            if not ok:
                _cli._emit(json_mode=args.json, ok=False, command="learn", status="error", data=det, error=str(det.get("error") or ""))
                return 1
            it = det["item"]
            lines = [
                f"[{it['item_id']}] ({it['status']}) {it['rating']:+d} [{it.get('category', 'general')}] {it['task_text']}",
                f"  Note        : {it.get('note') or '-'}",
                f"  Item ref    : {it.get('item_ref') or '-'}",
                f"  Rollback    : {'available' if det['rollback_available'] else 'none'}",
            ]
            if det["events"]:
                lines.append("  Audit history:")
                for ev in det["events"][:5]:
                    lines.append(f"    - {ev['event']} ({ev['actor']}): {ev['detail']}")
            _cli._emit(json_mode=args.json, ok=True, command="learn", status="ok", data=det, human_text="\n".join(lines))
            return 0

        if sub in {"approve", "reject", "undo"}:
            if len(items) < 2:
                _cli._emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error=f"Usage: aero learn feedback {sub} <FB-ID>")
                return 2
            fb_id = items[1]
            itype, _row_id = parse_item_id(fb_id)
            if itype != "feedback":
                _cli._emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error=f"Expected a feedback ID like 'FB-1' (got '{fb_id}').")
                return 2
            if sub == "approve":
                res = eng.approve_item(fb_id)
            elif sub == "reject":
                res = eng.reject_item(fb_id)
            else:
                res = eng.undo_item(fb_id)
            ok = bool(res.get("ok"))
            msg = f"{sub.title()}d {res.get('item_id')} ({res.get('status')})." if ok else ""
            _cli._emit(json_mode=args.json, ok=ok, command="learn", status="ok" if ok else "error", data=res, error=None if ok else str(res.get("error") or ""), human_text=msg)
            return 0 if ok else 1

        if sub:
            _cli._emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error=f"Unknown feedback action '{sub}'. Use review|show|approve|reject|undo|stats.")
            return 2

        rows = eng.list_feedback(status=f_status)
        lines = [f"[{r['item_id']}] ({r['status']}) {r['rating']:+d} [{r.get('category', 'general')}]: {r['task_text']} {r['note']}".strip() for r in rows] or ["No feedback recorded."]
        _cli._emit(json_mode=args.json, ok=True, command="learn", status="ok", data={"items": rows}, human_text="\n".join(lines))
        return 0

    if act in {"approve", "reject", "undo"}:
        if not items:
            _cli._emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error=f"Usage: aero learn {act} <ID>")
            return 2
        tid = items[0]
        if act == "approve":
            res = eng.approve_item(tid)
        elif act == "reject":
            res = eng.reject_item(tid)
        else:
            res = eng.undo_item(tid)
        ok = bool(res.get("ok"))
        msg = f"{act.title()}d {res.get('item_id')} ({res.get('status')})." if ok else ""
        _cli._emit(json_mode=args.json, ok=ok, command="learn", status="ok" if ok else "error", data=res, error=None if ok else str(res.get("error") or ""), human_text=msg)
        return 0 if ok else 1

    if act == "export":
        res = eng.export_learning(out_path=str(getattr(args, "out", "") or "") or None)
        ok = bool(res.get("ok"))
        msg = f"Exported learning snapshot to {res.get('path')}" if (ok and res.get("path")) else (json.dumps(res.get("data", {}), indent=2, ensure_ascii=False) if ok else "")
        _cli._emit(json_mode=args.json, ok=ok, command="learn", status="ok" if ok else "error", data=res, error=None if ok else str(res.get("error") or ""), human_text=msg)
        return 0 if ok else 1

    _cli._emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error=f"Unknown learn action: {act}")
    return 2
