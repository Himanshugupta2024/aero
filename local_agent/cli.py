"""Minimal, zero-bloat global Windows terminal CLI (`aero`) for Aero local agent."""

from __future__ import annotations

import argparse
import asyncio
import getpass
import json
import os
import re
import shlex
import sys
import urllib.request
from collections import deque
from pathlib import Path
from typing import Any, Callable

# Allow direct execution (`python cli.py` from any caller CWD via aero.cmd).
if __package__ in (None, ""):
    _pkg_root = str(Path(__file__).resolve().parent.parent)
    if _pkg_root not in sys.path:
        sys.path.insert(0, _pkg_root)
    __package__ = "local_agent"

from .app_index import ContactStore
from .brain import DEFAULT_HOME_DIR, VALID_MODES, AeroBrain, remove_env_key, save_env_key, scrub_secrets
from .memory import MemoryStore
from .mic_config import (
    list_input_devices,
    load_preferred_mic,
    resolve_input_device,
    save_preferred_mic,
)
from .models import ExecutionResult, Intent
from .overlay import OverlayUI
from .router import IntentRouter
from .runner import (
    DEFAULT_UTTERANCE_LOG,
    _run_mic_check,
    _run_voice,
    acquire_voice_mutex,
    ensure_local_servers,
    log_utterance,
    release_voice_mutex,
    startup_shortcut_path,
)
from .scheduler import ScheduleManager
from .screen_find import get_foreground_title
from .speaker import Speaker

_WHISPER_PROBE_URL = "http://127.0.0.1:8178/"
_OLLAMA_PROBE_URL = "http://127.0.0.1:11434/api/tags"
_REPL_HELP = (
    "Slash commands:\n"
    "  /help                        Show this help\n"
    "  /voice                       Start continuous mic mode\n"
    "  /standby                     Start wake-word Standby mode\n"
    "  /mic [check|list|select|use <s>|reset]  Manage microphone input\n"
    "  /brain [status|use|key|remove-key|list-providers|add-provider|remove-provider]  AI brains & keys\n"
    "  /keys                        Guided API key setup (Gemini, Groq, OpenRouter, OpenAI)\n"
    "  /mcp [list|tools|test|call|config|add|remove|serve]  Manage MCP servers\n"
    "  /files [sort|mkdir|move|rename|copy|trash|undo]  Organize local files safely\n"
    "  /office [pptx|docx|xlsx|pdf-read|pdf-merge]  Create Office docs or read/merge PDFs\n"
    "  /learn [status|review|corrections|patterns|failures [review|show|approve|reject|undo]|preferences|feedback|approve|reject|undo|export]\n"
    "  /email <to> <topic|body> [--subject S] [--gmail]  Draft email (manual send)\n"
    "  /jobs <role> [--location L] [--platform P]  Search jobs & save shortlist\n"
    "  /memory [list|add|macro|recall|forget|history]  Manage local memory\n"
    "  /playbook [list|show|run|seed]  Run declarative multi-step playbooks\n"
    "  /inbox [list|approve|deny]   Review queued Approval Inbox items\n"
    "  /briefing                    Show concise read-only morning briefing\n"
    "  /web [status|launch|read|elements|click|fill|open]  Dedicated-profile Chrome CDP\n"
    "  /dev [status|explain]        Read-only git status and error explainer\n"
    "  /contacts [list|add|alias|resolve]  Manage WhatsApp contacts\n"
    "  /goal <task>                 Run closed-loop multi-step goal\n"
    "  /plan <goal> [--project P]   Create & run structured DAG plan (queues sensitive steps)\n"
    "  /news [query] [--lang hi]    Fetch Google News RSS headlines (--summarize for AI)\n"
    "  /research <topic> [--save]   Cited multi-source Markdown report\n"
    "  /yt <url_or_id>              Summarize YouTube video transcript\n"
    "  /clips [list|search|save|capture|delete|clear]  Clipboard history\n"
    "  /project [list|show|save|delete]  Persistent project checkpoints\n"
    "  /search <query>              Search memory and local files\n"
    "  /audit [--limit N]           Inspect secret-scrubbed action audit log\n"
    "  /resources [--unload]        Show RAM/VRAM headroom or unload Ollama\n"
    "  /dry <task>                  Preview deterministic plan without executing\n"
    "  /history [n]                 Show recent command episodes\n"
    "  /clear                       Clear terminal screen\n"
    "  /exit                        Quit REPL (bare 'exit'/'quit' also work)\n"
    "Any other text runs as a natural-language Aero command."
)


def _configure_utf8() -> None:
    """Keep Hindi/Devanagari safe in Windows CMD (cp437) and PowerShell."""
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        fn = getattr(stream, "reconfigure", None)
        if callable(fn):
            try:
                fn(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _use_color() -> bool:
    return bool(getattr(sys.stdout, "isatty", lambda: False)() and not os.environ.get("NO_COLOR"))


def _paint(text: str, code: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _use_color() else text


def _probe_http(url: str, timeout: float = 0.8) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return int(getattr(resp, "status", 200)) < 400
    except Exception:
        return False


def _intent_dict(it: Intent) -> dict[str, Any]:
    safe_args = {
        k: ("***" if k.lower() in {"key", "api_key", "token", "secret", "password", "authorization", "header"} else v)
        for k, v in it.args.items()
    }
    return {"kind": it.kind, "target": it.target, "args": safe_args, "confirm": bool(it.confirm)}


def _result_dict(res: ExecutionResult) -> dict[str, Any]:
    return {
        "ok": bool(res.ok),
        "message": res.message,
        "verified": bool(res.verified),
        "action_taken": res.action_taken,
    }


def _emit(
    *,
    json_mode: bool,
    ok: bool,
    command: str,
    status: str,
    data: Any = None,
    intents: list[Intent] | None = None,
    results: list[ExecutionResult] | None = None,
    error: str | None = None,
    human_text: str | None = None,
) -> None:
    if json_mode:
        payload = {
            "ok": bool(ok),
            "command": command,
            "status": status,
            "data": data,
            "intents": [_intent_dict(i) for i in (intents or [])],
            "results": [_result_dict(r) for r in (results or [])],
            "error": error,
        }
        print(json.dumps(payload, ensure_ascii=False), file=sys.stdout, flush=True)
        return
    if human_text is not None:
        if human_text:
            print(human_text, file=sys.stdout, flush=True)
    elif error and not ok:
        print(error, file=sys.stderr, flush=True)


def make_confirm_fn(
    *,
    auto_confirm: bool,
    json_mode: bool,
    stdin: Any = None,
    stderr: Any = None,
) -> Callable[[Intent], bool]:
    """Build confirmation callback that prompts ONLY on stderr and fails closed non-interactively."""
    in_stream = sys.stdin if stdin is None else stdin
    err_stream = sys.stderr if stderr is None else stderr

    def _confirm(intent: Intent) -> bool:
        if auto_confirm:
            return True
        if json_mode or not getattr(in_stream, "isatty", lambda: False)():
            print(
                f"[confirm] Refused non-interactive action '{intent.raw_text or intent.describe()}'. Pass --yes to approve.",
                file=err_stream,
                flush=True,
            )
            return False
        print(f"[confirm] Run '{intent.raw_text or intent.describe()}'? [y/N]: ", end="", file=err_stream, flush=True)
        try:
            ans = in_stream.readline().strip().lower()
        except (EOFError, KeyboardInterrupt):
            print(file=err_stream)
            return False
        return ans in {"y", "yes", "haan", "ha"}

    return _confirm


def _read_text_input(parts: list[str], *, use_stdin: bool) -> str:
    if use_stdin or parts == ["-"]:
        return sys.stdin.read().strip()
    return " ".join(parts).strip()


def _make_brain(args: argparse.Namespace) -> AeroBrain:
    return AeroBrain(
        mode=getattr(args, "brain", None) or None,
        model_override=getattr(args, "model", None) or None,
    )


def _active_model(brain: AeroBrain, explicit: str | None) -> str:
    if explicit and explicit.strip():
        return explicit.strip()
    return brain.load_config().get("ollama_model", "qwen3.5:2b")


def _common_flags(*, suppress_defaults: bool) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(add_help=False)
    d_bool: Any = argparse.SUPPRESS if suppress_defaults else False
    d_opt: Any = argparse.SUPPRESS if suppress_defaults else None
    p.add_argument("--dry-run", action="store_true", default=d_bool, help="Preview plan without executing")
    p.add_argument("--yes", action="store_true", default=d_bool, help="Auto-approve confirm=True actions (not WhatsApp sends)")
    p.add_argument("--json", action="store_true", default=d_bool, help="Emit single JSON object on stdout")
    p.add_argument("--no-overlay", action="store_true", default=d_bool, help="Disable floating overlay")
    p.add_argument("--no-speak", action="store_true", default=d_bool, help="Disable spoken replies")
    p.add_argument("--no-llm", action="store_true", default=d_bool, help="Use deterministic router only")
    p.add_argument("--brain", choices=VALID_MODES, default=d_opt, help="Ephemeral brain mode override")
    p.add_argument("--model", default=d_opt, help="Ephemeral model override for active provider")
    p.add_argument("--stdin", action="store_true", default=d_bool, help="Read prompt/command text from stdin")
    return p


def build_parser() -> argparse.ArgumentParser:
    common = _common_flags(suppress_defaults=True)
    root = argparse.ArgumentParser(
        prog="aero",
        description="Aero local Windows AI & voice CLI agent",
        parents=[_common_flags(suppress_defaults=False)],
    )
    subs = root.add_subparsers(dest="command")

    p_ask = subs.add_parser("ask", help="Ask Aero AI a question (no OS actions)", parents=[common])
    p_ask.add_argument("prompt", nargs="*", help="Question text (or use --stdin / '-')")

    p_run = subs.add_parser("run", help="Route and execute a Windows command", parents=[common])
    p_run.add_argument("text", nargs="*", help="Command text (or use --stdin / '-')")

    p_goal = subs.add_parser("goal", help="Run a multi-step goal task", parents=[common])
    p_goal.add_argument("--max-turns", type=int, default=12, help="Turn budget (clamped to 3..15)")
    p_goal.add_argument("task", nargs="*", help="Goal description (or use --stdin / '-')")

    p_voice = subs.add_parser("voice", help="Run continuous active voice mode", parents=[common])
    p_voice.add_argument("--no-ptt", action="store_true", help="Disable Ctrl+Alt+Space global hotkey")
    p_voice.add_argument("--double-space", action="store_true", help="Enable opt-in Double-Space toggle")

    p_standby = subs.add_parser("standby", help="Run wake-word Standby mode", parents=[common])
    p_standby.add_argument("--startup", action="store_true", help="Exit 0 quietly if already running")
    p_standby.add_argument("--repl-fallback", action="store_true", help="Open REPL if Standby already running")
    p_standby.add_argument("--no-ptt", action="store_true", help="Disable Ctrl+Alt+Space global hotkey")
    p_standby.add_argument("--double-space", action="store_true", help="Enable opt-in Double-Space toggle")

    p_mic = subs.add_parser("mic", help="Inspect or select microphone input", parents=[common])
    p_mic.add_argument("action", nargs="?", default="check", choices=("check", "list", "select", "use", "reset"))
    p_mic.add_argument("spec", nargs="*", help="Device index or name alias for 'use'")

    p_mem = subs.add_parser("memory", help="Manage persistent local SQLite memory", parents=[common])
    p_mem.add_argument("action", nargs="?", default="list", choices=("list", "add", "macro", "recall", "forget", "history"))
    p_mem.add_argument("items", nargs="*", help="Arguments for memory action")

    p_con = subs.add_parser("contacts", help="Manage saved WhatsApp contacts", parents=[common])
    p_con.add_argument("action", nargs="?", default="list", choices=("list", "add", "alias", "resolve"))
    p_con.add_argument("items", nargs="*", help="Arguments for contacts action")

    p_brain = subs.add_parser("brain", help="Inspect or configure AI providers", parents=[common])
    p_brain.add_argument(
        "action",
        nargs="?",
        default="status",
        choices=("status", "use", "key", "remove-key", "list-providers", "add-provider", "remove-provider"),
    )
    p_brain.add_argument("items", nargs="*", help="Mode, provider name, or [key]")
    p_brain.add_argument("--base-url", default="", help="OpenAI-compatible base URL for add-provider")
    p_brain.add_argument("--vision", action="store_true", help="Mark custom provider as multimodal (supports images)")
    p_brain.add_argument("--env-var", default="", help="Custom .env variable name for add-provider")
    p_brain.add_argument("--delete-key", action="store_true", help="Also remove .env key on remove-provider")

    p_sch = subs.add_parser("schedule", help="Manage daily Aero scheduled tasks", parents=[common])
    p_sch.add_argument("action", nargs="?", default="list", choices=("list", "daily", "delete"))
    p_sch.add_argument("items", nargs="*", help="Time & command for 'daily', or name/all for 'delete'")

    p_files = subs.add_parser("files", help="Safely organize user files/folders (Recycle Bin + undo)", parents=[common])
    p_files.add_argument("action", nargs="?", default="sort", choices=("sort", "mkdir", "move", "rename", "copy", "trash", "undo"))
    p_files.add_argument("items", nargs="*", help="Arguments for file action")
    p_files.add_argument("--folder", default="", help="Base folder (downloads|desktop|documents|path)")

    p_office = subs.add_parser("office", help="Create/read/merge Office & PDF docs (PPTX/DOCX/XLSX/PDF/CSV)", parents=[common])
    p_office.add_argument("action", nargs="?", default="pptx", choices=("pptx", "docx", "xlsx", "pdf-read", "pdf-merge", "to-xlsx", "summary", "read", "summarize"))
    p_office.add_argument("items", nargs="*", help="Title or input/PDF path(s)")
    p_office.add_argument("--out", default="", help="Optional output filename or path")
    p_office.add_argument("--no-summary", action="store_true", help="Omit Total formula row in to-xlsx")
    p_office.add_argument("--lang", choices=("en", "hi", "hinglish"), default="en")

    p_learn = subs.add_parser("learn", help="Safe approval-gated self-learning engine", parents=[common])
    p_learn.add_argument(
        "action",
        nargs="?",
        default="status",
        choices=("status", "review", "corrections", "patterns", "failures", "preferences", "feedback", "approve", "reject", "undo", "export"),
    )
    p_learn.add_argument("items", nargs="*", help="Item ID (AL-1/PT-1/FL-1/PR-1/FB-1) or arguments")
    p_learn.add_argument("--propose", nargs="+", default=None, help="Propose correction (<heard> <target>) or preference (<type> <key> <value>)")
    p_learn.add_argument("--recover", nargs=2, default=None, metavar=("FL_ID", "CMD"), help="Propose recovery command for a failure ID")
    p_learn.add_argument("--verify", default="", metavar="FL_ID", help="Mark a proposed failure recovery as verified")
    p_learn.add_argument("--scan", action="store_true", help="Scan episodes for repeated 3+ habit sequences")
    p_learn.add_argument("--status", dest="filter_status", default="", choices=("", "pending", "approved", "rejected", "rolled_back"))
    p_learn.add_argument("--rate", type=int, choices=(-1, 1), default=0, help="Explicit feedback rating (+1 or -1)")
    p_learn.add_argument("--task", default="", help="Task text for feedback")
    p_learn.add_argument("--note", default="", help="Optional note for feedback")
    p_learn.add_argument("--out", default="", help="Output JSON path for export")

    p_email = subs.add_parser("email", help="Draft an email via mailto: or Gmail compose (never auto-sends)", parents=[common])
    p_email.add_argument("to", help="Recipient email or saved contact name")
    p_email.add_argument("body", nargs="*", help="Topic or email body text")
    p_email.add_argument("--subject", default="", help="Explicit email subject")
    p_email.add_argument("--gmail", action="store_true", help="Open Gmail web compose draft instead of mailto:")

    p_jobs = subs.add_parser("jobs", help="Search jobs (LinkedIn/Naukri/Indeed) and save shortlist (manual apply)", parents=[common])
    p_jobs.add_argument("role", nargs="+", help="Job role/keywords (e.g. Python developer)")
    p_jobs.add_argument("--location", default="India", help="Location (default: India)")
    p_jobs.add_argument("--platform", default="", help="Comma-separated: linkedin,naukri,indeed")
    p_jobs.add_argument("--no-open", action="store_true", help="Do not open browser tabs")
    p_jobs.add_argument("--no-save", action="store_true", help="Do not save Markdown shortlist report")

    p_mcp = subs.add_parser("mcp", help="Manage local MCP server and external MCP clients", parents=[common])
    mcp_subs = p_mcp.add_subparsers(dest="mcp_action")
    mcp_subs.add_parser("list", help="List configured MCP servers", parents=[common])
    p_m_add = mcp_subs.add_parser("add", help="Register an external stdio MCP server", parents=[common])
    p_m_add.add_argument("name", help="Server name")
    p_m_add.add_argument("--env", action="append", default=[], help="Env mapping KEY=${VAR}")
    p_m_add.add_argument("--cwd", default="", help="Working directory")
    p_m_add.add_argument("--root", action="append", default=[], help="Allowed filesystem root")
    p_m_add.add_argument("--policy", choices=("mutating", "always", "readonly"), default="mutating")
    p_m_add.add_argument("--disabled", action="store_true", help="Add server disabled")
    p_m_add.add_argument("cmd_args", nargs="*", help="Command after '--'")
    p_m_rm = mcp_subs.add_parser("remove", help="Remove an MCP server", parents=[common])
    p_m_rm.add_argument("name")
    p_m_test = mcp_subs.add_parser("test", help="Probe MCP server and refresh tool cache", parents=[common])
    p_m_test.add_argument("name")
    p_m_test.add_argument("--timeout", type=float, default=15.0)
    p_m_tools = mcp_subs.add_parser("tools", help="List cached or refreshed MCP tools", parents=[common])
    p_m_tools.add_argument("name", nargs="?")
    p_m_tools.add_argument("--refresh", action="store_true")
    p_m_tools.add_argument("--timeout", type=float, default=15.0)
    p_m_call = mcp_subs.add_parser("call", help="Call an external MCP tool", parents=[common])
    p_m_call.add_argument("server")
    p_m_call.add_argument("tool")
    p_m_call.add_argument("json_args", nargs="?", default="{}")
    p_m_call.add_argument("--timeout", type=float, default=30.0)
    p_m_cfg = mcp_subs.add_parser("config", help="Print sanitized MCP config or aero-local snippet", parents=[common])
    p_m_cfg.add_argument("--client", choices=("aero", "aero-local"), default="aero")
    mcp_subs.add_parser("serve", help="Run aero-local stdio MCP server", parents=[common])
    p_m_health = mcp_subs.add_parser("health", help="Check MCP server health (read-only unless --live)", parents=[common])
    p_m_health.add_argument("--live", action="store_true", help="Probe enabled servers with bounded timeout")
    p_m_health.add_argument("--timeout", type=float, default=5.0)

    p_res = subs.add_parser("resources", help="Show host RAM/VRAM headroom or unload Ollama", parents=[common])
    p_res.add_argument("--unload", action="store_true", help="Unload active Ollama model (keep_alive=0)")

    p_aud = subs.add_parser("audit", help="Inspect secret-scrubbed action audit log", parents=[common])
    p_aud.add_argument("--limit", type=int, default=30)
    p_aud.add_argument("--action", default="", help="Filter by action name")
    p_aud.add_argument("--permission", choices=("readonly", "reversible", "sensitive"), default=None)

    p_proj = subs.add_parser("project", help="Manage persistent project checkpoints", parents=[common])
    p_proj.add_argument("action", nargs="?", default="list", choices=("list", "show", "save", "delete"))
    p_proj.add_argument("name", nargs="?", default="", help="Project name for show/save/delete")
    p_proj.add_argument("--path", default="")
    p_proj.add_argument("--summary", default="")
    p_proj.add_argument("--last-task", default="")
    p_proj.add_argument("--next-step", default="")
    p_proj.add_argument("--decision", action="append", default=None)
    p_proj.add_argument("--failure", action="append", default=None)

    p_srch = subs.add_parser("search", help="Search local memory and bounded user files", parents=[common])
    p_srch.add_argument("query", nargs="*", help="Search query text (or use --stdin / '-')")
    p_srch.add_argument("--limit", type=int, default=15)

    p_plan = subs.add_parser("plan", help="Create and run a structured DAG task plan", parents=[common])
    p_plan.add_argument("goal", nargs="*", help="Goal description (or use --stdin / '-')")
    p_plan.add_argument("--project", default="", help="Optional project name for checkpointing")

    p_news = subs.add_parser("news", help="Fetch Google News RSS headlines (optional AI summary)", parents=[common])
    p_news.add_argument("query", nargs="*", help="Optional search topic (or use --stdin / '-')")
    p_news.add_argument("--lang", choices=("en", "hi"), default="en")
    p_news.add_argument("--limit", type=int, default=8)
    p_news.add_argument("--summarize", action="store_true", help="Summarize fenced headlines with AI")

    p_resch = subs.add_parser("research", help="Run cited multi-source research report", parents=[common])
    p_resch.add_argument("topic", nargs="*", help="Research topic (or use --stdin / '-')")
    p_resch.add_argument("--lang", choices=("en", "hi", "hinglish"), default="en")
    p_resch.add_argument("--save", action="store_true", help="Save Markdown report to ~/Documents/AeroReports")

    p_yt = subs.add_parser("yt", help="Summarize a YouTube video transcript via MCP", parents=[common])
    p_yt.add_argument("url_or_id", nargs="?", default="", help="YouTube URL or 11-char video ID")
    p_yt.add_argument("--lang", choices=("en", "hi", "hinglish"), default="en")

    p_clips = subs.add_parser("clips", help="Manage secret-safe searchable clipboard history", parents=[common])
    p_clips.add_argument("action", nargs="?", default="list", choices=("list", "search", "save", "capture", "delete", "clear"))
    p_clips.add_argument("items", nargs="*", help="Query, text, or clip ID")
    p_clips.add_argument("--limit", type=int, default=20)

    p_pb = subs.add_parser("playbook", help="List, seed, inspect, or run declarative playbooks", parents=[common])
    p_pb.add_argument("action", nargs="?", default="list", choices=("list", "show", "run", "seed"))
    p_pb.add_argument("name", nargs="?", default="", help="Playbook name for show/run")
    p_pb.add_argument("--var", action="append", default=[], help="Variable substitution key=value")

    p_in = subs.add_parser("inbox", help="Review queued Approval Inbox items", parents=[common])
    p_in.add_argument("action", nargs="?", default="list", choices=("list", "approve", "deny"))
    p_in.add_argument("approval_id", nargs="?", default="", help="Approval ID for approve/deny")
    p_in.add_argument("--all", action="store_true", help="Include approved/denied/expired items")

    p_br = subs.add_parser("briefing", help="Generate concise read-only morning briefing", parents=[common])
    p_br.add_argument("--lang", choices=("en", "hinglish", "hi"), default="hinglish")
    p_br.add_argument("--no-save", action="store_true", help="Do not write markdown card to ~/.aero/briefings/")
    p_br.add_argument("--speak", action="store_true", help="Speak the briefing summary via TTS")

    p_web = subs.add_parser("web", help="Dedicated-profile Chrome CDP actions (UIA/OCR fallback when closed)", parents=[common])
    p_web.add_argument("action", nargs="?", default="status", choices=("status", "launch", "read", "elements", "click", "fill", "open"))
    p_web.add_argument("items", nargs="*", help="Target element ID / URL / text")
    p_web.add_argument("--port", type=int, default=9222)
    p_web.add_argument("--url-hint", default="")

    p_dev = subs.add_parser("dev", help="Read-only git status and error-explanation copilot", parents=[common])
    p_dev.add_argument("action", nargs="?", default="status", choices=("status", "explain"))
    p_dev.add_argument("items", nargs="*", help="Repo path or error text (or use --stdin)")
    p_dev.add_argument("--repo", default="", help="Optional repo path for git context")
    p_dev.add_argument("--lang", choices=("en", "hinglish", "hi"), default="hinglish")

    subs.add_parser("tray", help="Launch zero-bloat Win32 System Tray host", parents=[common])

    subs.add_parser("doctor", help="Run read-only local health checks", parents=[common])
    subs.add_parser("status", help="Show compact Aero status snapshot", parents=[common])

    p_logs = subs.add_parser("logs", help="Tail recent scrubbed logs", parents=[common])
    p_logs.add_argument("--source", choices=("utterances", "whisper", "ollama", "runs"), default="utterances")
    p_logs.add_argument("-n", "--lines", type=int, default=20)
    return root


def _cmd_ask(args: argparse.Namespace) -> int:
    prompt = _read_text_input(args.prompt, use_stdin=args.stdin)
    if not prompt:
        _emit(json_mode=args.json, ok=False, command="ask", status="usage_error", error="Missing prompt text.")
        return 2
    brain = _make_brain(args)
    rep = brain.ask_text(prompt)
    if not rep.ok:
        err = scrub_secrets(rep.error or "AI backend unreachable.", brain._active_secrets())
        _emit(json_mode=args.json, ok=False, command="ask", status="backend_offline", error=err)
        return 3
    data = {"reply": rep.text, "provider": rep.provider, "model": rep.model}
    _emit(json_mode=args.json, ok=True, command="ask", status="ok", data=data, human_text=rep.text)
    return 0


async def _execute_intents_cli(
    text: str,
    intents: list[Intent],
    *,
    router: IntentRouter,
    command_name: str,
    dry_run: bool,
    json_mode: bool,
    use_overlay: bool,
    auto_confirm: bool,
    overlay: OverlayUI | None = None,
    scheduler: ScheduleManager | None = None,
    interactive: bool = False,
    utterance_log: Path | None = None,
) -> int:
    src = "dry" if dry_run else ("repl" if interactive else "cli")
    if not intents:
        err = f"[Not understood] '{text}'"
        log_utterance(
            text, source=src, intents=[], ok=False, status="not_understood",
            reply_lang=router.last_reply_lang, app=get_foreground_title(),
            path=utterance_log, brain=router.brain,
        )
        _emit(json_mode=json_mode, ok=False, command=command_name, status="not_understood", error=err)
        return 1

    if dry_run:
        log_utterance(
            text, source="dry", intents=intents, ok=True, status="dry_run",
            reply_lang=router.last_reply_lang, app=get_foreground_title(),
            path=utterance_log, brain=router.brain,
        )
        human = "\n".join(
            [f"Dry-run plan for {text!r}:"]
            + [f"  [{i}] {it.describe()}" + (" (confirm required)" if it.confirm else "") for i, it in enumerate(intents, 1)]
        )
        _emit(json_mode=json_mode, ok=True, command=command_name, status="dry_run", intents=intents, human_text=human)
        return 0

    from aero_core.act.interrupt import UserInputMonitor
    from aero_core.safety.killswitch import KillSwitch
    from .executor import WindowsExecutor

    ks = KillSwitch()
    own_overlay = overlay is None
    overlay_obj = overlay if overlay is not None else OverlayUI(enabled=use_overlay and not json_mode).start()
    own_sched = scheduler is None
    sched_obj = scheduler if scheduler is not None else ScheduleManager()
    monitor = UserInputMonitor(ks).start()
    confirm_fn = make_confirm_fn(auto_confirm=auto_confirm, json_mode=json_mode)
    try:
        executor = WindowsExecutor(
            overlay=overlay_obj,
            killswitch=ks,
            scheduler=sched_obj,
            brain=router.brain,
            memory=router.memory,
            confirm_fn=confirm_fn,
            auto_confirm=auto_confirm,
        )
        print(f"Plan: {', '.join(i.describe() for i in intents)}", file=sys.stderr, flush=True)
        results = await asyncio.to_thread(executor.run_all, intents, reply_lang=router.last_reply_lang)
        # WhatsApp send confirmation is ALWAYS explicit interactive opt-in (never covered by --yes).
        if any(r.action_taken == "await_send_confirm" for r in results):
            if not json_mode and getattr(sys.stdin, "isatty", lambda: False)():
                print("[confirm] Send WhatsApp message now? [y/N]: ", end="", file=sys.stderr, flush=True)
                try:
                    ans = sys.stdin.readline().strip().lower()
                except (EOFError, KeyboardInterrupt):
                    ans = ""
                if ans in {"y", "yes", "haan", "ha"}:
                    send_it = next((i for i in intents if i.kind == "send_message"), None)
                    c_res = await asyncio.to_thread(
                        executor.confirm_whatsapp_send,
                        send_it.target if send_it else "",
                        reply_lang=router.last_reply_lang,
                    )
                    results.append(c_res)
                else:
                    print("  [OK] Kept draft in WhatsApp (not sent).", file=sys.stderr, flush=True)
            else:
                print("  [confirm] Kept draft in WhatsApp (non-interactive; send requires manual confirmation).", file=sys.stderr, flush=True)

        all_ok = bool(results) and all(r.ok for r in results)
        last_msg = results[-1].message if results else ""
        fg_now = get_foreground_title()
        if results:
            router.remember(text, last_msg, app=fg_now)
        log_utterance(
            text, source=src, intents=intents, ok=all_ok,
            status="ok" if all_ok else "exec_failed", message=last_msg,
            reply_lang=router.last_reply_lang, app=fg_now,
            path=utterance_log, brain=router.brain,
        )
        human = "\n".join(f"  [{'OK' if r.ok else 'FAIL'}] {r.message}" for r in results)
        _emit(
            json_mode=json_mode,
            ok=all_ok,
            command=command_name,
            status="ok" if all_ok else "exec_failed",
            intents=intents,
            results=results,
            error=None if all_ok else last_msg,
            human_text=human,
        )
        if own_overlay and overlay_obj.enabled:
            await asyncio.sleep(0.5)
        return 0 if all_ok else 1
    except KeyboardInterrupt:
        ks.trigger("Ctrl+C")
        raise
    finally:
        monitor.stop()
        if own_sched:
            sched_obj.clear_timers()
        if own_overlay:
            overlay_obj.stop()
        elif overlay_obj.enabled:
            overlay_obj.show_status("Aero Ready", "#38bdf8")


async def _run_text_cli(
    text: str,
    *,
    router: IntentRouter,
    dry_run: bool,
    json_mode: bool,
    use_overlay: bool,
    use_llm: bool,
    auto_confirm: bool,
    model_override: str | None = None,
    overlay: OverlayUI | None = None,
    scheduler: ScheduleManager | None = None,
    interactive: bool = False,
) -> int:
    if dry_run or not use_llm:
        intents = router.route(text)
    else:
        model = _active_model(router.brain, model_override)
        intents = await asyncio.to_thread(router.route_with_llm, text, model=model)
    return await _execute_intents_cli(
        text, intents, router=router, command_name="run", dry_run=dry_run,
        json_mode=json_mode, use_overlay=use_overlay, auto_confirm=auto_confirm,
        overlay=overlay, scheduler=scheduler, interactive=interactive,
    )


def _cmd_run(args: argparse.Namespace) -> int:
    text = _read_text_input(args.text, use_stdin=args.stdin)
    if not text:
        _emit(json_mode=args.json, ok=False, command="run", status="usage_error", error="Missing command text.")
        return 2
    router = IntentRouter(brain=_make_brain(args))
    return asyncio.run(
        _run_text_cli(
            text,
            router=router,
            dry_run=args.dry_run,
            json_mode=args.json,
            use_overlay=not args.no_overlay and not args.json,
            use_llm=not args.no_llm,
            auto_confirm=args.yes,
            model_override=args.model,
        )
    )


def _cmd_goal(args: argparse.Namespace) -> int:
    task = _read_text_input(args.task, use_stdin=args.stdin)
    if not task:
        _emit(json_mode=args.json, ok=False, command="goal", status="usage_error", error="Missing goal task.")
        return 2
    max_turns = max(3, min(15, int(args.max_turns)))
    router = IntentRouter(brain=_make_brain(args))
    it = Intent("goal_task", target=task, args={"max_turns": max_turns}, raw_text=task)
    return asyncio.run(
        _execute_intents_cli(
            task, [it], router=router, command_name="goal", dry_run=args.dry_run,
            json_mode=args.json, use_overlay=not args.no_overlay and not args.json,
            auto_confirm=args.yes,
        )
    )


def _cmd_voice(args: argparse.Namespace, *, standby: bool) -> int:
    mutex_h = acquire_voice_mutex()
    if mutex_h is None:
        if standby and getattr(args, "startup", False):
            print("[Aero] Standby already running; skipping duplicate startup.", file=sys.stderr, flush=True)
            return 0
        if standby and getattr(args, "repl_fallback", False):
            print("[Aero] Standby already running; opening interactive REPL.", file=sys.stderr, flush=True)
            return asyncio.run(_run_slash_repl(args))
        print("[Aero] Another Aero voice/standby listener is already active.", file=sys.stderr, flush=True)
        return 1
    try:
        ensure_local_servers()
        router = IntentRouter(brain=_make_brain(args))
        return asyncio.run(
            _run_voice(
                use_overlay=not args.no_overlay and not args.json,
                use_tts=not args.no_speak and not args.json,
                standby=standby,
                router=router,
                use_llm=not args.no_llm,
                ptt_enabled=False if getattr(args, "no_ptt", False) else None,
                double_space=True if getattr(args, "double_space", False) else None,
            )
        )
    finally:
        release_voice_mutex(mutex_h)


def _mutex_held() -> bool:
    h = acquire_voice_mutex()
    if h is None:
        return True
    release_voice_mutex(h)
    return False


def _save_resolved_mic(idx: int | None, lbl: str, *, json_mode: bool, command: str = "mic") -> dict[str, Any]:
    """Persist resolved device name (never fragile numeric index) and build response payload."""
    devs = list_input_devices()
    saved_spec = ""
    if idx is not None:
        for d in devs:
            if int(d["index"]) == int(idx):
                saved_spec = str(d["name"]).strip()
                break
        if not saved_spec:
            saved_spec = re.sub(r"^IN\[\d+\]\s*", "", lbl).strip()
    save_preferred_mic(saved_spec)
    standby_active = _mutex_held()
    data: dict[str, Any] = {"index": idx, "label": lbl, "saved": saved_spec}
    if standby_active:
        data["standby_warning"] = "Standby is running with the old mic stream; say 'use mic ...' or restart Aero to apply."
        if not json_mode:
            print(f"[Mic] Note: {data['standby_warning']}", file=sys.stderr, flush=True)
    return data


def _cmd_mic(args: argparse.Namespace) -> int:
    act = args.action
    if act == "list":
        devs = list_input_devices()
        cur_idx, cur_lbl = resolve_input_device(load_preferred_mic())
        data = {"active": cur_lbl, "active_index": cur_idx, "devices": devs}
        lines = [f"Active: {cur_lbl}"]
        for d in devs:
            mark = " *" if cur_idx == d["index"] else ""
            lines.append(f"  IN[{d['index']}] ({d['host']}) {d['name']}{mark}")
        lines.append("Switch: aero mic select | aero mic use <index|alias> | aero mic reset")
        _emit(json_mode=args.json, ok=True, command="mic", status="ok", data=data, human_text="\n".join(lines))
        return 0
    if act == "select":
        if args.json or not sys.stdin.isatty():
            _emit(
                json_mode=args.json,
                ok=False,
                command="mic",
                status="usage_error",
                error="Interactive picker requires a terminal. Use: aero mic list | aero mic use <index|alias> | aero mic reset",
            )
            return 2
        devs = list_input_devices()
        cur_idx, cur_lbl = resolve_input_device(load_preferred_mic())
        print(f"Active: {cur_lbl}")
        print("  [0] Windows OS default")
        for pos, d in enumerate(devs, start=1):
            mark = " *" if cur_idx == d["index"] else ""
            print(f"  [{pos}] IN[{d['index']}] ({d['host']}) {d['name']}{mark}")
        try:
            raw = input("Select mic [0-{} or Enter to cancel]: ".format(len(devs))).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not raw:
            print("Cancelled.")
            return 0
        if not raw.isdigit() or int(raw) > len(devs):
            print(f"Invalid selection: {raw!r}", file=sys.stderr)
            return 2
        pick = int(raw)
        if pick == 0:
            idx, lbl = resolve_input_device("")
            data = _save_resolved_mic(None, lbl, json_mode=False)
            _emit(json_mode=False, ok=True, command="mic", status="ok", data=data, human_text=f"Mic reset to default: {lbl}")
            return 0
        chosen = devs[pick - 1]
        lbl = f"IN[{chosen['index']}] {chosen['name']}"
        data = _save_resolved_mic(int(chosen["index"]), lbl, json_mode=False)
        _emit(json_mode=False, ok=True, command="mic", status="ok", data=data, human_text=f"Saved mic: {lbl}")
        return 0
    if act == "use":
        spec = " ".join(args.spec).strip()
        if not spec:
            _emit(json_mode=args.json, ok=False, command="mic", status="usage_error", error="Usage: aero mic use <index|alias>")
            return 2
        if spec.lower() in {"default", "system", "auto", "reset"}:
            idx, lbl = resolve_input_device("")
            data = _save_resolved_mic(None, lbl, json_mode=args.json)
            _emit(json_mode=args.json, ok=True, command="mic", status="ok", data=data, human_text=f"Mic reset to default: {lbl}")
            return 0
        idx, lbl = resolve_input_device(spec, allow_fallback=False)
        if idx is None:
            _emit(
                json_mode=args.json,
                ok=False,
                command="mic",
                status="not_found",
                error=f"No matching mic found for '{spec}'. Run 'aero mic list' to see available microphones.",
            )
            return 1
        data = _save_resolved_mic(idx, lbl, json_mode=args.json)
        _emit(json_mode=args.json, ok=True, command="mic", status="ok", data=data, human_text=f"Saved mic: {lbl}")
        return 0
    if act == "reset":
        idx, lbl = resolve_input_device("")
        data = _save_resolved_mic(None, lbl, json_mode=args.json)
        _emit(json_mode=args.json, ok=True, command="mic", status="ok", data=data, human_text=f"Mic reset to default: {lbl}")
        return 0
    if _mutex_held():
        print("[Mic] Warning: Standby listener holds the voice mutex and may be using the microphone.", file=sys.stderr, flush=True)
    if args.json:
        import contextlib, io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            _run_mic_check()
        _emit(json_mode=True, ok=True, command="mic", status="ok", data={"report": buf.getvalue().strip()})
    else:
        _run_mic_check()
    return 0


def _cmd_memory(args: argparse.Namespace) -> int:
    mem = MemoryStore()
    act = args.action
    items = args.items
    if act == "list":
        rows = [{"key": k, "value": v, "category": c} for k, v, c in mem.list_facts(limit=50)]
        human = "\n".join(f"  [{r['category']}] {r['key']}: {r['value']}" for r in rows) if rows else f"No memory saved ({mem.path})."
        _emit(json_mode=args.json, ok=True, command="memory", status="ok", data=rows, human_text=human)
        return 0
    if act == "history":
        limit = int(items[0]) if items and items[0].isdigit() else 10
        eps = [{"command": c, "outcome": o, "app": a} for c, o, a in mem.recent_episodes(limit=limit)]
        human = "\n".join(f"  {e['command']} -> {e['outcome']}" for e in eps) if eps else "No history yet."
        _emit(json_mode=args.json, ok=True, command="memory", status="ok", data=eps, human_text=human)
        return 0
    if act == "add":
        if len(items) < 2:
            _emit(json_mode=args.json, ok=False, command="memory", status="usage_error", error="Usage: aero memory add <key> <value>")
            return 2
        ok, msg = mem.remember_fact(items[0], " ".join(items[1:]))
        _emit(json_mode=args.json, ok=ok, command="memory", status="ok" if ok else "refused", human_text=msg if ok else None, error=None if ok else msg)
        return 0 if ok else 1
    if act == "macro":
        if len(items) < 2:
            _emit(json_mode=args.json, ok=False, command="memory", status="usage_error", error="Usage: aero memory macro <trigger> <cmd>")
            return 2
        ok, msg = mem.save_macro(items[0], " ".join(items[1:]))
        _emit(json_mode=args.json, ok=ok, command="memory", status="ok" if ok else "refused", human_text=msg if ok else None, error=None if ok else msg)
        return 0 if ok else 1
    if act == "recall":
        q = " ".join(items).strip()
        hit = mem.recall_fact(q)
        if not hit:
            _emit(json_mode=args.json, ok=False, command="memory", status="not_found", error=f"No memory matching '{q}'.")
            return 1
        data = {"key": hit[0], "value": hit[1], "category": hit[2]}
        _emit(json_mode=args.json, ok=True, command="memory", status="ok", data=data, human_text=f"[{hit[2]}] {hit[0]}: {hit[1]}")
        return 0
    if act == "forget":
        target = " ".join(items).strip()
        if not target:
            _emit(json_mode=args.json, ok=False, command="memory", status="usage_error", error="Usage: aero memory forget <target|all>")
            return 2
        ok, msg = mem.forget(target)
        _emit(json_mode=args.json, ok=ok, command="memory", status="ok" if ok else "not_found", human_text=msg if ok else None, error=None if ok else msg)
        return 0 if ok else 1
    return 2


def _cmd_contacts(args: argparse.Namespace) -> int:
    store = ContactStore()
    act = args.action
    items = args.items
    if act == "list":
        saved = store.load()
        human = "\n".join(f"  {k}: {v}" for k, v in saved.items()) if saved else f"No contacts saved ({store.path})."
        _emit(json_mode=args.json, ok=True, command="contacts", status="ok", data=saved, human_text=human)
        return 0
    if act == "add":
        if len(items) < 2:
            _emit(json_mode=args.json, ok=False, command="contacts", status="usage_error", error="Usage: aero contacts add <name> <phone>")
            return 2
        msg = store.save_contact(items[0], items[1])
        _emit(json_mode=args.json, ok=True, command="contacts", status="ok", data={"message": msg}, human_text=msg)
        return 0
    if act == "alias":
        if len(items) < 2:
            _emit(json_mode=args.json, ok=False, command="contacts", status="usage_error", error="Usage: aero contacts alias <name> <alias>")
            return 2
        ok, msg = store.add_alias(items[0], " ".join(items[1:]))
        _emit(json_mode=args.json, ok=ok, command="contacts", status="ok" if ok else "error", human_text=msg if ok else None, error=None if ok else msg)
        return 0 if ok else 1
    if act == "resolve":
        q = " ".join(items).strip()
        hit = store.resolve(q)
        if not hit:
            _emit(json_mode=args.json, ok=False, command="contacts", status="not_found", error=f"No contact matching '{q}'.")
            return 1
        _emit(json_mode=args.json, ok=True, command="contacts", status="ok", data={"name": hit[0], "value": hit[1]}, human_text=f"{hit[0]}: {hit[1]}")
        return 0
    return 2


def _cmd_brain(args: argparse.Namespace) -> int:
    brain = _make_brain(args)
    act = args.action
    items = args.items
    if act == "status":
        cfg = brain.load_config()
        data = {
            "summary": brain.status_summary(),
            "mode": cfg["mode"],
            "cloud_first": cfg.get("cloud_first"),
            "chain": brain.provider_chain(),
            "keys_set": {p: bool(brain.get_key(p)) for p in ("gemini", "groq", "openrouter", "openai")},
        }
        _emit(json_mode=args.json, ok=True, command="brain", status="ok", data=data, human_text=brain.status_summary())
        return 0
    if act == "use":
        if not items:
            _emit(json_mode=args.json, ok=False, command="brain", status="usage_error", error=f"Usage: aero brain use <{'|'.join(VALID_MODES)}> [--model M]")
            return 2
        try:
            brain.set_mode(items[0], model=args.model)
        except ValueError as exc:
            _emit(json_mode=args.json, ok=False, command="brain", status="error", error=str(exc))
            return 1
        msg = f"Brain updated: {brain.status_summary()}"
        _emit(json_mode=args.json, ok=True, command="brain", status="ok", data={"summary": brain.status_summary()}, human_text=msg)
        return 0
    if act == "key":
        if not items:
            _emit(json_mode=args.json, ok=False, command="brain", status="usage_error", error="Usage: aero brain key <gemini|groq|openrouter|openai>")
            return 2
        prov = items[0]
        if len(items) >= 2:
            val = items[1]
        elif getattr(sys.stdin, "isatty", lambda: False)():
            val = getpass.getpass(f"Enter API key for {prov}: ").strip()
        else:
            val = sys.stdin.readline().strip()
        try:
            var_name, env_path = save_env_key(prov, val, env_path=brain.env_path, environ=brain.environ)
        except ValueError as exc:
            _emit(json_mode=args.json, ok=False, command="brain", status="error", error=str(exc))
            return 1
        msg = f"Saved {var_name} ({len(val)} chars) to {env_path.name}."
        _emit(json_mode=args.json, ok=True, command="brain", status="ok", data={"var": var_name, "length": len(val)}, human_text=msg)
        return 0
    if act == "remove-key":
        if not items:
            _emit(json_mode=args.json, ok=False, command="brain", status="usage_error", error="Usage: aero brain remove-key <provider|ENV_VAR>")
            return 2
        try:
            removed, var_name = remove_env_key(items[0], env_path=brain.env_path, environ=brain.environ)
        except ValueError as exc:
            _emit(json_mode=args.json, ok=False, command="brain", status="error", error=str(exc))
            return 1
        msg = f"Removed {var_name} from {brain.env_path.name}." if removed else f"{var_name} was not set."
        _emit(json_mode=args.json, ok=True, command="brain", status="ok", data={"var": var_name, "removed": removed}, human_text=msg)
        return 0
    if act == "list-providers":
        rows = brain.list_custom_providers()
        human = (
            "\n".join(
                f"  {r['name']:<12} model={r['model']} [{'vision+text' if r['supports_vision'] else 'text'}] [{'SET' if r['key_set'] else 'local/no-key'}] env={r['api_key_env']}"
                for r in rows
            )
            if rows
            else "No custom providers configured."
        )
        _emit(json_mode=args.json, ok=True, command="brain", status="ok", data=rows, human_text=human)
        return 0
    if act == "add-provider":
        if not items or not args.base_url or not args.model:
            _emit(
                json_mode=args.json,
                ok=False,
                command="brain",
                status="usage_error",
                error="Usage: aero brain add-provider <name> --base-url URL --model M [--vision] [--env-var VAR]",
            )
            return 2
        cname = items[0]
        api_key = ""
        if getattr(sys.stdin, "isatty", lambda: False)() and not args.base_url.lower().startswith(("http://127.0.0.1", "http://localhost")):
            api_key = getpass.getpass(f"Enter API key for {cname} (Enter to skip): ").strip()
        try:
            entry = brain.add_custom_provider(
                cname,
                args.base_url,
                args.model,
                api_key_env=args.env_var,
                supports_vision=bool(args.vision),
                api_key=api_key or None,
            )
        except ValueError as exc:
            _emit(json_mode=args.json, ok=False, command="brain", status="error", error=str(exc))
            return 1
        mode_lbl = "vision+text" if entry["supports_vision"] else "text"
        msg = f"Added custom provider '{entry['name']}' ({entry['model']}, {mode_lbl}) env={entry['api_key_env']}."
        _emit(json_mode=args.json, ok=True, command="brain", status="ok", data=entry, human_text=msg)
        return 0
    if act == "remove-provider":
        if not items:
            _emit(json_mode=args.json, ok=False, command="brain", status="usage_error", error="Usage: aero brain remove-provider <name> [--delete-key]")
            return 2
        ok, msg = brain.remove_custom_provider(items[0], delete_key=bool(args.delete_key))
        _emit(json_mode=args.json, ok=ok, command="brain", status="ok" if ok else "not_found", data={"message": msg}, human_text=msg if ok else None, error=None if ok else msg)
        return 0 if ok else 1
    return 2


def _cmd_schedule(args: argparse.Namespace) -> int:
    sched = ScheduleManager()
    confirm_fn = make_confirm_fn(auto_confirm=args.yes, json_mode=args.json)
    act = args.action
    items = args.items
    if act == "list":
        tasks = sched.list_daily_tasks()
        human = "\n".join(f"  {t}" for t in tasks) if tasks else "No Aero scheduled tasks."
        _emit(json_mode=args.json, ok=True, command="schedule", status="ok", data=tasks, human_text=human)
        return 0
    if act == "daily":
        if len(items) < 2:
            _emit(json_mode=args.json, ok=False, command="schedule", status="usage_error", error="Usage: aero schedule daily <HH:MM|9am> <cmd>")
            return 2
        time_s, cmd_s = items[0], " ".join(items[1:])
        if not confirm_fn(Intent("schedule", target="daily", args={"time": time_s, "cmd": cmd_s}, confirm=True, raw_text=f"schedule daily {time_s} {cmd_s}")):
            _emit(json_mode=args.json, ok=False, command="schedule", status="cancelled", error="Cancelled.")
            return 1
        ok, msg = sched.create_daily_task(time_s, cmd_s)
        _emit(json_mode=args.json, ok=ok, command="schedule", status="ok" if ok else "error", human_text=msg if ok else None, error=None if ok else msg)
        return 0 if ok else 1
    if act == "delete":
        if not items:
            _emit(json_mode=args.json, ok=False, command="schedule", status="usage_error", error="Usage: aero schedule delete <name|all>")
            return 2
        target = " ".join(items)
        if not confirm_fn(Intent("schedule", target="delete", args={"name": target}, confirm=True, raw_text=f"schedule delete {target}")):
            _emit(json_mode=args.json, ok=False, command="schedule", status="cancelled", error="Cancelled.")
            return 1
        ok, msg = sched.delete_daily_task(target)
        _emit(json_mode=args.json, ok=ok, command="schedule", status="ok" if ok else "error", human_text=msg if ok else None, error=None if ok else msg)
        return 0 if ok else 1
    return 2


def _cmd_mcp(args: argparse.Namespace) -> int:
    act = args.mcp_action or "list"
    if act == "serve":
        from .mcp_server import main as mcp_main
        return mcp_main()
    if act == "health":
        from .health_ptt import check_mcp_health, format_mcp_health

        rep = check_mcp_health(
            live_probe=bool(getattr(args, "live", False)),
            timeout_s=float(getattr(args, "timeout", 5.0)),
        )
        _emit(
            json_mode=args.json,
            ok=bool(rep["ok"]),
            command="mcp",
            status="ok" if rep["ok"] else "error",
            data=rep,
            error=None if rep["ok"] else f"{rep['errors']} MCP server error(s).",
            human_text=format_mcp_health(rep),
        )
        return 0 if rep["ok"] else 1
    if act == "config":
        if getattr(args, "client", "aero") == "aero-local":
            from .mcp_server import mcp_config_snippet
            cfg = mcp_config_snippet()
        else:
            from .mcp_client import format_sanitized_config
            cfg = format_sanitized_config()
        _emit(json_mode=args.json, ok=True, command="mcp", status="ok", data=cfg, human_text=json.dumps(cfg, indent=2, ensure_ascii=False))
        return 0

    from .mcp_client import (
        add_server,
        call_tool,
        list_servers,
        list_tools,
        remove_server,
        test_server,
    )

    if act == "list":
        servers = list_servers()
        lines = [
            f"  {s['name']} [{'on' if s.get('enabled') else 'off'}] policy={s.get('confirm_policy')} tools={s.get('cached_tool_count', 0)} runtime={'ok' if s.get('runtime_found') else 'missing'}"
            for s in servers
        ]
        human = "\n".join(lines) if lines else "No external MCP servers configured."
        _emit(json_mode=args.json, ok=True, command="mcp", status="ok", data=servers, human_text=human)
        return 0
    if act == "add":
        raw_cmd = list(args.cmd_args)
        if raw_cmd and raw_cmd[0] == "--":
            raw_cmd = raw_cmd[1:]
        if not raw_cmd:
            _emit(json_mode=args.json, ok=False, command="mcp", status="usage_error", error="Usage: aero mcp add <name> [opts] -- <command> [args...]")
            return 2
        env_refs: dict[str, str] = {}
        for pair in args.env:
            if "=" not in pair:
                _emit(json_mode=args.json, ok=False, command="mcp", status="usage_error", error=f"Invalid --env '{pair}' (expected KEY=${{VAR}}).")
                return 2
            k, v = pair.split("=", 1)
            env_refs[k.strip()] = v.strip()
        ok, msg = add_server(
            args.name,
            raw_cmd[0],
            tuple(raw_cmd[1:]),
            env_refs=env_refs or None,
            cwd=args.cwd,
            allowed_roots=tuple(args.root),
            confirm_policy=args.policy,
            enabled=not args.disabled,
        )
        _emit(json_mode=args.json, ok=ok, command="mcp", status="ok" if ok else "error", human_text=msg if ok else None, error=None if ok else msg)
        return 0 if ok else 1
    if act == "remove":
        ok, msg = remove_server(args.name)
        _emit(json_mode=args.json, ok=ok, command="mcp", status="ok" if ok else "not_found", human_text=msg if ok else None, error=None if ok else msg)
        return 0 if ok else 1
    if act == "test":
        res = test_server(args.name, timeout_s=args.timeout)
        ok = bool(res.get("ok"))
        human = f"{args.name}: ok ({res.get('tool_count', 0)} tools)" if ok else None
        _emit(json_mode=args.json, ok=ok, command="mcp", status="ok" if ok else "error", data=res, error=None if ok else str(res.get("error") or "Test failed."), human_text=human)
        return 0 if ok else 1
    if act == "tools":
        res = list_tools(args.name, refresh=args.refresh, timeout_s=args.timeout)
        ok = bool(res.get("ok", True))
        tools_map = res.get("tools", res) if isinstance(res, dict) else {}
        lines: list[str] = []
        if isinstance(tools_map, dict):
            for srv, tlist in tools_map.items():
                if isinstance(tlist, list):
                    for t in tlist:
                        tname = t.get("name", "?") if isinstance(t, dict) else str(t)
                        lines.append(f"  {srv}.{tname}")
        human = "\n".join(lines) if lines else "No cached MCP tools."
        _emit(json_mode=args.json, ok=ok, command="mcp", status="ok" if ok else "error", data=res, error=None if ok else str(res.get("error") or "Failed."), human_text=human)
        return 0 if ok else 1
    if act == "call":
        try:
            call_args = json.loads(args.json_args or "{}")
            if not isinstance(call_args, dict):
                raise ValueError("json_args must be a JSON object")
        except Exception as exc:
            _emit(json_mode=args.json, ok=False, command="mcp", status="usage_error", error=f"Invalid JSON args: {exc}")
            return 2
        caller_mode = "cli_yes" if args.yes else "cli_interactive"
        res = call_tool(args.server, args.tool, call_args, caller_mode=caller_mode, approved=bool(args.yes), timeout_s=args.timeout)
        if res.get("confirm_required") and not args.yes:
            confirm_fn = make_confirm_fn(auto_confirm=False, json_mode=args.json)
            if confirm_fn(Intent("mcp_call", target=f"{args.server}:{args.tool}", args=call_args, confirm=True, raw_text=f"mcp call {args.server} {args.tool}")):
                res = call_tool(args.server, args.tool, call_args, caller_mode="cli_yes", approved=True, timeout_s=args.timeout)
        ok = bool(res.get("ok"))
        txt = str(res.get("text") or "")
        err = None if ok else str(res.get("error") or res.get("reason") or "MCP call failed.")
        _emit(json_mode=args.json, ok=ok, command="mcp", status="ok" if ok else "error", data=res, error=err, human_text=txt if ok else None)
        return 0 if ok else 1
    return 2


def _cmd_doctor(args: argparse.Namespace) -> int:
    import importlib.util

    brain = _make_brain(args)
    cfg = brain.load_config()
    whisper_ok = _probe_http(_WHISPER_PROBE_URL)
    ollama_ok = _probe_http(_OLLAMA_PROBE_URL)
    aero_core_ok = importlib.util.find_spec("aero_core") is not None
    _, mic_lbl = resolve_input_device(load_preferred_mic())
    mutex_active = _mutex_held()
    startup_lnk = startup_shortcut_path().is_file()
    cloud_active = brain.has_active_cloud_key()
    # Exit 3 only if Whisper :8178 is offline OR active ollama-only mode has :11434 down.
    critical_down = (not whisper_ok) or (cfg["mode"] == "ollama" and not ollama_ok)
    warnings: list[str] = []
    if not ollama_ok and cfg["mode"] == "auto":
        warnings.append("Ollama :11434 offline (using cloud fallback)." if cloud_active else "Ollama :11434 offline and no cloud key set.")
    data = {
        "whisper_ok": whisper_ok,
        "ollama_ok": ollama_ok,
        "aero_core_ok": aero_core_ok,
        "brain_mode": cfg["mode"],
        "brain_summary": brain.status_summary(),
        "cloud_key_active": cloud_active,
        "keys_set": {p: bool(brain.get_key(p)) for p in ("gemini", "groq", "openrouter", "openai")},
        "mic": mic_lbl,
        "standby_running": mutex_active,
        "startup_shortcut": startup_lnk,
        "warnings": warnings,
    }
    lines = [
        f"Whisper :8178     : {'OK' if whisper_ok else 'OFFLINE'}",
        f"Ollama  :11434    : {'OK' if ollama_ok else 'OFFLINE'}",
        f"aero_core         : {'OK' if aero_core_ok else 'MISSING'}",
        f"Brain             : {brain.status_summary()}",
        f"Preferred mic     : {mic_lbl}",
        f"Standby listener  : {'running' if mutex_active else 'stopped'}",
        f"Startup shortcut  : {'installed' if startup_lnk else 'absent'}",
    ]
    lines.extend(f"WARN: {w}" for w in warnings)
    _emit(
        json_mode=args.json,
        ok=not critical_down,
        command="doctor",
        status="ok" if not critical_down else "backend_offline",
        data=data,
        error="Critical local backend offline." if critical_down else None,
        human_text="\n".join(lines),
    )
    return 3 if critical_down else 0


def _last_utterance_info(path: Path = DEFAULT_UTTERANCE_LOG) -> dict[str, str]:
    if not path.is_file():
        return {}
    try:
        dq: deque[str] = deque(maxlen=1)
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            dq.extend(f)
        if dq:
            rec = json.loads(dq[0])
            return {"dt": str(rec.get("dt") or ""), "status": str(rec.get("status") or "")}
    except Exception:
        pass
    return {}


def _probe_port(host: str, port: int, timeout: float = 0.35) -> bool:
    import socket

    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _fetch_json_get(url: str, timeout: float = 1.0) -> dict[str, Any] | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            if int(getattr(resp, "status", 200)) >= 400:
                return None
            obj = json.loads(resp.read().decode("utf-8", errors="replace"))
            return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _memory_headroom() -> dict[str, float]:
    """Read RAM and pagefile/commit headroom via Win32 GlobalMemoryStatusEx (zero deps)."""
    if os.name != "nt":
        return {}
    try:
        import ctypes

        class _MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        st = _MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(st)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return {}
        mb = 1024.0 * 1024.0
        return {
            "ram_free_mb": round(st.ullAvailPhys / mb, 1),
            "ram_total_mb": round(st.ullTotalPhys / mb, 1),
            "commit_free_mb": round(st.ullAvailPageFile / mb, 1),
            "commit_total_mb": round(st.ullTotalPageFile / mb, 1),
        }
    except Exception:
        return {}


def _vram_headroom() -> dict[str, Any]:
    """Read NVIDIA GPU VRAM via nvidia-smi if available (read-only, short timeout)."""
    import subprocess

    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.free,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=2.0,
        )
        if proc.returncode != 0:
            return {}
        line = (proc.stdout or "").strip().splitlines()
        if not line:
            return {}
        parts = [p.strip() for p in line[0].split(",")]
        if len(parts) < 3:
            return {}
        return {"gpu": parts[0], "vram_free_mb": int(float(parts[1])), "vram_total_mb": int(float(parts[2]))}
    except Exception:
        return {}


def _running_aero_processes() -> dict[str, int]:
    """Count relevant Aero/local-model processes via tasklist (zero extra deps)."""
    targets = {
        "whisper-server.exe": "whisper-server",
        "ollama.exe": "ollama",
        "llama-server.exe": "llama-server",
        "python.exe": "python",
    }
    counts: dict[str, int] = {v: 0 for v in targets.values()}
    if os.name != "nt":
        return counts
    import csv
    import io
    import subprocess

    try:
        proc = subprocess.run(["tasklist", "/FO", "CSV", "/NH"], capture_output=True, text=True, timeout=3.0)
        if proc.returncode != 0:
            return counts
        for row in csv.reader(io.StringIO(proc.stdout or "")):
            if not row:
                continue
            label = targets.get(row[0].strip().lower())
            if label:
                counts[label] += 1
    except Exception:
        pass
    return counts


def _collect_model_availability(home: Path = DEFAULT_HOME_DIR) -> dict[str, Any]:
    tags = _fetch_json_get("http://127.0.0.1:11434/api/tags", timeout=1.0)
    ps = _fetch_json_get("http://127.0.0.1:11434/api/ps", timeout=1.0)
    installed = [str(m.get("name") or "") for m in (tags.get("models") if tags else []) or [] if isinstance(m, dict) and m.get("name")]
    loaded = [str(m.get("name") or "") for m in (ps.get("models") if ps else []) or [] if isinstance(m, dict) and m.get("name")]
    models_dir = home / "whisper.cpp" / "models"
    whisper_models = sorted(p.name for p in models_dir.glob("ggml-*.bin")) if models_dir.is_dir() else []
    return {
        "ollama_installed": installed,
        "ollama_loaded": loaded,
        "whisper_models": whisper_models,
    }


def _cmd_status(args: argparse.Namespace) -> int:
    from . import cdp_client, resources
    from .health_ptt import check_mcp_health
    from .playbooks import load_playbooks

    brain = _make_brain(args)
    mem = MemoryStore()
    facts = mem.list_facts(category="fact", limit=500)
    macros = mem.list_facts(category="macro", limit=500)
    contacts = ContactStore().load()
    schedules = ScheduleManager().list_daily_tasks()
    playbooks_map = load_playbooks()
    pending_approvals = mem.list_approvals(status="pending", limit=50)
    active_timers = mem.list_timers()
    cdp_targets = cdp_client.probe_cdp(timeout_s=0.15)
    cdp_up = cdp_targets is not None
    _, mic_lbl = resolve_input_device(load_preferred_mic())
    last_u = _last_utterance_info()
    mutex_active = _mutex_held()
    ports = {
        "whisper_8178": _probe_http(_WHISPER_PROBE_URL),
        "ollama_11434": _probe_http(_OLLAMA_PROBE_URL),
        "brain_ws_8765": _probe_port("127.0.0.1", 8765),
        "cdp_9222": cdp_up,
    }
    procs = _running_aero_processes()
    models = _collect_model_availability()
    snap = resources.get_resource_snapshot()
    ram = (
        {
            "ram_free_mb": float(snap.ram_avail_mb),
            "ram_total_mb": float(snap.ram_total_mb),
            "commit_free_mb": float(snap.commit_avail_mb),
            "commit_total_mb": float(snap.ram_total_mb),
        }
        if snap.ram_total_mb > 0
        else _memory_headroom()
    )
    vram = (
        {"gpu": "NVIDIA", "vram_free_mb": int(snap.vram_free_mb), "vram_total_mb": int(snap.vram_total_mb or 0)}
        if snap.vram_free_mb is not None
        else {}
    )
    res_summary = resources.format_resource_summary(snap)
    mcp_h = check_mcp_health(live_probe=False)
    mcp_counts = {k: mcp_h[k] for k in ("ok", "total", "healthy", "degraded", "disabled", "errors")}
    from .runner import load_voice_settings
    v_cfg = load_voice_settings()
    data = {
        "brain": brain.status_summary(),
        "chain": brain.provider_chain(),
        "standby_running": mutex_active,
        "ptt_enabled": v_cfg["ptt_enabled"],
        "double_space": v_cfg["double_space"],
        "ports": ports,
        "processes": procs,
        "models": models,
        "memory_headroom": ram,
        "vram_headroom": vram,
        "resources": res_summary,
        "mcp_health": mcp_counts,
        "mic": mic_lbl,
        "memory_facts": len(facts),
        "macros": len(macros),
        "playbooks": len(playbooks_map),
        "pending_approvals": len(pending_approvals),
        "active_timers": len(active_timers),
        "cdp_9222": cdp_up,
        "contacts": len(contacts),
        "schedules": len(schedules),
        "last_utterance": last_u,
    }
    port_str = (
        f"whisper:8178={'UP' if ports['whisper_8178'] else 'DOWN'} | "
        f"ollama:11434={'UP' if ports['ollama_11434'] else 'DOWN'} | "
        f"ws:8765={'UP' if ports['brain_ws_8765'] else 'down'} | "
        f"cdp:9222={'UP' if cdp_up else 'down'}"
    )
    proc_str = ", ".join(f"{k}={v}" for k, v in procs.items())
    ol_inst = ", ".join(models["ollama_installed"]) or "none"
    ol_load = ", ".join(models["ollama_loaded"]) or "none"
    w_mods = ", ".join(models["whisper_models"]) or "none"
    ram_str = (
        f"RAM free {ram['ram_free_mb']:.0f}/{ram['ram_total_mb']:.0f} MB | "
        f"Commit free {ram['commit_free_mb']:.0f}/{ram['commit_total_mb']:.0f} MB"
        if ram
        else "unavailable"
    )
    vram_str = (
        f"{vram['gpu']} free {vram['vram_free_mb']}/{vram['vram_total_mb']} MiB"
        if vram
        else "unavailable"
    )
    human = "\n".join(
        [
            f"Brain     : {brain.status_summary()}",
            f"Standby   : {'running' if mutex_active else 'stopped'}",
            f"Ports     : {port_str}",
            f"Processes : {proc_str}",
            f"Models    : ollama=[{ol_inst}] (loaded: {ol_load}) | whisper=[{w_mods}]",
            f"Headroom  : {ram_str}",
            f"VRAM      : {vram_str}",
            f"Resources : {res_summary}",
            f"MCP       : {mcp_h['total']} total ({mcp_h['healthy']} healthy, {mcp_h['degraded']} degraded, {mcp_h['disabled']} disabled, {mcp_h['errors']} errors)",
            f"Mic       : {mic_lbl}",
            f"Memory    : {len(facts)} facts, {len(macros)} macros",
            f"AI OS     : {len(playbooks_map)} playbooks, {len(pending_approvals)} pending approvals, {len(active_timers)} timers",
            f"Contacts  : {len(contacts)}",
            f"Schedules : {len(schedules)}",
            f"Last log  : {last_u.get('dt', 'none')} ({last_u.get('status', '-')})",
        ]
    )
    _emit(json_mode=args.json, ok=True, command="status", status="ok", data=data, human_text=human)
    return 0


def _cmd_logs(args: argparse.Namespace) -> int:
    n = max(1, min(500, int(args.lines)))
    src = args.source
    target: Path | None
    if src == "utterances":
        target = DEFAULT_UTTERANCE_LOG
    elif src == "whisper":
        target = DEFAULT_HOME_DIR / "whisper.err.log"
    elif src == "ollama":
        target = DEFAULT_HOME_DIR / "ollama.err.log"
    else:
        runs_dir = DEFAULT_HOME_DIR / "runs"
        files = sorted(runs_dir.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True) if runs_dir.is_dir() else []
        target = files[0] if files else None
    if target is None or not target.is_file():
        _emit(json_mode=args.json, ok=False, command="logs", status="not_found", error=f"No log file found for '{src}'.")
        return 1
    brain = _make_brain(args)
    secrets = brain._active_secrets()
    dq: deque[str] = deque(maxlen=n)
    with open(target, "r", encoding="utf-8", errors="ignore") as f:
        dq.extend(line.rstrip("\r\n") for line in f)
    lines = [scrub_secrets(ln, secrets) for ln in dq]
    _emit(json_mode=args.json, ok=True, command="logs", status="ok", data={"source": src, "path": str(target), "lines": lines}, human_text="\n".join(lines))
    return 0


def _dispatch_slash(line: str, args: argparse.Namespace, router: IntentRouter) -> str | list[str]:
    """Parse a slash command in REPL into argv list, or return sentinel ('help'|'clear'|'exit'|'voice'|'standby'|'dry:<t>'|'history:<n>')."""
    body = line[1:].strip()
    if not body:
        return "help"
    try:
        toks = shlex.split(body, posix=True)
    except ValueError:
        toks = body.split()
    cmd = toks[0].lower()
    rest = toks[1:]
    if cmd in {"help", "h", "?"}:
        return "help"
    if cmd in {"exit", "quit", "q"}:
        return "exit"
    if cmd == "clear":
        return "clear"
    if cmd == "voice":
        return "voice"
    if cmd == "standby":
        return "standby"
    if cmd == "keys":
        return "keys"
    if cmd == "dry":
        return f"dry:{' '.join(rest)}"
    if cmd == "history":
        return f"history:{rest[0] if rest and rest[0].isdigit() else '10'}"
    if cmd == "goal":
        return ["goal"] + rest
    if cmd in {
        "mic", "brain", "mcp", "files", "office", "learn", "email", "jobs", "memory", "contacts",
        "schedule", "playbook", "inbox", "briefing", "web", "dev", "doctor",
        "status", "logs", "plan", "news", "research", "yt", "clips",
        "resources", "audit", "project", "search",
    }:
        return [cmd] + rest
    return "unknown"


async def _run_slash_repl(args: argparse.Namespace) -> int:
    brain = _make_brain(args)
    router = IntentRouter(brain=brain)
    use_overlay = not args.no_overlay
    use_tts = not args.no_speak
    repl_overlay = OverlayUI(enabled=use_overlay).start()
    repl_speaker = Speaker(enabled=use_tts)

    def _on_rem(msg: str) -> None:
        print(f"\n[Reminder] {msg}\nAero> ", end="", file=sys.stdout, flush=True)
        repl_overlay.show_status(f"Reminder: {msg[:28]}", "#f59e0b")
        if repl_speaker.enabled:
            repl_speaker.say_sync(f"Reminder: {msg}", clean=False)

    repl_scheduler = ScheduleManager(on_reminder=_on_rem)
    from .resources import format_resource_summary
    from .terminal_ui import render_startup_banner, run_keys_wizard

    print(render_startup_banner(router.brain, resource_line=format_resource_summary()), flush=True)
    try:
        while True:
            try:
                line = (await asyncio.to_thread(input, "Aero> ")).strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
            if not line:
                continue
            if line.lower() in {"exit", "quit"}:
                return 0
            # Keep bare REPL shortcuts from falling through to fuzzy app matching (e.g. 'voice' -> Windows Voice Access).
            if line.lower() in {"voice", "standby", "keys", "help"}:
                line = f"/{line.lower()}"
            try:
                if line.startswith("/"):
                    action = _dispatch_slash(line, args, router)
                    if action == "exit":
                        return 0
                    if action == "help":
                        print(_REPL_HELP, flush=True)
                        continue
                    if action == "clear":
                        os.system("cls" if os.name == "nt" else "clear")
                        print(render_startup_banner(router.brain, resource_line=format_resource_summary()), flush=True)
                        continue
                    if action == "keys":
                        await asyncio.to_thread(run_keys_wizard, router.brain)
                        continue
                    if action == "voice":
                        h = acquire_voice_mutex()
                        if h is None:
                            print("[Aero] Another voice/standby listener is active.", file=sys.stderr, flush=True)
                        else:
                            try:
                                await _run_voice(use_overlay=use_overlay, standby=False, router=router, use_tts=use_tts, overlay=repl_overlay, scheduler=repl_scheduler)
                            finally:
                                release_voice_mutex(h)
                            repl_scheduler.on_reminder = _on_rem
                        continue
                    if action == "standby":
                        h = acquire_voice_mutex()
                        if h is None:
                            print("[Aero] Standby listener is already active.", file=sys.stderr, flush=True)
                        else:
                            try:
                                await _run_voice(use_overlay=use_overlay, standby=True, router=router, use_tts=use_tts, overlay=repl_overlay, scheduler=repl_scheduler)
                            finally:
                                release_voice_mutex(h)
                            repl_scheduler.on_reminder = _on_rem
                        continue
                    if action == "unknown":
                        print(f"Unknown slash command '{line.split()[0]}'. Try /help.", file=sys.stderr, flush=True)
                        continue
                    if isinstance(action, str) and action.startswith("dry:"):
                        task = action[4:].strip()
                        await _run_text_cli(task, router=router, dry_run=True, json_mode=False, use_overlay=False, use_llm=False, auto_confirm=False, interactive=True)
                        continue
                    if isinstance(action, str) and action.startswith("history:"):
                        n = int(action.split(":", 1)[1])
                        eps = router.memory.recent_episodes(limit=n)
                        print("\n".join(f"  {c} -> {o}" for c, o, _ in eps) if eps else "No history yet.", flush=True)
                        continue
                    if isinstance(action, list):
                        if action[0] == "goal":
                            task = " ".join(action[1:]).strip()
                            if not task:
                                print("Usage: /goal <task>", file=sys.stderr, flush=True)
                                continue
                            it = Intent("goal_task", target=task, args={"max_turns": 12}, raw_text=task)
                            await _execute_intents_cli(task, [it], router=router, command_name="goal", dry_run=False, json_mode=False, use_overlay=use_overlay, auto_confirm=args.yes, overlay=repl_overlay, scheduler=repl_scheduler, interactive=True)
                        else:
                            # Run subcommand synchronously off the event loop so mcp_client anyio.run() is safe.
                            sub_args = build_parser().parse_args(action)
                            if args.brain and not sub_args.brain:
                                sub_args.brain = args.brain
                            if args.model and not sub_args.model:
                                sub_args.model = args.model
                            if args.yes and not sub_args.yes:
                                sub_args.yes = True
                            await asyncio.to_thread(_dispatch_sync_command, sub_args)
                        continue

                await _run_text_cli(
                    line,
                    router=router,
                    dry_run=args.dry_run,
                    json_mode=False,
                    use_overlay=use_overlay,
                    use_llm=not args.no_llm,
                    auto_confirm=args.yes,
                    model_override=args.model,
                    overlay=repl_overlay,
                    scheduler=repl_scheduler,
                    interactive=True,
                )
            except SystemExit:
                pass
            except KeyboardInterrupt:
                print("\n[Cancelled]", file=sys.stderr, flush=True)
    finally:
        repl_scheduler.clear_timers()
        repl_speaker.stop()
        repl_overlay.stop()


def _cmd_email(args: argparse.Namespace) -> int:
    from .email_drafter import open_email_draft

    to_target = str(args.to or "").strip()
    body_text = " ".join(args.body or []).strip()
    subj = str(getattr(args, "subject", "") or "").strip()
    if not body_text and not subj:
        _emit(json_mode=args.json, ok=False, command="email", status="usage_error", error='Usage: aero email <to> "<topic or message>" [--subject "..."] [--gmail]')
        return 2
    brain = None if (args.no_llm or args.dry_run) else _make_brain(args)
    res = open_email_draft(
        to_target,
        body_text,
        subject=subj,
        mode="gmail" if getattr(args, "gmail", False) else "mailto",
        brain=brain,
        dry_run=bool(args.dry_run),
    )
    ok = bool(res.get("ok"))
    status = "dry_run" if (ok and args.dry_run) else ("ok" if ok else "error")
    _emit(json_mode=args.json, ok=ok, command="email", status=status, data=res, human_text=str(res.get("message") or ""), error=None if ok else str(res.get("error") or ""))
    return 0 if ok else 1


def _cmd_jobs(args: argparse.Namespace) -> int:
    from .job_assistant import search_jobs

    role = " ".join(args.role or []).strip()
    loc = str(getattr(args, "location", "India") or "India").strip()
    raw_p = str(getattr(args, "platform", "") or "").strip()
    plats = [p.strip().lower() for p in raw_p.split(",") if p.strip()] if raw_p else None
    res = search_jobs(
        role,
        location=loc,
        platforms=plats,
        open_browser=not bool(getattr(args, "no_open", False)),
        save_report=not bool(getattr(args, "no_save", False)),
        dry_run=bool(args.dry_run),
    )
    ok = bool(res.get("ok"))
    status = "dry_run" if (ok and args.dry_run) else ("ok" if ok else "error")
    _emit(json_mode=args.json, ok=ok, command="jobs", status=status, data=res, human_text=str(res.get("message") or ""), error=None if ok else str(res.get("error") or ""))
    return 0 if ok else 1


def _cmd_learn(args: argparse.Namespace) -> int:
    from .learning import LearningEngine

    eng = LearningEngine(MemoryStore())
    act = str(args.action or "status").strip().lower()
    items = list(getattr(args, "items", None) or [])
    f_status = str(getattr(args, "filter_status", "") or "").strip().lower() or None

    if act == "status":
        st = eng.status_summary()
        lines = [
            f"Aliases     : pending={st['alias']['pending']} approved={st['alias']['approved']} rejected={st['alias']['rejected']} rolled_back={st['alias']['rolled_back']}",
            f"Patterns    : pending={st['pattern']['pending']} approved={st['pattern']['approved']} rejected={st['pattern']['rejected']} rolled_back={st['pattern']['rolled_back']}",
            f"Failures    : pending={st['failure']['pending']} approved={st['failure']['approved']} rejected={st['failure']['rejected']} rolled_back={st['failure']['rolled_back']}",
            f"Preferences : pending={st['preference']['pending']} approved={st['preference']['approved']} rejected={st['preference']['rejected']} rolled_back={st['preference']['rolled_back']}",
            f"Feedback    : pending={st['feedback']['pending']} approved={st['feedback']['approved']} rejected={st['feedback']['rejected']} rolled_back={st['feedback']['rolled_back']}",
            f"Audit events: {st['audit_events']}",
        ]
        _emit(json_mode=args.json, ok=True, command="learn", status="ok", data=st, human_text="\n".join(lines))
        return 0

    if act == "review":
        q = eng.review_queue(scan_habits_now=True)
        lines = ["Pending Learning Review Queue:"]
        for row in q["pending_aliases"]:
            lines.append(f"  [{row['item_id']}] alias: '{row['normalized_phrase']}' -> '{row['target_command']}' (hits={row['hit_count']})")
        for row in q["pending_patterns"]:
            lines.append(f"  [{row['item_id']}] pattern (x{row['count']}): {' -> '.join(row['sequence'])} [macro={row['suggested_macro']}]")
        for row in q["pending_failures"]:
            ver = "verified" if row["recovery_verified"] else "unverified"
            lines.append(f"  [{row['item_id']}] failure ({row['error_category']} x{row['occurrences']}): {row['command']} | recovery='{row['recovery_command']}' ({ver})")
        for row in q["pending_preferences"]:
            lines.append(f"  [{row['item_id']}] pref {row['pref_type']}.{row['pref_key']} = {row['pref_value']}")
        for row in q["pending_feedback"]:
            lines.append(f"  [{row['item_id']}] feedback ({row['rating']:+d}): {row['task_text']}")
        if len(lines) == 1:
            lines.append("  (No pending learning items.)")
        if q["recent_missed_utterances"]:
            lines.append("Recent missed/unclear voice utterances:")
            for m in q["recent_missed_utterances"][:5]:
                lines.append(f"  - [{m['status']}] {m['utterance']}")
        _emit(json_mode=args.json, ok=True, command="learn", status="ok", data=q, human_text="\n".join(lines))
        return 0

    if act == "corrections":
        prop = getattr(args, "propose", None)
        if prop is not None:
            if len(prop) < 2:
                _emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error='Usage: aero learn corrections --propose "<heard>" "<target>"')
                return 2
            res = eng.propose_correction(prop[0], " ".join(prop[1:]))
            ok = bool(res.get("ok"))
            msg = f"Proposed {res.get('item_id')} ({res.get('status')}). Approve with: aero learn approve {res.get('item_id')}" if ok else ""
            _emit(json_mode=args.json, ok=ok, command="learn", status="ok" if ok else "blocked", data=res, error=None if ok else str(res.get("error") or ""), human_text=msg)
            return 0 if ok else 1
        rows = eng.list_corrections(status=f_status)
        lines = [f"[{r['item_id']}] ({r['status']}) '{r['normalized_phrase']}' -> '{r['target_command']}' (hits={r['hit_count']})" for r in rows] or ["No corrections logged."]
        _emit(json_mode=args.json, ok=True, command="learn", status="ok", data={"items": rows}, human_text="\n".join(lines))
        return 0

    if act == "patterns":
        if getattr(args, "scan", False):
            res = eng.scan_habits()
            rows = res["patterns"]
            human = "\n".join([f"Scanned habits: +{res['created']} new, {res['updated']} updated."] + [f"[{r['item_id']}] ({r['status']}) x{r['count']}: {' -> '.join(r['sequence'])}" for r in rows])
            _emit(json_mode=args.json, ok=True, command="learn", status="ok", data=res, human_text=human)
            return 0
        rows = eng.list_patterns(status=f_status)
        lines = [f"[{r['item_id']}] ({r['status']}) x{r['count']}: {' -> '.join(r['sequence'])} [macro={r['suggested_macro']}]" for r in rows] or ["No habit patterns detected yet."]
        _emit(json_mode=args.json, ok=True, command="learn", status="ok", data={"items": rows}, human_text="\n".join(lines))
        return 0

    if act == "failures":
        from .learning import parse_item_id

        rec = getattr(args, "recover", None)
        ver_id = str(getattr(args, "verify", "") or "").strip()
        if rec is not None:
            res = eng.propose_recovery(rec[0], rec[1])
            ok = bool(res.get("ok"))
            msg = f"Proposed recovery for {res.get('item_id')} (unverified). Verify before approving." if ok else ""
            _emit(json_mode=args.json, ok=ok, command="learn", status="ok" if ok else "error", data=res, error=None if ok else str(res.get("error") or ""), human_text=msg)
            return 0 if ok else 1
        if ver_id:
            res = eng.verify_recovery(ver_id)
            ok = bool(res.get("ok"))
            msg = f"Verified recovery for {res.get('item_id')}. Approve with: aero learn failures approve {res.get('item_id')}" if ok else ""
            _emit(json_mode=args.json, ok=ok, command="learn", status="ok" if ok else "error", data=res, error=None if ok else str(res.get("error") or ""), human_text=msg)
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
            _emit(json_mode=args.json, ok=True, command="learn", status="ok", data={"items": review_rows, "pending_count": len(pending), "recurring_count": len(recurring)}, human_text="\n".join(lines))
            return 0

        if sub == "show":
            if len(items) < 2:
                _emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error="Usage: aero learn failures show <FL-ID>")
                return 2
            det = eng.get_failure_detail(items[1])
            ok = bool(det.get("ok"))
            if not ok:
                _emit(json_mode=args.json, ok=False, command="learn", status="error", data=det, error=str(det.get("error") or ""))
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
            _emit(json_mode=args.json, ok=True, command="learn", status="ok", data=det, human_text="\n".join(lines))
            return 0

        if sub in {"approve", "reject", "undo"}:
            if len(items) < 2:
                _emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error=f"Usage: aero learn failures {sub} <FL-ID>")
                return 2
            fid = items[1]
            itype, _row_id = parse_item_id(fid)
            if itype != "failure":
                _emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error=f"Expected a failure ID like 'FL-1' (got '{fid}').")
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
            _emit(json_mode=args.json, ok=ok, command="learn", status="ok" if ok else "error", data=res, error=None if ok else str(res.get("error") or ""), human_text=msg)
            return 0 if ok else 1

        if sub:
            _emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error=f"Unknown failures action '{sub}'. Use review|show|approve|reject|undo.")
            return 2

        rows = eng.list_failures(status=f_status)
        lines = [
            f"[{r['item_id']}] ({r['status']}) {r['error_category']} x{r['occurrences']} (grp={r.get('group_size', 1)}): "
            f"{r['command']} | recovery='{r['recovery_command']}' "
            f"({'verified' if r['recovery_verified'] else 'unverified'}, S={r['success_count']}/F={r['failure_count']}, conf={r['confidence']:.2f})"
            for r in rows
        ] or ["No failures recorded."]
        _emit(json_mode=args.json, ok=True, command="learn", status="ok", data={"items": rows}, human_text="\n".join(lines))
        return 0

    if act == "preferences":
        prop = getattr(args, "propose", None)
        if prop is not None:
            if len(prop) < 3:
                _emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error="Usage: aero learn preferences --propose <type> <key> <value>")
                return 2
            res = eng.propose_preference(prop[0], prop[1], " ".join(prop[2:]))
            ok = bool(res.get("ok"))
            msg = f"Proposed preference {res.get('item_id')} (pending)." if ok else ""
            _emit(json_mode=args.json, ok=ok, command="learn", status="ok" if ok else "blocked", data=res, error=None if ok else str(res.get("error") or ""), human_text=msg)
            return 0 if ok else 1
        rows = eng.list_preferences(status=f_status)
        lines = [f"[{r['item_id']}] ({r['status']}) {r['pref_type']}.{r['pref_key']} = {r['pref_value']}" for r in rows] or ["No preferences recorded."]
        _emit(json_mode=args.json, ok=True, command="learn", status="ok", data={"items": rows}, human_text="\n".join(lines))
        return 0

    if act == "feedback":
        rate = int(getattr(args, "rate", 0) or 0)
        task_txt = str(getattr(args, "task", "") or "").strip()
        if rate in {-1, 1} and task_txt:
            res = eng.record_feedback(rate, task_txt, note=str(getattr(args, "note", "") or ""))
            ok = bool(res.get("ok"))
            msg = f"Recorded feedback {res.get('item_id')} ({rate:+d}, pending)." if ok else ""
            _emit(json_mode=args.json, ok=ok, command="learn", status="ok" if ok else "blocked", data=res, error=None if ok else str(res.get("error") or ""), human_text=msg)
            return 0 if ok else 1
        rows = eng.list_feedback(status=f_status)
        lines = [f"[{r['item_id']}] ({r['status']}) {r['rating']:+d}: {r['task_text']} {r['note']}".strip() for r in rows] or ["No feedback recorded."]
        _emit(json_mode=args.json, ok=True, command="learn", status="ok", data={"items": rows}, human_text="\n".join(lines))
        return 0

    if act in {"approve", "reject", "undo"}:
        if not items:
            _emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error=f"Usage: aero learn {act} <ID>")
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
        _emit(json_mode=args.json, ok=ok, command="learn", status="ok" if ok else "error", data=res, error=None if ok else str(res.get("error") or ""), human_text=msg)
        return 0 if ok else 1

    if act == "export":
        res = eng.export_learning(out_path=str(getattr(args, "out", "") or "") or None)
        ok = bool(res.get("ok"))
        msg = f"Exported learning snapshot to {res.get('path')}" if (ok and res.get("path")) else (json.dumps(res.get("data", {}), indent=2, ensure_ascii=False) if ok else "")
        _emit(json_mode=args.json, ok=ok, command="learn", status="ok" if ok else "error", data=res, error=None if ok else str(res.get("error") or ""), human_text=msg)
        return 0 if ok else 1

    _emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error=f"Unknown learn action: {act}")
    return 2


def _cmd_office(args: argparse.Namespace) -> int:
    act = args.action
    items = list(getattr(args, "items", None) or [])
    out_name = str(getattr(args, "out", "") or "").strip()

    if act in {"to-xlsx", "summary", "read", "summarize"}:
        from .office_studio import csv_to_xlsx, read_document_text, read_table_summary, summarize_document

        target = " ".join(items).strip()
        if not target:
            _emit(json_mode=args.json, ok=False, command="office", status="usage_error", error=f"Usage: aero office {act} <path>")
            return 2
        if act == "to-xlsx":
            rep = csv_to_xlsx(target, out_name or None, add_summary=not bool(getattr(args, "no_summary", False)))
            human = f"Wrote {rep.get('path')} ({rep.get('rows', 0)} rows, {rep.get('cols', 0)} cols)" if rep.get("ok") else None
        elif act == "summary":
            rep = read_table_summary(target)
            human = json.dumps(rep, indent=2, ensure_ascii=False) if rep.get("ok") else None
        elif act == "read":
            rep = read_document_text(target)
            human = str(rep.get("text") or "") if rep.get("ok") else None
        else:
            rep = summarize_document(
                target,
                brain=(None if args.no_llm else _make_brain(args)),
                reply_lang=str(getattr(args, "lang", "en")),
            )
            human = str(rep.get("summary") or "") if rep.get("ok") else None
        ok = bool(rep.get("ok"))
        _emit(
            json_mode=args.json,
            ok=ok,
            command="office",
            status="ok" if ok else "error",
            data=rep,
            error=None if ok else str(rep.get("error") or "Office operation failed."),
            human_text=human,
        )
        return 0 if ok else 1

    from .office_ops import create_docx, create_pptx, create_xlsx, merge_pdfs, read_pdf

    brain = None if (args.no_llm or args.dry_run) else _make_brain(args)
    if act == "pptx":
        title = " ".join(items).strip() or "Aero Presentation"
        res = create_pptx(title, filename=out_name, brain=brain, dry_run=args.dry_run)
    elif act == "docx":
        title = " ".join(items).strip() or "Aero Document"
        res = create_docx(title, filename=out_name, brain=brain, dry_run=args.dry_run)
    elif act == "xlsx":
        title = " ".join(items).strip() or "Aero Tracker"
        res = create_xlsx(title, filename=out_name, dry_run=args.dry_run)
    elif act == "pdf-read":
        if not items:
            _emit(json_mode=args.json, ok=False, command="office", status="usage_error", error="Usage: aero office pdf-read <file.pdf>")
            return 2
        res = read_pdf(" ".join(items))
    elif act == "pdf-merge":
        if len(items) < 2:
            _emit(json_mode=args.json, ok=False, command="office", status="usage_error", error="Usage: aero office pdf-merge <a.pdf> <b.pdf> [--out merged.pdf]")
            return 2
        res = merge_pdfs(items, filename=out_name or "merged.pdf", dry_run=args.dry_run)
    else:
        _emit(json_mode=args.json, ok=False, command="office", status="usage_error", error=f"Unknown office action: {act}")
        return 2
    ok = bool(res.get("ok"))
    status = "dry_run" if (ok and args.dry_run) else ("ok" if ok else "error")
    _emit(json_mode=args.json, ok=ok, command="office", status=status, data=res, human_text=str(res.get("message") or ""), error=None if ok else str(res.get("message") or ""))
    return 0 if ok else 1


def _cmd_files(args: argparse.Namespace) -> int:
    from .file_ops import execute_file_op

    act = args.action
    items = list(args.items or [])
    src = dst = name = ""
    folder = str(args.folder or "").strip()
    if act == "sort":
        folder = folder or (items[0] if items else "downloads")
    elif act == "mkdir":
        if not items:
            _emit(json_mode=args.json, ok=False, command="files", status="usage_error", error="Usage: aero files mkdir <name> [--folder downloads]")
            return 2
        name = " ".join(items)
        folder = folder or "downloads"
    elif act in {"move", "copy"}:
        if len(items) < 2:
            _emit(json_mode=args.json, ok=False, command="files", status="usage_error", error=f"Usage: aero files {act} <src> <dst>")
            return 2
        src, dst = items[0], items[1]
    elif act == "rename":
        if len(items) < 2:
            _emit(json_mode=args.json, ok=False, command="files", status="usage_error", error="Usage: aero files rename <src> <new_name>")
            return 2
        src, name = items[0], items[1]
    elif act == "trash":
        if not items:
            _emit(json_mode=args.json, ok=False, command="files", status="usage_error", error="Usage: aero files trash <path>")
            return 2
        src = " ".join(items)

    # Preview dry-run never needs confirmation; real mutating ops obey confirm_fn / --yes.
    if not args.dry_run and act in {"sort", "move", "rename", "copy", "trash", "undo"}:
        preview = execute_file_op(act, src=src, dst=dst, name=name, folder=folder, dry_run=True)
        if not preview.get("ok"):
            _emit(json_mode=args.json, ok=False, command="files", status="error", data=preview, error=preview.get("message", "File op failed."))
            return 1
        intent = Intent("file_ops", target=act, confirm=True, raw_text=str(preview.get("message") or f"files {act}"))
        confirm_fn = make_confirm_fn(auto_confirm=args.yes, json_mode=args.json)
        if not confirm_fn(intent):
            _emit(json_mode=args.json, ok=False, command="files", status="cancelled", data=preview, error="Cancelled (confirmation required; pass --yes to approve).")
            return 1

    res = execute_file_op(act, src=src, dst=dst, name=name, folder=folder, dry_run=bool(args.dry_run))
    ok = bool(res.get("ok"))
    status = "dry_run" if args.dry_run and ok else ("ok" if ok else "error")
    _emit(json_mode=args.json, ok=ok, command="files", status=status, data=res, error=None if ok else str(res.get("message")), human_text=str(res.get("message") or ""))
    return 0 if ok else 1


def _parse_kv_vars(raw_vars: list[str]) -> tuple[bool, dict[str, str] | str]:
    out: dict[str, str] = {}
    for pair in raw_vars or []:
        if "=" not in pair:
            return False, f"Invalid --var '{pair}' (expected key=value)."
        k, v = pair.split("=", 1)
        key = k.strip()
        if not key:
            return False, f"Invalid empty variable name in '{pair}'."
        out[key] = v
    return True, out


def _cmd_playbook(args: argparse.Namespace) -> int:
    from .playbooks import ensure_starter_playbooks, load_playbooks, run_playbook

    act = args.action or "list"
    mem = MemoryStore()
    if act == "seed":
        created = ensure_starter_playbooks()
        msg = f"Created starter playbooks: {', '.join(created)}" if created else "All starter playbooks already exist."
        _emit(json_mode=args.json, ok=True, command="playbook", status="ok", data={"created": created}, human_text=msg)
        return 0
    pbs = load_playbooks()
    if act == "list":
        rows = [
            {"name": pb["name"], "description": pb["description"], "triggers": pb["triggers"], "steps": len(pb["steps"]), "requires_confirm": pb["requires_confirm"]}
            for pb in pbs.values()
        ]
        human = "\n".join(
            f"  {r['name']} ({r['steps']} steps{' | confirm' if r['requires_confirm'] else ''}) — {r['description']}"
            for r in rows
        ) if rows else "No playbooks found. Run: aero playbook seed"
        _emit(json_mode=args.json, ok=True, command="playbook", status="ok", data=rows, human_text=human)
        return 0
    name = (args.name or "").strip().lower()
    pb = pbs.get(name)
    if not pb:
        _emit(json_mode=args.json, ok=False, command="playbook", status="not_found", error=f"Playbook '{name}' not found.")
        return 1
    if act == "show":
        _emit(json_mode=args.json, ok=True, command="playbook", status="ok", data=pb, human_text=json.dumps(pb, indent=2, ensure_ascii=False))
        return 0
    ok_kv, parsed_vars = _parse_kv_vars(list(getattr(args, "var", []) or []))
    if not ok_kv or not isinstance(parsed_vars, dict):
        _emit(json_mode=args.json, ok=False, command="playbook", status="usage_error", error=str(parsed_vars))
        return 2
    from aero_core.safety.killswitch import KillSwitch
    from .executor import WindowsExecutor

    brain = _make_brain(args)
    ex = WindowsExecutor(
        overlay=OverlayUI(enabled=False),
        killswitch=KillSwitch(),
        brain=brain,
        memory=mem,
        confirm_fn=make_confirm_fn(auto_confirm=args.yes, json_mode=args.json),
        auto_confirm=bool(args.yes),
    )
    res = run_playbook(
        pb,
        executor=ex,
        memory=mem,
        variables=parsed_vars,
        dry_run=bool(args.dry_run),
        app_context=get_foreground_title(),
    )
    lines = [res["summary"]] + [f"  [{s['step']}] {s['action']} -> {s['status']}: {s['message']}" for s in res.get("steps", [])]
    _emit(
        json_mode=args.json,
        ok=bool(res["ok"]),
        command="playbook",
        status=str(res["status"]),
        data=res,
        error=None if res["ok"] else str(res["summary"]),
        human_text="\n".join(lines),
    )
    return 0 if res["ok"] else 1


def _cmd_inbox(args: argparse.Namespace) -> int:
    from .playbooks import intent_from_action_dict

    act = args.action or "list"
    mem = MemoryStore()
    if act == "list":
        rows = mem.list_approvals(status="all" if args.all else "pending", include_expired=bool(args.all))
        human = "\n".join(
            f"  [{r['id']}] ({r['status']}) {r['source']} — {r['summary']}"
            for r in rows
        ) if rows else "Approval Inbox is empty."
        _emit(json_mode=args.json, ok=True, command="inbox", status="ok", data=rows, human_text=human)
        return 0
    aid = (args.approval_id or "").strip()
    if not aid:
        _emit(json_mode=args.json, ok=False, command="inbox", status="usage_error", error=f"Usage: aero inbox {act} <approval_id>")
        return 2
    if act == "deny":
        ok_d, item, msg = mem.claim_approval(aid, "denied")
        _emit(
            json_mode=args.json,
            ok=ok_d,
            command="inbox",
            status="denied" if ok_d else "error",
            data=item,
            error=None if ok_d else msg,
            human_text=f"Denied approval '{aid}'." if ok_d else None,
        )
        return 0 if ok_d else 1

    # approve: single-consume atomic transition before executing.
    ok_a, item, msg = mem.claim_approval(aid, "approved")
    if not ok_a or item is None:
        _emit(json_mode=args.json, ok=False, command="inbox", status="error", error=msg)
        return 1
    try:
        action_dict = json.loads(str(item["action_json"]))
    except Exception:
        _emit(json_mode=args.json, ok=False, command="inbox", status="invalid", error=f"Corrupt action payload for '{aid}'.")
        return 1
    it = intent_from_action_dict(action_dict)
    if it is None:
        _emit(json_mode=args.json, ok=False, command="inbox", status="invalid", error=f"Disallowed action payload for '{aid}'.")
        return 1

    from aero_core.safety.killswitch import KillSwitch
    from .executor import WindowsExecutor

    brain = _make_brain(args)
    ex = WindowsExecutor(
        overlay=OverlayUI(enabled=False),
        killswitch=KillSwitch(),
        brain=brain,
        memory=mem,
        confirm_fn=make_confirm_fn(auto_confirm=args.yes, json_mode=args.json),
        auto_confirm=bool(args.yes),
    )
    res = ex.run_one(it)
    # WhatsApp draft stays draft-only unless interactively confirmed on stderr.
    extra_msg = ""
    if res.action_taken == "await_send_confirm":
        extra_msg = " (Draft kept in WhatsApp — review and send manually.)"
    _emit(
        json_mode=args.json,
        ok=bool(res.ok),
        command="inbox",
        status="executed" if res.ok else "exec_failed",
        data={"approval_id": aid, "result": _result_dict(res)},
        error=None if res.ok else res.message,
        human_text=(res.message + extra_msg) if res.ok else None,
    )
    return 0 if res.ok else 1


def _cmd_briefing(args: argparse.Namespace) -> int:
    from .briefing import build_briefing

    mem = MemoryStore()
    data = build_briefing(memory=mem, lang=str(getattr(args, "lang", "hinglish")), save=not bool(getattr(args, "no_save", False)))
    if getattr(args, "speak", False) and not getattr(args, "no_speak", False) and not args.json:
        sp = Speaker(enabled=True)
        sp.start()
        try:
            sp.say_sync(data["spoken_summary"], clean=False, lang=data["lang"])
        finally:
            sp.stop()
    human = data["markdown"].rstrip()
    if data.get("saved_path"):
        human += f"\n\nSaved: {data['saved_path']}"
    _emit(json_mode=args.json, ok=True, command="briefing", status="ok", data=data, human_text=human)
    return 0


def _cmd_tray(_args: argparse.Namespace) -> int:
    from .tray import run_tray

    return run_tray()


def _cmd_web(args: argparse.Namespace) -> int:
    from . import cdp_client

    act = args.action or "status"
    port = int(getattr(args, "port", 9222))
    hint = str(getattr(args, "url_hint", "") or "")
    items = list(args.items or [])
    if act == "status":
        targets = cdp_client.probe_cdp(port=port)
        up = targets is not None
        data = {"cdp_up": up, "port": port, "tabs": len(targets or []), "profile": str(cdp_client.DEFAULT_DEBUG_PROFILE_DIR)}
        human = f"CDP 127.0.0.1:{port}: {'UP (' + str(len(targets or [])) + ' tab(s))' if up else 'CLOSED (fallback: UIA/OCR)'}"
        _emit(json_mode=args.json, ok=True, command="web", status="ok" if up else "fallback_uia_ocr", data=data, human_text=human)
        return 0
    if act == "launch":
        url = items[0] if items else "about:blank"
        ok, msg, _ = cdp_client.launch_debug_chrome(url, port=port)
        _emit(json_mode=args.json, ok=ok, command="web", status="ok" if ok else "error", human_text=msg if ok else None, error=None if ok else msg)
        return 0 if ok else 1
    if act == "read":
        res = cdp_client.read_page(url_hint=hint, port=port)
        human = f"{res.get('title')} ({res.get('url')})\n{res.get('text', '')}" if res.get("ok") else None
        _emit(json_mode=args.json, ok=bool(res["ok"]), command="web", status="ok" if res["ok"] else str(res.get("fallback") or "error"), data=res, error=None if res["ok"] else str(res.get("error")), human_text=human)
        return 0 if res["ok"] else 1
    if act == "elements":
        res = cdp_client.list_elements(url_hint=hint, port=port)
        els = res.get("elements") or []
        human = "\n".join(f"  [{e['id']}] <{e['tag']}> {e['label']}" for e in els) if res.get("ok") else None
        _emit(json_mode=args.json, ok=bool(res["ok"]), command="web", status="ok" if res["ok"] else str(res.get("fallback") or "error"), data=res, error=None if res["ok"] else str(res.get("error")), human_text=human)
        return 0 if res["ok"] else 1
    if act == "open":
        if not items:
            _emit(json_mode=args.json, ok=False, command="web", status="usage_error", error="Usage: aero web open <https://url>")
            return 2
        res = cdp_client.navigate(items[0], url_hint=hint, port=port)
        _emit(json_mode=args.json, ok=bool(res["ok"]), command="web", status="ok" if res["ok"] else "error", data=res, error=None if res["ok"] else str(res.get("error")), human_text=f"Navigated to {res.get('url')}" if res.get("ok") else None)
        return 0 if res["ok"] else 1
    if act == "click":
        if not items or not items[0].isdigit():
            _emit(json_mode=args.json, ok=False, command="web", status="usage_error", error="Usage: aero web click <id>")
            return 2
        res = cdp_client.click_element(int(items[0]), url_hint=hint, port=port)
        _emit(json_mode=args.json, ok=bool(res["ok"]), command="web", status="ok" if res["ok"] else "blocked", data=res, error=None if res["ok"] else str(res.get("error")), human_text=f"Clicked [{items[0]}] {res.get('label', '')}" if res.get("ok") else None)
        return 0 if res["ok"] else 1
    if act == "fill":
        if len(items) < 2 or not items[0].isdigit():
            _emit(json_mode=args.json, ok=False, command="web", status="usage_error", error="Usage: aero web fill <id> <text>")
            return 2
        res = cdp_client.fill_element(int(items[0]), " ".join(items[1:]), url_hint=hint, port=port)
        _emit(json_mode=args.json, ok=bool(res["ok"]), command="web", status="ok" if res["ok"] else "blocked", data=res, error=None if res["ok"] else str(res.get("error")), human_text=f"Filled [{items[0]}] ({res.get('length', 0)} chars)" if res.get("ok") else None)
        return 0 if res["ok"] else 1
    return 2


def _cmd_dev(args: argparse.Namespace) -> int:
    from .dev_copilot import explain_error, inspect_repo

    act = args.action or "status"
    items = list(args.items or [])
    if act == "status":
        repo_p = args.repo or (items[0] if items else "")
        res = inspect_repo(repo_p or None)
        if res.get("ok"):
            lines = [f"Repo   : {res['path']}", f"Branch : {res['branch']} (dirty: {res['dirty_count']})"]
            if res["recent_commits"]:
                lines.append("Recent : " + res["recent_commits"][0])
            human = "\n".join(lines)
        else:
            human = None
        _emit(json_mode=args.json, ok=bool(res["ok"]), command="dev", status="ok" if res["ok"] else "error", data=res, error=None if res["ok"] else str(res.get("error")), human_text=human)
        return 0 if res["ok"] else 1
    err_txt = _read_text_input(items, use_stdin=args.stdin)
    if not err_txt:
        _emit(json_mode=args.json, ok=False, command="dev", status="usage_error", error="Usage: aero dev explain <error text> (or --stdin)")
        return 2
    res = explain_error(err_txt, brain=_make_brain(args), repo_path=args.repo or None, lang=str(getattr(args, "lang", "hinglish")))
    _emit(json_mode=args.json, ok=bool(res["ok"]), command="dev", status="ok" if res["ok"] else "error", data=res, error=None if res["ok"] else str(res.get("error")), human_text=res.get("explanation") if res.get("ok") else None)
    return 0 if res["ok"] else 1


def _cmd_resources(args: argparse.Namespace) -> int:
    from . import resources

    snap = resources.get_resource_snapshot()
    summary = resources.format_resource_summary(snap)
    data: dict[str, Any] = {
        "ram_total_mb": snap.ram_total_mb,
        "ram_avail_mb": snap.ram_avail_mb,
        "ram_used_pct": snap.ram_used_pct,
        "commit_avail_mb": snap.commit_avail_mb,
        "vram_total_mb": snap.vram_total_mb,
        "vram_free_mb": snap.vram_free_mb,
        "ts": snap.ts,
        "summary": summary,
    }
    lines = [summary]
    ok = True
    if getattr(args, "unload", False):
        model = (getattr(args, "model", None) or "").strip() or _active_model(_make_brain(args), None)
        unloaded = bool(resources.unload_ollama(model=model))
        data["unload_model"] = model
        data["unloaded"] = unloaded
        ok = unloaded
        lines.append(f"Ollama unload ({model}): {'OK' if unloaded else 'failed'}")
    _emit(
        json_mode=args.json,
        ok=ok,
        command="resources",
        status="ok" if ok else "error",
        data=data,
        error=None if ok else "Failed to unload Ollama model.",
        human_text="\n".join(lines),
    )
    return 0 if ok else 1


def _cmd_audit(args: argparse.Namespace) -> int:
    mem = MemoryStore()
    rows = mem.list_audit(
        limit=max(1, min(500, int(getattr(args, "limit", 30)))),
        action=(getattr(args, "action", "") or None),
        permission=(getattr(args, "permission", None) or None),
    )
    lines = [
        f"  [{r['id']}] {'OK' if r['ok'] else 'FAIL'} {r['permission']} {r['action']} "
        f"{r['target']} ({r['duration_ms']}ms)" + (f" — {r['detail']}" if r.get("detail") else "")
        for r in rows
    ]
    human = "\n".join(lines) if lines else "No audit entries found."
    _emit(json_mode=args.json, ok=True, command="audit", status="ok", data=rows, human_text=human)
    return 0


def _cmd_project(args: argparse.Namespace) -> int:
    mem = MemoryStore()
    act = args.action or "list"
    if act == "list":
        rows = mem.list_projects(limit=20)
        lines = [
            f"  {r['name']} — next: {r['next_step'] or '-'} ({r['summary'] or r['path'] or 'no summary'})"
            for r in rows
        ]
        human = "\n".join(lines) if lines else "No projects saved."
        _emit(json_mode=args.json, ok=True, command="project", status="ok", data=rows, human_text=human)
        return 0
    name = (args.name or "").strip()
    if not name:
        _emit(json_mode=args.json, ok=False, command="project", status="usage_error", error=f"Usage: aero project {act} <name>")
        return 2
    if act == "show":
        proj = mem.get_project(name)
        if proj is None:
            _emit(json_mode=args.json, ok=False, command="project", status="not_found", error=f"Project '{name}' not found.")
            return 1
        _emit(json_mode=args.json, ok=True, command="project", status="ok", data=proj, human_text=json.dumps(proj, indent=2, ensure_ascii=False))
        return 0
    if act == "save":
        ok, msg = mem.upsert_project(
            name,
            path=str(args.path or ""),
            summary=str(args.summary or ""),
            last_task=str(args.last_task or ""),
            next_step=str(args.next_step or ""),
            decisions=args.decision,
            failures=args.failure,
        )
        _emit(json_mode=args.json, ok=ok, command="project", status="ok" if ok else "refused", data={"name": name, "message": msg}, human_text=msg if ok else None, error=None if ok else msg)
        return 0 if ok else 1
    ok, msg = mem.delete_project(name)
    _emit(json_mode=args.json, ok=ok, command="project", status="ok" if ok else "not_found", data={"name": name, "message": msg}, human_text=msg if ok else None, error=None if ok else msg)
    return 0 if ok else 1


def _cmd_search(args: argparse.Namespace) -> int:
    from .planner import universal_search

    query = _read_text_input(list(args.query or []), use_stdin=bool(args.stdin))
    if not query:
        _emit(json_mode=args.json, ok=False, command="search", status="usage_error", error="Usage: aero search <query>")
        return 2
    hits = universal_search(query, memory=MemoryStore(), limit=max(1, min(50, int(getattr(args, "limit", 15)))))
    lines = [
        f"  [{h.get('kind', h.get('source', '?'))}] {h.get('title', '')} — {h.get('path') or h.get('snippet', '')}"
        for h in hits
    ]
    human = "\n".join(lines) if lines else f"No matches for '{query}'."
    _emit(json_mode=args.json, ok=True, command="search", status="ok", data=hits, human_text=human)
    return 0


def _cmd_plan(args: argparse.Namespace) -> int:
    from .planner import create_plan, execute_plan, format_plan_summary

    goal = _read_text_input(list(args.goal or []), use_stdin=bool(args.stdin))
    if not goal:
        _emit(json_mode=args.json, ok=False, command="plan", status="usage_error", error="Usage: aero plan <goal>")
        return 2
    mem = MemoryStore()
    brain = None if args.no_llm else _make_brain(args)
    plan = create_plan(goal, brain=brain, memory=mem, project=str(getattr(args, "project", "") or ""))
    if args.dry_run:
        res = execute_plan(plan, executor=None, memory=mem, dry_run=True, source="cli_plan")
    else:
        from aero_core.safety.killswitch import KillSwitch
        from .executor import WindowsExecutor

        base_confirm = make_confirm_fn(auto_confirm=bool(args.yes), json_mode=bool(args.json))

        def _plan_confirm(step: Any) -> bool:
            it = Intent(
                str(getattr(step, "action", "")),
                target=str(getattr(step, "title", "")),
                confirm=True,
                raw_text=f"{getattr(step, 'id', '')}: {getattr(step, 'title', '')} ({getattr(step, 'action', '')})",
            )
            return base_confirm(it)

        ex = WindowsExecutor(
            overlay=OverlayUI(enabled=False),
            killswitch=KillSwitch(),
            brain=brain or _make_brain(args),
            memory=mem,
            confirm_fn=base_confirm,
            auto_confirm=bool(args.yes),
        )
        res = execute_plan(plan, executor=ex, memory=mem, confirm_fn=_plan_confirm, dry_run=False, source="cli_plan")
    ok = bool(res.get("ok"))
    _emit(
        json_mode=args.json,
        ok=ok,
        command="plan",
        status=str(res.get("status", "ok" if ok else "error")),
        data=res,
        error=None if ok else f"Plan finished with status '{res.get('status')}'.",
        human_text=format_plan_summary(res),
    )
    return 0 if ok else 1


def _cmd_news(args: argparse.Namespace) -> int:
    from .news_research import briefing_news, fetch_google_news, format_news

    query = _read_text_input(list(args.query or []), use_stdin=bool(args.stdin))
    limit = max(1, min(20, int(getattr(args, "limit", 8))))
    if getattr(args, "summarize", False):
        rep = briefing_news(
            query,
            lang=str(getattr(args, "lang", "en")),
            brain=(None if args.no_llm else _make_brain(args)),
            max_items=limit,
        )
    else:
        rep = fetch_google_news(query, lang=str(getattr(args, "lang", "en")), max_items=limit)
    ok = bool(rep.get("ok"))
    _emit(
        json_mode=args.json,
        ok=ok,
        command="news",
        status="ok" if ok else "error",
        data=rep,
        error=None if ok else str(rep.get("error") or "News fetch failed."),
        human_text=format_news(rep) if ok else None,
    )
    return 0 if ok else 1


def _cmd_research(args: argparse.Namespace) -> int:
    from .news_research import deep_research

    topic = _read_text_input(list(args.topic or []), use_stdin=bool(args.stdin))
    if not topic:
        _emit(json_mode=args.json, ok=False, command="research", status="usage_error", error="Usage: aero research <topic>")
        return 2
    save_dir = (Path.home() / "Documents" / "AeroReports") if getattr(args, "save", False) else None
    rep = deep_research(
        topic,
        brain=(None if args.no_llm else _make_brain(args)),
        lang=str(getattr(args, "lang", "en")),
        save_dir=save_dir,
    )
    ok = bool(rep.get("ok"))
    human = str(rep.get("report") or rep.get("markdown") or "")
    if rep.get("report_path"):
        human = (human + f"\n\nSaved: {rep['report_path']}").strip()
    _emit(
        json_mode=args.json,
        ok=ok,
        command="research",
        status="ok" if ok else "error",
        data=rep,
        error=None if ok else str(rep.get("error") or "Research failed."),
        human_text=human if ok else None,
    )
    return 0 if ok else 1


def _cmd_yt(args: argparse.Namespace) -> int:
    from .news_research import summarize_youtube

    target = str(getattr(args, "url_or_id", "") or "").strip()
    if not target and args.stdin:
        target = sys.stdin.read().strip()
    if not target:
        _emit(json_mode=args.json, ok=False, command="yt", status="usage_error", error="Usage: aero yt <url_or_id>")
        return 2
    rep = summarize_youtube(
        target,
        brain=(None if args.no_llm else _make_brain(args)),
        lang=str(getattr(args, "lang", "en")),
    )
    ok = bool(rep.get("ok"))
    human = str(rep.get("summary") or rep.get("text") or "")
    _emit(
        json_mode=args.json,
        ok=ok,
        command="yt",
        status="ok" if ok else "error",
        data=rep,
        error=None if ok else str(rep.get("error") or "YouTube summary failed."),
        human_text=human if ok else None,
    )
    return 0 if ok else 1


def _cmd_clips(args: argparse.Namespace) -> int:
    from .clipboard_history import ClipboardHistory, format_clips

    store = ClipboardHistory()
    act = args.action or "list"
    items = list(args.items or [])
    limit = max(1, min(200, int(getattr(args, "limit", 20))))
    if act == "list":
        rows = store.list_clips(limit=limit)
        _emit(json_mode=args.json, ok=True, command="clips", status="ok", data=rows, human_text=format_clips(rows))
        return 0
    if act == "search":
        q = _read_text_input(items, use_stdin=bool(args.stdin))
        if not q:
            _emit(json_mode=args.json, ok=False, command="clips", status="usage_error", error="Usage: aero clips search <query>")
            return 2
        rows = store.search_clips(q, limit=limit)
        _emit(json_mode=args.json, ok=True, command="clips", status="ok", data=rows, human_text=format_clips(rows))
        return 0
    if act == "save":
        text = _read_text_input(items, use_stdin=bool(args.stdin))
        if not text:
            _emit(json_mode=args.json, ok=False, command="clips", status="usage_error", error="Usage: aero clips save <text>")
            return 2
        ok, msg = store.save_clip(text)
        _emit(json_mode=args.json, ok=ok, command="clips", status="ok" if ok else "refused", data={"message": msg}, human_text=msg if ok else None, error=None if ok else msg)
        return 0 if ok else 1
    if act == "capture":
        ok, msg = store.capture_current_clipboard()
        _emit(json_mode=args.json, ok=ok, command="clips", status="ok" if ok else "error", data={"message": msg}, human_text=msg if ok else None, error=None if ok else msg)
        return 0 if ok else 1
    if act == "delete":
        if not items or not items[0].isdigit():
            _emit(json_mode=args.json, ok=False, command="clips", status="usage_error", error="Usage: aero clips delete <id>")
            return 2
        cid = int(items[0])
        ok = bool(store.delete_clip(cid))
        msg = f"Deleted clip #{cid}." if ok else f"Clip #{cid} not found."
        _emit(json_mode=args.json, ok=ok, command="clips", status="ok" if ok else "not_found", data={"id": cid}, human_text=msg if ok else None, error=None if ok else msg)
        return 0 if ok else 1
    confirm_fn = make_confirm_fn(auto_confirm=bool(args.yes), json_mode=bool(args.json))
    if not confirm_fn(Intent("clips", target="clear", confirm=True, raw_text="clear clipboard history")):
        _emit(json_mode=args.json, ok=False, command="clips", status="cancelled", error="Cancelled (pass --yes to clear clipboard history).")
        return 1
    removed = int(store.clear_clips())
    _emit(json_mode=args.json, ok=True, command="clips", status="ok", data={"deleted": removed}, human_text=f"Cleared {removed} clip(s).")
    return 0


def _dispatch_sync_command(args: argparse.Namespace) -> int:
    cmd = args.command
    if cmd == "ask":
        return _cmd_ask(args)
    if cmd == "mic":
        return _cmd_mic(args)
    if cmd == "memory":
        return _cmd_memory(args)
    if cmd == "contacts":
        return _cmd_contacts(args)
    if cmd == "brain":
        return _cmd_brain(args)
    if cmd == "schedule":
        return _cmd_schedule(args)
    if cmd == "playbook":
        return _cmd_playbook(args)
    if cmd == "inbox":
        return _cmd_inbox(args)
    if cmd == "briefing":
        return _cmd_briefing(args)
    if cmd == "web":
        return _cmd_web(args)
    if cmd == "dev":
        return _cmd_dev(args)
    if cmd == "tray":
        return _cmd_tray(args)
    if cmd == "files":
        return _cmd_files(args)
    if cmd == "office":
        return _cmd_office(args)
    if cmd == "learn":
        return _cmd_learn(args)
    if cmd == "email":
        return _cmd_email(args)
    if cmd == "jobs":
        return _cmd_jobs(args)
    if cmd == "mcp":
        return _cmd_mcp(args)
    if cmd == "resources":
        return _cmd_resources(args)
    if cmd == "audit":
        return _cmd_audit(args)
    if cmd == "project":
        return _cmd_project(args)
    if cmd == "search":
        return _cmd_search(args)
    if cmd == "plan":
        return _cmd_plan(args)
    if cmd == "news":
        return _cmd_news(args)
    if cmd == "research":
        return _cmd_research(args)
    if cmd == "yt":
        return _cmd_yt(args)
    if cmd == "clips":
        return _cmd_clips(args)
    if cmd == "doctor":
        return _cmd_doctor(args)
    if cmd == "status":
        return _cmd_status(args)
    if cmd == "logs":
        return _cmd_logs(args)
    return 2


def main(argv: list[str] | None = None) -> int:
    _configure_utf8()
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    cmd = args.command
    try:
        if cmd is None:
            return asyncio.run(_run_slash_repl(args))
        if cmd == "run":
            return _cmd_run(args)
        if cmd == "goal":
            return _cmd_goal(args)
        if cmd == "voice":
            return _cmd_voice(args, standby=False)
        if cmd == "standby":
            return _cmd_voice(args, standby=True)
        return _dispatch_sync_command(args)
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr, flush=True)
        return 130


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
