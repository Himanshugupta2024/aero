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
    "  /learn [status|review|corrections|patterns|habits [review|show|approve|reject|stats|edit|delete]|failures|preferences|feedback|approve|reject|undo|export]\n"
    "  /email <to> <topic|body> [--subject S] [--gmail]  Draft email (manual send)\n"
    "  /jobs <role> [--location L] [--platform P]  Search jobs | profile | prefill | track\n"
    "  /calendar [today|list|add|done|cancel|conflicts]  Local calendar & conflicts\n"
    "  /dashboard [--port 8787]     Open loopback-only Aero Control Dashboard\n"
    "  /task [goal|list|status|report|pause|resume|cancel|approve|skills]  Mission Engine\n"
    "  /resume [video|list]         Resume yesterday's or last watched video\n"
    "  /bar [--dry-run]             Open floating quick-command bar\n"
    "  /memory [list|add|macro|recall|forget|history]  Manage local memory\n"
    "  /playbook [list|show|run|seed]  Run declarative multi-step playbooks\n"
    "  /inbox [list|approve|deny]   Review queued Approval Inbox items\n"
    "  /briefing                    Show concise read-only morning briefing\n"
    "  /web [status|launch|read|elements|click|fill|open|search]  Dedicated-profile Chrome CDP\n"
    "  /dev [status|explain|project|check|open-error]  Coding copilot (read-only by default)\n"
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

    p_voice = subs.add_parser("voice", help="Run continuous active voice mode or diagnose mic/VAD/STT", parents=[common])
    p_voice.add_argument("action", nargs="?", default="run", choices=("run", "diagnose"))
    p_voice.add_argument("--seconds", type=float, default=3.0, help="Capture window in seconds for 'voice diagnose'")
    p_voice.add_argument("--no-ptt", action="store_true", help="Disable Ctrl+Alt+Space global hotkey")
    p_voice.add_argument("--double-space", action="store_true", help="Enable opt-in Double-Space toggle")

    p_standby = subs.add_parser("standby", help="Run wake-word Standby mode", parents=[common])
    p_standby.add_argument("--startup", action="store_true", help="Exit 0 quietly if already running")
    p_standby.add_argument("--repl-fallback", action="store_true", help="Open REPL if Standby already running")
    p_standby.add_argument("--no-ptt", action="store_true", help="Disable Ctrl+Alt+Space global hotkey")
    p_standby.add_argument("--double-space", action="store_true", help="Enable opt-in Double-Space toggle")

    p_mic = subs.add_parser("mic", help="Inspect or select microphone input", parents=[common])
    p_mic.add_argument("action", nargs="?", default="check", choices=("check", "status", "test", "list", "select", "use", "reset"))
    p_mic.add_argument("spec", nargs="*", help="Device index or name alias for 'use'")

    p_mem = subs.add_parser("memory", help="Manage persistent local SQLite memory", parents=[common])
    p_mem.add_argument("action", nargs="?", default="list", choices=("list", "add", "macro", "recall", "search", "show", "edit", "forget", "export", "history"))
    p_mem.add_argument("items", nargs="*", help="Arguments for memory action")
    p_mem.add_argument("--source", choices=("user_stated", "tool_verified", "inferred"), default="user_stated", help="Trust source tag for add/edit")
    p_mem.add_argument("--ttl-days", type=float, default=None, help="Optional expiration TTL in days for non-user_stated facts")
    p_mem.add_argument("--out", default="", help="Output JSON file path for 'memory export'")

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
        choices=("status", "review", "pending", "suggest", "corrections", "patterns", "habits", "failures", "preferences", "feedback", "approve", "reject", "undo", "export"),
    )
    p_learn.add_argument("items", nargs="*", help="Item ID (AL-1/PT-1/FL-1/PR-1/FB-1) or arguments")
    p_learn.add_argument("--propose", nargs="+", default=None, help="Propose correction (<heard> <target>) or preference (<type> <key> <value>)")
    p_learn.add_argument("--recover", nargs=2, default=None, metavar=("FL_ID", "CMD"), help="Propose recovery command for a failure ID")
    p_learn.add_argument("--verify", default="", metavar="FL_ID", help="Mark a proposed failure recovery as verified")
    p_learn.add_argument("--scan", action="store_true", help="Scan episodes for repeated 3+ habit sequences")
    p_learn.add_argument("--name", default=None, help="New macro name for 'learn habits edit <PT-ID>'")
    p_learn.add_argument("--desc", default=None, help="New description for 'learn habits edit <PT-ID>'")
    p_learn.add_argument("--steps", default=None, help="Semicolon-separated steps for 'learn habits edit <PT-ID>'")
    p_learn.add_argument("--value", default=None, help="New value for 'learn preferences edit <PR-ID>'")
    p_learn.add_argument("--category", default="general", help="Feedback category (accuracy|speed|style|safety|workflow|general)")
    p_learn.add_argument("--ref", default="", help="Optional linked learning ID (AL-N/PT-N/FL-N/PR-N) for feedback")
    p_learn.add_argument("--status", dest="filter_status", default="", choices=("", "pending", "approved", "rejected", "rolled_back"))
    p_learn.add_argument("--rate", type=int, choices=(-1, 1), default=0, help="Explicit feedback rating (+1 or -1)")
    p_learn.add_argument("--task", default="", help="Task text for feedback")
    p_learn.add_argument("--note", default="", help="Optional note for feedback")
    p_learn.add_argument("--out", default="", help="Output JSON path for export")
    p_learn.add_argument("--limit", type=int, default=3, help="Max suggestions for 'learn suggest'")

    p_email = subs.add_parser("email", help="Draft an email via mailto: or Gmail compose (never auto-sends)", parents=[common])
    p_email.add_argument("to", help="Recipient email or saved contact name")
    p_email.add_argument("body", nargs="*", help="Topic or email body text")
    p_email.add_argument("--subject", default="", help="Explicit email subject")
    p_email.add_argument("--gmail", action="store_true", help="Open Gmail web compose draft instead of mailto:")

    p_jobs = subs.add_parser("jobs", help="Search jobs (LinkedIn/Naukri/Indeed), save shortlist, and track applications", parents=[common])
    p_jobs.add_argument("role", nargs="+", help="Job role/keywords, or: profile | prefill | track ...")
    p_jobs.add_argument("--location", default="India", help="Location (default: India)")
    p_jobs.add_argument("--platform", default="", help="Comma-separated: linkedin,naukri,indeed")
    p_jobs.add_argument("--no-open", action="store_true", help="Do not open browser tabs")
    p_jobs.add_argument("--no-save", action="store_true", help="Do not save Markdown shortlist report")
    p_jobs.add_argument("--track", action="store_true", help="Save searched job entries to SQLite tracker")
    p_jobs.add_argument("--company", default="", help="Company name for 'jobs track add'")
    p_jobs.add_argument("--status", default="", help="Status filter/value (shortlisted|applied|interview|offer|rejected|withdrawn)")
    p_jobs.add_argument("--url", default="", help="HTTPS job URL for 'jobs track add'")
    p_jobs.add_argument("--followup", default="", help="Follow-up date YYYY-MM-DD for 'jobs track'")
    p_jobs.add_argument("--notes", default="", help="Notes for 'jobs track'")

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
    p_m_health.add_argument("--timeout", type=float, default=15.0)

    p_res = subs.add_parser("resources", help="Show host RAM/VRAM headroom or unload Ollama", parents=[common])
    p_res.add_argument("--unload", action="store_true", help="Unload active Ollama model (keep_alive=0)")

    p_route = subs.add_parser("route", help="Inspect routing decisions without executing actions", parents=[common])
    p_route.add_argument("action", choices=("debug",), help="Routing diagnostic action")
    p_route.add_argument("query", nargs="+", help="Utterance or command text to diagnose")
    p_route.add_argument("--llm", action="store_true", help="Include LLM-first routing pass (still zero execution)")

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

    p_resv = subs.add_parser("resume", help="Resume yesterday's or last watched video/file", parents=[common])
    p_resv.add_argument("action", nargs="?", default="video", choices=("video", "list"))
    p_resv.add_argument("--yesterday", action="store_true", help="Prefer yesterday's calendar day")
    p_resv.add_argument("--query", default="", help="Optional title keyword filter")
    p_resv.add_argument("--limit", type=int, default=15)

    p_web = subs.add_parser("web", help="Dedicated-profile Chrome CDP actions (UIA/OCR fallback when closed)", parents=[common])
    p_web.add_argument("action", nargs="?", default="status", choices=("status", "launch", "read", "elements", "click", "fill", "open", "search"))
    p_web.add_argument("items", nargs="*", help="Target element ID / URL / site + query / text")
    p_web.add_argument("--port", type=int, default=9222)
    p_web.add_argument("--url-hint", default="")

    p_dev = subs.add_parser("dev", help="Read-only git status, checks, active project, and error copilot", parents=[common])
    p_dev.add_argument("action", nargs="?", default="status", choices=("status", "context", "explain", "project", "check", "open-error"))
    p_dev.add_argument("items", nargs="*", help="Repo path, project args, or error text (or use --stdin)")
    p_dev.add_argument("--repo", default="", help="Optional repo path for git context")
    p_dev.add_argument("--project", default="", help="Optional project name for 'dev context'")
    p_dev.add_argument("--preset", default="status", choices=("status", "diff", "pytest", "unittest", "npm_test"))
    p_dev.add_argument("--lang", choices=("en", "hinglish", "hi"), default="hinglish")

    subs.add_parser("tray", help="Launch zero-bloat Win32 System Tray host", parents=[common])
    subs.add_parser("bar", help="Open lightweight floating quick-command bar (Enter=run, Esc=close)", parents=[common])

    p_doc = subs.add_parser("doctor", help="Run read-only local health checks (--deep for full snapshot)", parents=[common])
    p_doc.add_argument("--deep", action="store_true", help="Include mic variants, Ollama /api/ps, PDH GPU, MCP, failures, and latency")
    p_doc.add_argument("--live", action="store_true", help="With --deep, run live probes on enabled MCP servers")

    p_rep = subs.add_parser("replay", help="Replay sanitized traces offline (zero desktop side effects)", parents=[common])
    p_rep.add_argument("trace_file", nargs="?", default="", help="Optional JSONL/JSON trace file (defaults to built-in 7-class suite)")
    p_rep.add_argument("--export-from", default="", help="Export scrubbed traces from utterances.jsonl")
    p_rep.add_argument("--out", default="", help="Destination JSONL path for --export-from")
    p_rep.add_argument("--only-failures", action="store_true", help="Export only ok=False entries")
    p_rep.add_argument("--limit", type=int, default=50, help="Max entries to export")

    subs.add_parser("status", help="Show compact Aero status snapshot", parents=[common])

    p_int = subs.add_parser("integrations", help="Probe zero-OAuth local app integrations or open safe deep-links", parents=[common])
    p_int.add_argument("action", nargs="?", default="status", choices=("status", "open"))
    p_int.add_argument("name", nargs="?", default="", help="Integration name (vscode, chrome, whatsapp, spotify, explorer, github, notion, linear)")
    p_int.add_argument("--query", default="", help="Optional search/folder argument")

    p_apps = subs.add_parser("apps", help="Inspect cross-app capability & auth readiness registry", parents=[common])
    p_apps.add_argument("action", nargs="?", default="status", choices=("status",))

    p_creds = subs.add_parser("credentials", help="Manage Windows Credential Manager vault bindings & authorization (never shows secrets)", parents=[common])
    p_creds.add_argument("action", nargs="?", default="status", choices=("list", "status", "revoke", "test", "enable", "disable"))
    p_creds.add_argument("binding_id", nargs="?", default="", help="Binding ID for 'revoke'")
    p_creds.add_argument("--delete-secret", action="store_true", help="With 'revoke', also remove the secret from Windows Credential Manager")

    p_task = subs.add_parser("task", help="Aero 3.0 autonomous mission engine (plan, run, pause, resume, approve, cancel, report, skills, artifacts)", parents=[common])
    p_task.add_argument("action", nargs="?", default="list", help="Subcommand (status|list|pause|resume|cancel|approve|report|skills|artifacts) or a natural-language goal")
    p_task.add_argument("items", nargs="*", help="Mission ID or goal words")
    p_task.add_argument("--status", dest="filter_status", default="", help="Optional status filter for 'task list'")
    p_task.add_argument("--step", default="", help="Optional step_id for 'task approve <id>'")
    p_task.add_argument("--replay", action="store_true", help="Zero-side-effect replay simulation")
    p_task.add_argument("--agentic", action="store_true", help="Use bounded observe -> decide -> verify -> reflect loop")
    p_task.add_argument("--budget", choices=("quick", "normal", "long"), default="normal", help="Execution budget profile (quick=60s, normal=600s, long=3600s)")
    p_task.add_argument("--live", action="store_true", help="With 'task skills', probe live reachability")

    p_eval = subs.add_parser("eval", help="Run unified offline routing + visual + safety evaluation suite", parents=[common])
    p_eval.add_argument("--save", action="store_true", help="Save JSON report under ~/.aero/runs/")
    p_eval.add_argument("--baseline", default="", help="Optional baseline JSON path for regression diffing")
    p_eval.add_argument("--with-logs", action="store_true", help="Include aggregate latency summary from utterances.jsonl")

    p_logs = subs.add_parser("logs", help="Tail recent scrubbed logs or summarize voice latency", parents=[common])
    p_logs.add_argument("--source", choices=("utterances", "whisper", "ollama", "runs"), default="utterances")
    p_logs.add_argument("-n", "--lines", type=int, default=20)
    p_logs.add_argument("--latency", action="store_true", help="Summarize p50/p95 voice latency from utterances.jsonl")

    p_cal = subs.add_parser("calendar", help="Smart local calendar (events, conflict detection, briefing sync)", parents=[common])
    p_cal.add_argument("action", nargs="?", default="today", choices=("today", "list", "add", "done", "cancel", "conflicts"))
    p_cal.add_argument("items", nargs="*", help="Event title/time for 'add', or event ID for 'done'/'cancel'")
    p_cal.add_argument("--when", default="", help="Explicit time expression (e.g. 'tomorrow 10am', '2026-12-20 14:30')")
    p_cal.add_argument("--location", default="", help="Optional event location")
    p_cal.add_argument("--notes", default="", help="Optional event notes")
    p_cal.add_argument("--days", type=int, default=14, help="Lookahead window for list/conflicts")
    p_cal.add_argument("--include-done", action="store_true", help="Include done/cancelled events")

    p_dash = subs.add_parser("dashboard", help="Open loopback-only token-gated Aero Control Dashboard", parents=[common])
    p_dash.add_argument("--port", type=int, default=8787, help="Loopback port (default: 8787)")
    p_dash.add_argument("--no-open", action="store_true", help="Do not auto-open the browser")

    p_gaps = subs.add_parser("gaps", help="Inspect and update capability-gap log", parents=[common])
    p_gaps.add_argument("action", nargs="?", default="list", choices=("list", "report", "set"))
    p_gaps.add_argument("gap_id", nargs="?", default="", help="Gap ID for 'set'")
    p_gaps.add_argument("gap_status", nargs="?", default="", help="New status for 'set' (open|planned|built|dismissed)")
    p_gaps.add_argument("--status", dest="filter_status", default="open", choices=("open", "planned", "built", "dismissed", "all"))
    p_gaps.add_argument("--limit", type=int, default=50)
    p_gaps.add_argument("--days", type=int, default=7)

    p_undo = subs.add_parser("undo", help="List or restore pre-mutation restore points", parents=[common])
    p_undo.add_argument("target", nargs="?", default="list", help="'list', 'last', or restore point ID")

    p_trig = subs.add_parser("triggers", help="Inspect trigger watcher, standing_policy.json, and tray autostart", parents=[common])
    p_trig.add_argument("action", nargs="?", default="status", choices=("status", "policy", "tray"))

    p_idx = subs.add_parser("index", help="Build, search, or inspect SQLite FTS5 local file search index", parents=[common])
    p_idx.add_argument("action", nargs="?", default="status", choices=("status", "build", "search"))
    p_idx.add_argument("items", nargs="*", help="Directories for 'build' or search query for 'search'")
    p_idx.add_argument("--ext", default="", help="Optional extension filter for 'search' (e.g. .pdf)")
    p_idx.add_argument("--folder", default="", help="Optional folder prefix filter for 'search'")
    p_idx.add_argument("--limit", type=int, default=15)

    p_mui = subs.add_parser("missions-ui", help="Open loopback-only CSRF-protected live Missions Dashboard", parents=[common])
    p_mui.add_argument("--port", type=int, default=8788, help="Loopback port (default: 8788)")
    p_mui.add_argument("--no-browser", action="store_true", help="Do not auto-open the browser")

    p_prop = subs.add_parser("proposals", help="List, inspect, or review draft-only skill proposals", parents=[common])
    p_prop.add_argument("action", nargs="?", default="list", choices=("list", "show", "review"))
    p_prop.add_argument("proposal_id", nargs="?", default="", help="Proposal ID for 'show' or 'review'")
    p_prop.add_argument("decision", nargs="?", default="", help="Decision for 'review' (approved_for_merge|rejected)")
    p_prop.add_argument("--note", default="", help="Optional review note")
    p_prop.add_argument("--status", dest="filter_status", default="all", choices=("all", "pending_review", "approved_for_merge", "rejected"))

    p_vis = subs.add_parser("vision", help="Local-only continuous desktop perception controls (zero disk/cloud egress)", parents=[common])
    p_vis.add_argument("action", nargs="?", default="status", choices=("targets", "status", "start", "pause", "resume", "stop", "recall"))
    p_vis.add_argument("--window", type=int, default=0, help="Target HWND for window capture (preferred)")
    p_vis.add_argument("--monitor", type=int, default=0, help="Monitor index (1-based) for explicit full-monitor capture")
    p_vis.add_argument("--title", default="", help="Optional expected title substring guard for --window")
    p_vis.add_argument("--fps", type=float, default=12.0, help="Target local capture FPS (0.5-30, default 12)")
    p_vis.add_argument("--seconds", type=float, default=5.0, help="Bounded capture duration in seconds (0.2-60, default 5)")
    p_vis.add_argument("--backend", default="auto", choices=("auto", "mss", "wgc"), help="Capture backend (auto prefers WGC bridge when built)")
    p_vis.add_argument("--perceive", action="store_true", help="Enable UIA-first + local WinRT OCR fallback on ROI change")
    p_vis.add_argument("--remember", action="store_true", help="Opt-in: save scrubbed, non-sensitive UIA/OCR summaries to local SQLite memory (requires --perceive)")
    p_vis.add_argument("--query", default="", help="Optional search query for 'aero vision recall'")
    p_vis.add_argument("--limit", type=int, default=5, help="Max observations returned by 'aero vision recall' (1-20)")

    p_conn = subs.add_parser("connect", help="Preview, apply, inspect, or remove Aero Desktop MCP client configs (backup-first)", parents=[common])
    p_conn.add_argument("target", nargs="?", default="status", help="status|remove|all|codex|claude-code|cursor|antigravity|opencode")
    p_conn.add_argument("client", nargs="?", default="", help="Client name when target is 'remove'")
    p_conn.add_argument("--apply", action="store_true", help="Write backup + updated config (default is read-only preview)")
    p_conn.add_argument("--project", default="", help="Optional project directory for project-local MCP configs")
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
        if router.last_llm_unavailable:
            reason = router.brain.format_unavailable_reason(router.last_reply_lang)
            err = f"[AI unavailable] {reason}"
            log_utterance(
                text, source=src, intents=[], ok=False, status="ai_unavailable",
                message=err, reply_lang=router.last_reply_lang, app=get_foreground_title(),
                path=utterance_log, brain=router.brain,
            )
            _emit(json_mode=json_mode, ok=False, command=command_name, status="ai_unavailable", error=err)
            return 1
        err = f"[Not understood] '{text}'"
        log_utterance(
            text, source=src, intents=[], ok=False, status="not_understood",
            reply_lang=router.last_reply_lang, app=get_foreground_title(),
            path=utterance_log, brain=router.brain,
        )
        _emit(json_mode=json_mode, ok=False, command=command_name, status="not_understood", error=err)
        return 1

    from .router import split_executable_and_clarify

    exec_intents, ask_it, rejected_kinds = split_executable_and_clarify(intents)
    if rejected_kinds:
        print(f"[Validator] Rejected unsupported intent(s): {', '.join(rejected_kinds)}", file=sys.stderr, flush=True)
    if ask_it is not None and not exec_intents:
        question = ask_it.target.strip() or "Could you clarify?"
        if json_mode or not interactive or not getattr(sys.stdin, "isatty", lambda: False)():
            log_utterance(
                text, source=src, intents=[ask_it], ok=False, status="needs_input",
                message=question, reply_lang=router.last_reply_lang,
                app=get_foreground_title(), path=utterance_log, brain=router.brain,
            )
            _emit(
                json_mode=json_mode, ok=False, command=command_name,
                status="needs_input", intents=[ask_it], error=question,
                human_text=f"[Ask] {question}",
            )
            return 1
        # One bounded interactive clarification turn in REPL/TTY (never enters WindowsExecutor).
        print(f"[Ask] {question}", file=sys.stdout, flush=True)
        print("Aero (reply)> ", end="", file=sys.stdout, flush=True)
        try:
            reply = (await asyncio.to_thread(sys.stdin.readline)).strip()
        except (EOFError, KeyboardInterrupt):
            reply = ""
        if not reply or reply.lower() in {"cancel", "nevermind", "skip", "stop", "exit", "quit"}:
            log_utterance(
                text, source=src, intents=[ask_it], ok=False, status="cancelled",
                message=question, reply_lang=router.last_reply_lang,
                app=get_foreground_title(), path=utterance_log, brain=router.brain,
            )
            _emit(json_mode=False, ok=False, command=command_name, status="cancelled", human_text="Cancelled.")
            return 1
        from .router import combine_clarification_reply

        slot = str(ask_it.args.get("slot") or "detail")
        orig = str(ask_it.args.get("original_text") or text)
        merged = combine_clarification_reply(orig, slot, reply)
        re_exec, re_ask, _re_rej = split_executable_and_clarify(await asyncio.to_thread(router.route, merged))
        if not re_exec:
            next_q = re_ask.target.strip() if re_ask else f"Still unclear: '{merged}'"
            log_utterance(
                merged, source=src, intents=[re_ask] if re_ask else [], ok=False, status="needs_input",
                message=next_q, reply_lang=router.last_reply_lang,
                app=get_foreground_title(), path=utterance_log, brain=router.brain,
            )
            _emit(json_mode=False, ok=False, command=command_name, status="needs_input", human_text=f"[Ask] {next_q}")
            return 1
        intents = re_exec
        text = merged
    else:
        intents = exec_intents
        if not intents:
            err = f"[Not understood] '{text}'"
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
    if not standby and getattr(args, "action", "run") == "diagnose":
        from .runner import run_voice_diagnose

        rep = run_voice_diagnose(
            duration_s=float(getattr(args, "seconds", 3.0) or 3.0),
            brain=_make_brain(args),
            json_mode=bool(getattr(args, "json", False)),
        )
        if getattr(args, "json", False):
            _emit(json_mode=True, ok=not rep.get("capture_error"), command="voice diagnose", status="ok" if not rep.get("capture_error") else "error", data=rep)
        return 0 if not rep.get("capture_error") else 1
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
        w_ok, _o_ok = ensure_local_servers()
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
                whisper_ready=w_ok,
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
    if act == "status":
        from .mic_config import inspect_input_selection

        pref = load_preferred_mic()
        info = inspect_input_selection(pref)
        lines = [
            f"Preferred : {info['requested']}",
            f"Resolved  : {info['resolved_label']}",
            f"Host API  : {info['resolved_host'] or 'default'} | Native rate: {info['resolved_native_rate']} Hz",
            f"Fallback  : {'yes (preferred offline)' if info['fallback_to_default'] else 'no'}",
        ]
        _emit(json_mode=args.json, ok=True, command="mic", status="ok", data=info, human_text="\n".join(lines))
        return 0
    if act == "test":
        from .mic_config import run_mic_test

        res = run_mic_test()
        if res.get("ok"):
            fb_note = " [fallback to OS default]" if res.get("fallback_used") else ""
            human = f"Mic test OK: {res['device']}{fb_note} | {res['rate']} Hz | RMS: {res['rms_dbfs']} dBFS"
        else:
            human = None
        _emit(
            json_mode=args.json,
            ok=bool(res.get("ok")),
            command="mic",
            status="ok" if res.get("ok") else "error",
            data=res,
            human_text=human,
            error=None if res.get("ok") else str(res.get("error")),
        )
        return 0 if res.get("ok") else 1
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
    from . import memory_writer

    mem = MemoryStore()
    act = args.action
    items = args.items
    yes = bool(getattr(args, "yes", False))
    src_tag = str(getattr(args, "source", "user_stated") or "user_stated")
    ttl_days = getattr(args, "ttl_days", None)
    ttl_s = (float(ttl_days) * 86400.0) if ttl_days is not None else None
    if act == "list":
        rows = memory_writer.list_facts_detailed(mem, limit=50)
        human = "\n".join(f"  [{r['category']}|{r['source']}:{r['confidence']:.2f}] {r['key']}: {r['value']}" for r in rows) if rows else f"No memory saved ({mem.path})."
        _emit(json_mode=args.json, ok=True, command="memory", status="ok", data=rows, human_text=human)
        return 0
    if act == "search":
        q = " ".join(items).strip()
        if not q:
            _emit(json_mode=args.json, ok=False, command="memory", status="usage_error", error="Usage: aero memory search <query>")
            return 2
        hits = memory_writer.retrieve_relevant(mem, q, limit=12)
        human = "\n".join(f"  [{h['layer']}|{h['source']}|{h['score']:.2f}] {h['title']}: {h['body'][:100]}" for h in hits) if hits else f"No matches for '{q}'."
        _emit(json_mode=args.json, ok=True, command="memory", status="ok", data=hits, human_text=human)
        return 0
    if act == "show":
        k = " ".join(items).strip()
        if not k:
            _emit(json_mode=args.json, ok=False, command="memory", status="usage_error", error="Usage: aero memory show <key>")
            return 2
        rec = memory_writer.get_fact(mem, k)
        if rec is None:
            _emit(json_mode=args.json, ok=False, command="memory", status="not_found", error=f"No memory fact matching '{k}'.")
            return 1
        human = f"[{rec['category']}|{rec['source']}:{rec['confidence']:.2f}] {rec['key']}: {rec['value']}"
        _emit(json_mode=args.json, ok=True, command="memory", status="ok", data=rec, human_text=human)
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
        ok, msg = memory_writer.write_fact(mem, items[0], " ".join(items[1:]), source=src_tag, ttl_s=ttl_s, actor="cli")
        _emit(json_mode=args.json, ok=ok, command="memory", status="ok" if ok else "refused", human_text=msg if ok else None, error=None if ok else msg)
        return 0 if ok else 1
    if act == "edit":
        if len(items) < 2:
            _emit(json_mode=args.json, ok=False, command="memory", status="usage_error", error="Usage: aero memory edit <key> <new_value> [--yes]")
            return 2
        if not yes:
            _emit(json_mode=args.json, ok=False, command="memory", status="confirm_required", error=f"Pass --yes to confirm editing memory key '{items[0]}'.")
            return 2
        ok, msg = memory_writer.edit_fact(mem, items[0], " ".join(items[1:]), source=src_tag, actor="cli")
        _emit(json_mode=args.json, ok=ok, command="memory", status="ok" if ok else "not_found", human_text=msg if ok else None, error=None if ok else msg)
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
            _emit(json_mode=args.json, ok=False, command="memory", status="usage_error", error="Usage: aero memory forget <target|all> [--yes]")
            return 2
        if not yes and not args.json and sys.stdin.isatty():
            ans = input(f"Forget '{target}' and derived entries? [y/N]: ").strip().lower()
            if ans not in {"y", "yes"}:
                _emit(json_mode=False, ok=False, command="memory", status="cancelled", error="Cancelled.")
                return 1
        elif not yes and target.lower() in {"all", "everything", "sab", "all memory", "memory"}:
            _emit(json_mode=args.json, ok=False, command="memory", status="confirm_required", error="Pass --yes to confirm clearing all memory.")
            return 2
        ok, msg, counts = memory_writer.forget_with_derived(mem, target, actor="cli")
        _emit(json_mode=args.json, ok=ok, command="memory", status="ok" if ok else "not_found", data=counts, human_text=msg if ok else None, error=None if ok else msg)
        return 0 if ok else 1
    if act == "export":
        out_raw = str(getattr(args, "out", "") or "").strip()
        res = memory_writer.export_memory(mem, out_path=Path(out_raw) if out_raw else None)
        ok = bool(res.get("ok"))
        human = f"Exported memory to {res.get('path')} ({res.get('counts')})" if out_raw and ok else f"Exported {res.get('counts')}"
        _emit(json_mode=args.json, ok=ok, command="memory", status="ok" if ok else "error", data=res, human_text=human if ok else None, error=None if ok else str(res.get("error")))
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


def _cmd_replay(args: argparse.Namespace) -> int:
    from .trace_replay import (
        builtin_regression_traces,
        export_traces_from_jsonl,
        load_trace_file,
        replay_traces,
    )

    exp_from = str(getattr(args, "export_from", "") or "").strip()
    if exp_from:
        out_path = str(getattr(args, "out", "") or "").strip()
        if not out_path:
            _emit(json_mode=args.json, ok=False, command="replay", status="usage_error", error="Pass --out <path> with --export-from.")
            return 2
        brain = _make_brain(args)
        rep = export_traces_from_jsonl(
            Path(exp_from),
            Path(out_path),
            limit=int(getattr(args, "limit", 50) or 50),
            only_failures=bool(getattr(args, "only_failures", False)),
            secrets=brain._active_secrets(),
        )
        human = f"Exported {rep.get('exported', 0)} scrubbed trace(s) to {rep.get('path')}." if rep.get("ok") else str(rep.get("error"))
        _emit(json_mode=args.json, ok=bool(rep.get("ok")), command="replay", status="ok" if rep.get("ok") else "error", data=rep, human_text=human, error=rep.get("error") or None)
        return 0 if rep.get("ok") else 1

    tf = str(getattr(args, "trace_file", "") or "").strip()
    cases = load_trace_file(Path(tf)) if tf else builtin_regression_traces()
    if not cases:
        _emit(json_mode=args.json, ok=False, command="replay", status="empty", error="No replay cases found.")
        return 1
    summary = replay_traces(cases)
    lines = [f"Offline replay: {summary['passed']}/{summary['total']} passed | side_effects_attempted={summary['side_effects_attempted']}"]
    for c in summary["cases"]:
        mark = "PASS" if c["ok"] else "FAIL"
        lines.append(f"  [{mark}] {c['id']} ({c['category']}): {c['detail']}")
    _emit(
        json_mode=args.json,
        ok=bool(summary["ok"]),
        command="replay",
        status="ok" if summary["ok"] else "failed",
        data=summary,
        human_text="\n".join(lines),
    )
    return 0 if summary["ok"] else 1


def _cmd_doctor(args: argparse.Namespace) -> int:
    import importlib.util

    brain = _make_brain(args)
    cfg = brain.load_config()
    deep = bool(getattr(args, "deep", False))
    live_mcp = bool(getattr(args, "live", False))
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
    from .doc_edit_skills import pdf_capabilities
    from .social_studio import check_linkedin_api_capability
    from .telegram_approval import telegram_status

    _pdf_caps = pdf_capabilities()
    _li_cap = check_linkedin_api_capability()
    _tg_cap = telegram_status()
    _canva_key_set = bool((os.environ.get("CANVA_API_KEY") or "").strip())
    _smtp_ready = all(bool((os.environ.get(k) or "").strip()) for k in ("AERO_SMTP_HOST", "AERO_SMTP_USER", "AERO_SMTP_PASSWORD"))
    _google_tok_present = (DEFAULT_HOME_DIR / "google_token.json").is_file()
    _ocr_missing = [k for k in ("pytesseract", "tesseract_binary", "pymupdf", "pillow") if not _pdf_caps["capabilities"].get(k)]
    feature_readiness: dict[str, Any] = {
        "pdf_ocr": {
            "ready": bool(_pdf_caps.get("ocr_ready")),
            "adapter_mode": "live" if _pdf_caps.get("ocr_ready") else "requires_dep",
            "missing": _ocr_missing,
        },
        "canva_create_asset": {
            "ready": False,
            "adapter_mode": "gated_manual_handoff",
            "api_key_set": _canva_key_set,
            "note": "Canva Connect OAuth export adapter not wired (manual handoff / Pillow fallback).",
        },
        "social_publish": {
            "ready": False,
            "adapter_mode": "gated_manual_handoff",
            "linkedin_env_set": bool(_li_cap.get("api_ready")),
            "missing": list(_li_cap.get("missing") or []),
            "note": "No live HTTP publish call wired (manual handoff / queued confirmation only).",
        },
        "google_workspace": {
            "ready": _google_tok_present,
            "token_present": _google_tok_present,
        },
        "smtp_recruiter_email": {
            "ready": _smtp_ready,
            "missing": [k for k in ("AERO_SMTP_HOST", "AERO_SMTP_USER", "AERO_SMTP_PASSWORD") if not (os.environ.get(k) or "").strip()],
        },
        "telegram_approval": {
            "ready": bool(_tg_cap.get("configured") or _tg_cap.get("ready")),
            "missing": list(_tg_cap.get("missing") or []),
        },
    }
    if not _pdf_caps.get("ocr_ready"):
        warnings.append(f"pdf.ocr unavailable (missing: {', '.join(_ocr_missing)}).")

    data: dict[str, Any] = {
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
        "feature_readiness": feature_readiness,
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
        f"pdf.ocr           : {'OK' if _pdf_caps.get('ocr_ready') else 'MISSING (' + ', '.join(_ocr_missing) + ')'}",
        f"canva.create_asset: manual_handoff (OAuth adapter not wired; key={'set' if _canva_key_set else 'unset'})",
        f"Google OAuth      : {'token present' if _google_tok_present else 'not configured'}",
        f"Recruiter SMTP    : {'configured' if _smtp_ready else 'not configured'}",
        f"Telegram approval : {'configured' if feature_readiness['telegram_approval']['ready'] else 'not configured'}",
    ]
    if deep:
        from . import resources
        from .health_ptt import check_mcp_health
        from .mic_config import inspect_input_selection
        from .voice_metrics import summarize_voice_latency

        snap = resources.get_resource_snapshot(cache_ttl_s=0.0, vram_ttl_s=0.0)
        gpu_procs = resources.probe_gpu_process_memory(limit=8)
        ollama_info = resources.probe_ollama_models_info(cfg.get("ollama_url", _OLLAMA_PROBE_URL))
        mic_info = inspect_input_selection(load_preferred_mic())
        mcp_health = check_mcp_health(live_probe=live_mcp, timeout_s=15.0)
        latency = summarize_voice_latency(DEFAULT_UTTERANCE_LOG, limit=50)
        recent_failures: list[dict[str, Any]] = []
        try:
            mem = MemoryStore()
            for row in mem.list_audit(limit=5, ok=False):
                recent_failures.append(
                    {
                        "action": row.get("action"),
                        "target": scrub_secrets(str(row.get("target") or ""), brain._active_secrets())[:80],
                        "verifier": row.get("verifier"),
                        "detail": scrub_secrets(str(row.get("detail") or ""), brain._active_secrets())[:120],
                    }
                )
        except Exception:
            recent_failures = []
        from . import overlay as _overlay_mod

        _ptr_info = _overlay_mod.get_cursor_info()
        pressure = resources.assess_resource_pressure(snap)
        data["deep"] = {
            "measurement_mode": "live_runtime",
            "voice": {
                "active_mic": mic_info.get("resolved_label") or mic_lbl,
                "host": mic_info.get("resolved_host") or "",
                "native_rate_hz": mic_info.get("resolved_native_rate"),
                "whisper_ok": whisper_ok,
                "groq_key_set": bool(brain.get_key("groq")),
                "gemini_key_set": bool(brain.get_key("gemini")),
                "last_latency": latency,
            },
            "performance": {
                "ram_avail_mb": snap.ram_avail_mb,
                "ram_total_mb": snap.ram_total_mb,
                "commit_avail_mb": snap.commit_avail_mb,
                "vram_free_mb": snap.vram_free_mb,
                "vram_total_mb": snap.vram_total_mb,
                "cpu_pct": pressure.get("cpu_pct"),
                "pressure_level": pressure.get("level"),
                "low_resource_mode": pressure.get("low_resource_mode"),
                "model_mode": cfg["mode"],
                "provider_chain": brain.provider_chain(),
                "cooldowns": brain.active_cooldowns(),
            },
            "pointer": {
                "cursor_visible": bool(_ptr_info.get("cursor_visible", True)),
                "x": int(_ptr_info.get("x", 0)),
                "y": int(_ptr_info.get("y", 0)),
            },
            "execution": {
                "recent_failures": recent_failures,
                "feature_readiness": feature_readiness,
                "fallback_count": latency.get("fallback_count", 0),
                "verification_failed_count": latency.get("verification_failed_count", 0),
            },
            "mic": mic_info,
            "stt": {
                "whisper_ok": whisper_ok,
                "groq_key_set": bool(brain.get_key("groq")),
                "gemini_key_set": bool(brain.get_key("gemini")),
            },
            "providers": {
                "mode": cfg["mode"],
                "chain": brain.provider_chain(),
                "cooldowns": brain.active_cooldowns(),
            },
            "ollama": ollama_info,
            "resources": {
                "summary": resources.format_resource_summary(snap),
                "ram_avail_mb": snap.ram_avail_mb,
                "ram_total_mb": snap.ram_total_mb,
                "commit_avail_mb": snap.commit_avail_mb,
                "vram_free_mb": snap.vram_free_mb,
                "vram_total_mb": snap.vram_total_mb,
                "pressure": pressure,
                "gpu_processes": gpu_procs,
            },
            "mcp": mcp_health,
            "recent_failures": recent_failures,
            "voice_latency": latency,
        }
        lines.extend(
            [
                f"Resources         : {resources.format_resource_summary(snap)}",
                f"Pressure / CPU    : {pressure['level']} (low_resource={pressure['low_resource_mode']}, cpu={pressure['cpu_pct']}%, models={len(pressure['active_model_procs'])})",
                f"Provider chain    : {' -> '.join(brain.provider_chain())}",
                f"Cooldowns         : {brain.active_cooldowns() or 'none'}",
                f"Ollama loaded     : {[m['name'] for m in ollama_info.get('loaded', [])] or 'none'}",
                f"GPU procs (PDH)   : {len(gpu_procs.get('processes', []))} active (ok={gpu_procs.get('ok')})",
                f"Mic host/rate     : {mic_info.get('resolved_host') or '?'} / {mic_info.get('resolved_native_rate')} Hz (variants={len(mic_info.get('variants', []))})",
                f"Pointer           : visible={_ptr_info.get('cursor_visible')} pos=({_ptr_info.get('x')},{_ptr_info.get('y')})",
                f"MCP servers       : {len(mcp_health) if isinstance(mcp_health, list) else mcp_health.get('total', '?')} (live={live_mcp})",
                f"Voice latency p50 : stt={latency['stt_p50_ms']}ms route={latency['route_p50_ms']}ms tts1={latency['tts_first_p50_ms']}ms total={latency['total_p50_ms']}ms (n={latency['count']}, fallbacks={latency.get('fallback_count', 0)}, verify_fail={latency.get('verification_failed_count', 0)})",
                f"Recent failures   : {len(recent_failures)}",
            ]
        )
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
    """Read RAM and pagefile/commit headroom via shared resources.get_resource_snapshot()."""
    from .resources import get_resource_snapshot

    snap = get_resource_snapshot(cache_ttl_s=0.0, vram_ttl_s=15.0)
    if snap.ram_total_mb <= 0:
        return {}
    return {
        "ram_free_mb": float(snap.ram_avail_mb),
        "ram_total_mb": float(snap.ram_total_mb),
        "commit_free_mb": float(snap.commit_avail_mb),
        "commit_total_mb": 0.0,
    }


def _vram_headroom() -> dict[str, Any]:
    """Read NVIDIA GPU VRAM via shared resources.get_resource_snapshot()."""
    from .resources import get_resource_snapshot

    snap = get_resource_snapshot(cache_ttl_s=5.0, vram_ttl_s=0.0)
    if snap.vram_total_mb is None or snap.vram_free_mb is None:
        return {}
    return {"gpu": "NVIDIA GPU", "vram_free_mb": int(snap.vram_free_mb), "vram_total_mb": int(snap.vram_total_mb)}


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
    from .learning import LearningEngine
    from .runner import load_voice_settings
    v_cfg = load_voice_settings()
    learn_st = LearningEngine(mem).status_summary()
    learn_pending = sum(learn_st[k]["pending"] for k in ("alias", "pattern", "failure", "preference", "feedback"))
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
        "learning": {
            "pending": learn_pending,
            "outdated_habits": learn_st["outdated_habits"],
            "recurring_failures": learn_st["recurring_failures"],
            "verified_fixes": learn_st["verified_fixes"],
        },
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
            f"Learning  : {learn_pending} pending, {learn_st['outdated_habits']} outdated habits, {learn_st['recurring_failures']} recurring failures, {learn_st['verified_fixes']} verified fixes",
            f"AI OS     : {len(playbooks_map)} playbooks, {len(pending_approvals)} pending approvals, {len(active_timers)} timers",
            f"Contacts  : {len(contacts)}",
            f"Schedules : {len(schedules)}",
            f"Last log  : {last_u.get('dt', 'none')} ({last_u.get('status', '-')})",
        ]
    )
    _emit(json_mode=args.json, ok=True, command="status", status="ok", data=data, human_text=human)
    return 0


def _cmd_logs(args: argparse.Namespace) -> int:
    if getattr(args, "latency", False):
        from .voice_metrics import summarize_voice_latency

        lim = max(1, min(500, int(args.lines) if int(args.lines) != 20 else 50))
        summary = summarize_voice_latency(DEFAULT_UTTERANCE_LOG, limit=lim)
        human = (
            f"Voice Latency Summary (n={summary['count']}, barge_in={summary['barge_in_count']}):\n"
            f"  STT p50/p95   : {summary['stt_p50_ms']} / {summary['stt_p95_ms']} ms\n"
            f"  Route p50     : {summary['route_p50_ms']} ms\n"
            f"  Exec p50      : {summary['exec_p50_ms']} ms\n"
            f"  TTS 1st p50   : {summary['tts_first_p50_ms']} ms\n"
            f"  Total p50/p95 : {summary['total_p50_ms']} / {summary['total_p95_ms']} ms\n"
            f"  Providers     : {summary['providers'] or 'none'}"
        )
        _emit(json_mode=args.json, ok=True, command="logs", status="ok", data=summary, human_text=human)
        return 0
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
        "mic", "brain", "mcp", "files", "office", "learn", "email", "jobs", "calendar", "dashboard", "task", "resume", "bar", "memory", "contacts",
        "schedule", "playbook", "inbox", "briefing", "web", "dev", "doctor", "replay",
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


def _cmd_resume(args: argparse.Namespace) -> int:
    import webbrowser
    from .watch_history import resolve_resume_video

    mem = MemoryStore()
    act = str(getattr(args, "action", "video") or "video").strip().lower()
    if act == "list":
        rows = mem.list_watch_history(limit=max(1, min(100, int(getattr(args, "limit", 15)))))
        lines = [
            f"  [{r['id']}] ({r['kind']}, {r['position_sec']}s) {r['title']} -> {r['target']}"
            for r in rows
        ]
        human = "\n".join(lines) if lines else "No watch history recorded yet."
        _emit(json_mode=args.json, ok=True, command="resume", status="ok", data={"items": rows}, human_text=human)
        return 0
    day_off = 1 if getattr(args, "yesterday", False) else None
    q = str(getattr(args, "query", "") or "").strip()
    res = resolve_resume_video(mem, day_offset=day_off, query=q)
    if not res.get("ok"):
        _emit(json_mode=args.json, ok=False, command="resume", status="not_found", data=res, error=str(res.get("error") or "No video found."))
        return 1
    tgt = str(res["target"])
    if not args.dry_run:
        try:
            if tgt.lower().startswith(("http://", "https://")):
                webbrowser.open_new_tab(tgt)
            else:
                os.startfile(tgt)  # noqa: S606
        except Exception as exc:
            _emit(json_mode=args.json, ok=False, command="resume", status="error", data=res, error=str(exc))
            return 1
    verb = "Would resume" if args.dry_run else "Resumed"
    human = f"{verb} '{res['title']}' ({res.get('note', '')}) -> {tgt}"
    _emit(json_mode=args.json, ok=True, command="resume", status="dry_run" if args.dry_run else "ok", data=res, human_text=human)
    return 0


def _cmd_jobs(args: argparse.Namespace) -> int:
    from .job_assistant import load_candidate_profile, prepare_job_application, save_candidate_profile, search_jobs

    toks = [str(t) for t in (args.role or [])]
    first = toks[0].strip().lower() if toks else ""
    if first == "profile":
        sub = toks[1].strip().lower() if len(toks) > 1 else "show"
        if sub == "show":
            prof = load_candidate_profile()
            lines = [f"  {k}: {v or '(not set)'}" for k, v in prof.items()]
            _emit(json_mode=args.json, ok=True, command="jobs", status="ok", data={"profile": prof}, human_text="\n".join(lines))
            return 0
        if sub == "init":
            prof = load_candidate_profile()
            res = save_candidate_profile({k: v for k, v in prof.items()})
            _emit(json_mode=args.json, ok=bool(res.get("ok")), command="jobs", status="ok" if res.get("ok") else "error", data=res, human_text=f"Initialized profile: {res.get('path')}" if res.get("ok") else None, error=None if res.get("ok") else str(res.get("error")))
            return 0 if res.get("ok") else 1
        if sub == "set":
            updates: dict[str, str] = {}
            for pair in toks[2:]:
                if "=" not in pair:
                    _emit(json_mode=args.json, ok=False, command="jobs", status="usage_error", error="Usage: aero jobs profile set key=value ...")
                    return 2
                k, v = pair.split("=", 1)
                updates[k.strip()] = v.strip()
            if not updates:
                _emit(json_mode=args.json, ok=False, command="jobs", status="usage_error", error="Usage: aero jobs profile set key=value ...")
                return 2
            res = save_candidate_profile(updates)
            _emit(json_mode=args.json, ok=bool(res.get("ok")), command="jobs", status="ok" if res.get("ok") else "blocked", data=res, human_text=f"Updated profile ({', '.join(updates.keys())})." if res.get("ok") else None, error=None if res.get("ok") else str(res.get("error")))
            return 0 if res.get("ok") else 1
        _emit(json_mode=args.json, ok=False, command="jobs", status="usage_error", error="Usage: aero jobs profile [show|init|set key=value]")
        return 2

    if first == "prefill":
        raw_p = str(getattr(args, "platform", "") or "").strip()
        hint = (raw_p.split(",")[0].strip().lower() if raw_p else (toks[1].strip().lower() if len(toks) > 1 else "linkedin"))
        res = prepare_job_application(url_hint=hint, dry_run=bool(args.dry_run))
        ok = bool(res.get("ok"))
        st = "dry_run" if (ok and args.dry_run) else str(res.get("status") or ("ok" if ok else "error"))
        _emit(json_mode=args.json, ok=ok, command="jobs", status=st, data=res, human_text=str(res.get("message") or ""), error=None if ok else str(res.get("message") or res.get("error") or ""))
        return 0 if ok else 1

    if first == "autoapply":
        from .auto_apply_engine import build_auto_apply_reports, run_auto_apply_cycle
        from .auto_apply_policy import disable_auto_apply, load_auto_apply_policy, save_auto_apply_policy, set_auto_apply_paused

        mem = MemoryStore()
        sub = toks[1].strip().lower() if len(toks) > 1 else "status"
        if sub in {"status", "report"}:
            rep = build_auto_apply_reports(mem)
            m = rep.get("metrics") or {}
            p = rep.get("policy") or {}
            txt = (
                f"AutoApply: enabled={p.get('enabled')} paused={p.get('paused')} standing_auth={p.get('standing_auth_enabled')} "
                f"cap={m.get('submitted_today', 0)}/{p.get('max_daily_applications', 10)}\n"
                f"  discovered={m.get('jobs_discovered', 0)} shortlisted={m.get('jobs_shortlisted', 0)} "
                f"prepared={m.get('applications_prepared', 0)} submitted={m.get('applications_submitted', 0)} "
                f"delivered={m.get('applications_delivered', 0)} confirmed={m.get('applications_confirmed', 0)} "
                f"recruiter_emails={m.get('recruiter_emails_sent', 0)} failed={m.get('failed_applications', 0)} "
                f"interviews={m.get('interview_invitations', 0)}"
            )
            _emit(json_mode=args.json, ok=True, command="jobs", status="ok", data=rep, human_text=txt)
            return 0
        if sub == "policy":
            pol = load_auto_apply_policy()
            lines = [f"  {k}: {v}" for k, v in pol.items()]
            _emit(json_mode=args.json, ok=True, command="jobs", status="ok", data={"policy": pol}, human_text="\n".join(lines))
            return 0
        if sub == "set":
            updates: dict[str, Any] = {}
            for pair in toks[2:]:
                if "=" not in pair:
                    _emit(json_mode=args.json, ok=False, command="jobs", status="usage_error", error="Usage: aero jobs autoapply set key=value ...")
                    return 2
                k, v = pair.split("=", 1)
                updates[k.strip()] = v.strip()
            if not updates:
                _emit(json_mode=args.json, ok=False, command="jobs", status="usage_error", error="Usage: aero jobs autoapply set key=value ...")
                return 2
            res = save_auto_apply_policy(updates)
            _emit(json_mode=args.json, ok=bool(res.get("ok")), command="jobs", status="ok" if res.get("ok") else "blocked", data=res, human_text=f"Updated AutoApply policy (hash={res.get('policy_hash')})." if res.get("ok") else None, error=None if res.get("ok") else str(res.get("error")))
            return 0 if res.get("ok") else 1
        if sub == "enable":
            res = save_auto_apply_policy({"enabled": True, "paused": False, "standing_auth_enabled": True})
            _emit(json_mode=args.json, ok=bool(res.get("ok")), command="jobs", status="ok" if res.get("ok") else "error", data=res, human_text="AutoApply enabled with standing authorization on permitted channels." if res.get("ok") else None, error=None if res.get("ok") else str(res.get("error")))
            return 0 if res.get("ok") else 1
        if sub == "pause":
            res = set_auto_apply_paused(True)
            _emit(json_mode=args.json, ok=bool(res.get("ok")), command="jobs", status="ok" if res.get("ok") else "error", data=res, human_text="AutoApply paused immediately.")
            return 0 if res.get("ok") else 1
        if sub == "resume":
            res = set_auto_apply_paused(False)
            _emit(json_mode=args.json, ok=bool(res.get("ok")), command="jobs", status="ok" if res.get("ok") else "error", data=res, human_text="AutoApply resumed.")
            return 0 if res.get("ok") else 1
        if sub == "disable":
            res = disable_auto_apply()
            _emit(json_mode=args.json, ok=bool(res.get("ok")), command="jobs", status="ok" if res.get("ok") else "error", data=res, human_text="AutoApply disabled immediately.")
            return 0 if res.get("ok") else 1
        if sub == "audit":
            rows = mem.list_application_audit(limit=50)
            lines = [f"  [{r['day_key']}] {r['state']} {r['company']} — {r['role']} ({r['channel']}) ref={r['confirmation_id'] or r['message_id'] or '-'}" for r in rows]
            _emit(json_mode=args.json, ok=True, command="jobs", status="ok", data={"audit": rows}, human_text="\n".join(lines) if lines else "No application audit entries yet.")
            return 0
        if sub == "run":
            jobs = mem.list_discovered_jobs(limit=50)
            res = run_auto_apply_cycle(jobs, memory=mem, dry_run=bool(args.dry_run))
            c = res.get("counts") or {}
            txt = f"AutoApply cycle ({'dry-run' if args.dry_run else 'live'}): prepared={c.get('prepared', 0)} submitted={c.get('submitted', 0)} delivered={c.get('delivered', 0)} confirmed={c.get('confirmed', 0)} failed={c.get('failed', 0)} blocked_policy={c.get('blocked_policy', 0)} blocked_scam={c.get('blocked_scam', 0)}"
            _emit(json_mode=args.json, ok=True, command="jobs", status="dry_run" if args.dry_run else "ok", data=res, human_text=txt)
            return 0
        _emit(json_mode=args.json, ok=False, command="jobs", status="usage_error", error="Usage: aero jobs autoapply [status|policy|set key=val|enable|pause|resume|disable|run|audit|report]")
        return 2

    if first == "track":
        import datetime as _dt
        from .job_assistant import format_job_stats, format_job_tracker_table

        mem = MemoryStore()
        sub = toks[1].strip().lower() if len(toks) > 1 else "list"
        raw_fu = str(getattr(args, "followup", "") or "").strip()
        fu_ts: float | None = None
        if raw_fu:
            try:
                fu_ts = _dt.datetime.strptime(raw_fu, "%Y-%m-%d").timestamp()
            except ValueError:
                _emit(json_mode=args.json, ok=False, command="jobs", status="usage_error", error="Invalid --followup date (use YYYY-MM-DD).")
                return 2
        if sub == "stats":
            st = mem.job_application_stats()
            _emit(json_mode=args.json, ok=True, command="jobs", status="ok", data=st, human_text=format_job_stats(st))
            return 0
        if sub == "followup":
            due_rows = mem.list_job_applications(due_before=_dt.datetime.now().timestamp(), limit=50)
            _emit(json_mode=args.json, ok=True, command="jobs", status="ok", data={"applications": due_rows}, human_text=format_job_tracker_table(due_rows) if due_rows else "No overdue job follow-ups.")
            return 0
        if sub == "add":
            comp = str(getattr(args, "company", "") or "").strip()
            r_txt = " ".join(toks[2:]).strip()
            if not comp or not r_txt:
                _emit(json_mode=args.json, ok=False, command="jobs", status="usage_error", error="Usage: aero jobs track add <role> --company <name> [--status shortlisted] [--url https://...] [--followup YYYY-MM-DD]")
                return 2
            st_val = str(getattr(args, "status", "") or "shortlisted").strip().lower()
            plat_val = str(getattr(args, "platform", "") or "").strip()
            ok, jid, msg = mem.upsert_job_application(
                comp,
                r_txt,
                location=str(getattr(args, "location", "") or ""),
                platform=plat_val,
                url=str(getattr(args, "url", "") or ""),
                status=st_val,
                next_followup_ts=fu_ts,
                notes=str(getattr(args, "notes", "") or ""),
            )
            _emit(json_mode=args.json, ok=ok, command="jobs", status="ok" if ok else "error", data={"id": jid, "message": msg}, human_text=msg if ok else None, error=None if ok else msg)
            return 0 if ok else 1
        if sub == "update":
            if len(toks) < 3 or not toks[2].isdigit():
                _emit(json_mode=args.json, ok=False, command="jobs", status="usage_error", error="Usage: aero jobs track update <id> --status <status> [--followup YYYY-MM-DD] [--notes ...]")
                return 2
            st_val = str(getattr(args, "status", "") or "").strip().lower()
            if not st_val:
                _emit(json_mode=args.json, ok=False, command="jobs", status="usage_error", error="Pass --status (shortlisted|applied|interview|offer|rejected|withdrawn).")
                return 2
            notes_arg = str(getattr(args, "notes", "") or "")
            ok, msg = mem.update_job_status(int(toks[2]), st_val, next_followup_ts=fu_ts, notes=notes_arg if notes_arg else None)
            _emit(json_mode=args.json, ok=ok, command="jobs", status="ok" if ok else "error", data={"id": int(toks[2]), "status": st_val}, human_text=msg if ok else None, error=None if ok else msg)
            return 0 if ok else 1
        if sub == "list":
            st_flt = str(getattr(args, "status", "") or "").strip().lower() or None
            rows = mem.list_job_applications(status=st_flt, limit=50)
            _emit(json_mode=args.json, ok=True, command="jobs", status="ok", data={"applications": rows}, human_text=format_job_tracker_table(rows))
            return 0
        _emit(json_mode=args.json, ok=False, command="jobs", status="usage_error", error="Usage: aero jobs track [list|add|update|followup|stats]")
        return 2

    role = " ".join(toks).strip()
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
    if ok and bool(getattr(args, "track", False)) and not args.dry_run:
        mem = MemoryStore()
        for entry in (res.get("urls") or [])[:5]:
            if isinstance(entry, dict) and entry.get("url"):
                mem.upsert_job_application(
                    f"{entry.get('platform', 'search').title()} Search",
                    role,
                    location=loc,
                    platform=str(entry.get("platform") or ""),
                    url=str(entry.get("url") or ""),
                    status="shortlisted",
                )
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
        _emit(json_mode=args.json, ok=True, command="learn", status="ok", data=st, human_text="\n".join(lines))
        return 0

    if act == "suggest":
        from .recommendations import generate_recommendations

        recs = generate_recommendations(memory=eng.memory, limit=int(getattr(args, "limit", 3) or 3))
        lines = [
            f"  [{r['kind']}] {r['title']} — {r['reason']} (run: {r['command_hint']})"
            for r in recs
        ] if recs else ["No proactive suggestions right now."]
        _emit(json_mode=args.json, ok=True, command="learn", status="ok", data=recs, human_text="\n".join(lines))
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
        _emit(json_mode=args.json, ok=True, command="learn", status="ok", data=q, human_text="\n".join(lines))
        return 0

    if act == "corrections":
        from .learning import parse_item_id

        prop = getattr(args, "propose", None)
        if prop is not None:
            if len(prop) < 2:
                _emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error='Usage: aero learn corrections --propose "<heard>" "<target>"')
                return 2
            res = eng.propose_correction(prop[0], " ".join(prop[1:]))
            ok = bool(res.get("ok"))
            msg = f"Proposed {res.get('item_id')} ({res.get('status')}). Approve with: aero learn corrections approve {res.get('item_id')}" if ok else ""
            _emit(json_mode=args.json, ok=ok, command="learn", status="ok" if ok else "blocked", data=res, error=None if ok else str(res.get("error") or ""), human_text=msg)
            return 0 if ok else 1

        sub = items[0].strip().lower() if items else ""
        if sub == "review":
            pending = eng.list_corrections(status="pending", limit=50)
            lines = ["Correction Review Queue:"] + [
                f"  [{r['item_id']}] '{r['normalized_phrase']}' -> '{r['target_command']}' (hits={r['hit_count']})" for r in pending
            ]
            if len(lines) == 1:
                lines.append("  (No pending corrections.)")
            _emit(json_mode=args.json, ok=True, command="learn", status="ok", data={"items": pending}, human_text="\n".join(lines))
            return 0

        if sub == "show":
            if len(items) < 2:
                _emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error="Usage: aero learn corrections show <AL-ID>")
                return 2
            det = eng.get_correction_detail(items[1])
            ok = bool(det.get("ok"))
            if not ok:
                _emit(json_mode=args.json, ok=False, command="learn", status="error", data=det, error=str(det.get("error") or ""))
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
            _emit(json_mode=args.json, ok=True, command="learn", status="ok", data=det, human_text="\n".join(lines))
            return 0

        if sub == "edit":
            if len(items) < 2:
                _emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error="Usage: aero learn corrections edit <AL-ID> --value '<target>'")
                return 2
            res = eng.edit_correction(items[1], target_command=getattr(args, "value", None))
            ok = bool(res.get("ok"))
            msg = f"Updated {res.get('item_id')} (pending approval)." if ok else ""
            _emit(json_mode=args.json, ok=ok, command="learn", status="ok" if ok else "error", data=res, error=None if ok else str(res.get("error") or ""), human_text=msg)
            return 0 if ok else 1

        if sub in {"approve", "reject", "undo", "delete"}:
            if len(items) < 2:
                _emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error=f"Usage: aero learn corrections {sub} <AL-ID>")
                return 2
            al_id = items[1]
            itype, _row_id = parse_item_id(al_id)
            if itype != "alias":
                _emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error=f"Expected an alias ID like 'AL-1' (got '{al_id}').")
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
            _emit(json_mode=args.json, ok=ok, command="learn", status="ok" if ok else "error", data=res, error=None if ok else str(res.get("error") or ""), human_text=msg)
            return 0 if ok else 1

        if sub:
            _emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error=f"Unknown corrections action '{sub}'. Use review|show|edit|approve|reject|undo|delete.")
            return 2

        rows = eng.list_corrections(status=f_status)
        lines = [f"[{r['item_id']}] ({r['status']}) '{r['normalized_phrase']}' -> '{r['target_command']}' (hits={r['hit_count']})" for r in rows] or ["No corrections logged."]
        _emit(json_mode=args.json, ok=True, command="learn", status="ok", data={"items": rows}, human_text="\n".join(lines))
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
            _emit(json_mode=args.json, ok=True, command="learn", status="ok", data=res, human_text=human)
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
            _emit(json_mode=args.json, ok=True, command="learn", status="ok", data={"items": review_rows, "pending_count": len(pending), "outdated_count": len(outdated)}, human_text="\n".join(lines))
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
            _emit(json_mode=args.json, ok=True, command="learn", status="ok", data=st, human_text="\n".join(lines))
            return 0

        if sub == "show":
            if len(items) < 2:
                _emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error="Usage: aero learn habits show <PT-ID>")
                return 2
            det = eng.get_habit_detail(items[1])
            ok = bool(det.get("ok"))
            if not ok:
                _emit(json_mode=args.json, ok=False, command="learn", status="error", data=det, error=str(det.get("error") or ""))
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
            _emit(json_mode=args.json, ok=True, command="learn", status="ok", data=det, human_text="\n".join(lines))
            return 0

        if sub == "edit":
            if len(items) < 2:
                _emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error="Usage: aero learn habits edit <PT-ID> [--name N] [--desc D] [--steps 's1 ; s2']")
                return 2
            raw_steps = getattr(args, "steps", None)
            step_list = [s.strip() for s in str(raw_steps).split(";") if s.strip()] if raw_steps is not None else None
            res = eng.edit_habit(items[1], name=getattr(args, "name", None), description=getattr(args, "desc", None), steps=step_list)
            ok = bool(res.get("ok"))
            msg = f"Updated {res.get('item_id')} (pending approval)." if ok else ""
            _emit(json_mode=args.json, ok=ok, command="learn", status="ok" if ok else "error", data=res, error=None if ok else str(res.get("error") or ""), human_text=msg)
            return 0 if ok else 1

        if sub in {"approve", "reject", "delete"}:
            if len(items) < 2:
                _emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error=f"Usage: aero learn habits {sub} <PT-ID>")
                return 2
            pid = items[1]
            itype, _row_id = parse_item_id(pid)
            if itype != "pattern":
                _emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error=f"Expected a habit ID like 'PT-1' (got '{pid}').")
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
            _emit(json_mode=args.json, ok=ok, command="learn", status="ok" if ok else "error", data=res, error=None if ok else str(res.get("error") or ""), human_text=msg)
            return 0 if ok else 1

        if sub:
            _emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error=f"Unknown habits action '{sub}'. Use review|show|approve|reject|stats|edit|delete.")
            return 2

        rows = eng.list_patterns(status=f_status)
        lines = [
            f"[{r['item_id']}] ({r['status']}) [{r.get('workflow_group', 'general')}] {r['suggested_macro']} x{r['count']} "
            f"(runs={r['exec_count']}, S={r['success_count']}/F={r['failure_count']}): {' -> '.join(r['sequence'])}"
            + (f" [OUTDATED: {r['outdated_reason']}]" if r.get("outdated") else "")
            for r in rows
        ] or ["No habits detected yet. Run: aero learn habits --scan"]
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
        from .learning import parse_item_id

        prop = getattr(args, "propose", None)
        if prop is not None:
            if len(prop) < 3:
                _emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error="Usage: aero learn preferences --propose <type> <key> <value>")
                return 2
            res = eng.propose_preference(
                prop[0], prop[1], " ".join(prop[2:]),
                description=str(getattr(args, "desc", None) or ""),
                reason=str(getattr(args, "note", "") or ""),
            )
            ok = bool(res.get("ok"))
            msg = f"Proposed preference {res.get('item_id')} (pending)." if ok else ""
            _emit(json_mode=args.json, ok=ok, command="learn", status="ok" if ok else "blocked", data=res, error=None if ok else str(res.get("error") or ""), human_text=msg)
            return 0 if ok else 1

        sub = items[0].strip().lower() if items else ""
        if sub == "review":
            pending = eng.list_preferences(status="pending", limit=50)
            lines = ["Preference Review Queue:"]
            for r in pending:
                lines.append(f"  [{r['item_id']}] {r['pref_type']}.{r['pref_key']} = {r['pref_value']}" + (f" ({r['description']})" if r.get("description") else ""))
            if len(lines) == 1:
                lines.append("  (No pending preferences.)")
            _emit(json_mode=args.json, ok=True, command="learn", status="ok", data={"items": pending}, human_text="\n".join(lines))
            return 0

        if sub == "show":
            if len(items) < 2:
                _emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error="Usage: aero learn preferences show <PR-ID>")
                return 2
            det = eng.get_preference_detail(items[1])
            ok = bool(det.get("ok"))
            if not ok:
                _emit(json_mode=args.json, ok=False, command="learn", status="error", data=det, error=str(det.get("error") or ""))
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
            _emit(json_mode=args.json, ok=True, command="learn", status="ok", data=det, human_text="\n".join(lines))
            return 0

        if sub == "edit":
            if len(items) < 2:
                _emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error="Usage: aero learn preferences edit <PR-ID> [--value V] [--desc D]")
                return 2
            res = eng.edit_preference(items[1], value=getattr(args, "value", None), description=getattr(args, "desc", None))
            ok = bool(res.get("ok"))
            msg = f"Updated {res.get('item_id')} (pending approval)." if ok else ""
            _emit(json_mode=args.json, ok=ok, command="learn", status="ok" if ok else "error", data=res, error=None if ok else str(res.get("error") or ""), human_text=msg)
            return 0 if ok else 1

        if sub in {"approve", "reject", "undo", "delete"}:
            if len(items) < 2:
                _emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error=f"Usage: aero learn preferences {sub} <PR-ID>")
                return 2
            pr_id = items[1]
            itype, _row_id = parse_item_id(pr_id)
            if itype != "preference":
                _emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error=f"Expected a preference ID like 'PR-1' (got '{pr_id}').")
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
            _emit(json_mode=args.json, ok=ok, command="learn", status="ok" if ok else "error", data=res, error=None if ok else str(res.get("error") or ""), human_text=msg)
            return 0 if ok else 1

        if sub:
            _emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error=f"Unknown preferences action '{sub}'. Use review|show|edit|approve|reject|undo|delete.")
            return 2

        rows = eng.list_preferences(status=f_status)
        lines = [f"[{r['item_id']}] ({r['status']}) {r['pref_type']}.{r['pref_key']} = {r['pref_value']} (hits={r.get('hit_count', 0)})" for r in rows] or ["No preferences recorded."]
        _emit(json_mode=args.json, ok=True, command="learn", status="ok", data={"items": rows}, human_text="\n".join(lines))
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
            _emit(json_mode=args.json, ok=ok, command="learn", status="ok" if ok else "blocked", data=res, error=None if ok else str(res.get("error") or ""), human_text=msg)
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
            _emit(json_mode=args.json, ok=True, command="learn", status="ok", data={"items": pending, "stats": st}, human_text="\n".join(lines))
            return 0

        if sub == "stats":
            st = eng.feedback_stats()
            t = st["totals"]
            lines = [f"Feedback: total={t['total']} (+{t['positive']} / -{t['negative']}) pending={t['pending']} approved={t['approved']} rejected={t['rejected']}"]
            if st["by_category"]:
                lines.append("Categories: " + ", ".join(f"{k}={v}" for k, v in sorted(st["by_category"].items())))
            if st["flagged_refs"]:
                lines.append("Flagged refs: " + ", ".join(f"{x['item_ref']}({x['negative_count']}-)" for x in st["flagged_refs"]))
            _emit(json_mode=args.json, ok=True, command="learn", status="ok", data=st, human_text="\n".join(lines))
            return 0

        if sub == "show":
            if len(items) < 2:
                _emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error="Usage: aero learn feedback show <FB-ID>")
                return 2
            det = eng.get_feedback_detail(items[1])
            ok = bool(det.get("ok"))
            if not ok:
                _emit(json_mode=args.json, ok=False, command="learn", status="error", data=det, error=str(det.get("error") or ""))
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
            _emit(json_mode=args.json, ok=True, command="learn", status="ok", data=det, human_text="\n".join(lines))
            return 0

        if sub in {"approve", "reject", "undo"}:
            if len(items) < 2:
                _emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error=f"Usage: aero learn feedback {sub} <FB-ID>")
                return 2
            fb_id = items[1]
            itype, _row_id = parse_item_id(fb_id)
            if itype != "feedback":
                _emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error=f"Expected a feedback ID like 'FB-1' (got '{fb_id}').")
                return 2
            if sub == "approve":
                res = eng.approve_item(fb_id)
            elif sub == "reject":
                res = eng.reject_item(fb_id)
            else:
                res = eng.undo_item(fb_id)
            ok = bool(res.get("ok"))
            msg = f"{sub.title()}d {res.get('item_id')} ({res.get('status')})." if ok else ""
            _emit(json_mode=args.json, ok=ok, command="learn", status="ok" if ok else "error", data=res, error=None if ok else str(res.get("error") or ""), human_text=msg)
            return 0 if ok else 1

        if sub:
            _emit(json_mode=args.json, ok=False, command="learn", status="usage_error", error=f"Unknown feedback action '{sub}'. Use review|show|approve|reject|undo|stats.")
            return 2

        rows = eng.list_feedback(status=f_status)
        lines = [f"[{r['item_id']}] ({r['status']}) {r['rating']:+d} [{r.get('category', 'general')}]: {r['task_text']} {r['note']}".strip() for r in rows] or ["No feedback recorded."]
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


def _cmd_bar(args: argparse.Namespace) -> int:
    from .quick_bar import run_quick_bar

    if args.json:
        _emit(
            json_mode=True,
            ok=False,
            command="bar",
            status="usage_error",
            error="Interactive floating bar does not support --json. Run 'aero bar' directly.",
        )
        return 2
    return run_quick_bar(dry_run=bool(args.dry_run), use_llm=not bool(args.no_llm))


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
    if act == "search":
        import webbrowser
        from .site_search import build_site_search_url

        if len(items) < 2:
            _emit(json_mode=args.json, ok=False, command="web", status="usage_error", error="Usage: aero web search <site> <query>")
            return 2
        site_arg, query_arg = items[0], " ".join(items[1:]).strip()
        built = build_site_search_url(site_arg, query_arg)
        if built.get("ok"):
            if not args.dry_run:
                webbrowser.open_new_tab(str(built["url"]))
            _emit(json_mode=args.json, ok=True, command="web", status="dry_run" if args.dry_run else "ok", data=built, human_text=f"{'Would open' if args.dry_run else 'Opened'} {built['site']} search: {built['url']}")
            return 0
        if args.dry_run:
            _emit(json_mode=args.json, ok=False, command="web", status="unsupported", data=built, error=str(built.get("error")))
            return 1
        res = cdp_client.fill_search_box(query_arg, url_hint=site_arg, port=port)
        _emit(json_mode=args.json, ok=bool(res.get("ok")), command="web", status="ok" if res.get("ok") else "error", data=res, human_text=f"Searched '{query_arg}' on {site_arg} via CDP." if res.get("ok") else None, error=None if res.get("ok") else str(res.get("error")))
        return 0 if res.get("ok") else 1
    if act == "fill":
        if len(items) < 2 or not items[0].isdigit():
            _emit(json_mode=args.json, ok=False, command="web", status="usage_error", error="Usage: aero web fill <id> <text>")
            return 2
        res = cdp_client.fill_element(int(items[0]), " ".join(items[1:]), url_hint=hint, port=port)
        _emit(json_mode=args.json, ok=bool(res["ok"]), command="web", status="ok" if res["ok"] else "blocked", data=res, error=None if res["ok"] else str(res.get("error")), human_text=f"Filled [{items[0]}] ({res.get('length', 0)} chars)" if res.get("ok") else None)
        return 0 if res["ok"] else 1
    return 2


def _cmd_dev(args: argparse.Namespace) -> int:
    from .dev_copilot import explain_error, extract_error_location, get_active_project, inspect_repo, list_projects, open_in_vscode, run_repo_check, set_active_project

    act = args.action or "status"
    items = list(args.items or [])
    mem = MemoryStore()
    if act == "context":
        from .project_context import build_project_context

        p_name = str(getattr(args, "project", "") or (items[0] if items else "") or "")
        res = build_project_context(p_name, memory=mem)
        _emit(
            json_mode=args.json,
            ok=bool(res.get("ok")),
            command="dev",
            status="ok" if res.get("ok") else "not_found",
            data=res,
            human_text=str(res.get("context_text") or "") if res.get("ok") else None,
            error=None if res.get("ok") else str(res.get("error")),
        )
        return 0 if res.get("ok") else 1
    if act == "project":
        sub = items[0].lower() if items else "list"
        if sub == "list":
            projs = list_projects(mem)
            active = get_active_project(mem)
            lines = [f"  {'*' if active and p['name'] == active['name'] else ' '} {p['name']}: {p['path']}" for p in projs]
            _emit(json_mode=args.json, ok=True, command="dev", status="ok", data={"active": active, "projects": projs}, human_text="\n".join(lines) if lines else "No projects saved yet.")
            return 0
        if sub == "use" and len(items) >= 3:
            res = set_active_project(mem, items[1], " ".join(items[2:]))
            _emit(json_mode=args.json, ok=bool(res.get("ok")), command="dev", status="ok" if res.get("ok") else "error", data=res, human_text=f"Active project: {res.get('name')} -> {res.get('path')}" if res.get("ok") else None, error=None if res.get("ok") else str(res.get("error")))
            return 0 if res.get("ok") else 1
        _emit(json_mode=args.json, ok=False, command="dev", status="usage_error", error="Usage: aero dev project [list|use <name> <path>]")
        return 2
    if act == "check":
        repo_p = args.repo or (items[0] if items else "") or ((get_active_project(mem) or {}).get("path") or "")
        preset = str(getattr(args, "preset", "status") or "status")
        res = run_repo_check(repo_p or None, preset=preset)
        human = f"[{preset}] exit={res.get('exit_code')}\n{res.get('output', '')}" if "exit_code" in res else None
        _emit(json_mode=args.json, ok=bool(res.get("ok")), command="dev", status="ok" if res.get("ok") else "error", data=res, error=None if res.get("ok") else str(res.get("error") or res.get("output") or "Check failed."), human_text=human)
        return 0 if res.get("ok") else 1
    if act == "open-error":
        err_txt = _read_text_input(items, use_stdin=args.stdin)
        repo_p = args.repo or ((get_active_project(mem) or {}).get("path") or "")
        loc = extract_error_location(err_txt, repo_p or None)
        if not loc:
            _emit(json_mode=args.json, ok=False, command="dev", status="not_found", error="No safe file:line location found in error text.")
            return 1
        if args.dry_run:
            _emit(json_mode=args.json, ok=True, command="dev", status="dry_run", data=loc, human_text=f"Would open {loc['path']}:{loc['line']} in VS Code.")
            return 0
        res = open_in_vscode(loc["path"], int(loc["line"]))
        _emit(json_mode=args.json, ok=bool(res.get("ok")), command="dev", status="ok" if res.get("ok") else "error", data=res, human_text=f"Opened {res.get('path')}:{res.get('line')} in VS Code." if res.get("ok") else None, error=None if res.get("ok") else str(res.get("error")))
        return 0 if res.get("ok") else 1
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


def _cmd_integrations(args: argparse.Namespace) -> int:
    from .dev_copilot import get_active_project
    from .integrations import build_integration_target, probe_integrations

    act = str(args.action or "status").strip().lower()
    if act == "status":
        rows = probe_integrations()
        lines = [
            f"  [{'ON ' if r['installed'] else 'OFF'}] {r['name']:24s} ({r['mode']}) — {r['notes']}"
            for r in rows
        ]
        _emit(json_mode=args.json, ok=True, command="integrations", status="ok", data=rows, human_text="\n".join(lines))
        return 0
    mem = MemoryStore()
    active_p = str((get_active_project(mem) or {}).get("path") or "")
    built = build_integration_target(str(args.name or ""), str(getattr(args, "query", "") or ""), project_path=active_p)
    if not built.get("ok"):
        _emit(json_mode=args.json, ok=False, command="integrations", status="error", error=str(built.get("error")))
        return 1
    if args.dry_run:
        _emit(json_mode=args.json, ok=True, command="integrations", status="dry_run", data=built, human_text=str(built.get("message")))
        return 0
    lk = str(built.get("launch_kind") or "")
    tgt = str(built.get("target") or "")
    if lk == "open_url":
        import webbrowser

        webbrowser.open(tgt)
    elif lk == "open_folder":
        os.startfile(tgt)  # noqa: S606 - validated safe user folder
    elif lk == "app_path":
        from .dev_copilot import open_in_vscode

        open_in_vscode(tgt, 1)
    elif lk == "open_app":
        from aero_core.safety.killswitch import KillSwitch

        from .executor import WindowsExecutor
        from .models import Intent

        ex = WindowsExecutor(overlay=None, killswitch=KillSwitch(), brain=_make_brain(args), memory=mem)
        res = ex.run_one(Intent("open_app", target=tgt))
        _emit(json_mode=args.json, ok=bool(res.ok), command="integrations", status="ok" if res.ok else "error", data=built, human_text=res.message if res.ok else None, error=None if res.ok else res.message)
        return 0 if res.ok else 1
    _emit(json_mode=args.json, ok=True, command="integrations", status="ok", data=built, human_text=str(built.get("message")))
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    from .eval_suite import format_eval_summary, run_eval_suite

    base_s = str(getattr(args, "baseline", "") or "").strip()
    report = run_eval_suite(
        with_logs=bool(getattr(args, "with_logs", False)),
        baseline_path=Path(base_s) if base_s else None,
        save=bool(getattr(args, "save", False)),
    )
    _emit(
        json_mode=args.json,
        ok=bool(report.get("ok")),
        command="eval",
        status="ok" if report.get("ok") else "regression",
        data=report,
        human_text=format_eval_summary(report),
        error=None if report.get("ok") else "One or more evaluation checks or baseline comparisons failed.",
    )
    return 0 if report.get("ok") else 1


def _cmd_calendar(args: argparse.Namespace) -> int:
    import datetime as _dt
    from .calendar_ops import detect_conflicts, find_all_conflicts, format_events, parse_event_when, today_bounds

    mem = MemoryStore()
    act = str(args.action or "today").strip().lower()
    items = [str(x) for x in (args.items or [])]
    if act == "today":
        s_ts, e_ts = today_bounds()
        evs = mem.list_calendar_events(start_ts=s_ts, end_ts=e_ts, include_done=bool(args.include_done), limit=50)
        _emit(json_mode=args.json, ok=True, command="calendar", status="ok", data={"events": evs}, human_text=format_events(evs, empty_msg="No calendar events today."))
        return 0
    if act == "list":
        now_ts = _dt.datetime.now().timestamp()
        days = max(1, min(365, int(args.days)))
        evs = mem.list_calendar_events(start_ts=now_ts - 3600.0, end_ts=now_ts + days * 86400.0, include_done=bool(args.include_done), limit=100)
        _emit(json_mode=args.json, ok=True, command="calendar", status="ok", data={"events": evs}, human_text=format_events(evs))
        return 0
    if act == "conflicts":
        days = max(1, min(365, int(args.days)))
        pairs = find_all_conflicts(mem, days=days)
        data = {"conflicts": [{"a": a, "b": b} for a, b in pairs]}
        human = (
            "No calendar conflicts found."
            if not pairs
            else "\n".join([f"Found {len(pairs)} conflict(s):"] + [f"  #{a['id']} {a['title']} <-> #{b['id']} {b['title']}" for a, b in pairs])
        )
        _emit(json_mode=args.json, ok=True, command="calendar", status="ok", data=data, human_text=human)
        return 0
    if act == "add":
        if not items:
            _emit(json_mode=args.json, ok=False, command="calendar", status="usage_error", error='Usage: aero calendar add "<title>" --when "tomorrow 10am"')
            return 2
        when_raw = str(getattr(args, "when", "") or "").strip() or " ".join(items)
        s_ts, e_ts, err = parse_event_when(when_raw)
        if err or s_ts is None or e_ts is None:
            _emit(json_mode=args.json, ok=False, command="calendar", status="usage_error", error=err or "Invalid event time.")
            return 2
        title = items[0] if getattr(args, "when", "") else " ".join(items)
        if not getattr(args, "when", ""):
            title = re.sub(r"\b(?:today|aaj|tomorrow|kal|parso|\d{4}-\d{1,2}-\d{1,2}|\d{1,2}:\d{2}\s*(?:am|pm)?|\d{1,2}\s*(?:am|pm|baje))\b", " ", title, flags=re.I)
            title = " ".join(title.split()).strip(" .,-:") or "Scheduled Event"
        overlaps = detect_conflicts(mem, s_ts, e_ts)
        ok, eid, msg = mem.add_calendar_event(title, s_ts, e_ts, location=str(args.location or ""), notes=str(args.notes or ""))
        if ok and overlaps:
            ov = ", ".join(f"#{o['id']} {o['title']}" for o in overlaps[:3])
            msg += f" (Conflict warning: overlaps {ov})"
        _emit(json_mode=args.json, ok=ok, command="calendar", status="ok" if ok else "error", data={"id": eid, "conflicts": overlaps}, human_text=msg if ok else None, error=None if ok else msg)
        return 0 if ok else 1
    if act in {"done", "cancel"}:
        if not items or not items[0].isdigit():
            _emit(json_mode=args.json, ok=False, command="calendar", status="usage_error", error=f"Usage: aero calendar {act} <event_id>")
            return 2
        target_st = "done" if act == "done" else "cancelled"
        ok, msg = mem.update_calendar_event_status(int(items[0]), target_st)
        _emit(json_mode=args.json, ok=ok, command="calendar", status="ok" if ok else "error", data={"id": int(items[0]), "status": target_st}, human_text=msg if ok else None, error=None if ok else msg)
        return 0 if ok else 1
    return 2


def _cmd_task(args: argparse.Namespace) -> int:
    from .mission_engine import MissionEngine, format_mission_report
    from .skill_registry import probe_skill_adapters

    act_raw = str(getattr(args, "action", "list") or "list").strip()
    act_low = act_raw.lower()
    items = list(getattr(args, "items", None) or [])
    mem = MemoryStore()
    eng = MissionEngine(memory=mem, brain=_make_brain(args))

    if act_low == "skills":
        rows = probe_skill_adapters(memory=mem, live=bool(getattr(args, "live", False)))
        lines = [
            f"Skill Adapters ({len(rows)} registered — implemented / configured / reachable / verified_e2e):"
        ]
        for r in rows:
            flags = f"impl={'Y' if r['implemented'] else 'N'} cfg={'Y' if r['configured'] else 'N'} reach={'Y' if r['reachable'] else 'N'} e2e={'Y' if r['verified_e2e'] else 'N'}"
            lines.append(f"  {r['name']:22s} [{r['adapter_mode']:20s}] {flags} — {r['note']}")
        _emit(json_mode=args.json, ok=True, command="task", status="ok", data=rows, human_text="\n".join(lines))
        return 0

    if act_low == "artifacts":
        tid = items[0].strip() if items else ""
        rows = eng.artifacts.list_artifacts(task_id=tid, limit=30)
        lines = [
            f"  [{a['artifact_id']}] ({a['kind']}, {'verified' if a['verified'] else 'unverified'}) {a['title']} <- {a['parents'] or '-'}"
            for a in rows
        ] if rows else ["No artifacts recorded yet."]
        _emit(json_mode=args.json, ok=True, command="task", status="ok", data=rows, human_text="\n".join(lines))
        return 0

    if act_low == "list":
        rows = eng.store.list_missions(status=str(getattr(args, "filter_status", "") or ""), limit=20)
        lines = [
            f"  [{r['task_id']}] {r['status']:16s} {sum(1 for s in r['steps'] if s['status'] in {'completed','dry_run'})}/{len(r['steps'])} — {r['goal'][:64]}"
            for r in rows
        ] if rows else ["No missions recorded yet."]
        _emit(json_mode=args.json, ok=True, command="task", status="ok", data=rows, human_text="\n".join(lines))
        return 0

    if act_low in {"status", "report"}:
        tid = items[0].strip() if items else ""
        if not tid:
            rows = eng.store.list_missions(limit=1)
            m = rows[0] if rows else None
        else:
            m = eng.store.load_mission(tid, artifact_store=eng.artifacts)
        if m is None:
            _emit(json_mode=args.json, ok=False, command="task", status="not_found", error=f"Mission '{tid or 'latest'}' not found.")
            return 1
        if act_low == "report":
            human = format_mission_report(m)
        else:
            lines = [
                f"Mission : {m['task_id']} [{m['status']}]",
                f"Goal    : {m['goal']}",
                f"Current : {m.get('current_step_id') or '-'}",
                f"Summary : {m['result_summary'] or '(none)'}",
                f"Elapsed : {m['elapsed_ms']} ms | RAM free: {(m.get('resource_usage') or {}).get('ram_avail_mb', '?')} MB",
            ]
            for s in m.get("steps") or []:
                lines.append(f"  [{s['step_id']}] ({s['status']}, {s['permission_tier']}) {s['skill']} — {s['error'] or (s.get('verification') or {}).get('reason', '')}")
            human = "\n".join(lines)
        _emit(json_mode=args.json, ok=True, command="task", status="ok", data=m, human_text=human)
        return 0

    def _run_with_killswitch(fn: Callable[[Any], dict[str, Any]]) -> dict[str, Any]:
        from aero_core.act.interrupt import UserInputMonitor
        from aero_core.safety.killswitch import KillSwitch

        ks = KillSwitch()
        mon = UserInputMonitor(ks).start()
        try:
            return fn(ks)
        except KeyboardInterrupt:
            ks.trigger("Ctrl+C")
            raise
        finally:
            mon.stop()

    if act_low in {"pause", "resume", "cancel", "approve"}:
        if not items:
            _emit(json_mode=args.json, ok=False, command="task", status="usage_error", error=f"Usage: aero task {act_low} <task_id>")
            return 2
        tid = items[0].strip()
        budget_prof = str(getattr(args, "budget", "normal") or "normal")
        if act_low == "pause":
            res = eng.pause(tid)
        elif act_low == "cancel":
            res = eng.cancel(tid)
        elif act_low == "approve":
            step_opt = str(getattr(args, "step", "") or "")
            res = _run_with_killswitch(lambda ks: eng.approve_step(tid, step_id=step_opt, killswitch=ks, budget_profile=budget_prof))
        else:
            is_rep = bool(args.dry_run or getattr(args, "replay", False))
            loaded_r = eng.store.load_mission(tid, hydrate_artifacts=False)
            if loaded_r is not None and str(loaded_r.get("mode") or "dag") == "agentic":
                res = _run_with_killswitch(lambda ks: eng.run_agentic(str(loaded_r.get("goal") or ""), task_id=tid, dry_run=is_rep, killswitch=ks, budget_profile=budget_prof))
            else:
                res = _run_with_killswitch(lambda ks: eng.run_mission(tid, dry_run=is_rep, killswitch=ks, budget_profile=budget_prof))
        ok_r = "error" not in res or bool(res.get("ok")) or res.get("status") in {"PAUSED", "CANCELLED", "WAITING_APPROVAL", "COMPLETED", "PARTIAL"}
        _emit(json_mode=args.json, ok=ok_r, command="task", status=str(res.get("status") or "error"), data=res, human_text=f"{res.get('task_id', tid)} -> {res.get('status')}: {res.get('result_summary', '')}", error=None if ok_r else str(res.get("error")))
        return 0 if ok_r else 1

    # Default: treat action + items as a natural-language goal.
    goal = " ".join([act_raw, *items]).strip()
    replay = bool(args.dry_run or getattr(args, "replay", False))
    budget_prof = str(getattr(args, "budget", "normal") or "normal")
    force_agentic = bool(getattr(args, "agentic", False))
    if force_agentic:
        out = _run_with_killswitch(lambda ks: eng.run_agentic(goal, dry_run=replay, killswitch=ks, budget_profile=budget_prof))
        human = format_mission_report(out) if not args.json else ""
        _emit(json_mode=args.json, ok=out.get("status") in {"COMPLETED", "WAITING_APPROVAL", "PARTIAL"}, command="task", status=str(out.get("status")), data=out, human_text=human)
        return 0 if out.get("status") in {"COMPLETED", "WAITING_APPROVAL", "PARTIAL"} else 1
    created = eng.create_and_plan(goal, replay=replay, use_llm=bool(not replay and getattr(eng, "brain", None) is not None))
    if created.get("status") == "FAILED" and getattr(eng, "brain", None) is not None:
        err_l = str(created.get("error") or "").lower()
        if "no valid plan" in err_l or "could not plan" in err_l or "no matching" in err_l or "unsupported" in err_l:
            out = _run_with_killswitch(lambda ks: eng.run_agentic(goal, dry_run=replay, killswitch=ks, budget_profile=budget_prof))
            human = format_mission_report(out) if not args.json else ""
            _emit(json_mode=args.json, ok=out.get("status") in {"COMPLETED", "WAITING_APPROVAL", "PARTIAL"}, command="task", status=str(out.get("status")), data=out, human_text=human)
            return 0 if out.get("status") in {"COMPLETED", "WAITING_APPROVAL", "PARTIAL"} else 1
    if created.get("status") in {"CLARIFICATION", "FAILED"}:
        _emit(json_mode=args.json, ok=created.get("status") == "CLARIFICATION", command="task", status=str(created.get("status")), data=created, human_text=f"[{created['status']}] {created['task_id']}: {created.get('result_summary') or created.get('error')}")
        return 0 if created.get("status") == "CLARIFICATION" else 1
    out = _run_with_killswitch(lambda ks: eng.run_mission(str(created["task_id"]), dry_run=replay, killswitch=ks, budget_profile=budget_prof))
    human = format_mission_report(out) if not args.json else ""
    _emit(json_mode=args.json, ok=out.get("status") in {"COMPLETED", "WAITING_APPROVAL", "PARTIAL"}, command="task", status=str(out.get("status")), data=out, human_text=human)
    return 0 if out.get("status") in {"COMPLETED", "WAITING_APPROVAL", "PARTIAL"} else 1


def _cmd_dashboard(args: argparse.Namespace) -> int:
    from .dashboard import run_dashboard

    return run_dashboard(port=int(getattr(args, "port", 8787) or 8787), open_browser=not bool(getattr(args, "no_open", False)))


def _cmd_credentials(args: argparse.Namespace) -> int:
    from .credential_vault import CredentialVaultService, set_auto_fill_enabled

    act = str(getattr(args, "action", "status") or "status").lower()
    vault = CredentialVaultService()
    mem = MemoryStore()
    if act == "status":
        st = vault.status()
        bindings = mem.list_credential_bindings(include_disabled=True)
        data = {
            **st,
            "bindings_total": len(bindings),
            "remembered_count": sum(1 for b in bindings if b.get("remember_authorized") and not b.get("disabled")),
            "high_risk_count": sum(1 for b in bindings if b.get("risk_tier") == "high_risk"),
        }
        lines = [
            f"Vault backend     : {data['backend']} (available={data['available']})",
            f"Vault entries     : {data['vault_entry_count']}",
            f"Auto-fill enabled : {data['auto_fill_enabled']}",
            f"Bindings          : {data['bindings_total']} total | {data['remembered_count']} remembered | {data['high_risk_count']} high-risk",
            f"Status            : {data['message']}",
        ]
        _emit(json_mode=args.json, ok=bool(data["ok"]), command="credentials", status="ok" if data["ok"] else "unavailable", data=data, human_text="\n".join(lines))
        return 0 if data["ok"] else 3
    if act == "list":
        bindings = mem.list_credential_bindings(include_disabled=True)
        lines = [f"Credential Bindings ({len(bindings)}) — metadata only, never values:"]
        for b in bindings:
            tgt = b.get("exact_origin") or b.get("exe_path") or "-"
            lines.append(
                f"  {b['binding_id']} | {b['target_kind']} | {b['display_name']} | {tgt} | "
                f"stored={b['vault_stored']} remember={b['remember_authorized']} risk={b['risk_tier']} disabled={b['disabled']}"
            )
        if not bindings:
            lines.append("  (none enrolled)")
        _emit(json_mode=args.json, ok=True, command="credentials", status="ok", data={"bindings": bindings}, human_text="\n".join(lines))
        return 0
    if act == "revoke":
        bid = str(getattr(args, "binding_id", "") or "").strip()
        if not bid:
            _emit(json_mode=args.json, ok=False, command="credentials", status="usage_error", error="Usage: aero credentials revoke <binding_id> [--delete-secret]")
            return 2
        ok, msg = mem.revoke_credential_permission(bid)
        secret_deleted = False
        if ok and bool(getattr(args, "delete_secret", False)):
            try:
                secret_deleted = vault.delete(bid)
            except Exception as exc:
                _emit(json_mode=args.json, ok=False, command="credentials", status="vault_error", error=str(exc))
                return 3
        mem.log_audit(source="cli", action="credential_revoke", target=bid, permission="reversible", ok=ok, verifier="result_ok", detail=f"secret_deleted={secret_deleted}")
        _emit(
            json_mode=args.json,
            ok=ok,
            command="credentials",
            status="ok" if ok else "not_found",
            data={"binding_id": bid, "revoked": ok, "secret_deleted": secret_deleted},
            human_text=f"{msg} (secret_deleted={secret_deleted})",
        )
        return 0 if ok else 4
    if act == "test":
        res = vault.self_test()
        lines = [
            f"Vault self-test : {'PASS' if res.get('ok') else 'FAIL'}",
            f"Backend         : {res.get('backend', '-')}",
            f"Round-trip OK   : {res.get('roundtrip_ok', False)}",
            f"Cleanup OK      : {res.get('cleanup_ok', False)}",
        ]
        if res.get("error"):
            lines.append(f"Error           : {res['error']}")
        _emit(json_mode=args.json, ok=bool(res.get("ok")), command="credentials", status="ok" if res.get("ok") else "error", data=res, human_text="\n".join(lines))
        return 0 if res.get("ok") else 3
    if act in {"enable", "disable"}:
        want = act == "enable"
        ok, msg = set_auto_fill_enabled(want)
        mem.log_audit(source="cli", action="credential_autofill_toggle", target="global", permission="reversible", ok=ok, verifier="result_ok", detail=f"auto_fill_enabled={want}")
        _emit(
            json_mode=args.json,
            ok=ok,
            command="credentials",
            status="ok" if ok else "error",
            data={"auto_fill_enabled": want},
            human_text=f"Global credential auto-fill set to {want}." if ok else msg,
        )
        return 0 if ok else 1
    _emit(json_mode=args.json, ok=False, command="credentials", status="usage_error", error=f"Unknown credentials action '{act}'.")
    return 2


def _cmd_route(args: argparse.Namespace) -> int:
    text = " ".join(args.query or []).strip()
    if not text:
        _emit(json_mode=bool(args.json), ok=False, command="route", status="error", error="Provide command text to debug.")
        return 2
    router = IntentRouter()
    env = router.resolve(text, use_llm=bool(getattr(args, "llm", False)))
    dbg = env.to_debug_dict()
    lines = [
        f"Original   : {dbg['original_transcript']}",
        f"Normalized : {dbg['normalized_transcript']}",
        f"Language   : {dbg['language']}",
        f"Intent     : {dbg['selected_intent']} (action={dbg['selected_action']})",
        f"Target App : {dbg['selected_target_application'] or '-'}",
        f"Entity     : {dbg['selected_target_entity'] or '-'}",
        f"Reason     : {dbg['routing_reason']} | Confidence: {dbg['confidence']}",
        f"Clarify    : {dbg['requires_clarification']}",
    ]
    if dbg.get("clarification"):
        lines.append(f"  Question : {dbg['clarification']['question']} (slot={dbg['clarification']['slot']})")
    if dbg.get("rejected_intents"):
        lines.append(f"  Rejected : {', '.join(dbg['rejected_intents'])}")
    if len(dbg.get("steps") or []) > 1:
        lines.append(f"Steps ({len(dbg['steps'])}):")
        for idx, st in enumerate(dbg["steps"], 1):
            lines.append(f"  [{idx}] {st['intent']}({st['target_entity']}) app={st['target_application'] or '-'} perm={st['permission_level']}")
    _emit(
        json_mode=bool(args.json),
        ok=True,
        command="route",
        status="ok",
        data=dbg,
        human_text="\n".join(lines),
    )
    return 0


def _cmd_gaps(args: argparse.Namespace) -> int:
    from .capability_gaps import (
        format_weekly_gap_markdown,
        list_capability_gaps,
        update_gap_status,
        weekly_gap_report,
    )

    mem = MemoryStore()
    act = args.action
    if act == "list":
        rows = list_capability_gaps(mem, status=args.filter_status, limit=max(1, min(200, int(args.limit))))
        lines = [f"Capability gaps ({args.filter_status}, {len(rows)}):"]
        for r in rows:
            lines.append(f"  #{r['id']} [{r['status']}] x{r['occurrences']} {r['missing_capability']} — {r['goal_text'][:80]}")
        _emit(json_mode=args.json, ok=True, command="gaps", status="ok", data={"items": rows, "count": len(rows)}, human_text="\n".join(lines))
        return 0
    if act == "report":
        rep = weekly_gap_report(mem, days=max(1, min(365, int(args.days))))
        _emit(json_mode=args.json, ok=True, command="gaps", status="ok", data=rep, human_text=format_weekly_gap_markdown(rep))
        return 0
    if act == "set":
        if not args.gap_id or not args.gap_status:
            _emit(json_mode=args.json, ok=False, command="gaps", status="usage_error", error="Usage: aero gaps set <id> <open|planned|built|dismissed>")
            return 2
        try:
            gid = int(args.gap_id)
        except ValueError:
            _emit(json_mode=args.json, ok=False, command="gaps", status="usage_error", error="Gap ID must be an integer.")
            return 2
        res = update_gap_status(mem, gid, args.gap_status)
        ok = bool(res.get("ok"))
        _emit(json_mode=args.json, ok=ok, command="gaps", status="ok" if ok else "error", data=res, error=None if ok else str(res.get("error") or "failed"), human_text=str(res.get("message") or res.get("error") or ""))
        return 0 if ok else 1
    return 2


def _cmd_undo(args: argparse.Namespace) -> int:
    from .file_ops import default_allowed_roots
    from .undo_manager import UndoManager

    mgr = UndoManager()
    tgt = str(args.target or "list").strip()
    if tgt == "list":
        rows = mgr.list_restore_points(limit=25)
        lines = [f"Restore points ({len(rows)}):"]
        for r in rows:
            lines.append(f"  {r.get('rp_id') or r.get('id')} [{r.get('status', 'ready')}] mission={r.get('mission_id', '-')} — {r.get('label', '')}")
        _emit(json_mode=args.json, ok=True, command="undo", status="ok", data={"items": rows, "count": len(rows)}, human_text="\n".join(lines))
        return 0
    roots = default_allowed_roots()
    if tgt == "last":
        res = mgr.undo_last_mission(allowed_roots=roots, dry_run=bool(args.dry_run))
    else:
        res = mgr.undo_restore_point(tgt, allowed_roots=roots, dry_run=bool(args.dry_run))
    ok = bool(res.get("ok"))
    _emit(json_mode=args.json, ok=ok, command="undo", status="ok" if ok else "error", data=res, error=None if ok else str(res.get("error") or "undo failed"), human_text=str(res.get("message") or res.get("error") or json.dumps(res)))
    return 0 if ok else 1


def _cmd_triggers(args: argparse.Namespace) -> int:
    from .triggers import describe_tray_autostart, load_standing_policy, probe_watchdog

    act = args.action
    if act == "policy":
        pol = load_standing_policy()
        human = f"Standing policy enabled={pol.get('enabled')} rules={len(pol.get('rules') or [])}"
        _emit(json_mode=args.json, ok=True, command="triggers", status="ok", data=pol, human_text=human)
        return 0
    if act == "tray":
        info = describe_tray_autostart()
        _emit(json_mode=args.json, ok=True, command="triggers", status="ok", data=info, human_text=json.dumps(info, indent=2))
        return 0
    pol = load_standing_policy()
    wd = probe_watchdog()
    tray = describe_tray_autostart()
    data = {"watchdog_installed": wd, "backend": "watchdog" if wd else "polling", "policy_enabled": bool(pol.get("enabled")), "rules": len(pol.get("rules") or []), "tray_autostart": tray}
    human = f"Triggers: backend={data['backend']} | standing_policy={'ON' if data['policy_enabled'] else 'OFF'} ({data['rules']} rules)"
    _emit(json_mode=args.json, ok=True, command="triggers", status="ok", data=data, human_text=human)
    return 0


def _cmd_index(args: argparse.Namespace) -> int:
    from .file_search_index import index_directories, index_status, search_file_index

    act = args.action
    if act == "status":
        st = index_status()
        human = f"File index: count={st['indexed_count']} | fts5={st['fts5_enabled']} | pdf={st['pdf_text_extractor']}"
        _emit(json_mode=args.json, ok=True, command="index", status="ok", data=st, human_text=human)
        return 0
    if act == "build":
        if not args.items:
            _emit(json_mode=args.json, ok=False, command="index", status="usage_error", error="Provide at least one directory path.")
            return 2
        res = index_directories(None, args.items)
        human = f"Indexed {res['indexed_count']} new, {res['updated_count']} updated, {res['unchanged_count']} unchanged, {res['pruned_count']} pruned."
        _emit(json_mode=args.json, ok=bool(res.get("ok")), command="index", status="ok" if res.get("ok") else "error", data=res, human_text=human)
        return 0 if res.get("ok") else 1
    query = " ".join(args.items or []).strip()
    if not query:
        _emit(json_mode=args.json, ok=False, command="index", status="usage_error", error="Provide search query text.")
        return 2
    hits = search_file_index(None, query, ext=args.ext, folder=args.folder, limit=max(1, min(100, int(args.limit))))
    lines = [f"File search hits for '{query}' ({len(hits)}):"]
    for h in hits:
        lines.append(f"  [{h['match_type']} {h['score']}] {h['path']}")
    _emit(json_mode=args.json, ok=True, command="index", status="ok", data={"hits": hits, "count": len(hits)}, human_text="\n".join(lines))
    return 0


def _cmd_missions_ui(args: argparse.Namespace) -> int:
    from .file_ops import default_allowed_roots
    from .mission_dashboard import run_missions_dashboard
    from .undo_manager import UndoManager

    mem = MemoryStore()
    return run_missions_dashboard(
        port=int(args.port),
        undo_manager=UndoManager(),
        gap_store=mem.path,
        allowed_roots=default_allowed_roots(),
        open_browser=not bool(args.no_browser),
    )


def _cmd_vision(args: argparse.Namespace) -> int:
    from . import desktop_state, live_capture, live_vision, live_vision_provider, resources

    act = str(getattr(args, "action", "status") or "status").strip().lower()
    if act == "targets":
        tgts = live_capture.list_capture_targets()
        lines = [f"[{t['hwnd']}] {t['proc']} — {t['title']}" + (" (minimized)" if t["minimized"] else "") for t in tgts] or ["No non-sensitive visible windows."]
        _emit(json_mode=args.json, ok=True, command="vision", status="ok", data={"targets": tgts, "count": len(tgts), "cloud_sharing": False}, human_text="\n".join(lines))
        return 0
    if act == "status":
        st = desktop_state.read_desktop_state()
        pr = resources.assess_resource_pressure()
        prov = live_vision_provider.LocalOnlyVisionProvider().status()
        data = {"desktop_state": st, "pressure": pr, "provider": prov, "cloud_sharing": False}
        txt = f"Capture: {st.get('capture_state', 'off')} | FPS: {st.get('capture_fps', 0)} | Dropped: {st.get('dropped_frames', 0)} | Pressure: {pr['level']} | Cloud: OFF"
        _emit(json_mode=args.json, ok=True, command="vision", status="ok", data=data, human_text=txt)
        return 0
    if act == "pause":
        desktop_state.publish_desktop_state("CAPTURE PAUSED", "#f59e0b", state="capture_paused", capture={"state": "paused", "fps": 0.0, "dropped_frames": 0, "cloud_sharing": False})
        _emit(json_mode=args.json, ok=True, command="vision", status="ok", data={"capture_state": "paused", "cloud_sharing": False}, human_text="Live capture marked paused.")
        return 0
    if act == "resume":
        desktop_state.publish_desktop_state("LIVE LOCAL", "#06b6d4", state="capturing", capture={"state": "running", "fps": 0.0, "dropped_frames": 0, "cloud_sharing": False})
        _emit(json_mode=args.json, ok=True, command="vision", status="ok", data={"capture_state": "running", "cloud_sharing": False}, human_text="Live capture marked resumed.")
        return 0
    if act == "stop":
        desktop_state.request_remote_stop(reason="aero vision stop")
        desktop_state.publish_desktop_state("Aero Ready", "#38bdf8", state="idle", capture={"state": "off", "fps": 0.0, "dropped_frames": 0, "cloud_sharing": False})
        _emit(json_mode=args.json, ok=True, command="vision", status="ok", data={"capture_state": "off", "cloud_sharing": False}, human_text="Live capture stop requested.")
        return 0
    if act == "recall":
        from .memory import MemoryStore

        q = str(getattr(args, "query", "") or "").strip()
        lim = max(1, min(20, int(getattr(args, "limit", 5) or 5)))
        items = live_vision.recall_vision_observations(MemoryStore(), query=q, limit=lim)
        lines = [f"- {it['title']}: {it['body']}" for it in items] or ["No saved screen observations found."]
        _emit(json_mode=args.json, ok=True, command="vision", status="ok", data={"items": items, "count": len(items), "query": q, "cloud_sharing": False}, human_text="\n".join(lines))
        return 0
    # act == "start" (strictly local-only bounded session; requires explicit --window or --monitor).
    use_perceive = bool(getattr(args, "perceive", False))
    use_remember = bool(getattr(args, "remember", False))
    if use_remember and not use_perceive:
        _emit(json_mode=args.json, ok=False, command="vision", status="usage_error", error="--remember requires --perceive (raw frames are never stored).")
        return 2
    hwnd = int(getattr(args, "window", 0) or 0)
    mon = int(getattr(args, "monitor", 0) or 0)
    if hwnd <= 0 and mon <= 0:
        _emit(json_mode=args.json, ok=False, command="vision", status="usage_error", error="Specify --window <hwnd> (recommended) or --monitor <index>.")
        return 2
    title_hint = str(getattr(args, "title", "") or "").strip()
    if hwnd > 0:
        exists, win_title, win_proc, _box, _min = live_capture._inspect_hwnd_meta(hwnd)
        if not exists:
            _emit(json_mode=args.json, ok=False, command="vision", status="not_found", error=f"Window hwnd={hwnd} does not exist.")
            return 1
        target = live_capture.CaptureTarget(
            kind="window",
            hwnd=hwnd,
            expected_proc=win_proc,
            expected_title_substr=title_hint or win_title,
        )
    else:
        target = live_capture.CaptureTarget(kind="monitor", monitor_index=mon)
    fps = max(0.5, min(30.0, float(getattr(args, "fps", 12.0) or 12.0)))
    dur_s = max(0.2, min(60.0, float(getattr(args, "seconds", 5.0) or 5.0)))
    req_backend = str(getattr(args, "backend", "auto") or "auto").strip().lower()
    buf = live_capture.LatestFrameBuffer(max_frames=2)
    wgc_exe = live_capture.default_wgc_bridge_exe()
    if req_backend == "wgc" or (req_backend == "auto" and wgc_exe):
        backend: Any = live_capture.WgcBridgeBackend(bridge_exe=wgc_exe, buffer=buf)
    else:
        backend = live_capture.MssCaptureBackend(buffer=buf)
    sess = live_capture.LiveCaptureSession(backend=backend)
    uia_fn = None
    ocr_fn = None
    if use_perceive:
        if hwnd > 0 and "antigravity" in (target.expected_proc or "").lower():
            from .screen_find import probe_ide_chat_uia

            uia_fn = lambda h: probe_ide_chat_uia(h, max_chars=2000)
        from .screen_context import extract_screen_text

        ocr_fn = lambda: extract_screen_text(max_chars=1200, timeout_s=2.5, allow_sensitive=False)
    pipe = live_vision.LiveVisionPipeline(
        sess.buffer,
        target,
        uia_probe_fn=uia_fn,
        ocr_fn=ocr_fn,
        measurement_mode="live_desktop",
    )
    start_res = sess.start(target, fps=fps)
    if not start_res.get("ok"):
        _emit(json_mode=args.json, ok=False, command="vision", status=str(start_res.get("state") or "blocked"), data=start_res, error=str(start_res.get("error") or "Capture refused."))
        return 1
    events_seen = 0
    sensitive_blocks = 0
    remembered_count = 0
    remember_blocked_count = 0
    remote_paused = False
    mem_store = None
    obs_state: dict[str, Any] = {}
    if use_remember:
        from .memory import MemoryStore

        mem_store = MemoryStore()
    try:
        desktop_state.publish_desktop_state("LIVE LOCAL", "#06b6d4", state="capturing", capture={"state": "running", "fps": fps, "dropped_frames": 0, "cloud_sharing": False})
        deadline = time.monotonic() + dur_s
        last_poll_mono = 0.0
        while time.monotonic() < deadline and sess.backend.is_alive():
            if desktop_state.consume_remote_stop():
                break
            now_m = time.monotonic()
            if (now_m - last_poll_mono) >= 0.25:
                last_poll_mono = now_m
                ds = desktop_state.read_desktop_state(standby_alive=True, stale_after_s=120.0)
                want_pause = ds.get("capture_state") == "paused"
                if want_pause and not remote_paused:
                    remote_paused = True
                    sess.pause()
                elif not want_pause and remote_paused:
                    remote_paused = False
                    sess.resume()
            if remote_paused:
                time.sleep(0.08)
                continue
            ev = pipe.step()
            if ev is not None:
                events_seen += 1
                if ev.source == "blocked_sensitive":
                    sensitive_blocks += 1
                elif mem_store is not None:
                    stored, reason, _rid = live_vision.record_vision_observation(mem_store, ev, state=obs_state)
                    if stored:
                        remembered_count += 1
                    elif reason == "blocked_sensitive":
                        remember_blocked_count += 1
                pr_lvl = str(ev.pressure_level or "normal")
                new_fps = live_vision.choose_adaptive_rates({"level": pr_lvl}, tuning=pipe.tuning)["capture_fps"]
                if abs(new_fps - float(sess.backend.stats().get("fps_target") or fps)) >= 1.0:
                    sess.backend.set_fps(new_fps)
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        end_stats = sess.stop()
        desktop_state.publish_desktop_state("Aero Ready", "#38bdf8", state="idle", capture={"state": "off", "fps": 0.0, "dropped_frames": int(end_stats.get("dropped_count") or 0), "cloud_sharing": False})
    metrics = {
        **end_stats,
        **pipe.snapshot_metrics(),
        "events_seen": events_seen,
        "sensitive_blocks": sensitive_blocks,
        "remember_enabled": use_remember,
        "remembered_count": remembered_count,
        "remember_blocked_count": remember_blocked_count,
        "cloud_sharing": False,
    }
    txt = f"Captured {metrics.get('captured_count', 0)} frames (dropped={metrics.get('dropped_count', 0)}, stale={metrics.get('stale_dropped_count', 0)}, events={events_seen}, remembered={remembered_count}, sensitive_blocks={sensitive_blocks}, cloud=OFF)"
    _emit(json_mode=args.json, ok=True, command="vision", status="ok", data=metrics, human_text=txt)
    return 0


def _cmd_connect(args: argparse.Namespace) -> int:
    from . import mcp_connect

    tgt = str(getattr(args, "target", "status") or "status").strip().lower()
    cli_arg = str(getattr(args, "client", "") or "").strip().lower()
    apply_flag = bool(getattr(args, "apply", False))
    proj_raw = str(getattr(args, "project", "") or "").strip()
    proj_dir = Path(proj_raw) if proj_raw else None

    if tgt == "status":
        rows = mcp_connect.status_clients(project_dir=proj_dir)
        lines = [
            f"  {r['client']:12s} installed={str(r['installed']):5s} connected={str(r['connected']):5s} stale={str(r['stale_cwd']):5s} path={r['config_path']}"
            for r in rows
        ]
        _emit(json_mode=args.json, ok=True, command="connect", status="ok", data={"clients": rows}, human_text="\n".join(lines))
        return 0

    if tgt == "remove":
        names = list(mcp_connect.SUPPORTED_CLIENTS) if cli_arg == "all" else ([cli_arg] if cli_arg else [])
        if not names or any(n not in mcp_connect.SUPPORTED_CLIENTS for n in names):
            _emit(json_mode=args.json, ok=False, command="connect", status="usage_error", error=f"Usage: aero connect remove <{'|'.join(mcp_connect.SUPPORTED_CLIENTS)}|all> [--apply]")
            return 2
        res_list = [mcp_connect.remove_client(n, apply=apply_flag, project_dir=proj_dir) for n in names]
        ok_all = all(r.get("ok") for r in res_list)
        txt = "\n".join(f"{r['client']}: {r['status']}" + (f"\n{r['diff']}" if r.get("diff") else "") for r in res_list)
        _emit(json_mode=args.json, ok=ok_all, command="connect", status="ok" if ok_all else "error", data={"results": res_list}, human_text=txt)
        return 0 if ok_all else 1

    names = list(mcp_connect.SUPPORTED_CLIENTS) if tgt == "all" else [tgt]
    if any(n not in mcp_connect.SUPPORTED_CLIENTS for n in names):
        _emit(json_mode=args.json, ok=False, command="connect", status="usage_error", error=f"Unknown client '{tgt}'. Supported: {', '.join(mcp_connect.SUPPORTED_CLIENTS)}, all, status, remove.")
        return 2
    res_list = [mcp_connect.connect_client(n, apply=apply_flag, project_dir=proj_dir) for n in names]
    ok_all = all(r.get("ok") for r in res_list)
    txt = "\n".join(f"{r['client']}: {r['status']} ({r['config_path']})" + (f"\n{r['diff']}" if r.get("diff") else "") for r in res_list)
    _emit(json_mode=args.json, ok=ok_all, command="connect", status="ok" if ok_all else "error", data={"results": res_list}, human_text=txt)
    return 0 if ok_all else 1


def _cmd_proposals(args: argparse.Namespace) -> int:
    from .skill_proposals import get_proposal, list_proposals, review_proposal

    act = args.action
    if act == "list":
        res = list_proposals(status=args.filter_status)
        rows = list(res.get("items") or [])
        lines = [f"Skill proposals ({args.filter_status}, {len(rows)}):"]
        for r in rows:
            lines.append(f"  {r.get('proposal_id')} [{r.get('status')}] {r.get('skill_name')} ({r.get('permission_tier')})")
        ok = bool(res.get("ok", True))
        _emit(json_mode=args.json, ok=ok, command="proposals", status="ok" if ok else "error", data={"items": rows, "count": len(rows)}, error=None if ok else str(res.get("error") or "failed"), human_text="\n".join(lines))
        return 0 if ok else 1
    if act == "show":
        if not args.proposal_id:
            _emit(json_mode=args.json, ok=False, command="proposals", status="usage_error", error="Proposal ID required.")
            return 2
        prop = get_proposal(args.proposal_id)
        if not prop.get("ok"):
            _emit(json_mode=args.json, ok=False, command="proposals", status="not_found", error=str(prop.get("error") or f"Proposal '{args.proposal_id}' not found."))
            return 1
        _emit(json_mode=args.json, ok=True, command="proposals", status="ok", data=prop, human_text=str(prop.get("diff_preview") or prop.get("skill_name")))
        return 0
    if act == "review":
        if not args.proposal_id or args.decision not in {"approved_for_merge", "rejected"}:
            _emit(json_mode=args.json, ok=False, command="proposals", status="usage_error", error="Usage: aero proposals review <id> <approved_for_merge|rejected> [--note N]")
            return 2
        res = review_proposal(args.proposal_id, decision=args.decision, note=args.note)
        ok = bool(res.get("ok"))
        _emit(json_mode=args.json, ok=ok, command="proposals", status="ok" if ok else "error", data=res, error=None if ok else str(res.get("error") or "review failed"), human_text=str(res.get("message") or res.get("error") or ""))
        return 0 if ok else 1
    return 2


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
    if cmd == "integrations":
        return _cmd_integrations(args)
    if cmd == "apps":
        from .app_registry import probe_app_capabilities

        rows = probe_app_capabilities()
        lines = [f"App Capability Registry ({len(rows)} apps):"]
        for r in rows:
            lines.append(
                f"  {r['app_id']:14s} [{r['active_method']:14s}] auth={str(r['auth_ready']):10s} rel={r['reliability']:6s} — {r['note']}"
            )
        _emit(json_mode=args.json, ok=True, command="apps", status="ok", data=rows, human_text="\n".join(lines))
        return 0
    if cmd == "eval":
        return _cmd_eval(args)
    if cmd == "tray":
        return _cmd_tray(args)
    if cmd == "bar":
        return _cmd_bar(args)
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
    if cmd == "calendar":
        return _cmd_calendar(args)
    if cmd == "dashboard":
        return _cmd_dashboard(args)
    if cmd == "gaps":
        return _cmd_gaps(args)
    if cmd == "undo":
        return _cmd_undo(args)
    if cmd == "triggers":
        return _cmd_triggers(args)
    if cmd == "index":
        return _cmd_index(args)
    if cmd == "missions-ui":
        return _cmd_missions_ui(args)
    if cmd == "proposals":
        return _cmd_proposals(args)
    if cmd == "vision":
        return _cmd_vision(args)
    if cmd == "connect":
        return _cmd_connect(args)
    if cmd == "credentials":
        return _cmd_credentials(args)
    if cmd == "task":
        return _cmd_task(args)
    if cmd == "resume":
        return _cmd_resume(args)
    if cmd == "mcp":
        return _cmd_mcp(args)
    if cmd == "resources":
        return _cmd_resources(args)
    if cmd == "route":
        return _cmd_route(args)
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
    if cmd == "replay":
        return _cmd_replay(args)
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
