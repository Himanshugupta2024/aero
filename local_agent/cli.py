"""Minimal, zero-bloat global Windows terminal CLI (`aero`) for Aero local agent."""

from __future__ import annotations

import argparse
import asyncio
import getpass
import json
import math
import os
import re
import shlex
import sys
import time
import urllib.request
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
from .version import AERO_VERSION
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

from . import cli_jobs as _cli_jobs
from . import cli_learn as _cli_learn
from . import cli_ops as _cli_ops
from .cli_ops import (
    _OLLAMA_PROBE_URL,
    _WHISPER_PROBE_URL,
    _collect_model_availability,
    _fetch_json_get,
    _last_utterance_info,
    _memory_headroom,
    _probe_port,
    _running_aero_processes,
    _vram_headroom,
)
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


class _AeroArgumentParser(argparse.ArgumentParser):
    """ArgumentParser keeping 'mcp add ... -- <cmd> [args...]' compatible on Python 3.11."""

    def parse_args(self, args=None, namespace=None):  # type: ignore[override]
        raw = list(sys.argv[1:] if args is None else args)
        if "--" in raw:
            dash = raw.index("--")
            head, tail = raw[:dash], raw[dash + 1 :]
            if "mcp" in head and "add" in head:
                ns = super().parse_args(head, namespace=namespace)
                if getattr(ns, "command", None) == "mcp" and getattr(ns, "mcp_action", None) == "add":
                    ns.cmd_args = list(getattr(ns, "cmd_args", None) or []) + tail
                    return ns
        return super().parse_args(args, namespace=namespace)


def build_parser() -> argparse.ArgumentParser:
    common = _common_flags(suppress_defaults=True)
    root = _AeroArgumentParser(
        prog="aero",
        description="Aero local Windows AI & voice CLI agent",
        parents=[_common_flags(suppress_defaults=False)],
    )
    root.add_argument("--version", action="version", version=f"Aero {AERO_VERSION}")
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
    p_mem.add_argument("action", nargs="?", default="list", choices=("list", "add", "macro", "recall", "search", "show", "edit", "forget", "export", "history", "stats"))
    p_mem.add_argument("items", nargs="*", help="Arguments for memory action")
    p_mem.add_argument("--source", choices=("user_stated", "tool_verified", "inferred"), default="user_stated", help="Trust source tag for add/edit")
    p_mem.add_argument("--ttl-days", type=float, default=None, help="Optional expiration TTL in days for non-user_stated facts")
    p_mem.add_argument("--out", default="", help="Output JSON file path for 'memory export'")
    p_mem.add_argument("--app", default="", help="Optional app filter for 'memory history'")
    p_mem.add_argument("--days", type=float, default=None, help="Optional lookback window in days for 'memory history'")

    p_con = subs.add_parser("contacts", help="Manage saved WhatsApp contacts", parents=[common])
    p_con.add_argument("action", nargs="?", default="list", choices=("list", "add", "alias", "resolve"))
    p_con.add_argument("items", nargs="*", help="Arguments for contacts action")

    p_brain = subs.add_parser("brain", help="Inspect or configure AI providers", parents=[common])
    p_brain.add_argument(
        "action",
        nargs="?",
        default="status",
        choices=("status", "use", "key", "remove-key", "list-providers", "add-provider", "remove-provider", "byo", "vault-status", "vault-migrate", "cognitive"),
    )
    p_brain.add_argument("--trace", action="store_true", help="With 'cognitive': include recent scrubbed trace rows")
    p_brain.add_argument("--proposals", action="store_true", help="With 'cognitive': include pending learning proposals")
    p_brain.add_argument("--validate", action="store_true", help="With 'cognitive': run dry-run live-validation preflight & mic probe (zero desktop actions)")
    p_brain.add_argument("--limit", type=int, default=10, help="With 'cognitive': max trace/proposal rows")
    p_brain.add_argument("items", nargs="*", help="Mode, provider name, or [key]")
    p_brain.add_argument("--base-url", default="", help="OpenAI-compatible or Anthropic base URL for add-provider / byo add")
    p_brain.add_argument("--vision", action="store_true", help="Mark custom provider as multimodal (supports images)")
    p_brain.add_argument("--env-var", default="", help="Custom .env variable name for add-provider / byo add")
    p_brain.add_argument("--protocol", default="", help="BYO protocol override (openai-compatible|anthropic)")
    p_brain.add_argument("--delete-key", action="store_true", help="Also remove .env key on remove-provider / byo remove")
    p_brain.add_argument("--purge-backup", action="store_true", help="On vault-migrate, remove existing .env*.bak files after verified migration")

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
    p_resv.add_argument("action", nargs="?", default="video", choices=("video", "list", "work"))
    p_resv.add_argument("--yesterday", action="store_true", help="Prefer yesterday's calendar day")
    p_resv.add_argument("--query", default="", help="Optional title keyword filter")
    p_resv.add_argument("--limit", type=int, default=15)
    p_resv.add_argument("--list", action="store_true", dest="list_only", help="With 'work': list unfinished tasks without executing")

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
    p_rep.add_argument("--mission-id", default="", help="Export scrubbed offline replay fixture from a mission ID")
    p_rep.add_argument("--out", default="", help="Destination JSON/JSONL path for --export-from or --mission-id")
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

    p_task = subs.add_parser("task", help="Aero 3.0 autonomous mission engine (plan, run, pause, resume, approve, cancel, report, trace, skills, artifacts)", parents=[common])
    p_task.add_argument("action", nargs="?", default="list", help="Subcommand (status|list|pause|resume|cancel|approve|report|trace|skills|artifacts) or a natural-language goal")
    p_task.add_argument("items", nargs="*", help="Mission ID or goal words")
    p_task.add_argument("--status", dest="filter_status", default="", help="Optional status filter for 'task list'")
    p_task.add_argument("--step", default="", help="Optional step_id for 'task approve <id>'")
    p_task.add_argument("--role", default="", help="Optional role filter (decide|brain|motor|verify) for 'task trace'")
    p_task.add_argument("--errors-only", action="store_true", help="With 'task trace', show only error/failed entries")
    p_task.add_argument("--replay", action="store_true", help="Zero-side-effect replay simulation")
    p_task.add_argument("--agentic", action="store_true", help="Use bounded observe -> decide -> verify -> reflect loop")
    p_task.add_argument("--budget", choices=("quick", "normal", "long"), default="normal", help="Execution budget profile (quick=60s, normal=600s, long=3600s)")
    p_task.add_argument("--live", action="store_true", help="With 'task skills', probe live reachability")
    p_task.add_argument("--digest", action="store_true", help="With 'task report', show factual multi-run SQLite digest")
    p_task.add_argument("--hours", type=float, default=None, help="With 'task report', lookback window in hours for multi-run digest")

    p_eval = subs.add_parser("eval", help="Run unified offline routing + visual + safety evaluation suite", parents=[common])
    p_eval.add_argument("--save", action="store_true", help="Save JSON report under ~/.aero/runs/")
    p_eval.add_argument("--baseline", default="", help="Optional baseline JSON path for regression diffing")
    p_eval.add_argument("--with-logs", action="store_true", help="Include aggregate latency summary from utterances.jsonl")

    p_logs = subs.add_parser("logs", help="Tail recent scrubbed logs or summarize voice latency", parents=[common])
    p_logs.add_argument("--source", choices=("utterances", "whisper", "ollama", "runs"), default="utterances")
    p_logs.add_argument("-n", "--lines", type=int, default=20)
    p_logs.add_argument("--mission", default="", help="Filter run logs by mission task_id (with --source runs)")
    p_logs.add_argument("--role", default="", help="Filter run logs by role (decide|brain|motor|verify)")
    p_logs.add_argument("--errors-only", action="store_true", help="Filter run logs to errors/failures only")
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
    p_vis.add_argument("action", nargs="?", default="status", choices=("targets", "status", "start", "watch", "pause", "resume", "stop", "recall", "consent"))
    p_vis.add_argument("subaction", nargs="?", default="status", choices=("status", "grant", "revoke"), help="Subaction for 'aero vision consent' (status|grant|revoke)")
    p_vis.add_argument("--window", type=int, default=0, help="Target HWND for window capture (preferred)")
    p_vis.add_argument("--monitor", type=int, default=0, help="Monitor index (1-based) for explicit full-monitor capture")
    p_vis.add_argument("--title", default="", help="Optional expected title substring guard for --window")
    p_vis.add_argument("--fps", type=float, default=12.0, help="Target local capture FPS (0.5-30, default 12)")
    p_vis.add_argument("--seconds", type=float, default=5.0, help="Bounded capture duration in seconds (0.2-60, default 5)")
    p_vis.add_argument("--continuous", action="store_true", help="Run 'aero vision watch' continuously until Esc x2, stop signal, or Ctrl+C")
    p_vis.add_argument("--mode", default="local_diff", choices=("local_diff", "gemini_live"), help="Watch mode (local_diff default; gemini_live requires verified --cloud-consent token)")
    p_vis.add_argument("--keywords", default="", help="Comma-separated watch keywords for alert triggers")
    p_vis.add_argument("--ollama-filter", action="store_true", help="Filter significant screen deltas through local Ollama (qwen3.5:2b)")
    p_vis.add_argument("--cloud-consent", "--consent-token", dest="cloud_consent", default="", help="Explicit consent token to enable opt-in Gemini Live WebSocket streaming")
    p_vis.add_argument("--provider", default="", help="Cloud vision provider ID for 'aero vision consent' (e.g. gemini_live_ws, openai_gpt_live_1_2)")
    p_vis.add_argument("--ttl-hours", type=float, default=24.0, help="Consent token TTL in hours for 'aero vision consent grant' (default: 24)")
    p_vis.add_argument("--backend", default="auto", choices=("auto", "mss", "wgc"), help="Capture backend (auto prefers WGC bridge when built)")
    p_vis.add_argument("--changed-only", action="store_true", help="Negotiate AWGC v3 native changed-frame gating (default keeps AWGC v2 compatibility)")
    p_vis.add_argument("--heartbeat-ms", type=int, default=2000, help="AWGC v3 heartbeat frame interval in ms (250-30000, default 2000)")
    p_vis.add_argument("--change-threshold", type=float, default=0.03, help="AWGC v3 tile luma delta threshold (0.002-0.5, default 0.03)")
    p_vis.add_argument("--perceive", action="store_true", help="Enable UIA-first + local WinRT OCR fallback on ROI change")
    p_vis.add_argument("--remember", action="store_true", help="Opt-in: save scrubbed, non-sensitive UIA/OCR summaries to local SQLite memory (requires --perceive)")
    p_vis.add_argument("--query", default="", help="Optional search query for 'aero vision recall'")
    p_vis.add_argument("--limit", type=int, default=5, help="Max observations returned by 'aero vision recall' (1-20)")

    p_conn = subs.add_parser("connect", help="Preview, apply, inspect, or remove Aero Desktop MCP client configs (backup-first)", parents=[common])
    p_conn.add_argument("target", nargs="?", default="status", help="status|remove|all|codex|claude-code|cursor|antigravity|opencode")
    p_conn.add_argument("client", nargs="?", default="", help="Client name when target is 'remove'")
    p_conn.add_argument("--apply", action="store_true", help="Write backup + updated config (default is read-only preview)")
    p_conn.add_argument("--project", default="", help="Optional project directory for project-local MCP configs")

    p_rec = subs.add_parser("record", help="Opt-in semantic UIA workflow recorder (never records raw pixels or passwords)", parents=[common])
    p_rec.add_argument("action", nargs="?", default="status", choices=("start", "capture", "stop", "status", "review", "save", "discard"))
    p_rec.add_argument("name", nargs="?", default="", help="Draft playbook name for 'review'/'save'")
    p_rec.add_argument("--description", default="", help="Optional description for draft playbook")
    p_rec.add_argument("--trigger", action="append", default=[], help="Optional trigger phrase (repeatable)")
    p_rec.add_argument("--seconds", type=float, default=20.0, help="Bounded live capture duration in seconds (1-120)")
    p_rec.add_argument("--max-steps", type=int, default=12, help="Max semantic steps to capture (1-12)")
    p_rec.add_argument("--approve", action="store_true", help="Explicitly approve saving the draft playbook to disk")

    p_mode = subs.add_parser("mode", help="Inspect or switch Aero Safety & Autonomy mode (safe|review|auto|turbo|status)", parents=[common])
    p_mode.add_argument("target", nargs="?", default="status", choices=("status", "safe", "review", "auto", "turbo"))
    p_mode.add_argument("--persist", action="store_true", help="Persist as default mode across restarts")
    p_mode.add_argument("--task", action="store_true", help="Apply temporarily for the active task only")
    return root


def _cmd_mode(args: argparse.Namespace) -> int:
    from .autonomy_modes import MODE_LABELS, get_mode_manager, is_less_restrictive

    mgr = get_mode_manager()
    tgt = str(args.target or "status").strip().lower()
    if tgt == "status":
        sn = mgr.snapshot()
        lines = [
            f"Autonomy Mode : {sn['effective_label']} ({sn['effective_mode']})",
            f"Default Mode  : {sn['default_mode']} | Session: {sn['session_mode']} | Task: {sn['task_mode'] or '-'}",
            f"Extra Confirm : {'ON' if sn['extra_confirm_prompts'] else 'OFF'} (mandatory invariants PERMANENTLY ON: {len(sn['mandatory_invariants'])})",
        ]
        if sn.get("last_blocked"):
            lb = sn["last_blocked"]
            lines.append(f"Last Blocked  : {lb['action']} [{lb['risk_class']}] — {lb['reason']}")
        _emit(json_mode=args.json, ok=True, command="mode", status="ok", data=sn, human_text="\n".join(lines))
        return 0
    scope = "default" if args.persist else ("task" if args.task else "session")
    cur = mgr.effective_mode
    relaxing = is_less_restrictive(cur, tgt)
    if relaxing and not args.yes:
        if not sys.stdin.isatty():
            _emit(
                json_mode=args.json,
                ok=False,
                command="mode",
                status="confirmation_required",
                error=f"Switching {cur} -> {tgt} relaxes autonomy; re-run with --yes to confirm.",
            )
            return 2
        ans = input(f"Switch from {MODE_LABELS[cur]} to less restrictive {MODE_LABELS[tgt]} ({scope})? [y/N]: ").strip().lower()
        if ans not in {"y", "yes"}:
            _emit(json_mode=args.json, ok=False, command="mode", status="cancelled", human_text="Mode change cancelled.")
            return 1
    res = mgr.set_mode(tgt, scope=scope, actor="cli", reason="cli_mode_command", confirm_relaxed=True)
    ok = bool(res.get("ok"))
    _emit(
        json_mode=args.json,
        ok=ok,
        command="mode",
        status="ok" if ok else "error",
        data={**res, "snapshot": mgr.snapshot()},
        error=None if ok else str(res.get("error") or res.get("message") or "mode switch failed"),
        human_text=str(res.get("message") or res.get("error") or ""),
    )
    return 0 if ok else 1


def _cmd_record(args: argparse.Namespace) -> int:
    from .workflow_recorder import (
        WorkflowRecorder,
        approve_and_save_playbook,
        capture_live_demo,
        clear_recording_session,
        load_recording_session,
        save_recording_session,
    )

    act = str(getattr(args, "action", "status") or "status").lower()
    if act == "capture":
        rec = WorkflowRecorder()
        res_cap = capture_live_demo(
            rec,
            max_seconds=float(getattr(args, "seconds", 20.0) or 20.0),
            max_steps=int(getattr(args, "max_steps", 12) or 12),
        )
        ok_w, err_w = save_recording_session(rec)
        ok_all = bool(res_cap.get("ok") and ok_w)
        _emit(
            json_mode=args.json,
            ok=ok_all,
            command="record",
            status="captured" if ok_all else "capture_error",
            data={**res_cap, "session": rec.to_session_dict()},
            human_text=(
                f"Captured {res_cap.get('recorded', 0)} semantic step(s) in {res_cap.get('elapsed_s', 0)}s "
                f"(blocked={res_cap.get('blocked', 0)}, skipped={res_cap.get('skipped_unreadable', 0)}). "
                "Run 'aero record review <name>' then 'aero record save <name> --approve'."
            )
            if ok_all
            else str(res_cap.get("reason") or err_w),
            error=None if ok_all else str(res_cap.get("reason") or err_w),
        )
        return 0 if ok_all else 1

    if act == "start":
        rec = WorkflowRecorder()
        rec.start()
        ok_w, err_w = save_recording_session(rec)
        _emit(
            json_mode=args.json,
            ok=ok_w,
            command="record",
            status="recording" if ok_w else "io_error",
            data=rec.to_session_dict(),
            human_text="Semantic recording started (IsPassword & sensitive windows blocked; zero pixels saved)." if ok_w else err_w,
            error=None if ok_w else err_w,
        )
        return 0 if ok_w else 1

    if act == "discard":
        clear_recording_session()
        _emit(json_mode=args.json, ok=True, command="record", status="discarded", data={"discarded": True}, human_text="Recording session discarded.")
        return 0

    rec = load_recording_session()
    if act == "stop":
        steps = rec.stop()
        ok_w, err_w = save_recording_session(rec)
        _emit(
            json_mode=args.json,
            ok=ok_w,
            command="record",
            status="stopped" if ok_w else "io_error",
            data=rec.to_session_dict(),
            human_text=f"Recording stopped ({len(steps)} semantic step(s), {rec.blocked_events} sensitive event(s) blocked).",
            error=None if ok_w else err_w,
        )
        return 0 if ok_w else 1

    if act == "status":
        d = rec.to_session_dict()
        _emit(
            json_mode=args.json,
            ok=True,
            command="record",
            status="recording" if d["recording"] else "idle",
            data=d,
            human_text=f"Recorder: {'recording' if d['recording'] else 'idle'} steps={len(d['steps'])} blocked={d['blocked_events']}",
        )
        return 0

    pb_name = str(getattr(args, "name", "") or "").strip() or "recorded_workflow"
    try:
        draft = rec.build_draft_playbook(
            pb_name,
            description=str(getattr(args, "description", "") or ""),
            triggers=list(getattr(args, "trigger", None) or []),
        )
    except ValueError as exc:
        _emit(json_mode=args.json, ok=False, command="record", status="empty", error=str(exc))
        return 2

    if act == "review":
        _emit(
            json_mode=args.json,
            ok=True,
            command="record",
            status="pending_user_review",
            data=draft,
            human_text=f"Draft playbook '{draft['name']}' ({len(draft['steps'])} step(s), requires_confirm={draft['requires_confirm']}). Run with 'save --approve' to persist.",
        )
        return 0

    ok_s, msg_s, path_s = approve_and_save_playbook(draft, approved_by_user=bool(getattr(args, "approve", False)))
    if ok_s:
        clear_recording_session()
    _emit(
        json_mode=args.json,
        ok=ok_s,
        command="record",
        status="saved" if ok_s else "approval_required",
        data={"path": str(path_s) if path_s else "", "draft": draft},
        human_text=msg_s,
        error=None if ok_s else msg_s,
    )
    return 0 if ok_s else 2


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
    if act == "stats":
        st = mem.memory_stats()
        counts = st["counts"]
        kb = st["db_size_bytes"] / 1024.0
        human = (
            f"Memory DB: {st['path']} ({kb:.1f} KB | fts5={'yes' if st['fts5_available'] else 'no'} | expired_ttl={st['expired_ttl_facts']})\n"
            + "\n".join(f"  {k:20s}: {v}" for k, v in counts.items())
        )
        _emit(json_mode=args.json, ok=True, command="memory", status="ok", data=st, human_text=human)
        return 0
    if act == "history":
        limit = int(items[0]) if items and items[0].isdigit() else 10
        app_f = str(getattr(args, "app", "") or "").strip()
        days_f = getattr(args, "days", None)
        eps_raw = mem.recent_episodes(limit=limit, app=app_f, days=days_f, include_ts=True)
        eps = [{"ts": float(ts), "command": c, "outcome": o, "app": a} for ts, c, o, a in eps_raw]
        human = "\n".join(f"  [{e['app'] or '-'}] {e['command']} -> {e['outcome']}" for e in eps) if eps else "No matching history."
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
    if act == "cognitive":
        from .cognitive import get_shared_core
        from .learning import LearningEngine
        from .skill_registry import build_default_registry

        mem = MemoryStore()
        if getattr(args, "validate", False):
            from .cognitive.capability_intel import audit_capabilities
            from .cognitive.live_validation import probe_microphone_readonly, run_live_validation
            from .process_supervisor import ProcessSupervisor
            from .resource_budget import get_shared_resource_budget
            from .voice_diagnostics import run_readonly_voice_report

            reg = build_default_registry()
            val_rep = run_live_validation(dry_run=True)
            mic_rep = probe_microphone_readonly()
            aud = audit_capabilities(reg, pressure_level=str(val_rep["preflight"]["level"]), use_adapter_probe=True, live_probe=False)
            sup_rep = ProcessSupervisor().inspect_all(prune_orphans=False)
            budget_rep = get_shared_resource_budget().snapshot()
            voice_rep = run_readonly_voice_report(limit=100, include_mic_probe=False)
            out_data = {
                "mode": get_shared_core(memory=mem, registry=reg).mode.value,
                "validation": val_rep,
                "microphone": mic_rep,
                "supervisor": sup_rep,
                "resource_budget": budget_rep,
                "voice_diagnostics": voice_rep,
                "capability_health": {
                    "total": aud["total"],
                    "available_count": aud["available_count"],
                    "unconfigured_count": aud["unconfigured_count"],
                    "verified_e2e_count": aud["verified_e2e_count"],
                    "verification_maturity": aud["verification_maturity"],
                    "probed_at": aud["probed_at"],
                },
            }
            human = (
                f"Validation dry-run: mode={val_rep['mode']} | executed={val_rep['executed_count']} "
                f"| pressure={val_rep['preflight']['level']} | mic_available={mic_rep['available']} "
                f"| e2e_verified={aud['verified_e2e_count']}/{aud['total']} "
                f"| supervisor_healthy={sup_rep['healthy']} | bottleneck={voice_rep.get('bottleneck_stage') or 'none'}"
            )
            _emit(json_mode=args.json, ok=True, command="brain", status="ok", data=out_data, human_text=human)
            return 0
        core = get_shared_core(memory=mem)
        snap = core.get_status_snapshot()
        lim = max(1, min(50, int(getattr(args, "limit", 10) or 10)))
        traces: list[dict[str, Any]] = []
        if getattr(args, "trace", False) and core.trace_path.is_file():
            try:
                for ln in core.trace_path.read_text(encoding="utf-8", errors="ignore").splitlines()[-lim:]:
                    if ln.strip():
                        traces.append(json.loads(ln))
            except Exception:
                pass
        proposals: list[dict[str, Any]] = []
        if getattr(args, "proposals", False):
            rq = LearningEngine(mem).review_queue(scan_habits_now=False)
            for grp in ("pending_aliases", "pending_failures", "pending_patterns", "pending_preferences"):
                for it in (rq.get(grp) or [])[:lim]:
                    if isinstance(it, dict):
                        proposals.append({"group": grp, "item_id": it.get("item_id"), "status": it.get("status")})
        out_data = {**snap, "traces": traces, "proposals": proposals}
        human = f"Cognitive Core mode={snap['mode']} | active={snap['active']} | traces={snap['trace_count']} | pending_lessons={snap['pending_learning_count']}"
        _emit(json_mode=args.json, ok=True, command="brain", status="ok", data=out_data, human_text=human)
        return 0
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
    if act == "byo":
        from . import byo_config

        sub = (items[0].strip().lower() if items else "list")
        rest = items[1:]
        if sub == "presets":
            presets = byo_config.list_byo_presets()
            human = "\n".join(
                f"  {p['name']:<18} proto={p['protocol']:<17} url={p['base_url']} model={p['default_model']}"
                for p in presets
            )
            _emit(json_mode=args.json, ok=True, command="brain", status="ok", data=presets, human_text=human)
            return 0
        if sub == "list":
            rows = byo_config.list_byo_providers(brain)
            human = "\n".join(
                f"  {r['name']:<18} [{r['source']:<7}] proto={r['protocol']:<17} model={r['model']} [{'SET' if r['key_set'] else 'no-key'}]"
                for r in rows
            )
            _emit(json_mode=args.json, ok=True, command="brain", status="ok", data=rows, human_text=human)
            return 0
        if sub == "export-toml":
            snippet = byo_config.export_aero_core_toml_snippet(brain)
            _emit(json_mode=args.json, ok=True, command="brain", status="ok", data={"toml": snippet}, human_text=snippet)
            return 0
        if sub == "add":
            if not rest:
                _emit(json_mode=args.json, ok=False, command="brain", status="usage_error", error="Usage: aero brain byo add <name> [--base-url URL] [--model M] [--env-var VAR] [--vision] [--stdin]")
                return 2
            pname = rest[0]
            preset = byo_config.BYO_PRESETS.get(pname.strip().lower(), {})
            is_local = (args.base_url or str(preset.get("base_url") or "")).lower().startswith(("http://127.0.0.1", "http://localhost", "http://[::1]"))
            api_key = byo_config.read_key_from_input(pname, use_stdin=bool(args.stdin), is_local=is_local)
            ok, msg = byo_config.configure_byo_provider(
                brain,
                pname,
                base_url=args.base_url,
                model=args.model or "",
                api_key_env=args.env_var,
                api_key=api_key,
                vision=True if args.vision else None,
                protocol=getattr(args, "protocol", "") or "",
            )
            _emit(json_mode=args.json, ok=ok, command="brain", status="ok" if ok else "error", data={"message": msg}, human_text=msg if ok else None, error=None if ok else msg)
            return 0 if ok else 1
        if sub == "test":
            if not rest:
                _emit(json_mode=args.json, ok=False, command="brain", status="usage_error", error="Usage: aero brain byo test <name>")
                return 2
            res = byo_config.probe_byo_provider(brain, rest[0])
            human = (
                f"OK {res['name']} ({res['protocol']}, {res.get('model','')}) in {res['latency_ms']} ms"
                if res["ok"]
                else f"FAIL {res['name']}: {res['error']}"
            )
            _emit(json_mode=args.json, ok=bool(res["ok"]), command="brain", status="ok" if res["ok"] else "error", data=res, human_text=human if res["ok"] else None, error=None if res["ok"] else res["error"])
            return 0 if res["ok"] else 1
        if sub == "remove":
            if not rest:
                _emit(json_mode=args.json, ok=False, command="brain", status="usage_error", error="Usage: aero brain byo remove <name> [--delete-key]")
                return 2
            ok, msg = byo_config.remove_byo_provider(brain, rest[0], delete_key=bool(args.delete_key))
            _emit(json_mode=args.json, ok=ok, command="brain", status="ok" if ok else "not_found", data={"message": msg}, human_text=msg if ok else None, error=None if ok else msg)
            return 0 if ok else 1
        _emit(json_mode=args.json, ok=False, command="brain", status="usage_error", error="Usage: aero brain byo <presets|list|add|test|remove|export-toml>")
        return 2
    if act == "vault-status":
        from . import api_key_vault

        st = api_key_vault.vault_status(brain)
        human = (
            f"Vault available={st['available']} ({st['reason']}) | "
            f"in_vault={len(st['vault_keys'])} | plaintext_env={len(st['env_plaintext_keys'])} | "
            f"env_backups={len(st['env_backup_files'])}"
        )
        _emit(json_mode=args.json, ok=True, command="brain", status="ok", data=st, human_text=human)
        return 0
    if act == "vault-migrate":
        from . import api_key_vault

        res = api_key_vault.migrate_env_keys_to_vault(brain, purge_backups=bool(getattr(args, "purge_backup", False)))
        human = (
            f"Migrated {len(res['migrated'])} key(s) to Windows Credential Manager"
            + (f"; purged {len(res['purged_backups'])} backup(s)" if res.get("purged_backups") else "")
            + (f"; {len(res['env_backups_remaining'])} backup(s) remaining (pass --purge-backup to delete)" if res.get("env_backups_remaining") else "")
            if res["ok"]
            else (res.get("error") or "; ".join(res.get("errors") or ["migration failed"]))
        )
        _emit(json_mode=args.json, ok=bool(res["ok"]), command="brain", status="ok" if res["ok"] else "error", data=res, human_text=human if res["ok"] else None, error=None if res["ok"] else human)
        return 0 if res["ok"] else 1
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
    mid = str(getattr(args, "mission_id", "") or "").strip()
    if mid:
        from .mission_engine import MissionEngine
        from .mission_trace import export_mission_replay_fixture

        out_raw = str(getattr(args, "out", "") or "").strip()
        if not out_raw:
            _emit(json_mode=args.json, ok=False, command="replay", status="usage_error", error="Usage: aero replay --mission-id <id> --out <path.json>")
            return 2
        eng = MissionEngine(memory=MemoryStore(), brain=_make_brain(args))
        secs = eng.brain._active_secrets() if eng.brain is not None and hasattr(eng.brain, "_active_secrets") else ()
        res = export_mission_replay_fixture(mid, Path(out_raw), store=eng.store, telemetry_path=eng.telemetry_path, secrets=secs)
        ok = bool(res.get("ok"))
        human = f"Exported scrubbed replay fixture for {res.get('task_id')} ({res.get('steps')} steps) -> {res.get('path')}" if ok else ""
        _emit(json_mode=args.json, ok=ok, command="replay", status="ok" if ok else "error", data=res, human_text=human or None, error=None if ok else str(res.get("error") or "export failed"))
        return 0 if ok else 1
    return _cli_ops._cmd_replay(args, cli_mod=sys.modules[__name__])


def _cmd_doctor(args: argparse.Namespace) -> int:
    return _cli_ops._cmd_doctor(args, cli_mod=sys.modules[__name__])


def _cmd_status(args: argparse.Namespace) -> int:
    return _cli_ops._cmd_status(args, cli_mod=sys.modules[__name__])


def _cmd_logs(args: argparse.Namespace) -> int:
    return _cli_ops._cmd_logs(args, cli_mod=sys.modules[__name__])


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
                        print("\x1b[2J\x1b[H", end="", flush=True)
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
    return _cli_jobs._cmd_email(args, cli_mod=sys.modules[__name__])


def _cmd_resume(args: argparse.Namespace) -> int:
    if str(getattr(args, "action", "") or "") == "work":
        from .executor import WindowsExecutor
        from .work_resume import list_unfinished_work

        mem = MemoryStore()
        q = str(getattr(args, "query", "") or "").strip()
        lim = max(1, min(20, int(getattr(args, "limit", 5) or 5)))
        if getattr(args, "list_only", False) or getattr(args, "dry_run", False):
            items = list_unfinished_work(memory=mem, query=q, limit=lim)
            human = (
                "\n".join(f"  [{i + 1}] {it['source'].upper()} {it['status']} — {it['title']} ({it.get('next_step') or ''})" for i, it in enumerate(items))
                if items
                else "No unfinished missions, goal checkpoints, or saved projects found."
            )
            _emit(json_mode=bool(getattr(args, "json", False)), ok=True, command="resume", status="ok", data={"items": items}, human_text=human)
            return 0
        ex = WindowsExecutor(memory=mem)
        res = ex.run_one(Intent("resume_work", target=q, args={"finish": True}, raw_text=f"resume work {q}".strip()), reply_lang="en")
        _emit(
            json_mode=bool(getattr(args, "json", False)),
            ok=res.ok,
            command="resume",
            status=res.action_taken or ("ok" if res.ok else "failed"),
            data={"message": res.message, "verified": res.verified},
            human_text=res.message,
            error=None if res.ok else res.message,
        )
        return 0 if res.ok else 1
    return _cli_jobs._cmd_resume(args, cli_mod=sys.modules[__name__])


def _cmd_jobs(args: argparse.Namespace) -> int:
    return _cli_jobs._cmd_jobs(args, cli_mod=sys.modules[__name__])


def _cmd_learn(args: argparse.Namespace) -> int:
    return _cli_learn._cmd_learn(args, cli_mod=sys.modules[__name__])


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
    return _cli_ops._cmd_resources(args, cli_mod=sys.modules[__name__])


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

    if act_low == "trace":
        from .mission_trace import build_mission_trace, format_mission_trace

        tid = items[0].strip() if items else ""
        secs = eng.brain._active_secrets() if eng.brain is not None and hasattr(eng.brain, "_active_secrets") else ()
        trace = build_mission_trace(
            tid,
            store=eng.store,
            telemetry_path=eng.telemetry_path,
            artifact_store=eng.artifacts,
            role_filter=str(getattr(args, "role", "") or ""),
            errors_only=bool(getattr(args, "errors_only", False)),
            secrets=secs,
        )
        if trace is None:
            _emit(json_mode=args.json, ok=False, command="task", status="not_found", error=f"Mission '{tid or 'latest'}' not found.")
            return 1
        _emit(json_mode=args.json, ok=True, command="task", status="ok", data=trace, human_text=format_mission_trace(trace))
        return 0

    if act_low in {"status", "report"}:
        tid = items[0].strip() if items else ""
        hours_opt = getattr(args, "hours", None)
        want_digest = act_low == "report" and (
            bool(getattr(args, "digest", False))
            or hours_opt is not None
            or tid.lower() in {"all", "summary", "digest"}
        )
        if want_digest:
            from .run_report import build_run_report, format_run_report_markdown

            hrs = 24.0 if hours_opt is None else max(0.01, float(hours_opt))
            filter_tid = "" if (not tid or tid.lower() in {"all", "summary", "digest"}) else tid
            facts = build_run_report(
                eng.store,
                since_ts=(time.time() - hrs * 3600.0) if not filter_tid else None,
                task_id=filter_tid,
            )
            _emit(
                json_mode=args.json,
                ok=True,
                command="task",
                status="ok",
                data=facts,
                human_text=format_run_report_markdown(facts),
            )
            return 0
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
    def _task_exit_code(status: str) -> int:
        if status in {"COMPLETED", "WAITING_APPROVAL"}:
            return 0
        if status == "PARTIAL":
            return 2
        return 1

    if force_agentic:
        out = _run_with_killswitch(lambda ks: eng.run_agentic(goal, dry_run=replay, killswitch=ks, budget_profile=budget_prof))
        human = format_mission_report(out) if not args.json else ""
        st_a = str(out.get("status") or "")
        _emit(json_mode=args.json, ok=st_a in {"COMPLETED", "WAITING_APPROVAL"}, command="task", status=st_a, data=out, human_text=human)
        return _task_exit_code(st_a)
    created = eng.create_and_plan(goal, replay=replay, use_llm=bool(not replay and getattr(eng, "brain", None) is not None))
    if not replay and created.get("status") == "FAILED" and getattr(eng, "brain", None) is not None:
        err_l = str(created.get("error") or "").lower()
        if "no valid plan" in err_l or "could not plan" in err_l or "no matching" in err_l or "unsupported" in err_l:
            out = _run_with_killswitch(lambda ks: eng.run_agentic(goal, dry_run=replay, killswitch=ks, budget_profile=budget_prof))
            human = format_mission_report(out) if not args.json else ""
            st_f = str(out.get("status") or "")
            _emit(json_mode=args.json, ok=st_f in {"COMPLETED", "WAITING_APPROVAL"}, command="task", status=st_f, data=out, human_text=human)
            return _task_exit_code(st_f)
    if created.get("status") in {"CLARIFICATION", "FAILED"}:
        _emit(json_mode=args.json, ok=created.get("status") == "CLARIFICATION", command="task", status=str(created.get("status")), data=created, human_text=f"[{created['status']}] {created['task_id']}: {created.get('result_summary') or created.get('error')}")
        return 0 if created.get("status") == "CLARIFICATION" else 1
    out = _run_with_killswitch(lambda ks: eng.run_mission(str(created["task_id"]), dry_run=replay, killswitch=ks, budget_profile=budget_prof))
    human = format_mission_report(out) if not args.json else ""
    st_m = str(out.get("status") or "")
    _emit(json_mode=args.json, ok=st_m in {"COMPLETED", "WAITING_APPROVAL"}, command="task", status=st_m, data=out, human_text=human)
    return _task_exit_code(st_m)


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
    if act == "consent":
        from . import cloud_consent

        sub = str(getattr(args, "subaction", "status") or "status").strip().lower()
        provider = str(getattr(args, "provider", "") or "").strip()
        if sub == "status":
            st = cloud_consent.consent_status(provider or None)
            if provider:
                state_lbl = "active" if st.get("active") else ("expired" if st.get("expired") else "denied")
                txt = f"Consent [{st.get('provider')}]: {state_lbl} (remaining_s={st.get('remaining_s', 0.0)})"
            else:
                provs = st.get("providers") or {}
                lines = [f"Cloud consent policy: {st.get('default_policy', 'deny')} ({len(provs)} provider(s))"]
                for name, info in provs.items():
                    state_lbl = "active" if info.get("active") else ("expired" if info.get("expired") else "denied")
                    lines.append(f"  {name}: {state_lbl} (remaining_s={info.get('remaining_s', 0.0)})")
                txt = "\n".join(lines)
            _emit(json_mode=args.json, ok=True, command="vision", status="ok", data=st, human_text=txt)
            return 0
        if sub == "grant":
            if not provider:
                _emit(
                    json_mode=args.json,
                    ok=False,
                    command="vision",
                    status="usage_error",
                    error="Usage: aero vision consent grant --provider <name> [--ttl-hours 24]",
                )
                return 2
            try:
                ttl_hours = float(getattr(args, "ttl_hours", 24.0))
            except (TypeError, ValueError):
                _emit(json_mode=args.json, ok=False, command="vision", status="usage_error", error="Invalid --ttl-hours value.")
                return 2
            ttl_s = ttl_hours * 3600.0
            if not math.isfinite(ttl_s) or ttl_s <= 0.0:
                _emit(json_mode=args.json, ok=False, command="vision", status="usage_error", error="--ttl-hours must be a positive finite number.")
                return 2
            res = cloud_consent.grant_consent(provider, ttl_s=ttl_s)
            if not res.get("ok"):
                err = str(res.get("error") or "consent_grant_failed")
                status_lbl = "usage_error" if err in {"provider_required", "invalid_ttl"} else "error"
                rc = 2 if status_lbl == "usage_error" else 1
                _emit(json_mode=args.json, ok=False, command="vision", status=status_lbl, data=res, error=err)
                return rc
            txt = f"Granted consent for '{res['provider']}' (expires_at={res['expires_at']})\nToken: {res['token']}"
            _emit(json_mode=args.json, ok=True, command="vision", status="ok", data=res, human_text=txt)
            return 0
        if sub == "revoke":
            if not provider:
                _emit(
                    json_mode=args.json,
                    ok=False,
                    command="vision",
                    status="usage_error",
                    error="Usage: aero vision consent revoke --provider <name>",
                )
                return 2
            res = cloud_consent.revoke_consent(provider)
            if not res.get("ok"):
                err = str(res.get("error") or "consent_revoke_failed")
                _emit(json_mode=args.json, ok=False, command="vision", status="error", data=res, error=err)
                return 1
            txt = (
                f"Revoked consent for '{res['provider']}'."
                if res.get("revoked")
                else f"No consent record found for '{res['provider']}'."
            )
            _emit(json_mode=args.json, ok=True, command="vision", status="ok", data=res, human_text=txt)
            return 0
        _emit(json_mode=args.json, ok=False, command="vision", status="usage_error", error="Usage: aero vision consent <status|grant|revoke>")
        return 2
    if act == "watch":
        from . import cloud_consent
        from .live_watcher import LiveVisionDaemon, resolve_capture_target

        mode = str(getattr(args, "mode", "local_diff") or "local_diff").strip().lower()
        consent_tok = str(getattr(args, "cloud_consent", "") or "").strip()
        cloud_ok = bool(
            mode == "gemini_live"
            and consent_tok
            and cloud_consent.verify_consent_token("gemini_live_ws", consent_tok)
        )
        if mode == "gemini_live" and not cloud_ok:
            reason = "explicit_consent_required" if not consent_tok else "invalid_or_expired_consent_token"
            err_msg = (
                "Gemini Live requires an active consent token for provider 'gemini_live_ws'. "
                "Run 'aero vision consent grant --provider gemini_live_ws' first."
                if not consent_tok
                else "Consent token for 'gemini_live_ws' is invalid, revoked, or expired. Cloud sharing refused."
            )
            _emit(
                json_mode=args.json,
                ok=False,
                command="vision",
                status=reason,
                data={"cloud_sharing": False, "provider": "gemini_live_ws", "reason": reason},
                error=err_msg,
            )
            return 1

        hwnd = int(getattr(args, "window", 0) or 0)
        mon = int(getattr(args, "monitor", 0) or 0)
        if hwnd <= 0 and mon <= 0:
            mon = 1
        ok_t, target, t_err = resolve_capture_target(
            hwnd=hwnd,
            monitor_index=mon,
            title_hint=str(getattr(args, "title", "") or ""),
        )
        if not ok_t or target is None:
            _emit(json_mode=args.json, ok=False, command="vision", status="not_found", error=t_err)
            return 1

        use_perceive = bool(getattr(args, "perceive", True))
        use_remember = bool(getattr(args, "remember", False))
        kw_list = [k.strip() for k in str(getattr(args, "keywords", "") or "").split(",") if k.strip()]
        fps = max(0.5, min(30.0, float(getattr(args, "fps", 6.0) or 6.0)))
        continuous = bool(getattr(args, "continuous", False))
        dur_s = None if continuous else max(0.5, min(300.0, float(getattr(args, "seconds", 15.0) or 15.0)))

        mem_store = None
        if use_remember:
            from .memory import MemoryStore

            mem_store = MemoryStore()

        daemon = LiveVisionDaemon(
            memory_store=mem_store,
            publish_state=True,
            changed_only=bool(getattr(args, "changed_only", False)),
            heartbeat_ms=int(getattr(args, "heartbeat_ms", 2000) or 2000),
            change_threshold=float(getattr(args, "change_threshold", 0.03) or 0.03),
            on_alert=(lambda a: print(f"[WatchAlert:{a.get('rule')}] {a.get('summary')}", flush=True)) if not args.json else None,
        )
        res = daemon.start(
            target,
            mode=mode,
            fps=fps,
            backend=str(getattr(args, "backend", "auto") or "auto"),
            perceive=use_perceive,
            remember=use_remember,
            ollama_filter=bool(getattr(args, "ollama_filter", False)),
            cloud_sharing=cloud_ok,
            consent_token=consent_tok if cloud_ok else "",
            rules=kw_list or None,
        )
        if not res.get("ok"):
            _emit(json_mode=args.json, ok=False, command="vision", status=str(res.get("state") or "blocked"), data=res, error=str(res.get("error") or "Watch start refused."))
            return 1

        try:
            deadline = None if dur_s is None else (time.monotonic() + dur_s)
            while daemon.is_running and (deadline is None or time.monotonic() < deadline):
                if desktop_state.consume_remote_stop():
                    break
                time.sleep(0.2)
        except KeyboardInterrupt:
            pass
        finally:
            final_stats = daemon.stop()
        txt = f"Watched events={final_stats.get('events_seen', 0)} rules={final_stats.get('rule_hits', 0)} dropped={final_stats.get('dropped_frames', 0)} cloud={final_stats.get('cloud_sharing', False)}"
        _emit(json_mode=args.json, ok=True, command="vision", status="ok", data=final_stats, human_text=txt)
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
        backend: Any = live_capture.WgcBridgeBackend(
            bridge_exe=wgc_exe,
            buffer=buf,
            changed_only=bool(getattr(args, "changed_only", False)),
            heartbeat_ms=int(getattr(args, "heartbeat_ms", 2000) or 2000),
            change_threshold=float(getattr(args, "change_threshold", 0.03) or 0.03),
        )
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
    if cmd == "record":
        return _cmd_record(args)
    if cmd == "mode":
        return _cmd_mode(args)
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
        if cmd in {None, "run", "goal", "task", "voice", "standby"}:
            from .crash_diagnostics import install_hooks

            install_hooks(context=cmd or "repl")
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
