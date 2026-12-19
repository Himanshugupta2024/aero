"""Application & Tool Capability Registry for Aero cross-app orchestration.

Wraps existing integrations.py and skill_registry.py with execution-method ranking
(api -> mcp -> cdp -> uia -> manual_handoff), honest auth readiness (never assumes
an app is signed in), reliability ratings, and safe fallback tool selection.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from .integrations import DEFAULT_MCP_CONFIG_PATH, _read_mcp_server_names

EXECUTION_METHODS: tuple[str, ...] = ("api", "mcp", "cdp", "uia", "manual_handoff")


@dataclass(frozen=True, slots=True)
class AppCapability:
    app_id: str
    display_name: str
    actions: tuple[str, ...]
    execution_order: tuple[str, ...]
    auth_required: bool
    permission_floor: str
    verification_method: str
    reliability: str  # high | medium | low
    fallbacks: tuple[str, ...] = ()
    input_schema: dict[str, str] | None = None
    output_schema: dict[str, str] | None = None


APP_CATALOG: tuple[AppCapability, ...] = (
    AppCapability(
        "ai_providers",
        "Authorized AI Providers (Groq/Gemini/OpenRouter/Ollama)",
        ("research", "summarize", "outline", "json_extract"),
        ("api",),
        True,
        "readonly",
        "result_ok",
        "high",
        ("research",),
        {"prompt": "str"},
        {"text": "str"},
    ),
    AppCapability(
        "chatgpt",
        "ChatGPT Web (Visible Chrome CDP)",
        ("ask_prompt", "research", "capture_response"),
        ("cdp", "manual_handoff"),
        True,
        "readonly",
        "artifact_validated",
        "medium",
        ("ai_providers", "research"),
        {"prompt": "str"},
        {"response_text": "str", "artifact_id": "str"},
    ),
    AppCapability(
        "chrome",
        "Google Chrome (CDP :9222)",
        ("read_url", "navigate", "fill_prompt", "capture_response"),
        ("cdp", "uia", "manual_handoff"),
        False,
        "readonly",
        "browser_url",
        "medium",
        ("mcp",),
    ),
    AppCapability(
        "excel",
        "Excel / XLSX (openpyxl)",
        ("create_analysis", "write_formulas", "add_chart", "read_table"),
        ("api",),
        False,
        "reversible_local",
        "file_exists",
        "high",
        ("files",),
        {"rows": "list", "headers": "list"},
        {"path": "str", "formula_count": "int", "chart_count": "int"},
    ),
    AppCapability(
        "word",
        "Word / DOCX (python-docx)",
        ("create_report", "read_doc"),
        ("api",),
        False,
        "reversible_local",
        "file_exists",
        "high",
        ("files",),
    ),
    AppCapability(
        "powerpoint",
        "PowerPoint / PPTX (python-pptx)",
        ("create_deck", "create_from_data", "embed_chart"),
        ("api",),
        False,
        "reversible_local",
        "file_exists",
        "high",
        ("files",),
    ),
    AppCapability(
        "pdf",
        "PDF Reports (pure-Python writer / pypdf)",
        ("create_report", "read_pdf", "merge_pdfs"),
        ("api",),
        False,
        "reversible_local",
        "file_exists",
        "high",
        ("word",),
    ),
    AppCapability(
        "canva",
        "Canva (Official Connect API / Manual Handoff)",
        ("create_asset", "export_png"),
        ("api", "manual_handoff"),
        True,
        "reversible_local",
        "file_exists",
        "low",
        ("image_gen",),
    ),
    AppCapability(
        "image_gen",
        "Image Generation (Cloud API / Pillow Fallback)",
        ("generate", "edit", "card"),
        ("api",),
        False,
        "reversible_local",
        "file_exists",
        "high",
        (),
    ),
    AppCapability(
        "email",
        "Gmail / Local Email",
        ("read_inbox", "draft", "verify_recipient", "verify_sent", "send"),
        ("api", "manual_handoff"),
        True,
        "external_comms",
        "result_ok",
        "medium",
        (),
    ),
    AppCapability(
        "calendar",
        "Local SQLite Calendar",
        ("list", "add", "conflicts"),
        ("api",),
        False,
        "reversible_local",
        "result_ok",
        "high",
        (),
    ),
    AppCapability(
        "files",
        "Local Files & Artifact Store",
        ("plan_sort", "register_artifact", "resolve_artifact"),
        ("api",),
        False,
        "reversible_local",
        "file_exists",
        "high",
        (),
    ),
    AppCapability(
        "research",
        "Google News RSS + MCP Research",
        ("headlines", "deep_research"),
        ("mcp", "api"),
        False,
        "readonly",
        "result_ok",
        "high",
        ("ai_providers",),
    ),
    AppCapability(
        "mcp",
        "Configured MCP Servers",
        ("list_servers", "ddg_search", "fetch", "wikipedia", "git", "filesystem"),
        ("mcp",),
        False,
        "readonly",
        "result_ok",
        "medium",
        (),
    ),
    AppCapability(
        "jobs",
        "Job Search & Application Assistant",
        ("search", "suitability", "select_resume", "preview_card", "submit"),
        ("cdp", "api", "manual_handoff"),
        True,
        "job_submit",
        "application_state",
        "medium",
        (),
    ),
)

_CATALOG_BY_ID: dict[str, AppCapability] = {c.app_id: c for c in APP_CATALOG}


def probe_app_capabilities(
    *,
    environ: dict[str, str] | None = None,
    cdp_probe_fn: Any = None,
    mcp_config_path: Any = None,
) -> list[dict[str, Any]]:
    """Report honest install/config/auth readiness for every app (never assumes signed-in)."""
    env = os.environ if environ is None else environ
    from .brain import load_dotenv

    eff = dict(env)
    if environ is None:
        try:
            for k, v in load_dotenv().items():
                if k not in eff and v:
                    eff[k] = v
        except Exception:
            pass

    cdp_targets: list[dict[str, Any]] = []
    if cdp_probe_fn is not None:
        try:
            cdp_targets = list(cdp_probe_fn() or [])
        except Exception:
            cdp_targets = []
    else:
        try:
            from .cdp_client import probe_cdp

            cdp_targets = list(probe_cdp(timeout_s=0.2) or [])
        except Exception:
            cdp_targets = []
    cdp_up = bool(cdp_targets)
    chatgpt_tab = any("chatgpt.com" in str(t.get("url") or "").lower() for t in cdp_targets)
    mcp_names = [s["name"] for s in _read_mcp_server_names(mcp_config_path or DEFAULT_MCP_CONFIG_PATH) if s["enabled"]]
    has_ai_key = any(bool((eff.get(k) or "").strip()) for k in ("GROQ_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY"))
    has_canva = bool((eff.get("CANVA_API_KEY") or "").strip())
    has_gmail = bool((eff.get("GMAIL_CREDENTIALS_PATH") or "").strip())

    def _lib(mod: str) -> bool:
        import importlib.util

        return importlib.util.find_spec(mod) is not None

    bindings_by_name: dict[str, dict[str, Any]] = {}
    try:
        from .memory import MemoryStore

        for b in MemoryStore().list_credential_bindings(include_disabled=True):
            bindings_by_name[str(b.get("display_name") or "").strip().lower()] = b
    except Exception:
        bindings_by_name = {}

    rows: list[dict[str, Any]] = []
    for cap in APP_CATALOG:
        b_hit = bindings_by_name.get(cap.app_id.lower()) or bindings_by_name.get(cap.display_name.lower())
        if b_hit is None:
            cred_state = "none"
        elif b_hit.get("disabled"):
            cred_state = "revoked"
        elif b_hit.get("risk_tier") == "high_risk":
            cred_state = "high_risk_confirm"
        elif b_hit.get("vault_stored") and b_hit.get("remember_authorized"):
            cred_state = "remembered"
        elif b_hit.get("vault_stored"):
            cred_state = "stored_only"
        else:
            cred_state = "none"
        installed = True
        auth_ready: bool | str = True
        active_method = cap.execution_order[0]
        note = ""
        if cap.app_id == "ai_providers":
            installed = True
            auth_ready = has_ai_key
            note = "Cloud API key(s) configured" if has_ai_key else "Local Ollama fallback only"
        elif cap.app_id == "chatgpt":
            installed = cdp_up
            auth_ready = "unverified" if chatgpt_tab else False
            active_method = "cdp" if (cdp_up and chatgpt_tab) else "manual_handoff"
            note = "ChatGPT tab visible on CDP (login not assumed)" if chatgpt_tab else "Launch Chrome CDP & sign in manually, or fallback to ai_providers/research"
        elif cap.app_id == "chrome":
            installed = cdp_up
            auth_ready = "unverified"
            active_method = "cdp" if cdp_up else "manual_handoff"
            note = "CDP :9222 connected" if cdp_up else "CDP closed (:9222)"
        elif cap.app_id == "excel":
            installed = _lib("openpyxl")
            note = "openpyxl ready (formulas + charts)" if installed else "openpyxl missing"
        elif cap.app_id == "word":
            installed = _lib("docx")
            note = "python-docx ready" if installed else "python-docx missing"
        elif cap.app_id == "powerpoint":
            installed = _lib("pptx")
            note = "python-pptx ready" if installed else "python-pptx missing"
        elif cap.app_id == "pdf":
            installed = _lib("pypdf")
            note = "pypdf + pure-Python PDF writer ready" if installed else "pypdf missing"
        elif cap.app_id == "canva":
            installed = has_canva
            auth_ready = has_canva
            active_method = "api" if has_canva else "manual_handoff"
            note = "CANVA_API_KEY set" if has_canva else "CANVA_API_KEY unset — manual_handoff or image_gen Pillow fallback"
        elif cap.app_id == "image_gen":
            installed = _lib("PIL")
            auth_ready = True
            note = "Pillow card fallback ready"
        elif cap.app_id == "email":
            auth_ready = has_gmail
            active_method = "api" if has_gmail else "manual_handoff"
            note = "GMAIL_CREDENTIALS_PATH set (OAuth lib still required)" if has_gmail else "Draft/local .eml ready; Gmail OAuth unconfigured"
        elif cap.app_id == "mcp":
            installed = bool(mcp_names)
            note = ", ".join(mcp_names[:7]) if mcp_names else "No MCP servers enabled"
        elif cap.app_id == "jobs":
            auth_ready = "unverified"
            active_method = "cdp" if cdp_up else "manual_handoff"
            note = "Manual submit required; auth/OTP never bypassed"
        rows.append({
            "app_id": cap.app_id,
            "display_name": cap.display_name,
            "actions": list(cap.actions),
            "execution_order": list(cap.execution_order),
            "active_method": active_method,
            "installed": installed,
            "auth_required": cap.auth_required,
            "auth_ready": auth_ready,
            "permission_floor": cap.permission_floor,
            "verification_method": cap.verification_method,
            "reliability": cap.reliability,
            "fallbacks": list(cap.fallbacks),
            "credential_binding_state": cred_state,
            "note": note,
        })
    return rows


def select_best_tool(
    app_id: str,
    *,
    action: str = "",
    probed: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Select the most reliable available app/method, walking fallbacks when unavailable."""
    key = (app_id or "").strip().lower()
    cap = _CATALOG_BY_ID.get(key)
    if cap is None:
        return {"ok": False, "error": f"Unknown app capability '{app_id}'."}
    rows = {r["app_id"]: r for r in (probed if probed is not None else probe_app_capabilities())}
    primary = rows.get(key) or {}
    if action and action.lower() not in cap.actions:
        return {"ok": False, "error": f"App '{key}' does not declare action '{action}'."}
    if primary.get("installed") and primary.get("active_method") != "manual_handoff":
        return {
            "ok": True,
            "selected_app": key,
            "method": primary.get("active_method"),
            "fallback_used": False,
            "auth_ready": primary.get("auth_ready"),
            "reason": f"Selected primary '{key}' via {primary.get('active_method')}.",
        }
    for fb in cap.fallbacks:
        fb_row = rows.get(fb)
        if fb_row and fb_row.get("installed") and fb_row.get("active_method") != "manual_handoff":
            return {
                "ok": True,
                "selected_app": fb,
                "original_app": key,
                "method": fb_row.get("active_method"),
                "fallback_used": True,
                "auth_ready": fb_row.get("auth_ready"),
                "reason": f"'{key}' unavailable ({primary.get('note') or 'not ready'}); selected fallback '{fb}' via {fb_row.get('active_method')}.",
            }
    return {
        "ok": True,
        "selected_app": key,
        "method": "manual_handoff",
        "fallback_used": False,
        "auth_ready": False,
        "reason": f"'{key}' requires manual handoff ({primary.get('note') or 'auth/API unavailable'}).",
    }
