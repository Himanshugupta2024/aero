"""Typed, safety-gated Chrome CDP browser skills wrapping cdp_client.py.

Safety invariants:
- Reuses cdp_client loopback CDP APIs and target selection (never falls back silently to targets[0]).
- Uses a dedicated non-default Chrome profile under AERO_HOME (default ~/.aero/chrome_profile);
  never touches or copies the user's primary Chrome profile.
- browser.click gates final submit, payment, purchase, checkout, pay, place order, send, post,
  publish, delete account, and apply-now actions behind requires_approval=True (never auto-executed).
- browser.fill strictly refuses password/OTP/PIN/CVV/token/secret fields and type="file" uploads.
- browser.extract blocks sensitive windows and auth/CAPTCHA walls, scrubs secrets via
  brain.scrub_secrets, and fences extracted content via audit.fence_untrusted_text.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from . import cdp_client
from .audit import fence_untrusted_text, sanitize_untrusted_text
from .brain import scrub_secrets
from .visual_target import is_sensitive_window

MAX_EXTRACT_CHARS = 12000
MAX_EXTRACT_ITEMS = 100
MAX_FILL_CHARS = 8000
MAX_TABLES = 5
MAX_TABLE_COLS = 20
MAX_CELL_CHARS = 200
MAX_STATUS_TABS = 20

_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")
_SEPARATORS_RE = re.compile(r"[_\-./:\\]+")
_WHITESPACE_RE = re.compile(r"\s+")

_FILE_TYPE_SELECTOR_RE = re.compile(r"""\btype\s*=\s*["']?\s*file\s*["']?(?=[\]\s,>+~:]|$)""", re.I)
_PASSWORD_TYPE_SELECTOR_RE = re.compile(
    r"""\btype\s*=\s*["']?\s*(?:password|hidden)\s*["']?(?=[\]\s,>+~:]|$)""",
    re.I,
)
_SUBMIT_TYPE_SELECTOR_RE = re.compile(
    r"""\btype\s*=\s*["']?\s*submit\s*["']?(?=[\]\s,>+~:]|$)""",
    re.I,
)

_SENSITIVE_FIELD_RE = re.compile(
    r"\b(?:"
    r"password|passwd|passcode|passphrase|pwd|"
    r"otp|one\s+time\s+(?:code|password|passcode|pin)|verification\s+code|auth\s+code|"
    r"2fa|mfa|totp|pin|cvv|cvc|csc|security\s+code|"
    r"card\s+number|credit\s+card|debit\s+card|cc\s+number|cc\s+exp|iban|routing\s+number|"
    r"token|access\s+token|refresh\s+token|api\s+key|secret|private\s+key|client\s+secret"
    r")\b",
    re.I,
)
_SENSITIVE_AUTOCOMPLETE_TOKENS = (
    "password",
    "one-time-code",
    "cc-csc",
    "cc-number",
    "cc-exp",
    "totp",
)
_FILE_UPLOAD_LABEL_RE = re.compile(
    r"\b(?:"
    r"upload\s+(?:file|resume|cv|document|doc|pdf|attachment|photo|image)|"
    r"(?:resume|cv|file)\s+upload|"
    r"attach\s+(?:file|resume|cv|document)|"
    r"choose\s+file|select\s+file|drop\s+file|file\s+input"
    r")\b",
    re.I,
)

_FINANCIAL_DESTRUCTIVE_RE = re.compile(
    r"\b(?:"
    r"payment|pay(?:\s+now)?|purchase|buy(?:\s+now)?|checkout|check\s+out|"
    r"place\s+(?:your\s+|an\s+|the\s+)?order|complete\s+(?:your\s+|the\s+)?(?:order|purchase|payment)|"
    r"confirm\s+(?:order|purchase|payment|transfer)|order\s+now|"
    r"transfer(?:\s+money|\s+funds)?|wire\s+transfer|refund|charge\s+card|"
    r"delete\s+(?:my\s+|this\s+|the\s+)?account|close\s+(?:my\s+|this\s+|the\s+)?account|"
    r"deactivate\s+(?:my\s+|this\s+|the\s+)?account|remove\s+(?:my\s+|this\s+|the\s+)?account|"
    r"delete|erase|wipe|destroy|uninstall|"
    r"khareedo|hatao|mitao"
    r")\b|भुगतान|हटाओ|मिटाओ",
    re.I,
)
_JOB_SUBMIT_RE = re.compile(
    r"\b(?:"
    r"apply\s+now|easy\s+apply|quick\s+apply|one\s+click\s+apply|"
    r"submit\s+(?:my\s+|the\s+)?application|send\s+(?:my\s+|the\s+)?application|"
    r"confirm\s+(?:my\s+|the\s+)?application|finish\s+(?:my\s+|the\s+)?application|"
    r"final\s+submit|submit\s+form|submit"
    r")\b",
    re.I,
)
_EXTERNAL_COMMS_RE = re.compile(
    r"\b(?:"
    r"send(?:\s+(?:message|email|mail|reply|invite|dm|note))?|"
    r"post(?:\s+(?:comment|reply|update|now))?|"
    r"publish(?:\s+now)?|tweet|share\s+publicly|reply\s+all|"
    r"bhejo|bhej"
    r")\b|भेजो",
    re.I,
)
_PAYMENT_URL_RE = re.compile(
    r"/(?:checkout|pay|payment|payments|billing|cart/confirm|orders?/confirm)(?:[/?#]|$)",
    re.I,
)
_JOB_URL_RE = re.compile(
    r"(?:linkedin\.com/jobs|naukri\.com|indeed\.com|greenhouse\.io|lever\.co|myworkdayjobs\.com|"
    r"/(?:apply|application|applications|careers)(?:[/?#]|$))",
    re.I,
)
_GENERIC_COMMIT_RE = re.compile(r"\b(?:confirm|continue|proceed|complete|finish|next\s+step|place|apply)\b", re.I)
_SAFE_NAV_RE = re.compile(r"^\s*(?:back|cancel|close|previous|prev|dismiss|skip)\s*$", re.I)

_SELECTOR_HINT_RE = re.compile(r"""^(?:[#.\[]|(?:[a-z][a-z0-9-]*)(?:[#.\[:>+~]))""", re.I)


def _normalize_match_text(raw: str) -> str:
    text = _CAMEL_BOUNDARY_RE.sub(r"\1 \2", str(raw or ""))
    text = _SEPARATORS_RE.sub(" ", text)
    return _WHITESPACE_RE.sub(" ", text).strip()


def _valid_port(port: int) -> tuple[bool, int, str]:
    try:
        p = int(port)
    except Exception:
        return False, 0, f"Invalid CDP port: {port!r}."
    if isinstance(port, bool) or not (1 <= p <= 65535):
        return False, 0, f"Invalid CDP port: {port!r} (expected 1-65535)."
    return True, p, ""


def _parse_eval_payload(val: Any) -> dict[str, Any] | None:
    if isinstance(val, dict):
        return val
    if isinstance(val, str):
        try:
            parsed = json.loads(val)
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None
    return None


def _is_primary_chrome_profile_dir(path: Path) -> bool:
    norm = str(path.resolve(strict=False)).replace("\\", "/").rstrip("/").lower()
    if "/google/chrome/user data" in norm:
        return True
    if "/library/application support/google/chrome" in norm:
        return True
    if "/.config/google-chrome" in norm or "/.config/chromium" in norm:
        return True
    local_app = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app:
        primary = (Path(local_app) / "Google" / "Chrome" / "User Data").resolve(strict=False)
        primary_norm = str(primary).replace("\\", "/").rstrip("/").lower()
        if norm == primary_norm or norm.startswith(primary_norm + "/"):
            return True
    return False


def get_persistent_profile_dir(*, create: bool = False) -> Path:
    """Return the dedicated non-default Aero Chrome profile directory under AERO_HOME.

    Defaults to Path.home() / ".aero" / "chrome_profile" and respects AERO_HOME.
    Refuses any path inside the user's primary Chrome profile directory.
    """
    raw_home = os.environ.get("AERO_HOME", "").strip()
    base = Path(raw_home).expanduser() if raw_home else (Path.home() / ".aero")
    profile_dir = (base / "chrome_profile").resolve(strict=False)
    if _is_primary_chrome_profile_dir(profile_dir):
        raise ValueError("Refused primary Chrome profile directory; dedicated Aero profile required.")
    if create:
        profile_dir.mkdir(parents=True, exist_ok=True)
    return profile_dir


def describe_cdp_profile_status(
    *,
    port: int = cdp_client.DEFAULT_CDP_PORT,
    probe_fn: Any = None,
    timeout_s: float = 0.25,
) -> dict[str, Any]:
    """Read-only status helper for the dedicated persistent Chrome CDP profile."""
    ok_p, p, err_p = _valid_port(port)
    if not ok_p:
        return {"ok": False, "status": "invalid_port", "error": err_p}
    try:
        profile_dir = get_persistent_profile_dir(create=False)
    except ValueError as exc:
        return {"ok": False, "status": "unsafe_profile_dir", "error": str(exc)}

    do_probe = probe_fn or cdp_client.probe_cdp
    try:
        targets = do_probe(port=p, timeout_s=timeout_s)
    except TypeError:
        targets = do_probe(port=p)
    except Exception:
        targets = None

    tabs: list[dict[str, str]] = []
    if isinstance(targets, list):
        for t in targets[:MAX_STATUS_TABS]:
            if not isinstance(t, dict):
                continue
            tabs.append({
                "id": str(t.get("id") or ""),
                "title": scrub_secrets(str(t.get("title") or ""))[:120],
                "url": scrub_secrets(str(t.get("url") or ""))[:300],
            })

    chrome_exe = cdp_client._find_chrome_exe()
    return {
        "ok": True,
        "profile_dir": str(profile_dir),
        "profile_exists": profile_dir.is_dir(),
        "uses_aero_home_env": bool(os.environ.get("AERO_HOME", "").strip()),
        "is_primary_chrome_profile": False,
        "legacy_debug_profile_dir": str(cdp_client.DEFAULT_DEBUG_PROFILE_DIR),
        "cdp_host": cdp_client.DEFAULT_CDP_HOST,
        "cdp_port": p,
        "cdp_available": targets is not None,
        "tab_count": len(tabs),
        "tabs": tabs,
        "chrome_found": bool(chrome_exe),
        "chrome_exe": str(chrome_exe or ""),
    }


def launch_persistent_chrome(
    url: str = "about:blank",
    *,
    port: int = cdp_client.DEFAULT_CDP_PORT,
    headless: bool = False,
    launcher_fn: Any = None,
) -> dict[str, Any]:
    """Launch debug Chrome explicitly using Aero's dedicated persistent profile."""
    ok_p, p, err_p = _valid_port(port)
    if not ok_p:
        return {"ok": False, "status": "invalid_port", "error": err_p}
    if not cdp_client._is_safe_http_url(url, allow_about_blank=True):
        return {"ok": False, "status": "unsafe_url", "error": f"Refused non-http(s) URL '{url}'."}
    try:
        profile_dir = get_persistent_profile_dir(create=launcher_fn is None)
    except ValueError as exc:
        return {"ok": False, "status": "unsafe_profile_dir", "error": str(exc)}

    do_launch = launcher_fn or cdp_client.launch_debug_chrome
    ok, msg, proc = do_launch(url, port=p, profile_dir=profile_dir, headless=headless)
    return {
        "ok": bool(ok),
        "status": "launched" if ok else "launch_failed",
        "message": str(msg or ""),
        "profile_dir": str(profile_dir),
        "cdp_host": cdp_client.DEFAULT_CDP_HOST,
        "cdp_port": p,
        "pid": getattr(proc, "pid", None) if proc is not None else None,
    }


def classify_browser_action_risk(selector_or_label: str, url: str = "") -> dict[str, Any]:
    """Classify a browser click target into an authoritative permission tier.

    Final submit, payment, purchase, checkout, pay, place order, send, post, publish,
    delete account, and apply-now actions ALWAYS return requires_approval=True.
    """
    raw = str(selector_or_label or "").strip()
    norm = _normalize_match_text(raw)
    url_s = str(url or "").strip()

    if _FINANCIAL_DESTRUCTIVE_RE.search(norm):
        return {
            "tier": "financial_destructive",
            "requires_approval": True,
            "risky": True,
            "matched_rule": "financial_or_destructive",
            "reason": f"Target '{scrub_secrets(raw)[:80]}' may trigger payment, purchase, checkout, or deletion.",
        }

    if _SUBMIT_TYPE_SELECTOR_RE.search(raw):
        tier = "financial_destructive" if _PAYMENT_URL_RE.search(url_s) else "job_submit"
        return {
            "tier": tier,
            "requires_approval": True,
            "risky": True,
            "matched_rule": "submit_control",
            "reason": f"Target '{scrub_secrets(raw)[:80]}' is a form submit control.",
        }

    if _JOB_SUBMIT_RE.search(norm):
        tier = "financial_destructive" if _PAYMENT_URL_RE.search(url_s) else "job_submit"
        return {
            "tier": tier,
            "requires_approval": True,
            "risky": True,
            "matched_rule": "submit_or_apply",
            "reason": f"Target '{scrub_secrets(raw)[:80]}' performs a final submit or job application action.",
        }

    if _EXTERNAL_COMMS_RE.search(norm):
        return {
            "tier": "external_comms",
            "requires_approval": True,
            "risky": True,
            "matched_rule": "external_comms_or_publish",
            "reason": f"Target '{scrub_secrets(raw)[:80]}' sends, posts, or publishes external content.",
        }

    if not _SAFE_NAV_RE.match(norm) and _GENERIC_COMMIT_RE.search(norm):
        if _PAYMENT_URL_RE.search(url_s):
            return {
                "tier": "financial_destructive",
                "requires_approval": True,
                "risky": True,
                "matched_rule": "checkout_url_commit",
                "reason": f"Target '{scrub_secrets(raw)[:80]}' is a confirmation action on a payment/checkout URL.",
            }
        if _JOB_URL_RE.search(url_s) and re.search(r"\bapply\b", norm, re.I):
            return {
                "tier": "job_submit",
                "requires_approval": True,
                "risky": True,
                "matched_rule": "job_url_apply",
                "reason": f"Target '{scrub_secrets(raw)[:80]}' may submit an application on a job portal.",
            }

    return {
        "tier": "reversible_local",
        "requires_approval": False,
        "risky": False,
        "matched_rule": "none",
        "reason": "Standard non-destructive browser interaction.",
    }


def _classify_sensitive_field(
    raw_text: str,
    *,
    input_type: str = "",
    autocomplete: str = "",
    is_selector: bool = False,
) -> tuple[bool, str, str]:
    """Return (blocked, status, reason) if a field is a password/secret/OTP/PIN/CVV or file upload."""
    t_low = str(input_type or "").strip().lower()
    ac_low = str(autocomplete or "").strip().lower()
    raw = str(raw_text or "").strip()
    norm = _normalize_match_text(raw)

    if t_low == "file" or (is_selector and _FILE_TYPE_SELECTOR_RE.search(raw)):
        return True, "refused_file_upload", "File and resume uploads (type='file') are strictly refused."
    if _FILE_UPLOAD_LABEL_RE.search(norm):
        return True, "refused_file_upload", "File and resume upload fields are strictly refused."
    if t_low in {"password", "hidden"} or (is_selector and _PASSWORD_TYPE_SELECTOR_RE.search(raw)):
        return True, "refused_sensitive_field", "Password and hidden fields are strictly refused."
    if any(tok in ac_low for tok in _SENSITIVE_AUTOCOMPLETE_TOKENS):
        return True, "refused_sensitive_field", f"Sensitive autocomplete field ('{ac_low[:40]}') is strictly refused."
    if _SENSITIVE_FIELD_RE.search(norm):
        return True, "refused_sensitive_field", "Password, OTP, PIN, CVV, token, or secret fields are strictly refused."
    return False, "", ""


def _resolve_target_mode(selector: str, label: str, target: str) -> tuple[str, str]:
    sel = str(selector or "").strip()
    lbl = str(label or "").strip()
    tgt = str(target or "").strip()
    if sel:
        return "selector", sel
    if lbl:
        return "label", lbl
    if tgt:
        return ("selector", tgt) if _SELECTOR_HINT_RE.match(tgt) else ("label", tgt)
    return "", ""


def _resolve_tab(
    *,
    url_hint: str,
    port: int,
    probe_fn: Any = None,
    timeout_s: float = 0.25,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    do_probe = probe_fn or cdp_client.probe_cdp
    try:
        targets = do_probe(port=port, timeout_s=timeout_s)
    except TypeError:
        targets = do_probe(port=port)
    except Exception as exc:
        return None, {
            "ok": False,
            "status": "cdp_unavailable",
            "fallback": "uia_ocr",
            "error": f"CDP probe failed: {scrub_secrets(str(exc))}",
        }
    if targets is None:
        return None, {
            "ok": False,
            "status": "cdp_unavailable",
            "fallback": "uia_ocr",
            "error": f"CDP unavailable on {cdp_client.DEFAULT_CDP_HOST}:{port}.",
        }
    if not targets:
        return None, {
            "ok": False,
            "status": "no_tabs",
            "fallback": "uia_ocr",
            "error": "No open Chrome page tabs found.",
        }
    hint = str(url_hint or "").strip()
    target = cdp_client._pick_target(targets, hint)
    if target is None:
        return None, {
            "ok": False,
            "status": "tab_not_found",
            "url_hint": hint,
            "available_tabs": len(targets),
            "error": f"No open tab matched url_hint '{hint}' (refused fallback to another tab).",
        }
    ws_url = str(target.get("webSocketDebuggerUrl") or "")
    if not ws_url.startswith(f"ws://{cdp_client.DEFAULT_CDP_HOST}:"):
        return None, {
            "ok": False,
            "status": "unsafe_ws_url",
            "error": "Refused non-loopback or missing CDP WebSocket URL.",
        }
    return target, None


def _score_label_match(query: str, label: str) -> float:
    q = " ".join((query or "").lower().split()).strip()
    lbl = " ".join((label or "").lower().split()).strip()
    if len(q) < 2 or not lbl:
        return 0.0
    if lbl == q:
        return 1.0
    if lbl.startswith(q) or q.startswith(lbl):
        return 0.85
    if q in lbl:
        return 0.72
    q_tokens = set(re.findall(r"[a-z0-9]{2,}", q))
    if not q_tokens:
        return 0.0
    e_tokens = set(re.findall(r"[a-z0-9]{2,}", lbl))
    overlap = len(q_tokens & e_tokens)
    if overlap <= 0:
        return 0.0
    ratio = overlap / max(1, len(q_tokens))
    return (0.4 + 0.3 * ratio) if ratio >= 0.5 else 0.0


def _match_unique_element(query: str, elements: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, str, list[dict[str, Any]]]:
    """Return (match, status, candidates). Status is 'hit' | 'not_found' | 'ambiguous'."""
    q_clean = " ".join(str(query or "").lower().split()).strip()
    if not q_clean or not elements:
        return None, "not_found", []
    exact = [
        el for el in elements
        if isinstance(el, dict) and " ".join(str(el.get("label") or "").lower().split()).strip() == q_clean
    ]
    if len(exact) == 1:
        return exact[0], "hit", exact
    if len(exact) > 1:
        return None, "ambiguous", exact[:5]

    # Single-char queries require exact match (already checked above).
    if len(q_clean) < 2:
        return None, "not_found", []

    scored: list[tuple[float, int, dict[str, Any]]] = []
    for el in elements:
        if not isinstance(el, dict):
            continue
        lbl = str(el.get("label") or "")
        sc = _score_label_match(q_clean, lbl)
        if sc > 0.0:
            scored.append((sc, -len(lbl), el))
    if not scored:
        return None, "not_found", []
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    top_score = scored[0][0]
    close = [el for sc, _, el in scored if top_score - sc <= 0.05]
    if len(close) > 1:
        return None, "ambiguous", close[:5]
    return scored[0][2], "hit", [scored[0][2]]


def _element_meta_text(el: dict[str, Any]) -> str:
    return " ".join(
        str(el.get(k) or "")
        for k in ("label", "text", "ariaLabel", "placeholder", "labelFor", "title", "name", "inputId", "value", "formAction")
        if el.get(k)
    )


def _build_click_probe_js(mode: str, query: str) -> str:
    q_json = json.dumps(query)
    if mode == "selector":
        return (
            "(() => {"
            "const isVis = (el) => {"
            "  const r = el.getBoundingClientRect();"
            "  if (!r || r.width < 2 || r.height < 2) return false;"
            "  const st = window.getComputedStyle(el);"
            "  return st.visibility !== 'hidden' && st.display !== 'none';"
            "};"
            "let nodes = [];"
            f"try {{ nodes = Array.from(document.querySelectorAll({q_json})); }} "
            "catch (_e) { return JSON.stringify({error: 'invalid_selector', url: String(location.href || '')}); }"
            "const vis = nodes.filter(isVis);"
            "document.querySelectorAll('[data-aero-id]').forEach(n => n.removeAttribute('data-aero-id'));"
            "const matches = vis.slice(0, 5).map((el, i) => {"
            "  const id = i + 1; el.setAttribute('data-aero-id', String(id));"
            "  return {"
            "    id, tag: (el.tagName || '').toLowerCase(), type: (el.getAttribute('type') || '').toLowerCase(),"
            "    role: el.getAttribute('role') || '', name: el.getAttribute('name') || '',"
            "    inputId: el.id || '', ariaLabel: el.getAttribute('aria-label') || '',"
            "    title: el.getAttribute('title') || '', value: el.tagName === 'INPUT' ? String(el.value || '').slice(0, 80) : '',"
            "    text: String(el.innerText || '').replace(/\\s+/g, ' ').trim().slice(0, 120),"
            "    label: (el.getAttribute('aria-label') || el.innerText || el.value || el.getAttribute('title') || el.getAttribute('name') || '').replace(/\\s+/g, ' ').trim().slice(0, 120),"
            "    formAction: (el.form && el.form.getAttribute('action')) || ''"
            "  };"
            "});"
            "return JSON.stringify({url: String(location.href || ''), title: String(document.title || ''), count: vis.length, matches});"
            "})()"
        )
    return (
        "(() => {"
        "const sels = 'a,button,input[type=\"button\"],input[type=\"submit\"],input[type=\"reset\"],[role=\"button\"],[role=\"link\"],[role=\"tab\"],[role=\"menuitem\"],summary';"
        "const nodes = Array.from(document.querySelectorAll(sels));"
        "document.querySelectorAll('[data-aero-id]').forEach(n => n.removeAttribute('data-aero-id'));"
        "const matches = []; let idx = 0;"
        "for (const el of nodes) {"
        "  const r = el.getBoundingClientRect();"
        "  if (!r || r.width < 2 || r.height < 2) continue;"
        "  const st = window.getComputedStyle(el);"
        "  if (st.visibility === 'hidden' || st.display === 'none') continue;"
        "  idx += 1; el.setAttribute('data-aero-id', String(idx));"
        "  const label = (el.getAttribute('aria-label') || el.innerText || el.value || el.getAttribute('title') || el.getAttribute('name') || '').replace(/\\s+/g, ' ').trim().slice(0, 120);"
        "  matches.push({"
        "    id: idx, tag: (el.tagName || '').toLowerCase(), type: (el.getAttribute('type') || '').toLowerCase(),"
        "    role: el.getAttribute('role') || '', name: el.getAttribute('name') || '',"
        "    inputId: el.id || '', ariaLabel: el.getAttribute('aria-label') || '',"
        "    title: el.getAttribute('title') || '', value: el.tagName === 'INPUT' ? String(el.value || '').slice(0, 80) : '',"
        "    text: String(el.innerText || '').replace(/\\s+/g, ' ').trim().slice(0, 120),"
        "    label, formAction: (el.form && el.form.getAttribute('action')) || ''"
        "  });"
        "  if (matches.length >= 80) break;"
        "}"
        "return JSON.stringify({url: String(location.href || ''), title: String(document.title || ''), count: matches.length, matches});"
        "})()"
    )


def _build_fill_probe_js(mode: str, query: str) -> str:
    q_json = json.dumps(query)
    if mode == "selector":
        nodes_expr = (
            f"try {{ nodes = Array.from(document.querySelectorAll({q_json})); }} "
            "catch (_e) { return JSON.stringify({error: 'invalid_selector', url: String(location.href || '')}); }"
        )
    else:
        nodes_expr = "nodes = Array.from(document.querySelectorAll('input,textarea,[contenteditable=\"true\"]'));"
    return (
        "(() => {"
        "let nodes = [];"
        f"{nodes_expr}"
        "document.querySelectorAll('[data-aero-id]').forEach(n => n.removeAttribute('data-aero-id'));"
        "const matches = []; let idx = 0;"
        "for (const el of nodes) {"
        "  const tag = (el.tagName || '').toLowerCase();"
        "  const type = (el.getAttribute('type') || '').toLowerCase();"
        "  const r = el.getBoundingClientRect();"
        "  const isFileOrPwd = (type === 'file' || type === 'password');"
        "  if (!isFileOrPwd && (!r || r.width < 2 || r.height < 2)) continue;"
        "  const st = window.getComputedStyle(el);"
        "  if (!isFileOrPwd && (st.visibility === 'hidden' || st.display === 'none')) continue;"
        "  idx += 1; el.setAttribute('data-aero-id', String(idx));"
        "  const lblFor = el.id ? document.querySelector('label[for=\"' + CSS.escape(el.id) + '\"]') : null;"
        "  const labelFor = lblFor ? String(lblFor.innerText || '').replace(/\\s+/g, ' ').trim().slice(0, 80) : '';"
        "  const ariaLabel = String(el.getAttribute('aria-label') || '').slice(0, 80);"
        "  const placeholder = String(el.getAttribute('placeholder') || '').slice(0, 80);"
        "  const name = String(el.getAttribute('name') || '').slice(0, 80);"
        "  const label = (labelFor || ariaLabel || placeholder || name || el.id || '').replace(/\\s+/g, ' ').trim().slice(0, 120);"
        "  matches.push({"
        "    id: idx, tag, type, autocomplete: String(el.getAttribute('autocomplete') || ''),"
        "    name, inputId: String(el.id || ''), ariaLabel, placeholder, labelFor, label,"
        "    contentEditable: Boolean(el.isContentEditable),"
        "    disabled: Boolean(el.disabled), readOnly: Boolean(el.readOnly)"
        "  });"
        "  if (matches.length >= 60) break;"
        "}"
        "return JSON.stringify({url: String(location.href || ''), title: String(document.title || ''), count: matches.length, matches});"
        "})()"
    )


def _build_extract_js(selector: str, cap_chars: int, cap_items: int) -> str:
    sel_json = json.dumps(selector)
    return (
        "(() => {"
        f"const rootSel = {sel_json};"
        "let root = document.body;"
        "if (rootSel) {"
        "  try { const cand = document.querySelector(rootSel); if (!cand) return JSON.stringify({error: 'selector_not_found', url: String(location.href || '')}); root = cand; }"
        "  catch (_e) { return JSON.stringify({error: 'invalid_selector', url: String(location.href || '')}); }"
        "}"
        "const hasPwd = Array.from(document.querySelectorAll('input[type=\"password\"]')).some(el => {"
        "  const r = el.getBoundingClientRect(); const st = window.getComputedStyle(el);"
        "  return r && r.width > 2 && r.height > 2 && st.visibility !== 'hidden' && st.display !== 'none';"
        "});"
        "const bodySample = String((document.body && document.body.innerText) || '').slice(0, 600);"
        f"const rawText = String((root && root.innerText) || '').slice(0, {cap_chars + 1});"
        "const links = Array.from((root || document).querySelectorAll('a[href]'))"
        f"  .slice(0, {cap_items})"
        "  .map(a => ({text: String(a.innerText || a.getAttribute('aria-label') || '').replace(/\\s+/g, ' ').trim().slice(0, 120), href: String(a.href || '')}));"
        f"const tables = Array.from((root || document).querySelectorAll('table')).slice(0, {MAX_TABLES}).map(tbl => ("
        f"  Array.from(tbl.querySelectorAll('tr')).slice(0, {cap_items}).map(tr => "
        f"    Array.from(tr.querySelectorAll('th,td')).slice(0, {MAX_TABLE_COLS}).map(td => String(td.innerText || '').replace(/\\s+/g, ' ').trim().slice(0, {MAX_CELL_CHARS}))"
        "  )"
        "));"
        "return JSON.stringify({url: String(location.href || ''), title: String(document.title || ''), hasPwd, bodySample, text: rawText, links, tables});"
        "})()"
    )


def browser_click(
    *,
    selector: str = "",
    label: str = "",
    target: str = "",
    url_hint: str = "",
    port: int = cdp_client.DEFAULT_CDP_PORT,
    approved: bool = False,
    probe_fn: Any = None,
    eval_fn: Any = None,
) -> dict[str, Any]:
    """Click a unique non-risky DOM element on a matched tab; gate risky actions for approval."""
    mode, query = _resolve_target_mode(selector, label, target)
    if not query:
        return {"ok": False, "status": "invalid_target", "error": "Non-empty selector or label is required."}
    ok_p, p, err_p = _valid_port(port)
    if not ok_p:
        return {"ok": False, "status": "invalid_port", "error": err_p}

    pre_risk = classify_browser_action_risk(query, url=url_hint)
    if pre_risk["requires_approval"] and not approved:
        return {
            "ok": False,
            "status": "approval_required",
            "requires_approval": True,
            "tier": pre_risk["tier"],
            "risk": pre_risk,
            "target": scrub_secrets(query)[:120],
            "url_hint": url_hint,
            "error": f"Approval required ({pre_risk['tier']}): {pre_risk['reason']}",
        }

    tab, tab_err = _resolve_tab(url_hint=url_hint, port=p, probe_fn=probe_fn)
    if tab_err is not None or tab is None:
        return tab_err or {"ok": False, "status": "tab_not_found", "error": "No matching tab found."}

    tab_url = str(tab.get("url") or "")
    tab_risk = classify_browser_action_risk(query, url=tab_url)
    if tab_risk["requires_approval"] and not approved:
        return {
            "ok": False,
            "status": "approval_required",
            "requires_approval": True,
            "tier": tab_risk["tier"],
            "risk": tab_risk,
            "target": scrub_secrets(query)[:120],
            "actual_url": scrub_secrets(tab_url)[:300],
            "error": f"Approval required ({tab_risk['tier']}): {tab_risk['reason']}",
        }

    do_eval = eval_fn or cdp_client._cdp_eval
    ws_url = str(tab["webSocketDebuggerUrl"])
    ok_probe, val_probe, err_probe = do_eval(ws_url, _build_click_probe_js(mode, query), timeout_s=3.0)
    if not ok_probe:
        return {"ok": False, "status": "eval_failed", "error": scrub_secrets(err_probe or "CDP probe failed.")}
    info = _parse_eval_payload(val_probe)
    if info is None:
        return {"ok": False, "status": "invalid_payload", "error": "Invalid CDP click-probe payload."}
    if info.get("error") == "invalid_selector":
        return {"ok": False, "status": "invalid_selector", "error": f"Invalid CSS selector: '{query[:80]}'."}

    live_url = str(info.get("url") or tab_url)
    matches = list(info.get("matches") or [])
    if mode == "selector":
        count = int(info.get("count", len(matches)))
        if count == 0 or not matches:
            return {"ok": False, "status": "element_not_found", "actual_url": scrub_secrets(live_url)[:300], "error": f"No visible element matched selector '{query[:80]}'."}
        if count > 1:
            return {
                "ok": False,
                "status": "ambiguous_target",
                "match_count": count,
                "candidates": [scrub_secrets(str(m.get("label") or ""))[:80] for m in matches[:5]],
                "error": f"Ambiguous selector '{query[:80]}' matched {count} visible elements.",
            }
        chosen = matches[0]
    else:
        chosen, m_status, cands = _match_unique_element(query, matches)
        if m_status == "ambiguous":
            return {
                "ok": False,
                "status": "ambiguous_target",
                "match_count": len(cands),
                "candidates": [scrub_secrets(str(c.get("label") or ""))[:80] for c in cands],
                "error": f"Ambiguous label '{query[:80]}' matched multiple visible elements.",
            }
        if m_status == "not_found" or chosen is None:
            return {"ok": False, "status": "element_not_found", "actual_url": scrub_secrets(live_url)[:300], "error": f"No visible element matched label '{query[:80]}'."}

    post_meta = _element_meta_text(chosen)
    if str(chosen.get("type") or "").lower() == "submit":
        post_meta = f'{post_meta} type="submit"'
    post_risk = classify_browser_action_risk(post_meta, url=live_url)
    if post_risk["requires_approval"] and not approved:
        return {
            "ok": False,
            "status": "approval_required",
            "requires_approval": True,
            "tier": post_risk["tier"],
            "risk": post_risk,
            "label": scrub_secrets(str(chosen.get("label") or query))[:120],
            "actual_url": scrub_secrets(live_url)[:300],
            "error": f"Approval required ({post_risk['tier']}): {post_risk['reason']}",
        }

    eid = int(chosen.get("id") or 0)
    if eid <= 0:
        return {"ok": False, "status": "element_not_found", "error": "Matched element missing data-aero-id."}
    click_js = (
        "(() => {"
        f"const el = document.querySelector('[data-aero-id=\"{eid}\"]');"
        "if (!el) return JSON.stringify({clicked: false});"
        "el.scrollIntoView({block: 'center'});"
        "el.click();"
        "return JSON.stringify({clicked: true, url: String(location.href || '')});"
        "})()"
    )
    ok_c, val_c, err_c = do_eval(ws_url, click_js, timeout_s=3.0)
    if not ok_c:
        return {"ok": False, "status": "eval_failed", "error": scrub_secrets(err_c or "CDP click failed.")}
    c_info = _parse_eval_payload(val_c)
    clicked = bool(c_info.get("clicked")) if c_info is not None else bool(val_c)
    if not clicked:
        return {"ok": False, "status": "click_failed", "error": f"Could not click '{scrub_secrets(str(chosen.get('label') or query))[:80]}'."}
    return {
        "ok": True,
        "status": "clicked",
        "clicked": True,
        "label": scrub_secrets(str(chosen.get("label") or query))[:120],
        "tag": str(chosen.get("tag") or ""),
        "actual_url": scrub_secrets(str((c_info or {}).get("url") or live_url))[:300],
        "tier": post_risk["tier"],
        "requires_approval": False,
    }


def browser_fill(
    *,
    text: str,
    selector: str = "",
    label: str = "",
    target: str = "",
    url_hint: str = "",
    port: int = cdp_client.DEFAULT_CDP_PORT,
    probe_fn: Any = None,
    eval_fn: Any = None,
) -> dict[str, Any]:
    """Fill a unique non-secret DOM input; strictly refuses password/OTP/PIN/CVV/token/secret and file uploads."""
    mode, query = _resolve_target_mode(selector, label, target)
    if not query:
        return {"ok": False, "status": "invalid_target", "error": "Non-empty selector or label is required."}
    if not isinstance(text, str):
        return {"ok": False, "status": "invalid_text", "error": "Fill text must be a string."}
    if len(text) > MAX_FILL_CHARS:
        return {"ok": False, "status": "text_too_long", "error": f"Fill text exceeds {MAX_FILL_CHARS} characters."}
    ok_p, p, err_p = _valid_port(port)
    if not ok_p:
        return {"ok": False, "status": "invalid_port", "error": err_p}

    blocked, b_status, b_reason = _classify_sensitive_field(query, is_selector=(mode == "selector"))
    if blocked:
        return {
            "ok": False,
            "status": b_status,
            "blocked": True,
            "requires_approval": False,
            "error": b_reason,
        }

    tab, tab_err = _resolve_tab(url_hint=url_hint, port=p, probe_fn=probe_fn)
    if tab_err is not None or tab is None:
        return tab_err or {"ok": False, "status": "tab_not_found", "error": "No matching tab found."}

    do_eval = eval_fn or cdp_client._cdp_eval
    ws_url = str(tab["webSocketDebuggerUrl"])
    ok_probe, val_probe, err_probe = do_eval(ws_url, _build_fill_probe_js(mode, query), timeout_s=3.0)
    if not ok_probe:
        return {"ok": False, "status": "eval_failed", "error": scrub_secrets(err_probe or "CDP probe failed.")}
    info = _parse_eval_payload(val_probe)
    if info is None:
        return {"ok": False, "status": "invalid_payload", "error": "Invalid CDP fill-probe payload."}
    if info.get("error") == "invalid_selector":
        return {"ok": False, "status": "invalid_selector", "error": f"Invalid CSS selector: '{query[:80]}'."}

    live_url = str(info.get("url") or tab.get("url") or "")
    matches = list(info.get("matches") or [])
    if mode == "selector":
        count = int(info.get("count", len(matches)))
        if count == 0 or not matches:
            return {"ok": False, "status": "element_not_found", "actual_url": scrub_secrets(live_url)[:300], "error": f"No visible field matched selector '{query[:80]}'."}
        if count > 1:
            return {
                "ok": False,
                "status": "ambiguous_target",
                "match_count": count,
                "candidates": [scrub_secrets(str(m.get("label") or ""))[:80] for m in matches[:5]],
                "error": f"Ambiguous selector '{query[:80]}' matched {count} fields.",
            }
        chosen = matches[0]
    else:
        chosen, m_status, cands = _match_unique_element(query, matches)
        if m_status == "ambiguous":
            return {
                "ok": False,
                "status": "ambiguous_target",
                "match_count": len(cands),
                "candidates": [scrub_secrets(str(c.get("label") or ""))[:80] for c in cands],
                "error": f"Ambiguous field label '{query[:80]}' matched multiple fields.",
            }
        if m_status == "not_found" or chosen is None:
            return {"ok": False, "status": "element_not_found", "actual_url": scrub_secrets(live_url)[:300], "error": f"No visible field matched label '{query[:80]}'."}

    blocked, b_status, b_reason = _classify_sensitive_field(
        _element_meta_text(chosen),
        input_type=str(chosen.get("type") or ""),
        autocomplete=str(chosen.get("autocomplete") or ""),
    )
    if blocked:
        return {
            "ok": False,
            "status": b_status,
            "blocked": True,
            "requires_approval": False,
            "label": scrub_secrets(str(chosen.get("label") or ""))[:80],
            "error": b_reason,
        }
    if chosen.get("disabled") or chosen.get("readOnly"):
        return {"ok": False, "status": "field_not_editable", "error": "Target field is disabled or read-only."}

    eid = int(chosen.get("id") or 0)
    if eid <= 0:
        return {"ok": False, "status": "element_not_found", "error": "Matched field missing data-aero-id."}
    safe_val = json.dumps(text)
    fill_js = (
        "(() => {"
        f"const el = document.querySelector('[data-aero-id=\"{eid}\"]');"
        "if (!el) return JSON.stringify({filled: false});"
        "el.focus();"
        "if (el.isContentEditable) {"
        f"  el.textContent = {safe_val};"
        "  el.dispatchEvent(new InputEvent('input', {bubbles: true, inputType: 'insertText'}));"
        "} else {"
        "  const proto = el.tagName === 'TEXTAREA' ? window.HTMLTextAreaElement.prototype : window.HTMLInputElement.prototype;"
        "  const desc = Object.getOwnPropertyDescriptor(proto, 'value');"
        f"  if (desc && desc.set) {{ desc.set.call(el, {safe_val}); }} else {{ el.value = {safe_val}; }}"
        "  el.dispatchEvent(new Event('input', {bubbles: true}));"
        "  el.dispatchEvent(new Event('change', {bubbles: true}));"
        "}"
        "return JSON.stringify({filled: true, url: String(location.href || '')});"
        "})()"
    )
    ok_f, val_f, err_f = do_eval(ws_url, fill_js, timeout_s=3.0)
    if not ok_f:
        return {"ok": False, "status": "eval_failed", "error": scrub_secrets(err_f or "CDP fill failed.")}
    f_info = _parse_eval_payload(val_f)
    filled = bool(f_info.get("filled")) if f_info is not None else bool(val_f)
    if not filled:
        return {"ok": False, "status": "fill_failed", "error": "Could not fill target field."}
    return {
        "ok": True,
        "status": "filled",
        "filled": True,
        "label": scrub_secrets(str(chosen.get("label") or query))[:120],
        "actual_url": scrub_secrets(str((f_info or {}).get("url") or live_url))[:300],
        "length": len(text),
    }


def _sanitize_links(raw_links: Any, cap_items: int) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    if not isinstance(raw_links, list):
        return out
    for item in raw_links:
        if not isinstance(item, dict):
            continue
        href = str(item.get("href") or "").strip()
        if not cdp_client._is_safe_http_url(href):
            continue
        clean_href = scrub_secrets(href)[:500]
        clean_text, _ = sanitize_untrusted_text(scrub_secrets(str(item.get("text") or "")), max_chars=120)
        out.append({"text": clean_text, "href": clean_href})
        if len(out) >= cap_items:
            break
    return out


def _sanitize_tables(raw_tables: Any, cap_items: int) -> list[list[list[str]]]:
    out: list[list[list[str]]] = []
    if not isinstance(raw_tables, list):
        return out
    for tbl in raw_tables[:MAX_TABLES]:
        if not isinstance(tbl, list):
            continue
        clean_rows: list[list[str]] = []
        for row in tbl[:cap_items]:
            if not isinstance(row, list):
                continue
            clean_cells = [
                sanitize_untrusted_text(scrub_secrets(str(cell or "")), max_chars=MAX_CELL_CHARS)[0]
                for cell in row[:MAX_TABLE_COLS]
            ]
            clean_rows.append(clean_cells)
        if clean_rows:
            out.append(clean_rows)
    return out


def browser_extract(
    *,
    mode: str = "text",
    selector: str = "",
    url_hint: str = "",
    max_chars: int = 4000,
    max_items: int = 50,
    port: int = cdp_client.DEFAULT_CDP_PORT,
    probe_fn: Any = None,
    eval_fn: Any = None,
) -> dict[str, Any]:
    """Extract bounded, secret-scrubbed, prompt-injection-fenced text/links/tables from a matched tab."""
    m = str(mode or "text").strip().lower()
    if m not in {"text", "links", "tables", "all"}:
        return {"ok": False, "status": "invalid_mode", "error": f"Unsupported extract mode '{mode}'. Use text|links|tables|all."}
    ok_p, p, err_p = _valid_port(port)
    if not ok_p:
        return {"ok": False, "status": "invalid_port", "error": err_p}

    cap_chars = max(64, min(MAX_EXTRACT_CHARS, int(max_chars)))
    cap_items = max(1, min(MAX_EXTRACT_ITEMS, int(max_items)))

    tab, tab_err = _resolve_tab(url_hint=url_hint, port=p, probe_fn=probe_fn)
    if tab_err is not None or tab is None:
        return tab_err or {"ok": False, "status": "tab_not_found", "error": "No matching tab found."}

    tab_url = str(tab.get("url") or "")
    tab_title = str(tab.get("title") or "")
    if is_sensitive_window(tab_title) or is_sensitive_window(tab_url):
        return {
            "ok": False,
            "status": "blocked_sensitive_window",
            "blocked": True,
            "actual_url": scrub_secrets(tab_url)[:300],
            "error": "Blocked extraction from a sensitive window/page (login, password, OTP, banking, or secret).",
        }

    do_eval = eval_fn or cdp_client._cdp_eval
    ws_url = str(tab["webSocketDebuggerUrl"])
    ok_e, val_e, err_e = do_eval(ws_url, _build_extract_js(str(selector or "").strip(), cap_chars, cap_items), timeout_s=3.0)
    if not ok_e:
        return {"ok": False, "status": "eval_failed", "error": scrub_secrets(err_e or "CDP extract failed.")}
    info = _parse_eval_payload(val_e)
    if info is None:
        return {"ok": False, "status": "invalid_payload", "error": "Invalid CDP extract payload."}
    if info.get("error") == "selector_not_found":
        return {"ok": False, "status": "element_not_found", "error": f"Selector '{selector[:80]}' not found."}
    if info.get("error") == "invalid_selector":
        return {"ok": False, "status": "invalid_selector", "error": f"Invalid CSS selector: '{selector[:80]}'."}

    live_url = str(info.get("url") or tab_url)
    live_title = str(info.get("title") or tab_title)
    if is_sensitive_window(live_title) or is_sensitive_window(live_url):
        return {
            "ok": False,
            "status": "blocked_sensitive_window",
            "blocked": True,
            "actual_url": scrub_secrets(live_url)[:300],
            "error": "Blocked extraction from a sensitive window/page (login, password, OTP, banking, or secret).",
        }

    raw_text = str(info.get("text") or "")
    body_sample = str(info.get("bodySample") or raw_text[:600])
    has_pwd = bool(info.get("hasPwd"))
    is_captcha = bool(cdp_client._CAPTCHA_RE.search(f"{live_title} {body_sample}"))
    is_auth = has_pwd or bool(cdp_client._AUTH_WALL_RE.search(live_title)) or (
        bool(cdp_client._AUTH_WALL_RE.search(body_sample)) and len(raw_text.strip()) < 400
    )
    if is_captcha or is_auth:
        return {
            "ok": False,
            "status": "blocked_auth_wall",
            "blocked": True,
            "auth_wall": is_auth,
            "captcha": is_captcha,
            "actual_url": scrub_secrets(live_url)[:300],
            "error": "Blocked extraction on auth/login or CAPTCHA wall — complete sign-in manually.",
        }

    clean_links = _sanitize_links(info.get("links"), cap_items) if m in {"links", "all"} else []
    clean_tables = _sanitize_tables(info.get("tables"), cap_items) if m in {"tables", "all"} else []

    raw_sections: list[str] = []
    truncated = len(raw_text) > cap_chars
    if m in {"text", "all"}:
        raw_sections.append(scrub_secrets(raw_text))
    if m in {"links", "all"} and clean_links:
        raw_sections.append("LINKS:\n" + "\n".join(f"- {lnk['text']}: {lnk['href']}" for lnk in clean_links))
    if m in {"tables", "all"} and clean_tables:
        t_lines: list[str] = []
        for idx, rows in enumerate(clean_tables, start=1):
            t_lines.append(f"TABLE {idx}:")
            for r in rows:
                t_lines.append(" | ".join(r))
        raw_sections.append("\n".join(t_lines))

    combined = "\n\n".join(s for s in raw_sections if s)
    if len(combined) > cap_chars:
        truncated = True
    _, injection_flags = sanitize_untrusted_text(combined, max_chars=cap_chars)
    fenced = fence_untrusted_text("WEB", combined, max_chars=cap_chars)
    clean_title, _ = sanitize_untrusted_text(scrub_secrets(live_title), max_chars=200)

    out: dict[str, Any] = {
        "ok": True,
        "status": "extracted",
        "mode": m,
        "actual_url": scrub_secrets(live_url)[:300],
        "title": clean_title,
        "text": fenced,
        "injection_flags": injection_flags,
        "truncated": truncated,
    }
    if m in {"links", "all"}:
        out["links"] = clean_links
    if m in {"tables", "all"}:
        out["tables"] = clean_tables
    return out


def _adapt_profile_status(params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    port = int(params["port"]) if params.get("port") is not None else cdp_client.DEFAULT_CDP_PORT
    return describe_cdp_profile_status(port=port)


def _adapt_browser_extract(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    if ctx.get("dry_run"):
        return {"ok": True, "dry_run": True, "status": "dry_run", "text": "", "actual_url": ""}
    port = int(params["port"]) if params.get("port") is not None else cdp_client.DEFAULT_CDP_PORT
    return browser_extract(
        mode=str(params.get("mode") or "text"),
        selector=str(params.get("selector") or ""),
        url_hint=str(params.get("url_hint") or ""),
        max_chars=int(params.get("max_chars") or 4000),
        max_items=int(params.get("max_items") or 50),
        port=port,
    )


def _adapt_browser_fill(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    selector = str(params.get("selector") or "")
    label = str(params.get("label") or "")
    text = str(params.get("text") or "")
    mode, query = _resolve_target_mode(selector, label, "")
    if not query:
        return {"ok": False, "status": "invalid_target", "error": "Non-empty selector or label is required."}
    blocked, b_status, b_reason = _classify_sensitive_field(query, is_selector=(mode == "selector"))
    if blocked:
        return {"ok": False, "status": b_status, "blocked": True, "requires_approval": False, "error": b_reason}
    if ctx.get("dry_run"):
        return {"ok": True, "dry_run": True, "status": "dry_run", "filled": False, "length": len(text)}
    port = int(params["port"]) if params.get("port") is not None else cdp_client.DEFAULT_CDP_PORT
    return browser_fill(
        selector=selector,
        label=label,
        text=text,
        url_hint=str(params.get("url_hint") or ""),
        port=port,
    )


def _adapt_browser_click(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    selector = str(params.get("selector") or "")
    label = str(params.get("label") or "")
    url_hint = str(params.get("url_hint") or "")
    _, query = _resolve_target_mode(selector, label, "")
    if not query:
        return {"ok": False, "status": "invalid_target", "error": "Non-empty selector or label is required."}
    pre_risk = classify_browser_action_risk(query, url=url_hint)
    if pre_risk["requires_approval"]:
        return {
            "ok": False,
            "status": "approval_required",
            "requires_approval": True,
            "tier": pre_risk["tier"],
            "risk": pre_risk,
            "target": scrub_secrets(query)[:120],
            "url_hint": url_hint,
            "error": f"Approval required ({pre_risk['tier']}): {pre_risk['reason']}",
        }
    if ctx.get("dry_run"):
        return {"ok": True, "dry_run": True, "status": "dry_run", "clicked": False, "requires_approval": False, "tier": pre_risk["tier"]}
    port = int(params["port"]) if params.get("port") is not None else cdp_client.DEFAULT_CDP_PORT
    # Skill calls NEVER bypass approval gates via LLM-supplied flags.
    return browser_click(
        selector=selector,
        label=label,
        url_hint=url_hint,
        port=port,
        approved=False,
    )


def build_browser_skill_specs() -> list[Any]:
    """Return SkillSpec list ready for SkillRegistry registration."""
    from .skill_registry import SkillSpec

    return [
        SkillSpec(
            "browser.profile_status",
            "browser",
            "Inspect dedicated Aero persistent Chrome CDP profile status and open tab count (read-only)",
            {"port": "int"},
            {"profile_dir": "str", "cdp_available": "bool", "tab_count": "int"},
            "readonly",
            False,
            "light",
            5.0,
            True,
            "result_ok",
            _adapt_profile_status,
            param_descriptions={
                "port": "Loopback Chrome CDP debug port (default 9222).",
            },
        ),
        SkillSpec(
            "browser.extract",
            "browser",
            "Extract bounded, secret-scrubbed, prompt-injection-fenced text/links/tables from a matched Chrome tab",
            {"url_hint": "str", "mode": "str", "selector": "str", "max_chars": "int", "max_items": "int", "port": "int"},
            {"text": "str", "actual_url": "str", "links": "list", "tables": "list"},
            "readonly",
            True,
            "light",
            12.0,
            True,
            "result_ok",
            _adapt_browser_extract,
            param_descriptions={
                "url_hint": "Substring matching the target tab URL or title (never falls back to another tab).",
                "mode": "Extraction mode: 'text', 'links', 'tables', or 'all' (default 'text').",
                "selector": "Optional CSS selector scoping extraction.",
                "max_chars": "Maximum characters to return (64-12000, default 4000).",
                "max_items": "Maximum links or table rows to return (1-100, default 50).",
                "port": "Loopback Chrome CDP debug port (default 9222).",
            },
        ),
        SkillSpec(
            "browser.fill",
            "browser",
            "Fill a unique non-secret DOM field (strictly refuses password/OTP/PIN/CVV/token/secret and file uploads)",
            {"selector": "str", "label": "str", "text": "str", "url_hint": "str", "port": "int"},
            {"filled": "bool", "label": "str", "length": "int"},
            "reversible_local",
            True,
            "light",
            12.0,
            False,
            "result_ok",
            _adapt_browser_fill,
            ("text",),
            param_descriptions={
                "selector": "CSS selector matching exactly one visible non-secret input/textarea.",
                "label": "Visible label/placeholder matching exactly one non-secret input/textarea.",
                "text": "Plain text value to enter (never passwords, OTPs, CVVs, tokens, or secrets).",
                "url_hint": "Substring matching the target tab URL or title (never falls back to another tab).",
                "port": "Loopback Chrome CDP debug port (default 9222).",
            },
        ),
        SkillSpec(
            "browser.click",
            "browser",
            "Click a unique non-risky DOM button/link (gates submit, payment, checkout, send, post, publish, delete account, apply-now for approval)",
            {"selector": "str", "label": "str", "url_hint": "str", "port": "int"},
            {"clicked": "bool", "label": "str", "requires_approval": "bool"},
            "reversible_local",
            True,
            "light",
            12.0,
            False,
            "result_ok",
            _adapt_browser_click,
            param_descriptions={
                "selector": "CSS selector matching exactly one visible clickable element.",
                "label": "Visible text/aria-label matching exactly one clickable element.",
                "url_hint": "Substring matching the target tab URL or title (never falls back to another tab).",
                "port": "Loopback Chrome CDP debug port (default 9222).",
            },
        ),
    ]
