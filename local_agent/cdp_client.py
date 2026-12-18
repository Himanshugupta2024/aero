"""Dedicated-profile Chrome DevTools Protocol (CDP) client for Aero Phase 9.3 (Pillar B).

Connects strictly to an explicit loopback debug Chrome instance (127.0.0.1:9222) backed by a
separate profile (~/.aero/chrome-debug-profile). Never reads or copies cookies from normal
Chrome profiles. Falls back cleanly (returns None / ok=False) so callers can use UIA/OCR.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import urllib.request
from pathlib import Path
from typing import Any

from .brain import DEFAULT_HOME_DIR, scrub_secrets

DEFAULT_CDP_PORT = 9222
DEFAULT_CDP_HOST = "127.0.0.1"
DEFAULT_DEBUG_PROFILE_DIR = DEFAULT_HOME_DIR / "chrome-debug-profile"

_IRREVERSIBLE_RE = re.compile(
    r"\b(?:send|pay|buy|purchase|checkout|confirm|submit|publish|transfer|delete|remove|erase|uninstall|bhejo|hatao|khareedo)\b",
    re.I,
)
_PASSWORD_RE = re.compile(r"\b(?:password|passcode|passphrase|pin|otp|cvv|secret|token|api[\s_-]*key)\b", re.I)


def _is_safe_http_url(url: str, *, allow_about_blank: bool = False) -> bool:
    s = (url or "").strip().lower()
    if allow_about_blank and s == "about:blank":
        return True
    return s.startswith("http://") or s.startswith("https://")


def _find_chrome_exe() -> str | None:
    which = shutil.which("chrome.exe") or shutil.which("chrome")
    if which and Path(which).is_file():
        return which
    for env_key, rel in (
        ("ProgramFiles", "Google/Chrome/Application/chrome.exe"),
        ("ProgramFiles(x86)", "Google/Chrome/Application/chrome.exe"),
        ("LOCALAPPDATA", "Google/Chrome/Application/chrome.exe"),
    ):
        base = os.environ.get(env_key) or ""
        if base:
            cand = Path(base) / rel
            if cand.is_file():
                return str(cand)
    return None


def probe_cdp(*, port: int = DEFAULT_CDP_PORT, timeout_s: float = 0.25) -> list[dict[str, Any]] | None:
    """Probe loopback Chrome CDP /json/list; return page targets or None when unavailable."""
    url = f"http://{DEFAULT_CDP_HOST}:{int(port)}/json/list"
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            if int(getattr(resp, "status", 200)) >= 400:
                return None
            raw = json.loads(resp.read().decode("utf-8", errors="replace"))
        if not isinstance(raw, list):
            return None
        return [t for t in raw if isinstance(t, dict) and t.get("type") == "page" and t.get("webSocketDebuggerUrl")]
    except Exception:
        return None


def _pick_target(targets: list[dict[str, Any]], url_hint: str = "") -> dict[str, Any] | None:
    if not targets:
        return None
    hint = (url_hint or "").strip().lower()
    if hint:
        for t in targets:
            if hint in str(t.get("url") or "").lower() or hint in str(t.get("title") or "").lower():
                return t
    return targets[0]


def launch_debug_chrome(
    url: str = "about:blank",
    *,
    port: int = DEFAULT_CDP_PORT,
    profile_dir: Path | None = None,
    headless: bool = False,
) -> tuple[bool, str, subprocess.Popen[Any] | None]:
    """Launch Chrome explicitly with a dedicated separate --user-data-dir."""
    if not _is_safe_http_url(url, allow_about_blank=True):
        return False, f"Refused non-http(s) URL '{url}'.", None
    exe = _find_chrome_exe()
    if not exe:
        return False, "Google Chrome executable not found.", None
    prof = profile_dir or DEFAULT_DEBUG_PROFILE_DIR
    prof.mkdir(parents=True, exist_ok=True)
    args = [
        exe,
        f"--remote-debugging-port={int(port)}",
        f"--user-data-dir={prof}",
        "--no-first-run",
        "--no-default-browser-check",
    ]
    if headless:
        args.append("--headless=new")
    args.append(url)
    try:
        proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True, f"Launched debug Chrome on {DEFAULT_CDP_HOST}:{int(port)} (profile: {prof})", proc
    except Exception as exc:
        return False, f"Could not launch debug Chrome: {exc}", None


async def _ws_eval_async(ws_url: str, expression: str, *, timeout_s: float = 3.0) -> tuple[bool, Any, str]:
    import websockets

    if not ws_url.startswith(f"ws://{DEFAULT_CDP_HOST}:"):
        return False, None, "Refused non-loopback CDP websocket URL."
    try:
        async with websockets.connect(ws_url, open_timeout=timeout_s, close_timeout=1.0) as ws:
            payload = {
                "id": 1,
                "method": "Runtime.evaluate",
                "params": {"expression": expression, "returnByValue": True, "awaitPromise": False},
            }
            await ws.send(json.dumps(payload))
            deadline = asyncio.get_running_loop().time() + timeout_s
            while True:
                rem = max(0.05, deadline - asyncio.get_running_loop().time())
                raw = await asyncio.wait_for(ws.recv(), timeout=rem)
                msg = json.loads(raw)
                if msg.get("id") == 1:
                    res = (msg.get("result") or {}).get("result") or {}
                    if (msg.get("result") or {}).get("exceptionDetails"):
                        return False, None, str((msg["result"]["exceptionDetails"]).get("text") or "JS exception")
                    return True, res.get("value"), ""
    except Exception as exc:
        return False, None, str(exc)


def _cdp_eval(ws_url: str, expression: str, *, timeout_s: float = 3.0) -> tuple[bool, Any, str]:
    return asyncio.run(_ws_eval_async(ws_url, expression, timeout_s=timeout_s))


def read_page(*, url_hint: str = "", port: int = DEFAULT_CDP_PORT) -> dict[str, Any]:
    targets = probe_cdp(port=port)
    if targets is None:
        return {"ok": False, "fallback": "uia_ocr", "error": f"CDP unavailable on {DEFAULT_CDP_HOST}:{int(port)}"}
    target = _pick_target(targets, url_hint)
    if target is None:
        return {"ok": False, "fallback": "uia_ocr", "error": "No open page tab found."}
    js = (
        "JSON.stringify({"
        "url: String(location.href || ''),"
        "title: String(document.title || ''),"
        "readyState: String(document.readyState || ''),"
        "text: String((document.body && document.body.innerText) || '').slice(0, 3000)"
        "})"
    )
    ok, val, err = _cdp_eval(str(target["webSocketDebuggerUrl"]), js)
    if not ok:
        return {"ok": False, "fallback": "uia_ocr", "error": err}
    try:
        info = json.loads(val) if isinstance(val, str) else {}
    except Exception:
        return {"ok": False, "fallback": "uia_ocr", "error": "Invalid CDP page payload."}
    info["text"] = scrub_secrets(str(info.get("text") or ""))
    return {"ok": True, **info}


def list_elements(*, url_hint: str = "", port: int = DEFAULT_CDP_PORT, max_items: int = 40) -> dict[str, Any]:
    targets = probe_cdp(port=port)
    if targets is None:
        return {"ok": False, "fallback": "uia_ocr", "error": f"CDP unavailable on {DEFAULT_CDP_HOST}:{int(port)}"}
    target = _pick_target(targets, url_hint)
    if target is None:
        return {"ok": False, "fallback": "uia_ocr", "error": "No open page tab found."}
    cap = max(1, min(100, int(max_items)))
    js = (
        "(() => {"
        "const sels = 'a,button,input,textarea,select,[role=\"button\"],[role=\"link\"]';"
        "const nodes = Array.from(document.querySelectorAll(sels));"
        "document.querySelectorAll('[data-aero-id]').forEach(n => n.removeAttribute('data-aero-id'));"
        "const out = []; let idx = 0;"
        "for (const el of nodes) {"
        "  const tag = (el.tagName || '').toLowerCase();"
        "  const type = (el.getAttribute('type') || '').toLowerCase();"
        "  const ac = (el.getAttribute('autocomplete') || '').toLowerCase();"
        "  if (type === 'password' || ac.includes('password') || type === 'hidden') continue;"
        "  const r = el.getBoundingClientRect();"
        "  if (!r || r.width < 2 || r.height < 2) continue;"
        "  const st = window.getComputedStyle(el);"
        "  if (st.visibility === 'hidden' || st.display === 'none') continue;"
        "  idx += 1;"
        "  el.setAttribute('data-aero-id', String(idx));"
        "  const label = (el.getAttribute('aria-label') || el.innerText || el.value || el.getAttribute('placeholder') || el.getAttribute('name') || '').replace(/\\s+/g, ' ').trim().slice(0, 80);"
        "  out.push({id: idx, tag, role: el.getAttribute('role') || '', type, label});"
        f"  if (out.length >= {cap}) break;"
        "}"
        "return JSON.stringify({url: location.href, title: document.title, elements: out});"
        "})()"
    )
    ok, val, err = _cdp_eval(str(target["webSocketDebuggerUrl"]), js)
    if not ok:
        return {"ok": False, "fallback": "uia_ocr", "error": err}
    try:
        info = json.loads(val) if isinstance(val, str) else {}
    except Exception:
        return {"ok": False, "fallback": "uia_ocr", "error": "Invalid CDP element payload."}
    return {"ok": True, **info}


def click_element(elem_id: int, *, url_hint: str = "", port: int = DEFAULT_CDP_PORT) -> dict[str, Any]:
    targets = probe_cdp(port=port)
    if targets is None:
        return {"ok": False, "fallback": "uia_ocr", "error": f"CDP unavailable on {DEFAULT_CDP_HOST}:{int(port)}"}
    target = _pick_target(targets, url_hint)
    if target is None:
        return {"ok": False, "fallback": "uia_ocr", "error": "No open page tab found."}
    eid = int(elem_id)
    probe_js = (
        f"(() => {{"
        f"const el = document.querySelector('[data-aero-id=\"{eid}\"]');"
        "if (!el) return JSON.stringify({found: false});"
        "const label = (el.getAttribute('aria-label') || el.innerText || el.value || el.getAttribute('title') || '').replace(/\\s+/g, ' ').trim().slice(0, 80);"
        "return JSON.stringify({found: true, label, tag: (el.tagName || '').toLowerCase()});"
        "})()"
    )
    ok_p, val_p, err_p = _cdp_eval(str(target["webSocketDebuggerUrl"]), probe_js)
    if not ok_p:
        return {"ok": False, "error": err_p}
    info = json.loads(val_p) if isinstance(val_p, str) else {}
    if not info.get("found"):
        return {"ok": False, "error": f"Element #{eid} not found. Run list_elements first."}
    label = str(info.get("label") or "")
    if _IRREVERSIBLE_RE.search(label):
        return {
            "ok": False,
            "confirm_required": True,
            "label": label,
            "error": f"Blocked irreversible CDP click on '{label}'. Requires local manual action.",
        }
    click_js = (
        f"(() => {{"
        f"const el = document.querySelector('[data-aero-id=\"{eid}\"]');"
        "if (!el) return false;"
        "el.scrollIntoView({block: 'center'});"
        "el.click();"
        "return true;"
        "})()"
    )
    ok_c, val_c, err_c = _cdp_eval(str(target["webSocketDebuggerUrl"]), click_js)
    if not ok_c or not val_c:
        return {"ok": False, "error": err_c or f"Could not click element #{eid}."}
    return {"ok": True, "clicked": eid, "label": label}


def fill_element(elem_id: int, text: str, *, url_hint: str = "", port: int = DEFAULT_CDP_PORT) -> dict[str, Any]:
    targets = probe_cdp(port=port)
    if targets is None:
        return {"ok": False, "fallback": "uia_ocr", "error": f"CDP unavailable on {DEFAULT_CDP_HOST}:{int(port)}"}
    target = _pick_target(targets, url_hint)
    if target is None:
        return {"ok": False, "fallback": "uia_ocr", "error": "No open page tab found."}
    eid = int(elem_id)
    probe_js = (
        f"(() => {{"
        f"const el = document.querySelector('[data-aero-id=\"{eid}\"]');"
        "if (!el) return JSON.stringify({found: false});"
        "const type = (el.getAttribute('type') || '').toLowerCase();"
        "const ac = (el.getAttribute('autocomplete') || '').toLowerCase();"
        "const label = (el.getAttribute('aria-label') || el.getAttribute('placeholder') || el.getAttribute('name') || '').replace(/\\s+/g, ' ').trim().slice(0, 80);"
        "return JSON.stringify({found: true, type, ac, label, tag: (el.tagName || '').toLowerCase()});"
        "})()"
    )
    ok_p, val_p, err_p = _cdp_eval(str(target["webSocketDebuggerUrl"]), probe_js)
    if not ok_p:
        return {"ok": False, "error": err_p}
    info = json.loads(val_p) if isinstance(val_p, str) else {}
    if not info.get("found"):
        return {"ok": False, "error": f"Element #{eid} not found. Run list_elements first."}
    label = str(info.get("label") or "")
    if info.get("type") == "password" or "password" in str(info.get("ac") or "") or _PASSWORD_RE.search(label):
        return {"ok": False, "error": f"Blocked filling password/secret field '{label or eid}'."}
    safe_val = json.dumps(str(text))
    fill_js = (
        f"(() => {{"
        f"const el = document.querySelector('[data-aero-id=\"{eid}\"]');"
        "if (!el) return false;"
        "el.focus();"
        f"el.value = {safe_val};"
        "el.dispatchEvent(new Event('input', {bubbles: true}));"
        "el.dispatchEvent(new Event('change', {bubbles: true}));"
        "return true;"
        "})()"
    )
    ok_f, val_f, err_f = _cdp_eval(str(target["webSocketDebuggerUrl"]), fill_js)
    if not ok_f or not val_f:
        return {"ok": False, "error": err_f or f"Could not fill element #{eid}."}
    return {"ok": True, "filled": eid, "label": label, "length": len(str(text))}


def navigate(url: str, *, url_hint: str = "", port: int = DEFAULT_CDP_PORT) -> dict[str, Any]:
    if not _is_safe_http_url(url):
        return {"ok": False, "error": f"Refused non-http(s) URL '{url}'."}
    targets = probe_cdp(port=port)
    if targets is None:
        return {"ok": False, "fallback": "uia_ocr", "error": f"CDP unavailable on {DEFAULT_CDP_HOST}:{int(port)}"}
    target = _pick_target(targets, url_hint)
    if target is None:
        return {"ok": False, "fallback": "uia_ocr", "error": "No open page tab found."}
    safe_url = json.dumps(url.strip())
    ok, _, err = _cdp_eval(str(target["webSocketDebuggerUrl"]), f"location.href = {safe_url}; true;")
    return {"ok": ok, "url": url.strip(), "error": err if not ok else ""}


def match_element_by_label(query: str, elements: list[dict[str, Any]], *, prefer_tags: frozenset[str] | None = None) -> dict[str, Any] | None:
    """Pick the best DOM element dict matching a human label (exact > prefix > token overlap)."""
    q = " ".join((query or "").lower().split()).strip()
    if len(q) < 2 or not elements:
        return None
    q_tokens = set(re.findall(r"[a-z0-9]{2,}", q))
    best: tuple[float, int, dict[str, Any]] | None = None
    for el in elements:
        if not isinstance(el, dict):
            continue
        lbl = " ".join(str(el.get("label") or "").lower().split()).strip()
        if not lbl:
            continue
        tag = str(el.get("tag") or "").lower()
        score = 0.0
        if lbl == q:
            score = 1.0
        elif lbl.startswith(q) or q.startswith(lbl):
            score = 0.85
        elif q in lbl:
            score = 0.72
        elif q_tokens:
            e_tokens = set(re.findall(r"[a-z0-9]{2,}", lbl))
            overlap = len(q_tokens & e_tokens)
            if overlap > 0:
                ratio = overlap / max(1, len(q_tokens))
                if ratio >= 0.5:
                    score = 0.4 + 0.3 * ratio
        if score <= 0.0:
            continue
        if prefer_tags and tag in prefer_tags:
            score += 0.08
        # Prefer shorter exact labels over huge container text
        cand = (score, -len(lbl), el)
        if best is None or cand > best:
            best = cand
    return best[2] if best is not None else None


def find_element_by_label(
    query: str,
    *,
    url_hint: str = "",
    port: int = DEFAULT_CDP_PORT,
    prefer_tags: frozenset[str] | None = None,
    max_items: int = 60,
) -> dict[str, Any] | None:
    """List visible DOM elements on loopback CDP and return best label match, or None."""
    listed = list_elements(url_hint=url_hint, port=port, max_items=max_items)
    if not listed.get("ok"):
        return None
    return match_element_by_label(query, list(listed.get("elements") or []), prefer_tags=prefer_tags)


def check_media_cdp(*, url_hint: str = "", resume: bool = False, port: int = DEFAULT_CDP_PORT) -> dict[str, Any] | None:
    """Check active HTML5 video/audio playback on loopback CDP; optionally resume if paused."""
    targets = probe_cdp(port=port, timeout_s=0.2)
    if not targets:
        return None
    target = _pick_target(targets, url_hint)
    if target is None:
        return None
    resume_flag = "true" if resume else "false"
    js = (
        "(() => {"
        "const list = Array.from(document.querySelectorAll('video,audio'));"
        "const playing = list.some(m => !m.paused && !m.ended && m.readyState >= 2);"
        "let resumed = false;"
        f"if ({resume_flag} && !playing) {{"
        "  const m = list.find(x => x.readyState >= 1) || list[0];"
        "  if (m && m.paused) { try { m.play(); resumed = true; } catch(e) {} }"
        "}"
        "return JSON.stringify({hasMedia: list.length > 0, playing, resumed, title: String(document.title || '')});"
        "})()"
    )
    ok, val, _err = _cdp_eval(str(target["webSocketDebuggerUrl"]), js, timeout_s=1.5)
    if not ok:
        return None
    try:
        info = json.loads(val) if isinstance(val, str) else None
        return info if isinstance(info, dict) else None
    except Exception:
        return None
