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
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .brain import DEFAULT_HOME_DIR, scrub_secrets

DEFAULT_CDP_PORT = 9222
BROWSER_CDP_DEFAULTS: dict[str, tuple[int, str]] = {
    "chrome": (9222, "chrome-debug-profile"),
    "google chrome": (9222, "chrome-debug-profile"),
    "brave": (9223, "brave-debug-profile"),
    "edge": (9224, "edge-debug-profile"),
    "microsoft edge": (9224, "edge-debug-profile"),
}


def browser_cdp_config(browser: str, *, base_dir: Path | None = None) -> dict[str, Any]:
    """Return an isolated remote-debugging port and non-default --user-data-dir per browser."""
    key = " ".join((browser or "chrome").lower().split()).strip()
    port, prof_name = BROWSER_CDP_DEFAULTS.get(key, (9222, f"{key.replace(' ', '-')}-debug-profile"))
    root = base_dir or (Path.home() / ".aero")
    return {
        "browser": key,
        "port": int(port),
        "user_data_dir": str(root / prof_name),
    }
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
        # Never fall back silently to targets[0] when an explicit url_hint was supplied.
        return None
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


def _is_loopback_cdp_ws_url(ws_url: str) -> bool:
    """Strictly validate ws://127.0.0.1:<port>/... (blocks userinfo/subdomain confusion)."""
    try:
        parsed = urllib.parse.urlparse(str(ws_url or ""))
        port = parsed.port
    except ValueError:
        return False
    except Exception:
        return False
    return (
        parsed.scheme == "ws"
        and parsed.hostname == DEFAULT_CDP_HOST
        and parsed.username is None
        and parsed.password is None
        and port is not None
        and 1 <= port <= 65535
    )


def _run_coro_sync(coro: Any, *, timeout_s: float = 10.0) -> Any:
    """Run an async coroutine safely from sync code even when an event loop is already running."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="aero-cdp") as pool:
        return pool.submit(asyncio.run, coro).result(timeout=max(1.0, float(timeout_s) + 2.0))


async def _ws_eval_async(ws_url: str, expression: str, *, timeout_s: float = 3.0) -> tuple[bool, Any, str]:
    import websockets

    if not _is_loopback_cdp_ws_url(ws_url):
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
    return _run_coro_sync(_ws_eval_async(ws_url, expression, timeout_s=timeout_s), timeout_s=timeout_s)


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
    from .audit import fence_untrusted_text

    scrubbed = scrub_secrets(str(info.get("text") or ""))
    info["text"] = fence_untrusted_text("CDP_DOM", scrubbed, max_chars=3000)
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
        "  const rawHref = (tag === 'a' && el.href) ? String(el.href) : '';"
        "  const href = /^https?:\\/\\//i.test(rawHref) ? rawHref.slice(0, 260) : '';"
        "  out.push(href ? {id: idx, tag, role: el.getAttribute('role') || '', type, label, href} : {id: idx, tag, role: el.getAttribute('role') || '', type, label});"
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


def pause_media_cdp(*, url_hint: str = "", port: int = DEFAULT_CDP_PORT) -> dict[str, Any] | None:
    """Pause active HTML5 video/audio playback on loopback CDP without toggling already-paused media."""
    targets = probe_cdp(port=port, timeout_s=0.2)
    if not targets:
        return None
    target = _pick_target(targets, url_hint)
    if target is None:
        return None
    js = (
        "(() => {"
        "const list = Array.from(document.querySelectorAll('video,audio'));"
        "const active = list.filter(m => !m.paused && !m.ended && m.readyState >= 2);"
        "let paused = false;"
        "if (active.length > 0) {"
        "  for (const m of active) { try { m.pause(); paused = true; } catch(e) {} }"
        "}"
        "const stillPlaying = list.some(m => !m.paused && !m.ended && m.readyState >= 2);"
        "return JSON.stringify({hasMedia: list.length > 0, wasPlaying: active.length > 0, playing: stillPlaying, paused, title: String(document.title || '')});"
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


_AUTH_WALL_RE = re.compile(
    r"\b(?:sign\s+in|log\s+in|login\s+required|enter\s+(?:your\s+)?password|two[- ]factor|2fa|verification\s+code|enter\s+otp)\b",
    re.I,
)
_CAPTCHA_RE = re.compile(
    r"\b(?:captcha|verify\s+you\s+are\s+human|i'?m\s+not\s+a\s+robot|recaptcha|hcaptcha|turnstile|security\s+check)\b",
    re.I,
)


def read_media_state(*, url_hint: str = "", port: int = DEFAULT_CDP_PORT) -> dict[str, Any] | None:
    """Read active HTML5 video/audio URL, title, currentTime, duration, and playing state via loopback CDP."""
    targets = probe_cdp(port=port, timeout_s=0.2)
    if not targets:
        return None
    target = _pick_target(targets, url_hint)
    if target is None:
        return None
    js = (
        "(() => {"
        "const list = Array.from(document.querySelectorAll('video,audio'));"
        "const v = list.find(x => !x.paused && !x.ended && x.readyState >= 2) || list.find(x => x.tagName === 'VIDEO') || list[0];"
        "return JSON.stringify({"
        "  url: String(location.href || ''),"
        "  title: String(document.title || ''),"
        "  hasMedia: Boolean(v),"
        "  playing: Boolean(v && !v.paused && !v.ended && v.readyState >= 2),"
        "  paused: Boolean(v && v.paused),"
        "  currentTime: v ? Math.floor(Number(v.currentTime || 0)) : 0,"
        "  duration: v && isFinite(v.duration) ? Math.floor(Number(v.duration || 0)) : 0"
        "});"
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


def play_first_youtube_video(*, port: int = DEFAULT_CDP_PORT, timeout_s: float = 4.0) -> dict[str, Any]:
    """Click the first visible YouTube watch result and verify HTML5 video playback starts."""
    import time as _time

    targets = probe_cdp(port=port, timeout_s=0.25)
    if not targets:
        return {"ok": False, "verified": False, "fallback": "uia_ocr", "error": "CDP unavailable."}
    target = _pick_target(targets, "youtube")
    if target is None:
        return {"ok": False, "verified": False, "error": "No YouTube tab open in debug Chrome."}
    ws = str(target["webSocketDebuggerUrl"])
    click_js = (
        "(() => {"
        "const links = Array.from(document.querySelectorAll('ytd-video-renderer a#video-title, a#video-title-link'));"
        "for (const a of links) {"
        "  const href = String(a.getAttribute('href') || '');"
        "  if (!href.includes('/watch?v=')) continue;"
        "  const r = a.getBoundingClientRect();"
        "  if (!r || r.width < 10 || r.height < 8) continue;"
        "  const title = (a.getAttribute('title') || a.innerText || '').replace(/\\s+/g, ' ').trim().slice(0, 120);"
        "  a.scrollIntoView({block: 'center'});"
        "  a.click();"
        "  return JSON.stringify({clicked: true, title, href});"
        "}"
        "return JSON.stringify({clicked: false});"
        "})()"
    )
    ok, val, err = _cdp_eval(ws, click_js, timeout_s=3.0)
    if not ok:
        return {"ok": False, "verified": False, "error": err}
    info = json.loads(val) if isinstance(val, str) else {}
    if not info.get("clicked"):
        return {"ok": False, "verified": False, "error": "No playable YouTube watch result found."}

    deadline = _time.monotonic() + max(0.5, float(timeout_s))
    last_state: dict[str, Any] = {}
    while _time.monotonic() < deadline:
        st = read_media_state(url_hint="youtube", port=port)
        if st:
            last_state = st
            if st.get("playing"):
                return {
                    "ok": True,
                    "verified": True,
                    "title": str(st.get("title") or info.get("title") or ""),
                    "url": str(st.get("url") or ""),
                    "position_sec": int(st.get("currentTime") or 0),
                }
        _time.sleep(0.4)

    return {
        "ok": True,
        "verified": False,
        "title": str(last_state.get("title") or info.get("title") or ""),
        "url": str(last_state.get("url") or ""),
        "position_sec": int(last_state.get("currentTime") or 0),
        "error": "Opened video, but playback was not confirmed yet (paused or still buffering).",
    }


def fill_search_box(query: str, *, url_hint: str = "", port: int = DEFAULT_CDP_PORT) -> dict[str, Any]:
    """Find a visible non-secret search box via CDP, fill query, and submit Enter/form."""
    q = str(query or "").strip()
    if not q:
        return {"ok": False, "error": "Missing search query."}
    targets = probe_cdp(port=port, timeout_s=0.25)
    if not targets:
        return {"ok": False, "fallback": "uia_ocr", "error": "CDP unavailable."}
    target = _pick_target(targets, url_hint)
    if target is None:
        return {"ok": False, "fallback": "uia_ocr", "error": "No open page tab found."}
    safe_q = json.dumps(q)
    js = (
        "(() => {"
        "const cands = Array.from(document.querySelectorAll("
        "  'input[type=\"search\"], [role=\"searchbox\"], input[name=\"q\"], input[name=\"k\"], input[name=\"search_query\"], input[placeholder*=\"search\" i], input[aria-label*=\"search\" i]'"
        "));"
        "for (const el of cands) {"
        "  const type = (el.getAttribute('type') || '').toLowerCase();"
        "  const ac = (el.getAttribute('autocomplete') || '').toLowerCase();"
        "  if (type === 'password' || ac.includes('password') || type === 'hidden') continue;"
        "  const r = el.getBoundingClientRect();"
        "  if (!r || r.width < 20 || r.height < 12) continue;"
        "  const label = (el.getAttribute('aria-label') || el.getAttribute('placeholder') || el.getAttribute('name') || '').slice(0, 60);"
        "  el.focus();"
        f"  el.value = {safe_q};"
        "  el.dispatchEvent(new Event('input', {bubbles: true}));"
        "  el.dispatchEvent(new Event('change', {bubbles: true}));"
        "  if (el.form && typeof el.form.requestSubmit === 'function') { el.form.requestSubmit(); }"
        "  else if (el.form) { el.form.submit(); }"
        "  else { el.dispatchEvent(new KeyboardEvent('keydown', {key: 'Enter', code: 'Enter', keyCode: 13, bubbles: true})); }"
        "  return JSON.stringify({ok: true, label, url: String(location.href || '')});"
        "}"
        "return JSON.stringify({ok: false, error: 'No visible search box found.'});"
        "})()"
    )
    ok, val, err = _cdp_eval(str(target["webSocketDebuggerUrl"]), js, timeout_s=3.0)
    if not ok:
        return {"ok": False, "error": err}
    try:
        return json.loads(val) if isinstance(val, str) else {"ok": False, "error": "Invalid CDP response."}
    except Exception:
        return {"ok": False, "error": "Invalid CDP response."}


def detect_form_fields_and_auth(*, url_hint: str = "", port: int = DEFAULT_CDP_PORT) -> dict[str, Any]:
    """Detect login/CAPTCHA walls and visible non-password form fields on loopback CDP."""
    targets = probe_cdp(port=port, timeout_s=0.25)
    if not targets:
        return {"ok": False, "fallback": "uia_ocr", "error": "CDP unavailable."}
    target = _pick_target(targets, url_hint)
    if target is None:
        return {"ok": False, "fallback": "uia_ocr", "error": "No open page tab found."}
    js = (
        "(() => {"
        "const bodyText = String((document.body && document.body.innerText) || '').slice(0, 4000);"
        "const hasPwd = Array.from(document.querySelectorAll('input[type=\"password\"]')).some(el => {"
        "  const r = el.getBoundingClientRect(); return r && r.width > 2 && r.height > 2;"
        "});"
        "const nodes = Array.from(document.querySelectorAll('input,textarea,select,button,[role=\"button\"]'));"
        "document.querySelectorAll('[data-aero-id]').forEach(n => n.removeAttribute('data-aero-id'));"
        "const fields = []; let hasSubmit = false; let idx = 0;"
        "for (const el of nodes) {"
        "  const tag = (el.tagName || '').toLowerCase();"
        "  const type = (el.getAttribute('type') || '').toLowerCase();"
        "  const ac = (el.getAttribute('autocomplete') || '').toLowerCase();"
        "  if (type === 'password' || ac.includes('password') || type === 'hidden') continue;"
        "  const r = el.getBoundingClientRect();"
        "  if (!r || r.width < 2 || r.height < 2) continue;"
        "  const st = window.getComputedStyle(el);"
        "  if (st.visibility === 'hidden' || st.display === 'none') continue;"
        "  const lblFor = el.id ? document.querySelector('label[for=\"' + CSS.escape(el.id) + '\"]') : null;"
        "  const label = ((lblFor && lblFor.innerText) || el.getAttribute('aria-label') || el.getAttribute('placeholder') || el.getAttribute('name') || el.innerText || '').replace(/\\s+/g, ' ').trim().slice(0, 80);"
        "  if (tag === 'button' || el.getAttribute('role') === 'button' || type === 'submit') {"
        "    if (/submit\\s+application|submit|apply\\s+now|send\\s+application/i.test(label)) hasSubmit = true;"
        "    continue;"
        "  }"
        "  idx += 1;"
        "  el.setAttribute('data-aero-id', String(idx));"
        "  fields.push({id: idx, tag, type, label, required: el.hasAttribute('required'), hasValue: Boolean(el.value)});"
        "  if (fields.length >= 60) break;"
        "}"
        "return JSON.stringify({url: String(location.href || ''), title: String(document.title || ''), hasPwd, bodyText, fields, hasSubmit});"
        "})()"
    )
    ok, val, err = _cdp_eval(str(target["webSocketDebuggerUrl"]), js, timeout_s=3.0)
    if not ok:
        return {"ok": False, "error": err}
    try:
        info = json.loads(val) if isinstance(val, str) else {}
    except Exception:
        return {"ok": False, "error": "Invalid CDP form payload."}
    body = str(info.get("bodyText") or "")
    captcha = bool(_CAPTCHA_RE.search(body))
    auth_wall = bool(info.get("hasPwd")) or (
        bool(_AUTH_WALL_RE.search(body)) and len(info.get("fields") or []) <= 2
    )
    return {
        "ok": True,
        "url": str(info.get("url") or ""),
        "title": str(info.get("title") or ""),
        "auth_wall": auth_wall,
        "captcha": captcha,
        "fields": list(info.get("fields") or []),
        "has_submit": bool(info.get("hasSubmit")),
    }


def fill_web_ai_prompt(
    prompt: str,
    *,
    url_hint: str = "",
    auto_submit: bool = False,
    port: int = DEFAULT_CDP_PORT,
) -> dict[str, Any]:
    """Fill prompt into Gemini/ChatGPT/Claude/Perplexity composer via CDP; pauses on auth/CAPTCHA."""
    text = str(prompt or "").strip()
    if not text:
        return {"ok": False, "error": "Missing prompt text."}
    if _PASSWORD_RE.search(text):
        return {"ok": False, "error": "Refused sending password/OTP/API-key text to an external AI site."}
    probe = detect_form_fields_and_auth(url_hint=url_hint, port=port)
    if not probe.get("ok"):
        return probe
    if probe.get("captcha"):
        return {"ok": False, "needs_user": True, "reason": "captcha", "error": "CAPTCHA detected — complete it manually."}
    if probe.get("auth_wall"):
        return {"ok": False, "needs_user": True, "reason": "login", "error": "Sign-in required — log in manually in Chrome."}

    targets = probe_cdp(port=port, timeout_s=0.25)
    target = _pick_target(targets or [], url_hint)
    if target is None:
        return {"ok": False, "fallback": "uia_ocr", "error": "No open AI tab found."}
    safe_text = json.dumps(text)
    submit_flag = "true" if auto_submit else "false"
    js = (
        "(() => {"
        "const sels = ['[contenteditable=\"true\"][role=\"textbox\"]', 'div[contenteditable=\"true\"]', 'textarea[placeholder]', 'textarea'];"
        "let box = null;"
        "for (const s of sels) {"
        "  for (const el of Array.from(document.querySelectorAll(s))) {"
        "    const r = el.getBoundingClientRect();"
        "    if (r && r.width > 80 && r.height > 20) { box = el; break; }"
        "  }"
        "  if (box) break;"
        "}"
        "if (!box) return JSON.stringify({ok: false, error: 'Prompt composer box not found.'});"
        "box.focus();"
        "if (box.isContentEditable) {"
        f"  box.textContent = {safe_text};"
        "  box.dispatchEvent(new InputEvent('input', {bubbles: true, inputType: 'insertText'}));"
        "} else {"
        f"  box.value = {safe_text};"
        "  box.dispatchEvent(new Event('input', {bubbles: true}));"
        "  box.dispatchEvent(new Event('change', {bubbles: true}));"
        "}"
        "let submitted = false;"
        f"if ({submit_flag}) {{"
        "  const sendBtn = Array.from(document.querySelectorAll('button,[role=\"button\"]')).find(b => {"
        "    const l = ((b.getAttribute('aria-label') || b.innerText || '')).toLowerCase();"
        "    return /send\\s+message|send\\s+prompt|^send$|^submit$/.test(l.trim()) && !b.disabled;"
        "  });"
        "  if (sendBtn) { sendBtn.click(); submitted = true; }"
        "}"
        "return JSON.stringify({ok: true, filled: true, submitted});"
        "})()"
    )
    ok, val, err = _cdp_eval(str(target["webSocketDebuggerUrl"]), js, timeout_s=3.0)
    if not ok:
        return {"ok": False, "error": err}
    try:
        return json.loads(val) if isinstance(val, str) else {"ok": False, "error": "Invalid CDP response."}
    except Exception:
        return {"ok": False, "error": "Invalid CDP response."}


async def _ws_set_file_async(ws_url: str, css_selector: str, file_path: str, *, timeout_s: float = 3.0) -> tuple[bool, str]:
    import websockets

    if not _is_loopback_cdp_ws_url(ws_url):
        return False, "Refused non-loopback CDP websocket URL."
    try:
        async with websockets.connect(ws_url, open_timeout=timeout_s, close_timeout=1.0) as ws:
            async def _send(msg_id: int, method: str, params: dict[str, Any]) -> dict[str, Any]:
                await ws.send(json.dumps({"id": msg_id, "method": method, "params": params}))
                while True:
                    raw = await asyncio.wait_for(ws.recv(), timeout=timeout_s)
                    data = json.loads(raw)
                    if data.get("id") == msg_id:
                        return data

            doc = await _send(1, "DOM.getDocument", {"depth": 1})
            root_id = int(((doc.get("result") or {}).get("root") or {}).get("nodeId") or 0)
            if not root_id:
                return False, "Could not read DOM root."
            qs = await _send(2, "DOM.querySelector", {"nodeId": root_id, "selector": css_selector})
            node_id = int((qs.get("result") or {}).get("nodeId") or 0)
            if not node_id:
                return False, "File input not found."
            res = await _send(3, "DOM.setFileInputFiles", {"nodeId": node_id, "files": [file_path]})
            if res.get("error"):
                return False, str(res["error"].get("message") or "setFileInputFiles failed")
            return True, ""
    except Exception as exc:
        return False, str(exc)


def set_file_input(css_selector: str, file_path: Path | str, *, url_hint: str = "", port: int = DEFAULT_CDP_PORT) -> dict[str, Any]:
    """Attach an existing safe local resume file to an <input type='file'> via loopback CDP."""
    p = Path(file_path).resolve(strict=False)
    if not p.is_file() or p.suffix.lower() not in {".pdf", ".doc", ".docx"}:
        return {"ok": False, "error": f"Resume file must be an existing PDF/DOC/DOCX: {p}"}
    targets = probe_cdp(port=port, timeout_s=0.25)
    if not targets:
        return {"ok": False, "fallback": "uia_ocr", "error": "CDP unavailable."}
    target = _pick_target(targets, url_hint)
    if target is None:
        return {"ok": False, "error": "No open page tab found."}
    ok, err = _run_coro_sync(_ws_set_file_async(str(target["webSocketDebuggerUrl"]), css_selector, str(p)), timeout_s=5.0)
    return {"ok": ok, "file": str(p), "error": err}


_WEB_AI_AUTH_BLOCK_RE = re.compile(
    r"(?:verify\s+you\s+are\s+human|cloudflare|captcha|sign\s+in|log\s+in\s+to\s+continue|two[- ]factor|enter\s+otp)",
    re.I,
)


def read_web_ai_response(
    *,
    url_hint: str = "chatgpt.com",
    port: int = DEFAULT_CDP_PORT,
    stability_polls: int = 2,
    poll_interval_s: float = 0.6,
    timeout_s: float = 12.0,
    probe_fn: Any = None,
    eval_fn: Any = None,
    sleep_fn: Any = None,
) -> dict[str, Any]:
    """Capture latest completed assistant reply from a visible signed-in web-AI tab (zero auth/CAPTCHA bypass)."""
    import time as _time

    from .audit import fence_untrusted_text
    from .brain import scrub_secrets

    do_probe = probe_fn or probe_cdp
    do_eval = eval_fn or _cdp_eval
    do_sleep = sleep_fn or _time.sleep

    targets = do_probe(port=port, timeout_s=0.25)
    if not targets:
        return {"ok": False, "status": "cdp_unavailable", "auth_required": False, "error": "Chrome CDP (:9222) is not running."}
    target = _pick_target(targets, url_hint)
    if target is None:
        return {"ok": False, "status": "tab_not_found", "auth_required": False, "error": f"No visible tab matching '{url_hint}'."}
    ws_url = str(target.get("webSocketDebuggerUrl") or "")
    if not ws_url:
        return {"ok": False, "status": "no_ws", "auth_required": False, "error": "CDP target missing WebSocket URL."}

    js = """(() => {
      const url = location.href || '';
      const title = document.title || '';
      const bodySample = (document.body && document.body.innerText || '').slice(0, 600);
      const nodes = document.querySelectorAll('[data-message-author-role="assistant"], .markdown, article');
      const last = nodes.length ? nodes[nodes.length - 1] : null;
      const text = last ? (last.innerText || '').trim() : '';
      const stopBtn = !!document.querySelector('button[data-testid="stop-button"], button[aria-label*="Stop" i]');
      return { url, title, bodySample, text: text.slice(0, 6000), generating: stopBtn };
    })()"""

    deadline = _time.monotonic() + max(0.5, float(timeout_s))
    last_text = ""
    stable_hits = 0
    needed = max(1, int(stability_polls))
    while True:
        ok_ev, val, err_ev = do_eval(ws_url, js, timeout_s=3.0)
        if not ok_ev or not isinstance(val, dict):
            return {"ok": False, "status": "eval_failed", "error": err_ev or "Failed reading web-AI DOM."}
        title = str(val.get("title") or "")
        sample = str(val.get("bodySample") or "")
        if _WEB_AI_AUTH_BLOCK_RE.search(f"{title} {sample}"):
            return {
                "ok": False,
                "status": "auth_or_captcha_required",
                "auth_required": True,
                "actual_url": str(val.get("url") or ""),
                "error": "Web AI requires manual login or verification (CAPTCHA/Cloudflare) — paused cleanly.",
            }
        cur_text = str(val.get("text") or "").strip()
        generating = bool(val.get("generating"))
        if cur_text and not generating:
            if cur_text == last_text:
                stable_hits += 1
            else:
                stable_hits = 1
                last_text = cur_text
            if stable_hits >= needed:
                clean = scrub_secrets(cur_text)
                return {
                    "ok": True,
                    "status": "captured",
                    "actual_url": str(val.get("url") or ""),
                    "title": title,
                    "response_text": fence_untrusted_text("WEB_AI", clean, max_chars=6000),
                    "char_count": len(clean),
                }
        if _time.monotonic() >= deadline:
            break
        do_sleep(poll_interval_s)

    if last_text:
        clean = scrub_secrets(last_text)
        return {
            "ok": True,
            "status": "partial_capture",
            "response_text": fence_untrusted_text("WEB_AI", clean, max_chars=6000),
            "char_count": len(clean),
        }
    return {"ok": False, "status": "timeout_empty", "error": "Timed out waiting for a visible assistant response."}


_MFA_CHALLENGE_RE = re.compile(
    r"\b(?:enter\s+(?:the\s+)?(?:6[- ]digit\s+)?(?:code|otp|verification\s+code)|two[- ]factor|2fa|"
    r"authenticator\s+app|approve\s+sign[- ]in|check\s+your\s+phone|security\s+key|passkey)\b",
    re.I,
)


def inspect_login_form(*, url_hint: str = "", port: int = DEFAULT_CDP_PORT) -> dict[str, Any]:
    """Read-only login-form inspection (never reads input values, cookies, or session tokens)."""
    from .credential_vault import compute_form_fingerprint

    targets = probe_cdp(port=port, timeout_s=0.35)
    if not targets:
        return {"ok": False, "fallback": "manual_handoff", "error": f"CDP unavailable on {DEFAULT_CDP_HOST}:{int(port)}"}
    target = _pick_target(targets, url_hint)
    if target is None:
        return {"ok": False, "fallback": "manual_handoff", "error": "No open matching tab found."}
    js = (
        "(() => {"
        "const bodyText = String((document.body && document.body.innerText) || '').slice(0, 4000);"
        "const pwdNodes = Array.from(document.querySelectorAll('input[type=\"password\"]')).filter(el => {"
        "  const r = el.getBoundingClientRect(); const st = window.getComputedStyle(el);"
        "  return r && r.width > 2 && r.height > 2 && st.visibility !== 'hidden' && st.display !== 'none';"
        "});"
        "let formActionOrigin = location.origin || '';"
        "let userSel = ''; let pwdSel = ''; let fieldNames = [];"
        "if (pwdNodes.length > 0) {"
        "  const pwd = pwdNodes[0];"
        "  pwdSel = pwd.id ? ('#' + pwd.id) : (pwd.name ? ('input[name=\"' + pwd.name + '\"]') : 'input[type=\"password\"]');"
        "  const form = pwd.closest('form') || document;"
        "  if (form.tagName === 'FORM' && form.getAttribute('action')) {"
        "    try { formActionOrigin = new URL(form.getAttribute('action'), location.href).origin; } catch (_e) { formActionOrigin = location.origin || ''; }"
        "  }"
        "  const inputs = Array.from(form.querySelectorAll('input')).filter(el => {"
        "    const t = (el.getAttribute('type') || 'text').toLowerCase();"
        "    return ['email','text','tel','password','username'].includes(t);"
        "  });"
        "  fieldNames = inputs.map(el => String(el.getAttribute('name') || el.getAttribute('id') || el.getAttribute('type') || '')).slice(0, 16);"
        "  const userEl = inputs.find(el => {"
        "    const t = (el.getAttribute('type') || 'text').toLowerCase();"
        "    const ac = (el.getAttribute('autocomplete') || '').toLowerCase();"
        "    const nm = (el.getAttribute('name') || el.getAttribute('id') || '').toLowerCase();"
        "    return t === 'email' || ac.includes('user') || ac.includes('email') || /email|user|login|identifier/.test(nm);"
        "  });"
        "  if (userEl) {"
        "    userSel = userEl.id ? ('#' + userEl.id) : (userEl.name ? ('input[name=\"' + userEl.name + '\"]') : 'input[type=\"email\"]');"
        "  }"
        "}"
        "return JSON.stringify({url: String(location.href || ''), title: String(document.title || ''), "
        "hasPwd: pwdNodes.length > 0, pwdCount: pwdNodes.length, formActionOrigin, userSel, pwdSel, fieldNames, bodyText});"
        "})()"
    )
    ok, val, err = _cdp_eval(str(target["webSocketDebuggerUrl"]), js, timeout_s=3.0)
    if not ok:
        return {"ok": False, "error": err}
    try:
        info = json.loads(val) if isinstance(val, str) else {}
    except Exception:
        return {"ok": False, "error": "Invalid CDP login-form payload."}
    body = str(info.get("bodyText") or "")
    captcha = bool(_CAPTCHA_RE.search(body))
    mfa = bool(_MFA_CHALLENGE_RE.search(body)) and not bool(info.get("hasPwd"))
    fp = ""
    if info.get("hasPwd"):
        fp = compute_form_fingerprint(
            str(info.get("formActionOrigin") or ""),
            str(info.get("userSel") or ""),
            str(info.get("pwdSel") or ""),
            list(info.get("fieldNames") or ()),
        )
    return {
        "ok": True,
        "url": str(info.get("url") or ""),
        "title": str(info.get("title") or ""),
        "has_password_field": bool(info.get("hasPwd")),
        "password_count": int(info.get("pwdCount") or 0),
        "form_action_origin": str(info.get("formActionOrigin") or ""),
        "username_selector": str(info.get("userSel") or ""),
        "password_selector": str(info.get("pwdSel") or ""),
        "field_names": list(info.get("fieldNames") or ()),
        "form_fingerprint": fp,
        "captcha": captcha,
        "mfa_challenge": mfa,
    }


def fill_verified_login_via_vault(
    secret_handle: Any,
    binding: dict[str, Any],
    *,
    submit: bool = False,
    url_hint: str = "",
    port: int = DEFAULT_CDP_PORT,
    allow_loopback_test: bool = False,
) -> dict[str, Any]:
    """Narrow vault-only CDP login filler. NEVER accepts raw LLM strings; NEVER returns secrets.

    Re-verifies live URL origin, form fingerprint, absence of CAPTCHA/MFA, and exact binding
    immediately before sending ephemeral values to the matched form inputs.
    """
    from .credential_vault import CredentialSecretHandle, url_matches_binding

    if not isinstance(secret_handle, CredentialSecretHandle):
        return {"ok": False, "reason": "invalid_handle", "error": "Credential filling requires a CredentialSecretHandle."}
    probe = inspect_login_form(url_hint=url_hint, port=port)
    if not probe.get("ok"):
        return {"ok": False, "reason": "cdp_unavailable", "error": str(probe.get("error") or "CDP unavailable.")}
    if probe.get("captcha"):
        return {"ok": False, "needs_user": True, "reason": "captcha", "error": "CAPTCHA detected — paused cleanly."}
    if probe.get("mfa_challenge"):
        return {"ok": False, "needs_user": True, "reason": "mfa", "error": "OTP/MFA challenge detected — paused cleanly."}
    if not probe.get("has_password_field"):
        return {"ok": False, "reason": "no_password_field", "error": "No visible password field on active page."}
    live_url = str(probe.get("url") or "")
    ok_url, url_why = url_matches_binding(live_url, binding, allow_loopback_test=allow_loopback_test)
    if not ok_url:
        return {"ok": False, "reason": "domain_mismatch", "error": url_why}
    saved_fp = str(binding.get("form_fingerprint") or "")
    live_fp = str(probe.get("form_fingerprint") or "")
    if saved_fp and live_fp and saved_fp != live_fp:
        return {"ok": False, "reason": "form_changed", "error": "Login form fingerprint changed; re-authorization required."}

    targets = probe_cdp(port=port, timeout_s=0.35)
    target = _pick_target(targets or [], url_hint)
    if target is None:
        return {"ok": False, "reason": "no_tab", "error": "No matching tab found."}
    ws_url = str(target["webSocketDebuggerUrl"])
    user_sel = json.dumps(str(probe.get("username_selector") or ""))
    pwd_sel = json.dumps(str(probe.get("password_selector") or 'input[type="password"]'))
    user_val = json.dumps(secret_handle.username)
    # Ephemeral decode used strictly inside this single CDP eval payload and dropped immediately.
    pwd_ephem = secret_handle.secret_text_ephemeral()
    pwd_json = json.dumps(pwd_ephem)
    del pwd_ephem
    submit_js = "true" if submit else "false"
    js = (
        "(() => {"
        "const setVal = (el, v) => {"
        "  if (!el) return false;"
        "  el.focus();"
        "  const proto = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value');"
        "  if (proto && proto.set) { proto.set.call(el, v); } else { el.value = v; }"
        "  el.dispatchEvent(new Event('input', {bubbles: true}));"
        "  el.dispatchEvent(new Event('change', {bubbles: true}));"
        "  return true;"
        "};"
        f"const uSel = {user_sel}; const pSel = {pwd_sel};"
        "const pEl = document.querySelector(pSel);"
        "if (!pEl) return JSON.stringify({ok: false, error: 'Password input disappeared.'});"
        "let uFilled = false;"
        "if (uSel) { const uEl = document.querySelector(uSel); if (uEl) uFilled = setVal(uEl, " + user_val + "); }"
        "const pFilled = setVal(pEl, " + pwd_json + ");"
        f"let submitted = false; if ({submit_js} && pFilled) {{"
        "  const form = pEl.closest('form');"
        "  if (form && typeof form.requestSubmit === 'function') { form.requestSubmit(); submitted = true; }"
        "  else if (form) { form.submit(); submitted = true; }"
        "  else { const btn = document.querySelector('button[type=\"submit\"],input[type=\"submit\"]'); if (btn) { btn.click(); submitted = true; } }"
        "}"
        "return JSON.stringify({ok: Boolean(pFilled), username_filled: uFilled, password_filled: pFilled, submitted});"
        "})()"
    )
    ok_f, val_f, err_f = _cdp_eval(ws_url, js, timeout_s=4.0)
    # Remove local JS string holding the encoded secret immediately.
    js = ""
    pwd_json = ""
    if not ok_f:
        return {"ok": False, "reason": "cdp_eval_failed", "error": scrub_secrets(err_f)}
    try:
        out = json.loads(val_f) if isinstance(val_f, str) else {}
    except Exception:
        return {"ok": False, "reason": "invalid_response", "error": "Invalid CDP fill result."}
    return {
        "ok": bool(out.get("ok")),
        "username_filled": bool(out.get("username_filled")),
        "password_filled": bool(out.get("password_filled")),
        "submitted": bool(out.get("submitted")),
    }


def _host_matches_expected(actual_url: str, expected_host: str) -> bool:
    """Strict HTTPS host match (exact host or subdomain) to prevent lookalike URL confusion."""
    try:
        parsed = urllib.parse.urlparse(str(actual_url or ""))
        host = (parsed.hostname or "").lower().rstrip(".")
        exp = (expected_host or "").lower().rstrip(".")
    except Exception:
        return False
    if parsed.scheme != "https" or not host or not exp:
        return False
    return host == exp or host.endswith(f".{exp}")


def verify_and_send_ai_screenshot(
    expected_host: str,
    *,
    paste_fn: Any,
    killswitch: Any = None,
    port: int = DEFAULT_CDP_PORT,
    max_wait_s: float = 6.0,
) -> dict[str, Any]:
    """Verify AI tab via loopback CDP before pasting clipboard screenshot and clicking Send.

    Fail-closed at every step: never sends blindly on wrong host, login/auth wall,
    password fields, missing composer, unverified attachment upload, or KillSwitch.
    """
    import time as _time

    targets = probe_cdp(port=port)
    if targets is None:
        return {
            "ok": False,
            "stage": "cdp_unavailable",
            "pasted": False,
            "sent": False,
            "verified_upload": False,
            "error": f"CDP unavailable on {DEFAULT_CDP_HOST}:{int(port)}",
        }
    target = _pick_target(targets, expected_host)
    if target is None:
        return {
            "ok": False,
            "stage": "wrong_host",
            "pasted": False,
            "sent": False,
            "verified_upload": False,
            "error": f"No open CDP tab matching '{expected_host}'.",
        }

    ws_url = str(target["webSocketDebuggerUrl"])
    inspect_js = (
        "(() => {"
        "const url = String(location.href || '');"
        "const title = String(document.title || '');"
        "const hasPw = Boolean(document.querySelector('input[type=\"password\"]'));"
        "const bodyLow = String((document.body && document.body.innerText) || '').slice(0, 1200).toLowerCase();"
        "const titleLow = title.toLowerCase();"
        "const authWall = /(sign in|log in|login|verify you are human|captcha|two-factor|2fa|one-time password|\\botp\\b)/i.test(titleLow + ' ' + url.toLowerCase())"
        "  || (hasPw && /(password|sign in|log in)/i.test(bodyLow));"
        "const comp = document.querySelector('#prompt-textarea, textarea:not([disabled]), [contenteditable=\"true\"][role=\"textbox\"], div[contenteditable=\"true\"]');"
        "const attCount = document.querySelectorAll('img[src^=\"blob:\"], img[src^=\"data:\"], [data-testid*=\"attachment\"], [aria-label*=\"Remove\" i], [aria-label*=\"attachment\" i]').length;"
        "return JSON.stringify({url, title, has_pw: hasPw, auth_wall: authWall, composer_ok: Boolean(comp), attachments: attCount});"
        "})()"
    )
    ok_i, val_i, err_i = _cdp_eval(ws_url, inspect_js, timeout_s=3.0)
    if not ok_i:
        return {"ok": False, "stage": "cdp_unavailable", "pasted": False, "sent": False, "verified_upload": False, "error": scrub_secrets(err_i)}
    try:
        info = json.loads(val_i) if isinstance(val_i, str) else {}
    except Exception:
        return {"ok": False, "stage": "cdp_unavailable", "pasted": False, "sent": False, "verified_upload": False, "error": "Invalid CDP inspect payload."}

    if not _host_matches_expected(str(info.get("url") or ""), expected_host):
        return {"ok": False, "stage": "wrong_host", "pasted": False, "sent": False, "verified_upload": False, "error": f"Active tab host did not match '{expected_host}'."}
    if info.get("has_pw") or info.get("auth_wall"):
        return {"ok": False, "stage": "blocked_auth", "pasted": False, "sent": False, "verified_upload": False, "error": "Auth/login wall or password field detected on AI tab."}
    if not info.get("composer_ok"):
        return {"ok": False, "stage": "composer_not_found", "pasted": False, "sent": False, "verified_upload": False, "error": "AI chat composer not found."}

    if killswitch is not None and bool(getattr(killswitch, "stopped", False)):
        return {"ok": False, "stage": "cancelled", "pasted": False, "sent": False, "verified_upload": False, "error": "Stopped by KillSwitch."}

    before_att = int(info.get("attachments") or 0)
    focus_js = (
        "(() => {"
        "const comp = document.querySelector('#prompt-textarea, textarea:not([disabled]), [contenteditable=\"true\"][role=\"textbox\"], div[contenteditable=\"true\"]');"
        "if (!comp) return false;"
        "comp.focus();"
        "return document.activeElement === comp || comp.contains(document.activeElement);"
        "})()"
    )
    ok_f, focused, _ = _cdp_eval(ws_url, focus_js, timeout_s=2.0)
    if not ok_f or not focused:
        return {"ok": False, "stage": "composer_not_found", "pasted": False, "sent": False, "verified_upload": False, "error": "Could not verify focus inside AI composer."}

    pasted = bool(paste_fn())
    if not pasted:
        return {"ok": False, "stage": "paste_failed", "pasted": False, "sent": False, "verified_upload": False, "error": "Ctrl+V paste failed."}

    poll_js = (
        "(() => {"
        "const attachments = document.querySelectorAll('img[src^=\"blob:\"], img[src^=\"data:\"], [data-testid*=\"attachment\"], [aria-label*=\"Remove\" i], [aria-label*=\"attachment\" i]').length;"
        "const btn = document.querySelector('button[data-testid=\"send-button\"]:not([disabled]), button[aria-label*=\"Send\" i]:not([disabled])');"
        "return JSON.stringify({attachments, send_ready: Boolean(btn)});"
        "})()"
    )
    deadline = _time.monotonic() + max(0.1, min(15.0, float(max_wait_s)))
    ready_to_send = False
    while _time.monotonic() < deadline:
        if killswitch is not None and bool(getattr(killswitch, "stopped", False)):
            return {"ok": False, "stage": "cancelled", "pasted": True, "sent": False, "verified_upload": False, "error": "Stopped by KillSwitch."}
        ok_p, val_p, _ = _cdp_eval(ws_url, poll_js, timeout_s=2.0)
        if ok_p and isinstance(val_p, str):
            try:
                p_info = json.loads(val_p)
                if int(p_info.get("attachments") or 0) > before_att and bool(p_info.get("send_ready")):
                    ready_to_send = True
                    break
            except Exception:
                pass
        _time.sleep(0.2)

    if not ready_to_send:
        return {
            "ok": False,
            "stage": "pasted_only",
            "pasted": True,
            "sent": False,
            "verified_upload": False,
            "error": "Attachment upload or enabled Send button was not verified before timeout.",
        }

    if killswitch is not None and bool(getattr(killswitch, "stopped", False)):
        return {"ok": False, "stage": "cancelled", "pasted": True, "sent": False, "verified_upload": True, "error": "Stopped by KillSwitch."}

    click_send_js = (
        "(() => {"
        "const btn = document.querySelector('button[data-testid=\"send-button\"]:not([disabled]), button[aria-label*=\"Send\" i]:not([disabled])');"
        "if (!btn) return false;"
        "btn.click();"
        "return true;"
        "})()"
    )
    ok_s, sent_ok, err_s = _cdp_eval(ws_url, click_send_js, timeout_s=2.0)
    if not ok_s or not sent_ok:
        return {
            "ok": False,
            "stage": "pasted_only",
            "pasted": True,
            "sent": False,
            "verified_upload": True,
            "error": scrub_secrets(err_s or "Send button click failed."),
        }
    return {
        "ok": True,
        "stage": "sent",
        "url": str(info.get("url") or ""),
        "pasted": True,
        "sent": True,
        "verified_upload": True,
    }
