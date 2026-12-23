"""In-process Windows COM UI Automation backend (`CUIAutomation8` / `IUIAutomation2`).

Handles the 5 core UIA ops (`uia_find`, `uia_find_and_act`, `uia_act`, `uia_hwnd_dump`,
`uia_password_rects`) on a single dedicated MTA worker thread using `CreateCacheRequest`
+ `FindAllBuildCache` — zero `%TEMP%` `.ps1` writes and zero PowerShell subprocess spawn.

Runtime selector: `AERO_UIA_BACKEND=auto|com|ps` (default `auto`).
In `auto` mode, returning `None` signals `_PsBridge.request()` to fall back to PowerShell.
"""

from __future__ import annotations

import atexit
import ctypes
import math
import os
import queue
import re
import sys
import threading
import time
from typing import Any

SUPPORTED_OPS: frozenset[str] = frozenset(
    {"uia_find", "uia_find_and_act", "uia_act", "uia_hwnd_dump", "uia_password_rects", "uia_point_hit"}
)

_COINIT_MULTITHREADED = 0
_CLSID_CUIAutomation = "{ff48dba4-60ef-4201-aa87-54103eef594e}"
_CLSID_CUIAutomation8 = "{e22ad333-b25f-460c-83d0-0581107395c9}"

_TREESCOPE_ELEMENT = 1
_TREESCOPE_CHILDREN = 2
_TREESCOPE_DESCENDANTS = 4

_UIA_BoundingRectanglePropertyId = 30001
_UIA_ControlTypePropertyId = 30003
_UIA_NamePropertyId = 30005
_UIA_IsEnabledPropertyId = 30010
_UIA_ClassNamePropertyId = 30012
_UIA_IsPasswordPropertyId = 30019
_UIA_NativeWindowHandlePropertyId = 30020
_UIA_IsOffscreenPropertyId = 30022

_UIA_InvokePatternId = 10000
_UIA_ValuePatternId = 10002
_UIA_ExpandCollapsePatternId = 10005
_UIA_SelectionItemPatternId = 10010
_UIA_TogglePatternId = 10015
_UIA_ScrollItemPatternId = 10017

_CLEAN_RE = re.compile(r"[\r\n\t|]+")
_PUNCT_RE = re.compile(r"[^\w\s&+%-]+", re.UNICODE)
_WS_RE = re.compile(r"\s+")

_CONTROL_TYPE_NAMES: dict[int, str] = {
    50000: "Button",
    50001: "Calendar",
    50002: "CheckBox",
    50003: "ComboBox",
    50004: "Edit",
    50005: "Hyperlink",
    50006: "Image",
    50007: "ListItem",
    50008: "List",
    50009: "Menu",
    50010: "MenuBar",
    50011: "MenuItem",
    50012: "ProgressBar",
    50013: "RadioButton",
    50014: "ScrollBar",
    50015: "Slider",
    50016: "Spinner",
    50017: "StatusBar",
    50018: "Tab",
    50019: "TabItem",
    50020: "Text",
    50021: "ToolBar",
    50022: "ToolTip",
    50023: "Tree",
    50024: "TreeItem",
    50025: "Custom",
    50026: "Group",
    50027: "Thumb",
    50028: "DataGrid",
    50029: "DataItem",
    50030: "Document",
    50031: "SplitButton",
    50032: "Window",
    50033: "Pane",
    50034: "Header",
    50035: "HeaderItem",
    50036: "Table",
    50037: "TitleBar",
    50038: "Separator",
    50039: "SemanticZoom",
    50040: "AppBar",
}

_MAX_ZOMBIE_THREADS = 2
_last_warn_ts = 0.0
_warn_lock = threading.Lock()


def backend_mode() -> str:
    """Return active UIA backend selector: 'auto' (default), 'com', or 'ps'."""
    raw = (os.environ.get("AERO_UIA_BACKEND") or "auto").strip().lower()
    return raw if raw in {"auto", "com", "ps"} else "auto"


def _log_warn_rate_limited(msg: str) -> None:
    global _last_warn_ts
    now = time.monotonic()
    with _warn_lock:
        if (now - _last_warn_ts) < 30.0:
            return
        _last_warn_ts = now
    print(f"[uia_com warn] {msg}", file=sys.stderr, flush=True)


def _norm(text: str) -> str:
    s = _PUNCT_RE.sub(" ", (text or "").lower())
    return _WS_RE.sub(" ", s).strip()


def _score_candidate(q_raw: str, q_core: str, cand: str) -> float:
    """Match FfScore / screen_find.score_label_match semantics exactly."""
    c = _norm(cand)
    if not q_core or not c:
        return 0.0
    if q_raw and c == q_raw:
        return 1.0
    if c == q_core:
        return 0.94
    ratio = min(1.0, len(q_core) / max(1, len(c)))
    too_long = len(c) > max(72, len(q_core) * 6)
    for q in (q_raw, q_core):
        if not q:
            continue
        if len(q) <= 2 and c != q:
            continue
        if c.startswith(q + " ") or c.endswith(" " + q):
            if too_long and not c.startswith(q + " "):
                continue
            return 0.86 + 0.04 * ratio
        if too_long:
            continue
        if re.search(rf"\b{re.escape(q)}\b", c):
            return 0.80 + 0.04 * ratio
        if len(q) >= 4 and q in c:
            return 0.62 + 0.04 * ratio
    return 0.0


def _clean_text(text: str) -> str:
    return _CLEAN_RE.sub(" ", text or "")


def _rect_xywh(rect: Any) -> tuple[int, int, int, int] | None:
    """Normalize COM tagRECT or 4-tuple (left, top, right, bottom) to (x, y, w, h)."""
    if rect is None:
        return None
    try:
        if hasattr(rect, "left") and hasattr(rect, "right"):
            left, top, right, bottom = float(rect.left), float(rect.top), float(rect.right), float(rect.bottom)
        elif isinstance(rect, (tuple, list)) and len(rect) == 4:
            left, top, right, bottom = float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])
        else:
            return None
    except Exception:
        return None
    if not (math.isfinite(left) and math.isfinite(top) and math.isfinite(right) and math.isfinite(bottom)):
        return None
    w = right - left
    h = bottom - top
    if w <= 0 or h <= 0:
        return None
    return int(left), int(top), int(w), int(h)


def _ct_name(ct_id: Any) -> str:
    try:
        return _CONTROL_TYPE_NAMES.get(int(ct_id), "Custom")
    except Exception:
        return "Custom"


def _load_uia_module() -> Any:
    import comtypes.client  # type: ignore[import-untyped]
    import tempfile

    try:
        return comtypes.client.GetModule("UIAutomationCore.dll")
    except (PermissionError, OSError):
        # Portable/Program Files installs may have a read-only site-packages comtypes/gen directory.
        base = (os.environ.get("AERO_HOME") or "").strip() or tempfile.gettempdir()
        gen_dir = os.path.join(base, "comtypes_gen")
        os.makedirs(gen_dir, exist_ok=True)
        comtypes.client.gen_dir = gen_dir
        return comtypes.client.GetModule("UIAutomationCore.dll")


def _create_com_uia_engine() -> "_ComUiaEngine":
    import comtypes.client  # type: ignore[import-untyped]

    mod = _load_uia_module()
    has_uia2 = False
    try:
        uia = comtypes.client.CreateObject(_CLSID_CUIAutomation8, interface=mod.IUIAutomation2)
        has_uia2 = True
    except Exception:
        uia = comtypes.client.CreateObject(_CLSID_CUIAutomation, interface=mod.IUIAutomation)
    return _ComUiaEngine(uia=uia, mod=mod, has_uia2=has_uia2)


class _ComUiaEngine:
    """Pure UIA executor operating strictly on the owning MTA thread."""

    def __init__(self, *, uia: Any, mod: Any, has_uia2: bool = False) -> None:
        self.uia = uia
        self.mod = mod
        self.has_uia2 = has_uia2
        self._true_cond = uia.CreateTrueCondition()
        self._pw_cond = uia.CreatePropertyCondition(
            getattr(mod, "UIA_IsPasswordPropertyId", _UIA_IsPasswordPropertyId), True
        )
        self._dlg_cond = uia.CreatePropertyCondition(
            getattr(mod, "UIA_ClassNamePropertyId", _UIA_ClassNamePropertyId), "#32770"
        )
        # General cache request (explicitly excludes Value so password/secret text is never cached).
        self._elem_cr = uia.CreateCacheRequest()
        self._elem_cr.TreeScope = _TREESCOPE_ELEMENT
        for pid in (
            _UIA_NamePropertyId,
            _UIA_ControlTypePropertyId,
            _UIA_BoundingRectanglePropertyId,
            _UIA_IsOffscreenPropertyId,
            _UIA_IsPasswordPropertyId,
            _UIA_IsEnabledPropertyId,
        ):
            self._elem_cr.AddProperty(pid)
        # Password-only cache request: NEVER requests Name, Value, or text length.
        self._pw_cr = uia.CreateCacheRequest()
        self._pw_cr.TreeScope = _TREESCOPE_ELEMENT
        for pid in (_UIA_IsPasswordPropertyId, _UIA_IsOffscreenPropertyId, _UIA_BoundingRectanglePropertyId):
            self._pw_cr.AddProperty(pid)

    def set_timeouts_ms(self, timeout_s: float) -> None:
        if not self.has_uia2:
            return
        tx_ms = max(500, min(3000, int(timeout_s * 1000)))
        conn_ms = max(500, min(2000, tx_ms))
        try:
            self.uia.ConnectionTimeout = conn_ms
            self.uia.TransactionTimeout = tx_ms
        except Exception:
            pass

    def _get_roots(self, fg: int) -> list[Any]:
        roots: list[Any] = []
        seen: set[int] = set()
        try:
            root_el = self.uia.GetRootElement()
            dlgs = root_el.FindAll(_TREESCOPE_CHILDREN, self._dlg_cond)
            if dlgs is not None:
                for di in range(min(8, dlgs.Length)):
                    d = dlgs.GetElement(di)
                    try:
                        if d is None or bool(d.CurrentIsOffscreen):
                            continue
                        dh = int(d.CurrentNativeWindowHandle or 0)
                    except Exception:
                        continue
                    if dh > 0 and dh not in seen:
                        seen.add(dh)
                        roots.append(d)
        except Exception:
            pass
        if fg > 0 and fg not in seen:
            try:
                fg_el = self.uia.ElementFromHandle(fg)
                if fg_el is not None:
                    seen.add(fg)
                    roots.append(fg_el)
            except Exception:
                pass
        if os.name == "nt":
            try:
                tb = int(ctypes.windll.user32.FindWindowW("Shell_TrayWnd", None) or 0)
                if tb > 0 and tb not in seen:
                    tb_el = self.uia.ElementFromHandle(tb)
                    if tb_el is not None:
                        seen.add(tb)
                        roots.append(tb_el)
            except Exception:
                pass
        return roots

    def _act_element(self, el: Any, action: str, value: str) -> str:
        try:
            if el is None or bool(el.CurrentIsPassword):
                return "FAIL|blocked"
        except Exception:
            return "FAIL|blocked"
        try:
            sp_unk = el.GetCurrentPattern(_UIA_ScrollItemPatternId)
            if sp_unk is not None:
                sp = sp_unk.QueryInterface(self.mod.IUIAutomationScrollItemPattern)
                sp.ScrollIntoView()
        except Exception:
            pass
        if action == "value":
            try:
                vp_unk = el.GetCurrentPattern(_UIA_ValuePatternId)
                if vp_unk is not None:
                    vp = vp_unk.QueryInterface(self.mod.IUIAutomationValuePattern)
                    if not bool(vp.CurrentIsReadOnly):
                        try:
                            el.SetFocus()
                        except Exception:
                            pass
                        vp.SetValue(str(value or ""))
                        return "OK|ValuePattern"
            except Exception:
                pass
            return "FAIL|no_value_pattern"
        for pid, iface_name, method, label in (
            (_UIA_InvokePatternId, "IUIAutomationInvokePattern", "Invoke", "OK|InvokePattern"),
            (_UIA_TogglePatternId, "IUIAutomationTogglePattern", "Toggle", "OK|TogglePattern"),
            (_UIA_SelectionItemPatternId, "IUIAutomationSelectionItemPattern", "Select", "OK|SelectionItemPattern"),
        ):
            try:
                p_unk = el.GetCurrentPattern(pid)
                if p_unk is not None:
                    pat = p_unk.QueryInterface(getattr(self.mod, iface_name))
                    getattr(pat, method)()
                    return label
            except Exception:
                continue
        try:
            ec_unk = el.GetCurrentPattern(_UIA_ExpandCollapsePatternId)
            if ec_unk is not None:
                ec = ec_unk.QueryInterface(self.mod.IUIAutomationExpandCollapsePattern)
                if int(ec.CurrentExpandCollapseState) == 0:
                    ec.Expand()
                else:
                    ec.Collapse()
                return "OK|ExpandCollapsePattern"
        except Exception:
            pass
        return "FAIL|no_invoke_pattern"

    def execute(self, payload: dict[str, Any], *, timeout_s: float = 4.5) -> list[str]:
        self.set_timeouts_ms(timeout_s)
        op = str(payload.get("op") or "")
        if op == "uia_find":
            return self._op_uia_find(int(payload.get("fg") or 0))
        if op == "uia_find_and_act":
            return self._op_uia_find_and_act(payload)
        if op == "uia_act":
            return self._op_uia_act(payload)
        if op == "uia_hwnd_dump":
            return self._op_uia_hwnd_dump(int(payload.get("hwnd") or 0))
        if op == "uia_password_rects":
            return self._op_uia_password_rects(payload)
        if op == "uia_point_hit":
            return self._op_uia_point_hit(payload)
        raise ValueError(f"Unsupported COM UIA op: {op}")

    def _op_uia_find(self, fg: int) -> list[str]:
        out: list[str] = []
        for ri, root in enumerate(self._get_roots(fg)):
            els = root.FindAllBuildCache(_TREESCOPE_DESCENDANTS, self._true_cond, self._elem_cr)
            if els is None:
                continue
            lim = min(1200, int(els.Length))
            for i in range(lim):
                el = els.GetElement(i)
                try:
                    if bool(el.CachedIsOffscreen) or bool(el.CachedIsPassword):
                        continue
                    name = str(el.CachedName or "")
                    if not name.strip():
                        continue
                    xywh = _rect_xywh(el.CachedBoundingRectangle)
                    if xywh is None:
                        continue
                    x, y, w, h = xywh
                    if w < 4 or h < 4:
                        continue
                    cx = x + w // 2
                    cy = y + h // 2
                    ct = _ct_name(el.CachedControlType)
                    out.append(f"{ri}|{i}|{cx}|{cy}|{w}|{h}|{ct}|{_clean_text(name)}")
                except Exception:
                    continue
        return out

    def _op_uia_find_and_act(self, payload: dict[str, Any]) -> list[str]:
        fg = int(payload.get("fg") or 0)
        q_raw = _norm(str(payload.get("query_raw") or ""))
        q_core = _norm(str(payload.get("query_core") or ""))
        prefer = {str(x) for x in (payload.get("prefer_types") or ())}
        best_el: Any = None
        best_score = 0.0
        best_area = 10**18
        best_cx = 0
        best_cy = 0
        best_name = ""
        for root in self._get_roots(fg):
            els = root.FindAllBuildCache(_TREESCOPE_DESCENDANTS, self._true_cond, self._elem_cr)
            if els is None:
                continue
            lim = min(1200, int(els.Length))
            for i in range(lim):
                el = els.GetElement(i)
                try:
                    if bool(el.CachedIsOffscreen) or bool(el.CachedIsPassword):
                        continue
                    name = str(el.CachedName or "")
                    if not name.strip():
                        continue
                    xywh = _rect_xywh(el.CachedBoundingRectangle)
                    if xywh is None:
                        continue
                    x, y, w, h = xywh
                    if w < 4 or h < 4:
                        continue
                    sc = _score_candidate(q_raw, q_core, name)
                    if sc <= 0.0:
                        continue
                    ct = _ct_name(el.CachedControlType)
                    if ct in prefer:
                        sc += 0.05
                    area = max(1, w * h)
                    if sc > best_score or (sc == best_score and area < best_area):
                        best_score = sc
                        best_area = area
                        best_el = el
                        best_cx = x + w // 2
                        best_cy = y + h // 2
                        best_name = _clean_text(name).strip()
                except Exception:
                    continue
        if best_el is None:
            return ["MISS"]
        act_res = self._act_element(best_el, str(payload.get("action") or "invoke"), str(payload.get("value") or ""))
        return [f"{act_res}|{best_cx}|{best_cy}|{best_name}"]

    def _op_uia_act(self, payload: dict[str, Any]) -> list[str]:
        roots = self._get_roots(int(payload.get("fg") or 0))
        ri = int(payload.get("ri") or 0)
        idx = int(payload.get("idx") or 0)
        if not (0 <= ri < len(roots)) or roots[ri] is None:
            return ["FAIL|no_root"]
        els = roots[ri].FindAll(_TREESCOPE_DESCENDANTS, self._true_cond)
        if els is None or not (0 <= idx < int(els.Length)):
            return ["FAIL|stale_idx"]
        return [
            self._act_element(
                els.GetElement(idx),
                str(payload.get("action") or "invoke"),
                str(payload.get("value") or ""),
            )
        ]

    def _op_uia_hwnd_dump(self, hwnd: int) -> list[str]:
        if hwnd <= 0:
            return []
        root = self.uia.ElementFromHandle(hwnd)
        if root is None:
            return []
        els = root.FindAllBuildCache(_TREESCOPE_DESCENDANTS, self._true_cond, self._elem_cr)
        if els is None:
            return []
        out: list[str] = []
        lim = min(1800, int(els.Length))
        for i in range(lim):
            el = els.GetElement(i)
            try:
                if bool(el.CachedIsOffscreen) or bool(el.CachedIsPassword):
                    continue
                name = str(el.CachedName or "")
                if not name.strip():
                    continue
                xywh = _rect_xywh(el.CachedBoundingRectangle)
                if xywh is None:
                    continue
                x, y, w, h = xywh
                if w < 2 or h < 2:
                    continue
                ct = _ct_name(el.CachedControlType)
                out.append(f"{x}|{y}|{w}|{h}|{ct}|{_clean_text(name)}")
            except Exception:
                continue
        return out

    def _op_uia_point_hit(self, payload: dict[str, Any]) -> list[str]:
        """Return semantic UIA attrs at screen point (x, y) — NEVER reads Value or leaks password labels."""
        x = int(payload.get("x") or 0)
        y = int(payload.get("y") or 0)
        pt = ctypes.wintypes.POINT(x, y) if hasattr(ctypes, "wintypes") else None
        if pt is None:
            from ctypes import wintypes as _wt

            pt = _wt.POINT(x, y)
        el = self.uia.ElementFromPoint(pt)
        if el is None:
            return []
        try:
            if bool(el.CurrentIsPassword):
                return ["PW|1"]
        except Exception:
            # Fail closed if password status cannot be verified.
            return ["ERR|password_check_failed"]
        try:
            role = _ct_name(el.CurrentControlType)
        except Exception:
            role = "Custom"
        try:
            name = _clean_text(str(el.CurrentName or ""))[:80]
        except Exception:
            name = ""
        try:
            aid = _clean_text(str(el.CurrentAutomationId or ""))[:80]
        except Exception:
            aid = ""
        return [f"HIT|{role}|{name}|{aid}|0"]

    def _op_uia_password_rects(self, payload: dict[str, Any]) -> list[str]:
        max_rects = max(1, min(128, int(payload.get("max_rects") or 32)))
        req_hwnd = int(payload.get("hwnd") or 0)
        if req_hwnd > 0:
            r_el = self.uia.ElementFromHandle(req_hwnd)
            roots = [r_el] if r_el is not None else []
        else:
            roots = self._get_roots(int(payload.get("fg") or 0))
        out: list[str] = []
        for root in roots:
            if len(out) >= max_rects or root is None:
                break
            els = root.FindAllBuildCache(_TREESCOPE_DESCENDANTS, self._pw_cond, self._pw_cr)
            if els is None:
                continue
            lim = min(512, int(els.Length))
            for i in range(lim):
                if len(out) >= max_rects:
                    break
                el = els.GetElement(i)
                try:
                    if not bool(el.CachedIsPassword) or bool(el.CachedIsOffscreen):
                        continue
                    xywh = _rect_xywh(el.CachedBoundingRectangle)
                    if xywh is None:
                        continue
                    x, y, w, h = xywh
                    if w < 2 or h < 2:
                        continue
                    out.append(f"{x}|{y}|{w}|{h}")
                except Exception:
                    continue
        return out


class _ComUiaWorker:
    """Single dedicated MTA worker owning the live COM UIA apartment.

    Tracks timed-out threads weakly via live `is_alive()` checks so transient slow
    COM calls never permanently wedge the worker pool with `com_worker_limit_reached`.
    Never holds `self._lock` while waiting for a COM reply.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._req_q: queue.Queue[tuple[dict[str, Any], float, queue.Queue[tuple[list[str] | None, str]]] | None] | None = None
        self._thread: threading.Thread | None = None
        self._zombies: set[threading.Thread] = set()
        atexit.register(self.close)

    def _prune_zombies_locked(self) -> int:
        if self._zombies:
            self._zombies = {t for t in self._zombies if t.is_alive()}
        return len(self._zombies)

    @property
    def _zombie_count(self) -> int:
        with self._lock:
            return self._prune_zombies_locked()

    def _start_locked(self) -> None:
        q: queue.Queue[tuple[dict[str, Any], float, queue.Queue[tuple[list[str] | None, str]]] | None] = queue.Queue()
        self._req_q = q
        holder: dict[str, threading.Thread | None] = {"t": None}

        def _run() -> None:
            ole32 = ctypes.windll.ole32 if os.name == "nt" else None
            # Set sys.coinit_flags=0 before comtypes first import (comtypes/__init__.py calls CoInitializeEx at import).
            if ole32 is not None and "comtypes" not in sys.modules and not hasattr(sys, "coinit_flags"):
                sys.coinit_flags = _COINIT_MULTITHREADED
            if ole32 is not None and "comtypes" not in sys.modules:
                try:
                    import comtypes  # noqa: F401
                except Exception:
                    pass
            hr = ole32.CoInitializeEx(None, _COINIT_MULTITHREADED) if ole32 is not None else 0
            com_init = hr in (0, 1)  # S_OK / S_FALSE (ignore RPC_E_CHANGED_MODE if caller set STA)
            engine: _ComUiaEngine | None = None
            try:
                while True:
                    item = q.get()
                    if item is None:
                        break
                    payload, timeout_s, reply_q = item
                    try:
                        if engine is None:
                            engine = _create_com_uia_engine()
                        lines = engine.execute(payload, timeout_s=timeout_s)
                        reply_q.put((lines, ""))
                    except Exception as exc:
                        engine = None  # Recreate cleanly on next request after COM error.
                        reply_q.put((None, f"{type(exc).__name__}: {exc}"))
            finally:
                engine = None
                if com_init and ole32 is not None:
                    try:
                        ole32.CoUninitialize()
                    except Exception:
                        pass
                cur = holder["t"]
                if cur is not None:
                    with self._lock:
                        self._zombies.discard(cur)

        t = threading.Thread(target=_run, name="aero-uia-com-mta", daemon=True)
        holder["t"] = t
        self._thread = t
        t.start()

    def close(self) -> None:
        with self._lock:
            q = self._req_q
            t = self._thread
            self._req_q = None
            self._thread = None
            self._prune_zombies_locked()
        if q is not None:
            try:
                q.put(None)
            except Exception:
                pass
        if t is not None and t.is_alive():
            t.join(timeout=0.5)

    def request(
        self,
        payload: dict[str, Any],
        *,
        timeout_s: float = 4.5,
        killswitch: object = None,
    ) -> tuple[list[str] | None, str]:
        if killswitch is not None and getattr(killswitch, "stopped", False) is True:
            return [], ""
        eff_timeout = max(0.1, float(timeout_s))
        reply_q: queue.Queue[tuple[list[str] | None, str]] = queue.Queue(maxsize=1)
        with self._lock:
            if self._prune_zombies_locked() >= _MAX_ZOMBIE_THREADS:
                return None, "com_worker_limit_reached"
            if self._thread is None or not self._thread.is_alive() or self._req_q is None:
                self._start_locked()
            q = self._req_q
            cur_thread = self._thread
            assert q is not None
            q.put((payload, eff_timeout, reply_q))

        # Wait outside self._lock so concurrent callers never serialize behind a stalled COM call.
        t_end = time.monotonic() + eff_timeout
        while time.monotonic() < t_end:
            if killswitch is not None and getattr(killswitch, "stopped", False) is True:
                return [], ""
            rem = max(0.02, t_end - time.monotonic())
            slice_s = min(0.15, rem) if killswitch is not None else rem
            try:
                return reply_q.get(timeout=slice_s)
            except queue.Empty:
                if killswitch is not None and time.monotonic() < t_end:
                    continue
                break

        # Worker hung past timeout: abandon slot cleanly and track live thread until it exits.
        with self._lock:
            if cur_thread is not None and self._thread is cur_thread:
                old_q = self._req_q
                self._req_q = None
                self._thread = None
                if cur_thread.is_alive():
                    self._zombies.add(cur_thread)
                self._prune_zombies_locked()
                if old_q is not None:
                    try:
                        old_q.put(None)
                    except Exception:
                        pass
        return None, "com_timeout"


_COM_WORKER = _ComUiaWorker()


def element_at_point(
    x: int,
    y: int,
    *,
    timeout_s: float = 0.8,
    killswitch: object = None,
) -> dict[str, Any] | None:
    """Return semantic UIA attributes at (x, y) via COM only (no PS fallback, no Value/password leak)."""
    if os.name != "nt" or backend_mode() == "ps":
        return None
    if killswitch is not None and getattr(killswitch, "stopped", False) is True:
        return None
    lines = dispatch({"op": "uia_point_hit", "x": int(x), "y": int(y)}, timeout_s=timeout_s, killswitch=killswitch)
    if not lines:
        return None
    first = str(lines[0] or "")
    if first == "PW|1":
        return {"role": "Edit", "name": "", "automation_id": "", "is_password": True}
    if not first.startswith("HIT|"):
        return None
    parts = first.split("|", 4)
    if len(parts) < 4:
        return None
    return {
        "role": parts[1],
        "name": parts[2],
        "automation_id": parts[3],
        "is_password": False,
    }


def dispatch(
    payload: dict[str, Any],
    *,
    timeout_s: float = 4.5,
    killswitch: object = None,
) -> list[str] | None:
    """Dispatch a supported UIA op via in-process COM.

    Returns:
      - `list[str]` when COM handled the op (or `['ERR|...']` when `AERO_UIA_BACKEND=com` failed).
      - `None` when op is unsupported, non-Windows, `ps` mode, or `auto` mode failed (caller falls back to PS).
    """
    if os.name != "nt":
        return None
    op = str((payload or {}).get("op") or "")
    if op not in SUPPORTED_OPS:
        return None
    mode = backend_mode()
    if mode == "ps":
        return None
    if killswitch is not None and getattr(killswitch, "stopped", False) is True:
        return []
    lines, err = _COM_WORKER.request(payload, timeout_s=timeout_s, killswitch=killswitch)
    if lines is not None:
        return lines
    _log_warn_rate_limited(f"op={op} failed ({err}); mode={mode}")
    if mode == "com":
        return [f"ERR|{err or 'com_failed'}"]
    return None
