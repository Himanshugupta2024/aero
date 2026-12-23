# Plan: Direct In-Process Windows COM UIA Backend

> **Status:** Draft (awaiting approval — no production code modified)  
> **Authoritative path:** `docs/plans/direct-uia-com.md`  
> **Base commit:** `887dd4b` (`main`, clean tree)

## Outcome

Replace the warm PowerShell STA subprocess path (`%TEMP%\aero_uia_bridge_*.ps1`) for Aero's 5 core Windows UI Automation operations with a direct in-process `comtypes` `CUIAutomation8` (`IUIAutomation2`) backend using `CreateCacheRequest` / `FindAllBuildCache`, keeping PowerShell as an explicit fallback for non-migrated ops (`ocr_b64`, `ocr`, `uia_ide_*`) and error recovery.

### Triggering Problem (Evidence-Backed)
- `local_agent/screen_find.py:964-1105` (`_PsBridge`) writes `aero_uia_bridge_*.ps1` to `%TEMP%` and spawns a warm `powershell.exe -NoProfile -ExecutionPolicy Bypass -File ...` STA worker for every UIA query (`uia_find`, `uia_find_and_act`, `uia_act`, `uia_hwnd_dump`, `uia_password_rects`).
- Each query serializes base64 JSON over stdin, walks `TreeScope::Descendants` uncached in .NET (`TrueCondition`, capped at 1200/1800 nodes), and parses pipe-delimited stdout.
- A hung Electron/Chrome window kills and respawns the entire PowerShell bridge (incurring CLR cold-start penalty again).
- `comtypes 1.5.0` is already installed in `.venv` (`zero new dependencies`). Verified live on Windows 11 Build 26300 / Python 3.14.2:
  - `comtypes.client.GetModule("UIAutomationCore.dll")`: `249.5 ms` one-time per process (cached under `comtypes/gen`).
  - `CreateObject` (`CUIAutomation`): `4.8 ms`; `GetRootElement()`: `9.7 ms`.
  - `CUIAutomation8` (`{e22ad333-b25f-460c-83d0-0581107395c9}`) exposes `IUIAutomation2` (`ConnectionTimeout=2000`, `TransactionTimeout=20000`).
  - Verified IDs: `UIA_NamePropertyId=30005`, `UIA_ControlTypePropertyId=30003`, `UIA_BoundingRectanglePropertyId=30001`, `UIA_IsOffscreenPropertyId=30022`, `UIA_IsPasswordPropertyId=30019`, `UIA_IsEnabledPropertyId=30010`, `TreeScope_Descendants=4`, `UIA_InvokePatternId=10000`, `UIA_ValuePatternId=10002`, `UIA_ScrollItemPatternId=10017`, `UIA_SelectionItemPatternId=10010`, `UIA_TogglePatternId=10015`, `UIA_ExpandCollapsePatternId=10005`, `UIA_LegacyIAccessiblePatternId=10018`.

### Acceptance Criteria
1. **Zero `%TEMP%\aero_uia_bridge_*.ps1` creation** during pure UIA runs (`uia_find`, `uia_find_and_act`, `uia_act`, `uia_hwnd_dump`, `uia_password_rects`) when `AERO_UIA_BACKEND=auto` (default) or `com`.
2. **Exact wire-format parity** with `_PsBridge` pipe-delimited outputs (`ri|i|cx|cy|w|h|ct|cleanName`, `OK|<Pattern>|cx|cy|name` / `MISS`, `x|y|w|h|ct|cleanName`, `x|y|w|h` for passwords, `ERR|...` on failure).
3. **Zero regressions** in existing tests that mock `_PS_BRIDGE.request(...)` or inspect `_PS_WARM_PREAMBLE` (`test_stabilization_audit.py:411-473`, `test_v030_features.py:99`, `test_router.py:1411,3084`, `test_desktop_voice_hardening_w1.py`).
4. **Password safety invariant:** `uia_password_rects` **never** reads `Name`, `Value`, or text length on `IsPassword=True` elements, and `uia_password_rects_checked()` cleanly distinguishes COM error from genuinely zero password fields (addresses `BACKLOG.md:13`).
5. **Bounded hang protection:** COM worker runs on a single dedicated MTA thread (`CoInitializeEx(COINIT_MULTITHREADED)`), sets `IUIAutomation2.ConnectionTimeout` / `TransactionTimeout` per request (capped e.g. `500..3000 ms`), and honors `killswitch.stopped`.
6. **Measured before/after hardware latency** on a disposable `tkinter` window (PowerShell warm vs COM cached `FindAllBuildCache`, p50/p95 across 30 calls, zero real-desktop capture).

---

## Approach (Smallest Vertical Slice)

### 1. New module: `local_agent/uia_com.py` (~260 lines, zero new deps)
- Dedicated lazy single MTA worker thread (`_ComUiaWorker`) owning one `CUIAutomation8` (`IUIAutomation2`, fallback `CUIAutomation` if `IUIAutomation2` unavailable) and one `CacheRequest` caching:
  - `Name`, `ControlType`, `BoundingRectangle`, `IsOffscreen`, `IsPassword`, `IsEnabled` (with `TreeScope_Element` — avoids extra cross-process RPCs per node).
- Maps `ControlType` integer IDs (`50000..50041`) to exact .NET `ProgrammaticName` suffixes (`Button`, `Edit`, `MenuItem`, `TabItem`, `Hyperlink`, `CheckBox`, `RadioButton`, `SplitButton`, `ListItem`, etc.).
- Replicates `_PS_WARM_PREAMBLE` helpers with exact parity:
  - `_get_roots(fg)`: visible `#32770` modal dialogs first (cap 8), then `fg` HWND, then `Shell_TrayWnd`, deduplicated by `NativeWindowHandle`.
  - `_score_label(q_raw, q_core, cand)` / `_norm(s)`: **reuse `local_agent.screen_find._norm` & scoring helper** instead of duplicating scoring logic.
  - `_act(el, action, value)`: blocks `IsPassword`, calls `ScrollItemPattern.ScrollIntoView()` best-effort, then `ValuePattern` (`action=="value"`, non-readonly) or `Invoke` -> `Toggle` -> `SelectionItem` -> `ExpandCollapse`.
- Implements the 5 migrated ops emitting identical pipe-delimited lines:
  - `uia_find` (cap 1200/root, skip offscreen/password/blank/tiny `<4px`/inf/NaN).
  - `uia_find_and_act` (single-pass best-match + `prefer_types` `+0.05` tiebreak + area tiebreak + invoke).
  - `uia_act` (re-enumerate `ri` root, act on `idx`, return `FAIL|stale_idx` or `FAIL|no_root`).
  - `uia_hwnd_dump` (cap 1800, skip `<2px`).
  - `uia_password_rects` (`IsPasswordProperty=True` condition only, cap `min(128, max_rects)`, **never** fetches `Name`/`Value`).
- Backend selector via `AERO_UIA_BACKEND`:
  - `auto` (default on Windows): try COM UIA for the 5 ops; on `COMError` / timeout / import error, return `None` (caller falls back to `_PsBridge` PowerShell worker once and logs rate-limited diagnostic).
  - `com`: COM UIA only (no silent PS spawn; useful for strict zero-temp-file verification & benchmarks).
  - `ps`: force legacy PowerShell STA bridge (instant rollback lever).
- Safe `atexit` shutdown joining the MTA worker cleanly via sentinel queue item + `CoUninitialize()`.

### 2. Minimal hook in `local_agent/screen_find.py` (~35 lines changed)
- Inside `_PsBridge.request(payload, timeout_s=4.5, killswitch=None)` **before** `self._lock` / `self._start_locked()`:
  - Check `op in {"uia_find", "uia_find_and_act", "uia_act", "uia_hwnd_dump", "uia_password_rects"}` and `os.name == "nt"` and backend != `"ps"`.
  - Call `uia_com.dispatch(payload, timeout_s=timeout_s, killswitch=killswitch)`; if it returns a `list[str]`, return immediately (zero PowerShell spawned, zero temp `.ps1` created).
  - If `uia_com.dispatch` returns `None` and backend == `"auto"`, fall through cleanly to the existing PowerShell path (so fallback stays automatic).
- Add `uia_password_rects_checked(hwnd=0, *, timeout_s=1.5, max_rects=32) -> tuple[list[dict[str, int]], bool, str]` alongside `uia_password_rects(...)` (which delegates to it and keeps returning `list[dict[str, int]]` for existing callers/tests).
- Keep `_PS_WARM_PREAMBLE` untouched so `test_stabilization_audit.py:416` and `test_router.py:3084` remain green.

### 3. New focused tests: `local_agent/test_uia_com.py`
- Mocked unit tests: wire-format parity for all 5 ops, `IsPassword` never reading `Name`/`Value`, `uia_find_and_act` score + `prefer_types` + area tiebreak, `AERO_UIA_BACKEND=com|ps|auto` fallback behavior, `killswitch.stopped` early abort, `uia_password_rects_checked()` distinguishing COM error vs genuine empty list, and `_PsBridge.request` never calling `_start_locked()` when COM handles the op.
- Opt-in live disposable-window test (`@unittest.skipUnless(os.name == "nt" and os.environ.get("AERO_LIVE_UIA_TEST") == "1", ...)`): launches a throwaway `tkinter` window with a Button + Entry (`show="*"`), verifies COM `uia_hwnd_dump` finds the button, `uia_password_rects` finds the masked entry without leaking text, and confirms zero `aero_uia_bridge_*.ps1` files were created.

### 4. Benchmark script: `scripts/bench_uia_latency.py`
- Measures `AERO_UIA_BACKEND=ps` (warm) vs `AERO_UIA_BACKEND=com` (warm) across 30 calls of `uia_hwnd_dump` + `uia_password_rects` on a disposable `tkinter` window (zero real-desktop capture). Reports `p50_ms`, `p95_ms`, `cold_ms`, and `ps_spawned`.

---

## Decisions & Assumptions

| Question | Choice | Evidence / Reason | What Would Flip It |
|---|---|---|---|
| Hook point | Inside `_PsBridge.request()` | 5 existing test files mock `_PS_BRIDGE.request` directly; 0 caller rewrites needed. | Removing PowerShell completely in a later release. |
| COM apartment | Dedicated single MTA thread (`COINIT_MULTITHREADED`) | Microsoft UIA guidance: STA risks self-deadlock on own overlay/tkinter windows. | Observed COM provider incompatibility with an app requiring STA. |
| `IUIAutomation` CLSID | `CUIAutomation8` (`IUIAutomation2`), fallback `CUIAutomation` | Verified live: `CUIAutomation` rejects `IUIAutomation2`, `CUIAutomation8` gives `ConnectionTimeout`/`TransactionTimeout`. | Windows builds older than Win8 (unsupported by Aero). |
| DPI awareness | Do NOT call `SetProcessDpiAwarenessContext` unconditionally on import; check `GetThreadDpiAwarenessContext` or document caller responsibility | `aero_core._win32.py:41-42` already warns about mixed-mode `RuntimeError` if another host/lib initialized DPI mode != 2. | Measured logical-vs-physical coordinate mismatch on 125% DPI in live `tkinter` test. |
| `uia_password_rects` error semantics | Keep existing `uia_password_rects()` returning `list`, add `uia_password_rects_checked()` returning `(rects, ok, err)` | Preserves `test_stabilization_audit.py:463` while unblocking fail-closed callers like `live_capture.py`. | Explicit user approval to change `uia_password_rects` signature. |
| `comtypes/gen` write location | Allow default `comtypes.client.gen_dir` (`.venv/Lib/site-packages/comtypes/gen`) | Verified writable on dev venv; **assumption:** portable zip bundle needs read-only handling (`comtypes.client.gen_dir = None` or pre-bundled module) — verify in Phase 8. | Portable zip fails on read-only install directory (e.g., `Program Files`). |

---

## Boundaries (Explicitly Out of Scope)

- `ocr_b64` / `ocr` (WinRT `OcrEngine`) — stays on `_PsBridge` for now (already in-memory PNG, no `%TEMP%` image leak).
- `uia_ide_chat_probe`, `uia_ide_write_input`, `uia_ide_click_send`, `uia_ide_invoke_copy` (~450 lines of Antigravity-specific heuristics) — deferred to Slice 2 after Slice 1 latency & reliability are proven on hardware.
- Changing `live_capture.py` to switch to `uia_password_rects_checked()` — can follow immediately as a tiny follow-up once Slice 1 lands (or included if requested).
- Deleting `_PsBridge` or PowerShell fallback.

---

## Verification Plan

1. **Unit & contract tests (offline, isolated `AERO_HOME`):**
   - `python -m unittest local_agent.test_uia_com local_agent.test_stabilization_audit local_agent.test_desktop_voice_hardening_w1 local_agent.test_v030_features local_agent.test_router -v` -> expect 0 failures; existing `_PS_BRIDGE` mocks untouched and green.
2. **Live disposable-window check (Win11 125% DPI, `AERO_LIVE_UIA_TEST=1`):**
   - Verify COM `uia_hwnd_dump` returns physical coords matching `GetWindowRect` on a 125%-DPI `tkinter` window, `uia_password_rects` returns masked entry rect with zero text access, and zero `aero_uia_bridge_*.ps1` files appear in `%TEMP%`.
3. **Before/after latency benchmark:**
   - `python scripts/bench_uia_latency.py` -> compare `ps` warm vs `com` warm `p50_ms`/`p95_ms`/`cold_ms` and confirm speedup with observed output before claiming any improvement.
4. **Hygiene:**
   - `git diff --check` and `scripts/pre_commit_secret_scan.py` exit `0`.
5. **Failure behavior to verify:**
   - When `comtypes` raises `COMError` in `auto` mode -> falls back to `_PsBridge` seamlessly (returns valid result).
   - When `comtypes` raises `COMError` in `com` mode -> returns `ERR|...` cleanly (no hang, no silent empty list for `uia_password_rects_checked`).
   - When `killswitch.stopped` is `True` -> returns `[]` immediately without creating COM objects or spawning PowerShell.

---

## Docs to Update in Same PR
- `docs/AEROBENCH.md`: record measured `ps` vs `com` warm UIA `p50`/`p95` baseline once run.
- `BACKLOG.md`: update line 13 (`uia_password_rects()` error vs empty ambiguity) to reference `uia_password_rects_checked()`.

---

## Recovery / Rollback
- Purely additive module (`local_agent/uia_com.py`) + ~35-line hook in `local_agent/screen_find.py`.
- Zero schema/config/DB migrations; instant runtime rollback via `AERO_UIA_BACKEND=ps` (no code revert needed) or reverting the single commit.
