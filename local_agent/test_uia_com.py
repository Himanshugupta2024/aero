"""Unit and opt-in live disposable-window tests for in-process COM UIA (`local_agent.uia_com`)."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from local_agent import screen_find, uia_com


class _FakeRect:
    def __init__(self, left: int, top: int, right: int, bottom: int) -> None:
        self.left = left
        self.top = top
        self.right = right
        self.bottom = bottom


class _FakeCacheRequest:
    def __init__(self) -> None:
        self.TreeScope = 0
        self.props: list[int] = []

    def AddProperty(self, pid: int) -> None:
        self.props.append(pid)


class _FakeElement:
    def __init__(
        self,
        *,
        name: str = "",
        ct: int = 50000,
        rect: tuple[int, int, int, int] = (10, 20, 110, 50),
        offscreen: bool = False,
        password: bool = False,
        enabled: bool = True,
        invoke_ok: bool = True,
    ) -> None:
        self._name = name
        self.CachedControlType = ct
        self.CachedBoundingRectangle = _FakeRect(*rect)
        self.CachedIsOffscreen = offscreen
        self.CachedIsPassword = password
        self.CachedIsEnabled = enabled
        self.CurrentIsPassword = password
        self.CurrentIsOffscreen = offscreen
        self.CurrentNativeWindowHandle = 100
        self._invoke_ok = invoke_ok
        self.name_read = False
        self.invoked = 0

    @property
    def CachedName(self) -> str:
        if self.CachedIsPassword:
            raise AssertionError("MUST NEVER read CachedName on IsPassword element!")
        self.name_read = True
        return self._name

    def GetCurrentPattern(self, pid: int):
        if pid == uia_com._UIA_InvokePatternId and self._invoke_ok:
            return self
        return None

    def QueryInterface(self, _iface):
        return self

    def Invoke(self) -> None:
        self.invoked += 1


class _FakeArray:
    def __init__(self, items: list[_FakeElement]) -> None:
        self._items = items

    @property
    def Length(self) -> int:
        return len(self._items)

    def GetElement(self, idx: int) -> _FakeElement:
        return self._items[idx]


class _FakeRoot(_FakeElement):
    def __init__(self, items: list[_FakeElement]) -> None:
        super().__init__(name="Root", ct=50032, rect=(0, 0, 800, 600))
        self._items = items

    def FindAllBuildCache(self, _scope: int, _cond: object, cr: _FakeCacheRequest) -> _FakeArray:
        if cr.props == [
            uia_com._UIA_IsPasswordPropertyId,
            uia_com._UIA_IsOffscreenPropertyId,
            uia_com._UIA_BoundingRectanglePropertyId,
        ]:
            return _FakeArray([x for x in self._items if x.CachedIsPassword])
        return _FakeArray(self._items)

    def FindAll(self, _scope: int, _cond: object) -> _FakeArray:
        return _FakeArray(self._items)


class _FakeUia:
    def __init__(self, root: _FakeRoot) -> None:
        self._root = root
        self.ConnectionTimeout = 0
        self.TransactionTimeout = 0

    def CreateTrueCondition(self):
        return ("true",)

    def CreatePropertyCondition(self, pid: int, val: object):
        return (pid, val)

    def CreateCacheRequest(self):
        return _FakeCacheRequest()

    def GetRootElement(self):
        return SimpleNamespace(FindAll=lambda _s, _c: _FakeArray([]))

    def ElementFromHandle(self, hwnd: int):
        return self._root if hwnd > 0 else None


_FAKE_MOD = SimpleNamespace(
    IUIAutomationInvokePattern=object,
    IUIAutomationTogglePattern=object,
    IUIAutomationSelectionItemPattern=object,
    IUIAutomationExpandCollapsePattern=object,
    IUIAutomationScrollItemPattern=object,
    IUIAutomationValuePattern=object,
    UIA_IsPasswordPropertyId=uia_com._UIA_IsPasswordPropertyId,
    UIA_ClassNamePropertyId=uia_com._UIA_ClassNamePropertyId,
)


class TestUiaComUnit(unittest.TestCase):
    def _make_engine(self) -> tuple[uia_com._ComUiaEngine, list[_FakeElement]]:
        save_small = _FakeElement(name="Save", ct=50000, rect=(100, 100, 160, 130))
        save_big = _FakeElement(name="Save", ct=50033, rect=(0, 0, 500, 400))
        pw = _FakeElement(name="should_never_read", ct=50004, rect=(20, 40, 220, 70), password=True)
        off = _FakeElement(name="Hidden", ct=50000, rect=(10, 10, 60, 30), offscreen=True)
        tiny = _FakeElement(name="Tiny", ct=50000, rect=(10, 10, 12, 12))
        items = [save_big, save_small, pw, off, tiny]
        eng = uia_com._ComUiaEngine(uia=_FakeUia(_FakeRoot(items)), mod=_FAKE_MOD, has_uia2=True)
        return eng, items

    def test_wire_format_and_password_isolation_all_5_ops(self) -> None:
        eng, items = self._make_engine()
        save_small = items[1]
        pw = items[2]

        # Password cache request must NEVER include Name or Value.
        self.assertNotIn(uia_com._UIA_NamePropertyId, eng._pw_cr.props)
        self.assertNotIn(uia_com._UIA_ValuePatternId, eng._pw_cr.props)

        # uia_find skips offscreen, password, and tiny elements.
        with mock.patch("ctypes.windll.user32.FindWindowW", return_value=0):
            found = eng.execute({"op": "uia_find", "fg": 42})
        self.assertEqual(
            found,
            [
                "0|0|250|200|500|400|Pane|Save",
                "0|1|130|115|60|30|Button|Save",
            ],
        )

        # uia_find_and_act prefers Button (+0.05) and smaller area tiebreak.
        with mock.patch("ctypes.windll.user32.FindWindowW", return_value=0):
            act = eng.execute(
                {
                    "op": "uia_find_and_act",
                    "fg": 42,
                    "query_raw": "save",
                    "query_core": "save",
                    "prefer_types": ["Button"],
                    "action": "invoke",
                    "value": "",
                }
            )
        self.assertEqual(act, ["OK|InvokePattern|130|115|Save"])
        self.assertEqual(save_small.invoked, 1)

        # uia_act hits index cleanly and rejects stale index.
        with mock.patch("ctypes.windll.user32.FindWindowW", return_value=0):
            self.assertEqual(eng.execute({"op": "uia_act", "fg": 42, "ri": 0, "idx": 1, "action": "invoke"}), ["OK|InvokePattern"])
            self.assertEqual(eng.execute({"op": "uia_act", "fg": 42, "ri": 0, "idx": 99, "action": "invoke"}), ["FAIL|stale_idx"])

        # uia_hwnd_dump matches x|y|w|h|ct|name (keeps >=2px elements, skips offscreen/password).
        dump = eng.execute({"op": "uia_hwnd_dump", "hwnd": 42})
        self.assertEqual(
            dump,
            ["0|0|500|400|Pane|Save", "100|100|60|30|Button|Save", "10|10|2|2|Button|Tiny"],
        )

        # uia_password_rects emits only x|y|w|h and never reads CachedName.
        pw_lines = eng.execute({"op": "uia_password_rects", "hwnd": 42, "max_rects": 10})
        self.assertEqual(pw_lines, ["20|40|200|30"])
        self.assertFalse(pw.name_read)

    def test_backend_modes_fallback_and_killswitch(self) -> None:
        ks = SimpleNamespace(stopped=True)
        self.assertEqual(uia_com.dispatch({"op": "uia_find", "fg": 1}, killswitch=ks), [])

        with mock.patch.dict(os.environ, {"AERO_UIA_BACKEND": "ps"}):
            self.assertIsNone(uia_com.dispatch({"op": "uia_find", "fg": 1}))

        with mock.patch.dict(os.environ, {"AERO_UIA_BACKEND": "auto"}), mock.patch.object(
            uia_com._COM_WORKER, "request", return_value=(None, "COMError: boom")
        ):
            self.assertIsNone(uia_com.dispatch({"op": "uia_find", "fg": 1}))

        with mock.patch.dict(os.environ, {"AERO_UIA_BACKEND": "com"}), mock.patch.object(
            uia_com._COM_WORKER, "request", return_value=(None, "COMError: boom")
        ):
            self.assertEqual(uia_com.dispatch({"op": "uia_find", "fg": 1}), ["ERR|COMError: boom"])

        # Non-migrated ops always return None so PowerShell handles them.
        with mock.patch.dict(os.environ, {"AERO_UIA_BACKEND": "com"}):
            self.assertIsNone(uia_com.dispatch({"op": "ocr_b64", "png_b64": "AA=="}))

    def test_ps_bridge_skips_powershell_when_com_handles_op(self) -> None:
        bridge = screen_find._PsBridge()
        with (
            mock.patch.object(uia_com, "dispatch", return_value=["0|0|10|10|20|20|Button|OK"]),
            mock.patch.object(bridge, "_start_locked", side_effect=AssertionError("PowerShell must not start!")),
        ):
            res = bridge.request({"op": "uia_find", "fg": 1})
        self.assertEqual(res, ["0|0|10|10|20|20|Button|OK"])

    def test_password_rects_checked_distinguishes_error_from_empty(self) -> None:
        with mock.patch.object(screen_find._PS_BRIDGE, "request", return_value=["ERR|com_failed"]):
            rects, ok, err = screen_find.uia_password_rects_checked(hwnd=42)
        self.assertEqual(rects, [])
        self.assertFalse(ok)
        self.assertEqual(err, "com_failed")

        with mock.patch.object(screen_find._PS_BRIDGE, "request", return_value=[]):
            rects2, ok2, err2 = screen_find.uia_password_rects_checked(hwnd=42)
        self.assertEqual((rects2, ok2, err2), ([], True, ""))


@unittest.skipUnless(os.name == "nt" and os.environ.get("AERO_LIVE_UIA_TEST") == "1", "Set AERO_LIVE_UIA_TEST=1 on Windows")
class TestUiaComLiveDisposableWindow(unittest.TestCase):
    def test_live_com_uia_finds_button_and_password_without_ps_tempfile(self) -> None:
        import subprocess

        temp_dir = Path(tempfile.gettempdir())
        before_ps = set(temp_dir.glob("aero_uia_bridge_*.ps1"))

        ps_helper = (
            "Add-Type -AssemblyName System.Windows.Forms; "
            "$f = New-Object System.Windows.Forms.Form; "
            "$f.Text = 'Aero COM UIA Disposable Test'; $f.Width = 360; $f.Height = 180; $f.StartPosition = 'Manual'; $f.Left = 120; $f.Top = 120; "
            "$b = New-Object System.Windows.Forms.Button; $b.Text = 'AeroComTestBtn'; $b.Left = 20; $b.Top = 20; $b.Width = 140; "
            "$t = New-Object System.Windows.Forms.TextBox; $t.UseSystemPasswordChar = $true; $t.Text = 'DummyMaskedVal!'; $t.Left = 20; $t.Top = 60; $t.Width = 200; "
            "$f.Controls.Add($b); $f.Controls.Add($t); "
            "$f.add_Shown({ [Console]::Out.WriteLine($f.Handle.ToInt64()); [Console]::Out.Flush() }); "
            "[System.Windows.Forms.Application]::Run($f)"
        )
        proc = subprocess.Popen(
            ["powershell", "-NoProfile", "-STA", "-Command", ps_helper],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            assert proc.stdout is not None
            hwnd = int(proc.stdout.readline().strip())
            with mock.patch.dict(os.environ, {"AERO_UIA_BACKEND": "com"}):
                lines = screen_find._PS_BRIDGE.request({"op": "uia_hwnd_dump", "hwnd": hwnd}, timeout_s=5.0)
                pw_rects, pw_ok, pw_err = screen_find.uia_password_rects_checked(hwnd=hwnd, timeout_s=5.0)
            self.assertTrue(any("AeroComTestBtn" in ln for ln in lines), f"Button missing in dump: {lines}")
            self.assertTrue(all("DummyMaskedVal!" not in ln for ln in lines), "Masked value must never appear!")
            self.assertTrue(pw_ok, pw_err)
            self.assertGreaterEqual(len(pw_rects), 1, f"Expected masked entry rect, got {pw_rects}")
            after_ps = set(temp_dir.glob("aero_uia_bridge_*.ps1"))
            self.assertEqual(after_ps - before_ps, set(), "COM UIA must not create aero_uia_bridge_*.ps1 files!")
        finally:
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except Exception:
                    pass
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except Exception:
                proc.kill()


if __name__ == "__main__":
    unittest.main()
