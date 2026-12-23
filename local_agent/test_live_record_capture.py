"""Tests for opt-in live semantic UIA demo capture (`aero record capture`)."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from aero_core.act.interrupt import UserInputMonitor
from aero_core.safety.killswitch import KillSwitch
from local_agent import cli, uia_com, workflow_recorder


class TestLiveRecordCapture(unittest.TestCase):
    def test_uia_point_hit_blocks_password_without_reading_name_or_value(self) -> None:
        class _PwEl:
            CurrentIsPassword = True

            @property
            def CurrentName(self):
                raise AssertionError("Must never read Name on IsPassword element!")

            @property
            def CurrentAutomationId(self):
                raise AssertionError("Must never read AutomationId on IsPassword element!")

            @property
            def CurrentValue(self):
                raise AssertionError("Must never read Value!")

        class _BtnEl:
            CurrentIsPassword = False
            CurrentControlType = 50000
            CurrentName = "Export CSV"
            CurrentAutomationId = "btn_export"

        class _FakeUia:
            def __init__(self, el):
                self._el = el

            def ElementFromPoint(self, _pt):
                return self._el

        eng = object.__new__(uia_com._ComUiaEngine)
        eng.uia = _FakeUia(_PwEl())
        self.assertEqual(eng._op_uia_point_hit({"x": 100, "y": 200}), ["PW|1"])

        eng.uia = _FakeUia(_BtnEl())
        self.assertEqual(eng._op_uia_point_hit({"x": 100, "y": 200}), ["HIT|Button|Export CSV|btn_export|0"])

        with mock.patch("local_agent.uia_com.dispatch", return_value=["PW|1"]):
            self.assertEqual(uia_com.element_at_point(10, 20), {"role": "Edit", "name": "", "automation_id": "", "is_password": True})
        with mock.patch("local_agent.uia_com.dispatch", return_value=None):
            self.assertIsNone(uia_com.element_at_point(10, 20))

    def test_capture_live_demo_off_thread_drops_coords_blocks_sensitive_and_stops_on_killswitch(self) -> None:
        ks = KillSwitch()
        rec = workflow_recorder.WorkflowRecorder()
        seen_cb_threads: list[int] = []
        hit_threads: list[int] = []
        click_holder: dict[str, object] = {}

        class _FakeMonitor:
            error = None

            def __init__(self, on_click):
                self._on_click = on_click
                self._stop = threading.Event()
                self._t: threading.Thread | None = None

            def start(self):
                def _emit():
                    seen_cb_threads.append(threading.get_ident())
                    self._on_click(111, 222, "left", time.monotonic())  # Password field -> blocked
                    self._on_click(333, 444, "left", time.monotonic())  # Sensitive window -> blocked
                    self._on_click(555, 666, "left", time.monotonic())  # Valid button -> recorded
                    self._on_click(777, 888, "left", time.monotonic())  # Unreadable -> skipped
                    time.sleep(0.1)
                    ks.trigger("Esc x2")

                self._t = threading.Thread(target=_emit, daemon=True)
                self._t.start()

            def stop(self):
                self._stop.set()
                if self._t is not None:
                    self._t.join(timeout=1.0)

        responses = iter([
            {"role": "Edit", "name": "Password", "automation_id": "pw_box", "is_password": True},
            {"role": "Button", "name": "Copy", "automation_id": "btn_cp", "is_password": False},
            {"role": "Button", "name": "Save Report", "automation_id": "btn_save", "is_password": False},
            None,
        ])
        windows = iter([
            ("Login", "chrome.exe"),
            ("KeePassXC Vault", "keepassxc.exe"),
            ("Reports", "app.exe"),
        ])

        def _hit(x: int, y: int):
            hit_threads.append(threading.get_ident())
            click_holder["last"] = (x, y)
            return next(responses, None)

        ks2 = KillSwitch()
        rec2 = workflow_recorder.WorkflowRecorder()
        seen_cb_threads.clear()
        hit_threads.clear()
        responses2 = iter([
            {"role": "Edit", "name": "Password", "automation_id": "pw_box", "is_password": True},
            {"role": "Button", "name": "Copy", "automation_id": "btn_cp", "is_password": False},
            {"role": "Button", "name": "Save Report", "automation_id": "btn_save", "is_password": False},
            None,
        ])
        windows2 = iter([
            ("Login", "chrome.exe"),
            ("KeePassXC Vault", "keepassxc.exe"),
            ("Reports", "app.exe"),
        ])

        class _FakeMonitor2:
            error = None

            def __init__(self, on_click):
                self._on_click = on_click
                self._t: threading.Thread | None = None

            def start(self):
                def _emit():
                    seen_cb_threads.append(threading.get_ident())
                    self._on_click(111, 222, "left", time.monotonic())  # Password field -> blocked
                    self._on_click(333, 444, "left", time.monotonic())  # Sensitive window -> blocked
                    self._on_click(555, 666, "left", time.monotonic())  # Valid button -> recorded
                    self._on_click(777, 888, "left", time.monotonic())  # Unreadable -> skipped
                    time.sleep(0.1)
                    ks2.trigger("Esc x2")

                self._t = threading.Thread(target=_emit, daemon=True)
                self._t.start()

            def stop(self):
                if self._t is not None:
                    self._t.join(timeout=1.0)

        # Verify default monitor construction passes on_mouse_click cleanly.
        m_real = UserInputMonitor(ks2, on_mouse_click=lambda *_a: None)
        self.assertIsNotNone(m_real.on_mouse_click)

        def _capture_init(_ks, on_mouse_click=None, **_kw):
            return _FakeMonitor2(on_mouse_click)

        with mock.patch("aero_core.act.interrupt.UserInputMonitor", side_effect=_capture_init):
            res2 = workflow_recorder.capture_live_demo(
                rec2,
                max_seconds=2.0,
                max_steps=5,
                killswitch=ks2,
                hit_test_fn=lambda x, y: (hit_threads.append(threading.get_ident()), next(responses2, None))[1],
                window_info_fn=lambda: next(windows2, ("Reports", "app.exe")),
            )
        self.assertTrue(res2["ok"])
        self.assertEqual(res2["reason"], "cancelled")
        self.assertEqual(res2["recorded"], 1)
        self.assertEqual(res2["blocked"], 2)
        self.assertEqual(res2["skipped_unreadable"], 1)
        # Hit-test ran strictly on the worker thread, NEVER inside the input hook callback thread.
        self.assertTrue(seen_cb_threads and hit_threads)
        self.assertNotIn(seen_cb_threads[0], hit_threads)
        sess_raw = json.dumps(rec2.to_session_dict())
        for coord in ("111", "222", "333", "444", "555", "666", "777", "888"):
            self.assertNotIn(coord, sess_raw)
        self.assertIn("Save Report", sess_raw)

    def test_cli_record_capture_persists_session_without_auto_saving_playbook(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sess_p = Path(td) / "recording_session.json"
            fake_res = {"ok": True, "reason": "stopped", "recorded": 1, "blocked": 0, "skipped_unreadable": 0, "elapsed_s": 0.2}

            def _fake_cap(rec, **_kw):
                rec.start()
                rec.record_semantic_uia_element(role="Button", name="Export", automation_id="btn_exp")
                rec.stop()
                return fake_res

            with (
                mock.patch("local_agent.workflow_recorder.default_recording_session_path", return_value=sess_p),
                mock.patch("local_agent.workflow_recorder.capture_live_demo", side_effect=_fake_cap),
            ):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = cli.main(["--json", "record", "capture", "--seconds", "1"])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["status"], "captured")
            self.assertTrue(sess_p.is_file())
            self.assertIn("btn_exp", sess_p.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
