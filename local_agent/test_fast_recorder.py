"""Mocked tests for optional local ffmpeg FastScreenRecorder."""

from __future__ import annotations

import io
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from local_agent import fast_recorder


class _FakeRecProc:
    def __init__(self, out_path: Path) -> None:
        self.stdin = io.BytesIO()
        self._out_path = out_path
        self._rc: int | None = None

    def poll(self) -> int | None:
        return self._rc

    def wait(self, timeout: float | None = None) -> int:
        self._out_path.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 64)
        self._rc = 0
        return 0

    def terminate(self) -> None:
        self._rc = 0

    def kill(self) -> None:
        self._rc = -9


class TestFastRecorder(unittest.TestCase):
    def test_encoder_selection_order(self) -> None:
        self.assertEqual(
            fast_recorder.select_best_encoder("ffmpeg", run_fn=lambda *a, **kw: SimpleNamespace(stdout="V..... h264_nvenc\nV..... h264_qsv\n", stderr="")),
            "h264_qsv",
        )
        self.assertEqual(
            fast_recorder.select_best_encoder("ffmpeg", run_fn=lambda *a, **kw: SimpleNamespace(stdout="V..... h264_nvenc\n", stderr="")),
            "h264_nvenc",
        )
        self.assertEqual(
            fast_recorder.select_best_encoder("ffmpeg", run_fn=lambda *a, **kw: SimpleNamespace(stdout="V..... libx264\n", stderr="")),
            "libx264",
        )

    def test_guards_missing_ffmpeg_confirm_and_sensitive_window(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rec_no_ff = fast_recorder.FastScreenRecorder(out_dir=root, ffmpeg_bin="")
            self.assertEqual(rec_no_ff.start(confirmed=True)["reason"], "ffmpeg_missing")

            rec = fast_recorder.FastScreenRecorder(
                out_dir=root,
                ffmpeg_bin="ffmpeg",
                sensitive_check_fn=lambda: (True, "sensitive_visible_window"),
            )
            with mock.patch("local_agent.fast_recorder.is_protected_path", return_value=(False, "")):
                self.assertEqual(rec.start(confirmed=False)["reason"], "confirm_required")
                blk = rec.start(confirmed=True)
                self.assertFalse(blk["ok"])
                self.assertTrue(blk["blocked"])

    def test_start_mid_recording_sensitive_stop_and_mp4_verify(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sens_state = {"hit": False}
            created: list[_FakeRecProc] = []

            def fake_popen(cmd, **_kw):
                p = _FakeRecProc(Path(cmd[-1]))
                created.append(p)
                return p

            rec = fast_recorder.FastScreenRecorder(
                out_dir=root,
                ffmpeg_bin="ffmpeg",
                sensitive_check_fn=lambda: (sens_state["hit"], "sensitive_window" if sens_state["hit"] else ""),
                popen_fn=fake_popen,
                encoder_probe_fn=lambda _b: "h264_qsv",
            )
            with mock.patch("local_agent.fast_recorder.is_protected_path", return_value=(False, "")):
                st = rec.start(confirmed=True, fps=15, max_duration_s=30.0)
                self.assertTrue(st["ok"], st)
                self.assertEqual(st["encoder"], "h264_qsv")
                self.assertFalse(st["cloud_upload"])
                # Transition to sensitive window stops recording automatically.
                sens_state["hit"] = True
                time.sleep(0.65)
                res = rec.stop(reason="manual")
            self.assertTrue(res["ok"], res)
            self.assertEqual(res["reason"], "sensitive_window")
            self.assertGreater(res["size_bytes"], 0)
            self.assertTrue(Path(res["path"]).is_file())


if __name__ == "__main__":
    unittest.main()
