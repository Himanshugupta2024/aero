"""Mocked unit tests for macOS ScreenCaptureKit changed-frames-only stream (`SCKStreamBackend`)."""

from __future__ import annotations

import sys
import unittest
from unittest import mock

from aero_core.capture.backends import CaptureError, make_backend


class TestSCKStreamBackend(unittest.TestCase):
    def test_windows_refusal_guard(self) -> None:
        from aero_core.capture.backends import SCKStreamBackend

        with mock.patch.object(sys, "platform", "win32"):
            with self.assertRaises(CaptureError) as ctx:
                SCKStreamBackend()
            self.assertIn("macOS", str(ctx.exception))

            with self.assertRaises(CaptureError):
                make_backend("sck-stream")

    def test_dirty_rect_skip_emit_status_guard_and_heartbeat(self) -> None:
        from aero_core.capture.backends import SCKStreamBackend

        emitted: list[tuple[object, bool]] = []
        fake_sck = mock.MagicMock()
        fake_sck.SCFrameStatusComplete = 0
        fake_sck.SCStreamFrameInfoStatus = "status"
        fake_sck.SCStreamFrameInfoDirtyRects = "dirty_rects"

        now_val = [10.0]
        with (
            mock.patch.object(sys, "platform", "darwin"),
            mock.patch.dict(sys.modules, {"ScreenCaptureKit": fake_sck}),
            mock.patch("aero_core.capture.backends.time.monotonic", side_effect=lambda: now_val[0]),
        ):
            backend = SCKStreamBackend(
                exclude_bundle_ids=["com.example.secret"],
                shows_cursor=False,
                heartbeat_s=2.0,
                on_changed_frame=lambda frame, is_hb: emitted.append((frame, is_hb)),
            )

            # Non-Complete frame MUST be skipped without emitting.
            self.assertFalse(
                backend.process_frame_info(
                    {"status": 1, "dirty_rects": [(0, 0, 10, 10)]},
                    frame_factory=lambda: "frame-idle",
                )
            )
            self.assertEqual(backend.stats["skipped_non_complete"], 1)
            self.assertEqual(emitted, [])

            # First Complete frame with empty dirty rects before heartbeat -> still skip if baseline exists;
            # without baseline, emit initial frame.
            self.assertTrue(
                backend.process_frame_info(
                    {"status": 0, "dirty_rects": []},
                    frame_factory=lambda: "frame-init",
                )
            )
            self.assertEqual(len(emitted), 1)
            self.assertFalse(emitted[0][1])

            # Empty dirty rects within heartbeat window -> skip (unchanged!).
            now_val[0] = 10.5
            self.assertFalse(
                backend.process_frame_info(
                    {"status": 0, "dirty_rects": []},
                    frame_factory=lambda: "frame-dup",
                )
            )
            self.assertEqual(backend.stats["skipped_unchanged"], 1)
            self.assertEqual(len(emitted), 1)

            # Non-empty dirty rects -> emit changed frame immediately.
            now_val[0] = 10.8
            self.assertTrue(
                backend.process_frame_info(
                    {"status": 0, "dirty_rects": [(10, 20, 120, 80)]},
                    frame_factory=lambda: "frame-changed",
                )
            )
            self.assertEqual(len(emitted), 2)
            self.assertEqual(emitted[-1], ("frame-changed", False))

            # Empty dirty rects AFTER heartbeat_s (2.0 s elapsed) -> emit heartbeat frame!
            now_val[0] = 13.0
            self.assertTrue(
                backend.process_frame_info(
                    {"status": 0, "dirty_rects": []},
                    frame_factory=lambda: "frame-hb",
                )
            )
            self.assertEqual(backend.stats["heartbeats"], 1)
            self.assertEqual(emitted[-1], ("frame-hb", True))
            self.assertEqual(backend.stats["received"], 5)
            self.assertEqual(backend.stats["emitted"], 3)


if __name__ == "__main__":
    unittest.main()
