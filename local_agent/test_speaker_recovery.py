"""WP-2 tests: speaker error visibility, MCI diagnostics, SAPI fallback, and BT A2DP/HFP conflict detection."""

from __future__ import annotations

import threading
import unittest
from unittest import mock

from local_agent import speaker as sp_mod


class TestSpeakerRecovery(unittest.TestCase):
    def test_bt_hfp_output_conflict_detection(self) -> None:
        self.assertTrue(
            sp_mod.is_bt_hfp_output_conflict(
                "IN[2] Headset (realme Buds Air7)",
                "Headphones (realme Buds Air7)",
            )
        )
        # Laptop speakers + BT headset mic: no conflict.
        self.assertFalse(
            sp_mod.is_bt_hfp_output_conflict(
                "IN[2] Headset (realme Buds Air7)",
                "Speakers (Realtek(R) Audio)",
            )
        )
        # Laptop mic + BT headphones: no conflict.
        self.assertFalse(
            sp_mod.is_bt_hfp_output_conflict(
                "IN[1] Microphone Array (Intel® Smart  (saved mic 'realme Buds Air7' offline)",
                "Headphones (realme Buds Air7)",
            )
        )

    def test_mci_open_and_play_failure_record_last_error_without_text(self) -> None:
        sp = sp_mod.Speaker(enabled=True, voice_factory=lambda: mock.Mock())
        with (
            mock.patch.object(sp_mod, "_mci", return_value=(277, "")),
            mock.patch.object(sp_mod, "_mci_error_text", return_value="MCI init failed"),
        ):
            ok = sp._play_mp3_sync("C:/nonexistent/secret_reply.mp3", timeout_s=2.0)
        self.assertFalse(ok)
        self.assertIn("mci_open_rc=277", sp.last_error)
        self.assertIn("MCI init failed", sp.last_error)
        self.assertNotIn("secret_reply", sp.last_error)

    def test_single_chunk_neural_mci_failure_falls_back_to_sapi(self) -> None:
        sp = sp_mod.Speaker(enabled=True, use_neural=True)
        sp._use_neural = True
        with (
            mock.patch.object(sp, "_call_synth_neural", return_value="C:/tmp/fake.mp3"),
            mock.patch.object(sp, "_call_play_mp3", side_effect=lambda *_a, **_k: (setattr(sp, "last_error", "mci_open_rc=277"), False)[1]),
            mock.patch.object(sp, "_call_say_sync", return_value=True) as sapi_mock,
        ):
            ok = sp.say_streaming("It is 1 AM", clean=False, lang="en")
        self.assertTrue(ok)
        sapi_mock.assert_called_once()

    def test_edge_tts_exception_records_sanitized_class_only(self) -> None:
        sp = sp_mod.Speaker(enabled=True, use_neural=True)
        sp._use_neural = True
        fake_edge = mock.Mock()
        fake_edge.Communicate.side_effect = TimeoutError("sensitive user phrase")
        with mock.patch.object(sp_mod, "edge_tts", fake_edge):
            res = sp._synth_neural_mp3("sensitive user phrase", timeout_s=1.0, lang="en", cancel_evt=threading.Event())
        self.assertIsNone(res)
        self.assertIn("edge_tts_TimeoutError", sp.last_error)
        self.assertNotIn("sensitive user phrase", sp.last_error)


if __name__ == "__main__":
    unittest.main()
