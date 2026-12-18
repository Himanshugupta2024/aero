"""Isolated offline unit tests for secret-safe ClipboardHistory."""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_agent import clipboard_history as ch
from local_agent.clipboard_history import ClipboardHistory, DEFAULT_CLIPBOARD_DB, MAX_CLIP_BYTES


class TestClipboardHistory(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "clipboard.sqlite"
        self.store = ClipboardHistory(path=self.db_path, max_items=5)
        self.assertNotEqual(self.store.path.resolve(), DEFAULT_CLIPBOARD_DB.resolve())

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_secret_guard_rejects_secrets_otps_pem_and_luhn_cards(self) -> None:
        secrets = [
            "AIza" + "A1B2C3D4E5F6G7H8I9J0",
            "sk-or-v1-" + "z9y8x7w6v5u4t3s2r1q0",
            "Authorization: Bearer supersecretbearertoken",
            "password=hunter2",
            "passwd: mysecret",
            "token=bareTok99",
            "-----BEGIN RSA PRIVATE KEY-----\nMIIE...\n-----END RSA PRIVATE KEY-----",
            "Your OTP is 482910 for login.",
            "987654 is your verification code",
            "482910",
            "4111 1111 1111 1111",
            "4242-4242-4242-4242",
        ]
        for sample in secrets:
            with self.subTest(sample=sample[:24]):
                ok, msg = self.store.save_clip(sample)
                self.assertFalse(ok)
                self.assertIn("secret", msg.lower())

        # Confirm nothing leaked into raw SQLite.
        conn = sqlite3.connect(str(self.db_path))
        try:
            count = conn.execute("SELECT COUNT(*) FROM clips").fetchone()[0]
        finally:
            conn.close()
        self.assertEqual(count, 0)

    def test_normal_text_code_url_and_non_luhn_digits_accepted(self) -> None:
        samples = [
            ("Meeting notes for Friday release", "text", "notepad"),
            ("def add(a, b):\n    return a + b", "code", "code"),
            ("https://docs.python.org/3/library/sqlite3.html", "url", "chrome"),
            ("Order 482910 shipped yesterday", "text", "mail"),
            ("Ref 4111-1111-1111-1112", "text", "excel"),
        ]
        for txt, kind, app in samples:
            ok, msg = self.store.save_clip(txt, kind=kind, source_app=app)
            self.assertTrue(ok, msg)

        rows = self.store.list_clips(limit=10)
        self.assertEqual(len(rows), 5)
        self.assertEqual(len(self.store.list_clips(limit=10, kind="code")), 1)
        rendered = ch.format_clips(rows)
        self.assertIn("[code] (code)", rendered)
        self.assertIn("No clipboard clips saved.", ch.format_clips([]))

    def test_empty_adjacent_dedup_truncation_and_pruning(self) -> None:
        self.assertFalse(self.store.save_clip("   \n\t ")[0])

        ok1, _ = self.store.save_clip("alpha")
        ok_dup, _ = self.store.save_clip("alpha")
        ok2, _ = self.store.save_clip("beta")
        ok_non_adj, _ = self.store.save_clip("alpha")
        self.assertTrue(ok1)
        self.assertFalse(ok_dup)
        self.assertTrue(ok2)
        self.assertTrue(ok_non_adj)

        # Truncation at 16 KB (and adjacent duplicate of oversized clip still skipped).
        huge = "a" * (MAX_CLIP_BYTES + 2500)
        self.assertTrue(self.store.save_clip(huge)[0])
        self.assertFalse(self.store.save_clip(huge)[0])
        newest = self.store.list_clips(limit=1)[0]
        self.assertEqual(len(str(newest["text"]).encode("utf-8")), MAX_CLIP_BYTES)

        # Multibyte truncation stays valid UTF-8 and <= 16 KB.
        huge_hi = "नमस्ते" * 3000
        self.assertTrue(self.store.save_clip(huge_hi)[0])
        hi_clip = self.store.list_clips(limit=1)[0]
        self.assertLessEqual(len(str(hi_clip["text"]).encode("utf-8")), MAX_CLIP_BYTES)

        # Auto-pruned to max_items=5.
        self.assertTrue(self.store.save_clip("sixth")[0])
        self.assertTrue(self.store.save_clip("seventh")[0])
        all_rows = self.store.list_clips(limit=20)
        self.assertEqual(len(all_rows), 5)
        self.assertEqual(all_rows[0]["text"], "seventh")

    def test_search_like_escape_get_delete_and_clear(self) -> None:
        self.store.save_clip("Discount 100% on list_item", source_app="chrome")
        self.store.save_clip("Plain groceries note", source_app="notepad")
        self.store.save_clip("SQLite Python tutorial", source_app="vscode")

        self.assertEqual(self.store.search_clips("   "), [])
        hit_pct = self.store.search_clips("100%")
        self.assertEqual(len(hit_pct), 1)
        self.assertIn("list_item", str(hit_pct[0]["text"]))
        hit_us = self.store.search_clips("list_item")
        self.assertEqual(len(hit_us), 1)
        hit_multi = self.store.search_clips("python sqlite")
        self.assertEqual(len(hit_multi), 1)

        cid = int(hit_multi[0]["id"])
        fetched = self.store.get_clip(cid)
        assert fetched is not None
        self.assertEqual(fetched["source_app"], "vscode")
        self.assertTrue(self.store.delete_clip(cid))
        self.assertFalse(self.store.delete_clip(cid))
        self.assertIsNone(self.store.get_clip(cid))
        self.assertEqual(self.store.clear_clips(), 2)
        self.assertEqual(self.store.list_clips(), [])

    def test_capture_current_clipboard_mocked_win32(self) -> None:
        with mock.patch("local_agent.clipboard_history._read_windows_clipboard", return_value="Copied report link"):
            ok, msg = self.store.capture_current_clipboard(source_app="edge")
        self.assertTrue(ok, msg)
        self.assertEqual(self.store.list_clips(limit=1)[0]["text"], "Copied report link")

        with mock.patch("local_agent.clipboard_history._read_windows_clipboard", return_value="OTP is 123456"):
            ok, msg = self.store.capture_current_clipboard(source_app="edge")
        self.assertFalse(ok)
        self.assertIn("secret", msg.lower())

        with mock.patch("local_agent.clipboard_history._read_windows_clipboard", return_value=None):
            ok, _ = self.store.capture_current_clipboard()
        self.assertFalse(ok)


if __name__ == "__main__":
    unittest.main()
