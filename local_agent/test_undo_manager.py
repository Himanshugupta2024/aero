"""Unit tests for local_agent.undo_manager (isolated temp dirs, mocked send2trash)."""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_agent.skill_registry import SkillRegistry
from local_agent.undo_manager import UndoManager, build_undo_skill_specs


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class UndoManagerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._p1 = mock.patch("local_agent.undo_manager.is_protected_path", return_value=(False, ""))
        self._p1.start()

    def tearDown(self) -> None:
        self._p1.stop()

    def test_snapshot_and_rollback_restores_sha256_and_trashes_new_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "work"
            store = Path(td) / "restore_points"
            root.mkdir()
            f1 = root / "report.txt"
            f1.write_text("original content v1", encoding="utf-8")
            orig_sha = _sha256(f1)
            new_file = root / "generated.txt"

            mgr = UndoManager(store_dir=store)
            rp = mgr.create_restore_point(
                "m_bulk_1",
                "bulk update",
                [f1, new_file],
                allowed_roots=[root],
            )
            self.assertTrue(rp["ok"], rp)
            self.assertEqual(rp["file_count"], 2)

            # Mutate f1 and create new_file.
            f1.write_text("corrupted v2", encoding="utf-8")
            new_file.write_text("created during mission", encoding="utf-8")

            # dry_run leaves disk unchanged and does not mark undone.
            dry = mgr.undo_restore_point(rp["rp_id"], allowed_roots=[root], dry_run=True)
            self.assertTrue(dry["ok"])
            self.assertTrue(dry["dry_run"])
            self.assertEqual(f1.read_text(encoding="utf-8"), "corrupted v2")
            self.assertTrue(new_file.exists())

            trashed: list[str] = []

            def _fake_trash(target: str) -> None:
                trashed.append(target)
                # Simulate recycle bin removal without invoking OS trash.
                Path(target).rename(Path(td) / f"recycled_{Path(target).name}")

            with mock.patch("send2trash.send2trash", side_effect=_fake_trash):
                res = mgr.undo_restore_point(rp["rp_id"], allowed_roots=[root])
            self.assertTrue(res["ok"], res)
            self.assertEqual(_sha256(f1), orig_sha)
            self.assertEqual(f1.read_text(encoding="utf-8"), "original content v1")
            self.assertEqual(trashed, [str(new_file.resolve())])
            self.assertFalse(new_file.exists())

            # Repeat undo refuses idempotently.
            again = mgr.undo_restore_point(rp["rp_id"], allowed_roots=[root])
            self.assertFalse(again["ok"])
            self.assertTrue(again.get("already_undone"))

    def test_refuses_protected_paths_secret_files_and_outside_allowed_roots(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "allowed"
            outside = Path(td) / "outside"
            store = Path(td) / "store"
            root.mkdir()
            outside.mkdir()
            good = root / "ok.txt"
            good.write_text("hi", encoding="utf-8")
            env_f = root / ".env"
            env_f.write_text("SECRET=1", encoding="utf-8")
            out_f = outside / "escape.txt"
            out_f.write_text("nope", encoding="utf-8")

            mgr = UndoManager(store_dir=store)

            # Secret filename refused.
            r_env = mgr.create_restore_point("m1", "bad", [env_f], allowed_roots=[root])
            self.assertFalse(r_env["ok"])
            self.assertIn("secret", r_env["error"].lower())

            # Outside allowed_roots refused.
            r_out = mgr.create_restore_point("m1", "bad", [out_f], allowed_roots=[root])
            self.assertFalse(r_out["ok"])
            self.assertIn("outside allowed_roots", r_out["error"].lower())

            # Real protected path check enforced.
            with mock.patch("local_agent.undo_manager.is_protected_path", return_value=(True, "Protected directory blocked: .ssh")):
                r_prot = mgr.create_restore_point("m1", "bad", [good], allowed_roots=[root])
            self.assertFalse(r_prot["ok"])
            self.assertIn("protected", r_prot["error"].lower())

            # No partial manifests left behind.
            self.assertEqual(mgr.list_restore_points(), [])

    def test_size_and_file_caps_enforced_without_partial_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "work"
            store = Path(td) / "store"
            root.mkdir()
            f1 = root / "a.bin"
            f2 = root / "b.bin"
            f1.write_bytes(b"a" * 60)
            f2.write_bytes(b"b" * 60)

            mgr = UndoManager(store_dir=store)
            r_bytes = mgr.create_restore_point("m1", "too big", [f1, f2], allowed_roots=[root], max_total_bytes=100)
            self.assertFalse(r_bytes["ok"])
            self.assertIn("byte cap", r_bytes["error"].lower())

            r_cnt = mgr.create_restore_point("m1", "too many", [f1, f2], allowed_roots=[root], max_files=1)
            self.assertFalse(r_cnt["ok"])
            self.assertIn("file count cap", r_cnt["error"].lower())

            self.assertEqual(mgr.list_restore_points(), [])

    def test_undo_last_mission_and_journal_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "work"
            store = Path(td) / "store"
            root.mkdir()
            src = root / "draft.txt"
            dst = root / "moved.txt"
            src.write_text("move me", encoding="utf-8")
            mgr = UndoManager(store_dir=store)

            # Record a step-level move op in journal.
            j = mgr.record_op("m_journal", "move", src, dst)
            self.assertTrue(j["ok"])
            src.rename(dst)

            # Roll back via undo_last_mission (journal fallback).
            res = mgr.undo_last_mission(allowed_roots=[root])
            self.assertTrue(res["ok"], res)
            self.assertEqual(res["source"], "journal")
            self.assertTrue(src.is_file())
            self.assertFalse(dst.exists())

            # Calling undo_last_mission again finds nothing left.
            res2 = mgr.undo_last_mission(allowed_roots=[root])
            self.assertFalse(res2["ok"])

            # Restore point takes priority over older journal when present.
            rp = mgr.create_restore_point("m_rp", "snap", [src], allowed_roots=[root])
            self.assertTrue(rp["ok"])
            src.write_text("after snap", encoding="utf-8")
            res3 = mgr.undo_last_mission(allowed_roots=[root])
            self.assertTrue(res3["ok"])
            self.assertEqual(src.read_text(encoding="utf-8"), "move me")

    def test_build_undo_skill_specs_register_and_execute(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "work"
            store = Path(td) / "store"
            root.mkdir()
            doc = root / "notes.md"
            doc.write_text("v1", encoding="utf-8")
            mgr = UndoManager(store_dir=store)

            reg = SkillRegistry()
            for sp in build_undo_skill_specs(lambda: mgr):
                reg.register(sp)

            self.assertEqual(reg.get("undo.list").permission_tier, "readonly")
            self.assertEqual(reg.get("undo.create_snapshot").permission_tier, "reversible_local")
            self.assertEqual(reg.get("undo.last_mission").permission_tier, "reversible_local")

            snap = reg.execute(
                "undo.create_snapshot",
                {"mission_id": "m_skill", "label": "pre-edit", "target_paths": [str(doc)], "allowed_roots": [str(root)]},
                {},
            )
            self.assertTrue(snap["ok"])

            lst = reg.execute("undo.list", {}, {})
            self.assertTrue(lst["ok"])
            self.assertEqual(lst["count"], 1)

            doc.write_text("v2", encoding="utf-8")
            dry = reg.execute("undo.last_mission", {"allowed_roots": [str(root)]}, {"dry_run": True})
            self.assertTrue(dry["ok"])
            self.assertTrue(dry["dry_run"])
            self.assertEqual(doc.read_text(encoding="utf-8"), "v2")

            undone = reg.execute("undo.last_mission", {"allowed_roots": [str(root)]}, {})
            self.assertTrue(undone["ok"])
            self.assertEqual(doc.read_text(encoding="utf-8"), "v1")


if __name__ == "__main__":
    unittest.main()
