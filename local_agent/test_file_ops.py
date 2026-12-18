"""Offline unit tests for safe file/folder organizer (file_ops.py) and its wiring."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from local_agent import cli, file_ops, mcp_server
from local_agent.app_index import AppIndex
from local_agent.brain import AeroBrain
from local_agent.executor import WindowsExecutor
from local_agent.memory import MemoryStore
from local_agent.models import Intent
from local_agent.router import IntentRouter
from aero_core.safety.killswitch import KillSwitch


class TestFileOps(unittest.TestCase):
    def test_sort_dry_run_execute_collisions_skip_secrets_and_undo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "Downloads"
            root.mkdir()
            undo_p = Path(tmp) / "undo.json"
            (root / "photo.png").write_bytes(b"img")
            (root / "notes.pdf").write_bytes(b"pdf")
            (root / "script.py").write_text("print(1)\n", encoding="utf-8")
            (root / "partial.crdownload").write_bytes(b"tmp")
            (root / ".env").write_text("KEY=1\n", encoding="utf-8")
            (root / "id_rsa").write_text("priv\n", encoding="utf-8")

            # Collision file already present in Images/
            (root / "Images").mkdir()
            (root / "Images" / "photo.png").write_bytes(b"existing")

            dry = file_ops.execute_file_op("sort", folder=str(root), dry_run=True, allowed_roots=[root], undo_path=undo_p)
            self.assertTrue(dry["ok"])
            self.assertTrue(dry["dry_run"])
            self.assertTrue((root / "photo.png").is_file())
            self.assertFalse(undo_p.exists())

            done = file_ops.execute_file_op("sort", folder=str(root), dry_run=False, allowed_roots=[root], undo_path=undo_p)
            self.assertTrue(done["ok"])
            self.assertEqual(done["moved"], 3)
            # Original existing file preserved; moved file auto-suffixed!
            self.assertEqual((root / "Images" / "photo.png").read_bytes(), b"existing")
            self.assertEqual((root / "Images" / "photo (1).png").read_bytes(), b"img")
            self.assertTrue((root / "Documents" / "notes.pdf").is_file())
            self.assertTrue((root / "Code" / "script.py").is_file())
            # Temp & secret files untouched
            self.assertTrue((root / "partial.crdownload").is_file())
            self.assertTrue((root / ".env").is_file())
            self.assertTrue((root / "id_rsa").is_file())

            # Undo restores all 3 files & removes newly created empty dirs (keeps pre-existing Images/)
            und = file_ops.execute_file_op("undo", allowed_roots=[root], undo_path=undo_p)
            self.assertTrue(und["ok"])
            self.assertEqual(und["undone"], 5)
            self.assertTrue((root / "photo.png").is_file())
            self.assertTrue((root / "notes.pdf").is_file())
            self.assertTrue((root / "script.py").is_file())
            self.assertEqual((root / "Images" / "photo.png").read_bytes(), b"existing")
            self.assertFalse((root / "Documents").exists())
            self.assertFalse((root / "Code").exists())

    def test_mkdir_rename_move_copy_and_undo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dl = Path(tmp) / "Downloads"
            docs = Path(tmp) / "Documents"
            dl.mkdir()
            docs.mkdir()
            undo_p = Path(tmp) / "undo.json"

            mk = file_ops.execute_file_op("mkdir", name="Projects", folder=str(dl), allowed_roots=[dl, docs], undo_path=undo_p)
            self.assertTrue(mk["ok"])
            self.assertTrue((dl / "Projects").is_dir())

            f1 = dl / "report.txt"
            f1.write_text("hello", encoding="utf-8")
            ren = file_ops.execute_file_op("rename", src="report.txt", name="summary", folder=str(dl), allowed_roots=[dl, docs], undo_path=undo_p)
            self.assertTrue(ren["ok"])
            self.assertTrue((dl / "summary.txt").is_file())

            mv = file_ops.execute_file_op("move", src=str(dl / "summary.txt"), dst=str(docs), allowed_roots=[dl, docs], undo_path=undo_p)
            self.assertTrue(mv["ok"])
            self.assertTrue((docs / "summary.txt").is_file())

            cp = file_ops.execute_file_op("copy", src=str(docs / "summary.txt"), dst=str(dl), allowed_roots=[dl, docs], undo_path=undo_p)
            self.assertTrue(cp["ok"])
            self.assertTrue((dl / "summary.txt").is_file())
            self.assertTrue((docs / "summary.txt").is_file())

            with mock.patch("local_agent.file_ops._send_to_recycle_bin", return_value=(True, "recycled")) as rb:
                u_cp = file_ops.execute_file_op("undo", allowed_roots=[dl, docs], undo_path=undo_p)
            self.assertTrue(u_cp["ok"])
            rb.assert_called_once()

            u_mv = file_ops.execute_file_op("undo", allowed_roots=[dl, docs], undo_path=undo_p)
            self.assertTrue(u_mv["ok"])
            self.assertTrue((dl / "summary.txt").is_file())

            u_ren = file_ops.execute_file_op("undo", allowed_roots=[dl, docs], undo_path=undo_p)
            self.assertTrue(u_ren["ok"])
            self.assertTrue((dl / "report.txt").is_file())

            u_mk = file_ops.execute_file_op("undo", allowed_roots=[dl, docs], undo_path=undo_p)
            self.assertTrue(u_mk["ok"])
            self.assertFalse((dl / "Projects").exists())

    def test_security_blocks_protected_paths_and_trash_uses_recycle_bin(self) -> None:
        home = Path.home()
        for bad in (
            home / ".aero" / ".env",
            home / ".ssh" / "id_rsa",
            home / ".gemini" / "config" / "mcp_config.json",
            home / "AppData" / "Roaming" / "foo.txt",
            Path(r"C:\Windows\System32\cmd.exe"),
            home,
        ):
            res = file_ops.execute_file_op("trash", src=str(bad))
            self.assertFalse(res["ok"], str(bad))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "Downloads"
            outside = Path(tmp) / "Outside"
            root.mkdir()
            outside.mkdir()
            target = root / "old.txt"
            target.write_text("x", encoding="utf-8")
            out_file = outside / "secret.txt"
            out_file.write_text("y", encoding="utf-8")

            # Cannot move outside allowed_roots
            bad_mv = file_ops.execute_file_op("move", src=str(target), dst=str(outside), allowed_roots=[root])
            self.assertFalse(bad_mv["ok"])

            # Cannot trash root itself
            bad_root = file_ops.execute_file_op("trash", src=str(root), allowed_roots=[root])
            self.assertFalse(bad_root["ok"])

            # Trash uses Recycle Bin helper (never os.unlink)
            with mock.patch("local_agent.file_ops._send_to_recycle_bin", return_value=(True, "Moved 'old.txt' to Recycle Bin.")) as rb:
                ok_tr = file_ops.execute_file_op("trash", src="old.txt", folder=str(root), allowed_roots=[root])
            self.assertTrue(ok_tr["ok"])
            rb.assert_called_once()

            # Renaming to .env is refused
            bad_ren = file_ops.execute_file_op("rename", src="old.txt", name=".env", folder=str(root), allowed_roots=[root])
            self.assertFalse(bad_ren["ok"])

    def test_router_cli_and_mcp_server_refusal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t_root = Path(tmp)
            mem = MemoryStore(path=t_root / "m.sqlite")
            brain = AeroBrain(env_path=t_root / ".env", config_path=t_root / "b.json", environ={}, mode="ollama")
            router = IntentRouter(AppIndex(), brain=brain, memory=mem)

            # Preserves bare "new folder" hotkey & mouse "move center"
            self.assertEqual(router.route("new folder")[0].target, "control+shift+n")
            self.assertEqual(router.route("move center")[0].kind, "move")
            self.assertEqual(router.route("move cursor to left")[0].kind, "move")

            # Safe file_ops routes with confirm=True on mutating ops
            s_it = router.route("sort downloads")[0]
            self.assertEqual((s_it.kind, s_it.target, s_it.confirm), ("file_ops", "sort", True))
            mk_it = router.route("create folder Invoices in downloads")[0]
            self.assertEqual((mk_it.kind, mk_it.target, mk_it.args["name"], mk_it.args["folder"]), ("file_ops", "mkdir", "Invoices", "downloads"))
            ren_it = router.route("rename report.pdf to final.pdf")[0]
            self.assertEqual((ren_it.kind, ren_it.target, ren_it.confirm), ("file_ops", "rename", True))
            mv_it = router.route("move report.pdf to Documents")[0]
            self.assertEqual((mv_it.kind, mv_it.target, mv_it.confirm), ("file_ops", "move", True))
            tr_it = router.route("delete file old.txt")[0]
            self.assertEqual((tr_it.kind, tr_it.target, tr_it.confirm), ("file_ops", "trash", True))
            un_it = router.route("undo last file action")[0]
            self.assertEqual((un_it.kind, un_it.target, un_it.confirm), ("file_ops", "undo", True))

            # CLI `aero files sort --dry-run --json` emits pure JSON on stdout
            dl = t_root / "Downloads"
            dl.mkdir()
            (dl / "a.png").write_bytes(b"png")
            out_buf = io.StringIO()
            err_buf = io.StringIO()
            real_exec = file_ops.execute_file_op
            with (
                mock.patch("local_agent.file_ops.execute_file_op", side_effect=lambda op, **kw: real_exec(op, allowed_roots=[dl], **kw)),
                redirect_stdout(out_buf),
                redirect_stderr(err_buf),
            ):
                rc = cli.main(["files", "sort", str(dl), "--dry-run", "--json"])
            self.assertEqual(rc, 0)
            payload = json.loads(out_buf.getvalue())
            self.assertTrue(payload["ok"])
            self.assertEqual(payload["status"], "dry_run")
            self.assertEqual(err_buf.getvalue(), "")

            # Executor dispatches file_ops cleanly
            ex = WindowsExecutor(overlay=None, killswitch=KillSwitch(), brain=brain, memory=mem)
            with mock.patch("local_agent.file_ops.execute_file_op", return_value={"ok": True, "message": "Sorted 1 file(s)."}) as ef:
                er = ex.run_one(Intent("file_ops", target="sort", args={"folder": "downloads"}))
            self.assertTrue(er.ok)
            ef.assert_called_once()

            # aero-local MCP refuses file_ops over desktop_run
            old_router = mcp_server._ROUTER
            mcp_server._ROUTER = router
            try:
                refused = mcp_server.desktop_run("sort downloads")
                self.assertIn("Refused over MCP (-32001)", refused)
                refused_mk = mcp_server.desktop_run("create folder TestDir in downloads")
                self.assertIn("Refused over MCP (-32001)", refused_mk)
            finally:
                mcp_server._ROUTER = old_router


if __name__ == "__main__":
    unittest.main()
