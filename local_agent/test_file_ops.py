"""Offline unit tests for safe file/folder organizer (file_ops.py) and its wiring."""

from __future__ import annotations

import io
import json
import stat
import tempfile
import unittest
import zipfile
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

    def test_tmp_kept_in_skip_suffixes(self) -> None:
        self.assertIn(".tmp", file_ops._SKIP_SUFFIXES)
        self.assertIn(".crdownload", file_ops._SKIP_SUFFIXES)

    def test_zip_roundtrip_and_skips_secrets_and_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            src = base / "project"
            sub = src / "sub"
            ssh_dir = src / ".ssh"
            sub.mkdir(parents=True)
            ssh_dir.mkdir()
            (src / "hello.txt").write_text("hello world", encoding="utf-8")
            (sub / "data.bin").write_bytes(b"\x00\x01\x02\x03" * 20)
            (src / ".env").write_text("API_KEY=secret\n", encoding="utf-8")
            (src / "id_rsa").write_text("private\n", encoding="utf-8")
            (sub / "server.pem").write_text("cert\n", encoding="utf-8")
            (src / "credentials.json").write_text("{}\n", encoding="utf-8")
            (ssh_dir / "config").write_text("Host *\n", encoding="utf-8")
            fake_link = src / "linked.txt"
            fake_link.write_text("should-be-skipped", encoding="utf-8")

            dst_zip = src / "archive.zip"
            real_is_link = file_ops._is_link_or_junction

            def _mock_link(p: Path) -> bool:
                return p.name == "linked.txt" or real_is_link(p)

            with mock.patch("local_agent.file_ops._is_link_or_junction", side_effect=_mock_link):
                zres = file_ops.zip_folder_or_file(src, dst_zip, allowed_roots=[base])

            self.assertTrue(zres["ok"], zres)
            self.assertEqual(zres["entries"], 2)
            self.assertEqual(zres["skipped"], 6)
            self.assertIsNone(zres["undo_id"])
            self.assertTrue(dst_zip.is_file())
            with zipfile.ZipFile(dst_zip, "r") as zf:
                self.assertIsNone(zf.testzip())
                self.assertEqual(sorted(zf.namelist()), ["hello.txt", "sub/data.bin"])

            # Single-file zip roundtrip
            single_zip = base / "single.zip"
            sres = file_ops.zip_folder_or_file(src / "hello.txt", single_zip, allowed_roots=[base])
            self.assertTrue(sres["ok"], sres)
            self.assertEqual(sres["entries"], 1)
            self.assertEqual(sres["bytes"], len(b"hello world"))

            # Unzip roundtrip
            extract_dir = base / "extracted"
            ures = file_ops.unzip_archive(dst_zip, extract_dir, allowed_roots=[base])
            self.assertTrue(ures["ok"], ures)
            self.assertEqual(ures["extracted"], 2)
            self.assertEqual(ures["skipped"], 0)
            self.assertIsNone(ures["undo_id"])
            self.assertEqual((extract_dir / "hello.txt").read_text(encoding="utf-8"), "hello world")
            self.assertEqual((extract_dir / "sub" / "data.bin").read_bytes(), b"\x00\x01\x02\x03" * 20)

            # Allowed roots enforced & secret src refused
            outside = base / "other"
            outside.mkdir()
            self.assertFalse(file_ops.zip_folder_or_file(src, outside / "x.zip", allowed_roots=[src])["ok"])
            self.assertFalse(file_ops.zip_folder_or_file(src / ".env", base / "env.zip", allowed_roots=[base])["ok"])

    def test_zip_caps_and_no_leftover_tmp(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            src = base / "data"
            src.mkdir()
            (src / "a.bin").write_bytes(b"a" * 60)
            (src / "b.bin").write_bytes(b"b" * 60)
            dst_zip = base / "out.zip"

            r_bytes = file_ops.zip_folder_or_file(src, dst_zip, allowed_roots=[base], max_bytes=100)
            self.assertFalse(r_bytes["ok"])
            self.assertFalse(dst_zip.exists())

            r_entries = file_ops.zip_folder_or_file(src, dst_zip, allowed_roots=[base], max_entries=1)
            self.assertFalse(r_entries["ok"])
            self.assertFalse(dst_zip.exists())
            self.assertEqual([p.name for p in base.iterdir() if p.suffix == ".tmp"], [])

    def test_unzip_rejects_zip_slip_and_symlink_entries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            dst = base / "out"
            dst.mkdir()

            for idx, bad_name in enumerate(
                (
                    "../evil.txt",
                    "sub/../../evil.txt",
                    r"sub\..\..\evil.txt",
                    "/etc/passwd",
                    r"\Windows\System32\evil.dll",
                    r"C:\evil.txt",
                    "../evil_dir/",
                )
            ):
                zpath = base / f"slip_{idx}.zip"
                with zipfile.ZipFile(zpath, "w") as zf:
                    zf.writestr(bad_name, "pwned")
                res = file_ops.unzip_archive(zpath, dst, allowed_roots=[base])
                self.assertFalse(res["ok"], f"{bad_name}: {res}")
                self.assertFalse((base / "evil.txt").exists())
                self.assertFalse((base / "evil_dir").exists())
                self.assertEqual(list(dst.iterdir()), [])

            # Symlink member rejected by Unix mode bits
            sym_zip = base / "sym.zip"
            with zipfile.ZipFile(sym_zip, "w") as zf:
                info = zipfile.ZipInfo("link.txt")
                info.external_attr = (stat.S_IFLNK | 0o777) << 16
                zf.writestr(info, "/etc/passwd")
            sym_res = file_ops.unzip_archive(sym_zip, dst, allowed_roots=[base])
            self.assertFalse(sym_res["ok"])
            self.assertIn("symlink", sym_res["error"].lower())
            self.assertEqual(list(dst.iterdir()), [])

            # Pre-existing symlink ancestor inside dst_dir rejected
            link_dir = dst / "linked_sub"
            link_dir.mkdir()
            anc_zip = base / "anc.zip"
            with zipfile.ZipFile(anc_zip, "w") as zf:
                zf.writestr("linked_sub/payload.txt", "x")
            real_is_link = file_ops._is_link_or_junction
            with mock.patch(
                "local_agent.file_ops._is_link_or_junction",
                side_effect=lambda p: p.name == "linked_sub" or real_is_link(p),
            ):
                anc_res = file_ops.unzip_archive(anc_zip, dst, allowed_roots=[base])
            self.assertFalse(anc_res["ok"])
            self.assertFalse((link_dir / "payload.txt").exists())

            # Secret file member inside zip is skipped, harmless file extracted
            sec_zip = base / "sec.zip"
            with zipfile.ZipFile(sec_zip, "w") as zf:
                zf.writestr(".env", "SECRET=1")
                zf.writestr(".ssh/authorized_keys", "ssh-rsa ...")
                zf.writestr("ok.txt", "safe")
            sec_dst = base / "sec_out"
            sec_res = file_ops.unzip_archive(sec_zip, sec_dst, allowed_roots=[base])
            self.assertTrue(sec_res["ok"], sec_res)
            self.assertEqual(sec_res["extracted"], 1)
            self.assertEqual(sec_res["skipped"], 2)
            self.assertFalse((sec_dst / ".env").exists())
            self.assertFalse((sec_dst / ".ssh").exists())
            self.assertEqual((sec_dst / "ok.txt").read_text(encoding="utf-8"), "safe")

    def test_unzip_rejects_zip_bombs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            dst = base / "out"

            # High compression ratio bomb
            ratio_zip = base / "ratio.zip"
            with zipfile.ZipFile(ratio_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("bomb.txt", b"A" * 250_000)
            r_ratio = file_ops.unzip_archive(ratio_zip, dst, allowed_roots=[base], max_ratio=100.0)
            self.assertFalse(r_ratio["ok"])
            self.assertIn("ratio", r_ratio["error"].lower())
            self.assertFalse(dst.exists())

            # Total uncompressed bytes cap
            bytes_zip = base / "bytes.zip"
            with zipfile.ZipFile(bytes_zip, "w", compression=zipfile.ZIP_STORED) as zf:
                zf.writestr("a.bin", b"1" * 60)
                zf.writestr("b.bin", b"2" * 60)
            r_bytes = file_ops.unzip_archive(bytes_zip, dst, allowed_roots=[base], max_bytes=100)
            self.assertFalse(r_bytes["ok"])
            self.assertFalse(dst.exists())

            # Entry count cap
            ent_zip = base / "entries.zip"
            with zipfile.ZipFile(ent_zip, "w") as zf:
                for i in range(4):
                    zf.writestr(f"f{i}.txt", f"data-{i}")
            r_ent = file_ops.unzip_archive(ent_zip, dst, allowed_roots=[base], max_entries=3)
            self.assertFalse(r_ent["ok"])
            self.assertFalse(dst.exists())

            # Spoofed header lying about file_size (stream exceeds max_bytes / ratio)
            spoof_zip = base / "spoof.zip"
            with zipfile.ZipFile(spoof_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("s.txt", b"Z" * 1000)
            real_infolist = zipfile.ZipFile.infolist

            def _tampered_infolist(self_zf):
                infos = real_infolist(self_zf)
                for inf in infos:
                    inf.file_size = 10
                    inf.compress_size = 10
                return infos

            with mock.patch.object(zipfile.ZipFile, "infolist", _tampered_infolist):
                r_spoof = file_ops.unzip_archive(spoof_zip, dst, allowed_roots=[base], max_bytes=500, max_ratio=10.0)
            self.assertFalse(r_spoof["ok"])
            self.assertEqual(list(dst.rglob("*")) if dst.exists() else [], [])

    def test_find_duplicate_files_sha256_grouping_and_zero_delete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "Downloads"
            sub = root / "nested"
            ssh_dir = root / ".ssh"
            sub.mkdir(parents=True)
            ssh_dir.mkdir()

            dup_a = root / "dup1.txt"
            dup_b = sub / "dup2.txt"
            same_sz_1 = root / "same1.txt"
            same_sz_2 = root / "same2.txt"
            uniq = root / "uniq.txt"
            env_1 = root / ".env"
            env_2 = sub / ".env"
            ssh_key = ssh_dir / "id_rsa"
            fake_link = root / "link_dup.txt"

            dup_a.write_bytes(b"identical-content")
            dup_b.write_bytes(b"identical-content")
            same_sz_1.write_bytes(b"12345")
            same_sz_2.write_bytes(b"67890")
            uniq.write_bytes(b"unique")
            env_1.write_bytes(b"SECRET=123")
            env_2.write_bytes(b"SECRET=123")
            ssh_key.write_bytes(b"identical-content")
            fake_link.write_bytes(b"identical-content")

            before = {str(p): p.read_bytes() for p in root.rglob("*") if p.is_file()}
            real_is_link = file_ops._is_link_or_junction
            with mock.patch(
                "local_agent.file_ops._is_link_or_junction",
                side_effect=lambda p: p.name == "link_dup.txt" or real_is_link(p),
            ):
                res = file_ops.find_duplicate_files(root, allowed_roots=[root])
                non_rec = file_ops.find_duplicate_files(root, allowed_roots=[root], recursive=False)

            after = {str(p): p.read_bytes() for p in root.rglob("*") if p.is_file()}
            self.assertEqual(before, after)

            self.assertTrue(res["ok"], res)
            self.assertEqual(res["scanned"], 5)
            self.assertEqual(len(res["groups"]), 1)
            grp = res["groups"][0]
            self.assertEqual(grp["size_bytes"], len(b"identical-content"))
            self.assertEqual(len(grp["sha256"]), 64)
            self.assertEqual(grp["paths"], sorted([str(dup_a.resolve()), str(dup_b.resolve())]))

            # Non-recursive only sees top-level regular non-secret non-symlink files (4 files, 0 dups)
            self.assertTrue(non_rec["ok"], non_rec)
            self.assertEqual(non_rec["scanned"], 4)
            self.assertEqual(non_rec["groups"], [])

            # Respects max_bytes_per_file and max_files and allowed_roots
            tiny = file_ops.find_duplicate_files(root, allowed_roots=[root], max_bytes_per_file=6)
            self.assertTrue(tiny["ok"])
            self.assertEqual(tiny["groups"], [])
            capped = file_ops.find_duplicate_files(root, allowed_roots=[root], max_files=2)
            self.assertTrue(capped["ok"])
            self.assertEqual(capped["scanned"], 2)
            outside = Path(tmp) / "other"
            outside.mkdir()
            self.assertFalse(file_ops.find_duplicate_files(root, allowed_roots=[outside])["ok"])


if __name__ == "__main__":
    unittest.main()
