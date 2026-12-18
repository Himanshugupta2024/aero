"""Isolated tests for Phase 9.3 Pillar B (cdp_client.py + dev_copilot.py), incl. temp-profile live CDP test."""

from __future__ import annotations

import contextlib
import http.server
import io
import json
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from local_agent import cdp_client, cli, dev_copilot
from local_agent.brain import AeroBrain, BrainReply


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class TestDevAndWebCopilot(unittest.TestCase):
    def test_cdp_unavailable_and_url_guard(self) -> None:
        closed_port = _free_port()
        self.assertIsNone(cdp_client.probe_cdp(port=closed_port))
        rp = cdp_client.read_page(port=closed_port)
        self.assertFalse(rp["ok"])
        self.assertEqual(rp["fallback"], "uia_ocr")

        ok, msg, proc = cdp_client.launch_debug_chrome("file:///C:/Windows/win.ini", port=closed_port)
        self.assertFalse(ok)
        self.assertIsNone(proc)
        self.assertIn("non-http(s)", msg)

        nav = cdp_client.navigate("javascript:alert(1)", port=closed_port)
        self.assertFalse(nav["ok"])
        self.assertIn("non-http(s)", nav["error"])

    def test_live_temp_profile_chrome_cdp_dom_guards(self) -> None:
        if not cdp_client._find_chrome_exe():
            self.skipTest("Chrome not installed")

        html = (
            b"<!doctype html><html><head><title>Aero CDP Fixture</title></head><body>"
            b"<h1>Fixture Ready</h1>"
            b"<input id='q' type='text' placeholder='Search query' />"
            b"<input id='pw' type='password' placeholder='Password' />"
            b"<button id='safe' onclick=\"document.querySelector('h1').innerText='Clicked:' + document.querySelector('#q').value\">Search</button>"
            b"<button id='risky'>Pay Now</button>"
            b"</body></html>"
        )

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(html)

            def log_message(self, format, *args):
                return

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        http_port = srv.server_address[1]
        cdp_port = _free_port()
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()

        tmp_prof = Path(tempfile.mkdtemp(prefix="aero_cdp_test_"))
        proc = None
        try:
            ok, _, proc = cdp_client.launch_debug_chrome(
                f"http://127.0.0.1:{http_port}/",
                port=cdp_port,
                profile_dir=tmp_prof,
                headless=True,
            )
            self.assertTrue(ok)
            targets = None
            for _ in range(30):
                time.sleep(0.2)
                targets = cdp_client.probe_cdp(port=cdp_port, timeout_s=0.4)
                if targets:
                    info = cdp_client.read_page(port=cdp_port)
                    if info.get("ok") and info.get("readyState") == "complete" and "Aero CDP Fixture" in str(info.get("title")):
                        break
            self.assertTrue(targets)

            page = cdp_client.read_page(port=cdp_port)
            self.assertTrue(page["ok"])
            self.assertEqual(page["title"], "Aero CDP Fixture")

            els = cdp_client.list_elements(port=cdp_port)
            self.assertTrue(els["ok"])
            labels = [e["label"] for e in els["elements"]]
            self.assertIn("Search query", labels)
            self.assertNotIn("Password", labels)  # password inputs skipped entirely

            q_id = next(e["id"] for e in els["elements"] if e["label"] == "Search query")
            safe_id = next(e["id"] for e in els["elements"] if e["label"] == "Search")
            risky_id = next(e["id"] for e in els["elements"] if e["label"] == "Pay Now")

            f_ok = cdp_client.fill_element(q_id, "AeroTest", port=cdp_port)
            self.assertTrue(f_ok["ok"])

            c_ok = cdp_client.click_element(safe_id, port=cdp_port)
            self.assertTrue(c_ok["ok"])
            after = cdp_client.read_page(port=cdp_port)
            self.assertIn("Clicked:AeroTest", after["text"])

            # Irreversible button ("Pay Now") refused!
            c_blk = cdp_client.click_element(risky_id, port=cdp_port)
            self.assertFalse(c_blk["ok"])
            self.assertTrue(c_blk.get("confirm_required"))
        finally:
            if proc is not None:
                try:
                    proc.terminate()
                    proc.wait(timeout=4.0)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
            srv.shutdown()
            srv.server_close()
            time.sleep(0.3)
            shutil.rmtree(tmp_prof, ignore_errors=True)

    def test_dev_copilot_git_status_guards_and_error_explain(self) -> None:
        # Protected paths refused (incl. AppData, .ssh, and .aero).
        self.assertFalse(dev_copilot.inspect_repo(Path.home() / ".ssh")["ok"])
        self.assertFalse(dev_copilot.inspect_repo(Path.home() / ".aero")["ok"])
        self.assertFalse(dev_copilot.inspect_repo(Path.home() / "AppData")["ok"])

        with (
            tempfile.TemporaryDirectory() as tmp,
            # %TEMP% sits inside AppData\Local on Windows; drop 'appdata' only inside this temp-repo test block.
            mock.patch.object(dev_copilot, "_BLOCKED_SEGMENTS", frozenset({".ssh", ".aws", ".gnupg"})),
        ):
            repo = Path(tmp) / "sample_repo"
            repo.mkdir()
            subprocess.run(["git", "init", str(repo)], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@example.com"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True, capture_output=True)
            (repo / "app.py").write_text("print('hi')\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "add", "app.py"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-m", "init"], check=True, capture_output=True)
            (repo / "dirty.txt").write_text("untracked\n", encoding="utf-8")

            st = dev_copilot.inspect_repo(repo)
            self.assertTrue(st["ok"])
            self.assertEqual(st["dirty_count"], 1)
            self.assertTrue(any("init" in c for c in st["recent_commits"]))

            huge_err = ("prefix noise\n" * 600) + "Token: gsk_ABCDEFGHIJKLMNOPQRSTUV12\nZeroDivisionError: division by zero"
            seen: list[str] = []
            b = AeroBrain(env_path=Path(tmp) / ".env", config_path=Path(tmp) / "brain.json", environ={}, mode="ollama")
            with mock.patch.object(
                b,
                "ask_text",
                side_effect=lambda p, **kw: (seen.append(p), BrainReply(True, "Division by zero hua hai.", "ollama", "q"))[1],
            ):
                exp = dev_copilot.explain_error(huge_err, brain=b, repo_path=repo, lang="hinglish")
            self.assertTrue(exp["ok"])
            self.assertTrue(exp["truncated"])
            self.assertNotIn("gsk_ABCDEFGHIJKLMNOPQRSTUV12", seen[0])
            self.assertIn("ZeroDivisionError", seen[0])
            self.assertIn("dirty_files=1", seen[0])

            out_web = io.StringIO()
            with contextlib.redirect_stdout(out_web):
                rc_w = cli.main(["web", "status", "--port", str(_free_port()), "--json"])
            self.assertEqual(rc_w, 0)
            self.assertEqual(json.loads(out_web.getvalue())["status"], "fallback_uia_ocr")

            out_dev = io.StringIO()
            with contextlib.redirect_stdout(out_dev):
                rc_d = cli.main(["dev", "status", str(repo), "--json"])
            self.assertEqual(rc_d, 0)
            self.assertEqual(json.loads(out_dev.getvalue())["data"]["dirty_count"], 1)


if __name__ == "__main__":
    unittest.main()
