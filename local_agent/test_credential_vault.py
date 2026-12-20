"""Isolated mock-based tests for Aero Secure Credential Vault & Remembered Authorization.

Zero real passwords, zero live external logins, zero network access.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_agent import app_registry, permission_policy, skill_registry, verification_engine, window_reuse
from local_agent.credential_prompt import CredentialPromptResult
from local_agent.credential_vault import (
    VAULT_PREFIX,
    CredentialSecretHandle,
    CredentialVaultService,
    VaultBindingError,
    VaultUnavailableError,
    compute_form_fingerprint,
    is_high_risk_target,
    load_auto_fill_enabled,
    set_auto_fill_enabled,
    url_matches_binding,
    validate_web_binding,
)
from local_agent.dashboard import create_dashboard_server
from local_agent.login_flow import attempt_web_login
from local_agent.memory import MemoryStore
from local_agent.router import IntentRouter


class FakeVaultBackend:
    """In-memory test vault mimicking Windows Credential Manager."""

    def __init__(self, *, fail_unavailable: bool = False) -> None:
        self.fail_unavailable = fail_unavailable
        self._store: dict[str, tuple[str, bytes]] = {}

    def available(self) -> tuple[bool, str]:
        if self.fail_unavailable:
            return False, "Mock vault unavailable."
        return True, "Mock vault ready."

    def write_secret(self, target_name: str, username: str, secret_buf: bytes | bytearray) -> None:
        if self.fail_unavailable:
            raise VaultUnavailableError("Mock vault unavailable (fail-closed).")
        self._store[target_name] = (username, bytes(secret_buf))

    def read_secret(self, target_name: str) -> CredentialSecretHandle | None:
        if self.fail_unavailable:
            raise VaultUnavailableError("Mock vault unavailable (fail-closed).")
        hit = self._store.get(target_name)
        if not hit:
            return None
        return CredentialSecretHandle(hit[0], hit[1])

    def delete_secret(self, target_name: str) -> bool:
        if self.fail_unavailable:
            raise VaultUnavailableError("Mock vault unavailable (fail-closed).")
        return self._store.pop(target_name, None) is not None

    def list_targets(self, prefix: str = VAULT_PREFIX) -> list[str]:
        if self.fail_unavailable:
            raise VaultUnavailableError("Mock vault unavailable (fail-closed).")
        return sorted(k for k in self._store if k.startswith(prefix))


def _mock_form(url: str = "https://example-login.test/signin", *, has_pwd: bool = True, action_origin: str = "https://example-login.test", captcha: bool = False, mfa: bool = False, fields: tuple[str, ...] = ("email", "password")) -> dict:
    fp = compute_form_fingerprint(action_origin, "#email", "#password", list(fields)) if has_pwd else ""
    return {
        "ok": True,
        "url": url,
        "title": "Sign In" if has_pwd else "Dashboard",
        "has_password_field": has_pwd,
        "password_count": 1 if has_pwd else 0,
        "form_action_origin": action_origin,
        "username_selector": "#email",
        "password_selector": "#password",
        "field_names": list(fields),
        "form_fingerprint": fp,
        "captcha": captcha,
        "mfa_challenge": mfa,
    }


class TestCredentialVaultAndFlow(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.mem = MemoryStore(self.tmp_dir / "memory.sqlite")
        self.cfg_path = self.tmp_dir / "brain.json"
        self.backend = FakeVaultBackend()
        self.vault = CredentialVaultService(backend=self.backend)
        self.secret_token = "MOCK_NOT_REAL_PASS_9988!"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _make_prompt(self, mode: str, *, store: bool = False, remember: bool = False):
        def _p(**_kw) -> CredentialPromptResult:
            if mode == "deny":
                return CredentialPromptResult(mode="deny")
            return CredentialPromptResult(
                mode=mode,  # type: ignore[arg-type]
                username="demo@example.test",
                secret_handle=CredentialSecretHandle("demo@example.test", self.secret_token.encode("utf-8")),
                store_in_vault=store,
                remember_permission=remember,
            )

        return _p

    def test_01_auto_fill_defaults_false_and_binding_validation(self) -> None:
        self.assertFalse(load_auto_fill_enabled(self.cfg_path))
        ok, _ = set_auto_fill_enabled(True, self.cfg_path)
        self.assertTrue(ok)
        self.assertTrue(load_auto_fill_enabled(self.cfg_path))
        # Reject wildcards and non-HTTPS origins.
        with self.assertRaises(VaultBindingError):
            validate_web_binding("https://*.example.test")
        with self.assertRaises(VaultBindingError):
            validate_web_binding("http://example.test")
        origin, host, subs = validate_web_binding("https://auth.example.test", "login.example.test", ["login.example.test"])
        self.assertEqual(origin, "https://auth.example.test")
        self.assertEqual(host, "login.example.test")
        self.assertEqual(subs, ["login.example.test"])
        self.assertTrue(is_high_risk_target("HDFC Bank", "https://netbanking.hdfcbank.com"))
        self.assertTrue(is_high_risk_target("Bitwarden Vault", "https://vault.bitwarden.com"))

    def test_02_allow_once_never_stores_secret_and_zeroes_buffer(self) -> None:
        seen_handles: list[CredentialSecretHandle] = []

        def _fill(h, _b, submit=False, **_kw):
            seen_handles.append(h)
            self.assertTrue(submit)
            self.assertEqual(h.secret_text_ephemeral(), self.secret_token)
            return {"ok": True, "username_filled": True, "password_filled": True, "submitted": True}

        res = attempt_web_login(
            display_name="Demo App",
            url_hint="example-login.test",
            vault=self.vault,
            memory=self.mem,
            config_path=self.cfg_path,
            inspect_form_fn=lambda **_kw: _mock_form(),
            fill_login_fn=_fill,
            verify_login_fn=lambda **_kw: _mock_form("https://example-login.test/home", has_pwd=False),
            prompt_fn=self._make_prompt("allow_once", store=False, remember=False),
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["mode"], "allow_once")
        self.assertEqual(len(self.backend.list_targets()), 0)
        self.assertEqual(len(self.mem.list_credential_bindings()), 0)
        self.assertEqual(repr(seen_handles[0]), "<CredentialSecretHandle ***>")
        with self.assertRaises(Exception):
            seen_handles[0].secret_text_ephemeral()

    def test_03_first_time_enroll_allow_remember_and_subsequent_login(self) -> None:
        set_auto_fill_enabled(True, self.cfg_path)
        calls = {"prompt": 0, "fill": 0}

        def _prompt(**kw):
            calls["prompt"] += 1
            return self._make_prompt("allow_remember", store=True, remember=True)(**kw)

        def _fill(h, b, submit=False, **_kw):
            calls["fill"] += 1
            self.assertTrue(submit)
            self.assertEqual(h.username, "demo@example.test")
            self.assertEqual(h.secret_text_ephemeral(), self.secret_token)
            return {"ok": True, "username_filled": True, "password_filled": True, "submitted": True}

        # First-time enrollment.
        r1 = attempt_web_login(
            display_name="Demo App",
            url_hint="example-login.test",
            vault=self.vault,
            memory=self.mem,
            config_path=self.cfg_path,
            inspect_form_fn=lambda **_kw: _mock_form(),
            fill_login_fn=_fill,
            verify_login_fn=lambda **_kw: _mock_form("https://example-login.test/home", has_pwd=False),
            prompt_fn=_prompt,
        )
        self.assertTrue(r1["ok"])
        self.assertEqual(calls["prompt"], 1)
        self.assertEqual(len(self.backend.list_targets()), 1)

        # Future authorized visit skips prompt and pulls directly from vault.
        r2 = attempt_web_login(
            display_name="Demo App",
            url_hint="example-login.test",
            vault=self.vault,
            memory=self.mem,
            config_path=self.cfg_path,
            inspect_form_fn=lambda **_kw: _mock_form(),
            fill_login_fn=_fill,
            verify_login_fn=lambda **_kw: _mock_form("https://example-login.test/home", has_pwd=False),
            prompt_fn=_prompt,
        )
        self.assertTrue(r2["ok"])
        self.assertEqual(r2["mode"], "remembered")
        self.assertEqual(calls["prompt"], 1)
        self.assertEqual(calls["fill"], 2)

        # No password leakage in SQLite, audit logs, or return payloads.
        raw_db = (self.tmp_dir / "memory.sqlite").read_bytes()
        self.assertNotIn(self.secret_token.encode("utf-8"), raw_db)
        self.assertNotIn(self.secret_token, json.dumps(r1))
        self.assertNotIn(self.secret_token, json.dumps(r2))
        self.assertNotIn(self.secret_token, json.dumps(self.mem.list_audit(limit=20)))

    def test_04_wrong_desktop_exe_and_unexpected_web_domain(self) -> None:
        ok_exe, _ = window_reuse.verify_hwnd_identity(
            1234,
            r"C:\Program Files\Demo\demo.exe",
            actual_exe_path=r"C:\Temp\evil.exe",
        )
        self.assertFalse(ok_exe)
        ok_same, _ = window_reuse.verify_hwnd_identity(
            1234,
            r"C:\Program Files\Demo\demo.exe",
            actual_exe_path=r"c:\program files\demo\demo.exe",
        )
        self.assertTrue(ok_same)

        binding = {
            "exact_origin": "https://auth.example.test",
            "login_host": "auth.example.test",
            "approved_subdomains": ["login.example.test"],
        }
        self.assertTrue(url_matches_binding("https://auth.example.test/signin", binding)[0])
        self.assertTrue(url_matches_binding("https://login.example.test/signin", binding)[0])
        self.assertFalse(url_matches_binding("https://evil.example.test/signin", binding)[0])
        self.assertFalse(url_matches_binding("https://auth.example.test.evil.com/signin", binding)[0])
        self.assertFalse(url_matches_binding("http://auth.example.test/signin", binding)[0])

    def test_05_vault_unavailable_fails_closed_no_file_fallback(self) -> None:
        set_auto_fill_enabled(True, self.cfg_path)
        bad_vault = CredentialVaultService(backend=FakeVaultBackend(fail_unavailable=True))
        self.assertFalse(bad_vault.self_test()["ok"])
        res = attempt_web_login(
            display_name="Demo App",
            url_hint="example-login.test",
            vault=bad_vault,
            memory=self.mem,
            config_path=self.cfg_path,
            inspect_form_fn=lambda **_kw: _mock_form(),
            prompt_fn=self._make_prompt("allow_remember", store=True, remember=True),
        )
        self.assertFalse(res["ok"])
        self.assertEqual(res["reason"], "vault_unavailable")
        self.assertEqual(len(self.mem.list_credential_bindings()), 0)

    def test_06_revoked_missing_changed_form_and_high_risk(self) -> None:
        set_auto_fill_enabled(True, self.cfg_path)
        self.mem.upsert_credential_binding(
            binding_id="cred-revoked-01",
            target_kind="web",
            display_name="Demo App",
            exact_origin="https://example-login.test",
            login_host="example-login.test",
            form_fingerprint=compute_form_fingerprint("https://example-login.test", "#email", "#password", ["email", "password"]),
            vault_stored=True,
            remember_authorized=True,
        )
        # Missing secret in vault with allow_prompt=False.
        r_miss = attempt_web_login(
            display_name="Demo App",
            vault=self.vault,
            memory=self.mem,
            config_path=self.cfg_path,
            allow_prompt=False,
            inspect_form_fn=lambda **_kw: _mock_form(),
        )
        self.assertEqual(r_miss["reason"], "credential_not_found")

        # Changed form fingerprint stops auto-fill cleanly.
        r_chg = attempt_web_login(
            display_name="Demo App",
            vault=self.vault,
            memory=self.mem,
            config_path=self.cfg_path,
            allow_prompt=False,
            inspect_form_fn=lambda **_kw: _mock_form(fields=("email", "password", "unexpected_field")),
        )
        self.assertEqual(r_chg["reason"], "form_changed")

        # Revoked permission blocks auto-fill.
        self.mem.revoke_credential_permission("cred-revoked-01")
        r_rev = attempt_web_login(
            display_name="Demo App",
            vault=self.vault,
            memory=self.mem,
            config_path=self.cfg_path,
            allow_prompt=False,
            inspect_form_fn=lambda **_kw: _mock_form(),
        )
        self.assertEqual(r_rev["reason"], "permission_revoked")

        # High-risk banking target forces fresh confirmation (never remembers).
        ok_b, _ = self.mem.upsert_credential_binding(
            binding_id="cred-bank-01",
            target_kind="web",
            display_name="HDFC NetBanking",
            exact_origin="https://netbanking.hdfcbank.com",
            login_host="netbanking.hdfcbank.com",
            vault_stored=True,
            remember_authorized=True,
            risk_tier="high_risk",
        )
        self.assertTrue(ok_b)
        b_row = self.mem.get_credential_binding("cred-bank-01")
        self.assertFalse(b_row["remember_authorized"])  # type: ignore[index]
        dec = permission_policy.evaluate_credential_login_permission(b_row, auto_fill_enabled=True, high_risk=True)
        self.assertTrue(dec.requires_approval)

    def test_07_mfa_captcha_and_router_voice_block_intact(self) -> None:
        r_cap = attempt_web_login(
            display_name="Demo App",
            vault=self.vault,
            memory=self.mem,
            config_path=self.cfg_path,
            inspect_form_fn=lambda **_kw: _mock_form(captcha=True),
        )
        self.assertTrue(r_cap["needs_user"])
        self.assertEqual(r_cap["reason"], "captcha")

        r_mfa = attempt_web_login(
            display_name="Demo App",
            vault=self.vault,
            memory=self.mem,
            config_path=self.cfg_path,
            inspect_form_fn=lambda **_kw: _mock_form(has_pwd=False, mfa=True),
        )
        self.assertTrue(r_mfa["needs_user"])
        self.assertEqual(r_mfa["reason"], "mfa")

        # Spoken password refusal in router.py must remain 100% locked.
        rt = IntentRouter()
        intents = rt.route("my password is MOCK_VOICE_SECRET_42")
        self.assertEqual(intents[0].kind, "answer")
        self.assertNotIn("MOCK_VOICE_SECRET_42", intents[0].raw_text)

        # login_state verifier rejects persistent password wall.
        v_ok, _, _ = verification_engine.verify_step_output("login_state", {"ok": True, "url": "https://x.test", "has_password_field": True}, {})
        self.assertFalse(v_ok)

    def test_08_skill_registry_dashboard_and_vault_selftest(self) -> None:
        self.assertTrue(self.vault.self_test()["ok"])
        self.assertEqual(len(self.backend.list_targets()), 0)

        reg = skill_registry.build_default_registry()
        for nm in ("auth.status", "auth.revoke", "auth.login_bound"):
            self.assertIsNotNone(reg.get(nm))
        dec = permission_policy.classify_skill_permission("auth.login_bound", {"display_name": "ChatGPT"}, declared_tier="readonly")
        self.assertEqual(dec.tier, "financial_destructive")
        self.assertTrue(dec.requires_approval)

        # App registry exposes credential_binding_state without secrets.
        rows = app_registry.probe_app_capabilities()
        self.assertIn("credential_binding_state", rows[0])

        # Dashboard exposes metadata-only credential endpoints safely.
        self.mem.upsert_credential_binding(
            binding_id="cred-dash-01",
            target_kind="web",
            display_name="ChatGPT",
            exact_origin="https://auth.openai.com",
            login_host="auth.openai.com",
            vault_stored=True,
            remember_authorized=True,
        )
        srv, url, tok = create_dashboard_server(port=0, memory=self.mem)
        import threading
        import urllib.request

        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        base = url.split("/?t=")[0]
        try:
            with (
                mock.patch("local_agent.credential_vault.DEFAULT_VAULT_CONFIG_PATH", self.cfg_path),
                mock.patch("local_agent.dashboard.resources.probe_ollama_models_info", return_value={"ok": False, "installed": [], "loaded": []}),
            ):
                req = urllib.request.Request(f"{base}/api/status", headers={"X-Aero-Token": tok})
                with urllib.request.urlopen(req, timeout=5) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                self.assertIn("credentials", payload)
                self.assertNotIn(self.secret_token, json.dumps(payload))

                req_rev = urllib.request.Request(f"{base}/api/credentials/cred-dash-01/revoke", method="POST", headers={"X-Aero-Token": tok})
                with urllib.request.urlopen(req_rev, timeout=5) as resp:
                    rev_out = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(rev_out["ok"])
                self.assertTrue(self.mem.get_credential_binding("cred-dash-01")["disabled"])  # type: ignore[index]

                req_off = urllib.request.Request(f"{base}/api/credentials/autofill/disable", method="POST", headers={"X-Aero-Token": tok})
                with urllib.request.urlopen(req_off, timeout=5) as resp:
                    off_out = json.loads(resp.read().decode("utf-8"))
                self.assertFalse(off_out["auto_fill_enabled"])
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
