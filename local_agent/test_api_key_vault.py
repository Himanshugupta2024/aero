"""Offline unit tests for Windows Credential Manager API-key vault storage & migration."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_agent import api_key_vault, cli
from local_agent.brain import AeroBrain
from local_agent.credential_vault import CredentialSecretHandle, VaultError


class _FakeVault:
    def __init__(self, *, available: bool = True, fail_write_for: set[str] | None = None) -> None:
        self._available = available
        self._fail_write_for = fail_write_for or set()
        self.store: dict[str, tuple[str, bytes]] = {}

    def available(self) -> tuple[bool, str]:
        return (True, "ok") if self._available else (False, "no win32cred")

    def write_secret(self, target_name: str, username: str, secret_buf: bytes | bytearray) -> None:
        if username in self._fail_write_for:
            raise VaultError("simulated write failure")
        self.store[target_name] = (username, bytes(secret_buf))

    def read_secret(self, target_name: str) -> CredentialSecretHandle | None:
        item = self.store.get(target_name)
        if item is None:
            return None
        return CredentialSecretHandle(item[0], bytearray(item[1]))

    def delete_secret(self, target_name: str) -> bool:
        return self.store.pop(target_name, None) is not None

    def list_targets(self, prefix: str = "") -> list[str]:
        return sorted(k for k in self.store if k.startswith(prefix))


class TestApiKeyVault(unittest.TestCase):
    def _make_brain(self, td: str, environ: dict[str, str], vault: _FakeVault | None = None) -> AeroBrain:
        base = Path(td)
        return AeroBrain(env_path=base / ".env", config_path=base / "brain.json", environ=environ, vault_backend=vault)

    def test_write_read_delete_and_disallowed_names(self) -> None:
        vault = _FakeVault()
        dummy = "gsk_" + "TestVaultSecretKey12345678"
        target = api_key_vault.write_vault_key("GROQ_API_KEY", dummy, vault=vault)
        self.assertEqual(target, "Aero:v1:apikey:GROQ_API_KEY")
        self.assertEqual(api_key_vault.read_vault_key("GROQ_API_KEY", vault=vault), dummy)
        self.assertTrue(api_key_vault.delete_vault_key("GROQ_API_KEY", vault=vault))
        self.assertEqual(api_key_vault.read_vault_key("GROQ_API_KEY", vault=vault), "")

        for bad in ("PATH", "AWS_SECRET_ACCESS_KEY", "GITHUB_TOKEN", "SECRET_KEY"):
            with self.assertRaises(VaultError):
                api_key_vault.vault_target_for_env(bad)

    def test_brain_get_key_falls_back_to_vault_and_masks_status(self) -> None:
        vault = _FakeVault()
        dummy = "sk-or-" + "VaultFallbackDummyKey987654"
        api_key_vault.write_vault_key("OPENROUTER_API_KEY", dummy, vault=vault)
        with tempfile.TemporaryDirectory() as td:
            brain = self._make_brain(td, {}, vault=vault)
            self.assertEqual(brain.get_key("openrouter"), dummy)
            st = api_key_vault.vault_status(brain, vault=vault)
            self.assertTrue(st["available"])
            self.assertEqual(st["vault_keys"], ["OPENROUTER_API_KEY"])
            self.assertEqual(st["env_plaintext_keys"], [])
            self.assertNotIn(dummy, json.dumps(st))

    def test_migrate_verifies_readback_and_keeps_failed_keys_in_env(self) -> None:
        dummy_ok = "gsk_" + "MigrateOkDummyKey1234567890"
        dummy_fail = "AIza" + "MigrateFailDummyKey123456789"
        vault = _FakeVault(fail_write_for={"GEMINI_API_KEY"})
        with tempfile.TemporaryDirectory() as td:
            env_path = Path(td) / ".env"
            bak_path = Path(td) / ".env.bak"
            env_path.write_text(
                f"GROQ_API_KEY={dummy_ok}\nGEMINI_API_KEY={dummy_fail}\nUNRELATED_FLAG=1\n",
                encoding="utf-8",
            )
            bak_path.write_text("old-backup\n", encoding="utf-8")
            brain = self._make_brain(td, {}, vault=vault)

            res = api_key_vault.migrate_env_keys_to_vault(brain, vault=vault, purge_backups=True)
            self.assertFalse(res["ok"])
            self.assertEqual(res["migrated"], ["GROQ_API_KEY"])
            self.assertTrue(res["errors"])
            self.assertNotIn(dummy_ok, json.dumps(res))
            self.assertNotIn(dummy_fail, json.dumps(res))

            remaining = env_path.read_text(encoding="utf-8")
            self.assertNotIn("GROQ_API_KEY=", remaining)
            self.assertIn("GEMINI_API_KEY=", remaining)
            self.assertIn("UNRELATED_FLAG=1", remaining)
            # Backup must NOT be purged when migration had errors.
            self.assertTrue(bak_path.exists())

            # Now succeed for the remaining key and purge backup.
            vault._fail_write_for.clear()
            res2 = api_key_vault.migrate_env_keys_to_vault(brain, vault=vault, purge_backups=True)
            self.assertTrue(res2["ok"])
            self.assertEqual(res2["migrated"], ["GEMINI_API_KEY"])
            self.assertEqual(res2["purged_backups"], [".env.bak"])
            self.assertFalse(bak_path.exists())
            self.assertNotIn("GEMINI_API_KEY=", env_path.read_text(encoding="utf-8"))
            self.assertEqual(brain.get_key("groq"), dummy_ok)
            self.assertEqual(brain.get_key("gemini"), dummy_fail)

    def test_cli_vault_status_and_migrate_json(self) -> None:
        vault = _FakeVault()
        dummy = "sk-" + "CliVaultOpenAiDummyKey12345"
        with tempfile.TemporaryDirectory() as td:
            env_path = Path(td) / ".env"
            env_path.write_text(f"OPENAI_API_KEY={dummy}\n", encoding="utf-8")
            brain = self._make_brain(td, {}, vault=vault)
            with (
                mock.patch("local_agent.cli._make_brain", return_value=brain),
                mock.patch("local_agent.api_key_vault.WindowsCredentialVault", return_value=vault),
            ):
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    rc = cli.main(["brain", "vault-status", "--json"])
                self.assertEqual(rc, 0)
                st = json.loads(out.getvalue())
                self.assertEqual(st["data"]["env_plaintext_keys"], ["OPENAI_API_KEY"])
                self.assertNotIn(dummy, out.getvalue())

                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    rc = cli.main(["brain", "vault-migrate", "--json"])
                self.assertEqual(rc, 0)
                mig = json.loads(out.getvalue())
                self.assertTrue(mig["ok"])
                self.assertEqual(mig["data"]["migrated"], ["OPENAI_API_KEY"])
                self.assertNotIn(dummy, out.getvalue())


if __name__ == "__main__":
    unittest.main()
