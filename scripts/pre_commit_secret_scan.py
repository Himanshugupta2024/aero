#!/usr/bin/env python3
"""Zero-dependency pre-commit secret and PII scanner for Aero.

Scans staged git additions (`git diff --cached --unified=0`) and blocks
commits containing likely API keys, tokens, private keys, personal paths,
emails, or phone numbers. Values are always masked to the first 4 characters.

Add `# secret-scan: allow` on a line only for verified synthetic fixtures.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("openrouter_key", re.compile(r"\bsk-or-v1-[0-9a-fA-F]{16,}\b")),
    ("sk_key", re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}\b")),
    ("groq_key", re.compile(r"\bgsk_[A-Za-z0-9_\-]{16,}\b")),
    ("gemini_key", re.compile(r"\bAIza[A-Za-z0-9_\-]{16,}\b")),
    ("github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{16,}\b")),
    ("aws_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("bearer_token", re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{16,}", re.I)),
    ("private_key", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    ("kv_secret", re.compile(r"(?i)\b(?:api_key|secret|token|password)\s*[:=]\s*['\"]([A-Za-z0-9_\-./+=]{12,})['\"]")),
    ("windows_user_path", re.compile(r"C:\\\\?Users\\\\?(?!User\b|Demo\b|username\b|<user>\b|YourName\b)[A-Za-z0-9._\-]+", re.I)),
    ("indian_phone", re.compile(r"(?:\+91[\-\s]?)?\b[6-9]\d{9}\b")),
    ("email", re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")),
    ("resume_filename", re.compile(r"\b[A-Za-z0-9_\-]*(?:resume|cv)[A-Za-z0-9_\-]*\.(?:pdf|docx?)\b", re.I)),
]

IGNORED_PATHS = {
    ".gitleaks.toml",
    "scripts/pre_commit_secret_scan.py",
    ".env.example",
}

SYNTHETIC_MARKERS = (
    "secret-scan: allow",
    "dummy",
    "fake",
    "test",
    "sample",
    "placeholder",
    "example",
    "redacted",
    "mock",
    "stub",
    "your_",
    "changeme",
    "replace_me",
    "9000000000",
    "9876543210",
    "@example.com",
    "@x.com",
    "@acme",
    "@beta",
    "@realcorp",
)


def mask(value: str) -> str:
    return (value[:4] + "****") if len(value) > 4 else "****"


def is_synthetic(value: str, line: str) -> bool:
    vl = value.lower()
    ll = line.lower()
    if "secret-scan: allow" in ll:
        return True
    if any(m in vl for m in SYNTHETIC_MARKERS):
        return True
    if any(m in ll for m in ("example", "dummy", "fake", "placeholder", "redacted", "scrub_secrets")):
        return True
    if len(set(re.sub(r"[^a-z0-9]", "", vl))) <= 3:
        return True
    return False


def scan_diff(diff_text: str) -> list[tuple[str, str, str]]:
    """Return list of (file, rule_name, masked_value)."""
    findings: list[tuple[str, str, str]] = []
    cur_file = ""
    for line in diff_text.splitlines():
        if line.startswith("+++ b/"):
            cur_file = line[6:].strip()
            continue
        if not line.startswith("+") or line.startswith("+++"):
            continue
        if cur_file in IGNORED_PATHS:
            continue
        content = line[1:]
        for rule_name, rx in PATTERNS:
            for match in rx.finditer(content):
                val = match.group(1) if rule_name == "kv_secret" else match.group(0)
                if rule_name == "email" and val.lower().endswith((".png", ".jpg", ".py", ".md", ".json")):
                    continue
                if rule_name in ("sk_key", "openrouter_key", "groq_key", "gemini_key", "github_token", "aws_key"):
                    # Strict for real-length keys even inside tests.
                    if is_synthetic(val, content) and len(val) < 38:
                        continue
                elif is_synthetic(val, content):
                    continue
                findings.append((cur_file, rule_name, mask(val)))
    return findings


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    try:
        diff = subprocess.check_output(
            ["git", "-C", str(repo_root), "diff", "--cached", "--unified=0", "--no-color"],
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except Exception as exc:
        print(f"[secret-scan] failed to inspect staged diff: {exc}", file=sys.stderr)
        return 1

    if not diff.strip():
        return 0

    findings = scan_diff(diff)
    if not findings:
        return 0

    print("[secret-scan] COMMIT BLOCKED — possible secret or personal data in staged changes:", file=sys.stderr)
    for path, rule, masked in findings:
        print(f"  - {path}: {rule} ({masked})", file=sys.stderr)
    print(
        "[secret-scan] Remove the value (or add `# secret-scan: allow` ONLY for verified synthetic fixtures).",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
