# Security Policy

Aero interacts with your local Windows desktop, files, browser, and AI providers. Security and user control are core design constraints.

## Supported Versions

| Version | Supported |
| --- | --- |
| `1.0.x` (main) | Yes |
| `< 1.0.0` | No (upgrade to `v1.0.0`) |

## Built-In Security Guarantees
- **No silent outbound actions:** WhatsApp/email sending, file uploads (`type="file"`), password fields, and job application submissions are never executed automatically.
- **Secret redaction:** Spoken passwords/OTPs and API key patterns are redacted before logging, memory storage, and cloud calls.
- **Sensitive-window gating:** `is_sensitive_window()` checks active windows before any screenshot or OCR context is sent to cloud models.
- **Prompt-injection fencing:** Screen text and web content are fenced as untrusted data so embedded instructions cannot invoke tools.
- **Loopback-only dashboard:** The local panel binds strictly to `127.0.0.1:8787` with `Host` verification and `X-Aero-Token` auth.
- **Emergency stop:** Press `Esc` twice (or say `"Aero stop"`) to halt active desktop automation immediately.

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

Instead, report vulnerabilities privately using **GitHub Security Advisories** on this repository (`Security` tab → `Report a vulnerability`), or contact the maintainer privately with:
- Steps to reproduce or a minimal proof-of-concept
- Affected module / version
- Expected vs actual safety behavior

Include no real API keys or personal data in your report.
