"""Platform-specific execution adapters for Aero's Automatic Job Application Engine.

Honesty & compliance contract:
- NaukriNeoAdapter: official Naukri NEO integration hook ONLY. Never imitates private endpoints.
- LinkedInAuthorizedAdapter: official LinkedIn partner API ONLY. Zero bots/scraping/automation.
- IndeedAuthorizedAdapter: official Indeed Apply integration ONLY. Zero external browser bots.
- CompanyCareerPortalAdapter: submits ONLY when portal explicitly permits automation, runs
  CAPTCHA/OTP/MFA checks before/during execution, and never fakes confirmation.
- RecruiterEmailAdapter: single-recipient personalized application via authorized Gmail API or
  TLS SMTP (credentials strictly from env — never written to disk/DB/logs).

Lifecycle distinction:
- prepared  : tailored ATS resume, cover letter, and verified answers generated locally
- submitted : accepted by portal API / SMTP relay / Gmail API
- delivered : explicit delivery confirmation returned (no bounce / delivery receipt)
- confirmed : portal confirmation ID/receipt URL/text OR Sent-folder message ID verified
"""

from __future__ import annotations

import os
import smtplib
import ssl
from dataclasses import dataclass, field
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Callable

from .audit import _KV_SECRET_RE
from .brain import scrub_secrets
from .email_drafter import _OUTBOUND_SECRET_RE, verify_recipient, verify_sent_evidence
from .job_assistant import check_portal_security_block, verify_submission_evidence
from .memory import is_sensitive_memory


@dataclass
class AdapterResult:
    ok: bool
    state: str  # submitted | delivered | confirmed | failed | blocked_policy | blocked_security
    channel: str
    confirmation_id: str = ""
    message_id: str = ""
    error: str = ""
    delivery_verified: bool = False
    requires_manual_action: bool = False
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "state": self.state,
            "channel": self.channel,
            "confirmation_id": self.confirmation_id,
            "message_id": self.message_id,
            "error": self.error,
            "delivery_verified": self.delivery_verified,
            "requires_manual_action": self.requires_manual_action,
            "evidence": dict(self.evidence),
        }


class BaseChannelAdapter:
    channel: str = "base"

    def capability_status(self) -> dict[str, Any]:
        return {"channel": self.channel, "available": False, "authorized": False, "note": "Not configured."}

    def submit(
        self,
        job: dict[str, Any],
        package: dict[str, Any],
        *,
        standing_auth_enabled: bool = False,
        official_api_authorized: bool = False,
    ) -> AdapterResult:
        return AdapterResult(
            ok=False,
            state="blocked_policy",
            channel=self.channel,
            error="Base adapter does not execute submissions.",
            requires_manual_action=True,
        )


def _submit_official_partner(
    *,
    channel: str,
    platform_label: str,
    client: Any,
    env_keys: tuple[str, ...],
    environ: dict[str, str] | None,
    job: dict[str, Any],
    package: dict[str, Any],
    standing_auth_enabled: bool,
    official_api_authorized: bool,
) -> AdapterResult:
    """Shared fail-closed flow for official partner APIs (Naukri NEO, LinkedIn, Indeed)."""
    if not standing_auth_enabled:
        return AdapterResult(
            ok=False,
            state="blocked_policy",
            channel=channel,
            error=f"Standing AutoApply authorization is disabled for {platform_label}.",
            requires_manual_action=True,
        )
    if not official_api_authorized:
        return AdapterResult(
            ok=False,
            state="blocked_policy",
            channel=channel,
            error=f"{platform_label} automated submission blocked: no official partner API authorization enabled (unauthorized bots/scraping prohibited).",
            requires_manual_action=True,
        )
    env = os.environ if environ is None else environ
    env_ready = all(bool((env.get(k) or "").strip()) for k in env_keys)
    if client is None:
        return AdapterResult(
            ok=False,
            state="blocked_policy",
            channel=channel,
            error=(
                f"{platform_label} official API credentials detected, but no integration client is wired yet."
                if env_ready
                else f"{platform_label} official integration unavailable (missing: {', '.join(env_keys)}). Manual submission required."
            ),
            requires_manual_action=True,
            evidence={"env_ready": env_ready, "missing_env": [k for k in env_keys if not (env.get(k) or "").strip()]},
        )

    sec = check_portal_security_block(str(job.get("description") or ""))
    if sec["blocked"]:
        return AdapterResult(
            ok=False,
            state="blocked_security",
            channel=channel,
            error=sec["message"],
            requires_manual_action=True,
            evidence={"challenge": sec["challenge"]},
        )

    payload = {
        "job_url": str(job.get("url") or ""),
        "title": str(job.get("title") or ""),
        "company": str(job.get("company") or ""),
        "resume_path": str(package.get("selected_resume") or package.get("ats_resume_path") or ""),
        "resume_version": str(package.get("resume_version") or ""),
        "cover_letter": str(package.get("cover_letter") or ""),
        "answers": dict(package.get("answers") or {}),
    }
    try:
        resp = client.submit_application(payload)
    except Exception as exc:
        return AdapterResult(
            ok=False,
            state="failed",
            channel=channel,
            error=scrub_secrets(f"{platform_label} API error: {type(exc).__name__}: {exc}")[:260],
        )

    if not isinstance(resp, dict):
        return AdapterResult(ok=False, state="failed", channel=channel, error=f"{platform_label} returned non-dict response.")
    if resp.get("security_challenge") or check_portal_security_block(str(resp.get("message") or ""))["blocked"]:
        return AdapterResult(
            ok=False,
            state="blocked_security",
            channel=channel,
            error=f"{platform_label} requested OTP/CAPTCHA/MFA — stopped for manual completion.",
            requires_manual_action=True,
        )
    if not resp.get("ok"):
        return AdapterResult(
            ok=False,
            state="failed",
            channel=channel,
            error=scrub_secrets(str(resp.get("error") or f"{platform_label} rejected application."))[:260],
        )

    cid = str(resp.get("confirmation_id") or "").strip()
    curl = str(resp.get("confirmation_url") or "").strip()
    ctxt = str(resp.get("confirmation_text") or resp.get("message") or "").strip()
    ver = verify_submission_evidence(
        user_approved=True,
        confirmation_id=cid,
        confirmation_url=curl,
        confirmation_text=ctxt,
    )
    delivered = bool(resp.get("delivered"))
    state = "confirmed" if ver.get("verified_submitted") else ("delivered" if delivered else "submitted")
    return AdapterResult(
        ok=True,
        state=state,
        channel=channel,
        confirmation_id=cid[:120],
        delivery_verified=bool(delivered or ver.get("verified_submitted")),
        evidence={"verified": bool(ver.get("verified_submitted")), "confirmation_url": curl[:300]},
    )


class NaukriNeoAdapter(BaseChannelAdapter):
    """Official Naukri NEO API adapter hook (never imitates Naukri's private endpoints)."""

    channel = "naukri_neo_official"
    ENV_KEYS = ("NAUKRI_NEO_API_ENDPOINT", "NAUKRI_NEO_API_KEY")

    def __init__(self, *, official_client: Any = None, environ: dict[str, str] | None = None) -> None:
        self._client = official_client
        self._environ = environ

    def capability_status(self) -> dict[str, Any]:
        env = os.environ if self._environ is None else self._environ
        ready = bool(self._client is not None or all((env.get(k) or "").strip() for k in self.ENV_KEYS))
        return {
            "channel": self.channel,
            "available": ready,
            "authorized": bool(self._client is not None),
            "note": (
                "Official Naukri NEO client attached."
                if self._client is not None
                else "Official Naukri NEO integration not configured (no private-system imitation)."
            ),
        }

    def submit(
        self,
        job: dict[str, Any],
        package: dict[str, Any],
        *,
        standing_auth_enabled: bool = False,
        official_api_authorized: bool = False,
    ) -> AdapterResult:
        return _submit_official_partner(
            channel=self.channel,
            platform_label="Naukri NEO",
            client=self._client,
            env_keys=self.ENV_KEYS,
            environ=self._environ,
            job=job,
            package=package,
            standing_auth_enabled=standing_auth_enabled,
            official_api_authorized=official_api_authorized,
        )


class LinkedInAuthorizedAdapter(BaseChannelAdapter):
    """Official LinkedIn partner integration ONLY (zero bots, scraping, or account automation)."""

    channel = "linkedin_official_api"
    ENV_KEYS = ("LINKEDIN_PARTNER_TOKEN", "LINKEDIN_APPLY_ENDPOINT")

    def __init__(self, *, official_client: Any = None, environ: dict[str, str] | None = None) -> None:
        self._client = official_client
        self._environ = environ

    def capability_status(self) -> dict[str, Any]:
        env = os.environ if self._environ is None else self._environ
        ready = bool(self._client is not None or all((env.get(k) or "").strip() for k in self.ENV_KEYS))
        return {
            "channel": self.channel,
            "available": ready,
            "authorized": bool(self._client is not None),
            "note": (
                "Authorized LinkedIn partner client attached."
                if self._client is not None
                else "LinkedIn unauthorized bots/scraping blocked — official partner authorization required."
            ),
        }

    def submit(
        self,
        job: dict[str, Any],
        package: dict[str, Any],
        *,
        standing_auth_enabled: bool = False,
        official_api_authorized: bool = False,
    ) -> AdapterResult:
        return _submit_official_partner(
            channel=self.channel,
            platform_label="LinkedIn",
            client=self._client,
            env_keys=self.ENV_KEYS,
            environ=self._environ,
            job=job,
            package=package,
            standing_auth_enabled=standing_auth_enabled,
            official_api_authorized=official_api_authorized,
        )


class IndeedAuthorizedAdapter(BaseChannelAdapter):
    """Official Indeed integration ONLY (zero external submission bots)."""

    channel = "indeed_official_api"
    ENV_KEYS = ("INDEED_API_TOKEN", "INDEED_APPLY_ENDPOINT")

    def __init__(self, *, official_client: Any = None, environ: dict[str, str] | None = None) -> None:
        self._client = official_client
        self._environ = environ

    def capability_status(self) -> dict[str, Any]:
        env = os.environ if self._environ is None else self._environ
        ready = bool(self._client is not None or all((env.get(k) or "").strip() for k in self.ENV_KEYS))
        return {
            "channel": self.channel,
            "available": ready,
            "authorized": bool(self._client is not None),
            "note": (
                "Authorized Indeed integration client attached."
                if self._client is not None
                else "Indeed external submission bots blocked — official Indeed integration required."
            ),
        }

    def submit(
        self,
        job: dict[str, Any],
        package: dict[str, Any],
        *,
        standing_auth_enabled: bool = False,
        official_api_authorized: bool = False,
    ) -> AdapterResult:
        return _submit_official_partner(
            channel=self.channel,
            platform_label="Indeed",
            client=self._client,
            env_keys=self.ENV_KEYS,
            environ=self._environ,
            job=job,
            package=package,
            standing_auth_enabled=standing_auth_enabled,
            official_api_authorized=official_api_authorized,
        )


class CompanyCareerPortalAdapter(BaseChannelAdapter):
    """Permitted employer career portal adapter (structured API / authorized automation only)."""

    channel = "company_career_page"

    def __init__(self, *, portal_client: Any = None) -> None:
        self._client = portal_client

    def capability_status(self) -> dict[str, Any]:
        return {
            "channel": self.channel,
            "available": bool(self._client is not None),
            "authorized": bool(self._client is not None),
            "note": (
                "Employer portal submission client ready (automation_permitted + CAPTCHA/OTP checks enforced)."
                if self._client is not None
                else "No portal automation client attached — prepares tailored package for manual portal upload."
            ),
        }

    def submit(
        self,
        job: dict[str, Any],
        package: dict[str, Any],
        *,
        standing_auth_enabled: bool = False,
        official_api_authorized: bool = False,
    ) -> AdapterResult:
        if not standing_auth_enabled:
            return AdapterResult(
                ok=False,
                state="blocked_policy",
                channel=self.channel,
                error="Standing AutoApply authorization is disabled.",
                requires_manual_action=True,
            )
        if not bool(job.get("automation_permitted")):
            return AdapterResult(
                ok=False,
                state="blocked_policy",
                channel=self.channel,
                error="Portal does not permit automated submission — review and submit manually.",
                requires_manual_action=True,
            )
        sec_pre = check_portal_security_block(f"{job.get('description') or ''} {job.get('portal_page_text') or ''}")
        if sec_pre["blocked"]:
            return AdapterResult(
                ok=False,
                state="blocked_security",
                channel=self.channel,
                error=sec_pre["message"],
                requires_manual_action=True,
                evidence={"challenge": sec_pre["challenge"]},
            )
        if self._client is None:
            return AdapterResult(
                ok=False,
                state="blocked_policy",
                channel=self.channel,
                error="No authorized career-portal API client configured for this employer.",
                requires_manual_action=True,
            )

        payload = {
            "url": str(job.get("url") or ""),
            "title": str(job.get("title") or ""),
            "company": str(job.get("company") or ""),
            "resume_path": str(package.get("selected_resume") or package.get("ats_resume_path") or ""),
            "resume_version": str(package.get("resume_version") or ""),
            "cover_letter": str(package.get("cover_letter") or ""),
            "answers": dict(package.get("answers") or {}),
        }
        try:
            resp = self._client.submit_application(payload)
        except Exception as exc:
            return AdapterResult(
                ok=False,
                state="failed",
                channel=self.channel,
                error=scrub_secrets(f"Career portal submission error: {type(exc).__name__}: {exc}")[:260],
            )
        if not isinstance(resp, dict):
            return AdapterResult(ok=False, state="failed", channel=self.channel, error="Portal returned invalid response.")
        if resp.get("security_challenge") or check_portal_security_block(str(resp.get("message") or ""))["blocked"]:
            return AdapterResult(
                ok=False,
                state="blocked_security",
                channel=self.channel,
                error="Portal presented OTP/CAPTCHA/MFA — stopped immediately (never bypassed).",
                requires_manual_action=True,
            )
        if not resp.get("ok"):
            return AdapterResult(
                ok=False,
                state="failed",
                channel=self.channel,
                error=scrub_secrets(str(resp.get("error") or "Portal rejected application."))[:260],
            )

        cid = str(resp.get("confirmation_id") or "").strip()
        curl = str(resp.get("confirmation_url") or "").strip()
        ctxt = str(resp.get("confirmation_text") or resp.get("message") or "").strip()
        ver = verify_submission_evidence(
            user_approved=True,
            confirmation_id=cid,
            confirmation_url=curl,
            confirmation_text=ctxt,
        )
        delivered = bool(resp.get("delivered"))
        state = "confirmed" if ver.get("verified_submitted") else ("delivered" if delivered else "submitted")
        return AdapterResult(
            ok=True,
            state=state,
            channel=self.channel,
            confirmation_id=cid[:120],
            delivery_verified=bool(delivered or ver.get("verified_submitted")),
            evidence={"verified": bool(ver.get("verified_submitted")), "confirmation_url": curl[:300]},
        )


def _default_smtp_send(
    *,
    host: str,
    port: int,
    user: str,
    password: str,
    to_addr: str,
    subject: str,
    body: str,
    attachment_path: str = "",
) -> dict[str, Any]:
    """Send one TLS-encrypted email via stdlib smtplib (credentials stay in memory only)."""
    msg = EmailMessage()
    msg["From"] = user
    msg["To"] = to_addr
    msg["Subject"] = subject
    msg.set_content(body)
    if attachment_path:
        ap = Path(attachment_path)
        if ap.is_file() and ap.suffix.lower() in {".pdf", ".doc", ".docx", ".md"} and ap.stat().st_size <= 5 * 1024 * 1024:
            maintype, subtype = ("application", "pdf") if ap.suffix.lower() == ".pdf" else ("application", "octet-stream")
            msg.add_attachment(ap.read_bytes(), maintype=maintype, subtype=subtype, filename=ap.name)
    ctx = ssl.create_default_context()
    with smtplib.SMTP_SSL(host, int(port), timeout=20, context=ctx) as srv:
        srv.login(user, password)
        refused = srv.send_message(msg)
    if refused:
        return {"ok": False, "error": f"SMTP refused recipient: {list(refused.keys())}"}
    return {"ok": True, "id": str(msg.get("Message-ID") or "").strip(), "delivered": False}


class RecruiterEmailAdapter(BaseChannelAdapter):
    """Authorized single-recipient recruiter email adapter gated by standing authorization."""

    channel = "recruiter_email"
    ENV_KEYS = ("AERO_SMTP_HOST", "AERO_SMTP_USER", "AERO_SMTP_PASSWORD")

    def __init__(
        self,
        *,
        email_client: Any = None,
        smtp_sender: Callable[..., dict[str, Any]] | None = None,
        environ: dict[str, str] | None = None,
    ) -> None:
        self._client = email_client
        self._smtp_sender = smtp_sender
        self._environ = environ

    def capability_status(self) -> dict[str, Any]:
        env = os.environ if self._environ is None else self._environ
        smtp_ready = all(bool((env.get(k) or "").strip()) for k in self.ENV_KEYS)
        ready = bool(self._client is not None or self._smtp_sender is not None or smtp_ready)
        return {
            "channel": self.channel,
            "available": ready,
            "authorized": ready,
            "mode": "client" if self._client is not None else ("smtp_tls" if (self._smtp_sender is not None or smtp_ready) else "not_configured"),
            "missing_env": [] if ready else list(self.ENV_KEYS),
            "note": (
                "Authorized recruiter email sender configured (standing policy controls autonomous send)."
                if ready
                else "No authorized email integration configured (set AERO_SMTP_HOST/USER/PASSWORD or attach Gmail OAuth client)."
            ),
        }

    def submit(
        self,
        job: dict[str, Any],
        package: dict[str, Any],
        *,
        standing_auth_enabled: bool = False,
        official_api_authorized: bool = False,
    ) -> AdapterResult:
        if not standing_auth_enabled:
            return AdapterResult(
                ok=False,
                state="blocked_policy",
                channel=self.channel,
                error="Standing AutoApply authorization is disabled for recruiter emails.",
                requires_manual_action=True,
            )
        raw_to = str(job.get("recruiter_email") or package.get("recruiter_email") or "").strip()
        if any(sep in raw_to for sep in (",", ";")):
            return AdapterResult(
                ok=False,
                state="blocked_policy",
                channel=self.channel,
                error="Bulk unsolicited email blocked — exactly one recruiter recipient allowed.",
            )
        v_rec = verify_recipient(raw_to)
        if not v_rec.get("ok"):
            return AdapterResult(ok=False, state="failed", channel=self.channel, error=str(v_rec.get("error") or "Invalid recipient."))

        subject = str(package.get("email_subject") or f"Application for {job.get('title') or 'Open Role'}").strip()[:140]
        body = str(package.get("email_body") or package.get("cover_letter") or "").strip()[:4000]
        combined = f"{subject} {body}"
        if is_sensitive_memory("", combined) or _KV_SECRET_RE.search(combined) or _OUTBOUND_SECRET_RE.search(combined):
            return AdapterResult(
                ok=False,
                state="blocked_security",
                channel=self.channel,
                error="Refused to send secrets, passwords, OTPs, or API keys in application email.",
            )
        att_path = str(package.get("selected_resume") or package.get("ats_resume_path") or "").strip()
        env = os.environ if self._environ is None else self._environ
        try:
            if self._client is not None:
                resp = self._client.send_message(to=v_rec["email"], subject=subject, body=body, attachment_path=att_path)
            else:
                host = (env.get("AERO_SMTP_HOST") or "").strip()
                user = (env.get("AERO_SMTP_USER") or "").strip()
                pw = (env.get("AERO_SMTP_PASSWORD") or "").strip()
                port = int((env.get("AERO_SMTP_PORT") or "465").strip() or "465")
                if self._smtp_sender is None and not (host and user and pw):
                    return AdapterResult(
                        ok=False,
                        state="blocked_policy",
                        channel=self.channel,
                        error="Recruiter email integration not configured (missing AERO_SMTP_HOST/USER/PASSWORD).",
                        requires_manual_action=True,
                    )
                sender = self._smtp_sender or _default_smtp_send
                resp = sender(
                    host=host or "mock.smtp",
                    port=port,
                    user=user or "candidate@example.com",
                    password=pw,
                    to_addr=v_rec["email"],
                    subject=subject,
                    body=body,
                    attachment_path=att_path,
                )
        except Exception as exc:
            return AdapterResult(
                ok=False,
                state="failed",
                channel=self.channel,
                error=scrub_secrets(f"Email send failed: {type(exc).__name__}")[:240],
            )

        if not isinstance(resp, dict) or not resp.get("ok"):
            return AdapterResult(
                ok=False,
                state="failed",
                channel=self.channel,
                error=scrub_secrets(str((resp or {}).get("error") if isinstance(resp, dict) else "Email provider returned error."))[:240],
            )
        mid = str(resp.get("id") or resp.get("message_id") or "").strip()
        sent_ids = list(resp.get("sent_folder_ids") or ())
        sent_log = str(resp.get("sent_log_text") or "")
        ver = verify_sent_evidence(user_approved=True, message_id=mid, sent_folder_ids=sent_ids, sent_log_text=sent_log)
        delivered = bool(resp.get("delivered"))
        if ver.get("verified_sent"):
            state = "confirmed"
        elif delivered:
            state = "delivered"
        else:
            state = "submitted"
        return AdapterResult(
            ok=True,
            state=state,
            channel=self.channel,
            message_id=mid[:160],
            confirmation_id=mid[:120],
            delivery_verified=bool(delivered or ver.get("verified_sent")),
            evidence={"to": v_rec["email"], "verified_sent": bool(ver.get("verified_sent")), "attachment": Path(att_path).name if att_path else ""},
        )


def build_default_adapters(
    *,
    naukri_client: Any = None,
    linkedin_client: Any = None,
    indeed_client: Any = None,
    portal_client: Any = None,
    email_client: Any = None,
    smtp_sender: Callable[..., dict[str, Any]] | None = None,
    environ: dict[str, str] | None = None,
) -> dict[str, BaseChannelAdapter]:
    return {
        "naukri_neo_official": NaukriNeoAdapter(official_client=naukri_client, environ=environ),
        "linkedin_official_api": LinkedInAuthorizedAdapter(official_client=linkedin_client, environ=environ),
        "indeed_official_api": IndeedAuthorizedAdapter(official_client=indeed_client, environ=environ),
        "company_career_page": CompanyCareerPortalAdapter(portal_client=portal_client),
        "recruiter_email": RecruiterEmailAdapter(email_client=email_client, smtp_sender=smtp_sender, environ=environ),
    }
