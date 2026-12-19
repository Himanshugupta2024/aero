"""Bound, fail-closed Web login orchestrator using Windows Credential Manager.

Phase 1+2 scope: verified HTTPS web logins via loopback Chrome CDP.
Desktop app password auto-typing is intentionally deferred (manual unlock handoff)
until UIA control-level verification is added and approved.

Security guarantees:
- Passwords never enter LLM prompts, voice transcripts, mission params, artifacts, or logs.
- Separate consent flags for vault storage vs remembered automatic login.
- Exact HTTPS origin + approved subdomain list + form fingerprint binding.
- High-risk targets (banking, payments, password managers, 2FA/recovery) require fresh confirmation.
- OTP/MFA/CAPTCHA challenges always pause cleanly for manual user completion.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

from . import cdp_client, permission_policy, verification_engine
from .credential_prompt import CredentialPromptResult, prompt_credential_local
from .credential_vault import (
    CredentialSecretHandle,
    CredentialVaultService,
    VaultBindingError,
    VaultError,
    VaultUnavailableError,
    compute_form_fingerprint,
    is_high_risk_target,
    load_auto_fill_enabled,
    new_binding_id,
    url_matches_binding,
    validate_web_binding,
)
from .memory import MemoryStore

PromptFn = Callable[..., CredentialPromptResult]
InspectFormFn = Callable[..., dict[str, Any]]
FillLoginFn = Callable[..., dict[str, Any]]
VerifyLoginFn = Callable[..., dict[str, Any]]


def _origin_of(url: str) -> tuple[str, str]:
    p = urlparse(str(url or "").strip())
    scheme = (p.scheme or "").lower()
    host = (p.hostname or "").lower().rstrip(".")
    port_s = f":{p.port}" if p.port else ""
    if not scheme or not host:
        return "", ""
    return f"{scheme}://{host}{port_s}", host


def _log_auth_audit(
    memory: MemoryStore | None,
    *,
    display_name: str,
    target_desc: str,
    action: str,
    ok: bool,
    detail: str,
) -> None:
    if memory is None:
        return
    try:
        memory.log_audit(
            source="credential_login",
            action=action,
            target=f"{display_name} ({target_desc})"[:120],
            permission="sensitive",
            ok=ok,
            verifier="login_state",
            detail=detail[:240],
        )
    except Exception:
        pass


def attempt_web_login(
    *,
    display_name: str,
    url_hint: str = "",
    approved_subdomains: list[str] | tuple[str, ...] | None = None,
    port: int = cdp_client.DEFAULT_CDP_PORT,
    vault: CredentialVaultService | None = None,
    memory: MemoryStore | None = None,
    config_path: Path | None = None,
    allow_prompt: bool = True,
    prefer_gui_prompt: bool = True,
    allow_loopback_test: bool = False,
    inspect_form_fn: InspectFormFn | None = None,
    fill_login_fn: FillLoginFn | None = None,
    verify_login_fn: VerifyLoginFn | None = None,
    prompt_fn: PromptFn | None = None,
) -> dict[str, Any]:
    """Run the 9-step verified web login flow without ever exposing secret values."""
    vsvc = vault or CredentialVaultService()
    mem = memory or MemoryStore()
    inspector = inspect_form_fn or cdp_client.inspect_login_form
    filler = fill_login_fn or cdp_client.fill_verified_login_via_vault
    verifier = verify_login_fn or cdp_client.inspect_login_form
    prompter = prompt_fn or prompt_credential_local

    # 1) Inspect live browser tab / login form.
    probe = inspector(url_hint=url_hint, port=port)
    if not probe.get("ok"):
        return {"ok": False, "reason": "cdp_unavailable", "error": str(probe.get("error") or "CDP unavailable.")}
    if probe.get("captcha"):
        _log_auth_audit(mem, display_name=display_name, target_desc=url_hint, action="credential_login", ok=False, detail="Paused: CAPTCHA detected.")
        return {"ok": False, "needs_user": True, "reason": "captcha", "error": "CAPTCHA detected — complete it manually."}
    if probe.get("mfa_challenge"):
        _log_auth_audit(mem, display_name=display_name, target_desc=url_hint, action="credential_login", ok=False, detail="Paused: OTP/MFA challenge detected.")
        return {"ok": False, "needs_user": True, "reason": "mfa", "error": "OTP/MFA challenge detected — complete verification manually."}
    if not probe.get("has_password_field"):
        return {"ok": True, "already_authenticated": True, "url": str(probe.get("url") or ""), "message": "No login form detected."}

    live_url = str(probe.get("url") or "")
    live_origin, live_host = _origin_of(live_url)
    action_origin = str(probe.get("form_action_origin") or live_origin)
    live_fp = str(probe.get("form_fingerprint") or "") or compute_form_fingerprint(
        action_origin,
        str(probe.get("username_selector") or ""),
        str(probe.get("password_selector") or ""),
        list(probe.get("field_names") or ()),
    )

    try:
        norm_origin, norm_login_host, norm_subs = validate_web_binding(
            live_origin,
            live_host,
            approved_subdomains,
            allow_loopback_test=allow_loopback_test,
        )
    except VaultBindingError as exc:
        _log_auth_audit(mem, display_name=display_name, target_desc=live_origin, action="credential_login", ok=False, detail=f"Invalid origin: {exc}")
        return {"ok": False, "reason": "invalid_origin", "error": str(exc)}

    high_risk = is_high_risk_target(display_name=display_name, url_or_origin=norm_origin)
    auto_fill_on = load_auto_fill_enabled(config_path)

    # 2) Lookup existing exact metadata binding (include disabled so revoked permissions block explicitly).
    binding = mem.find_web_credential_binding(live_url, include_disabled=True)
    if binding is not None:
        url_ok, url_why = url_matches_binding(live_url, binding, allow_loopback_test=allow_loopback_test)
        if not url_ok:
            _log_auth_audit(mem, display_name=display_name, target_desc=norm_origin, action="credential_login", ok=False, detail=url_why)
            return {"ok": False, "needs_user": True, "reason": "domain_mismatch", "error": url_why}
        saved_fp = str(binding.get("form_fingerprint") or "")
        if saved_fp and live_fp and saved_fp != live_fp:
            _log_auth_audit(mem, display_name=display_name, target_desc=norm_origin, action="credential_login", ok=False, detail="Login form structure changed; re-authorization required.")
            return {
                "ok": False,
                "needs_user": True,
                "reason": "form_changed",
                "error": "Login form changed since last authorization — fresh approval required.",
                "binding_id": str(binding.get("binding_id") or ""),
            }

    # 3) Check authoritative fail-closed permission decision.
    decision = permission_policy.evaluate_credential_login_permission(
        binding,
        auto_fill_enabled=auto_fill_on,
        high_risk=high_risk,
    )
    if decision.blocked:
        _log_auth_audit(mem, display_name=display_name, target_desc=norm_origin, action="credential_login", ok=False, detail=decision.reason)
        return {"ok": False, "needs_user": True, "reason": "permission_revoked", "error": decision.reason}

    # 4) Remembered automatic login path (direct from Windows Credential Manager).
    handle: CredentialSecretHandle | None = None
    prompt_res: CredentialPromptResult | None = None
    used_mode = "remembered"
    binding_id = str((binding or {}).get("binding_id") or "")
    submit_allowed = False

    try:
        if not decision.requires_approval and binding is not None and binding_id:
            try:
                handle = vsvc.open_secret(binding_id)
            except VaultUnavailableError as exc:
                _log_auth_audit(mem, display_name=display_name, target_desc=norm_origin, action="credential_login", ok=False, detail="Vault unavailable.")
                return {"ok": False, "reason": "vault_unavailable", "error": str(exc)}
            if handle is None:
                _log_auth_audit(mem, display_name=display_name, target_desc=norm_origin, action="credential_login", ok=False, detail="Credential reference missing in vault.")
                if not allow_prompt:
                    return {"ok": False, "needs_user": True, "reason": "credential_not_found", "error": "Saved credential not found in Windows Credential Manager."}
            else:
                submit_allowed = True

        # 5) Fresh local masked prompt if needed (never voice/chat/LLM).
        if handle is None:
            if not allow_prompt:
                return {
                    "ok": False,
                    "needs_user": True,
                    "reason": "authorization_required",
                    "error": decision.reason,
                    "origin": norm_origin,
                }
            # Verify vault availability before offering save/remember if possible.
            prompt_res = prompter(
                display_name=display_name,
                target_desc=norm_origin,
                default_username="",
                high_risk=high_risk,
                prefer_gui=prefer_gui_prompt,
            )
            if prompt_res.mode == "deny" or prompt_res.secret_handle is None:
                _log_auth_audit(mem, display_name=display_name, target_desc=norm_origin, action="credential_login", ok=False, detail="User denied credential login.")
                return {"ok": False, "reason": "denied", "error": "Credential login cancelled by user."}
            handle = prompt_res.secret_handle
            used_mode = prompt_res.mode
            submit_allowed = True

            # Persist strictly when separate store consent was granted (never on high-risk remember).
            if prompt_res.store_in_vault:
                new_bid = binding_id or new_binding_id(display_name)
                try:
                    vsvc.store(new_bid, prompt_res.username, handle.secret_bytes())
                except VaultUnavailableError as exc:
                    _log_auth_audit(mem, display_name=display_name, target_desc=norm_origin, action="credential_enroll", ok=False, detail="Vault unavailable during enroll.")
                    return {"ok": False, "reason": "vault_unavailable", "error": str(exc)}
                except VaultError as exc:
                    return {"ok": False, "reason": "vault_error", "error": str(exc)}
                rem_flag = bool(prompt_res.remember_permission and not high_risk)
                mem.upsert_credential_binding(
                    binding_id=new_bid,
                    target_kind="web",
                    display_name=display_name,
                    exact_origin=norm_origin,
                    login_host=norm_login_host,
                    approved_subdomains=norm_subs,
                    form_fingerprint=live_fp,
                    vault_stored=True,
                    remember_authorized=rem_flag,
                    risk_tier="high_risk" if high_risk else "standard",
                    disabled=False,
                )
                binding_id = new_bid
                _log_auth_audit(
                    mem,
                    display_name=display_name,
                    target_desc=norm_origin,
                    action="credential_enroll",
                    ok=True,
                    detail=f"stored=True remember={rem_flag} risk={'high_risk' if high_risk else 'standard'}",
                )

        # 6) Fill only the verified form via vault handle (never exposes secret in return payload).
        effective_binding = binding or {
            "binding_id": binding_id,
            "target_kind": "web",
            "display_name": display_name,
            "exact_origin": norm_origin,
            "login_host": norm_login_host,
            "approved_subdomains": norm_subs,
            "form_fingerprint": live_fp,
        }
        fill_res = filler(
            handle,
            effective_binding,
            submit=submit_allowed,
            url_hint=url_hint or norm_login_host,
            port=port,
            allow_loopback_test=allow_loopback_test,
        )
        if not fill_res.get("ok"):
            _log_auth_audit(
                mem,
                display_name=display_name,
                target_desc=norm_origin,
                action="credential_login",
                ok=False,
                detail=f"mode={used_mode} reason={fill_res.get('reason') or fill_res.get('error')}",
            )
            return {
                "ok": False,
                "reason": str(fill_res.get("reason") or "fill_failed"),
                "error": str(fill_res.get("error") or "Login fill failed."),
            }

        # 7) Verify login success using trusted page state (no cookies/tokens/passwords read).
        post_probe = verifier(url_hint=url_hint or norm_login_host, port=port)
        ver_ok, ver_msg, ver_ev = verification_engine.verify_step_output(
            "login_state",
            {
                "ok": bool(post_probe.get("ok")),
                "url": str(post_probe.get("url") or ""),
                "has_password_field": bool(post_probe.get("has_password_field")),
                "mfa_challenge": bool(post_probe.get("mfa_challenge")),
                "captcha": bool(post_probe.get("captcha")),
            },
            {"expected_host": norm_login_host},
        )
        if binding_id:
            mem.touch_credential_binding(binding_id, verified=ver_ok)
        _log_auth_audit(
            mem,
            display_name=display_name,
            target_desc=norm_origin,
            action="credential_login",
            ok=ver_ok,
            detail=f"mode={used_mode} verified={ver_ok}",
        )
        if not ver_ok:
            reason = "mfa" if post_probe.get("mfa_challenge") else ("captcha" if post_probe.get("captcha") else "login_not_verified")
            return {
                "ok": False,
                "needs_user": reason in {"mfa", "captcha"},
                "reason": reason,
                "mode": used_mode,
                "binding_id": binding_id,
                "error": ver_msg,
                "evidence": ver_ev,
            }
        return {
            "ok": True,
            "authenticated": True,
            "mode": used_mode,
            "binding_id": binding_id,
            "origin": norm_origin,
            "message": ver_msg,
            "evidence": ver_ev,
        }
    finally:
        if prompt_res is not None:
            prompt_res.close()
        elif handle is not None:
            handle.close()
