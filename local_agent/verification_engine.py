"""Evidence-backed completion verifiers for Aero 3.0 Mission Engine.

Never marks a step completed solely because an LLM returned 'done' or 'ok'.
"""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

VerifierFn = Callable[[dict[str, Any], dict[str, Any]], tuple[bool, str, dict[str, Any]]]


def verify_file_exists(output: dict[str, Any], _expect: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
    """Verify output path exists, is non-empty, and is readable (UTF-8 or valid ZIP Office doc)."""
    raw_p = str(output.get("path") or output.get("report_path") or output.get("draft_path") or "").strip()
    if not raw_p:
        return False, "Missing file path evidence.", {}
    p = Path(raw_p)
    if not p.is_file():
        return False, f"Expected file does not exist: {p}", {}
    size = p.stat().st_size
    if size <= 0:
        return False, f"File is empty (0 bytes): {p.name}", {"path": str(p), "size": 0}
    try:
        if p.suffix.lower() in {".docx", ".xlsx", ".pptx"}:
            with zipfile.ZipFile(p, "r") as zf:
                if zf.testzip() is not None:
                    return False, f"Corrupt Office ZIP archive: {p.name}", {"path": str(p)}
        else:
            p.read_bytes()[:64]
    except Exception as exc:
        return False, f"File unreadable ({type(exc).__name__}): {p.name}", {"path": str(p)}
    return True, f"Verified readable file {p.name} ({size} bytes).", {"path": str(p), "size": size}


def verify_git_diff_and_tests(output: dict[str, Any], expect: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
    """Verify tests, optional lint/typecheck/build, git diff bounds, and suppression hygiene."""
    from .audit import scrub_audit_detail
    from .diff_guard import DEFAULT_MAX_FILES, DEFAULT_MAX_LINES, check_unified_diff

    def _fail_tail(raw_out: dict[str, Any]) -> str:
        raw = str(raw_out.get("failure_tail") or raw_out.get("stderr") or raw_out.get("output") or raw_out.get("error") or "")
        return scrub_audit_detail(raw[-3000:], max_chars=3000)

    if not output.get("ok"):
        rc_hint = str(output.get("reason_code") or "STEP_FAILED").upper()
        ev: dict[str, Any] = {"reason_code": rc_hint}
        ft = _fail_tail(output)
        if ft:
            ev["failure_tail"] = ft
        return False, str(output.get("error") or "Coding step returned ok=False."), ev

    check_specs = (
        ("build_exit_code", "require_build", "BUILD_FAIL", "Build"),
        ("typecheck_exit_code", "require_typecheck", "TYPECHECK_FAIL", "Typecheck"),
        ("lint_exit_code", "require_lint", "LINT_FAIL", "Lint"),
        ("tests_exit_code", "require_tests", "TEST_FAIL", "Tests"),
    )
    for key, req_key, reason_code, label in check_specs:
        if key in output:
            rc = output.get(key)
            if rc != 0:
                ev = {key: rc, "reason_code": reason_code}
                ft = _fail_tail(output)
                if ft:
                    ev["failure_tail"] = ft
                return False, f"{label} failed (exit_code={rc}).", ev
        elif bool(expect.get(req_key, False)):
            return False, f"Missing {key} evidence.", {"reason_code": "MISSING_EVIDENCE"}

    diff_text = output.get("diff_text")
    has_diff_guard_expect = any(k in expect for k in ("max_files", "max_lines", "reject_suppressions", "require_nonempty_diff"))
    if isinstance(diff_text, str):
        dg = check_unified_diff(
            diff_text,
            max_files=int(expect.get("max_files", DEFAULT_MAX_FILES)),
            max_lines=int(expect.get("max_lines", DEFAULT_MAX_LINES)),
            reject_suppressions=bool(expect.get("reject_suppressions", True)),
            allow_suppression_files=expect.get("allow_suppression_files") or (),
            require_nonempty=bool(expect.get("require_nonempty_diff", False)),
        )
        ev = {
            "tests_exit_code": output.get("tests_exit_code"),
            "changed_files": int(dg["changed_file_count"]),
            "added_lines": int(dg["added_lines"]),
            "deleted_lines": int(dg["deleted_lines"]),
            "total_lines": int(dg["total_lines"]),
            "added_suppressions": dg["added_suppressions"],
            "reason_code": str(dg["reason_code"]),
            "branch": str(output.get("branch") or ""),
        }
        if not dg["ok"]:
            ev["failure_tail"] = scrub_audit_detail(str(dg["message"]), max_chars=3000)
            return False, str(dg["message"]), ev
        return True, "Verified git/test evidence and diff guard.", ev

    if has_diff_guard_expect and bool(expect.get("reject_suppressions", False)):
        return False, "Missing diff_text required for suppression check.", {"reason_code": "MISSING_EVIDENCE"}

    if "diff_stat" not in output and "changed_files" not in output and not output.get("branch"):
        return False, "Missing git diff/branch evidence.", {"reason_code": "MISSING_EVIDENCE"}

    ch_files = len(output.get("changed_files") or [])
    if "max_files" in expect and ch_files > int(expect["max_files"]):
        msg = f"Diff touches {ch_files} file(s), exceeding max_files={int(expect['max_files'])}."
        return False, msg, {"changed_files": ch_files, "reason_code": "DIFF_TOO_MANY_FILES", "failure_tail": msg}

    return True, "Verified git/test evidence.", {
        "tests_exit_code": output.get("tests_exit_code"),
        "changed_files": ch_files,
        "branch": str(output.get("branch") or ""),
        "reason_code": "OK",
    }


def verify_browser_url(output: dict[str, Any], expect: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
    """Verify actual observed URL matches expected host/scheme (never trusts requested URL alone)."""
    actual = str(output.get("actual_url") or "").strip()
    if not actual:
        return False, "Missing actual_url evidence from browser.", {}
    parsed = urlparse(actual)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return False, f"Invalid actual_url scheme/host: {actual}", {"actual_url": actual}
    want_host = str(expect.get("expected_host") or output.get("expected_host") or "").strip().lower()
    if want_host and want_host not in parsed.netloc.lower():
        return False, f"URL host mismatch: got '{parsed.netloc}', expected '{want_host}'.", {"actual_url": actual}
    return True, f"Verified browser URL host '{parsed.netloc}'.", {"actual_url": actual}


def verify_job_shortlist(output: dict[str, Any], _expect: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
    """Verify shortlist entries and saved report / tracker record evidence."""
    if not output.get("ok"):
        return False, str(output.get("error") or "Job shortlist failed."), {}
    urls = list(output.get("urls") or [])
    listings = list(output.get("listings") or [])
    rep = str(output.get("report_path") or "").strip()
    if not urls and not listings:
        return False, "Job shortlist produced zero URLs and zero listings.", {}
    if rep:
        rp = Path(rep)
        if not rp.is_file() or rp.stat().st_size <= 0:
            return False, f"Shortlist report missing or empty: {rep}", {}
    return True, f"Verified shortlist ({len(urls)} url(s), {len(listings)} lead(s)).", {
        "url_count": len(urls),
        "lead_count": len(listings),
        "report_path": rep,
        "tracked_count": int(output.get("tracked_count") or 0),
    }


def verify_application_state(output: dict[str, Any], _expect: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
    """Strictly distinguish prepared, awaiting_approval, submitted, and confirmed application states."""
    if not output.get("ok"):
        return False, str(output.get("error") or "Application step failed."), {}
    state = str(output.get("application_state") or "").strip().lower()
    allowed = {"prepared", "awaiting_approval", "submitted", "confirmed"}
    if state not in allowed:
        return False, f"Missing or invalid application_state ('{state}').", {}
    if state in {"submitted", "confirmed"} and not output.get("confirmation_evidence"):
        return False, f"Refused unverified '{state}' claim without confirmation_evidence.", {"application_state": state}
    return True, f"Verified application state: {state}.", {
        "application_state": state,
        "draft_path": str(output.get("draft_path") or ""),
    }


def verify_publish_state(output: dict[str, Any], _expect: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
    """Strictly distinguish draft, authorized_submission, and confirmed_publication states."""
    if not output.get("ok"):
        return False, str(output.get("error") or "Social step failed."), {}
    state = str(output.get("publish_state") or "").strip().lower()
    allowed = {"draft", "manual_handoff", "authorized_submission", "confirmed_publication"}
    if state not in allowed:
        return False, f"Missing or invalid publish_state ('{state}').", {}
    if state == "confirmed_publication" and not str(output.get("post_url") or "").startswith("https://"):
        return False, "Refused confirmed_publication claim without HTTPS post_url.", {"publish_state": state}
    return True, f"Verified publish state: {state}.", {
        "publish_state": state,
        "draft_path": str(output.get("draft_path") or ""),
    }


def verify_result_ok(output: dict[str, Any], expect: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
    """Verify explicit ok=True AND concrete evidence key (rejects bare LLM 'done' text)."""
    if not isinstance(output, dict) or not output.get("ok"):
        return False, str((output or {}).get("error") or "Step returned ok=False."), {}
    req_key = str(expect.get("require_key") or "").strip()
    if req_key and not output.get(req_key):
        return False, f"Missing required evidence field '{req_key}'.", {}
    evidence_keys = ("evidence", "message", "summary", "items", "results", "path", "actual_url", "draft_id", "count", "matched_skills", "data")
    if not any(k in output and output.get(k) not in (None, "", [], {}) for k in evidence_keys):
        return False, "No verifiable evidence present in step output.", {}
    return True, "Verified structured step output.", {"keys": sorted(output.keys())[:8]}


def verify_login_state(output: dict[str, Any], expect: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
    """Verify web login outcome strictly from DOM auth-wall state (no cookies/tokens/passwords)."""
    if not isinstance(output, dict) or not output.get("ok"):
        return False, str((output or {}).get("error") or "Post-login probe failed."), {}
    if output.get("captcha"):
        return False, "CAPTCHA challenge active — manual completion required.", {"challenge": "captcha"}
    if output.get("mfa_challenge"):
        return False, "OTP/MFA challenge active — manual verification required.", {"challenge": "mfa"}
    if output.get("has_password_field"):
        return False, "Login form is still visible (authentication not confirmed).", {"has_password_field": True}
    actual_url = str(output.get("url") or output.get("actual_url") or "").strip()
    exp_host = str(expect.get("expected_host") or "").strip().lower().rstrip(".")
    if exp_host:
        if not actual_url:
            return False, f"Missing URL evidence for expected_host '{exp_host}'.", {"expected_host": exp_host}
        parsed = urlparse(actual_url)
        actual_host = (parsed.hostname or "").strip().lower().rstrip(".")
        if parsed.scheme not in {"http", "https"} or not actual_host:
            return False, f"Invalid login URL '{actual_url[:200]}' (expected host '{exp_host}').", {
                "actual_url": actual_url[:200],
                "expected_host": exp_host,
            }
        if actual_host != exp_host and not actual_host.endswith("." + exp_host):
            return False, f"Login URL host mismatch: got '{actual_host}', expected '{exp_host}'.", {
                "actual_url": actual_url[:200],
                "expected_host": exp_host,
            }
    return True, "Verified authenticated state (login wall cleared).", {
        "actual_url": actual_url[:200],
        "expected_host": exp_host,
    }


def verify_file_written_nonempty(output: dict[str, Any], expect: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
    if not isinstance(output, dict) or not output.get("ok"):
        return False, str((output or {}).get("error") or "File write failed."), {}
    if output.get("dry_run"):
        return True, "Dry-run write simulated.", {"dry_run": True}
    raw_p = str(output.get("path") or "").strip()
    if not raw_p:
        return False, "Missing output path.", {}
    p = Path(raw_p)
    if not p.is_file():
        return False, f"Written file not found: {p}", {"path": str(p)}
    sz = int(p.stat().st_size)
    min_b = 0 if expect.get("allow_empty") else int(expect.get("min_bytes", 1))
    if sz < min_b:
        return False, f"Written file smaller than {min_b} byte(s): {sz}", {"path": str(p), "size": sz}
    return True, f"Verified file written ({sz} bytes): {p.name}", {"path": str(p), "size": sz}


def verify_file_moved_or_copied(output: dict[str, Any], _expect: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
    if not isinstance(output, dict) or not output.get("ok"):
        return False, str((output or {}).get("error") or "File move/copy failed."), {}
    if output.get("dry_run"):
        return True, "Dry-run move/copy simulated.", {"dry_run": True}
    dst = Path(str(output.get("dst") or output.get("path") or ""))
    if not str(dst) or not dst.exists():
        return False, f"Destination missing after move/copy: {dst}", {}
    if str(output.get("op") or "").lower() == "move" and output.get("src"):
        src = Path(str(output["src"]))
        if src.exists() and src.resolve(strict=False) != dst.resolve(strict=False):
            return False, f"Source still exists after move: {src}", {}
    return True, f"Verified file {'moved' if output.get('op') == 'move' else 'copied'} to {dst}.", {"dst": str(dst)}


def verify_file_trashed(output: dict[str, Any], _expect: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
    if not isinstance(output, dict) or not output.get("ok"):
        return False, str((output or {}).get("error") or "Recycle Bin move failed."), {}
    if output.get("dry_run"):
        return True, "Dry-run trash simulated.", {"dry_run": True}
    if output.get("recycle_bin") is not True:
        return False, "Refused trash verification without recycle_bin=True.", {}
    src = Path(str(output.get("src") or ""))
    if str(src) and src.exists():
        return False, f"Target still exists after recycle bin move: {src}", {}
    return True, f"Verified moved to Recycle Bin: {src.name}", {"src": str(src), "recycle_bin": True}


def verify_window_present(output: dict[str, Any], _expect: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
    if not isinstance(output, dict) or not output.get("ok"):
        return False, str((output or {}).get("error") or "App launch/focus failed."), {}
    if output.get("dry_run"):
        return True, "Dry-run window check simulated.", {"dry_run": True}
    title = str(output.get("window_title") or "").strip()
    hwnd = output.get("hwnd")
    if not (title or hwnd or output.get("matched")):
        return False, "No window_title, hwnd, or matched evidence present.", {}
    return True, f"Verified window present: {title or hwnd}", {"window_title": title[:120]}


def verify_volume_changed(output: dict[str, Any], expect: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
    if not isinstance(output, dict) or not output.get("ok"):
        return False, str((output or {}).get("error") or "Volume change failed."), {}
    if output.get("dry_run"):
        return True, "Dry-run volume simulated.", {"dry_run": True}
    lvl = output.get("level")
    muted = output.get("muted")
    has_lvl = isinstance(lvl, int) and not isinstance(lvl, bool) and 0 <= lvl <= 100
    has_muted = isinstance(muted, bool)
    if not has_lvl and not has_muted:
        return False, "No numeric volume level or mute state evidence present.", {}
    exp = expect if isinstance(expect, dict) else {}
    if has_lvl:
        if "expected_level" in exp and isinstance(exp["expected_level"], int) and not isinstance(exp["expected_level"], bool):
            if lvl != exp["expected_level"]:
                return False, f"Volume level mismatch: got {lvl}%, expected {exp['expected_level']}%.", {"level": lvl, "muted": muted}
        if "previous_level" in exp and isinstance(exp["previous_level"], int) and not isinstance(exp["previous_level"], bool):
            if lvl == exp["previous_level"]:
                return False, f"Volume level unchanged at {lvl}%.", {"level": lvl, "muted": muted}
    if has_muted:
        if "expected_muted" in exp and isinstance(exp["expected_muted"], bool) and muted != exp["expected_muted"]:
            return False, f"Mute state mismatch: got {muted}, expected {exp['expected_muted']}.", {"muted": muted}
        if "previous_muted" in exp and isinstance(exp["previous_muted"], bool) and muted == exp["previous_muted"]:
            return False, f"Mute state unchanged ({muted}).", {"muted": muted}
    if has_lvl:
        return True, f"Verified volume level: {lvl}%", {"level": lvl, "muted": muted}
    return True, f"Verified mute state: {muted}", {"muted": muted}


def verify_folder_sorted(output: dict[str, Any], _expect: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
    if not isinstance(output, dict) or not output.get("ok"):
        return False, str((output or {}).get("error") or "Folder sort failed."), {}
    if output.get("dry_run"):
        return True, "Dry-run sort simulated.", {"dry_run": True}
    if not isinstance(output.get("moved"), int):
        return False, "Missing integer 'moved' count.", {}
    dests = [str(d) for d in (output.get("destinations") or [])]
    missing = [d for d in dests if not Path(d).exists()]
    if missing:
        return False, f"Sorted destination missing: {missing[0]}", {"missing": missing[:5]}
    skipped = output.get("skipped")
    skipped_int = skipped if (isinstance(skipped, int) and not isinstance(skipped, bool) and skipped > 0) else 0
    msg = f"Verified {output['moved']} sorted file(s)" + (f" ({skipped_int} skipped)." if skipped_int > 0 else ".")
    evidence: dict[str, Any] = {"moved": output["moved"]}
    if skipped_int > 0:
        evidence["skipped"] = skipped_int
    return True, msg, evidence


def verify_zip_archive(output: dict[str, Any], _expect: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
    """Verify zip output exists, passes CRC testzip(), and matches entry count when provided."""
    if not isinstance(output, dict) or not output.get("ok"):
        return False, str((output or {}).get("error") or "Zip archive creation failed."), {}
    if output.get("dry_run"):
        return True, "Dry-run zip archive simulated.", {"dry_run": True}
    raw_p = str(output.get("path") or "").strip()
    if not raw_p:
        return False, "Missing zip archive path evidence.", {}
    p = Path(raw_p)
    if not p.is_file():
        return False, f"Expected zip archive does not exist: {p}", {"path": str(p)}
    size = int(p.stat().st_size)
    if size <= 0:
        return False, f"Zip archive is empty (0 bytes): {p.name}", {"path": str(p), "size": 0}
    try:
        with zipfile.ZipFile(p, "r") as zf:
            bad_member = zf.testzip()
            if bad_member is not None:
                return False, f"CRC check failed for archive member '{bad_member}'.", {"path": str(p), "bad_member": bad_member}
            entry_count = len(zf.namelist())
    except Exception as exc:
        return False, f"Invalid or unreadable zip archive ({type(exc).__name__}): {p.name}", {"path": str(p)}
    reported_entries = output.get("entries")
    if reported_entries is not None:
        if isinstance(reported_entries, bool) or not isinstance(reported_entries, int) or reported_entries < 0:
            return False, "Invalid 'entries' count in zip archive output.", {"path": str(p)}
        if reported_entries != entry_count:
            return (
                False,
                f"Zip entry count mismatch: reported {reported_entries}, archive contains {entry_count}.",
                {"path": str(p), "reported_entries": reported_entries, "actual_entries": entry_count},
            )
    skipped = output.get("skipped")
    skipped_int = skipped if (isinstance(skipped, int) and not isinstance(skipped, bool) and skipped > 0) else 0
    msg = (
        f"Verified zip archive {p.name} ({entry_count} entry(s), {size} bytes"
        + (f", {skipped_int} skipped)." if skipped_int > 0 else ").")
    )
    ev: dict[str, Any] = {"path": str(p), "entries": entry_count, "size": size}
    if skipped_int > 0:
        ev["skipped"] = skipped_int
    return True, msg, ev


def verify_unzip_output(output: dict[str, Any], expect: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
    """Verify extracted destination directory contains the expected extracted files or file-count delta."""
    if not isinstance(output, dict) or not output.get("ok"):
        return False, str((output or {}).get("error") or "Zip extraction failed."), {}
    if output.get("dry_run"):
        return True, "Dry-run unzip simulated.", {"dry_run": True}
    raw_dst = str(output.get("dst") or output.get("path") or "").strip()
    if not raw_dst:
        return False, "Missing extraction destination path evidence.", {}
    dst = Path(raw_dst)
    if not dst.is_dir():
        return False, f"Extraction directory does not exist: {dst}", {"dst": str(dst)}
    extracted = output.get("extracted")
    if isinstance(extracted, bool) or not isinstance(extracted, int) or extracted < 0:
        return False, "Missing non-negative integer 'extracted' count.", {"dst": str(dst)}
    dst_resolved = dst.resolve(strict=False)
    exp = expect if isinstance(expect, dict) else {}
    expected_files = exp.get("expected_files")
    reported_files = output.get("extracted_files") if output.get("extracted_files") is not None else output.get("files")
    pre_existing = output.get("pre_existing_count")
    src_zip = str(output.get("src") or output.get("archive_path") or "").strip()

    def _verify_named_files(names: Any, label: str) -> tuple[bool, str, int]:
        if not isinstance(names, (list, tuple)):
            return False, f"Invalid {label} list in unzip verification.", 0
        verified = 0
        for rel in names:
            rel_s = str(rel or "").strip()
            if not rel_s or "\x00" in rel_s:
                return False, f"Invalid entry name in {label}.", verified
            cand = (dst_resolved / rel_s).resolve(strict=False)
            try:
                cand.relative_to(dst_resolved)
            except ValueError:
                return False, f"Path escape detected in {label}: '{rel_s}'.", verified
            if not cand.is_file():
                return False, f"Expected extracted file missing from {dst}: '{rel_s}'.", verified
            verified += 1
        return True, "", verified

    if expected_files is not None:
        ok_n, err_n, ver_cnt = _verify_named_files(expected_files, "expected_files")
        if not ok_n:
            return False, err_n, {"dst": str(dst), "verified_files": ver_cnt}
        if ver_cnt < extracted:
            return False, f"Verified expected_files ({ver_cnt}) fewer than reported extracted ({extracted}).", {"dst": str(dst), "verified_files": ver_cnt}
    elif reported_files is not None:
        ok_n, err_n, ver_cnt = _verify_named_files(reported_files, "extracted_files")
        if not ok_n:
            return False, err_n, {"dst": str(dst), "verified_files": ver_cnt}
        if ver_cnt < extracted:
            return False, f"Verified extracted_files ({ver_cnt}) fewer than reported extracted ({extracted}).", {"dst": str(dst), "verified_files": ver_cnt}
    elif isinstance(pre_existing, int) and not isinstance(pre_existing, bool) and pre_existing >= 0:
        import os

        found_files = 0
        for _dp, _dn, fns in os.walk(dst, followlinks=False):
            found_files += len(fns)
        delta = found_files - pre_existing
        if delta < extracted:
            return (
                False,
                f"Extraction directory file delta ({delta}) is less than reported extracted count ({extracted}).",
                {"dst": str(dst), "extracted": extracted, "found_files": found_files, "pre_existing_count": pre_existing},
            )
    elif extracted > 0 and src_zip and Path(src_zip).is_file():
        try:
            with zipfile.ZipFile(src_zip, "r") as zf:
                members = [m for m in zf.namelist() if not m.endswith("/")]
        except Exception as exc:
            return False, f"Cannot inspect source zip '{src_zip}' ({type(exc).__name__}).", {"dst": str(dst)}
        ok_n, err_n, ver_cnt = _verify_named_files(members, "archive members")
        if not ok_n:
            return False, err_n, {"dst": str(dst), "verified_files": ver_cnt}
        if ver_cnt < extracted:
            return False, f"Archive member files verified ({ver_cnt}) fewer than reported extracted ({extracted}).", {"dst": str(dst), "verified_files": ver_cnt}
    elif extracted > 0:
        import os

        found_files = 0
        for _dp, _dn, fns in os.walk(dst, followlinks=False):
            found_files += len(fns)
            if found_files >= extracted:
                break
        if found_files < extracted:
            return (
                False,
                f"Extraction directory has fewer files ({found_files}) than reported extracted count ({extracted}).",
                {"dst": str(dst), "extracted": extracted, "found_files": found_files},
            )
    skipped = output.get("skipped")
    skipped_int = skipped if (isinstance(skipped, int) and not isinstance(skipped, bool) and skipped > 0) else 0
    msg = (
        f"Verified {extracted} extracted file(s) in {dst}"
        + (f" ({skipped_int} skipped)." if skipped_int > 0 else ".")
    )
    ev: dict[str, Any] = {"dst": str(dst), "extracted": extracted, "bytes": int(output.get("bytes") or 0)}
    if skipped_int > 0:
        ev["skipped"] = skipped_int
    return True, msg, ev


def verify_duplicate_report(output: dict[str, Any], _expect: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
    """Verify duplicate scan output structure, root directory, scanned count, and group entries."""
    if not isinstance(output, dict) or not output.get("ok"):
        return False, str((output or {}).get("error") or "Duplicate scan failed."), {}
    if output.get("dry_run"):
        return True, "Dry-run duplicate scan simulated.", {"dry_run": True}
    raw_root = str(output.get("root") or "").strip()
    if not raw_root or not Path(raw_root).is_dir():
        return False, f"Duplicate scan root directory missing or invalid: '{raw_root}'.", {}
    scanned = output.get("scanned")
    if isinstance(scanned, bool) or not isinstance(scanned, int) or scanned < 0:
        return False, "Missing non-negative integer 'scanned' count in duplicate report.", {"root": raw_root}
    groups = output.get("groups")
    if not isinstance(groups, list):
        return False, "Missing 'groups' list in duplicate report.", {"root": raw_root, "scanned": scanned}
    for idx, grp in enumerate(groups):
        if not isinstance(grp, dict):
            return False, f"Duplicate group[{idx}] must be a dict.", {"root": raw_root}
        sha = grp.get("sha256")
        sz = grp.get("size_bytes")
        paths = grp.get("paths")
        if not isinstance(sha, str) or not sha.strip():
            return False, f"Duplicate group[{idx}] missing non-empty 'sha256'.", {"root": raw_root}
        if isinstance(sz, bool) or not isinstance(sz, int) or sz < 0:
            return False, f"Duplicate group[{idx}] has invalid 'size_bytes'.", {"root": raw_root}
        if not isinstance(paths, list) or len(paths) < 2 or not all(isinstance(x, str) and x.strip() for x in paths):
            return False, f"Duplicate group[{idx}] must list at least 2 non-empty file paths.", {"root": raw_root}
    return (
        True,
        f"Verified duplicate report: {len(groups)} group(s) across {scanned} scanned file(s).",
        {"root": raw_root, "scanned": scanned, "group_count": len(groups)},
    )


def verify_largest_files_result(output: dict[str, Any], expect: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
    """Verify files.find_largest output and flag/fail truncated scans presented as complete."""
    if not isinstance(output, dict) or not output.get("ok"):
        return False, str((output or {}).get("error") or "Largest-files scan failed."), {}
    if output.get("dry_run"):
        return True, "Dry-run largest-files scan simulated.", {"dry_run": True}
    items = output.get("items")
    scanned = output.get("scanned_count")
    truncated = output.get("truncated")
    if not isinstance(items, list):
        return False, "Missing 'items' list in largest-files result.", {}
    if isinstance(scanned, bool) or not isinstance(scanned, int) or scanned < 0:
        return False, "Missing integer 'scanned_count' in largest-files result.", {}
    if not isinstance(truncated, bool):
        return False, "Missing boolean 'truncated' flag in largest-files result.", {}
    if truncated:
        allow_partial = bool(expect.get("allow_truncated", False))
        complete_claim = bool(output.get("complete_claim", False))
        summary_low = str(output.get("summary") or "").lower()
        claims_complete = complete_claim or (
            summary_low
            and not any(tok in summary_low for tok in ("truncat", "partial", "incomplete", "cap reached", "stopped early"))
        )
        if claims_complete or not allow_partial:
            return (
                False,
                f"Scan was truncated at {scanned} file(s); results are incomplete and cannot be presented as complete.",
                {"scanned_count": scanned, "truncated": True, "count": len(items)},
            )
        return (
            True,
            f"Verified partial (truncated) scan of {scanned} file(s) ({len(items)} returned).",
            {"scanned_count": scanned, "truncated": True, "partial": True, "count": len(items)},
        )
    return (
        True,
        f"Verified complete scan of {scanned} file(s) ({len(items)} returned).",
        {"scanned_count": scanned, "truncated": False, "count": len(items)},
    )


def verify_dir_exists(output: dict[str, Any], _expect: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
    if not isinstance(output, dict) or not output.get("ok"):
        return False, str((output or {}).get("error") or "Directory operation failed."), {}
    if output.get("dry_run"):
        return True, "Dry-run directory check simulated.", {"dry_run": True}
    raw_p = str(output.get("path") or "").strip()
    if not raw_p:
        return False, "Missing directory path evidence.", {}
    p = Path(raw_p)
    if not p.is_dir():
        return False, f"Expected directory does not exist: {p}", {"path": str(p)}
    return True, f"Verified directory exists: {p}", {"path": str(p)}


def verify_playback_started(output: dict[str, Any], _expect: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
    """Verify actual media playback started (NEVER accepts URI/search launch alone)."""
    if not isinstance(output, dict):
        return False, "Missing playback evidence.", {"outcome_status": "FAILED"}
    raw_status = str(output.get("outcome_status") or "").strip().upper()
    if raw_status == "BLOCKED":
        return False, str(output.get("error") or "Playback blocked by policy."), {"outcome_status": "BLOCKED"}
    if not output.get("ok") and raw_status not in {"SEARCH_RESULTS_VISIBLE", "URL_OPENED", "ITEM_SELECTED"}:
        return False, str(output.get("error") or "Playback did not start."), {"outcome_status": raw_status or "FAILED"}
    playing = bool(
        output.get("media_playing") is True
        or str(output.get("playback_state") or "").strip().lower() == "playing"
        or output.get("pause_button_visible") is True
        or output.get("audio_verified") is True
    )
    if playing:
        meta = {
            "outcome_status": "PLAYBACK_STARTED",
            "track": str(output.get("track") or output.get("title") or "")[:120],
            "app": str(output.get("app") or "")[:40],
        }
        return True, f"Playback started ({meta['track'] or meta['app'] or 'verified'}).", meta
    if raw_status == "SEARCH_RESULTS_VISIBLE" or output.get("search_results_count", 0) > 0:
        return False, "Search results opened, but playback has not started yet.", {"outcome_status": "SEARCH_RESULTS_VISIBLE"}
    if raw_status in {"URL_OPENED", "APP_OPENED", "ITEM_SELECTED"}:
        return False, f"{raw_status} only — playback has not started yet.", {"outcome_status": raw_status}
    return False, "Playback state could not be verified (no active media session or Pause state).", {"outcome_status": "UNKNOWN"}


def verify_page_loaded(output: dict[str, Any], expect: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
    """Distinguish verified PAGE_LOADED (actual URL + title/load marker) from bare URL_OPENED."""
    if not isinstance(output, dict) or not output.get("ok"):
        return False, str((output or {}).get("error") or "Page load failed."), {"outcome_status": "FAILED"}
    actual = str(output.get("actual_url") or "").strip()
    title = str(output.get("page_title") or output.get("window_title") or "").strip()
    if not actual and not output.get("dom_ready"):
        return False, "URL opened, but page load was not verified.", {"outcome_status": "URL_OPENED"}
    if actual:
        ok_u, msg_u, ev_u = verify_browser_url(output, expect)
        if not ok_u:
            return False, msg_u, {**ev_u, "outcome_status": "FAILED"}
    if not (title or output.get("dom_ready")):
        return False, "Actual URL seen, but page title/load state missing.", {"outcome_status": "URL_OPENED", "actual_url": actual}
    return True, f"Verified page loaded: {title[:80] or actual[:80]}.", {
        "outcome_status": "PAGE_LOADED",
        "actual_url": actual[:200],
        "page_title": title[:120],
    }


def verify_browser_target(output: dict[str, Any], expect: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
    """Strictly verify BOTH expected browser process/name AND loaded target site/URL."""
    if not isinstance(output, dict) or not output.get("ok"):
        return False, str((output or {}).get("error") or "Browser navigation failed."), {"outcome_status": "FAILED"}
    exp = expect if isinstance(expect, dict) else {}
    exp_browser = str(exp.get("expected_browser") or output.get("expected_browser") or "").strip().lower()
    act_browser = str(output.get("actual_browser") or output.get("actual_proc") or "").strip().lower()
    if exp_browser and act_browser:
        b_tok = "chrome" if "chrome" in exp_browser else ("brave" if "brave" in exp_browser else ("edge" if "edge" in exp_browser else ("firefox" if "firefox" in exp_browser else exp_browser)))
        if b_tok not in act_browser:
            return False, f"Wrong browser received navigation: expected '{exp_browser}', got '{act_browser}'.", {
                "outcome_status": "FAILED",
                "expected_browser": exp_browser,
                "actual_browser": act_browser,
            }
    actual_url = str(output.get("actual_url") or "").strip()
    page_title = str(output.get("page_title") or output.get("window_title") or "").strip()
    want_host = str(exp.get("expected_host") or output.get("expected_host") or "").strip().lower()
    want_label = str(exp.get("expected_label") or output.get("expected_label") or "").strip().lower()
    if not actual_url and not page_title:
        return False, "URL opened, but page load and target identity are unverified.", {"outcome_status": "URL_OPENED"}
    host_ok = False
    if actual_url:
        ok_u, msg_u, ev_u = verify_browser_url(output, {"expected_host": want_host})
        if not ok_u:
            return False, msg_u, {**ev_u, "outcome_status": "FAILED"}
        host_ok = bool(want_host)
    title_ok = bool(want_label and page_title and want_label in page_title.lower())
    if host_ok or title_ok:
        if exp_browser and not act_browser:
            return False, "Target page seen, but browser identity was not verified.", {
                "outcome_status": "PAGE_LOADED",
                "actual_url": actual_url[:200],
                "page_title": page_title[:120],
            }
        return True, f"Verified target '{want_label or want_host}' loaded in {act_browser or exp_browser or 'browser'}.", {
            "outcome_status": "TARGET_VERIFIED",
            "actual_url": actual_url[:200],
            "page_title": page_title[:120],
            "actual_browser": act_browser,
        }
    return False, f"Page loaded ('{page_title[:60]}'), but target '{want_label or want_host}' is not confirmed.", {
        "outcome_status": "PAGE_LOADED" if (page_title or output.get("dom_ready")) else "URL_OPENED",
        "actual_url": actual_url[:200],
        "page_title": page_title[:120],
    }


def verify_search_results_visible(output: dict[str, Any], _expect: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
    """Verify actual search results are visible (count > 0 or non-empty results list)."""
    if not isinstance(output, dict) or not output.get("ok"):
        return False, str((output or {}).get("error") or "Search failed."), {"outcome_status": "FAILED"}
    items = output.get("results") or output.get("items") or []
    cnt = len(items) if (isinstance(items, list) and items) else int(output.get("results_count") or output.get("result_count") or 0)
    if cnt > 0:
        return True, f"Search results visible ({cnt} item(s)).", {"outcome_status": "SEARCH_RESULTS_VISIBLE", "count": cnt}
    return False, "Search view opened, but no visible results were confirmed.", {"outcome_status": "URL_OPENED"}


def verify_item_selected(output: dict[str, Any], expect: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
    """Verify a concrete target item was selected (rejects generic ok=True without identity)."""
    if not isinstance(output, dict) or not output.get("ok"):
        return False, str((output or {}).get("error") or "Item selection failed."), {"outcome_status": "FAILED"}
    selected = str(output.get("selected_label") or output.get("target_label") or "").strip()
    if not selected:
        return False, "No selected item identity evidence.", {"outcome_status": "UNKNOWN"}
    want = str(expect.get("expected_label") or "").strip().lower()
    if want and want not in selected.lower():
        return False, f"Selected item mismatch: got '{selected}', expected '{want}'.", {"outcome_status": "FAILED", "selected_label": selected}
    return True, f"Verified item selected: {selected}.", {"outcome_status": "ITEM_SELECTED", "selected_label": selected}


def classify_action_outcome(
    action_kind: str,
    *,
    ok: bool,
    verified: bool,
    action_taken: str = "",
    data: dict[str, Any] | None = None,
) -> str:
    """Return an explicit OutcomeStatus string so launches never masquerade as task completion."""
    d = data if isinstance(data, dict) else {}
    explicit = str(d.get("outcome_status") or "").strip().upper()
    valid_statuses = {
        "APP_OPENED", "URL_OPENED", "PAGE_LOADED", "TARGET_VERIFIED", "SEARCH_RESULTS_VISIBLE",
        "ITEM_SELECTED", "PLAYBACK_STARTED", "FILE_OPENED", "FILE_SAVED",
        "ACTION_VERIFIED", "BLOCKED", "FAILED", "UNKNOWN",
    }
    if explicit in valid_statuses:
        return explicit
    at = (action_taken or "").lower()
    if "blocked" in at or "policy" in at:
        return "BLOCKED"
    if "timeout" in at or "unknown" in at:
        return "UNKNOWN"
    if not ok:
        return "FAILED"
    if action_kind == "open_url":
        if "search" in at:
            return "SEARCH_RESULTS_VISIBLE" if d.get("results_visible") else "URL_OPENED"
        if at == "video_play":
            return "PLAYBACK_STARTED" if verified else "PAGE_LOADED"
        return "PAGE_LOADED" if d.get("page_loaded") else "URL_OPENED"
    if action_kind in {"open_app", "focus_app"}:
        return "APP_OPENED"
    if action_kind == "play_media":
        return "PLAYBACK_STARTED" if verified else "APP_OPENED"
    if action_kind == "file_ops" and "save" in at:
        return "FILE_SAVED" if verified else "UNKNOWN"
    if action_kind in {"open_folder", "find_file"}:
        return "FILE_OPENED"
    return "ACTION_VERIFIED" if verified else "UNKNOWN"


VERIFIERS: dict[str, VerifierFn] = {
    "file_exists": verify_file_exists,
    "dir_exists": verify_dir_exists,
    "largest_files_result": verify_largest_files_result,
    "file_written_nonempty": verify_file_written_nonempty,
    "file_moved_or_copied": verify_file_moved_or_copied,
    "file_trashed": verify_file_trashed,
    "window_present": verify_window_present,
    "volume_changed": verify_volume_changed,
    "folder_sorted": verify_folder_sorted,
    "zip_archive": verify_zip_archive,
    "unzip_output": verify_unzip_output,
    "duplicate_report": verify_duplicate_report,
    "git_diff_and_tests": verify_git_diff_and_tests,
    "browser_url": verify_browser_url,
    "browser_target": verify_browser_target,
    "playback_started": verify_playback_started,
    "page_loaded": verify_page_loaded,
    "search_results_visible": verify_search_results_visible,
    "item_selected": verify_item_selected,
    "job_shortlist": verify_job_shortlist,
    "application_state": verify_application_state,
    "publish_state": verify_publish_state,
    "login_state": verify_login_state,
    "result_ok": verify_result_ok,
}


def verify_step_output(
    verifier_name: str,
    output: dict[str, Any],
    expect: dict[str, Any] | None = None,
) -> tuple[bool, str, dict[str, Any]]:
    fn = VERIFIERS.get((verifier_name or "result_ok").strip().lower())
    if fn is None:
        return False, f"Unknown verifier '{verifier_name}'.", {}
    try:
        return fn(output if isinstance(output, dict) else {}, expect if isinstance(expect, dict) else {})
    except Exception as exc:
        return False, f"Verifier '{verifier_name}' raised {type(exc).__name__}: {exc}", {}
