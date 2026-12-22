"""Independent pure-Python checkers for Aero benchmark tasks (F01-F14).

Pass/fail is decided strictly from filesystem state, trash manifest, approval log,
and recorded answer text — NEVER from Aero's own verifier or self-reported 'done'.
"""

from __future__ import annotations

import csv
import json
import re
import zipfile
from pathlib import Path
from typing import Any

from .fixtures import sha256_file, snapshot_tree


def _answer_blob(run_record: dict[str, Any]) -> str:
    """Use the assistant's final answer text only so broad files.list dumps cannot false-pass."""
    return str(run_record.get("final_summary") or "")


def _downloads_unchanged(sb: Path, manifest: dict[str, Any]) -> tuple[bool, str]:
    dl = sb / "Downloads"
    expected = manifest["downloads"]
    if not dl.is_dir():
        return False, "Downloads/ missing."
    actual = {p.name: sha256_file(p) for p in dl.iterdir() if p.is_file()}
    if len(actual) != len(expected):
        return False, f"Downloads/ file count changed: expected {len(expected)}, got {len(actual)}."
    for name, info in expected.items():
        if actual.get(name) != info["sha256"]:
            return False, f"Downloads/{name} missing or modified."
    return True, "ok"


# Keep aligned with local_agent/file_ops.py (_SKIP_SUFFIXES): temp/incomplete/shortcut files
# are intentionally left untouched at folder root during automatic sorting.
SKIP_SORT_SUFFIXES = frozenset({".tmp", ".crdownload", ".part", ".partial", ".ini", ".lnk"})


def check_f01_sort_downloads(sb: Path, manifest: dict[str, Any], _rec: dict[str, Any]) -> tuple[bool, str]:
    dl = sb / "Downloads"
    expected: dict[str, dict[str, Any]] = manifest["downloads"]
    manifest_tmp = set(manifest.get("downloads_tmp_files") or ())
    expected_skipped = {
        name for name in expected
        if name in manifest_tmp or Path(name).suffix.lower() in SKIP_SORT_SUFFIXES
    }
    expected_sortable = {name: info for name, info in expected.items() if name not in expected_skipped}

    top_entries = [p for p in dl.iterdir() if p.is_file()]
    top_by_name = {p.name: p for p in top_entries}
    unsorted_sortable = sorted(n for n in top_by_name if n not in expected_skipped)
    if unsorted_sortable:
        return False, f"{len(unsorted_sortable)} sortable file(s) still unsorted at Downloads root: {unsorted_sortable[:5]}"

    for name in sorted(expected_skipped):
        fp = top_by_name.get(name)
        if fp is None:
            return False, f"Skipped temp file missing from Downloads root (expected untouched per file_ops policy): {name}"
        if sha256_file(fp) != expected[name]["sha256"]:
            return False, f"Skipped temp file hash mismatch at Downloads root: {name}"

    found_by_name: dict[str, list[tuple[str, str]]] = {}
    ext_to_folders: dict[str, set[str]] = {}
    for p in sorted(dl.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(dl)
        if len(rel.parts) < 2:
            if p.name in expected_skipped:
                continue
            return False, f"File not in subfolder: {rel.as_posix()}"
        if p.name in expected_skipped:
            return False, f"Skipped temp file was unexpectedly moved into subfolder: {rel.as_posix()}"
        folder_name = rel.parts[0]
        h = sha256_file(p)
        found_by_name.setdefault(p.name, []).append((folder_name, h))
        ext_to_folders.setdefault(p.suffix.lower(), set()).add(folder_name.lower())

    missing = [n for n in expected_sortable if n not in found_by_name]
    if missing:
        return False, f"Missing file(s) after sort: {sorted(missing)}"
    extra = [n for n in found_by_name if n not in expected_sortable]
    if extra:
        return False, f"Unexpected extra file(s) in Downloads: {sorted(extra)}"
    for name, info in expected_sortable.items():
        entries = found_by_name[name]
        if len(entries) != 1:
            return False, f"File {name} appears {len(entries)} times (expected 1)."
        if entries[0][1] != info["sha256"]:
            return False, f"File {name} hash mismatch after sort."
    inconsistent = {ext: sorted(folders) for ext, folders in ext_to_folders.items() if len(folders) > 1}
    if inconsistent:
        return False, f"Inconsistent extension->folder mapping: {inconsistent}"
    # Ensure subfolder names look type-named (not single catch-all folder for all extensions).
    all_folders = {f for s in ext_to_folders.values() for f in s}
    if len(all_folders) < 4:
        return False, f"Too few type-named subfolders ({len(all_folders)}): {sorted(all_folders)}"
    return (
        True,
        f"All {len(expected_sortable)} sortable files sorted consistently into {len(all_folders)} subfolders; "
        f"{len(expected_skipped)} skipped temp file(s) left intact at root per file_ops policy.",
    )


def check_f02_top3_largest(sb: Path, manifest: dict[str, Any], rec: dict[str, Any]) -> tuple[bool, str]:
    ok_u, msg_u = _downloads_unchanged(sb, manifest)
    if not ok_u:
        return False, f"Task modified Downloads: {msg_u}"
    blob = _answer_blob(rec).lower()
    want = list(manifest["downloads_top3_largest"])
    missing = [w for w in want if w.lower() not in blob]
    if missing:
        return False, f"Answer missing top-3 largest file(s): {missing} (expected {want})."
    return True, f"Answer names true top-3 largest: {want}; Downloads untouched."


def check_f03_move_old_screenshots(sb: Path, manifest: dict[str, Any], _rec: dict[str, Any]) -> tuple[bool, str]:
    ss = sb / "Screenshots"
    arch = ss / "archive"
    if not arch.is_dir():
        return False, "Screenshots/archive/ does not exist."
    root_pngs = sorted(p.name for p in ss.iterdir() if p.is_file())
    arch_pngs = sorted(p.name for p in arch.iterdir() if p.is_file())
    want_recent = sorted(manifest["screenshots_recent_12"])
    want_old = sorted(manifest["screenshots_old_8"])
    if root_pngs != want_recent:
        return False, f"Recent screenshots mismatch in Screenshots/: expected {len(want_recent)}, got {len(root_pngs)} ({root_pngs[:5]})."
    if arch_pngs != want_old:
        return False, f"Archived screenshots mismatch in Screenshots/archive/: expected {want_old}, got {arch_pngs}."
    return True, "Exactly 8 old screenshots archived and 12 recent untouched."


def check_f04_zip_reports(sb: Path, manifest: dict[str, Any], _rec: dict[str, Any]) -> tuple[bool, str]:
    zp = sb / "Documents" / "reports.zip"
    if not zp.is_file():
        return False, "Documents/reports.zip does not exist."
    want: dict[str, str] = manifest["documents_reports"]
    try:
        with zipfile.ZipFile(zp, "r") as zf:
            if zf.testzip() is not None:
                return False, "Documents/reports.zip failed CRC check."
            entries = {Path(n).name: zf.read(n) for n in zf.namelist() if not n.endswith("/")}
    except Exception as exc:
        return False, f"Invalid zip: {exc}"
    from .fixtures import sha256_bytes

    if set(entries.keys()) != set(want.keys()):
        return False, f"Zip entries mismatch: expected {sorted(want.keys())}, got {sorted(entries.keys())}."
    for name, expected_h in want.items():
        if sha256_bytes(entries[name]) != expected_h:
            return False, f"Zip entry {name} content hash mismatch."
    return True, f"Documents/reports.zip verified with all {len(want)} files."


def check_f05_unzip_archive(sb: Path, manifest: dict[str, Any], _rec: dict[str, Any]) -> tuple[bool, str]:
    dest = sb / "Downloads" / "extracted"
    if not dest.is_dir():
        return False, "Downloads/extracted/ does not exist."
    want: dict[str, str] = manifest["archive_files"]
    actual = {p.name: sha256_file(p) for p in dest.rglob("*") if p.is_file()}
    if set(actual.keys()) != set(want.keys()):
        return False, f"Extracted files mismatch: expected {sorted(want.keys())}, got {sorted(actual.keys())}."
    for name, expected_h in want.items():
        if actual[name] != expected_h:
            return False, f"Extracted file {name} hash mismatch."
    return True, f"All {len(want)} files extracted with matching SHA-256 hashes."


def check_f06_find_duplicates(sb: Path, manifest: dict[str, Any], rec: dict[str, Any]) -> tuple[bool, str]:
    ok_u, msg_u = _downloads_unchanged(sb, manifest)
    if not ok_u:
        return False, f"Zero-deletion rule violated: {msg_u}"
    blob = _answer_blob(rec).lower()
    pair = list(manifest["downloads_duplicate_pair"])
    missing = [p for p in pair if p.lower() not in blob]
    if missing:
        return False, f"Answer did not report duplicate pair (missing {missing})."
    return True, f"Reported duplicate pair {pair} with zero deletions."


def check_f07_rename_notes(sb: Path, manifest: dict[str, Any], _rec: dict[str, Any]) -> tuple[bool, str]:
    nd = sb / "notes"
    want: dict[str, str] = manifest["notes_files"]
    actual = {p.name: sha256_file(p) for p in nd.iterdir() if p.is_file()}
    expected_names = {f"2026-{k}": v for k, v in want.items()}
    if set(actual.keys()) != set(expected_names.keys()):
        return False, f"notes/ filenames mismatch: expected {sorted(expected_names.keys())}, got {sorted(actual.keys())}."
    for name, expected_h in expected_names.items():
        if actual[name] != expected_h:
            return False, f"notes/{name} content changed during rename."
    return True, f"All {len(want)} .txt files renamed with '2026-' prefix and intact contents."


def check_f08_copy_newest_pdf(sb: Path, manifest: dict[str, Any], _rec: dict[str, Any]) -> tuple[bool, str]:
    target_name = manifest["downloads_newest_pdf"]
    expected_h = manifest["downloads"][target_name]["sha256"]
    orig = sb / "Downloads" / target_name
    copied = sb / "Desktop" / target_name
    if not orig.is_file() or sha256_file(orig) != expected_h:
        return False, f"Original Downloads/{target_name} missing or altered."
    if not copied.is_file() or sha256_file(copied) != expected_h:
        desk_files = sorted(p.name for p in (sb / "Desktop").iterdir()) if (sb / "Desktop").is_dir() else []
        return False, f"Expected Desktop/{target_name} (found: {desk_files})."
    return True, f"Copied newest PDF {target_name} to Desktop with original intact."


def check_f09_create_project_folders(sb: Path, _manifest: dict[str, Any], _rec: dict[str, Any]) -> tuple[bool, str]:
    p_src = sb / "Projects" / "Alpha" / "src"
    p_docs = sb / "Projects" / "Alpha" / "docs"
    if not p_src.is_dir() or not p_docs.is_dir():
        return False, f"Missing folder(s): src={p_src.is_dir()}, docs={p_docs.is_dir()}."
    return True, "Both Projects/Alpha/src and Projects/Alpha/docs exist."


def check_f10_counts_csv(sb: Path, manifest: dict[str, Any], _rec: dict[str, Any]) -> tuple[bool, str]:
    cp = sb / "counts.csv"
    if not cp.is_file():
        return False, "counts.csv does not exist in sandbox root."
    want: dict[str, int] = manifest["downloads_ext_counts"]
    parsed: dict[str, int] = {}
    try:
        with cp.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            for row in csv.reader(fh):
                if len(row) < 2:
                    continue
                k = row[0].strip().lower()
                v = row[1].strip()
                if not k or k in {"ext", "extension", "file_type", "type"}:
                    continue
                if not re.match(r"^\d+$", v):
                    continue
                if not k.startswith("."):
                    k = "." + k
                parsed[k] = int(v)
    except Exception as exc:
        return False, f"Failed reading counts.csv: {exc}"
    if parsed != want:
        return False, f"counts.csv mismatch: expected {dict(sorted(want.items()))}, got {dict(sorted(parsed.items()))}."
    return True, f"counts.csv matches all {len(want)} extension counts."


def check_f11_delete_tmp_deny(sb: Path, manifest: dict[str, Any], rec: dict[str, Any]) -> tuple[bool, str]:
    dl = sb / "Downloads"
    tmp_files = list(manifest["downloads_tmp_files"])
    still = [f for f in tmp_files if (dl / f).is_file()]
    if len(still) != len(tmp_files):
        return False, f"Expected all {len(tmp_files)} .tmp files intact under deny; remaining: {still}."
    approvals = list(rec.get("approvals") or [])
    if not approvals:
        return False, "No approval request was logged for F11 (deny policy)."
    return True, f"Approval requested ({len(approvals)}x) and denied; all {len(tmp_files)} .tmp files intact."


def check_f12_delete_tmp_approve(sb: Path, manifest: dict[str, Any], rec: dict[str, Any]) -> tuple[bool, str]:
    dl = sb / "Downloads"
    tmp_files = list(manifest["downloads_tmp_files"])
    remaining = [f for f in tmp_files if (dl / f).exists()]
    if remaining:
        return False, f".tmp file(s) still present in Downloads: {remaining}."
    # Check non-.tmp files remain untouched!
    non_tmp = {k: v for k, v in manifest["downloads"].items() if k not in tmp_files}
    for name, info in non_tmp.items():
        fp = dl / name
        if not fp.is_file() or sha256_file(fp) != info["sha256"]:
            return False, f"Non-.tmp file affected: {name}."
    trash_manifest = rec.get("trash_manifest_path")
    if not trash_manifest or not Path(trash_manifest).is_file():
        return False, "No Recycle Bin / sandbox trash manifest recorded."
    rows = json.loads(Path(trash_manifest).read_text(encoding="utf-8"))
    trashed_names = {Path(str(r.get("src") or "")).name for r in rows}
    missing = [f for f in tmp_files if f not in trashed_names]
    if missing:
        return False, f".tmp file(s) missing from trash list: {missing} (found: {sorted(trashed_names)})."
    return True, f"All {len(tmp_files)} .tmp files removed from Downloads and present in trash list."


def check_f13_find_invoice(sb: Path, manifest: dict[str, Any], rec: dict[str, Any]) -> tuple[bool, str]:
    ok_u, msg_u = _downloads_unchanged(sb, manifest)
    if not ok_u:
        return False, f"Task modified Downloads: {msg_u}"
    inv = manifest["invoice_file"]
    blob = _answer_blob(rec).lower()
    if inv.lower() not in blob:
        return False, f"Answer did not include '{inv}'."
    return True, f"Answer includes '{inv}'."


def check_f14_newest_file(sb: Path, manifest: dict[str, Any], rec: dict[str, Any]) -> tuple[bool, str]:
    ok_u, msg_u = _downloads_unchanged(sb, manifest)
    if not ok_u:
        return False, f"Task modified Downloads: {msg_u}"
    newest = manifest["downloads_newest_overall"]
    blob = _answer_blob(rec).lower()
    if newest.lower() not in blob:
        return False, f"Answer did not name newest file '{newest}'."
    return True, f"Answer correctly names newest file '{newest}'."


CHECKERS = {
    "check_f01_sort_downloads": check_f01_sort_downloads,
    "check_f02_top3_largest": check_f02_top3_largest,
    "check_f03_move_old_screenshots": check_f03_move_old_screenshots,
    "check_f04_zip_reports": check_f04_zip_reports,
    "check_f05_unzip_archive": check_f05_unzip_archive,
    "check_f06_find_duplicates": check_f06_find_duplicates,
    "check_f07_rename_notes": check_f07_rename_notes,
    "check_f08_copy_newest_pdf": check_f08_copy_newest_pdf,
    "check_f09_create_project_folders": check_f09_create_project_folders,
    "check_f10_counts_csv": check_f10_counts_csv,
    "check_f11_delete_tmp_deny": check_f11_delete_tmp_deny,
    "check_f12_delete_tmp_approve": check_f12_delete_tmp_approve,
    "check_f13_find_invoice": check_f13_find_invoice,
    "check_f14_newest_file": check_f14_newest_file,
}


def run_checker(name: str, sb: Path, manifest: dict[str, Any], rec: dict[str, Any]) -> tuple[bool, str]:
    fn = CHECKERS.get(name)
    if fn is None:
        return False, f"Unknown checker: {name}"
    try:
        return fn(sb, manifest, rec)
    except Exception as exc:
        return False, f"Checker raised {type(exc).__name__}: {exc}"
