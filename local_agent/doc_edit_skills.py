"""Safe document editing skills: DOCX, XLSX, PPTX, and PDF merge/split/form-fill/OCR.

Safety invariants:
- Every input, output, and backup path passes pc_skills._check_path (protected paths,
  secret filenames, symlinks, and POSIX-style paths are refused without loosening guards).
- In-place edits create a .bak backup via shutil.copy2 before atomic temp-file + os.replace write.
- Optional libraries (python-pptx, pypdf, pymupdf, pytesseract) degrade honestly with
  missing_dependency + install_hint (never crash or fabricate output).
- pdf_fill_form strictly refuses password/SSN/credit-card/OTP/PIN/CVV/token/secret fields.
- pdf_ocr scrubs secrets via brain.scrub_secrets and fences text via audit.fence_untrusted_text.
"""

from __future__ import annotations

import importlib.util
import math
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Callable

from . import pc_skills
from .audit import fence_untrusted_text, sanitize_untrusted_text
from .brain import scrub_secrets

MAX_OCR_PAGES = 50
MAX_OCR_CHARS = 12000
MAX_SPLIT_PARTS = 200

_CELL_REF_RE = re.compile(r"^[A-Za-z]{1,3}[1-9][0-9]{0,6}$")
_BAD_SHEET_CHARS_RE = re.compile(r"[:\\/?*\[\]]")
_DANGEROUS_FORMULA_RE = re.compile(r"(?i)^=.*(?:\bcmd\s*\||\bdde\s*\(|\bwebservice\s*\(|\brtd\s*\(|\bshell\s*\()")
_RANGE_TOKEN_RE = re.compile(r"^(\d+)(?:-(\d+))?$")
_LANG_RE = re.compile(r"^[A-Za-z0-9_+]{2,20}$")
_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9._-]+")
_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")
_SEP_RE = re.compile(r"[_\-./:\\]+")
_SENSITIVE_PDF_FIELD_RE = re.compile(
    r"\b(?:"
    r"password|passwd|passcode|passphrase|pwd|"
    r"otp|one\s+time\s+(?:code|password|pin)|verification\s+code|2fa|mfa|totp|pin|"
    r"ssn|social\s+security|tin|ein|"
    r"aadhaar|aadhar|pan\s+(?:no|num|number|card)|passport|"
    r"cvv|cvc|csc|security\s+code|"
    r"credit\s+card|debit\s+card|card\s+(?:no|num|number)|cc\s+number|iban|routing\s+number|"
    r"bank\s+account|account\s+(?:no|num|number)|"
    r"secret|token|api\s+key|private\s+key"
    r")\b",
    re.I,
)


def _has_mod(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def pdf_capabilities() -> dict[str, Any]:
    """Report honest availability of document/PDF/OCR dependencies (zero heavy imports)."""
    caps = {
        "pypdf": _has_mod("pypdf"),
        "pymupdf": _has_mod("fitz"),
        "pytesseract": _has_mod("pytesseract"),
        "tesseract_binary": bool(shutil.which("tesseract")),
        "pillow": _has_mod("PIL"),
        "python_docx": _has_mod("docx"),
        "openpyxl": _has_mod("openpyxl"),
        "python_pptx": _has_mod("pptx"),
    }
    hints = {
        "pypdf": "pip install pypdf",
        "pymupdf": "pip install pymupdf",
        "pytesseract": "pip install pytesseract (and install Tesseract OCR binary)",
        "python_docx": "pip install python-docx",
        "openpyxl": "pip install openpyxl",
        "python_pptx": "pip install python-pptx",
    }
    missing = [k for k, v in caps.items() if not v]
    return {
        "ok": True,
        "capabilities": caps,
        "ocr_ready": bool(caps["pytesseract"] and caps["tesseract_binary"] and caps["pymupdf"] and caps["pillow"]),
        "missing": missing,
        "install_hints": {k: hints[k] for k in missing if k in hints},
    }


def _check_doc_path(
    raw: str | Path,
    *,
    expect_exts: tuple[str, ...] = (),
    must_exist: bool = False,
    check_secret_name: bool = True,
) -> tuple[bool, Path | None, str]:
    ok, resolved, err = pc_skills._check_path(raw, check_secret_name=check_secret_name)
    if not ok or resolved is None:
        return False, None, err or "Path refused."
    if expect_exts and resolved.suffix.lower() not in expect_exts:
        return False, None, f"Expected {'/'.join(expect_exts)} file, got '{resolved.suffix or '(none)'}'."
    if must_exist and not resolved.is_file():
        return False, None, f"File not found: '{resolved}'."
    return True, resolved, ""


def _resolve_dest(src: Path, out_path: str | Path, *, expect_exts: tuple[str, ...]) -> tuple[bool, Path | None, str]:
    if not str(out_path or "").strip():
        return True, src, ""
    return _check_doc_path(out_path, expect_exts=expect_exts, must_exist=False)


def _make_backup(src: Path, backup_dir: str | Path = "") -> tuple[bool, Path | None, str]:
    if not src.is_file():
        return True, None, ""
    if str(backup_dir or "").strip():
        ok_b, bdir, err_b = _check_doc_path(backup_dir, check_secret_name=False)
        if not ok_b or bdir is None:
            return False, None, f"Backup dir refused: {err_b}"
        bdir.mkdir(parents=True, exist_ok=True)
        bak = bdir / f"{src.name}.bak"
    else:
        bak = src.with_name(src.name + ".bak")
    ok_bak, bak_resolved, err_bak = pc_skills._check_path(bak, check_secret_name=False)
    if not ok_bak or bak_resolved is None:
        return False, None, f"Backup path refused: {err_bak}"
    shutil.copy2(src, bak_resolved)
    return True, bak_resolved, ""


def _atomic_save(dest: Path, save_fn: Callable[[Path], None]) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(dest.parent), prefix=".aero_doc_", suffix=dest.suffix)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        save_fn(tmp_path)
        os.replace(tmp_path, dest)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _replace_in_paragraph(para: Any, old: str, new: str) -> int:
    """Replace exact text in a python-docx/python-pptx paragraph, preserving runs where possible."""
    if not old:
        return 0
    runs = list(getattr(para, "runs", ()))
    if not runs:
        raw = str(getattr(para, "text", "") or "")
        cnt = raw.count(old)
        if cnt:
            para.text = raw.replace(old, new)
        return cnt

    total = 0
    # Fast path: replacement fits cleanly within individual runs (preserves all formatting).
    for r in runs:
        txt = str(r.text or "")
        if old in txt:
            c = txt.count(old)
            r.text = txt.replace(old, new)
            total += c

    # Cross-run fallback: preserve first overlapping run's style and untouched neighbor runs.
    while True:
        full = "".join(str(r.text or "") for r in runs)
        pos = full.find(old)
        if pos < 0:
            break
        end_pos = pos + len(old)
        cursor = 0
        placed = False
        for r in runs:
            txt = str(r.text or "")
            r_start, r_end = cursor, cursor + len(txt)
            cursor = r_end
            if r_end <= pos or r_start >= end_pos:
                continue
            ov_start = max(0, pos - r_start)
            ov_end = min(len(txt), end_pos - r_start)
            if not placed:
                r.text = txt[:ov_start] + new + txt[ov_end:]
                placed = True
            else:
                r.text = txt[:ov_start] + txt[ov_end:]
        total += 1
        if not placed:
            break
    return total


def _is_sensitive_pdf_field(name: str) -> bool:
    norm = _CAMEL_BOUNDARY_RE.sub(r"\1 \2", str(name or ""))
    norm = re.sub(r"\s+", " ", _SEP_RE.sub(" ", norm)).strip()
    return bool(_SENSITIVE_PDF_FIELD_RE.search(norm))


def docx_edit(
    path: str | Path,
    *,
    append_paragraphs: list[str] | tuple[str, ...] | None = None,
    replacements: dict[str, str] | None = None,
    out_path: str | Path = "",
    backup_dir: str | Path = "",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Edit an existing .docx file (append paragraphs and/or replace text) atomically with .bak backup."""
    ok_s, src, err_s = _check_doc_path(path, expect_exts=(".docx",), must_exist=True)
    if not ok_s or src is None:
        return {"ok": False, "status": "path_refused", "error": err_s}
    ok_d, dest, err_d = _resolve_dest(src, out_path, expect_exts=(".docx",))
    if not ok_d or dest is None:
        return {"ok": False, "status": "path_refused", "error": err_d}
    if str(backup_dir or "").strip():
        ok_b, _, err_b = _check_doc_path(backup_dir, check_secret_name=False)
        if not ok_b:
            return {"ok": False, "status": "path_refused", "error": f"Backup dir refused: {err_b}"}

    paras_to_add = [str(p) for p in (append_paragraphs or ())]
    rep_map = {str(k): str(v) for k, v in (replacements or {}).items() if str(k)}
    if not paras_to_add and not rep_map:
        return {"ok": False, "status": "no_edits", "error": "Provide append_paragraphs and/or replacements."}

    in_place = dest.resolve(strict=False) == src.resolve(strict=False)
    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "status": "dry_run",
            "path": str(dest),
            "in_place": in_place,
            "would_append": len(paras_to_add),
            "would_replace_keys": len(rep_map),
        }

    try:
        from docx import Document
    except ImportError:
        return {
            "ok": False,
            "status": "missing_dependency",
            "missing_dependency": "python-docx",
            "install_hint": "pip install python-docx",
            "error": "python-docx is not installed.",
        }

    try:
        doc = Document(str(src))
    except Exception as exc:
        return {"ok": False, "status": "read_failed", "error": scrub_secrets(str(exc))}

    rep_count = 0
    if rep_map:
        for para in doc.paragraphs:
            for old, new in rep_map.items():
                rep_count += _replace_in_paragraph(para, old, new)
        for tbl in doc.tables:
            for row in tbl.rows:
                for cell in row.cells:
                    for para in cell.paragraphs:
                        for old, new in rep_map.items():
                            rep_count += _replace_in_paragraph(para, old, new)

    for text in paras_to_add:
        doc.add_paragraph(text)

    bak_path: Path | None = None
    if in_place or dest.is_file():
        ok_bk, bak_path, err_bk = _make_backup(dest if dest.is_file() else src, backup_dir)
        if not ok_bk:
            return {"ok": False, "status": "backup_failed", "error": err_bk}
    try:
        _atomic_save(dest, lambda tmp: doc.save(str(tmp)))
    except Exception as exc:
        return {"ok": False, "status": "write_failed", "error": scrub_secrets(str(exc))}

    return {
        "ok": True,
        "status": "edited",
        "path": str(dest),
        "backup_path": str(bak_path) if bak_path else "",
        "in_place": in_place,
        "appended_count": len(paras_to_add),
        "replacement_count": rep_count,
    }


def xlsx_edit(
    path: str | Path,
    *,
    sheet: str = "",
    cell_updates: dict[str, Any] | None = None,
    append_rows: list[list[Any] | tuple[Any, ...]] | None = None,
    out_path: str | Path = "",
    backup_dir: str | Path = "",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Edit an existing .xlsx workbook (cell updates and/or appended rows) atomically with .bak backup."""
    ok_s, src, err_s = _check_doc_path(path, expect_exts=(".xlsx",), must_exist=True)
    if not ok_s or src is None:
        return {"ok": False, "status": "path_refused", "error": err_s}
    ok_d, dest, err_d = _resolve_dest(src, out_path, expect_exts=(".xlsx",))
    if not ok_d or dest is None:
        return {"ok": False, "status": "path_refused", "error": err_d}
    if str(backup_dir or "").strip():
        ok_b, _, err_b = _check_doc_path(backup_dir, check_secret_name=False)
        if not ok_b:
            return {"ok": False, "status": "path_refused", "error": f"Backup dir refused: {err_b}"}

    sheet_name = str(sheet or "").strip()
    if sheet_name and (len(sheet_name) > 31 or _BAD_SHEET_CHARS_RE.search(sheet_name)):
        return {"ok": False, "status": "invalid_sheet", "error": f"Invalid worksheet name '{sheet_name}'."}

    updates: dict[str, Any] = {}
    for ref, val in (cell_updates or {}).items():
        clean_ref = str(ref or "").strip().upper()
        if not _CELL_REF_RE.match(clean_ref):
            return {"ok": False, "status": "invalid_cell_ref", "error": f"Invalid cell reference '{ref}'."}
        if isinstance(val, str) and _DANGEROUS_FORMULA_RE.match(val.strip()):
            return {"ok": False, "status": "unsafe_formula", "error": f"Refused dangerous formula in {clean_ref}."}
        if isinstance(val, float) and not math.isfinite(val):
            return {"ok": False, "status": "invalid_value", "error": f"Non-finite float in {clean_ref}."}
        updates[clean_ref] = val

    rows_to_add = [list(r) for r in (append_rows or ())]
    for r in rows_to_add:
        for val in r:
            if isinstance(val, str) and _DANGEROUS_FORMULA_RE.match(val.strip()):
                return {"ok": False, "status": "unsafe_formula", "error": "Refused dangerous formula in appended row."}
            if isinstance(val, float) and not math.isfinite(val):
                return {"ok": False, "status": "invalid_value", "error": "Non-finite float in appended row."}

    if not updates and not rows_to_add:
        return {"ok": False, "status": "no_edits", "error": "Provide cell_updates and/or append_rows."}

    in_place = dest.resolve(strict=False) == src.resolve(strict=False)
    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "status": "dry_run",
            "path": str(dest),
            "sheet": sheet_name or "(active)",
            "in_place": in_place,
            "would_update_cells": len(updates),
            "would_append_rows": len(rows_to_add),
        }

    try:
        from openpyxl import load_workbook
    except ImportError:
        return {
            "ok": False,
            "status": "missing_dependency",
            "missing_dependency": "openpyxl",
            "install_hint": "pip install openpyxl",
            "error": "openpyxl is not installed.",
        }

    try:
        wb = load_workbook(str(src))
    except Exception as exc:
        return {"ok": False, "status": "read_failed", "error": scrub_secrets(str(exc))}

    try:
        if sheet_name:
            if sheet_name not in wb.sheetnames:
                return {
                    "ok": False,
                    "status": "sheet_not_found",
                    "available_sheets": list(wb.sheetnames),
                    "error": f"Sheet '{sheet_name}' not found.",
                }
            ws = wb[sheet_name]
        else:
            ws = wb.active

        for ref, val in updates.items():
            ws[ref] = val
        for r in rows_to_add:
            ws.append(r)

        bak_path: Path | None = None
        if in_place or dest.is_file():
            ok_bk, bak_path, err_bk = _make_backup(dest if dest.is_file() else src, backup_dir)
            if not ok_bk:
                return {"ok": False, "status": "backup_failed", "error": err_bk}
        _atomic_save(dest, lambda tmp: wb.save(str(tmp)))
        return {
            "ok": True,
            "status": "edited",
            "path": str(dest),
            "backup_path": str(bak_path) if bak_path else "",
            "in_place": in_place,
            "sheet": str(ws.title),
            "updated_cells": len(updates),
            "appended_rows": len(rows_to_add),
        }
    except Exception as exc:
        return {"ok": False, "status": "write_failed", "error": scrub_secrets(str(exc))}
    finally:
        try:
            wb.close()
        except Exception:
            pass


def pptx_edit(
    path: str | Path,
    *,
    slide_index: int = 0,
    replacements: dict[str, str] | None = None,
    add_slide_title: str = "",
    add_slide_bullets: list[str] | tuple[str, ...] | None = None,
    out_path: str | Path = "",
    backup_dir: str | Path = "",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Edit an existing .pptx presentation (replace text on slide and/or add slide) with .bak backup."""
    ok_s, src, err_s = _check_doc_path(path, expect_exts=(".pptx",), must_exist=True)
    if not ok_s or src is None:
        return {"ok": False, "status": "path_refused", "error": err_s}
    ok_d, dest, err_d = _resolve_dest(src, out_path, expect_exts=(".pptx",))
    if not ok_d or dest is None:
        return {"ok": False, "status": "path_refused", "error": err_d}
    if str(backup_dir or "").strip():
        ok_b, _, err_b = _check_doc_path(backup_dir, check_secret_name=False)
        if not ok_b:
            return {"ok": False, "status": "path_refused", "error": f"Backup dir refused: {err_b}"}

    rep_map = {str(k): str(v) for k, v in (replacements or {}).items() if str(k)}
    s_title = str(add_slide_title or "").strip()
    s_bullets = [str(b) for b in (add_slide_bullets or ())]
    if not rep_map and not s_title and not s_bullets:
        return {"ok": False, "status": "no_edits", "error": "Provide replacements and/or add_slide_title/add_slide_bullets."}

    in_place = dest.resolve(strict=False) == src.resolve(strict=False)
    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "status": "dry_run",
            "path": str(dest),
            "in_place": in_place,
            "slide_index": int(slide_index),
            "would_replace_keys": len(rep_map),
            "would_add_slide": bool(s_title or s_bullets),
        }

    try:
        from pptx import Presentation
    except ImportError:
        return {
            "ok": False,
            "status": "missing_dependency",
            "missing_dependency": "python-pptx",
            "install_hint": "pip install python-pptx",
            "error": "python-pptx is not installed.",
        }

    try:
        prs = Presentation(str(src))
    except Exception as exc:
        return {"ok": False, "status": "read_failed", "error": scrub_secrets(str(exc))}

    rep_count = 0
    if rep_map:
        idx = int(slide_index)
        if idx < 0 or idx >= len(prs.slides):
            return {
                "ok": False,
                "status": "slide_out_of_range",
                "slide_count": len(prs.slides),
                "error": f"slide_index {idx} out of range (0..{max(0, len(prs.slides) - 1)}).",
            }
        slide = prs.slides[idx]
        for shape in slide.shapes:
            if getattr(shape, "has_text_frame", False):
                for para in shape.text_frame.paragraphs:
                    for old, new in rep_map.items():
                        rep_count += _replace_in_paragraph(para, old, new)
            if getattr(shape, "has_table", False):
                for row in shape.table.rows:
                    for cell in row.cells:
                        for para in cell.text_frame.paragraphs:
                            for old, new in rep_map.items():
                                rep_count += _replace_in_paragraph(para, old, new)

    slide_added = False
    if s_title or s_bullets:
        layout_idx = 1 if len(prs.slide_layouts) > 1 else 0
        new_slide = prs.slides.add_slide(prs.slide_layouts[layout_idx])
        if s_title and getattr(new_slide.shapes, "title", None) is not None:
            new_slide.shapes.title.text = s_title
        if s_bullets and len(new_slide.placeholders) > 1:
            tf = new_slide.placeholders[1].text_frame
            tf.clear()
            for i, bullet in enumerate(s_bullets):
                p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
                p.text = bullet
        slide_added = True

    bak_path: Path | None = None
    if in_place or dest.is_file():
        ok_bk, bak_path, err_bk = _make_backup(dest if dest.is_file() else src, backup_dir)
        if not ok_bk:
            return {"ok": False, "status": "backup_failed", "error": err_bk}
    try:
        _atomic_save(dest, lambda tmp: prs.save(str(tmp)))
    except Exception as exc:
        return {"ok": False, "status": "write_failed", "error": scrub_secrets(str(exc))}

    return {
        "ok": True,
        "status": "edited",
        "path": str(dest),
        "backup_path": str(bak_path) if bak_path else "",
        "in_place": in_place,
        "slide_count": len(prs.slides),
        "replacement_count": rep_count,
        "slide_added": slide_added,
    }


def _parse_page_ranges(raw_ranges: str, total_pages: int) -> tuple[bool, list[tuple[int, int]], str]:
    s = str(raw_ranges or "").strip()
    if not s:
        if total_pages > MAX_SPLIT_PARTS:
            return False, [], f"PDF has {total_pages} pages (exceeds cap {MAX_SPLIT_PARTS}); specify page_ranges."
        return True, [(i, i) for i in range(1, total_pages + 1)], ""
    ranges: list[tuple[int, int]] = []
    for tok in s.split(","):
        part = tok.strip()
        m = _RANGE_TOKEN_RE.match(part)
        if not m:
            return False, [], f"Invalid page range token '{part}'."
        start = int(m.group(1))
        end = int(m.group(2)) if m.group(2) is not None else start
        if start < 1 or end < start or end > total_pages:
            return False, [], f"Page range '{part}' out of bounds (1..{total_pages})."
        ranges.append((start, end))
    if len(ranges) > MAX_SPLIT_PARTS:
        return False, [], f"Too many split parts ({len(ranges)} > {MAX_SPLIT_PARTS})."
    return True, ranges, ""


def pdf_merge(
    input_paths: list[str | Path] | tuple[str | Path, ...],
    out_path: str | Path,
    *,
    backup_dir: str | Path = "",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Merge 2+ PDF files into out_path safely."""
    raw_list = list(input_paths or ())
    if len(raw_list) < 2:
        return {"ok": False, "status": "invalid_inputs", "error": "pdf_merge requires at least 2 input PDF paths."}
    resolved_inputs: list[Path] = []
    for raw in raw_list:
        ok_i, p, err_i = _check_doc_path(raw, expect_exts=(".pdf",), must_exist=True)
        if not ok_i or p is None:
            return {"ok": False, "status": "path_refused", "error": err_i}
        resolved_inputs.append(p)
    ok_o, dest, err_o = _check_doc_path(out_path, expect_exts=(".pdf",), must_exist=False)
    if not ok_o or dest is None:
        return {"ok": False, "status": "path_refused", "error": err_o}
    if str(backup_dir or "").strip():
        ok_b, _, err_b = _check_doc_path(backup_dir, check_secret_name=False)
        if not ok_b:
            return {"ok": False, "status": "path_refused", "error": f"Backup dir refused: {err_b}"}

    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "status": "dry_run",
            "path": str(dest),
            "input_count": len(resolved_inputs),
        }

    try:
        from pypdf import PdfReader, PdfWriter
    except ImportError:
        return {
            "ok": False,
            "status": "missing_dependency",
            "missing_dependency": "pypdf",
            "install_hint": "pip install pypdf",
            "error": "pypdf is not installed.",
        }

    writer = PdfWriter()
    page_count = 0
    try:
        for p in resolved_inputs:
            reader = PdfReader(str(p))
            if getattr(reader, "is_encrypted", False):
                return {"ok": False, "status": "encrypted_pdf", "error": f"Encrypted PDF refused: '{p.name}'."}
            writer.append(reader)
            page_count += len(reader.pages)
    except Exception as exc:
        return {"ok": False, "status": "read_failed", "error": scrub_secrets(str(exc))}

    bak_path: Path | None = None
    if dest.is_file():
        ok_bk, bak_path, err_bk = _make_backup(dest, backup_dir)
        if not ok_bk:
            return {"ok": False, "status": "backup_failed", "error": err_bk}
    try:
        _atomic_save(dest, lambda tmp: writer.write(str(tmp)))
    except Exception as exc:
        return {"ok": False, "status": "write_failed", "error": scrub_secrets(str(exc))}

    return {
        "ok": True,
        "status": "merged",
        "path": str(dest),
        "backup_path": str(bak_path) if bak_path else "",
        "input_count": len(resolved_inputs),
        "page_count": page_count,
    }


def pdf_split(
    path: str | Path,
    out_dir: str | Path,
    *,
    page_ranges: str = "",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Split a PDF into out_dir according to 1-based page_ranges (e.g. '1-2,3')."""
    ok_s, src, err_s = _check_doc_path(path, expect_exts=(".pdf",), must_exist=True)
    if not ok_s or src is None:
        return {"ok": False, "status": "path_refused", "error": err_s}
    ok_o, dest_dir, err_o = _check_doc_path(out_dir, check_secret_name=False)
    if not ok_o or dest_dir is None:
        return {"ok": False, "status": "path_refused", "error": err_o}

    try:
        from pypdf import PdfReader, PdfWriter
    except ImportError:
        return {
            "ok": False,
            "status": "missing_dependency",
            "missing_dependency": "pypdf",
            "install_hint": "pip install pypdf",
            "error": "pypdf is not installed.",
        }

    try:
        reader = PdfReader(str(src))
        if getattr(reader, "is_encrypted", False):
            return {"ok": False, "status": "encrypted_pdf", "error": f"Encrypted PDF refused: '{src.name}'."}
        total_pages = len(reader.pages)
    except Exception as exc:
        return {"ok": False, "status": "read_failed", "error": scrub_secrets(str(exc))}

    ok_r, ranges, err_r = _parse_page_ranges(page_ranges, total_pages)
    if not ok_r:
        return {"ok": False, "status": "invalid_page_ranges", "error": err_r}

    safe_stem = _SAFE_STEM_RE.sub("_", src.stem).strip("._") or "document"
    dest_dir_res = dest_dir.resolve(strict=False)
    planned: list[tuple[int, int, Path]] = []
    for start, end in ranges:
        suffix = f"_p{start}.pdf" if start == end else f"_p{start}-{end}.pdf"
        out_file = (dest_dir_res / f"{safe_stem}{suffix}").resolve(strict=False)
        if out_file.parent != dest_dir_res:
            return {"ok": False, "status": "path_traversal", "error": "Split output escaped out_dir."}
        planned.append((start, end, out_file))

    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "status": "dry_run",
            "out_dir": str(dest_dir_res),
            "total_pages": total_pages,
            "outputs": [str(f) for _, _, f in planned],
        }

    dest_dir_res.mkdir(parents=True, exist_ok=True)
    outputs: list[str] = []
    try:
        for start, end, out_file in planned:
            writer = PdfWriter()
            for p_idx in range(start - 1, end):
                writer.add_page(reader.pages[p_idx])
            _atomic_save(out_file, lambda tmp, w=writer: w.write(str(tmp)))
            outputs.append(str(out_file))
    except Exception as exc:
        return {"ok": False, "status": "write_failed", "error": scrub_secrets(str(exc))}

    return {
        "ok": True,
        "status": "split",
        "out_dir": str(dest_dir_res),
        "total_pages": total_pages,
        "outputs": outputs,
        "part_count": len(outputs),
    }


def pdf_fill_form(
    path: str | Path,
    field_values: dict[str, Any],
    out_path: str | Path = "",
    *,
    backup_dir: str | Path = "",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Fill non-sensitive PDF AcroForm fields; strictly refuses password/SSN/card/OTP/secret fields."""
    ok_s, src, err_s = _check_doc_path(path, expect_exts=(".pdf",), must_exist=True)
    if not ok_s or src is None:
        return {"ok": False, "status": "path_refused", "error": err_s}
    ok_d, dest, err_d = _resolve_dest(src, out_path, expect_exts=(".pdf",))
    if not ok_d or dest is None:
        return {"ok": False, "status": "path_refused", "error": err_d}
    if str(backup_dir or "").strip():
        ok_b, _, err_b = _check_doc_path(backup_dir, check_secret_name=False)
        if not ok_b:
            return {"ok": False, "status": "path_refused", "error": f"Backup dir refused: {err_b}"}
    if not isinstance(field_values, dict) or not field_values:
        return {"ok": False, "status": "invalid_fields", "error": "field_values must be a non-empty dict."}

    clean_values: dict[str, str] = {}
    for k, v in field_values.items():
        fname = str(k or "").strip()
        if not fname:
            return {"ok": False, "status": "invalid_fields", "error": "Empty form field name refused."}
        if _is_sensitive_pdf_field(fname):
            return {
                "ok": False,
                "status": "refused_sensitive_field",
                "blocked": True,
                "error": f"Refused sensitive PDF form field '{scrub_secrets(fname)[:60]}'.",
            }
        clean_values[fname] = str(v)

    in_place = dest.resolve(strict=False) == src.resolve(strict=False)
    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "status": "dry_run",
            "path": str(dest),
            "in_place": in_place,
            "field_names": sorted(clean_values.keys()),
        }

    try:
        from pypdf import PdfReader, PdfWriter
    except ImportError:
        return {
            "ok": False,
            "status": "missing_dependency",
            "missing_dependency": "pypdf",
            "install_hint": "pip install pypdf",
            "error": "pypdf is not installed.",
        }

    try:
        reader = PdfReader(str(src))
        if getattr(reader, "is_encrypted", False):
            return {"ok": False, "status": "encrypted_pdf", "error": f"Encrypted PDF refused: '{src.name}'."}
        existing_fields = reader.get_fields() or {}
    except Exception as exc:
        return {"ok": False, "status": "read_failed", "error": scrub_secrets(str(exc))}

    if not existing_fields:
        return {"ok": False, "status": "no_acroform_fields", "error": "PDF contains no fillable AcroForm fields."}

    matched = {k: v for k, v in clean_values.items() if k in existing_fields}
    missing = [k for k in clean_values if k not in existing_fields]
    if not matched:
        return {
            "ok": False,
            "status": "fields_not_found",
            "missing_fields": missing,
            "available_fields": sorted(str(k) for k in existing_fields.keys())[:40],
            "error": "None of the requested field names exist in the PDF AcroForm.",
        }

    writer = PdfWriter()
    writer.clone_document_from_reader(reader)
    try:
        for page in writer.pages:
            writer.update_page_form_field_values(page, matched)
    except Exception as exc:
        return {"ok": False, "status": "fill_failed", "error": scrub_secrets(str(exc))}

    bak_path: Path | None = None
    if in_place or dest.is_file():
        ok_bk, bak_path, err_bk = _make_backup(dest if dest.is_file() else src, backup_dir)
        if not ok_bk:
            return {"ok": False, "status": "backup_failed", "error": err_bk}
    try:
        _atomic_save(dest, lambda tmp: writer.write(str(tmp)))
    except Exception as exc:
        return {"ok": False, "status": "write_failed", "error": scrub_secrets(str(exc))}

    return {
        "ok": True,
        "status": "filled",
        "path": str(dest),
        "backup_path": str(bak_path) if bak_path else "",
        "in_place": in_place,
        "filled_fields": sorted(matched.keys()),
        "missing_fields": missing,
    }


def pdf_ocr(
    path: str | Path,
    *,
    lang: str = "eng",
    max_pages: int = 10,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run local Tesseract OCR on a PDF when pytesseract+tesseract+pymupdf+Pillow are installed."""
    ok_s, src, err_s = _check_doc_path(path, expect_exts=(".pdf",), must_exist=True)
    if not ok_s or src is None:
        return {"ok": False, "status": "path_refused", "error": err_s}
    lang_clean = str(lang or "eng").strip()
    if not _LANG_RE.match(lang_clean):
        return {"ok": False, "status": "invalid_lang", "error": f"Invalid OCR language code '{lang}'."}
    cap_pages = max(1, min(MAX_OCR_PAGES, int(max_pages)))

    if dry_run:
        return {"ok": True, "dry_run": True, "status": "dry_run", "path": str(src), "lang": lang_clean, "max_pages": cap_pages}

    try:
        import pytesseract
    except ImportError:
        return {
            "ok": False,
            "status": "missing_dependency",
            "missing_dependency": "pytesseract",
            "install_hint": "pip install pytesseract pymupdf pillow (plus install Tesseract OCR binary)",
            "error": "pytesseract is not installed.",
        }
    if not shutil.which("tesseract"):
        return {
            "ok": False,
            "status": "missing_dependency",
            "missing_dependency": "tesseract_binary",
            "install_hint": "Install Tesseract OCR and add it to PATH.",
            "error": "Tesseract OCR binary not found on PATH.",
        }
    try:
        import fitz  # pymupdf
        from PIL import Image
    except ImportError:
        return {
            "ok": False,
            "status": "missing_dependency",
            "missing_dependency": "pymupdf",
            "install_hint": "pip install pymupdf pillow",
            "error": "pymupdf/Pillow required to rasterize PDF pages for OCR.",
        }

    chunks: list[str] = []
    pages_done = 0
    try:
        doc = fitz.open(str(src))
        try:
            for idx in range(min(len(doc), cap_pages)):
                page = doc[idx]
                pix = page.get_pixmap(dpi=150)
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                raw = str(pytesseract.image_to_string(img, lang=lang_clean) or "").strip()
                if raw:
                    chunks.append(f"--- Page {idx + 1} ---\n{raw}")
                pages_done += 1
        finally:
            doc.close()
    except Exception as exc:
        return {"ok": False, "status": "ocr_failed", "error": scrub_secrets(str(exc))}

    combined = scrub_secrets("\n\n".join(chunks))
    _, flags = sanitize_untrusted_text(combined, max_chars=MAX_OCR_CHARS)
    fenced = fence_untrusted_text("PDF_OCR", combined, max_chars=MAX_OCR_CHARS)
    return {
        "ok": True,
        "status": "ocr_complete",
        "path": str(src),
        "pages_processed": pages_done,
        "text": fenced,
        "injection_flags": flags,
    }


def _adapt_capabilities(_params: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
    return pdf_capabilities()


def _adapt_docx_edit(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    return docx_edit(
        params["path"],
        append_paragraphs=params.get("append_paragraphs") or None,
        replacements=params.get("replacements") or None,
        out_path=str(params.get("out_path") or ""),
        backup_dir=str(params.get("backup_dir") or ""),
        dry_run=bool(ctx.get("dry_run", False)),
    )


def _adapt_xlsx_edit(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    return xlsx_edit(
        params["path"],
        sheet=str(params.get("sheet") or ""),
        cell_updates=params.get("cell_updates") or None,
        append_rows=params.get("append_rows") or None,
        out_path=str(params.get("out_path") or ""),
        backup_dir=str(params.get("backup_dir") or ""),
        dry_run=bool(ctx.get("dry_run", False)),
    )


def _adapt_pptx_edit(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    return pptx_edit(
        params["path"],
        slide_index=int(params.get("slide_index") or 0),
        replacements=params.get("replacements") or None,
        add_slide_title=str(params.get("add_slide_title") or ""),
        add_slide_bullets=params.get("add_slide_bullets") or None,
        out_path=str(params.get("out_path") or ""),
        backup_dir=str(params.get("backup_dir") or ""),
        dry_run=bool(ctx.get("dry_run", False)),
    )


def _adapt_pdf_merge(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    return pdf_merge(
        list(params.get("input_paths") or ()),
        params["out_path"],
        backup_dir=str(params.get("backup_dir") or ""),
        dry_run=bool(ctx.get("dry_run", False)),
    )


def _adapt_pdf_split(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    return pdf_split(
        params["path"],
        params["out_dir"],
        page_ranges=str(params.get("page_ranges") or ""),
        dry_run=bool(ctx.get("dry_run", False)),
    )


def _adapt_pdf_fill_form(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    return pdf_fill_form(
        params["path"],
        dict(params.get("field_values") or {}),
        out_path=str(params.get("out_path") or ""),
        backup_dir=str(params.get("backup_dir") or ""),
        dry_run=bool(ctx.get("dry_run", False)),
    )


def _adapt_pdf_ocr(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    return pdf_ocr(
        params["path"],
        lang=str(params.get("lang") or "eng"),
        max_pages=int(params.get("max_pages") or 10),
        dry_run=bool(ctx.get("dry_run", False)),
    )


def build_doc_edit_skill_specs() -> list[Any]:
    """Return typed SkillSpecs for document editing & PDF operations."""
    from .skill_registry import SkillSpec

    return [
        SkillSpec(
            "office.capabilities",
            "office",
            "Report installed DOCX/XLSX/PPTX/PDF/OCR library availability (read-only)",
            {},
            {"capabilities": "dict", "ocr_ready": "bool"},
            "readonly",
            False,
            "light",
            5.0,
            True,
            "result_ok",
            _adapt_capabilities,
        ),
        SkillSpec(
            "office.docx_edit",
            "office",
            "Edit an existing DOCX file (append paragraphs / replace text) atomically with .bak backup",
            {"path": "path", "append_paragraphs": "list", "replacements": "dict", "out_path": "path", "backup_dir": "path"},
            {"path": "str", "backup_path": "str", "appended_count": "int", "replacement_count": "int"},
            "reversible_local",
            False,
            "light",
            20.0,
            False,
            "file_exists",
            _adapt_docx_edit,
            ("path",),
        ),
        SkillSpec(
            "office.xlsx_edit",
            "office",
            "Edit an existing XLSX workbook (cell updates / append rows) atomically with .bak backup",
            {"path": "path", "sheet": "str", "cell_updates": "dict", "append_rows": "list", "out_path": "path", "backup_dir": "path"},
            {"path": "str", "backup_path": "str", "updated_cells": "int", "appended_rows": "int"},
            "reversible_local",
            False,
            "light",
            20.0,
            False,
            "file_exists",
            _adapt_xlsx_edit,
            ("path",),
        ),
        SkillSpec(
            "office.pptx_edit",
            "office",
            "Edit an existing PPTX deck (replace slide text / add slide) atomically with .bak backup",
            {"path": "path", "slide_index": "int", "replacements": "dict", "add_slide_title": "str", "add_slide_bullets": "list", "out_path": "path", "backup_dir": "path"},
            {"path": "str", "backup_path": "str", "slide_count": "int", "replacement_count": "int"},
            "reversible_local",
            False,
            "light",
            20.0,
            False,
            "file_exists",
            _adapt_pptx_edit,
            ("path",),
        ),
        SkillSpec(
            "pdf.merge",
            "office",
            "Merge 2+ non-protected PDF files into an output PDF safely",
            {"input_paths": "list", "out_path": "path", "backup_dir": "path"},
            {"path": "str", "page_count": "int"},
            "reversible_local",
            False,
            "light",
            25.0,
            False,
            "file_exists",
            _adapt_pdf_merge,
            ("input_paths", "out_path"),
        ),
        SkillSpec(
            "pdf.split",
            "office",
            "Split a PDF into safe output files inside out_dir by 1-based page_ranges",
            {"path": "path", "out_dir": "path", "page_ranges": "str"},
            {"outputs": "list", "part_count": "int"},
            "reversible_local",
            False,
            "light",
            25.0,
            False,
            "result_ok",
            _adapt_pdf_split,
            ("path", "out_dir"),
        ),
        SkillSpec(
            "pdf.fill_form",
            "office",
            "Fill non-sensitive PDF AcroForm fields (refuses password/SSN/card/OTP/secret fields)",
            {"path": "path", "field_values": "dict", "out_path": "path", "backup_dir": "path"},
            {"path": "str", "filled_fields": "list", "missing_fields": "list"},
            "reversible_local",
            False,
            "light",
            20.0,
            False,
            "file_exists",
            _adapt_pdf_fill_form,
            ("path", "field_values"),
        ),
        SkillSpec(
            "pdf.ocr",
            "office",
            "Extract OCR text from a PDF locally via Tesseract (requires pytesseract, pymupdf, Pillow, and tesseract binary)",
            {"path": "path", "lang": "str", "max_pages": "int"},
            {"text": "str", "pages_processed": "int"},
            "readonly",
            False,
            "light",
            45.0,
            True,
            "result_ok",
            _adapt_pdf_ocr,
            ("path",),
            adapter_mode="live" if pdf_capabilities().get("ocr_ready") else "requires_dep",
        ),
    ]
