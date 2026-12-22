"""Standalone SQLite FTS5 filename + bounded content search index ("Wo PDF dhundo jisme X likha tha").

Worker contract:
- Goal: Incrementally index safe user-specified directories (filenames + bounded extracted text)
  into a local SQLite FTS5 database (with parameterized LIKE fallback) and search with BM25 ranking.
- Inputs: Explicit db_path (defaults to AERO_HOME/file_index.sqlite), safe root dirs, search query,
  optional ext/folder/limit filters.
- Outputs: Indexing stats dict, ranked search hit dicts with fenced snippets, index_status() dict,
  and ready-to-wire SkillSpec list via build_file_search_skill_specs().
- Constraints:
  - Strictly skips permission_policy.is_protected_path(), file_ops.is_secret_filename(), symlinks,
    and noisy/secret skip dirs ($recycle.bin, .git, node_modules, __pycache__, .aero, .ssh, etc.).
  - Scrubs secrets BEFORE inserting any text into SQLite (neither meta nor FTS5 stores raw secrets).
  - Stores content_preview <= 4000 chars and wraps returned snippets via audit.fence_untrusted_text().
  - Optional .docx/.xlsx/.pdf extractors imported lazily with zip-bomb guards and clean fallbacks.
  - Never hardcodes personal paths or touches ~/.aero in tests when db_path is provided.
- Failure cases: Missing/unreadable/encrypted/oversized files degrade to metadata_only or error counts
  without crashing; missing FTS5 falls back cleanly to escaped LIKE queries.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
import sqlite3
import time
import zipfile
from pathlib import Path
from typing import Any, Callable

from .audit import _KV_SECRET_RE, fence_untrusted_text
from .brain import scrub_secrets
from .file_ops import is_secret_filename
from .permission_policy import is_protected_path

MAX_PREVIEW_CHARS = 4000
DEFAULT_MAX_FILES = 2000
DEFAULT_MAX_BYTES_PER_FILE = 200_000
MAX_ZIP_UNCOMPRESSED_BYTES = 25 * 1024 * 1024
MAX_PDF_PAGES = 100
_SHA_HEAD_BYTES = 65536

SKIP_DIRS: frozenset[str] = frozenset({
    "$recycle.bin",
    "system volume information",
    "recovery",
    "perflogs",
    "node_modules",
    ".git",
    "__pycache__",
    ".aero",
    ".ssh",
    ".aws",
    ".gnupg",
    ".venv",
    "venv",
})

TEXT_EXTENSIONS: frozenset[str] = frozenset({
    ".txt",
    ".md",
    ".csv",
    ".json",
    ".log",
    ".py",
    ".js",
    ".ts",
    ".tsx",
    ".jsx",
    ".html",
    ".css",
    ".yaml",
    ".yml",
    ".toml",
    ".xml",
    ".sql",
    ".ini",
    ".cfg",
    ".rst",
})

_PEM_BLOCK_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
    re.S | re.I,
)
_TOKEN_RE = re.compile(r"[\w.-]+", re.UNICODE)
_WS_RE = re.compile(r"\s+")


def default_index_db_path() -> Path:
    """Return dynamic AERO_HOME/file_index.sqlite path (defaults to Path.home()/.aero/file_index.sqlite)."""
    aero_home = os.environ.get("AERO_HOME", "").strip()
    base = Path(aero_home).expanduser() if aero_home else (Path.home() / ".aero")
    return base / "file_index.sqlite"


def detect_pdf_extractor() -> str:
    """Return installed PDF text extractor backend name: 'pypdf', 'pymupdf', or 'none'."""
    try:
        import pypdf  # noqa: F401

        return "pypdf"
    except Exception:
        pass
    try:
        import fitz  # noqa: F401

        return "pymupdf"
    except Exception:
        pass
    return "none"


def _probe_fts5() -> bool:
    """Return True if this SQLite build supports FTS5."""
    try:
        with contextlib.closing(sqlite3.connect(":memory:")) as probe:
            probe.execute("CREATE VIRTUAL TABLE _fts_probe USING fts5(x)")
            probe.execute("DROP TABLE _fts_probe")
        return True
    except sqlite3.Error:
        return False


def _scrub_for_index(text: str) -> str:
    """Redact API keys, bearer tokens, inline secret assignments, and PEM blocks before DB storage."""
    clean = str(text or "").replace("\x00", "")
    if not clean:
        return ""
    clean = _PEM_BLOCK_RE.sub("[REDACTED_PRIVATE_KEY]", clean)
    clean = scrub_secrets(clean)
    clean = _KV_SECRET_RE.sub(r"\1\2***", clean)
    return clean


def _escape_like(term: str) -> str:
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _normalize_ext(ext: str) -> str:
    e = str(ext or "").strip().lower()
    if not e:
        return ""
    if e.startswith("*."):
        e = e[1:]
    if not e.startswith("."):
        e = f".{e}"
    return e


def _query_tokens(query: str) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in _TOKEN_RE.findall(str(query or "")):
        tok = raw.strip(".-_")
        if not tok:
            continue
        low = tok.lower()
        if low in seen:
            continue
        seen.add(low)
        out.append(tok)
    return out


def _build_fts_match_query(tokens: list[str]) -> str:
    """Build a safe double-quoted FTS5 MATCH expression preventing syntax injection."""
    parts: list[str] = []
    for tok in tokens:
        escaped = tok.replace('"', '""')
        # Add prefix wildcard for 3+ char plain word tokens to catch plurals/stems nicely.
        if len(tok) >= 3 and tok.isalnum():
            parts.append(f'"{escaped}"*')
        else:
            parts.append(f'"{escaped}"')
    return " AND ".join(parts)


@contextlib.contextmanager
def _open_conn(conn_or_path: Path | str | sqlite3.Connection):
    if isinstance(conn_or_path, sqlite3.Connection):
        yield conn_or_path
        return
    raw = str(conn_or_path)
    if raw == ":memory:":
        conn = sqlite3.connect(":memory:")
        try:
            yield conn
        finally:
            conn.close()
        return
    db_p = Path(conn_or_path).expanduser()
    db_p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_p), timeout=10.0)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        yield conn
    finally:
        conn.close()


def _has_fts_table(conn: sqlite3.Connection) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='file_index_fts'"
    ).fetchone()
    return row is not None


def ensure_index_schema(
    conn_or_path: Path | str | sqlite3.Connection,
    *,
    force_like: bool = False,
) -> bool:
    """Create additive schema tables idempotently. Returns True when FTS5 is enabled."""
    with _open_conn(conn_or_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS file_index_meta (
                path TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                ext TEXT NOT NULL,
                size_bytes INTEGER NOT NULL,
                mtime REAL NOT NULL,
                sha256_head TEXT NOT NULL,
                content_preview TEXT NOT NULL DEFAULT '',
                indexed_ts REAL NOT NULL,
                extract_status TEXT NOT NULL DEFAULT 'ok'
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_file_index_meta_ext ON file_index_meta(ext)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_file_index_meta_mtime ON file_index_meta(mtime DESC)"
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS file_index_info (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )
        fts_ok = (not force_like) and (_has_fts_table(conn) or _probe_fts5())
        if fts_ok and not _has_fts_table(conn):
            conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS file_index_fts USING fts5(
                    path UNINDEXED,
                    name,
                    ext UNINDEXED,
                    content,
                    tokenize='unicode61'
                )
                """
            )
        conn.execute(
            "INSERT OR REPLACE INTO file_index_info(key, value) VALUES ('fts5_enabled', ?)",
            ("1" if fts_ok else "0",),
        )
        conn.commit()
        return fts_ok


def _zip_within_limit(path: Path, max_uncompressed: int = MAX_ZIP_UNCOMPRESSED_BYTES) -> bool:
    try:
        with zipfile.ZipFile(path, "r") as zf:
            total = 0
            for info in zf.infolist():
                total += max(0, int(info.file_size))
                if total > max_uncompressed:
                    return False
        return True
    except Exception:
        return False


def _sha256_head(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        h.update(fh.read(_SHA_HEAD_BYTES))
    return h.hexdigest()[:32]


def _extract_docx(path: Path, max_chars: int) -> tuple[str, str]:
    if not _zip_within_limit(path):
        return "", "error"
    try:
        import docx
    except Exception:
        return "", "metadata_only"
    try:
        doc = docx.Document(str(path))
        chunks: list[str] = []
        used = 0
        truncated = False
        for para in doc.paragraphs:
            txt = (para.text or "").strip()
            if not txt:
                continue
            chunks.append(txt)
            used += len(txt) + 1
            if used >= max_chars:
                truncated = True
                break
        if not truncated:
            for tbl in doc.tables:
                for row in tbl.rows:
                    line = " | ".join((cell.text or "").strip() for cell in row.cells if (cell.text or "").strip())
                    if line:
                        chunks.append(line)
                        used += len(line) + 1
                        if used >= max_chars:
                            truncated = True
                            break
                if truncated:
                    break
        joined = "\n".join(chunks)[:max_chars]
        return joined, ("truncated" if truncated else "ok")
    except Exception:
        return "", "error"


def _extract_xlsx(path: Path, max_chars: int) -> tuple[str, str]:
    if not _zip_within_limit(path):
        return "", "error"
    try:
        import openpyxl
    except Exception:
        return "", "metadata_only"
    wb = None
    try:
        wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
        chunks: list[str] = []
        used = 0
        truncated = False
        for sname in wb.sheetnames:
            ws = wb[sname]
            hdr = f"[Sheet: {sname}]"
            chunks.append(hdr)
            used += len(hdr) + 1
            for row in ws.iter_rows(values_only=True):
                vals = [str(v).strip() for v in row if v is not None and str(v).strip()]
                if not vals:
                    continue
                line = " | ".join(vals)
                chunks.append(line)
                used += len(line) + 1
                if used >= max_chars:
                    truncated = True
                    break
            if truncated:
                break
        return "\n".join(chunks)[:max_chars], ("truncated" if truncated else "ok")
    except Exception:
        return "", "error"
    finally:
        if wb is not None:
            try:
                wb.close()
            except Exception:
                pass


def _extract_pdf(path: Path, max_chars: int) -> tuple[str, str]:
    backend = detect_pdf_extractor()
    if backend == "none":
        return "", "metadata_only"
    chunks: list[str] = []
    used = 0
    truncated = False
    try:
        if backend == "pypdf":
            import pypdf

            reader = pypdf.PdfReader(str(path))
            if getattr(reader, "is_encrypted", False):
                return "", "metadata_only"
            for idx, page in enumerate(reader.pages):
                if idx >= MAX_PDF_PAGES:
                    truncated = True
                    break
                txt = (page.extract_text() or "").strip()
                if txt:
                    chunks.append(txt)
                    used += len(txt) + 1
                    if used >= max_chars:
                        truncated = True
                        break
        else:
            import fitz

            doc = fitz.open(str(path))
            try:
                if getattr(doc, "needs_pass", False):
                    return "", "metadata_only"
                for idx, page in enumerate(doc):
                    if idx >= MAX_PDF_PAGES:
                        truncated = True
                        break
                    txt = (page.get_text("text") or "").strip()
                    if txt:
                        chunks.append(txt)
                        used += len(txt) + 1
                        if used >= max_chars:
                            truncated = True
                            break
            finally:
                doc.close()
        joined = "\n".join(chunks)[:max_chars]
        if not joined:
            return "", "metadata_only"
        return joined, ("truncated" if truncated else "ok")
    except Exception:
        return "", "error"


def _extract_text_for_file(
    path: Path,
    ext: str,
    *,
    max_bytes_per_file: int = DEFAULT_MAX_BYTES_PER_FILE,
) -> tuple[str, str]:
    """Extract bounded plain text from supported document/code formats safely."""
    cap = max(1024, int(max_bytes_per_file))
    if ext in TEXT_EXTENSIONS:
        try:
            with path.open("rb") as fh:
                raw = fh.read(cap + 1)
            truncated = len(raw) > cap
            text = raw[:cap].decode("utf-8", errors="ignore")
            return text, ("truncated" if truncated else "ok")
        except OSError:
            return "", "error"
    if ext == ".docx":
        return _extract_docx(path, cap)
    if ext == ".xlsx":
        return _extract_xlsx(path, cap)
    if ext == ".pdf":
        return _extract_pdf(path, cap)
    return "", "metadata_only"


def _is_inside_root(file_norm: str, root_norm: str) -> bool:
    if file_norm == root_norm:
        return True
    sep = os.sep
    prefix = root_norm if root_norm.endswith(sep) else root_norm + sep
    return file_norm.startswith(prefix)


def index_directories(
    db_path: Path | str | sqlite3.Connection | None,
    roots: list[str | Path] | tuple[str | Path, ...],
    *,
    max_files: int = DEFAULT_MAX_FILES,
    max_bytes_per_file: int = DEFAULT_MAX_BYTES_PER_FILE,
    prune_missing: bool = True,
    force_like: bool = False,
) -> dict[str, Any]:
    """Incrementally index safe directories into SQLite FTS5 (or LIKE fallback).

    Skips unchanged files (matching size + mtime), skips protected/secret/symlink paths,
    scrubs secrets before storage, and prunes deleted files.
    """
    target_db: Path | str | sqlite3.Connection = default_index_db_path() if db_path is None else db_path
    fts_enabled = ensure_index_schema(target_db, force_like=force_like)
    cap_files = max(1, int(max_files))
    now = time.time()

    self_db_norms: set[str] = set()
    if not isinstance(target_db, sqlite3.Connection) and str(target_db) != ":memory:":
        try:
            db_res = Path(target_db).expanduser().resolve(strict=False)
            for suffix in ("", "-wal", "-shm", "-journal"):
                self_db_norms.add(os.path.normcase(f"{db_res}{suffix}"))
        except Exception:
            pass

    stats = {
        "ok": True,
        "db_path": ":memory:" if isinstance(target_db, sqlite3.Connection) else str(target_db),
        "indexed_count": 0,
        "updated_count": 0,
        "unchanged_count": 0,
        "pruned_count": 0,
        "skipped_protected": 0,
        "skipped_secret": 0,
        "skipped_symlinks": 0,
        "error_count": 0,
        "total_indexed": 0,
        "fts5_enabled": fts_enabled,
        "pdf_text_extractor": detect_pdf_extractor(),
        "truncated": False,
        "last_indexed_ts": now,
    }

    def _is_link_or_junction(path: Path) -> bool:
        return path.is_symlink() or (hasattr(os.path, "isjunction") and os.path.isjunction(path))

    valid_roots: list[Path] = []
    valid_root_norms: list[str] = []
    for raw_root in roots or ():
        s = str(raw_root or "").strip()
        if not s:
            continue
        raw_p = Path(s).expanduser()
        if _is_link_or_junction(raw_p):
            stats["skipped_symlinks"] += 1
            continue
        try:
            resolved_root = raw_p.resolve(strict=True)
        except OSError:
            continue
        if not resolved_root.is_dir():
            continue
        prot, _why = is_protected_path(resolved_root)
        if prot:
            stats["skipped_protected"] += 1
            continue
        valid_roots.append(resolved_root)
        valid_root_norms.append(os.path.normcase(str(resolved_root)))

    with _open_conn(target_db) as conn:
        use_fts = fts_enabled and _has_fts_table(conn)
        existing: dict[str, tuple[int, float]] = {
            str(r[0]): (int(r[1]), float(r[2]))
            for r in conn.execute("SELECT path, size_bytes, mtime FROM file_index_meta").fetchall()
        }
        seen_paths: set[str] = set()
        scanned_total = 0

        for root in valid_roots:
            if stats["truncated"]:
                break
            for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
                kept_dirs: list[str] = []
                for dname in sorted(dirnames):
                    if dname.lower() in SKIP_DIRS:
                        continue
                    d_path = Path(dirpath) / dname
                    if _is_link_or_junction(d_path):
                        stats["skipped_symlinks"] += 1
                        continue
                    prot_d, _ = is_protected_path(d_path)
                    if prot_d:
                        stats["skipped_protected"] += 1
                        continue
                    kept_dirs.append(dname)
                dirnames[:] = kept_dirs

                for fname in sorted(filenames):
                    if scanned_total >= cap_files:
                        stats["truncated"] = True
                        break
                    fpath = Path(dirpath) / fname
                    if _is_link_or_junction(fpath):
                        stats["skipped_symlinks"] += 1
                        continue
                    prot_f, _ = is_protected_path(fpath)
                    if prot_f:
                        stats["skipped_protected"] += 1
                        continue
                    if is_secret_filename(fname):
                        stats["skipped_secret"] += 1
                        continue
                    try:
                        resolved_file = fpath.resolve(strict=True)
                        st = resolved_file.stat()
                    except OSError:
                        stats["error_count"] += 1
                        continue
                    if not resolved_file.is_file():
                        continue
                    path_str = str(resolved_file)
                    if self_db_norms and os.path.normcase(path_str) in self_db_norms:
                        continue
                    prot_res, _ = is_protected_path(resolved_file)
                    if prot_res or is_secret_filename(resolved_file.name):
                        stats["skipped_protected"] += 1
                        continue

                    seen_paths.add(path_str)
                    scanned_total += 1
                    size_bytes = int(st.st_size)
                    mtime = float(st.st_mtime)

                    prev = existing.get(path_str)
                    if prev is not None and prev[0] == size_bytes and abs(prev[1] - mtime) < 1e-4:
                        stats["unchanged_count"] += 1
                        continue

                    ext = resolved_file.suffix.lower()
                    try:
                        sha_head = _sha256_head(resolved_file)
                    except OSError:
                        stats["error_count"] += 1
                        continue

                    raw_text, extract_status = _extract_text_for_file(
                        resolved_file, ext, max_bytes_per_file=max_bytes_per_file
                    )
                    if extract_status == "error":
                        stats["error_count"] += 1

                    clean_text = _scrub_for_index(raw_text)
                    preview = clean_text[:MAX_PREVIEW_CHARS]

                    conn.execute(
                        """
                        INSERT OR REPLACE INTO file_index_meta
                            (path, name, ext, size_bytes, mtime, sha256_head, content_preview, indexed_ts, extract_status)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (path_str, resolved_file.name, ext, size_bytes, mtime, sha_head, preview, now, extract_status),
                    )
                    if use_fts:
                        conn.execute("DELETE FROM file_index_fts WHERE path = ?", (path_str,))
                        conn.execute(
                            "INSERT INTO file_index_fts (path, name, ext, content) VALUES (?, ?, ?, ?)",
                            (path_str, resolved_file.name, ext, clean_text),
                        )

                    if prev is not None:
                        stats["updated_count"] += 1
                    else:
                        stats["indexed_count"] += 1

                if stats["truncated"]:
                    break

        if prune_missing:
            for old_path in list(existing.keys()):
                if old_path in seen_paths:
                    continue
                old_norm = os.path.normcase(old_path)
                in_scanned_root = (not stats["truncated"]) and any(
                    _is_inside_root(old_norm, rn) for rn in valid_root_norms
                )
                missing_on_disk = not Path(old_path).exists()
                if missing_on_disk or in_scanned_root:
                    conn.execute("DELETE FROM file_index_meta WHERE path = ?", (old_path,))
                    if use_fts:
                        conn.execute("DELETE FROM file_index_fts WHERE path = ?", (old_path,))
                    stats["pruned_count"] += 1

        conn.execute(
            "INSERT OR REPLACE INTO file_index_info(key, value) VALUES ('last_indexed_ts', ?)",
            (str(now),),
        )
        conn.commit()
        stats["total_indexed"] = int(
            conn.execute("SELECT COUNT(*) FROM file_index_meta").fetchone()[0]
        )
    return stats


def _make_raw_snippet(text: str, tokens: list[str], *, window: int = 240) -> str:
    clean = _WS_RE.sub(" ", _scrub_for_index(text)).strip()
    if not clean:
        return ""
    low = clean.lower()
    pos = -1
    for tok in tokens:
        idx = low.find(tok.lower())
        if idx >= 0:
            pos = idx
            break
    if pos < 0:
        return clean[:window]
    start = max(0, pos - window // 3)
    end = min(len(clean), start + window)
    snip = clean[start:end].strip()
    if start > 0:
        snip = "..." + snip
    if end < len(clean):
        snip = snip + "..."
    return snip


def _classify_match_type(name: str, content_hint: str, tokens: list[str]) -> str:
    n_low = (name or "").lower()
    c_low = (content_hint or "").lower()
    in_name = any(t.lower() in n_low for t in tokens)
    in_content = any(t.lower() in c_low for t in tokens)
    if in_name and in_content:
        return "both"
    if in_name:
        return "filename"
    if in_content:
        return "content"
    return "content"


def search_file_index(
    db_path: Path | str | sqlite3.Connection | None,
    query: str,
    *,
    ext: str = "",
    folder: str = "",
    limit: int = 15,
    force_like: bool = False,
) -> list[dict[str, Any]]:
    """Search indexed filenames and bounded content via FTS5 BM25 (or LIKE fallback).

    Returns ranked list of hits:
      {path, name, ext, size_bytes, mtime, snippet, match_type, score}
    Snippets are always scrubbed and wrapped in audit.fence_untrusted_text('FILE_CONTENT', ...).
    """
    tokens = _query_tokens(query)
    if not tokens:
        return []
    target_db: Path | str | sqlite3.Connection = default_index_db_path() if db_path is None else db_path
    if not isinstance(target_db, sqlite3.Connection) and str(target_db) != ":memory:":
        if not Path(target_db).expanduser().exists():
            return []

    norm_ext = _normalize_ext(ext)
    norm_folder = ""
    if str(folder or "").strip():
        try:
            norm_folder = os.path.normcase(str(Path(folder).expanduser().resolve(strict=False)))
        except Exception:
            norm_folder = os.path.normcase(str(folder).strip())

    cap = max(1, min(100, int(limit or 15)))
    fetch_lim = cap * 4 if norm_folder else cap
    results: list[dict[str, Any]] = []

    with _open_conn(target_db) as conn:
        tbl_exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='file_index_meta'"
        ).fetchone()
        if tbl_exists is None:
            return []

        use_fts = (not force_like) and _has_fts_table(conn)
        if use_fts:
            match_expr = _build_fts_match_query(tokens)
            sql = """
                SELECT m.path, m.name, m.ext, m.size_bytes, m.mtime, m.content_preview,
                       snippet(file_index_fts, 3, '', '', '...', 24) AS fts_snip,
                       bm25(file_index_fts, 0.0, 5.0, 0.0, 1.0) AS rank_score
                FROM file_index_fts
                JOIN file_index_meta m ON m.path = file_index_fts.path
                WHERE file_index_fts MATCH ?
            """
            params: list[Any] = [match_expr]
            if norm_ext:
                sql += " AND m.ext = ?"
                params.append(norm_ext)
            sql += " ORDER BY rank_score ASC, m.mtime DESC LIMIT ?"
            params.append(fetch_lim)
            try:
                rows = conn.execute(sql, params).fetchall()
            except sqlite3.Error:
                rows = []
                use_fts = False
            else:
                for path_s, name_s, ext_s, size_b, mtime_f, preview_s, fts_snip, raw_bm25 in rows:
                    if norm_folder and not _is_inside_root(os.path.normcase(str(path_s)), norm_folder):
                        continue
                    score = round(max(0.01, -float(raw_bm25 or 0.0)), 4)
                    raw_snip = str(fts_snip or "").strip() or _make_raw_snippet(str(preview_s or ""), tokens)
                    match_type = _classify_match_type(str(name_s), raw_snip + " " + str(preview_s or ""), tokens)
                    fenced = fence_untrusted_text("FILE_CONTENT", _scrub_for_index(raw_snip), max_chars=360)
                    results.append({
                        "path": str(path_s),
                        "name": str(name_s),
                        "ext": str(ext_s),
                        "size_bytes": int(size_b),
                        "mtime": round(float(mtime_f), 2),
                        "snippet": fenced,
                        "match_type": match_type,
                        "score": score,
                    })
                    if len(results) >= cap:
                        break
                return results

        # Parameterized LIKE fallback (when FTS5 is absent or disabled).
        where_parts: list[str] = []
        like_params: list[Any] = []
        for tok in tokens:
            pat = f"%{_escape_like(tok.lower())}%"
            where_parts.append("(LOWER(name) LIKE ? ESCAPE '\\' OR LOWER(content_preview) LIKE ? ESCAPE '\\')")
            like_params.extend([pat, pat])
        if norm_ext:
            where_parts.append("ext = ?")
            like_params.append(norm_ext)
        sql_like = (
            "SELECT path, name, ext, size_bytes, mtime, content_preview FROM file_index_meta WHERE "
            + " AND ".join(where_parts)
            + " ORDER BY mtime DESC LIMIT ?"
        )
        like_params.append(fetch_lim * 2)
        rows = conn.execute(sql_like, like_params).fetchall()
        scored_rows: list[tuple[float, float, dict[str, Any]]] = []
        for path_s, name_s, ext_s, size_b, mtime_f, preview_s in rows:
            if norm_folder and not _is_inside_root(os.path.normcase(str(path_s)), norm_folder):
                continue
            prev_text = str(preview_s or "")
            name_text = str(name_s or "")
            n_low = name_text.lower()
            c_low = prev_text.lower()
            name_hits = sum(1 for t in tokens if t.lower() in n_low)
            cont_hits = sum(1 for t in tokens if t.lower() in c_low)
            score = round(name_hits * 5.0 + cont_hits * 1.0, 4)
            raw_snip = _make_raw_snippet(prev_text, tokens)
            match_type = _classify_match_type(name_text, prev_text, tokens)
            fenced = fence_untrusted_text("FILE_CONTENT", raw_snip, max_chars=360)
            scored_rows.append((
                score,
                float(mtime_f),
                {
                    "path": str(path_s),
                    "name": name_text,
                    "ext": str(ext_s),
                    "size_bytes": int(size_b),
                    "mtime": round(float(mtime_f), 2),
                    "snippet": fenced,
                    "match_type": match_type,
                    "score": score,
                },
            ))
        scored_rows.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in scored_rows[:cap]]


def index_status(db_path: Path | str | sqlite3.Connection | None = None) -> dict[str, Any]:
    """Return honest status of the file search index and installed PDF extractor backend."""
    target_db: Path | str | sqlite3.Connection = default_index_db_path() if db_path is None else db_path
    pdf_backend = detect_pdf_extractor()
    is_conn = isinstance(target_db, sqlite3.Connection)
    if not is_conn and str(target_db) != ":memory:" and not Path(target_db).expanduser().exists():
        return {
            "indexed_count": 0,
            "fts5_enabled": _probe_fts5(),
            "pdf_text_extractor": pdf_backend,
            "last_indexed_ts": None,
            "exists": False,
            "db_path": str(target_db),
        }
    with _open_conn(target_db) as conn:
        tbl_exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='file_index_meta'"
        ).fetchone()
        if tbl_exists is None:
            return {
                "indexed_count": 0,
                "fts5_enabled": _probe_fts5(),
                "pdf_text_extractor": pdf_backend,
                "last_indexed_ts": None,
                "exists": True,
                "db_path": ":memory:" if is_conn else str(target_db),
            }
        count = int(conn.execute("SELECT COUNT(*) FROM file_index_meta").fetchone()[0])
        fts_on = _has_fts_table(conn)
        last_ts: float | None = None
        info_tbl = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='file_index_info'"
        ).fetchone()
        if info_tbl is not None:
            row = conn.execute("SELECT value FROM file_index_info WHERE key='last_indexed_ts'").fetchone()
            if row and row[0]:
                try:
                    last_ts = float(row[0])
                except ValueError:
                    last_ts = None
        return {
            "indexed_count": count,
            "fts5_enabled": fts_on,
            "pdf_text_extractor": pdf_backend,
            "last_indexed_ts": last_ts,
            "exists": True,
            "db_path": ":memory:" if is_conn else str(target_db),
        }


def build_file_search_skill_specs(
    db_path_getter: Callable[[], Path | str | sqlite3.Connection] | None = None,
) -> list[Any]:
    """Return [files.index_build, files.search_content] SkillSpecs ready for SkillRegistry."""
    from .skill_registry import SkillSpec

    def _get_db(ctx: dict[str, Any]):
        if ctx.get("file_index_db") is not None:
            return ctx["file_index_db"]
        if db_path_getter is not None:
            return db_path_getter()
        return default_index_db_path()

    def _handle_index_build(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        raw_roots = list(params.get("roots") or [])
        if not raw_roots:
            return {"ok": False, "error": "Provide at least one safe root directory in 'roots'."}
        if ctx.get("dry_run"):
            safe: list[str] = []
            blocked: list[str] = []
            for r in raw_roots:
                prot, why = is_protected_path(str(r))
                if prot:
                    blocked.append(f"{r} ({why})")
                else:
                    safe.append(str(r))
            return {
                "ok": bool(safe),
                "dry_run": True,
                "safe_roots": safe,
                "blocked_roots": blocked,
                "summary": f"Dry-run: would index {len(safe)} root(s), skipping {len(blocked)} protected root(s).",
            }
        res = index_directories(
            _get_db(ctx),
            raw_roots,
            max_files=int(params.get("max_files") or DEFAULT_MAX_FILES),
            max_bytes_per_file=int(params.get("max_bytes_per_file") or DEFAULT_MAX_BYTES_PER_FILE),
        )
        res["summary"] = (
            f"Indexed {res['indexed_count']} new, {res['updated_count']} updated, "
            f"{res['unchanged_count']} unchanged, {res['pruned_count']} pruned "
            f"(FTS5={'on' if res['fts5_enabled'] else 'off'}, PDF={res['pdf_text_extractor']})."
        )
        return res

    def _handle_search_content(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        query = str(params.get("query") or "").strip()
        if not query:
            return {"ok": False, "error": "Search 'query' is required."}
        hits = search_file_index(
            _get_db(ctx),
            query,
            ext=str(params.get("ext") or ""),
            folder=str(params.get("folder") or ""),
            limit=int(params.get("limit") or 15),
        )
        return {
            "ok": True,
            "query": query,
            "hits": hits,
            "count": len(hits),
            "summary": f"Found {len(hits)} indexed file hit(s) for '{query}'.",
        }

    return [
        SkillSpec(
            name="files.index_build",
            group="files",
            description="Incrementally index filenames and bounded secret-scrubbed content of safe directories into SQLite FTS5",
            input_schema={"roots": "list", "max_files": "int", "max_bytes_per_file": "int"},
            output_schema={
                "ok": "bool",
                "indexed_count": "int",
                "updated_count": "int",
                "unchanged_count": "int",
                "pruned_count": "int",
                "fts5_enabled": "bool",
                "pdf_text_extractor": "str",
            },
            permission_tier="reversible_local",
            requires_online=False,
            resource_class="light",
            timeout_s=60.0,
            idempotent=True,
            verifier="result_ok",
            handler=_handle_index_build,
            required_inputs=("roots",),
            param_descriptions={
                "roots": "List of safe directory paths to index (protected/secret dirs and symlinks are skipped).",
                "max_files": "Maximum number of files to scan per run (default 2000).",
                "max_bytes_per_file": "Maximum bytes/chars extracted per file (default 200000).",
            },
        ),
        SkillSpec(
            name="files.search_content",
            group="files",
            description="Search indexed local filenames and document contents (e.g. find a PDF containing text X)",
            input_schema={"query": "str", "ext": "str", "folder": "str", "limit": "int"},
            output_schema={"ok": "bool", "hits": "list", "count": "int"},
            permission_tier="readonly",
            requires_online=False,
            resource_class="light",
            timeout_s=10.0,
            idempotent=True,
            verifier="result_ok",
            handler=_handle_search_content,
            required_inputs=("query",),
            param_descriptions={
                "query": "Keywords to match against filenames and extracted document content.",
                "ext": "Optional file extension filter (e.g. '.pdf' or 'pdf').",
                "folder": "Optional folder prefix to restrict results.",
                "limit": "Max number of ranked hits to return (default 15, max 100).",
            },
        ),
    ]
