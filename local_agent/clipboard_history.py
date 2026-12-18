"""Searchable secret-safe local SQLite clipboard history for Aero."""

from __future__ import annotations

import contextlib
import hashlib
import re
import sqlite3
import threading
import time
from collections.abc import Iterator
from pathlib import Path

from .audit import _KV_SECRET_RE
from .brain import DEFAULT_HOME_DIR, _SECRET_RE

DEFAULT_CLIPBOARD_DB = DEFAULT_HOME_DIR / "clipboard.sqlite"
MAX_CLIP_BYTES = 16 * 1024

_PEM_RE = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")
_OTP_MSG_RE = re.compile(
    r"(?i)(?:\b(?:otp|one[\s_-]*time[\s_-]*(?:password|passcode|pin|code)|"
    r"verification\s+code|login\s+code|security\s+code|2fa\s+code)\b[^\n\r]{0,32}?\b\d{4,8}\b"
    r"|\b\d{4,8}\b[^\n\r]{0,24}?\b(?:is\s+your|as\s+your|for)\s+"
    r"(?:otp|verification\s+code|one[\s_-]*time\s+(?:password|code)|login\s+code)\b"
    r"|^\s*\d{6}\s*$)"
)
_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
_NORM_WS = re.compile(r"\s+")


def _luhn_valid(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or not digits.isdigit() or len(set(digits)) <= 1:
        return False
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        d = ord(ch) - 48
        if idx % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _is_secret_clip(text: str) -> tuple[bool, str]:
    """Return (True, reason) if clipboard text looks like a secret, OTP, PEM key, or card number."""
    sample = text or ""
    if _PEM_RE.search(sample):
        return True, "pem_private_key"
    if _SECRET_RE.search(sample):
        return True, "api_key_or_token"
    if _KV_SECRET_RE.search(sample):
        return True, "kv_secret"
    if _OTP_MSG_RE.search(sample):
        return True, "otp"
    for match in _CARD_CANDIDATE_RE.finditer(sample):
        digits = re.sub(r"[ -]", "", match.group(0))
        if _luhn_valid(digits):
            return True, "card_number"
    return False, ""


def _like_escape(token: str) -> str:
    return token.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _truncate_utf8(text: str, max_bytes: int = MAX_CLIP_BYTES) -> str:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


def _row_to_dict(row: tuple[object, ...]) -> dict[str, object]:
    return {
        "id": int(row[0]),
        "ts": float(row[1]),
        "kind": str(row[2]),
        "source_app": str(row[3]),
        "sha256": str(row[4]),
        "preview": str(row[5]),
        "text": str(row[6]),
    }


def _read_windows_clipboard() -> str | None:
    """Read CF_UNICODETEXT from the Windows clipboard without modifying it."""
    try:
        import win32clipboard  # type: ignore[import-not-found]
    except Exception:
        return None
    opened = False
    try:
        win32clipboard.OpenClipboard()
        opened = True
        if not win32clipboard.IsClipboardFormatAvailable(win32clipboard.CF_UNICODETEXT):
            return None
        data = win32clipboard.GetClipboardData(win32clipboard.CF_UNICODETEXT)
        return data if isinstance(data, str) else None
    except Exception:
        return None
    finally:
        if opened:
            try:
                win32clipboard.CloseClipboard()
            except Exception:
                pass


class ClipboardHistory:
    """Thread-safe WAL SQLite store for searchable, secret-filtered clipboard history."""

    def __init__(self, path: Path | None = None, max_items: int = 100) -> None:
        self.path = path or DEFAULT_CLIPBOARD_DB
        self.max_items = max(1, int(max_items))
        self._lock = threading.Lock()
        self._ensure_schema()

    @contextlib.contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.path), timeout=5.0)
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            with conn:
                yield conn
        finally:
            conn.close()

    def _ensure_schema(self) -> None:
        with self._lock:
            try:
                with self._db() as conn:
                    conn.execute(
                        "CREATE TABLE IF NOT EXISTS clips ("
                        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                        "ts REAL NOT NULL, "
                        "kind TEXT NOT NULL DEFAULT 'text', "
                        "source_app TEXT NOT NULL DEFAULT '', "
                        "sha256 TEXT NOT NULL, "
                        "preview TEXT NOT NULL, "
                        "text TEXT NOT NULL)"
                    )
                    conn.execute("CREATE INDEX IF NOT EXISTS idx_clips_ts ON clips(ts DESC)")
            except Exception:
                pass

    def save_clip(self, text: str, *, kind: str = "text", source_app: str = "") -> tuple[bool, str]:
        """Validate, deduplicate adjacent entry, truncate to 16 KB, store, and prune."""
        raw = str(text or "")
        if not raw.strip():
            return False, "Clipboard text is empty."
        is_secret, reason = _is_secret_clip(raw)
        if is_secret:
            return False, f"Refused to save secret clip ({reason})."

        stored = _truncate_utf8(raw, MAX_CLIP_BYTES)
        digest = hashlib.sha256(stored.encode("utf-8")).hexdigest()
        preview = _NORM_WS.sub(" ", stored).strip()[:120]
        kind_clean = _NORM_WS.sub(" ", (kind or "text").strip().lower())[:30] or "text"
        app_clean = _NORM_WS.sub(" ", (source_app or "").strip())[:80]
        now = time.time()

        with self._lock:
            try:
                with self._db() as conn:
                    last = conn.execute("SELECT sha256 FROM clips ORDER BY id DESC LIMIT 1").fetchone()
                    if last and str(last[0]) == digest:
                        return False, "Skipped duplicate clipboard clip."
                    cur = conn.execute(
                        "INSERT INTO clips(ts, kind, source_app, sha256, preview, text) VALUES(?, ?, ?, ?, ?, ?)",
                        (now, kind_clean, app_clean, digest, preview, stored),
                    )
                    clip_id = int(cur.lastrowid or 0)
                    conn.execute(
                        "DELETE FROM clips WHERE id NOT IN (SELECT id FROM clips ORDER BY id DESC LIMIT ?)",
                        (self.max_items,),
                    )
                return True, f"Saved clip #{clip_id}."
            except Exception as exc:
                return False, f"Clipboard save failed: {exc}"

    def list_clips(self, limit: int = 20, *, kind: str | None = None) -> list[dict[str, object]]:
        lim = max(1, min(500, int(limit)))
        with self._lock:
            try:
                with self._db() as conn:
                    if kind:
                        rows = conn.execute(
                            "SELECT id, ts, kind, source_app, sha256, preview, text FROM clips "
                            "WHERE kind=? ORDER BY id DESC LIMIT ?",
                            (str(kind).strip().lower(), lim),
                        ).fetchall()
                    else:
                        rows = conn.execute(
                            "SELECT id, ts, kind, source_app, sha256, preview, text FROM clips "
                            "ORDER BY id DESC LIMIT ?",
                            (lim,),
                        ).fetchall()
                return [_row_to_dict(r) for r in rows]
            except Exception:
                return []

    def search_clips(self, query: str, limit: int = 15) -> list[dict[str, object]]:
        """Search saved clips newest-first using parameterized escaped SQLite LIKE tokens."""
        raw_q = _NORM_WS.sub(" ", (query or "").strip()).lower()
        if not raw_q:
            return []
        tokens = list(dict.fromkeys(raw_q.split()))[:8]
        clauses: list[str] = []
        params: list[object] = []
        for tok in tokens:
            pat = f"%{_like_escape(tok)}%"
            clauses.append(
                "(LOWER(text) LIKE ? ESCAPE '\\' OR LOWER(preview) LIKE ? ESCAPE '\\' "
                "OR LOWER(source_app) LIKE ? ESCAPE '\\')"
            )
            params.extend([pat, pat, pat])
        lim = max(1, min(500, int(limit)))
        params.append(lim)
        sql = (
            "SELECT id, ts, kind, source_app, sha256, preview, text FROM clips "
            f"WHERE {' AND '.join(clauses)} ORDER BY id DESC LIMIT ?"
        )
        with self._lock:
            try:
                with self._db() as conn:
                    rows = conn.execute(sql, params).fetchall()
                return [_row_to_dict(r) for r in rows]
            except Exception:
                return []

    def get_clip(self, clip_id: int) -> dict[str, object] | None:
        with self._lock:
            try:
                with self._db() as conn:
                    row = conn.execute(
                        "SELECT id, ts, kind, source_app, sha256, preview, text FROM clips WHERE id=?",
                        (int(clip_id),),
                    ).fetchone()
                return _row_to_dict(row) if row else None
            except Exception:
                return None

    def delete_clip(self, clip_id: int) -> bool:
        with self._lock:
            try:
                with self._db() as conn:
                    cur = conn.execute("DELETE FROM clips WHERE id=?", (int(clip_id),))
                    return (cur.rowcount or 0) > 0
            except Exception:
                return False

    def clear_clips(self) -> int:
        with self._lock:
            try:
                with self._db() as conn:
                    cur = conn.execute("DELETE FROM clips")
                    return int(cur.rowcount or 0)
            except Exception:
                return 0

    def capture_current_clipboard(self, *, source_app: str = "") -> tuple[bool, str]:
        """Read current Windows CF_UNICODETEXT clipboard safely and save if non-secret."""
        text = _read_windows_clipboard()
        if text is None:
            return False, "No readable text on clipboard (or clipboard unavailable)."
        return self.save_clip(text, kind="text", source_app=source_app)


def format_clips(rows: list[dict[str, object]]) -> str:
    """Format clipboard history rows into concise terminal lines."""
    if not rows:
        return "No clipboard clips saved."
    lines: list[str] = []
    for r in rows:
        src = str(r.get("source_app") or "").strip()
        src_tag = f" ({src})" if src else ""
        lines.append(f"#{r.get('id')} [{r.get('kind', 'text')}]{src_tag} {r.get('preview', '')}")
    return "\n".join(lines)
