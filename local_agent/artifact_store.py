"""Persistent Artifact & Lineage Store for Aero cross-application orchestration.

Stores structured metadata and lineage in additive tables inside missions.sqlite
(leaving memory.sqlite untouched). Binary/document files live under
Documents\\Aero\\artifacts\\<task_id>\\ (never inside protected paths or ~/.aero).
"""

from __future__ import annotations

import csv
import hashlib
import json
import mimetypes
import re
import sqlite3
import threading
import time
import uuid
import zipfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlparse

from .audit import fence_untrusted_text, scrub_audit_detail
from .brain import scrub_secrets
from .office_ops import default_office_dir
from .permission_policy import is_protected_path
from .task_state import DEFAULT_MISSIONS_DB_PATH

ARTIFACT_KINDS: tuple[str, ...] = (
    "text",
    "markdown",
    "json",
    "csv",
    "xlsx",
    "docx",
    "pdf",
    "pptx",
    "image",
    "url",
)

_EXT_TO_KIND: dict[str, str] = {
    ".txt": "text",
    ".log": "text",
    ".md": "markdown",
    ".json": "json",
    ".csv": "csv",
    ".xlsx": "xlsx",
    ".docx": "docx",
    ".pdf": "pdf",
    ".pptx": "pptx",
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
    ".webp": "image",
}

_KIND_TO_EXT: dict[str, str] = {
    "text": ".txt",
    "markdown": ".md",
    "json": ".json",
    "csv": ".csv",
    "xlsx": ".xlsx",
    "docx": ".docx",
    "pdf": ".pdf",
    "pptx": ".pptx",
    "image": ".png",
}

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _slug(text: str, limit: int = 36) -> str:
    return _SLUG_RE.sub("-", (text or "").lower()).strip("-")[:limit] or "artifact"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def infer_kind_from_path(path: str | Path) -> str:
    return _EXT_TO_KIND.get(Path(path).suffix.lower(), "text")


def default_artifacts_dir() -> Path:
    return default_office_dir() / "artifacts"


def validate_file_artifact(path: Path, kind: str) -> tuple[bool, str, dict[str, Any]]:
    """Validate an artifact file on disk according to its declared type."""
    if not path.is_file():
        return False, f"File does not exist: {path}", {}
    size = int(path.stat().st_size)
    if size <= 0:
        return False, f"File is empty (0 bytes): {path.name}", {"size_bytes": 0}
    k = (kind or infer_kind_from_path(path)).lower()
    meta: dict[str, Any] = {"size_bytes": size}
    try:
        if k == "xlsx":
            with zipfile.ZipFile(path, "r") as zf:
                if zf.testzip() is not None:
                    return False, f"Corrupt XLSX archive: {path.name}", meta
            from openpyxl import load_workbook

            wb = load_workbook(str(path), read_only=False, data_only=False)
            try:
                sheets = list(wb.sheetnames)
                formula_count = 0
                chart_count = 0
                row_count = 0
                for name in sheets:
                    ws = wb[name]
                    row_count += int(ws.max_row or 0)
                    chart_count += len(getattr(ws, "_charts", []) or [])
                    for row in ws.iter_rows(values_only=True):
                        for cell in row:
                            if isinstance(cell, str) and cell.startswith("="):
                                formula_count += 1
                meta.update({"sheets": sheets, "row_count": row_count, "formula_count": formula_count, "chart_count": chart_count})
            finally:
                wb.close()
            if not meta.get("sheets"):
                return False, "Workbook has zero sheets.", meta
            return True, f"Validated XLSX ({len(meta['sheets'])} sheet(s), {meta['formula_count']} formula(s), {meta['chart_count']} chart(s)).", meta

        if k == "docx":
            with zipfile.ZipFile(path, "r") as zf:
                if zf.testzip() is not None:
                    return False, f"Corrupt DOCX archive: {path.name}", meta
            from docx import Document

            doc = Document(str(path))
            p_count = len([p for p in doc.paragraphs if p.text.strip()])
            meta["paragraph_count"] = p_count
            if p_count <= 0 and len(doc.tables) <= 0:
                return False, "DOCX has zero readable paragraphs or tables.", meta
            return True, f"Validated DOCX ({p_count} paragraph(s), {len(doc.tables)} table(s)).", meta

        if k == "pptx":
            with zipfile.ZipFile(path, "r") as zf:
                if zf.testzip() is not None:
                    return False, f"Corrupt PPTX archive: {path.name}", meta
            from pptx import Presentation

            prs = Presentation(str(path))
            s_count = len(prs.slides)
            meta["slide_count"] = s_count
            if s_count <= 0:
                return False, "PPTX has zero slides.", meta
            return True, f"Validated PPTX ({s_count} slide(s)).", meta

        if k == "pdf":
            from pypdf import PdfReader

            reader = PdfReader(str(path))
            pages = len(reader.pages)
            meta["pages"] = pages
            if pages <= 0:
                return False, "PDF has zero pages.", meta
            return True, f"Validated PDF ({pages} page(s)).", meta

        if k == "image":
            from PIL import Image

            with Image.open(path) as im:
                im.verify()
            with Image.open(path) as im2:
                w, h = im2.size
            meta["dimensions"] = f"{w}x{h}"
            if w <= 0 or h <= 0:
                return False, "Image has zero dimensions.", meta
            return True, f"Validated image ({w}x{h}).", meta

        if k == "json":
            obj = json.loads(path.read_text(encoding="utf-8"))
            if obj in (None, {}, []):
                return False, "JSON artifact is empty.", meta
            meta["top_keys"] = sorted(obj.keys())[:10] if isinstance(obj, dict) else len(obj)
            return True, "Validated non-empty JSON artifact.", meta

        if k == "csv":
            with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
                rows = list(csv.reader(fh))
            meta["row_count"] = len(rows)
            if not rows:
                return False, "CSV artifact has zero rows.", meta
            return True, f"Validated CSV ({len(rows)} row(s)).", meta

        txt = path.read_text(encoding="utf-8", errors="replace").strip()
        if not txt:
            return False, f"Text artifact '{path.name}' is empty.", meta
        meta["char_count"] = len(txt)
        return True, f"Validated {k} ({len(txt)} char(s)).", meta
    except Exception as exc:
        return False, f"Validation failed ({type(exc).__name__}): {exc}", meta


class ArtifactStore:
    """Thread-safe artifact & lineage registry stored additively inside missions.sqlite."""

    def __init__(
        self,
        db_path: Path | None = None,
        *,
        artifacts_dir: Path | None = None,
    ) -> None:
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_MISSIONS_DB_PATH
        self.artifacts_dir = Path(artifacts_dir) if artifacts_dir is not None else default_artifacts_dir()
        self._lock = threading.Lock()
        self._ensure_schema()

    @contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _ensure_schema(self) -> None:
        with self._lock, self._db() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS artifacts (
                    artifact_id TEXT PRIMARY KEY,
                    task_id TEXT NOT NULL,
                    step_id TEXT NOT NULL DEFAULT '',
                    kind TEXT NOT NULL,
                    source_app TEXT NOT NULL DEFAULT '',
                    title TEXT NOT NULL DEFAULT '',
                    file_path TEXT NOT NULL DEFAULT '',
                    url TEXT NOT NULL DEFAULT '',
                    inline_preview TEXT NOT NULL DEFAULT '',
                    meta_json TEXT NOT NULL DEFAULT '{}',
                    sha256 TEXT NOT NULL DEFAULT '',
                    size_bytes INTEGER NOT NULL DEFAULT 0,
                    mime_type TEXT NOT NULL DEFAULT '',
                    verified INTEGER NOT NULL DEFAULT 0,
                    validation_note TEXT NOT NULL DEFAULT '',
                    created_ts REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS artifact_lineage (
                    child_artifact_id TEXT NOT NULL,
                    parent_artifact_id TEXT NOT NULL,
                    relation TEXT NOT NULL DEFAULT 'derived_from',
                    PRIMARY KEY (child_artifact_id, parent_artifact_id)
                );
                CREATE INDEX IF NOT EXISTS idx_artifacts_task ON artifacts(task_id);
                CREATE INDEX IF NOT EXISTS idx_artifacts_kind ON artifacts(kind, verified, created_ts);
                """
            )

    def _insert_record(self, rec: dict[str, Any], parents: list[str] | tuple[str, ...]) -> None:
        with self._lock, self._db() as conn:
            conn.execute(
                "INSERT INTO artifacts(artifact_id, task_id, step_id, kind, source_app, title, file_path, url, "
                "inline_preview, meta_json, sha256, size_bytes, mime_type, verified, validation_note, created_ts) "
                "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    rec["artifact_id"],
                    rec["task_id"],
                    rec["step_id"],
                    rec["kind"],
                    rec["source_app"],
                    rec["title"],
                    rec["file_path"],
                    rec["url"],
                    rec["inline_preview"],
                    json.dumps(
                        {str(k): (scrub_audit_detail(v, max_chars=400) if isinstance(v, str) else v) for k, v in (rec.get("meta") or {}).items()}
                        if isinstance(rec.get("meta"), dict)
                        else {},
                        ensure_ascii=False,
                        default=str,
                    ),
                    rec["sha256"],
                    int(rec["size_bytes"]),
                    rec["mime_type"],
                    1 if rec["verified"] else 0,
                    scrub_audit_detail(str(rec["validation_note"]), max_chars=280),
                    float(rec["created_ts"]),
                ),
            )
            for pid in parents:
                clean_pid = str(pid or "").strip()
                if clean_pid and clean_pid != rec["artifact_id"]:
                    conn.execute(
                        "INSERT OR IGNORE INTO artifact_lineage(child_artifact_id, parent_artifact_id, relation) "
                        "VALUES(?, ?, ?)",
                        (rec["artifact_id"], clean_pid, "derived_from"),
                    )

    def _row_to_dict(self, row: sqlite3.Row, parents: list[str] | None = None) -> dict[str, Any]:
        try:
            meta = json.loads(str(row["meta_json"] or "{}"))
        except Exception:
            meta = {}
        return {
            "artifact_id": str(row["artifact_id"]),
            "task_id": str(row["task_id"]),
            "step_id": str(row["step_id"]),
            "kind": str(row["kind"]),
            "source_app": str(row["source_app"]),
            "title": str(row["title"]),
            "file_path": str(row["file_path"]),
            "url": str(row["url"]),
            "inline_preview": str(row["inline_preview"]),
            "meta": meta if isinstance(meta, dict) else {},
            "sha256": str(row["sha256"]),
            "size_bytes": int(row["size_bytes"]),
            "mime_type": str(row["mime_type"]),
            "verified": bool(row["verified"]),
            "validation_note": str(row["validation_note"]),
            "created_ts": float(row["created_ts"]),
            "parents": list(parents or []),
        }

    def register_file_artifact(
        self,
        task_id: str,
        file_path: str | Path,
        *,
        step_id: str = "",
        kind: str = "",
        source_app: str = "",
        title: str = "",
        parent_ids: list[str] | tuple[str, ...] = (),
        allow_protected_override: bool = False,
    ) -> dict[str, Any]:
        """Validate and register an existing local file artifact with SHA-256 and lineage."""
        p = Path(file_path).expanduser().resolve(strict=False)
        if not allow_protected_override:
            is_prot, why = is_protected_path(p)
            if is_prot:
                return {"ok": False, "error": f"Refused protected artifact path: {why}"}
        k = (kind or infer_kind_from_path(p)).strip().lower()
        if k not in ARTIFACT_KINDS:
            k = "text"
        v_ok, v_note, meta = validate_file_artifact(p, k)
        sha = _sha256_file(p) if p.is_file() else ""
        size = int(meta.get("size_bytes") or (p.stat().st_size if p.is_file() else 0))
        mime = mimetypes.guess_type(str(p))[0] or "application/octet-stream"
        preview = ""
        if v_ok and k in {"text", "markdown", "json", "csv"}:
            try:
                preview = scrub_audit_detail(scrub_secrets(p.read_text(encoding="utf-8", errors="replace")), max_chars=400)
            except Exception:
                preview = ""
        aid = f"art-{uuid.uuid4().hex[:8]}"
        rec = {
            "artifact_id": aid,
            "task_id": str(task_id or "manual"),
            "step_id": str(step_id or ""),
            "kind": k,
            "source_app": str(source_app or ""),
            "title": scrub_audit_detail(title or p.name, max_chars=140),
            "file_path": str(p),
            "url": "",
            "inline_preview": preview,
            "meta": meta,
            "sha256": sha,
            "size_bytes": size,
            "mime_type": mime,
            "verified": v_ok,
            "validation_note": v_note,
            "created_ts": round(time.time(), 3),
        }
        self._insert_record(rec, parent_ids)
        return {"ok": v_ok, "artifact_id": aid, "artifact": {**rec, "parents": list(parent_ids)}, "error": "" if v_ok else v_note}

    def save_inline_artifact(
        self,
        task_id: str,
        content: Any,
        *,
        kind: str = "text",
        step_id: str = "",
        source_app: str = "",
        title: str = "",
        parent_ids: list[str] | tuple[str, ...] = (),
        allow_protected_override: bool = False,
    ) -> dict[str, Any]:
        """Persist text/markdown/json/url payload as a reusable, validated artifact file (zero overwrites)."""
        k = (kind or "text").strip().lower()
        if k == "url":
            url_s = str(content or "").strip()
            parsed = urlparse(url_s)
            v_ok = parsed.scheme in {"http", "https"} and bool(parsed.netloc)
            aid = f"art-{uuid.uuid4().hex[:8]}"
            rec = {
                "artifact_id": aid,
                "task_id": str(task_id or "manual"),
                "step_id": str(step_id or ""),
                "kind": "url",
                "source_app": str(source_app or ""),
                "title": scrub_audit_detail(title or parsed.netloc or url_s[:60], max_chars=140),
                "file_path": "",
                "url": url_s if v_ok else "",
                "inline_preview": scrub_audit_detail(url_s, max_chars=300),
                "meta": {"host": parsed.netloc},
                "sha256": _sha256_bytes(url_s.encode("utf-8")),
                "size_bytes": len(url_s.encode("utf-8")),
                "mime_type": "text/uri-list",
                "verified": v_ok,
                "validation_note": f"Validated URL host '{parsed.netloc}'." if v_ok else "Invalid HTTP/HTTPS URL.",
                "created_ts": round(time.time(), 3),
            }
            self._insert_record(rec, parent_ids)
            return {"ok": v_ok, "artifact_id": aid, "artifact": {**rec, "parents": list(parent_ids)}, "error": "" if v_ok else rec["validation_note"]}

        if k not in {"text", "markdown", "json", "csv"}:
            k = "json" if isinstance(content, (dict, list)) else "text"
        ext = _KIND_TO_EXT.get(k, ".txt")
        task_dir = self.artifacts_dir / _slug(task_id or "manual", limit=24)
        if not allow_protected_override:
            is_prot, why = is_protected_path(task_dir)
            if is_prot:
                return {"ok": False, "error": f"Refused protected artifact dir: {why}"}
        task_dir.mkdir(parents=True, exist_ok=True)
        aid = f"art-{uuid.uuid4().hex[:8]}"
        dest = task_dir / f"{aid}_{_slug(title or step_id or k)}{ext}"
        if k == "json":
            raw_txt = json.dumps(content, indent=2, ensure_ascii=False)
        else:
            raw_txt = str(content or "")
        clean_txt = scrub_secrets(raw_txt)
        dest.write_text(clean_txt, encoding="utf-8")
        v_ok, v_note, meta = validate_file_artifact(dest, k)
        rec = {
            "artifact_id": aid,
            "task_id": str(task_id or "manual"),
            "step_id": str(step_id or ""),
            "kind": k,
            "source_app": str(source_app or ""),
            "title": scrub_audit_detail(title or dest.name, max_chars=140),
            "file_path": str(dest.resolve()),
            "url": "",
            "inline_preview": scrub_audit_detail(clean_txt, max_chars=400),
            "meta": meta,
            "sha256": _sha256_file(dest),
            "size_bytes": int(dest.stat().st_size),
            "mime_type": mimetypes.guess_type(str(dest))[0] or "text/plain",
            "verified": v_ok,
            "validation_note": v_note,
            "created_ts": round(time.time(), 3),
        }
        self._insert_record(rec, parent_ids)
        return {"ok": v_ok, "artifact_id": aid, "artifact": {**rec, "parents": list(parent_ids)}, "error": "" if v_ok else v_note}

    def get_artifact(self, artifact_id: str) -> dict[str, Any] | None:
        with self._lock, self._db() as conn:
            row = conn.execute("SELECT * FROM artifacts WHERE artifact_id=?", (str(artifact_id),)).fetchone()
            if row is None:
                return None
            p_rows = conn.execute(
                "SELECT parent_artifact_id FROM artifact_lineage WHERE child_artifact_id=?",
                (str(artifact_id),),
            ).fetchall()
        return self._row_to_dict(row, [str(r[0]) for r in p_rows])

    def list_artifacts(
        self,
        *,
        task_id: str = "",
        kind: str = "",
        verified_only: bool = False,
        limit: int = 30,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        args: list[Any] = []
        if task_id:
            clauses.append("task_id=?")
            args.append(task_id)
        if kind:
            clauses.append("kind=?")
            args.append(kind.strip().lower())
        if verified_only:
            clauses.append("verified=1")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        args.append(max(1, min(100, int(limit))))
        with self._lock, self._db() as conn:
            rows = conn.execute(
                f"SELECT * FROM artifacts {where} ORDER BY created_ts DESC LIMIT ?",
                args,
            ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                pr = conn.execute(
                    "SELECT parent_artifact_id FROM artifact_lineage WHERE child_artifact_id=?",
                    (str(r["artifact_id"]),),
                ).fetchall()
                out.append(self._row_to_dict(r, [str(x[0]) for x in pr]))
        return out

    def get_lineage(self, artifact_id: str) -> dict[str, Any]:
        """Return upstream ancestors and downstream children for an artifact."""
        cur = self.get_artifact(artifact_id)
        if cur is None:
            return {"ok": False, "error": f"Artifact '{artifact_id}' not found."}
        ancestors: list[str] = []
        seen: set[str] = {artifact_id}
        stack = list(cur["parents"])
        with self._lock, self._db() as conn:
            while stack:
                pid = stack.pop(0)
                if pid in seen:
                    continue
                seen.add(pid)
                ancestors.append(pid)
                more = conn.execute("SELECT parent_artifact_id FROM artifact_lineage WHERE child_artifact_id=?", (pid,)).fetchall()
                stack.extend(str(r[0]) for r in more)
            children = [
                str(r[0])
                for r in conn.execute("SELECT child_artifact_id FROM artifact_lineage WHERE parent_artifact_id=?", (artifact_id,)).fetchall()
            ]
        return {"ok": True, "artifact_id": artifact_id, "parents": cur["parents"], "ancestors": ancestors, "children": children}

    def resolve_artifact(
        self,
        query: str = "",
        *,
        kind: str = "",
        task_id: str = "",
        verified_only: bool = True,
    ) -> dict[str, Any] | None:
        """Find the best matching verified artifact (supports cross-mission lookup like 'earlier report')."""
        items = self.list_artifacts(task_id=task_id, kind=kind, verified_only=verified_only, limit=80)
        if not items:
            return None
        q = " ".join((query or "").lower().split()).strip()
        if not q or q in {"latest", "last", "earlier", "report", "previous"}:
            return items[0]
        tokens = [t for t in re.findall(r"[a-z0-9]+", q) if len(t) >= 2 and t not in {"the", "my", "earlier", "created", "latest", "last", "from"}]
        if not tokens:
            return items[0]
        scored: list[tuple[int, float, dict[str, Any]]] = []
        for it in items:
            hay = f"{it['title']} {it['file_path']} {it['kind']} {it['source_app']} {it['inline_preview']}".lower()
            hits = sum(1 for tok in tokens if tok in hay)
            if hits > 0:
                scored.append((hits, it["created_ts"], it))
        if not scored:
            return None
        scored.sort(key=lambda x: (-x[0], -x[1]))
        return scored[0][2]

    def load_artifact_content(
        self,
        artifact_id: str,
        *,
        max_chars: int = 8000,
        fenced: bool = False,
    ) -> dict[str, Any]:
        """Read stored artifact content safely (optionally fenced for untrusted AI prompts)."""
        art = self.get_artifact(artifact_id)
        if art is None:
            return {"ok": False, "error": f"Artifact '{artifact_id}' not found."}
        if art["kind"] == "url":
            return {"ok": True, "artifact": art, "content": art["url"]}
        fp = Path(art["file_path"]) if art["file_path"] else None
        if fp is None or not fp.is_file():
            return {"ok": False, "error": f"Artifact file missing: {art['file_path']}"}
        try:
            if art["kind"] == "json":
                parsed = json.loads(fp.read_text(encoding="utf-8"))
                return {"ok": True, "artifact": art, "content": parsed}
            if art["kind"] in {"text", "markdown", "csv"}:
                raw = scrub_secrets(fp.read_text(encoding="utf-8", errors="replace"))[:max_chars]
                return {
                    "ok": True,
                    "artifact": art,
                    "content": fence_untrusted_text(f"ARTIFACT_{art['artifact_id']}", raw, max_chars=max_chars) if fenced else raw,
                }
            return {"ok": True, "artifact": art, "content": str(fp)}
        except Exception as exc:
            return {"ok": False, "error": f"Could not read artifact: {type(exc).__name__}"}

    def capture_step_artifacts(
        self,
        task_id: str,
        step_id: str,
        skill: str,
        output: dict[str, Any],
        *,
        parent_ids: list[str] | tuple[str, ...] = (),
        allow_protected_override: bool = False,
    ) -> list[dict[str, Any]]:
        """Auto-capture verifiable file/URL/structured outputs from a completed mission step."""
        if not isinstance(output, dict) or not output.get("ok"):
            return []
        captured: list[dict[str, Any]] = []
        seen_paths: set[str] = set()
        for pk in ("path", "report_path", "draft_path", "output_path"):
            raw_p = str(output.get(pk) or "").strip()
            if not raw_p or raw_p in seen_paths:
                continue
            p = Path(raw_p)
            if p.is_file():
                seen_paths.add(raw_p)
                reg = self.register_file_artifact(
                    task_id,
                    p,
                    step_id=step_id,
                    source_app=skill,
                    title=str(output.get("title") or p.name),
                    parent_ids=parent_ids,
                    allow_protected_override=allow_protected_override,
                )
                if reg.get("artifact"):
                    captured.append(reg["artifact"])

        if not captured:
            url_val = str(output.get("actual_url") or "").strip()
            if url_val.startswith(("http://", "https://")):
                reg_u = self.save_inline_artifact(
                    task_id,
                    url_val,
                    kind="url",
                    step_id=step_id,
                    source_app=skill,
                    title=str(output.get("title") or skill),
                    parent_ids=parent_ids,
                    allow_protected_override=allow_protected_override,
                )
                if reg_u.get("artifact"):
                    captured.append(reg_u["artifact"])
            elif any(k in output for k in ("research_data", "rows", "topics", "items", "response_text")):
                payload = output.get("research_data") or output.get("response_text") or {
                    k: output[k] for k in ("rows", "topics", "items", "summary") if k in output and output[k]
                }
                kind = "markdown" if isinstance(payload, str) else "json"
                reg_d = self.save_inline_artifact(
                    task_id,
                    payload,
                    kind=kind,
                    step_id=step_id,
                    source_app=skill,
                    title=str(output.get("title") or f"{step_id}_{skill}"),
                    parent_ids=parent_ids,
                    allow_protected_override=allow_protected_override,
                )
                if reg_d.get("artifact"):
                    captured.append(reg_d["artifact"])
        return captured
