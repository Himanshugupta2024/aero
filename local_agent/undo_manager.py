"""Pre-bulk-operation restore points, step op journal, and safe mission-level undo.

Safety invariants:
- Default store dir is AERO_HOME / "restore_points" (or DEFAULT_HOME_DIR / "restore_points");
  tests and callers can pass any explicit store_dir without touching ~/.aero.
- Refuses protected paths (permission_policy.is_protected_path), secret filenames
  (file_ops.is_secret_filename), symlinks, and paths outside allowed_roots (via Path.relative_to).
- Enforces max_total_bytes and max_files caps before writing any snapshot directory/manifest.
- Restores backed-up files atomically (same-dir temp + os.replace) and verifies SHA-256 after restore.
- Moves newly created ("absent") files to OS Recycle Bin via send2trash (never permanent unlink).
- Marks restore points status='undone' so repeat undo calls refuse idempotently.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from .atomic_config import atomic_write_json
from .audit import scrub_audit_detail
from .brain import DEFAULT_HOME_DIR
from .file_ops import is_secret_filename
from .permission_policy import is_protected_path

DEFAULT_MAX_TOTAL_BYTES = 100_000_000
DEFAULT_MAX_FILES = 200
VALID_JOURNAL_OPS = frozenset({
    "move",
    "rename",
    "copy",
    "write",
    "mkdir",
    "trash",
    "create",
    "delete",
    "edit",
})
_RP_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$")
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _default_store_dir() -> Path:
    env_home = (os.environ.get("AERO_HOME") or "").strip()
    base = Path(env_home) if env_home else DEFAULT_HOME_DIR
    return base / "restore_points"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _has_secret_segment(path: Path) -> bool:
    return any(is_secret_filename(part) for part in path.parts if part not in {"", "/", "\\"})


def _is_within_roots(resolved_path: Path, roots: Sequence[Path | str]) -> bool:
    for root in roots:
        try:
            r = Path(root).expanduser().resolve(strict=False)
            resolved_path.relative_to(r)
            return True
        except Exception:
            continue
    return False


def _is_symlink_or_junction(path: Path) -> bool:
    """Return True if path is a symlink or Windows NTFS junction."""
    if path.is_symlink():
        return True
    isj = getattr(os.path, "isjunction", None)
    if callable(isj) and isj(path):
        return True
    return False


def _validate_target_path(
    raw_path: Path | str,
    *,
    allowed_roots: Sequence[Path | str] | None,
    require_allowed_roots: bool = False,
) -> tuple[Path | None, str]:
    s = str(raw_path or "").strip()
    if not s or "\x00" in s:
        return None, "Empty or invalid path."
    p = Path(s).expanduser()
    try:
        if _is_symlink_or_junction(p):
            return None, f"Symlink/junction refused: '{p.name}'."
    except OSError as exc:
        return None, f"Cannot inspect path '{s}': {type(exc).__name__}"
    try:
        resolved = p.resolve(strict=False)
    except OSError as exc:
        return None, f"Unresolvable path '{s}': {type(exc).__name__}"

    if is_secret_filename(p.name) or is_secret_filename(resolved.name) or _has_secret_segment(resolved):
        return None, f"Secret filename refused: '{p.name}'."

    prot, why = is_protected_path(resolved)
    if prot:
        return None, why

    if require_allowed_roots:
        if not allowed_roots:
            return None, "allowed_roots is required and cannot be empty."
        if not _is_within_roots(resolved, allowed_roots):
            return None, f"Path outside allowed_roots: '{resolved}'."
    elif allowed_roots is not None:
        if not allowed_roots:
            return None, "allowed_roots cannot be empty."
        if not _is_within_roots(resolved, allowed_roots):
            return None, f"Path outside allowed_roots: '{resolved}'."

    return resolved, ""


def _atomic_restore_copy(backup_file: Path, dest: Path, expected_sha256: str, mtime: float | None) -> tuple[bool, str]:
    """Copy backup to same-dir temp file, fsync, os.replace(), and verify SHA-256."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(f".aero_restore.{dest.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    try:
        shutil.copy2(backup_file, tmp_path)
        with open(tmp_path, "rb") as f:
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        os.replace(tmp_path, dest)
    except OSError as exc:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        return False, f"Atomic restore failed for '{dest.name}': {type(exc).__name__}"

    if mtime is not None:
        try:
            os.utime(dest, (float(mtime), float(mtime)))
        except OSError:
            pass

    actual_sha = _sha256_file(dest)
    if expected_sha256 and actual_sha != expected_sha256:
        return False, f"SHA-256 mismatch after restoring '{dest.name}'."
    return True, actual_sha


def _move_to_trash(target: Path) -> tuple[bool, str]:
    try:
        from send2trash import send2trash
    except Exception as exc:
        return False, f"send2trash unavailable (refusing permanent delete): {type(exc).__name__}"
    try:
        send2trash(str(target))
        return True, "trashed"
    except Exception as exc:
        return False, f"send2trash failed for '{target.name}': {type(exc).__name__}"


class UndoManager:
    """Manages pre-op restore points, step-level op journals, and idempotent rollback."""

    def __init__(self, store_dir: Path | str | None = None) -> None:
        self.store_dir = Path(store_dir) if store_dir is not None else _default_store_dir()
        self._lock = threading.Lock()

    @property
    def journal_path(self) -> Path:
        return self.store_dir / "journal.jsonl"

    def _rp_dir(self, rp_id: str) -> Path | None:
        rid = str(rp_id or "").strip()
        if not _RP_ID_RE.match(rid) or ".." in rid:
            return None
        return self.store_dir / rid

    def _manifest_path(self, rp_id: str) -> Path | None:
        d = self._rp_dir(rp_id)
        return (d / "manifest.json") if d is not None else None

    def _load_manifest(self, rp_id: str) -> dict[str, Any] | None:
        mp = self._manifest_path(rp_id)
        if mp is None or not mp.is_file():
            return None
        try:
            raw = json.loads(mp.read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else None
        except Exception:
            return None

    def _expand_targets(
        self,
        target_paths: Sequence[Path | str],
        *,
        allowed_roots: Sequence[Path | str] | None,
    ) -> tuple[list[Path], str]:
        expanded: list[Path] = []
        seen: set[str] = set()

        def _add(p: Path) -> None:
            key = os.path.normcase(str(p))
            if key not in seen:
                seen.add(key)
                expanded.append(p)

        for raw in target_paths:
            resolved, err = _validate_target_path(raw, allowed_roots=allowed_roots)
            if err or resolved is None:
                return [], err or "Invalid target path."
            if resolved.is_dir():
                for root_s, dirs, files in os.walk(resolved, followlinks=False):
                    root_p = Path(root_s)
                    # Skip protected/symlink subdirectories silently during dir expansion.
                    keep_dirs: list[str] = []
                    for dname in sorted(dirs):
                        dp = root_p / dname
                        try:
                            if _is_symlink_or_junction(dp):
                                continue
                        except OSError:
                            continue
                        if is_secret_filename(dname) or is_protected_path(dp)[0]:
                            continue
                        keep_dirs.append(dname)
                    dirs[:] = keep_dirs
                    for fname in sorted(files):
                        fp = root_p / fname
                        ok_f, _f_err = _validate_target_path(fp, allowed_roots=allowed_roots)
                        if ok_f is None:
                            continue
                        _add(ok_f)
            else:
                _add(resolved)
        return expanded, ""

    def create_restore_point(
        self,
        mission_id: str,
        label: str,
        target_paths: Sequence[Path | str],
        *,
        allowed_roots: Sequence[Path | str] | None = None,
        max_total_bytes: int = DEFAULT_MAX_TOTAL_BYTES,
        max_files: int = DEFAULT_MAX_FILES,
    ) -> dict[str, Any]:
        """Snapshot existing files and record absent paths atomically before a mutating operation."""
        mid = str(mission_id or "").strip()[:80]
        if not mid:
            return {"ok": False, "error": "mission_id is required."}
        if not target_paths:
            return {"ok": False, "error": "target_paths cannot be empty."}
        max_f = max(1, int(max_files))
        max_b = max(0, int(max_total_bytes))

        targets, err = self._expand_targets(target_paths, allowed_roots=allowed_roots)
        if err:
            return {"ok": False, "error": err}
        if not targets:
            return {"ok": False, "error": "No valid snapshot targets resolved."}
        if len(targets) > max_f:
            return {"ok": False, "error": f"File count cap exceeded ({len(targets)} > max_files={max_f})."}

        # Preflight total size before creating any directory or copying bytes.
        planned: list[tuple[Path, str, int, float | None]] = []
        total_bytes = 0
        for t in targets:
            if t.exists():
                if not t.is_file():
                    return {"ok": False, "error": f"Unsupported non-file target: '{t.name}'."}
                try:
                    st = t.stat()
                except OSError as exc:
                    return {"ok": False, "error": f"Cannot stat '{t.name}': {type(exc).__name__}"}
                size_b = int(st.st_size)
                total_bytes += size_b
                if total_bytes > max_b:
                    return {
                        "ok": False,
                        "error": f"Snapshot byte cap exceeded ({total_bytes} > max_total_bytes={max_b}).",
                    }
                planned.append((t, "exists", size_b, float(st.st_mtime)))
            else:
                planned.append((t, "absent", 0, None))

        now = time.time()
        rp_id = f"rp_{int(now * 1000)}_{uuid.uuid4().hex[:8]}"
        rp_dir = self._rp_dir(rp_id)
        assert rp_dir is not None
        blobs_dir = rp_dir / "blobs"

        with self._lock:
            try:
                blobs_dir.mkdir(parents=True, exist_ok=True)
                entries: list[dict[str, Any]] = []
                for idx, (target, state, size_b, mtime) in enumerate(planned):
                    rel_hint = target.name
                    if allowed_roots:
                        for rt in allowed_roots:
                            try:
                                rel_hint = str(target.relative_to(Path(rt).expanduser().resolve(strict=False)))
                                break
                            except Exception:
                                continue
                    entry: dict[str, Any] = {
                        "path": str(target),
                        "rel_path": rel_hint,
                        "state": state,
                        "size_bytes": size_b,
                        "mtime": mtime,
                        "sha256": "",
                        "backup_rel": "",
                    }
                    if state == "exists":
                        safe_name = _SAFE_NAME_RE.sub("_", target.name)[:60] or "file"
                        backup_rel = f"blobs/{idx:04d}_{safe_name}"
                        backup_path = rp_dir / backup_rel
                        shutil.copy2(target, backup_path)
                        entry["sha256"] = _sha256_file(backup_path)
                        entry["backup_rel"] = backup_rel
                    entries.append(entry)

                manifest = {
                    "version": 1,
                    "rp_id": rp_id,
                    "mission_id": mid,
                    "label": scrub_audit_detail(str(label or "snapshot"), max_chars=120),
                    "status": "ready",
                    "created_ts": now,
                    "undone_ts": None,
                    "file_count": len(entries),
                    "total_bytes": total_bytes,
                    "entries": entries,
                }
                ok_w, w_msg = atomic_write_json(rp_dir / "manifest.json", manifest, keep_backup=False)
                if not ok_w:
                    shutil.rmtree(rp_dir, ignore_errors=True)
                    return {"ok": False, "error": w_msg}
            except Exception as exc:
                shutil.rmtree(rp_dir, ignore_errors=True)
                return {"ok": False, "error": f"Snapshot failed: {type(exc).__name__}"}

        return {
            "ok": True,
            "rp_id": rp_id,
            "mission_id": mid,
            "label": manifest["label"],
            "status": "ready",
            "file_count": len(entries),
            "total_bytes": total_bytes,
            "created_ts": now,
            "manifest_path": str(rp_dir / "manifest.json"),
        }

    def record_op(
        self,
        mission_id: str,
        op: str,
        src: str | Path,
        dst: str | Path = "",
        backup_path: str | Path = "",
        *,
        pre_sha256: str = "",
        post_sha256: str = "",
        sha256: str = "",
    ) -> dict[str, Any]:
        """Append a single step-level mutating op record to journal.jsonl."""
        mid = str(mission_id or "").strip()[:80]
        op_low = str(op or "").strip().lower()
        if not mid:
            return {"ok": False, "error": "mission_id is required."}
        if op_low not in VALID_JOURNAL_OPS:
            return {"ok": False, "error": f"Unsupported journal op '{op}'."}
        src_clean, src_err = _validate_target_path(src, allowed_roots=None)
        if src_err or src_clean is None:
            return {"ok": False, "error": src_err or "Invalid src path."}
        dst_str = ""
        if str(dst or "").strip():
            dst_clean, dst_err = _validate_target_path(dst, allowed_roots=None)
            if dst_err or dst_clean is None:
                return {"ok": False, "error": dst_err or "Invalid dst path."}
            dst_str = str(dst_clean)

        bp_str = ""
        bp_clean: Path | None = None
        if str(backup_path or "").strip():
            bp_raw_p = Path(str(backup_path)).expanduser()
            try:
                if _is_symlink_or_junction(bp_raw_p):
                    return {"ok": False, "error": "Symlink/junction backup_path refused."}
                bp_clean = bp_raw_p.resolve(strict=False)
                if _is_symlink_or_junction(bp_clean):
                    return {"ok": False, "error": "Symlink/junction backup_path refused."}
            except OSError as exc:
                return {"ok": False, "error": f"Cannot inspect backup_path: {type(exc).__name__}"}
            bp_str = str(bp_clean)

        eff_pre_sha = str(pre_sha256 or "").strip()[:64]
        if not eff_pre_sha and op_low in {"write", "edit"}:
            try:
                if bp_clean is not None and bp_clean.is_file():
                    eff_pre_sha = _sha256_file(bp_clean)
                elif src_clean.is_file():
                    eff_pre_sha = _sha256_file(src_clean)
            except OSError:
                eff_pre_sha = ""
        eff_post_sha = str(post_sha256 or sha256 or "").strip()[:64]

        entry = {
            "op_id": f"op_{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}",
            "ts": time.time(),
            "mission_id": mid,
            "op": op_low,
            "src": str(src_clean),
            "dst": dst_str,
            "backup_path": bp_str,
            "pre_sha256": eff_pre_sha,
            "post_sha256": eff_post_sha,
            "sha256": str(sha256 or eff_post_sha or "").strip()[:64],
            "status": "recorded",
        }
        with self._lock:
            self.store_dir.mkdir(parents=True, exist_ok=True)
            with open(self.journal_path, "a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return {"ok": True, **entry}

    def list_restore_points(self, *, mission_id: str = "", limit: int = 20) -> list[dict[str, Any]]:
        """List stored restore points newest-first."""
        if not self.store_dir.is_dir():
            return []
        mid_filter = str(mission_id or "").strip()
        lim = max(1, min(int(limit), 200))
        items: list[dict[str, Any]] = []
        for child in self.store_dir.iterdir():
            if not child.is_dir():
                continue
            mp = child / "manifest.json"
            if not mp.is_file():
                continue
            manifest = self._load_manifest(child.name)
            if not manifest:
                continue
            if mid_filter and str(manifest.get("mission_id") or "") != mid_filter:
                continue
            items.append({
                "rp_id": str(manifest.get("rp_id") or child.name),
                "mission_id": str(manifest.get("mission_id") or ""),
                "label": str(manifest.get("label") or ""),
                "status": str(manifest.get("status") or "ready"),
                "created_ts": float(manifest.get("created_ts") or 0.0),
                "undone_ts": manifest.get("undone_ts"),
                "file_count": int(manifest.get("file_count") or 0),
                "total_bytes": int(manifest.get("total_bytes") or 0),
            })
        items.sort(key=lambda x: x["created_ts"], reverse=True)
        return items[:lim]

    def undo_restore_point(
        self,
        rp_id: str,
        *,
        allowed_roots: Sequence[Path | str],
        dry_run: bool = False,
        force: bool = False,
    ) -> dict[str, Any]:
        """Restore backed-up files atomically (SHA-256 verified) and trash newly-created absent files."""
        if not allowed_roots:
            return {"ok": False, "error": "allowed_roots is required and cannot be empty."}
        rp_dir = self._rp_dir(rp_id)
        if rp_dir is None:
            return {"ok": False, "error": f"Invalid restore point id '{rp_id}'."}

        with self._lock:
            manifest = self._load_manifest(rp_id)
            if manifest is None:
                return {"ok": False, "error": f"Restore point '{rp_id}' not found."}
            if manifest.get("status") == "undone":
                return {
                    "ok": False,
                    "already_undone": True,
                    "rp_id": rp_id,
                    "error": f"Restore point '{rp_id}' was already undone.",
                }

            actions: list[dict[str, Any]] = []
            conflicts: list[dict[str, Any]] = []
            errors: list[str] = []

            for entry in manifest.get("entries") or []:
                raw_target = str(entry.get("path") or "")
                state = str(entry.get("state") or "")
                target, path_err = _validate_target_path(
                    raw_target,
                    allowed_roots=allowed_roots,
                    require_allowed_roots=True,
                )
                if path_err or target is None:
                    errors.append(f"{raw_target}: {path_err}")
                    continue

                if state == "exists":
                    backup_rel = str(entry.get("backup_rel") or "")
                    backup_file = (rp_dir / backup_rel).resolve(strict=False)
                    try:
                        backup_file.relative_to(rp_dir.resolve(strict=False))
                    except Exception:
                        errors.append(f"{raw_target}: invalid backup_rel path.")
                        continue
                    if not backup_file.is_file():
                        errors.append(f"{raw_target}: backup blob missing.")
                        continue
                    expected_sha = str(entry.get("sha256") or "")
                    post_sha = str(entry.get("post_sha256") or "")
                    if target.is_file() and post_sha and not force:
                        if _sha256_file(target) != post_sha:
                            conflicts.append({
                                "path": str(target),
                                "action": "restore",
                                "reason": "File modified externally after mission.",
                            })
                            continue
                    if dry_run:
                        actions.append({"path": str(target), "action": "would_restore", "expected_sha256": expected_sha})
                        continue
                    ok_r, r_info = _atomic_restore_copy(backup_file, target, expected_sha, entry.get("mtime"))
                    if ok_r:
                        actions.append({"path": str(target), "action": "restored", "sha256": r_info})
                    else:
                        errors.append(r_info)

                elif state == "absent":
                    if not target.exists():
                        actions.append({"path": str(target), "action": "already_absent"})
                        continue
                    post_sha = str(entry.get("post_sha256") or "")
                    if target.is_file() and post_sha and not force:
                        if _sha256_file(target) != post_sha:
                            conflicts.append({
                                "path": str(target),
                                "action": "trash",
                                "reason": "Newly created file modified externally after mission.",
                            })
                            continue
                    if dry_run:
                        actions.append({"path": str(target), "action": "would_trash"})
                        continue
                    ok_t, t_info = _move_to_trash(target)
                    if ok_t:
                        actions.append({"path": str(target), "action": "trashed"})
                    else:
                        errors.append(t_info)
                else:
                    errors.append(f"{raw_target}: unknown snapshot state '{state}'.")

            ok_all = not errors and not conflicts
            if not dry_run and ok_all:
                manifest["status"] = "undone"
                manifest["undone_ts"] = time.time()
                manifest["last_undo_count"] = len(actions)
                atomic_write_json(rp_dir / "manifest.json", manifest, keep_backup=False)

        return {
            "ok": ok_all,
            "rp_id": rp_id,
            "mission_id": str(manifest.get("mission_id") or ""),
            "dry_run": dry_run,
            "status": "dry_run" if dry_run else ("undone" if ok_all else "partial_or_blocked"),
            "actions": actions,
            "conflicts": conflicts,
            "errors": errors,
        }

    def _read_journal(self) -> list[dict[str, Any]]:
        if not self.journal_path.is_file():
            return []
        rows: list[dict[str, Any]] = []
        for line in self.journal_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    rows.append(obj)
            except Exception:
                continue
        return rows

    def _undo_journal_mission(
        self,
        mission_id: str,
        rows: list[dict[str, Any]],
        *,
        allowed_roots: Sequence[Path | str],
        dry_run: bool,
        force: bool,
    ) -> dict[str, Any]:
        target_ops = [r for r in rows if r.get("mission_id") == mission_id and r.get("status") != "undone"]
        if not target_ops:
            return {"ok": False, "error": f"No undoable journal ops for mission '{mission_id}'."}

        actions: list[dict[str, Any]] = []
        conflicts: list[dict[str, Any]] = []
        errors: list[str] = []

        for entry in reversed(target_ops):
            op = str(entry.get("op") or "").lower()
            src_raw = str(entry.get("src") or "")
            dst_raw = str(entry.get("dst") or "")
            bp_raw = str(entry.get("backup_path") or "")
            post_sha = str(entry.get("post_sha256") or "")

            if op in {"move", "rename"} and dst_raw:
                src_p, e1 = _validate_target_path(src_raw, allowed_roots=allowed_roots, require_allowed_roots=True)
                dst_p, e2 = _validate_target_path(dst_raw, allowed_roots=allowed_roots, require_allowed_roots=True)
                if e1 or e2 or src_p is None or dst_p is None:
                    errors.append(e1 or e2 or "Invalid move/rename path.")
                    continue
                if not dst_p.exists():
                    actions.append({"path": str(dst_p), "action": "missing_dst"})
                    continue
                if src_p.exists() and not force:
                    conflicts.append({"path": str(src_p), "action": "move_back", "reason": "Original source path already exists."})
                    continue
                if dry_run:
                    actions.append({"path": str(dst_p), "dst": str(src_p), "action": "would_move_back"})
                    continue
                overwritten_backup = ""
                if src_p.exists():
                    if not force:
                        conflicts.append({"path": str(src_p), "action": "move_back", "reason": "Original source path already exists."})
                        continue
                    try:
                        if _is_symlink_or_junction(src_p) or not src_p.is_file():
                            errors.append(f"Refusing force overwrite of non-file or symlink/junction '{src_p}'.")
                            continue
                        fb_dir = self.store_dir / "force_backups"
                        fb_dir.mkdir(parents=True, exist_ok=True)
                        safe_nm = _SAFE_NAME_RE.sub("_", src_p.name)[:60] or "file"
                        fb_path = fb_dir / f"{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}_{safe_nm}"
                        shutil.copy2(src_p, fb_path)
                        overwritten_backup = str(fb_path)
                    except OSError as exc:
                        errors.append(f"Failed to back up existing destination before force overwrite '{src_p.name}': {type(exc).__name__}")
                        continue
                src_p.parent.mkdir(parents=True, exist_ok=True)
                os.replace(dst_p, src_p)
                act_rec: dict[str, Any] = {"path": str(dst_p), "dst": str(src_p), "action": "moved_back"}
                if overwritten_backup:
                    act_rec["overwritten_backup"] = overwritten_backup
                actions.append(act_rec)

            elif op in {"copy", "create"}:
                rem_raw = dst_raw or src_raw
                rem_p, er = _validate_target_path(rem_raw, allowed_roots=allowed_roots, require_allowed_roots=True)
                if er or rem_p is None:
                    errors.append(er or "Invalid copy/create path.")
                    continue
                if not rem_p.exists():
                    actions.append({"path": str(rem_p), "action": "already_absent"})
                    continue
                if rem_p.is_file() and post_sha and not force and _sha256_file(rem_p) != post_sha:
                    conflicts.append({"path": str(rem_p), "action": "trash", "reason": "File modified externally."})
                    continue
                if dry_run:
                    actions.append({"path": str(rem_p), "action": "would_trash"})
                    continue
                ok_t, t_info = _move_to_trash(rem_p)
                if ok_t:
                    actions.append({"path": str(rem_p), "action": "trashed"})
                else:
                    errors.append(t_info)

            elif op in {"write", "edit"} and bp_raw:
                src_p, es = _validate_target_path(src_raw, allowed_roots=allowed_roots, require_allowed_roots=True)
                bp_raw_p = Path(bp_raw).expanduser()
                try:
                    bp_is_link = _is_symlink_or_junction(bp_raw_p)
                    bp = bp_raw_p.resolve(strict=False)
                    if not bp_is_link:
                        bp_is_link = _is_symlink_or_junction(bp)
                except OSError:
                    bp = bp_raw_p
                    bp_is_link = True
                in_store = _is_within_roots(bp, (self.store_dir,))
                if es or src_p is None or not in_store or not bp.is_file() or bp_is_link:
                    errors.append(es or f"Invalid or outside-store backup for '{src_raw}'.")
                    continue
                expected_sha = str(entry.get("pre_sha256") or entry.get("sha256") or "")
                post_check_sha = str(entry.get("post_sha256") or entry.get("sha256") or "")
                if src_p.is_file() and post_check_sha and not force and _sha256_file(src_p) != post_check_sha:
                    conflicts.append({"path": str(src_p), "action": "restore", "reason": "File modified externally after recorded op."})
                    continue
                if dry_run:
                    actions.append({"path": str(src_p), "action": "would_restore", "expected_sha256": expected_sha})
                    continue
                ok_r, r_info = _atomic_restore_copy(bp, src_p, expected_sha, None)
                if ok_r:
                    actions.append({"path": str(src_p), "action": "restored", "sha256": r_info})
                else:
                    errors.append(r_info)
            else:
                actions.append({"path": src_raw, "action": f"skipped_{op}"})

        ok_all = not errors and not conflicts
        if not dry_run and ok_all:
            with self._lock:
                updated_rows: list[dict[str, Any]] = []
                now = time.time()
                for row in rows:
                    if row.get("mission_id") == mission_id and row.get("status") != "undone":
                        row = {**row, "status": "undone", "undone_ts": now}
                    updated_rows.append(row)
                tmp = self.journal_path.with_name(f".journal.tmp.{os.getpid()}.{uuid.uuid4().hex[:6]}")
                with open(tmp, "w", encoding="utf-8", newline="\n") as f:
                    for row in updated_rows:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                os.replace(tmp, self.journal_path)

        return {
            "ok": ok_all,
            "mission_id": mission_id,
            "source": "journal",
            "dry_run": dry_run,
            "status": "dry_run" if dry_run else ("undone" if ok_all else "partial_or_blocked"),
            "actions": actions,
            "conflicts": conflicts,
            "errors": errors,
        }

    def undo_last_mission(
        self,
        *,
        allowed_roots: Sequence[Path | str],
        dry_run: bool = False,
        force: bool = False,
    ) -> dict[str, Any]:
        """Undo the most recent undoable restore point (or latest recorded journal mission)."""
        if not allowed_roots:
            return {"ok": False, "error": "allowed_roots is required and cannot be empty."}
        rps = [rp for rp in self.list_restore_points(limit=50) if rp["status"] == "ready"]
        if rps:
            return self.undo_restore_point(rps[0]["rp_id"], allowed_roots=allowed_roots, dry_run=dry_run, force=force)
        rows = self._read_journal()
        pending_missions = [r for r in reversed(rows) if r.get("status") != "undone" and r.get("mission_id")]
        if pending_missions:
            return self._undo_journal_mission(
                str(pending_missions[0]["mission_id"]),
                rows,
                allowed_roots=allowed_roots,
                dry_run=dry_run,
                force=force,
            )
        return {"ok": False, "error": "No undoable restore point or mission found."}


def build_undo_skill_specs(manager_getter: Callable[[], UndoManager | None] | None = None) -> tuple[Any, ...]:
    """Return ready-to-wire SkillSpecs: undo.list, undo.create_snapshot, undo.last_mission."""
    from .skill_registry import SkillSpec

    def _get_mgr(ctx: dict[str, Any]) -> UndoManager | None:
        mgr = manager_getter() if callable(manager_getter) else None
        if mgr is None and isinstance(ctx, dict):
            mgr = ctx.get("undo_manager")
        return mgr

    def _adapt_list(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        mgr = _get_mgr(ctx)
        if mgr is None:
            return {"ok": False, "error": "UndoManager is not configured."}
        items = mgr.list_restore_points(
            mission_id=str(params.get("mission_id") or ""),
            limit=int(params.get("limit") if params.get("limit") is not None else 20),
        )
        return {"ok": True, "items": items, "count": len(items)}

    def _adapt_snapshot(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        mgr = _get_mgr(ctx)
        if mgr is None:
            return {"ok": False, "error": "UndoManager is not configured."}
        if ctx.get("dry_run"):
            return {
                "ok": True,
                "dry_run": True,
                "mission_id": str(params.get("mission_id") or ""),
                "file_count": len(list(params.get("target_paths") or [])),
                "message": "Dry-run: snapshot not written.",
            }
        return mgr.create_restore_point(
            str(params["mission_id"]),
            str(params.get("label") or "snapshot"),
            list(params.get("target_paths") or []),
            allowed_roots=list(params["allowed_roots"]) if params.get("allowed_roots") is not None else None,
        )

    def _adapt_last_mission(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        mgr = _get_mgr(ctx)
        if mgr is None:
            return {"ok": False, "error": "UndoManager is not configured."}
        dry = bool(params.get("dry_run", False) or ctx.get("dry_run", False))
        return mgr.undo_last_mission(
            allowed_roots=list(params.get("allowed_roots") or []),
            dry_run=dry,
        )

    return (
        SkillSpec(
            name="undo.list",
            group="files",
            description="List stored mission restore points (read-only)",
            input_schema={"mission_id": "str", "limit": "int"},
            output_schema={"items": "list", "count": "int"},
            permission_tier="readonly",
            requires_online=False,
            resource_class="light",
            timeout_s=5.0,
            idempotent=True,
            verifier="result_ok",
            handler=_adapt_list,
            required_inputs=(),
            adapter_mode="live",
        ),
        SkillSpec(
            name="undo.create_snapshot",
            group="files",
            description="Create a SHA-256 verified restore point snapshot before bulk file changes",
            input_schema={"mission_id": "str", "label": "str", "target_paths": "list", "allowed_roots": "list"},
            output_schema={"rp_id": "str", "file_count": "int", "total_bytes": "int"},
            permission_tier="reversible_local",
            requires_online=False,
            resource_class="light",
            timeout_s=30.0,
            idempotent=False,
            verifier="result_ok",
            handler=_adapt_snapshot,
            required_inputs=("mission_id", "target_paths"),
            adapter_mode="live",
        ),
        SkillSpec(
            name="undo.last_mission",
            group="files",
            description="Roll back the most recent undoable restore point or mission journal safely",
            input_schema={"allowed_roots": "list", "dry_run": "bool"},
            output_schema={"actions": "list", "conflicts": "list", "errors": "list"},
            permission_tier="reversible_local",
            requires_online=False,
            resource_class="light",
            timeout_s=30.0,
            idempotent=False,
            verifier="result_ok",
            handler=_adapt_last_mission,
            required_inputs=("allowed_roots",),
            adapter_mode="live",
        ),
    )
