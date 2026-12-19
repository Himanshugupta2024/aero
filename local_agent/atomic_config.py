"""Atomic validate-before-swap file persistence with same-directory .bak rollback.

Inspired by llm.asm's compile-before-swap pattern: never overwrites the live
config, .env, or playbook until the staged content validates cleanly.
Zero live code execution (no eval/exec). Backups always stay in the target's
own directory (never %TEMP%) so secrets never leak to shared temp folders.
"""

from __future__ import annotations

import json
import os
import shutil
import uuid
from pathlib import Path
from typing import Any, Callable


def _unlink_quiet(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def backup_path_for(target: Path) -> Path:
    """Return same-directory backup path (<name>.bak) for target."""
    return target.with_name(target.name + ".bak")


def atomic_write_text(
    target: Path,
    content: str,
    *,
    validator: Callable[[str], tuple[bool, str]] | None = None,
    keep_backup: bool = True,
    encoding: str = "utf-8",
) -> tuple[bool, str]:
    """Validate, stage to same-dir temp, fsync, backup previous to .bak, and os.replace()."""
    if not isinstance(content, str):
        return False, "Content must be a string."
    if validator is not None:
        try:
            ok, why = validator(content)
        except Exception as exc:
            return False, f"Validation raised {type(exc).__name__}: {exc}"
        if not ok:
            return False, why or "Validation failed."

    target = Path(target)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return False, f"Cannot create directory {target.parent}: {exc}"

    tmp_path = target.with_name(f".{target.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    try:
        with open(tmp_path, "w", encoding=encoding, newline="\n") as f:
            f.write(content)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass

        if keep_backup and target.is_file():
            bak = backup_path_for(target)
            bak_tmp = bak.with_name(f".{bak.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:6]}")
            try:
                shutil.copy2(target, bak_tmp)
                os.replace(bak_tmp, bak)
            except OSError:
                _unlink_quiet(bak_tmp)
                # Best-effort backup failure should not block a valid atomic swap.

        os.replace(tmp_path, target)
        return True, str(target)
    except OSError as exc:
        _unlink_quiet(tmp_path)
        return False, f"Atomic write failed for {target.name}: {exc}"


def atomic_write_json(
    target: Path,
    payload: Any,
    *,
    validator: Callable[[Any], tuple[bool, str]] | None = None,
    keep_backup: bool = True,
    indent: int = 2,
    ensure_ascii: bool = False,
) -> tuple[bool, str]:
    """Validate object, serialize JSON, round-trip sanity check, and atomically replace target."""
    if validator is not None:
        try:
            ok, why = validator(payload)
        except Exception as exc:
            return False, f"Validation raised {type(exc).__name__}: {exc}"
        if not ok:
            return False, why or "JSON validation failed."

    try:
        text = json.dumps(payload, indent=indent, ensure_ascii=ensure_ascii) + "\n"
    except (TypeError, ValueError) as exc:
        return False, f"JSON serialization failed: {exc}"

    def _roundtrip(raw: str) -> tuple[bool, str]:
        try:
            json.loads(raw)
            return True, "ok"
        except Exception as exc:
            return False, f"Serialized JSON failed round-trip check: {exc}"

    return atomic_write_text(target, text, validator=_roundtrip, keep_backup=keep_backup)


def restore_last_good(
    target: Path,
    *,
    validator: Callable[[str], tuple[bool, str]] | None = None,
) -> tuple[bool, str]:
    """Atomically restore <target>.bak onto <target> if present and valid."""
    target = Path(target)
    bak = backup_path_for(target)
    if not bak.is_file():
        return False, f"No backup found at {bak.name}."
    try:
        data = bak.read_text(encoding="utf-8")
    except OSError as exc:
        return False, f"Cannot read backup {bak.name}: {exc}"
    return atomic_write_text(target, data, validator=validator, keep_backup=False)
