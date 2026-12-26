"""Pure diff guard & suppression-comment checker inspired by Debt Crew (local, zero cost).

Validates unified git diffs without spawning subprocesses or touching disk:
- Enforces max_files and max_lines caps (added + deleted lines).
- Parses unified diff hunks and flags ONLY newly added or rule-widened
  suppression comments (moved, unchanged, and removed comments are ignored).
- Supports Python (# noqa, # type: ignore, # pragma: no cover, # pylint: disable,
  # pyright: ignore, # ruff: noqa) and JS/TS/generic (eslint-disable, @ts-ignore,
  @ts-expect-error, @ts-nocheck, NOSONAR, istanbul ignore, c8 ignore, etc.).
"""

from __future__ import annotations

import re
from pathlib import PurePosixPath
from typing import Any

DEFAULT_MAX_FILES = 3
DEFAULT_MAX_LINES = 80
DEFAULT_MAX_DIFF_BYTES = 512_000

CODE_EXTENSIONS = frozenset({
    ".py", ".pyi", ".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx",
    ".java", ".kt", ".cs", ".go", ".rs", ".c", ".cc", ".cpp", ".h",
})

_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")

_SUPPRESSION_RE = re.compile(
    r"(?:"
    r"#\s*ruff:\s*noqa\b|"
    r"#\s*noqa\b|"
    r"#\s*type:\s*ignore\b|"
    r"#\s*pragma:\s*no\s+cover\b|"
    r"#\s*pylint:\s*disable\b|"
    r"#\s*pyright:\s*ignore\b|"
    r"eslint-disable(?:-next-line|-line)?\b|"
    r"@ts-ignore\b|"
    r"@ts-expect-error\b|"
    r"@ts-nocheck\b|"
    r"\bNOSONAR\b|"
    r"istanbul\s+ignore\b|"
    r"c8\s+ignore\b|"
    r"jshint\s+ignore\b|"
    r"prettier-ignore\b"
    r")",
    re.I,
)

_RULE_SCOPED_KINDS = frozenset({
    "noqa",
    "ruff-noqa",
    "type-ignore",
    "pylint-disable",
    "pyright-ignore",
    "eslint-disable",
    "eslint-disable-line",
    "eslint-disable-next-line",
})


def _norm_kind(matched: str) -> str:
    s = matched.lower().lstrip("#").strip()
    s = re.sub(r"[:\s]+", "-", s)
    return s.strip("-")


def _extract_rules(kind: str, rest: str) -> list[str]:
    if kind not in _RULE_SCOPED_KINDS:
        return []
    head = rest.strip()
    if kind == "type-ignore" or kind == "pyright-ignore":
        m = re.match(r"^\[\s*([^\]]+)\]", head)
        if not m:
            return []
        raw = m.group(1)
    elif kind.startswith("eslint-disable"):
        raw = re.sub(r"\*/.*$", "", head).split(" --", 1)[0]
    else:
        # Python "# noqa: F401, S603 - reason" or "# pylint: disable=foo,bar"
        if not head.startswith((":", "=")):
            return []
        raw = head[1:]
        raw = re.split(r"\s[-#]\s|\s+#|\s+--\s|$", raw, maxsplit=1)[0]
    return [r.strip().lower() for r in raw.split(",") if r.strip()]


def find_suppression(source: str) -> dict[str, Any] | None:
    """Return normalized suppression metadata for one source line, or None."""
    m = _SUPPRESSION_RE.search(source)
    if m is None:
        return None
    kind = _norm_kind(m.group(0))
    text = re.sub(r"\s*\*/\s*$", "", source[m.start():]).strip()
    rest = source[m.end():]
    return {
        "kind": kind,
        "text": text[:160],
        "rules": _extract_rules(kind, rest),
    }


def _is_widened(added: dict[str, Any], removed: list[dict[str, Any]]) -> bool:
    if any(r["text"] == added["text"] for r in removed):
        return False
    kind = str(added["kind"])
    rules = list(added["rules"])
    if kind not in _RULE_SCOPED_KINDS or not rules:
        # Unscoped suppression (e.g. bare "# noqa", "@ts-ignore", "NOSONAR") always fails unless exact text existed.
        return True
    same_kind = [r for r in removed if r["kind"] == kind]
    if any(not r["rules"] for r in same_kind):
        # Narrowing from blanket suppression to specific rules is allowed.
        return False
    known = {rule for r in same_kind for rule in r["rules"]}
    return any(rule not in known for rule in rules)


def _is_code_file(rel_path: str) -> bool:
    if not rel_path:
        return False
    ext = PurePosixPath(rel_path).suffix.lower()
    return ext in CODE_EXTENSIONS


def _norm_diff_path(raw: str) -> str:
    p = raw.strip().strip('"')
    if p == "/dev/null":
        return ""
    if p.startswith(("a/", "b/")):
        p = p[2:]
    return p.replace("\\", "/")


def added_suppressions(
    diff_text: str,
    *,
    allow_files: set[str] | frozenset[str] = frozenset(),
    code_extensions_only: bool = True,
) -> list[dict[str, Any]]:
    """Return suppressions newly added or widened in a unified git diff."""
    out: list[dict[str, Any]] = []
    cur_file = ""
    removed: list[dict[str, Any]] = []
    added: list[dict[str, Any]] = []
    next_line = 0
    is_binary = False
    allow_norm = {p.replace("\\", "/").lstrip("./") for p in allow_files if p}

    def _flush() -> None:
        nonlocal removed, added
        if (
            cur_file
            and not is_binary
            and cur_file.lstrip("./") not in allow_norm
            and (not code_extensions_only or _is_code_file(cur_file))
        ):
            for item in added:
                if _is_widened(item, removed):
                    out.append({
                        "file": cur_file,
                        "line": int(item["line"]),
                        "kind": str(item["kind"]),
                        "text": str(item["text"]),
                    })
        removed = []
        added = []

    for raw in (diff_text or "").splitlines():
        if raw.startswith("diff --git "):
            _flush()
            cur_file = ""
            is_binary = False
            next_line = 0
            continue
        if raw.startswith("Binary files ") or raw == "GIT binary patch":
            is_binary = True
            continue
        if raw.startswith("+++ "):
            p = _norm_diff_path(raw[4:])
            if p:
                cur_file = p
            continue
        if raw.startswith("--- "):
            continue
        hm = _HUNK_RE.match(raw)
        if hm is not None:
            next_line = int(hm.group(1))
            continue
        if raw.startswith("+"):
            found = find_suppression(raw[1:])
            if found is not None:
                added.append({**found, "line": next_line})
            next_line += 1
        elif raw.startswith("-"):
            found = find_suppression(raw[1:])
            if found is not None:
                removed.append({**found, "line": 0})
        elif raw.startswith(" "):
            next_line += 1
    _flush()
    return out


def check_unified_diff(
    diff_text: str,
    *,
    max_files: int = DEFAULT_MAX_FILES,
    max_lines: int = DEFAULT_MAX_LINES,
    reject_suppressions: bool = True,
    allow_suppression_files: tuple[str, ...] | list[str] | set[str] | frozenset[str] = (),
    max_diff_bytes: int = DEFAULT_MAX_DIFF_BYTES,
    require_nonempty: bool = False,
) -> dict[str, Any]:
    """Validate unified git diff bounds (files, lines) and added/widened suppressions."""
    raw = diff_text or ""
    raw_bytes = len(raw.encode("utf-8", "replace"))
    if max_diff_bytes > 0 and raw_bytes > max_diff_bytes:
        return {
            "ok": False,
            "reason_code": "DIFF_TOO_MANY_LINES",
            "message": f"Diff exceeds byte cap ({raw_bytes} > {max_diff_bytes} bytes).",
            "changed_files": [],
            "changed_file_count": 0,
            "added_lines": 0,
            "deleted_lines": 0,
            "total_lines": 0,
            "added_suppressions": [],
            "binary_files": [],
            "truncated": True,
        }

    changed_files: list[str] = []
    binary_files: list[str] = []
    seen_files: set[str] = set()
    cur_file = ""
    minus_file = ""
    cur_binary = False
    added_lines = 0
    deleted_lines = 0
    in_hunk = False

    def _record_file(path: str, *, binary: bool = False) -> None:
        if not path:
            return
        if path not in seen_files:
            seen_files.add(path)
            changed_files.append(path)
        if binary and path not in binary_files:
            binary_files.append(path)

    for line in raw.splitlines():
        if line.startswith("diff --git "):
            cur_file = ""
            minus_file = ""
            cur_binary = False
            in_hunk = False
            parts = line.split()
            if len(parts) >= 4:
                cand = _norm_diff_path(parts[3])
                if cand:
                    cur_file = cand
            continue
        if line.startswith("Binary files ") or line == "GIT binary patch":
            cur_binary = True
            _record_file(cur_file or minus_file, binary=True)
            continue
        if line.startswith("--- "):
            minus_file = _norm_diff_path(line[4:])
            continue
        if line.startswith("+++ "):
            plus_file = _norm_diff_path(line[4:])
            eff = plus_file or minus_file or cur_file
            cur_file = eff
            _record_file(eff, binary=cur_binary)
            continue
        if _HUNK_RE.match(line):
            in_hunk = True
            if cur_file:
                _record_file(cur_file, binary=cur_binary)
            continue
        if not in_hunk or cur_binary:
            continue
        if line.startswith("+"):
            added_lines += 1
        elif line.startswith("-"):
            deleted_lines += 1

    total_lines = added_lines + deleted_lines
    supps: list[dict[str, Any]] = (
        added_suppressions(raw, allow_files=set(allow_suppression_files))
        if reject_suppressions
        else []
    )
    base = {
        "changed_files": changed_files,
        "changed_file_count": len(changed_files),
        "added_lines": added_lines,
        "deleted_lines": deleted_lines,
        "total_lines": total_lines,
        "added_suppressions": supps,
        "binary_files": binary_files,
        "truncated": False,
    }

    if require_nonempty and not changed_files and total_lines == 0:
        return {**base, "ok": False, "reason_code": "DIFF_EMPTY", "message": "Diff is empty (no changes produced)."}
    if max_files > 0 and len(changed_files) > int(max_files):
        return {
            **base,
            "ok": False,
            "reason_code": "DIFF_TOO_MANY_FILES",
            "message": f"Diff touches {len(changed_files)} file(s), exceeding max_files={int(max_files)}.",
        }
    if max_lines > 0 and total_lines > int(max_lines):
        return {
            **base,
            "ok": False,
            "reason_code": "DIFF_TOO_MANY_LINES",
            "message": f"Diff changes {total_lines} line(s) (+{added_lines}/-{deleted_lines}), exceeding max_lines={int(max_lines)}.",
        }
    if supps:
        first = supps[0]
        return {
            **base,
            "ok": False,
            "reason_code": "SUPPRESSION_ADDED",
            "message": f"Rejected added/widened suppression '{first['kind']}' at {first['file']}:{first['line']}.",
        }
    return {**base, "ok": True, "reason_code": "OK", "message": f"Diff passed ({len(changed_files)} file(s), {total_lines} line(s))."}
