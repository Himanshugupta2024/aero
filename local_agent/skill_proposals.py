"""Safe self-extension: reviewable skill proposal & unified-diff generator.

Safety guarantees:
- Writes draft proposals STRICTLY under ``AERO_HOME/skill_proposals`` (or an
  explicit caller-supplied ``store_dir``). NEVER writes into ``local_agent/``.
- NEVER imports, executes, ``eval``s, or ``exec``s proposed code.
- Static AST safety scan flags syntax errors, dangerous builtins/calls
  (``os.system``, ``subprocess`` w/ ``shell=True``, ``eval``, ``exec``,
  ``compile``, ``__import__``, ``shutil.rmtree``, ``unlink``, protected-path
  ``open``, policy/audit/killswitch edits), and hardcoded secrets.
- Enforces dotted skill-name validation, rejects shell/exec/eval names, checks
  ``SKILL_GROUPS`` and ``PERMISSION_TIERS``, and rejects suspiciously low tiers
  for destructive/external/comms/submit/publish/login skill names.
- Even ``review_proposal(..., decision='approved_for_merge')`` ONLY updates
  proposal metadata — a human must always review and merge manually.
"""

from __future__ import annotations

import ast
import difflib
import json
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Mapping

from .atomic_config import atomic_write_json, atomic_write_text
from .audit import _KV_SECRET_RE, scrub_audit_detail
from .brain import DEFAULT_HOME_DIR, scrub_secrets
from .permission_policy import APPROVAL_REQUIRED_TIERS, PERMISSION_TIERS, _TIER_RANK, is_protected_path
from .skill_registry import SKILL_GROUPS, SkillSpec

_SKILL_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*\.[a-z][a-z0-9_]*$")
_PROPOSAL_ID_RE = re.compile(r"^prop_[0-9a-zA-Z_\-]{6,64}$")
_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")
_ALLOWED_SCHEMA_TYPES = frozenset({"str", "int", "float", "bool", "path", "list", "dict"})
_ALLOWED_REVIEW_DECISIONS = frozenset({"approved_for_merge", "rejected"})
_ALLOWED_LIST_STATUSES = frozenset({"all", "pending_review", "approved_for_merge", "rejected"})

_BLOCKED_NAME_TOKENS = frozenset({
    "shell",
    "exec",
    "execute",
    "eval",
    "bash",
    "sh",
    "zsh",
    "powershell",
    "pwsh",
    "cmd",
    "subprocess",
    "terminal",
    "bypass",
})
_PROTECTED_POLICY_NAMES = frozenset({
    "permission_policy",
    "permission_policy.py",
    "audit",
    "audit.py",
    "killswitch",
    "killswitch.py",
})
_EXTRA_SECRET_RE = re.compile(
    r"(?:ghp_[0-9A-Za-z]{20,}|github_pat_[0-9A-Za-z_]{20,}|AIza[0-9A-Za-z\-_]{18,}|"
    r"sk-[0-9A-Za-z\-_]{18,}|gsk_[0-9A-Za-z]{20,}|xox[abprs]-[0-9A-Za-z\-]{10,}|"
    r"AKIA[0-9A-Z]{16})"
)
_CTRL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")

_DESTRUCTIVE_TOKENS = frozenset({
    "delete",
    "remove",
    "rm",
    "wipe",
    "format",
    "shred",
    "erase",
    "destroy",
    "unlink",
    "pay",
    "purchase",
    "transfer",
    "deploy",
    "commit",
    "push",
    "login",
    "credential",
    "enroll",
    "sudo",
    "admin",
})
_JOB_SUBMIT_TOKENS = frozenset({"submit"})
_PUBLISH_TOKENS = frozenset({"publish", "tweet"})
_EXTERNAL_COMMS_TOKENS = frozenset({"send", "email", "mail", "message", "sms", "whatsapp", "slack"})
_REVERSIBLE_TOKENS = frozenset({"write", "edit", "update", "create", "move", "rename", "copy", "mkdir", "append", "patch"})

_DANGEROUS_CALL_NAMES = frozenset({"eval", "exec", "compile", "__import__", "breakpoint"})
_DANGEROUS_ATTR_CALLS: dict[tuple[str, str], str] = {
    ("os", "system"): "os.system",
    ("os", "popen"): "os.popen",
    ("os", "remove"): "os.remove",
    ("os", "unlink"): "os.unlink",
    ("os", "rmdir"): "os.rmdir",
    ("shutil", "rmtree"): "shutil.rmtree",
    ("importlib", "import_module"): "importlib.import_module",
    ("importlib", "__import__"): "importlib.__import__",
    ("runpy", "run_module"): "runpy.run_module",
    ("runpy", "run_path"): "runpy.run_path",
}
_SUBPROCESS_CALLS = frozenset({"run", "Popen", "call", "check_call", "check_output", "getoutput", "getstatusoutput"})
_SHUTIL_MUTATING_CALLS = frozenset({
    "copy",
    "copy2",
    "copyfile",
    "copyfileobj",
    "copytree",
    "move",
    "rmtree",
    "make_archive",
    "unpack_archive",
    "chown",
})
_OS_MUTATING_CALLS = frozenset({
    "open",
    "write",
    "mkdir",
    "makedirs",
    "rename",
    "renames",
    "replace",
    "symlink",
    "link",
    "chmod",
    "chown",
    "truncate",
    "utime",
    "remove",
    "unlink",
    "rmdir",
    "removedirs",
    "system",
    "popen",
})
_PATH_MUTATING_ATTRS = frozenset({
    "write_text",
    "write_bytes",
    "mkdir",
    "touch",
    "rename",
    "replace",
    "symlink_to",
    "hardlink_to",
    "rmdir",
    "unlink",
})
_READONLY_BLOCKED_IMPORTS = frozenset({"subprocess", "shutil", "ctypes", "importlib", "runpy", "pty", "socket"})
_DYNAMIC_EXEC_ATTRS = frozenset({"getattr", "setattr", "delattr", "__getattribute__"})
_MAX_CODE_CHARS = 32000


def _collect_import_aliases(tree: ast.AST) -> tuple[dict[str, str], dict[str, str]]:
    """Map imported module aliases -> canonical module name, and symbol aliases -> 'mod.attr'."""
    mod_aliases: dict[str, str] = {}
    sym_aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".")[0]
                mod_aliases[bound] = alias.name
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for alias in node.names:
                if alias.name == "*":
                    continue
                bound = alias.asname or alias.name
                sym_aliases[bound] = f"{mod}.{alias.name}" if mod else alias.name
    return mod_aliases, sym_aliases


def _is_write_or_ambiguous_mode(node: ast.Call) -> tuple[bool, str]:
    """Return (is_mutating_or_ambiguous, detail) for open()/Path.open() calls."""
    # open(file, mode='r', ...) or Path.open(mode='r', ...)
    is_method = isinstance(node.func, ast.Attribute)
    mode_node: ast.AST | None = None
    mode_idx = 0 if is_method else 1
    if len(node.args) > mode_idx:
        mode_node = node.args[mode_idx]
    else:
        for kw in node.keywords:
            if kw.arg == "mode":
                mode_node = kw.value
                break
            if kw.arg is None:
                # **kwargs could smuggle mode='w' -> fail closed.
                return True, "ambiguous open() keyword arguments (**kwargs) could enable write mode"
    if mode_node is None:
        return False, ""
    if not isinstance(mode_node, ast.Constant) or not isinstance(mode_node.value, str):
        return True, "non-constant open() mode is ambiguous and blocked for readonly skills"
    mode_str = mode_node.value.lower()
    if any(ch in mode_str for ch in ("w", "a", "x", "+")):
        return True, f"write/append/create mode {mode_node.value!r} is forbidden for readonly skills"
    return False, ""


def _aero_home() -> Path:
    raw = (os.environ.get("AERO_HOME") or "").strip()
    if raw:
        return Path(raw).expanduser()
    return DEFAULT_HOME_DIR


def default_proposal_store_dir() -> Path:
    return _aero_home() / "skill_proposals"


def _resolve_store_dir(store_dir: Path | str | None = None) -> Path:
    if store_dir is not None:
        return Path(store_dir).expanduser().resolve(strict=False)
    return default_proposal_store_dir().resolve(strict=False)


def _scrub(text: Any, *, max_chars: int = 2000) -> str:
    raw = _EXTRA_SECRET_RE.sub("***", scrub_secrets(str(text or "")))
    return scrub_audit_detail(raw, max_chars=max_chars)


def _name_tokens(skill_name: str) -> set[str]:
    return {t for t in _TOKEN_SPLIT_RE.split((skill_name or "").lower()) if t}


def _required_tier_floor(skill_name: str) -> tuple[str, str]:
    tokens = _name_tokens(skill_name)
    if tokens & _DESTRUCTIVE_TOKENS:
        return "financial_destructive", "destructive/sensitive/login action"
    if tokens & _JOB_SUBMIT_TOKENS:
        return "job_submit", "submission action"
    if tokens & _PUBLISH_TOKENS:
        return "public_publish", "public publishing action"
    if tokens & _EXTERNAL_COMMS_TOKENS:
        return "external_comms", "external communication action"
    if tokens & _REVERSIBLE_TOKENS:
        return "reversible_local", "mutating local action"
    return "readonly", ""


def _validate_skill_name(raw_name: str) -> tuple[str, str]:
    name = (raw_name or "").strip()
    if not _SKILL_NAME_RE.match(name):
        return "", (
            f"Invalid skill_name '{_scrub(name, max_chars=80)}'. "
            "Expected dotted lowercase identifier like 'files.count_lines'."
        )
    hit = _name_tokens(name) & _BLOCKED_NAME_TOKENS
    if hit:
        return "", f"Blocked forbidden skill name token(s): {', '.join(sorted(hit))}."
    return name, ""


def _normalize_schema(params_schema: Mapping[str, str] | None) -> tuple[dict[str, str] | None, str]:
    if params_schema is None:
        return {}, ""
    if not isinstance(params_schema, Mapping):
        return None, "params_schema must be a dict mapping param name -> primitive type."
    clean: dict[str, str] = {}
    for k, v in params_schema.items():
        ks = str(k or "").strip()
        vs = str(v or "").strip().lower()
        if not re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*$", ks):
            return None, f"Invalid param name '{_scrub(ks, max_chars=40)}' in params_schema."
        if vs not in _ALLOWED_SCHEMA_TYPES:
            return None, f"Unsupported schema type '{vs}' for '{ks}'. Allowed: {sorted(_ALLOWED_SCHEMA_TYPES)}."
        clean[ks] = vs
    return clean, ""


def _dotted_attr_name(node: ast.AST) -> tuple[str, str]:
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        return node.value.id, node.attr
    return "", ""


def _is_true_const(node: ast.AST | None) -> bool:
    return isinstance(node, ast.Constant) and node.value is True


def scan_proposal_code(code: str, *, permission_tier: str = "") -> dict[str, Any]:
    """Statically AST-scan proposed Python code without executing or importing it.

    NOTE: Static AST analysis is defense-in-depth, NOT a complete sandbox.
    Runtime permission enforcement remains mandatory.
    """
    is_readonly = (permission_tier or "").strip().lower() == "readonly"
    sandbox_note = "Static AST scan only — not a complete sandbox. Runtime permission enforcement remains mandatory."
    src = str(code or "")
    findings: list[dict[str, Any]] = []
    if len(src) > _MAX_CODE_CHARS:
        return {
            "ok": False,
            "syntax_ok": False,
            "findings": [{"severity": "block", "rule": "code_too_large", "line": 0, "detail": "Proposed code exceeds max size."}],
            "sandbox_note": sandbox_note,
        }
    if not src.strip():
        return {"ok": True, "syntax_ok": True, "findings": [], "sandbox_note": sandbox_note}

    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return {
            "ok": False,
            "syntax_ok": False,
            "findings": [{
                "severity": "block",
                "rule": "syntax_error",
                "line": int(exc.lineno or 0),
                "detail": _scrub(exc.msg or "SyntaxError", max_chars=160),
            }],
            "sandbox_note": sandbox_note,
        }

    mod_aliases, sym_aliases = _collect_import_aliases(tree)

    # Check raw source for hardcoded secrets (only flag real key patterns or secret-like string assignments).
    for lineno, line in enumerate(src.splitlines(), start=1):
        if _EXTRA_SECRET_RE.search(line) or _KV_SECRET_RE.search(line):
            findings.append({
                "severity": "block",
                "rule": "hardcoded_secret",
                "line": lineno,
                "detail": "Potential hardcoded secret or API key detected (redacted).",
            })
        elif scrub_secrets(line) != line:
            findings.append({
                "severity": "block",
                "rule": "hardcoded_secret",
                "line": lineno,
                "detail": "Secret token pattern detected in source line (redacted).",
            })

    def _block(rule: str, line: int, detail: str) -> None:
        findings.append({"severity": "block", "rule": rule, "line": line, "detail": detail})

    def _warn(rule: str, line: int, detail: str) -> None:
        findings.append({"severity": "warn", "rule": rule, "line": line, "detail": detail})

    for node in ast.walk(tree):
        lineno = int(getattr(node, "lineno", 0) or 0)

        # Block dynamic/dangerous module imports in readonly proposals (and ctypes/runpy always).
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top in {"ctypes", "runpy"}:
                    _block(f"forbidden_import:{top}", lineno, f"Importing '{alias.name}' is forbidden.")
                elif is_readonly and top in _READONLY_BLOCKED_IMPORTS:
                    _block(f"readonly_forbidden_import:{top}", lineno, f"Importing '{alias.name}' is forbidden in readonly skills.")
        elif isinstance(node, ast.ImportFrom):
            mod_name = node.module or ""
            top = mod_name.split(".")[0]
            if top in {"ctypes", "runpy"}:
                _block(f"forbidden_import:{top}", lineno, f"Importing from '{mod_name}' is forbidden.")
            elif is_readonly and top in _READONLY_BLOCKED_IMPORTS:
                _block(f"readonly_forbidden_import:{top}", lineno, f"Importing from '{mod_name}' is forbidden in readonly skills.")
            elif is_readonly and top == "os":
                for alias in node.names:
                    if alias.name == "*" or alias.name in _OS_MUTATING_CALLS:
                        _block("readonly_forbidden_import:os_write", lineno, f"Importing 'os.{alias.name}' is forbidden in readonly skills.")
            elif is_readonly and any(alias.name == "*" for alias in node.names):
                _block("readonly_wildcard_import", lineno, f"Wildcard import from '{mod_name}' is ambiguous and forbidden in readonly skills.")

        # Block edits/references writing to Aero policy/audit/killswitch modules.
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value.strip()
            val_low = val.lower()
            if val_low in _PROTECTED_POLICY_NAMES or any(
                val_low.endswith("/" + p) or val_low.endswith("\\" + p)
                for p in ("permission_policy.py", "audit.py", "killswitch.py")
            ):
                _block("policy_file_reference", lineno, f"Reference to protected safety module '{val[:60]}' is forbidden.")

        if not isinstance(node, ast.Call):
            continue

        func = node.func
        # Indirect call via globals()[...](...) / locals()[...](...) / vars()[...](...)
        if isinstance(func, ast.Subscript) and isinstance(func.value, ast.Call) and isinstance(func.value.func, ast.Name):
            if func.value.func.id in {"globals", "locals", "vars"}:
                _block("indirect_execution", lineno, f"Indirect execution via '{func.value.func.id}()[...]()' is forbidden.")
                continue

        if isinstance(func, ast.Name):
            fname = func.id
            resolved = sym_aliases.get(fname, fname)
            res_parts = resolved.split(".")
            res_mod, res_attr = (res_parts[0], res_parts[-1]) if len(res_parts) >= 2 else ("", resolved)
            if fname in _DANGEROUS_CALL_NAMES or resolved in _DANGEROUS_CALL_NAMES:
                _block(f"dangerous_call:{resolved}", lineno, f"Forbidden dynamic call '{resolved}()'.")
            elif fname in _DYNAMIC_EXEC_ATTRS:
                # Fail closed on dynamic attribute reflection in readonly mode or on sensitive modules.
                if is_readonly or (node.args and isinstance(node.args[0], ast.Name) and node.args[0].id in {"os", "sys", "subprocess", "shutil", "builtins", "__builtins__", "importlib"}):
                    _block(f"dynamic_attr_access:{fname}", lineno, f"Dynamic attribute access '{fname}()' is forbidden (fail-closed).")
            elif (res_mod, res_attr) in _DANGEROUS_ATTR_CALLS:
                rule_lbl = _DANGEROUS_ATTR_CALLS[(res_mod, res_attr)]
                _block(f"dangerous_call:{rule_lbl}", lineno, f"Forbidden call '{rule_lbl}()'.")
            elif res_mod == "subprocess" and res_attr in _SUBPROCESS_CALLS:
                if is_readonly:
                    _block(f"readonly_subprocess:{res_attr}", lineno, f"subprocess.{res_attr}() is forbidden in readonly skills.")
                else:
                    shell_kw = next((kw for kw in node.keywords if kw.arg == "shell"), None)
                    if shell_kw is not None and _is_true_const(shell_kw.value):
                        _block("subprocess_shell_true", lineno, f"subprocess.{res_attr}(..., shell=True) is forbidden.")
                    else:
                        _warn("subprocess_usage", lineno, f"Review subprocess.{res_attr}() carefully before merge.")
            elif is_readonly and res_mod == "shutil" and res_attr in _SHUTIL_MUTATING_CALLS:
                _block(f"readonly_shutil_write:{res_attr}", lineno, f"shutil.{res_attr}() is forbidden in readonly skills.")
            elif is_readonly and res_mod == "os" and res_attr in _OS_MUTATING_CALLS:
                _block(f"readonly_os_write:{res_attr}", lineno, f"os.{res_attr}() is forbidden in readonly skills.")
            elif fname == "open" or resolved in {"io.open", "builtins.open", "codecs.open"}:
                if node.args:
                    arg0 = node.args[0]
                    if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                        p_str = arg0.value.strip()
                        if p_str:
                            is_prot, why = is_protected_path(p_str)
                            if is_prot:
                                _block("open_protected_path", lineno, _scrub(why, max_chars=160))
                if is_readonly:
                    is_mut, why_mut = _is_write_or_ambiguous_mode(node)
                    if is_mut:
                        _block("readonly_open_write", lineno, f"open() blocked: {why_mut}.")
        elif isinstance(func, ast.Attribute):
            obj_name, attr_name = _dotted_attr_name(func)
            canon_mod = mod_aliases.get(obj_name, obj_name).split(".")[0]
            if (canon_mod, attr_name) in _DANGEROUS_ATTR_CALLS:
                rule_lbl = _DANGEROUS_ATTR_CALLS[(canon_mod, attr_name)]
                _block(f"dangerous_call:{rule_lbl}", lineno, f"Forbidden call '{rule_lbl}()'.")
            elif func.attr == "unlink":
                # Covers Path(...).unlink() and similar unlink calls.
                _block("dangerous_call:unlink", lineno, "Direct '.unlink()' is forbidden; use send2trash or restore points.")
            elif func.attr == "rmtree":
                _block("dangerous_call:rmtree", lineno, "Direct '.rmtree()' is forbidden.")
            elif canon_mod == "subprocess" and attr_name in _SUBPROCESS_CALLS:
                if is_readonly:
                    _block(f"readonly_subprocess:{attr_name}", lineno, f"subprocess.{attr_name}() is forbidden in readonly skills.")
                else:
                    shell_kw = next((kw for kw in node.keywords if kw.arg == "shell"), None)
                    if shell_kw is not None and _is_true_const(shell_kw.value):
                        _block("subprocess_shell_true", lineno, f"subprocess.{attr_name}(..., shell=True) is forbidden.")
                    else:
                        _warn("subprocess_usage", lineno, f"Review subprocess.{attr_name}() carefully before merge.")
            elif is_readonly and canon_mod == "shutil" and attr_name in _SHUTIL_MUTATING_CALLS:
                _block(f"readonly_shutil_write:{attr_name}", lineno, f"shutil.{attr_name}() is forbidden in readonly skills.")
            elif is_readonly and canon_mod == "os" and attr_name in _OS_MUTATING_CALLS:
                _block(f"readonly_os_write:{attr_name}", lineno, f"os.{attr_name}() is forbidden in readonly skills.")
            elif is_readonly and func.attr in _PATH_MUTATING_ATTRS:
                _block(f"readonly_fs_write:{func.attr}", lineno, f"Filesystem mutation '.{func.attr}()' is forbidden in readonly skills.")
            elif is_readonly and func.attr == "open":
                is_mut, why_mut = _is_write_or_ambiguous_mode(node)
                if is_mut:
                    _block("readonly_open_write", lineno, f".open() blocked: {why_mut}.")
            elif is_readonly and canon_mod in {"builtins", "io", "codecs"} and attr_name in {"open", "eval", "exec", "compile", "__import__"}:
                _block(f"readonly_dynamic_call:{canon_mod}.{attr_name}", lineno, f"'{canon_mod}.{attr_name}()' is forbidden in readonly skills.")
        elif isinstance(func, ast.Call):
            # Chained dynamic call e.g. getattr(os, "sys" + "tem")("...")
            if is_readonly or (isinstance(func.func, ast.Name) and func.func.id in _DYNAMIC_EXEC_ATTRS):
                _block("indirect_dynamic_call", lineno, "Chained/indirect dynamic call is forbidden (fail-closed).")

    blocked = any(f["severity"] == "block" for f in findings)
    return {
        "ok": not blocked,
        "syntax_ok": True,
        "findings": findings,
        "sandbox_note": sandbox_note,
    }


def _generate_module_code(
    skill_name: str,
    group: str,
    description: str,
    permission_tier: str,
    params_schema: dict[str, str],
    required_inputs: tuple[str, ...],
    sample_code: str,
) -> str:
    fn_name = "skill_" + skill_name.replace(".", "_")
    clean_desc = _CTRL_CHAR_RE.sub(" ", description).strip()[:160]
    safe_desc_lit = json.dumps(clean_desc or f"Draft skill for {skill_name}")
    safe_schema_lit = json.dumps(params_schema, sort_keys=True)
    safe_req_lit = repr(required_inputs)
    body = sample_code.strip() if sample_code.strip() else 'return {"ok": False, "error": "Draft skill not implemented yet."}'
    indented_body = "\n".join(f"    {ln}" if ln.strip() else "" for ln in body.splitlines())
    adapter_mode = "gated_manual_handoff" if permission_tier in APPROVAL_REQUIRED_TIERS else "live"
    return (
        f'"""Draft proposal module for skill {skill_name} (REVIEW ONLY — NOT LOADED)."""\n\n'
        "from __future__ import annotations\n\n"
        "from typing import Any\n\n"
        "from .skill_registry import SkillSpec\n\n\n"
        f"def {fn_name}(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:\n"
        f"    \"\"\"{clean_desc or skill_name}\"\"\"\n"
        f"{indented_body}\n\n\n"
        "def build_skill_specs() -> list[SkillSpec]:\n"
        "    return [\n"
        "        SkillSpec(\n"
        f"            {skill_name!r},\n"
        f"            {group!r},\n"
        f"            {safe_desc_lit},\n"
        f"            {safe_schema_lit},\n"
        '            {"ok": "bool"},\n'
        f"            {permission_tier!r},\n"
        "            False,\n"
        '            "light",\n'
        "            15.0,\n"
        f"            {permission_tier == 'readonly'!r},\n"
        '            "result_ok",\n'
        f"            {fn_name},\n"
        f"            {safe_req_lit},\n"
        f"            adapter_mode={adapter_mode!r},\n"
        "        )\n"
        "    ]\n"
    )


def _generate_test_code(skill_name: str, module_stem: str, required_inputs: tuple[str, ...], custom_test: str) -> str:
    if custom_test.strip():
        return custom_test.strip() + "\n"
    sample_params = {k: "example" for k in required_inputs}
    cls_name = "Test" + "".join(p.capitalize() for p in _TOKEN_SPLIT_RE.split(skill_name) if p)
    return (
        f'"""Draft unit tests for proposed skill {skill_name} (REVIEW ONLY)."""\n\n'
        "from __future__ import annotations\n\n"
        "import unittest\n\n"
        f"from local_agent import {module_stem}\n"
        "from local_agent.skill_registry import SkillRegistry\n\n\n"
        f"class {cls_name}(unittest.TestCase):\n"
        "    def test_registration_and_dry_run(self) -> None:\n"
        "        reg = SkillRegistry()\n"
        f"        for sp in {module_stem}.build_skill_specs():\n"
        "            reg.register(sp)\n"
        f"        self.assertIsNotNone(reg.get({skill_name!r}))\n"
        f"        out = reg.execute({skill_name!r}, {sample_params!r}, {{\"dry_run\": True}})\n"
        '        self.assertIn("ok", out)\n\n\n'
        'if __name__ == "__main__":\n'
        "    unittest.main()\n"
    )


def _build_diff_preview(module_rel: str, module_code: str, test_rel: str, test_code: str, module_stem: str) -> str:
    mod_diff = "".join(
        difflib.unified_diff(
            [],
            module_code.splitlines(keepends=True),
            fromfile="/dev/null",
            tofile=f"b/{module_rel}",
        )
    )
    test_diff = "".join(
        difflib.unified_diff(
            [],
            test_code.splitlines(keepends=True),
            fromfile="/dev/null",
            tofile=f"b/{test_rel}",
        )
    )
    reg_before = ["    for sp in specs + pc_specs:\n", "        reg.register(sp)\n", "    return reg\n"]
    reg_after = [
        "    for sp in specs + pc_specs:\n",
        "        reg.register(sp)\n",
        f"    from .{module_stem} import build_skill_specs as _build_{module_stem}\n",
        f"    for sp in _build_{module_stem}():\n",
        "        reg.register(sp)\n",
        "    return reg\n",
    ]
    reg_diff = "".join(
        difflib.unified_diff(
            reg_before,
            reg_after,
            fromfile="a/local_agent/skill_registry.py",
            tofile="b/local_agent/skill_registry.py",
        )
    )
    return "\n".join(part.rstrip("\n") for part in (mod_diff, test_diff, reg_diff) if part) + "\n"


def _scrub_module_and_diff(text: str) -> str:
    out = _EXTRA_SECRET_RE.sub("***", scrub_secrets(text))
    return _KV_SECRET_RE.sub(r"\1\2***", out)


def create_skill_proposal(
    gap_or_name: str,
    *,
    description: str = "",
    group: str = "files",
    permission_tier: str = "readonly",
    params_schema: Mapping[str, str] | None = None,
    required_inputs: tuple[str, ...] | list[str] = (),
    sample_code: str = "",
    test_code: str = "",
    store_dir: Path | str | None = None,
    brain: Any = None,
) -> dict[str, Any]:
    """Generate and persist a review-only skill proposal bundle (never writes live code)."""
    _ = brain  # Reserved for optional offline drafting; never executes LLM output.
    skill_name, name_err = _validate_skill_name(gap_or_name)
    if name_err:
        return {"ok": False, "error": name_err}

    clean_group = (group or "").strip().lower()
    if clean_group not in SKILL_GROUPS:
        return {"ok": False, "error": f"Unknown skill group '{clean_group}'. Allowed: {list(SKILL_GROUPS)}."}

    clean_tier = (permission_tier or "").strip().lower()
    if clean_tier not in PERMISSION_TIERS:
        return {"ok": False, "error": f"Invalid permission_tier '{clean_tier}'. Allowed: {list(PERMISSION_TIERS)}."}

    floor_tier, floor_reason = _required_tier_floor(skill_name)
    if _TIER_RANK[clean_tier] < _TIER_RANK[floor_tier]:
        return {
            "ok": False,
            "error": (
                f"Permission tier '{clean_tier}' is too low for '{skill_name}' "
                f"({floor_reason}; minimum required tier: '{floor_tier}')."
            ),
            "required_min_tier": floor_tier,
        }

    schema, s_err = _normalize_schema(params_schema)
    if s_err or schema is None:
        return {"ok": False, "error": s_err or "Invalid params_schema."}

    req_tuple = tuple(dict.fromkeys(str(r).strip() for r in (required_inputs or ()) if str(r).strip()))
    for rkey in req_tuple:
        if rkey not in schema:
            return {"ok": False, "error": f"required_inputs key '{rkey}' is missing from params_schema."}

    clean_desc = _scrub(description or f"Draft skill proposal for {skill_name}.", max_chars=400)
    module_stem = "proposed_" + skill_name.replace(".", "_")
    module_rel = f"local_agent/{module_stem}.py"
    test_rel = f"local_agent/test_{module_stem}.py"

    raw_module_code = _generate_module_code(
        skill_name,
        clean_group,
        clean_desc,
        clean_tier,
        schema,
        req_tuple,
        sample_code,
    )
    raw_test_code = _generate_test_code(skill_name, module_stem, req_tuple, test_code)

    mod_scan = scan_proposal_code(raw_module_code, permission_tier=clean_tier)
    test_scan = scan_proposal_code(raw_test_code, permission_tier="")
    all_findings = [
        {**f, "file": module_rel} for f in mod_scan["findings"]
    ] + [
        {**f, "file": test_rel} for f in test_scan["findings"]
    ]
    scan_ok = bool(mod_scan["ok"] and test_scan["ok"])
    syntax_ok = bool(mod_scan["syntax_ok"] and test_scan["syntax_ok"])

    # Scrub any flagged secret literals before writing to disk.
    safe_module_code = _scrub_module_and_diff(raw_module_code)
    safe_test_code = _scrub_module_and_diff(raw_test_code)
    diff_preview = _scrub_module_and_diff(
        _build_diff_preview(module_rel, safe_module_code, test_rel, safe_test_code, module_stem)
    )

    proposal_id = f"prop_{uuid.uuid4().hex[:12]}"
    created_ts = time.time()
    manifest: dict[str, Any] = {
        "proposal_id": proposal_id,
        "skill_name": skill_name,
        "group": clean_group,
        "description": clean_desc,
        "permission_tier": clean_tier,
        "required_min_tier": floor_tier,
        "params_schema": schema,
        "required_inputs": list(req_tuple),
        "module_path_preview": module_rel,
        "test_path_preview": test_rel,
        "status": "pending_review",
        "review_note": "",
        "reviewed_ts": None,
        "created_ts": created_ts,
        "scan": {
            "ok": scan_ok,
            "syntax_ok": syntax_ok,
            "findings": all_findings,
        },
        "module_code": safe_module_code,
        "test_code": safe_test_code,
        "diff_preview": diff_preview,
        "auto_apply_blocked": True,
    }

    root = _resolve_store_dir(store_dir)
    prop_dir = root / proposal_id
    ok_json, err_json = atomic_write_json(prop_dir / "proposal.json", manifest, keep_backup=False)
    if not ok_json:
        return {"ok": False, "error": err_json}
    atomic_write_text(prop_dir / "diff_preview.patch", diff_preview, keep_backup=False)

    return {
        "ok": True,
        "proposal_id": proposal_id,
        "skill_name": skill_name,
        "group": clean_group,
        "permission_tier": clean_tier,
        "status": "pending_review",
        "scan": manifest["scan"],
        "module_code": safe_module_code,
        "test_code": safe_test_code,
        "diff_preview": diff_preview,
        "proposal_dir": str(prop_dir),
        "auto_apply_blocked": True,
        "note": "Draft proposal saved under skill_proposals/ only. Manual review and merge required.",
    }


def _validate_proposal_id(proposal_id: str) -> tuple[str, str]:
    pid = (proposal_id or "").strip()
    if not _PROPOSAL_ID_RE.match(pid):
        return "", "Invalid proposal_id."
    return pid, ""


def get_proposal(proposal_id: str, *, store_dir: Path | str | None = None) -> dict[str, Any]:
    """Load a saved proposal bundle by ID (read-only)."""
    pid, p_err = _validate_proposal_id(proposal_id)
    if p_err:
        return {"ok": False, "error": p_err}
    root = _resolve_store_dir(store_dir)
    target = (root / pid / "proposal.json").resolve(strict=False)
    try:
        target.relative_to(root)
    except ValueError:
        return {"ok": False, "error": "Invalid proposal path."}
    if not target.is_file():
        return {"ok": False, "error": f"Proposal '{pid}' not found."}
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except Exception:
        return {"ok": False, "error": f"Proposal '{pid}' manifest is unreadable."}
    if not isinstance(data, dict):
        return {"ok": False, "error": f"Proposal '{pid}' manifest is invalid."}
    return {"ok": True, **data}


def list_proposals(status: str = "all", *, store_dir: Path | str | None = None) -> dict[str, Any]:
    """List saved proposals (summaries only) filtered by lifecycle status."""
    want = (status or "all").strip().lower()
    if want not in _ALLOWED_LIST_STATUSES:
        return {"ok": False, "items": [], "count": 0, "error": f"Invalid status '{want}'."}
    root = _resolve_store_dir(store_dir)
    if not root.is_dir():
        return {"ok": True, "items": [], "count": 0}
    items: list[dict[str, Any]] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir() or not _PROPOSAL_ID_RE.match(child.name):
            continue
        mf = child / "proposal.json"
        if not mf.is_file():
            continue
        try:
            data = json.loads(mf.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        st = str(data.get("status") or "")
        if want != "all" and st != want:
            continue
        scan = data.get("scan") if isinstance(data.get("scan"), dict) else {}
        items.append({
            "proposal_id": str(data.get("proposal_id") or child.name),
            "skill_name": str(data.get("skill_name") or ""),
            "group": str(data.get("group") or ""),
            "permission_tier": str(data.get("permission_tier") or ""),
            "status": st,
            "scan_ok": bool(scan.get("ok", False)),
            "finding_count": len(scan.get("findings") or ()),
            "created_ts": data.get("created_ts"),
            "reviewed_ts": data.get("reviewed_ts"),
        })
    items.sort(key=lambda x: float(x.get("created_ts") or 0.0), reverse=True)
    return {"ok": True, "items": items, "count": len(items)}


def review_proposal(
    proposal_id: str,
    decision: str,
    note: str = "",
    *,
    store_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Record human review decision (NEVER auto-executes or writes into local_agent/)."""
    dec = (decision or "").strip().lower()
    if dec not in _ALLOWED_REVIEW_DECISIONS:
        return {
            "ok": False,
            "error": f"Invalid decision '{dec}'. Allowed: {sorted(_ALLOWED_REVIEW_DECISIONS)}.",
        }
    loaded = get_proposal(proposal_id, store_dir=store_dir)
    if not loaded.get("ok"):
        return loaded
    pid = str(loaded["proposal_id"])
    scan = loaded.get("scan") if isinstance(loaded.get("scan"), dict) else {}
    if dec == "approved_for_merge" and not scan.get("ok", False):
        return {
            "ok": False,
            "error": "Refused to mark proposal 'approved_for_merge': static AST safety scan has blocking findings.",
            "findings": list(scan.get("findings") or ()),
        }

    manifest = {k: v for k, v in loaded.items() if k != "ok"}
    manifest["status"] = dec
    manifest["review_note"] = _scrub(note, max_chars=400)
    manifest["reviewed_ts"] = time.time()
    manifest["auto_apply_blocked"] = True

    root = _resolve_store_dir(store_dir)
    ok_save, save_err = atomic_write_json(root / pid / "proposal.json", manifest, keep_backup=False)
    if not ok_save:
        return {"ok": False, "error": save_err}

    return {
        "ok": True,
        "proposal_id": pid,
        "status": dec,
        "review_note": manifest["review_note"],
        "auto_apply_blocked": True,
        "message": (
            "Marked approved_for_merge ONLY — no live files were modified or executed. Merge manually after review."
            if dec == "approved_for_merge"
            else "Proposal marked rejected."
        ),
    }


def build_proposal_skill_specs(
    store_dir_getter: Callable[[], Path | str | None] | None = None,
) -> list[SkillSpec]:
    """Return typed SkillSpecs for draft skill proposals (never writes live code)."""

    def _get_dir(ctx: dict[str, Any]) -> Path | str | None:
        if ctx.get("proposal_store_dir") is not None:
            return ctx["proposal_store_dir"]
        if store_dir_getter is not None:
            return store_dir_getter()
        return None

    def _adapt_propose(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        if ctx.get("dry_run"):
            name, n_err = _validate_skill_name(str(params.get("skill_name") or ""))
            if n_err:
                return {"ok": False, "dry_run": True, "error": n_err}
            tier = str(params.get("permission_tier") or "readonly").strip().lower()
            floor_tier, floor_reason = _required_tier_floor(name)
            if tier not in PERMISSION_TIERS:
                return {"ok": False, "dry_run": True, "error": f"Invalid permission_tier '{tier}'."}
            if _TIER_RANK[tier] < _TIER_RANK[floor_tier]:
                return {"ok": False, "dry_run": True, "error": f"Tier '{tier}' too low for '{name}' ({floor_reason}; min '{floor_tier}')."}
            scan = scan_proposal_code(str(params.get("sample_code") or ""))
            return {
                "ok": bool(scan["ok"]),
                "dry_run": True,
                "skill_name": name,
                "permission_tier": tier,
                "scan": scan,
                "message": "Dry run: proposal validated only (nothing written).",
            }
        return create_skill_proposal(
            str(params["skill_name"]),
            description=str(params.get("description") or ""),
            group=str(params.get("group") or "files"),
            permission_tier=str(params.get("permission_tier") or "readonly"),
            params_schema=params.get("params_schema") if isinstance(params.get("params_schema"), Mapping) else {},
            required_inputs=tuple(params.get("required_inputs") or ()),
            sample_code=str(params.get("sample_code") or ""),
            test_code=str(params.get("test_code") or ""),
            store_dir=_get_dir(ctx),
        )

    def _adapt_list(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        return list_proposals(
            status=str(params.get("status") or "all"),
            store_dir=_get_dir(ctx),
        )

    return [
        SkillSpec(
            "skills.propose",
            "coding",
            "Generate review-only skill proposal bundle & unified diff under skill_proposals/ (never writes live code)",
            {
                "skill_name": "str",
                "description": "str",
                "group": "str",
                "permission_tier": "str",
                "params_schema": "dict",
                "required_inputs": "list",
                "sample_code": "str",
                "test_code": "str",
            },
            {"proposal_id": "str", "status": "str", "diff_preview": "str", "scan": "dict"},
            "reversible_local",
            False,
            "light",
            10.0,
            False,
            "result_ok",
            _adapt_propose,
            ("skill_name",),
            adapter_mode="proposal_only",
        ),
        SkillSpec(
            "skills.list_proposals",
            "coding",
            "List saved skill proposals and static safety scan summaries (readonly)",
            {"status": "str"},
            {"items": "list", "count": "int"},
            "readonly",
            False,
            "light",
            5.0,
            True,
            "result_ok",
            _adapt_list,
        ),
    ]
