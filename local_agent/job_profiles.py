"""Configurable, editable job-search profiles (Profiles A-D) for Aero Career Automation.

Zero personal PII is hardcoded here — all candidate facts live strictly inside
the user's local gitignored `~/.aero/candidate_profile.json`, and job-search
profiles can be customized at `~/.aero/job_profiles.json`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .atomic_config import atomic_write_json
from .brain import DEFAULT_HOME_DIR

DEFAULT_JOB_PROFILES_PATH = DEFAULT_HOME_DIR / "job_profiles.json"

DEFAULT_JOB_PROFILES: dict[str, dict[str, Any]] = {
    "data_analytics": {
        "label": "Profile A: Data Analytics",
        "roles": [
            "Data Analyst",
            "MIS Analyst",
            "Power BI Analyst",
            "SQL Analyst",
            "Junior Business Analyst",
        ],
        "core_skills": ["excel", "sql", "power bi", "data analysis", "dashboard", "reporting", "python"],
        "requires_resume_verification": False,
    },
    "solar_autocad": {
        "label": "Profile B: Solar and AutoCAD",
        "roles": [
            "Solar Design Engineer",
            "Solar PV Designer",
            "AutoCAD 2D Designer",
            "CAD Designer",
            "Electrical Design Assistant",
        ],
        "core_skills": ["solar", "solar pv", "autocad", "cad", "pvsyst", "single line diagram", "electrical design"],
        "requires_resume_verification": True,
    },
    "electronics_embedded": {
        "label": "Profile C: Electronics and Embedded",
        "roles": [
            "Embedded Systems Engineer",
            "IoT Engineer",
            "Electronics Engineer",
            "Junior Firmware Engineer",
        ],
        "core_skills": ["embedded", "iot", "ece", "electronics", "firmware", "microcontroller", "arduino", "esp32", "pcb"],
        "requires_resume_verification": False,
    },
    "ai_software": {
        "label": "Profile D: AI and Software",
        "roles": [
            "Junior AI Engineer",
            "Python Developer",
            "Junior Software Engineer",
            "AI Automation Engineer",
        ],
        "core_skills": ["python", "ai", "automation", "sql", "api", "git", "javascript", "react"],
        "requires_resume_verification": False,
    },
}


def _clone_defaults() -> dict[str, dict[str, Any]]:
    return {
        k: {
            "label": str(v["label"]),
            "roles": list(v["roles"]),
            "core_skills": list(v["core_skills"]),
            "requires_resume_verification": bool(v.get("requires_resume_verification", False)),
        }
        for k, v in DEFAULT_JOB_PROFILES.items()
    }


def load_job_profiles(path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load editable job-search profiles from JSON merged over neutral Profiles A-D."""
    p = Path(path) if path is not None else DEFAULT_JOB_PROFILES_PATH
    out = _clone_defaults()
    if not p.is_file():
        return out
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return out
    if not isinstance(raw, dict):
        return out
    for pid, spec in raw.items():
        if not isinstance(spec, dict):
            continue
        key = re.sub(r"[^a-z0-9_]+", "_", str(pid).strip().lower()).strip("_")
        if not key:
            continue
        roles = [str(r).strip() for r in (spec.get("roles") or []) if str(r).strip()][:20]
        skills = [str(s).strip().lower() for s in (spec.get("core_skills") or []) if str(s).strip()][:30]
        out[key] = {
            "label": str(spec.get("label") or key.replace("_", " ").title()).strip()[:80],
            "roles": roles,
            "core_skills": skills,
            "requires_resume_verification": bool(spec.get("requires_resume_verification", False)),
        }
    return out


def save_job_profile(
    profile_id: str,
    *,
    label: str = "",
    roles: list[str] | tuple[str, ...] = (),
    core_skills: list[str] | tuple[str, ...] = (),
    requires_resume_verification: bool = False,
    path: Path | None = None,
) -> dict[str, Any]:
    """Create or update a configurable job-search profile atomically."""
    key = re.sub(r"[^a-z0-9_]+", "_", str(profile_id or "").strip().lower()).strip("_")
    if not key:
        return {"ok": False, "error": "profile_id is required."}
    clean_roles = [" ".join(str(r).split()).strip() for r in roles if str(r).strip()][:20]
    if not clean_roles:
        return {"ok": False, "error": "At least one role title is required."}
    clean_skills = [" ".join(str(s).lower().split()).strip() for s in core_skills if str(s).strip()][:30]
    p = Path(path) if path is not None else DEFAULT_JOB_PROFILES_PATH
    data = load_job_profiles(p)
    data[key] = {
        "label": (label or key.replace("_", " ").title()).strip()[:80],
        "roles": clean_roles,
        "core_skills": clean_skills,
        "requires_resume_verification": bool(requires_resume_verification),
    }
    ok, msg = atomic_write_json(p, data)
    if not ok:
        return {"ok": False, "error": msg}
    return {"ok": True, "profile_id": key, "profile": data[key], "path": str(p)}


def delete_job_profile(profile_id: str, *, path: Path | None = None) -> dict[str, Any]:
    """Remove a custom job-search profile from JSON (built-in defaults remain available)."""
    p = Path(path) if path is not None else DEFAULT_JOB_PROFILES_PATH
    key = re.sub(r"[^a-z0-9_]+", "_", str(profile_id or "").strip().lower()).strip("_")
    if not p.is_file():
        return {"ok": False, "error": f"No custom profile file found at {p}."}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"ok": False, "error": f"Could not read profiles JSON: {exc}"}
    if not isinstance(raw, dict) or key not in raw:
        return {"ok": False, "error": f"Custom profile '{key}' not found."}
    raw.pop(key, None)
    ok, msg = atomic_write_json(p, raw)
    return {"ok": ok, "deleted": key if ok else "", "error": "" if ok else msg}


def match_job_profile(
    text: str,
    *,
    profiles: dict[str, dict[str, Any]] | None = None,
) -> tuple[str, dict[str, Any]] | None:
    """Match a role title or query string against configured Profiles A-D."""
    profs = profiles if profiles is not None else load_job_profiles()
    low = " ".join((text or "").lower().split())
    if not low:
        return None
    best: tuple[int, str, dict[str, Any]] | None = None
    for pid, spec in profs.items():
        score = 0
        for r in spec.get("roles") or []:
            rl = str(r).lower()
            if rl and rl in low:
                score += 10
            else:
                toks = [t for t in rl.split() if len(t) >= 3]
                score += sum(2 for t in toks if t in low)
        for sk in spec.get("core_skills") or []:
            if sk and sk in low:
                score += 3
        if score > 0 and (best is None or score > best[0]):
            best = (score, pid, spec)
    return (best[1], best[2]) if best else None
