"""Single source of truth for the Aero release version."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version as _pkg_version

_FALLBACK_VERSION = "1.0.0"


def _resolve_version() -> str:
    try:
        ver = (_pkg_version("aero-local-agent") or "").strip()
        return ver or _FALLBACK_VERSION
    except PackageNotFoundError:
        return _FALLBACK_VERSION
    except Exception:
        return _FALLBACK_VERSION


AERO_VERSION: str = _resolve_version()
