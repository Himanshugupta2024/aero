"""Reusable application-aware adapters & evidence verifiers for Aero 3.0 (Phase 10).

Supported apps:
- Chrome / Edge (BrowserAdapter — preserves browser identity, never switches unexpectedly)
- Spotify (SpotifyAdapter — playlist/song matching, ambiguity detection, playback verification)
- Antigravity IDE (AntigravityAdapter — reuses ide_inspector fingerprint & hard draft-approval gate)
- VS Code (VSCodeAdapter)
- Notepad (NotepadAdapter — distinguishes unsaved '*' FILE_OPENED vs FILE_SAVED)
- File Explorer (FileExplorerAdapter)
- Microsoft Office (OfficeAdapter — Word / Excel / PowerPoint)
- GenericAdapter fallback (honest read-only observation + guidance)
"""

from __future__ import annotations

import difflib
import os
import re
from dataclasses import dataclass, field
from typing import Any

from .screen_context_resolver import OutcomeStatus, ScreenContextSnapshot
from .verification_engine import verify_step_output

_NOISE_SPOTIFY_CONTROLS = frozenset({
    "home", "search", "your library", "create playlist", "play", "pause",
    "next", "previous", "shuffle", "repeat", "queue", "mute", "minimize",
    "maximize", "close", "back", "forward", "settings", "profile",
})


@dataclass(frozen=True, slots=True)
class TargetResolution:
    """Result of resolving a user query against an app's current screen snapshot."""

    status: str  # "matched" | "ambiguous" | "not_visible" | "unsupported" | "blocked_sensitive" | "paused_pressure"
    app_id: str
    query: str
    target: dict[str, Any] | None = None
    candidates: tuple[dict[str, Any], ...] = ()
    strategy: str = ""  # "uia" | "ocr" | "in_app_search" | "cdp" | "generic"
    reason: str = ""


@dataclass(frozen=True, slots=True)
class AdapterState:
    """Structured state observed from one application window."""

    app_id: str
    hwnd: int
    window_title: str
    capabilities: tuple[str, ...]
    data: dict[str, Any] = field(default_factory=dict)


def _norm_label(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9\u0900-\u097f]+", " ", (text or "").lower()).split())


def _match_controls_fuzzy(
    query: str,
    controls: tuple[dict[str, Any], ...],
    labels: tuple[str, ...],
    ocr_text: str,
    *,
    ignore_set: frozenset[str] = frozenset(),
    min_score: float = 0.62,
) -> tuple[list[dict[str, Any]], str]:
    """Match query against structured UIA controls first, then plain labels, then OCR lines."""
    q_norm = _norm_label(query)
    if not q_norm:
        return [], "none"
    q_words = set(q_norm.split())
    scored: list[tuple[float, dict[str, Any]]] = []
    seen: set[str] = set()

    def _score_text(cand_raw: str) -> float:
        cn = _norm_label(cand_raw)
        if not cn or cn in ignore_set:
            return 0.0
        if cn == q_norm:
            return 1.0
        if q_norm in cn:
            return 0.88 + min(0.08, len(q_norm) / max(1, len(cn)) * 0.08)
        c_words = set(cn.split())
        if q_words and q_words.issubset(c_words):
            return 0.84
        seq = difflib.SequenceMatcher(None, q_norm, cn).ratio()
        overlap = (len(q_words & c_words) / max(1, len(q_words))) if q_words else 0.0
        return max(seq, overlap * 0.86)

    source = "uia"
    for ctrl in controls:
        lbl = str(ctrl.get("label") or ctrl.get("name") or "").strip()
        if not lbl:
            continue
        key = _norm_label(lbl)
        if not key or key in seen:
            continue
        sc = _score_text(lbl)
        if sc >= min_score:
            seen.add(key)
            scored.append((round(sc, 3), {**ctrl, "label": lbl, "score": round(sc, 3), "source": "uia"}))

    if not scored:
        for raw_lbl in labels:
            clean = re.sub(r"\s*\([^)]+\)\s*$", "", str(raw_lbl or "")).strip()
            key = _norm_label(clean)
            if not key or key in seen:
                continue
            sc = _score_text(clean)
            if sc >= min_score:
                seen.add(key)
                scored.append((round(sc, 3), {"label": clean, "score": round(sc, 3), "source": "uia_label"}))

    if not scored and ocr_text:
        source = "ocr"
        for line in ocr_text.splitlines():
            clean = line.strip()
            if not clean or len(clean) > 80:
                continue
            key = _norm_label(clean)
            if not key or key in seen:
                continue
            sc = _score_text(clean)
            if sc >= min_score:
                seen.add(key)
                scored.append((round(sc, 3), {"label": clean, "score": round(sc, 3), "source": "ocr"}))

    scored.sort(key=lambda pair: (-pair[0], pair[1]["label"].lower()))
    return [item for _sc, item in scored[:8]], source


class BaseAppAdapter:
    app_id: str = "generic"
    capabilities: tuple[str, ...] = ("observe", "read_text")

    def observe(self, snapshot: ScreenContextSnapshot) -> AdapterState:
        return AdapterState(
            app_id=self.app_id,
            hwnd=snapshot.hwnd,
            window_title=snapshot.window_title,
            capabilities=self.capabilities,
            data={"capture_state": snapshot.capture_state, "sensitive": snapshot.sensitive},
        )

    def resolve_target(self, query: str, snapshot: ScreenContextSnapshot) -> TargetResolution:
        if snapshot.sensitive:
            return TargetResolution("blocked_sensitive", self.app_id, query, reason="Sensitive window blocked.")
        if snapshot.capture_state == "paused_pressure":
            return TargetResolution("paused_pressure", self.app_id, query, reason="Resource pressure critical; perception paused.")
        hits, src = _match_controls_fuzzy(query, snapshot.visible_controls, snapshot.visible_labels, snapshot.ocr_text)
        if not hits:
            return TargetResolution("not_visible", self.app_id, query, strategy=src, reason=f"'{query}' not visible in {self.app_id}.")
        if len(hits) >= 2 and (hits[0]["score"] - hits[1]["score"]) <= 0.12 and hits[0]["score"] < 1.0:
            return TargetResolution(
                "ambiguous",
                self.app_id,
                query,
                candidates=tuple(hits[:4]),
                strategy=src,
                reason=f"Multiple matching items found for '{query}' in {self.app_id}.",
            )
        return TargetResolution("matched", self.app_id, query, target=hits[0], candidates=tuple(hits[:4]), strategy=src)

    def verify_outcome(
        self,
        expected: str,
        action_output: dict[str, Any],
        before_snap: ScreenContextSnapshot | None = None,
        after_snap: ScreenContextSnapshot | None = None,
    ) -> tuple[bool, OutcomeStatus, str, dict[str, Any]]:
        verifier = (expected or "result_ok").strip().lower()
        ok, msg, ev = verify_step_output(verifier, action_output, {})
        raw_status = str(ev.get("outcome_status") or "").upper()
        if raw_status in OutcomeStatus.__members__:
            return ok, OutcomeStatus(raw_status), msg, ev
        return ok, (OutcomeStatus.ACTION_VERIFIED if ok else OutcomeStatus.FAILED), msg, ev


class BrowserAdapter(BaseAppAdapter):
    """Shared adapter for Chrome and Edge (preserves browser identity; never switches browser)."""

    capabilities: tuple[str, ...] = ("observe", "active_tab", "current_url", "page_title", "search_results", "navigate")

    def observe(self, snapshot: ScreenContextSnapshot) -> AdapterState:
        title = snapshot.window_title or ""
        tab_title = re.sub(r"\s*[-—]\s*(?:Google Chrome|Microsoft\s+Edge).*$", "", title, flags=re.I).strip()
        extra = dict(snapshot.capture_target or {})
        url = str(extra.get("url") or "")
        results = list(extra.get("results") or [])
        return AdapterState(
            app_id=self.app_id,
            hwnd=snapshot.hwnd,
            window_title=title,
            capabilities=self.capabilities,
            data={
                "active_tab": tab_title,
                "current_url": url,
                "page_title": tab_title,
                "results_count": len(results),
                "results": results[:10],
            },
        )

    def verify_outcome(
        self,
        expected: str,
        action_output: dict[str, Any],
        before_snap: ScreenContextSnapshot | None = None,
        after_snap: ScreenContextSnapshot | None = None,
    ) -> tuple[bool, OutcomeStatus, str, dict[str, Any]]:
        exp_browser = str(action_output.get("expected_browser") or "").strip().lower()
        actual_browser = after_snap.app_identity if after_snap is not None else str(action_output.get("actual_browser") or "").strip().lower()
        if exp_browser and actual_browser and exp_browser != actual_browser:
            return (
                False,
                OutcomeStatus.FAILED,
                f"Browser mismatch: expected '{exp_browser}', observed '{actual_browser}'.",
                {"expected_browser": exp_browser, "actual_browser": actual_browser},
            )
        if expected == "navigation":
            ok, msg, ev = verify_step_output("page_loaded", action_output, {})
            if not ok and after_snap is not None and before_snap is not None and after_snap.window_title and after_snap.window_title != before_snap.window_title:
                return True, OutcomeStatus.PAGE_LOADED, f"Verified tab/page navigated to '{after_snap.window_title[:80]}'.", {"page_title": after_snap.window_title[:120]}
            if not ok and action_output.get("ok") is not False and after_snap is not None and before_snap is not None and after_snap.window_title == before_snap.window_title:
                return False, OutcomeStatus.URL_OPENED, "URL opened, but page navigation has not changed the active tab title.", {"page_title": after_snap.window_title[:120]}
            status = OutcomeStatus(ev.get("outcome_status")) if str(ev.get("outcome_status") or "") in OutcomeStatus.__members__ else (OutcomeStatus.PAGE_LOADED if ok else OutcomeStatus.URL_OPENED)
            return ok, status, msg, ev
        if expected == "search_results":
            ok, msg, ev = verify_step_output("search_results_visible", action_output, {})
            st = OutcomeStatus(ev["outcome_status"]) if str(ev.get("outcome_status") or "") in OutcomeStatus.__members__ else (OutcomeStatus.SEARCH_RESULTS_VISIBLE if ok else OutcomeStatus.URL_OPENED)
            return ok, st, msg, ev
        return super().verify_outcome(expected, action_output, before_snap, after_snap)


class ChromeAdapter(BrowserAdapter):
    app_id: str = "chrome"


class EdgeAdapter(BrowserAdapter):
    app_id: str = "edge"


class SpotifyAdapter(BaseAppAdapter):
    """Spotify Desktop adapter: playlist/song identity, ambiguity checks, and verified playback."""

    app_id: str = "spotify"
    capabilities: tuple[str, ...] = ("observe", "select_playlist", "search_in_app", "play_pause_state", "track_metadata", "verify_playback")

    def observe(self, snapshot: ScreenContextSnapshot) -> AdapterState:
        labels_low = " ".join(snapshot.visible_labels).lower()
        ocr_low = (snapshot.ocr_text or "").lower()
        pause_visible = bool(
            any(re.search(r"\bpause\b", str(c.get("label") or ""), re.I) for c in snapshot.visible_controls)
            or re.search(r"\bpause\b", labels_low)
        )
        title = snapshot.window_title or ""
        is_playing_title = bool(" - " in title and title.lower() not in {"spotify", "spotify free", "spotify premium"})
        playback_state = "playing" if (pause_visible or is_playing_title) else ("paused" if ("play" in labels_low or "spotify" in title.lower()) else "unknown")
        track = title if is_playing_title else ""
        return AdapterState(
            app_id=self.app_id,
            hwnd=snapshot.hwnd,
            window_title=title,
            capabilities=self.capabilities,
            data={
                "playback_state": playback_state,
                "pause_button_visible": pause_visible,
                "track": track,
                "search_view": ("search" in ocr_low or "search" in labels_low),
            },
        )

    def resolve_target(self, query: str, snapshot: ScreenContextSnapshot) -> TargetResolution:
        if snapshot.sensitive:
            return TargetResolution("blocked_sensitive", self.app_id, query, reason="Sensitive window blocked.")
        if snapshot.capture_state == "paused_pressure":
            return TargetResolution("paused_pressure", self.app_id, query, reason="Resource pressure critical; perception paused.")
        clean_q = re.sub(r"^(?:the\s+|my\s+)?(?:playlist\s+)?", "", (query or "").strip(), flags=re.I)
        clean_q = re.sub(r"\s+playlist$", "", clean_q, flags=re.I).strip()
        hits, src = _match_controls_fuzzy(
            clean_q or query,
            snapshot.visible_controls,
            snapshot.visible_labels,
            snapshot.ocr_text,
            ignore_set=_NOISE_SPOTIFY_CONTROLS,
            min_score=0.60,
        )
        if not hits:
            return TargetResolution(
                "not_visible",
                self.app_id,
                clean_q or query,
                strategy="in_app_search",
                reason=f"'{clean_q or query}' is not visible on the current Spotify screen; use Spotify in-app search (do not switch to YouTube).",
            )
        # Flag ambiguity whenever two or more distinct items closely match the requested playlist/song name.
        if len(hits) >= 2 and (hits[0]["score"] - hits[1]["score"]) <= 0.15:
            # Exact single match wins ONLY if the runner-up is NOT also an exact match.
            if not (hits[0]["score"] == 1.0 and hits[1]["score"] < 0.85):
                return TargetResolution(
                    "ambiguous",
                    self.app_id,
                    clean_q or query,
                    candidates=tuple(hits[:4]),
                    strategy=src,
                    reason=f"Multiple Spotify items match '{clean_q or query}'. Ask which one to play.",
                )
        return TargetResolution("matched", self.app_id, clean_q or query, target=hits[0], candidates=tuple(hits[:4]), strategy=src)

    def verify_outcome(
        self,
        expected: str,
        action_output: dict[str, Any],
        before_snap: ScreenContextSnapshot | None = None,
        after_snap: ScreenContextSnapshot | None = None,
    ) -> tuple[bool, OutcomeStatus, str, dict[str, Any]]:
        if expected == "playback_started":
            merged = dict(action_output or {})
            if after_snap is not None and not merged.get("media_playing") and not merged.get("pause_button_visible"):
                post = self.observe(after_snap).data
                if post.get("playback_state") == "playing":
                    merged["playback_state"] = "playing"
                    merged["pause_button_visible"] = bool(post.get("pause_button_visible"))
                    if post.get("track") and not merged.get("track"):
                        merged["track"] = post["track"]
            ok, msg, ev = verify_step_output("playback_started", merged, {})
            raw_st = str(ev.get("outcome_status") or "UNKNOWN")
            st = OutcomeStatus(raw_st) if raw_st in OutcomeStatus.__members__ else OutcomeStatus.UNKNOWN
            return ok, st, msg, ev
        return super().verify_outcome(expected, action_output, before_snap, after_snap)


class AntigravityAdapter(BaseAppAdapter):
    """Antigravity IDE adapter: fingerprint-pinned reads & mandatory exact-draft approval before send."""

    app_id: str = "antigravity"
    capabilities: tuple[str, ...] = ("observe", "read_latest_response", "conversation_fingerprint", "draft_composer", "approval_gated_send")

    def observe(self, snapshot: ScreenContextSnapshot) -> AdapterState:
        meta = dict(snapshot.capture_target or {})
        return AdapterState(
            app_id=self.app_id,
            hwnd=snapshot.hwnd,
            window_title=snapshot.window_title,
            capabilities=self.capabilities,
            data={
                "chat_panel_verified": bool(meta.get("chat_panel_verified") or any("ask anything" in lbl.lower() for lbl in snapshot.visible_labels)),
                "conversation_fingerprint": str(meta.get("conversation_fingerprint") or ""),
                "draft_composer_present": any(tok in " ".join(snapshot.visible_labels).lower() for tok in ("ask anything", "message", "composer")),
            },
        )

    @staticmethod
    def verify_send_preconditions(
        *,
        expected_fingerprint: str,
        live_fingerprint: str,
        draft_approved: bool,
        approved_draft_hash: str = "",
        actual_draft_hash: str = "",
    ) -> tuple[bool, OutcomeStatus, str]:
        """Fail-closed send gate: blocks wrong chat OR unapproved/modified drafts."""
        if not draft_approved:
            return False, OutcomeStatus.BLOCKED, "Blocked IDE send: explicit approval of the exact draft is required."
        if approved_draft_hash and actual_draft_hash and approved_draft_hash != actual_draft_hash:
            return False, OutcomeStatus.BLOCKED, "Blocked IDE send: draft text changed after approval."
        if not expected_fingerprint or not live_fingerprint:
            return False, OutcomeStatus.BLOCKED, "Blocked IDE send: missing conversation fingerprint evidence."
        if expected_fingerprint != live_fingerprint:
            return False, OutcomeStatus.BLOCKED, "Blocked IDE send: active conversation fingerprint changed (wrong chat)."
        return True, OutcomeStatus.ACTION_VERIFIED, "Conversation fingerprint and exact draft approval verified."


class VSCodeAdapter(BaseAppAdapter):
    app_id: str = "vscode"
    capabilities: tuple[str, ...] = ("observe", "active_file", "read_text")

    def observe(self, snapshot: ScreenContextSnapshot) -> AdapterState:
        title = snapshot.window_title or ""
        parts = [p.strip() for p in re.split(r"\s+[-—]\s+", title) if p.strip()]
        active_file = parts[0] if parts else ""
        return AdapterState(
            app_id=self.app_id,
            hwnd=snapshot.hwnd,
            window_title=title,
            capabilities=self.capabilities,
            data={"active_file": active_file},
        )


class NotepadAdapter(BaseAppAdapter):
    app_id: str = "notepad"
    capabilities: tuple[str, ...] = ("observe", "document_title", "unsaved_state")

    def observe(self, snapshot: ScreenContextSnapshot) -> AdapterState:
        title = snapshot.window_title or ""
        unsaved = title.lstrip().startswith("*")
        doc_name = re.sub(r"^\*?\s*|\s*-\s*Notepad$", "", title, flags=re.I).strip()
        return AdapterState(
            app_id=self.app_id,
            hwnd=snapshot.hwnd,
            window_title=title,
            capabilities=self.capabilities,
            data={"document_name": doc_name, "unsaved": unsaved},
        )

    def verify_outcome(
        self,
        expected: str,
        action_output: dict[str, Any],
        before_snap: ScreenContextSnapshot | None = None,
        after_snap: ScreenContextSnapshot | None = None,
    ) -> tuple[bool, OutcomeStatus, str, dict[str, Any]]:
        if expected == "file_saved":
            if after_snap is not None and after_snap.window_title.lstrip().startswith("*"):
                return False, OutcomeStatus.FILE_OPENED, "Document is still unsaved ('*' indicator visible).", {"unsaved": True}
            if action_output.get("saved") is True or (action_output.get("path") and action_output.get("bytes", 0) > 0):
                return True, OutcomeStatus.FILE_SAVED, "Verified document saved.", {"path": str(action_output.get("path") or "")}
            return False, OutcomeStatus.UNKNOWN, "Document opened, but save completion was not verified.", {"unsaved": None}
        return super().verify_outcome(expected, action_output, before_snap, after_snap)


class FileExplorerAdapter(BaseAppAdapter):
    app_id: str = "explorer"
    capabilities: tuple[str, ...] = ("observe", "current_folder", "selected_item", "verify_file_transfer")

    def observe(self, snapshot: ScreenContextSnapshot) -> AdapterState:
        title = snapshot.window_title or ""
        folder = re.sub(r"\s*-\s*File Explorer$", "", title, flags=re.I).strip()
        selected = ""
        for ctrl in snapshot.visible_controls:
            if ctrl.get("selected"):
                selected = str(ctrl.get("label") or "")
                break
        return AdapterState(
            app_id=self.app_id,
            hwnd=snapshot.hwnd,
            window_title=title,
            capabilities=self.capabilities,
            data={"current_folder": folder, "selected_item": selected},
        )

    def verify_outcome(
        self,
        expected: str,
        action_output: dict[str, Any],
        before_snap: ScreenContextSnapshot | None = None,
        after_snap: ScreenContextSnapshot | None = None,
    ) -> tuple[bool, OutcomeStatus, str, dict[str, Any]]:
        if expected in {"file_moved_or_copied", "file_transfer"}:
            ok, msg, ev = verify_step_output("file_moved_or_copied", action_output, {})
            return ok, (OutcomeStatus.ACTION_VERIFIED if ok else OutcomeStatus.FAILED), msg, ev
        return super().verify_outcome(expected, action_output, before_snap, after_snap)


class OfficeAdapter(BaseAppAdapter):
    app_id: str = "office"
    capabilities: tuple[str, ...] = ("observe", "document_title", "read_text")

    def observe(self, snapshot: ScreenContextSnapshot) -> AdapterState:
        title = snapshot.window_title or ""
        proc = snapshot.process_name.lower()
        kind = "excel" if "excel" in proc or "excel" in title.lower() else ("powerpoint" if "powerpnt" in proc or "powerpoint" in title.lower() else "word")
        return AdapterState(
            app_id=self.app_id,
            hwnd=snapshot.hwnd,
            window_title=title,
            capabilities=self.capabilities,
            data={"office_app": kind, "document_title": title},
        )


_ADAPTERS: dict[str, BaseAppAdapter] = {
    "chrome": ChromeAdapter(),
    "edge": EdgeAdapter(),
    "spotify": SpotifyAdapter(),
    "antigravity": AntigravityAdapter(),
    "vscode": VSCodeAdapter(),
    "notepad": NotepadAdapter(),
    "explorer": FileExplorerAdapter(),
    "office": OfficeAdapter(),
}
_GENERIC_ADAPTER = BaseAppAdapter()


def get_app_adapter(app_identity: str) -> BaseAppAdapter:
    """Return canonical adapter for app_identity, or honest GenericAdapter fallback."""
    key = (app_identity or "").strip().lower()
    if key in _ADAPTERS:
        return _ADAPTERS[key]
    if key in {"winword", "excel", "powerpoint", "word"}:
        return _ADAPTERS["office"]
    return _GENERIC_ADAPTER


def list_registered_adapters() -> dict[str, tuple[str, ...]]:
    return {k: v.capabilities for k, v in _ADAPTERS.items()}
