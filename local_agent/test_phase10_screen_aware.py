"""Offline synthetic regression tests for Aero 3.0 Phase 10:
Universal Screen-Aware Intelligence & Contextual Execution.

Strictly offline: uses mocks, fake clocks, and synthetic screen snapshots.
Zero real applications launched, zero network requests, zero messages sent.
Covers all 29 required scenarios across Spotify (8), Browser (6),
Antigravity (5), and General Desktop (10) plus Category A zero-capture guard.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from aero_core.safety.killswitch import KillSwitch
from local_agent.app_adapters import (
    AntigravityAdapter,
    BrowserAdapter,
    ChromeAdapter,
    FileExplorerAdapter,
    NotepadAdapter,
    OfficeAdapter,
    SpotifyAdapter,
    VSCodeAdapter,
    get_app_adapter,
    list_registered_adapters,
)
from local_agent.app_index import AppIndex
from local_agent.brain import AeroBrain
from local_agent.closed_loop_controller import ClosedLoopController
from local_agent.context_state import ConversationContext
from local_agent.executor import WindowsExecutor
from local_agent.memory import MemoryStore
from local_agent.models import Intent
from local_agent.policy_engine import CentralPolicyEngine
from local_agent.router import IntentRouter
from local_agent.screen_context_resolver import (
    ObservationCategory,
    OutcomeStatus,
    ScreenContextResolver,
    classify_observation_policy,
)


class _FakeOverlay:
    def show_status(self, *_args, **_kwargs) -> None:
        pass

    def pulse(self, *_args, **_kwargs) -> None:
        pass

    def show_pointer(self, *_args, **_kwargs) -> None:
        pass

    def glide(self, *_args, **_kwargs) -> None:
        pass


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _FakeDesktop:
    """Synthetic desktop state driving ScreenContextResolver without OS calls."""

    def __init__(
        self,
        *,
        hwnd: int = 100,
        title: str = "Spotify",
        proc: str = r"C:\Apps\Spotify.exe",
        labels: list[str] | None = None,
        controls: list[dict] | None = None,
        ocr_text: str = "",
        pressure: str = "normal",
    ) -> None:
        self.hwnd = hwnd
        self.title = title
        self.proc = proc
        self.labels = list(labels or [])
        self.controls = list(controls or [])
        self.ocr_text = ocr_text
        self.pressure = pressure
        self.uia_calls = 0
        self.ocr_calls = 0
        self.fg_calls = 0
        self.clock = _FakeClock()

    def build_resolver(self, *, max_age_ms: float = 2500.0) -> ScreenContextResolver:
        def _fg() -> int:
            self.fg_calls += 1
            return self.hwnd

        def _inspect(h: int):
            if h <= 0 or h != self.hwnd:
                return False, "", "", None, False
            return True, self.title, self.proc, (0, 0, 1280, 720), False

        def _uia(_h: int):
            self.uia_calls += 1
            return bool(self.labels or self.controls), list(self.labels), list(self.controls)

        def _ocr():
            self.ocr_calls += 1
            return bool(self.ocr_text), self.ocr_text

        return ScreenContextResolver(
            max_age_ms=max_age_ms,
            foreground_hwnd_fn=_fg,
            hwnd_inspector_fn=_inspect,
            uia_probe_fn=_uia,
            ocr_probe_fn=_ocr,
            pressure_fn=lambda: {"level": self.pressure},
            clock=self.clock,
        )


class TestPhase10ScreenAware(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        p = Path(self._tmp.name)
        self.brain = AeroBrain(env_path=p / ".env", config_path=p / "b.json", environ={}, mode="ollama")
        self.mem = MemoryStore(path=p / "m.sqlite")
        self.app_index = AppIndex()
        self.desktop = _FakeDesktop()
        self.resolver = self.desktop.build_resolver()
        self.router = IntentRouter(
            self.app_index,
            brain=self.brain,
            memory=self.mem,
            screen_resolver=self.resolver,
        )
        self.ks = KillSwitch()
        self.policy = CentralPolicyEngine(killswitch=self.ks)
        self.executor = WindowsExecutor(
            overlay=_FakeOverlay(),
            killswitch=self.ks,
            brain=self.brain,
            memory=self.mem,
            screen_resolver=self.resolver,
            policy_engine=self.policy,
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    # ------------------------------------------------------------------
    # Category A fast-path performance invariant
    # ------------------------------------------------------------------
    def test_category_a_commands_do_zero_screen_capture(self) -> None:
        for cmd in ("set volume to 40%", "lock screen", "open calculator"):
            pol = classify_observation_policy(cmd)
            self.assertEqual(pol.category, ObservationCategory.CONTEXT_FREE, msg=cmd)
            self.assertFalse(pol.needs_fresh_screen, msg=cmd)
            self.router.route(cmd)
        self.assertEqual(self.desktop.fg_calls, 0)
        self.assertEqual(self.desktop.uia_calls, 0)
        self.assertEqual(self.desktop.ocr_calls, 0)

    def test_registered_adapters_present(self) -> None:
        reg = list_registered_adapters()
        for app_id in ("chrome", "edge", "spotify", "antigravity", "vscode", "notepad", "explorer", "office"):
            self.assertIn(app_id, reg)
        self.assertIsInstance(get_app_adapter("unknown_custom_app"), type(get_app_adapter("generic")))
        self.assertIsInstance(get_app_adapter("winword"), OfficeAdapter)
        self.assertIsInstance(get_app_adapter("code"), type(get_app_adapter("generic")))
        self.assertIsInstance(get_app_adapter("vscode"), VSCodeAdapter)
        self.assertIsInstance(get_app_adapter("notepad"), NotepadAdapter)

    # ------------------------------------------------------------------
    # Spotify scenarios (1..8)
    # ------------------------------------------------------------------
    def test_spotify_01_generic_music_asks_clarification(self) -> None:
        its = self.router.route("Play music on Spotify.")
        self.assertEqual(len(its), 1)
        self.assertEqual(its[0].kind, "ask_user")
        self.assertEqual(its[0].args.get("slot"), "spotify_song")
        self.assertIn("playlist", its[0].target.lower())
        at = self.router.context.get_active_task()
        self.assertIsNotNone(at)
        self.assertEqual(at.active_app, "spotify")

    def test_spotify_02_explicit_playlist_routes_to_spotify_adapter(self) -> None:
        its = self.router.route("Play the Only Music playlist.")
        self.assertEqual(len(its), 1)
        self.assertEqual(its[0].kind, "app_action")
        self.assertEqual(its[0].args.get("app"), "spotify")
        self.assertEqual(its[0].args.get("postcondition"), "playback_started")
        self.assertEqual(its[0].target.lower(), "only music")

    def test_spotify_03_followup_only_music_stays_on_spotify_never_youtube(self) -> None:
        first = self.router.route("Now play music on Spotify.")
        self.assertEqual(first[0].kind, "ask_user")
        self.router.remember_context(first, ok=True)

        fu = self.router.route("Now play only music.")
        self.assertEqual(len(fu), 1)
        self.assertEqual(fu[0].kind, "app_action")
        self.assertEqual(fu[0].args.get("app"), "spotify")
        self.assertNotIn("youtube", fu[0].target.lower())
        self.assertEqual(fu[0].target.lower(), "only music")

    def test_spotify_04_active_but_playlist_not_visible_uses_in_app_search(self) -> None:
        self.desktop.controls = [{"label": "Liked Songs"}, {"label": "Daily Mix 1"}]
        self.desktop.labels = ["Liked Songs", "Daily Mix 1", "Home", "Search"]
        with mock.patch.object(self.executor, "_open_url") as m_open:
            from local_agent.models import ExecutionResult

            m_open.return_value = ExecutionResult(True, "opened", verified=False, action_taken="spotify_search_opened")
            res = self.executor.run_one(
                Intent("app_action", target="Only Music", args={"app": "spotify", "verb": "click", "postcondition": "playback_started", "explicit_app": "spotify"})
            )
        self.assertTrue(res.ok)
        self.assertFalse(res.verified)
        self.assertEqual(res.action_taken, "app_action:URL_OPENED")
        self.assertIn("playback has not started yet", res.message.lower())
        called_url = m_open.call_args.args[0].target
        self.assertTrue("spotify:search:" in called_url or "open.spotify.com/search/" in called_url)
        self.assertNotIn("youtube", called_url.lower())

    def test_spotify_05_multiple_similar_playlists_returns_ambiguous_unknown(self) -> None:
        self.desktop.controls = [
            {"label": "Only Music Chill"},
            {"label": "Only Music Vibes"},
            {"label": "Only Music Mix"},
        ]
        self.desktop.labels = ["Only Music Chill", "Only Music Vibes", "Only Music Mix"]
        res = self.executor.run_one(
            Intent("app_action", target="Only Music", args={"app": "spotify", "verb": "click", "postcondition": "playback_started", "explicit_app": "spotify"})
        )
        self.assertFalse(res.ok)
        self.assertFalse(res.verified)
        self.assertEqual(res.action_taken, "app_action:UNKNOWN")
        self.assertGreaterEqual(len((res.data or {}).get("candidates", [])), 2)

    def test_spotify_06_not_running_opens_spotify_search_honestly(self) -> None:
        self.desktop.hwnd = 200
        self.desktop.title = "Desktop"
        self.desktop.proc = r"C:\Windows\explorer.exe"
        with mock.patch.object(self.executor, "_open_url") as m_open:
            from local_agent.models import ExecutionResult

            m_open.return_value = ExecutionResult(True, "opened", verified=False, action_taken="spotify_search_opened")
            res = self.executor.run_one(
                Intent("app_action", target="Only Music", args={"app": "spotify", "verb": "click", "postcondition": "playback_started", "explicit_app": "spotify"})
            )
        self.assertTrue(res.ok)
        self.assertFalse(res.verified)
        self.assertEqual(res.action_taken, "app_action:URL_OPENED")
        self.assertIn("not started", res.message.lower())
        self.assertNotIn("youtube", m_open.call_args.args[0].target.lower())

    def test_spotify_07_search_opened_without_playback_is_not_verified(self) -> None:
        with mock.patch("os.startfile"), mock.patch("time.sleep"):
            res = self.executor.run_one(Intent("open_url", target="spotify:search:music", args={"label": "Spotify: music"}))
        self.assertTrue(res.ok)
        self.assertFalse(res.verified)
        self.assertEqual(res.action_taken, "spotify_search_opened")
        self.assertEqual((res.data or {}).get("outcome_status"), "URL_OPENED")
        self.assertIn("playback has not started yet", res.message.lower())

    def test_spotify_08_playback_started_and_verified_via_closed_loop(self) -> None:
        self.desktop.controls = [{"label": "Only Music", "source": "uia"}]
        self.desktop.labels = ["Only Music", "Play"]

        def _fake_play(_action, _snap, _res):
            # Simulate Spotify switching to playing state before re-observation.
            self.desktop.title = "Artist - Track"
            self.desktop.labels = ["Only Music", "Pause"]
            self.desktop.controls = [{"label": "Only Music"}, {"label": "Pause"}]
            return {"ok": True, "media_playing": True, "playback_state": "playing", "pause_button_visible": True}

        self.executor._app_action_fn = _fake_play
        ctrl = ClosedLoopController(self.resolver, self.policy)
        cl = ctrl.execute_step(
            query="Only Music",
            verb="click",
            expected_postcondition="playback_started",
            action_fn=_fake_play,
            expected_app="spotify",
            conversation_context=self.router.context,
        )
        self.assertTrue(cl.ok)
        self.assertTrue(cl.verified)
        self.assertEqual(cl.outcome_status, OutcomeStatus.PLAYBACK_STARTED)
        self.assertEqual(len(self.router.context.recent_verified_actions), 1)
        self.assertEqual(self.router.context.recent_verified_actions[0]["outcome_status"], "PLAYBACK_STARTED")

    # ------------------------------------------------------------------
    # Browser scenarios (9..14)
    # ------------------------------------------------------------------
    def test_browser_01_open_chrome_uses_chrome_adapter(self) -> None:
        self.desktop.hwnd = 301
        self.desktop.title = "New Tab - Google Chrome"
        self.desktop.proc = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
        snap = self.resolver.resolve(allow_ocr=False)
        self.assertEqual(snap.app_identity, "chrome")
        self.assertIsInstance(get_app_adapter(snap.app_identity), ChromeAdapter)

    def test_browser_02_search_topic_reports_url_opened_not_loaded(self) -> None:
        with mock.patch("os.startfile"), mock.patch("time.sleep"):
            res = self.executor.run_one(
                Intent("open_url", target="https://www.google.com/search?q=python", args={"label": "Google: python", "browser": "chrome"})
            )
        self.assertTrue(res.ok)
        self.assertFalse(res.verified)
        self.assertEqual((res.data or {}).get("outcome_status"), "URL_OPENED")

    def test_browser_03_open_result_distinguishes_search_results_visible(self) -> None:
        ad = BrowserAdapter()
        ad.app_id = "chrome"
        ok, st, _msg, _ev = ad.verify_outcome("search_results", {"ok": True, "results_count": 5, "query": "python"})
        self.assertTrue(ok)
        self.assertEqual(st, OutcomeStatus.SEARCH_RESULTS_VISIBLE)
        ok_empty, st_empty, _m2, _e2 = ad.verify_outcome("search_results", {"ok": True, "results_count": 0})
        self.assertFalse(ok_empty)
        self.assertNotEqual(st_empty, OutcomeStatus.ACTION_VERIFIED)

    def test_browser_04_followup_open_second_result_uses_result_list(self) -> None:
        self.router.context.set_result_items(
            [
                {"title": "Result One", "url": "https://example.com/1"},
                {"title": "Result Two", "url": "https://example.com/2"},
            ],
            app="chrome",
            ttl_s=120.0,
        )
        its = self.router.route("Open the second result.")
        self.assertEqual(len(its), 1)
        self.assertEqual(its[0].kind, "app_action")
        self.assertEqual(its[0].target, "Result Two")
        self.assertEqual(its[0].args.get("app"), "chrome")
        self.assertEqual(its[0].args.get("url"), "https://example.com/2")
        self.assertEqual(its[0].args.get("postcondition"), "navigation")

    def test_browser_05_verify_actual_page_navigation(self) -> None:
        self.desktop.hwnd = 301
        self.desktop.title = "Google Search - Google Chrome"
        self.desktop.proc = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
        before = self.resolver.resolve(allow_ocr=False)

        self.desktop.title = "Result Two - Google Chrome"
        after_nav = self.resolver.resolve(allow_ocr=False, force_refresh=True)
        ad = ChromeAdapter()
        ok, st, _msg, _ev = ad.verify_outcome("navigation", {"expected_browser": "chrome"}, before_snap=before, after_snap=after_nav)
        self.assertTrue(ok)
        self.assertEqual(st, OutcomeStatus.PAGE_LOADED)

        # No navigation change -> must NOT claim PAGE_LOADED.
        ok_same, st_same, _m2, _e2 = ad.verify_outcome("navigation", {"expected_browser": "chrome"}, before_snap=before, after_snap=before)
        self.assertFalse(ok_same)
        self.assertEqual(st_same, OutcomeStatus.URL_OPENED)

    def test_browser_06_never_switch_browser_unexpectedly(self) -> None:
        self.desktop.hwnd = 401
        self.desktop.title = "Search - Microsoft Edge"
        self.desktop.proc = r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"
        edge_snap = self.resolver.resolve(allow_ocr=False)
        ad = ChromeAdapter()
        ok, st, msg, _ev = ad.verify_outcome("navigation", {"expected_browser": "chrome"}, after_snap=edge_snap)
        self.assertFalse(ok)
        self.assertEqual(st, OutcomeStatus.FAILED)
        self.assertIn("mismatch", msg.lower())

        # ClosedLoopController also blocks executing a Chrome-pinned action against Edge.
        called = False

        def _act(_a, _s, _r):
            nonlocal called
            called = True
            return {"ok": True}

        cl = ClosedLoopController(self.resolver, self.policy).execute_step(
            query="Result Two",
            verb="click",
            expected_postcondition="navigation",
            action_fn=_act,
            expected_app="chrome",
        )
        self.assertFalse(cl.ok)
        self.assertEqual(cl.outcome_status, OutcomeStatus.BLOCKED)
        self.assertFalse(called)

    # ------------------------------------------------------------------
    # Antigravity IDE scenarios (15..19)
    # ------------------------------------------------------------------
    def test_antigravity_01_read_latest_response_state(self) -> None:
        self.desktop.hwnd = 501
        self.desktop.title = "Antigravity"
        self.desktop.proc = r"C:\Users\User\AppData\Local\Programs\Antigravity\Antigravity.exe"
        self.desktop.labels = ["Ask anything", "Copy response"]
        snap = self.resolver.resolve(allow_ocr=False)
        st = AntigravityAdapter().observe(snap)
        self.assertEqual(st.app_id, "antigravity")
        self.assertTrue(st.data["chat_panel_verified"])
        self.assertTrue(st.data["draft_composer_present"])

    def test_antigravity_02_draft_contextual_reply_never_auto_sends(self) -> None:
        ad = AntigravityAdapter()
        self.assertIn("draft_composer", ad.capabilities)
        self.assertIn("approval_gated_send", ad.capabilities)
        its = self.router.route("read latest response from antigravity and draft a reply")
        self.assertTrue(bool(its))
        # Must stay in inspect / relay-draft / screen_qa mode — never confirm=True auto-send!
        self.assertFalse(any(it.confirm for it in its))

    def test_antigravity_03_verify_conversation_fingerprint_allows_exact_approved_draft(self) -> None:
        ok, st, _msg = AntigravityAdapter.verify_send_preconditions(
            expected_fingerprint="fp-abc-123",
            live_fingerprint="fp-abc-123",
            draft_approved=True,
            approved_draft_hash="hash-1",
            actual_draft_hash="hash-1",
        )
        self.assertTrue(ok)
        self.assertEqual(st, OutcomeStatus.ACTION_VERIFIED)

    def test_antigravity_04_block_send_when_wrong_chat_active(self) -> None:
        ok, st, msg = AntigravityAdapter.verify_send_preconditions(
            expected_fingerprint="fp-abc-123",
            live_fingerprint="fp-DIFFERENT-999",
            draft_approved=True,
            approved_draft_hash="hash-1",
            actual_draft_hash="hash-1",
        )
        self.assertFalse(ok)
        self.assertEqual(st, OutcomeStatus.BLOCKED)
        self.assertIn("fingerprint", msg.lower())

    def test_antigravity_05_never_send_without_exact_draft_approval(self) -> None:
        ok1, st1, _m1 = AntigravityAdapter.verify_send_preconditions(
            expected_fingerprint="fp-1",
            live_fingerprint="fp-1",
            draft_approved=False,
        )
        self.assertFalse(ok1)
        self.assertEqual(st1, OutcomeStatus.BLOCKED)

        ok2, st2, msg2 = AntigravityAdapter.verify_send_preconditions(
            expected_fingerprint="fp-1",
            live_fingerprint="fp-1",
            draft_approved=True,
            approved_draft_hash="hash-approved",
            actual_draft_hash="hash-tampered",
        )
        self.assertFalse(ok2)
        self.assertEqual(st2, OutcomeStatus.BLOCKED)
        self.assertIn("changed", msg2.lower())

    # ------------------------------------------------------------------
    # General desktop scenarios (20..29)
    # ------------------------------------------------------------------
    def test_general_01_close_it_uses_live_foreground_when_last_app_empty(self) -> None:
        self.router.last_app = ""
        self.desktop.hwnd = 601
        self.desktop.title = "notes.txt - Notepad"
        self.desktop.proc = r"C:\Windows\System32\notepad.exe"
        its = self.router.route("close it")
        self.assertEqual(len(its), 1)
        self.assertEqual(its[0].kind, "close_app")
        self.assertEqual(its[0].target, "notepad")
        self.assertEqual(its[0].args.get("source"), "live_foreground")

    def test_general_02_open_that_file_uses_explorer_selected_item(self) -> None:
        self.router.last_file = ""
        self.desktop.hwnd = 602
        self.desktop.title = "Downloads - File Explorer"
        self.desktop.proc = r"C:\Windows\explorer.exe"
        self.desktop.controls = [{"label": "invoice.pdf", "selected": True}]
        ex_st = FileExplorerAdapter().observe(self.resolver.resolve(allow_ocr=False))
        self.assertEqual(ex_st.data["selected_item"], "invoice.pdf")

        its = self.router.route("open that file")
        self.assertEqual(len(its), 1)
        self.assertEqual(its[0].kind, "app_action")
        self.assertEqual(its[0].target, "invoice.pdf")
        self.assertEqual(its[0].args.get("postcondition"), "file_opened")

    def test_general_03_select_second_option_from_screen_controls(self) -> None:
        self.desktop.hwnd = 603
        self.desktop.title = "Settings Dialog"
        self.desktop.proc = r"C:\Windows\System32\control.exe"
        self.desktop.controls = [{"label": "Option Alpha"}, {"label": "Option Beta"}]
        self.desktop.labels = ["Option Alpha", "Option Beta"]
        its = self.router.route("select the second option")
        self.assertEqual(len(its), 1)
        self.assertEqual(its[0].kind, "app_action")
        self.assertEqual(its[0].target, "Option Beta")
        self.assertEqual(its[0].args.get("postcondition"), "item_selected")

    def test_general_04_continue_previous_task_uses_active_context(self) -> None:
        self.router.context.set_active_task(
            task_id="t-1",
            previous_request="play Only Music on Spotify",
            resolved_intent="spotify_play",
            active_app="spotify",
            target_query="Only Music",
            ttl_s=60.0,
        )
        its = self.router.route("continue the previous task")
        self.assertEqual(len(its), 1)
        self.assertEqual(its[0].kind, "app_action")
        self.assertEqual(its[0].target, "Only Music")
        self.assertEqual(its[0].args.get("app"), "spotify")

    def test_general_05_expired_context_asks_instead_of_guessing(self) -> None:
        ctx = ConversationContext()
        ctx.set_active_task(
            task_id="t-exp",
            previous_request="play Only Music",
            resolved_intent="spotify_play",
            active_app="spotify",
            target_query="Only Music",
            ttl_s=10.0,
            now=10.0,
        )
        self.assertIsNotNone(ctx.get_active_task(now=15.0))
        self.assertIsNone(ctx.get_active_task(now=25.0))

        self.router.context.set_active_task(
            task_id="t-exp2",
            previous_request="play Only Music",
            resolved_intent="spotify_play",
            active_app="spotify",
            target_query="Only Music",
            ttl_s=5.0,
            now=0.001,
        )
        its = self.router.route("continue the previous task")
        self.assertEqual(len(its), 1)
        self.assertEqual(its[0].kind, "ask_user")
        self.assertIn("expired", its[0].target.lower())

    def test_general_06_stale_snapshot_refused_before_act(self) -> None:
        self.desktop.controls = [{"label": "Play"}]
        snap = self.resolver.resolve(allow_ocr=False)
        self.desktop.clock.advance(5.0)  # Exceeds 2500ms TTL.
        ok, why = self.resolver.verify_binding_before_act(snap)
        self.assertFalse(ok)
        self.assertEqual(why, "stale_snapshot")

    def test_general_07_foreground_window_change_between_observe_and_act_blocks(self) -> None:
        self.desktop.hwnd = 701
        self.desktop.title = "Spotify"
        self.desktop.proc = r"C:\Apps\Spotify.exe"
        snap = self.resolver.resolve(allow_ocr=False)
        # Switch active window right after observation.
        self.desktop.hwnd = 702
        self.desktop.title = "Notepad"
        self.desktop.proc = r"C:\Windows\System32\notepad.exe"
        ok, why = self.resolver.verify_binding_before_act(snap)
        self.assertFalse(ok)
        self.assertEqual(why, "hwnd_changed")

    def test_general_08_sensitive_window_blocks_uia_ocr_and_actions(self) -> None:
        self.desktop.hwnd = 801
        self.desktop.title = "1Password - Vault Unlock"
        self.desktop.proc = r"C:\Apps\1Password.exe"
        self.desktop.labels = ["Master Password"]
        snap = self.resolver.resolve(allow_ocr=True)
        self.assertTrue(snap.sensitive)
        self.assertEqual(snap.capture_state, "blocked_sensitive")
        self.assertEqual(self.desktop.uia_calls, 0)
        self.assertEqual(self.desktop.ocr_calls, 0)

        called = False

        def _act(_a, _s, _r):
            nonlocal called
            called = True
            return {"ok": True}

        cl = ClosedLoopController(self.resolver, self.policy).execute_step(
            query="Master Password",
            verb="click",
            expected_postcondition="action_verified",
            action_fn=_act,
        )
        self.assertFalse(cl.ok)
        self.assertEqual(cl.outcome_status, OutcomeStatus.BLOCKED)
        self.assertFalse(called)

        # Also block when OCR reveals sensitive OTP/password screen even with neutral title.
        self.desktop.hwnd = 802
        self.desktop.title = "My App"
        self.desktop.proc = r"C:\Apps\Generic.exe"
        self.desktop.labels = []
        self.desktop.controls = []
        self.desktop.ocr_text = "Enter your one-time password OTP to authorize bank transfer"
        snap2 = self.resolver.resolve(allow_ocr=True, force_refresh=True)
        self.assertTrue(snap2.sensitive)
        self.assertEqual(snap2.capture_state, "blocked_sensitive")
        self.assertEqual(snap2.ocr_text, "")

    def test_general_09_resource_pressure_critical_pauses_vision(self) -> None:
        self.desktop.pressure = "critical"
        self.desktop.controls = [{"label": "Only Music"}]
        snap = self.resolver.resolve(allow_ocr=True)
        self.assertEqual(snap.capture_state, "paused_pressure")
        self.assertEqual(self.desktop.uia_calls, 0)
        self.assertEqual(self.desktop.ocr_calls, 0)

        cl = ClosedLoopController(self.resolver, self.policy).execute_step(
            query="Only Music",
            verb="click",
            expected_postcondition="playback_started",
            action_fn=lambda *_: {"ok": True, "media_playing": True},
        )
        self.assertFalse(cl.ok)
        self.assertEqual(cl.outcome_status, OutcomeStatus.BLOCKED)

    def test_general_10_bad_postcondition_timeout_idempotency_and_killswitch(self) -> None:
        # 1. Wrong postcondition -> NEVER reports SUCCESS.
        self.desktop.hwnd = 901
        self.desktop.title = "Spotify"
        self.desktop.proc = r"C:\Apps\Spotify.exe"
        self.desktop.controls = [{"label": "Only Music"}]
        self.desktop.labels = ["Only Music", "Play"]
        cl_bad = ClosedLoopController(self.resolver, self.policy).execute_step(
            query="Only Music",
            verb="click",
            expected_postcondition="playback_started",
            action_fn=lambda *_: {"ok": True, "media_playing": False},
        )
        self.assertFalse(cl_bad.ok)
        self.assertIn(cl_bad.outcome_status, {OutcomeStatus.FAILED, OutcomeStatus.UNKNOWN})

        # 2. Timeout -> UNKNOWN, zero auto-retries.
        calls = 0

        def _timeout_act(*_args):
            nonlocal calls
            calls += 1
            raise TimeoutError("UI froze")

        ctrl = ClosedLoopController(self.resolver, self.policy)
        cl_to = ctrl.execute_step(
            query="Only Music",
            verb="click",
            expected_postcondition="playback_started",
            action_fn=_timeout_act,
            idempotency_key="idem-1",
            idempotent=False,
        )
        self.assertFalse(cl_to.ok)
        self.assertEqual(cl_to.outcome_status, OutcomeStatus.UNKNOWN)
        self.assertEqual(calls, 1)

        # 3. Duplicate non-idempotent key suppressed.
        cl_dup = ctrl.execute_step(
            query="Only Music",
            verb="click",
            expected_postcondition="playback_started",
            action_fn=_timeout_act,
            idempotency_key="idem-1",
            idempotent=False,
        )
        self.assertFalse(cl_dup.ok)
        self.assertEqual(cl_dup.outcome_status, OutcomeStatus.BLOCKED)
        self.assertEqual(calls, 1)

        # 4. Notepad unsaved '*' never falsely reports FILE_SAVED.
        np_snap = self._make_notepad_snap("*draft.txt - Notepad")
        np_ok, np_st, _m, _e = NotepadAdapter().verify_outcome("file_saved", {"saved": True}, after_snap=np_snap)
        self.assertFalse(np_ok)
        self.assertEqual(np_st, OutcomeStatus.FILE_OPENED)

        # 5. KillSwitch blocks ClosedLoopController execution.
        self.ks.trigger("test_abort")
        cl_ks = ClosedLoopController(self.resolver, self.policy).execute_step(
            query="Only Music",
            verb="click",
            expected_postcondition="playback_started",
            action_fn=lambda *_: {"ok": True, "media_playing": True},
        )
        self.assertFalse(cl_ks.ok)
        self.assertEqual(cl_ks.outcome_status, OutcomeStatus.BLOCKED)

    def _make_notepad_snap(self, title: str):
        self.desktop.hwnd = 999
        self.desktop.title = title
        self.desktop.proc = r"C:\Windows\System32\notepad.exe"
        return self.resolver.resolve(allow_ocr=False, force_refresh=True)


if __name__ == "__main__":
    unittest.main()
