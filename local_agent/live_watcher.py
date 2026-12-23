"""Background continuous Live Vision Watcher Daemon for Aero 3.0.

Bridges `LiveCaptureSession` (WGC/MSS) -> `LiveVisionPipeline` (diff + UIA/OCR + adaptive FPS)
-> local `OllamaVisionFilterProvider` / opt-in `GeminiLiveVisionProvider` + SQLite FTS5 memory,
keeping a bounded rolling context in RAM for zero-lag Voice, CLI, and MCP access.
"""

from __future__ import annotations

import atexit
from collections import deque
from dataclasses import dataclass, field
import io
import re
import threading
import time
from typing import Any, Callable

from . import desktop_state, live_capture, live_vision, live_vision_provider, resources
from .audit import fence_untrusted_text
from .brain import scrub_secrets
from .live_capture import CaptureTarget, LatestFrameBuffer, LiveCaptureSession
from .live_vision import ChangeEvent, LiveVisionPipeline, VisionTuning
from .visual_target import is_sensitive_window


@dataclass(slots=True)
class WatchRule:
    """Declarative rule evaluated against non-sensitive scrubbed screen change events."""

    name: str
    keywords: tuple[str, ...] = ()
    popup_only: bool = False
    cooldown_s: float = 15.0
    use_ollama: bool = False
    last_fired_mono: float = -1e9


@dataclass(slots=True)
class LiveWatcherConfig:
    """Runtime settings for continuous background screen observation."""

    mode: str = "local_diff"  # "local_diff" | "ollama_filter" | "gemini_live"
    fps: float = 6.0
    perceive: bool = True
    remember: bool = False
    ollama_filter: bool = False
    cloud_sharing: bool = False
    consent_token: str = ""
    max_history: int = 10
    max_jpeg_edge: int = 1024
    jpeg_quality: int = 65


def _encode_frame_jpeg(img: Any, *, max_edge: int = 1024, quality: int = 65) -> bytes:
    """Encode an in-memory PIL image into bounded JPEG bytes (never touches disk)."""
    if img is None or not hasattr(img, "convert"):
        return b""
    rgb = img.convert("RGB")
    w, h = rgb.size
    lim = max(256, min(1920, int(max_edge)))
    if max(w, h) > lim and max(w, h) > 0:
        scale = lim / float(max(w, h))
        rgb = rgb.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))))
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=max(30, min(90, int(quality))))
    return buf.getvalue()


class LiveVisionDaemon:
    """Thread-safe non-blocking continuous screen watcher daemon."""

    def __init__(
        self,
        *,
        killswitch: Any = None,
        backend_factory: Callable[[LatestFrameBuffer, str, CaptureTarget], Any] | None = None,
        uia_probe_fn: Callable[[int], dict[str, Any]] | None = None,
        ocr_fn: Callable[[], dict[str, Any]] | None = None,
        pressure_fn: Callable[[], dict[str, Any]] | None = None,
        memory_store: Any = None,
        ollama_provider: live_vision_provider.OllamaVisionFilterProvider | None = None,
        live_provider: Any = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        on_alert: Callable[[dict[str, Any]], None] | None = None,
        publish_state: bool = False,
        changed_only: bool = False,
        heartbeat_ms: int = 2000,
        change_threshold: float = 0.03,
        tuning: VisionTuning | None = None,
    ) -> None:
        self._killswitch = killswitch
        self._backend_factory = backend_factory
        self._uia_probe_fn = uia_probe_fn
        self._ocr_fn = ocr_fn
        self._pressure_fn = pressure_fn or resources.assess_resource_pressure
        self._memory = memory_store
        self._ollama = ollama_provider
        self._live_provider = live_provider
        self._on_event = on_event
        self._on_alert = on_alert
        self._publish_state = bool(publish_state)
        self._changed_only = bool(changed_only)
        self._heartbeat_ms = max(250, min(30000, int(heartbeat_ms)))
        self._change_threshold = max(0.002, min(0.5, float(change_threshold)))
        self._tuning = tuning or VisionTuning()

        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._pause_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._session: LiveCaptureSession | None = None
        self._pipeline: LiveVisionPipeline | None = None
        self._target: CaptureTarget | None = None
        self._config = LiveWatcherConfig()
        self._rules: list[WatchRule] = []
        self._backend_choice = "auto"

        self._running = False
        self._paused = False
        self._events_seen = 0
        self._rule_hits = 0
        self._obs_state: dict[str, Any] = {}
        self._history: deque[dict[str, Any]] = deque(maxlen=10)
        self._alerts: deque[dict[str, Any]] = deque(maxlen=10)
        self._latest_context: dict[str, Any] | None = None
        self._latest_mono: float = 0.0
        self._started_mono: float = 0.0
        self._last_error = ""

        atexit.register(self.stop)

    @property
    def is_running(self) -> bool:
        with self._lock:
            return bool(self._running and self._thread is not None and self._thread.is_alive())

    @property
    def is_paused(self) -> bool:
        with self._lock:
            return bool(self._paused)

    def set_watch_rules(self, rules: list[WatchRule] | list[str]) -> None:
        parsed: list[WatchRule] = []
        for idx, item in enumerate(rules or ()):
            if isinstance(item, WatchRule):
                parsed.append(item)
            else:
                kw = str(item or "").strip()
                if kw:
                    parsed.append(WatchRule(name=f"kw_{idx + 1}", keywords=(kw.lower(),)))
        with self._lock:
            self._rules = parsed

    def _build_backend(self, buf: LatestFrameBuffer, target: CaptureTarget) -> Any:
        if self._backend_factory is not None:
            return self._backend_factory(buf, self._backend_choice, target)
        req = (self._backend_choice or "auto").strip().lower()
        wgc_exe = live_capture.default_wgc_bridge_exe()
        if req == "wgc" or (req == "auto" and wgc_exe):
            return live_capture.WgcBridgeBackend(
                bridge_exe=wgc_exe,
                buffer=buf,
                changed_only=self._changed_only,
                heartbeat_ms=self._heartbeat_ms,
                change_threshold=self._change_threshold,
            )
        return live_capture.MssCaptureBackend(buffer=buf)

    def _resolve_perception_hooks(
        self,
        target: CaptureTarget,
        perceive: bool,
    ) -> tuple[Callable[[int], dict[str, Any]] | None, Callable[[], dict[str, Any]] | None]:
        if not perceive:
            return None, None
        uia_fn = self._uia_probe_fn
        ocr_fn = self._ocr_fn
        if uia_fn is None:
            def _default_uia(hwnd: int) -> dict[str, Any]:
                try:
                    proc = (target.expected_proc or "").lower()
                    if hwnd > 0 and "antigravity" in proc:
                        from .screen_find import probe_ide_chat_uia

                        return probe_ide_chat_uia(hwnd, max_chars=2000)
                    from .screen_find import get_screen_context

                    title, labels = get_screen_context(max_labels=20)
                    txt = " | ".join(str(x).strip() for x in (labels or []) if str(x).strip())
                    if title and txt:
                        txt = f"{title}: {txt}"
                    return {"ok": bool(txt), "text": txt}
                except Exception:
                    return {"ok": False, "text": ""}

            uia_fn = _default_uia
        if ocr_fn is None:
            def _default_ocr() -> dict[str, Any]:
                try:
                    from .screen_context import extract_screen_text

                    return extract_screen_text(max_chars=1200, timeout_s=2.5, allow_sensitive=False)
                except Exception:
                    return {"ok": False, "text": ""}

            ocr_fn = _default_ocr
        return uia_fn, ocr_fn

    def start(
        self,
        target: CaptureTarget | None = None,
        *,
        mode: str = "local_diff",
        fps: float = 6.0,
        backend: str = "auto",
        perceive: bool = True,
        remember: bool = False,
        ollama_filter: bool = False,
        cloud_sharing: bool = False,
        consent_token: str = "",
        rules: list[WatchRule] | list[str] | None = None,
    ) -> dict[str, Any]:
        """Start continuous non-blocking background capture & perception loop."""
        chosen_target = target if target is not None else CaptureTarget(kind="monitor", monitor_index=1)
        if (
            chosen_target.kind == "window"
            and (chosen_target.expected_title_substr or chosen_target.expected_proc)
            and is_sensitive_window(
                chosen_target.expected_title_substr,
                process_name=chosen_target.expected_proc,
            )
        ):
            return {"ok": False, "state": "blocked_sensitive", "error": "Sensitive window refused before capture."}
        if chosen_target.kind == "monitor":
            sens_hit, sens_why = live_capture.has_sensitive_window_on_monitor(chosen_target.monitor_index)
            if sens_hit:
                return {"ok": False, "state": "blocked_sensitive", "error": f"Sensitive window refused before capture ({sens_why})."}

        if self._killswitch is not None and bool(getattr(self._killswitch, "stopped", False)):
            return {"ok": False, "state": "killswitch_stopped", "error": "KillSwitch is active. Clear locally before watching."}

        mode_clean = str(mode or "local_diff").strip().lower()
        if mode_clean not in {"local_diff", "ollama_filter", "gemini_live"}:
            mode_clean = "local_diff"
        if mode_clean == "gemini_live" and not cloud_sharing:
            return {"ok": False, "state": "cloud_sharing_disabled", "error": "Gemini Live requires explicit cloud_sharing=True."}

        self.stop()

        cfg = LiveWatcherConfig(
            mode=mode_clean,
            fps=max(0.5, min(30.0, float(fps or 6.0))),
            perceive=bool(perceive),
            remember=bool(remember and perceive),
            ollama_filter=bool(ollama_filter or mode_clean == "ollama_filter"),
            cloud_sharing=bool(cloud_sharing and mode_clean == "gemini_live"),
            consent_token=str(consent_token or ""),
        )

        buf = LatestFrameBuffer(max_frames=2)
        self._backend_choice = str(backend or "auto")
        be = self._build_backend(buf, chosen_target)
        sess = LiveCaptureSession(backend=be)
        # Keep LiveVisionPipeline bound to the exact buffer used by the backend.
        sess.buffer = buf

        uia_fn, ocr_fn = self._resolve_perception_hooks(chosen_target, cfg.perceive)
        tuning = VisionTuning(
            capture_fps=cfg.fps,
            idle_ai_fps=min(1.0, max(0.5, cfg.fps * 0.25)),
            active_ai_fps=min(3.0, max(1.0, cfg.fps * 0.5)),
            max_buffered_frames=self._tuning.max_buffered_frames,
            max_frame_age_ms=self._tuning.max_frame_age_ms,
            change_threshold=self._tuning.change_threshold,
        )
        pipe = LiveVisionPipeline(
            buf,
            chosen_target,
            tuning=tuning,
            uia_probe_fn=uia_fn,
            ocr_fn=ocr_fn,
            pressure_fn=self._pressure_fn,
            measurement_mode="live_watcher",
            hwnd_check_fn=live_capture._inspect_hwnd_meta if chosen_target.kind == "window" else None,
        )

        if cfg.mode == "gemini_live":
            prov = self._live_provider or live_vision_provider.GeminiLiveVisionProvider(
                cloud_sharing_enabled=True,
            )
            conn = prov.connect(
                consent_token=cfg.consent_token,
                target_label=chosen_target.expected_title_substr or chosen_target.expected_proc or "desktop",
                process_name=chosen_target.expected_proc,
            )
            if not conn.get("ok"):
                return {"ok": False, "state": str(conn.get("reason") or "live_provider_blocked"), **conn}
            self._live_provider = prov
        else:
            if self._live_provider is None:
                self._live_provider = live_vision_provider.LocalOnlyVisionProvider()
            self._live_provider.connect(
                target_label=chosen_target.expected_title_substr or "desktop",
                process_name=chosen_target.expected_proc,
            )

        if cfg.ollama_filter and self._ollama is None:
            self._ollama = live_vision_provider.OllamaVisionFilterProvider()

        start_res = sess.start(chosen_target, fps=cfg.fps)
        if not start_res.get("ok"):
            if self._live_provider is not None:
                try:
                    self._live_provider.disconnect()
                except Exception:
                    pass
            return {
                "ok": False,
                "state": str(start_res.get("state") or "capture_failed"),
                "error": str(start_res.get("error") or "Failed to start capture backend."),
                **start_res,
            }

        if rules is not None:
            self.set_watch_rules(rules)

        with self._lock:
            self._session = sess
            self._pipeline = pipe
            self._target = chosen_target
            self._config = cfg
            self._running = True
            self._paused = False
            self._events_seen = 0
            self._rule_hits = 0
            self._last_error = ""
            self._obs_state.clear()
            self._history = deque(maxlen=max(2, int(cfg.max_history)))
            self._alerts.clear()
            self._latest_context = None
            self._latest_mono = 0.0
            self._started_mono = time.monotonic()
            self._stop_evt.clear()
            self._pause_evt.clear()

            th = threading.Thread(target=self._run_loop, name="aero-live-watcher", daemon=True)
            self._thread = th
            th.start()

        if self._publish_state:
            egress = self._egress_provider_name() if cfg.cloud_sharing else ""
            label = "LIVE GEMINI" if cfg.cloud_sharing else "LIVE WATCH"
            desktop_state.publish_desktop_state(
                label,
                "#06b6d4",
                state="capturing",
                capture={
                    "state": "cloud_sharing" if cfg.cloud_sharing else "running",
                    "fps": cfg.fps,
                    "dropped_frames": 0,
                    "cloud_sharing": bool(cfg.cloud_sharing),
                    "egress_provider": egress,
                },
            )
        return self.status() | {"ok": True}

    def _egress_provider_name(self) -> str:
        if not self._config.cloud_sharing or self._live_provider is None:
            return ""
        try:
            st = self._live_provider.status() or {}
            return str(st.get("provider") or "")
        except Exception:
            return ""

    def _serialize_event(self, ev: ChangeEvent) -> dict[str, Any]:
        plain = scrub_secrets(ev.plain_text or "")
        fenced = ev.fenced_text or (fence_untrusted_text(f"live_vision:{ev.source}", plain) if plain else "")
        return {
            "seq": int(ev.seq),
            "ts_mono": float(ev.ts_mono),
            "hwnd": int(ev.hwnd),
            "proc": scrub_secrets(ev.proc),
            "title": scrub_secrets(ev.title),
            "change_score": float(ev.change_score),
            "roi_box": list(ev.roi_box) if ev.roi_box is not None else None,
            "source": str(ev.source),
            "popup_detected": bool(ev.popup_detected),
            "fenced_text": fenced,
            "plain_text": plain,
            "perception_ms": float(ev.perception_ms),
            "pressure_level": str(ev.pressure_level),
            "gate_reason": str(getattr(ev, "gate_reason", "") or ""),
            "region_change_ratio": float(getattr(ev, "region_change_ratio", 0.0) or 0.0),
            "phash_distance": float(getattr(ev, "phash_distance", 0.0) or 0.0),
            "frame_delivery_latency_ms": float(getattr(ev, "frame_delivery_latency_ms", 0.0) or 0.0),
            "capture_ts_mono": float(getattr(ev, "capture_ts_mono", 0.0) or 0.0),
            "delivery_ts_mono": float(getattr(ev, "delivery_ts_mono", 0.0) or 0.0),
            "is_cached_heartbeat": bool(getattr(ev, "is_cached_heartbeat", False)),
            "cloud_sharing": bool(self._config.cloud_sharing),
        }

    def _evaluate_rules(self, ev: ChangeEvent, ev_dict: dict[str, Any]) -> list[dict[str, Any]]:
        if ev.source not in {"uia", "ocr"}:
            return []
        plain = ev_dict["plain_text"]
        low = plain.lower()
        now = time.monotonic()
        fired: list[dict[str, Any]] = []
        with self._lock:
            rules = list(self._rules)

        for r in rules:
            if (now - float(r.last_fired_mono)) < float(r.cooldown_s):
                continue
            matched_kw = [kw for kw in r.keywords if kw.lower() in low]
            hit = (bool(ev.popup_detected) and r.popup_only) or (bool(matched_kw) and not r.popup_only)
            if not hit and not r.keywords and r.popup_only and ev.popup_detected:
                hit = True
            if not hit:
                continue

            alert_summary = ""
            if r.use_ollama and self._ollama is not None:
                res = self._ollama.evaluate_delta(
                    window_title=ev.title,
                    proc=ev.proc,
                    text=plain,
                    rules_hint=",".join(r.keywords),
                )
                if res.get("ok") and not res.get("alert", True):
                    continue
                alert_summary = str(res.get("summary") or "")

            r.last_fired_mono = now
            alert_rec = {
                "rule": r.name,
                "seq": int(ev.seq),
                "matched_keywords": matched_kw,
                "popup_detected": bool(ev.popup_detected),
                "summary": alert_summary or plain[:120],
                "ts_mono": now,
            }
            fired.append(alert_rec)
        return fired

    def _forward_live_frame_if_needed(self, ev: ChangeEvent, raw_frame_img: Any = None) -> None:
        if not self._config.cloud_sharing or self._live_provider is None:
            return
        if ev.source == "blocked_sensitive" or getattr(ev, "is_cached_heartbeat", False) or is_sensitive_window(ev.title, process_name=ev.proc):
            return
        if ev.change_score < self._tuning.change_threshold and not ev.popup_detected:
            return
        if raw_frame_img is None:
            return
        jpg = _encode_frame_jpeg(raw_frame_img, max_edge=self._config.max_jpeg_edge, quality=self._config.jpeg_quality)
        if jpg:
            self._live_provider.send_frame(jpg, window_title=ev.title, process_name=ev.proc)

    def _run_loop(self) -> None:
        sess = self._session
        pipe = self._pipeline
        if sess is None or pipe is None:
            return
        last_fps_sync_mono = 0.0
        while not self._stop_evt.is_set():
            if self._killswitch is not None and bool(getattr(self._killswitch, "stopped", False)):
                break
            if self._pause_evt.is_set():
                time.sleep(0.05)
                continue

            try:
                # If cloud streaming is enabled, snapshot latest PIL before pipe.step() releases it.
                cloud_img = None
                if self._config.cloud_sharing:
                    with sess.buffer._lock:
                        if sess.buffer._buf:
                            top = sess.buffer._buf[-1]
                            if top.image is not None and not is_sensitive_window(top.title, process_name=top.proc):
                                cloud_img = top.image.copy()

                ev = pipe.step(killswitch=self._killswitch, deliver_only=True)
                if cloud_img is not None:
                    try:
                        if ev is not None and getattr(ev, "gate_reason", ""):
                            self._forward_live_frame_if_needed(ev, cloud_img)
                    finally:
                        if hasattr(cloud_img, "close"):
                            cloud_img.close()

                if ev is not None:
                    ev_dict = self._serialize_event(ev)
                    now = time.monotonic()
                    with self._lock:
                        self._events_seen += 1
                        self._latest_context = ev_dict
                        self._latest_mono = now
                        if ev.source in {"uia", "ocr", "blocked_sensitive"}:
                            self._history.append(ev_dict)

                    if ev.source != "blocked_sensitive":
                        if self._config.remember and self._memory is not None:
                            live_vision.record_vision_observation(self._memory, ev, state=self._obs_state)
                        elif self._config.ollama_filter and self._ollama is not None and ev.source in {"uia", "ocr"}:
                            oll_res = self._ollama.evaluate_delta(
                                window_title=ev.title,
                                proc=ev.proc,
                                text=ev_dict["plain_text"],
                            )
                            if oll_res.get("alert") and oll_res.get("summary"):
                                alert_item = {
                                    "rule": "ollama_filter",
                                    "seq": int(ev.seq),
                                    "summary": oll_res["summary"],
                                    "ts_mono": now,
                                }
                                with self._lock:
                                    self._rule_hits += 1
                                    self._alerts.append(alert_item)
                                if self._on_alert is not None:
                                    self._on_alert(alert_item)

                        fired_alerts = self._evaluate_rules(ev, ev_dict)
                        for a in fired_alerts:
                            with self._lock:
                                self._rule_hits += 1
                                self._alerts.append(a)
                            if self._on_alert is not None:
                                self._on_alert(a)

                    if self._on_event is not None:
                        self._on_event(ev_dict)

                    if (now - last_fps_sync_mono) >= 1.0:
                        last_fps_sync_mono = now
                        new_fps = live_vision.choose_adaptive_rates(
                            {"level": ev.pressure_level},
                            tuning=pipe.tuning,
                        )["capture_fps"]
                        cur_fps = float(sess.backend.stats().get("fps_target") or self._config.fps)
                        if abs(new_fps - cur_fps) >= 1.0:
                            sess.backend.set_fps(new_fps)
            except Exception as exc:
                with self._lock:
                    self._last_error = f"{type(exc).__name__}: {exc}"[:140]

            time.sleep(0.04)

        with self._lock:
            self._running = False

    def get_latest_context(self, *, max_age_s: float = 10.0) -> dict[str, Any]:
        """Return latest in-RAM observation without touching disk or spawning capture."""
        with self._lock:
            ctx = dict(self._latest_context) if self._latest_context is not None else None
            ts = float(self._latest_mono)
            running = bool(self._running)
            paused = bool(self._paused)
        if ctx is None:
            return {"ok": False, "running": running, "paused": paused, "reason": "no_observation_yet"}
        age_s = max(0.0, time.monotonic() - ts) if ts > 0 else 999.0
        stale = max_age_s > 0 and age_s > float(max_age_s)
        return {
            "ok": not stale,
            "stale": stale,
            "age_ms": round(age_s * 1000.0, 1),
            "running": running,
            "paused": paused,
            "event": ctx,
        }

    def recent_events(self, *, limit: int = 5) -> list[dict[str, Any]]:
        cap = max(1, min(20, int(limit or 5)))
        with self._lock:
            return list(self._history)[-cap:]

    def recent_alerts(self, *, limit: int = 5) -> list[dict[str, Any]]:
        cap = max(1, min(20, int(limit or 5)))
        with self._lock:
            return list(self._alerts)[-cap:]

    def pause(self) -> dict[str, Any]:
        with self._lock:
            self._paused = True
            self._pause_evt.set()
            sess = self._session
        if sess is not None:
            sess.pause()
        if self._publish_state:
            desktop_state.publish_desktop_state(
                "WATCH PAUSED",
                "#f59e0b",
                state="capture_paused",
                capture={
                    "state": "paused",
                    "fps": 0.0,
                    "dropped_frames": 0,
                    "cloud_sharing": False,
                    "egress_provider": "",
                },
            )
        return self.status() | {"ok": True}

    def resume(self) -> dict[str, Any]:
        if self._killswitch is not None and bool(getattr(self._killswitch, "stopped", False)):
            return {"ok": False, "state": "killswitch_stopped", "error": "KillSwitch is active."}
        with self._lock:
            self._paused = False
            self._pause_evt.clear()
            sess = self._session
        if sess is not None:
            sess.resume()
        if self._publish_state:
            egress = self._egress_provider_name() if self._config.cloud_sharing else ""
            desktop_state.publish_desktop_state(
                "LIVE GEMINI" if self._config.cloud_sharing else "LIVE WATCH",
                "#06b6d4",
                state="capturing",
                capture={
                    "state": "cloud_sharing" if self._config.cloud_sharing else "running",
                    "fps": self._config.fps,
                    "dropped_frames": 0,
                    "cloud_sharing": bool(self._config.cloud_sharing),
                    "egress_provider": egress,
                },
            )
        return self.status() | {"ok": True}

    def stop(self) -> dict[str, Any]:
        self._stop_evt.set()
        self._pause_evt.clear()
        with self._lock:
            th = self._thread
            sess = self._session
            pipe = self._pipeline
            prov = self._live_provider
            self._thread = None
            self._running = False
            self._paused = False

        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=0.45)

        end_stats: dict[str, Any] = {}
        if sess is not None:
            try:
                end_stats = sess.stop()
            except Exception:
                end_stats = {}
        if pipe is not None:
            try:
                pipe.reset_state()
            except Exception:
                pass
        if prov is not None:
            try:
                prov.disconnect()
            except Exception:
                pass

        with self._lock:
            self._session = None
            self._pipeline = None

        if self._publish_state:
            desktop_state.publish_desktop_state(
                "Aero Ready",
                "#38bdf8",
                state="idle",
                capture={
                    "state": "off",
                    "fps": 0.0,
                    "dropped_frames": int(end_stats.get("dropped_count") or 0),
                    "cloud_sharing": False,
                    "egress_provider": "",
                },
            )
        return self.status() | {"ok": True, **end_stats}

    def status(self) -> dict[str, Any]:
        with self._lock:
            running = bool(self._running and self._thread is not None and self._thread.is_alive())
            paused = bool(self._paused)
            sess = self._session
            pipe = self._pipeline
            tgt = self._target
            cfg = self._config
            ev_cnt = self._events_seen
            rule_cnt = self._rule_hits
            latest_ts = self._latest_mono
            last_err = self._last_error

        cap_state = "off"
        if running:
            cap_state = "paused" if paused else "running"
        be_stats = sess.health() if sess is not None else {}
        pipe_stats = pipe.snapshot_metrics() if pipe is not None else {}
        return {
            "capture_state": cap_state,
            "running": running,
            "paused": paused,
            "mode": cfg.mode,
            "cloud_sharing": bool(running and cfg.cloud_sharing),
            "target_kind": tgt.kind if tgt else "",
            "target_hwnd": int(tgt.hwnd) if tgt else 0,
            "target_proc": tgt.expected_proc if tgt else "",
            "events_seen": ev_cnt,
            "rule_hits": rule_cnt,
            "latest_event_age_ms": round((time.monotonic() - latest_ts) * 1000.0, 1) if latest_ts > 0 else None,
            "dropped_frames": int(pipe_stats.get("dropped_count") or be_stats.get("dropped_count") or 0),
            "sensitive_blocks": int(pipe_stats.get("sensitive_blocks") or 0),
            "pressure_level": str(pipe_stats.get("pressure_level") or "unknown"),
            "last_error": last_err,
            "live_provider": self._live_provider.status() if self._live_provider is not None else {"provider": "none"},
            "ollama_filter": self._ollama.status() if self._ollama is not None else {"enabled": False},
        }


_SHARED_LOCK = threading.Lock()
_SHARED_WATCHER: LiveVisionDaemon | None = None


def set_shared_watcher(watcher: LiveVisionDaemon | None) -> None:
    global _SHARED_WATCHER
    with _SHARED_LOCK:
        _SHARED_WATCHER = watcher


def get_shared_watcher() -> LiveVisionDaemon | None:
    with _SHARED_LOCK:
        return _SHARED_WATCHER


def resolve_capture_target(
    *,
    hwnd: int = 0,
    monitor_index: int = 0,
    title_hint: str = "",
) -> tuple[bool, CaptureTarget | None, str]:
    """Resolve explicit window HWND or monitor index into a validated CaptureTarget."""
    if int(hwnd or 0) > 0:
        exists, win_title, win_proc, _box, _min = live_capture._inspect_hwnd_meta(int(hwnd))
        if not exists:
            return False, None, f"Window hwnd={hwnd} does not exist."
        if is_sensitive_window(win_title, process_name=win_proc) or (
            title_hint and is_sensitive_window(str(title_hint).strip(), process_name=win_proc)
        ):
            return False, None, "Target window is sensitive."
        tgt = CaptureTarget(
            kind="window",
            hwnd=int(hwnd),
            expected_proc=win_proc,
            expected_title_substr=str(title_hint or "").strip() or win_title,
        )
        return True, tgt, "ok"
    mon = int(monitor_index or 1)
    if mon < 1:
        return False, None, "Monitor index must be >= 1."
    sens_hit, sens_why = live_capture.has_sensitive_window_on_monitor(mon)
    if sens_hit:
        return False, None, f"Sensitive window visible on monitor ({sens_why})."
    return True, CaptureTarget(kind="monitor", monitor_index=mon), "ok"
