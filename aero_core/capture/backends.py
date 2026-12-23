"""Screen grab backends. Each returns a PIL image already at the target size.

- ScreenCaptureKit (macOS 14+): SCScreenshotManager with an SCContentFilter
  that can exclude apps by bundle id. The GPU scales to the target size, so a
  5K display costs about the same as a 1280 px one.
- mss: portable fallback (CGWindowListCreateImage on macOS). Scales on CPU.
"""

from __future__ import annotations

import sys
import threading
import time

from PIL import Image

from ..types import DisplayGeometry
from .gate import downscale, fit_size


class CaptureError(RuntimeError):
    pass


def _cgimage_to_pil(cgimage) -> Image.Image:
    import Quartz as Q

    w = Q.CGImageGetWidth(cgimage)
    h = Q.CGImageGetHeight(cgimage)
    bpr = Q.CGImageGetBytesPerRow(cgimage)
    data = Q.CGDataProviderCopyData(Q.CGImageGetDataProvider(cgimage))
    img = Image.frombuffer("RGBA", (w, h), bytes(data), "raw", "BGRA", bpr, 1)
    return img.convert("RGB")


def _wait(fn, timeout: float = 5.0):
    """Call an ObjC API that takes a completion handler; block for its result."""
    done = threading.Event()
    box: dict = {}

    def handler(*args):
        box["args"] = args
        done.set()

    fn(handler)
    if not done.wait(timeout):
        raise CaptureError("ScreenCaptureKit timed out")
    return box["args"]


class SCKBackend:
    name = "screencapturekit"

    def __init__(self, exclude_bundle_ids: list[str] | None = None, shows_cursor: bool = True):
        import ScreenCaptureKit  # noqa: F401  (import check)

        self.exclude = set(exclude_bundle_ids or [])
        self.shows_cursor = shows_cursor
        self._filter = None
        self._filter_display: int | None = None
        self._filter_at = 0.0

    def _content(self):
        import ScreenCaptureKit as SCK

        content, error = _wait(
            lambda h: (
                SCK.SCShareableContent.getShareableContentExcludingDesktopWindows_onScreenWindowsOnly_completionHandler_(
                    False, True, h
                )
            )
        )
        if content is None:
            raise CaptureError(f"no shareable content (Screen Recording permission?): {error}")
        return content

    def _get_filter(self, display: DisplayGeometry):
        import ScreenCaptureKit as SCK

        now = time.monotonic()
        if self._filter is not None and self._filter_display == display.display_id and now - self._filter_at < 5.0:
            return self._filter
        content = self._content()
        sc_display = next((d for d in content.displays() if int(d.displayID()) == display.display_id), None)
        if sc_display is None:
            raise CaptureError(f"display {display.display_id} not shareable")
        apps = [a for a in content.applications() if a.bundleIdentifier() in self.exclude]
        self._filter = SCK.SCContentFilter.alloc().initWithDisplay_excludingApplications_exceptingWindows_(
            sc_display, apps, []
        )
        self._filter_display = display.display_id
        self._filter_at = now
        return self._filter

    def grab(self, display: DisplayGeometry, max_edge: int) -> Image.Image:
        import ScreenCaptureKit as SCK

        filt = self._get_filter(display)
        w, h = fit_size(int(display.width_pt * display.scale), int(display.height_pt * display.scale), max_edge)
        cfg = SCK.SCStreamConfiguration.alloc().init()
        cfg.setWidth_(w)
        cfg.setHeight_(h)
        cfg.setShowsCursor_(self.shows_cursor)
        cfg.setScalesToFit_(True)
        image, error = _wait(
            lambda hnd: SCK.SCScreenshotManager.captureImageWithFilter_configuration_completionHandler_(filt, cfg, hnd)
        )
        if image is None:
            raise CaptureError(f"capture failed: {error}")
        return _cgimage_to_pil(image)


class SCKStreamBackend:
    """macOS 14+ ScreenCaptureKit continuous stream emitting changed frames only via dirty rects.

    Note: mock-tested on Windows; live runtime verification requires macOS 14+ hardware with
    Screen Recording permission.
    """

    name = "screencapturekit_stream"

    def __init__(
        self,
        exclude_bundle_ids: list[str] | None = None,
        shows_cursor: bool = True,
        heartbeat_s: float = 2.0,
        on_changed_frame=None,
    ) -> None:
        if sys.platform == "win32":
            raise CaptureError("sck-stream is macOS-only; use AeroCaptureBridge WGC or mss on Windows")
        import ScreenCaptureKit  # noqa: F401  (lazy import check)

        self.exclude = set(exclude_bundle_ids or [])
        self.shows_cursor = bool(shows_cursor)
        self.heartbeat_s = max(0.25, float(heartbeat_s))
        self.on_changed_frame = on_changed_frame
        self._has_baseline = False
        self._last_emit_mono = 0.0
        self._stream = None
        self.stats: dict[str, int] = {
            "received": 0,
            "emitted": 0,
            "skipped_unchanged": 0,
            "skipped_non_complete": 0,
            "heartbeats": 0,
        }

    def process_frame_info(self, frame_info: dict, *, frame_factory) -> bool:
        """Filter one SCStream frame using SCFrameStatus.Complete, dirty rects, and heartbeat_s."""
        import ScreenCaptureKit as SCK

        self.stats["received"] += 1
        complete_val = getattr(SCK, "SCFrameStatusComplete", 0)
        status_key = getattr(SCK, "SCStreamFrameInfoStatus", "status")
        dirty_key = getattr(SCK, "SCStreamFrameInfoDirtyRects", "dirty_rects")

        status = frame_info.get(status_key, complete_val)
        if status != complete_val:
            self.stats["skipped_non_complete"] += 1
            return False

        dirty_rects = frame_info.get(dirty_key) or []
        now = time.monotonic()
        is_first = not self._has_baseline
        is_heartbeat = self._has_baseline and not dirty_rects and (now - self._last_emit_mono) >= self.heartbeat_s
        if not is_first and not dirty_rects and not is_heartbeat:
            self.stats["skipped_unchanged"] += 1
            return False

        frame = frame_factory()
        self._has_baseline = True
        self._last_emit_mono = now
        self.stats["emitted"] += 1
        if is_heartbeat:
            self.stats["heartbeats"] += 1
        if self.on_changed_frame is not None:
            self.on_changed_frame(frame, is_heartbeat)
        return True

    def stop(self) -> None:
        stream = self._stream
        self._stream = None
        if stream is not None and hasattr(stream, "stopCaptureWithCompletionHandler_"):
            try:
                _wait(lambda h: stream.stopCaptureWithCompletionHandler_(h), timeout=2.0)
            except Exception:
                pass


class MSSBackend:
    name = "mss"

    def __init__(self) -> None:
        import mss

        # mss objects are thread-affine on Windows (capture runs on the
        # Capturer thread), so create one per grab instead of sharing it.
        self._mss = mss.MSS

    def grab(self, display: DisplayGeometry, max_edge: int) -> Image.Image:
        region = {
            "left": int(display.x),
            "top": int(display.y),
            "width": int(display.width_pt),
            "height": int(display.height_pt),
        }
        with self._mss() as sct:
            shot = sct.grab(region)
        # ScreenShot.bgra copies the whole buffer. Pillow can read raw directly
        # and still give us an independent RGB image.
        pixels = getattr(shot, "raw", None)
        if pixels is None:
            pixels = shot.bgra
        img = Image.frombytes("RGB", shot.size, pixels, "raw", "BGRX")
        return downscale(img, max_edge)


def make_backend(prefer: str = "auto", exclude_bundle_ids: list[str] | None = None):
    errors = []
    if sys.platform == "win32":
        if exclude_bundle_ids:
            raise CaptureError("--exclude-app requires macOS. Windows captures the entire selected display.")
        if prefer in ("sck", "sck-stream", "screencapturekit"):
            raise CaptureError("sck is macOS-only; use --capture-backend mss on Windows")
        if prefer == "auto":
            prefer = "mss"
    if prefer in ("sck-stream", "screencapturekit_stream"):
        try:
            return SCKStreamBackend(exclude_bundle_ids)
        except Exception as exc:
            errors.append(f"sck-stream: {exc}")
    if prefer in ("auto", "sck", "screencapturekit"):
        try:
            return SCKBackend(exclude_bundle_ids)
        except Exception as exc:  # pyobjc missing or macOS < 14
            errors.append(f"sck: {exc}")
    if prefer in ("auto", "mss"):
        try:
            return MSSBackend()
        except Exception as exc:
            errors.append(f"mss: {exc}")
    raise CaptureError("; ".join(errors) or f"unknown capture backend {prefer}")
