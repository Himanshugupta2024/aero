"""Deterministic 1280x720 LinkedIn GIF & Cover renderer for Aero 3.0.

Uses installed headless Chrome (CDP Page.captureScreenshot) + Pillow + NumPy.
Zero extra pip/system installs required.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import websockets

ROOT = Path(__file__).resolve().parent
CHROME_PATH = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")

WIDTH = 1280
HEIGHT = 720
DURATION_S = 24.0
FRAME_DELAY_MS = 60  # Exact GIF centisecond tick: 60 ms = 16.67 FPS
TOTAL_FRAMES = int(round((DURATION_S * 1000) / FRAME_DELAY_MS))  # 400 frames


def _find_free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _sample_global_palette(sample_imgs: list[Image.Image], colors: int = 128) -> Image.Image:
    """Build one clean shared palette across all 7 scenes to eliminate flicker."""
    mosaic_w = WIDTH // 2
    mosaic_h = (HEIGHT // 2) * len(sample_imgs)
    mosaic = Image.new("RGB", (mosaic_w, mosaic_h))
    for idx, im in enumerate(sample_imgs):
        thumb = im.resize((WIDTH // 2, HEIGHT // 2), Image.Resampling.BILINEAR)
        mosaic.paste(thumb, (0, idx * (HEIGHT // 2)))
    return mosaic.quantize(colors=colors, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)


async def _capture_all(
    frame_dir: Path,
    cover_out: Path,
    contact_out: Path,
    colors: int,
    save_rgb_dir: Path | None = None,
) -> Path:
    """Capture frames via CDP with compression=None and stream quantized P-mode PNGs to disk (low RAM)."""
    if not CHROME_PATH.exists():
        raise FileNotFoundError(f"Chrome not found at {CHROME_PATH}")

    port = _find_free_port()
    udd = tempfile.mkdtemp(prefix="aero_linkedin_render_")
    proc = subprocess.Popen(
        [
            str(CHROME_PATH),
            "--headless=new",
            "--disable-gpu",
            "--disable-extensions",
            "--disable-dev-shm-usage",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-background-networking",
            f"--remote-debugging-port={port}",
            f"--user-data-dir={udd}",
            f"--window-size={WIDTH},{HEIGHT}",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    from io import BytesIO

    palette_path = frame_dir / "_palette.png"
    sample_times = [0.0, 1.8, 4.5, 8.6, 12.6, 16.5, 19.6, 22.4]
    sheet_tiles: dict[float, Image.Image] = {}
    pal_sample_times = [0.5, 1.8, 3.8, 4.8, 7.2, 8.8, 10.6, 11.7, 13.0, 15.0, 16.8, 19.4, 22.0, 23.2]

    try:
        ws_url = ""
        for _ in range(80):
            try:
                data = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=1).read().decode())
                for item in data:
                    if item.get("type") == "page" and item.get("webSocketDebuggerUrl"):
                        ws_url = item["webSocketDebuggerUrl"]
                        break
                if ws_url:
                    break
            except Exception:
                pass
            time.sleep(0.1)
        if not ws_url:
            raise RuntimeError("Timed out waiting for Chrome CDP endpoint")

        # compression=None avoids permessage-deflate buffer spikes / MemoryError on Windows
        async with websockets.connect(ws_url, max_size=30_000_000, compression=None) as ws:
            msg_id = 0

            async def call(method: str, params: dict | None = None) -> dict:
                nonlocal msg_id
                msg_id += 1
                cid = msg_id
                await ws.send(json.dumps({"id": cid, "method": method, "params": params or {}}))
                while True:
                    msg = json.loads(await ws.recv())
                    if msg.get("id") == cid:
                        if "error" in msg:
                            raise RuntimeError(f"CDP {method} error: {msg['error']}")
                        return msg.get("result", {})

            await call(
                "Emulation.setDeviceMetricsOverride",
                {"width": WIDTH, "height": HEIGHT, "deviceScaleFactor": 1, "mobile": False},
            )
            page_url = (ROOT / "index.html").as_uri() + "?capture=1"
            await call("Page.navigate", {"url": page_url})
            await asyncio.sleep(0.9)

            # Quick pass 1: grab 14 representative keyframes to build one flicker-free shared palette
            pal_imgs: list[Image.Image] = []
            for st in pal_sample_times:
                await call("Runtime.evaluate", {"expression": f"window.setFrame({st:.4f}); true;"})
                res = await call("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": False})
                pal_imgs.append(Image.open(BytesIO(base64.b64decode(res["data"]))).convert("RGB"))
            pal_img = _sample_global_palette(pal_imgs, colors=colors)
            pal_img.save(palette_path, format="PNG")
            pal_imgs.clear()
            print(f"Built shared {colors}-color palette from {len(pal_sample_times)} keyframes")

            sample_idx_map = {
                min(TOTAL_FRAMES - 1, max(0, int(round((st * 1000) / FRAME_DELAY_MS)))): st
                for st in sample_times
            }

            t0 = time.monotonic()
            for idx in range(TOTAL_FRAMES):
                t_sec = idx * (FRAME_DELAY_MS / 1000.0)
                await call("Runtime.evaluate", {"expression": f"window.setFrame({t_sec:.4f}); true;"})
                res = await call("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": False})
                raw = base64.b64decode(res["data"])
                if save_rgb_dir is not None:
                    (save_rgb_dir / f"frame_{idx:04d}.png").write_bytes(raw)
                im = Image.open(BytesIO(raw)).convert("RGB")
                if idx == 30:  # t = 1.8s crisp Scene 1 cover frame
                    im.save(cover_out, format="PNG", optimize=True)
                if idx in sample_idx_map:
                    sheet_tiles[sample_idx_map[idx]] = im.resize((640, 360), Image.Resampling.LANCZOS)
                # Quantize immediately & persist to disk (tiny memory footprint!)
                q = im.quantize(palette=pal_img, dither=Image.Dither.NONE)
                q.save(frame_dir / f"q_{idx:04d}.png", format="PNG")
                im.close()
                q.close()
                if (idx + 1) % 50 == 0 or idx + 1 == TOTAL_FRAMES:
                    print(f"Captured {idx + 1}/{TOTAL_FRAMES} frames ({time.monotonic() - t0:.1f}s)")

        # Build 4x2 verification contact sheet
        sheet = Image.new("RGB", (640 * 2, 360 * 4), (4, 8, 18))
        draw = ImageDraw.Draw(sheet)
        for slot, st in enumerate(sample_times):
            fi = min(TOTAL_FRAMES - 1, max(0, int(round((st * 1000) / FRAME_DELAY_MS))))
            tile = sheet_tiles.get(st)
            if tile is None:
                continue
            ox = (slot % 2) * 640
            oy = (slot // 2) * 360
            sheet.paste(tile, (ox, oy))
            draw.rectangle((ox + 10, oy + 10, ox + 118, oy + 34), fill=(4, 8, 18))
            draw.text((ox + 18, oy + 16), f"t={st:.1f}s #{fi}", fill=(125, 211, 252))
        sheet.save(contact_out, format="PNG", optimize=True)
        print(f"Saved cover: {cover_out.name} | contact sheet: {contact_out.name}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        shutil.rmtree(udd, ignore_errors=True)
    return palette_path


def _extract_gif_lzw_payload(single_gif_bytes: bytes) -> bytes:
    """Extract only the LZW min-code-size + data sub-blocks from a single-frame PIL GIF."""
    # Header(6) + LSD(7) + optional GCT
    pos = 13
    packed = single_gif_bytes[10]
    if packed & 0x80:
        gct_size = 3 * (1 << ((packed & 0x07) + 1))
        pos += gct_size
    while pos < len(single_gif_bytes):
        b = single_gif_bytes[pos]
        if b == 0x21:  # Extension block (skip)
            pos += 2
            while pos < len(single_gif_bytes):
                sub_len = single_gif_bytes[pos]
                pos += 1
                if sub_len == 0:
                    break
                pos += sub_len
        elif b == 0x2C:  # Image Descriptor (10 bytes incl. 0x2C)
            img_packed = single_gif_bytes[pos + 9]
            if img_packed & 0x40:
                raise RuntimeError("Unexpected interlaced GIF block from PIL; expected interlace=False")
            pos += 10
            if img_packed & 0x80:
                pos += 3 * (1 << ((img_packed & 0x07) + 1))
            start = pos
            pos += 1  # LZW minimum code size
            while pos < len(single_gif_bytes):
                sub_len = single_gif_bytes[pos]
                pos += 1
                if sub_len == 0:
                    break
                pos += sub_len
            return single_gif_bytes[start:pos]
        else:
            break
    raise RuntimeError("Failed to parse LZW payload from single-frame GIF")


def _write_gif_frame(
    fh,
    arr_p: np.ndarray,
    *,
    left: int,
    top: int,
    delay_cs: int,
    trans_idx: int | None,
    disposal: int,
) -> None:
    """Write one GIF89a GCE + Image Descriptor + C-encoded LZW payload (no GCT)."""
    from io import BytesIO
    import struct

    flags = (disposal & 0x07) << 2
    t_byte = 0
    if trans_idx is not None:
        flags |= 0x01
        t_byte = trans_idx
    # Graphic Control Extension (8 bytes)
    fh.write(struct.pack("<BBBBHBB", 0x21, 0xF9, 4, flags, delay_cs, t_byte, 0))
    # Image Descriptor (10 bytes, no local color table -> uses Global Color Table, interlace=0)
    h, w = arr_p.shape
    fh.write(struct.pack("<BHHHHB", 0x2C, left, top, w, h, 0))
    # Use PIL's C LZW encoder on JUST this single patch with interlace=False!
    patch = Image.fromarray(arr_p, mode="P")
    buf = BytesIO()
    patch.save(buf, format="GIF", optimize=False, interlace=False)
    fh.write(_extract_gif_lzw_payload(buf.getvalue()))


def _save_optimized_gif_from_dir(frame_dir: Path, out_gif: Path, colors: int) -> dict:
    """Stream GIF89a dirty-rect delta frames straight to disk (<20 MB peak RAM!)."""
    import struct

    t0 = time.monotonic()
    q_paths = sorted(frame_dir.glob("q_*.png"))
    if not q_paths:
        raise RuntimeError("No quantized frames found to assemble GIF")

    # Reserve palette index 255 as transparent (colors <= 127 leaves index 255 unused!)
    with Image.open(frame_dir / "_palette.png") as pal_im:
        raw_pal = pal_im.getpalette() or []
    # Pad Global Color Table to 256 RGB entries (768 bytes) so index 255 is valid & transparent
    gct = bytearray(raw_pal[:768])
    if len(gct) < 768:
        gct.extend(b"\x00" * (768 - len(gct)))
    trans_idx = 255
    delay_cs = max(2, int(round(FRAME_DELAY_MS / 10)))

    prev_arr: np.ndarray | None = None
    identical_skips = 0
    pending_patch: tuple[np.ndarray, int, int, int] | None = None  # (arr, left, top, delay_cs)

    def flush_pending(fh, *, is_first: bool = False) -> None:
        nonlocal pending_patch
        if pending_patch is None:
            return
        pa, pl, pt, pd = pending_patch
        _write_gif_frame(
            fh,
            pa,
            left=pl,
            top=pt,
            delay_cs=pd,
            trans_idx=None if is_first else trans_idx,
            disposal=1,  # Do not dispose: next patch paints only changed pixels
        )
        pending_patch = None

    with open(out_gif, "wb") as fh:
        # GIF89a Header + Logical Screen Descriptor (GCT flag=1, color res=7, sort=0, size=7 -> 256 colors)
        fh.write(b"GIF89a")
        fh.write(struct.pack("<HHBBB", WIDTH, HEIGHT, 0xF7, 0, 0))
        fh.write(gct)
        # NETSCAPE2.0 infinite loop application extension
        fh.write(b"\x21\xFF\x0BNETSCAPE2.0\x03\x01\x00\x00\x00")

        first_written = False
        for idx, qp in enumerate(q_paths):
            with Image.open(qp) as im:
                cur_arr = np.asarray(im, dtype=np.uint8)
            if prev_arr is None:
                pending_patch = (cur_arr.copy(), 0, 0, delay_cs)
                prev_arr = cur_arr.copy()
                continue

            diff = cur_arr != prev_arr
            if not diff.any():
                # Merge exact duplicate into previous frame's delay (0 extra bytes!)
                pa, pl, pt, pd = pending_patch
                pending_patch = (pa, pl, pt, pd + delay_cs)
                identical_skips += 1
                continue

            # Flush prior frame before emitting new dirty-rect patch
            flush_pending(fh, is_first=not first_written)
            first_written = True

            ys, xs = np.where(diff)
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            crop_cur = cur_arr[y0:y1, x0:x1].copy()
            crop_diff = diff[y0:y1, x0:x1]
            # Make unchanged pixels inside bounding box transparent -> massive LZW savings!
            crop_cur[~crop_diff] = trans_idx
            pending_patch = (crop_cur, x0, y0, delay_cs)
            prev_arr = cur_arr.copy()

            if (idx + 1) % 100 == 0:
                print(f"Encoded {idx + 1}/{len(q_paths)} GIF frames ({time.monotonic() - t0:.1f}s)")

        flush_pending(fh, is_first=not first_written)
        fh.write(b"\x3B")  # GIF Trailer

    size_mb = out_gif.stat().st_size / (1024 * 1024)
    print(
        f"Saved {out_gif.name}: {size_mb:.2f} MB ({colors} colors, {len(q_paths)} frames, "
        f"{identical_skips} merged duplicates, {FRAME_DELAY_MS}ms) in {time.monotonic() - t0:.1f}s"
    )
    return {
        "path": str(out_gif),
        "size_mb": round(size_mb, 2),
        "frames": len(q_paths),
        "merged_duplicates": identical_skips,
        "colors": colors,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--colors", type=int, default=127)
    ap.add_argument("--save-frames", type=str, default="", help="Optional folder to keep raw PNG frames for ffmpeg MP4 encoding")
    args = ap.parse_args()

    colors = max(32, min(127, args.colors))  # Reserve palette index 255 for delta transparency
    cover_out = ROOT / "aero-3-cover.png"
    contact_out = ROOT / "aero-3-contact-sheet.png"
    gif_out = ROOT / "aero-3-linkedin.gif"

    save_rgb_dir = Path(args.save_frames) if args.save_frames else None
    if save_rgb_dir is not None:
        save_rgb_dir.mkdir(parents=True, exist_ok=True)

    tmp_dir = Path(tempfile.mkdtemp(prefix="aero_qframes_"))
    try:
        asyncio.run(_capture_all(tmp_dir, cover_out, contact_out, colors=colors, save_rgb_dir=save_rgb_dir))
        meta = _save_optimized_gif_from_dir(tmp_dir, gif_out, colors=colors)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    print("DONE:", json.dumps(meta))


if __name__ == "__main__":
    main()
