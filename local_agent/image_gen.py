"""Provider-based Image Generation Agent for Aero 3.0 Phase 3 (Skill 4).

Supports authorized cloud image APIs (Gemini Imagen, OpenAI Images, fal.ai) with
strict secret scrubbing and honest fallback to offline Pillow banners/cards
(reusing social_studio.create_preview_card_png). Never installs heavy local
diffusion models and gates optional local VLM/diffusion by RAM/VRAM headroom.
"""

from __future__ import annotations

import base64
import json
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Callable

import httpx

from .audit import scrub_audit_detail
from .brain import DEFAULT_HOME_DIR, load_dotenv, scrub_secrets
from .permission_policy import is_protected_path
from .resources import get_resource_snapshot
from .social_studio import create_preview_card_png

DEFAULT_OUTPUT_DIR = Path.home() / "Documents" / "Aero" / "generated_images"
DEFAULT_LEDGER_PATH = DEFAULT_OUTPUT_DIR / "metadata.jsonl"

_SUPPORTED_PROVIDERS = ("auto", "gemini", "openai", "fal", "pillow")
_MIN_LOCAL_RAM_FREE_MB = 6144
_MIN_LOCAL_VRAM_FREE_MB = 6144
_MAX_IMAGE_BYTES = 20 * 1024 * 1024  # 20 MB cap
_SLUG_RE = re.compile(r"[^a-z0-9]+")

HttpPostFn = Callable[..., Any]


def _slug(text: str) -> str:
    return _SLUG_RE.sub("-", (text or "").lower()).strip("-")[:32] or "image"


def _effective_env(environ: dict[str, str] | None = None) -> dict[str, str]:
    if environ is not None:
        return dict(environ)
    env = dict(os.environ)
    try:
        for k, v in load_dotenv().items():
            if k not in env and v:
                env[k] = v
    except Exception:
        pass
    return env


def _parse_size(size: str) -> tuple[int, int]:
    m = re.match(r"^\s*(\d{2,4})\s*[xX]\s*(\d{2,4})\s*$", str(size or ""))
    if not m:
        return (1200, 630)
    w = max(64, min(2048, int(m.group(1))))
    h = max(64, min(2048, int(m.group(2))))
    return (w, h)


def _append_ledger(record: dict[str, Any], ledger_path: Path | None = None) -> None:
    lp = ledger_path or DEFAULT_LEDGER_PATH
    is_prot, _ = is_protected_path(lp)
    if is_prot:
        return
    try:
        lp.parent.mkdir(parents=True, exist_ok=True)
        with open(lp, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        pass


def check_image_providers(*, environ: dict[str, str] | None = None) -> dict[str, Any]:
    """Check configured cloud keys (names only), Pillow readiness, and local diffusion RAM/VRAM gate."""
    env = _effective_env(environ)
    has_gemini = bool((env.get("GEMINI_API_KEY") or "").strip())
    has_openai = bool((env.get("OPENAI_API_KEY") or "").strip())
    has_fal = bool((env.get("FAL_KEY") or "").strip())
    try:
        import PIL.Image  # noqa: F401

        pil_ok = True
    except Exception:
        pil_ok = False

    snap = get_resource_snapshot()
    vram_free = snap.vram_free_mb or 0
    local_ok = bool(snap.ram_avail_mb >= _MIN_LOCAL_RAM_FREE_MB and vram_free >= _MIN_LOCAL_VRAM_FREE_MB)
    local_note = (
        "RAM/VRAM headroom sufficient (still not installed by default)."
        if local_ok
        else f"Blocked by resource guard (RAM free {snap.ram_avail_mb} MB < {_MIN_LOCAL_RAM_FREE_MB} MB or VRAM free {vram_free} MB < {_MIN_LOCAL_VRAM_FREE_MB} MB)."
    )
    return {
        "ok": True,
        "providers": {
            "gemini": {"configured": has_gemini, "env_var": "GEMINI_API_KEY", "kind": "cloud"},
            "openai": {"configured": has_openai, "env_var": "OPENAI_API_KEY", "kind": "cloud"},
            "fal": {"configured": has_fal, "env_var": "FAL_KEY", "kind": "cloud"},
            "pillow": {"configured": pil_ok, "kind": "offline_card_fallback"},
        },
        "local_diffusion_allowed": local_ok,
        "local_diffusion_note": local_note,
        "default_output_dir": str(DEFAULT_OUTPUT_DIR),
    }


def _call_gemini_imagen(
    prompt: str,
    api_key: str,
    *,
    http_post: HttpPostFn,
) -> tuple[bytes | None, str]:
    url = "https://generativelanguage.googleapis.com/v1beta/models/imagen-3.0-generate-002:predict"
    resp = http_post(
        url,
        headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
        json={"instances": [{"prompt": prompt}], "parameters": {"sampleCount": 1}},
        timeout=30.0,
    )
    code = int(getattr(resp, "status_code", 0) or 0)
    if code != 200:
        return None, f"gemini HTTP {code}"
    data = resp.json() if hasattr(resp, "json") else {}
    preds = data.get("predictions") or []
    b64 = str((preds[0] or {}).get("bytesBase64Encoded") or "") if preds else ""
    if not b64:
        return None, "gemini returned no image bytes"
    raw = base64.b64decode(b64)
    if len(raw) > _MAX_IMAGE_BYTES:
        return None, "gemini image exceeded size cap"
    return raw, ""


def _call_openai_images(
    prompt: str,
    api_key: str,
    size: str,
    *,
    http_post: HttpPostFn,
) -> tuple[bytes | None, str]:
    url = "https://api.openai.com/v1/images/generations"
    oa_size = size if size in {"1024x1024", "1536x1024", "1024x1536"} else "1024x1024"
    resp = http_post(
        url,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={"model": "gpt-image-1", "prompt": prompt, "n": 1, "size": oa_size},
        timeout=45.0,
    )
    code = int(getattr(resp, "status_code", 0) or 0)
    if code != 200:
        return None, f"openai HTTP {code}"
    data = resp.json() if hasattr(resp, "json") else {}
    items = data.get("data") or []
    b64 = str((items[0] or {}).get("b64_json") or "") if items else ""
    if not b64:
        return None, "openai returned no b64_json"
    raw = base64.b64decode(b64)
    if len(raw) > _MAX_IMAGE_BYTES:
        return None, "openai image exceeded size cap"
    return raw, ""


def _call_fal_image(
    prompt: str,
    api_key: str,
    *,
    http_post: HttpPostFn,
) -> tuple[bytes | None, str]:
    url = "https://fal.run/fal-ai/flux/schnell"
    resp = http_post(
        url,
        headers={"Authorization": f"Key {api_key}", "Content-Type": "application/json"},
        json={"prompt": prompt, "num_images": 1},
        timeout=45.0,
    )
    code = int(getattr(resp, "status_code", 0) or 0)
    if code != 200:
        return None, f"fal HTTP {code}"
    data = resp.json() if hasattr(resp, "json") else {}
    imgs = data.get("images") or []
    src = str((imgs[0] or {}).get("url") or "") if imgs else ""
    if src.startswith("data:image/") and ";base64," in src:
        raw = base64.b64decode(src.split(";base64,", 1)[1])
        if len(raw) > _MAX_IMAGE_BYTES:
            return None, "fal image exceeded size cap"
        return raw, ""
    return None, "fal returned remote URL (inline base64 only supported offline/safely)"


def _save_bytes_atomic(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, target)


def generate_image(
    prompt: str,
    *,
    provider: str = "auto",
    output_dir: str | Path | None = None,
    size: str = "1200x630",
    key_points: tuple[str, ...] | list[str] = (),
    hashtags: tuple[str, ...] | list[str] = (),
    dry_run: bool = False,
    environ: dict[str, str] | None = None,
    ledger_path: Path | None = None,
    http_post: HttpPostFn | None = None,
) -> dict[str, Any]:
    """Generate an image via cloud API or honest Pillow banner fallback, logging prompt metadata."""
    clean_prompt = scrub_audit_detail(scrub_secrets(" ".join((prompt or "").split()).strip()), max_chars=400)
    if not clean_prompt:
        return {"ok": False, "error": "Image prompt is required."}
    prov = (provider or "auto").strip().lower()
    if prov not in _SUPPORTED_PROVIDERS:
        return {"ok": False, "error": f"Unsupported image provider '{provider}'."}

    out_dir = Path(output_dir) if output_dir else DEFAULT_OUTPUT_DIR
    is_prot, why = is_protected_path(out_dir)
    if is_prot:
        return {"ok": False, "error": f"Refused protected output directory: {why}"}

    gen_id = f"img-{uuid.uuid4().hex[:8]}"
    target = out_dir / f"{gen_id}_{_slug(clean_prompt)}.png"
    env = _effective_env(environ)
    w, h = _parse_size(size)
    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "gen_id": gen_id,
            "provider": prov,
            "path": str(target),
            "size": 0,
            "dimensions": f"{w}x{h}",
            "message": f"Would generate image '{gen_id}' via {prov} to {target}.",
        }

    post_fn = http_post or httpx.post
    cloud_errors: list[str] = []
    order = (prov,) if prov in {"gemini", "openai", "fal"} else ("gemini", "openai", "fal")
    img_bytes: bytes | None = None
    used_provider = ""

    if prov != "pillow":
        for cand in order:
            key_name = {"gemini": "GEMINI_API_KEY", "openai": "OPENAI_API_KEY", "fal": "FAL_KEY"}[cand]
            api_key = (env.get(key_name) or "").strip()
            if not api_key:
                cloud_errors.append(f"{cand}: {key_name} not set")
                continue
            try:
                if cand == "gemini":
                    img_bytes, err = _call_gemini_imagen(clean_prompt, api_key, http_post=post_fn)
                elif cand == "openai":
                    img_bytes, err = _call_openai_images(clean_prompt, api_key, size, http_post=post_fn)
                else:
                    img_bytes, err = _call_fal_image(clean_prompt, api_key, http_post=post_fn)
                if img_bytes:
                    used_provider = cand
                    break
                cloud_errors.append(scrub_secrets(err))
            except Exception as exc:
                cloud_errors.append(scrub_secrets(f"{cand}: {type(exc).__name__}"))

    if img_bytes is not None:
        try:
            _save_bytes_atomic(target, img_bytes)
        except Exception as exc:
            return {"ok": False, "error": f"Failed saving image: {type(exc).__name__}"}
        rec = {
            "gen_id": gen_id,
            "ts": round(time.time(), 3),
            "prompt": clean_prompt,
            "provider": used_provider,
            "mode": "cloud_generated",
            "fallback_used": False,
            "path": str(target.resolve()),
            "size": int(target.stat().st_size),
            "dimensions": f"{w}x{h}",
        }
        _append_ledger(rec, ledger_path=ledger_path)
        return {"ok": True, **rec, "message": f"Generated image via {used_provider}: {target.name}"}

    # Explicit cloud request fails honestly instead of silently substituting a banner card.
    if prov in {"gemini", "openai", "fal"}:
        return {
            "ok": False,
            "provider": prov,
            "error": "; ".join(cloud_errors) or f"{prov} generation failed.",
            "fallback_hint": "Pass provider='pillow' or 'auto' for an offline banner/card fallback.",
        }

    # Honest offline Pillow banner/card fallback (reuses social_studio.create_preview_card_png).
    card = create_preview_card_png(
        clean_prompt,
        key_points=key_points,
        hashtags=hashtags,
        out_path=target,
        dry_run=False,
    )
    if not card.get("ok"):
        return {"ok": False, "error": card.get("error") or "Pillow fallback failed.", "cloud_errors": cloud_errors}
    rec = {
        "gen_id": gen_id,
        "ts": round(time.time(), 3),
        "prompt": clean_prompt,
        "provider": "pillow",
        "mode": "pillow_fallback",
        "fallback_used": prov == "auto",
        "cloud_errors": cloud_errors,
        "path": str(card["path"]),
        "size": int(card.get("size") or 0),
        "dimensions": "1200x630",
    }
    _append_ledger(rec, ledger_path=ledger_path)
    note = (
        "Rendered offline Pillow banner card (NOT photorealistic AI image; cloud unavailable)."
        if prov == "auto"
        else f"Rendered offline Pillow banner card: {Path(card['path']).name}"
    )
    return {"ok": True, **rec, "message": note}


def edit_image(
    image_path: str | Path,
    operation: str,
    *,
    params: dict[str, Any] | None = None,
    output_dir: str | Path | None = None,
    dry_run: bool = False,
    ledger_path: Path | None = None,
) -> dict[str, Any]:
    """Apply safe offline Pillow image edits (resize, crop, text_overlay, grayscale, rotate)."""
    src = Path(image_path)
    is_prot_in, why_in = is_protected_path(src)
    if is_prot_in:
        return {"ok": False, "error": f"Refused protected input path: {why_in}"}
    if not src.is_file():
        return {"ok": False, "error": f"Image not found: {src}"}

    op = (operation or "").strip().lower()
    if op not in {"resize", "crop", "text_overlay", "grayscale", "rotate"}:
        return {"ok": False, "error": f"Unsupported edit operation '{operation}'."}

    out_dir = Path(output_dir) if output_dir else src.parent
    is_prot_out, why_out = is_protected_path(out_dir)
    if is_prot_out:
        return {"ok": False, "error": f"Refused protected output directory: {why_out}"}

    edit_id = f"edit-{uuid.uuid4().hex[:8]}"
    target = out_dir / f"{src.stem}_{op}_{edit_id[-4:]}.png"
    p = dict(params or {})
    if dry_run:
        return {"ok": True, "dry_run": True, "edit_id": edit_id, "operation": op, "path": str(target), "size": 0}

    try:
        from PIL import Image, ImageDraw, ImageFont

        with Image.open(src) as im:
            img = im.convert("RGB")
            if op == "resize":
                w = max(16, min(4096, int(p.get("width") or img.width)))
                h = max(16, min(4096, int(p.get("height") or img.height)))
                img = img.resize((w, h))
            elif op == "crop":
                box = p.get("box")
                if not (isinstance(box, (list, tuple)) and len(box) == 4):
                    return {"ok": False, "error": "crop requires params.box=[left, top, right, bottom]."}
                l, t, r, b = (int(x) for x in box)
                if not (0 <= l < r <= img.width and 0 <= t < b <= img.height):
                    return {"ok": False, "error": f"Invalid crop box {box} for image {img.width}x{img.height}."}
                img = img.crop((l, t, r, b))
            elif op == "grayscale":
                img = img.convert("L").convert("RGB")
            elif op == "rotate":
                angle = float(p.get("angle") or 90)
                img = img.rotate(angle, expand=True)
            elif op == "text_overlay":
                text = scrub_audit_detail(scrub_secrets(str(p.get("text") or "").strip()), max_chars=120)
                if not text:
                    return {"ok": False, "error": "text_overlay requires params.text."}
                draw = ImageDraw.Draw(img)
                x = max(0, int(p.get("x") or 24))
                y = max(0, int(p.get("y") or max(0, img.height - 54)))
                draw.rectangle([(x - 8, y - 6), (min(img.width, x + len(text) * 14 + 16), min(img.height, y + 36))], fill=(15, 23, 42))
                draw.text((x, y), text, fill=(241, 245, 249), font=ImageFont.load_default())

            target.parent.mkdir(parents=True, exist_ok=True)
            img.save(target, format="PNG")
            dims = f"{img.width}x{img.height}"
    except Exception as exc:
        return {"ok": False, "error": f"Image edit failed: {type(exc).__name__}"}

    rec = {
        "gen_id": edit_id,
        "ts": round(time.time(), 3),
        "operation": op,
        "source_path": str(src),
        "mode": "pillow_edit",
        "path": str(target.resolve()),
        "size": int(target.stat().st_size),
        "dimensions": dims,
    }
    _append_ledger(rec, ledger_path=ledger_path)
    return {"ok": True, **rec, "message": f"Saved edited image ({op}): {target.name}"}


def list_generated_images(*, ledger_path: Path | None = None, limit: int = 20) -> list[dict[str, Any]]:
    lp = ledger_path or DEFAULT_LEDGER_PATH
    if not lp.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        for line in lp.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    rows.append(obj)
            except Exception:
                continue
    except Exception:
        return []
    return list(reversed(rows[-max(1, min(100, int(limit))):]))
