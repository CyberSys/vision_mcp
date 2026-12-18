"""Loading, normalising and encoding images for vision models."""

from __future__ import annotations

import base64
import io
import mimetypes
import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlparse

import httpx
from PIL import Image, ImageOps

from .config import Config

SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"}


class ImageError(Exception):
    """A user-facing problem while loading or encoding an image."""


@dataclass
class PreparedImage:
    source: str
    b64: str
    mime: str
    data_url: str
    width: int
    height: int
    orig_width: int
    orig_height: int
    encoded_bytes: int
    resized: bool
    cropped: bool
    source_bytes: int


def _parse_data_url(src: str) -> bytes:
    head, _, data = src.partition(",")
    if not data:
        raise ImageError("Invalid data: URL (no comma after the header)")
    if ";base64" not in head:
        raise ImageError("Only base64 data: URLs are supported")
    try:
        return base64.b64decode(data, validate=False)
    except Exception as exc:  # noqa: BLE001
        raise ImageError(f"Invalid base64 in data: URL: {exc}") from exc


def _read_http(src: str, cfg: Config) -> bytes:
    if not cfg.allow_urls:
        raise ImageError("URL images are disabled (ALLOW_URLS=false)")
    limit = int(cfg.max_download_mb * 1024 * 1024)
    try:
        with httpx.Client(timeout=httpx.Timeout(30.0, connect=10.0), follow_redirects=True) as client:
            with client.stream("GET", src, headers={"User-Agent": "vision_mcp/0.1"}) as resp:
                if resp.status_code >= 400:
                    raise ImageError(f"Could not download image ({resp.status_code} {resp.reason_phrase}): {src}")
                chunks: list[bytes] = []
                total = 0
                for chunk in resp.iter_bytes():
                    total += len(chunk)
                    if total > limit:
                        raise ImageError(
                            f"Image at {src} is larger than MAX_DOWNLOAD_MB={cfg.max_download_mb:g}; increase the limit or use a local file"
                        )
                    chunks.append(chunk)
                return b"".join(chunks)
    except ImageError:
        raise
    except httpx.HTTPError as exc:
        raise ImageError(f"Could not download image {src}: {exc}") from exc


def _read_local(path: str, cfg: Config) -> tuple[bytes, Path]:
    p = Path(os.path.expandvars(os.path.expanduser(path)))
    if not p.is_absolute():
        p = Path.cwd() / p
    try:
        p = p.resolve()
    except OSError:
        pass
    if not p.exists():
        raise ImageError(f"Image file not found: {p}")
    if not p.is_file():
        raise ImageError(f"Not a file: {p}")
    size_mb = p.stat().st_size / (1024 * 1024)
    if size_mb > max(cfg.max_download_mb, 100.0):  # local files: sanity limit only
        raise ImageError(f"Image file is too large ({size_mb:.1f} MB): {p}")
    return p.read_bytes(), p


def _read_source(src: str, cfg: Config) -> tuple[bytes, str]:
    if not isinstance(src, str) or not src.strip():
        raise ImageError("Image source is empty; pass a file path or URL")
    s = src.strip()
    if s.lower().startswith("data:"):
        return _parse_data_url(s), "data-url"
    if s.lower().startswith(("http://", "https://")):
        return _read_http(s, cfg), s
    if s.lower().startswith("file://"):
        u = urlparse(s)
        path = unquote(u.path)
        if os.name == "nt" and path.startswith("/") and len(path) > 2 and path[2] == ":":
            path = path[1:]
        if u.netloc and u.netloc not in ("", "localhost"):
            path = "//" + u.netloc + path
        data, p = _read_local(path, cfg)
        return data, str(p)
    data, p = _read_local(s, cfg)
    return data, str(p)


def _parse_region(region) -> tuple[float, float, float, float] | None:
    if region is None:
        return None
    try:
        l, t, r, b = [float(x) for x in region]
    except Exception as exc:  # noqa: BLE001
        raise ImageError("region must be [left, top, right, bottom] as fractions of the image size, e.g. [0.3, 0.1, 0.7, 0.9]") from exc
    if not (0.0 <= l < r <= 1.0 and 0.0 <= t < b <= 1.0):
        raise ImageError("region values must satisfy 0 <= left < right <= 1 and 0 <= top < bottom <= 1")
    return l, t, r, b


def prepare_image(src: str, cfg: Config, region=None, max_side: int | None = None) -> PreparedImage:
    """Load an image from path/URL/data URL, optionally crop (fractions), resize and encode it."""
    raw, source = _read_source(src, cfg)
    if not raw:
        raise ImageError(f"Empty image data: {source}")
    try:
        im = Image.open(io.BytesIO(raw))
        im.load()
    except Exception as exc:  # noqa: BLE001
        raise ImageError(f"Not a readable image ({source}): {exc}") from exc

    try:
        im = ImageOps.exif_transpose(im)
    except Exception:  # noqa: BLE001
        pass
    if getattr(im, "is_animated", False):
        try:
            im.seek(0)
        except Exception:  # noqa: BLE001
            pass
    orig_w, orig_h = im.size
    cropped = False
    reg = _parse_region(region)
    if reg is not None:
        l, t, r, b = reg
        box = (max(0, int(round(l * orig_w))), max(0, int(round(t * orig_h))),
               min(orig_w, int(round(r * orig_w))), min(orig_h, int(round(b * orig_h))))
        if box[2] > box[0] and box[3] > box[1]:
            im = im.crop(box)
            cropped = True
    w, h = im.size
    # transparency -> composite on white
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[-1])
        im = bg
    elif im.mode not in ("RGB", "L"):
        im = im.convert("RGB")
    if im.mode == "L":
        im = im.convert("RGB")
    limit = cfg.max_image_side if max_side is None or max_side <= 0 else min(max_side, cfg.max_image_side or max_side)
    resized = False
    if limit and max(w, h) > limit:
        scale = limit / float(max(w, h))
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        im = im.resize((nw, nh), Image.Resampling.LANCZOS)
        resized = True
    w, h = im.size
    out = io.BytesIO()
    if cfg.image_format == "png":
        im.save(out, format="PNG", optimize=True)
        mime = "image/png"
    else:
        im.save(out, format="JPEG", quality=cfg.jpeg_quality, optimize=True)
        mime = "image/jpeg"
    data = out.getvalue()
    b64 = base64.b64encode(data).decode("ascii")
    return PreparedImage(
        source=source,
        b64=b64,
        mime=mime,
        data_url=f"data:{mime};base64,{b64}",
        width=w,
        height=h,
        orig_width=orig_w,
        orig_height=orig_h,
        encoded_bytes=len(data),
        resized=resized,
        cropped=cropped,
        source_bytes=len(raw),
    )


def guess_mime(path: str) -> str:
    return mimetypes.guess_type(path)[0] or "application/octet-stream"
