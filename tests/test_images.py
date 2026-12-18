import base64
import dataclasses
import io

import pytest
from PIL import Image

from vision_mcp.config import Config
from vision_mcp.images import ImageError, prepare_image


def _cfg(**kw):
    return dataclasses.replace(Config(), **kw)


def test_prepare_local_file(sample_image):
    cfg = _cfg()
    im = prepare_image(str(sample_image), cfg)
    assert (im.width, im.height) == (200, 100)
    assert im.mime == "image/jpeg"
    assert im.data_url.startswith("data:image/jpeg;base64,")
    raw = base64.b64decode(im.b64)
    back = Image.open(io.BytesIO(raw))
    assert back.size == (200, 100)
    assert im.resized is False and im.cropped is False


def test_resize_and_png_format(sample_image2):
    cfg = _cfg(max_image_side=120, image_format="png")
    im = prepare_image(str(sample_image2), cfg)
    assert (im.width, im.height) == (60, 120)
    assert im.resized is True and im.mime == "image/png"
    back = Image.open(io.BytesIO(base64.b64decode(im.b64)))
    assert back.size == (60, 120)
    # per-call max_side cannot exceed config unless config is 0
    im2 = prepare_image(str(sample_image2), cfg, max_side=100)
    assert max(im2.width, im2.height) == 100


def test_no_resize_when_max_side_zero(sample_image):
    im = prepare_image(str(sample_image), _cfg(max_image_side=0))
    assert (im.width, im.height) == (200, 100) and im.resized is False


def test_region_crop(sample_image):
    im = prepare_image(str(sample_image), _cfg(), region=[0.25, 0.0, 0.75, 0.5])
    assert (im.width, im.height) == (100, 50)
    assert im.cropped is True and im.orig_width == 200 and im.orig_height == 100
    with pytest.raises(ImageError):
        prepare_image(str(sample_image), _cfg(), region=[0.5, 0.0, 0.2, 1.0])
    with pytest.raises(ImageError):
        prepare_image(str(sample_image), _cfg(), region=[0.1, 0.2, 0.3])


def test_transparent_png_composited_on_white(tmp_path):
    im = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    p = tmp_path / "t.png"
    im.save(p)
    out = prepare_image(str(p), _cfg())
    back = Image.open(io.BytesIO(base64.b64decode(out.b64))).convert("RGB")
    r, g, b = back.getpixel((8, 8))
    assert r > 245 and g > 245 and b > 245


def test_data_url(sample_image):
    raw = sample_image.read_bytes()
    src = "data:image/png;base64," + base64.b64encode(raw).decode()
    out = prepare_image(src, _cfg())
    assert (out.width, out.height) == (200, 100)


def test_file_url(sample_image):
    url = sample_image.resolve().as_uri()
    out = prepare_image(url, _cfg())
    assert (out.width, out.height) == (200, 100)


def test_missing_file_and_bad_data():
    cfg = _cfg()
    with pytest.raises(ImageError, match="not found"):
        prepare_image("C:/definitely/not/here.png", cfg)
    with pytest.raises(ImageError):
        prepare_image("data:image/png;base64,!!!notbase64", cfg)
    with pytest.raises(ImageError):
        prepare_image("", cfg)
    tmp = __import__("pathlib").Path(__file__)
    with pytest.raises(ImageError, match="Not a readable image"):
        prepare_image(str(tmp), cfg)


def test_url_fetch(mock_server):
    out = prepare_image(mock_server.base_url + "/image.png", _cfg())
    assert (out.width, out.height) == (64, 48)
    with pytest.raises(ImageError, match="disabled"):
        prepare_image(mock_server.base_url + "/image.png", _cfg(allow_urls=False))
    with pytest.raises(ImageError, match="404"):
        prepare_image(mock_server.base_url + "/missing.png", _cfg())


def test_url_too_large(mock_server):
    with pytest.raises(ImageError, match="larger than MAX_DOWNLOAD_MB"):
        prepare_image(mock_server.base_url + "/big.png", _cfg(max_download_mb=0.1))
