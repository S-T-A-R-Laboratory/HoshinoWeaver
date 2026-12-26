"""Compare the streaming PNG writer against the original whole-image encoder."""
from copy import deepcopy
import zlib

import cv2
import numpy as np
import pytest
from PIL import ImageCms

from hoshicore.component import image_io
from hoshicore.component.exif import ExifData, encode_exif_data


def _reference(img, level, exif=None):
    ok, buf = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, level])
    assert ok
    return encode_exif_data(buf, deepcopy(exif)) if exif is not None else buf.tobytes()


def _parse(data):
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos = 8
    other, compressed = [], []
    while pos < len(data):
        end = pos + 12 + int.from_bytes(data[pos:pos + 4], "big")
        assert end <= len(data)
        assert zlib.crc32(data[pos + 4:end - 4]) == int.from_bytes(data[end - 4:end], "big")
        if data[pos + 4:pos + 8] == b"IDAT":
            compressed.append(data[pos + 8:end - 4])
        else:
            other.append(data[pos:end])
        pos = end
    return other, compressed


def _check(path, img, level, exif=None):
    original = _reference(img, level, exif)
    image_io.save_img(str(path), img, png_compressing=level, exif=exif)
    data = path.read_bytes()
    assert _parse(data)[0] == _parse(original)[0]
    decoded = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    expected = img[..., 0] if img.ndim == 3 and img.shape[2] == 1 else img
    np.testing.assert_array_equal(decoded, expected, strict=True)


@pytest.fixture(scope="module")
def profile():
    return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("channels", [(), (1,), (3,), (4,)])
@pytest.mark.parametrize("shape", [(1, 1), (1, 37), (19, 1), (19, 37)])
@pytest.mark.parametrize("metadata", ["none", "exif", "icc", "both"])
def test_png_matches_opencv(tmp_path, monkeypatch, profile, dtype, channels, shape, metadata):
    img = np.random.default_rng(132).integers(
        0, np.iinfo(dtype).max + 1, shape + channels, dtype=dtype)
    monkeypatch.setattr(image_io, "_PNG_STRIP_BYTES", 3 * (img[0].nbytes + 1))
    if channels in ((), (1,)):
        profile = profile[:16] + b"GRAY" + profile[20:]
    tags = {"Exif.Image.Make": "HNW"} if metadata in ("exif", "both") else {}
    icc = profile if metadata in ("icc", "both") else b""
    exif = None if metadata == "none" else ExifData(tags, icc)
    _check(tmp_path / "output.PNG", img, 7, exif)


@pytest.mark.parametrize("level", range(1, 10))
@pytest.mark.parametrize("layout", ["reversed", "fortran"])
def test_png_strided_inputs(tmp_path, monkeypatch, level, layout):
    img = np.random.default_rng(15).integers(0, 65536, (23, 127, 3), dtype=np.uint16)
    img = img[::-1, ::-1, ::-1] if layout == "reversed" else np.asfortranarray(img)
    img.flags.writeable = False
    monkeypatch.setattr(image_io, "_PNG_STRIP_BYTES", 512)
    _check(tmp_path / "strided.png", img, level)


def test_vertical_filters_span_strips(tmp_path, monkeypatch):
    rng = np.random.default_rng(281)
    img = rng.integers(0, 256, (97, 257, 3), dtype=np.uint8)
    # Every seam has a noisy but strongly correlated preceding row.
    img[4::4] = img[3:-1:4] ^ rng.integers(0, 32, img[4::4].shape, dtype=np.uint8)
    monkeypatch.setattr(image_io, "_PNG_STRIP_BYTES", 4 * (img[0].nbytes + 1))
    path = tmp_path / "seams.png"
    _check(path, img, 6)
    _, chunks = _parse(path.read_bytes())
    assert len(chunks) > 1
    stream = zlib.decompressobj()
    scan = stream.decompress(b"".join(chunks))
    assert stream.eof and not stream.unused_data
    assert scan == zlib.decompress(b"".join(_parse(_reference(img, 6))[1]))


def test_opencv_only_receives_bounded_strips(tmp_path, monkeypatch):
    img = np.zeros((13, 41, 4), np.uint16)
    monkeypatch.setattr(image_io, "_PNG_STRIP_BYTES", 4 * (img[0].nbytes + 1))
    encode = image_io._encode_png
    heights = []

    def record(strip, params):
        heights.append(len(strip))
        return encode(strip, params)

    monkeypatch.setattr(image_io, "_encode_png", record)
    path = tmp_path / "bounded.png"
    original = tmp_path / "original.png"
    original.write_bytes(_reference(img, 9))
    _check(path, img, 9)
    assert path.stat().st_mode == original.stat().st_mode
    assert heights == [4, 5, 5, 2]  # Previous row plus at most four new rows.


def test_png_copies_other_metadata_chunks(tmp_path, monkeypatch):
    text = b"tEXtComment\0test"
    chunk = (len(text) - 4).to_bytes(4, "big") + text + zlib.crc32(text).to_bytes(4, "big")

    def add_text(carrier, exif):
        data = carrier.tobytes()
        assert data[16:24] == b"\0\0\0\1" * 2
        return data[:33] + chunk + data[33:]

    monkeypatch.setattr(image_io, "encode_exif_data", add_text)
    path = tmp_path / "text.png"
    image_io.save_img(str(path), np.zeros((3, 5, 3), np.uint8), 1, exif=ExifData({}, b""))
    assert chunk in _parse(path.read_bytes())[0]


@pytest.mark.parametrize("failure", ["compress", "replace"])
def test_png_failure_preserves_destination(tmp_path, monkeypatch, failure):
    path = tmp_path / "existing.png"
    path.write_bytes(b"previous output")
    error = OSError("simulated failure")

    def fail(*args):
        raise error

    if failure == "compress":
        monkeypatch.setattr(image_io, "_PNG_STRIP_BYTES", 128)
        original = zlib.compressobj

        class BrokenCompressor:
            def __init__(self, *args, **kwargs):
                self.compressor = original(*args, **kwargs)

            def compress(self, scan):
                self.compress = fail
                return self.compressor.compress(scan)

        monkeypatch.setattr(zlib, "compressobj", BrokenCompressor)
    else:
        monkeypatch.setattr(image_io.os, "replace", fail)
    with pytest.raises(OSError) as caught:
        image_io.save_img(str(path), np.ones((21, 17, 3), np.uint16), 7)
    assert caught.value is error
    assert path.read_bytes() == b"previous output"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("suffix,dtype,level", [
    ("png", np.uint16, 0), ("png", np.float32, 7), ("tiff", np.uint16, 7),
])
def test_original_encoder_for_other_inputs(tmp_path, monkeypatch, suffix, dtype, level):
    def unexpected(*args):
        pytest.fail("unexpected strip encoding")

    monkeypatch.setattr(image_io, "_save_png", unexpected)
    path = tmp_path / f"original.{suffix}"
    img = np.arange(60).reshape(4, 5, 3).astype(dtype)
    image_io.save_img(str(path), img, png_compressing=level)
    if suffix == "png":
        assert path.read_bytes() == _reference(img, level)
    else:
        np.testing.assert_array_equal(cv2.imdecode(np.fromfile(path, np.uint8), -1), img)
